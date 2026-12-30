# SPDX-License-Identifier: MIT
"""Multilevel volume potential and uniform/adaptive cut-cell BVP drivers."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _DEFAULT_PANEL_C,
    _DEFAULT_PANEL_EPS,
    _LEG_VANDER_8_INV,
    _LENDER_SEARCH_LIMIT,
    _cached_leggauss,
)
from volumential.fmm._cutcell_core.greens import (
    eval_global_point_or_dipole,
    eval_sl_dl_kernels,
    eval_sl_grad_and_dl_grad,
    eval_sl_regular_remainder,
    normalize_kernel_spec,
)
from volumential.fmm.cutcell_local_fit._volpot_kernels import (
    apply_exact_rows_compiled,
    eval_upsampled_ring_compiled,
    subtract_naive_8pt_compiled,
)
from volumential.fmm.cutcell_local_fit.adaptive import AdaptiveExtensionResult
from volumential.fmm.cutcell_local_fit.extension import (
    LocalCutCellExtension,
    LocalExtensionResult,
)
from volumential.fmm.cutcell_local_fit.panels import (
    FaceJumpIndex,
    PanelRefinementResult,
    adapt_panels_by_face_jumps,
    compute_panel_jump_indicator,
)
from volumential.fmm.cutcell_local_fit.surface import (
    ParametricSurface3D,
    SurfacePanelMesh,
)
from volumential.fmm.cutcell_local_fit.surface_bie import (
    _eval_double_layer_interior,
    _eval_single_layer_interior,
    _solve_surface_double_layer_bie,
    _solve_surface_slp_bie,
)
from volumential.mesh._uniform_boxes import (
    NODES_PER_BOX as _NODES_PER_BOX,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    W as _W8,
    tensor_points as _tensor_points,
)
from volumential.tables.identity import identity_cardinal_rows


_RING_SPECS: tuple[tuple[int, float, float], ...] = (
    (20, 0.35, 0.5),
    (16, 0.5, 1.0),
    (12, 1.0, 1.5),
    (10, 1.5, 2.0),
)
_ULTRA_NEAR_REL_TOL = 3.0e-6
_EXACT_ROW_CHUNK = 4096
_MAX_VOLPOT_CACHE_ENTRIES = 2
_MAX_VOLPOT_CACHE_BYTES = 1_000_000_000
_W8_3D = np.einsum("i,j,k->ijk", _W8, _W8, _W8).ravel() / 8.0


@dataclass(frozen=True)
class _RingPlan:
    order_q: int
    tgt_ptr: np.ndarray
    pair_bi: np.ndarray
    used_boxes: np.ndarray
    pair_slot: np.ndarray


@dataclass(frozen=True)
class _VolPotNearPlan:
    n_tgt: int
    naive_ptr: np.ndarray
    naive_bi: np.ndarray
    exact_ptr: np.ndarray
    exact_bi: np.ndarray
    ring_plans: tuple[_RingPlan, ...]
    ultra_idx: np.ndarray
    snap_pos: np.ndarray
    snap_delta: np.ndarray
    exact_rows: np.ndarray | None
    exact_bytes: int


_VOLPOT_NEAR_CACHE: OrderedDict[str, _VolPotNearPlan] = OrderedDict()


def clear_volpot_near_cache() -> None:
    """Clear the cached geometry-only volume-potential near-field plans."""
    _VOLPOT_NEAR_CACHE.clear()


def _resample_box_density_3d(
    f_boxes: np.ndarray, target_nodes_1d: np.ndarray
) -> np.ndarray:
    mat = legvander(target_nodes_1d, _Q - 1) @ _LEG_VANDER_8_INV
    arr = f_boxes.reshape(-1, _Q, _Q, _Q)
    for _ in range(3):
        arr = np.tensordot(arr, mat, axes=([1], [1]))
    return arr.reshape(len(f_boxes), -1)


def _pairs_to_csr(
    n_tgt: int, ti_parts: list[np.ndarray], bi_parts: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    if not ti_parts:
        return np.zeros(n_tgt + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ti, bi = np.concatenate(ti_parts), np.concatenate(bi_parts)
    order = np.argsort(ti, kind="stable")
    ti, bi = ti[order], bi[order]
    ptr = np.zeros(n_tgt + 1, dtype=np.int64)
    np.cumsum(np.bincount(ti, minlength=n_tgt), out=ptr[1:])
    return ptr, np.ascontiguousarray(bi, dtype=np.int64)


def _volpot_plan_fingerprint(lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in (lo, hs, tgt):
        a = np.ascontiguousarray(arr, dtype=np.float64)
        h.update(str(a.shape).encode("ascii") + b":" + a.tobytes())
    return h.hexdigest()


def _build_near_field_plan(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray, *,
    precompute_exact_rows: bool = False
) -> _VolPotNearPlan:
    n_tgt, n_box = len(tgt), len(lo)
    ep, ei = np.zeros(n_tgt + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if n_tgt == 0 or n_box == 0:
        return _VolPotNearPlan(
            n_tgt, ep, ei, ep, ei, tuple(
                _RingPlan(q, ep, ei, ei, ei) for q, _, _ in _RING_SPECS
            ),
            ei, np.zeros((0, 3)), np.zeros((0, 3)), None, 0,
        )

    cand_lists = cKDTree(tgt).query_ball_point(
        lo + 0.5 * hs[:, None], math.sqrt(3.0) * 2.55 * hs
    )
    naive_ti, naive_bi, exact_ti_p, exact_bi_p = [], [], [], []
    ring_ti: list[list[np.ndarray]] = [[] for _ in _RING_SPECS]
    ring_bi: list[list[np.ndarray]] = [[] for _ in _RING_SPECS]
    ultra_ti, ultra_pos, ultra_delta = [], [], []

    for b in range(n_box):
        if not cand_lists[b]:
            continue
        ti = np.asarray(cand_lists[b], dtype=np.int64)
        hb = float(hs[b])
        u_rel = (tgt[ti] - lo[b][None, :]) / hb
        gap = np.max(np.maximum(np.maximum(-u_rel, u_rel - 1.0), 0.0), axis=1)
        near_m = gap < 2.0
        if not near_m.any():
            continue
        ti, u_rel, gap = ti[near_m], u_rel[near_m], gap[near_m]
        naive_ti.append(ti)
        naive_bi.append(np.full(len(ti), b, dtype=np.int64))

        in_box = gap == 0.0
        if in_box.any():
            ti_in, ur_in = ti[in_box], u_rel[in_box]
            bn = lo[b][:, None] + hb * _UNIT_NODES[None, :]
            j_idx = [np.argmin(
                np.abs(ur_in[:, a : a + 1] - _UNIT_NODES[None, :]), axis=1
            ) for a in range(3)]
            y_s = np.column_stack([bn[a, j_idx[a]] for a in range(3)])
            delta = tgt[ti_in] - y_s
            d2 = np.sum(delta * delta, axis=1)
            m_u = (d2 > 0.0) & (d2 <= (_ULTRA_NEAR_REL_TOL * hb) ** 2)
            if m_u.any():
                ultra_ti.append(ti_in[m_u])
                ultra_pos.append(y_s[m_u])
                ultra_delta.append(delta[m_u])

        if (m_ex := gap < 0.35).any():
            exact_ti_p.append(ti[m_ex])
            exact_bi_p.append(np.full(int(m_ex.sum()), b, dtype=np.int64))
        for r_idx, (_, lo_g, hi_g) in enumerate(_RING_SPECS):
            if (m_q := (gap >= lo_g) & (gap < hi_g)).any():
                ring_ti[r_idx].append(ti[m_q])
                ring_bi[r_idx].append(np.full(int(m_q.sum()), b, dtype=np.int64))

    naive_ptr, naive_bi_arr = _pairs_to_csr(n_tgt, naive_ti, naive_bi)
    exact_ptr, exact_bi_arr = _pairs_to_csr(n_tgt, exact_ti_p, exact_bi_p)
    ring_plans = []
    for r_idx, (q, _, _) in enumerate(_RING_SPECS):
        rp, rb = _pairs_to_csr(n_tgt, ring_ti[r_idx], ring_bi[r_idx])
        ub, inv = np.unique(rb, return_inverse=True) if len(rb) else (ei, ei)
        ring_plans.append(_RingPlan(
            q, rp, rb, np.ascontiguousarray(ub, dtype=np.int64),
            np.ascontiguousarray(inv, dtype=np.int64)
        ))

    if ultra_ti:
        u_i, s_p, s_d = np.concatenate(ultra_ti), np.concatenate(
            ultra_pos, axis=0
        ), np.concatenate(ultra_delta, axis=0)
        _, uf = np.unique(u_i, return_index=True)
        ultra_idx, snap_pos, snap_delta = (
            np.ascontiguousarray(u_i[uf], dtype=np.int64),
            np.ascontiguousarray(s_p[uf], dtype=np.float64),
            np.ascontiguousarray(s_d[uf], dtype=np.float64),
        )
    else:
        ultra_idx, snap_pos, snap_delta = ei, np.zeros((0, 3)), np.zeros((0, 3))

    exact_rows: np.ndarray | None = None
    exact_bytes = 0
    n_exact = len(exact_bi_arr)
    if (
        precompute_exact_rows and n_exact > 0 and n_exact * _NODES_PER_BOX * 8
        <= _MAX_VOLPOT_CACHE_BYTES
    ):
        ex_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(exact_ptr))
        rows_buf = np.empty((n_exact, _NODES_PER_BOX), dtype=np.float64)
        for st in range(0, n_exact, _EXACT_ROW_CHUNK):
            en = min(st + _EXACT_ROW_CHUNK, n_exact)
            rows_buf[st:en] = identity_cardinal_rows(
                (tgt[ex_ti[st:en]] - lo[exact_bi_arr[st:en]]) / hs[
                    exact_bi_arr[st:en], None
                ], _Q
            )
        exact_rows, exact_bytes = rows_buf, int(rows_buf.nbytes)

    return _VolPotNearPlan(
        n_tgt, naive_ptr, naive_bi_arr, exact_ptr, exact_bi_arr, tuple(ring_plans),
        ultra_idx, snap_pos, snap_delta, exact_rows, exact_bytes,
    )


def _get_or_build_cached_near_plan(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray
) -> _VolPotNearPlan:
    key = _volpot_plan_fingerprint(lo, hs, tgt)
    if (cached := _VOLPOT_NEAR_CACHE.get(key)) is not None:
        _VOLPOT_NEAR_CACHE.move_to_end(key)
        return cached
    plan = _build_near_field_plan(lo, hs, tgt, precompute_exact_rows=True)
    tot = sum(p.exact_bytes for p in _VOLPOT_NEAR_CACHE.values())
    while _VOLPOT_NEAR_CACHE and (
        len(_VOLPOT_NEAR_CACHE) >= _MAX_VOLPOT_CACHE_ENTRIES or tot
        + plan.exact_bytes > _MAX_VOLPOT_CACHE_BYTES
    ):
        tot -= _VOLPOT_NEAR_CACHE.popitem(last=False)[1].exact_bytes
    _VOLPOT_NEAR_CACHE[key] = plan
    return plan


def _accum_grouped_box_pairs(
    slot_ids: np.ndarray,
    ti_all: np.ndarray,
    used_boxes: np.ndarray,
    tgt: np.ndarray,
    lo: np.ndarray,
    hs: np.ndarray,
    pts_unit: np.ndarray | None,
    box_nodes_1d: np.ndarray | None,
    weights_by_slot: np.ndarray,
    out_pot: np.ndarray,
    out_grad: np.ndarray | None,
    *,
    kernel: str,
    param: float,
    mode: Literal["naive_sub", "ring", "remainder"],
) -> None:
    if len(slot_ids) == 0:
        return
    order = np.argsort(slot_ids, kind="stable")
    sl_s, ti_s = slot_ids[order], ti_all[order]
    uniq_s, starts, counts = np.unique(sl_s, return_index=True, return_counts=True)
    for sl_raw, st, cnt in zip(uniq_s, starts, counts, strict=True):
        sl = int(sl_raw)
        b = int(used_boxes[sl])
        ti = ti_s[int(st) : int(st + cnt)]
        hb = float(hs[b])
        if box_nodes_1d is not None:
            bn = box_nodes_1d[b]
            sb = np.empty((_Q, _Q, _Q, 3), dtype=np.float64)
            sb[..., 0], sb[..., 1], sb[..., 2] = bn[0][
                :, None, None
            ], bn[1][None, :, None], bn[2][None, None, :]
            diff = tgt[ti][:, None, :] - sb.reshape(_NODES_PER_BOX, 3)[None, :, :]
            qw = weights_by_slot[sl]
        else:
            assert pts_unit is not None
            diff = (tgt[ti] - lo[b][None, :])[
                :, None, :
            ] - (hb * pts_unit)[None, :, :]
            qw = (hb**3) * weights_by_slot[sl]

        if mode == "remainder":
            r = np.sqrt(np.sum(diff * diff, axis=2))
            k_val, g_val = eval_sl_regular_remainder(
                r, diff if out_grad is not None else None, kernel, param
            )
            out_pot[ti] += k_val @ qw
            if out_grad is not None and g_val is not None:
                out_grad[ti] += np.einsum("ijk,j->ik", g_val, qw)
        else:
            sgn = -1.0 if mode == "naive_sub" else 1.0
            k_val, _, _, _ = eval_sl_dl_kernels(diff, None, kernel, param)
            r2_nz = np.sum(
                diff * diff, axis=2
            ) > 0.0 if mode == "naive_sub" else None
            if r2_nz is not None:
                k_val = np.where(r2_nz, k_val, 0.0)
            out_pot[ti] += sgn * (k_val @ qw)
            if out_grad is not None:
                gg, _ = eval_sl_grad_and_dl_grad(diff, None, kernel, param)
                if r2_nz is not None:
                    gg = np.where(r2_nz[..., None], gg, 0.0)
                out_grad[ti] += sgn * np.einsum("ijk,j->ik", gg, qw)


def _apply_near_field_plan(
    plan: _VolPotNearPlan, tgt_true: np.ndarray, tgt_fmm: np.ndarray, lo: np.ndarray,
    hs: np.ndarray,
    box_nodes_1d: np.ndarray, f_arr: np.ndarray, raw_charges_8: np.ndarray,
    out_pot: np.ndarray,
    out_grad: np.ndarray | None, *, kernel: str = "laplace", k_or_kappa: float = 0.0,
    return_gradient: bool = False,
) -> None:
    n_tgt = plan.n_tgt
    if n_tgt == 0:
        return
    kern, param, _ = normalize_kernel_spec(kernel, k_or_kappa)
    is_lap = kern == "laplace"
    grad_sub = out_grad if (
        out_grad is not None and (return_gradient or len(plan.ultra_idx) > 0)
    ) else None

    if not (
        is_lap
        and subtract_naive_8pt_compiled(
            plan.naive_ptr, plan.naive_bi, tgt_fmm, box_nodes_1d,
            np.ascontiguousarray(
                raw_charges_8 / (4.0 * math.pi), dtype=np.float64
            ), out_pot, grad_sub,
        )
    ):
        naive_ti = np.repeat(
            np.arange(n_tgt, dtype=np.int64), np.diff(plan.naive_ptr)
        )
        _accum_grouped_box_pairs(
            plan.naive_bi, naive_ti, np.arange(
                len(lo), dtype=np.int64
            ), tgt_fmm, lo, hs,
            None, box_nodes_1d, raw_charges_8, out_pot, grad_sub, kernel=kern,
            param=param, mode="naive_sub",
        )

    if len(plan.ultra_idx) > 0 and out_grad is not None:
        out_pot[plan.ultra_idx] += np.einsum(
            "ij,ij->i", out_grad[plan.ultra_idx], plan.snap_delta
        )

    grad_near = out_grad if return_gradient else None
    for ring in plan.ring_plans:
        if len(ring.pair_bi) == 0:
            continue
        q = ring.order_q
        g_q, w_q = _cached_leggauss(q)
        w_q3 = np.einsum("i,j,k->ijk", w_q, w_q, w_q).ravel() / 8.0
        fb_raw = _resample_box_density_3d(
            f_arr[ring.used_boxes], g_q
        ) * w_q3[None, :]
        if is_lap and eval_upsampled_ring_compiled(
            ring.tgt_ptr, ring.pair_bi, ring.pair_slot, tgt_true, lo, hs,
            0.5 * (g_q + 1.0),
            np.ascontiguousarray((fb_raw / (4.0 * math.pi)).reshape(
                -1, q, q, q
            )), out_pot, grad_near,
        ):
            continue
        r_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(ring.tgt_ptr))
        _accum_grouped_box_pairs(
            ring.pair_slot, r_ti, ring.used_boxes, tgt_true, lo, hs,
            _tensor_points(0.5 * (g_q + 1.0)),
            None, fb_raw, out_pot, grad_near, kernel=kern, param=param, mode="ring",
        )

    n_exact = len(plan.exact_bi)
    if n_exact == 0:
        return
    if (
        plan.exact_rows is not None
        and is_lap
        and not return_gradient
        and apply_exact_rows_compiled(
            plan.exact_ptr, plan.exact_bi, hs, plan.exact_rows, f_arr, out_pot
        )
    ):
        return

    ex_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(plan.exact_ptr))
    c0 = (-param / (4.0 * math.pi)) if kern == "yukawa" else (
        1j * param / (4.0 * math.pi)
    )
    c_bih = -(param * param) if kern == "yukawa" else (param * param)
    box_int = (hs**3) * (f_arr @ _W8_3D) if not is_lap else None

    for st in range(0, n_exact, _EXACT_ROW_CHUNK):
        en = min(st + _EXACT_ROW_CHUNK, n_exact)
        ti_c, bi_c = ex_ti[st:en], plan.exact_bi[st:en]
        hb_c, fb_c = hs[bi_c], f_arr[bi_c]
        u_rel = (tgt_true[ti_c] - lo[bi_c]) / hb_c[:, None]
        rows = (
            plan.exact_rows[st:en] if plan.exact_rows is not None
            else identity_cardinal_rows(u_rel, _Q)
        )
        np.add.at(out_pot, ti_c, (hb_c**2) * np.einsum("ij,ij->i", rows, fb_c))
        if return_gradient and grad_near is not None:
            for ax, kname in enumerate(("Laplace-Dx", "Laplace-Dy", "Laplace-Dz")):
                np.add.at(
                    grad_near[:, ax], ti_c,
                    hb_c * np.einsum(
                        "ij,ij->i",
                        identity_cardinal_rows(u_rel, _Q, kernel_type=kname), fb_c
                    )
                )
        if not is_lap:
            assert box_int is not None
            bih_rows = identity_cardinal_rows(u_rel, _Q, kernel_type="Biharmonic")
            np.add.at(
                out_pot, ti_c,
                c0 * box_int[bi_c] + c_bih * (hb_c**4) * np.einsum(
                    "ij,ij->i", bih_rows, fb_c
                )
            )
            if return_gradient and grad_near is not None:
                for ax, kname in enumerate((
                    "Biharmonic-Dx", "Biharmonic-Dy", "Biharmonic-Dz"
                )):
                    np.add.at(
                        grad_near[:, ax], ti_c,
                        c_bih * (hb_c**3) * np.einsum(
                            "ij,ij->i",
                            identity_cardinal_rows(u_rel, _Q, kernel_type=kname),
                            fb_c
                        )
                    )

    if not is_lap:
        g_r, w_r = _cached_leggauss(10)
        w_r3 = np.einsum("i,j,k->ijk", w_r, w_r, w_r).ravel() / 8.0
        uniq_b, inv_b = np.unique(plan.exact_bi, return_inverse=True)
        fb_rem = _resample_box_density_3d(f_arr[uniq_b], g_r) * w_r3[None, :]
        _accum_grouped_box_pairs(
            inv_b, ex_ti, uniq_b, tgt_true, lo, hs,
            _tensor_points(0.5 * (g_r + 1.0)),
            None, fb_rem, out_pot, grad_near, kernel=kern, param=param,
            mode="remainder",
        )


def _eval_volume_potential_multilevel(
    leaf_lower: np.ndarray, leaf_h: np.ndarray, density: np.ndarray,
    targets: np.ndarray, *,
    fmm_tol: float = 1.0e-12, workers: int = 1, cache_prefix_len: int = 0,
    kernel: Literal[
        "laplace", "yukawa", "helmholtz"
    ] = "laplace", k_or_kappa: float = 0.0,
    return_gradient: bool = False,
) -> Any:
    _ = workers
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    if np.iscomplexobj(density):
        if kern != "helmholtz":
            raise TypeError(
                f"complex density is only supported for helmholtz, got {kernel!r}"
            )
        re = _eval_volume_potential_multilevel(
            leaf_lower, leaf_h, np.real(density), targets, fmm_tol=fmm_tol,
            workers=workers, cache_prefix_len=cache_prefix_len,
            kernel=kernel, k_or_kappa=k_or_kappa, return_gradient=return_gradient,
        )
        im = _eval_volume_potential_multilevel(
            leaf_lower, leaf_h, np.imag(density), targets, fmm_tol=fmm_tol,
            workers=workers, cache_prefix_len=cache_prefix_len,
            kernel=kernel, k_or_kappa=k_or_kappa, return_gradient=return_gradient,
        )
        return (re[0] + 1j * im[0], re[1] + 1j * im[1]) if return_gradient else (
            re + 1j * im
        )
    lo = np.ascontiguousarray(leaf_lower, dtype=np.float64).reshape(-1, 3)
    hs = np.ascontiguousarray(leaf_h, dtype=np.float64).reshape(-1)
    f_arr = np.ascontiguousarray(
        density, dtype=np.float64
    ).reshape(-1, _NODES_PER_BOX)
    tgt = np.ascontiguousarray(
        np.atleast_2d(np.asarray(targets, dtype=np.float64)), dtype=np.float64
    )
    n_tgt = len(tgt)
    out = np.zeros(n_tgt, dtype=dtype)
    if n_tgt == 0 or len(lo) == 0:
        return (out, np.zeros((n_tgt, 3), dtype=dtype)) if return_gradient else out
    used = np.flatnonzero(np.any(f_arr != 0.0, axis=1))
    if len(used) == 0:
        return (out, np.zeros((n_tgt, 3), dtype=dtype)) if return_gradient else out

    n_pref = max(0, min(int(cache_prefix_len), n_tgt))
    if n_pref == 0:
        lo_use, hs_use, f_use = (
            np.ascontiguousarray(lo[used]), np.ascontiguousarray(hs[used]),
            np.ascontiguousarray(f_arr[used])
        )
        plans = [(
            slice(0, n_tgt),
            _build_near_field_plan(lo_use, hs_use, tgt, precompute_exact_rows=False)
        )]
    else:
        lo_use, hs_use, f_use = lo, hs, f_arr
        plans = [(
            slice(0, n_pref),
            _get_or_build_cached_near_plan(lo_use, hs_use, tgt[:n_pref])
        )]
        if n_pref < n_tgt:
            plans.append((
                slice(n_pref, n_tgt),
                _build_near_field_plan(
                    lo_use, hs_use, tgt[n_pref:], precompute_exact_rows=False
                )
            ))

    has_ultra = any(len(pl.ultra_idx) > 0 for _, pl in plans)
    tgt_fmm = tgt.copy() if has_ultra else tgt
    if has_ultra:
        for sl, pl in plans:
            if len(pl.ultra_idx) > 0:
                tgt_fmm[sl][pl.ultra_idx] = pl.snap_pos

    box_nodes_1d = np.ascontiguousarray(lo_use[:, :, None] + hs_use[
        :, None, None
    ] * _UNIT_NODES[None, None, :])
    bn_src = box_nodes_1d if n_pref == 0 else box_nodes_1d[used]
    src_g = np.empty((len(used), _Q, _Q, _Q, 3), dtype=np.float64)
    src_g[..., 0], src_g[..., 1], src_g[..., 2] = bn_src[:, 0, :][
        :, :, None, None
    ], bn_src[:, 1, :][:, None, :, None], bn_src[:, 2, :][:, None, None, :]
    charges = (f_arr[used] * (hs[used] ** 3)[:, None] * _W8_3D[None, :]).reshape(-1)
    need_grad = return_gradient or has_ultra
    pot_all, grad_raw = eval_global_point_or_dipole(
        src_g.reshape(-1, 3), tgt_fmm, charges=charges, kernel=kern,
        k_or_kappa=param,
        pg=2 if need_grad else 1, fmm_tol=fmm_tol,
    )
    out[:] = pot_all
    grad_far = np.ascontiguousarray(
        grad_raw, dtype=dtype
    ) if (need_grad and grad_raw is not None) else None
    del src_g, charges

    raw_charges_8 = np.ascontiguousarray(
        f_use * (hs_use**3)[:, None] * _W8_3D[None, :]
    )
    for sl, pl in plans:
        _apply_near_field_plan(
            pl, tgt[sl], tgt_fmm[sl], lo_use, hs_use, box_nodes_1d, f_use,
            raw_charges_8,
            out[sl], None if grad_far is None else grad_far[sl],
            kernel=kern, k_or_kappa=param, return_gradient=return_gradient,
        )
    if return_gradient:
        assert grad_far is not None
        return out, grad_far
    return out


@dataclass(frozen=True)
class CutCellBVPResult:
    """Result of an end-to-end 3D cut-cell BVP solve."""

    phi_targets: np.ndarray
    v_targets: np.ndarray
    d_targets: np.ndarray
    rel_error: float | None
    max_abs_error: float | None
    potential_scale_m: float
    extension: LocalExtensionResult
    panel_refinement: PanelRefinementResult
    gmres_iters: int
    grad_targets: np.ndarray | None = None


def _eval_bc_weight(
    w: Callable[[np.ndarray], np.ndarray] | float | None, pts: np.ndarray,
    default: float
) -> np.ndarray:
    if w is None:
        return np.full(len(pts), default, dtype=np.float64)
    return np.asarray(
        w(pts), dtype=np.float64
    ).reshape(-1) if callable(w) else np.full(len(pts), float(w), dtype=np.float64)


def _solve_surface_and_combine(
    solve_mesh: SurfacePanelMesh, leaf_lower: np.ndarray, leaf_h: np.ndarray,
    density_filled: np.ndarray,
    boundary_fn: Callable[[np.ndarray], np.ndarray], tgt_pts: np.ndarray, *,
    kernel: Literal["laplace", "yukawa", "helmholtz"], k_or_kappa: float,
    bc_type: Literal["dirichlet", "neumann", "mixed"],
    bc_alpha: Callable[[np.ndarray], np.ndarray] | float | None,
    bc_beta: Callable[[np.ndarray], np.ndarray] | float | None,
    return_gradient: bool, gmres_tol: float, workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    surf_pts, surf_nrms = (
        solve_mesh.nodes.reshape(-1, 3), solve_mesh.normals.reshape(-1, 3)
    )
    n_surf = len(surf_pts)
    all_eval = np.concatenate([surf_pts, tgt_pts], axis=0)
    need_surf_grad = bc_type in ("neumann", "mixed")
    v_res = _eval_volume_potential_multilevel(
        leaf_lower, leaf_h, density_filled, all_eval, workers=workers,
        cache_prefix_len=n_surf,
        kernel=kernel, k_or_kappa=k_or_kappa, return_gradient=need_surf_grad,
    )
    if need_surf_grad:
        v_all, gv_all = v_res
        v_surf, v_tgt = v_all[:n_surf].copy(), v_all[n_surf:].copy()
        gv_surf, gv_tgt = gv_all[:n_surf].copy(), gv_all[n_surf:].copy()
    else:
        v_surf, v_tgt = v_res[:n_surf].copy(), v_res[n_surf:].copy()
        gv_surf = None
        gv_tgt = (
            _eval_volume_potential_multilevel(
                leaf_lower, leaf_h, density_filled, tgt_pts, workers=workers,
                kernel=kernel, k_or_kappa=k_or_kappa, return_gradient=True,
            )[1]
            if return_gradient
            else None
        )

    b_surf = np.asarray(boundary_fn(surf_pts)).reshape(-1)
    if bc_type == "dirichlet":
        density_s, iters = _solve_surface_double_layer_bie(
            solve_mesh, b_surf - v_surf, gmres_tol=gmres_tol, kernel=kernel,
            k_or_kappa=k_or_kappa
        )
        layer_res = _eval_double_layer_interior(
            solve_mesh, density_s, tgt_pts, kernel=kernel, k_or_kappa=k_or_kappa,
            return_gradient=return_gradient
        )
    else:
        assert gv_surf is not None
        alpha_v = np.zeros(n_surf) if bc_type == "neumann" else _eval_bc_weight(
            bc_alpha, surf_pts, 1.0
        )
        beta_v = np.ones(n_surf) if bc_type == "neumann" else _eval_bc_weight(
            bc_beta, surf_pts, 1.0
        )
        g_rhs = b_surf - alpha_v * v_surf - beta_v * np.sum(
            gv_surf * surf_nrms, axis=1
        )
        density_s, iters = _solve_surface_slp_bie(
            solve_mesh, g_rhs, bc_type=bc_type, bc_alpha=alpha_v, bc_beta=beta_v,
            gmres_tol=gmres_tol, kernel=kernel, k_or_kappa=k_or_kappa,
        )
        layer_res = _eval_single_layer_interior(
            solve_mesh, density_s, tgt_pts, kernel=kernel, k_or_kappa=k_or_kappa,
            return_gradient=return_gradient
        )

    if return_gradient:
        layer_tgt, gl_tgt = layer_res
        assert gv_tgt is not None
        return v_tgt + layer_tgt, v_tgt, layer_tgt, gv_tgt + gl_tgt, iters
    return v_tgt + layer_res, v_tgt, layer_res, None, iters


def _get_ext_cache(extension: LocalCutCellExtension, attr: str) -> dict[Any, Any]:
    cache = getattr(extension, attr, None)
    if cache is None:
        cache = {}
        setattr(extension, attr, cache)
    return cache


def _get_cached_base_mesh(
    extension: LocalCutCellExtension, panel_order: int
) -> SurfacePanelMesh:
    cache = _get_ext_cache(extension, "_base_panel_mesh_cache")
    if (mesh := cache.get(int(panel_order))) is None:
        mesh = extension.surface.build_base_panels(
            2.0 * extension.h, order=int(panel_order)
        )
        cache[int(panel_order)] = mesh
    return mesh


def _get_cached_face_index(extension: LocalCutCellExtension) -> FaceJumpIndex:
    faces = getattr(extension, "_face_jump_index_cache", None)
    if faces is None:
        faces = FaceJumpIndex(extension.filled_ijk, extension.filled_lo, extension.h)
        extension._face_jump_index_cache = faces  # type: ignore[attr-defined]
    return faces


def solve_cutcell_laplace_bvp(
    extension: LocalCutCellExtension, rhs_fn: Callable[[np.ndarray], np.ndarray],
    boundary_fn: Callable[[np.ndarray], np.ndarray], targets: np.ndarray, *,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lender_mode: Literal[
        "lender", "none", "largest_neighbor_fixed_degree"
    ] = "lender",
    noise_eps: float = 0.0, noise_seed: int = 79, exact_on_tiny: bool = False,
    legacy_limit: float = _LENDER_SEARCH_LIMIT, use_panel_rule: bool = True,
    panel_weight_mode: Literal[
        "sin", "two_sin2", "unit"
    ] = "sin", edge_only_uncrossed: bool = False,
    panel_order: int = 16, panel_eps: float = _DEFAULT_PANEL_EPS,
    panel_c_eta: float = _DEFAULT_PANEL_C,
    bie_order: int | None = None, gmres_tol: float = 1.0e-11, workers: int = 1,
    reuse_panel_mesh: bool = True,
    kernel: Literal[
        "laplace", "yukawa", "helmholtz"
    ] = "laplace", k_or_kappa: float = 0.0,
    bc_type: Literal["dirichlet", "neumann", "mixed"] = "dirichlet",
    bc_alpha: Callable[[np.ndarray], np.ndarray] | float | None = None,
    bc_beta: Callable[
        [np.ndarray], np.ndarray
    ] | float | None = None, return_gradient: bool = False,
) -> CutCellBVPResult:
    """Solve 3D Laplace, Yukawa, or Helmholtz BVP with Dirichlet/Neumann/Mixed BCs.
    """
    base_mesh = _get_cached_base_mesh(extension, panel_order)
    b_max = max(
        float(
            np.max(np.abs(np.asarray(boundary_fn(base_mesh.nodes.reshape(-1, 3)))))
        ),
        1.0e-30
    )
    ext_res = extension.extend(
        rhs_fn, lender_mode=lender_mode, noise_eps=noise_eps, noise_seed=noise_seed,
        exact_on_tiny=exact_on_tiny, legacy_limit=legacy_limit,
        potential_scale_m=b_max,
    )
    faces = _get_cached_face_index(extension)
    if use_panel_rule:
        p_cache = _get_ext_cache(extension, "_refined_panel_mesh_cache")
        p_key = (int(panel_order), str(panel_weight_mode), bool(edge_only_uncrossed))
        start_m = p_cache[p_key] if (
            reuse_panel_mesh and p_key in p_cache and p_cache[p_key].n_panels <= 2
            * base_mesh.n_panels
        ) else base_mesh
        pan_res = adapt_panels_by_face_jumps(
            start_m, faces, ext_res.density_filled, b_max=b_max,
            eta_abs=ext_res.eta_abs,
            eps=panel_eps, c_eta=panel_c_eta, weight_mode=panel_weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
        if start_m is not base_mesh:
            pan_res = replace(pan_res, n_base_panels=base_mesh.n_panels)
        if reuse_panel_mesh and pan_res.mesh.n_panels <= 2 * base_mesh.n_panels:
            p_cache[p_key] = pan_res.mesh
    else:
        th_b, _, _ = compute_panel_jump_indicator(
            base_mesh, faces, ext_res.density_filled, weight_mode=panel_weight_mode
        )
        pan_res = PanelRefinementResult(
            base_mesh, th_b, max(
                panel_eps * b_max, panel_c_eta * ext_res.eta_abs
            ), base_mesh.n_panels,
            base_mesh.n_panels, 0, bool(
                float(th_b.max()) > 1.0e-8 * b_max
            ) if len(th_b) else False,
        )

    solve_mesh = pan_res.mesh
    if bie_order is not None and int(bie_order) != solve_mesh.order:
        b_cache = _get_ext_cache(extension, "_bie_order_mesh_cache")
        b_key = (solve_mesh.panel_fingerprint(), int(bie_order))
        if (cached_b := b_cache.get(b_key)) is None:
            cached_b = extension.surface.build_panel_mesh(
                solve_mesh.charts, solve_mesh.boxes, order=int(bie_order),
                levels=solve_mesh.levels
            )
            if len(b_cache) >= 4:
                b_cache.pop(next(iter(b_cache)))
            b_cache[b_key] = cached_b
        solve_mesh = cached_b

    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    phi_tgt, v_tgt, d_tgt, grad_tgt, iters = _solve_surface_and_combine(
        solve_mesh, ext_res.leaf_lower, ext_res.leaf_h, ext_res.density_filled,
        boundary_fn, tgt_pts,
        kernel=kernel, k_or_kappa=k_or_kappa, bc_type=bc_type, bc_alpha=bc_alpha,
        bc_beta=bc_beta,
        return_gradient=return_gradient, gmres_tol=gmres_tol, workers=workers,
    )

    rel_err = max_abs = None
    m_scale = max(float(np.max(np.abs(phi_tgt))) if len(phi_tgt) else b_max, 1.0e-30)
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(tgt_pts)).reshape(-1)
        m_scale = max(float(np.max(np.abs(u_ex))), b_max, 1.0e-30)
        diff = phi_tgt - u_ex
        if bc_type == "neumann" and kernel.lower() == "laplace" and len(diff) > 0:
            diff = diff - np.mean(diff)
        max_abs = float(np.max(np.abs(diff)))
        rel_err = max_abs / m_scale

    return CutCellBVPResult(
        phi_tgt, v_tgt, d_tgt, rel_err, max_abs, m_scale, ext_res, pan_res, iters,
        grad_tgt
    )


solve_cutcell_bvp = solve_cutcell_laplace_bvp


def adaptive_volume_potential_at_points(
    result: AdaptiveExtensionResult | LocalExtensionResult, targets: np.ndarray, *,
    fmm_tol: float = 1.0e-12, workers: int = 1, kernel: Literal[
        "laplace", "yukawa", "helmholtz"
    ] = "laplace",
    k_or_kappa: float = 0.0, return_gradient: bool = False,
) -> Any:
    """Evaluate 3D Laplace/Yukawa/Helmholtz volume potential on adaptive or uniform
    leaves."""
    return _eval_volume_potential_multilevel(
        result.leaf_lower, result.leaf_h, result.density_filled, targets,
        fmm_tol=fmm_tol, workers=workers, kernel=kernel, k_or_kappa=k_or_kappa,
        return_gradient=return_gradient,
    )


def solve_adaptive_cutcell_laplace_bvp(
    surface: ParametricSurface3D, extension_result: AdaptiveExtensionResult,
    boundary_fn: Callable[[np.ndarray], np.ndarray], targets: np.ndarray, *,
    panel_side: float | None = None, bie_order: int = 10, gmres_tol: float = 1.0e-11,
    workers: int = 1,
    use_panel_rule: bool = True, panel_weight_mode: Literal[
        "sin", "two_sin2", "unit"
    ] = "sin",
    edge_only_uncrossed: bool = False, panel_order: int = 16,
    panel_eps: float = _DEFAULT_PANEL_EPS,
    panel_c_eta: float = _DEFAULT_PANEL_C, kernel: Literal[
        "laplace", "yukawa", "helmholtz"
    ] = "laplace",
    k_or_kappa: float = 0.0, bc_type: Literal[
        "dirichlet", "neumann", "mixed"
    ] = "dirichlet",
    bc_alpha: Callable[[np.ndarray], np.ndarray] | float | None = None,
    bc_beta: Callable[
        [np.ndarray], np.ndarray
    ] | float | None = None, return_gradient: bool = False,
) -> Any:
    """Solve 3D BVP on an adaptive 2:1 balanced extension with optional panel
    refinement."""
    side = 2.0 * float(
        np.min(extension_result.leaf_h)
    ) if panel_side is None else float(panel_side)
    if use_panel_rule:
        base_m = surface.build_base_panels(side, order=int(panel_order))
        b_max = max(
            float(
                np.max(np.abs(np.asarray(boundary_fn(base_m.nodes.reshape(-1, 3)))))
            ),
            1.0e-30
        )
        faces = FaceJumpIndex.from_adaptive_leaves(
            extension_result.leaf_lower, extension_result.leaf_h
        )
        pan_res = adapt_panels_by_face_jumps(
            base_m, faces, extension_result.density_filled, b_max=b_max,
            eta_abs=extension_result.eta_abs,
            eps=panel_eps, c_eta=panel_c_eta, weight_mode=panel_weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
        mesh = (
            surface.build_panel_mesh(
                pan_res.mesh.charts, pan_res.mesh.boxes, order=int(bie_order),
                levels=pan_res.mesh.levels
            )
            if int(bie_order) != pan_res.mesh.order else pan_res.mesh
        )
    else:
        mesh = surface.build_base_panels(side, order=int(bie_order))

    phi_tgt, _, _, grad_tgt, iters = _solve_surface_and_combine(
        mesh, extension_result.leaf_lower, extension_result.leaf_h,
        extension_result.density_filled,
        boundary_fn, np.atleast_2d(np.asarray(targets, dtype=np.float64)),
        kernel=kernel, k_or_kappa=k_or_kappa, bc_type=bc_type, bc_alpha=bc_alpha,
        bc_beta=bc_beta,
        return_gradient=return_gradient, gmres_tol=gmres_tol, workers=workers,
    )
    return (phi_tgt, grad_tgt, iters) if return_gradient else (phi_tgt, iters)
