# SPDX-License-Identifier: MIT
"""Multilevel volume potential with cached exact+ring rows and cut-cell BVPs."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core import basis as _cb, greens as _cg
from volumential.fmm._cutcell_core.geometry import (
    FaceJumpIndex,
    PanelRefinementResult,
    ParametricSurface3D,
    SurfacePanelMesh,
    adapt_panels_by_face_jumps,
    compute_panel_jump_indicator,
)
from volumential.fmm._cutcell_core.surface_bie import (
    _eval_double_layer_interior,
    _eval_single_layer_interior,
    _solve_surface_double_layer_bie,
    _solve_surface_slp_bie,
)
from volumential.fmm._cutcell_core.volpot_kernels import (
    _get_volpot_stages,
    apply_exact_rows_compiled,
    build_ring_delta_rows_512_compiled,
    eval_upsampled_ring_compiled,
    subtract_naive_8pt_compiled,
)
from volumential.mesh._uniform_boxes import (
    NODES_PER_BOX as _NODES_PER_BOX,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    W as _W8,
    tensor_points as _tensor_points,
)
from volumential.tables.identity import identity_cardinal_rows


if TYPE_CHECKING:
    from .extension_adaptive import AdaptiveExtensionResult
    from .extension_grid import LocalCutCellExtension, LocalExtensionResult

_RING_SPECS = ((20, 0.35, 0.5), (16, 0.5, 1.0), (12, 1.0, 1.5), (10, 1.5, 2.0))
_NEAR_FIELD_PRESETS: dict[
    str, tuple[float, tuple[tuple[int, float, float], ...]]
] = {
    "standard": (0.35, _RING_SPECS),
    "fast": (0.25, ((20, 0.25, 0.5), (16, 0.5, 1.0), (12, 1.0, 1.5))),
}
_ULTRA_NEAR_REL_TOL, _EXACT_ROW_CHUNK = 3.0e-6, 4096
_MAX_VOLPOT_CACHE_ENTRIES, _MAX_VOLPOT_CACHE_BYTES = 2, 1_000_000_000
_MAX_TGT_CACHE_ENTRIES, _MAX_TGT_CACHE_BYTES = 4, 32_000_000
_W8_3D = np.einsum("i,j,k->ijk", _W8, _W8, _W8).ravel() / 8.0
_W8_SCALED = _cb._f64(_W8_3D / (4.0 * math.pi))


@dataclass(frozen=True)
class _RingPlan:
    order_q: int
    tgt_ptr: np.ndarray
    pair_bi: np.ndarray
    used_boxes: np.ndarray
    pair_slot: np.ndarray
    delta_rows: np.ndarray | None = None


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
_VOLPOT_TGT_CACHE: OrderedDict[str, _VolPotNearPlan] = OrderedDict()


def clear_volpot_near_cache() -> None:
    """Clear the cached geometry-only volume-potential near-field plans."""
    _VOLPOT_NEAR_CACHE.clear()
    _VOLPOT_TGT_CACHE.clear()


def _box_nodes_3d(bn: np.ndarray) -> np.ndarray:
    b3 = bn if bn.ndim == 3 else bn[None]
    out = np.empty((len(b3), _Q, _Q, _Q, 3), float)
    out[..., 0] = b3[:, 0, :, None, None]
    out[..., 1] = b3[:, 1, None, :, None]
    out[..., 2] = b3[:, 2, None, None, :]
    return out.reshape(-1, 3) if bn.ndim == 3 else out.reshape(_NODES_PER_BOX, 3)


def _resample_weighted(
    f_arr: np.ndarray, box_idx: np.ndarray, q: int
) -> tuple[np.ndarray, np.ndarray]:
    g_q, w_q = _cb._cached_leggauss(q)
    mat = legvander(g_q, _Q - 1) @ _cb._LEG_VANDER_8_INV
    arr = f_arr[box_idx].reshape(-1, _Q, _Q, _Q)
    for _ in range(3):
        arr = np.tensordot(arr, mat, axes=([1], [1]))
    w_q3 = np.einsum("i,j,k->ijk", w_q, w_q, w_q).ravel() / 8.0
    return g_q, arr.reshape(len(box_idx), -1) * w_q3[None]


def _pairs_to_csr(
    n_tgt: int, ti_p: list[np.ndarray], bi_p: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    if not ti_p:
        return np.zeros(n_tgt + 1, np.int64), np.zeros(0, np.int64)
    ti, bi = np.concatenate(ti_p), np.concatenate(bi_p)
    ord_i = np.argsort(ti, kind="stable")
    ptr = np.zeros(n_tgt + 1, np.int64)
    np.cumsum(np.bincount(ti[ord_i], minlength=n_tgt), out=ptr[1:])
    return ptr, _cb._i64(bi[ord_i])


def _volpot_plan_fingerprint(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray,
    preset: str = "standard", *, cache_ring_weights: bool = True,
) -> str:
    h = hashlib.sha256(f"{preset}:rw{int(bool(cache_ring_weights))}".encode())
    for arr in (lo, hs, tgt):
        a = _cb._f64(arr)
        h.update(str(a.shape).encode() + b":" + a.tobytes())
    return h.hexdigest()


def _build_ring_tier_delta_rows(
    n_tgt: int, rp: _RingPlan, lo: np.ndarray, hs: np.ndarray,
    bn1: np.ndarray, tgt: np.ndarray, row_dtype: Any,
) -> np.ndarray | None:
    if (n_r := len(rp.pair_bi)) == 0:
        return None
    g_q, w_q = _cb._cached_leggauss(rp.order_q)
    wlag = _cb._f64(
        (0.5 * w_q)[:, None] * (legvander(g_q, _Q - 1) @ _cb._LEG_VANDER_8_INV)
    )
    ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(rp.tgt_ptr))
    buf = np.empty((n_r, _NODES_PER_BOX), dtype=row_dtype)
    ok = build_ring_delta_rows_512_compiled(
        ti, rp.pair_bi, tgt, lo, hs, bn1, _cb._f64(0.5 * (g_q + 1.0)),
        wlag, _W8_SCALED, buf,
    )
    return buf if ok else None


def _build_near_field_plan(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray, *,
    precompute_exact_rows: bool = False, cache_ring_weights: bool = True,
    max_bytes: int = _MAX_VOLPOT_CACHE_BYTES,
    near_field_preset: Literal["standard", "fast"] = "standard",
) -> _VolPotNearPlan:
    if near_field_preset not in _NEAR_FIELD_PRESETS:
        raise ValueError(f"unsupported near_field_preset {near_field_preset!r}")
    ex_cut, ring_specs = _NEAR_FIELD_PRESETS[near_field_preset]
    max_gap, n_tgt, n_box = ring_specs[-1][2], len(tgt), len(lo)
    ep, ei = np.zeros(n_tgt + 1, np.int64), np.zeros(0, np.int64)
    if n_tgt == 0 or n_box == 0:
        return _VolPotNearPlan(
            n_tgt, ep, ei, ep, ei,
            tuple(_RingPlan(q, ep, ei, ei, ei) for q, _, _ in ring_specs),
            ei, np.zeros((0, 3)), np.zeros((0, 3)), None, 0,
        )
    cands_all = cKDTree(tgt).query_ball_point(
        lo + 0.5 * hs[:, None], math.sqrt(3.0) * (max_gap + 0.55) * hs
    )
    nv_t, nv_b, ex_t, ex_b = [], [], [], []
    rg_t: list[list[np.ndarray]] = [[] for _ in ring_specs]
    rg_b: list[list[np.ndarray]] = [[] for _ in ring_specs]
    u_ti, u_pos, u_del = [], [], []
    for b, cands in enumerate(cands_all):
        if not cands:
            continue
        ti, hb = np.asarray(cands, np.int64), float(hs[b])
        u_rel = (tgt[ti] - lo[b][None]) / hb
        gap = np.max(np.maximum(np.maximum(-u_rel, u_rel - 1.0), 0.0), axis=1)
        if not (nm := gap < max_gap).any():
            continue
        ti, u_rel, gap = ti[nm], u_rel[nm], gap[nm]
        if (in_b := gap == 0.0).any():
            t_in, ur_in = ti[in_b], u_rel[in_b]
            bn = lo[b][:, None] + hb * _UNIT_NODES[None]
            y_s = np.column_stack([
                bn[a, np.argmin(np.abs(ur_in[:, a : a + 1] - _UNIT_NODES), 1)]
                for a in range(3)
            ])
            delta = tgt[t_in] - y_s
            d2 = np.sum(delta * delta, axis=1)
            if (mu := (d2 > 0.0) & (d2 <= (_ULTRA_NEAR_REL_TOL * hb) ** 2)).any():
                u_ti.append(t_in[mu])
                u_pos.append(y_s[mu])
                u_del.append(delta[mu])
        if (me := gap < ex_cut).any():
            ex_t.append(ti[me])
            ex_b.append(np.full(int(me.sum()), b, np.int64))
        for ri, (_, lo_g, hi_g) in enumerate(ring_specs):
            if (mq := (gap >= lo_g) & (gap < hi_g)).any():
                rg_t[ri].append(ti[mq])
                rg_b[ri].append(np.full(int(mq.sum()), b, np.int64))
        nv_t.append(ti)
        nv_b.append(np.full(len(ti), b, np.int64))
    nv_ptr, nv_bi = _pairs_to_csr(n_tgt, nv_t, nv_b)
    ex_ptr, ex_bi = _pairs_to_csr(n_tgt, ex_t, ex_b)
    r_plans: list[_RingPlan] = []
    for ri, (q, _, _) in enumerate(ring_specs):
        rp_p, rb = _pairs_to_csr(n_tgt, rg_t[ri], rg_b[ri])
        ub, inv = np.unique(rb, return_inverse=True) if len(rb) else (ei, ei)
        r_plans.append(_RingPlan(q, rp_p, rb, _cb._i64(ub), _cb._i64(inv)))
    if u_ti:
        ui = np.concatenate(u_ti)
        sp, sd = np.concatenate(u_pos, 0), np.concatenate(u_del, 0)
        _, uf = np.unique(ui, return_index=True)
        ultra_i = _cb._i64(ui[uf])
        snap_p, snap_d = _cb._f64(sp[uf]), _cb._f64(sd[uf])
    else:
        ultra_i, snap_p, snap_d = ei, np.zeros((0, 3)), np.zeros((0, 3))
    ex_rows: np.ndarray | None = None
    ex_bytes, n_ex = 0, len(ex_bi)
    if precompute_exact_rows and n_ex > 0 and n_ex * _NODES_PER_BOX * 8 <= max_bytes:
        ex_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(ex_ptr))
        buf = np.empty((n_ex, _NODES_PER_BOX), float)
        for st in range(0, n_ex, _EXACT_ROW_CHUNK):
            en = min(st + _EXACT_ROW_CHUNK, n_ex)
            eb = ex_bi[st:en]
            buf[st:en] = identity_cardinal_rows(
                (tgt[ex_ti[st:en]] - lo[eb]) / hs[eb, None], _Q
            )
        ex_rows, ex_bytes = buf, int(buf.nbytes)
    if precompute_exact_rows and cache_ring_weights and len(ultra_i) == 0:
        bn1 = _cb._f64(lo[:, :, None] + hs[:, None, None] * _UNIT_NODES[None, None])
        for ri, rp in enumerate(r_plans):
            if (n_r := len(rp.pair_bi)) == 0:
                continue
            rdt = np.float64 if rp.order_q >= 16 else np.float32
            if ex_bytes + n_r * _NODES_PER_BOX * np.dtype(rdt).itemsize > max_bytes:
                continue
            if (dr := _build_ring_tier_delta_rows(
                n_tgt, rp, lo, hs, bn1, tgt, rdt
            )) is not None:
                r_plans[ri] = replace(rp, delta_rows=dr)
                ex_bytes += int(dr.nbytes)
    return _VolPotNearPlan(
        n_tgt, nv_ptr, nv_bi, ex_ptr, ex_bi, tuple(r_plans),
        ultra_i, snap_p, snap_d, ex_rows, ex_bytes,
    )


def _get_or_build_cached_near_plan(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray,
    near_field_preset: Literal["standard", "fast"] = "standard", *,
    cache_ring_weights: bool = True,
    cache: OrderedDict[str, _VolPotNearPlan] | None = None,
    max_entries: int = _MAX_VOLPOT_CACHE_ENTRIES,
    max_bytes: int = _MAX_VOLPOT_CACHE_BYTES,
) -> _VolPotNearPlan:
    store = _VOLPOT_NEAR_CACHE if cache is None else cache
    key = _volpot_plan_fingerprint(
        lo, hs, tgt, near_field_preset, cache_ring_weights=cache_ring_weights
    )
    if (cached := store.get(key)) is not None:
        store.move_to_end(key)
        return cached
    plan = _build_near_field_plan(
        lo, hs, tgt, precompute_exact_rows=True,
        cache_ring_weights=cache_ring_weights, max_bytes=max_bytes,
        near_field_preset=near_field_preset,
    )
    tot = sum(p.exact_bytes for p in store.values())
    while store and (
        len(store) >= max_entries or tot + plan.exact_bytes > max_bytes
    ):
        tot -= store.popitem(last=False)[1].exact_bytes
    store[key] = plan
    return plan


def _accum_grouped_box_pairs(
    slot_ids: np.ndarray, ti_all: np.ndarray, used_boxes: np.ndarray,
    tgt: np.ndarray, lo: np.ndarray, hs: np.ndarray,
    pts_unit: np.ndarray | None, box_nodes_1d: np.ndarray | None,
    weights_by_slot: np.ndarray, out_pot: np.ndarray, out_grad: np.ndarray | None,
    *, kernel: str, param: float, mode: Literal["naive_sub", "ring", "remainder"],
) -> None:
    if len(slot_ids) == 0:
        return
    ord_s = np.argsort(slot_ids, kind="stable")
    sl_s, ti_s = slot_ids[ord_s], ti_all[ord_s]
    uniq_s, starts, cnts = np.unique(sl_s, return_index=True, return_counts=True)
    for sl_r, st, cnt in zip(uniq_s, starts, cnts, strict=True):
        sl, ti = int(sl_r), ti_s[int(st) : int(st + cnt)]
        b, hb = int(used_boxes[sl]), float(hs[int(used_boxes[sl])])
        if box_nodes_1d is not None:
            diff = tgt[ti][:, None] - _box_nodes_3d(box_nodes_1d[b])[None]
            qw = weights_by_slot[sl]
        else:
            assert pts_unit is not None
            diff = (tgt[ti] - lo[b][None])[:, None] - (hb * pts_unit)[None]
            qw = (hb**3) * weights_by_slot[sl]
        if mode == "remainder":
            kv, gv = _cg.eval_sl_regular_remainder(
                np.sqrt(np.sum(diff * diff, 2)),
                diff if out_grad is not None else None, kernel, param,
            )
            out_pot[ti] += kv @ qw
            if out_grad is not None and gv is not None:
                out_grad[ti] += np.einsum("ijk,j->ik", gv, qw)
            continue
        sgn = -1.0 if mode == "naive_sub" else 1.0
        kv = _cg.eval_sl_dl_kernels(diff, None, kernel, param)[0]
        r2_nz = np.sum(diff * diff, 2) > 0.0 if mode == "naive_sub" else None
        if r2_nz is not None:
            kv = np.where(r2_nz, kv, 0.0)
        out_pot[ti] += sgn * (kv @ qw)
        if out_grad is not None:
            gg = _cg.eval_sl_grad_and_dl_grad(diff, None, kernel, param)[0]
            if r2_nz is not None:
                gg = np.where(r2_nz[..., None], gg, 0.0)
            out_grad[ti] += sgn * np.einsum("ijk,j->ik", gg, qw)


def _add_cardinal_grad(
    grad_out: np.ndarray, ti_c: np.ndarray, scale: np.ndarray,
    u_rel: np.ndarray, fb_c: np.ndarray, prefix: str,
) -> None:
    for ax, sfx in enumerate(("Dx", "Dy", "Dz")):
        rows = identity_cardinal_rows(u_rel, _Q, kernel_type=f"{prefix}-{sfx}")
        np.add.at(grad_out[:, ax], ti_c, scale * np.einsum("ij,ij->i", rows, fb_c))


def _eval_ring_compiled(
    ring: _RingPlan, f_arr: np.ndarray, tgt: np.ndarray, lo: np.ndarray,
    hs: np.ndarray, out_pot: np.ndarray, out_grad: np.ndarray | None,
) -> bool:
    q = ring.order_q
    g_q, fb_raw = _resample_weighted(f_arr, ring.used_boxes, q)
    fb_c = _cb._f64((fb_raw / (4.0 * math.pi)).reshape(-1, q, q, q))
    return eval_upsampled_ring_compiled(
        ring.tgt_ptr, ring.pair_bi, ring.pair_slot, tgt, lo, hs,
        0.5 * (g_q + 1.0), fb_c, out_pot, out_grad,
    )


def _apply_near_field_plan(
    plan: _VolPotNearPlan, tgt_true: np.ndarray, tgt_fmm: np.ndarray,
    lo: np.ndarray, hs: np.ndarray, box_nodes_1d: np.ndarray, f_arr: np.ndarray,
    raw_charges_8: np.ndarray, out_pot: np.ndarray, out_grad: np.ndarray | None,
    *, kernel: str = "laplace", k_or_kappa: float = 0.0,
    return_gradient: bool = False,
) -> None:
    if (n_tgt := plan.n_tgt) == 0:
        return
    kern, param, _ = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    is_lap = kern == "laplace"
    if (
        is_lap and not return_gradient and len(plan.ultra_idx) == 0
        and _get_volpot_stages() is not None
        and (len(plan.exact_bi) == 0 or plan.exact_rows is not None)
        and any(r.delta_rows is not None for r in plan.ring_plans)
    ):
        c8_s = _cb._f64(raw_charges_8 / (4.0 * math.pi))
        if len(plan.exact_bi):
            assert plan.exact_rows is not None
            subtract_naive_8pt_compiled(
                plan.exact_ptr, plan.exact_bi, tgt_fmm, box_nodes_1d, c8_s, out_pot
            )
            apply_exact_rows_compiled(
                plan.exact_ptr, plan.exact_bi, hs, plan.exact_rows, f_arr, out_pot
            )
        for ring in plan.ring_plans:
            if len(ring.pair_bi) == 0:
                continue
            if ring.delta_rows is not None:
                apply_exact_rows_compiled(
                    ring.tgt_ptr, ring.pair_bi, hs, ring.delta_rows, f_arr, out_pot
                )
            else:
                subtract_naive_8pt_compiled(
                    ring.tgt_ptr, ring.pair_bi, tgt_fmm, box_nodes_1d, c8_s, out_pot
                )
                _eval_ring_compiled(ring, f_arr, tgt_true, lo, hs, out_pot, None)
        return
    need_g = return_gradient or len(plan.ultra_idx) > 0
    grad_sub = out_grad if (out_grad is not None and need_g) else None
    t_idx = np.arange(n_tgt, dtype=np.int64)
    if not (is_lap and subtract_naive_8pt_compiled(
        plan.naive_ptr, plan.naive_bi, tgt_fmm, box_nodes_1d,
        _cb._f64(raw_charges_8 / (4.0 * math.pi)), out_pot, grad_sub,
    )):
        _accum_grouped_box_pairs(
            plan.naive_bi, np.repeat(t_idx, np.diff(plan.naive_ptr)),
            np.arange(len(lo), dtype=np.int64), tgt_fmm, lo, hs, None, box_nodes_1d,
            raw_charges_8, out_pot, grad_sub,
            kernel=kern, param=param, mode="naive_sub",
        )
    if len(plan.ultra_idx) > 0 and out_grad is not None:
        out_pot[plan.ultra_idx] += np.einsum(
            "ij,ij->i", out_grad[plan.ultra_idx], plan.snap_delta
        )
    grad_near = out_grad if return_gradient else None
    for ring in plan.ring_plans:
        if len(ring.pair_bi) == 0 or (
            is_lap and _eval_ring_compiled(
                ring, f_arr, tgt_true, lo, hs, out_pot, grad_near
            )
        ):
            continue
        g_q, fb_raw = _resample_weighted(f_arr, ring.used_boxes, ring.order_q)
        _accum_grouped_box_pairs(
            ring.pair_slot, np.repeat(t_idx, np.diff(ring.tgt_ptr)), ring.used_boxes,
            tgt_true, lo, hs, _tensor_points(0.5 * (g_q + 1.0)), None, fb_raw,
            out_pot, grad_near, kernel=kern, param=param, mode="ring",
        )
    if (n_ex := len(plan.exact_bi)) == 0:
        return
    if (
        plan.exact_rows is not None and is_lap and not return_gradient
        and apply_exact_rows_compiled(
            plan.exact_ptr, plan.exact_bi, hs, plan.exact_rows, f_arr, out_pot
        )
    ):
        return
    ex_ti = np.repeat(t_idx, np.diff(plan.exact_ptr))
    c0 = (-param if kern == "yukawa" else 1j * param) / (4.0 * math.pi)
    c_bih = -(param * param) if kern == "yukawa" else (param * param)
    box_int = (hs**3) * (f_arr @ _W8_3D) if not is_lap else None
    for st in range(0, n_ex, _EXACT_ROW_CHUNK):
        en = min(st + _EXACT_ROW_CHUNK, n_ex)
        ti_c, bi_c = ex_ti[st:en], plan.exact_bi[st:en]
        hb_c, fb_c = hs[bi_c], f_arr[bi_c]
        u_rel = (tgt_true[ti_c] - lo[bi_c]) / hb_c[:, None]
        rows = (
            plan.exact_rows[st:en] if plan.exact_rows is not None
            else identity_cardinal_rows(u_rel, _Q)
        )
        np.add.at(out_pot, ti_c, (hb_c**2) * np.einsum("ij,ij->i", rows, fb_c))
        if return_gradient and grad_near is not None:
            _add_cardinal_grad(grad_near, ti_c, hb_c, u_rel, fb_c, "Laplace")
        if not is_lap:
            assert box_int is not None
            br = identity_cardinal_rows(u_rel, _Q, kernel_type="Biharmonic")
            bt = c0 * box_int[bi_c] + c_bih * (hb_c**4) * np.einsum(
                "ij,ij->i", br, fb_c
            )
            np.add.at(out_pot, ti_c, bt)
            if return_gradient and grad_near is not None:
                _add_cardinal_grad(
                    grad_near, ti_c, c_bih * (hb_c**3), u_rel, fb_c, "Biharmonic"
                )
    if not is_lap:
        ub, inv_b = np.unique(plan.exact_bi, return_inverse=True)
        g_r, fb_rem = _resample_weighted(f_arr, ub, 10)
        _accum_grouped_box_pairs(
            inv_b, ex_ti, ub, tgt_true, lo, hs, _tensor_points(0.5 * (g_r + 1.0)),
            None, fb_rem, out_pot, grad_near,
            kernel=kern, param=param, mode="remainder",
        )


def _eval_volume_potential_multilevel(
    leaf_lower: np.ndarray, leaf_h: np.ndarray, density: np.ndarray,
    targets: np.ndarray, *, fmm_tol: float = 1.0e-12, workers: int = 1,
    cache_prefix_len: int = 0,
    kernel: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    k_or_kappa: float = 0.0, return_gradient: bool = False,
    near_field_preset: Literal["standard", "fast"] = "standard",
    cache_ring_weights: bool = True,
) -> Any:
    _ = workers
    kern, param, dtype = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    if np.iscomplexobj(density):
        if kern != "helmholtz":
            raise TypeError(f"complex density requires helmholtz, got {kernel!r}")
        kw: dict[str, Any] = {
            "fmm_tol": fmm_tol, "workers": workers,
            "cache_prefix_len": cache_prefix_len, "kernel": kernel,
            "k_or_kappa": k_or_kappa, "return_gradient": return_gradient,
            "near_field_preset": near_field_preset,
            "cache_ring_weights": cache_ring_weights,
        }
        re = _eval_volume_potential_multilevel(
            leaf_lower, leaf_h, np.real(density), targets, **kw
        )
        im = _eval_volume_potential_multilevel(
            leaf_lower, leaf_h, np.imag(density), targets, **kw
        )
        return (re[0] + 1j * im[0], re[1] + 1j * im[1]) if return_gradient else (
            re + 1j * im
        )
    lo, hs = _cb._f64(leaf_lower).reshape(-1, 3), _cb._f64(leaf_h).reshape(-1)
    f_arr = _cb._f64(density).reshape(-1, _NODES_PER_BOX)
    tgt = _cb._f64(np.atleast_2d(np.asarray(targets, float)))
    n_tgt, out = len(tgt), np.zeros(len(tgt), dtype)
    used = np.flatnonzero(np.any(f_arr != 0.0, 1)) if len(lo) else np.zeros(0, int)
    if n_tgt == 0 or len(used) == 0:
        return (out, np.zeros((n_tgt, 3), dtype)) if return_gradient else out
    n_pref = max(0, min(int(cache_prefix_len), n_tgt))
    if n_pref == 0:
        lo_u, hs_u, f_u = (
            _cb._f64(lo[used]), _cb._f64(hs[used]), _cb._f64(f_arr[used])
        )
        plans = [(
            slice(0, n_tgt),
            _build_near_field_plan(
                lo_u, hs_u, tgt, near_field_preset=near_field_preset
            ),
        )]
    else:
        lo_u, hs_u, f_u = lo, hs, f_arr
        plans = [(
            slice(0, n_pref),
            _get_or_build_cached_near_plan(
                lo_u, hs_u, tgt[:n_pref], near_field_preset,
                cache_ring_weights=cache_ring_weights,
            ),
        )]
        if n_pref < n_tgt:
            rp_rem = (
                _get_or_build_cached_near_plan(
                    lo_u, hs_u, tgt[n_pref:], near_field_preset,
                    cache_ring_weights=cache_ring_weights,
                    cache=_VOLPOT_TGT_CACHE, max_entries=_MAX_TGT_CACHE_ENTRIES,
                    max_bytes=_MAX_TGT_CACHE_BYTES,
                )
                if n_tgt - n_pref <= 4096
                else _build_near_field_plan(
                    lo_u, hs_u, tgt[n_pref:], near_field_preset=near_field_preset
                )
            )
            plans.append((slice(n_pref, n_tgt), rp_rem))
    has_u = any(len(pl.ultra_idx) > 0 for _, pl in plans)
    tgt_fmm = tgt.copy() if has_u else tgt
    if has_u:
        for sl, pl in plans:
            if len(pl.ultra_idx) > 0:
                tgt_fmm[sl][pl.ultra_idx] = pl.snap_pos
    bn1 = _cb._f64(lo_u[:, :, None] + hs_u[:, None, None] * _UNIT_NODES[None, None])
    src_pts = _box_nodes_3d(bn1)
    rc8 = _cb._f64(f_u * (hs_u**3)[:, None] * _W8_3D[None])
    need_g = return_gradient or has_u
    pot_all, g_raw = _cg.eval_global_point_or_dipole(
        src_pts, tgt_fmm, charges=rc8.reshape(-1), kernel=kern, k_or_kappa=param,
        pg=2 if need_g else 1, fmm_tol=fmm_tol, cache_fmm=(n_pref > 0),
    )
    out[:] = pot_all
    g_far = (
        np.ascontiguousarray(g_raw, dtype)
        if (need_g and g_raw is not None) else None
    )
    del src_pts
    for sl, pl in plans:
        _apply_near_field_plan(
            pl, tgt[sl], tgt_fmm[sl], lo_u, hs_u, bn1, f_u, rc8, out[sl],
            None if g_far is None else g_far[sl],
            kernel=kern, k_or_kappa=param, return_gradient=return_gradient,
        )
    if return_gradient:
        assert g_far is not None
        return out, g_far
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
    w: Callable[[np.ndarray], np.ndarray] | float | None,
    pts: np.ndarray, default: float,
) -> np.ndarray:
    if w is None:
        return np.full(len(pts), default, float)
    return (
        np.asarray(w(pts), float).reshape(-1)
        if callable(w) else np.full(len(pts), float(w))
    )


def _solve_surface_and_combine(
    solve_mesh: SurfacePanelMesh, leaf_lower: np.ndarray, leaf_h: np.ndarray,
    density_filled: np.ndarray, boundary_fn: Callable[[np.ndarray], np.ndarray],
    tgt_pts: np.ndarray, *, kernel: Literal["laplace", "yukawa", "helmholtz"],
    k_or_kappa: float, bc_type: Literal["dirichlet", "neumann", "mixed"],
    bc_alpha: Callable[[np.ndarray], np.ndarray] | float | None,
    bc_beta: Callable[[np.ndarray], np.ndarray] | float | None,
    return_gradient: bool, gmres_tol: float, workers: int,
    near_field_preset: Literal["standard", "fast"] = "standard",
    cache_ring_weights: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    s_pts = solve_mesh.nodes.reshape(-1, 3)
    s_nrms = solve_mesh.normals.reshape(-1, 3)
    n_s, need_sg = len(s_pts), bc_type in ("neumann", "mixed")
    v_res = _eval_volume_potential_multilevel(
        leaf_lower, leaf_h, density_filled, np.concatenate([s_pts, tgt_pts]),
        workers=workers, cache_prefix_len=n_s, kernel=kernel,
        k_or_kappa=k_or_kappa, return_gradient=need_sg,
        near_field_preset=near_field_preset, cache_ring_weights=cache_ring_weights,
    )
    if need_sg:
        v_s, v_t = v_res[0][:n_s].copy(), v_res[0][n_s:].copy()
        gv_s, gv_t = v_res[1][:n_s].copy(), v_res[1][n_s:].copy()
    else:
        v_s, v_t, gv_s = v_res[:n_s].copy(), v_res[n_s:].copy(), None
        gv_t = (
            _eval_volume_potential_multilevel(
                leaf_lower, leaf_h, density_filled, tgt_pts, workers=workers,
                kernel=kernel, k_or_kappa=k_or_kappa, return_gradient=True,
                near_field_preset=near_field_preset,
            )[1] if return_gradient else None
        )
    b_s = np.asarray(boundary_fn(s_pts)).reshape(-1)
    if bc_type == "dirichlet":
        dens, iters = _solve_surface_double_layer_bie(
            solve_mesh, b_s - v_s, gmres_tol=gmres_tol,
            kernel=kernel, k_or_kappa=k_or_kappa,
        )
        l_res = _eval_double_layer_interior(
            solve_mesh, dens, tgt_pts, kernel=kernel,
            k_or_kappa=k_or_kappa, return_gradient=return_gradient,
        )
    else:
        assert gv_s is not None
        a_v = np.zeros(n_s) if bc_type == "neumann" else _eval_bc_weight(
            bc_alpha, s_pts, 1.0
        )
        b_v = np.ones(n_s) if bc_type == "neumann" else _eval_bc_weight(
            bc_beta, s_pts, 1.0
        )
        dens, iters = _solve_surface_slp_bie(
            solve_mesh, b_s - a_v * v_s - b_v * np.sum(gv_s * s_nrms, 1),
            bc_type=bc_type, bc_alpha=a_v, bc_beta=b_v,
            gmres_tol=gmres_tol, kernel=kernel, k_or_kappa=k_or_kappa,
        )
        l_res = _eval_single_layer_interior(
            solve_mesh, dens, tgt_pts, kernel=kernel,
            k_or_kappa=k_or_kappa, return_gradient=return_gradient,
        )
    if return_gradient:
        lt, glt = l_res
        assert gv_t is not None
        return v_t + lt, v_t, lt, gv_t + glt, iters
    return v_t + l_res, v_t, l_res, None, iters


def _get_ext_cache(extension: LocalCutCellExtension, attr: str) -> dict[Any, Any]:
    if (cache := getattr(extension, attr, None)) is None:
        cache = {}
        setattr(extension, attr, cache)
    return cache


def _remesh_for_bie(
    surface: ParametricSurface3D, mesh: SurfacePanelMesh,
    bie_order: int | None, cache: dict[Any, Any] | None = None,
) -> SurfacePanelMesh:
    if bie_order is None or int(bie_order) == mesh.order:
        return mesh
    if cache is not None:
        key = (mesh.panel_fingerprint(), int(bie_order))
        if (cb := cache.get(key)) is not None:
            return cb
        cb = surface.build_panel_mesh(
            mesh.charts, mesh.boxes, order=int(bie_order), levels=mesh.levels
        )
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[key] = cb
        return cb
    return surface.build_panel_mesh(
        mesh.charts, mesh.boxes, order=int(bie_order), levels=mesh.levels
    )


def solve_cutcell_laplace_bvp(
    extension: LocalCutCellExtension, rhs_fn: Callable[[np.ndarray], np.ndarray],
    boundary_fn: Callable[[np.ndarray], np.ndarray], targets: np.ndarray, *,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lender_mode: Literal[
        "lender", "none", "largest_neighbor_fixed_degree"
    ] = "lender",
    noise_eps: float = 0.0, noise_seed: int = 79, exact_on_tiny: bool = False,
    legacy_limit: float = _cb._LENDER_SEARCH_LIMIT, use_panel_rule: bool = True,
    panel_weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False, panel_order: int = 16,
    panel_eps: float = _cb._DEFAULT_PANEL_EPS,
    panel_c_eta: float = _cb._DEFAULT_PANEL_C,
    bie_order: int | None = None, gmres_tol: float = 1.0e-11, workers: int = 1,
    reuse_panel_mesh: bool = True,
    kernel: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    k_or_kappa: float = 0.0,
    bc_type: Literal["dirichlet", "neumann", "mixed"] = "dirichlet",
    bc_alpha: Callable[[np.ndarray], np.ndarray] | float | None = None,
    bc_beta: Callable[[np.ndarray], np.ndarray] | float | None = None,
    return_gradient: bool = False,
    near_field_preset: Literal["standard", "fast"] = "standard",
    cache_ring_weights: bool = True,
) -> CutCellBVPResult:
    """Solve 3D Laplace/Yukawa/Helmholtz BVP with Dirichlet/Neumann/Mixed BCs."""
    bm_c = _get_ext_cache(extension, "_base_panel_mesh_cache")
    if (base_m := bm_c.get(int(panel_order))) is None:
        base_m = bm_c[int(panel_order)] = extension.surface.build_base_panels(
            2.0 * extension.h, order=int(panel_order)
        )
    b_max = max(
        float(np.max(np.abs(np.asarray(boundary_fn(base_m.nodes.reshape(-1, 3)))))),
        1e-30,
    )
    ext_res = extension.extend(
        rhs_fn, lender_mode=lender_mode, noise_eps=noise_eps, noise_seed=noise_seed,
        exact_on_tiny=exact_on_tiny, legacy_limit=legacy_limit,
        potential_scale_m=b_max,
    )
    if (faces := getattr(extension, "_face_jump_index_cache", None)) is None:
        faces = FaceJumpIndex(extension.filled_ijk, extension.filled_lo, extension.h)
        extension._face_jump_index_cache = faces  # type: ignore[attr-defined]
    if use_panel_rule:
        p_c = _get_ext_cache(extension, "_refined_panel_mesh_cache")
        p_k = (int(panel_order), str(panel_weight_mode), bool(edge_only_uncrossed))
        can_re = (
            reuse_panel_mesh and p_k in p_c
            and p_c[p_k].n_panels <= 4 * base_m.n_panels
        )
        start_m = p_c[p_k] if can_re else base_m
        pan_res = adapt_panels_by_face_jumps(
            start_m, faces, ext_res.density_filled, b_max=b_max,
            eta_abs=ext_res.eta_abs, eps=panel_eps, c_eta=panel_c_eta,
            weight_mode=panel_weight_mode, edge_only_uncrossed=edge_only_uncrossed,
        )
        if start_m is not base_m:
            pan_res = replace(pan_res, n_base_panels=base_m.n_panels)
        if reuse_panel_mesh and pan_res.mesh.n_panels <= 4 * base_m.n_panels:
            p_c[p_k] = pan_res.mesh
    else:
        th_b = compute_panel_jump_indicator(
            base_m, faces, ext_res.density_filled, weight_mode=panel_weight_mode
        )[0]
        pan_res = PanelRefinementResult(
            base_m, th_b, max(panel_eps * b_max, panel_c_eta * ext_res.eta_abs),
            base_m.n_panels, base_m.n_panels, 0,
            bool(float(th_b.max()) > 1e-8 * b_max) if len(th_b) else False,
        )
    s_mesh = _remesh_for_bie(
        extension.surface, pan_res.mesh, bie_order,
        _get_ext_cache(extension, "_bie_order_mesh_cache"),
    )
    tgt_pts = np.atleast_2d(np.asarray(targets, float))
    phi_t, v_t, d_t, g_t, iters = _solve_surface_and_combine(
        s_mesh, ext_res.leaf_lower, ext_res.leaf_h, ext_res.density_filled,
        boundary_fn, tgt_pts, kernel=kernel, k_or_kappa=k_or_kappa,
        bc_type=bc_type, bc_alpha=bc_alpha, bc_beta=bc_beta,
        return_gradient=return_gradient, gmres_tol=gmres_tol, workers=workers,
        near_field_preset=near_field_preset, cache_ring_weights=cache_ring_weights,
    )
    rel_err = max_abs = None
    m_sc = max(float(np.max(np.abs(phi_t))) if len(phi_t) else b_max, 1e-30)
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(tgt_pts)).reshape(-1)
        m_sc = max(float(np.max(np.abs(u_ex))), b_max, 1e-30)
        diff = phi_t - u_ex
        if bc_type == "neumann" and kernel.lower() == "laplace" and len(diff) > 0:
            diff = diff - np.mean(diff)
        max_abs = float(np.max(np.abs(diff)))
        rel_err = max_abs / m_sc
    return CutCellBVPResult(
        phi_t, v_t, d_t, rel_err, max_abs, m_sc, ext_res, pan_res, iters, g_t
    )


solve_cutcell_bvp = solve_cutcell_laplace_bvp


def adaptive_volume_potential_at_points(
    result: AdaptiveExtensionResult | LocalExtensionResult,
    targets: np.ndarray, *, fmm_tol: float = 1.0e-12, workers: int = 1,
    kernel: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    k_or_kappa: float = 0.0, return_gradient: bool = False,
    near_field_preset: Literal["standard", "fast"] = "standard",
) -> Any:
    """Evaluate 3D Laplace/Yukawa/Helmholtz volume potential on leaves."""
    return _eval_volume_potential_multilevel(
        result.leaf_lower, result.leaf_h, result.density_filled, targets,
        fmm_tol=fmm_tol, workers=workers, kernel=kernel, k_or_kappa=k_or_kappa,
        return_gradient=return_gradient, near_field_preset=near_field_preset,
    )


def solve_adaptive_cutcell_laplace_bvp(
    surface: ParametricSurface3D, extension_result: AdaptiveExtensionResult,
    boundary_fn: Callable[[np.ndarray], np.ndarray], targets: np.ndarray, *,
    panel_side: float | None = None, bie_order: int = 10, gmres_tol: float = 1.0e-11,
    workers: int = 1, use_panel_rule: bool = True,
    panel_weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False, panel_order: int = 16,
    panel_eps: float = _cb._DEFAULT_PANEL_EPS,
    panel_c_eta: float = _cb._DEFAULT_PANEL_C,
    kernel: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    k_or_kappa: float = 0.0,
    bc_type: Literal["dirichlet", "neumann", "mixed"] = "dirichlet",
    bc_alpha: Callable[[np.ndarray], np.ndarray] | float | None = None,
    bc_beta: Callable[[np.ndarray], np.ndarray] | float | None = None,
    return_gradient: bool = False,
    near_field_preset: Literal["standard", "fast"] = "standard",
) -> Any:
    """Solve 3D BVP on an adaptive 2:1 balanced extension."""
    side = (
        2.0 * float(np.min(extension_result.leaf_h))
        if panel_side is None else float(panel_side)
    )
    if use_panel_rule:
        base_m = surface.build_base_panels(side, order=int(panel_order))
        b_v = np.asarray(boundary_fn(base_m.nodes.reshape(-1, 3)))
        b_max = max(float(np.max(np.abs(b_v))), 1e-30)
        faces = FaceJumpIndex.from_adaptive_leaves(
            extension_result.leaf_lower, extension_result.leaf_h
        )
        pan_res = adapt_panels_by_face_jumps(
            base_m, faces, extension_result.density_filled, b_max=b_max,
            eta_abs=extension_result.eta_abs, eps=panel_eps, c_eta=panel_c_eta,
            weight_mode=panel_weight_mode, edge_only_uncrossed=edge_only_uncrossed,
        )
        mesh = _remesh_for_bie(surface, pan_res.mesh, bie_order)
    else:
        mesh = surface.build_base_panels(side, order=int(bie_order))
    phi_t, _, _, grad_t, iters = _solve_surface_and_combine(
        mesh, extension_result.leaf_lower, extension_result.leaf_h,
        extension_result.density_filled, boundary_fn,
        np.atleast_2d(np.asarray(targets, float)),
        kernel=kernel, k_or_kappa=k_or_kappa, bc_type=bc_type,
        bc_alpha=bc_alpha, bc_beta=bc_beta, return_gradient=return_gradient,
        gmres_tol=gmres_tol, workers=workers, near_field_preset=near_field_preset,
    )
    return (phi_t, grad_t, iters) if return_gradient else (phi_t, iters)
