# SPDX-License-Identifier: MIT
"""Multilevel volume potential and uniform/adaptive Laplace BVP drivers.

Evaluates the 3D Laplace volume potential on uniform and adaptive octree
leaf grids and couples extended sources with jump-adapted surface panel
meshes and the double-layer BIE solver to solve the interior Dirichlet
problem.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
)
from volumential.fmm.cutcell_local_fit._volpot_kernels import (
    apply_exact_rows_compiled,
    eval_upsampled_ring_compiled,
    subtract_naive_8pt_compiled,
)
from volumential.fmm.cutcell_local_fit.adaptive import AdaptiveExtensionResult
from volumential.fmm.cutcell_local_fit.basis import (
    _DEFAULT_PANEL_C,
    _DEFAULT_PANEL_EPS,
    _LEG_VANDER_8_INV,
    _LENDER_SEARCH_LIMIT,
    _cached_leggauss,
)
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
    _solve_surface_double_layer_bie,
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


@dataclass(frozen=True)
class _RingPlan:
    """CSR target-to-box pairs for one upsampled Gauss ring."""

    order_q: int
    tgt_ptr: np.ndarray
    pair_bi: np.ndarray
    used_boxes: np.ndarray
    pair_slot: np.ndarray


@dataclass(frozen=True)
class _VolPotNearPlan:
    """Geometry-only near-field plan for one ``(leaves, targets)`` pair."""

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
    """Resample ``(n_box, 512)`` degree-7 leaf polynomials onto ``m^3`` 1D nodes."""
    mat = legvander(target_nodes_1d, _Q - 1) @ _LEG_VANDER_8_INV  # (m, 8)
    arr = f_boxes.reshape(-1, _Q, _Q, _Q)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, 8, 8, m)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, 8, m, m)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, m, m, m)
    return arr.reshape(len(f_boxes), -1)


def _pairs_to_csr(
    n_tgt: int,
    ti_parts: list[np.ndarray],
    bi_parts: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``(target, box)`` pair chunks into target-major CSR arrays."""
    if not ti_parts:
        return np.zeros(n_tgt + 1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ti = np.concatenate(ti_parts)
    bi = np.concatenate(bi_parts)
    order = np.argsort(ti, kind="stable")
    ti = ti[order]
    bi = bi[order]
    counts = np.bincount(ti, minlength=n_tgt)
    ptr = np.empty(n_tgt + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(counts, out=ptr[1:])
    return ptr, np.ascontiguousarray(bi, dtype=np.int64)


def _volpot_plan_fingerprint(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray
) -> str:
    """Return a SHA-256 fingerprint of leaf geometry and target coordinates."""
    h = hashlib.sha256()
    for arr in (
        np.ascontiguousarray(lo, dtype=np.float64),
        np.ascontiguousarray(hs, dtype=np.float64),
        np.ascontiguousarray(tgt, dtype=np.float64),
    ):
        h.update(str(arr.shape).encode("ascii"))
        h.update(b":")
        h.update(arr.tobytes())
    return h.hexdigest()


def _build_near_field_plan(
    lo: np.ndarray,
    hs: np.ndarray,
    tgt: np.ndarray,
    *,
    precompute_exact_rows: bool = False,
) -> _VolPotNearPlan:
    """Build target-major CSR near-field pairs and detect ultra-near targets."""
    n_tgt = len(tgt)
    n_box = len(lo)
    if n_tgt == 0 or n_box == 0:
        empty_ptr = np.zeros(n_tgt + 1, dtype=np.int64)
        empty_i64 = np.zeros(0, dtype=np.int64)
        empty_rings = tuple(
            _RingPlan(q, empty_ptr, empty_i64, empty_i64, empty_i64)
            for q, _, _ in _RING_SPECS
        )
        return _VolPotNearPlan(
            n_tgt=n_tgt,
            naive_ptr=empty_ptr,
            naive_bi=empty_i64,
            exact_ptr=empty_ptr,
            exact_bi=empty_i64,
            ring_plans=empty_rings,
            ultra_idx=empty_i64,
            snap_pos=np.zeros((0, 3), dtype=np.float64),
            snap_delta=np.zeros((0, 3), dtype=np.float64),
            exact_rows=None,
            exact_bytes=0,
        )

    tgt_tree = cKDTree(tgt)
    centers = lo + 0.5 * hs[:, None]
    cand_lists = tgt_tree.query_ball_point(centers, math.sqrt(3.0) * 2.55 * hs)

    naive_ti_parts: list[np.ndarray] = []
    naive_bi_parts: list[np.ndarray] = []
    exact_ti_parts: list[np.ndarray] = []
    exact_bi_parts: list[np.ndarray] = []
    ring_ti_parts: list[list[np.ndarray]] = [[] for _ in _RING_SPECS]
    ring_bi_parts: list[list[np.ndarray]] = [[] for _ in _RING_SPECS]

    ultra_ti_parts: list[np.ndarray] = []
    ultra_pos_parts: list[np.ndarray] = []
    ultra_delta_parts: list[np.ndarray] = []

    for b in range(n_box):
        cand = cand_lists[b]
        if not cand:
            continue
        ti = np.asarray(cand, dtype=np.int64)
        hb = float(hs[b])
        u_rel = (tgt[ti] - lo[b][None, :]) / hb
        gap = np.max(np.maximum(np.maximum(-u_rel, u_rel - 1.0), 0.0), axis=1)
        near_m = gap < 2.0
        if not near_m.any():
            continue
        ti = ti[near_m]
        u_rel = u_rel[near_m]
        gap = gap[near_m]

        naive_ti_parts.append(ti)
        naive_bi_parts.append(np.full(len(ti), b, dtype=np.int64))

        # Detect targets strictly inside box b within 1e-6 h of an 8^3 Gauss node.
        # Since _UNIT_NODES lie in [0.0198, 0.9802], any such target has gap == 0.
        in_box = gap == 0.0
        if in_box.any():
            ti_in = ti[in_box]
            ur_in = u_rel[in_box]
            j0 = np.argmin(np.abs(ur_in[:, 0:1] - _UNIT_NODES[None, :]), axis=1)
            j1 = np.argmin(np.abs(ur_in[:, 1:2] - _UNIT_NODES[None, :]), axis=1)
            j2 = np.argmin(np.abs(ur_in[:, 2:3] - _UNIT_NODES[None, :]), axis=1)
            # Bit-for-bit identical 1D node coordinates as Step 1 src_pts
            b_nodes_1d = lo[b][:, None] + hb * _UNIT_NODES[None, :]
            y_s = np.column_stack(
                (b_nodes_1d[0, j0], b_nodes_1d[1, j1], b_nodes_1d[2, j2])
            )
            delta = tgt[ti_in] - y_s
            d2_phys = np.sum(delta * delta, axis=1)
            thresh2 = (_ULTRA_NEAR_REL_TOL * hb) ** 2
            m_u = (d2_phys > 0.0) & (d2_phys <= thresh2)
            if m_u.any():
                ultra_ti_parts.append(ti_in[m_u])
                ultra_pos_parts.append(y_s[m_u])
                ultra_delta_parts.append(delta[m_u])

        m_ex = gap < 0.35
        if m_ex.any():
            exact_ti_parts.append(ti[m_ex])
            exact_bi_parts.append(np.full(int(np.sum(m_ex)), b, dtype=np.int64))

        for r_idx, (_, lo_g, hi_g) in enumerate(_RING_SPECS):
            m_q = (gap >= lo_g) & (gap < hi_g)
            if m_q.any():
                ring_ti_parts[r_idx].append(ti[m_q])
                ring_bi_parts[r_idx].append(
                    np.full(int(np.sum(m_q)), b, dtype=np.int64)
                )

    naive_ptr, naive_bi = _pairs_to_csr(n_tgt, naive_ti_parts, naive_bi_parts)
    exact_ptr, exact_bi = _pairs_to_csr(n_tgt, exact_ti_parts, exact_bi_parts)

    ring_plans_list: list[_RingPlan] = []
    for r_idx, (order_q, _, _) in enumerate(_RING_SPECS):
        r_ptr, r_bi = _pairs_to_csr(
            n_tgt, ring_ti_parts[r_idx], ring_bi_parts[r_idx]
        )
        if len(r_bi) > 0:
            used_b, slot_inv = np.unique(r_bi, return_inverse=True)
            ring_plans_list.append(
                _RingPlan(
                    order_q=order_q,
                    tgt_ptr=r_ptr,
                    pair_bi=r_bi,
                    used_boxes=np.ascontiguousarray(used_b, dtype=np.int64),
                    pair_slot=np.ascontiguousarray(slot_inv, dtype=np.int64),
                )
            )
        else:
            empty_i64 = np.zeros(0, dtype=np.int64)
            ring_plans_list.append(
                _RingPlan(order_q, r_ptr, r_bi, empty_i64, empty_i64)
            )

    if ultra_ti_parts:
        ultra_idx = np.concatenate(ultra_ti_parts)
        snap_pos = np.concatenate(ultra_pos_parts, axis=0)
        snap_delta = np.concatenate(ultra_delta_parts, axis=0)
        # Deduplicate defensively if a point ever sat on a shared boundary
        _, uniq_first = np.unique(ultra_idx, return_index=True)
        ultra_idx = np.ascontiguousarray(ultra_idx[uniq_first], dtype=np.int64)
        snap_pos = np.ascontiguousarray(snap_pos[uniq_first], dtype=np.float64)
        snap_delta = np.ascontiguousarray(snap_delta[uniq_first], dtype=np.float64)
    else:
        ultra_idx = np.zeros(0, dtype=np.int64)
        snap_pos = np.zeros((0, 3), dtype=np.float64)
        snap_delta = np.zeros((0, 3), dtype=np.float64)

    exact_rows: np.ndarray | None = None
    exact_bytes = 0
    n_exact = len(exact_bi)
    need_bytes = n_exact * _NODES_PER_BOX * 8
    if (
        precompute_exact_rows
        and n_exact > 0
        and need_bytes <= _MAX_VOLPOT_CACHE_BYTES
    ):
        exact_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(exact_ptr))
        rows_buf = np.empty((n_exact, _NODES_PER_BOX), dtype=np.float64)
        # Run identity_cardinal_rows sequentially to avoid GIL/BLAS oversubscription
        for start in range(0, n_exact, _EXACT_ROW_CHUNK):
            end = min(start + _EXACT_ROW_CHUNK, n_exact)
            ti_c = exact_ti[start:end]
            bi_c = exact_bi[start:end]
            u_rel_c = (tgt[ti_c] - lo[bi_c]) / hs[bi_c, None]
            rows_buf[start:end] = identity_cardinal_rows(u_rel_c, _Q)
        exact_rows = rows_buf
        exact_bytes = int(rows_buf.nbytes)

    return _VolPotNearPlan(
        n_tgt=n_tgt,
        naive_ptr=naive_ptr,
        naive_bi=naive_bi,
        exact_ptr=exact_ptr,
        exact_bi=exact_bi,
        ring_plans=tuple(ring_plans_list),
        ultra_idx=ultra_idx,
        snap_pos=snap_pos,
        snap_delta=snap_delta,
        exact_rows=exact_rows,
        exact_bytes=exact_bytes,
    )


def _get_or_build_cached_near_plan(
    lo: np.ndarray, hs: np.ndarray, tgt: np.ndarray
) -> _VolPotNearPlan:
    """Return a cached geometry-only near-field plan (LRU-evicted by byte budget)."""
    key = _volpot_plan_fingerprint(lo, hs, tgt)
    cached = _VOLPOT_NEAR_CACHE.get(key)
    if cached is not None:
        _VOLPOT_NEAR_CACHE.move_to_end(key)
        return cached
    plan = _build_near_field_plan(lo, hs, tgt, precompute_exact_rows=True)
    total_bytes = sum(p.exact_bytes for p in _VOLPOT_NEAR_CACHE.values())
    while _VOLPOT_NEAR_CACHE and (
        len(_VOLPOT_NEAR_CACHE) >= _MAX_VOLPOT_CACHE_ENTRIES
        or total_bytes + plan.exact_bytes > _MAX_VOLPOT_CACHE_BYTES
    ):
        _, evicted = _VOLPOT_NEAR_CACHE.popitem(last=False)
        total_bytes -= evicted.exact_bytes
    _VOLPOT_NEAR_CACHE[key] = plan
    return plan


def _subtract_naive_8pt_numpy(
    plan: _VolPotNearPlan,
    tgt_eval: np.ndarray,
    box_nodes_1d: np.ndarray,
    charge_8: np.ndarray,
    out_pot: np.ndarray,
    out_grad: np.ndarray | None,
) -> None:
    """Pure-NumPy exact-difference fallback for naive 8-point subtraction."""
    if len(plan.naive_bi) == 0:
        return
    n_tgt = plan.n_tgt
    naive_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(plan.naive_ptr))
    order = np.argsort(plan.naive_bi, kind="stable")
    bi_s = plan.naive_bi[order]
    ti_s = naive_ti[order]
    uniq_b, starts, counts = np.unique(bi_s, return_index=True, return_counts=True)
    for b_raw, st, cnt in zip(uniq_b, starts, counts, strict=True):
        b = int(b_raw)
        ti = ti_s[int(st) : int(st + cnt)]
        bn = box_nodes_1d[b]
        src_b = np.empty((_Q, _Q, _Q, 3), dtype=np.float64)
        src_b[..., 0] = bn[0][:, None, None]
        src_b[..., 1] = bn[1][None, :, None]
        src_b[..., 2] = bn[2][None, None, :]
        src_flat = src_b.reshape(_NODES_PER_BOX, 3)
        diff = tgt_eval[ti][:, None, :] - src_flat[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_r = np.where(r2 > 0.0, 1.0 / np.sqrt(np.maximum(r2, 1.0e-300)), 0.0)
        q_b = charge_8[b]
        out_pot[ti] -= inv_r @ q_b
        if out_grad is not None:
            inv_r3 = inv_r * inv_r * inv_r
            out_grad[ti] += np.einsum("ij,j,ijk->ik", inv_r3, q_b, diff)


def _eval_ring_numpy(
    ring: _RingPlan,
    tgt: np.ndarray,
    lo: np.ndarray,
    hs: np.ndarray,
    g_q: np.ndarray,
    fb_q_flat: np.ndarray,
    out_pot: np.ndarray,
) -> None:
    """Pure-NumPy fallback for one upsampled ``q^3`` Gauss ring."""
    if len(ring.pair_bi) == 0:
        return
    n_tgt = len(tgt)
    pts_q = _tensor_points(0.5 * (g_q + 1.0))
    pts_q_sq = np.einsum("ij,ij->i", pts_q, pts_q)
    neg2_pts_q_t = -2.0 * pts_q.T
    ti_all = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(ring.tgt_ptr))
    order = np.argsort(ring.pair_slot, kind="stable")
    slot_s = ring.pair_slot[order]
    ti_s = ti_all[order]
    uniq_s, starts, counts = np.unique(slot_s, return_index=True, return_counts=True)
    for sl_raw, st, cnt in zip(uniq_s, starts, counts, strict=True):
        sl = int(sl_raw)
        b = int(ring.used_boxes[sl])
        ti = ti_s[int(st) : int(st + cnt)]
        hb = float(hs[b])
        ur_q = (tgt[ti] - lo[b][None, :]) / hb
        u_sq = np.einsum("ij,ij->i", ur_q, ur_q)
        r2 = ur_q @ neg2_pts_q_t + u_sq[:, None] + pts_q_sq[None, :]
        np.sqrt(np.maximum(r2, 1.0e-300), out=r2)
        np.reciprocal(r2, out=r2)
        out_pot[ti] += (hb * hb) * (r2 @ fb_q_flat[sl])


def _apply_near_field_plan(
    plan: _VolPotNearPlan,
    tgt_true: np.ndarray,
    tgt_fmm: np.ndarray,
    lo: np.ndarray,
    hs: np.ndarray,
    box_nodes_1d: np.ndarray,
    f_arr: np.ndarray,
    charge_8: np.ndarray,
    out_pot: np.ndarray,
    out_grad: np.ndarray | None,
) -> None:
    """Apply naive subtraction, Taylor shift, upsampled rings, and exact rows."""
    n_tgt = plan.n_tgt
    if n_tgt == 0:
        return

    # 1. Subtract naive 8^3 sum at tgt_fmm using precomputed bit-exact nodes
    need_grad = out_grad is not None and len(plan.ultra_idx) > 0
    grad_arg = out_grad if need_grad else None
    if not subtract_naive_8pt_compiled(
        plan.naive_ptr,
        plan.naive_bi,
        tgt_fmm,
        box_nodes_1d,
        charge_8,
        out_pot,
        grad_arg,
    ):
        _subtract_naive_8pt_numpy(
            plan, tgt_fmm, box_nodes_1d, charge_8, out_pot, grad_arg
        )

    # 2. Shift ultra-near targets from snapped node y_s to true target via grad V_far
    if need_grad and out_grad is not None:
        out_pot[plan.ultra_idx] += np.einsum(
            "ij,ij->i", out_grad[plan.ultra_idx], plan.snap_delta
        )

    # 3. Upsampled Gauss rings at true targets (gap in [0.35, 2.0))
    for ring in plan.ring_plans:
        if len(ring.pair_bi) == 0:
            continue
        q = ring.order_q
        g_q, w_q = _cached_leggauss(q)
        nodes_1d = 0.5 * (g_q + 1.0)
        w_q3 = np.einsum("i,j,k->ijk", w_q, w_q, w_q).ravel() / (32.0 * math.pi)
        fb_q_flat = (
            _resample_box_density_3d(f_arr[ring.used_boxes], g_q) * w_q3[None, :]
        )
        fb_q_4d = np.ascontiguousarray(
            fb_q_flat.reshape(-1, q, q, q), dtype=np.float64
        )
        if not eval_upsampled_ring_compiled(
            ring.tgt_ptr,
            ring.pair_bi,
            ring.pair_slot,
            tgt_true,
            lo,
            hs,
            nodes_1d,
            fb_q_4d,
            out_pot,
        ):
            _eval_ring_numpy(ring, tgt_true, lo, hs, g_q, fb_q_flat, out_pot)

    # 4. Exact integrals for gap < 0.35 h_b (cached rows or sequential streaming)
    n_exact = len(plan.exact_bi)
    if n_exact == 0:
        return
    if plan.exact_rows is not None:
        if not apply_exact_rows_compiled(
            plan.exact_ptr, plan.exact_bi, hs, plan.exact_rows, f_arr, out_pot
        ):
            ex_ti = np.repeat(
                np.arange(n_tgt, dtype=np.int64), np.diff(plan.exact_ptr)
            )
            for start in range(0, n_exact, _EXACT_ROW_CHUNK):
                end = min(start + _EXACT_ROW_CHUNK, n_exact)
                ti_c = ex_ti[start:end]
                bi_c = plan.exact_bi[start:end]
                vals = (hs[bi_c] ** 2) * np.einsum(
                    "ij,ij->i", plan.exact_rows[start:end], f_arr[bi_c]
                )
                np.add.at(out_pot, ti_c, vals)
    else:
        ex_ti = np.repeat(np.arange(n_tgt, dtype=np.int64), np.diff(plan.exact_ptr))
        # Sequential chunking avoids GIL/BLAS oversubscription inside identity rows
        for start in range(0, n_exact, _EXACT_ROW_CHUNK):
            end = min(start + _EXACT_ROW_CHUNK, n_exact)
            ti_c = ex_ti[start:end]
            bi_c = plan.exact_bi[start:end]
            u_rel_c = (tgt_true[ti_c] - lo[bi_c]) / hs[bi_c, None]
            rows = identity_cardinal_rows(u_rel_c, _Q)
            vals = (hs[bi_c] ** 2) * np.einsum("ij,ij->i", rows, f_arr[bi_c])
            np.add.at(out_pot, ti_c, vals)


def _eval_volume_potential_multilevel(
    leaf_lower: np.ndarray,
    leaf_h: np.ndarray,
    density: np.ndarray,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-12,
    workers: int = 1,
    cache_prefix_len: int = 0,
) -> np.ndarray:
    """Evaluate 3D Laplace volume potential ``V[F]`` for uniform or adaptive leaves.

    Uses :class:`~volumential.fmm.classical_kernels_native.AdaptiveClassicalFMM`
    for the global far sum, then replaces near leaves (Chebyshev gap below
    ``2.0 h_leaf``) with exact integrals via
    :func:`~volumential.tables.identity.identity_cardinal_rows` (gap ``< 0.35 h``)
    and compiled tensor-product upsampled 20-, 16-, 12-, and 10-point Gauss rules.

    Near-field subtraction uses exact coordinate differences matching the global
    sum, and ultra-near targets within ``1e-6 h`` of a leaf node evaluate the
    smooth far field at the exact node plus a first-order gradient shift so no
    singular ``1/r`` term is ever added and subtracted.

    When *cache_prefix_len* is positive, the geometry-only near-field plan and
    exact cardinal rows for ``targets[:cache_prefix_len]`` are cached in a
    memory-bounded LRU cache for fast repeated solves across different sources.
    """
    _ = workers  # Kept for API compatibility; near-field uses OpenMP C99 stages
    lo = np.ascontiguousarray(leaf_lower, dtype=np.float64).reshape(-1, 3)
    hs = np.ascontiguousarray(leaf_h, dtype=np.float64).reshape(-1)
    f_arr = np.ascontiguousarray(density, dtype=np.float64).reshape(
        -1, _NODES_PER_BOX
    )
    tgt = np.ascontiguousarray(
        np.atleast_2d(np.asarray(targets, dtype=np.float64)), dtype=np.float64
    )
    n_tgt = len(tgt)
    out = np.zeros(n_tgt, dtype=np.float64)
    if n_tgt == 0 or len(lo) == 0:
        return out

    used = np.flatnonzero(np.any(f_arr != 0.0, axis=1))
    if len(used) == 0:
        return out

    n_pref = max(0, min(int(cache_prefix_len), n_tgt))
    if n_pref == 0:
        # Filter non-zero leaves when no geometry prefix is cached
        lo_use = np.ascontiguousarray(lo[used], dtype=np.float64)
        hs_use = np.ascontiguousarray(hs[used], dtype=np.float64)
        f_use = np.ascontiguousarray(f_arr[used], dtype=np.float64)
        plans: list[tuple[slice, _VolPotNearPlan]] = [
            (
                slice(0, n_tgt),
                _build_near_field_plan(
                    lo_use, hs_use, tgt, precompute_exact_rows=False
                ),
            )
        ]
    else:
        lo_use = lo
        hs_use = hs
        f_use = f_arr
        plans = [
            (
                slice(0, n_pref),
                _get_or_build_cached_near_plan(lo_use, hs_use, tgt[:n_pref]),
            )
        ]
        if n_pref < n_tgt:
            plans.append(
                (
                    slice(n_pref, n_tgt),
                    _build_near_field_plan(
                        lo_use, hs_use, tgt[n_pref:], precompute_exact_rows=False
                    ),
                )
            )

    # Substitute exact node coordinates y_s for ultra-near targets in Step 1
    has_ultra = any(len(pl.ultra_idx) > 0 for _, pl in plans)
    if has_ultra:
        tgt_fmm = tgt.copy()
        for sl, pl in plans:
            if len(pl.ultra_idx) > 0:
                tgt_fmm[sl][pl.ultra_idx] = pl.snap_pos
    else:
        tgt_fmm = tgt

    # 1. Global 8-point Gauss sum via AdaptiveClassicalFMM (or direct for tiny sizes)
    # Precompute 1D physical node coordinates per box once so Step-1 FMM/direct
    # and Step-2 near-field subtraction share bit-for-bit identical coordinates
    # regardless of compiler FMA contraction.
    w8_3d = np.einsum("i,j,k->ijk", _W8, _W8, _W8).ravel() / 8.0
    box_nodes_1d = np.ascontiguousarray(
        lo_use[:, :, None] + hs_use[:, None, None] * _UNIT_NODES[None, None, :],
        dtype=np.float64,
    )
    hs_src = hs[used]
    f_src = f_arr[used]
    bn_src = box_nodes_1d if n_pref == 0 else box_nodes_1d[used]
    src_pts_grid = np.empty((len(used), _Q, _Q, _Q, 3), dtype=np.float64)
    src_pts_grid[..., 0] = bn_src[:, 0, :][:, :, None, None]
    src_pts_grid[..., 1] = bn_src[:, 1, :][:, None, :, None]
    src_pts_grid[..., 2] = bn_src[:, 2, :][:, None, None, :]
    src_pts = src_pts_grid.reshape(-1, 3)
    del src_pts_grid
    charges = (f_src * (hs_src**3)[:, None] * w8_3d[None, :]).reshape(-1)
    pg_mode = 2 if has_ultra else 1
    grad_far: np.ndarray | None = None

    if len(src_pts) * n_tgt <= 1_500_000:
        pot_all, grad_all, _ = classical_direct_eval(
            src_pts.T,
            targets=tgt_fmm.T,
            charges=charges,
            kernel="laplace",
            normalization="green",
            pg=pg_mode,
        )
        out[:] = pot_all
        if has_ultra:
            assert grad_all is not None
            grad_far = np.ascontiguousarray(grad_all.T, dtype=np.float64)
    else:
        fmm = AdaptiveClassicalFMM(
            src_pts.T,
            tgt_fmm.T,
            kernel="laplace",
            tol=fmm_tol,
            normalization="green",
        )
        fmm_res = fmm.evaluate(charges=charges, pg=pg_mode)
        out[:] = fmm_res.pot
        if has_ultra:
            assert fmm_res.grad is not None
            grad_far = np.ascontiguousarray(fmm_res.grad.T, dtype=np.float64)
        del fmm, fmm_res
    del src_pts, charges

    # 2. Apply geometry-only near-field plans (subtraction + rings + exact rows)
    w8_unit = w8_3d / (4.0 * math.pi)
    charge_8 = np.ascontiguousarray(
        f_use * (hs_use**3)[:, None] * w8_unit[None, :], dtype=np.float64
    )
    for sl, pl in plans:
        grad_sl = None if grad_far is None else grad_far[sl]
        _apply_near_field_plan(
            pl,
            tgt[sl],
            tgt_fmm[sl],
            lo_use,
            hs_use,
            box_nodes_1d,
            f_use,
            charge_8,
            out[sl],
            grad_sl,
        )

    return out


@dataclass(frozen=True)
class CutCellBVPResult:
    """Result of an end-to-end 3D cut-cell Laplace Dirichlet BVP solve."""

    phi_targets: np.ndarray
    v_targets: np.ndarray
    d_targets: np.ndarray
    rel_error: float | None
    max_abs_error: float | None
    potential_scale_m: float
    extension: LocalExtensionResult
    panel_refinement: PanelRefinementResult
    gmres_iters: int


def _get_cached_base_mesh(
    extension: LocalCutCellExtension, panel_order: int
) -> SurfacePanelMesh:
    """Return or build the geometry-only base panel mesh cached on *extension*."""
    cache: dict[int, SurfacePanelMesh] | None = getattr(
        extension, "_base_panel_mesh_cache", None
    )
    if cache is None:
        cache = {}
        extension._base_panel_mesh_cache = cache  # type: ignore[attr-defined]
    mesh = cache.get(int(panel_order))
    if mesh is None:
        mesh = extension.surface.build_base_panels(
            2.0 * extension.h, order=int(panel_order)
        )
        cache[int(panel_order)] = mesh
    return mesh


def _get_cached_face_index(extension: LocalCutCellExtension) -> FaceJumpIndex:
    """Return or build the geometry-only :class:`FaceJumpIndex` on *extension*."""
    faces: FaceJumpIndex | None = getattr(extension, "_face_jump_index_cache", None)
    if faces is None:
        faces = FaceJumpIndex(extension.filled_ijk, extension.filled_lo, extension.h)
        extension._face_jump_index_cache = faces  # type: ignore[attr-defined]
    return faces


def solve_cutcell_laplace_bvp(
    extension: LocalCutCellExtension,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    boundary_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lender_mode: Literal[
        "lender", "none", "largest_neighbor_fixed_degree"
    ] = "lender",
    noise_eps: float = 0.0,
    noise_seed: int = 79,
    exact_on_tiny: bool = False,
    legacy_limit: float = _LENDER_SEARCH_LIMIT,
    use_panel_rule: bool = True,
    panel_weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
    panel_order: int = 16,
    panel_eps: float = _DEFAULT_PANEL_EPS,
    panel_c_eta: float = _DEFAULT_PANEL_C,
    bie_order: int | None = None,
    gmres_tol: float = 1.0e-11,
    workers: int = 1,
    reuse_panel_mesh: bool = True,
) -> CutCellBVPResult:
    """Solve ``-Lap phi = f`` in ``Omega``, ``phi = b`` on ``dOmega`` end to end.

    Combines :class:`~volumential.fmm.cutcell_local_fit.LocalCutCellExtension`
    (local fit + tiny-leaf lender rule), optional jump-driven panel refinement
    (:func:`~volumential.fmm.cutcell_local_fit.adapt_panels_by_face_jumps`),
    exact/high-order volume potential evaluation ``V[F]``, and a density-subtracted
    surface double-layer BIE solve ``(-1/2 + K) mu = b - V[F]``.

    When *reuse_panel_mesh* is ``True`` (default) and *use_panel_rule* is
    ``True``, a previously refined panel mesh on *extension* (up to twice the
    base panel count) is checked first; if every panel already meets the jump
    tolerance for the new right-hand side, the panel layout is reused verbatim
    so both the surface BIE operator and exact volume-potential rows hit cache.
    """
    base_mesh = _get_cached_base_mesh(extension, panel_order)
    b_base = np.asarray(
        boundary_fn(base_mesh.nodes.reshape(-1, 3)), dtype=np.float64
    )
    b_max = max(float(np.max(np.abs(b_base))), 1.0e-30)

    ext_res = extension.extend(
        rhs_fn,
        lender_mode=lender_mode,
        noise_eps=noise_eps,
        noise_seed=noise_seed,
        exact_on_tiny=exact_on_tiny,
        legacy_limit=legacy_limit,
        potential_scale_m=b_max,
    )

    faces = _get_cached_face_index(extension)
    if use_panel_rule:
        panel_cache: dict[tuple[int, str, bool], SurfacePanelMesh] | None = getattr(
            extension, "_refined_panel_mesh_cache", None
        )
        if panel_cache is None:
            panel_cache = {}
            extension._refined_panel_mesh_cache = panel_cache  # type: ignore[attr-defined]
        p_key = (int(panel_order), str(panel_weight_mode), bool(edge_only_uncrossed))
        start_mesh = base_mesh
        if reuse_panel_mesh and p_key in panel_cache:
            prev_mesh = panel_cache[p_key]
            if prev_mesh.n_panels <= 2 * base_mesh.n_panels:
                start_mesh = prev_mesh

        pan_res = adapt_panels_by_face_jumps(
            start_mesh,
            faces,
            ext_res.density_filled,
            b_max=b_max,
            eta_abs=ext_res.eta_abs,
            eps=panel_eps,
            c_eta=panel_c_eta,
            weight_mode=panel_weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
        if start_mesh is not base_mesh:
            pan_res = replace(pan_res, n_base_panels=base_mesh.n_panels)
        if reuse_panel_mesh and pan_res.mesh.n_panels <= 2 * base_mesh.n_panels:
            panel_cache[p_key] = pan_res.mesh
    else:
        th_base, _, _ = compute_panel_jump_indicator(
            base_mesh, faces, ext_res.density_filled, weight_mode=panel_weight_mode
        )
        pan_res = PanelRefinementResult(
            mesh=base_mesh,
            theta=th_base,
            limit=max(panel_eps * b_max, panel_c_eta * ext_res.eta_abs),
            n_base_panels=base_mesh.n_panels,
            n_final_panels=base_mesh.n_panels,
            max_level_reached=0,
            panel_flag=bool(float(th_base.max()) > 1.0e-8 * b_max)
            if len(th_base)
            else False,
        )

    solve_mesh = pan_res.mesh
    if bie_order is not None and int(bie_order) != solve_mesh.order:
        bie_cache: dict[tuple[str, int], SurfacePanelMesh] | None = getattr(
            extension, "_bie_order_mesh_cache", None
        )
        if bie_cache is None:
            bie_cache = {}
            extension._bie_order_mesh_cache = bie_cache  # type: ignore[attr-defined]
        b_key = (solve_mesh.panel_fingerprint(), int(bie_order))
        cached_bie = bie_cache.get(b_key)
        if cached_bie is None:
            cached_bie = extension.surface.build_panel_mesh(
                solve_mesh.charts,
                solve_mesh.boxes,
                order=int(bie_order),
                levels=solve_mesh.levels,
            )
            if len(bie_cache) >= 4:
                bie_cache.pop(next(iter(bie_cache)))
            bie_cache[b_key] = cached_bie
        solve_mesh = cached_bie

    # Evaluate V[F] on surface nodes (cached geometry prefix) and targets
    surf_pts = solve_mesh.nodes.reshape(-1, 3)
    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    all_eval = np.concatenate([surf_pts, tgt_pts], axis=0)
    v_all = _eval_volume_potential_multilevel(
        ext_res.leaf_lower,
        ext_res.leaf_h,
        ext_res.density_filled,
        all_eval,
        workers=workers,
        cache_prefix_len=len(surf_pts),
    )
    del all_eval
    v_surf = v_all[: len(surf_pts)].copy()
    v_tgt = v_all[len(surf_pts) :].copy()
    del v_all

    b_surf = np.asarray(boundary_fn(surf_pts), dtype=np.float64).reshape(-1)
    g_rhs = b_surf - v_surf
    mu, gmres_iters = _solve_surface_double_layer_bie(
        solve_mesh, g_rhs, gmres_tol=gmres_tol
    )
    d_tgt = _eval_double_layer_interior(solve_mesh, mu, tgt_pts)
    phi_tgt = v_tgt + d_tgt

    rel_err: float | None = None
    max_abs: float | None = None
    m_scale = max(float(np.max(np.abs(phi_tgt))) if len(phi_tgt) else b_max, 1.0e-30)
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(tgt_pts), dtype=np.float64).reshape(-1)
        m_scale = max(float(np.max(np.abs(u_ex))), b_max, 1.0e-30)
        max_abs = float(np.max(np.abs(phi_tgt - u_ex)))
        rel_err = max_abs / m_scale

    return CutCellBVPResult(
        phi_targets=phi_tgt,
        v_targets=v_tgt,
        d_targets=d_tgt,
        rel_error=rel_err,
        max_abs_error=max_abs,
        potential_scale_m=m_scale,
        extension=ext_res,
        panel_refinement=pan_res,
        gmres_iters=gmres_iters,
    )


def adaptive_volume_potential_at_points(
    result: AdaptiveExtensionResult | LocalExtensionResult,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-12,
    workers: int = 1,
) -> np.ndarray:
    """Evaluate 3D Laplace volume potential ``V[F]`` on adaptive or uniform
    extensions.
    """
    return _eval_volume_potential_multilevel(
        result.leaf_lower,
        result.leaf_h,
        result.density_filled,
        targets,
        fmm_tol=fmm_tol,
        workers=workers,
    )


def solve_adaptive_cutcell_laplace_bvp(
    surface: ParametricSurface3D,
    extension_result: AdaptiveExtensionResult,
    boundary_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    panel_side: float | None = None,
    bie_order: int = 10,
    gmres_tol: float = 1.0e-11,
    workers: int = 1,
) -> tuple[np.ndarray, int]:
    """Solve ``-Lap phi = f`` on an adaptive 2:1 balanced extension.

    Evaluates the multi-level volume potential ``V[F]`` on the boundary panel
    mesh and targets, solves the surface double-layer BIE
    ``(-1/2 + K) mu = b - V[F]`` to cancel the harmonic exterior-layer
    potential, and returns ``(phi_targets, gmres_iters)``.
    """
    side = (
        2.0 * float(np.min(extension_result.leaf_h))
        if panel_side is None
        else float(panel_side)
    )
    mesh = surface.build_base_panels(side, order=int(bie_order))
    surf_pts = mesh.nodes.reshape(-1, 3)
    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    all_pts = np.concatenate([surf_pts, tgt_pts], axis=0)
    v_all = _eval_volume_potential_multilevel(
        extension_result.leaf_lower,
        extension_result.leaf_h,
        extension_result.density_filled,
        all_pts,
        workers=workers,
        cache_prefix_len=len(surf_pts),
    )
    v_surf = v_all[: len(surf_pts)]
    v_tgt = v_all[len(surf_pts) :]
    b_surf = np.asarray(boundary_fn(surf_pts), dtype=np.float64).reshape(-1)
    mu, iters = _solve_surface_double_layer_bie(
        mesh, b_surf - v_surf, gmres_tol=gmres_tol
    )
    d_tgt = _eval_double_layer_interior(mesh, mu, tgt_pts)
    return v_tgt + d_tgt, iters
