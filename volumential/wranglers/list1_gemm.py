# SPDX-License-Identifier: MIT
"""Grouped canonical-orbit batched GEMM evaluator for List 1 near-field tables.

Instead of decoding symmetry orbits inside a per-element scalar loop, this
module:

1. Unpacks only the distinct canonical case orbits (typically 4--14 in 3D,
   6--9 in 2D) into contiguous ``(n_tables, n_orbits, N_q, N_q)`` interaction
   matrices once per cached table payload.
2. Pre-buckets traversal ``(target_box, source_box)`` pairs by
   ``(table_level, canonical_orbit, case_id)`` once per traversal layout.
3. Evaluates each ``(table_level, canonical_orbit)`` bucket with a single
   tiled BLAS Level-3 GEMM (``X @ M_canon``), permuting source/target modes
   per sub-case in contiguous slices.
4. Evaluates the 2D Laplace single-table logarithmic displacement term as an
   :math:`O(B N_q)` rank-1 scalar-per-box update rather than per interaction
   entry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


_TILE_PAIRS = 16384


@dataclass(frozen=True)
class GroupedOrbitMatrices:
    """Canonical-orbit interaction matrices and per-case symmetry permutations."""

    canonical_matrices: np.ndarray  # (n_tables, n_orbits, n_q, n_q)
    case_to_orbit: np.ndarray  # (n_cases,) int32
    case_fwd_perm: np.ndarray  # (n_cases, n_q) int32
    case_inv_perm: np.ndarray  # (n_cases, n_q) int32
    case_sign: np.ndarray  # (n_cases,) int8
    mode_nmlz: np.ndarray  # (n_tables, n_q)
    exterior_mode_nmlz: np.ndarray  # (n_tables, n_q)
    case_indices: np.ndarray  # (n_enc,) int32
    encoding_base: int
    encoding_shift: int
    n_q_points: int
    n_tables: int
    dim: int


@dataclass(frozen=True)
class SubCaseRun:
    """Contiguous slice of pairs sharing one ``case_id`` inside an orbit bucket."""

    case_id: int
    start: int
    stop: int
    sbox_active: np.ndarray  # (run_len,) int32
    tbox_active: np.ndarray  # (run_len,) int32
    scales: np.ndarray | None  # (run_len,) float64, or None when all ones
    unique_tboxes: bool


@dataclass(frozen=True)
class OrbitBucket:
    """All traversal pairs sharing ``(table_lev, orbit_id)``."""

    table_lev: int
    orbit_id: int
    n_pairs: int
    runs: tuple[SubCaseRun, ...]


@dataclass(frozen=True)
class List1GemmPlan:
    """Cached per-traversal execution plan for grouped canonical-orbit GEMM."""

    n_active_boxes: int
    gather_idx: np.ndarray  # (n_active_boxes, n_q) int64
    target_active_ids: np.ndarray  # (n_active_targets,) int32
    target_gather_idx: np.ndarray  # (n_active_targets, n_q) int64
    buckets: tuple[OrbitBucket, ...]
    # Optional 2D Laplace log-displacement rank-1 update data
    disp_source_active: np.ndarray | None
    disp_source_factor: np.ndarray | None  # (n_active_boxes,) float64
    disp_tbox_active: np.ndarray | None  # (n_pairs,) int32
    disp_sbox_active: np.ndarray | None  # (n_pairs,) int32
    # Optional exterior term (potential_kind == 2)
    target_ext_table_lev: np.ndarray | None  # (n_active_targets,) int32
    target_ext_scale: np.ndarray | None  # (n_active_targets,) float64


def _decode_mode_axes_all(n_q: int, q_order: int, dim: int) -> np.ndarray:
    axes = np.empty((n_q, dim), dtype=np.int32)
    residual = np.arange(n_q, dtype=np.int64)
    for ax in range(dim - 1, -1, -1):
        axes[:, ax] = residual % q_order
        residual //= q_order
    return axes


def _unpack_arithmetic_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
) -> np.ndarray:
    """Vectorized unpacking of canonical case matrices from arithmetic ORBIT data."""
    n_tables = table_data.shape[0]
    n_q = q_order**dim
    n_orbits = len(canon_cases)
    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)

    axes_raw = _decode_mode_axes_all(n_q, q_order, dim)
    s_raw = axes_raw[:, None, :]  # (n_q, 1, dim)
    t_raw = axes_raw[None, :, :]  # (1, n_q, dim)

    case_orbit_ranks = recon["case_orbit_ranks"]
    case_axis_perm = recon["case_axis_perm"]
    case_axis_sign = recon["case_axis_sign"]
    case_axis_group = recon["case_axis_group"]
    case_value_offsets = recon["case_value_offsets"]
    axis_sign_power = recon["axis_sign_power"]
    axis_direction_signs = recon["axis_direction_signs"]
    direction_sign_axis = int(recon["direction_sign_axis"])

    pair_count = q_order * q_order
    folded_pair_count = (pair_count + 1) // 2

    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        c0 = int(c0_raw)
        perm = case_axis_perm[c0]
        sgn = case_axis_sign[c0]
        grp = case_axis_group[c0]

        pair_codes = []
        entry_sign = np.ones((n_q, n_q), dtype=np.int8)
        for out_ax in range(dim):
            in_ax = int(perm[out_ax])
            ax_sgn = int(sgn[out_ax])
            sa = np.broadcast_to(s_raw[:, :, in_ax], (n_q, n_q))
            ta = np.broadcast_to(t_raw[:, :, in_ax], (n_q, n_q))

            if ax_sgn < 0:
                sa = (q_order - 1) - sa
                ta = (q_order - 1) - ta
                applied = np.int8(-1)
            elif ax_sgn == 0:
                sf = (q_order - 1) - sa
                tf = (q_order - 1) - ta
                flip = (sf < sa) | ((sf == sa) & (tf < ta))
                sa = np.where(flip, sf, sa)
                ta = np.where(flip, tf, ta)
                applied = np.where(flip, np.int8(-1), np.int8(1))
            else:
                applied = np.int8(1)

            if int(axis_sign_power[in_ax]):
                entry_sign = (entry_sign * applied).astype(np.int8)
            if direction_sign_axis == out_ax:
                factor = int(axis_direction_signs[in_ax]) * int(
                    axis_direction_signs[out_ax]
                )
                entry_sign = (entry_sign * applied * np.int8(factor)).astype(np.int8)

            pair_codes.append((sa * q_order + ta).astype(np.int32))

        compact_rank = np.zeros((n_q, n_q), dtype=np.int64)
        for g_id in range(int(np.max(grp)) + 1):
            g_axes = [ax for ax in range(dim) if int(grp[ax]) == g_id]
            if not g_axes:
                continue
            alpha = (
                folded_pair_count
                if any(int(sgn[ax]) == 0 for ax in g_axes)
                else pair_count
            )
            k = len(g_axes)
            if k == 1:
                g_cnt = alpha
                g_rank = pair_codes[g_axes[0]].astype(np.int64)
            elif k == 2:
                p0, p1 = pair_codes[g_axes[0]], pair_codes[g_axes[1]]
                lo = np.minimum(p0, p1).astype(np.int64)
                hi = np.maximum(p0, p1).astype(np.int64)
                g_cnt = (alpha * (alpha + 1)) // 2
                g_rank = g_cnt - ((alpha - lo) * (alpha - lo + 1)) // 2 + (hi - lo)
            elif k == 3:
                p0, p1, p2 = (
                    pair_codes[g_axes[0]],
                    pair_codes[g_axes[1]],
                    pair_codes[g_axes[2]],
                )
                lo = np.minimum(np.minimum(p0, p1), p2).astype(np.int64)
                hi = np.maximum(np.maximum(p0, p1), p2).astype(np.int64)
                mid = p0.astype(np.int64) + p1.astype(np.int64) + p2.astype(np.int64) - lo - hi
                g_cnt = (alpha * (alpha + 1) * (alpha + 2)) // 6
                g_rank = (
                    g_cnt
                    - ((alpha - lo) * (alpha - lo + 1) * (alpha - lo + 2)) // 6
                    + ((alpha - lo) * (alpha - lo + 1)) // 2
                    - ((alpha - mid) * (alpha - mid + 1)) // 2
                    + (hi - mid)
                )
            else:
                raise NotImplementedError("arithmetic ORBIT supports dim 2 or 3")
            compact_rank = compact_rank * g_cnt + g_rank

        entry_id = int(case_value_offsets[int(case_orbit_ranks[c0])]) + compact_rank
        out[:, o_idx, :, :] = table_data[:, entry_id] * entry_sign[None, :, :]

    return np.ascontiguousarray(out)


def _unpack_dense_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray],
    n_q: int,
) -> np.ndarray:
    """Vectorized unpacking of canonical case matrices from dense ORBIT maps."""
    n_tables = table_data.shape[0]
    n_orbits = len(canon_cases)
    mode_qpoint_map = symmetry_maps["mode_qpoint_map"]
    mode_case_map = symmetry_maps["mode_case_map"]
    mode_case_scale = symmetry_maps.get("mode_case_scale")
    if mode_case_scale is None:
        mode_case_scale = np.ones(
            (n_q, mode_case_map.shape[1]), dtype=table_data.dtype
        )

    s_idx = np.arange(n_q, dtype=np.int64)[:, None]  # (n_q, 1)
    t_idx = np.arange(n_q, dtype=np.int64)[None, :]  # (1, n_q)
    s_sym = mode_qpoint_map[s_idx, s_idx]  # (n_q, 1)
    t_sym = mode_qpoint_map[s_idx, t_idx]  # (n_q, n_q)
    pair_sym = s_sym * n_q + t_sym  # (n_q, n_q)

    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)
    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        c0 = int(c0_raw)
        c_sym = mode_case_map[s_idx, c0]  # (n_q, 1)
        m_sign = mode_case_scale[s_idx, c0]  # (n_q, 1)
        full_id = c_sym * (n_q * n_q) + pair_sym
        eid = table_entry_ids[full_id]
        esign = table_entry_scales[full_id] * m_sign
        valid = eid >= 0
        safe_eid = np.where(valid, eid, 0)
        vals = table_data[:, safe_eid] * esign[None, :, :]
        if not np.all(valid):
            vals = np.where(valid[None, :, :], vals, 0)
        out[:, o_idx, :, :] = vals

    return np.ascontiguousarray(out)


def build_grouped_orbit_matrices(
    table0,
    table_data_combined: np.ndarray,
    mode_nmlz_combined: np.ndarray,
    exterior_mode_nmlz_combined: np.ndarray,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
    base: int,
    shift: int,
) -> GroupedOrbitMatrices:
    """Unpack canonical case orbits and per-case symmetry permutations once."""
    n_cases = int(table0.n_cases)
    n_q = int(table0.n_q_points)
    dim = int(table0.dim)
    q_order = int(table0.quad_order)

    recon_maps = table0._get_orbit_reconstruction_maps()
    t_qmap = np.asarray(recon_maps["transform_qpoint_map"], dtype=np.int32)
    t_cmap = np.asarray(recon_maps["transform_case_map"], dtype=np.int32)
    t_signs = np.asarray(recon_maps["transform_signs"], dtype=np.int8)

    # For each case c, choose the group transform g minimizing t_cmap[g, c]
    best_g = np.argmin(t_cmap, axis=0)  # (n_cases,)
    best_c0 = t_cmap[best_g, np.arange(n_cases)]  # (n_cases,)
    canon_cases, case_to_orbit = np.unique(best_c0, return_inverse=True)
    case_to_orbit = case_to_orbit.astype(np.int32)

    case_fwd_perm = np.ascontiguousarray(t_qmap[best_g], dtype=np.int32)
    case_inv_perm = np.ascontiguousarray(np.argsort(case_fwd_perm, axis=1), dtype=np.int32)
    case_sign = np.ascontiguousarray(t_signs[best_g], dtype=np.int8)

    kind = reconstruction_info["kind"]
    if kind in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        canon_mats = _unpack_arithmetic_canonical_matrices(
            table_data_combined, canon_cases, reconstruction_info, q_order, dim
        )
    else:
        assert symmetry_maps is not None
        canon_mats = _unpack_dense_canonical_matrices(
            table_data_combined,
            canon_cases,
            table_entry_ids,
            table_entry_scales,
            symmetry_maps,
            n_q,
        )

    return GroupedOrbitMatrices(
        canonical_matrices=canon_mats,
        case_to_orbit=case_to_orbit,
        case_fwd_perm=case_fwd_perm,
        case_inv_perm=case_inv_perm,
        case_sign=case_sign,
        mode_nmlz=np.ascontiguousarray(mode_nmlz_combined),
        exterior_mode_nmlz=np.ascontiguousarray(exterior_mode_nmlz_combined),
        case_indices=np.ascontiguousarray(table0.case_indices, dtype=np.int32),
        encoding_base=int(base),
        encoding_shift=int(shift),
        n_q_points=n_q,
        n_tables=int(table_data_combined.shape[0]),
        dim=dim,
    )


def _scaling_power_and_log_flag(evaluator) -> tuple[int, bool] | None:
    """Return ``(extent_power, has_2d_laplace_log_disp)`` if GEMM-compatible, else ``None``."""
    policy = evaluator.get_kernel_scaling_policy("sbox")
    mode = policy.mode
    if mode in ("fixed_single_table", "per_level_tables"):
        return 0, False
    if mode == "custom_single_table":
        sc = policy.scaling_code.strip()
        dc = policy.displacement_code.strip()
        if sc in ("1", "1.0") and dc in ("0", "0.0"):
            return 0, False
        return None
    if mode == "canonical_single_table":
        if (
            evaluator._is_axis_target_derivative_of_laplace(2)
            or evaluator._is_axis_target_derivative_of_laplace(3)
            or evaluator._is_axis_source_derivative_of_laplace(2)
            or evaluator._is_axis_source_derivative_of_laplace(3)
        ):
            return 1, False
        if evaluator._is_laplace_kernel(2):
            return 2, True
        if evaluator._is_laplace_kernel(3) or evaluator._is_constant_kernel(2):
            return 2, False
        if evaluator._is_constant_kernel(3):
            return 3, False
    return None


def build_list1_gemm_plan(
    *,
    orbit_data: GroupedOrbitMatrices,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_target_starts: np.ndarray,
    box_target_counts: np.ndarray,
    particle_local_ids: np.ndarray,
    target_boxes: np.ndarray,
    neighbor_source_boxes_starts: np.ndarray,
    neighbor_source_boxes_lists: np.ndarray,
    root_extent: float,
    table_root_extent: float,
    table_starting_level: int,
    case_encoding_bias: float,
    scaling_power: int,
    has_log_disp: bool,
    per_level_tables: bool,
    potential_kind: int,
) -> List1GemmPlan | None:
    """Build a cached traversal execution plan for grouped canonical-orbit GEMM.

    Returns ``None`` if any active box is only partially populated (so the
    caller falls back to the general per-particle CSR kernel).
    """
    n_q = orbit_data.n_q_points
    dim = orbit_data.dim
    nboxes = len(box_levels)

    target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
    starts_i64 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64)
    lists_i32 = np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
    counts_i32 = np.asarray(box_target_counts, dtype=np.int32)
    starts_pt_i64 = np.asarray(box_target_starts, dtype=np.int64)
    lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)

    if len(target_boxes_i32) == 0:
        return List1GemmPlan(
            n_active_boxes=0,
            gather_idx=np.empty((0, n_q), dtype=np.int64),
            target_active_ids=np.empty(0, dtype=np.int32),
            target_gather_idx=np.empty((0, n_q), dtype=np.int64),
            buckets=(),
            disp_source_active=None,
            disp_source_factor=None,
            disp_tbox_active=None,
            disp_sbox_active=None,
            target_ext_table_lev=None,
            target_ext_scale=None,
        )

    # Filter out empty target boxes (matching `if tid < n_box_targets`)
    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
        return None
    nonempty_tmask = tbox_counts == n_q
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]

    # Expand (tbox, sbox) CSR pairs for non-empty target boxes
    row_lens = np.diff(starts_i64)
    if np.all(nonempty_tmask):
        pair_tbox = np.repeat(target_boxes_i32, row_lens)
        pair_sbox = lists_i32
    else:
        kept_rows = np.flatnonzero(nonempty_tmask)
        t_parts = []
        s_parts = []
        for idx in kept_rows:
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, target_boxes_i32[idx], dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tbox = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        pair_sbox = np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)

    # Drop any empty source boxes
    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q)):
            return None
        s_nonempty = s_cnts == n_q
        if not np.all(s_nonempty):
            pair_tbox = pair_tbox[s_nonempty]
            pair_sbox = pair_sbox[s_nonempty]

    # Compact active box numbering & gather index map (n_active, n_q)
    active_boxes = (
        np.unique(np.concatenate([nonempty_tboxes, pair_sbox]))
        if pair_sbox.size
        else np.unique(nonempty_tboxes)
    )
    n_active = len(active_boxes)
    box_to_active = np.full(nboxes, -1, dtype=np.int32)
    box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)

    # Vectorized gather_idx[a, mode_id] = particle_index
    begs = starts_pt_i64[active_boxes]  # (n_active,)
    raw_idx = begs[:, None] + np.arange(n_q, dtype=np.int64)[None, :]  # (n_active, n_q)
    box_lids = lids_i32[raw_idx]  # (n_active, n_q)
    # Check identity ordering fast path (true for standard Volumential boxtrees)
    if np.array_equal(box_lids[0], np.arange(n_q, dtype=np.int32)) and np.all(
        box_lids == box_lids[0:1]
    ):
        gather_idx = np.ascontiguousarray(raw_idx, dtype=np.int64)
    else:
        gather_idx = np.empty((n_active, n_q), dtype=np.int64)
        rows = np.arange(n_active, dtype=np.int64)[:, None]
        gather_idx[rows, box_lids] = raw_idx

    target_active_ids = box_to_active[nonempty_tboxes]
    target_gather_idx = np.ascontiguousarray(gather_idx[target_active_ids], dtype=np.int64)

    # Exterior normalizer metadata for potential_kind == 2
    target_ext_table_lev = None
    target_ext_scale = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        if per_level_tables:
            target_ext_table_lev = np.clip(
                t_levs - table_starting_level, 0, orbit_data.n_tables - 1
            ).astype(np.int32)
        else:
            target_ext_table_lev = np.zeros(len(nonempty_tboxes), dtype=np.int32)
        if scaling_power == 0:
            target_ext_scale = np.ones(len(nonempty_tboxes), dtype=np.float64)
        else:
            t_ext = float(root_extent) * (0.5 ** t_levs.astype(np.float64))
            target_ext_scale = (t_ext / float(table_root_extent)) ** scaling_power

    if pair_tbox.size == 0:
        return List1GemmPlan(
            n_active_boxes=n_active,
            gather_idx=gather_idx,
            target_active_ids=target_active_ids,
            target_gather_idx=target_gather_idx,
            buckets=(),
            disp_source_active=None,
            disp_source_factor=None,
            disp_tbox_active=None,
            disp_sbox_active=None,
            target_ext_table_lev=target_ext_table_lev,
            target_ext_scale=target_ext_scale,
        )

    # Encode case_id for all pairs vectorized (exact match to NearFieldFromCSR.codegen_vec_id)
    s_levs = box_levels[pair_sbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    vec_id_f = np.zeros(len(pair_sbox), dtype=np.float64)
    base_f = float(orbit_data.encoding_base)
    shift_f = float(orbit_data.encoding_shift)
    bias_f = float(case_encoding_bias)
    for d in range(dim):
        comp = (
            (box_centers[d, pair_tbox] - box_centers[d, pair_sbox]) / s_ext * 4.0
            + shift_f
            + bias_f
        )
        vec_id_f = vec_id_f * base_f + comp
    vec_id = (vec_id_f + 0.5).astype(np.int64)
    pair_case = orbit_data.case_indices[vec_id]
    pair_orbit = orbit_data.case_to_orbit[pair_case]

    if per_level_tables:
        pair_tlev = np.clip(
            s_levs - table_starting_level, 0, orbit_data.n_tables - 1
        ).astype(np.int32)
    else:
        pair_tlev = np.zeros(len(pair_sbox), dtype=np.int32)

    pair_t_act = box_to_active[pair_tbox]
    pair_s_act = box_to_active[pair_sbox]

    # Per-pair combined scalar: scaling(sbox_extent) * case_sign[case_id]
    case_sgn = orbit_data.case_sign[pair_case].astype(np.float64)
    if scaling_power == 0:
        pair_scales = case_sgn
        all_unit_scale = bool(np.all(pair_scales == 1.0))
    else:
        ratio = s_ext / float(table_root_extent)
        pair_scales = (ratio**scaling_power) * case_sgn
        all_unit_scale = False

    # Rank-1 2D Laplace log displacement metadata (O(B * N_q))
    disp_source_active = None
    disp_source_factor = None
    disp_tbox_active = None
    disp_sbox_active = None
    if has_log_disp:
        act_levs = box_levels[active_boxes].astype(np.float64)
        act_ratio = (float(root_extent) * (0.5**act_levs)) / float(table_root_extent)
        disp_source_factor = (
            (-0.5 / math.pi) * (act_ratio**2) * np.log(act_ratio)
        )
        if np.any(disp_source_factor != 0.0):
            disp_source_active = np.arange(n_active, dtype=np.int32)
            disp_tbox_active = pair_t_act
            disp_sbox_active = pair_s_act
        else:
            disp_source_factor = None

    # Sort all pairs by (table_lev, orbit_id, case_id) in one radix/lexsort
    n_cases = len(orbit_data.case_to_orbit)
    n_orbits = orbit_data.canonical_matrices.shape[1]
    sort_key = (
        pair_tlev.astype(np.int64) * (n_orbits * n_cases)
        + pair_orbit.astype(np.int64) * n_cases
        + pair_case.astype(np.int64)
    )
    order = np.argsort(sort_key, kind="stable")
    s_tlev = pair_tlev[order]
    s_orbit = pair_orbit[order]
    s_case = pair_case[order]
    s_t_act = pair_t_act[order]
    s_s_act = pair_s_act[order]
    s_scales = None if all_unit_scale else pair_scales[order]

    # Split into (table_lev, orbit_id) buckets and inner case_id runs
    bucket_key = s_tlev.astype(np.int64) * n_orbits + s_orbit.astype(np.int64)
    b_bounds = np.flatnonzero(np.concatenate(([True], bucket_key[1:] != bucket_key[:-1], [True])))

    buckets: list[OrbitBucket] = []
    for bi in range(len(b_bounds) - 1):
        b_start, b_stop = int(b_bounds[bi]), int(b_bounds[bi + 1])
        b_tlev = int(s_tlev[b_start])
        b_orbit = int(s_orbit[b_start])
        sub_cases = s_case[b_start:b_stop]
        c_bounds = np.flatnonzero(
            np.concatenate(([True], sub_cases[1:] != sub_cases[:-1], [True]))
        )
        runs: list[SubCaseRun] = []
        for ci in range(len(c_bounds) - 1):
            r_start, r_stop = int(c_bounds[ci]), int(c_bounds[ci + 1])
            g_start, g_stop = b_start + r_start, b_start + r_stop
            t_slice = np.ascontiguousarray(s_t_act[g_start:g_stop], dtype=np.int32)
            s_slice = np.ascontiguousarray(s_s_act[g_start:g_stop], dtype=np.int32)
            # Check uniqueness of target boxes within this sub-case (almost always True)
            unique_t = bool(len(t_slice) <= 1 or len(np.unique(t_slice)) == len(t_slice))
            sc_slice = (
                None
                if s_scales is None
                else np.ascontiguousarray(s_scales[g_start:g_stop], dtype=np.float64)
            )
            if sc_slice is not None and np.all(sc_slice == 1.0):
                sc_slice = None
            runs.append(
                SubCaseRun(
                    case_id=int(sub_cases[r_start]),
                    start=r_start,
                    stop=r_stop,
                    sbox_active=s_slice,
                    tbox_active=t_slice,
                    scales=sc_slice,
                    unique_tboxes=unique_t,
                )
            )
        buckets.append(
            OrbitBucket(
                table_lev=b_tlev,
                orbit_id=b_orbit,
                n_pairs=b_stop - b_start,
                runs=tuple(runs),
            )
        )

    return List1GemmPlan(
        n_active_boxes=n_active,
        gather_idx=gather_idx,
        target_active_ids=target_active_ids,
        target_gather_idx=target_gather_idx,
        buckets=tuple(buckets),
        disp_source_active=disp_source_active,
        disp_source_factor=disp_source_factor,
        disp_tbox_active=disp_tbox_active,
        disp_sbox_active=disp_sbox_active,
        target_ext_table_lev=target_ext_table_lev,
        target_ext_scale=target_ext_scale,
    )


def execute_list1_gemm(
    orbit_data: GroupedOrbitMatrices,
    plan: List1GemmPlan,
    mode_coefs_host: np.ndarray,
    result_host: np.ndarray,
) -> np.ndarray:
    """Execute List 1 near-field evaluation via grouped canonical-orbit BLAS GEMM."""
    if plan.n_active_boxes == 0:
        return result_host

    eval_dtype = orbit_data.canonical_matrices.dtype
    n_q = orbit_data.n_q_points
    c_boxes = np.asarray(mode_coefs_host[plan.gather_idx], dtype=eval_dtype)
    p_boxes = np.zeros((plan.n_active_boxes, n_q), dtype=eval_dtype)

    canon_mats = orbit_data.canonical_matrices
    fwd_perms = orbit_data.case_fwd_perm
    inv_perms = orbit_data.case_inv_perm

    # Reusable tiled GEMM input/output buffers (zero per-bucket allocations)
    max_tile = min(_TILE_PAIRS, max((b.n_pairs for b in plan.buckets), default=0))
    x_buf = np.empty((max_tile, n_q), dtype=eval_dtype) if max_tile > 0 else None
    y_buf = np.empty((max_tile, n_q), dtype=eval_dtype) if max_tile > 0 else None
    ident = np.arange(n_q, dtype=np.int32)
    is_ident_inv = [bool(np.array_equal(inv_perms[c], ident)) for c in range(len(inv_perms))]
    is_ident_fwd = [bool(np.array_equal(fwd_perms[c], ident)) for c in range(len(fwd_perms))]

    def _scatter_run(tboxes, y_slice, case_id, unique_t):
        contrib = y_slice if is_ident_fwd[case_id] else y_slice[:, fwd_perms[case_id]]
        if unique_t:
            p_boxes[tboxes] += contrib
        else:
            np.add.at(p_boxes, tboxes, contrib)

    for bucket in plan.buckets:
        mat = canon_mats[bucket.table_lev, bucket.orbit_id]  # (n_q, n_q)
        assert x_buf is not None and y_buf is not None
        if bucket.n_pairs <= _TILE_PAIRS:
            x_view = x_buf[: bucket.n_pairs]
            y_view = y_buf[: bucket.n_pairs]
            for run in bucket.runs:
                dest = x_view[run.start : run.stop]
                if is_ident_inv[run.case_id]:
                    np.take(c_boxes, run.sbox_active, axis=0, out=dest)
                else:
                    dest[:] = c_boxes[run.sbox_active][:, inv_perms[run.case_id]]
                if run.scales is not None:
                    dest *= run.scales[:, None]
            np.matmul(x_view, mat, out=y_view)
            for run in bucket.runs:
                _scatter_run(
                    run.tbox_active,
                    y_view[run.start : run.stop],
                    run.case_id,
                    run.unique_tboxes,
                )
        else:
            # Tiled execution across runs so every GEMM stays large and cache-friendly
            for run in bucket.runs:
                run_len = run.stop - run.start
                inv_p = inv_perms[run.case_id]
                ident_inv = is_ident_inv[run.case_id]
                for off in range(0, run_len, _TILE_PAIRS):
                    end = min(run_len, off + _TILE_PAIRS)
                    cnt = end - off
                    x_view = x_buf[:cnt]
                    y_view = y_buf[:cnt]
                    if ident_inv:
                        np.take(c_boxes, run.sbox_active[off:end], axis=0, out=x_view)
                    else:
                        x_view[:] = c_boxes[run.sbox_active[off:end]][:, inv_p]
                    if run.scales is not None:
                        x_view *= run.scales[off:end, None]
                    np.matmul(x_view, mat, out=y_view)
                    _scatter_run(
                        run.tbox_active[off:end],
                        y_view,
                        run.case_id,
                        run.unique_tboxes,
                    )

    # Rank-1 2D Laplace log displacement: O(B * N_q) scalar-per-box update
    if plan.disp_source_factor is not None:
        assert plan.disp_tbox_active is not None and plan.disp_sbox_active is not None
        nmlz0 = orbit_data.mode_nmlz[0]
        box_mass = (c_boxes @ nmlz0) * plan.disp_source_factor
        tbox_disp = np.zeros(plan.n_active_boxes, dtype=eval_dtype)
        np.add.at(tbox_disp, plan.disp_tbox_active, box_mass[plan.disp_sbox_active])
        p_boxes += tbox_disp[:, None]

    # Exterior normalizer term for potential_kind == 2
    if plan.target_ext_table_lev is not None and plan.target_ext_scale is not None:
        ext_nmlz = orbit_data.exterior_mode_nmlz[plan.target_ext_table_lev]
        p_boxes[plan.target_active_ids] += (
            c_boxes[plan.target_active_ids] * ext_nmlz * plan.target_ext_scale[:, None]
        )

    result_host[plan.target_gather_idx] = p_boxes[plan.target_active_ids]
    return result_host
