# SPDX-License-Identifier: MIT
"""Portable device-resident Loopy canonical-orbit evaluator for List 1 tables.

Instead of decoding symmetry orbits inside a per-element scalar loop or
copying arrays back to host CPU BLAS, this module:

1. Unpacks only the distinct canonical case orbits (typically 4--14 in 3D,
   6--9 in 2D) into compact ``(n_tables * n_orbits, N_q, N_q)`` device matrices
   once per cached table payload.
2. Pre-encodes target-centric CSR neighbor metadata ``(sbox, mat_id, case_id,
   scale)`` sorted by ``(mat_id, case_id)`` per target box once per traversal
   layout and uploads it to the OpenCL device.
3. Executes List 1 entirely on device in a single transformed Loopy kernel
   (plus an optional :math:`O(B N_q)` Loopy kernel for the 2D Laplace
   single-table rank-1 logarithmic displacement term):

   - **CPU transform** (``ti -> g.0``): unit-stride inner FMA loop over
     canonical target modes in private L1-resident scratch buffers.
   - **GPU transform** (``ti -> g.0, t -> l.0``): one workgroup per target box,
     collaborative ``__local`` (shared) source buffer ``x_s``, private register
     accumulators, and zero atomics or scatter races.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import weakref
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from loopty import Rows

from volumential.wranglers._list_loopty_kernels import (
    copy_1d_to_strided,
    ensure_contiguous_1d,
    list1_box_disp_mass_schedule,
    list1_canon_csr_cpu_staged_schedule,
    list1_canon_csr_schedule,
    list1_target_init_schedule,
)


# Process-wide weakref executor cache keyed by cl.Context -> (cache_key -> weakref(exec))
# so live wranglers share compiled Loopy executors without retaining OpenCL contexts.
_LIST1_CANON_EXECUTOR_CACHE: WeakKeyDictionary = WeakKeyDictionary()
_MAX_OVERRIDE_QUEUE_CACHE = 8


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
    canon_cases: np.ndarray | None = None  # (n_orbits,) int32


@dataclass(frozen=True)
class GroupedOrbitDeviceData:
    """Device buffers for :class:`GroupedOrbitMatrices` cached per context."""

    canon_mats_dev: cla.Array  # (n_mats, n_q, n_q)
    canon_mats_T_dev: cla.Array  # (n_mats, n_q, n_q)
    case_inv_perm_dev: cla.Array  # (n_cases, n_q) int32
    case_fwd_perm_dev: cla.Array  # (n_cases, n_q) int32
    mode_nmlz0_dev: cla.Array  # (n_q,)
    exterior_mode_nmlz_dev: cla.Array  # (n_tables, n_q)


@dataclass(frozen=True)
class List1CanonicalCSRPlan:
    """Cached device-resident CSR plan for the Loopy canonical-orbit evaluator."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    box_gather_idx_dev: cla.Array  # (n_active_boxes, n_q) int64
    target_gather_idx_dev: cla.Array  # (n_tboxes, n_q) int64
    csr_starts_dev: cla.Array  # (n_tboxes + 1,) int32
    pair_sbox_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_mat_id_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_case_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_scale_dev: cla.Array  # (max(n_pairs, 1),) float64
    disp_source_factor_dev: cla.Array | None  # (n_active_boxes,) float64
    target_ext_table_lev_dev: cla.Array | None  # (n_tboxes,) int32
    target_ext_scale_dev: cla.Array | None  # (n_tboxes,) float64
    box_gather_idx_i32_dev: cla.Array | None = None  # (n_active_boxes, n_q) int32
    target_gather_idx_i32_dev: cla.Array | None = None  # (n_tboxes, n_q) int32
    csr_counts_dev: cla.Array | None = None  # (n_tboxes,) int64
    csr_counts_i32_dev: cla.Array | None = None  # (n_tboxes,) int32
    max_pairs: int = 0
    pair_sbox_rows_dev: cla.Array | None = None  # (n_pairs,) int32
    pair_mat_id_rows_dev: cla.Array | None = None  # (n_pairs,) int32
    pair_case_rows_dev: cla.Array | None = None  # (n_pairs,) int32
    pair_scale_rows_dev: cla.Array | None = None  # (n_pairs,) float64


def _unpack_arithmetic_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
) -> np.ndarray:
    """Vectorized unpacking of canonical case matrices from arithmetic ORBIT data."""
    from volumential.orbit_arithmetic import (
        decode_mode_axes_all,
        evaluate_case_compact_arithmetic_entries,
    )

    n_tables = table_data.shape[0]
    n_q = q_order**dim
    n_orbits = len(canon_cases)
    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)

    axes_raw = decode_mode_axes_all(n_q, q_order, dim)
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

    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        entry_id, entry_sign = evaluate_case_compact_arithmetic_entries(
            int(c0_raw),
            s_raw=s_raw,
            t_raw=t_raw,
            case_orbit_ranks=case_orbit_ranks,
            case_value_offsets=case_value_offsets,
            case_axis_perm=case_axis_perm,
            case_axis_sign=case_axis_sign,
            case_axis_group=case_axis_group,
            axis_sign_power=axis_sign_power,
            axis_direction_signs=axis_direction_signs,
            direction_sign_axis=direction_sign_axis,
            q_order=q_order,
            dim=dim,
        )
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
        canon_cases=np.ascontiguousarray(canon_cases, dtype=np.int32),
    )


def upload_grouped_orbit_matrices(
    queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices
) -> GroupedOrbitDeviceData:
    """Upload :class:`GroupedOrbitMatrices` arrays to the OpenCL device once."""
    n_q = orbit_data.n_q_points
    cm_flat = np.ascontiguousarray(orbit_data.canonical_matrices.reshape(-1, n_q, n_q))
    cm_T_flat = np.ascontiguousarray(np.swapaxes(cm_flat, -1, -2))
    return GroupedOrbitDeviceData(
        canon_mats_dev=cla.to_device(queue, cm_flat),
        canon_mats_T_dev=cla.to_device(queue, cm_T_flat),
        case_inv_perm_dev=cla.to_device(queue, orbit_data.case_inv_perm),
        case_fwd_perm_dev=cla.to_device(queue, orbit_data.case_fwd_perm),
        mode_nmlz0_dev=cla.to_device(queue, np.ascontiguousarray(orbit_data.mode_nmlz[0])),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.exterior_mode_nmlz)
        ),
    )


def _scaling_power_and_log_flag(evaluator) -> tuple[int, bool] | None:
    """Return ``(extent_power, has_2d_laplace_log_disp)`` if compatible, else ``None``."""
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
        return evaluator._inferred_scaling_spec()
    return None


def build_list1_loopy_plan(
    *,
    queue: cl.CommandQueue,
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
) -> List1CanonicalCSRPlan | None:
    """Build a cached device-resident CSR plan for the Loopy canonical-orbit kernel.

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

    def _empty_plan() -> List1CanonicalCSRPlan:
        return List1CanonicalCSRPlan(
            n_active_boxes=0,
            n_tboxes=0,
            n_pairs=0,
            box_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64)),
            target_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64)),
            csr_starts_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_mat_id_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_case_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_scale_dev=cla.to_device(queue, np.zeros(1, dtype=np.float64)),
            disp_source_factor_dev=None,
            target_ext_table_lev_dev=None,
            target_ext_scale_dev=None,
        )

    if len(target_boxes_i32) == 0:
        return _empty_plan()

    # Filter out empty target boxes (matching `if tid < n_box_targets`)
    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
        return None
    nonempty_tmask = tbox_counts == n_q
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]
    n_tboxes = len(nonempty_tboxes)
    if n_tboxes == 0:
        return _empty_plan()

    # Expand (tgt_pos, sbox) pairs in target-box CSR order
    row_lens = np.diff(starts_i64)
    if np.all(nonempty_tmask):
        pair_tgt_pos = np.repeat(np.arange(n_tboxes, dtype=np.int32), row_lens)
        pair_sbox = lists_i32
    else:
        kept_rows = np.flatnonzero(nonempty_tmask)
        t_parts = []
        s_parts = []
        for tgt_pos, idx in enumerate(kept_rows):
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tgt_pos = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        pair_sbox = np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)

    # Drop any empty source boxes
    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q)):
            return None
        s_nonempty = s_cnts == n_q
        if not np.all(s_nonempty):
            pair_tgt_pos = pair_tgt_pos[s_nonempty]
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

    begs = starts_pt_i64[active_boxes]  # (n_active,)
    raw_idx = begs[:, None] + np.arange(n_q, dtype=np.int64)[None, :]
    box_lids = lids_i32[raw_idx]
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
    if gather_idx.size and int(gather_idx.max()) >= 2**31:
        return None
    box_gather_idx_i32_dev = cla.to_device(
        queue, np.ascontiguousarray(gather_idx, dtype=np.int32)
    )
    target_gather_idx_i32_dev = cla.to_device(
        queue, np.ascontiguousarray(target_gather_idx, dtype=np.int32)
    )

    # Exterior normalizer metadata for potential_kind == 2
    target_ext_table_lev_dev = None
    target_ext_scale_dev = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        if per_level_tables:
            t_ext_tlev = np.clip(
                t_levs - table_starting_level, 0, orbit_data.n_tables - 1
            ).astype(np.int32)
        else:
            t_ext_tlev = np.zeros(n_tboxes, dtype=np.int32)
        if scaling_power == 0:
            t_ext_scale = np.ones(n_tboxes, dtype=np.float64)
        else:
            t_ext = float(root_extent) * (0.5 ** t_levs.astype(np.float64))
            t_ext_scale = (t_ext / float(table_root_extent)) ** scaling_power
        target_ext_table_lev_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_tlev))
        target_ext_scale_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_scale))

    n_pairs = int(pair_sbox.size)
    if n_pairs == 0:
        return List1CanonicalCSRPlan(
            n_active_boxes=n_active,
            n_tboxes=n_tboxes,
            n_pairs=0,
            box_gather_idx_dev=cla.to_device(queue, gather_idx),
            target_gather_idx_dev=cla.to_device(queue, target_gather_idx),
            csr_starts_dev=cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_mat_id_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_case_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_scale_dev=cla.to_device(queue, np.zeros(1, dtype=np.float64)),
            disp_source_factor_dev=None,
            target_ext_table_lev_dev=target_ext_table_lev_dev,
            target_ext_scale_dev=target_ext_scale_dev,
            box_gather_idx_i32_dev=box_gather_idx_i32_dev,
            target_gather_idx_i32_dev=target_gather_idx_i32_dev,
            csr_counts_dev=cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int64)),
            csr_counts_i32_dev=cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int32)),
            max_pairs=1,
            pair_sbox_rows_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_mat_id_rows_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_case_rows_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_scale_rows_dev=cla.empty(queue, (0,), dtype=np.float64),
        )

    # Encode case_id for all pairs vectorized (exact match to NearFieldFromCSR.codegen_vec_id)
    pair_tbox = nonempty_tboxes[pair_tgt_pos]
    s_levs = box_levels[pair_sbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    vec_id_f = np.zeros(n_pairs, dtype=np.float64)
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
    pair_case = orbit_data.case_indices[vec_id].astype(np.int32)
    pair_orbit = orbit_data.case_to_orbit[pair_case].astype(np.int32)

    if per_level_tables:
        pair_tlev = np.clip(
            s_levs - table_starting_level, 0, orbit_data.n_tables - 1
        ).astype(np.int32)
    else:
        pair_tlev = np.zeros(n_pairs, dtype=np.int32)

    n_orbits = int(orbit_data.canonical_matrices.shape[1])
    pair_mat_id = (pair_tlev * n_orbits + pair_orbit).astype(np.int32)
    pair_s_act = box_to_active[pair_sbox].astype(np.int32)

    # Per-pair combined scalar: scaling(sbox_extent) * case_sign[case_id]
    case_sgn = orbit_data.case_sign[pair_case].astype(np.float64)
    if scaling_power == 0:
        pair_scales = case_sgn
    else:
        ratio = s_ext / float(table_root_extent)
        pair_scales = (ratio**scaling_power) * case_sgn

    # Sort pairs by (tgt_pos, mat_id, case_id) so each target box's neighbors are
    # contiguous in CSR order and grouped by canonical matrix for L1/L2 locality.
    order = np.lexsort((pair_case, pair_mat_id, pair_tgt_pos))
    s_tgt_pos = pair_tgt_pos[order]
    s_sbox = np.ascontiguousarray(pair_s_act[order], dtype=np.int32)
    s_mat_id = np.ascontiguousarray(pair_mat_id[order], dtype=np.int32)
    s_case = np.ascontiguousarray(pair_case[order], dtype=np.int32)
    s_scale = np.ascontiguousarray(pair_scales[order], dtype=np.float64)

    counts_per_t = np.bincount(s_tgt_pos, minlength=n_tboxes).astype(np.int32)
    csr_starts = np.empty(n_tboxes + 1, dtype=np.int32)
    csr_starts[0] = 0
    np.cumsum(counts_per_t, out=csr_starts[1:])

    # Rank-1 2D Laplace log displacement metadata (O(B * N_q))
    disp_source_factor_dev = None
    if has_log_disp:
        act_levs = box_levels[active_boxes].astype(np.float64)
        act_ratio = (float(root_extent) * (0.5**act_levs)) / float(table_root_extent)
        disp_factor = (-0.5 / math.pi) * (act_ratio**2) * np.log(act_ratio)
        if np.any(disp_factor != 0.0):
            disp_source_factor_dev = cla.to_device(
                queue, np.ascontiguousarray(disp_factor, dtype=np.float64)
            )

    pair_sbox_dev = cla.to_device(queue, s_sbox)
    pair_mat_id_dev = cla.to_device(queue, s_mat_id)
    pair_case_dev = cla.to_device(queue, s_case)
    pair_scale_dev = cla.to_device(queue, s_scale)
    return List1CanonicalCSRPlan(
        n_active_boxes=n_active,
        n_tboxes=n_tboxes,
        n_pairs=n_pairs,
        box_gather_idx_dev=cla.to_device(queue, gather_idx),
        target_gather_idx_dev=cla.to_device(queue, target_gather_idx),
        csr_starts_dev=cla.to_device(queue, csr_starts),
        pair_sbox_dev=pair_sbox_dev,
        pair_mat_id_dev=pair_mat_id_dev,
        pair_case_dev=pair_case_dev,
        pair_scale_dev=pair_scale_dev,
        disp_source_factor_dev=disp_source_factor_dev,
        target_ext_table_lev_dev=target_ext_table_lev_dev,
        target_ext_scale_dev=target_ext_scale_dev,
        box_gather_idx_i32_dev=box_gather_idx_i32_dev,
        target_gather_idx_i32_dev=target_gather_idx_i32_dev,
        csr_counts_dev=cla.to_device(
            queue, np.ascontiguousarray(counts_per_t, dtype=np.int64)
        ),
        csr_counts_i32_dev=cla.to_device(
            queue, np.ascontiguousarray(counts_per_t, dtype=np.int32)
        ),
        max_pairs=(int(counts_per_t.max()) + 1 if n_tboxes > 0 else 1),
        pair_sbox_rows_dev=pair_sbox_dev,
        pair_mat_id_rows_dev=pair_mat_id_dev,
        pair_case_rows_dev=pair_case_dev,
        pair_scale_rows_dev=pair_scale_dev,
    )


def _get_cached_compiled(wrangler, queue: cl.CommandQueue, key: tuple, build_fn):
    """Return a compiled Loopty call shared weakly per context and owned by *wrangler*.

    Entries for the wrangler's own queue are kept in its primary cache; transient
    queue overrides (e.g. ``accumulate(..., queue=other_queue)``) are kept in a
    small bounded LRU so dropped caller queues are not retained indefinitely.
    """
    primary_queue = getattr(wrangler, "queue", None)
    is_override = primary_queue is not None and queue != primary_queue

    if is_override:
        override_cache = getattr(wrangler, "_list1_canon_override_executors", None)
        if override_cache is None:
            override_cache = OrderedDict()
            wrangler._list1_canon_override_executors = override_cache
        cached = override_cache.get(key)
        if cached is not None:
            if cached.queue == queue:
                override_cache.move_to_end(key)
                return cached
            override_cache.pop(key, None)
        target_cache = override_cache
    else:
        local_cache = getattr(wrangler, "_list1_canon_executors", None)
        if local_cache is None:
            local_cache = OrderedDict()
            wrangler._list1_canon_executors = local_cache
        cached = local_cache.get(key)
        if cached is not None:
            if cached.queue == queue:
                return cached
            local_cache.pop(key, None)
        target_cache = local_cache

    ctx = queue.context
    try:
        ctx_cache = _LIST1_CANON_EXECUTOR_CACHE.get(ctx)
        if ctx_cache is None:
            ctx_cache = {}
            _LIST1_CANON_EXECUTOR_CACHE[ctx] = ctx_cache
    except TypeError:
        ctx_cache = None

    if ctx_cache is not None:
        ref = ctx_cache.get(key)
        if ref is not None:
            shared = ref()
            if shared is not None and shared.queue == queue:
                target_cache[key] = shared
                if is_override:
                    while len(target_cache) > _MAX_OVERRIDE_QUEUE_CACHE:
                        target_cache.popitem(last=False)
                return shared
            if shared is None:
                ctx_cache.pop(key, None)

    compiled = build_fn()
    if ctx_cache is not None:
        if len(ctx_cache) > 64:
            dead = [k for k, r in ctx_cache.items() if r() is None]
            for k in dead:
                ctx_cache.pop(k, None)
        try:
            ctx_cache[key] = weakref.ref(compiled)
        except TypeError:
            pass
    target_cache[key] = compiled
    if is_override:
        while len(target_cache) > _MAX_OVERRIDE_QUEUE_CACHE:
            target_cache.popitem(last=False)
    return compiled


def _resolve_transform_kind(
    queue: cl.CommandQueue,
    n_q: int,
    requested: str = "auto",
    work_itemsize: int = 16,
) -> str:
    """Choose ``'cpu'`` or ``'gpu'`` Loopy transform for *queue* and *n_q*."""
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown list1_transform={requested!r}; expected 'auto', 'cpu', or 'gpu'"
        )
    device = getattr(queue, "device", None)
    max_wg = int(getattr(device, "max_work_group_size", 256)) if device is not None else 256
    if device is not None:
        wi_sizes = getattr(device, "max_work_item_sizes", None)
        if wi_sizes:
            max_wg = min(max_wg, int(wi_sizes[0]))
        local_mem = int(getattr(device, "local_mem_size", 0))
        if local_mem > 0 and n_q * work_itemsize > local_mem:
            max_wg = 0
    if requested == "gpu":
        return "gpu" if n_q <= max_wg else "cpu"
    if requested == "cpu":
        return "cpu"
    device_is_cpu = bool(device is not None and (device.type & cl.device_type.CPU))
    if device_is_cpu or n_q > max_wg:
        return "cpu"
    return "gpu"


def execute_list1_loopy(
    *,
    wrangler,
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    orbit_dev: GroupedOrbitDeviceData,
    plan: List1CanonicalCSRPlan,
    mode_coefs,
    out_pot,
    transform: str = "auto",
    accumulate: bool = False,
) -> tuple[Any, cl.Event]:
    """Execute List 1 near-field evaluation on device via transformed Loopy kernels."""
    if plan.n_tboxes == 0:
        return out_pot, cl.enqueue_marker(queue)

    mode_coefs_dev = (
        mode_coefs
        if isinstance(mode_coefs, cla.Array)
        else cla.to_device(queue, np.ascontiguousarray(mode_coefs))
    )
    mode_coefs_dev = ensure_contiguous_1d(queue, mode_coefs_dev)
    out_is_dev = isinstance(out_pot, cla.Array)
    out_pot_dev = (
        out_pot
        if out_is_dev
        else cla.to_device(queue, np.ascontiguousarray(out_pot))
    )
    out_needs_copyback = out_is_dev and not out_pot_dev.flags.c_contiguous
    out_work_dev = (
        ensure_contiguous_1d(queue, out_pot_dev) if out_needs_copyback else out_pot_dev
    )

    n_q = orbit_data.n_q_points
    coef_dtype = np.dtype(mode_coefs_dev.dtype)
    mat_dtype = np.dtype(orbit_dev.canon_mats_T_dev.dtype)
    res_dtype = np.dtype(out_work_dev.dtype)
    work_dtype = np.result_type(coef_dtype, mat_dtype)
    if not np.issubdtype(coef_dtype, np.inexact):
        mode_coefs_dev = mode_coefs_dev.astype(work_dtype, queue=queue)
        coef_dtype = np.dtype(mode_coefs_dev.dtype)
    has_disp = plan.disp_source_factor_dev is not None
    has_ext = (
        plan.target_ext_table_lev_dev is not None
        and plan.target_ext_scale_dev is not None
    )
    transform_kind = _resolve_transform_kind(
        queue, n_q, transform, work_itemsize=work_dtype.itemsize
    )

    box_gather_i32 = (
        plan.box_gather_idx_i32_dev
        if plan.box_gather_idx_i32_dev is not None
        else plan.box_gather_idx_dev.with_queue(queue).astype(np.int32, queue=queue)
    )
    target_gather_i32 = (
        plan.target_gather_idx_i32_dev
        if plan.target_gather_idx_i32_dev is not None
        else plan.target_gather_idx_dev.with_queue(queue).astype(np.int32, queue=queue)
    )
    csr_counts = (
        plan.csr_counts_dev
        if plan.csr_counts_dev is not None
        else (
            plan.csr_starts_dev.with_queue(queue)[1:]
            - plan.csr_starts_dev.with_queue(queue)[:-1]
        ).astype(np.int64, queue=queue)
    )
    pair_sbox_rows = (
        plan.pair_sbox_rows_dev
        if plan.pair_sbox_rows_dev is not None
        else plan.pair_sbox_dev[: plan.n_pairs]
    )
    pair_mat_id_rows = (
        plan.pair_mat_id_rows_dev
        if plan.pair_mat_id_rows_dev is not None
        else plan.pair_mat_id_dev[: plan.n_pairs]
    )
    pair_case_rows = (
        plan.pair_case_rows_dev
        if plan.pair_case_rows_dev is not None
        else plan.pair_case_dev[: plan.n_pairs]
    )
    pair_scale_rows = (
        plan.pair_scale_rows_dev
        if plan.pair_scale_rows_dev is not None
        else plan.pair_scale_dev[: plan.n_pairs]
    )

    dep_arrays = [
        mode_coefs_dev,
        out_work_dev,
        orbit_dev.canon_mats_T_dev,
        orbit_dev.case_inv_perm_dev,
        orbit_dev.case_fwd_perm_dev,
        box_gather_i32,
        target_gather_i32,
        plan.csr_starts_dev,
        csr_counts,
        pair_sbox_rows,
        pair_mat_id_rows,
        pair_case_rows,
        pair_scale_rows,
    ]
    if has_disp:
        dep_arrays.extend([orbit_dev.mode_nmlz0_dev, plan.disp_source_factor_dev])
    if has_ext:
        dep_arrays.extend([
            orbit_dev.exterior_mode_nmlz_dev,
            plan.target_ext_table_lev_dev,
            plan.target_ext_scale_dev,
        ])
    wait_for = [e for a in dep_arrays if a is not None for e in getattr(a, "events", ())]
    extra_kwargs: dict[str, Any] = {}

    if has_disp:
        nmlz_dtype = np.dtype(orbit_dev.mode_nmlz0_dev.dtype)
        disp_key = (
            "box_disp_mass",
            id(queue),
            coef_dtype.str,
            nmlz_dtype.str,
            work_dtype.str,
        )
        disp_compiled = _get_cached_compiled(
            wrangler,
            queue,
            disp_key,
            lambda: list1_box_disp_mass_schedule(
                coef_dtype, nmlz_dtype, work_dtype
            )
            .compiled(queue)
            .checking_once("box_gather_idx"),
        )
        box_disp_mass_dev = cla.empty(queue, (plan.n_active_boxes,), dtype=work_dtype)
        disp_compiled(
            wait_for=wait_for or None,
            mode_coefs=mode_coefs_dev,
            box_gather_idx=box_gather_i32,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev,
            disp_source_factor=plan.disp_source_factor_dev,
            box_disp_mass=box_disp_mass_dev,
        )
        evt_disp = disp_compiled.last_event
        wait_for = [evt_disp] if evt_disp is not None else []
        extra_kwargs["box_disp_mass"] = box_disp_mass_dev

    if has_ext:
        extra_kwargs["ext_nmlz"] = orbit_dev.exterior_mode_nmlz_dev
        extra_kwargs["target_ext_table_lev"] = plan.target_ext_table_lev_dev
        extra_kwargs["target_ext_scale"] = plan.target_ext_scale_dev

    def _run_main(kind: str):
        nonlocal wait_for
        if kind == "cpu":
            # Stage per-pair gathered source modes into a private length-n_q
            # window so each pair gathers mode_coefs once instead of n_q times.
            if not accumulate or has_disp or has_ext:
                init_key = (
                    "list1_target_init",
                    id(queue),
                    coef_dtype.str,
                    mat_dtype.str,
                    res_dtype.str,
                    has_disp,
                    has_ext,
                    accumulate,
                )
                init_compiled = _get_cached_compiled(
                    wrangler,
                    queue,
                    init_key,
                    lambda: list1_target_init_schedule(
                        coef_dtype,
                        mat_dtype,
                        res_dtype,
                        has_disp=has_disp,
                        has_ext=has_ext,
                        accumulate=accumulate,
                    )
                    .compiled(queue)
                    .checking_once(),
                )
                init_kwargs: dict[str, Any] = {
                    "result": out_work_dev,
                    "target_gather_idx": target_gather_i32,
                }
                if has_disp:
                    init_kwargs["pairs"] = csr_counts
                    init_kwargs["pair_sbox"] = Rows(
                        pair_sbox_rows, offsets=plan.csr_starts_dev
                    )
                    init_kwargs["box_disp_mass"] = extra_kwargs["box_disp_mass"]
                if has_ext:
                    init_kwargs["mode_coefs"] = mode_coefs_dev
                    init_kwargs["ext_nmlz"] = extra_kwargs["ext_nmlz"]
                    init_kwargs["target_ext_table_lev"] = extra_kwargs[
                        "target_ext_table_lev"
                    ]
                    init_kwargs["target_ext_scale"] = extra_kwargs["target_ext_scale"]
                init_compiled(wait_for=wait_for or None, **init_kwargs)
                evt_init = init_compiled.last_event
                if evt_init is not None:
                    wait_for = [evt_init]

            if plan.n_pairs == 0:
                return wait_for[0] if wait_for else None

            csr_counts_i32 = (
                plan.csr_counts_i32_dev
                if plan.csr_counts_i32_dev is not None
                else csr_counts.with_queue(queue).astype(np.int32, queue=queue)
            )
            max_pairs = (
                plan.max_pairs
                if plan.max_pairs > 0
                else int(csr_counts_i32.get(queue=queue).max()) + 1
            )
            staged_deps = list(wait_for)
            staged_deps.extend(getattr(csr_counts_i32, "events", ()))
            staged_key = (
                "list1_canon_csr",
                id(queue),
                n_q,
                coef_dtype.str,
                mat_dtype.str,
                res_dtype.str,
                "cpu",
            )
            staged_compiled = _get_cached_compiled(
                wrangler,
                queue,
                staged_key,
                lambda: list1_canon_csr_cpu_staged_schedule(
                    n_q, coef_dtype, mat_dtype, res_dtype
                )
                .compiled(queue)
                .checking_once(),
            )
            staged_compiled(
                wait_for=staged_deps or None,
                max_pairs=max_pairs,
                canon_mats_T=orbit_dev.canon_mats_T_dev,
                mode_coefs=mode_coefs_dev,
                result=out_work_dev,
                case_inv_perm=orbit_dev.case_inv_perm_dev,
                case_fwd_perm=orbit_dev.case_fwd_perm_dev,
                box_gather_idx=box_gather_i32,
                target_gather_idx=target_gather_i32,
                pairs=csr_counts_i32,
                pair_sbox=Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
                pair_mat_id=Rows(pair_mat_id_rows, offsets=plan.csr_starts_dev),
                pair_case=Rows(pair_case_rows, offsets=plan.csr_starts_dev),
                pair_scale=Rows(pair_scale_rows, offsets=plan.csr_starts_dev),
            )
            return staged_compiled.last_event

        main_key = (
            "list1_canon_csr",
            id(queue),
            coef_dtype.str,
            mat_dtype.str,
            res_dtype.str,
            has_disp,
            has_ext,
            accumulate,
            kind,
        )
        main_compiled = _get_cached_compiled(
            wrangler,
            queue,
            main_key,
            lambda: list1_canon_csr_schedule(
                coef_dtype,
                mat_dtype,
                res_dtype,
                has_disp=has_disp,
                has_ext=has_ext,
                accumulate=accumulate,
                transform_kind=kind,
            )
            .compiled(queue)
            .checking_once(),
        )
        main_compiled(
            wait_for=wait_for or None,
            canon_mats_T=orbit_dev.canon_mats_T_dev,
            mode_coefs=mode_coefs_dev,
            result=out_work_dev,
            case_inv_perm=orbit_dev.case_inv_perm_dev,
            case_fwd_perm=orbit_dev.case_fwd_perm_dev,
            box_gather_idx=box_gather_i32,
            target_gather_idx=target_gather_i32,
            pairs=csr_counts,
            pair_sbox=Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
            pair_mat_id=Rows(pair_mat_id_rows, offsets=plan.csr_starts_dev),
            pair_case=Rows(pair_case_rows, offsets=plan.csr_starts_dev),
            pair_scale=Rows(pair_scale_rows, offsets=plan.csr_starts_dev),
            **extra_kwargs,
        )
        return main_compiled.last_event

    try:
        evt = _run_main(transform_kind)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            evt = _run_main("cpu")
        else:
            raise

    if evt is None:
        evt = cl.enqueue_marker(queue, wait_for=wait_for or None)

    if out_needs_copyback:
        evt = copy_1d_to_strided(queue, out_work_dev, out_pot_dev, wait_for=[evt])

    if out_is_dev:
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return out_pot_dev, evt

    evt_copy = cl.enqueue_copy(queue, out_pot, out_work_dev.data, wait_for=[evt])
    return out_pot, evt_copy
