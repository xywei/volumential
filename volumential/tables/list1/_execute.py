# SPDX-License-Identifier: MIT
"""Single-RHS List 1 CSR plan construction, GPU bucketing, and table dispatch.

Builds target-centric CSR interaction plans and cooperative ``__local`` GPU
degree buckets, launches checked single-RHS Loopty kernels on CPU or GPU, and
provides the shared :func:`apply_list1_tables` entry point used by both FMM
wranglers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    _array_layout_cache_token,
    _weak_cache_get,
    _weak_cache_put,
    _weak_set_add,
    _WeakCacheDict,
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
    to_host,
)
from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.schedule import (
    iter_csr_degree_buckets,
    next_pow2_at_least,
    specialize_schedule,
)
from volumential._runtime.tensor_ops import pack_int_to_inexact
from volumential.tables.list1._kernels import (
    list1_add_disp_schedule,
    list1_add_ext_schedule,
    list1_box_disp_mass_schedule,
    list1_canon_csr_cpu_staged_schedule,
    list1_canon_csr_gpu_schedule,
    list1_canon_local_gpu_schedule,
    list1_zero_targets_schedule,
)
from volumential.tables.list1._orbits import (
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    GroupedOrbitMetadata,
    List1CanonicalCSRPlan,
    _require_pyopencl,
    _resolve_orbit_mats_dev,
    upload_grouped_orbit_matrices,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
from volumential.tables.table import _table_data_fingerprint


# {{{ CSR plan construction & Loopty 0.8 execution


def _zero_pair_plan(
    queue: cl.CommandQueue,
    n_q: int,
    *,
    n_active: int = 0,
    n_tboxes: int = 0,
    box_gather_idx_dev: pyopencl.array.Array | None = None,
    target_gather_idx_dev: pyopencl.array.Array | None = None,
    box_gather_idx_i32_dev: pyopencl.array.Array | None = None,
    target_gather_idx_i32_dev: pyopencl.array.Array | None = None,
    target_ext_table_lev_dev: pyopencl.array.Array | None = None,
    target_ext_scale_dev: pyopencl.array.Array | None = None,
) -> List1CanonicalCSRPlan:
    """Build a :class:`List1CanonicalCSRPlan` with zero neighbor pairs."""
    _, cla = _require_pyopencl()
    zero_i32 = cla.to_device(queue, np.zeros(1, dtype=np.int32))
    box_g = (
        box_gather_idx_dev
        if box_gather_idx_dev is not None
        else (
            box_gather_idx_i32_dev
            if box_gather_idx_i32_dev is not None
            else cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64))
        )
    )
    tgt_g = (
        target_gather_idx_dev
        if target_gather_idx_dev is not None
        else (
            target_gather_idx_i32_dev
            if target_gather_idx_i32_dev is not None
            else cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64))
        )
    )
    has_boxes = n_tboxes > 0
    return List1CanonicalCSRPlan(
        n_active_boxes=n_active,
        n_tboxes=n_tboxes,
        n_pairs=0,
        box_gather_idx_dev=box_g,
        target_gather_idx_dev=tgt_g,
        csr_starts_dev=cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32)),
        pair_sbox_dev=zero_i32,
        pair_mat_id_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
        pair_case_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
        pair_scale_dev=cla.to_device(queue, np.zeros(1, dtype=np.float64)),
        disp_source_factor_dev=None,
        target_ext_table_lev_dev=target_ext_table_lev_dev,
        target_ext_scale_dev=target_ext_scale_dev,
        box_gather_idx_i32_dev=box_gather_idx_i32_dev,
        target_gather_idx_i32_dev=target_gather_idx_i32_dev,
        csr_counts_i32_dev=(
            cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int32)) if has_boxes else None
        ),
        max_pairs=1 if has_boxes else 0,
        pair_sbox_rows_dev=cla.empty(queue, (0,), dtype=np.int32) if has_boxes else None,
        pair_mat_id_rows_dev=cla.empty(queue, (0,), dtype=np.int32) if has_boxes else None,
        pair_case_rows_dev=cla.empty(queue, (0,), dtype=np.int32) if has_boxes else None,
        pair_scale_rows_dev=cla.empty(queue, (0,), dtype=np.float64) if has_boxes else None,
    )


def build_list1_loopy_plan(
    *,
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices | GroupedOrbitMetadata,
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
    """Build a cached device-resident CSR plan for the Loopty canonical-orbit kernel.

    Returns ``None`` if any active box is only partially populated or exceeds
    ``int32`` particle indexing.
    """
    _, cla = _require_pyopencl()
    n_q = orbit_data.n_q_points
    dim = orbit_data.dim
    target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
    if len(target_boxes_i32) == 0:
        return _zero_pair_plan(queue, n_q)

    starts_i64 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64)
    lists_i32 = np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
    counts_i32 = np.asarray(box_target_counts, dtype=np.int32)
    starts_pt_i64 = np.asarray(box_target_starts, dtype=np.int64)
    lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)

    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
        return None
    nonempty_tmask = tbox_counts == n_q
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]
    n_tboxes = len(nonempty_tboxes)
    if n_tboxes == 0:
        return _zero_pair_plan(queue, n_q)

    row_lens = np.diff(starts_i64)
    if np.all(nonempty_tmask):
        pair_tgt_pos = np.repeat(np.arange(n_tboxes, dtype=np.int32), row_lens)
        pair_sbox = lists_i32
    else:
        kept_rows = np.flatnonzero(nonempty_tmask)
        t_parts, s_parts = [], []
        for tgt_pos, idx in enumerate(kept_rows):
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tgt_pos = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        pair_sbox = np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)

    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q)):
            return None
        s_nonempty = s_cnts == n_q
        if not np.all(s_nonempty):
            pair_tgt_pos = pair_tgt_pos[s_nonempty]
            pair_sbox = pair_sbox[s_nonempty]

    active_boxes = (
        np.unique(np.concatenate([nonempty_tboxes, pair_sbox]))
        if pair_sbox.size
        else np.unique(nonempty_tboxes)
    )
    n_active = len(active_boxes)
    box_to_active = np.full(len(box_levels), -1, dtype=np.int32)
    box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)

    raw_idx = starts_pt_i64[active_boxes, None] + np.arange(n_q, dtype=np.int64)[None, :]
    box_lids = lids_i32[raw_idx]
    if np.array_equal(box_lids[0], np.arange(n_q, dtype=np.int32)) and np.all(
        box_lids == box_lids[0:1]
    ):
        gather_idx = np.ascontiguousarray(raw_idx, dtype=np.int64)
    else:
        gather_idx = np.empty((n_active, n_q), dtype=np.int64)
        gather_idx[np.arange(n_active, dtype=np.int64)[:, None], box_lids] = raw_idx

    needs_i64_gidx = bool(gather_idx.size and int(gather_idx.max()) >= 2**31)
    gidx_dt = np.int64 if needs_i64_gidx else np.int32
    target_gather_idx = np.ascontiguousarray(
        gather_idx[box_to_active[nonempty_tboxes]], dtype=gidx_dt
    )
    box_gather_idx_dev = cla.to_device(
        queue, np.ascontiguousarray(gather_idx, dtype=gidx_dt)
    )
    target_gather_idx_dev = cla.to_device(queue, target_gather_idx)
    box_gather_idx_i32_dev = None if needs_i64_gidx else box_gather_idx_dev
    target_gather_idx_i32_dev = None if needs_i64_gidx else target_gather_idx_dev

    target_ext_table_lev_dev = target_ext_scale_dev = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        t_ext_tlev = (
            np.clip(t_levs - table_starting_level, 0, orbit_data.n_tables - 1).astype(np.int32)
            if per_level_tables
            else np.zeros(n_tboxes, dtype=np.int32)
        )
        t_ext_scale = (
            np.ones(n_tboxes, dtype=np.float64)
            if scaling_power == 0
            else (float(root_extent) * (0.5 ** t_levs.astype(np.float64)) / float(table_root_extent))
            ** scaling_power
        )
        target_ext_table_lev_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_tlev))
        target_ext_scale_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_scale))

    n_pairs = int(pair_sbox.size)
    if n_pairs == 0:
        return _zero_pair_plan(
            queue, n_q, n_active=n_active, n_tboxes=n_tboxes,
            box_gather_idx_dev=box_gather_idx_dev,
            target_gather_idx_dev=target_gather_idx_dev,
            box_gather_idx_i32_dev=box_gather_idx_i32_dev,
            target_gather_idx_i32_dev=target_gather_idx_i32_dev,
            target_ext_table_lev_dev=target_ext_table_lev_dev,
            target_ext_scale_dev=target_ext_scale_dev,
        )

    # Encode case_id for all pairs vectorized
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

    n_orbits = int(orbit_data.n_orbits)
    pair_mat_id = (pair_tlev * n_orbits + pair_orbit).astype(np.int32)
    pair_s_act = box_to_active[pair_sbox].astype(np.int32)

    case_sgn = orbit_data.case_sign[pair_case].astype(np.float64)
    if scaling_power == 0:
        pair_scales = case_sgn
    else:
        ratio = s_ext / float(table_root_extent)
        pair_scales = (ratio**scaling_power) * case_sgn

    # Sort pairs by (tgt_pos, mat_id, case_id) for L1/L2 locality.
    order = np.lexsort((pair_case, pair_mat_id, pair_tgt_pos))
    s_tgt_pos = pair_tgt_pos[order]
    s_sbox = np.ascontiguousarray(pair_s_act[order], dtype=np.int32)
    s_mat_id = np.ascontiguousarray(pair_mat_id[order], dtype=np.int32)
    s_case = np.ascontiguousarray(pair_case[order], dtype=np.int32)
    s_scale = np.ascontiguousarray(pair_scales[order], dtype=np.float64)

    counts_per_t_i64 = np.bincount(s_tgt_pos, minlength=n_tboxes).astype(np.int64)
    csr_starts_i64 = np.empty(n_tboxes + 1, dtype=np.int64)
    csr_starts_i64[0] = 0
    np.cumsum(counts_per_t_i64, out=csr_starts_i64[1:])
    csr_starts = (
        csr_starts_i64
        if int(csr_starts_i64[-1]) >= 2**31
        else csr_starts_i64.astype(np.int32)
    )
    counts_per_t = counts_per_t_i64.astype(np.int32)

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
        box_gather_idx_dev=box_gather_idx_dev,
        target_gather_idx_dev=target_gather_idx_dev,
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
        csr_counts_i32_dev=cla.to_device(
            queue, np.ascontiguousarray(counts_per_t, dtype=np.int32)
        ),
        max_pairs=(int(counts_per_t.max()) + 1 if n_tboxes > 0 else 1),
        pair_sbox_rows_dev=pair_sbox_dev,
        pair_mat_id_rows_dev=pair_mat_id_dev,
        pair_case_rows_dev=pair_case_dev,
        pair_scale_rows_dev=pair_scale_dev,
    )


@dataclass(frozen=True)
class List1CanonGPUBucket:
    """One dense degree bucket for cooperative ``__local`` standard List 1 on GPU."""

    target_gather_idx_dev: pyopencl.array.Array  # (n_b, n_q) int32/int64
    pair_sbox_dev: pyopencl.array.Array  # (n_b, max_pairs) int32
    pair_mat_id_dev: pyopencl.array.Array  # (n_b, max_pairs) int32
    pair_case_dev: pyopencl.array.Array  # (n_b, max_pairs) int32
    pair_scale_dev: pyopencl.array.Array  # (n_b, max_pairs) float64


@dataclass(frozen=True)
class List1CanonGPUPlan:
    """Cached degree-bucketed GPU plan for ``list1_canon_local_gpu``."""

    buckets: tuple[List1CanonGPUBucket, ...]
    empty_target_gather_idx_dev: pyopencl.array.Array | None


def _choose_list1_local_params(
    queue: cl.CommandQueue,
    n_q_val: int,
    itemsize: int,
) -> tuple[int, int] | None:
    """Choose portable ``(n_q_cap, wg_size)`` respecting device limits."""
    dev = queue.device
    max_wg = int(dev.max_work_group_size)
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    local_mem = int(dev.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None
    nq_cap = next_pow2_at_least(n_q_val, 32)
    if (2 * nq_cap) * int(itemsize) > local_mem // 2:
        return None
    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    if n_q_val <= 32:
        target_wg = 32
    elif n_q_val <= 192:
        target_wg = 64
    else:
        target_wg = 128
    return nq_cap, max(min(target_wg, max_wg_pow2), 1)


def build_list1_canon_gpu_plan(
    queue: cl.CommandQueue,
    plan: List1CanonicalCSRPlan,
    target_gather_dev: pyopencl.array.Array,
    pair_sbox_rows: pyopencl.array.Array,
    pair_mat_id_rows: pyopencl.array.Array,
    pair_case_rows: pyopencl.array.Array,
    pair_scale_rows: pyopencl.array.Array,
) -> List1CanonGPUPlan:
    """Pack a :class:`List1CanonicalCSRPlan` into degree-bucketed dense GPU arrays."""
    _, cla = _require_pyopencl()
    starts = np.asarray(plan.csr_starts_dev.get(queue=queue), dtype=np.int64)
    counts = np.diff(starts)
    tgt_gidx_h = np.asarray(target_gather_dev.get(queue=queue))
    empty_rows = np.flatnonzero(counts == 0)
    empty_tgt_dev = (
        cla.to_device(queue, np.ascontiguousarray(tgt_gidx_h[empty_rows]))
        if empty_rows.size > 0
        else None
    )
    if plan.n_pairs == 0 or not np.any(counts > 0):
        return List1CanonGPUPlan(
            buckets=(), empty_target_gather_idx_dev=empty_tgt_dev
        )

    sbox_h = np.asarray(pair_sbox_rows.get(queue=queue), dtype=np.int32)
    mat_h = np.asarray(pair_mat_id_rows.get(queue=queue), dtype=np.int32)
    case_h = np.asarray(pair_case_rows.get(queue=queue), dtype=np.int32)
    scale_h = np.asarray(pair_scale_rows.get(queue=queue), dtype=np.float64)
    buckets = [
        List1CanonGPUBucket(
            target_gather_idx_dev=cla.to_device(
                queue, np.ascontiguousarray(tgt_gidx_h[rows])
            ),
            pair_sbox_dev=cla.to_device(queue, sbox_2d),
            pair_mat_id_dev=cla.to_device(queue, mat_2d),
            pair_case_dev=cla.to_device(queue, case_2d),
            pair_scale_dev=cla.to_device(queue, scale_2d),
        )
        for rows, (sbox_2d, mat_2d, case_2d, scale_2d) in iter_csr_degree_buckets(
            starts,
            (sbox_h, mat_h, case_h, scale_h),
            max_pad_fraction=0.125,
            min_bucket_boxes=64,
        )
    ]
    return List1CanonGPUPlan(
        buckets=tuple(buckets), empty_target_gather_idx_dev=empty_tgt_dev
    )


def _get_or_build_list1_gpu_plan(
    queue: cl.CommandQueue,
    plan: List1CanonicalCSRPlan,
    target_gather_dev: pyopencl.array.Array,
    pair_sbox_rows: pyopencl.array.Array,
    pair_mat_id_rows: pyopencl.array.Array,
    pair_case_rows: pyopencl.array.Array,
    pair_scale_rows: pyopencl.array.Array,
) -> List1CanonGPUPlan:
    """Return a plan-owned :class:`List1CanonGPUPlan`, built lazily per context."""
    ctx = queue.context
    cached = plan._gpu_plan_cache.get(ctx)
    if cached is not None:
        return cached
    gpu_plan = build_list1_canon_gpu_plan(
        queue,
        plan,
        target_gather_dev,
        pair_sbox_rows,
        pair_mat_id_rows,
        pair_case_rows,
        pair_scale_rows,
    )
    plan._gpu_plan_cache[ctx] = gpu_plan
    return gpu_plan


def _record_wrangler_executor(
    wrangler: Any,
    ctx: cl.Context,
    key: tuple[Any, ...],
    sched: Schedule,
) -> None:
    """Record a launched schedule's compiled handle on *wrangler* for inspection."""
    if wrangler is None:
        return
    local_cache = getattr(wrangler, "_list1_canon_executors", None)
    if local_cache is None:
        local_cache = {}
        wrangler._list1_canon_executors = local_cache
    cached = local_cache.get(key)
    if cached is None or cached.context != ctx:
        local_cache[key] = sched.compiled(ctx)


_CSR_PAIR_CHECK_ONCE = (
    "case_inv_perm",
    "case_fwd_perm",
    "box_gather_idx",
    "target_gather_idx",
    "pair_sbox",
    "pair_mat_id",
    "pair_case",
    "pair_scale",
)
_LOCAL_PAIR_CHECK_ONCE = _CSR_PAIR_CHECK_ONCE[:-1]


def _launch_checked(
    sched: Schedule,
    queue: cl.CommandQueue,
    wait_evt: cl.Event | None,
    checking_once: tuple[str, ...],
    **kwargs: Any,
) -> cl.Event:
    """Launch *sched* on *queue* with optional single predecessor event."""
    return sched.launch(
        queue,
        wait_for=[wait_evt] if wait_evt is not None else None,
        checking_once=checking_once,
        auto_events=True,
        **kwargs,
    )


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
    """Execute List 1 near-field evaluation on device via ``loopty 0.9/0.10`` kernels."""
    cl, cla = _require_pyopencl()
    if plan.n_tboxes == 0:
        marker_wait = collect_events(
            None,
            out_pot if isinstance(out_pot, cla.Array) else None,
            mode_coefs if isinstance(mode_coefs, cla.Array) else None,
        )
        evt = cl.enqueue_marker(queue, wait_for=marker_wait or None)
        if isinstance(out_pot, cla.Array):
            out_pot.add_event(evt)
        return out_pot, evt

    mode_coefs_dev = (
        mode_coefs
        if isinstance(mode_coefs, cla.Array)
        else cla.to_device(queue, np.ascontiguousarray(mode_coefs))
    )
    out_is_dev = isinstance(out_pot, cla.Array)
    out_pot_dev = out_pot if out_is_dev else cla.to_device(queue, np.ascontiguousarray(out_pot))

    n_q_val = orbit_data.n_q_points
    coef_dtype = np.dtype(mode_coefs_dev.dtype)
    primary_mats = (
        orbit_dev.canon_mats_dev if orbit_dev.canon_mats_dev is not None else orbit_dev.canon_mats_T_dev
    )
    mat_dtype = (
        np.dtype(primary_mats.dtype)
        if primary_mats is not None
        else np.dtype(orbit_data.canonical_matrices.dtype)
    )
    work_dtype = np.result_type(
        np.float64 if not np.issubdtype(coef_dtype, np.inexact) else coef_dtype,
        mat_dtype,
    )
    transform_kind, gpu_wg_cap = resolve_transform_kind(queue, transform)
    gpu_in_wg, gpu_out_wg = (
        choose_gpu_2d_wg(queue, gpu_wg_cap, n_q_val, plan.n_tboxes)
        if transform_kind == "gpu"
        else (0, 1)
    )
    ctx = queue.context

    box_gather_idx = (
        plan.box_gather_idx_i32_dev
        if plan.box_gather_idx_i32_dev is not None
        else plan.box_gather_idx_dev
    )
    target_gather_idx = (
        plan.target_gather_idx_i32_dev
        if plan.target_gather_idx_i32_dev is not None
        else plan.target_gather_idx_dev
    )
    pair_sbox_rows = plan.pair_sbox_rows_dev if plan.pair_sbox_rows_dev is not None else plan.pair_sbox_dev[: plan.n_pairs]
    pair_mat_id_rows = plan.pair_mat_id_rows_dev if plan.pair_mat_id_rows_dev is not None else plan.pair_mat_id_dev[: plan.n_pairs]
    pair_case_rows = plan.pair_case_rows_dev if plan.pair_case_rows_dev is not None else plan.pair_case_dev[: plan.n_pairs]
    pair_scale_rows = plan.pair_scale_rows_dev if plan.pair_scale_rows_dev is not None else plan.pair_scale_dev[: plan.n_pairs]
    csr_pair_kwargs = {
        "pair_sbox": Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
        "pair_mat_id": Rows(pair_mat_id_rows, offsets=plan.csr_starts_dev),
        "pair_case": Rows(pair_case_rows, offsets=plan.csr_starts_dev),
        "pair_scale": Rows(pair_scale_rows, offsets=plan.csr_starts_dev),
    }
    common_main_kwargs = {
        "n_q": n_q_val,
        "mode_coefs": mode_coefs_dev,
        "result": out_pot_dev,
        "case_inv_perm": orbit_dev.case_inv_perm_dev,
        "case_fwd_perm": orbit_dev.case_fwd_perm_dev,
        "box_gather_idx": box_gather_idx,
    }

    last_evt: cl.Event | None = None
    if not np.issubdtype(coef_dtype, np.inexact):
        mode_coefs_dev = pack_int_to_inexact(
            queue, mode_coefs_dev, work_dtype,
            wait_for=list(getattr(mode_coefs_dev, "events", ())) or None,
        )
        common_main_kwargs["mode_coefs"] = mode_coefs_dev
        coef_dtype = work_dtype

    res_dtype = np.dtype(out_pot_dev.dtype)
    acc_flag = bool(accumulate)

    def _run_cpu_main() -> None:
        nonlocal last_evt
        if plan.n_pairs == 0:
            if not acc_flag:
                sched = list1_zero_targets_schedule("cpu")
                _record_wrangler_executor(wrangler, ctx, ("list1_zero_targets", "cpu"), sched)
                last_evt = _launch_checked(
                    sched, queue, last_evt, ("target_gather_idx",),
                    n_q=n_q_val, result=out_pot_dev, target_gather_idx=target_gather_idx,
                )
            return

        csr_counts_i32 = (
            plan.csr_counts_i32_dev
            if plan.csr_counts_i32_dev is not None
            else (
                plan.csr_starts_dev.with_queue(queue)[1:]
                - plan.csr_starts_dev.with_queue(queue)[:-1]
            ).astype(np.int32, queue=queue)
        )
        max_pairs_val = (
            plan.max_pairs if plan.max_pairs > 0 else int(csr_counts_i32.get(queue=queue).max()) + 1
        )
        sched = list1_canon_csr_cpu_staged_schedule(
            n_q_val, coef_dtype, mat_dtype, res_dtype, work_dtype, accumulate=acc_flag
        )
        _record_wrangler_executor(
            wrangler, ctx,
            ("list1_canon_csr", n_q_val, coef_dtype.str, mat_dtype.str, res_dtype.str, work_dtype.str, acc_flag, "cpu"),
            sched,
        )
        last_evt = _launch_checked(
            sched, queue, last_evt, (*_CSR_PAIR_CHECK_ONCE, "pairs"),
            max_pairs=max_pairs_val,
            canon_mats_T=_resolve_orbit_mats_dev(queue, orbit_data, orbit_dev, transposed=True),
            target_gather_idx=target_gather_idx,
            pairs=csr_counts_i32,
            y_t=cla.empty(queue, (plan.n_tboxes, n_q_val), dtype=work_dtype),
            **common_main_kwargs,
            **csr_pair_kwargs,
        )

    # 1. Main canonical-orbit pass (CPU private-staged or GPU cooperative __local)
    if transform_kind == "cpu":
        _run_cpu_main()
    else:
        canon_mats_dev = _resolve_orbit_mats_dev(queue, orbit_data, orbit_dev, transposed=False)
        local_params = (
            _choose_list1_local_params(queue, n_q_val, int(work_dtype.itemsize))
            if (mode_coefs_dev.flags.c_contiguous and out_pot_dev.flags.c_contiguous)
            else None
        )
        used_local = False
        if local_params is not None:
            nq_cap, local_wg = local_params
            gpu_plan = _get_or_build_list1_gpu_plan(
                queue, plan, target_gather_idx, pair_sbox_rows, pair_mat_id_rows,
                pair_case_rows, pair_scale_rows,
            )
            sched = list1_canon_local_gpu_schedule(nq_cap, local_wg, work_dtype, accumulate=acc_flag)
            sched_spec = specialize_schedule(
                sched, ("T_coef", coef_dtype), ("T_mat", mat_dtype), ("T_res", res_dtype)
            )
            try:
                if not acc_flag and gpu_plan.empty_target_gather_idx_dev is not None:
                    z_sched = specialize_schedule(
                        list1_zero_targets_schedule("gpu", gpu_in_wg, gpu_out_wg), ("T_res", res_dtype)
                    )
                    last_evt = _launch_checked(
                        z_sched, queue, last_evt, ("target_gather_idx",),
                        n_q=n_q_val,
                        result=out_pot_dev, target_gather_idx=gpu_plan.empty_target_gather_idx_dev,
                    )
                for bucket in gpu_plan.buckets:
                    last_evt = _launch_checked(
                        sched_spec, queue, last_evt, _LOCAL_PAIR_CHECK_ONCE,
                        canon_mats=canon_mats_dev,
                        target_gather_idx=bucket.target_gather_idx_dev,
                        pair_sbox=bucket.pair_sbox_dev,
                        pair_mat_id=bucket.pair_mat_id_dev,
                        pair_case=bucket.pair_case_dev,
                        pair_scale=bucket.pair_scale_dev,
                        **common_main_kwargs,
                    )
                _record_wrangler_executor(
                    wrangler, ctx,
                    ("list1_canon_csr", "local", nq_cap, local_wg, work_dtype.str, acc_flag, "gpu"),
                    sched,
                )
                used_local = True
            except cl.LogicError as exc:
                if exc.code not in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    raise
            except FaultyCompilerError:
                pass

        if not used_local:
            gpu_sched = list1_canon_csr_gpu_schedule("gpu", gpu_in_wg, gpu_out_wg)
            try:
                last_evt = _launch_checked(
                    gpu_sched, queue, last_evt, _CSR_PAIR_CHECK_ONCE,
                    canon_mats=canon_mats_dev, target_gather_idx=target_gather_idx,
                    accumulate=acc_flag, **common_main_kwargs, **csr_pair_kwargs,
                )
                _record_wrangler_executor(
                    wrangler, ctx, ("list1_canon_csr", (gpu_in_wg, gpu_out_wg), "gpu"), gpu_sched
                )
            except cl.LogicError as exc:
                if exc.code != cl.status_code.INVALID_WORK_GROUP_SIZE:
                    raise
                transform_kind = "cpu"
                gpu_in_wg, gpu_out_wg = 0, 1
                _run_cpu_main()

    # 2. Optional 2D Laplace rank-1 logarithmic displacement term
    if plan.disp_source_factor_dev is not None:
        disp_sched = list1_box_disp_mass_schedule()
        _record_wrangler_executor(wrangler, ctx, ("box_disp_mass",), disp_sched)
        box_disp_mass_dev = cla.empty(queue, (plan.n_active_boxes,), dtype=work_dtype)
        last_evt = _launch_checked(
            specialize_schedule(
                disp_sched, ("T_coef", coef_dtype), ("T_mat", mat_dtype), ("T_work", work_dtype)
            ),
            queue, last_evt, ("box_gather_idx",),
            n_q=n_q_val,
            mode_coefs=mode_coefs_dev, box_gather_idx=box_gather_idx,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev, disp_source_factor=plan.disp_source_factor_dev,
            box_disp_mass=box_disp_mass_dev,
        )
        add_disp_sched = list1_add_disp_schedule(transform_kind, gpu_in_wg, gpu_out_wg)
        _record_wrangler_executor(
            wrangler, ctx, ("list1_add_disp", (gpu_in_wg, gpu_out_wg), transform_kind), add_disp_sched
        )
        last_evt = _launch_checked(
            specialize_schedule(
                add_disp_sched, ("T_res", res_dtype), ("T_work", work_dtype), ("accumulate", True)
            ),
            queue, last_evt, ("target_gather_idx", "pair_sbox"),
            n_q=n_q_val,
            result=out_pot_dev, target_gather_idx=target_gather_idx,
            pair_sbox=csr_pair_kwargs["pair_sbox"], box_disp_mass=box_disp_mass_dev,
        )

    # 3. Optional exterior normalizer contribution (potential_kind == 2)
    if plan.target_ext_table_lev_dev is not None and plan.target_ext_scale_dev is not None:
        add_ext_sched = list1_add_ext_schedule(transform_kind, gpu_in_wg, gpu_out_wg)
        _record_wrangler_executor(
            wrangler, ctx, ("list1_add_ext", (gpu_in_wg, gpu_out_wg), transform_kind), add_ext_sched
        )
        last_evt = _launch_checked(
            add_ext_sched, queue, last_evt, ("target_gather_idx", "target_ext_table_lev"),
            n_q=n_q_val,
            mode_coefs=mode_coefs_dev, result=out_pot_dev, target_gather_idx=target_gather_idx,
            ext_nmlz=orbit_dev.exterior_mode_nmlz_dev,
            target_ext_table_lev=plan.target_ext_table_lev_dev,
            target_ext_scale=plan.target_ext_scale_dev, accumulate=True,
        )

    evt = (
        last_evt
        if last_evt is not None
        else cl.enqueue_marker(queue, wait_for=collect_events(None, out_pot_dev, mode_coefs_dev) or None)
    )
    if out_is_dev:
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return out_pot_dev, evt
    evt.wait()
    out_pot[...] = out_pot_dev.get(queue=queue)
    return out_pot, evt


# }}}


# {{{ Shared table-driven List 1 dispatch


def _is_real_3d_yukawa(
    out_kernel: Any,
    kernel_extra_kwargs: dict[str, Any] | None = None,
    near_field_tables: Any = None,
) -> bool:
    """Return True for sumpy's 3D YukawaKernel with real parameters and tables.

    In sumpy, ``YukawaKernel`` inherits ``is_complex_valued = True`` from
    ``HelmholtzKernel`` (needed in 2D), even though the 3D kernel
    :math:`\\exp(-\\lambda r) / (4\\pi r)` is purely real for real
    :math:`\\lambda`.
    """
    base_knl = (
        out_kernel.get_base_kernel()
        if hasattr(out_kernel, "get_base_kernel")
        else out_kernel
    )
    if (
        type(base_knl).__name__ != "YukawaKernel"
        or int(getattr(base_knl, "dim", 0)) != 3
    ):
        return False
    kkw = kernel_extra_kwargs or {}
    if any(isinstance(v, complex) and v.imag != 0.0 for v in kkw.values()):
        return False
    return not (
        near_field_tables is not None
        and any(np.iscomplexobj(t.data) for t in near_field_tables)
    )


def _list1_eval_dtype(
    configured_dtype,
    out_kernel,
    *,
    kernel_extra_kwargs=None,
    near_field_tables=None,
):
    """The dtype List 1 evaluates *out_kernel* in, given the wrangler's dtype."""
    configured_dtype = np.dtype(configured_dtype)
    is_complex_knl = bool(getattr(out_kernel, "is_complex_valued", False))
    if (
        is_complex_knl
        and configured_dtype.kind != "c"
        and _is_real_3d_yukawa(
            out_kernel,
            kernel_extra_kwargs=kernel_extra_kwargs,
            near_field_tables=near_field_tables,
        )
    ):
        is_complex_knl = False
    if is_complex_knl:
        if configured_dtype.kind == "c":
            return configured_dtype
        return np.complex64 if configured_dtype == np.float32 else np.complex128
    if configured_dtype.kind == "f":
        return configured_dtype
    return np.float32 if configured_dtype == np.complex64 else np.float64


def apply_list1_tables(
    wrangler,
    *,
    queue,
    tree,
    out_pot,
    out_kernel,
    near_field_tables,
    list1_extra_kwargs,
    table_root_extent,
    table_starting_level,
    target_boxes,
    neighbor_source_boxes_starts,
    neighbor_source_boxes_lists,
    mode_coefs,
):
    """Evaluate the List 1 contribution of *near_field_tables* into *out_pot*.

    :arg wrangler: the calling wrangler; read for ``dtype``,
        ``source_extra_kwargs``, ``potential_kind``, the layout validation
        cache, and the near-field payload cache.
    :arg tree: the device tree the boxes and particles refer to.
    :arg near_field_tables: the tables of *out_kernel*, coarsest level first.
    :arg table_root_extent: source box extent of the first table, as the
        caller defines it.
    :arg table_starting_level: tree level the first table is built for.
    :returns: ``(result, event)`` from the evaluator.  All inputs must already
        be on the device; *result* is *out_pot* updated in place.
    """
    _, cla = _require_pyopencl()
    from volumential.kernels.symmetry import (
        CASE_ENCODING_BIAS_DEFAULT,
        _extract_symmetry_source_direction,
        check_single_table_source_levels,
        get_kernel_scaling_policy,
        scaling_power_and_log_flag,
        warn_case_encoding_drift,
    )
    from volumential.mesh.meshgen import (
        _compute_box_local_ids,
        _validate_table_box_particle_layout_cached,
    )

    extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
    list1_backend = extra_kwargs.get("list1_backend", "auto")
    if list1_backend not in ("auto", "loopy"):
        raise ValueError(
            f"unknown list1_backend={list1_backend!r}; expected 'auto' or 'loopy'"
        )
    list1_transform = extra_kwargs.get("list1_transform", "auto")
    if list1_transform not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown list1_transform={list1_transform!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )

    table0 = near_field_tables[0]
    n_tables = len(near_field_tables)

    if n_tables > 1:
        val_cache = wrangler._table_layout_validation_cache
        min_lev_key = (
            "min_lev",
            _array_layout_cache_token(target_boxes, queue),
            float(table0.source_box_extent),
        )
        if val_cache is None or min_lev_key not in val_cache:
            min_lev = np.min(tree.box_levels.get(queue)[target_boxes.get(queue)])
            largest_cell_extent = tree.root_extent * 0.5**min_lev
            if not table0.source_box_extent >= (largest_cell_extent - 1e-15):
                raise RuntimeError(
                    "Insufficient list of tables: the "
                    "coarsest level mesh cells at level "
                    + str(min_lev)
                    + " are not covered."
                )
            if val_cache is not None:
                _weak_set_add(val_cache, min_lev_key, (target_boxes,))

    symmetry_source_direction = _extract_symmetry_source_direction(
        out_kernel,
        wrangler.source_extra_kwargs,
        queue,
    )
    for table in near_field_tables:
        table.symmetry_source_direction = symmetry_source_direction

    eval_dtype = _list1_eval_dtype(
        wrangler.dtype,
        out_kernel,
        kernel_extra_kwargs=getattr(wrangler, "kernel_extra_kwargs", None),
        near_field_tables=near_field_tables,
    )
    repr_cache = getattr(wrangler, "_kernel_repr_cache", None)
    if repr_cache is not None:
        out_knl_repr = repr_cache.get(out_kernel)
        if out_knl_repr is None:
            out_knl_repr = repr(out_kernel)
            repr_cache[out_kernel] = out_knl_repr
    else:
        out_knl_repr = repr(out_kernel)
    cache_key = (
        out_knl_repr,
        tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in near_field_tables),
        tuple(int(np.asarray(tbl.data).size) for tbl in near_field_tables),
        tuple(_table_data_fingerprint(tbl.data) for tbl in near_field_tables),
        np.dtype(eval_dtype).str,
        None
        if symmetry_source_direction is None
        else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(
        cache_key,
        queue,
        table0,
        near_field_tables,
        eval_dtype,
    )

    table_data_shapes = payload["table_data_shapes"]
    assert table_data_shapes["n_q_points"] == len(table0.mode_normalizers)

    policy = get_kernel_scaling_policy(
        out_kernel, n_tables, extra_kwargs, box_name="sbox"
    )
    scaling_info = scaling_power_and_log_flag(out_kernel, n_tables, extra_kwargs)
    if scaling_info is None:
        raise ValueError(
            f"unsupported custom List 1 scaling policy for {out_kernel!r}: "
            f"scaling_code={policy.scaling_code!r}, "
            f"displacement_code={policy.displacement_code!r}"
        )
    scaling_power, has_log_disp = scaling_info
    case_encoding_bias = float(
        extra_kwargs.get("case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT)
    )

    check_single_table_source_levels(
        queue,
        policy,
        neighbor_source_boxes_lists,
        tree.box_levels,
        table_starting_level,
        validation_cache=wrangler._table_layout_validation_cache,
    )
    warn_case_encoding_drift(
        queue=queue,
        dim=int(out_kernel.dim),
        box_centers=tree.box_centers,
        box_levels=tree.box_levels,
        root_extent=float(tree.root_extent),
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        encoding_shift=int(payload["shift"]),
        warn_tol=extra_kwargs.get("case_encoding_warn_tol"),
    )

    list1_buf_cache = getattr(wrangler, "_list1_tree_buf_cache", None)
    if list1_buf_cache is None:
        list1_buf_cache = _WeakCacheDict()
        wrangler._list1_tree_buf_cache = list1_buf_cache

    local_ids_key = (
        "local_ids",
        _array_layout_cache_token(tree.sorted_target_ids, queue),
        int(table0.n_q_points),
    )
    hit_lids, particle_local_ids = _weak_cache_get(list1_buf_cache, local_ids_key)
    if not hit_lids:
        particle_local_ids = _compute_box_local_ids(queue, tree, table0.n_q_points)
        _weak_cache_put(
            list1_buf_cache,
            local_ids_key,
            particle_local_ids,
            (tree.sorted_target_ids,),
        )

    _validate_table_box_particle_layout_cached(
        queue,
        tree,
        target_boxes,
        neighbor_source_boxes_lists,
        table0.n_q_points,
        wrangler._table_layout_validation_cache,
    )

    aligned_nboxes = tree.box_centers.shape[1]
    counts_key = (
        "counts_nonchild",
        _array_layout_cache_token(tree.box_target_counts_nonchild, queue),
        int(aligned_nboxes),
    )
    hit_cnt, counts_nonchild_dev = _weak_cache_get(list1_buf_cache, counts_key)
    if not hit_cnt:
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(tree.box_target_counts_nonchild)] = (
            tree.box_target_counts_nonchild.get(queue)
        )
        counts_nonchild_dev = cla.to_device(queue, counts_host)
        _weak_cache_put(
            list1_buf_cache,
            counts_key,
            counts_nonchild_dev,
            (tree.box_target_counts_nonchild,),
        )

    orbit_data = payload["get_grouped_orbit_matrices"]()

    use_host_blas = (
        list1_backend == "auto"
        and list1_transform == "auto"
        and (
            queue is None
            or isinstance(out_pot, np.ndarray)
            or resolve_transform_kind(queue, list1_transform)[0] == "cpu"
        )
    )
    if use_host_blas:
        req_fold = extra_kwargs.get("list1_fold", False)
        fold_builder = (
            getattr(wrangler, "_build_graded_dense_fold", None)
            if req_fold is True
            else None
        )
        if (
            fold_builder is not None
            and not has_log_disp
            and int(wrangler.potential_kind) == 1
            and int(orbit_data.dim) == 3
            and native_c_available()
        ):
            fold_cache = payload.setdefault(
                "list1_graded_folds", _WeakCacheDict()
            )
            fold_key = (
                _array_layout_cache_token(target_boxes, queue),
                _array_layout_cache_token(neighbor_source_boxes_starts, queue),
                _array_layout_cache_token(neighbor_source_boxes_lists, queue),
                _array_layout_cache_token(tree.box_target_starts, queue),
                float(table_root_extent),
                int(table_starting_level),
                case_encoding_bias,
                scaling_power,
                policy.mode == "per_level_tables",
            )
            hit_gf, graded_fold = _weak_cache_get(fold_cache, fold_key)
            if not hit_gf:
                graded_fold = fold_builder(
                    table0=table0,
                    orbit_data=orbit_data,
                    box_centers=np.asarray(to_host(queue, tree.box_centers)),
                    box_levels=np.asarray(to_host(queue, tree.box_levels)),
                    box_target_starts=np.asarray(
                        to_host(queue, tree.box_target_starts)
                    ),
                    box_target_counts=np.asarray(
                        to_host(queue, counts_nonchild_dev)
                    ),
                    particle_local_ids=np.asarray(
                        to_host(queue, particle_local_ids)
                    ),
                    target_boxes=np.asarray(to_host(queue, target_boxes)),
                    neighbor_source_boxes_starts=np.asarray(
                        to_host(queue, neighbor_source_boxes_starts)
                    ),
                    neighbor_source_boxes_lists=np.asarray(
                        to_host(queue, neighbor_source_boxes_lists)
                    ),
                    root_extent=float(tree.root_extent),
                    table_root_extent=float(table_root_extent),
                    table_starting_level=int(table_starting_level),
                    case_encoding_bias=case_encoding_bias,
                    scaling_power=scaling_power,
                    per_level_tables=(policy.mode == "per_level_tables"),
                )
                if graded_fold is not None:
                    _weak_cache_put(
                        fold_cache,
                        fold_key,
                        graded_fold,
                        (
                            target_boxes,
                            neighbor_source_boxes_starts,
                            neighbor_source_boxes_lists,
                            tree.box_target_starts,
                        ),
                        maxsize=8,
                    )
            if graded_fold is not None:
                executors_gf = getattr(wrangler, "_list1_canon_executors", None)
                if executors_gf is None:
                    executors_gf = {}
                    wrangler._list1_canon_executors = executors_gf
                executors_gf[("list1_graded_fold", fold_key)] = graded_fold
                mode_coefs_h = np.asarray(to_host(queue, mode_coefs))
                out_is_host = isinstance(out_pot, np.ndarray)
                if out_is_host:
                    out_h = out_pot
                elif graded_fold.n_tbox * graded_fold.n_q == out_pot.size:
                    out_h = np.empty(out_pot.shape, dtype=out_pot.dtype)
                else:
                    out_h = np.asarray(out_pot.get(queue=queue))
                graded_fold.apply_particles(
                    mode_coefs_h, out_pot=out_h, accumulate=False
                )
                if out_is_host:
                    if queue is not None:
                        cl_mod, _ = _require_pyopencl()
                        return out_h, cl_mod.enqueue_marker(queue)
                    return out_h, None
                cl_mod, _ = _require_pyopencl()
                out_pot.set(out_h, queue=queue)
                evt = cl_mod.enqueue_marker(queue)
                out_pot.add_event(evt)
                return out_pot, evt

        from volumential.tables.list1._blas_host import (
            build_list1_host_blas_plan,
            execute_list1_host_blas,
        )

        blas_plan_cache = payload.setdefault(
            "list1_host_blas_plans", _WeakCacheDict()
        )
        blas_plan_key = (
            _array_layout_cache_token(target_boxes, queue),
            _array_layout_cache_token(neighbor_source_boxes_starts, queue),
            _array_layout_cache_token(neighbor_source_boxes_lists, queue),
            _array_layout_cache_token(tree.box_target_starts, queue),
            float(table_root_extent),
            int(table_starting_level),
            case_encoding_bias,
            scaling_power,
            has_log_disp,
            policy.mode == "per_level_tables",
            int(wrangler.potential_kind),
        )
        hit_bp, blas_plan = _weak_cache_get(blas_plan_cache, blas_plan_key)
        if not hit_bp:
            blas_plan = build_list1_host_blas_plan(
                orbit_data=orbit_data,
                box_centers=np.asarray(to_host(queue, tree.box_centers)),
                box_levels=np.asarray(to_host(queue, tree.box_levels)),
                box_target_starts=np.asarray(
                    to_host(queue, tree.box_target_starts)
                ),
                box_target_counts=np.asarray(
                    to_host(queue, counts_nonchild_dev)
                ),
                particle_local_ids=np.asarray(
                    to_host(queue, particle_local_ids)
                ),
                target_boxes=np.asarray(to_host(queue, target_boxes)),
                neighbor_source_boxes_starts=np.asarray(
                    to_host(queue, neighbor_source_boxes_starts)
                ),
                neighbor_source_boxes_lists=np.asarray(
                    to_host(queue, neighbor_source_boxes_lists)
                ),
                root_extent=float(tree.root_extent),
                table_root_extent=float(table_root_extent),
                table_starting_level=int(table_starting_level),
                case_encoding_bias=case_encoding_bias,
                scaling_power=scaling_power,
                has_log_disp=has_log_disp,
                per_level_tables=(policy.mode == "per_level_tables"),
                potential_kind=int(wrangler.potential_kind),
            )
            if blas_plan is not None:
                _weak_cache_put(
                    blas_plan_cache,
                    blas_plan_key,
                    blas_plan,
                    (
                        target_boxes,
                        neighbor_source_boxes_starts,
                        neighbor_source_boxes_lists,
                        tree.box_target_starts,
                    ),
                    maxsize=8,
                )
        if blas_plan is not None:
            executors_bp = getattr(wrangler, "_list1_canon_executors", None)
            if executors_bp is None:
                executors_bp = {}
                wrangler._list1_canon_executors = executors_bp
            executors_bp[("list1_host_blas", blas_plan_key)] = blas_plan
            mode_coefs_h = np.asarray(to_host(queue, mode_coefs))
            out_is_host = isinstance(out_pot, np.ndarray)
            if out_is_host:
                out_h = out_pot
            elif blas_plan.n_tboxes * blas_plan.n_q == out_pot.size:
                out_h = np.empty(out_pot.shape, dtype=out_pot.dtype)
            else:
                out_h = np.asarray(out_pot.get(queue=queue))
            execute_list1_host_blas(
                orbit_data=orbit_data,
                plan=blas_plan,
                mode_coefs=mode_coefs_h,
                out_pot=out_h,
                accumulate=False,
            )
            if out_is_host:
                if queue is not None:
                    cl_mod, _ = _require_pyopencl()
                    return out_h, cl_mod.enqueue_marker(queue)
                return out_h, None
            cl_mod, _ = _require_pyopencl()
            out_pot.set(out_h, queue=queue)
            evt = cl_mod.enqueue_marker(queue)
            out_pot.add_event(evt)
            return out_pot, evt

    orbit_dev = payload.get("canon_orbit_dev")
    if orbit_dev is None or payload.get("canon_orbit_owner") is not orbit_data:
        orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
        payload["canon_orbit_owner"] = orbit_data
        payload["canon_orbit_dev"] = orbit_dev
        payload["list1_loopy_plans"] = _WeakCacheDict()

    plan_cache = payload.setdefault("list1_loopy_plans", _WeakCacheDict())
    plan_key = (
        _array_layout_cache_token(target_boxes, queue),
        _array_layout_cache_token(neighbor_source_boxes_starts, queue),
        _array_layout_cache_token(neighbor_source_boxes_lists, queue),
        _array_layout_cache_token(tree.box_target_starts, queue),
        float(table_root_extent),
        int(table_starting_level),
        case_encoding_bias,
        scaling_power,
        has_log_disp,
        policy.mode == "per_level_tables",
        int(wrangler.potential_kind),
    )
    hit_plan, plan = _weak_cache_get(plan_cache, plan_key)
    if not hit_plan:
        plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=orbit_data,
            box_centers=tree.box_centers.get(queue),
            box_levels=tree.box_levels.get(queue),
            box_target_starts=tree.box_target_starts.get(queue),
            box_target_counts=counts_nonchild_dev.get(queue),
            particle_local_ids=particle_local_ids.get(queue),
            target_boxes=target_boxes.get(queue),
            neighbor_source_boxes_starts=neighbor_source_boxes_starts.get(queue),
            neighbor_source_boxes_lists=neighbor_source_boxes_lists.get(queue),
            root_extent=float(tree.root_extent),
            table_root_extent=float(table_root_extent),
            table_starting_level=int(table_starting_level),
            case_encoding_bias=case_encoding_bias,
            scaling_power=scaling_power,
            has_log_disp=has_log_disp,
            per_level_tables=(policy.mode == "per_level_tables"),
            potential_kind=int(wrangler.potential_kind),
        )
        if plan is None:
            raise RuntimeError(
                "List 1 canonical-orbit evaluation requires full quadrature "
                "boxes (0 or n_q particles per active box)."
            )
        _weak_cache_put(
            plan_cache,
            plan_key,
            plan,
            (
                target_boxes,
                neighbor_source_boxes_starts,
                neighbor_source_boxes_lists,
                tree.box_target_starts,
            ),
            maxsize=8,
        )

    return execute_list1_loopy(
        wrangler=wrangler,
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=mode_coefs,
        out_pot=out_pot,
        transform=list1_transform,
    )


# }}}
