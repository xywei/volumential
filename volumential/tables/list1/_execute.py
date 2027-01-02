# SPDX-License-Identifier: MIT
"""Unified single-RHS, implicit-:math:`B_d`, and batched List 1 CSR plans and executors."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime import device as _dev, schedule as _sched
from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.tensor_ops import pack_int_to_inexact
from volumential.tables.list1 import _kernels as _k, _orbits as _o
from volumential.tables.list1._orbits import (
    CovariantOrbitDeviceBundle,
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    GroupedOrbitMetadata,
    ImplicitBdOrbitDeviceData,
    List1CanonicalCSRPlan,
    List1ImplicitBdCSRPlan,
)
from volumential.tables.orbits import box_pairs_to_canonical_orbits_batch
from volumential.tables.table import _table_data_fingerprint


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

_CASE_ENCODING_BIAS_DEFAULT = 1.0e-10
_FOLD_ERROR_HOLDER: list[type[RuntimeError]] = [RuntimeError]
_CSR_PAIR_CHECK_ONCE = (
    "case_inv_perm", "case_fwd_perm", "box_gather_idx", "target_gather_idx",
    "pair_sbox", "pair_mat_id", "pair_case", "pair_scale",
)
_LOCAL_PAIR_CHECK_ONCE = _CSR_PAIR_CHECK_ONCE[:-1]


def _upload_geom_common(queue: cl.CommandQueue, geom: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
    """Upload active box/target gather indices and optional exterior arrays from *geom*."""
    _, cla = _o._require_pyopencl()
    return (
        cla.to_device(queue, geom["box_gather_idx"]), cla.to_device(queue, geom["target_gather_idx"]),
        cla.to_device(queue, geom["target_ext_table_lev"]) if geom["target_ext_table_lev"] is not None else None,
        cla.to_device(queue, geom["target_ext_scale"]) if geom["target_ext_scale"] is not None else None,
    )


def _upload_sorted_csr_pairs(
    queue: cl.CommandQueue, geom: dict[str, Any], box_levels: np.ndarray,
    pair_tgt_pos: np.ndarray, pair_s_act: np.ndarray, pair_mat_id: np.ndarray,
    pair_sec: np.ndarray, sec_dtype: Any, pair_scales: np.ndarray,
    root_extent: float, table_root_extent: float, has_log_disp: bool,
) -> tuple[Any, Any, Any, Any, Any, Any, np.ndarray]:
    """Sort pair arrays by ``(tgt_pos, mat_id, pair_sec)`` and upload CSR buffers."""
    _, cla = _o._require_pyopencl()
    order = np.lexsort((pair_sec, pair_mat_id, pair_tgt_pos))
    csr_starts, counts_per_t = _o._csr_starts_from_targets(pair_tgt_pos[order], geom["n_tboxes"])
    disp = _o._compute_log_disp_factor(box_levels, geom["active_boxes"], root_extent, table_root_extent) if has_log_disp else None
    return (
        cla.to_device(queue, csr_starts),
        cla.to_device(queue, np.ascontiguousarray(pair_s_act[order], dtype=np.int32)),
        cla.to_device(queue, np.ascontiguousarray(pair_mat_id[order], dtype=np.int32)),
        cla.to_device(queue, np.ascontiguousarray(pair_sec[order], dtype=sec_dtype)),
        cla.to_device(queue, np.ascontiguousarray(pair_scales[order], dtype=np.float64)),
        cla.to_device(queue, disp) if disp is not None else None,
        counts_per_t,
    )


def _zero_pair_plan(
    queue: cl.CommandQueue, n_q: int, *, n_active: int = 0, n_tboxes: int = 0,
    box_gather_idx_dev: Any = None, target_gather_idx_dev: Any = None,
    box_gather_idx_i32_dev: Any = None, target_gather_idx_i32_dev: Any = None,
    target_ext_table_lev_dev: Any = None, target_ext_scale_dev: Any = None,
) -> List1CanonicalCSRPlan:
    """Build a :class:`List1CanonicalCSRPlan` with zero neighbor pairs."""
    _, cla = _o._require_pyopencl()
    box_g = box_gather_idx_dev if box_gather_idx_dev is not None else (box_gather_idx_i32_dev if box_gather_idx_i32_dev is not None else cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64)))
    tgt_g = target_gather_idx_dev if target_gather_idx_dev is not None else (target_gather_idx_i32_dev if target_gather_idx_i32_dev is not None else cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64)))
    hb = n_tboxes > 0
    return List1CanonicalCSRPlan(
        n_active, n_tboxes, 0, box_g, tgt_g, cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32)),
        cla.to_device(queue, np.zeros(1, dtype=np.int32)), cla.to_device(queue, np.zeros(1, dtype=np.int32)),
        cla.to_device(queue, np.zeros(1, dtype=np.int32)), cla.to_device(queue, np.zeros(1, dtype=np.float64)),
        None, target_ext_table_lev_dev, target_ext_scale_dev, box_gather_idx_i32_dev, target_gather_idx_i32_dev,
        cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int32)) if hb else None, 1 if hb else 0,
        cla.empty(queue, (0,), dtype=np.int32) if hb else None, cla.empty(queue, (0,), dtype=np.int32) if hb else None,
        cla.empty(queue, (0,), dtype=np.int32) if hb else None, cla.empty(queue, (0,), dtype=np.float64) if hb else None,
    )


def build_list1_loopy_plan(
    *, queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices | GroupedOrbitMetadata,
    box_centers: np.ndarray, box_levels: np.ndarray, box_target_starts: np.ndarray,
    box_target_counts: np.ndarray, particle_local_ids: np.ndarray, target_boxes: np.ndarray,
    neighbor_source_boxes_starts: np.ndarray, neighbor_source_boxes_lists: np.ndarray,
    root_extent: float, table_root_extent: float, table_starting_level: int,
    case_encoding_bias: float, scaling_power: int, has_log_disp: bool, per_level_tables: bool, potential_kind: int,
) -> List1CanonicalCSRPlan | None:
    """Build a cached device-resident CSR plan for the Loopty canonical-orbit kernel."""
    _, cla = _o._require_pyopencl()
    n_q = orbit_data.n_q_points
    geom = _o._prepare_list1_host_geometry(
        n_q=n_q, box_levels=box_levels, box_target_starts=box_target_starts, box_target_counts=box_target_counts,
        particle_local_ids=particle_local_ids, target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts, neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        root_extent=root_extent, table_root_extent=table_root_extent, table_starting_level=table_starting_level,
        scaling_power=scaling_power, per_level_tables=per_level_tables, n_tables=orbit_data.n_tables, potential_kind=potential_kind,
    )
    if geom is None:
        return None
    if geom["empty"]:
        return _zero_pair_plan(queue, n_q)
    box_g_dev, tgt_g_dev, ext_tlev_dev, ext_scale_dev = _upload_geom_common(queue, geom)
    box_g_i32, tgt_g_i32 = (None, None) if geom["needs_i64_gidx"] else (box_g_dev, tgt_g_dev)
    n_pairs, n_active, n_tboxes = geom["n_pairs"], geom["n_active"], geom["n_tboxes"]
    if n_pairs == 0:
        return _zero_pair_plan(
            queue, n_q, n_active=n_active, n_tboxes=n_tboxes, box_gather_idx_dev=box_g_dev,
            target_gather_idx_dev=tgt_g_dev, box_gather_idx_i32_dev=box_g_i32, target_gather_idx_i32_dev=tgt_g_i32,
            target_ext_table_lev_dev=ext_tlev_dev, target_ext_scale_dev=ext_scale_dev,
        )
    p_tgt, p_sact, p_mid, p_case, p_sc = _o._build_canon_pair_arrays(
        geom, orbit_data, box_centers, box_levels, root_extent, table_root_extent,
        table_starting_level, case_encoding_bias, scaling_power, per_level_tables,
    )
    csr_dev, sbox_d, mat_d, case_d, scale_d, disp_d, cnts = _upload_sorted_csr_pairs(
        queue, geom, box_levels, p_tgt, p_sact, p_mid, p_case, np.int32, p_sc, root_extent, table_root_extent, has_log_disp
    )
    return List1CanonicalCSRPlan(
        n_active, n_tboxes, n_pairs, box_g_dev, tgt_g_dev, csr_dev, sbox_d, mat_d, case_d, scale_d,
        disp_d, ext_tlev_dev, ext_scale_dev, box_g_i32, tgt_g_i32,
        cla.to_device(queue, np.ascontiguousarray(cnts, dtype=np.int32)),
        int(cnts.max()) + 1 if n_tboxes > 0 else 1, sbox_d, mat_d, case_d, scale_d,
    )


def _empty_implicit_bd_plan(
    queue: cl.CommandQueue, d: int, q_val: int, n_q_val: int, *, n_active: int = 0, n_tboxes: int = 0,
    box_g: Any = None, tgt_g: Any = None, ext_tlev: Any = None, ext_scale: Any = None,
) -> List1ImplicitBdCSRPlan:
    """Build an empty or zero-pair :class:`List1ImplicitBdCSRPlan`."""
    _, cla = _o._require_pyopencl()
    return List1ImplicitBdCSRPlan(
        d, q_val, n_q_val, n_active, n_tboxes, 0,
        box_g if box_g is not None else cla.to_device(queue, np.zeros((1, n_q_val), dtype=np.int32)),
        tgt_g if tgt_g is not None else cla.to_device(queue, np.zeros((1, n_q_val), dtype=np.int32)),
        cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32)),
        cla.empty(queue, (0,), dtype=np.int32), cla.empty(queue, (0,), dtype=np.int32),
        cla.empty(queue, (0,), dtype=np.uint8), cla.empty(queue, (0,), dtype=np.float64),
        None, ext_tlev, ext_scale,
    )


def build_list1_implicit_bd_plan(
    *, queue: cl.CommandQueue, dim: int, quad_order: int, box_centers: np.ndarray, box_levels: np.ndarray,
    box_target_starts: np.ndarray, box_target_counts: np.ndarray, particle_local_ids: np.ndarray,
    target_boxes: np.ndarray, neighbor_source_boxes_starts: np.ndarray, neighbor_source_boxes_lists: np.ndarray,
    root_extent: float, table_root_extent: float, table_starting_level: int = 0, scaling_power: int = 0,
    has_log_disp: bool = False, per_level_tables: bool = False, n_tables: int = 1, potential_kind: int = 1,
    covariant_bundle: CovariantOrbitDeviceBundle | None = None, component: Sequence[int] | None = None,
    case_encoding_bias: float = _CASE_ENCODING_BIAS_DEFAULT,
) -> List1ImplicitBdCSRPlan | None:
    """Build a zero-``case_fwd_perm`` implicit-:math:`B_d` CSR plan."""
    d, q_val = int(dim), int(quad_order)
    n_q_val = q_val**d
    geom = _o._prepare_list1_host_geometry(
        n_q=n_q_val, box_levels=box_levels, box_target_starts=box_target_starts, box_target_counts=box_target_counts,
        particle_local_ids=particle_local_ids, target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts, neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        root_extent=root_extent, table_root_extent=table_root_extent, table_starting_level=table_starting_level,
        scaling_power=scaling_power, per_level_tables=per_level_tables, n_tables=n_tables, potential_kind=potential_kind,
    )
    if geom is None:
        return None
    if geom["empty"]:
        return _empty_implicit_bd_plan(queue, d, q_val, n_q_val)
    box_g_dev, tgt_g_dev, ext_tlev_dev, ext_scale_dev = _upload_geom_common(queue, geom)
    n_pairs, n_active, n_tboxes = geom["n_pairs"], geom["n_active"], geom["n_tboxes"]
    if n_pairs == 0:
        return _empty_implicit_bd_plan(queue, d, q_val, n_q_val, n_active=n_active, n_tboxes=n_tboxes, box_g=box_g_dev, tgt_g=tgt_g_dev, ext_tlev=ext_tlev_dev, ext_scale=ext_scale_dev)

    p_tgt, p_sbox = geom["pair_tgt_pos"], geom["pair_sbox"]
    p_tbox = geom["nonempty_tboxes"][p_tgt]
    s_levs = box_levels[p_sbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    if covariant_bundle is not None:
        if component is None:
            raise ValueError("component must be specified when covariant_bundle is provided")
        cc, ccids, cb_codes, c_signs = covariant_bundle.spec.case_map_for_component(
            tuple(int(a) for a in component), covariant_bundle.gallery_vecs, covariant_bundle.case_encode, covariant_bundle.case_indices
        )
        p_case = _o._encode_pair_cases(box_centers, p_tbox, p_sbox, s_ext, d, covariant_bundle.encoding_base, covariant_bundle.encoding_shift, case_encoding_bias, covariant_bundle.case_indices)
        p_orb = covariant_bundle.canonical_case_to_orbit[cc][ccids[p_case]].astype(np.int32)
        p_bc, p_csgn = cb_codes[p_case].astype(np.uint8), c_signs[p_case].astype(np.float64)
        mat_off, n_orb = int(covariant_bundle.canonical_mat_offsets[cc]), int(covariant_bundle.canonical_n_orbits[cc])
    else:
        t_ext = float(root_extent) * (0.5 ** box_levels[p_tbox].astype(np.float64))
        _, p_orb, p_bc = box_pairs_to_canonical_orbits_batch(
            np.ascontiguousarray(box_centers[:d, p_sbox].T, dtype=np.float64), 0.5 * s_ext,
            np.ascontiguousarray(box_centers[:d, p_tbox].T, dtype=np.float64), 0.5 * t_ext,
        )
        if np.any(p_orb < 0):
            return None
        p_csgn, mat_off, n_orb = np.ones(n_pairs, dtype=np.float64), 0, (7 if d == 2 else 10)

    p_tlev = np.clip(s_levs - table_starting_level, 0, n_tables - 1).astype(np.int32) if per_level_tables else np.zeros(n_pairs, dtype=np.int32)
    p_mid = (mat_off + p_tlev * n_orb + p_orb).astype(np.int32)
    p_sc = p_csgn if scaling_power == 0 else ((s_ext / float(table_root_extent)) ** scaling_power) * p_csgn
    csr_dev, sbox_d, mat_d, bc_d, scale_d, disp_d, _ = _upload_sorted_csr_pairs(
        queue, geom, box_levels, p_tgt, geom["box_to_active"][p_sbox].astype(np.int32),
        p_mid, p_bc, np.uint8, p_sc, root_extent, table_root_extent, has_log_disp,
    )
    return List1ImplicitBdCSRPlan(
        d, q_val, n_q_val, n_active, n_tboxes, n_pairs, box_g_dev, tgt_g_dev, csr_dev,
        sbox_d, mat_d, bc_d, scale_d, disp_d, ext_tlev_dev, ext_scale_dev,
    )


@dataclass(frozen=True)
class List1CanonGPUBucket:
    """One dense degree bucket for cooperative ``__local`` standard List 1 on GPU."""

    target_gather_idx_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_mat_id_dev: pyopencl.array.Array
    pair_case_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array


@dataclass(frozen=True)
class List1CanonGPUPlan:
    """Cached degree-bucketed GPU plan for ``list1_canon_local_gpu``."""

    buckets: tuple[List1CanonGPUBucket, ...]
    empty_target_gather_idx_dev: pyopencl.array.Array | None


def _choose_list1_local_params(queue: cl.CommandQueue, n_q_val: int, itemsize: int) -> tuple[int, int] | None:
    """Choose portable ``(n_q_cap, wg_size)`` respecting device limits."""
    dev = queue.device
    max_wg = int(dev.max_work_group_size)
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    local_mem = int(dev.local_mem_size)
    nq_cap = _sched.next_pow2_at_least(n_q_val, 32)
    if max_wg < 1 or local_mem < 1 or (2 * nq_cap) * int(itemsize) > local_mem // 2:
        return None
    return nq_cap, max(min(32 if n_q_val <= 32 else (64 if n_q_val <= 192 else 128), 1 << (max_wg.bit_length() - 1)), 1)


def build_list1_canon_gpu_plan(
    queue: cl.CommandQueue, plan: List1CanonicalCSRPlan, target_gather_dev: pyopencl.array.Array,
    pair_sbox_rows: pyopencl.array.Array, pair_mat_id_rows: pyopencl.array.Array,
    pair_case_rows: pyopencl.array.Array, pair_scale_rows: pyopencl.array.Array,
) -> List1CanonGPUPlan:
    """Pack a :class:`List1CanonicalCSRPlan` into degree-bucketed dense GPU arrays."""
    _, cla = _o._require_pyopencl()
    starts = np.asarray(plan.csr_starts_dev.get(queue=queue), dtype=np.int64)
    counts = np.diff(starts)
    tgt_h = np.asarray(target_gather_dev.get(queue=queue))
    empty_rows = np.flatnonzero(counts == 0)
    empty_tgt_dev = cla.to_device(queue, np.ascontiguousarray(tgt_h[empty_rows])) if empty_rows.size > 0 else None
    if plan.n_pairs == 0 or not np.any(counts > 0):
        return List1CanonGPUPlan(buckets=(), empty_target_gather_idx_dev=empty_tgt_dev)
    pair_h = (
        np.asarray(pair_sbox_rows.get(queue=queue), dtype=np.int32),
        np.asarray(pair_mat_id_rows.get(queue=queue), dtype=np.int32),
        np.asarray(pair_case_rows.get(queue=queue), dtype=np.int32),
        np.asarray(pair_scale_rows.get(queue=queue), dtype=np.float64),
    )
    return List1CanonGPUPlan(
        buckets=tuple(
            List1CanonGPUBucket(
                cla.to_device(queue, np.ascontiguousarray(tgt_h[rows])), cla.to_device(queue, s),
                cla.to_device(queue, m), cla.to_device(queue, c), cla.to_device(queue, sc),
            )
            for rows, (s, m, c, sc) in _sched.iter_csr_degree_buckets(starts, pair_h, max_pad_fraction=0.125, min_bucket_boxes=64)
        ),
        empty_target_gather_idx_dev=empty_tgt_dev,
    )


def _get_or_build_list1_gpu_plan(
    queue: cl.CommandQueue, plan: List1CanonicalCSRPlan, target_gather_dev: pyopencl.array.Array,
    pair_sbox_rows: pyopencl.array.Array, pair_mat_id_rows: pyopencl.array.Array,
    pair_case_rows: pyopencl.array.Array, pair_scale_rows: pyopencl.array.Array,
) -> List1CanonGPUPlan:
    """Return a plan-owned :class:`List1CanonGPUPlan`, built lazily per context."""
    ctx = queue.context
    if ctx not in plan._gpu_plan_cache:
        plan._gpu_plan_cache[ctx] = build_list1_canon_gpu_plan(queue, plan, target_gather_dev, pair_sbox_rows, pair_mat_id_rows, pair_case_rows, pair_scale_rows)
    return plan._gpu_plan_cache[ctx]


def _record_wrangler_executor(wrangler: Any, ctx: cl.Context, key: tuple[Any, ...], sched: Schedule) -> None:
    """Record a launched schedule's compiled handle on *wrangler* for inspection."""
    if wrangler is None:
        return
    cache = getattr(wrangler, "_list1_canon_executors", None)
    if cache is None:
        cache = {}
        wrangler._list1_canon_executors = cache
    if key not in cache or cache[key].context != ctx:
        cache[key] = sched.compiled(ctx)


def _launch_checked(
    sched: Schedule, queue: cl.CommandQueue, wait_evt: cl.Event | None, checking_once: tuple[str, ...], **kwargs: Any
) -> cl.Event:
    """Launch *sched* on *queue* with optional single predecessor event."""
    return sched.launch(queue, wait_for=[wait_evt] if wait_evt is not None else None, checking_once=checking_once, auto_events=True, **kwargs)


def _resolve_exec_dtypes(
    queue: cl.CommandQueue, mode_dev: Any, primary_mats: Any, fallback_mat_dtype: np.dtype | None = None
) -> tuple[Any, np.dtype, np.dtype, np.dtype]:
    """Resolve ``(coef_dtype, mat_dtype, work_dtype)`` and promote integer inputs."""
    coef_dt = np.dtype(mode_dev.dtype)
    mat_dt = np.dtype(primary_mats.dtype) if primary_mats is not None else np.dtype(fallback_mat_dtype)
    work_dt = np.result_type(np.float64 if not np.issubdtype(coef_dt, np.inexact) else coef_dt, mat_dt)
    if not np.issubdtype(coef_dt, np.inexact):
        shape = mode_dev.shape
        mode_dev = pack_int_to_inexact(queue, mode_dev.reshape(mode_dev.size) if len(shape) > 1 else mode_dev, work_dt, wait_for=list(getattr(mode_dev, "events", ())) or None)
        mode_dev = mode_dev.reshape(shape) if len(shape) > 1 else mode_dev
        coef_dt = work_dt
    return mode_dev, coef_dt, mat_dt, work_dt


def _run_post_passes(
    queue: cl.CommandQueue, plan: Any, orbit_dev: Any, mode_dev: Any, out_dev: Any,
    box_g: Any, tgt_g: Any, pair_sbox_rows: Any, n_q_val: int,
    c_dt: np.dtype, m_dt: np.dtype, r_dt: np.dtype, w_dt: np.dtype,
    tf: str, last_evt: cl.Event | None, *, gpu_in_wg: int = 0, gpu_out_wg: int = 1,
    wrangler: Any = None, is_batch: bool = False, n_rhs_val: int = 0, n_pts_val: int = 0,
) -> cl.Event | None:
    """Run optional 2D Laplace displacement and exterior normalizer passes (single or batch)."""
    _, cla = _o._require_pyopencl()
    ctx = queue.context
    if plan.disp_source_factor_dev is not None:
        raw_disp = _k.list1_box_disp_mass_batch_schedule(tf, gpu_in_wg) if is_batch else _k.list1_box_disp_mass_schedule()
        raw_add = _k.list1_add_disp_batch_schedule(tf, gpu_in_wg) if is_batch else _k.list1_add_disp_schedule(tf, gpu_in_wg, gpu_out_wg)
        if not is_batch:
            _record_wrangler_executor(wrangler, ctx, ("box_disp_mass",), raw_disp)
            _record_wrangler_executor(wrangler, ctx, ("list1_add_disp", (gpu_in_wg, gpu_out_wg), tf), raw_add)
        mass_dev = cla.empty(queue, (n_rhs_val, plan.n_active_boxes) if is_batch else (plan.n_active_boxes,), dtype=w_dt)
        b_extra = {"n_pts": n_pts_val, "n_active_boxes": int(plan.n_active_boxes)} if is_batch else {}
        last_evt = _launch_checked(
            _sched.specialize_schedule(raw_disp, ("T_coef", c_dt), ("T_mat", m_dt), ("T_work", w_dt)),
            queue, last_evt, ("box_gather_idx",), n_q=n_q_val, mode_coefs=mode_dev, box_gather_idx=box_g,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev, disp_source_factor=plan.disp_source_factor_dev, box_disp_mass=mass_dev, **b_extra,
        )
        last_evt = _launch_checked(
            _sched.specialize_schedule(raw_add, ("T_res", r_dt), ("T_work", w_dt), ("accumulate", True)),
            queue, last_evt, ("target_gather_idx", "pair_sbox"), n_q=n_q_val, result=out_dev,
            target_gather_idx=tgt_g, pair_sbox=pair_sbox_rows, box_disp_mass=mass_dev,
            **({"n_rhs": n_rhs_val, **b_extra} if is_batch else {}),
        )
    if plan.target_ext_table_lev_dev is not None and plan.target_ext_scale_dev is not None:
        if is_batch:
            ext_sched = _sched.specialize_schedule(_k.list1_add_ext_batch_schedule(tf, gpu_in_wg), ("T_coef", c_dt), ("T_mat", m_dt), ("T_res", r_dt), ("accumulate", True))
            ext_extra: dict[str, Any] = {"n_rhs": n_rhs_val, "n_pts": n_pts_val}
        else:
            ext_sched = _k.list1_add_ext_schedule(tf, gpu_in_wg, gpu_out_wg)
            _record_wrangler_executor(wrangler, ctx, ("list1_add_ext", (gpu_in_wg, gpu_out_wg), tf), ext_sched)
            ext_extra = {"accumulate": True}
        last_evt = _launch_checked(
            ext_sched, queue, last_evt, ("target_gather_idx", "target_ext_table_lev"), n_q=n_q_val,
            mode_coefs=mode_dev, result=out_dev, target_gather_idx=tgt_g, ext_nmlz=orbit_dev.exterior_mode_nmlz_dev,
            target_ext_table_lev=plan.target_ext_table_lev_dev, target_ext_scale=plan.target_ext_scale_dev, **ext_extra,
        )
    return last_evt


def _extract_csr_plan_arrays(plan: List1CanonicalCSRPlan) -> tuple[Any, Any, tuple[Any, ...], dict[str, Any]]:
    """Extract active gather indices and ``Rows`` CSR pair views from *plan*."""
    box_g = plan.box_gather_idx_i32_dev if plan.box_gather_idx_i32_dev is not None else plan.box_gather_idx_dev
    tgt_g = plan.target_gather_idx_i32_dev if plan.target_gather_idx_i32_dev is not None else plan.target_gather_idx_dev
    rows = tuple(
        r if r is not None else fb[: plan.n_pairs]
        for r, fb in (
            (plan.pair_sbox_rows_dev, plan.pair_sbox_dev), (plan.pair_mat_id_rows_dev, plan.pair_mat_id_dev),
            (plan.pair_case_rows_dev, plan.pair_case_dev), (plan.pair_scale_rows_dev, plan.pair_scale_dev),
        )
    )
    return box_g, tgt_g, rows, {k: Rows(r, offsets=plan.csr_starts_dev) for k, r in zip(("pair_sbox", "pair_mat_id", "pair_case", "pair_scale"), rows, strict=True)}


def _run_single_csr_driver(
    queue: cl.CommandQueue, plan: Any, orbit_dev: Any, mode_coefs: Any, out_pot: Any,
    transform: str, accumulate: bool, n_q_val: int, box_g: Any, tgt_g: Any, pair_sbox_rows: Any,
    main_launcher: Callable[[dict[str, Any]], tuple[cl.Event | None, str, int, int]],
    *, wrangler: Any = None, fallback_mat_dtype: np.dtype | None = None,
) -> tuple[Any, cl.Event]:
    """Shared single-RHS driver handling normalization, main CSR pass, post-passes, and copy-back."""
    cl, cla = _o._require_pyopencl()
    if plan.n_tboxes == 0:
        evt = cl.enqueue_marker(queue, wait_for=_dev.collect_events(None, out_pot if isinstance(out_pot, cla.Array) else None, mode_coefs if isinstance(mode_coefs, cla.Array) else None) or None)
        if isinstance(out_pot, cla.Array):
            out_pot.add_event(evt)
        return out_pot, evt
    mode_dev = mode_coefs if isinstance(mode_coefs, cla.Array) else cla.to_device(queue, np.ascontiguousarray(mode_coefs))
    out_is_dev = isinstance(out_pot, cla.Array)
    out_dev = out_pot if out_is_dev else cla.to_device(queue, np.ascontiguousarray(out_pot))
    primary_mats = orbit_dev.canon_mats_dev if orbit_dev.canon_mats_dev is not None else orbit_dev.canon_mats_T_dev
    mode_dev, c_dt, m_dt, w_dt = _resolve_exec_dtypes(queue, mode_dev, primary_mats, fallback_mat_dtype)
    r_dt, acc_flag = np.dtype(out_dev.dtype), bool(accumulate)
    tf, gpu_wg_cap = _dev.resolve_transform_kind(queue, transform)
    last_evt, tf, gpu_in_wg, gpu_out_wg = main_launcher({
        "mode_dev": mode_dev, "out_dev": out_dev, "c_dt": c_dt, "m_dt": m_dt,
        "w_dt": w_dt, "r_dt": r_dt, "acc_flag": acc_flag, "tf": tf, "gpu_wg_cap": gpu_wg_cap,
    })
    last_evt = _run_post_passes(
        queue, plan, orbit_dev, mode_dev, out_dev, box_g, tgt_g, pair_sbox_rows,
        n_q_val, c_dt, m_dt, r_dt, w_dt, tf, last_evt, gpu_in_wg=gpu_in_wg, gpu_out_wg=gpu_out_wg, wrangler=wrangler,
    )
    evt = last_evt if last_evt is not None else cl.enqueue_marker(queue, wait_for=_dev.collect_events(None, out_dev, mode_dev) or None)
    if out_is_dev:
        if evt not in out_dev.events:
            out_dev.add_event(evt)
        return out_dev, evt
    evt.wait()
    out_pot[...] = out_dev.get(queue=queue)
    return out_pot, evt


def execute_list1_loopy(
    *, wrangler, queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices, orbit_dev: GroupedOrbitDeviceData,
    plan: List1CanonicalCSRPlan, mode_coefs, out_pot, transform: str = "auto", accumulate: bool = False,
) -> tuple[Any, cl.Event]:
    """Execute List 1 near-field evaluation on device via ``loopty 0.9/0.10`` kernels."""
    cl, cla = _o._require_pyopencl()
    n_q_val, ctx = orbit_data.n_q_points, queue.context
    box_g, tgt_g, raw_rows, csr_kw = _extract_csr_plan_arrays(plan)

    def _launch_main(c: dict[str, Any]) -> tuple[cl.Event | None, str, int, int]:
        tf, acc_flag, c_dt, m_dt, w_dt, r_dt = c["tf"], c["acc_flag"], c["c_dt"], c["m_dt"], c["w_dt"], c["r_dt"]
        mode_dev, out_dev = c["mode_dev"], c["out_dev"]
        gpu_in_wg, gpu_out_wg = _dev.choose_gpu_2d_wg(queue, c["gpu_wg_cap"], n_q_val, plan.n_tboxes) if tf == "gpu" else (0, 1)
        common_kw = {
            "n_q": n_q_val, "mode_coefs": mode_dev, "result": out_dev,
            "case_inv_perm": orbit_dev.case_inv_perm_dev, "case_fwd_perm": orbit_dev.case_fwd_perm_dev, "box_gather_idx": box_g,
        }
        last_evt: cl.Event | None = None

        def _run_cpu() -> None:
            nonlocal last_evt
            if plan.n_pairs == 0:
                if not acc_flag:
                    sched = _k.list1_zero_targets_schedule("cpu")
                    _record_wrangler_executor(wrangler, ctx, ("list1_zero_targets", "cpu"), sched)
                    last_evt = _launch_checked(sched, queue, last_evt, ("target_gather_idx",), n_q=n_q_val, result=out_dev, target_gather_idx=tgt_g)
                return
            csr_counts = plan.csr_counts_i32_dev if plan.csr_counts_i32_dev is not None else (plan.csr_starts_dev.with_queue(queue)[1:] - plan.csr_starts_dev.with_queue(queue)[:-1]).astype(np.int32, queue=queue)
            max_p = plan.max_pairs if plan.max_pairs > 0 else int(csr_counts.get(queue=queue).max()) + 1
            sched = _k.list1_canon_csr_cpu_staged_schedule(n_q_val, c_dt, m_dt, r_dt, w_dt, accumulate=acc_flag)
            _record_wrangler_executor(wrangler, ctx, ("list1_canon_csr", n_q_val, c_dt.str, m_dt.str, r_dt.str, w_dt.str, acc_flag, "cpu"), sched)
            last_evt = _launch_checked(
                sched, queue, last_evt, (*_CSR_PAIR_CHECK_ONCE, "pairs"), max_pairs=max_p,
                canon_mats_T=_o._resolve_orbit_mats_dev(queue, orbit_data, orbit_dev, transposed=True),
                target_gather_idx=tgt_g, pairs=csr_counts, y_t=cla.empty(queue, (plan.n_tboxes, n_q_val), dtype=w_dt),
                **common_kw, **csr_kw,
            )

        if tf == "cpu":
            _run_cpu()
        else:
            canon_mats_dev = _o._resolve_orbit_mats_dev(queue, orbit_data, orbit_dev, transposed=False)
            local_params = _choose_list1_local_params(queue, n_q_val, int(w_dt.itemsize)) if (mode_dev.flags.c_contiguous and out_dev.flags.c_contiguous) else None
            used_local = False
            if local_params is not None:
                nq_cap, local_wg = local_params
                gpu_plan = _get_or_build_list1_gpu_plan(queue, plan, tgt_g, *raw_rows)
                sched = _k.list1_canon_local_gpu_schedule(nq_cap, local_wg, w_dt, accumulate=acc_flag)
                sched_spec = _sched.specialize_schedule(sched, ("T_coef", c_dt), ("T_mat", m_dt), ("T_res", r_dt))
                try:
                    if not acc_flag and gpu_plan.empty_target_gather_idx_dev is not None:
                        z_sched = _sched.specialize_schedule(_k.list1_zero_targets_schedule("gpu", gpu_in_wg, gpu_out_wg), ("T_res", r_dt))
                        last_evt = _launch_checked(z_sched, queue, last_evt, ("target_gather_idx",), n_q=n_q_val, result=out_dev, target_gather_idx=gpu_plan.empty_target_gather_idx_dev)
                    for b in gpu_plan.buckets:
                        last_evt = _launch_checked(
                            sched_spec, queue, last_evt, _LOCAL_PAIR_CHECK_ONCE, canon_mats=canon_mats_dev,
                            target_gather_idx=b.target_gather_idx_dev, pair_sbox=b.pair_sbox_dev,
                            pair_mat_id=b.pair_mat_id_dev, pair_case=b.pair_case_dev, pair_scale=b.pair_scale_dev, **common_kw,
                        )
                    _record_wrangler_executor(wrangler, ctx, ("list1_canon_csr", "local", nq_cap, local_wg, w_dt.str, acc_flag, "gpu"), sched)
                    used_local = True
                except cl.LogicError as exc:
                    if exc.code not in (cl.status_code.INVALID_WORK_GROUP_SIZE, cl.status_code.INVALID_WORK_ITEM_SIZE):
                        raise
                except FaultyCompilerError:
                    pass
            if not used_local:
                gpu_sched = _k.list1_canon_csr_gpu_schedule("gpu", gpu_in_wg, gpu_out_wg)
                try:
                    last_evt = _launch_checked(gpu_sched, queue, last_evt, _CSR_PAIR_CHECK_ONCE, canon_mats=canon_mats_dev, target_gather_idx=tgt_g, accumulate=acc_flag, **common_kw, **csr_kw)
                    _record_wrangler_executor(wrangler, ctx, ("list1_canon_csr", (gpu_in_wg, gpu_out_wg), "gpu"), gpu_sched)
                except cl.LogicError as exc:
                    if exc.code != cl.status_code.INVALID_WORK_GROUP_SIZE:
                        raise
                    tf, gpu_in_wg, gpu_out_wg = "cpu", 0, 1
                    _run_cpu()
        return last_evt, tf, gpu_in_wg, gpu_out_wg

    return _run_single_csr_driver(
        queue, plan, orbit_dev, mode_coefs, out_pot, transform, accumulate, n_q_val, box_g, tgt_g,
        csr_kw["pair_sbox"], _launch_main, wrangler=wrangler, fallback_mat_dtype=orbit_data.canonical_matrices.dtype,
    )


def execute_list1_implicit_bd(
    *, queue: cl.CommandQueue, orbit_dev: ImplicitBdOrbitDeviceData, plan: List1ImplicitBdCSRPlan,
    mode_coefs, out_pot, transform: str = "auto", accumulate: bool = False,
) -> tuple[Any, cl.Event]:
    """Execute zero-``case_fwd_perm`` implicit-:math:`B_d` List 1 CSR evaluation."""
    d, q_val, n_q_val = int(plan.dim), int(plan.quad_order), int(plan.n_q_points)
    pair_sbox_rows = Rows(plan.pair_sbox_dev, offsets=plan.csr_starts_dev)

    def _launch_main(c: dict[str, Any]) -> tuple[cl.Event | None, str, int, int]:
        tf, use_t = c["tf"], c["tf"] == "cpu"
        if plan.n_pairs == 0:
            evt = _launch_checked(_sched.specialize_schedule(_k.list1_zero_targets_schedule(tf), ("T_res", c["r_dt"])), queue, None, ("target_gather_idx",), n_q=n_q_val, result=c["out_dev"], target_gather_idx=plan.target_gather_idx_dev) if not c["acc_flag"] else None
            return evt, tf, 0, 1
        mats_dev = _o._resolve_implicit_bd_mats_dev(queue, orbit_dev, transposed=use_t)
        wg_sz = min(32, max(1, int(c["gpu_wg_cap"]))) if tf == "gpu" else 1
        sched = (_k.list1_implicit_b2_csr_schedule if d == 2 else _k.list1_implicit_b3_csr_schedule)(
            q_val, tf, wg_sz, coef_dtype=c["c_dt"], mat_dtype=c["m_dt"], res_dtype=c["r_dt"],
            work_dtype=c["w_dt"], accumulate=c["acc_flag"], transposed=use_t,
        )
        evt = _launch_checked(
            sched, queue, None, ("box_gather_idx", "target_gather_idx", "pair_sbox", "pair_mat_id"),
            canon_mats=mats_dev.reshape((int(mats_dev.shape[0]), *([q_val] * (2 * d)))),
            mode_coefs=c["mode_dev"], result=c["out_dev"],
            box_gather_idx=plan.box_gather_idx_dev.reshape((plan.n_active_boxes, *([q_val] * d))),
            target_gather_idx=plan.target_gather_idx_dev.reshape((plan.n_tboxes, *([q_val] * d))),
            pair_sbox=pair_sbox_rows, pair_mat_id=Rows(plan.pair_mat_id_dev, offsets=plan.csr_starts_dev),
            pair_b_code=Rows(plan.pair_b_code_dev, offsets=plan.csr_starts_dev),
            pair_scale=Rows(plan.pair_scale_dev, offsets=plan.csr_starts_dev),
        )
        return evt, tf, 0, 1

    return _run_single_csr_driver(
        queue, plan, orbit_dev, mode_coefs, out_pot, transform, accumulate, n_q_val,
        plan.box_gather_idx_dev, plan.target_gather_idx_dev, pair_sbox_rows, _launch_main,
    )


def _choose_list1_batch_tile_k(n_rhs_val: int, transform_kind: str) -> int:
    """Choose register-blocking tile width over ``n_rhs`` for batched List 1."""
    return (8 if transform_kind == "cpu" else 4) if n_rhs_val >= 8 else (4 if n_rhs_val >= 4 else (2 if n_rhs_val >= 2 else 1))


def _normalize_batch_rhs_axis(arr: Any, queue: cl.CommandQueue, *, rhs_axis: int, name: str) -> tuple[pyopencl.array.Array, bool, bool]:
    """Normalize a 2D multi-RHS array to contiguous ``(K, N)`` on *queue*."""
    _, cla = _o._require_pyopencl()
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    is_dev = isinstance(arr, cla.Array)
    ndim = int(arr.ndim) if hasattr(arr, "ndim") else np.asarray(arr).ndim
    if ndim != 2:
        raise ValueError(f"{name} must be 2D of shape (K, N) or (N, K), got ndim={ndim}")
    is_trailing = rhs_axis in (1, -1)
    if is_dev:
        if is_trailing:
            return cla.to_device(queue, np.ascontiguousarray(arr.get(queue=queue).T)), True, True
        return (arr, True, False) if arr.flags.c_contiguous else (cla.to_device(queue, np.ascontiguousarray(arr.get(queue=queue))), True, False)
    host_np = np.asarray(arr)
    return cla.to_device(queue, np.ascontiguousarray(host_np.T if is_trailing else host_np)), False, is_trailing


def _copy_back_batch_output(
    queue: cl.CommandQueue, out_kn_dev: pyopencl.array.Array, orig_out: Any,
    *, out_is_dev: bool, transposed_rhs_axis: bool, evt: cl.Event,
) -> tuple[Any, cl.Event]:
    """Write back normalized ``(K, N)`` output into *orig_out* preserving layout."""
    cl, _ = _o._require_pyopencl()
    if out_is_dev and not transposed_rhs_axis and out_kn_dev is orig_out:
        if evt not in out_kn_dev.events:
            out_kn_dev.add_event(evt)
        return orig_out, evt
    evt.wait()
    host_kn = out_kn_dev.get(queue=queue)
    host_out = np.ascontiguousarray(host_kn.T) if transposed_rhs_axis else host_kn
    if out_is_dev:
        cl.enqueue_copy(queue, orig_out.data, host_out)
        done = cl.enqueue_marker(queue)
        orig_out.add_event(done)
        return orig_out, done
    orig_out[...] = host_out
    return orig_out, evt


def _launch_batch_tiled_k(
    queue: cl.CommandQueue, n_rhs_val: int, tile_k_main: int, sched_factory: Any,
    last_evt: cl.Event | None, check_once: tuple[str, ...], kwargs: dict[str, Any],
) -> cl.Event | None:
    """Execute a ``tile_k``-tiled batched List 1 kernel with exact remainder tail."""
    mode_coefs, result = kwargs["mode_coefs"], kwargs["result"]
    n_pts_val = int(mode_coefs.shape[1])
    base_kw = {k: v for k, v in kwargs.items() if k not in ("mode_coefs", "result")}
    n_main, rem = divmod(n_rhs_val, tile_k_main)
    for k0, k1, n_kg_val, tk in ((0, n_main * tile_k_main, n_main, tile_k_main), (n_main * tile_k_main, n_rhs_val, rem, 1)):
        if n_kg_val > 0:
            last_evt = _launch_checked(
                sched_factory(tk), queue, last_evt, check_once, n_pts=n_pts_val, n_kg=n_kg_val,
                mode_coefs=mode_coefs[k0:k1].reshape(n_kg_val, tk, n_pts_val),
                result=result[k0:k1].reshape(n_kg_val, tk, n_pts_val), **base_kw,
            )
    return last_evt


def _run_batch_csr_driver(
    queue: cl.CommandQueue, plan: Any, orbit_dev: Any, mode_coefs_batch: Any, out_pot_batch: Any,
    rhs_axis: int, transform: str, accumulate: bool, n_q_val: int, box_g: Any, tgt_g: Any,
    pair_sbox_rows: Any, main_launcher: Callable[[dict[str, Any], cl.Event | None], cl.Event | None],
    fallback_mat_dtype: np.dtype | None = None,
) -> tuple[Any, cl.Event]:
    """Shared batch driver handling normalization, zeroing, main CSR pass, post-passes, and copy-back."""
    cl, _ = _o._require_pyopencl()
    mode_kn, _, _ = _normalize_batch_rhs_axis(mode_coefs_batch, queue, rhs_axis=rhs_axis, name="mode_coefs_batch")
    out_kn, out_is_dev, out_t = _normalize_batch_rhs_axis(out_pot_batch, queue, rhs_axis=rhs_axis, name="out_pot_batch")
    n_rhs_val = int(mode_kn.shape[0])
    if int(out_kn.shape[0]) != n_rhs_val:
        raise ValueError(f"RHS batch size mismatch: mode_coefs has K={n_rhs_val}, out_pot has K={int(out_kn.shape[0])}")
    if plan.n_tboxes == 0 or n_rhs_val == 0:
        evt = cl.enqueue_marker(queue, wait_for=_dev.collect_events(None, out_kn, mode_kn) or None)
        return _copy_back_batch_output(queue, out_kn, out_pot_batch, out_is_dev=out_is_dev, transposed_rhs_axis=out_t, evt=evt)
    primary = orbit_dev.canon_mats_dev if orbit_dev.canon_mats_dev is not None else orbit_dev.canon_mats_T_dev
    mode_kn, c_dt, m_dt, w_dt = _resolve_exec_dtypes(queue, mode_kn, primary, fallback_mat_dtype)
    r_dt, acc_flag, n_pts_val = np.dtype(out_kn.dtype), bool(accumulate), int(out_kn.shape[1])
    tf, gpu_wg_cap = _dev.resolve_transform_kind(queue, transform)
    wg_sz = min(64, max(1, int(gpu_wg_cap))) if tf == "gpu" else 1
    ctx_d = {"mode_kn_dev": mode_kn, "out_kn_dev": out_kn, "n_rhs_val": n_rhs_val, "n_pts_val": n_pts_val, "c_dt": c_dt, "m_dt": m_dt, "w_dt": w_dt, "r_dt": r_dt, "acc_flag": acc_flag, "tf": tf, "use_t": tf == "cpu", "wg_sz": wg_sz, "tile_k_main": _choose_list1_batch_tile_k(n_rhs_val, tf)}
    last_evt: cl.Event | None = None
    if plan.n_pairs == 0:
        if not acc_flag:
            last_evt = _launch_checked(_sched.specialize_schedule(_k.list1_zero_targets_batch_schedule(tf, wg_sz), ("T_res", r_dt)), queue, None, ("target_gather_idx",), n_rhs=n_rhs_val, n_pts=n_pts_val, n_q=n_q_val, result=out_kn, target_gather_idx=tgt_g)
    else:
        last_evt = main_launcher(ctx_d, last_evt)
    last_evt = _run_post_passes(queue, plan, orbit_dev, mode_kn, out_kn, box_g, tgt_g, pair_sbox_rows, n_q_val, c_dt, m_dt, r_dt, w_dt, tf, last_evt, gpu_in_wg=wg_sz, is_batch=True, n_rhs_val=n_rhs_val, n_pts_val=n_pts_val)
    evt = last_evt if last_evt is not None else cl.enqueue_marker(queue, wait_for=_dev.collect_events(None, out_kn, mode_kn) or None)
    return _copy_back_batch_output(queue, out_kn, out_pot_batch, out_is_dev=out_is_dev, transposed_rhs_axis=out_t, evt=evt)


def execute_list1_loopy_batch(
    *, wrangler, queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices, orbit_dev: GroupedOrbitDeviceData,
    plan: List1CanonicalCSRPlan, mode_coefs_batch, out_pot_batch,
    transform: str = "auto", accumulate: bool = False, rhs_axis: int = 0,
) -> tuple[Any, cl.Event]:
    """Execute batched multi-RHS List 1 near-field evaluation via Loopty GEMM kernels."""
    n_q_val = int(orbit_data.n_q_points)
    box_g, tgt_g, _, csr_kw = _extract_csr_plan_arrays(plan)

    def _launch_main(c: dict[str, Any], evt: cl.Event | None) -> cl.Event | None:
        mats_dev = _o._resolve_orbit_mats_dev(queue, orbit_data, orbit_dev, transposed=c["use_t"])
        sched = lambda tk: _k.list1_canon_csr_batch_schedule(c["tf"], tk, c["wg_sz"], coef_dtype=c["c_dt"], mat_dtype=c["m_dt"], res_dtype=c["r_dt"], work_dtype=c["w_dt"], accumulate=c["acc_flag"], transposed=c["use_t"])  # noqa: E731
        evt = _launch_batch_tiled_k(
            queue, c["n_rhs_val"], c["tile_k_main"], sched, evt, _CSR_PAIR_CHECK_ONCE,
            {
                "n_q": n_q_val, "canon_mats": mats_dev, "mode_coefs": c["mode_kn_dev"], "result": c["out_kn_dev"],
                "case_inv_perm": orbit_dev.case_inv_perm_dev, "case_fwd_perm": orbit_dev.case_fwd_perm_dev,
                "box_gather_idx": box_g, "target_gather_idx": tgt_g, **csr_kw,
            },
        )
        if wrangler is not None:
            _record_wrangler_executor(wrangler, queue.context, ("list1_canon_csr_batch", c["tile_k_main"], c["tf"]), sched(c["tile_k_main"]))
        return evt

    return _run_batch_csr_driver(
        queue, plan, orbit_dev, mode_coefs_batch, out_pot_batch, rhs_axis, transform, accumulate,
        n_q_val, box_g, tgt_g, csr_kw["pair_sbox"], _launch_main, orbit_data.canonical_matrices.dtype,
    )


def execute_list1_implicit_bd_batch(
    *, queue: cl.CommandQueue, orbit_dev: ImplicitBdOrbitDeviceData, plan: List1ImplicitBdCSRPlan,
    mode_coefs_batch, out_pot_batch, transform: str = "auto", accumulate: bool = False, rhs_axis: int = 0,
) -> tuple[Any, cl.Event]:
    """Execute batched multi-RHS implicit-:math:`B_d` List 1 CSR evaluation."""
    d, q_val, n_q_val = int(plan.dim), int(plan.quad_order), int(plan.n_q_points)
    pair_sbox_rows = Rows(plan.pair_sbox_dev, offsets=plan.csr_starts_dev)

    def _launch_main(c: dict[str, Any], evt: cl.Event | None) -> cl.Event | None:
        mats_dev = _o._resolve_implicit_bd_mats_dev(queue, orbit_dev, transposed=c["use_t"])
        sched_fn = _k.list1_implicit_b2_csr_batch_schedule if d == 2 else _k.list1_implicit_b3_csr_batch_schedule
        return _launch_batch_tiled_k(
            queue, c["n_rhs_val"], c["tile_k_main"],
            lambda tk: sched_fn(q_val, c["tf"], tk, c["wg_sz"], coef_dtype=c["c_dt"], mat_dtype=c["m_dt"], res_dtype=c["r_dt"], work_dtype=c["w_dt"], accumulate=c["acc_flag"], transposed=c["use_t"]),
            evt, ("box_gather_idx", "target_gather_idx", "pair_sbox", "pair_mat_id"),
            {
                "canon_mats": mats_dev.reshape((int(mats_dev.shape[0]), *([q_val] * (2 * d)))),
                "mode_coefs": c["mode_kn_dev"], "result": c["out_kn_dev"],
                "box_gather_idx": plan.box_gather_idx_dev.reshape((plan.n_active_boxes, *([q_val] * d))),
                "target_gather_idx": plan.target_gather_idx_dev.reshape((plan.n_tboxes, *([q_val] * d))),
                "pair_sbox": pair_sbox_rows, "pair_mat_id": Rows(plan.pair_mat_id_dev, offsets=plan.csr_starts_dev),
                "pair_b_code": Rows(plan.pair_b_code_dev, offsets=plan.csr_starts_dev),
                "pair_scale": Rows(plan.pair_scale_dev, offsets=plan.csr_starts_dev),
            },
        )

    return _run_batch_csr_driver(
        queue, plan, orbit_dev, mode_coefs_batch, out_pot_batch, rhs_axis, transform, accumulate,
        n_q_val, plan.box_gather_idx_dev, plan.target_gather_idx_dev, pair_sbox_rows, _launch_main,
    )


def _is_real_3d_yukawa(out_kernel: Any, kernel_extra_kwargs: dict[str, Any] | None = None, near_field_tables: Any = None) -> bool:
    """Return True for sumpy's 3D YukawaKernel with real parameters and tables."""
    base_knl = out_kernel.get_base_kernel() if hasattr(out_kernel, "get_base_kernel") else out_kernel
    if type(base_knl).__name__ != "YukawaKernel" or int(getattr(base_knl, "dim", 0)) != 3:
        return False
    if any(isinstance(v, complex) and v.imag != 0.0 for v in (kernel_extra_kwargs or {}).values()):
        return False
    return not (near_field_tables is not None and any(np.iscomplexobj(t.data) for t in near_field_tables))


def _list1_eval_dtype(configured_dtype, out_kernel, *, kernel_extra_kwargs=None, near_field_tables=None):
    """The dtype List 1 evaluates *out_kernel* in, given the wrangler's dtype."""
    dt = np.dtype(configured_dtype)
    is_complex = bool(getattr(out_kernel, "is_complex_valued", False))
    if is_complex and dt.kind != "c" and _is_real_3d_yukawa(out_kernel, kernel_extra_kwargs=kernel_extra_kwargs, near_field_tables=near_field_tables):
        is_complex = False
    if is_complex:
        return dt if dt.kind == "c" else (np.complex64 if dt == np.float32 else np.complex128)
    return dt if dt.kind == "f" else (np.float32 if dt == np.complex64 else np.float64)


def _cached_weak(cache: Any, key: Any, owners: tuple[Any, ...], builder: Callable[[], Any], *, maxsize: int | None = None) -> Any:
    """Fetch *key* from weak *cache*, building and caching non-``None`` values."""
    hit, val = _dev._weak_cache_get(cache, key)
    if not hit:
        val = builder()
        if val is not None:
            _dev._weak_cache_put(cache, key, val, owners, **({} if maxsize is None else {"maxsize": maxsize}))
    return val


def _register_list1_fold_error(exc_cls: type[RuntimeError]) -> None:
    """Register the Layer-4 ``List1FoldUnsupportedError`` exception class."""
    _FOLD_ERROR_HOLDER[0] = exc_cls


def _fold_unsupported(msg: str) -> RuntimeError:
    """Instantiate the registered ``List1FoldUnsupportedError`` subclass."""
    return _FOLD_ERROR_HOLDER[0](msg)


def _validate_list1_fold(value: Any, *, name: str = "list1_fold") -> Any:
    """Return *value* if bool or ``"auto"``, else raise :class:`ValueError`."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value == "auto":
        return "auto"
    raise ValueError(f"{name} must be True, False or 'auto', got {value!r}")


def _prepare_list1_dispatch(
    wrangler: Any, queue: Any, tree: Any, out_kernel: Any, near_field_tables: Any,
    list1_extra_kwargs: Any, table_root_extent: float, table_starting_level: int,
    target_boxes: Any, neighbor_source_boxes_starts: Any, neighbor_source_boxes_lists: Any,
    *, validate_layout: bool,
) -> dict[str, Any]:
    """Validate options, resolve cached table payload, scaling policy, and tree buffers."""
    _, cla = _o._require_pyopencl()
    from volumential.kernels import symmetry as _sym
    from volumential.mesh import meshgen as _mg

    extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
    list1_backend = extra_kwargs.get("list1_backend", "auto")
    if validate_layout and list1_backend not in ("auto", "loopy"):
        raise ValueError(f"unknown list1_backend={list1_backend!r}; expected 'auto' or 'loopy'")
    list1_transform = extra_kwargs.get("list1_transform", "auto")
    if list1_transform not in ("auto", "cpu", "gpu"):
        raise ValueError(f"unknown list1_transform={list1_transform!r}; expected 'auto', 'cpu', or 'gpu'")
    list1_fold = _validate_list1_fold(extra_kwargs.get("list1_fold", False))

    table0, n_tables = near_field_tables[0], len(near_field_tables)
    if validate_layout and n_tables > 1:
        val_cache = wrangler._table_layout_validation_cache
        min_lev_key = ("min_lev", _dev._array_layout_cache_token(target_boxes, queue), float(table0.source_box_extent))
        if val_cache is None or min_lev_key not in val_cache:
            min_lev = np.min(tree.box_levels.get(queue)[target_boxes.get(queue)])
            if not table0.source_box_extent >= (tree.root_extent * 0.5**min_lev - 1e-15):
                raise RuntimeError(f"Insufficient list of tables: the coarsest level mesh cells at level {min_lev} are not covered.")
            if val_cache is not None:
                _dev._weak_set_add(val_cache, min_lev_key, (target_boxes,))

    sym_dir = _sym._extract_symmetry_source_direction(out_kernel, wrangler.source_extra_kwargs, queue)
    for table in near_field_tables:
        table.symmetry_source_direction = sym_dir

    eval_dtype = _list1_eval_dtype(wrangler.dtype, out_kernel, kernel_extra_kwargs=getattr(wrangler, "kernel_extra_kwargs", None), near_field_tables=near_field_tables)
    repr_cache = getattr(wrangler, "_kernel_repr_cache", None)
    out_knl_repr = repr_cache.get(out_kernel) if repr_cache is not None else None
    if out_knl_repr is None:
        out_knl_repr = repr(out_kernel)
        if repr_cache is not None:
            repr_cache[out_kernel] = out_knl_repr
    cache_key = (
        out_knl_repr, tuple(int(np.asarray(t.data).ctypes.data) for t in near_field_tables),
        tuple(int(np.asarray(t.data).size) for t in near_field_tables),
        tuple(_table_data_fingerprint(t.data) for t in near_field_tables),
        np.dtype(eval_dtype).str, None if sym_dir is None else tuple(np.asarray(sym_dir, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(cache_key, queue, table0, near_field_tables, eval_dtype)
    if validate_layout:
        assert payload["table_data_shapes"]["n_q_points"] == len(table0.mode_normalizers)

    policy = _sym.get_kernel_scaling_policy(out_kernel, n_tables, extra_kwargs, box_name="sbox")
    scaling_info = _sym.scaling_power_and_log_flag(out_kernel, n_tables, extra_kwargs)
    if scaling_info is None:
        raise ValueError(f"unsupported custom List 1 scaling policy for {out_kernel!r}: scaling_code={policy.scaling_code!r}, displacement_code={policy.displacement_code!r}")
    scaling_power, has_log_disp = scaling_info
    bias = float(extra_kwargs.get("case_encoding_bias", _sym.CASE_ENCODING_BIAS_DEFAULT))
    _sym.check_single_table_source_levels(queue, policy, neighbor_source_boxes_lists, tree.box_levels, table_starting_level, validation_cache=wrangler._table_layout_validation_cache)
    if validate_layout:
        _sym.warn_case_encoding_drift(
            queue=queue, dim=int(out_kernel.dim), box_centers=tree.box_centers, box_levels=tree.box_levels,
            root_extent=float(tree.root_extent), target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_source_boxes_starts, neighbor_source_boxes_lists=neighbor_source_boxes_lists,
            encoding_shift=int(payload["shift"]), warn_tol=extra_kwargs.get("case_encoding_warn_tol"),
        )

    buf_cache = getattr(wrangler, "_list1_tree_buf_cache", None)
    if buf_cache is None:
        buf_cache = _dev._WeakCacheDict()
        wrangler._list1_tree_buf_cache = buf_cache
    particle_local_ids = _cached_weak(buf_cache, ("local_ids", _dev._array_layout_cache_token(tree.sorted_target_ids, queue), int(table0.n_q_points)), (tree.sorted_target_ids,), lambda: _mg._compute_box_local_ids(queue, tree, table0.n_q_points))
    if validate_layout:
        _mg._validate_table_box_particle_layout_cached(queue, tree, target_boxes, neighbor_source_boxes_lists, table0.n_q_points, wrangler._table_layout_validation_cache)
    aligned_nboxes = tree.box_centers.shape[1]

    def _build_counts() -> Any:
        ch = np.zeros(aligned_nboxes, dtype=np.int32)
        ch[: len(tree.box_target_counts_nonchild)] = tree.box_target_counts_nonchild.get(queue)
        return cla.to_device(queue, ch)

    counts_dev = _cached_weak(buf_cache, ("counts_nonchild", _dev._array_layout_cache_token(tree.box_target_counts_nonchild, queue), int(aligned_nboxes)), (tree.box_target_counts_nonchild,), _build_counts)
    per_level = policy.mode == "per_level_tables"
    owners = (target_boxes, neighbor_source_boxes_starts, neighbor_source_boxes_lists, tree.box_target_starts)
    base_key = (*(_dev._array_layout_cache_token(a, queue) for a in owners), float(table_root_extent), int(table_starting_level), bias, scaling_power)
    return {
        "extra_kwargs": extra_kwargs, "list1_backend": list1_backend,
        "list1_transform": list1_transform, "list1_fold": list1_fold,
        "table0": table0, "payload": payload, "orbit_data": payload["get_grouped_orbit_matrices"](),
        "per_level_tables": per_level, "has_log_disp": has_log_disp, "base_key": base_key, "owners": owners,
        "make_tree_kwargs": lambda: {
            "box_centers": np.asarray(_dev.to_host(queue, tree.box_centers)), "box_levels": np.asarray(_dev.to_host(queue, tree.box_levels)),
            "box_target_starts": np.asarray(_dev.to_host(queue, tree.box_target_starts)), "box_target_counts": np.asarray(_dev.to_host(queue, counts_dev)),
            "particle_local_ids": np.asarray(_dev.to_host(queue, particle_local_ids)), "target_boxes": np.asarray(_dev.to_host(queue, target_boxes)),
            "neighbor_source_boxes_starts": np.asarray(_dev.to_host(queue, neighbor_source_boxes_starts)),
            "neighbor_source_boxes_lists": np.asarray(_dev.to_host(queue, neighbor_source_boxes_lists)),
            "root_extent": float(tree.root_extent), "table_root_extent": float(table_root_extent),
            "table_starting_level": int(table_starting_level), "case_encoding_bias": bias,
            "scaling_power": scaling_power, "per_level_tables": per_level,
        },
    }


def _get_or_build_loopy_plan(queue: Any, d: dict[str, Any], potential_kind: int) -> tuple[GroupedOrbitDeviceData, List1CanonicalCSRPlan]:
    """Upload ``orbit_data`` if needed and return the cached :class:`List1CanonicalCSRPlan`."""
    payload, orbit_data = d["payload"], d["orbit_data"]
    orbit_dev = payload.get("canon_orbit_dev")
    if orbit_dev is None or payload.get("canon_orbit_owner") is not orbit_data:
        orbit_dev = _o.upload_grouped_orbit_matrices(queue, orbit_data)
        payload["canon_orbit_owner"], payload["canon_orbit_dev"], payload["list1_loopy_plans"] = orbit_data, orbit_dev, _dev._WeakCacheDict()
    plan_key = (*d["base_key"], d["has_log_disp"], d["per_level_tables"], int(potential_kind))
    plan = _cached_weak(
        payload.setdefault("list1_loopy_plans", _dev._WeakCacheDict()), plan_key, d["owners"],
        lambda: build_list1_loopy_plan(queue=queue, orbit_data=orbit_data, has_log_disp=d["has_log_disp"], potential_kind=int(potential_kind), **d["make_tree_kwargs"]()),
        maxsize=8,
    )
    if plan is None:
        raise RuntimeError("List 1 canonical-orbit evaluation requires full quadrature boxes (0 or n_q particles per active box).")
    return orbit_dev, plan


def _run_host_plan_dispatch(
    wrangler: Any, queue: Any, exec_key: tuple[Any, ...], host_plan: Any,
    n_tboxes: int, n_q: int, mode_coefs: Any, out_pot: Any, apply_fn: Callable[[np.ndarray, np.ndarray], Any],
) -> tuple[Any, Any]:
    """Record *host_plan* on *wrangler*, run on host arrays, and sync back to device."""
    executors = getattr(wrangler, "_list1_canon_executors", None)
    if executors is None:
        executors = {}
        wrangler._list1_canon_executors = executors
    executors[exec_key] = host_plan
    mode_coefs_h = np.asarray(_dev.to_host(queue, mode_coefs))
    out_is_host = isinstance(out_pot, np.ndarray)
    out_h = out_pot if out_is_host else (np.empty(out_pot.shape, dtype=out_pot.dtype) if n_tboxes * n_q == out_pot.size else np.asarray(out_pot.get(queue=queue)))
    apply_fn(mode_coefs_h, out_h)
    if out_is_host:
        return (out_h, _o._require_pyopencl()[0].enqueue_marker(queue)) if queue is not None else (out_h, None)
    cl_mod, _ = _o._require_pyopencl()
    out_pot.set(out_h, queue=queue)
    evt = cl_mod.enqueue_marker(queue)
    out_pot.add_event(evt)
    return out_pot, evt


def _check_plain_list1_fold_supported(
    wrangler: Any, d: dict[str, Any], is_host_cpu: bool
) -> Any:
    """Validate explicit ``list1_fold=True`` preconditions; return fold builder."""
    orbit_data = d["orbit_data"]
    if d["list1_backend"] != "auto":
        raise _fold_unsupported(
            "list1_fold=True requires list1_backend='auto', "
            f"got {d['list1_backend']!r}"
        )
    if d["list1_transform"] != "auto":
        raise _fold_unsupported(
            "list1_fold=True requires list1_transform='auto', "
            f"got {d['list1_transform']!r}"
        )
    if not is_host_cpu:
        raise _fold_unsupported(
            "list1_fold=True is not supported on GPU queues for plain tables"
        )
    if int(orbit_data.dim) != 3:
        raise _fold_unsupported(
            "list1_fold=True requires dim=3 for plain tables, "
            f"got dim={int(orbit_data.dim)}"
        )
    if d["has_log_disp"]:
        raise _fold_unsupported(
            "list1_fold=True does not support logarithmic displacement terms"
        )
    if int(wrangler.potential_kind) != 1:
        raise _fold_unsupported(
            "list1_fold=True requires potential_kind=1, "
            f"got {int(wrangler.potential_kind)}"
        )
    if not native_c_available():
        raise _fold_unsupported(
            "list1_fold=True needs a working C99 compiler"
        )
    if np.any(orbit_data.case_sign != 1):
        raise _fold_unsupported(
            "list1_fold=True does not support derivative or sign-changing tables"
        )
    fold_builder = getattr(wrangler, "_build_graded_dense_fold", None)
    if fold_builder is None:
        raise _fold_unsupported(
            "list1_fold=True is not supported by this wrangler"
        )
    return fold_builder


def apply_list1_tables(
    wrangler, *, queue, tree, out_pot, out_kernel, near_field_tables, list1_extra_kwargs,
    table_root_extent, table_starting_level, target_boxes, neighbor_source_boxes_starts,
    neighbor_source_boxes_lists, mode_coefs,
):
    """Evaluate the List 1 contribution of *near_field_tables* into *out_pot*."""
    d = _prepare_list1_dispatch(
        wrangler, queue, tree, out_kernel, near_field_tables, list1_extra_kwargs,
        table_root_extent, table_starting_level, target_boxes, neighbor_source_boxes_starts,
        neighbor_source_boxes_lists, validate_layout=True,
    )
    orbit_data, payload = d["orbit_data"], d["payload"]
    is_host_cpu = (
        queue is None
        or isinstance(out_pot, np.ndarray)
        or _dev.resolve_transform_kind(queue, d["list1_transform"])[0] == "cpu"
    )
    if d["list1_fold"] is True:
        fold_builder = _check_plain_list1_fold_supported(wrangler, d, is_host_cpu)
        fold_key = (*d["base_key"], d["per_level_tables"])
        gf = _cached_weak(
            payload.setdefault("list1_graded_folds", _dev._WeakCacheDict()),
            fold_key, d["owners"],
            lambda: fold_builder(
                table0=d["table0"], orbit_data=orbit_data, **d["make_tree_kwargs"]()
            ),
            maxsize=8,
        )
        if gf is None:
            raise _fold_unsupported(
                "list1_fold=True could not build a graded dense fold plan "
                "for this tree/table"
            )
        return _run_host_plan_dispatch(
            wrangler, queue, ("list1_graded_fold", fold_key), gf,
            gf.n_tbox, gf.n_q, mode_coefs, out_pot,
            lambda mc, out: gf.apply_particles(mc, out_pot=out, accumulate=False),
        )

    if d["list1_backend"] == "auto" and d["list1_transform"] == "auto" and is_host_cpu:
        from volumential.tables.list1 import _blas_host as _bh

        blas_key = (*d["base_key"], d["has_log_disp"], d["per_level_tables"], int(wrangler.potential_kind))
        bp = _cached_weak(payload.setdefault("list1_host_blas_plans", _dev._WeakCacheDict()), blas_key, d["owners"], lambda: _bh.build_list1_host_blas_plan(orbit_data=orbit_data, has_log_disp=d["has_log_disp"], potential_kind=int(wrangler.potential_kind), **d["make_tree_kwargs"]()), maxsize=8)
        if bp is not None:
            return _run_host_plan_dispatch(wrangler, queue, ("list1_host_blas", blas_key), bp, bp.n_tboxes, bp.n_q, mode_coefs, out_pot, lambda mc, out: _bh.execute_list1_host_blas(orbit_data=orbit_data, plan=bp, mode_coefs=mc, out_pot=out, accumulate=False))

    orbit_dev, plan = _get_or_build_loopy_plan(queue, d, int(wrangler.potential_kind))
    assert queue is not None
    return execute_list1_loopy(wrangler=wrangler, queue=queue, orbit_data=orbit_data, orbit_dev=orbit_dev, plan=plan, mode_coefs=mode_coefs, out_pot=out_pot, transform=d["list1_transform"])


def apply_list1_tables_batch(
    wrangler, *, queue, tree, out_pot_batch, out_kernel, near_field_tables, list1_extra_kwargs,
    table_root_extent, table_starting_level, target_boxes, neighbor_source_boxes_starts,
    neighbor_source_boxes_lists, mode_coefs_batch, accumulate: bool = False, rhs_axis: int = 0,
):
    """Evaluate List 1 tables across ``K`` simultaneous source densities in batch."""
    d = _prepare_list1_dispatch(
        wrangler, queue, tree, out_kernel, near_field_tables, list1_extra_kwargs,
        table_root_extent, table_starting_level, target_boxes, neighbor_source_boxes_starts,
        neighbor_source_boxes_lists, validate_layout=False,
    )
    if d["list1_fold"] is True:
        raise _fold_unsupported(
            "list1_fold=True is not supported for batched plain List 1 evaluation"
        )
    orbit_dev, plan = _get_or_build_loopy_plan(queue, d, int(wrangler.potential_kind))
    return execute_list1_loopy_batch(
        wrangler=wrangler, queue=queue, orbit_data=d["orbit_data"], orbit_dev=orbit_dev, plan=plan,
        mode_coefs_batch=mode_coefs_batch, out_pot_batch=out_pot_batch,
        transform=d["list1_transform"], accumulate=accumulate, rhs_axis=rhs_axis,
    )
