# SPDX-License-Identifier: MIT
"""Layer-0 out-of-core Morton subtree streaming engine.

Bridges ``loopty.out_of_core`` (3-queue triple-buffered ring engine) with
``volumential._runtime.traversal`` (``extract_subtree_halos`` and
``SubtreeHaloSpec``) so a single GPU can evaluate arbitrarily large
(``2B-4B+`` DOF) 2D/3D volume FMM problems under a strict ``max_vram_bytes``
budget while overlapping PCIe transfers with device compute:

    H2D (``q_h2d``)  ||  Compute (``q_compute``)  ||  D2H (``q_d2h``)

This module lives in Layer 0 (``volumential._runtime``) with zero top-level
imports of ``boxtree``, ``sumpy``, ``pytential``, ``dmk``, ``pde_conforming``,
or ``loopy``. When the installed ``loopty`` package provides
``loopty.out_of_core``, ``OutOfCoreSubtreeDriver`` delegates ring execution to
it; otherwise it falls back seamlessly to a built-in 3-queue PyOpenCL
event-chained triple-buffered ring (and deterministic host ring on CPU).
"""

from __future__ import annotations

import contextlib

from volumential._runtime.out_of_core._allocator import (
    RingSlot,
    StreamRunStats,
    TrackedDeviceAllocator,
    _compute_effective_gbs as _compute_effective_gbs,
    _compute_runtime_overlap as _compute_runtime_overlap,
    _event_elapsed_ms as _event_elapsed_ms,
    _try_import_loopty_ooc as _try_import_loopty_ooc,
)
from volumential._runtime.out_of_core._config import (
    _DISCRETE_GPU_DEFAULT_L2_BYTES as _DISCRETE_GPU_DEFAULT_L2_BYTES,
    _DISCRETE_GPU_MAX_TARGET_CHUNKS as _DISCRETE_GPU_MAX_TARGET_CHUNKS,
    _DISCRETE_GPU_MIN_CHUNK_BOXES as _DISCRETE_GPU_MIN_CHUNK_BOXES,
    _DISCRETE_GPU_MIN_CHUNK_BYTES as _DISCRETE_GPU_MIN_CHUNK_BYTES,
    _DISCRETE_GPU_MIN_TARGET_CHUNKS as _DISCRETE_GPU_MIN_TARGET_CHUNKS,
    _DISCRETE_GPU_MIN_WORKING_SET_BYTES as _DISCRETE_GPU_MIN_WORKING_SET_BYTES,
    _PRECISION_TO_DTYPE as _PRECISION_TO_DTYPE,
    _VALID_HALO_SCOPES as _VALID_HALO_SCOPES,
    HaloScope,
    SubtreeStreamConfig,
    SyntheticTreeGeometry,
    VRAMBudgetExceeded,
    VRAMBudgetExceededError,
    _choose_initial_chunk_boxes as _choose_initial_chunk_boxes,
    _device_l2_cache_bytes as _device_l2_cache_bytes,
    _device_max_mem_alloc_bytes as _device_max_mem_alloc_bytes,
    _is_cpu_opencl_device as _is_cpu_opencl_device,
    _is_discrete_gpu_device as _is_discrete_gpu_device,
    _require_int as _require_int,
    _resolve_opencl_device as _resolve_opencl_device,
)
from volumential._runtime.out_of_core._csr_remap import (
    INT32_MAX,
    ChunkLocalCSR,
    normalize_csr_col_idx,
    normalize_csr_row_ptr_i64,
    remap_chunk_csr_to_local_i32,
    select_col_idx_dtype,
)
from volumential._runtime.out_of_core._driver import OutOfCoreSubtreeDriver
from volumential._runtime.out_of_core._list1_stream import (
    _GLOBAL_PLAN_LRU as _GLOBAL_PLAN_LRU,
    _GLOBAL_STREAM_LRU as _GLOBAL_STREAM_LRU,
    _MAX_GLOBAL_STREAM_CACHE as _MAX_GLOBAL_STREAM_CACHE,
    _MAX_PER_GEOM_STREAM_CACHE as _MAX_PER_GEOM_STREAM_CACHE,
    _STREAM_CACHE_LOCK as _STREAM_CACHE_LOCK,
    List1ChunkContext,
    _build_chunk_list1_contexts as _build_chunk_list1_contexts,
    _CachedList1Bundle as _CachedList1Bundle,
    _count_positional_params as _count_positional_params,
    _driver_matches_queue as _driver_matches_queue,
    _get_geom_cache as _get_geom_cache,
    _get_or_build_list1_bundle as _get_or_build_list1_bundle,
    _get_or_build_plan_driver as _get_or_build_plan_driver,
    _get_or_build_plan_list1_contexts as _get_or_build_plan_list1_contexts,
    _queue_cache_token as _queue_cache_token,
    clear_stream_cache,
    stream_list1_out_of_core,
)
from volumential._runtime.out_of_core._planner import (
    StreamMemoryReport,
    SubtreeChunkPlan,
    SubtreeChunkSpec,
    _analytic_morton_halo_boxes as _analytic_morton_halo_boxes,
    _estimate_overlap_efficiency as _estimate_overlap_efficiency,
    _finalize_chunk_plan as _finalize_chunk_plan,
    _leaf_chunks_to_box_ranges as _leaf_chunks_to_box_ranges,
    _morton_brick_sides as _morton_brick_sides,
    _plan_synthetic_stream as _plan_synthetic_stream,
    _prepare_stream_budget as _prepare_stream_budget,
    _select_halo_array as _select_halo_array,
    _shrink_chunk_candidate as _shrink_chunk_candidate,
    plan_subtree_stream,
)
from volumential._runtime.out_of_core._staging import (
    _allocate_output_array as _allocate_output_array,
    _allocate_ring_slots as _allocate_ring_slots,
    _box_ids_to_array_selector as _box_ids_to_array_selector,
    _commit_to_output as _commit_to_output,
    _fill_staging_view as _fill_staging_view,
    _gather_host_contiguous as _gather_host_contiguous,
    _LooptyRunnerAdapter as _LooptyRunnerAdapter,
    _make_run_stats as _make_run_stats,
    _release_pinned_cleanup_list as _release_pinned_cleanup_list,
    _unmap_pinned_array as _unmap_pinned_array,
)


__all__ = [
    "INT32_MAX",
    "ChunkLocalCSR",
    "HaloScope",
    "List1ChunkContext",
    "OutOfCoreSubtreeDriver",
    "RingSlot",
    "StreamMemoryReport",
    "StreamRunStats",
    "SubtreeChunkPlan",
    "SubtreeChunkSpec",
    "SubtreeStreamConfig",
    "SyntheticTreeGeometry",
    "TrackedDeviceAllocator",
    "VRAMBudgetExceeded",
    "VRAMBudgetExceededError",
    "clear_stream_cache",
    "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64",
    "plan_subtree_stream",
    "remap_chunk_csr_to_local_i32",
    "select_col_idx_dtype",
    "stream_list1_out_of_core",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
