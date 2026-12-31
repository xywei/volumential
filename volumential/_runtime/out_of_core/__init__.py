# SPDX-License-Identifier: MIT
"""Layer-0 out-of-core Morton subtree streaming engine and shared primitives."""

from __future__ import annotations

import contextlib

from volumential._runtime.out_of_core._config import (
    HaloScope,
    SubtreeStreamConfig,
    SyntheticTreeGeometry,
    VRAMBudgetExceeded,
    VRAMBudgetExceededError,
    resolve_vram_budget_bytes,
)
from volumential._runtime.out_of_core._list1_stream import (
    List1ChunkContext,
    _build_chunk_list1_contexts as _build_chunk_list1_contexts,
    clear_stream_cache,
    stream_list1_out_of_core,
)
from volumential._runtime.out_of_core._planner import (
    INT32_MAX,
    ChunkLocalCSR,
    HaloLRUCache,
    OutOfCoreSubtreeDriver,
    RingSlot,
    StreamMemoryReport,
    StreamRunStats,
    SubtreeChunkPlan,
    SubtreeChunkSpec,
    TrackedDeviceAllocator,
    _allocate_output_array as _allocate_output_array,
    _box_ids_to_array_selector as _box_ids_to_array_selector,
    _event_elapsed_ms as _event_elapsed_ms,
    _try_import_loopty_ooc as _try_import_loopty_ooc,
    create_three_opencl_queues,
    normalize_csr_col_idx,
    normalize_csr_row_ptr_i64,
    open_memmap_slab,
    plan_subtree_stream,
    remap_chunk_csr_to_local_i32,
    select_col_idx_dtype,
)


__all__ = [
    "INT32_MAX", "ChunkLocalCSR", "HaloLRUCache", "HaloScope",
    "List1ChunkContext", "OutOfCoreSubtreeDriver", "RingSlot",
    "StreamMemoryReport", "StreamRunStats", "SubtreeChunkPlan",
    "SubtreeChunkSpec", "SubtreeStreamConfig", "SyntheticTreeGeometry",
    "TrackedDeviceAllocator", "VRAMBudgetExceeded", "VRAMBudgetExceededError",
    "clear_stream_cache", "create_three_opencl_queues", "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64", "open_memmap_slab", "plan_subtree_stream",
    "remap_chunk_csr_to_local_i32", "resolve_vram_budget_bytes",
    "select_col_idx_dtype", "stream_list1_out_of_core",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
