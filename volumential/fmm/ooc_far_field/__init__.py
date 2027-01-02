# SPDX-License-Identifier: MIT
"""3-pass out-of-core FMM engine and ``100B-1T`` DOF ``int64`` stack."""

from __future__ import annotations

import contextlib

from volumential._runtime.out_of_core import (
    INT32_MAX as INT32_MAX,
    ChunkLocalCSR as ChunkLocalCSR,
    HaloLRUCache as HaloLRUCache,
    normalize_csr_col_idx as normalize_csr_col_idx,
    normalize_csr_row_ptr_i64 as normalize_csr_row_ptr_i64,
    remap_chunk_csr_to_local_i32 as remap_chunk_csr_to_local_i32,
    resolve_vram_budget_bytes as resolve_vram_budget_bytes,
    select_col_idx_dtype as select_col_idx_dtype,
)
from volumential._runtime.traversal import morton_superbox_leaf_range_i64
from volumential.fmm.ooc_far_field._engine import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    ArrayOutputSink,
    ArraySourceProvider,
    HierarchicalOOCFMMEngine,
    HierarchicalOOCPlan,
    HierarchicalOOCTelemetry,
    MemmapOutputSink,
    MemmapSourceProvider,
    OOCBackend,
    ProceduralSourceProvider,
    ReducingOutputSink,
    StorageMode,
    StreamingOutputSink,
    StreamingSourceProvider,
    _current_rss_bytes as _current_rss_bytes,
    _halo_coords_at_level as _halo_coords_at_level,
    _level_coords_in_superbox as _level_coords_in_superbox,
    _morton_ordered_rect_grid as _morton_ordered_rect_grid,
    _peak_rss_bytes as _peak_rss_bytes,
    _rect_halo_coords_at_level as _rect_halo_coords_at_level,
    _rect_subroots_for_brick as _rect_subroots_for_brick,
    decode_morton_level_i64,
    encode_morton_level_i64,
    extract_uniform_list1_table_matrices,
    mesh_tree_to_morton_leaf_slabs,
    morton_leaf_slabs_to_tree_order,
    plan_hierarchical_ooc_fmm,
)
from volumential.fmm.ooc_far_field._operators import (
    EngineKind,
    _build_brick_list2_cone_csrs as _build_brick_list2_cone_csrs,
    _ConeCSRChunk as _ConeCSRChunk,
    _event_elapsed_ms_ooc as _event_elapsed_ms_ooc,
    _HierarchicalLevelOperators as _HierarchicalLevelOperators,
    _walsh_hadamard_signs as _walsh_hadamard_signs,
    measure_opencl_m2l_ring_overlap,
)


__all__ = [
    "INT32_MAX", "MAX_MORTON_LEVEL_2D", "MAX_MORTON_LEVEL_3D",
    "ArrayOutputSink", "ArraySourceProvider", "ChunkLocalCSR", "EngineKind",
    "HaloLRUCache", "HierarchicalOOCFMMEngine", "HierarchicalOOCPlan",
    "HierarchicalOOCTelemetry", "MemmapOutputSink", "MemmapSourceProvider",
    "OOCBackend", "ProceduralSourceProvider", "ReducingOutputSink",
    "StorageMode", "StreamingOutputSink", "StreamingSourceProvider",
    "decode_morton_level_i64", "encode_morton_level_i64",
    "extract_uniform_list1_table_matrices", "measure_opencl_m2l_ring_overlap",
    "mesh_tree_to_morton_leaf_slabs", "morton_leaf_slabs_to_tree_order",
    "morton_superbox_leaf_range_i64", "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64", "plan_hierarchical_ooc_fmm",
    "remap_chunk_csr_to_local_i32", "resolve_vram_budget_bytes",
    "select_col_idx_dtype",
]
for _n in __all__:
    if (_o := globals().get(_n)) is not None and getattr(
        _o, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
