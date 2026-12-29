# SPDX-License-Identifier: MIT
"""Full end-to-end 3-pass out-of-core FMM engine and ``100B-1T`` DOF ``int64`` stack.

Implements a strictly constant-VRAM, constant-Host-RAM 3-pass hierarchical
Morton-subtree streaming FMM engine (:class:`HierarchicalOOCFMMEngine`) that
evaluates all FMM stages (``P2M``, ``M2M``, ``M2L``, ``L2L``, ``L2P``, and
optional near-field ``List 1``) with exact FP64 parity (``< 1e-13`` relative
L2 difference) against in-core full-tree
:class:`~volumential.fmm.exp_m2l.ExpM2LFarFieldEngine` and
:class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine` solves,
while scaling seamlessly to
``100B``--``1T`` DOFs via 64-bit ``int64`` global indexing and chunk-local
``int32`` kernel remapping.

Key architectural components
----------------------------
1. **Cut-level decomposition & automatic planner**
   (:func:`plan_hierarchical_ooc_fmm`, :class:`HierarchicalOOCPlan`):
   Splits a depth-:math:`L` uniform :math:`2^d`-tree at cut level
   :math:`L_{\\text{cut}}` into :math:`(2^d)^{L_{\\text{cut}}}` disjoint
   Morton super-boxes, keeping the coarse tree (levels ``0 .. L_cut``) under a
   strict host RAM cap and streaming fine subtrees (levels ``L_cut + 1 .. L``)
   through a fixed-VRAM triple-buffered ring (``H2D || Compute || D2H``).

2. **3-Pass exact streaming execution** (:class:`HierarchicalOOCFMMEngine`):

   - **Pass 1 (Upward Subtree Stream)**: Streams Morton super-boxes through
     ``P2M`` + subtree ``M2M`` (:math:`L \\to L_{\\text{cut}}`), writing
     level-:math:`L_{\\text{cut}}` multipoles into the tiny resident coarse
     tree and either persisting fine multipole slabs to disk ``np.memmap``
     (``storage_mode="memmap"``) or discarding them for zero-disk collar
     recomputation (``storage_mode="recompute_collar"``).
   - **Pass 2 (In-Core Coarse Solve)**: Runs exact in-core ``M2M``, ``M2L``
     (``ExpM2L`` or ``TaylorM2L``), and ``L2L`` across levels
     ``0 .. L_cut``.
   - **Pass 3 (Downward + Fine M2L + List-1 + L2P Stream)**: Streams each
     target super-box with its exact List-2 collar (3-box fine halo;
     ``±1`` super-box collar at :math:`L_{\\text{cut}} + 1`, covering 100% of
     all List-1 and List-2 interactions), fusing ``L2L`` + fine ``M2L`` +
     optional ``List 1`` + ``L2P`` and streaming potentials out via
     :class:`StreamingOutputSink`.

3. **64-bit ``int64`` Morton & CSR index-width architecture**:

   - :func:`encode_morton_level_i64` / :func:`decode_morton_level_i64`
     supporting ``L <= 21`` in 3D and ``L <= 31`` in 2D in signed ``int64``.
   - ``normalize_csr_row_ptr_i64`` (always ``int64``),
     ``select_col_idx_dtype`` (polymorphic ``int32``/``int64``), and
     ``remap_chunk_csr_to_local_i32`` with explicit ``OverflowError``
     guards so every streaming kernel executes in compact ``int32`` with zero
     overflow even at ``1T`` DOFs.
"""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

from volumential._runtime.out_of_core import (
    INT32_MAX as INT32_MAX,
    ChunkLocalCSR as ChunkLocalCSR,
    normalize_csr_col_idx as normalize_csr_col_idx,
    normalize_csr_row_ptr_i64 as normalize_csr_row_ptr_i64,
    remap_chunk_csr_to_local_i32 as remap_chunk_csr_to_local_i32,
    select_col_idx_dtype as select_col_idx_dtype,
)
from volumential.fmm.ooc_far_field._engine import (
    HierarchicalOOCFMMEngine,
    HierarchicalOOCTelemetry,
    _halo_coords_at_level as _halo_coords_at_level,
    _level_coords_in_superbox as _level_coords_in_superbox,
    _morton_ordered_rect_grid as _morton_ordered_rect_grid,
    _rect_halo_coords_at_level as _rect_halo_coords_at_level,
    _rect_subroots_for_brick as _rect_subroots_for_brick,
)
from volumential.fmm.ooc_far_field._morton import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    EngineKind,
    OOCBackend,
    StorageMode,
    _current_rss_bytes as _current_rss_bytes,
    _morton_compact_lut_u64 as _morton_compact_lut_u64,
    _morton_dilate_lut_u64 as _morton_dilate_lut_u64,
    _peak_rss_bytes as _peak_rss_bytes,
    decode_morton_level_i64,
    encode_morton_level_i64,
    morton_superbox_leaf_range_i64,
)
from volumential.fmm.ooc_far_field._opencl_ring import (
    _event_elapsed_ms_ooc as _event_elapsed_ms_ooc,
    measure_opencl_m2l_ring_overlap,
)
from volumential.fmm.ooc_far_field._operators import (
    _build_brick_list2_cone_csrs as _build_brick_list2_cone_csrs,
    _ConeCSRChunk as _ConeCSRChunk,
    _HierarchicalLevelOperators as _HierarchicalLevelOperators,
    _walsh_hadamard_signs as _walsh_hadamard_signs,
)
from volumential.fmm.ooc_far_field._planner import (
    HaloLRUCache,
    HierarchicalOOCPlan,
    _brick_halo_boxes as _brick_halo_boxes,
    _enumerate_rectangular_brick_shapes as _enumerate_rectangular_brick_shapes,
    _evaluate_ooc_candidate as _evaluate_ooc_candidate,
    _n_modes_for_order as _n_modes_for_order,
    _rect_brick_halo_boxes as _rect_brick_halo_boxes,
    _uniform_tree_total_boxes as _uniform_tree_total_boxes,
    _validate_brick_shape as _validate_brick_shape,
    plan_hierarchical_ooc_fmm,
    resolve_vram_budget_bytes,
)
from volumential.fmm.ooc_far_field._streaming import (
    ArrayOutputSink,
    ArraySourceProvider,
    MemmapOutputSink,
    MemmapSourceProvider,
    ProceduralSourceProvider,
    ReducingOutputSink,
    StreamingOutputSink,
    StreamingSourceProvider,
    extract_uniform_list1_table_matrices,
    mesh_tree_to_morton_leaf_slabs,
    morton_leaf_slabs_to_tree_order,
)


__all__ = [
    "INT32_MAX",
    "MAX_MORTON_LEVEL_2D",
    "MAX_MORTON_LEVEL_3D",
    "ArrayOutputSink",
    "ArraySourceProvider",
    "ChunkLocalCSR",
    "EngineKind",
    "HaloLRUCache",
    "HierarchicalOOCFMMEngine",
    "HierarchicalOOCPlan",
    "HierarchicalOOCTelemetry",
    "MemmapOutputSink",
    "MemmapSourceProvider",
    "OOCBackend",
    "ProceduralSourceProvider",
    "ReducingOutputSink",
    "StorageMode",
    "StreamingOutputSink",
    "StreamingSourceProvider",
    "decode_morton_level_i64",
    "encode_morton_level_i64",
    "extract_uniform_list1_table_matrices",
    "measure_opencl_m2l_ring_overlap",
    "mesh_tree_to_morton_leaf_slabs",
    "morton_leaf_slabs_to_tree_order",
    "morton_superbox_leaf_range_i64",
    "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64",
    "plan_hierarchical_ooc_fmm",
    "remap_chunk_csr_to_local_i32",
    "resolve_vram_budget_bytes",
    "select_col_idx_dtype",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
