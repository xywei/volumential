# SPDX-License-Identifier: MIT
"""Fully device-resident 4-stage FMM tree construction and traversal (Layer 0).

Implements all four stages of device-resident FMM tree construction and
zero-CSR interaction-list traversal using verified, zero-refuted :mod:`loopty`
``@kernel`` definitions executing on both Native-C AVX-512 OpenMP CPUs
(``backend="loopty-c"``) and OpenCL GPUs/CPUs (``backend="opencl"``):

1. **Stage 1 — Device Tree Build** (:class:`DeviceTreeBuilder`,
   :func:`build_device_tree`): 64-bit Morton encoding, multi-pass 8-bit
   parallel radix sort (histogram -> device Blelloch exclusive scan -> scatter),
   Karras (2012) :math:`O(N)` parallel binary radix tree with duplicate-key
   index tie-breaker, and level-compressed 2D quadtree / 3D octree compaction
   with ``int64`` particle ranges ``box_starts`` / ``box_ends``.
2. **Stage 2 — Direct Colleague Neighbor Table** (:class:`ColleagueTable`,
   :func:`build_colleague_table`): Top-down level-by-level Loopty ``@kernel``
   building ``colleagues[box, 0..3^d-1]`` directly from
   ``colleagues[parent(box), :]`` via a static ``(2^d, 3^d)`` parent-colleague
   and child-octant lookup table (``36 B/box`` in 2D, ``108 B/box`` in 3D, zero
   hash probing, zero CSR pair buffers), plus direct List-1/2/3/4 queries.
3. **Stage 3 — 32-Lane Cooperative Fused Dual-Tree Walk**
   (:class:`DeviceCooperativeDualTree`, :func:`cooperative_dual_tree_eval`):
   1 cooperative 32-lane group per target leaf box walking a bounded
   ``< 1 KiB`` local/L1 stack (``top <= 7 * L_max + 1``), testing up to 32
   candidate source boxes in parallel via the multipole acceptance criterion
   (MAC) with portable 32-lane ballot compaction, and firing fused exact direct
   P2P and high-order multipole M2P directly for deeply unbalanced non-2:1
   clustered clouds (``max_level_jump >= 4``) at ``< 1e-12`` accuracy.
4. **Stage 4 — Unified Hybrid ``"auto"`` Dispatcher & OOC Brick Entry Points**
   (:func:`build_device_traversal_plan`, :func:`extract_brick_local_traversal`):
   Routes uniform / 2:1-balanced trees to Stage 1 + Stage 2
   (``"colleague"``) and deeply unbalanced non-2:1 clustered trees
   (``max_level_jump >= 2``) to Stage 1 + Stage 3
   (``"cooperative_dual_tree"``), exposing brick-local entry points compatible
   with out-of-core streaming.

This module sits strictly at Layer 0 (:mod:`volumential._runtime`) with zero
imports of ``boxtree``, ``sumpy``, ``pytential``, ``loopy``, or higher layers.
"""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

from volumential._runtime.device_traversal._backend import (
    _C_WALK_LEAF_BATCH as _C_WALK_LEAF_BATCH,
    _COOP_LANES as _COOP_LANES,
    _COOP_STACK_CAP as _COOP_STACK_CAP,
    _HAS_LOOPTY_CLZ64 as _HAS_LOOPTY_CLZ64,
    _HAS_LOOPTY_EXCLUSIVE_SCAN as _HAS_LOOPTY_EXCLUSIVE_SCAN,
    _HAS_LOOPTY_SUBGROUP_BALLOT as _HAS_LOOPTY_SUBGROUP_BALLOT,
    _MAX_LEVEL_2D as _MAX_LEVEL_2D,
    _MAX_LEVEL_3D as _MAX_LEVEL_3D,
    _MORTON_BITS_2D as _MORTON_BITS_2D,
    _MORTON_BITS_3D as _MORTON_BITS_3D,
    _RADIX_BINS as _RADIX_BINS,
    _RADIX_BITS as _RADIX_BITS,
    _RADIX_BLOCK_SIZE_CPU as _RADIX_BLOCK_SIZE_CPU,
    _RADIX_BLOCK_SIZE_GPU as _RADIX_BLOCK_SIZE_GPU,
    _SCAN_BLOCK_SIZE as _SCAN_BLOCK_SIZE,
    DeviceBackend,
    DeviceTraversalMode,
    ResolvedDeviceBackend,
    _clz64_portable as _clz64_portable,
    _colleague_list1_case_lut as _colleague_list1_case_lut,
    _colleague_list2_lut as _colleague_list2_lut,
    _colleague_list34_luts as _colleague_list34_luts,
    _colleague_lut as _colleague_lut,
    _reject_out_of_order_queue as _reject_out_of_order_queue,
    detect_device_primitives,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._colleague import (
    _USE_TABLE_QUEUE as _USE_TABLE_QUEUE,
    ColleagueTable,
    _extract_tree_arrays as _extract_tree_arrays,
    build_colleague_table,
)
from volumential._runtime.device_traversal._cooperative import (
    CooperativeEvalResult,
    DeviceCooperativeDualTree,
    _build_multipoles_2d_laurent as _build_multipoles_2d_laurent,
    _build_multipoles_3d_solid_harmonics as _build_multipoles_3d_solid_harmonics,
    _eval_3d_m2p_np as _eval_3d_m2p_np,
    _pack_children_from_tree as _pack_children_from_tree,
    _precompute_2d_m2m_matrices as _precompute_2d_m2m_matrices,
    _precompute_3d_m2m_shift_harmonics as _precompute_3d_m2m_shift_harmonics,
    cooperative_dual_tree_eval,
)
from volumential._runtime.device_traversal._dispatch import (
    BrickLocalTraversal,
    _check_tree_balance_fast as _check_tree_balance_fast,
    build_device_traversal_plan,
    extract_brick_local_traversal,
)
from volumential._runtime.device_traversal._kernels_stage1 import (
    _dilate_2d_29bit as _dilate_2d_29bit,
    _dilate_3d_20bit as _dilate_3d_20bit,
    _karras_delta_expr as _karras_delta_expr,
    blelloch_add_offsets_i32_kernel,
    blelloch_scan_blocks_i32_kernel,
    device_morton_encode_2d_kernel,
    device_morton_encode_3d_kernel,
    dim_d as dim_d,
    emit_cnt_d as emit_cnt_d,
    iota_i32_kernel,
    karras_count_octree_boxes_kernel,
    karras_emit_octree_boxes_kernel,
    karras_radix_tree_kernel,
    karras_resolve_oct_rep_kernel,
    karras_scatter_parents_side_kernel,
    n_batch_d as n_batch_d,
    n_bins_d as n_bins_d,
    n_blocks_d as n_blocks_d,
    n_boxes_d as n_boxes_d,
    n_ch_d as n_ch_d,
    n_coeff_d as n_coeff_d,
    n_col_d as n_col_d,
    n_int_d as n_int_d,
    n_leaves_d as n_leaves_d,
    n_lev_boxes_d as n_lev_boxes_d,
    n_lev_d as n_lev_d,
    n_nodes_d as n_nodes_d,
    n_pts_d as n_pts_d,
    n_query_d as n_query_d,
    n_slots_d as n_slots_d,
    octree_gather_and_geom_kernel,
    octree_link_parents_kernel,
    radix_apply_scatter_kernel,
    radix_compute_pos_8bit_kernel,
    radix_histogram_8bit_kernel,
    reorder_points_kernel,
    scatter_children_unique_kernel,
    stack_cap_d as stack_cap_d,
)
from volumential._runtime.device_traversal._kernels_stage23 import (
    colleague_build_level_kernel,
    colleague_list1_case_kernel,
    colleague_list2_query_kernel,
    coop_ballot_mac_step_kernel,
    fused_m2p_laplace_2d_kernel,
    fused_m2p_laplace_3d_kernel,
    fused_p2p_laplace_2d_kernel,
    fused_p2p_laplace_3d_kernel,
)
from volumential._runtime.device_traversal._primitives import (
    _device_exclusive_scan_c as _device_exclusive_scan_c,
    _device_exclusive_scan_ocl_buf as _device_exclusive_scan_ocl_buf,
    _device_radix_sort_c as _device_radix_sort_c,
    _device_radix_sort_ocl_bufs as _device_radix_sort_ocl_bufs,
    device_exclusive_scan,
    device_radix_sort_pairs,
)
from volumential._runtime.device_traversal._schedules import (
    _OCL_PROG_CACHE as _OCL_PROG_CACHE,
    _OCL_SCALAR_CTYPE as _OCL_SCALAR_CTYPE,
    _colleague_l1_case_c as _colleague_l1_case_c,
    _colleague_l1_case_ocl as _colleague_l1_case_ocl,
    _colleague_l2_c as _colleague_l2_c,
    _colleague_l2_ocl as _colleague_l2_ocl,
    _colleague_level_c as _colleague_level_c,
    _colleague_level_ocl as _colleague_level_ocl,
    _compile_ocl_schedule as _compile_ocl_schedule,
    _coop_ballot_step_c as _coop_ballot_step_c,
    _coop_ballot_step_ocl as _coop_ballot_step_ocl,
    _extract_ocl_buffer as _extract_ocl_buffer,
    _fused_m2p_2d_c as _fused_m2p_2d_c,
    _fused_m2p_2d_ocl as _fused_m2p_2d_ocl,
    _fused_m2p_3d_c as _fused_m2p_3d_c,
    _fused_m2p_3d_ocl as _fused_m2p_3d_ocl,
    _fused_p2p_2d_c as _fused_p2p_2d_c,
    _fused_p2p_2d_ocl as _fused_p2p_2d_ocl,
    _fused_p2p_3d_c as _fused_p2p_3d_c,
    _fused_p2p_3d_ocl as _fused_p2p_3d_ocl,
    _iota_c as _iota_c,
    _iota_ocl as _iota_ocl,
    _karras_c as _karras_c,
    _karras_count_c as _karras_count_c,
    _karras_count_ocl as _karras_count_ocl,
    _karras_emit_c as _karras_emit_c,
    _karras_emit_ocl as _karras_emit_ocl,
    _karras_ocl as _karras_ocl,
    _karras_parents_c as _karras_parents_c,
    _karras_parents_ocl as _karras_parents_ocl,
    _karras_rep_c as _karras_rep_c,
    _karras_rep_ocl as _karras_rep_ocl,
    _launch_ocl_schedule as _launch_ocl_schedule,
    _make_1d_c_kernel as _make_1d_c_kernel,
    _make_1d_ocl_sched as _make_1d_ocl_sched,
    _morton_2d_c as _morton_2d_c,
    _morton_2d_ocl as _morton_2d_ocl,
    _morton_3d_c as _morton_3d_c,
    _morton_3d_ocl as _morton_3d_ocl,
    _octree_gather_c as _octree_gather_c,
    _octree_gather_ocl as _octree_gather_ocl,
    _octree_link_c as _octree_link_c,
    _octree_link_ocl as _octree_link_ocl,
    _parse_ocl_kernel_sig as _parse_ocl_kernel_sig,
    _radix_hist_c as _radix_hist_c,
    _radix_hist_ocl as _radix_hist_ocl,
    _radix_pos_c as _radix_pos_c,
    _radix_pos_ocl as _radix_pos_ocl,
    _radix_scatter_c as _radix_scatter_c,
    _radix_scatter_ocl as _radix_scatter_ocl,
    _reorder_pts_c as _reorder_pts_c,
    _reorder_pts_ocl as _reorder_pts_ocl,
    _resolve_ocl_sizes as _resolve_ocl_sizes,
    _scan_add_c as _scan_add_c,
    _scan_add_ocl as _scan_add_ocl,
    _scan_blocks_c as _scan_blocks_c,
    _scan_blocks_ocl as _scan_blocks_ocl,
    _scatter_ch_c as _scatter_ch_c,
    _scatter_ch_ocl as _scatter_ch_ocl,
)
from volumential._runtime.device_traversal._tree import (
    DeviceTree,
    DeviceTreeBuilder,
    _build_single_box_tree as _build_single_box_tree,
    _compute_bounding_box as _compute_bounding_box,
    _compute_level_starts as _compute_level_starts,
    _karras_radix_tree_numpy as _karras_radix_tree_numpy,
    _normalize_points as _normalize_points,
    build_device_tree,
)
from volumential._runtime.schedule import nat_size_handle as nat_size_handle


__all__ = [
    "BrickLocalTraversal",
    "ColleagueTable",
    "CooperativeEvalResult",
    "DeviceBackend",
    "DeviceCooperativeDualTree",
    "DeviceTraversalMode",
    "DeviceTree",
    "DeviceTreeBuilder",
    "ResolvedDeviceBackend",
    "blelloch_add_offsets_i32_kernel",
    "blelloch_scan_blocks_i32_kernel",
    "build_colleague_table",
    "build_device_traversal_plan",
    "build_device_tree",
    "colleague_build_level_kernel",
    "colleague_list1_case_kernel",
    "colleague_list2_query_kernel",
    "coop_ballot_mac_step_kernel",
    "cooperative_dual_tree_eval",
    "detect_device_primitives",
    "device_exclusive_scan",
    "device_morton_encode_2d_kernel",
    "device_morton_encode_3d_kernel",
    "device_radix_sort_pairs",
    "extract_brick_local_traversal",
    "fused_m2p_laplace_2d_kernel",
    "fused_m2p_laplace_3d_kernel",
    "fused_p2p_laplace_2d_kernel",
    "fused_p2p_laplace_3d_kernel",
    "iota_i32_kernel",
    "karras_count_octree_boxes_kernel",
    "karras_emit_octree_boxes_kernel",
    "karras_radix_tree_kernel",
    "karras_resolve_oct_rep_kernel",
    "karras_scatter_parents_side_kernel",
    "octree_gather_and_geom_kernel",
    "octree_link_parents_kernel",
    "radix_apply_scatter_kernel",
    "radix_compute_pos_8bit_kernel",
    "radix_histogram_8bit_kernel",
    "reorder_points_kernel",
    "resolve_device_backend",
    "scatter_children_unique_kernel",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
