# SPDX-License-Identifier: MIT
"""Decoupled, multi-mode native FMM tree traversal (Layer 0 runtime module).

Provides a zero-``boxtree`` native traversal stack supporting and blending
three CPU/GPU interaction-list strategies under one unified API:

1. ``"implicit_morton"``: Compact open-addressing Morton hash table with
   on-the-fly :math:`O(1)` List-1/List-2/List-3/List-4 queries and a
   per-case active-pair compactor (one stencil case at a time, avoiding
   whole-tree CSR storage).
2. ``"dual_tree"``: Zero-CSR top-down level-synchronous dual-tree traversal
   (Bonsai / jzfmm style) that handles arbitrary deeply unbalanced non-2:1
   adaptive trees (``max_level_jump >= 2``).
3. ``"explicit_csr"``: Dense case-grouped CSR built directly from the native
   Morton hash table (or dual-tree traversal when non-2:1) for small
   multi-RHS / iterative workloads without ``boxtree.FMMTraversalBuilder``.
4. ``"auto"``: Automatic mode selection and blending based on tree balance,
   box count, multi-RHS reuse hint, and VRAM budget, paired with out-of-core
   Morton subtree halo extraction.
"""

from __future__ import annotations

import contextlib

from volumential._runtime.traversal._builder import (
    _EXPLICIT_CSR_MAX_BOXES as _EXPLICIT_CSR_MAX_BOXES,
    _EXPLICIT_CSR_SOFT_CAP_BYTES as _EXPLICIT_CSR_SOFT_CAP_BYTES,
    _estimate_traversal_mode_costs as _estimate_traversal_mode_costs,
    _tree_topology_metrics as _tree_topology_metrics,
    build_traversal_plan,
    extract_subtree_halos,
)
from volumential._runtime.traversal._constants import (
    _LEVEL_MULTIPLIER as _LEVEL_MULTIPLIER,
    _MAX_LEVEL_2D as _MAX_LEVEL_2D,
    _MAX_LEVEL_3D as _MAX_LEVEL_3D,
    _POW2_DIFF_LEN as _POW2_DIFF_LEN,
    _POW2_DIFF_OFFSET as _POW2_DIFF_OFFSET,
    _POW2_TABLE_LEN as _POW2_TABLE_LEN,
    ResolvedTraversalMode,
    TraversalMode,
    _check_dim as _check_dim,
    _div_mod_luts as _div_mod_luts,
    _encode_morton_np as _encode_morton_np,
    _hash_key_np as _hash_key_np,
    _list2_offset_table as _list2_offset_table,
    _list3_fine_offsets as _list3_fine_offsets,
    _list4_parent_offsets as _list4_parent_offsets,
    _morton_dilation_lut as _morton_dilation_lut,
    _pow2_diff_table as _pow2_diff_table,
    _pow2_table as _pow2_table,
    list1_case_specs_for_dim,
)
from volumential._runtime.traversal._dtt import (
    CaseInteractionPairs,
    ExplicitCSRLists,
    SubtreeHaloSpec,
    TraversalMemoryReport,
    _classify_diff_level_pairs as _classify_diff_level_pairs,
    _csr_to_pairs as _csr_to_pairs,
    _empty_case_pairs as _empty_case_pairs,
    _empty_pair_arrays as _empty_pair_arrays,
    _normalize_chunks as _normalize_chunks,
    _pairs_to_csr as _pairs_to_csr,
    _run_dual_tree_traversal as _run_dual_tree_traversal,
)
from volumential._runtime.traversal._geometry import (
    NativeTreeGeometry,
    _morton_sorted_level_centers as _morton_sorted_level_centers,
    _normalize_origin as _normalize_origin,
    build_adaptive_tree_geometry,
    build_uniform_tree_geometry,
)
from volumential._runtime.traversal._halos import (
    _ALL_HALO_SCOPE_NAMES as _ALL_HALO_SCOPE_NAMES,
    _csr_slice_sources as _csr_slice_sources,
    _extract_disjoint_halos_from_pairs as _extract_disjoint_halos_from_pairs,
)
from volumential._runtime.traversal._kernels import (
    _compact_case_pairs_schedule as _compact_case_pairs_schedule,
    _diff_level_gap_expr as _diff_level_gap_expr,
    _dtt_action_schedule as _dtt_action_schedule,
    _dtt_expand_pairs_schedule as _dtt_expand_pairs_schedule,
    _dtt_gap_schedule as _dtt_gap_schedule,
    _encode_in_bounds_2d as _encode_in_bounds_2d,
    _encode_in_bounds_3d as _encode_in_bounds_3d,
    _make_1d_schedule_fn as _make_1d_schedule_fn,
    _make_2d_schedule_fn as _make_2d_schedule_fn,
    _morton_dilate_2d_expr as _morton_dilate_2d_expr,
    _morton_dilate_3d_expr as _morton_dilate_3d_expr,
    _morton_encode_2d_schedule as _morton_encode_2d_schedule,
    _morton_encode_3d_schedule as _morton_encode_3d_schedule,
    _morton_hash_lookup_schedule as _morton_hash_lookup_schedule,
    _morton_hash_slot_schedule as _morton_hash_slot_schedule,
    _morton_list1_case_keys_2d_schedule as _morton_list1_case_keys_2d_schedule,
    _morton_list1_case_keys_3d_schedule as _morton_list1_case_keys_3d_schedule,
    _morton_list2_keys_2d_schedule as _morton_list2_keys_2d_schedule,
    _morton_list2_keys_3d_schedule as _morton_list2_keys_3d_schedule,
    compact_case_pairs_kernel,
    dim_d as dim_d,
    dtt_action_kernel,
    dtt_expand_pairs_kernel,
    dtt_gap_kernel,
    max_ch2_d as max_ch2_d,
    max_ch_d as max_ch_d,
    max_ch_p1_d as max_ch_p1_d,
    morton_encode_2d_kernel,
    morton_encode_3d_kernel,
    morton_hash_lookup_kernel,
    morton_hash_slot_kernel,
    morton_list1_case_keys_2d_kernel,
    morton_list1_case_keys_3d_kernel,
    morton_list2_keys_2d_kernel,
    morton_list2_keys_3d_kernel,
    n_boxes_d as n_boxes_d,
    n_hits_d as n_hits_d,
    n_items as n_items,
    n_leaves_d as n_leaves_d,
    n_pairs_d as n_pairs_d,
    n_query_d as n_query_d,
    n_slots_d as n_slots_d,
    row_lens_d as row_lens_d,
)
from volumential._runtime.traversal._morton_hash import (
    MortonHashTable,
    _check_balance_and_max_jump as _check_balance_and_max_jump,
    build_morton_hash_table,
)
from volumential._runtime.traversal._plan import (
    _USE_PLAN_QUEUE as _USE_PLAN_QUEUE,
    TraversalPlan,
    _build_explicit_csr_from_plan as _build_explicit_csr_from_plan,
)


__all__ = [
    "CaseInteractionPairs",
    "ExplicitCSRLists",
    "MortonHashTable",
    "NativeTreeGeometry",
    "ResolvedTraversalMode",
    "SubtreeHaloSpec",
    "TraversalMemoryReport",
    "TraversalMode",
    "TraversalPlan",
    "build_adaptive_tree_geometry",
    "build_morton_hash_table",
    "build_traversal_plan",
    "build_uniform_tree_geometry",
    "compact_case_pairs_kernel",
    "dtt_action_kernel",
    "dtt_expand_pairs_kernel",
    "dtt_gap_kernel",
    "extract_subtree_halos",
    "list1_case_specs_for_dim",
    "morton_encode_2d_kernel",
    "morton_encode_3d_kernel",
    "morton_hash_lookup_kernel",
    "morton_hash_slot_kernel",
    "morton_list1_case_keys_2d_kernel",
    "morton_list1_case_keys_3d_kernel",
    "morton_list2_keys_2d_kernel",
    "morton_list2_keys_3d_kernel",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
