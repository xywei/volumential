# SPDX-License-Identifier: MIT
"""Decoupled, multi-mode native FMM tree traversal (Layer 0 runtime module)."""

from __future__ import annotations

import contextlib

from volumential._runtime.traversal._constants import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    ResolvedTraversalMode,
    TraversalMode,
    _check_dim as _check_dim,
    _encode_morton_np as _encode_morton_np,
    _list2_offset_table as _list2_offset_table,
    _morton_compact_lut_u64 as _morton_compact_lut_u64,
    _morton_dilation_lut as _morton_dilation_lut,
    decode_morton_level_i64,
    encode_morton_level_i64,
    list1_case_specs_for_dim,
    morton_superbox_leaf_range_i64,
)
from volumential._runtime.traversal._dtt import (
    CaseInteractionPairs,
    ExplicitCSRLists,
    SubtreeHaloSpec,
    TraversalMemoryReport,
    _pairs_to_csr as _pairs_to_csr,
)
from volumential._runtime.traversal._geometry import (
    NativeTreeGeometry,
    build_adaptive_tree_geometry,
    build_uniform_tree_geometry,
)
from volumential._runtime.traversal._kernels import (
    _compact_case_pairs_schedule as _compact_case_pairs_schedule,
    _dtt_action_schedule as _dtt_action_schedule,
    _dtt_expand_pairs_schedule as _dtt_expand_pairs_schedule,
    _dtt_gap_schedule as _dtt_gap_schedule,
    _morton_encode_2d_schedule as _morton_encode_2d_schedule,
    _morton_encode_3d_schedule as _morton_encode_3d_schedule,
    _morton_hash_lookup_schedule as _morton_hash_lookup_schedule,
    _morton_hash_slot_schedule as _morton_hash_slot_schedule,
    _morton_list1_case_keys_2d_schedule as _morton_list1_case_keys_2d_schedule,
    _morton_list1_case_keys_3d_schedule as _morton_list1_case_keys_3d_schedule,
    _morton_list2_keys_2d_schedule as _morton_list2_keys_2d_schedule,
    _morton_list2_keys_3d_schedule as _morton_list2_keys_3d_schedule,
    compact_case_pairs_kernel,
    dtt_action_kernel,
    dtt_expand_pairs_kernel,
    dtt_gap_kernel,
    morton_encode_2d_kernel,
    morton_encode_3d_kernel,
    morton_encode_kernel,
    morton_hash_lookup_kernel,
    morton_hash_slot_kernel,
    morton_list1_case_keys_2d_kernel,
    morton_list1_case_keys_3d_kernel,
    morton_list1_case_keys_kernel,
    morton_list2_keys_2d_kernel,
    morton_list2_keys_3d_kernel,
    morton_list2_keys_kernel,
)
from volumential._runtime.traversal._morton_hash import (
    MortonHashTable,
    build_morton_hash_table,
)
from volumential._runtime.traversal._plan import (
    TraversalPlan,
    build_traversal_plan,
    extract_subtree_halos,
)


__all__ = [
    "MAX_MORTON_LEVEL_2D", "MAX_MORTON_LEVEL_3D", "CaseInteractionPairs",
    "ExplicitCSRLists", "MortonHashTable", "NativeTreeGeometry",
    "ResolvedTraversalMode", "SubtreeHaloSpec", "TraversalMemoryReport",
    "TraversalMode", "TraversalPlan", "build_adaptive_tree_geometry",
    "build_morton_hash_table", "build_traversal_plan",
    "build_uniform_tree_geometry", "compact_case_pairs_kernel",
    "decode_morton_level_i64", "dtt_action_kernel", "dtt_expand_pairs_kernel",
    "dtt_gap_kernel", "encode_morton_level_i64", "extract_subtree_halos",
    "list1_case_specs_for_dim", "morton_encode_2d_kernel",
    "morton_encode_3d_kernel", "morton_encode_kernel",
    "morton_hash_lookup_kernel", "morton_hash_slot_kernel",
    "morton_list1_case_keys_2d_kernel", "morton_list1_case_keys_3d_kernel",
    "morton_list1_case_keys_kernel", "morton_list2_keys_2d_kernel",
    "morton_list2_keys_3d_kernel", "morton_list2_keys_kernel",
    "morton_superbox_leaf_range_i64",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
