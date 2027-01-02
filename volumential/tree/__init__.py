# SPDX-License-Identifier: MIT
"""Layer-1 pure-CPU 2D/3D tree geometry, Morton codes, and interaction lists."""

from __future__ import annotations

from volumential.tree import adaptive as _a, geometry as _g, occupied as _o


__all__ = [
    "AdaptiveBackendMode", "AdaptiveTree", "AdaptiveTreeConfig", "BoxTreeLevel",
    "Level3DConePlan", "OccupiedBoxTree", "PointsLayout",
    "adaptive_tree_to_pair_dict", "boxes_adjacent", "build_3d_cone_plans",
    "build_adaptive_tree_numpy", "build_occupied_box_tree_from_offsets",
    "canonical_list2_cone_tables_3d", "canonical_list2_offsets_2d",
    "choose_occupied_leaf_depth", "classify_list2_cone_3d", "compute_bounding_cube",
    "decode_morton_2d", "decode_morton_3d", "encode_lexicographic_grid_keys",
    "encode_morton_2d", "encode_morton_3d", "normalize_points",
    "offset_to_local_frame_3d", "pack_cone_csr",
]
globals().update({k: getattr(m, k) for m in (_a, _g, _o) for k in __all__
                  if hasattr(m, k)})
del _a, _g, _o
