# SPDX-License-Identifier: MIT
"""Layer-1 pure-CPU 2D/3D tree geometry, Morton codes, and interaction lists.

Requires only core PyPI dependencies (no OpenCL or ``boxtree`` needed):

- :mod:`volumential.tree.geometry` — bounding cubes, Morton encoding/decoding,
  and canonical List-2 cone offset tables.
- :mod:`volumential.tree.adaptive` — flat-array 2:1 balanced adaptive
  quadtree/octree builder and List-1/2/3/4 / 3D cone CSR plan builders.
- :mod:`volumential.tree.occupied` — sparse occupied box-tree hierarchies
  (:class:`~volumential.tree.occupied.OccupiedBoxTree`) used by octree BIE
  multigrid and surface/point FMMs.

Contains zero imports from :mod:`volumential.mesh`, :mod:`volumential.tables`,
:mod:`volumential.fmm`, :mod:`volumential.dmk`, or
:mod:`volumential.extensions`.
"""

from __future__ import annotations

from volumential.tree.adaptive import (
    AdaptiveBackendMode,
    AdaptiveTree,
    AdaptiveTreeConfig,
    Level3DConePlan,
    adaptive_tree_to_pair_dict,
    build_3d_cone_plans,
    build_adaptive_tree_numpy,
    pack_cone_csr,
)
from volumential.tree.geometry import (
    PointsLayout,
    boxes_adjacent,
    canonical_list2_cone_tables_3d,
    canonical_list2_offsets_2d,
    classify_list2_cone_3d,
    compute_bounding_cube,
    decode_morton_2d,
    decode_morton_3d,
    encode_lexicographic_grid_keys,
    encode_morton_2d,
    encode_morton_3d,
    normalize_points,
    offset_to_local_frame_3d,
)
from volumential.tree.occupied import (
    BoxTreeLevel,
    OccupiedBoxTree,
    build_occupied_box_tree_from_offsets,
    choose_occupied_leaf_depth,
)


__all__ = [
    "AdaptiveBackendMode",
    "AdaptiveTree",
    "AdaptiveTreeConfig",
    "BoxTreeLevel",
    "Level3DConePlan",
    "OccupiedBoxTree",
    "PointsLayout",
    "adaptive_tree_to_pair_dict",
    "boxes_adjacent",
    "build_3d_cone_plans",
    "build_adaptive_tree_numpy",
    "build_occupied_box_tree_from_offsets",
    "canonical_list2_cone_tables_3d",
    "canonical_list2_offsets_2d",
    "choose_occupied_leaf_depth",
    "classify_list2_cone_3d",
    "compute_bounding_cube",
    "decode_morton_2d",
    "decode_morton_3d",
    "encode_lexicographic_grid_keys",
    "encode_morton_2d",
    "encode_morton_3d",
    "normalize_points",
    "offset_to_local_frame_3d",
    "pack_cone_csr",
]
