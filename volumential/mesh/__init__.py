# SPDX-License-Identifier: MIT
"""Layer-2 box-tree mesh generation, Lagrange basis helpers, and interpolation.

May import from ``volumential._runtime`` and :mod:`volumential.kernels`;
contains zero imports from :mod:`volumential.tables`,
:mod:`volumential.fmm`, :mod:`volumential.dmk`, or
:mod:`volumential.extensions`.
"""

from volumential.mesh.interpolation import (
    ElementsToSourcesLookup,
    ElementsToSourcesLookupBuilder,
    LeavesToNodesLookup,
    LeavesToNodesLookupBuilder,
    compute_barycentric_lagrange_params,
    from_meshmode_basis,
    from_meshmode_basis_schedule,
    from_meshmode_map,
    from_meshmode_map_schedule,
    from_meshmode_resampling,
    from_meshmode_resampling_schedule,
    interpolate_from_meshmode,
    interpolate_to_meshmode,
    interpolate_volume_potential,
    simplex_lookup,
    simplex_lookup_schedule,
    volume_interp_pair,
    volume_interp_pair_schedule,
    volume_interp_reduce,
    volume_interp_reduce_schedule,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
    evaluate_lagrange_basis_1d_all,
)
from volumential.mesh.meshgen import (
    MeshGen1D,
    MeshGen2D,
    MeshGen3D,
    MeshGenBase,
    _array_layout_cache_token,
    _compute_box_local_ids,
    _validate_table_box_particle_layout,
    _validate_table_box_particle_layout_cached,
    build_geometry_info,
    make_uniform_cubic_grid,
)
from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    adapt_boxtree,
    build_particle_tree_from_box_tree,
)


__all__ = [
    "BoxTree",
    "ElementsToSourcesLookup",
    "ElementsToSourcesLookupBuilder",
    "LeavesToNodesLookup",
    "LeavesToNodesLookupBuilder",
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "MeshGenBase",
    "QuadratureOnBoxTree",
    "adapt_boxtree",
    "barycentric_lagrange_weights",
    "build_geometry_info",
    "build_particle_tree_from_box_tree",
    "compute_barycentric_lagrange_params",
    "evaluate_lagrange_basis_1d",
    "evaluate_lagrange_basis_1d_all",
    "from_meshmode_basis",
    "from_meshmode_basis_schedule",
    "from_meshmode_map",
    "from_meshmode_map_schedule",
    "from_meshmode_resampling",
    "from_meshmode_resampling_schedule",
    "interpolate_from_meshmode",
    "interpolate_to_meshmode",
    "interpolate_volume_potential",
    "make_uniform_cubic_grid",
    "simplex_lookup",
    "simplex_lookup_schedule",
    "volume_interp_pair",
    "volume_interp_pair_schedule",
    "volume_interp_reduce",
    "volume_interp_reduce_schedule",
]
