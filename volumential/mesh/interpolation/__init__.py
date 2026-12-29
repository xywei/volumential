# SPDX-License-Identifier: MIT
"""Box-mesh volume potential interpolation and :mod:`meshmode` transfer kernels.

All OpenCL kernels in this module are defined as top-level polymorphic
``loopty 0.8`` ``loopty.kernel`` definitions with checked OpenCL
schedules:

- ``from_meshmode_resampling``
- ``from_meshmode_map``
- ``from_meshmode_basis``
- ``simplex_lookup``
- ``volume_interp_pair``
- ``volume_interp_reduce``
- ``build_box_slot_idx``
- ``remap_box_pot_idx``
- ``box_extents_from_levels``
- ``build_tbox_slot_idx``
- ``box_mode_match``
- ``box_mode_invert``
"""

from __future__ import annotations

import contextlib

import pyopencl as cl
import pyopencl.array as cla

from volumential.mesh.interpolation._helpers import (
    _as_meshmode_actx as _as_meshmode_actx,
    _compute_leaves_to_nodes_lookup_tol as _compute_leaves_to_nodes_lookup_tol,
    _count_missing_nodes_from_leaf_starts as _count_missing_nodes_from_leaf_starts,
    _get_boxtree_actx as _get_boxtree_actx,
    _get_from_meshmode_simplex_bernstein_coefficients as _get_from_meshmode_simplex_bernstein_coefficients,  # noqa: E501
    _get_from_meshmode_simplex_bernstein_indices as _get_from_meshmode_simplex_bernstein_indices,  # noqa: E501
    _make_constant_array as _make_constant_array,
    _map_to_simplex_barycentric as _map_to_simplex_barycentric,
    _prepare_box_centers_device as _prepare_box_centers_device,
    _stack_axis_arrays_device as _stack_axis_arrays_device,
    logger as logger,
)
from volumential.mesh.interpolation._kernels import (
    T_coord,
    T_int,
    T_out,
    T_val,
    T_work,
    _all_axes_within_tol as _all_axes_within_tol,
    _bary_basis_1d as _bary_basis_1d,
    _bary_basis_nd as _bary_basis_nd,
    _bernstein_monomial_nd as _bernstein_monomial_nd,
    _det2_expr as _det2_expr,
    _det3_expr as _det3_expr,
    _in_simplex_2d as _in_simplex_2d,
    _in_simplex_3d as _in_simplex_3d,
    _in_simplex_nd as _in_simplex_nd,
    _mode_id_nd as _mode_id_nd,
    _simplex_1d_schedule as _simplex_1d_schedule,
    box_extents_from_levels,
    box_extents_from_levels_schedule,
    box_mode_invert,
    box_mode_invert_schedule,
    box_mode_match,
    box_mode_match_schedule,
    build_box_slot_idx,
    build_box_slot_idx_schedule,
    build_tbox_slot_idx,
    build_tbox_slot_idx_schedule,
    from_meshmode_basis,
    from_meshmode_basis_schedule,
    from_meshmode_map,
    from_meshmode_map_schedule,
    from_meshmode_resampling,
    from_meshmode_resampling_schedule,
    remap_box_pot_idx,
    remap_box_pot_idx_schedule,
    simplex_lookup,
    simplex_lookup_schedule,
    volume_interp_pair,
    volume_interp_pair_schedule,
    volume_interp_reduce,
    volume_interp_reduce_schedule,
)
from volumential.mesh.interpolation._meshmode import (
    ElementsToSourcesLookup,
    ElementsToSourcesLookupBuilder,
    LeavesToNodesLookup,
    LeavesToNodesLookupBuilder,
    _from_meshmode_resampling_matrix as _from_meshmode_resampling_matrix,
    _from_meshmode_source_barycentric_coords as _from_meshmode_source_barycentric_coords,  # noqa: E501
    interpolate_from_meshmode,
    interpolate_to_meshmode,
)
from volumential.mesh.interpolation._volume import (
    _build_box_mode_to_source_ids as _build_box_mode_to_source_ids,
    _build_box_mode_to_source_ids_host as _build_box_mode_to_source_ids_host,
    _compute_interpolation_lookup_tol as _compute_interpolation_lookup_tol,
    _default_match_tol as _default_match_tol,
    _ensure_interpolation_target_coverage as _ensure_interpolation_target_coverage,
    _infer_tree_local_interp_points_1d as _infer_tree_local_interp_points_1d,
    _mode_axis_table as _mode_axis_table,
    _read_scalar_at as _read_scalar_at,
    compute_barycentric_lagrange_params,
    interpolate_volume_potential,
)


__all__ = [
    "ElementsToSourcesLookup",
    "ElementsToSourcesLookupBuilder",
    "LeavesToNodesLookup",
    "LeavesToNodesLookupBuilder",
    "T_coord",
    "T_int",
    "T_out",
    "T_val",
    "T_work",
    "box_extents_from_levels",
    "box_extents_from_levels_schedule",
    "box_mode_invert",
    "box_mode_invert_schedule",
    "box_mode_match",
    "box_mode_match_schedule",
    "build_box_slot_idx",
    "build_box_slot_idx_schedule",
    "build_tbox_slot_idx",
    "build_tbox_slot_idx_schedule",
    "compute_barycentric_lagrange_params",
    "from_meshmode_basis",
    "from_meshmode_basis_schedule",
    "from_meshmode_map",
    "from_meshmode_map_schedule",
    "from_meshmode_resampling",
    "from_meshmode_resampling_schedule",
    "interpolate_from_meshmode",
    "interpolate_to_meshmode",
    "interpolate_volume_potential",
    "remap_box_pot_idx",
    "remap_box_pot_idx_schedule",
    "simplex_lookup",
    "simplex_lookup_schedule",
    "volume_interp_pair",
    "volume_interp_pair_schedule",
    "volume_interp_reduce",
    "volume_interp_reduce_schedule",
]

for _export_name, _export_obj in list(globals().items()):
    if _export_name.startswith("__"):
        continue
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
_cl_refs = (cl, cla)
del _cl_refs
