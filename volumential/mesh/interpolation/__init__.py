# SPDX-License-Identifier: MIT
"""Box-mesh volume potential interpolation and :mod:`meshmode` transfer kernels."""

from __future__ import annotations

import contextlib

from volumential.mesh.interpolation import (
    _helpers as _h,
    _kernels as _k,
    _meshmode as _m,
    _volume as _v,
)


__all__ = [
    "ElementsToSourcesLookup", "ElementsToSourcesLookupBuilder",
    "LeavesToNodesLookup", "LeavesToNodesLookupBuilder",
    "T_coord", "T_int", "T_out", "T_val", "T_work",
    "box_extents_from_levels", "box_extents_from_levels_schedule",
    "box_mode_invert", "box_mode_invert_schedule",
    "box_mode_match", "box_mode_match_schedule",
    "build_box_slot_idx", "build_box_slot_idx_schedule",
    "build_tbox_slot_idx", "build_tbox_slot_idx_schedule",
    "compute_barycentric_lagrange_params",
    "from_meshmode_basis", "from_meshmode_basis_schedule",
    "from_meshmode_map", "from_meshmode_map_schedule",
    "from_meshmode_resampling", "from_meshmode_resampling_schedule",
    "interpolate_from_meshmode", "interpolate_to_meshmode",
    "interpolate_volume_potential",
    "remap_box_pot_idx", "remap_box_pot_idx_schedule",
    "simplex_lookup", "simplex_lookup_schedule",
    "volume_interp_pair", "volume_interp_pair_schedule",
    "volume_interp_reduce", "volume_interp_reduce_schedule",
]
_PRIV = (
    "_compute_leaves_to_nodes_lookup_tol", "_count_missing_nodes_from_leaf_starts",
    "_make_constant_array", "logger", "_build_box_mode_to_source_ids",
    "_build_box_mode_to_source_ids_host", "_compute_interpolation_lookup_tol",
    "_ensure_interpolation_target_coverage",
)
for _mod in (_h, _k, _m, _v):
    for _n in (*__all__, *_PRIV):
        if hasattr(_mod, _n):
            _o = getattr(_mod, _n)
            globals()[_n] = _o
            if getattr(_o, "__module__", "").startswith(f"{__name__}."):
                with contextlib.suppress(AttributeError, TypeError):
                    _o.__module__ = __name__
del _h, _k, _m, _v, _mod, _n, _o, _PRIV, contextlib
