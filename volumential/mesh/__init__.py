# SPDX-License-Identifier: MIT
"""Layer-2 box-tree mesh generation, Lagrange basis helpers, and interpolation."""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(
        (
            "ElementsToSourcesLookup", "ElementsToSourcesLookupBuilder",
            "LeavesToNodesLookup", "LeavesToNodesLookupBuilder",
            "compute_barycentric_lagrange_params",
            "from_meshmode_basis", "from_meshmode_basis_schedule",
            "from_meshmode_map", "from_meshmode_map_schedule",
            "from_meshmode_resampling", "from_meshmode_resampling_schedule",
            "interpolate_from_meshmode", "interpolate_to_meshmode",
            "interpolate_volume_potential",
            "simplex_lookup", "simplex_lookup_schedule",
            "volume_interp_pair", "volume_interp_pair_schedule",
            "volume_interp_reduce", "volume_interp_reduce_schedule",
        ),
        "volumential.mesh.interpolation",
    ),
    **dict.fromkeys(
        (
            "barycentric_lagrange_weights",
            "evaluate_lagrange_basis_1d", "evaluate_lagrange_basis_1d_all",
        ),
        "volumential.mesh.lagrange",
    ),
    **dict.fromkeys(
        (
            "MeshGen1D", "MeshGen2D", "MeshGen3D", "MeshGenBase",
            "_array_layout_cache_token", "_compute_box_local_ids",
            "_validate_table_box_particle_layout",
            "_validate_table_box_particle_layout_cached",
            "build_geometry_info", "make_uniform_cubic_grid",
        ),
        "volumential.mesh.meshgen",
    ),
    **dict.fromkeys(
        (
            "BoxTree", "QuadratureOnBoxTree",
            "adapt_boxtree", "build_particle_tree_from_box_tree",
        ),
        "volumential.mesh.tree",
    ),
}

__all__ = sorted(n for n in _LAZY_ATTRS if not n.startswith("_"))  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    """Lazily resolve Layer-2 mesh package exports."""
    mod_name = _LAZY_ATTRS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy re-exports."""
    return sorted(set(globals()) | set(__all__))
