# SPDX-License-Identifier: MIT
"""Layer-2 box-tree mesh generation, Lagrange basis helpers, and interpolation.

- :mod:`volumential.mesh.meshgen` — 1D/2D/3D uniform and graded box-mesh
  generators (``MeshGen1D``, ``MeshGen2D``, ``MeshGen3D``) and tensor-product
  Gauss-Legendre volume quadrature nodes.
- :mod:`volumential.mesh.tree` — 2:1 balanced adaptive
  :class:`~volumential.mesh.tree.BoxTree` refinement and coarsening
  (:func:`~volumential.mesh.tree.adapt_boxtree`).
- :mod:`volumential.mesh.lagrange` — 1D barycentric Lagrange weights and
  evaluation (pure CPU).
- :mod:`volumential.mesh.interpolation` — Loopty volume-potential
  interpolation to arbitrary targets and optional :mod:`meshmode`
  discretizations (OpenCL / ``meshmode`` paths require ``volumential[gpu]`` /
  ``volumential[bie]``).

May import from ``volumential._runtime`` and :mod:`volumential.kernels`;
contains zero imports from :mod:`volumential.tables`,
:mod:`volumential.fmm`, :mod:`volumential.dmk`, or
:mod:`volumential.extensions`.
"""

from __future__ import annotations

import importlib
from typing import Any


_INTERPOLATION_EXPORTS = (
    "ElementsToSourcesLookup",
    "ElementsToSourcesLookupBuilder",
    "LeavesToNodesLookup",
    "LeavesToNodesLookupBuilder",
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
    "simplex_lookup",
    "simplex_lookup_schedule",
    "volume_interp_pair",
    "volume_interp_pair_schedule",
    "volume_interp_reduce",
    "volume_interp_reduce_schedule",
)

_LAGRANGE_EXPORTS = (
    "barycentric_lagrange_weights",
    "evaluate_lagrange_basis_1d",
    "evaluate_lagrange_basis_1d_all",
)

_MESHGEN_EXPORTS = (
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "MeshGenBase",
    "_array_layout_cache_token",
    "_compute_box_local_ids",
    "_validate_table_box_particle_layout",
    "_validate_table_box_particle_layout_cached",
    "build_geometry_info",
    "make_uniform_cubic_grid",
)

_TREE_EXPORTS = (
    "BoxTree",
    "QuadratureOnBoxTree",
    "adapt_boxtree",
    "build_particle_tree_from_box_tree",
)

_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(_INTERPOLATION_EXPORTS, "volumential.mesh.interpolation"),
    **dict.fromkeys(_LAGRANGE_EXPORTS, "volumential.mesh.lagrange"),
    **dict.fromkeys(_MESHGEN_EXPORTS, "volumential.mesh.meshgen"),
    **dict.fromkeys(_TREE_EXPORTS, "volumential.mesh.tree"),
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
