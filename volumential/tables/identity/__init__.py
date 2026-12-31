# SPDX-License-Identifier: MIT
"""Near-field tables built by a dimension-reducing identity.

The near-field table entries are integrals of the Lagrange cardinal source
modes against the kernel over the source box.  For a kernel homogeneous in the
distance, the divergence theorem applied to ``(u - x) p(u) k(|u - x|)`` turns
each volume integral into face integrals (the Euler identity for homogeneous
functions), and the same identity in a face turns face integrals into edge
integrals, which have closed forms.  Carried out in the tensor Legendre basis
the identity becomes a set of recurrences over the polynomial degrees; a final
change of basis gives the cardinal modes.  Rows whose target is too far from
the box for the recurrences to be stable are computed by Gauss quadrature in
one axis (slabs) or in all of them (tensor), whichever is cheaper; a row
for which neither is admissible is refused.  In 2D the faces are the edges of
a square, which have closed forms, and the logarithm adds one rank-one term
to the identity.  The biharmonic kernels (``r`` in 3D, ``r^2 log r`` in 2D)
are the first rung of the polyharmonic ladder on the same recurrences.  The
target gradients of these potentials follow from the same moments by one
integration by parts.

The package is split along the three things a table depends on, so that later
kernels and source regions are added without reshaping it:

* :mod:`~volumential.tables.identity.region`: the geometry of the source
  region (an axis-aligned box, in 2D or 3D, in this release);
* :mod:`~volumential.tables.identity.channels`: the homogeneous kernel being
  integrated in 3D (``1/r`` and its target gradient in this release);
* :mod:`~volumential.tables.identity.log_channel`: the 2D kernel
  ``log r`` and its target gradient, with the edge closed form and the 2D
  Euler identity;
* :mod:`~volumential.tables.identity.polyharmonic`: the biharmonic channels,
  ``r`` in 3D and ``r^2 log r`` in 2D, their target gradients, and the higher
  powers ``r^p`` and ``r^p log r`` on the same recurrences;
* :mod:`~volumential.tables.identity.second_derivatives`: the second target
  derivatives of the biharmonic kernels, which depend on the direction;
* :mod:`~volumential.tables.identity.third_derivatives`: their third target
  derivatives;
* :mod:`~volumential.tables.identity.family`: a second builder of all of
  these tables, which derives them from a description of the kernel
  (:mod:`~volumential.tables.identity.family_terms`) and computes them with the
  Loopty kernels of :mod:`~volumential.tables.identity.family_kernels`, in 3D
  (:mod:`~volumential.tables.identity.family_spatial`) and 2D
  (:mod:`~volumential.tables.identity.family_planar`); no default uses it;
* :mod:`~volumential.tables.identity.layout`: the conversion to
  :class:`~volumential.tables.table.NearFieldInteractionTable`'s layout and
  the public entry points.

:mod:`~volumential.tables.identity.routes` chooses a route per row in 3D,
:mod:`~volumential.tables.identity.planar_routes` in 2D,
:mod:`~volumential.tables.identity.gradients` holds what a 3D gradient row
adds to the potential's, and :mod:`~volumential.tables.identity.legendre`
holds the 1D Legendre tools.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS: dict[str, tuple[str, ...]] = {
    "channels": ("HomogeneousChannel", "InverseDistanceChannel"),
    "layout": (
        "AUTOMATIC_IDENTITY_KERNELS", "IDENTITY_GENERATOR_REVISION",
        "IDENTITY_ORDER_LIMITS", "INTERNAL_IDENTITY_KERNELS",
        "POWER_IDENTITY_KERNELS", "SUPPORTED_IDENTITY_KERNELS",
        "IdentityBuildCertificate", "build_identity_table",
        "identity_cardinal_rows", "max_identity_order",
        "register_identity_table",
    ),
    "log_channel": ("LogDistanceChannel", "PlanarChannel"),
    "polyharmonic": (
        "HIGHEST_POWER", "DistancePowerChannel", "DistancePowerLogChannel",
        "EvenPowerChannel",
    ),
    "region": ("AxisAlignedBox", "PlanarFace", "SourceRegion"),
    "routes": ("IdentityBuildConfig", "IdentityRouteError"),
}

_SUBMODULES = frozenset(
    (*_EXPORTS, "family", "family_compiled", "family_kernels", "family_planar",
     "family_spatial", "family_terms", "gradients", "legendre", "planar_routes",
     "second_derivatives", "third_derivatives")
)

_EXPORT_MAP: dict[str, str] = {
    name: mod for mod, names in _EXPORTS.items() for name in names
}

__all__ = [
    "AUTOMATIC_IDENTITY_KERNELS",
    "HIGHEST_POWER",
    "IDENTITY_GENERATOR_REVISION",
    "IDENTITY_ORDER_LIMITS",
    "INTERNAL_IDENTITY_KERNELS",
    "POWER_IDENTITY_KERNELS",
    "SUPPORTED_IDENTITY_KERNELS",
    "AxisAlignedBox",
    "DistancePowerChannel",
    "DistancePowerLogChannel",
    "EvenPowerChannel",
    "HomogeneousChannel",
    "IdentityBuildCertificate",
    "IdentityBuildConfig",
    "IdentityRouteError",
    "InverseDistanceChannel",
    "LogDistanceChannel",
    "PlanarChannel",
    "PlanarFace",
    "SourceRegion",
    "build_identity_table",
    "identity_cardinal_rows",
    "max_identity_order",
    "register_identity_table",
]


def __getattr__(name: str) -> Any:
    mod = _EXPORT_MAP.get(name)
    if mod is not None:
        val = getattr(importlib.import_module(f"{__name__}.{mod}"), name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
