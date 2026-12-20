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
target gradients of the Laplace potential follow from the same moments by
one integration by parts.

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
  ``r`` in 3D and ``r^2 log r`` in 2D;
* :mod:`~volumential.tables.identity.layout`: the conversion to
  :class:`~volumential.tables.table.NearFieldInteractionTable`'s layout and
  the public entry points.

:mod:`~volumential.tables.identity.routes` chooses a route per row in 3D,
:mod:`~volumential.tables.identity.planar_routes` in 2D,
:mod:`~volumential.tables.identity.gradients` holds what a 3D gradient row
adds to the potential's, and :mod:`~volumential.tables.identity.legendre`
holds the 1D Legendre tools.
"""

from volumential.tables.identity.channels import (
    HomogeneousChannel,
    InverseDistanceChannel,
)
from volumential.tables.identity.layout import (
    AUTOMATIC_IDENTITY_KERNELS,
    IDENTITY_GENERATOR_REVISION,
    IDENTITY_ORDER_LIMITS,
    SUPPORTED_IDENTITY_KERNELS,
    IdentityBuildCertificate,
    build_identity_table,
    identity_cardinal_rows,
    max_identity_order,
    register_identity_table,
)
from volumential.tables.identity.log_channel import (
    LogDistanceChannel,
    PlanarChannel,
)
from volumential.tables.identity.polyharmonic import (
    DistancePowerChannel,
    DistancePowerLogChannel,
)
from volumential.tables.identity.region import (
    AxisAlignedBox,
    PlanarFace,
    SourceRegion,
)
from volumential.tables.identity.routes import (
    IdentityBuildConfig,
    IdentityRouteError,
)


__all__ = [
    "AUTOMATIC_IDENTITY_KERNELS",
    "IDENTITY_GENERATOR_REVISION",
    "IDENTITY_ORDER_LIMITS",
    "SUPPORTED_IDENTITY_KERNELS",
    "AxisAlignedBox",
    "DistancePowerChannel",
    "DistancePowerLogChannel",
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
