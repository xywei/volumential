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
one axis (slabs) or in all three (tensor), whichever is cheaper; a row for
which neither is admissible is refused.

The package is split along the three things a table depends on, so that later
kernels and source regions are added without reshaping it:

* :mod:`~volumential.tables.identity.region`: the geometry of the source
  region (an axis-aligned box in this release);
* :mod:`~volumential.tables.identity.channels`: the homogeneous kernel being
  integrated (``1/r`` in 3D in this release);
* :mod:`~volumential.tables.identity.layout`: the conversion to
  :class:`~volumential.tables.table.NearFieldInteractionTable`'s layout and
  the public entry points.

:mod:`~volumential.tables.identity.routes` chooses a route per row and
:mod:`~volumential.tables.identity.legendre` holds the 1D Legendre tools.
"""

from volumential.tables.identity.channels import (
    HomogeneousChannel,
    InverseDistanceChannel,
)
from volumential.tables.identity.layout import (
    IDENTITY_GENERATOR_REVISION,
    SUPPORTED_IDENTITY_KERNELS,
    IdentityBuildCertificate,
    build_identity_table,
    identity_cardinal_rows,
    register_identity_table,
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
    "IDENTITY_GENERATOR_REVISION",
    "SUPPORTED_IDENTITY_KERNELS",
    "AxisAlignedBox",
    "HomogeneousChannel",
    "IdentityBuildCertificate",
    "IdentityBuildConfig",
    "IdentityRouteError",
    "InverseDistanceChannel",
    "PlanarFace",
    "SourceRegion",
    "build_identity_table",
    "identity_cardinal_rows",
    "register_identity_table",
]
