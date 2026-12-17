# SPDX-License-Identifier: MIT
"""Source regions for the identity table builder.

A source region says *where* the source density lives: its faces, and the map
from the source-box frame used by
:class:`~volumential.tables.table.NearFieldInteractionTable` (the box
``[0, b]^3``) to a reference frame in which the integrals are computed.  The
homogeneous channel (:mod:`volumential.tables.identity.channels`) says *what*
is integrated; the layout module says where the results go.

This release has one region, the axis-aligned box.  The protocol is the
interface a later region (for instance a box clipped by a plane, for cut
cells) implements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


__all__ = ["AxisAlignedBox", "PlanarFace", "SourceRegion"]


@dataclass(frozen=True)
class PlanarFace:
    """One planar face of a source region in its reference frame.

    :attr normal_axis: the axis the face is normal to.
    :attr side: ``+1.0`` or ``-1.0``; the face lies in the plane
        ``u[normal_axis] = side`` and its outward normal points along ``side``.
    :attr in_face_axes: the two remaining axes, in increasing order; face
        moments are indexed by Legendre degrees along these axes in this order.
    """

    normal_axis: int
    side: float
    in_face_axes: tuple[int, int]


@runtime_checkable
class SourceRegion(Protocol):
    """What the identity builder needs to know about a source region."""

    @property
    def dim(self) -> int:
        """Spatial dimension."""
        ...

    @property
    def length_scale(self) -> float:
        """Physical length of one reference unit (the half-width of a box)."""
        ...

    def faces(self) -> tuple[PlanarFace, ...]:
        """The planar faces bounding the region, in the reference frame."""
        ...

    def to_reference(self, points: np.ndarray) -> np.ndarray:
        """Map points of shape ``(..., dim)`` from the source-box frame."""
        ...


@dataclass(frozen=True)
class AxisAlignedBox:
    """The source box ``[0, extent]^3``, with reference frame ``[-1, 1]^3``.

    :attr extent: the box width ``b`` (positive).
    """

    extent: float

    def __post_init__(self) -> None:
        """Reject non-positive or non-finite extents."""
        if not (np.isfinite(self.extent) and self.extent > 0):
            raise ValueError(f"box extent must be positive, got {self.extent!r}")

    @property
    def dim(self) -> int:
        """Spatial dimension (3)."""
        return 3

    @property
    def length_scale(self) -> float:
        """Half the box width, the physical length of one reference unit."""
        return 0.5 * float(self.extent)

    def faces(self) -> tuple[PlanarFace, ...]:
        """The six faces ``u_k = +1`` and ``u_k = -1``, axis by axis."""
        out = []
        for axis in range(3):
            others = tuple(j for j in range(3) if j != axis)
            for side in (1.0, -1.0):
                out.append(PlanarFace(axis, side, (others[0], others[1])))
        return tuple(out)

    def to_reference(self, points: np.ndarray) -> np.ndarray:
        """Map ``x`` in ``[0, b]^3`` coordinates to ``2 x / b - 1``."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[-1] != 3:
            raise ValueError(f"expected points of shape (..., 3), got {pts.shape}")
        # divide first: 2 x overflows for x near the largest double
        return 2.0 * (pts / float(self.extent)) - 1.0
