# SPDX-License-Identifier: MIT
"""Source regions for the identity table builder.

A source region says *where* the source density lives: its faces, and the map
from the source-box frame used by
:class:`~volumential.tables.table.NearFieldInteractionTable` (the box
``[0, b]^d``) to a reference frame in which the integrals are computed.  The
channel (:mod:`volumential.tables.identity.channels` in 3D,
:mod:`volumential.tables.identity.log_channel` in 2D) says *what* is
integrated; the layout module says where the results go.

This release has one region, the axis-aligned box, in two and three
dimensions.  The protocol is the interface a later region (for instance a box
clipped by a plane, for cut cells) implements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


__all__ = ["AxisAlignedBox", "PlanarFace", "SourceRegion"]


@dataclass(frozen=True)
class PlanarFace:
    """One planar face of a source region in its reference frame.

    In 2D a face is an edge of the region, a segment of a line.

    :attr normal_axis: the axis the face is normal to.
    :attr side: ``+1.0`` or ``-1.0``; the face lies in the plane
        ``u[normal_axis] = side`` and its outward normal points along ``side``.
    :attr in_face_axes: the remaining axes (two in 3D, one in 2D), in
        increasing order; face moments are indexed by Legendre degrees along
        these axes in this order.
    """

    normal_axis: int
    side: float
    in_face_axes: tuple[int, ...]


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
    """The source box ``[0, extent]^d``, with reference frame ``[-1, 1]^d``.

    :attr extent: the box width ``b`` (positive).
    :attr dim: the spatial dimension ``d``, 2 or 3 (default 3).
    """

    extent: float
    dim: int = 3

    def __post_init__(self) -> None:
        """Reject non-positive or non-finite extents and other dimensions."""
        if not (np.isfinite(self.extent) and self.extent > 0):
            raise ValueError(f"box extent must be positive, got {self.extent!r}")
        if isinstance(self.dim, bool) or self.dim not in (2, 3):
            raise ValueError(f"box dimension must be 2 or 3, got {self.dim!r}")

    @property
    def length_scale(self) -> float:
        """Half the box width, the physical length of one reference unit."""
        return 0.5 * float(self.extent)

    def faces(self) -> tuple[PlanarFace, ...]:
        """The faces ``u_k = +1`` and ``u_k = -1``, axis by axis.

        Six faces in 3D; the four edges of the square in 2D.
        """
        out = []
        for axis in range(self.dim):
            others = tuple(j for j in range(self.dim) if j != axis)
            for side in (1.0, -1.0):
                out.append(PlanarFace(axis, side, others))
        return tuple(out)

    def to_reference(self, points: np.ndarray) -> np.ndarray:
        """Map ``x`` in ``[0, b]^d`` coordinates to ``2 x / b - 1``."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[-1] != self.dim:
            raise ValueError(
                f"expected points of shape (..., {self.dim}), got {pts.shape}")
        # divide first: 2 x overflows for x near the largest double
        return 2.0 * (pts / float(self.extent)) - 1.0
