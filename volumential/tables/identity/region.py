# SPDX-License-Identifier: MIT
"""Source regions for the identity table builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


__all__ = ["AxisAlignedBox", "PlanarFace", "SourceRegion"]


@dataclass(frozen=True)
class PlanarFace:
    """One planar face (in 2D, edge) of a source region in its reference frame."""

    normal_axis: int
    side: float
    in_face_axes: tuple[int, ...]


@runtime_checkable
class SourceRegion(Protocol):
    """Protocol implemented by source regions for the identity builder."""

    @property
    def dim(self) -> int:
        """Spatial dimension."""
        ...

    @property
    def length_scale(self) -> float:
        """Physical length of one reference unit (half-width of a box)."""
        ...

    def faces(self) -> tuple[PlanarFace, ...]:
        """Planar faces bounding the region in the reference frame."""
        ...

    def to_reference(self, points: np.ndarray) -> np.ndarray:
        """Map points of shape ``(..., dim)`` from the source-box frame."""
        ...


@dataclass(frozen=True)
class AxisAlignedBox:
    """The source box ``[0, extent]^d`` with reference frame ``[-1, 1]^d``."""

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
        """Faces ``u_k = +1`` and ``u_k = -1``, axis by axis."""
        return tuple(
            PlanarFace(axis, side, tuple(j for j in range(self.dim) if j != axis))
            for axis in range(self.dim) for side in (1.0, -1.0))

    def to_reference(self, points: np.ndarray) -> np.ndarray:
        """Map ``x`` in ``[0, b]^d`` coordinates to ``2 (x / b) - 1``."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.shape[-1] != self.dim:
            raise ValueError(
                f"expected points of shape (..., {self.dim}), got {pts.shape}")
        # divide first: 2 x overflows for x near the largest double
        return 2.0 * (pts / float(self.extent)) - 1.0
