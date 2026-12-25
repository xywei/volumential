# SPDX-License-Identifier: MIT
"""Cubic boxes of one size with 8^3 Gauss--Legendre nodes, on one uniform grid."""

from __future__ import annotations

from functools import cached_property

import numpy as np
from numpy.polynomial.legendre import leggauss


#: Nodes per axis of a box.
Q = 8
NODES_PER_BOX = Q**3
X, W = leggauss(Q)
UNIT_NODES = (X + 1) / 2
#: Boxes of margin around the map from grid cells to boxes.
PAD = 4


def tensor_points(x: np.ndarray) -> np.ndarray:
    """Points of the tensor grid ``x * x * x``, last axis fastest."""
    return np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)


BOX_NODES = tensor_points(UNIT_NODES)


class UniformBoxes:
    """The boxes of a mesh, read from its nodes."""

    def __init__(self, nodes: np.ndarray) -> None:
        nodes = np.asarray(nodes, dtype=np.float64)
        if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) % NODES_PER_BOX:
            raise ValueError(
                "nodes must have shape (n, 3) with 512 consecutive nodes per box; "
                "only boxes of order 8 are supported"
            )
        by_box = nodes.reshape(-1, NODES_PER_BOX, 3)
        self.n_boxes = len(by_box)
        if self.n_boxes == 0:
            raise ValueError("the mesh has no boxes")
        lo, hi = by_box.min(1), by_box.max(1)
        sizes = (hi - lo) / X[-1]
        self.h = h = float(sizes[0, 0])
        if not np.isfinite(sizes).all() or h <= 0:
            raise ValueError("nodes must be finite and boxes must have a size")
        if np.abs(sizes - h).max() > 1e-9 * h:
            raise NotImplementedError(
                "all boxes must be cubes of one size; adaptive meshes are not "
                "supported yet"
            )
        self.lower = 0.5 * (lo + hi) - 0.5 * h
        # position of every node in the tensor order, the same for all boxes
        local = np.abs(
            (by_box[0] - self.lower[0])[:, :, None] / h - UNIT_NODES
        ).argmin(2)
        rank = (local[:, 0] * Q + local[:, 1]) * Q + local[:, 2]
        self.order = np.argsort(rank)
        want = self.lower[:, None] + h * BOX_NODES
        if (
            len(np.unique(rank)) != NODES_PER_BOX
            or np.abs(by_box[:, self.order] - want).max() > 1e-9 * h
        ):
            raise ValueError(
                "the nodes of a box must be the 8^3 Gauss-Legendre nodes"
            )

        self.origin = self.lower.min(0)
        self.cell = np.rint((self.lower - self.origin) / h).astype(np.int64)
        if np.abs(self.lower - self.origin - h * self.cell).max() > 1e-8 * h:
            raise ValueError("the boxes do not lie on one uniform grid")

    @cached_property
    def box_at(self) -> np.ndarray:
        """Number of the box in every cell of the grid, or -1, with a margin."""
        box_at = np.full(self.cell.max(0) + 1 + 2 * PAD, -1, np.int64)
        box_at[tuple((self.cell + PAD).T)] = np.arange(self.n_boxes)
        return box_at

    def boxes_of(self, x: np.ndarray) -> np.ndarray:
        """Number of the box that holds each point, or -1."""
        i = np.floor((x - self.origin) / self.h).astype(np.int64) + PAD
        ok = ((i >= 0) & (i < self.box_at.shape)).all(1)
        return np.where(ok, self.box_at[tuple(np.where(ok[:, None], i, 0).T)], -1)

    def neighbours(self, boxes: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Numbers of the boxes at *offsets* from *boxes*, or -1."""
        i = self.cell[boxes][:, None] + offsets[None] + PAD
        return self.box_at[tuple(np.moveaxis(i, 2, 0))]
