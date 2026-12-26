# SPDX-License-Identifier: MIT
r"""3D Laplace volume potential of a nodal density at arbitrary points.

.. math::

    u(x) = \int \frac{F(y)}{4 \pi |x - y|} \, dy

A volume solver gives :math:`u` at the nodes of the boxes. Interpolating these
values inside a box is accurate only if the density is smooth *across* the faces
of that box. If :math:`F` jumps between two boxes, the second derivatives of
:math:`u` jump on their common face, and are not even bounded at edges and
corners. The value of :math:`u` is still well defined everywhere.
:func:`potential_at_points` computes it without interpolating :math:`u`:

- the box of a point and all boxes closer than half a box are integrated exactly,
  by the same identity that builds near-field tables
  (:func:`~volumential.tables.identity.layout.identity_cardinal_rows`),
- the other neighbours use Gauss quadrature with 16 points per axis, and the next
  two rings of boxes 12 points,
- all other boxes use their 8 nodes per axis.

It sums directly, so the time grows with the number of points times the number of
boxes that hold a density. It is meant for thousands of points, such as the nodes
of a boundary, and not for a whole mesh.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential.mesh._uniform_boxes import (
    NODES_PER_BOX,
    Q,
    UniformBoxes,
    W,
    X,
    tensor_points,
)
from volumential.tables.identity import identity_cardinal_rows


__all__ = ["potential_at_points"]


#: Points per axis for neighbours at least half a box away, and for the boxes that
#: are 2 or 3 boxes away.
_CLOSE_POINTS, _RING_POINTS = 16, 12
_RINGS = 3
#: Points and boxes of one block of a sum, and rows of exact integrals at once.
_POINTS, _BOXES, _ROWS = 64, 8, 2048
_MOST_POINTS = 20_000

_OFFSETS = tensor_points(np.arange(-_RINGS, _RINGS + 1))
_RING = np.abs(_OFFSETS).max(1)


def _rule(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points on ``[0, 1]^3`` and weights over ``4 pi`` of a tensor Gauss rule."""
    weights = np.einsum("i,j,k->ijk", w, w, w).ravel() / (32 * math.pi)
    return tensor_points((x + 1) / 2), weights


def _resample(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Values of box polynomials on the tensor grid of *x* in ``[-1, 1]``."""
    matrix = legvander(x, Q - 1) @ np.linalg.inv(legvander(X, Q - 1))
    f = f.reshape(-1, Q, Q, Q)
    for _ in range(3):  # each axis moves to the end
        f = np.tensordot(f, matrix, (1, 1))
    return f.reshape(len(f), -1)


def _inverse_distance(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``1 / |t - s|`` for all pairs, wrong where a source is close to a target."""
    r = t @ (-2 * s.T)
    r += np.einsum("ij,ij->i", t, t)[:, None]
    r += np.einsum("ij,ij->i", s, s)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.sqrt(r, out=r)
        np.reciprocal(r, out=r)
    return r


def _check_kernel(kernel: Any) -> None:
    from sumpy.kernel import LaplaceKernel

    if not (type(kernel) is LaplaceKernel and kernel.dim == 3):
        raise NotImplementedError(
            f"only the 3D Laplace potential is available, not {kernel!r}"
        )


def potential_at_points(
    nodes: np.ndarray,
    density: np.ndarray,
    points: np.ndarray,
    *,
    kernel: Any = None,
    workers: int = 1,
) -> np.ndarray:
    r"""Volume potential of a nodal density at arbitrary points.

    The points may lie anywhere: inside boxes, at their nodes, on faces, edges
    and corners, and outside of the mesh. The density may jump between boxes.

    Parameters
    ----------
    nodes:
        All nodes of the box mesh, shape ``(n, 3)``, box by box: the
        ``8 * 8 * 8`` Gauss--Legendre nodes of every box, in any order that is
        the same for all boxes. All boxes must be cubes of one size.
    density:
        Real values at the nodes, shape ``(n,)``. In every box the density is
        the polynomial through its values.
    points:
        The targets, shape ``(m, 3)``.
    kernel:
        ``None`` or ``sumpy.kernel.LaplaceKernel(3)``. Other kernels are refused.
    workers:
        Threads. Limit the threads of the linear algebra library to one if this
        is larger than one.

    Returns
    -------
    numpy.ndarray
        The potential with the kernel :math:`1 / (4 \pi r)`, shape ``(m,)``.
    """
    if kernel is not None:
        _check_kernel(kernel)
    boxes = UniformBoxes(nodes)
    f = np.asarray(density)
    if f.shape != (boxes.n_boxes * NODES_PER_BOX,):
        raise ValueError(
            f"density must have shape ({boxes.n_boxes * NODES_PER_BOX},)"
        )
    if np.iscomplexobj(f):
        raise TypeError("density must be real; pass its two parts one by one")
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("points must have shape (m, 3)")
    if not (np.isfinite(f).all() and np.isfinite(x).all()):
        raise ValueError("density and points must be finite")

    if len(x) > _MOST_POINTS:  # to bound the memory
        parts = np.array_split(x, -(-len(x) // _MOST_POINTS))
        return np.concatenate(
            [potential_at_points(nodes, density, p, workers=workers) for p in parts]
        )

    # boxes with a density, in the tensor order of their nodes
    f = f.astype(np.float64, copy=False).reshape(-1, NODES_PER_BOX)[:, boxes.order]
    used = np.flatnonzero(f.any(1))
    out = np.zeros(len(x))
    if len(used) == 0 or len(x) == 0:
        return out
    f, cell = f[used], boxes.cell[used]

    # everything below is in units of the box size, with corners at integers
    x = (x - boxes.origin) / boxes.h
    # A point beyond the rings of every box is far from all of them. Its cell is
    # moved next to the mesh, since the true one may not fit an integer.
    margin = _RINGS + 1
    home = np.clip(np.floor(x), cell.min(0) - margin, cell.max(0) + margin)
    home = home.astype(np.int64)
    layers = [np.unique(c) for c in cell.T]

    def _key(c: np.ndarray) -> np.ndarray:
        # Numbers of the layers of boxes, so gaps in the mesh cannot overflow it.
        # Only boxes have a key of their own; matches are compared below.
        i, j, k = (np.searchsorted(u, c[..., a]) for a, u in enumerate(layers))
        return (i * (len(layers[1]) + 1) + j) * (len(layers[2]) + 1) + k

    keys = _key(cell)
    by_key = np.argsort(keys)
    keys, sorted_cell = keys[by_key], cell[by_key]

    # box at every offset from every point, or -1
    source = home[:, None] + _OFFSETS
    at = np.minimum(np.searchsorted(keys, _key(source)), len(keys) - 1)
    box = np.where((sorted_cell[at] == source).all(2), by_key[at], -1)
    # distance from the point to that box, along the axis where it is largest
    t = (x - home)[:, None]
    gap = np.maximum(np.maximum(_OFFSETS - t, t - _OFFSETS - 1), 0).max(2)
    exact = (box >= 0) & (gap < 0.5)

    def by_identity(pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact integrals. *pairs* holds numbers of offsets and points."""
        k, i = pairs.T
        rows = identity_cardinal_rows(x[i] - home[i] - _OFFSETS[k], Q)
        return i, np.einsum("ij,ij->i", rows, f[box[i, k]])

    def by_rule(task) -> tuple[np.ndarray, np.ndarray]:
        """Quadrature for the boxes at one offset from the points *i*."""
        k, i, points, charge, slot = task
        inverse = _inverse_distance(x[i] - home[i] - _OFFSETS[k], points)
        return i, np.einsum("ij,ij->i", inverse, charge[slot[box[i, k]]])

    def tasks(n: int, wanted: np.ndarray) -> Iterator[tuple]:
        """Pairs of points and boxes for the rule with *n* points per axis."""
        if not wanted.any():
            return
        gauss = leggauss(n)
        points, weight = _rule(*gauss)
        some = np.unique(box[wanted])
        slot = np.zeros(len(f), np.int64)
        slot[some] = np.arange(len(some))
        charge = _resample(f[some], gauss[0]) * weight
        for k in np.flatnonzero(wanted.any(0)):
            i = np.flatnonzero(wanted[:, k])
            for a in range(0, len(i), _POINTS):
                yield k, i[a : a + _POINTS], points, charge, slot

    nodes_in_unit, weight = _rule(X, W)
    charge = f * weight

    def far(block: slice) -> np.ndarray:
        """Sums over the nodes of the boxes beyond the rings, for some points."""
        value = np.zeros(len(x[block]))
        near = home[block][:, None]
        for a in range(0, len(f), _BOXES):
            some = slice(a, a + _BOXES)
            # in the coordinates of each box, where no large squares cancel
            local = (x[block][:, None] - cell[some]).reshape(-1, 3)
            inverse = _inverse_distance(local, nodes_in_unit)
            part = np.einsum(
                "ijk,jk->ij",
                inverse.reshape(len(value), -1, NODES_PER_BOX),
                charge[some],
            )
            beyond = np.abs(cell[some] - near).max(2) > _RINGS
            value += np.where(beyond, part, 0.0).sum(1)
        return value

    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        pairs = np.argwhere(exact.T)
        parts = [pairs[a : a + _ROWS] for a in range(0, len(pairs), _ROWS)]
        # mostly interpreted code, which does not gain from threads
        for i, value in map(by_identity, parts):
            out += np.bincount(i, value, len(x))
        for n, wanted in (
            (_CLOSE_POINTS, (box >= 0) & ~exact & (_RING == 1)),
            (_RING_POINTS, (box >= 0) & (_RING > 1)),
        ):
            for i, value in pool.map(by_rule, tasks(n, wanted)):
                out[i] += value
        blocks = [slice(a, a + _POINTS) for a in range(0, len(x), _POINTS)]
        for block, value in zip(blocks, pool.map(far, blocks), strict=True):
            out[block] += value
    return boxes.h**2 * out
