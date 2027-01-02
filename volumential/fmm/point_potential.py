# SPDX-License-Identifier: MIT
"""3D Laplace volume potential of a nodal density at arbitrary points."""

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

_CLOSE_POINTS, _RING_POINTS, _RINGS = 16, 12, 3
_POINTS, _BOXES, _ROWS, _MOST_POINTS = 64, 8, 2048, 20_000
_OFFSETS = tensor_points(np.arange(-_RINGS, _RINGS + 1))
_RING = np.abs(_OFFSETS).max(1)


def _rule(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wt = np.einsum("i,j,k->ijk", w, w, w).ravel() / (32 * math.pi)
    return tensor_points((x + 1) / 2), wt


def _resample(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    matrix = legvander(x, Q - 1) @ np.linalg.inv(legvander(X, Q - 1))
    f = f.reshape(-1, Q, Q, Q)
    for _ in range(3):
        f = np.tensordot(f, matrix, (1, 1))
    return f.reshape(len(f), -1)


def _inverse_distance(t: np.ndarray, s: np.ndarray) -> np.ndarray:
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
    nodes: np.ndarray, density: np.ndarray, points: np.ndarray,
    *, kernel: Any = None, workers: int = 1,
) -> np.ndarray:
    """Evaluate the 3D Laplace volume potential of a nodal density at *points*."""
    if kernel is not None:
        _check_kernel(kernel)
    boxes = UniformBoxes(nodes)
    f = np.asarray(density)
    n_tot = boxes.n_boxes * NODES_PER_BOX
    if f.shape != (n_tot,):
        raise ValueError(f"density must have shape ({n_tot},)")
    if np.iscomplexobj(f):
        raise TypeError("density must be real; pass its two parts one by one")
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("points must have shape (m, 3)")
    if not (np.isfinite(f).all() and np.isfinite(x).all()):
        raise ValueError("density and points must be finite")
    if len(x) > _MOST_POINTS:
        parts = np.array_split(x, -(-len(x) // _MOST_POINTS))
        return np.concatenate([
            potential_at_points(nodes, density, p, workers=workers) for p in parts
        ])

    f = f.astype(np.float64, copy=False).reshape(-1, NODES_PER_BOX)[:, boxes.order]
    used, out = np.flatnonzero(f.any(1)), np.zeros(len(x))
    if len(used) == 0 or len(x) == 0:
        return out
    f, cell, x = f[used], boxes.cell[used], (x - boxes.origin) / boxes.h
    margin = _RINGS + 1
    home = np.clip(
        np.floor(x), cell.min(0) - margin, cell.max(0) + margin
    ).astype(np.int64)
    layers = [np.unique(c) for c in cell.T]

    def _key(c: np.ndarray) -> np.ndarray:
        i, j, k = (np.searchsorted(u, c[..., a]) for a, u in enumerate(layers))
        return (i * (len(layers[1]) + 1) + j) * (len(layers[2]) + 1) + k

    keys = _key(cell)
    by_key = np.argsort(keys)
    keys, sorted_cell = keys[by_key], cell[by_key]
    source = home[:, None] + _OFFSETS
    at = np.minimum(np.searchsorted(keys, _key(source)), len(keys) - 1)
    box = np.where((sorted_cell[at] == source).all(2), by_key[at], -1)
    t = (x - home)[:, None]
    gap = np.maximum(np.maximum(_OFFSETS - t, t - _OFFSETS - 1), 0).max(2)
    exact = (box >= 0) & (gap < 0.5)

    def by_identity(pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k, i = pairs.T
        rows = identity_cardinal_rows(x[i] - home[i] - _OFFSETS[k], Q)
        return i, np.einsum("ij,ij->i", rows, f[box[i, k]])

    def by_rule(task: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray]:
        k, i, pts, chg, slot = task
        inv = _inverse_distance(x[i] - home[i] - _OFFSETS[k], pts)
        return i, np.einsum("ij,ij->i", inv, chg[slot[box[i, k]]])

    def tasks(n: int, wanted: np.ndarray) -> Iterator[tuple[Any, ...]]:
        if not wanted.any():
            return
        gauss = leggauss(n)
        pts, wt = _rule(*gauss)
        some, slot = np.unique(box[wanted]), np.zeros(len(f), np.int64)
        slot[some] = np.arange(len(some))
        chg = _resample(f[some], gauss[0]) * wt
        for k in np.flatnonzero(wanted.any(0)):
            i = np.flatnonzero(wanted[:, k])
            for a in range(0, len(i), _POINTS):
                yield k, i[a : a + _POINTS], pts, chg, slot

    nodes_in_unit, weight = _rule(X, W)
    charge = f * weight

    def far(block: slice) -> np.ndarray:
        val, near = np.zeros(len(x[block])), home[block][:, None]
        for a in range(0, len(f), _BOXES):
            some = slice(a, a + _BOXES)
            diff = (x[block][:, None] - cell[some]).reshape(-1, 3)
            inv = _inverse_distance(diff, nodes_in_unit)
            part = np.einsum(
                "ijk,jk->ij", inv.reshape(len(val), -1, NODES_PER_BOX), charge[some]
            )
            far_mask = np.abs(cell[some] - near).max(2) > _RINGS
            val += np.where(far_mask, part, 0.0).sum(1)
        return val

    with ThreadPoolExecutor(max(1, int(workers))) as pool:
        pairs = np.argwhere(exact.T)
        chunks = [pairs[a : a + _ROWS] for a in range(0, len(pairs), _ROWS)]
        for i, val in map(by_identity, chunks):
            out += np.bincount(i, val, len(x))
        for n, wanted in (
            (_CLOSE_POINTS, (box >= 0) & ~exact & (_RING == 1)),
            (_RING_POINTS, (box >= 0) & (_RING > 1)),
        ):
            for i, val in pool.map(by_rule, tasks(n, wanted)):
                out[i] += val
        blocks = [slice(a, a + _POINTS) for a in range(0, len(x), _POINTS)]
        for blk, val in zip(blocks, pool.map(far, blocks), strict=True):
            out[blk] += val
    return boxes.h**2 * out
