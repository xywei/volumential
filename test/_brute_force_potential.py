# SPDX-License-Identifier: MIT
"""Slow reference for the potential of box polynomials, in extended precision.

It shares no code with the package. A box is cut into eight parts as long as it is
closer to the target than its own size. Every part that is far enough gets a
Gauss rule with 16 points per axis. The parts around the target are dropped when
they are 2^-28 boxes wide. No identity, no change of variables, no table is used.
"""

from __future__ import annotations

import numpy as np


LD = np.longdouble
_DEPTH = 28


def _legendre(n: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Value and derivative of the Legendre polynomial of degree *n*."""
    a, b = np.ones_like(x), x
    for k in range(2, n + 1):
        a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / LD(k)
    return b, n * (x * b - a) / (x * x - 1)


def gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss rule on ``[0, 1]`` in extended precision."""
    x = np.polynomial.legendre.leggauss(n)[0].astype(LD)
    for _ in range(3):
        value, slope = _legendre(n, x)
        x = x - value / slope
    _, slope = _legendre(n, x)
    return (x + 1) / 2, 1 / ((1 - x * x) * slope**2)


NODES = gauss(8)[0]
POINTS, WEIGHTS = gauss(16)
_WEIGHT = np.einsum("i,j,k->ijk", WEIGHTS, WEIGHTS, WEIGHTS)
_CORNERS = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)


def _lagrange(x: np.ndarray) -> np.ndarray:
    """Lagrange polynomials of the box nodes, shape ``(*x.shape, 8)``."""
    out = np.ones((*x.shape, 8), LD)
    for i in range(8):
        for j in range(8):
            if i != j:
                out[..., i] *= (x - NODES[j]) / (NODES[i] - NODES[j])
    return out


def _gauss_part(f, target, corner, size) -> np.longdouble:
    """Integrals of ``f / r`` over parts of boxes: *f* ``(n, 8, 8, 8)``."""
    x = corner[:, :, None] + size[:, None, None] * POINTS  # (n, 3, 16)
    a, b, c = np.moveaxis(_lagrange(x), 1, 0)  # (n, 16, 8) each
    n = len(f)
    v = np.matmul(a, f.reshape(n, 8, 64)).reshape(n, 16, 8, 8)
    v = np.matmul(b[:, None], v)
    v = np.matmul(v, np.swapaxes(c, 1, 2)[:, None])
    d = (x - target[:, :, None]) ** 2
    r2 = d[:, 0, :, None, None] + d[:, 1, None, :, None] + d[:, 2, None, None, :]
    return ((v * _WEIGHT / np.sqrt(r2)).sum((1, 2, 3)) * size**3).sum()


def brute_force_potential(cells, values, h, origin, target) -> float:
    """Potential at one point of boxes ``origin + h * (cell + [0, 1]^3)``.

    *values* has shape ``(boxes, 8, 8, 8)``.
    """
    t = (np.asarray(target, LD) - np.asarray(origin, LD)) / LD(h)
    target = t - np.asarray(cells)  # in every box its own coordinates
    f = np.asarray(values, LD)
    number = np.arange(len(f))
    corner, size = np.zeros((len(f), 3), LD), np.ones(len(f), LD)
    total = LD(0)
    for _ in range(_DEPTH):
        low = corner - target[number]
        gap = np.maximum(np.maximum(low, -low - size[:, None]), 0).max(1)
        good = np.flatnonzero(gap >= size)
        for i in range(0, len(good), 256):
            g = good[i : i + 256]
            total += _gauss_part(f[number[g]], target[number[g]], corner[g], size[g])
        rest = np.flatnonzero(gap < size)
        half = size[rest] / 2
        corner = (corner[rest][:, None] + half[:, None, None] * _CORNERS).reshape(
            -1, 3
        )
        size, number = np.repeat(half, 8), np.repeat(number[rest], 8)
    return float(total * LD(h) ** 2 / (4 * LD(np.pi)))
