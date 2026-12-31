# SPDX-License-Identifier: MIT
"""One-dimensional Legendre tools shared by the identity table builder."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np


__all__ = [
    "accurate_gauss_rule", "bernstein_rho", "cardinal_change_of_basis",
    "change_of_basis_amplification", "gauss_node_count", "gauss_rule",
    "legendre_growth", "legendre_values",
]

#: Largest node count whose :func:`gauss_rule` uses NumPy's ``leggauss``.
LEGGAUSS_MAX_NODES = 512


def legendre_values(x: np.ndarray | float, n: int) -> np.ndarray:
    """Return ``P_b(x)`` for ``b < n`` with shape ``(n, *x.shape)``."""
    x_arr = np.asarray(x)
    out = np.empty((n, *x_arr.shape), dtype=np.result_type(x_arr, np.float64))
    if n == 0:
        return out
    out[0] = 1.0
    if n > 1:
        out[1] = x_arr
    for b in range(1, n - 1):
        out[b + 1] = ((2 * b + 1) * x_arr * out[b] - b * out[b - 1]) / (b + 1)
    return out


def legendre_growth(z: np.ndarray | complex, n: int) -> np.ndarray:
    """Return ``max(1, |P_{n-1}(z)|)``, the forward-recurrence growth."""
    z_arr = np.asarray(z, dtype=np.complex128)
    if n <= 1:
        return np.ones(z_arr.shape)
    p0, p1 = np.ones_like(z_arr), z_arr.copy()
    for b in range(1, n - 1):
        p0, p1 = p1, ((2 * b + 1) * z_arr * p1 - b * p0) / (b + 1)
    return np.maximum(1.0, np.abs(p1))


def bernstein_rho(z: np.ndarray | complex) -> np.ndarray:
    """Return Bernstein ellipse parameter ``|z + sqrt(z^2 - 1)| >= 1``."""
    z_arr = np.asarray(z, dtype=np.complex128)
    w = np.abs(z_arr + np.sqrt(z_arr * z_arr - 1.0))
    with np.errstate(divide="ignore"):
        return np.maximum(w, 1.0 / np.maximum(w, 1e-300))


def gauss_node_count(
    z: np.ndarray | complex, n: int, tolerance: float
) -> np.ndarray:
    """Gauss-Legendre node count resolving degree ``n - 1`` times ``f`` at *z*."""
    log_rho = np.log(bernstein_rho(z))
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.ceil((-np.log(tolerance) / log_rho + n) / 2.0) + 1.0
    return np.where(log_rho > 1e-15, m, np.inf)


def _two_sum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _qsum(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = a + b
    return s, b - (s - a)


def _dd_mul(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    p, ca, cb = ah * bh, 134217729.0 * ah, 134217729.0 * bh
    a0, b0 = ca - (ca - ah), cb - (cb - bh)
    e = ((a0 * b0 - p) + a0 * (bh - b0) + (ah - a0) * b0) + (ah - a0) * (bh - b0)
    return _qsum(p, e + (ah * bl + al * bh))


def _dd_add(
    ah: np.ndarray, al: np.ndarray, bh: np.ndarray, bl: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    s, e = _two_sum(ah, bh)
    t, f = _two_sum(al, bl)
    s, e = _qsum(s, e + t)
    return _qsum(s, e + f)


def _legendre_dd(
    xh: np.ndarray, xl: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.zeros_like(xh)
    p0h, p0l, p1h, p1l = np.ones_like(xh), z, xh.copy(), xl.copy()
    for k in range(1, m):
        mh, ml = _dd_mul(xh, xl, p1h, p1l)
        ah, al = _dd_add(*_dd_mul(mh, ml, np.asarray(2.0 * k + 1), z),
                         *_dd_mul(p0h, p0l, np.asarray(-float(k)), z))
        b = float(k + 1)
        q1 = ah / b
        p, e = _dd_mul(q1, z, np.asarray(b), z)
        s, f = _two_sum(ah, -p)
        p0h, p0l, (p1h, p1l) = p1h, p1l, _qsum(q1, ((s - e) + f + al) / b)
    th, tl = _dd_add(*_dd_mul(xh, xl, p1h, p1l), -p0h, -p0l)
    dh, dl = _dd_mul(*_dd_add(xh, xl, -np.ones_like(xh), z),
                     *_dd_add(xh, xl, np.ones_like(xh), z))
    nh, nl = _dd_mul(th, tl, np.asarray(float(m)), z)
    dp = (nh + nl) / (dh + dl)
    rh, rl = _dd_add(nh, nl, *_dd_mul(-dh, -dl, dp, z))
    return p1h, p1l, dp + (rh + rl) / (dh + dl), dh + dl


def _gauss_rule_double_double(m: int) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(1, m // 2 + 1, dtype=np.float64)
    xh = (1.0 - (1.0 - 1.0 / m) / (8.0 * m * m)) * np.cos(
        np.pi * (4.0 * k - 1.0) / (4.0 * m + 2.0))
    for _ in range(3):
        p0, p1 = np.ones_like(xh), xh.copy()
        for j in range(1, m):
            p0, p1 = p1, ((2 * j + 1) * xh * p1 - j * p0) / (j + 1)
        xh = xh - p1 * (xh * xh - 1.0) / (m * (xh * p1 - p0))
    z = np.zeros_like(xh)
    ph, pl, dp, _ = _legendre_dd(xh, z, m)
    xh, xl = _dd_add(xh, z, -((ph + pl) / dp), z)
    _, _, dp, x2m1 = _legendre_dd(xh, xl, m)
    w, x = 2.0 / (-x2m1 * dp * dp), xh + xl
    if m % 2:
        z0 = np.zeros(1)
        _, _, dp0, x2m10 = _legendre_dd(z0, z0, m)
        return (np.concatenate([-x, z0, x[::-1]]),
                np.concatenate([w, 2.0 / (-x2m10 * dp0 * dp0), w[::-1]]))
    return np.concatenate([-x, x[::-1]]), np.concatenate([w, w[::-1]])


@lru_cache(maxsize=256)
def _gauss_rule_cached(m: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = (np.polynomial.legendre.leggauss(m)
                      if m <= LEGGAUSS_MAX_NODES
                      else _gauss_rule_double_double(m))
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def gauss_rule(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the read-only ``m``-point Gauss-Legendre rule on ``[-1, 1]``."""
    if m < 1:
        raise ValueError(f"a Gauss rule needs at least one node, got {m}")
    return _gauss_rule_cached(int(m))


@lru_cache(maxsize=1024)
def accurate_gauss_rule(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``m``-point Gauss-Legendre rule with full-accuracy weights."""
    if m < 1:
        raise ValueError(f"a Gauss rule needs at least one node, got {m}")
    half = m // 2
    k = np.arange(1, m - half + 1, dtype=np.float64)
    shift = (1.0 - 1.0 / m) / (8.0 * m * m)
    t = shift + (1.0 - shift) * 2.0 * np.sin(
        0.5 * np.pi * (4.0 * k - 1.0) / (4.0 * m + 2.0)) ** 2
    slope = np.ones_like(t)
    for step in range(4):
        diff, val = -t, 1.0 - t
        for j in range(1, m):
            diff = (j * diff - (2 * j + 1) * t * val) / (j + 1)
            val = val + diff
        slope = m * (t * val - diff) / (t * (2.0 - t))
        if step < 3:
            t = t + val / slope
    weights, nodes = 2.0 / (t * (2.0 - t) * slope * slope), 1.0 - t
    if m % 2:
        nodes[-1] = 0.0
    nodes = np.concatenate([-nodes, nodes[:half][::-1]])
    weights = np.concatenate([weights, weights[:half][::-1]])
    weights *= 2.0 / math.fsum(weights)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def cardinal_change_of_basis(nodes: np.ndarray) -> np.ndarray:
    """Legendre coefficients ``c`` of the Lagrange cardinal functions of *nodes*."""
    x = np.asarray(nodes, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("nodes must be a nonempty one-dimensional array")
    return np.linalg.solve(legendre_values(x, x.size), np.eye(x.size))


def change_of_basis_amplification(c: np.ndarray) -> float:
    """Max-norm amplification ``max_j sum_k |c[j, k]|`` of a change of basis."""
    return float(np.max(np.sum(np.abs(np.asarray(c)), axis=1)))
