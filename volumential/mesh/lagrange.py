# SPDX-License-Identifier: MIT
"""Stable first-kind barycentric Lagrange basis evaluation helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validate_integer_order(order, name: str, minimum: int) -> int:
    if isinstance(order, bool | np.bool_):
        raise ValueError(f"{name} must be an integer, got {order!r}")
    try:
        oi = int(order)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {order!r}") from exc
    if oi != order or oi < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {order!r}")
    return oi

def barycentric_lagrange_weights(nodes: ArrayLike) -> np.ndarray:
    """Return log-normalized first-kind barycentric weights for distinct *nodes*."""
    na = np.asarray(nodes, np.float64)
    if na.ndim != 1:
        raise ValueError("nodes must be one-dimensional")
    d = na[:, None] - na[None]
    np.fill_diagonal(d, 1.0)
    if np.any(d == 0):
        raise ValueError("nodes must be distinct")
    la = -np.sum(np.log(np.abs(d)), axis=1)
    return np.prod(np.sign(d), axis=1) * np.exp(la - np.max(la))

def evaluate_lagrange_basis_1d_all(
    nodes: ArrayLike, x: ArrayLike, weights: ArrayLike | None = None
) -> np.ndarray:
    """Evaluate all 1D Lagrange basis functions at *x*, shape ``(q, *x.shape)``."""
    na = np.asarray(nodes, np.float64)
    if na.ndim != 1:
        raise ValueError("nodes must be one-dimensional")
    q = na.size
    if weights is None:
        w = barycentric_lagrange_weights(na) if q > 1 else np.ones(1)
    else:
        w = np.asarray(weights, np.float64)
        if w.shape != na.shape:
            raise ValueError("weights must have the same shape as nodes")
    xa = np.asarray(x, np.float64)
    if q == 1:
        return np.ones((1, *xa.shape), np.float64)
    fd = (xa[..., None] - na).reshape(-1, q)
    ex = fd == 0.0
    ex_r = np.any(ex, axis=1)
    out = np.empty_like(fd)
    if np.any(ex_r):
        out[ex_r] = ex[ex_r].astype(np.float64)
    if np.any(~ex_r):
        t = w / fd[~ex_r]
        out[~ex_r] = t / np.sum(t, axis=1, keepdims=True)
    return out.T.reshape((q, *xa.shape))

def evaluate_lagrange_basis_1d(
    nodes: ArrayLike, index: int, x: ArrayLike, weights: ArrayLike | None = None
) -> np.ndarray | float:
    """Evaluate one 1D Lagrange basis function *index* at *x* via barycentric form."""
    idx = _validate_integer_order(index, "index", minimum=0)
    na = np.asarray(nodes, np.float64)
    if idx >= na.size:
        raise ValueError(f"basis index {idx} outside node set of size {na.size}")
    res = evaluate_lagrange_basis_1d_all(na, x, weights=weights)[idx]
    return float(res) if np.isscalar(x) else np.array(res, copy=True)
