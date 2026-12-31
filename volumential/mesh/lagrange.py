# SPDX-License-Identifier: MIT
"""Stable first-kind barycentric Lagrange basis evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _validate_integer_order(order: Any, name: str, minimum: int) -> int:
    if isinstance(order, bool | np.bool_):
        raise ValueError(f"{name} must be an integer, got {order!r}")
    try:
        order_int = int(order)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {order!r}") from exc
    if order_int != order:
        raise ValueError(f"{name} must be an integer, got {order!r}")
    if order_int < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {order!r}")
    return order_int


def barycentric_lagrange_weights(nodes: ArrayLike) -> np.ndarray:
    """Return log-normalized first-kind barycentric weights for distinct *nodes*."""
    nodes_arr = np.asarray(nodes, dtype=np.float64)
    if nodes_arr.ndim != 1:
        raise ValueError("nodes must be one-dimensional")
    diffs = nodes_arr[:, np.newaxis] - nodes_arr[np.newaxis, :]
    np.fill_diagonal(diffs, 1.0)
    if np.any(diffs == 0):
        raise ValueError("nodes must be distinct")
    signs = np.prod(np.sign(diffs), axis=1)
    log_abs = -np.sum(np.log(np.abs(diffs)), axis=1)
    return signs * np.exp(log_abs - np.max(log_abs))


def evaluate_lagrange_basis_1d_all(
    nodes: ArrayLike, x: ArrayLike, weights: ArrayLike | None = None
) -> np.ndarray:
    """Evaluate all 1D Lagrange basis functions at *x*, shape ``(q, *x.shape)``."""
    nodes_arr = np.asarray(nodes, dtype=np.float64)
    if nodes_arr.ndim != 1:
        raise ValueError("nodes must be one-dimensional")
    q = nodes_arr.size
    if weights is None:
        w = barycentric_lagrange_weights(nodes_arr) if q > 1 else np.ones(1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != nodes_arr.shape:
            raise ValueError("weights must have the same shape as nodes")
    x_arr = np.asarray(x, dtype=np.float64)
    if q == 1:
        return np.ones((1, *x_arr.shape), dtype=np.float64)
    flat_diffs = (x_arr[..., np.newaxis] - nodes_arr).reshape(-1, q)
    exact_node = flat_diffs == 0.0
    exact_row = np.any(exact_node, axis=1)
    flat_out = np.empty_like(flat_diffs)
    if np.any(exact_row):
        flat_out[exact_row] = exact_node[exact_row].astype(np.float64)
    if np.any(~exact_row):
        terms = w / flat_diffs[~exact_row]
        flat_out[~exact_row] = terms / np.sum(terms, axis=1, keepdims=True)
    return flat_out.T.reshape((q, *x_arr.shape))


def evaluate_lagrange_basis_1d(
    nodes: ArrayLike, index: int, x: ArrayLike, weights: ArrayLike | None = None
) -> np.ndarray | float:
    """Evaluate one 1D Lagrange basis function *index* at *x* via barycentric form."""
    index = _validate_integer_order(index, "index", minimum=0)
    nodes_arr = np.asarray(nodes, dtype=np.float64)
    if index >= nodes_arr.size:
        raise ValueError(
            f"basis index {index} outside node set of size {nodes_arr.size}"
        )
    res = evaluate_lagrange_basis_1d_all(nodes_arr, x, weights=weights)[index]
    return float(res) if np.isscalar(x) else np.array(res, copy=True)
