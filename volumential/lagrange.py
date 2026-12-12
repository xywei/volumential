# SPDX-License-Identifier: MIT
__doc__ = """Stable Lagrange basis evaluation helpers.

This module owns the barycentric (first-kind) formulation of tensor-product
Lagrange interpolation used by the near-field tables and the volume FMM
wranglers.  The barycentric form is what keeps high-order weights finite:
weights are normalized in log space, so orders in the hundreds survive a
``float32`` round trip.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _validate_integer_order(order: Any, name: str, minimum: int) -> int:
    """Return *order* as an :class:`int`, rejecting non-integral input."""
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
    """Return first-kind barycentric weights for distinct interpolation nodes.

    The weights are normalized so that the largest one has unit magnitude,
    which keeps high-order node sets representable in single precision.
    """

    nodes = np.asarray(nodes, dtype=np.float64)
    if nodes.ndim != 1:
        raise ValueError("nodes must be one-dimensional")

    diffs = nodes[:, np.newaxis] - nodes[np.newaxis, :]
    np.fill_diagonal(diffs, 1.0)
    if np.any(diffs == 0):
        raise ValueError("nodes must be distinct")

    signs = np.prod(np.sign(diffs), axis=1)
    log_abs_weights = -np.sum(np.log(np.abs(diffs)), axis=1)
    return signs * np.exp(log_abs_weights - np.max(log_abs_weights))


def evaluate_lagrange_basis_1d(
    nodes: ArrayLike,
    index: int,
    x: ArrayLike,
    weights: ArrayLike | None = None,
) -> np.ndarray | float:
    """Evaluate one Lagrange basis function with the barycentric formula.

    :arg index: which basis function to evaluate, in ``range(len(nodes))``.
    :arg x: evaluation point(s); a scalar in gives a :class:`float` out.
    :arg weights: barycentric weights from
        :func:`barycentric_lagrange_weights`, recomputed when not given.
    """

    index = _validate_integer_order(index, "index", minimum=0)
    nodes = np.asarray(nodes, dtype=np.float64)
    if index >= nodes.size:
        raise ValueError(f"basis index {index} outside node set of size {nodes.size}")
    if weights is None:
        weights = barycentric_lagrange_weights(nodes)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != nodes.shape:
            raise ValueError("weights must have the same shape as nodes")

    x_arr = np.asarray(x, dtype=np.float64)
    diffs = x_arr[..., np.newaxis] - nodes
    flat_diffs = diffs.reshape(-1, nodes.size)
    exact_node = flat_diffs == 0.0
    exact_row = np.any(exact_node, axis=1)
    flat_result = np.empty(flat_diffs.shape[0], dtype=np.float64)

    if np.any(exact_row):
        flat_result[exact_row] = exact_node[exact_row, index]
    if np.any(~exact_row):
        terms = weights / flat_diffs[~exact_row]
        flat_result[~exact_row] = terms[:, index] / np.sum(terms, axis=1)

    result = flat_result.reshape(x_arr.shape)
    if np.isscalar(x):
        return float(result)
    return result


def evaluate_lagrange_basis_1d_all(
    nodes: ArrayLike,
    x: ArrayLike,
    weights: ArrayLike | None = None,
) -> np.ndarray:
    """Evaluate all 1D Lagrange basis functions simultaneously at *x*.

    :returns: array of shape ``(len(nodes), *np.asarray(x).shape)``.
    """
    nodes_arr = np.asarray(nodes, dtype=np.float64)
    q = nodes_arr.size
    if weights is None:
        w = barycentric_lagrange_weights(nodes_arr) if q > 1 else np.ones(1, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != nodes_arr.shape:
            raise ValueError("weights must have the same shape as nodes")
    if q == 1:
        x_arr = np.asarray(x, dtype=np.float64)
        return np.ones((1, *x_arr.shape), dtype=np.float64)

    x_arr = np.asarray(x, dtype=np.float64)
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


# vim: foldmethod=marker:filetype=python
