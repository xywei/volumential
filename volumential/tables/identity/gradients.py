# SPDX-License-Identifier: MIT
"""Target gradients of the 3D identity rows."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.identity.channels import HomogeneousChannel
from volumential.tables.identity.legendre import legendre_growth


__all__ = [
    "GRADIENT_THRESHOLD_DIVISOR", "cardinal_derivative_matrix",
    "cardinal_end_values", "gradient_face_rule", "gradient_from_value_rows",
    "gradient_threshold", "offset_channel_of", "offset_face_moments",
    "target_derivative_of", "tensor_gradient_kernel", "value_channel",
]

#: A gradient's route threshold is its potential's divided by this (>= 1).
GRADIENT_THRESHOLD_DIVISOR = 4.0


def gradient_threshold(threshold: float) -> float:
    """The route threshold of a gradient whose potential's is *threshold*."""
    return max(1.0, threshold / GRADIENT_THRESHOLD_DIVISOR)


def target_derivative_of(channel: HomogeneousChannel) -> int | None:
    """The target axis *channel* differentiates along, or ``None``."""
    return getattr(channel, "target_derivative", None)


def value_channel(channel: HomogeneousChannel) -> HomogeneousChannel:
    """The potential channel whose moments *channel*'s are computed from."""
    if target_derivative_of(channel) is None:
        return channel
    return cast("HomogeneousChannel",
                replace(cast("Any", channel), target_derivative=None))


def offset_channel_of(channel: HomogeneousChannel) -> HomogeneousChannel | None:
    """The channel ``k`` with *channel*'s kernel ``-(u_k - xi_k) k(r)``, if any."""
    return getattr(channel, "offset_channel", None)


def offset_face_moments(
    moments: np.ndarray, axis: int | None, value: np.ndarray, n: int
) -> np.ndarray:
    """Moments ``(n, n, N)`` of ``-offset`` times a kernel from its face moments."""
    if axis is None:
        return -value * moments[:n, :n]
    f = np.moveaxis(moments, axis, 0)[:, :n]
    b = np.arange(n, dtype=np.float64)[:, None, None]
    below = np.concatenate([np.zeros_like(f[:1]), f[:n - 1]])
    out = value * f[:n] - ((b + 1.0) * f[1:n + 1] + b * below) / (2.0 * b + 1.0)
    return np.moveaxis(out, 0, axis)


def cardinal_derivative_matrix(nodes: np.ndarray) -> np.ndarray:
    """Barycentric cardinal differentiation matrix ``D[a, c] = l_a'(x_c)``."""
    x = np.asarray(nodes, dtype=np.float64)
    if x.size == 1:
        return np.zeros((1, 1))
    w, diff = barycentric_lagrange_weights(x), x[None, :] - x[:, None]
    np.fill_diagonal(diff, 1.0)
    out = (w[:, None] / w[None, :]) / diff
    np.fill_diagonal(out, 0.0)
    np.fill_diagonal(out, -np.sum(out, axis=0))
    return out


def cardinal_end_values(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(l_a(1), l_a(-1))`` for the cardinal functions of *nodes*."""
    ends = evaluate_lagrange_basis_1d_all(
        np.asarray(nodes, dtype=np.float64), np.array([1.0, -1.0]))
    return ends[:, 0].copy(), ends[:, 1].copy()


def gradient_face_rule(
    admitted: np.ndarray, height: np.ndarray, eta0: np.ndarray, eta1: np.ndarray,
    n: int, threshold: float,
) -> np.ndarray:
    """Whether a face normal to the derivative axis takes the recurrence."""
    h = np.asarray(height, dtype=np.float64)
    ah = np.abs(h)
    growth = (legendre_growth(np.asarray(eta0, dtype=np.float64) + 1j * ah, n)
              * legendre_growth(np.asarray(eta1, dtype=np.float64) + 1j * ah, n))
    return (admitted | (h == 0.0)) & (growth <= threshold)


def gradient_from_value_rows(
    rows: np.ndarray, axis: int, face_plus: np.ndarray, face_minus: np.ndarray,
    derivative: np.ndarray, end_values: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Gradient rows ``(q, q, q, T)`` from potential rows by integration by parts."""
    out = np.moveaxis(np.tensordot(derivative, rows, axes=([1], [axis])), 0, axis)
    shape = [1, 1, 1, 1]
    shape[axis] = rows.shape[0]
    plus, minus = end_values
    return (out - plus.reshape(shape) * np.expand_dims(face_plus, axis)
            + minus.reshape(shape) * np.expand_dims(face_minus, axis))


def tensor_gradient_kernel(
    channel: HomogeneousChannel, r2: np.ndarray, offset: np.ndarray
) -> np.ndarray:
    """Evaluate a gradient channel's derivative kernel at Gauss nodes."""
    if target_derivative_of(channel) is None:
        raise TypeError("the channel has no target derivative")
    return cast("Any", channel).gradient_kernel(r2, offset)
