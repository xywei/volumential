# SPDX-License-Identifier: MIT
"""2D logarithmic channel and planar channel protocol."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from volumential.tables.identity.channels import (
    _ChannelCommon,
    _euler_box_moments,
    _legendre_q_recurrence,
)
from volumential.tables.identity.legendre import bernstein_rho
from volumential.tables.identity.region import PlanarFace


__all__ = ["LogDistanceChannel", "PlanarChannel"]

_Q0_FAR, _KERNEL_PLAIN_MIN, _KERNEL_PLAIN_MAX = 2.0, 1e-150, 1e150


@runtime_checkable
class PlanarChannel(_ChannelCommon, Protocol):
    """A 2D kernel and its Legendre moments on ``[-1, 1]^2``."""

    @property
    def has_log_term(self) -> bool:
        """Whether length rescaling adds :meth:`log_term` times ``log(lam)``."""
        ...

    @property
    def target_derivative(self) -> int | None:
        """Target derivative axis, or ``None``."""
        ...

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """Unscaled kernel values at offsets ``(d0, d1)``."""
        ...

    def segment_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int
    ) -> np.ndarray:
        """Moments along ``[-1, 1]``."""
        ...

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Target derivatives of :meth:`segment_moments`."""
        ...

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` from edge moments."""
        ...

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """Cardinal moments ``(q, q, T)`` multiplying ``scale * log(lam)``."""
        ...


def _rescale_mask_2d(
    d0: np.ndarray, d1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    big = np.maximum(np.abs(d0), np.abs(d1))
    rescale = np.isfinite(big) & (
        (big > _KERNEL_PLAIN_MAX) | ((big < _KERNEL_PLAIN_MIN) & (big > 0.0)))
    with np.errstate(over="ignore", under="ignore"):
        r2 = np.asarray(d0 * d0 + d1 * d1)
    if rescale.any():
        r2 = np.array(r2, dtype=np.float64)
        r2[rescale] = 1.0
    return big, rescale, r2


@dataclass(frozen=True)
class LogDistanceChannel:
    """2D Laplace channel ``-(1 / (2 pi)) log r``, or its target gradient."""

    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Reject a derivative axis other than 0 and 1."""
        axis = self.target_derivative
        if axis is not None and (isinstance(axis, bool) or axis not in (0, 1)):
            raise ValueError(
                f"target_derivative must be None, 0 or 1, got {axis!r}")

    dim = 2
    scale = -1.0 / (2.0 * math.pi)

    @property
    def degree(self) -> int:
        """``0`` for the potential, ``-1`` for a gradient."""
        return 0 if self.target_derivative is None else -1

    @property
    def has_log_term(self) -> bool:
        """``True`` for the potential, ``False`` for a gradient."""
        return self.target_derivative is None

    @property
    def center_potential(self) -> float:
        """Scaled potential of ``[-1, 1]^2`` at its centre (0 for a gradient)."""
        if self.target_derivative is not None:
            return 0.0
        return self.scale * 2.0 * (math.log(2.0) - 3.0 + 0.5 * math.pi)

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``log r`` or ``-d_k / r^2`` at offsets ``d = u - xi``, overflow-safe."""
        d0, d1 = np.asarray(d0, dtype=np.float64), np.asarray(d1, dtype=np.float64)
        d = None if self.target_derivative is None else (
            d0 if self.target_derivative == 0 else d1)
        big, rescale, r2 = _rescale_mask_2d(d0, d1)
        out = 0.5 * np.log(r2) if d is None else -d / r2
        if not rescale.any():
            return out
        out, (b0, b1) = np.array(out, float), np.broadcast_arrays(d0, d1)
        m = big[rescale]
        t = np.hypot(b0[rescale] / m, b1[rescale] / m)
        out[rescale] = (np.log(m) + np.log(t) if d is None else (
            (-np.broadcast_to(d, rescale.shape)[rescale] / m / t) / t) / m)
        return out

    def segment_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int
    ) -> np.ndarray:
        """Closed-form segment moments ``(n, N)`` of ``log r``."""
        return _log_segment_moments(height, axial, n)

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Closed-form target derivatives ``(n, N)`` of :meth:`segment_moments`."""
        return _log_segment_moments(
            height, axial, n, derivative="along" if along else "across")

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` by the 2D Euler identity."""
        return _euler_box_moments(
            2, xi, faces, edge_values, n, 2.0, source={0: 4.0},
            target_derivative=self.target_derivative)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """Cardinal mode integrals ``(q, q, T)``."""
        w = 2.0 * np.asarray(change_of_basis)[:, 0]
        return np.broadcast_to(
            np.multiply.outer(w, w)[:, :, None],
            (w.size, w.size, np.asarray(xi).shape[0]))


def _legendre_q_complex(z: np.ndarray, n: int) -> np.ndarray:
    far, q0 = np.abs(z) > _Q0_FAR, np.empty(z.size, dtype=np.complex128)
    q0[far] = np.arctanh(1.0 / z[far])
    q0[~far] = 0.5 * (np.log(z[~far] + 1.0) - np.log(z[~far] - 1.0))
    return _legendre_q_recurrence(z, q0, np.log(bernstein_rho(z)), n, n)


def _log_segment_moments(
    height: np.ndarray, axial: np.ndarray, n: int, derivative: str | None = None,
) -> np.ndarray:
    signed = np.asarray(height, dtype=np.float64).ravel()
    h, eta = np.abs(signed), np.asarray(axial, dtype=np.float64).ravel()
    out = np.empty((n, h.size))
    if n == 0 or h.size == 0:
        return out
    end = (h == 0.0) & (np.abs(eta) == 1.0)
    live, ends = np.flatnonzero(~end), np.flatnonzero(end)
    if derivative is not None:
        if live.size:
            q = _legendre_q_complex(eta[live] + 1j * h[live], n)
            out[:, live] = (2.0 * np.real(q) if derivative == "along"
                            else 2.0 * np.sign(signed[live]) * np.imag(q))
        out[:, ends] = np.nan
        return out
    if live.size:
        z = eta[live] + 1j * h[live]
        q = _legendre_q_complex(z, n + 1)
        out[0, live] = (2.0 * q[1].real + np.log(np.abs(z + 1.0))
                        + np.log(np.abs(z - 1.0)))
        for b in range(1, n):
            out[b, live] = (2.0 / (2 * b + 1)) * (q[b + 1].real - q[b - 1].real)
    if ends.size:
        base, deg = np.empty(n), np.arange(1, n, dtype=np.float64)
        base[0], base[1:] = 2.0 * math.log(2.0) - 2.0, -2.0 / (deg * (deg + 1.0))
        parity = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        for i in ends:
            out[:, i] = base if eta[i] > 0 else parity * base
    return out
