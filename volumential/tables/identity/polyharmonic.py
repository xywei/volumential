# SPDX-License-Identifier: MIT
"""Polyharmonic and distance-power channels of the identity table builder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from volumential.tables.identity.channels import (
    InverseDistanceChannel,
    _banded_mul_shift,
    _box_levels,
    _euler_box_moments,
    _odd_power_segment_moments,
    _segment_moments,
    _SpatialPowerBase,
)
from volumential.tables.identity.legendre import gauss_rule, legendre_values
from volumential.tables.identity.log_channel import (
    LogDistanceChannel,
    _log_segment_moments,
    _rescale_mask_2d,
)
from volumential.tables.identity.region import PlanarFace


__all__ = [
    "HIGHEST_POWER", "DistancePowerChannel",
    "DistancePowerLogChannel", "EvenPowerChannel",
]

#: Highest distance exponent built by the polyharmonic/power channels.
HIGHEST_POWER = 10
_BIHARMONIC_SCALE_3D = -1.0 / (8.0 * math.pi)
_BIHARMONIC_SCALE_2D = 1.0 / (8.0 * math.pi)


def _validate_power_channel(
    power: object, scale: object, lowest: int, name: str,
    axis: object = None, dim: int = 3, deriv_rung: int | None = None,
) -> None:
    if axis is not None and (isinstance(axis, bool) or axis not in range(dim)):
        raise ValueError(
            f"target_derivative must be None or an axis below {dim}, got {axis!r}")
    if isinstance(power, bool) or not isinstance(power, (int, np.integer)):
        raise ValueError(f"{name} power must be an integer, got {power!r}")
    val = int(power)
    if not lowest <= val <= HIGHEST_POWER or (val - lowest) % 2:
        built = ", ".join(map(str, range(lowest, HIGHEST_POWER + 1, 2)))
        raise ValueError(
            f"{name} power {power!r} is not built: the powers built are {built}")
    if axis is not None and val != deriv_rung:
        raise ValueError(
            f"{name} builds target derivatives of power {deriv_rung} only, "
            f"got power {power!r}")
    if (isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating))
            or not (math.isfinite(float(scale)) and float(scale) != 0.0)):
        raise ValueError(f"scale must be finite and nonzero, got {scale!r}")


@lru_cache(maxsize=1)
def _secant_rule() -> tuple[np.ndarray, np.ndarray]:
    x, w = gauss_rule(40)
    return 1.0 / np.cos(math.pi / 8.0 * (x + 1.0)), math.pi / 8.0 * w


@dataclass(frozen=True)
class DistancePowerChannel(_SpatialPowerBase):
    """3D channel ``scale * r^power`` (odd *power* in ``[-1, 9]``)."""

    power: int = 1
    scale: float = _BIHARMONIC_SCALE_3D
    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Validate *power*, *scale*, and *target_derivative*."""
        _validate_power_channel(
            self.power, self.scale, -1, "DistancePowerChannel",
            self.target_derivative, 3, 1)

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^3} |u|^power du`` (0 for a gradient)."""
        if self.target_derivative is not None:
            return 0.0
        if self.power == 1:
            return self.scale * 8.0 * (
                0.25 * math.sqrt(3.0) + 0.5 * math.log(2.0 + math.sqrt(3.0))
                - math.pi / 24.0)
        p, (sec, w) = int(self.power), _secant_rule()
        return self.scale * 48.0 / ((p + 2) * (p + 3)) * float(
            np.sum(w * ((1.0 + sec * sec) ** (0.5 * p + 1.0) - 1.0)))

    def gradient_kernel(self, r2: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """``d/d xi_k r = -(u_k - xi_k) / r``."""
        return -offset / np.sqrt(r2)

    @property
    def offset_channel(self) -> InverseDistanceChannel | None:
        """The ``1/r`` channel for a gradient (``d_k r = -d_k / r``)."""
        return None if self.target_derivative is None else InverseDistanceChannel()

    def segment_moments(
        self, dist2: np.ndarray, axial: np.ndarray, n_moments: int,
        n_distance: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Closed-form segment moments ``(e, None)`` of ``r^power``."""
        if n_distance:
            raise ValueError("the r channel has no distance moments of its own")
        if self.power == -1:
            return _segment_moments(dist2, axial, n_moments, 0, n_moments)
        return _odd_power_segment_moments(
            dist2, axial, n_moments, int(self.power))[-1], None


def _plain_power_log(r2: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r2 > 0.0, 0.5 * r2 * np.log(r2), 0.0)


@dataclass(frozen=True)
class DistancePowerLogChannel:
    """2D channel ``scale * r^power log r`` (even *power* in ``[0, 10]``)."""

    power: int = 2
    scale: float = _BIHARMONIC_SCALE_2D
    target_derivative: int | None = None

    def __post_init__(self) -> None:
        """Validate *power*, *scale*, and *target_derivative*."""
        _validate_power_channel(
            self.power, self.scale, 0, "DistancePowerLogChannel",
            self.target_derivative, 2, 2)

    dim = 2
    has_log_term = True

    @property
    def degree(self) -> int:
        """Homogeneity degree up to the log term."""
        return int(self.power) - (self.target_derivative is not None)

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^2} r^power log r du`` (0 for a gradient)."""
        if self.target_derivative is not None:
            return 0.0
        if self.power == 2:
            return self.scale * (
                4.0 / 3.0 * math.log(2.0) + math.pi / 3.0 - 20.0 / 9.0)
        c, (sec, w) = float(self.power) + 2.0, _secant_rule()
        return self.scale * 8.0 * float(
            np.sum(w * sec**c * (np.log(sec) / c - 1.0 / c**2)))

    def kernel(self, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
        """``r^power log r`` or its ``xi_k`` derivative at offsets ``(d0, d1)``."""
        d0, d1 = np.asarray(d0, dtype=np.float64), np.asarray(d1, dtype=np.float64)
        if self.power == 0:
            return LogDistanceChannel().kernel(d0, d1)
        if self.power != 2:
            r2 = np.asarray(d0 * d0 + d1 * d1)
            return r2 ** (int(self.power) // 2 - 1) * _plain_power_log(r2)
        if self.target_derivative is not None:
            with np.errstate(divide="ignore"):
                log_r = LogDistanceChannel().kernel(d0, d1)
            return (-(d0 if self.target_derivative == 0 else d1)
                    * (2.0 * np.where(np.isneginf(log_r), 0.0, log_r) + 1.0))
        big, rescale, r2 = _rescale_mask_2d(d0, d1)
        out = _plain_power_log(r2)
        if not rescale.any():
            return out
        out, (b0, b1) = np.array(out, float), np.broadcast_arrays(d0, d1)
        m = big[rescale]
        t = np.hypot(b0[rescale] / m, b1[rescale] / m)
        with np.errstate(over="ignore", under="ignore"):
            out[rescale] = (m * (t * t * (np.log(m) + np.log(t)))) * m
        return out

    def segment_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int
    ) -> np.ndarray:
        """Closed-form segment moments ``(n, N)`` of ``r^power log r``."""
        return (_log_segment_moments(height, axial, n) if self.power == 0
                else _power_log_segment_moments(height, axial, n, int(self.power)))

    def segment_gradient_moments(
        self, height: np.ndarray, axial: np.ndarray, n: int, along: bool
    ) -> np.ndarray:
        """Closed-form target derivatives ``(n, N)`` of :meth:`segment_moments`."""
        if self.power != 2:
            raise ValueError(
                "DistancePowerLogChannel builds segment gradient moments of "
                f"power 2 only, got power {self.power!r}")
        h, eta = (np.asarray(v, float).ravel() for v in (height, axial))
        if n == 0 or h.size == 0:
            return np.empty((n, h.size))
        if not along:
            g = _log_segment_moments(h, eta, n)
            g[0] += 1.0
            return -2.0 * h * g
        out = -2.0 * _banded_mul_shift(_log_segment_moments(h, eta, n + 1), eta, n)
        out[0] += 2.0 * eta
        if n > 1:
            out[1] -= 2.0 / 3.0
        return out

    def volume_moments(
        self, xi: np.ndarray, faces: Sequence[PlanarFace],
        edge_values: Sequence[np.ndarray], n: int,
    ) -> np.ndarray:
        """Volume moments ``(n^2, T)`` by the 2D Euler identity."""
        x, levels = np.asarray(xi, dtype=np.float64), _box_levels(2, n)
        poly = _square_even_power_moments(x, n, int(self.power))
        source = {t: poly[levels[t]["idx"]]
                  for t in range(min(int(self.power) + 1, len(levels)))}
        return _euler_box_moments(
            2, x, faces, edge_values, n, float(2 + int(self.power)),
            source=source, target_derivative=self.target_derivative)

    def log_term(self, xi: np.ndarray, change_of_basis: np.ndarray) -> np.ndarray:
        """Cardinal moments ``(q, q, T)`` of ``|u - xi|^power`` (or gradient)."""
        x, c = np.asarray(xi, dtype=np.float64), np.asarray(change_of_basis, float)
        q, axis = c.shape[0], self.target_derivative
        if axis is not None:
            mean, line = 2.0 * c[:, 0], 4.0 * np.multiply.outer(c[:, 0], x[:, axis])
            if q > 1:
                line -= 4.0 / 3.0 * c[:, 1:2]
            return (line[:, None, :] * mean[None, :, None] if axis == 0
                    else mean[:, None, None] * line[None, :, :])
        half, top = int(self.power) // 2, min(q, int(self.power) + 1)
        u0, u1 = (np.einsum("ab,jbt->jat", c[:, :top],
                            _segment_even_power_moments(x[:, k], top, half))
                  for k in range(2))
        return _combine_even_powers(u0, u1, half)


def _segment_even_power_moments(x: np.ndarray, top: int, half: int) -> np.ndarray:
    nodes, weights = gauss_rule((2 * half + top) // 2 + 1)
    wp = weights * legendre_values(nodes, top)
    d2 = (nodes[:, None] - x[None, :]) ** 2
    return np.stack([wp @ d2**j for j in range(half + 1)])


def _combine_even_powers(m0: np.ndarray, m1: np.ndarray, half: int) -> np.ndarray:
    binom = np.array([math.comb(half, j) for j in range(half + 1)], dtype=float)
    return np.einsum("j,jat,jbt->abt", binom, m0, m1[::-1])


def _square_even_power_moments(x: np.ndarray, n: int, power: int) -> np.ndarray:
    half, top = power // 2, min(n, power + 1)
    m0, m1 = (_segment_even_power_moments(x[:, k], top, half) for k in range(2))
    out, a = np.zeros((n, n, x.shape[0])), np.arange(n)
    out[:top, :top] = _combine_even_powers(m0, m1, half)
    out[a[:, None] + a[None, :] > power] = 0.0
    return out.reshape(n * n, x.shape[0])


def _power_log_segment_moments(
    height: np.ndarray, axial: np.ndarray, n: int, power: int = 2
) -> np.ndarray:
    h = np.abs(np.asarray(height, dtype=np.float64).ravel())
    eta = np.asarray(axial, dtype=np.float64).ravel()
    if n == 0 or h.size == 0:
        return np.empty((n, h.size))
    out, h2 = _log_segment_moments(h, eta, n + power), h * h
    nodes, weights = gauss_rule(power + 1)
    wp, t2 = weights * legendre_values(nodes, power + 1), (nodes[:, None] - eta) ** 2
    right, left = 1.0 - eta, 1.0 + eta
    r2p, r2m = h2 + right * right, h2 + left * left
    end_p, end_m = right * _plain_power_log(r2p), left * _plain_power_log(r2m)
    for j in range(1, power // 2 + 1):
        top = n + power - 2 * j
        nk = _banded_mul_shift(out, eta, top + 1)
        below = np.ones_like(t2) if j == 1 else (h2 + t2) ** (j - 1)
        poly = wp[:2 * j + 1] @ (below * (h2 + t2))
        if j > 1:
            end_p, end_m = end_p * r2p, end_m * r2m
        e = np.empty((top, eta.size))
        e[0] = (end_p + end_m + 2 * j * h2 * out[0]
                - weights @ (t2 * below)) / (2 * j + 1)
        for b in range(1, top):
            e[b] = (2 * j * (nk[b - 1] - nk[b + 1]) / (2 * b + 1)
                    + (poly[b] / (2 * j) if b <= 2 * j else 0.0))
        out = e
    return out


@dataclass(frozen=True)
class EvenPowerChannel:
    """Polynomial channel ``scale * r^power`` for even *power* in 2D or 3D."""

    power: int = 0
    dim: int = 3
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate *power*, *scale*, and *dim*."""
        _validate_power_channel(self.power, self.scale, 0, "EvenPowerChannel")
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")

    target_derivative = None
    has_log_term = False

    @property
    def degree(self) -> int:
        """Homogeneity degree."""
        return int(self.power)

    exact_degree = degree

    @property
    def center_potential(self) -> float:
        """``scale * int_{[-1,1]^dim} |u|^power du``."""
        x, w = gauss_rule(int(self.power) + 1)
        r2, weight = np.zeros(()), np.ones(())
        for _ in range(self.dim):
            r2, weight = np.add.outer(r2, x * x), np.multiply.outer(weight, w)
        return self.scale * float(np.sum(weight * self.kernel_of_square(r2)))

    def kernel_of_square(self, r2: np.ndarray) -> np.ndarray:
        """``r^power`` at squared distances *r2*."""
        return np.asarray(r2, dtype=np.float64) ** (int(self.power) // 2)

    def kernel(self, *arg: np.ndarray) -> np.ndarray:
        """``r^power`` at ``(r2,)`` in 3D or ``(d0, d1)`` in 2D."""
        return self.kernel_of_square(
            arg[0] if self.dim == 3 else arg[0] * arg[0] + arg[1] * arg[1])
