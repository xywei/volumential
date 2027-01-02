# SPDX-License-Identifier: MIT
"""Polyharmonic and distance-power channels of the identity table builder."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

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
    "PowerSeriesAccuracyEstimate", "estimate_power_series_accuracy",
    "max_power_series_theta", "validate_power_series_accuracy",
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


_SUPPORTED_POWER_SERIES_KERNELS: dict[str, str] = {
    "helmholtz": "Helmholtz",
    "yukawa": "Yukawa",
}
_LOG_OVERFLOW_GUARD = 700.0


@dataclass(frozen=True)
class PowerSeriesAccuracyEstimate:
    """Accuracy and cancellation estimate for unwindowed power-term tables.

    Summarizes series truncation and floating-point cancellation when
    combining stored homogeneous distance-power tables to approximate a 2D
    or 3D Helmholtz or Yukawa kernel at ``theta = |param| * box_extent``.
    """

    dim: int
    kernel_type: str
    theta: float
    max_radius_factor: float
    n_terms: int
    tol: float
    truncation_estimate: float
    cancellation_condition: float
    rounding_estimate: float
    total_estimate: float
    max_safe_theta: float
    is_accurate: bool


def _normalize_power_guard_args(
    dim: int,
    kernel_type: str,
    n_terms: int | None,
    tol: float,
    max_radius_factor: float | None,
    dtype: Any,
) -> tuple[int, str, int, float, float, float]:
    """Validate shared inputs for unwindowed power-series accuracy guards."""
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    dim_i = int(dim)
    if dim_i not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    if not isinstance(kernel_type, str):
        raise ValueError(
            f"kernel_type must be 'Helmholtz' or 'Yukawa', got {kernel_type!r}"
        )
    canonical = _SUPPORTED_POWER_SERIES_KERNELS.get(kernel_type.lower())
    if canonical is None:
        raise ValueError(
            f"kernel_type must be 'Helmholtz' or 'Yukawa', got {kernel_type!r}"
        )
    if n_terms is None:
        n_t = HIGHEST_POWER + 2 if dim_i == 3 else HIGHEST_POWER // 2 + 1
    else:
        if isinstance(n_terms, bool) or not isinstance(
            n_terms, (int, np.integer)
        ):
            raise ValueError(f"n_terms must be a positive int, got {n_terms!r}")
        n_t = int(n_terms)
        if n_t < 1:
            raise ValueError(f"n_terms must be >= 1, got {n_terms!r}")
    if isinstance(tol, bool) or not isinstance(tol, numbers.Real):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    tol_f = float(tol)
    if not (math.isfinite(tol_f) and 0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    if max_radius_factor is None:
        rho = 2.0 * math.sqrt(float(dim_i))
    else:
        if isinstance(max_radius_factor, bool) or not isinstance(
            max_radius_factor, numbers.Real
        ):
            raise ValueError(
                "max_radius_factor must be finite positive, "
                f"got {max_radius_factor!r}"
            )
        rho = float(max_radius_factor)
        if not (math.isfinite(rho) and rho > 0.0):
            raise ValueError(
                "max_radius_factor must be finite positive, "
                f"got {max_radius_factor!r}"
            )
    dt = np.dtype(dtype)
    if dt.kind not in ("f", "c"):
        raise ValueError(
            f"dtype must be floating or complex, got {dtype!r}"
        )
    eps = float(np.finfo(dt).eps)
    return dim_i, canonical, n_t, tol_f, rho, eps


def _series_truncation_and_condition(
    dim: int, z: float, n_terms: int
) -> tuple[float, float]:
    """Compute overflow-free ``(truncation, condition)`` at argument ``z``."""
    if z == 0.0:
        return 0.0, 1.0
    if dim == 3:
        log_z = math.log(z)
        inc_logs = [
            n * log_z - math.lgamma(n + 1) for n in range(n_terms)
        ]
        if max(inc_logs) > _LOG_OVERFLOW_GUARD:
            cond = math.inf
        else:
            cond = math.fsum(math.exp(v) for v in inc_logs)
        n_peak = max(n_terms, math.floor(z))
        peak_log = n_peak * log_z - math.lgamma(n_peak + 1)
        if peak_log > _LOG_OVERFLOW_GUARD:
            return math.inf, cond
        trunc = 0.0
        n = n_terms
        while True:
            lv = n * log_z - math.lgamma(n + 1)
            term = math.exp(lv) if lv > -745.0 else 0.0
            trunc += term
            if n >= n_peak and (term == 0.0 or term <= 1e-17 * trunc):
                break
            n += 1
        return trunc, cond

    half_z = 0.5 * z
    log_hz = math.log(half_z)
    inc_logs = [
        2.0 * (m * log_hz - math.lgamma(m + 1)) for m in range(n_terms)
    ]
    if max(inc_logs) > _LOG_OVERFLOW_GUARD:
        cond = math.inf
    else:
        cond = math.fsum(math.exp(v) for v in inc_logs)
    m_peak = max(n_terms, math.floor(half_z))
    peak_log = 2.0 * (m_peak * log_hz - math.lgamma(m_peak + 1))
    if peak_log > _LOG_OVERFLOW_GUARD:
        return math.inf, cond
    trunc = 0.0
    m = n_terms
    while True:
        lv = 2.0 * (m * log_hz - math.lgamma(m + 1))
        term = math.exp(lv) if lv > -745.0 else 0.0
        trunc += term
        if m >= m_peak and (term == 0.0 or term <= 1e-17 * trunc):
            break
        m += 1
    return trunc, cond


def _solve_max_safe_theta(
    dim: int, n_terms: int, tol: float, rho: float, eps: float
) -> float:
    """Return the largest ``theta = |param| * h`` with total error <= *tol*."""
    if tol <= eps:
        return 0.0

    def _total(theta: float) -> float:
        trunc, cond = _series_truncation_and_condition(
            dim, theta * rho, n_terms
        )
        return trunc + eps * cond

    lo, hi = 0.0, 1.0
    while _total(hi) <= tol:
        lo = hi
        hi *= 2.0
        if hi > 1e6:
            break
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _total(mid) <= tol:
            lo = mid
        else:
            hi = mid
    return lo


def max_power_series_theta(
    dim: int,
    kernel_type: str,
    *,
    n_terms: int | None = None,
    tol: float = 1e-10,
    max_radius_factor: float | None = None,
    dtype: Any = np.float64,
) -> float:
    """Return the largest safe ``|param| * box_extent`` for unwindowed powers.

    Beyond this ceiling, either series truncation after *n_terms* terms or
    floating-point cancellation across the List-1 neighborhood exceeds *tol*
    and callers should switch to windowed RKE tables.
    """
    dim_i, _canonical, n_t, tol_f, rho, eps = _normalize_power_guard_args(
        dim, kernel_type, n_terms, tol, max_radius_factor, dtype
    )
    return _solve_max_safe_theta(dim_i, n_t, tol_f, rho, eps)


def estimate_power_series_accuracy(
    dim: int,
    kernel_type: str,
    param: complex,
    box_extent: float,
    *,
    n_terms: int | None = None,
    tol: float = 1e-10,
    max_radius_factor: float | None = None,
    dtype: Any = np.float64,
) -> PowerSeriesAccuracyEstimate:
    """Estimate truncation and cancellation error for unwindowed power tables.

    Evaluates the worst-case List-1 neighborhood argument
    ``z = |param| * box_extent * max_radius_factor`` for a 2D or 3D
    Helmholtz or Yukawa power-term expansion of *n_terms* stored terms.
    """
    dim_i, canonical, n_t, tol_f, rho, eps = _normalize_power_guard_args(
        dim, kernel_type, n_terms, tol, max_radius_factor, dtype
    )
    if isinstance(param, bool) or not isinstance(param, numbers.Complex):
        raise ValueError(
            f"param must be a finite nonzero scalar, got {param!r}"
        )
    pc = complex(param)
    if not (math.isfinite(pc.real) and math.isfinite(pc.imag)) or abs(pc) == 0.0:
        raise ValueError(
            f"param must be a finite nonzero scalar, got {param!r}"
        )
    if isinstance(box_extent, bool) or not isinstance(
        box_extent, numbers.Real
    ):
        raise ValueError(
            f"box_extent must be finite positive, got {box_extent!r}"
        )
    h = float(box_extent)
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError(
            f"box_extent must be finite positive, got {box_extent!r}"
        )
    theta = abs(pc) * h
    trunc, cond = _series_truncation_and_condition(dim_i, theta * rho, n_t)
    rounding = eps * cond
    total = trunc + rounding
    max_theta = _solve_max_safe_theta(dim_i, n_t, tol_f, rho, eps)
    accurate = math.isfinite(total) and total <= tol_f
    return PowerSeriesAccuracyEstimate(
        dim=dim_i,
        kernel_type=canonical,
        theta=theta,
        max_radius_factor=rho,
        n_terms=n_t,
        tol=tol_f,
        truncation_estimate=trunc,
        cancellation_condition=cond,
        rounding_estimate=rounding,
        total_estimate=total,
        max_safe_theta=max_theta,
        is_accurate=accurate,
    )


def validate_power_series_accuracy(
    dim: int,
    kernel_type: str,
    param: complex,
    box_extent: float,
    *,
    n_terms: int | None = None,
    tol: float = 1e-10,
    max_radius_factor: float | None = None,
    dtype: Any = np.float64,
) -> PowerSeriesAccuracyEstimate:
    """Validate that unwindowed power tables meet *tol*, else raise ``ValueError``.

    Guards against silent accuracy loss from power-series truncation or
    catastrophic floating-point cancellation when ``|param| * box_extent`` is
    large.  When the requested tolerance cannot be met, raises a
    :class:`ValueError` recommending windowed RKE tables or a smaller box.
    """
    est = estimate_power_series_accuracy(
        dim, kernel_type, param, box_extent,
        n_terms=n_terms, tol=tol, max_radius_factor=max_radius_factor,
        dtype=dtype,
    )
    if not est.is_accurate:
        raise ValueError(
            f"Unwindowed {est.dim}D {est.kernel_type} power-series table "
            f"cannot meet tol={est.tol:.2e} with n_terms={est.n_terms} at "
            f"|param|*box_extent={est.theta:.4g} "
            f"(max safe ceiling: {est.max_safe_theta:.4g}; "
            f"truncation~{est.truncation_estimate:.2e}, "
            f"cancellation_cond~{est.cancellation_condition:.2e}, "
            f"rounding~{est.rounding_estimate:.2e}). "
            "Use windowed RKE tables (volumential.tables.windowed_rke) "
            "or reduce box_extent."
        )
    return est
