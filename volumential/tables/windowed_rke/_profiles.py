# SPDX-License-Identifier: MIT
"""Constants, exceptions, validation, and radial profiles for windowed RKE."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


if TYPE_CHECKING:
    from volumential.tables.table import NearFieldInteractionTable

_RadialProfile = Callable[[Any], Any]
_AssemblyResult = tuple["NearFieldInteractionTable", dict[str, Any]]

_EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992
_EXPINT_CF_MAX_ITERATIONS = 500
_REAL_TABLE_IMAG_REL_TOL = 1.0e-12
_CHANNEL_CACHE_FORMAT_VERSION = 2

#: Relative tolerance on the closed coverage disk ``|zeta| <= (Theta / b)^2``.
WINDOW_COVERAGE_RELATIVE_TOLERANCE = 1.0e-12

#: Highest order the table manager's automatic builder assembles this way. It is
#: the highest one whose tables were measured against references.
MAX_AUTOMATIC_WINDOWED_ORDER = 8

#: Largest ``|parameter| * box_extent`` the automatic builder assembles, and
#: the ``window_theta`` it assembles with.
AUTOMATIC_WINDOW_THETA = 16.0

#: ``provenance_method`` of the tables :func:`build_windowed_table` makes.
WINDOWED_PROVENANCE_METHOD = "windowed_rke"


class RKEAssemblyError(RuntimeError):
    """Base exception for refused RKE near-field table assemblies."""


class RKEWindowCoverageError(RKEAssemblyError):
    """Raised when ``|zeta|^{1/2} * b`` exceeds the declared ``window_theta``."""


class RKEWindowConditioningError(RKEAssemblyError):
    """Raised when windowed recombination condition number exceeds limit."""


class RKEParameterRangeError(RKEAssemblyError):
    """Raised when ``|parameter| * b`` is above the limit of an unwindowed
    assembly at the requested tolerance."""


class RKEQuadratureError(RKEAssemblyError):
    """Raised when an unwindowed remainder is not integrated to tolerance."""


# {{{ input validation helpers


def _require_integer(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if ival != value or ival < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return ival


def _require_dimension(dim: Any) -> int:
    d = _require_integer("dim", dim, minimum=2)
    if d not in (2, 3):
        raise ValueError(f"windowed RKE supports dim in (2, 3), got {dim!r}")
    return d


def _require_dim_q_order(dim: Any, q_order: Any) -> tuple[int, int]:
    return (
        _require_dimension(dim),
        _require_integer("q_order", q_order, minimum=1),
    )


def _require_finite_positive(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive real number, got {value!r}")
    fval = float(value)
    if not (np.isfinite(fval) and fval > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return fval


def _require_finite_nonzero_zeta(zeta: complex) -> complex:
    z = complex(zeta)
    if not (np.isfinite(z.real) and np.isfinite(z.imag)) or z == 0.0:
        raise ValueError("zeta must be finite and nonzero")
    return z


def _box_extent(root_extent: float, source_box_level: int) -> float:
    return _require_finite_positive(
        "box_extent", float(root_extent) * 0.5**source_box_level
    )


def _basis_l1_norms_1d(q_order: int, extent: float) -> np.ndarray:
    """1D L1 norms of the Gauss-Legendre cardinal basis on ``[0, extent]``."""
    q = _require_integer("q_order", q_order, minimum=1)
    h = _require_finite_positive("extent", extent)
    if q == 1:
        return np.array([h], dtype=np.float64)
    xi = 0.5 * h * (np.polynomial.legendre.leggauss(q)[0] + 1.0)
    bary_w = barycentric_lagrange_weights(xi)
    # Piecewise Gauss-Legendre over subintervals between roots resolves |L_k|
    gl_x, gl_w = np.polynomial.legendre.leggauss(max(16, 2 * q))
    cuts = np.concatenate(([0.0], xi, [h]))
    half = 0.5 * np.diff(cuts)[:, None]
    mid = 0.5 * (cuts[:-1] + cuts[1:])[:, None]
    pts = (mid + half * gl_x[None, :]).ravel()
    wts = (half * gl_w[None, :]).ravel()
    vals = evaluate_lagrange_basis_1d_all(xi, pts, weights=bary_w)
    return np.abs(vals) @ wts


def _basis_l1_norms(table_or_q, extent: float | None = None) -> np.ndarray:
    """Tensor-product L1 norms of the cardinal basis (1D if *extent* given)."""
    if extent is not None:
        return _basis_l1_norms_1d(int(table_or_q), float(extent))
    norms_1d = _basis_l1_norms_1d(
        int(table_or_q.quad_order), float(table_or_q.source_box_extent)
    )
    dim = int(table_or_q.dim)
    prod = norms_1d
    for _ in range(dim - 1):
        prod = np.multiply.outer(prod, norms_1d)
    return prod.ravel()


# }}}


# {{{ windowed channel profiles (joint vectorized evaluation)


def _generalized_exponential_integral_cf(
    order: float, x: np.ndarray
) -> np.ndarray:
    """Evaluate ``E_order(x)`` for ``x > 1`` via Lentz continued fraction."""
    order = float(order)
    x = np.asarray(x, dtype=np.float64)
    tiny = 1.0e-300
    b = x + order
    c = np.full_like(x, 1.0 / tiny)
    d = 1.0 / b
    value = d.copy()
    for iteration in range(1, _EXPINT_CF_MAX_ITERATIONS + 1):
        num = -iteration * (iteration + order - 1.0)
        b = b + 2.0
        d = b + num * d
        d = np.where(np.abs(d) < tiny, tiny, d)
        c = b + num / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        update = d * c
        value = value * update
        if np.all(np.abs(update - 1.0) <= 8.0 * np.finfo(float).eps):
            return np.exp(-x) * value
    raise RuntimeError("generalized exponential-integral CF did not converge")


def _normalized_windowed_profiles_all(
    dim: int, p_star: int, r: np.ndarray, window_scale: float
) -> np.ndarray:
    """Evaluate all normalized channels ``psi_0..psi_{p_star-1}`` jointly.

    Computes ``erfc`` and ``exp`` once in 3D and shares recurrences across all
    ``p_star`` channels. Returns array of shape ``(p_star, *r.shape)``.
    """
    import scipy.special as sps

    r_arr = np.asarray(r, dtype=np.float64)
    orig_shape = r_arr.shape
    r_flat = r_arr.ravel()
    x = np.maximum((r_flat * r_flat) / (4.0 * window_scale), 1.0e-300)
    out = np.empty((p_star, r_flat.size), dtype=np.float64)

    if dim == 2:
        for m in range(p_star):
            out[m] = 0.5 * sps.expn(m + 1, x)
        return out.reshape((p_star, *orig_shape))

    # 3D: z_0 = sqrt(pi) * erfc(sqrt(x)) / sqrt(x)
    # Small x <= 1: upward recurrence z_m = (exp(-x) - x * z_{m-1}) / (m - 0.5)
    # Large x > 1: bidirectional Olver/Miller stability from crossover
    #   m_star = clip(floor(x - 0.5), 1, p_star - 1): evaluate CF at m_star,
    #   step downward for m < m_star ((m-0.5)/x <= 1) and upward for m > m_star
    #   (x/(m+0.5) < 1) so every recurrence step is strictly contractive.
    scale = (window_scale**-0.5) / (2.0 * np.sqrt(np.pi))
    sqrt_x = np.sqrt(x)
    z0 = np.sqrt(np.pi) * sps.erfc(sqrt_x) / sqrt_x
    out[0] = scale * z0
    if p_star == 1:
        return out.reshape((p_star, *orig_shape))

    large = x > 1.0
    small = ~large
    if np.any(small):
        xs = x[small]
        ex_s = np.exp(-xs)
        cur = z0[small]
        for m in range(1, p_star):
            cur = (ex_s - xs * cur) / (m - 0.5)
            out[m, small] = scale * cur
    if np.any(large):
        large_idx = np.flatnonzero(large)
        xl = x[large_idx]
        ex_l = np.exp(-xl)
        m_stars = np.clip(np.floor(xl - 0.5).astype(np.int64), 1, p_star - 1)
        for ms in np.unique(m_stars):
            sub = m_stars == ms
            sub_idx = large_idx[sub]
            xm, exm = xl[sub], ex_l[sub]
            cur0 = _generalized_exponential_integral_cf(float(ms) + 0.5, xm)
            out[ms, sub_idx] = scale * cur0
            cur = cur0
            for m in range(int(ms), 1, -1):
                cur = (exm - (m - 0.5) * cur) / xm
                out[m - 1, sub_idx] = scale * cur
            cur = cur0
            for m in range(int(ms), p_star - 1):
                cur = (exm - xm * cur) / (m + 0.5)
                out[m + 1, sub_idx] = scale * cur
    return out.reshape((p_star, *orig_shape))


def windowed_channel_profile(
    dim: int, m: int, window_scale: float
) -> _RadialProfile:
    """Radial profile ``chi_m(r)`` of the physical windowed channel."""
    dim = _require_dimension(dim)
    m = _require_integer("m", m, minimum=0)
    t_w = _require_finite_positive("window_scale", window_scale)
    factor = t_w**m

    def profile(r):
        r_arr = np.asarray(r, dtype=np.float64)
        vals = (
            factor * _normalized_windowed_profiles_all(dim, m + 1, r_arr, t_w)[m]
        )
        return float(vals) if (np.isscalar(r) or r_arr.ndim == 0) else vals

    return profile


def _selected_decay_root(zeta: complex) -> np.complex128:
    decay = np.complex128(np.sqrt(np.complex128(zeta)))
    if decay.real < 0.0 or (decay.real == 0.0 and decay.imag > 0.0):
        decay = -decay
    return decay


def _windowed_coefficients(scaled_zeta: complex, p_star: int) -> np.ndarray:
    coeffs = np.empty(p_star, dtype=np.complex128)
    val = np.complex128(1.0)
    for m in range(p_star):
        coeffs[m] = val
        val = val * (-complex(scaled_zeta)) / (m + 1)
    return coeffs


def windowed_remainder_profile(
    dim: int,
    zeta: complex,
    kernel_radial: _RadialProfile,
    window_scale: float,
    p_star: int,
) -> _RadialProfile:
    """Radial profile of the smooth windowed remainder ``R(r)``.

    Evaluates all ``p_star`` channels jointly in a single vectorized pass and
    supplies the analytic removable limit at ``r = 0``.
    """
    dim = _require_dimension(dim)
    p_star = _require_integer("p_star", p_star, minimum=1)
    t_w = _require_finite_positive("window_scale", window_scale)
    zeta = _require_finite_nonzero_zeta(zeta)

    prefactor = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coefficients = _windowed_coefficients(zeta * t_w, p_star)
    decay = _selected_decay_root(zeta)

    if dim == 2:
        origin_value = (-np.log(decay * np.sqrt(t_w)) - 0.5 * _EULER_GAMMA) / (
            2.0 * np.pi
        )
        for m in range(1, p_star):
            origin_value -= prefactor * coefficients[m] / (2.0 * m)
    else:
        origin_value = (-decay + 1.0 / np.sqrt(np.pi * t_w)) / (4.0 * np.pi)
        for m in range(1, p_star):
            origin_value -= (
                prefactor
                * coefficients[m]
                / (2.0 * np.sqrt(np.pi * t_w) * (m - 0.5))
            )

    scaled_coeffs = prefactor * coefficients  # (p_star,)

    def remainder_radial(r):
        r_arr = np.asarray(r, dtype=np.float64)
        at_origin = r_arr == 0.0
        safe_r = np.where(at_origin, 1.0, r_arr)
        psi_all = _normalized_windowed_profiles_all(dim, p_star, safe_r, t_w)
        channel_sum = np.tensordot(scaled_coeffs, psi_all, axes=(0, 0))
        res = np.asarray(kernel_radial(safe_r)) - channel_sum
        res = np.where(at_origin, origin_value, res)
        if np.isscalar(r) or r_arr.ndim == 0:
            return np.asarray(res).item()
        return res

    return remainder_radial


def _real_parameter_unit_kernel(
    dim: int, kernel_type: str, theta: float
) -> tuple[complex, Any, _RadialProfile]:
    """Return ``(zeta_unit, result_dtype, unit_kernel_radial)`` on ``[0, 1]^d``."""
    import scipy.special as sps

    if kernel_type == "Yukawa":
        zeta_unit = complex(theta * theta)
        result_dtype = np.float64
        if dim == 2:
            return (
                zeta_unit,
                result_dtype,
                lambda r: sps.k0(theta * np.asarray(r)) / (2.0 * np.pi),
            )
        return (
            zeta_unit,
            result_dtype,
            lambda r: np.exp(-theta * np.asarray(r))
            / (4.0 * np.pi * np.asarray(r)),
        )
    if kernel_type == "Helmholtz":
        zeta_unit = complex(-(theta * theta))
        result_dtype = np.complex128
        if dim == 2:
            return (
                zeta_unit,
                result_dtype,
                lambda r: 0.25j * sps.hankel1(0, theta * np.asarray(r)),
            )
        return (
            zeta_unit,
            result_dtype,
            lambda r: np.exp(1j * theta * np.asarray(r))
            / (4.0 * np.pi * np.asarray(r)),
        )
    raise NotImplementedError("windowed RKE assembly supports Helmholtz and Yukawa")


def damped_kernel_radial(dim: int, zeta: complex) -> _RadialProfile:
    """Radial kernel profile for a complex squared frequency ``zeta``."""
    import scipy.special as sps

    dim = _require_dimension(dim)
    zeta = _require_finite_nonzero_zeta(zeta)
    decay = _selected_decay_root(zeta)
    if dim == 2:
        return lambda r: (
            sps.kv(0, decay * np.asarray(r, dtype=np.complex128)) / (2.0 * np.pi)
        )
    return lambda r: (
        np.exp(-decay * np.asarray(r)) / (4.0 * np.pi * np.asarray(r))
    )


# }}}
