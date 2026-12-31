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
    except (OverflowError, TypeError, ValueError) as exc:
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


def _require_deriv_spec(
    dim: int, deriv_axis: Any = None, deriv_kind: Any = None
) -> tuple[int | None, str | None]:
    """Validate and normalize ``(deriv_axis, deriv_kind)`` for windowed RKE."""
    if deriv_axis is None:
        if deriv_kind is not None:
            raise ValueError(
                "deriv_kind requires deriv_axis to be specified, "
                f"got deriv_kind={deriv_kind!r}"
            )
        return None, None
    axis = _require_integer("deriv_axis", deriv_axis, minimum=0)
    if axis >= dim:
        raise ValueError(
            f"deriv_axis must be in 0..{dim - 1} for {dim}D, got {deriv_axis!r}"
        )
    kind = "target" if deriv_kind is None else str(deriv_kind)
    if kind not in ("target", "source"):
        raise ValueError(
            f"deriv_kind must be 'target' or 'source', got {deriv_kind!r}"
        )
    return axis, kind


def _parse_windowed_kernel_name(
    dim: int,
    kernel_type: str,
    deriv_axis: Any = None,
    deriv_kind: Any = None,
) -> tuple[str, int | None, str | None]:
    """Parse ``kernel_type`` (e.g. ``'Yukawa-Dx'`` or ``'Helmholtz-SrcDz'``)."""
    name = str(kernel_type)
    parsed_axis: int | None = None
    parsed_kind: str | None = None
    if "-" in name:
        base, _, suffix = name.rpartition("-")
        if suffix in ("Dx", "Dy", "Dz"):
            parsed_axis = ("Dx", "Dy", "Dz").index(suffix)
            parsed_kind = "target"
            name = base
        elif suffix in ("SrcDx", "SrcDy", "SrcDz"):
            parsed_axis = ("SrcDx", "SrcDy", "SrcDz").index(suffix)
            parsed_kind = "source"
            name = base
    if parsed_axis is not None:
        if deriv_axis is not None or deriv_kind is not None:
            req_axis, req_kind = _require_deriv_spec(dim, deriv_axis, deriv_kind)
            if req_axis != parsed_axis or req_kind != parsed_kind:
                raise ValueError(
                    f"kernel_type={kernel_type!r} conflicts with "
                    f"deriv_axis={deriv_axis!r}, deriv_kind={deriv_kind!r}"
                )
        axis, kind = _require_deriv_spec(dim, parsed_axis, parsed_kind)
        return name, axis, kind
    axis, kind = _require_deriv_spec(dim, deriv_axis, deriv_kind)
    return name, axis, kind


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


def _normalized_windowed_deriv_profiles_all(
    dim: int, p_star: int, r: np.ndarray, window_scale: float
) -> np.ndarray:
    """Evaluate radial derivative factors ``(1/r) d/dr psi_m(r)`` jointly.

    Uses the exact shift identity ``(1/r) d/dr psi_m = -psi_{m-1} / (2 t_w)``
    for ``m >= 1`` and closed-form ``E_0`` / ``E_{-1/2}`` for ``m = 0``.
    Returns array of shape ``(p_star, *r.shape)``.
    """
    import scipy.special as sps

    r_arr = np.asarray(r, dtype=np.float64)
    orig_shape = r_arr.shape
    r_flat = r_arr.ravel()
    x = np.maximum((r_flat * r_flat) / (4.0 * window_scale), 1.0e-300)
    out = np.empty((p_star, r_flat.size), dtype=np.float64)

    ex = np.exp(-x)
    if dim == 2:
        out[0] = -ex / (4.0 * window_scale * x)
    else:
        sqrt_x = np.sqrt(x)
        e_mhalf = ex / x + 0.5 * np.sqrt(np.pi) * sps.erfc(sqrt_x) / (x * sqrt_x)
        out[0] = -(window_scale**-1.5) / (4.0 * np.sqrt(np.pi)) * e_mhalf

    if p_star > 1:
        psi_prev = _normalized_windowed_profiles_all(
            dim, p_star - 1, r_flat, window_scale
        )
        out[1:] = -psi_prev / (2.0 * window_scale)
    return out.reshape((p_star, *orig_shape))


def _small_x_deriv_remainder_series(
    dim: int,
    zeta: complex,
    decay: np.complex128,
    window_scale: float,
    p_star: int,
    coefficients: np.ndarray,
    r_small: np.ndarray,
) -> np.ndarray:
    """Evaluate smooth ``S(r) = R'(r) / r`` for small ``x = r^2 / (4 t_w)``.

    All singular ``r^{-3}``, ``r^{-2}``, ``r^{-1}``, and ``ln(r)`` terms cancel
    analytically between ``G'(r)/r`` and the windowed channels, leaving a
    rapidly convergent cancellation-free power series valid down to ``r = 0``.
    """
    r_arr = np.asarray(r_small, dtype=np.float64)
    x = (r_arr * r_arr) / (4.0 * window_scale)
    z_tw = complex(zeta) * window_scale
    n_series = 28

    if dim == 2:
        inv_8pi_tw = 1.0 / (8.0 * np.pi * window_scale)
        log_alpha_sqtw = np.log(decay * np.sqrt(window_scale))
        acc = np.zeros(r_arr.shape, dtype=np.complex128)
        # Matched k = 1..p_star-1 terms (ln r cancelled identically)
        harm = 0.0
        term = np.full(r_arr.shape, z_tw, dtype=np.complex128)
        for k in range(1, p_star):
            harm += 1.0 / k
            if k > 1:
                term = term * (z_tw * x) / (k * (k - 1))
            acc += term * (harm - _EULER_GAMMA - 2.0 * log_alpha_sqtw)
        # Unmatched k >= p_star terms from G'(r)/r (smooth O(x^{p_star-1}))
        nonzero = r_arr > 0.0
        if np.any(nonzero):
            r_nz = r_arr[nonzero]
            x_nz = x[nonzero]
            log_ar2 = np.log(0.5 * decay * r_nz)
            # w_k = (z_tw)^k * x^{k-1} / (k!)^2
            w_k = np.full(r_nz.shape, z_tw, dtype=np.complex128)
            for j in range(2, p_star + 1):
                w_k = w_k * (z_tw * x_nz) / (j * j)
            harm_k = harm
            sub_acc = np.zeros(r_nz.shape, dtype=np.complex128)
            for k in range(p_star, p_star + n_series):
                harm_k += 1.0 / k
                if k > p_star:
                    w_k = w_k * (z_tw * x_nz) / (k * k)
                delta = w_k * (2.0 * k * (harm_k - _EULER_GAMMA - log_ar2) - 1.0)
                sub_acc += delta
                if float(np.max(np.abs(delta))) <= 1.0e-17 * max(
                    1.0, float(np.max(np.abs(sub_acc)))
                ):
                    break
            acc[nonzero] += sub_acc
        # Non-log series from -G_sing'(r)/r:
        # sum_j (-x)^j / j! * sum_{m!=j+1} c_m / (m - j - 1)
        m_idx = np.arange(p_star, dtype=np.int64)
        xj = np.ones(r_arr.shape, dtype=np.float64)
        for j in range(n_series):
            if j > 0:
                xj = xj * (-x) / j
            mask = m_idx != (j + 1)
            denom = (m_idx[mask] - j - 1).astype(np.float64)
            c_j = np.sum(coefficients[mask] / denom)
            delta = xj * c_j
            acc += delta
            if j >= 2 and float(np.max(np.abs(delta))) <= 1.0e-17 * max(
                1.0, float(np.max(np.abs(acc)))
            ):
                break
        return inv_8pi_tw * acc

    # 3D: G'(r)/r smooth odd-n (n >= 3) + unmatched even-n (n >= 2*p_star) terms
    ar = decay * r_arr
    ar2 = ar * ar
    acc = np.zeros(r_arr.shape, dtype=np.complex128)
    # Odd n = 2*k + 3 >= 3: -1/(4*pi) * (-decay)^3 * (1 - n) / n! * (-ar)^{2k}
    odd_term = np.full(r_arr.shape, -(decay**3) / 6.0, dtype=np.complex128)
    for k in range(n_series):
        n = 2 * k + 3
        if k > 0:
            odd_term = odd_term * ar2 / ((n - 1) * n)
        delta = -(1.0 - n) * odd_term / (4.0 * np.pi)
        acc += delta
        if k >= 2 and float(np.max(np.abs(delta))) <= 1.0e-17 * max(
            1.0, float(np.max(np.abs(acc)))
        ):
            break
    # Even n = 2*m >= 2*p_star: -1/(4*pi) * (-decay)^n * r^{n-3} * (1 - n) / n!
    nonzero = r_arr > 0.0
    if np.any(nonzero):
        r_nz = r_arr[nonzero]
        ar2_nz = ar2[nonzero]
        n0 = 2 * p_star
        even_term = (decay**n0) * (r_nz ** (n0 - 3))
        fact = 1.0
        for j in range(2, n0 + 1):
            fact *= j
        even_term = even_term / fact
        sub_acc = np.zeros(r_nz.shape, dtype=np.complex128)
        for k in range(n_series):
            n = n0 + 2 * k
            if k > 0:
                even_term = even_term * ar2_nz / ((n - 1) * n)
            delta = -(1.0 - n) * even_term / (4.0 * np.pi)
            sub_acc += delta
            if k >= 2 and float(np.max(np.abs(delta))) <= 1.0e-17 * max(
                1.0, float(np.max(np.abs(sub_acc)))
            ):
                break
        acc[nonzero] += sub_acc
    # Smooth series from -G_sing'(r)/r:
    # (1 / (16 * pi * sqrt(pi) * t_w^{3/2})) * sum_j (-x)^j/j! * sum_m c_m/(m-j-1.5)
    pref3 = 1.0 / (16.0 * np.pi * np.sqrt(np.pi) * (window_scale**1.5))
    m_arr = np.arange(p_star, dtype=np.float64)
    xj = np.ones(r_arr.shape, dtype=np.float64)
    for j in range(n_series):
        if j > 0:
            xj = xj * (-x) / j
        c_j = np.sum(coefficients / (m_arr - j - 1.5))
        delta = pref3 * xj * c_j
        acc += delta
        if j >= 2 and float(np.max(np.abs(delta))) <= 1.0e-17 * max(
            1.0, float(np.max(np.abs(acc)))
        ):
            break
    return acc


def windowed_deriv_remainder_profile(
    dim: int,
    zeta: complex,
    kernel_deriv_radial: _RadialProfile,
    window_scale: float,
    p_star: int,
) -> _RadialProfile:
    """Radial factor ``S(r) = R'(r) / r`` of the smooth remainder derivative.

    Satisfies ``d/dx_a R(||x - y||) = (x_a - y_a) * S(||x - y||)``. Switches to
    an analytically cancelled power series for ``r^2 / (4 t_w) < 0.1`` so there
    is no ``1/r^3``, ``1/r^2``, or ``ln(r)`` cancellation near ``r = 0``.
    """
    dim = _require_dimension(dim)
    p_star = _require_integer("p_star", p_star, minimum=1)
    t_w = _require_finite_positive("window_scale", window_scale)
    zeta = _require_finite_nonzero_zeta(zeta)

    prefactor = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coefficients = _windowed_coefficients(zeta * t_w, p_star)
    decay = _selected_decay_root(zeta)
    scaled_coeffs = prefactor * coefficients
    x_switch = 0.4

    def deriv_remainder_radial(r):
        r_arr = np.asarray(r, dtype=np.float64)
        orig_shape = r_arr.shape
        r_flat = r_arr.ravel()
        x = (r_flat * r_flat) / (4.0 * t_w)
        small = x < x_switch
        res = np.empty(r_flat.size, dtype=np.complex128)
        if np.any(small):
            res[small] = _small_x_deriv_remainder_series(
                dim, zeta, decay, t_w, p_star, coefficients, r_flat[small]
            )
        if np.any(~small):
            r_big = r_flat[~small]
            dpsi = _normalized_windowed_deriv_profiles_all(dim, p_star, r_big, t_w)
            ch_sum = np.tensordot(scaled_coeffs, dpsi, axes=(0, 0))
            res[~small] = np.asarray(kernel_deriv_radial(r_big)) - ch_sum
        out = res.reshape(orig_shape)
        if np.isscalar(r) or r_arr.ndim == 0:
            return np.asarray(out).item()
        return out

    return deriv_remainder_radial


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


def _real_parameter_unit_kernel_deriv(
    dim: int, kernel_type: str, theta: float
) -> tuple[complex, Any, _RadialProfile]:
    """Return ``(zeta_unit, result_dtype, unit_kernel_deriv_radial)`` on ``[0,1]^d``.

    The radial derivative factor satisfies ``d/dx_a G(r) = (x_a - y_a) * f(r)``.
    """
    import scipy.special as sps

    if kernel_type == "Yukawa":
        zeta_unit = complex(theta * theta)
        result_dtype = np.float64
        if dim == 2:
            return (
                zeta_unit,
                result_dtype,
                lambda r: -theta
                * sps.k1(theta * np.asarray(r))
                / (2.0 * np.pi * np.asarray(r)),
            )
        return (
            zeta_unit,
            result_dtype,
            lambda r: -(1.0 + theta * np.asarray(r))
            * np.exp(-theta * np.asarray(r))
            / (4.0 * np.pi * np.asarray(r) ** 3),
        )
    if kernel_type == "Helmholtz":
        zeta_unit = complex(-(theta * theta))
        result_dtype = np.complex128
        if dim == 2:
            return (
                zeta_unit,
                result_dtype,
                lambda r: -0.25j
                * theta
                * sps.hankel1(1, theta * np.asarray(r))
                / np.asarray(r),
            )
        return (
            zeta_unit,
            result_dtype,
            lambda r: -(1.0 - 1j * theta * np.asarray(r))
            * np.exp(1j * theta * np.asarray(r))
            / (4.0 * np.pi * np.asarray(r) ** 3),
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


def damped_kernel_deriv_radial(dim: int, zeta: complex) -> _RadialProfile:
    """Radial derivative factor ``G'(r) / r`` for complex frequency ``zeta``."""
    import scipy.special as sps

    dim = _require_dimension(dim)
    zeta = _require_finite_nonzero_zeta(zeta)
    decay = _selected_decay_root(zeta)
    if dim == 2:
        return lambda r: (
            -decay
            * sps.kv(1, decay * np.asarray(r, dtype=np.complex128))
            / (2.0 * np.pi * np.asarray(r))
        )
    return lambda r: (
        -(1.0 + decay * np.asarray(r))
        * np.exp(-decay * np.asarray(r))
        / (4.0 * np.pi * np.asarray(r) ** 3)
    )


# }}}
