"""Kernel-splitting definitions for Dual-Space Multilevel Kernel-Splitting (DMK).

Each kernel family decomposes a free-space Green's function :math:`G` into a
smooth long-range part :math:`W_\\sigma` and a rapidly decaying short-range
residual :math:`G_{\\mathrm{local}}(\\cdot; \\sigma)` satisfying

.. math::

    G(\\mathbf{r}) = W_\\sigma(\\mathbf{r})
    + G_{\\mathrm{local}}(\\mathbf{r}; \\sigma),

with multilevel difference kernels
:math:`D_\\ell = W_{\\sigma_f} - W_{\\sigma_c} = G_{\\mathrm{local}}(\\sigma_c)
- G_{\\mathrm{local}}(\\sigma_f)` telescoping identically to

.. math::

    G_{\\mathrm{root}}(\\sigma_{\\mathrm{root}})
    + \\sum_{\\ell=0}^{L-1} D_\\ell(\\sigma_\\ell, 2\\sigma_\\ell)
    + G_{\\mathrm{local}}(\\sigma_{\\mathrm{leaf}})
    = G.

Fourier transform convention
----------------------------
All Fourier symbols use the non-unitary angular-frequency convention

.. math::

    \\hat{f}(\\mathbf{k}) = \\int_{\\mathbb{R}^d} f(\\mathbf{r})
        e^{-i \\mathbf{k} \\cdot \\mathbf{r}} \\, d\\mathbf{r},
    \\qquad
    f(\\mathbf{r}) = \\frac{1}{(2\\pi)^d} \\int_{\\mathbb{R}^d}
        \\hat{f}(\\mathbf{k}) e^{i \\mathbf{k} \\cdot \\mathbf{r}} \\, d\\mathbf{k},

so that a discrete plane-wave sum with 1D quadrature weights ``w_1d``
reconstructs :math:`f(\\mathbf{r})` via

.. math::

    f(\\mathbf{r}) \\approx \\sum_{\\mathbf{k}}
        \\frac{w_{\\mathbf{k}}}{(2\\pi)^d} \\hat{f}(\\mathbf{k})
        e^{i \\mathbf{k} \\cdot \\mathbf{r}},
    \\qquad
    w_{\\mathbf{k}} = \\prod_{\\alpha=1}^d w_{1\\mathrm{d}}(k_\\alpha).
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import (
    erf,
    erfc,
    erfcx,
    exp1,
    hankel1,
    i0e,
    j0,
    jv,
    k0,
)


_EULER_GAMMA = 0.577215664901532860606512090082402431
_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_PI = 1.0 / math.pi
_INV_2PI = 1.0 / (2.0 * math.pi)
_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_8PI = 1.0 / (8.0 * math.pi)
_INV_2PI_32 = 1.0 / ((2.0 * math.pi) ** 1.5)

# Precomputed Gauss-Legendre nodes/weights on [-1, 1] for internal 1D integrals.
_GL32_X, _GL32_W = leggauss(32)
_GL48_X, _GL48_W = leggauss(48)

# Precomputed degree-24 Chebyshev nodes and DCT matrix for radial FT tables.
_CHEB_DEG = 24
_CHEB_THETA = (2.0 * np.arange(_CHEB_DEG, dtype=np.float64) + 1.0) * (
    math.pi / (2.0 * _CHEB_DEG)
)
_CHEB_X = np.cos(_CHEB_THETA)
_CHEB_COS_MAT_T = np.ascontiguousarray(
    np.cos(np.arange(_CHEB_DEG, dtype=np.float64)[:, None] * _CHEB_THETA[None, :]).T
)

# Precomputed harmonic numbers H_m = sum_{j=1}^m 1/j for small-r Y_0 expansion.
_Y0_SERIES_TERMS = 10
_Y0_COEFFS = tuple(
    ((-1) ** m) * sum(1.0 / j for j in range(1, m + 1)) / (math.factorial(m) ** 2)
    for m in range(1, _Y0_SERIES_TERMS + 1)
)
_E1_SERIES_COEFFS = tuple(
    ((-1) ** n) / (n * math.factorial(n)) for n in range(1, _Y0_SERIES_TERMS + 1)
)


def _validate_dim(dim: int) -> int:
    """Validate that *dim* is 2 or 3."""
    if dim not in (2, 3):
        raise ValueError(f"DMK kernels support dim in (2, 3), got {dim!r}")
    return int(dim)


def _validate_positive(value: float, name: str) -> float:
    """Validate that *value* is a finite positive float."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return val


def _validate_dx(dx: np.ndarray, dim: int) -> np.ndarray:
    """Validate and return displacement array of shape ``(dim, N)``."""
    arr = np.asarray(dx, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != dim:
        raise ValueError(f"dx must have shape ({dim}, N), got {arr.shape}")
    return arr


def _validate_k_grid(
    k_grid: tuple[np.ndarray, ...], dim: int
) -> tuple[np.ndarray, ...]:
    """Validate and broadcast a ``dim``-tuple of Fourier coordinate arrays."""
    if len(k_grid) != dim:
        raise ValueError(f"k_grid must have length {dim}, got {len(k_grid)}")
    return tuple(np.broadcast_arrays(*(np.asarray(c, dtype=np.float64) for c in k_grid)))


def _validate_diff_args(
    k_grid: tuple[np.ndarray, ...],
    dim: int,
    sigma_fine: float,
    sigma_coarse: float,
) -> tuple[tuple[np.ndarray, ...], float, float]:
    """Validate difference-symbol arguments and enforce ``sigma_coarse > sigma_fine``."""
    ks = _validate_k_grid(k_grid, dim)
    sf = _validate_positive(sigma_fine, "sigma_fine")
    sc = _validate_positive(sigma_coarse, "sigma_coarse")
    if sc <= sf:
        raise ValueError("sigma_coarse must be strictly greater than sigma_fine")
    return ks, sf, sc


def _assemble_isotropic_tensor(
    dim: int,
    vecs: np.ndarray | tuple[np.ndarray, ...],
    diag_val: np.ndarray | float,
    outer_val: np.ndarray | float,
    *,
    dtype: np.dtype | type,
) -> np.ndarray:
    """Assemble ``diag_val * delta_ij + outer_val * vec_i * vec_j``."""
    tail_shape = np.asarray(vecs[0]).shape
    out = np.empty((dim, dim, *tail_shape), dtype=dtype)
    for i in range(dim):
        vi = vecs[i]
        for j in range(dim):
            term = outer_val * (vi * vecs[j])
            if i == j:
                term = diag_val + term
            out[i, j] = term
    return out


def _root_window_params(
    dim: int, sigma_root: float, r_trunc: float
) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth root taper."""
    beta_est = r_trunc / (math.sqrt(dim) * sigma_root)
    beta_win = min(max(beta_est + 0.5, 6.0), 9.0)
    s_win = sigma_root
    r_mid = r_trunc + beta_win * s_win
    r_support = r_mid + beta_win * s_win
    return r_mid, s_win, r_support


def _smooth_even_window(r: np.ndarray, r_mid: float, s_win: float) -> np.ndarray:
    """Evaluate the cancellation-free even erfc taper window."""
    inv = 1.0 / (_SQRT2 * s_win)
    return 0.5 * (erfc((r - r_mid) * inv) - erfc((r + r_mid) * inv))


def _composite_gl_nodes(
    breakpoints: list[float],
    k_max: float,
    sigma_scale: float,
    order: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre nodes/weights resolving both scale and k."""
    gl_x, gl_w = (_GL32_X, _GL32_W) if order == 32 else leggauss(order)
    pts_sorted = sorted(set(breakpoints))
    all_r, all_w = [], []
    for a, b in itertools.pairwise(pts_sorted):
        length = b - a
        if length <= 0.0:
            continue
        n_osc = max(1, math.ceil(length * max(k_max, 0.0) / 20.0))
        n_scl = max(1, math.ceil(length / max(6.0 * sigma_scale, 1e-300)))
        n_sub = max(n_osc, min(n_scl, 64))
        edges = np.linspace(a, b, n_sub + 1)
        left, right = edges[:-1, None], edges[1:, None]
        all_r.append((0.5 * (right - left) * gl_x[None, :] + 0.5 * (right + left)).ravel())
        all_w.append((0.5 * (right - left) * gl_w[None, :]).ravel())
    return np.concatenate(all_r), np.concatenate(all_w)


def _chunked_radial_transform(
    k_arr: np.ndarray,
    r_nodes: np.ndarray,
    weights: np.ndarray,
    basis_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Evaluate ``basis_fn(k * r) @ weights`` in cache-friendly chunks."""
    out = np.empty(k_arr.size, dtype=weights.dtype)
    for start in range(0, k_arr.size, 1024):
        kc = k_arr[start : start + 1024, None] * r_nodes[None, :]
        out[start : start + 1024] = basis_fn(kc) @ weights
    return out


def _spherical_j2(x: np.ndarray) -> np.ndarray:
    """Evaluate spherical Bessel ``j_2(x)`` vectorized and cancellation-free at 0."""
    x2 = x * x
    small = x2 < 1e-2
    xs = np.where(small, 1.0, x)
    inv_x = 1.0 / xs
    inv_x2 = inv_x * inv_x
    direct = (3.0 * inv_x2 - 1.0) * inv_x * np.sin(xs) - 3.0 * inv_x2 * np.cos(xs)
    taylor = (x2 / 15.0) * (1.0 - x2 * ((1.0 / 14.0) - x2 * ((1.0 / 504.0) - x2 / 27720.0)))
    return np.where(small, taylor, direct)


def _radial_basis(
    dim: int, order: int
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Return ``(basis_fn, measure_fn)`` for 2D/3D degree-0 or degree-2 Bessel FT."""
    if dim == 3:
        measure = lambda r, w: (4.0 * math.pi) * w * (r * r)  # noqa: E731
        if order == 0:
            return (lambda kc: np.sinc(kc * _INV_PI)), measure
        return _spherical_j2, measure
    measure = lambda r, w: (2.0 * math.pi) * w * r  # noqa: E731
    if order == 0:
        return j0, measure
    return (lambda kc: jv(order, kc)), measure


def _eval_cheb_table(
    k_flat: np.ndarray, k_hi: float, edges: np.ndarray, coeffs: np.ndarray
) -> np.ndarray:
    """Evaluate a piecewise degree-24 Chebyshev table on ``k_flat`` via Clenshaw."""
    n_panels = coeffs.shape[0]
    dk = k_hi / n_panels
    p_idx = np.clip((k_flat / dk).astype(np.int64), 0, n_panels - 1)
    u = 2.0 * (k_flat - edges[p_idx]) / dk - 1.0
    two_u = 2.0 * u
    b1 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    b2 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    for idx in range(_CHEB_DEG - 1, 0, -1):
        b0 = coeffs[p_idx, idx] + two_u * b1 - b2
        b2 = b1
        b1 = b0
    return coeffs[p_idx, 0] + u * b1 - b2


def _build_cheb_table(
    radial_fn: Callable[[np.ndarray], np.ndarray], k_hi: float, n_panels: int
) -> tuple[np.ndarray, np.ndarray]:
    """Construct piecewise degree-24 Chebyshev coefficients on ``[0, k_hi]``."""
    edges = np.linspace(0.0, k_hi, n_panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    k_nodes = 0.5 * (b - a) * _CHEB_X[None, :] + 0.5 * (b + a)
    f_vals = radial_fn(k_nodes.ravel()).reshape(n_panels, _CHEB_DEG)
    coeffs = (2.0 / _CHEB_DEG) * (f_vals @ _CHEB_COS_MAT_T)
    coeffs[:, 0] *= 0.5
    return edges, coeffs


def _root_k_bucket(k_hi: float, r_supp: float) -> tuple[int, float]:
    """Return quantized panel count and upper bound ``k_hi_cap`` for radial caching."""
    n_min = max(1, math.ceil(max(k_hi, 0.0) * r_supp / 6.0))
    if n_min <= 16:
        n_panels = 1 << (n_min - 1).bit_length()
    else:
        step = 1 << max(2, (n_min - 1).bit_length() - 2)
        n_panels = ((n_min + step - 1) // step) * step
    return n_panels, (6.0 * n_panels) / r_supp


@lru_cache(maxsize=128)
def _cached_root_radial_quad(
    kernel_tag: tuple[object, ...],
    dim: int,
    sig: float,
    rt: float,
    n_panels: int,
    k_osc: float,
) -> tuple[float, np.ndarray, tuple[tuple[int, np.ndarray], ...]]:
    """Build and cache Gauss-Legendre radial nodes and weighted integrands for a root kernel."""
    r_mid, s_win, r_supp = _root_window_params(dim, sig, rt)
    k_hi_cap = (6.0 * n_panels) / r_supp
    breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
    r_nodes, w_nodes = _composite_gl_nodes(breaks, k_hi_cap + k_osc, sig)
    eta = _smooth_even_window(r_nodes, r_mid, s_win)

    family = kernel_tag[0]
    if family == "laplace":
        radial_terms = ((0, _laplace_smooth_radial(dim, r_nodes, sig) * eta),)
    elif family == "yukawa":
        radial_terms = ((0, _yukawa_smooth_radial(dim, float(kernel_tag[1]), r_nodes, sig) * eta),)
    elif family == "helmholtz":
        radial_terms = ((0, _helmholtz_smooth_radial(dim, float(kernel_tag[1]), r_nodes, sig) * eta),)
    elif family == "stokes":
        a_val, b_val = _stokes_smooth_ab(dim, r_nodes, sig)
        a_w, b_w = a_val * eta, b_val * eta
        radial_terms = ((0, a_w + b_w / dim), (2, b_w))
    else:
        raise ValueError(f"unknown root kernel tag {kernel_tag!r}")

    weighted = tuple(
        (order, _radial_basis(dim, order)[1](r_nodes, w_nodes) * vals)
        for order, vals in radial_terms
    )
    return k_hi_cap, r_nodes, weighted


@lru_cache(maxsize=128)
def _cached_root_cheb_tables(
    kernel_tag: tuple[object, ...],
    dim: int,
    sig: float,
    rt: float,
    n_panels: int,
    k_osc: float,
) -> tuple[float, np.ndarray, tuple[np.ndarray, ...]]:
    """Build and cache piecewise-Chebyshev radial FT tables for a root kernel."""
    k_hi_cap, r_nodes, weighted = _cached_root_radial_quad(
        kernel_tag, dim, sig, rt, n_panels, k_osc
    )
    edges_out: np.ndarray | None = None
    coeffs_list: list[np.ndarray] = []
    for order, weights in weighted:
        basis_fn = _radial_basis(dim, order)[0]
        edges_out, coeffs = _build_cheb_table(
            lambda k_arr, _w=weights, _b=basis_fn: _chunked_radial_transform(
                k_arr, r_nodes, _w, _b
            ),
            k_hi_cap,
            n_panels,
        )
        coeffs_list.append(coeffs)
    assert edges_out is not None
    return k_hi_cap, edges_out, tuple(coeffs_list)


@lru_cache(maxsize=256)
def _cached_root_radial_direct(
    kernel_tag: tuple[object, ...],
    dim: int,
    sig: float,
    rt: float,
    n_panels: int,
    k_osc: float,
    u_k_bytes: bytes,
) -> tuple[np.ndarray, ...]:
    """Directly evaluate and cache radial root FT on a small unique ``|k|`` vector."""
    _, r_nodes, weighted = _cached_root_radial_quad(
        kernel_tag, dim, sig, rt, n_panels, k_osc
    )
    u_k = np.frombuffer(u_k_bytes, dtype=np.float64)
    return tuple(
        _chunked_radial_transform(u_k, r_nodes, weights, _radial_basis(dim, order)[0])
        for order, weights in weighted
    )


def _eval_cached_root_radial(
    kernel_tag: tuple[object, ...],
    dim: int,
    kmag: np.ndarray,
    sig: float,
    rt: float,
    *,
    k_osc: float = 0.0,
) -> tuple[np.ndarray, ...]:
    """Evaluate cached radial root Fourier table(s) on ``kmag`` (deduplicated)."""
    k_flat = kmag.ravel()
    if k_flat.size == 0:
        n_out_terms = 2 if kernel_tag[0] == "stokes" else 1
        return tuple(np.empty(kmag.shape, dtype=np.float64) for _ in range(n_out_terms))
    u_k, inv = np.unique(k_flat, return_inverse=True)
    _, _, r_supp = _root_window_params(dim, sig, rt)
    n_panels, _ = _root_k_bucket(float(u_k[-1]), r_supp)
    if u_k.size <= min(384, n_panels * _CHEB_DEG):
        vals_tuple = _cached_root_radial_direct(
            kernel_tag,
            dim,
            sig,
            rt,
            n_panels,
            k_osc,
            np.ascontiguousarray(u_k, dtype=np.float64).tobytes(),
        )
        return tuple(v[inv].reshape(kmag.shape) for v in vals_tuple)
    k_hi_cap, edges, coeffs_tuple = _cached_root_cheb_tables(
        kernel_tag, dim, sig, rt, n_panels, k_osc
    )
    return tuple(
        _eval_cheb_table(u_k, k_hi_cap, edges, c)[inv].reshape(kmag.shape)
        for c in coeffs_tuple
    )


def _laplace_diff_symbol(
    k2: np.ndarray, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate ``(exp(-sf^2 k^2 / 2) - exp(-sc^2 k^2 / 2)) / k^2`` stably."""
    ds2 = 0.5 * (sigma_coarse * sigma_coarse - sigma_fine * sigma_fine)
    u = ds2 * k2
    small = u < 1e-5
    u_safe = np.where(small, 1.0, u)
    ratio = np.where(
        small,
        1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)),
        -np.expm1(-u) / u_safe,
    )
    return ds2 * np.exp(-0.5 * sigma_fine * sigma_fine * k2) * ratio


def _e1_small_z_poly(z: np.ndarray) -> np.ndarray:
    """Evaluate ``sum_{n=1}^{10} (-z)^n / (n * n!)`` via Horner's method."""
    acc = np.zeros_like(z)
    for coeff in reversed(_E1_SERIES_COEFFS):
        acc = (acc + coeff) * z
    return acc


def _yukawa_2d_log_integral(
    r: np.ndarray,
    lam: float,
    s_lo: np.ndarray,
    s_hi: np.ndarray,
) -> np.ndarray:
    """Evaluate ``(1/(4*pi)) int_{s_lo}^{s_hi} exp(-r^2/4 e^{-s} - lam^2 e^s) ds``."""
    r_flat = r.ravel()
    lo_flat = np.broadcast_to(s_lo, r.shape).ravel()
    hi_flat = np.broadcast_to(s_hi, r.shape).ravel()
    out = np.zeros(r_flat.size, dtype=np.float64)

    active = hi_flat > lo_flat
    if not np.any(active):
        return out.reshape(r.shape)

    ra, loa, hia = r_flat[active], lo_flat[active], hi_flat[active]
    r2_quarter = 0.25 * ra * ra
    lam2 = lam * lam

    with np.errstate(divide="ignore"):
        s_r = np.where(ra > 0.0, np.log(ra * ra) + 4.0, -np.inf)
    s_lam = math.log(1.0 / lam2) - 4.0
    m1 = np.clip(np.minimum(s_r, s_lam), loa, hia)
    m2 = np.clip(np.maximum(s_r, s_lam), loa, hia)

    acc = np.zeros(ra.size, dtype=np.float64)
    for a, b in ((loa, m1), (m1, m2), (m2, hia)):
        valid = b > a
        if not np.any(valid):
            continue
        av, bv = a[valid, None], b[valid, None]
        s_nodes = 0.5 * (bv - av) * _GL48_X[None, :] + 0.5 * (bv + av)
        w_nodes = 0.5 * (bv - av) * _GL48_W[None, :]
        arg = -r2_quarter[valid, None] * np.exp(-s_nodes) - lam2 * np.exp(s_nodes)
        acc[valid] += np.sum(w_nodes * np.exp(arg), axis=1)

    out[active] = _INV_4PI * acc
    return out.reshape(r.shape)


def _laplace_smooth_radial(dim: int, r: np.ndarray, sigma: float) -> np.ndarray:
    """Evaluate Laplace ``W_{sigma}(r)`` stably down to ``r = 0``."""
    if dim == 3:
        xi = r / (_SQRT2 * sigma)
        small = xi < 1e-4
        r_safe = np.where(small, 1.0, r)
        xi2 = xi * xi
        return np.where(
            small,
            (_INV_2PI_32 / sigma) * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)),
            erf(xi) * (_INV_4PI / r_safe),
        )
    z = (r * r) / (2.0 * sigma * sigma)
    small = z < 1e-3
    r_safe = np.where(small, 1.0, r)
    z_safe = np.where(small, 1.0, z)
    return np.where(
        small,
        _INV_4PI * (_EULER_GAMMA - math.log(2.0 * sigma * sigma) + _e1_small_z_poly(z)),
        -_INV_2PI * np.log(r_safe) - _INV_4PI * exp1(z_safe),
    )


def _yukawa_smooth_radial(
    dim: int, lam: float, r: np.ndarray, sigma: float
) -> np.ndarray:
    """Evaluate Yukawa ``W_{sigma}(r)`` stably down to ``r = 0``."""
    if dim == 3:
        x = r / (_SQRT2 * sigma)
        c = lam * sigma / _SQRT2
        small = x < 1e-2
        ec2 = math.exp(-c * c)
        two_inv_sqrt_pi = 2.0 / math.sqrt(math.pi)
        fp0 = ec2 * (two_inv_sqrt_pi - 2.0 * c * float(erfcx(c)))
        f3 = 4.0 * c * c * fp0 - 2.0 * two_inv_sqrt_pi * ec2
        f5 = 4.0 * c * c * f3 + 12.0 * two_inv_sqrt_pi * ec2
        x2 = x * x
        w_small = (_INV_4PI / (_SQRT2 * sigma)) * (
            fp0 + x2 * (f3 / 6.0 + x2 * (f5 / 120.0))
        )
        r_safe = np.where(small, 1.0, r)
        x_safe = np.where(small, 1.0, x)
        gauss_fac = np.exp(-(x_safe * x_safe + c * c))
        v_minus = c - x_safe
        pos = v_minus >= 0.0
        t_minus = np.where(
            pos,
            gauss_fac * erfcx(np.where(pos, v_minus, 0.0)),
            np.exp(-lam * r_safe) * erfc(np.where(pos, 0.0, v_minus)),
        )
        t_plus = gauss_fac * erfcx(c + x_safe)
        return np.where(small, w_small, (_INV_8PI / r_safe) * (t_minus - t_plus))

    s_lo = math.log(0.5 * sigma * sigma)
    s_hi = math.log(100.0 / (lam * lam))
    return _yukawa_2d_log_integral(r, lam, np.full_like(r, s_lo), np.full_like(r, s_hi))


def _stokes_smooth_ab(
    dim: int, r: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth Stokeslet radial coefficients ``(A(r), B(r))``."""
    if dim == 3:
        xi = r / (_SQRT2 * sigma)
        small = xi < 1e-2
        xi2 = xi * xi
        pref = 1.0 / (4.0 * _SQRT2 * (math.pi**1.5) * sigma)
        a_small = pref * (2.0 - xi2 * ((4.0 / 3.0) - xi2 * (0.6 - xi2 * (4.0 / 21.0))))
        b_small = pref * (xi2 * ((2.0 / 3.0) - xi2 * (0.4 - xi2 * (1.0 / 7.0))))
        r_safe = np.where(small, 1.0, r)
        erf_xi = erf(xi)
        gauss_term = (2.0 / math.sqrt(math.pi)) * xi * np.exp(-xi2)
        inv_8pi_r = _INV_8PI / r_safe
        return (
            np.where(small, a_small, inv_8pi_r * (erf_xi + gauss_term)),
            np.where(small, b_small, inv_8pi_r * (erf_xi - gauss_term)),
        )
    z = (r * r) / (2.0 * sigma * sigma)
    small = z < 1e-3
    r_safe = np.where(small, 1.0, r)
    z_safe = np.where(small, 1.0, z)
    ez = np.exp(-z)
    a_small = _INV_4PI * (
        0.5 * (_EULER_GAMMA - math.log(2.0 * sigma * sigma))
        + 0.5 * _e1_small_z_poly(z)
        + ez
    )
    a_direct = _INV_4PI * (-np.log(r_safe) - 0.5 * exp1(z_safe) + ez)
    return np.where(small, a_small, a_direct), -_INV_4PI * np.expm1(-z)


def _helmholtz_smooth_radial(
    dim: int, k0_val: float, r: np.ndarray, sigma: float
) -> np.ndarray:
    """Evaluate Helmholtz ``W_{sigma}(r)`` stably down to ``r = 0``."""
    if dim == 3:
        erf_over_4pi_r = _laplace_smooth_radial(3, r, sigma)
        real_part = np.cos(k0_val * r) * erf_over_4pi_r
        imag_part = (k0_val * _INV_4PI) * np.sinc((k0_val * _INV_PI) * r)
        return real_part + 1j * imag_part

    z = (r * r) / (2.0 * sigma * sigma)
    kr = k0_val * r
    small = (z < 1e-3) & (kr < 0.5)
    r_safe = np.where(small, 1.0, r)
    z_safe = np.where(small, 1.0, z)
    j0_kr = j0(kr)
    half_kr2 = (0.5 * kr) ** 2
    y0_poly = np.zeros_like(r)
    for coeff in reversed(_Y0_COEFFS):
        y0_poly = (y0_poly + coeff) * half_kr2
    log_term = -_EULER_GAMMA - math.log(0.5 * k0_val * k0_val * sigma * sigma)
    w_small = (
        0.25j * j0_kr
        + _INV_4PI * j0_kr * (log_term + _e1_small_z_poly(z))
        + _INV_2PI * y0_poly
    )
    w_direct = 0.25j * hankel1(0, k0_val * r_safe) - _INV_4PI * j0_kr * exp1(z_safe)
    return np.where(small, w_small, w_direct)


def _helmholtz_3d_diff_symbol(
    kmag: np.ndarray, k0_val: float, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate the exact 3D Helmholtz real difference Fourier symbol."""
    tf = 0.5 * sigma_fine * sigma_fine
    tc = 0.5 * sigma_coarse * sigma_coarse
    ds2 = tc - tf

    def _g(w: np.ndarray) -> np.ndarray:
        return w * _laplace_diff_symbol(w * w, sigma_fine, sigma_coarse)

    small_k = (kmag * sigma_coarse < 1e-3) | (kmag < 1e-3 * k0_val)
    k_safe = np.where(small_k, 1.0, kmag)
    val_direct = (_g(k_safe + k0_val) + _g(k_safe - k0_val)) / (2.0 * k_safe)
    if not np.any(small_k):
        return val_direct

    ks = kmag[small_k]
    t_nodes = 0.5 * ds2 * _GL32_X + 0.5 * (tc + tf)
    t_weights = 0.5 * ds2 * _GL32_W
    theta = 2.0 * ks[:, None] * k0_val * t_nodes[None, :]
    theta2 = theta * theta
    tiny = theta2 < 1e-6
    th_safe = np.where(tiny, 1.0, theta)
    sinhc = np.where(
        tiny,
        1.0 + theta2 * ((1.0 / 6.0) + theta2 / 120.0),
        np.sinh(th_safe) / th_safe,
    )
    integrand = np.exp(-t_nodes[None, :] * (ks[:, None] ** 2 + k0_val**2)) * (
        np.cosh(theta) - 2.0 * t_nodes[None, :] * (k0_val**2) * sinhc
    )
    out = val_direct.copy()
    out[small_k] = integrand @ t_weights
    return out


def _maxwell_cos_erf_ab(
    r: np.ndarray,
    r2: np.ndarray,
    k0_val: float,
    sig: float,
    *,
    is_smooth: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radial Maxwell ``(a_val, b_over_r2)`` for ``cos(kr)/(4pi r) * {erf|erfc}``."""
    inv_r = 1.0 / r
    inv_4pi_r = _INV_4PI * inv_r
    inv_k02 = 1.0 / (k0_val * k0_val)
    kr = k0_val * r
    cos_kr, sin_kr = np.cos(kr), np.sin(kr)

    g_re = cos_kr * inv_4pi_r
    gp_re = (-k0_val * sin_kr - cos_kr * inv_r) * inv_4pi_r
    gpp_re = (
        -k0_val * k0_val * cos_kr
        + 2.0 * k0_val * sin_kr * inv_r
        + 2.0 * cos_kr * (inv_r * inv_r)
    ) * inv_4pi_r

    sign = 1.0 if is_smooth else -1.0
    h = erf(r / (_SQRT2 * sig)) if is_smooth else erfc(r / (_SQRT2 * sig))
    hp = (sign * _SQRT_2_OVER_PI / sig) * np.exp(-0.5 * r2 / (sig * sig))
    hpp = -(r / (sig * sig)) * hp

    f = g_re * h
    fp = gp_re * h + g_re * hp
    fpp = gpp_re * h + 2.0 * gp_re * hp + g_re * hpp

    if is_smooth:
        f_im = sin_kr * inv_4pi_r
        fp_im = (k0_val * cos_kr - sin_kr * inv_r) * inv_4pi_r
        fpp_im = (
            -k0_val * k0_val * sin_kr
            - 2.0 * k0_val * cos_kr * inv_r
            + 2.0 * sin_kr * (inv_r * inv_r)
        ) * inv_4pi_r
        f = f + 1j * f_im
        fp = fp + 1j * fp_im
        fpp = fpp + 1j * fpp_im

    a_val = f + fp * (inv_k02 * inv_r)
    b_over_r2 = (fpp - fp * inv_r) * (inv_k02 / r2)
    return a_val, b_over_r2


class DMKKernel(ABC):
    """Abstract base class for DMK kernel-splitting families.

    Subclasses define a free-space Green's function together with its smooth
    long-range / local residual splitting, multilevel difference Fourier
    symbol, and smoothly truncated root Fourier symbol.
    """

    dim: int
    n_in: int
    n_out: int
    is_complex: bool

    @property
    def wavenumber(self) -> float:
        """Oscillatory wavenumber ``k`` (``0.0`` for non-oscillatory kernels)."""
        return 0.0

    @property
    def derivative_order(self) -> int:
        """Order of spatial derivatives appearing in the splitting symbol."""
        return 0

    @abstractmethod
    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the free-space Green's function at displacements *dx*."""

    @abstractmethod
    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the short-range local residual :math:`G_{\\mathrm{local}}`."""

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth long-range part :math:`W_\\sigma` down to ``r = 0``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement eval_smooth(dx, sigma)"
        )

    @abstractmethod
    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the difference Fourier symbol :math:`\\hat{D}_\\ell`."""

    @abstractmethod
    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated root Fourier symbol."""

    def _eval_root_fourier_radial(
        self,
        kernel_tag: tuple[object, ...],
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
        *,
        k_osc: float = 0.0,
        as_complex: bool = False,
    ) -> np.ndarray:
        """Shared cached radial root Fourier symbol evaluator for scalar/Stokes kernels."""
        ks = _validate_k_grid(k_grid, self.dim)
        sig = _validate_positive(sigma_root, "sigma_root")
        rt = _validate_positive(r_trunc, "r_trunc")
        k2 = sum(c * c for c in ks)
        kmag = np.sqrt(k2)
        terms = _eval_cached_root_radial(
            kernel_tag, self.dim, kmag, sig, rt, k_osc=k_osc
        )
        if len(terms) == 1:
            return terms[0].astype(np.complex128) if as_complex else terms[0]
        c0_hat, c2_hat = terms
        nonzero = k2 > 0.0
        inv_k2 = np.where(nonzero, 1.0 / np.where(nonzero, k2, 1.0), 0.0)
        return _assemble_isotropic_tensor(
            self.dim, ks, c0_hat + c2_hat / self.dim, -c2_hat * inv_k2, dtype=c0_hat.dtype
        )


class LaplaceDMKKernel(DMKKernel):
    """Laplace Green's function DMK kernel splitting in 2D and 3D.

    Solves :math:`-\\Delta u = f`:

    - 3D: :math:`G(r) = \\frac{1}{4\\pi r}`,
      :math:`G_{\\mathrm{local}}(r; \\sigma) =
      \\frac{\\operatorname{erfc}(r / (\\sqrt{2}\\sigma))}{4\\pi r}`.
    - 2D: :math:`G(r) = -\\frac{1}{2\\pi}\\ln r`,
      :math:`G_{\\mathrm{local}}(r; \\sigma) =
      \\frac{1}{4\\pi} E_1\\!\\left(\\frac{r^2}{2\\sigma^2}\\right)`.
    """

    def __init__(self, dim: int) -> None:
        self.dim = _validate_dim(dim)
        self.n_in = 1
        self.n_out = 1
        self.is_complex = False

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Laplace Green's function."""
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return (_INV_4PI / r) if self.dim == 3 else (-_INV_2PI * np.log(r))

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Laplace short-range local residual."""
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        if self.dim == 3:
            return erfc(r / (_SQRT2 * sig)) * (_INV_4PI / r)
        return _INV_4PI * exp1((r * r) / (2.0 * sig * sig))

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Laplace difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        return _laplace_diff_symbol(sum(c * c for c in ks), sf, sc)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Laplace kernel :math:`W_\\sigma` down to ``r = 0``."""
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return _laplace_smooth_radial(self.dim, r, sig)

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Laplace root Fourier symbol."""
        return self._eval_root_fourier_radial(
            ("laplace",), k_grid, sigma_root, r_trunc
        )


class YukawaDMKKernel(DMKKernel):
    """Yukawa (modified Helmholtz) DMK kernel splitting in 2D and 3D.

    Solves :math:`(-\\Delta + \\lambda^2) u = f` with :math:`\\lambda > 0`:

    - 3D: :math:`G(r) = \\frac{e^{-\\lambda r}}{4\\pi r}`.
    - 2D: :math:`G(r) = \\frac{1}{2\\pi} K_0(\\lambda r)`.
    """

    def __init__(self, dim: int, lam: float) -> None:
        self.dim = _validate_dim(dim)
        self.lam = _validate_positive(lam, "lam")
        self.n_in = 1
        self.n_out = 1
        self.is_complex = False

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Yukawa Green's function."""
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        if self.dim == 3:
            return np.exp(-self.lam * r) * (_INV_4PI / r)
        return _INV_2PI * k0(self.lam * r)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Yukawa short-range local residual."""
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        if self.dim == 3:
            x = r / (_SQRT2 * sig)
            c = self.lam * sig / _SQRT2
            u_minus = x - c
            gauss_fac = np.exp(-(x * x + c * c))
            term_plus = gauss_fac * erfcx(x + c)
            pos = u_minus >= 0.0
            term_minus = np.where(
                pos,
                gauss_fac * erfcx(np.where(pos, u_minus, 0.0)),
                np.exp(-self.lam * r) * erfc(np.where(pos, 0.0, u_minus)),
            )
            return (_INV_8PI / r) * (term_minus + term_plus)
        s_hi = min(math.log(0.5 * sig * sig), math.log(100.0 / (self.lam * self.lam)))
        return _yukawa_2d_log_integral(
            r, self.lam, np.log((r * r) / 400.0), np.full_like(r, s_hi)
        )

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Yukawa difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        return _laplace_diff_symbol(sum(c * c for c in ks) + self.lam * self.lam, sf, sc)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Yukawa kernel :math:`W_\\sigma` down to ``r = 0``."""
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return _yukawa_smooth_radial(self.dim, self.lam, r, sig)

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Yukawa root Fourier symbol."""
        return self._eval_root_fourier_radial(
            ("yukawa", self.lam), k_grid, sigma_root, r_trunc
        )


class StokesDMKKernel(DMKKernel):
    """Stokeslet velocity DMK kernel splitting (Hasimoto/Beenakker) in 2D/3D.

    Solves :math:`-\\Delta \\mathbf{u} + \\nabla p = \\mathbf{f}`,
    :math:`\\nabla \\cdot \\mathbf{u} = 0` with unit viscosity.
    """

    def __init__(self, dim: int) -> None:
        self.dim = _validate_dim(dim)
        self.n_in = self.dim
        self.n_out = self.dim
        self.is_complex = False

    @property
    def derivative_order(self) -> int:
        """Return polynomial growth order of the Hasimoto Fourier factor."""
        return 1

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Stokeslet tensor."""
        arr = _validate_dx(dx, self.dim)
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        if self.dim == 3:
            diag = _INV_8PI / r
            outer = diag / r2
        else:
            diag = -_INV_4PI * np.log(r)
            outer = _INV_4PI / r2
        return _assemble_isotropic_tensor(self.dim, arr, diag, outer, dtype=np.float64)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Hasimoto short-range Stokeslet local residual."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        if self.dim == 3:
            r = np.sqrt(r2)
            xi = r / (_SQRT2 * sig)
            erfc_xi = erfc(xi)
            gauss_term = (2.0 / math.sqrt(math.pi)) * xi * np.exp(-xi * xi)
            inv_8pi_r = _INV_8PI / r
            a_val = inv_8pi_r * (erfc_xi - gauss_term)
            b_over_r2 = inv_8pi_r * (erfc_xi + gauss_term) / r2
        else:
            z = r2 / (2.0 * sig * sig)
            ez = np.exp(-z)
            a_val = _INV_4PI * (0.5 * exp1(z) - ez)
            b_over_r2 = (_INV_4PI * ez) / r2
        return _assemble_isotropic_tensor(
            self.dim, arr, a_val, b_over_r2, dtype=np.float64
        )

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Hasimoto Stokeslet difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        k2 = sum(c * c for c in ks)
        tf, tc = 0.5 * sf * sf, 0.5 * sc * sc
        af, ac = tf * k2, tc * k2
        small = ac < 1e-2

        phi_small = np.zeros_like(k2)
        neg_k2_pow = np.ones_like(k2)
        fact, tf_pow, tc_pow = 1.0, tf * tf, tc * tc
        for n in range(9):
            if n > 0:
                neg_k2_pow = neg_k2_pow * (-k2)
                fact *= n
                tf_pow *= tf
                tc_pow *= tc
            phi_small = phi_small + neg_k2_pow * ((tc_pow - tf_pow) / (fact * (n + 2)))

        k4_safe = np.where(small, 1.0, k2 * k2)
        num = (1.0 + af) * np.exp(-af) - (1.0 + ac) * np.exp(-ac)
        phi = np.where(small, phi_small, num / k4_safe)
        return _assemble_isotropic_tensor(
            self.dim, ks, k2 * phi, -phi, dtype=np.float64
        )

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Stokeslet tensor :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, self.dim)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        a_val, b_val = _stokes_smooth_ab(self.dim, np.sqrt(r2), sig)
        nonzero = r2 > 0.0
        b_over_r2 = np.where(nonzero, b_val / np.where(nonzero, r2, 1.0), 0.0)
        return _assemble_isotropic_tensor(
            self.dim, arr, a_val, b_over_r2, dtype=np.float64
        )

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Stokeslet root Fourier symbol."""
        return self._eval_root_fourier_radial(
            ("stokes",), k_grid, sigma_root, r_trunc
        )


@lru_cache(maxsize=128)
def _cached_helmholtz_2d_diff_direct(
    k0_val: float, sf: float, sc: float, u_k_bytes: bytes
) -> np.ndarray:
    """Evaluate and cache the 2D Helmholtz difference symbol on a small ``|k|`` vector."""
    tf, tc = 0.5 * sf * sf, 0.5 * sc * sc
    tm = 0.5 * (tf + tc)
    t_nodes = np.concatenate(
        [0.5 * (tm - tf) * _GL32_X + 0.5 * (tm + tf), 0.5 * (tc - tm) * _GL32_X + 0.5 * (tc + tm)]
    )
    t_weights = np.concatenate([0.5 * (tm - tf) * _GL32_W, 0.5 * (tc - tm) * _GL32_W])
    u_k = np.frombuffer(u_k_bytes, dtype=np.float64)
    kc = u_k[:, None]
    diff = kc - k0_val
    integrand = np.exp(-t_nodes[None, :] * (diff * diff)) * i0e(
        2.0 * t_nodes[None, :] * kc * k0_val
    )
    return (integrand @ t_weights).astype(np.complex128)


class HelmholtzDMKKernel(DMKKernel):
    """Outgoing Helmholtz Green's function DMK kernel splitting in 2D and 3D.

    Solves :math:`(-\\Delta - k^2) u = f` with wavenumber :math:`k > 0`.
    """

    def __init__(self, dim: int, k: float) -> None:
        self.dim = _validate_dim(dim)
        self.k = _validate_positive(k, "k")
        self.n_in = 1
        self.n_out = 1
        self.is_complex = True

    @property
    def wavenumber(self) -> float:
        """Oscillatory Helmholtz wavenumber ``k``."""
        return self.k

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D outgoing Helmholtz Green's function."""
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        if self.dim == 3:
            return np.exp(1j * self.k * r) * (_INV_4PI / r)
        return (0.25j * hankel1(0, self.k * r)).astype(np.complex128)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Helmholtz short-range local residual."""
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        if self.dim == 3:
            val = np.cos(self.k * r) * erfc(r / (_SQRT2 * sig)) * (_INV_4PI / r)
        else:
            val = _INV_4PI * j0(self.k * r) * exp1((r * r) / (2.0 * sig * sig))
        return val.astype(np.complex128)

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the entire Helmholtz difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        kmag = np.sqrt(sum(c * c for c in ks))
        if self.dim == 3:
            return _helmholtz_3d_diff_symbol(kmag, self.k, sf, sc).astype(np.complex128)

        u_k, inv = np.unique(kmag.ravel(), return_inverse=True)
        if u_k.size <= 512:
            vals = _cached_helmholtz_2d_diff_direct(
                self.k, sf, sc, np.ascontiguousarray(u_k, dtype=np.float64).tobytes()
            )
            return vals[inv].reshape(kmag.shape)
        tf, tc = 0.5 * sf * sf, 0.5 * sc * sc
        tm = 0.5 * (tf + tc)
        t_nodes = np.concatenate(
            [0.5 * (tm - tf) * _GL32_X + 0.5 * (tm + tf), 0.5 * (tc - tm) * _GL32_X + 0.5 * (tc + tm)]
        )
        t_weights = np.concatenate([0.5 * (tm - tf) * _GL32_W, 0.5 * (tc - tm) * _GL32_W])
        out = np.empty(u_k.size, dtype=np.float64)
        for start in range(0, u_k.size, 4096):
            kc = u_k[start : start + 4096, None]
            diff = kc - self.k
            integrand = np.exp(-t_nodes[None, :] * (diff * diff)) * i0e(
                2.0 * t_nodes[None, :] * kc * self.k
            )
            out[start : start + 4096] = integrand @ t_weights
        return out[inv].reshape(kmag.shape).astype(np.complex128)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Helmholtz kernel :math:`W_\\sigma` down to ``r = 0``."""
        sig = _validate_positive(sigma, "sigma")
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return _helmholtz_smooth_radial(self.dim, self.k, r, sig).astype(np.complex128)

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Helmholtz root Fourier symbol."""
        return self._eval_root_fourier_radial(
            ("helmholtz", self.k),
            k_grid,
            sigma_root,
            r_trunc,
            k_osc=self.k,
            as_complex=True,
        )


class MaxwellDMKKernel(DMKKernel):
    """3D electric dyadic Maxwell Green's function DMK kernel splitting.

    Implements the outgoing electric dyadic Green's function for :math:`r > 0`:

    .. math::

        \\mathcal{G}(\\mathbf{r}) =
        \\left(\\mathbf{I} + \\frac{1}{k^2} \\nabla\\nabla\\right)
        \\frac{e^{i k r}}{4\\pi r}.
    """

    def __init__(self, k: float) -> None:
        self.dim = 3
        self.k = _validate_positive(k, "k")
        self.n_in = 3
        self.n_out = 3
        self.is_complex = True
        self._helm3d = HelmholtzDMKKernel(3, self.k)

    @property
    def wavenumber(self) -> float:
        """Electromagnetic wavenumber ``k``."""
        return self.k

    @property
    def derivative_order(self) -> int:
        """Order of spatial derivatives in ``I + k^{-2} grad grad``."""
        return 2

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 3D free-space electric dyadic Green's function."""
        arr = _validate_dx(dx, 3)
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        kr = self.k * r
        inv_kr2 = 1.0 / (kr * kr)
        g = np.exp(1j * kr) * (_INV_4PI / r)
        c1 = g * (1.0 + (1j * kr - 1.0) * inv_kr2)
        c2_over_r2 = g * (-1.0 + (3.0 - 3j * kr) * inv_kr2) / r2
        return _assemble_isotropic_tensor(3, arr, c1, c2_over_r2, dtype=np.complex128)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Maxwell short-range dyadic local residual."""
        arr = _validate_dx(dx, 3)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        a_val, b_over_r2 = _maxwell_cos_erf_ab(
            np.sqrt(r2), r2, self.k, sig, is_smooth=False
        )
        return _assemble_isotropic_tensor(3, arr, a_val, b_over_r2, dtype=np.complex128)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth 3D Maxwell dyadic :math:`W_\\sigma` down to ``r = 0``."""
        arr = _validate_dx(dx, 3)
        sig = _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        k0_val = self.k
        small = (r < 0.25 * _SQRT2 * sig) & (k0_val * r < 0.25)

        n_terms = 8
        kappa = _SQRT2 * k0_val * sig
        kappa2 = kappa * kappa
        a_erf = [
            _INV_2PI_32 * ((-1.0) ** n) / (math.factorial(n) * (2 * n + 1))
            for n in range(n_terms)
        ]
        b_cos = [((-kappa2) ** m) / math.factorial(2 * m) for m in range(n_terms)]
        c_tot = [
            complex(
                sum(a_erf[n] * b_cos[p - n] for n in range(p + 1)),
                (kappa * _INV_4PI / _SQRT2) * ((-kappa2) ** p) / math.factorial(2 * p + 1),
            )
            for p in range(n_terms)
        ]

        u_small = np.where(small[None, :], arr / (_SQRT2 * sig), 0.0)
        xi2 = np.sum(u_small * u_small, axis=0)
        f_hat = np.zeros(r.shape, dtype=np.complex128)
        fp_hat = np.zeros(r.shape, dtype=np.complex128)
        d2_hat = np.zeros(r.shape, dtype=np.complex128)
        xi2_pow = np.ones_like(r)
        for p in range(n_terms):
            f_hat = f_hat + c_tot[p] * xi2_pow
            if p >= 1:
                fp_hat = fp_hat + (2 * p) * c_tot[p] * (xi2 ** (p - 1) if p > 1 else 1.0)
            if p >= 2:
                d2_hat = d2_hat + (2 * p * (2 * p - 2)) * c_tot[p] * (
                    xi2 ** (p - 2) if p > 2 else 1.0
                )
            xi2_pow = xi2_pow * xi2

        inv_sig = 1.0 / sig
        inv_sig_kappa2 = inv_sig / kappa2
        a_small = f_hat * inv_sig + fp_hat * inv_sig_kappa2
        b_u_small = d2_hat * inv_sig_kappa2

        r_safe = np.where(small, 1.0, r)
        r2_safe = np.where(small, 1.0, r2)
        a_dir, b_over_r2_dir = _maxwell_cos_erf_ab(
            r_safe, r2_safe, k0_val, sig, is_smooth=True
        )
        a_val = np.where(small, a_small, a_dir)
        out = np.empty((3, 3, arr.shape[1]), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                val = np.where(
                    small,
                    b_u_small * u_small[i] * u_small[j],
                    b_over_r2_dir * arr[i] * arr[j],
                )
                out[i, j] = (a_val + val) if i == j else val
        return out

    def _apply_dyadic_fourier(
        self, k_grid: tuple[np.ndarray, ...], scalar_hat: np.ndarray
    ) -> np.ndarray:
        """Apply ``(I - k k^T / k_0^2)`` to a scalar 3D Fourier symbol."""
        inv_k02 = 1.0 / (self.k * self.k)
        return _assemble_isotropic_tensor(
            3, k_grid, scalar_hat, (-inv_k02) * scalar_hat, dtype=np.complex128
        )

    def eval_diff_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Evaluate the Maxwell dyadic difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, 3)
        return self._apply_dyadic_fourier(
            ks, self._helm3d.eval_diff_fourier(ks, sigma_fine, sigma_coarse)
        )

    def eval_root_fourier(
        self,
        k_grid: tuple[np.ndarray, ...],
        sigma_root: float,
        r_trunc: float,
    ) -> np.ndarray:
        """Evaluate the smoothly truncated Maxwell dyadic root Fourier symbol."""
        ks = _validate_k_grid(k_grid, 3)
        return self._apply_dyadic_fourier(
            ks, self._helm3d.eval_root_fourier(ks, sigma_root, r_trunc)
        )
