# SPDX-License-Identifier: MIT
"""Kernel-splitting definitions for Dual-Space Multilevel Kernel-Splitting (DMK)."""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, erfc, erfcx, exp1, hankel1, i0e, j0, jv, k0


_EULER_GAMMA = 0.577215664901532860606512090082402431
_SQRT2, _SQRT_2_OVER_PI = math.sqrt(2.0), math.sqrt(2.0 / math.pi)
_INV_PI, _INV_2PI, _INV_4PI, _INV_8PI, _INV_2PI_32 = 1.0 / math.pi, 1.0 / (2.0 * math.pi), 1.0 / (4.0 * math.pi), 1.0 / (8.0 * math.pi), 1.0 / ((2.0 * math.pi) ** 1.5)
_GL32_X, _GL32_W = leggauss(32)
_GL48_X, _GL48_W = leggauss(48)
_CHEB_DEG = 24
_CHEB_THETA = (2.0 * np.arange(_CHEB_DEG, dtype=np.float64) + 1.0) * (math.pi / (2.0 * _CHEB_DEG))
_CHEB_X = np.cos(_CHEB_THETA)
_CHEB_COS_MAT_T = np.ascontiguousarray(np.cos(np.arange(_CHEB_DEG, dtype=np.float64)[:, None] * _CHEB_THETA[None, :]).T)
_Y0_COEFFS = tuple(((-1) ** m) * sum(1.0 / j for j in range(1, m + 1)) / (math.factorial(m) ** 2) for m in range(1, 11))
_E1_SERIES_COEFFS = tuple(((-1) ** n) / (n * math.factorial(n)) for n in range(1, 11))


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


def _validate_k_grid(k_grid: tuple[np.ndarray, ...], dim: int) -> tuple[np.ndarray, ...]:
    """Validate and broadcast a ``dim``-tuple of Fourier coordinate arrays."""
    if len(k_grid) != dim:
        raise ValueError(f"k_grid must have length {dim}, got {len(k_grid)}")
    return tuple(np.broadcast_arrays(*(np.asarray(c, dtype=np.float64) for c in k_grid)))


def _validate_diff_args(k_grid: tuple[np.ndarray, ...], dim: int, sf: float, sc: float) -> tuple[tuple[np.ndarray, ...], float, float]:
    """Validate difference-symbol arguments and enforce ``sigma_coarse > sigma_fine``."""
    ks, sf_v, sc_v = _validate_k_grid(k_grid, dim), _validate_positive(sf, "sigma_fine"), _validate_positive(sc, "sigma_coarse")
    if sc_v <= sf_v:
        raise ValueError("sigma_coarse must be strictly greater than sigma_fine")
    return ks, sf_v, sc_v


def _assemble_isotropic_tensor(dim: int, vecs: np.ndarray | tuple[np.ndarray, ...], diag_v: np.ndarray | float, outer_v: np.ndarray | float, *, dtype: np.dtype | type) -> np.ndarray:
    """Assemble ``diag_v * delta_ij + outer_v * vec_i * vec_j``."""
    out = np.empty((dim, dim, *np.asarray(vecs[0]).shape), dtype=dtype)
    for i in range(dim):
        vi = vecs[i]
        for j in range(dim):
            t = outer_v * (vi * vecs[j])
            out[i, j] = (diag_v + t) if i == j else t
    return out


def _root_window_params(dim: int, sigma_root: float, r_trunc: float) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth root taper."""
    beta_win = min(max(r_trunc / (math.sqrt(dim) * sigma_root) + 0.5, 6.0), 9.0)
    r_mid = r_trunc + beta_win * sigma_root
    return r_mid, sigma_root, r_mid + beta_win * sigma_root


def _smooth_even_window(r: np.ndarray, r_mid: float, s_win: float) -> np.ndarray:
    """Evaluate the cancellation-free even erfc taper window."""
    inv = 1.0 / (_SQRT2 * s_win)
    return 0.5 * (erfc((r - r_mid) * inv) - erfc((r + r_mid) * inv))


def _composite_gl_nodes(breakpoints: list[float], k_max: float, sigma_scale: float, order: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre nodes/weights resolving both scale and k."""
    gx, gw = (_GL32_X, _GL32_W) if order == 32 else leggauss(order)
    all_r, all_w = [], []
    for a, b in itertools.pairwise(sorted(set(breakpoints))):
        if (length := b - a) <= 0.0:
            continue
        n_sub = max(1, math.ceil(length * max(k_max, 0.0) / 20.0), min(max(1, math.ceil(length / max(6.0 * sigma_scale, 1e-300))), 64))
        edges = np.linspace(a, b, n_sub + 1)
        lt, rt = edges[:-1, None], edges[1:, None]
        all_r.append((0.5 * (rt - lt) * gx[None, :] + 0.5 * (rt + lt)).ravel())
        all_w.append((0.5 * (rt - lt) * gw[None, :]).ravel())
    return np.concatenate(all_r), np.concatenate(all_w)


def _chunked_radial_transform(k_arr: np.ndarray, r_nodes: np.ndarray, weights: np.ndarray, basis_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Evaluate ``basis_fn(k * r) @ weights`` in cache-friendly chunks."""
    out = np.empty(k_arr.size, dtype=weights.dtype)
    for s in range(0, k_arr.size, 1024):
        out[s : s + 1024] = basis_fn(k_arr[s : s + 1024, None] * r_nodes[None, :]) @ weights
    return out


def _spherical_j2(x: np.ndarray) -> np.ndarray:
    """Evaluate spherical Bessel ``j_2(x)`` vectorized and cancellation-free at 0."""
    x2 = x * x
    small = x2 < 1e-2
    xs = np.where(small, 1.0, x)
    ix = 1.0 / xs
    ix2 = ix * ix
    return np.where(small, (x2 / 15.0) * (1.0 - x2 * ((1.0 / 14.0) - x2 * ((1.0 / 504.0) - x2 / 27720.0))), (3.0 * ix2 - 1.0) * ix * np.sin(xs) - 3.0 * ix2 * np.cos(xs))


def _radial_basis(dim: int, order: int) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Return ``(basis_fn, measure_fn)`` for 2D/3D degree-0 or degree-2 Bessel FT."""
    if dim == 3:
        return ((lambda kc: np.sinc(kc * _INV_PI)) if order == 0 else _spherical_j2), (lambda r, w: (4.0 * math.pi) * w * (r * r))
    return (j0 if order == 0 else (lambda kc: jv(order, kc))), (lambda r, w: (2.0 * math.pi) * w * r)


def _eval_cheb_table(k_flat: np.ndarray, k_hi: float, edges: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Evaluate a piecewise degree-24 Chebyshev table on ``k_flat`` via Clenshaw."""
    dk = k_hi / coeffs.shape[0]
    pi = np.clip((k_flat / dk).astype(np.int64), 0, coeffs.shape[0] - 1)
    u = 2.0 * (k_flat - edges[pi]) / dk - 1.0
    tu, b1, b2 = 2.0 * u, np.zeros(k_flat.size, dtype=coeffs.dtype), np.zeros(k_flat.size, dtype=coeffs.dtype)
    for idx in range(_CHEB_DEG - 1, 0, -1):
        b2, b1 = b1, coeffs[pi, idx] + tu * b1 - b2
    return coeffs[pi, 0] + u * b1 - b2


def _build_cheb_table(radial_fn: Callable[[np.ndarray], np.ndarray], k_hi: float, n_panels: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct piecewise degree-24 Chebyshev coefficients on ``[0, k_hi]``."""
    edges = np.linspace(0.0, k_hi, n_panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    f_vals = radial_fn((0.5 * (b - a) * _CHEB_X[None, :] + 0.5 * (b + a)).ravel()).reshape(n_panels, _CHEB_DEG)
    coeffs = (2.0 / _CHEB_DEG) * (f_vals @ _CHEB_COS_MAT_T)
    coeffs[:, 0] *= 0.5
    return edges, coeffs


def _root_k_bucket(k_hi: float, r_supp: float) -> tuple[int, float]:
    """Return quantized panel count and upper bound ``k_hi_cap`` for radial caching."""
    n_min = max(1, math.ceil(max(k_hi, 0.0) * r_supp / 6.0))
    step = 1 if n_min <= 16 else (1 << max(2, (n_min - 1).bit_length() - 2))
    n_panels = (1 << (n_min - 1).bit_length()) if n_min <= 16 else (((n_min + step - 1) // step) * step)
    return n_panels, (6.0 * n_panels) / r_supp


@lru_cache(maxsize=128)
def _cached_root_radial_quad(
    kernel_tag: tuple[Any, ...], dim: int, sig: float, rt: float, n_panels: int, k_osc: float
) -> tuple[float, np.ndarray, tuple[tuple[int, np.ndarray], ...]]:
    """Build and cache Gauss-Legendre radial nodes and weighted integrands for a root kernel."""
    r_mid, s_win, r_supp = _root_window_params(dim, sig, rt)
    k_hi_cap = (6.0 * n_panels) / r_supp
    r_nodes, w_nodes = _composite_gl_nodes([0.0, min(6.0 * sig, rt), rt, r_mid, r_supp], k_hi_cap + k_osc, sig)
    eta, fam = _smooth_even_window(r_nodes, r_mid, s_win), kernel_tag[0]
    if fam == "laplace":
        terms: tuple[tuple[int, np.ndarray], ...] = ((0, _laplace_smooth_radial(dim, r_nodes, sig) * eta),)
    elif fam == "yukawa":
        terms = ((0, _yukawa_smooth_radial(dim, float(kernel_tag[1]), r_nodes, sig) * eta),)
    elif fam == "helmholtz":
        terms = ((0, _helmholtz_smooth_radial(dim, float(kernel_tag[1]), r_nodes, sig) * eta),)
    elif fam == "stokes":
        av, bv = _stokes_smooth_ab(dim, r_nodes, sig)
        terms = ((0, (av + bv / dim) * eta), (2, bv * eta))
    else:
        raise ValueError(f"unknown root kernel tag {kernel_tag!r}")
    return k_hi_cap, r_nodes, tuple((o, _radial_basis(dim, o)[1](r_nodes, w_nodes) * v) for o, v in terms)


@lru_cache(maxsize=128)
def _cached_root_cheb_tables(kernel_tag: tuple[Any, ...], dim: int, sig: float, rt: float, n_panels: int, k_osc: float) -> tuple[float, np.ndarray, tuple[np.ndarray, ...]]:
    """Build and cache piecewise-Chebyshev radial FT tables for a root kernel."""
    k_hi_cap, r_nodes, weighted = _cached_root_radial_quad(kernel_tag, dim, sig, rt, n_panels, k_osc)
    edges_out, coeffs_list = None, []
    for order, weights in weighted:
        basis_fn = _radial_basis(dim, order)[0]
        edges_out, coeffs = _build_cheb_table(lambda ka, _w=weights, _b=basis_fn: _chunked_radial_transform(ka, r_nodes, _w, _b), k_hi_cap, n_panels)
        coeffs_list.append(coeffs)
    assert edges_out is not None
    return k_hi_cap, edges_out, tuple(coeffs_list)


@lru_cache(maxsize=256)
def _cached_root_radial_direct(kernel_tag: tuple[Any, ...], dim: int, sig: float, rt: float, n_panels: int, k_osc: float, u_k_bytes: bytes) -> tuple[np.ndarray, ...]:
    """Directly evaluate and cache radial root FT on a small unique ``|k|`` vector."""
    _, r_nodes, weighted = _cached_root_radial_quad(kernel_tag, dim, sig, rt, n_panels, k_osc)
    u_k = np.frombuffer(u_k_bytes, dtype=np.float64)
    return tuple(_chunked_radial_transform(u_k, r_nodes, w, _radial_basis(dim, o)[0]) for o, w in weighted)


def _eval_cached_root_radial(kernel_tag: tuple[object, ...], dim: int, kmag: np.ndarray, sig: float, rt: float, *, k_osc: float = 0.0) -> tuple[np.ndarray, ...]:
    """Evaluate cached radial root Fourier table(s) on ``kmag`` (deduplicated)."""
    k_flat = kmag.ravel()
    if k_flat.size == 0:
        return tuple(np.empty(kmag.shape, dtype=np.float64) for _ in range(2 if kernel_tag[0] == "stokes" else 1))
    u_k, inv = np.unique(k_flat, return_inverse=True)
    n_panels, _ = _root_k_bucket(float(u_k[-1]), _root_window_params(dim, sig, rt)[2])
    if u_k.size <= min(384, n_panels * _CHEB_DEG):
        vals = _cached_root_radial_direct(kernel_tag, dim, sig, rt, n_panels, k_osc, np.ascontiguousarray(u_k, dtype=np.float64).tobytes())
        return tuple(v[inv].reshape(kmag.shape) for v in vals)
    k_hi_cap, edges, c_tup = _cached_root_cheb_tables(kernel_tag, dim, sig, rt, n_panels, k_osc)
    return tuple(_eval_cheb_table(u_k, k_hi_cap, edges, c)[inv].reshape(kmag.shape) for c in c_tup)


def _laplace_diff_symbol(k2: np.ndarray, sf: float, sc: float) -> np.ndarray:
    """Evaluate ``(exp(-sf^2 k^2 / 2) - exp(-sc^2 k^2 / 2)) / k^2`` stably."""
    ds2 = 0.5 * (sc * sc - sf * sf)
    u = ds2 * k2
    small = u < 1e-5
    ratio = np.where(small, 1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)), -np.expm1(-u) / np.where(small, 1.0, u))
    return ds2 * np.exp(-0.5 * sf * sf * k2) * ratio


def _e1_small_z_poly(z: np.ndarray) -> np.ndarray:
    """Evaluate ``sum_{n=1}^{10} (-z)^n / (n * n!)`` via Horner's method."""
    acc = np.zeros_like(z)
    for coeff in reversed(_E1_SERIES_COEFFS):
        acc = (acc + coeff) * z
    return acc


def _yukawa_2d_log_integral(r: np.ndarray, lam: float, s_lo: np.ndarray, s_hi: np.ndarray, *, extra_exp_s: float = 0.0) -> np.ndarray:
    """Evaluate ``(1/(4*pi)) int_{s_lo}^{s_hi} exp(-r^2/4 e^{-s} - lam^2 e^s + extra_exp_s * s) ds``."""
    r_f, lo_f, hi_f = r.ravel(), np.broadcast_to(s_lo, r.shape).ravel(), np.broadcast_to(s_hi, r.shape).ravel()
    out, active = np.zeros(r_f.size, dtype=np.float64), hi_f > lo_f
    if not np.any(active):
        return out.reshape(r.shape)
    ra, loa, hia = r_f[active], lo_f[active], hi_f[active]
    r2q, lam2 = 0.25 * ra * ra, lam * lam
    with np.errstate(divide="ignore"):
        s_r = np.where(ra > 0.0, np.log(ra * ra) + 4.0, -np.inf)
    s_lam = math.log(1.0 / lam2) - 4.0
    m1, m2 = np.clip(np.minimum(s_r, s_lam), loa, hia), np.clip(np.maximum(s_r, s_lam), loa, hia)
    acc = np.zeros(ra.size, dtype=np.float64)
    for a, b in ((loa, m1), (m1, m2), (m2, hia)):
        if np.any(v := b > a):
            av, bv = a[v, None], b[v, None]
            sn, wn = 0.5 * (bv - av) * _GL48_X[None, :] + 0.5 * (bv + av), 0.5 * (bv - av) * _GL48_W[None, :]
            acc[v] += np.sum(wn * np.exp(-r2q[v, None] * np.exp(-sn) - lam2 * np.exp(sn) + extra_exp_s * sn), axis=1)
    out[active] = _INV_4PI * acc
    return out.reshape(r.shape)


def _laplace_smooth_radial(dim: int, r: np.ndarray, sig: float) -> np.ndarray:
    """Evaluate Laplace ``W_{sigma}(r)`` stably down to ``r = 0``."""
    if dim == 3:
        xi = r / (_SQRT2 * sig)
        sm, xi2 = xi < 1e-4, xi * xi
        return np.where(sm, (_INV_2PI_32 / sig) * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)), erf(xi) * (_INV_4PI / np.where(sm, 1.0, r)))
    z = (r * r) / (2.0 * sig * sig)
    sm = z < 1e-3
    return np.where(sm, _INV_4PI * (_EULER_GAMMA - math.log(2.0 * sig * sig) + _e1_small_z_poly(z)), -_INV_2PI * np.log(np.where(sm, 1.0, r)) - _INV_4PI * exp1(np.where(sm, 1.0, z)))


def _yukawa_smooth_radial(dim: int, lam: float, r: np.ndarray, sig: float) -> np.ndarray:
    """Evaluate Yukawa ``W_{sigma}(r)`` stably down to ``r = 0``."""
    if dim == 3:
        x, c = r / (_SQRT2 * sig), lam * sig / _SQRT2
        sm, ec2, tisp = x < 1e-2, math.exp(-c * c), 2.0 / math.sqrt(math.pi)
        fp0 = ec2 * (tisp - 2.0 * c * float(erfcx(c)))
        f3 = 4.0 * c * c * fp0 - 2.0 * tisp * ec2
        f5 = 4.0 * c * c * f3 + 12.0 * tisp * ec2
        x2 = x * x
        w_sm = (_INV_4PI / (_SQRT2 * sig)) * (fp0 + x2 * (f3 / 6.0 + x2 * (f5 / 120.0)))
        rs, xs = np.where(sm, 1.0, r), np.where(sm, 1.0, x)
        gf, vm = np.exp(-(xs * xs + c * c)), c - xs
        pos = vm >= 0.0
        tm = np.where(pos, gf * erfcx(np.where(pos, vm, 0.0)), np.exp(-lam * rs) * erfc(np.where(pos, 0.0, vm)))
        return np.where(sm, w_sm, (_INV_8PI / rs) * (tm - gf * erfcx(c + xs)))
    return _yukawa_2d_log_integral(r, lam, np.full_like(r, math.log(0.5 * sig * sig)), np.full_like(r, math.log(100.0 / (lam * lam))))


def _stokes_smooth_ab(dim: int, r: np.ndarray, sig: float) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth Stokeslet radial coefficients ``(A(r), B(r))``."""
    if dim == 3:
        xi = r / (_SQRT2 * sig)
        sm, xi2, pref = xi < 1e-2, xi * xi, 1.0 / (4.0 * _SQRT2 * (math.pi**1.5) * sig)
        a_sm = pref * (2.0 - xi2 * ((4.0 / 3.0) - xi2 * (0.6 - xi2 * (4.0 / 21.0))))
        b_sm = pref * (xi2 * ((2.0 / 3.0) - xi2 * (0.4 - xi2 * (1.0 / 7.0))))
        ef, gt, inv = erf(xi), (2.0 / math.sqrt(math.pi)) * xi * np.exp(-xi2), _INV_8PI / np.where(sm, 1.0, r)
        return np.where(sm, a_sm, inv * (ef + gt)), np.where(sm, b_sm, inv * (ef - gt))
    z = (r * r) / (2.0 * sig * sig)
    sm, ez = z < 1e-3, np.exp(-z)
    a_sm = _INV_4PI * (0.5 * (_EULER_GAMMA - math.log(2.0 * sig * sig)) + 0.5 * _e1_small_z_poly(z) + ez)
    a_dir = _INV_4PI * (-np.log(np.where(sm, 1.0, r)) - 0.5 * exp1(np.where(sm, 1.0, z)) + ez)
    return np.where(sm, a_sm, a_dir), -_INV_4PI * np.expm1(-z)


def _helmholtz_smooth_radial(dim: int, k0_val: float, r: np.ndarray, sig: float) -> np.ndarray:
    """Evaluate Helmholtz ``W_{sigma}(r)`` stably down to ``r = 0``."""
    if dim == 3:
        return np.cos(k0_val * r) * _laplace_smooth_radial(3, r, sig) + 1j * (k0_val * _INV_4PI) * np.sinc((k0_val * _INV_PI) * r)
    z, kr = (r * r) / (2.0 * sig * sig), k0_val * r
    sm, j0_kr, hkr2 = (z < 1e-3) & (kr < 0.5), j0(kr), (0.5 * kr) ** 2
    y0p = np.zeros_like(r)
    for coeff in reversed(_Y0_COEFFS):
        y0p = (y0p + coeff) * hkr2
    w_sm = 0.25j * j0_kr + _INV_4PI * j0_kr * (-_EULER_GAMMA - math.log(0.5 * k0_val * k0_val * sig * sig) + _e1_small_z_poly(z)) + _INV_2PI * y0p
    w_dir = 0.25j * hankel1(0, k0_val * np.where(sm, 1.0, r)) - _INV_4PI * j0_kr * exp1(np.where(sm, 1.0, z))
    return np.where(sm, w_sm, w_dir)


def _helmholtz_3d_diff_symbol(kmag: np.ndarray, k0_val: float, sf: float, sc: float) -> np.ndarray:
    """Evaluate the exact 3D Helmholtz real difference Fourier symbol."""
    tf, tc = 0.5 * sf * sf, 0.5 * sc * sc
    g_fn = lambda w: w * _laplace_diff_symbol(w * w, sf, sc)  # noqa: E731
    sk = (kmag * sc < 1e-3) | (kmag < 1e-3 * k0_val)
    ks = np.where(sk, 1.0, kmag)
    val = (g_fn(ks + k0_val) + g_fn(ks - k0_val)) / (2.0 * ks)
    if not np.any(sk):
        return val
    t_n, t_w = 0.5 * (tc - tf) * _GL32_X + 0.5 * (tc + tf), 0.5 * (tc - tf) * _GL32_W
    th = 2.0 * kmag[sk, None] * k0_val * t_n[None, :]
    th2 = th * th
    tiny = th2 < 1e-6
    sinhc = np.where(tiny, 1.0 + th2 * ((1.0 / 6.0) + th2 / 120.0), np.sinh(np.where(tiny, 1.0, th)) / np.where(tiny, 1.0, th))
    out = val.copy()
    out[sk] = (np.exp(-t_n[None, :] * (kmag[sk, None] ** 2 + k0_val**2)) * (np.cosh(th) - 2.0 * t_n[None, :] * (k0_val**2) * sinhc)) @ t_w
    return out


def _maxwell_cos_erf_ab(r: np.ndarray, r2: np.ndarray, k0_val: float, sig: float, *, is_smooth: bool) -> tuple[np.ndarray, np.ndarray]:
    """Compute radial Maxwell ``(a_val, b_over_r2)`` for ``cos(kr)/(4pi r) * {erf|erfc}``."""
    ir, ik2, kr = 1.0 / r, 1.0 / (k0_val * k0_val), k0_val * r
    i4r, ckr, skr = _INV_4PI * ir, np.cos(kr), np.sin(kr)
    g_re, gp_re = ckr * i4r, (-k0_val * skr - ckr * ir) * i4r
    gpp_re = (-k0_val * k0_val * ckr + 2.0 * k0_val * skr * ir + 2.0 * ckr * ir * ir) * i4r
    h = erf(r / (_SQRT2 * sig)) if is_smooth else erfc(r / (_SQRT2 * sig))
    hp = ((1.0 if is_smooth else -1.0) * _SQRT_2_OVER_PI / sig) * np.exp(-0.5 * r2 / (sig * sig))
    f, fp, fpp = g_re * h, gp_re * h + g_re * hp, gpp_re * h + 2.0 * gp_re * hp - g_re * (r / (sig * sig)) * hp
    if is_smooth:
        f = f + 1j * (skr * i4r)
        fp = fp + 1j * ((k0_val * ckr - skr * ir) * i4r)
        fpp = fpp + 1j * ((-k0_val * k0_val * skr - 2.0 * k0_val * ckr * ir + 2.0 * skr * ir * ir) * i4r)
    return f + fp * (ik2 * ir), (fpp - fp * ir) * (ik2 / r2)


class DMKKernel(ABC):
    """Abstract base class for DMK kernel-splitting families."""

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
        raise NotImplementedError(f"{type(self).__name__} does not implement eval_smooth(dx, sigma)")

    @abstractmethod
    def eval_diff_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float) -> np.ndarray:
        """Evaluate the difference Fourier symbol :math:`\\hat{D}_\\ell`."""

    @abstractmethod
    def eval_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float) -> np.ndarray:
        """Evaluate the smoothly truncated root Fourier symbol."""

    def eval_periodic_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float) -> np.ndarray:
        """Evaluate the exact periodic root Fourier symbol."""
        raise NotImplementedError(f"{type(self).__name__} does not implement eval_periodic_root_fourier")

    def eval_local_residual_grad(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate :math:`\\nabla_{\\mathbf{r}} G_{\\mathrm{local}}(\\mathbf{r}; \\sigma)` with shape ``(dim, n_out, n_in, N)``."""
        raise NotImplementedError(f"{type(self).__name__} does not implement eval_local_residual_grad")

    def _eval_root_fourier_radial(self, tag: tuple[object, ...], k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float, *, k_osc: float = 0.0, as_complex: bool = False) -> np.ndarray:
        """Shared cached radial root Fourier symbol evaluator for scalar/Stokes kernels."""
        ks, sig, rt = _validate_k_grid(k_grid, self.dim), _validate_positive(sigma_root, "sigma_root"), _validate_positive(r_trunc, "r_trunc")
        k2 = sum(c * c for c in ks)
        terms = _eval_cached_root_radial(tag, self.dim, np.sqrt(k2), sig, rt, k_osc=k_osc)
        if len(terms) == 1:
            return terms[0].astype(np.complex128) if as_complex else terms[0]
        c0_h, c2_h = terms
        nz = k2 > 0.0
        return _assemble_isotropic_tensor(self.dim, ks, c0_h + c2_h / self.dim, -c2_h * np.where(nz, 1.0 / np.where(nz, k2, 1.0), 0.0), dtype=c0_h.dtype)


class LaplaceDMKKernel(DMKKernel):
    """Laplace Green's function DMK kernel splitting in 2D and 3D."""

    def __init__(self, dim: int) -> None:
        self.dim, self.n_in, self.n_out, self.is_complex = _validate_dim(dim), 1, 1, False

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Laplace Green's function."""
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return (_INV_4PI / r) if self.dim == 3 else (-_INV_2PI * np.log(r))

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Laplace short-range local residual."""
        sig, r = _validate_positive(sigma, "sigma"), np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return erfc(r / (_SQRT2 * sig)) * (_INV_4PI / r) if self.dim == 3 else _INV_4PI * exp1((r * r) / (2.0 * sig * sig))

    def eval_diff_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float) -> np.ndarray:
        """Evaluate the Laplace difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        return _laplace_diff_symbol(sum((c * c for c in ks[1:]), ks[0] * ks[0]), sf, sc)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Laplace kernel :math:`W_\\sigma` down to ``r = 0``."""
        return _laplace_smooth_radial(self.dim, np.linalg.norm(_validate_dx(dx, self.dim), axis=0), _validate_positive(sigma, "sigma"))

    def eval_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float) -> np.ndarray:
        """Evaluate the smoothly truncated Laplace root Fourier symbol."""
        return self._eval_root_fourier_radial(("laplace",), k_grid, sigma_root, r_trunc)

    def eval_periodic_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float) -> np.ndarray:
        """Evaluate the zero-mean periodic Laplace root symbol."""
        ks, sig = _validate_k_grid(k_grid, self.dim), _validate_positive(sigma_root, "sigma_root")
        k2 = sum(c * c for c in ks)
        nz = k2 > 0.0
        return np.where(nz, np.exp(-0.5 * sig * sig * k2) / np.where(nz, k2, 1.0), -0.5 * sig * sig)

    def eval_local_residual_grad(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate analytical gradient of Laplace local residual."""
        arr, sig = _validate_dx(dx, self.dim), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        nz = r2 > 0.0
        r2_s, r_s = np.where(nz, r2, 1.0), np.sqrt(np.where(nz, r2, 1.0))
        if self.dim == 3:
            xi = r_s / (_SQRT2 * sig)
            fac = np.where(nz, -(_INV_4PI / (r2_s * r_s)) * (erfc(xi) + (_SQRT_2_OVER_PI / sig) * r_s * np.exp(-xi * xi)), 0.0)
        else:
            fac = np.where(nz, -(_INV_2PI / r2_s) * np.exp(-r2_s / (2.0 * sig * sig)), 0.0)
        return (arr * fac[None, :])[:, None, None, :]


class YukawaDMKKernel(DMKKernel):
    """Yukawa (modified Helmholtz) DMK kernel splitting in 2D and 3D."""

    def __init__(self, dim: int, lam: float) -> None:
        self.dim, self.lam, self.n_in, self.n_out, self.is_complex = _validate_dim(dim), _validate_positive(lam, "lam"), 1, 1, False

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Yukawa Green's function."""
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return (np.exp(-self.lam * r) * (_INV_4PI / r)) if self.dim == 3 else (_INV_2PI * k0(self.lam * r))

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Yukawa short-range local residual."""
        sig, r = _validate_positive(sigma, "sigma"), np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        if self.dim == 3:
            x, c = r / (_SQRT2 * sig), self.lam * sig / _SQRT2
            um, gf = x - c, np.exp(-(x * x + c * c))
            pos = um >= 0.0
            tm = np.where(pos, gf * erfcx(np.where(pos, um, 0.0)), np.exp(-self.lam * r) * erfc(np.where(pos, 0.0, um)))
            return (_INV_8PI / r) * (tm + gf * erfcx(x + c))
        return _yukawa_2d_log_integral(r, self.lam, np.log((r * r) / 400.0), np.full_like(r, min(math.log(0.5 * sig * sig), math.log(100.0 / (self.lam * self.lam)))))

    def eval_diff_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float) -> np.ndarray:
        """Evaluate the Yukawa difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        return _laplace_diff_symbol(sum((c * c for c in ks[1:]), ks[0] * ks[0]) + self.lam * self.lam, sf, sc)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Yukawa kernel :math:`W_\\sigma` down to ``r = 0``."""
        return _yukawa_smooth_radial(self.dim, self.lam, np.linalg.norm(_validate_dx(dx, self.dim), axis=0), _validate_positive(sigma, "sigma"))

    def eval_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float) -> np.ndarray:
        """Evaluate the smoothly truncated Yukawa root Fourier symbol."""
        return self._eval_root_fourier_radial(("yukawa", self.lam), k_grid, sigma_root, r_trunc)

    def eval_periodic_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float) -> np.ndarray:
        """Evaluate the exact periodic Yukawa root symbol."""
        ks, sig = _validate_k_grid(k_grid, self.dim), _validate_positive(sigma_root, "sigma_root")
        k2_l2 = sum(c * c for c in ks) + self.lam * self.lam
        return np.exp(-0.5 * sig * sig * k2_l2) / k2_l2

    def eval_local_residual_grad(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate analytical gradient of Yukawa local residual."""
        arr, sig = _validate_dx(dx, self.dim), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        nz = r2 > 0.0
        r2_s, r_s = np.where(nz, r2, 1.0), np.sqrt(np.where(nz, r2, 1.0))
        if self.dim == 3:
            x, c = r_s / (_SQRT2 * sig), self.lam * sig / _SQRT2
            um, gf = x - c, np.exp(-(x * x + c * c))
            pos = um >= 0.0
            tm = np.where(pos, gf * erfcx(np.where(pos, um, 0.0)), np.exp(-self.lam * r_s) * erfc(np.where(pos, 0.0, um)))
            tp, lr = gf * erfcx(x + c), self.lam * r_s
            fac = np.where(nz, -(_INV_8PI / (r2_s * r_s)) * ((1.0 + lr) * tm + (1.0 - lr) * tp + (2.0 * _SQRT_2_OVER_PI / sig) * r_s * gf), 0.0)
        else:
            s_hi = min(math.log(0.5 * sig * sig), math.log(100.0 / (self.lam * self.lam)))
            fac = np.where(nz, -0.5 * _yukawa_2d_log_integral(r_s, self.lam, np.log(r2_s / 400.0), np.full_like(r_s, s_hi), extra_exp_s=-1.0), 0.0)
        return (arr * fac[None, :])[:, None, None, :]


class StokesDMKKernel(DMKKernel):
    """Stokeslet velocity DMK kernel splitting (Hasimoto/Beenakker) in 2D/3D."""

    def __init__(self, dim: int) -> None:
        self.dim = _validate_dim(dim)
        self.n_in, self.n_out, self.is_complex = self.dim, self.dim, False

    @property
    def derivative_order(self) -> int:
        """Return polynomial growth order of the Hasimoto Fourier factor."""
        return 1

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D free-space Stokeslet tensor."""
        arr = _validate_dx(dx, self.dim)
        r2 = np.sum(arr * arr, axis=0)
        r = np.sqrt(r2)
        diag, outer = (_INV_8PI / r, _INV_8PI / (r * r2)) if self.dim == 3 else (-_INV_4PI * np.log(r), _INV_4PI / r2)
        return _assemble_isotropic_tensor(self.dim, arr, diag, outer, dtype=np.float64)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Hasimoto short-range Stokeslet local residual."""
        arr, sig = _validate_dx(dx, self.dim), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        if self.dim == 3:
            r = np.sqrt(r2)
            xi = r / (_SQRT2 * sig)
            ec, gt, inv = erfc(xi), (2.0 / math.sqrt(math.pi)) * xi * np.exp(-xi * xi), _INV_8PI / r
            a_v, b_v = inv * (ec - gt), inv * (ec + gt) / r2
        else:
            z = r2 / (2.0 * sig * sig)
            ez = np.exp(-z)
            a_v, b_v = _INV_4PI * (0.5 * exp1(z) - ez), (_INV_4PI * ez) / r2
        return _assemble_isotropic_tensor(self.dim, arr, a_v, b_v, dtype=np.float64)

    def eval_diff_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float) -> np.ndarray:
        """Evaluate the Hasimoto Stokeslet difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        k2, tf, tc = sum(c * c for c in ks), 0.5 * sf * sf, 0.5 * sc * sc
        af, ac = tf * k2, tc * k2
        sm, phi_sm, nk2p, fact, tfp, tcp = ac < 1e-2, np.zeros_like(k2), np.ones_like(k2), 1.0, tf * tf, tc * tc
        for n in range(9):
            if n > 0:
                nk2p, fact, tfp, tcp = nk2p * (-k2), fact * n, tfp * tf, tcp * tc
            phi_sm = phi_sm + nk2p * ((tcp - tfp) / (fact * (n + 2)))
        phi = np.where(sm, phi_sm, ((1.0 + af) * np.exp(-af) - (1.0 + ac) * np.exp(-ac)) / np.where(sm, 1.0, k2 * k2))
        return _assemble_isotropic_tensor(self.dim, ks, k2 * phi, -phi, dtype=np.float64)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Stokeslet tensor :math:`W_\\sigma` down to ``r = 0``."""
        arr, sig = _validate_dx(dx, self.dim), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        av, bv = _stokes_smooth_ab(self.dim, np.sqrt(r2), sig)
        nz = r2 > 0.0
        return _assemble_isotropic_tensor(self.dim, arr, av, np.where(nz, bv / np.where(nz, r2, 1.0), 0.0), dtype=np.float64)

    def eval_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float) -> np.ndarray:
        """Evaluate the smoothly truncated Stokeslet root Fourier symbol."""
        return self._eval_root_fourier_radial(("stokes",), k_grid, sigma_root, r_trunc)

    def eval_periodic_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float) -> np.ndarray:
        """Evaluate the zero-mean periodic Hasimoto Stokeslet root symbol."""
        ks, sig = _validate_k_grid(k_grid, self.dim), _validate_positive(sigma_root, "sigma_root")
        k2, t0 = sum(c * c for c in ks), 0.5 * sig * sig
        nz = k2 > 0.0
        k2_s = np.where(nz, k2, 1.0)
        phi = np.where(nz, (1.0 + t0 * k2) * np.exp(-t0 * k2) / k2_s, 0.0)
        return _assemble_isotropic_tensor(self.dim, ks, np.where(nz, phi, -t0 * (self.dim - 1.0) / self.dim), np.where(nz, -phi / k2_s, 0.0), dtype=np.float64)


@lru_cache(maxsize=128)
def _cached_helmholtz_2d_diff_direct(k0_val: float, sf: float, sc: float, u_k_bytes: bytes) -> np.ndarray:
    """Evaluate and cache the 2D Helmholtz difference symbol on a small ``|k|`` vector."""
    tf, tc = 0.5 * sf * sf, 0.5 * sc * sc
    tm = 0.5 * (tf + tc)
    t_n = np.concatenate([0.5 * (tm - tf) * _GL32_X + 0.5 * (tm + tf), 0.5 * (tc - tm) * _GL32_X + 0.5 * (tc + tm)])
    t_w = np.concatenate([0.5 * (tm - tf) * _GL32_W, 0.5 * (tc - tm) * _GL32_W])
    kc = np.frombuffer(u_k_bytes, dtype=np.float64)[:, None]
    return ((np.exp(-t_n[None, :] * ((kc - k0_val) ** 2)) * i0e(2.0 * t_n[None, :] * kc * k0_val)) @ t_w).astype(np.complex128)


class HelmholtzDMKKernel(DMKKernel):
    """Outgoing Helmholtz Green's function DMK kernel splitting in 2D and 3D."""

    def __init__(self, dim: int, k: float) -> None:
        self.dim, self.k, self.n_in, self.n_out, self.is_complex = _validate_dim(dim), _validate_positive(k, "k"), 1, 1, True

    @property
    def wavenumber(self) -> float:
        """Oscillatory Helmholtz wavenumber ``k``."""
        return self.k

    def eval_free_space(self, dx: np.ndarray) -> np.ndarray:
        """Evaluate the 2D or 3D outgoing Helmholtz Green's function."""
        r = np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return (np.exp(1j * self.k * r) * (_INV_4PI / r)) if self.dim == 3 else (0.25j * hankel1(0, self.k * r)).astype(np.complex128)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Helmholtz short-range local residual."""
        sig, r = _validate_positive(sigma, "sigma"), np.linalg.norm(_validate_dx(dx, self.dim), axis=0)
        return (np.cos(self.k * r) * erfc(r / (_SQRT2 * sig)) * (_INV_4PI / r) if self.dim == 3 else _INV_4PI * j0(self.k * r) * exp1((r * r) / (2.0 * sig * sig))).astype(np.complex128)

    def eval_diff_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float) -> np.ndarray:
        """Evaluate the entire Helmholtz difference Fourier symbol."""
        ks, sf, sc = _validate_diff_args(k_grid, self.dim, sigma_fine, sigma_coarse)
        kmag = np.sqrt(sum(c * c for c in ks))
        if self.dim == 3:
            return _helmholtz_3d_diff_symbol(kmag, self.k, sf, sc).astype(np.complex128)
        u_k, inv = np.unique(kmag.ravel(), return_inverse=True)
        if u_k.size <= 512:
            return _cached_helmholtz_2d_diff_direct(self.k, sf, sc, np.ascontiguousarray(u_k, dtype=np.float64).tobytes())[inv].reshape(kmag.shape)
        tf, tc = 0.5 * sf * sf, 0.5 * sc * sc
        tm = 0.5 * (tf + tc)
        t_n = np.concatenate([0.5 * (tm - tf) * _GL32_X + 0.5 * (tm + tf), 0.5 * (tc - tm) * _GL32_X + 0.5 * (tc + tm)])
        t_w = np.concatenate([0.5 * (tm - tf) * _GL32_W, 0.5 * (tc - tm) * _GL32_W])
        out = np.empty(u_k.size, dtype=np.float64)
        for s in range(0, u_k.size, 4096):
            kc = u_k[s : s + 4096, None]
            out[s : s + 4096] = (np.exp(-t_n[None, :] * ((kc - self.k) ** 2)) * i0e(2.0 * t_n[None, :] * kc * self.k)) @ t_w
        return out[inv].reshape(kmag.shape).astype(np.complex128)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth Helmholtz kernel :math:`W_\\sigma` down to ``r = 0``."""
        return _helmholtz_smooth_radial(self.dim, self.k, np.linalg.norm(_validate_dx(dx, self.dim), axis=0), _validate_positive(sigma, "sigma")).astype(np.complex128)

    def eval_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float) -> np.ndarray:
        """Evaluate the smoothly truncated Helmholtz root Fourier symbol."""
        return self._eval_root_fourier_radial(("helmholtz", self.k), k_grid, sigma_root, r_trunc, k_osc=self.k, as_complex=True)

    def eval_periodic_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float) -> np.ndarray:
        """Evaluate the exact periodic Helmholtz root symbol (non-resonant)."""
        ks, sig = _validate_k_grid(k_grid, self.dim), _validate_positive(sigma_root, "sigma_root")
        k2, k02 = sum(c * c for c in ks), self.k * self.k
        denom = k2 - k02
        if float(np.min(np.abs(denom))) < 1e-12 * k02:
            raise ValueError(f"Periodic Helmholtz resonance: lattice wavenumber matches k={self.k}")
        kmag, t0 = np.sqrt(k2), 0.5 * sig * sig
        if self.dim == 3:
            sk = kmag < 1e-6 * self.k
            k_s = np.where(sk, 1.0, kmag)
            wp, wm = k_s + self.k, k_s - self.k
            return np.where(sk, -(1.0 + sig * sig * k02) * math.exp(-t0 * k02) / k02, (np.exp(-t0 * wp * wp) / wp + np.exp(-t0 * wm * wm) / wm) / (2.0 * k_s)).astype(np.complex128)
        t_n, t_w, kf = 0.5 * t0 * (_GL48_X + 1.0), 0.5 * t0 * _GL48_W, kmag.ravel()
        g_loc_h = (np.exp(-t_n[None, :] * ((kf[:, None] - self.k) ** 2)) * i0e(2.0 * t_n[None, :] * kf[:, None] * self.k)) @ t_w
        return (1.0 / denom - g_loc_h.reshape(kmag.shape)).astype(np.complex128)

    def eval_local_residual_grad(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate analytical gradient of Helmholtz local residual."""
        arr, sig = _validate_dx(dx, self.dim), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        nz = r2 > 0.0
        r2_s, r_s = np.where(nz, r2, 1.0), np.sqrt(np.where(nz, r2, 1.0))
        kr = self.k * r_s
        if self.dim == 3:
            xi = r_s / (_SQRT2 * sig)
            ec = erfc(xi)
            lf = -(_INV_4PI / (r2_s * r_s)) * (ec + (_SQRT_2_OVER_PI / sig) * r_s * np.exp(-xi * xi))
            fac = np.where(nz, np.cos(kr) * lf - (self.k * np.sin(kr) / r_s) * (ec * (_INV_4PI / r_s)), 0.0)
        else:
            z = r2_s / (2.0 * sig * sig)
            fac = np.where(nz, -(_INV_2PI / r2_s) * j0(kr) * np.exp(-z) - (_INV_4PI * self.k / r_s) * jv(1, kr) * exp1(z), 0.0)
        return (arr * fac[None, :])[:, None, None, :].astype(np.complex128)


class MaxwellDMKKernel(DMKKernel):
    """3D electric dyadic Maxwell Green's function DMK kernel splitting."""

    def __init__(self, k: float) -> None:
        self.dim, self.k, self.n_in, self.n_out, self.is_complex = 3, _validate_positive(k, "k"), 3, 3, True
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
        ik2, g = 1.0 / (kr * kr), np.exp(1j * kr) * (_INV_4PI / r)
        return _assemble_isotropic_tensor(3, arr, g * (1.0 + (1j * kr - 1.0) * ik2), g * (-1.0 + (3.0 - 3j * kr) * ik2) / r2, dtype=np.complex128)

    def eval_local_residual(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the Maxwell short-range dyadic local residual."""
        arr, sig = _validate_dx(dx, 3), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        av, bv = _maxwell_cos_erf_ab(np.sqrt(r2), r2, self.k, sig, is_smooth=False)
        return _assemble_isotropic_tensor(3, arr, av, bv, dtype=np.complex128)

    def eval_smooth(self, dx: np.ndarray, sigma: float) -> np.ndarray:
        """Evaluate the smooth 3D Maxwell dyadic :math:`W_\\sigma` down to ``r = 0``."""
        arr, sig = _validate_dx(dx, 3), _validate_positive(sigma, "sigma")
        r2 = np.sum(arr * arr, axis=0)
        r, k0_v = np.sqrt(r2), self.k
        sm, kappa = (r < 0.25 * _SQRT2 * sig) & (k0_v * r < 0.25), _SQRT2 * k0_v * sig
        k2 = kappa * kappa
        ae = [_INV_2PI_32 * ((-1.0) ** n) / (math.factorial(n) * (2 * n + 1)) for n in range(8)]
        bc = [((-k2) ** m) / math.factorial(2 * m) for m in range(8)]
        ct = [complex(sum(ae[n] * bc[p - n] for n in range(p + 1)), (kappa * _INV_4PI / _SQRT2) * ((-k2) ** p) / math.factorial(2 * p + 1)) for p in range(8)]
        us = np.where(sm[None, :], arr / (_SQRT2 * sig), 0.0)
        xi2 = np.sum(us * us, axis=0)
        fh, fph, d2h, xp = np.zeros(r.shape, dtype=np.complex128), np.zeros(r.shape, dtype=np.complex128), np.zeros(r.shape, dtype=np.complex128), np.ones_like(r)
        for p in range(8):
            fh = fh + ct[p] * xp
            if p >= 1:
                fph = fph + (2 * p) * ct[p] * (xi2 ** (p - 1) if p > 1 else 1.0)
            if p >= 2:
                d2h = d2h + (2 * p * (2 * p - 2)) * ct[p] * (xi2 ** (p - 2) if p > 2 else 1.0)
            xp = xp * xi2
        ad, bd = _maxwell_cos_erf_ab(np.where(sm, 1.0, r), np.where(sm, 1.0, r2), k0_v, sig, is_smooth=True)
        av, bu = np.where(sm, fh / sig + fph / (sig * k2), ad), d2h / (sig * k2)
        out = np.empty((3, 3, arr.shape[1]), dtype=np.complex128)
        for i in range(3):
            for j in range(3):
                v = np.where(sm, bu * us[i] * us[j], bd * arr[i] * arr[j])
                out[i, j] = (av + v) if i == j else v
        return out

    def _apply_dyadic_fourier(self, k_grid: tuple[np.ndarray, ...], s_hat: np.ndarray) -> np.ndarray:
        """Apply ``(I - k k^T / k_0^2)`` to a scalar 3D Fourier symbol."""
        return _assemble_isotropic_tensor(3, k_grid, s_hat, (-1.0 / (self.k * self.k)) * s_hat, dtype=np.complex128)

    def eval_diff_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_fine: float, sigma_coarse: float) -> np.ndarray:
        """Evaluate the Maxwell dyadic difference Fourier symbol."""
        ks = _validate_k_grid(k_grid, 3)
        return self._apply_dyadic_fourier(ks, self._helm3d.eval_diff_fourier(ks, sigma_fine, sigma_coarse))

    def eval_root_fourier(self, k_grid: tuple[np.ndarray, ...], sigma_root: float, r_trunc: float) -> np.ndarray:
        """Evaluate the smoothly truncated Maxwell dyadic root Fourier symbol."""
        ks = _validate_k_grid(k_grid, 3)
        return self._apply_dyadic_fourier(ks, self._helm3d.eval_root_fourier(ks, sigma_root, r_trunc))
