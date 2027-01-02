# SPDX-License-Identifier: MIT
"""Certified windowed reduced kernel expansion (RKE) near-field table assembly."""

from __future__ import annotations

import hashlib
import numbers
import os
import sys
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, reduce
from itertools import pairwise
from math import prod, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial import Polynomial

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.table import NearFieldInteractionTable


_RadialProfile = Callable[[Any], Any]
_EULER_GAMMA = 0.57721566490153286060651209008240243104215933593992
_EXPINT_CF_MAX_ITERATIONS, _REAL_TABLE_IMAG_REL_TOL = 500, 1.0e-12
_CHANNEL_CACHE_FORMAT_VERSION = 2
WINDOW_COVERAGE_RELATIVE_TOLERANCE = 1.0e-12
MAX_AUTOMATIC_WINDOWED_ORDER, AUTOMATIC_WINDOW_THETA = 8, 16.0
MAX_AUTO_MATCHED_WINDOW_THETA = 512.0
MAX_AUTO_MATCHED_WINDOW_THETA_3D = 128.0
_AUTO_WINDOW_THETAS = (16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
WINDOWED_PROVENANCE_METHOD = "windowed_rke"
_DERIV_SUFFIX_MAP = {
    "Dx": (0, "target"), "Dy": (1, "target"), "Dz": (2, "target"),
    "SrcDx": (0, "source"), "SrcDy": (1, "source"), "SrcDz": (2, "source"),
}


class RKEAssemblyError(RuntimeError):
    """Base exception for refused RKE near-field table assemblies."""


class RKEWindowCoverageError(RKEAssemblyError):
    """Raised when ``|zeta|^{1/2} * b`` exceeds the declared ``window_theta``."""


class RKEWindowConditioningError(RKEAssemblyError):
    """Raised when windowed recombination condition number exceeds limit."""


class RKEParameterRangeError(RKEAssemblyError):
    """Raised when ``|parameter| * b`` exceeds the unwindowed assembly limit."""


class RKEQuadratureError(RKEAssemblyError):
    """Raised when an unwindowed remainder cannot be integrated to tolerance."""


def _req_int(
    name: str, value: Any, minimum: int = 0, maximum: int | None = None
) -> int:
    try:
        ival = int(value) if not isinstance(value, (bool, np.bool_)) else None
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if ival is None or ival != value or ival < minimum or (
        maximum is not None and ival > maximum
    ):
        raise ValueError(f"{name} must be an integer in range, got {value!r}")
    return ival

def _req_pos(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"{name} must be a real number, got {value!r} ({type(value).__name__})"
        )
    try:
        f = float(value)
    except OverflowError:
        f = float("inf")
    if not (np.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return f


def _channel_cache_file(
    cache_path: str | Path, subdir: str, prefix: str, key: str
) -> Path:
    dig = hashlib.sha256(key.encode("ascii")).hexdigest()[:24]
    return Path(f"{cache_path}.{subdir}") / f"{prefix}_{dig}.npz"

def _box_extent(root_extent: float, source_box_level: int) -> float:
    return _req_pos("box_extent", float(root_extent) * 0.5**source_box_level)

def _req_zeta(zeta: complex) -> complex:
    z = complex(zeta)
    if not (np.isfinite(z.real) and np.isfinite(z.imag)) or z == 0.0:
        raise ValueError("zeta must be finite and nonzero")
    return z

def _req_deriv(
    dim: int, ax: Any = None, kind: Any = None
) -> tuple[int | None, str | None]:
    if ax is None:
        if kind is not None:
            raise ValueError(f"deriv_kind requires deriv_axis, got {kind!r}")
        return None, None
    a = _req_int("deriv_axis", ax, 0, dim - 1)
    if (k := "target" if kind is None else str(kind)) not in ("target", "source"):
        raise ValueError(f"deriv_kind must be 'target' or 'source', got {k!r}")
    return a, k


def _basis_l1_norms(table_or_q: Any, extent: float | None = None) -> np.ndarray:
    q = _req_int("q_order", table_or_q if extent else table_or_q.quad_order, 1)
    h = _req_pos("extent", extent if extent else table_or_q.source_box_extent)
    if q == 1:
        n1 = np.array([h], dtype=np.float64)
    else:
        xi = 0.5 * h * (np.polynomial.legendre.leggauss(q)[0] + 1.0)
        bw = barycentric_lagrange_weights(xi)
        gx, gw = np.polynomial.legendre.leggauss(max(16, 2 * q))
        cuts = np.concatenate(([0.0], xi, [h]))
        hf, md = 0.5 * np.diff(cuts)[:, None], 0.5 * (cuts[:-1] + cuts[1:])[:, None]
        pts, wts = (md + hf * gx[None, :]).ravel(), (hf * gw[None, :]).ravel()
        n1 = np.abs(evaluate_lagrange_basis_1d_all(xi, pts, weights=bw)) @ wts
    return n1 if extent is not None else reduce(
        np.multiply.outer, [n1] * int(table_or_q.dim)
    ).ravel()


def _generalized_exponential_integral_cf(order: float, x: np.ndarray) -> np.ndarray:
    order, x, tiny = float(order), np.asarray(x, dtype=np.float64), 1.0e-300
    b, c, d = x + order, np.full_like(x, 1.0 / tiny), 1.0 / (x + order)
    val = d.copy()
    for it in range(1, _EXPINT_CF_MAX_ITERATIONS + 1):
        num, b = -it * (it + order - 1.0), b + 2.0
        d = 1.0 / np.where(np.abs(b + num * d) < tiny, tiny, b + num * d)
        c = np.where(np.abs(b + num / c) < tiny, tiny, b + num / c)
        val = val * (upd := d * c)
        if np.all(np.abs(upd - 1.0) <= 8.0 * np.finfo(float).eps):
            return np.exp(-x) * val
    raise RuntimeError("generalized exponential-integral CF did not converge")


def _normalized_windowed_profiles_all(
    dim: int, p_star: int, r: np.ndarray, window_scale: float
) -> np.ndarray:
    import scipy.special as sps

    ra = np.asarray(r, dtype=np.float64)
    x = np.maximum((ra.ravel() ** 2) / (4.0 * window_scale), 1.0e-300)
    out = np.empty((p_star, x.size), dtype=np.float64)
    if dim == 2:
        for m in range(p_star):
            out[m] = 0.5 * sps.expn(m + 1, x)
        return out.reshape((p_star, *ra.shape))
    scale, sqx = (window_scale**-0.5) / (2.0 * np.sqrt(np.pi)), np.sqrt(x)
    out[0] = scale * (z0 := np.sqrt(np.pi) * sps.erfc(sqx) / sqx)
    if p_star == 1:
        return out.reshape((p_star, *ra.shape))
    large = x > 1.0
    if np.any(~large):
        xs, ex_s, cur = x[~large], np.exp(-x[~large]), z0[~large]
        for m in range(1, p_star):
            out[m, ~large] = scale * (cur := (ex_s - xs * cur) / (m - 0.5))
    if np.any(large):
        l_idx = np.flatnonzero(large)
        xl, ex_l = x[l_idx], np.exp(-x[l_idx])
        m_stars = np.clip(np.floor(xl - 0.5).astype(np.int64), 1, p_star - 1)
        for ms in np.unique(m_stars):
            si = l_idx[sub := m_stars == ms]
            xm, exm = xl[sub], ex_l[sub]
            c0 = _generalized_exponential_integral_cf(float(ms) + 0.5, xm)
            out[ms, si], cur = scale * c0, c0
            for m in range(int(ms), 1, -1):
                out[m - 1, si] = scale * (cur := (exm - (m - 0.5) * cur) / xm)
            cur = c0
            for m in range(int(ms), p_star - 1):
                out[m + 1, si] = scale * (cur := (exm - xm * cur) / (m + 0.5))
    return out.reshape((p_star, *ra.shape))


def windowed_channel_profile(
    dim: int, m: int, window_scale: float
) -> _RadialProfile:
    """Radial profile ``chi_m(r)`` of the physical windowed channel."""
    dim, m = _req_int("dim", dim, 2, 3), _req_int("m", m, 0)
    tw, fac = _req_pos("window_scale", window_scale), float(window_scale) ** m

    def profile(r: Any) -> Any:
        ra = np.asarray(r, dtype=np.float64)
        vals = fac * _normalized_windowed_profiles_all(dim, m + 1, ra, tw)[m]
        return float(vals) if (np.isscalar(r) or ra.ndim == 0) else vals

    return profile


def _selected_decay_root(zeta: complex) -> np.complex128:
    d = np.complex128(np.sqrt(np.complex128(zeta)))
    return -d if (d.real < 0.0 or (d.real == 0.0 and d.imag > 0.0)) else d


def _windowed_coefficients(scaled_zeta: complex, p_star: int) -> np.ndarray:
    coeffs, val = np.empty(p_star, dtype=np.complex128), np.complex128(1.0)
    for m in range(p_star):
        coeffs[m], val = val, val * (-complex(scaled_zeta)) / (m + 1)
    return coeffs


def _normalized_windowed_deriv_profiles_all(
    dim: int, p_star: int, r: np.ndarray, window_scale: float
) -> np.ndarray:
    import scipy.special as sps

    ra = np.asarray(r, dtype=np.float64)
    rf = ra.ravel()
    x = np.maximum((rf * rf) / (4.0 * window_scale), 1.0e-300)
    out, ex = np.empty((p_star, rf.size), dtype=np.float64), np.exp(-x)
    if dim == 2:
        out[0] = -ex / (4.0 * window_scale * x)
    else:
        sqx = np.sqrt(x)
        emh = ex / x + 0.5 * np.sqrt(np.pi) * sps.erfc(sqx) / (x * sqx)
        out[0] = -(window_scale**-1.5) / (4.0 * np.sqrt(np.pi)) * emh
    if p_star > 1:
        out[1:] = -_normalized_windowed_profiles_all(
            dim, p_star - 1, rf, window_scale
        ) / (2.0 * window_scale)
    return out.reshape((p_star, *ra.shape))


def _small_x_deriv_series(
    dim: int, zeta: complex, decay: np.complex128, tw: float,
    p_star: int, coeffs: np.ndarray, r_small: np.ndarray,
) -> np.ndarray:
    ra = np.asarray(r_small, dtype=np.float64)
    x, n_s = (ra * ra) / (4.0 * tw), 28
    acc, nz = np.zeros(ra.shape, dtype=np.complex128), ra > 0.0

    def _done(d: np.ndarray, a: np.ndarray) -> bool:
        return float(np.max(np.abs(d))) <= 1e-17 * max(1.0, float(np.max(np.abs(a))))

    def _sum_3d(term: np.ndarray, ar2_s: np.ndarray, n0: int) -> np.ndarray:
        sub = np.zeros(term.shape, dtype=np.complex128)
        for k in range(n_s):
            n = n0 + 2 * k
            term = term * ar2_s / ((n - 1) * n) if k > 0 else term
            sub += (d := -(1.0 - n) * term / (4.0 * np.pi))
            if k >= 2 and _done(d, sub):
                break
        return sub

    if dim == 2:
        z_tw, log_as = complex(zeta) * tw, np.log(decay * np.sqrt(tw))
        harm, term = 0.0, np.full(ra.shape, z_tw, dtype=np.complex128)
        for k in range(1, p_star):
            harm += 1.0 / k
            term = term * (z_tw * x) / (k * (k - 1)) if k > 1 else term
            acc += term * (harm - _EULER_GAMMA - 2.0 * log_as)
        if np.any(nz):
            r_nz, x_nz = ra[nz], x[nz]
            log_ar2 = np.log(0.5 * decay * r_nz)
            w_k = np.full(r_nz.shape, z_tw, dtype=np.complex128)
            for j in range(2, p_star + 1):
                w_k = w_k * (z_tw * x_nz) / (j * j)
            hk, sub = harm, np.zeros(r_nz.shape, dtype=np.complex128)
            for k in range(p_star, p_star + n_s):
                hk += 1.0 / k
                w_k = w_k * (z_tw * x_nz) / (k * k) if k > p_star else w_k
                sub += (d := w_k * (2.0 * k * (hk - _EULER_GAMMA - log_ar2) - 1.0))
                if _done(d, sub):
                    break
            acc[nz] += sub
        acc /= 8.0 * np.pi * tw
        pf, sh = 1.0 / (8.0 * np.pi * tw), 1.0
    else:
        ar2 = (decay * ra) ** 2
        acc += _sum_3d(np.full(ra.shape, -(decay**3) / 6.0, np.complex128), ar2, 3)
        if np.any(nz):
            n0 = 2 * p_star
            e0 = (decay**n0) * (ra[nz] ** (n0 - 3)) / prod(range(2, n0 + 1))
            acc[nz] += _sum_3d(e0, ar2[nz], n0)
        pf, sh = 1.0 / (16.0 * np.pi * np.sqrt(np.pi) * (tw**1.5)), 1.5
    m_a, xj = np.arange(p_star, dtype=np.float64), np.ones(ra.shape)
    for j in range(n_s):
        xj = xj * (-x) / j if j > 0 else xj
        mk = m_a != (j + sh)
        acc += (d := pf * xj * np.sum(coeffs[mk] / (m_a[mk] - j - sh)))
        if j >= 2 and _done(d, acc):
            break
    return acc


def _make_remainder(
    dim: int, zeta: complex, kr: _RadialProfile, w_scale: float,
    p_star: int, *, deriv: bool,
) -> _RadialProfile:
    dim, p_star = _req_int("dim", dim, 2, 3), _req_int("p_star", p_star, 1)
    tw, zeta = _req_pos("window_scale", w_scale), _req_zeta(zeta)
    pref = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coeffs = _windowed_coefficients(zeta * tw, p_star)
    decay, sc = _selected_decay_root(zeta), pref * coeffs
    if deriv:
        def _eval_d(r: Any) -> Any:
            ra = np.asarray(r, dtype=np.float64)
            rf = ra.ravel()
            sm, res = (rf * rf) / (4.0 * tw) < 0.4, np.empty(rf.size, np.complex128)
            if np.any(sm):
                res[sm] = _small_x_deriv_series(
                    dim, zeta, decay, tw, p_star, coeffs, rf[sm]
                )
            if np.any(~sm):
                rb = rf[~sm]
                dp = _normalized_windowed_deriv_profiles_all(dim, p_star, rb, tw)
                res[~sm] = np.asarray(kr(rb)) - np.tensordot(sc, dp, (0, 0))
            out = res.reshape(ra.shape)
            return out.item() if (np.isscalar(r) or ra.ndim == 0) else out

        return _eval_d
    mp = np.arange(1, p_star, dtype=np.float64)
    if dim == 2:
        orig = (-np.log(decay * np.sqrt(tw)) - 0.5 * _EULER_GAMMA) / (2.0 * np.pi)
        orig -= np.sum(sc[1:] / (2.0 * mp))
    else:
        inv_sq = 1.0 / np.sqrt(np.pi * tw)
        orig = (-decay + inv_sq) / (4.0 * np.pi)
        orig -= np.sum(sc[1:] * (0.5 * inv_sq) / (mp - 0.5))

    def _eval(r: Any) -> Any:
        ra = np.asarray(r, dtype=np.float64)
        sr = np.where(at0 := (ra == 0.0), 1.0, ra)
        psi = _normalized_windowed_profiles_all(dim, p_star, sr, tw)
        res = np.where(at0, orig, np.asarray(kr(sr)) - np.tensordot(sc, psi, (0, 0)))
        return np.asarray(res).item() if (np.isscalar(r) or ra.ndim == 0) else res

    return _eval


def windowed_remainder_profile(
    dim: int, zeta: complex, kernel_radial: _RadialProfile,
    window_scale: float, p_star: int,
) -> _RadialProfile:
    """Radial profile of smooth windowed remainder ``R(r)`` with limit at 0."""
    return _make_remainder(
        dim, zeta, kernel_radial, window_scale, p_star, deriv=False
    )


def windowed_deriv_remainder_profile(
    dim: int, zeta: complex, kernel_deriv_radial: _RadialProfile,
    window_scale: float, p_star: int,
) -> _RadialProfile:
    """Radial factor ``S(r) = R'(r) / r`` of the smooth remainder derivative."""
    return _make_remainder(
        dim, zeta, kernel_deriv_radial, window_scale, p_star, deriv=True
    )


def _radial_kernel(dim: int, kind: str, p: float | complex, deriv: bool):
    import scipy.special as sps

    dec = (
        _selected_decay_root(complex(p)) if kind == "Damped"
        else (-1j * p if dim == 3 and kind == "Helmholtz" else p)
    )

    def _f(r: Any) -> Any:
        ra = np.asarray(r)
        if dim == 3:
            ex = np.exp(-dec * ra)
            return (
                -(1.0 + dec * ra) * ex / (4.0 * np.pi * ra**3)
                if deriv else ex / (4.0 * np.pi * ra)
            )
        if kind == "Yukawa":
            return (
                -dec * sps.k1(dec * ra) / (2.0 * np.pi * ra)
                if deriv else sps.k0(dec * ra) / (2.0 * np.pi)
            )
        if kind == "Helmholtz":
            return (
                -0.25j * dec * sps.hankel1(1, dec * ra) / ra
                if deriv else 0.25j * sps.hankel1(0, dec * ra)
            )
        rc = np.asarray(ra, dtype=np.complex128)
        return (
            -dec * sps.kv(1, dec * rc) / (2.0 * np.pi * ra)
            if deriv else sps.kv(0, dec * rc) / (2.0 * np.pi)
        )

    return _f


def _real_parameter_unit_kernel(
    dim: int, kernel_type: str, theta: float
) -> tuple[complex, Any, _RadialProfile]:
    if kernel_type in ("Yukawa", "Helmholtz"):
        yuk = kernel_type == "Yukawa"
        return (
            complex(theta * theta if yuk else -(theta * theta)),
            np.float64 if yuk else np.complex128,
            _radial_kernel(dim, kernel_type, theta, False),
        )
    raise ValueError(f"Unsupported kernel_type {kernel_type!r}")


def damped_kernel_radial(dim: int, zeta: complex) -> _RadialProfile:
    """Radial kernel profile for a complex squared frequency ``zeta``."""
    return _radial_kernel(
        _req_int("dim", dim, 2, 3), "Damped", _req_zeta(zeta), False
    )


def damped_kernel_deriv_radial(dim: int, zeta: complex) -> _RadialProfile:
    """Radial derivative factor ``G'(r) / r`` for complex frequency ``zeta``."""
    return _radial_kernel(
        _req_int("dim", dim, 2, 3), "Damped", _req_zeta(zeta), True
    )


def _lagrange_diff_matrix(nodes: np.ndarray, bary: np.ndarray) -> np.ndarray:
    q = len(nodes)
    if q <= 1:
        return np.zeros((q, q), dtype=np.float64)
    diffs = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diffs, 1.0)
    dmat = bary[None, :] / (bary[:, None] * diffs)
    np.fill_diagonal(dmat, 0.0)
    np.fill_diagonal(dmat, -dmat.sum(axis=1))
    return dmat

@lru_cache(maxsize=32)
def _unit_gauss(q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nodes = 0.5 * (1.0 + np.polynomial.legendre.leggauss(q)[0])
    w = barycentric_lagrange_weights(nodes) if q > 1 else np.ones(1)
    return nodes, w, _lagrange_diff_matrix(nodes, w)


def _gauss_cardinals_quad(nodes, bw, target, v, bounds, *, deriv: bool = False):
    q, lo_b, hi_b = len(nodes), float(bounds[0]), float(bounds[1])
    cut = (14.0 if deriv else 13.0) * v
    d_lo, d_hi = np.maximum(lo_b - target, -cut), np.minimum(hi_b - target, cut)
    active, out = d_hi > d_lo, np.zeros((q, v.size), dtype=np.float64)
    if not np.any(active):
        return out
    gx, gw = np.polynomial.legendre.leggauss(
        max(32 if deriv else 28, q + (24 if deriv else 22))
    )

    def _panel(p_lo, p_hi, v_s):
        half, mid = 0.5 * (p_hi - p_lo), 0.5 * (p_hi + p_lo)
        delta = mid[:, None] + half[:, None] * gx[None, :]
        z = delta / (2.0 * v_s[:, None])
        kern = (
            (z / v_s[:, None] ** 2) * np.exp(-z * z)
            if deriv else np.exp(-z * z) / v_s[:, None]
        )
        b = evaluate_lagrange_basis_1d_all(nodes, target + delta, weights=bw)
        return np.einsum("qsg,sg->qs", b, kern * (half[:, None] * gw[None, :]))

    idx = np.flatnonzero(active)
    lo_a, hi_a, v_a = d_lo[idx], d_hi[idx], v[idx]
    if not (lo_b < target < hi_b):
        out[:, idx] = _panel(lo_a, hi_a, v_a)
        return out
    if np.any(m := lo_a < 0.0):
        out[:, idx[m]] += _panel(lo_a[m], np.minimum(hi_a[m], 0.0), v_a[m])
    if np.any(m := hi_a > 0.0):
        out[:, idx[m]] += _panel(np.maximum(lo_a[m], 0.0), hi_a[m], v_a[m])
    return out


def _gauss_cardinals(nodes, target, v, bounds, bw):
    v, t = np.asarray(v, dtype=np.float64), float(target)
    if len(nodes) > 6 or float(np.max(v)) > 0.3:
        return _gauss_cardinals_quad(nodes, bw, t, v, bounds)
    from scipy.special import erf, erfc

    lt, rt = bounds[0] - t, bounds[1] - t
    a, b, q = lt / (2.0 * v), rt / (2.0 * v), len(nodes)
    mass = (
        erfc(a) - erfc(b) if lt >= 0.0
        else erfc(-b) - erfc(-a) if rt <= 0.0 else erf(b) - erf(a)
    )
    mom = np.empty((q, v.size), dtype=np.float64)
    mom[0] = sqrt(np.pi) * mass
    if q > 1:
        el, er = np.exp(-a * a), np.exp(-b * b)
        for j in range(1, q):
            m = 2.0 * v * ((lt ** (j - 1)) * el - (rt ** (j - 1)) * er)
            mom[j] = m + 2.0 * (j - 1) * (v * v) * mom[j - 2] if j > 1 else m
    mon = np.array([
        (Polynomial.fromroots(oth - t) if (oth := np.delete(nodes, i)).size
         else Polynomial([1.0])).coef / float(prod(nodes[i] - oth))
        for i in range(q)
    ])
    return mon @ mom


def _gauss_cardinals_deriv(nodes, target, v, bounds, bw, dmat, base=None):
    v, t = np.asarray(v, dtype=np.float64), float(target)
    lo_b, hi_b = float(bounds[0]), float(bounds[1])
    if not (lo_b < t < hi_b):
        return _gauss_cardinals_quad(nodes, bw, t, v, bounds, deriv=True)
    sm, out = v <= 0.25, np.empty((len(nodes), v.size), dtype=np.float64)
    if np.any(sm):
        vs = v[sm]
        i_s = (
            _gauss_cardinals(nodes, t, vs, bounds, bw)
            if base is None else base[:, sm]
        )
        with np.errstate(over="ignore"):
            k0 = np.exp(-np.minimum(((lo_b - t) / (2.0 * vs)) ** 2, 800.0)) / vs
            k1 = np.exp(-np.minimum(((hi_b - t) / (2.0 * vs)) ** 2, 800.0)) / vs
        ends = evaluate_lagrange_basis_1d_all(nodes, np.array([lo_b, hi_b]), bw)
        out[:, sm] = ends[:, 0:1] * k0 - ends[:, 1:2] * k1 + dmat.T @ i_s
    if np.any(~sm):
        out[:, ~sm] = _gauss_cardinals_quad(nodes, bw, t, v[~sm], bounds, deriv=True)
    return out


def _heat_s_grid(distances, theta, order):
    breaks = {0.0, 1.0} | {
        pt for dist in np.asarray(distances, dtype=np.float64).ravel()
        for mult in (0.125, 0.5, 2.0)
        if 0.0 < (pt := mult * abs(float(dist)) * theta) < 1.0
    }
    for start, stop in pairwise(sorted(breaks)[1:]):
        nxt = start * 4.0
        while nxt < stop:
            breaks.add(nxt)
            nxt *= 4.0
    gl, gw = np.polynomial.legendre.leggauss(order)
    cuts = np.asarray(sorted(breaks), dtype=np.float64)
    half = 0.5 * np.diff(cuts)[:, None]
    return (
        (cuts[:-1, None] + half * (1.0 + gl)).ravel(),
        (half * gw).ravel(), order * (len(cuts) - 1),
    )


def _sep_setup(dim, q_order, h_in, theta_in, p_star, q_ord, d_ax, d_kind):
    dim, q = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    p, order = _req_int("p_star", p_star, 1), _req_int("quadrature_order", q_ord, 1)
    h, theta = float(h_in), float(theta_in)
    if not (np.isfinite(h) and h > 0.0 and np.isfinite(theta) and theta > 0.0):
        raise ValueError("require finite positive source_box_extent, window_theta")
    if not np.isfinite(h / theta) or h / theta > 1.0e150:
        raise ValueError("source_box_extent / window_theta overflows window scale")
    d_axis, dk = _req_deriv(dim, d_ax, d_kind)
    sc = (h / theta) ** 2 * (1.0 if dim == 2 else 1.0 / sqrt(np.pi))
    if d_axis is not None:
        sc = (sc * (1.0 if dk == "target" else -1.0)) / h
    return dim, q, p, order, h, theta, d_axis, sc


def separable_windowed_channel_entries(
    target, *, dim, q_order, source_box_extent, window_theta, p_star,
    source_bounds=None, quadrature_order=16, deriv_axis=None, deriv_kind=None,
):
    """Return one target's normalized channel entries and heat-node count."""
    dim, q, p, order, h, theta, d_axis, sc = _sep_setup(
        dim, q_order, source_box_extent, window_theta, p_star,
        quadrature_order, deriv_axis, deriv_kind,
    )
    x = np.asarray(target, dtype=float) / h
    if x.shape != (dim,) or not np.all(np.isfinite(x)):
        raise ValueError(f"target must be a finite length-{dim} coordinate")
    bnds = (
        np.tile([0.0, 1.0], (dim, 1)) if source_bounds is None
        else np.asarray(source_bounds, dtype=float) / h
    )
    if bnds.shape != (dim, 2) or not np.all(
        (bnds[:, 0] >= 0.0) & (bnds[:, 0] < bnds[:, 1]) & (bnds[:, 1] <= 1.0)
    ):
        raise ValueError("source_bounds must give a positive subinterval per axis")
    s, w, n_h = _heat_s_grid(bnds - x[:, None], theta, order)
    nodes, bw, dmat = _unit_gauss(q)
    ch, v = s ** (2 * np.arange(p)[:, None] + 1) * w, s / theta
    fac = [
        _gauss_cardinals_deriv(nodes, c, v, iv, bw, dmat)
        if ax == d_axis else _gauss_cardinals(nodes, c, v, iv, bw)
        for ax, (c, iv) in enumerate(zip(x, bnds, strict=True))
    ]
    sub = "ms,is,js->mij" if dim == 2 else "ms,is,js,ks->mijk"
    return sc * np.einsum(sub, ch, *fac), n_h


def separable_windowed_channel_family_batch(
    targets, *, dim, q_order, source_box_extent, window_theta, p_star,
    quadrature_order=16, deriv_axis=None, deriv_kind=None,
):
    """Evaluate normalized windowed channels for a batch of targets via BLAS."""
    dim, q, p, order, h, theta, d_axis, sc = _sep_setup(
        dim, q_order, source_box_extent, window_theta, p_star,
        quadrature_order, deriv_axis, deriv_kind,
    )
    pts = np.asarray(targets, dtype=np.float64) / h
    if pts.ndim != 2 or pts.shape[1] != dim:
        raise ValueError(f"targets must have shape (n_targets, {dim})")
    if (n_t := pts.shape[0]) == 0:
        return np.empty((0, p, *([q] * dim)), dtype=np.float64)
    uniq_x, inv = np.unique(pts.ravel(), return_inverse=True)
    ax_idx = inv.reshape(n_t, dim)
    dists = np.concatenate((np.abs(uniq_x), np.abs(1.0 - uniq_x)))
    rep_d: list[float] = []
    for d in np.sort(dists[dists > 1e-14]):
        if not rep_d or d > 1.25 * rep_d[-1]:
            rep_d.append(float(d))
    s, w, _ = _heat_s_grid(rep_d, theta, order)
    v, n_u, n_s = s / theta, uniq_x.size, s.size
    nodes, bw, dmat = _unit_gauss(q)
    ub = np.array([0.0, 1.0], dtype=np.float64)
    f1d = np.empty((n_u, q, n_s), dtype=np.float64)
    for u in range(n_u):
        f1d[u] = _gauss_cardinals(nodes, uniq_x[u], v, ub, bw)
    tbls = [f1d] * dim
    if d_axis is not None:
        d1d = np.empty((n_u, q, n_s), dtype=np.float64)
        for ui in map(int, np.unique(ax_idx[:, d_axis])):
            d1d[ui] = _gauss_cardinals_deriv(
                nodes, uniq_x[ui], v, ub, bw, dmat, f1d[ui]
            )
        tbls[d_axis] = d1d
    sch = sc * ((s ** (2 * np.arange(p)[:, None] + 1)) * w)
    if dim == 2:
        f0, f1 = tbls[0][ax_idx[:, 0]], tbls[1][ax_idx[:, 1]]
        f0c = (f0[:, None, :, :] * sch[None, :, None, :]).reshape(n_t, p * q, n_s)
        return np.matmul(f0c, np.swapaxes(f1, 1, 2)).reshape(n_t, p, q, q)
    out = np.empty((n_t, p, q, q, q), dtype=np.float64)
    for lo in range(0, n_t, 128):
        hi = min(n_t, lo + 128)
        m = hi - lo
        f0, f1, f2 = (tbls[a][ax_idx[lo:hi, a]] for a in range(3))
        f01 = (f0[:, :, None, :] * f1[:, None, :, :]).reshape(m, q * q, n_s)
        f2c = (f2[:, None, :, :] * sch[None, :, None, :]).reshape(m, p * q, n_s)
        pa = np.matmul(f2c, np.swapaxes(f01, 1, 2))
        out[lo:hi] = np.moveaxis(pa.reshape(m, p, q, q, q), 2, 4)
    return out


def _entry_groups(
    tbl: NearFieldInteractionTable, ids: np.ndarray | None = None
) -> tuple[np.ndarray, dict[tuple[int, int], list[tuple[int, int]]]]:
    eids = np.asarray(
        tbl._get_invariant_entry_ids() if ids is None else ids, dtype=np.int64
    )
    cases, rem = np.divmod(eids, np.int64(tbl.n_pairs))
    smodes, tpts = np.divmod(rem, np.int64(tbl.n_q_points))
    groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for pos, (c, t, s) in enumerate(zip(cases, tpts, smodes, strict=True)):
        groups.setdefault((int(c), int(t)), []).append((pos, int(s)))
    return eids, groups


def _load_channel_data(
    fpath: Path, entry_ids: np.ndarray, n_channels: int
) -> np.ndarray | None:
    if not fpath.exists():
        return None
    try:
        with np.load(fpath, allow_pickle=False) as arc:
            si, sd, ss = arc["entry_ids"], arc["channel_data"], arc["sha256"]
        if (
            np.array_equal(si, entry_ids)
            and sd.shape == (n_channels, len(entry_ids))
            and np.all(np.isfinite(sd))
            and hashlib.sha256(sd.tobytes()).hexdigest() == str(ss.item())
        ):
            return sd
    except (OSError, TypeError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass
    return None


def _store_channel_data(
    fpath: Path, entry_ids: np.ndarray, channel_data: np.ndarray
) -> None:
    fpath.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=fpath.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        sha = hashlib.sha256(channel_data.tobytes()).hexdigest()
        np.savez(
            tmp, entry_ids=entry_ids, channel_data=channel_data, sha256=np.array(sha)
        )
        os.replace(tmp, fpath)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _build_or_load_channel_family(
    cache_path: str | Path, dim: int, q: int, lvl: int, root_ext: float,
    w_th: float, p_s: int, h_ord: int = 16, force: bool = False,
    d_axis: int | None = None,
) -> tuple[NearFieldInteractionTable, np.ndarray, np.ndarray]:
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

    knl: Any = (
        LaplaceKernel(dim) if d_axis is None
        else AxisTargetDerivative(int(d_axis), LaplaceKernel(dim))
    )
    base = NearFieldInteractionTable(
        dim=dim, quad_order=q, dtype=np.float64, sumpy_kernel=knl,
        derive_kernel_func=False, source_box_extent=float(root_ext) * 0.5**lvl,
        progress_bar=False,
    )
    base.source_box_level, base.window_theta, base.channel_index = lvl, w_th, 0
    ids, groups = _entry_groups(base)
    sfx = "" if d_axis is None else f"|da{int(d_axis)}"
    fpath = _channel_cache_file(
        cache_path, "windowed", "family",
        f"v{_CHANNEL_CACHE_FORMAT_VERSION}|d{dim}|q{q}|l{lvl}|"
        f"r{float(root_ext):.17g}|t{float(w_th):.17g}|p{p_s}|h{h_ord}{sfx}",
    )
    if not force and (sd := _load_channel_data(fpath, ids, p_s)) is not None:
        return base, ids, sd
    keys = list(groups)
    tgts = np.asarray([base.find_target_point(t, c) for c, t in keys], dtype=float)
    pkg = sys.modules.get("volumential.tables.windowed_rke")
    batch_fn = getattr(
        pkg, "separable_windowed_channel_family_batch",
        separable_windowed_channel_family_batch,
    )
    batch = batch_fn(
        tgts, dim=dim, q_order=q, source_box_extent=float(base.source_box_extent),
        window_theta=w_th, p_star=p_s, quadrature_order=h_ord,
        deriv_axis=d_axis, deriv_kind=None if d_axis is None else "target",
    )
    modes = np.asarray(base._get_all_mode_axes(), dtype=np.int64)
    ch = np.empty((p_s, len(ids)), dtype=np.float64)
    for idx, ki in enumerate(keys):
        pos, sm = np.asarray(groups[ki], dtype=np.int64).T
        ch[:, pos] = batch[idx][(slice(None), *modes[sm].T)]
    _store_channel_data(fpath, ids, ch)
    return base, ids, ch


def get_windowed_channel_table(
    cache_path: str | Path, dim: int, q_order: int, m: int, *,
    source_box_level: int = 0, root_extent: float = 2.0,
    window_theta: float = 16.0, force_recompute: bool = False,
    deriv_axis: int | None = None,
) -> NearFieldInteractionTable:
    """Return the cached normalized windowed channel table ``psi_m``."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    m, lvl = _req_int("m", m, 0), _req_int("source_box_level", source_box_level, 0)
    w_th = _req_pos("window_theta", window_theta)
    base, ids, data = _build_or_load_channel_family(
        cache_path, dim, q_order, lvl, root_extent, w_th, m + 1,
        force=force_recompute, d_axis=_req_deriv(dim, deriv_axis)[0],
    )
    base.channel_index, base.is_built = m, True
    base.set_reduced_table_data(ids, data[m])
    return base


def _build_radial_ppoly(
    fn: _RadialProfile, r_min: float, r_max: float, r_cut: float,
    *, deg: int = 12, tol: float = 1.0e-14,
) -> _RadialProfile:
    k = np.arange(deg + 1)
    tn, wd = np.cos(np.pi * k / deg), np.full(deg + 1, 2.0 / deg)
    wd[0] = wd[-1] = 1.0 / deg
    tm = np.cos(np.outer(k, k) * np.pi / deg) * wd[None, :]
    tm[[0, -1], :] *= 0.5
    lo, hi = max(0.0, float(r_min) * 0.999), float(r_max) * 1.001 + 1.0e-9
    edges = (
        [*np.linspace(lo, r_cut, 9), *np.linspace(r_cut, hi, 9)[1:]]
        if lo < r_cut < hi else list(np.linspace(lo, hi, 13))
    )
    work, done = list(pairwise(edges)), []
    for it in range(11):
        if not work:
            break
        pa, pb = np.array([p[0] for p in work]), np.array([p[1] for p in work])
        pts = 0.5 * (pa + pb)[:, None] + 0.5 * (pb - pa)[:, None] * tn[None, :]
        cc = np.asarray(fn(pts.ravel())).reshape(len(work), deg + 1) @ tm.T
        nxt = []
        for (a, b), c in zip(work, cc, strict=True):
            sc = max(float(np.max(np.abs(c))), 1.0e-30)
            if it < 10 and (b - a) > 1e-6 and np.max(np.abs(c[-2:])) > tol * sc:
                nxt.extend(((a, m := 0.5 * (a + b)), (m, b)))
            else:
                done.append((a, b, c))
        work = nxt
    done.sort(key=lambda item: item[0])
    ea, eb = np.array([d[0] for d in done]), np.array([d[1] for d in done])
    mid2, inv_h = ea + eb, 1.0 / (eb - ea)
    coeffs, n_p = np.ascontiguousarray(np.stack([d[2] for d in done])), len(done)

    def _eval(r: Any) -> np.ndarray:
        ra = np.asarray(r, dtype=np.float64)
        rf = ra.ravel()
        idx = np.clip(np.searchsorted(ea, rf, side="right") - 1, 0, n_p - 1)
        u = (2.0 * rf - mid2[idx]) * inv_h[idx]
        b1 = b2 = np.zeros(rf.size, coeffs.dtype)
        for j in range(deg, 0, -1):
            b2, b1 = b1, 2.0 * u * b1 - b2 + coeffs[idx, j]
        return (u * b1 - b2 + coeffs[idx, 0]).reshape(ra.shape)

    return _eval


def _opt_bernstein_t(decay_exp: float, th_abs: float) -> float:
    if th_abs <= 0.0:
        return float("inf")
    rhs = 2.0 * decay_exp / th_abs
    t = (3.0 * rhs) ** (1.0 / 3.0) if rhs < 2.0 else float(np.arcsinh(rhs))
    for _ in range(12):
        sh = float(np.sinh(t))
        if (df := t * sh) == 0.0:
            break
        dt = (t * float(np.cosh(t)) - sh - rhs) / df
        t = max(1.0e-12, t - dt)
        if abs(dt) <= 1.0e-13 * t:
            break
    return t


def _far_target_quad_orders(
    tgts: np.ndarray, h: float, q: int, n_nodes: int,
    w_scale: float | None, th_abs: float, is_deriv: bool,
) -> np.ndarray:
    orders = np.full(len(tgts), n_nodes, dtype=np.int64)
    if w_scale is None or len(tgts) == 0:
        return orders
    fc = max(12, 2 * q, int(np.ceil(th_abs / 2.0)) + 10)
    n_min = min(n_nodes, fc + int(fc == q or (fc % 2 == 1 and q % 2 == 1)))
    if n_min >= n_nodes:
        return orders
    u = tgts / h
    da = np.abs(u - np.clip(u, 0.0, 1.0))
    d2_u = np.sum(da * da, axis=1)
    far = (d2_u * (h * h)) > 160.0 * w_scale
    if not np.any(far):
        return orders
    uf, daf, d2f = u[far], da[far], d2_u[far, None]
    xi, eta = 2.0 * uf - 1.0, 2.0 * np.sqrt(np.maximum(d2f - daf * daf, 0.0))
    a_ell = 0.5 * (np.hypot(xi - 1.0, eta) + np.hypot(xi + 1.0, eta))
    rho = np.min(a_ell + np.sqrt(np.maximum(a_ell * a_ell - 1.0, 0.0)), axis=1)
    t_max = np.log(np.maximum(rho, 1.0 + 1.0e-15))
    decay_exp = 48.0 if is_deriv else 44.0
    t_use = np.minimum(t_max, _opt_bernstein_t(decay_exp, th_abs))
    osc = 0.5 * th_abs * np.sinh(t_use) if th_abs > 0.0 else 0.0
    n_req = np.clip(
        np.ceil(0.5 * (q - 1 + (decay_exp + osc) / t_use)).astype(np.int64),
        n_min, n_nodes,
    )
    buckets = np.empty_like(n_req)
    for idx, nv in enumerate(n_req.tolist()):
        if nv <= n_min:
            buckets[idx] = n_min
        elif nv >= n_nodes:
            buckets[idx] = n_nodes
        else:
            step = max(4, 1 << max(2, int(nv).bit_length() - 3))
            b = ((nv + step - 1) // step) * step
            b += int(b == q or (b % 2 == 1 and q % 2 == 1))
            buckets[idx] = min(b, n_nodes)
    orders[far] = buckets
    return orders


def _smooth_remainder_entry_values(
    table: NearFieldInteractionTable, entry_ids: np.ndarray,
    remainder_radial: _RadialProfile, n_nodes: int, *,
    window_scale: float | None = None, theta_abs: float = 0.0,
    gauss_rule: Callable[[int], tuple[np.ndarray, np.ndarray]] = (
        np.polynomial.legendre.leggauss
    ),
    interpolate: bool = True, deriv_axis: int | None = None,
    deriv_sign: float = 1.0,
) -> np.ndarray:
    dim, q, h = int(table.dim), int(table.quad_order), float(table.source_box_extent)
    if entry_ids.size == 0:
        return np.zeros(0, dtype=np.complex128)
    _, groups = _entry_groups(table, entry_ids)
    m_ax = np.asarray(table._get_all_mode_axes(), dtype=np.int64)
    keys = list(groups.keys())
    tgts = np.asarray([table.find_target_point(t, c) for c, t in keys], dtype=float)
    xi = np.asarray([p[dim - 1] for p in table.q_points[:q]]) if q > 1 else None
    bw0 = barycentric_lagrange_weights(xi) if xi is not None else None
    vals = np.zeros(len(entry_ids), dtype=np.complex128)

    def _run(b_idx: np.ndarray, bn: int, efn: _RadialProfile) -> None:
        if b_idx.size == 0:
            return
        gx, gw = gauss_rule(bn)
        ax_n, ax_w = 0.5 * h * (gx + 1.0), 0.5 * h * gw
        bm = (
            evaluate_lagrange_basis_1d_all(xi, ax_n, bw0)
            if xi is not None else np.ones((1, bn))
        )
        bw = np.ascontiguousarray(bm * ax_w[None, :], dtype=np.float64)
        bwt = np.ascontiguousarray(bw.T)
        grids = np.meshgrid(*([ax_n] * dim), indexing="ij")
        step = (
            max(1, min(64, 524_288 // max(1, bn * bn))) if dim == 2
            else max(1, min(16, 2_000_000 // max(1, bn**3)))
        )
        for lo in range(0, len(b_idx), step):
            si = b_idx[lo : lo + step]
            tb, bc = tgts[si], len(si)
            r2, disp = np.zeros((bc, *grids[0].shape), dtype=np.float64), None
            for ax in range(dim):
                df = grids[ax][None, ...] - tb[:, ax].reshape((bc,) + (1,) * dim)
                r2 += df * df
                if deriv_axis is not None and ax == deriv_axis:
                    disp = (-deriv_sign) * df
            rv = np.asarray(efn(np.sqrt(r2)))
            rv = rv * disp if disp is not None else rv
            if dim == 2:
                mt = (bw @ rv) @ bwt
            else:
                t1 = (rv.reshape(bc * bn * bn, bn) @ bwt).reshape(bc, bn, bn, q)
                t2 = np.matmul(bw, t1.reshape(bc * bn, bn, q)).reshape(bc, bn, q, q)
                mt = np.matmul(bw, t2.reshape(bc, bn, q * q)).reshape(bc, q, q, q)
            for li, gi in enumerate(si):
                pos, sm = np.asarray(groups[keys[int(gi)]], dtype=np.int64).T
                vals[pos] = mt[li][tuple(m_ax[sm].T)]

    orders = _far_target_quad_orders(
        tgts, h, q, n_nodes, window_scale, theta_abs, deriv_axis is not None
    )
    efn: _RadialProfile = remainder_radial
    if interpolate and dim == 3 and int(np.sum(orders**3)) > 200_000:
        ax_hi = 0.5 * h * (gauss_rule(int(np.max(orders)))[0] + 1.0)
        md = np.min(np.abs(tgts[:, :, None] - ax_hi[None, None, :]), axis=2)
        xd = np.maximum(np.abs(tgts), np.abs(tgts - h))
        r_min = float(np.min(np.linalg.norm(md, axis=1)))
        r_max = float(np.max(np.linalg.norm(xd, axis=1)))
        efn = _build_radial_ppoly(
            remainder_radial, r_min, r_max,
            14.0 * sqrt(window_scale) if window_scale else 0.5 * r_max,
        )
    for bn in np.unique(orders).tolist():
        _run(np.flatnonzero(orders == bn), int(bn), efn)
    return vals


def _finalize_assembled_table(
    base: NearFieldInteractionTable, entry_ids: np.ndarray, values: np.ndarray,
    result_dtype: Any, *, source_box_extent: float | None = None,
    source_box_level: int = 0, preserve_symmetry_kernel: bool = False,
) -> NearFieldInteractionTable:
    ext = float(
        base.source_box_extent if source_box_extent is None else source_box_extent
    )
    res = NearFieldInteractionTable(
        dim=int(base.dim), quad_order=int(base.quad_order), dtype=result_dtype,
        sumpy_kernel=base.integral_knl if preserve_symmetry_kernel else None,
        derive_kernel_func=False, source_box_extent=ext,
        precomputed_q_points=base.q_points * (ext / float(base.source_box_extent)),
        progress_bar=False,
    )
    res.kernel_type = res.kernel_func = res.build_routing = None
    res.build_fallback_reason = res.builder_revision = None
    res.source_box_level, res.is_built = int(source_box_level), True
    res.set_reduced_table_data(entry_ids, np.asarray(values, dtype=result_dtype))
    return res


def _window_theta_cap(
    window_theta: float | str, *, dim: int | None = None
) -> tuple[bool, float]:
    if isinstance(window_theta, str):
        if window_theta != "auto":
            raise ValueError(
                f"window_theta must be positive or 'auto', got {window_theta!r}"
            )
        return True, (
            MAX_AUTO_MATCHED_WINDOW_THETA_3D
            if dim == 3
            else MAX_AUTO_MATCHED_WINDOW_THETA
        )
    return False, _req_pos("window_theta", window_theta)


def resolve_window_theta(
    theta: float, window_theta: float | str = AUTOMATIC_WINDOW_THETA,
    *, dim: int | None = None,
) -> float:
    """Resolve numeric or ``"auto"`` *window_theta* covering *theta*."""
    th = float(theta)
    if not np.isfinite(th) or th < 0.0:
        raise ValueError(f"theta must be finite non-negative, got {theta!r}")
    is_auto, cap = _window_theta_cap(window_theta, dim=dim)
    if is_auto:
        for cand in _AUTO_WINDOW_THETAS:
            if cand > cap:
                break
            if th <= cand * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
                return cand
        raise RKEWindowCoverageError(
            f"theta={th:g} exceeds max auto window_theta={cap:g}"
        )
    if th > cap * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
        raise RKEWindowCoverageError(f"theta={th:g} exceeds window_theta={cap:g}")
    return cap


def _assemble_unit(
    cache_path: str | Path, dim: int, q: int, z_u: complex, rad: _RadialProfile,
    phys_z: complex | None, r_dt: Any, lvl: int, root_ext: float,
    w_th_in: float | str, p_s: int, sq_in: int | None, mc: float, force: bool,
    h_ord: int, da: int | None, dk: str | None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    p_s = _req_int("p_star", p_s, 1)
    mc, z_u = _req_pos("max_condition", mc), _req_zeta(z_u)
    ext = _box_extent(root_ext, lvl)
    th_a = float(np.sqrt(abs(z_u)))
    w_th = resolve_window_theta(th_a, w_th_in, dim=dim)
    sq = (
        max(16, 2 * q, int(np.ceil(th_a / 2)) + 16, int(np.ceil(1.25 * w_th)) + 8)
        if sq_in is None else _req_int("smooth_quad_order", sq_in, 1)
    )
    sq += int(sq == q or (sq % 2 == 1 and q % 2 == 1))
    ub, ids, ch = _build_or_load_channel_family(
        cache_path, dim, q, 0, 1.0, w_th, p_s, h_ord, force, da
    )
    tw_u = 1.0 / (w_th * w_th)
    pref = 1.0 / (2.0 * np.pi) if dim == 2 else 1.0 / (4.0 * np.pi)
    coeffs = _windowed_coefficients(z_u * tw_u, p_s)
    ds = 1.0 if dk != "source" else -1.0
    rem_r = _make_remainder(dim, z_u, rad, tw_u, p_s, deriv=da is not None)
    rem_v = _smooth_remainder_entry_values(
        ub, ids, rem_r, sq, window_scale=tw_u, theta_abs=th_a,
        deriv_axis=da, deriv_sign=ds,
    )
    sc, area_sc = pref * coeffs, ext * ext
    esc = ext if da is not None else area_sc
    peaks = [
        float(esc * abs(sc[m]) * np.max(np.abs(ch[m]))) if ids.size else 0.0
        for m in range(p_s)
    ]
    vals = esc * (rem_v + ds * (sc @ ch))
    if not np.all(np.isfinite(vals)):
        raise RuntimeError("windowed assembly produced non-finite entries")
    r_pk = float(esc * np.max(np.abs(rem_v))) if vals.size else 0.0
    cond = (sum(peaks) + r_pk) / max(
        float(np.max(np.abs(vals))) if vals.size else 0.0, 1.0e-300
    )
    if cond > mc:
        raise RKEWindowConditioningError(f"ill-conditioned ({cond:.3e} > {mc:.1e})")
    m_im = float(np.max(np.abs(vals.imag))) if vals.size else 0.0
    if np.dtype(r_dt) == np.dtype(np.float64):
        ref = max(float(np.max(np.abs(vals.real))), 1e-300)
        if m_im > _REAL_TABLE_IMAG_REL_TOL * ref:
            raise RuntimeError(f"real table has imaginary part ({m_im:g})")
        vals = np.ascontiguousarray(vals.real)
    res = _finalize_assembled_table(
        ub, ids, vals, r_dt, source_box_extent=ext, source_box_level=lvl,
        preserve_symmetry_kernel=da is not None,
    )
    dz = phys_z if phys_z is not None else z_u / area_sc
    cert: dict[str, Any] = {
        "kernel_type": None, "parameter": None, "zeta": repr(dz),
        "zeta_real": float(dz.real), "zeta_imag": float(dz.imag), "theta": th_a,
        "dim": dim, "q_order": q, "source_box_level": lvl, "window_theta": w_th,
        "window_scale_t_w": float((ext / w_th) ** 2), "p_star": p_s,
        "smooth_quad_order": sq, "coefficient_bound": float(np.max(np.abs(coeffs))),
        "per_channel_peak": peaks, "remainder_peak": r_pk,
        "condition_number": float(cond), "truncation_tail_bound": 0.0,
        "assembled_max_abs_imag": m_im, "channel_builder": "separable",
        "channel_quadrature_orders": {"heat": h_ord},
        **({} if da is None else {"deriv_axis": da, "deriv_kind": dk}),
    }
    return res, cert


def assemble_windowed_parameterized_table(
    cache_path: str | Path, dim: int, kernel_type: str, q_order: int,
    parameter: float, *, source_box_level: int = 0, root_extent: float = 2.0,
    window_theta: float | str = 16.0, p_star: int = 6,
    smooth_quad_order: int | None = None, max_condition: float = 1.0e6,
    force_channel_recompute: bool = False, heat_order: int = 16,
    deriv_axis: int | None = None, deriv_kind: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a certified fixed-parameter Helmholtz or Yukawa table."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    base, sep, sfx = str(kernel_type).rpartition("-")
    if sep and (parsed := _DERIV_SUFFIX_MAP.get(sfx)) is not None:
        if (deriv_axis is not None or deriv_kind is not None) and (
            _req_deriv(dim, deriv_axis, deriv_kind) != parsed
        ):
            raise ValueError(f"kernel_type={kernel_type!r} conflicts with deriv")
        fam, (da, dk) = base, _req_deriv(dim, *parsed)
    else:
        fam, (da, dk) = str(kernel_type), _req_deriv(dim, deriv_axis, deriv_kind)
    if fam not in ("Yukawa", "Helmholtz"):
        raise NotImplementedError("windowed RKE supports Helmholtz and Yukawa")
    lvl = _req_int("source_box_level", source_box_level, 0)
    param = _req_pos("parameter", parameter)
    th = param * _box_extent(root_extent, lvl)
    w_th = resolve_window_theta(th, window_theta, dim=dim)
    sgn = 1.0 if fam == "Yukawa" else -1.0
    try:
        pz = complex(sgn * param * param)
    except OverflowError:
        pz = complex(sgn * float("inf"))
    tbl, cert = _assemble_unit(
        cache_path, dim, q_order, complex(sgn * th * th),
        _radial_kernel(dim, fam, th, da is not None), pz,
        np.float64 if fam == "Yukawa" else np.complex128, lvl, root_extent, w_th,
        p_star, smooth_quad_order, max_condition, force_channel_recompute,
        heat_order, da, dk,
    )
    tbl._table_cache_request_kernel_type = kernel_type
    tbl._table_kernel_parameters = {"k" if fam == "Helmholtz" else "lam": param}
    cert.update(kernel_type=kernel_type, parameter=param, theta=th)
    return tbl, cert


def assemble_windowed_damped_table(
    cache_path: str | Path, dim: int, q_order: int, zeta: complex, *,
    source_box_level: int = 0, root_extent: float = 2.0,
    window_theta: float | str = 16.0, p_star: int = 6,
    smooth_quad_order: int | None = None, max_condition: float = 1.0e6,
    force_channel_recompute: bool = False, heat_order: int = 16,
    deriv_axis: int | None = None, deriv_kind: str | None = None,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble a certified fixed-parameter table at complex frequency ``zeta``."""
    dim, q_order = _req_int("dim", dim, 2, 3), _req_int("q_order", q_order, 1)
    da, dk = _req_deriv(dim, deriv_axis, deriv_kind)
    lvl, zc = _req_int("source_box_level", source_box_level, 0), _req_zeta(zeta)
    zu = zc * (_box_extent(root_extent, lvl) ** 2)
    tbl, cert = _assemble_unit(
        cache_path, dim, q_order, zu,
        _radial_kernel(dim, "Damped", zu, da is not None), zc, np.complex128,
        lvl, root_extent, window_theta, p_star, smooth_quad_order, max_condition,
        force_channel_recompute, heat_order, da, dk,
    )
    cert.update(
        kernel_type="Damped", zeta_phase_fraction=float(np.angle(zc) / np.pi)
    )
    return tbl, cert


@dataclass(frozen=True)
class WindowedTable:
    """Helmholtz or Yukawa potential (or first-derivative) table specification."""

    dim: int
    family: str
    parameter: float | complex
    deriv_axis: int | None = None
    deriv_kind: str | None = None

    @property
    def parameter_name(self) -> str:
        """Parameter name in :attr:`kernel`: ``"k"`` or ``"lam"``."""
        return "k" if self.family == "Helmholtz" else "lam"

    @property
    def derivative_tag(self) -> str | None:
        """Derivative suffix (``"Dx"``, ``"SrcDy"``, ...) or ``None``."""
        if self.deriv_axis is None:
            return None
        pfx = "SrcD" if self.deriv_kind == "source" else "D"
        return f"{pfx}{'xyz'[self.deriv_axis]}"

    @property
    def cache_name(self) -> str:
        """Cache ``kernel_type``, e.g. ``"Yukawa-Dx[lam=2.0]"``."""
        pfx = f"{self.family}-{t}" if (t := self.derivative_tag) else self.family
        return f"{pfx}[{self.parameter_name}={self.parameter!r}]"

    @property
    def kernel(self) -> Any:
        """Corresponding :mod:`sumpy` kernel with the default parameter name."""
        import sumpy.kernel as sk

        ev = isinstance(self.parameter, complex)
        base: Any = (
            sk.YukawaKernel(self.dim) if self.family == "Yukawa"
            else sk.HelmholtzKernel(self.dim, allow_evanescent=ev)
        )
        if self.deriv_axis is None:
            return base
        cls = (
            sk.AxisSourceDerivative if self.deriv_kind == "source"
            else sk.AxisTargetDerivative
        )
        return cls(self.deriv_axis, base)

    @property
    def value_dtype(self) -> type[np.generic]:
        """Return ``float64`` for Yukawa or ``complex128`` for Helmholtz."""
        return np.float64 if self.family == "Yukawa" else np.complex128

    def limit_exceeded(
        self, q_order: int, box_extent: float, *,
        window_theta: float | str = AUTOMATIC_WINDOW_THETA,
    ) -> str | None:
        """Reason the automatic builder refuses this table, or *None*."""
        nm = "wavenumber k" if self.family == "Helmholtz" else "screening lam"
        val, th = complex(self.parameter), abs(self.parameter) * float(box_extent)
        if not np.isfinite(val):
            return f"the {nm} = {self.parameter!r} is not finite"
        if isinstance(self.parameter, complex):
            if self.family == "Yukawa":
                return f"the {nm} = {self.parameter!r} is not real"
            if val.imag < 0.0:
                return f"the {nm} = {self.parameter!r} has negative imaginary part"
        elif val.real <= 0.0:
            return f"the {nm} = {self.parameter!r} is not positive"
        if q_order > MAX_AUTOMATIC_WINDOWED_ORDER:
            return f"the order {q_order} is above {MAX_AUTOMATIC_WINDOWED_ORDER}"
        cap = _window_theta_cap(window_theta, dim=self.dim)[1]
        if th > cap * (1.0 + WINDOW_COVERAGE_RELATIVE_TOLERANCE):
            return (
                f"|{self.parameter_name}| times the box width is {th:g}, "
                f"above {cap:g}"
            )
        if th * th < np.finfo(np.float64).tiny:
            return f"the {nm} = {self.parameter!r} is too small for float64"
        return None


def scalar_kernel_parameter(value: Any) -> float | complex | None:
    """Coerce *value* to ``float`` or nonzero-imag ``complex``, else *None*."""
    try:
        arr = np.asarray(value)
        if arr.size != 1 or arr.dtype.kind not in "iufc":
            return None
        num = complex(arr.item())
    except (TypeError, ValueError, OverflowError):
        return None
    return num.real if num.imag == 0.0 else complex(num.real + 0.0, num.imag)


def _unwrap_deriv(knl: Any) -> tuple[Any, int | None, str | None]:
    import sumpy.kernel as sk

    m = {sk.AxisTargetDerivative: "target", sk.AxisSourceDerivative: "source"}
    if (k := m.get(type(knl))) is not None:
        return knl.inner_kernel, int(knl.axis), k
    return knl, None, None


def kernel_parameter_name(kernel: Any) -> str | None:
    """Argument name giving the parameter of a Helmholtz or Yukawa *kernel*."""
    import sumpy.kernel as sk

    base = _unwrap_deriv(kernel)[0]
    if type(base) is sk.HelmholtzKernel:
        return str(base.helmholtz_k_name)
    return str(base.yukawa_lambda_name) if type(base) is sk.YukawaKernel else None


def find_windowed_table(kernel: Any, parameter: Any = None) -> WindowedTable | None:
    """Return the :class:`WindowedTable` spec for *kernel*, or *None*."""
    from volumential.kernels.free_space import maxwell_wave_number

    base, da, dk = _unwrap_deriv(kernel)
    if kernel_parameter_name(kernel) is None:
        if da is not None:
            return None
        fam, val = "Helmholtz", scalar_kernel_parameter(maxwell_wave_number(kernel))
    else:
        fam = "Helmholtz" if hasattr(base, "helmholtz_k_name") else "Yukawa"
        val = scalar_kernel_parameter(parameter)
    if val is None or kernel.dim not in (2, 3) or (
        da is not None and da not in range(kernel.dim)
    ):
        return None
    return WindowedTable(int(kernel.dim), fam, val, deriv_axis=da, deriv_kind=dk)


def assemble_windowed_table(
    cache_path: str | Path, spec: WindowedTable, q_order: int, **options: Any,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Assemble *spec*'s table: damped route for complex wavenumber, else real."""
    d_opts = (
        {"deriv_axis": spec.deriv_axis, "deriv_kind": spec.deriv_kind or "target"}
        if spec.deriv_axis is not None else {}
    )
    if isinstance(spec.parameter, complex):
        if spec.family != "Helmholtz" or spec.parameter.imag < 0.0:
            raise ValueError(
                "windowed tables need a real screening parameter, or a wavenumber "
                f"whose imaginary part is not negative; got {spec}"
            )
        tbl, cert = assemble_windowed_damped_table(
            cache_path, spec.dim, q_order, -(spec.parameter * spec.parameter),
            **d_opts, **options,
        )
        tag = spec.derivative_tag
        tbl._table_cache_request_kernel_type = (
            f"{spec.family}-{tag}" if tag is not None else spec.family
        )
        tbl._table_kernel_parameters = {"k": spec.parameter}
        return tbl, cert
    return assemble_windowed_parameterized_table(
        cache_path, spec.dim, spec.family, q_order, spec.parameter,
        **d_opts, **options,
    )


def build_windowed_table(
    cache_path: str | Path, spec: WindowedTable, q_order: int, *,
    kernel: Any = None, source_box_level: int = 0, root_extent: float = 1.0,
    window_theta: float | str = AUTOMATIC_WINDOW_THETA,
    force_channel_recompute: bool = False,
) -> tuple[NearFieldInteractionTable, dict[str, Any]]:
    """Build the table the manager's automatic builder caches for *spec*."""
    from volumential.tables.table import (
        EXTERNAL_TABLE_BUILD_METHOD,
        NearFieldInteractionTable,
    )

    asm, cert = assemble_windowed_table(
        cache_path, spec, q_order, source_box_level=source_box_level,
        root_extent=root_extent, window_theta=window_theta,
        force_channel_recompute=force_channel_recompute,
    )
    tbl = NearFieldInteractionTable(
        dim=spec.dim, quad_order=int(q_order), dtype=spec.value_dtype,
        sumpy_kernel=spec.kernel if kernel is None else kernel,
        derive_kernel_func=False, source_box_extent=float(asm.source_box_extent),
        progress_bar=False,
    )
    if spec.dim == 2:
        tbl.build_normalizer_table()
        setattr(tbl, "has_normalizers", True)  # noqa: B010
    ids, values = asm.get_reduced_table_data()
    if not np.array_equal(np.sort(tbl._get_invariant_entry_ids()), np.sort(ids)):
        raise RuntimeError(f"table of {kernel} has unexpected representatives")
    tbl.set_reduced_table_data(ids, values)
    tbl.build_method = EXTERNAL_TABLE_BUILD_METHOD
    prov: dict[str, Any] = {
        "method": WINDOWED_PROVENANCE_METHOD, "family": spec.family,
        "parameter": spec.parameter,
        "heat_order": cert["channel_quadrature_orders"]["heat"],
        **{k: cert[k] for k in (
            "theta", "window_theta", "p_star",
            "smooth_quad_order", "condition_number",
        )},
        **({} if spec.deriv_axis is None else {
            "deriv_axis": spec.deriv_axis, "deriv_kind": spec.deriv_kind or "target"
        }),
    }
    pname = kernel_parameter_name(tbl.integral_knl) or spec.parameter_name
    for k, v in (
        ("_table_kernel_parameters", {pname: spec.parameter}),
        ("source_box_level", int(source_box_level)),
        ("kernel_type_cached", None),
        *((f"provenance_{k}", v) for k, v in prov.items()),
    ):
        setattr(tbl, k, v)
    tbl.is_built = True
    return tbl, prov


__all__ = [
    "AUTOMATIC_WINDOW_THETA", "MAX_AUTOMATIC_WINDOWED_ORDER",
    "MAX_AUTO_MATCHED_WINDOW_THETA", "MAX_AUTO_MATCHED_WINDOW_THETA_3D",
    "WINDOWED_PROVENANCE_METHOD",
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE", "RKEAssemblyError",
    "RKEWindowConditioningError", "RKEWindowCoverageError", "WindowedTable",
    "assemble_windowed_damped_table", "assemble_windowed_parameterized_table",
    "assemble_windowed_table", "build_windowed_table", "damped_kernel_deriv_radial",
    "damped_kernel_radial", "find_windowed_table", "get_windowed_channel_table",
    "kernel_parameter_name", "resolve_window_theta", "scalar_kernel_parameter",
    "separable_windowed_channel_entries", "separable_windowed_channel_family_batch",
    "windowed_channel_profile", "windowed_deriv_remainder_profile",
    "windowed_remainder_profile",
]
