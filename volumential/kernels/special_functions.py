# SPDX-License-Identifier: MIT
"""Shared special functions, spherical harmonics, and polynomial basis tables."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import product

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander


@lru_cache(maxsize=64)
def schmidt_recurrence_tables(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 3D Schmidt solid-harmonic recurrence tables ``(a, b, sec, sub)``."""
    p = int(order)
    a_nm, b_nm = np.zeros((p + 1) ** 2), np.zeros((p + 1) ** 2)
    sec_c = np.array([1.0 if m == 0 else math.sqrt((2 * m - 1) / (2 * m))
                      for m in range(p + 1)])
    sub_c = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    for n in range(p + 1):
        for m in range(n - 1):
            den = math.sqrt(float(n * n - m * m))
            a_nm[n * (n + 1) + m] = a_nm[n * (n + 1) - m] = (2 * n - 1) / den
            b_nm[n * (n + 1) + m] = b_nm[n * (n + 1) - m] = (
                math.sqrt(float((n - 1) ** 2 - m * m)) / den
            )
    for arr in (a_nm, b_nm, sec_c, sub_c):
        arr.setflags(write=False)
    return a_nm, b_nm, sec_c, sub_c

@lru_cache(maxsize=64)
def schmidt_mode_parities(order: int) -> np.ndarray:
    """Return 3-bit ``(x, y, z)`` octant parity codes ``0..7`` for real SH."""
    p = int(order)
    pars = np.empty((p + 1) ** 2, dtype=np.int32)
    for n in range(p + 1):
        base = n * n
        pars[base] = (n & 1) << 2
        for k in range(1, n + 1):
            pz = (n - k) & 1
            pars[base + 2 * k - 1] = (k & 1) | (pz << 2)
            pars[base + 2 * k] = ((k - 1) & 1) | 2 | (pz << 2)
    pars.setflags(write=False)
    return pars

def eval_schmidt_pnm(order: int, u: np.ndarray | float) -> np.ndarray:
    """Evaluate Schmidt semi-normalized ``P~_n^m(u)`` (no CS phase)."""
    p = int(order)
    a_nm, b_nm, sec_c, sub_c = schmidt_recurrence_tables(p)
    ua = np.asarray(u, dtype=np.float64)
    s = np.sqrt(np.maximum(0.0, 1.0 - ua * ua))
    out = np.zeros((p + 1, p + 1, *ua.shape), dtype=np.float64)
    out[0, 0] = 1.0
    for m in range(1, p + 1):
        out[m, m] = sec_c[m] * s * out[m - 1, m - 1]
    for m in range(p):
        out[m + 1, m] = sub_c[m] * ua * out[m, m]
        for n in range(m + 2, p + 1):
            i = n * (n + 1) + m
            out[n, m] = a_nm[i] * ua * out[n - 1, m] - b_nm[i] * out[n - 2, m]
    return out

def eval_reduced_bessel_i_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate ``f_n(z) = (2n+1)!! i_n(z) / z^n`` stably for ``n = 0..order``."""
    p, za = int(order), np.asarray(z, dtype=np.float64)
    z2, zm = za * za, float(np.max(za)) if za.size else 0.0
    extra = math.ceil(zm + 4.5 * math.sqrt(max(zm, 1.0)) + 28.0) if zm > 0 else 0
    out = np.empty((za.shape[0], p + 1), dtype=np.float64)
    qn, qc = np.zeros_like(za), np.ones_like(za)
    for n in range(max(p + 28, extra), 0, -1):
        if n <= p:
            out[:, n] = qc
        qn, qc = qc, qc + (z2 / float((2 * n + 1) * (2 * n + 3))) * qn
        if (n & 31) == 0 and np.any(big := qc > 1.0e100):
            sc = np.where(big, 1.0 / np.where(big, qc, 1.0), 1.0)
            qc, qn = qc * sc, qn * sc
            if n <= p:
                out[:, n : p + 1] *= sc[:, None]
    out[:, 0] = qc
    sm = za < 1.0e-3
    sz = np.where(sm, 1.0, za)
    t0 = 1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0))
    out *= (np.where(sm, t0, np.sinh(sz) / sz) / out[:, 0])[:, None]
    return out

def _eval_reduced_bessel_kh(order: int, w: np.ndarray) -> np.ndarray:
    p, out = int(order), np.empty((w.shape[0], int(order) + 1), dtype=w.dtype)
    if w.shape[0] == 0:
        return out
    ew, w2 = np.exp(-w), w * w
    out[:, 0] = ew
    if p >= 1:
        out[:, 1] = ew * (1.0 + w)
    for n in range(1, p):
        c = 1.0 / float((2 * n + 1) * (2 * n - 1))
        out[:, n + 1] = out[:, n] + (c * w2) * out[:, n - 1]
    return out

def eval_reduced_bessel_k_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate ``g_n(z) = (2/pi) z^(n+1) k_n(z) / (2n-1)!!`` for ``0..order``."""
    return _eval_reduced_bessel_kh(order, np.asarray(z, dtype=np.float64))

def eval_reduced_bessel_h_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate reduced 3D Hankel ``g_n(z)`` with ``g_0 = e^{iz}``."""
    return _eval_reduced_bessel_kh(order, -1j * np.asarray(z, dtype=np.complex128))

def _reduced_bessel_j_scalar(p: int, zi: complex) -> np.ndarray:
    if (az := abs(zi)) < 1.0e-14:
        return np.ones(p + 1, dtype=np.complex128)
    z2 = zi * zi
    if az < 0.05:
        z4, z6 = z2 * z2, z2 * z2 * z2
        f0 = 1.0 - z2 / 6.0 + z4 / 120.0 - z6 / 5040.0
        f1 = 1.0 - z2 / 10.0 + z4 / 280.0 - z6 / 15120.0
    else:
        sz, cz = np.sin(zi), np.cos(zi)
        f0, f1 = sz / zi, 3.0 * (sz - zi * cz) / (zi * z2)
    if p == 0:
        return np.array([f0], dtype=np.complex128)
    qn, qc, buf = 0.0j, 1.0 + 0.0j, np.empty(p + 1, dtype=np.complex128)
    for n in range(p + 36 + math.ceil(2.0 * az), 0, -1):
        if n <= p:
            buf[n] = qc
        qn, qc = qc, qc - (z2 / float((2 * n + 1) * (2 * n + 3))) * qn
        if (n & 15) == 0 and abs(qc) > 1.0e100:
            qc, qn = qc * (sc := 1.0 / abs(qc)), qn * sc
            if n <= p:
                buf[n:] *= sc
    buf[0] = qc
    return buf * ((f0 / buf[0]) if abs(f0) >= abs(f1) else (f1 / buf[1]))

def eval_reduced_bessel_j_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate reduced 3D spherical Bessel ``f_n(z) = (2n+1)!! j_n(z) / z^n``."""
    p, za = int(order), np.asarray(z, dtype=np.complex128)
    if za.shape[0] == 0:
        return np.empty((0, p + 1), dtype=np.complex128)
    return np.vstack([_reduced_bessel_j_scalar(p, complex(zi)) for zi in za])

def eval_scaled_sph_bessel_j_scalar(order: int, z: complex) -> np.ndarray:
    """Compute ``(2n+1)!! j_n(z) / z^n`` stably for scalar complex *z*."""
    return _reduced_bessel_j_scalar(int(order), complex(z))

def eval_sph_hankel1_scalar(l_max: int, z: complex) -> np.ndarray:
    """Compute spherical Hankel functions ``h_ell^(1)(z)`` for ``ell = 0..l_max``."""
    zc, out = complex(z), np.empty(l_max + 1, dtype=np.complex128)
    out[0] = -1j * np.exp(1j * zc) / zc
    if l_max == 0:
        return out
    iz = 1.0 / zc
    out[1] = out[0] * (iz - 1j)
    for ell in range(2, l_max + 1):
        out[ell] = ((2 * ell - 1) * iz) * out[ell - 1] - out[ell - 2]
    return out

def eval_schmidt_solid_harmonics(
    order: int, xh: np.ndarray, yh: np.ndarray, zh: np.ndarray, gamma: float = 0.0
) -> np.ndarray:
    """Evaluate Schmidt-normalized 3D regular solid harmonics ``R_{n,m}``."""
    p, n_pts, n_sh = int(order), int(xh.shape[0]), (int(order) + 1) ** 2
    if n_pts == 0:
        return np.empty((0, n_sh), dtype=np.float64)
    a_nm, b_nm, sec_c, sub_c = schmidt_recurrence_tables(p)
    r2, sq2 = xh * xh + yh * yh + zh * zh, math.sqrt(2.0)
    out = np.empty((n_pts, n_sh), dtype=np.float64)
    def _put(n: int, m: int, c: np.ndarray, s: np.ndarray) -> None:
        if m == 0:
            out[:, n * n] = c
        else:
            out[:, n * n + 2 * m - 1], out[:, n * n + 2 * m] = sq2 * c, sq2 * s
    cm, sm = np.ones(n_pts), np.zeros(n_pts)
    for m in range(p + 1):
        if m > 0:
            sc = sec_c[m]
            cm, sm = sc * (xh * cm - yh * sm), sc * (yh * cm + xh * sm)
        c2, s2 = cm, sm
        _put(m, m, c2, s2)
        if m + 1 <= p:
            c1, s1 = (sb := sub_c[m] * zh) * c2, sb * s2
            _put(m + 1, m, c1, s1)
            for n in range(m + 2, p + 1):
                i = n * (n + 1) + m
                az, br = a_nm[i] * zh, b_nm[i] * r2
                c0, s0 = az * c1 - br * c2, (s1 if m == 0 else az * s1 - br * s2)
                _put(n, m, c0, s0)
                c2, c1, s2, s1 = c1, c0, s1, s0
    if gamma > 0.0:
        fn = eval_reduced_bessel_i_3d(p, gamma * np.sqrt(r2))
        for n in range(p + 1):
            out[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
    return out

@lru_cache(maxsize=64)
def schmidt_diff_csr(order: int) -> tuple[np.ndarray, ...]:
    """Build exact sparse CSR differentiation operators ``(Dx, Dy, Dz)``."""
    p, n_sh, sq2 = int(order), (int(order) + 1) ** 2, math.sqrt(2.0)
    dx, dy, dz = ([[] for _ in range(n_sh)] for _ in range(3))
    def _ic(n: int, m: int) -> int:
        return n * n if m == 0 else n * n + 2 * m - 1
    for n in range(1, p + 1):
        i0 = n * n
        dz[i0].append(((n - 1) ** 2, float(n)))
        if n >= 2:
            cxy, p1 = -math.sqrt(float(n * (n - 1))) / sq2, _ic(n - 1, 1)
            dx[i0].append((p1, cxy))
            dy[i0].append((p1 + 1, cxy))
        for m in range(1, n + 1):
            rc, rs = _ic(n, m), _ic(n, m) + 1
            if m <= n - 1:
                cz, pc = math.sqrt(float(n * n - m * m)), _ic(n - 1, m)
                dz[rc].append((pc, cz))
                dz[rs].append((pc + 1, cz))
            al = 0.5 * math.sqrt(float((n + m) * (n + m - 1)))
            if m == 1:
                dx[rc].append(((n - 1) ** 2, al * sq2))
                dy[rs].append(((n - 1) ** 2, al * sq2))
            else:
                pm = _ic(n - 1, m - 1)
                for mat, r, c, v in (
                    (dx, rc, pm, al), (dx, rs, pm + 1, al),
                    (dy, rc, pm + 1, -al), (dy, rs, pm, al),
                ):
                    mat[r].append((c, v))
            if m + 1 <= n - 1:
                bt = 0.5 * math.sqrt(float((n - m) * (n - m - 1)))
                pp = _ic(n - 1, m + 1)
                for mat, r, c, v in (
                    (dx, rc, pp, -bt), (dx, rs, pp + 1, -bt),
                    (dy, rc, pp + 1, -bt), (dy, rs, pp, bt),
                ):
                    mat[r].append((c, v))
    out: list[np.ndarray] = []
    for rows in (dx, dy, dz):
        offs = np.cumsum([0, *(len(r) for r in rows)], dtype=np.int32)
        cols = np.asarray([c for r in rows for c, _ in r], dtype=np.int32)
        vals = np.asarray([v for r in rows for _, v in r], dtype=np.float64)
        out.extend((offs, cols, vals))
    return tuple(out)

def cheb_nodes_and_transform(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return first-kind Chebyshev nodes on ``[-1, 1]`` and transform matrix."""
    k = np.arange(n, dtype=np.float64)
    th = (2.0 * k + 1.0) * (math.pi / (2.0 * n))
    w = (2.0 / n) * np.cos(k[:, None] * th[None, :])
    w[0, :] *= 0.5
    return np.cos(th), w

def cheb_diff_matrix(n: int) -> np.ndarray:
    """Return spectral differentiation matrix in Chebyshev coefficient space."""
    d = np.zeros((n, n), dtype=np.float64)
    for k in range(n - 1, 0, -1):
        d[k - 1 :: -2, k] = 2.0 * k
    d[0, :] *= 0.5
    return d

def eval_cheb_vander(x: np.ndarray, n: int) -> np.ndarray:
    """Evaluate Chebyshev polynomials :math:`T_0(x), \\dots, T_{n-1}(x)`."""
    xv = np.asarray(x, dtype=np.float64)
    t = np.empty((xv.shape[0], n), dtype=np.float64)
    t[:, 0] = 1.0
    if n > 1:
        t[:, 1] = xv
    for k in range(2, n):
        t[:, k] = 2.0 * xv * t[:, k - 1] - t[:, k - 2]
    return t

def total_degree_multi_indices(dim: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """Return canonical total-degree multi-indices ``|alpha| <= degree``."""
    if dim == 2:
        return tuple((d - i, i) for d in range(degree + 1) for i in range(d + 1))
    return tuple(
        (d - i - j, j, i) for d in range(degree + 1)
        for i in range(d + 1) for j in range(d - i + 1)
    )

def _orthonormal_legvander(x: np.ndarray, degree: int) -> np.ndarray:
    sc = np.sqrt(0.5 * (2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0))
    return legvander(x, degree) * sc[None, :]

def eval_orthonormal_legendre_basis(
    local_coords: np.ndarray, multi_indices: tuple[tuple[int, ...], ...],
    degree: int,
) -> np.ndarray:
    """Evaluate orthonormalized tensor-product Legendre basis on ``[-1, 1]^d``."""
    pts = np.asarray(local_coords, dtype=np.float64)
    idx = np.asarray(multi_indices, dtype=np.intp)
    out = np.ones((pts.shape[0], len(multi_indices)), dtype=np.float64)
    for a in range(pts.shape[1]):
        out *= _orthonormal_legvander(pts[:, a], degree)[:, idx[:, a]]
    return out

def legendre_child_to_parent_shift_1d(degree: int, sign: float) -> np.ndarray:
    """Build 1D shift ``S`` with ``P_parent(0.5*t + 0.5*sign) = P_child(t) @ S``."""
    t, w = leggauss(degree + 2)
    vc = _orthonormal_legvander(t, degree)
    vp = _orthonormal_legvander(0.5 * t + 0.5 * sign, degree)
    return np.ascontiguousarray(vc.T @ (w[:, None] * vp), dtype=np.float64)

def build_legendre_child_to_parent_shifts(
    dim: int, degree: int, multi_indices: tuple[tuple[int, ...], ...],
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact child-to-parent polynomial shift matrices for all orthants."""
    sb = tuple(legendre_child_to_parent_shift_1d(degree, s) for s in (-1.0, 1.0))
    idx, m = np.asarray(multi_indices, dtype=np.intp), len(multi_indices)
    shifts: dict[tuple[int, ...], np.ndarray] = {}
    for orthant in product((0, 1), repeat=dim):
        mat = np.ones((m, m), dtype=np.float64)
        for a, bit in enumerate(orthant):
            ri, ci = idx[:, a : a + 1], idx[None, :, a]
            mat *= np.where(ri <= ci, sb[bit][ri, ci], 0.0)
        shifts[orthant] = mat
    return shifts
