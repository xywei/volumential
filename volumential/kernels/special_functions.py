# SPDX-License-Identifier: MIT
"""Shared special functions, spherical harmonics, and polynomial basis tables.

Consolidates Schmidt-normalized associated Legendre polynomials and 3D solid
harmonics, stable reduced/scaled spherical Bessel and Hankel recurrences,
Chebyshev spectral transforms, and orthonormal tensor-product Legendre
child-to-parent shift matrices for Layer-1 kernel and FMM modules.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander


# ---------------------------------------------------------------------------
# 1. Schmidt-Normalized Associated Legendre & 3D Solid Harmonics
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def schmidt_recurrence_tables(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 3D Schmidt solid-harmonic recurrence tables ``(a, b, sec, sub)``."""
    p = int(order)
    n_modes = (p + 1) * (p + 1)
    a_nm = np.zeros(n_modes, dtype=np.float64)
    b_nm = np.zeros(n_modes, dtype=np.float64)
    sec_c = np.zeros(p + 1, dtype=np.float64)
    sub_c = np.zeros(p + 1, dtype=np.float64)
    for m in range(p + 1):
        sec_c[m] = 1.0 if m == 0 else math.sqrt((2.0 * m - 1.0) / (2.0 * m))
        sub_c[m] = math.sqrt(2.0 * m + 1.0)
    for n in range(p + 1):
        for m in range(n - 1):
            denom = math.sqrt(float(n * n - m * m))
            a_val = (2.0 * n - 1.0) / denom
            b_val = math.sqrt(float((n - 1) * (n - 1) - m * m)) / denom
            a_nm[n * (n + 1) + m] = a_val
            b_nm[n * (n + 1) + m] = b_val
            if m > 0:
                a_nm[n * (n + 1) - m] = a_val
                b_nm[n * (n + 1) - m] = b_val
    for arr in (a_nm, b_nm, sec_c, sub_c):
        arr.setflags(write=False)
    return a_nm, b_nm, sec_c, sub_c


@lru_cache(maxsize=64)
def schmidt_mode_parities(order: int) -> np.ndarray:
    """Return 3-bit ``(x, y, z)`` octant parity codes ``0..7`` for real SH."""
    p = int(order)
    n_sh = (p + 1) ** 2
    pars = np.empty(n_sh, dtype=np.int32)
    for n in range(p + 1):
        base = n * n
        pars[base] = (n & 1) << 2
        for k in range(1, n + 1):
            pz = (n - k) & 1
            px_cos = k & 1
            px_sin = (k - 1) & 1
            pars[base + 2 * k - 1] = px_cos | (pz << 2)
            pars[base + 2 * k] = px_sin | (1 << 1) | (pz << 2)
    pars.setflags(write=False)
    return pars


def eval_schmidt_pnm(order: int, u: np.ndarray | float) -> np.ndarray:
    """Evaluate Schmidt semi-normalized ``P~_n^m(u)`` (no CS phase)."""
    p = int(order)
    u_arr = np.asarray(u, dtype=np.float64)
    s = np.sqrt(np.maximum(0.0, 1.0 - u_arr * u_arr))
    out = np.zeros((p + 1, p + 1, *u_arr.shape), dtype=np.float64)
    out[0, 0] = 1.0
    for m in range(1, p + 1):
        out[m, m] = math.sqrt((2 * m - 1) / (2 * m)) * s * out[m - 1, m - 1]
    for m in range(p):
        out[m + 1, m] = math.sqrt(2 * m + 1) * u_arr * out[m, m]
        for n in range(m + 2, p + 1):
            denom = math.sqrt(n * n - m * m)
            c1 = (2 * n - 1) / denom
            c2 = math.sqrt((n - 1) ** 2 - m * m) / denom
            out[n, m] = c1 * u_arr * out[n - 1, m] - c2 * out[n - 2, m]
    return out


# ---------------------------------------------------------------------------
# 2. Reduced / Scaled Spherical Bessel & Hankel Recurrences
# ---------------------------------------------------------------------------


def eval_reduced_bessel_i_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate ``f_n(z) = (2n+1)!! i_n(z) / z^n`` stably for ``n = 0..order``."""
    p = int(order)
    za = np.asarray(z, dtype=np.float64)
    z2 = za * za
    z_max = float(np.max(za)) if za.size else 0.0
    n_start = p + 28
    if z_max > 0.0:
        n_start = max(
            n_start,
            math.ceil(z_max + 4.5 * math.sqrt(max(z_max, 1.0)) + 28.0),
        )
    out = np.empty((za.shape[0], p + 1), dtype=np.float64)
    q_next = np.zeros_like(za)
    q_curr = np.ones_like(za)
    for n in range(n_start, 0, -1):
        if n <= p:
            out[:, n] = q_curr
        coef = 1.0 / float((2 * n + 1) * (2 * n + 3))
        q_prev = q_curr + (coef * z2) * q_next
        q_next = q_curr
        q_curr = q_prev
        if (n & 31) == 0:
            big = q_curr > 1.0e100
            if np.any(big):
                sc = np.where(big, 1.0 / np.where(big, q_curr, 1.0), 1.0)
                q_curr = q_curr * sc
                q_next = q_next * sc
                if n <= p:
                    out[:, n : p + 1] *= sc[:, None]
    out[:, 0] = q_curr
    small = za < 1.0e-3
    f0 = np.where(
        small,
        1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)),
        np.sinh(np.where(small, 1.0, za)) / np.where(small, 1.0, za),
    )
    scale = f0 / out[:, 0]
    out *= scale[:, None]
    return out


def eval_reduced_bessel_k_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate ``g_n(z) = (2/pi) z^(n+1) k_n(z) / (2n-1)!!`` for ``0..order``."""
    p = int(order)
    za = np.asarray(z, dtype=np.float64)
    z2 = za * za
    out = np.empty((za.shape[0], p + 1), dtype=np.float64)
    ez = np.exp(-za)
    out[:, 0] = ez
    if p >= 1:
        out[:, 1] = ez * (1.0 + za)
    for n in range(1, p):
        coef = 1.0 / float((2 * n + 1) * (2 * n - 1))
        out[:, n + 1] = out[:, n] + (coef * z2) * out[:, n - 1]
    return out


def eval_reduced_bessel_j_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate reduced 3D spherical Bessel ``f_n(z) = (2n+1)!! j_n(z) / z^n``."""
    p = int(order)
    z_arr = np.asarray(z, dtype=np.complex128)
    n_pts = int(z_arr.shape[0])
    out = np.empty((n_pts, p + 1), dtype=np.complex128)
    if n_pts == 0:
        return out
    z2 = z_arr * z_arr
    for i in range(n_pts):
        zi = z_arr[i]
        az = abs(zi)
        if az < 1.0e-14:
            out[i, :] = 1.0
            continue
        z2i = z2[i]
        n_start = p + 36 + math.ceil(2.0 * az)
        q_next = 0.0 + 0.0j
        q_curr = 1.0 + 0.0j
        buf = np.empty(p + 1, dtype=np.complex128)
        for n in range(n_start, 0, -1):
            if n <= p:
                buf[n] = q_curr
            coef = 1.0 / float((2 * n + 1) * (2 * n + 3))
            q_prev = q_curr - (coef * z2i) * q_next
            q_next = q_curr
            q_curr = q_prev
            if (n & 15) == 0 and abs(q_curr) > 1.0e100:
                sc = 1.0 / abs(q_curr)
                q_curr *= sc
                q_next *= sc
                if n <= p:
                    buf[n:] *= sc
        buf[0] = q_curr
        if az < 0.05:
            f0 = (
                1.0
                - z2i / 6.0
                + (z2i * z2i) / 120.0
                - (z2i * z2i * z2i) / 5040.0
            )
            f1 = (
                1.0
                - z2i / 10.0
                + (z2i * z2i) / 280.0
                - (z2i * z2i * z2i) / 15120.0
            )
        else:
            sz = np.sin(zi)
            cz = np.cos(zi)
            f0 = sz / zi
            f1 = 3.0 * (sz - zi * cz) / (zi * z2i)
        norm_fac = (f0 / buf[0]) if abs(f0) >= abs(f1) else (f1 / buf[1])
        out[i, :] = buf * norm_fac
    return out


def eval_reduced_bessel_h_3d(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate reduced 3D Hankel ``g_n(z)`` with ``g_0 = e^{iz}``."""
    p = int(order)
    z_arr = np.asarray(z, dtype=np.complex128)
    n_pts = int(z_arr.shape[0])
    out = np.empty((n_pts, p + 1), dtype=np.complex128)
    if n_pts == 0:
        return out
    ez = np.exp(1j * z_arr)
    out[:, 0] = ez
    if p >= 1:
        out[:, 1] = ez * (1.0 - 1j * z_arr)
    z2 = z_arr * z_arr
    for n in range(1, p):
        coef = 1.0 / float((2 * n + 1) * (2 * n - 1))
        out[:, n + 1] = out[:, n] - (coef * z2) * out[:, n - 1]
    return out


def eval_scaled_sph_bessel_j_scalar(order: int, z: complex) -> np.ndarray:
    """Compute ``(2n+1)!! j_n(z) / z^n`` stably for scalar complex *z*."""
    p = int(order)
    zc = complex(z)
    out = np.zeros(p + 1, dtype=np.complex128)
    z2 = zc * zc
    if abs(zc) < 0.5:
        for n in range(p + 1):
            term = 1.0 + 0.0j
            acc = term
            for r in range(1, 35):
                term *= -0.5 * z2 / (r * (2 * n + 2 * r + 1))
                acc += term
                if abs(term) < 1e-16 * abs(acc):
                    break
            out[n] = acc
        return out
    m_top = max(p + 25, math.ceil(abs(zc)) + 30)
    rat = 1.0 + 0.0j
    ratios = np.empty(p, dtype=np.complex128)
    for n in range(m_top, -1, -1):
        rat = 1.0 / (1.0 - (z2 / ((2 * n + 3) * (2 * n + 5))) * rat)
        if n < p:
            ratios[n] = rat
    out[0] = np.sin(zc) / zc
    for n in range(p):
        out[n + 1] = out[n] * ratios[n]
    return out


def eval_sph_hankel1_scalar(l_max: int, z: complex) -> np.ndarray:
    """Compute spherical Hankel functions ``h_ell^(1)(z)`` for ``ell = 0..l_max``."""
    zc = complex(z)
    out = np.empty(l_max + 1, dtype=np.complex128)
    out[0] = -1j * np.exp(1j * zc) / zc
    if l_max == 0:
        return out
    out[1] = out[0] * (1.0 / zc - 1j)
    inv_z = 1.0 / zc
    for ell in range(2, l_max + 1):
        out[ell] = ((2 * ell - 1) * inv_z) * out[ell - 1] - out[ell - 2]
    return out


def eval_schmidt_solid_harmonics(
    order: int,
    xh: np.ndarray,
    yh: np.ndarray,
    zh: np.ndarray,
    gamma: float = 0.0,
) -> np.ndarray:
    """Evaluate Schmidt-normalized 3D regular solid harmonics ``R_{n,m}``."""
    p = int(order)
    n_pts = int(xh.shape[0])
    n_sh = (p + 1) * (p + 1)
    if n_pts == 0:
        return np.empty((0, n_sh), dtype=np.float64)
    a_nm, b_nm, sec_c, sub_c = schmidt_recurrence_tables(p)
    r2 = xh * xh + yh * yh + zh * zh
    out = np.empty((n_pts, n_sh), dtype=np.float64)
    sqrt2 = math.sqrt(2.0)

    cm = np.ones(n_pts, dtype=np.float64)
    sm = np.zeros(n_pts, dtype=np.float64)
    for m in range(p + 1):
        if m > 0:
            sc = sec_c[m]
            nc = sc * (xh * cm - yh * sm)
            ns = sc * (yh * cm + xh * sm)
            cm, sm = nc, ns
        c2, s2 = cm, sm
        if m == 0:
            out[:, 0] = c2
        else:
            base = m * m + 2 * m - 1
            out[:, base] = sqrt2 * c2
            out[:, base + 1] = sqrt2 * s2
        if m + 1 <= p:
            sb = sub_c[m] * zh
            c1, s1 = sb * c2, sb * s2
            n1 = m + 1
            if m == 0:
                out[:, n1 * n1] = c1
            else:
                base = n1 * n1 + 2 * m - 1
                out[:, base] = sqrt2 * c1
                out[:, base + 1] = sqrt2 * s1
            for n in range(m + 2, p + 1):
                idx_p = n * (n + 1) + m
                an_z = a_nm[idx_p] * zh
                bn_r2 = b_nm[idx_p] * r2
                c0 = an_z * c1 - bn_r2 * c2
                if m == 0:
                    out[:, n * n] = c0
                else:
                    s0 = an_z * s1 - bn_r2 * s2
                    base = n * n + 2 * m - 1
                    out[:, base] = sqrt2 * c0
                    out[:, base + 1] = sqrt2 * s0
                    s2, s1 = s1, s0
                c2, c1 = c1, c0

    if gamma > 0.0:
        fn = eval_reduced_bessel_i_3d(p, gamma * np.sqrt(r2))
        for n in range(p + 1):
            out[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
    return out


@lru_cache(maxsize=64)
def schmidt_diff_csr(
    order: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build exact sparse CSR differentiation operators ``(Dx, Dy, Dz)`` on
    Schmidt-normalized 3D Laplace solid harmonics ``R`` (``dR/dx = Dx @ R``).
    """
    p = int(order)
    n_sh = (p + 1) * (p + 1)
    sqrt2 = math.sqrt(2.0)

    def _idx_c(n: int, m: int) -> int:
        return n * n if m == 0 else n * n + 2 * m - 1

    def _idx_s(n: int, m: int) -> int:
        return n * n + 2 * m

    dx_rows: list[list[tuple[int, float]]] = [[] for _ in range(n_sh)]
    dy_rows: list[list[tuple[int, float]]] = [[] for _ in range(n_sh)]
    dz_rows: list[list[tuple[int, float]]] = [[] for _ in range(n_sh)]

    for n in range(1, p + 1):
        i0 = _idx_c(n, 0)
        dz_rows[i0].append((_idx_c(n - 1, 0), float(n)))
        if n >= 2:
            c_xy = -math.sqrt(float(n * (n - 1))) / sqrt2
            dx_rows[i0].append((_idx_c(n - 1, 1), c_xy))
            dy_rows[i0].append((_idx_s(n - 1, 1), c_xy))

        for m in range(1, n + 1):
            ic = _idx_c(n, m)
            is_ = _idx_s(n, m)
            if m <= n - 1:
                cz = math.sqrt(float(n * n - m * m))
                dz_rows[ic].append((_idx_c(n - 1, m), cz))
                dz_rows[is_].append((_idx_s(n - 1, m), cz))

            alpha = 0.5 * math.sqrt(float((n + m) * (n + m - 1)))
            if m == 1:
                a_s = alpha * sqrt2
                dx_rows[ic].append((_idx_c(n - 1, 0), a_s))
                dy_rows[is_].append((_idx_c(n - 1, 0), a_s))
            else:
                dx_rows[ic].append((_idx_c(n - 1, m - 1), alpha))
                dx_rows[is_].append((_idx_s(n - 1, m - 1), alpha))
                dy_rows[ic].append((_idx_s(n - 1, m - 1), -alpha))
                dy_rows[is_].append((_idx_c(n - 1, m - 1), alpha))

            if m + 1 <= n - 1:
                beta = 0.5 * math.sqrt(float((n - m) * (n - m - 1)))
                dx_rows[ic].append((_idx_c(n - 1, m + 1), -beta))
                dx_rows[is_].append((_idx_s(n - 1, m + 1), -beta))
                dy_rows[ic].append((_idx_s(n - 1, m + 1), -beta))
                dy_rows[is_].append((_idx_c(n - 1, m + 1), beta))

    def _pack(
        rows: list[list[tuple[int, float]]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        offs = np.zeros(n_sh + 1, dtype=np.int32)
        cols_l: list[int] = []
        vals_l: list[float] = []
        for r, entries in enumerate(rows):
            for c_id, val in entries:
                cols_l.append(c_id)
                vals_l.append(val)
            offs[r + 1] = len(cols_l)
        return (
            np.ascontiguousarray(offs, dtype=np.int32),
            np.ascontiguousarray(cols_l, dtype=np.int32),
            np.ascontiguousarray(vals_l, dtype=np.float64),
        )

    ox, cx, vx = _pack(dx_rows)
    oy, cy, vy = _pack(dy_rows)
    oz, cz, vz = _pack(dz_rows)
    return ox, cx, vx, oy, cy, vy, oz, cz, vz


# ---------------------------------------------------------------------------
# 3. Chebyshev & Orthonormal Tensor-Product Legendre Polynomial Helpers
# ---------------------------------------------------------------------------


def cheb_nodes_and_transform(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return first-kind Chebyshev nodes on ``[-1, 1]`` and transform matrix."""
    k = np.arange(n, dtype=np.float64)
    theta = (2.0 * k + 1.0) * (math.pi / (2.0 * n))
    x = np.cos(theta)
    m = np.arange(n, dtype=np.float64)[:, None]
    w_mat = (2.0 / n) * np.cos(m * theta[None, :])
    w_mat[0, :] *= 0.5
    return x, w_mat


def cheb_diff_matrix(n: int) -> np.ndarray:
    """Return spectral differentiation matrix in Chebyshev coefficient space."""
    d_mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n - 1, 0, -1):
        for m in range(k - 1, -1, -2):
            d_mat[m, k] = 2.0 * k
    d_mat[0, :] *= 0.5
    return d_mat


def eval_cheb_vander(x: np.ndarray, n: int) -> np.ndarray:
    """Evaluate Chebyshev polynomials :math:`T_0(x), \\dots, T_{n-1}(x)`."""
    xv = np.asarray(x, dtype=np.float64)
    t_mat = np.empty((xv.shape[0], n), dtype=np.float64)
    t_mat[:, 0] = 1.0
    if n > 1:
        t_mat[:, 1] = xv
    for k in range(2, n):
        t_mat[:, k] = 2.0 * xv * t_mat[:, k - 1] - t_mat[:, k - 2]
    return t_mat


def total_degree_multi_indices(
    dim: int, degree: int
) -> tuple[tuple[int, ...], ...]:
    """Return canonical total-degree multi-indices ``|alpha| <= degree``."""
    out: list[tuple[int, ...]] = []
    if dim == 2:
        for deg in range(degree + 1):
            for i in range(deg + 1):
                out.append((deg - i, i))
    else:
        for deg in range(degree + 1):
            for i in range(deg + 1):
                for j in range(deg - i + 1):
                    out.append((deg - i - j, j, i))
    return tuple(out)


def eval_orthonormal_legendre_basis(
    local_coords: np.ndarray,
    multi_indices: tuple[tuple[int, ...], ...],
    degree: int,
) -> np.ndarray:
    """Evaluate orthonormalized tensor-product Legendre basis on ``[-1, 1]^d``."""
    pts = np.asarray(local_coords, dtype=np.float64)
    n_pts, dim = pts.shape
    scale_1d = np.sqrt(
        0.5 * (2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0)
    )
    v_axes = [
        legvander(pts[:, a], degree) * scale_1d[None, :] for a in range(dim)
    ]
    n_cols = len(multi_indices)
    out = np.empty((n_pts, n_cols), dtype=np.float64)
    if dim == 2:
        for c, (ix, iy) in enumerate(multi_indices):
            out[:, c] = v_axes[0][:, ix] * v_axes[1][:, iy]
    else:
        for c, (ix, iy, iz) in enumerate(multi_indices):
            out[:, c] = v_axes[0][:, ix] * v_axes[1][:, iy] * v_axes[2][:, iz]
    return out


def legendre_child_to_parent_shift_1d(degree: int, sign: float) -> np.ndarray:
    """Build 1D shift ``S`` with ``P_parent(0.5*t + 0.5*sign) = P_child(t) @ S``."""
    q = degree + 2
    t, w = leggauss(q)
    scale = np.sqrt(
        0.5 * (2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0)
    )
    v_child = legvander(t, degree) * scale[None, :]
    v_parent = legvander(0.5 * t + 0.5 * sign, degree) * scale[None, :]
    return np.ascontiguousarray(
        v_child.T @ (w[:, None] * v_parent), dtype=np.float64
    )


def build_legendre_child_to_parent_shifts(
    dim: int,
    degree: int,
    multi_indices: tuple[tuple[int, ...], ...],
) -> dict[tuple[int, ...], np.ndarray]:
    """Build exact child-to-parent polynomial shift matrices for all orthants."""
    s_neg = legendre_child_to_parent_shift_1d(degree, -1.0)
    s_pos = legendre_child_to_parent_shift_1d(degree, +1.0)
    s_by_bit = {0: s_neg, 1: s_pos}
    m = len(multi_indices)
    shifts: dict[tuple[int, ...], np.ndarray] = {}

    if dim == 2:
        for ox in (0, 1):
            for oy in (0, 1):
                sx = s_by_bit[ox]
                sy = s_by_bit[oy]
                mat = np.zeros((m, m), dtype=np.float64)
                for r, (rx, ry) in enumerate(multi_indices):
                    for c, (cx, cy) in enumerate(multi_indices):
                        if rx <= cx and ry <= cy:
                            mat[r, c] = sx[rx, cx] * sy[ry, cy]
                shifts[(ox, oy)] = mat
    else:
        for ox in (0, 1):
            for oy in (0, 1):
                for oz in (0, 1):
                    sx = s_by_bit[ox]
                    sy = s_by_bit[oy]
                    sz = s_by_bit[oz]
                    mat = np.zeros((m, m), dtype=np.float64)
                    for r, (rx, ry, rz) in enumerate(multi_indices):
                        for c, (cx, cy, cz) in enumerate(multi_indices):
                            if rx <= cx and ry <= cy and rz <= cz:
                                mat[r, c] = (
                                    sx[rx, cx] * sy[ry, cy] * sz[rz, cz]
                                )
                    shifts[(ox, oy, oz)] = mat
    return shifts
