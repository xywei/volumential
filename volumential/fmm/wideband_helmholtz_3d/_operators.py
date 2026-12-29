# SPDX-License-Identifier: MIT
"""Wigner rotations, Sommerfeld plane-wave, Rokhlin grids, and NumPy modal ops."""

from __future__ import annotations

import itertools
import math
from functools import lru_cache

import numpy as np
from scipy.special import jv, roots_legendre

from volumential.fmm.wideband_helmholtz_3d._ggq_table import _get_evanescent_ggq
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _INV_4PI,
    _PWAxisPlan,
    _RokhlinGrid3D,
)
from volumential.kernels.special_functions import (
    eval_scaled_sph_bessel_j_scalar as _scaled_jn_hat,
    eval_schmidt_pnm as _schmidt_pnm,
    eval_sph_hankel1_scalar as _sph_hankel1_vec,
)


_CANONICAL_3D_R2: tuple[int, ...] = (
    4,
    5,
    6,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    17,
    18,
    19,
    22,
    27,
)
_R2_TO_RAD_ID: dict[int, int] = {r2: i for i, r2 in enumerate(_CANONICAL_3D_R2)}


def _next_5smooth_even(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= max(2, n)``."""
    target = max(2, int(n))
    if target % 2 == 1:
        target += 1
    while True:
        v = target
        while (v % 2) == 0:
            v //= 2
        while (v % 3) == 0:
            v //= 3
        while (v % 5) == 0:
            v //= 5
        if v == 1:
            return target
        target += 2


def _select_crossover_kh(tol: float, manual_kh: float | None) -> float:
    """Select the low-to-high frequency crossover ``k_r * H`` for ``tol``."""
    if manual_kh is not None:
        return float(manual_kh)
    digits = -math.log10(max(min(tol, 1e-1), 1e-14))
    if digits <= 6.2:
        return 10.0
    if digits <= 9.2:
        return 16.0
    return 24.0


def _select_low_order(kh_abs: float, tol: float) -> int:
    """Select spherical harmonic truncation order ``p`` for a low-frequency box."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    p_base = math.ceil(2.45 * digits + 1.0)
    if kh_abs > 1e-8:
        p_wave = math.ceil(
                1.02 * kh_abs
                + 0.44 * (digits**0.75) * (max(kh_abs, 0.25) ** (1.0 / 3.0))
            )
        return max(4, p_base + p_wave)
    return max(4, p_base)


def _select_rokhlin_bandwidth(k: complex, box_size: float, tol: float) -> int:
    """Select Rokhlin truncation order ``L`` for a high-frequency 3D box."""
    kh = abs(k) * box_size
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    x = math.sqrt(3.0) * kh
    l_raw = math.ceil(x + 1.25 * (digits**0.75) * (max(x, 1.0) ** (1.0 / 3.0)) + 2.0)
    # Cap L so |h_L^(1)(2 * k * H)| stays safely below 2e3 to avoid FP64 loss.
    h_vals = _sph_hankel1_vec(l_raw + 4, 2.0 * k * box_size)
    l_safe = l_raw
    while l_safe > math.ceil(x) + 4 and abs(h_vals[l_safe]) > 2.5e3:
        l_safe -= 1
    return max(4, l_safe)


def _select_default_ncrit(n_src: int, n_tgt: int, tol: float, kd: float) -> int:
    """Choose a balanced default leaf capacity ``ncrit`` for 3D Helmholtz."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    base = round(40.0 + 11.0 * digits)
    if kd >= 32.0:
        base = round(base * 0.90)
    n_tot = max(n_src, n_tgt)
    if n_tot < 2000:
        base = min(base, max(16, n_tot // 16))
    return max(16, min(base, 256))


def _build_rotation_blocks(
    p: int, rot_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build block-diagonal ``conj(D^(n)(R))`` for ``n = 0..p`` via S2 projection.

    Returns ``(dr_flat, di_flat, d_off)`` where ``dr_flat + 1j*di_flat`` stores
    ``conj(D^(n)(R))`` sequentially for ``n = 0..p`` so both ``M_tilde`` and
    ``L_tilde`` transform via ``v' = conj(D) @ v``.
    """
    n_th = p + 1
    n_ph = 2 * p + 1
    u, wu = roots_legendre(n_th)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_phi = 2.0 * math.pi / n_ph

    sx = (s_th[:, None] * np.cos(phi)[None, :]).ravel()
    sy = (s_th[:, None] * np.sin(phi)[None, :]).ravel()
    sz = np.broadcast_to(u[:, None], (n_th, n_ph)).ravel()
    np.broadcast_to(wu[:, None] * w_phi, (n_th, n_ph)).ravel()

    rx = rot_mat[0, 0] * sx + rot_mat[0, 1] * sy + rot_mat[0, 2] * sz
    ry = rot_mat[1, 0] * sx + rot_mat[1, 1] * sy + rot_mat[1, 2] * sz
    rz = np.clip(
        rot_mat[2, 0] * sx + rot_mat[2, 1] * sy + rot_mat[2, 2] * sz, -1.0, 1.0
    )
    rphi = np.arctan2(ry, rx)

    # Exploit tensor-product structure for original grid (only n_th unique u values!)
    p_orig_1d = _schmidt_pnm(p, u)  # (p+1, p+1, n_th)
    p_rot = _schmidt_pnm(p, rz)  # (p+1, p+1, n_th*n_ph)

    ms_all = np.arange(-p, p + 1, dtype=np.float64)
    e_orig_1d = np.exp(-1j * ms_all[:, None] * phi[None, :])  # conj(e^{i m phi})
    e_rot = np.exp(1j * ms_all[:, None] * rphi[None, :])

    d_off = np.zeros(p + 1, dtype=np.int32)
    total = 0
    for n in range(p + 1):
        d_off[n] = total
        total += (2 * n + 1) * (2 * n + 1)

    dr_flat = np.empty(total, dtype=np.float64)
    di_flat = np.empty(total, dtype=np.float64)

    for n in range(p + 1):
        sz_n = 2 * n + 1
        am = np.abs(np.arange(-n, n + 1))
        # (sz_n, n_th, n_ph) weighted by wt = wu * w_phi
        y_orig_w_conj = (
            (p_orig_1d[n, am, :] * (wu[None, :] * w_phi))[:, :, None]
            * e_orig_1d[p - n : p + n + 1, None, :]
        ).reshape(sz_n, n_th * n_ph)
        y_rot = p_rot[n, am, :] * e_rot[p - n : p + n + 1, :]
        d_n = ((2 * n + 1) / (4.0 * math.pi)) * (y_rot @ y_orig_w_conj.T)
        dc = np.conj(d_n).ravel()
        off = int(d_off[n])
        dr_flat[off : off + sz_n * sz_n] = dc.real
        di_flat[off : off + sz_n * sz_n] = dc.imag

    return dr_flat, di_flat, d_off


@lru_cache(maxsize=16)
def _build_octant_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached Wigner ``d`` tables for octant shifts and ``cos/sin`` angles."""
    c_th = 1.0 / math.sqrt(3.0)
    s_th = math.sqrt(2.0 / 3.0)
    # R_y(-theta_0) aligns (s_th, 0, c_th) onto (0, 0, 1)
    r_pos = np.array(
        [[c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, c_th]], dtype=np.float64
    )
    # R_y(-(pi - theta_0)) aligns (s_th, 0, -c_th) onto (0, 0, 1)
    r_neg = np.array(
        [[-c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, -c_th]], dtype=np.float64
    )
    d_pos, _, d_off = _build_rotation_blocks(p_max, r_pos)
    d_neg, _, _ = _build_rotation_blocks(p_max, r_neg)

    # 4 xy octant azimuths: q_xy = (ox | (oy << 1))
    # q=0: (-,-)->-3pi/4; q=1: (+,-)->-pi/4; q=2: (-,+)->+3pi/4; q=3: (+,+)->+pi/4
    phis = np.array(
        [-0.75 * math.pi, -0.25 * math.pi, 0.75 * math.pi, 0.25 * math.pi],
        dtype=np.float64,
    )
    ms = np.arange(p_max + 1, dtype=np.float64)
    c_phi_tab = np.ascontiguousarray(
        np.cos(phis[:, None] * ms[None, :]), dtype=np.float64
    )
    s_phi_tab = np.ascontiguousarray(
        np.sin(phis[:, None] * ms[None, :]), dtype=np.float64
    )
    return (
        np.ascontiguousarray(d_pos, dtype=np.float64),
        np.ascontiguousarray(d_neg, dtype=np.float64),
        np.ascontiguousarray(d_off, dtype=np.int32),
        c_phi_tab,
        s_phi_tab,
    )


@lru_cache(maxsize=16)
def _build_axis_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached cyclic axis rotation tables
    ``(rot_y_r, rot_y_i, rot_x_r, rot_x_i, off)``.
    """
    r_y2z = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    ry_r, ry_i, r_off = _build_rotation_blocks(p_max, r_y2z)
    # R_x2z = R_y2z^T = R_y2z^{-1} => conj(D(R_x2z)) = conj(D(R_y2z))^H!
    rx_r = np.empty_like(ry_r)
    rx_i = np.empty_like(ry_i)
    for n in range(p_max + 1):
        sz = 2 * n + 1
        off = int(r_off[n])
        br = ry_r[off : off + sz * sz].reshape(sz, sz)
        bi = ry_i[off : off + sz * sz].reshape(sz, sz)
        rx_r[off : off + sz * sz] = br.T.ravel()
        rx_i[off : off + sz * sz] = (-bi.T).ravel()
    return (
        np.ascontiguousarray(ry_r, dtype=np.float64),
        np.ascontiguousarray(ry_i, dtype=np.float64),
        np.ascontiguousarray(rx_r, dtype=np.float64),
        np.ascontiguousarray(rx_i, dtype=np.float64),
        np.ascontiguousarray(r_off, dtype=np.int32),
    )


def _build_coaxial_m2m_l2l(
    p_p: int, p_c: int, k: complex, s_p: float, s_c: float, delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build coaxial ``+z`` M2M and L2L shift matrices for ``m <= min(p_p, p_c)``."""
    p_max = max(p_p, p_c)
    p_min = min(p_p, p_c)
    ell_max = p_p + p_c
    u, wu = roots_legendre(ell_max + 2)
    p_mat = _schmidt_pnm(p_max, u)  # (p_max+1, p_max+1, nq)
    pl_mat = _schmidt_pnm(ell_max, u)[:, 0, :]  # (ell_max+1, nq)
    jh = _scaled_jn_hat(ell_max, k * delta)

    ldf = np.zeros(ell_max + 3, dtype=np.float64)
    for n in range(1, ell_max + 3):
        ldf[n] = ldf[n - 1] + math.log(2 * n - 1)

    m2m = np.zeros((p_min + 1, p_p + 1, p_c + 1), dtype=np.complex128)
    l2l = np.zeros((p_min + 1, p_c + 1, p_p + 1), dtype=np.complex128)

    # Precompute vectorized ell-weighted Legendre kernels for each diff d = nc - np_
    # For fixed (np_, nc), ell runs over |np_-nc| .. np_+nc in steps of 2:
    # M2M term(ell) = 0.5 * (2*np_+1) * i^{(np_-nc-ell)%4}
    #                 * exp(ldf[np_] - ldf[nc] - ldf[ell])
    #                 * (s_c^{nc} / s_p^{np_}) * delta^ell
    #                 * k^{ell+nc-np_} * jh[ell] * P_ell(u).
    # Dependence on ell separates via delta^ell * k^ell * jh[ell] * (-i)^ell
    # / (2*ell-1)!! .
    ells = np.arange(ell_max + 1, dtype=np.int32)
    neg_i = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ells & 3]
    pos_i = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ells & 3]
    inv_df_ell = np.exp(-ldf[: ell_max + 1])
    # For k == 0 or tiny k, avoid dividing by k^{np_-nc}; split by (np_, nc).
    # Instead, notice (k delta)^ell / k^{np_ - nc} = delta^ell * k^{ell + nc - np_}!
    # Group by r = ell + nc - np_ >= 0 (even): g_mat[ell] = 0.5 * pl_mat[ell] * wu.
    pl_w = 0.5 * (pl_mat * wu[None, :])  # (ell_max+1, nq)
    delta_pow = np.array(
        [delta**ell for ell in range(ell_max + 1)], dtype=np.float64
    )
    sc_pow = np.array([s_c**n for n in range(p_c + 1)], dtype=np.float64)
    sp_inv = np.array([s_p ** (-n) for n in range(p_p + 1)], dtype=np.float64)
    k_pows = np.array([k**e for e in range(2 * p_max + 2)], dtype=np.complex128)
    phases = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j], dtype=np.complex128)
    ell_base = inv_df_ell * delta_pow * jh  # (ell_max+1,)

    # Compute the 1D weight vector over u once per (np_, nc) (independent of m):
    # W_m2m[np_, nc, :] and W_l2l[nc, np_, :]; then each m-step is one matmul.
    nq = u.size
    w_m2m_u = np.zeros((p_p + 1, p_c + 1, nq), dtype=np.complex128)
    w_l2l_u = np.zeros((p_p + 1, p_c + 1, nq), dtype=np.complex128)
    for np_ in range(p_p + 1):
        for nc in range(p_c + 1):
            ell_lo = abs(np_ - nc)
            ell_hi = np_ + nc
            es = np.arange(ell_lo, ell_hi + 1, 2, dtype=np.int32)
            kp = k_pows[es + (nc - np_)] * ell_base[es]
            base_s = sc_pow[nc] * sp_inv[np_]
            ph_m = phases[(np_ - nc) & 3] * neg_i[es]
            cm = (
                ph_m * ((2 * np_ + 1) * math.exp(ldf[np_] - ldf[nc]) * base_s)
            ) * kp
            w_m2m_u[np_, nc] = cm @ pl_w[es]

            ph_l = phases[(nc - np_) & 3] * pos_i[es]
            cl = (ph_l * (math.exp(ldf[np_ + 1] - ldf[nc]) * base_s)) * kp
            w_l2l_u[np_, nc] = cl @ pl_w[es]

    for m in range(p_min + 1):
        # P_np: (p_p+1-m, nq), P_nc: (p_c+1-m, nq)
        # m2m[m, np_, nc] = sum_q P[np_, m, q] * P[nc, m, q] * w_m2m_u[np_, nc, q]
        p_p_m = p_mat[m : p_p + 1, m, :]  # (np_cnt, nq)
        p_c_m = p_mat[m : p_c + 1, m, :]  # (nc_cnt, nq)
        prod_m = p_p_m[:, None, :] * p_c_m[None, :, :]  # (np_cnt, nc_cnt, nq)
        m2m[m, m : p_p + 1, m : p_c + 1] = np.einsum(
            "ijq,ijq->ij", prod_m, w_m2m_u[m : p_p + 1, m : p_c + 1, :]
        )
        l2l[m, m : p_c + 1, m : p_p + 1] = np.einsum(
            "ijq,ijq->ji", prod_m, w_l2l_u[m : p_p + 1, m : p_c + 1, :]
        )

    return (
        np.ascontiguousarray(m2m.real, dtype=np.float64),
        np.ascontiguousarray(m2m.imag, dtype=np.float64),
        np.ascontiguousarray(l2l.real, dtype=np.float64),
        np.ascontiguousarray(l2l.imag, dtype=np.float64),
    )


def _eval_q_tilde_rad(
    p: int, gam: np.ndarray, xi: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Compute scaled M2E/E2L matrix ``Q_tilde[m, j, n]`` without dividing by k."""
    n_rad = gam.size
    out = np.zeros((p + 1, n_rad, p + 1), dtype=np.complex128)
    ig_s = 1j * gam * rscale
    xi_s = xi * rscale
    ks2 = (k * rscale) ** 2

    out[0, :, 0] = 1.0
    for m in range(1, p + 1):
        out[m, :, m] = (xi_s / math.sqrt(2 * m * (2 * m - 1))) * out[m - 1, :, m - 1]
    for m in range(p):
        out[m, :, m + 1] = (ig_s / math.sqrt(2 * m + 1)) * out[m, :, m]
        for n in range(m + 2, p + 1):
            denom = math.sqrt(n * n - m * m)
            c2 = math.sqrt((n - 1) ** 2 - m * m) / ((2 * n - 1) * (2 * n - 3))
            out[m, :, n] = (
                ig_s * out[m, :, n - 1] - (c2 * ks2) * out[m, :, n - 2]
            ) / denom
    return out


def _build_pw_level_plans(
    k: complex, box_size: float, p: int, rscale: float, tol: float
) -> tuple[_PWAxisPlan, _PWAxisPlan, _PWAxisPlan]:
    """Build compact Sommerfeld plane-wave M2L plans for ``±z``, ``±y``, ``±x``."""
    kc = complex(k)
    digits = max(2, min(12, math.ceil(-math.log10(max(min(tol, 1e-1), 1e-13)))))
    kr_h = kc.real * box_size
    ki_h = kc.imag * box_size
    # Account for exponential decay exp(-ki*H) when choosing evanescent digits.
    digits_ev = min(13, digits + math.ceil(ki_h / math.log(10.0)))
    if ki_h > 0.35:
        digits_ev = min(13, digits_ev + 1)

    gamma_list: list[complex] = []
    xi_list: list[complex] = []
    w_list: list[complex] = []

    if ki_h <= 0.35:
        # Use GGQ[digits - 1] only at digits == 6 (1e-6) where worst-corner GGQ[5]
        # still gives ~2e-7 on boxes; keep full digits for tol <= 1e-7.
        d_ggq = 5 if (digits_ev == 6 and ki_h == 0.0) else digits_ev
        lam_u, w_u = _get_evanescent_ggq(d_ggq)
        kh_abs = abs(kc) * box_size
        if kh_abs > 1e-12:
            # Propagating integral on u in [0, 1]
            n_prop = max(
                2,
                math.ceil(
                        2.25 * kh_abs
                        + digits * 0.90 * (kh_abs / (kh_abs + 0.35))
                        + 1.0
                    ),
            )
            ug, wg = roots_legendre(n_prop)
            u = 0.5 * (ug + 1.0)
            wu = 0.5 * wg
            for ui, wui in zip(u, wu, strict=True):
                gamma_list.append(-1j * kc * float(ui))
                xi_list.append(kc * math.sqrt(max(0.0, 1.0 - float(ui) * float(ui))))
                w_list.append(1j * kc * float(wui))
        for li, wi in zip(lam_u, w_u, strict=True):
            l_phys = float(li) / box_size
            gamma_list.append(complex(l_phys, 0.0))
            xi_list.append(complex(np.sqrt(l_phys * l_phys + kc * kc)))
            w_list.append(complex(float(wi) / box_size, 0.0))
    else:
        if kr_h > 1e-10:
            n_a = max(10, math.ceil(3.2 * kr_h + digits * 1.8))
            tg, wg = roots_legendre(n_a)
            s = 0.5 * (tg + 1.0)
            ws_s = 0.5 * wg
            u = s * s
            du_ds = 2.0 * s
            for ui, dui, wsi in zip(u, du_ds, ws_s, strict=True):
                xi_v = kc.real * math.sqrt(max(0.0, 1.0 - float(ui) * float(ui)))
                g = complex(np.sqrt(xi_v * xi_v - kc * kc))
                if g.real < 0.0:
                    g = -g
                gamma_list.append(g)
                xi_list.append(complex(xi_v, 0.0))
                w_list.append((kc.real * kc.real * float(ui) / g) * float(dui * wsi))
        # Damped real-xi evanescent panels with graded sub-panel near lam = 0
        lam_max = max(8.0, (digits_ev + 1) * math.log(10.0) + 3.0)
        edges = [0.0, 0.35, 1.2, 3.0]
        cur_e = 3.0
        while cur_e < lam_max:
            cur_e = min(lam_max, cur_e + 3.0)
            edges.append(cur_e)
        n_per = max(8, digits + 4)
        tg, wg = roots_legendre(n_per)
        for a, b in itertools.pairwise(edges):
            lams = (0.5 * (b - a) * tg + 0.5 * (a + b)) / box_size
            wls = (0.5 * (b - a) * wg) / box_size
            for l_phys, wl in zip(lams, wls, strict=True):
                xi_v = math.sqrt(kc.real * kc.real + float(l_phys) * float(l_phys))
                g = complex(np.sqrt(xi_v * xi_v - kc * kc))
                if g.real < 0.0:
                    g = -g
                gamma_list.append(g)
                xi_list.append(complex(xi_v, 0.0))
                w_list.append((float(l_phys) / g) * float(wl))

    gamma = np.asarray(gamma_list, dtype=np.complex128)
    xi = np.asarray(xi_list, dtype=np.complex128)
    w_rad = np.asarray(w_list, dtype=np.complex128)
    n_rad = int(gamma.size)

    # Base Q_tilde[m, j, n] shared by all 3 axes!
    q_base = _eval_q_tilde_rad(p, gamma, xi, kc, rscale)
    ns = np.arange(p + 1, dtype=np.int32)
    rot_m2e = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ns & 3]
    rot_e2l = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]
    qm2e = q_base * rot_m2e[None, None, :]
    qm2e_r = np.ascontiguousarray(qm2e.real, dtype=np.float64)
    qm2e_i = np.ascontiguousarray(qm2e.imag, dtype=np.float64)

    def _make_axis_plan(rho_max_factor: float) -> _PWAxisPlan:
        rho_max = rho_max_factor * box_size
        ring_m = np.empty(n_rad, dtype=np.int32)
        for j in range(n_rad):
            amp = (
                abs(w_rad[j])
                * box_size
                * math.exp(-min(50.0, gamma[j].real * box_size))
            )
            if amp < tol * 1e-3:
                ring_m[j] = 1
                continue
            bw = abs(xi[j]) * rho_max
            im_fac = math.exp(min(40.0, abs(xi[j].imag) * rho_max))
            target = tol * 0.30 / max(amp * im_fac, 1e-30)
            if target >= 1.0:
                ring_m[j] = 1
                continue
            # Fast bracketed search using Debye/Airy initial guess
            d_eff = max(0.5, -math.log10(max(target, 1e-15)))
            m_lo = max(2, math.ceil(bw) + 1)
            m_guess = max(
                m_lo,
                math.ceil(
                        bw
                        + 1.15 * (d_eff**0.7) * (max(bw, 1.0) ** (1.0 / 3.0))
                        + 1.0
                    ),
            )
            m_val = min(256, m_guess)
            while m_val > m_lo and 2.0 * abs(float(jv(m_val - 1, bw))) < target:
                m_val -= 1
            while m_val < 256 and 2.0 * abs(float(jv(m_val, bw))) >= target:
                m_val += 1
            ring_m[j] = m_val

        ring_off = np.zeros(n_rad + 1, dtype=np.int32)
        np.cumsum(ring_m, out=ring_off[1:])
        n_dir = int(ring_off[-1])

        cos_phi = np.empty(n_dir, dtype=np.float64)
        sin_phi = np.empty(n_dir, dtype=np.float64)
        gamma_d = np.empty(n_dir, dtype=np.complex128)
        xi_d = np.empty(n_dir, dtype=np.complex128)
        for j in range(n_rad):
            m_val = int(ring_m[j])
            d0 = int(ring_off[j])
            ang = (2.0 * math.pi / m_val) * np.arange(m_val, dtype=np.float64)
            cos_phi[d0 : d0 + m_val] = np.cos(ang)
            sin_phi[d0 : d0 + m_val] = np.sin(ang)
            gamma_d[d0 : d0 + m_val] = gamma[j]
            xi_d[d0 : d0 + m_val] = xi[j]

        # qe2l[m, j, n] = i^n * Q_tilde[m, j, n] * (w_rad[j] / M_j)
        w_scale = w_rad / ring_m.astype(np.float64)
        qe2l = q_base * (w_scale[None, :, None] * rot_e2l[None, None, :])

        # Precompute 49 transverse shifts:
        # T_uv[(du+3)*7 + (dv+3), d] = exp(i xi H (du cos + dv sin))
        t_uv = np.empty((49, n_dir), dtype=np.complex128)
        for du in range(-3, 4):
            for dv in range(-3, 4):
                idx = (du + 3) * 7 + (dv + 3)
                t_uv[idx] = np.exp(
                    1j * xi_d * (box_size * (du * cos_phi + dv * sin_phi))
                )
        # Axial shifts T_w[0] for |dw|=2, T_w[1] for |dw|=3
        t_w = np.empty((2, n_dir), dtype=np.complex128)
        t_w[0] = np.exp(-gamma_d * (2.0 * box_size))
        t_w[1] = np.exp(-gamma_d * (3.0 * box_size))

        return _PWAxisPlan(
            n_rad=n_rad,
            n_dir=n_dir,
            ring_off=ring_off,
            ring_m=ring_m,
            cos_phi=np.ascontiguousarray(cos_phi, dtype=np.float64),
            sin_phi=np.ascontiguousarray(sin_phi, dtype=np.float64),
            qm2e_r=qm2e_r,
            qm2e_i=qm2e_i,
            qe2l_r=np.ascontiguousarray(qe2l.real, dtype=np.float64),
            qe2l_i=np.ascontiguousarray(qe2l.imag, dtype=np.float64),
            t_uv_r=np.ascontiguousarray(t_uv.real, dtype=np.float64),
            t_uv_i=np.ascontiguousarray(t_uv.imag, dtype=np.float64),
            t_w_r=np.ascontiguousarray(t_w.real, dtype=np.float64),
            t_w_i=np.ascontiguousarray(t_w.imag, dtype=np.float64),
        )

    plan_z = _make_axis_plan(4.0 * math.sqrt(2.0))
    plan_y = _make_axis_plan(math.sqrt(20.0))
    plan_x = _make_axis_plan(2.0 * math.sqrt(2.0))
    return plan_z, plan_y, plan_x


def _build_rokhlin_grid(k: complex, box_size: float, l_bw: int) -> _RokhlinGrid3D:
    """Construct spherical quadrature grid and 15-radius Clenshaw table."""
    n_th = l_bw + 1
    if (n_th % 2) == 1:
        n_th += 1
    n_ph = _next_5smooth_even(2 * l_bw + 2)
    u_th, w_th = roots_legendre(n_th)
    # Reverse to descending cos(theta) (1 -> -1) with exact anti-symmetry
    u_th = np.ascontiguousarray(u_th[::-1], dtype=np.float64)
    w_th = np.ascontiguousarray(w_th[::-1], dtype=np.float64)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u_th * u_th))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_phi = 2.0 * math.pi / n_ph

    dir_x = np.ascontiguousarray(
        (s_th[:, None] * np.cos(phi)[None, :]).ravel(), dtype=np.float64
    )
    dir_y = np.ascontiguousarray(
        (s_th[:, None] * np.sin(phi)[None, :]).ravel(), dtype=np.float64
    )
    dir_z = np.ascontiguousarray(
        np.broadcast_to(u_th[:, None], (n_th, n_ph)).ravel(), dtype=np.float64
    )
    weights = np.ascontiguousarray(
        np.broadcast_to(w_th[:, None] * w_phi, (n_th, n_ph)).ravel(),
        dtype=np.float64,
    )

    # 15-radius Hankel table c_ell(r_q) = (ik/(4*pi)) * i^ell * (2*ell+1) * h_ell
    n_ell = l_bw + 1
    ells = np.arange(n_ell, dtype=np.int32)
    i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ells & 3]
    pref = (1j * k * _INV_4PI) * i_pows * (2 * ells + 1)

    c_rev = np.empty((len(_CANONICAL_3D_R2), n_ell), dtype=np.complex128)
    for rid, r2 in enumerate(_CANONICAL_3D_R2):
        r_phys = box_size * math.sqrt(float(r2))
        hv = _sph_hankel1_vec(l_bw, k * r_phys)
        c_rev[rid] = (pref * hv)[::-1]

    ell_rev = np.arange(l_bw, -1, -1, dtype=np.float64)
    a_rev = np.ascontiguousarray(
        (2.0 * ell_rev + 1.0) / (ell_rev + 1.0), dtype=np.float64
    )
    b_rev = np.ascontiguousarray((ell_rev + 1.0) / (ell_rev + 2.0), dtype=np.float64)

    return _RokhlinGrid3D(
        L=l_bw,
        n_th=n_th,
        n_ph=n_ph,
        n_dir=n_th * n_ph,
        u_th=u_th,
        w_th=w_th,
        dir_x=dir_x,
        dir_y=dir_y,
        dir_z=dir_z,
        weights=weights,
        c_rev_r=np.ascontiguousarray(c_rev.real, dtype=np.float64),
        c_rev_i=np.ascontiguousarray(c_rev.imag, dtype=np.float64),
        a_rev=a_rev,
        b_rev=b_rev,
    )


def _build_rokhlin_polar_transfer(
    grid_c: _RokhlinGrid3D, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact equatorial-symmetric Legendre polar interp & anterp matrices."""
    l_c = grid_c.L
    half_c = grid_c.n_th // 2
    half_p = grid_p.n_th // 2
    uc = grid_c.u_th[:half_c]
    wc = grid_c.w_th[:half_c]
    up = grid_p.u_th[:half_p]
    wp = grid_p.w_th[:half_p]

    pc = _schmidt_pnm(l_c, uc)
    pp = _schmidt_pnm(l_c, up)

    i_even = np.zeros((l_c + 1, half_p, half_c), dtype=np.float64)
    i_odd = np.zeros((l_c + 1, half_p, half_c), dtype=np.float64)
    an_even = np.zeros((l_c + 1, half_c, half_p), dtype=np.float64)
    an_odd = np.zeros((l_c + 1, half_c, half_p), dtype=np.float64)

    # Since u is symmetric on [-1, 1], full-grid sum = 2 * half-grid sum.
    # for matching parity (even*even or odd*odd):
    # I_even[i, j] = (2 * wc[j]) * sum_{n=m, step 2} ((2n+1)/2) P_p[n, i] P_c[n, j]
    #              = wc[j] * sum_{n=m, step 2} (2n+1) * P_p[n, i] * P_c[n, j]
    # Exact adjoint anterpolation matrix (including parent weight wp[i] / n_ph_p):
    # an_even[j, i] = (wp[i] / n_ph_p) * sum_{n=m, step 2} (2n+1) P_c[n, j] P_p[n, i]
    inv_nph_p = 1.0 / float(grid_p.n_ph)
    for m in range(l_c + 1):
        ns_ev = np.arange(m, l_c + 1, 2)
        if ns_ev.size > 0:
            w_n = 2.0 * ns_ev + 1.0
            # (half_p, k) @ (k, half_c)
            core = (pp[ns_ev, m, :].T * w_n[None, :]) @ pc[ns_ev, m, :]
            i_even[m] = core * wc[None, :]
            an_even[m] = core.T * (wp[None, :] * inv_nph_p)
        ns_od = np.arange(m + 1, l_c + 1, 2)
        if ns_od.size > 0:
            w_n = 2.0 * ns_od + 1.0
            core = (pp[ns_od, m, :].T * w_n[None, :]) @ pc[ns_od, m, :]
            i_odd[m] = core * wc[None, :]
            an_odd[m] = core.T * (wp[None, :] * inv_nph_p)

    return (
        np.ascontiguousarray(i_even, dtype=np.float64),
        np.ascontiguousarray(i_odd, dtype=np.float64),
        np.ascontiguousarray(an_even, dtype=np.float64),
        np.ascontiguousarray(an_odd, dtype=np.float64),
    )


def _build_crossover_bridge_mats(
    p_c: int, k: complex, s_c: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact low-to-high (B) and high-to-low (A) crossover SHT matrices."""
    half_p = grid_p.n_th // 2
    up = grid_p.u_th[:half_p]
    wp = grid_p.w_th[:half_p]
    pp = _schmidt_pnm(p_c, up)

    ks = k * s_c
    # sc[n] = (k * s_c)^n / (2n-1)!!
    sc = np.ones(p_c + 1, dtype=np.complex128)
    for n in range(1, p_c + 1):
        sc[n] = sc[n - 1] * ks / float(2 * n - 1)

    ns = np.arange(p_c + 1, dtype=np.int32)
    neg_i = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ns & 3]
    pos_i = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]

    b_mat = np.zeros((p_c + 1, half_p, p_c + 1), dtype=np.complex128)
    a_mat = np.zeros((p_c + 1, p_c + 1, half_p), dtype=np.complex128)
    w_phi_p = 2.0 * math.pi / float(grid_p.n_ph)

    for m in range(p_c + 1):
        for n in range(m, p_c + 1):
            b_mat[m, :, n] = (neg_i[n] * sc[n]) * pp[n, m, :]
            a_mat[m, n, :] = (pos_i[n] * sc[n] * w_phi_p) * (wp * pp[n, m, :])

    return (
        np.ascontiguousarray(b_mat.real, dtype=np.float64),
        np.ascontiguousarray(b_mat.imag, dtype=np.float64),
        np.ascontiguousarray(a_mat.real, dtype=np.float64),
        np.ascontiguousarray(a_mat.imag, dtype=np.float64),
    )


def _build_octant_phase_shifts(
    k: complex, parent_size: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-child phase shifts ``exp(-/+ i k s . delta_c)`` on ``grid_p``."""
    hq = 0.25 * parent_size
    sh_up = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    sh_dn = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    for oct_id in range(8):
        dx = hq if (oct_id & 1) else -hq
        dy = hq if (oct_id & 2) else -hq
        dz = hq if (oct_id & 4) else -hq
        dot = grid_p.dir_x * dx + grid_p.dir_y * dy + grid_p.dir_z * dz
        sh_up[oct_id] = np.exp(-1j * k * dot)
        sh_dn[oct_id] = np.exp(1j * k * dot)
    return (
        np.ascontiguousarray(sh_up.real, dtype=np.float64),
        np.ascontiguousarray(sh_up.imag, dtype=np.float64),
        np.ascontiguousarray(sh_dn.real, dtype=np.float64),
        np.ascontiguousarray(sh_dn.imag, dtype=np.float64),
    )


def _eval_psi_tilde_batch_np(
    p: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Vectorized NumPy evaluation of ``Psi_tilde_n^m`` -> shape ``(N, (p+1)^2)``."""
    n_pts = dx.size
    nmodes = (p + 1) * (p + 1)
    out = np.zeros((n_pts, nmodes), dtype=np.complex128)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    u = np.where(r > 0.0, dz / np.where(r > 0.0, r, 1.0), 1.0)
    phi = np.arctan2(dy, dx)
    p_mat = _schmidt_pnm(p, u)  # (p+1, p+1, N)

    jh = np.empty((p + 1, n_pts), dtype=np.complex128)
    for i in range(n_pts):
        jh[:, i] = _scaled_jn_hat(p, k * float(r[i]))

    rp = np.ones(n_pts, dtype=np.float64)
    rs = r / rscale
    for n in range(p + 1):
        fac = rp * jh[n]
        base = n * n + n
        out[:, base] = fac * p_mat[n, 0]
        for m in range(1, n + 1):
            em = np.exp(1j * m * phi)
            a = fac * p_mat[n, m]
            out[:, base + m] = a * em
            out[:, base - m] = a * np.conj(em)
        rp = rp * rs
    return out


def _eval_phi_tilde_batch_np(
    p: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Vectorized NumPy evaluation of ``Phi_tilde_n^m`` -> shape ``(N, (p+1)^2)``."""
    n_pts = dx.size
    nmodes = (p + 1) * (p + 1)
    out = np.zeros((n_pts, nmodes), dtype=np.complex128)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    u = dz / r
    phi = np.arctan2(dy, dx)
    p_mat = _schmidt_pnm(p, u)

    h = np.empty((p + 1, n_pts), dtype=np.complex128)
    h[0] = np.exp(1j * k * r) / r
    if p >= 1:
        h[1] = (rscale / r) * (1.0 - 1j * k * r) * h[0]
    ks2 = (k * rscale) ** 2
    sr = rscale / r
    for n in range(2, p + 1):
        h[n] = sr * h[n - 1] - (ks2 / ((2 * n - 1) * (2 * n - 3))) * h[n - 2]

    for n in range(p + 1):
        base = n * n + n
        out[:, base] = h[n] * p_mat[n, 0]
        for m in range(1, n + 1):
            em = np.exp(1j * m * phi)
            a = h[n] * p_mat[n, m]
            out[:, base + m] = a * em
            out[:, base - m] = a * np.conj(em)
    return out


def _modal_deriv_np(
    p: int, kind: int, k: complex, rscale: float, arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy modal derivative of ``arr``: ``((p+2)^2,)`` -> ``((p+1)^2,)``."""
    nmodes = (p + 1) * (p + 1)
    dx = np.zeros(nmodes, dtype=np.complex128)
    dy = np.zeros(nmodes, dtype=np.complex128)
    dz = np.zeros(nmodes, dtype=np.complex128)
    inv_s = 1.0 / rscale
    ks2 = (k * rscale) ** 2

    for n in range(p + 1):
        if kind == 0:
            cdn: complex = inv_s
            cup: complex = ks2 * inv_s / float((2 * n + 1) * (2 * n + 3))
        else:
            cdn = (ks2 * inv_s / float((2 * n - 1) * (2 * n + 1))) if n >= 1 else 0.0
            cup = inv_s
        for m in range(-n, n + 1):
            idx = n * n + n + m
            z_val = 0.0j
            if n >= 1 and abs(m) <= n - 1:
                z_val += (
                    math.sqrt(n * n - m * m)
                    * cdn
                    * arr[(n - 1) * (n - 1) + (n - 1) + m]
                )
            z_val -= (
                math.sqrt((n + 1) ** 2 - m * m)
                * cup
                * arr[(n + 1) * (n + 1) + (n + 1) + m]
            )
            dz[idx] = z_val

            if m >= 0:
                v = (n - m - 1) * (n - m)
                a_dn = -math.sqrt(v) if v > 0 else 0.0
                a_up = math.sqrt((n + m + 1) * (n + m + 2))
            else:
                mm = -m
                a_dn = math.sqrt((n + mm - 1) * (n + mm))
                a_up = -math.sqrt((n - mm + 1) * (n - mm + 2))
            dp = 0.0j
            if n >= 1 and abs(m + 1) <= n - 1 and a_dn != 0.0:
                dp += a_dn * cdn * arr[(n - 1) * (n - 1) + (n - 1) + (m + 1)]
            dp -= a_up * cup * arr[(n + 1) * (n + 1) + (n + 1) + (m + 1)]

            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                b_dn = -math.sqrt(v) if v > 0 else 0.0
                b_up = math.sqrt((n + mm + 1) * (n + mm + 2))
            else:
                b_dn = math.sqrt((n + m - 1) * (n + m))
                b_up = -math.sqrt((n - m + 1) * (n - m + 2))
            dm = 0.0j
            if n >= 1 and abs(m - 1) <= n - 1 and b_dn != 0.0:
                dm += b_dn * cdn * arr[(n - 1) * (n - 1) + (n - 1) + (m - 1)]
            dm -= b_up * cup * arr[(n + 1) * (n + 1) + (n + 1) + (m - 1)]

            dx[idx] = 0.5 * (dp + dm)
            dy[idx] = -0.5j * (dp - dm)
    return dx, dy, dz


def _modal_deriv_transpose_np(
    p: int, kind: int, k: complex, rscale: float, coeff: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact transpose of :func:`_modal_deriv_np` for gradient evaluation."""
    nmodes1 = (p + 2) * (p + 2)
    cx = np.zeros(nmodes1, dtype=np.complex128)
    cy = np.zeros(nmodes1, dtype=np.complex128)
    cz = np.zeros(nmodes1, dtype=np.complex128)
    inv_s = 1.0 / rscale
    ks2 = (k * rscale) ** 2

    for n in range(p + 1):
        if kind == 0:
            cdn: complex = inv_s
            cup: complex = ks2 * inv_s / float((2 * n + 1) * (2 * n + 3))
        else:
            cdn = (ks2 * inv_s / float((2 * n - 1) * (2 * n + 1))) if n >= 1 else 0.0
            cup = inv_s
        for m in range(-n, n + 1):
            val = coeff[n * n + n + m]
            if val == 0.0j:
                continue
            dn_v = cdn * val
            up_v = cup * val
            if n >= 1 and abs(m) <= n - 1:
                cz[(n - 1) * (n - 1) + (n - 1) + m] += (
                    math.sqrt(n * n - m * m) * dn_v
                )
            cz[(n + 1) * (n + 1) + (n + 1) + m] -= (
                math.sqrt((n + 1) ** 2 - m * m) * up_v
            )

            if m >= 0:
                v = (n - m - 1) * (n - m)
                a_dn = -math.sqrt(v) if v > 0 else 0.0
                a_up = math.sqrt((n + m + 1) * (n + m + 2))
            else:
                mm = -m
                a_dn = math.sqrt((n + mm - 1) * (n + mm))
                a_up = -math.sqrt((n - mm + 1) * (n - mm + 2))
            if n >= 1 and abs(m + 1) <= n - 1 and a_dn != 0.0:
                t = 0.5 * a_dn * dn_v
                id_ = (n - 1) * (n - 1) + (n - 1) + (m + 1)
                cx[id_] += t
                cy[id_] += -1j * t
            t = -0.5 * a_up * up_v
            id_ = (n + 1) * (n + 1) + (n + 1) + (m + 1)
            cx[id_] += t
            cy[id_] += -1j * t

            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                b_dn = -math.sqrt(v) if v > 0 else 0.0
                b_up = math.sqrt((n + mm + 1) * (n + mm + 2))
            else:
                b_dn = math.sqrt((n + m - 1) * (n + m))
                b_up = -math.sqrt((n - m + 1) * (n - m + 2))
            if n >= 1 and abs(m - 1) <= n - 1 and b_dn != 0.0:
                t = 0.5 * b_dn * dn_v
                id_ = (n - 1) * (n - 1) + (n - 1) + (m - 1)
                cx[id_] += t
                cy[id_] += 1j * t
            t = -0.5 * b_up * up_v
            id_ = (n + 1) * (n + 1) + (n + 1) + (m - 1)
            cx[id_] += t
            cy[id_] += 1j * t
    return cx, cy, cz


def _apply_block_wigner_np(
    p: int,
    d_flat: np.ndarray,
    d_off: np.ndarray,
    vec: np.ndarray,
    adjoint: bool = False,
) -> np.ndarray:
    """Apply block-diagonal Wigner matrix ``D`` (or ``D^H``) to ``vec``
    of shape ``(..., (p+1)^2)``.
    """
    out = np.empty_like(vec)
    for n in range(p + 1):
        sz = 2 * n + 1
        base = n * n
        off = int(d_off[n])
        dn = d_flat[off : off + sz * sz].reshape(sz, sz)
        mat = np.conj(dn).T if adjoint else dn
        out[..., base : base + sz] = vec[..., base : base + sz] @ mat.T
    return out
