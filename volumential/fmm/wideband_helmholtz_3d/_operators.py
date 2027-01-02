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
    4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 17, 18, 19, 22, 27,
)
_R2_TO_RAD_ID: dict[int, int] = {r2: i for i, r2 in enumerate(_CANONICAL_3D_R2)}
_PH_POS = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)
_PH_NEG = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)


def _next_5smooth_even(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= max(2, n)``."""
    target = max(2, int(n))
    target += target & 1
    while True:
        v = target
        for fac in (2, 3, 5):
            while (v % fac) == 0:
                v //= fac
        if v == 1:
            return target
        target += 2


def _select_crossover_kh(tol: float, manual_kh: float | None) -> float:
    """Select the low-to-high frequency crossover ``k_r * H`` for ``tol``."""
    if manual_kh is not None:
        return float(manual_kh)
    digits = -math.log10(max(min(tol, 1e-1), 1e-14))
    return 10.0 if digits <= 6.2 else (16.0 if digits <= 9.2 else 24.0)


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


def _select_rokhlin_bandwidth(
    k: complex, box_size: float, tol: float, *, max_h_amp: float = 2.5e3
) -> int:
    """Select Rokhlin truncation order ``L`` for a high-frequency 3D box."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    x = math.sqrt(3.0) * abs(k) * box_size
    l_raw = math.ceil(x + 1.25 * (digits**0.75) * (max(x, 1.0) ** (1.0 / 3.0)) + 2.0)
    h_vals = _sph_hankel1_vec(l_raw + 4, 2.0 * k * box_size)
    l_safe = l_raw
    while l_safe > math.ceil(x) + 4 and abs(h_vals[l_safe]) > max_h_amp:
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
    """Build block-diagonal ``conj(D^(n)(R))`` for ``n = 0..p`` via S2 projection."""
    n_th, n_ph = p + 1, 2 * p + 1
    u, wu = roots_legendre(n_th)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    w_phi = 2.0 * math.pi / n_ph
    phi = w_phi * np.arange(n_ph, dtype=np.float64)
    sx = (s_th[:, None] * np.cos(phi)[None, :]).ravel()
    sy = (s_th[:, None] * np.sin(phi)[None, :]).ravel()
    sz = np.broadcast_to(u[:, None], (n_th, n_ph)).ravel()
    rx = rot_mat[0, 0] * sx + rot_mat[0, 1] * sy + rot_mat[0, 2] * sz
    ry = rot_mat[1, 0] * sx + rot_mat[1, 1] * sy + rot_mat[1, 2] * sz
    rz = np.clip(
        rot_mat[2, 0] * sx + rot_mat[2, 1] * sy + rot_mat[2, 2] * sz, -1.0, 1.0
    )
    rphi = np.arctan2(ry, rx)
    p_orig_1d, p_rot = _schmidt_pnm(p, u), _schmidt_pnm(p, rz)
    ms_all = np.arange(-p, p + 1, dtype=np.float64)
    e_orig = np.exp(-1j * ms_all[:, None] * phi[None, :])
    e_rot = np.exp(1j * ms_all[:, None] * rphi[None, :])
    sizes = (2 * np.arange(p + 1, dtype=np.int32) + 1) ** 2
    d_off = np.zeros(p + 1, dtype=np.int32)
    np.cumsum(sizes[:-1], out=d_off[1:])
    total = int(np.sum(sizes))
    dr_flat = np.empty(total, dtype=np.float64)
    di_flat = np.empty(total, dtype=np.float64)
    for n in range(p + 1):
        sz_n = 2 * n + 1
        am = np.abs(np.arange(-n, n + 1))
        y_owc = (
            (p_orig_1d[n, am, :] * (wu[None, :] * w_phi))[:, :, None]
            * e_orig[p - n : p + n + 1, None, :]
        ).reshape(sz_n, n_th * n_ph)
        y_r = p_rot[n, am, :] * e_rot[p - n : p + n + 1, :]
        dc = np.conj((sz_n * _INV_4PI) * (y_r @ y_owc.T)).ravel()
        off = int(d_off[n])
        dr_flat[off : off + sz_n * sz_n] = dc.real
        di_flat[off : off + sz_n * sz_n] = dc.imag
    return dr_flat, di_flat, d_off


@lru_cache(maxsize=16)
def _build_octant_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached Wigner ``d`` tables for octant shifts and ``cos/sin`` angles."""
    c_th, s_th = 1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0)
    r_pos = np.array([[c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, c_th]])
    r_neg = np.array([[-c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, -c_th]])
    d_pos, _, d_off = _build_rotation_blocks(p_max, r_pos)
    d_neg, _, _ = _build_rotation_blocks(p_max, r_neg)
    phis = np.array([-0.75, -0.25, 0.75, 0.25]) * math.pi
    ang = phis[:, None] * np.arange(p_max + 1, dtype=np.float64)[None, :]
    return (
        np.ascontiguousarray(d_pos, np.float64),
        np.ascontiguousarray(d_neg, np.float64),
        np.ascontiguousarray(d_off, np.int32),
        np.ascontiguousarray(np.cos(ang), np.float64),
        np.ascontiguousarray(np.sin(ang), np.float64),
    )


@lru_cache(maxsize=16)
def _build_axis_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached cyclic axis rotation tables ``(ry_r, ry_i, rx_r, rx_i, off)``."""
    r_y2z = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    ry_r, ry_i, r_off = _build_rotation_blocks(p_max, r_y2z)
    rx_r, rx_i = np.empty_like(ry_r), np.empty_like(ry_i)
    for n in range(p_max + 1):
        sz, off = 2 * n + 1, int(r_off[n])
        sl = slice(off, off + sz * sz)
        rx_r[sl] = ry_r[sl].reshape(sz, sz).T.ravel()
        rx_i[sl] = (-ry_i[sl].reshape(sz, sz).T).ravel()
    return (
        np.ascontiguousarray(ry_r, np.float64),
        np.ascontiguousarray(ry_i, np.float64),
        np.ascontiguousarray(rx_r, np.float64),
        np.ascontiguousarray(rx_i, np.float64),
        np.ascontiguousarray(r_off, np.int32),
    )


def _build_coaxial_m2m_l2l(
    p_p: int, p_c: int, k: complex, s_p: float, s_c: float, delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build coaxial ``+z`` M2M and L2L shift matrices for ``m <= min(p_p, p_c)``."""
    p_max, p_min, ell_max = max(p_p, p_c), min(p_p, p_c), p_p + p_c
    u, wu = roots_legendre(ell_max + 2)
    p_mat = _schmidt_pnm(p_max, u)
    pl_w = 0.5 * (_schmidt_pnm(ell_max, u)[:, 0, :] * wu[None, :])
    jh = _scaled_jn_hat(ell_max, k * delta)
    ldf = np.zeros(ell_max + 3, dtype=np.float64)
    for n in range(1, ell_max + 3):
        ldf[n] = ldf[n - 1] + math.log(2 * n - 1)
    ells = np.arange(ell_max + 1, dtype=np.int32)
    neg_i, pos_i = _PH_NEG[ells & 3], _PH_POS[ells & 3]
    ell_base = np.exp(-ldf[: ell_max + 1]) * (delta ** ells) * jh
    sc_pow = s_c ** np.arange(p_c + 1, dtype=np.float64)
    sp_inv = s_p ** (-np.arange(p_p + 1, dtype=np.float64))
    k_pows = np.array([k**e for e in range(2 * p_max + 2)], dtype=np.complex128)
    w_m2m = np.zeros((p_p + 1, p_c + 1, u.size), dtype=np.complex128)
    w_l2l = np.zeros((p_p + 1, p_c + 1, u.size), dtype=np.complex128)
    for np_ in range(p_p + 1):
        for nc in range(p_c + 1):
            es = np.arange(abs(np_ - nc), np_ + nc + 1, 2, dtype=np.int32)
            kp = k_pows[es + (nc - np_)] * ell_base[es]
            bs = sc_pow[nc] * sp_inv[np_]
            sm_c = (2 * np_ + 1) * math.exp(ldf[np_] - ldf[nc]) * bs
            sl_c = math.exp(ldf[np_ + 1] - ldf[nc]) * bs
            cm = (_PH_POS[(np_ - nc) & 3] * neg_i[es] * sm_c) * kp
            cl = (_PH_POS[(nc - np_) & 3] * pos_i[es] * sl_c) * kp
            w_m2m[np_, nc] = cm @ pl_w[es]
            w_l2l[np_, nc] = cl @ pl_w[es]
    m2m = np.zeros((p_min + 1, p_p + 1, p_c + 1), dtype=np.complex128)
    l2l = np.zeros((p_min + 1, p_c + 1, p_p + 1), dtype=np.complex128)
    for m in range(p_min + 1):
        sp, sc = slice(m, p_p + 1), slice(m, p_c + 1)
        prod = p_mat[sp, m, :][:, None, :] * p_mat[sc, m, :][None, :, :]
        m2m[m, sp, sc] = np.einsum("ijq,ijq->ij", prod, w_m2m[sp, sc])
        l2l[m, sc, sp] = np.einsum("ijq,ijq->ji", prod, w_l2l[sp, sc])
    return (
        np.ascontiguousarray(m2m.real, np.float64),
        np.ascontiguousarray(m2m.imag, np.float64),
        np.ascontiguousarray(l2l.real, np.float64),
        np.ascontiguousarray(l2l.imag, np.float64),
    )


def _eval_q_tilde_rad(
    p: int, gam: np.ndarray, xi: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Compute scaled M2E/E2L matrix ``Q_tilde[m, j, n]`` without dividing by k."""
    out = np.zeros((p + 1, gam.size, p + 1), dtype=np.complex128)
    ig_s, xi_s, ks2 = 1j * gam * rscale, xi * rscale, (k * rscale) ** 2
    out[0, :, 0] = 1.0
    for m in range(1, p + 1):
        out[m, :, m] = (xi_s / math.sqrt(2 * m * (2 * m - 1))) * out[m - 1, :, m - 1]
    for m in range(p):
        out[m, :, m + 1] = (ig_s / math.sqrt(2 * m + 1)) * out[m, :, m]
        for n in range(m + 2, p + 1):
            c2 = math.sqrt((n - 1) ** 2 - m * m) / ((2 * n - 1) * (2 * n - 3))
            out[m, :, n] = (
                ig_s * out[m, :, n - 1] - (c2 * ks2) * out[m, :, n - 2]
            ) / math.sqrt(n * n - m * m)
    return out


def _build_pw_level_plans(
    k: complex, box_size: float, p: int, rscale: float, tol: float
) -> tuple[_PWAxisPlan, _PWAxisPlan, _PWAxisPlan]:
    """Build compact Sommerfeld plane-wave M2L plans for ``±z``, ``±y``, ``±x``."""
    kc = complex(k)
    digits = max(2, min(12, math.ceil(-math.log10(max(min(tol, 1e-1), 1e-13)))))
    kr_h, ki_h = kc.real * box_size, kc.imag * box_size
    digits_ev = min(
        13, digits + math.ceil(ki_h / math.log(10.0)) + (1 if ki_h > 0.35 else 0)
    )
    gamma_l: list[complex] = []
    xi_l: list[complex] = []
    w_l: list[complex] = []
    if ki_h <= 0.35:
        d_ggq = 5 if (digits_ev == 6 and ki_h == 0.0) else digits_ev
        lam_u, w_u = _get_evanescent_ggq(d_ggq)
        kh_abs = abs(kc) * box_size
        if kh_abs > 1e-12:
            n_prop = max(
                2,
                math.ceil(
                    2.25 * kh_abs
                    + digits * 0.90 * (kh_abs / (kh_abs + 0.35))
                    + 1.0
                ),
            )
            ug, wg = roots_legendre(n_prop)
            for ui, wui in zip(0.5 * (ug + 1.0), 0.5 * wg, strict=True):
                gamma_l.append(-1j * kc * float(ui))
                xi_l.append(kc * math.sqrt(max(0.0, 1.0 - float(ui) ** 2)))
                w_l.append(1j * kc * float(wui))
        for li, wi in zip(lam_u, w_u, strict=True):
            lp = float(li) / box_size
            gamma_l.append(complex(lp, 0.0))
            xi_l.append(complex(np.sqrt(lp * lp + kc * kc)))
            w_l.append(complex(float(wi) / box_size, 0.0))
    else:
        if kr_h > 1e-10:
            tg, wg = roots_legendre(max(10, math.ceil(3.2 * kr_h + digits * 1.8)))
            s = 0.5 * (tg + 1.0)
            for ui, dui, wsi in zip(s * s, 2.0 * s, 0.5 * wg, strict=True):
                xv = kc.real * math.sqrt(max(0.0, 1.0 - float(ui) ** 2))
                g = complex(np.sqrt(xv * xv - kc * kc))
                g = -g if g.real < 0.0 else g
                gamma_l.append(g)
                xi_l.append(complex(xv, 0.0))
                w_l.append((kc.real * kc.real * float(ui) / g) * float(dui * wsi))
        lam_max = max(8.0, (digits_ev + 1) * math.log(10.0) + 3.0)
        edges = [0.0, 0.35, 1.2, 3.0]
        while edges[-1] < lam_max:
            edges.append(min(lam_max, edges[-1] + 3.0))
        tg, wg = roots_legendre(max(8, digits + 4))
        for a, b in itertools.pairwise(edges):
            lams = (0.5 * (b - a) * tg + 0.5 * (a + b)) / box_size
            wls = (0.5 * (b - a) * wg) / box_size
            for lp, wl in zip(lams, wls, strict=True):
                xv = math.sqrt(kc.real * kc.real + float(lp) ** 2)
                g = complex(np.sqrt(xv * xv - kc * kc))
                g = -g if g.real < 0.0 else g
                gamma_l.append(g)
                xi_l.append(complex(xv, 0.0))
                w_l.append((float(lp) / g) * float(wl))

    gamma = np.asarray(gamma_l, dtype=np.complex128)
    xi = np.asarray(xi_l, dtype=np.complex128)
    w_rad = np.asarray(w_l, dtype=np.complex128)
    n_rad = int(gamma.size)
    q_base = _eval_q_tilde_rad(p, gamma, xi, kc, rscale)
    ns = np.arange(p + 1, dtype=np.int32)
    qm2e = q_base * _PH_NEG[ns & 3][None, None, :]
    qm2e_r = np.ascontiguousarray(qm2e.real, np.float64)
    qm2e_i = np.ascontiguousarray(qm2e.imag, np.float64)
    rot_e2l = _PH_POS[ns & 3]

    def _make_plan(rho_fac: float) -> _PWAxisPlan:
        rho_max = rho_fac * box_size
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
            im_f = math.exp(min(40.0, abs(xi[j].imag) * rho_max))
            tgt = tol * 0.30 / max(amp * im_f, 1e-30)
            if tgt >= 1.0:
                ring_m[j] = 1
                continue
            de = max(0.5, -math.log10(max(tgt, 1e-15)))
            m_lo = max(2, math.ceil(bw) + 1)
            m_est = math.ceil(
                bw + 1.15 * (de**0.7) * (max(bw, 1.0) ** (1.0 / 3.0)) + 1.0
            )
            m_val = min(256, max(m_lo, m_est))
            while m_val > m_lo and 2.0 * abs(float(jv(m_val - 1, bw))) < tgt:
                m_val -= 1
            while m_val < 256 and 2.0 * abs(float(jv(m_val, bw))) >= tgt:
                m_val += 1
            ring_m[j] = m_val
        ring_off = np.zeros(n_rad + 1, dtype=np.int32)
        np.cumsum(ring_m, out=ring_off[1:])
        n_dir = int(ring_off[-1])
        cos_phi, sin_phi = np.empty(n_dir, np.float64), np.empty(n_dir, np.float64)
        gamma_d = np.empty(n_dir, np.complex128)
        xi_d = np.empty(n_dir, np.complex128)
        for j in range(n_rad):
            mv, d0 = int(ring_m[j]), int(ring_off[j])
            ang = (2.0 * math.pi / mv) * np.arange(mv, dtype=np.float64)
            cos_phi[d0 : d0 + mv], sin_phi[d0 : d0 + mv] = np.cos(ang), np.sin(ang)
            gamma_d[d0 : d0 + mv], xi_d[d0 : d0 + mv] = gamma[j], xi[j]
        w_sc = (w_rad / ring_m.astype(np.float64))[None, :, None]
        qe2l = q_base * (w_sc * rot_e2l[None, None, :])
        t_uv = np.empty((49, n_dir), dtype=np.complex128)
        for du in range(-3, 4):
            for dv in range(-3, 4):
                t_uv[(du + 3) * 7 + (dv + 3)] = np.exp(
                    1j * xi_d * (box_size * (du * cos_phi + dv * sin_phi))
                )
        t_w = np.vstack([
            np.exp(-gamma_d * (2.0 * box_size)),
            np.exp(-gamma_d * (3.0 * box_size)),
        ])
        return _PWAxisPlan(
            n_rad=n_rad, n_dir=n_dir, ring_off=ring_off, ring_m=ring_m,
            cos_phi=np.ascontiguousarray(cos_phi, np.float64),
            sin_phi=np.ascontiguousarray(sin_phi, np.float64),
            qm2e_r=qm2e_r, qm2e_i=qm2e_i,
            qe2l_r=np.ascontiguousarray(qe2l.real, np.float64),
            qe2l_i=np.ascontiguousarray(qe2l.imag, np.float64),
            t_uv_r=np.ascontiguousarray(t_uv.real, np.float64),
            t_uv_i=np.ascontiguousarray(t_uv.imag, np.float64),
            t_w_r=np.ascontiguousarray(t_w.real, np.float64),
            t_w_i=np.ascontiguousarray(t_w.imag, np.float64),
        )

    return (
        _make_plan(4.0 * math.sqrt(2.0)),
        _make_plan(math.sqrt(20.0)),
        _make_plan(2.0 * math.sqrt(2.0)),
    )


def _build_rokhlin_grid(k: complex, box_size: float, l_bw: int) -> _RokhlinGrid3D:
    """Construct spherical quadrature grid and 15-radius Clenshaw table."""
    n_th = l_bw + 1 + ((l_bw + 1) & 1)
    n_ph = _next_5smooth_even(2 * l_bw + 2)
    u_th, w_th = roots_legendre(n_th)
    u_th = np.ascontiguousarray(u_th[::-1], np.float64)
    w_th = np.ascontiguousarray(w_th[::-1], np.float64)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u_th * u_th))
    w_phi = 2.0 * math.pi / n_ph
    phi = w_phi * np.arange(n_ph, dtype=np.float64)
    dir_x = np.ascontiguousarray(
        (s_th[:, None] * np.cos(phi)[None, :]).ravel(), np.float64
    )
    dir_y = np.ascontiguousarray(
        (s_th[:, None] * np.sin(phi)[None, :]).ravel(), np.float64
    )
    dir_z = np.ascontiguousarray(
        np.broadcast_to(u_th[:, None], (n_th, n_ph)).ravel(), np.float64
    )
    weights = np.ascontiguousarray(
        np.broadcast_to(w_th[:, None] * w_phi, (n_th, n_ph)).ravel(), np.float64
    )
    ells = np.arange(l_bw + 1, dtype=np.int32)
    pref = (1j * k * _INV_4PI) * _PH_POS[ells & 3] * (2 * ells + 1)
    c_rev = np.empty((len(_CANONICAL_3D_R2), l_bw + 1), dtype=np.complex128)
    for rid, r2 in enumerate(_CANONICAL_3D_R2):
        hv = _sph_hankel1_vec(l_bw, k * (box_size * math.sqrt(float(r2))))
        c_rev[rid] = (pref * hv)[::-1]
    ell_rev = np.arange(l_bw, -1, -1, dtype=np.float64)
    return _RokhlinGrid3D(
        L=l_bw, n_th=n_th, n_ph=n_ph, n_dir=n_th * n_ph, u_th=u_th, w_th=w_th,
        dir_x=dir_x, dir_y=dir_y, dir_z=dir_z, weights=weights,
        c_rev_r=np.ascontiguousarray(c_rev.real, np.float64),
        c_rev_i=np.ascontiguousarray(c_rev.imag, np.float64),
        a_rev=np.ascontiguousarray(
            (2.0 * ell_rev + 1.0) / (ell_rev + 1.0), np.float64
        ),
        b_rev=np.ascontiguousarray((ell_rev + 1.0) / (ell_rev + 2.0), np.float64),
    )


def _build_rokhlin_polar_transfer(
    grid_c: _RokhlinGrid3D, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact equatorial-symmetric Legendre polar interp & anterp matrices."""
    l_c, hc, hp = grid_c.L, grid_c.n_th // 2, grid_p.n_th // 2
    wc, wp = grid_c.w_th[:hc], grid_p.w_th[:hp]
    pc, pp = _schmidt_pnm(l_c, grid_c.u_th[:hc]), _schmidt_pnm(l_c, grid_p.u_th[:hp])
    i_ev = np.zeros((l_c + 1, hp, hc), dtype=np.float64)
    i_od = np.zeros((l_c + 1, hp, hc), dtype=np.float64)
    a_ev = np.zeros((l_c + 1, hc, hp), dtype=np.float64)
    a_od = np.zeros((l_c + 1, hc, hp), dtype=np.float64)
    inv_nph = 1.0 / float(grid_p.n_ph)
    for m in range(l_c + 1):
        for off, i_arr, a_arr in ((0, i_ev, a_ev), (1, i_od, a_od)):
            ns = np.arange(m + off, l_c + 1, 2)
            if ns.size > 0:
                core = (pp[ns, m, :].T * (2.0 * ns + 1.0)[None, :]) @ pc[ns, m, :]
                i_arr[m] = core * wc[None, :]
                a_arr[m] = core.T * (wp[None, :] * inv_nph)
    return i_ev, i_od, a_ev, a_od


def _build_crossover_bridge_mats(
    p_c: int, k: complex, s_c: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact low-to-high (B) and high-to-low (A) crossover SHT matrices."""
    hp = grid_p.n_th // 2
    wp, pp = grid_p.w_th[:hp], _schmidt_pnm(p_c, grid_p.u_th[:hp])
    ks = k * s_c
    sc = np.ones(p_c + 1, dtype=np.complex128)
    for n in range(1, p_c + 1):
        sc[n] = sc[n - 1] * ks / float(2 * n - 1)
    ns = np.arange(p_c + 1, dtype=np.int32)
    neg_i, pos_i = _PH_NEG[ns & 3], _PH_POS[ns & 3]
    b_mat = np.zeros((p_c + 1, hp, p_c + 1), dtype=np.complex128)
    a_mat = np.zeros((p_c + 1, p_c + 1, hp), dtype=np.complex128)
    w_phi = 2.0 * math.pi / float(grid_p.n_ph)
    for m in range(p_c + 1):
        for n in range(m, p_c + 1):
            b_mat[m, :, n] = (neg_i[n] * sc[n]) * pp[n, m, :]
            a_mat[m, n, :] = (pos_i[n] * sc[n] * w_phi) * (wp * pp[n, m, :])
    return (
        np.ascontiguousarray(b_mat.real, np.float64),
        np.ascontiguousarray(b_mat.imag, np.float64),
        np.ascontiguousarray(a_mat.real, np.float64),
        np.ascontiguousarray(a_mat.imag, np.float64),
    )


def _build_octant_phase_shifts(
    k: complex, parent_size: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-child phase shifts ``exp(-/+ i k s . delta_c)`` on ``grid_p``."""
    hq = 0.25 * parent_size
    sh_up = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    sh_dn = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    for oid in range(8):
        dx = hq if (oid & 1) else -hq
        dy = hq if (oid & 2) else -hq
        dz = hq if (oid & 4) else -hq
        dot = grid_p.dir_x * dx + grid_p.dir_y * dy + grid_p.dir_z * dz
        sh_up[oid], sh_dn[oid] = np.exp(-1j * k * dot), np.exp(1j * k * dot)
    return (
        np.ascontiguousarray(sh_up.real, np.float64),
        np.ascontiguousarray(sh_up.imag, np.float64),
        np.ascontiguousarray(sh_dn.real, np.float64),
        np.ascontiguousarray(sh_dn.imag, np.float64),
    )
