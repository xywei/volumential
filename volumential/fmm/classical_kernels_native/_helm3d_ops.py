# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""3D Helmholtz reduced spherical Bessel, M2M, and 6-cone plane-wave operator tables."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import jv, roots_legendre

from volumential.fmm.adaptive_native_fmm import (
    _CONE_AXIS,
    _LAPLACE_GGQ_TABLES,
    _build_wigner_axis_rotations_cached,
    _canonical_list2_cone_tables,
    _eval_schmidt_solid_harmonics_np,
)
from volumential.kernels.special_functions import (
    eval_reduced_bessel_j_3d as _eval_reduced_bessel_j_3d_np,
)


@lru_cache(maxsize=128)
def _build_octant_m2m_helm3d_cached(
    order: int, kh_re_key: float, kh_im_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix for 3D Helmholtz."""
    p = int(order)
    kh_c = complex(float(kh_re_key), float(kh_im_key))
    ak = abs(kh_c)
    rho0 = 1.0 if ak == 0.0 else min(1.0, 2.5 / max(ak, 1.0))
    n_th = p + 6 + math.ceil(0.5 * ak)
    n_ph = 2 * n_th + 1
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    sin_th = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
    uu = np.repeat(u_gl, n_ph)
    ss = np.repeat(sin_th, n_ph)
    pp = np.tile(ph, n_th)
    ww = np.repeat(w_gl, n_ph) * (2.0 * math.pi / n_ph)
    ux, uy, uz = ss * np.cos(pp), ss * np.sin(pp), uu

    px = 0.5 * rho0 * ux + 0.25
    py = 0.5 * rho0 * uy + 0.25
    pz = 0.5 * rho0 * uz + 0.25
    r_p_h = _eval_schmidt_solid_harmonics_np(p, px, py, pz, 0.0).astype(
        np.complex128
    )
    r_p_rad = np.sqrt(px * px + py * py + pz * pz)
    fn_p = _eval_reduced_bessel_j_3d_np(p, (2.0 * kh_c) * r_p_rad)
    for n in range(p + 1):
        r_p_h[:, n * n : (n + 1) ** 2] *= fn_p[:, n : n + 1]

    s_c = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    s_c_norm2 = np.sum((s_c * s_c) * ww[:, None], axis=0)
    fn_rho = _eval_reduced_bessel_j_3d_np(
        p, np.array([kh_c * rho0], dtype=np.complex128)
    )[0]
    scale_c = np.empty((p + 1) ** 2, dtype=np.complex128)
    for n in range(p + 1):
        scale_c[n * n : (n + 1) ** 2] = 1.0 / (
            s_c_norm2[n * n : (n + 1) ** 2] * fn_rho[n] * (rho0**n)
        )
    t_mat = ((r_p_h.T * ww[None, :]) @ s_c) * scale_c[None, :]
    t_re = np.ascontiguousarray(np.real(t_mat), dtype=np.float64)
    t_im = np.ascontiguousarray(np.imag(t_mat), dtype=np.float64)
    t_re.setflags(write=False)
    t_im.setflags(write=False)
    return t_re, t_im


def _build_helm3d_radial_rule(
    tol: float, kh: complex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build verified Sommerfeld contour ``(s_nodes, k_tan, weights)`` for 3D Helmholtz."""
    rmax = 4.0 * math.sqrt(2.0)
    bdy_z = np.concatenate(
        [
            np.ones(24),
            np.linspace(1.0, 4.0, 14),
            np.full(16, 4.0),
            np.linspace(1.0, 4.0, 14),
        ]
    )
    bdy_rho = np.concatenate(
        [
            np.linspace(0.0, rmax, 24),
            np.full(14, rmax),
            np.linspace(0.0, rmax, 16),
            np.zeros(14),
        ]
    )
    bdy_r = np.sqrt(bdy_z * bdy_z + bdy_rho * bdy_rho)
    exact = np.exp(1j * kh * bdy_r) / bdy_r
    denom = np.maximum(np.abs(exact), 1.0e-300)

    kr, ki = float(kh.real), float(kh.imag)
    exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1.0e-12)))

    # Regime A: pure real or small-damping L-contour (propagating + GGQ evanescent)
    if ki <= 0.25 * abs(kr) and ki * rmax <= 3.0:
        lam_t, w_t, _, _, _ = _LAPLACE_GGQ_TABLES[exp_k]
        s_ev_ggq = np.asarray(lam_t, dtype=np.complex128)
        lam_ev_ggq = np.sqrt(s_ev_ggq * s_ev_ggq + kh * kh)
        w_ev_ggq = np.asarray(w_t, dtype=np.complex128)

        n_prop_base = max(
            8,
            math.ceil(2.0 * abs(kh) * rmax / math.pi + (-math.log10(tol)) * 1.1),
        )
        for extra in (0, 8, 20):
            n_prop = n_prop_base + extra
            ug, wg = roots_legendre(n_prop)
            u = 0.5 * (ug + 1.0)
            wu = 0.5 * wg
            s1 = -1j * kh * u
            lam1 = kh * np.sqrt(1.0 - u * u)
            w1 = 1j * kh * wu
            s_all = np.concatenate([s1, s_ev_ggq])
            lam_all = np.concatenate([lam1, lam_ev_ggq])
            w_all = np.concatenate([w1, w_ev_ggq])
            approx = (
                np.exp(-bdy_z[:, None] * s_all[None, :])
                * jv(0, bdy_rho[:, None] * lam_all[None, :])
            ) @ w_all
            err = float(np.max(np.abs(approx - exact) / denom))
            if err < 0.75 * tol:
                return (
                    np.ascontiguousarray(s_all, dtype=np.complex128),
                    np.ascontiguousarray(lam_all, dtype=np.complex128),
                    np.ascontiguousarray(w_all, dtype=np.complex128),
                )

        # Fallback: panel Gauss-Legendre evanescent segment
        t_max = math.log(12.0 / tol) + 4.0
        n_pan = max(2, math.ceil(t_max / 5.0))
        edges = np.linspace(0.0, t_max, n_pan + 1)
        xg, wg = roots_legendre(20)
        ts_l = [
            0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in itertools.pairwise(edges)
        ]
        ws_l = [0.5 * (b - a) * wg for a, b in itertools.pairwise(edges)]
        s2 = np.concatenate(ts_l).astype(np.complex128)
        lam2 = np.sqrt(s2 * s2 + kh * kh)
        w2 = np.concatenate(ws_l).astype(np.complex128)
        n_prop = n_prop_base + 24
        ug, wg_p = roots_legendre(n_prop)
        u = 0.5 * (ug + 1.0)
        s1 = -1j * kh * u
        lam1 = kh * np.sqrt(1.0 - u * u)
        w1 = 1j * kh * (0.5 * wg_p)
        return (
            np.ascontiguousarray(np.concatenate([s1, s2]), dtype=np.complex128),
            np.ascontiguousarray(np.concatenate([lam1, lam2]), dtype=np.complex128),
            np.ascontiguousarray(np.concatenate([w1, w2]), dtype=np.complex128),
        )

    # Regime B: complex k with substantial Im(k) > 0 -> smooth real-lambda hyperbola!
    # alpha = ki + t, s(alpha) = alpha - i*(kr*ki)/alpha => lam(t) >= 0 is purely real!
    t_max = math.log(12.0 / tol) + 4.0
    for n_per_panel in (16, 24, 36):
        u_max = math.sqrt(min(2.0, t_max))
        xg, wg = roots_legendre(n_per_panel)
        u0 = 0.5 * u_max * (xg + 1.0)
        wu0 = 0.5 * u_max * wg
        t0 = u0 * u0
        wt0 = 2.0 * u0 * wu0
        ts_list = [t0]
        ws_list = [wt0]
        if t_max > u_max * u_max:
            n_rem = max(2, math.ceil((t_max - u_max * u_max) / 4.5))
            edges = np.linspace(u_max * u_max, t_max, n_rem + 1)
            for a, b in itertools.pairwise(edges):
                ts_list.append(0.5 * (b - a) * xg + 0.5 * (b + a))
                ws_list.append(0.5 * (b - a) * wg)
        t_all = np.concatenate(ts_list)
        wt_all = np.concatenate(ws_list)
        alpha = ki + t_all
        s_all = alpha - 1j * (kr * ki) / alpha
        ds_da = 1.0 + 1j * (kr * ki) / (alpha * alpha)
        lam_all = np.sqrt(
            np.maximum(t_all * (t_all + 2.0 * ki) * (1.0 + (kr / alpha) ** 2), 0.0)
        ).astype(np.complex128)
        w_all = ds_da * wt_all
        approx = (
            np.exp(-bdy_z[:, None] * s_all[None, :])
            * jv(0, bdy_rho[:, None] * lam_all[None, :])
        ) @ w_all
        err = float(np.max(np.abs(approx - exact) / denom))
        if err < 0.75 * tol or n_per_panel == 36:
            return (
                np.ascontiguousarray(s_all, dtype=np.complex128),
                np.ascontiguousarray(lam_all, dtype=np.complex128),
                np.ascontiguousarray(w_all, dtype=np.complex128),
            )

    raise RuntimeError("unreachable")


def _pick_azimuthal_rings_helm3d(
    s_nodes: np.ndarray,
    k_tan: np.ndarray,
    weights: np.ndarray,
    tol: float,
    kh: complex,
    rho_max: float,
) -> np.ndarray:
    """Select minimal half-circle trapezoidal ring counts ``H_j`` for 3D Helmholtz."""
    n_lam = int(s_nodes.size)
    rgrid = np.linspace(0.2, rho_max, 24)
    r3 = np.sqrt(1.0 + rgrid * rgrid)
    inv_exact = r3 * np.exp(kh.imag * r3)
    hs = np.empty(n_lam, dtype=np.int32)
    thresh = 0.25 * tol / math.sqrt(max(n_lam, 1))
    for i in range(n_lam):
        sk = s_nodes[i]
        kk = k_tan[i]
        wk = abs(weights[i])
        decay = math.exp(-float(sk.real))
        chosen = 96
        min_h = max(2, math.ceil(0.5 * abs(kk) * rho_max) + 1)
        for h_val in range(min_h, 140):
            err = (
                2.0
                * wk
                * decay
                * float(np.max(np.abs(jv(2 * h_val, kk * rgrid)) * inv_exact))
            )
            if err < thresh:
                chosen = h_val
                break
        hs[i] = chosen
    return hs


@dataclass(frozen=True)
class _M2L3DHelmOperators:
    """Cached complex 3D 6-cone plane-wave M2L operators for ``(order, kh, tol)``."""

    order: int
    n_sh: int
    n_ch: int
    n_ch_even: int
    n_ch_odd: int
    n_lam: int
    k_rad_even: int
    k_rad_odd: int
    rad_even_re: np.ndarray
    rad_even_im: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_re: np.ndarray
    rad_odd_im: np.ndarray
    rad_odd_col: np.ndarray
    rad_e2l_re: np.ndarray
    rad_e2l_im: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray
    mode_counts: tuple[int, int, int]
    ring_of_mode: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_even: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_odd: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_w_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_w_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_pos_re: tuple[np.ndarray, ...]
    shift_pos_im: tuple[np.ndarray, ...]
    shift_neg_re: tuple[np.ndarray, ...]
    shift_neg_im: tuple[np.ndarray, ...]
    w_z2y: np.ndarray
    w_z2x: np.ndarray
    w_y2z: np.ndarray
    w_x2z: np.ndarray
    deg_meta: np.ndarray


@lru_cache(maxsize=64)
def _build_m2l_3d_helm_ops_cached(
    order: int, kh_re_key: float, kh_im_key: float, tol_key: float
) -> _M2L3DHelmOperators:
    """Build and cache complex 3D Helmholtz 6-cone plane-wave M2L operators."""
    p = int(order)
    kh = complex(float(kh_re_key), float(kh_im_key))
    tol = float(tol_key)
    n_sh = (p + 1) ** 2
    n_ch = 2 * p + 1

    s_nodes, k_tan, weights = _build_helm3d_radial_rule(tol, kh)
    h_by_ax = (
        _pick_azimuthal_rings_helm3d(
            s_nodes, k_tan, weights, tol, kh, 4.0 * math.sqrt(2.0)
        ),
        _pick_azimuthal_rings_helm3d(
            s_nodes, k_tan, weights, tol, kh, math.sqrt(20.0)
        ),
        _pick_azimuthal_rings_helm3d(
            s_nodes, k_tan, weights, tol, kh, 2.0 * math.sqrt(2.0)
        ),
    )

    n_lam = int(s_nodes.size)
    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=np.complex128)
    for k in range(p + 1):
        p_prev2 = np.zeros(n_lam, dtype=np.complex128)
        p_prev1 = np.power(k_tan, k)
        c_tbl[k, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 1)) * p_prev1
        if k + 1 <= p:
            p_cur = s_nodes * p_prev1
            c_tbl[k + 1, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 2)) * p_cur
            p_prev2, p_prev1 = p_prev1, p_cur
            for n in range(k + 2, p + 1):
                c2 = float(n + k - 1) * (-kh * kh) / float((2 * n - 1) * (2 * n - 3))
                p_cur = (s_nodes * p_prev1 - c2 * p_prev2) / float(n - k)
                norm_nk = math.exp(
                    0.5 * (math.lgamma(n - k + 1) - math.lgamma(n + k + 1))
                )
                c_tbl[n, k, :] = norm_nk * p_cur
                p_prev2, p_prev1 = p_prev1, p_cur

    k_rad_even = (p // 2) + 1
    k_rad_odd = max(1, (p + 1) // 2)
    rad_even = np.zeros((n_ch, n_lam, k_rad_even), dtype=np.complex128)
    rad_even_col = np.zeros((n_ch, k_rad_even), dtype=np.int32)
    rad_odd = np.zeros((n_ch, n_lam, k_rad_odd), dtype=np.complex128)
    rad_odd_col = np.zeros((n_ch, k_rad_odd), dtype=np.int32)
    rad_e2l = np.zeros((n_sh, n_lam), dtype=np.complex128)
    sh_to_ch = np.zeros(n_sh, dtype=np.int32)
    sh_z_par = np.zeros(n_sh, dtype=np.float64)

    ch_specs: list[tuple[int, bool]] = []
    for ch_raw in range(n_ch):
        k = (ch_raw + 1) // 2
        is_sin = (ch_raw > 0) and ((ch_raw & 1) == 0)
        if (k & 1) == 0:
            ch_specs.append((k, is_sin))
    n_ch_even = len(ch_specs)
    for ch_raw in range(n_ch):
        k = (ch_raw + 1) // 2
        is_sin = (ch_raw > 0) and ((ch_raw & 1) == 0)
        if (k & 1) == 1:
            ch_specs.append((k, is_sin))
    n_ch_odd = n_ch - n_ch_even

    for ch, (k, is_sin) in enumerate(ch_specs):
        phase = (-1j) ** k
        sqrt2 = 1.0 if k == 0 else math.sqrt(2.0)
        pref = sqrt2 * phase
        ie = 0
        io = 0
        for n in range(k, p + 1):
            sh_idx = (
                n * n if k == 0 else (n * n + 2 * k if is_sin else n * n + 2 * k - 1)
            )
            val_vec = pref * c_tbl[n, k, :]
            if ((n - k) & 1) == 0:
                rad_even[ch, :, ie] = val_vec
                rad_even_col[ch, ie] = sh_idx
                ie += 1
            else:
                rad_odd[ch, :, io] = val_vec
                rad_odd_col[ch, io] = sh_idx
                io += 1
            neg_n = -1.0 if (n & 1) else 1.0
            rad_e2l[sh_idx, :] = neg_n * val_vec
            sh_to_ch[sh_idx] = ch
            sh_z_par[sh_idx] = -1.0 if ((n - k) & 1) else 1.0

    mode_counts: list[int] = []
    ring_of_mode: list[np.ndarray] = []
    ring_starts: list[np.ndarray] = []
    s_mode: list[np.ndarray] = []
    k_u: list[np.ndarray] = []
    k_v: list[np.ndarray] = []
    az_even: list[np.ndarray] = []
    az_odd: list[np.ndarray] = []
    az_w_re: list[np.ndarray] = []
    az_w_im: list[np.ndarray] = []

    for ax in range(3):
        hs = h_by_ax[ax]
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(hs, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)
        ring_starts.append(np.ascontiguousarray(starts, dtype=np.int32))

        rm = np.empty(n_exp, dtype=np.int32)
        sm = np.empty(n_exp, dtype=np.complex128)
        ku_a = np.empty(n_exp, dtype=np.complex128)
        kv_a = np.empty(n_exp, dtype=np.complex128)
        al_a = np.empty(n_exp, dtype=np.float64)
        wm_a = np.empty(n_exp, dtype=np.complex128)
        for j in range(n_lam):
            p0, p1 = int(starts[j]), int(starts[j + 1])
            hj = int(hs[j])
            angs = math.pi * (np.arange(hj, dtype=np.float64) + 0.5) / hj
            rm[p0:p1] = j
            sm[p0:p1] = s_nodes[j]
            al_a[p0:p1] = angs
            ku_a[p0:p1] = k_tan[j] * np.cos(angs)
            kv_a[p0:p1] = k_tan[j] * np.sin(angs)
            # Full-circle weight is w_j / (2 * H_j) for each of alpha and alpha + pi
            wm_a[p0:p1] = weights[j] / float(2 * hj)

        ring_of_mode.append(rm)
        s_mode.append(sm)
        k_u.append(ku_a)
        k_v.append(kv_a)
        az_w_re.append(np.ascontiguousarray(np.real(wm_a), dtype=np.float64))
        az_w_im.append(np.ascontiguousarray(np.imag(wm_a), dtype=np.float64))

        a_ev = np.empty((n_exp, n_ch_even), dtype=np.float64)
        for idx_e in range(n_ch_even):
            k, is_sin = ch_specs[idx_e]
            a_ev[:, idx_e] = np.sin(k * al_a) if is_sin else np.cos(k * al_a)
        a_od = np.empty((n_exp, n_ch_odd), dtype=np.float64)
        for idx_o in range(n_ch_odd):
            k, is_sin = ch_specs[n_ch_even + idx_o]
            a_od[:, idx_o] = np.sin(k * al_a) if is_sin else np.cos(k * al_a)

        az_even.append(np.ascontiguousarray(a_ev, dtype=np.float64))
        az_odd.append(np.ascontiguousarray(a_od, dtype=np.float64))

    cone_offsets, _, _ = _canonical_list2_cone_tables()
    s_pos_re: list[np.ndarray] = []
    s_pos_im: list[np.ndarray] = []
    s_neg_re: list[np.ndarray] = []
    s_neg_im: list[np.ndarray] = []
    for cone_id in range(6):
        ax = _CONE_AXIS[cone_id]
        offs = cone_offsets[cone_id].astype(np.float64)
        decay = np.exp(-offs[:, 2:3] * s_mode[ax][None, :])
        phase = offs[:, 0:1] * k_u[ax][None, :] + offs[:, 1:2] * k_v[ax][None, :]
        sp = decay * np.exp(1j * phase)
        sn = decay * np.exp(-1j * phase)
        s_pos_re.append(np.ascontiguousarray(np.real(sp), dtype=np.float64))
        s_pos_im.append(np.ascontiguousarray(np.imag(sp), dtype=np.float64))
        s_neg_re.append(np.ascontiguousarray(np.real(sn), dtype=np.float64))
        s_neg_im.append(np.ascontiguousarray(np.imag(sn), dtype=np.float64))

    w_z2y, w_z2x, w_y2z, w_x2z, deg_meta = _build_wigner_axis_rotations_cached(p)
    return _M2L3DHelmOperators(
        order=p,
        n_sh=n_sh,
        n_ch=n_ch,
        n_ch_even=n_ch_even,
        n_ch_odd=n_ch_odd,
        n_lam=n_lam,
        k_rad_even=k_rad_even,
        k_rad_odd=k_rad_odd,
        rad_even_re=np.ascontiguousarray(np.real(rad_even), dtype=np.float64),
        rad_even_im=np.ascontiguousarray(np.imag(rad_even), dtype=np.float64),
        rad_even_col=np.ascontiguousarray(rad_even_col, dtype=np.int32),
        rad_odd_re=np.ascontiguousarray(np.real(rad_odd), dtype=np.float64),
        rad_odd_im=np.ascontiguousarray(np.imag(rad_odd), dtype=np.float64),
        rad_odd_col=np.ascontiguousarray(rad_odd_col, dtype=np.int32),
        rad_e2l_re=np.ascontiguousarray(np.real(rad_e2l), dtype=np.float64),
        rad_e2l_im=np.ascontiguousarray(np.imag(rad_e2l), dtype=np.float64),
        sh_to_ch=np.ascontiguousarray(sh_to_ch, dtype=np.int32),
        sh_z_par=np.ascontiguousarray(sh_z_par, dtype=np.float64),
        mode_counts=(mode_counts[0], mode_counts[1], mode_counts[2]),
        ring_of_mode=(ring_of_mode[0], ring_of_mode[1], ring_of_mode[2]),
        ring_starts=(ring_starts[0], ring_starts[1], ring_starts[2]),
        az_even=(az_even[0], az_even[1], az_even[2]),
        az_odd=(az_odd[0], az_odd[1], az_odd[2]),
        az_w_re=(az_w_re[0], az_w_re[1], az_w_re[2]),
        az_w_im=(az_w_im[0], az_w_im[1], az_w_im[2]),
        shift_pos_re=tuple(s_pos_re),
        shift_pos_im=tuple(s_pos_im),
        shift_neg_re=tuple(s_neg_re),
        shift_neg_im=tuple(s_neg_im),
        w_z2y=w_z2y,
        w_z2x=w_z2x,
        w_y2z=w_y2z,
        w_x2z=w_x2z,
        deg_meta=deg_meta,
    )
