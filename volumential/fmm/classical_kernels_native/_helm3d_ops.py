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
def _build_octant_m2m_helm3d_cached(order: int, kh_re_key: float, kh_im_key: float) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix for 3D Helmholtz."""
    p, kh_c = int(order), complex(float(kh_re_key), float(kh_im_key))
    ak = abs(kh_c)
    rho0 = 1.0 if ak == 0.0 else min(1.0, 2.5 / max(ak, 1.0))
    n_th = p + 6 + math.ceil(0.5 * ak)
    n_ph = 2 * n_th + 1
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    uu, ss, pp = np.repeat(u_gl, n_ph), np.repeat(np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0)), n_ph), np.tile(ph, n_th)
    ww = np.repeat(w_gl, n_ph) * (2.0 * math.pi / n_ph)
    ux, uy, uz = ss * np.cos(pp), ss * np.sin(pp), uu

    px, py, pz = 0.5 * rho0 * ux + 0.25, 0.5 * rho0 * uy + 0.25, 0.5 * rho0 * uz + 0.25
    r_p_h = _eval_schmidt_solid_harmonics_np(p, px, py, pz, 0.0).astype(np.complex128)
    fn_p = _eval_reduced_bessel_j_3d_np(p, (2.0 * kh_c) * np.sqrt(px * px + py * py + pz * pz))
    for n in range(p + 1):
        r_p_h[:, n * n : (n + 1) ** 2] *= fn_p[:, n : n + 1]

    s_c = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    s_c_norm2 = np.sum((s_c * s_c) * ww[:, None], axis=0)
    fn_rho = _eval_reduced_bessel_j_3d_np(p, np.array([kh_c * rho0], dtype=np.complex128))[0]
    scale_c = np.empty((p + 1) ** 2, dtype=np.complex128)
    for n in range(p + 1):
        scale_c[n * n : (n + 1) ** 2] = 1.0 / (s_c_norm2[n * n : (n + 1) ** 2] * fn_rho[n] * (rho0**n))
    t_mat = ((r_p_h.T * ww[None, :]) @ s_c) * scale_c[None, :]
    t_re, t_im = np.ascontiguousarray(np.real(t_mat)), np.ascontiguousarray(np.imag(t_mat))
    t_re.setflags(write=False)
    t_im.setflags(write=False)
    return t_re, t_im


def _build_helm3d_radial_rule(tol: float, kh: complex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build verified Sommerfeld contour ``(s_nodes, k_tan, weights)`` for 3D Helmholtz."""
    rmax = 4.0 * math.sqrt(2.0)
    bdy_z = np.concatenate([np.ones(24), np.linspace(1.0, 4.0, 14), np.full(16, 4.0), np.linspace(1.0, 4.0, 14)])
    bdy_rho = np.concatenate([np.linspace(0.0, rmax, 24), np.full(14, rmax), np.linspace(0.0, rmax, 16), np.zeros(14)])
    bdy_r = np.sqrt(bdy_z * bdy_z + bdy_rho * bdy_rho)
    exact = np.exp(1j * kh * bdy_r) / bdy_r
    denom = np.maximum(np.abs(exact), 1.0e-300)
    kr, ki = float(kh.real), float(kh.imag)
    exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1.0e-12)))

    if ki <= 0.25 * abs(kr) and ki * rmax <= 3.0:
        lam_t, w_t, _, _, _ = _LAPLACE_GGQ_TABLES[exp_k]
        s_ev, w_ev = np.asarray(lam_t, dtype=np.complex128), np.asarray(w_t, dtype=np.complex128)
        lam_ev = np.sqrt(s_ev * s_ev + kh * kh)
        n_prop_base = max(8, math.ceil(2.0 * abs(kh) * rmax / math.pi + (-math.log10(tol)) * 1.1))
        for extra in (0, 8, 20):
            ug, wg = roots_legendre(n_prop_base + extra)
            u = 0.5 * (ug + 1.0)
            s_all = np.concatenate([-1j * kh * u, s_ev])
            lam_all = np.concatenate([kh * np.sqrt(1.0 - u * u), lam_ev])
            w_all = np.concatenate([1j * kh * (0.5 * wg), w_ev])
            approx = (np.exp(-bdy_z[:, None] * s_all[None, :]) * jv(0, bdy_rho[:, None] * lam_all[None, :])) @ w_all
            if float(np.max(np.abs(approx - exact) / denom)) < 0.75 * tol:
                return tuple(np.ascontiguousarray(a, dtype=np.complex128) for a in (s_all, lam_all, w_all))  # type: ignore[return-value]

        t_max = math.log(12.0 / tol) + 4.0
        edges = np.linspace(0.0, t_max, max(2, math.ceil(t_max / 5.0)) + 1)
        xg, wg = roots_legendre(20)
        s2 = np.concatenate([0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in itertools.pairwise(edges)]).astype(np.complex128)
        w2 = np.concatenate([0.5 * (b - a) * wg for a, b in itertools.pairwise(edges)]).astype(np.complex128)
        ug, wg_p = roots_legendre(n_prop_base + 24)
        u = 0.5 * (ug + 1.0)
        return (
            np.ascontiguousarray(np.concatenate([-1j * kh * u, s2]), dtype=np.complex128),
            np.ascontiguousarray(np.concatenate([kh * np.sqrt(1.0 - u * u), np.sqrt(s2 * s2 + kh * kh)]), dtype=np.complex128),
            np.ascontiguousarray(np.concatenate([1j * kh * (0.5 * wg_p), w2]), dtype=np.complex128),
        )

    t_max = math.log(12.0 / tol) + 4.0
    for n_per_panel in (16, 24, 36):
        u_max = math.sqrt(min(2.0, t_max))
        xg, wg = roots_legendre(n_per_panel)
        u0 = 0.5 * u_max * (xg + 1.0)
        ts_list, ws_list = [u0 * u0], [u0 * u_max * wg]
        if t_max > u_max * u_max:
            edges = np.linspace(u_max * u_max, t_max, max(2, math.ceil((t_max - u_max * u_max) / 4.5)) + 1)
            for a, b in itertools.pairwise(edges):
                ts_list.append(0.5 * (b - a) * xg + 0.5 * (b + a))
                ws_list.append(0.5 * (b - a) * wg)
        t_all, wt_all = np.concatenate(ts_list), np.concatenate(ws_list)
        alpha = ki + t_all
        s_all = alpha - 1j * (kr * ki) / alpha
        lam_all = np.sqrt(np.maximum(t_all * (t_all + 2.0 * ki) * (1.0 + (kr / alpha) ** 2), 0.0)).astype(np.complex128)
        w_all = (1.0 + 1j * (kr * ki) / (alpha * alpha)) * wt_all
        approx = (np.exp(-bdy_z[:, None] * s_all[None, :]) * jv(0, bdy_rho[:, None] * lam_all[None, :])) @ w_all
        if float(np.max(np.abs(approx - exact) / denom)) < 0.75 * tol or n_per_panel == 36:
            return tuple(np.ascontiguousarray(a, dtype=np.complex128) for a in (s_all, lam_all, w_all))  # type: ignore[return-value]
    raise RuntimeError("unreachable")


def _pick_azimuthal_rings_helm3d(
    s_nodes: np.ndarray, k_tan: np.ndarray, weights: np.ndarray, tol: float, kh: complex, rho_max: float
) -> np.ndarray:
    """Select minimal half-circle trapezoidal ring counts ``H_j`` for 3D Helmholtz."""
    n_lam = int(s_nodes.size)
    rgrid = np.linspace(0.2, rho_max, 24)
    r3 = np.sqrt(1.0 + rgrid * rgrid)
    inv_exact = r3 * np.exp(kh.imag * r3)
    hs = np.empty(n_lam, dtype=np.int32)
    thresh = 0.25 * tol / math.sqrt(max(n_lam, 1))
    for i in range(n_lam):
        kk, factor = k_tan[i], 2.0 * abs(weights[i]) * math.exp(-float(s_nodes[i].real))
        chosen = 96
        for h_val in range(max(2, math.ceil(0.5 * abs(kk) * rho_max) + 1), 140):
            if factor * float(np.max(np.abs(jv(2 * h_val, kk * rgrid)) * inv_exact)) < thresh:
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
def _build_m2l_3d_helm_ops_cached(order: int, kh_re_key: float, kh_im_key: float, tol_key: float) -> _M2L3DHelmOperators:
    """Build and cache complex 3D Helmholtz 6-cone plane-wave M2L operators."""
    p, kh, tol = int(order), complex(float(kh_re_key), float(kh_im_key)), float(tol_key)
    n_sh, n_ch = (p + 1) ** 2, 2 * p + 1
    s_nodes, k_tan, weights = _build_helm3d_radial_rule(tol, kh)
    h_by_ax = tuple(_pick_azimuthal_rings_helm3d(s_nodes, k_tan, weights, tol, kh, rm) for rm in (4.0 * math.sqrt(2.0), math.sqrt(20.0), 2.0 * math.sqrt(2.0)))
    n_lam = int(s_nodes.size)

    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=np.complex128)
    for k in range(p + 1):
        p_prev1 = np.power(k_tan, k)
        c_tbl[k, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 1)) * p_prev1
        if k + 1 <= p:
            p_cur = s_nodes * p_prev1
            c_tbl[k + 1, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 2)) * p_cur
            p_prev2, p_prev1 = p_prev1, p_cur
            for n in range(k + 2, p + 1):
                c2 = float(n + k - 1) * (-kh * kh) / float((2 * n - 1) * (2 * n - 3))
                p_cur = (s_nodes * p_prev1 - c2 * p_prev2) / float(n - k)
                c_tbl[n, k, :] = math.exp(0.5 * (math.lgamma(n - k + 1) - math.lgamma(n + k + 1))) * p_cur
                p_prev2, p_prev1 = p_prev1, p_cur

    k_rad_even, k_rad_odd = (p // 2) + 1, max(1, (p + 1) // 2)
    rad_even, rad_even_col = np.zeros((n_ch, n_lam, k_rad_even), dtype=np.complex128), np.zeros((n_ch, k_rad_even), dtype=np.int32)
    rad_odd, rad_odd_col = np.zeros((n_ch, n_lam, k_rad_odd), dtype=np.complex128), np.zeros((n_ch, k_rad_odd), dtype=np.int32)
    rad_e2l, sh_to_ch, sh_z_par = np.zeros((n_sh, n_lam), dtype=np.complex128), np.zeros(n_sh, dtype=np.int32), np.zeros(n_sh)

    raw_specs = [((c + 1) // 2, c > 0 and (c & 1) == 0) for c in range(n_ch)]
    ch_specs = [s for s in raw_specs if (s[0] & 1) == 0] + [s for s in raw_specs if (s[0] & 1) == 1]
    n_ch_even = sum(1 for k, _ in raw_specs if (k & 1) == 0)
    n_ch_odd = n_ch - n_ch_even

    for ch, (k, is_sin) in enumerate(ch_specs):
        pref = (1.0 if k == 0 else math.sqrt(2.0)) * ((-1j) ** k)
        ie = io = 0
        for n in range(k, p + 1):
            sh_idx = n * n if k == 0 else (n * n + 2 * k if is_sin else n * n + 2 * k - 1)
            val_vec = pref * c_tbl[n, k, :]
            if ((n - k) & 1) == 0:
                rad_even[ch, :, ie], rad_even_col[ch, ie] = val_vec, sh_idx
                ie += 1
            else:
                rad_odd[ch, :, io], rad_odd_col[ch, io] = val_vec, sh_idx
                io += 1
            rad_e2l[sh_idx, :] = (-1.0 if (n & 1) else 1.0) * val_vec
            sh_to_ch[sh_idx], sh_z_par[sh_idx] = ch, -1.0 if ((n - k) & 1) else 1.0

    mc, rm_l, rs_l, sm_l, ku_l, kv_l, aev_l, aod_l, awr_l, awi_l = ([] for _ in range(10))
    for ax in range(3):
        hs = h_by_ax[ax]
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(hs, out=starts[1:])
        n_exp = int(starts[-1])
        mc.append(n_exp)
        rs_l.append(np.ascontiguousarray(starts, dtype=np.int32))
        rm, al_a = np.empty(n_exp, dtype=np.int32), np.empty(n_exp)
        sm, ku_a, kv_a, wm_a = (np.empty(n_exp, dtype=np.complex128) for _ in range(4))
        for j in range(n_lam):
            p0, p1, hj = int(starts[j]), int(starts[j + 1]), int(hs[j])
            angs = math.pi * (np.arange(hj, dtype=np.float64) + 0.5) / hj
            rm[p0:p1], sm[p0:p1], al_a[p0:p1] = j, s_nodes[j], angs
            ku_a[p0:p1], kv_a[p0:p1], wm_a[p0:p1] = k_tan[j] * np.cos(angs), k_tan[j] * np.sin(angs), weights[j] / float(2 * hj)
        rm_l.append(rm)
        sm_l.append(sm)
        ku_l.append(ku_a)
        kv_l.append(kv_a)
        awr_l.append(np.ascontiguousarray(np.real(wm_a)))
        awi_l.append(np.ascontiguousarray(np.imag(wm_a)))
        aev_l.append(np.ascontiguousarray(np.column_stack([np.sin(k * al_a) if s else np.cos(k * al_a) for k, s in ch_specs[:n_ch_even]])))
        aod_l.append(np.ascontiguousarray(np.column_stack([np.sin(k * al_a) if s else np.cos(k * al_a) for k, s in ch_specs[n_ch_even:]])))

    cone_offsets, _, _ = _canonical_list2_cone_tables()
    sp_r, sp_i, sn_r, sn_i = [], [], [], []
    for cid in range(6):
        ax, offs = _CONE_AXIS[cid], cone_offsets[cid].astype(np.float64)
        decay = np.exp(-offs[:, 2:3] * sm_l[ax][None, :])
        phase = offs[:, 0:1] * ku_l[ax][None, :] + offs[:, 1:2] * kv_l[ax][None, :]
        sp, sn = decay * np.exp(1j * phase), decay * np.exp(-1j * phase)
        sp_r.append(np.ascontiguousarray(np.real(sp)))
        sp_i.append(np.ascontiguousarray(np.imag(sp)))
        sn_r.append(np.ascontiguousarray(np.real(sn)))
        sn_i.append(np.ascontiguousarray(np.imag(sn)))

    w_z2y, w_z2x, w_y2z, w_x2z, deg_meta = _build_wigner_axis_rotations_cached(p)
    return _M2L3DHelmOperators(
        p, n_sh, n_ch, n_ch_even, n_ch_odd, n_lam, k_rad_even, k_rad_odd,
        np.ascontiguousarray(np.real(rad_even)), np.ascontiguousarray(np.imag(rad_even)), rad_even_col,
        np.ascontiguousarray(np.real(rad_odd)), np.ascontiguousarray(np.imag(rad_odd)), rad_odd_col,
        np.ascontiguousarray(np.real(rad_e2l)), np.ascontiguousarray(np.imag(rad_e2l)),
        sh_to_ch, sh_z_par, (mc[0], mc[1], mc[2]), (rm_l[0], rm_l[1], rm_l[2]), (rs_l[0], rs_l[1], rs_l[2]),
        (aev_l[0], aev_l[1], aev_l[2]), (aod_l[0], aod_l[1], aod_l[2]), (awr_l[0], awr_l[1], awr_l[2]), (awi_l[0], awi_l[1], awi_l[2]),
        tuple(sp_r), tuple(sp_i), tuple(sn_r), tuple(sn_i), w_z2y, w_z2x, w_y2z, w_x2z, deg_meta,
    )
