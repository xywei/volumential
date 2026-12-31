# SPDX-License-Identifier: MIT
"""Pure-NumPy/SciPy 2D and 3D FMM operator tables (GGQ, Wigner, M2M, M2L)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import hankel1, iv, j0, jv, kv, roots_legendre

from volumential.fmm.adaptive_native_fmm.types import _CONE_AXIS
from volumential.fmm.taylor_m2l.operators import (
    _PRECOMPUTED_LAPLACE_GGQ as _LAPLACE_GGQ_TABLES,
)
from volumential.kernels.special_functions import (
    eval_reduced_bessel_i_3d as _eval_reduced_bessel_i_np,
    eval_schmidt_solid_harmonics as _eval_schmidt_solid_harmonics_np,
)
from volumential.tree.geometry import (
    canonical_list2_cone_tables_3d as _canonical_list2_cone_tables,
)


def _sphere_gl_grid(
    n_th: int, n_ph: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unit-sphere Gauss--Legendre--trapezoidal nodes and weights."""
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    sin_th = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
    uu = np.repeat(u_gl, n_ph)
    ss = np.repeat(sin_th, n_ph)
    pp = np.tile(ph, n_th)
    ww = np.repeat(w_gl, n_ph) * (2.0 * math.pi / n_ph)
    return ss * np.cos(pp), ss * np.sin(pp), uu, ww


def _pascal_table(size: int) -> np.ndarray:
    """Return ``(size, size)`` Pascal binomial-coefficient table."""
    bn = np.zeros((size, size), dtype=np.float64)
    for n in range(size):
        bn[n, 0] = 1.0
        for k in range(1, n + 1):
            bn[n, k] = bn[n - 1, k - 1] + bn[n - 1, k]
    return bn


@lru_cache(maxsize=32)
def _build_wigner_axis_rotations_cached(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build packed block-diagonal Wigner axis-rotation matrices for z->y, z->x."""
    p = int(order)
    n_sh, n_bw = (p + 1) ** 2, 2 * p + 1
    ux, uy, uz, ww = _sphere_gl_grid(p + 2, 2 * p + 3)

    s_orig = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    s_y = _eval_schmidt_solid_harmonics_np(p, uz, ux, uy, 0.0)
    s_x = _eval_schmidt_solid_harmonics_np(p, uy, uz, ux, 0.0)

    w_z2y = np.zeros((n_sh, n_sh), dtype=np.float64)
    w_z2x = np.zeros((n_sh, n_sh), dtype=np.float64)
    for n in range(p + 1):
        sl = slice(n * n, (n + 1) ** 2)
        norm_n = (2 * n + 1) / (4.0 * math.pi)
        w_z2y[sl, sl] = norm_n * ((s_y[:, sl].T * ww[None, :]) @ s_orig[:, sl])
        w_z2x[sl, sl] = norm_n * ((s_x[:, sl].T * ww[None, :]) @ s_orig[:, sl])

    def _pack(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((n_sh, n_bw), dtype=np.float64)
        for n in range(p + 1):
            s0, w = n * n, 2 * n + 1
            out[s0 : s0 + w, :w] = mat[s0 : s0 + w, s0 : s0 + w]
        return np.ascontiguousarray(out, dtype=np.float64)

    deg_meta = np.empty((n_sh, 2), dtype=np.int32)
    for n in range(p + 1):
        s0, w = n * n, 2 * n + 1
        deg_meta[s0 : s0 + w, 0] = s0
        deg_meta[s0 : s0 + w, 1] = w
    return (
        _pack(w_z2y), _pack(w_z2x), _pack(w_z2y.T), _pack(w_z2x.T),
        np.ascontiguousarray(deg_meta, dtype=np.int32),
    )


@lru_cache(maxsize=128)
def _build_octant_m2m_matrix_cached(order: int, gamma_c_key: float) -> np.ndarray:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix for Laplace/Yukawa."""
    p, gamma_c = int(order), float(gamma_c_key)
    rho0 = 1.0 if gamma_c == 0.0 else min(1.0, 4.0 / max(gamma_c, 1.0))
    n_th = p + 2 if gamma_c == 0.0 else p + 6
    ux, uy, uz, ww = _sphere_gl_grid(n_th, 2 * n_th + 1)

    r_p = _eval_schmidt_solid_harmonics_np(
        p, 0.5 * rho0 * ux + 0.25, 0.5 * rho0 * uy + 0.25, 0.5 * rho0 * uz + 0.25,
        2.0 * gamma_c,
    )
    s_c = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    s_c_norm2 = np.sum((s_c * s_c) * ww[:, None], axis=0)
    fn_rho = (
        _eval_reduced_bessel_i_np(p, np.array([gamma_c * rho0], dtype=np.float64))[0]
        if gamma_c > 0.0
        else np.ones(p + 1, dtype=np.float64)
    )
    scale_c = np.empty((p + 1) ** 2, dtype=np.float64)
    for n in range(p + 1):
        sl = slice(n * n, (n + 1) ** 2)
        scale_c[sl] = 1.0 / (s_c_norm2[sl] * fn_rho[n] * (rho0**n))
    t_mat = ((r_p.T * ww[None, :]) @ s_c) * scale_c[None, :]
    if gamma_c == 0.0:
        for n_p in range(p + 1):
            t_mat[n_p * n_p : (n_p + 1) ** 2, (n_p + 1) ** 2 :] = 0.0
    t_mat = np.ascontiguousarray(t_mat, dtype=np.float64)
    t_mat.setflags(write=False)
    return t_mat


def _yukawa_split_gl(
    n1: int, n2: int, t_split: float, t_max: float, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build two-panel Gauss--Legendre radial Yukawa rule."""
    x1, w1 = roots_legendre(n1)
    x2, w2 = roots_legendre(n2)
    h2 = 0.5 * (t_max - t_split)
    t_nodes = np.concatenate(
        [0.5 * t_split * (x1 + 1.0), h2 * x2 + 0.5 * (t_max + t_split)]
    )
    w_nodes = np.concatenate([0.5 * t_split * w1, h2 * w2])
    s_nodes = t_nodes + gamma
    k_tan = np.sqrt(np.maximum(t_nodes * (t_nodes + 2.0 * gamma), 0.0))
    return (
        np.ascontiguousarray(s_nodes, dtype=np.float64),
        np.ascontiguousarray(k_tan, dtype=np.float64),
        np.ascontiguousarray(w_nodes, dtype=np.float64),
    )


def _build_yukawa_radial_rule(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute verified radial quadrature ``(s_nodes, k_tan, weights)``."""
    gamma = float(kappa_b)
    rmax = 4.0 * math.sqrt(2.0)
    bdy_z = np.concatenate(
        [
            np.ones(36), np.linspace(1.0, 4.0, 20), np.full(24, 4.0),
            np.linspace(1.0, 4.0, 20),
        ]
    )
    bdy_rho = np.concatenate(
        [
            np.linspace(0.0, rmax, 36), np.full(20, rmax),
            np.linspace(0.0, rmax, 24), np.zeros(20),
        ]
    )
    bdy_r = np.sqrt(bdy_z * bdy_z + bdy_rho * bdy_rho)
    exact = np.exp(-gamma * bdy_r) / bdy_r
    t_max = math.log(12.0 / tol) + 3.0
    t_split = min(0.5 * t_max, max(1.0, 4.0 / max(gamma, 1.0)))

    for n_tot in range(10, 128, 2):
        n1 = max(4, n_tot // 3)
        s_nodes, k_tan, w_nodes = _yukawa_split_gl(
            n1, n_tot - n1, t_split, t_max, gamma
        )
        approx = (
            np.exp(-bdy_z[:, None] * s_nodes[None, :])
            * j0(bdy_rho[:, None] * k_tan[None, :])
        ) @ w_nodes
        if (
            float(np.max(np.abs(approx - exact) / np.maximum(exact, 1e-300)))
            < 0.5 * tol
        ):
            return s_nodes, k_tan, w_nodes
    return _yukawa_split_gl(48, 80, t_split, t_max, gamma)


def _pick_azimuthal_rings_yukawa(
    s_nodes: np.ndarray,
    k_tan: np.ndarray,
    weights: np.ndarray,
    tol: float,
    kappa_b: float,
    rho_max: float,
) -> np.ndarray:
    """Select minimal half-circle trapezoidal ring counts ``H_k`` for Yukawa."""
    gamma = float(kappa_b)
    n_lam = int(s_nodes.size)
    rgrid = np.linspace(0.2, rho_max, 28)
    r3 = np.sqrt(1.0 + rgrid * rgrid)
    inv_exact = r3 * np.exp(gamma * r3)
    hs = np.empty(n_lam, dtype=np.int32)
    thresh = 0.25 * tol / math.sqrt(max(n_lam, 1))
    for i in range(n_lam):
        pref = 2.0 * float(weights[i]) * math.exp(-float(s_nodes[i]))
        kk = float(k_tan[i])
        chosen = 96
        for h_val in range(1, 140):
            if (
                pref * float(np.max(np.abs(jv(2 * h_val, kk * rgrid)) * inv_exact))
                < thresh
            ):
                chosen = h_val
                break
        hs[i] = chosen
    return np.maximum.accumulate(hs)


@dataclass(frozen=True)
class _M2L3DOperators:
    """Cached 3D 6-cone exponential M2L operator tables for ``(order, kb, tol)``."""

    order: int
    n_sh: int
    n_ch: int
    n_ch_re: int
    n_ch_im: int
    n_lam: int
    k_rad_even: int
    k_rad_odd: int
    rad_even_val: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_val: np.ndarray
    rad_odd_col: np.ndarray
    rad_e2l_val: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray
    ch_is_imag: np.ndarray
    mode_counts: tuple[int, int, int]
    ring_of_mode: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_re: tuple[np.ndarray, ...]
    shift_im: tuple[np.ndarray, ...]
    w_z2y: np.ndarray
    w_z2x: np.ndarray
    w_y2z: np.ndarray
    w_x2z: np.ndarray
    deg_meta: np.ndarray


@lru_cache(maxsize=64)
def _build_m2l_3d_ops_cached(
    order: int, gamma_key: float, tol_key: float
) -> _M2L3DOperators:
    """Build and cache pure-NumPy 3D 6-cone plane-wave M2E/E2E/E2L operators."""
    p, gamma, tol = int(order), float(gamma_key), float(tol_key)
    n_sh, n_ch = (p + 1) ** 2, 2 * p + 1

    if gamma == 0.0:
        exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1e-12)))
        lam_t, w_t, hz_t, hy_t, hx_t = _LAPLACE_GGQ_TABLES[exp_k]
        s_nodes = np.asarray(lam_t, dtype=np.float64)
        k_tan = s_nodes.copy()
        weights = np.asarray(w_t, dtype=np.float64)
        h_by_ax = tuple(np.asarray(h, dtype=np.int32) for h in (hz_t, hy_t, hx_t))
    else:
        s_nodes, k_tan, weights = _build_yukawa_radial_rule(tol, gamma)
        h_by_ax = tuple(
            _pick_azimuthal_rings_yukawa(s_nodes, k_tan, weights, tol, gamma, rmax)
            for rmax in (4.0 * math.sqrt(2.0), math.sqrt(20.0), 2.0 * math.sqrt(2.0))
        )

    n_lam = int(s_nodes.size)
    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=np.float64)
    for k in range(p + 1):
        p_prev2 = np.zeros(n_lam, dtype=np.float64)
        p_prev1 = np.power(k_tan, k)
        c_tbl[k, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 1)) * p_prev1
        if k + 1 <= p:
            p_cur = s_nodes * p_prev1
            c_tbl[k + 1, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 2)) * p_cur
            p_prev2, p_prev1 = p_prev1, p_cur
            for n in range(k + 2, p + 1):
                c2 = (
                    float(n + k - 1)
                    * (gamma * gamma)
                    / float((2 * n - 1) * (2 * n - 3))
                )
                p_cur = (s_nodes * p_prev1 - c2 * p_prev2) / float(n - k)
                c_tbl[n, k, :] = (
                    math.exp(0.5 * (math.lgamma(n - k + 1) - math.lgamma(n + k + 1)))
                    * p_cur
                )
                p_prev2, p_prev1 = p_prev1, p_cur

    k_rad_even, k_rad_odd = (p // 2) + 1, max(1, (p + 1) // 2)
    rad_even_val = np.zeros((n_ch, n_lam, k_rad_even), dtype=np.float64)
    rad_even_col = np.zeros((n_ch, k_rad_even), dtype=np.int32)
    rad_odd_val = np.zeros((n_ch, n_lam, k_rad_odd), dtype=np.float64)
    rad_odd_col = np.zeros((n_ch, k_rad_odd), dtype=np.int32)
    rad_e2l_val = np.zeros((n_sh, n_lam), dtype=np.float64)
    sh_to_ch = np.zeros(n_sh, dtype=np.int32)
    sh_z_par = np.zeros(n_sh, dtype=np.float64)

    raw_specs = [((c + 1) // 2, (c > 0) and ((c & 1) == 0)) for c in range(n_ch)]
    even_specs = [s for s in raw_specs if (s[0] & 1) == 0]
    odd_specs = [s for s in raw_specs if (s[0] & 1) == 1]
    n_ch_re, n_ch_im = len(even_specs), len(odd_specs)
    ch_specs = even_specs + odd_specs

    for ch, (k, is_sin) in enumerate(ch_specs):
        sgn = (
            (-1.0 if ((k // 2) & 1) else 1.0)
            if (k & 1) == 0
            else (1.0 if (((k - 1) // 2) & 1) else -1.0)
        )
        pref = (1.0 if k == 0 else math.sqrt(2.0)) * sgn
        ie = io = 0
        for n in range(k, p + 1):
            sh_idx = (
                n * n if k == 0 else (n * n + 2 * k if is_sin else n * n + 2 * k - 1)
            )
            val_vec = pref * c_tbl[n, k, :]
            if ((n - k) & 1) == 0:
                rad_even_val[ch, :, ie], rad_even_col[ch, ie] = val_vec, sh_idx
                ie += 1
            else:
                rad_odd_val[ch, :, io], rad_odd_col[ch, io] = val_vec, sh_idx
                io += 1
            rad_e2l_val[sh_idx, :] = (-1.0 if (n & 1) else 1.0) * val_vec
            sh_to_ch[sh_idx] = ch
            sh_z_par[sh_idx] = -1.0 if ((n - k) & 1) else 1.0

    ch_is_imag = np.zeros(n_ch, dtype=np.int32)
    ch_is_imag[n_ch_re:] = 1

    mode_counts: list[int] = []
    ring_of_mode: list[np.ndarray] = []
    ring_starts: list[np.ndarray] = []
    s_mode: list[np.ndarray] = []
    k_u: list[np.ndarray] = []
    k_v: list[np.ndarray] = []
    az_m2e_re: list[np.ndarray] = []
    az_m2e_im: list[np.ndarray] = []
    az_e2l: list[np.ndarray] = []
    for ax in range(3):
        hs = h_by_ax[ax]
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(hs, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)
        ring_starts.append(np.ascontiguousarray(starts, dtype=np.int32))
        rm = np.empty(n_exp, dtype=np.int32)
        sm, ku_a, kv_a, al_a, wm_a = (
            np.empty(n_exp, dtype=np.float64) for _ in range(5)
        )
        for j in range(n_lam):
            p0, p1, hj = int(starts[j]), int(starts[j + 1]), int(hs[j])
            angs = math.pi * (np.arange(hj, dtype=np.float64) + 0.5) / hj
            rm[p0:p1], sm[p0:p1], al_a[p0:p1] = j, s_nodes[j], angs
            ku_a[p0:p1] = k_tan[j] * np.cos(angs)
            kv_a[p0:p1] = k_tan[j] * np.sin(angs)
            wm_a[p0:p1] = weights[j] / float(hj)
        ring_of_mode.append(rm)
        s_mode.append(sm)
        k_u.append(ku_a)
        k_v.append(kv_a)
        trig = [
            np.sin(k * al_a) if is_sin else np.cos(k * al_a)
            for k, is_sin in ch_specs
        ]
        az_m2e_re.append(np.ascontiguousarray(np.column_stack(trig[:n_ch_re])))
        az_m2e_im.append(np.ascontiguousarray(np.column_stack(trig[n_ch_re:])))
        a_adj = np.column_stack([
            ((-1.0 if (k & 1) else 1.0) * wm_a) * t
            for (k, _), t in zip(ch_specs, trig, strict=True)
        ])
        az_e2l.append(np.ascontiguousarray(a_adj, dtype=np.float64))

    cone_offsets, _, _ = _canonical_list2_cone_tables()
    shift_re_l: list[np.ndarray] = []
    shift_im_l: list[np.ndarray] = []
    for cid in range(6):
        ax = _CONE_AXIS[cid]
        offs = cone_offsets[cid].astype(np.float64)
        decay = np.exp(-offs[:, 2:3] * s_mode[ax][None, :])
        phase = offs[:, 0:1] * k_u[ax][None, :] + offs[:, 1:2] * k_v[ax][None, :]
        shift_re_l.append(np.ascontiguousarray(decay * np.cos(phase)))
        shift_im_l.append(np.ascontiguousarray(decay * np.sin(phase)))

    w_z2y, w_z2x, w_y2z, w_x2z, deg_meta = _build_wigner_axis_rotations_cached(p)
    return _M2L3DOperators(
        order=p, n_sh=n_sh, n_ch=n_ch, n_ch_re=n_ch_re, n_ch_im=n_ch_im, n_lam=n_lam,
        k_rad_even=k_rad_even, k_rad_odd=k_rad_odd,
        rad_even_val=np.ascontiguousarray(rad_even_val),
        rad_even_col=np.ascontiguousarray(rad_even_col),
        rad_odd_val=np.ascontiguousarray(rad_odd_val),
        rad_odd_col=np.ascontiguousarray(rad_odd_col),
        rad_e2l_val=np.ascontiguousarray(rad_e2l_val),
        sh_to_ch=np.ascontiguousarray(sh_to_ch),
        sh_z_par=np.ascontiguousarray(sh_z_par),
        ch_is_imag=np.ascontiguousarray(ch_is_imag),
        mode_counts=(mode_counts[0], mode_counts[1], mode_counts[2]),
        ring_of_mode=(ring_of_mode[0], ring_of_mode[1], ring_of_mode[2]),
        ring_starts=(ring_starts[0], ring_starts[1], ring_starts[2]),
        az_m2e_re=(az_m2e_re[0], az_m2e_re[1], az_m2e_re[2]),
        az_m2e_im=(az_m2e_im[0], az_m2e_im[1], az_m2e_im[2]),
        az_e2l=(az_e2l[0], az_e2l[1], az_e2l[2]), shift_re=tuple(shift_re_l),
        shift_im=tuple(shift_im_l), w_z2y=w_z2y, w_z2x=w_z2x, w_y2z=w_y2z,
        w_x2z=w_x2z, deg_meta=deg_meta,
    )


@lru_cache(maxsize=32)
def _lap2d_order_vectors(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached 1D order vectors ``(inv_k, k_rev, alt_l, inv_k_alt)``."""
    ks = np.arange(1, int(order) + 1, dtype=np.float64)
    alt_l = np.ascontiguousarray(
        np.where((np.arange(1, int(order) + 1) & 1) == 1, 1.0, -1.0),
        dtype=np.float64,
    )
    return (
        np.ascontiguousarray(1.0 / ks, dtype=np.float64),
        np.ascontiguousarray(ks[::-1], dtype=np.float64), alt_l,
        np.ascontiguousarray(alt_l / ks, dtype=np.float64),
    )


@lru_cache(maxsize=32)
def _lap2d_m2m_l2l_tables_cached(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached 4-quadrant 2D Laplace scaled-Cauchy M2M & L2L matrices."""
    p1 = int(order) + 1
    bn = _pascal_table(p1)
    rpow = 0.5 ** np.arange(p1, dtype=np.float64)
    m2m_r, m2m_i, l2l_r, l2l_i = (
        np.zeros((4, p1, p1), dtype=np.float64) for _ in range(4)
    )
    for q in range(4):
        zp = complex(
            0.5 if (q & 1) else -0.5, 0.5 if (q & 2) else -0.5
        ) ** np.arange(p1)
        tm = np.zeros((p1, p1), dtype=np.complex128)
        tm[0, 0] = 1.0
        for k in range(1, p1):
            ms = np.arange(1, k + 1)
            tm[k, 0] = -zp[k] / float(k)
            tm[k, 1 : k + 1] = bn[k - 1, ms - 1] * rpow[ms] * zp[k - ms]
        tl = np.zeros((p1, p1), dtype=np.complex128)
        for ell in range(p1):
            ks = np.arange(ell, p1)
            tl[ell, ell:] = rpow[ell] * bn[ks, ell] * zp[ks - ell]
        m2m_r[q], m2m_i[q], l2l_r[q], l2l_i[q] = tm.real, tm.imag, tl.real, tl.imag
    return m2m_r, m2m_i, l2l_r, l2l_i


@lru_cache(maxsize=32)
def _lap2d_m2l_tables_cached(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Build cached 49-slot 2D Laplace scaled-Cauchy List-2 M2L matrices."""
    p = int(order)
    p1 = p + 1
    bn = _pascal_table(2 * p + 2)
    m2l_r = np.zeros((49, p1, p1), dtype=np.float64)
    m2l_i = np.zeros((49, p1, p1), dtype=np.float64)
    ms = np.arange(1, p1)
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            if abs(ix) <= 1 and abs(iy) <= 1:
                continue
            slot = (ix + 3) * 7 + (iy + 3)
            up = (0.5 / complex(float(ix), float(iy))) ** np.arange(2 * p + 1)
            tm = np.zeros((p1, p1), dtype=np.complex128)
            tm[0, 0], tm[0, 1:] = (
                math.log(math.hypot(float(ix), float(iy))),
                up[1:p1],
            )
            for ell in range(1, p1):
                neg = -1.0 if (ell & 1) else 1.0
                tm[ell, 0] = (-neg / float(ell)) * up[ell]
                tm[ell, 1:] = neg * bn[ms + ell - 1, ell] * up[ms + ell]
            m2l_r[slot], m2l_i[slot] = tm.real, tm.imag
    return m2l_r, m2l_i


@lru_cache(maxsize=64)
def _bessel2d_m2m_l2l_tables_cached(
    is_helm: bool,
    order: int,
    k_re: float,
    k_im: float,
    sp: float,
    sc: float,
    h_child: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached 4-quadrant 2D Bessel/Hankel M2M & L2L translation matrices."""
    p = int(order)
    n_m, dn_max = 2 * p + 1, 2 * p
    ns = np.arange(-p, p + 1, dtype=np.int32)
    ns_dn = np.arange(-dn_max, dn_max + 1, dtype=np.int32)
    z = (complex(k_re, k_im) if is_helm else float(k_re)) * (
        math.sqrt(2.0) * 0.5 * float(h_child)
    )
    reg_vals = (jv(ns_dn, z) if is_helm else iv(np.abs(ns_dn), z)) / (
        sp ** np.abs(ns_dn)
    )
    dnm, dml, abs_n = (
        ns[:, None] - ns[None, :], ns[None, :] - ns[:, None], np.abs(ns),
    )
    m2m_rad = (
        ((sc / sp) ** abs_n[None, :])
        * (sp ** (abs_n[None, :] + np.abs(dnm) - abs_n[:, None]))
        * reg_vals[dnm + dn_max]
    )
    l2l_rad = (
        ((sc / sp) ** abs_n[:, None])
        * (sp ** (abs_n[:, None] + np.abs(dml) - abs_n[None, :]))
        * reg_vals[dml + dn_max]
    )
    m2m_r, m2m_i, l2l_r, l2l_i = (
        np.empty((4, n_m, n_m), dtype=np.float64) for _ in range(4)
    )
    for q in range(4):
        phi = math.atan2(1.0 if (q & 2) else -1.0, 1.0 if (q & 1) else -1.0)
        tm, tl = m2m_rad * np.exp(-1j * dnm * phi), l2l_rad * np.exp(1j * dml * phi)
        m2m_r[q], m2m_i[q], l2l_r[q], l2l_i[q] = (
            np.real(tm), np.imag(tm), np.real(tl), np.imag(tl),
        )
    return tuple(
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (m2m_r, m2m_i, l2l_r, l2l_i)
    )  # type: ignore[return-value]


@lru_cache(maxsize=64)
def _bessel2d_m2l_tables_cached(
    is_helm: bool, order: int, k_re: float, k_im: float, sl: float, h_lv: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached 49-slot 2D Bessel/Hankel M2L translation matrices."""
    p = int(order)
    n_m, dn_max = 2 * p + 1, 2 * p
    ns = np.arange(-p, p + 1, dtype=np.int32)
    ns_dn = np.arange(-dn_max, dn_max + 1, dtype=np.int32)
    lsgn = (
        np.ones(n_m, dtype=np.float64)
        if is_helm
        else np.where((np.abs(ns) & 1) == 1, -1.0, 1.0)
    )
    dnl, abs_n = ns[None, :] - ns[:, None], np.abs(ns)
    pow_sl = lsgn[:, None] * (sl ** (abs_n[:, None] + abs_n[None, :] - np.abs(dnl)))
    m2l_r = np.zeros((49, n_m, n_m), dtype=np.float64)
    m2l_i = np.zeros((49, n_m, n_m), dtype=np.float64)
    k_val = complex(k_re, k_im) if is_helm else float(k_re)
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            if abs(ix) <= 1 and abs(iy) <= 1:
                continue
            slot = (ix + 3) * 7 + (iy + 3)
            dx, dy = float(ix) * float(h_lv), float(iy) * float(h_lv)
            z = k_val * math.hypot(dx, dy)
            sing = (hankel1(ns_dn, z) if is_helm else kv(np.abs(ns_dn), z)) * (
                sl ** np.abs(ns_dn)
            )
            tmat = (
                pow_sl * sing[dnl + dn_max] * np.exp(1j * dnl * math.atan2(dy, dx))
            )
            m2l_r[slot], m2l_i[slot] = np.real(tmat), np.imag(tmat)
    return (
        np.ascontiguousarray(m2l_r, dtype=np.float64),
        np.ascontiguousarray(m2l_i, dtype=np.float64),
    )
