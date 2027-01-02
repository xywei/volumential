# SPDX-License-Identifier: MIT
"""Pure-NumPy/SciPy 2D and 3D FMM operator tables (GGQ, Wigner, M2M, M2L)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.special import hankel1, iv, j0, jv, kv, roots_legendre

from volumential.fmm.adaptive_native_fmm.types import _CONE_AXIS
from volumential.fmm.taylor_m2l.operators import (
    _PRECOMPUTED_LAPLACE_GGQ as _LAPLACE_GGQ_TABLES,
)
from volumential.kernels.special_functions import (
    eval_reduced_bessel_i_3d as _eval_reduced_bessel_i_np,
    eval_reduced_bessel_j_3d as _eval_reduced_bessel_j_3d_np,
    eval_schmidt_solid_harmonics as _eval_schmidt_solid_harmonics_np,
)
from volumential.tree.geometry import (
    canonical_list2_cone_tables_3d as _canonical_list2_cone_tables,
)


def _c64(a: Any) -> np.ndarray:
    """Return a C-contiguous ``float64`` array."""
    return np.ascontiguousarray(a, dtype=np.float64)


def _ro64(a: Any) -> np.ndarray:
    """Return a read-only C-contiguous ``float64`` array."""
    out = _c64(a)
    out.setflags(write=False)
    return out


def _sphere_gl_grid(
    n_th: int, n_ph: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unit-sphere Gauss--Legendre--trapezoidal nodes and weights."""
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    s_th = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
    uu, ss, pp = np.repeat(u_gl, n_ph), np.repeat(s_th, n_ph), np.tile(ph, n_th)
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
    s0_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    sy_sh = _eval_schmidt_solid_harmonics_np(p, uz, ux, uy, 0.0)
    sx_sh = _eval_schmidt_solid_harmonics_np(p, uy, uz, ux, 0.0)
    w_z2y, w_z2x = np.zeros((n_sh, n_sh)), np.zeros((n_sh, n_sh))
    deg_meta = np.empty((n_sh, 2), dtype=np.int32)
    for n in range(p + 1):
        s0, w = n * n, 2 * n + 1
        sl, fac = slice(s0, s0 + w), (2 * n + 1) / (4.0 * math.pi)
        w_z2y[sl, sl] = fac * ((sy_sh[:, sl].T * ww[None, :]) @ s0_sh[:, sl])
        w_z2x[sl, sl] = fac * ((sx_sh[:, sl].T * ww[None, :]) @ s0_sh[:, sl])
        deg_meta[sl, 0], deg_meta[sl, 1] = s0, w

    def _pack(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((n_sh, n_bw), dtype=np.float64)
        for n in range(p + 1):
            s0, w = n * n, 2 * n + 1
            out[s0 : s0 + w, :w] = mat[s0 : s0 + w, s0 : s0 + w]
        return _c64(out)

    return (
        _pack(w_z2y), _pack(w_z2x), _pack(w_z2y.T), _pack(w_z2x.T),
        np.ascontiguousarray(deg_meta, dtype=np.int32),
    )


def _octant_m2m_core(
    p: int, *, is_helm: bool, param: complex, rho0: float, n_th: int
) -> np.ndarray:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix."""
    ux, uy, uz, ww = _sphere_gl_grid(n_th, 2 * n_th + 1)
    px, py, pz = (
        0.5 * rho0 * ux + 0.25, 0.5 * rho0 * uy + 0.25, 0.5 * rho0 * uz + 0.25
    )
    s_c = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    s_norm = np.sum((s_c * s_c) * ww[:, None], axis=0)
    if is_helm:
        r_p = _eval_schmidt_solid_harmonics_np(p, px, py, pz, 0.0).astype(
            np.complex128
        )
        fn_p = _eval_reduced_bessel_j_3d_np(
            p, (2.0 * param) * np.sqrt(px * px + py * py + pz * pz)
        )
        for n in range(p + 1):
            r_p[:, n * n : (n + 1) ** 2] *= fn_p[:, n : n + 1]
        fn_r = _eval_reduced_bessel_j_3d_np(p, np.array([param * rho0]))[0]
        dt: Any = np.complex128
    else:
        gam = float(param.real)
        r_p = _eval_schmidt_solid_harmonics_np(p, px, py, pz, 2.0 * gam)
        fn_r = (
            _eval_reduced_bessel_i_np(p, np.array([gam * rho0]))[0]
            if gam > 0.0
            else np.ones(p + 1)
        )
        dt = np.float64
    sc = np.empty((p + 1) ** 2, dtype=dt)
    for n in range(p + 1):
        sl = slice(n * n, (n + 1) ** 2)
        sc[sl] = 1.0 / (s_norm[sl] * fn_r[n] * (rho0**n))
    t_mat = ((r_p.T * ww[None, :]) @ s_c) * sc[None, :]
    if not is_helm and float(param.real) == 0.0:
        for n_p in range(p + 1):
            t_mat[n_p * n_p : (n_p + 1) ** 2, (n_p + 1) ** 2 :] = 0.0
    return t_mat


@lru_cache(maxsize=128)
def _build_octant_m2m_matrix_cached(order: int, gamma_c_key: float) -> np.ndarray:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix (Laplace/Yukawa)."""
    p, gam = int(order), float(gamma_c_key)
    rho0 = 1.0 if gam == 0.0 else min(1.0, 4.0 / max(gam, 1.0))
    return _ro64(
        _octant_m2m_core(
            p, is_helm=False, param=gam, rho0=rho0, n_th=p + (2 if gam == 0.0 else 6)
        )
    )


@lru_cache(maxsize=128)
def _build_octant_m2m_helm3d_cached(
    order: int, kh_re_key: float, kh_im_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix (3D Helmholtz)."""
    p, kh = int(order), complex(float(kh_re_key), float(kh_im_key))
    ak = abs(kh)
    rho0 = 1.0 if ak == 0.0 else min(1.0, 2.5 / max(ak, 1.0))
    tm = _octant_m2m_core(
        p, is_helm=True, param=kh, rho0=rho0, n_th=p + 6 + math.ceil(0.5 * ak)
    )
    return _ro64(np.real(tm)), _ro64(np.imag(tm))


def _bdy_box_samples(
    n1: int, n2: int, n3: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return boundary ``(z, rho, r)`` samples on the List-2 cone cylinder."""
    rm = 4.0 * math.sqrt(2.0)
    bz = np.concatenate([
        np.ones(n1), np.linspace(1.0, 4.0, n2), np.full(n3, 4.0),
        np.linspace(1.0, 4.0, n2),
    ])
    br = np.concatenate([
        np.linspace(0.0, rm, n1), np.full(n2, rm),
        np.linspace(0.0, rm, n3), np.zeros(n2),
    ])
    return bz, br, np.sqrt(bz * bz + br * br)


def _yukawa_split_gl(
    n1: int, n2: int, t_split: float, t_max: float, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build two-panel Gauss--Legendre radial Yukawa rule."""
    x1, w1 = roots_legendre(n1)
    x2, w2 = roots_legendre(n2)
    h2 = 0.5 * (t_max - t_split)
    ts = np.concatenate(
        [0.5 * t_split * (x1 + 1.0), h2 * x2 + 0.5 * (t_max + t_split)]
    )
    ws = np.concatenate([0.5 * t_split * w1, h2 * w2])
    kt = np.sqrt(np.maximum(ts * (ts + 2.0 * gamma), 0.0))
    return _c64(ts + gamma), _c64(kt), _c64(ws)


def _build_yukawa_radial_rule(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute verified radial quadrature ``(s_nodes, k_tan, weights)``."""
    gam = float(kappa_b)
    bz, br, bdy_r = _bdy_box_samples(36, 20, 24)
    exact = np.exp(-gam * bdy_r) / bdy_r
    t_max = math.log(12.0 / tol) + 3.0
    t_sp = min(0.5 * t_max, max(1.0, 4.0 / max(gam, 1.0)))
    for n_tot in range(10, 128, 2):
        n1 = max(4, n_tot // 3)
        sn, kt, wn = _yukawa_split_gl(n1, n_tot - n1, t_sp, t_max, gam)
        app = (
            np.exp(-bz[:, None] * sn[None, :]) * j0(br[:, None] * kt[None, :])
        ) @ wn
        err = float(np.max(np.abs(app - exact) / np.maximum(exact, 1e-300)))
        if err < 0.5 * tol:
            return sn, kt, wn
    return _yukawa_split_gl(48, 80, t_sp, t_max, gam)


def _build_helm3d_radial_rule(
    tol: float, kh: complex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build verified Sommerfeld contour ``(s_nodes, k_tan, weights)``."""
    rm = 4.0 * math.sqrt(2.0)
    bz, br, bdy_r = _bdy_box_samples(24, 14, 16)
    exact = np.exp(1j * kh * bdy_r) / bdy_r
    denom = np.maximum(np.abs(exact), 1.0e-300)
    kr, ki = float(kh.real), float(kh.imag)
    exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1.0e-12)))

    def _c128(*arrs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(np.ascontiguousarray(a, dtype=np.complex128) for a in arrs)  # type: ignore[return-value]

    def _err(sa: np.ndarray, la: np.ndarray, wa: np.ndarray) -> float:
        app = (
            np.exp(-bz[:, None] * sa[None, :]) * jv(0, br[:, None] * la[None, :])
        ) @ wa
        return float(np.max(np.abs(app - exact) / denom))

    t_max = math.log(12.0 / tol) + 4.0
    if ki <= 0.25 * abs(kr) and ki * rm <= 3.0:
        lt, wt, _, _, _ = _LAPLACE_GGQ_TABLES[exp_k]
        s_ev, w_ev = np.asarray(lt, np.complex128), np.asarray(wt, np.complex128)
        l_ev = np.sqrt(s_ev * s_ev + kh * kh)
        n0 = max(8, math.ceil(2.0 * abs(kh) * rm / math.pi - math.log10(tol) * 1.1))
        for extra in (0, 8, 20):
            ug, wg = roots_legendre(n0 + extra)
            u = 0.5 * (ug + 1.0)
            sa = np.concatenate([-1j * kh * u, s_ev])
            la = np.concatenate([kh * np.sqrt(1.0 - u * u), l_ev])
            wa = np.concatenate([1j * kh * (0.5 * wg), w_ev])
            if _err(sa, la, wa) < 0.75 * tol:
                return _c128(sa, la, wa)
        ed = np.linspace(0.0, t_max, max(2, math.ceil(t_max / 5.0)) + 1)
        xg, wg = roots_legendre(20)
        s2 = np.concatenate([
            0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in itertools.pairwise(ed)
        ]).astype(np.complex128)
        w2 = np.concatenate([
            0.5 * (b - a) * wg for a, b in itertools.pairwise(ed)
        ]).astype(np.complex128)
        ug, wgp = roots_legendre(n0 + 24)
        u = 0.5 * (ug + 1.0)
        return _c128(
            np.concatenate([-1j * kh * u, s2]),
            np.concatenate([kh * np.sqrt(1.0 - u * u), np.sqrt(s2 * s2 + kh * kh)]),
            np.concatenate([1j * kh * (0.5 * wgp), w2]),
        )

    for n_per in (16, 24, 36):
        um = math.sqrt(min(2.0, t_max))
        xg, wg = roots_legendre(n_per)
        u0 = 0.5 * um * (xg + 1.0)
        tl, wl = [u0 * u0], [u0 * um * wg]
        if t_max > um * um:
            n_pan = max(2, math.ceil((t_max - um * um) / 4.5)) + 1
            for a, b in itertools.pairwise(np.linspace(um * um, t_max, n_pan)):
                tl.append(0.5 * (b - a) * xg + 0.5 * (b + a))
                wl.append(0.5 * (b - a) * wg)
        ta, wa0 = np.concatenate(tl), np.concatenate(wl)
        al = ki + ta
        sa = al - 1j * (kr * ki) / al
        la = np.sqrt(np.maximum(ta * (ta + 2.0 * ki) * (1.0 + (kr / al) ** 2), 0.0))
        wa = (1.0 + 1j * (kr * ki) / (al * al)) * wa0
        if _err(sa, la.astype(np.complex128), wa) < 0.75 * tol or n_per == 36:
            return _c128(sa, la, wa)
    raise RuntimeError("unreachable")


def _pick_azimuthal_rings(
    s_nodes: np.ndarray, k_tan: np.ndarray, weights: np.ndarray, tol: float,
    decay: float, rho_max: float, *, is_helm: bool,
) -> np.ndarray:
    """Select minimal half-circle trapezoidal ring counts ``H_j``."""
    n_lam = int(s_nodes.size)
    rg = np.linspace(0.2, rho_max, 24 if is_helm else 28)
    r3 = np.sqrt(1.0 + rg * rg)
    inv_ex = r3 * np.exp(decay * r3)
    hs = np.empty(n_lam, dtype=np.int32)
    thr = 0.25 * tol / math.sqrt(max(n_lam, 1))
    for i in range(n_lam):
        kk = k_tan[i]
        fac = 2.0 * abs(weights[i]) * math.exp(-float(np.real(s_nodes[i])))
        h0 = max(2, math.ceil(0.5 * abs(kk) * rho_max) + 1) if is_helm else 1
        ch = 96
        for h_v in range(h0, 140):
            if fac * float(np.max(np.abs(jv(2 * h_v, kk * rg)) * inv_ex)) < thr:
                ch = h_v
                break
        hs[i] = ch
    return hs if is_helm else np.maximum.accumulate(hs)


@dataclass(frozen=True)
class _M2L3DBase:
    """Shared fields for real and complex 3D 6-cone M2L operator tables."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    k_rad_even: int
    k_rad_odd: int
    rad_even_col: np.ndarray
    rad_odd_col: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray
    mode_counts: tuple[int, int, int]
    ring_of_mode: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts: tuple[np.ndarray, np.ndarray, np.ndarray]
    w_z2y: np.ndarray
    w_z2x: np.ndarray
    w_y2z: np.ndarray
    w_x2z: np.ndarray
    deg_meta: np.ndarray


@dataclass(frozen=True)
class _M2L3DOperators(_M2L3DBase):
    """Cached real 3D 6-cone exponential M2L operator tables."""

    n_ch_re: int
    n_ch_im: int
    rad_even_val: np.ndarray
    rad_odd_val: np.ndarray
    rad_e2l_val: np.ndarray
    ch_is_imag: np.ndarray
    az_m2e_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_re: tuple[np.ndarray, ...]
    shift_im: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _M2L3DHelmOperators(_M2L3DBase):
    """Cached complex 3D 6-cone Helmholtz M2L operator tables."""

    n_ch_even: int
    n_ch_odd: int
    rad_even_re: np.ndarray
    rad_even_im: np.ndarray
    rad_odd_re: np.ndarray
    rad_odd_im: np.ndarray
    rad_e2l_re: np.ndarray
    rad_e2l_im: np.ndarray
    az_even: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_odd: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_w_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_w_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_pos_re: tuple[np.ndarray, ...]
    shift_pos_im: tuple[np.ndarray, ...]
    shift_neg_re: tuple[np.ndarray, ...]
    shift_neg_im: tuple[np.ndarray, ...]


def _build_m2l_common(
    p: int, s_nodes: np.ndarray, k_tan: np.ndarray, weights: np.ndarray,
    h_by_ax: tuple[np.ndarray, ...], param2: Any, *, is_helm: bool,
) -> dict[str, Any]:
    """Assemble shared radial, azimuthal, and shift tables for 3D 6-cone M2L."""
    n_sh, n_ch, n_lam = (p + 1) ** 2, 2 * p + 1, int(s_nodes.size)
    dt: Any = np.complex128 if is_helm else np.float64
    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=dt)
    for k in range(p + 1):
        p1_v = np.power(k_tan, k)
        c_tbl[k, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 1)) * p1_v
        if k + 1 <= p:
            p_c = s_nodes * p1_v
            c_tbl[k + 1, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 2)) * p_c
            p2_v, p1_v = p1_v, p_c
            for n in range(k + 2, p + 1):
                c2 = float(n + k - 1) * param2 / float((2 * n - 1) * (2 * n - 3))
                p_c = (s_nodes * p1_v - c2 * p2_v) / float(n - k)
                lg = 0.5 * (math.lgamma(n - k + 1) - math.lgamma(n + k + 1))
                c_tbl[n, k, :] = math.exp(lg) * p_c
                p2_v, p1_v = p1_v, p_c

    k_ev, k_od = (p // 2) + 1, max(1, (p + 1) // 2)
    rad_ev = np.zeros((n_ch, n_lam, k_ev), dtype=dt)
    rad_ec = np.zeros((n_ch, k_ev), dtype=np.int32)
    rad_od = np.zeros((n_ch, n_lam, k_od), dtype=dt)
    rad_oc = np.zeros((n_ch, k_od), dtype=np.int32)
    rad_e2l = np.zeros((n_sh, n_lam), dtype=dt)
    sh_to_ch, sh_z_par = np.zeros(n_sh, np.int32), np.zeros(n_sh)
    raw = [((c + 1) // 2, c > 0 and (c & 1) == 0) for c in range(n_ch)]
    ev_sp = [s for s in raw if (s[0] & 1) == 0]
    od_sp = [s for s in raw if (s[0] & 1) == 1]
    n_ev, n_od, ch_specs = len(ev_sp), len(od_sp), ev_sp + od_sp
    for ch, (k, is_sin) in enumerate(ch_specs):
        sgn: Any = (
            ((-1j) ** k) if is_helm else (
                (-1.0 if ((k // 2) & 1) else 1.0)
                if (k & 1) == 0
                else (1.0 if (((k - 1) // 2) & 1) else -1.0)
            )
        )
        pref = (1.0 if k == 0 else math.sqrt(2.0)) * sgn
        ie = io = 0
        for n in range(k, p + 1):
            sh_i = n * n if k == 0 else (n * n + 2 * k - (0 if is_sin else 1))
            val = pref * c_tbl[n, k, :]
            if ((n - k) & 1) == 0:
                rad_ev[ch, :, ie], rad_ec[ch, ie] = val, sh_i
                ie += 1
            else:
                rad_od[ch, :, io], rad_oc[ch, io] = val, sh_i
                io += 1
            rad_e2l[sh_i, :] = (-1.0 if (n & 1) else 1.0) * val
            sh_to_ch[sh_i], sh_z_par[sh_i] = ch, -1.0 if ((n - k) & 1) else 1.0

    mc, rm_l, rs_l, sm_l, ku_l, kv_l, aev_l, aod_l, aw_l = ([] for _ in range(9))
    for ax in range(3):
        hs = h_by_ax[ax]
        st = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(hs, out=st[1:])
        n_exp = int(st[-1])
        mc.append(n_exp)
        rs_l.append(np.ascontiguousarray(st, dtype=np.int32))
        rm, al = np.empty(n_exp, np.int32), np.empty(n_exp)
        sm, ku, kv_a, wm = (np.empty(n_exp, dtype=dt) for _ in range(4))
        w_div = 2.0 if is_helm else 1.0
        for j in range(n_lam):
            p0, p1, hj = int(st[j]), int(st[j + 1]), int(hs[j])
            angs = math.pi * (np.arange(hj, dtype=np.float64) + 0.5) / hj
            rm[p0:p1], sm[p0:p1], al[p0:p1] = j, s_nodes[j], angs
            ku[p0:p1], kv_a[p0:p1] = k_tan[j] * np.cos(angs), k_tan[j] * np.sin(angs)
            wm[p0:p1] = weights[j] / float(w_div * hj)
        rm_l.append(rm)
        sm_l.append(sm)
        ku_l.append(ku)
        kv_l.append(kv_a)
        trig = [np.sin(k * al) if s else np.cos(k * al) for k, s in ch_specs]
        aev_l.append(_c64(np.column_stack(trig[:n_ev])))
        aod_l.append(_c64(np.column_stack(trig[n_ev:])))
        aw_l.append(
            wm if is_helm else _c64(np.column_stack([
                ((-1.0 if (k & 1) else 1.0) * wm) * t
                for (k, _), t in zip(ch_specs, trig, strict=True)
            ]))
        )

    cone_offs, _, _ = _canonical_list2_cone_tables()
    w_z2y, w_z2x, w_y2z, w_x2z, deg_meta = _build_wigner_axis_rotations_cached(p)
    return {
        "base": {
            "order": p, "n_sh": n_sh, "n_ch": n_ch, "n_lam": n_lam,
            "k_rad_even": k_ev, "k_rad_odd": k_od,
            "rad_even_col": np.ascontiguousarray(rad_ec),
            "rad_odd_col": np.ascontiguousarray(rad_oc),
            "sh_to_ch": np.ascontiguousarray(sh_to_ch),
            "sh_z_par": _c64(sh_z_par), "mode_counts": tuple(mc),
            "ring_of_mode": tuple(rm_l), "ring_starts": tuple(rs_l),
            "w_z2y": w_z2y, "w_z2x": w_z2x, "w_y2z": w_y2z, "w_x2z": w_x2z,
            "deg_meta": deg_meta,
        },
        "n_ev": n_ev, "n_od": n_od, "rad_ev": rad_ev, "rad_od": rad_od,
        "rad_e2l": rad_e2l, "aev": tuple(aev_l), "aod": tuple(aod_l),
        "aw": tuple(aw_l), "sm": sm_l, "ku": ku_l, "kv": kv_l, "offs": cone_offs,
    }


@lru_cache(maxsize=64)
def _build_m2l_3d_ops_cached(
    order: int, gamma_key: float, tol_key: float
) -> _M2L3DOperators:
    """Build and cache pure-NumPy 3D 6-cone plane-wave M2E/E2E/E2L operators."""
    p, gam, tol = int(order), float(gamma_key), float(tol_key)
    if gam == 0.0:
        exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1e-12)))
        lt, wt, hz, hy, hx = _LAPLACE_GGQ_TABLES[exp_k]
        sn, wn = _c64(lt), _c64(wt)
        kt = sn.copy()
        h_ax = tuple(np.asarray(h, dtype=np.int32) for h in (hz, hy, hx))
    else:
        sn, kt, wn = _build_yukawa_radial_rule(tol, gam)
        h_ax = tuple(
            _pick_azimuthal_rings(sn, kt, wn, tol, gam, rm, is_helm=False)
            for rm in (4.0 * math.sqrt(2.0), math.sqrt(20.0), 2.0 * math.sqrt(2.0))
        )
    d = _build_m2l_common(p, sn, kt, wn, h_ax, gam * gam, is_helm=False)
    ch_im = np.zeros(d["base"]["n_ch"], dtype=np.int32)
    ch_im[d["n_ev"] :] = 1
    sr, si = [], []
    for cid in range(6):
        ax, offs = _CONE_AXIS[cid], d["offs"][cid].astype(np.float64)
        dec = np.exp(-offs[:, 2:3] * d["sm"][ax][None, :])
        ph = (
            offs[:, 0:1] * d["ku"][ax][None, :]
            + offs[:, 1:2] * d["kv"][ax][None, :]
        )
        sr.append(_c64(dec * np.cos(ph)))
        si.append(_c64(dec * np.sin(ph)))
    return _M2L3DOperators(
        **d["base"], n_ch_re=d["n_ev"], n_ch_im=d["n_od"],
        rad_even_val=_c64(d["rad_ev"]), rad_odd_val=_c64(d["rad_od"]),
        rad_e2l_val=_c64(d["rad_e2l"]), ch_is_imag=ch_im,
        az_m2e_re=d["aev"], az_m2e_im=d["aod"], az_e2l=d["aw"],
        shift_re=tuple(sr), shift_im=tuple(si),
    )


@lru_cache(maxsize=64)
def _build_m2l_3d_helm_ops_cached(
    order: int, kh_re_key: float, kh_im_key: float, tol_key: float
) -> _M2L3DHelmOperators:
    """Build and cache complex 3D Helmholtz 6-cone plane-wave M2L operators."""
    p, tol = int(order), float(tol_key)
    kh = complex(float(kh_re_key), float(kh_im_key))
    sn, kt, wn = _build_helm3d_radial_rule(tol, kh)
    h_ax = tuple(
        _pick_azimuthal_rings(sn, kt, wn, tol, float(kh.imag), rm, is_helm=True)
        for rm in (4.0 * math.sqrt(2.0), math.sqrt(20.0), 2.0 * math.sqrt(2.0))
    )
    d = _build_m2l_common(p, sn, kt, wn, h_ax, -kh * kh, is_helm=True)
    sp_r, sp_i, sn_r, sn_i = [], [], [], []
    for cid in range(6):
        ax, offs = _CONE_AXIS[cid], d["offs"][cid].astype(np.float64)
        dec = np.exp(-offs[:, 2:3] * d["sm"][ax][None, :])
        ph = (
            offs[:, 0:1] * d["ku"][ax][None, :]
            + offs[:, 1:2] * d["kv"][ax][None, :]
        )
        sp, sm_ = dec * np.exp(1j * ph), dec * np.exp(-1j * ph)
        sp_r.append(_c64(np.real(sp)))
        sp_i.append(_c64(np.imag(sp)))
        sn_r.append(_c64(np.real(sm_)))
        sn_i.append(_c64(np.imag(sm_)))
    return _M2L3DHelmOperators(
        **d["base"], n_ch_even=d["n_ev"], n_ch_odd=d["n_od"],
        rad_even_re=_c64(np.real(d["rad_ev"])),
        rad_even_im=_c64(np.imag(d["rad_ev"])),
        rad_odd_re=_c64(np.real(d["rad_od"])),
        rad_odd_im=_c64(np.imag(d["rad_od"])),
        rad_e2l_re=_c64(np.real(d["rad_e2l"])),
        rad_e2l_im=_c64(np.imag(d["rad_e2l"])),
        az_even=d["aev"], az_odd=d["aod"],
        az_w_re=tuple(_c64(np.real(w)) for w in d["aw"]),
        az_w_im=tuple(_c64(np.imag(w)) for w in d["aw"]),
        shift_pos_re=tuple(sp_r), shift_pos_im=tuple(sp_i),
        shift_neg_re=tuple(sn_r), shift_neg_im=tuple(sn_i),
    )


@lru_cache(maxsize=32)
def _lap2d_m2m_l2l_tables_cached(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached 4-quadrant 2D Laplace scaled-Cauchy M2M & L2L matrices."""
    p1 = int(order) + 1
    bn, rpow = _pascal_table(p1), 0.5 ** np.arange(p1, dtype=np.float64)
    m2m_r, m2m_i, l2l_r, l2l_i = (np.zeros((4, p1, p1)) for _ in range(4))
    for q in range(4):
        z0 = complex(0.5 if (q & 1) else -0.5, 0.5 if (q & 2) else -0.5)
        zp = z0 ** np.arange(p1)
        tm, tl = (np.zeros((p1, p1), np.complex128) for _ in range(2))
        tm[0, 0] = 1.0
        for k in range(1, p1):
            ms = np.arange(1, k + 1)
            tm[k, 0] = -zp[k] / float(k)
            tm[k, 1 : k + 1] = bn[k - 1, ms - 1] * rpow[ms] * zp[k - ms]
        for ell in range(p1):
            ks = np.arange(ell, p1)
            tl[ell, ell:] = rpow[ell] * bn[ks, ell] * zp[ks - ell]
        m2m_r[q], m2m_i[q], l2l_r[q], l2l_i[q] = tm.real, tm.imag, tl.real, tl.imag
    return m2m_r, m2m_i, l2l_r, l2l_i


@lru_cache(maxsize=32)
def _lap2d_m2l_tables_cached(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Build cached 49-slot 2D Laplace scaled-Cauchy List-2 M2L matrices."""
    p = int(order)
    p1, bn, ms = p + 1, _pascal_table(2 * p + 2), np.arange(1, p + 1)
    m2l_r, m2l_i = np.zeros((49, p1, p1)), np.zeros((49, p1, p1))
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            if abs(ix) <= 1 and abs(iy) <= 1:
                continue
            slot = (ix + 3) * 7 + (iy + 3)
            up = (0.5 / complex(float(ix), float(iy))) ** np.arange(2 * p + 1)
            tm = np.zeros((p1, p1), dtype=np.complex128)
            tm[0, 0] = math.log(math.hypot(float(ix), float(iy)))
            tm[0, 1:] = up[1:p1]
            for ell in range(1, p1):
                neg = -1.0 if (ell & 1) else 1.0
                tm[ell, 0] = (-neg / float(ell)) * up[ell]
                tm[ell, 1:] = neg * bn[ms + ell - 1, ell] * up[ms + ell]
            m2l_r[slot], m2l_i[slot] = tm.real, tm.imag
    return m2l_r, m2l_i


@lru_cache(maxsize=64)
def _bessel2d_m2m_l2l_tables_cached(
    is_helm: bool, order: int, k_re: float, k_im: float,
    sp: float, sc: float, h_child: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached 4-quadrant 2D Bessel/Hankel M2M & L2L translation matrices."""
    p = int(order)
    n_m, dn = 2 * p + 1, 2 * p
    ns = np.arange(-p, p + 1, dtype=np.int32)
    nsd = np.arange(-dn, dn + 1, dtype=np.int32)
    z = (complex(k_re, k_im) if is_helm else float(k_re)) * (
        math.sqrt(2.0) * 0.5 * float(h_child)
    )
    reg = (jv(nsd, z) if is_helm else iv(np.abs(nsd), z)) / (sp ** np.abs(nsd))
    dnm, dml, an = ns[:, None] - ns[None, :], ns[None, :] - ns[:, None], np.abs(ns)
    m2m_rad = (
        ((sc / sp) ** an[None, :])
        * (sp ** (an[None, :] + np.abs(dnm) - an[:, None]))
        * reg[dnm + dn]
    )
    l2l_rad = (
        ((sc / sp) ** an[:, None])
        * (sp ** (an[:, None] + np.abs(dml) - an[None, :]))
        * reg[dml + dn]
    )
    m2m_r, m2m_i, l2l_r, l2l_i = (np.empty((4, n_m, n_m)) for _ in range(4))
    for q in range(4):
        phi = math.atan2(1.0 if (q & 2) else -1.0, 1.0 if (q & 1) else -1.0)
        tm, tl = m2m_rad * np.exp(-1j * dnm * phi), l2l_rad * np.exp(1j * dml * phi)
        m2m_r[q], m2m_i[q] = np.real(tm), np.imag(tm)
        l2l_r[q], l2l_i[q] = np.real(tl), np.imag(tl)
    return _c64(m2m_r), _c64(m2m_i), _c64(l2l_r), _c64(l2l_i)


@lru_cache(maxsize=64)
def _bessel2d_m2l_tables_cached(
    is_helm: bool, order: int, k_re: float, k_im: float, sl: float, h_lv: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached 49-slot 2D Bessel/Hankel M2L translation matrices."""
    p = int(order)
    n_m, dn = 2 * p + 1, 2 * p
    ns = np.arange(-p, p + 1, dtype=np.int32)
    nsd = np.arange(-dn, dn + 1, dtype=np.int32)
    lsgn = np.ones(n_m) if is_helm else np.where((np.abs(ns) & 1) == 1, -1.0, 1.0)
    dnl, an = ns[None, :] - ns[:, None], np.abs(ns)
    pow_sl = lsgn[:, None] * (sl ** (an[:, None] + an[None, :] - np.abs(dnl)))
    m2l_r, m2l_i = np.zeros((49, n_m, n_m)), np.zeros((49, n_m, n_m))
    kv_c = complex(k_re, k_im) if is_helm else float(k_re)
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            if abs(ix) <= 1 and abs(iy) <= 1:
                continue
            slot = (ix + 3) * 7 + (iy + 3)
            dx, dy = float(ix) * float(h_lv), float(iy) * float(h_lv)
            z = kv_c * math.hypot(dx, dy)
            sing = (hankel1(nsd, z) if is_helm else kv(np.abs(nsd), z)) * (
                sl ** np.abs(nsd)
            )
            tm = pow_sl * sing[dnl + dn] * np.exp(1j * dnl * math.atan2(dy, dx))
            m2l_r[slot], m2l_i[slot] = np.real(tm), np.imag(tm)
    return _c64(m2l_r), _c64(m2l_i)
