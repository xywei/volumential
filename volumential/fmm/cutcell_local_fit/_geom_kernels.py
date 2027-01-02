# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
# pyright: reportArgumentType=false, reportReturnType=false
"""Compiled OpenMP Loopty kernels for cut-cell surface geometry and BIE."""

from __future__ import annotations

import math
import os
import threading
from functools import lru_cache
from typing import Any

import loopty
import numpy as np
from loopty import Arr, Const, Fin, Int, Schedule, dims, kernel

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._cutcell_core.basis import (
    _CUBE_FACE_FRAMES,
    _compile_stage_bundle,
    _f64,
    _i64,
)


local_scratch: Any = getattr(loopty, "local_scratch", None)
_UNIT_ROUNDING: float = 2.0**-53
_INV_4PI: float = 1.0 / (4.0 * math.pi)
_STAR_MAX_EXP_FAST, _MAX_PANEL_P, _MAX_FOURIER_MODES = 15, 24, 64

(
    _n_pts, _n_modes, _n_terms, _n_pan, _n_p, _n_p2, _n_q, _n_work,
    _n_pairs, _n_tgt, _n_sinh, _n_up, _n_up2, _n_row_out,
) = dims(
    "n_pts n_modes n_terms n_pan n_p n_p2 n_q n_work n_pairs n_tgt n_sinh "
    "n_up n_up2 n_row_out"
)
_D_I1 = np.zeros(1, np.int64)
_D_F1 = np.zeros(1, np.float64)
_D_F3 = np.zeros(3, np.float64)
_D_F1X3 = np.zeros((1, 3), np.float64)
_D_I1X3 = np.zeros((1, 3), np.int64)
_D_F3X3 = np.zeros((3, 3), np.float64)
_D_F6X3X3 = np.zeros((6, 3, 3), np.float64)


@kernel(non_polyhedral=True)
def _fourier_jet_pt(
    u: np.float64, v: np.float64,
    mode_m: Arr[Fin[_n_modes], np.int64], mode_n: Arr[Fin[_n_modes], np.int64],
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],
    center: Arr[Fin[3], np.float64], need_second: Int,
    jet_out: Arr[Fin[6], Fin[3], np.float64],
):
    """Evaluate Fourier surface jet at one ``(u, v)`` point into ``jet_out``."""
    n_rows = 6 if need_second != 0 else 3
    for r_i in range(n_rows):
        for ax in range(3):
            jet_out[r_i, ax] = 0.0
    for idx in Fin[_n_modes]:
        mf, nf = float(mode_m[idx]), float(mode_n[idx])
        cm, sm = math.cos(u * mf), math.sin(u * mf)
        cn, sn = math.cos(v * nf), math.sin(v * nf)
        for ax in range(3):
            a_c, b_c = mode_a[idx, ax], mode_b[idx, ax]
            g_c, d_c = mode_g[idx, ax], mode_d[idx, ax]
            p_val, q_val = a_c * cm + g_c * sm, b_c * cm + d_c * sm
            pu, qu = mf * (g_c * cm - a_c * sm), mf * (d_c * cm - b_c * sm)
            val = p_val * cn + q_val * sn
            jet_out[0, ax] += val
            jet_out[1, ax] += pu * cn + qu * sn
            jet_out[2, ax] += nf * (q_val * cn - p_val * sn)
            if need_second != 0:
                jet_out[3, ax] -= (mf * mf) * val
                jet_out[4, ax] += nf * (qu * cn - pu * sn)
                jet_out[5, ax] -= (nf * nf) * val
    for ax in range(3):
        jet_out[0, ax] += center[ax]


@kernel(non_polyhedral=True)
def _star_jet_from_tan_pt(
    ch: Int, a: np.float64, b: np.float64,
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],
    coeffs: Arr[Fin[_n_terms], np.float64],
    linear_map: Arr[Fin[3], Fin[3], np.float64],
    center: Arr[Fin[3], np.float64], max_exp: Int, need_second: Int,
    jet_out: Arr[Fin[6], Fin[3], np.float64],
):
    """Evaluate 6-chart gnomonic star jet from ``a = tan(u), b = tan(v)``."""
    ch_safe = ch if 0 <= ch < 6 else 0
    a1, b1 = 1.0 + a * a, 1.0 + b * b
    qi = 1.0 / math.sqrt(1.0 + a * a + b * b)
    q3 = qi * qi * qi
    a2, b2, q5 = 2.0 * a * a1, 2.0 * b * b1, q3 * qi * qi
    w = local_scratch((6, 3), np.float64, init=None)
    pows = local_scratch((3, 16), np.float64, init=None)
    gr = local_scratch((3,), np.float64, init=None)
    hr = local_scratch((3, 3), np.float64, init=None)
    yj = local_scratch((6, 3), np.float64, init=None)
    for ax in range(3):
        e1 = cube_frames[ch_safe, ax, 0]
        e2 = cube_frames[ch_safe, ax, 1]
        e3 = cube_frames[ch_safe, ax, 2]
        pv = a * e1 + b * e2 + e3
        wa, wb = e1 * qi - (a * q3) * pv, e2 * qi - (b * q3) * pv
        w[0, ax] = pv * qi
        w[1, ax] = wa * a1
        w[2, ax] = wb * b1
        if need_second != 0:
            waa = (-2.0 * a * q3) * e1 - q3 * pv + (3.0 * a * a * q5) * pv
            wbb = (-2.0 * b * q3) * e2 - q3 * pv + (3.0 * b * b * q5) * pv
            wab = (-b * q3) * e1 - (a * q3) * e2 + (3.0 * a * b * q5) * pv
            w[3, ax] = waa * (a1 * a1) + wa * a2
            w[4, ax] = wab * (a1 * b1)
            w[5, ax] = wbb * (b1 * b1) + wb * b2
        pows[ax, 0] = 1.0
        for pw in range(15):
            if pw < max_exp:
                pows[ax, pw + 1] = pows[ax, pw] * w[0, ax]
        gr[ax] = 0.0
        if need_second != 0:
            for bx in range(3):
                hr[ax, bx] = 0.0
    r_val = 0.0
    for t_idx in Fin[_n_terms]:
        c_val = coeffs[t_idx]
        e0 = exponents[t_idx, 0]
        e1 = exponents[t_idx, 1]
        e2 = exponents[t_idx, 2]
        e0 = e0 if 0 <= e0 <= 15 else 0
        e1 = e1 if 0 <= e1 <= 15 else 0
        e2 = e2 if 0 <= e2 <= 15 else 0
        f00, f01, f02 = pows[0, e0], pows[1, e1], pows[2, e2]
        f10 = float(e0) * pows[0, e0 - 1] if e0 > 0 else 0.0
        f11 = float(e1) * pows[1, e1 - 1] if e1 > 0 else 0.0
        f12 = float(e2) * pows[2, e2 - 1] if e2 > 0 else 0.0
        r_val += c_val * f00 * f01 * f02
        gr[0] += c_val * f10 * f01 * f02
        gr[1] += c_val * f00 * f11 * f02
        gr[2] += c_val * f00 * f01 * f12
        if need_second != 0:
            f20 = float(e0 * (e0 - 1)) * pows[0, e0 - 2] if e0 > 1 else 0.0
            f21 = float(e1 * (e1 - 1)) * pows[1, e1 - 2] if e1 > 1 else 0.0
            f22 = float(e2 * (e2 - 1)) * pows[2, e2 - 2] if e2 > 1 else 0.0
            h01, h02, h12 = (
                c_val * f10 * f11 * f02, c_val * f10 * f01 * f12,
                c_val * f00 * f11 * f12,
            )
            hr[0, 0] += c_val * f20 * f01 * f02
            hr[1, 1] += c_val * f00 * f21 * f02
            hr[2, 2] += c_val * f00 * f01 * f22
            hr[0, 1] += h01
            hr[1, 0] += h01
            hr[0, 2] += h02
            hr[2, 0] += h02
            hr[1, 2] += h12
            hr[2, 1] += h12
    ru = gr[0] * w[1, 0] + gr[1] * w[1, 1] + gr[2] * w[1, 2]
    rv = gr[0] * w[2, 0] + gr[1] * w[2, 1] + gr[2] * w[2, 2]
    for ax in range(3):
        yj[0, ax] = r_val * w[0, ax]
        yj[1, ax] = ru * w[0, ax] + r_val * w[1, ax]
        yj[2, ax] = rv * w[0, ax] + r_val * w[2, ax]
    if need_second != 0:
        q_uu, q_uv, q_vv = 0.0, 0.0, 0.0
        for ax in range(3):
            for bx in range(3):
                q_uu += w[1, ax] * hr[ax, bx] * w[1, bx]
                q_uv += w[1, ax] * hr[ax, bx] * w[2, bx]
                q_vv += w[2, ax] * hr[ax, bx] * w[2, bx]
        ruu = gr[0] * w[3, 0] + gr[1] * w[3, 1] + gr[2] * w[3, 2] + q_uu
        ruv = gr[0] * w[4, 0] + gr[1] * w[4, 1] + gr[2] * w[4, 2] + q_uv
        rvv = gr[0] * w[5, 0] + gr[1] * w[5, 1] + gr[2] * w[5, 2] + q_vv
        for ax in range(3):
            yj[3, ax] = ruu * w[0, ax] + 2.0 * ru * w[1, ax] + r_val * w[3, ax]
            yj[4, ax] = (
                ruv * w[0, ax] + ru * w[2, ax] + rv * w[1, ax] + r_val * w[4, ax]
            )
            yj[5, ax] = rvv * w[0, ax] + 2.0 * rv * w[2, ax] + r_val * w[5, ax]
    n_rows = 6 if need_second != 0 else 3
    for r_i in range(n_rows):
        for ax in range(3):
            jet_out[r_i, ax] = (
                yj[r_i, 0] * linear_map[ax, 0]
                + yj[r_i, 1] * linear_map[ax, 1]
                + yj[r_i, 2] * linear_map[ax, 2]
            )
    for ax in range(3):
        jet_out[0, ax] += center[ax]


@kernel(non_polyhedral=True)
def _pos_rounding_slack_pt(d2: np.float64, eta_x: np.float64) -> np.float64:
    """Return float64 rounding acceptance slack for squared distance ``d2``."""
    s = math.sqrt(max(d2, 0.0)) * (1.0 + 4.0 * _UNIT_ROUNDING) + eta_x
    sp = s + eta_x
    return 2.02 * (
        2.0 * eta_x * s + eta_x * eta_x + 6.0 * _UNIT_ROUNDING * sp * sp
    )


@kernel(non_polyhedral=True)
def _dl_kernel_nrm_pt(
    dx: np.float64, dy: np.float64, dz: np.float64,
    nx: np.float64, ny: np.float64, nz: np.float64, w: np.float64,
) -> np.float64:
    """Return weighted double-layer kernel ``K(x, y) * w`` from ``r = x - y``."""
    r2 = max(dx * dx + dy * dy + dz * dz, 1.0e-300)
    return (dx * nx + dy * ny + dz * nz) * (_INV_4PI / (r2 * math.sqrt(r2))) * w


@kernel(non_polyhedral=True)
def _dl_kernel_times_area_pt(
    tx: np.float64, ty: np.float64, tz: np.float64,
    jet_buf: Arr[Fin[6], Fin[3], np.float64], orient_sign: np.float64,
) -> np.float64:
    """Return ``K(x, y) * dS`` using ``normal * area == orient * (X_u x X_v)``."""
    ux, uy, uz = jet_buf[1, 0], jet_buf[1, 1], jet_buf[1, 2]
    vx, vy, vz = jet_buf[2, 0], jet_buf[2, 1], jet_buf[2, 2]
    return _dl_kernel_nrm_pt(
        tx - jet_buf[0, 0], ty - jet_buf[0, 1], tz - jet_buf[0, 2],
        orient_sign * (uy * vz - uz * vy), orient_sign * (uz * vx - ux * vz),
        orient_sign * (ux * vy - uy * vx), 1.0,
    )


@kernel(non_polyhedral=True)
def _newton_dir_pt(
    px: np.float64, py: np.float64, pz: np.float64,
    jet_cur: Arr[Fin[6], Fin[3], np.float64], abs_eig_flag: Int,
    out_dir: Arr[Fin[4], np.float64],
):
    """Compute Newton or abs-eigenvalue step ``[du, dv, step_sz, t_step]``."""
    rx, ry, rz = px - jet_cur[0, 0], py - jet_cur[0, 1], pz - jet_cur[0, 2]
    xux, xuy, xuz = jet_cur[1, 0], jet_cur[1, 1], jet_cur[1, 2]
    xvx, xvy, xvz = jet_cur[2, 0], jet_cur[2, 1], jet_cur[2, 2]
    g1, g2 = rx * xux + ry * xuy + rz * xuz, rx * xvx + ry * xvy + rz * xvz
    e11 = xux * xux + xuy * xuy + xuz * xuz
    e12 = xux * xvx + xuy * xvy + xuz * xvz
    e22 = xvx * xvx + xvy * xvy + xvz * xvz
    a11 = e11 - (rx * jet_cur[3, 0] + ry * jet_cur[3, 1] + rz * jet_cur[3, 2])
    a12 = e12 - (rx * jet_cur[4, 0] + ry * jet_cur[4, 1] + rz * jet_cur[4, 2])
    a22 = e22 - (rx * jet_cur[5, 0] + ry * jet_cur[5, 1] + rz * jet_cur[5, 2])
    det, det_e = a11 * a22 - a12 * a12, max(e11 * e22 - e12 * e12, 1.0e-300)
    du_v, dv_v = 0.0, 0.0
    if abs_eig_flag == 0:
        if a11 > 0.0 and det > 1.0e-3 * det_e:
            du_v, dv_v = (a22 * g1 - a12 * g2) / det, (a11 * g2 - a12 * g1) / det
        else:
            du_v = (e22 * g1 - e12 * g2) / det_e
            dv_v = (e11 * g2 - e12 * g1) / det_e
    else:
        e11_s = max(e11, 1.0e-300)
        l1 = math.sqrt(e11_s)
        l2 = e12 / l1
        l3 = math.sqrt(max(e22 - l2 * l2, 1.0e-300))
        b11, b12 = a11 / e11_s, (a12 / l1 - (a11 / e11_s) * l2) / l3
        b22 = (a22 - 2.0 * l2 * a12 / l1 + l2 * l2 * b11) / (l3 * l3)
        th = 0.5 * math.atan2(2.0 * b12, b11 - b22)
        cq, sq = math.cos(th), math.sin(th)
        la = b11 * cq * cq + 2.0 * b12 * cq * sq + b22 * sq * sq
        lb = b11 * sq * sq - 2.0 * b12 * cq * sq + b22 * cq * cq
        y1, y2 = g1 / l1, (g2 - l2 * (g1 / l1)) / l3
        z1 = (cq * y1 + sq * y2) / max(abs(la), 1.0e-9)
        z2 = (cq * y2 - sq * y1) / max(abs(lb), 1.0e-9)
        dv_v = (sq * z1 + cq * z2) / l3
        du_v = ((cq * z1 - sq * z2) - l2 * dv_v) / l1
    step_sz = math.sqrt(max(du_v * du_v * e11 + dv_v * dv_v * e22, 0.0))
    t_step = 1.0
    if abs_eig_flag != 0:
        d_max = max(abs(du_v), abs(dv_v))
        t_step = min(1.0, 0.4 / max(d_max, 1.0e-300))
    out_dir[0] = du_v
    out_dir[1] = dv_v
    out_dir[2] = step_sz
    out_dir[3] = t_step


@kernel(non_polyhedral=True)
def _gn_project_step_pt(
    tx: np.float64, ty: np.float64, tz: np.float64,
    u0: np.float64, u1: np.float64, v0: np.float64, v1: np.float64,
    jet_loc: Arr[Fin[6], Fin[3], np.float64], uv_buf: Arr[Fin[2], np.float64],
) -> Int:
    """Apply one projected Gauss--Newton step; return ``1`` if done."""
    rlx, rly, rlz = jet_loc[0, 0] - tx, jet_loc[0, 1] - ty, jet_loc[0, 2] - tz
    xux, xuy, xuz = jet_loc[1, 0], jet_loc[1, 1], jet_loc[1, 2]
    xvx, xvy, xvz = jet_loc[2, 0], jet_loc[2, 1], jet_loc[2, 2]
    gu, gv = rlx * xux + rly * xuy + rlz * xuz, rlx * xvx + rly * xvy + rlz * xvz
    huu = xux * xux + xuy * xuy + xuz * xuz
    huv = xux * xvx + xuy * xvy + xuz * xvz
    hvv = xvx * xvx + xvy * xvy + xvz * xvz
    det = huu * hvv - huv * huv
    if det <= 1.0e-24:
        return 1
    u_old, v_old = uv_buf[0], uv_buf[1]
    un = min(max(u_old - (hvv * gu - huv * gv) / det, u0), u1)
    vn = min(max(v_old - (huu * gv - huv * gu) / det, v0), v1)
    uv_buf[0] = un
    uv_buf[1] = vn
    return 1 if abs(un - u_old) + abs(vn - v_old) < 1.0e-13 else 0


@kernel(non_polyhedral=True)
def _sinh_scales_pt(
    tx: np.float64, ty: np.float64, tz: np.float64,
    jet_loc: Arr[Fin[6], Fin[3], np.float64],
    scales_out: Arr[Fin[2], np.float64],
):
    """Compute parameter-space sinh clustering scales ``[hu_s, hv_s]``."""
    dx, dy, dz = tx - jet_loc[0, 0], ty - jet_loc[0, 1], tz - jet_loc[0, 2]
    h_d = math.sqrt(dx * dx + dy * dy + dz * dz)
    ux, uy, uz = jet_loc[1, 0], jet_loc[1, 1], jet_loc[1, 2]
    vx, vy, vz = jet_loc[2, 0], jet_loc[2, 1], jet_loc[2, 2]
    nu = max(math.sqrt(ux * ux + uy * uy + uz * uz), 1.0e-12)
    nv = max(math.sqrt(vx * vx + vy * vy + vz * vz), 1.0e-12)
    scales_out[0] = max(h_d / nu, 1.0e-12)
    scales_out[1] = max(h_d / nv, 1.0e-12)


@kernel(non_polyhedral=True)
def _lagrange_1d_row_pt(
    t_val: np.float64,
    g_p: Arr[Fin[_n_p], np.float64], bary_w: Arr[Fin[_n_p], np.float64],
    out_row: Arr[Fin[24], np.float64],
):
    """Evaluate 1D barycentric Lagrange weights at ``t_val`` into ``out_row``."""
    hit_idx, denom = -1, 0.0
    for s in Fin[_n_p]:
        diff = t_val - g_p[s]
        if abs(diff) < 1.0e-15:
            hit_idx = s
        else:
            term = bary_w[s] / diff
            out_row[s] = term
            denom += term
    if hit_idx >= 0:
        for s in Fin[_n_p]:
            out_row[s] = 1.0 if s == hit_idx else 0.0
    else:
        inv_d = 1.0 / denom
        for s in Fin[_n_p]:
            out_row[s] *= inv_d


@kernel(non_polyhedral=True)
def _fill_sinh_1d_pt(
    a_lo: np.float64, b_hi: np.float64, c_mid: np.float64,
    sc: np.float64, sinh_div: np.float64,
    t_01: Arr[Fin[_n_sinh], np.float64], wt_01: Arr[Fin[_n_sinh], np.float64],
    nodes_out: Arr[Fin[512], np.float64], wts_out: Arr[Fin[512], np.float64],
) -> Int:
    """Fill composite 1D sinh nodes on ``[a_lo, b_hi]``; return count or ``-1``."""
    cnt = 0
    for side in range(2):
        sgn = -1.0 if side == 0 else 1.0
        span = (c_mid - a_lo) if side == 0 else (b_hi - c_mid)
        if span <= 1.0e-15:
            continue
        um = math.asinh(span / sc)
        n_sub = max(math.ceil(um / sinh_div), 1)
        if cnt + n_sub * _n_sinh > 512:
            return -1
        du = um / float(n_sub)
        for sub in range(n_sub):
            u_base = float(sub) * du
            for q in Fin[_n_sinh]:
                u_val = u_base + du * t_01[q]
                nodes_out[cnt] = c_mid + sgn * sc * math.sinh(u_val)
                wts_out[cnt] = sc * math.cosh(u_val) * (du * wt_01[q])
                cnt += 1
    return cnt


@kernel(non_polyhedral=True)
def eval_jet_kernel(
    charts: Arr[Fin[_n_pts], np.int64],
    u: Arr[Fin[_n_pts], np.float64], v: Arr[Fin[_n_pts], np.float64],
    mode_m: Arr[Fin[_n_modes], np.int64], mode_n: Arr[Fin[_n_modes], np.int64],
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],
    coeffs: Arr[Fin[_n_terms], np.float64],
    linear_map: Arr[Fin[3], Fin[3], np.float64],
    center: Arr[Fin[3], np.float64], max_exp: Int,
    jet_out: Arr[Fin[_n_pts], Fin[6], Fin[3], np.float64],
    *, is_fourier: Const[bool] = True,
):
    """Evaluate parametric surface jets ``(n_pts, 6, 3)`` in parallel."""
    for i in Fin[_n_pts]:
        jet_loc = local_scratch((6, 3), np.float64, init=None)
        if is_fourier:
            _fourier_jet_pt(
                u[i], v[i], mode_m, mode_n, mode_a, mode_b, mode_g, mode_d,
                center, 1, jet_loc,
            )
        else:
            _star_jet_from_tan_pt(
                charts[i], math.tan(u[i]), math.tan(v[i]), cube_frames,
                exponents, coeffs, linear_map, center, max_exp, 1, jet_loc,
            )
        for r_i in range(6):
            for ax in range(3):
                jet_out[i, r_i, ax] = jet_loc[r_i, ax]


@kernel(non_polyhedral=True)
def newton_foot_kernel(
    pts: Arr[Fin[_n_pts], Fin[3], np.float64],
    charts: Arr[Fin[_n_pts], np.int64],
    u_in: Arr[Fin[_n_pts], np.float64], v_in: Arr[Fin[_n_pts], np.float64],
    mode_m: Arr[Fin[_n_modes], np.int64], mode_n: Arr[Fin[_n_modes], np.int64],
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],
    eta_c0: Arr[Fin[3], np.float64], eta_c1: Arr[Fin[3], np.float64],
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],
    coeffs: Arr[Fin[_n_terms], np.float64],
    linear_map: Arr[Fin[3], Fin[3], np.float64],
    center: Arr[Fin[3], np.float64],
    max_exp: Int, eta_star: np.float64, c_norm: np.float64,
    max_iter: Int, use_slack_flag: Int, abs_eig_flag: Int,
    u_out: Arr[Fin[_n_pts], np.float64], v_out: Arr[Fin[_n_pts], np.float64],
    jet_out: Arr[Fin[_n_pts], Fin[6], Fin[3], np.float64],
    *, is_fourier: Const[bool] = True,
):
    """Run fused rounding-aware Newton / abs-eigenvalue foot search in parallel."""
    for i in Fin[_n_pts]:
        jet_cur = local_scratch((6, 3), np.float64, init=None)
        jet_try = local_scratch((6, 3), np.float64, init=None)
        dir_buf = local_scratch((4,), np.float64, init=None)
        px, py, pz = pts[i, 0], pts[i, 1], pts[i, 2]
        ch_i, u_cur, v_cur = charts[i], u_in[i], v_in[i]
        if is_fourier:
            _fourier_jet_pt(
                u_cur, v_cur, mode_m, mode_n, mode_a, mode_b, mode_g, mode_d,
                center, 1, jet_cur,
            )
        else:
            _star_jet_from_tan_pt(
                ch_i, math.tan(u_cur), math.tan(v_cur), cube_frames, exponents,
                coeffs, linear_map, center, max_exp, 1, jet_cur,
            )
        dx0, dy0, dz0 = px - jet_cur[0, 0], py - jet_cur[0, 1], pz - jet_cur[0, 2]
        d2, it = dx0 * dx0 + dy0 * dy0 + dz0 * dz0, 0
        while it < max_iter:
            _newton_dir_pt(px, py, pz, jet_cur, abs_eig_flag, dir_buf)
            du_v, dv_v = dir_buf[0], dir_buf[1]
            step_sz, t_step = dir_buf[2], dir_buf[3]
            if step_sz < 1.0e-15:
                break
            accepted, eps_cached, ls = 0, -1.0, 0
            while ls < 30:
                tu, tv = u_cur + t_step * du_v, v_cur + t_step * dv_v
                if is_fourier:
                    _fourier_jet_pt(
                        tu, tv, mode_m, mode_n, mode_a, mode_b, mode_g, mode_d,
                        center, 1, jet_try,
                    )
                else:
                    _star_jet_from_tan_pt(
                        ch_i, math.tan(tu), math.tan(tv), cube_frames, exponents,
                        coeffs, linear_map, center, max_exp, 1, jet_try,
                    )
                tdx = px - jet_try[0, 0]
                tdy = py - jet_try[0, 1]
                tdz = pz - jet_try[0, 2]
                q2, ok = tdx * tdx + tdy * tdy + tdz * tdz, 0
                if use_slack_flag != 0:
                    if q2 <= d2:
                        ok = 1
                    else:
                        if eps_cached < 0.0:
                            if is_fourier:
                                u_mx = max(abs(u_cur), abs(v_cur)) + max(
                                    abs(du_v), abs(dv_v)
                                )
                                s0 = eta_c0[0] + eta_c1[0] * u_mx
                                s1 = eta_c0[1] + eta_c1[1] * u_mx
                                s2 = eta_c0[2] + eta_c1[2] * u_mx
                                ef = 1.001 * _UNIT_ROUNDING * math.sqrt(
                                    s0 * s0 + s1 * s1 + s2 * s2
                                )
                                eps_cached = _pos_rounding_slack_pt(d2, ef)
                            else:
                                eps_cached = _pos_rounding_slack_pt(d2, eta_star)
                        x0, x1, x2 = jet_try[0, 0], jet_try[0, 1], jet_try[0, 2]
                        lo_eta = _UNIT_ROUNDING * (
                            8.0 * math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
                            - 7.0 * c_norm
                        )
                        if (
                            lo_eta > 0.0
                            and q2 <= d2 + _pos_rounding_slack_pt(d2, lo_eta)
                        ) or q2 <= d2 + eps_cached:
                            ok = 1
                elif q2 <= d2 * (1.0 + 1.0e-13) + 1.0e-31:
                    ok = 1
                if ok != 0:
                    accepted, u_cur, v_cur, d2 = 1, tu, tv, q2
                    for r_i in range(6):
                        for ax in range(3):
                            jet_cur[r_i, ax] = jet_try[r_i, ax]
                    break
                t_step *= 0.5
                ls += 1
            if accepted == 0 or t_step * step_sz < 3.0e-15:
                break
            it += 1
        u_out[i] = u_cur
        v_out[i] = v_cur
        for r_i in range(6):
            for ax in range(3):
                jet_out[i, r_i, ax] = jet_cur[r_i, ax]


@kernel(non_polyhedral=True)
def self_duffy_kernel(
    charts: Arr[Fin[_n_pan], np.int64],
    boxes: Arr[Fin[_n_pan], Fin[4], np.float64],
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    normals: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    weights: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],
    xi_all: Arr[Fin[_n_p2], Fin[_n_q], np.float64],
    eta_all: Arr[Fin[_n_p2], Fin[_n_q], np.float64],
    ref_w: Arr[Fin[_n_p2], Fin[_n_q], np.float64],
    lu: Arr[Fin[_n_p2], Fin[_n_q], Fin[_n_p], np.float64],
    lv: Arr[Fin[_n_p2], Fin[_n_q], Fin[_n_p], np.float64],
    mode_m: Arr[Fin[_n_modes], np.int64], mode_n: Arr[Fin[_n_modes], np.int64],
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],
    coeffs: Arr[Fin[_n_terms], np.float64],
    linear_map: Arr[Fin[3], Fin[3], np.float64],
    center: Arr[Fin[3], np.float64], max_exp: Int, orient_sign: np.float64,
    corr_out: Arr[Fin[_n_work], Fin[_n_p2], np.float64],
    *, is_fourier: Const[bool] = True,
):
    """Build per-panel Polar-Duffy self-interaction correction rows in parallel."""
    for w_idx in Fin[_n_work]:
        e = w_idx // _n_p2
        i_nd = w_idx - e * _n_p2
        jet_loc = local_scratch((6, 3), np.float64, init=None)
        tx, ty, tz = nodes[e, i_nd, 0], nodes[e, i_nd, 1], nodes[e, i_nd, 2]
        diag_acc = 0.0
        for j in Fin[_n_p2]:
            if j == i_nd:
                corr_out[w_idx, j] = 0.0
            else:
                k_nv = _dl_kernel_nrm_pt(
                    tx - nodes[e, j, 0], ty - nodes[e, j, 1], tz - nodes[e, j, 2],
                    normals[e, j, 0], normals[e, j, 1], normals[e, j, 2],
                    weights[e, j],
                )
                corr_out[w_idx, j] = -k_nv
                diag_acc += k_nv
        corr_out[w_idx, i_nd] = diag_acc
        ch_e = charts[e]
        u0, u1, v0, v1 = boxes[e, 0], boxes[e, 1], boxes[e, 2], boxes[e, 3]
        hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
        um, vm, jac_h, kw_sum = 0.5 * (u0 + u1), 0.5 * (v0 + v1), hu * hv, 0.0
        for q in Fin[_n_q]:
            u_q, v_q = um + hu * xi_all[i_nd, q], vm + hv * eta_all[i_nd, q]
            if is_fourier:
                _fourier_jet_pt(
                    u_q, v_q, mode_m, mode_n, mode_a, mode_b, mode_g, mode_d,
                    center, 0, jet_loc,
                )
            else:
                _star_jet_from_tan_pt(
                    ch_e, math.tan(u_q), math.tan(v_q), cube_frames, exponents,
                    coeffs, linear_map, center, max_exp, 0, jet_loc,
                )
            kw = (
                _dl_kernel_times_area_pt(tx, ty, tz, jet_loc, orient_sign)
                * jac_h * ref_w[i_nd, q]
            )
            kw_sum += kw
            for a_i in Fin[_n_p]:
                lu_kw, base = kw * lu[i_nd, q, a_i], a_i * _n_p
                for b_i in Fin[_n_p]:
                    corr_out[w_idx, base + b_i] += lu_kw * lv[i_nd, q, b_i]
        corr_out[w_idx, i_nd] -= kw_sum


@kernel(non_polyhedral=True)
def near_bie_classify_kernel(
    pair_tgt: Arr[Fin[_n_pairs], np.int64],
    pair_pan: Arr[Fin[_n_pairs], np.int64],
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    side_lengths: Arr[Fin[_n_pan], np.float64],
    far_ratio: np.float64, sinh_ratio: np.float64,
    kind_out: Arr[Fin[_n_pairs], np.int32],
    jmin_out: Arr[Fin[_n_pairs], np.int64],
):
    """Classify off-panel BIE pairs: ``0`` far, ``1`` upsample, ``2`` sinh."""
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        tx, ty, tz = targets[ti, 0], targets[ti, 1], targets[ti, 2]
        r2_min, j_min = 1.0e300, 0
        for j in Fin[_n_p2]:
            dx = tx - nodes[e, j, 0]
            dy = ty - nodes[e, j, 1]
            dz = tz - nodes[e, j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < r2_min:
                r2_min, j_min = r2, j
        d_min, l_e = math.sqrt(r2_min), side_lengths[e]
        jmin_out[k] = j_min
        kind_out[k] = (
            2 if d_min < sinh_ratio * l_e
            else (1 if d_min < far_ratio * l_e else 0)
        )


@kernel(non_polyhedral=True)
def near_bie_upsample_rows_kernel(
    pair_tgt: Arr[Fin[_n_pairs], np.int64],
    pair_pan: Arr[Fin[_n_pairs], np.int64],
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    normals: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    weights: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],
    up_pts: Arr[Fin[_n_pan], Fin[_n_up2], Fin[3], np.float64],
    up_nrms: Arr[Fin[_n_pan], Fin[_n_up2], Fin[3], np.float64],
    up_wts: Arr[Fin[_n_pan], Fin[_n_up2], np.float64],
    lu_1d: Arr[Fin[_n_up], Fin[_n_p], np.float64],
    lv_1d: Arr[Fin[_n_up], Fin[_n_p], np.float64],
    delta_out: Arr[Fin[_n_pairs], Fin[_n_p2], np.float64],
    diag_out: Arr[Fin[_n_pairs], np.float64],
):
    """Build upsampled off-panel BIE correction rows via separable contraction."""
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        tx, ty, tz = targets[ti, 0], targets[ti, 1], targets[ti, 2]
        t_vec = local_scratch((24,), np.float64, init=None)
        for j in Fin[_n_p2]:
            delta_out[k, j] = -_dl_kernel_nrm_pt(
                tx - nodes[e, j, 0], ty - nodes[e, j, 1], tz - nodes[e, j, 2],
                normals[e, j, 0], normals[e, j, 1], normals[e, j, 2],
                weights[e, j],
            )
        for qu in Fin[_n_up]:
            for s in Fin[_n_p]:
                t_vec[s] = 0.0
            q_base = qu * _n_up
            for qv in Fin[_n_up]:
                q = q_base + qv
                kw = _dl_kernel_nrm_pt(
                    tx - up_pts[e, q, 0], ty - up_pts[e, q, 1],
                    tz - up_pts[e, q, 2], up_nrms[e, q, 0], up_nrms[e, q, 1],
                    up_nrms[e, q, 2], up_wts[e, q],
                )
                for s in Fin[_n_p]:
                    t_vec[s] += kw * lv_1d[qv, s]
            for r in Fin[_n_p]:
                lr, r_base = lu_1d[qu, r], r * _n_p
                for s in Fin[_n_p]:
                    delta_out[k, r_base + s] += lr * t_vec[s]
        row_sum = 0.0
        for j in Fin[_n_p2]:
            row_sum += delta_out[k, j]
        diag_out[k] = -row_sum


@kernel(non_polyhedral=True)
def separable_sinh_panel_kernel(
    pair_tgt: Arr[Fin[_n_pairs], np.int64],
    pair_pan: Arr[Fin[_n_pairs], np.int64],
    pair_jmin: Arr[Fin[_n_pairs], np.int64],
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],
    mu_foot: Arr[Fin[_n_tgt], np.float64],
    foot_panel: Arr[Fin[_n_tgt], np.int64],
    foot_u: Arr[Fin[_n_tgt], np.float64],
    foot_v: Arr[Fin[_n_tgt], np.float64],
    charts: Arr[Fin[_n_pan], np.int64],
    boxes: Arr[Fin[_n_pan], Fin[4], np.float64],
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    normals: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],
    weights: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],
    side_lengths: Arr[Fin[_n_pan], np.float64],
    mu_pan: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],
    g_p: Arr[Fin[_n_p], np.float64], bary_w: Arr[Fin[_n_p], np.float64],
    t_01: Arr[Fin[_n_sinh], np.float64], wt_01: Arr[Fin[_n_sinh], np.float64],
    mode_m: Arr[Fin[_n_modes], np.int64], mode_n: Arr[Fin[_n_modes], np.int64],
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],
    coeffs: Arr[Fin[_n_terms], np.float64],
    linear_map: Arr[Fin[3], Fin[3], np.float64],
    center: Arr[Fin[3], np.float64],
    max_exp: Int, orient_sign: np.float64,
    close_ratio: np.float64, sinh_div: np.float64,
    scalar_out: Arr[Fin[_n_pairs], np.float64],
    row_out: Arr[Fin[_n_row_out], Fin[_n_p2], np.float64],
    overflow_out: Arr[Fin[_n_pairs], np.int32],
    *, is_fourier: Const[bool] = True, row_mode: Const[bool] = False,
):
    """Evaluate separable 1D-sinh close DL scalar or off-panel BIE row."""
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        ch_e, tx, ty, tz = charts[e], targets[ti, 0], targets[ti, 1], targets[ti, 2]
        mu0 = 0.0 if row_mode else mu_foot[ti]
        r2_min, j_min, naive_e = 1.0e300, (pair_jmin[k] if row_mode else 0), 0.0
        for j in Fin[_n_p2]:
            dx = tx - nodes[e, j, 0]
            dy = ty - nodes[e, j, 1]
            dz = tz - nodes[e, j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if not row_mode and r2 < r2_min:
                r2_min, j_min = r2, j
            k_nv = _dl_kernel_nrm_pt(
                dx, dy, dz, normals[e, j, 0], normals[e, j, 1],
                normals[e, j, 2], weights[e, j],
            )
            if row_mode:
                row_out[k, j] = -k_nv
            else:
                naive_e += k_nv * (mu_pan[e, j] - mu0)
        if not row_mode and math.sqrt(r2_min) > close_ratio * side_lengths[e]:
            scalar_out[k] = 0.0
            overflow_out[k] = 0
            continue
        u0, u1, v0, v1 = boxes[e, 0], boxes[e, 1], boxes[e, 2], boxes[e, 3]
        jet_loc = local_scratch((6, 3), np.float64, init=None)
        uv_buf = local_scratch((2,), np.float64, init=None)
        sc_buf = local_scratch((2,), np.float64, init=None)
        if not row_mode and e == foot_panel[ti]:
            uv_buf[0] = foot_u[ti]
            uv_buf[1] = foot_v[ti]
        else:
            iu = j_min // _n_p
            iv = j_min - iu * _n_p
            uv_buf[0] = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * g_p[iu]
            uv_buf[1] = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * g_p[iv]
            for _it in range(5):
                if is_fourier:
                    _fourier_jet_pt(
                        uv_buf[0], uv_buf[1], mode_m, mode_n, mode_a, mode_b,
                        mode_g, mode_d, center, 0, jet_loc,
                    )
                else:
                    _star_jet_from_tan_pt(
                        ch_e, math.tan(uv_buf[0]), math.tan(uv_buf[1]),
                        cube_frames, exponents, coeffs, linear_map, center,
                        max_exp, 0, jet_loc,
                    )
                stop_gn = _gn_project_step_pt(
                    tx, ty, tz, u0, u1, v0, v1, jet_loc, uv_buf
                )
                if not row_mode and stop_gn != 0:
                    break
        u_s, v_s = uv_buf[0], uv_buf[1]
        if is_fourier:
            _fourier_jet_pt(
                u_s, v_s, mode_m, mode_n, mode_a, mode_b, mode_g, mode_d,
                center, 0, jet_loc,
            )
        else:
            _star_jet_from_tan_pt(
                ch_e, math.tan(u_s), math.tan(v_s), cube_frames, exponents,
                coeffs, linear_map, center, max_exp, 0, jet_loc,
            )
        _sinh_scales_pt(tx, ty, tz, jet_loc, sc_buf)
        u_nodes = local_scratch((512,), np.float64, init=None)
        u_wts = local_scratch((512,), np.float64, init=None)
        v_nodes = local_scratch((512,), np.float64, init=None)
        v_wts = local_scratch((512,), np.float64, init=None)
        nu = _fill_sinh_1d_pt(
            u0, u1, u_s, sc_buf[0], sinh_div, t_01, wt_01, u_nodes, u_wts
        )
        nv = _fill_sinh_1d_pt(
            v0, v1, v_s, sc_buf[1], sinh_div, t_01, wt_01, v_nodes, v_wts
        )
        if nu < 0 or nv < 0:
            scalar_out[k] = 0.0
            overflow_out[k] = 1
            continue
        if nu == 0 or nv == 0:
            if row_mode:
                rsum0 = 0.0
                for j in Fin[_n_p2]:
                    rsum0 += row_out[k, j]
                scalar_out[k] = -rsum0
            else:
                scalar_out[k] = -naive_e
            overflow_out[k] = 0
            continue
        lv_mat = local_scratch((512, 24), np.float64, init=None)
        lu_row = local_scratch((24,), np.float64, init=None)
        lv_row = local_scratch((24,), np.float64, init=None)
        work_p = local_scratch((24,), np.float64, init=None)
        if is_fourier:
            cn_tab = local_scratch((512, 64), np.float64, init=None)
            sn_tab = local_scratch((512, 64), np.float64, init=None)
            p_tab = local_scratch((64, 3), np.float64, init=None)
            q_tab = local_scratch((64, 3), np.float64, init=None)
            pu_tab = local_scratch((64, 3), np.float64, init=None)
            qu_tab = local_scratch((64, 3), np.float64, init=None)
        else:
            tan_v = local_scratch((512,), np.float64, init=None)
        inv_du, inv_dv = 2.0 / (u1 - u0), 2.0 / (v1 - v0)
        for b in range(nv):
            vb = v_nodes[b]
            _lagrange_1d_row_pt((vb - v0) * inv_dv - 1.0, g_p, bary_w, lv_row)
            for s in Fin[_n_p]:
                lv_mat[b, s] = lv_row[s]
            if is_fourier:
                for idx in Fin[_n_modes]:
                    nf = float(mode_n[idx])
                    cn_tab[b, idx] = math.cos(vb * nf)
                    sn_tab[b, idx] = math.sin(vb * nf)
            else:
                tan_v[b] = math.tan(vb)
        exact_e = 0.0
        for a in range(nu):
            ua, wa = u_nodes[a], u_wts[a]
            _lagrange_1d_row_pt((ua - u0) * inv_du - 1.0, g_p, bary_w, lu_row)
            for s in Fin[_n_p]:
                work_p[s] = 0.0
            if not row_mode:
                for r in Fin[_n_p]:
                    lr, r_base = lu_row[r], r * _n_p
                    for s in Fin[_n_p]:
                        work_p[s] += lr * mu_pan[e, r_base + s]
            tan_ua = 0.0
            if is_fourier:
                for idx in Fin[_n_modes]:
                    mf = float(mode_m[idx])
                    cm, sm = math.cos(ua * mf), math.sin(ua * mf)
                    for ax in range(3):
                        a_c, b_c = mode_a[idx, ax], mode_b[idx, ax]
                        g_c, d_c = mode_g[idx, ax], mode_d[idx, ax]
                        p_tab[idx, ax] = a_c * cm + g_c * sm
                        q_tab[idx, ax] = b_c * cm + d_c * sm
                        pu_tab[idx, ax] = mf * (g_c * cm - a_c * sm)
                        qu_tab[idx, ax] = mf * (d_c * cm - b_c * sm)
            else:
                tan_ua = math.tan(ua)
            for b in range(nv):
                if is_fourier:
                    for r_i in range(3):
                        for ax in range(3):
                            jet_loc[r_i, ax] = 0.0
                    for idx in Fin[_n_modes]:
                        nf = float(mode_n[idx])
                        cn, sn = cn_tab[b, idx], sn_tab[b, idx]
                        for ax in range(3):
                            pv, qv = p_tab[idx, ax], q_tab[idx, ax]
                            jet_loc[0, ax] += pv * cn + qv * sn
                            jet_loc[1, ax] += (
                                pu_tab[idx, ax] * cn + qu_tab[idx, ax] * sn
                            )
                            jet_loc[2, ax] += nf * (qv * cn - pv * sn)
                    for ax in range(3):
                        jet_loc[0, ax] += center[ax]
                else:
                    _star_jet_from_tan_pt(
                        ch_e, tan_ua, tan_v[b], cube_frames, exponents, coeffs,
                        linear_map, center, max_exp, 0, jet_loc,
                    )
                kw = (
                    _dl_kernel_times_area_pt(tx, ty, tz, jet_loc, orient_sign)
                    * (wa * v_wts[b])
                )
                if row_mode:
                    for s in Fin[_n_p]:
                        work_p[s] += kw * lv_mat[b, s]
                else:
                    mu_ab = 0.0
                    for s in Fin[_n_p]:
                        mu_ab += lv_mat[b, s] * work_p[s]
                    exact_e += kw * (mu_ab - mu0)
            if row_mode:
                for r in Fin[_n_p]:
                    lr, r_base = lu_row[r], r * _n_p
                    for s in Fin[_n_p]:
                        row_out[k, r_base + s] += lr * work_p[s]
        if row_mode:
            rsum = 0.0
            for j in Fin[_n_p2]:
                rsum += row_out[k, j]
            scalar_out[k] = -rsum
        else:
            scalar_out[k] = exact_e - naive_e
        overflow_out[k] = 0


def _spec(
    kern: Any, loop_name: str, dyn: int | None = None, **consts: bool
) -> tuple[Any, dict[str, bool], str, int | None]:
    return (kern, consts, loop_name, dyn)


_CUTCELL_GEOM_STAGES: dict[str, tuple[Any, dict[str, bool], str, int | None]] = {
    "eval_jet_fourier": _spec(eval_jet_kernel, "i", is_fourier=True),
    "eval_jet_star": _spec(eval_jet_kernel, "i", is_fourier=False),
    "newton_fourier": _spec(newton_foot_kernel, "i", 64, is_fourier=True),
    "newton_star": _spec(newton_foot_kernel, "i", 64, is_fourier=False),
    "self_duffy_fourier": _spec(self_duffy_kernel, "w_idx", 16, is_fourier=True),
    "self_duffy_star": _spec(self_duffy_kernel, "w_idx", 16, is_fourier=False),
    "near_bie_classify": _spec(near_bie_classify_kernel, "k"),
    "near_bie_upsample_rows": _spec(near_bie_upsample_rows_kernel, "k", 32),
    "eval_dl_close_fourier": _spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=True, row_mode=False
    ),
    "eval_dl_close_star": _spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=False, row_mode=False
    ),
    "near_bie_sinh_fourier": _spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=True, row_mode=True
    ),
    "near_bie_sinh_star": _spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=False, row_mode=True
    ),
}
_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"attempted": False, "stages": None}
_BASE_KEYS = (
    "mode_m", "mode_n", "mode_a", "mode_b", "mode_g", "mode_d",
    "cube_frames", "exponents", "coeffs", "linear_map", "center", "max_exp",
)


def effective_cpu_threads(max_cap: int = 16) -> int:
    """Return active OpenMP thread count from Loopty or ``OMP_NUM_THREADS``."""
    get_nt: Any = getattr(getattr(loopty, "runtime", None), "get_num_threads", None)
    if callable(get_nt):
        try:
            if (nt := int(get_nt())) > 0:
                return min(nt, max_cap)
        except Exception:
            pass
    env_nt = os.environ.get("OMP_NUM_THREADS")
    if env_nt and env_nt.isdigit() and int(env_nt) > 0:
        return min(int(env_nt), max_cap)
    return 1


def cutcell_geom_schedule(stage_name: str) -> Schedule:
    """Return the checked CPU OpenMP :class:`loopty.Schedule` for *stage_name*."""
    kern, const_kw, loop_name, dyn = _CUTCELL_GEOM_STAGES[stage_name]
    spec = kern.specialize(**const_kw) if const_kw else kern
    sched = Schedule(spec, target="c").parallelize_disjoint(loop_name)
    return sched.schedule_dynamic(loop_name, chunk=dyn) if dyn is not None else sched


def _get_compiled_stages() -> dict[str, Any] | None:
    return _compile_stage_bundle(
        _BUNDLE_STATE, _BUNDLE_LOCK, loopty, native_c_available(),
        lambda: {n: cutcell_geom_schedule(n) for n in _CUTCELL_GEOM_STAGES},
        "volumential_cutcell_geom_bie_v3", require_scratch=True,
    )


@lru_cache(maxsize=32)
def _barycentric_weights_1d(nodes_bytes: bytes, n_p: int) -> np.ndarray:
    s = np.frombuffer(nodes_bytes, dtype=np.float64).reshape(n_p)
    w = np.array([1.0 / float(np.prod(s[i] - np.delete(s, i))) for i in range(n_p)])
    w.setflags(write=False)
    return w


def _surface_geom_kwargs(
    surface: Any, *, max_modes: int | None = None
) -> tuple[bool, dict[str, Any]] | None:
    if surface.kind == "fourier":
        if (pack := getattr(surface, "_loopty_fourier_pack", None)) is None:
            modes = surface._active_fourier_modes
            if not modes:
                m_a = n_a = _D_I1
                a_a = b_a = g_a = d_a = _D_F1X3
            else:
                m_a = _i64([it[0] for it in modes])
                n_a = _i64([it[1] for it in modes])
                a_a, b_a, g_a, d_a = (
                    _f64([it[k] for it in modes]) for k in (2, 3, 4, 5)
                )
            p_arr = surface.fourier_coeffs
            act = np.any(p_arr != 0.0, axis=(2, 3))
            mn_s = (
                np.arange(p_arr.shape[0], dtype=np.float64)[:, None]
                + np.arange(p_arr.shape[1], dtype=np.float64)[None, :]
            )[:, :, None]
            z, m_act = np.sum(np.abs(p_arr), axis=2), act[:, :, None]
            a_sum = np.sum(np.where(m_act, z, 0.0), axis=(0, 1))
            b0 = np.sum(np.where(m_act, z * 6.0, 0.0), axis=(0, 1))
            c0 = b0 + float(int(np.sum(act)) + 1) * a_sum + np.abs(surface.center)
            pack = {
                "mode_m": m_a, "mode_n": n_a, "mode_a": a_a, "mode_b": b_a,
                "mode_g": g_a, "mode_d": d_a,
                "eta_c0": _f64(c0),
                "eta_c1": _f64(np.sum(np.where(m_act, z * mn_s, 0.0), axis=(0, 1))),
                "cube_frames": _D_F6X3X3, "exponents": _D_I1X3, "coeffs": _D_F1,
                "linear_map": _D_F3X3, "center": _f64(surface.center),
                "max_exp": 0, "eta_star": 0.0,
            }
            surface._loopty_fourier_pack = pack
        too_many = max_modes is not None and len(pack["mode_m"]) > max_modes
        return None if too_many else (True, pack)
    if surface.kind == "star":
        if not hasattr(surface, "_loopty_star_pack"):
            exp_a = _i64(surface.exponents)
            me = int(exp_a.max()) if exp_a.size else 0
            surface._loopty_star_pack = None if me > _STAR_MAX_EXP_FAST else {
                "mode_m": _D_I1, "mode_n": _D_I1, "mode_a": _D_F1X3,
                "mode_b": _D_F1X3, "mode_g": _D_F1X3, "mode_d": _D_F1X3,
                "eta_c0": _D_F3, "eta_c1": _D_F3,
                "cube_frames": _f64(_CUBE_FACE_FRAMES), "exponents": exp_a,
                "coeffs": _f64(surface.coefficients),
                "linear_map": _f64(surface.linear_map),
                "center": _f64(surface.center), "max_exp": int(me),
                "eta_star": float(surface.position_rounding_bound(0.0)),
            }
        ps = surface._loopty_star_pack
        return None if ps is None else (False, ps)
    return None


def _prep_surf_stage(
    surface: Any, prefix: str, *, full_geom: bool = False,
    max_modes: int | None = None,
) -> tuple[Any, dict[str, Any]] | None:
    if (stages := _get_compiled_stages()) is None:
        return None
    if (packed := _surface_geom_kwargs(surface, max_modes=max_modes)) is None:
        return None
    is_f, geom = packed
    g_kw = geom if full_geom else {k: geom[k] for k in _BASE_KEYS}
    return stages[prefix + ("fourier" if is_f else "star")], g_kw


def _mesh_kw(mesh: Any) -> dict[str, Any]:
    return {
        "charts": _i64(mesh.charts), "boxes": _f64(mesh.boxes),
        "nodes": _f64(mesh.nodes), "normals": _f64(mesh.normals),
        "weights": _f64(mesh.weights),
        "orient_sign": float(mesh.surface.orientation_sign),
    }


def eval_jet_compiled(
    surface: Any, charts: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray | None:
    """Evaluate surface jet via compiled OpenMP Loopty kernel, or ``None``."""
    if len(u) == 0:
        return np.zeros((0, 6, 3))
    if (prep := _prep_surf_stage(surface, "eval_jet_")) is None:
        return None
    jet_out = np.empty((len(u), 6, 3))
    prep[0](charts=_i64(charts), u=_f64(u), v=_f64(v), jet_out=jet_out, **prep[1])
    return jet_out


def newton_batch_compiled(
    surface: Any, points: np.ndarray, charts: np.ndarray,
    u_init: np.ndarray, v_init: np.ndarray, *, max_iter: int = 60,
    use_rounding_slack: bool = True, abs_eigenvalue_step: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Run compiled OpenMP Newton foot search; return ``(u, v, jet)`` or ``None``."""
    if (m := len(points)) == 0:
        return np.zeros(0), np.zeros(0), np.zeros((0, 6, 3))
    if (prep := _prep_surf_stage(surface, "newton_", full_geom=True)) is None:
        return None
    u_out, v_out, jet_out = np.empty(m), np.empty(m), np.empty((m, 6, 3))
    prep[0](
        pts=_f64(points), charts=_i64(charts), u_in=_f64(u_init), v_in=_f64(v_init),
        c_norm=float(np.linalg.norm(surface.center)), max_iter=int(max_iter),
        use_slack_flag=int(bool(use_rounding_slack)),
        abs_eig_flag=int(bool(abs_eigenvalue_step)),
        u_out=u_out, v_out=v_out, jet_out=jet_out, **prep[1],
    )
    return u_out, v_out, jet_out


def build_self_panel_duffy_compiled(
    mesh: Any, xi_all: np.ndarray, eta_all: np.ndarray,
    ref_w: np.ndarray, lu: np.ndarray, lv: np.ndarray,
) -> np.ndarray | None:
    """Build per-panel ``(n_panels, p^2, p^2)`` Duffy correction in OpenMP."""
    n_pan, p2 = mesh.n_panels, mesh.order * mesh.order
    if n_pan == 0:
        return np.zeros((0, p2, p2))
    if (prep := _prep_surf_stage(mesh.surface, "self_duffy_")) is None:
        return None
    corr_flat = np.empty((n_pan * p2, p2))
    prep[0](
        **_mesh_kw(mesh), xi_all=_f64(xi_all), eta_all=_f64(eta_all),
        ref_w=_f64(ref_w), lu=_f64(lu), lv=_f64(lv), corr_out=corr_flat, **prep[1],
    )
    return corr_flat.reshape(n_pan, p2, p2)


def classify_near_bie_pairs_compiled(
    mesh: Any, pair_tgt: np.ndarray, pair_pan: np.ndarray, targets: np.ndarray,
    *, far_ratio: float, sinh_ratio: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Classify off-panel BIE pairs into far/upsample/sinh in OpenMP."""
    if (stages := _get_compiled_stages()) is None:
        return None
    if (n_p := len(pair_tgt)) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int64)
    kind_out, jmin_out = np.empty(n_p, np.int32), np.empty(n_p, np.int64)
    stages["near_bie_classify"](
        pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan), targets=_f64(targets),
        nodes=_f64(mesh.nodes), side_lengths=_f64(mesh.side_lengths),
        far_ratio=float(far_ratio), sinh_ratio=float(sinh_ratio),
        kind_out=kind_out, jmin_out=jmin_out,
    )
    return kind_out, jmin_out


def eval_near_bie_upsample_rows_compiled(
    mesh: Any, pair_tgt: np.ndarray, pair_pan: np.ndarray, targets: np.ndarray,
    up_pts: np.ndarray, up_nrms: np.ndarray, up_wts: np.ndarray,
    lu_1d: np.ndarray, lv_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build upsampled off-panel BIE correction ``(delta, diag)`` in OpenMP."""
    if (stages := _get_compiled_stages()) is None or mesh.order > _MAX_PANEL_P:
        return None
    n_p, p2 = len(pair_tgt), mesh.order * mesh.order
    if n_p == 0:
        return np.zeros((0, p2)), np.zeros(0)
    delta_out, diag_out = np.empty((n_p, p2)), np.empty(n_p)
    stages["near_bie_upsample_rows"](
        pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan), targets=_f64(targets),
        nodes=_f64(mesh.nodes), normals=_f64(mesh.normals),
        weights=_f64(mesh.weights), up_pts=_f64(up_pts), up_nrms=_f64(up_nrms),
        up_wts=_f64(up_wts), lu_1d=_f64(lu_1d), lv_1d=_f64(lv_1d),
        delta_out=delta_out, diag_out=diag_out,
    )
    return delta_out, diag_out


def _run_separable_sinh_stage(
    mesh: Any, pair_tgt: np.ndarray, pair_pan: np.ndarray, pair_jmin: np.ndarray,
    targets: np.ndarray, mu_foot: np.ndarray, foot_panel: np.ndarray,
    foot_u: np.ndarray, foot_v: np.ndarray, mu_pan: np.ndarray, g_p: np.ndarray,
    t_01: np.ndarray, wt_01: np.ndarray, *,
    close_ratio: float, sinh_div: float, row_mode: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(g_p) > _MAX_PANEL_P:
        return None
    pfx = "near_bie_sinh_" if row_mode else "eval_dl_close_"
    if (prep := _prep_surf_stage(
        mesh.surface, pfx, max_modes=_MAX_FOURIER_MODES
    )) is None:
        return None
    n_p, p2, gp_c = len(pair_tgt), mesh.order * mesh.order, _f64(g_p)
    sc_out, ov_out = np.empty(n_p), np.empty(n_p, np.int32)
    row_out = np.empty((n_p, p2)) if row_mode else np.zeros((1, p2))
    prep[0](
        **_mesh_kw(mesh), pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan),
        pair_jmin=_i64(pair_jmin), targets=_f64(targets), mu_foot=_f64(mu_foot),
        foot_panel=_i64(foot_panel), foot_u=_f64(foot_u), foot_v=_f64(foot_v),
        side_lengths=_f64(mesh.side_lengths), mu_pan=_f64(mu_pan), g_p=gp_c,
        bary_w=_barycentric_weights_1d(gp_c.tobytes(), len(gp_c)),
        t_01=_f64(t_01), wt_01=_f64(wt_01), close_ratio=float(close_ratio),
        sinh_div=float(sinh_div), scalar_out=sc_out, row_out=row_out,
        overflow_out=ov_out, **prep[1],
    )
    return sc_out, row_out, ov_out


def eval_dl_close_pairs_compiled(
    mesh: Any, mu_pan: np.ndarray, targets: np.ndarray, mu_foot: np.ndarray,
    foot_panel: np.ndarray, foot_u: np.ndarray, foot_v: np.ndarray,
    pair_tgt: np.ndarray, pair_pan: np.ndarray, g_p: np.ndarray,
    t_01: np.ndarray, wt_01: np.ndarray, *, close_ratio: float,
    sinh_div: float = 2.5,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate close-panel double-layer corrections in one OpenMP pass."""
    if (n_p := len(pair_tgt)) == 0:
        return np.zeros(0), np.zeros(0, np.int32)
    res = _run_separable_sinh_stage(
        mesh, pair_tgt, pair_pan, np.zeros(n_p, np.int64), targets, mu_foot,
        foot_panel, foot_u, foot_v, mu_pan, g_p, t_01, wt_01,
        close_ratio=close_ratio, sinh_div=sinh_div, row_mode=False,
    )
    return None if res is None else (res[0], res[2])


def eval_near_bie_sinh_rows_compiled(
    mesh: Any, pair_tgt: np.ndarray, pair_pan: np.ndarray, pair_jmin: np.ndarray,
    targets: np.ndarray, g_p: np.ndarray, t_01: np.ndarray, wt_01: np.ndarray,
    *, sinh_div: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build touching-edge off-panel BIE ``(delta, diag, overflow)`` in OpenMP."""
    n_p, p2 = len(pair_tgt), mesh.order * mesh.order
    if n_p == 0:
        return np.zeros((0, p2)), np.zeros(0), np.zeros(0, np.int32)
    n_t = len(targets)
    res = _run_separable_sinh_stage(
        mesh, pair_tgt, pair_pan, pair_jmin, targets, np.zeros(n_t),
        np.full(n_t, -1, np.int64), np.zeros(n_t), np.zeros(n_t),
        np.zeros((mesh.n_panels, p2)), g_p, t_01, wt_01,
        close_ratio=1.0e30, sinh_div=sinh_div, row_mode=True,
    )
    return None if res is None else (res[1], res[0], res[2])
