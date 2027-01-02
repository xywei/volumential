# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
# pyright: reportArgumentType=false, reportReturnType=false
# pyright: reportGeneralTypeIssues=false
"""Compiled OpenMP Loopty kernels for cut-cell geometry and surface BIE."""

from __future__ import annotations

import math
import os
import threading
from functools import lru_cache
from typing import Any

import loopty
import numpy as np
from loopty import Arr, Const, Fin, Int, Schedule, dims, kernel
from numpy import float64 as _f, int32 as _i32, int64 as _i, ndarray as _a

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._cutcell_core.basis import (
    _CUBE_FACE_FRAMES,
    _compile_stage_bundle,
    _f64,
    _i64,
)


local_scratch: Any = getattr(loopty, "local_scratch", None)
_UNIT_ROUNDING, _INV_4PI = 2.0**-53, 1.0 / (4.0 * math.pi)
_STAR_MAX_EXP_FAST, _MAX_PANEL_P, _MAX_FOURIER_MODES = 15, 24, 64
(
    _n_pts, _n_modes, _n_terms, _n_pan, _n_p, _n_p2, _n_q, _n_work,
    _n_pairs, _n_tgt, _n_sinh, _n_up, _n_up2, _n_row_out,
) = dims(
    "n_pts n_modes n_terms n_pan n_p n_p2 n_q n_work n_pairs n_tgt n_sinh "
    "n_up n_up2 n_row_out"
)
_BASE_DEFAULTS: dict[str, Any] = {
    "mode_mn": np.zeros((1, 2), _i), "mode_c": np.zeros((1, 4, 3)),
    "eta_c0": np.zeros(3), "eta_c1": np.zeros(3), "max_exp": 0, "eta_star": 0.0,
    "cube_frames": np.zeros((6, 3, 3)), "exponents": np.zeros((1, 3), _i),
    "coeffs": np.zeros(1), "linear_map": np.zeros((3, 3)),
}
_v3, _m33, _j63 = Arr[Fin[3], _f], Arr[Fin[3], Fin[3], _f], Arr[Fin[6], Fin[3], _f]
_cf6 = Arr[Fin[6], Fin[3], Fin[3], _f]
_mn, _mc = Arr[Fin[_n_modes], Fin[2], _i], Arr[Fin[_n_modes], Fin[4], Fin[3], _f]
_te, _tc = Arr[Fin[_n_terms], Fin[3], _i], Arr[Fin[_n_terms], _f]
_p3 = Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], _f]
_p2, _pi = Arr[Fin[_n_pan], Fin[_n_p2], _f], Arr[Fin[_n_pairs], _i]
_pf, _pi32 = Arr[Fin[_n_pairs], _f], Arr[Fin[_n_pairs], _i32]
_t3 = Arr[Fin[_n_tgt], Fin[3], _f]
_tf, _ti = Arr[Fin[_n_tgt], _f], Arr[Fin[_n_tgt], _i]
_nq, _nql = Arr[Fin[_n_p2], Fin[_n_q], _f], Arr[Fin[_n_p2], Fin[_n_q], Fin[_n_p], _f]
_p1, _s1 = Arr[Fin[_n_p], _f], Arr[Fin[_n_sinh], _f]
_ptf, _pti = Arr[Fin[_n_pts], _f], Arr[Fin[_n_pts], _i]

@kernel(non_polyhedral=True)
def _star_jet_from_tan_pt(
    ch: Int, a: _f, b: _f, cube_frames: _cf6, exponents: _te, coeffs: _tc,
    linear_map: _m33, center: _v3, max_exp: Int, need_second: Int, jet_out: _j63,
):
    cs = ch if 0 <= ch < 6 else 0
    a1, b1, qi = 1.0 + a * a, 1.0 + b * b, 1.0 / math.sqrt(1.0 + a * a + b * b)
    q3 = qi * qi * qi
    a2, b2, q5 = 2.0 * a * a1, 2.0 * b * b1, q3 * qi * qi
    w = local_scratch((6, 3), _f, init=None)
    pows = local_scratch((3, 16), _f, init=None)
    gr = local_scratch((3,), _f, init=None)
    hr = local_scratch((3, 3), _f, init=None)
    yj = local_scratch((6, 3), _f, init=None)
    f = local_scratch((3, 3), _f, init=None)
    for ax in range(3):
        e1, e2 = cube_frames[cs, ax, 0], cube_frames[cs, ax, 1]
        pv = a * e1 + b * e2 + cube_frames[cs, ax, 2]
        wa, wb = e1 * qi - (a * q3) * pv, e2 * qi - (b * q3) * pv
        w[0, ax] = pv * qi
        w[1, ax] = wa * a1
        w[2, ax] = wb * b1
        if need_second != 0:
            waa = (-2.0 * a * q3) * e1 + (-q3 + 3.0 * a * a * q5) * pv
            wbb = (-2.0 * b * q3) * e2 + (-q3 + 3.0 * b * b * q5) * pv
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
    for ti in Fin[_n_terms]:
        cv = coeffs[ti]
        for ax in range(3):
            ea = exponents[ti, ax]
            ea = ea if 0 <= ea <= 15 else 0
            f[0, ax] = pows[ax, ea]
            f[1, ax] = float(ea) * pows[ax, ea - 1] if ea > 0 else 0.0
            f[2, ax] = float(ea * (ea - 1)) * pows[ax, ea - 2] if ea > 1 else 0.0
        r_val += cv * f[0, 0] * f[0, 1] * f[0, 2]
        for ax in range(3):
            o1, o2 = (ax + 1) % 3, (ax + 2) % 3
            gr[ax] += cv * f[1, ax] * f[0, o1] * f[0, o2]
            if need_second != 0:
                hr[ax, ax] += cv * f[2, ax] * f[0, o1] * f[0, o2]
                hij = cv * f[1, o1] * f[1, o2] * f[0, ax]
                hr[o1, o2] += hij
                hr[o2, o1] += hij
    ru = gr[0] * w[1, 0] + gr[1] * w[1, 1] + gr[2] * w[1, 2]
    rv = gr[0] * w[2, 0] + gr[1] * w[2, 1] + gr[2] * w[2, 2]
    for ax in range(3):
        yj[0, ax] = r_val * w[0, ax]
        yj[1, ax] = ru * w[0, ax] + r_val * w[1, ax]
        yj[2, ax] = rv * w[0, ax] + r_val * w[2, ax]
    if need_second != 0:
        quu, quv, qvv = 0.0, 0.0, 0.0
        for ax in range(3):
            for bx in range(3):
                quu += w[1, ax] * hr[ax, bx] * w[1, bx]
                quv += w[1, ax] * hr[ax, bx] * w[2, bx]
                qvv += w[2, ax] * hr[ax, bx] * w[2, bx]
        ruu = gr[0] * w[3, 0] + gr[1] * w[3, 1] + gr[2] * w[3, 2] + quu
        ruv = gr[0] * w[4, 0] + gr[1] * w[4, 1] + gr[2] * w[4, 2] + quv
        rvv = gr[0] * w[5, 0] + gr[1] * w[5, 1] + gr[2] * w[5, 2] + qvv
        for ax in range(3):
            yj[3, ax] = ruu * w[0, ax] + 2.0 * ru * w[1, ax] + r_val * w[3, ax]
            yj[4, ax] = (
                ruv * w[0, ax] + ru * w[2, ax] + rv * w[1, ax] + r_val * w[4, ax]
            )
            yj[5, ax] = rvv * w[0, ax] + 2.0 * rv * w[2, ax] + r_val * w[5, ax]
    for r_i in range(6 if need_second != 0 else 3):
        for ax in range(3):
            jet_out[r_i, ax] = (
                yj[r_i, 0] * linear_map[ax, 0]
                + yj[r_i, 1] * linear_map[ax, 1]
                + yj[r_i, 2] * linear_map[ax, 2]
            )
    for ax in range(3):
        jet_out[0, ax] += center[ax]

@kernel(non_polyhedral=True)
def _surf_jet_pt(
    ch: Int, u: _f, v: _f, mode_mn: _mn, mode_c: _mc, cube_frames: _cf6,
    exponents: _te, coeffs: _tc, linear_map: _m33, center: _v3,
    max_exp: Int, need_second: Int, is_f: Int, jet_out: _j63,
):
    if is_f != 0:
        for r_i in range(6 if need_second != 0 else 3):
            for ax in range(3):
                jet_out[r_i, ax] = 0.0
        for idx in Fin[_n_modes]:
            mf, nf = float(mode_mn[idx, 0]), float(mode_mn[idx, 1])
            cm, sm = math.cos(u * mf), math.sin(u * mf)
            cn, sn = math.cos(v * nf), math.sin(v * nf)
            for ax in range(3):
                ac, bc = mode_c[idx, 0, ax], mode_c[idx, 1, ax]
                gc, dc = mode_c[idx, 2, ax], mode_c[idx, 3, ax]
                pv, qv = ac * cm + gc * sm, bc * cm + dc * sm
                pu, qu = mf * (gc * cm - ac * sm), mf * (dc * cm - bc * sm)
                val = pv * cn + qv * sn
                jet_out[0, ax] += val
                jet_out[1, ax] += pu * cn + qu * sn
                jet_out[2, ax] += nf * (qv * cn - pv * sn)
                if need_second != 0:
                    jet_out[3, ax] -= (mf * mf) * val
                    jet_out[4, ax] += nf * (qu * cn - pu * sn)
                    jet_out[5, ax] -= (nf * nf) * val
        for ax in range(3):
            jet_out[0, ax] += center[ax]
    else:
        _star_jet_from_tan_pt(
            ch, math.tan(u), math.tan(v), cube_frames, exponents, coeffs,
            linear_map, center, max_exp, need_second, jet_out,
        )

@kernel(non_polyhedral=True)
def _pos_rounding_slack_pt(d2: _f, eta_x: _f) -> _f:
    s = math.sqrt(max(d2, 0.0)) * (1.0 + 4.0 * _UNIT_ROUNDING) + eta_x
    sp = s + eta_x
    return 2.02 * (2.0 * eta_x * s + eta_x * eta_x + 6.0 * _UNIT_ROUNDING * sp * sp)

@kernel(non_polyhedral=True)
def _dl_kernel_nrm_pt(dx: _f, dy: _f, dz: _f, nx: _f, ny: _f, nz: _f, w: _f) -> _f:
    r2 = max(dx * dx + dy * dy + dz * dz, 1.0e-300)
    return (dx * nx + dy * ny + dz * nz) * (_INV_4PI / (r2 * math.sqrt(r2))) * w

@kernel(non_polyhedral=True)
def _dl_kernel_times_area_pt(
    tx: _f, ty: _f, tz: _f, jl: _j63, orient_sign: _f,
) -> _f:
    ux, uy, uz = jl[1, 0], jl[1, 1], jl[1, 2]
    vx, vy, vz = jl[2, 0], jl[2, 1], jl[2, 2]
    return _dl_kernel_nrm_pt(
        tx - jl[0, 0], ty - jl[0, 1], tz - jl[0, 2],
        orient_sign * (uy * vz - uz * vy), orient_sign * (uz * vx - ux * vz),
        orient_sign * (ux * vy - uy * vx), 1.0,
    )

@kernel(non_polyhedral=True)
def _lagrange_1d_row_pt(
    t_val: _f, g_p: _p1, bary_w: _p1, out_row: Arr[Fin[24], _f],
):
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
    a_lo: _f, b_hi: _f, c_mid: _f, sc: _f, sinh_div: _f, t_01: _s1, wt_01: _s1,
    nodes_out: Arr[Fin[512], _f], wts_out: Arr[Fin[512], _f],
) -> Int:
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
            ub = float(sub) * du
            for q in Fin[_n_sinh]:
                uv = ub + du * t_01[q]
                nodes_out[cnt] = c_mid + sgn * sc * math.sinh(uv)
                wts_out[cnt] = sc * math.cosh(uv) * (du * wt_01[q])
                cnt += 1
    return cnt

@kernel(non_polyhedral=True)
def eval_jet_kernel(
    charts: _pti, u: _ptf, v: _ptf, mode_mn: _mn, mode_c: _mc, cube_frames: _cf6,
    exponents: _te, coeffs: _tc, linear_map: _m33, center: _v3, max_exp: Int,
    jet_out: Arr[Fin[_n_pts], Fin[6], Fin[3], _f], *, is_fourier: Const[bool] = True,
):
    """Evaluate parametric surface jets ``(n_pts, 6, 3)`` in parallel."""
    is_f = 1 if is_fourier else 0
    for i in Fin[_n_pts]:
        jl = local_scratch((6, 3), _f, init=None)
        _surf_jet_pt(
            charts[i], u[i], v[i], mode_mn, mode_c, cube_frames, exponents,
            coeffs, linear_map, center, max_exp, 1, is_f, jl,
        )
        for r_i in range(6):
            for ax in range(3):
                jet_out[i, r_i, ax] = jl[r_i, ax]

@kernel(non_polyhedral=True)
def newton_foot_kernel(
    pts: Arr[Fin[_n_pts], Fin[3], _f], charts: _pti, u_in: _ptf, v_in: _ptf,
    mode_mn: _mn, mode_c: _mc, eta_c0: _v3, eta_c1: _v3, cube_frames: _cf6,
    exponents: _te, coeffs: _tc, linear_map: _m33, center: _v3, max_exp: Int,
    eta_star: _f, c_norm: _f, max_iter: Int, use_slack_flag: Int, abs_eig_flag: Int,
    u_out: _ptf, v_out: _ptf, jet_out: Arr[Fin[_n_pts], Fin[6], Fin[3], _f],
    *, is_fourier: Const[bool] = True,
):
    """Run fused rounding-aware Newton / abs-eigenvalue foot search in parallel."""
    is_f = 1 if is_fourier else 0
    for i in Fin[_n_pts]:
        jc = local_scratch((6, 3), _f, init=None)
        jt = local_scratch((6, 3), _f, init=None)
        px, py, pz = pts[i, 0], pts[i, 1], pts[i, 2]
        ch_i, uc, vc = charts[i], u_in[i], v_in[i]
        _surf_jet_pt(
            ch_i, uc, vc, mode_mn, mode_c, cube_frames, exponents, coeffs,
            linear_map, center, max_exp, 1, is_f, jc,
        )
        dx0, dy0, dz0 = px - jc[0, 0], py - jc[0, 1], pz - jc[0, 2]
        d2, it = dx0 * dx0 + dy0 * dy0 + dz0 * dz0, 0
        while it < max_iter:
            rx, ry, rz = px - jc[0, 0], py - jc[0, 1], pz - jc[0, 2]
            ux, uy, uz = jc[1, 0], jc[1, 1], jc[1, 2]
            vx, vy, vz = jc[2, 0], jc[2, 1], jc[2, 2]
            g1, g2 = rx * ux + ry * uy + rz * uz, rx * vx + ry * vy + rz * vz
            e11 = ux * ux + uy * uy + uz * uz
            e12 = ux * vx + uy * vy + uz * vz
            e22 = vx * vx + vy * vy + vz * vz
            a11 = e11 - (rx * jc[3, 0] + ry * jc[3, 1] + rz * jc[3, 2])
            a12 = e12 - (rx * jc[4, 0] + ry * jc[4, 1] + rz * jc[4, 2])
            a22 = e22 - (rx * jc[5, 0] + ry * jc[5, 1] + rz * jc[5, 2])
            det, de = a11 * a22 - a12 * a12, max(e11 * e22 - e12 * e12, 1.0e-300)
            du_v, dv_v = 0.0, 0.0
            if abs_eig_flag == 0:
                if a11 > 0.0 and det > 1.0e-3 * de:
                    du_v = (a22 * g1 - a12 * g2) / det
                    dv_v = (a11 * g2 - a12 * g1) / det
                else:
                    du_v = (e22 * g1 - e12 * g2) / de
                    dv_v = (e11 * g2 - e12 * g1) / de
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
            if step_sz < 1.0e-15:
                break
            dm_s = max(abs(du_v), abs(dv_v))
            t_s = min(1.0, 0.4 / max(dm_s, 1e-300)) if abs_eig_flag != 0 else 1.0
            acc, eps_c, ls = 0, -1.0, 0
            while ls < 30:
                tu, tv = uc + t_s * du_v, vc + t_s * dv_v
                _surf_jet_pt(
                    ch_i, tu, tv, mode_mn, mode_c, cube_frames, exponents, coeffs,
                    linear_map, center, max_exp, 1, is_f, jt,
                )
                tdx, tdy, tdz = px - jt[0, 0], py - jt[0, 1], pz - jt[0, 2]
                q2, ok = tdx * tdx + tdy * tdy + tdz * tdz, 0
                if use_slack_flag != 0:
                    if q2 <= d2:
                        ok = 1
                    else:
                        if eps_c < 0.0:
                            if is_fourier:
                                um, ef2 = max(abs(uc), abs(vc)) + dm_s, 0.0
                                for ax in range(3):
                                    sa = eta_c0[ax] + eta_c1[ax] * um
                                    ef2 += sa * sa
                                eps_c = _pos_rounding_slack_pt(
                                    d2, 1.001 * _UNIT_ROUNDING * math.sqrt(ef2)
                                )
                            else:
                                eps_c = _pos_rounding_slack_pt(d2, eta_star)
                        x0, x1, x2 = jt[0, 0], jt[0, 1], jt[0, 2]
                        lo_e = _UNIT_ROUNDING * (
                            8.0 * math.sqrt(x0 * x0 + x1 * x1 + x2 * x2) - 7 * c_norm
                        )
                        lo_ok = lo_e > 0.0 and q2 <= d2 + _pos_rounding_slack_pt(
                            d2, lo_e
                        )
                        if lo_ok or q2 <= d2 + eps_c:
                            ok = 1
                elif q2 <= d2 * (1.0 + 1.0e-13) + 1.0e-31:
                    ok = 1
                if ok != 0:
                    acc, uc, vc, d2 = 1, tu, tv, q2
                    for r_i in range(6):
                        for ax in range(3):
                            jc[r_i, ax] = jt[r_i, ax]
                    break
                t_s *= 0.5
                ls += 1
            if acc == 0 or t_s * step_sz < 3.0e-15:
                break
            it += 1
        u_out[i] = uc
        v_out[i] = vc
        for r_i in range(6):
            for ax in range(3):
                jet_out[i, r_i, ax] = jc[r_i, ax]

@kernel(non_polyhedral=True)
def self_duffy_kernel(
    charts: Arr[Fin[_n_pan], _i], boxes: Arr[Fin[_n_pan], Fin[4], _f],
    nodes: _p3, normals: _p3, weights: _p2, xi_all: _nq, eta_all: _nq, ref_w: _nq,
    lu: _nql, lv: _nql, mode_mn: _mn, mode_c: _mc, cube_frames: _cf6,
    exponents: _te, coeffs: _tc, linear_map: _m33, center: _v3, max_exp: Int,
    orient_sign: _f, corr_out: Arr[Fin[_n_work], Fin[_n_p2], _f],
    *, is_fourier: Const[bool] = True,
):
    """Build per-panel Polar-Duffy self-interaction correction rows in parallel."""
    is_f = 1 if is_fourier else 0
    for w_idx in Fin[_n_work]:
        e = w_idx // _n_p2
        i_nd = w_idx - e * _n_p2
        jl = local_scratch((6, 3), _f, init=None)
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
            uq, vq = um + hu * xi_all[i_nd, q], vm + hv * eta_all[i_nd, q]
            _surf_jet_pt(
                ch_e, uq, vq, mode_mn, mode_c, cube_frames, exponents, coeffs,
                linear_map, center, max_exp, 0, is_f, jl,
            )
            kw = (
                _dl_kernel_times_area_pt(tx, ty, tz, jl, orient_sign)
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
    pair_tgt: _pi, pair_pan: _pi, targets: _t3, nodes: _p3,
    side_lengths: Arr[Fin[_n_pan], _f], far_ratio: _f, sinh_ratio: _f,
    kind_out: _pi32, jmin_out: _pi,
):
    """Classify off-panel BIE pairs: ``0`` far, ``1`` upsample, ``2`` sinh."""
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        tx, ty, tz = targets[ti, 0], targets[ti, 1], targets[ti, 2]
        r2_min, j_min = 1.0e300, 0
        for j in Fin[_n_p2]:
            dx, dy = tx - nodes[e, j, 0], ty - nodes[e, j, 1]
            dz = tz - nodes[e, j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < r2_min:
                r2_min, j_min = r2, j
        d_min, l_e = math.sqrt(r2_min), side_lengths[e]
        jmin_out[k] = j_min
        kind_out[k] = (
            2 if d_min < sinh_ratio * l_e else (1 if d_min < far_ratio * l_e else 0)
        )

@kernel(non_polyhedral=True)
def near_bie_upsample_rows_kernel(
    pair_tgt: _pi, pair_pan: _pi, targets: _t3, nodes: _p3, normals: _p3,
    weights: _p2, up_pts: Arr[Fin[_n_pan], Fin[_n_up2], Fin[3], _f],
    up_nrms: Arr[Fin[_n_pan], Fin[_n_up2], Fin[3], _f],
    up_wts: Arr[Fin[_n_pan], Fin[_n_up2], _f],
    lu_1d: Arr[Fin[_n_up], Fin[_n_p], _f], lv_1d: Arr[Fin[_n_up], Fin[_n_p], _f],
    delta_out: Arr[Fin[_n_pairs], Fin[_n_p2], _f], diag_out: _pf,
):
    """Build upsampled off-panel BIE correction rows via separable contraction."""
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        tx, ty, tz = targets[ti, 0], targets[ti, 1], targets[ti, 2]
        t_vec = local_scratch((24,), _f, init=None)
        for j in Fin[_n_p2]:
            delta_out[k, j] = -_dl_kernel_nrm_pt(
                tx - nodes[e, j, 0], ty - nodes[e, j, 1], tz - nodes[e, j, 2],
                normals[e, j, 0], normals[e, j, 1], normals[e, j, 2], weights[e, j],
            )
        for qu in Fin[_n_up]:
            for s in Fin[_n_p]:
                t_vec[s] = 0.0
            qb = qu * _n_up
            for qv in Fin[_n_up]:
                q = qb + qv
                kw = _dl_kernel_nrm_pt(
                    tx - up_pts[e, q, 0], ty - up_pts[e, q, 1],
                    tz - up_pts[e, q, 2], up_nrms[e, q, 0], up_nrms[e, q, 1],
                    up_nrms[e, q, 2], up_wts[e, q],
                )
                for s in Fin[_n_p]:
                    t_vec[s] += kw * lv_1d[qv, s]
            for r in Fin[_n_p]:
                lr, rb = lu_1d[qu, r], r * _n_p
                for s in Fin[_n_p]:
                    delta_out[k, rb + s] += lr * t_vec[s]
        rsum = 0.0
        for j in Fin[_n_p2]:
            rsum += delta_out[k, j]
        diag_out[k] = -rsum

@kernel(non_polyhedral=True)
def separable_sinh_panel_kernel(
    pair_tgt: _pi, pair_pan: _pi, pair_jmin: _pi, targets: _t3, mu_foot: _tf,
    foot_panel: _ti, foot_u: _tf, foot_v: _tf, charts: Arr[Fin[_n_pan], _i],
    boxes: Arr[Fin[_n_pan], Fin[4], _f], nodes: _p3, normals: _p3, weights: _p2,
    side_lengths: Arr[Fin[_n_pan], _f], mu_pan: _p2, g_p: _p1, bary_w: _p1,
    t_01: _s1, wt_01: _s1, mode_mn: _mn, mode_c: _mc, cube_frames: _cf6,
    exponents: _te, coeffs: _tc, linear_map: _m33, center: _v3, max_exp: Int,
    orient_sign: _f, close_ratio: _f, sinh_div: _f, scalar_out: _pf,
    row_out: Arr[Fin[_n_row_out], Fin[_n_p2], _f], overflow_out: _pi32,
    *, is_fourier: Const[bool] = True, row_mode: Const[bool] = False,
):
    """Evaluate separable 1D-sinh close DL scalar or off-panel BIE row."""
    is_f = 1 if is_fourier else 0
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        ch_e, tx, ty, tz = charts[e], targets[ti, 0], targets[ti, 1], targets[ti, 2]
        mu0 = 0.0 if row_mode else mu_foot[ti]
        r2_min, j_min, naive_e = 1.0e300, (pair_jmin[k] if row_mode else 0), 0.0
        for j in Fin[_n_p2]:
            dx, dy = tx - nodes[e, j, 0], ty - nodes[e, j, 1]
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
        jl = local_scratch((6, 3), _f, init=None)
        if not row_mode and e == foot_panel[ti]:
            u_s, v_s = foot_u[ti], foot_v[ti]
        else:
            iu = j_min // _n_p
            u_s = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * g_p[iu]
            v_s = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * g_p[j_min - iu * _n_p]
            for _it in range(5):
                _surf_jet_pt(
                    ch_e, u_s, v_s, mode_mn, mode_c, cube_frames, exponents,
                    coeffs, linear_map, center, max_exp, 0, is_f, jl,
                )
                rx, ry, rz = jl[0, 0] - tx, jl[0, 1] - ty, jl[0, 2] - tz
                ux, uy, uz = jl[1, 0], jl[1, 1], jl[1, 2]
                vx, vy, vz = jl[2, 0], jl[2, 1], jl[2, 2]
                gu, gv = rx * ux + ry * uy + rz * uz, rx * vx + ry * vy + rz * vz
                huu = ux * ux + uy * uy + uz * uz
                huv = ux * vx + uy * vy + uz * vz
                hvv = vx * vx + vy * vy + vz * vz
                det = huu * hvv - huv * huv
                if det <= 1.0e-24:
                    if not row_mode:
                        break
                else:
                    un = min(max(u_s - (hvv * gu - huv * gv) / det, u0), u1)
                    vn = min(max(v_s - (huu * gv - huv * gu) / det, v0), v1)
                    chg = abs(un - u_s) + abs(vn - v_s)
                    u_s, v_s = un, vn
                    if chg < 1.0e-13 and not row_mode:
                        break
        _surf_jet_pt(
            ch_e, u_s, v_s, mode_mn, mode_c, cube_frames, exponents, coeffs,
            linear_map, center, max_exp, 0, is_f, jl,
        )
        dx_s, dy_s, dz_s = tx - jl[0, 0], ty - jl[0, 1], tz - jl[0, 2]
        hd = math.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s)
        nu_s = max(math.sqrt(jl[1, 0] ** 2 + jl[1, 1] ** 2 + jl[1, 2] ** 2), 1e-12)
        nv_s = max(math.sqrt(jl[2, 0] ** 2 + jl[2, 1] ** 2 + jl[2, 2] ** 2), 1e-12)
        u_nds = local_scratch((512,), _f, init=None)
        u_wts = local_scratch((512,), _f, init=None)
        v_nds = local_scratch((512,), _f, init=None)
        v_wts = local_scratch((512,), _f, init=None)
        nu = _fill_sinh_1d_pt(
            u0, u1, u_s, max(hd / nu_s, 1e-12), sinh_div, t_01, wt_01, u_nds, u_wts
        )
        nv = _fill_sinh_1d_pt(
            v0, v1, v_s, max(hd / nv_s, 1e-12), sinh_div, t_01, wt_01, v_nds, v_wts
        )
        if nu < 0 or nv < 0:
            scalar_out[k] = 0.0
            overflow_out[k] = 1
            continue
        exact_e = 0.0
        if nu > 0 and nv > 0:
            lv_mat = local_scratch((512, 24), _f, init=None)
            lu_row = local_scratch((24,), _f, init=None)
            lv_row = local_scratch((24,), _f, init=None)
            work_p = local_scratch((24,), _f, init=None)
            if is_fourier:
                cn_tab = local_scratch((512, 64), _f, init=None)
                sn_tab = local_scratch((512, 64), _f, init=None)
                pq_tab = local_scratch((64, 4, 3), _f, init=None)
            else:
                tan_v = local_scratch((512,), _f, init=None)
            inv_du, inv_dv = 2.0 / (u1 - u0), 2.0 / (v1 - v0)
            for b in range(nv):
                vb = v_nds[b]
                _lagrange_1d_row_pt((vb - v0) * inv_dv - 1.0, g_p, bary_w, lv_row)
                for s in Fin[_n_p]:
                    lv_mat[b, s] = lv_row[s]
                if is_fourier:
                    for idx in Fin[_n_modes]:
                        nf = float(mode_mn[idx, 1])
                        cn_tab[b, idx] = math.cos(vb * nf)
                        sn_tab[b, idx] = math.sin(vb * nf)
                else:
                    tan_v[b] = math.tan(vb)
            for a in range(nu):
                ua, wa = u_nds[a], u_wts[a]
                _lagrange_1d_row_pt((ua - u0) * inv_du - 1.0, g_p, bary_w, lu_row)
                for s in Fin[_n_p]:
                    work_p[s] = 0.0
                if not row_mode:
                    for r in Fin[_n_p]:
                        lr, rb = lu_row[r], r * _n_p
                        for s in Fin[_n_p]:
                            work_p[s] += lr * mu_pan[e, rb + s]
                tan_ua = 0.0
                if is_fourier:
                    for idx in Fin[_n_modes]:
                        mf = float(mode_mn[idx, 0])
                        cm, sm = math.cos(ua * mf), math.sin(ua * mf)
                        for ax in range(3):
                            ac, bc = mode_c[idx, 0, ax], mode_c[idx, 1, ax]
                            gc, dc = mode_c[idx, 2, ax], mode_c[idx, 3, ax]
                            pq_tab[idx, 0, ax] = ac * cm + gc * sm
                            pq_tab[idx, 1, ax] = bc * cm + dc * sm
                            pq_tab[idx, 2, ax] = mf * (gc * cm - ac * sm)
                            pq_tab[idx, 3, ax] = mf * (dc * cm - bc * sm)
                else:
                    tan_ua = math.tan(ua)
                for b in range(nv):
                    if is_fourier:
                        for r_i in range(3):
                            for ax in range(3):
                                jl[r_i, ax] = 0.0
                        for idx in Fin[_n_modes]:
                            nf = float(mode_mn[idx, 1])
                            cn, sn = cn_tab[b, idx], sn_tab[b, idx]
                            for ax in range(3):
                                pv, qv = pq_tab[idx, 0, ax], pq_tab[idx, 1, ax]
                                jl[0, ax] += pv * cn + qv * sn
                                jl[1, ax] += (
                                    pq_tab[idx, 2, ax] * cn + pq_tab[idx, 3, ax] * sn
                                )
                                jl[2, ax] += nf * (qv * cn - pv * sn)
                        for ax in range(3):
                            jl[0, ax] += center[ax]
                    else:
                        _star_jet_from_tan_pt(
                            ch_e, tan_ua, tan_v[b], cube_frames, exponents, coeffs,
                            linear_map, center, max_exp, 0, jl,
                        )
                    kw = (
                        _dl_kernel_times_area_pt(tx, ty, tz, jl, orient_sign)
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
                        lr, rb = lu_row[r], r * _n_p
                        for s in Fin[_n_p]:
                            row_out[k, rb + s] += lr * work_p[s]
        if row_mode:
            rsum = 0.0
            for j in Fin[_n_p2]:
                rsum += row_out[k, j]
            scalar_out[k] = -rsum
        else:
            scalar_out[k] = exact_e - naive_e
        overflow_out[k] = 0

_PAIR_STAGES: tuple[tuple[str, Any, str, int | None, dict[str, bool]], ...] = (
    ("eval_jet_", eval_jet_kernel, "i", None, {}),
    ("newton_", newton_foot_kernel, "i", 64, {}),
    ("self_duffy_", self_duffy_kernel, "w_idx", 16, {}),
    ("eval_dl_close_", separable_sinh_panel_kernel, "k", 16, {"row_mode": False}),
    ("near_bie_sinh_", separable_sinh_panel_kernel, "k", 16, {"row_mode": True}),
)
_CUTCELL_GEOM_STAGES: dict[str, tuple[Any, dict[str, bool], str, int | None]] = {
    "near_bie_classify": (near_bie_classify_kernel, {}, "k", None),
    "near_bie_upsample_rows": (near_bie_upsample_rows_kernel, {}, "k", 32),
    **{
        f"{p}{nm}": (kn, {"is_fourier": is_f, **ex}, lp, dy)
        for p, kn, lp, dy, ex in _PAIR_STAGES
        for nm, is_f in (("fourier", True), ("star", False))
    },
}
_GEOM_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"attempted": False, "stages": None}
_BASE_KEYS = (
    "mode_mn", "mode_c", "cube_frames", "exponents", "coeffs",
    "linear_map", "center", "max_exp",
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
    env = os.environ.get("OMP_NUM_THREADS")
    return min(int(env), max_cap) if (env and env.isdigit() and int(env) > 0) else 1

def cutcell_geom_schedule(stage_name: str) -> Schedule:
    """Return the checked CPU OpenMP :class:`loopty.Schedule` for *stage_name*."""
    kern, const_kw, loop_name, dyn = _CUTCELL_GEOM_STAGES[stage_name]
    spec = kern.specialize(**const_kw) if const_kw else kern
    sched = Schedule(spec, target="c").parallelize_disjoint(loop_name)
    return sched.schedule_dynamic(loop_name, chunk=dyn) if dyn is not None else sched

def _get_compiled_stages() -> dict[str, Any] | None:
    return _compile_stage_bundle(
        _BUNDLE_STATE, _GEOM_LOCK, loopty, native_c_available(),
        lambda: {n: cutcell_geom_schedule(n) for n in _CUTCELL_GEOM_STAGES},
        "volumential_cutcell_geom_bie_v5", require_scratch=True,
    )

@lru_cache(maxsize=32)
def _barycentric_weights_1d(nodes_bytes: bytes, n_p: int) -> _a:
    s = np.frombuffer(nodes_bytes, dtype=_f).reshape(n_p)
    w = np.array([1.0 / float(np.prod(s[i] - np.delete(s, i))) for i in range(n_p)])
    w.setflags(write=False)
    return w

def _surface_geom_kwargs(
    surface: Any, *, max_modes: int | None = None,
) -> tuple[bool, dict[str, Any]] | None:
    if surface.kind == "fourier":
        if (pack := getattr(surface, "_loopty_fourier_pack", None)) is None:
            pa = surface.fourier_coeffs
            act = np.any(pa != 0.0, axis=(2, 3))
            mi, ni = np.nonzero(act)
            mn_s = (
                np.arange(pa.shape[0], dtype=float)[:, None]
                + np.arange(pa.shape[1], dtype=float)[None]
            )[:, :, None]
            z, ma = np.sum(np.abs(pa), 2), act[:, :, None]
            c0 = (
                np.sum(np.where(ma, z * (int(act.sum()) + 7.0), 0.0), (0, 1))
                + np.abs(surface.center)
            )
            pack = {
                **_BASE_DEFAULTS, "center": _f64(surface.center), "eta_c0": _f64(c0),
                "eta_c1": _f64(np.sum(np.where(ma, z * mn_s, 0.0), (0, 1))),
                **({"mode_mn": _i64(np.stack([mi, ni], 1)),
                    "mode_c": _f64(pa[mi, ni])} if len(mi) else {}),
            }
            surface._loopty_fourier_pack = pack
        ok = max_modes is None or len(pack["mode_mn"]) <= max_modes
        return (True, pack) if ok else None
    if surface.kind == "star":
        if not hasattr(surface, "_loopty_star_pack"):
            ea = _i64(surface.exponents)
            me = int(ea.max()) if ea.size else 0
            surface._loopty_star_pack = None if me > _STAR_MAX_EXP_FAST else {
                **_BASE_DEFAULTS, "cube_frames": _f64(_CUBE_FACE_FRAMES),
                "exponents": ea, "coeffs": _f64(surface.coefficients),
                "linear_map": _f64(surface.linear_map), "max_exp": me,
                "center": _f64(surface.center),
                "eta_star": float(surface.position_rounding_bound(0.0)),
            }
        ps = surface._loopty_star_pack
        return None if ps is None else (False, ps)
    return None

def _prep_surf_stage(
    surface: Any, prefix: str, *, full_geom: bool = False,
    max_modes: int | None = None,
) -> tuple[Any, dict[str, Any]] | None:
    if (stages := _get_compiled_stages()) is None or (
        packed := _surface_geom_kwargs(surface, max_modes=max_modes)
    ) is None:
        return None
    is_f, geom = packed
    return stages[prefix + ("fourier" if is_f else "star")], (
        geom if full_geom else {k: geom[k] for k in _BASE_KEYS}
    )

def _mesh_kw(mesh: Any) -> dict[str, Any]:
    return {
        "charts": _i64(mesh.charts), "boxes": _f64(mesh.boxes),
        "nodes": _f64(mesh.nodes), "normals": _f64(mesh.normals),
        "weights": _f64(mesh.weights),
        "orient_sign": float(mesh.surface.orientation_sign),
    }

def eval_jet_compiled(surface: Any, charts: _a, u: _a, v: _a) -> _a | None:
    """Evaluate surface jet via compiled OpenMP Loopty kernel, or ``None``."""
    if len(u) == 0:
        return np.zeros((0, 6, 3))
    if (prep := _prep_surf_stage(surface, "eval_jet_")) is None:
        return None
    out = np.empty((len(u), 6, 3))
    prep[0](charts=_i64(charts), u=_f64(u), v=_f64(v), jet_out=out, **prep[1])
    return out

def newton_batch_compiled(
    surface: Any, points: _a, charts: _a, u_init: _a, v_init: _a, *,
    max_iter: int = 60, use_rounding_slack: bool = True,
    abs_eigenvalue_step: bool = False,
) -> tuple[_a, _a, _a] | None:
    """Run compiled OpenMP Newton foot search; return ``(u, v, jet)`` or ``None``."""
    if (m := len(points)) == 0:
        return np.zeros(0), np.zeros(0), np.zeros((0, 6, 3))
    if (prep := _prep_surf_stage(surface, "newton_", full_geom=True)) is None:
        return None
    uo, vo, jo = np.empty(m), np.empty(m), np.empty((m, 6, 3))
    prep[0](
        pts=_f64(points), charts=_i64(charts), u_in=_f64(u_init), v_in=_f64(v_init),
        c_norm=float(np.linalg.norm(surface.center)), max_iter=int(max_iter),
        use_slack_flag=int(bool(use_rounding_slack)),
        abs_eig_flag=int(bool(abs_eigenvalue_step)),
        u_out=uo, v_out=vo, jet_out=jo, **prep[1],
    )
    return uo, vo, jo

def build_self_panel_duffy_compiled(
    mesh: Any, xi_all: _a, eta_all: _a, ref_w: _a, lu: _a, lv: _a,
) -> _a | None:
    """Build per-panel ``(n_panels, p^2, p^2)`` Duffy correction in OpenMP."""
    n_pan, p2 = mesh.n_panels, mesh.order * mesh.order
    if n_pan == 0:
        return np.zeros((0, p2, p2))
    if (prep := _prep_surf_stage(mesh.surface, "self_duffy_")) is None:
        return None
    out = np.empty((n_pan * p2, p2))
    prep[0](
        **_mesh_kw(mesh), xi_all=_f64(xi_all), eta_all=_f64(eta_all),
        ref_w=_f64(ref_w), lu=_f64(lu), lv=_f64(lv), corr_out=out, **prep[1],
    )
    return out.reshape(n_pan, p2, p2)

def classify_near_bie_pairs_compiled(
    mesh: Any, pair_tgt: _a, pair_pan: _a, targets: _a, *,
    far_ratio: float, sinh_ratio: float,
) -> tuple[_a, _a] | None:
    """Classify off-panel BIE pairs into far/upsample/sinh in OpenMP."""
    if (stages := _get_compiled_stages()) is None:
        return None
    if (n_p := len(pair_tgt)) == 0:
        return np.zeros(0, _i32), np.zeros(0, _i)
    ko, jo = np.empty(n_p, _i32), np.empty(n_p, _i)
    stages["near_bie_classify"](
        pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan), targets=_f64(targets),
        nodes=_f64(mesh.nodes), side_lengths=_f64(mesh.side_lengths),
        far_ratio=float(far_ratio), sinh_ratio=float(sinh_ratio),
        kind_out=ko, jmin_out=jo,
    )
    return ko, jo

def eval_near_bie_upsample_rows_compiled(
    mesh: Any, pair_tgt: _a, pair_pan: _a, targets: _a, up_pts: _a,
    up_nrms: _a, up_wts: _a, lu_1d: _a, lv_1d: _a,
) -> tuple[_a, _a] | None:
    """Build upsampled off-panel BIE correction ``(delta, diag)`` in OpenMP."""
    if (stages := _get_compiled_stages()) is None or mesh.order > _MAX_PANEL_P:
        return None
    n_p, p2 = len(pair_tgt), mesh.order * mesh.order
    if n_p == 0:
        return np.zeros((0, p2)), np.zeros(0)
    de, dg = np.empty((n_p, p2)), np.empty(n_p)
    stages["near_bie_upsample_rows"](
        pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan), targets=_f64(targets),
        nodes=_f64(mesh.nodes), normals=_f64(mesh.normals),
        weights=_f64(mesh.weights), up_pts=_f64(up_pts), up_nrms=_f64(up_nrms),
        up_wts=_f64(up_wts), lu_1d=_f64(lu_1d), lv_1d=_f64(lv_1d),
        delta_out=de, diag_out=dg,
    )
    return de, dg

def _run_sinh(
    mesh: Any, pair_tgt: _a, pair_pan: _a, pair_jmin: _a, targets: _a, mu_foot: _a,
    foot_panel: _a, foot_u: _a, foot_v: _a, mu_pan: _a, g_p: _a, t_01: _a,
    wt_01: _a, *, close_ratio: float, sinh_div: float, row_mode: bool,
) -> tuple[_a, _a, _a] | None:
    pfx = "near_bie_sinh_" if row_mode else "eval_dl_close_"
    if len(g_p) > _MAX_PANEL_P or (
        prep := _prep_surf_stage(mesh.surface, pfx, max_modes=_MAX_FOURIER_MODES)
    ) is None:
        return None
    n_p, p2, gp_c = len(pair_tgt), mesh.order * mesh.order, _f64(g_p)
    sc, ov = np.empty(n_p), np.empty(n_p, _i32)
    ro = np.empty((n_p, p2)) if row_mode else np.zeros((1, p2))
    prep[0](
        **_mesh_kw(mesh), pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan),
        pair_jmin=_i64(pair_jmin), targets=_f64(targets), mu_foot=_f64(mu_foot),
        foot_panel=_i64(foot_panel), foot_u=_f64(foot_u), foot_v=_f64(foot_v),
        side_lengths=_f64(mesh.side_lengths), mu_pan=_f64(mu_pan), g_p=gp_c,
        bary_w=_barycentric_weights_1d(gp_c.tobytes(), len(gp_c)),
        t_01=_f64(t_01), wt_01=_f64(wt_01), close_ratio=float(close_ratio),
        sinh_div=float(sinh_div), scalar_out=sc, row_out=ro, overflow_out=ov,
        **prep[1],
    )
    return sc, ro, ov

def eval_dl_close_pairs_compiled(
    mesh: Any, mu_pan: _a, targets: _a, mu_foot: _a, foot_panel: _a, foot_u: _a,
    foot_v: _a, pair_tgt: _a, pair_pan: _a, g_p: _a, t_01: _a, wt_01: _a, *,
    close_ratio: float, sinh_div: float = 2.5,
) -> tuple[_a, _a] | None:
    """Evaluate close-panel double-layer corrections in one OpenMP pass."""
    if (n_p := len(pair_tgt)) == 0:
        return np.zeros(0), np.zeros(0, _i32)
    res = _run_sinh(
        mesh, pair_tgt, pair_pan, np.zeros(n_p, _i), targets, mu_foot, foot_panel,
        foot_u, foot_v, mu_pan, g_p, t_01, wt_01, close_ratio=close_ratio,
        sinh_div=sinh_div, row_mode=False,
    )
    return None if res is None else (res[0], res[2])

def eval_near_bie_sinh_rows_compiled(
    mesh: Any, pair_tgt: _a, pair_pan: _a, pair_jmin: _a, targets: _a,
    g_p: _a, t_01: _a, wt_01: _a, *, sinh_div: float = 3.0,
) -> tuple[_a, _a, _a] | None:
    """Build touching-edge off-panel BIE ``(delta, diag, overflow)`` in OpenMP."""
    n_p, p2, n_t = len(pair_tgt), mesh.order * mesh.order, len(targets)
    if n_p == 0:
        return np.zeros((0, p2)), np.zeros(0), np.zeros(0, _i32)
    res = _run_sinh(
        mesh, pair_tgt, pair_pan, pair_jmin, targets, np.zeros(n_t),
        np.full(n_t, -1, _i), np.zeros(n_t), np.zeros(n_t),
        np.zeros((mesh.n_panels, p2)), g_p, t_01, wt_01,
        close_ratio=1.0e30, sinh_div=sinh_div, row_mode=True,
    )
    return None if res is None else (res[1], res[0], res[2])
