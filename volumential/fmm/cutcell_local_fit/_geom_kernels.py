# SPDX-License-Identifier: MIT
"""Compiled OpenMP Loopty kernels for cut-cell surface geometry and BIE quadrature.

Accelerates the geometry and boundary-integral hotspots of
:mod:`volumential.fmm.cutcell_local_fit.surface` and
:mod:`volumential.fmm.cutcell_local_fit.surface_bie` using checked
``@kernel(non_polyhedral=True)`` definitions parameterized by compile-time
``Const[bool]`` flags (dead-branch eliminated in LIR C99) and compiled together
into one OpenMP shared library via :class:`loopty.StageBundle`:

1. ``eval_jet_kernel``: batched position + first/second surface partials.
2. ``newton_foot_kernel``: fused rounding-aware Newton and
   absolute-eigenvalue Hessian-recovery foot search with 30-step line search.
3. ``self_duffy_kernel``: fused per-panel 4-triangle Polar-Duffy
   self-interaction correction matrices ``(n_panels, p^2, p^2)``.
4. ``near_bie_classify_kernel``: OpenMP candidate-pair distance classifier
   for off-panel near-singular BIE corrections.
5. ``near_bie_upsample_rows_kernel``: OpenMP separable ``O(n_q^2 p)``
   upsampled Gauss off-panel BIE correction rows.
6. ``separable_sinh_panel_kernel``: unified single-stage OpenMP composite
   1D-sinh kernel serving both interior close double-layer evaluation
   (``row_mode=False``) and touching-edge off-panel BIE rows
   (``row_mode=True``), with hoisted 1D trig/tan and factored Lagrange
   contractions.
"""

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


local_scratch: Any = getattr(loopty, "local_scratch", None)
_UNIT_ROUNDING: float = 2.0**-53
_INV_4PI: float = 1.0 / (4.0 * math.pi)
_STAR_MAX_EXP_FAST: int = 15
_MAX_PANEL_P: int = 24
_MAX_FOURIER_MODES: int = 64

(
    _n_pts, _n_modes, _n_terms, _n_pan, _n_p, _n_p2, _n_q, _n_work,
    _n_pairs, _n_tgt, _n_sinh, _n_up, _n_up2, _n_row_out,
) = dims(
    "n_pts n_modes n_terms n_pan n_p n_p2 n_q n_work n_pairs n_tgt n_sinh "
    "n_up n_up2 n_row_out"
)

_DUMMY_I64_1 = np.zeros(1, dtype=np.int64)
_DUMMY_F64_1 = np.zeros(1, dtype=np.float64)
_DUMMY_F64_3 = np.zeros(3, dtype=np.float64)
_DUMMY_F64_1X3 = np.zeros((1, 3), dtype=np.float64)
_DUMMY_I64_1X3 = np.zeros((1, 3), dtype=np.int64)
_DUMMY_F64_3X3 = np.zeros((3, 3), dtype=np.float64)
_DUMMY_F64_6X3X3 = np.zeros((6, 3, 3), dtype=np.float64)


# ---------------------------------------------------------------------------
# Reusable Sub-@kernel Helpers (inlined static C99 functions)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def _fourier_jet_pt(
    u: np.float64, v: np.float64,
    mode_m: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_n: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    center: Arr[Fin[3], np.float64],  # pyright: ignore
    need_second: Int,
    jet_out: Arr[Fin[6], Fin[3], np.float64],  # pyright: ignore
):
    """Evaluate Fourier surface jet at one ``(u, v)`` point into ``jet_out``."""
    n_rows = 6 if need_second != 0 else 3
    for r_i in range(n_rows):
        for ax in range(3):
            jet_out[r_i, ax] = 0.0
    for idx in Fin[_n_modes]:
        mf = float(mode_m[idx])
        nf = float(mode_n[idx])
        cm, sm = math.cos(u * mf), math.sin(u * mf)
        cn, sn = math.cos(v * nf), math.sin(v * nf)
        for ax in range(3):
            a_c, b_c = mode_a[idx, ax], mode_b[idx, ax]
            g_c, d_c = mode_g[idx, ax], mode_d[idx, ax]
            p_val = a_c * cm + g_c * sm
            q_val = b_c * cm + d_c * sm
            pu = mf * (g_c * cm - a_c * sm)
            qu = mf * (d_c * cm - b_c * sm)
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
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],  # pyright: ignore
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],  # pyright: ignore
    coeffs: Arr[Fin[_n_terms], np.float64],  # pyright: ignore
    linear_map: Arr[Fin[3], Fin[3], np.float64],  # pyright: ignore
    center: Arr[Fin[3], np.float64],  # pyright: ignore
    max_exp: Int, need_second: Int,
    jet_out: Arr[Fin[6], Fin[3], np.float64],  # pyright: ignore
):
    """Evaluate 6-chart gnomonic star surface jet from ``a = tan(u), b = tan(v)``."""
    ch_safe = ch if 0 <= ch < 6 else 0
    a1, b1 = 1.0 + a * a, 1.0 + b * b
    qi = 1.0 / math.sqrt(1.0 + a * a + b * b)
    q3 = qi * qi * qi
    a2, b2, q5 = 2.0 * a * a1, 2.0 * b * b1, q3 * qi * qi

    w0 = local_scratch((3,), np.float64, init=None)
    wu = local_scratch((3,), np.float64, init=None)
    wv = local_scratch((3,), np.float64, init=None)
    wuu = local_scratch((3,), np.float64, init=None)
    wuv = local_scratch((3,), np.float64, init=None)
    wvv = local_scratch((3,), np.float64, init=None)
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
        w0[ax] = pv * qi
        wu[ax] = wa * a1
        wv[ax] = wb * b1
        if need_second != 0:
            waa = (-2.0 * a * q3) * e1 - q3 * pv + (3.0 * a * a * q5) * pv
            wbb = (-2.0 * b * q3) * e2 - q3 * pv + (3.0 * b * b * q5) * pv
            wab = (-b * q3) * e1 - (a * q3) * e2 + (3.0 * a * b * q5) * pv
            wuu[ax] = waa * (a1 * a1) + wa * a2
            wuv[ax] = wab * (a1 * b1)
            wvv[ax] = wbb * (b1 * b1) + wb * b2
        pows[ax, 0] = 1.0
        for pw in range(15):
            if pw < max_exp:
                pows[ax, pw + 1] = pows[ax, pw] * w0[ax]
        gr[ax] = 0.0
        if need_second != 0:
            for bx in range(3):
                hr[ax, bx] = 0.0

    r_val = 0.0
    for t_idx in Fin[_n_terms]:
        c_val = coeffs[t_idx]
        e0, e1, e2 = exponents[t_idx, 0], exponents[t_idx, 1], exponents[t_idx, 2]
        e0s = e0 if 0 <= e0 <= 15 else 0
        e1s = e1 if 0 <= e1 <= 15 else 0
        e2s = e2 if 0 <= e2 <= 15 else 0
        f0_0, f0_1, f0_2 = pows[0, e0s], pows[1, e1s], pows[2, e2s]
        f1_0 = float(e0s) * pows[0, e0s - 1] if e0s > 0 else 0.0
        f1_1 = float(e1s) * pows[1, e1s - 1] if e1s > 0 else 0.0
        f1_2 = float(e2s) * pows[2, e2s - 1] if e2s > 0 else 0.0
        r_val += c_val * f0_0 * f0_1 * f0_2
        gr[0] += c_val * f1_0 * f0_1 * f0_2
        gr[1] += c_val * f0_0 * f1_1 * f0_2
        gr[2] += c_val * f0_0 * f0_1 * f1_2
        if need_second != 0:
            f2_0 = float(e0s * (e0s - 1)) * pows[0, e0s - 2] if e0s > 1 else 0.0
            f2_1 = float(e1s * (e1s - 1)) * pows[1, e1s - 2] if e1s > 1 else 0.0
            f2_2 = float(e2s * (e2s - 1)) * pows[2, e2s - 2] if e2s > 1 else 0.0
            h01, h02, h12 = (
                c_val * f1_0 * f1_1 * f0_2,
                c_val * f1_0 * f0_1 * f1_2,
                c_val * f0_0 * f1_1 * f1_2,
            )
            hr[0, 0] += c_val * f2_0 * f0_1 * f0_2
            hr[1, 1] += c_val * f0_0 * f2_1 * f0_2
            hr[2, 2] += c_val * f0_0 * f0_1 * f2_2
            hr[0, 1] += h01
            hr[1, 0] += h01
            hr[0, 2] += h02
            hr[2, 0] += h02
            hr[1, 2] += h12
            hr[2, 1] += h12

    ru = gr[0] * wu[0] + gr[1] * wu[1] + gr[2] * wu[2]
    rv = gr[0] * wv[0] + gr[1] * wv[1] + gr[2] * wv[2]
    for ax in range(3):
        yj[0, ax] = r_val * w0[ax]
        yj[1, ax] = ru * w0[ax] + r_val * wu[ax]
        yj[2, ax] = rv * w0[ax] + r_val * wv[ax]

    if need_second != 0:
        q_uu, q_uv, q_vv = 0.0, 0.0, 0.0
        for ax in range(3):
            for bx in range(3):
                q_uu += wu[ax] * hr[ax, bx] * wu[bx]
                q_uv += wu[ax] * hr[ax, bx] * wv[bx]
                q_vv += wv[ax] * hr[ax, bx] * wv[bx]
        ruu = gr[0] * wuu[0] + gr[1] * wuu[1] + gr[2] * wuu[2] + q_uu
        ruv = gr[0] * wuv[0] + gr[1] * wuv[1] + gr[2] * wuv[2] + q_uv
        rvv = gr[0] * wvv[0] + gr[1] * wvv[1] + gr[2] * wvv[2] + q_vv
        for ax in range(3):
            yj[3, ax] = ruu * w0[ax] + 2.0 * ru * wu[ax] + r_val * wuu[ax]
            yj[4, ax] = ruv * w0[ax] + ru * wv[ax] + rv * wu[ax] + r_val * wuv[ax]
            yj[5, ax] = rvv * w0[ax] + 2.0 * rv * wv[ax] + r_val * wvv[ax]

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
    return 2.02 * (  # pyright: ignore[reportReturnType]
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
    jet_buf: Arr[Fin[6], Fin[3], np.float64],  # pyright: ignore
    orient_sign: np.float64,
) -> np.float64:
    """Return ``K(x, y) * dS`` using ``normal * area == orient * (X_u x X_v)``."""
    ux, uy, uz = jet_buf[1, 0], jet_buf[1, 1], jet_buf[1, 2]
    vx, vy, vz = jet_buf[2, 0], jet_buf[2, 1], jet_buf[2, 2]
    return _dl_kernel_nrm_pt(
        tx - jet_buf[0, 0], ty - jet_buf[0, 1], tz - jet_buf[0, 2],
        orient_sign * (uy * vz - uz * vy), orient_sign * (uz * vx - ux * vz),
        orient_sign * (ux * vy - uy * vx),
        1.0,  # pyright: ignore[reportArgumentType]
    )


@kernel(non_polyhedral=True)
def _newton_dir_pt(
    px: np.float64, py: np.float64, pz: np.float64,
    jet_cur: Arr[Fin[6], Fin[3], np.float64],  # pyright: ignore
    abs_eig_flag: Int,
    out_dir: Arr[Fin[4], np.float64],  # pyright: ignore
):
    """Compute Newton or abs-eigenvalue step ``[du, dv, step_sz, t_step]``."""
    rx, ry, rz = px - jet_cur[0, 0], py - jet_cur[0, 1], pz - jet_cur[0, 2]
    xux, xuy, xuz = jet_cur[1, 0], jet_cur[1, 1], jet_cur[1, 2]
    xvx, xvy, xvz = jet_cur[2, 0], jet_cur[2, 1], jet_cur[2, 2]
    g1 = rx * xux + ry * xuy + rz * xuz
    g2 = rx * xvx + ry * xvy + rz * xvz
    e11 = xux * xux + xuy * xuy + xuz * xuz
    e12 = xux * xvx + xuy * xvy + xuz * xvz
    e22 = xvx * xvx + xvy * xvy + xvz * xvz
    a11 = e11 - (rx * jet_cur[3, 0] + ry * jet_cur[3, 1] + rz * jet_cur[3, 2])
    a12 = e12 - (rx * jet_cur[4, 0] + ry * jet_cur[4, 1] + rz * jet_cur[4, 2])
    a22 = e22 - (rx * jet_cur[5, 0] + ry * jet_cur[5, 1] + rz * jet_cur[5, 2])
    det = a11 * a22 - a12 * a12
    det_e = max(e11 * e22 - e12 * e12, 1.0e-300)

    du_v, dv_v = 0.0, 0.0
    if abs_eig_flag == 0:
        if a11 > 0.0 and det > 1.0e-3 * det_e:
            du_v = (a22 * g1 - a12 * g2) / det
            dv_v = (a11 * g2 - a12 * g1) / det
        else:
            du_v = (e22 * g1 - e12 * g2) / det_e
            dv_v = (e11 * g2 - e12 * g1) / det_e
    else:
        e11_s = max(e11, 1.0e-300)
        l1 = math.sqrt(e11_s)
        l2 = e12 / l1
        l3 = math.sqrt(max(e22 - l2 * l2, 1.0e-300))
        b11 = a11 / e11_s
        b12 = (a12 / l1 - b11 * l2) / l3
        b22 = (a22 - 2.0 * l2 * a12 / l1 + l2 * l2 * b11) / (l3 * l3)
        th = 0.5 * math.atan2(2.0 * b12, b11 - b22)
        cq, sq = math.cos(th), math.sin(th)
        la = b11 * cq * cq + 2.0 * b12 * cq * sq + b22 * sq * sq
        lb = b11 * sq * sq - 2.0 * b12 * cq * sq + b22 * cq * cq
        y1 = g1 / l1
        y2 = (g2 - l2 * y1) / l3
        z1 = (cq * y1 + sq * y2) / max(abs(la), 1.0e-9)
        z2 = (cq * y2 - sq * y1) / max(abs(lb), 1.0e-9)
        w1 = cq * z1 - sq * z2
        w2 = sq * z1 + cq * z2
        dv_v = w2 / l3
        du_v = (w1 - l2 * dv_v) / l1

    step_sz = math.sqrt(max(du_v * du_v * e11 + dv_v * dv_v * e22, 0.0))
    t_step = 1.0
    if abs_eig_flag != 0:
        max_d = max(abs(du_v), abs(dv_v))
        max_d = max(max_d, 1.0e-300)
        t_step = min(1.0, 0.4 / max_d)
    out_dir[0] = du_v
    out_dir[1] = dv_v
    out_dir[2] = step_sz
    out_dir[3] = t_step


@kernel(non_polyhedral=True)
def _gn_project_step_pt(
    tx: np.float64, ty: np.float64, tz: np.float64,
    u0: np.float64, u1: np.float64, v0: np.float64, v1: np.float64,
    jet_loc: Arr[Fin[6], Fin[3], np.float64],  # pyright: ignore
    uv_buf: Arr[Fin[2], np.float64],  # pyright: ignore
) -> Int:
    """Apply one projected Gauss--Newton step; return ``1`` if converged/singular."""
    rlx, rly, rlz = jet_loc[0, 0] - tx, jet_loc[0, 1] - ty, jet_loc[0, 2] - tz
    xux, xuy, xuz = jet_loc[1, 0], jet_loc[1, 1], jet_loc[1, 2]
    xvx, xvy, xvz = jet_loc[2, 0], jet_loc[2, 1], jet_loc[2, 2]
    gu = rlx * xux + rly * xuy + rlz * xuz
    gv = rlx * xvx + rly * xvy + rlz * xvz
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
    if abs(un - u_old) + abs(vn - v_old) < 1.0e-13:
        return 1
    return 0


@kernel(non_polyhedral=True)
def _sinh_scales_pt(
    tx: np.float64, ty: np.float64, tz: np.float64,
    jet_loc: Arr[Fin[6], Fin[3], np.float64],  # pyright: ignore
    scales_out: Arr[Fin[2], np.float64],  # pyright: ignore
):
    """Compute parameter-space sinh clustering scales ``[hu_s, hv_s]``."""
    dx, dy, dz = tx - jet_loc[0, 0], ty - jet_loc[0, 1], tz - jet_loc[0, 2]
    h_d = math.sqrt(dx * dx + dy * dy + dz * dz)
    ux, uy, uz = jet_loc[1, 0], jet_loc[1, 1], jet_loc[1, 2]
    vx, vy, vz = jet_loc[2, 0], jet_loc[2, 1], jet_loc[2, 2]
    lu_sc = max(math.sqrt(ux * ux + uy * uy + uz * uz), 1.0e-12)
    lv_sc = max(math.sqrt(vx * vx + vy * vy + vz * vz), 1.0e-12)
    scales_out[0] = max(h_d / lu_sc, 1.0e-12)
    scales_out[1] = max(h_d / lv_sc, 1.0e-12)


@kernel(non_polyhedral=True)
def _lagrange_1d_row_pt(
    t_val: np.float64,
    g_p: Arr[Fin[_n_p], np.float64],  # pyright: ignore
    bary_w: Arr[Fin[_n_p], np.float64],  # pyright: ignore
    out_row: Arr[Fin[24], np.float64],  # pyright: ignore
):
    """Evaluate 1D barycentric Lagrange weights at ``t_val`` into ``out_row``."""
    hit_idx = -1
    denom = 0.0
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
    t_01: Arr[Fin[_n_sinh], np.float64],  # pyright: ignore
    wt_01: Arr[Fin[_n_sinh], np.float64],  # pyright: ignore
    nodes_out: Arr[Fin[512], np.float64],  # pyright: ignore
    wts_out: Arr[Fin[512], np.float64],  # pyright: ignore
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


# ---------------------------------------------------------------------------
# 1. Unified Batched eval_jet Loopty @kernel
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def eval_jet_kernel(
    charts: Arr[Fin[_n_pts], np.int64],  # pyright: ignore
    u: Arr[Fin[_n_pts], np.float64],  # pyright: ignore
    v: Arr[Fin[_n_pts], np.float64],  # pyright: ignore
    mode_m: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_n: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],  # pyright: ignore
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],  # pyright: ignore
    coeffs: Arr[Fin[_n_terms], np.float64],  # pyright: ignore
    linear_map: Arr[Fin[3], Fin[3], np.float64],  # pyright: ignore
    center: Arr[Fin[3], np.float64],  # pyright: ignore
    max_exp: Int,
    jet_out: Arr[Fin[_n_pts], Fin[6], Fin[3], np.float64],  # pyright: ignore
    *,
    is_fourier: Const[bool] = True,  # pyright: ignore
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
                charts[i],
                math.tan(u[i]),  # pyright: ignore[reportArgumentType]
                math.tan(v[i]),  # pyright: ignore[reportArgumentType]
                cube_frames, exponents, coeffs, linear_map, center, max_exp, 1,
                jet_loc,
            )
        for r_i in range(6):
            for ax in range(3):
                jet_out[i, r_i, ax] = jet_loc[r_i, ax]


# ---------------------------------------------------------------------------
# 2. Unified Fused Newton / Abs-Eigenvalue Foot-Search Loopty @kernel
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def newton_foot_kernel(
    pts: Arr[Fin[_n_pts], Fin[3], np.float64],  # pyright: ignore
    charts: Arr[Fin[_n_pts], np.int64],  # pyright: ignore
    u_in: Arr[Fin[_n_pts], np.float64],  # pyright: ignore
    v_in: Arr[Fin[_n_pts], np.float64],  # pyright: ignore
    mode_m: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_n: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    eta_c0: Arr[Fin[3], np.float64],  # pyright: ignore
    eta_c1: Arr[Fin[3], np.float64],  # pyright: ignore
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],  # pyright: ignore
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],  # pyright: ignore
    coeffs: Arr[Fin[_n_terms], np.float64],  # pyright: ignore
    linear_map: Arr[Fin[3], Fin[3], np.float64],  # pyright: ignore
    center: Arr[Fin[3], np.float64],  # pyright: ignore
    max_exp: Int, eta_star: np.float64, c_norm: np.float64,
    max_iter: Int, use_slack_flag: Int, abs_eig_flag: Int,
    u_out: Arr[Fin[_n_pts], np.float64],  # pyright: ignore
    v_out: Arr[Fin[_n_pts], np.float64],  # pyright: ignore
    jet_out: Arr[Fin[_n_pts], Fin[6], Fin[3], np.float64],  # pyright: ignore
    *,
    is_fourier: Const[bool] = True,  # pyright: ignore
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
                ch_i,
                math.tan(u_cur),  # pyright: ignore[reportArgumentType]
                math.tan(v_cur),  # pyright: ignore[reportArgumentType]
                cube_frames, exponents, coeffs, linear_map, center, max_exp, 1,
                jet_cur,
            )
        dx0, dy0, dz0 = px - jet_cur[0, 0], py - jet_cur[0, 1], pz - jet_cur[0, 2]
        d2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0

        it = 0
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
                        ch_i,
                        math.tan(tu),  # pyright: ignore[reportArgumentType]
                        math.tan(tv),  # pyright: ignore[reportArgumentType]
                        cube_frames, exponents, coeffs, linear_map, center,
                        max_exp, 1, jet_try,
                    )
                tdx, tdy, tdz = (
                    px - jet_try[0, 0], py - jet_try[0, 1], pz - jet_try[0, 2]
                )
                q2 = tdx * tdx + tdy * tdy + tdz * tdz

                ok = 0
                if use_slack_flag != 0:
                    if q2 <= d2:
                        ok = 1
                    else:
                        if eps_cached < 0.0:
                            if is_fourier:
                                u_max_v = max(abs(u_cur), abs(v_cur)) + max(
                                    abs(du_v), abs(dv_v)
                                )
                                s0 = eta_c0[0] + eta_c1[0] * u_max_v
                                s1 = eta_c0[1] + eta_c1[1] * u_max_v
                                s2 = eta_c0[2] + eta_c1[2] * u_max_v
                                eta_full = (
                                    1.001
                                    * _UNIT_ROUNDING
                                    * math.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
                                )
                                eps_cached = _pos_rounding_slack_pt(
                                    d2, eta_full  # pyright: ignore[reportArgumentType]
                                )
                            else:
                                eps_cached = _pos_rounding_slack_pt(d2, eta_star)
                        x0, x1, x2 = jet_try[0, 0], jet_try[0, 1], jet_try[0, 2]
                        lo_eta = _UNIT_ROUNDING * (
                            8.0 * math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
                            - 7.0 * c_norm
                        )
                        if (
                            lo_eta > 0.0
                            and q2
                            <= d2
                            + _pos_rounding_slack_pt(
                                d2, lo_eta  # pyright: ignore[reportArgumentType]
                            )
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


# ---------------------------------------------------------------------------
# 3. Unified Fused Self-Panel Polar-Duffy Correction Loopty @kernel
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def self_duffy_kernel(
    charts: Arr[Fin[_n_pan], np.int64],  # pyright: ignore
    boxes: Arr[Fin[_n_pan], Fin[4], np.float64],  # pyright: ignore
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    normals: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    weights: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],  # pyright: ignore
    xi_all: Arr[Fin[_n_p2], Fin[_n_q], np.float64],  # pyright: ignore
    eta_all: Arr[Fin[_n_p2], Fin[_n_q], np.float64],  # pyright: ignore
    ref_w: Arr[Fin[_n_p2], Fin[_n_q], np.float64],  # pyright: ignore
    lu: Arr[Fin[_n_p2], Fin[_n_q], Fin[_n_p], np.float64],  # pyright: ignore
    lv: Arr[Fin[_n_p2], Fin[_n_q], Fin[_n_p], np.float64],  # pyright: ignore
    mode_m: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_n: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],  # pyright: ignore
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],  # pyright: ignore
    coeffs: Arr[Fin[_n_terms], np.float64],  # pyright: ignore
    linear_map: Arr[Fin[3], Fin[3], np.float64],  # pyright: ignore
    center: Arr[Fin[3], np.float64],  # pyright: ignore
    max_exp: Int,
    orient_sign: np.float64,
    corr_out: Arr[Fin[_n_work], Fin[_n_p2], np.float64],  # pyright: ignore
    *,
    is_fourier: Const[bool] = True,  # pyright: ignore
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
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        jac_h = hu * hv

        kw_sum = 0.0
        for q in Fin[_n_q]:
            u_q = um + hu * xi_all[i_nd, q]
            v_q = vm + hv * eta_all[i_nd, q]
            if is_fourier:
                _fourier_jet_pt(
                    u_q, v_q, mode_m, mode_n, mode_a, mode_b, mode_g, mode_d,
                    center, 0, jet_loc,
                )
            else:
                _star_jet_from_tan_pt(
                    ch_e,
                    math.tan(u_q),  # pyright: ignore[reportArgumentType]
                    math.tan(v_q),  # pyright: ignore[reportArgumentType]
                    cube_frames, exponents, coeffs, linear_map, center, max_exp, 0,
                    jet_loc,
                )
            kw = (
                _dl_kernel_times_area_pt(tx, ty, tz, jet_loc, orient_sign)
                * jac_h
                * ref_w[i_nd, q]
            )
            kw_sum += kw
            for a_i in Fin[_n_p]:
                lu_kw = kw * lu[i_nd, q, a_i]
                base = a_i * _n_p
                for b_i in Fin[_n_p]:
                    corr_out[w_idx, base + b_i] += lu_kw * lv[i_nd, q, b_i]
        corr_out[w_idx, i_nd] -= kw_sum


# ---------------------------------------------------------------------------
# 4. Off-Panel Near-BIE Classifier & Separable Upsampled Row @kernels
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def near_bie_classify_kernel(
    pair_tgt: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    pair_pan: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],  # pyright: ignore
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    side_lengths: Arr[Fin[_n_pan], np.float64],  # pyright: ignore
    far_ratio: np.float64, sinh_ratio: np.float64,
    kind_out: Arr[Fin[_n_pairs], np.int32],  # pyright: ignore
    jmin_out: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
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
        d_min = math.sqrt(r2_min)
        l_e = side_lengths[e]
        jmin_out[k] = j_min
        if d_min < sinh_ratio * l_e:
            kind_out[k] = 2
        elif d_min < far_ratio * l_e:
            kind_out[k] = 1
        else:
            kind_out[k] = 0


@kernel(non_polyhedral=True)
def near_bie_upsample_rows_kernel(
    pair_tgt: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    pair_pan: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],  # pyright: ignore
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    normals: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    weights: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],  # pyright: ignore
    up_pts: Arr[Fin[_n_pan], Fin[_n_up2], Fin[3], np.float64],  # pyright: ignore
    up_nrms: Arr[Fin[_n_pan], Fin[_n_up2], Fin[3], np.float64],  # pyright: ignore
    up_wts: Arr[Fin[_n_pan], Fin[_n_up2], np.float64],  # pyright: ignore
    lu_1d: Arr[Fin[_n_up], Fin[_n_p], np.float64],  # pyright: ignore
    lv_1d: Arr[Fin[_n_up], Fin[_n_p], np.float64],  # pyright: ignore
    delta_out: Arr[Fin[_n_pairs], Fin[_n_p2], np.float64],  # pyright: ignore
    diag_out: Arr[Fin[_n_pairs], np.float64],  # pyright: ignore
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
                lr = lu_1d[qu, r]
                r_base = r * _n_p
                for s in Fin[_n_p]:
                    delta_out[k, r_base + s] += lr * t_vec[s]

        row_sum = 0.0
        for j in Fin[_n_p2]:
            row_sum += delta_out[k, j]
        diag_out[k] = -row_sum


# ---------------------------------------------------------------------------
# 5. Unified Single-Stage Separable 1D-Sinh Kernel (DL Close & Near-BIE Rows)
# ---------------------------------------------------------------------------


@kernel(non_polyhedral=True)
def separable_sinh_panel_kernel(
    pair_tgt: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    pair_pan: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    pair_jmin: Arr[Fin[_n_pairs], np.int64],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], np.float64],  # pyright: ignore
    mu_foot: Arr[Fin[_n_tgt], np.float64],  # pyright: ignore
    foot_panel: Arr[Fin[_n_tgt], np.int64],  # pyright: ignore
    foot_u: Arr[Fin[_n_tgt], np.float64],  # pyright: ignore
    foot_v: Arr[Fin[_n_tgt], np.float64],  # pyright: ignore
    charts: Arr[Fin[_n_pan], np.int64],  # pyright: ignore
    boxes: Arr[Fin[_n_pan], Fin[4], np.float64],  # pyright: ignore
    nodes: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    normals: Arr[Fin[_n_pan], Fin[_n_p2], Fin[3], np.float64],  # pyright: ignore
    weights: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],  # pyright: ignore
    side_lengths: Arr[Fin[_n_pan], np.float64],  # pyright: ignore
    mu_pan: Arr[Fin[_n_pan], Fin[_n_p2], np.float64],  # pyright: ignore
    g_p: Arr[Fin[_n_p], np.float64],  # pyright: ignore
    bary_w: Arr[Fin[_n_p], np.float64],  # pyright: ignore
    t_01: Arr[Fin[_n_sinh], np.float64],  # pyright: ignore
    wt_01: Arr[Fin[_n_sinh], np.float64],  # pyright: ignore
    mode_m: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_n: Arr[Fin[_n_modes], np.int64],  # pyright: ignore
    mode_a: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_b: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_g: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    mode_d: Arr[Fin[_n_modes], Fin[3], np.float64],  # pyright: ignore
    cube_frames: Arr[Fin[6], Fin[3], Fin[3], np.float64],  # pyright: ignore
    exponents: Arr[Fin[_n_terms], Fin[3], np.int64],  # pyright: ignore
    coeffs: Arr[Fin[_n_terms], np.float64],  # pyright: ignore
    linear_map: Arr[Fin[3], Fin[3], np.float64],  # pyright: ignore
    center: Arr[Fin[3], np.float64],  # pyright: ignore
    max_exp: Int, orient_sign: np.float64,
    close_ratio: np.float64, sinh_div: np.float64,
    scalar_out: Arr[Fin[_n_pairs], np.float64],  # pyright: ignore
    row_out: Arr[Fin[_n_row_out], Fin[_n_p2], np.float64],  # pyright: ignore
    overflow_out: Arr[Fin[_n_pairs], np.int32],  # pyright: ignore
    *,
    is_fourier: Const[bool] = True,  # pyright: ignore
    row_mode: Const[bool] = False,  # pyright: ignore
):
    """Evaluate separable 1D-sinh close DL scalar or off-panel BIE row."""
    for k in Fin[_n_pairs]:
        ti, e = pair_tgt[k], pair_pan[k]
        ch_e = charts[e]
        tx, ty, tz = targets[ti, 0], targets[ti, 1], targets[ti, 2]
        mu0 = 0.0 if row_mode else mu_foot[ti]

        r2_min = 1.0e300
        j_min = pair_jmin[k] if row_mode else 0
        naive_e = 0.0
        for j in Fin[_n_p2]:
            dx = tx - nodes[e, j, 0]
            dy = ty - nodes[e, j, 1]
            dz = tz - nodes[e, j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            if not row_mode and r2 < r2_min:
                r2_min, j_min = r2, j
            k_nv = _dl_kernel_nrm_pt(
                dx, dy, dz,
                normals[e, j, 0], normals[e, j, 1], normals[e, j, 2],
                weights[e, j],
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
                        ch_e,
                        math.tan(uv_buf[0]),  # pyright: ignore[reportArgumentType]
                        math.tan(uv_buf[1]),  # pyright: ignore[reportArgumentType]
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
                ch_e,
                math.tan(u_s),  # pyright: ignore[reportArgumentType]
                math.tan(v_s),  # pyright: ignore[reportArgumentType]
                cube_frames, exponents, coeffs, linear_map, center, max_exp, 0,
                jet_loc,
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
                    lr = lu_row[r]
                    r_base = r * _n_p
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
                        ch_e,
                        tan_ua,  # pyright: ignore[reportArgumentType]
                        tan_v[b], cube_frames, exponents, coeffs,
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
                    lr = lu_row[r]
                    r_base = r * _n_p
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


# ---------------------------------------------------------------------------
# Schedule Registry, StageBundle Compilation & Host Dispatch Helpers
# ---------------------------------------------------------------------------


def _stage_spec(
    kern: Any, loop_name: str, dyn_chunk: int | None = None, **consts: bool
) -> tuple[Any, dict[str, bool], str, int | None]:
    """Pack a stage registration tuple for :data:`_CUTCELL_GEOM_STAGES`."""
    return (kern, consts, loop_name, dyn_chunk)


_CUTCELL_GEOM_STAGES: dict[str, tuple[Any, dict[str, bool], str, int | None]] = {
    "eval_jet_fourier": _stage_spec(eval_jet_kernel, "i", is_fourier=True),
    "eval_jet_star": _stage_spec(eval_jet_kernel, "i", is_fourier=False),
    "newton_fourier": _stage_spec(newton_foot_kernel, "i", 64, is_fourier=True),
    "newton_star": _stage_spec(newton_foot_kernel, "i", 64, is_fourier=False),
    "self_duffy_fourier": _stage_spec(
        self_duffy_kernel, "w_idx", 16, is_fourier=True
    ),
    "self_duffy_star": _stage_spec(
        self_duffy_kernel, "w_idx", 16, is_fourier=False
    ),
    "near_bie_classify": _stage_spec(near_bie_classify_kernel, "k"),
    "near_bie_upsample_rows": _stage_spec(near_bie_upsample_rows_kernel, "k", 32),
    "eval_dl_close_fourier": _stage_spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=True, row_mode=False
    ),
    "eval_dl_close_star": _stage_spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=False, row_mode=False
    ),
    "near_bie_sinh_fourier": _stage_spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=True, row_mode=True
    ),
    "near_bie_sinh_star": _stage_spec(
        separable_sinh_panel_kernel, "k", 16, is_fourier=False, row_mode=True
    ),
}

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"attempted": False, "stages": None}


def effective_cpu_threads(max_cap: int = 16) -> int:
    """Return active OpenMP thread count from Loopty or ``OMP_NUM_THREADS``."""
    get_nt: Any = getattr(getattr(loopty, "runtime", None), "get_num_threads", None)
    if callable(get_nt):
        try:
            raw_nt: Any = get_nt()
            nt = int(raw_nt)
            if nt > 0:
                return min(nt, max_cap)
        except Exception:
            pass
    env_nt = os.environ.get("OMP_NUM_THREADS")
    if env_nt and env_nt.isdigit() and int(env_nt) > 0:
        return min(int(env_nt), max_cap)
    return 1


def cutcell_geom_schedule(stage_name: str) -> Schedule:
    """Return the checked CPU OpenMP :class:`loopty.Schedule` for *stage_name*."""
    kern, const_kw, loop_name, dyn_chunk = _CUTCELL_GEOM_STAGES[stage_name]
    spec = kern.specialize(**const_kw) if const_kw else kern
    sched = Schedule(spec, target="c").parallelize_disjoint(loop_name)
    if dyn_chunk is not None:
        sched = sched.schedule_dynamic(loop_name, chunk=dyn_chunk)
    return sched


def _get_compiled_stages() -> dict[str, Any] | None:
    """Compile and cache all 12 geometry/BIE stages in one ``StageBundle``."""
    if _BUNDLE_STATE["attempted"]:
        return _BUNDLE_STATE["stages"]
    with _BUNDLE_LOCK:
        if _BUNDLE_STATE["attempted"]:
            return _BUNDLE_STATE["stages"]
        stage_bundle_cls = getattr(loopty, "StageBundle", None)
        if (
            not native_c_available()
            or stage_bundle_cls is None
            or local_scratch is None
        ):
            _BUNDLE_STATE["attempted"] = True
            return None
        schedules = {
            name: cutcell_geom_schedule(name) for name in _CUTCELL_GEOM_STAGES
        }
        compiled = stage_bundle_cls(
            schedules, name="volumential_cutcell_geom_bie_v3", openmp=True
        ).compile()
        _BUNDLE_STATE["stages"] = {name: compiled[name] for name in schedules}
        _BUNDLE_STATE["attempted"] = True
        return _BUNDLE_STATE["stages"]


@lru_cache(maxsize=32)
def _barycentric_weights_1d(nodes_bytes: bytes, n_p: int) -> np.ndarray:
    """Return read-only cached 1D barycentric Lagrange weights for Gauss nodes."""
    s = np.frombuffer(nodes_bytes, dtype=np.float64).reshape(n_p)
    w = np.array(
        [1.0 / float(np.prod(s[i] - np.delete(s, i))) for i in range(n_p)],
        dtype=np.float64,
    )
    w.setflags(write=False)
    return w


def _f64(arr: Any) -> np.ndarray:
    """Return a contiguous float64 view/copy of *arr*."""
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i64(arr: Any) -> np.ndarray:
    """Return a contiguous int64 view/copy of *arr*."""
    return np.ascontiguousarray(arr, dtype=np.int64)


def _surface_geom_kwargs(
    surface: Any, *, max_modes: int | None = None
) -> tuple[bool, dict[str, Any]] | None:
    """Return ``(is_fourier, geom_kwargs)`` for *surface*, or ``None``."""
    if surface.kind == "fourier":
        pack = getattr(surface, "_loopty_fourier_pack", None)
        if pack is None:
            modes = surface._active_fourier_modes
            if len(modes) == 0:
                m_arr, n_arr = _DUMMY_I64_1, _DUMMY_I64_1
                a_arr = b_arr = g_arr = d_arr = _DUMMY_F64_1X3
            else:
                m_arr = _i64([it[0] for it in modes])
                n_arr = _i64([it[1] for it in modes])
                a_arr, b_arr, g_arr, d_arr = (
                    _f64([it[k] for it in modes]) for k in (2, 3, 4, 5)
                )
            p_arr = surface.fourier_coeffs
            nm, nn = p_arr.shape[0], p_arr.shape[1]
            active = np.any(p_arr != 0.0, axis=(2, 3))
            nt = int(np.sum(active))
            mn_sum = (
                np.arange(nm, dtype=np.float64)[:, None]
                + np.arange(nn, dtype=np.float64)[None, :]
            )[:, :, None]
            z = np.sum(np.abs(p_arr), axis=2)
            m_act = active[:, :, None]
            a_sum = np.sum(np.where(m_act, z, 0.0), axis=(0, 1))
            b0 = np.sum(np.where(m_act, z * 6.0, 0.0), axis=(0, 1))
            eta_c0 = _f64(b0 + float(nt + 1) * a_sum + np.abs(surface.center))
            eta_c1 = _f64(np.sum(np.where(m_act, z * mn_sum, 0.0), axis=(0, 1)))
            pack = {
                "mode_m": m_arr, "mode_n": n_arr, "mode_a": a_arr, "mode_b": b_arr,
                "mode_g": g_arr, "mode_d": d_arr, "eta_c0": eta_c0, "eta_c1": eta_c1,
                "cube_frames": _DUMMY_F64_6X3X3, "exponents": _DUMMY_I64_1X3,
                "coeffs": _DUMMY_F64_1, "linear_map": _DUMMY_F64_3X3,
                "center": _f64(surface.center), "max_exp": 0, "eta_star": 0.0,
            }
            surface._loopty_fourier_pack = pack
        if max_modes is not None and len(pack["mode_m"]) > max_modes:
            return None
        return True, pack

    if surface.kind == "star":
        if not hasattr(surface, "_loopty_star_pack"):
            from volumential.fmm.cutcell_local_fit.basis import _CUBE_FACE_FRAMES

            exp_arr = _i64(surface.exponents)
            max_exp = int(exp_arr.max()) if exp_arr.size else 0
            if max_exp > _STAR_MAX_EXP_FAST:
                surface._loopty_star_pack = None
                return None
            surface._loopty_star_pack = {
                "mode_m": _DUMMY_I64_1, "mode_n": _DUMMY_I64_1,
                "mode_a": _DUMMY_F64_1X3, "mode_b": _DUMMY_F64_1X3,
                "mode_g": _DUMMY_F64_1X3, "mode_d": _DUMMY_F64_1X3,
                "eta_c0": _DUMMY_F64_3, "eta_c1": _DUMMY_F64_3,
                "cube_frames": _f64(_CUBE_FACE_FRAMES), "exponents": exp_arr,
                "coeffs": _f64(surface.coefficients),
                "linear_map": _f64(surface.linear_map),
                "center": _f64(surface.center), "max_exp": int(max_exp),
                "eta_star": float(surface.position_rounding_bound(0.0)),
            }
        pack_star: dict[str, Any] | None = surface._loopty_star_pack
        if pack_star is None:
            return None
        return False, pack_star
    return None


def _base_geom_args(geom: dict[str, Any]) -> dict[str, Any]:
    """Return surface geometry arguments common to jet/duffy/sinh kernels."""
    return {
        k: geom[k]
        for k in (
            "mode_m", "mode_n", "mode_a", "mode_b", "mode_g", "mode_d",
            "cube_frames", "exponents", "coeffs", "linear_map", "center",
            "max_exp",
        )
    }


def eval_jet_compiled(
    surface: Any, charts: np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray | None:
    """Evaluate surface jet via compiled OpenMP Loopty kernel, or ``None``."""
    stages = _get_compiled_stages()
    if stages is None:
        return None
    n_pts = len(u)
    if n_pts == 0:
        return np.zeros((0, 6, 3), dtype=np.float64)
    packed = _surface_geom_kwargs(surface)
    if packed is None:
        return None
    is_f, geom = packed
    jet_out = np.empty((n_pts, 6, 3), dtype=np.float64)
    stages["eval_jet_fourier" if is_f else "eval_jet_star"](
        charts=_i64(charts), u=_f64(u), v=_f64(v), jet_out=jet_out,
        **_base_geom_args(geom),
    )
    return jet_out


def newton_batch_compiled(
    surface: Any, points: np.ndarray, charts: np.ndarray,
    u_init: np.ndarray, v_init: np.ndarray, *,
    max_iter: int = 60, use_rounding_slack: bool = True,
    abs_eigenvalue_step: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Run compiled OpenMP Newton foot search; return ``(u, v, jet)`` or ``None``."""
    stages = _get_compiled_stages()
    if stages is None:
        return None
    m = len(points)
    if m == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 6, 3), dtype=np.float64),
        )
    packed = _surface_geom_kwargs(surface)
    if packed is None:
        return None
    is_f, geom = packed
    u_out = np.empty(m, dtype=np.float64)
    v_out = np.empty(m, dtype=np.float64)
    jet_out = np.empty((m, 6, 3), dtype=np.float64)
    stages["newton_fourier" if is_f else "newton_star"](
        pts=_f64(points), charts=_i64(charts), u_in=_f64(u_init), v_in=_f64(v_init),
        c_norm=float(np.linalg.norm(surface.center)), max_iter=int(max_iter),
        use_slack_flag=int(bool(use_rounding_slack)),
        abs_eig_flag=int(bool(abs_eigenvalue_step)),
        u_out=u_out, v_out=v_out, jet_out=jet_out, **geom,
    )
    return u_out, v_out, jet_out


def build_self_panel_duffy_compiled(
    mesh: Any, xi_all: np.ndarray, eta_all: np.ndarray,
    ref_w: np.ndarray, lu: np.ndarray, lv: np.ndarray,
) -> np.ndarray | None:
    """Build per-panel ``(n_panels, p^2, p^2)`` Duffy correction in OpenMP C99."""
    stages = _get_compiled_stages()
    if stages is None:
        return None
    n_pan = mesh.n_panels
    p2 = mesh.order * mesh.order
    if n_pan == 0:
        return np.zeros((0, p2, p2), dtype=np.float64)
    packed = _surface_geom_kwargs(mesh.surface)
    if packed is None:
        return None
    is_f, geom = packed
    corr_flat = np.empty((n_pan * p2, p2), dtype=np.float64)
    stages["self_duffy_fourier" if is_f else "self_duffy_star"](
        charts=_i64(mesh.charts), boxes=_f64(mesh.boxes), nodes=_f64(mesh.nodes),
        normals=_f64(mesh.normals), weights=_f64(mesh.weights), xi_all=_f64(xi_all),
        eta_all=_f64(eta_all), ref_w=_f64(ref_w), lu=_f64(lu), lv=_f64(lv),
        orient_sign=float(mesh.surface.orientation_sign), corr_out=corr_flat,
        **_base_geom_args(geom),
    )
    return corr_flat.reshape(n_pan, p2, p2)


def classify_near_bie_pairs_compiled(
    mesh: Any, pair_tgt: np.ndarray, pair_pan: np.ndarray, targets: np.ndarray,
    *, far_ratio: float, sinh_ratio: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Classify off-panel BIE pairs into far/upsample/sinh in OpenMP C99."""
    stages = _get_compiled_stages()
    if stages is None:
        return None
    n_pairs = len(pair_tgt)
    if n_pairs == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64)
    kind_out = np.empty(n_pairs, dtype=np.int32)
    jmin_out = np.empty(n_pairs, dtype=np.int64)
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
    """Build upsampled off-panel BIE correction ``(delta, diag)`` in OpenMP C99."""
    stages = _get_compiled_stages()
    if stages is None or mesh.order > _MAX_PANEL_P:
        return None
    n_pairs = len(pair_tgt)
    p2 = mesh.order * mesh.order
    if n_pairs == 0:
        return np.zeros((0, p2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    delta_out = np.empty((n_pairs, p2), dtype=np.float64)
    diag_out = np.empty(n_pairs, dtype=np.float64)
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
    """Invoke compiled ``separable_sinh_panel_kernel`` in scalar or row mode."""
    stages = _get_compiled_stages()
    if stages is None or len(g_p) > _MAX_PANEL_P:
        return None
    n_pairs = len(pair_tgt)
    p2 = mesh.order * mesh.order
    packed = _surface_geom_kwargs(mesh.surface, max_modes=_MAX_FOURIER_MODES)
    if packed is None:
        return None
    is_f, geom = packed
    gp_c = _f64(g_p)
    scalar_out = np.empty(n_pairs, dtype=np.float64)
    row_out = (
        np.empty((n_pairs, p2), dtype=np.float64)
        if row_mode
        else np.zeros((1, p2), dtype=np.float64)
    )
    overflow_out = np.empty(n_pairs, dtype=np.int32)
    prefix = "near_bie_sinh_" if row_mode else "eval_dl_close_"
    stages[prefix + ("fourier" if is_f else "star")](
        pair_tgt=_i64(pair_tgt), pair_pan=_i64(pair_pan),
        pair_jmin=_i64(pair_jmin), targets=_f64(targets),
        mu_foot=_f64(mu_foot), foot_panel=_i64(foot_panel), foot_u=_f64(foot_u),
        foot_v=_f64(foot_v), charts=_i64(mesh.charts), boxes=_f64(mesh.boxes),
        nodes=_f64(mesh.nodes), normals=_f64(mesh.normals),
        weights=_f64(mesh.weights), side_lengths=_f64(mesh.side_lengths),
        mu_pan=_f64(mu_pan), g_p=gp_c,
        bary_w=_barycentric_weights_1d(gp_c.tobytes(), len(gp_c)),
        t_01=_f64(t_01), wt_01=_f64(wt_01),
        orient_sign=float(mesh.surface.orientation_sign),
        close_ratio=float(close_ratio), sinh_div=float(sinh_div),
        scalar_out=scalar_out, row_out=row_out, overflow_out=overflow_out,
        **_base_geom_args(geom),
    )
    return scalar_out, row_out, overflow_out


def eval_dl_close_pairs_compiled(
    mesh: Any, mu_pan: np.ndarray, targets: np.ndarray, mu_foot: np.ndarray,
    foot_panel: np.ndarray, foot_u: np.ndarray, foot_v: np.ndarray,
    pair_tgt: np.ndarray, pair_pan: np.ndarray, g_p: np.ndarray,
    t_01: np.ndarray, wt_01: np.ndarray, *, close_ratio: float,
    sinh_div: float = 2.5,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate close-panel double-layer corrections in one OpenMP pass."""
    n_pairs = len(pair_tgt)
    if n_pairs == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int32)
    res = _run_separable_sinh_stage(
        mesh, pair_tgt, pair_pan, np.zeros(n_pairs, dtype=np.int64), targets,
        mu_foot, foot_panel, foot_u, foot_v, mu_pan, g_p, t_01, wt_01,
        close_ratio=close_ratio, sinh_div=sinh_div, row_mode=False,
    )
    if res is None:
        return None
    return res[0], res[2]


def eval_near_bie_sinh_rows_compiled(
    mesh: Any, pair_tgt: np.ndarray, pair_pan: np.ndarray,
    pair_jmin: np.ndarray, targets: np.ndarray, g_p: np.ndarray,
    t_01: np.ndarray, wt_01: np.ndarray, *, sinh_div: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build touching-edge off-panel BIE ``(delta, diag, overflow)`` in C99."""
    n_pairs = len(pair_tgt)
    p2 = mesh.order * mesh.order
    if n_pairs == 0:
        return (
            np.zeros((0, p2), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int32),
        )
    n_tgt = len(targets)
    res = _run_separable_sinh_stage(
        mesh, pair_tgt, pair_pan, pair_jmin, targets,
        np.zeros(n_tgt, dtype=np.float64), np.full(n_tgt, -1, dtype=np.int64),
        np.zeros(n_tgt, dtype=np.float64), np.zeros(n_tgt, dtype=np.float64),
        np.zeros((mesh.n_panels, p2), dtype=np.float64), g_p, t_01, wt_01,
        close_ratio=1.0e30, sinh_div=sinh_div, row_mode=True,
    )
    if res is None:
        return None
    return res[1], res[0], res[2]
