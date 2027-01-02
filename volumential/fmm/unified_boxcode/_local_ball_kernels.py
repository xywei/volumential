# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Verified ``Real``-polymorphic Loopty kernels for local-ball layer potentials."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, Const, DType, Fin, Ragged, Real, dims, kernel, scratch
from loopty.math import cos, exp, log, sin, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm.unified_boxcode.kernels import _kernels as _uk


(
    n_panels, n_quads, n_pts, n_boxes, n_chunks, n_modes, n_rhs, q_ord,
    n_t, n_b, n_fine, blk, deg_p1, n_comp, n_vec, n_slots, n_perms,
    n_dim, n_in, n_out,
) = dims(
    "n_panels n_quads n_pts n_boxes n_chunks n_modes n_rhs q_ord "
    "n_t n_b n_fine blk deg_p1 n_comp n_vec n_slots n_perms n_dim n_in n_out"
)
cnbr, T_val = Ragged("cnbr"), DType("T_val", default=Real, kind="floating")

def _eval_3d_k_into(
    kv: Any, dx: Any, dy: Any, dz: Any, nx: Any, ny: Any, nz: Any, r2_min: Any,
    w_base: Any, param: Any, one: Any, zero: Any, kid: int, is_d: int, is_st: bool,
) -> None:
    r2 = dx * dx + dy * dy + dz * dz
    r, wt = sqrt(where(r2 > r2_min, r2, one)), where(r2 > r2_min, w_base, zero)
    if is_st:
        ir, ir3 = wt / r, (wt / r) / (r * r)
        kv[0], kv[1], kv[2] = ir + ir3 * dx * dx, ir3 * dx * dy, ir3 * dx * dz
        kv[3], kv[4], kv[5] = ir + ir3 * dy * dy, ir3 * dy * dz, ir + ir3 * dz * dz
    elif is_d == 1:
        fac, pr = wt * (dx * nx + dy * ny + dz * nz) / (r * r * r), param * r
        kv[0], kv[1] = (
            (fac, zero) if kid == 0 else (
                (fac * (one + pr) * exp(-pr), zero) if kid == 1 else (
                    fac * (cos(pr) + pr * sin(pr)),
                    fac * (sin(pr) - pr * cos(pr)),
                )
            )
        )
    else:
        ir, pr = wt / r, param * r
        kv[0], kv[1] = (
            (ir, zero) if kid == 0 else (
                (ir * exp(-pr), zero) if kid == 1 else (ir * cos(pr), ir * sin(pr))
            )
        )

def _acc_3d_k(
    c_out: Any, q: Any, a: Any, b: Any, kv: Any, mult: Any, is_st: bool,
    kid: int, sign: int,
) -> None:
    if is_st:
        for ci in c_out.dom[q]:
            c_out[q, ci, a, b] += kv[ci] * mult if sign > 0 else -kv[ci]
    else:
        c_out[q, 0, a, b] += kv[0] * mult if sign > 0 else -kv[0]
        if kid == 2:
            c_out[q, 1, a, b] += kv[1] * mult if sign > 0 else -kv[1]

def _fill_qbx_2d(
    bas: Any, zx: Any, zy: Any, init0: Any, init1: Any, neg_im: bool
) -> None:
    cur, nxt = scratch((2,), T_val), scratch((2,), T_val)
    cur[0], cur[1] = init0, init1
    for m in bas.dom:
        bas[m, 0], bas[m, 1] = cur[0], (-cur[1] if neg_im else cur[1])
        nxt[0], nxt[1] = cur[0] * zx - cur[1] * zy, cur[0] * zy + cur[1] * zx
        cur[0], cur[1] = nxt[0], nxt[1]

def _fill_qbx_3d(
    bas: Any, q_c: int, ux: Any, uy: Any, uz: Any, scale: Any, one: Any, zero: Any
) -> None:
    m_tab, az, na, pz = (scratch(s, T_val) for s in ((q_c,), (2,), (2,), (1,)))
    az[0], az[1], pz[0] = one, zero, scale
    for m in m_tab.dom:
        m_tab[m] = az[0] + az[1]
        na[0], na[1] = az[0] * ux - az[1] * uy, az[0] * uy + az[1] * ux
        az[0], az[1] = na[0], na[1]
    for lv in bas.dom:
        for m2 in bas.dom[lv]:
            bas[lv, m2] = pz[0] * m_tab[m2]
        pz[0] = pz[0] * uz

@kernel
def _local_ball_apply_c_kernel(
    c_blk: Arr[Fin[n_quads], Fin[n_slots], Fin[n_comp], Fin[n_t], Fin[n_b], T_val],
    s_pans: Arr[Fin[n_quads], Fin[n_slots], Fin[n_panels]],
    s_perms: Arr[Fin[n_quads], Fin[n_slots], Fin[n_perms]],
    d4_perms: Arr[Fin[n_perms], Fin[n_b], Fin[n_b]],
    src: Arr[Fin[n_panels], Fin[n_vec], Fin[n_b], Fin[n_rhs], T_val], zero: T_val,
    out: Arr[Fin[n_quads], Fin[n_vec], Fin[n_t], Fin[n_rhs], T_val],
    *, dim: Const[int] = 2, is_stokes: Const[bool] = False,
    n_comp: Const[int] = 1, n_vec: Const[int] = 1,
):
    for q in out.dom:
        for a in out.dom[q, 0]:
            for v0 in out.dom[q]:
                for r0 in out.dom[q, v0, a]:
                    out[q, v0, a, r0] = zero
            for s in c_blk.dom[q]:
                sp, pid = s_pans[q, s], s_perms[q, s]
                for b in c_blk.dom[q, s, 0, a]:
                    bs = d4_perms[pid, b]
                    g = scratch(((6 if dim == 3 else 3) if is_stokes else 1,), T_val)
                    for c1 in g.dom:
                        g[c1] = c_blk[q, s, c1, a, b]
                    for r in out.dom[q, 0, a]:
                        if is_stokes:
                            f0, f1 = src[sp, 0, bs, r], src[sp, 1, bs, r]
                            if dim == 3:
                                f2 = src[sp, 2, bs, r]
                                out[q, 0, a, r] += g[0] * f0 + g[1] * f1 + g[2] * f2
                                out[q, 1, a, r] += g[1] * f0 + g[3] * f1 + g[4] * f2
                                out[q, 2, a, r] += g[2] * f0 + g[4] * f1 + g[5] * f2
                            else:
                                out[q, 0, a, r] += g[0] * f0 + g[1] * f1
                                out[q, 1, a, r] += g[1] * f0 + g[2] * f1
                        else:
                            out[q, 0, a, r] += g[0] * src[sp, 0, bs, r]

@kernel
def _local_ball_build_3d_c_kernel(
    pan_data: Arr[Fin[n_panels], Fin[8], Fin[n_b], T_val],
    quad_t_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_t_nodes: Arr[Fin[n_quads], Fin[n_t], Fin[n_b]],
    quad_s_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_s_perm: Arr[Fin[n_quads], Fin[8]],
    quad_mask: Arr[Fin[n_quads], T_val],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    l_ref: Arr[Fin[n_t], Fin[n_fine], Fin[n_b], T_val],
    w_ref: Arr[Fin[n_t], Fin[n_fine], T_val],
    param: T_val, inv_scale: T_val, sub_r2_min: T_val, eps_r2: T_val,
    one: T_val, zero: T_val,
    c_out: Arr[Fin[n_quads], Fin[n_comp], Fin[n_t], Fin[n_b], T_val],
    *, kernel_id: Const[int] = 0, is_double: Const[int] = 0,
    is_stokes: Const[bool] = False, n_comp: Const[int] = 2,
):
    for q in c_out.dom:
        tp, sp, pid, act = quad_t_pan[q], quad_s_pan[q], quad_s_perm[q], quad_mask[q]
        for a in c_out.dom[q, 0]:
            ti = quad_t_nodes[q, a]
            tx, ty, tz = (pan_data[tp, c, ti] for c in range(3))
            for c0 in c_out.dom[q]:
                for b0 in c_out.dom[q, c0, a]:
                    c_out[q, c0, a, b0] = zero
            for m in w_ref.dom[a]:
                ag = scratch((7 if is_double == 1 else 4,), T_val)
                for g0 in ag.dom:
                    ag[g0] = zero
                for b in l_ref.dom[a, m]:
                    bs, lv = d4_perms[pid, b], l_ref[a, m, b]
                    for ch in range(4):
                        ag[ch] += lv * pan_data[sp, ch, bs]
                    if is_double == 1:
                        for ch in range(3):
                            ag[4 + ch] += lv * pan_data[sp, 5 + ch, bs]
                kv = scratch((6 if is_stokes else 2,), T_val)
                nx_m = ag[4] if is_double == 1 else zero
                ny_m = ag[5] if is_double == 1 else zero
                nz_m = ag[6] if is_double == 1 else zero
                _eval_3d_k_into(
                    kv, tx - ag[0], ty - ag[1], tz - ag[2], nx_m, ny_m, nz_m,
                    eps_r2, act * w_ref[a, m] * ag[3] * inv_scale, param,
                    one, zero, kernel_id, is_double, is_stokes,
                )
                for b2 in c_out.dom[q, 0, a]:
                    _acc_3d_k(c_out, q, a, b2, kv, l_ref[a, m, b2],
                              is_stokes, kernel_id, 1)
            for b3 in c_out.dom[q, 0, a]:
                bs3, ks = d4_perms[pid, b3], scratch((6 if is_stokes else 2,), T_val)
                nx3 = pan_data[sp, 5, bs3] if is_double == 1 else zero
                ny3 = pan_data[sp, 6, bs3] if is_double == 1 else zero
                nz3 = pan_data[sp, 7, bs3] if is_double == 1 else zero
                _eval_3d_k_into(
                    ks, tx - pan_data[sp, 0, bs3], ty - pan_data[sp, 1, bs3],
                    tz - pan_data[sp, 2, bs3], nx3, ny3, nz3,
                    sub_r2_min, act * pan_data[sp, 4, bs3] * inv_scale, param,
                    one, zero, kernel_id, is_double, is_stokes,
                )
                _acc_3d_k(c_out, q, a, b3, ks, one, is_stokes, kernel_id, -1)

@kernel
def _stokeslet_p2p_c_kernel(
    c_xyz: Arr[Fin[n_chunks], Fin[n_dim], Fin[blk], T_val],
    c_src: Arr[Fin[n_chunks], Fin[n_in], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_ab: Arr[Fin[2], Fin[deg_p1], T_val],
    r_cut2: T_val, inv_rcut: T_val, inv_pi: T_val, half: T_val,
    eps_r2: T_val, one: T_val, zero: T_val,
    u_io: Arr[Fin[n_chunks], Fin[n_out], Fin[n_rhs], Fin[blk], T_val],
    *, blk: Const[int] = 4, deg_p1: Const[int] = 5, n_dim: Const[int] = 2,
    n_in: Const[int] = 2, n_out: Const[int] = 2, is_short: Const[bool] = False,
    dl_kid: Const[int] = -1,
):
    for tc in u_io.dom:
        if not is_short:
            for c0 in u_io.dom[tc]:
                for r0 in u_io.dom[tc, c0]:
                    for lt0 in u_io.dom[tc, c0, r0]:
                        u_io[tc, c0, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in c_xyz.dom[sc, 0]:
                sp, d_b = scratch((n_dim,), T_val), scratch((n_dim, blk), T_val)
                for a0 in sp.dom:
                    sp[a0] = c_xyz[sc, a0, ls]
                for lt in d_b.dom[0]:
                    for a1 in d_b.dom:
                        d_b[a1, lt] = c_xyz[tc, a1, lt] - sp[a1]
                if dl_kid >= 0:
                    inv_p, par_v = poly_ab[0, 0], poly_ab[1, 0]
                    for rd in u_io.dom[tc, 0]:
                        f0, f1, f2 = (c_src[sc, c, rd, ls] for c in range(3))
                        for j in d_b.dom[0]:
                            kv = scratch((2,), T_val)
                            _eval_3d_k_into(
                                kv, d_b[0, j], d_b[1, j], d_b[2, j], f0, f1, f2,
                                eps_r2, inv_p, par_v, one, zero, dl_kid, 1, False,
                            )
                            u_io[tc, 0, rd, j] += kv[0]
                            if dl_kid == 2:
                                u_io[tc, 1, rd, j] += kv[1]
                else:
                    kdb, kob = scratch((blk,), T_val), scratch((blk,), T_val)
                    for lt in kdb.dom:
                        r2 = d_b[0, lt] * d_b[0, lt] + d_b[1, lt] * d_b[1, lt] + (
                            d_b[2, lt] * d_b[2, lt] if n_dim == 3 else zero
                        )
                        gt = r2 > eps_r2
                        if is_short:
                            ltc = r2 < r_cut2
                            sr2 = where(gt, where(ltc, r2, one), one)
                            inw = where(gt, where(ltc, one, zero), zero)
                            if n_dim == 2:
                                sv = where(gt, where(ltc, r2 * inv_rcut, one), one)
                                kdb[lt] = inw * half * (
                                    _uk._horner_row(sv, poly_ab, 0, deg_p1)
                                    - inv_pi * log(sv)
                                )
                                kob[lt] = inw * (
                                    inv_pi / sr2
                                    - inv_rcut * _uk._horner_row(sv, poly_ab, 1,
                                                                 deg_p1)
                                )
                            else:
                                r = sqrt(sr2)
                                u = where(gt, where(ltc, r * inv_rcut, one), one)
                                ir = (inw * inv_pi) / r
                                kdb[lt] = ir * _uk._horner_row(u, poly_ab, 0, deg_p1)
                                kob[lt] = (ir / sr2) * _uk._horner_row(
                                    u, poly_ab, 1, deg_p1
                                )
                        else:
                            sr2, m = where(gt, r2, one), where(gt, poly_ab[0, 0],
                                                               zero)
                            kdb[lt], kob[lt] = (
                                (-m * half * log(sr2), m / sr2) if n_dim == 2
                                else (m / sqrt(sr2), (m / sqrt(sr2)) / sr2)
                            )
                    for rs in u_io.dom[tc, 0]:
                        f0, f1 = c_src[sc, 0, rs, ls], c_src[sc, 1, rs, ls]
                        f2 = c_src[sc, 2, rs, ls] if n_dim == 3 else zero
                        for j in kdb.dom:
                            rdotf = (
                                d_b[0, j] * f0 + d_b[1, j] * f1
                                + (d_b[2, j] * f2 if n_dim == 3 else zero)
                            ) * kob[j]
                            u_io[tc, 0, rs, j] += kdb[j] * f0 + d_b[0, j] * rdotf
                            u_io[tc, 1, rs, j] += kdb[j] * f1 + d_b[1, j] * rdotf
                            if n_dim == 3:
                                u_io[tc, 2, rs, j] += kdb[j] * f2 + d_b[2, j] * rdotf

@kernel
def cheb_val_deriv_table_1d_c_kernel(
    pts_a: Arr[Fin[n_pts], T_val], box_ca: Arr[Fin[n_boxes], T_val],
    pt_box: Arr[Fin[n_pts], Fin[n_boxes]],
    inv_half_h: T_val, one: T_val, two: T_val, zero: T_val,
    t_out: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dt_out: Arr[Fin[n_pts], Fin[q_ord], T_val], *, q_ord: Const[int] = 4,
):
    """Evaluate 1D Chebyshev values ``T_k(xi)`` and derivatives ``dT_k/dx``."""
    for i in t_out.dom:
        xi = (pts_a[i] - box_ca[pt_box[i]]) * inv_half_h
        tv, uv = scratch((q_ord,), T_val), scratch((q_ord,), T_val)
        tv[0], uv[0] = one, one
        if q_ord > 1:
            tv[1], uv[1] = xi, two * xi
        for k in range(2, q_ord):
            tv[k] = two * xi * tv[k - 1] - tv[k - 2]
            uv[k] = two * xi * uv[k - 1] - uv[k - 2]
        t_out[i, 0], dt_out[i, 0] = tv[0], zero
        for k in range(1, q_ord):
            t_out[i, k], dt_out[i, k] = tv[k], (float(k) * inv_half_h) * uv[k - 1]

@kernel
def _cheb_grad_interp_c_kernel(
    t_tab: Arr[Fin[n_dim], Fin[n_pts], Fin[q_ord], T_val],
    dt_tab: Arr[Fin[n_dim], Fin[n_pts], Fin[q_ord], T_val],
    pt_box: Arr[Fin[n_pts], Fin[n_boxes]],
    mode_ax: Arr[Fin[n_dim], Fin[n_modes], Fin[q_ord]],
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val], zero: T_val,
    vg_out: Arr[Fin[n_pts], Fin[n_out], T_val],
    *, n_dim: Const[int] = 2, n_out: Const[int] = 3,
):
    for i in vg_out.dom:
        b, acc = pt_box[i], scratch((n_out,), T_val)
        for c0 in acc.dom:
            acc[c0] = zero
        for m in mode_ax.dom[0]:
            ix, iy = mode_ax[0, m], mode_ax[1, m]
            um, vx, vy = u_modes[b, m], t_tab[0, i, ix], t_tab[1, i, iy]
            vz = t_tab[2, i, mode_ax[2, m]] if n_dim == 3 else um * 0.0 + 1.0
            acc[0] += um * vx * vy * (vz if n_dim == 3 else 1.0)
            acc[1] += um * dt_tab[0, i, ix] * vy * (vz if n_dim == 3 else 1.0)
            acc[2] += um * vx * dt_tab[1, i, iy] * (vz if n_dim == 3 else 1.0)
            if n_dim == 3:
                acc[3] += um * vx * vy * dt_tab[2, i, mode_ax[2, m]]
        for c1 in acc.dom:
            vg_out[i, c1] = acc[c1]

@kernel
def _qbx_p2qbxl_c_kernel(
    tc_xyz: Arr[Fin[n_chunks], Fin[n_dim], Fin[blk], T_val],
    td_xyz: Arr[Fin[n_chunks], Fin[n_dim], Fin[blk], T_val],
    s_xyz: Arr[Fin[n_boxes], Fin[n_dim], Fin[blk], T_val],
    sw: Arr[Fin[n_boxes], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_boxes]],
    eps_r2: T_val, one: T_val, zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *, blk: Const[int] = 4, q_ord: Const[int] = 3,
    n_rhs: Const[int] = 2, n_dim: Const[int] = 2,
):
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc, 0]:
            cx0, cy0 = tc_xyz[tc, 0, lt], tc_xyz[tc, 1, lt]
            cz0 = tc_xyz[tc, 2, lt] if n_dim == 3 else zero
            loc_a = scratch((n_rhs, q_ord, q_ord if n_dim == 3 else 2), T_val)
            for r0 in loc_a.dom:
                for l0 in loc_a.dom[r0]:
                    for m0 in loc_a.dom[r0, l0]:
                        loc_a[r0, l0, m0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in s_xyz.dom[sc, 0]:
                    rx, ry = cx0 - s_xyz[sc, 0, ls], cy0 - s_xyz[sc, 1, ls]
                    rz = (cz0 - s_xyz[sc, 2, ls]) if n_dim == 3 else zero
                    r2 = rx * rx + ry * ry + (rz * rz if n_dim == 3 else zero)
                    sr2 = where(r2 > eps_r2, r2, one)
                    msk = where(r2 > eps_r2, one, zero)
                    bas = scratch((q_ord, q_ord if n_dim == 3 else 2), T_val)
                    if n_dim == 2:
                        ir2 = msk / sr2
                        zr, zi = rx * ir2, -ry * ir2
                        _fill_qbx_2d(bas, zr, zi, msk * zr, msk * zi, False)
                        bas[0, 0] += msk * log(sr2)
                    else:
                        inv_r = msk / sqrt(sr2)
                        ir2 = inv_r * inv_r
                        _fill_qbx_3d(bas, q_ord, rx * ir2, ry * ir2, rz * ir2,
                                     inv_r, one, zero)
                    for ri in loc_a.dom:
                        wv = sw[sc, ri, ls]
                        for la in loc_a.dom[ri]:
                            for ma in loc_a.dom[ri, la]:
                                loc_a[ri, la, ma] += wv * bas[la, ma]
            ebas = scratch((q_ord, q_ord if n_dim == 3 else 2), T_val)
            if n_dim == 2:
                _fill_qbx_2d(ebas, td_xyz[tc, 0, lt], td_xyz[tc, 1, lt],
                             one, zero, True)
            else:
                _fill_qbx_3d(ebas, q_ord, td_xyz[tc, 0, lt], td_xyz[tc, 1, lt],
                             td_xyz[tc, 2, lt], one, one, zero)
            for re in loc_a.dom:
                ae = scratch((1,), T_val)
                ae[0] = zero
                for ls_i in loc_a.dom[re]:
                    for ms_i in loc_a.dom[re, ls_i]:
                        ae[0] += loc_a[re, ls_i, ms_i] * ebas[ls_i, ms_i]
                pot_out[tc, re, lt] = ae[0]

@lru_cache(maxsize=128)
def _cc(base: Any, axis: str, dt: str, **spec: int) -> NativeCKernel:
    k = base.specialize(T_val=np.dtype(dt), **spec)
    return compile_native_c_kernel(
        k, lambda s: s.parallel(getattr(k, axis)).with_host_isa()
    )

_A, _B3, _SP, _CG, _QB = (
    _local_ball_apply_c_kernel.specialize, _local_ball_build_3d_c_kernel.specialize,
    _stokeslet_p2p_c_kernel.specialize, _cheb_grad_interp_c_kernel.specialize,
    _qbx_p2qbxl_c_kernel.specialize,
)
_KA2, _KA2S = _A(dim=2), _A(dim=2, is_stokes=True, n_comp=3, n_vec=2)
_KA3, _KA3S = _A(dim=3), _A(dim=3, is_stokes=True, n_comp=6, n_vec=3)
_KB3SL, _KB3DL, _KB3S = _B3(), _B3(is_double=1), _B3(is_stokes=True, n_comp=6)
_KL2 = _uk.unified_p2p_c_kernel.specialize(dim=2, kernel_id=0)
_KS2D, _KS2M = _SP(deg_p1=1), _SP(is_short=True)
_KS3D, _KS3M = _SP(n_dim=3, n_in=3, n_out=3, deg_p1=1), _SP(
    n_dim=3, n_in=3, n_out=3, is_short=True
)
_KDL3_B = _SP(n_dim=3, n_in=3, deg_p1=1)
_KDL3 = _KDL3_B.specialize(dl_kid=0, n_out=1)
_KCG2, _KCG3 = _CG(), _CG(n_dim=3, n_out=4)
_KQ2M, _KQ2, _KQ3M, _KQ3 = _QB(), _QB(n_rhs=1), _QB(n_dim=3), _QB(n_dim=3, n_rhs=1)
_ms = lambda b: lambda dt="float64": _cc(b, "q", dt)  # noqa: E731
_mb = lambda b: lambda blk=32, dt="float64": _cc(b, "tc", dt, blk=int(blk))  # noqa: E731
_msh = lambda b: lambda deg, blk=32, dt="float64": _cc(  # noqa: E731
    b, "tc", dt, blk=int(blk), deg_p1=int(deg)
)
compile_local_ball_apply_2d_c = compile_local_ball_apply_2d_mrhs_c = _ms(_KA2)
compile_local_ball_apply_2d_stokeslet_c = (
    compile_local_ball_apply_2d_stokeslet_mrhs_c
) = _ms(_KA2S)
compile_local_ball_build_3d_stokeslet_c = _ms(_KB3S)
compile_local_ball_apply_3d_scalar_c = (
    compile_local_ball_apply_3d_scalar_mrhs_c
) = _ms(_KA3)
compile_local_ball_apply_3d_stokeslet_c = (
    compile_local_ball_apply_3d_stokeslet_mrhs_c
) = _ms(_KA3S)
compile_direct_p2p_2d_laplace_mrhs_c = _mb(_KL2)
compile_direct_p2p_2d_stokeslet_c = (
    compile_direct_p2p_2d_stokeslet_mrhs_c
) = _mb(_KS2D)
compile_microcore_short_2d_stokeslet_c = (
    compile_microcore_short_2d_stokeslet_mrhs_c
) = _msh(_KS2M)
compile_direct_p2p_3d_stokeslet_c = (
    compile_direct_p2p_3d_stokeslet_mrhs_c
) = _mb(_KS3D)
compile_microcore_short_3d_stokeslet_c = (
    compile_microcore_short_3d_stokeslet_mrhs_c
) = _msh(_KS3M)
for _base, _knl, _both in (
    ("local_ball_apply_2d", _KA2, True),
    ("local_ball_apply_2d_stokeslet", _KA2S, True),
    ("local_ball_build_3d_stokeslet", _KB3S, False),
    ("local_ball_apply_3d_scalar", _KA3, True),
    ("local_ball_apply_3d_stokeslet", _KA3S, True),
    ("direct_p2p_2d_laplace_mrhs", _KL2, False),
    ("direct_p2p_2d_stokeslet", _KS2D, True),
    ("microcore_short_2d_stokeslet", _KS2M, True),
    ("direct_p2p_3d_stokeslet", _KS3D, True),
    ("microcore_short_3d_stokeslet", _KS3M, True),
):
    for _nm in ((_base, f"{_base}_mrhs") if _both else (_base,)):
        globals()[f"{_nm}_c_kernel"] = _knl
del _base, _knl, _both, _nm
local_ball_build_3d_sl_c_kernel, local_ball_build_3d_dl_c_kernel = _KB3SL, _KB3DL
direct_p2p_dl_3d_c_kernel = _KDL3
cheb_grad_interp_2d_c_kernel, cheb_grad_interp_3d_c_kernel = _KCG2, _KCG3
qbx_p2qbxl_2d_c_kernel, qbx_p2qbxl_2d_mrhs_c_kernel = _KQ2, _KQ2M
qbx_p2qbxl_3d_c_kernel, qbx_p2qbxl_3d_mrhs_c_kernel = _KQ3, _KQ3M
compile_local_ball_build_3d_scalar_c = lambda kid, is_d, dt="float64": _cc(  # noqa: E731
    _KB3DL if int(is_d) == 1 else _KB3SL, "q", dt, kernel_id=int(kid)
)
compile_direct_p2p_dl_3d_c = lambda kid, blk=32, dt="float64": _cc(  # noqa: E731
    _KDL3_B, "tc", dt, blk=int(blk), dl_kid=int(kid), n_out=2 if int(kid) == 2 else 1
)
compile_cheb_val_deriv_table_c = lambda q_c, dt="float64": _cc(  # noqa: E731
    cheb_val_deriv_table_1d_c_kernel, "i", dt, q_ord=int(q_c)
)
compile_cheb_grad_interp_c = lambda dim, dt="float64": _cc(  # noqa: E731
    _KCG3 if dim == 3 else _KCG2, "i", dt
)
compile_qbx_p2qbxl_mrhs_c = lambda dim, pq, nr, blk=32, dt="float64": _cc(  # noqa: E731
    _KQ3M if dim == 3 else _KQ2M, "tc", dt, blk=int(blk),
    q_ord=int(pq) + 1, n_rhs=int(nr),
)
compile_qbx_p2qbxl_c = lambda dim, pq, blk=32, dt="float64": (  # noqa: E731
    compile_qbx_p2qbxl_mrhs_c(dim, pq, 1, blk, dt)
)
ALL_LOCAL_BALL_KERNELS = (
    _KA2, _KA2, _KA2S, _KA2S, _KB3SL, _KB3DL, _KB3S, _KA3, _KA3, _KA3S, _KA3S,
    _KL2, _KS2D, _KS2D, _KS3D, _KS3D, _KS2M, _KS2M, _KS3M, _KS3M, _KDL3,
    cheb_val_deriv_table_1d_c_kernel, _KCG2, _KCG3, _KQ2, _KQ2M, _KQ3, _KQ3M,
)
