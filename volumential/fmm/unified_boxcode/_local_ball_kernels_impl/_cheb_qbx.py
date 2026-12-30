# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Tabulated Chebyshev gradient interpolation and QBX P2QBXL reference kernels."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, scratch
from loopty.math import log, sqrt, where

from volumential.fmm.unified_boxcode._local_ball_kernels_impl._common import (
    T_val,
    blk,
    bpts,
    cnbr,
    n_boxes,
    n_chunks,
    n_modes,
    n_pts,
    n_rhs,
    q_ord,
)


# ---------------------------------------------------------------------------
# 4. Tabulated Chebyshev Gradient Interpolation (2D & 3D, DL & 4-Laplace Stokes)
# ---------------------------------------------------------------------------


@kernel
def cheb_val_deriv_table_1d_c_kernel(
    pts_a: Arr[Fin[n_pts], T_val],
    box_ca: Arr[Fin[n_boxes], T_val],
    pt_box: Arr[Fin[n_pts], Fin[n_boxes]],
    inv_half_h: T_val,
    one: T_val,
    two: T_val,
    zero: T_val,
    t_out: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dt_out: Arr[Fin[n_pts], Fin[q_ord], T_val],
    *,
    q_ord: Const[int] = 4,
):
    """Evaluate 1D Chebyshev values ``T_k(xi)`` and derivatives ``dT_k/dx``."""
    for i in t_out.dom:
        b = pt_box[i]
        xi = (pts_a[i] - box_ca[b]) * inv_half_h
        tv = scratch((q_ord,), dtype=T_val)
        uv = scratch((q_ord,), dtype=T_val)
        tv[0] = one
        uv[0] = one
        if q_ord > 1:
            tv[1] = xi
            uv[1] = two * xi
        for k in range(2, q_ord):
            tv[k] = two * xi * tv[k - 1] - tv[k - 2]
            uv[k] = two * xi * uv[k - 1] - uv[k - 2]
        t_out[i, 0] = tv[0]
        dt_out[i, 0] = zero
        for k in range(1, q_ord):
            t_out[i, k] = tv[k]
            dt_out[i, k] = (float(k) * inv_half_h) * uv[k - 1]


@kernel
def cheb_grad_interp_2d_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dtx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    ty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    zero: T_val,
    val_out: Arr[Fin[n_boxes], bpts, T_val],
    gx_out: Arr[Fin[n_boxes], bpts, T_val],
    gy_out: Arr[Fin[n_boxes], bpts, T_val],
):
    """Interpolate 2D Chebyshev modal potential and its spatial gradient."""
    for b in val_out.dom:
        for lp in val_out.dom[b]:
            pid = box_pids[b, lp]
            acc = scratch((3,), dtype=T_val)
            acc[0] = zero
            acc[1] = zero
            acc[2] = zero
            for m in mode_ix.dom:
                ix = mode_ix[m]
                iy = mode_iy[m]
                um = u_modes[b, m]
                vx = tx[pid, ix]
                vy = ty[pid, iy]
                acc[0] += um * vx * vy
                acc[1] += um * dtx[pid, ix] * vy
                acc[2] += um * vx * dty[pid, iy]
            val_out[b, lp] = acc[0]
            gx_out[b, lp] = acc[1]
            gy_out[b, lp] = acc[2]


@kernel
def cheb_grad_interp_3d_c_kernel(
    tx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dtx: Arr[Fin[n_pts], Fin[q_ord], T_val],
    ty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dty: Arr[Fin[n_pts], Fin[q_ord], T_val],
    tz: Arr[Fin[n_pts], Fin[q_ord], T_val],
    dtz: Arr[Fin[n_pts], Fin[q_ord], T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    mode_ix: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iy: Arr[Fin[n_modes], Fin[q_ord]],
    mode_iz: Arr[Fin[n_modes], Fin[q_ord]],
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    zero: T_val,
    val_out: Arr[Fin[n_boxes], bpts, T_val],
    gx_out: Arr[Fin[n_boxes], bpts, T_val],
    gy_out: Arr[Fin[n_boxes], bpts, T_val],
    gz_out: Arr[Fin[n_boxes], bpts, T_val],
):
    """Interpolate 3D Chebyshev modal potential and its spatial gradient."""
    for b in val_out.dom:
        for lp in val_out.dom[b]:
            pid = box_pids[b, lp]
            acc = scratch((4,), dtype=T_val)
            acc[0] = zero
            acc[1] = zero
            acc[2] = zero
            acc[3] = zero
            for m in mode_ix.dom:
                ix = mode_ix[m]
                iy = mode_iy[m]
                iz = mode_iz[m]
                um = u_modes[b, m]
                vx = tx[pid, ix]
                vy = ty[pid, iy]
                vz = tz[pid, iz]
                acc[0] += um * vx * vy * vz
                acc[1] += um * dtx[pid, ix] * vy * vz
                acc[2] += um * vx * dty[pid, iy] * vz
                acc[3] += um * vx * vy * dtz[pid, iz]
            val_out[b, lp] = acc[0]
            gx_out[b, lp] = acc[1]
            gy_out[b, lp] = acc[2]
            gz_out[b, lp] = acc[3]


# ---------------------------------------------------------------------------
# 5. QBX-Equivalent P2QBXL Reference Kernels (Honest Wall-Clock Benchmark)
# ---------------------------------------------------------------------------


@kernel
def qbx_p2qbxl_2d_c_kernel(
    tcx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tcy: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdy: Arr[Fin[n_chunks], Fin[blk], T_val],
    sx: Arr[Fin[n_boxes], Fin[blk], T_val],
    sy: Arr[Fin[n_boxes], Fin[blk], T_val],
    sw: Arr[Fin[n_boxes], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_boxes]],
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    q_ord: Const[int] = 4,
):
    """Synthetic 2D ``P2QBXL + QBXL2P`` List-1 arithmetic/bandwidth cost model.

    Times the compiled AVX-512 memory traffic and ``O(q_ord)`` complex Taylor
    recurrence/evaluation cost (``q_ord = p_qbx + 1``) per off-surface
    expansion center ``(tcx, tcy)`` over real stage-2 upsampled List-1 sources.
    """
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc]:
            cx0 = tcx[tc, lt]
            cy0 = tcy[tc, lt]
            loc_re = scratch((q_ord,), dtype=T_val)
            loc_im = scratch((q_ord,), dtype=T_val)
            for m0 in loc_re.dom:
                loc_re[m0] = zero
                loc_im[m0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in sx.dom[sc]:
                    rx = cx0 - sx[sc, ls]
                    ry = cy0 - sy[sc, ls]
                    r2 = rx * rx + ry * ry
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    inv_r2 = where(r2 > eps_r2, one, zero) / safe_r2
                    zr = rx * inv_r2
                    zi = -ry * inv_r2
                    w0 = where(r2 > eps_r2, sw[sc, ls], zero)
                    loc_re[0] += w0 * log(safe_r2)
                    cur = scratch((2,), dtype=T_val)
                    cur[0] = w0 * zr
                    cur[1] = w0 * zi
                    for m in loc_re.dom:
                        loc_re[m] += cur[0]
                        loc_im[m] += cur[1]
                        nxt = scratch((2,), dtype=T_val)
                        nxt[0] = cur[0] * zr - cur[1] * zi
                        nxt[1] = cur[0] * zi + cur[1] * zr
                        cur[0] = nxt[0]
                        cur[1] = nxt[1]
            dx0 = tdx[tc, lt]
            dy0 = tdy[tc, lt]
            ev = scratch((4,), dtype=T_val)
            ev[0] = zero
            ev[1] = zero
            ev[2] = one
            ev[3] = zero
            for m_e in loc_re.dom:
                ev[0] += loc_re[m_e] * ev[2] - loc_im[m_e] * ev[3]
                ev[1] += loc_re[m_e] * ev[3] + loc_im[m_e] * ev[2]
                ne = scratch((2,), dtype=T_val)
                ne[0] = ev[2] * dx0 - ev[3] * dy0
                ne[1] = ev[2] * dy0 + ev[3] * dx0
                ev[2] = ne[0]
                ev[3] = ne[1]
            pot_out[tc, lt] = ev[0]


@kernel
def qbx_p2qbxl_2d_mrhs_c_kernel(
    tcx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tcy: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdy: Arr[Fin[n_chunks], Fin[blk], T_val],
    sx: Arr[Fin[n_boxes], Fin[blk], T_val],
    sy: Arr[Fin[n_boxes], Fin[blk], T_val],
    sw: Arr[Fin[n_boxes], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_boxes]],
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    q_ord: Const[int] = 4,
    n_rhs: Const[int] = 2,
):
    """Multi-RHS synthetic 2D ``P2QBXL + QBXL2P`` List-1 cost-model kernel."""
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc, 0]:
            cx0 = tcx[tc, lt]
            cy0 = tcy[tc, lt]
            loc_re = scratch((n_rhs, q_ord), dtype=T_val)
            loc_im = scratch((n_rhs, q_ord), dtype=T_val)
            for r0 in loc_re.dom:
                for m0 in loc_re.dom[r0]:
                    loc_re[r0, m0] = zero
                    loc_im[r0, m0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in sx.dom[sc]:
                    rx = cx0 - sx[sc, ls]
                    ry = cy0 - sy[sc, ls]
                    r2 = rx * rx + ry * ry
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    mask = where(r2 > eps_r2, one, zero)
                    inv_r2 = mask / safe_r2
                    zr = rx * inv_r2
                    zi = -ry * inv_r2
                    log_r2 = mask * log(safe_r2)
                    bas_r = scratch((q_ord,), dtype=T_val)
                    bas_i = scratch((q_ord,), dtype=T_val)
                    cur = scratch((2,), dtype=T_val)
                    cur[0] = mask * zr
                    cur[1] = mask * zi
                    for m in bas_r.dom:
                        bas_r[m] = cur[0]
                        bas_i[m] = cur[1]
                        nxt = scratch((2,), dtype=T_val)
                        nxt[0] = cur[0] * zr - cur[1] * zi
                        nxt[1] = cur[0] * zi + cur[1] * zr
                        cur[0] = nxt[0]
                        cur[1] = nxt[1]
                    bas_r[0] += log_r2
                    for r_idx in loc_re.dom:
                        wv = sw[sc, r_idx, ls]
                        for m_a in loc_re.dom[r_idx]:
                            loc_re[r_idx, m_a] += wv * bas_r[m_a]
                            loc_im[r_idx, m_a] += wv * bas_i[m_a]
            dx0 = tdx[tc, lt]
            dy0 = tdy[tc, lt]
            ep_r = scratch((q_ord,), dtype=T_val)
            ep_i = scratch((q_ord,), dtype=T_val)
            ecur = scratch((2,), dtype=T_val)
            ecur[0] = one
            ecur[1] = zero
            for m_p in ep_r.dom:
                ep_r[m_p] = ecur[0]
                ep_i[m_p] = ecur[1]
                e_nxt = scratch((2,), dtype=T_val)
                e_nxt[0] = ecur[0] * dx0 - ecur[1] * dy0
                e_nxt[1] = ecur[0] * dy0 + ecur[1] * dx0
                ecur[0] = e_nxt[0]
                ecur[1] = e_nxt[1]
            for r_e in loc_re.dom:
                acc = scratch((1,), dtype=T_val)
                acc[0] = zero
                for m_e in loc_re.dom[r_e]:
                    acc[0] += (
                        loc_re[r_e, m_e] * ep_r[m_e]
                        - loc_im[r_e, m_e] * ep_i[m_e]
                    )
                pot_out[tc, r_e, lt] = acc[0]


@kernel
def qbx_p2qbxl_3d_c_kernel(
    tcx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tcy: Arr[Fin[n_chunks], Fin[blk], T_val],
    tcz: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdy: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdz: Arr[Fin[n_chunks], Fin[blk], T_val],
    sx: Arr[Fin[n_boxes], Fin[blk], T_val],
    sy: Arr[Fin[n_boxes], Fin[blk], T_val],
    sz: Arr[Fin[n_boxes], Fin[blk], T_val],
    sw: Arr[Fin[n_boxes], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_boxes]],
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    q_ord: Const[int] = 3,
):
    """Synthetic 3D ``P2QBXL + QBXL2P`` List-1 arithmetic/bandwidth cost model.

    Times the compiled AVX-512 memory traffic and ``O((p_qbx + 1)^2)`` algebraic
    mode-accumulation/evaluation cost (``q_ord = p_qbx + 1``) over real stage-2
    upsampled List-1 sources. Serves as a lower-bound arithmetic model for
    Laplace/Yukawa/Helmholtz 3D QBX local expansions.
    """
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc]:
            cx0 = tcx[tc, lt]
            cy0 = tcy[tc, lt]
            cz0 = tcz[tc, lt]
            loc = scratch((q_ord, q_ord), dtype=T_val)
            for l0 in loc.dom:
                for m0 in loc.dom[l0]:
                    loc[l0, m0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in sx.dom[sc]:
                    rx = cx0 - sx[sc, ls]
                    ry = cy0 - sy[sc, ls]
                    rz = cz0 - sz[sc, ls]
                    r2 = rx * rx + ry * ry + rz * rz
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    inv_r = where(r2 > eps_r2, one, zero) / sqrt(safe_r2)
                    inv_r2 = inv_r * inv_r
                    ux = rx * inv_r2
                    uy = ry * inv_r2
                    uz = rz * inv_r2
                    w0 = where(r2 > eps_r2, sw[sc, ls], zero) * inv_r
                    m_tab = scratch((q_ord,), dtype=T_val)
                    az = scratch((2,), dtype=T_val)
                    az[0] = one
                    az[1] = zero
                    for m in m_tab.dom:
                        m_tab[m] = az[0] + az[1]
                        na = scratch((2,), dtype=T_val)
                        na[0] = az[0] * ux - az[1] * uy
                        na[1] = az[0] * uy + az[1] * ux
                        az[0] = na[0]
                        az[1] = na[1]
                    pz = scratch((1,), dtype=T_val)
                    pz[0] = w0
                    for lv in loc.dom:
                        for m2 in loc.dom[lv]:
                            loc[lv, m2] += pz[0] * m_tab[m2]
                        pz[0] = pz[0] * uz
            dx0 = tdx[tc, lt]
            dy0 = tdy[tc, lt]
            dz0 = tdz[tc, lt]
            em_tab = scratch((q_ord,), dtype=T_val)
            eaz = scratch((2,), dtype=T_val)
            eaz[0] = one
            eaz[1] = zero
            for m_e in em_tab.dom:
                em_tab[m_e] = eaz[0] + eaz[1]
                ena = scratch((2,), dtype=T_val)
                ena[0] = eaz[0] * dx0 - eaz[1] * dy0
                ena[1] = eaz[0] * dy0 + eaz[1] * dx0
                eaz[0] = ena[0]
                eaz[1] = ena[1]
            acc_e = scratch((2,), dtype=T_val)
            acc_e[0] = zero
            acc_e[1] = one
            for lv_e in loc.dom:
                for m2_e in loc.dom[lv_e]:
                    acc_e[0] += loc[lv_e, m2_e] * acc_e[1] * em_tab[m2_e]
                acc_e[1] = acc_e[1] * dz0
            pot_out[tc, lt] = acc_e[0]


@kernel
def qbx_p2qbxl_3d_mrhs_c_kernel(
    tcx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tcy: Arr[Fin[n_chunks], Fin[blk], T_val],
    tcz: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdx: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdy: Arr[Fin[n_chunks], Fin[blk], T_val],
    tdz: Arr[Fin[n_chunks], Fin[blk], T_val],
    sx: Arr[Fin[n_boxes], Fin[blk], T_val],
    sy: Arr[Fin[n_boxes], Fin[blk], T_val],
    sz: Arr[Fin[n_boxes], Fin[blk], T_val],
    sw: Arr[Fin[n_boxes], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_boxes]],
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    q_ord: Const[int] = 3,
    n_rhs: Const[int] = 2,
):
    """Multi-RHS QBX-equivalent 3D ``P2QBXL + QBXL2P`` reference kernel.

    Amortizes the ``(p_qbx + 1)^2`` solid-harmonic basis generation across
    all ``n_rhs`` RHS vectors.
    """
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc, 0]:
            cx0 = tcx[tc, lt]
            cy0 = tcy[tc, lt]
            cz0 = tcz[tc, lt]
            loc = scratch((n_rhs, q_ord, q_ord), dtype=T_val)
            for r0 in loc.dom:
                for l0 in loc.dom[r0]:
                    for m0 in loc.dom[r0, l0]:
                        loc[r0, l0, m0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in sx.dom[sc]:
                    rx = cx0 - sx[sc, ls]
                    ry = cy0 - sy[sc, ls]
                    rz = cz0 - sz[sc, ls]
                    r2 = rx * rx + ry * ry + rz * rz
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    inv_r = where(r2 > eps_r2, one, zero) / sqrt(safe_r2)
                    inv_r2 = inv_r * inv_r
                    ux = rx * inv_r2
                    uy = ry * inv_r2
                    uz = rz * inv_r2
                    m_tab = scratch((q_ord,), dtype=T_val)
                    az = scratch((2,), dtype=T_val)
                    az[0] = one
                    az[1] = zero
                    for m in m_tab.dom:
                        m_tab[m] = az[0] + az[1]
                        na = scratch((2,), dtype=T_val)
                        na[0] = az[0] * ux - az[1] * uy
                        na[1] = az[0] * uy + az[1] * ux
                        az[0] = na[0]
                        az[1] = na[1]
                    bas = scratch((q_ord, q_ord), dtype=T_val)
                    pz = scratch((1,), dtype=T_val)
                    pz[0] = inv_r
                    for lv in bas.dom:
                        for m2 in bas.dom[lv]:
                            bas[lv, m2] = pz[0] * m_tab[m2]
                        pz[0] = pz[0] * uz
                    for r_idx in loc.dom:
                        wv = sw[sc, r_idx, ls]
                        for lv_a in loc.dom[r_idx]:
                            for m_a in loc.dom[r_idx, lv_a]:
                                loc[r_idx, lv_a, m_a] += wv * bas[lv_a, m_a]
            dx0 = tdx[tc, lt]
            dy0 = tdy[tc, lt]
            dz0 = tdz[tc, lt]
            em_tab = scratch((q_ord,), dtype=T_val)
            eaz = scratch((2,), dtype=T_val)
            eaz[0] = one
            eaz[1] = zero
            for m_e in em_tab.dom:
                em_tab[m_e] = eaz[0] + eaz[1]
                ena = scratch((2,), dtype=T_val)
                ena[0] = eaz[0] * dx0 - eaz[1] * dy0
                ena[1] = eaz[0] * dy0 + eaz[1] * dx0
                eaz[0] = ena[0]
                eaz[1] = ena[1]
            ebas = scratch((q_ord, q_ord), dtype=T_val)
            epz = scratch((1,), dtype=T_val)
            epz[0] = one
            for lv_e in ebas.dom:
                for m2_e in ebas.dom[lv_e]:
                    ebas[lv_e, m2_e] = epz[0] * em_tab[m2_e]
                epz[0] = epz[0] * dz0
            for r_e in loc.dom:
                acc_e = scratch((1,), dtype=T_val)
                acc_e[0] = zero
                for lv_s in loc.dom[r_e]:
                    for m_s in loc.dom[r_e, lv_s]:
                        acc_e[0] += loc[r_e, lv_s, m_s] * ebas[lv_s, m_s]
                pot_out[tc, r_e, lt] = acc_e[0]
