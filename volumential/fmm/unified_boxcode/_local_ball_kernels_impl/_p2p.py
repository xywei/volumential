# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Off-ball List-1 direct P2P and short-range micro-core Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, scratch
from loopty.math import cos, exp, log, sin, sqrt, where

from volumential.fmm.unified_boxcode._local_ball_kernels_impl._common import (
    T_val,
    _horner_expr,
    blk,
    cnbr,
    deg_p1,
    n_chunks,
    n_rhs,
)


@kernel
def direct_p2p_2d_laplace_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 2D Laplace direct List-1 P2P."""
    for tc in pot_out.dom:
        for r0 in pot_out.dom[tc]:
            for lt0 in pot_out.dom[tc, r0]:
                pot_out[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((2,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                k_buf = scratch((blk,), dtype=T_val)
                for lt in k_buf.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    r2 = dx * dx + dy * dy
                    k_buf[lt] = where(
                        r2 > eps_r2,
                        neg_inv_4pi * log(where(r2 > eps_r2, r2, one)),
                        zero,
                    )
                for r_idx in pot_out.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_buf.dom:
                        pot_out[tc, r_idx, lt2] += k_buf[lt2] * wval[0]


@kernel
def direct_p2p_2d_stokeslet_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    inv_4pi: T_val,
    neg_half: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    uy_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Zero-gather AVX-512 2D Stokeslet direct List-1 P2P with ``r_ball`` mask."""
    for tc in ux_out.dom:
        ax = scratch((blk,), dtype=T_val)
        ay = scratch((blk,), dtype=T_val)
        for lt0 in ax.dom:
            ax[lt0] = zero
            ay[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sv = scratch((4,), dtype=T_val)
                sv[0] = cx[sc, ls]
                sv[1] = cy[sc, ls]
                sv[2] = cfx[sc, ls]
                sv[3] = cfy[sc, ls]
                for lt in ax.dom:
                    dx = cx[tc, lt] - sv[0]
                    dy = cy[tc, lt] - sv[1]
                    r2 = dx * dx + dy * dy
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    mask = where(r2 > eps_r2, one, zero)
                    log_term = neg_half * log(safe_r2)
                    rdotf_r2 = (dx * sv[2] + dy * sv[3]) / safe_r2
                    ax[lt] += mask * (log_term * sv[2] + dx * rdotf_r2)
                    ay[lt] += mask * (log_term * sv[3] + dy * rdotf_r2)
        for lt1 in ux_out.dom[tc]:
            ux_out[tc, lt1] = ax[lt1] * inv_4pi
            uy_out[tc, lt1] = ay[lt1] * inv_4pi


@kernel
def direct_p2p_2d_stokeslet_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    inv_4pi: T_val,
    neg_half: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    uy_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 2D Stokeslet direct List-1 P2P."""
    for tc in ux_out.dom:
        for r0 in ux_out.dom[tc]:
            for lt0 in ux_out.dom[tc, r0]:
                ux_out[tc, r0, lt0] = zero
                uy_out[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sp = scratch((2,), dtype=T_val)
                sp[0] = cx[sc, ls]
                sp[1] = cy[sc, ls]
                dx_b = scratch((blk,), dtype=T_val)
                dy_b = scratch((blk,), dtype=T_val)
                log_b = scratch((blk,), dtype=T_val)
                ir2_b = scratch((blk,), dtype=T_val)
                for lt in dx_b.dom:
                    dx = cx[tc, lt] - sp[0]
                    dy = cy[tc, lt] - sp[1]
                    r2 = dx * dx + dy * dy
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    mask = where(r2 > eps_r2, inv_4pi, zero)
                    dx_b[lt] = dx
                    dy_b[lt] = dy
                    log_b[lt] = mask * neg_half * log(safe_r2)
                    ir2_b[lt] = mask / safe_r2
                for r_idx in ux_out.dom[tc]:
                    fv = scratch((2,), dtype=T_val)
                    fv[0] = cfx[sc, r_idx, ls]
                    fv[1] = cfy[sc, r_idx, ls]
                    for lt2 in dx_b.dom:
                        rdotf = (
                            dx_b[lt2] * fv[0] + dy_b[lt2] * fv[1]
                        ) * ir2_b[lt2]
                        ux_out[tc, r_idx, lt2] += (
                            log_b[lt2] * fv[0] + dx_b[lt2] * rdotf
                        )
                        uy_out[tc, r_idx, lt2] += (
                            log_b[lt2] * fv[1] + dy_b[lt2] * rdotf
                        )


@kernel
def microcore_short_2d_stokeslet_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_reg: Arr[Fin[deg_p1], T_val],
    poly_dreg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    inv_4pi: T_val,
    half: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    uy_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
):
    """Short-range ``r < r_cut`` 2D Stokeslet micro-core Horner P2P."""
    for tc in ux_io.dom:
        ax = scratch((blk,), dtype=T_val)
        ay = scratch((blk,), dtype=T_val)
        for lt0 in ax.dom:
            ax[lt0] = ux_io[tc, lt0]
            ay[lt0] = uy_io[tc, lt0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sv = scratch((4,), dtype=T_val)
                sv[0] = cx[sc, ls]
                sv[1] = cy[sc, ls]
                sv[2] = cfx[sc, ls]
                sv[3] = cfy[sc, ls]
                for lt in ax.dom:
                    dx = cx[tc, lt] - sv[0]
                    dy = cy[tc, lt] - sv[1]
                    r2 = dx * dx + dy * dy
                    safe_r2 = where(r2 > eps_r2, where(r2 < r_cut2, r2, one), one)
                    safe_s = where(
                        r2 > eps_r2, where(r2 < r_cut2, r2 * inv_rcut2, one), one
                    )
                    mask = where(r2 > eps_r2, where(r2 < r_cut2, one, zero), zero)
                    k_diag = (
                        mask
                        * half
                        * (
                            _horner_expr(safe_s, poly_reg, deg_p1)
                            - inv_4pi * log(safe_s)
                        )
                    )
                    k_out = mask * (
                        inv_4pi / safe_r2
                        - inv_rcut2 * _horner_expr(safe_s, poly_dreg, deg_p1)
                    )
                    rdotf = (dx * sv[2] + dy * sv[3]) * k_out
                    ax[lt] += k_diag * sv[2] + dx * rdotf
                    ay[lt] += k_diag * sv[3] + dy * rdotf
        for lt1 in ux_io.dom[tc]:
            ux_io[tc, lt1] = ax[lt1]
            uy_io[tc, lt1] = ay[lt1]


@kernel
def microcore_short_2d_stokeslet_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_reg: Arr[Fin[deg_p1], T_val],
    poly_dreg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    inv_4pi: T_val,
    half: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    uy_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
):
    """Multi-RHS short-range ``r < r_cut`` 2D Stokeslet micro-core Horner P2P."""
    for tc in ux_io.dom:
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sp = scratch((2,), dtype=T_val)
                sp[0] = cx[sc, ls]
                sp[1] = cy[sc, ls]
                dx_b = scratch((blk,), dtype=T_val)
                dy_b = scratch((blk,), dtype=T_val)
                kd_b = scratch((blk,), dtype=T_val)
                ko_b = scratch((blk,), dtype=T_val)
                for lt in dx_b.dom:
                    dx = cx[tc, lt] - sp[0]
                    dy = cy[tc, lt] - sp[1]
                    r2 = dx * dx + dy * dy
                    safe_r2 = where(r2 > eps_r2, where(r2 < r_cut2, r2, one), one)
                    safe_s = where(
                        r2 > eps_r2, where(r2 < r_cut2, r2 * inv_rcut2, one), one
                    )
                    mask = where(r2 > eps_r2, where(r2 < r_cut2, one, zero), zero)
                    dx_b[lt] = dx
                    dy_b[lt] = dy
                    kd_b[lt] = (
                        mask
                        * half
                        * (
                            _horner_expr(safe_s, poly_reg, deg_p1)
                            - inv_4pi * log(safe_s)
                        )
                    )
                    ko_b[lt] = mask * (
                        inv_4pi / safe_r2
                        - inv_rcut2 * _horner_expr(safe_s, poly_dreg, deg_p1)
                    )
                for r_idx in ux_io.dom[tc]:
                    fv = scratch((2,), dtype=T_val)
                    fv[0] = cfx[sc, r_idx, ls]
                    fv[1] = cfy[sc, r_idx, ls]
                    for lt2 in dx_b.dom:
                        rdotf = (
                            dx_b[lt2] * fv[0] + dy_b[lt2] * fv[1]
                        ) * ko_b[lt2]
                        ux_io[tc, r_idx, lt2] += (
                            kd_b[lt2] * fv[0] + dx_b[lt2] * rdotf
                        )
                        uy_io[tc, r_idx, lt2] += (
                            kd_b[lt2] * fv[1] + dy_b[lt2] * rdotf
                        )


@kernel
def direct_p2p_3d_stokeslet_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    inv_8pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    uy_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    uz_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Zero-gather AVX-512 3D Stokeslet direct List-1 P2P with ``r_ball`` mask."""
    for tc in ux_out.dom:
        ax = scratch((blk,), dtype=T_val)
        ay = scratch((blk,), dtype=T_val)
        az = scratch((blk,), dtype=T_val)
        for lt0 in ax.dom:
            ax[lt0] = zero
            ay[lt0] = zero
            az[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sv = scratch((6,), dtype=T_val)
                sv[0] = cx[sc, ls]
                sv[1] = cy[sc, ls]
                sv[2] = cz[sc, ls]
                sv[3] = cfx[sc, ls]
                sv[4] = cfy[sc, ls]
                sv[5] = cfz[sc, ls]
                for lt in ax.dom:
                    dx = cx[tc, lt] - sv[0]
                    dy = cy[tc, lt] - sv[1]
                    dz = cz[tc, lt] - sv[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    inv_r = where(r2 > eps_r2, one, zero) / sqrt(safe_r2)
                    rdotf_r2 = (dx * sv[3] + dy * sv[4] + dz * sv[5]) / safe_r2
                    ax[lt] += inv_r * (sv[3] + dx * rdotf_r2)
                    ay[lt] += inv_r * (sv[4] + dy * rdotf_r2)
                    az[lt] += inv_r * (sv[5] + dz * rdotf_r2)
        for lt1 in ux_out.dom[tc]:
            ux_out[tc, lt1] = ax[lt1] * inv_8pi
            uy_out[tc, lt1] = ay[lt1] * inv_8pi
            uz_out[tc, lt1] = az[lt1] * inv_8pi


@kernel
def direct_p2p_3d_stokeslet_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cfz: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    inv_8pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    uy_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    uz_out: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 3D Stokeslet direct List-1 P2P."""
    for tc in ux_out.dom:
        for r0 in ux_out.dom[tc]:
            for lt0 in ux_out.dom[tc, r0]:
                ux_out[tc, r0, lt0] = zero
                uy_out[tc, r0, lt0] = zero
                uz_out[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sp = scratch((3,), dtype=T_val)
                sp[0] = cx[sc, ls]
                sp[1] = cy[sc, ls]
                sp[2] = cz[sc, ls]
                dx_b = scratch((blk,), dtype=T_val)
                dy_b = scratch((blk,), dtype=T_val)
                dz_b = scratch((blk,), dtype=T_val)
                ir_b = scratch((blk,), dtype=T_val)
                ir3_b = scratch((blk,), dtype=T_val)
                for lt in dx_b.dom:
                    dx = cx[tc, lt] - sp[0]
                    dy = cy[tc, lt] - sp[1]
                    dz = cz[tc, lt] - sp[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    ir = where(r2 > eps_r2, inv_8pi, zero) / sqrt(safe_r2)
                    dx_b[lt] = dx
                    dy_b[lt] = dy
                    dz_b[lt] = dz
                    ir_b[lt] = ir
                    ir3_b[lt] = ir / safe_r2
                for r_idx in ux_out.dom[tc]:
                    fv = scratch((3,), dtype=T_val)
                    fv[0] = cfx[sc, r_idx, ls]
                    fv[1] = cfy[sc, r_idx, ls]
                    fv[2] = cfz[sc, r_idx, ls]
                    for lt2 in dx_b.dom:
                        rdotf = (
                            dx_b[lt2] * fv[0]
                            + dy_b[lt2] * fv[1]
                            + dz_b[lt2] * fv[2]
                        ) * ir3_b[lt2]
                        ux_out[tc, r_idx, lt2] += (
                            ir_b[lt2] * fv[0] + dx_b[lt2] * rdotf
                        )
                        uy_out[tc, r_idx, lt2] += (
                            ir_b[lt2] * fv[1] + dy_b[lt2] * rdotf
                        )
                        uz_out[tc, r_idx, lt2] += (
                            ir_b[lt2] * fv[2] + dz_b[lt2] * rdotf
                        )


@kernel
def microcore_short_3d_stokeslet_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_p: Arr[Fin[deg_p1], T_val],
    poly_q: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_8pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    uy_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    uz_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
):
    """Short-range ``r < r_cut`` 3D Stokeslet micro-core Horner P2P."""
    for tc in ux_io.dom:
        ax = scratch((blk,), dtype=T_val)
        ay = scratch((blk,), dtype=T_val)
        az = scratch((blk,), dtype=T_val)
        for lt0 in ax.dom:
            ax[lt0] = ux_io[tc, lt0]
            ay[lt0] = uy_io[tc, lt0]
            az[lt0] = uz_io[tc, lt0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sv = scratch((6,), dtype=T_val)
                sv[0] = cx[sc, ls]
                sv[1] = cy[sc, ls]
                sv[2] = cz[sc, ls]
                sv[3] = cfx[sc, ls]
                sv[4] = cfy[sc, ls]
                sv[5] = cfz[sc, ls]
                for lt in ax.dom:
                    dx = cx[tc, lt] - sv[0]
                    dy = cy[tc, lt] - sv[1]
                    dz = cz[tc, lt] - sv[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    safe_r2 = where(r2 > eps_r2, where(r2 < r_cut2, r2, one), one)
                    r = sqrt(safe_r2)
                    u = where(
                        r2 > eps_r2, where(r2 < r_cut2, r * inv_rcut, one), one
                    )
                    vp = _horner_expr(u, poly_p, deg_p1)
                    vq = _horner_expr(u, poly_q, deg_p1)
                    m_eff = where(
                        r2 > eps_r2, where(r2 < r_cut2, inv_8pi, zero), zero
                    )
                    ir = m_eff / r
                    rdotf_r2 = (dx * sv[3] + dy * sv[4] + dz * sv[5]) / safe_r2
                    ax[lt] += ir * (vp * sv[3] + vq * dx * rdotf_r2)
                    ay[lt] += ir * (vp * sv[4] + vq * dy * rdotf_r2)
                    az[lt] += ir * (vp * sv[5] + vq * dz * rdotf_r2)
        for lt1 in ux_io.dom[tc]:
            ux_io[tc, lt1] = ax[lt1]
            uy_io[tc, lt1] = ay[lt1]
            uz_io[tc, lt1] = az[lt1]


@kernel
def microcore_short_3d_stokeslet_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cfx: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cfy: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cfz: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_p: Arr[Fin[deg_p1], T_val],
    poly_q: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_8pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    ux_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    uy_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    uz_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
):
    """Multi-RHS short-range ``r < r_cut`` 3D Stokeslet micro-core Horner P2P."""
    for tc in ux_io.dom:
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sp = scratch((3,), dtype=T_val)
                sp[0] = cx[sc, ls]
                sp[1] = cy[sc, ls]
                sp[2] = cz[sc, ls]
                dx_b = scratch((blk,), dtype=T_val)
                dy_b = scratch((blk,), dtype=T_val)
                dz_b = scratch((blk,), dtype=T_val)
                kp_b = scratch((blk,), dtype=T_val)
                kq_b = scratch((blk,), dtype=T_val)
                for lt in dx_b.dom:
                    dx = cx[tc, lt] - sp[0]
                    dy = cy[tc, lt] - sp[1]
                    dz = cz[tc, lt] - sp[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    safe_r2 = where(r2 > eps_r2, where(r2 < r_cut2, r2, one), one)
                    r = sqrt(safe_r2)
                    u = where(
                        r2 > eps_r2, where(r2 < r_cut2, r * inv_rcut, one), one
                    )
                    m_eff = where(
                        r2 > eps_r2, where(r2 < r_cut2, inv_8pi, zero), zero
                    )
                    ir = m_eff / r
                    dx_b[lt] = dx
                    dy_b[lt] = dy
                    dz_b[lt] = dz
                    kp_b[lt] = ir * _horner_expr(u, poly_p, deg_p1)
                    kq_b[lt] = (ir / safe_r2) * _horner_expr(u, poly_q, deg_p1)
                for r_idx in ux_io.dom[tc]:
                    fv = scratch((3,), dtype=T_val)
                    fv[0] = cfx[sc, r_idx, ls]
                    fv[1] = cfy[sc, r_idx, ls]
                    fv[2] = cfz[sc, r_idx, ls]
                    for lt2 in dx_b.dom:
                        rdotf = (
                            dx_b[lt2] * fv[0]
                            + dy_b[lt2] * fv[1]
                            + dz_b[lt2] * fv[2]
                        ) * kq_b[lt2]
                        ux_io[tc, r_idx, lt2] += (
                            kp_b[lt2] * fv[0] + dx_b[lt2] * rdotf
                        )
                        uy_io[tc, r_idx, lt2] += (
                            kp_b[lt2] * fv[1] + dy_b[lt2] * rdotf
                        )
                        uz_io[tc, r_idx, lt2] += (
                            kp_b[lt2] * fv[2] + dz_b[lt2] * rdotf
                        )


@kernel
def direct_p2p_dl_3d_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cdx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cdy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cdz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Zero-gather AVX-512 3D double-layer direct List-1 P2P (Lap/Yuk/Helm)."""
    for tc in pot_re.dom:
        are = scratch((blk,), dtype=T_val)
        aim = scratch((blk,), dtype=T_val)
        for lt0 in are.dom:
            are[lt0] = zero
            aim[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sv = scratch((6,), dtype=T_val)
                sv[0] = cx[sc, ls]
                sv[1] = cy[sc, ls]
                sv[2] = cz[sc, ls]
                sv[3] = cdx[sc, ls]
                sv[4] = cdy[sc, ls]
                sv[5] = cdz[sc, ls]
                for lt in are.dom:
                    dx = cx[tc, lt] - sv[0]
                    dy = cy[tc, lt] - sv[1]
                    dz = cz[tc, lt] - sv[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    safe_r2 = where(r2 > eps_r2, r2, one)
                    r = sqrt(safe_r2)
                    ndot = dx * sv[3] + dy * sv[4] + dz * sv[5]
                    fac = where(r2 > eps_r2, ndot, zero) / (r * safe_r2)
                    if kernel_id == 0:
                        are[lt] += fac
                    elif kernel_id == 1:
                        pr = param * r
                        are[lt] += fac * (one + pr) * exp(-pr)
                    else:
                        pr = param * r
                        cp = cos(pr)
                        sp = sin(pr)
                        are[lt] += fac * (cp + pr * sp)
                        aim[lt] += fac * (sp - pr * cp)
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = are[lt1] * inv_4pi
            pot_im[tc, lt1] = aim[lt1] * inv_4pi
