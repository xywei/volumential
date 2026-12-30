# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty v0.20.0 spherical-harmonic, octree FMM, and addition-theorem kernels.

Every ``_f64`` / ``_c128`` pair from the retired raw C99 ``bbq_sh`` bundle is
collapsed into a single generic ``T_RC = DType("T_RC", kind="real_or_complex")``
``@kernel(non_polyhedral=True)`` template compiled in one ``StageBundle``.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._bbq_aot_helpers._sh_primitives import (
    _INV_4PI,
    _M_PI,
    T_RC,
    accum_outgoing_c128_sub,
    accum_outgoing_f64_sub,
    bbq_eval_reg_basis_grad_sub,
    bbq_eval_reg_basis_val_sub,
    bbq_eval_solid_harm_grad_sub,
    bbq_eval_solid_harm_val_sub,
    bbq_spherical_in_sub,
    bbq_spherical_jn_sub,
    bbq_spherical_kn_sub,
    bbq_spherical_yn_sub,
)


(
    n_balls,
    n_balls_p1,
    m_b,
    n_modes,
    n_modes_fmm,
    n_modes_ball,
    n_pts,
    n_panels,
    n_b,
    n_nnz,
    n_boxes,
    n_boxes_p1,
    n_tgt_boxes,
    n_tgt_p1,
    n_src_boxes,
    n_groups,
    n_chk,
    n_pairs,
    n_tdata,
    n_targets,
    n_targets_p1,
    m_src,
) = dims(
    "n_balls n_balls_p1 m_b n_modes n_modes_fmm n_modes_ball n_pts "
    "n_panels n_b n_nnz n_boxes n_boxes_p1 n_tgt_boxes n_tgt_p1 "
    "n_src_boxes n_groups n_chk n_pairs n_tdata n_targets n_targets_p1 m_src"
)


@kernel(non_polyhedral=True)
def bbq_eval_reg_basis_balls_kernel(
    order: Int,
    kernel_code: Int,
    param: Real,
    centers: Arr[Fin[n_balls], Fin[3], Real],
    radii: Arr[Fin[n_balls], Real],
    pts_x: Arr[Fin[n_balls], Fin[m_b], Real],
    pts_y: Arr[Fin[n_balls], Fin[m_b], Real],
    pts_z: Arr[Fin[n_balls], Fin[m_b], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    reg_mats: Arr[Fin[n_balls], Fin[m_b], Fin[n_modes], Real],
) -> None:
    """Evaluate regular ball basis matrices for all balls and target nodes."""
    for b in Fin[n_balls]:
        cx = centers[b, 0]
        cy = centers[b, 1]
        cz = centers[b, 2]
        rad = radii[b]
        reg_sc = local_scratch((34,), Real)
        if kernel_code == 1:
            bbq_spherical_in_sub(order=order, z=param * rad, out=reg_sc)
            for ell in range(order + 1):
                reg_sc[ell] = max(reg_sc[ell], 1e-300)
        elif kernel_code == 2:
            df = 1.0
            pz = 1.0
            zr = param * rad
            for ell in range(order + 1):
                if ell > 0:
                    df = df * float(2 * ell + 1)
                    pz = pz * zr
                v = pz / df
                reg_sc[ell] = v if v > 1e-300 else 1e-300
        else:
            for ell in range(order + 1):
                reg_sc[ell] = 1.0

        fval = local_scratch((1089,), Real)
        for a in Fin[m_b]:
            bbq_eval_reg_basis_val_sub(
                dx=pts_x[b, a] - cx,
                dy=pts_y[b, a] - cy,
                dz=pts_z[b, a] - cz,
                radius=rad,
                order=order,
                kernel_code=kernel_code,
                param=param,
                reg_scale_ell=reg_sc,
                sh_fac=sh_fac,
                sh_f1=sh_f1,
                sh_c1=sh_c1,
                sh_c2=sh_c2,
                val_out=fval,
            )
            for m in Fin[n_modes]:
                reg_mats[b, a, m] = fval[m]


@kernel(non_polyhedral=True)
def bbq_eval_outgoing_pts_kernel(
    is_complex: Const[bool],
    order: Int,
    kernel_code: Int,
    param: Real,
    radius: Real,
    out_sc: Arr[Fin[34], Real],
    dx_arr: Arr[Fin[n_pts], Real],
    dy_arr: Arr[Fin[n_pts], Real],
    dz_arr: Arr[Fin[n_pts], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    out_mat: Arr[Fin[n_pts], Fin[n_modes], T_RC],
) -> None:
    """Evaluate outgoing Laplace/Yukawa/Helmholtz basis at target offsets."""
    for p in Fin[n_pts]:
        row = local_scratch((1089,), T_RC)
        for m in Fin[n_modes]:
            row[m] = 0.0
        one_t: T_RC = 1.0
        zero_t: T_RC = 0.0
        if is_complex:
            accum_outgoing_c128_sub(
                dx=dx_arr[p],
                dy=dy_arr[p],
                dz=dz_arr[p],
                nx=0.0,
                ny=0.0,
                nz=0.0,
                radius=radius,
                order=order,
                kernel_code=2,
                param=param,
                need_g=0,
                out_scale_ell=out_sc,
                sh_fac=sh_fac,
                sh_f1=sh_f1,
                sh_c1=sh_c1,
                sh_c2=sh_c2,
                w_sl=one_t,
                w_dl=zero_t,
                loc=row,
            )
        else:
            accum_outgoing_f64_sub(
                dx=dx_arr[p],
                dy=dy_arr[p],
                dz=dz_arr[p],
                nx=0.0,
                ny=0.0,
                nz=0.0,
                radius=radius,
                order=order,
                kernel_code=kernel_code,
                param=param,
                need_g=0,
                out_scale_ell=out_sc,
                sh_fac=sh_fac,
                sh_f1=sh_f1,
                sh_c1=sh_c1,
                sh_c2=sh_c2,
                w_sl=one_t,
                w_dl=zero_t,
                loc=row,
            )
        for m in Fin[n_modes]:
            out_mat[p, m] = row[m]


@kernel(non_polyhedral=True)
def bbq_p2l_surface_kernel(
    is_complex: Const[bool],
    order: Int,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    need_g: Int,
    centers: Arr[Fin[n_balls], Fin[3], Real],
    radii: Arr[Fin[n_balls], Real],
    p2l_row_ptr: Arr[Fin[n_balls_p1], np.int32],
    p2l_src_panel: Arr[Fin[n_nnz], np.int32],
    sx: Arr[Fin[n_panels], Fin[n_b], Real],
    sy: Arr[Fin[n_panels], Fin[n_b], Real],
    sz: Arr[Fin[n_panels], Fin[n_b], Real],
    snx: Arr[Fin[n_panels], Fin[n_b], Real],
    sny: Arr[Fin[n_panels], Fin[n_b], Real],
    snz: Arr[Fin[n_panels], Fin[n_b], Real],
    sw: Arr[Fin[n_panels], Fin[n_b], T_RC],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    loc_coeffs: Arr[Fin[n_balls], Fin[n_modes], T_RC],
) -> None:
    """Accumulate surface panel sources into ball local expansions."""
    for b in Fin[n_balls]:
        ps = p2l_row_ptr[b]
        pe = p2l_row_ptr[b + 1]
        if ps < pe:
            cx = centers[b, 0]
            cy = centers[b, 1]
            cz = centers[b, 2]
            rad = radii[b]
            out_sc = local_scratch((34,), Real)
            if is_complex:
                df = 1.0
                pz = 1.0
                zr = param * rad
                for ell in range(order + 1):
                    if ell > 0:
                        df = df * float(2 * ell + 1)
                        pz = pz * zr
                    out_sc[ell] = param * (pz / df)
            elif kernel_code == 1:
                bbq_spherical_in_sub(order=order, z=param * rad, out=out_sc)
                pref = 2.0 * param / _M_PI
                for ell in range(order + 1):
                    out_sc[ell] = out_sc[ell] * pref
            else:
                for ell in range(order + 1):
                    out_sc[ell] = 1.0

            loc = local_scratch((1089,), T_RC)
            for m in Fin[n_modes]:
                loc[m] = 0.0
            for k in range(ps, pe):
                jp = p2l_src_panel[k]
                for c in Fin[n_b]:
                    w = sw[jp, c]
                    wsl = gamma_sl * w
                    wdl = beta_dl * w
                    if is_complex:
                        accum_outgoing_c128_sub(
                            dx=sx[jp, c] - cx,
                            dy=sy[jp, c] - cy,
                            dz=sz[jp, c] - cz,
                            nx=snx[jp, c],
                            ny=sny[jp, c],
                            nz=snz[jp, c],
                            radius=rad,
                            order=order,
                            kernel_code=2,
                            param=param,
                            need_g=need_g,
                            out_scale_ell=out_sc,
                            sh_fac=sh_fac,
                            sh_f1=sh_f1,
                            sh_c1=sh_c1,
                            sh_c2=sh_c2,
                            w_sl=wsl,
                            w_dl=wdl,
                            loc=loc,
                        )
                    else:
                        accum_outgoing_f64_sub(
                            dx=sx[jp, c] - cx,
                            dy=sy[jp, c] - cy,
                            dz=sz[jp, c] - cz,
                            nx=snx[jp, c],
                            ny=sny[jp, c],
                            nz=snz[jp, c],
                            radius=rad,
                            order=order,
                            kernel_code=kernel_code,
                            param=param,
                            need_g=need_g,
                            out_scale_ell=out_sc,
                            sh_fac=sh_fac,
                            sh_f1=sh_f1,
                            sh_c1=sh_c1,
                            sh_c2=sh_c2,
                            w_sl=wsl,
                            w_dl=wdl,
                            loc=loc,
                        )
            for m in Fin[n_modes]:
                loc_coeffs[b, m] = loc_coeffs[b, m] + loc[m]


@kernel(non_polyhedral=True)
def octree_p2m_sh_kernel(
    order: Int,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    need_g: Int,
    box_centers: Arr[Fin[n_boxes], Fin[3], Real],
    box_radius: Real,
    reg_sc: Arr[Fin[34], Real],
    box_panel_ptr: Arr[Fin[n_boxes_p1], np.int32],
    box_panels: Arr[Fin[n_nnz], np.int32],
    sx: Arr[Fin[n_panels], Fin[n_b], Real],
    sy: Arr[Fin[n_panels], Fin[n_b], Real],
    sz: Arr[Fin[n_panels], Fin[n_b], Real],
    snx: Arr[Fin[n_panels], Fin[n_b], Real],
    sny: Arr[Fin[n_panels], Fin[n_b], Real],
    snz: Arr[Fin[n_panels], Fin[n_b], Real],
    sw: Arr[Fin[n_panels], Fin[n_b], T_RC],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    mult_out: Arr[Fin[n_boxes], Fin[n_modes], T_RC],
) -> None:
    """Form spherical-harmonic multipole expansions for octree leaf boxes."""
    for b in Fin[n_boxes]:
        for m in Fin[n_modes]:
            mult_out[b, m] = 0.0
        ps = box_panel_ptr[b]
        pe = box_panel_ptr[b + 1]
        if ps < pe:
            cx = box_centers[b, 0]
            cy = box_centers[b, 1]
            cz = box_centers[b, 2]
            fval = local_scratch((1089,), Real)
            gx = local_scratch((1089,), Real)
            gy = local_scratch((1089,), Real)
            gz = local_scratch((1089,), Real)
            m_loc = local_scratch((1089,), T_RC)
            for m in Fin[n_modes]:
                m_loc[m] = 0.0
            for k in range(ps, pe):
                jp = box_panels[k]
                for c in Fin[n_b]:
                    w = sw[jp, c]
                    bbq_eval_reg_basis_grad_sub(
                        dx=sx[jp, c] - cx,
                        dy=sy[jp, c] - cy,
                        dz=sz[jp, c] - cz,
                        radius=box_radius,
                        order=order,
                        kernel_code=kernel_code,
                        param=param,
                        need_grad=need_g,
                        reg_scale_ell=reg_sc,
                        sh_fac=sh_fac,
                        sh_f1=sh_f1,
                        sh_c1=sh_c1,
                        sh_c2=sh_c2,
                        val_out=fval,
                        gx_out=gx,
                        gy_out=gy,
                        gz_out=gz,
                    )
                    c_sl = gamma_sl * w
                    if need_g == 0:
                        for m in Fin[n_modes]:
                            m_loc[m] = m_loc[m] + c_sl * fval[m]
                    else:
                        c_dl = beta_dl * w
                        nx = snx[jp, c]
                        ny = sny[jp, c]
                        nz = snz[jp, c]
                        for m in Fin[n_modes]:
                            dn = gx[m] * nx + gy[m] * ny + gz[m] * nz
                            m_loc[m] = m_loc[m] + c_sl * fval[m] + c_dl * dn
            for m in Fin[n_modes]:
                mult_out[b, m] = m_loc[m]


@kernel(non_polyhedral=True)
def octree_m2l_eval_phi_kernel(
    is_complex: Const[bool],
    order: Int,
    kernel_code: Int,
    param: Real,
    box_radius: Real,
    use_robin: Int,
    out_sc: Arr[Fin[34], Real],
    chk_dirs: Arr[Fin[n_chk], Fin[3], Real],
    group_shifts: Arr[Fin[n_groups], Fin[3], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    phi_all: Arr[Fin[n_groups], Fin[n_chk], Fin[n_modes], T_RC],
) -> None:
    """Evaluate outgoing check-surface matrices for M2L translation groups."""
    for g in Fin[n_groups]:
        sx = group_shifts[g, 0]
        sy = group_shifts[g, 1]
        sz = group_shifts[g, 2]
        inv_r = 1.0 / box_radius
        fval = local_scratch((1089,), Real)
        gx = local_scratch((1089,), Real)
        gy = local_scratch((1089,), Real)
        gz = local_scratch((1089,), Real)
        jn = local_scratch((34,), Real)
        yn = local_scratch((34,), Real)
        kn = local_scratch((34,), Real)

        for q in Fin[n_chk]:
            ux = chk_dirs[q, 0]
            uy = chk_dirs[q, 1]
            uz = chk_dirs[q, 2]
            dx = sx + box_radius * ux
            dy = sy + box_radius * uy
            dz = sz + box_radius * uz
            r2 = dx * dx + dy * dy + dz * dz
            r = math.sqrt(r2 if r2 > 1e-30 else 1e-30)
            inv_d = 1.0 / r
            if is_complex:
                inv_k = 1.0 / param
                bbq_eval_solid_harm_grad_sub(
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    inv_r=inv_r,
                    order=order,
                    need_grad=use_robin,
                    sh_fac=sh_fac,
                    sh_f1=sh_f1,
                    sh_c1=sh_c1,
                    sh_c2=sh_c2,
                    val=fval,
                    gx=gx,
                    gy=gy,
                    gz=gz,
                )
                ndot_u = (
                    (dx * ux + dy * uy + dz * uz) * inv_d
                    if use_robin != 0
                    else 0.0
                )
                bbq_spherical_jn_sub(order_p1=order + 1, z=param * r, out=jn)
                bbq_spherical_yn_sub(order_p1=order + 1, z=param * r, out=yn)
                inv_rho = box_radius * inv_d
                inv_rho_pow = 1.0
                for ell in range(order + 1):
                    if ell > 0:
                        inv_rho_pow = inv_rho_pow * inv_rho
                    sc = out_sc[ell] * inv_rho_pow
                    ql: T_RC = complex(-sc * yn[ell], sc * jn[ell])
                    i0 = ell * ell
                    i1 = (ell + 1) * (ell + 1)
                    if use_robin == 0:
                        for m in range(i0, i1):
                            phi_all[g, q, m] = ql * fval[m]
                    else:
                        qpl: T_RC = complex(
                            sc * param * yn[ell + 1], -sc * param * jn[ell + 1]
                        )
                        i_inv_k: T_RC = complex(0.0, inv_k)
                        for m in range(i0, i1):
                            fv = fval[m]
                            dn_f = gx[m] * ux + gy[m] * uy + gz[m] * uz
                            v_val = ql * fv
                            dr_val = ql * dn_f + qpl * fv * ndot_u
                            phi_all[g, q, m] = v_val + i_inv_k * dr_val
            else:
                bbq_eval_solid_harm_val_sub(
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    inv_r=inv_r,
                    order=order,
                    sh_fac=sh_fac,
                    sh_f1=sh_f1,
                    sh_c1=sh_c1,
                    sh_c2=sh_c2,
                    val=fval,
                )
                if kernel_code == 0:
                    r_over_d = box_radius * inv_d
                    r2_over_d2 = r_over_d * r_over_d
                    pow_b = r_over_d
                    for ell in range(order + 1):
                        sc = pow_b * inv_r / float(2 * ell + 1)
                        i0 = ell * ell
                        i1 = (ell + 1) * (ell + 1)
                        for m in range(i0, i1):
                            phi_all[g, q, m] = fval[m] * sc
                        pow_b = pow_b * r2_over_d2
                else:
                    bbq_spherical_kn_sub(order_p1=order, z=param * r, out=kn)
                    inv_rho = box_radius * inv_d
                    inv_rho_pow = 1.0
                    for ell in range(order + 1):
                        if ell > 0:
                            inv_rho_pow = inv_rho_pow * inv_rho
                        sc = out_sc[ell] * kn[ell] * inv_rho_pow
                        i0 = ell * ell
                        i1 = (ell + 1) * (ell + 1)
                        for m in range(i0, i1):
                            phi_all[g, q, m] = fval[m] * sc


@kernel(non_polyhedral=True)
def octree_m2l_apply_phi_kernel(
    tgt_ptr: Arr[Fin[n_tgt_p1], np.int32],
    pair_src: Arr[Fin[n_pairs], np.int32],
    pair_grp: Arr[Fin[n_pairs], np.int32],
    phi_all: Arr[Fin[n_groups], Fin[n_chk], Fin[n_modes], T_RC],
    mult_in: Arr[Fin[n_src_boxes], Fin[n_modes], T_RC],
    proj_mat: Arr[Fin[n_modes], Fin[n_chk], T_RC],
    loc_out: Arr[Fin[n_tgt_boxes], Fin[n_modes], T_RC],
) -> None:
    """Apply target-grouped M2L check-surface projections to target boxes."""
    for b in Fin[n_tgt_boxes]:
        v_chk = local_scratch((n_chk,), T_RC)
        ps = tgt_ptr[b]
        pe = tgt_ptr[b + 1]
        if ps < pe:
            for q in Fin[n_chk]:
                v_chk[q] = 0.0
            for k in range(ps, pe):
                s_box = pair_src[k]
                grp = pair_grp[k]
                for q in Fin[n_chk]:
                    s_acc: T_RC = 0.0
                    for m in Fin[n_modes]:
                        s_acc = s_acc + phi_all[grp, q, m] * mult_in[s_box, m]
                    v_chk[q] = v_chk[q] + s_acc
            for m in Fin[n_modes]:
                acc: T_RC = 0.0
                for q in Fin[n_chk]:
                    acc = acc + proj_mat[m, q] * v_chk[q]
                loc_out[b, m] = loc_out[b, m] + acc


@kernel(non_polyhedral=True)
def octree_l2l_to_ball_kernel(
    is_complex: Const[bool],
    order_fmm: Int,
    order_ball: Int,
    kernel_code: Int,
    param: Real,
    box_radius: Real,
    box_sc: Arr[Fin[34], Real],
    ball_to_box: Arr[Fin[n_balls], np.int32],
    box_centers: Arr[Fin[n_boxes], Fin[3], Real],
    ball_centers: Arr[Fin[n_balls], Fin[3], Real],
    ball_radii: Arr[Fin[n_balls], Real],
    chk_dirs: Arr[Fin[n_chk], Fin[3], Real],
    chk_wts: Arr[Fin[n_chk], Real],
    y_chk_mat: Arr[Fin[n_modes_ball], Fin[n_chk], Real],
    box_loc: Arr[Fin[n_boxes], Fin[n_modes_fmm], T_RC],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    ball_loc: Arr[Fin[n_balls], Fin[n_modes_ball], T_RC],
) -> None:
    """Shift octree box local expansions onto target BBQ ball expansions."""
    for b in Fin[n_balls]:
        v_chk = local_scratch((n_chk,), T_RC)
        fval = local_scratch((1089,), Real)
        gx = local_scratch((1089,), Real)
        gy = local_scratch((1089,), Real)
        gz = local_scratch((1089,), Real)
        jn_r = local_scratch((34,), Real)
        inv_rad_sc = local_scratch((34,), T_RC)

        box = ball_to_box[b]
        bx = box_centers[box, 0]
        by = box_centers[box, 1]
        bz = box_centers[box, 2]
        cx = ball_centers[b, 0]
        cy = ball_centers[b, 1]
        cz = ball_centers[b, 2]
        rad = ball_radii[b]

        if is_complex:
            krad = param * rad
            use_rob = 1 if krad >= 2.0 else 0
            bbq_spherical_jn_sub(order_p1=order_ball + 1, z=krad, out=jn_r)
            dfb = 1.0
            pzb = 1.0
            for ell in range(order_ball + 1):
                if ell > 0:
                    dfb = dfb * float(2 * ell + 1)
                    pzb = pzb * krad
                v = pzb / dfb
                sc_b = v if v > 1e-300 else 1e-300
                c_r = jn_r[ell] / sc_b
                if use_rob == 0:
                    inv_rad_sc[ell] = complex(1.0 / c_r, 0.0)
                else:
                    jlp = (float(ell) / krad) * jn_r[ell] - jn_r[ell + 1]
                    c_i = jlp / sc_b
                    d2 = c_r * c_r + c_i * c_i
                    inv_rad_sc[ell] = complex(c_r / d2, -c_i / d2)
            inv_k = 1.0 / param
            i_inv_k: T_RC = complex(0.0, inv_k)
            for q in Fin[n_chk]:
                ux = chk_dirs[q, 0]
                uy = chk_dirs[q, 1]
                uz = chk_dirs[q, 2]
                bbq_eval_reg_basis_grad_sub(
                    dx=(cx + rad * ux) - bx,
                    dy=(cy + rad * uy) - by,
                    dz=(cz + rad * uz) - bz,
                    radius=box_radius,
                    order=order_fmm,
                    kernel_code=2,
                    param=param,
                    need_grad=use_rob,
                    reg_scale_ell=box_sc,
                    sh_fac=sh_fac,
                    sh_f1=sh_f1,
                    sh_c1=sh_c1,
                    sh_c2=sh_c2,
                    val_out=fval,
                    gx_out=gx,
                    gy_out=gy,
                    gz_out=gz,
                )
                s_val: T_RC = 0.0
                if use_rob == 0:
                    for m in Fin[n_modes_fmm]:
                        s_val = s_val + fval[m] * box_loc[box, m]
                else:
                    g_val: T_RC = 0.0
                    for m in Fin[n_modes_fmm]:
                        dn = gx[m] * ux + gy[m] * uy + gz[m] * uz
                        lb_m = box_loc[box, m]
                        s_val = s_val + fval[m] * lb_m
                        g_val = g_val + dn * lb_m
                    s_val = s_val + i_inv_k * g_val
                v_chk[q] = s_val * chk_wts[q]
            for ell in range(order_ball + 1):
                ir_sc = inv_rad_sc[ell]
                i0 = ell * ell
                i1 = (ell + 1) * (ell + 1)
                for m in range(i0, i1):
                    p_val: T_RC = 0.0
                    for q in Fin[n_chk]:
                        p_val = p_val + y_chk_mat[m, q] * v_chk[q]
                    ball_loc[b, m] = ball_loc[b, m] + ir_sc * p_val
        else:
            for q in Fin[n_chk]:
                bbq_eval_reg_basis_val_sub(
                    dx=(cx + rad * chk_dirs[q, 0]) - bx,
                    dy=(cy + rad * chk_dirs[q, 1]) - by,
                    dz=(cz + rad * chk_dirs[q, 2]) - bz,
                    radius=box_radius,
                    order=order_fmm,
                    kernel_code=kernel_code,
                    param=param,
                    reg_scale_ell=box_sc,
                    sh_fac=sh_fac,
                    sh_f1=sh_f1,
                    sh_c1=sh_c1,
                    sh_c2=sh_c2,
                    val_out=fval,
                )
                acc_q: T_RC = 0.0
                for m in Fin[n_modes_fmm]:
                    acc_q = acc_q + fval[m] * box_loc[box, m]
                v_chk[q] = acc_q * chk_wts[q]
            for m in Fin[n_modes_ball]:
                acc_m: T_RC = 0.0
                for q in Fin[n_chk]:
                    acc_m = acc_m + y_chk_mat[m, q] * v_chk[q]
                ball_loc[b, m] = ball_loc[b, m] + acc_m


@kernel(non_polyhedral=True)
def octree_leaf_l2p_pts_kernel(
    order_fmm: Int,
    kernel_code: Int,
    param: Real,
    box_radius: Real,
    box_sc: Arr[Fin[34], Real],
    pt_to_box: Arr[Fin[n_pts], np.int32],
    box_centers: Arr[Fin[n_boxes], Fin[3], Real],
    px: Arr[Fin[n_pts], Real],
    py: Arr[Fin[n_pts], Real],
    pz: Arr[Fin[n_pts], Real],
    box_loc: Arr[Fin[n_boxes], Fin[n_modes], T_RC],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    out: Arr[Fin[n_pts], T_RC],
) -> None:
    """Evaluate octree leaf local expansions directly at target points."""
    for t in Fin[n_pts]:
        box = pt_to_box[t]
        fval = local_scratch((1089,), Real)
        bbq_eval_reg_basis_val_sub(
            dx=px[t] - box_centers[box, 0],
            dy=py[t] - box_centers[box, 1],
            dz=pz[t] - box_centers[box, 2],
            radius=box_radius,
            order=order_fmm,
            kernel_code=kernel_code,
            param=param,
            reg_scale_ell=box_sc,
            sh_fac=sh_fac,
            sh_f1=sh_f1,
            sh_c1=sh_c1,
            sh_c2=sh_c2,
            val_out=fval,
        )
        acc: T_RC = 0.0
        for m in Fin[n_modes]:
            acc = acc + fval[m] * box_loc[box, m]
        out[t] = out[t] + acc


@kernel(non_polyhedral=True)
def bbq_build_p2l_transfers_kernel(
    is_complex: Const[bool],
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    need_g: Int,
    pair_tgt: Arr[Fin[n_pairs], np.int32],
    pair_src: Arr[Fin[n_pairs], np.int32],
    pair_order: Arr[Fin[n_pairs], np.int32],
    pair_t_off: Arr[Fin[n_pairs], Int],
    ball_centers: Arr[Fin[n_balls], Fin[3], Real],
    ball_radii: Arr[Fin[n_balls], Real],
    sx: Arr[Fin[n_panels], Fin[n_b], Real],
    sy: Arr[Fin[n_panels], Fin[n_b], Real],
    sz: Arr[Fin[n_panels], Fin[n_b], Real],
    snx: Arr[Fin[n_panels], Fin[n_b], Real],
    sny: Arr[Fin[n_panels], Fin[n_b], Real],
    snz: Arr[Fin[n_panels], Fin[n_b], Real],
    sw: Arr[Fin[n_panels], Fin[n_b], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    t_data: Arr[Fin[n_tdata], T_RC],
) -> None:
    """Assemble variable-order per-pair P2L transfer matrices into flat CSR."""
    for p in Fin[n_pairs]:
        i = pair_tgt[p]
        j = pair_src[p]
        ord_p = pair_order[p]
        nm = (ord_p + 1) * (ord_p + 1)
        cx = ball_centers[i, 0]
        cy = ball_centers[i, 1]
        cz = ball_centers[i, 2]
        rad = ball_radii[i]
        out_sc = local_scratch((34,), Real)
        if is_complex:
            df = 1.0
            pz = 1.0
            zr = param * rad
            for ell in range(ord_p + 1):
                if ell > 0:
                    df = df * float(2 * ell + 1)
                    pz = pz * zr
                out_sc[ell] = param * (pz / df)
        elif kernel_code == 1:
            bbq_spherical_in_sub(order=ord_p, z=param * rad, out=out_sc)
            pref = 2.0 * param / _M_PI
            for ell in range(ord_p + 1):
                out_sc[ell] = out_sc[ell] * pref
        else:
            for ell in range(ord_p + 1):
                out_sc[ell] = 1.0

        t_off = pair_t_off[p]
        col = local_scratch((1089,), T_RC)
        for c in Fin[n_b]:
            w = sw[j, c]
            wsl = gamma_sl * w
            wdl = beta_dl * w
            for m in range(nm):
                col[m] = 0.0
            if is_complex:
                accum_outgoing_c128_sub(
                    dx=sx[j, c] - cx,
                    dy=sy[j, c] - cy,
                    dz=sz[j, c] - cz,
                    nx=snx[j, c],
                    ny=sny[j, c],
                    nz=snz[j, c],
                    radius=rad,
                    order=ord_p,
                    kernel_code=2,
                    param=param,
                    need_g=need_g,
                    out_scale_ell=out_sc,
                    sh_fac=sh_fac,
                    sh_f1=sh_f1,
                    sh_c1=sh_c1,
                    sh_c2=sh_c2,
                    w_sl=wsl,
                    w_dl=wdl,
                    loc=col,
                )
            else:
                accum_outgoing_f64_sub(
                    dx=sx[j, c] - cx,
                    dy=sy[j, c] - cy,
                    dz=sz[j, c] - cz,
                    nx=snx[j, c],
                    ny=sny[j, c],
                    nz=snz[j, c],
                    radius=rad,
                    order=ord_p,
                    kernel_code=kernel_code,
                    param=param,
                    need_g=need_g,
                    out_scale_ell=out_sc,
                    sh_fac=sh_fac,
                    sh_f1=sh_f1,
                    sh_c1=sh_c1,
                    sh_c2=sh_c2,
                    w_sl=wsl,
                    w_dl=wdl,
                    loc=col,
                )
            for m in range(nm):
                t_data[t_off + m * n_b + c] = col[m]


@kernel(non_polyhedral=True)
def qbx_near_p2l_eval_kernel(
    is_complex: Const[bool],
    order_qbx: Int,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    need_g: Int,
    tx: Arr[Fin[n_targets], Real],
    ty: Arr[Fin[n_targets], Real],
    tz: Arr[Fin[n_targets], Real],
    qbx_cx: Arr[Fin[n_targets], Real],
    qbx_cy: Arr[Fin[n_targets], Real],
    qbx_cz: Arr[Fin[n_targets], Real],
    qbx_rad: Arr[Fin[n_targets], Real],
    near_ptr: Arr[Fin[n_targets_p1], np.int32],
    near_panels: Arr[Fin[n_nnz], np.int32],
    ux: Arr[Fin[n_panels], Fin[m_src], Real],
    uy: Arr[Fin[n_panels], Fin[m_src], Real],
    uz: Arr[Fin[n_panels], Fin[m_src], Real],
    unx: Arr[Fin[n_panels], Fin[m_src], Real],
    uny: Arr[Fin[n_panels], Fin[m_src], Real],
    unz: Arr[Fin[n_panels], Fin[m_src], Real],
    usw: Arr[Fin[n_panels], Fin[m_src], T_RC],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    out: Arr[Fin[n_targets], T_RC],
) -> None:
    """Evaluate near-field QBX target-centered local expansions."""
    for t in Fin[n_targets]:
        ps = near_ptr[t]
        pe = near_ptr[t + 1]
        if ps < pe:
            cx = qbx_cx[t]
            cy = qbx_cy[t]
            cz = qbx_cz[t]
            rad = qbx_rad[t]
            nm = (order_qbx + 1) * (order_qbx + 1)
            loc = local_scratch((1089,), T_RC)
            for m in range(nm):
                loc[m] = 0.0
            out_sc = local_scratch((34,), Real)
            reg_sc = local_scratch((34,), Real)
            if is_complex:
                df = 1.0
                pz = 1.0
                zr = param * rad
                for ell in range(order_qbx + 1):
                    if ell > 0:
                        df = df * float(2 * ell + 1)
                        pz = pz * zr
                    v = pz / df
                    sc = v if v > 1e-300 else 1e-300
                    reg_sc[ell] = sc
                    out_sc[ell] = param * sc
            elif kernel_code == 1:
                bbq_spherical_in_sub(order=order_qbx, z=param * rad, out=reg_sc)
                pref = 2.0 * param / _M_PI
                for ell in range(order_qbx + 1):
                    reg_sc[ell] = max(reg_sc[ell], 1e-300)
                    out_sc[ell] = pref * reg_sc[ell]
            else:
                for ell in range(order_qbx + 1):
                    reg_sc[ell] = 1.0
                    out_sc[ell] = 1.0

            for k in range(ps, pe):
                jp = near_panels[k]
                for c in Fin[m_src]:
                    w = usw[jp, c]
                    wsl = gamma_sl * w
                    wdl = beta_dl * w
                    if is_complex:
                        accum_outgoing_c128_sub(
                            dx=ux[jp, c] - cx,
                            dy=uy[jp, c] - cy,
                            dz=uz[jp, c] - cz,
                            nx=unx[jp, c],
                            ny=uny[jp, c],
                            nz=unz[jp, c],
                            radius=rad,
                            order=order_qbx,
                            kernel_code=2,
                            param=param,
                            need_g=need_g,
                            out_scale_ell=out_sc,
                            sh_fac=sh_fac,
                            sh_f1=sh_f1,
                            sh_c1=sh_c1,
                            sh_c2=sh_c2,
                            w_sl=wsl,
                            w_dl=wdl,
                            loc=loc,
                        )
                    else:
                        accum_outgoing_f64_sub(
                            dx=ux[jp, c] - cx,
                            dy=uy[jp, c] - cy,
                            dz=uz[jp, c] - cz,
                            nx=unx[jp, c],
                            ny=uny[jp, c],
                            nz=unz[jp, c],
                            radius=rad,
                            order=order_qbx,
                            kernel_code=kernel_code,
                            param=param,
                            need_g=need_g,
                            out_scale_ell=out_sc,
                            sh_fac=sh_fac,
                            sh_f1=sh_f1,
                            sh_c1=sh_c1,
                            sh_c2=sh_c2,
                            w_sl=wsl,
                            w_dl=wdl,
                            loc=loc,
                        )
            fval = local_scratch((1089,), Real)
            kc_eff = 2 if is_complex else kernel_code
            bbq_eval_reg_basis_val_sub(
                dx=tx[t] - cx,
                dy=ty[t] - cy,
                dz=tz[t] - cz,
                radius=rad,
                order=order_qbx,
                kernel_code=kc_eff,
                param=param,
                reg_scale_ell=reg_sc,
                sh_fac=sh_fac,
                sh_f1=sh_f1,
                sh_c1=sh_c1,
                sh_c2=sh_c2,
                val_out=fval,
            )
            acc: T_RC = 0.0
            for m in range(nm):
                acc = acc + fval[m] * loc[m]
            out[t] = out[t] + acc


@kernel(non_polyhedral=True)
def bbq_target_specific_addthm_kernel(
    is_complex: Const[bool],
    order: Int,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    has_dl: Int,
    has_sl: Int,
    tx: Arr[Fin[n_targets], Real],
    ty: Arr[Fin[n_targets], Real],
    tz: Arr[Fin[n_targets], Real],
    cx_arr: Arr[Fin[n_targets], Real],
    cy_arr: Arr[Fin[n_targets], Real],
    cz_arr: Arr[Fin[n_targets], Real],
    pan_ptr: Arr[Fin[n_targets_p1], np.int32],
    pan_idx: Arr[Fin[n_nnz], np.int32],
    sx: Arr[Fin[n_panels], Fin[m_src], Real],
    sy: Arr[Fin[n_panels], Fin[m_src], Real],
    sz: Arr[Fin[n_panels], Fin[m_src], Real],
    snx: Arr[Fin[n_panels], Fin[m_src], Real],
    sny: Arr[Fin[n_panels], Fin[m_src], Real],
    snz: Arr[Fin[n_panels], Fin[m_src], Real],
    sw: Arr[Fin[n_panels], Fin[m_src], T_RC],
    out: Arr[Fin[n_targets], T_RC],
) -> None:
    """Evaluate ``O(p)`` Legendre/Bessel addition-theorem BBQ per target."""
    for t in Fin[n_targets]:
        ps = pan_ptr[t]
        pe = pan_ptr[t + 1]
        if ps < pe:
            inv_l = local_scratch((34,), Real)
            inv_l[0] = 0.0
            for ell in range(1, order + 1):
                inv_l[ell] = 1.0 / float(ell)

            cx = cx_arr[t]
            cy = cy_arr[t]
            cz = cz_arr[t]
            ax = tx[t] - cx
            ay = ty[t] - cy
            az = tz[t] - cz
            rx = math.sqrt(ax * ax + ay * ay + az * az)
            ahx = 0.0
            ahy = 0.0
            ahz = 0.0
            if rx > 1e-15:
                inv_rx = 1.0 / rx
                ahx = ax * inv_rx
                ahy = ay * inv_rx
                ahz = az * inv_rx

            reg = local_scratch((34,), Real)
            bes_rx = local_scratch((34,), Real)
            if is_complex:
                bbq_spherical_jn_sub(order_p1=order, z=param * rx, out=bes_rx)
                pref = param * _INV_4PI
                for ell in range(order + 1):
                    reg[ell] = pref * float(2 * ell + 1) * bes_rx[ell]
            elif kernel_code == 1:
                bbq_spherical_in_sub(order=order, z=param * rx, out=bes_rx)
                pref = param / (2.0 * _M_PI * _M_PI)
                for ell in range(order + 1):
                    reg[ell] = pref * float(2 * ell + 1) * bes_rx[ell]

            kl_ry = local_scratch((34,), Real)
            jl_ry = local_scratch((34,), Real)
            yl_ry = local_scratch((34,), Real)
            acc: T_RC = 0.0
            for k in range(ps, pe):
                jp = pan_idx[k]
                for c in Fin[m_src]:
                    bx = sx[jp, c] - cx
                    by = sy[jp, c] - cy
                    bz = sz[jp, c] - cz
                    ry = math.sqrt(bx * bx + by * by + bz * bz)
                    inv_ry = 1.0 / ry
                    bhx = bx * inv_ry
                    bhy = by * inv_ry
                    bhz = bz * inv_ry
                    mu = ahx * bhx + ahy * bhy + ahz * bhz
                    if mu > 1.0:
                        mu = 1.0
                    elif mu < -1.0:
                        mu = -1.0

                    nu_b = 0.0
                    nu_perp = 0.0
                    if has_dl != 0:
                        nx = snx[jp, c]
                        ny = sny[jp, c]
                        nz = snz[jp, c]
                        nu_b = bhx * nx + bhy * ny + bhz * nz
                        nu_perp = (ahx * nx + ahy * ny + ahz * nz) - mu * nu_b

                    val: T_RC = 0.0
                    if is_complex:
                        w = param * ry
                        inv_w = 1.0 / w
                        bbq_spherical_jn_sub(order_p1=order + 1, z=w, out=jl_ry)
                        bbq_spherical_yn_sub(order_p1=order + 1, z=w, out=yl_ry)
                        pl_m2 = 0.0
                        pl_m1 = 1.0
                        dpl_m2 = 0.0
                        dpl_m1 = 0.0
                        sl_c: T_RC = 0.0
                        dl_c: T_RC = 0.0
                        for ell in range(order + 1):
                            pl = 1.0
                            dpl = 0.0
                            if ell == 1:
                                pl = mu
                                dpl = 1.0
                            elif ell >= 2:
                                c2 = float(2 * ell - 1)
                                pl = (
                                    c2 * mu * pl_m1 - float(ell - 1) * pl_m2
                                ) * inv_l[ell]
                                dpl = c2 * pl_m1 + dpl_m2
                            rg = reg[ell]
                            jl = jl_ry[ell]
                            yl = yl_ry[ell]
                            ih_val: T_RC = complex(-yl, jl)
                            if has_sl != 0:
                                sl_c = sl_c + (rg * pl) * ih_val
                            if has_dl != 0:
                                djl = -jl_ry[ell + 1] + float(ell) * inv_w * jl
                                dyl = -yl_ry[ell + 1] + float(ell) * inv_w * yl
                                dih_val: T_RC = complex(-dyl, djl)
                                cb = param * nu_b * pl
                                cp = inv_ry * nu_perp * dpl
                                dl_c = dl_c + rg * (cb * dih_val + cp * ih_val)
                            pl_m2 = pl_m1
                            pl_m1 = pl
                            dpl_m2 = dpl_m1
                            dpl_m1 = dpl
                        if has_sl != 0:
                            val = val + gamma_sl * sl_c
                        if has_dl != 0:
                            val = val + beta_dl * dl_c
                    elif kernel_code == 0:
                        rho = rx * inv_ry
                        rhol = 1.0
                        pl_m2 = 0.0
                        pl_m1 = 1.0
                        dpl_m2 = 0.0
                        dpl_m1 = 0.0
                        s_sl = 0.0
                        s_dl = 0.0
                        for ell in range(order + 1):
                            pl = 1.0
                            dpl = 0.0
                            if ell == 1:
                                pl = mu
                                dpl = 1.0
                            elif ell >= 2:
                                c2 = float(2 * ell - 1)
                                pl = (
                                    c2 * mu * pl_m1 - float(ell - 1) * pl_m2
                                ) * inv_l[ell]
                                dpl = c2 * pl_m1 + dpl_m2
                            if has_sl != 0:
                                s_sl = s_sl + rhol * pl
                            if has_dl != 0:
                                s_dl = s_dl + rhol * (
                                    -float(ell + 1) * nu_b * pl + nu_perp * dpl
                                )
                            rhol = rhol * rho
                            pl_m2 = pl_m1
                            pl_m1 = pl
                            dpl_m2 = dpl_m1
                            dpl_m1 = dpl
                        val = (_INV_4PI * inv_ry) * (
                            gamma_sl * s_sl + beta_dl * inv_ry * s_dl
                        )
                    else:
                        w = param * ry
                        inv_w = 1.0 / w
                        bbq_spherical_kn_sub(order_p1=order + 1, z=w, out=kl_ry)
                        pl_m2 = 0.0
                        pl_m1 = 1.0
                        dpl_m2 = 0.0
                        dpl_m1 = 0.0
                        s_sl = 0.0
                        s_dl = 0.0
                        for ell in range(order + 1):
                            pl = 1.0
                            dpl = 0.0
                            if ell == 1:
                                pl = mu
                                dpl = 1.0
                            elif ell >= 2:
                                c2 = float(2 * ell - 1)
                                pl = (
                                    c2 * mu * pl_m1 - float(ell - 1) * pl_m2
                                ) * inv_l[ell]
                                dpl = c2 * pl_m1 + dpl_m2
                            rg = reg[ell]
                            kl = kl_ry[ell]
                            if has_sl != 0:
                                s_sl = s_sl + rg * kl * pl
                            if has_dl != 0:
                                dkl = -kl_ry[ell + 1] + float(ell) * inv_w * kl
                                s_dl = s_dl + rg * (
                                    param * dkl * nu_b * pl
                                    + inv_ry * kl * nu_perp * dpl
                                )
                            pl_m2 = pl_m1
                            pl_m1 = pl
                            dpl_m2 = dpl_m1
                            dpl_m1 = dpl
                        val = gamma_sl * s_sl + beta_dl * s_dl
                    acc = acc + val * sw[jp, c]
            out[t] = out[t] + acc
