# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty spherical-harmonic, octree FMM, and addition-theorem kernels."""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, DType, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._bie_common.special_lir import (
    spherical_in_sub as bbq_spherical_in_sub,
    spherical_jn_sub as bbq_spherical_jn_sub,
    spherical_kn_sub as bbq_spherical_kn_sub,
    spherical_yn_sub as bbq_spherical_yn_sub,
)


_M_PI: float = math.pi
_SQRT2: float = math.sqrt(2.0)
_C0_SH: float = 1.0 / math.sqrt(4.0 * math.pi)
_INV_4PI: float = 1.0 / (4.0 * math.pi)
T_RC = DType("T_RC", kind="real_or_complex")

(
    n_balls, n_balls_p1, m_b, n_modes, n_panels, n_b, n_nnz, n_boxes,
    n_boxes_p1, n_tgt_boxes, n_tgt_p1, n_src_boxes, n_groups, n_chk,
    n_pairs, n_tdata, n_targets, n_targets_p1, m_src,
) = dims(
    "n_balls n_balls_p1 m_b n_modes n_panels n_b n_nnz n_boxes n_boxes_p1 "
    "n_tgt_boxes n_tgt_p1 n_src_boxes n_groups n_chk n_pairs n_tdata "
    "n_targets n_targets_p1 m_src"
)

_A34 = Arr[Fin[34], Real]
_A34x34 = Arr[Fin[34], Fin[34], Real]
_A1089 = Arr[Fin[1089], Real]
_PB = Arr[Fin[n_panels], Fin[n_b], Real]
_PS = Arr[Fin[n_panels], Fin[m_src], Real]
_B3 = Arr[Fin[n_balls], Fin[3], Real]
_BM = Arr[Fin[n_balls], Fin[m_b], Real]
_BX3 = Arr[Fin[n_boxes], Fin[3], Real]
_T1 = Arr[Fin[n_targets], Real]
_I32P = Arr[Fin[n_pairs], np.int32]


@kernel(non_polyhedral=True)
def bbq_out_scale_sub(
    is_complex: Const[bool], order: Int, kernel_code: Int,
    param: Real, rad: Real, out_sc: _A34,
) -> None:
    """Compute outgoing radial scale factors ``out_sc[0..order]`` for one ball."""
    if is_complex:
        df, pz, zr = 1.0, 1.0, param * rad
        for ell in range(order + 1):
            if ell > 0:
                df, pz = df * float(2 * ell + 1), pz * zr
            out_sc[ell] = param * (pz / df)
    elif kernel_code == 1:
        bbq_spherical_in_sub(order=order, z=param * rad, out=out_sc)
        pref = 2.0 * param / _M_PI
        for ell in range(order + 1):
            out_sc[ell] = out_sc[ell] * pref
    else:
        for ell in range(order + 1):
            out_sc[ell] = 1.0


out_scale_f64_sub = bbq_out_scale_sub.specialize(is_complex=False)
out_scale_c128_sub = bbq_out_scale_sub.specialize(is_complex=True)


@kernel(non_polyhedral=True)
def bbq_eval_solid_harm_sub(
    with_grad: Const[bool], dx: Real, dy: Real, dz: Real, inv_r: Real,
    order: Int, need_grad: Int, sh_fac: _A34, sh_f1: _A34,
    sh_c1: _A34x34, sh_c2: _A34x34,
    val: _A1089, gx: _A1089, gy: _A1089, gz: _A1089,
) -> None:
    """Evaluate pole-free Cartesian orthonormal solid harmonics and gradients."""
    x, y, z = dx * inv_r, dy * inv_r, dz * inv_r
    r2, z_re, z_im = x * x + y * y + z * z, _C0_SH, 0.0
    dx_re, dx_im, dy_re, dy_im, dz_re, dz_im = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for m in range(order + 1):
        if m > 0:
            fac = sh_fac[m]
            oz_r, oz_i = z_re, z_im
            z_re = fac * (x * oz_r - y * oz_i)
            z_im = fac * (x * oz_i + y * oz_r)
            if with_grad and need_grad != 0:
                xr, xi = dx_re, dx_im
                yr, yi = dy_re, dy_im
                zr, zi = dz_re, dz_im
                dx_re = fac * (oz_r + x * xr - y * xi)
                dx_im = fac * (oz_i + x * xi + y * xr)
                dy_re = fac * (-oz_i + x * yr - y * yi)
                dy_im = fac * (oz_r + x * yi + y * yr)
                dz_re = fac * (x * zr - y * zi)
                dz_im = fac * (x * zi + y * zr)
        p2r, p2i, p1r, p1i = 0.0, 0.0, 0.0, 0.0
        x2r, x2i, y2r, y2i, z2r, z2i = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        x1r, x1i, y1r, y1i, z1r, z1i = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for ell in range(m, order + 1):
            plr, pli = 0.0, 0.0
            xlr, xli, ylr, yli, zlr, zli = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if ell == m:
                plr, pli = z_re, z_im
                if with_grad and need_grad != 0:
                    xlr, xli, ylr, yli = dx_re, dx_im, dy_re, dy_im
                    zlr, zli = dz_re, dz_im
            elif ell == m + 1:
                f1 = sh_f1[m]
                plr, pli = f1 * z * p1r, f1 * z * p1i
                if with_grad and need_grad != 0:
                    xlr, xli = f1 * z * x1r, f1 * z * x1i
                    ylr, yli = f1 * z * y1r, f1 * z * y1i
                    zlr, zli = f1 * (p1r + z * z1r), f1 * (p1i + z * z1i)
            else:
                c1, c2 = sh_c1[ell, m], sh_c2[ell, m]
                plr = c1 * z * p1r - c2 * r2 * p2r
                pli = c1 * z * p1i - c2 * r2 * p2i
                if with_grad and need_grad != 0:
                    xlr = c1 * z * x1r - c2 * (2.0 * x * p2r + r2 * x2r)
                    xli = c1 * z * x1i - c2 * (2.0 * x * p2i + r2 * x2i)
                    ylr = c1 * z * y1r - c2 * (2.0 * y * p2r + r2 * y2r)
                    yli = c1 * z * y1i - c2 * (2.0 * y * p2i + r2 * y2i)
                    zlr = c1 * (p1r + z * z1r) - c2 * (2.0 * z * p2r + r2 * z2r)
                    zli = c1 * (p1i + z * z1i) - c2 * (2.0 * z * p2i + r2 * z2i)
            bl = ell * ell + ell
            if m == 0:
                val[bl] = plr
                if with_grad and need_grad != 0:
                    gx[bl] = xlr * inv_r
                    gy[bl] = ylr * inv_r
                    gz[bl] = zlr * inv_r
            else:
                val[bl + m] = _SQRT2 * plr
                val[bl - m] = _SQRT2 * pli
                if with_grad and need_grad != 0:
                    sir = _SQRT2 * inv_r
                    gx[bl + m] = sir * xlr
                    gy[bl + m] = sir * ylr
                    gz[bl + m] = sir * zlr
                    gx[bl - m] = sir * xli
                    gy[bl - m] = sir * yli
                    gz[bl - m] = sir * zli
            p2r, p2i, p1r, p1i = p1r, p1i, plr, pli
            if with_grad and need_grad != 0:
                x2r, x2i, y2r, y2i, z2r, z2i = x1r, x1i, y1r, y1i, z1r, z1i
                x1r, x1i, y1r, y1i, z1r, z1i = xlr, xli, ylr, yli, zlr, zli


bbq_eval_solid_harm_val_sub = bbq_eval_solid_harm_sub.specialize(with_grad=False)
bbq_eval_solid_harm_grad_sub = bbq_eval_solid_harm_sub.specialize(with_grad=True)


@kernel(non_polyhedral=True)
def bbq_eval_reg_basis_sub(
    with_grad: Const[bool], dx: Real, dy: Real, dz: Real, radius: Real,
    order: Int, kernel_code: Int, param: Real, need_grad: Int,
    reg_scale_ell: _A34, sh_fac: _A34, sh_f1: _A34,
    sh_c1: _A34x34, sh_c2: _A34x34,
    val_out: _A1089, gx_out: _A1089, gy_out: _A1089, gz_out: _A1089,
) -> None:
    """Evaluate regular Laplace/Yukawa/Helmholtz basis and optional gradients."""
    inv_r = 1.0 / radius
    if with_grad:
        bbq_eval_solid_harm_grad_sub(
            dx, dy, dz, inv_r, order, need_grad,
            sh_fac, sh_f1, sh_c1, sh_c2, val_out, gx_out, gy_out, gz_out,
        )
    else:
        bbq_eval_solid_harm_val_sub(
            dx, dy, dz, inv_r, order, 0,
            sh_fac, sh_f1, sh_c1, sh_c2, val_out, gx_out, gy_out, gz_out,
        )
    if kernel_code != 0:
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        bes = local_scratch((34,), Real)
        if kernel_code == 1:
            bbq_spherical_in_sub(order=order + 1, z=param * r, out=bes)
        else:
            bbq_spherical_jn_sub(order=order + 1, z=param * r, out=bes)
        sr = r if r > 1e-30 else 1.0
        rho, ux, uy, uz = sr * inv_r, dx / sr, dy / sr, dz / sr
        rp, df, pz, zr = 1.0, 1.0, 1.0, param * radius
        for ell in range(order + 1):
            if ell > 0:
                rp, df, pz = rp * rho, df * float(2 * ell + 1), pz * zr
            sc, dr = reg_scale_ell[ell], 0.0
            if r > 1e-7 * radius:
                rat = (bes[ell] / sc) / rp
                if with_grad:
                    sgn_p = param if kernel_code == 1 else -param
                    dr = (sgn_p * bes[ell + 1] / sc) / rp
            else:
                rat = ((pz / df) / sc) if kernel_code == 1 else 1.0
            for idx in range(ell * ell, (ell + 1) * (ell + 1)):
                f = val_out[idx]
                val_out[idx] = rat * f
                if with_grad and need_grad != 0:
                    dfr = dr * f
                    gx_out[idx] = rat * gx_out[idx] + dfr * ux
                    gy_out[idx] = rat * gy_out[idx] + dfr * uy
                    gz_out[idx] = rat * gz_out[idx] + dfr * uz


bbq_eval_reg_basis_val_sub = bbq_eval_reg_basis_sub.specialize(with_grad=False)
bbq_eval_reg_basis_grad_sub = bbq_eval_reg_basis_sub.specialize(with_grad=True)


@kernel(non_polyhedral=True)
def bbq_accum_outgoing_sub(
    is_complex: Const[bool], dx: Real, dy: Real, dz: Real,
    nx: Real, ny: Real, nz: Real, radius: Real, order: Int, kernel_code: Int,
    param: Real, need_g: Int, out_scale_ell: _A34, sh_fac: _A34, sh_f1: _A34,
    sh_c1: _A34x34, sh_c2: _A34x34, w_sl: T_RC, w_dl: T_RC,
    loc: Arr[Fin[1089], T_RC],
) -> None:
    """Accumulate outgoing Laplace/Yukawa/Helmholtz basis into ``loc``."""
    fval = local_scratch((1089,), Real)
    gx = local_scratch((1089,), Real)
    gy = local_scratch((1089,), Real)
    gz = local_scratch((1089,), Real)
    inv_r = 1.0 / radius
    bbq_eval_solid_harm_grad_sub(
        dx, dy, dz, inv_r, order, need_g,
        sh_fac, sh_f1, sh_c1, sh_c2, fval, gx, gy, gz,
    )
    r2 = dx * dx + dy * dy + dz * dz
    r = math.sqrt(r2 if r2 > 1e-30 else 1e-30)
    inv_d = 1.0 / r
    ndot = (dx * nx + dy * ny + dz * nz) if need_g != 0 else 0.0
    inv_rho = radius * inv_d
    jn = local_scratch((34,), Real)
    yn = local_scratch((34,), Real)
    kn = local_scratch((34,), Real)
    if is_complex:
        bbq_spherical_jn_sub(order=order + 1, z=param * r, out=jn)
        bbq_spherical_yn_sub(order_p1=order + 1, z=param * r, out=yn)
    elif kernel_code != 0:
        bbq_spherical_kn_sub(order_p1=order + 1, z=param * r, out=kn)

    ndu, ndr2 = ndot * inv_d, ndot * inv_d * inv_d
    irp, pb, r2d2 = 1.0, inv_rho, inv_rho * inv_rho
    for ell in range(order + 1):
        if ell > 0:
            irp = irp * inv_rho
        cf: T_RC = 0.0
        cg: T_RC = 0.0
        if is_complex:
            sc = out_scale_ell[ell] * irp
            ql: T_RC = complex(-sc * yn[ell], sc * jn[ell])
            if need_g == 0:
                cf = w_sl * ql
            else:
                qpl: T_RC = complex(
                    sc * param * yn[ell + 1], -sc * param * jn[ell + 1]
                )
                cf, cg = w_sl * ql + w_dl * qpl * ndu, w_dl * ql
        elif kernel_code == 0:
            sc = pb * inv_r / float(2 * ell + 1)
            pb = pb * r2d2
            if need_g == 0:
                cf = w_sl * sc
            else:
                cg = w_dl * sc
                cf = w_sl * sc - cg * float(2 * ell + 1) * ndr2
        else:
            sc = out_scale_ell[ell] * irp
            qlr = sc * kn[ell]
            if need_g == 0:
                cf = w_sl * qlr
            else:
                cf = w_sl * qlr - w_dl * (sc * param * kn[ell + 1]) * ndu
                cg = w_dl * qlr
        if need_g == 0:
            for idx in range(ell * ell, (ell + 1) * (ell + 1)):
                loc[idx] = loc[idx] + cf * fval[idx]
        else:
            for idx in range(ell * ell, (ell + 1) * (ell + 1)):
                loc[idx] = (
                    loc[idx] + cf * fval[idx]
                    + cg * (gx[idx] * nx + gy[idx] * ny + gz[idx] * nz)
                )


accum_outgoing_f64_sub = bbq_accum_outgoing_sub.specialize(
    T_RC=np.float64, is_complex=False
)
accum_outgoing_c128_sub = bbq_accum_outgoing_sub.specialize(
    T_RC=np.complex128, is_complex=True
)


@kernel(non_polyhedral=True)
def bbq_eval_reg_basis_balls_kernel(
    order: Int, kernel_code: Int, param: Real, centers: _B3,
    radii: Arr[Fin[n_balls], Real], pts_x: _BM, pts_y: _BM, pts_z: _BM,
    sh_fac: _A34, sh_f1: _A34, sh_c1: _A34x34, sh_c2: _A34x34,
    reg_mats: Arr[Fin[n_balls], Fin[m_b], Fin[n_modes], Real],
) -> None:
    """Evaluate regular ball basis matrices for all balls and target nodes."""
    for b in Fin[n_balls]:
        cx, cy, cz, rad = centers[b, 0], centers[b, 1], centers[b, 2], radii[b]
        reg_sc = local_scratch((34,), Real)
        if kernel_code == 1:
            bbq_spherical_in_sub(order=order, z=param * rad, out=reg_sc)
            for ell in range(order + 1):
                reg_sc[ell] = max(reg_sc[ell], 1e-300)
        elif kernel_code == 2:
            df, pz, zr = 1.0, 1.0, param * rad
            for ell in range(order + 1):
                if ell > 0:
                    df, pz = df * float(2 * ell + 1), pz * zr
                reg_sc[ell] = max(pz / df, 1e-300)
        else:
            for ell in range(order + 1):
                reg_sc[ell] = 1.0
        fval = local_scratch((1089,), Real)
        gx_d = local_scratch((1089,), Real)
        gy_d = local_scratch((1089,), Real)
        gz_d = local_scratch((1089,), Real)
        for a in Fin[m_b]:
            bbq_eval_reg_basis_val_sub(
                pts_x[b, a] - cx, pts_y[b, a] - cy, pts_z[b, a] - cz,
                rad, order, kernel_code, param, 0, reg_sc,
                sh_fac, sh_f1, sh_c1, sh_c2, fval, gx_d, gy_d, gz_d,
            )
            for m in Fin[n_modes]:
                reg_mats[b, a, m] = fval[m]


@kernel(non_polyhedral=True)
def bbq_p2l_surface_kernel(
    is_complex: Const[bool], order: Int, kernel_code: Int, param: Real,
    beta_dl: T_RC, gamma_sl: T_RC, need_g: Int, centers: _B3,
    radii: Arr[Fin[n_balls], Real],
    p2l_row_ptr: Arr[Fin[n_balls_p1], np.int32],
    p2l_src_panel: Arr[Fin[n_nnz], np.int32],
    sx: _PB, sy: _PB, sz: _PB, snx: _PB, sny: _PB, snz: _PB,
    sw: Arr[Fin[n_panels], Fin[n_b], T_RC],
    sh_fac: _A34, sh_f1: _A34, sh_c1: _A34x34, sh_c2: _A34x34,
    loc_coeffs: Arr[Fin[n_balls], Fin[n_modes], T_RC],
) -> None:
    """Accumulate surface panel sources into ball local expansions."""
    for b in Fin[n_balls]:
        ps, pe = p2l_row_ptr[b], p2l_row_ptr[b + 1]
        if ps < pe:
            cx, cy, cz, rad = centers[b, 0], centers[b, 1], centers[b, 2], radii[b]
            out_sc = local_scratch((34,), Real)
            if is_complex:
                out_scale_c128_sub(order, 2, param, rad, out_sc)
            else:
                out_scale_f64_sub(order, kernel_code, param, rad, out_sc)
            loc = local_scratch((1089,), T_RC)
            for m in Fin[n_modes]:
                loc[m] = 0.0
            for k in range(ps, pe):
                jp = p2l_src_panel[k]
                for c in Fin[n_b]:
                    w = sw[jp, c]
                    wsl, wdl = gamma_sl * w, beta_dl * w
                    dx, dy, dz = sx[jp, c] - cx, sy[jp, c] - cy, sz[jp, c] - cz
                    if is_complex:
                        accum_outgoing_c128_sub(
                            dx, dy, dz, snx[jp, c], sny[jp, c], snz[jp, c],
                            rad, order, 2, param, need_g, out_sc,
                            sh_fac, sh_f1, sh_c1, sh_c2, wsl, wdl, loc,
                        )
                    else:
                        accum_outgoing_f64_sub(
                            dx, dy, dz, snx[jp, c], sny[jp, c], snz[jp, c],
                            rad, order, kernel_code, param, need_g, out_sc,
                            sh_fac, sh_f1, sh_c1, sh_c2, wsl, wdl, loc,
                        )
            for m in Fin[n_modes]:
                loc_coeffs[b, m] = loc_coeffs[b, m] + loc[m]


@kernel(non_polyhedral=True)
def octree_p2m_sh_kernel(
    order: Int, kernel_code: Int, param: Real, beta_dl: T_RC, gamma_sl: T_RC,
    need_g: Int, box_centers: _BX3, box_radius: Real, reg_sc: _A34,
    box_panel_ptr: Arr[Fin[n_boxes_p1], np.int32],
    box_panels: Arr[Fin[n_nnz], np.int32],
    sx: _PB, sy: _PB, sz: _PB, snx: _PB, sny: _PB, snz: _PB,
    sw: Arr[Fin[n_panels], Fin[n_b], T_RC],
    sh_fac: _A34, sh_f1: _A34, sh_c1: _A34x34, sh_c2: _A34x34,
    mult_out: Arr[Fin[n_boxes], Fin[n_modes], T_RC],
) -> None:
    """Form spherical-harmonic multipole expansions for octree leaf boxes."""
    for b in Fin[n_boxes]:
        for m in Fin[n_modes]:
            mult_out[b, m] = 0.0
        ps, pe = box_panel_ptr[b], box_panel_ptr[b + 1]
        if ps < pe:
            cx, cy, cz = box_centers[b, 0], box_centers[b, 1], box_centers[b, 2]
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
                        sx[jp, c] - cx, sy[jp, c] - cy, sz[jp, c] - cz,
                        box_radius, order, kernel_code, param, need_g, reg_sc,
                        sh_fac, sh_f1, sh_c1, sh_c2, fval, gx, gy, gz,
                    )
                    c_sl = gamma_sl * w
                    if need_g == 0:
                        for m in Fin[n_modes]:
                            m_loc[m] = m_loc[m] + c_sl * fval[m]
                    else:
                        c_dl = beta_dl * w
                        nx, ny, nz = snx[jp, c], sny[jp, c], snz[jp, c]
                        for m in Fin[n_modes]:
                            m_loc[m] = (
                                m_loc[m] + c_sl * fval[m]
                                + c_dl * (gx[m] * nx + gy[m] * ny + gz[m] * nz)
                            )
            for m in Fin[n_modes]:
                mult_out[b, m] = m_loc[m]


@kernel(non_polyhedral=True)
def octree_m2l_eval_phi_kernel(
    is_complex: Const[bool], order: Int, kernel_code: Int, param: Real,
    box_radius: Real, use_robin: Int, out_sc: _A34,
    chk_dirs: Arr[Fin[n_chk], Fin[3], Real],
    group_shifts: Arr[Fin[n_groups], Fin[3], Real],
    sh_fac: _A34, sh_f1: _A34, sh_c1: _A34x34, sh_c2: _A34x34,
    phi_all: Arr[Fin[n_groups], Fin[n_chk], Fin[n_modes], T_RC],
) -> None:
    """Evaluate outgoing check-surface matrices for M2L translation groups."""
    for g in Fin[n_groups]:
        sx, sy, sz = group_shifts[g, 0], group_shifts[g, 1], group_shifts[g, 2]
        loc = local_scratch((1089,), T_RC)
        for q in Fin[n_chk]:
            ux, uy, uz = chk_dirs[q, 0], chk_dirs[q, 1], chk_dirs[q, 2]
            dx = sx + box_radius * ux
            dy = sy + box_radius * uy
            dz = sz + box_radius * uz
            for m in Fin[n_modes]:
                loc[m] = 0.0
            if is_complex:
                w_sl: T_RC = complex(1.0, 0.0)
                w_dl: T_RC = (
                    complex(0.0, 1.0 / param)
                    if use_robin != 0 else complex(0.0, 0.0)
                )
                accum_outgoing_c128_sub(
                    dx, dy, dz, ux, uy, uz, box_radius, order, 2, param,
                    use_robin, out_sc, sh_fac, sh_f1, sh_c1, sh_c2,
                    w_sl, w_dl, loc,
                )
            else:
                accum_outgoing_f64_sub(
                    dx, dy, dz, ux, uy, uz, box_radius, order, kernel_code,
                    param, 0, out_sc, sh_fac, sh_f1, sh_c1, sh_c2,
                    1.0, 0.0, loc,
                )
            for m in Fin[n_modes]:
                phi_all[g, q, m] = loc[m]


@kernel(non_polyhedral=True)
def octree_m2l_apply_phi_kernel(
    tgt_ptr: Arr[Fin[n_tgt_p1], np.int32], pair_src: _I32P, pair_grp: _I32P,
    phi_all: Arr[Fin[n_groups], Fin[n_chk], Fin[n_modes], T_RC],
    mult_in: Arr[Fin[n_src_boxes], Fin[n_modes], T_RC],
    proj_mat: Arr[Fin[n_modes], Fin[n_chk], T_RC],
    loc_out: Arr[Fin[n_tgt_boxes], Fin[n_modes], T_RC],
) -> None:
    """Apply target-grouped M2L check-surface projections to target boxes."""
    for b in Fin[n_tgt_boxes]:
        v_chk = local_scratch((n_chk,), T_RC)
        ps, pe = tgt_ptr[b], tgt_ptr[b + 1]
        if ps < pe:
            for q in Fin[n_chk]:
                v_chk[q] = 0.0
            for k in range(ps, pe):
                sb, grp = pair_src[k], pair_grp[k]
                for q in Fin[n_chk]:
                    sa: T_RC = 0.0
                    for m in Fin[n_modes]:
                        sa = sa + phi_all[grp, q, m] * mult_in[sb, m]
                    v_chk[q] = v_chk[q] + sa
            for m in Fin[n_modes]:
                acc: T_RC = 0.0
                for q in Fin[n_chk]:
                    acc = acc + proj_mat[m, q] * v_chk[q]
                loc_out[b, m] = loc_out[b, m] + acc


@kernel(non_polyhedral=True)
def bbq_build_p2l_transfers_kernel(
    is_complex: Const[bool], kernel_code: Int, param: Real, beta_dl: T_RC,
    gamma_sl: T_RC, need_g: Int, pair_tgt: _I32P, pair_src: _I32P,
    pair_order: _I32P, pair_t_off: Arr[Fin[n_pairs], Int], ball_centers: _B3,
    ball_radii: Arr[Fin[n_balls], Real],
    sx: _PB, sy: _PB, sz: _PB, snx: _PB, sny: _PB, snz: _PB, sw: _PB,
    sh_fac: _A34, sh_f1: _A34, sh_c1: _A34x34, sh_c2: _A34x34,
    t_data: Arr[Fin[n_tdata], T_RC],
) -> None:
    """Assemble variable-order per-pair P2L transfer matrices into flat CSR."""
    for p in Fin[n_pairs]:
        i, j, ord_p = pair_tgt[p], pair_src[p], pair_order[p]
        nm, t_off = (ord_p + 1) * (ord_p + 1), pair_t_off[p]
        cx, cy, cz = ball_centers[i, 0], ball_centers[i, 1], ball_centers[i, 2]
        rad = ball_radii[i]
        out_sc = local_scratch((34,), Real)
        if is_complex:
            out_scale_c128_sub(ord_p, 2, param, rad, out_sc)
        else:
            out_scale_f64_sub(ord_p, kernel_code, param, rad, out_sc)
        col = local_scratch((1089,), T_RC)
        for c in Fin[n_b]:
            w = sw[j, c]
            wsl, wdl = gamma_sl * w, beta_dl * w
            dx, dy, dz = sx[j, c] - cx, sy[j, c] - cy, sz[j, c] - cz
            for m in range(nm):
                col[m] = 0.0
            if is_complex:
                accum_outgoing_c128_sub(
                    dx, dy, dz, snx[j, c], sny[j, c], snz[j, c], rad, ord_p,
                    2, param, need_g, out_sc, sh_fac, sh_f1, sh_c1, sh_c2,
                    wsl, wdl, col,
                )
            else:
                accum_outgoing_f64_sub(
                    dx, dy, dz, snx[j, c], sny[j, c], snz[j, c], rad, ord_p,
                    kernel_code, param, need_g, out_sc, sh_fac, sh_f1,
                    sh_c1, sh_c2, wsl, wdl, col,
                )
            for m in range(nm):
                t_data[t_off + m * n_b + c] = col[m]


@kernel(non_polyhedral=True)
def bbq_target_specific_addthm_kernel(
    is_complex: Const[bool], order: Int, kernel_code: Int, param: Real,
    beta_dl: T_RC, gamma_sl: T_RC, has_dl: Int, has_sl: Int,
    tx: _T1, ty: _T1, tz: _T1, cx_arr: _T1, cy_arr: _T1, cz_arr: _T1,
    pan_ptr: Arr[Fin[n_targets_p1], np.int32],
    pan_idx: Arr[Fin[n_nnz], np.int32],
    sx: _PS, sy: _PS, sz: _PS, snx: _PS, sny: _PS, snz: _PS,
    sw: Arr[Fin[n_panels], Fin[m_src], T_RC], out: Arr[Fin[n_targets], T_RC],
) -> None:
    """Evaluate ``O(p)`` Legendre/Bessel addition-theorem BBQ per target."""
    for t in Fin[n_targets]:
        ps, pe = pan_ptr[t], pan_ptr[t + 1]
        if ps < pe:
            inv_l = local_scratch((34,), Real)
            inv_l[0] = 0.0
            for ell in range(1, order + 1):
                inv_l[ell] = 1.0 / float(ell)
            cx, cy, cz = cx_arr[t], cy_arr[t], cz_arr[t]
            ax, ay, az = tx[t] - cx, ty[t] - cy, tz[t] - cz
            rx = math.sqrt(ax * ax + ay * ay + az * az)
            ahx, ahy, ahz = 0.0, 0.0, 0.0
            if rx > 1e-15:
                irx = 1.0 / rx
                ahx, ahy, ahz = ax * irx, ay * irx, az * irx
            reg = local_scratch((34,), Real)
            bes_rx = local_scratch((34,), Real)
            if is_complex or kernel_code == 1:
                if is_complex:
                    bbq_spherical_jn_sub(order=order, z=param * rx, out=bes_rx)
                else:
                    bbq_spherical_in_sub(order=order, z=param * rx, out=bes_rx)
                pref = (
                    param * _INV_4PI
                    if is_complex else param / (2.0 * _M_PI * _M_PI)
                )
                for ell in range(order + 1):
                    reg[ell] = pref * float(2 * ell + 1) * bes_rx[ell]
            pl_a = local_scratch((34,), Real)
            dpl_a = local_scratch((34,), Real)
            kl_ry = local_scratch((34,), Real)
            jl_ry = local_scratch((34,), Real)
            yl_ry = local_scratch((34,), Real)
            acc: T_RC = 0.0
            for k in range(ps, pe):
                jp = pan_idx[k]
                for c in Fin[m_src]:
                    bx, by, bz = sx[jp, c] - cx, sy[jp, c] - cy, sz[jp, c] - cz
                    ry = math.sqrt(bx * bx + by * by + bz * bz)
                    iry = 1.0 / ry
                    bhx, bhy, bhz = bx * iry, by * iry, bz * iry
                    mu = max(-1.0, min(1.0, ahx * bhx + ahy * bhy + ahz * bhz))
                    nub, nup = 0.0, 0.0
                    if has_dl != 0:
                        nx, ny, nz = snx[jp, c], sny[jp, c], snz[jp, c]
                        nub = bhx * nx + bhy * ny + bhz * nz
                        nup = (ahx * nx + ahy * ny + ahz * nz) - mu * nub
                    pl_a[0] = 1.0
                    dpl_a[0] = 0.0
                    if order >= 1:
                        pl_a[1] = mu
                        dpl_a[1] = 1.0
                    for ell in range(2, order + 1):
                        c2 = float(2 * ell - 1)
                        p1, p2 = pl_a[ell - 1], pl_a[ell - 2]
                        pl_a[ell] = (c2 * mu * p1 - float(ell - 1) * p2) * inv_l[ell]
                        dpl_a[ell] = c2 * p1 + dpl_a[ell - 2]
                    val: T_RC = 0.0
                    if is_complex:
                        w = param * ry
                        iw = 1.0 / w
                        bbq_spherical_jn_sub(order=order + 1, z=w, out=jl_ry)
                        bbq_spherical_yn_sub(order_p1=order + 1, z=w, out=yl_ry)
                        slc: T_RC = 0.0
                        dlc: T_RC = 0.0
                        for ell in range(order + 1):
                            pl, rg = pl_a[ell], reg[ell]
                            jl, yl = jl_ry[ell], yl_ry[ell]
                            ih: T_RC = complex(-yl, jl)
                            if has_sl != 0:
                                slc = slc + (rg * pl) * ih
                            if has_dl != 0:
                                dih: T_RC = complex(
                                    -(-yl_ry[ell + 1] + float(ell) * iw * yl),
                                    -jl_ry[ell + 1] + float(ell) * iw * jl,
                                )
                                t1 = (param * nub * pl) * dih
                                t2 = (iry * nup * dpl_a[ell]) * ih
                                dlc = dlc + rg * (t1 + t2)
                        val = gamma_sl * slc + beta_dl * dlc
                    elif kernel_code == 0:
                        rho, rl, ssl, sdl = rx * iry, 1.0, 0.0, 0.0
                        for ell in range(order + 1):
                            pl = pl_a[ell]
                            if has_sl != 0:
                                ssl = ssl + rl * pl
                            if has_dl != 0:
                                term = -float(ell + 1) * nub * pl + nup * dpl_a[ell]
                                sdl = sdl + rl * term
                            rl = rl * rho
                        val = (_INV_4PI * iry) * (
                            gamma_sl * ssl + beta_dl * iry * sdl
                        )
                    else:
                        w = param * ry
                        iw = 1.0 / w
                        bbq_spherical_kn_sub(order_p1=order + 1, z=w, out=kl_ry)
                        ssl, sdl = 0.0, 0.0
                        for ell in range(order + 1):
                            pl, rg, kl = pl_a[ell], reg[ell], kl_ry[ell]
                            if has_sl != 0:
                                ssl = ssl + rg * kl * pl
                            if has_dl != 0:
                                dkl = -kl_ry[ell + 1] + float(ell) * iw * kl
                                t1 = param * dkl * nub * pl
                                t2 = iry * kl * nup * dpl_a[ell]
                                sdl = sdl + rg * (t1 + t2)
                        val = gamma_sl * ssl + beta_dl * sdl
                    acc = acc + val * sw[jp, c]
            out[t] = out[t] + acc
