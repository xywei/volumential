# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""2D and 3D local-ball Duffy/sinh-Duffy builder and panel apply kernels."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, scratch
from loopty.math import cos, exp, sin, sqrt, where

from volumential.fmm.unified_boxcode._local_ball_kernels_impl._common import (
    T_val,
    n_b,
    n_fine,
    n_panels,
    n_quads,
    n_rhs,
    n_t,
    q_ord,
)


# ---------------------------------------------------------------------------
# 1. 2D Local-Ball Panel Correction Apply (Single-RHS & Multi-RHS)
# ---------------------------------------------------------------------------


@kernel
def local_ball_apply_2d_c_kernel(
    c_mat: Arr[Fin[n_panels], Fin[q_ord], Fin[3], Fin[q_ord], T_val],
    pan_nbrs: Arr[Fin[n_panels], Fin[3], Fin[n_panels]],
    sigma: Arr[Fin[n_panels], Fin[q_ord], T_val],
    zero: T_val,
    pot_out: Arr[Fin[n_panels], Fin[q_ord], T_val],
):
    """Apply 2D panel-local singular correction blocks (single-RHS)."""
    for p in pot_out.dom:
        for a in pot_out.dom[p]:
            acc = scratch((1,), dtype=T_val)
            acc[0] = zero
            for s in pan_nbrs.dom[p]:
                q_pan = pan_nbrs[p, s]
                for b in sigma.dom[q_pan]:
                    acc[0] += c_mat[p, a, s, b] * sigma[q_pan, b]
            pot_out[p, a] = acc[0]


@kernel
def local_ball_apply_2d_mrhs_c_kernel(
    c_mat: Arr[Fin[n_panels], Fin[q_ord], Fin[3], Fin[q_ord], T_val],
    pan_nbrs: Arr[Fin[n_panels], Fin[3], Fin[n_panels]],
    sigma: Arr[Fin[n_panels], Fin[q_ord], Fin[n_rhs], T_val],
    zero: T_val,
    pot_out: Arr[Fin[n_panels], Fin[q_ord], Fin[n_rhs], T_val],
):
    """Apply 2D panel-local singular correction blocks (multi-RHS)."""
    for p in pot_out.dom:
        for a in pot_out.dom[p]:
            for r0 in pot_out.dom[p, a]:
                pot_out[p, a, r0] = zero
            for s in pan_nbrs.dom[p]:
                q_pan = pan_nbrs[p, s]
                for b in sigma.dom[q_pan]:
                    cval = scratch((1,), dtype=T_val)
                    cval[0] = c_mat[p, a, s, b]
                    for r in pot_out.dom[p, a]:
                        pot_out[p, a, r] += cval[0] * sigma[q_pan, b, r]


@kernel
def local_ball_apply_2d_stokeslet_c_kernel(
    c_sym: Arr[Fin[n_panels], Fin[3], Fin[q_ord], Fin[3], Fin[q_ord], T_val],
    pan_nbrs: Arr[Fin[n_panels], Fin[3], Fin[n_panels]],
    fx: Arr[Fin[n_panels], Fin[q_ord], T_val],
    fy: Arr[Fin[n_panels], Fin[q_ord], T_val],
    zero: T_val,
    ux_out: Arr[Fin[n_panels], Fin[q_ord], T_val],
    uy_out: Arr[Fin[n_panels], Fin[q_ord], T_val],
):
    """Apply 2D panel-local Stokeslet correction blocks (single-RHS).

    Symmetric component ordering: ``0: xx, 1: xy, 2: yy``.
    """
    for p in ux_out.dom:
        for a in ux_out.dom[p]:
            acc = scratch((2,), dtype=T_val)
            acc[0] = zero
            acc[1] = zero
            for s in pan_nbrs.dom[p]:
                q_pan = pan_nbrs[p, s]
                for b in fx.dom[q_pan]:
                    f0 = fx[q_pan, b]
                    f1 = fy[q_pan, b]
                    g00 = c_sym[p, 0, a, s, b]
                    g01 = c_sym[p, 1, a, s, b]
                    g11 = c_sym[p, 2, a, s, b]
                    acc[0] += g00 * f0 + g01 * f1
                    acc[1] += g01 * f0 + g11 * f1
            ux_out[p, a] = acc[0]
            uy_out[p, a] = acc[1]


@kernel
def local_ball_apply_2d_stokeslet_mrhs_c_kernel(
    c_sym: Arr[Fin[n_panels], Fin[3], Fin[q_ord], Fin[3], Fin[q_ord], T_val],
    pan_nbrs: Arr[Fin[n_panels], Fin[3], Fin[n_panels]],
    fx: Arr[Fin[n_panels], Fin[q_ord], Fin[n_rhs], T_val],
    fy: Arr[Fin[n_panels], Fin[q_ord], Fin[n_rhs], T_val],
    zero: T_val,
    ux_out: Arr[Fin[n_panels], Fin[q_ord], Fin[n_rhs], T_val],
    uy_out: Arr[Fin[n_panels], Fin[q_ord], Fin[n_rhs], T_val],
):
    """Apply 2D panel-local Stokeslet correction blocks (multi-RHS)."""
    for p in ux_out.dom:
        for a in ux_out.dom[p]:
            for r0 in ux_out.dom[p, a]:
                ux_out[p, a, r0] = zero
                uy_out[p, a, r0] = zero
            for s in pan_nbrs.dom[p]:
                q_pan = pan_nbrs[p, s]
                for b in fx.dom[q_pan]:
                    g = scratch((3,), dtype=T_val)
                    g[0] = c_sym[p, 0, a, s, b]
                    g[1] = c_sym[p, 1, a, s, b]
                    g[2] = c_sym[p, 2, a, s, b]
                    for r in ux_out.dom[p, a]:
                        f0 = fx[q_pan, b, r]
                        f1 = fy[q_pan, b, r]
                        ux_out[p, a, r] += g[0] * f0 + g[1] * f1
                        uy_out[p, a, r] += g[1] * f0 + g[2] * f1


# ---------------------------------------------------------------------------
# 2. 3D Local-Ball Duffy / Sinh-Duffy Builder & Apply (Scalar & Stokeslet)
# ---------------------------------------------------------------------------


@kernel
def local_ball_build_3d_sl_c_kernel(
    pan_x: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_y: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_z: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_jac: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_w: Arr[Fin[n_panels], Fin[n_b], T_val],
    quad_t_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_t_nodes: Arr[Fin[n_quads], Fin[n_t], Fin[n_b]],
    quad_s_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_s_perm: Arr[Fin[n_quads], Fin[8]],
    quad_mask: Arr[Fin[n_quads], T_val],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    l_ref: Arr[Fin[n_t], Fin[n_fine], Fin[n_b], T_val],
    w_ref: Arr[Fin[n_t], Fin[n_fine], T_val],
    param: T_val,
    inv_4pi: T_val,
    sub_r2_min: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    c_re_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_b], T_val],
    c_im_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_b], T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Build 3D quadrant single-layer local-ball blocks via Duffy/sinh-Duffy.

    ``kernel_id``: ``0`` = Laplace, ``1`` = Yukawa, ``2`` = Helmholtz.
    """
    for q in c_re_out.dom:
        tp = quad_t_pan[q]
        sp = quad_s_pan[q]
        pid = quad_s_perm[q]
        active = quad_mask[q]
        for a in c_re_out.dom[q]:
            ti = quad_t_nodes[q, a]
            tx = pan_x[tp, ti]
            ty = pan_y[tp, ti]
            tz = pan_z[tp, ti]
            for b0 in c_re_out.dom[q, a]:
                c_re_out[q, a, b0] = zero
                c_im_out[q, a, b0] = zero
            for m in w_ref.dom[a]:
                acc_g = scratch((4,), dtype=T_val)
                for g0 in acc_g.dom:
                    acc_g[g0] = zero
                for b in l_ref.dom[a, m]:
                    bs = d4_perms[pid, b]
                    lv = l_ref[a, m, b]
                    acc_g[0] += lv * pan_x[sp, bs]
                    acc_g[1] += lv * pan_y[sp, bs]
                    acc_g[2] += lv * pan_z[sp, bs]
                    acc_g[3] += lv * pan_jac[sp, bs]
                dx = tx - acc_g[0]
                dy = ty - acc_g[1]
                dz = tz - acc_g[2]
                r2 = dx * dx + dy * dy + dz * dz
                r = sqrt(where(r2 > eps_r2, r2, one))
                wt = where(
                    r2 > eps_r2, active * w_ref[a, m] * acc_g[3] * inv_4pi, zero
                )
                inv_r = wt / r
                kval = scratch((2,), dtype=T_val)
                if kernel_id == 0:
                    kval[0] = inv_r
                    kval[1] = zero
                elif kernel_id == 1:
                    kval[0] = inv_r * exp(-param * r)
                    kval[1] = zero
                else:
                    kval[0] = inv_r * cos(param * r)
                    kval[1] = inv_r * sin(param * r)
                for b2 in c_re_out.dom[q, a]:
                    lv2 = l_ref[a, m, b2]
                    c_re_out[q, a, b2] += kval[0] * lv2
                    if kernel_id == 2:
                        c_im_out[q, a, b2] += kval[1] * lv2
            for b3 in c_re_out.dom[q, a]:
                bs3 = d4_perms[pid, b3]
                dx3 = tx - pan_x[sp, bs3]
                dy3 = ty - pan_y[sp, bs3]
                dz3 = tz - pan_z[sp, bs3]
                r2_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3
                r3 = sqrt(where(r2_3 > sub_r2_min, r2_3, one))
                w3 = where(
                    r2_3 > sub_r2_min, active * pan_w[sp, bs3] * inv_4pi, zero
                )
                ir3 = w3 / r3
                if kernel_id == 0:
                    c_re_out[q, a, b3] -= ir3
                elif kernel_id == 1:
                    c_re_out[q, a, b3] -= ir3 * exp(-param * r3)
                else:
                    c_re_out[q, a, b3] -= ir3 * cos(param * r3)
                    c_im_out[q, a, b3] -= ir3 * sin(param * r3)


@kernel
def local_ball_build_3d_dl_c_kernel(
    pan_x: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_y: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_z: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_nx: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_ny: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_nz: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_jac: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_w: Arr[Fin[n_panels], Fin[n_b], T_val],
    quad_t_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_t_nodes: Arr[Fin[n_quads], Fin[n_t], Fin[n_b]],
    quad_s_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_s_perm: Arr[Fin[n_quads], Fin[8]],
    quad_mask: Arr[Fin[n_quads], T_val],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    l_ref: Arr[Fin[n_t], Fin[n_fine], Fin[n_b], T_val],
    w_ref: Arr[Fin[n_t], Fin[n_fine], T_val],
    param: T_val,
    inv_4pi: T_val,
    sub_r2_min: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    c_re_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_b], T_val],
    c_im_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_b], T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Build 3D quadrant double-layer local-ball blocks via Duffy/sinh-Duffy.

    ``kernel_id``: ``0`` = Laplace, ``1`` = Yukawa, ``2`` = Helmholtz.
    """
    for q in c_re_out.dom:
        tp = quad_t_pan[q]
        sp = quad_s_pan[q]
        pid = quad_s_perm[q]
        active = quad_mask[q]
        for a in c_re_out.dom[q]:
            ti = quad_t_nodes[q, a]
            tx = pan_x[tp, ti]
            ty = pan_y[tp, ti]
            tz = pan_z[tp, ti]
            for b0 in c_re_out.dom[q, a]:
                c_re_out[q, a, b0] = zero
                c_im_out[q, a, b0] = zero
            for m in w_ref.dom[a]:
                acc_g = scratch((7,), dtype=T_val)
                for g0 in acc_g.dom:
                    acc_g[g0] = zero
                for b in l_ref.dom[a, m]:
                    bs = d4_perms[pid, b]
                    lv = l_ref[a, m, b]
                    acc_g[0] += lv * pan_x[sp, bs]
                    acc_g[1] += lv * pan_y[sp, bs]
                    acc_g[2] += lv * pan_z[sp, bs]
                    acc_g[3] += lv * pan_jac[sp, bs]
                    acc_g[4] += lv * pan_nx[sp, bs]
                    acc_g[5] += lv * pan_ny[sp, bs]
                    acc_g[6] += lv * pan_nz[sp, bs]
                dx = tx - acc_g[0]
                dy = ty - acc_g[1]
                dz = tz - acc_g[2]
                r2 = dx * dx + dy * dy + dz * dz
                r = sqrt(where(r2 > eps_r2, r2, one))
                wt = where(
                    r2 > eps_r2, active * w_ref[a, m] * acc_g[3] * inv_4pi, zero
                )
                ndot = dx * acc_g[4] + dy * acc_g[5] + dz * acc_g[6]
                fac = wt * ndot / (r * r * r)
                kval = scratch((2,), dtype=T_val)
                if kernel_id == 0:
                    kval[0] = fac
                    kval[1] = zero
                elif kernel_id == 1:
                    pr = param * r
                    kval[0] = fac * (one + pr) * exp(-pr)
                    kval[1] = zero
                else:
                    pr = param * r
                    c_p = cos(pr)
                    s_p = sin(pr)
                    kval[0] = fac * (c_p + pr * s_p)
                    kval[1] = fac * (s_p - pr * c_p)
                for b2 in c_re_out.dom[q, a]:
                    lv2 = l_ref[a, m, b2]
                    c_re_out[q, a, b2] += kval[0] * lv2
                    if kernel_id == 2:
                        c_im_out[q, a, b2] += kval[1] * lv2
            for b3 in c_re_out.dom[q, a]:
                bs3 = d4_perms[pid, b3]
                dx3 = tx - pan_x[sp, bs3]
                dy3 = ty - pan_y[sp, bs3]
                dz3 = tz - pan_z[sp, bs3]
                r2_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3
                r3 = sqrt(where(r2_3 > sub_r2_min, r2_3, one))
                w3 = where(
                    r2_3 > sub_r2_min, active * pan_w[sp, bs3] * inv_4pi, zero
                )
                nd3 = (
                    dx3 * pan_nx[sp, bs3]
                    + dy3 * pan_ny[sp, bs3]
                    + dz3 * pan_nz[sp, bs3]
                )
                f3 = w3 * nd3 / (r3 * r3 * r3)
                if kernel_id == 0:
                    c_re_out[q, a, b3] -= f3
                elif kernel_id == 1:
                    pr3 = param * r3
                    c_re_out[q, a, b3] -= f3 * (one + pr3) * exp(-pr3)
                else:
                    pr3 = param * r3
                    c3 = cos(pr3)
                    s3 = sin(pr3)
                    c_re_out[q, a, b3] -= f3 * (c3 + pr3 * s3)
                    c_im_out[q, a, b3] -= f3 * (s3 - pr3 * c3)


@kernel
def local_ball_build_3d_stokeslet_c_kernel(
    pan_x: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_y: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_z: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_jac: Arr[Fin[n_panels], Fin[n_b], T_val],
    pan_w: Arr[Fin[n_panels], Fin[n_b], T_val],
    quad_t_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_t_nodes: Arr[Fin[n_quads], Fin[n_t], Fin[n_b]],
    quad_s_pan: Arr[Fin[n_quads], Fin[n_panels]],
    quad_s_perm: Arr[Fin[n_quads], Fin[8]],
    quad_mask: Arr[Fin[n_quads], T_val],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    l_ref: Arr[Fin[n_t], Fin[n_fine], Fin[n_b], T_val],
    w_ref: Arr[Fin[n_t], Fin[n_fine], T_val],
    inv_8pi: T_val,
    sub_r2_min: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    c_sym_out: Arr[Fin[n_quads], Fin[6], Fin[n_t], Fin[n_b], T_val],
):
    """Build 6 symmetric 3D Stokeslet local-ball correction blocks per quadrant.

    Symmetric component ordering: ``0: xx, 1: xy, 2: xz, 3: yy, 4: yz, 5: zz``.
    """
    for q in c_sym_out.dom:
        tp = quad_t_pan[q]
        sp = quad_s_pan[q]
        pid = quad_s_perm[q]
        active = quad_mask[q]
        for a in c_sym_out.dom[q, 0]:
            ti = quad_t_nodes[q, a]
            tx = pan_x[tp, ti]
            ty = pan_y[tp, ti]
            tz = pan_z[tp, ti]
            for c0 in c_sym_out.dom[q]:
                for b0 in c_sym_out.dom[q, c0, a]:
                    c_sym_out[q, c0, a, b0] = zero
            for m in w_ref.dom[a]:
                acc_g = scratch((4,), dtype=T_val)
                for g0 in acc_g.dom:
                    acc_g[g0] = zero
                for b in l_ref.dom[a, m]:
                    bs = d4_perms[pid, b]
                    lv = l_ref[a, m, b]
                    acc_g[0] += lv * pan_x[sp, bs]
                    acc_g[1] += lv * pan_y[sp, bs]
                    acc_g[2] += lv * pan_z[sp, bs]
                    acc_g[3] += lv * pan_jac[sp, bs]
                dx = tx - acc_g[0]
                dy = ty - acc_g[1]
                dz = tz - acc_g[2]
                r2 = dx * dx + dy * dy + dz * dz
                r = sqrt(where(r2 > eps_r2, r2, one))
                wt = where(
                    r2 > eps_r2, active * w_ref[a, m] * acc_g[3] * inv_8pi, zero
                )
                ir = wt / r
                ir3 = ir / (r * r)
                k6 = scratch((6,), dtype=T_val)
                k6[0] = ir + ir3 * dx * dx
                k6[1] = ir3 * dx * dy
                k6[2] = ir3 * dx * dz
                k6[3] = ir + ir3 * dy * dy
                k6[4] = ir3 * dy * dz
                k6[5] = ir + ir3 * dz * dz
                for b2 in c_sym_out.dom[q, 0, a]:
                    lv2 = l_ref[a, m, b2]
                    c_sym_out[q, 0, a, b2] += k6[0] * lv2
                    c_sym_out[q, 1, a, b2] += k6[1] * lv2
                    c_sym_out[q, 2, a, b2] += k6[2] * lv2
                    c_sym_out[q, 3, a, b2] += k6[3] * lv2
                    c_sym_out[q, 4, a, b2] += k6[4] * lv2
                    c_sym_out[q, 5, a, b2] += k6[5] * lv2
            for b3 in c_sym_out.dom[q, 0, a]:
                bs3 = d4_perms[pid, b3]
                dx3 = tx - pan_x[sp, bs3]
                dy3 = ty - pan_y[sp, bs3]
                dz3 = tz - pan_z[sp, bs3]
                r2_3 = dx3 * dx3 + dy3 * dy3 + dz3 * dz3
                r3 = sqrt(where(r2_3 > sub_r2_min, r2_3, one))
                w3 = where(
                    r2_3 > sub_r2_min, active * pan_w[sp, bs3] * inv_8pi, zero
                )
                ir_s = w3 / r3
                ir3_s = ir_s / (r3 * r3)
                c_sym_out[q, 0, a, b3] -= ir_s + ir3_s * dx3 * dx3
                c_sym_out[q, 1, a, b3] -= ir3_s * dx3 * dy3
                c_sym_out[q, 2, a, b3] -= ir3_s * dx3 * dz3
                c_sym_out[q, 3, a, b3] -= ir_s + ir3_s * dy3 * dy3
                c_sym_out[q, 4, a, b3] -= ir3_s * dy3 * dz3
                c_sym_out[q, 5, a, b3] -= ir_s + ir3_s * dz3 * dz3


@kernel
def local_ball_apply_3d_scalar_c_kernel(
    c_blocks: Arr[Fin[n_quads], Fin[4], Fin[n_t], Fin[n_b], T_val],
    quad_s_pans: Arr[Fin[n_quads], Fin[4], Fin[n_panels]],
    quad_s_perms: Arr[Fin[n_quads], Fin[4], Fin[8]],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    sigma: Arr[Fin[n_panels], Fin[n_b], T_val],
    zero: T_val,
    pot_out: Arr[Fin[n_quads], Fin[n_t], T_val],
):
    """Apply 3D quadrant local-ball scalar correction blocks (single-RHS)."""
    for q in pot_out.dom:
        for a in pot_out.dom[q]:
            acc = scratch((1,), dtype=T_val)
            acc[0] = zero
            for s in c_blocks.dom[q]:
                sp = quad_s_pans[q, s]
                pid = quad_s_perms[q, s]
                for b in c_blocks.dom[q, s, a]:
                    bs = d4_perms[pid, b]
                    acc[0] += c_blocks[q, s, a, b] * sigma[sp, bs]
            pot_out[q, a] = acc[0]


@kernel
def local_ball_apply_3d_scalar_mrhs_c_kernel(
    c_blocks: Arr[Fin[n_quads], Fin[4], Fin[n_t], Fin[n_b], T_val],
    quad_s_pans: Arr[Fin[n_quads], Fin[4], Fin[n_panels]],
    quad_s_perms: Arr[Fin[n_quads], Fin[4], Fin[8]],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    sigma: Arr[Fin[n_panels], Fin[n_b], Fin[n_rhs], T_val],
    zero: T_val,
    pot_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_rhs], T_val],
):
    """Apply 3D quadrant local-ball scalar correction blocks (multi-RHS)."""
    for q in pot_out.dom:
        for a in pot_out.dom[q]:
            for r0 in pot_out.dom[q, a]:
                pot_out[q, a, r0] = zero
            for s in c_blocks.dom[q]:
                sp = quad_s_pans[q, s]
                pid = quad_s_perms[q, s]
                for b in c_blocks.dom[q, s, a]:
                    bs = d4_perms[pid, b]
                    cv = scratch((1,), dtype=T_val)
                    cv[0] = c_blocks[q, s, a, b]
                    for r in pot_out.dom[q, a]:
                        pot_out[q, a, r] += cv[0] * sigma[sp, bs, r]


@kernel
def local_ball_apply_3d_stokeslet_c_kernel(
    c_sym: Arr[Fin[n_quads], Fin[4], Fin[6], Fin[n_t], Fin[n_b], T_val],
    quad_s_pans: Arr[Fin[n_quads], Fin[4], Fin[n_panels]],
    quad_s_perms: Arr[Fin[n_quads], Fin[4], Fin[8]],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    fx: Arr[Fin[n_panels], Fin[n_b], T_val],
    fy: Arr[Fin[n_panels], Fin[n_b], T_val],
    fz: Arr[Fin[n_panels], Fin[n_b], T_val],
    zero: T_val,
    ux_out: Arr[Fin[n_quads], Fin[n_t], T_val],
    uy_out: Arr[Fin[n_quads], Fin[n_t], T_val],
    uz_out: Arr[Fin[n_quads], Fin[n_t], T_val],
):
    """Apply 3D quadrant local-ball Stokeslet correction blocks (single-RHS)."""
    for q in ux_out.dom:
        for a in ux_out.dom[q]:
            acc = scratch((3,), dtype=T_val)
            acc[0] = zero
            acc[1] = zero
            acc[2] = zero
            for s in c_sym.dom[q]:
                sp = quad_s_pans[q, s]
                pid = quad_s_perms[q, s]
                for b in c_sym.dom[q, s, 0, a]:
                    bs = d4_perms[pid, b]
                    f0 = fx[sp, bs]
                    f1 = fy[sp, bs]
                    f2 = fz[sp, bs]
                    g00 = c_sym[q, s, 0, a, b]
                    g01 = c_sym[q, s, 1, a, b]
                    g02 = c_sym[q, s, 2, a, b]
                    g11 = c_sym[q, s, 3, a, b]
                    g12 = c_sym[q, s, 4, a, b]
                    g22 = c_sym[q, s, 5, a, b]
                    acc[0] += g00 * f0 + g01 * f1 + g02 * f2
                    acc[1] += g01 * f0 + g11 * f1 + g12 * f2
                    acc[2] += g02 * f0 + g12 * f1 + g22 * f2
            ux_out[q, a] = acc[0]
            uy_out[q, a] = acc[1]
            uz_out[q, a] = acc[2]


@kernel
def local_ball_apply_3d_stokeslet_mrhs_c_kernel(
    c_sym: Arr[Fin[n_quads], Fin[4], Fin[6], Fin[n_t], Fin[n_b], T_val],
    quad_s_pans: Arr[Fin[n_quads], Fin[4], Fin[n_panels]],
    quad_s_perms: Arr[Fin[n_quads], Fin[4], Fin[8]],
    d4_perms: Arr[Fin[8], Fin[n_b], Fin[n_b]],
    fx: Arr[Fin[n_panels], Fin[n_b], Fin[n_rhs], T_val],
    fy: Arr[Fin[n_panels], Fin[n_b], Fin[n_rhs], T_val],
    fz: Arr[Fin[n_panels], Fin[n_b], Fin[n_rhs], T_val],
    zero: T_val,
    ux_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_rhs], T_val],
    uy_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_rhs], T_val],
    uz_out: Arr[Fin[n_quads], Fin[n_t], Fin[n_rhs], T_val],
):
    """Apply 3D quadrant local-ball Stokeslet correction blocks (multi-RHS)."""
    for q in ux_out.dom:
        for a in ux_out.dom[q]:
            for r0 in ux_out.dom[q, a]:
                ux_out[q, a, r0] = zero
                uy_out[q, a, r0] = zero
                uz_out[q, a, r0] = zero
            for s in c_sym.dom[q]:
                sp = quad_s_pans[q, s]
                pid = quad_s_perms[q, s]
                for b in c_sym.dom[q, s, 0, a]:
                    bs = d4_perms[pid, b]
                    g = scratch((6,), dtype=T_val)
                    g[0] = c_sym[q, s, 0, a, b]
                    g[1] = c_sym[q, s, 1, a, b]
                    g[2] = c_sym[q, s, 2, a, b]
                    g[3] = c_sym[q, s, 3, a, b]
                    g[4] = c_sym[q, s, 4, a, b]
                    g[5] = c_sym[q, s, 5, a, b]
                    for r in ux_out.dom[q, a]:
                        f0 = fx[sp, bs, r]
                        f1 = fy[sp, bs, r]
                        f2 = fz[sp, bs, r]
                        ux_out[q, a, r] += g[0] * f0 + g[1] * f1 + g[2] * f2
                        uy_out[q, a, r] += g[1] * f0 + g[3] * f1 + g[4] * f2
                        uz_out[q, a, r] += g[2] * f0 + g[4] * f1 + g[5] * f2
