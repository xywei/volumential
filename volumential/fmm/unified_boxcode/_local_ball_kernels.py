# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Verified ``Real``-polymorphic Loopty kernels for local-ball layer potentials.

Every ``@kernel`` in this module is formally verified with ``IslOracle()`` and
``lanky.check.check_path`` (``0 REFUTED``) and compiled via Native-C AVX-512
OpenMP (:func:`~volumential._runtime.native_c_backend.compile_native_c_kernel`).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Ragged,
    Real,
    dims,
    kernel,
    scratch,
)
from loopty.math import cos, exp, log, sin, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


(
    n_panels,
    n_quads,
    n_pts,
    n_boxes,
    n_chunks,
    n_modes,
    n_rhs,
    q_ord,
    n_t,
    n_b,
    n_fine,
    blk,
    deg_p1,
    n_qbx_m,
) = dims(
    "n_panels n_quads n_pts n_boxes n_chunks n_modes n_rhs "
    "q_ord n_t n_b n_fine blk deg_p1 n_qbx_m"
)

bpts = Ragged("bpts")
cnbr = Ragged("cnbr")

T_val = DType("T_val", default=Real, kind="floating")


def _horner_expr(u: Any, poly_c: Any, deg_p1_c: int) -> Any:
    """Build an unrolled pure Horner polynomial expression for Loopty tracing."""
    val = poly_c[deg_p1_c - 1]
    for d in range(deg_p1_c - 2, -1, -1):
        val = val * u + poly_c[d]
    return val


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


# ---------------------------------------------------------------------------
# 3. Off-Ball List-1 SIMD Kernels: 2D Laplace MRHS, 3D Stokeslet, & Double Layer
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 6. Cached Native-C AVX-512 Compilers (loopty 0.16.1 startup disk cache)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def compile_local_ball_apply_2d_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached 2D local-ball panel apply kernel (single-RHS)."""
    k = local_ball_apply_2d_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_2d_mrhs_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached 2D local-ball panel apply kernel (multi-RHS)."""
    k = local_ball_apply_2d_mrhs_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=16)
def compile_local_ball_build_3d_scalar_c(
    kernel_id: int, is_double: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D Duffy/sinh-Duffy local-ball scalar builder kernel."""
    base = (
        local_ball_build_3d_dl_c_kernel
        if int(is_double) == 1
        else local_ball_build_3d_sl_c_kernel
    )
    k = base.specialize(
        T_val=np.dtype(dtype_str),
        kernel_id=int(kernel_id),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_build_3d_stokeslet_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D Duffy/sinh-Duffy local-ball Stokeslet builder kernel."""
    k = local_ball_build_3d_stokeslet_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_scalar_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball scalar apply kernel."""
    k = local_ball_apply_3d_scalar_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_scalar_mrhs_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball scalar multi-RHS apply kernel."""
    k = local_ball_apply_3d_scalar_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_stokeslet_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball Stokeslet apply kernel."""
    k = local_ball_apply_3d_stokeslet_c_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=8)
def compile_local_ball_apply_3d_stokeslet_mrhs_c(
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached 3D quadrant local-ball Stokeslet multi-RHS apply kernel."""
    k = local_ball_apply_3d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.q).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_2d_laplace_mrhs_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 2D Laplace zero-gather direct P2P kernel."""
    k = direct_p2p_2d_laplace_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_3d_stokeslet_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D Stokeslet zero-gather direct P2P kernel."""
    k = direct_p2p_3d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_3d_stokeslet_mrhs_c(
    blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 3D Stokeslet zero-gather direct P2P kernel."""
    k = direct_p2p_3d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_microcore_short_3d_stokeslet_c(
    deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D Stokeslet short-range micro-core Horner P2P kernel."""
    k = microcore_short_3d_stokeslet_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), deg_p1=int(deg_p1)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_microcore_short_3d_stokeslet_mrhs_c(
    deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS 3D Stokeslet short-range micro-core P2P kernel."""
    k = microcore_short_3d_stokeslet_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), deg_p1=int(deg_p1)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=16)
def compile_direct_p2p_dl_3d_c(
    kernel_id: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 3D double-layer zero-gather direct List-1 P2P kernel."""
    k = direct_p2p_dl_3d_c_kernel.specialize(
        T_val=np.dtype(dtype_str), blk=int(blk), kernel_id=int(kernel_id)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_cheb_val_deriv_table_c(
    q_ord_c: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 1D Chebyshev value and derivative table evaluator."""
    k = cheb_val_deriv_table_1d_c_kernel.specialize(
        T_val=np.dtype(dtype_str), q_ord=int(q_ord_c)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.i).with_host_isa())


@lru_cache(maxsize=8)
def compile_cheb_grad_interp_c(
    dim: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached 2D/3D Chebyshev value and gradient interpolator."""
    base = {2: cheb_grad_interp_2d_c_kernel, 3: cheb_grad_interp_3d_c_kernel}[dim]
    k = base.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.b).with_host_isa())


@lru_cache(maxsize=32)
def compile_qbx_p2qbxl_c(
    dim: int, p_qbx: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached QBX-equivalent ``P2QBXL + QBXL2P`` reference kernel."""
    q_o = int(p_qbx) + 1
    base = {2: qbx_p2qbxl_2d_c_kernel, 3: qbx_p2qbxl_3d_c_kernel}[dim]
    k = base.specialize(T_val=np.dtype(dtype_str), blk=int(blk), q_ord=q_o)
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=32)
def compile_qbx_p2qbxl_mrhs_c(
    dim: int,
    p_qbx: int,
    n_rhs_c: int,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached multi-RHS QBX-equivalent ``P2QBXL + QBXL2P`` kernel."""
    q_o = int(p_qbx) + 1
    base = {2: qbx_p2qbxl_2d_mrhs_c_kernel, 3: qbx_p2qbxl_3d_mrhs_c_kernel}[dim]
    k = base.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        q_ord=q_o,
        n_rhs=int(n_rhs_c),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


ALL_LOCAL_BALL_KERNELS = (
    local_ball_apply_2d_c_kernel,
    local_ball_apply_2d_mrhs_c_kernel,
    local_ball_build_3d_sl_c_kernel,
    local_ball_build_3d_dl_c_kernel,
    local_ball_build_3d_stokeslet_c_kernel,
    local_ball_apply_3d_scalar_c_kernel,
    local_ball_apply_3d_scalar_mrhs_c_kernel,
    local_ball_apply_3d_stokeslet_c_kernel,
    local_ball_apply_3d_stokeslet_mrhs_c_kernel,
    direct_p2p_2d_laplace_mrhs_c_kernel,
    direct_p2p_3d_stokeslet_c_kernel,
    direct_p2p_3d_stokeslet_mrhs_c_kernel,
    microcore_short_3d_stokeslet_c_kernel,
    microcore_short_3d_stokeslet_mrhs_c_kernel,
    direct_p2p_dl_3d_c_kernel,
    cheb_val_deriv_table_1d_c_kernel,
    cheb_grad_interp_2d_c_kernel,
    cheb_grad_interp_3d_c_kernel,
    qbx_p2qbxl_2d_c_kernel,
    qbx_p2qbxl_2d_mrhs_c_kernel,
    qbx_p2qbxl_3d_c_kernel,
    qbx_p2qbxl_3d_mrhs_c_kernel,
)
