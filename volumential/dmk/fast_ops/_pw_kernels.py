# SPDX-License-Identifier: MIT
"""Even/odd real-split symmetric 3D plane-wave Loopty ``@kernel`` definitions."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import imag, real

from volumential.dmk.fast_ops._common import (
    T_cplx,
    T_val,
    n_full,
    n_inner,
    n_nh,
    n_outer,
    n_p,
    n_pe,
    n_po,
    nb,
)


@kernel
def p2pw_sym_ax21_fused_cpu_kernel(
    x: Arr[Fin[nb], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    c_mat_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_mat_t: Arr[Fin[n_po], Fin[n_nh], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    out_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Fused L1-prefolded axis-2 + axis-1 real-split symmetric 3D Proxy2PW (CPU)."""
    for b in x.dom:
        for i0 in x.dom[b]:
            t_re = scratch((n_p, n_nh), like=x)
            t_im = scratch((n_p, n_nh), like=x)
            for i1 in x.dom[b, i0]:
                for k2_z in c_mat_t.dom[0]:
                    t_re[i1, k2_z] = 0.0
                    t_im[i1, k2_z] = 0.0
                for pe in c_mat_t.dom:
                    xe = x[b, i0, i1, pe] + x[b, i0, i1, n_p - 1 - pe]
                    for k2 in c_mat_t.dom[pe]:
                        t_re[i1, k2] += xe * c_mat_t[pe, k2]
                for po in s_mat_t.dom:
                    xo = x[b, i0, i1, po] - x[b, i0, i1, n_p - 1 - po]
                    for k2_i in s_mat_t.dom[po]:
                        t_im[i1, k2_i] += xo * s_mat_t[po, k2_i]
            ev_re = scratch((n_pe, n_nh), like=x)
            ev_im = scratch((n_pe, n_nh), like=x)
            od_re = scratch((n_po, n_nh), like=x)
            od_im = scratch((n_po, n_nh), like=x)
            for pe1 in c_mat_t.dom:
                for k2_e in c_mat_t.dom[pe1]:
                    ev_re[pe1, k2_e] = t_re[pe1, k2_e] + t_re[n_p - 1 - pe1, k2_e]
                    ev_im[pe1, k2_e] = t_im[pe1, k2_e] + t_im[n_p - 1 - pe1, k2_e]
            for po1 in s_mat_t.dom:
                for k2_o in s_mat_t.dom[po1]:
                    od_re[po1, k2_o] = t_re[po1, k2_o] - t_re[n_p - 1 - po1, k2_o]
                    od_im[po1, k2_o] = t_im[po1, k2_o] - t_im[n_p - 1 - po1, k2_o]
            for m in c_mat.dom:
                ce_r = scratch((n_nh,), like=x)
                ce_i = scratch((n_nh,), like=x)
                so_r = scratch((n_nh,), like=x)
                so_i = scratch((n_nh,), like=x)
                for k2_0 in c_mat_t.dom[0]:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for pe2 in c_mat.dom[m]:
                    cm = c_mat[m, pe2]
                    for k2_1 in c_mat_t.dom[0]:
                        ce_r[k2_1] += cm * ev_re[pe2, k2_1]
                        ce_i[k2_1] += cm * ev_im[pe2, k2_1]
                for po2 in s_mat.dom[m]:
                    sm = s_mat[m, po2]
                    for k2_2 in c_mat_t.dom[0]:
                        so_r[k2_2] += sm * od_re[po2, k2_2]
                        so_i[k2_2] += sm * od_im[po2, k2_2]
                for k2_3 in c_mat_t.dom[0]:
                    out_re[b, i0, n_nh - 1 + m, k2_3] = ce_r[k2_3] - so_i[k2_3]
                    out_im[b, i0, n_nh - 1 + m, k2_3] = ce_i[k2_3] + so_r[k2_3]
                    if m > 0:
                        out_re[b, i0, n_nh - 1 - m, k2_3] = ce_r[k2_3] + so_i[k2_3]
                        out_im[b, i0, n_nh - 1 - m, k2_3] = ce_i[k2_3] - so_r[k2_3]


@kernel
def p2pw_sym_ax0_prefold_cpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    in_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_cplx: Arr[Fin[nb], Fin[n_full], Fin[n_full], Fin[n_nh], T_cplx],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """L1-prefolded axis-0 planar -> complex symmetric 3D Proxy2PW (CPU)."""
    for b in in_re.dom:
        for k1 in in_re.dom[b, 0]:
            ev_re = scratch((n_pe, n_nh), like=in_re)
            ev_im = scratch((n_pe, n_nh), like=in_re)
            od_re = scratch((n_po, n_nh), like=in_re)
            od_im = scratch((n_po, n_nh), like=in_re)
            for pe1 in c_mat.dom[0]:
                for k2_e in in_re.dom[b, 0, k1]:
                    ev_re[pe1, k2_e] = (
                        in_re[b, pe1, k1, k2_e] + in_re[b, n_p - 1 - pe1, k1, k2_e]
                    )
                    ev_im[pe1, k2_e] = (
                        in_im[b, pe1, k1, k2_e] + in_im[b, n_p - 1 - pe1, k1, k2_e]
                    )
            for po1 in s_mat.dom[0]:
                for k2_o in in_re.dom[b, 0, k1]:
                    od_re[po1, k2_o] = (
                        in_re[b, po1, k1, k2_o] - in_re[b, n_p - 1 - po1, k1, k2_o]
                    )
                    od_im[po1, k2_o] = (
                        in_im[b, po1, k1, k2_o] - in_im[b, n_p - 1 - po1, k1, k2_o]
                    )
            for m in c_mat.dom:
                ce_r = scratch((n_nh,), like=in_re)
                ce_i = scratch((n_nh,), like=in_re)
                so_r = scratch((n_nh,), like=in_re)
                so_i = scratch((n_nh,), like=in_re)
                for k2_0 in in_re.dom[b, 0, k1]:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for pe in c_mat.dom[m]:
                    cm = c_mat[m, pe]
                    for k2_1 in in_re.dom[b, 0, k1]:
                        ce_r[k2_1] += cm * ev_re[pe, k2_1]
                        ce_i[k2_1] += cm * ev_im[pe, k2_1]
                for po in s_mat.dom[m]:
                    sm = s_mat[m, po]
                    for k2_2 in in_re.dom[b, 0, k1]:
                        so_r[k2_2] += sm * od_re[po, k2_2]
                        so_i[k2_2] += sm * od_im[po, k2_2]
                for k2_3 in in_re.dom[b, 0, k1]:
                    out_cplx[b, n_nh - 1 + m, k1, k2_3] = (
                        ce_r[k2_3] - so_i[k2_3]
                    ) + 1j * (ce_i[k2_3] + so_r[k2_3])
                    if m > 0:
                        out_cplx[b, n_nh - 1 - m, k1, k2_3] = (
                            ce_r[k2_3] + so_i[k2_3]
                        ) + 1j * (ce_i[k2_3] - so_r[k2_3])


@kernel
def pw2p_sym_ax0_prefold_cpu_kernel(
    in_cplx: Arr[Fin[nb], Fin[n_full], Fin[n_full], Fin[n_nh], T_cplx],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    out_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """L1-prefolded axis-0 complex -> planar symmetric 3D PW2Proxy (CPU)."""
    for b in in_cplx.dom:
        for k1 in in_cplx.dom[b, 0]:
            ev_re = scratch((n_nh, n_nh), like=out_re)
            ev_im = scratch((n_nh, n_nh), like=out_re)
            od_re = scratch((n_nh, n_nh), like=out_re)
            od_im = scratch((n_nh, n_nh), like=out_re)
            for m1 in c_inv_t.dom[0]:
                for k2_f in in_cplx.dom[b, 0, k1]:
                    vp = in_cplx[b, n_nh - 1 + m1, k1, k2_f]
                    vm = in_cplx[b, n_nh - 1 - m1, k1, k2_f]
                    ev_re[m1, k2_f] = real(vp) + real(vm)
                    ev_im[m1, k2_f] = imag(vp) + imag(vm)
                    od_re[m1, k2_f] = real(vp) - real(vm)
                    od_im[m1, k2_f] = imag(vp) - imag(vm)
            for pe in c_inv_t.dom:
                ce_r = scratch((n_nh,), like=out_re)
                ce_i = scratch((n_nh,), like=out_re)
                so_r = scratch((n_nh,), like=out_re)
                so_i = scratch((n_nh,), like=out_re)
                for k2_0 in in_cplx.dom[b, 0, k1]:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for m in c_inv_t.dom[pe]:
                    cm = c_inv_t[pe, m]
                    sm = s_inv_t[pe, m]
                    for k2_1 in in_cplx.dom[b, 0, k1]:
                        ce_r[k2_1] += cm * ev_re[m, k2_1]
                        ce_i[k2_1] += cm * ev_im[m, k2_1]
                        so_r[k2_1] += sm * od_re[m, k2_1]
                        so_i[k2_1] += sm * od_im[m, k2_1]
                for k2_2 in in_cplx.dom[b, 0, k1]:
                    out_re[b, pe, k1, k2_2] = ce_r[k2_2] - so_i[k2_2]
                    out_im[b, pe, k1, k2_2] = ce_i[k2_2] + so_r[k2_2]
                    if pe < n_po:
                        out_re[b, n_p - 1 - pe, k1, k2_2] = ce_r[k2_2] + so_i[k2_2]
                        out_im[b, n_p - 1 - pe, k1, k2_2] = ce_i[k2_2] - so_r[k2_2]


@kernel
def pw2p_sym_ax12_fused_cpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    in_im: Arr[Fin[nb], Fin[n_p], Fin[n_full], Fin[n_nh], T_val],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    c_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    out_real: Arr[Fin[nb], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
    accumulate: Const[bool] = False,
):
    """Fused L1-prefolded axis-1 + axis-2 planar -> real 3D PW2Proxy (CPU)."""
    for b in in_re.dom:
        for i0 in in_re.dom[b]:
            ev_re = scratch((n_nh, n_nh), like=in_re)
            ev_im = scratch((n_nh, n_nh), like=in_re)
            od_re = scratch((n_nh, n_nh), like=in_re)
            od_im = scratch((n_nh, n_nh), like=in_re)
            for m1 in c_inv_t.dom[0]:
                for k2_f in c_half.dom:
                    ev_re[m1, k2_f] = (
                        in_re[b, i0, n_nh - 1 + m1, k2_f]
                        + in_re[b, i0, n_nh - 1 - m1, k2_f]
                    )
                    ev_im[m1, k2_f] = (
                        in_im[b, i0, n_nh - 1 + m1, k2_f]
                        + in_im[b, i0, n_nh - 1 - m1, k2_f]
                    )
                    od_re[m1, k2_f] = (
                        in_re[b, i0, n_nh - 1 + m1, k2_f]
                        - in_re[b, i0, n_nh - 1 - m1, k2_f]
                    )
                    od_im[m1, k2_f] = (
                        in_im[b, i0, n_nh - 1 + m1, k2_f]
                        - in_im[b, i0, n_nh - 1 - m1, k2_f]
                    )
            t_re = scratch((n_p, n_nh), like=in_re)
            t_im = scratch((n_p, n_nh), like=in_re)
            for pe1 in c_inv_t.dom:
                ce_r = scratch((n_nh,), like=in_re)
                ce_i = scratch((n_nh,), like=in_re)
                so_r = scratch((n_nh,), like=in_re)
                so_i = scratch((n_nh,), like=in_re)
                for k2_0 in c_half.dom:
                    ce_r[k2_0] = 0.0
                    ce_i[k2_0] = 0.0
                    so_r[k2_0] = 0.0
                    so_i[k2_0] = 0.0
                for m in c_inv_t.dom[pe1]:
                    cm = c_inv_t[pe1, m]
                    sm = s_inv_t[pe1, m]
                    for k2_1 in c_half.dom:
                        ce_r[k2_1] += cm * ev_re[m, k2_1]
                        ce_i[k2_1] += cm * ev_im[m, k2_1]
                        so_r[k2_1] += sm * od_re[m, k2_1]
                        so_i[k2_1] += sm * od_im[m, k2_1]
                for k2_2 in c_half.dom:
                    t_re[pe1, k2_2] = ce_r[k2_2] - so_i[k2_2]
                    t_im[pe1, k2_2] = ce_i[k2_2] + so_r[k2_2]
                    if pe1 < n_po:
                        t_re[n_p - 1 - pe1, k2_2] = ce_r[k2_2] + so_i[k2_2]
                        t_im[n_p - 1 - pe1, k2_2] = ce_i[k2_2] - so_r[k2_2]
            for i1 in out_real.dom[b, i0]:
                ce_2 = scratch((n_pe,), like=in_re)
                so_2 = scratch((n_pe,), like=in_re)
                for pe_z in c_half.dom[0]:
                    ce_2[pe_z] = 0.0
                    so_2[pe_z] = 0.0
                for m2 in c_half.dom:
                    vr = t_re[i1, m2]
                    vi = t_im[i1, m2]
                    for pe2 in c_half.dom[m2]:
                        ce_2[pe2] += vr * c_half[m2, pe2]
                        so_2[pe2] += vi * s_half[m2, pe2]
                for pe_w in c_half.dom[0]:
                    if accumulate:
                        out_real[b, i0, i1, pe_w] += ce_2[pe_w] + so_2[pe_w]
                    else:
                        out_real[b, i0, i1, pe_w] = ce_2[pe_w] + so_2[pe_w]
                    if pe_w < n_po:
                        if accumulate:
                            out_real[b, i0, i1, n_p - 1 - pe_w] += (
                                ce_2[pe_w] - so_2[pe_w]
                            )
                        else:
                            out_real[b, i0, i1, n_p - 1 - pe_w] = (
                                ce_2[pe_w] - so_2[pe_w]
                            )


# --- GPU coalesced 3-stage symmetric real-split kernels ---


@kernel
def p2pw_sym_real_half_kernel(
    x: Arr[Fin[nb], Fin[n_outer], Fin[n_p], T_val],
    c_mat_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_mat_t: Arr[Fin[n_po], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
):
    """Coalesced real -> planar halfspace 1D transform (GPU & fallback CPU)."""
    for b in out_re.dom:
        for o in out_re.dom[b]:
            for m in out_re.dom[b, o]:
                out_re[b, o, m] = reduce_sum(
                    c_mat_t[pe, m] * (x[b, o, pe] + x[b, o, n_p - 1 - pe])
                    for pe in c_mat_t.dom
                )
                out_im[b, o, m] = reduce_sum(
                    s_mat_t[po, m] * (x[b, o, po] - x[b, o, n_p - 1 - po])
                    for po in s_mat_t.dom
                )


@kernel
def p2pw_sym_planar_full_gpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced planar full-spectrum 1D symmetric Proxy2PW (GPU)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for m in c_mat.dom:
                for r in in_re.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_re[b, o, pe, r] + in_re[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_im[b, o, pe, r] + in_im[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_re[b, o, po, r] - in_re[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_im[b, o, po, r] - in_im[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    out_re[b, o, n_nh - 1 + m, r] = ce_r - so_i
                    out_im[b, o, n_nh - 1 + m, r] = ce_i + so_r
                    if m > 0:
                        out_re[b, o, n_nh - 1 - m, r] = ce_r + so_i
                        out_im[b, o, n_nh - 1 - m, r] = ce_i - so_r


@kernel
def p2pw_sym_planar_to_cplx_gpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    c_mat: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_mat: Arr[Fin[n_nh], Fin[n_po], T_val],
    out_cplx: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_cplx],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced final-axis planar -> complex symmetric Proxy2PW (GPU)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for m in c_mat.dom:
                for r in in_re.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_re[b, o, pe, r] + in_re[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_mat[m, pe]
                            * (in_im[b, o, pe, r] + in_im[b, o, n_p - 1 - pe, r])
                            for pe in c_mat.dom[m]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_re[b, o, po, r] - in_re[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_mat[m, po]
                            * (in_im[b, o, po, r] - in_im[b, o, n_p - 1 - po, r])
                            for po in s_mat.dom[m]
                        )
                    )
                    out_cplx[b, o, n_nh - 1 + m, r] = (ce_r - so_i) + 1j * (
                        ce_i + so_r
                    )
                    if m > 0:
                        out_cplx[b, o, n_nh - 1 - m, r] = (ce_r + so_i) + 1j * (
                            ce_i - so_r
                        )


@kernel
def pw2p_sym_cplx_to_planar_gpu_kernel(
    in_cplx: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_cplx],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced first-axis complex -> planar symmetric PW2Proxy (GPU)."""
    for b in in_cplx.dom:
        for o in in_cplx.dom[b]:
            for pe in c_inv_t.dom:
                for r in in_cplx.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                real(in_cplx[b, o, n_nh - 1 + m, r])
                                + real(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                imag(in_cplx[b, o, n_nh - 1 + m, r])
                                + imag(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                real(in_cplx[b, o, n_nh - 1 + m, r])
                                - real(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                imag(in_cplx[b, o, n_nh - 1 + m, r])
                                - imag(in_cplx[b, o, n_nh - 1 - m, r])
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    out_re[b, o, pe, r] = ce_r - so_i
                    out_im[b, o, pe, r] = ce_i + so_r
                    if pe < n_po:
                        out_re[b, o, n_p - 1 - pe, r] = ce_r + so_i
                        out_im[b, o, n_p - 1 - pe, r] = ce_i - so_r


@kernel
def pw2p_sym_planar_full_gpu_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_full], Fin[n_inner], T_val],
    c_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    s_inv_t: Arr[Fin[n_pe], Fin[n_nh], T_val],
    out_re: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    out_im: Arr[Fin[nb], Fin[n_outer], Fin[n_p], Fin[n_inner], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    n_nh: Const[int] = 10,
    n_full: Const[int] = 19,
):
    """Coalesced mid-axis planar full-spectrum symmetric PW2Proxy (GPU)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for pe in c_inv_t.dom:
                for r in in_re.dom[b, o, 0]:
                    ce_r = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                in_re[b, o, n_nh - 1 + m, r]
                                + in_re[b, o, n_nh - 1 - m, r]
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    ce_i = let(
                        reduce_sum(
                            c_inv_t[pe, m]
                            * (
                                in_im[b, o, n_nh - 1 + m, r]
                                + in_im[b, o, n_nh - 1 - m, r]
                            )
                            for m in c_inv_t.dom[pe]
                        )
                    )
                    so_r = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                in_re[b, o, n_nh - 1 + m, r]
                                - in_re[b, o, n_nh - 1 - m, r]
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    so_i = let(
                        reduce_sum(
                            s_inv_t[pe, m]
                            * (
                                in_im[b, o, n_nh - 1 + m, r]
                                - in_im[b, o, n_nh - 1 - m, r]
                            )
                            for m in s_inv_t.dom[pe]
                        )
                    )
                    out_re[b, o, pe, r] = ce_r - so_i
                    out_im[b, o, pe, r] = ce_i + so_r
                    if pe < n_po:
                        out_re[b, o, n_p - 1 - pe, r] = ce_r + so_i
                        out_im[b, o, n_p - 1 - pe, r] = ce_i - so_r


@kernel
def pw2p_sym_half_real_kernel(
    in_re: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    in_im: Arr[Fin[nb], Fin[n_outer], Fin[n_nh], T_val],
    c_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    s_half: Arr[Fin[n_nh], Fin[n_pe], T_val],
    out_real: Arr[Fin[nb], Fin[n_outer], Fin[n_p], T_val],
    *,
    n_p: Const[int] = 12,
    n_pe: Const[int] = 6,
    n_po: Const[int] = 6,
    accumulate: Const[bool] = False,
):
    """Coalesced final-axis halfspace planar -> real PW2Proxy (GPU & fallback)."""
    for b in in_re.dom:
        for o in in_re.dom[b]:
            for pe in c_half.dom[0]:
                ce = let(
                    reduce_sum(c_half[m, pe] * in_re[b, o, m] for m in c_half.dom)
                )
                so = let(
                    reduce_sum(s_half[m, pe] * in_im[b, o, m] for m in s_half.dom)
                )
                if accumulate:
                    out_real[b, o, pe] += ce + so
                    if pe < n_po:
                        out_real[b, o, n_p - 1 - pe] += ce - so
                else:
                    out_real[b, o, pe] = ce + so
                    if pe < n_po:
                        out_real[b, o, n_p - 1 - pe] = ce - so
