# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""2D Laplace, Cauchy, and Bessel (Yukawa/Helmholtz) far-field Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Const, Distinct, Fin, kernel, let, scratch
from loopty.math import log, where

from volumential.fmm._classical_kernels._dims import (
    _l2_nbr_cl,
    _leaf_pts_cl,
    _n_act_t_cl,
    _n_bx_cl,
    _n_lv_cl,
    _n_m_cl,
    _n_ord1_cl,
    _n_slot_cl,
    _n_src_cl,
    _n_tgt_cl,
    _nd_cl,
    _T_cl,
)


@kernel
def fmm2d_lap_p2m_kernel(
    cx: Arr[Fin[_n_lv_cl], _T_cl], cy: Arr[Fin[_n_lv_cl], _T_cl], inv_r: Arr[Fin[_n_lv_cl], _T_cl],
    sx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl], sy: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],
    q_idx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, Fin[_n_src_cl]],
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl], inv_k: Arr[Fin[_n_ord1_cl], _T_cl],
    mp_r: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], mp_i: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = True,
):
    """2D Laplace P2M multipole expansion over adaptive leaf boxes."""
    for li in cx.dom:
        cbx, cby, ir = let(cx[li]), let(cy[li]), let(inv_r[li])
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wr, wi = let((sx[li, p_i] - cbx) * ir), let((sy[li, p_i] - cby) * ir)
            wp_r, wp_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl), scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for k in inv_k.dom:
                if k == 0:
                    wp_r[k], wp_i[k] = 1.0, 0.0
                else:
                    wp_r[k] = wp_r[k - 1] * wr - wp_i[k - 1] * wi
                    wp_i[k] = wp_r[k - 1] * wi + wp_i[k - 1] * wr
            for d in src_den.dom:
                qj = let(src_den[d, 0, src_i]) if has_chg else 0.0
                dxj = let(src_den[d, 1, src_i] * ir) if has_dip else 0.0
                dyj = let(src_den[d, 2, src_i] * ir) if has_dip else 0.0
                for k in inv_k.dom:
                    if k == 0:
                        if has_chg:
                            mp_r[li, d, k] += qj
                    else:
                        if has_chg:
                            mp_r[li, d, k] += (-qj * inv_k[k]) * wp_r[k]
                            mp_i[li, d, k] += (-qj * inv_k[k]) * wp_i[k]
                        if has_dip:
                            mp_r[li, d, k] -= dxj * wp_r[k - 1] - dyj * wp_i[k - 1]
                            mp_i[li, d, k] -= dxj * wp_i[k - 1] + dyj * wp_r[k - 1]


@kernel
def fmm2d_cauchy_p2m_kernel(
    cx: Arr[Fin[_n_lv_cl], _T_cl], cy: Arr[Fin[_n_lv_cl], _T_cl], inv_r: Arr[Fin[_n_lv_cl], _T_cl],
    sx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl], sy: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],
    q_idx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, Fin[_n_src_cl]],
    den_r: Arr[Fin[_nd_cl], Fin[2], Fin[_n_src_cl], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[2], Fin[_n_src_cl], _T_cl],
    km1_val: Arr[Fin[_n_ord1_cl], _T_cl],
    mp_r: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], mp_i: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
):
    """2D holomorphic Cauchy P2M over adaptive leaf boxes."""
    for li in cx.dom:
        cbx, cby, ir = let(cx[li]), let(cy[li]), let(inv_r[li])
        ir2 = let(ir * ir)
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wr, wi = let((sx[li, p_i] - cbx) * ir), let((sy[li, p_i] - cby) * ir)
            wp_r, wp_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl), scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for k in km1_val.dom:
                if k == 0:
                    wp_r[k], wp_i[k] = 1.0, 0.0
                else:
                    wp_r[k] = wp_r[k - 1] * wr - wp_i[k - 1] * wi
                    wp_i[k] = wp_r[k - 1] * wi + wp_i[k - 1] * wr
            for d in den_r.dom:
                ajr, aji = let(den_r[d, 0, src_i] * ir), let(den_i[d, 0, src_i] * ir)
                bjr, bji = let(den_r[d, 1, src_i] * ir2), let(den_i[d, 1, src_i] * ir2)
                for k in km1_val.dom:
                    if k >= 1:
                        mp_r[li, d, k] += ajr * wp_r[k - 1] - aji * wp_i[k - 1]
                        mp_i[li, d, k] += ajr * wp_i[k - 1] + aji * wp_r[k - 1]
                    if k >= 2:
                        mp_r[li, d, k] += km1_val[k] * (bjr * wp_r[k - 2] - bji * wp_i[k - 2])
                        mp_i[li, d, k] += km1_val[k] * (bjr * wp_i[k - 2] + bji * wp_r[k - 2])


@kernel
def fmm2d_lap_m2m_kernel(
    child_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], child_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    zpow_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl], zpow_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],
    rpow: Arr[Fin[_n_ord1_cl], _T_cl], inv_k: Arr[Fin[_n_ord1_cl], _T_cl],
    binom: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    *, is_cauchy: Const[bool] = False,
):
    """2D Laplace / Cauchy M2M binomial shift contraction (dense LIR-AOT)."""
    for b in child_r.dom:
        for d in child_r.dom[0]:
            if not is_cauchy:
                for k0 in rpow.dom:
                    if k0 == 0:
                        out_r[b, d, k0] += child_r[b, d, k0]
            for k in rpow.dom:
                if k >= 1:
                    acc_r, acc_i = scratch((Fin[1],), dtype=_T_cl), scratch((Fin[1],), dtype=_T_cl)
                    c0 = 0.0 if is_cauchy else child_r[b, d, 0]
                    acc_r[0], acc_i[0] = -(c0 * inv_k[k]) * zpow_r[b, k], -(c0 * inv_k[k]) * zpow_i[b, k]
                    for m in rpow.dom:
                        if m >= 1 and m <= k:
                            cf = binom[k - 1, m - 1] * rpow[m]
                            sr, si = child_r[b, d, m] * cf, child_i[b, d, m] * cf
                            acc_r[0] += sr * zpow_r[b, k - m] - si * zpow_i[b, k - m]
                            acc_i[0] += sr * zpow_i[b, k - m] + si * zpow_r[b, k - m]
                    out_r[b, d, k] += acc_r[0]
                    out_i[b, d, k] += acc_i[0]


@kernel
def fmm2d_lap_m2l_ragged_kernel(
    cx: Arr[Fin[_n_bx_cl], _T_cl], cy: Arr[Fin[_n_bx_cl], _T_cl], rb: Arr[Fin[_n_bx_cl], _T_cl],
    list2_src: Arr[Fin[_n_bx_cl], _l2_nbr_cl, Fin[_n_bx_cl]],
    mp_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], mp_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl], alt_sgn: Arr[Fin[_n_ord1_cl], _T_cl],
    binom_m2l: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    *, is_cauchy: Const[bool] = False,
):
    """Ragged box-parallel 2D Laplace / Cauchy List-2 M2L (zero pair temporaries)."""
    for b in list2_src.dom:
        tx_b, ty_b, r_t = let(cx[b]), let(cy[b]), let(rb[b])
        for k_idx in list2_src.dom[b]:
            sb = let(list2_src[b, k_idx])
            dzr, dzi = let(tx_b - cx[sb]), let(ty_b - cy[sb])
            d2 = let(dzr * dzr + dzi * dzi)
            sd2 = let(where(d2 > 0.0, d2, 1.0))
            inv_d2 = let(where(d2 > 0.0, 1.0, 0.0) / sd2)
            ur, ui, lr0 = let(r_t * dzr * inv_d2), let(-r_t * dzi * inv_d2), let(0.5 * log(sd2))
            up_r, up_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl), scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for m0 in inv_k.dom:
                if m0 == 0:
                    up_r[m0], up_i[m0] = 1.0, 0.0
                else:
                    up_r[m0] = up_r[m0 - 1] * ur - up_i[m0 - 1] * ui
                    up_i[m0] = up_r[m0 - 1] * ui + up_i[m0 - 1] * ur
            for d in mp_r.dom[0]:
                amu_r, amu_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl), scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
                b0 = scratch((Fin[2],), dtype=_T_cl)
                b0[0], b0[1] = 0.0, 0.0
                for m in inv_k.dom:
                    if m == 0:
                        amu_r[m], amu_i[m] = 0.0, 0.0
                        b0[0] += (0.0 if is_cauchy else mp_r[sb, d, m]) * lr0
                    else:
                        amu_r[m] = mp_r[sb, d, m] * up_r[m] - mp_i[sb, d, m] * up_i[m]
                        amu_i[m] = mp_r[sb, d, m] * up_i[m] + mp_i[sb, d, m] * up_r[m]
                        b0[0] += amu_r[m]
                        b0[1] += amu_i[m]
                for ell in inv_k.dom:
                    if ell == 0:
                        loc_r[b, d, ell] += b0[0]
                        loc_i[b, d, ell] += b0[1]
                    else:
                        s_acc = scratch((Fin[2],), dtype=_T_cl)
                        s_acc[0], s_acc[1] = 0.0, 0.0
                        for m in inv_k.dom:
                            if m >= 1:
                                s_acc[0] += binom_m2l[m, ell] * amu_r[m]
                                s_acc[1] += binom_m2l[m, ell] * amu_i[m]
                        c0 = 0.0 if is_cauchy else mp_r[sb, d, 0]
                        tr = c0 * (-alt_sgn[ell] * inv_k[ell]) + alt_sgn[ell] * s_acc[0]
                        ti = alt_sgn[ell] * s_acc[1]
                        loc_r[b, d, ell] += tr * up_r[ell] - ti * up_i[ell]
                        loc_i[b, d, ell] += tr * up_i[ell] + ti * up_r[ell]


@kernel
def fmm2d_lap_l2l_kernel(
    par_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], par_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    ep_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl], ep_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],
    rpow: Arr[Fin[_n_ord1_cl], _T_cl], binom: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
):
    """2D Laplace / Cauchy L2L binomial shift contraction (dense LIR-AOT)."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for ell in rpow.dom:
                acc = scratch((Fin[2],), dtype=_T_cl)
                acc[0], acc[1] = 0.0, 0.0
                for k in rpow.dom:
                    if k >= ell:
                        acc[0] += binom[k, ell] * (par_r[b, d, k] * ep_r[b, k - ell] - par_i[b, d, k] * ep_i[b, k - ell])
                        acc[1] += binom[k, ell] * (par_r[b, d, k] * ep_i[b, k - ell] + par_i[b, d, k] * ep_r[b, k - ell])
                out_r[b, d, ell] += rpow[ell] * acc[0]
                out_i[b, d, ell] += rpow[ell] * acc[1]


@kernel
def fmm2d_lap_l2p_indexed_kernel(
    wr: Arr[Fin[_n_tgt_cl], _T_cl], wi: Arr[Fin[_n_tgt_cl], _T_cl], inv_rb: Arr[Fin[_n_tgt_cl], _T_cl],
    tgt_box: Arr[Fin[_n_tgt_cl], Fin[_n_bx_cl]],
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl], loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],
    k_val: Arr[Fin[_n_ord1_cl], _T_cl], k2_val: Arr[Fin[_n_ord1_cl], _T_cl],
    scale: _T_cl, out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tgt_cl], _T_cl],
):
    """Zero-copy indexed 2D Laplace / Cauchy L2P Horner evaluation."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        wri, wii, ir = let(wr[i]), let(wi[i]), let(inv_rb[i])
        ir2 = let(ir * ir)
        for d in out.dom:
            st = scratch((Fin[7],), dtype=_T_cl)
            for c0 in Fin.loop(7):
                st[c0] = 0.0
            for step in k_val.dom:
                ell = _n_ord1_cl - 1 - step
                lr, li_v = let(loc_r[b, d, ell]), let(loc_i[b, d, ell])
                st[6] = st[0]
                st[0] = st[6] * wri - st[1] * wii + lr
                st[1] = st[6] * wii + st[1] * wri + li_v
                if ell >= 1:
                    st[6] = st[2]
                    st[2] = st[6] * wri - st[3] * wii + k_val[ell] * lr
                    st[3] = st[6] * wii + st[3] * wri + k_val[ell] * li_v
                if ell >= 2:
                    st[6] = st[4]
                    st[4] = st[6] * wri - st[5] * wii + k2_val[ell] * lr
                    st[5] = st[6] * wii + st[5] * wri + k2_val[ell] * li_v
            out[d, 0, i] += scale * st[0]
            out[d, 1, i] += scale * st[1]
            out[d, 2, i] += scale * ir * st[2]
            out[d, 3, i] += scale * ir * st[3]
            out[d, 4, i] += scale * ir2 * st[4]
            out[d, 5, i] += scale * ir2 * st[5]


@kernel
def fmm2d_bessel_matvec_kernel(
    tr_r: Arr[Fin[_n_bx_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl], tr_i: Arr[Fin[_n_bx_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl],
    in_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl], in_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl], out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],
):
    """2D Bessel (Yukawa/Helmholtz) complex dense M2M/L2L translation matvec."""
    for b in tr_r.dom:
        for d in in_r.dom[0]:
            for row in tr_r.dom[0]:
                acc = scratch((Fin[2],), dtype=_T_cl)
                acc[0], acc[1] = 0.0, 0.0
                for col in tr_r.dom[0][0]:
                    acc[0] += tr_r[b, row, col] * in_r[b, d, col] - tr_i[b, row, col] * in_i[b, d, col]
                    acc[1] += tr_r[b, row, col] * in_i[b, d, col] + tr_i[b, row, col] * in_r[b, d, col]
                out_r[b, d, row] += acc[0]
                out_i[b, d, row] += acc[1]


@kernel
def fmm2d_bessel_m2l_ragged_kernel(
    tgt_boxes: Arr[Fin[_n_act_t_cl], Distinct[Fin[_n_bx_cl]]],
    nbr_src: Arr[Fin[_n_act_t_cl], _l2_nbr_cl, Fin[_n_bx_cl]],
    nbr_slot: Arr[Fin[_n_act_t_cl], _l2_nbr_cl, Fin[_n_slot_cl]],
    m2l_r: Arr[Fin[_n_slot_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl], m2l_i: Arr[Fin[_n_slot_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl],
    mp_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl], mp_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl], loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],
):
    """Box-parallel ragged 2D Bessel List-2 M2L over 49-slot level tables."""
    for ti in tgt_boxes.dom:
        b = let(tgt_boxes[ti])
        for ki in nbr_src.dom[ti]:
            sb, sl = let(nbr_src[ti, ki]), let(nbr_slot[ti, ki])
            for d in mp_r.dom[0]:
                for row in m2l_r.dom[0]:
                    acc = scratch((Fin[2],), dtype=_T_cl)
                    acc[0], acc[1] = 0.0, 0.0
                    for col in m2l_r.dom[0][0]:
                        acc[0] += m2l_r[sl, row, col] * mp_r[sb, d, col] - m2l_i[sl, row, col] * mp_i[sb, d, col]
                        acc[1] += m2l_r[sl, row, col] * mp_i[sb, d, col] + m2l_i[sl, row, col] * mp_r[sb, d, col]
                    loc_r[b, d, row] += acc[0]
                    loc_i[b, d, row] += acc[1]
