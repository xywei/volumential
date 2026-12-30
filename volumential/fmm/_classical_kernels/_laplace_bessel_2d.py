# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""2D Laplace, Cauchy, and Bessel Loopty P2P and far-field kernels."""

from __future__ import annotations

from loopty import (
    Arr,
    Const,
    Fin,
    kernel,
    let,
    scratch,
)
from loopty.math import log, where

from volumential.fmm._classical_kernels._dims import (
    _W,
    _l1_nbr_cl,
    _l2_nbr_cl,
    _leaf_pts_cl,
    _n_bx_cl,
    _n_lv_cl,
    _n_m_cl,
    _n_ord1_cl,
    _n_src_cl,
    _n_st_cl,
    _n_tgt_cl,
    _n_tt_cl,
    _nd_cl,
    _T_cl,
)


@kernel
def direct_2d_laplace_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """SIMD-tiled 2D Laplace direct P2P with packed ``(q, dpx, dpy)`` and Hessian."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            r2_b = scratch((Fin[_W],), dtype=_T_cl)
            ir2_b = scratch((Fin[_W],), dtype=_T_cl)
            a2_b = scratch((Fin[_W],), dtype=_T_cl)
            al_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(6):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    dx_b[i] = tx[ta, i] - sx[j]
                    dy_b[i] = ty[ta, i] - sy[j]
                    r2_b[i] = dx_b[i] * dx_b[i] + dy_b[i] * dy_b[i]
                    ir2_b[i] = where(r2_b[i] > 0.0, 1.0, 0.0) / where(
                        r2_b[i] > 0.0, r2_b[i], 1.0
                    )
                    a2_b[i] = -2.0 * ir2_b[i] * ir2_b[i]
                    if has_chg:
                        qj = src_den[d, 0, j]
                        acc[0, i] += (
                            qj
                            * 0.5
                            * where(r2_b[i] > 0.0, 1.0, 0.0)
                            * log(where(r2_b[i] > 0.0, r2_b[i], 1.0))
                        )
                        if pg >= 2:
                            acc[1, i] += qj * ir2_b[i] * dx_b[i]
                            acc[2, i] += qj * ir2_b[i] * dy_b[i]
                        if pg == 3:
                            acc[3, i] += qj * (ir2_b[i] + a2_b[i] * dx_b[i] * dx_b[i])
                            acc[4, i] += qj * (a2_b[i] * dx_b[i] * dy_b[i])
                            acc[5, i] += qj * (ir2_b[i] + a2_b[i] * dy_b[i] * dy_b[i])
                    if has_dip:
                        px = src_den[d, 1, j]
                        py = src_den[d, 2, j]
                        al_b[i] = px * dx_b[i] + py * dy_b[i]
                        acc[0, i] -= ir2_b[i] * al_b[i]
                        if pg >= 2:
                            acc[1, i] -= ir2_b[i] * px + a2_b[i] * al_b[i] * dx_b[i]
                            acc[2, i] -= ir2_b[i] * py + a2_b[i] * al_b[i] * dy_b[i]
                        if pg == 3:
                            a3 = 8.0 * ir2_b[i] * ir2_b[i] * ir2_b[i]
                            acc[3, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * px * dx_b[i])
                                + a3 * al_b[i] * dx_b[i] * dx_b[i]
                            )
                            acc[4, i] -= (
                                a2_b[i] * (px * dy_b[i] + py * dx_b[i])
                                + a3 * al_b[i] * dx_b[i] * dy_b[i]
                            )
                            acc[5, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * py * dy_b[i])
                                + a3 * al_b[i] * dy_b[i] * dy_b[i]
                            )
            for c1 in Fin.loop(6):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


@kernel
def list1_p2p_2d_laplace_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 2D Laplace with Hessian."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            for c0 in Fin.loop(6):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px = let(src_den[d, 1, tb, j]) if has_dip else 0.0
                    py = let(src_den[d, 2, tb, j]) if has_dip else 0.0
                    for i in Fin.loop(_W):
                        dx = let(tx[ta, i] - xj)
                        dy = let(ty[ta, i] - yj)
                        r2 = let(dx * dx + dy * dy)
                        mask = let(where(r2 > 0.0, 1.0, 0.0))
                        sr2 = let(where(r2 > 0.0, r2, 1.0))
                        ir2 = let(mask / sr2)
                        a2 = let(-2.0 * ir2 * ir2)
                        if has_chg:
                            acc[0, i] += qj * (0.5 * mask * log(sr2))
                            if pg >= 2:
                                acc[1, i] += qj * ir2 * dx
                                acc[2, i] += qj * ir2 * dy
                            if pg == 3:
                                acc[3, i] += qj * (ir2 + a2 * dx * dx)
                                acc[4, i] += qj * (a2 * dx * dy)
                                acc[5, i] += qj * (ir2 + a2 * dy * dy)
                        if has_dip:
                            al = let(px * dx + py * dy)
                            acc[0, i] -= ir2 * al
                            if pg >= 2:
                                acc[1, i] -= ir2 * px + a2 * al * dx
                                acc[2, i] -= ir2 * py + a2 * al * dy
                            if pg == 3:
                                a3 = let(8.0 * ir2 * ir2 * ir2)
                                acc[3, i] -= (
                                    a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx
                                )
                                acc[4, i] -= (
                                    a2 * (px * dy + py * dx) + a3 * al * dx * dy
                                )
                                acc[5, i] -= (
                                    a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy
                                )
            for c1 in Fin.loop(6):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


@kernel
def fmm2d_lap_p2m_kernel(
    cx: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    cy: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    inv_r: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    q_idx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, Fin[_n_src_cl]],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_r: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = True,  # pyright: ignore
):
    """2D Laplace P2M multipole expansion over adaptive leaf boxes."""
    for li in cx.dom:
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wr = let((sx[li, p_i] - cbx) * ir)
            wi = let((sy[li, p_i] - cby) * ir)
            wp_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            wp_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for k in inv_k.dom:
                if k == 0:
                    wp_r[k] = 1.0
                    wp_i[k] = 0.0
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
    cx: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    cy: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    inv_r: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    q_idx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, Fin[_n_src_cl]],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[2], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[2], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    km1_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_r: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
):
    """2D holomorphic Cauchy P2M over adaptive leaf boxes (``1/(z-z_j)`` & ``1/(z-z_j)^2``)."""
    for li in cx.dom:
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        ir2 = let(ir * ir)
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wr = let((sx[li, p_i] - cbx) * ir)
            wi = let((sy[li, p_i] - cby) * ir)
            wp_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            wp_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for k in km1_val.dom:
                if k == 0:
                    wp_r[k] = 1.0
                    wp_i[k] = 0.0
                else:
                    wp_r[k] = wp_r[k - 1] * wr - wp_i[k - 1] * wi
                    wp_i[k] = wp_r[k - 1] * wi + wp_i[k - 1] * wr
            for d in den_r.dom:
                ajr = let(den_r[d, 0, src_i] * ir)
                aji = let(den_i[d, 0, src_i] * ir)
                bjr = let(den_r[d, 1, src_i] * ir2)
                bji = let(den_i[d, 1, src_i] * ir2)
                for k in km1_val.dom:
                    if k >= 1:
                        mp_r[li, d, k] += ajr * wp_r[k - 1] - aji * wp_i[k - 1]
                        mp_i[li, d, k] += ajr * wp_i[k - 1] + aji * wp_r[k - 1]
                    if k >= 2:
                        mp_r[li, d, k] += km1_val[k] * (
                            bjr * wp_r[k - 2] - bji * wp_i[k - 2]
                        )
                        mp_i[li, d, k] += km1_val[k] * (
                            bjr * wp_i[k - 2] + bji * wp_r[k - 2]
                        )


@kernel
def fmm2d_lap_m2m_kernel(
    child_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    child_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    zpow_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    zpow_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    rpow: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    is_cauchy: Const[bool] = False,  # pyright: ignore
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
                    acc_r = scratch((Fin[1],), dtype=_T_cl)
                    acc_i = scratch((Fin[1],), dtype=_T_cl)
                    c0 = 0.0 if is_cauchy else child_r[b, d, 0]
                    acc_r[0] = -(c0 * inv_k[k]) * zpow_r[b, k]
                    acc_i[0] = -(c0 * inv_k[k]) * zpow_i[b, k]
                    for m in rpow.dom:
                        if m >= 1 and m <= k:
                            cf = binom[k - 1, m - 1] * rpow[m]
                            sr = child_r[b, d, m] * cf
                            si = child_i[b, d, m] * cf
                            acc_r[0] += sr * zpow_r[b, k - m] - si * zpow_i[b, k - m]
                            acc_i[0] += sr * zpow_i[b, k - m] + si * zpow_r[b, k - m]
                    out_r[b, d, k] += acc_r[0]
                    out_i[b, d, k] += acc_i[0]


@kernel
def fmm2d_lap_m2l_kernel(
    mp_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    up_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    up_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    log_r0: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    alt_sgn: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom_m2l: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    is_cauchy: Const[bool] = False,  # pyright: ignore
):
    """2D Laplace / Cauchy M2L binomial contraction over pair batch (dense AOT)."""
    for b in mp_r.dom:
        for d in mp_r.dom[0]:
            amu_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            amu_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            b0_r = scratch((Fin[1],), dtype=_T_cl)
            b0_i = scratch((Fin[1],), dtype=_T_cl)
            b0_r[0] = 0.0
            b0_i[0] = 0.0
            for m0 in inv_k.dom:
                if m0 == 0:
                    amu_r[m0] = 0.0
                    amu_i[m0] = 0.0
                    c0_init = 0.0 if is_cauchy else mp_r[b, d, m0]
                    b0_r[0] += c0_init * log_r0[b]
            for m in inv_k.dom:
                if m >= 1:
                    amu_r[m] = (
                        mp_r[b, d, m] * up_r[b, m] - mp_i[b, d, m] * up_i[b, m]
                    )
                    amu_i[m] = (
                        mp_r[b, d, m] * up_i[b, m] + mp_i[b, d, m] * up_r[b, m]
                    )
                    b0_r[0] += amu_r[m]
                    b0_i[0] += amu_i[m]
            for ell0 in inv_k.dom:
                if ell0 == 0:
                    loc_r[b, d, ell0] += b0_r[0]
                    loc_i[b, d, ell0] += b0_i[0]
            for ell in inv_k.dom:
                if ell >= 1:
                    sr = scratch((Fin[1],), dtype=_T_cl)
                    si = scratch((Fin[1],), dtype=_T_cl)
                    sr[0] = 0.0
                    si[0] = 0.0
                    for m2 in inv_k.dom:
                        if m2 >= 1:
                            sr[0] += binom_m2l[m2, ell] * amu_r[m2]
                            si[0] += binom_m2l[m2, ell] * amu_i[m2]
                    c0 = 0.0 if is_cauchy else mp_r[b, d, 0]
                    tr = c0 * (-alt_sgn[ell] * inv_k[ell]) + alt_sgn[ell] * sr[0]
                    ti = alt_sgn[ell] * si[0]
                    loc_r[b, d, ell] += tr * up_r[b, ell] - ti * up_i[b, ell]
                    loc_i[b, d, ell] += tr * up_i[b, ell] + ti * up_r[b, ell]


@kernel
def fmm2d_lap_m2l_ragged_kernel(
    cx: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    cy: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    rb: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    list2_src: Arr[Fin[_n_bx_cl], _l2_nbr_cl, Fin[_n_bx_cl]],  # pyright: ignore
    mp_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    alt_sgn: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom_m2l: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    is_cauchy: Const[bool] = False,  # pyright: ignore
):
    """Ragged box-parallel 2D Laplace / Cauchy List-2 M2L (zero pair temporaries)."""
    for b in list2_src.dom:
        tx_b = let(cx[b])
        ty_b = let(cy[b])
        r_t = let(rb[b])
        for k_idx in list2_src.dom[b]:
            sb = let(list2_src[b, k_idx])
            dzr = let(tx_b - cx[sb])
            dzi = let(ty_b - cy[sb])
            d2 = let(dzr * dzr + dzi * dzi)
            sd2 = let(where(d2 > 0.0, d2, 1.0))
            inv_d2 = let(where(d2 > 0.0, 1.0, 0.0) / sd2)
            ur = let(r_t * dzr * inv_d2)
            ui = let(-r_t * dzi * inv_d2)
            lr0 = let(0.5 * log(sd2))
            up_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            up_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for m0 in inv_k.dom:
                if m0 == 0:
                    up_r[m0] = 1.0
                    up_i[m0] = 0.0
                else:
                    up_r[m0] = up_r[m0 - 1] * ur - up_i[m0 - 1] * ui
                    up_i[m0] = up_r[m0 - 1] * ui + up_i[m0 - 1] * ur
            for d in mp_r.dom[0]:
                amu_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
                amu_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
                b0_r = scratch((Fin[1],), dtype=_T_cl)
                b0_i = scratch((Fin[1],), dtype=_T_cl)
                b0_r[0] = 0.0
                b0_i[0] = 0.0
                for m in inv_k.dom:
                    if m == 0:
                        amu_r[m] = 0.0
                        amu_i[m] = 0.0
                        c0_init = 0.0 if is_cauchy else mp_r[sb, d, m]
                        b0_r[0] += c0_init * lr0
                    else:
                        amu_r[m] = mp_r[sb, d, m] * up_r[m] - mp_i[sb, d, m] * up_i[m]
                        amu_i[m] = mp_r[sb, d, m] * up_i[m] + mp_i[sb, d, m] * up_r[m]
                        b0_r[0] += amu_r[m]
                        b0_i[0] += amu_i[m]
                for ell in inv_k.dom:
                    if ell == 0:
                        loc_r[b, d, ell] += b0_r[0]
                        loc_i[b, d, ell] += b0_i[0]
                    else:
                        sr = scratch((Fin[1],), dtype=_T_cl)
                        si = scratch((Fin[1],), dtype=_T_cl)
                        sr[0] = 0.0
                        si[0] = 0.0
                        for m in inv_k.dom:
                            if m >= 1:
                                sr[0] += binom_m2l[m, ell] * amu_r[m]
                                si[0] += binom_m2l[m, ell] * amu_i[m]
                        c0 = 0.0 if is_cauchy else mp_r[sb, d, 0]
                        tr = c0 * (-alt_sgn[ell] * inv_k[ell]) + alt_sgn[ell] * sr[0]
                        ti = alt_sgn[ell] * si[0]
                        loc_r[b, d, ell] += tr * up_r[ell] - ti * up_i[ell]
                        loc_i[b, d, ell] += tr * up_i[ell] + ti * up_r[ell]


@kernel
def fmm2d_lap_l2l_kernel(
    par_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    par_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    ep_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    ep_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    rpow: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
):
    """2D Laplace / Cauchy L2L binomial shift contraction (dense LIR-AOT)."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for ell in rpow.dom:
                acc_r = scratch((Fin[1],), dtype=_T_cl)
                acc_i = scratch((Fin[1],), dtype=_T_cl)
                acc_r[0] = 0.0
                acc_i[0] = 0.0
                for k in rpow.dom:
                    if k >= ell:
                        acc_r[0] += binom[k, ell] * (
                            par_r[b, d, k] * ep_r[b, k - ell]
                            - par_i[b, d, k] * ep_i[b, k - ell]
                        )
                        acc_i[0] += binom[k, ell] * (
                            par_r[b, d, k] * ep_i[b, k - ell]
                            + par_i[b, d, k] * ep_r[b, k - ell]
                        )
                out_r[b, d, ell] += rpow[ell] * acc_r[0]
                out_i[b, d, ell] += rpow[ell] * acc_i[0]


@kernel
def fmm2d_lap_l2p_kernel(
    wr: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    wi: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    inv_rb: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_n_tgt_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_tgt_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k2_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """2D Laplace / Cauchy L2P Horner evaluation ``(f_r, f_i, f1_r, f1_i, f2_r, f2_i)``."""
    for i in wr.dom:
        for d in out.dom:
            pr = scratch((Fin[1],), dtype=_T_cl)
            pi = scratch((Fin[1],), dtype=_T_cl)
            dr = scratch((Fin[1],), dtype=_T_cl)
            di = scratch((Fin[1],), dtype=_T_cl)
            hr = scratch((Fin[1],), dtype=_T_cl)
            hi = scratch((Fin[1],), dtype=_T_cl)
            tr = scratch((Fin[1],), dtype=_T_cl)
            ti = scratch((Fin[1],), dtype=_T_cl)
            pr[0] = 0.0
            pi[0] = 0.0
            dr[0] = 0.0
            di[0] = 0.0
            hr[0] = 0.0
            hi[0] = 0.0
            for step in k_val.dom:
                ell = _n_ord1_cl - 1 - step
                tr[0] = pr[0] * wr[i] - pi[0] * wi[i] + loc_r[i, d, ell]
                ti[0] = pr[0] * wi[i] + pi[0] * wr[i] + loc_i[i, d, ell]
                pr[0] = tr[0]
                pi[0] = ti[0]
                if ell >= 1:
                    tr[0] = dr[0] * wr[i] - di[0] * wi[i] + k_val[ell] * loc_r[i, d, ell]
                    ti[0] = dr[0] * wi[i] + di[0] * wr[i] + k_val[ell] * loc_i[i, d, ell]
                    dr[0] = tr[0]
                    di[0] = ti[0]
                if ell >= 2:
                    tr[0] = hr[0] * wr[i] - hi[0] * wi[i] + k2_val[ell] * loc_r[i, d, ell]
                    ti[0] = hr[0] * wi[i] + hi[0] * wr[i] + k2_val[ell] * loc_i[i, d, ell]
                    hr[0] = tr[0]
                    hi[0] = ti[0]
            out[d, 0, i] += scale * pr[0]
            out[d, 1, i] += scale * pi[0]
            out[d, 2, i] += scale * inv_rb[i] * dr[0]
            out[d, 3, i] += scale * inv_rb[i] * di[0]
            out[d, 4, i] += scale * inv_rb[i] * inv_rb[i] * hr[0]
            out[d, 5, i] += scale * inv_rb[i] * inv_rb[i] * hi[0]


@kernel
def fmm2d_lap_l2p_indexed_kernel(
    wr: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    wi: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    inv_rb: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    tgt_box: Arr[Fin[_n_tgt_cl], Fin[_n_bx_cl]],  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k2_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """Zero-copy indexed 2D Laplace / Cauchy L2P Horner evaluation."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        wri = let(wr[i])
        wii = let(wi[i])
        ir = let(inv_rb[i])
        ir2 = let(ir * ir)
        for d in out.dom:
            pr = scratch((Fin[1],), dtype=_T_cl)
            pi = scratch((Fin[1],), dtype=_T_cl)
            dr = scratch((Fin[1],), dtype=_T_cl)
            di = scratch((Fin[1],), dtype=_T_cl)
            hr = scratch((Fin[1],), dtype=_T_cl)
            hi = scratch((Fin[1],), dtype=_T_cl)
            tr = scratch((Fin[1],), dtype=_T_cl)
            ti = scratch((Fin[1],), dtype=_T_cl)
            pr[0] = 0.0
            pi[0] = 0.0
            dr[0] = 0.0
            di[0] = 0.0
            hr[0] = 0.0
            hi[0] = 0.0
            for step in k_val.dom:
                ell = _n_ord1_cl - 1 - step
                lr = let(loc_r[b, d, ell])
                li_v = let(loc_i[b, d, ell])
                tr[0] = pr[0] * wri - pi[0] * wii + lr
                ti[0] = pr[0] * wii + pi[0] * wri + li_v
                pr[0] = tr[0]
                pi[0] = ti[0]
                if ell >= 1:
                    tr[0] = dr[0] * wri - di[0] * wii + k_val[ell] * lr
                    ti[0] = dr[0] * wii + di[0] * wri + k_val[ell] * li_v
                    dr[0] = tr[0]
                    di[0] = ti[0]
                if ell >= 2:
                    tr[0] = hr[0] * wri - hi[0] * wii + k2_val[ell] * lr
                    ti[0] = hr[0] * wii + hi[0] * wri + k2_val[ell] * li_v
                    hr[0] = tr[0]
                    hi[0] = ti[0]
            out[d, 0, i] += scale * pr[0]
            out[d, 1, i] += scale * pi[0]
            out[d, 2, i] += scale * ir * dr[0]
            out[d, 3, i] += scale * ir * di[0]
            out[d, 4, i] += scale * ir2 * hr[0]
            out[d, 5, i] += scale * ir2 * hi[0]


@kernel
def fmm2d_bessel_matvec_kernel(
    tr_r: Arr[Fin[_n_bx_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    tr_i: Arr[Fin[_n_bx_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    in_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    in_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
):
    """2D Bessel (Yukawa/Helmholtz) complex dense M2M/M2L/L2L translation matvec."""
    for b in tr_r.dom:
        for d in in_r.dom[0]:
            for row in tr_r.dom[0]:
                acc_r = scratch((Fin[1],), dtype=_T_cl)
                acc_i = scratch((Fin[1],), dtype=_T_cl)
                acc_r[0] = 0.0
                acc_i[0] = 0.0
                for col in tr_r.dom[0][0]:
                    acc_r[0] += (
                        tr_r[b, row, col] * in_r[b, d, col]
                        - tr_i[b, row, col] * in_i[b, d, col]
                    )
                    acc_i[0] += (
                        tr_r[b, row, col] * in_i[b, d, col]
                        + tr_i[b, row, col] * in_r[b, d, col]
                    )
                out_r[b, d, row] += acc_r[0]
                out_i[b, d, row] += acc_i[0]
