# SPDX-License-Identifier: MIT
"""2D adaptive FMM Laplace Cauchy and Bessel translation Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Const, Distinct, Fin, kernel, let, reduce_sum, scratch
from loopty.math import fmax, log

from volumential.fmm._adaptive_fmm_kernels._common import (
    P2P_TILE_WIDTH,
    _l2_nbrs_af,
    _l3_boxes_af,
    _l4_tiles_af,
    _leaf_pts_af,
    _n_act_af,
    _n_boxes_af,
    _n_leaves_af,
    _n_m2d_af,
    _n_ord1_af,
    _n_ord_af,
    _n_stiles_af,
    _n_ttiles_af,
    _T_af,
)


# ---------------------------------------------------------------------------
# 5. 2D Laplace Scaled Cauchy & 2D Bessel Translation Far-Field Kernels
# ---------------------------------------------------------------------------


@kernel
def lap2d_p2m_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_r: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    mp_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    mp_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace scaled Cauchy ``P2M``."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = mp_re.dom[0]
        ord_dom = inv_k.dom
        mr = scratch((p_dom,), dtype=_T_af)
        mi = scratch((p_dom,), dtype=_T_af)
        pw_r = scratch((p_dom,), dtype=_T_af)
        pw_i = scratch((p_dom,), dtype=_T_af)
        for k0 in p_dom:
            mr[k0] = 0.0
            mi[k0] = 0.0
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        for i in x.dom[li]:
            wr = let((x[li, i] - cbx) * ir)
            wi = let((y[li, i] - cby) * ir)
            qi = let(w_chg * q[li, i])
            dpx = let(w_dip * dx_d[li, i] * ir)
            dpy = let(w_dip * dy_d[li, i] * ir)
            mr[0] += qi
            pw_r[0] = 1.0
            pw_i[0] = 0.0
            for k_idx in ord_dom:
                pr = let(pw_r[k_idx])
                pi = let(pw_i[k_idx])
                npr = let(pr * wr - pi * wi)
                npi = let(pr * wi + pi * wr)
                pw_r[k_idx + 1] = npr
                pw_i[k_idx + 1] = npi
                fac = let(-qi * inv_k[k_idx])
                mr[k_idx + 1] += fac * npr - (dpx * pr - dpy * pi)
                mi[k_idx + 1] += fac * npi - (dpx * pi + dpy * pr)
        for k1 in p_dom:
            mp_re[b, k1] += mr[k1]
            mp_im[b, k1] += mi[k1]


@kernel
def lap2d_list3_m2p_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    l3_sbox: Arr[Fin[_n_ttiles_af], _l3_boxes_af, Fin[_n_boxes_af]],  # pyright: ignore
    box_cx: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_cy: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_r: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    mp_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    mp_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    k_rev: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace List-3 ``M2P`` via Horner arrays."""
    for ta in pot.dom:
        p_dom = mp_re.dom[0]
        ord_dom = k_rev.dom
        pr_a = scratch((p_dom,), dtype=_T_af)
        pi_a = scratch((p_dom,), dtype=_T_af)
        dr_a = scratch((p_dom,), dtype=_T_af)
        di_a = scratch((p_dom,), dtype=_T_af)
        z_s = scratch((Fin[5],), dtype=_T_af)
        for ki in l3_sbox.dom[ta]:
            s = let(l3_sbox[ta, ki])
            scx = let(box_cx[s])
            scy = let(box_cy[s])
            rs = let(box_r[s])
            inv_rs = let(1.0 / rs)
            for i in tx.dom[0]:
                dx = let(tx[ta, i] - scx)
                dy = let(ty[ta, i] - scy)
                z_s[0] = fmax(dx * dx + dy * dy, 1.0e-300)
                z_s[1] = dx / z_s[0]
                z_s[2] = -dy / z_s[0]
                z_s[3] = rs * z_s[1]
                z_s[4] = rs * z_s[2]
                log_r = let(0.5 * log(z_s[0]))
                inv_zr = let(z_s[1])
                inv_zi = let(z_s[2])
                wr = let(z_s[3])
                wi = let(z_s[4])
                pr_a[0] = 0.0
                pi_a[0] = 0.0
                dr_a[0] = 0.0
                di_a[0] = 0.0
                for step in ord_dom:
                    k = let(_n_ord_af - step)
                    kf = let(k_rev[step])
                    pr_a[step + 1] = (
                        pr_a[step] * wr - pi_a[step] * wi + mp_re[s, k]
                    )
                    pi_a[step + 1] = (
                        pr_a[step] * wi + pi_a[step] * wr + mp_im[s, k]
                    )
                    dr_a[step + 1] = (
                        dr_a[step] * wr - di_a[step] * wi + kf * mp_re[s, k]
                    )
                    di_a[step + 1] = (
                        dr_a[step] * wi + di_a[step] * wr + kf * mp_im[s, k]
                    )
                val_r = let(pr_a[_n_ord_af] * wr - pi_a[_n_ord_af] * wi)
                pot[ta, i] += scale * (mp_re[s, 0] * log_r + val_r)
                w2r = let(wr * wr - wi * wi)
                w2i = let(2.0 * wr * wi)
                fpr = let(
                    mp_re[s, 0] * inv_zr
                    - inv_rs * (dr_a[_n_ord_af] * w2r - di_a[_n_ord_af] * w2i)
                )
                fpi = let(
                    mp_re[s, 0] * inv_zi
                    - inv_rs * (dr_a[_n_ord_af] * w2i + di_a[_n_ord_af] * w2r)
                )
                gx[ta, i] += scale * fpr
                gy[ta, i] += scale * (-fpi)


@kernel
def lap2d_list4_p2l_kernel(
    tbox_ids: Arr[Fin[_n_act_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    tbox_cx: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    tbox_cy: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    tbox_r: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    l4_stile: Arr[Fin[_n_act_af], _l4_tiles_af, Fin[_n_stiles_af]],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    alt_l: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    inv_k_alt: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    lc_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    lc_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace List-4 ``P2L`` via power arrays."""
    for bi in tbox_ids.dom:
        b = let(tbox_ids[bi])
        p_dom = lc_re.dom[0]
        ord_dom = alt_l.dom
        tlr = scratch((p_dom,), dtype=_T_af)
        tli = scratch((p_dom,), dtype=_T_af)
        up_r = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        up_i = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        z_s = scratch((Fin[3],), dtype=_T_af)
        for k0 in p_dom:
            tlr[k0] = 0.0
            tli[k0] = 0.0
        bx = let(tbox_cx[bi])
        by = let(tbox_cy[bi])
        rb = let(tbox_r[bi])
        inv_rb = let(1.0 / rb)
        for ki in l4_stile.dom[bi]:
            tb = let(l4_stile[bi, ki])
            for j in sx.dom[0]:
                z0r = let(bx - sx[tb, j])
                z0i = let(by - sy[tb, j])
                z_s[0] = fmax(z0r * z0r + z0i * z0i, 1.0e-300)
                z_s[1] = rb * z0r / z_s[0]
                z_s[2] = -rb * z0i / z_s[0]
                log_r = let(0.5 * log(z_s[0]))
                ur = let(z_s[1])
                ui = let(z_s[2])
                qj = let(w_chg * q[tb, j])
                dpx = let(w_dip * dx_d[tb, j] * inv_rb)
                dpy = let(w_dip * dy_d[tb, j] * inv_rb)
                tlr[0] += qj * log_r - (dpx * ur - dpy * ui)
                tli[0] -= dpx * ui + dpy * ur
                up_r[0] = 1.0
                up_i[0] = 0.0
                for kp in p_dom:
                    up_r[kp + 1] = up_r[kp] * ur - up_i[kp] * ui
                    up_i[kp + 1] = up_r[kp] * ui + up_i[kp] * ur
                for l0 in ord_dom:
                    nv = let(alt_l[l0])
                    fc = let(qj * inv_k_alt[l0])
                    tlr[l0 + 1] += fc * up_r[l0 + 1] + nv * (
                        dpx * up_r[l0 + 2] - dpy * up_i[l0 + 2]
                    )
                    tli[l0 + 1] += fc * up_i[l0 + 1] + nv * (
                        dpx * up_i[l0 + 2] + dpy * up_r[l0 + 2]
                    )
        for k1 in p_dom:
            lc_re[b, k1] += tlr[k1]
            lc_im[b, k1] += tli[k1]


@kernel
def lap2d_l2p_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_r: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    lc_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    lc_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    k_rev: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace scaled Cauchy ``L2P`` via Horner."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = lc_re.dom[0]
        ord_dom = k_rev.dom
        tlr = scratch((p_dom,), dtype=_T_af)
        tli = scratch((p_dom,), dtype=_T_af)
        pr_a = scratch((p_dom,), dtype=_T_af)
        pi_a = scratch((p_dom,), dtype=_T_af)
        dr_a = scratch((p_dom,), dtype=_T_af)
        di_a = scratch((p_dom,), dtype=_T_af)
        for k0 in p_dom:
            tlr[k0] = lc_re[b, k0]
            tli[k0] = lc_im[b, k0]
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        sc_g = let(scale * ir)
        for i in tx.dom[li]:
            wr = let((tx[li, i] - cbx) * ir)
            wi = let((ty[li, i] - cby) * ir)
            pr_a[0] = 0.0
            pi_a[0] = 0.0
            dr_a[0] = 0.0
            di_a[0] = 0.0
            for step in ord_dom:
                l_i = let(_n_ord_af - step)
                lf = let(k_rev[step])
                pr_a[step + 1] = pr_a[step] * wr - pi_a[step] * wi + tlr[l_i]
                pi_a[step + 1] = pr_a[step] * wi + pi_a[step] * wr + tli[l_i]
                dr_a[step + 1] = (
                    dr_a[step] * wr - di_a[step] * wi + lf * tlr[l_i]
                )
                di_a[step + 1] = (
                    dr_a[step] * wi + di_a[step] * wr + lf * tli[l_i]
                )
            pot[li, i] += scale * (
                pr_a[_n_ord_af] * wr - pi_a[_n_ord_af] * wi + tlr[0]
            )
            gx[li, i] += sc_g * dr_a[_n_ord_af]
            gy[li, i] += sc_g * (-di_a[_n_ord_af])


@kernel
def bessel2d_m2m_l2l_level_kernel(
    in_re: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    in_im: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    tr_mat: Arr[Fin[4], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    ti_mat: Arr[Fin[4], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    out_re: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    out_im: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    *,
    quad_id: Const[int] = 0,  # pyright: ignore
):
    """Dense batched complex translation for 2D Bessel M2M/L2L (AOT-eligible)."""
    for bi in out_re.dom:
        for n in out_re.dom[0]:
            acc = scratch((Fin[2],), dtype=_T_af)
            acc[0] = 0.0
            acc[1] = 0.0
            for m in in_re.dom[0]:
                tr = let(tr_mat[quad_id, n, m])
                ti = let(ti_mat[quad_id, n, m])
                ir = let(in_re[bi, m])
                ii = let(in_im[bi, m])
                acc[0] += tr * ir - ti * ii
                acc[1] += tr * ii + ti * ir
            out_re[bi, n] = acc[0]
            out_im[bi, n] = acc[1]


@kernel
def bessel2d_m2l_level_kernel(
    tbox_ids: Arr[Fin[_n_act_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    l2_sbox: Arr[Fin[_n_act_af], _l2_nbrs_af, Fin[_n_boxes_af]],  # pyright: ignore
    l2_slot: Arr[Fin[_n_act_af], _l2_nbrs_af, Fin[49]],  # pyright: ignore
    m2l_r: Arr[Fin[49], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    m2l_i: Arr[Fin[49], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    mp_re: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    mp_im: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    lc_re: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    lc_im: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
):
    """2D Yukawa & Helmholtz List-2 ``M2L`` with 49-slot offset tables."""
    for bi in tbox_ids.dom:
        b = let(tbox_ids[bi])
        m_dom = mp_re.dom[0]
        tlr = scratch((m_dom,), dtype=_T_af)
        tli = scratch((m_dom,), dtype=_T_af)
        for l0 in m_dom:
            tlr[l0] = 0.0
            tli[l0] = 0.0
        for ki in l2_sbox.dom[bi]:
            s = let(l2_sbox[bi, ki])
            slot = let(l2_slot[bi, ki])
            for l_i in m_dom:
                tlr[l_i] += reduce_sum(
                    m2l_r[slot, l_i, n] * mp_re[s, n]
                    - m2l_i[slot, l_i, n] * mp_im[s, n]
                    for n in m_dom
                )
                tli[l_i] += reduce_sum(
                    m2l_r[slot, l_i, n] * mp_im[s, n]
                    + m2l_i[slot, l_i, n] * mp_re[s, n]
                    for n in m_dom
                )
        for l1 in m_dom:
            lc_re[b, l1] += tlr[l1]
            lc_im[b, l1] += tli[l1]
