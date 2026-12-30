# SPDX-License-Identifier: MIT
"""3D adaptive FMM List-3 M2P, List-4 P2L, and L2P Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, let, scratch
from loopty.math import fmax, sqrt, where

from volumential.fmm._adaptive_fmm_kernels._common import (
    P2P_TILE_WIDTH,
    _emit_eval_sh_2d_to_flat,
    _emit_reduced_bessel_i_3d_cf,
    _emit_reduced_bessel_k_3d,
    _leaf_pts_af,
    _n_act_af,
    _n_boxes_af,
    _n_leaves_af,
    _n_mil_af,
    _n_ord1_af,
    _n_ord_af,
    _n_sh_af,
    _n_stiles_af,
    _n_ttiles_af,
    _T_af,
)


@kernel
def fmm3d_list3_m2p_kernel(
    pair_ttile: Arr[Fin[_n_act_af], Fin[_n_ttiles_af]],  # pyright: ignore
    pair_sbox: Arr[Fin[_n_act_af], Fin[_n_boxes_af]],  # pyright: ignore
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    box_cx: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_cy: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_cz: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_inv_h: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    mp4: Arr[Fin[_n_boxes_af], Fin[4], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    k_coef: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """3D Cartesian List-3 ``M2P`` on flat ``(ttile, sbox)`` pairs via ``mp4``."""
    sqrt2 = 1.41421356237309504880
    for pid in pair_sbox.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mc = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        ms = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        rp_arr = scratch((Fin[_n_ord1_af + 2],), dtype=_T_af)
        gn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        u_s = scratch((Fin[4],), dtype=_T_af)
        ta = let(pair_ttile[pid])
        s = let(pair_sbox[pid])
        scx = let(box_cx[s])
        scy = let(box_cy[s])
        scz = let(box_cz[s])
        inv_hs = let(box_inv_h[s])
        fac_pot = let(scale * inv_hs)
        fac_grad = let(fac_pot * inv_hs)
        for k0 in Fin.loop(4):
            for n0 in p_dom:
                mc[k0, n0, 0] = mp4[s, k0, sh_cos_idx[n0, 0]]
                ms[k0, n0, 0] = 0.0
                for m0_idx in ord_dom:
                    mc[k0, n0, m0_idx + 1] = (
                        mp4[s, k0, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                    )
                    ms[k0, n0, m0_idx + 1] = (
                        mp4[s, k0, sh_sin_idx[n0, m0_idx + 1]] * sqrt2
                    )
        for i in tx.dom[0]:
            dx = let(tx[ta, i] - scx)
            dy = let(ty[ta, i] - scy)
            dz = let(tz[ta, i] - scz)
            xh = let(dx * inv_hs)
            yh = let(dy * inv_hs)
            zh = let(dz * inv_hs)
            r = let(sqrt(fmax(xh * xh + yh * yh + zh * zh, 1.0e-300)))
            u_s[0] = 1.0 / r
            u_s[1] = xh * u_s[0]
            u_s[2] = yh * u_s[0]
            u_s[3] = zh * u_s[0]
            inv_r = let(u_s[0])
            ux = let(u_s[1])
            uy = let(u_s[2])
            uz = let(u_s[3])
            rp_arr[0] = inv_r
            for n_r in p_dom:
                rp_arr[n_r + 1] = rp_arr[n_r] * inv_r
            if is_yukawa:
                r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
                _emit_reduced_bessel_k_3d(
                    kappa * r_phys, k_coef, gn, ord_dom
                )
            else:
                for n_g in ord_dom:
                    gn[n_g] = 1.0 + 0.0 * k_coef[n_g]
                gn[_n_ord_af] = 1.0
                gn[_n_ord1_af] = 1.0
            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (ux * cm[m_idx] - uy * sm[m_idx])
                sm[m_idx + 1] = sc * (uy * cm[m_idx] + ux * sm[m_idx])
            c_n[0] = 0.0
            s_n[0] = 0.0
            deg_s = scratch((Fin[4], p_dom), dtype=_T_af)
            for kd0 in Fin.loop(4):
                for nd0 in p_dom:
                    deg_s[kd0, nd0] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                for kd in Fin.loop(4):
                    deg_s[kd, m] += (
                        mc[kd, m, m] * cm[m] + ms[kd, m, m] * sm[m]
                    )
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * uz)
                        bn_r2 = let(b_mat[n, m])
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        cnv = let(c_n[n + 1])
                        snv = let(s_n[n + 1])
                        for kn in Fin.loop(4):
                            deg_s[kn, n] += (
                                mc[kn, n, m] * cnv + ms[kn, n, m] * snv
                            )
            acc = scratch((Fin[5],), dtype=_T_af)
            for ka in Fin.loop(5):
                acc[ka] = 0.0
            for n_acc in p_dom:
                d0 = let(deg_s[0, n_acc])
                acc[0] += (gn[n_acc] * rp_arr[n_acc]) * d0
                acc[4] += (
                    (-2.0 * n_acc - 1.0)
                    * gn[n_acc + 1]
                    * rp_arr[n_acc + 1]
                ) * d0
                wd_n = let(gn[n_acc + 1] * rp_arr[n_acc + 2])
                acc[1] += wd_n * deg_s[1, n_acc]
                acc[2] += wd_n * deg_s[2, n_acc]
                acc[3] += wd_n * deg_s[3, n_acc]
            pot_p[pid, i] = fac_pot * acc[0]
            gx_p[pid, i] = fac_grad * (acc[1] + acc[4] * ux)
            gy_p[pid, i] = fac_grad * (acc[2] + acc[4] * uy)
            gz_p[pid, i] = fac_grad * (acc[3] + acc[4] * uz)


@kernel
def fmm3d_list4_p2l_kernel(
    pair_cx: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_cy: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_cz: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_inv_h: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_stile: Arr[Fin[_n_act_af], Fin[_n_stiles_af]],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    k_coef: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    w_base: _T_af,  # pyright: ignore
    w_rad: _T_af,  # pyright: ignore
    w_shift: _T_af,  # pyright: ignore
    loc_p: Arr[Fin[_n_act_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """3D Cartesian List-4 ``P2L`` on flat ``(tbox, stile)`` pairs."""
    sqrt2 = 1.41421356237309504880
    for pid in pair_stile.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((p_dom, p_dom), dtype=_T_af)
        ls = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        rp_arr = scratch((Fin[_n_ord1_af + 2],), dtype=_T_af)
        gn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        wn = scratch((p_dom,), dtype=_T_af)
        u_s = scratch((Fin[4],), dtype=_T_af)

        for n0 in p_dom:
            for m0 in p_dom:
                lc[n0, m0] = 0.0
                ls[n0, m0] = 0.0

        bx = let(pair_cx[pid])
        by = let(pair_cy[pid])
        bz = let(pair_cz[pid])
        inv_hb = let(pair_inv_h[pid])
        ih2 = let(inv_hb * inv_hb)
        tb = let(pair_stile[pid])

        for j in sx.dom[0]:
            dx = let(sx[tb, j] - bx)
            dy = let(sy[tb, j] - by)
            dz = let(sz[tb, j] - bz)
            xh = let(dx * inv_hb)
            yh = let(dy * inv_hb)
            zh = let(dz * inv_hb)
            r = let(sqrt(fmax(xh * xh + yh * yh + zh * zh, 1.0e-300)))
            u_s[0] = 1.0 / r
            u_s[1] = xh * u_s[0]
            u_s[2] = yh * u_s[0]
            u_s[3] = zh * u_s[0]
            inv_r = let(u_s[0])
            ux = let(u_s[1])
            uy = let(u_s[2])
            uz = let(u_s[3])
            rp_arr[0] = inv_r
            for n_r in p_dom:
                rp_arr[n_r + 1] = rp_arr[n_r] * inv_r
            if is_yukawa:
                r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
                _emit_reduced_bessel_k_3d(
                    kappa * r_phys, k_coef, gn, ord_dom
                )
            else:
                for n_g in ord_dom:
                    gn[n_g] = 1.0 + 0.0 * k_coef[n_g]
                gn[_n_ord_af] = 1.0
                gn[_n_ord1_af] = 1.0
            qj_b = let(w_base * q[tb, j] * inv_hb)
            qj_s = let(w_shift * q[tb, j] * ih2)
            ddotu = let(
                w_rad
                * ih2
                * (
                    dx_d[tb, j] * ux
                    + dy_d[tb, j] * uy
                    + dz_d[tb, j] * uz
                )
            )
            for n_w in p_dom:
                wn[n_w] = (
                    qj_b * gn[n_w] * rp_arr[n_w]
                    + ((-2.0 * n_w - 1.0) * gn[n_w + 1] * rp_arr[n_w + 1])
                    * ddotu
                    + qj_s * gn[n_w + 1] * rp_arr[n_w + 2]
                )
            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (ux * cm[m_idx] - uy * sm[m_idx])
                sm[m_idx + 1] = sc * (uy * cm[m_idx] + ux * sm[m_idx])
            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                sf = let(where(m == 0, 1.0, sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                lc[m, m] += (sf * wn[m]) * cm[m]
                ls[m, m] += (sf * wn[m]) * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * uz)
                        bn_r2 = let(b_mat[n, m])
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        lc[n, m] += (sf * wn[n]) * c_n[n + 1]
                        ls[n, m] += (sf * wn[n]) * s_n[n + 1]

        for n1 in p_dom:
            loc_p[pid, sh_cos_idx[n1, 0]] = lc[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    loc_p[pid, sh_cos_idx[n1, m1_idx + 1]] = lc[
                        n1, m1_idx + 1
                    ]
                    loc_p[pid, sh_sin_idx[n1, m1_idx + 1]] = ls[
                        n1, m1_idx + 1
                    ]


@kernel
def fmm3d_l2p_laplace_pg1_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Fast 3D adaptive Laplace ``L2P`` (potential only) via 2D affine scratch."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((p_dom, p_dom), dtype=_T_af)
        ls = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)

        for n0 in p_dom:
            lc[n0, 0] = loc_in[b, sh_cos_idx[n0, 0]]
            ls[n0, 0] = 0.0
            for m0_idx in ord_dom:
                lc[n0, m0_idx + 1] = loc_in[b, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                ls[n0, m0_idx + 1] = loc_in[b, sh_sin_idx[n0, m0_idx + 1]] * sqrt2

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])

        for i in tx.dom[li]:
            xh = let((tx[li, i] - cbx) * ih)
            yh = let((ty[li, i] - cby) * ih)
            zh = let((tz[li, i] - cbz) * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            acc = scratch((Fin[1],), dtype=_T_af)
            acc[0] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                acc[0] += lc[m, m] * cm[m] + ls[m, m] * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        acc[0] += (
                            lc[n, m] * c_n[n + 1] + ls[n, m] * s_n[n + 1]
                        )
            pot[li, i] += scale * acc[0]


@kernel
def fmm3d_diff_t_pack_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    dxt_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dxt_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dxt_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dxt_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dyt_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dyt_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dyt_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dyt_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dzt_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dzt_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    loc4_out: Arr[Fin[_n_leaves_af], Fin[4], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Pre-differentiate 3D Laplace locals into ``[loc, Dx^T, Dy^T, Dz^T]``."""
    for li in leaf_box.dom:
        b = let(leaf_box[li])
        for mu in dxt_v0.dom:
            loc4_out[li, 0, mu] = loc_in[b, mu]
            loc4_out[li, 1, mu] = (
                dxt_v0[mu] * loc_in[b, dxt_c0[mu]]
                + dxt_v1[mu] * loc_in[b, dxt_c1[mu]]
            )
            loc4_out[li, 2, mu] = (
                dyt_v0[mu] * loc_in[b, dyt_c0[mu]]
                + dyt_v1[mu] * loc_in[b, dyt_c1[mu]]
            )
            loc4_out[li, 3, mu] = dzt_v0[mu] * loc_in[b, dzt_c0[mu]]


@kernel
def fmm3d_l2p_laplace_pg2_kernel(
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    loc4_in: Arr[Fin[_n_leaves_af], Fin[4], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Fast 3D Laplace ``L2P`` (pot+grad) via compact 4-channel 2D scratch."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        ls = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)

        for k0 in Fin.loop(4):
            for n0 in p_dom:
                lc[k0, n0, 0] = loc4_in[li, k0, sh_cos_idx[n0, 0]]
                ls[k0, n0, 0] = 0.0
                for m0_idx in ord_dom:
                    lc[k0, n0, m0_idx + 1] = (
                        loc4_in[li, k0, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                    )
                    ls[k0, n0, m0_idx + 1] = (
                        loc4_in[li, k0, sh_sin_idx[n0, m0_idx + 1]] * sqrt2
                    )

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])
        sc_g = let(scale * ih)

        for i in tx.dom[li]:
            xh = let((tx[li, i] - cbx) * ih)
            yh = let((ty[li, i] - cby) * ih)
            zh = let((tz[li, i] - cbz) * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            acc = scratch((Fin[4],), dtype=_T_af)
            for ka in Fin.loop(4):
                acc[ka] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                for kd in Fin.loop(4):
                    acc[kd] += lc[kd, m, m] * cm[m] + ls[kd, m, m] * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        cnv = let(c_n[n + 1])
                        snv = let(s_n[n + 1])
                        for kn in Fin.loop(4):
                            acc[kn] += lc[kn, n, m] * cnv + ls[kn, n, m] * snv
            pot[li, i] += scale * acc[0]
            gx[li, i] += sc_g * acc[1]
            gy[li, i] += sc_g * acc[2]
            gz[li, i] += sc_g * acc[3]


@kernel
def fmm3d_l2p_yukawa_pg2_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    gamma2_arr: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    deg_of_sh: Arr[Fin[_n_sh_af], Fin[_n_ord1_af]],  # pyright: ignore
    inv_2n3: Arr[Fin[_n_ord1_af], _T_af],  # pyright: ignore
    dx_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dx_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dz_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dz_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """3D adaptive Yukawa ``L2P`` (pot + grad) via ratio-CF ``f_n``."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        sh_dom = dx_v0.dom
        hc = scratch((p_dom, p_dom), dtype=_T_af)
        hs = scratch((p_dom, p_dom), dtype=_T_af)
        h_buf = scratch((sh_dom,), dtype=_T_af)
        loc_l = scratch((sh_dom,), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        fn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        ratio = scratch((Fin[_n_mil_af + 1],), dtype=_T_af)

        for mu0 in sh_dom:
            loc_l[mu0] = loc_in[b, mu0]

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])
        g2 = let(gamma2_arr[li])
        sc_g = let(scale * ih)

        for i in tx.dom[li]:
            dx = let(tx[li, i] - cbx)
            dy = let(ty[li, i] - cby)
            dz = let(tz[li, i] - cbz)
            xh = let(dx * ih)
            yh = let(dy * ih)
            zh = let(dz * ih)
            _emit_eval_sh_2d_to_flat(
                xh,
                yh,
                zh,
                a_mat,
                b_mat,
                sec_c,
                sh_cos_idx,
                sh_sin_idx,
                cm,
                sm,
                c_n,
                s_n,
                hc,
                hs,
                h_buf,
                p_dom,
                ord_dom,
            )
            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_3d_cf(
                kappa * r_phys, miller_c, ratio, fn, p_dom, miller_c.dom
            )
            fn_next = scratch((p_dom,), dtype=_T_af)
            for k_fn in p_dom:
                fn_next[k_fn] = fn[k_fn + 1]
            acc = scratch((Fin[4],), dtype=_T_af)
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            acc[3] = 0.0
            for mu in sh_dom:
                n_d = let(deg_of_sh[mu])
                lv = let(loc_l[mu])
                hv = let(h_buf[mu])
                fn_n = let(fn[n_d])
                lh = let(lv * hv)
                rf = let((g2 * inv_2n3[n_d]) * fn_next[n_d])
                dhx = let(
                    dx_v0[mu] * h_buf[dx_c0[mu]] + dx_v1[mu] * h_buf[dx_c1[mu]]
                )
                dhy = let(
                    dy_v0[mu] * h_buf[dy_c0[mu]] + dy_v1[mu] * h_buf[dy_c1[mu]]
                )
                dhz = let(dz_v0[mu] * h_buf[dz_c0[mu]])
                acc[0] += fn_n * lh
                acc[1] += fn_n * (lv * dhx) + rf * lh * xh
                acc[2] += fn_n * (lv * dhy) + rf * lh * yh
                acc[3] += fn_n * (lv * dhz) + rf * lh * zh
            pot[li, i] += scale * acc[0]
            gx[li, i] += sc_g * acc[1]
            gy[li, i] += sc_g * acc[2]
            gz[li, i] += sc_g * acc[3]
