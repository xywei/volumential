# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""3D real Laplace and Yukawa Loopty P2P and far-field kernels."""

from __future__ import annotations

from loopty import (
    Arr,
    Const,
    Fin,
    kernel,
    let,
    scratch,
)
from loopty.math import exp, sqrt, where

from volumential.fmm._classical_kernels._dims import (
    _W,
    _l1_nbr_cl,
    _n_act_s_cl,
    _n_act_t_cl,
    _n_bt_cl,
    _n_bx_cl,
    _n_c_cl,
    _n_ch_im_cl,
    _n_ch_re_cl,
    _n_cneg_cl,
    _n_cpos_cl,
    _n_exp_cl,
    _n_ke_cl,
    _n_ko_cl,
    _n_lam_cl,
    _n_pr_cl,
    _n_sh_cl,
    _n_src_cl,
    _n_st_cl,
    _n_tgt_cl,
    _n_tt_cl,
    _nd_cl,
    _neg_nbr_cl,
    _pos_nbr_cl,
    _ring_m_cl,
    _T_cl,
    _w_row_cl,
)


@kernel
def direct_3d_real_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    kappa: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = False,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """SIMD-tiled 3D Laplace/Yukawa direct P2P with packed ``(q, dx, dy, dz)``."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            dz_b = scratch((Fin[_W],), dtype=_T_cl)
            r_b = scratch((Fin[_W],), dtype=_T_cl)
            ir_b = scratch((Fin[_W],), dtype=_T_cl)
            a0_b = scratch((Fin[_W],), dtype=_T_cl)
            a1_b = scratch((Fin[_W],), dtype=_T_cl)
            a2_b = scratch((Fin[_W],), dtype=_T_cl)
            a3_b = scratch((Fin[_W],), dtype=_T_cl)
            al_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(10):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    dx_b[i] = tx[ta, i] - sx[j]
                    dy_b[i] = ty[ta, i] - sy[j]
                    dz_b[i] = tz[ta, i] - sz[j]
                    r2 = dx_b[i] * dx_b[i] + dy_b[i] * dy_b[i] + dz_b[i] * dz_b[i]
                    r_b[i] = sqrt(where(r2 > 0.0, r2, 1.0))
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / r_b[i]
                    ir2 = ir_b[i] * ir_b[i]
                    if not is_yukawa:
                        a0_b[i] = ir_b[i]
                        a1_b[i] = -a0_b[i] * ir2
                        a2_b[i] = -3.0 * a1_b[i] * ir2
                        if has_dip and pg == 3:
                            a3_b[i] = -5.0 * a2_b[i] * ir2
                    else:
                        kr = kappa * r_b[i]
                        em = exp(-kr)
                        a0_b[i] = em * ir_b[i]
                        a1_b[i] = -(1.0 + kr) * a0_b[i] * ir2
                        a2_b[i] = (3.0 + 3.0 * kr + kr * kr) * a0_b[i] * ir2 * ir2
                        if has_dip and pg == 3:
                            a3_b[i] = (
                                -(15.0 + 15.0 * kr + 6.0 * kr * kr + kr * kr * kr)
                                * a0_b[i]
                                * ir2
                                * ir2
                                * ir2
                            )
                    if has_chg:
                        qj = src_den[d, 0, j]
                        acc[0, i] += qj * a0_b[i]
                        if pg >= 2:
                            acc[1, i] += qj * a1_b[i] * dx_b[i]
                            acc[2, i] += qj * a1_b[i] * dy_b[i]
                            acc[3, i] += qj * a1_b[i] * dz_b[i]
                        if pg == 3:
                            acc[4, i] += qj * (a1_b[i] + a2_b[i] * dx_b[i] * dx_b[i])
                            acc[5, i] += qj * (a2_b[i] * dx_b[i] * dy_b[i])
                            acc[6, i] += qj * (a2_b[i] * dx_b[i] * dz_b[i])
                            acc[7, i] += qj * (a1_b[i] + a2_b[i] * dy_b[i] * dy_b[i])
                            acc[8, i] += qj * (a2_b[i] * dy_b[i] * dz_b[i])
                            acc[9, i] += qj * (a1_b[i] + a2_b[i] * dz_b[i] * dz_b[i])
                    if has_dip:
                        px = src_den[d, 1, j]
                        py = src_den[d, 2, j]
                        pz = src_den[d, 3, j]
                        al_b[i] = px * dx_b[i] + py * dy_b[i] + pz * dz_b[i]
                        acc[0, i] -= a1_b[i] * al_b[i]
                        if pg >= 2:
                            acc[1, i] -= a1_b[i] * px + a2_b[i] * al_b[i] * dx_b[i]
                            acc[2, i] -= a1_b[i] * py + a2_b[i] * al_b[i] * dy_b[i]
                            acc[3, i] -= a1_b[i] * pz + a2_b[i] * al_b[i] * dz_b[i]
                        if pg == 3:
                            acc[4, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * px * dx_b[i])
                                + a3_b[i] * al_b[i] * dx_b[i] * dx_b[i]
                            )
                            acc[5, i] -= (
                                a2_b[i] * (px * dy_b[i] + py * dx_b[i])
                                + a3_b[i] * al_b[i] * dx_b[i] * dy_b[i]
                            )
                            acc[6, i] -= (
                                a2_b[i] * (px * dz_b[i] + pz * dx_b[i])
                                + a3_b[i] * al_b[i] * dx_b[i] * dz_b[i]
                            )
                            acc[7, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * py * dy_b[i])
                                + a3_b[i] * al_b[i] * dy_b[i] * dy_b[i]
                            )
                            acc[8, i] -= (
                                a2_b[i] * (py * dz_b[i] + pz * dy_b[i])
                                + a3_b[i] * al_b[i] * dy_b[i] * dz_b[i]
                            )
                            acc[9, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * pz * dz_b[i])
                                + a3_b[i] * al_b[i] * dz_b[i] * dz_b[i]
                            )
            for c1 in Fin.loop(10):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


@kernel
def list1_p2p_3d_real_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    kappa: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = False,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 3D Laplace and Yukawa with Hessian."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            for c0 in Fin.loop(10):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    zj = let(sz[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px = let(src_den[d, 1, tb, j]) if has_dip else 0.0
                    py = let(src_den[d, 2, tb, j]) if has_dip else 0.0
                    pz = let(src_den[d, 3, tb, j]) if has_dip else 0.0
                    for i in Fin.loop(_W):
                        dx = let(tx[ta, i] - xj)
                        dy = let(ty[ta, i] - yj)
                        dz = let(tz[ta, i] - zj)
                        r2 = let(dx * dx + dy * dy + dz * dz)
                        r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                        ir = let(where(r2 > 0.0, 1.0, 0.0) / r)
                        ir2 = let(ir * ir)
                        if not is_yukawa:
                            a0 = ir
                            a1 = let(-ir * ir2)
                            a2 = let(-3.0 * a1 * ir2)
                            a3 = let(-5.0 * a2 * ir2)
                        else:
                            kr = let(kappa * r)
                            em = let(exp(-kr) * ir)
                            a0 = em
                            a1 = let(-(1.0 + kr) * em * ir2)
                            a2 = let((3.0 + 3.0 * kr + kr * kr) * em * ir2 * ir2)
                            a3 = let(
                                -(15.0 + 15.0 * kr + 6.0 * kr * kr + kr * kr * kr)
                                * em
                                * ir2
                                * ir2
                                * ir2
                            )
                        if has_chg:
                            acc[0, i] += qj * a0
                            if pg >= 2:
                                acc[1, i] += qj * a1 * dx
                                acc[2, i] += qj * a1 * dy
                                acc[3, i] += qj * a1 * dz
                            if pg == 3:
                                qa2 = let(qj * a2)
                                acc[4, i] += qj * a1 + qa2 * dx * dx
                                acc[5, i] += qa2 * dx * dy
                                acc[6, i] += qa2 * dx * dz
                                acc[7, i] += qj * a1 + qa2 * dy * dy
                                acc[8, i] += qa2 * dy * dz
                                acc[9, i] += qj * a1 + qa2 * dz * dz
                        if has_dip:
                            al = let(px * dx + py * dy + pz * dz)
                            acc[0, i] -= a1 * al
                            if pg >= 2:
                                a2al = let(a2 * al)
                                acc[1, i] -= a1 * px + a2al * dx
                                acc[2, i] -= a1 * py + a2al * dy
                                acc[3, i] -= a1 * pz + a2al * dz
                            if pg == 3:
                                a3al = let(a3 * al)
                                acc[4, i] -= a2 * (al + 2.0 * px * dx) + a3al * dx * dx
                                acc[5, i] -= a2 * (px * dy + py * dx) + a3al * dx * dy
                                acc[6, i] -= a2 * (px * dz + pz * dx) + a3al * dx * dz
                                acc[7, i] -= a2 * (al + 2.0 * py * dy) + a3al * dy * dy
                                acc[8, i] -= a2 * (py * dz + pz * dy) + a3al * dy * dz
                                acc[9, i] -= a2 * (al + 2.0 * pz * dz) + a3al * dz * dz
            for c1 in Fin.loop(10):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


@kernel
def fmm3d_lap_l2p_dot_kernel(
    h_vals: Arr[Fin[_n_tgt_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    loc_d: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_c_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    tgt_box: Arr[Fin[_n_tgt_cl], Fin[_n_bx_cl]],  # pyright: ignore
    scale_c: Arr[Fin[_n_tgt_cl], Fin[_n_c_cl], _T_cl],  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[_n_c_cl], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """Evaluate 3D Laplace L2P dot products for pre-differentiated local expansions."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        for d in out.dom:
            for c in loc_d.dom[0][0]:
                acc = scratch((Fin[1],), dtype=_T_cl)
                acc[0] = 0.0
                for mu in h_vals.dom[0]:
                    acc[0] += loc_d[b, d, c, mu] * h_vals[i, mu]
                out[d, c, i] += scale_c[i, c] * acc[0]


@kernel
def fmm3d_real_m2p_contract_kernel(
    h_vals: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    mp: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    rad_w: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    src_box: Arr[Fin[_n_pr_cl], Fin[_n_bx_cl]],  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[_n_pr_cl], _T_cl],  # pyright: ignore
):
    """3D Real List-3 M2P radial-harmonic contraction over pair batch."""
    for p_idx in src_box.dom:
        sb = let(src_box[p_idx])
        for d in out.dom:
            acc = scratch((Fin[1],), dtype=_T_cl)
            acc[0] = 0.0
            for mu in h_vals.dom[0]:
                acc[0] += mp[sb, d, mu] * (rad_w[p_idx, mu] * h_vals[p_idx, mu])
            out[d, p_idx] += acc[0]


@kernel
def fmm3d_real_p2l_accum_kernel(
    h_vals: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    rad_w: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    q_pair: Arr[Fin[_nd_cl], Fin[_n_pr_cl], _T_cl],  # pyright: ignore
    loc_pair: Arr[Fin[_n_pr_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Real List-4 P2L charge-weighted harmonic contribution per pair."""
    for p_idx in h_vals.dom:
        for d in q_pair.dom:
            for mu in h_vals.dom[0]:
                loc_pair[p_idx, d, mu] = (
                    q_pair[d, p_idx] * rad_w[p_idx, mu] * h_vals[p_idx, mu]
                )


@kernel
def fmm3d_real_wrot_nd_kernel(
    w_mat: Arr[Fin[_n_sh_cl], _w_row_cl, _T_cl],  # pyright: ignore
    w_col_idx: Arr[Fin[_n_sh_cl], _w_row_cl, Fin[_n_sh_cl]],  # pyright: ignore
    inp: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
    out: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
):
    """SIMD-batched (``W=4``) ragged block-diagonal 3D Wigner axis rotation."""
    for bt in Fin.loop(_n_bt_cl):
        acc = scratch((Fin[_W],), dtype=_T_cl)
        for r in w_mat.dom:
            for w0 in Fin.loop(_W):
                acc[w0] = 0.0
            for k in w_mat.dom[r]:
                wv = let(w_mat[r, k])
                col = let(w_col_idx[r, k])
                for w in Fin.loop(_W):
                    acc[w] += wv * inp[bt, col, w]
            for w1 in Fin.loop(_W):
                out[bt, r, w1] = acc[w1]


@kernel
def fmm3d_real_m2e_nd_kernel(
    m_use: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
    rad_ev_re: Arr[Fin[_n_lam_cl], Fin[_n_ch_re_cl], Fin[_n_ke_cl], _T_cl],  # pyright: ignore
    rad_ec_re: Arr[Fin[_n_ch_re_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],  # pyright: ignore
    rad_ov_re: Arr[Fin[_n_lam_cl], Fin[_n_ch_re_cl], Fin[_n_ko_cl], _T_cl],  # pyright: ignore
    rad_oc_re: Arr[Fin[_n_ch_re_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],  # pyright: ignore
    rad_ev_im: Arr[Fin[_n_lam_cl], Fin[_n_ch_im_cl], Fin[_n_ke_cl], _T_cl],  # pyright: ignore
    rad_ec_im: Arr[Fin[_n_ch_im_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],  # pyright: ignore
    rad_ov_im: Arr[Fin[_n_lam_cl], Fin[_n_ch_im_cl], Fin[_n_ko_cl], _T_cl],  # pyright: ignore
    rad_oc_im: Arr[Fin[_n_ch_im_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],  # pyright: ignore
    az_m2e_re: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],  # pyright: ignore
    az_m2e_im: Arr[Fin[_n_exp_cl], Fin[_n_ch_im_cl], _T_cl],  # pyright: ignore
    ep_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ep_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
):
    """L1-hot per-ring SIMD-batched (``W=4``) 3D plane-wave M2E (rad + az)."""
    for bt in Fin.loop(_n_bt_cl):
        wp_re = scratch((Fin[_n_ch_re_cl], Fin[_W]), dtype=_T_cl)
        wn_re = scratch((Fin[_n_ch_re_cl], Fin[_W]), dtype=_T_cl)
        wp_im = scratch((Fin[_n_ch_im_cl], Fin[_W]), dtype=_T_cl)
        wn_im = scratch((Fin[_n_ch_im_cl], Fin[_W]), dtype=_T_cl)
        se = scratch((Fin[_W],), dtype=_T_cl)
        so = scratch((Fin[_W],), dtype=_T_cl)
        for j in ring_modes.dom:
            for cr in Fin.loop(_n_ch_re_cl):
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for ke in Fin.loop(_n_ke_cl):
                    rv = let(rad_ev_re[j, cr, ke])
                    col = let(rad_ec_re[cr, ke])
                    for w in Fin.loop(_W):
                        se[w] += rv * m_use[bt, col, w]
                for ko in Fin.loop(_n_ko_cl):
                    rv = let(rad_ov_re[j, cr, ko])
                    col = let(rad_oc_re[cr, ko])
                    for w in Fin.loop(_W):
                        so[w] += rv * m_use[bt, col, w]
                for w1 in Fin.loop(_W):
                    wp_re[cr, w1] = se[w1] + so[w1]
                    wn_re[cr, w1] = se[w1] - so[w1]
            for ci in Fin.loop(_n_ch_im_cl):
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for ke in Fin.loop(_n_ke_cl):
                    rv = let(rad_ev_im[j, ci, ke])
                    col = let(rad_ec_im[ci, ke])
                    for w in Fin.loop(_W):
                        se[w] += rv * m_use[bt, col, w]
                for ko in Fin.loop(_n_ko_cl):
                    rv = let(rad_ov_im[j, ci, ko])
                    col = let(rad_oc_im[ci, ko])
                    for w in Fin.loop(_W):
                        so[w] += rv * m_use[bt, col, w]
                for w1 in Fin.loop(_W):
                    wp_im[ci, w1] = se[w1] + so[w1]
                    wn_im[ci, w1] = se[w1] - so[w1]
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for cr in Fin.loop(_n_ch_re_cl):
                    av = let(az_m2e_re[e, cr])
                    for w in Fin.loop(_W):
                        se[w] += av * wp_re[cr, w]
                        so[w] += av * wn_re[cr, w]
                for w1 in Fin.loop(_W):
                    ep_re[bt, w1, e] = se[w1]
                    en_re[bt, w1, e] = so[w1]
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for ci in Fin.loop(_n_ch_im_cl):
                    av = let(az_m2e_im[e, ci])
                    for w in Fin.loop(_W):
                        se[w] += av * wp_im[ci, w]
                        so[w] += av * wn_im[ci, w]
                for w1 in Fin.loop(_W):
                    ep_im[bt, w1, e] = se[w1]
                    en_im[bt, w1, e] = so[w1]


@kernel
def fmm3d_real_e2e_nd_kernel(
    ep_re: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ep_im: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_re: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_im: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_pos_re: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_pos_im: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_neg_re: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_neg_im: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    pos_sidx: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_act_s_cl]],  # pyright: ignore
    pos_cid: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_cpos_cl]],  # pyright: ignore
    neg_sidx: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_act_s_cl]],  # pyright: ignore
    neg_cid: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_cneg_cl]],  # pyright: ignore
    vp_re: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vp_im: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_re: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_im: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
):
    """Batched multi-``nd`` 3D plane-wave E2E cone shift accumulation."""
    for ti in pos_sidx.dom:
        for d in Fin.loop(_nd_cl):
            for e0 in Fin.loop(_n_exp_cl):
                vp_re[d, ti, e0] = 0.0
                vp_im[d, ti, e0] = 0.0
                vn_re[d, ti, e0] = 0.0
                vn_im[d, ti, e0] = 0.0
            for kp in pos_sidx.dom[ti]:
                si = let(pos_sidx[ti, kp])
                ci = let(pos_cid[ti, kp])
                for e in Fin.loop(_n_exp_cl):
                    er = let(ep_re[d, si, e])
                    ei = let(ep_im[d, si, e])
                    sr = let(shift_pos_re[ci, e])
                    si_v = let(shift_pos_im[ci, e])
                    vp_re[d, ti, e] += er * sr - ei * si_v
                    vp_im[d, ti, e] += er * si_v + ei * sr
            for kn in neg_sidx.dom[ti]:
                si = let(neg_sidx[ti, kn])
                ci = let(neg_cid[ti, kn])
                for e in Fin.loop(_n_exp_cl):
                    er = let(en_re[d, si, e])
                    ei = let(en_im[d, si, e])
                    sr = let(shift_neg_re[ci, e])
                    si_v = let(shift_neg_im[ci, e])
                    vn_re[d, ti, e] += er * sr - ei * si_v
                    vn_im[d, ti, e] += er * si_v + ei * sr


@kernel
def fmm3d_real_e2l_nd_kernel(
    vp_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vp_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],  # pyright: ignore
    az_e2l_re: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],  # pyright: ignore
    az_e2l_im_pad: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],  # pyright: ignore
    rad_e2l_val: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    sh_slot: Arr[Fin[_n_sh_cl], Fin[4]],  # pyright: ignore
    sh_c: Arr[Fin[_n_sh_cl], Fin[_n_ch_re_cl]],  # pyright: ignore
    l_rot: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
):
    """Fused branchless SIMD-batched (``W=4``) 3D plane-wave E2L (az + rad)."""
    for bt in Fin.loop(_n_bt_cl):
        t_buf = scratch((Fin[4], Fin[_n_ch_re_cl], Fin[_n_lam_cl], Fin[_W]), dtype=_T_cl)
        ev_r = scratch((Fin[_W],), dtype=_T_cl)
        od_r = scratch((Fin[_W],), dtype=_T_cl)
        ev_i = scratch((Fin[_W],), dtype=_T_cl)
        od_i = scratch((Fin[_W],), dtype=_T_cl)
        acc = scratch((Fin[_W],), dtype=_T_cl)
        for sl0 in Fin.loop(4):
            for c0 in Fin.loop(_n_ch_re_cl):
                for j0 in Fin.loop(_n_lam_cl):
                    for w0 in Fin.loop(_W):
                        t_buf[sl0, c0, j0, w0] = 0.0
        for j in ring_modes.dom:
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for w in Fin.loop(_W):
                    ev_r[w] = vp_re[bt, w, e] + vn_re[bt, w, e]
                    od_r[w] = vp_re[bt, w, e] - vn_re[bt, w, e]
                    ev_i[w] = vp_im[bt, w, e] + vn_im[bt, w, e]
                    od_i[w] = vp_im[bt, w, e] - vn_im[bt, w, e]
                for c in Fin.loop(_n_ch_re_cl):
                    ar = let(az_e2l_re[e, c])
                    ai = let(az_e2l_im_pad[e, c])
                    for w in Fin.loop(_W):
                        t_buf[0, c, j, w] += ar * ev_r[w]
                        t_buf[1, c, j, w] += ar * od_r[w]
                        t_buf[2, c, j, w] += ai * ev_i[w]
                        t_buf[3, c, j, w] += ai * od_i[w]
        for sh in Fin.loop(_n_sh_cl):
            sl = let(sh_slot[sh])
            ch = let(sh_c[sh])
            for w0 in Fin.loop(_W):
                acc[w0] = 0.0
            for j in Fin.loop(_n_lam_cl):
                rv = let(rad_e2l_val[sh, j])
                for w in Fin.loop(_W):
                    acc[w] += rv * t_buf[sl, ch, j, w]
            for w1 in Fin.loop(_W):
                l_rot[bt, sh, w1] = acc[w1]
