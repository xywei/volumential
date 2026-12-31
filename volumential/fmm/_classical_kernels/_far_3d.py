# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Pure-polyhedral 3D Laplace, Yukawa, and Helmholtz translation Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Fin, kernel, let, scratch

from volumential.fmm._classical_kernels._dims import (
    _W,
    _n_act_s_cl,
    _n_act_t_cl,
    _n_bt_cl,
    _n_bx_cl,
    _n_c_cl,
    _n_ch_ev_cl,
    _n_ch_im_cl,
    _n_ch_od_cl,
    _n_ch_re_cl,
    _n_cneg_cl,
    _n_cpos_cl,
    _n_exp_cl,
    _n_ke_cl,
    _n_ko_cl,
    _n_lam_cl,
    _n_sh_cl,
    _n_tgt_cl,
    _nd_cl,
    _neg_nbr_cl,
    _pos_nbr_cl,
    _ring_m_cl,
    _T_cl,
    _w_row_cl,
)


@kernel
def fmm3d_lap_l2p_dot_kernel(
    h_vals: Arr[Fin[_n_tgt_cl], Fin[_n_sh_cl], _T_cl],
    loc_d: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_c_cl], Fin[_n_sh_cl], _T_cl],
    tgt_box: Arr[Fin[_n_tgt_cl], Fin[_n_bx_cl]],
    scale_c: Arr[Fin[_n_tgt_cl], Fin[_n_c_cl], _T_cl],
    out: Arr[Fin[_nd_cl], Fin[_n_c_cl], Fin[_n_tgt_cl], _T_cl],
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
def fmm3d_real_wrot_nd_kernel(
    w_mat: Arr[Fin[_n_sh_cl], _w_row_cl, _T_cl],
    w_col_idx: Arr[Fin[_n_sh_cl], _w_row_cl, Fin[_n_sh_cl]],
    inp: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],
    out: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],
):
    """SIMD-batched (``W=4``) ragged block-diagonal 3D Wigner axis rotation."""
    for bt in Fin.loop(_n_bt_cl):
        acc = scratch((Fin[_W],), dtype=_T_cl)
        for r in w_mat.dom:
            for w0 in Fin.loop(_W):
                acc[w0] = 0.0
            for k in w_mat.dom[r]:
                wv, col = let(w_mat[r, k]), let(w_col_idx[r, k])
                for w in Fin.loop(_W):
                    acc[w] += wv * inp[bt, col, w]
            for w1 in Fin.loop(_W):
                out[bt, r, w1] = acc[w1]


@kernel
def fmm3d_real_m2e_nd_kernel(
    m_use: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],
    rad_ev_re: Arr[Fin[_n_lam_cl], Fin[_n_ch_re_cl], Fin[_n_ke_cl], _T_cl], rad_ec_re: Arr[Fin[_n_ch_re_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],
    rad_ov_re: Arr[Fin[_n_lam_cl], Fin[_n_ch_re_cl], Fin[_n_ko_cl], _T_cl], rad_oc_re: Arr[Fin[_n_ch_re_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],
    rad_ev_im: Arr[Fin[_n_lam_cl], Fin[_n_ch_im_cl], Fin[_n_ke_cl], _T_cl], rad_ec_im: Arr[Fin[_n_ch_im_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],
    rad_ov_im: Arr[Fin[_n_lam_cl], Fin[_n_ch_im_cl], Fin[_n_ko_cl], _T_cl], rad_oc_im: Arr[Fin[_n_ch_im_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],
    az_m2e_re: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl], az_m2e_im: Arr[Fin[_n_exp_cl], Fin[_n_ch_im_cl], _T_cl],
    ep_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl], ep_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],
    en_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl], en_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],
):
    """L1-hot per-ring SIMD-batched (``W=4``) 3D real plane-wave M2E."""
    for bt in Fin.loop(_n_bt_cl):
        wp_re, wn_re = scratch((Fin[_n_ch_re_cl], Fin[_W]), dtype=_T_cl), scratch((Fin[_n_ch_re_cl], Fin[_W]), dtype=_T_cl)
        wp_im, wn_im = scratch((Fin[_n_ch_im_cl], Fin[_W]), dtype=_T_cl), scratch((Fin[_n_ch_im_cl], Fin[_W]), dtype=_T_cl)
        se, so = scratch((Fin[_W],), dtype=_T_cl), scratch((Fin[_W],), dtype=_T_cl)
        for j in ring_modes.dom:
            for ch_dim, rad_ev, rad_ec, rad_ov, rad_oc, wp_b, wn_b in ((_n_ch_re_cl, rad_ev_re, rad_ec_re, rad_ov_re, rad_oc_re, wp_re, wn_re), (_n_ch_im_cl, rad_ev_im, rad_ec_im, rad_ov_im, rad_oc_im, wp_im, wn_im)):
                for ch in Fin.loop(ch_dim):
                    for w0 in Fin.loop(_W):
                        se[w0], so[w0] = 0.0, 0.0
                    for ke in Fin.loop(_n_ke_cl):
                        rv, col = let(rad_ev[j, ch, ke]), let(rad_ec[ch, ke])
                        for w in Fin.loop(_W):
                            se[w] += rv * m_use[bt, col, w]
                    for ko in Fin.loop(_n_ko_cl):
                        rv, col = let(rad_ov[j, ch, ko]), let(rad_oc[ch, ko])
                        for w in Fin.loop(_W):
                            so[w] += rv * m_use[bt, col, w]
                    for w1 in Fin.loop(_W):
                        wp_b[ch, w1], wn_b[ch, w1] = se[w1] + so[w1], se[w1] - so[w1]
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for ch_dim, az_m, wp_b, wn_b, ep_o, en_o in ((_n_ch_re_cl, az_m2e_re, wp_re, wn_re, ep_re, en_re), (_n_ch_im_cl, az_m2e_im, wp_im, wn_im, ep_im, en_im)):
                    for w0 in Fin.loop(_W):
                        se[w0], so[w0] = 0.0, 0.0
                    for ch in Fin.loop(ch_dim):
                        av = let(az_m[e, ch])
                        for w in Fin.loop(_W):
                            se[w] += av * wp_b[ch, w]
                            so[w] += av * wn_b[ch, w]
                    for w1 in Fin.loop(_W):
                        ep_o[bt, w1, e], en_o[bt, w1, e] = se[w1], so[w1]


@kernel
def fmm3d_real_e2e_nd_kernel(
    ep_re: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl], ep_im: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],
    en_re: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl], en_im: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],
    shift_pos_re: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl], shift_pos_im: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],
    shift_neg_re: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl], shift_neg_im: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],
    pos_sidx: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_act_s_cl]], pos_cid: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_cpos_cl]],
    neg_sidx: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_act_s_cl]], neg_cid: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_cneg_cl]],
    vp_re: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl], vp_im: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],
    vn_re: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl], vn_im: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],
):
    """Batched multi-``nd`` 3D plane-wave E2E cone shift accumulation."""
    for ti in pos_sidx.dom:
        for d in Fin.loop(_nd_cl):
            for e0 in Fin.loop(_n_exp_cl):
                vp_re[d, ti, e0], vp_im[d, ti, e0], vn_re[d, ti, e0], vn_im[d, ti, e0] = 0.0, 0.0, 0.0, 0.0
            for s_idx, c_idx, er_a, ei_a, sr_a, si_a, vr_o, vi_o in ((pos_sidx, pos_cid, ep_re, ep_im, shift_pos_re, shift_pos_im, vp_re, vp_im), (neg_sidx, neg_cid, en_re, en_im, shift_neg_re, shift_neg_im, vn_re, vn_im)):
                for kp in s_idx.dom[ti]:
                    si, ci = let(s_idx[ti, kp]), let(c_idx[ti, kp])
                    for e in Fin.loop(_n_exp_cl):
                        er, ei, sr, si_v = let(er_a[d, si, e]), let(ei_a[d, si, e]), let(sr_a[ci, e]), let(si_a[ci, e])
                        vr_o[d, ti, e] += er * sr - ei * si_v
                        vi_o[d, ti, e] += er * si_v + ei * sr


@kernel
def fmm3d_real_e2l_nd_kernel(
    vp_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl], vp_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],
    vn_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl], vn_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],
    az_e2l_re: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl], az_e2l_im_pad: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],
    rad_e2l_val: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl],
    sh_slot: Arr[Fin[_n_sh_cl], Fin[4]], sh_c: Arr[Fin[_n_sh_cl], Fin[_n_ch_re_cl]],
    l_rot: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],
):
    """Fused branchless SIMD-batched (``W=4``) 3D plane-wave E2L."""
    for bt in Fin.loop(_n_bt_cl):
        t_buf = scratch((Fin[4], Fin[_n_ch_re_cl], Fin[_n_lam_cl], Fin[_W]), dtype=_T_cl)
        ev_r, od_r, ev_i, od_i, acc = (scratch((Fin[_W],), dtype=_T_cl) for _ in range(5))
        for sl0 in Fin.loop(4):
            for c0 in Fin.loop(_n_ch_re_cl):
                for j0 in Fin.loop(_n_lam_cl):
                    for w0 in Fin.loop(_W):
                        t_buf[sl0, c0, j0, w0] = 0.0
        for j in ring_modes.dom:
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for w in Fin.loop(_W):
                    ev_r[w], od_r[w] = vp_re[bt, w, e] + vn_re[bt, w, e], vp_re[bt, w, e] - vn_re[bt, w, e]
                    ev_i[w], od_i[w] = vp_im[bt, w, e] + vn_im[bt, w, e], vp_im[bt, w, e] - vn_im[bt, w, e]
                for c in Fin.loop(_n_ch_re_cl):
                    ar, ai = let(az_e2l_re[e, c]), let(az_e2l_im_pad[e, c])
                    for w in Fin.loop(_W):
                        t_buf[0, c, j, w] += ar * ev_r[w]
                        t_buf[1, c, j, w] += ar * od_r[w]
                        t_buf[2, c, j, w] += ai * ev_i[w]
                        t_buf[3, c, j, w] += ai * od_i[w]
        for sh in Fin.loop(_n_sh_cl):
            sl, ch = let(sh_slot[sh]), let(sh_c[sh])
            for w0 in Fin.loop(_W):
                acc[w0] = 0.0
            for j in Fin.loop(_n_lam_cl):
                rv = let(rad_e2l_val[sh, j])
                for w in Fin.loop(_W):
                    acc[w] += rv * t_buf[sl, ch, j, w]
            for w1 in Fin.loop(_W):
                l_rot[bt, sh, w1] = acc[w1]


@kernel
def fmm3d_helm_m2m_octant_kernel(
    child_r: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl], child_i: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],
    sgn_tbl: Arr[Fin[8], Fin[_n_sh_cl], _T_cl], wh_mat: Arr[Fin[8], Fin[8], _T_cl], par_mask: Arr[Fin[8], Fin[_n_sh_cl], _T_cl],
    t_re: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl], t_im: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl], out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],
):
    """3D Helmholtz octant M2M via Walsh-Hadamard butterfly (static WASM scratch)."""
    for b in out_r.dom:
        for d in out_r.dom[0]:
            for c in t_re.dom[0]:
                fr, fi = scratch((Fin[8],), dtype=_T_cl), scratch((Fin[8],), dtype=_T_cl)
                for p_o in Fin.loop(8):
                    fr[p_o], fi[p_o] = 0.0, 0.0
                for q_o in Fin.loop(8):
                    sr, si = let(sgn_tbl[q_o, c] * child_r[b, q_o, d, c]), let(sgn_tbl[q_o, c] * child_i[b, q_o, d, c])
                    for p_o in Fin.loop(8):
                        w = let(wh_mat[p_o, q_o])
                        fr[p_o] += w * sr
                        fi[p_o] += w * si
                for r in t_re.dom:
                    pr, pi = scratch((Fin[1],), dtype=_T_cl), scratch((Fin[1],), dtype=_T_cl)
                    pr[0], pi[0] = 0.0, 0.0
                    for p_o in Fin.loop(8):
                        pm = let(par_mask[p_o, r])
                        pr[0] += pm * fr[p_o]
                        pi[0] += pm * fi[p_o]
                    tr, ti = let(t_re[r, c]), let(t_im[r, c])
                    out_r[b, d, r] += tr * pr[0] - ti * pi[0]
                    out_i[b, d, r] += tr * pi[0] + ti * pr[0]


@kernel
def fmm3d_helm_l2l_octant_kernel(
    par_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl], par_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],
    sgn_tbl: Arr[Fin[8], Fin[_n_sh_cl], _T_cl], wh_mat: Arr[Fin[8], Fin[8], _T_cl], par_mask: Arr[Fin[8], Fin[_n_sh_cl], _T_cl],
    t_re: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl], t_im: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],
    child_r: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl], child_i: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],
):
    """3D Helmholtz octant L2L via Walsh-Hadamard butterfly (static WASM scratch)."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for c in t_re.dom[0]:
                fr, fi = scratch((Fin[8],), dtype=_T_cl), scratch((Fin[8],), dtype=_T_cl)
                for p_o in Fin.loop(8):
                    fr[p_o], fi[p_o] = 0.0, 0.0
                for r in t_re.dom:
                    pr, pi, tr, ti = let(par_r[b, d, r]), let(par_i[b, d, r]), let(t_re[r, c]), let(t_im[r, c])
                    vr, vi = let(tr * pr - ti * pi), let(tr * pi + ti * pr)
                    for p_o in Fin.loop(8):
                        pm = let(par_mask[p_o, r])
                        fr[p_o] += pm * vr
                        fi[p_o] += pm * vi
                for q_o in Fin.loop(8):
                    acc = scratch((Fin[2],), dtype=_T_cl)
                    acc[0], acc[1] = 0.0, 0.0
                    for p_o in Fin.loop(8):
                        acc[0] += wh_mat[q_o, p_o] * fr[p_o]
                        acc[1] += wh_mat[q_o, p_o] * fi[p_o]
                    child_r[b, q_o, d, c] += sgn_tbl[q_o, c] * acc[0]
                    child_i[b, q_o, d, c] += sgn_tbl[q_o, c] * acc[1]


@kernel
def fmm3d_helm_m2e_kernel(
    src_r: Arr[Fin[_n_act_s_cl], Fin[_n_sh_cl], _T_cl], src_i: Arr[Fin[_n_act_s_cl], Fin[_n_sh_cl], _T_cl],
    rad_ev_re: Arr[Fin[_n_ch_ev_cl + _n_ch_od_cl], Fin[_n_lam_cl], Fin[_n_ke_cl], _T_cl], rad_ev_im: Arr[Fin[_n_ch_ev_cl + _n_ch_od_cl], Fin[_n_lam_cl], Fin[_n_ke_cl], _T_cl],
    rad_ec: Arr[Fin[_n_ch_ev_cl + _n_ch_od_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],
    rad_ov_re: Arr[Fin[_n_ch_ev_cl + _n_ch_od_cl], Fin[_n_lam_cl], Fin[_n_ko_cl], _T_cl], rad_ov_im: Arr[Fin[_n_ch_ev_cl + _n_ch_od_cl], Fin[_n_lam_cl], Fin[_n_ko_cl], _T_cl],
    rad_oc: Arr[Fin[_n_ch_ev_cl + _n_ch_od_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],
    az_even: Arr[Fin[_n_exp_cl], Fin[_n_ch_ev_cl], _T_cl], az_odd: Arr[Fin[_n_exp_cl], Fin[_n_ch_od_cl], _T_cl],
    ep_r: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl], ep_i: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
    en_r: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl], en_i: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
):
    """L1-hot per-ring 3D complex Helmholtz plane-wave M2E (rad + half-circle az)."""
    for si in src_r.dom:
        up_r, up_i, dn_r, dn_i = (scratch((Fin[_n_ch_ev_cl + _n_ch_od_cl],), dtype=_T_cl) for _ in range(4))
        acc_r, acc_a = scratch((Fin[4],), dtype=_T_cl), scratch((Fin[8],), dtype=_T_cl)
        for j in ring_modes.dom:
            for ch in rad_ec.dom:
                for c0 in Fin.loop(4):
                    acc_r[c0] = 0.0
                for ke in rad_ec.dom[0]:
                    col = let(rad_ec[ch, ke])
                    rr, ri, sr, si_v = let(rad_ev_re[ch, j, ke]), let(rad_ev_im[ch, j, ke]), let(src_r[si, col]), let(src_i[si, col])
                    acc_r[0] += rr * sr - ri * si_v
                    acc_r[1] += rr * si_v + ri * sr
                for ko in rad_oc.dom[0]:
                    col = let(rad_oc[ch, ko])
                    rr, ri, sr, si_v = let(rad_ov_re[ch, j, ko]), let(rad_ov_im[ch, j, ko]), let(src_r[si, col]), let(src_i[si, col])
                    acc_r[2] += rr * sr - ri * si_v
                    acc_r[3] += rr * si_v + ri * sr
                up_r[ch], up_i[ch], dn_r[ch], dn_i[ch] = acc_r[0] + acc_r[2], acc_r[1] + acc_r[3], acc_r[0] - acc_r[2], acc_r[1] - acc_r[3]
            for m_loc in ring_modes.dom[j]:
                m = let(ring_modes[j, m_loc])
                for c0 in Fin.loop(8):
                    acc_a[c0] = 0.0
                for ce in az_even.dom[0]:
                    av = let(az_even[m, ce])
                    acc_a[0] += av * up_r[ce]
                    acc_a[1] += av * up_i[ce]
                    acc_a[4] += av * dn_r[ce]
                    acc_a[5] += av * dn_i[ce]
                for co in az_odd.dom[0]:
                    av, idx_o = let(az_odd[m, co]), _n_ch_ev_cl + co
                    acc_a[2] += av * up_r[idx_o]
                    acc_a[3] += av * up_i[idx_o]
                    acc_a[6] += av * dn_r[idx_o]
                    acc_a[7] += av * dn_i[idx_o]
                ep_r[si, 0, m], ep_i[si, 0, m], ep_r[si, 1, m], ep_i[si, 1, m] = acc_a[0] + acc_a[2], acc_a[1] + acc_a[3], acc_a[0] - acc_a[2], acc_a[1] - acc_a[3]
                en_r[si, 0, m], en_i[si, 0, m], en_r[si, 1, m], en_i[si, 1, m] = acc_a[4] + acc_a[6], acc_a[5] + acc_a[7], acc_a[4] - acc_a[6], acc_a[5] - acc_a[7]


@kernel
def fmm3d_helm_e2e_kernel(
    ep_r: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl], ep_i: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
    en_r: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl], en_i: Arr[Fin[_n_act_s_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
    sp_pos_r: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl], sp_pos_i: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],
    sp_neg_r: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl], sp_neg_i: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],
    sn_pos_r: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl], sn_pos_i: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],
    sn_neg_r: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl], sn_neg_i: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],
    pos_sidx: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_act_s_cl]], pos_cid: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_cpos_cl]],
    neg_sidx: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_act_s_cl]], neg_cid: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_cneg_cl]],
    ap_r: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl], ap_i: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
    an_r: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl], an_i: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
):
    """3D complex Helmholtz 2-half-circle cone shift E2E accumulation."""
    for ti in pos_sidx.dom:
        for h0 in Fin.loop(2):
            for m0 in Fin.loop(_n_exp_cl):
                ap_r[ti, h0, m0], ap_i[ti, h0, m0], an_r[ti, h0, m0], an_i[ti, h0, m0] = 0.0, 0.0, 0.0, 0.0
        for s_idx, c_idx, er_a, ei_a, pr_a, pi_a, nr_a, ni_a, ar_o, ai_o in ((pos_sidx, pos_cid, ep_r, ep_i, sp_pos_r, sp_pos_i, sp_neg_r, sp_neg_i, ap_r, ap_i), (neg_sidx, neg_cid, en_r, en_i, sn_pos_r, sn_pos_i, sn_neg_r, sn_neg_i, an_r, an_i)):
            for kp in s_idx.dom[ti]:
                si, ci = let(s_idx[ti, kp]), let(c_idx[ti, kp])
                for m in Fin.loop(_n_exp_cl):
                    s0r, s0i, s1r, s1i = let(er_a[si, 0, m]), let(ei_a[si, 0, m]), let(er_a[si, 1, m]), let(ei_a[si, 1, m])
                    trp, tip, trn, tin = let(pr_a[ci, m]), let(pi_a[ci, m]), let(nr_a[ci, m]), let(ni_a[ci, m])
                    ar_o[ti, 0, m] += trp * s0r - tip * s0i
                    ai_o[ti, 0, m] += trp * s0i + tip * s0r
                    ar_o[ti, 1, m] += trn * s1r - tin * s1i
                    ai_o[ti, 1, m] += trn * s1i + tin * s1r


@kernel
def fmm3d_helm_e2l_kernel(
    ap_r: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl], ap_i: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
    an_r: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl], an_i: Arr[Fin[_n_act_t_cl], Fin[2], Fin[_n_exp_cl], _T_cl],
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],
    az_even: Arr[Fin[_n_exp_cl], Fin[_n_ch_ev_cl], _T_cl], az_odd: Arr[Fin[_n_exp_cl], Fin[_n_ch_od_cl], _T_cl],
    az_w_r: Arr[Fin[_n_exp_cl], _T_cl], az_w_i: Arr[Fin[_n_exp_cl], _T_cl],
    rad_r: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl], rad_i: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl],
    sh_to_ch: Arr[Fin[_n_sh_cl], Fin[_n_ch_ev_cl + _n_ch_od_cl]], sh_z_par: Arr[Fin[_n_sh_cl], _T_cl],
    inv_h: _T_cl, loc_r: Arr[Fin[_n_act_t_cl], Fin[_n_sh_cl], _T_cl], loc_i: Arr[Fin[_n_act_t_cl], Fin[_n_sh_cl], _T_cl],
):
    """L1-hot per-ring 3D complex Helmholtz plane-wave E2L back-projection."""
    for ti in ap_r.dom:
        cp_r, cp_i, cn_r, cn_i = (scratch((Fin[_n_ch_ev_cl + _n_ch_od_cl],), dtype=_T_cl) for _ in range(4))
        for mu0 in sh_to_ch.dom:
            loc_r[ti, mu0], loc_i[ti, mu0] = 0.0, 0.0
        for j in ring_modes.dom:
            for ch0 in Fin.loop(_n_ch_ev_cl + _n_ch_od_cl):
                cp_r[ch0], cp_i[ch0], cn_r[ch0], cn_i[ch0] = 0.0, 0.0, 0.0, 0.0
            for m_loc in ring_modes.dom[j]:
                m = let(ring_modes[j, m_loc])
                wr, wi = let(az_w_r[m]), let(az_w_i[m])
                pev_r, pev_i, pod_r, pod_i = let(ap_r[ti, 0, m] + ap_r[ti, 1, m]), let(ap_i[ti, 0, m] + ap_i[ti, 1, m]), let(ap_r[ti, 0, m] - ap_r[ti, 1, m]), let(ap_i[ti, 0, m] - ap_i[ti, 1, m])
                nev_r, nev_i, nod_r, nod_i = let(an_r[ti, 0, m] + an_r[ti, 1, m]), let(an_i[ti, 0, m] + an_i[ti, 1, m]), let(an_r[ti, 0, m] - an_r[ti, 1, m]), let(an_i[ti, 0, m] - an_i[ti, 1, m])
                wpev_r, wpev_i, wpod_r, wpod_i = let(wr * pev_r - wi * pev_i), let(wr * pev_i + wi * pev_r), let(wr * pod_r - wi * pod_i), let(wr * pod_i + wi * pod_r)
                wnev_r, wnev_i, wnod_r, wnod_i = let(wr * nev_r - wi * nev_i), let(wr * nev_i + wi * nev_r), let(wr * nod_r - wi * nod_i), let(wr * nod_i + wi * nod_r)
                for ce in az_even.dom[0]:
                    av = let(az_even[m, ce])
                    cp_r[ce] += av * wpev_r
                    cp_i[ce] += av * wpev_i
                    cn_r[ce] += av * wnev_r
                    cn_i[ce] += av * wnev_i
                for co in az_odd.dom[0]:
                    av, idx_o = let(az_odd[m, co]), _n_ch_ev_cl + co
                    cp_r[idx_o] += av * wpod_r
                    cp_i[idx_o] += av * wpod_i
                    cn_r[idx_o] += av * wnod_r
                    cn_i[idx_o] += av * wnod_i
            for mu in sh_to_ch.dom:
                ch, zp = let(sh_to_ch[mu]), let(sh_z_par[mu])
                sr, si, rr, ri = let(cp_r[ch] + zp * cn_r[ch]), let(cp_i[ch] + zp * cn_i[ch]), let(rad_r[mu, j]), let(rad_i[mu, j])
                loc_r[ti, mu] += inv_h * (rr * sr - ri * si)
                loc_i[ti, mu] += inv_h * (rr * si + ri * sr)
