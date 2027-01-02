# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false, reportGeneralTypeIssues=false
"""Pure-polyhedral 3D Laplace, Yukawa, and Helmholtz translation Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Fin, kernel, let, scratch

from volumential.fmm._classical_kernels import _dims as _d
from volumential.fmm._classical_kernels._p2p_2d import _cm, _cm_let


_W, _T, _A, _F = _d._W, _d._T_cl, Arr, Fin
_Fc = _F[_d._n_c_cl]
_ARing = _A[_d._Flam, _d._ring_m_cl, _d._Fexp]
_APosS = _A[_d._Fat, _d._pos_nbr_cl, _d._Fas]
_APosC = _A[_d._Fat, _d._pos_nbr_cl, _d._Fcp]
_ANegS = _A[_d._Fat, _d._neg_nbr_cl, _d._Fas]
_ANegC = _A[_d._Fat, _d._neg_nbr_cl, _d._Fcn]
_AShP, _AShN = _A[_d._Fcp, _d._Fexp, _T], _A[_d._Fcn, _d._Fexp, _T]
_A8Sh, _A88 = _A[_F[8], _d._Fsh, _T], _A[_F[8], _F[8], _T]
_AHreV = _A[_d._Aeo, _d._Flam, _d._Fke, _T]
_AHreC = _A[_d._Aeo, _d._Fke, _d._Fsh]
_AHroV = _A[_d._Aeo, _d._Flam, _d._Fko, _T]
_AHroC = _A[_d._Aeo, _d._Fko, _d._Fsh]


@kernel
def fmm3d_lap_l2p_dot_kernel(
    h_vals: _A[_d._Ftgt, _d._Fsh, _T],
    loc_d: _A[_d._Fbx, _d._F_nd, _Fc, _d._Fsh, _T],
    tgt_box: _A[_d._Ftgt, _d._Fbx], scale_c: _A[_d._Ftgt, _Fc, _T],
    out: _A[_d._F_nd, _Fc, _d._Ftgt, _T],
):
    """Evaluate 3D Laplace L2P dot products for pre-differentiated locals."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        for d in out.dom:
            for c in loc_d.dom[0][0]:
                acc = scratch((_F[1],), dtype=_T)
                acc[0] = 0.0
                for mu in h_vals.dom[0]:
                    acc[0] += loc_d[b, d, c, mu] * h_vals[i, mu]
                out[d, c, i] += scale_c[i, c] * acc[0]


@kernel
def fmm3d_real_wrot_nd_kernel(
    w_mat: _A[_d._Fsh, _d._w_row_cl, _T],
    w_col_idx: _A[_d._Fsh, _d._w_row_cl, _d._Fsh],
    inp: _d._AbtSh, out: _d._AbtSh,
):
    """SIMD-batched (``W=4``) ragged block-diagonal 3D Wigner axis rotation."""
    for bt in _F.loop(_d._n_bt_cl):
        acc = scratch((_d._Fw,), dtype=_T)
        for r in w_mat.dom:
            for w0 in _F.loop(_W):
                acc[w0] = 0.0
            for k in w_mat.dom[r]:
                wv, col = let(w_mat[r, k]), let(w_col_idx[r, k])
                for w in _F.loop(_W):
                    acc[w] += wv * inp[bt, col, w]
            for w1 in _F.loop(_W):
                out[bt, r, w1] = acc[w1]


@kernel
def fmm3d_real_m2e_nd_kernel(
    m_use: _d._AbtSh,
    rad_ev_re: _A[_d._Flam, _d._Fcr, _d._Fke, _T],
    rad_ec_re: _A[_d._Fcr, _d._Fke, _d._Fsh],
    rad_ov_re: _A[_d._Flam, _d._Fcr, _d._Fko, _T],
    rad_oc_re: _A[_d._Fcr, _d._Fko, _d._Fsh],
    rad_ev_im: _A[_d._Flam, _d._Fci, _d._Fke, _T],
    rad_ec_im: _A[_d._Fci, _d._Fke, _d._Fsh],
    rad_ov_im: _A[_d._Flam, _d._Fci, _d._Fko, _T],
    rad_oc_im: _A[_d._Fci, _d._Fko, _d._Fsh],
    ring_modes: _ARing,
    az_m2e_re: _A[_d._Fexp, _d._Fcr, _T], az_m2e_im: _A[_d._Fexp, _d._Fci, _T],
    ep_re: _d._AbtE, ep_im: _d._AbtE, en_re: _d._AbtE, en_im: _d._AbtE,
):
    """L1-hot per-ring SIMD-batched (``W=4``) 3D real plane-wave M2E."""
    for bt in _F.loop(_d._n_bt_cl):
        wp_re, wn_re = (scratch((_d._Fcr, _d._Fw), dtype=_T) for _ in range(2))
        wp_im, wn_im = (scratch((_d._Fci, _d._Fw), dtype=_T) for _ in range(2))
        se, so = (scratch((_d._Fw,), dtype=_T) for _ in range(2))
        rad_sets = (
            (
                _d._n_ch_re_cl, rad_ev_re, rad_ec_re, rad_ov_re, rad_oc_re,
                wp_re, wn_re,
            ),
            (
                _d._n_ch_im_cl, rad_ev_im, rad_ec_im, rad_ov_im, rad_oc_im,
                wp_im, wn_im,
            ),
        )
        az_sets = (
            (_d._n_ch_re_cl, az_m2e_re, wp_re, wn_re, ep_re, en_re),
            (_d._n_ch_im_cl, az_m2e_im, wp_im, wn_im, ep_im, en_im),
        )
        for j in ring_modes.dom:
            for ch_dim, r_ev, r_ec, r_ov, r_oc, wp_b, wn_b in rad_sets:
                for ch in _F.loop(ch_dim):
                    for w0 in _F.loop(_W):
                        se[w0], so[w0] = 0.0, 0.0
                    for ke in _F.loop(_d._n_ke_cl):
                        rv, col = let(r_ev[j, ch, ke]), let(r_ec[ch, ke])
                        for w in _F.loop(_W):
                            se[w] += rv * m_use[bt, col, w]
                    for ko in _F.loop(_d._n_ko_cl):
                        rv, col = let(r_ov[j, ch, ko]), let(r_oc[ch, ko])
                        for w in _F.loop(_W):
                            so[w] += rv * m_use[bt, col, w]
                    for w1 in _F.loop(_W):
                        wp_b[ch, w1], wn_b[ch, w1] = se[w1] + so[w1], se[w1] - so[w1]
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for ch_dim, az_m, wp_b, wn_b, ep_o, en_o in az_sets:
                    for w0 in _F.loop(_W):
                        se[w0], so[w0] = 0.0, 0.0
                    for ch in _F.loop(ch_dim):
                        av = let(az_m[e, ch])
                        for w in _F.loop(_W):
                            se[w] += av * wp_b[ch, w]
                            so[w] += av * wn_b[ch, w]
                    for w1 in _F.loop(_W):
                        ep_o[bt, w1, e], en_o[bt, w1, e] = se[w1], so[w1]


@kernel
def fmm3d_real_e2e_nd_kernel(
    ep_re: _d._AndSE, ep_im: _d._AndSE, en_re: _d._AndSE, en_im: _d._AndSE,
    shift_pos_re: _AShP, shift_pos_im: _AShP,
    shift_neg_re: _AShN, shift_neg_im: _AShN,
    pos_sidx: _APosS, pos_cid: _APosC, neg_sidx: _ANegS, neg_cid: _ANegC,
    vp_re: _d._AndTE, vp_im: _d._AndTE, vn_re: _d._AndTE, vn_im: _d._AndTE,
):
    """Batched multi-``nd`` 3D plane-wave E2E cone shift accumulation."""
    cones = (
        (pos_sidx, pos_cid, ep_re, ep_im, shift_pos_re, shift_pos_im, vp_re, vp_im),
        (neg_sidx, neg_cid, en_re, en_im, shift_neg_re, shift_neg_im, vn_re, vn_im),
    )
    for ti in pos_sidx.dom:
        for d in _F.loop(_d._nd_cl):
            for e0 in _F.loop(_d._n_exp_cl):
                vp_re[d, ti, e0], vp_im[d, ti, e0] = 0.0, 0.0
                vn_re[d, ti, e0], vn_im[d, ti, e0] = 0.0, 0.0
            for s_idx, c_idx, er_a, ei_a, sr_a, si_a, vr_o, vi_o in cones:
                for kp in s_idx.dom[ti]:
                    si, ci = let(s_idx[ti, kp]), let(c_idx[ti, kp])
                    for e in _F.loop(_d._n_exp_cl):
                        rr, ri = _cm(
                            let(er_a[d, si, e]), let(ei_a[d, si, e]),
                            let(sr_a[ci, e]), let(si_a[ci, e]),
                        )
                        vr_o[d, ti, e] += rr
                        vi_o[d, ti, e] += ri


@kernel
def fmm3d_real_e2l_nd_kernel(
    vp_re: _d._AbtE, vp_im: _d._AbtE, vn_re: _d._AbtE, vn_im: _d._AbtE,
    ring_modes: _ARing, az_e2l_re: _A[_d._Fexp, _d._Fcr, _T],
    az_e2l_im_pad: _A[_d._Fexp, _d._Fcr, _T],
    rad_e2l_val: _A[_d._Fsh, _d._Flam, _T],
    sh_slot: _A[_d._Fsh, _F[4]], sh_c: _A[_d._Fsh, _d._Fcr], l_rot: _d._AbtSh,
):
    """Fused branchless SIMD-batched (``W=4``) 3D plane-wave E2L."""
    for bt in _F.loop(_d._n_bt_cl):
        t_buf = scratch((_F[4], _d._Fcr, _d._Flam, _d._Fw), dtype=_T)
        ev_r, od_r, ev_i, od_i, acc = (
            scratch((_d._Fw,), dtype=_T) for _ in range(5)
        )
        for sl0 in _F.loop(4):
            for c0 in _F.loop(_d._n_ch_re_cl):
                for j0 in _F.loop(_d._n_lam_cl):
                    for w0 in _F.loop(_W):
                        t_buf[sl0, c0, j0, w0] = 0.0
        for j in ring_modes.dom:
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for w in _F.loop(_W):
                    pr, nr = vp_re[bt, w, e], vn_re[bt, w, e]
                    pi, ni = vp_im[bt, w, e], vn_im[bt, w, e]
                    ev_r[w], od_r[w] = pr + nr, pr - nr
                    ev_i[w], od_i[w] = pi + ni, pi - ni
                for c in _F.loop(_d._n_ch_re_cl):
                    ar, ai = let(az_e2l_re[e, c]), let(az_e2l_im_pad[e, c])
                    for w in _F.loop(_W):
                        t_buf[0, c, j, w] += ar * ev_r[w]
                        t_buf[1, c, j, w] += ar * od_r[w]
                        t_buf[2, c, j, w] += ai * ev_i[w]
                        t_buf[3, c, j, w] += ai * od_i[w]
        for sh in _F.loop(_d._n_sh_cl):
            sl, ch = let(sh_slot[sh]), let(sh_c[sh])
            for w0 in _F.loop(_W):
                acc[w0] = 0.0
            for j in _F.loop(_d._n_lam_cl):
                rv = let(rad_e2l_val[sh, j])
                for w in _F.loop(_W):
                    acc[w] += rv * t_buf[sl, ch, j, w]
            for w1 in _F.loop(_W):
                l_rot[bt, sh, w1] = acc[w1]


@kernel
def fmm3d_helm_m2m_octant_kernel(
    child_r: _d._Abx8Sh, child_i: _d._Abx8Sh, sgn_tbl: _A8Sh, wh_mat: _A88,
    par_mask: _A8Sh, t_re: _d._ASh2, t_im: _d._ASh2,
    out_r: _d._AbxSh, out_i: _d._AbxSh,
):
    """3D Helmholtz octant M2M via Walsh-Hadamard butterfly."""
    for b in out_r.dom:
        for d in out_r.dom[0]:
            for c in t_re.dom[0]:
                fr, fi = (scratch((_F[8],), dtype=_T) for _ in range(2))
                for p_o in _F.loop(8):
                    fr[p_o], fi[p_o] = 0.0, 0.0
                for q_o in _F.loop(8):
                    sg = sgn_tbl[q_o, c]
                    sr = let(sg * child_r[b, q_o, d, c])
                    si = let(sg * child_i[b, q_o, d, c])
                    for p_o in _F.loop(8):
                        w = let(wh_mat[p_o, q_o])
                        fr[p_o] += w * sr
                        fi[p_o] += w * si
                for r in t_re.dom:
                    pr = scratch((_F[2],), dtype=_T)
                    pr[0], pr[1] = 0.0, 0.0
                    for p_o in _F.loop(8):
                        pm = let(par_mask[p_o, r])
                        pr[0] += pm * fr[p_o]
                        pr[1] += pm * fi[p_o]
                    vr, vi = _cm(let(t_re[r, c]), let(t_im[r, c]), pr[0], pr[1])
                    out_r[b, d, r] += vr
                    out_i[b, d, r] += vi


@kernel
def fmm3d_helm_l2l_octant_kernel(
    par_r: _d._AbxSh, par_i: _d._AbxSh, sgn_tbl: _A8Sh, wh_mat: _A88,
    par_mask: _A8Sh, t_re: _d._ASh2, t_im: _d._ASh2,
    child_r: _d._Abx8Sh, child_i: _d._Abx8Sh,
):
    """3D Helmholtz octant L2L via Walsh-Hadamard butterfly."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for c in t_re.dom[0]:
                fr, fi = (scratch((_F[8],), dtype=_T) for _ in range(2))
                for p_o in _F.loop(8):
                    fr[p_o], fi[p_o] = 0.0, 0.0
                for r in t_re.dom:
                    vr, vi = _cm_let(
                        let(t_re[r, c]), let(t_im[r, c]),
                        let(par_r[b, d, r]), let(par_i[b, d, r]),
                    )
                    for p_o in _F.loop(8):
                        pm = let(par_mask[p_o, r])
                        fr[p_o] += pm * vr
                        fi[p_o] += pm * vi
                for q_o in _F.loop(8):
                    acc = scratch((_F[2],), dtype=_T)
                    acc[0], acc[1] = 0.0, 0.0
                    for p_o in _F.loop(8):
                        acc[0] += wh_mat[q_o, p_o] * fr[p_o]
                        acc[1] += wh_mat[q_o, p_o] * fi[p_o]
                    sg = sgn_tbl[q_o, c]
                    child_r[b, q_o, d, c] += sg * acc[0]
                    child_i[b, q_o, d, c] += sg * acc[1]


@kernel
def fmm3d_helm_m2e_kernel(
    src_r: _A[_d._Fas, _d._Fsh, _T], src_i: _A[_d._Fas, _d._Fsh, _T],
    rad_ev_re: _AHreV, rad_ev_im: _AHreV, rad_ec: _AHreC,
    rad_ov_re: _AHroV, rad_ov_im: _AHroV, rad_oc: _AHroC,
    ring_modes: _ARing, az_even: _A[_d._Fexp, _d._Fev, _T],
    az_odd: _A[_d._Fexp, _d._Fod, _T],
    ep_r: _d._As2E, ep_i: _d._As2E, en_r: _d._As2E, en_i: _d._As2E,
):
    """L1-hot per-ring 3D complex Helmholtz plane-wave M2E."""
    for si in src_r.dom:
        up_r, up_i, dn_r, dn_i = (scratch((_d._Aeo,), dtype=_T) for _ in range(4))
        acc_r, acc_a = scratch((_F[4],), dtype=_T), scratch((_F[8],), dtype=_T)
        for j in ring_modes.dom:
            for ch in rad_ec.dom:
                for c0 in _F.loop(4):
                    acc_r[c0] = 0.0
                for off, rc, rvr, rvi in (
                    (0, rad_ec, rad_ev_re, rad_ev_im),
                    (2, rad_oc, rad_ov_re, rad_ov_im),
                ):
                    for k in rc.dom[0]:
                        col = let(rc[ch, k])
                        pr, pi = _cm(
                            let(rvr[ch, j, k]), let(rvi[ch, j, k]),
                            let(src_r[si, col]), let(src_i[si, col]),
                        )
                        acc_r[off] += pr
                        acc_r[off + 1] += pi
                up_r[ch], up_i[ch] = acc_r[0] + acc_r[2], acc_r[1] + acc_r[3]
                dn_r[ch], dn_i[ch] = acc_r[0] - acc_r[2], acc_r[1] - acc_r[3]
            for m_loc in ring_modes.dom[j]:
                m = let(ring_modes[j, m_loc])
                for c0 in _F.loop(8):
                    acc_a[c0] = 0.0
                for ce in az_even.dom[0]:
                    av = let(az_even[m, ce])
                    for k, arr in ((0, up_r), (1, up_i), (4, dn_r), (5, dn_i)):
                        acc_a[k] += av * arr[ce]
                for co in az_odd.dom[0]:
                    av, ix = let(az_odd[m, co]), _d._n_ch_ev_cl + co
                    for k, arr in ((2, up_r), (3, up_i), (6, dn_r), (7, dn_i)):
                        acc_a[k] += av * arr[ix]
                ep_r[si, 0, m] = acc_a[0] + acc_a[2]
                ep_i[si, 0, m] = acc_a[1] + acc_a[3]
                ep_r[si, 1, m] = acc_a[0] - acc_a[2]
                ep_i[si, 1, m] = acc_a[1] - acc_a[3]
                en_r[si, 0, m] = acc_a[4] + acc_a[6]
                en_i[si, 0, m] = acc_a[5] + acc_a[7]
                en_r[si, 1, m] = acc_a[4] - acc_a[6]
                en_i[si, 1, m] = acc_a[5] - acc_a[7]


@kernel
def fmm3d_helm_e2e_kernel(
    ep_r: _d._As2E, ep_i: _d._As2E, en_r: _d._As2E, en_i: _d._As2E,
    sp_pos_r: _AShP, sp_pos_i: _AShP, sp_neg_r: _AShP, sp_neg_i: _AShP,
    sn_pos_r: _AShN, sn_pos_i: _AShN, sn_neg_r: _AShN, sn_neg_i: _AShN,
    pos_sidx: _APosS, pos_cid: _APosC, neg_sidx: _ANegS, neg_cid: _ANegC,
    ap_r: _d._At2E, ap_i: _d._At2E, an_r: _d._At2E, an_i: _d._At2E,
):
    """3D complex Helmholtz 2-half-circle cone shift E2E accumulation."""
    cones = (
        (
            pos_sidx, pos_cid, ep_r, ep_i,
            sp_pos_r, sp_pos_i, sp_neg_r, sp_neg_i, ap_r, ap_i,
        ),
        (
            neg_sidx, neg_cid, en_r, en_i,
            sn_pos_r, sn_pos_i, sn_neg_r, sn_neg_i, an_r, an_i,
        ),
    )
    for ti in pos_sidx.dom:
        for h0 in _F.loop(2):
            for m0 in _F.loop(_d._n_exp_cl):
                ap_r[ti, h0, m0], ap_i[ti, h0, m0] = 0.0, 0.0
                an_r[ti, h0, m0], an_i[ti, h0, m0] = 0.0, 0.0
        for s_idx, c_idx, er_a, ei_a, pr_a, pi_a, nr_a, ni_a, ar_o, ai_o in cones:
            for kp in s_idx.dom[ti]:
                si, ci = let(s_idx[ti, kp]), let(c_idx[ti, kp])
                for m in _F.loop(_d._n_exp_cl):
                    for h, tr_a, ti_a in ((0, pr_a, pi_a), (1, nr_a, ni_a)):
                        rr, ri = _cm(
                            let(tr_a[ci, m]), let(ti_a[ci, m]),
                            let(er_a[si, h, m]), let(ei_a[si, h, m]),
                        )
                        ar_o[ti, h, m] += rr
                        ai_o[ti, h, m] += ri


@kernel
def fmm3d_helm_e2l_kernel(
    ap_r: _d._At2E, ap_i: _d._At2E, an_r: _d._At2E, an_i: _d._At2E,
    ring_modes: _ARing, az_even: _A[_d._Fexp, _d._Fev, _T],
    az_odd: _A[_d._Fexp, _d._Fod, _T],
    az_w_r: _A[_d._Fexp, _T], az_w_i: _A[_d._Fexp, _T],
    rad_r: _A[_d._Fsh, _d._Flam, _T], rad_i: _A[_d._Fsh, _d._Flam, _T],
    sh_to_ch: _A[_d._Fsh, _d._Aeo], sh_z_par: _A[_d._Fsh, _T], inv_h: _T,
    loc_r: _A[_d._Fat, _d._Fsh, _T], loc_i: _A[_d._Fat, _d._Fsh, _T],
):
    """L1-hot per-ring 3D complex Helmholtz plane-wave E2L back-projection."""
    for ti in ap_r.dom:
        cp_r, cp_i, cn_r, cn_i = (scratch((_d._Aeo,), dtype=_T) for _ in range(4))
        for mu0 in sh_to_ch.dom:
            loc_r[ti, mu0], loc_i[ti, mu0] = 0.0, 0.0
        for j in ring_modes.dom:
            for ch0 in _F.loop(_d._n_ch_ev_cl + _d._n_ch_od_cl):
                cp_r[ch0], cp_i[ch0], cn_r[ch0], cn_i[ch0] = 0.0, 0.0, 0.0, 0.0
            for m_loc in ring_modes.dom[j]:
                m = let(ring_modes[j, m_loc])
                wr, wi = let(az_w_r[m]), let(az_w_i[m])
                p0r, p1r = ap_r[ti, 0, m], ap_r[ti, 1, m]
                p0i, p1i = ap_i[ti, 0, m], ap_i[ti, 1, m]
                n0r, n1r = an_r[ti, 0, m], an_r[ti, 1, m]
                n0i, n1i = an_i[ti, 0, m], an_i[ti, 1, m]
                wpev_r, wpev_i = _cm_let(wr, wi, let(p0r + p1r), let(p0i + p1i))
                wpod_r, wpod_i = _cm_let(wr, wi, let(p0r - p1r), let(p0i - p1i))
                wnev_r, wnev_i = _cm_let(wr, wi, let(n0r + n1r), let(n0i + n1i))
                wnod_r, wnod_i = _cm_let(wr, wi, let(n0r - n1r), let(n0i - n1i))
                for ce in az_even.dom[0]:
                    av = let(az_even[m, ce])
                    cp_r[ce] += av * wpev_r
                    cp_i[ce] += av * wpev_i
                    cn_r[ce] += av * wnev_r
                    cn_i[ce] += av * wnev_i
                for co in az_odd.dom[0]:
                    av, ix = let(az_odd[m, co]), _d._n_ch_ev_cl + co
                    cp_r[ix] += av * wpod_r
                    cp_i[ix] += av * wpod_i
                    cn_r[ix] += av * wnod_r
                    cn_i[ix] += av * wnod_i
            for mu in sh_to_ch.dom:
                ch, zp = let(sh_to_ch[mu]), let(sh_z_par[mu])
                vr, vi = _cm(
                    let(rad_r[mu, j]), let(rad_i[mu, j]),
                    let(cp_r[ch] + zp * cn_r[ch]), let(cp_i[ch] + zp * cn_i[ch]),
                )
                loc_r[ti, mu] += inv_h * vr
                loc_i[ti, mu] += inv_h * vi
