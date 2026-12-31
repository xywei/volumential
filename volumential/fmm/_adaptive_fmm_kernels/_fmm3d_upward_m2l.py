# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""3D adaptive FMM P2M, M2M, L2L, Wigner rotation, and 6-cone M2L kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import where

from volumential.fmm._adaptive_fmm_kernels import _common as _c


_F, _T = Fin, _c._T_af
_sh, _ch, _la = _F[_c._n_sh_af], _F[_c._n_ch_af], _F[_c._n_lam_af]
_as, _at, _ex = _F[_c._n_act_s_af], _F[_c._n_act_t_af], _F[_c._n_exp_af]
_AWh8, _AXor8 = Arr[_F[8], _F[8], _T], Arr[_F[8], _F[8], _F[8]]
_APar, _ASh2 = Arr[_sh, _F[8]], Arr[_sh, _sh, _T]
_AWsl, _ATsl = Arr[_as, _la, _ch, _T], Arr[_at, _la, _ch, _T]
_AWRe, _AWIm = (
    Arr[_as, _la, _F[_c._n_ch_re_af], _T], Arr[_as, _la, _F[_c._n_ch_im_af], _T],
)
_AShPos, _AShNeg = Arr[_F[_c._n_cpos_af], _ex, _T], Arr[_F[_c._n_cneg_af], _ex, _T]
_AReV, _AReC = Arr[_ch, _la, _F[_c._n_ke_af], _T], Arr[_ch, _F[_c._n_ke_af], _sh]
_ARoV, _ARoC = Arr[_ch, _la, _F[_c._n_ko_af], _T], Arr[_ch, _F[_c._n_ko_af], _sh]


def _emit_cone_accum(
    e_re: Any, e_im: Any, s_re: Any, s_im: Any,
    sidx: Any, cid_arr: Any, v_re: Any, v_im: Any, ti: Any,
) -> None:
    """Accumulate complex plane-wave cone shifts for one +/- axis direction."""
    for kp in sidx.dom[ti]:
        si, cid = let(sidx[ti, kp]), let(cid_arr[ti, kp])
        for ep in v_re.dom[0]:
            er, ei = let(e_re[si, ep]), let(e_im[si, ep])
            sr, si_v = let(s_re[cid, ep]), let(s_im[cid, ep])
            v_re[ti, ep] += er * sr - ei * si_v
            v_im[ti, ep] += er * si_v + ei * sr


@kernel
def fmm3d_p2m_chg_kernel(
    leaf_box: _c._AlBD, cx: _c._Al, cy: _c._Al, cz: _c._Al, inv_h: _c._Al,
    x: _c._Alp, y: _c._Alp, z: _c._Alp, q: _c._Alp,
    a_mat: _c._Aord2, b_mat: _c._Aord2, sec_c: _c._Aord, miller_c: _c._Amil,
    sh_cos_idx: _c._AordShI, sh_sin_idx: _c._AordShI,
    kappa: _c._Sc, mp_out: _c._AbSh, *, is_yukawa: Const[bool] = False,
):
    """Unified 3D adaptive Laplace/Yukawa charge ``P2M`` via 2D affine scratch."""
    for li in cx.dom:
        _c._emit_schmidt_leaf_body(
            li, let(leaf_box[li]), cx, cy, cz, let(inv_h[li]), x, y, z, q,
            a_mat, b_mat, sec_c, sh_cos_idx, sh_sin_idx, mp_out,
            miller_c=miller_c, kappa=kappa, is_yukawa=is_yukawa, add=True,
        )


@kernel
def fmm3d_apply_diff_add_kernel(
    leaf_box: _c._AlBD, inv_h: _c._Al,
    mx_in: _c._AbSh, my_in: _c._AbSh, mz_in: _c._AbSh,
    dx_c0: _c._AshI, dx_c1: _c._AshI, dx_v0: _c._Ash, dx_v1: _c._Ash,
    dy_c0: _c._AshI, dy_c1: _c._AshI, dy_v0: _c._Ash, dy_v1: _c._Ash,
    dz_c0: _c._AshI, dz_v0: _c._Ash, mp_out: _c._AbSh,
):
    """Apply fixed-width Schmidt ``Dx, Dy, Dz`` to dipole moments into ``mp_out``."""
    for li in inv_h.dom:
        b, ih = let(leaf_box[li]), let(inv_h[li])
        for mu in dx_v0.dom:
            tx = dx_v0[mu] * mx_in[b, dx_c0[mu]] + dx_v1[mu] * mx_in[b, dx_c1[mu]]
            ty = dy_v0[mu] * my_in[b, dy_c0[mu]] + dy_v1[mu] * my_in[b, dy_c1[mu]]
            mp_out[b, mu] += ih * (tx + ty + dz_v0[mu] * mz_in[b, dz_c0[mu]])


@kernel
def fmm3d_p2m_yukawa_full_kernel(
    leaf_box: _c._AlBD, cx: _c._Al, cy: _c._Al, cz: _c._Al, inv_h: _c._Al,
    gamma2_arr: _c._Al, x: _c._Alp, y: _c._Alp, z: _c._Alp, q: _c._Alp,
    dx_d: _c._Alp, dy_d: _c._Alp, dz_d: _c._Alp, a_mat: _c._Aord2, b_mat: _c._Aord2,
    sec_c: _c._Aord, miller_c: _c._Amil, sh_cos_idx: _c._AordShI,
    sh_sin_idx: _c._AordShI, deg_of_sh: _c._ADeg, inv_2n3: _c._Aord1,
    dx_c0: _c._AshI, dx_c1: _c._AshI, dx_v0: _c._Ash, dx_v1: _c._Ash,
    dy_c0: _c._AshI, dy_c1: _c._AshI, dy_v0: _c._Ash, dy_v1: _c._Ash,
    dz_c0: _c._AshI, dz_v0: _c._Ash, kappa: _c._Sc, w_chg: _c._Sc,
    w_dip: _c._Sc, mp_out: _c._AbSh,
):
    """3D adaptive Yukawa ``P2M`` with charges + dipoles via ratio-CF ``f_n``."""
    for li in cx.dom:
        _c._emit_yukawa_full_leaf(
            li, leaf_box, cx, cy, cz, inv_h, gamma2_arr, x, y, z, a_mat, b_mat,
            sec_c, miller_c, sh_cos_idx, sh_sin_idx, deg_of_sh, inv_2n3, dx_c0,
            dx_c1, dx_v0, dx_v1, dy_c0, dy_c1, dy_v0, dy_v1, dz_c0, dz_v0, kappa,
            mp_out, is_l2p=False, q=q, dx_d=dx_d, dy_d=dy_d, dz_d=dz_d,
            w_chg=w_chg, w_dip=w_dip,
        )


@kernel
def fmm3d_m2m_level_kernel(
    par_boxes: _c._AactBD,
    child_boxes: Arr[Fin[_c._n_act_af], Fin[8], Fin[_c._n_boxes_af]],
    child_mask: Arr[Fin[_c._n_act_af], Fin[8], _c._T_af],
    wh8: _AWh8, xor8: _AXor8, parities: _APar, t_m2m: _ASh2,
    mp_in: _c._AbSh, mp_out: _c._AbSh,
):
    """3D Walsh--Hadamard 8-child butterfly ``M2M`` for one tree level."""
    for bi in par_boxes.dom:
        b, sh_dom = let(par_boxes[bi]), parities.dom
        m_hat = scratch((Fin[8], sh_dom), dtype=_c._T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                m_hat[s0, nu0] = 0.0
        for q in Fin.loop(8):
            cm_w, c_box = let(child_mask[bi, q]), let(child_boxes[bi, q])
            for s in Fin.loop(8):
                w = let(cm_w * wh8[s, q])
                for nu in sh_dom:
                    m_hat[s, nu] += w * mp_in[c_box, nu]
        for mu in sh_dom:
            p_mu = let(parities[mu])
            mp_out[b, mu] += reduce_sum(
                t_m2m[mu, nu1] * m_hat[xor8[p_mu, parities[nu1]], nu1]
                for nu1 in sh_dom
            )


@kernel
def fmm3d_l2l_level_kernel(
    par_boxes: Arr[Fin[_c._n_act_af], Fin[_c._n_boxes_af]],
    wh8: _AWh8, xor8: _AXor8, parities: _APar, t_m2m: _ASh2, loc_in: _c._AbSh,
    child_loc_out: Arr[Fin[_c._n_act_af], Fin[8], Fin[_c._n_sh_af], _c._T_af],
):
    """3D Walsh--Hadamard 8-child butterfly ``L2L`` transpose for one level."""
    for bi in par_boxes.dom:
        b, sh_dom = let(par_boxes[bi]), parities.dom
        l_hat = scratch((Fin[8], sh_dom), dtype=_c._T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                l_hat[s0, nu0] = 0.0
        for mu in sh_dom:
            pv, p_mu = let(loc_in[b, mu]), let(parities[mu])
            for nu in sh_dom:
                l_hat[let(xor8[p_mu, parities[nu]]), nu] += pv * t_m2m[mu, nu]
        for q in Fin.loop(8):
            for nu1 in sh_dom:
                child_loc_out[bi, q, nu1] = reduce_sum(
                    wh8[s1, q] * l_hat[s1, nu1] for s1 in Fin.loop(8)
                )


@kernel
def fmm3d_wigner_rot_kernel(
    w_pack: Arr[Fin[_c._n_sh_af], Fin[_c._n_bw_af], _c._T_af],
    w_col_idx: Arr[Fin[_c._n_sh_af], Fin[_c._n_bw_af], Fin[_c._n_sh_af]],
    src: _c._AactSh, dst: _c._AactSh,
):
    """Batched block-diagonal Wigner axis rotation ``dst = W @ src``."""
    for bi in dst.dom:
        for r in w_pack.dom:
            dst[bi, r] = reduce_sum(
                w_pack[r, k] * src[bi, w_col_idx[r, k]] for k in w_pack.dom[0]
            )


@kernel
def fmm3d_m2e_rad_kernel(
    m_use: Arr[Fin[_c._n_act_s_af], Fin[_c._n_sh_af], _c._T_af],
    rad_even_val: _AReV, rad_even_col: _AReC, rad_odd_val: _ARoV, rad_odd_col: _ARoC,
    wp: _AWsl, wn: _AWsl,
):
    """3D plane-wave M2E radial even/odd contraction into ``(wp, wn)``."""
    for si in wp.dom:
        for ch in rad_even_val.dom:
            for j in rad_even_val.dom[0]:
                se = let(reduce_sum(
                    rad_even_val[ch, j, ke] * m_use[si, rad_even_col[ch, ke]]
                    for ke in rad_even_col.dom[0]
                ))
                so = let(reduce_sum(
                    rad_odd_val[ch, j, ko] * m_use[si, rad_odd_col[ch, ko]]
                    for ko in rad_odd_col.dom[0]
                ))
                wp[si, j, ch], wn[si, j, ch] = se + so, se - so


@kernel
def fmm3d_m2e_az_kernel(
    wp_re: _AWRe, wp_im: _AWIm, wn_re: _AWRe, wn_im: _AWIm,
    ring_of_mode: Arr[Fin[_c._n_exp_af], Fin[_c._n_lam_af]],
    az_m2e_re: Arr[Fin[_c._n_exp_af], Fin[_c._n_ch_re_af], _c._T_af],
    az_m2e_im: Arr[Fin[_c._n_exp_af], Fin[_c._n_ch_im_af], _c._T_af],
    ep_re: _c._AactSExp, ep_im: _c._AactSExp,
    en_re: _c._AactSExp, en_im: _c._AactSExp,
):
    """3D plane-wave M2E azimuthal projection into ``(ep, en)``."""
    dr, di = az_m2e_re.dom[0], az_m2e_im.dom[0]
    for si in ep_re.dom:
        for e in ring_of_mode.dom:
            j = let(ring_of_mode[e])
            ep_re[si, e] = reduce_sum(az_m2e_re[e, c] * wp_re[si, j, c] for c in dr)
            en_re[si, e] = reduce_sum(az_m2e_re[e, c] * wn_re[si, j, c] for c in dr)
            ep_im[si, e] = reduce_sum(az_m2e_im[e, c] * wp_im[si, j, c] for c in di)
            en_im[si, e] = reduce_sum(az_m2e_im[e, c] * wn_im[si, j, c] for c in di)


@kernel
def fmm3d_e2e_cone_kernel(
    ep_re: _c._AactSExp, ep_im: _c._AactSExp, en_re: _c._AactSExp,
    en_im: _c._AactSExp, shift_pos_re: _AShPos, shift_pos_im: _AShPos,
    shift_neg_re: _AShNeg, shift_neg_im: _AShNeg,
    pos_sidx: Arr[Fin[_c._n_act_t_af], _c._cone_pos_af, Fin[_c._n_act_s_af]],
    pos_cid: Arr[Fin[_c._n_act_t_af], _c._cone_pos_af, Fin[_c._n_cpos_af]],
    neg_sidx: Arr[Fin[_c._n_act_t_af], _c._cone_neg_af, Fin[_c._n_act_s_af]],
    neg_cid: Arr[Fin[_c._n_act_t_af], _c._cone_neg_af, Fin[_c._n_cneg_af]],
    vp_re: _c._AactTExp, vp_im: _c._AactTExp,
    vn_re: _c._AactTExp, vn_im: _c._AactTExp,
):
    """3D plane-wave E2E cone shift accumulation for ``+/-`` axis pair."""
    for ti in vp_re.dom:
        for e0 in vp_re.dom[0]:
            vp_re[ti, e0], vp_im[ti, e0] = 0.0, 0.0
            vn_re[ti, e0], vn_im[ti, e0] = 0.0, 0.0
        _emit_cone_accum(
            ep_re, ep_im, shift_pos_re, shift_pos_im, pos_sidx, pos_cid,
            vp_re, vp_im, ti,
        )
        _emit_cone_accum(
            en_re, en_im, shift_neg_re, shift_neg_im, neg_sidx, neg_cid,
            vn_re, vn_im, ti,
        )


@kernel
def fmm3d_e2l_az_kernel(
    vp_re: _c._AactTExp, vp_im: _c._AactTExp, vn_re: _c._AactTExp,
    vn_im: _c._AactTExp,
    ring_modes: Arr[Fin[_c._n_lam_af], _c._ring_modes_af, Fin[_c._n_exp_af]],
    az_e2l: Arr[Fin[_c._n_exp_af], Fin[_c._n_ch_af], _c._T_af],
    ch_is_imag: Arr[Fin[_c._n_ch_af], _c._T_af], t_ev: _ATsl, t_od: _ATsl,
):
    """3D plane-wave E2L azimuthal adjoint ring contraction."""
    for ti in t_ev.dom:
        for j in ring_modes.dom:
            for ch0 in az_e2l.dom[0]:
                t_ev[ti, j, ch0], t_od[ti, j, ch0] = 0.0, 0.0
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                pr, nr = vp_re[ti, e], vn_re[ti, e]
                pi, ni = vp_im[ti, e], vn_im[ti, e]
                ev_r, ev_i = let(pr + nr), let(pi + ni)
                od_r, od_i = let(pr - nr), let(pi - ni)
                for ch in az_e2l.dom[0]:
                    a, is_re = let(az_e2l[e, ch]), ch_is_imag[ch] < 0.5
                    t_ev[ti, j, ch] += a * where(is_re, ev_r, ev_i)
                    t_od[ti, j, ch] += a * where(is_re, od_r, od_i)


@kernel
def fmm3d_e2l_rad_kernel(
    t_ev: _ATsl, t_od: _ATsl,
    rad_e2l_val: Arr[Fin[_c._n_sh_af], Fin[_c._n_lam_af], _c._T_af],
    sh_to_ch: Arr[Fin[_c._n_sh_af], Fin[_c._n_ch_af]], sh_z_par: _c._Ash,
    l_rot: Arr[Fin[_c._n_act_t_af], Fin[_c._n_sh_af], _c._T_af],
):
    """3D plane-wave E2L radial contraction into local coefficients."""
    for ti in l_rot.dom:
        for sh in rad_e2l_val.dom:
            ch, is_pos = let(sh_to_ch[sh]), sh_z_par[sh] > 0.0
            l_rot[ti, sh] = reduce_sum(
                rad_e2l_val[sh, j] * where(is_pos, t_ev[ti, j, ch], t_od[ti, j, ch])
                for j in rad_e2l_val.dom[0]
            )
