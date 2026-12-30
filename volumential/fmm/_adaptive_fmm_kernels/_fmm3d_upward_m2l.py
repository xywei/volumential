# SPDX-License-Identifier: MIT
"""3D adaptive FMM P2M, M2M, L2L, Wigner rotation, and 6-cone M2L kernels."""

from __future__ import annotations

from loopty import Arr, Distinct, Fin, kernel, let, reduce_sum, scratch
from loopty.math import sqrt, where

from volumential.fmm._adaptive_fmm_kernels._common import (
    _cone_neg_af,
    _cone_pos_af,
    _emit_eval_sh_2d_to_flat,
    _emit_reduced_bessel_i_3d_cf,
    _leaf_pts_af,
    _n_act_af,
    _n_act_s_af,
    _n_act_t_af,
    _n_boxes_af,
    _n_bw_af,
    _n_ch_af,
    _n_ch_im_af,
    _n_ch_re_af,
    _n_cneg_af,
    _n_cpos_af,
    _n_exp_af,
    _n_ke_af,
    _n_ko_af,
    _n_lam_af,
    _n_leaves_af,
    _n_mil_af,
    _n_ord1_af,
    _n_ord_af,
    _n_sh_af,
    _ring_modes_af,
    _T_af,
)


# ---------------------------------------------------------------------------
# 4. 3D Adaptive Far-Field Kernels (P2M, M2M, L2L, 6-Cone M2L, L3, L4, L2P)
# ---------------------------------------------------------------------------


@kernel
def fmm3d_p2m_laplace_chg_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    z: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Fast 3D adaptive Laplace charge ``P2M`` using direct affine 2D scratch."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mp_c = scratch((p_dom, p_dom), dtype=_T_af)
        mp_s = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)

        for n0 in p_dom:
            for m0 in p_dom:
                mp_c[n0, m0] = 0.0
                mp_s[n0, m0] = 0.0

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])

        for i in x.dom[li]:
            xh = let((x[li, i] - cbx) * ih)
            yh = let((y[li, i] - cby) * ih)
            zh = let((z[li, i] - cbz) * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)
            qi = let(q[li, i])

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                w_m = let(where(m == 0, qi, qi * sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                mp_c[m, m] += w_m * cm[m]
                mp_s[m, m] += w_m * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        mp_c[n, m] += w_m * c_n[n + 1]
                        mp_s[n, m] += w_m * s_n[n + 1]

        for n1 in p_dom:
            mp_out[b, sh_cos_idx[n1, 0]] += mp_c[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    mp_out[b, sh_cos_idx[n1, m1_idx + 1]] += mp_c[n1, m1_idx + 1]
                    mp_out[b, sh_sin_idx[n1, m1_idx + 1]] += mp_s[n1, m1_idx + 1]


@kernel
def fmm3d_apply_diff_add_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    mx_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    my_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    mz_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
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
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Apply fixed-width Schmidt ``Dx, Dy, Dz`` to dipole moments into ``mp_out``."""
    for li in inv_h.dom:
        b = let(leaf_box[li])
        ih = let(inv_h[li])
        for mu in dx_v0.dom:
            mp_out[b, mu] += ih * (
                (dx_v0[mu] * mx_in[b, dx_c0[mu]] + dx_v1[mu] * mx_in[b, dx_c1[mu]])
                + (dy_v0[mu] * my_in[b, dy_c0[mu]] + dy_v1[mu] * my_in[b, dy_c1[mu]])
                + (dz_v0[mu] * mz_in[b, dz_c0[mu]])
            )


@kernel
def fmm3d_p2m_yukawa_chg_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    z: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Fast 3D adaptive Yukawa charge ``P2M`` via ratio-CF ``f_n``."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mp_c = scratch((p_dom, p_dom), dtype=_T_af)
        mp_s = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        fn = scratch((p_dom,), dtype=_T_af)
        ratio = scratch((Fin[_n_mil_af + 1],), dtype=_T_af)

        for n0 in p_dom:
            for m0 in p_dom:
                mp_c[n0, m0] = 0.0
                mp_s[n0, m0] = 0.0

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])

        for i in x.dom[li]:
            dx = let(x[li, i] - cbx)
            dy = let(y[li, i] - cby)
            dz = let(z[li, i] - cbz)
            xh = let(dx * ih)
            yh = let(dy * ih)
            zh = let(dz * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)
            qi = let(q[li, i])

            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_3d_cf(
                kappa * r_phys, miller_c, ratio, fn, ord_dom, miller_c.dom
            )

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                w_m = let(where(m == 0, qi, qi * sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                mp_c[m, m] += (w_m * fn[m]) * cm[m]
                mp_s[m, m] += (w_m * fn[m]) * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        mp_c[n, m] += (w_m * fn[n]) * c_n[n + 1]
                        mp_s[n, m] += (w_m * fn[n]) * s_n[n + 1]

        for n1 in p_dom:
            mp_out[b, sh_cos_idx[n1, 0]] += mp_c[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    mp_out[b, sh_cos_idx[n1, m1_idx + 1]] += mp_c[n1, m1_idx + 1]
                    mp_out[b, sh_sin_idx[n1, m1_idx + 1]] += mp_s[n1, m1_idx + 1]


@kernel
def fmm3d_p2m_yukawa_full_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    gamma2_arr: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    z: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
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
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D adaptive Yukawa ``P2M`` with charges + dipoles via ratio-CF ``f_n``."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        sh_dom = dx_v0.dom
        hc = scratch((p_dom, p_dom), dtype=_T_af)
        hs = scratch((p_dom, p_dom), dtype=_T_af)
        h_buf = scratch((sh_dom,), dtype=_T_af)
        mp_l = scratch((sh_dom,), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        fn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        ratio = scratch((Fin[_n_mil_af + 1],), dtype=_T_af)

        for mu0 in sh_dom:
            mp_l[mu0] = 0.0

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])
        g2 = let(gamma2_arr[li])

        for i in x.dom[li]:
            dx = let(x[li, i] - cbx)
            dy = let(y[li, i] - cby)
            dz = let(z[li, i] - cbz)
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
            qi = let(w_chg * q[li, i])
            dpx = let(w_dip * dx_d[li, i] * ih)
            dpy = let(w_dip * dy_d[li, i] * ih)
            dpz = let(w_dip * dz_d[li, i] * ih)
            ddotx = let(dpx * xh + dpy * yh + dpz * zh)
            for mu in sh_dom:
                n_deg = let(deg_of_sh[mu])
                fn_n = let(fn[n_deg])
                hv = let(h_buf[mu])
                dhx = let(
                    dx_v0[mu] * h_buf[dx_c0[mu]] + dx_v1[mu] * h_buf[dx_c1[mu]]
                )
                dhy = let(
                    dy_v0[mu] * h_buf[dy_c0[mu]] + dy_v1[mu] * h_buf[dy_c1[mu]]
                )
                dhz = let(dz_v0[mu] * h_buf[dz_c0[mu]])
                rad_d = let((g2 * inv_2n3[n_deg]) * fn_next[n_deg] * ddotx)
                mp_l[mu] += (
                    (qi * fn_n + rad_d) * hv
                    + fn_n * (dpx * dhx + dpy * dhy + dpz * dhz)
                )

        for mu1 in sh_dom:
            mp_out[b, mu1] += mp_l[mu1]


@kernel
def fmm3d_m2m_level_kernel(
    par_boxes: Arr[Fin[_n_act_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    child_boxes: Arr[Fin[_n_act_af], Fin[8], Fin[_n_boxes_af]],  # pyright: ignore
    child_mask: Arr[Fin[_n_act_af], Fin[8], _T_af],  # pyright: ignore
    wh8: Arr[Fin[8], Fin[8], _T_af],  # pyright: ignore
    xor8: Arr[Fin[8], Fin[8], Fin[8]],  # pyright: ignore
    parities: Arr[Fin[_n_sh_af], Fin[8]],  # pyright: ignore
    t_m2m: Arr[Fin[_n_sh_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    mp_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D Walsh--Hadamard 8-child butterfly ``M2M`` for one tree level."""
    for bi in par_boxes.dom:
        b = let(par_boxes[bi])
        sh_dom = parities.dom
        m_hat = scratch((Fin[8], sh_dom), dtype=_T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                m_hat[s0, nu0] = 0.0
        for q in Fin.loop(8):
            cm_w = let(child_mask[bi, q])
            c_box = let(child_boxes[bi, q])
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
    par_boxes: Arr[Fin[_n_act_af], Fin[_n_boxes_af]],  # pyright: ignore
    wh8: Arr[Fin[8], Fin[8], _T_af],  # pyright: ignore
    xor8: Arr[Fin[8], Fin[8], Fin[8]],  # pyright: ignore
    parities: Arr[Fin[_n_sh_af], Fin[8]],  # pyright: ignore
    t_m2m: Arr[Fin[_n_sh_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    child_loc_out: Arr[Fin[_n_act_af], Fin[8], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D Walsh--Hadamard 8-child butterfly ``L2L`` transpose for one level."""
    for bi in par_boxes.dom:
        b = let(par_boxes[bi])
        sh_dom = parities.dom
        l_hat = scratch((Fin[8], sh_dom), dtype=_T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                l_hat[s0, nu0] = 0.0
        for mu in sh_dom:
            pv = let(loc_in[b, mu])
            p_mu = let(parities[mu])
            for nu in sh_dom:
                s = let(xor8[p_mu, parities[nu]])
                l_hat[s, nu] += pv * t_m2m[mu, nu]
        for q in Fin.loop(8):
            for nu1 in sh_dom:
                child_loc_out[bi, q, nu1] = reduce_sum(
                    wh8[s1, q] * l_hat[s1, nu1] for s1 in Fin.loop(8)
                )


@kernel
def fmm3d_wigner_rot_kernel(
    w_pack: Arr[Fin[_n_sh_af], Fin[_n_bw_af], _T_af],  # pyright: ignore
    w_col_idx: Arr[Fin[_n_sh_af], Fin[_n_bw_af], Fin[_n_sh_af]],  # pyright: ignore
    src: Arr[Fin[_n_act_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    dst: Arr[Fin[_n_act_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Batched block-diagonal Wigner axis rotation ``dst = W @ src``."""
    for bi in dst.dom:
        for r in w_pack.dom:
            dst[bi, r] = reduce_sum(
                w_pack[r, k] * src[bi, w_col_idx[r, k]] for k in w_pack.dom[0]
            )


@kernel
def fmm3d_m2e_rad_kernel(
    m_use: Arr[Fin[_n_act_s_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    rad_even_val: Arr[Fin[_n_ch_af], Fin[_n_lam_af], Fin[_n_ke_af], _T_af],  # pyright: ignore
    rad_even_col: Arr[Fin[_n_ch_af], Fin[_n_ke_af], Fin[_n_sh_af]],  # pyright: ignore
    rad_odd_val: Arr[Fin[_n_ch_af], Fin[_n_lam_af], Fin[_n_ko_af], _T_af],  # pyright: ignore
    rad_odd_col: Arr[Fin[_n_ch_af], Fin[_n_ko_af], Fin[_n_sh_af]],  # pyright: ignore
    wp: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    wn: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
):
    """3D plane-wave M2E radial even/odd contraction into ``(wp, wn)``."""
    for si in wp.dom:
        for ch in rad_even_val.dom:
            for j in rad_even_val.dom[0]:
                se = let(
                    reduce_sum(
                        rad_even_val[ch, j, ke] * m_use[si, rad_even_col[ch, ke]]
                        for ke in rad_even_col.dom[0]
                    )
                )
                so = let(
                    reduce_sum(
                        rad_odd_val[ch, j, ko] * m_use[si, rad_odd_col[ch, ko]]
                        for ko in rad_odd_col.dom[0]
                    )
                )
                wp[si, j, ch] = se + so
                wn[si, j, ch] = se - so


@kernel
def fmm3d_m2e_az_kernel(
    wp_re: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_re_af], _T_af],  # pyright: ignore
    wp_im: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_im_af], _T_af],  # pyright: ignore
    wn_re: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_re_af], _T_af],  # pyright: ignore
    wn_im: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_im_af], _T_af],  # pyright: ignore
    ring_of_mode: Arr[Fin[_n_exp_af], Fin[_n_lam_af]],  # pyright: ignore
    az_m2e_re: Arr[Fin[_n_exp_af], Fin[_n_ch_re_af], _T_af],  # pyright: ignore
    az_m2e_im: Arr[Fin[_n_exp_af], Fin[_n_ch_im_af], _T_af],  # pyright: ignore
    ep_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    ep_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
):
    """3D plane-wave M2E azimuthal projection into ``(ep, en)``."""
    for si in ep_re.dom:
        for e in ring_of_mode.dom:
            j = let(ring_of_mode[e])
            ep_re[si, e] = reduce_sum(
                az_m2e_re[e, cr] * wp_re[si, j, cr] for cr in az_m2e_re.dom[0]
            )
            en_re[si, e] = reduce_sum(
                az_m2e_re[e, cr] * wn_re[si, j, cr] for cr in az_m2e_re.dom[0]
            )
            ep_im[si, e] = reduce_sum(
                az_m2e_im[e, ci] * wp_im[si, j, ci] for ci in az_m2e_im.dom[0]
            )
            en_im[si, e] = reduce_sum(
                az_m2e_im[e, ci] * wn_im[si, j, ci] for ci in az_m2e_im.dom[0]
            )


@kernel
def fmm3d_e2e_cone_kernel(
    ep_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    ep_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_pos_re: Arr[Fin[_n_cpos_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_pos_im: Arr[Fin[_n_cpos_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_neg_re: Arr[Fin[_n_cneg_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_neg_im: Arr[Fin[_n_cneg_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    pos_sidx: Arr[Fin[_n_act_t_af], _cone_pos_af, Fin[_n_act_s_af]],  # pyright: ignore
    pos_cid: Arr[Fin[_n_act_t_af], _cone_pos_af, Fin[_n_cpos_af]],  # pyright: ignore
    neg_sidx: Arr[Fin[_n_act_t_af], _cone_neg_af, Fin[_n_act_s_af]],  # pyright: ignore
    neg_cid: Arr[Fin[_n_act_t_af], _cone_neg_af, Fin[_n_cneg_af]],  # pyright: ignore
    vp_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vp_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
):
    """3D plane-wave E2E cone shift accumulation for ``+/-`` axis pair."""
    for ti in vp_re.dom:
        for e0 in vp_re.dom[0]:
            vp_re[ti, e0] = 0.0
            vp_im[ti, e0] = 0.0
            vn_re[ti, e0] = 0.0
            vn_im[ti, e0] = 0.0
        for kp in pos_sidx.dom[ti]:
            si = let(pos_sidx[ti, kp])
            cid = let(pos_cid[ti, kp])
            for ep in vp_re.dom[0]:
                er = let(ep_re[si, ep])
                ei = let(ep_im[si, ep])
                sr = let(shift_pos_re[cid, ep])
                si_v = let(shift_pos_im[cid, ep])
                vp_re[ti, ep] += er * sr - ei * si_v
                vp_im[ti, ep] += er * si_v + ei * sr
        for kn in neg_sidx.dom[ti]:
            si_n = let(neg_sidx[ti, kn])
            cid_n = let(neg_cid[ti, kn])
            for en in vn_re.dom[0]:
                er = let(en_re[si_n, en])
                ei = let(en_im[si_n, en])
                sr = let(shift_neg_re[cid_n, en])
                si_v = let(shift_neg_im[cid_n, en])
                vn_re[ti, en] += er * sr - ei * si_v
                vn_im[ti, en] += er * si_v + ei * sr


@kernel
def fmm3d_e2l_az_kernel(
    vp_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vp_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_af], _ring_modes_af, Fin[_n_exp_af]],  # pyright: ignore
    az_e2l: Arr[Fin[_n_exp_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    ch_is_imag: Arr[Fin[_n_ch_af], _T_af],  # pyright: ignore
    t_ev: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    t_od: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
):
    """3D plane-wave E2L azimuthal adjoint ring contraction."""
    for ti in t_ev.dom:
        for j in ring_modes.dom:
            for ch0 in az_e2l.dom[0]:
                t_ev[ti, j, ch0] = 0.0
                t_od[ti, j, ch0] = 0.0
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                ev_r = let(vp_re[ti, e] + vn_re[ti, e])
                ev_i = let(vp_im[ti, e] + vn_im[ti, e])
                od_r = let(vp_re[ti, e] - vn_re[ti, e])
                od_i = let(vp_im[ti, e] - vn_im[ti, e])
                for ch in az_e2l.dom[0]:
                    a = let(az_e2l[e, ch])
                    is_re = ch_is_imag[ch] < 0.5
                    t_ev[ti, j, ch] += a * where(is_re, ev_r, ev_i)
                    t_od[ti, j, ch] += a * where(is_re, od_r, od_i)


@kernel
def fmm3d_e2l_rad_kernel(
    t_ev: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    t_od: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    rad_e2l_val: Arr[Fin[_n_sh_af], Fin[_n_lam_af], _T_af],  # pyright: ignore
    sh_to_ch: Arr[Fin[_n_sh_af], Fin[_n_ch_af]],  # pyright: ignore
    sh_z_par: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    l_rot: Arr[Fin[_n_act_t_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D plane-wave E2L radial contraction into local coefficients."""
    for ti in l_rot.dom:
        for sh in rad_e2l_val.dom:
            ch = let(sh_to_ch[sh])
            is_pos = sh_z_par[sh] > 0.0
            l_rot[ti, sh] = reduce_sum(
                rad_e2l_val[sh, j]
                * where(is_pos, t_ev[ti, j, ch], t_od[ti, j, ch])
                for j in rad_e2l_val.dom[0]
            )
