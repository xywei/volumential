# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""3D adaptive FMM List-3 M2P, List-4 P2L, and L2P Loopty kernels."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, let, scratch

from volumential.fmm._adaptive_fmm_kernels import _common as _c


_ALoc4 = Arr[Fin[_c._n_leaves_af], Fin[4], Fin[_c._n_sh_af], _c._T_af]


@kernel
def fmm3d_list3_m2p_kernel(
    pair_ttile: Arr[Fin[_c._n_act_af], Fin[_c._n_ttiles_af]],
    pair_sbox: Arr[Fin[_c._n_act_af], Fin[_c._n_boxes_af]],
    tx: _c._Att, ty: _c._Att, tz: _c._Att,
    box_cx: _c._Ab, box_cy: _c._Ab, box_cz: _c._Ab, box_inv_h: _c._Ab,
    mp4: Arr[Fin[_c._n_boxes_af], Fin[4], Fin[_c._n_sh_af], _c._T_af],
    a_mat: _c._Aord2, b_mat: _c._Aord2, sec_c: _c._Aord, k_coef: _c._Aord,
    sh_cos_idx: _c._AordShI, sh_sin_idx: _c._AordShI, kappa: _c._Sc, scale: _c._Sc,
    pot_p: _c._AactT, gx_p: _c._AactT, gy_p: _c._AactT, gz_p: _c._AactT,
    *, is_yukawa: Const[bool] = False,
):
    """3D Cartesian List-3 ``M2P`` on flat ``(ttile, sbox)`` pairs via ``mp4``."""
    dt = _c._T_af
    for pid in pair_sbox.dom:
        p_dom, ord_dom = a_mat.dom, sec_c.dom
        mc, ms = (scratch((Fin[4], p_dom, p_dom), dtype=dt) for _ in range(2))
        cm, sm, c_n, s_n, rp_arr, gn = _c._alloc_cart_work(p_dom)
        acc, deg_s = scratch((Fin[5],), dtype=dt), scratch((Fin[4], p_dom), dtype=dt)
        ta, s = let(pair_ttile[pid]), let(pair_sbox[pid])
        scx, scy, scz = let(box_cx[s]), let(box_cy[s]), let(box_cz[s])
        ihs = let(box_inv_h[s])
        fac_p, fac_g = let(scale * ihs), let(scale * ihs * ihs)
        _c._emit_sh_unpack(
            mp4, s, sh_cos_idx, sh_sin_idx, mc, ms, p_dom, ord_dom, n_ch=4
        )
        for i in tx.dom[0]:
            ux, uy, uz = _c._emit_unit_vec_and_gn(
                let(tx[ta, i] - scx), let(ty[ta, i] - scy), let(tz[ta, i] - scz),
                ihs, k_coef, kappa, rp_arr, gn, p_dom, ord_dom, is_yukawa=is_yukawa,
            )
            for kd0 in Fin.loop(4):
                for nd0 in p_dom:
                    deg_s[kd0, nd0] = 0.0
            _c._emit_sh_l2p_eval(
                ux, uy, uz, None, a_mat, b_mat, sec_c, cm, sm, c_n, s_n,
                mc, ms, p_dom, ord_dom, deg_s, n_ch=4, per_deg=True,
            )
            for ka in Fin.loop(5):
                acc[ka] = 0.0
            for na in p_dom:
                d0, wd = let(deg_s[0, na]), let(gn[na + 1] * rp_arr[na + 2])
                acc[0] += (gn[na] * rp_arr[na]) * d0
                acc[4] += ((-2.0 * na - 1.0) * gn[na + 1] * rp_arr[na + 1]) * d0
                acc[1] += wd * deg_s[1, na]
                acc[2] += wd * deg_s[2, na]
                acc[3] += wd * deg_s[3, na]
            pot_p[pid, i] = fac_p * acc[0]
            gx_p[pid, i] = fac_g * (acc[1] + acc[4] * ux)
            gy_p[pid, i] = fac_g * (acc[2] + acc[4] * uy)
            gz_p[pid, i] = fac_g * (acc[3] + acc[4] * uz)


@kernel
def fmm3d_list4_p2l_kernel(
    pair_cx: _c._Aact, pair_cy: _c._Aact, pair_cz: _c._Aact, pair_inv_h: _c._Aact,
    pair_stile: Arr[Fin[_c._n_act_af], Fin[_c._n_stiles_af]],
    sx: _c._Ast, sy: _c._Ast, sz: _c._Ast,
    q: _c._Ast, dx_d: _c._Ast, dy_d: _c._Ast, dz_d: _c._Ast,
    a_mat: _c._Aord2, b_mat: _c._Aord2, sec_c: _c._Aord, k_coef: _c._Aord,
    sh_cos_idx: _c._AordShI, sh_sin_idx: _c._AordShI,
    kappa: _c._Sc, w_base: _c._Sc, w_rad: _c._Sc, w_shift: _c._Sc,
    loc_p: _c._AactSh, *, is_yukawa: Const[bool] = False,
):
    """3D Cartesian List-4 ``P2L`` on flat ``(tbox, stile)`` pairs."""
    dt = _c._T_af
    for pid in pair_stile.dom:
        p_dom, ord_dom = a_mat.dom, sec_c.dom
        lc, ls = (scratch((p_dom, p_dom), dtype=dt) for _ in range(2))
        cm, sm, c_n, s_n, rp_arr, gn = _c._alloc_cart_work(p_dom)
        wn = scratch((p_dom,), dtype=dt)
        for n0 in p_dom:
            for m0 in p_dom:
                lc[n0, m0], ls[n0, m0] = 0.0, 0.0
        bx, by, bz = let(pair_cx[pid]), let(pair_cy[pid]), let(pair_cz[pid])
        ihb, tb = let(pair_inv_h[pid]), let(pair_stile[pid])
        ih2 = let(ihb * ihb)
        for j in sx.dom[0]:
            ux, uy, uz = _c._emit_unit_vec_and_gn(
                let(sx[tb, j] - bx), let(sy[tb, j] - by), let(sz[tb, j] - bz),
                ihb, k_coef, kappa, rp_arr, gn, p_dom, ord_dom, is_yukawa=is_yukawa,
            )
            qj_b, qj_s = let(w_base * q[tb, j] * ihb), let(w_shift * q[tb, j] * ih2)
            du = dx_d[tb, j] * ux + dy_d[tb, j] * uy + dz_d[tb, j] * uz
            ddotu = let(w_rad * ih2 * du)
            for nw in p_dom:
                wn[nw] = (
                    qj_b * gn[nw] * rp_arr[nw]
                    + ((-2.0 * nw - 1.0) * gn[nw + 1] * rp_arr[nw + 1]) * ddotu
                    + qj_s * gn[nw + 1] * rp_arr[nw + 2]
                )
            _c._emit_sh_p2m_accum(
                ux, uy, uz, None, a_mat, b_mat, sec_c, cm, sm, c_n, s_n,
                lc, ls, p_dom, ord_dom, w_n=wn,
            )
        _c._emit_sh_pack(
            lc, ls, sh_cos_idx, sh_sin_idx, loc_p, pid, p_dom, ord_dom, add=False
        )


@kernel
def fmm3d_l2p_laplace_pg1_kernel(
    leaf_box: _c._AlB, cx: _c._Al, cy: _c._Al, cz: _c._Al, inv_h: _c._Al,
    tx: _c._Alp, ty: _c._Alp, tz: _c._Alp, loc_in: _c._AbSh,
    a_mat: _c._Aord2, b_mat: _c._Aord2, sec_c: _c._Aord,
    sh_cos_idx: _c._AordShI, sh_sin_idx: _c._AordShI,
    scale: _c._Sc, pot: _c._Alp,
):
    """Fast 3D adaptive Laplace ``L2P`` (potential only) via 2D affine scratch."""
    for li in cx.dom:
        _c._emit_schmidt_leaf_body(
            li, let(leaf_box[li]), cx, cy, cz, let(inv_h[li]), tx, ty, tz, loc_in,
            a_mat, b_mat, sec_c, sh_cos_idx, sh_sin_idx, pot,
            scale=scale, is_l2p=True,
        )


@kernel
def fmm3d_diff_t_pack_kernel(
    leaf_box: _c._AlB, loc_in: _c._AbSh,
    dxt_c0: _c._AshI, dxt_c1: _c._AshI, dxt_v0: _c._Ash, dxt_v1: _c._Ash,
    dyt_c0: _c._AshI, dyt_c1: _c._AshI, dyt_v0: _c._Ash, dyt_v1: _c._Ash,
    dzt_c0: _c._AshI, dzt_v0: _c._Ash, loc4_out: _ALoc4,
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
    cx: _c._Al, cy: _c._Al, cz: _c._Al, inv_h: _c._Al,
    tx: _c._Alp, ty: _c._Alp, tz: _c._Alp, loc4_in: _ALoc4,
    a_mat: _c._Aord2, b_mat: _c._Aord2, sec_c: _c._Aord,
    sh_cos_idx: _c._AordShI, sh_sin_idx: _c._AordShI, scale: _c._Sc,
    pot: _c._Alp, gx: _c._Alp, gy: _c._Alp, gz: _c._Alp,
):
    """Fast 3D Laplace ``L2P`` (pot+grad) via compact 4-channel 2D scratch."""
    dt = _c._T_af
    for li in cx.dom:
        p_dom, ord_dom = a_mat.dom, sec_c.dom
        lc, ls = (scratch((Fin[4], p_dom, p_dom), dtype=dt) for _ in range(2))
        cm, sm, c_n, s_n = _c._alloc_sh_work(p_dom, _c._n_ord1_af, dt)
        acc = scratch((Fin[4],), dtype=dt)
        _c._emit_sh_unpack(
            loc4_in, li, sh_cos_idx, sh_sin_idx, lc, ls, p_dom, ord_dom, n_ch=4
        )
        cbx, cby, cbz, ih = let(cx[li]), let(cy[li]), let(cz[li]), let(inv_h[li])
        sc_g = let(scale * ih)
        for i in tx.dom[li]:
            xh, yh = let((tx[li, i] - cbx) * ih), let((ty[li, i] - cby) * ih)
            zh = let((tz[li, i] - cbz) * ih)
            acc[0], acc[1], acc[2], acc[3] = 0.0, 0.0, 0.0, 0.0
            _c._emit_sh_l2p_eval(
                xh, yh, zh, let(xh * xh + yh * yh + zh * zh), a_mat, b_mat, sec_c,
                cm, sm, c_n, s_n, lc, ls, p_dom, ord_dom, acc, n_ch=4,
            )
            pot[li, i] += scale * acc[0]
            gx[li, i] += sc_g * acc[1]
            gy[li, i] += sc_g * acc[2]
            gz[li, i] += sc_g * acc[3]


@kernel
def fmm3d_l2p_yukawa_pg2_kernel(
    leaf_box: _c._AlB, cx: _c._Al, cy: _c._Al, cz: _c._Al, inv_h: _c._Al,
    gamma2_arr: _c._Al, tx: _c._Alp, ty: _c._Alp, tz: _c._Alp, loc_in: _c._AbSh,
    a_mat: _c._Aord2, b_mat: _c._Aord2, sec_c: _c._Aord, miller_c: _c._Amil,
    sh_cos_idx: _c._AordShI, sh_sin_idx: _c._AordShI, deg_of_sh: _c._ADeg,
    inv_2n3: _c._Aord1, dx_c0: _c._AshI, dx_c1: _c._AshI, dx_v0: _c._Ash,
    dx_v1: _c._Ash, dy_c0: _c._AshI, dy_c1: _c._AshI, dy_v0: _c._Ash,
    dy_v1: _c._Ash, dz_c0: _c._AshI, dz_v0: _c._Ash, kappa: _c._Sc, scale: _c._Sc,
    pot: _c._Alp, gx: _c._Alp, gy: _c._Alp, gz: _c._Alp,
):
    """3D adaptive Yukawa ``L2P`` (pot + grad) via ratio-CF ``f_n``."""
    for li in cx.dom:
        _c._emit_yukawa_full_leaf(
            li, leaf_box, cx, cy, cz, inv_h, gamma2_arr, tx, ty, tz, a_mat, b_mat,
            sec_c, miller_c, sh_cos_idx, sh_sin_idx, deg_of_sh, inv_2n3, dx_c0,
            dx_c1, dx_v0, dx_v1, dy_c0, dy_c1, dy_v0, dy_v1, dz_c0, dz_v0, kappa,
            loc_in, is_l2p=True, scale=scale, pot=pot, gx=gx, gy=gy, gz=gz,
        )
