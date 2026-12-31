# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Idiomatic Loopty LIR kernels for 3D Laplace/Yukawa/Helmholtz P2M/L4/Eval."""

from __future__ import annotations

import math

from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._classical_kernels._lir_special import (
    _cl_laplace_sh_3d_sub,
    _cl_sh_derivs_3d_sub,
    _cl_sph_h_3d_sub,
    _cl_sph_i_3d_sub,
    _cl_sph_j_3d_sub,
    _cl_sph_k_3d_sub,
    _n_ab_cl,
    _n_nnz_cl,
    _n_nnzy_cl,
    _n_nnzz_cl,
    _n_pm_cl,
    _n_sh1_cl,
    _n_ws_cl,
)


(
    _n_s3_cl, _n_t3_cl, _n_d3_cl, _n_d3i_cl, _n_d3p_cl, _n_d3pi_cl,
    _n_o3_cl, _n_o3i_cl, _n_bx3_cl, _n_tb3_cl, _n_po3_cl, _n_pr3_cl,
    _n_lv3_cl, _n_mp3_cl, _n_mp3i_cl, _n_cen3_cl,
) = dims(
    "n_s3_cl n_t3_cl n_d3_cl n_d3i_cl n_d3p_cl n_d3pi_cl "
    "n_o3_cl n_o3i_cl n_bx3_cl n_tb3_cl n_po3_cl n_pr3_cl "
    "n_lv3_cl n_mp3_cl n_mp3i_cl n_cen3_cl"
)


@kernel(non_polyhedral=True)
def lir_fmm3d_p2m(
    pde_kind: Int, p: Int, nd: Int, has_chg: Int, has_dip: Int, kr: Real, ki: Real, n_leaves: Int, n_src: Int,
    leaf_boxes: Arr[Fin[_n_tb3_cl], Int], level: Arr[Fin[_n_bx3_cl], Int], h_lvl: Arr[Fin[_n_lv3_cl], Real],
    centers: Arr[Fin[_n_cen3_cl], Real], src_start: Arr[Fin[_n_bx3_cl], Int], src_end: Arr[Fin[_n_bx3_cl], Int],
    sx: Arr[Fin[_n_s3_cl], Real], sy: Arr[Fin[_n_s3_cl], Real], sz: Arr[Fin[_n_s3_cl], Real],
    qr: Arr[Fin[_n_d3_cl], Real], qi: Arr[Fin[_n_d3i_cl], Real], dr: Arr[Fin[_n_d3p_cl], Real], di: Arr[Fin[_n_d3pi_cl], Real],
    a_nm: Arr[Fin[_n_ab_cl], Real], b_nm: Arr[Fin[_n_ab_cl], Real], sec_c: Arr[Fin[_n_pm_cl], Real], sub_c: Arr[Fin[_n_pm_cl], Real],
    dx_o: Arr[Fin[_n_sh1_cl], Int], dx_c: Arr[Fin[_n_nnz_cl], Int], dx_v: Arr[Fin[_n_nnz_cl], Real],
    dy_o: Arr[Fin[_n_sh1_cl], Int], dy_c: Arr[Fin[_n_nnzy_cl], Int], dy_v: Arr[Fin[_n_nnzy_cl], Real],
    dz_o: Arr[Fin[_n_sh1_cl], Int], dz_c: Arr[Fin[_n_nnzz_cl], Int], dz_v: Arr[Fin[_n_nnzz_cl], Real],
    ws: Arr[Fin[_n_ws_cl], Real], mp_r: Arr[Fin[_n_mp3_cl], Real], mp_i: Arr[Fin[_n_mp3i_cl], Real],
) -> None:
    """Unified 3D Laplace (0), Yukawa (1), Helmholtz (2) P2M."""
    n_sh = (p + 1) * (p + 1)
    box_stride, p_rad = nd * n_sh, p + 1 if has_dip != 0 else p
    for li in range(n_leaves):
        b = leaf_boxes[li]
        s0, s1 = src_start[b], src_end[b]
        if s1 <= s0:
            continue
        hb = h_lvl[level[b]]
        inv_h, cx, cy, cz = 1.0 / hb, centers[3 * b], centers[3 * b + 1], centers[3 * b + 2]
        khr, khi = kr * hb, ki * hb
        g2r = (khr * khr) if pde_kind == 1 else (-(khr * khr - khi * khi) if pde_kind == 2 else 0.0)
        g2i = -(2.0 * khr * khi) if pde_kind == 2 else 0.0
        h_o = li * 4 * n_sh
        dx_p, dy_p, dz_p = h_o + n_sh, h_o + 2 * n_sh, h_o + 3 * n_sh
        fn_r = local_scratch((Fin[48],), dtype=Real)
        fn_i = local_scratch((Fin[48],), dtype=Real)
        for i in range(s0, s1):
            dx, dy, dz = sx[i] - cx, sy[i] - cy, sz[i] - cz
            xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
            _cl_laplace_sh_3d_sub(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, ws, h_o)
            if pde_kind == 1:
                _cl_sph_i_3d_sub(p_rad, kr * math.sqrt(dx * dx + dy * dy + dz * dz), fn_r)
            elif pde_kind == 2:
                r_p = math.sqrt(dx * dx + dy * dy + dz * dz)
                _cl_sph_j_3d_sub(p_rad, kr * r_p, ki * r_p, fn_r, fn_i)
            if has_dip != 0:
                _cl_sh_derivs_3d_sub(n_sh, 2, dx_o, dx_c, dx_v, dy_o, dy_c, dy_v, dz_o, dz_c, dz_v, ws, h_o)
            for d in range(nd):
                mb, d_off = b * box_stride + d * n_sh, d * 3 * n_src
                qjr = qr[d * n_src + i] if has_chg != 0 else 0.0
                qji = qi[d * n_src + i] if (has_chg != 0 and pde_kind == 2) else 0.0
                dpxr = dr[d_off + i] * inv_h if has_dip != 0 else 0.0
                dpyr = dr[d_off + n_src + i] * inv_h if has_dip != 0 else 0.0
                dpzr = dr[d_off + 2 * n_src + i] * inv_h if has_dip != 0 else 0.0
                dpxi = di[d_off + i] * inv_h if (has_dip != 0 and pde_kind == 2) else 0.0
                dpyi = di[d_off + n_src + i] * inv_h if (has_dip != 0 and pde_kind == 2) else 0.0
                dpzi = di[d_off + 2 * n_src + i] * inv_h if (has_dip != 0 and pde_kind == 2) else 0.0
                ddx_r, ddx_i = dpxr * xh + dpyr * yh + dpzr * zh, dpxi * xh + dpyi * yh + dpzi * zh
                for n in range(p + 1):
                    f0r = 1.0 if pde_kind == 0 else fn_r[n]
                    f0i = fn_i[n] if pde_kind == 2 else 0.0
                    c1r, c1i = 0.0, 0.0
                    if has_dip != 0 and pde_kind != 0:
                        inv1, f1r, f1i = 1.0 / float(2 * n + 3), fn_r[n + 1], (fn_i[n + 1] if pde_kind == 2 else 0.0)
                        c1r, c1i = inv1 * (g2r * f1r - g2i * f1i), inv1 * (g2r * f1i + g2i * f1r)
                    wh_r, wh_i = (qjr * f0r - qji * f0i) + (c1r * ddx_r - c1i * ddx_i), (qjr * f0i + qji * f0r) + (c1r * ddx_i + c1i * ddx_r)
                    for mu in range(n * n, (n + 1) * (n + 1)):
                        vr, vi = wh_r * ws[h_o + mu], wh_i * ws[h_o + mu]
                        if has_dip != 0:
                            drh = dpxr * ws[dx_p + mu] + dpyr * ws[dy_p + mu] + dpzr * ws[dz_p + mu]
                            dih = dpxi * ws[dx_p + mu] + dpyi * ws[dy_p + mu] + dpzi * ws[dz_p + mu]
                            vr += f0r * drh - f0i * dih
                            vi += f0r * dih + f0i * drh
                        mp_r[mb + mu] += vr
                        if pde_kind == 2:
                            mp_i[mb + mu] += vi


@kernel(non_polyhedral=True)
def lir_fmm3d_list4_p2l(
    pde_kind: Int, p: Int, nd: Int, has_chg: Int, has_dip: Int, kr: Real, ki: Real, n_tbox: Int, n_src: Int,
    tgt_boxes: Arr[Fin[_n_tb3_cl], Int], level: Arr[Fin[_n_bx3_cl], Int], h_lvl: Arr[Fin[_n_lv3_cl], Real],
    centers: Arr[Fin[_n_cen3_cl], Real], src_start: Arr[Fin[_n_bx3_cl], Int], src_end: Arr[Fin[_n_bx3_cl], Int],
    pair_offs: Arr[Fin[_n_po3_cl], Int], pair_src: Arr[Fin[_n_pr3_cl], Int],
    sx: Arr[Fin[_n_s3_cl], Real], sy: Arr[Fin[_n_s3_cl], Real], sz: Arr[Fin[_n_s3_cl], Real],
    qr: Arr[Fin[_n_d3_cl], Real], qi: Arr[Fin[_n_d3i_cl], Real], dr: Arr[Fin[_n_d3p_cl], Real], di: Arr[Fin[_n_d3pi_cl], Real],
    a_nm: Arr[Fin[_n_ab_cl], Real], b_nm: Arr[Fin[_n_ab_cl], Real], sec_c: Arr[Fin[_n_pm_cl], Real], sub_c: Arr[Fin[_n_pm_cl], Real],
    dx_o: Arr[Fin[_n_sh1_cl], Int], dx_c: Arr[Fin[_n_nnz_cl], Int], dx_v: Arr[Fin[_n_nnz_cl], Real],
    dy_o: Arr[Fin[_n_sh1_cl], Int], dy_c: Arr[Fin[_n_nnzy_cl], Int], dy_v: Arr[Fin[_n_nnzy_cl], Real],
    dz_o: Arr[Fin[_n_sh1_cl], Int], dz_c: Arr[Fin[_n_nnzz_cl], Int], dz_v: Arr[Fin[_n_nnzz_cl], Real],
    ws: Arr[Fin[_n_ws_cl], Real], loc_r: Arr[Fin[_n_mp3_cl], Real], loc_i: Arr[Fin[_n_mp3i_cl], Real],
) -> None:
    """Unified 3D Laplace/Yukawa/Helmholtz List-4 P2L into ``loc[box, nd, n_sh]``."""
    n_sh = (p + 1) * (p + 1)
    box_stride, p_rad = nd * n_sh, p + 1 if has_dip != 0 else p
    for bi in range(n_tbox):
        b = tgt_boxes[bi]
        hb = h_lvl[level[b]]
        inv_hb = 1.0 / hb
        ih2, bx, by, bz = inv_hb * inv_hb, centers[3 * b], centers[3 * b + 1], centers[3 * b + 2]
        h_o = bi * 4 * n_sh
        dx_p, dy_p, dz_p = h_o + n_sh, h_o + 2 * n_sh, h_o + 3 * n_sh
        gn_r = local_scratch((Fin[48],), dtype=Real)
        gn_i = local_scratch((Fin[48],), dtype=Real)
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb = pair_src[ki_i]
            for j in range(src_start[sb], src_end[sb]):
                xh, yh, zh = (sx[j] - bx) * inv_hb, (sy[j] - by) * inv_hb, (sz[j] - bz) * inv_hb
                r = math.sqrt(xh * xh + yh * yh + zh * zh)
                inv_r = 1.0 / r
                ux, uy, uz, r_p = xh * inv_r, yh * inv_r, zh * inv_r, r * hb
                _cl_laplace_sh_3d_sub(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, ws, h_o)
                if has_dip != 0:
                    _cl_sh_derivs_3d_sub(n_sh, 2, dx_o, dx_c, dx_v, dy_o, dy_c, dy_v, dz_o, dz_c, dz_v, ws, h_o)
                if pde_kind == 1:
                    _cl_sph_k_3d_sub(p_rad, kr * r_p, gn_r)
                elif pde_kind == 2:
                    _cl_sph_h_3d_sub(p_rad, kr * r_p, ki * r_p, gn_r, gn_i)
                for d in range(nd):
                    lb, d_off = b * box_stride + d * n_sh, d * 3 * n_src
                    qjr = qr[d * n_src + j] * inv_hb if has_chg != 0 else 0.0
                    qji = qi[d * n_src + j] * inv_hb if (has_chg != 0 and pde_kind == 2) else 0.0
                    dpxr = dr[d_off + j] * ih2 if has_dip != 0 else 0.0
                    dpyr = dr[d_off + n_src + j] * ih2 if has_dip != 0 else 0.0
                    dpzr = dr[d_off + 2 * n_src + j] * ih2 if has_dip != 0 else 0.0
                    dpxi = di[d_off + j] * ih2 if (has_dip != 0 and pde_kind == 2) else 0.0
                    dpyi = di[d_off + n_src + j] * ih2 if (has_dip != 0 and pde_kind == 2) else 0.0
                    dpzi = di[d_off + 2 * n_src + j] * ih2 if (has_dip != 0 and pde_kind == 2) else 0.0
                    du_r, du_i, rp = dpxr * ux + dpyr * uy + dpzr * uz, dpxi * ux + dpyi * uy + dpzi * uz, inv_r
                    for n in range(p + 1):
                        g0r, g0i = (1.0 if pde_kind == 0 else gn_r[n]), (gn_i[n] if pde_kind == 2 else 0.0)
                        g1r = (1.0 if pde_kind == 0 else gn_r[n + 1]) if has_dip != 0 else 0.0
                        g1i = gn_i[n + 1] if (has_dip != 0 and pde_kind == 2) else 0.0
                        rp2 = rp * inv_r
                        c1f = -float(2 * n + 1) * rp2
                        wh_r, wh_i = rp * (qjr * g0r - qji * g0i) + c1f * (g1r * du_r - g1i * du_i), rp * (qjr * g0i + qji * g0r) + c1f * (g1r * du_i + g1i * du_r)
                        for mu in range(n * n, (n + 1) * (n + 1)):
                            vr, vi = wh_r * ws[h_o + mu], wh_i * ws[h_o + mu]
                            if has_dip != 0:
                                drh = dpxr * ws[dx_p + mu] + dpyr * ws[dy_p + mu] + dpzr * ws[dz_p + mu]
                                dih = dpxi * ws[dx_p + mu] + dpyi * ws[dy_p + mu] + dpzi * ws[dz_p + mu]
                                vr += rp2 * (g0r * drh - g0i * dih)
                                vi += rp2 * (g0r * dih + g0i * drh)
                            loc_r[lb + mu] += vr
                            if pde_kind == 2:
                                loc_i[lb + mu] += vi
                        rp = rp2


@kernel(non_polyhedral=True)
def lir_fmm3d_eval(
    pde_kind: Int, is_local: Int, p: Int, nd: Int, pg: Int, kr: Real, ki: Real, scale: Real, n_tbox: Int, n_tgt: Int,
    tgt_boxes: Arr[Fin[_n_tb3_cl], Int], level: Arr[Fin[_n_bx3_cl], Int], h_lvl: Arr[Fin[_n_lv3_cl], Real],
    centers: Arr[Fin[_n_cen3_cl], Real], tgt_start: Arr[Fin[_n_bx3_cl], Int], tgt_end: Arr[Fin[_n_bx3_cl], Int],
    pair_offs: Arr[Fin[_n_po3_cl], Int], pair_src: Arr[Fin[_n_pr3_cl], Int],
    tx: Arr[Fin[_n_t3_cl], Real], ty: Arr[Fin[_n_t3_cl], Real], tz: Arr[Fin[_n_t3_cl], Real],
    c_r: Arr[Fin[_n_mp3_cl], Real], c_i: Arr[Fin[_n_mp3i_cl], Real],
    a_nm: Arr[Fin[_n_ab_cl], Real], b_nm: Arr[Fin[_n_ab_cl], Real], sec_c: Arr[Fin[_n_pm_cl], Real], sub_c: Arr[Fin[_n_pm_cl], Real],
    dx_o: Arr[Fin[_n_sh1_cl], Int], dx_c: Arr[Fin[_n_nnz_cl], Int], dx_v: Arr[Fin[_n_nnz_cl], Real],
    dy_o: Arr[Fin[_n_sh1_cl], Int], dy_c: Arr[Fin[_n_nnzy_cl], Int], dy_v: Arr[Fin[_n_nnzy_cl], Real],
    dz_o: Arr[Fin[_n_sh1_cl], Int], dz_c: Arr[Fin[_n_nnzz_cl], Int], dz_v: Arr[Fin[_n_nnzz_cl], Real],
    ws: Arr[Fin[_n_ws_cl], Real], out_r: Arr[Fin[_n_o3_cl], Real], out_i: Arr[Fin[_n_o3i_cl], Real],
) -> None:
    """Unified 3D Laplace/Yukawa/Helmholtz List-3 M2P (``is_local=0``) and L2P (``is_local=1``)."""
    n_sh = (p + 1) * (p + 1)
    box_stride = nd * n_sh
    for bi in range(n_tbox):
        tb = tgt_boxes[bi]
        t0, t1 = tgt_start[tb], tgt_end[tb]
        if t1 <= t0:
            continue
        h_o = bi * 10 * n_sh
        dx_p, dy_p, dz_p = h_o + n_sh, h_o + 2 * n_sh, h_o + 3 * n_sh
        xx_p, xy_p, xz_p, yy_p, yz_p, zz_p = h_o + 4 * n_sh, h_o + 5 * n_sh, h_o + 6 * n_sh, h_o + 7 * n_sh, h_o + 8 * n_sh, h_o + 9 * n_sh
        rad_r = local_scratch((Fin[48],), dtype=Real)
        rad_i = local_scratch((Fin[48],), dtype=Real)
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb = pair_src[ki_i]
            hs = h_lvl[level[sb]]
            inv_hs, scx, scy, scz = 1.0 / hs, centers[3 * sb], centers[3 * sb + 1], centers[3 * sb + 2]
            fac_p = scale if is_local != 0 else scale * inv_hs
            fac_g, fac_h = fac_p * inv_hs, fac_p * inv_hs * inv_hs
            khr, khi = kr * hs, ki * hs
            g2r = (khr * khr) if pde_kind == 1 else (-(khr * khr - khi * khi) if pde_kind == 2 else 0.0)
            g2i = -(2.0 * khr * khi) if pde_kind == 2 else 0.0
            g4r, g4i = g2r * g2r - g2i * g2i, 2.0 * g2r * g2i
            for i in range(t0, t1):
                dx, dy, dz = tx[i] - scx, ty[i] - scy, tz[i] - scz
                xh, yh, zh, r_p = dx * inv_hs, dy * inv_hs, dz * inv_hs, math.sqrt(dx * dx + dy * dy + dz * dz)
                inv_r = 1.0 if is_local != 0 else (hs / r_p)
                ux, uy, uz = (xh if is_local != 0 else xh * inv_r), (yh if is_local != 0 else yh * inv_r), (zh if is_local != 0 else zh * inv_r)
                _cl_laplace_sh_3d_sub(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, ws, h_o)
                _cl_sh_derivs_3d_sub(n_sh, pg, dx_o, dx_c, dx_v, dy_o, dy_c, dy_v, dz_o, dz_c, dz_v, ws, h_o)
                if is_local != 0:
                    if pde_kind == 1:
                        _cl_sph_i_3d_sub(p + pg - 1, kr * r_p, rad_r)
                    elif pde_kind == 2:
                        _cl_sph_j_3d_sub(p + pg - 1, kr * r_p, ki * r_p, rad_r, rad_i)
                elif pde_kind == 1:
                    _cl_sph_k_3d_sub(p + pg - 1, kr * r_p, rad_r)
                elif pde_kind == 2:
                    _cl_sph_h_3d_sub(p + pg - 1, kr * r_p, ki * r_p, rad_r, rad_i)
                for d in range(nd):
                    cb, ob, rp = sb * box_stride + d * n_sh, d * 10 * n_tgt, inv_r
                    upr, upi, gxr, gxi, gyr, gyi, gzr, gzi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    hxxr, hxxi, hxyr, hxyi, hxzr, hxzi, hyyr, hyyi, hyzr, hyzi, hzzr, hzzi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    for n in range(p + 1):
                        r0r, r0i = (1.0 if pde_kind == 0 else rad_r[n]), (rad_i[n] if pde_kind == 2 else 0.0)
                        c1r, c1i, c2r, c2i = 0.0, 0.0, 0.0, 0.0
                        if is_local != 0:
                            if pg >= 2 and pde_kind != 0:
                                inv1, r1r, r1i = 1.0 / float(2 * n + 3), rad_r[n + 1], (rad_i[n + 1] if pde_kind == 2 else 0.0)
                                c1r, c1i = inv1 * (g2r * r1r - g2i * r1i), inv1 * (g2r * r1i + g2i * r1r)
                            if pg == 3 and pde_kind != 0:
                                inv2, r2r, r2i = 1.0 / float((2 * n + 3) * (2 * n + 5)), rad_r[n + 2], (rad_i[n + 2] if pde_kind == 2 else 0.0)
                                c2r, c2i = inv2 * (g4r * r2r - g4i * r2i), inv2 * (g4r * r2i + g4i * r2r)
                        else:
                            if pg >= 2:
                                f1 = -float(2 * n + 1)
                                c1r, c1i = f1 * (1.0 if pde_kind == 0 else rad_r[n + 1]), (f1 * rad_i[n + 1] if pde_kind == 2 else 0.0)
                            if pg == 3:
                                f2 = float((2 * n + 1) * (2 * n + 3))
                                c2r, c2i = f2 * (1.0 if pde_kind == 0 else rad_r[n + 2]), (f2 * rad_i[n + 2] if pde_kind == 2 else 0.0)
                        rp_g = rp * inv_r
                        rp_h = rp_g * inv_r
                        shr, shi, sdxr, sdxi, sdyr, sdyi, sdzr, sdzi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        sxxr, sxxi, sxyr, sxyi, sxzr, sxzi, syyr, syyi, syzr, syzi, szzr, szzi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        for mu in range(n * n, (n + 1) * (n + 1)):
                            mr, mi = c_r[cb + mu], (c_i[cb + mu] if pde_kind == 2 else 0.0)
                            shr, shi = shr + mr * ws[h_o + mu], shi + mi * ws[h_o + mu]
                            if pg >= 2:
                                sdxr, sdxi = sdxr + mr * ws[dx_p + mu], sdxi + mi * ws[dx_p + mu]
                                sdyr, sdyi = sdyr + mr * ws[dy_p + mu], sdyi + mi * ws[dy_p + mu]
                                sdzr, sdzi = sdzr + mr * ws[dz_p + mu], sdzi + mi * ws[dz_p + mu]
                            if pg == 3:
                                sxxr, sxxi = sxxr + mr * ws[xx_p + mu], sxxi + mi * ws[xx_p + mu]
                                sxyr, sxyi = sxyr + mr * ws[xy_p + mu], sxyi + mi * ws[xy_p + mu]
                                sxzr, sxzi = sxzr + mr * ws[xz_p + mu], sxzi + mi * ws[xz_p + mu]
                                syyr, syyi = syyr + mr * ws[yy_p + mu], syyi + mi * ws[yy_p + mu]
                                syzr, syzi = syzr + mr * ws[yz_p + mu], syzi + mi * ws[yz_p + mu]
                                szzr, szzi = szzr + mr * ws[zz_p + mu], szzi + mi * ws[zz_p + mu]
                        upr, upi = upr + rp * (r0r * shr - r0i * shi), upi + rp * (r0r * shi + r0i * shr)
                        if pg >= 2:
                            c1sr, c1si = c1r * shr - c1i * shi, c1r * shi + c1i * shr
                            gxr, gxi = gxr + rp_g * ((r0r * sdxr - r0i * sdxi) + c1sr * ux), gxi + rp_g * ((r0r * sdxi + r0i * sdxr) + c1si * ux)
                            gyr, gyi = gyr + rp_g * ((r0r * sdyr - r0i * sdyi) + c1sr * uy), gyi + rp_g * ((r0r * sdyi + r0i * sdyr) + c1si * uy)
                            gzr, gzi = gzr + rp_g * ((r0r * sdzr - r0i * sdzi) + c1sr * uz), gzi + rp_g * ((r0r * sdzi + r0i * sdzr) + c1si * uz)
                        if pg == 3:
                            c2sr, c2si = c2r * shr - c2i * shi, c2r * shi + c2i * shr
                            txxr, txxi, txyr, txyi = 2.0 * ux * sdxr + shr, 2.0 * ux * sdxi + shi, ux * sdyr + uy * sdxr, ux * sdyi + uy * sdxi
                            txzr, txzi, tyyr, tyyi = ux * sdzr + uz * sdxr, ux * sdzi + uz * sdxi, 2.0 * uy * sdyr + shr, 2.0 * uy * sdyi + shi
                            tyzr, tyzi, tzzr, tzzi = uy * sdzr + uz * sdyr, uy * sdzi + uz * sdyi, 2.0 * uz * sdzr + shr, 2.0 * uz * sdzi + shi
                            hxxr, hxxi = hxxr + rp_h * ((r0r * sxxr - r0i * sxxi) + (c1r * txxr - c1i * txxi) + c2sr * ux * ux), hxxi + rp_h * ((r0r * sxxi + r0i * sxxr) + (c1r * txxi + c1i * txxr) + c2si * ux * ux)
                            hxyr, hxyi = hxyr + rp_h * ((r0r * sxyr - r0i * sxyi) + (c1r * txyr - c1i * txyi) + c2sr * ux * uy), hxyi + rp_h * ((r0r * sxyi + r0i * sxyr) + (c1r * txyi + c1i * txyr) + c2si * ux * uy)
                            hxzr, hxzi = hxzr + rp_h * ((r0r * sxzr - r0i * sxzi) + (c1r * txzr - c1i * txzi) + c2sr * ux * uz), hxzi + rp_h * ((r0r * sxzi + r0i * sxzr) + (c1r * txzi + c1i * txzr) + c2si * ux * uz)
                            hyyr, hyyi = hyyr + rp_h * ((r0r * syyr - r0i * syyi) + (c1r * tyyr - c1i * tyyi) + c2sr * uy * uy), hyyi + rp_h * ((r0r * syyi + r0i * syyr) + (c1r * tyyi + c1i * tyyr) + c2si * uy * uy)
                            hyzr, hyzi = hyzr + rp_h * ((r0r * syzr - r0i * syzi) + (c1r * tyzr - c1i * tyzi) + c2sr * uy * uz), hyzi + rp_h * ((r0r * syzi + r0i * syzr) + (c1r * tyzi + c1i * tyzr) + c2si * uy * uz)
                            hzzr, hzzi = hzzr + rp_h * ((r0r * szzr - r0i * szzi) + (c1r * tzzr - c1i * tzzi) + c2sr * uz * uz), hzzi + rp_h * ((r0r * szzi + r0i * szzr) + (c1r * tzzi + c1i * tzzr) + c2si * uz * uz)
                        rp = rp_g
                    out_r[ob + i] += fac_p * upr
                    if pde_kind == 2:
                        out_i[ob + i] += fac_p * upi
                    if pg >= 2:
                        out_r[ob + n_tgt + i] += fac_g * gxr
                        out_r[ob + 2 * n_tgt + i] += fac_g * gyr
                        out_r[ob + 3 * n_tgt + i] += fac_g * gzr
                        if pde_kind == 2:
                            out_i[ob + n_tgt + i] += fac_g * gxi
                            out_i[ob + 2 * n_tgt + i] += fac_g * gyi
                            out_i[ob + 3 * n_tgt + i] += fac_g * gzi
                    if pg == 3:
                        out_r[ob + 4 * n_tgt + i] += fac_h * hxxr
                        out_r[ob + 5 * n_tgt + i] += fac_h * hxyr
                        out_r[ob + 6 * n_tgt + i] += fac_h * hxzr
                        out_r[ob + 7 * n_tgt + i] += fac_h * hyyr
                        out_r[ob + 8 * n_tgt + i] += fac_h * hyzr
                        out_r[ob + 9 * n_tgt + i] += fac_h * hzzr
                        if pde_kind == 2:
                            out_i[ob + 4 * n_tgt + i] += fac_h * hxxi
                            out_i[ob + 5 * n_tgt + i] += fac_h * hxyi
                            out_i[ob + 6 * n_tgt + i] += fac_h * hxzi
                            out_i[ob + 7 * n_tgt + i] += fac_h * hyyi
                            out_i[ob + 8 * n_tgt + i] += fac_h * hyzi
                            out_i[ob + 9 * n_tgt + i] += fac_h * hzzi


_LIR_3D_KERNELS = (
    ("fmm3d_p2m", lir_fmm3d_p2m, "li"),
    ("fmm3d_list4_p2l", lir_fmm3d_list4_p2l, "bi"),
    ("fmm3d_eval", lir_fmm3d_eval, "bi"),
)
