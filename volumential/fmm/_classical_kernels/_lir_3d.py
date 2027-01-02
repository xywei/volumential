# SPDX-License-Identifier: MIT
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
    _Inx,
    _Iny,
    _Inz,
    _Ish1,
    _Rab,
    _Rnx,
    _Rny,
    _Rnz,
    _Rpm,
    _Rws,
)


(
    _n_s3, _n_t3, _n_d3, _n_d3i, _n_d3p, _n_d3pi, _n_o3, _n_o3i,
    _n_bx3, _n_tb3, _n_po3, _n_pr3, _n_lv3, _n_mp3, _n_mp3i, _n_cen3,
) = dims(
    "n_s3_cl n_t3_cl n_d3_cl n_d3i_cl n_d3p_cl n_d3pi_cl n_o3_cl n_o3i_cl "
    "n_bx3_cl n_tb3_cl n_po3_cl n_pr3_cl n_lv3_cl n_mp3_cl n_mp3i_cl n_cen3_cl"
)
_A, _F = Arr, Fin
_Rs, _Rt = _A[_F[_n_s3], Real], _A[_F[_n_t3], Real]
_Rd, _Rdi = _A[_F[_n_d3], Real], _A[_F[_n_d3i], Real]
_Rdp, _Rdpi = _A[_F[_n_d3p], Real], _A[_F[_n_d3pi], Real]
_Ro, _Roi = _A[_F[_n_o3], Real], _A[_F[_n_o3i], Real]
_Rlv, _Rcn = _A[_F[_n_lv3], Real], _A[_F[_n_cen3], Real]
_Rmp, _Rmpi = _A[_F[_n_mp3], Real], _A[_F[_n_mp3i], Real]
_Ibx, _Itb = _A[_F[_n_bx3], Int], _A[_F[_n_tb3], Int]
_Ipo, _Ipr = _A[_F[_n_po3], Int], _A[_F[_n_pr3], Int]


@kernel(non_polyhedral=True)
def lir_fmm3d_p2m(
    pde_kind: Int, p: Int, nd: Int, has_chg: Int, has_dip: Int, kr: Real, ki: Real,
    n_leaves: Int, n_src: Int, leaf_boxes: _Itb, level: _Ibx, h_lvl: _Rlv,
    centers: _Rcn, src_start: _Ibx, src_end: _Ibx, sx: _Rs, sy: _Rs, sz: _Rs,
    qr: _Rd, qi: _Rdi, dr: _Rdp, di: _Rdpi, a_nm: _Rab, b_nm: _Rab, sec_c: _Rpm,
    sub_c: _Rpm, dx_o: _Ish1, dx_c: _Inx, dx_v: _Rnx, dy_o: _Ish1, dy_c: _Iny,
    dy_v: _Rny, dz_o: _Ish1, dz_c: _Inz, dz_v: _Rnz, ws: _Rws,
    mp_r: _Rmp, mp_i: _Rmpi,
) -> None:
    """Unified 3D Laplace (0), Yukawa (1), Helmholtz (2) P2M."""
    n_sh = (p + 1) * (p + 1)
    box_stride, p_rad = nd * n_sh, p + 1 if has_dip != 0 else p
    c_cplx = pde_kind == 2
    for li in range(n_leaves):
        b = leaf_boxes[li]
        s0, s1 = src_start[b], src_end[b]
        if s1 <= s0:
            continue
        hb = h_lvl[level[b]]
        inv_h = 1.0 / hb
        cx, cy, cz = centers[3 * b], centers[3 * b + 1], centers[3 * b + 2]
        khr, khi = kr * hb, ki * hb
        g2r = (
            (khr * khr) if pde_kind == 1
            else (-(khr * khr - khi * khi) if c_cplx else 0.0)
        )
        g2i = -(2.0 * khr * khi) if c_cplx else 0.0
        h_o = li * 4 * n_sh
        dx_p, dy_p, dz_p = h_o + n_sh, h_o + 2 * n_sh, h_o + 3 * n_sh
        fn_r = local_scratch((Fin[48],), dtype=Real)
        fn_i = local_scratch((Fin[48],), dtype=Real)
        for i in range(s0, s1):
            dx, dy, dz = sx[i] - cx, sy[i] - cy, sz[i] - cz
            xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
            _cl_laplace_sh_3d_sub(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, ws, h_o)
            if pde_kind != 0:
                r_p = math.sqrt(dx * dx + dy * dy + dz * dz)
                if pde_kind == 1:
                    _cl_sph_i_3d_sub(p_rad, kr * r_p, fn_r)
                else:
                    _cl_sph_j_3d_sub(p_rad, kr * r_p, ki * r_p, fn_r, fn_i)
            if has_dip != 0:
                _cl_sh_derivs_3d_sub(
                    n_sh, 2, dx_o, dx_c, dx_v, dy_o, dy_c, dy_v,
                    dz_o, dz_c, dz_v, ws, h_o,
                )
            for d in range(nd):
                mb, do = b * box_stride + d * n_sh, d * 3 * n_src
                qjr = qr[d * n_src + i] if has_chg != 0 else 0.0
                qji = qi[d * n_src + i] if (has_chg != 0 and c_cplx) else 0.0
                dpxr = dr[do + i] * inv_h if has_dip != 0 else 0.0
                dpyr = dr[do + n_src + i] * inv_h if has_dip != 0 else 0.0
                dpzr = dr[do + 2 * n_src + i] * inv_h if has_dip != 0 else 0.0
                dpxi = di[do + i] * inv_h if (has_dip != 0 and c_cplx) else 0.0
                dpyi = (
                    di[do + n_src + i] * inv_h if (has_dip != 0 and c_cplx) else 0.0
                )
                dpzi = (
                    di[do + 2 * n_src + i] * inv_h
                    if (has_dip != 0 and c_cplx) else 0.0
                )
                ddx_r = dpxr * xh + dpyr * yh + dpzr * zh
                ddx_i = dpxi * xh + dpyi * yh + dpzi * zh
                for n in range(p + 1):
                    f0r = 1.0 if pde_kind == 0 else fn_r[n]
                    f0i = fn_i[n] if c_cplx else 0.0
                    c1r, c1i = 0.0, 0.0
                    if has_dip != 0 and pde_kind != 0:
                        inv1, f1r = 1.0 / float(2 * n + 3), fn_r[n + 1]
                        f1i = fn_i[n + 1] if c_cplx else 0.0
                        c1r = inv1 * (g2r * f1r - g2i * f1i)
                        c1i = inv1 * (g2r * f1i + g2i * f1r)
                    wh_r = (qjr * f0r - qji * f0i) + (c1r * ddx_r - c1i * ddx_i)
                    wh_i = (qjr * f0i + qji * f0r) + (c1r * ddx_i + c1i * ddx_r)
                    for mu in range(n * n, (n + 1) * (n + 1)):
                        vr, vi = wh_r * ws[h_o + mu], wh_i * ws[h_o + mu]
                        if has_dip != 0:
                            wx, wy, wz = ws[dx_p + mu], ws[dy_p + mu], ws[dz_p + mu]
                            drh = dpxr * wx + dpyr * wy + dpzr * wz
                            dih = dpxi * wx + dpyi * wy + dpzi * wz
                            vr += f0r * drh - f0i * dih
                            vi += f0r * dih + f0i * drh
                        mp_r[mb + mu] += vr
                        if c_cplx:
                            mp_i[mb + mu] += vi


@kernel(non_polyhedral=True)
def lir_fmm3d_list4_p2l(
    pde_kind: Int, p: Int, nd: Int, has_chg: Int, has_dip: Int, kr: Real, ki: Real,
    n_tbox: Int, n_src: Int, tgt_boxes: _Itb, level: _Ibx, h_lvl: _Rlv,
    centers: _Rcn, src_start: _Ibx, src_end: _Ibx, pair_offs: _Ipo, pair_src: _Ipr,
    sx: _Rs, sy: _Rs, sz: _Rs, qr: _Rd, qi: _Rdi, dr: _Rdp, di: _Rdpi,
    a_nm: _Rab, b_nm: _Rab, sec_c: _Rpm, sub_c: _Rpm, dx_o: _Ish1, dx_c: _Inx,
    dx_v: _Rnx, dy_o: _Ish1, dy_c: _Iny, dy_v: _Rny, dz_o: _Ish1, dz_c: _Inz,
    dz_v: _Rnz, ws: _Rws, loc_r: _Rmp, loc_i: _Rmpi,
) -> None:
    """Unified 3D Laplace/Yukawa/Helmholtz List-4 P2L."""
    n_sh = (p + 1) * (p + 1)
    box_stride, p_rad = nd * n_sh, p + 1 if has_dip != 0 else p
    c_cplx = pde_kind == 2
    for bi in range(n_tbox):
        b = tgt_boxes[bi]
        hb = h_lvl[level[b]]
        ihb = 1.0 / hb
        ih2 = ihb * ihb
        bx, by, bz = centers[3 * b], centers[3 * b + 1], centers[3 * b + 2]
        h_o = bi * 4 * n_sh
        dx_p, dy_p, dz_p = h_o + n_sh, h_o + 2 * n_sh, h_o + 3 * n_sh
        gn_r = local_scratch((Fin[48],), dtype=Real)
        gn_i = local_scratch((Fin[48],), dtype=Real)
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb = pair_src[ki_i]
            for j in range(src_start[sb], src_end[sb]):
                xh = (sx[j] - bx) * ihb
                yh = (sy[j] - by) * ihb
                zh = (sz[j] - bz) * ihb
                r = math.sqrt(xh * xh + yh * yh + zh * zh)
                ir = 1.0 / r
                ux, uy, uz, r_p = xh * ir, yh * ir, zh * ir, r * hb
                _cl_laplace_sh_3d_sub(
                    p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, ws, h_o
                )
                if has_dip != 0:
                    _cl_sh_derivs_3d_sub(
                        n_sh, 2, dx_o, dx_c, dx_v, dy_o, dy_c, dy_v,
                        dz_o, dz_c, dz_v, ws, h_o,
                    )
                if pde_kind == 1:
                    _cl_sph_k_3d_sub(p_rad, kr * r_p, gn_r)
                elif c_cplx:
                    _cl_sph_h_3d_sub(p_rad, kr * r_p, ki * r_p, gn_r, gn_i)
                for d in range(nd):
                    lb, do = b * box_stride + d * n_sh, d * 3 * n_src
                    qjr = qr[d * n_src + j] * ihb if has_chg != 0 else 0.0
                    qji = (
                        qi[d * n_src + j] * ihb if (has_chg != 0 and c_cplx) else 0.0
                    )
                    dpxr = dr[do + j] * ih2 if has_dip != 0 else 0.0
                    dpyr = dr[do + n_src + j] * ih2 if has_dip != 0 else 0.0
                    dpzr = dr[do + 2 * n_src + j] * ih2 if has_dip != 0 else 0.0
                    dpxi = di[do + j] * ih2 if (has_dip != 0 and c_cplx) else 0.0
                    dpyi = (
                        di[do + n_src + j] * ih2
                        if (has_dip != 0 and c_cplx) else 0.0
                    )
                    dpzi = (
                        di[do + 2 * n_src + j] * ih2
                        if (has_dip != 0 and c_cplx) else 0.0
                    )
                    du_r = dpxr * ux + dpyr * uy + dpzr * uz
                    du_i = dpxi * ux + dpyi * uy + dpzi * uz
                    rp = ir
                    for n in range(p + 1):
                        g0r = 1.0 if pde_kind == 0 else gn_r[n]
                        g0i = gn_i[n] if c_cplx else 0.0
                        g1r = (
                            (1.0 if pde_kind == 0 else gn_r[n + 1])
                            if has_dip != 0 else 0.0
                        )
                        g1i = gn_i[n + 1] if (has_dip != 0 and c_cplx) else 0.0
                        rp2 = rp * ir
                        c1f = -float(2 * n + 1) * rp2
                        wh_r = rp * (qjr * g0r - qji * g0i) + c1f * (
                            g1r * du_r - g1i * du_i
                        )
                        wh_i = rp * (qjr * g0i + qji * g0r) + c1f * (
                            g1r * du_i + g1i * du_r
                        )
                        for mu in range(n * n, (n + 1) * (n + 1)):
                            vr, vi = wh_r * ws[h_o + mu], wh_i * ws[h_o + mu]
                            if has_dip != 0:
                                wx, wy, wz = (
                                    ws[dx_p + mu], ws[dy_p + mu], ws[dz_p + mu]
                                )
                                drh = dpxr * wx + dpyr * wy + dpzr * wz
                                dih = dpxi * wx + dpyi * wy + dpzi * wz
                                vr += rp2 * (g0r * drh - g0i * dih)
                                vi += rp2 * (g0r * dih + g0i * drh)
                            loc_r[lb + mu] += vr
                            if c_cplx:
                                loc_i[lb + mu] += vi
                        rp = rp2


@kernel(non_polyhedral=True)
def lir_fmm3d_eval(
    pde_kind: Int, is_local: Int, p: Int, nd: Int, pg: Int, kr: Real, ki: Real,
    scale: Real, n_tbox: Int, n_tgt: Int, tgt_boxes: _Itb, level: _Ibx,
    h_lvl: _Rlv, centers: _Rcn, tgt_start: _Ibx, tgt_end: _Ibx, pair_offs: _Ipo,
    pair_src: _Ipr, tx: _Rt, ty: _Rt, tz: _Rt, c_r: _Rmp, c_i: _Rmpi,
    a_nm: _Rab, b_nm: _Rab, sec_c: _Rpm, sub_c: _Rpm, dx_o: _Ish1, dx_c: _Inx,
    dx_v: _Rnx, dy_o: _Ish1, dy_c: _Iny, dy_v: _Rny, dz_o: _Ish1, dz_c: _Inz,
    dz_v: _Rnz, ws: _Rws, out_r: _Ro, out_i: _Roi,
) -> None:
    """Unified 3D Laplace/Yukawa/Helmholtz List-3 M2P and L2P."""
    n_sh, box_stride = (p + 1) * (p + 1), nd * (p + 1) * (p + 1)
    nc = 1 if pg == 1 else (4 if pg == 2 else 10)
    c_cplx = pde_kind == 2
    for bi in range(n_tbox):
        tb = tgt_boxes[bi]
        t0, t1 = tgt_start[tb], tgt_end[tb]
        if t1 <= t0:
            continue
        h_o = bi * 10 * n_sh
        rad_r = local_scratch((Fin[48],), dtype=Real)
        rad_i = local_scratch((Fin[48],), dtype=Real)
        ar = local_scratch((Fin[10],), dtype=Real)
        ai = local_scratch((Fin[10],), dtype=Real)
        sr = local_scratch((Fin[10],), dtype=Real)
        si = local_scratch((Fin[10],), dtype=Real)
        tr = local_scratch((Fin[6],), dtype=Real)
        ti = local_scratch((Fin[6],), dtype=Real)
        uu = local_scratch((Fin[6],), dtype=Real)
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb = pair_src[ki_i]
            hs = h_lvl[level[sb]]
            ihs = 1.0 / hs
            scx, scy, scz = centers[3 * sb], centers[3 * sb + 1], centers[3 * sb + 2]
            fac_p = scale if is_local != 0 else scale * ihs
            fac_g, fac_h = fac_p * ihs, fac_p * ihs * ihs
            khr, khi = kr * hs, ki * hs
            g2r = (
                (khr * khr) if pde_kind == 1
                else (-(khr * khr - khi * khi) if c_cplx else 0.0)
            )
            g2i = -(2.0 * khr * khi) if c_cplx else 0.0
            g4r, g4i = g2r * g2r - g2i * g2i, 2.0 * g2r * g2i
            for i in range(t0, t1):
                dx, dy, dz = tx[i] - scx, ty[i] - scy, tz[i] - scz
                xh, yh, zh = dx * ihs, dy * ihs, dz * ihs
                r_p = math.sqrt(dx * dx + dy * dy + dz * dz)
                ir = 1.0 if is_local != 0 else (hs / r_p)
                ux = xh if is_local != 0 else xh * ir
                uy = yh if is_local != 0 else yh * ir
                uz = zh if is_local != 0 else zh * ir
                uu[0] = ux * ux
                uu[1] = ux * uy
                uu[2] = ux * uz
                uu[3] = uy * uy
                uu[4] = uy * uz
                uu[5] = uz * uz
                _cl_laplace_sh_3d_sub(
                    p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, ws, h_o
                )
                _cl_sh_derivs_3d_sub(
                    n_sh, pg, dx_o, dx_c, dx_v, dy_o, dy_c, dy_v,
                    dz_o, dz_c, dz_v, ws, h_o,
                )
                if is_local != 0:
                    if pde_kind == 1:
                        _cl_sph_i_3d_sub(p + pg - 1, kr * r_p, rad_r)
                    elif c_cplx:
                        _cl_sph_j_3d_sub(
                            p + pg - 1, kr * r_p, ki * r_p, rad_r, rad_i
                        )
                elif pde_kind == 1:
                    _cl_sph_k_3d_sub(p + pg - 1, kr * r_p, rad_r)
                elif c_cplx:
                    _cl_sph_h_3d_sub(p + pg - 1, kr * r_p, ki * r_p, rad_r, rad_i)
                for d in range(nd):
                    cb, ob, rp = sb * box_stride + d * n_sh, d * 10 * n_tgt, ir
                    for c0 in range(nc):
                        ar[c0] = 0.0
                        ai[c0] = 0.0
                    for n in range(p + 1):
                        r0r = 1.0 if pde_kind == 0 else rad_r[n]
                        r0i = rad_i[n] if c_cplx else 0.0
                        c1r, c1i, c2r, c2i = 0.0, 0.0, 0.0, 0.0
                        if is_local != 0:
                            if pg >= 2 and pde_kind != 0:
                                inv1, r1r = 1.0 / float(2 * n + 3), rad_r[n + 1]
                                r1i = rad_i[n + 1] if c_cplx else 0.0
                                c1r = inv1 * (g2r * r1r - g2i * r1i)
                                c1i = inv1 * (g2r * r1i + g2i * r1r)
                            if pg == 3 and pde_kind != 0:
                                inv2 = 1.0 / float((2 * n + 3) * (2 * n + 5))
                                r2r, r2i = rad_r[n + 2], (
                                    rad_i[n + 2] if c_cplx else 0.0
                                )
                                c2r = inv2 * (g4r * r2r - g4i * r2i)
                                c2i = inv2 * (g4r * r2i + g4i * r2r)
                        else:
                            if pg >= 2:
                                f1 = -float(2 * n + 1)
                                c1r = f1 * (1.0 if pde_kind == 0 else rad_r[n + 1])
                                c1i = f1 * rad_i[n + 1] if c_cplx else 0.0
                            if pg == 3:
                                f2 = float((2 * n + 1) * (2 * n + 3))
                                c2r = f2 * (1.0 if pde_kind == 0 else rad_r[n + 2])
                                c2i = f2 * rad_i[n + 2] if c_cplx else 0.0
                        rp_g, rp_h = rp * ir, rp * ir * ir
                        for c0 in range(nc):
                            sr[c0] = 0.0
                            si[c0] = 0.0
                        for mu in range(n * n, (n + 1) * (n + 1)):
                            mr = c_r[cb + mu]
                            mi = c_i[cb + mu] if c_cplx else 0.0
                            for c0 in range(nc):
                                wv = ws[h_o + c0 * n_sh + mu]
                                sr[c0] += mr * wv
                                si[c0] += mi * wv
                        ar[0] += rp * (r0r * sr[0] - r0i * si[0])
                        ai[0] += rp * (r0r * si[0] + r0i * sr[0])
                        if pg >= 2:
                            c1sr = c1r * sr[0] - c1i * si[0]
                            c1si = c1r * si[0] + c1i * sr[0]
                            ar[1] += rp_g * ((r0r * sr[1] - r0i * si[1]) + c1sr * ux)
                            ai[1] += rp_g * ((r0r * si[1] + r0i * sr[1]) + c1si * ux)
                            ar[2] += rp_g * ((r0r * sr[2] - r0i * si[2]) + c1sr * uy)
                            ai[2] += rp_g * ((r0r * si[2] + r0i * sr[2]) + c1si * uy)
                            ar[3] += rp_g * ((r0r * sr[3] - r0i * si[3]) + c1sr * uz)
                            ai[3] += rp_g * ((r0r * si[3] + r0i * sr[3]) + c1si * uz)
                        if pg == 3:
                            c2sr = c2r * sr[0] - c2i * si[0]
                            c2si = c2r * si[0] + c2i * sr[0]
                            tr[0] = 2.0 * ux * sr[1] + sr[0]
                            ti[0] = 2.0 * ux * si[1] + si[0]
                            tr[1] = ux * sr[2] + uy * sr[1]
                            ti[1] = ux * si[2] + uy * si[1]
                            tr[2] = ux * sr[3] + uz * sr[1]
                            ti[2] = ux * si[3] + uz * si[1]
                            tr[3] = 2.0 * uy * sr[2] + sr[0]
                            ti[3] = 2.0 * uy * si[2] + si[0]
                            tr[4] = uy * sr[3] + uz * sr[2]
                            ti[4] = uy * si[3] + uz * si[2]
                            tr[5] = 2.0 * uz * sr[3] + sr[0]
                            ti[5] = 2.0 * uz * si[3] + si[0]
                            for k in range(6):
                                s_kr, s_ki = sr[4 + k], si[4 + k]
                                t_kr, t_ki, u2 = tr[k], ti[k], uu[k]
                                ar[4 + k] += rp_h * (
                                    (r0r * s_kr - r0i * s_ki)
                                    + (c1r * t_kr - c1i * t_ki) + c2sr * u2
                                )
                                ai[4 + k] += rp_h * (
                                    (r0r * s_ki + r0i * s_kr)
                                    + (c1r * t_ki + c1i * t_kr) + c2si * u2
                                )
                        rp = rp_g
                    for c in range(nc):
                        fac = fac_p if c == 0 else (fac_g if c < 4 else fac_h)
                        out_r[ob + c * n_tgt + i] += fac * ar[c]
                        if c_cplx:
                            out_i[ob + c * n_tgt + i] += fac * ai[c]


_LIR_3D_KERNELS = (
    ("fmm3d_p2m", lir_fmm3d_p2m, "li"),
    ("fmm3d_list4_p2l", lir_fmm3d_list4_p2l, "bi"),
    ("fmm3d_eval", lir_fmm3d_eval, "bi"),
)
