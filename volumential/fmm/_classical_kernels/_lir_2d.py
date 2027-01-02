# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Idiomatic Loopty LIR kernels for 2D Yukawa/Helmholtz P2P & Bessel far-field."""

from __future__ import annotations

import math

from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._classical_kernels._lir_special import (
    _cl_bessel_ij_2d_sub,
    _cl_bessel_k01_sub,
    _cl_bessel_kh_2d_sub,
    _cl_hankel1_01_sub,
    _n_ws_cl,
)


(
    _n_s2, _n_t2, _n_d2, _n_d2i, _n_d2p, _n_d2pi, _n_o2, _n_o2i,
    _n_bx2, _n_tb2, _n_po2, _n_pr2, _n_lv2, _n_mp2, _n_mp2i, _n_cen2,
) = dims(
    "n_s2_cl n_t2_cl n_d2_cl n_d2i_cl n_d2p_cl n_d2pi_cl n_o2_cl n_o2i_cl "
    "n_bx2_cl n_tb2_cl n_po2_cl n_pr2_cl n_lv2_cl n_mp2_cl n_mp2i_cl n_cen2_cl"
)
_A, _F = Arr, Fin
_K68, _H28, _Rws = _A[_F[68], Real], _A[_F[28], Real], _A[_F[_n_ws_cl], Real]
_Rs, _Rt = _A[_F[_n_s2], Real], _A[_F[_n_t2], Real]
_Rd, _Rdi = _A[_F[_n_d2], Real], _A[_F[_n_d2i], Real]
_Rdp, _Rdpi = _A[_F[_n_d2p], Real], _A[_F[_n_d2pi], Real]
_Ro, _Roi = _A[_F[_n_o2], Real], _A[_F[_n_o2i], Real]
_Rlv, _Rcn = _A[_F[_n_lv2], Real], _A[_F[_n_cen2], Real]
_Rmp, _Rmpi = _A[_F[_n_mp2], Real], _A[_F[_n_mp2i], Real]
_Ibx, _Itb = _A[_F[_n_bx2], Int], _A[_F[_n_tb2], Int]
_Ipo, _Ipr = _A[_F[_n_po2], Int], _A[_F[_n_pr2], Int]


@kernel(non_polyhedral=True)
def lir_p2p_2d_bessel(
    is_helm: Int, nd: Int, pg: Int, kr: Real, ki: Real,
    sc_r: Real, sc_i: Real, n_work: Int, n_src: Int, n_tgt: Int,
    tx: _Rt, ty: _Rt, sx: _Rs, sy: _Rs, k_tbl: _K68, h_s2: _H28, h_ws: _H28,
    out_r: _Ro,
    tgt_boxes: _Itb | None = None, tgt_start: _Ibx | None = None,
    tgt_end: _Ibx | None = None, src_start: _Ibx | None = None,
    src_end: _Ibx | None = None, pair_offs: _Ipo | None = None,
    pair_src: _Ipr | None = None,
    qr: _Rd | None = None, qi: _Rdi | None = None,
    dr: _Rdp | None = None, di: _Rdpi | None = None,
    out_i: _Roi | None = None,
) -> None:
    """Unified 2D Yukawa/Helmholtz direct and ragged box-list P2P."""
    k2r, k2i = kr * kr - ki * ki, 2.0 * kr * ki
    k3r, k3i = k2r * kr - k2i * ki, k2r * ki + k2i * kr
    nc = 1 if pg == 1 else (3 if pg == 2 else 6)
    sgn_h = -1.0 if is_helm != 0 else 1.0
    for bi in range(n_work):
        k01 = local_scratch((Fin[2],), dtype=Real)
        h01 = local_scratch((Fin[4],), dtype=Real)
        ar = local_scratch((Fin[6],), dtype=Real)
        ai = local_scratch((Fin[6],), dtype=Real)
        if (
            tgt_boxes is not None and tgt_start is not None
            and tgt_end is not None and src_start is not None
            and src_end is not None and pair_offs is not None
            and pair_src is not None
        ):
            tb = tgt_boxes[bi]
            t0, t1 = tgt_start[tb], tgt_end[tb]
            kp0, kp1 = pair_offs[bi], pair_offs[bi + 1]
        else:
            t0, t1 = bi, bi + 1
            kp0, kp1 = 0, 1
        if t1 <= t0:
            continue
        for ki_i in range(kp0, kp1):
            if (
                src_start is not None and src_end is not None
                and pair_src is not None
            ):
                sb = pair_src[ki_i]
                s0, s1 = src_start[sb], src_end[sb]
            else:
                s0, s1 = 0, n_src
            if s1 <= s0:
                continue
            for d in range(nd):
                ob = d * 6 * n_tgt
                for i in range(t0, t1):
                    txi, tyi = tx[i], ty[i]
                    for c0 in range(nc):
                        ar[c0] = 0.0
                        ai[c0] = 0.0
                    for j in range(s0, s1):
                        dx, dy = txi - sx[j], tyi - sy[j]
                        r2 = dx * dx + dy * dy
                        if r2 == 0.0:
                            continue
                        r = math.sqrt(r2)
                        ir, ir2, zr, zi = 1.0 / r, 1.0 / r2, kr * r, ki * r
                        h0r, h0i, h1r, h1i = 0.0, 0.0, 0.0, 0.0
                        if is_helm == 0:
                            _cl_bessel_k01_sub(zr, k_tbl, k01)
                            h0r, h1r = k01[0], k01[1]
                        else:
                            _cl_hankel1_01_sub(zr, zi, h_s2, h_ws, h01)
                            h0r, h0i, h1r, h1i = h01[0], h01[1], h01[2], h01[3]
                        a1r = -(kr * h1r - ki * h1i) * ir
                        a1i = -(kr * h1i + ki * h1r) * ir
                        iz2 = 1.0 / (zr * zr + zi * zi)
                        izr, izi = zr * iz2, -zi * iz2
                        h2r = 2.0 * (izr * h1r - izi * h1i) + sgn_h * h0r
                        h2i = 2.0 * (izr * h1i + izi * h1r) + sgn_h * h0i
                        a2r = (k2r * h2r - k2i * h2i) * ir2
                        a2i = (k2r * h2i + k2i * h2r) * ir2
                        if qr is not None:
                            qjr = qr[d * n_src + j]
                            qji = (
                                qi[d * n_src + j]
                                if (is_helm != 0 and qi is not None) else 0.0
                            )
                            ar[0] += qjr * h0r - qji * h0i
                            ai[0] += qjr * h0i + qji * h0r
                            if pg >= 2:
                                c1r = qjr * a1r - qji * a1i
                                c1i = qjr * a1i + qji * a1r
                                ar[1] += c1r * dx
                                ai[1] += c1i * dx
                                ar[2] += c1r * dy
                                ai[2] += c1i * dy
                                if pg == 3:
                                    c2r = qjr * a2r - qji * a2i
                                    c2i = qjr * a2i + qji * a2r
                                    ar[3] += c1r + c2r * dx * dx
                                    ai[3] += c1i + c2i * dx * dx
                                    ar[4] += c2r * dx * dy
                                    ai[4] += c2i * dx * dy
                                    ar[5] += c1r + c2r * dy * dy
                                    ai[5] += c1i + c2i * dy * dy
                        if dr is not None:
                            jb = d * 2 * n_src + j
                            pxr, pyr = dr[jb], dr[jb + n_src]
                            pxi = (
                                di[jb]
                                if (is_helm != 0 and di is not None) else 0.0
                            )
                            pyi = (
                                di[jb + n_src]
                                if (is_helm != 0 and di is not None) else 0.0
                            )
                            alr = pxr * dx + pyr * dy
                            ali = pxi * dx + pyi * dy
                            ar[0] -= a1r * alr - a1i * ali
                            ai[0] -= a1r * ali + a1i * alr
                            if pg >= 2:
                                a2ar = a2r * alr - a2i * ali
                                a2ai = a2r * ali + a2i * alr
                                ar[1] -= (a1r * pxr - a1i * pxi) + a2ar * dx
                                ai[1] -= (a1r * pxi + a1i * pxr) + a2ai * dx
                                ar[2] -= (a1r * pyr - a1i * pyi) + a2ar * dy
                                ai[2] -= (a1r * pyi + a1i * pyr) + a2ai * dy
                            if pg == 3:
                                h3r = 4.0 * (izr * h2r - izi * h2i) + sgn_h * h1r
                                h3i = 4.0 * (izr * h2i + izi * h2r) + sgn_h * h1i
                                ir3 = ir2 * ir
                                a3r = -(k3r * h3r - k3i * h3i) * ir3
                                a3i = -(k3r * h3i + k3i * h3r) * ir3
                                a3ar = a3r * alr - a3i * ali
                                a3ai = a3r * ali + a3i * alr
                                txxr = alr + 2.0 * pxr * dx
                                txxi = ali + 2.0 * pxi * dx
                                txyr = pxr * dy + pyr * dx
                                txyi = pxi * dy + pyi * dx
                                tyyr = alr + 2.0 * pyr * dy
                                tyyi = ali + 2.0 * pyi * dy
                                ar[3] -= (a2r * txxr - a2i * txxi) + a3ar * dx * dx
                                ai[3] -= (a2r * txxi + a2i * txxr) + a3ai * dx * dx
                                ar[4] -= (a2r * txyr - a2i * txyi) + a3ar * dx * dy
                                ai[4] -= (a2r * txyi + a2i * txyr) + a3ai * dx * dy
                                ar[5] -= (a2r * tyyr - a2i * tyyi) + a3ar * dy * dy
                                ai[5] -= (a2r * tyyi + a2i * tyyr) + a3ai * dy * dy
                    for c in range(nc):
                        vr, vi = ar[c], ai[c]
                        out_r[ob + c * n_tgt + i] += sc_r * vr - sc_i * vi
                        if is_helm != 0 and out_i is not None:
                            out_i[ob + c * n_tgt + i] += sc_r * vi + sc_i * vr


@kernel(non_polyhedral=True)
def _cl_bessel2d_basis_sub(
    is_helm: Int, is_singular: Int, mode_sgn: Int, nmax: Int, dx: Real, dy: Real,
    kr: Real, ki: Real, sb: Real, k_tbl: _K68, h_s2: _H28, h_ws: _H28,
    ws_r: _Rws, ws_i: _Rws, r_o: Int, c_o: Int, f_o: Int,
) -> None:
    """Fill 2D cylindrical Graf basis ``ws[f_o + 0..2*nmax]``."""
    r = math.hypot(dx, dy)
    c1, s1 = (dx / r if r > 0.0 else 1.0), (dy / r if r > 0.0 else 0.0)
    ws_r[c_o] = 1.0
    ws_i[c_o] = 0.0
    for n in range(1, nmax + 1):
        pc, ps = ws_r[c_o + n - 1], ws_i[c_o + n - 1]
        ws_r[c_o + n] = pc * c1 - ps * s1
        ws_i[c_o + n] = ps * c1 + pc * s1
    if is_singular == 0:
        _cl_bessel_ij_2d_sub(is_helm, nmax, kr * r, ki * r, sb, ws_r, ws_i, r_o)
    else:
        _cl_bessel_kh_2d_sub(
            is_helm, nmax, kr * r, ki * r, sb, k_tbl, h_s2, h_ws, ws_r, ws_i, r_o
        )
    csgn = -1.0 if mode_sgn != 2 else 1.0
    for idx in range(2 * nmax + 1):
        n = idx - nmax
        an, sg = abs(n), 1.0
        if mode_sgn == 1:
            if (an % 2) != 0 and (is_helm == 0 or n > 0):
                sg = -1.0
        elif is_helm != 0 and n < 0 and (an % 2) != 0:
            sg = -1.0
        er, ei = ws_r[c_o + an], (csgn if n >= 0 else -csgn) * ws_i[c_o + an]
        br, bi_v = sg * ws_r[r_o + an], sg * ws_i[r_o + an]
        ws_r[f_o + idx] = br * er - bi_v * ei
        ws_i[f_o + idx] = br * ei + bi_v * er


@kernel(non_polyhedral=True)
def lir_bessel2d_radial(
    is_helm: Int, is_singular: Int, p_max: Int, n_pts: Int, kr: Real, ki: Real,
    radii: _Rt, scales: _Rt, k_tbl: _K68, h_s2: _H28, h_ws: _H28,
    out_r: _Rmp, out_i: _Rmp,
) -> None:
    """Batch 2D scaled Bessel/Hankel radial evaluation."""
    stride = p_max + 1
    for idx in range(n_pts):
        r, sc, base = radii[idx], scales[idx], idx * stride
        if is_singular == 0:
            _cl_bessel_ij_2d_sub(
                is_helm, p_max, kr * r, ki * r, sc, out_r, out_i, base
            )
        else:
            _cl_bessel_kh_2d_sub(
                is_helm, p_max, kr * r, ki * r, sc, k_tbl, h_s2, h_ws,
                out_r, out_i, base,
            )


@kernel(non_polyhedral=True)
def lir_bessel2d_src(
    is_helm: Int, is_p2l: Int, p: Int, nd: Int,
    kr: Real, ki: Real, n_tbox: Int, n_src: Int, tgt_boxes: _Itb, level: _Ibx,
    s_lvl: _Rlv, centers: _Rcn, src_start: _Ibx, src_end: _Ibx, pair_offs: _Ipo,
    pair_src: _Ipr, sx: _Rs, sy: _Rs,
    k_tbl: _K68, h_s2: _H28, h_ws: _H28, ws_r: _Rws, ws_i: _Rws,
    out_re: _Rmp, out_im: _Rmpi,
    qr: _Rd | None = None, qi: _Rdi | None = None,
    dr: _Rdp | None = None, di: _Rdpi | None = None,
) -> None:
    """Unified 2D Yukawa/Helmholtz P2M (``is_p2l=0``) and List-4 P2L."""
    n_m, w_span = 2 * p + 1, p + 4
    box_stride, ws_stride = nd * n_m, 2 * w_span + (2 * p + 6)
    sg_m = (-1.0 if is_helm == 0 else 1.0) if is_p2l != 0 else 1.0
    sg_p = -1.0 if (is_p2l != 0 or is_helm != 0) else 1.0
    ds = -1.0 if is_p2l != 0 else 1.0
    for bi in range(n_tbox):
        b = tgt_boxes[bi]
        bx, by, sb = centers[2 * b], centers[2 * b + 1], s_lvl[level[b]]
        inv_sb, r_o = 1.0 / sb, bi * ws_stride
        c_o, f_o = r_o + w_span, r_o + 2 * w_span
        kds_r, kds_i, kms_r, kms_i = kr * inv_sb, ki * inv_sb, kr * sb, ki * sb
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb_box = pair_src[ki_i]
            for i in range(src_start[sb_box], src_end[sb_box]):
                _cl_bessel2d_basis_sub(
                    is_helm, is_p2l, is_p2l, p + 1, ds * (sx[i] - bx),
                    ds * (sy[i] - by), kr, ki, sb, k_tbl, h_s2, h_ws,
                    ws_r, ws_i, r_o, c_o, f_o,
                )
                for d in range(nd):
                    mb = b * box_stride + d * n_m
                    if qr is not None:
                        qjr = qr[d * n_src + i]
                        qji = (
                            qi[d * n_src + i]
                            if (is_helm != 0 and qi is not None) else 0.0
                        )
                        for m_i in range(n_m):
                            vr, vi = ws_r[f_o + m_i + 1], ws_i[f_o + m_i + 1]
                            out_re[mb + m_i] += qjr * vr - qji * vi
                            out_im[mb + m_i] += qjr * vi + qji * vr
                    if dr is not None:
                        jb = d * 2 * n_src + i
                        dxr, dyr = dr[jb], dr[jb + n_src]
                        dxi = di[jb] if (is_helm != 0 and di is not None) else 0.0
                        dyi = (
                            di[jb + n_src]
                            if (is_helm != 0 and di is not None) else 0.0
                        )
                        dpr_p, dpi_p = 0.5 * (dxr - dyi), 0.5 * (dxi + dyr)
                        dpr_m, dpi_m = 0.5 * (dxr + dyi), 0.5 * (dxi - dyr)
                        for m_i in range(n_m):
                            n = m_i - p
                            an = abs(n)
                            um = (
                                (abs(n - 1) > an) if is_p2l != 0
                                else (abs(n - 1) < an)
                            )
                            up = (
                                (abs(n + 1) > an) if is_p2l != 0
                                else (abs(n + 1) < an)
                            )
                            fmr, fmi = (kds_r if um else kms_r), (
                                kds_i if um else kms_i
                            )
                            fpr, fpi = (kds_r if up else kms_r), (
                                kds_i if up else kms_i
                            )
                            rm, im = ws_r[f_o + m_i], ws_i[f_o + m_i]
                            rp, ip = ws_r[f_o + m_i + 2], ws_i[f_o + m_i + 2]
                            vmr = sg_m * (dpr_m * rm - dpi_m * im)
                            vmi = sg_m * (dpr_m * im + dpi_m * rm)
                            vpr = sg_p * (dpr_p * rp - dpi_p * ip)
                            vpi = sg_p * (dpr_p * ip + dpi_p * rp)
                            out_re[mb + m_i] += (fmr * vmr - fmi * vmi) + (
                                fpr * vpr - fpi * vpi
                            )
                            out_im[mb + m_i] += (fmr * vmi + fmi * vmr) + (
                                fpr * vpi + fpi * vpr
                            )


@kernel(non_polyhedral=True)
def lir_bessel2d_eval(
    is_helm: Int, is_local: Int, p: Int, nd: Int, pg: Int, kr: Real, ki: Real,
    sc_r: Real, sc_i: Real, n_tbox: Int, n_tgt: Int, tgt_boxes: _Itb,
    level: _Ibx, s_lvl: _Rlv, centers: _Rcn, tgt_start: _Ibx, tgt_end: _Ibx,
    pair_offs: _Ipo, pair_src: _Ipr, tx: _Rt, ty: _Rt, c_re: _Rmp, c_im: _Rmpi,
    k_tbl: _K68, h_s2: _H28, h_ws: _H28, ws_r: _Rws, ws_i: _Rws,
    out_r: _Ro, out_i: _Roi | None = None,
) -> None:
    """2D Yukawa/Helmholtz L2P (``is_local=1``) or List-3 M2P (``is_local=0``)."""
    n_m, off = 2 * p + 1, p + (pg - 1)
    nc = 1 if pg == 1 else (3 if pg == 2 else 6)
    box_stride, w_span = nd * n_m, off + 4
    ws_stride = 2 * w_span + (2 * off + 4)
    k2r, k2i = kr * kr - ki * ki, 2.0 * kr * ki
    lap2_r = -0.5 * k2r if is_helm != 0 else 0.5 * k2r
    lap2_i = -0.5 * k2i if is_helm != 0 else 0.0
    qk2_r, qk2_i, is_sing = 0.25 * k2r, 0.25 * k2i, 0 if is_local != 0 else 1
    for bi in range(n_tbox):
        ar = local_scratch((Fin[6],), dtype=Real)
        ai = local_scratch((Fin[6],), dtype=Real)
        tb = tgt_boxes[bi]
        t0, t1 = tgt_start[tb], tgt_end[tb]
        if t1 <= t0:
            continue
        r_o = bi * ws_stride
        c_o, f_o = r_o + w_span, r_o + 2 * w_span
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb_box = pair_src[ki_i]
            cx, cy = centers[2 * sb_box], centers[2 * sb_box + 1]
            sb = s_lvl[level[sb_box]]
            isb = 1.0 / sb
            sb2, isb2 = sb * sb, isb * isb
            kds_r, kds_i = 0.5 * kr * isb, 0.5 * ki * isb
            kms_r, kms_i = 0.5 * kr * sb, 0.5 * ki * sb
            for i in range(t0, t1):
                _cl_bessel2d_basis_sub(
                    is_helm, is_sing, 2, off, tx[i] - cx, ty[i] - cy, kr, ki, sb,
                    k_tbl, h_s2, h_ws, ws_r, ws_i, r_o, c_o, f_o,
                )
                for d in range(nd):
                    cb, ob = sb_box * box_stride + d * n_m, d * 6 * n_tgt
                    for c0 in range(6):
                        ar[c0] = 0.0
                        ai[c0] = 0.0
                    dz2r, dz2i, dzb2r, dzb2i = 0.0, 0.0, 0.0, 0.0
                    for m_i in range(n_m):
                        l_v = m_i - p
                        lr, li_v = c_re[cb + m_i], c_im[cb + m_i]
                        k0 = f_o + l_v + off
                        vr, vi = ws_r[k0], ws_i[k0]
                        ar[0] += lr * vr - li_v * vi
                        ai[0] += lr * vi + li_v * vr
                        if pg >= 2:
                            al = abs(l_v)
                            um = (
                                (abs(l_v - 1) < al) if is_local != 0
                                else (abs(l_v - 1) > al)
                            )
                            up = (
                                (abs(l_v + 1) < al) if is_local != 0
                                else (abs(l_v + 1) > al)
                            )
                            fmr, fmi = (kds_r if um else kms_r), (
                                kds_i if um else kms_i
                            )
                            fpr, fpi = (kds_r if up else kms_r), (
                                kds_i if up else kms_i
                            )
                            tmr = fmr * ws_r[k0 - 1] - fmi * ws_i[k0 - 1]
                            tmi = fmr * ws_i[k0 - 1] + fmi * ws_r[k0 - 1]
                            tpr = fpr * ws_r[k0 + 1] - fpi * ws_i[k0 + 1]
                            tpi = fpr * ws_i[k0 + 1] + fpi * ws_r[k0 + 1]
                            dxr, dxi, dyr, dyi = 0.0, 0.0, 0.0, 0.0
                            if is_helm != 0:
                                dxr, dxi = tmr - tpr, tmi - tpi
                                dyr, dyi = -(tmi + tpi), tmr + tpr
                            elif is_local != 0:
                                dxr, dxi = tmr + tpr, tmi + tpi
                                dyr, dyi = -(tmi - tpi), tmr - tpr
                            else:
                                dxr, dxi = -(tmr + tpr), -(tmi + tpi)
                                dyr, dyi = tmi - tpi, -(tmr - tpr)
                            ar[1] += lr * dxr - li_v * dxi
                            ai[1] += lr * dxi + li_v * dxr
                            ar[2] += lr * dyr - li_v * dyi
                            ai[2] += lr * dyi + li_v * dyr
                        if pg == 3:
                            al, am2, ap2 = abs(l_v), abs(l_v - 2), abs(l_v + 2)
                            c2m = (am2 < al) if is_local != 0 else (am2 > al)
                            c2p = (ap2 < al) if is_local != 0 else (ap2 > al)
                            sm2 = 1.0 if am2 == al else (isb2 if c2m else sb2)
                            sp2 = 1.0 if ap2 == al else (isb2 if c2p else sb2)
                            wmr = sm2 * (
                                qk2_r * ws_r[k0 - 2] - qk2_i * ws_i[k0 - 2]
                            )
                            wmi = sm2 * (
                                qk2_r * ws_i[k0 - 2] + qk2_i * ws_r[k0 - 2]
                            )
                            wpr = sp2 * (
                                qk2_r * ws_r[k0 + 2] - qk2_i * ws_i[k0 + 2]
                            )
                            wpi = sp2 * (
                                qk2_r * ws_i[k0 + 2] + qk2_i * ws_r[k0 + 2]
                            )
                            dz2r += lr * wmr - li_v * wmi
                            dz2i += lr * wmi + li_v * wmr
                            dzb2r += lr * wpr - li_v * wpi
                            dzb2i += lr * wpi + li_v * wpr
                    if pg == 3:
                        l2r = lap2_r * ar[0] - lap2_i * ai[0]
                        l2i = lap2_r * ai[0] + lap2_i * ar[0]
                        sr, si = dz2r + dzb2r, dz2i + dzb2i
                        ar[3] = sr + l2r
                        ai[3] = si + l2i
                        ar[4] = -(dz2i - dzb2i)
                        ai[4] = dz2r - dzb2r
                        ar[5] = -sr + l2r
                        ai[5] = -si + l2i
                    for c in range(nc):
                        vr, vi = ar[c], ai[c]
                        out_r[ob + c * n_tgt + i] += sc_r * vr - sc_i * vi
                        if is_helm != 0 and out_i is not None:
                            out_i[ob + c * n_tgt + i] += sc_r * vi + sc_i * vr


_LIR_2D_SUBKERNELS = (
    ("_cl_bessel2d_basis_sub", _cl_bessel2d_basis_sub),
)

_LIR_2D_KERNELS = (
    ("p2p_2d_bessel", lir_p2p_2d_bessel, "bi"),
    ("bessel2d_radial", lir_bessel2d_radial, "idx"),
    ("bessel2d_src", lir_bessel2d_src, "bi"),
    ("bessel2d_eval", lir_bessel2d_eval, "bi"),
)
