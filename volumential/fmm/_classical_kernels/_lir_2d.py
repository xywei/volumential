# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Idiomatic Loopty LIR kernels for 2D Yukawa/Helmholtz P2P & Bessel far-field.

Replaces the legacy ``_ext_c_2d.py`` raw C99 string with checked
``@kernel(non_polyhedral=True)`` LIR kernels using caller-owned linear-memory
workspaces so every kernel fits within the 4 KiB freestanding WebAssembly
stack limit.
"""

from __future__ import annotations

import math

from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._classical_kernels._lir_special import (
    _cl_bessel_h_2d_sub,
    _cl_bessel_i_2d_sub,
    _cl_bessel_j_2d_sub,
    _cl_bessel_k01_sub,
    _cl_bessel_k_2d_sub,
    _cl_hankel1_01_sub,
    _n_ws_cl,
)


(
    _n_s2_cl, _n_t2_cl, _n_d2_cl, _n_d2i_cl, _n_d2p_cl, _n_d2pi_cl,
    _n_o2_cl, _n_o2i_cl, _n_bx2_cl, _n_tb2_cl, _n_po2_cl, _n_pr2_cl,
    _n_lv2_cl, _n_mp2_cl, _n_mp2i_cl, _n_cen2_cl,
) = dims(
    "n_s2_cl n_t2_cl n_d2_cl n_d2i_cl n_d2p_cl n_d2pi_cl "
    "n_o2_cl n_o2i_cl n_bx2_cl n_tb2_cl n_po2_cl n_pr2_cl "
    "n_lv2_cl n_mp2_cl n_mp2i_cl n_cen2_cl"
)


@kernel(non_polyhedral=True)
def _cl_p2p_2d_yuk_range_sub(
    nd: Int, has_chg: Int, has_dip: Int, pg: Int, kappa: Real, scale: Real,
    t0: Int, t1: Int, s0: Int, s1: Int, n_src: Int, n_tgt: Int,
    tx: Arr[Fin[_n_t2_cl], Real], ty: Arr[Fin[_n_t2_cl], Real],
    sx: Arr[Fin[_n_s2_cl], Real], sy: Arr[Fin[_n_s2_cl], Real],
    q: Arr[Fin[_n_d2_cl], Real], dip: Arr[Fin[_n_d2p_cl], Real],
    k_tbl: Arr[Fin[68], Real], out: Arr[Fin[_n_o2_cl], Real],
) -> None:
    """Evaluate 2D Yukawa P2P over ``[t0, t1) x [s0, s1)`` into ``out[d, 6, tgt]``."""
    k2, k3 = kappa * kappa, kappa * kappa * kappa
    k01 = local_scratch((Fin[2],), dtype=Real)
    for d in range(nd):
        o_base = d * 6 * n_tgt
        for i in range(t0, t1):
            txi, tyi = tx[i], ty[i]
            up, gx, gy, xx, xy, yy = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for j in range(s0, s1):
                dx, dy = txi - sx[j], tyi - sy[j]
                r2 = dx * dx + dy * dy
                if r2 == 0.0:
                    continue
                r = math.sqrt(r2)
                inv_r = 1.0 / r
                inv_r2 = inv_r * inv_r
                z = kappa * r
                _cl_bessel_k01_sub(z, k_tbl, k01)
                k0, k1 = k01[0], k01[1]
                a1 = -kappa * k1 * inv_r
                k2v = k0 + (2.0 / z) * k1
                a2 = k2 * k2v * inv_r2
                if has_chg != 0:
                    qj = q[d * n_src + j]
                    up += qj * k0
                    if pg >= 2:
                        gx += qj * a1 * dx
                        gy += qj * a1 * dy
                    if pg == 3:
                        xx += qj * (a1 + a2 * dx * dx)
                        xy += qj * (a2 * dx * dy)
                        yy += qj * (a1 + a2 * dy * dy)
                if has_dip != 0:
                    px, py = dip[d * 2 * n_src + j], dip[d * 2 * n_src + n_src + j]
                    al = px * dx + py * dy
                    up -= a1 * al
                    if pg >= 2:
                        gx -= a1 * px + a2 * al * dx
                        gy -= a1 * py + a2 * al * dy
                    if pg == 3:
                        a3 = -k3 * (k1 + (4.0 / z) * k2v) * (inv_r2 * inv_r)
                        xx -= a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx
                        xy -= a2 * (px * dy + py * dx) + a3 * al * dx * dy
                        yy -= a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy
            out[o_base + i] += scale * up
            if pg >= 2:
                out[o_base + n_tgt + i] += scale * gx
                out[o_base + 2 * n_tgt + i] += scale * gy
            if pg == 3:
                out[o_base + 3 * n_tgt + i] += scale * xx
                out[o_base + 4 * n_tgt + i] += scale * xy
                out[o_base + 5 * n_tgt + i] += scale * yy


@kernel(non_polyhedral=True)
def _cl_p2p_2d_helm_range_sub(
    nd: Int, has_chg: Int, has_dip: Int, pg: Int,
    kr: Real, ki: Real, sc_r: Real, sc_i: Real,
    t0: Int, t1: Int, s0: Int, s1: Int, n_src: Int, n_tgt: Int,
    tx: Arr[Fin[_n_t2_cl], Real], ty: Arr[Fin[_n_t2_cl], Real],
    sx: Arr[Fin[_n_s2_cl], Real], sy: Arr[Fin[_n_s2_cl], Real],
    qr: Arr[Fin[_n_d2_cl], Real], qi: Arr[Fin[_n_d2i_cl], Real],
    dr: Arr[Fin[_n_d2p_cl], Real], di: Arr[Fin[_n_d2pi_cl], Real],
    h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    out_r: Arr[Fin[_n_o2_cl], Real], out_i: Arr[Fin[_n_o2i_cl], Real],
) -> None:
    """Evaluate 2D complex Helmholtz P2P over ``[t0, t1) x [s0, s1)``."""
    k2r, k2i = kr * kr - ki * ki, 2.0 * kr * ki
    k3r, k3i = k2r * kr - k2i * ki, k2r * ki + k2i * kr
    h01 = local_scratch((Fin[4],), dtype=Real)
    for d in range(nd):
        o_base = d * 6 * n_tgt
        for i in range(t0, t1):
            txi, tyi = tx[i], ty[i]
            upr, upi, gxr, gxi, gyr, gyi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            xxr, xxi, xyr, xyi, yyr, yyi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for j in range(s0, s1):
                dx, dy = txi - sx[j], tyi - sy[j]
                r2 = dx * dx + dy * dy
                if r2 == 0.0:
                    continue
                r = math.sqrt(r2)
                inv_r = 1.0 / r
                inv_r2 = inv_r * inv_r
                zr, zi = kr * r, ki * r
                _cl_hankel1_01_sub(zr, zi, h_s2, h_ws, h01)
                h0r, h0i, h1r, h1i = h01[0], h01[1], h01[2], h01[3]
                a1r = -(kr * h1r - ki * h1i) * inv_r
                a1i = -(kr * h1i + ki * h1r) * inv_r
                inv_z2 = 1.0 / (zr * zr + zi * zi)
                izr, izi = zr * inv_z2, -zi * inv_z2
                h2r = 2.0 * (izr * h1r - izi * h1i) - h0r
                h2i = 2.0 * (izr * h1i + izi * h1r) - h0i
                a2r = (k2r * h2r - k2i * h2i) * inv_r2
                a2i = (k2r * h2i + k2i * h2r) * inv_r2
                if has_chg != 0:
                    qjr, qji = qr[d * n_src + j], qi[d * n_src + j]
                    upr += qjr * h0r - qji * h0i
                    upi += qjr * h0i + qji * h0r
                    if pg >= 2:
                        c1r, c1i = qjr * a1r - qji * a1i, qjr * a1i + qji * a1r
                        gxr, gxi = gxr + c1r * dx, gxi + c1i * dx
                        gyr, gyi = gyr + c1r * dy, gyi + c1i * dy
                    if pg == 3:
                        c1r, c1i = qjr * a1r - qji * a1i, qjr * a1i + qji * a1r
                        c2r, c2i = qjr * a2r - qji * a2i, qjr * a2i + qji * a2r
                        xxr, xxi = xxr + c1r + c2r * dx * dx, xxi + c1i + c2i * dx * dx
                        xyr, xyi = xyr + c2r * dx * dy, xyi + c2i * dx * dy
                        yyr, yyi = yyr + c1r + c2r * dy * dy, yyi + c1i + c2i * dy * dy
                if has_dip != 0:
                    pxr, pyr = dr[d * 2 * n_src + j], dr[d * 2 * n_src + n_src + j]
                    pxi, pyi = di[d * 2 * n_src + j], di[d * 2 * n_src + n_src + j]
                    alr, ali = pxr * dx + pyr * dy, pxi * dx + pyi * dy
                    upr -= a1r * alr - a1i * ali
                    upi -= a1r * ali + a1i * alr
                    if pg >= 2:
                        a2ar, a2ai = a2r * alr - a2i * ali, a2r * ali + a2i * alr
                        gxr -= (a1r * pxr - a1i * pxi) + a2ar * dx
                        gxi -= (a1r * pxi + a1i * pxr) + a2ai * dx
                        gyr -= (a1r * pyr - a1i * pyi) + a2ar * dy
                        gyi -= (a1r * pyi + a1i * pyr) + a2ai * dy
                    if pg == 3:
                        h3r = 4.0 * (izr * h2r - izi * h2i) - h1r
                        h3i = 4.0 * (izr * h2i + izi * h2r) - h1i
                        inv_r3 = inv_r2 * inv_r
                        a3r = -(k3r * h3r - k3i * h3i) * inv_r3
                        a3i = -(k3r * h3i + k3i * h3r) * inv_r3
                        a3ar, a3ai = a3r * alr - a3i * ali, a3r * ali + a3i * alr
                        txxr, txxi = alr + 2.0 * pxr * dx, ali + 2.0 * pxi * dx
                        txyr, txyi = pxr * dy + pyr * dx, pxi * dy + pyi * dx
                        tyyr, tyyi = alr + 2.0 * pyr * dy, ali + 2.0 * pyi * dy
                        xxr -= (a2r * txxr - a2i * txxi) + a3ar * dx * dx
                        xxi -= (a2r * txxi + a2i * txxr) + a3ai * dx * dx
                        xyr -= (a2r * txyr - a2i * txyi) + a3ar * dx * dy
                        xyi -= (a2r * txyi + a2i * txyr) + a3ai * dx * dy
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3ar * dy * dy
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ai * dy * dy
            out_r[o_base + i] += sc_r * upr - sc_i * upi
            out_i[o_base + i] += sc_r * upi + sc_i * upr
            if pg >= 2:
                out_r[o_base + n_tgt + i] += sc_r * gxr - sc_i * gxi
                out_i[o_base + n_tgt + i] += sc_r * gxi + sc_i * gxr
                out_r[o_base + 2 * n_tgt + i] += sc_r * gyr - sc_i * gyi
                out_i[o_base + 2 * n_tgt + i] += sc_r * gyi + sc_i * gyr
            if pg == 3:
                out_r[o_base + 3 * n_tgt + i] += sc_r * xxr - sc_i * xxi
                out_i[o_base + 3 * n_tgt + i] += sc_r * xxi + sc_i * xxr
                out_r[o_base + 4 * n_tgt + i] += sc_r * xyr - sc_i * xyi
                out_i[o_base + 4 * n_tgt + i] += sc_r * xyi + sc_i * xyr
                out_r[o_base + 5 * n_tgt + i] += sc_r * yyr - sc_i * yyi
                out_i[o_base + 5 * n_tgt + i] += sc_r * yyi + sc_i * yyr


@kernel(non_polyhedral=True)
def lir_p2p_2d_yuk(
    is_direct: Int, nd: Int, has_chg: Int, has_dip: Int, pg: Int, kappa: Real, scale: Real,
    n_work: Int, n_src: Int, n_tgt: Int,
    tgt_boxes: Arr[Fin[_n_tb2_cl], Int], tgt_start: Arr[Fin[_n_bx2_cl], Int], tgt_end: Arr[Fin[_n_bx2_cl], Int],
    src_start: Arr[Fin[_n_bx2_cl], Int], src_end: Arr[Fin[_n_bx2_cl], Int],
    pair_offs: Arr[Fin[_n_po2_cl], Int], pair_src: Arr[Fin[_n_pr2_cl], Int],
    tx: Arr[Fin[_n_t2_cl], Real], ty: Arr[Fin[_n_t2_cl], Real],
    sx: Arr[Fin[_n_s2_cl], Real], sy: Arr[Fin[_n_s2_cl], Real],
    q: Arr[Fin[_n_d2_cl], Real], dip: Arr[Fin[_n_d2p_cl], Real],
    k_tbl: Arr[Fin[68], Real], out: Arr[Fin[_n_o2_cl], Real],
) -> None:
    """Unified 2D Yukawa direct (``is_direct=1``) and ragged box-list P2P (``is_direct=0``)."""
    for bi in range(n_work):
        if is_direct != 0:
            _cl_p2p_2d_yuk_range_sub(
                nd, has_chg, has_dip, pg, kappa, scale, bi, bi + 1, 0, n_src, n_src, n_tgt,
                tx, ty, sx, sy, q, dip, k_tbl, out,
            )
        else:
            tb = tgt_boxes[bi]
            t0, t1 = tgt_start[tb], tgt_end[tb]
            if t1 <= t0:
                continue
            for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
                sb = pair_src[ki_i]
                s0, s1 = src_start[sb], src_end[sb]
                if s1 > s0:
                    _cl_p2p_2d_yuk_range_sub(
                        nd, has_chg, has_dip, pg, kappa, scale, t0, t1, s0, s1, n_src, n_tgt,
                        tx, ty, sx, sy, q, dip, k_tbl, out,
                    )


@kernel(non_polyhedral=True)
def lir_p2p_2d_helm(
    is_direct: Int, nd: Int, has_chg: Int, has_dip: Int, pg: Int,
    kr: Real, ki: Real, sc_r: Real, sc_i: Real, n_work: Int, n_src: Int, n_tgt: Int,
    tgt_boxes: Arr[Fin[_n_tb2_cl], Int], tgt_start: Arr[Fin[_n_bx2_cl], Int], tgt_end: Arr[Fin[_n_bx2_cl], Int],
    src_start: Arr[Fin[_n_bx2_cl], Int], src_end: Arr[Fin[_n_bx2_cl], Int],
    pair_offs: Arr[Fin[_n_po2_cl], Int], pair_src: Arr[Fin[_n_pr2_cl], Int],
    tx: Arr[Fin[_n_t2_cl], Real], ty: Arr[Fin[_n_t2_cl], Real],
    sx: Arr[Fin[_n_s2_cl], Real], sy: Arr[Fin[_n_s2_cl], Real],
    qr: Arr[Fin[_n_d2_cl], Real], qi: Arr[Fin[_n_d2i_cl], Real],
    dr: Arr[Fin[_n_d2p_cl], Real], di: Arr[Fin[_n_d2pi_cl], Real],
    h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    out_r: Arr[Fin[_n_o2_cl], Real], out_i: Arr[Fin[_n_o2i_cl], Real],
) -> None:
    """Unified 2D complex Helmholtz direct (``is_direct=1``) and ragged box-list P2P."""
    for bi in range(n_work):
        if is_direct != 0:
            _cl_p2p_2d_helm_range_sub(
                nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i, bi, bi + 1, 0, n_src, n_src, n_tgt,
                tx, ty, sx, sy, qr, qi, dr, di, h_s2, h_ws, out_r, out_i,
            )
        else:
            tb = tgt_boxes[bi]
            t0, t1 = tgt_start[tb], tgt_end[tb]
            if t1 <= t0:
                continue
            for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
                sb = pair_src[ki_i]
                s0, s1 = src_start[sb], src_end[sb]
                if s1 > s0:
                    _cl_p2p_2d_helm_range_sub(
                        nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i, t0, t1, s0, s1, n_src, n_tgt,
                        tx, ty, sx, sy, qr, qi, dr, di, h_s2, h_ws, out_r, out_i,
                    )


@kernel(non_polyhedral=True)
def _cl_bessel2d_basis_sub(
    is_helm: Int, is_singular: Int, mode_sgn: Int, nmax: Int,
    dx: Real, dy: Real, kr: Real, ki: Real, sb: Real,
    k_tbl: Arr[Fin[68], Real], h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    ws_r: Arr[Fin[_n_ws_cl], Real], ws_i: Arr[Fin[_n_ws_cl], Real],
    r_o: Int, c_o: Int, f_o: Int,
) -> None:
    """Fill 2D cylindrical Graf basis ``ws[f_o + 0..2*nmax]`` for P2M (0), L4 (1), Eval (2)."""
    r = math.sqrt(dx * dx + dy * dy)
    c1 = dx / r if r > 0.0 else 1.0
    s1 = dy / r if r > 0.0 else 0.0
    ws_r[c_o] = 1.0
    ws_i[c_o] = 0.0
    for n in range(1, nmax + 1):
        ws_r[c_o + n] = ws_r[c_o + n - 1] * c1 - ws_i[c_o + n - 1] * s1
        ws_i[c_o + n] = ws_i[c_o + n - 1] * c1 + ws_r[c_o + n - 1] * s1
    if is_singular == 0:
        if is_helm == 0:
            _cl_bessel_i_2d_sub(nmax, kr * r, sb, ws_r, r_o)
            for n in range(nmax + 1):
                ws_i[r_o + n] = 0.0
        else:
            _cl_bessel_j_2d_sub(nmax, kr * r, ki * r, sb, ws_r, ws_i, r_o)
    elif is_helm == 0:
        _cl_bessel_k_2d_sub(nmax, kr * r, sb, k_tbl, ws_r, r_o)
        for n in range(nmax + 1):
            ws_i[r_o + n] = 0.0
    else:
        _cl_bessel_h_2d_sub(nmax, kr * r, ki * r, sb, h_s2, h_ws, ws_r, ws_i, r_o)
    for idx in range(2 * nmax + 1):
        n = idx - nmax
        an = abs(n)
        sg = 1.0
        if mode_sgn == 1:
            if (is_helm == 0 and (an % 2) != 0) or (is_helm != 0 and n > 0 and (an % 2) != 0):
                sg = -1.0
        elif is_helm != 0 and n < 0 and (an % 2) != 0:
            sg = -1.0
        er = ws_r[c_o + an]
        conj = 1 if mode_sgn != 2 else 0
        ei = (-ws_i[c_o + an] if n >= 0 else ws_i[c_o + an]) if conj != 0 else (ws_i[c_o + an] if n >= 0 else -ws_i[c_o + an])
        br, bi_v = sg * ws_r[r_o + an], sg * ws_i[r_o + an]
        ws_r[f_o + idx] = br * er - bi_v * ei
        ws_i[f_o + idx] = br * ei + bi_v * er


@kernel(non_polyhedral=True)
def lir_bessel2d_radial(
    is_helm: Int, is_singular: Int, p_max: Int, n_pts: Int, kr: Real, ki: Real,
    radii: Arr[Fin[_n_t2_cl], Real], scales: Arr[Fin[_n_t2_cl], Real],
    k_tbl: Arr[Fin[68], Real], h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    out_r: Arr[Fin[_n_mp2_cl], Real], out_i: Arr[Fin[_n_mp2_cl], Real],
) -> None:
    """Batch 2D scaled Bessel/Hankel radial evaluation for M2M/M2L/L2L tables."""
    stride = p_max + 1
    for idx in range(n_pts):
        r, sc, base = radii[idx], scales[idx], idx * stride
        if is_helm == 0:
            if is_singular == 0:
                _cl_bessel_i_2d_sub(p_max, kr * r, sc, out_r, base)
            else:
                _cl_bessel_k_2d_sub(p_max, kr * r, sc, k_tbl, out_r, base)
            for n in range(stride):
                out_i[base + n] = 0.0
        elif is_singular == 0:
            _cl_bessel_j_2d_sub(p_max, kr * r, ki * r, sc, out_r, out_i, base)
        else:
            _cl_bessel_h_2d_sub(p_max, kr * r, ki * r, sc, h_s2, h_ws, out_r, out_i, base)


@kernel(non_polyhedral=True)
def lir_bessel2d_p2m(
    is_helm: Int, p: Int, nd: Int, has_chg: Int, has_dip: Int, kr: Real, ki: Real,
    n_leaves: Int, n_src: Int,
    leaf_boxes: Arr[Fin[_n_tb2_cl], Int], level: Arr[Fin[_n_bx2_cl], Int],
    s_lvl: Arr[Fin[_n_lv2_cl], Real], centers: Arr[Fin[_n_cen2_cl], Real],
    src_start: Arr[Fin[_n_bx2_cl], Int], src_end: Arr[Fin[_n_bx2_cl], Int],
    sx: Arr[Fin[_n_s2_cl], Real], sy: Arr[Fin[_n_s2_cl], Real],
    qr: Arr[Fin[_n_d2_cl], Real], qi: Arr[Fin[_n_d2i_cl], Real],
    dr: Arr[Fin[_n_d2p_cl], Real], di: Arr[Fin[_n_d2pi_cl], Real],
    k_tbl: Arr[Fin[68], Real], h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    ws_r: Arr[Fin[_n_ws_cl], Real], ws_i: Arr[Fin[_n_ws_cl], Real],
    mp_re: Arr[Fin[_n_mp2_cl], Real], mp_im: Arr[Fin[_n_mp2i_cl], Real],
) -> None:
    """2D Yukawa/Helmholtz P2M over adaptive leaves into ``mp_re, mp_im``."""
    n_m, box_stride = 2 * p + 1, nd * (2 * p + 1)
    w_span = p + 4
    ws_stride = 2 * w_span + (2 * p + 6)
    sign_p = -1.0 if is_helm != 0 else 1.0
    for li in range(n_leaves):
        b = leaf_boxes[li]
        s0, s1 = src_start[b], src_end[b]
        if s1 <= s0:
            continue
        bx, by, sb = centers[2 * b], centers[2 * b + 1], s_lvl[level[b]]
        inv_sb = 1.0 / sb
        kds_r, kds_i, kms_r, kms_i = kr * inv_sb, ki * inv_sb, kr * sb, ki * sb
        r_o = li * ws_stride
        c_o, f_o = r_o + w_span, r_o + 2 * w_span
        for i in range(s0, s1):
            _cl_bessel2d_basis_sub(
                is_helm, 0, 0, p + 1, sx[i] - bx, sy[i] - by, kr, ki, sb,
                k_tbl, h_s2, h_ws, ws_r, ws_i, r_o, c_o, f_o,
            )
            for d in range(nd):
                mb = b * box_stride + d * n_m
                if has_chg != 0:
                    qjr = qr[d * n_src + i]
                    qji = qi[d * n_src + i] if is_helm != 0 else 0.0
                    for m_i in range(n_m):
                        vr, vi = ws_r[f_o + m_i + 1], ws_i[f_o + m_i + 1]
                        mp_re[mb + m_i] += qjr * vr - qji * vi
                        mp_im[mb + m_i] += qjr * vi + qji * vr
                if has_dip != 0:
                    dxr, dyr = dr[d * 2 * n_src + i], dr[d * 2 * n_src + n_src + i]
                    dxi = di[d * 2 * n_src + i] if is_helm != 0 else 0.0
                    dyi = di[d * 2 * n_src + n_src + i] if is_helm != 0 else 0.0
                    dpr_p, dpi_p = 0.5 * (dxr - dyi), 0.5 * (dxi + dyr)
                    dpr_m, dpi_m = 0.5 * (dxr + dyi), 0.5 * (dxi - dyr)
                    for m_i in range(n_m):
                        n = m_i - p
                        an = abs(n)
                        km_r = kds_r if abs(n - 1) < an else kms_r
                        km_i = kds_i if abs(n - 1) < an else kms_i
                        kp_r = kds_r if abs(n + 1) < an else kms_r
                        kp_i = kds_i if abs(n + 1) < an else kms_i
                        vm_r = dpr_m * ws_r[f_o + m_i] - dpi_m * ws_i[f_o + m_i]
                        vm_i = dpr_m * ws_i[f_o + m_i] + dpi_m * ws_r[f_o + m_i]
                        vp_r = sign_p * (dpr_p * ws_r[f_o + m_i + 2] - dpi_p * ws_i[f_o + m_i + 2])
                        vp_i = sign_p * (dpr_p * ws_i[f_o + m_i + 2] + dpi_p * ws_r[f_o + m_i + 2])
                        mp_re[mb + m_i] += (km_r * vm_r - km_i * vm_i) + (kp_r * vp_r - kp_i * vp_i)
                        mp_im[mb + m_i] += (km_r * vm_i + km_i * vm_r) + (kp_r * vp_i + kp_i * vp_r)


@kernel(non_polyhedral=True)
def lir_bessel2d_list4_p2l(
    is_helm: Int, p: Int, nd: Int, has_chg: Int, has_dip: Int, kr: Real, ki: Real,
    n_tbox: Int, n_src: Int,
    tgt_boxes: Arr[Fin[_n_tb2_cl], Int], level: Arr[Fin[_n_bx2_cl], Int],
    s_lvl: Arr[Fin[_n_lv2_cl], Real], centers: Arr[Fin[_n_cen2_cl], Real],
    src_start: Arr[Fin[_n_bx2_cl], Int], src_end: Arr[Fin[_n_bx2_cl], Int],
    pair_offs: Arr[Fin[_n_po2_cl], Int], pair_src: Arr[Fin[_n_pr2_cl], Int],
    sx: Arr[Fin[_n_s2_cl], Real], sy: Arr[Fin[_n_s2_cl], Real],
    qr: Arr[Fin[_n_d2_cl], Real], qi: Arr[Fin[_n_d2i_cl], Real],
    dr: Arr[Fin[_n_d2p_cl], Real], di: Arr[Fin[_n_d2pi_cl], Real],
    k_tbl: Arr[Fin[68], Real], h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    ws_r: Arr[Fin[_n_ws_cl], Real], ws_i: Arr[Fin[_n_ws_cl], Real],
    lc_re: Arr[Fin[_n_mp2_cl], Real], lc_im: Arr[Fin[_n_mp2i_cl], Real],
) -> None:
    """2D Yukawa/Helmholtz List-4 P2L into ``lc_re, lc_im[box, nd, 2p+1]``."""
    n_m, box_stride = 2 * p + 1, nd * (2 * p + 1)
    w_span = p + 4
    ws_stride = 2 * w_span + (2 * p + 6)
    sg_m = -1.0 if is_helm == 0 else 1.0
    for bi in range(n_tbox):
        b = tgt_boxes[bi]
        bx, by, sb = centers[2 * b], centers[2 * b + 1], s_lvl[level[b]]
        inv_sb = 1.0 / sb
        kds_r, kds_i, kms_r, kms_i = kr * inv_sb, ki * inv_sb, kr * sb, ki * sb
        u_o = bi * ws_stride
        c_o, f_o = u_o + w_span, u_o + 2 * w_span
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb_box = pair_src[ki_i]
            for j in range(src_start[sb_box], src_end[sb_box]):
                _cl_bessel2d_basis_sub(
                    is_helm, 1, 1, p + 1, bx - sx[j], by - sy[j], kr, ki, sb,
                    k_tbl, h_s2, h_ws, ws_r, ws_i, u_o, c_o, f_o,
                )
                for d in range(nd):
                    lb = b * box_stride + d * n_m
                    if has_chg != 0:
                        qjr = qr[d * n_src + j]
                        qji = qi[d * n_src + j] if is_helm != 0 else 0.0
                        for m_i in range(n_m):
                            vr, vi = ws_r[f_o + m_i + 1], ws_i[f_o + m_i + 1]
                            lc_re[lb + m_i] += qjr * vr - qji * vi
                            lc_im[lb + m_i] += qjr * vi + qji * vr
                    if has_dip != 0:
                        dxr, dyr = dr[d * 2 * n_src + j], dr[d * 2 * n_src + n_src + j]
                        dxi = di[d * 2 * n_src + j] if is_helm != 0 else 0.0
                        dyi = di[d * 2 * n_src + n_src + j] if is_helm != 0 else 0.0
                        dpr_p, dpi_p = 0.5 * (dxr - dyi), 0.5 * (dxi + dyr)
                        dpr_m, dpi_m = 0.5 * (dxr + dyi), 0.5 * (dxi - dyr)
                        for m_i in range(n_m):
                            l_v = m_i - p
                            al = abs(l_v)
                            fm_r = kms_r if abs(l_v - 1) < al else kds_r
                            fm_i = kms_i if abs(l_v - 1) < al else kds_i
                            fp_r = kms_r if abs(l_v + 1) < al else kds_r
                            fp_i = kms_i if abs(l_v + 1) < al else kds_i
                            vm_r = sg_m * (dpr_m * ws_r[f_o + m_i] - dpi_m * ws_i[f_o + m_i])
                            vm_i = sg_m * (dpr_m * ws_i[f_o + m_i] + dpi_m * ws_r[f_o + m_i])
                            vp_r = -(dpr_p * ws_r[f_o + m_i + 2] - dpi_p * ws_i[f_o + m_i + 2])
                            vp_i = -(dpr_p * ws_i[f_o + m_i + 2] + dpi_p * ws_r[f_o + m_i + 2])
                            lc_re[lb + m_i] += (fm_r * vm_r - fm_i * vm_i) + (fp_r * vp_r - fp_i * vp_i)
                            lc_im[lb + m_i] += (fm_r * vm_i + fm_i * vm_r) + (fp_r * vp_i + fp_i * vp_r)


@kernel(non_polyhedral=True)
def lir_bessel2d_eval(
    is_helm: Int, is_local: Int, p: Int, nd: Int, pg: Int,
    kr: Real, ki: Real, sc_r: Real, sc_i: Real, n_tbox: Int, n_tgt: Int,
    tgt_boxes: Arr[Fin[_n_tb2_cl], Int], level: Arr[Fin[_n_bx2_cl], Int],
    s_lvl: Arr[Fin[_n_lv2_cl], Real], centers: Arr[Fin[_n_cen2_cl], Real],
    tgt_start: Arr[Fin[_n_bx2_cl], Int], tgt_end: Arr[Fin[_n_bx2_cl], Int],
    pair_offs: Arr[Fin[_n_po2_cl], Int], pair_src: Arr[Fin[_n_pr2_cl], Int],
    tx: Arr[Fin[_n_t2_cl], Real], ty: Arr[Fin[_n_t2_cl], Real],
    c_re: Arr[Fin[_n_mp2_cl], Real], c_im: Arr[Fin[_n_mp2i_cl], Real],
    k_tbl: Arr[Fin[68], Real], h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    ws_r: Arr[Fin[_n_ws_cl], Real], ws_i: Arr[Fin[_n_ws_cl], Real],
    out_r: Arr[Fin[_n_o2_cl], Real], out_i: Arr[Fin[_n_o2i_cl], Real],
) -> None:
    """2D Yukawa/Helmholtz L2P (``is_local=1``) or List-3 M2P (``is_local=0``)."""
    n_m, box_stride = 2 * p + 1, nd * (2 * p + 1)
    pad = pg - 1
    off = p + pad
    w_span = off + 4
    ws_stride = 2 * w_span + (2 * off + 4)
    k2r, k2i = kr * kr - ki * ki, 2.0 * kr * ki
    lap2_r = -0.5 * k2r if is_helm != 0 else 0.5 * k2r
    lap2_i = -0.5 * k2i if is_helm != 0 else 0.0
    qk2_r, qk2_i = 0.25 * k2r, 0.25 * k2i
    is_sing = 0 if is_local != 0 else 1
    for bi in range(n_tbox):
        tb = tgt_boxes[bi]
        t0, t1 = tgt_start[tb], tgt_end[tb]
        if t1 <= t0:
            continue
        r_o = bi * ws_stride
        c_o, f_o = r_o + w_span, r_o + 2 * w_span
        for ki_i in range(pair_offs[bi], pair_offs[bi + 1]):
            sb_box = pair_src[ki_i]
            cx, cy, sb = centers[2 * sb_box], centers[2 * sb_box + 1], s_lvl[level[sb_box]]
            inv_sb = 1.0 / sb
            sb2, inv_sb2 = sb * sb, inv_sb * inv_sb
            kds_r, kds_i, kms_r, kms_i = 0.5 * kr * inv_sb, 0.5 * ki * inv_sb, 0.5 * kr * sb, 0.5 * ki * sb
            for i in range(t0, t1):
                _cl_bessel2d_basis_sub(
                    is_helm, is_sing, 2, off, tx[i] - cx, ty[i] - cy, kr, ki, sb,
                    k_tbl, h_s2, h_ws, ws_r, ws_i, r_o, c_o, f_o,
                )
                for d in range(nd):
                    cb, ob = sb_box * box_stride + d * n_m, d * 6 * n_tgt
                    upr, upi, gxr, gxi, gyr, gyi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    dz2r, dz2i, dzb2r, dzb2i = 0.0, 0.0, 0.0, 0.0
                    for m_i in range(n_m):
                        l_v = m_i - p
                        lr, li_v = c_re[cb + m_i], c_im[cb + m_i]
                        vr, vi = ws_r[f_o + l_v + off], ws_i[f_o + l_v + off]
                        upr += lr * vr - li_v * vi
                        upi += lr * vi + li_v * vr
                        if pg >= 2:
                            al, am1, ap1 = abs(l_v), abs(l_v - 1), abs(l_v + 1)
                            use_m = (am1 < al) if is_local != 0 else (am1 > al)
                            use_p = (ap1 < al) if is_local != 0 else (ap1 > al)
                            fm_r = kds_r if use_m else kms_r
                            fm_i = kds_i if use_m else kms_i
                            fp_r = kds_r if use_p else kms_r
                            fp_i = kds_i if use_p else kms_i
                            tm_r = fm_r * ws_r[f_o + l_v - 1 + off] - fm_i * ws_i[f_o + l_v - 1 + off]
                            tm_i = fm_r * ws_i[f_o + l_v - 1 + off] + fm_i * ws_r[f_o + l_v - 1 + off]
                            tp_r = fp_r * ws_r[f_o + l_v + 1 + off] - fp_i * ws_i[f_o + l_v + 1 + off]
                            tp_i = fp_r * ws_i[f_o + l_v + 1 + off] + fp_i * ws_r[f_o + l_v + 1 + off]
                            dx_fr, dx_fi, dy_fr, dy_fi = 0.0, 0.0, 0.0, 0.0
                            if is_helm != 0:
                                dx_fr, dx_fi, dy_fr, dy_fi = tm_r - tp_r, tm_i - tp_i, -(tm_i + tp_i), tm_r + tp_r
                            elif is_local != 0:
                                dx_fr, dx_fi, dy_fr, dy_fi = tm_r + tp_r, tm_i + tp_i, -(tm_i - tp_i), tm_r - tp_r
                            else:
                                dx_fr, dx_fi, dy_fr, dy_fi = -(tm_r + tp_r), -(tm_i + tp_i), tm_i - tp_i, -(tm_r - tp_r)
                            gxr += lr * dx_fr - li_v * dx_fi
                            gxi += lr * dx_fi + li_v * dx_fr
                            gyr += lr * dy_fr - li_v * dy_fi
                            gyi += lr * dy_fi + li_v * dy_fr
                        if pg == 3:
                            al, am2, ap2 = abs(l_v), abs(l_v - 2), abs(l_v + 2)
                            sm2 = 1.0 if am2 == al else (inv_sb2 if ((am2 < al) if is_local != 0 else (am2 > al)) else sb2)
                            sp2 = 1.0 if ap2 == al else (inv_sb2 if ((ap2 < al) if is_local != 0 else (ap2 > al)) else sb2)
                            wm_r = sm2 * (qk2_r * ws_r[f_o + l_v - 2 + off] - qk2_i * ws_i[f_o + l_v - 2 + off])
                            wm_i = sm2 * (qk2_r * ws_i[f_o + l_v - 2 + off] + qk2_i * ws_r[f_o + l_v - 2 + off])
                            wp_r = sp2 * (qk2_r * ws_r[f_o + l_v + 2 + off] - qk2_i * ws_i[f_o + l_v + 2 + off])
                            wp_i = sp2 * (qk2_r * ws_i[f_o + l_v + 2 + off] + qk2_i * ws_r[f_o + l_v + 2 + off])
                            dz2r += lr * wm_r - li_v * wm_i
                            dz2i += lr * wm_i + li_v * wm_r
                            dzb2r += lr * wp_r - li_v * wp_i
                            dzb2i += lr * wp_i + li_v * wp_r
                    out_r[ob + i] += sc_r * upr - sc_i * upi
                    if is_helm != 0:
                        out_i[ob + i] += sc_r * upi + sc_i * upr
                    if pg >= 2:
                        out_r[ob + n_tgt + i] += sc_r * gxr - sc_i * gxi
                        out_r[ob + 2 * n_tgt + i] += sc_r * gyr - sc_i * gyi
                        if is_helm != 0:
                            out_i[ob + n_tgt + i] += sc_r * gxi + sc_i * gxr
                            out_i[ob + 2 * n_tgt + i] += sc_r * gyi + sc_i * gyr
                    if pg == 3:
                        l2ur, l2ui = lap2_r * upr - lap2_i * upi, lap2_r * upi + lap2_i * upr
                        s_r, s_i = dz2r + dzb2r, dz2i + dzb2i
                        d_r, d_i = dz2r - dzb2r, dz2i - dzb2i
                        hxxr, hxxi = s_r + l2ur, s_i + l2ui
                        hyyr, hyyi = -s_r + l2ur, -s_i + l2ui
                        hxyr, hxyi = -d_i, d_r
                        out_r[ob + 3 * n_tgt + i] += sc_r * hxxr - sc_i * hxxi
                        out_r[ob + 4 * n_tgt + i] += sc_r * hxyr - sc_i * hxyi
                        out_r[ob + 5 * n_tgt + i] += sc_r * hyyr - sc_i * hyyi
                        if is_helm != 0:
                            out_i[ob + 3 * n_tgt + i] += sc_r * hxxi + sc_i * hxxr
                            out_i[ob + 4 * n_tgt + i] += sc_r * hxyi + sc_i * hxyr
                            out_i[ob + 5 * n_tgt + i] += sc_r * hyyi + sc_i * hyyr


_LIR_2D_SUBKERNELS = (
    ("_cl_p2p_2d_yuk_range_sub", _cl_p2p_2d_yuk_range_sub),
    ("_cl_p2p_2d_helm_range_sub", _cl_p2p_2d_helm_range_sub),
    ("_cl_bessel2d_basis_sub", _cl_bessel2d_basis_sub),
)

_LIR_2D_KERNELS = (
    ("p2p_2d_yuk", lir_p2p_2d_yuk, "bi"),
    ("p2p_2d_helm", lir_p2p_2d_helm, "bi"),
    ("bessel2d_radial", lir_bessel2d_radial, "idx"),
    ("bessel2d_p2m", lir_bessel2d_p2m, "li"),
    ("bessel2d_list4_p2l", lir_bessel2d_list4_p2l, "bi"),
    ("bessel2d_eval", lir_bessel2d_eval, "bi"),
)
