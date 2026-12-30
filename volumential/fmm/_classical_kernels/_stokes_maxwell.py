# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""2D/3D Stokes and 3D Maxwell Loopty direct and List-1 P2P kernels."""

from __future__ import annotations

from loopty import (
    Arr,
    Const,
    Fin,
    kernel,
    let,
    scratch,
)
from loopty.math import cos, exp, log, sin, sqrt, where

from volumential.fmm._classical_kernels._dims import (
    _W,
    _chunk_nbrs_cl,
    _chunk_pts_cl,
    _l1_nbr_cl,
    _n_lv_cl,
    _n_src_cl,
    _n_st_cl,
    _n_tt_cl,
    _nd_cl,
    _T_cl,
)


@kernel
def direct_stokes3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[9], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    c_f: _T_cl,  # pyright: ignore
    c_fp: _T_cl,  # pyright: ignore
    c_s: _T_cl,  # pyright: ignore
    c_sp: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[13], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_f: Const[bool] = True,  # pyright: ignore
    has_s: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 2,  # pyright: ignore
    want_p: Const[bool] = True,  # pyright: ignore
):
    """SIMD-tiled 3D Stokes direct P2P with packed ``(f, m, n)`` densities."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[13], Fin[_W]), dtype=_T_cl)
            rx_b = scratch((Fin[_W],), dtype=_T_cl)
            ry_b = scratch((Fin[_W],), dtype=_T_cl)
            rz_b = scratch((Fin[_W],), dtype=_T_cl)
            ir_b = scratch((Fin[_W],), dtype=_T_cl)
            ir3_b = scratch((Fin[_W],), dtype=_T_cl)
            ir5_b = scratch((Fin[_W],), dtype=_T_cl)
            ir7_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(13):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    rx_b[i] = tx[ta, i] - sx[j]
                    ry_b[i] = ty[ta, i] - sy[j]
                    rz_b[i] = tz[ta, i] - sz[j]
                    r2 = rx_b[i] * rx_b[i] + ry_b[i] * ry_b[i] + rz_b[i] * rz_b[i]
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / sqrt(
                        where(r2 > 0.0, r2, 1.0)
                    )
                    ir2 = ir_b[i] * ir_b[i]
                    ir3_b[i] = ir2 * ir_b[i]
                    ir5_b[i] = ir3_b[i] * ir2
                    ir7_b[i] = ir5_b[i] * ir2
                    if has_f:
                        fxj = src_den[d, 0, j]
                        fyj = src_den[d, 1, j]
                        fzj = src_den[d, 2, j]
                        rd = rx_b[i] * fxj + ry_b[i] * fyj + rz_b[i] * fzj
                        rd3 = rd * ir3_b[i]
                        acc[0, i] += c_f * (fxj * ir_b[i] + rd3 * rx_b[i])
                        acc[1, i] += c_f * (fyj * ir_b[i] + rd3 * ry_b[i])
                        acc[2, i] += c_f * (fzj * ir_b[i] + rd3 * rz_b[i])
                        if want_p:
                            acc[3, i] += c_fp * rd3
                        if pg == 2:
                            t5 = -3.0 * rd * ir5_b[i]
                            acc[4, i] += c_f * (rd3 + t5 * rx_b[i] * rx_b[i])
                            acc[5, i] += c_f * (
                                (-fyj * rx_b[i] + fxj * ry_b[i]) * ir3_b[i]
                                + t5 * rx_b[i] * ry_b[i]
                            )
                            acc[6, i] += c_f * (
                                (-fzj * rx_b[i] + fxj * rz_b[i]) * ir3_b[i]
                                + t5 * rx_b[i] * rz_b[i]
                            )
                            acc[7, i] += c_f * (
                                (-fxj * ry_b[i] + fyj * rx_b[i]) * ir3_b[i]
                                + t5 * ry_b[i] * rx_b[i]
                            )
                            acc[8, i] += c_f * (rd3 + t5 * ry_b[i] * ry_b[i])
                            acc[9, i] += c_f * (
                                (-fzj * ry_b[i] + fyj * rz_b[i]) * ir3_b[i]
                                + t5 * ry_b[i] * rz_b[i]
                            )
                            acc[10, i] += c_f * (
                                (-fxj * rz_b[i] + fzj * rx_b[i]) * ir3_b[i]
                                + t5 * rz_b[i] * rx_b[i]
                            )
                            acc[11, i] += c_f * (
                                (-fyj * rz_b[i] + fzj * ry_b[i]) * ir3_b[i]
                                + t5 * rz_b[i] * ry_b[i]
                            )
                            acc[12, i] += c_f * (rd3 + t5 * rz_b[i] * rz_b[i])
                    if has_s:
                        mxj = src_den[d, 3, j]
                        myj = src_den[d, 4, j]
                        mzj = src_den[d, 5, j]
                        nxj = src_den[d, 6, j]
                        nyj = src_den[d, 7, j]
                        nzj = src_den[d, 8, j]
                        a = rx_b[i] * mxj + ry_b[i] * myj + rz_b[i] * mzj
                        b = rx_b[i] * nxj + ry_b[i] * nyj + rz_b[i] * nzj
                        ab = a * b
                        ab5 = ab * ir5_b[i]
                        acc[0, i] += c_s * ab5 * rx_b[i]
                        acc[1, i] += c_s * ab5 * ry_b[i]
                        acc[2, i] += c_s * ab5 * rz_b[i]
                        if want_p:
                            mdn = mxj * nxj + myj * nyj + mzj * nzj
                            acc[3, i] += c_sp * (-mdn * ir3_b[i] + 3.0 * ab5)
                        if pg == 2:
                            w0 = mxj * b + nxj * a
                            w1 = myj * b + nyj * a
                            w2 = mzj * b + nzj * a
                            t7 = -5.0 * ab * ir7_b[i]
                            acc[4, i] += c_s * (
                                (w0 * rx_b[i] + ab) * ir5_b[i]
                                + t7 * rx_b[i] * rx_b[i]
                            )
                            acc[5, i] += c_s * (
                                (w0 * ry_b[i]) * ir5_b[i] + t7 * rx_b[i] * ry_b[i]
                            )
                            acc[6, i] += c_s * (
                                (w0 * rz_b[i]) * ir5_b[i] + t7 * rx_b[i] * rz_b[i]
                            )
                            acc[7, i] += c_s * (
                                (w1 * rx_b[i]) * ir5_b[i] + t7 * ry_b[i] * rx_b[i]
                            )
                            acc[8, i] += c_s * (
                                (w1 * ry_b[i] + ab) * ir5_b[i]
                                + t7 * ry_b[i] * ry_b[i]
                            )
                            acc[9, i] += c_s * (
                                (w1 * rz_b[i]) * ir5_b[i] + t7 * ry_b[i] * rz_b[i]
                            )
                            acc[10, i] += c_s * (
                                (w2 * rx_b[i]) * ir5_b[i] + t7 * rz_b[i] * rx_b[i]
                            )
                            acc[11, i] += c_s * (
                                (w2 * ry_b[i]) * ir5_b[i] + t7 * rz_b[i] * ry_b[i]
                            )
                            acc[12, i] += c_s * (
                                (w2 * rz_b[i] + ab) * ir5_b[i]
                                + t7 * rz_b[i] * rz_b[i]
                            )
            for c1 in Fin.loop(13):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += acc[c1, i1]


@kernel
def list1_p2p_stokes3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[9], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    c_f: _T_cl,  # pyright: ignore
    c_fp: _T_cl,  # pyright: ignore
    c_s: _T_cl,  # pyright: ignore
    c_sp: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[13], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_f: Const[bool] = True,  # pyright: ignore
    has_s: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 2,  # pyright: ignore
    want_p: Const[bool] = True,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 3D Stokes (Stokeslet + Stresslet)."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[13], Fin[_W]), dtype=_T_cl)
            for c0 in Fin.loop(13):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    zj = let(sz[tb, j])
                    fxj = let(src_den[d, 0, tb, j]) if has_f else 0.0
                    fyj = let(src_den[d, 1, tb, j]) if has_f else 0.0
                    fzj = let(src_den[d, 2, tb, j]) if has_f else 0.0
                    mxj = let(src_den[d, 3, tb, j]) if has_s else 0.0
                    myj = let(src_den[d, 4, tb, j]) if has_s else 0.0
                    mzj = let(src_den[d, 5, tb, j]) if has_s else 0.0
                    nxj = let(src_den[d, 6, tb, j]) if has_s else 0.0
                    nyj = let(src_den[d, 7, tb, j]) if has_s else 0.0
                    nzj = let(src_den[d, 8, tb, j]) if has_s else 0.0
                    mdn = let(mxj * nxj + myj * nyj + mzj * nzj) if has_s else 0.0
                    for i in Fin.loop(_W):
                        rx = let(tx[ta, i] - xj)
                        ry = let(ty[ta, i] - yj)
                        rz = let(tz[ta, i] - zj)
                        r2 = let(rx * rx + ry * ry + rz * rz)
                        ir = let(where(r2 > 0.0, 1.0, 0.0) / sqrt(where(r2 > 0.0, r2, 1.0)))
                        ir2 = let(ir * ir)
                        ir3 = let(ir2 * ir)
                        ir5 = let(ir3 * ir2)
                        if has_f:
                            rd = let(rx * fxj + ry * fyj + rz * fzj)
                            rd3 = let(rd * ir3)
                            acc[0, i] += c_f * (fxj * ir + rd3 * rx)
                            acc[1, i] += c_f * (fyj * ir + rd3 * ry)
                            acc[2, i] += c_f * (fzj * ir + rd3 * rz)
                            if want_p:
                                acc[3, i] += c_fp * rd3
                            if pg == 2:
                                t5 = let(-3.0 * rd * ir5)
                                acc[4, i] += c_f * (rd3 + t5 * rx * rx)
                                acc[5, i] += c_f * ((-fyj * rx + fxj * ry) * ir3 + t5 * rx * ry)
                                acc[6, i] += c_f * ((-fzj * rx + fxj * rz) * ir3 + t5 * rx * rz)
                                acc[7, i] += c_f * ((-fxj * ry + fyj * rx) * ir3 + t5 * ry * rx)
                                acc[8, i] += c_f * (rd3 + t5 * ry * ry)
                                acc[9, i] += c_f * ((-fzj * ry + fyj * rz) * ir3 + t5 * ry * rz)
                                acc[10, i] += c_f * ((-fxj * rz + fzj * rx) * ir3 + t5 * rz * rx)
                                acc[11, i] += c_f * ((-fyj * rz + fzj * ry) * ir3 + t5 * rz * ry)
                                acc[12, i] += c_f * (rd3 + t5 * rz * rz)
                        if has_s:
                            a = let(rx * mxj + ry * myj + rz * mzj)
                            b = let(rx * nxj + ry * nyj + rz * nzj)
                            ab = let(a * b)
                            ab5 = let(ab * ir5)
                            acc[0, i] += c_s * ab5 * rx
                            acc[1, i] += c_s * ab5 * ry
                            acc[2, i] += c_s * ab5 * rz
                            if want_p:
                                acc[3, i] += c_sp * (-mdn * ir3 + 3.0 * ab5)
                            if pg == 2:
                                w0 = let(mxj * b + nxj * a)
                                w1 = let(myj * b + nyj * a)
                                w2 = let(mzj * b + nzj * a)
                                t7 = let(-5.0 * ab * ir5 * ir2)
                                acc[4, i] += c_s * ((w0 * rx + ab) * ir5 + t7 * rx * rx)
                                acc[5, i] += c_s * (w0 * ry * ir5 + t7 * rx * ry)
                                acc[6, i] += c_s * (w0 * rz * ir5 + t7 * rx * rz)
                                acc[7, i] += c_s * (w1 * rx * ir5 + t7 * ry * rx)
                                acc[8, i] += c_s * ((w1 * ry + ab) * ir5 + t7 * ry * ry)
                                acc[9, i] += c_s * (w1 * rz * ir5 + t7 * ry * rz)
                                acc[10, i] += c_s * (w2 * rx * ir5 + t7 * rz * rx)
                                acc[11, i] += c_s * (w2 * ry * ir5 + t7 * rz * ry)
                                acc[12, i] += c_s * ((w2 * rz + ab) * ir5 + t7 * rz * rz)
            for c1 in Fin.loop(13):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += acc[c1, i1]


@kernel
def direct_maxwell3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[8], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[8], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    kr: _T_cl,  # pyright: ignore
    ki: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    mode: Const[int] = 0,  # pyright: ignore
    is_static: Const[bool] = False,  # pyright: ignore
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """SIMD-tiled 3D Maxwell direct P2P with packed ``(J, M, Qe, Qm)``."""
    ikr = -ki
    iki = kr
    k2r = kr * kr - ki * ki
    k2i = 2.0 * kr * ki
    for ta in tx.dom:
        for d in den_r.dom:
            ar = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            ai = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            rx_b = scratch((Fin[_W],), dtype=_T_cl)
            ry_b = scratch((Fin[_W],), dtype=_T_cl)
            rz_b = scratch((Fin[_W],), dtype=_T_cl)
            a0r_b = scratch((Fin[_W],), dtype=_T_cl)
            a0i_b = scratch((Fin[_W],), dtype=_T_cl)
            a1r_b = scratch((Fin[_W],), dtype=_T_cl)
            a1i_b = scratch((Fin[_W],), dtype=_T_cl)
            a2r_b = scratch((Fin[_W],), dtype=_T_cl)
            a2i_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(7):
                for i0 in Fin.loop(_W):
                    ar[c0, i0] = 0.0
                    ai[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    rx_b[i] = tx[ta, i] - sx[j]
                    ry_b[i] = ty[ta, i] - sy[j]
                    rz_b[i] = tz[ta, i] - sz[j]
                    r2 = rx_b[i] * rx_b[i] + ry_b[i] * ry_b[i] + rz_b[i] * rz_b[i]
                    r = sqrt(where(r2 > 0.0, r2, 1.0))
                    ir = where(r2 > 0.0, 1.0, 0.0) / r
                    ir2 = ir * ir
                    ir3 = ir2 * ir
                    ir5 = ir3 * ir2
                    if is_static:
                        a0r_b[i] = scale * ir
                        a0i_b[i] = 0.0
                        a1r_b[i] = -scale * ir3
                        a1i_b[i] = 0.0
                        a2r_b[i] = 3.0 * scale * ir5
                        a2i_b[i] = 0.0
                    else:
                        wr = 0.0 if is_real_k else (ki * r)
                        wi = -kr * r
                        em = scale if is_real_k else (scale * exp(-wr))
                        ezr = em * cos(kr * r)
                        ezi = em * sin(kr * r)
                        a0r_b[i] = ezr * ir
                        a0i_b[i] = ezi * ir
                        p1r = 1.0 + wr
                        a1r_b[i] = -(p1r * ezr - wi * ezi) * ir3
                        a1i_b[i] = -(p1r * ezi + wi * ezr) * ir3
                        w2r = wr * wr - wi * wi
                        w2i = 2.0 * wr * wi
                        p2r = 3.0 + 3.0 * wr + w2r
                        p2i = 3.0 * wi + w2i
                        a2r_b[i] = (p2r * ezr - p2i * ezi) * ir5
                        a2i_b[i] = (p2r * ezi + p2i * ezr) * ir5
                    jxr = den_r[d, 0, j]
                    jxi = den_i[d, 0, j]
                    jyr = den_r[d, 1, j]
                    jyi = den_i[d, 1, j]
                    jzr = den_r[d, 2, j]
                    jzi = den_i[d, 2, j]
                    mxr = den_r[d, 3, j]
                    mxi = den_i[d, 3, j]
                    myr = den_r[d, 4, j]
                    myi = den_i[d, 4, j]
                    mzr = den_r[d, 5, j]
                    mzi = den_i[d, 5, j]
                    qer = den_r[d, 6, j]
                    qei = den_i[d, 6, j]
                    if mode == 0:
                        qmr = den_r[d, 7, j]
                        qmi = den_i[d, 7, j]
                        if not is_static:
                            ik0r = ikr * a0r_b[i] - iki * a0i_b[i]
                            ik0i = ikr * a0i_b[i] + iki * a0r_b[i]
                            ar[0, i] += ik0r * jxr - ik0i * jxi
                            ai[0, i] += ik0r * jxi + ik0i * jxr
                            ar[1, i] += ik0r * jyr - ik0i * jyi
                            ai[1, i] += ik0r * jyi + ik0i * jyr
                            ar[2, i] += ik0r * jzr - ik0i * jzi
                            ai[2, i] += ik0r * jzi + ik0i * jzr
                            ar[3, i] += ik0r * mxr - ik0i * mxi
                            ai[3, i] += ik0r * mxi + ik0i * mxr
                            ar[4, i] += ik0r * myr - ik0i * myi
                            ai[4, i] += ik0r * myi + ik0i * myr
                            ar[5, i] += ik0r * mzr - ik0i * mzi
                            ai[5, i] += ik0r * mzi + ik0i * mzr
                        jcxr = ry_b[i] * jzr - rz_b[i] * jyr
                        jcxi = ry_b[i] * jzi - rz_b[i] * jyi
                        jcyr = rz_b[i] * jxr - rx_b[i] * jzr
                        jcyi = rz_b[i] * jxi - rx_b[i] * jzi
                        jczr = rx_b[i] * jyr - ry_b[i] * jxr
                        jczi = rx_b[i] * jyi - ry_b[i] * jxi
                        ar[3, i] += a1r_b[i] * jcxr - a1i_b[i] * jcxi
                        ai[3, i] += a1r_b[i] * jcxi + a1i_b[i] * jcxr
                        ar[4, i] += a1r_b[i] * jcyr - a1i_b[i] * jcyi
                        ai[4, i] += a1r_b[i] * jcyi + a1i_b[i] * jcyr
                        ar[5, i] += a1r_b[i] * jczr - a1i_b[i] * jczi
                        ai[5, i] += a1r_b[i] * jczi + a1i_b[i] * jczr
                        mcxr = ry_b[i] * mzr - rz_b[i] * myr
                        mcxi = ry_b[i] * mzi - rz_b[i] * myi
                        mcyr = rz_b[i] * mxr - rx_b[i] * mzr
                        mcyi = rz_b[i] * mxi - rx_b[i] * mzi
                        mczr = rx_b[i] * myr - ry_b[i] * mxr
                        mczi = rx_b[i] * myi - ry_b[i] * mxi
                        ar[0, i] -= a1r_b[i] * mcxr - a1i_b[i] * mcxi
                        ai[0, i] -= a1r_b[i] * mcxi + a1i_b[i] * mcxr
                        ar[1, i] -= a1r_b[i] * mcyr - a1i_b[i] * mcyi
                        ai[1, i] -= a1r_b[i] * mcyi + a1i_b[i] * mcyr
                        ar[2, i] -= a1r_b[i] * mczr - a1i_b[i] * mczi
                        ai[2, i] -= a1r_b[i] * mczi + a1i_b[i] * mczr
                        fer = a1r_b[i] * qer - a1i_b[i] * qei
                        fei = a1r_b[i] * qei + a1i_b[i] * qer
                        ar[0, i] -= fer * rx_b[i]
                        ai[0, i] -= fei * rx_b[i]
                        ar[1, i] -= fer * ry_b[i]
                        ai[1, i] -= fei * ry_b[i]
                        ar[2, i] -= fer * rz_b[i]
                        ai[2, i] -= fei * rz_b[i]
                        fmr = a1r_b[i] * qmr - a1i_b[i] * qmi
                        fmi = a1r_b[i] * qmi + a1i_b[i] * qmr
                        ar[3, i] -= fmr * rx_b[i]
                        ai[3, i] -= fmi * rx_b[i]
                        ar[4, i] -= fmr * ry_b[i]
                        ai[4, i] -= fmi * ry_b[i]
                        ar[5, i] -= fmr * rz_b[i]
                        ai[5, i] -= fmi * rz_b[i]
                    else:
                        ar[0, i] += a0r_b[i] * jxr - a0i_b[i] * jxi
                        ai[0, i] += a0r_b[i] * jxi + a0i_b[i] * jxr
                        ar[1, i] += a0r_b[i] * jyr - a0i_b[i] * jyi
                        ai[1, i] += a0r_b[i] * jyi + a0i_b[i] * jyr
                        ar[2, i] += a0r_b[i] * jzr - a0i_b[i] * jzi
                        ai[2, i] += a0r_b[i] * jzi + a0i_b[i] * jzr
                        jcxr = ry_b[i] * jzr - rz_b[i] * jyr
                        jcxi = ry_b[i] * jzi - rz_b[i] * jyi
                        jcyr = rz_b[i] * jxr - rx_b[i] * jzr
                        jcyi = rz_b[i] * jxi - rx_b[i] * jzi
                        jczr = rx_b[i] * jyr - ry_b[i] * jxr
                        jczi = rx_b[i] * jyi - ry_b[i] * jxi
                        ar[3, i] += a1r_b[i] * jcxr - a1i_b[i] * jcxi
                        ai[3, i] += a1r_b[i] * jcxi + a1i_b[i] * jcxr
                        ar[4, i] += a1r_b[i] * jcyr - a1i_b[i] * jcyi
                        ai[4, i] += a1r_b[i] * jcyi + a1i_b[i] * jcyr
                        ar[5, i] += a1r_b[i] * jczr - a1i_b[i] * jczi
                        ai[5, i] += a1r_b[i] * jczi + a1i_b[i] * jczr
                        rjr = rx_b[i] * jxr + ry_b[i] * jyr + rz_b[i] * jzr
                        rji = rx_b[i] * jxi + ry_b[i] * jyi + rz_b[i] * jzi
                        ar[6, i] += a1r_b[i] * rjr - a1i_b[i] * rji
                        ai[6, i] += a1r_b[i] * rji + a1i_b[i] * rjr
                        mcxr = ry_b[i] * mzr - rz_b[i] * myr
                        mcxi = ry_b[i] * mzi - rz_b[i] * myi
                        mcyr = rz_b[i] * mxr - rx_b[i] * mzr
                        mcyi = rz_b[i] * mxi - rx_b[i] * mzi
                        mczr = rx_b[i] * myr - ry_b[i] * mxr
                        mczi = rx_b[i] * myi - ry_b[i] * mxi
                        ar[0, i] += a1r_b[i] * mcxr - a1i_b[i] * mcxi
                        ai[0, i] += a1r_b[i] * mcxi + a1i_b[i] * mcxr
                        ar[1, i] += a1r_b[i] * mcyr - a1i_b[i] * mcyi
                        ai[1, i] += a1r_b[i] * mcyi + a1i_b[i] * mcyr
                        ar[2, i] += a1r_b[i] * mczr - a1i_b[i] * mczi
                        ai[2, i] += a1r_b[i] * mczi + a1i_b[i] * mczr
                        br = a1r_b[i] + (k2r * a0r_b[i] - k2i * a0i_b[i])
                        bi = a1i_b[i] + (k2r * a0i_b[i] + k2i * a0r_b[i])
                        rmr = rx_b[i] * mxr + ry_b[i] * myr + rz_b[i] * mzr
                        rmi = rx_b[i] * mxi + ry_b[i] * myi + rz_b[i] * mzi
                        a2rmr = a2r_b[i] * rmr - a2i_b[i] * rmi
                        a2rmi = a2r_b[i] * rmi + a2i_b[i] * rmr
                        ar[3, i] += (br * mxr - bi * mxi) + a2rmr * rx_b[i]
                        ai[3, i] += (br * mxi + bi * mxr) + a2rmi * rx_b[i]
                        ar[4, i] += (br * myr - bi * myi) + a2rmr * ry_b[i]
                        ai[4, i] += (br * myi + bi * myr) + a2rmi * ry_b[i]
                        ar[5, i] += (br * mzr - bi * mzi) + a2rmr * rz_b[i]
                        ai[5, i] += (br * mzi + bi * mzr) + a2rmi * rz_b[i]
                        fer = a1r_b[i] * qer - a1i_b[i] * qei
                        fei = a1r_b[i] * qei + a1i_b[i] * qer
                        ar[0, i] += fer * rx_b[i]
                        ai[0, i] += fei * rx_b[i]
                        ar[1, i] += fer * ry_b[i]
                        ai[1, i] += fei * ry_b[i]
                        ar[2, i] += fer * rz_b[i]
                        ai[2, i] += fei * rz_b[i]
                        if not is_static:
                            k2a0r = k2r * a0r_b[i] - k2i * a0i_b[i]
                            k2a0i = k2r * a0i_b[i] + k2i * a0r_b[i]
                            ar[6, i] -= k2a0r * qer - k2a0i * qei
                            ai[6, i] -= k2a0r * qei + k2a0i * qer
            for c1 in Fin.loop(7):
                for i1 in Fin.loop(_W):
                    out_r[d, c1, ta, i1] += ar[c1, i1]
                    out_i[d, c1, ta, i1] += ai[c1, i1]


@kernel
def list1_p2p_maxwell3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[8], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[8], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    kr: _T_cl,  # pyright: ignore
    ki: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    mode: Const[int] = 0,  # pyright: ignore
    is_static: Const[bool] = False,  # pyright: ignore
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 3D Maxwell (physical ``(E,H)`` & ``emfmm3d``)."""
    ikr = -ki
    iki = kr
    k2r = kr * kr - ki * ki
    k2i = 2.0 * kr * ki
    for ta in nbr_tile.dom:
        for d in den_r.dom:
            ar = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            ai = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            for c0 in Fin.loop(7):
                for i0 in Fin.loop(_W):
                    ar[c0, i0] = 0.0
                    ai[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    zj = let(sz[tb, j])
                    jxr = let(den_r[d, 0, tb, j])
                    jxi = let(den_i[d, 0, tb, j])
                    jyr = let(den_r[d, 1, tb, j])
                    jyi = let(den_i[d, 1, tb, j])
                    jzr = let(den_r[d, 2, tb, j])
                    jzi = let(den_i[d, 2, tb, j])
                    mxr = let(den_r[d, 3, tb, j])
                    mxi = let(den_i[d, 3, tb, j])
                    myr = let(den_r[d, 4, tb, j])
                    myi = let(den_i[d, 4, tb, j])
                    mzr = let(den_r[d, 5, tb, j])
                    mzi = let(den_i[d, 5, tb, j])
                    qer = let(den_r[d, 6, tb, j])
                    qei = let(den_i[d, 6, tb, j])
                    qmr = let(den_r[d, 7, tb, j]) if mode == 0 else 0.0
                    qmi = let(den_i[d, 7, tb, j]) if mode == 0 else 0.0
                    for i in Fin.loop(_W):
                        rx = let(tx[ta, i] - xj)
                        ry = let(ty[ta, i] - yj)
                        rz = let(tz[ta, i] - zj)
                        r2 = let(rx * rx + ry * ry + rz * rz)
                        r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                        ir = let(where(r2 > 0.0, 1.0, 0.0) / r)
                        ir2 = let(ir * ir)
                        ir3 = let(ir2 * ir)
                        ir5 = let(ir3 * ir2)
                        if is_static:
                            a0r = let(scale * ir)
                            a0i = 0.0
                            a1r = let(-scale * ir3)
                            a1i = 0.0
                            a2r = let(3.0 * scale * ir5)
                            a2i = 0.0
                        else:
                            wr = 0.0 if is_real_k else let(ki * r)
                            wi = let(-kr * r)
                            em = scale if is_real_k else let(scale * exp(-wr))
                            ezr = let(em * cos(kr * r))
                            ezi = let(em * sin(kr * r))
                            a0r = let(ezr * ir)
                            a0i = let(ezi * ir)
                            p1r = let(1.0 + wr)
                            a1r = let(-(p1r * ezr - wi * ezi) * ir3)
                            a1i = let(-(p1r * ezi + wi * ezr) * ir3)
                            w2r = let(wr * wr - wi * wi)
                            w2i = let(2.0 * wr * wi)
                            p2r = let(3.0 + 3.0 * wr + w2r)
                            p2i = let(3.0 * wi + w2i)
                            a2r = let((p2r * ezr - p2i * ezi) * ir5)
                            a2i = let((p2r * ezi + p2i * ezr) * ir5)
                        jcxr = ry * jzr - rz * jyr
                        jcxi = ry * jzi - rz * jyi
                        jcyr = rz * jxr - rx * jzr
                        jcyi = rz * jxi - rx * jzi
                        jczr = rx * jyr - ry * jxr
                        jczi = rx * jyi - ry * jxi
                        mcxr = ry * mzr - rz * myr
                        mcxi = ry * mzi - rz * myi
                        mcyr = rz * mxr - rx * mzr
                        mcyi = rz * mxi - rx * mzi
                        mczr = rx * myr - ry * mxr
                        mczi = rx * myi - ry * mxi
                        fer = let(a1r * qer - a1i * qei)
                        fei = let(a1r * qei + a1i * qer)
                        if mode == 0:
                            if not is_static:
                                ik0r = let(ikr * a0r - iki * a0i)
                                ik0i = let(ikr * a0i + iki * a0r)
                                ar[0, i] += ik0r * jxr - ik0i * jxi
                                ai[0, i] += ik0r * jxi + ik0i * jxr
                                ar[1, i] += ik0r * jyr - ik0i * jyi
                                ai[1, i] += ik0r * jyi + ik0i * jyr
                                ar[2, i] += ik0r * jzr - ik0i * jzi
                                ai[2, i] += ik0r * jzi + ik0i * jzr
                                ar[3, i] += ik0r * mxr - ik0i * mxi
                                ai[3, i] += ik0r * mxi + ik0i * mxr
                                ar[4, i] += ik0r * myr - ik0i * myi
                                ai[4, i] += ik0r * myi + ik0i * myr
                                ar[5, i] += ik0r * mzr - ik0i * mzi
                                ai[5, i] += ik0r * mzi + ik0i * mzr
                            ar[3, i] += a1r * jcxr - a1i * jcxi
                            ai[3, i] += a1r * jcxi + a1i * jcxr
                            ar[4, i] += a1r * jcyr - a1i * jcyi
                            ai[4, i] += a1r * jcyi + a1i * jcyr
                            ar[5, i] += a1r * jczr - a1i * jczi
                            ai[5, i] += a1r * jczi + a1i * jczr
                            ar[0, i] -= (a1r * mcxr - a1i * mcxi) + fer * rx
                            ai[0, i] -= (a1r * mcxi + a1i * mcxr) + fei * rx
                            ar[1, i] -= (a1r * mcyr - a1i * mcyi) + fer * ry
                            ai[1, i] -= (a1r * mcyi + a1i * mcyr) + fei * ry
                            ar[2, i] -= (a1r * mczr - a1i * mczi) + fer * rz
                            ai[2, i] -= (a1r * mczi + a1i * mczr) + fei * rz
                            fmr = let(a1r * qmr - a1i * qmi)
                            fmi = let(a1r * qmi + a1i * qmr)
                            ar[3, i] -= fmr * rx
                            ai[3, i] -= fmi * rx
                            ar[4, i] -= fmr * ry
                            ai[4, i] -= fmi * ry
                            ar[5, i] -= fmr * rz
                            ai[5, i] -= fmi * rz
                        else:
                            ar[0, i] += (a0r * jxr - a0i * jxi) + (a1r * mcxr - a1i * mcxi) + fer * rx
                            ai[0, i] += (a0r * jxi + a0i * jxr) + (a1r * mcxi + a1i * mcxr) + fei * rx
                            ar[1, i] += (a0r * jyr - a0i * jyi) + (a1r * mcyr - a1i * mcyi) + fer * ry
                            ai[1, i] += (a0r * jyi + a0i * jyr) + (a1r * mcyi + a1i * mcyr) + fei * ry
                            ar[2, i] += (a0r * jzr - a0i * jzi) + (a1r * mczr - a1i * mczi) + fer * rz
                            ai[2, i] += (a0r * jzi + a0i * jzr) + (a1r * mczi + a1i * mczr) + fei * rz
                            br = let(a1r + (k2r * a0r - k2i * a0i))
                            bi = let(a1i + (k2r * a0i + k2i * a0r))
                            rmr = let(rx * mxr + ry * myr + rz * mzr)
                            rmi = let(rx * mxi + ry * myi + rz * mzi)
                            a2rmr = let(a2r * rmr - a2i * rmi)
                            a2rmi = let(a2r * rmi + a2i * rmr)
                            ar[3, i] += (a1r * jcxr - a1i * jcxi) + (br * mxr - bi * mxi) + a2rmr * rx
                            ai[3, i] += (a1r * jcxi + a1i * jcxr) + (br * mxi + bi * mxr) + a2rmi * rx
                            ar[4, i] += (a1r * jcyr - a1i * jcyi) + (br * myr - bi * myi) + a2rmr * ry
                            ai[4, i] += (a1r * jcyi + a1i * jcyr) + (br * myi + bi * myr) + a2rmi * ry
                            ar[5, i] += (a1r * jczr - a1i * jczi) + (br * mzr - bi * mzi) + a2rmr * rz
                            ai[5, i] += (a1r * jczi + a1i * jczr) + (br * mzi + bi * mzr) + a2rmi * rz
                            rjr = let(rx * jxr + ry * jyr + rz * jzr)
                            rji = let(rx * jxi + ry * jyi + rz * jzi)
                            ar[6, i] += a1r * rjr - a1i * rji
                            ai[6, i] += a1r * rji + a1i * rjr
                            if not is_static:
                                k2a0r = let(k2r * a0r - k2i * a0i)
                                k2a0i = let(k2r * a0i + k2i * a0r)
                                ar[6, i] -= k2a0r * qer - k2a0i * qei
                                ai[6, i] -= k2a0r * qei + k2a0i * qer
            for c1 in Fin.loop(7):
                for i1 in Fin.loop(_W):
                    out_r[d, c1, ta, i1] += ar[c1, i1]
                    out_i[d, c1, ta, i1] += ai[c1, i1]


@kernel
def direct_stokes2d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[6], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    c_f: _T_cl,  # pyright: ignore
    c_fp: _T_cl,  # pyright: ignore
    c_s: _T_cl,  # pyright: ignore
    c_sp: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_f: Const[bool] = True,  # pyright: ignore
    has_s: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 2,  # pyright: ignore
    want_p: Const[bool] = True,  # pyright: ignore
):
    """SIMD-tiled 2D Stokes direct P2P with packed ``(f, m, n)`` densities."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            rx_b = scratch((Fin[_W],), dtype=_T_cl)
            ry_b = scratch((Fin[_W],), dtype=_T_cl)
            r2_b = scratch((Fin[_W],), dtype=_T_cl)
            ir2_b = scratch((Fin[_W],), dtype=_T_cl)
            ir4_b = scratch((Fin[_W],), dtype=_T_cl)
            ir6_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(7):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    rx_b[i] = tx[ta, i] - sx[j]
                    ry_b[i] = ty[ta, i] - sy[j]
                    r2_b[i] = rx_b[i] * rx_b[i] + ry_b[i] * ry_b[i]
                    ir2_b[i] = where(r2_b[i] > 0.0, 1.0, 0.0) / where(
                        r2_b[i] > 0.0, r2_b[i], 1.0
                    )
                    ir4_b[i] = ir2_b[i] * ir2_b[i]
                    ir6_b[i] = ir4_b[i] * ir2_b[i]
                    if has_f:
                        fxj = src_den[d, 0, j]
                        fyj = src_den[d, 1, j]
                        rd = rx_b[i] * fxj + ry_b[i] * fyj
                        lr = (
                            0.5
                            * where(r2_b[i] > 0.0, 1.0, 0.0)
                            * log(where(r2_b[i] > 0.0, r2_b[i], 1.0))
                        )
                        acc[0, i] += c_f * (-fxj * lr + rd * rx_b[i] * ir2_b[i])
                        acc[1, i] += c_f * (-fyj * lr + rd * ry_b[i] * ir2_b[i])
                        if want_p:
                            acc[2, i] += c_fp * rd * ir2_b[i]
                        if pg == 2:
                            t4 = -2.0 * rd * ir4_b[i]
                            acc[3, i] += c_f * (
                                rd * ir2_b[i] + t4 * rx_b[i] * rx_b[i]
                            )
                            acc[4, i] += c_f * (
                                (-fyj * rx_b[i] + fxj * ry_b[i]) * ir2_b[i]
                                + t4 * rx_b[i] * ry_b[i]
                            )
                            acc[5, i] += c_f * (
                                (-fxj * ry_b[i] + fyj * rx_b[i]) * ir2_b[i]
                                + t4 * ry_b[i] * rx_b[i]
                            )
                            acc[6, i] += c_f * (
                                rd * ir2_b[i] + t4 * ry_b[i] * ry_b[i]
                            )
                    if has_s:
                        mxj = src_den[d, 2, j]
                        myj = src_den[d, 3, j]
                        nxj = src_den[d, 4, j]
                        nyj = src_den[d, 5, j]
                        a = rx_b[i] * mxj + ry_b[i] * myj
                        b = rx_b[i] * nxj + ry_b[i] * nyj
                        ab = a * b
                        ab_ir4 = ab * ir4_b[i]
                        acc[0, i] += c_s * ab_ir4 * rx_b[i]
                        acc[1, i] += c_s * ab_ir4 * ry_b[i]
                        if want_p:
                            mdn = mxj * nxj + myj * nyj
                            acc[2, i] += c_sp * (mdn * ir2_b[i] - 2.0 * ab_ir4)
                        if pg == 2:
                            w0 = mxj * b + nxj * a
                            w1 = myj * b + nyj * a
                            t6 = -4.0 * ab * ir6_b[i]
                            acc[3, i] += c_s * (
                                (w0 * rx_b[i] + ab) * ir4_b[i]
                                + t6 * rx_b[i] * rx_b[i]
                            )
                            acc[4, i] += c_s * (
                                (w0 * ry_b[i]) * ir4_b[i] + t6 * rx_b[i] * ry_b[i]
                            )
                            acc[5, i] += c_s * (
                                (w1 * rx_b[i]) * ir4_b[i] + t6 * ry_b[i] * rx_b[i]
                            )
                            acc[6, i] += c_s * (
                                (w1 * ry_b[i] + ab) * ir4_b[i]
                                + t6 * ry_b[i] * ry_b[i]
                            )
            for c1 in Fin.loop(7):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += acc[c1, i1]


@kernel
def list1_p2p_stokes2d_kernel(
    tx: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    sx_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    sy_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    fx_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    fy_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    mx_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    my_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    nx_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    ny_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    c_f: _T_cl,  # pyright: ignore
    c_fp: _T_cl,  # pyright: ignore
    c_s: _T_cl,  # pyright: ignore
    c_sp: _T_cl,  # pyright: ignore
    out0: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out1: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out2: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out3: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out4: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out5: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out6: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
):
    """Unpadded streaming SIMD List-1 P2P for 2D Stokes (Stokeslet + Stresslet)."""
    for li in tx.dom:
        af = scratch((Fin[7],), dtype=_T_cl)
        as_ = scratch((Fin[7],), dtype=_T_cl)
        for i in tx.dom[li]:
            xi = let(tx[li, i])
            yi = let(ty[li, i])
            for c0 in Fin.loop(7):
                af[c0] = 0.0
                as_[c0] = 0.0
            for j in sx_nbr.dom[li]:
                rx = let(xi - sx_nbr[li, j])
                ry = let(yi - sy_nbr[li, j])
                r2 = let(rx * rx + ry * ry)
                mask = let(where(r2 > 0.0, 1.0, 0.0))
                sr2 = let(where(r2 > 0.0, r2, 1.0))
                ir2 = let(mask / sr2)
                ir4 = let(ir2 * ir2)
                fxj = let(fx_nbr[li, j])
                fyj = let(fy_nbr[li, j])
                mxj = let(mx_nbr[li, j])
                myj = let(my_nbr[li, j])
                nxj = let(nx_nbr[li, j])
                nyj = let(ny_nbr[li, j])
                rd = let(rx * fxj + ry * fyj)
                lr = let(0.5 * mask * log(sr2))
                t4 = let(-2.0 * rd * ir4)
                a = let(rx * mxj + ry * myj)
                b = let(rx * nxj + ry * nyj)
                ab = let(a * b)
                ab4 = let(ab * ir4)
                mdn = let(mxj * nxj + myj * nyj)
                w0 = let(mxj * b + nxj * a)
                w1 = let(myj * b + nyj * a)
                t6 = let(-4.0 * ab * ir4 * ir2)
                af[0] += -fxj * lr + rd * rx * ir2
                af[1] += -fyj * lr + rd * ry * ir2
                af[2] += rd * ir2
                af[3] += rd * ir2 + t4 * rx * rx
                af[4] += (-fyj * rx + fxj * ry) * ir2 + t4 * rx * ry
                af[5] += (-fxj * ry + fyj * rx) * ir2 + t4 * ry * rx
                af[6] += rd * ir2 + t4 * ry * ry
                as_[0] += ab4 * rx
                as_[1] += ab4 * ry
                as_[2] += mdn * ir2 - 2.0 * ab4
                as_[3] += (w0 * rx + ab) * ir4 + t6 * rx * rx
                as_[4] += w0 * ry * ir4 + t6 * rx * ry
                as_[5] += w1 * rx * ir4 + t6 * ry * rx
                as_[6] += (w1 * ry + ab) * ir4 + t6 * ry * ry
            out0[li, i] = c_f * af[0] + c_s * as_[0]
            out1[li, i] = c_f * af[1] + c_s * as_[1]
            out2[li, i] = c_fp * af[2] + c_sp * as_[2]
            out3[li, i] = c_f * af[3] + c_s * as_[3]
            out4[li, i] = c_f * af[4] + c_s * as_[4]
            out5[li, i] = c_f * af[5] + c_s * as_[5]
            out6[li, i] = c_f * af[6] + c_s * as_[6]
