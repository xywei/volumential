# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""3D Helmholtz Loopty P2P and far-field translation kernels."""

from __future__ import annotations

from loopty import (
    Arr,
    Const,
    Fin,
    kernel,
    let,
    scratch,
)
from loopty.math import cos, exp, sin, sqrt, where

from volumential.fmm._classical_kernels._dims import (
    _W,
    _l1_nbr_cl,
    _n_bx_cl,
    _n_ch_cl,
    _n_exp_cl,
    _n_lam_cl,
    _n_pr_cl,
    _n_sh_cl,
    _n_src_cl,
    _n_st_cl,
    _n_tgt_cl,
    _n_tt_cl,
    _nd_cl,
    _T_cl,
)


@kernel
def direct_3d_helm_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    kr: _T_cl,  # pyright: ignore
    ki: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = False,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """SIMD-tiled 3D Helmholtz direct P2P with packed complex ``(q, dx, dy, dz)``."""
    for ta in tx.dom:
        for d in den_r.dom:
            ar = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            ai = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            dz_b = scratch((Fin[_W],), dtype=_T_cl)
            r_b = scratch((Fin[_W],), dtype=_T_cl)
            ir_b = scratch((Fin[_W],), dtype=_T_cl)
            ir2_b = scratch((Fin[_W],), dtype=_T_cl)
            ezr_b = scratch((Fin[_W],), dtype=_T_cl)
            ezi_b = scratch((Fin[_W],), dtype=_T_cl)
            a0r_b = scratch((Fin[_W],), dtype=_T_cl)
            a0i_b = scratch((Fin[_W],), dtype=_T_cl)
            a1r_b = scratch((Fin[_W],), dtype=_T_cl)
            a1i_b = scratch((Fin[_W],), dtype=_T_cl)
            a2r_b = scratch((Fin[_W],), dtype=_T_cl)
            a2i_b = scratch((Fin[_W],), dtype=_T_cl)
            a3r_b = scratch((Fin[_W],), dtype=_T_cl)
            a3i_b = scratch((Fin[_W],), dtype=_T_cl)
            alr_b = scratch((Fin[_W],), dtype=_T_cl)
            ali_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(10):
                for i0 in Fin.loop(_W):
                    ar[c0, i0] = 0.0
                    ai[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    dx_b[i] = tx[ta, i] - sx[j]
                    dy_b[i] = ty[ta, i] - sy[j]
                    dz_b[i] = tz[ta, i] - sz[j]
                    r2 = dx_b[i] * dx_b[i] + dy_b[i] * dy_b[i] + dz_b[i] * dz_b[i]
                    r_b[i] = sqrt(where(r2 > 0.0, r2, 1.0))
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / r_b[i]
                    ir2_b[i] = ir_b[i] * ir_b[i]
                    ir3 = ir2_b[i] * ir_b[i]
                    ir5 = ir3 * ir2_b[i]
                    wr = 0.0 if is_real_k else (ki * r_b[i])
                    wi = -kr * r_b[i]
                    em = 1.0 if is_real_k else exp(-wr)
                    ezr_b[i] = em * cos(kr * r_b[i])
                    ezi_b[i] = em * sin(kr * r_b[i])
                    a0r_b[i] = ezr_b[i] * ir_b[i]
                    a0i_b[i] = ezi_b[i] * ir_b[i]
                    p1r = 1.0 + wr
                    a1r_b[i] = -(p1r * ezr_b[i] - wi * ezi_b[i]) * ir3
                    a1i_b[i] = -(p1r * ezi_b[i] + wi * ezr_b[i]) * ir3
                    w2r = wr * wr - wi * wi
                    w2i = 2.0 * wr * wi
                    p2r = 3.0 + 3.0 * wr + w2r
                    p2i = 3.0 * wi + w2i
                    a2r_b[i] = (p2r * ezr_b[i] - p2i * ezi_b[i]) * ir5
                    a2i_b[i] = (p2r * ezi_b[i] + p2i * ezr_b[i]) * ir5
                    if has_dip and pg == 3:
                        w3r = w2r * wr - w2i * wi
                        w3i = w2r * wi + w2i * wr
                        p3r = 15.0 + 15.0 * wr + 6.0 * w2r + w3r
                        p3i = 15.0 * wi + 6.0 * w2i + w3i
                        ir7 = ir5 * ir2_b[i]
                        a3r_b[i] = -(p3r * ezr_b[i] - p3i * ezi_b[i]) * ir7
                        a3i_b[i] = -(p3r * ezi_b[i] + p3i * ezr_b[i]) * ir7
                    if has_chg:
                        qjr = den_r[d, 0, j]
                        qji = den_i[d, 0, j]
                        ar[0, i] += qjr * a0r_b[i] - qji * a0i_b[i]
                        ai[0, i] += qjr * a0i_b[i] + qji * a0r_b[i]
                        if pg >= 2:
                            qa1r = qjr * a1r_b[i] - qji * a1i_b[i]
                            qa1i = qjr * a1i_b[i] + qji * a1r_b[i]
                            ar[1, i] += qa1r * dx_b[i]
                            ai[1, i] += qa1i * dx_b[i]
                            ar[2, i] += qa1r * dy_b[i]
                            ai[2, i] += qa1i * dy_b[i]
                            ar[3, i] += qa1r * dz_b[i]
                            ai[3, i] += qa1i * dz_b[i]
                        if pg == 3:
                            qa1r = qjr * a1r_b[i] - qji * a1i_b[i]
                            qa1i = qjr * a1i_b[i] + qji * a1r_b[i]
                            qa2r = qjr * a2r_b[i] - qji * a2i_b[i]
                            qa2i = qjr * a2i_b[i] + qji * a2r_b[i]
                            ar[4, i] += qa1r + qa2r * dx_b[i] * dx_b[i]
                            ai[4, i] += qa1i + qa2i * dx_b[i] * dx_b[i]
                            ar[5, i] += qa2r * dx_b[i] * dy_b[i]
                            ai[5, i] += qa2i * dx_b[i] * dy_b[i]
                            ar[6, i] += qa2r * dx_b[i] * dz_b[i]
                            ai[6, i] += qa2i * dx_b[i] * dz_b[i]
                            ar[7, i] += qa1r + qa2r * dy_b[i] * dy_b[i]
                            ai[7, i] += qa1i + qa2i * dy_b[i] * dy_b[i]
                            ar[8, i] += qa2r * dy_b[i] * dz_b[i]
                            ai[8, i] += qa2i * dy_b[i] * dz_b[i]
                            ar[9, i] += qa1r + qa2r * dz_b[i] * dz_b[i]
                            ai[9, i] += qa1i + qa2i * dz_b[i] * dz_b[i]
                    if has_dip:
                        pxr = den_r[d, 1, j]
                        pxi = den_i[d, 1, j]
                        pyr = den_r[d, 2, j]
                        pyi = den_i[d, 2, j]
                        pzr = den_r[d, 3, j]
                        pzi = den_i[d, 3, j]
                        alr_b[i] = pxr * dx_b[i] + pyr * dy_b[i] + pzr * dz_b[i]
                        ali_b[i] = pxi * dx_b[i] + pyi * dy_b[i] + pzi * dz_b[i]
                        ar[0, i] -= a1r_b[i] * alr_b[i] - a1i_b[i] * ali_b[i]
                        ai[0, i] -= a1r_b[i] * ali_b[i] + a1i_b[i] * alr_b[i]
                        if pg >= 2:
                            a2ar = a2r_b[i] * alr_b[i] - a2i_b[i] * ali_b[i]
                            a2ai = a2r_b[i] * ali_b[i] + a2i_b[i] * alr_b[i]
                            ar[1, i] -= (a1r_b[i] * pxr - a1i_b[i] * pxi) + a2ar * dx_b[i]
                            ai[1, i] -= (a1r_b[i] * pxi + a1i_b[i] * pxr) + a2ai * dx_b[i]
                            ar[2, i] -= (a1r_b[i] * pyr - a1i_b[i] * pyi) + a2ar * dy_b[i]
                            ai[2, i] -= (a1r_b[i] * pyi + a1i_b[i] * pyr) + a2ai * dy_b[i]
                            ar[3, i] -= (a1r_b[i] * pzr - a1i_b[i] * pzi) + a2ar * dz_b[i]
                            ai[3, i] -= (a1r_b[i] * pzi + a1i_b[i] * pzr) + a2ai * dz_b[i]
                        if pg == 3:
                            a3ar = a3r_b[i] * alr_b[i] - a3i_b[i] * ali_b[i]
                            a3ai = a3r_b[i] * ali_b[i] + a3i_b[i] * alr_b[i]
                            txxr = alr_b[i] + 2.0 * pxr * dx_b[i]
                            txxi = ali_b[i] + 2.0 * pxi * dx_b[i]
                            txyr = pxr * dy_b[i] + pyr * dx_b[i]
                            txyi = pxi * dy_b[i] + pyi * dx_b[i]
                            txzr = pxr * dz_b[i] + pzr * dx_b[i]
                            txzi = pxi * dz_b[i] + pzi * dx_b[i]
                            tyyr = alr_b[i] + 2.0 * pyr * dy_b[i]
                            tyyi = ali_b[i] + 2.0 * pyi * dy_b[i]
                            tyzr = pyr * dz_b[i] + pzr * dy_b[i]
                            tyzi = pyi * dz_b[i] + pzi * dy_b[i]
                            tzzr = alr_b[i] + 2.0 * pzr * dz_b[i]
                            tzzi = ali_b[i] + 2.0 * pzi * dz_b[i]
                            ar[4, i] -= (
                                (a2r_b[i] * txxr - a2i_b[i] * txxi)
                                + a3ar * dx_b[i] * dx_b[i]
                            )
                            ai[4, i] -= (
                                (a2r_b[i] * txxi + a2i_b[i] * txxr)
                                + a3ai * dx_b[i] * dx_b[i]
                            )
                            ar[5, i] -= (
                                (a2r_b[i] * txyr - a2i_b[i] * txyi)
                                + a3ar * dx_b[i] * dy_b[i]
                            )
                            ai[5, i] -= (
                                (a2r_b[i] * txyi + a2i_b[i] * txyr)
                                + a3ai * dx_b[i] * dy_b[i]
                            )
                            ar[6, i] -= (
                                (a2r_b[i] * txzr - a2i_b[i] * txzi)
                                + a3ar * dx_b[i] * dz_b[i]
                            )
                            ai[6, i] -= (
                                (a2r_b[i] * txzi + a2i_b[i] * txzr)
                                + a3ai * dx_b[i] * dz_b[i]
                            )
                            ar[7, i] -= (
                                (a2r_b[i] * tyyr - a2i_b[i] * tyyi)
                                + a3ar * dy_b[i] * dy_b[i]
                            )
                            ai[7, i] -= (
                                (a2r_b[i] * tyyi + a2i_b[i] * tyyr)
                                + a3ai * dy_b[i] * dy_b[i]
                            )
                            ar[8, i] -= (
                                (a2r_b[i] * tyzr - a2i_b[i] * tyzi)
                                + a3ar * dy_b[i] * dz_b[i]
                            )
                            ai[8, i] -= (
                                (a2r_b[i] * tyzi + a2i_b[i] * tyzr)
                                + a3ai * dy_b[i] * dz_b[i]
                            )
                            ar[9, i] -= (
                                (a2r_b[i] * tzzr - a2i_b[i] * tzzi)
                                + a3ar * dz_b[i] * dz_b[i]
                            )
                            ai[9, i] -= (
                                (a2r_b[i] * tzzi + a2i_b[i] * tzzr)
                                + a3ai * dz_b[i] * dz_b[i]
                            )
            for c1 in Fin.loop(10):
                for i1 in Fin.loop(_W):
                    out_r[d, c1, ta, i1] += scale * ar[c1, i1]
                    out_i[d, c1, ta, i1] += scale * ai[c1, i1]


@kernel
def list1_p2p_3d_helm_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    kr: _T_cl,  # pyright: ignore
    ki: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = False,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
    is_real_k: Const[bool] = True,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 3D Helmholtz with Hessian."""
    for ta in nbr_tile.dom:
        for d in den_r.dom:
            ar = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            ai = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            dz_b = scratch((Fin[_W],), dtype=_T_cl)
            a0r_b = scratch((Fin[_W],), dtype=_T_cl)
            a0i_b = scratch((Fin[_W],), dtype=_T_cl)
            a1r_b = scratch((Fin[_W],), dtype=_T_cl)
            a1i_b = scratch((Fin[_W],), dtype=_T_cl)
            a2r_b = scratch((Fin[_W],), dtype=_T_cl)
            a2i_b = scratch((Fin[_W],), dtype=_T_cl)
            a3r_b = scratch((Fin[_W],), dtype=_T_cl)
            a3i_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(10):
                for i0 in Fin.loop(_W):
                    ar[c0, i0] = 0.0
                    ai[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    zj = let(sz[tb, j])
                    for i in Fin.loop(_W):
                        dx = tx[ta, i] - xj
                        dy = ty[ta, i] - yj
                        dz = tz[ta, i] - zj
                        dx_b[i] = dx
                        dy_b[i] = dy
                        dz_b[i] = dz
                        r2 = dx * dx + dy * dy + dz * dz
                        r = sqrt(where(r2 > 0.0, r2, 1.0))
                        ir = where(r2 > 0.0, 1.0, 0.0) / r
                        ir2 = ir * ir
                        ir3 = ir2 * ir
                        ir5 = ir3 * ir2
                        wr = 0.0 if is_real_k else (ki * r)
                        wi = -kr * r
                        em = 1.0 if is_real_k else exp(-wr)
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
                        if has_dip and pg == 3:
                            w3r = w2r * wr - w2i * wi
                            w3i = w2r * wi + w2i * wr
                            p3r = 15.0 + 15.0 * wr + 6.0 * w2r + w3r
                            p3i = 15.0 * wi + 6.0 * w2i + w3i
                            ir7 = ir5 * ir2
                            a3r_b[i] = -(p3r * ezr - p3i * ezi) * ir7
                            a3i_b[i] = -(p3r * ezi + p3i * ezr) * ir7
                    if has_chg:
                        qjr = let(den_r[d, 0, tb, j])
                        qji = let(den_i[d, 0, tb, j])
                        for i in Fin.loop(_W):
                            ar[0, i] += qjr * a0r_b[i] - qji * a0i_b[i]
                            ai[0, i] += qjr * a0i_b[i] + qji * a0r_b[i]
                            if pg >= 2:
                                qa1r = qjr * a1r_b[i] - qji * a1i_b[i]
                                qa1i = qjr * a1i_b[i] + qji * a1r_b[i]
                                ar[1, i] += qa1r * dx_b[i]
                                ai[1, i] += qa1i * dx_b[i]
                                ar[2, i] += qa1r * dy_b[i]
                                ai[2, i] += qa1i * dy_b[i]
                                ar[3, i] += qa1r * dz_b[i]
                                ai[3, i] += qa1i * dz_b[i]
                            if pg == 3:
                                qa1r = qjr * a1r_b[i] - qji * a1i_b[i]
                                qa1i = qjr * a1i_b[i] + qji * a1r_b[i]
                                qa2r = qjr * a2r_b[i] - qji * a2i_b[i]
                                qa2i = qjr * a2i_b[i] + qji * a2r_b[i]
                                ar[4, i] += qa1r + qa2r * dx_b[i] * dx_b[i]
                                ai[4, i] += qa1i + qa2i * dx_b[i] * dx_b[i]
                                ar[5, i] += qa2r * dx_b[i] * dy_b[i]
                                ai[5, i] += qa2i * dx_b[i] * dy_b[i]
                                ar[6, i] += qa2r * dx_b[i] * dz_b[i]
                                ai[6, i] += qa2i * dx_b[i] * dz_b[i]
                                ar[7, i] += qa1r + qa2r * dy_b[i] * dy_b[i]
                                ai[7, i] += qa1i + qa2i * dy_b[i] * dy_b[i]
                                ar[8, i] += qa2r * dy_b[i] * dz_b[i]
                                ai[8, i] += qa2i * dy_b[i] * dz_b[i]
                                ar[9, i] += qa1r + qa2r * dz_b[i] * dz_b[i]
                                ai[9, i] += qa1i + qa2i * dz_b[i] * dz_b[i]
                    if has_dip:
                        pxr = let(den_r[d, 1, tb, j])
                        pxi = let(den_i[d, 1, tb, j])
                        pyr = let(den_r[d, 2, tb, j])
                        pyi = let(den_i[d, 2, tb, j])
                        pzr = let(den_r[d, 3, tb, j])
                        pzi = let(den_i[d, 3, tb, j])
                        for i in Fin.loop(_W):
                            alr = pxr * dx_b[i] + pyr * dy_b[i] + pzr * dz_b[i]
                            ali = pxi * dx_b[i] + pyi * dy_b[i] + pzi * dz_b[i]
                            ar[0, i] -= a1r_b[i] * alr - a1i_b[i] * ali
                            ai[0, i] -= a1r_b[i] * ali + a1i_b[i] * alr
                            if pg >= 2:
                                a2alr = a2r_b[i] * alr - a2i_b[i] * ali
                                a2ali = a2r_b[i] * ali + a2i_b[i] * alr
                                ar[1, i] -= (a1r_b[i] * pxr - a1i_b[i] * pxi) + a2alr * dx_b[i]
                                ai[1, i] -= (a1r_b[i] * pxi + a1i_b[i] * pxr) + a2ali * dx_b[i]
                                ar[2, i] -= (a1r_b[i] * pyr - a1i_b[i] * pyi) + a2alr * dy_b[i]
                                ai[2, i] -= (a1r_b[i] * pyi + a1i_b[i] * pyr) + a2ali * dy_b[i]
                                ar[3, i] -= (a1r_b[i] * pzr - a1i_b[i] * pzi) + a2alr * dz_b[i]
                                ai[3, i] -= (a1r_b[i] * pzi + a1i_b[i] * pzr) + a2ali * dz_b[i]
                            if pg == 3:
                                a3ar = a3r_b[i] * alr - a3i_b[i] * ali
                                a3ai = a3r_b[i] * ali + a3i_b[i] * alr
                                txxr = alr + 2.0 * pxr * dx_b[i]
                                txxi = ali + 2.0 * pxi * dx_b[i]
                                txyr = pxr * dy_b[i] + pyr * dx_b[i]
                                txyi = pxi * dy_b[i] + pyi * dx_b[i]
                                txzr = pxr * dz_b[i] + pzr * dx_b[i]
                                txzi = pxi * dz_b[i] + pzi * dx_b[i]
                                tyyr = alr + 2.0 * pyr * dy_b[i]
                                tyyi = ali + 2.0 * pyi * dy_b[i]
                                tyzr = pyr * dz_b[i] + pzr * dy_b[i]
                                tyzi = pyi * dz_b[i] + pzi * dy_b[i]
                                tzzr = alr + 2.0 * pzr * dz_b[i]
                                tzzi = ali + 2.0 * pzi * dz_b[i]
                                ar[4, i] -= (a2r_b[i] * txxr - a2i_b[i] * txxi) + a3ar * dx_b[i] * dx_b[i]
                                ai[4, i] -= (a2r_b[i] * txxi + a2i_b[i] * txxr) + a3ai * dx_b[i] * dx_b[i]
                                ar[5, i] -= (a2r_b[i] * txyr - a2i_b[i] * txyi) + a3ar * dx_b[i] * dy_b[i]
                                ai[5, i] -= (a2r_b[i] * txyi + a2i_b[i] * txyr) + a3ai * dx_b[i] * dy_b[i]
                                ar[6, i] -= (a2r_b[i] * txzr - a2i_b[i] * txzi) + a3ar * dx_b[i] * dz_b[i]
                                ai[6, i] -= (a2r_b[i] * txzi + a2i_b[i] * txzr) + a3ai * dx_b[i] * dz_b[i]
                                ar[7, i] -= (a2r_b[i] * tyyr - a2i_b[i] * tyyi) + a3ar * dy_b[i] * dy_b[i]
                                ai[7, i] -= (a2r_b[i] * tyyi + a2i_b[i] * tyyr) + a3ai * dy_b[i] * dy_b[i]
                                ar[8, i] -= (a2r_b[i] * tyzr - a2i_b[i] * tyzi) + a3ar * dy_b[i] * dz_b[i]
                                ai[8, i] -= (a2r_b[i] * tyzi + a2i_b[i] * tyzr) + a3ai * dy_b[i] * dz_b[i]
                                ar[9, i] -= (a2r_b[i] * tzzr - a2i_b[i] * tzzi) + a3ar * dz_b[i] * dz_b[i]
                                ai[9, i] -= (a2r_b[i] * tzzi + a2i_b[i] * tzzr) + a3ai * dz_b[i] * dz_b[i]
            for c1 in Fin.loop(10):
                for i1 in Fin.loop(_W):
                    out_r[d, c1, ta, i1] += scale * ar[c1, i1]
                    out_i[d, c1, ta, i1] += scale * ai[c1, i1]


@kernel
def fmm3d_helm_m2m_octant_kernel(
    child_r: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    child_i: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    sgn_tbl: Arr[Fin[8], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    wh_mat: Arr[Fin[8], Fin[8], _T_cl],  # pyright: ignore
    par_mask: Arr[Fin[8], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    t_re: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    t_im: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz octant M2M via Walsh-Hadamard butterfly and complex matvec."""
    for b in out_r.dom:
        for d in out_r.dom[0]:
            for c in t_re.dom[0]:
                fr = scratch((Fin[8],), dtype=_T_cl)
                fi = scratch((Fin[8],), dtype=_T_cl)
                for p_o in Fin.loop(8):
                    fr[p_o] = 0.0
                    fi[p_o] = 0.0
                for q_o in Fin.loop(8):
                    sr = let(sgn_tbl[q_o, c] * child_r[b, q_o, d, c])
                    si = let(sgn_tbl[q_o, c] * child_i[b, q_o, d, c])
                    for p_o in Fin.loop(8):
                        w = let(wh_mat[p_o, q_o])
                        fr[p_o] += w * sr
                        fi[p_o] += w * si
                for r in t_re.dom:
                    pr = scratch((Fin[1],), dtype=_T_cl)
                    pi = scratch((Fin[1],), dtype=_T_cl)
                    pr[0] = 0.0
                    pi[0] = 0.0
                    for p_o in Fin.loop(8):
                        pm = let(par_mask[p_o, r])
                        pr[0] += pm * fr[p_o]
                        pi[0] += pm * fi[p_o]
                    tr = let(t_re[r, c])
                    ti = let(t_im[r, c])
                    out_r[b, d, r] += tr * pr[0] - ti * pi[0]
                    out_i[b, d, r] += tr * pi[0] + ti * pr[0]


@kernel
def fmm3d_helm_l2l_octant_kernel(
    par_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    par_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    sgn_tbl: Arr[Fin[8], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    wh_mat: Arr[Fin[8], Fin[8], _T_cl],  # pyright: ignore
    par_mask: Arr[Fin[8], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    t_re: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    t_im: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    child_r: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    child_i: Arr[Fin[_n_bx_cl], Fin[8], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz octant L2L via complex matvec and Walsh-Hadamard butterfly."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for c in t_re.dom[0]:
                fr = scratch((Fin[8],), dtype=_T_cl)
                fi = scratch((Fin[8],), dtype=_T_cl)
                for p_o in Fin.loop(8):
                    fr[p_o] = 0.0
                    fi[p_o] = 0.0
                for r in t_re.dom:
                    pr = let(par_r[b, d, r])
                    pi = let(par_i[b, d, r])
                    tr = let(t_re[r, c])
                    ti = let(t_im[r, c])
                    vr = let(tr * pr - ti * pi)
                    vi = let(tr * pi + ti * pr)
                    for p_o in Fin.loop(8):
                        pm = let(par_mask[p_o, r])
                        fr[p_o] += pm * vr
                        fi[p_o] += pm * vi
                for q_o in Fin.loop(8):
                    acc_r = scratch((Fin[1],), dtype=_T_cl)
                    acc_i = scratch((Fin[1],), dtype=_T_cl)
                    acc_r[0] = 0.0
                    acc_i[0] = 0.0
                    for p_o in Fin.loop(8):
                        acc_r[0] += wh_mat[q_o, p_o] * fr[p_o]
                        acc_i[0] += wh_mat[q_o, p_o] * fi[p_o]
                    child_r[b, q_o, d, c] += sgn_tbl[q_o, c] * acc_r[0]
                    child_i[b, q_o, d, c] += sgn_tbl[q_o, c] * acc_i[0]


@kernel
def fmm3d_helm_wigner_rot_kernel(
    w_dense: Arr[Fin[_n_sh_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    in_r: Arr[Fin[_n_bx_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    in_i: Arr[Fin[_n_bx_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz complex Wigner axis rotation over active boxes."""
    for b in in_r.dom:
        for r in w_dense.dom:
            acc_r = scratch((Fin[1],), dtype=_T_cl)
            acc_i = scratch((Fin[1],), dtype=_T_cl)
            acc_r[0] = 0.0
            acc_i[0] = 0.0
            for c in w_dense.dom[0]:
                acc_r[0] += w_dense[r, c] * in_r[b, c]
                acc_i[0] += w_dense[r, c] * in_i[b, c]
            out_r[b, r] = acc_r[0]
            out_i[b, r] = acc_i[0]


@kernel
def fmm3d_helm_e2e_shift_kernel(
    ep_r: Arr[Fin[_n_pr_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ep_i: Arr[Fin[_n_pr_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    sh_r: Arr[Fin[_n_pr_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    sh_i: Arr[Fin[_n_pr_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_exp_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz E2E complex shift-accumulate across exponential modes."""
    for m in out_r.dom:
        for k in ep_r.dom:
            out_r[m] += sh_r[k, m] * ep_r[k, m] - sh_i[k, m] * ep_i[k, m]
            out_i[m] += sh_r[k, m] * ep_i[k, m] + sh_i[k, m] * ep_r[k, m]


@kernel
def fmm3d_helm_e2l_rad_kernel(
    cp_r: Arr[Fin[_n_bx_cl], Fin[_n_ch_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    cp_i: Arr[Fin[_n_bx_cl], Fin[_n_ch_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    cn_r: Arr[Fin[_n_bx_cl], Fin[_n_ch_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    cn_i: Arr[Fin[_n_bx_cl], Fin[_n_ch_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    rad_r: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    rad_i: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    sh_to_ch: Arr[Fin[_n_sh_cl], Fin[_n_ch_cl]],  # pyright: ignore
    sh_z_par: Arr[Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    inv_h: _T_cl,  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz E2L radial back-projection into local expansions."""
    for b in cp_r.dom:
        for mu in sh_to_ch.dom:
            ch = let(sh_to_ch[mu])
            zp = let(sh_z_par[mu])
            acc_r = scratch((Fin[1],), dtype=_T_cl)
            acc_i = scratch((Fin[1],), dtype=_T_cl)
            acc_r[0] = 0.0
            acc_i[0] = 0.0
            for j in rad_r.dom[0]:
                sr = let(cp_r[b, ch, j] + zp * cn_r[b, ch, j])
                si = let(cp_i[b, ch, j] + zp * cn_i[b, ch, j])
                acc_r[0] += rad_r[mu, j] * sr - rad_i[mu, j] * si
                acc_i[0] += rad_r[mu, j] * si + rad_i[mu, j] * sr
            loc_r[b, mu] = inv_h * acc_r[0]
            loc_i[b, mu] = inv_h * acc_i[0]


@kernel
def fmm3d_helm_p2m_accum_kernel(
    h_vals: Arr[Fin[_n_src_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    fn_r: Arr[Fin[_n_src_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    fn_i: Arr[Fin[_n_src_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    qr: Arr[Fin[_nd_cl], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    qi: Arr[Fin[_nd_cl], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    mp_r: Arr[Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz P2M complex radial-harmonic charge accumulation."""
    for d in qr.dom:
        for mu in h_vals.dom[0]:
            acc_r = scratch((Fin[1],), dtype=_T_cl)
            acc_i = scratch((Fin[1],), dtype=_T_cl)
            acc_r[0] = 0.0
            acc_i[0] = 0.0
            for i in h_vals.dom:
                acc_r[0] += (
                    qr[d, i] * fn_r[i, mu] - qi[d, i] * fn_i[i, mu]
                ) * h_vals[i, mu]
                acc_i[0] += (
                    qr[d, i] * fn_i[i, mu] + qi[d, i] * fn_r[i, mu]
                ) * h_vals[i, mu]
            mp_r[d, mu] += acc_r[0]
            mp_i[d, mu] += acc_i[0]


@kernel
def fmm3d_helm_l2p_accum_kernel(
    h_vals: Arr[Fin[_n_tgt_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    fn_r: Arr[Fin[_n_tgt_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    fn_i: Arr[Fin[_n_tgt_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """3D Helmholtz L2P complex radial-harmonic potential evaluation."""
    for d in loc_r.dom:
        for i in h_vals.dom:
            acc_r = scratch((Fin[1],), dtype=_T_cl)
            acc_i = scratch((Fin[1],), dtype=_T_cl)
            acc_r[0] = 0.0
            acc_i[0] = 0.0
            for mu in h_vals.dom[0]:
                vr = fn_r[i, mu] * h_vals[i, mu]
                vi = fn_i[i, mu] * h_vals[i, mu]
                acc_r[0] += loc_r[d, mu] * vr - loc_i[d, mu] * vi
                acc_i[0] += loc_r[d, mu] * vi + loc_i[d, mu] * vr
            out_r[d, i] += scale * acc_r[0]
            out_i[d, i] += scale * acc_i[0]
