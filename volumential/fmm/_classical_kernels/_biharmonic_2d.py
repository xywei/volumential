# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""2D scalar and Goursat biharmonic Loopty direct and List-1 P2P kernels."""

from __future__ import annotations

from loopty import (
    Arr,
    Const,
    Fin,
    kernel,
    let,
    scratch,
)
from loopty.math import log, where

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
def direct_bh2d_scalar_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
    include_dip_lin: Const[bool] = True,  # pyright: ignore
):
    """SIMD-tiled 2D scalar biharmonic direct P2P (``r^2 log r`` + dipoles)."""
    dip_c = 1.0 if include_dip_lin else 0.0
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            r2_b = scratch((Fin[_W],), dtype=_T_cl)
            lr_b = scratch((Fin[_W],), dtype=_T_cl)
            a1_b = scratch((Fin[_W],), dtype=_T_cl)
            a2_b = scratch((Fin[_W],), dtype=_T_cl)
            al_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(6):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    dx_b[i] = tx[ta, i] - sx[j]
                    dy_b[i] = ty[ta, i] - sy[j]
                    r2_b[i] = dx_b[i] * dx_b[i] + dy_b[i] * dy_b[i]
                    mask = where(r2_b[i] > 0.0, 1.0, 0.0)
                    sr2 = where(r2_b[i] > 0.0, r2_b[i], 1.0)
                    lr_b[i] = 0.5 * mask * log(sr2)
                    ir2 = mask / sr2
                    a1_b[i] = mask * (2.0 * lr_b[i] + 1.0)
                    a2_b[i] = 2.0 * ir2
                    if has_chg:
                        qj = src_den[d, 0, j]
                        acc[0, i] += qj * r2_b[i] * lr_b[i]
                        if pg >= 2:
                            acc[1, i] += qj * a1_b[i] * dx_b[i]
                            acc[2, i] += qj * a1_b[i] * dy_b[i]
                        if pg == 3:
                            acc[3, i] += qj * (a1_b[i] + a2_b[i] * dx_b[i] * dx_b[i])
                            acc[4, i] += qj * (a2_b[i] * dx_b[i] * dy_b[i])
                            acc[5, i] += qj * (a1_b[i] + a2_b[i] * dy_b[i] * dy_b[i])
                    if has_dip:
                        px = src_den[d, 1, j]
                        py = src_den[d, 2, j]
                        a1d = mask * (2.0 * lr_b[i] + dip_c)
                        al_b[i] = px * dx_b[i] + py * dy_b[i]
                        acc[0, i] -= a1d * al_b[i]
                        if pg >= 2:
                            acc[1, i] -= a1d * px + a2_b[i] * al_b[i] * dx_b[i]
                            acc[2, i] -= a1d * py + a2_b[i] * al_b[i] * dy_b[i]
                            if not include_dip_lin:
                                acc[1, i] += where(r2_b[i] > 0.0, 0.0, px)
                                acc[2, i] += where(r2_b[i] > 0.0, 0.0, py)
                        if pg == 3:
                            a3 = -4.0 * ir2 * ir2
                            acc[3, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * px * dx_b[i])
                                + a3 * al_b[i] * dx_b[i] * dx_b[i]
                            )
                            acc[4, i] -= (
                                a2_b[i] * (px * dy_b[i] + py * dx_b[i])
                                + a3 * al_b[i] * dx_b[i] * dy_b[i]
                            )
                            acc[5, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * py * dy_b[i])
                                + a3 * al_b[i] * dy_b[i] * dy_b[i]
                            )
            for c1 in Fin.loop(6):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


@kernel
def list1_p2p_bh2d_scalar_kernel(
    tx: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    sx_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    sy_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    q_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    px_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    py_nbr: Arr[Fin[_n_lv_cl], _chunk_nbrs_cl, _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out0: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out1: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out2: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out3: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out4: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
    out5: Arr[Fin[_n_lv_cl], _chunk_pts_cl, _T_cl],  # pyright: ignore
):
    """Unpadded streaming SIMD List-1 P2P for 2D scalar biharmonic (``include_dip_lin=0``)."""
    for li in tx.dom:
        acc = scratch((Fin[6],), dtype=_T_cl)
        for i in tx.dom[li]:
            xi = let(tx[li, i])
            yi = let(ty[li, i])
            for c0 in Fin.loop(6):
                acc[c0] = 0.0
            for j in sx_nbr.dom[li]:
                dx = let(xi - sx_nbr[li, j])
                dy = let(yi - sy_nbr[li, j])
                r2 = let(dx * dx + dy * dy)
                mask = let(where(r2 > 0.0, 1.0, 0.0))
                sr2 = let(where(r2 > 0.0, r2, 1.0))
                lr = let(0.5 * mask * log(sr2))
                ir2 = let(mask / sr2)
                a1 = let(mask * (2.0 * lr + 1.0))
                a1d = let(mask * (2.0 * lr))
                a2 = let(2.0 * ir2)
                a3 = let(-4.0 * ir2 * ir2)
                qj = let(q_nbr[li, j])
                px = let(px_nbr[li, j])
                py = let(py_nbr[li, j])
                al = let(px * dx + py * dy)
                acc[0] += qj * (r2 * lr) - a1d * al
                acc[1] += qj * a1 * dx - (a1d * px + a2 * al * dx) + (1.0 - mask) * px
                acc[2] += qj * a1 * dy - (a1d * py + a2 * al * dy) + (1.0 - mask) * py
                acc[3] += qj * (a1 + a2 * dx * dx) - (
                    a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx
                )
                acc[4] += qj * (a2 * dx * dy) - (
                    a2 * (px * dy + py * dx) + a3 * al * dx * dy
                )
                acc[5] += qj * (a1 + a2 * dy * dy) - (
                    a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy
                )
            out0[li, i] = scale * acc[0]
            out1[li, i] = scale * acc[1]
            out2[li, i] = scale * acc[2]
            out3[li, i] = scale * acc[3]
            out4[li, i] = scale * acc[4]
            out5[li, i] = scale * acc[5]


@kernel
def direct_bh2d_goursat_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[5], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[5], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    pg: Const[int] = 3,  # pyright: ignore
):
    """SIMD-tiled 2D Goursat biharmonic direct P2P with packed ``(c1..d3)``."""
    for ta in tx.dom:
        for d in den_r.dom:
            ar = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            ai = scratch((Fin[7], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            z1r_b = scratch((Fin[_W],), dtype=_T_cl)
            z1i_b = scratch((Fin[_W],), dtype=_T_cl)
            z2r_b = scratch((Fin[_W],), dtype=_T_cl)
            z2i_b = scratch((Fin[_W],), dtype=_T_cl)
            z3r_b = scratch((Fin[_W],), dtype=_T_cl)
            z3i_b = scratch((Fin[_W],), dtype=_T_cl)
            zb4r_b = scratch((Fin[_W],), dtype=_T_cl)
            zb4i_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(7):
                for i0 in Fin.loop(_W):
                    ar[c0, i0] = 0.0
                    ai[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    dx_b[i] = tx[ta, i] - sx[j]
                    dy_b[i] = ty[ta, i] - sy[j]
                    r2 = dx_b[i] * dx_b[i] + dy_b[i] * dy_b[i]
                    mask = where(r2 > 0.0, 1.0, 0.0)
                    sr2 = where(r2 > 0.0, r2, 1.0)
                    ir2 = mask / sr2
                    z1r_b[i] = dx_b[i] * ir2
                    z1i_b[i] = -dy_b[i] * ir2
                    zb1r = z1r_b[i]
                    zb1i = -z1i_b[i]
                    z2r_b[i] = z1r_b[i] * z1r_b[i] - z1i_b[i] * z1i_b[i]
                    z2i_b[i] = 2.0 * z1r_b[i] * z1i_b[i]
                    zb2r = z2r_b[i]
                    zb2i = -z2i_b[i]
                    z3r_b[i] = z2r_b[i] * z1r_b[i] - z2i_b[i] * z1i_b[i]
                    z3i_b[i] = z2r_b[i] * z1i_b[i] + z2i_b[i] * z1r_b[i]
                    zb3r = z3r_b[i]
                    zb3i = -z3i_b[i]
                    zb4r_b[i] = zb2r * zb2r - zb2i * zb2i
                    zb4i_b[i] = 2.0 * zb2r * zb2i
                    zzb1r = dx_b[i] * zb1r - dy_b[i] * zb1i
                    zzb1i = dx_b[i] * zb1i + dy_b[i] * zb1r
                    zzb2r = dx_b[i] * zb2r - dy_b[i] * zb2i
                    zzb2i = dx_b[i] * zb2i + dy_b[i] * zb2r
                    zzb3r = dx_b[i] * zb3r - dy_b[i] * zb3i
                    zzb3i = dx_b[i] * zb3i + dy_b[i] * zb3r
                    zzb4r = dx_b[i] * zb4r_b[i] - dy_b[i] * zb4i_b[i]
                    zzb4i = dx_b[i] * zb4i_b[i] + dy_b[i] * zb4r_b[i]
                    two_lr = mask * log(sr2)
                    c1r = den_r[d, 0, j]
                    c1i = den_i[d, 0, j]
                    c2r = den_r[d, 1, j]
                    c2i = den_i[d, 1, j]
                    d1r = den_r[d, 2, j]
                    d1i = den_i[d, 2, j]
                    d2r = den_r[d, 3, j]
                    d2i = den_i[d, 3, j]
                    d3r = den_r[d, 4, j]
                    d3i = den_i[d, 4, j]
                    ar[0, i] += (
                        c1r * two_lr
                        + (c2r * zzb1r - c2i * zzb1i)
                        + (d1r * z1r_b[i] - d1i * z1i_b[i])
                        + (d2r * zzb2r - d2i * zzb2i)
                        + (d3r * zb1r - d3i * zb1i)
                    )
                    ai[0, i] += (
                        c1i * two_lr
                        + (c2r * zzb1i + c2i * zzb1r)
                        + (d1r * z1i_b[i] + d1i * z1r_b[i])
                        + (d2r * zzb2i + d2i * zzb2r)
                        + (d3r * zb1i + d3i * zb1r)
                    )
                    if pg >= 2:
                        ar[1, i] += (c1r * z1r_b[i] - c1i * z1i_b[i]) - (
                            d1r * z2r_b[i] - d1i * z2i_b[i]
                        )
                        ai[1, i] += (c1r * z1i_b[i] + c1i * z1r_b[i]) - (
                            d1r * z2i_b[i] + d1i * z2r_b[i]
                        )
                        ar[2, i] += (c2r * zb1r - c2i * zb1i) + (
                            d2r * zb2r - d2i * zb2i
                        )
                        ai[2, i] += (c2r * zb1i + c2i * zb1r) + (
                            d2r * zb2i + d2i * zb2r
                        )
                        ar[3, i] += (
                            (c1r * zb1r - c1i * zb1i)
                            - (c2r * zzb2r - c2i * zzb2i)
                            - 2.0 * (d2r * zzb3r - d2i * zzb3i)
                            - (d3r * zb2r - d3i * zb2i)
                        )
                        ai[3, i] += (
                            (c1r * zb1i + c1i * zb1r)
                            - (c2r * zzb2i + c2i * zzb2r)
                            - 2.0 * (d2r * zzb3i + d2i * zzb3r)
                            - (d3r * zb2i + d3i * zb2r)
                        )
                    if pg == 3:
                        ar[4, i] += -(c1r * z2r_b[i] - c1i * z2i_b[i]) + 2.0 * (
                            d1r * z3r_b[i] - d1i * z3i_b[i]
                        )
                        ai[4, i] += -(c1r * z2i_b[i] + c1i * z2r_b[i]) + 2.0 * (
                            d1r * z3i_b[i] + d1i * z3r_b[i]
                        )
                        ar[5, i] += -(c2r * zb2r - c2i * zb2i) - 2.0 * (
                            d2r * zb3r - d2i * zb3i
                        )
                        ai[5, i] += -(c2r * zb2i + c2i * zb2r) - 2.0 * (
                            d2r * zb3i + d2i * zb3r
                        )
                        ar[6, i] += (
                            -(c1r * zb2r - c1i * zb2i)
                            + 2.0 * (c2r * zzb3r - c2i * zzb3i)
                            + 6.0 * (d2r * zzb4r - d2i * zzb4i)
                            + 2.0 * (d3r * zb3r - d3i * zb3i)
                        )
                        ai[6, i] += (
                            -(c1r * zb2i + c1i * zb2r)
                            + 2.0 * (c2r * zzb3i + c2i * zzb3r)
                            + 6.0 * (d2r * zzb4i + d2i * zzb4r)
                            + 2.0 * (d3r * zb3i + d3i * zb3r)
                        )
            for i1 in Fin.loop(_W):
                out_r[d, 0, ta, i1] += ar[0, i1]
                out_i[d, 0, ta, i1] += ai[0, i1]
                if pg >= 2:
                    out_r[d, 1, ta, i1] += ar[1, i1]
                    out_i[d, 1, ta, i1] += ai[1, i1]
                    out_r[d, 2, ta, i1] += ar[2, i1]
                    out_i[d, 2, ta, i1] += ai[2, i1]
                    out_r[d, 3, ta, i1] += ar[3, i1]
                    out_i[d, 3, ta, i1] += ai[3, i1]
                if pg == 3:
                    out_r[d, 4, ta, i1] += ar[4, i1] + 2.0 * ar[5, i1] + ar[6, i1]
                    out_i[d, 4, ta, i1] += ai[4, i1] + 2.0 * ai[5, i1] + ai[6, i1]
                    out_r[d, 5, ta, i1] += -(ai[4, i1] - ai[6, i1])
                    out_i[d, 5, ta, i1] += ar[4, i1] - ar[6, i1]
                    out_r[d, 6, ta, i1] += -ar[4, i1] + 2.0 * ar[5, i1] - ar[6, i1]
                    out_i[d, 6, ta, i1] += -ai[4, i1] + 2.0 * ai[5, i1] - ai[6, i1]


@kernel
def list1_p2p_bh2d_goursat_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[5], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[5], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    pg: Const[int] = 3,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 2D Goursat biharmonic (``bhfmm2d``)."""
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
                    a1r = let(den_r[d, 0, tb, j])
                    a1i = let(den_i[d, 0, tb, j])
                    a2r = let(den_r[d, 1, tb, j])
                    a2i = let(den_i[d, 1, tb, j])
                    b1r = let(den_r[d, 2, tb, j])
                    b1i = let(den_i[d, 2, tb, j])
                    b2r = let(den_r[d, 3, tb, j])
                    b2i = let(den_i[d, 3, tb, j])
                    b3r = let(den_r[d, 4, tb, j])
                    b3i = let(den_i[d, 4, tb, j])
                    for i in Fin.loop(_W):
                        dx = let(tx[ta, i] - xj)
                        dy = let(ty[ta, i] - yj)
                        r2 = let(dx * dx + dy * dy)
                        mask = let(where(r2 > 0.0, 1.0, 0.0))
                        sr2 = let(where(r2 > 0.0, r2, 1.0))
                        ir2 = let(mask / sr2)
                        z1r = let(dx * ir2)
                        z1i = let(-dy * ir2)
                        zb1r = z1r
                        zb1i = -z1i
                        z2r = let(z1r * z1r - z1i * z1i)
                        z2i = let(2.0 * z1r * z1i)
                        zb2r = z2r
                        zb2i = -z2i
                        z3r = let(z2r * z1r - z2i * z1i)
                        z3i = let(z2r * z1i + z2i * z1r)
                        zb3r = z3r
                        zb3i = -z3i
                        zb4r = let(zb2r * zb2r - zb2i * zb2i)
                        zb4i = let(2.0 * zb2r * zb2i)
                        zzb1r = dx * zb1r - dy * zb1i
                        zzb1i = dx * zb1i + dy * zb1r
                        zzb2r = dx * zb2r - dy * zb2i
                        zzb2i = dx * zb2i + dy * zb2r
                        zzb3r = dx * zb3r - dy * zb3i
                        zzb3i = dx * zb3i + dy * zb3r
                        zzb4r = dx * zb4r - dy * zb4i
                        zzb4i = dx * zb4i + dy * zb4r
                        two_lr = let(mask * log(sr2))
                        ar[0, i] += (
                            a1r * two_lr
                            + (a2r * zzb1r - a2i * zzb1i)
                            + (b1r * z1r - b1i * z1i)
                            + (b2r * zzb2r - b2i * zzb2i)
                            + (b3r * zb1r - b3i * zb1i)
                        )
                        ai[0, i] += (
                            a1i * two_lr
                            + (a2r * zzb1i + a2i * zzb1r)
                            + (b1r * z1i + b1i * z1r)
                            + (b2r * zzb2i + b2i * zzb2r)
                            + (b3r * zb1i + b3i * zb1r)
                        )
                        if pg >= 2:
                            ar[1, i] += (a1r * z1r - a1i * z1i) - (
                                b1r * z2r - b1i * z2i
                            )
                            ai[1, i] += (a1r * z1i + a1i * z1r) - (
                                b1r * z2i + b1i * z2r
                            )
                            ar[2, i] += (a2r * zb1r - a2i * zb1i) + (
                                b2r * zb2r - b2i * zb2i
                            )
                            ai[2, i] += (a2r * zb1i + a2i * zb1r) + (
                                b2r * zb2i + b2i * zb2r
                            )
                            ar[3, i] += (
                                (a1r * zb1r - a1i * zb1i)
                                - (a2r * zzb2r - a2i * zzb2i)
                                - 2.0 * (b2r * zzb3r - b2i * zzb3i)
                                - (b3r * zb2r - b3i * zb2i)
                            )
                            ai[3, i] += (
                                (a1r * zb1i + a1i * zb1r)
                                - (a2r * zzb2i + a2i * zzb2r)
                                - 2.0 * (b2r * zzb3i + b2i * zzb3r)
                                - (b3r * zb2i + b3i * zb2r)
                            )
                        if pg == 3:
                            ar[4, i] += -(a1r * z2r - a1i * z2i) + 2.0 * (
                                b1r * z3r - b1i * z3i
                            )
                            ai[4, i] += -(a1r * z2i + a1i * z2r) + 2.0 * (
                                b1r * z3i + b1i * z3r
                            )
                            ar[5, i] += -(a2r * zb2r - a2i * zb2i) - 2.0 * (
                                b2r * zb3r - b2i * zb3i
                            )
                            ai[5, i] += -(a2r * zb2i + a2i * zb2r) - 2.0 * (
                                b2r * zb3i + b2i * zb3r
                            )
                            ar[6, i] += (
                                -(a1r * zb2r - a1i * zb2i)
                                + 2.0 * (a2r * zzb3r - a2i * zzb3i)
                                + 6.0 * (b2r * zzb4r - b2i * zzb4i)
                                + 2.0 * (b3r * zb3r - b3i * zb3i)
                            )
                            ai[6, i] += (
                                -(a1r * zb2i + a1i * zb2r)
                                + 2.0 * (a2r * zzb3i + a2i * zzb3r)
                                + 6.0 * (b2r * zzb4i + b2i * zzb4r)
                                + 2.0 * (b3r * zb3i + b3i * zb3r)
                            )
            for i1 in Fin.loop(_W):
                out_r[d, 0, ta, i1] += ar[0, i1]
                out_i[d, 0, ta, i1] += ai[0, i1]
                if pg >= 2:
                    out_r[d, 1, ta, i1] += ar[1, i1]
                    out_i[d, 1, ta, i1] += ai[1, i1]
                    out_r[d, 2, ta, i1] += ar[2, i1]
                    out_i[d, 2, ta, i1] += ai[2, i1]
                    out_r[d, 3, ta, i1] += ar[3, i1]
                    out_i[d, 3, ta, i1] += ai[3, i1]
                if pg == 3:
                    out_r[d, 4, ta, i1] += ar[4, i1] + 2.0 * ar[5, i1] + ar[6, i1]
                    out_i[d, 4, ta, i1] += ai[4, i1] + 2.0 * ai[5, i1] + ai[6, i1]
                    out_r[d, 5, ta, i1] += -(ai[4, i1] - ai[6, i1])
                    out_i[d, 5, ta, i1] += ar[4, i1] - ar[6, i1]
                    out_r[d, 6, ta, i1] += -ar[4, i1] + 2.0 * ar[5, i1] - ar[6, i1]
                    out_i[d, 6, ta, i1] += -ai[4, i1] + 2.0 * ai[5, i1] - ai[6, i1]
