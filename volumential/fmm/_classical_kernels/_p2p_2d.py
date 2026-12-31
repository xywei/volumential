# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified 2D P2P Loopty kernels (Laplace, Stokes, Scalar & Goursat Biharmonic)."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, scratch
from loopty.math import log, where

from volumential.fmm._classical_kernels._dims import (
    _W,
    _l1_nbr_cl,
    _n_src_cl,
    _n_st_cl,
    _n_tt_cl,
    _nd_cl,
    _T_cl,
)


def _alloc_1d(n: int) -> tuple[Any, ...]:
    """Allocate ``n`` independent ``(Fin[_W],)`` lane scratches (O(1) ISL)."""
    return tuple(scratch((Fin[_W],), dtype=_T_cl) for _ in range(n))


def _zero_acc(acc: Any, n_c: int) -> None:
    """Zero a ``(Fin[n_c], Fin[_W])`` tile accumulator."""
    for c0 in Fin.loop(n_c):
        for i0 in Fin.loop(_W):
            acc[c0, i0] = 0.0


def _store_scaled(acc: Any, out: Any, d: Any, ta: Any, n_c: int, scale: Any = None) -> None:
    """Accumulate ``acc[0..n_c, 0.._W]`` (optionally scaled) into ``out[d, :, ta, :]``."""
    for c1 in Fin.loop(n_c):
        for i1 in Fin.loop(_W):
            out[d, c1, ta, i1] += acc[c1, i1] if scale is None else scale * acc[c1, i1]


def _emit_2d_laplace_pair(
    dx: Any, dy: Any, qj: Any, px: Any, py: Any, acc: Any, lane: Any, *, has_chg: bool, has_dip: bool, pg: int
) -> None:
    """Accumulate one 2D Laplace pair into ``acc[0..5, lane]`` (1 write/comp)."""
    r2 = let(dx * dx + dy * dy)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2 = let(mask / sr2)
    a0, a1, a2, a3 = let(0.5 * mask * log(sr2)), ir2, let(-2.0 * ir2 * ir2), let(8.0 * ir2 * ir2 * ir2)
    al = let(px * dx + py * dy) if has_dip else 0.0
    acc[0, lane] += (qj * a0 if has_chg else 0.0) - (a1 * al if has_dip else 0.0)
    if pg >= 2:
        acc[1, lane] += (qj * a1 * dx if has_chg else 0.0) - (a1 * px + a2 * al * dx if has_dip else 0.0)
        acc[2, lane] += (qj * a1 * dy if has_chg else 0.0) - (a1 * py + a2 * al * dy if has_dip else 0.0)
    if pg == 3:
        acc[3, lane] += (qj * (a1 + a2 * dx * dx) if has_chg else 0.0) - (a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx if has_dip else 0.0)
        acc[4, lane] += (qj * (a2 * dx * dy) if has_chg else 0.0) - (a2 * (px * dy + py * dx) + a3 * al * dx * dy if has_dip else 0.0)
        acc[5, lane] += (qj * (a1 + a2 * dy * dy) if has_chg else 0.0) - (a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy if has_dip else 0.0)


def _emit_stokes2d_pair(
    rx: Any, ry: Any, fxj: Any, fyj: Any, mxj: Any, myj: Any, nxj: Any, nyj: Any,
    c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, bufs: tuple[Any, ...], acc: Any, lane: Any,
    *, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Accumulate one 2D Stokeslet + Stresslet pair (1 write/comp)."""
    rx_b, ry_b, ir2_b, ir4_b, ir6_b = bufs
    rx_b[lane], ry_b[lane] = rx, ry
    rxv, ryv = rx_b[lane], ry_b[lane]
    r2 = let(rxv * rxv + ryv * ryv)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2_b[lane] = mask / sr2
    ir4_b[lane] = ir2_b[lane] * ir2_b[lane]
    ir6_b[lane] = ir4_b[lane] * ir2_b[lane]
    ir2, ir4, ir6 = ir2_b[lane], ir4_b[lane], ir6_b[lane]
    rd = let(rxv * fxj + ryv * fyj) if has_f else 0.0
    lr = let(0.5 * mask * log(sr2)) if has_f else 0.0
    rd2 = let(rd * ir2) if has_f else 0.0
    rm = let(rxv * mxj + ryv * myj) if has_s else 0.0
    rn = let(rxv * nxj + ryv * nyj) if has_s else 0.0
    ab = let(rm * rn) if has_s else 0.0
    ab4 = let(ab * ir4) if has_s else 0.0
    acc[0, lane] += (c_f * (-fxj * lr + rd2 * rxv) if has_f else 0.0) + (c_s * ab4 * rxv if has_s else 0.0)
    acc[1, lane] += (c_f * (-fyj * lr + rd2 * ryv) if has_f else 0.0) + (c_s * ab4 * ryv if has_s else 0.0)
    if want_p:
        mdn = let(mxj * nxj + myj * nyj) if has_s else 0.0
        acc[2, lane] += (c_fp * rd2 if has_f else 0.0) + (c_sp * (mdn * ir2 - 2.0 * ab4) if has_s else 0.0)
    if pg == 2:
        t4 = let(-2.0 * rd * ir4) if has_f else 0.0
        w0, w1, t6 = (let(mxj * rn + nxj * rm), let(myj * rn + nyj * rm), let(-4.0 * ab * ir6)) if has_s else (0.0, 0.0, 0.0)
        acc[3, lane] += (c_f * (rd2 + t4 * rxv * rxv) if has_f else 0.0) + (c_s * ((w0 * rxv + ab) * ir4 + t6 * rxv * rxv) if has_s else 0.0)
        acc[4, lane] += (c_f * ((-fyj * rxv + fxj * ryv) * ir2 + t4 * rxv * ryv) if has_f else 0.0) + (c_s * ((w0 * ryv) * ir4 + t6 * rxv * ryv) if has_s else 0.0)
        acc[5, lane] += (c_f * ((-fxj * ryv + fyj * rxv) * ir2 + t4 * ryv * rxv) if has_f else 0.0) + (c_s * ((w1 * rxv) * ir4 + t6 * ryv * rxv) if has_s else 0.0)
        acc[6, lane] += (c_f * (rd2 + t4 * ryv * ryv) if has_f else 0.0) + (c_s * ((w1 * ryv + ab) * ir4 + t6 * ryv * ryv) if has_s else 0.0)


def _emit_bh2d_scalar_pair(
    dx: Any, dy: Any, qj: Any, px: Any, py: Any, acc: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int, include_dip_lin: bool,
) -> None:
    """Accumulate one 2D scalar biharmonic pair into ``acc[0..5, lane]``."""
    r2 = let(dx * dx + dy * dy)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    lr, ir2 = let(0.5 * mask * log(sr2)), let(mask / sr2)
    a1, a2 = let(mask * (2.0 * lr + 1.0)), let(2.0 * ir2)
    if has_chg:
        acc[0, lane] += qj * r2 * lr
        if pg >= 2:
            acc[1, lane] += qj * a1 * dx
            acc[2, lane] += qj * a1 * dy
        if pg == 3:
            acc[3, lane] += qj * (a1 + a2 * dx * dx)
            acc[4, lane] += qj * (a2 * dx * dy)
            acc[5, lane] += qj * (a1 + a2 * dy * dy)
    if has_dip:
        a1d, al = let(mask * (2.0 * lr + (1.0 if include_dip_lin else 0.0))), let(px * dx + py * dy)
        acc[0, lane] -= a1d * al
        if pg >= 2:
            acc[1, lane] -= a1d * px + a2 * al * dx
            acc[2, lane] -= a1d * py + a2 * al * dy
            if not include_dip_lin:
                acc[1, lane] += (1.0 - mask) * px
                acc[2, lane] += (1.0 - mask) * py
        if pg == 3:
            a3 = let(-4.0 * ir2 * ir2)
            acc[3, lane] -= a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx
            acc[4, lane] -= a2 * (px * dy + py * dx) + a3 * al * dx * dy
            acc[5, lane] -= a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy


def _emit_bh2d_goursat_pair(
    dx: Any, dy: Any, a1r: Any, a1i: Any, a2r: Any, a2i: Any, b1r: Any, b1i: Any, b2r: Any, b2i: Any, b3r: Any, b3i: Any,
    bufs: tuple[Any, ...], ar: Any, ai: Any, lane: Any, *, pg: int,
) -> None:
    """Accumulate one 2D Goursat biharmonic pair using separate 1D scratches."""
    dx_b, dy_b, z1r_b, z1i_b, z2r_b, z2i_b, z3r_b, z3i_b = bufs
    dx_b[lane], dy_b[lane] = dx, dy
    dxv, dyv = dx_b[lane], dy_b[lane]
    r2 = let(dxv * dxv + dyv * dyv)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2 = let(mask / sr2)
    z1r_b[lane], z1i_b[lane] = dxv * ir2, -dyv * ir2
    z1r, z1i = z1r_b[lane], z1i_b[lane]
    z2r_b[lane], z2i_b[lane] = z1r * z1r - z1i * z1i, 2.0 * z1r * z1i
    z2r, z2i = z2r_b[lane], z2i_b[lane]
    z3r_b[lane], z3i_b[lane] = z2r * z1r - z2i * z1i, z2r * z1i + z2i * z1r
    z3r, z3i = z3r_b[lane], z3i_b[lane]
    zb4r, zb4i = let(z2r * z2r - z2i * z2i), let(-2.0 * z2r * z2i)
    zz1r, zz1i = let(dxv * z1r + dyv * z1i), let(-dxv * z1i + dyv * z1r)
    zz2r, zz2i = let(dxv * z2r + dyv * z2i), let(-dxv * z2i + dyv * z2r)
    zz3r, zz3i = let(dxv * z3r + dyv * z3i), let(-dxv * z3i + dyv * z3r)
    zz4r, zz4i = let(dxv * zb4r - dyv * zb4i), let(dxv * zb4i + dyv * zb4r)
    tlr = let(mask * log(sr2))
    ar[0, lane] += a1r * tlr + (a2r * zz1r - a2i * zz1i) + (b1r * z1r - b1i * z1i) + (b2r * zz2r - b2i * zz2i) + (b3r * z1r + b3i * z1i)
    ai[0, lane] += a1i * tlr + (a2r * zz1i + a2i * zz1r) + (b1r * z1i + b1i * z1r) + (b2r * zz2i + b2i * zz2r) + (-b3r * z1i + b3i * z1r)
    if pg >= 2:
        ar[1, lane] += (a1r * z1r - a1i * z1i) - (b1r * z2r - b1i * z2i)
        ai[1, lane] += (a1r * z1i + a1i * z1r) - (b1r * z2i + b1i * z2r)
        ar[2, lane] += (a2r * z1r + a2i * z1i) + (b2r * z2r + b2i * z2i)
        ai[2, lane] += (-a2r * z1i + a2i * z1r) + (-b2r * z2i + b2i * z2r)
        ar[3, lane] += (a1r * z1r + a1i * z1i) - (a2r * zz2r - a2i * zz2i) - 2.0 * (b2r * zz3r - b2i * zz3i) - (b3r * z2r + b3i * z2i)
        ai[3, lane] += (-a1r * z1i + a1i * z1r) - (a2r * zz2i + a2i * zz2r) - 2.0 * (b2r * zz3i + b2i * zz3r) - (-b3r * z2i + b3i * z2r)
    if pg == 3:
        ar[4, lane] += -(a1r * z2r - a1i * z2i) + 2.0 * (b1r * z3r - b1i * z3i)
        ai[4, lane] += -(a1r * z2i + a1i * z2r) + 2.0 * (b1r * z3i + b1i * z3r)
        ar[5, lane] += -(a2r * z2r + a2i * z2i) - 2.0 * (b2r * z3r + b2i * z3i)
        ai[5, lane] += -(-a2r * z2i + a2i * z2r) - 2.0 * (-b2r * z3i + b2i * z3r)
        ar[6, lane] += -(a1r * z2r + a1i * z2i) + 2.0 * (a2r * zz3r - a2i * zz3i) + 6.0 * (b2r * zz4r - b2i * zz4i) + 2.0 * (b3r * z3r + b3i * z3i)
        ai[6, lane] += -(-a1r * z2i + a1i * z2r) + 2.0 * (a2r * zz3i + a2i * zz3r) + 6.0 * (b2r * zz4i + b2i * zz4r) + 2.0 * (-b3r * z3i + b3i * z3r)


def _emit_bh2d_goursat_store(ar: Any, ai: Any, out_r: Any, out_i: Any, d: Any, ta: Any, *, pg: int) -> None:
    """Convert Goursat ``(zz, zzb, zbzb)`` accumulators and store into outputs."""
    for i1 in Fin.loop(_W):
        out_r[d, 0, ta, i1] += ar[0, i1]
        out_i[d, 0, ta, i1] += ai[0, i1]
        if pg >= 2:
            for c_g in Fin.loop(3):
                out_r[d, 1 + c_g, ta, i1] += ar[1 + c_g, i1]
                out_i[d, 1 + c_g, ta, i1] += ai[1 + c_g, i1]
        if pg == 3:
            out_r[d, 4, ta, i1] += ar[4, i1] + 2.0 * ar[5, i1] + ar[6, i1]
            out_i[d, 4, ta, i1] += ai[4, i1] + 2.0 * ai[5, i1] + ai[6, i1]
            out_r[d, 5, ta, i1] += -(ai[4, i1] - ai[6, i1])
            out_i[d, 5, ta, i1] += ar[4, i1] - ar[6, i1]
            out_r[d, 6, ta, i1] += -ar[4, i1] + 2.0 * ar[5, i1] - ar[6, i1]
            out_i[d, 6, ta, i1] += -ai[4, i1] + 2.0 * ai[5, i1] - ai[6, i1]


@kernel
def direct_2d_laplace_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl], scale: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = True, pg: Const[int] = 3,
):
    """SIMD-tiled 2D Laplace direct P2P with packed ``(q, dpx, dpy)``."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            _zero_acc(acc, 6)
            for j in sx.dom:
                xj, yj = let(sx[j]), let(sy[j])
                qj = let(src_den[d, 0, j]) if has_chg else 0.0
                px, py = (let(src_den[d, 1, j]), let(src_den[d, 2, j])) if has_dip else (0.0, 0.0)
                for i in Fin.loop(_W):
                    _emit_2d_laplace_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), qj, px, py, acc, i, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg))
            _store_scaled(acc, out, d, ta, 6, scale)


@kernel
def list1_p2p_2d_laplace_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]], scale: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = True, pg: Const[int] = 3,
):
    """Ragged SIMD-tiled List-1 P2P for 2D Laplace with Hessian."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            _zero_acc(acc, 6)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj = let(sx[tb, j]), let(sy[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px, py = (let(src_den[d, 1, tb, j]), let(src_den[d, 2, tb, j])) if has_dip else (0.0, 0.0)
                    for i in Fin.loop(_W):
                        _emit_2d_laplace_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), qj, px, py, acc, i, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg))
            _store_scaled(acc, out, d, ta, 6, scale)


@kernel
def direct_stokes2d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[6], Fin[_n_src_cl], _T_cl],
    c_f: _T_cl, c_fp: _T_cl, c_s: _T_cl, c_sp: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_f: Const[bool] = True, has_s: Const[bool] = True, pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """SIMD-tiled 2D Stokes direct P2P with packed ``(f, m, n)`` densities."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc, bufs = scratch((Fin[7], Fin[_W]), dtype=_T_cl), _alloc_1d(5)
            _zero_acc(acc, 7)
            for j in sx.dom:
                xj, yj = let(sx[j]), let(sy[j])
                fxj, fyj = (let(src_den[d, 0, j]), let(src_den[d, 1, j])) if has_f else (0.0, 0.0)
                mxj, myj, nxj, nyj = (let(src_den[d, 2, j]), let(src_den[d, 3, j]), let(src_den[d, 4, j]), let(src_den[d, 5, j])) if has_s else (0.0, 0.0, 0.0, 0.0)
                for i in Fin.loop(_W):
                    _emit_stokes2d_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), fxj, fyj, mxj, myj, nxj, nyj, c_f, c_fp, c_s, c_sp, bufs, acc, i, has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p))
            _store_scaled(acc, out, d, ta, 7)


@kernel
def list1_p2p_stokes2d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[6], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],
    c_f: _T_cl, c_fp: _T_cl, c_s: _T_cl, c_sp: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_f: Const[bool] = True, has_s: Const[bool] = True, pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 2D Stokes (Stokeslet + Stresslet)."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc, bufs = scratch((Fin[7], Fin[_W]), dtype=_T_cl), _alloc_1d(5)
            _zero_acc(acc, 7)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj = let(sx[tb, j]), let(sy[tb, j])
                    fxj, fyj = (let(src_den[d, 0, tb, j]), let(src_den[d, 1, tb, j])) if has_f else (0.0, 0.0)
                    mxj, myj, nxj, nyj = (let(src_den[d, 2, tb, j]), let(src_den[d, 3, tb, j]), let(src_den[d, 4, tb, j]), let(src_den[d, 5, tb, j])) if has_s else (0.0, 0.0, 0.0, 0.0)
                    for i in Fin.loop(_W):
                        _emit_stokes2d_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), fxj, fyj, mxj, myj, nxj, nyj, c_f, c_fp, c_s, c_sp, bufs, acc, i, has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p))
            _store_scaled(acc, out, d, ta, 7)


@kernel
def direct_bh2d_scalar_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl], scale: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = True, pg: Const[int] = 3, include_dip_lin: Const[bool] = True,
):
    """SIMD-tiled 2D scalar biharmonic direct P2P (``r^2 log r`` + dipoles)."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            _zero_acc(acc, 6)
            for j in sx.dom:
                xj, yj = let(sx[j]), let(sy[j])
                qj = let(src_den[d, 0, j]) if has_chg else 0.0
                px, py = (let(src_den[d, 1, j]), let(src_den[d, 2, j])) if has_dip else (0.0, 0.0)
                for i in Fin.loop(_W):
                    _emit_bh2d_scalar_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), qj, px, py, acc, i, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg), include_dip_lin=bool(include_dip_lin))
            _store_scaled(acc, out, d, ta, 6, scale)


@kernel
def list1_p2p_bh2d_scalar_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]], scale: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = True, pg: Const[int] = 3, include_dip_lin: Const[bool] = False,
):
    """Ragged SIMD-tiled List-1 P2P for 2D scalar biharmonic."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            _zero_acc(acc, 6)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj = let(sx[tb, j]), let(sy[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px, py = (let(src_den[d, 1, tb, j]), let(src_den[d, 2, tb, j])) if has_dip else (0.0, 0.0)
                    for i in Fin.loop(_W):
                        _emit_bh2d_scalar_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), qj, px, py, acc, i, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg), include_dip_lin=bool(include_dip_lin))
            _store_scaled(acc, out, d, ta, 6, scale)


@kernel
def direct_bh2d_goursat_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl],
    den_r: Arr[Fin[_nd_cl], Fin[5], Fin[_n_src_cl], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[5], Fin[_n_src_cl], _T_cl],
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl], out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, pg: Const[int] = 3,
):
    """SIMD-tiled 2D Goursat biharmonic direct P2P with packed ``(c1..d3)``."""
    for ta in tx.dom:
        for d in den_r.dom:
            ar, ai, bufs = scratch((Fin[7], Fin[_W]), dtype=_T_cl), scratch((Fin[7], Fin[_W]), dtype=_T_cl), _alloc_1d(8)
            _zero_acc(ar, 7)
            _zero_acc(ai, 7)
            for j in sx.dom:
                xj, yj = let(sx[j]), let(sy[j])
                a1r, a1i, a2r, a2i = let(den_r[d, 0, j]), let(den_i[d, 0, j]), let(den_r[d, 1, j]), let(den_i[d, 1, j])
                b1r, b1i, b2r, b2i, b3r, b3i = let(den_r[d, 2, j]), let(den_i[d, 2, j]), let(den_r[d, 3, j]), let(den_i[d, 3, j]), let(den_r[d, 4, j]), let(den_i[d, 4, j])
                for i in Fin.loop(_W):
                    _emit_bh2d_goursat_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), a1r, a1i, a2r, a2i, b1r, b1i, b2r, b2i, b3r, b3i, bufs, ar, ai, i, pg=int(pg))
            _emit_bh2d_goursat_store(ar, ai, out_r, out_i, d, ta, pg=int(pg))


@kernel
def list1_p2p_bh2d_goursat_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    den_r: Arr[Fin[_nd_cl], Fin[5], Fin[_n_st_cl], Fin[_W], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[5], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl], out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, pg: Const[int] = 3,
):
    """Ragged SIMD-tiled List-1 P2P for 2D Goursat biharmonic (``bhfmm2d``)."""
    for ta in nbr_tile.dom:
        for d in den_r.dom:
            ar, ai, bufs = scratch((Fin[7], Fin[_W]), dtype=_T_cl), scratch((Fin[7], Fin[_W]), dtype=_T_cl), _alloc_1d(8)
            _zero_acc(ar, 7)
            _zero_acc(ai, 7)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj = let(sx[tb, j]), let(sy[tb, j])
                    a1r, a1i, a2r, a2i = let(den_r[d, 0, tb, j]), let(den_i[d, 0, tb, j]), let(den_r[d, 1, tb, j]), let(den_i[d, 1, tb, j])
                    b1r, b1i, b2r, b2i, b3r, b3i = let(den_r[d, 2, tb, j]), let(den_i[d, 2, tb, j]), let(den_r[d, 3, tb, j]), let(den_i[d, 3, tb, j]), let(den_r[d, 4, tb, j]), let(den_i[d, 4, tb, j])
                    for i in Fin.loop(_W):
                        _emit_bh2d_goursat_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), a1r, a1i, a2r, a2i, b1r, b1i, b2r, b2i, b3r, b3i, bufs, ar, ai, i, pg=int(pg))
            _emit_bh2d_goursat_store(ar, ai, out_r, out_i, d, ta, pg=int(pg))
