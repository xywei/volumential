# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Contiguous chunked micro-core short-range Horner P2P kernels (1D/2D/3D)."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import log, sqrt, where

from volumential.fmm.unified_boxcode.kernels._common import (
    T_val,
    _horner_expr,
    blk,
    cnbr,
    deg_p1,
    n_chunks,
    n_rhs,
)


def _micro_1d_term(
    tx: Any,
    sx: Any,
    sw: Any,
    poly_c: Any,
    r_cut2: Any,
    inv_rcut: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Single 1D short-range Horner interaction contribution."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    in_ball = let((r2 > eps_r2) & (r2 < r_cut2))
    u = let(sqrt(where(in_ball, r2, one)) * inv_rcut)
    return where(in_ball, sw * _horner_expr(u, poly_c, deg_p1), zero)


@kernel
def unified_microcore_short_1d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
):
    """Portable 1D contiguous-chunk short-range Horner P2P (GPU/OpenCL)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            tx = cx[tc, lt]
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_io[tc, lt] += reduce_sum(
                    _micro_1d_term(
                        tx,
                        cx[sc, ls],
                        cw[sc, ls],
                        poly_c,
                        r_cut2,
                        inv_rcut,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_microcore_short_1d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 1D short-range Horner P2P."""
    for tc in pot_io.dom:
        acc = scratch((blk,), dtype=T_val)
        pc = scratch((deg_p1,), dtype=T_val)
        for d0 in pc.dom:
            pc[d0] = poly_c[d0]
        for lt0 in acc.dom:
            acc[lt0] = pot_io[tc, lt0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((2,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    r2 = dx * dx
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    u = where(r2 < r_cut2, r * inv_rcut, one)
                    w_m = where(r2 > eps_r2, where(r2 < r_cut2, sval[1], zero), zero)
                    acc[lt] += w_m * _horner_expr(u, pc, deg_p1)
        for lt1 in pot_io.dom[tc]:
            pot_io[tc, lt1] = acc[lt1]


def _micro_2d_term(
    tx: Any,
    ty: Any,
    sx: Any,
    sy: Any,
    sw: Any,
    poly_log: Any,
    poly_reg: Any,
    r_cut2: Any,
    inv_rcut2: Any,
    neg_inv_4pi: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Single 2D short-range Horner interaction contribution (zero ``sqrt``)."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    in_ball = let((r2 > eps_r2) & (r2 < r_cut2))
    safe_s = let(where(in_ball, r2 * inv_rcut2, one))
    v_log = _horner_expr(safe_s, poly_log, deg_p1)
    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
    return where(in_ball, sw * (neg_inv_4pi * log(safe_s) * v_log + v_reg), zero)


@kernel
def unified_microcore_short_2d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
):
    """Portable 2D contiguous-chunk short-range Horner P2P (zero ``sqrt``)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_io[tc, lt] += reduce_sum(
                    _micro_2d_term(
                        tx,
                        ty,
                        cx[sc, ls],
                        cy[sc, ls],
                        cw[sc, ls],
                        poly_log,
                        poly_reg,
                        r_cut2,
                        inv_rcut2,
                        neg_inv_4pi,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_microcore_short_2d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 2D short-range Horner P2P (zero ``sqrt``)."""
    for tc in pot_io.dom:
        acc = scratch((blk,), dtype=T_val)
        pl = scratch((deg_p1,), dtype=T_val)
        pr = scratch((deg_p1,), dtype=T_val)
        for d0 in pl.dom:
            pl[d0] = poly_log[d0]
            pr[d0] = poly_reg[d0]
        for lt0 in acc.dom:
            acc[lt0] = pot_io[tc, lt0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((3,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    r2 = dx * dx + dy * dy
                    safe_s = where(
                        r2 > eps_r2, where(r2 < r_cut2, r2 * inv_rcut2, one), one
                    )
                    w_m = where(r2 > eps_r2, where(r2 < r_cut2, sval[2], zero), zero)
                    v_log = _horner_expr(safe_s, pl, deg_p1)
                    v_reg = _horner_expr(safe_s, pr, deg_p1)
                    acc[lt] += w_m * (neg_inv_4pi * log(safe_s) * v_log + v_reg)
        for lt1 in pot_io.dom[tc]:
            pot_io[tc, lt1] = acc[lt1]


@kernel
def unified_microcore_short_2d_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut2: T_val,
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 SIMD 2D short-range Horner P2P."""
    for tc in pot_io.dom:
        pl = scratch((deg_p1,), dtype=T_val)
        pr = scratch((deg_p1,), dtype=T_val)
        for d0 in pl.dom:
            pl[d0] = poly_log[d0]
            pr[d0] = poly_reg[d0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((2,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                k_buf = scratch((blk,), dtype=T_val)
                for lt in k_buf.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    r2 = dx * dx + dy * dy
                    safe_s = where(
                        r2 > eps_r2, where(r2 < r_cut2, r2 * inv_rcut2, one), one
                    )
                    m_eff = where(r2 > eps_r2, where(r2 < r_cut2, one, zero), zero)
                    v_log = _horner_expr(safe_s, pl, deg_p1)
                    v_reg = _horner_expr(safe_s, pr, deg_p1)
                    k_buf[lt] = m_eff * (neg_inv_4pi * log(safe_s) * v_log + v_reg)
                for r_idx in pot_io.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_buf.dom:
                        pot_io[tc, r_idx, lt2] += k_buf[lt2] * wval[0]


def _micro_3d_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    poly_c: Any,
    r_cut2: Any,
    inv_rcut: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Single 3D short-range Horner interaction contribution."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    in_ball = let((r2 > eps_r2) & (r2 < r_cut2))
    r = let(sqrt(where(in_ball, r2, one)))
    u = let(r * inv_rcut)
    return where(in_ball, sw * _horner_expr(u, poly_c, deg_p1), zero) / r


@kernel
def unified_microcore_short_3d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
):
    """Portable 3D contiguous-chunk short-range Horner P2P (GPU/OpenCL)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_io[tc, lt] += inv_4pi * reduce_sum(
                    _micro_3d_term(
                        tx,
                        ty,
                        tz,
                        cx[sc, ls],
                        cy[sc, ls],
                        cz[sc, ls],
                        cw[sc, ls],
                        poly_c,
                        r_cut2,
                        inv_rcut,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_microcore_short_3d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 3D short-range Horner P2P."""
    for tc in pot_io.dom:
        acc = scratch((blk,), dtype=T_val)
        pc = scratch((deg_p1,), dtype=T_val)
        for d0 in pc.dom:
            pc[d0] = poly_c[d0]
        for lt0 in acc.dom:
            acc[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    u = where(r2 < r_cut2, r * inv_rcut, one)
                    w_m = where(r2 > eps_r2, where(r2 < r_cut2, sval[3], zero), zero)
                    acc[lt] += (w_m * _horner_expr(u, pc, deg_p1)) / r
        for lt1 in pot_io.dom[tc]:
            pot_io[tc, lt1] += acc[lt1] * inv_4pi


@kernel
def unified_microcore_short_3d_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_cut2: T_val,
    inv_rcut: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Multi-RHS zero-gather AVX-512 SIMD 3D short-range Horner P2P."""
    for tc in pot_io.dom:
        pc = scratch((deg_p1,), dtype=T_val)
        for d0 in pc.dom:
            pc[d0] = poly_c[d0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                k_buf = scratch((blk,), dtype=T_val)
                for lt in k_buf.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    u = where(r2 < r_cut2, r * inv_rcut, one)
                    m_eff = where(
                        r2 > eps_r2, where(r2 < r_cut2, inv_4pi, zero), zero
                    )
                    k_buf[lt] = (m_eff * _horner_expr(u, pc, deg_p1)) / r
                for r_idx in pot_io.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_buf.dom:
                        pot_io[tc, r_idx, lt2] += k_buf[lt2] * wval[0]
