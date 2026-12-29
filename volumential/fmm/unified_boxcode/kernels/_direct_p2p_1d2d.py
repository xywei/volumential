# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Contiguous chunked 1D and 2D direct :math:`3^d`-box List-1 P2P kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import cos, exp, log, sin, sqrt, where

from volumential.fmm.unified_boxcode.kernels._common import (
    T_val,
    _horner_expr,
    blk,
    cnbr,
    deg_p1,
    n_chunks,
    n_rhs,
)


def _direct_1d_re_term(
    tx: Any,
    sx: Any,
    sw: Any,
    param: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    kernel_id: int,
) -> Any:
    """Real part of a single 1D direct List-1 P2P interaction."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    if kernel_id == 0:
        return where(nz, sw * (-0.5 * r), zero)
    if kernel_id == 1:
        return where(nz, sw * exp(-param * r) / (2.0 * param), zero)
    return where(nz, sw * (-sin(param * r)) / (2.0 * param), zero)


def _direct_1d_im_term(
    tx: Any, sx: Any, sw: Any, param: Any, eps_r2: Any, one: Any, zero: Any
) -> Any:
    """Imaginary part of a single 1D direct Helmholtz P2P interaction."""
    dx = let(tx - sx)
    r2 = let(dx * dx)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    return where(nz, sw * cos(param * r) / (2.0 * param), zero)


@kernel
def unified_direct_p2p_1d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Portable 1D contiguous-chunk direct List-1 P2P (GPU/OpenCL)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_re[tc, lt] += reduce_sum(
                    _direct_1d_re_term(
                        tx,
                        cx[sc, ls],
                        cw[sc, ls],
                        param,
                        eps_r2,
                        one,
                        zero,
                        kernel_id,
                    )
                    for ls in cx.dom[sc]
                )
                if kernel_id == 2:
                    pot_im[tc, lt] += reduce_sum(
                        _direct_1d_im_term(
                            tx, cx[sc, ls], cw[sc, ls], param, eps_r2, one, zero
                        )
                        for ls in cx.dom[sc]
                    )


@kernel
def unified_direct_p2p_1d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_2param: T_val,
    neg_half: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 1D direct List-1 P2P (0=Lap, 1=Yuk, 2=Helm)."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((2,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cw[sc, ls]
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    r2 = dx * dx
                    nz = r2 > eps_r2
                    r = sqrt(where(nz, r2, one))
                    w_eff = where(nz, sval[1], zero)
                    if kernel_id == 0:
                        acc_re[lt] += w_eff * neg_half * r
                    elif kernel_id == 1:
                        acc_re[lt] += w_eff * inv_2param * exp(-param * r)
                    else:
                        acc_re[lt] += w_eff * (-inv_2param) * sin(param * r)
                        acc_im[lt] += w_eff * inv_2param * cos(param * r)
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1]
            pot_im[tc, lt1] = acc_im[lt1]


def _direct_2d_lap_term(
    tx: Any, ty: Any, sx: Any, sy: Any, sw: Any, eps_r2: Any, one: Any, zero: Any
) -> Any:
    """Single 2D direct Laplace P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    nz = let(r2 > eps_r2)
    return where(nz, sw, zero) * log(where(nz, r2, one))


@kernel
def unified_direct_p2p_2d_laplace_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[blk], T_val],
):
    """Portable 2D contiguous-chunk direct Laplace List-1 P2P (GPU/OpenCL)."""
    for tc in pot_out.dom:
        for lt in pot_out.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            pot_out[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_out[tc, lt] += neg_inv_4pi * reduce_sum(
                    _direct_2d_lap_term(
                        tx, ty, cx[sc, ls], cy[sc, ls], cw[sc, ls], eps_r2, one, zero
                    )
                    for ls in cx.dom[sc]
                )


@kernel
def unified_direct_p2p_2d_laplace_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    neg_inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_out: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
):
    """Zero-gather AVX-512 SIMD 2D direct Laplace List-1 P2P."""
    for tc in pot_out.dom:
        acc = scratch((blk,), dtype=T_val)
        for lt0 in acc.dom:
            acc[lt0] = zero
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
                    nz = r2 > eps_r2
                    acc[lt] += where(nz, sval[2], zero) * log(where(nz, r2, one))
        for lt1 in pot_out.dom[tc]:
            pot_out[tc, lt1] = acc[lt1] * neg_inv_4pi


def _direct_2d_poly_re_term(
    tx: Any,
    ty: Any,
    sx: Any,
    sy: Any,
    sw: Any,
    poly_log: Any,
    poly_reg: Any,
    inv_rmax2: Any,
    neg_inv_4pi: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Real part of 2D Yukawa/Helmholtz direct P2P in ``s = r^2 / R_max^2``."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    s_raw = let(r2 * inv_rmax2)
    valid = let((r2 > eps_r2) & (s_raw <= one))
    safe_s = let(where(valid, s_raw, one))
    v_log = _horner_expr(safe_s, poly_log, deg_p1)
    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
    return where(valid, sw * (neg_inv_4pi * log(safe_s) * v_log + v_reg), zero)


def _direct_2d_poly_im_term(
    tx: Any,
    ty: Any,
    sx: Any,
    sy: Any,
    sw: Any,
    poly_log: Any,
    inv_rmax2: Any,
    quarter: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    deg_p1: int,
) -> Any:
    """Imaginary part of 2D Helmholtz direct P2P ``(1/4) J_0(kr)``."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    r2 = let(dx * dx + dy * dy)
    s_raw = let(r2 * inv_rmax2)
    valid = let((r2 > eps_r2) & (s_raw <= one))
    safe_s = let(where(valid, s_raw, one))
    return where(valid, sw * quarter * _horner_expr(safe_s, poly_log, deg_p1), zero)


@kernel
def unified_direct_p2p_2d_poly_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    inv_rmax2: T_val,
    neg_inv_4pi: T_val,
    quarter: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 4,
    is_helmholtz: Const[int] = 0,
):
    """Portable 2D Yukawa/Helmholtz polynomial-Bessel direct P2P (zero ``sqrt``)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_re[tc, lt] += reduce_sum(
                    _direct_2d_poly_re_term(
                        tx,
                        ty,
                        cx[sc, ls],
                        cy[sc, ls],
                        cw[sc, ls],
                        poly_log,
                        poly_reg,
                        inv_rmax2,
                        neg_inv_4pi,
                        eps_r2,
                        one,
                        zero,
                        deg_p1,
                    )
                    for ls in cx.dom[sc]
                )
                if is_helmholtz == 1:
                    pot_im[tc, lt] += reduce_sum(
                        _direct_2d_poly_im_term(
                            tx,
                            ty,
                            cx[sc, ls],
                            cy[sc, ls],
                            cw[sc, ls],
                            poly_log,
                            inv_rmax2,
                            quarter,
                            eps_r2,
                            one,
                            zero,
                            deg_p1,
                        )
                        for ls in cx.dom[sc]
                    )


@kernel
def unified_direct_p2p_2d_poly_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    inv_rmax2: T_val,
    neg_inv_4pi: T_val,
    quarter: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
    is_helmholtz: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 2D Yukawa/Helmholtz polynomial-Bessel direct P2P."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((3,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cw[sc, ls]
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    r2 = dx * dx + dy * dy
                    s_raw = r2 * inv_rmax2
                    safe_s = where(r2 > eps_r2, where(s_raw <= one, s_raw, one), one)
                    v_log = _horner_expr(safe_s, poly_log, deg_p1)
                    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
                    w_eff = where(
                        r2 > eps_r2, where(s_raw <= one, sval[2], zero), zero
                    )
                    acc_re[lt] += w_eff * (neg_inv_4pi * log(safe_s) * v_log + v_reg)
                    if is_helmholtz == 1:
                        acc_im[lt] += w_eff * quarter * v_log
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1]
            pot_im[tc, lt1] = acc_im[lt1]


@kernel
def unified_direct_p2p_2d_poly_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_log: Arr[Fin[deg_p1], T_val],
    poly_reg: Arr[Fin[deg_p1], T_val],
    inv_rmax2: T_val,
    neg_inv_4pi: T_val,
    quarter: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
    is_helmholtz: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 SIMD 2D polynomial-Bessel direct P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((2,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    r2 = dx * dx + dy * dy
                    s_raw = r2 * inv_rmax2
                    safe_s = where(r2 > eps_r2, where(s_raw <= one, s_raw, one), one)
                    v_log = _horner_expr(safe_s, poly_log, deg_p1)
                    v_reg = _horner_expr(safe_s, poly_reg, deg_p1)
                    k_re[lt] = where(
                        r2 > eps_r2,
                        where(
                            s_raw <= one,
                            neg_inv_4pi * log(safe_s) * v_log + v_reg,
                            zero,
                        ),
                        zero,
                    )
                    if is_helmholtz == 1:
                        k_im[lt] = where(
                            r2 > eps_r2,
                            where(s_raw <= one, quarter * v_log, zero),
                            zero,
                        )
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]
                        if is_helmholtz == 1:
                            pot_im[tc, r_idx, lt2] += k_im[lt2] * wval[0]
