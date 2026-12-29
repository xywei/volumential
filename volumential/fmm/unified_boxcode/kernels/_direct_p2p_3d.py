# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Contiguous chunked 3D direct :math:`3^d`-box List-1 P2P kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, reduce_sum, scratch
from loopty.math import cos, exp, rint, sin, sqrt, where

from volumential.fmm.unified_boxcode.kernels._common import (
    T_val,
    _estrin_evenodd_expr,
    blk,
    cnbr,
    deg_p1,
    n_chunks,
    n_rhs,
)


def _direct_3d_re_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    param: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
    kernel_id: int,
) -> Any:
    """Real part of a single 3D direct List-1 P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    w_over_r = let(where(nz, sw, zero) / r)
    if kernel_id == 0:
        return w_over_r
    if kernel_id == 1:
        return w_over_r * exp(-param * r)
    return w_over_r * cos(param * r)


def _direct_3d_im_term(
    tx: Any,
    ty: Any,
    tz: Any,
    sx: Any,
    sy: Any,
    sz: Any,
    sw: Any,
    param: Any,
    eps_r2: Any,
    one: Any,
    zero: Any,
) -> Any:
    """Imaginary part of a single 3D direct Helmholtz List-1 P2P interaction."""
    dx = let(tx - sx)
    dy = let(ty - sy)
    dz = let(tz - sz)
    r2 = let(dx * dx + dy * dy + dz * dz)
    nz = let(r2 > eps_r2)
    r = let(sqrt(where(nz, r2, one)))
    return (where(nz, sw, zero) / r) * sin(param * r)


@kernel
def unified_direct_p2p_3d_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    kernel_id: Const[int] = 0,
):
    """Portable 3D contiguous-chunk direct List-1 P2P (GPU/OpenCL)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                pot_re[tc, lt] += inv_4pi * reduce_sum(
                    _direct_3d_re_term(
                        tx,
                        ty,
                        tz,
                        cx[sc, ls],
                        cy[sc, ls],
                        cz[sc, ls],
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
                    pot_im[tc, lt] += inv_4pi * reduce_sum(
                        _direct_3d_im_term(
                            tx,
                            ty,
                            tz,
                            cx[sc, ls],
                            cy[sc, ls],
                            cz[sc, ls],
                            cw[sc, ls],
                            param,
                            eps_r2,
                            one,
                            zero,
                        )
                        for ls in cx.dom[sc]
                    )


@kernel
def unified_direct_p2p_3d_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 3D direct List-1 P2P (0=Lap, 1=Yuk, 2=Helm)."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    w_over_r = where(r2 > eps_r2, sval[3], zero) / r
                    if kernel_id == 0:
                        acc_re[lt] += w_over_r
                    elif kernel_id == 1:
                        acc_re[lt] += w_over_r * exp(-param * r)
                    else:
                        acc_re[lt] += w_over_r * cos(param * r)
                        acc_im[lt] += w_over_r * sin(param * r)
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1] * inv_4pi
            pot_im[tc, lt1] = acc_im[lt1] * inv_4pi


@kernel
def unified_direct_p2p_3d_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    param: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 SIMD 3D direct List-1 P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, r2, one))
                    inv_r = where(r2 > eps_r2, inv_4pi, zero) / r
                    if kernel_id == 0:
                        k_re[lt] = inv_r
                    elif kernel_id == 1:
                        k_re[lt] = inv_r * exp(-param * r)
                    else:
                        k_re[lt] = inv_r * cos(param * r)
                        k_im[lt] = inv_r * sin(param * r)
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]
                        if kernel_id == 2:
                            pot_im[tc, r_idx, lt2] += k_im[lt2] * wval[0]


@kernel
def unified_direct_p2p_3d_yukawa_poly_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_r: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 9,
    n_sq: Const[int] = 0,
):
    """Portable 3D Yukawa Chebyshev/Estrin direct List-1 P2P (zero ``exp``)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            acc = scratch((1,), dtype=T_val)
            acc[0] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cx.dom[sc]:
                    dx = tx - cx[sc, ls]
                    dy = ty - cy[sc, ls]
                    dz = tz - cz[sc, ls]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    w_over_r = (
                        where(
                            r2 > eps_r2, where(r2 <= r_max2, cw[sc, ls], zero), zero
                        )
                        / r
                    )
                    tmp = scratch((3,), dtype=T_val)
                    tmp[0] = where(
                        r2 > eps_r2,
                        where(r2 <= r_max2, r * scale_r - one, zero),
                        zero,
                    )
                    tmp[1] = tmp[0] * tmp[0]
                    tmp[2] = _estrin_evenodd_expr(tmp[0], tmp[1], poly_c, deg_p1)
                    for _ in range(n_sq):
                        tmp[2] = tmp[2] * tmp[2]
                    acc[0] += w_over_r * tmp[2]
            pot_re[tc, lt] = acc[0] * inv_4pi


@kernel
def unified_direct_p2p_3d_yukawa_poly_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_r: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    n_sq: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 3D Yukawa Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        acc = scratch((blk,), dtype=T_val)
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
                wr_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                y_buf = scratch((blk,), dtype=T_val)
                for lt in acc.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    wr_buf[lt] = (
                        where(r2 > eps_r2, where(r2 <= r_max2, sval[3], zero), zero)
                        / r
                    )
                    z_buf[lt] = where(
                        r2 > eps_r2,
                        where(r2 <= r_max2, r * scale_r - one, zero),
                        zero,
                    )
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                    y_buf[lt] = _estrin_evenodd_expr(
                        z_buf[lt], z2_buf[lt], poly_c, deg_p1
                    )
                for _ in range(n_sq):
                    for lt_sq in acc.dom:
                        y_buf[lt_sq] = y_buf[lt_sq] * y_buf[lt_sq]
                for lt_a in acc.dom:
                    acc[lt_a] += wr_buf[lt_a] * y_buf[lt_a]
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc[lt1] * inv_4pi


@kernel
def unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_c: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_r: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    n_sq: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 SIMD 3D Yukawa Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                y_buf = scratch((blk,), dtype=T_val)
                k_re = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    wr_buf[lt] = (
                        where(r2 > eps_r2, where(r2 <= r_max2, inv_4pi, zero), zero)
                        / r
                    )
                    z_buf[lt] = where(
                        r2 > eps_r2,
                        where(r2 <= r_max2, r * scale_r - one, zero),
                        zero,
                    )
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                    y_buf[lt] = _estrin_evenodd_expr(
                        z_buf[lt], z2_buf[lt], poly_c, deg_p1
                    )
                for _ in range(n_sq):
                    for lt_sq in k_re.dom:
                        y_buf[lt_sq] = y_buf[lt_sq] * y_buf[lt_sq]
                for lt_k in k_re.dom:
                    k_re[lt_k] = wr_buf[lt_k] * y_buf[lt_k]
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]


@kernel
def unified_direct_p2p_3d_helmholtz_poly_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_cos: Arr[Fin[deg_p1], T_val],
    poly_sin: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_z: T_val,
    param: T_val,
    inv_2pi: T_val,
    cw_c1: T_val,
    cw_c2: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    deg_p1: Const[int] = 7,
    use_range_reduce: Const[int] = 0,
):
    """Portable 3D Helmholtz Chebyshev/Estrin direct P2P (zero ``cos/sin``)."""
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            tx = cx[tc, lt]
            ty = cy[tc, lt]
            tz = cz[tc, lt]
            acc = scratch((2,), dtype=T_val)
            acc[0] = zero
            acc[1] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cx.dom[sc]:
                    dx = tx - cx[sc, ls]
                    dy = ty - cy[sc, ls]
                    dz = tz - cz[sc, ls]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    w_m = where(
                        r2 > eps_r2, where(r2 <= r_max2, cw[sc, ls], zero), zero
                    )
                    tmp = scratch((4,), dtype=T_val)
                    tmp[0] = w_m / r
                    if use_range_reduce == 0:
                        tmp[1] = w_m
                        tmp[2] = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r2 * scale_z - one, zero),
                            zero,
                        )
                    else:
                        u = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r * param, zero),
                            zero,
                        )
                        m_red = rint(u * inv_2pi)
                        t = (u - m_red * cw_c1) - m_red * cw_c2
                        tmp[1] = tmp[0] * t
                        tmp[2] = (t * t) * scale_z - one
                    tmp[3] = tmp[2] * tmp[2]
                    acc[0] += tmp[0] * _estrin_evenodd_expr(
                        tmp[2], tmp[3], poly_cos, deg_p1
                    )
                    acc[1] += tmp[1] * _estrin_evenodd_expr(
                        tmp[2], tmp[3], poly_sin, deg_p1
                    )
            pot_re[tc, lt] = acc[0] * inv_4pi
            pot_im[tc, lt] = acc[1] * inv_4pi


@kernel
def unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_cos: Arr[Fin[deg_p1], T_val],
    poly_sin: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_z: T_val,
    param: T_val,
    inv_2pi: T_val,
    cw_c1: T_val,
    cw_c2: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    use_range_reduce: Const[int] = 0,
):
    """Zero-gather AVX-512 SIMD 3D Helmholtz Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        acc_re = scratch((blk,), dtype=T_val)
        acc_im = scratch((blk,), dtype=T_val)
        for lt0 in acc_re.dom:
            acc_re[lt0] = zero
            acc_im[lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                sval = scratch((4,), dtype=T_val)
                sval[0] = cx[sc, ls]
                sval[1] = cy[sc, ls]
                sval[2] = cz[sc, ls]
                sval[3] = cw[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                wi_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                for lt in acc_re.dom:
                    dx = cx[tc, lt] - sval[0]
                    dy = cy[tc, lt] - sval[1]
                    dz = cz[tc, lt] - sval[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    w_m = where(
                        r2 > eps_r2, where(r2 <= r_max2, sval[3], zero), zero
                    )
                    wr_buf[lt] = w_m / r
                    if use_range_reduce == 0:
                        wi_buf[lt] = w_m
                        z_buf[lt] = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r2 * scale_z - one, zero),
                            zero,
                        )
                    else:
                        u = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r * param, zero),
                            zero,
                        )
                        m_red = rint(u * inv_2pi)
                        t = (u - m_red * cw_c1) - m_red * cw_c2
                        wi_buf[lt] = wr_buf[lt] * t
                        z_buf[lt] = (t * t) * scale_z - one
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                for lt2 in acc_re.dom:
                    acc_re[lt2] += wr_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_cos, deg_p1
                    )
                    acc_im[lt2] += wi_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_sin, deg_p1
                    )
        for lt1 in pot_re.dom[tc]:
            pot_re[tc, lt1] = acc_re[lt1] * inv_4pi
            pot_im[tc, lt1] = acc_im[lt1] * inv_4pi


@kernel
def unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel(
    cx: Arr[Fin[n_chunks], Fin[blk], T_val],
    cy: Arr[Fin[n_chunks], Fin[blk], T_val],
    cz: Arr[Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly_cos: Arr[Fin[deg_p1], T_val],
    poly_sin: Arr[Fin[deg_p1], T_val],
    r_max2: T_val,
    scale_z: T_val,
    param: T_val,
    inv_2pi: T_val,
    cw_c1: T_val,
    cw_c2: T_val,
    inv_4pi: T_val,
    eps_r2: T_val,
    one: T_val,
    zero: T_val,
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 5,
    use_range_reduce: Const[int] = 0,
):
    """Multi-RHS zero-gather AVX-512 3D Helmholtz Chebyshev/Estrin direct P2P."""
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in cx.dom[sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = cx[sc, ls]
                spos[1] = cy[sc, ls]
                spos[2] = cz[sc, ls]
                wr_buf = scratch((blk,), dtype=T_val)
                wi_buf = scratch((blk,), dtype=T_val)
                z_buf = scratch((blk,), dtype=T_val)
                z2_buf = scratch((blk,), dtype=T_val)
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    dx = cx[tc, lt] - spos[0]
                    dy = cy[tc, lt] - spos[1]
                    dz = cz[tc, lt] - spos[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    r = sqrt(where(r2 > eps_r2, where(r2 <= r_max2, r2, one), one))
                    m_eff = where(
                        r2 > eps_r2, where(r2 <= r_max2, inv_4pi, zero), zero
                    )
                    wr_buf[lt] = m_eff / r
                    if use_range_reduce == 0:
                        wi_buf[lt] = m_eff
                        z_buf[lt] = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r2 * scale_z - one, zero),
                            zero,
                        )
                    else:
                        u = where(
                            r2 > eps_r2,
                            where(r2 <= r_max2, r * param, zero),
                            zero,
                        )
                        m_red = rint(u * inv_2pi)
                        t = (u - m_red * cw_c1) - m_red * cw_c2
                        wi_buf[lt] = wr_buf[lt] * t
                        z_buf[lt] = (t * t) * scale_z - one
                    z2_buf[lt] = z_buf[lt] * z_buf[lt]
                for lt2 in k_re.dom:
                    k_re[lt2] = wr_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_cos, deg_p1
                    )
                    k_im[lt2] = wi_buf[lt2] * _estrin_evenodd_expr(
                        z_buf[lt2], z2_buf[lt2], poly_sin, deg_p1
                    )
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt3 in k_re.dom:
                        pot_re[tc, r_idx, lt3] += k_re[lt3] * wval[0]
                        pot_im[tc, r_idx, lt3] += k_im[lt3] * wval[0]
