# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Dim-generic chunked micro-core and direct :math:`3^d`-box List-1 P2P kernels."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, scratch
from loopty.math import cos, exp, log, rint, sin, sqrt, where

from volumential.fmm.unified_boxcode.kernels._common import (
    T_val,
    blk,
    cnbr,
    deg_p1,
    n_chunks,
    n_rhs,
)


def _horner_row(u: Any, poly: Any, row: int, deg_p1: int) -> Any:
    """Unrolled Horner evaluation of ``poly[row, :]`` at ``u``."""
    val = poly[row, deg_p1 - 1]
    for d in range(deg_p1 - 2, -1, -1):
        val = val * u + poly[row, d]
    return val


def _estrin_row(z: Any, z2: Any, poly: Any, row: int, deg_p1: int) -> Any:
    """Unrolled Estrin even/odd evaluation of ``poly[row, :]`` at ``(z, z^2)``."""
    if deg_p1 <= 1:
        return poly[row, 0]
    if deg_p1 == 2:
        return poly[row, 0] + z * poly[row, 1]
    last_e = deg_p1 - 1 if (deg_p1 - 1) % 2 == 0 else deg_p1 - 2
    ve = poly[row, last_e]
    for d in range(last_e - 2, -1, -2):
        ve = ve * z2 + poly[row, d]
    last_o = deg_p1 - 1 if (deg_p1 - 1) % 2 == 1 else deg_p1 - 2
    vo = poly[row, last_o]
    for d in range(last_o - 2, 0, -2):
        vo = vo * z2 + poly[row, d]
    return ve + z * vo


def _r2_nd(
    pts: Any, tc: Any, lt: Any, sx0: Any, sx1: Any, sx2: Any, dim: int
) -> Any:
    """Squared d-dimensional distance from target ``(tc, lt)`` to source."""
    d0 = pts[0, tc, lt] - sx0
    acc = d0 * d0
    if dim >= 2:
        d1 = pts[1, tc, lt] - sx1
        acc = acc + d1 * d1
    if dim >= 3:
        d2 = pts[2, tc, lt] - sx2
        acc = acc + d2 * d2
    return acc


def _micro_pair_val(
    r2_expr: Any, poly: Any, params: Any, dim: int, deg_p1: int
) -> Any:
    """Evaluate dim-generic short-range Horner kernel ``K_short(r)``.

    ``params`` layout: ``[r_cut2, inv_scale, pre_scale, eps_r2, one, zero]``.
    """
    r_cut2, inv_sc, pre_sc = params[0], params[1], params[2]
    eps_r2, one, zero = params[3], params[4], params[5]
    t0 = scratch((1,), dtype=T_val)
    t0[0] = r2_expr
    in_ball = (t0[0] > eps_r2) & (t0[0] < r_cut2)
    t1 = scratch((1,), dtype=T_val)
    if dim == 2:
        t1[0] = where(in_ball, t0[0] * inv_sc, one)
        val = pre_sc * log(t1[0]) * _horner_row(t1[0], poly, 0, deg_p1) + (
            _horner_row(t1[0], poly, 1, deg_p1)
        )
        return where(in_ball, val, zero)
    t1[0] = sqrt(where(in_ball, t0[0], one))
    t2 = scratch((1,), dtype=T_val)
    t2[0] = where(t0[0] < r_cut2, t1[0] * inv_sc, one)
    hval = _horner_row(t2[0], poly, 0, deg_p1)
    if dim == 1:
        return where(in_ball, hval, zero)
    return where(in_ball, pre_sc * hval, zero) / t1[0]


def _direct_pair_vals(
    r2_expr: Any,
    poly: Any,
    params: Any,
    dim: int,
    kernel_id: int,
    deg_p1: int,
    n_sq: int,
    use_range_reduce: int,
    use_poly: int,
) -> tuple[Any, Any]:
    """Evaluate dim/kernel-generic direct P2P pair ``(k_re, k_im)``.

    ``params`` layout:
    ``[param, inv_2p_or_inv_rmax2, r_max2, scale_z_or_quarter, inv_2pi,
    cw_c1, cw_c2, pre_scale, eps_r2, one, zero]``.
    """
    param, p1, r_max2, p3 = params[0], params[1], params[2], params[3]
    inv_2pi, cw_c1, cw_c2 = params[4], params[5], params[6]
    pre_sc, eps_r2, one, zero = params[7], params[8], params[9], params[10]
    t0 = scratch((1,), dtype=T_val)
    t0[0] = r2_expr

    if dim == 1:
        nz = t0[0] > eps_r2
        t1 = scratch((1,), dtype=T_val)
        t1[0] = sqrt(where(nz, t0[0], one))
        m_eff = where(nz, one, zero)
        if kernel_id == 0:
            return m_eff * pre_sc * t1[0], zero
        if kernel_id == 1:
            return m_eff * p1 * exp(-param * t1[0]), zero
        t2 = scratch((1,), dtype=T_val)
        t2[0] = param * t1[0]
        return m_eff * (-p1) * sin(t2[0]), m_eff * p1 * cos(t2[0])

    if dim == 2:
        if kernel_id == 0:
            nz = t0[0] > eps_r2
            return where(nz, pre_sc, zero) * log(where(nz, t0[0], one)), zero
        t1 = scratch((1,), dtype=T_val)
        t1[0] = t0[0] * p1
        valid = (t0[0] > eps_r2) & (t1[0] <= one)
        t2 = scratch((1,), dtype=T_val)
        t2[0] = where(valid, t1[0], one)
        t3 = scratch((1,), dtype=T_val)
        t3[0] = _horner_row(t2[0], poly, 0, deg_p1)
        v_reg = _horner_row(t2[0], poly, 1, deg_p1)
        kre = where(valid, pre_sc * log(t2[0]) * t3[0] + v_reg, zero)
        kim = where(valid, p3 * t3[0], zero) if kernel_id == 2 else zero
        return kre, kim

    if use_poly == 1 and kernel_id == 1:
        valid = (t0[0] > eps_r2) & (t0[0] <= r_max2)
        t1 = scratch((1,), dtype=T_val)
        t2 = scratch((1,), dtype=T_val)
        t3 = scratch((1,), dtype=T_val)
        t4 = scratch((1,), dtype=T_val)
        t1[0] = sqrt(where(valid, t0[0], one))
        t2[0] = where(valid, t1[0] * p3 - one, zero)
        t3[0] = t2[0] * t2[0]
        t4[0] = _estrin_row(t2[0], t3[0], poly, 0, deg_p1)
        for _ in range(n_sq):
            t4[0] = t4[0] * t4[0]
        return (where(valid, pre_sc, zero) / t1[0]) * t4[0], zero

    if use_poly == 1 and kernel_id == 2:
        valid = (t0[0] > eps_r2) & (t0[0] <= r_max2)
        t1 = scratch((1,), dtype=T_val)
        t2 = scratch((1,), dtype=T_val)
        t3 = scratch((1,), dtype=T_val)
        t4 = scratch((1,), dtype=T_val)
        t5 = scratch((1,), dtype=T_val)
        t1[0] = sqrt(where(valid, t0[0], one))
        m_eff = where(valid, pre_sc, zero)
        t4[0] = m_eff / t1[0]
        if use_range_reduce == 0:
            t5[0] = m_eff
            t2[0] = where(valid, t0[0] * p3 - one, zero)
        else:
            u = where(valid, t1[0] * param, zero)
            m_red = rint(u * inv_2pi)
            t3[0] = (u - m_red * cw_c1) - m_red * cw_c2
            t5[0] = t4[0] * t3[0]
            t2[0] = (t3[0] * t3[0]) * p3 - one
        t3[0] = t2[0] * t2[0]
        return (
            t4[0] * _estrin_row(t2[0], t3[0], poly, 0, deg_p1),
            t5[0] * _estrin_row(t2[0], t3[0], poly, 1, deg_p1),
        )

    nz = t0[0] > eps_r2
    t1 = scratch((1,), dtype=T_val)
    t2 = scratch((1,), dtype=T_val)
    t1[0] = sqrt(where(nz, t0[0], one))
    t2[0] = where(nz, pre_sc, zero) / t1[0]
    if kernel_id == 0:
        return t2[0], zero
    if kernel_id == 1:
        return t2[0] * exp(-param * t1[0]), zero
    t3 = scratch((1,), dtype=T_val)
    t3[0] = param * t1[0]
    return t2[0] * cos(t3[0]), t2[0] * sin(t3[0])


@kernel
def unified_microcore_short_kernel(
    pts: Arr[Fin[3], Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly: Arr[Fin[2], Fin[deg_p1], T_val],
    params: Arr[Fin[6], T_val],
    pot_io: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    dim: Const[int] = 3,
    deg_p1: Const[int] = 4,
):
    """Portable 1D/2D/3D contiguous-chunk short-range Horner P2P (GPU/OpenCL)."""
    for tc in pot_io.dom:
        for lt in pot_io.dom[tc]:
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cw.dom[sc]:
                    r2 = _r2_nd(
                        pts,
                        tc,
                        lt,
                        pts[0, sc, ls],
                        pts[1, sc, ls],
                        pts[2, sc, ls],
                        dim,
                    )
                    pot_io[tc, lt] += cw[sc, ls] * _micro_pair_val(
                        r2, poly, params, dim, deg_p1
                    )


@kernel
def unified_microcore_short_c_kernel(
    pts: Arr[Fin[3], Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly: Arr[Fin[2], Fin[deg_p1], T_val],
    params: Arr[Fin[6], T_val],
    pot_io: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    dim: Const[int] = 3,
    blk: Const[int] = 4,
    deg_p1: Const[int] = 4,
):
    """Unified single/multi-RHS AVX-512 SIMD 1D/2D/3D short-range Horner P2P."""
    for tc in pot_io.dom:
        pbuf = scratch((2, deg_p1), dtype=T_val)
        for d0 in pbuf.dom[0]:
            pbuf[0, d0] = poly[0, d0]
            if dim == 2:
                pbuf[1, d0] = poly[1, d0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in pts.dom[0, sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = pts[0, sc, ls]
                if dim >= 2:
                    spos[1] = pts[1, sc, ls]
                if dim >= 3:
                    spos[2] = pts[2, sc, ls]
                k_buf = scratch((blk,), dtype=T_val)
                for lt in k_buf.dom:
                    r2 = _r2_nd(pts, tc, lt, spos[0], spos[1], spos[2], dim)
                    k_buf[lt] = _micro_pair_val(r2, pbuf, params, dim, deg_p1)
                for r_idx in pot_io.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_buf.dom:
                        pot_io[tc, r_idx, lt2] += k_buf[lt2] * wval[0]


@kernel
def unified_direct_p2p_kernel(
    pts: Arr[Fin[3], Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly: Arr[Fin[2], Fin[deg_p1], T_val],
    params: Arr[Fin[11], T_val],
    pot_re: Arr[Fin[n_chunks], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[blk], T_val],
    *,
    dim: Const[int] = 3,
    kernel_id: Const[int] = 0,
    deg_p1: Const[int] = 4,
    n_sq: Const[int] = 0,
    use_range_reduce: Const[int] = 0,
    use_poly: Const[int] = 0,
):
    """Portable 1D/2D/3D contiguous-chunk direct List-1 P2P (GPU/OpenCL)."""
    zero = params[10] + params[10] * poly[0, 0]
    for tc in pot_re.dom:
        for lt in pot_re.dom[tc]:
            pot_re[tc, lt] = zero
            pot_im[tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cw.dom[sc]:
                    r2 = _r2_nd(
                        pts,
                        tc,
                        lt,
                        pts[0, sc, ls],
                        pts[1, sc, ls],
                        pts[2, sc, ls],
                        dim,
                    )
                    kre, kim = _direct_pair_vals(
                        r2,
                        poly,
                        params,
                        dim,
                        kernel_id,
                        deg_p1,
                        n_sq,
                        use_range_reduce,
                        use_poly,
                    )
                    sw = cw[sc, ls]
                    pot_re[tc, lt] += sw * kre
                    if kernel_id == 2:
                        pot_im[tc, lt] += sw * kim


@kernel
def unified_direct_p2p_c_kernel(
    pts: Arr[Fin[3], Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    poly: Arr[Fin[2], Fin[deg_p1], T_val],
    params: Arr[Fin[11], T_val],
    pot_re: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    pot_im: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    *,
    dim: Const[int] = 3,
    blk: Const[int] = 4,
    kernel_id: Const[int] = 0,
    deg_p1: Const[int] = 4,
    n_sq: Const[int] = 0,
    use_range_reduce: Const[int] = 0,
    use_poly: Const[int] = 0,
):
    """Unified single/multi-RHS AVX-512 SIMD 1D/2D/3D direct List-1 P2P."""
    zero = params[10] + params[10] * poly[0, 0]
    for tc in pot_re.dom:
        for r0 in pot_re.dom[tc]:
            for lt0 in pot_re.dom[tc, r0]:
                pot_re[tc, r0, lt0] = zero
                pot_im[tc, r0, lt0] = zero
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in pts.dom[0, sc]:
                spos = scratch((3,), dtype=T_val)
                spos[0] = pts[0, sc, ls]
                if dim >= 2:
                    spos[1] = pts[1, sc, ls]
                if dim >= 3:
                    spos[2] = pts[2, sc, ls]
                k_re = scratch((blk,), dtype=T_val)
                k_im = scratch((blk,), dtype=T_val)
                for lt in k_re.dom:
                    r2 = _r2_nd(pts, tc, lt, spos[0], spos[1], spos[2], dim)
                    kre, kim = _direct_pair_vals(
                        r2,
                        poly,
                        params,
                        dim,
                        kernel_id,
                        deg_p1,
                        n_sq,
                        use_range_reduce,
                        use_poly,
                    )
                    k_re[lt] = kre
                    if kernel_id == 2:
                        k_im[lt] = kim
                for r_idx in pot_re.dom[tc]:
                    wval = scratch((1,), dtype=T_val)
                    wval[0] = cw[sc, r_idx, ls]
                    for lt2 in k_re.dom:
                        pot_re[tc, r_idx, lt2] += k_re[lt2] * wval[0]
                        if kernel_id == 2:
                            pot_im[tc, r_idx, lt2] += k_im[lt2] * wval[0]


# Backward-compatible specialized kernel aliases (24 exports -> 4 generic @kernels)
unified_microcore_short_1d_kernel = unified_microcore_short_kernel.specialize(dim=1)
unified_microcore_short_2d_kernel = unified_microcore_short_kernel.specialize(dim=2)
unified_microcore_short_3d_kernel = unified_microcore_short_kernel.specialize(dim=3)
unified_microcore_short_1d_simd_c_kernel = (
    unified_microcore_short_c_kernel.specialize(dim=1)
)
unified_microcore_short_2d_mrhs_c_kernel = (
    unified_microcore_short_c_kernel.specialize(dim=2)
)
unified_microcore_short_2d_simd_c_kernel = unified_microcore_short_2d_mrhs_c_kernel
unified_microcore_short_3d_mrhs_c_kernel = (
    unified_microcore_short_c_kernel.specialize(dim=3)
)
unified_microcore_short_3d_simd_c_kernel = unified_microcore_short_3d_mrhs_c_kernel

unified_direct_p2p_1d_kernel = unified_direct_p2p_kernel.specialize(dim=1)
unified_direct_p2p_1d_simd_c_kernel = unified_direct_p2p_c_kernel.specialize(dim=1)
unified_direct_p2p_2d_laplace_kernel = unified_direct_p2p_kernel.specialize(
    dim=2, kernel_id=0
)
unified_direct_p2p_2d_laplace_simd_c_kernel = unified_direct_p2p_c_kernel.specialize(
    dim=2, kernel_id=0
)
unified_direct_p2p_2d_poly_kernel = unified_direct_p2p_kernel.specialize(
    dim=2, kernel_id=1
)
unified_direct_p2p_2d_poly_mrhs_c_kernel = unified_direct_p2p_c_kernel.specialize(
    dim=2, kernel_id=1
)
unified_direct_p2p_2d_poly_simd_c_kernel = unified_direct_p2p_2d_poly_mrhs_c_kernel
unified_direct_p2p_3d_kernel = unified_direct_p2p_kernel.specialize(
    dim=3, use_poly=0
)
unified_direct_p2p_3d_mrhs_c_kernel = unified_direct_p2p_c_kernel.specialize(
    dim=3, use_poly=0
)
unified_direct_p2p_3d_simd_c_kernel = unified_direct_p2p_3d_mrhs_c_kernel
unified_direct_p2p_3d_yukawa_poly_kernel = unified_direct_p2p_kernel.specialize(
    dim=3, kernel_id=1, use_poly=1
)
unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel = (
    unified_direct_p2p_c_kernel.specialize(dim=3, kernel_id=1, use_poly=1)
)
unified_direct_p2p_3d_yukawa_poly_simd_c_kernel = (
    unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel
)
unified_direct_p2p_3d_helmholtz_poly_kernel = unified_direct_p2p_kernel.specialize(
    dim=3, kernel_id=2, use_poly=1
)
unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel = (
    unified_direct_p2p_c_kernel.specialize(dim=3, kernel_id=2, use_poly=1)
)
unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel = (
    unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel
)
