# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and AOT bundle builders for ``adaptive_native_fmm``.

Provides precision-generic (``DType``), multi-target (Native-C, OpenCL,
WebAssembly) Loopty ``@kernel`` definitions, checked :class:`~loopty.Schedule`
builders, dense AOT bundle builders for :mod:`volumential._native`, and
explicit :class:`~loopty.backends.aot.AOTExternalCModule` helpers for the
non-polyhedral dynamic-arena adaptive tree builder and 2D cylindrical
Bessel/Hankel special-function evaluators.

Kernel families
---------------
1. **Direct & List-1 P2P** (2D/3D Laplace and 3D Yukawa; charges, dipoles,
   ``pg in {1, 2}``),
2. **3D Far-Field** (Cartesian Schmidt solid-harmonic ``P2M``, Walsh--Hadamard
   8-child ``M2M``/``L2L``, 6-cone diagonal plane-wave ``M2L`` with Wigner
   axis rotations, exact List-3 ``M2P``, List-4 ``P2L``, and ``L2P``), and
3. **2D Far-Field** (scaled complex Cauchy ``P2M``/``M2M``/``M2L``/List-3/
   List-4/``L2L``/``L2P`` for Laplace, and batched Graf ``M2M``/``L2L``/``M2L``
   for 2D Yukawa & Helmholtz).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import cast, exp, fmax, log, sinh, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


#: Fixed SIMD tile width for adaptive List-1/3/4 tiled P2P kernels.
P2P_TILE_WIDTH: int = 16

#: Degree-10 Taylor coefficients for scaling-and-squaring ``exp(y)``
#: on ``|y| <= 0.125``.
_EXP_HORNER_C10: tuple[float, ...] = (
    1.0 / 3628800.0,
    1.0 / 362880.0,
    1.0 / 40320.0,
    1.0 / 5040.0,
    1.0 / 720.0,
    1.0 / 120.0,
    1.0 / 24.0,
    1.0 / 6.0,
    0.5,
    1.0,
    1.0,
)

# Symbolic dimensions shared across adaptive FMM @kernel definitions.
(
    _n_src_af,
    _n_tgt_af,
    _n_stiles_af,
    _n_ttiles_af,
    _n_leaves_af,
    _n_boxes_af,
    _n_act_af,
    _n_act_s_af,
    _n_act_t_af,
    _n_ord_af,
    _n_ord1_af,
    _n_sh_af,
    _n_bw_af,
    _n_ch_af,
    _n_ch_re_af,
    _n_ch_im_af,
    _n_lam_af,
    _n_ke_af,
    _n_ko_af,
    _n_exp_af,
    _n_cpos_af,
    _n_cneg_af,
    _n_mil_af,
    _n_bn_af,
    _n_m2d_af,
) = dims(
    "n_src_af n_tgt_af n_stiles_af n_ttiles_af n_leaves_af n_boxes_af "
    "n_act_af n_act_s_af n_act_t_af n_ord_af n_ord1_af n_sh_af n_bw_af "
    "n_ch_af n_ch_re_af n_ch_im_af n_lam_af n_ke_af n_ko_af n_exp_af "
    "n_cpos_af n_cneg_af n_mil_af n_bn_af n_m2d_af"
)

_tile_nbrs_af = Ragged("tile_nbrs_af")
_leaf_pts_af = Ragged("leaf_pts_af")
_l2_nbrs_af = Ragged("l2_nbrs_af")
_l3_boxes_af = Ragged("l3_boxes_af")
_l4_tiles_af = Ragged("l4_tiles_af")
_cone_pos_af = Ragged("cone_pos_af")
_cone_neg_af = Ragged("cone_neg_af")
_ring_modes_af = Ragged("ring_modes_af")
_T_af = DType("T_af")


# ---------------------------------------------------------------------------
# 1. Shared Inline Math Helpers (100% Affine, Precision-Generic)
# ---------------------------------------------------------------------------


def _horner_exp10(yv: Any) -> Any:
    """Evaluate degree-10 Taylor polynomial of ``exp(yv)`` via Horner's rule."""
    p = _EXP_HORNER_C10[0] * yv + _EXP_HORNER_C10[1]
    for c_val in _EXP_HORNER_C10[2:]:
        p = p * yv + c_val
    return p


def _fast_inv_sqrt_expr(r2_v: Any, *, is_f64: bool) -> Any:
    """Emit branchless ``1 / sqrt(r2)`` (0 at ``r2 == 0``), exact to 53 bits."""
    r2s = let(where(r2_v > 0.0, r2_v, 1.0))
    if not is_f64:
        return where(r2_v > 0.0, 1.0, 0.0) / sqrt(r2s)
    y0 = let(cast(np.float32(1.0) / sqrt(cast(r2s, np.float32)), np.float64))
    y1 = let(y0 * (1.5 - 0.5 * r2s * (y0 * y0)))
    y2 = let(y1 * (1.5 - 0.5 * r2s * (y1 * y1)))
    return where(r2_v > 0.0, 1.0, 0.0) * y2


def _emit_reduced_bessel_i_3d_cf(
    z_val: Any,
    miller_c: Any,
    ratio: Any,
    fn: Any,
    ord_out_dom: Any,
    mil_dom: Any,
) -> None:
    """Compute overflow-free reduced spherical Bessel ``f_n(z)`` via ratio CF."""
    z2 = let(z_val * z_val)
    n_mil = _n_mil_af
    ratio[n_mil] = 0.0
    for step in mil_dom:
        k = let(n_mil - 1 - step)
        ratio[k] = 1.0 / (1.0 + (miller_c[k] * z2) * ratio[k + 1])
    f0 = let(
        where(
            z_val < 1.0e-3,
            1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)),
            sinh(z_val) / where(z_val >= 1.0e-3, z_val, 1.0),
        )
    )
    fn[0] = f0
    for n_idx in ord_out_dom:
        fn[n_idx + 1] = fn[n_idx] * ratio[n_idx]


def _emit_reduced_bessel_k_3d(
    z_val: Any,
    k_coef: Any,
    gn: Any,
    ord_dom: Any,
) -> None:
    """Compute reduced spherical Bessel ``g_n(z)`` for ``n = 0 .. p + 1``."""
    ez = let(exp(-z_val))
    z2 = let(z_val * z_val)
    gn[0] = ez
    gn[1] = ez * (1.0 + z_val)
    for n_idx in ord_dom:
        gn[n_idx + 2] = gn[n_idx + 1] + (k_coef[n_idx] * z2) * gn[n_idx]


def _emit_eval_sh_2d_to_flat(
    xh: Any,
    yh: Any,
    zh: Any,
    a_mat: Any,
    b_mat: Any,
    sec_c: Any,
    sh_cos_idx: Any,
    sh_sin_idx: Any,
    cm: Any,
    sm: Any,
    c_n: Any,
    s_n: Any,
    hc: Any,
    hs: Any,
    h_buf: Any,
    p_dom: Any,
    ord_dom: Any,
) -> None:
    """Evaluate Schmidt solid harmonics via direct affine 2D scratch then pack."""
    sqrt2 = 1.41421356237309504880
    r2 = let(xh * xh + yh * yh + zh * zh)
    cm[0] = 1.0
    sm[0] = 0.0
    for m_idx in ord_dom:
        sc = let(sec_c[m_idx])
        cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
        sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])
    c_n[0] = 0.0
    s_n[0] = 0.0
    for m in p_dom:
        c_n[m + 1] = cm[m]
        s_n[m + 1] = sm[m]
        hc[m, m] = cm[m]
        hs[m, m] = sm[m]
        for n in p_dom:
            if n > m:
                an_z = let(a_mat[n, m] * zh)
                bn_r2 = let(b_mat[n, m] * r2)
                c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                hc[n, m] = c_n[n + 1]
                hs[n, m] = s_n[n + 1]
    for n1 in p_dom:
        h_buf[sh_cos_idx[n1, 0]] = hc[n1, 0]
        for m1_idx in ord_dom:
            if m1_idx + 1 <= n1:
                h_buf[sh_cos_idx[n1, m1_idx + 1]] = sqrt2 * hc[n1, m1_idx + 1]
                h_buf[sh_sin_idx[n1, m1_idx + 1]] = sqrt2 * hs[n1, m1_idx + 1]


# ---------------------------------------------------------------------------
# 2. Dense Direct P2P Kernels (2D/3D, AOT-Eligible for Native & Wasm)
# ---------------------------------------------------------------------------


@kernel
def direct_p2p_3d_kernel(
    sx: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Dense 3D Laplace/Yukawa direct summation (charges/dipoles, pot+grad)."""
    for i in pot.dom:
        xi = let(tx[i])
        yi = let(ty[i])
        zi = let(tz[i])
        acc = scratch((Fin[4],), dtype=_T_af)
        tmp = scratch((Fin[5],), dtype=_T_af)
        acc[0] = 0.0
        acc[1] = 0.0
        acc[2] = 0.0
        acc[3] = 0.0
        for j in sx.dom:
            dx = let(xi - sx[j])
            dy = let(yi - sy[j])
            dz = let(zi - sz[j])
            r2 = let(dx * dx + dy * dy + dz * dz)
            r2s = let(where(r2 > 0.0, r2, 1.0))
            r = let(sqrt(r2s))
            tmp[3] = where(r2 > 0.0, 1.0, 0.0) / r
            inv_r = let(tmp[3])
            inv_r2 = let(inv_r * inv_r)
            inv_r3 = let(inv_r2 * inv_r)
            if not is_yukawa:
                tmp[0] = inv_r
                tmp[1] = inv_r3
                tmp[2] = 3.0 * inv_r3 * inv_r2
            else:
                tmp[4] = kappa * r
                em = let(exp(-tmp[4]))
                tmp[0] = em * inv_r
                tmp[1] = (1.0 + tmp[4]) * em * inv_r3
                tmp[2] = (
                    (3.0 + 3.0 * tmp[4] + tmp[4] * tmp[4]) * em * inv_r3 * inv_r2
                )
            qj = let(w_chg * q[j])
            dpx = let(w_dip * dx_d[j])
            dpy = let(w_dip * dy_d[j])
            dpz = let(w_dip * dz_d[j])
            ddotr = let(dpx * dx + dpy * dy + dpz * dz)
            g0 = let(tmp[0])
            f1 = let(tmp[1])
            f2 = let(tmp[2])
            acc[0] += qj * g0 + ddotr * f1
            qf = let(-qj * f1)
            c2 = let(ddotr * f2)
            acc[1] += qf * dx + f1 * dpx - c2 * dx
            acc[2] += qf * dy + f1 * dpy - c2 * dy
            acc[3] += qf * dz + f1 * dpz - c2 * dz
        pot[i] += scale * acc[0]
        gx[i] += scale * acc[1]
        gy[i] += scale * acc[2]
        gz[i] += scale * acc[3]


@kernel
def direct_p2p_2d_laplace_kernel(
    sx: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_src_af], _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_tgt_af], _T_af],  # pyright: ignore
):
    """Dense 2D Laplace direct summation (charges/dipoles, pot+grad)."""
    for i in pot.dom:
        xi = let(tx[i])
        yi = let(ty[i])
        acc = scratch((Fin[3],), dtype=_T_af)
        tmp = scratch((Fin[2],), dtype=_T_af)
        acc[0] = 0.0
        acc[1] = 0.0
        acc[2] = 0.0
        for j in sx.dom:
            dx = let(xi - sx[j])
            dy = let(yi - sy[j])
            r2 = let(dx * dx + dy * dy)
            tmp[0] = where(r2 > 0.0, r2, 1.0)
            tmp[1] = where(r2 > 0.0, 1.0, 0.0) / tmp[0]
            inv_r2 = let(tmp[1])
            qj = let(w_chg * q[j])
            dpx = let(w_dip * dx_d[j])
            dpy = let(w_dip * dy_d[j])
            ddotr = let(dpx * dx + dpy * dy)
            acc[0] += qj * (0.5 * log(tmp[0])) - ddotr * inv_r2
            qf = let(qj * inv_r2)
            c2 = let(2.0 * ddotr * inv_r2 * inv_r2)
            acc[1] += qf * dx - dpx * inv_r2 + c2 * dx
            acc[2] += qf * dy - dpy * inv_r2 + c2 * dy
        pot[i] += scale * acc[0]
        gx[i] += scale * acc[1]
        gy[i] += scale * acc[2]


# ---------------------------------------------------------------------------
# 3. Tiled Register-Blocked List-1 P2P Kernels (1-Level Ragged, 16x16 SIMD)
# ---------------------------------------------------------------------------


@kernel
def list1_p2p_3d_laplace_chg_pg2_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_af], _tile_nbrs_af, Fin[_n_stiles_af]],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    *,
    is_f64: Const[bool] = True,  # pyright: ignore
):
    """Fast 16x16 SIMD List-1 P2P for 3D Laplace charge potential + gradient."""
    for ta in pot.dom:
        ap = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ax_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ay_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        az_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tx_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ty_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tz_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ir_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            ap[i0] = 0.0
            ax_g[i0] = 0.0
            ay_g[i0] = 0.0
            az_g[i0] = 0.0
            tx_l[i0] = tx[ta, i0]
            ty_l[i0] = ty[ta, i0]
            tz_l[i0] = tz[ta, i0]
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(sx[tb, j])
                yj = let(sy[tb, j])
                zj = let(sz[tb, j])
                qj = let(q[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx_l[i] - xj)
                    dy = let(ty_l[i] - yj)
                    dz = let(tz_l[i] - zj)
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    ir_b[i] = _fast_inv_sqrt_expr(r2, is_f64=is_f64)
                    inv_r = let(ir_b[i])
                    ap[i] += qj * inv_r
                    qf = let(-qj * inv_r * inv_r * inv_r)
                    ax_g[i] += qf * dx
                    ay_g[i] += qf * dy
                    az_g[i] += qf * dz
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            pot[ta, i1] += scale * ap[i1]
            gx[ta, i1] += scale * ax_g[i1]
            gy[ta, i1] += scale * ay_g[i1]
            gz[ta, i1] += scale * az_g[i1]


@kernel
def list1_p2p_3d_laplace_full_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_af], _tile_nbrs_af, Fin[_n_stiles_af]],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    *,
    is_f64: Const[bool] = True,  # pyright: ignore
):
    """Tiled 16x16 SIMD List-1 P2P for 3D Laplace (charges + dipoles, pot+grad)."""
    for ta in pot.dom:
        ap = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ax_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ay_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        az_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tx_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ty_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tz_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ir_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            ap[i0] = 0.0
            ax_g[i0] = 0.0
            ay_g[i0] = 0.0
            az_g[i0] = 0.0
            tx_l[i0] = tx[ta, i0]
            ty_l[i0] = ty[ta, i0]
            tz_l[i0] = tz[ta, i0]
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(sx[tb, j])
                yj = let(sy[tb, j])
                zj = let(sz[tb, j])
                qj = let(w_chg * q[tb, j])
                dpx = let(w_dip * dx_d[tb, j])
                dpy = let(w_dip * dy_d[tb, j])
                dpz = let(w_dip * dz_d[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx_l[i] - xj)
                    dy = let(ty_l[i] - yj)
                    dz = let(tz_l[i] - zj)
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    ir_b[i] = _fast_inv_sqrt_expr(r2, is_f64=is_f64)
                    inv_r = let(ir_b[i])
                    inv_r2 = let(inv_r * inv_r)
                    inv_r3 = let(inv_r2 * inv_r)
                    ddotr = let(dpx * dx + dpy * dy + dpz * dz)
                    ap[i] += qj * inv_r + ddotr * inv_r3
                    qf = let(-qj * inv_r3)
                    c2 = let(3.0 * ddotr * inv_r3 * inv_r2)
                    ax_g[i] += qf * dx + inv_r3 * dpx - c2 * dx
                    ay_g[i] += qf * dy + inv_r3 * dpy - c2 * dy
                    az_g[i] += qf * dz + inv_r3 * dpz - c2 * dz
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            pot[ta, i1] += scale * ap[i1]
            gx[ta, i1] += scale * ax_g[i1]
            gy[ta, i1] += scale * ay_g[i1]
            gz[ta, i1] += scale * az_g[i1]


@kernel
def list1_p2p_3d_yukawa_ss_chg_pg2_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_af], _tile_nbrs_af, Fin[_n_stiles_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    neg_kappa_scaled: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    *,
    n_sq: Const[int] = 6,  # pyright: ignore
):
    """Fast 16x16 SIMD List-1 P2P for 3D Yukawa charge potential + gradient."""
    for ta in pot.dom:
        ap = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ax_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ay_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        az_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tx_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ty_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tz_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ir_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        kr_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        em_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            ap[i0] = 0.0
            ax_g[i0] = 0.0
            ay_g[i0] = 0.0
            az_g[i0] = 0.0
            tx_l[i0] = tx[ta, i0]
            ty_l[i0] = ty[ta, i0]
            tz_l[i0] = tz[ta, i0]
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(sx[tb, j])
                yj = let(sy[tb, j])
                zj = let(sz[tb, j])
                qj = let(q[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx_l[i] - xj)
                    dy = let(ty_l[i] - yj)
                    dz = let(tz_l[i] - zj)
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / r
                    kr_b[i] = kappa * r
                    em_b[i] = _horner_exp10(neg_kappa_scaled * r)
                for _s in Fin.loop(n_sq):
                    for i2 in Fin.loop(P2P_TILE_WIDTH):
                        em_b[i2] = em_b[i2] * em_b[i2]
                for i3 in Fin.loop(P2P_TILE_WIDTH):
                    inv_r = let(ir_b[i3])
                    inv_r2 = let(inv_r * inv_r)
                    inv_r3 = let(inv_r2 * inv_r)
                    em = let(em_b[i3])
                    ap[i3] += qj * (em * inv_r)
                    qf = let(-qj * (1.0 + kr_b[i3]) * em * inv_r3)
                    ax_g[i3] += qf * (tx_l[i3] - xj)
                    ay_g[i3] += qf * (ty_l[i3] - yj)
                    az_g[i3] += qf * (tz_l[i3] - zj)
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            pot[ta, i1] += scale * ap[i1]
            gx[ta, i1] += scale * ax_g[i1]
            gy[ta, i1] += scale * ay_g[i1]
            gz[ta, i1] += scale * az_g[i1]


@kernel
def list1_p2p_3d_yukawa_ss_full_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_af], _tile_nbrs_af, Fin[_n_stiles_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    neg_kappa_scaled: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    *,
    n_sq: Const[int] = 6,  # pyright: ignore
):
    """Tiled 16x16 SIMD List-1 P2P for 3D Yukawa (charges + dipoles, pot+grad)."""
    for ta in pot.dom:
        ap = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ax_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ay_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        az_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tx_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ty_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tz_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ir_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        kr_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        em_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            ap[i0] = 0.0
            ax_g[i0] = 0.0
            ay_g[i0] = 0.0
            az_g[i0] = 0.0
            tx_l[i0] = tx[ta, i0]
            ty_l[i0] = ty[ta, i0]
            tz_l[i0] = tz[ta, i0]
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(sx[tb, j])
                yj = let(sy[tb, j])
                zj = let(sz[tb, j])
                qj = let(w_chg * q[tb, j])
                dpx = let(w_dip * dx_d[tb, j])
                dpy = let(w_dip * dy_d[tb, j])
                dpz = let(w_dip * dz_d[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx_l[i] - xj)
                    dy = let(ty_l[i] - yj)
                    dz = let(tz_l[i] - zj)
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / r
                    kr_b[i] = kappa * r
                    em_b[i] = _horner_exp10(neg_kappa_scaled * r)
                for _s in Fin.loop(n_sq):
                    for i2 in Fin.loop(P2P_TILE_WIDTH):
                        em_b[i2] = em_b[i2] * em_b[i2]
                for i3 in Fin.loop(P2P_TILE_WIDTH):
                    inv_r = let(ir_b[i3])
                    inv_r2 = let(inv_r * inv_r)
                    inv_r3 = let(inv_r2 * inv_r)
                    kr = let(kr_b[i3])
                    em = let(em_b[i3])
                    g0 = let(em * inv_r)
                    f1 = let((1.0 + kr) * em * inv_r3)
                    f2 = let((3.0 + 3.0 * kr + kr * kr) * em * inv_r3 * inv_r2)
                    dx = let(tx_l[i3] - xj)
                    dy = let(ty_l[i3] - yj)
                    dz = let(tz_l[i3] - zj)
                    ddotr = let(dpx * dx + dpy * dy + dpz * dz)
                    ap[i3] += qj * g0 + ddotr * f1
                    qf = let(-qj * f1)
                    c2 = let(ddotr * f2)
                    ax_g[i3] += qf * dx + f1 * dpx - c2 * dx
                    ay_g[i3] += qf * dy + f1 * dpy - c2 * dy
                    az_g[i3] += qf * dz + f1 * dpz - c2 * dz
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            pot[ta, i1] += scale * ap[i1]
            gx[ta, i1] += scale * ax_g[i1]
            gy[ta, i1] += scale * ay_g[i1]
            gz[ta, i1] += scale * az_g[i1]


@kernel
def list1_p2p_3d_yukawa_exact_full_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_ttiles_af], _tile_nbrs_af, Fin[_n_stiles_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
):
    """Tiled 16x16 List-1 P2P for extreme-screening 3D Yukawa via exact ``exp``."""
    for ta in pot.dom:
        ap = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ax_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ay_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        az_g = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tx_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ty_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        tz_l = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        ir_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        kr_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        em_b = scratch((Fin[P2P_TILE_WIDTH],), dtype=_T_af)
        for i0 in Fin.loop(P2P_TILE_WIDTH):
            ap[i0] = 0.0
            ax_g[i0] = 0.0
            ay_g[i0] = 0.0
            az_g[i0] = 0.0
            tx_l[i0] = tx[ta, i0]
            ty_l[i0] = ty[ta, i0]
            tz_l[i0] = tz[ta, i0]
        for c in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, c])
            for j in Fin.loop(P2P_TILE_WIDTH):
                xj = let(sx[tb, j])
                yj = let(sy[tb, j])
                zj = let(sz[tb, j])
                qj = let(w_chg * q[tb, j])
                dpx = let(w_dip * dx_d[tb, j])
                dpy = let(w_dip * dy_d[tb, j])
                dpz = let(w_dip * dz_d[tb, j])
                for i in Fin.loop(P2P_TILE_WIDTH):
                    dx = let(tx_l[i] - xj)
                    dy = let(ty_l[i] - yj)
                    dz = let(tz_l[i] - zj)
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / r
                    kr_b[i] = kappa * r
                    em_b[i] = exp(-kr_b[i])
                    inv_r = let(ir_b[i])
                    inv_r2 = let(inv_r * inv_r)
                    inv_r3 = let(inv_r2 * inv_r)
                    kr = let(kr_b[i])
                    em = let(em_b[i])
                    g0 = let(em * inv_r)
                    f1 = let((1.0 + kr) * em * inv_r3)
                    f2 = let((3.0 + 3.0 * kr + kr * kr) * em * inv_r3 * inv_r2)
                    ddotr = let(dpx * dx + dpy * dy + dpz * dz)
                    ap[i] += qj * g0 + ddotr * f1
                    qf = let(-qj * f1)
                    c2 = let(ddotr * f2)
                    ax_g[i] += qf * dx + f1 * dpx - c2 * dx
                    ay_g[i] += qf * dy + f1 * dpy - c2 * dy
                    az_g[i] += qf * dz + f1 * dpz - c2 * dz
        for i1 in Fin.loop(P2P_TILE_WIDTH):
            pot[ta, i1] += scale * ap[i1]
            gx[ta, i1] += scale * ax_g[i1]
            gy[ta, i1] += scale * ay_g[i1]
            gz[ta, i1] += scale * az_g[i1]


@kernel
def list1_p2p_2d_laplace_chg_pg2_kernel(
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    sx_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    sy_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    q_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Unpadded streaming SIMD List-1 P2P for 2D Laplace charge pot + grad."""
    for li in tx.dom:
        acc = scratch((Fin[3],), dtype=_T_af)
        for i in tx.dom[li]:
            xi = let(tx[li, i])
            yi = let(ty[li, i])
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            for j in sx_nbr.dom[li]:
                dx = let(xi - sx_nbr[li, j])
                dy = let(yi - sy_nbr[li, j])
                r2 = let(dx * dx + dy * dy)
                r2s = let(where(r2 > 0.0, r2, 1.0))
                inv_r2 = let(where(r2 > 0.0, 1.0, 0.0) / r2s)
                qj = let(q_nbr[li, j])
                acc[0] += qj * (0.5 * log(r2s))
                qf = let(qj * inv_r2)
                acc[1] += qf * dx
                acc[2] += qf * dy
            pot[li, i] += scale * acc[0]
            gx[li, i] += scale * acc[1]
            gy[li, i] += scale * acc[2]


@kernel
def list1_p2p_2d_laplace_full_kernel(
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    sx_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    sy_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    q_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    dx_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    dy_nbr: Arr[Fin[_n_leaves_af], _tile_nbrs_af, _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Unpadded streaming SIMD List-1 P2P for 2D Laplace (chg + dip, pot+grad)."""
    for li in tx.dom:
        acc = scratch((Fin[3],), dtype=_T_af)
        tmp = scratch((Fin[2],), dtype=_T_af)
        for i in tx.dom[li]:
            xi = let(tx[li, i])
            yi = let(ty[li, i])
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            for j in sx_nbr.dom[li]:
                dx = let(xi - sx_nbr[li, j])
                dy = let(yi - sy_nbr[li, j])
                r2 = let(dx * dx + dy * dy)
                tmp[0] = where(r2 > 0.0, r2, 1.0)
                tmp[1] = where(r2 > 0.0, 1.0, 0.0) / tmp[0]
                inv_r2 = let(tmp[1])
                qj = let(w_chg * q_nbr[li, j])
                dpx = let(w_dip * dx_nbr[li, j])
                dpy = let(w_dip * dy_nbr[li, j])
                ddotr = let(dpx * dx + dpy * dy)
                acc[0] += qj * (0.5 * log(tmp[0])) - ddotr * inv_r2
                qf = let(qj * inv_r2)
                c2 = let(2.0 * ddotr * inv_r2 * inv_r2)
                acc[1] += qf * dx - dpx * inv_r2 + c2 * dx
                acc[2] += qf * dy - dpy * inv_r2 + c2 * dy
            pot[li, i] += scale * acc[0]
            gx[li, i] += scale * acc[1]
            gy[li, i] += scale * acc[2]


# ---------------------------------------------------------------------------
# 4. 3D Adaptive Far-Field Kernels (P2M, M2M, L2L, 6-Cone M2L, L3, L4, L2P)
# ---------------------------------------------------------------------------


@kernel
def fmm3d_p2m_laplace_chg_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    z: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Fast 3D adaptive Laplace charge ``P2M`` using direct affine 2D scratch."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mp_c = scratch((p_dom, p_dom), dtype=_T_af)
        mp_s = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)

        for n0 in p_dom:
            for m0 in p_dom:
                mp_c[n0, m0] = 0.0
                mp_s[n0, m0] = 0.0

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])

        for i in x.dom[li]:
            xh = let((x[li, i] - cbx) * ih)
            yh = let((y[li, i] - cby) * ih)
            zh = let((z[li, i] - cbz) * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)
            qi = let(q[li, i])

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                w_m = let(where(m == 0, qi, qi * sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                mp_c[m, m] += w_m * cm[m]
                mp_s[m, m] += w_m * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        mp_c[n, m] += w_m * c_n[n + 1]
                        mp_s[n, m] += w_m * s_n[n + 1]

        for n1 in p_dom:
            mp_out[b, sh_cos_idx[n1, 0]] += mp_c[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    mp_out[b, sh_cos_idx[n1, m1_idx + 1]] += mp_c[n1, m1_idx + 1]
                    mp_out[b, sh_sin_idx[n1, m1_idx + 1]] += mp_s[n1, m1_idx + 1]


@kernel
def fmm3d_apply_diff_add_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    mx_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    my_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    mz_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    dx_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dx_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dz_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dz_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Apply fixed-width Schmidt ``Dx, Dy, Dz`` to dipole moments into ``mp_out``."""
    for li in inv_h.dom:
        b = let(leaf_box[li])
        ih = let(inv_h[li])
        for mu in dx_v0.dom:
            mp_out[b, mu] += ih * (
                (dx_v0[mu] * mx_in[b, dx_c0[mu]] + dx_v1[mu] * mx_in[b, dx_c1[mu]])
                + (dy_v0[mu] * my_in[b, dy_c0[mu]] + dy_v1[mu] * my_in[b, dy_c1[mu]])
                + (dz_v0[mu] * mz_in[b, dz_c0[mu]])
            )


@kernel
def fmm3d_p2m_yukawa_chg_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    z: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Fast 3D adaptive Yukawa charge ``P2M`` via ratio-CF ``f_n``."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mp_c = scratch((p_dom, p_dom), dtype=_T_af)
        mp_s = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        fn = scratch((p_dom,), dtype=_T_af)
        ratio = scratch((Fin[_n_mil_af + 1],), dtype=_T_af)

        for n0 in p_dom:
            for m0 in p_dom:
                mp_c[n0, m0] = 0.0
                mp_s[n0, m0] = 0.0

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])

        for i in x.dom[li]:
            dx = let(x[li, i] - cbx)
            dy = let(y[li, i] - cby)
            dz = let(z[li, i] - cbz)
            xh = let(dx * ih)
            yh = let(dy * ih)
            zh = let(dz * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)
            qi = let(q[li, i])

            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_3d_cf(
                kappa * r_phys, miller_c, ratio, fn, ord_dom, miller_c.dom
            )

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                w_m = let(where(m == 0, qi, qi * sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                mp_c[m, m] += (w_m * fn[m]) * cm[m]
                mp_s[m, m] += (w_m * fn[m]) * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        mp_c[n, m] += (w_m * fn[n]) * c_n[n + 1]
                        mp_s[n, m] += (w_m * fn[n]) * s_n[n + 1]

        for n1 in p_dom:
            mp_out[b, sh_cos_idx[n1, 0]] += mp_c[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    mp_out[b, sh_cos_idx[n1, m1_idx + 1]] += mp_c[n1, m1_idx + 1]
                    mp_out[b, sh_sin_idx[n1, m1_idx + 1]] += mp_s[n1, m1_idx + 1]


@kernel
def fmm3d_p2m_yukawa_full_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    gamma2_arr: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    z: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    deg_of_sh: Arr[Fin[_n_sh_af], Fin[_n_ord1_af]],  # pyright: ignore
    inv_2n3: Arr[Fin[_n_ord1_af], _T_af],  # pyright: ignore
    dx_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dx_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dz_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dz_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D adaptive Yukawa ``P2M`` with charges + dipoles via ratio-CF ``f_n``."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        sh_dom = dx_v0.dom
        hc = scratch((p_dom, p_dom), dtype=_T_af)
        hs = scratch((p_dom, p_dom), dtype=_T_af)
        h_buf = scratch((sh_dom,), dtype=_T_af)
        mp_l = scratch((sh_dom,), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        fn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        ratio = scratch((Fin[_n_mil_af + 1],), dtype=_T_af)

        for mu0 in sh_dom:
            mp_l[mu0] = 0.0

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])
        g2 = let(gamma2_arr[li])

        for i in x.dom[li]:
            dx = let(x[li, i] - cbx)
            dy = let(y[li, i] - cby)
            dz = let(z[li, i] - cbz)
            xh = let(dx * ih)
            yh = let(dy * ih)
            zh = let(dz * ih)
            _emit_eval_sh_2d_to_flat(
                xh,
                yh,
                zh,
                a_mat,
                b_mat,
                sec_c,
                sh_cos_idx,
                sh_sin_idx,
                cm,
                sm,
                c_n,
                s_n,
                hc,
                hs,
                h_buf,
                p_dom,
                ord_dom,
            )
            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_3d_cf(
                kappa * r_phys, miller_c, ratio, fn, p_dom, miller_c.dom
            )
            fn_next = scratch((p_dom,), dtype=_T_af)
            for k_fn in p_dom:
                fn_next[k_fn] = fn[k_fn + 1]
            qi = let(w_chg * q[li, i])
            dpx = let(w_dip * dx_d[li, i] * ih)
            dpy = let(w_dip * dy_d[li, i] * ih)
            dpz = let(w_dip * dz_d[li, i] * ih)
            ddotx = let(dpx * xh + dpy * yh + dpz * zh)
            for mu in sh_dom:
                n_deg = let(deg_of_sh[mu])
                fn_n = let(fn[n_deg])
                hv = let(h_buf[mu])
                dhx = let(
                    dx_v0[mu] * h_buf[dx_c0[mu]] + dx_v1[mu] * h_buf[dx_c1[mu]]
                )
                dhy = let(
                    dy_v0[mu] * h_buf[dy_c0[mu]] + dy_v1[mu] * h_buf[dy_c1[mu]]
                )
                dhz = let(dz_v0[mu] * h_buf[dz_c0[mu]])
                rad_d = let((g2 * inv_2n3[n_deg]) * fn_next[n_deg] * ddotx)
                mp_l[mu] += (
                    (qi * fn_n + rad_d) * hv
                    + fn_n * (dpx * dhx + dpy * dhy + dpz * dhz)
                )

        for mu1 in sh_dom:
            mp_out[b, mu1] += mp_l[mu1]


@kernel
def fmm3d_m2m_level_kernel(
    par_boxes: Arr[Fin[_n_act_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    child_boxes: Arr[Fin[_n_act_af], Fin[8], Fin[_n_boxes_af]],  # pyright: ignore
    child_mask: Arr[Fin[_n_act_af], Fin[8], _T_af],  # pyright: ignore
    wh8: Arr[Fin[8], Fin[8], _T_af],  # pyright: ignore
    xor8: Arr[Fin[8], Fin[8], Fin[8]],  # pyright: ignore
    parities: Arr[Fin[_n_sh_af], Fin[8]],  # pyright: ignore
    t_m2m: Arr[Fin[_n_sh_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    mp_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    mp_out: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D Walsh--Hadamard 8-child butterfly ``M2M`` for one tree level."""
    for bi in par_boxes.dom:
        b = let(par_boxes[bi])
        sh_dom = parities.dom
        m_hat = scratch((Fin[8], sh_dom), dtype=_T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                m_hat[s0, nu0] = 0.0
        for q in Fin.loop(8):
            cm_w = let(child_mask[bi, q])
            c_box = let(child_boxes[bi, q])
            for s in Fin.loop(8):
                w = let(cm_w * wh8[s, q])
                for nu in sh_dom:
                    m_hat[s, nu] += w * mp_in[c_box, nu]
        for mu in sh_dom:
            p_mu = let(parities[mu])
            mp_out[b, mu] += reduce_sum(
                t_m2m[mu, nu1] * m_hat[xor8[p_mu, parities[nu1]], nu1]
                for nu1 in sh_dom
            )


@kernel
def fmm3d_l2l_level_kernel(
    par_boxes: Arr[Fin[_n_act_af], Fin[_n_boxes_af]],  # pyright: ignore
    wh8: Arr[Fin[8], Fin[8], _T_af],  # pyright: ignore
    xor8: Arr[Fin[8], Fin[8], Fin[8]],  # pyright: ignore
    parities: Arr[Fin[_n_sh_af], Fin[8]],  # pyright: ignore
    t_m2m: Arr[Fin[_n_sh_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    child_loc_out: Arr[Fin[_n_act_af], Fin[8], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D Walsh--Hadamard 8-child butterfly ``L2L`` transpose for one level."""
    for bi in par_boxes.dom:
        b = let(par_boxes[bi])
        sh_dom = parities.dom
        l_hat = scratch((Fin[8], sh_dom), dtype=_T_af)
        for s0 in Fin.loop(8):
            for nu0 in sh_dom:
                l_hat[s0, nu0] = 0.0
        for mu in sh_dom:
            pv = let(loc_in[b, mu])
            p_mu = let(parities[mu])
            for nu in sh_dom:
                s = let(xor8[p_mu, parities[nu]])
                l_hat[s, nu] += pv * t_m2m[mu, nu]
        for q in Fin.loop(8):
            for nu1 in sh_dom:
                child_loc_out[bi, q, nu1] = reduce_sum(
                    wh8[s1, q] * l_hat[s1, nu1] for s1 in Fin.loop(8)
                )


@kernel
def fmm3d_wigner_rot_kernel(
    w_pack: Arr[Fin[_n_sh_af], Fin[_n_bw_af], _T_af],  # pyright: ignore
    w_col_idx: Arr[Fin[_n_sh_af], Fin[_n_bw_af], Fin[_n_sh_af]],  # pyright: ignore
    src: Arr[Fin[_n_act_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    dst: Arr[Fin[_n_act_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Batched block-diagonal Wigner axis rotation ``dst = W @ src``."""
    for bi in dst.dom:
        for r in w_pack.dom:
            dst[bi, r] = reduce_sum(
                w_pack[r, k] * src[bi, w_col_idx[r, k]] for k in w_pack.dom[0]
            )


@kernel
def fmm3d_m2e_rad_kernel(
    m_use: Arr[Fin[_n_act_s_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    rad_even_val: Arr[Fin[_n_ch_af], Fin[_n_lam_af], Fin[_n_ke_af], _T_af],  # pyright: ignore
    rad_even_col: Arr[Fin[_n_ch_af], Fin[_n_ke_af], Fin[_n_sh_af]],  # pyright: ignore
    rad_odd_val: Arr[Fin[_n_ch_af], Fin[_n_lam_af], Fin[_n_ko_af], _T_af],  # pyright: ignore
    rad_odd_col: Arr[Fin[_n_ch_af], Fin[_n_ko_af], Fin[_n_sh_af]],  # pyright: ignore
    wp: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    wn: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
):
    """3D plane-wave M2E radial even/odd contraction into ``(wp, wn)``."""
    for si in wp.dom:
        for ch in rad_even_val.dom:
            for j in rad_even_val.dom[0]:
                se = let(
                    reduce_sum(
                        rad_even_val[ch, j, ke] * m_use[si, rad_even_col[ch, ke]]
                        for ke in rad_even_col.dom[0]
                    )
                )
                so = let(
                    reduce_sum(
                        rad_odd_val[ch, j, ko] * m_use[si, rad_odd_col[ch, ko]]
                        for ko in rad_odd_col.dom[0]
                    )
                )
                wp[si, j, ch] = se + so
                wn[si, j, ch] = se - so


@kernel
def fmm3d_m2e_az_kernel(
    wp_re: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_re_af], _T_af],  # pyright: ignore
    wp_im: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_im_af], _T_af],  # pyright: ignore
    wn_re: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_re_af], _T_af],  # pyright: ignore
    wn_im: Arr[Fin[_n_act_s_af], Fin[_n_lam_af], Fin[_n_ch_im_af], _T_af],  # pyright: ignore
    ring_of_mode: Arr[Fin[_n_exp_af], Fin[_n_lam_af]],  # pyright: ignore
    az_m2e_re: Arr[Fin[_n_exp_af], Fin[_n_ch_re_af], _T_af],  # pyright: ignore
    az_m2e_im: Arr[Fin[_n_exp_af], Fin[_n_ch_im_af], _T_af],  # pyright: ignore
    ep_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    ep_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
):
    """3D plane-wave M2E azimuthal projection into ``(ep, en)``."""
    for si in ep_re.dom:
        for e in ring_of_mode.dom:
            j = let(ring_of_mode[e])
            ep_re[si, e] = reduce_sum(
                az_m2e_re[e, cr] * wp_re[si, j, cr] for cr in az_m2e_re.dom[0]
            )
            en_re[si, e] = reduce_sum(
                az_m2e_re[e, cr] * wn_re[si, j, cr] for cr in az_m2e_re.dom[0]
            )
            ep_im[si, e] = reduce_sum(
                az_m2e_im[e, ci] * wp_im[si, j, ci] for ci in az_m2e_im.dom[0]
            )
            en_im[si, e] = reduce_sum(
                az_m2e_im[e, ci] * wn_im[si, j, ci] for ci in az_m2e_im.dom[0]
            )


@kernel
def fmm3d_e2e_cone_kernel(
    ep_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    ep_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_re: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    en_im: Arr[Fin[_n_act_s_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_pos_re: Arr[Fin[_n_cpos_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_pos_im: Arr[Fin[_n_cpos_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_neg_re: Arr[Fin[_n_cneg_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    shift_neg_im: Arr[Fin[_n_cneg_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    pos_sidx: Arr[Fin[_n_act_t_af], _cone_pos_af, Fin[_n_act_s_af]],  # pyright: ignore
    pos_cid: Arr[Fin[_n_act_t_af], _cone_pos_af, Fin[_n_cpos_af]],  # pyright: ignore
    neg_sidx: Arr[Fin[_n_act_t_af], _cone_neg_af, Fin[_n_act_s_af]],  # pyright: ignore
    neg_cid: Arr[Fin[_n_act_t_af], _cone_neg_af, Fin[_n_cneg_af]],  # pyright: ignore
    vp_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vp_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
):
    """3D plane-wave E2E cone shift accumulation for ``+/-`` axis pair."""
    for ti in vp_re.dom:
        for e0 in vp_re.dom[0]:
            vp_re[ti, e0] = 0.0
            vp_im[ti, e0] = 0.0
            vn_re[ti, e0] = 0.0
            vn_im[ti, e0] = 0.0
        for kp in pos_sidx.dom[ti]:
            si = let(pos_sidx[ti, kp])
            cid = let(pos_cid[ti, kp])
            for ep in vp_re.dom[0]:
                er = let(ep_re[si, ep])
                ei = let(ep_im[si, ep])
                sr = let(shift_pos_re[cid, ep])
                si_v = let(shift_pos_im[cid, ep])
                vp_re[ti, ep] += er * sr - ei * si_v
                vp_im[ti, ep] += er * si_v + ei * sr
        for kn in neg_sidx.dom[ti]:
            si_n = let(neg_sidx[ti, kn])
            cid_n = let(neg_cid[ti, kn])
            for en in vn_re.dom[0]:
                er = let(en_re[si_n, en])
                ei = let(en_im[si_n, en])
                sr = let(shift_neg_re[cid_n, en])
                si_v = let(shift_neg_im[cid_n, en])
                vn_re[ti, en] += er * sr - ei * si_v
                vn_im[ti, en] += er * si_v + ei * sr


@kernel
def fmm3d_e2l_az_kernel(
    vp_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vp_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_re: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    vn_im: Arr[Fin[_n_act_t_af], Fin[_n_exp_af], _T_af],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_af], _ring_modes_af, Fin[_n_exp_af]],  # pyright: ignore
    az_e2l: Arr[Fin[_n_exp_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    ch_is_imag: Arr[Fin[_n_ch_af], _T_af],  # pyright: ignore
    t_ev: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    t_od: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
):
    """3D plane-wave E2L azimuthal adjoint ring contraction."""
    for ti in t_ev.dom:
        for j in ring_modes.dom:
            for ch0 in az_e2l.dom[0]:
                t_ev[ti, j, ch0] = 0.0
                t_od[ti, j, ch0] = 0.0
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                ev_r = let(vp_re[ti, e] + vn_re[ti, e])
                ev_i = let(vp_im[ti, e] + vn_im[ti, e])
                od_r = let(vp_re[ti, e] - vn_re[ti, e])
                od_i = let(vp_im[ti, e] - vn_im[ti, e])
                for ch in az_e2l.dom[0]:
                    a = let(az_e2l[e, ch])
                    is_re = ch_is_imag[ch] < 0.5
                    t_ev[ti, j, ch] += a * where(is_re, ev_r, ev_i)
                    t_od[ti, j, ch] += a * where(is_re, od_r, od_i)


@kernel
def fmm3d_e2l_rad_kernel(
    t_ev: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    t_od: Arr[Fin[_n_act_t_af], Fin[_n_lam_af], Fin[_n_ch_af], _T_af],  # pyright: ignore
    rad_e2l_val: Arr[Fin[_n_sh_af], Fin[_n_lam_af], _T_af],  # pyright: ignore
    sh_to_ch: Arr[Fin[_n_sh_af], Fin[_n_ch_af]],  # pyright: ignore
    sh_z_par: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    l_rot: Arr[Fin[_n_act_t_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """3D plane-wave E2L radial contraction into local coefficients."""
    for ti in l_rot.dom:
        for sh in rad_e2l_val.dom:
            ch = let(sh_to_ch[sh])
            is_pos = sh_z_par[sh] > 0.0
            l_rot[ti, sh] = reduce_sum(
                rad_e2l_val[sh, j]
                * where(is_pos, t_ev[ti, j, ch], t_od[ti, j, ch])
                for j in rad_e2l_val.dom[0]
            )


@kernel
def fmm3d_list3_m2p_kernel(
    pair_ttile: Arr[Fin[_n_act_af], Fin[_n_ttiles_af]],  # pyright: ignore
    pair_sbox: Arr[Fin[_n_act_af], Fin[_n_boxes_af]],  # pyright: ignore
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    box_cx: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_cy: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_cz: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_inv_h: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    mp4: Arr[Fin[_n_boxes_af], Fin[4], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    k_coef: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gz_p: Arr[Fin[_n_act_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """3D Cartesian List-3 ``M2P`` on flat ``(ttile, sbox)`` pairs via ``mp4``."""
    sqrt2 = 1.41421356237309504880
    for pid in pair_sbox.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        mc = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        ms = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        rp_arr = scratch((Fin[_n_ord1_af + 2],), dtype=_T_af)
        gn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        u_s = scratch((Fin[4],), dtype=_T_af)
        ta = let(pair_ttile[pid])
        s = let(pair_sbox[pid])
        scx = let(box_cx[s])
        scy = let(box_cy[s])
        scz = let(box_cz[s])
        inv_hs = let(box_inv_h[s])
        fac_pot = let(scale * inv_hs)
        fac_grad = let(fac_pot * inv_hs)
        for k0 in Fin.loop(4):
            for n0 in p_dom:
                mc[k0, n0, 0] = mp4[s, k0, sh_cos_idx[n0, 0]]
                ms[k0, n0, 0] = 0.0
                for m0_idx in ord_dom:
                    mc[k0, n0, m0_idx + 1] = (
                        mp4[s, k0, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                    )
                    ms[k0, n0, m0_idx + 1] = (
                        mp4[s, k0, sh_sin_idx[n0, m0_idx + 1]] * sqrt2
                    )
        for i in tx.dom[0]:
            dx = let(tx[ta, i] - scx)
            dy = let(ty[ta, i] - scy)
            dz = let(tz[ta, i] - scz)
            xh = let(dx * inv_hs)
            yh = let(dy * inv_hs)
            zh = let(dz * inv_hs)
            r = let(sqrt(fmax(xh * xh + yh * yh + zh * zh, 1.0e-300)))
            u_s[0] = 1.0 / r
            u_s[1] = xh * u_s[0]
            u_s[2] = yh * u_s[0]
            u_s[3] = zh * u_s[0]
            inv_r = let(u_s[0])
            ux = let(u_s[1])
            uy = let(u_s[2])
            uz = let(u_s[3])
            rp_arr[0] = inv_r
            for n_r in p_dom:
                rp_arr[n_r + 1] = rp_arr[n_r] * inv_r
            if is_yukawa:
                r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
                _emit_reduced_bessel_k_3d(
                    kappa * r_phys, k_coef, gn, ord_dom
                )
            else:
                for n_g in ord_dom:
                    gn[n_g] = 1.0 + 0.0 * k_coef[n_g]
                gn[_n_ord_af] = 1.0
                gn[_n_ord1_af] = 1.0
            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (ux * cm[m_idx] - uy * sm[m_idx])
                sm[m_idx + 1] = sc * (uy * cm[m_idx] + ux * sm[m_idx])
            c_n[0] = 0.0
            s_n[0] = 0.0
            deg_s = scratch((Fin[4], p_dom), dtype=_T_af)
            for kd0 in Fin.loop(4):
                for nd0 in p_dom:
                    deg_s[kd0, nd0] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                for kd in Fin.loop(4):
                    deg_s[kd, m] += (
                        mc[kd, m, m] * cm[m] + ms[kd, m, m] * sm[m]
                    )
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * uz)
                        bn_r2 = let(b_mat[n, m])
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        cnv = let(c_n[n + 1])
                        snv = let(s_n[n + 1])
                        for kn in Fin.loop(4):
                            deg_s[kn, n] += (
                                mc[kn, n, m] * cnv + ms[kn, n, m] * snv
                            )
            acc = scratch((Fin[5],), dtype=_T_af)
            for ka in Fin.loop(5):
                acc[ka] = 0.0
            for n_acc in p_dom:
                d0 = let(deg_s[0, n_acc])
                acc[0] += (gn[n_acc] * rp_arr[n_acc]) * d0
                acc[4] += (
                    (-2.0 * n_acc - 1.0)
                    * gn[n_acc + 1]
                    * rp_arr[n_acc + 1]
                ) * d0
                wd_n = let(gn[n_acc + 1] * rp_arr[n_acc + 2])
                acc[1] += wd_n * deg_s[1, n_acc]
                acc[2] += wd_n * deg_s[2, n_acc]
                acc[3] += wd_n * deg_s[3, n_acc]
            pot_p[pid, i] = fac_pot * acc[0]
            gx_p[pid, i] = fac_grad * (acc[1] + acc[4] * ux)
            gy_p[pid, i] = fac_grad * (acc[2] + acc[4] * uy)
            gz_p[pid, i] = fac_grad * (acc[3] + acc[4] * uz)


@kernel
def fmm3d_list4_p2l_kernel(
    pair_cx: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_cy: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_cz: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_inv_h: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    pair_stile: Arr[Fin[_n_act_af], Fin[_n_stiles_af]],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sz: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dz_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    k_coef: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    w_base: _T_af,  # pyright: ignore
    w_rad: _T_af,  # pyright: ignore
    w_shift: _T_af,  # pyright: ignore
    loc_p: Arr[Fin[_n_act_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """3D Cartesian List-4 ``P2L`` on flat ``(tbox, stile)`` pairs."""
    sqrt2 = 1.41421356237309504880
    for pid in pair_stile.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((p_dom, p_dom), dtype=_T_af)
        ls = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        rp_arr = scratch((Fin[_n_ord1_af + 2],), dtype=_T_af)
        gn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        wn = scratch((p_dom,), dtype=_T_af)
        u_s = scratch((Fin[4],), dtype=_T_af)

        for n0 in p_dom:
            for m0 in p_dom:
                lc[n0, m0] = 0.0
                ls[n0, m0] = 0.0

        bx = let(pair_cx[pid])
        by = let(pair_cy[pid])
        bz = let(pair_cz[pid])
        inv_hb = let(pair_inv_h[pid])
        ih2 = let(inv_hb * inv_hb)
        tb = let(pair_stile[pid])

        for j in sx.dom[0]:
            dx = let(sx[tb, j] - bx)
            dy = let(sy[tb, j] - by)
            dz = let(sz[tb, j] - bz)
            xh = let(dx * inv_hb)
            yh = let(dy * inv_hb)
            zh = let(dz * inv_hb)
            r = let(sqrt(fmax(xh * xh + yh * yh + zh * zh, 1.0e-300)))
            u_s[0] = 1.0 / r
            u_s[1] = xh * u_s[0]
            u_s[2] = yh * u_s[0]
            u_s[3] = zh * u_s[0]
            inv_r = let(u_s[0])
            ux = let(u_s[1])
            uy = let(u_s[2])
            uz = let(u_s[3])
            rp_arr[0] = inv_r
            for n_r in p_dom:
                rp_arr[n_r + 1] = rp_arr[n_r] * inv_r
            if is_yukawa:
                r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
                _emit_reduced_bessel_k_3d(
                    kappa * r_phys, k_coef, gn, ord_dom
                )
            else:
                for n_g in ord_dom:
                    gn[n_g] = 1.0 + 0.0 * k_coef[n_g]
                gn[_n_ord_af] = 1.0
                gn[_n_ord1_af] = 1.0
            qj_b = let(w_base * q[tb, j] * inv_hb)
            qj_s = let(w_shift * q[tb, j] * ih2)
            ddotu = let(
                w_rad
                * ih2
                * (
                    dx_d[tb, j] * ux
                    + dy_d[tb, j] * uy
                    + dz_d[tb, j] * uz
                )
            )
            for n_w in p_dom:
                wn[n_w] = (
                    qj_b * gn[n_w] * rp_arr[n_w]
                    + ((-2.0 * n_w - 1.0) * gn[n_w + 1] * rp_arr[n_w + 1])
                    * ddotu
                    + qj_s * gn[n_w + 1] * rp_arr[n_w + 2]
                )
            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (ux * cm[m_idx] - uy * sm[m_idx])
                sm[m_idx + 1] = sc * (uy * cm[m_idx] + ux * sm[m_idx])
            c_n[0] = 0.0
            s_n[0] = 0.0
            for m in p_dom:
                sf = let(where(m == 0, 1.0, sqrt2))
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                lc[m, m] += (sf * wn[m]) * cm[m]
                ls[m, m] += (sf * wn[m]) * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * uz)
                        bn_r2 = let(b_mat[n, m])
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        lc[n, m] += (sf * wn[n]) * c_n[n + 1]
                        ls[n, m] += (sf * wn[n]) * s_n[n + 1]

        for n1 in p_dom:
            loc_p[pid, sh_cos_idx[n1, 0]] = lc[n1, 0]
            for m1_idx in ord_dom:
                if m1_idx + 1 <= n1:
                    loc_p[pid, sh_cos_idx[n1, m1_idx + 1]] = lc[
                        n1, m1_idx + 1
                    ]
                    loc_p[pid, sh_sin_idx[n1, m1_idx + 1]] = ls[
                        n1, m1_idx + 1
                    ]


@kernel
def fmm3d_l2p_laplace_pg1_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Fast 3D adaptive Laplace ``L2P`` (potential only) via 2D affine scratch."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((p_dom, p_dom), dtype=_T_af)
        ls = scratch((p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)

        for n0 in p_dom:
            lc[n0, 0] = loc_in[b, sh_cos_idx[n0, 0]]
            ls[n0, 0] = 0.0
            for m0_idx in ord_dom:
                lc[n0, m0_idx + 1] = loc_in[b, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                ls[n0, m0_idx + 1] = loc_in[b, sh_sin_idx[n0, m0_idx + 1]] * sqrt2

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])

        for i in tx.dom[li]:
            xh = let((tx[li, i] - cbx) * ih)
            yh = let((ty[li, i] - cby) * ih)
            zh = let((tz[li, i] - cbz) * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            acc = scratch((Fin[1],), dtype=_T_af)
            acc[0] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                acc[0] += lc[m, m] * cm[m] + ls[m, m] * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        acc[0] += (
                            lc[n, m] * c_n[n + 1] + ls[n, m] * s_n[n + 1]
                        )
            pot[li, i] += scale * acc[0]


@kernel
def fmm3d_diff_t_pack_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    dxt_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dxt_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dxt_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dxt_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dyt_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dyt_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dyt_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dyt_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dzt_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dzt_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    loc4_out: Arr[Fin[_n_leaves_af], Fin[4], Fin[_n_sh_af], _T_af],  # pyright: ignore
):
    """Pre-differentiate 3D Laplace locals into ``[loc, Dx^T, Dy^T, Dz^T]``."""
    for li in leaf_box.dom:
        b = let(leaf_box[li])
        for mu in dxt_v0.dom:
            loc4_out[li, 0, mu] = loc_in[b, mu]
            loc4_out[li, 1, mu] = (
                dxt_v0[mu] * loc_in[b, dxt_c0[mu]]
                + dxt_v1[mu] * loc_in[b, dxt_c1[mu]]
            )
            loc4_out[li, 2, mu] = (
                dyt_v0[mu] * loc_in[b, dyt_c0[mu]]
                + dyt_v1[mu] * loc_in[b, dyt_c1[mu]]
            )
            loc4_out[li, 3, mu] = dzt_v0[mu] * loc_in[b, dzt_c0[mu]]


@kernel
def fmm3d_l2p_laplace_pg2_kernel(
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    loc4_in: Arr[Fin[_n_leaves_af], Fin[4], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Fast 3D Laplace ``L2P`` (pot+grad) via compact 4-channel 2D scratch."""
    sqrt2 = 1.41421356237309504880
    for li in cx.dom:
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        lc = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        ls = scratch((Fin[4], p_dom, p_dom), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)

        for k0 in Fin.loop(4):
            for n0 in p_dom:
                lc[k0, n0, 0] = loc4_in[li, k0, sh_cos_idx[n0, 0]]
                ls[k0, n0, 0] = 0.0
                for m0_idx in ord_dom:
                    lc[k0, n0, m0_idx + 1] = (
                        loc4_in[li, k0, sh_cos_idx[n0, m0_idx + 1]] * sqrt2
                    )
                    ls[k0, n0, m0_idx + 1] = (
                        loc4_in[li, k0, sh_sin_idx[n0, m0_idx + 1]] * sqrt2
                    )

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])
        sc_g = let(scale * ih)

        for i in tx.dom[li]:
            xh = let((tx[li, i] - cbx) * ih)
            yh = let((ty[li, i] - cby) * ih)
            zh = let((tz[li, i] - cbz) * ih)
            r2 = let(xh * xh + yh * yh + zh * zh)

            cm[0] = 1.0
            sm[0] = 0.0
            for m_idx in ord_dom:
                sc = let(sec_c[m_idx])
                cm[m_idx + 1] = sc * (xh * cm[m_idx] - yh * sm[m_idx])
                sm[m_idx + 1] = sc * (yh * cm[m_idx] + xh * sm[m_idx])

            c_n[0] = 0.0
            s_n[0] = 0.0
            acc = scratch((Fin[4],), dtype=_T_af)
            for ka in Fin.loop(4):
                acc[ka] = 0.0
            for m in p_dom:
                c_n[m + 1] = cm[m]
                s_n[m + 1] = sm[m]
                for kd in Fin.loop(4):
                    acc[kd] += lc[kd, m, m] * cm[m] + ls[kd, m, m] * sm[m]
                for n in p_dom:
                    if n > m:
                        an_z = let(a_mat[n, m] * zh)
                        bn_r2 = let(b_mat[n, m] * r2)
                        c_n[n + 1] = an_z * c_n[n] - bn_r2 * c_n[n - 1]
                        s_n[n + 1] = an_z * s_n[n] - bn_r2 * s_n[n - 1]
                        cnv = let(c_n[n + 1])
                        snv = let(s_n[n + 1])
                        for kn in Fin.loop(4):
                            acc[kn] += lc[kn, n, m] * cnv + ls[kn, n, m] * snv
            pot[li, i] += scale * acc[0]
            gx[li, i] += sc_g * acc[1]
            gy[li, i] += sc_g * acc[2]
            gz[li, i] += sc_g * acc[3]


@kernel
def fmm3d_l2p_yukawa_pg2_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cz: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_h: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    gamma2_arr: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    tz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    loc_in: Arr[Fin[_n_boxes_af], Fin[_n_sh_af], _T_af],  # pyright: ignore
    a_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    b_mat: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    sec_c: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    miller_c: Arr[Fin[_n_mil_af], _T_af],  # pyright: ignore
    sh_cos_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    sh_sin_idx: Arr[Fin[_n_ord1_af], Fin[_n_ord1_af], Fin[_n_sh_af]],  # pyright: ignore
    deg_of_sh: Arr[Fin[_n_sh_af], Fin[_n_ord1_af]],  # pyright: ignore
    inv_2n3: Arr[Fin[_n_ord1_af], _T_af],  # pyright: ignore
    dx_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dx_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dx_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_c1: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dy_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dy_v1: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    dz_c0: Arr[Fin[_n_sh_af], Fin[_n_sh_af]],  # pyright: ignore
    dz_v0: Arr[Fin[_n_sh_af], _T_af],  # pyright: ignore
    kappa: _T_af,  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gz: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """3D adaptive Yukawa ``L2P`` (pot + grad) via ratio-CF ``f_n``."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = a_mat.dom
        ord_dom = sec_c.dom
        sh_dom = dx_v0.dom
        hc = scratch((p_dom, p_dom), dtype=_T_af)
        hs = scratch((p_dom, p_dom), dtype=_T_af)
        h_buf = scratch((sh_dom,), dtype=_T_af)
        loc_l = scratch((sh_dom,), dtype=_T_af)
        cm = scratch((p_dom,), dtype=_T_af)
        sm = scratch((p_dom,), dtype=_T_af)
        c_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        s_n = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        fn = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        ratio = scratch((Fin[_n_mil_af + 1],), dtype=_T_af)

        for mu0 in sh_dom:
            loc_l[mu0] = loc_in[b, mu0]

        cbx = let(cx[li])
        cby = let(cy[li])
        cbz = let(cz[li])
        ih = let(inv_h[li])
        g2 = let(gamma2_arr[li])
        sc_g = let(scale * ih)

        for i in tx.dom[li]:
            dx = let(tx[li, i] - cbx)
            dy = let(ty[li, i] - cby)
            dz = let(tz[li, i] - cbz)
            xh = let(dx * ih)
            yh = let(dy * ih)
            zh = let(dz * ih)
            _emit_eval_sh_2d_to_flat(
                xh,
                yh,
                zh,
                a_mat,
                b_mat,
                sec_c,
                sh_cos_idx,
                sh_sin_idx,
                cm,
                sm,
                c_n,
                s_n,
                hc,
                hs,
                h_buf,
                p_dom,
                ord_dom,
            )
            r_phys = let(sqrt(dx * dx + dy * dy + dz * dz))
            _emit_reduced_bessel_i_3d_cf(
                kappa * r_phys, miller_c, ratio, fn, p_dom, miller_c.dom
            )
            fn_next = scratch((p_dom,), dtype=_T_af)
            for k_fn in p_dom:
                fn_next[k_fn] = fn[k_fn + 1]
            acc = scratch((Fin[4],), dtype=_T_af)
            acc[0] = 0.0
            acc[1] = 0.0
            acc[2] = 0.0
            acc[3] = 0.0
            for mu in sh_dom:
                n_d = let(deg_of_sh[mu])
                lv = let(loc_l[mu])
                hv = let(h_buf[mu])
                fn_n = let(fn[n_d])
                lh = let(lv * hv)
                rf = let((g2 * inv_2n3[n_d]) * fn_next[n_d])
                dhx = let(
                    dx_v0[mu] * h_buf[dx_c0[mu]] + dx_v1[mu] * h_buf[dx_c1[mu]]
                )
                dhy = let(
                    dy_v0[mu] * h_buf[dy_c0[mu]] + dy_v1[mu] * h_buf[dy_c1[mu]]
                )
                dhz = let(dz_v0[mu] * h_buf[dz_c0[mu]])
                acc[0] += fn_n * lh
                acc[1] += fn_n * (lv * dhx) + rf * lh * xh
                acc[2] += fn_n * (lv * dhy) + rf * lh * yh
                acc[3] += fn_n * (lv * dhz) + rf * lh * zh
            pot[li, i] += scale * acc[0]
            gx[li, i] += sc_g * acc[1]
            gy[li, i] += sc_g * acc[2]
            gz[li, i] += sc_g * acc[3]


# ---------------------------------------------------------------------------
# 5. 2D Laplace Scaled Cauchy & 2D Bessel Translation Far-Field Kernels
# ---------------------------------------------------------------------------


@kernel
def lap2d_p2m_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_r: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    x: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    y: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    q: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    mp_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    mp_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace scaled Cauchy ``P2M``."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = mp_re.dom[0]
        ord_dom = inv_k.dom
        mr = scratch((p_dom,), dtype=_T_af)
        mi = scratch((p_dom,), dtype=_T_af)
        pw_r = scratch((p_dom,), dtype=_T_af)
        pw_i = scratch((p_dom,), dtype=_T_af)
        for k0 in p_dom:
            mr[k0] = 0.0
            mi[k0] = 0.0
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        for i in x.dom[li]:
            wr = let((x[li, i] - cbx) * ir)
            wi = let((y[li, i] - cby) * ir)
            qi = let(w_chg * q[li, i])
            dpx = let(w_dip * dx_d[li, i] * ir)
            dpy = let(w_dip * dy_d[li, i] * ir)
            mr[0] += qi
            pw_r[0] = 1.0
            pw_i[0] = 0.0
            for k_idx in ord_dom:
                pr = let(pw_r[k_idx])
                pi = let(pw_i[k_idx])
                npr = let(pr * wr - pi * wi)
                npi = let(pr * wi + pi * wr)
                pw_r[k_idx + 1] = npr
                pw_i[k_idx + 1] = npi
                fac = let(-qi * inv_k[k_idx])
                mr[k_idx + 1] += fac * npr - (dpx * pr - dpy * pi)
                mi[k_idx + 1] += fac * npi - (dpx * pi + dpy * pr)
        for k1 in p_dom:
            mp_re[b, k1] += mr[k1]
            mp_im[b, k1] += mi[k1]


@kernel
def lap2d_list3_m2p_kernel(
    tx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    l3_sbox: Arr[Fin[_n_ttiles_af], _l3_boxes_af, Fin[_n_boxes_af]],  # pyright: ignore
    box_cx: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_cy: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    box_r: Arr[Fin[_n_boxes_af], _T_af],  # pyright: ignore
    mp_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    mp_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    k_rev: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_ttiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace List-3 ``M2P`` via Horner arrays."""
    for ta in pot.dom:
        p_dom = mp_re.dom[0]
        ord_dom = k_rev.dom
        pr_a = scratch((p_dom,), dtype=_T_af)
        pi_a = scratch((p_dom,), dtype=_T_af)
        dr_a = scratch((p_dom,), dtype=_T_af)
        di_a = scratch((p_dom,), dtype=_T_af)
        z_s = scratch((Fin[5],), dtype=_T_af)
        for ki in l3_sbox.dom[ta]:
            s = let(l3_sbox[ta, ki])
            scx = let(box_cx[s])
            scy = let(box_cy[s])
            rs = let(box_r[s])
            inv_rs = let(1.0 / rs)
            for i in tx.dom[0]:
                dx = let(tx[ta, i] - scx)
                dy = let(ty[ta, i] - scy)
                z_s[0] = fmax(dx * dx + dy * dy, 1.0e-300)
                z_s[1] = dx / z_s[0]
                z_s[2] = -dy / z_s[0]
                z_s[3] = rs * z_s[1]
                z_s[4] = rs * z_s[2]
                log_r = let(0.5 * log(z_s[0]))
                inv_zr = let(z_s[1])
                inv_zi = let(z_s[2])
                wr = let(z_s[3])
                wi = let(z_s[4])
                pr_a[0] = 0.0
                pi_a[0] = 0.0
                dr_a[0] = 0.0
                di_a[0] = 0.0
                for step in ord_dom:
                    k = let(_n_ord_af - step)
                    kf = let(k_rev[step])
                    pr_a[step + 1] = (
                        pr_a[step] * wr - pi_a[step] * wi + mp_re[s, k]
                    )
                    pi_a[step + 1] = (
                        pr_a[step] * wi + pi_a[step] * wr + mp_im[s, k]
                    )
                    dr_a[step + 1] = (
                        dr_a[step] * wr - di_a[step] * wi + kf * mp_re[s, k]
                    )
                    di_a[step + 1] = (
                        dr_a[step] * wi + di_a[step] * wr + kf * mp_im[s, k]
                    )
                val_r = let(pr_a[_n_ord_af] * wr - pi_a[_n_ord_af] * wi)
                pot[ta, i] += scale * (mp_re[s, 0] * log_r + val_r)
                w2r = let(wr * wr - wi * wi)
                w2i = let(2.0 * wr * wi)
                fpr = let(
                    mp_re[s, 0] * inv_zr
                    - inv_rs * (dr_a[_n_ord_af] * w2r - di_a[_n_ord_af] * w2i)
                )
                fpi = let(
                    mp_re[s, 0] * inv_zi
                    - inv_rs * (dr_a[_n_ord_af] * w2i + di_a[_n_ord_af] * w2r)
                )
                gx[ta, i] += scale * fpr
                gy[ta, i] += scale * (-fpi)


@kernel
def lap2d_list4_p2l_kernel(
    tbox_ids: Arr[Fin[_n_act_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    tbox_cx: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    tbox_cy: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    tbox_r: Arr[Fin[_n_act_af], _T_af],  # pyright: ignore
    l4_stile: Arr[Fin[_n_act_af], _l4_tiles_af, Fin[_n_stiles_af]],  # pyright: ignore
    sx: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    sy: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    q: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dx_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    dy_d: Arr[Fin[_n_stiles_af], Fin[P2P_TILE_WIDTH], _T_af],  # pyright: ignore
    alt_l: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    inv_k_alt: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    w_chg: _T_af,  # pyright: ignore
    w_dip: _T_af,  # pyright: ignore
    lc_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    lc_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace List-4 ``P2L`` via power arrays."""
    for bi in tbox_ids.dom:
        b = let(tbox_ids[bi])
        p_dom = lc_re.dom[0]
        ord_dom = alt_l.dom
        tlr = scratch((p_dom,), dtype=_T_af)
        tli = scratch((p_dom,), dtype=_T_af)
        up_r = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        up_i = scratch((Fin[_n_ord1_af + 1],), dtype=_T_af)
        z_s = scratch((Fin[3],), dtype=_T_af)
        for k0 in p_dom:
            tlr[k0] = 0.0
            tli[k0] = 0.0
        bx = let(tbox_cx[bi])
        by = let(tbox_cy[bi])
        rb = let(tbox_r[bi])
        inv_rb = let(1.0 / rb)
        for ki in l4_stile.dom[bi]:
            tb = let(l4_stile[bi, ki])
            for j in sx.dom[0]:
                z0r = let(bx - sx[tb, j])
                z0i = let(by - sy[tb, j])
                z_s[0] = fmax(z0r * z0r + z0i * z0i, 1.0e-300)
                z_s[1] = rb * z0r / z_s[0]
                z_s[2] = -rb * z0i / z_s[0]
                log_r = let(0.5 * log(z_s[0]))
                ur = let(z_s[1])
                ui = let(z_s[2])
                qj = let(w_chg * q[tb, j])
                dpx = let(w_dip * dx_d[tb, j] * inv_rb)
                dpy = let(w_dip * dy_d[tb, j] * inv_rb)
                tlr[0] += qj * log_r - (dpx * ur - dpy * ui)
                tli[0] -= dpx * ui + dpy * ur
                up_r[0] = 1.0
                up_i[0] = 0.0
                for kp in p_dom:
                    up_r[kp + 1] = up_r[kp] * ur - up_i[kp] * ui
                    up_i[kp + 1] = up_r[kp] * ui + up_i[kp] * ur
                for l0 in ord_dom:
                    nv = let(alt_l[l0])
                    fc = let(qj * inv_k_alt[l0])
                    tlr[l0 + 1] += fc * up_r[l0 + 1] + nv * (
                        dpx * up_r[l0 + 2] - dpy * up_i[l0 + 2]
                    )
                    tli[l0 + 1] += fc * up_i[l0 + 1] + nv * (
                        dpx * up_i[l0 + 2] + dpy * up_r[l0 + 2]
                    )
        for k1 in p_dom:
            lc_re[b, k1] += tlr[k1]
            lc_im[b, k1] += tli[k1]


@kernel
def lap2d_l2p_kernel(
    leaf_box: Arr[Fin[_n_leaves_af], Fin[_n_boxes_af]],  # pyright: ignore
    cx: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    cy: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    inv_r: Arr[Fin[_n_leaves_af], _T_af],  # pyright: ignore
    tx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    ty: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    lc_re: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    lc_im: Arr[Fin[_n_boxes_af], Fin[_n_ord1_af], _T_af],  # pyright: ignore
    k_rev: Arr[Fin[_n_ord_af], _T_af],  # pyright: ignore
    scale: _T_af,  # pyright: ignore
    pot: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gx: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
    gy: Arr[Fin[_n_leaves_af], _leaf_pts_af, _T_af],  # pyright: ignore
):
    """Branch-free 2D adaptive Laplace scaled Cauchy ``L2P`` via Horner."""
    for li in cx.dom:
        b = let(leaf_box[li])
        p_dom = lc_re.dom[0]
        ord_dom = k_rev.dom
        tlr = scratch((p_dom,), dtype=_T_af)
        tli = scratch((p_dom,), dtype=_T_af)
        pr_a = scratch((p_dom,), dtype=_T_af)
        pi_a = scratch((p_dom,), dtype=_T_af)
        dr_a = scratch((p_dom,), dtype=_T_af)
        di_a = scratch((p_dom,), dtype=_T_af)
        for k0 in p_dom:
            tlr[k0] = lc_re[b, k0]
            tli[k0] = lc_im[b, k0]
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        sc_g = let(scale * ir)
        for i in tx.dom[li]:
            wr = let((tx[li, i] - cbx) * ir)
            wi = let((ty[li, i] - cby) * ir)
            pr_a[0] = 0.0
            pi_a[0] = 0.0
            dr_a[0] = 0.0
            di_a[0] = 0.0
            for step in ord_dom:
                l_i = let(_n_ord_af - step)
                lf = let(k_rev[step])
                pr_a[step + 1] = pr_a[step] * wr - pi_a[step] * wi + tlr[l_i]
                pi_a[step + 1] = pr_a[step] * wi + pi_a[step] * wr + tli[l_i]
                dr_a[step + 1] = (
                    dr_a[step] * wr - di_a[step] * wi + lf * tlr[l_i]
                )
                di_a[step + 1] = (
                    dr_a[step] * wi + di_a[step] * wr + lf * tli[l_i]
                )
            pot[li, i] += scale * (
                pr_a[_n_ord_af] * wr - pi_a[_n_ord_af] * wi + tlr[0]
            )
            gx[li, i] += sc_g * dr_a[_n_ord_af]
            gy[li, i] += sc_g * (-di_a[_n_ord_af])


@kernel
def bessel2d_m2m_l2l_level_kernel(
    in_re: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    in_im: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    tr_mat: Arr[Fin[4], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    ti_mat: Arr[Fin[4], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    out_re: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    out_im: Arr[Fin[_n_act_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    *,
    quad_id: Const[int] = 0,  # pyright: ignore
):
    """Dense batched complex translation for 2D Bessel M2M/L2L (AOT-eligible)."""
    for bi in out_re.dom:
        for n in out_re.dom[0]:
            acc = scratch((Fin[2],), dtype=_T_af)
            acc[0] = 0.0
            acc[1] = 0.0
            for m in in_re.dom[0]:
                tr = let(tr_mat[quad_id, n, m])
                ti = let(ti_mat[quad_id, n, m])
                ir = let(in_re[bi, m])
                ii = let(in_im[bi, m])
                acc[0] += tr * ir - ti * ii
                acc[1] += tr * ii + ti * ir
            out_re[bi, n] = acc[0]
            out_im[bi, n] = acc[1]


@kernel
def bessel2d_m2l_level_kernel(
    tbox_ids: Arr[Fin[_n_act_af], Distinct[Fin[_n_boxes_af]]],  # pyright: ignore
    l2_sbox: Arr[Fin[_n_act_af], _l2_nbrs_af, Fin[_n_boxes_af]],  # pyright: ignore
    l2_slot: Arr[Fin[_n_act_af], _l2_nbrs_af, Fin[49]],  # pyright: ignore
    m2l_r: Arr[Fin[49], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    m2l_i: Arr[Fin[49], Fin[_n_m2d_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    mp_re: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    mp_im: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    lc_re: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
    lc_im: Arr[Fin[_n_boxes_af], Fin[_n_m2d_af], _T_af],  # pyright: ignore
):
    """2D Yukawa & Helmholtz List-2 ``M2L`` with 49-slot offset tables."""
    for bi in tbox_ids.dom:
        b = let(tbox_ids[bi])
        m_dom = mp_re.dom[0]
        tlr = scratch((m_dom,), dtype=_T_af)
        tli = scratch((m_dom,), dtype=_T_af)
        for l0 in m_dom:
            tlr[l0] = 0.0
            tli[l0] = 0.0
        for ki in l2_sbox.dom[bi]:
            s = let(l2_sbox[bi, ki])
            slot = let(l2_slot[bi, ki])
            for l_i in m_dom:
                tlr[l_i] += reduce_sum(
                    m2l_r[slot, l_i, n] * mp_re[s, n]
                    - m2l_i[slot, l_i, n] * mp_im[s, n]
                    for n in m_dom
                )
                tli[l_i] += reduce_sum(
                    m2l_r[slot, l_i, n] * mp_im[s, n]
                    + m2l_i[slot, l_i, n] * mp_re[s, n]
                    for n in m_dom
                )
        for l1 in m_dom:
            lc_re[b, l1] += tlr[l1]
            lc_im[b, l1] += tli[l1]


# ---------------------------------------------------------------------------
# 6. Kernel Registry, Multi-Target Schedule Builders & Native-C Cache
# ---------------------------------------------------------------------------

_ADAPTIVE_FMM_KERNELS: dict[str, Any] = {
    "direct_p2p_3d": direct_p2p_3d_kernel,
    "direct_p2p_2d_laplace": direct_p2p_2d_laplace_kernel,
    "list1_p2p_3d_laplace_chg_pg2": list1_p2p_3d_laplace_chg_pg2_kernel,
    "list1_p2p_3d_laplace_full": list1_p2p_3d_laplace_full_kernel,
    "list1_p2p_3d_yukawa_ss_chg_pg2": list1_p2p_3d_yukawa_ss_chg_pg2_kernel,
    "list1_p2p_3d_yukawa_ss_full": list1_p2p_3d_yukawa_ss_full_kernel,
    "list1_p2p_3d_yukawa_exact_full": list1_p2p_3d_yukawa_exact_full_kernel,
    "list1_p2p_2d_laplace_chg_pg2": list1_p2p_2d_laplace_chg_pg2_kernel,
    "list1_p2p_2d_laplace_full": list1_p2p_2d_laplace_full_kernel,
    "fmm3d_p2m_laplace_chg": fmm3d_p2m_laplace_chg_kernel,
    "fmm3d_apply_diff_add": fmm3d_apply_diff_add_kernel,
    "fmm3d_p2m_yukawa_chg": fmm3d_p2m_yukawa_chg_kernel,
    "fmm3d_p2m_yukawa_full": fmm3d_p2m_yukawa_full_kernel,
    "fmm3d_m2m_level": fmm3d_m2m_level_kernel,
    "fmm3d_l2l_level": fmm3d_l2l_level_kernel,
    "fmm3d_wigner_rot": fmm3d_wigner_rot_kernel,
    "fmm3d_m2e_rad": fmm3d_m2e_rad_kernel,
    "fmm3d_m2e_az": fmm3d_m2e_az_kernel,
    "fmm3d_e2e_cone": fmm3d_e2e_cone_kernel,
    "fmm3d_e2l_az": fmm3d_e2l_az_kernel,
    "fmm3d_e2l_rad": fmm3d_e2l_rad_kernel,
    "fmm3d_list3_m2p": fmm3d_list3_m2p_kernel,
    "fmm3d_list4_p2l": fmm3d_list4_p2l_kernel,
    "fmm3d_diff_t_pack": fmm3d_diff_t_pack_kernel,
    "fmm3d_l2p_laplace_pg1": fmm3d_l2p_laplace_pg1_kernel,
    "fmm3d_l2p_laplace_pg2": fmm3d_l2p_laplace_pg2_kernel,
    "fmm3d_l2p_yukawa_pg2": fmm3d_l2p_yukawa_pg2_kernel,
    "lap2d_p2m": lap2d_p2m_kernel,
    "lap2d_list3_m2p": lap2d_list3_m2p_kernel,
    "lap2d_list4_p2l": lap2d_list4_p2l_kernel,
    "lap2d_l2p": lap2d_l2p_kernel,
    "bessel2d_m2m_l2l_level": bessel2d_m2m_l2l_level_kernel,
    "bessel2d_m2l_level": bessel2d_m2l_level_kernel,
}

_PAR_LOOP_BY_KIND: dict[str, str] = {
    "direct_p2p_3d": "i",
    "direct_p2p_2d_laplace": "i",
    "list1_p2p_3d_laplace_chg_pg2": "ta",
    "list1_p2p_3d_laplace_full": "ta",
    "list1_p2p_3d_yukawa_ss_chg_pg2": "ta",
    "list1_p2p_3d_yukawa_ss_full": "ta",
    "list1_p2p_3d_yukawa_exact_full": "ta",
    "list1_p2p_2d_laplace_chg_pg2": "li",
    "list1_p2p_2d_laplace_full": "li",
    "fmm3d_p2m_laplace_chg": "li",
    "fmm3d_apply_diff_add": "li",
    "fmm3d_p2m_yukawa_chg": "li",
    "fmm3d_p2m_yukawa_full": "li",
    "fmm3d_m2m_level": "bi",
    "fmm3d_l2l_level": "bi",
    "fmm3d_wigner_rot": "bi",
    "fmm3d_m2e_rad": "si",
    "fmm3d_m2e_az": "si",
    "fmm3d_e2e_cone": "ti",
    "fmm3d_e2l_az": "ti",
    "fmm3d_e2l_rad": "ti",
    "fmm3d_list3_m2p": "pid",
    "fmm3d_list4_p2l": "pid",
    "fmm3d_diff_t_pack": "li",
    "fmm3d_l2p_laplace_pg1": "li",
    "fmm3d_l2p_laplace_pg2": "li",
    "fmm3d_l2p_yukawa_pg2": "li",
    "lap2d_p2m": "li",
    "lap2d_list3_m2p": "ta",
    "lap2d_list4_p2l": "bi",
    "lap2d_l2p": "li",
    "bessel2d_m2m_l2l_level": "bi",
    "bessel2d_m2l_level": "bi",
}


def _specialize_adaptive_fmm_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    is_yukawa: bool = False,
    n_sq: int = 6,
    quad_id: int = 0,
) -> Any:
    """Specialize one adaptive FMM ``@kernel`` for dtype and static flags."""
    if kind not in _ADAPTIVE_FMM_KERNELS:
        raise ValueError(f"Unknown adaptive FMM kernel kind: {kind!r}")
    base = _ADAPTIVE_FMM_KERNELS[kind]
    dt = np.dtype(dtype_str)
    is_f64 = dt == np.dtype(np.float64)

    if kind == "direct_p2p_3d":
        return base.specialize(T_af=dt, is_yukawa=bool(is_yukawa))
    if kind in ("list1_p2p_3d_laplace_chg_pg2", "list1_p2p_3d_laplace_full"):
        return base.specialize(T_af=dt, is_f64=is_f64)
    if kind in ("list1_p2p_3d_yukawa_ss_chg_pg2", "list1_p2p_3d_yukawa_ss_full"):
        return base.specialize(T_af=dt, n_sq=int(n_sq))
    if kind in ("fmm3d_list3_m2p", "fmm3d_list4_p2l"):
        return base.specialize(T_af=dt, is_yukawa=bool(is_yukawa))
    if kind == "bessel2d_m2m_l2l_level":
        return base.specialize(T_af=dt, quad_id=int(quad_id))
    return base.specialize(T_af=dt)


def _apply_adaptive_fmm_assumptions(
    sched: Schedule,
    kern: Any,
    kind: str,
    *,
    target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge and OpenCL."""
    if kind in (
        "fmm3d_p2m_laplace_chg",
        "fmm3d_l2p_laplace_pg1",
        "fmm3d_l2p_laplace_pg2",
        "fmm3d_list3_m2p",
        "fmm3d_list4_p2l",
    ):
        cond = (kern.n_ord1_af == kern.n_ord_af + 1) & (kern.n_ord_af >= 1)
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= 34)
            if hasattr(kern, "n_sh_af"):
                cond = cond & (kern.n_sh_af <= 1225)
        return sched.assume(cond)
    if kind in (
        "fmm3d_p2m_yukawa_chg",
        "fmm3d_p2m_yukawa_full",
        "fmm3d_l2p_yukawa_pg2",
    ):
        cond = (
            (kern.n_ord1_af == kern.n_ord_af + 1)
            & (kern.n_ord_af >= 1)
            & (kern.n_mil_af >= kern.n_ord1_af)
        )
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= 34) & (kern.n_mil_af <= 160)
            if hasattr(kern, "n_sh_af"):
                cond = cond & (kern.n_sh_af <= 1225)
        return sched.assume(cond)
    if kind in ("fmm3d_m2m_level", "fmm3d_l2l_level"):
        if target == "opencl":
            return sched.assume(kern.n_sh_af <= 1225)
        return sched
    if kind in ("lap2d_p2m", "lap2d_list3_m2p", "lap2d_list4_p2l", "lap2d_l2p"):
        cond = (kern.n_ord1_af == kern.n_ord_af + 1) & (kern.n_ord_af >= 1)
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= 68)
        return sched.assume(cond)
    if kind == "bessel2d_m2l_level":
        if target == "opencl":
            return sched.assume(kern.n_m2d_af <= 135)
        return sched
    return sched


@lru_cache(maxsize=256)
def adaptive_fmm_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    is_yukawa: bool = False,
    n_sq: int = 6,
    quad_id: int = 0,
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule`."""
    kern = _specialize_adaptive_fmm_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        n_sq=n_sq,
        quad_id=quad_id,
    )
    sched = Schedule(kern, target=target)
    sched = _apply_adaptive_fmm_assumptions(sched, kern, kind, target=target)
    par_name = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


@lru_cache(maxsize=256)
def native_c_adaptive_fmm_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    is_yukawa: bool = False,
    n_sq: int = 6,
    quad_id: int = 0,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C adaptive FMM Loopty kernel."""
    kern = _specialize_adaptive_fmm_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        n_sq=n_sq,
        quad_id=quad_id,
    )
    par_name = _PAR_LOOP_BY_KIND[kind]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_adaptive_fmm_assumptions(s, kern, kind, target="c")
        if parallel:
            s = s.parallel(s.loop(par_name))
        return s.with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


# ---------------------------------------------------------------------------
# 7. Dense AOT Bundle & Non-Polyhedral / Special-Function External C Modules
# ---------------------------------------------------------------------------


def build_adaptive_fmm_aot_kernels(target: str = "c") -> dict[str, Schedule]:
    """Return dense checked Loopty AOT schedules for ``volumential._native``.

    All returned schedules are dense (zero ``Ragged``/``Fin`` element dtypes and
    zero ``assume`` predicates) so ``loopty.backends.aot.build_library`` compiles
    them cleanly for both ``target="c"`` (native ``.so``) and ``target="wasm"``.
    """
    eff_target = "c" if target in ("c", "native") else target
    specs: dict[str, Schedule] = {}

    def _make_dense_sched(kern: Any, par_loop: str) -> Schedule:
        s = Schedule(kern, target=eff_target)
        if eff_target == "c":
            s = s.parallel(s.loop(par_loop)).with_host_isa()
        elif eff_target == "opencl":
            s = s.on_groups(s.loop(par_loop), axis=0)
        return s

    specs["adaptive_direct_3d_lap"] = _make_dense_sched(
        _specialize_adaptive_fmm_kernel("direct_p2p_3d", "<f8", is_yukawa=False),
        "i",
    )
    specs["adaptive_direct_3d_yuk"] = _make_dense_sched(
        _specialize_adaptive_fmm_kernel("direct_p2p_3d", "<f8", is_yukawa=True),
        "i",
    )
    specs["adaptive_direct_2d_lap"] = _make_dense_sched(
        _specialize_adaptive_fmm_kernel("direct_p2p_2d_laplace", "<f8"),
        "i",
    )
    for qid in range(4):
        specs[f"adaptive_bessel2d_trans_q{qid}"] = _make_dense_sched(
            _specialize_adaptive_fmm_kernel(
                "bessel2d_m2m_l2l_level", "<f8", quad_id=qid
            ),
            "bi",
        )
    return specs


_ADAPTIVE_TREE_C_SOURCE: str = r"""
#if !defined(__wasm__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <time.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline double adaptive_tree_now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#elif !defined(__wasm__)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
#else
    return 0.0;
#endif
}

typedef struct {
    size_t used;
    size_t peak;
    size_t limit;
    int32_t oom_code;
} AdaptiveArenaTracker;

static void *adaptive_arena_alloc(AdaptiveArenaTracker *a, size_t nbytes) {
    if (nbytes == 0) nbytes = 1;
    if (a->used + nbytes > a->limit) {
        a->oom_code = -2;
        return NULL;
    }
    void *p = malloc(nbytes);
    if (!p) {
        a->oom_code = -1;
        return NULL;
    }
    a->used += nbytes;
    if (a->used > a->peak) a->peak = a->used;
    return p;
}

static void *adaptive_arena_calloc(
    AdaptiveArenaTracker *a, size_t count, size_t elem
) {
    size_t nbytes = count * elem;
    if (nbytes == 0) nbytes = 1;
    if (a->used + nbytes > a->limit) {
        a->oom_code = -2;
        return NULL;
    }
    void *p = calloc(count ? count : 1, elem ? elem : 1);
    if (!p) {
        a->oom_code = -1;
        return NULL;
    }
    a->used += nbytes;
    if (a->used > a->peak) a->peak = a->used;
    return p;
}

static void *adaptive_arena_realloc(
    AdaptiveArenaTracker *a, void *ptr, size_t old_bytes, size_t new_bytes
) {
    if (new_bytes == 0) new_bytes = 1;
    size_t next_used = (a->used >= old_bytes) ? (a->used - old_bytes) : 0;
    if (next_used + new_bytes > a->limit) {
        a->oom_code = -2;
        return NULL;
    }
    void *p = realloc(ptr, new_bytes);
    if (!p) {
        a->oom_code = -1;
        return NULL;
    }
    a->used = next_used + new_bytes;
    if (a->used > a->peak) a->peak = a->used;
    return p;
}

static void adaptive_arena_free(
    AdaptiveArenaTracker *a, void *ptr, size_t nbytes
) {
    if (ptr) {
        free(ptr);
        if (a->used >= nbytes) a->used -= nbytes;
        else a->used = 0;
    }
}

typedef struct {
    int32_t dim;
    int32_t same_src_tgt;
    int32_t n_src;
    int32_t n_tgt;
    int32_t n_boxes;
    int32_t n_leaves;
    int32_t max_depth;
    int32_t n_ch;

    int32_t *parent;
    int32_t *level;
    int32_t *children;
    uint8_t *is_leaf;
    int32_t *ix;
    int32_t *iy;
    int32_t *iz;
    double *cx;
    double *cy;
    double *cz;
    int32_t *level_box_starts;
    int32_t *leaf_boxes;
    int32_t *src_start;
    int32_t *src_end;
    int32_t *tgt_start;
    int32_t *tgt_end;
    int32_t *src_perm;
    int32_t *src_inv_perm;
    int32_t *tgt_perm;
    int32_t *tgt_inv_perm;
    double *sx_soa;
    double *sy_soa;
    double *sz_soa;
    double *tx_soa;
    double *ty_soa;
    double *tz_soa;

    int32_t *l1_offs;
    int32_t *l1_boxes;
    int32_t nnz_l1;
    int32_t *l2_offs;
    int32_t *l2_boxes;
    int32_t nnz_l2;
    int32_t *l3_offs;
    int32_t *l3_boxes;
    int32_t nnz_l3;
    int32_t *l4_offs;
    int32_t *l4_boxes;
    int32_t nnz_l4;

    double tree_build_s;
    double list_build_s;
    int64_t arena_bytes;
} AdaptiveTreeHandle;

static void adaptive_free_tree_handle(AdaptiveTreeHandle *h) {
    if (!h) return;
    free(h->parent);
    free(h->level);
    free(h->children);
    free(h->is_leaf);
    free(h->ix);
    free(h->iy);
    free(h->iz);
    free(h->cx);
    free(h->cy);
    free(h->cz);
    free(h->level_box_starts);
    free(h->leaf_boxes);
    free(h->src_start);
    free(h->src_end);
    free(h->tgt_start);
    free(h->tgt_end);
    free(h->src_perm);
    free(h->src_inv_perm);
    if (!h->same_src_tgt) {
        free(h->tgt_perm);
        free(h->tgt_inv_perm);
        free(h->tx_soa);
        free(h->ty_soa);
        free(h->tz_soa);
    }
    free(h->sx_soa);
    free(h->sy_soa);
    free(h->sz_soa);
    free(h->l1_offs);
    free(h->l1_boxes);
    free(h->l2_offs);
    free(h->l2_boxes);
    free(h->l3_offs);
    free(h->l3_boxes);
    free(h->l4_offs);
    free(h->l4_boxes);
    free(h);
}

static inline int32_t adaptive_boxes_adjacent(
    int32_t dim,
    int32_t la, int32_t ixa, int32_t iya, int32_t iza,
    int32_t lb, int32_t ixb, int32_t iyb, int32_t izb
) {
    if (la == lb) {
        int32_t dx = ixa - ixb;
        int32_t dy = iya - iyb;
        if (dx < -1 || dx > 1 || dy < -1 || dy > 1) return 0;
        if (dim == 3) {
            int32_t dz = iza - izb;
            if (dz < -1 || dz > 1) return 0;
        }
        return 1;
    }
    if (la < lb) {
        int32_t t;
        t = la; la = lb; lb = t;
        t = ixa; ixa = ixb; ixb = t;
        t = iya; iya = iyb; iyb = t;
        t = iza; iza = izb; izb = t;
    }
    int32_t sh = la - lb;
    int64_t bx0 = ((int64_t)ixb) << sh;
    int64_t bx1 = ((int64_t)(ixb + 1)) << sh;
    if ((int64_t)ixa < bx0 - 1 || (int64_t)ixa > bx1) return 0;
    int64_t by0 = ((int64_t)iyb) << sh;
    int64_t by1 = ((int64_t)(iyb + 1)) << sh;
    if ((int64_t)iya < by0 - 1 || (int64_t)iya > by1) return 0;
    if (dim == 3) {
        int64_t bz0 = ((int64_t)izb) << sh;
        int64_t bz1 = ((int64_t)(izb + 1)) << sh;
        if ((int64_t)iza < bz0 - 1 || (int64_t)iza > bz1) return 0;
    }
    return 1;
}

static int32_t adaptive_grow_box_arrays(
    AdaptiveArenaTracker *a,
    AdaptiveTreeHandle *h,
    int32_t *cap_ptr,
    int32_t needed
) {
    int32_t old_cap = *cap_ptr;
    if (needed <= old_cap) return 0;
    int32_t new_cap = old_cap > 0 ? old_cap : 64;
    while (new_cap < needed) {
        if (new_cap > 100000000) return -2;
        new_cap *= 2;
    }
    int32_t n_ch = h->n_ch;
    #define ADAPTIVE_GROW_FIELD(fld, type, mult) do { \
        type *tmp = (type *)adaptive_arena_realloc( \
            a, h->fld, (size_t)old_cap * (size_t)(mult) * sizeof(type), \
            (size_t)new_cap * (size_t)(mult) * sizeof(type) \
        ); \
        if (!tmp) return a->oom_code ? a->oom_code : -1; \
        h->fld = tmp; \
    } while (0)
    ADAPTIVE_GROW_FIELD(parent, int32_t, 1);
    ADAPTIVE_GROW_FIELD(level, int32_t, 1);
    ADAPTIVE_GROW_FIELD(children, int32_t, n_ch);
    ADAPTIVE_GROW_FIELD(is_leaf, uint8_t, 1);
    ADAPTIVE_GROW_FIELD(ix, int32_t, 1);
    ADAPTIVE_GROW_FIELD(iy, int32_t, 1);
    ADAPTIVE_GROW_FIELD(iz, int32_t, 1);
    ADAPTIVE_GROW_FIELD(cx, double, 1);
    ADAPTIVE_GROW_FIELD(cy, double, 1);
    ADAPTIVE_GROW_FIELD(cz, double, 1);
    ADAPTIVE_GROW_FIELD(src_start, int32_t, 1);
    ADAPTIVE_GROW_FIELD(src_end, int32_t, 1);
    ADAPTIVE_GROW_FIELD(tgt_start, int32_t, 1);
    ADAPTIVE_GROW_FIELD(tgt_end, int32_t, 1);
    #undef ADAPTIVE_GROW_FIELD
    *cap_ptr = new_cap;
    return 0;
}

int32_t adaptive_tree_build_handle(
    int32_t dim,
    int32_t n_src,
    int32_t n_tgt,
    int32_t same_src_tgt,
    const double *sx,
    const double *sy,
    const double *sz,
    const double *tx,
    const double *ty,
    const double *tz,
    double root_cx,
    double root_cy,
    double root_cz,
    double root_extent,
    int32_t max_leaf_size,
    int32_t max_level,
    int64_t max_memory_bytes,
    int64_t *handle_out
) {
    handle_out[0] = 0;
    double t0 = adaptive_tree_now_sec();

    AdaptiveArenaTracker arena;
    arena.used = 0;
    arena.peak = 0;
    arena.limit = (max_memory_bytes > 0) ? (size_t)max_memory_bytes
        : ((size_t)2 << 30);
    arena.oom_code = 0;

    AdaptiveTreeHandle *h = (AdaptiveTreeHandle *)calloc(
        1, sizeof(AdaptiveTreeHandle)
    );
    if (!h) return -1;
    h->dim = dim;
    h->same_src_tgt = same_src_tgt;
    h->n_src = n_src;
    h->n_tgt = same_src_tgt ? n_src : n_tgt;
    h->n_ch = (dim == 2) ? 4 : 8;

    int32_t cap = 256;
    if (n_src / (max_leaf_size > 0 ? max_leaf_size : 64) * 3 > cap) {
        cap = (n_src / (max_leaf_size > 0 ? max_leaf_size : 64)) * 3 + 64;
    }
    int32_t cur_cap = 0;
    if (adaptive_grow_box_arrays(&arena, h, &cur_cap, cap) != 0) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }

    h->src_perm = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(int32_t)
    );
    h->src_inv_perm = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(int32_t)
    );
    int32_t *tmp_src = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(int32_t)
    );
    int32_t *tmp_tgt = NULL;
    if (!h->src_perm || !h->src_inv_perm || !tmp_src) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(tmp_src);
        adaptive_free_tree_handle(h);
        return rc;
    }
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_src; ++i) h->src_perm[i] = i;

    if (same_src_tgt) {
        h->tgt_perm = h->src_perm;
        h->tgt_inv_perm = h->src_inv_perm;
    } else {
        h->tgt_perm = (int32_t *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(int32_t)
        );
        h->tgt_inv_perm = (int32_t *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(int32_t)
        );
        tmp_tgt = (int32_t *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(int32_t)
        );
        if (!h->tgt_perm || !h->tgt_inv_perm || !tmp_tgt) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            free(tmp_src);
            free(tmp_tgt);
            adaptive_free_tree_handle(h);
            return rc;
        }
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < n_tgt; ++i) h->tgt_perm[i] = i;
    }

    h->parent[0] = -1;
    h->level[0] = 0;
    for (int32_t q = 0; q < h->n_ch; ++q) h->children[q] = -1;
    h->is_leaf[0] = 0;
    h->ix[0] = 0; h->iy[0] = 0; h->iz[0] = 0;
    h->cx[0] = root_cx; h->cy[0] = root_cy; h->cz[0] = root_cz;
    h->src_start[0] = 0; h->src_end[0] = n_src;
    h->tgt_start[0] = 0; h->tgt_end[0] = h->n_tgt;
    h->n_boxes = 1;

    int32_t lvl_starts_buf[32];
    lvl_starts_buf[0] = 0;
    lvl_starts_buf[1] = 1;
    int32_t actual_max_depth = 0;

    for (int32_t lv = 0; lv <= max_level; ++lv) {
        int32_t b0 = lvl_starts_buf[lv];
        int32_t b1 = lvl_starts_buf[lv + 1];
        int32_t n_lv = b1 - b0;
        if (n_lv == 0) break;
        actual_max_depth = lv;

        if (lv == max_level) {
            for (int32_t b = b0; b < b1; ++b) h->is_leaf[b] = 1;
            lvl_starts_buf[lv + 2] = b1;
            break;
        }

        const int32_t n_ch = h->n_ch;
        int32_t *ch_s0 = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *ch_ns = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *ch_t0 = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *ch_nt = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *n_act = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv, sizeof(int32_t)
        );
        if (!ch_s0 || !ch_ns || !ch_t0 || !ch_nt || !n_act) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            free(ch_s0); free(ch_ns); free(ch_t0); free(ch_nt); free(n_act);
            free(tmp_src); free(tmp_tgt);
            adaptive_free_tree_handle(h);
            return rc;
        }

        #pragma omp parallel for schedule(dynamic, 4)
        for (int32_t li = 0; li < n_lv; ++li) {
            int32_t b = b0 + li;
            int32_t s0 = h->src_start[b], s1 = h->src_end[b];
            int32_t t0_b = h->tgt_start[b], t1_b = h->tgt_end[b];
            int32_t ns = s1 - s0;
            int32_t nt = t1_b - t0_b;
            if (ns <= max_leaf_size && nt <= max_leaf_size) {
                h->is_leaf[b] = 1;
                n_act[li] = 0;
                continue;
            }
            h->is_leaf[b] = 0;
            double cbx = h->cx[b], cby = h->cy[b], cbz = h->cz[b];
            int32_t scnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t tcnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t soff[8], toff[8];

            for (int32_t i = s0; i < s1; ++i) {
                int32_t pid = h->src_perm[i];
                int32_t q = (sx[pid] >= cbx ? 1 : 0) | (sy[pid] >= cby ? 2 : 0);
                if (dim == 3 && sz[pid] >= cbz) q |= 4;
                scnt[q]++;
            }
            int32_t acc = s0;
            for (int32_t q = 0; q < n_ch; ++q) {
                soff[q] = acc;
                ch_s0[li * n_ch + q] = acc;
                ch_ns[li * n_ch + q] = scnt[q];
                acc += scnt[q];
            }
            for (int32_t i = s0; i < s1; ++i) {
                int32_t pid = h->src_perm[i];
                int32_t q = (sx[pid] >= cbx ? 1 : 0) | (sy[pid] >= cby ? 2 : 0);
                if (dim == 3 && sz[pid] >= cbz) q |= 4;
                tmp_src[soff[q]++] = pid;
            }
            memcpy(h->src_perm + s0, tmp_src + s0, (size_t)ns * sizeof(int32_t));

            if (same_src_tgt) {
                for (int32_t q = 0; q < n_ch; ++q) {
                    ch_t0[li * n_ch + q] = ch_s0[li * n_ch + q];
                    ch_nt[li * n_ch + q] = ch_ns[li * n_ch + q];
                    tcnt[q] = scnt[q];
                }
            } else {
                for (int32_t i = t0_b; i < t1_b; ++i) {
                    int32_t pid = h->tgt_perm[i];
                    int32_t q = (tx[pid] >= cbx ? 1 : 0) | (ty[pid] >= cby ? 2 : 0);
                    if (dim == 3 && tz[pid] >= cbz) q |= 4;
                    tcnt[q]++;
                }
                int32_t tacc = t0_b;
                for (int32_t q = 0; q < n_ch; ++q) {
                    toff[q] = tacc;
                    ch_t0[li * n_ch + q] = tacc;
                    ch_nt[li * n_ch + q] = tcnt[q];
                    tacc += tcnt[q];
                }
                for (int32_t i = t0_b; i < t1_b; ++i) {
                    int32_t pid = h->tgt_perm[i];
                    int32_t q = (tx[pid] >= cbx ? 1 : 0) | (ty[pid] >= cby ? 2 : 0);
                    if (dim == 3 && tz[pid] >= cbz) q |= 4;
                    tmp_tgt[toff[q]++] = pid;
                }
                memcpy(h->tgt_perm + t0_b, tmp_tgt + t0_b, (size_t)nt
                    * sizeof(int32_t));
            }

            int32_t act = 0;
            for (int32_t q = 0; q < n_ch; ++q) {
                if (scnt[q] > 0 || tcnt[q] > 0) act++;
            }
            n_act[li] = act;
        }

        int32_t next_cnt = 0;
        for (int32_t li = 0; li < n_lv; ++li) next_cnt += n_act[li];

        if (next_cnt == 0) {
            adaptive_arena_free(
                &arena, ch_s0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(
                &arena, ch_ns, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(
                &arena, ch_t0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(
                &arena, ch_nt, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(&arena, n_act, (size_t)n_lv * sizeof(int32_t));
            lvl_starts_buf[lv + 2] = b1;
            break;
        }

        if (adaptive_grow_box_arrays(&arena, h, &cur_cap, b1 + next_cnt) != 0) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            free(ch_s0); free(ch_ns); free(ch_t0); free(ch_nt); free(n_act);
            free(tmp_src); free(tmp_tgt);
            adaptive_free_tree_handle(h);
            return rc;
        }

        double h_child = root_extent / (double)(1LL << (lv + 1));
        double half_c = 0.5 * h_child;
        int32_t cur_id = b1;
        for (int32_t li = 0; li < n_lv; ++li) {
            int32_t b = b0 + li;
            if (n_act[li] == 0) continue;
            for (int32_t q = 0; q < n_ch; ++q) {
                int32_t ns_q = ch_ns[li * n_ch + q];
                int32_t nt_q = ch_nt[li * n_ch + q];
                if (ns_q == 0 && nt_q == 0) continue;
                int32_t c = cur_id++;
                h->children[b * n_ch + q] = c;
                h->parent[c] = b;
                h->level[c] = lv + 1;
                h->is_leaf[c] = 0;
                for (int32_t k = 0; k < n_ch; ++k) h->children[c * n_ch + k] = -1;
                int32_t qx = q & 1;
                int32_t qy = (q >> 1) & 1;
                int32_t qz = (dim == 3) ? ((q >> 2) & 1) : 0;
                h->ix[c] = (h->ix[b] << 1) | qx;
                h->iy[c] = (h->iy[b] << 1) | qy;
                h->iz[c] = (dim == 3) ? ((h->iz[b] << 1) | qz) : 0;
                h->cx[c] = h->cx[b] + (qx ? half_c : -half_c);
                h->cy[c] = h->cy[b] + (qy ? half_c : -half_c);
                h->cz[c] = (dim == 3) ? (h->cz[b] + (qz ? half_c : -half_c)) : 0.0;
                h->src_start[c] = ch_s0[li * n_ch + q];
                h->src_end[c] = h->src_start[c] + ns_q;
                h->tgt_start[c] = ch_t0[li * n_ch + q];
                h->tgt_end[c] = h->tgt_start[c] + nt_q;
            }
        }
        h->n_boxes = cur_id;
        lvl_starts_buf[lv + 2] = cur_id;

        adaptive_arena_free(
            &arena, ch_s0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(
            &arena, ch_ns, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(
            &arena, ch_t0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(
            &arena, ch_nt, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(&arena, n_act, (size_t)n_lv * sizeof(int32_t));
    }

    adaptive_arena_free(&arena, tmp_src, (size_t)n_src * sizeof(int32_t));
    if (!same_src_tgt) {
        adaptive_arena_free(&arena, tmp_tgt, (size_t)n_tgt * sizeof(int32_t));
    }

    h->max_depth = actual_max_depth;
    h->level_box_starts = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(actual_max_depth + 2) * sizeof(int32_t)
    );
    if (!h->level_box_starts) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }
    for (int32_t lv = 0; lv <= actual_max_depth + 1; ++lv) {
        h->level_box_starts[lv] = lvl_starts_buf[lv];
    }

    int32_t n_leaves = 0;
    for (int32_t b = 0; b < h->n_boxes; ++b) {
        if (h->is_leaf[b]) n_leaves++;
    }
    h->n_leaves = n_leaves;
    h->leaf_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_leaves * sizeof(int32_t)
    );
    if (!h->leaf_boxes) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }
    int32_t lf_k = 0;
    for (int32_t b = 0; b < h->n_boxes; ++b) {
        if (h->is_leaf[b]) h->leaf_boxes[lf_k++] = b;
    }

    h->sx_soa = (double *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(double)
    );
    h->sy_soa = (double *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(double)
    );
    h->sz_soa = (dim == 3)
        ? (double *)adaptive_arena_alloc(&arena, (size_t)n_src * sizeof(double))
        : NULL;
    if (!h->sx_soa || !h->sy_soa || (dim == 3 && !h->sz_soa)) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_src; ++i) {
        int32_t orig = h->src_perm[i];
        h->src_inv_perm[orig] = i;
        h->sx_soa[i] = sx[orig];
        h->sy_soa[i] = sy[orig];
        if (dim == 3) h->sz_soa[i] = sz[orig];
    }
    if (same_src_tgt) {
        h->tx_soa = h->sx_soa;
        h->ty_soa = h->sy_soa;
        h->tz_soa = h->sz_soa;
    } else {
        h->tx_soa = (double *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(double)
        );
        h->ty_soa = (double *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(double)
        );
        h->tz_soa = (dim == 3)
            ? (double *)adaptive_arena_alloc(
                &arena, (size_t)n_tgt * sizeof(double)
            )
            : NULL;
        if (!h->tx_soa || !h->ty_soa || (dim == 3 && !h->tz_soa)) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            adaptive_free_tree_handle(h);
            return rc;
        }
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < n_tgt; ++i) {
            int32_t orig = h->tgt_perm[i];
            h->tgt_inv_perm[orig] = i;
            h->tx_soa[i] = tx[orig];
            h->ty_soa[i] = ty[orig];
            if (dim == 3) h->tz_soa[i] = tz[orig];
        }
    }

    double t1 = adaptive_tree_now_sec();
    h->tree_build_s = t1 - t0;

    const int32_t nb = h->n_boxes;
    const int32_t max_col_per_box = (dim == 2) ? 9 : 27;
    int32_t *col_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    int32_t *col_cnt = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *col_ids = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)nb * (size_t)max_col_per_box * sizeof(int32_t)
    );
    if (!col_offs || !col_cnt || !col_ids) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(col_offs); free(col_cnt); free(col_ids);
        adaptive_free_tree_handle(h);
        return rc;
    }
    col_offs[0] = 0;
    col_offs[1] = 1;
    col_cnt[0] = 1;
    col_ids[0] = 0;
    int32_t col_cursor = 1;

    for (int32_t lv = 1; lv <= actual_max_depth; ++lv) {
        int32_t b0 = h->level_box_starts[lv];
        int32_t b1 = h->level_box_starts[lv + 1];
        const int32_t n_ch = h->n_ch;

        #pragma omp parallel for schedule(static)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t p = h->parent[b];
            int32_t cs = col_offs[p], ce = col_offs[p + 1];
            int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
            int32_t cnt = 0;
            for (int32_t ci = cs; ci < ce; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    if (dx < -1 || dx > 1 || dy < -1 || dy > 1) continue;
                    if (dim == 3) {
                        int32_t dz = h->iz[c] - biz;
                        if (dz < -1 || dz > 1) continue;
                    }
                    cnt++;
                }
            }
            col_cnt[b] = cnt;
        }
        for (int32_t b = b0; b < b1; ++b) {
            col_offs[b] = col_cursor;
            col_cursor += col_cnt[b];
        }
        col_offs[b1] = col_cursor;

        #pragma omp parallel for schedule(static)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t p = h->parent[b];
            int32_t cs = col_offs[p], ce = col_offs[p + 1];
            int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
            int32_t dst = col_offs[b];
            for (int32_t ci = cs; ci < ce; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    if (dx < -1 || dx > 1 || dy < -1 || dy > 1) continue;
                    if (dim == 3) {
                        int32_t dz = h->iz[c] - biz;
                        if (dz < -1 || dz > 1) continue;
                    }
                    col_ids[dst++] = c;
                }
            }
        }
    }

    h->l1_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    h->l2_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    h->l3_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    h->l4_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    int32_t *c1 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *c2 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *c3 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *c4 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    if (!h->l1_offs || !h->l2_offs || !h->l3_offs || !h->l4_offs ||
        !c1 || !c2 || !c3 || !c4) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(col_offs); free(col_cnt); free(col_ids);
        free(c1); free(c2); free(c3); free(c4);
        adaptive_free_tree_handle(h);
        return rc;
    }

    const int32_t n_ch = h->n_ch;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t b = 0; b < nb; ++b) {
        if (h->tgt_end[b] <= h->tgt_start[b]) continue;
        int32_t lv = h->level[b];
        int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
        int32_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;

        if (lv >= 2) {
            int32_t p = h->parent[b];
            for (int32_t ci = col_offs[p]; ci < col_offs[p + 1]; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0 || h->src_end[c] <= h->src_start[c]) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    int32_t dz = (dim == 3) ? (h->iz[c] - biz) : 0;
                    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 &&
                        dz >= -1 && dz <= 1) continue;
                    n2++;
                }
            }
        }

        if (lv >= 1) {
            int32_t par = h->parent[b];
            int32_t plv = h->level[par];
            int32_t pix = h->ix[par], piy = h->iy[par], piz = h->iz[par];
            int32_t anc = par;
            while (anc >= 0) {
                for (int32_t ci = col_offs[anc]; ci < col_offs[anc + 1]; ++ci) {
                    int32_t u = col_ids[ci];
                    if (!h->is_leaf[u] || h->src_end[u] <= h->src_start[u]) continue;
                    int32_t adj_par = adaptive_boxes_adjacent(
                        dim, plv, pix, piy, piz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_par) continue;
                    int32_t adj_b = adaptive_boxes_adjacent(
                        dim, lv, bix, biy, biz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_b) n4++;
                    else if (h->is_leaf[b]) n1++;
                }
                anc = h->parent[anc];
            }
        }

        if (h->is_leaf[b]) {
            int32_t stack[512];
            for (int32_t ci = col_offs[b]; ci < col_offs[b + 1]; ++ci) {
                int32_t c = col_ids[ci];
                if (h->src_end[c] <= h->src_start[c]) continue;
                if (h->is_leaf[c]) {
                    n1++;
                } else {
                    int32_t sp = 0;
                    for (int32_t ch = 0; ch < n_ch; ++ch) {
                        int32_t d = h->children[c * n_ch + ch];
                        if (d >= 0 && h->src_end[d] > h->src_start[d]) {
                            stack[sp++] = d;
                        }
                    }
                    while (sp > 0) {
                        int32_t d = stack[--sp];
                        int32_t adj = adaptive_boxes_adjacent(
                            dim, lv, bix, biy, biz,
                            h->level[d], h->ix[d], h->iy[d], h->iz[d]
                        );
                        if (!adj) n3++;
                        else if (h->is_leaf[d]) n1++;
                        else {
                            for (int32_t ch = 0; ch < n_ch; ++ch) {
                                int32_t g = h->children[d * n_ch + ch];
                                if (g >= 0 && h->src_end[g] > h->src_start[g]) {
                                    stack[sp++] = g;
                                }
                            }
                        }
                    }
                }
            }
        }

        c1[b] = n1; c2[b] = n2; c3[b] = n3; c4[b] = n4;
    }

    for (int32_t b = 0; b < nb; ++b) {
        h->l1_offs[b + 1] = h->l1_offs[b] + c1[b];
        h->l2_offs[b + 1] = h->l2_offs[b] + c2[b];
        h->l3_offs[b + 1] = h->l3_offs[b] + c3[b];
        h->l4_offs[b + 1] = h->l4_offs[b] + c4[b];
    }
    h->nnz_l1 = h->l1_offs[nb];
    h->nnz_l2 = h->l2_offs[nb];
    h->nnz_l3 = h->l3_offs[nb];
    h->nnz_l4 = h->l4_offs[nb];

    adaptive_arena_free(&arena, c1, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(&arena, c2, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(&arena, c3, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(&arena, c4, (size_t)nb * sizeof(int32_t));

    h->l1_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l1 > 0 ? h->nnz_l1 : 1) * sizeof(int32_t)
    );
    h->l2_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l2 > 0 ? h->nnz_l2 : 1) * sizeof(int32_t)
    );
    h->l3_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l3 > 0 ? h->nnz_l3 : 1) * sizeof(int32_t)
    );
    h->l4_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l4 > 0 ? h->nnz_l4 : 1) * sizeof(int32_t)
    );
    if (!h->l1_boxes || !h->l2_boxes || !h->l3_boxes || !h->l4_boxes) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(col_offs); free(col_cnt); free(col_ids);
        adaptive_free_tree_handle(h);
        return rc;
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t b = 0; b < nb; ++b) {
        if (h->tgt_end[b] <= h->tgt_start[b]) continue;
        int32_t lv = h->level[b];
        int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
        int32_t p1 = h->l1_offs[b];
        int32_t p2 = h->l2_offs[b];
        int32_t p3 = h->l3_offs[b];
        int32_t p4 = h->l4_offs[b];

        if (lv >= 2) {
            int32_t p = h->parent[b];
            for (int32_t ci = col_offs[p]; ci < col_offs[p + 1]; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0 || h->src_end[c] <= h->src_start[c]) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    int32_t dz = (dim == 3) ? (h->iz[c] - biz) : 0;
                    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 &&
                        dz >= -1 && dz <= 1) continue;
                    h->l2_boxes[p2++] = c;
                }
            }
        }

        if (lv >= 1) {
            int32_t par = h->parent[b];
            int32_t plv = h->level[par];
            int32_t pix = h->ix[par], piy = h->iy[par], piz = h->iz[par];
            int32_t anc = par;
            while (anc >= 0) {
                for (int32_t ci = col_offs[anc]; ci < col_offs[anc + 1]; ++ci) {
                    int32_t u = col_ids[ci];
                    if (!h->is_leaf[u] || h->src_end[u] <= h->src_start[u]) continue;
                    int32_t adj_par = adaptive_boxes_adjacent(
                        dim, plv, pix, piy, piz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_par) continue;
                    int32_t adj_b = adaptive_boxes_adjacent(
                        dim, lv, bix, biy, biz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_b) h->l4_boxes[p4++] = u;
                    else if (h->is_leaf[b]) h->l1_boxes[p1++] = u;
                }
                anc = h->parent[anc];
            }
        }

        if (h->is_leaf[b]) {
            int32_t stack[512];
            for (int32_t ci = col_offs[b]; ci < col_offs[b + 1]; ++ci) {
                int32_t c = col_ids[ci];
                if (h->src_end[c] <= h->src_start[c]) continue;
                if (h->is_leaf[c]) {
                    h->l1_boxes[p1++] = c;
                } else {
                    int32_t sp = 0;
                    for (int32_t ch = 0; ch < n_ch; ++ch) {
                        int32_t d = h->children[c * n_ch + ch];
                        if (d >= 0 && h->src_end[d] > h->src_start[d]) {
                            stack[sp++] = d;
                        }
                    }
                    while (sp > 0) {
                        int32_t d = stack[--sp];
                        int32_t adj = adaptive_boxes_adjacent(
                            dim, lv, bix, biy, biz,
                            h->level[d], h->ix[d], h->iy[d], h->iz[d]
                        );
                        if (!adj) h->l3_boxes[p3++] = d;
                        else if (h->is_leaf[d]) h->l1_boxes[p1++] = d;
                        else {
                            for (int32_t ch = 0; ch < n_ch; ++ch) {
                                int32_t g = h->children[d * n_ch + ch];
                                if (g >= 0 && h->src_end[g] > h->src_start[g]) {
                                    stack[sp++] = g;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    adaptive_arena_free(&arena, col_offs, (size_t)(nb + 1) * sizeof(int32_t));
    adaptive_arena_free(&arena, col_cnt, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(
        &arena, col_ids, (size_t)nb * (size_t)max_col_per_box * sizeof(int32_t)
    );

    double t2 = adaptive_tree_now_sec();
    h->list_build_s = t2 - t1;
    h->arena_bytes = (int64_t)arena.peak;
    handle_out[0] = (int64_t)(uintptr_t)h;
    return 0;
}

void adaptive_tree_get_sizes(
    int64_t handle,
    int32_t *out_i32,
    double *out_f64,
    int64_t *out_arena_bytes
) {
    const AdaptiveTreeHandle *h = (const AdaptiveTreeHandle *)(uintptr_t)handle;
    out_i32[0] = h->n_boxes;
    out_i32[1] = h->n_leaves;
    out_i32[2] = h->max_depth;
    out_i32[3] = h->nnz_l1;
    out_i32[4] = h->nnz_l2;
    out_i32[5] = h->nnz_l3;
    out_i32[6] = h->nnz_l4;
    out_f64[0] = h->tree_build_s;
    out_f64[1] = h->list_build_s;
    out_arena_bytes[0] = h->arena_bytes;
}

void adaptive_tree_export_and_free(
    int64_t handle,
    int32_t *parent,
    int32_t *level,
    int32_t *children,
    int32_t *is_leaf,
    int32_t *coords_int,
    double *centers,
    int32_t *level_box_starts,
    int32_t *leaf_boxes,
    int32_t *src_start,
    int32_t *src_end,
    int32_t *tgt_start,
    int32_t *tgt_end,
    int32_t *src_perm,
    int32_t *src_inv_perm,
    int32_t *tgt_perm,
    int32_t *tgt_inv_perm,
    double *src_soa,
    double *tgt_soa,
    int32_t *l1_offs, int32_t *l1_boxes,
    int32_t *l2_offs, int32_t *l2_boxes,
    int32_t *l3_offs, int32_t *l3_boxes,
    int32_t *l4_offs, int32_t *l4_boxes
) {
    AdaptiveTreeHandle *h = (AdaptiveTreeHandle *)(uintptr_t)handle;
    const int32_t nb = h->n_boxes;
    const int32_t dim = h->dim;
    memcpy(parent, h->parent, (size_t)nb * sizeof(int32_t));
    memcpy(level, h->level, (size_t)nb * sizeof(int32_t));
    memcpy(children, h->children, (size_t)nb * (size_t)h->n_ch * sizeof(int32_t));
    for (int32_t b = 0; b < nb; ++b) {
        is_leaf[b] = (int32_t)h->is_leaf[b];
    }
    for (int32_t b = 0; b < nb; ++b) {
        coords_int[b * dim + 0] = h->ix[b];
        coords_int[b * dim + 1] = h->iy[b];
        centers[b * dim + 0] = h->cx[b];
        centers[b * dim + 1] = h->cy[b];
        if (dim == 3) {
            coords_int[b * dim + 2] = h->iz[b];
            centers[b * dim + 2] = h->cz[b];
        }
    }
    memcpy(
        level_box_starts,
        h->level_box_starts,
        (size_t)(h->max_depth + 2) * sizeof(int32_t)
    );
    memcpy(leaf_boxes, h->leaf_boxes, (size_t)h->n_leaves * sizeof(int32_t));
    memcpy(src_start, h->src_start, (size_t)nb * sizeof(int32_t));
    memcpy(src_end, h->src_end, (size_t)nb * sizeof(int32_t));
    memcpy(tgt_start, h->tgt_start, (size_t)nb * sizeof(int32_t));
    memcpy(tgt_end, h->tgt_end, (size_t)nb * sizeof(int32_t));
    memcpy(src_perm, h->src_perm, (size_t)h->n_src * sizeof(int32_t));
    memcpy(src_inv_perm, h->src_inv_perm, (size_t)h->n_src * sizeof(int32_t));
    memcpy(src_soa, h->sx_soa, (size_t)h->n_src * sizeof(double));
    memcpy(src_soa + h->n_src, h->sy_soa, (size_t)h->n_src * sizeof(double));
    if (dim == 3) {
        memcpy(
            src_soa + 2 * (size_t)h->n_src,
            h->sz_soa,
            (size_t)h->n_src * sizeof(double)
        );
    }
    if (!h->same_src_tgt) {
        memcpy(tgt_perm, h->tgt_perm, (size_t)h->n_tgt * sizeof(int32_t));
        memcpy(tgt_inv_perm, h->tgt_inv_perm, (size_t)h->n_tgt * sizeof(int32_t));
        memcpy(tgt_soa, h->tx_soa, (size_t)h->n_tgt * sizeof(double));
        memcpy(tgt_soa + h->n_tgt, h->ty_soa, (size_t)h->n_tgt * sizeof(double));
        if (dim == 3) {
            memcpy(
                tgt_soa + 2 * (size_t)h->n_tgt,
                h->tz_soa,
                (size_t)h->n_tgt * sizeof(double)
            );
        }
    }
    memcpy(l1_offs, h->l1_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l1 > 0) {
        memcpy(l1_boxes, h->l1_boxes, (size_t)h->nnz_l1 * sizeof(int32_t));
    }
    memcpy(l2_offs, h->l2_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l2 > 0) {
        memcpy(l2_boxes, h->l2_boxes, (size_t)h->nnz_l2 * sizeof(int32_t));
    }
    memcpy(l3_offs, h->l3_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l3 > 0) {
        memcpy(l3_boxes, h->l3_boxes, (size_t)h->nnz_l3 * sizeof(int32_t));
    }
    memcpy(l4_offs, h->l4_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l4 > 0) {
        memcpy(l4_boxes, h->l4_boxes, (size_t)h->nnz_l4 * sizeof(int32_t));
    }
    adaptive_free_tree_handle(h);
}
"""


_ADAPTIVE_BESSEL2D_SPECIAL_C_SOURCE: str = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double AF_K0_LO[17] = {
    1.21178026048336029e+00, -2.23565260569979912e-02, 7.73418115469336242e-04,
    -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
    2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
    -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
    9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
    5.32253979452648559e-16, 6.77562581205058730e-16
};
static const double AF_K0_HI[17] = {
    1.24399065086846194e+00, -9.17485269102552917e-03, 1.44455093177430681e-04,
    -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
    4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
    -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
    3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
    9.11035952560054845e-16, 5.11029127511285249e-16
};
static const double AF_K1_LO[17] = {
    1.38721567034869420e+00, 7.57198995319939422e-02, -1.44105155647541506e-03,
    6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
    -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
    4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
    -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
    1.25063358362186741e-15, 3.86945377700238388e-16
};
static const double AF_K1_HI[17] = {
    1.28189654171869516e+00, 2.83288781304973890e-02, -2.47537067390524840e-04,
    5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
    -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
    2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
    -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
    8.78382334188726827e-16, 4.55517976280027422e-16
};
static const double AF_H_S2[28] = {
    1.55033838013672105e-04, 4.28225240807438880e-03, 2.56296142551324553e-02,
    8.71928813879458836e-02, 2.20313989892874373e-01, 4.62747139562180332e-01,
    8.56294695852853116e-01, 1.44413377250267660e+00, 2.26797078663298368e+00,
    3.36517089381337575e+00, 4.76601159696936794e+00, 6.49120485602404163e+00,
    8.54981993335039903e+00, 1.09377205679742477e+01, 1.36366057722919241e+01,
    1.66137147578860578e+01, 1.98222246101477602e+01, 2.32023358853342216e+01,
    2.66830079166141658e+01, 3.01842739053916738e+01, 3.36200373804070551e+01,
    3.69012277185208220e+01, 3.99391743145039655e+01, 4.26490475960382298e+01,
    4.49532111746024228e+01, 4.67843343650731001e+01, 4.80881373555808409e+01,
    4.88258374149617822e+01
};
static const double AF_H_WS[28] = {
    3.19300384556674352e-02, 7.36463456171695396e-02, 1.12241119365467240e-01,
    1.42016553383304045e-01, 1.54737789106630108e-01, 1.43824403969025849e-01,
    1.10966469800132861e-01, 6.86372467999949165e-02, 3.28165996488834974e-02,
    1.17234127442774529e-02, 3.04296112993053623e-03, 5.62999331549861792e-04,
    7.36550764793106490e-05, 6.84627935632562241e-06, 4.60620926605125766e-07,
    2.31791582137979610e-08, 9.13943949046350366e-10, 2.99572883581621846e-11,
    8.75479752500078356e-13, 2.46715922743036143e-14, 7.29025077047311710e-16,
    2.46079965727367346e-17, 1.03142604929997742e-18, 5.79470735517306692e-20,
    4.64809289147657931e-21, 5.53483316995751383e-22, 9.65157659911883849e-23,
    1.99285182322151276e-23
};

static inline double af_eval_cheb16(const double *c, double u) {
    double b1 = 0.0, b2 = 0.0;
    for (int k = 16; k >= 1; --k) {
        double b0 = 2.0 * u * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return u * b1 - b2 + c[0];
}

static inline void af_bessel_k01(double x, double *k0_out, double *k1_out) {
    if (x <= 2.0) {
        const double euler = 0.57721566490153286061;
        double lx = log(0.5 * x) + euler;
        double y = 0.25 * x * x;
        double term = 1.0, i0 = 1.0, k0_s = 0.0, i1 = 1.0, k1_s = 1.0, hk = 0.0;
        for (int k = 1; k <= 14; ++k) {
            double inv_k = 1.0 / (double)k;
            hk += inv_k;
            double term_i0 = term * y * inv_k * inv_k;
            i0 += term_i0;
            k0_s += term_i0 * hk;
            double term_i1 = term_i0 / (double)(k + 1);
            i1 += term_i1;
            k1_s += term_i1 * (2.0 * hk + 1.0 / (double)(k + 1));
            term = term_i0;
            if (term_i0 < 1.0e-18) break;
        }
        *k0_out = -lx * i0 + k0_s;
        *k1_out = 1.0 / x + (0.5 * x) * (lx * i1 - 0.5 * k1_s);
        return;
    }
    if (x > 700.0) {
        *k0_out = 0.0;
        *k1_out = 0.0;
        return;
    }
    double sc = exp(-x) / sqrt(x);
    double inv_x2 = 2.0 / x;
    if (x <= 8.0) {
        double u = (inv_x2 - 0.625) * (1.0 / 0.375);
        *k0_out = sc * af_eval_cheb16(AF_K0_LO, u);
        *k1_out = sc * af_eval_cheb16(AF_K1_LO, u);
    } else {
        double u = (inv_x2 - 0.125) * 8.0;
        *k0_out = sc * af_eval_cheb16(AF_K0_HI, u);
        *k1_out = sc * af_eval_cheb16(AF_K1_HI, u);
    }
}

static inline void af_csqrt(double ar, double ai, double *rr, double *ri) {
    double mag = hypot(ar, ai);
    if (ar >= 0.0) {
        double u = sqrt(0.5 * (mag + ar));
        *rr = u;
        *ri = (u > 0.0) ? (0.5 * ai / u) : 0.0;
    } else {
        double v = sqrt(0.5 * (mag - ar));
        if (ai < 0.0) v = -v;
        *rr = (v != 0.0) ? (0.5 * ai / v) : 0.0;
        *ri = v;
    }
}

static inline void af_hankel1_01(
    double zr, double zi,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    double zmag = hypot(zr, zi);
    if (zmag <= 6.0) {
        const double euler = 0.57721566490153286061;
        const double two_over_pi = 2.0 / M_PI;
        double yr = -0.25 * (zr * zr - zi * zi);
        double yi = -0.5 * zr * zi;
        double tr = 1.0, ti = 0.0, j0r = 1.0, j0i = 0.0, s0r = 0.0, s0i = 0.0;
        double j1r = 1.0, j1i = 0.0, s1r = 1.0, s1i = 0.0, hk = 0.0;
        for (int k = 1; k <= 26; ++k) {
            double inv_k = 1.0 / (double)k;
            hk += inv_k;
            double nr = (tr * yr - ti * yi) * (inv_k * inv_k);
            double ni = (tr * yi + ti * yr) * (inv_k * inv_k);
            j0r += nr; j0i += ni;
            s0r += nr * hk; s0i += ni * hk;
            double inv_kp1 = 1.0 / (double)(k + 1);
            double n1r = nr * inv_kp1, n1i = ni * inv_kp1;
            j1r += n1r; j1i += n1i;
            double h_sum = 2.0 * hk + inv_kp1;
            s1r += n1r * h_sum; s1i += n1i * h_sum;
            tr = nr; ti = ni;
            if (fabs(tr) + fabs(ti) < 1.0e-18) break;
        }
        double J1r = 0.5 * (zr * j1r - zi * j1i);
        double J1i = 0.5 * (zr * j1i + zi * j1r);
        double lr = log(0.5 * zmag) + euler;
        double li = atan2(zi, zr);
        double y0r = two_over_pi * (lr * j0r - li * j0i - s0r);
        double y0i = two_over_pi * (lr * j0i + li * j0r - s0i);
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2, izi = -zi * inv_z2;
        double q1r = 0.25 * (zr * s1r - zi * s1i);
        double q1i = 0.25 * (zr * s1i + zi * s1r);
        double y1r = two_over_pi * (-izr + lr * J1r - li * J1i - q1r);
        double y1i = two_over_pi * (-izi + lr * J1i + li * J1r - q1i);
        *h0r = j0r - y0i; *h0i = j0i + y0r;
        *h1r = J1r - y1i; *h1i = J1i + y1r;
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double iz2r = 0.5 * zi * inv_z2, iz2i = 0.5 * zr * inv_z2;
    double sum0r = 0.0, sum0i = 0.0, sum1r = 0.0, sum1i = 0.0;
    for (int q = 0; q < 28; ++q) {
        double s2 = AF_H_S2[q], ws = AF_H_WS[q];
        double sr, si;
        af_csqrt(1.0 + s2 * iz2r, s2 * iz2i, &sr, &si);
        double inv_sm2 = 1.0 / (sr * sr + si * si);
        sum0r += ws * (sr * inv_sm2); sum0i += ws * (-si * inv_sm2);
        double ws2 = ws * s2;
        sum1r += ws2 * sr; sum1i += ws2 * si;
    }
    double sqr, sqi;
    af_csqrt((2.0 / M_PI) * zr * inv_z2, -(2.0 / M_PI) * zi * inv_z2, &sqr, &sqi);
    double em = exp(-zi);
    double ph0 = zr - 0.25 * M_PI;
    double e0r = em * cos(ph0), e0i = em * sin(ph0);
    double p0r = sqr * e0r - sqi * e0i, p0i = sqr * e0i + sqi * e0r;
    double c0 = 2.0 / sqrt(M_PI), c1 = 4.0 / sqrt(M_PI);
    *h0r = c0 * (p0r * sum0r - p0i * sum0i);
    *h0i = c0 * (p0r * sum0i + p0i * sum0r);
    *h1r = c1 * (p0i * sum1r + p0r * sum1i);
    *h1i = c1 * (p0i * sum1i - p0r * sum1r);
}

static inline void af_scaled_i_2d(int32_t p, double x, double s, double *rn) {
    if (x == 0.0) {
        rn[0] = 1.0;
        for (int32_t n = 1; n <= p; ++n) rn[n] = 0.0;
        return;
    }
    double x_over_s = x / s, s2 = s * s;
    int32_t n_start = p + 32;
    int32_t nx = (int32_t)ceil(x + 5.0 * sqrt(x > 1.0 ? x : 1.0) + 32.0);
    if (nx > n_start) n_start = nx;
    double q_next = 0.0, q_curr = 1.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) rn[n] = q_curr;
        double q_prev = (2.0 * (double)n / x_over_s) * q_curr + s2 * q_next;
        q_next = q_curr; q_curr = q_prev;
        if ((n & 15) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) rn[k] *= sc;
        }
    }
    rn[0] = q_curr;
    double sum_e = rn[0], sp = s;
    for (int32_t k = 1; k <= p; ++k) {
        sum_e += 2.0 * sp * rn[k];
        sp *= s;
    }
    double sc = exp(x) / sum_e;
    for (int32_t n = 0; n <= p; ++n) rn[n] *= sc;
}

static inline void af_scaled_k_2d(int32_t p, double x, double s, double *un) {
    double k0, k1;
    af_bessel_k01(x, &k0, &k1);
    un[0] = k0;
    if (p >= 1) un[1] = s * k1;
    double inv_xs = s / x, s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        un[n + 1] = s2 * un[n - 1] + (2.0 * (double)n * inv_xs) * un[n];
    }
}

static inline void af_scaled_j_2d_cplx(
    int32_t p, double zr, double zi, double s, double *rr, double *ri
) {
    double zmag = hypot(zr, zi);
    if (zmag == 0.0) {
        rr[0] = 1.0; ri[0] = 0.0;
        for (int32_t n = 1; n <= p; ++n) { rr[n] = 0.0; ri[n] = 0.0; }
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2, s2 = s * s;
    int32_t n_start = p + 36;
    int32_t nz = (int32_t)ceil(zmag + 5.0 * sqrt(zmag > 1.0 ? zmag : 1.0) + 36.0);
    if (nz > n_start) n_start = nz;
    double qnr = 0.0, qni = 0.0, qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { rr[n] = qcr; ri[n] = qci; }
        double fac = 2.0 * (double)n;
        double pr = fac * (szr * qcr - szi * qci) - s2 * qnr;
        double pi = fac * (szr * qci + szi * qcr) - s2 * qni;
        qnr = qcr; qni = qci; qcr = pr; qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { rr[k] *= sc; ri[k] *= sc; }
        }
    }
    rr[0] = qcr; ri[0] = qci;
    double nr = rr[0], ni = ri[0], s2m = s2;
    for (int32_t m = 2; m <= p; m += 2) {
        nr += 2.0 * s2m * rr[m];
        ni += 2.0 * s2m * ri[m];
        s2m *= s2;
    }
    double inv_n2 = 1.0 / (nr * nr + ni * ni);
    double scr = nr * inv_n2, sci = -ni * inv_n2;
    for (int32_t n = 0; n <= p; ++n) {
        double ar = rr[n], ai = ri[n];
        rr[n] = ar * scr - ai * sci;
        ri[n] = ar * sci + ai * scr;
    }
}

static inline void af_scaled_h1_2d_cplx(
    int32_t p, double zr, double zi, double s, double *ur, double *ui
) {
    double h0r, h0i, h1r, h1i;
    af_hankel1_01(zr, zi, &h0r, &h0i, &h1r, &h1i);
    ur[0] = h0r; ui[0] = h0i;
    if (p >= 1) { ur[1] = s * h1r; ui[1] = s * h1i; }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2, s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        double fac = 2.0 * (double)n;
        double ar = ur[n], ai = ui[n];
        ur[n + 1] = fac * (szr * ar - szi * ai) - s2 * ur[n - 1];
        ui[n + 1] = fac * (szr * ai + szi * ar) - s2 * ui[n - 1];
    }
}

static inline void af_p2p_2d_yuk_range(
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *q, const double *dx_d, const double *dy_d,
    double *pot, double *gx_out, double *gy_out
) {
    for (int32_t i = t0; i < t1; ++i) {
        double xi = tx[i], yi = ty[i];
        double up = 0.0, gx = 0.0, gy = 0.0;
        for (int32_t j = s0; j < s1; ++j) {
            double dx = xi - sx[j], dy = yi - sy[j];
            double r2 = dx * dx + dy * dy;
            if (r2 <= 0.0) continue;
            double r = sqrt(r2), inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
            double kr = kappa * r, k0, k1;
            af_bessel_k01(kr, &k0, &k1);
            double kk1_r = kappa * k1 * inv_r;
            double k2_fac = kappa * kappa * (k0 + (2.0 / kr) * k1) * inv_r2;
            if (has_chg) {
                double qj = q[j];
                up += qj * k0;
                if (pg == 2) { gx -= qj * kk1_r * dx; gy -= qj * kk1_r * dy; }
            }
            if (has_dip) {
                double dpx = dx_d[j], dpy = dy_d[j];
                double ddotr = dpx * dx + dpy * dy;
                up += kk1_r * ddotr;
                if (pg == 2) {
                    gx += kk1_r * dpx - k2_fac * ddotr * dx;
                    gy += kk1_r * dpy - k2_fac * ddotr * dy;
                }
            }
        }
        pot[i] += scale * up;
        if (pg == 2) { gx_out[i] += scale * gx; gy_out[i] += scale * gy; }
    }
}

static inline void af_p2p_2d_helm_range(
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    double k2r = kr_val * kr_val - ki_val * ki_val;
    double k2i = 2.0 * kr_val * ki_val;
    for (int32_t i = t0; i < t1; ++i) {
        double xi = tx[i], yi = ty[i];
        double upr = 0.0, upi = 0.0, gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
        for (int32_t j = s0; j < s1; ++j) {
            double dx = xi - sx[j], dy = yi - sy[j];
            double r2 = dx * dx + dy * dy;
            if (r2 <= 0.0) continue;
            double r = sqrt(r2), inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
            double zr = kr_val * r, zi = ki_val * r;
            double h0r, h0i, h1r, h1i;
            af_hankel1_01(zr, zi, &h0r, &h0i, &h1r, &h1i);
            double kh1r = (kr_val * h1r - ki_val * h1i) * inv_r;
            double kh1i = (kr_val * h1i + ki_val * h1r) * inv_r;
            double inv_z2 = 1.0 / (zr * zr + zi * zi);
            double t_r = 2.0 * zr * inv_z2, t_i = -2.0 * zi * inv_z2;
            double h2r = (t_r * h1r - t_i * h1i) - h0r;
            double h2i = (t_r * h1i + t_i * h1r) - h0i;
            double k2h2r = (k2r * h2r - k2i * h2i) * inv_r2;
            double k2h2i = (k2r * h2i + k2i * h2r) * inv_r2;
            if (has_chg) {
                double qjr = qr[j], qji = qi[j];
                upr += qjr * h0r - qji * h0i;
                upi += qjr * h0i + qji * h0r;
                if (pg == 2) {
                    double fr = -(qjr * kh1r - qji * kh1i);
                    double fi = -(qjr * kh1i + qji * kh1r);
                    gxr += fr * dx; gxi += fi * dx;
                    gyr += fr * dy; gyi += fi * dy;
                }
            }
            if (has_dip) {
                double dxr = dxr_d[j], dxi = dxi_d[j];
                double dyr = dyr_d[j], dyi = dyi_d[j];
                double ddr = dxr * dx + dyr * dy, ddi = dxi * dx + dyi * dy;
                upr += kh1r * ddr - kh1i * ddi;
                upi += kh1r * ddi + kh1i * ddr;
                if (pg == 2) {
                    double c2r = k2h2r * ddr - k2h2i * ddi;
                    double c2i = k2h2r * ddi + k2h2i * ddr;
                    gxr += (kh1r * dxr - kh1i * dxi) - c2r * dx;
                    gxi += (kh1r * dxi + kh1i * dxr) - c2i * dx;
                    gyr += (kh1r * dyr - kh1i * dyi) - c2r * dy;
                    gyi += (kh1r * dyi + kh1i * dyr) - c2i * dy;
                }
            }
        }
        pot_r[i] += sc_re * upr - sc_im * upi;
        pot_i[i] += sc_re * upi + sc_im * upr;
        if (pg == 2) {
            gxr_out[i] += sc_re * gxr - sc_im * gxi;
            gxi_out[i] += sc_re * gxi + sc_im * gxr;
            gyr_out[i] += sc_re * gyr - sc_im * gyi;
            gyi_out[i] += sc_re * gyi + sc_im * gyr;
        }
    }
}

void af_bessel2d_direct_p2p(
    int32_t is_helm, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *pot_r, double *pot_i,
    double *gxr, double *gxi, double *gyr, double *gyi
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_tgt; ++i) {
        if (!is_helm) {
            af_p2p_2d_yuk_range(
                has_chg, has_dip, pg, kr_val, sc_re, i, i + 1, 0, n_src,
                tx, ty, sx, sy, qr, dxr_d, dyr_d, pot_r, gxr, gyr
            );
        } else {
            af_p2p_2d_helm_range(
                has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                i, i + 1, 0, n_src, tx, ty, sx, sy,
                qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                pot_r, pot_i, gxr, gxi, gyr, gyi
            );
        }
    }
}

void af_bessel2d_list1_p2p(
    int32_t is_helm, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_leaves,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *pot_r, double *pot_i,
    double *gxr, double *gxi, double *gyr, double *gyi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t k = l1_offs[b]; k < l1_offs[b + 1]; ++k) {
            int32_t sb = l1_boxes[k];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            if (!is_helm) {
                af_p2p_2d_yuk_range(
                    has_chg, has_dip, pg, kr_val, sc_re, t0, t1, s0, s1,
                    tx, ty, sx, sy, qr, dxr_d, dyr_d, pot_r, gxr, gyr
                );
            } else {
                af_p2p_2d_helm_range(
                    has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                    t0, t1, s0, s1, tx, ty, sx, sy,
                    qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                    pot_r, pot_i, gxr, gxi, gyr, gyi
                );
            }
        }
    }
}

void af_bessel2d_p2m_stage(
    int32_t is_helm, int32_t p, int32_t has_chg, int32_t has_dip,
    double kr_val, double ki_val, int32_t n_leaves,
    const int32_t *leaf_boxes, const int32_t *level,
    const double *centers, const double *s_lvl,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *mp_re, double *mp_im
) {
    const int32_t n_m = 2 * p + 1;
    const double sign_p = is_helm ? -1.0 : 1.0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double rr[70], ri[70], cr[70], sr[70], fr[144], fi[144];
        double *mr = mp_re + (int64_t)b * n_m;
        double *mi = mp_im + (int64_t)b * n_m;
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy, rho = hypot(dx, dy);
            double c1 = (rho > 0.0) ? (dx / rho) : 1.0;
            double s1_a = (rho > 0.0) ? (dy / rho) : 0.0;
            cr[0] = 1.0; sr[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
            }
            if (!is_helm) {
                af_scaled_i_2d(p + 1, kr_val * rho, sb, rr);
                for (int32_t n = 0; n <= p + 1; ++n) ri[n] = 0.0;
            } else {
                af_scaled_j_2d_cplx(p + 1, kr_val * rho, ki_val * rho, sb, rr, ri);
            }
            int32_t off = p + 1;
            for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                int32_t an = n < 0 ? -n : n;
                double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                double er = cr[an], ei = (n >= 0) ? (-sr[an]) : sr[an];
                double br = sg * rr[an], bi = sg * ri[an];
                fr[n + off] = br * er - bi * ei;
                fi[n + off] = br * ei + bi * er;
            }
            if (has_chg) {
                double qjr = qr[i], qji = is_helm ? qi[i] : 0.0;
                for (int32_t n = -p; n <= p; ++n) {
                    mr[n + p] += qjr * fr[n + off] - qji * fi[n + off];
                    mi[n + p] += qjr * fi[n + off] + qji * fr[n + off];
                }
            }
            if (has_dip) {
                double dxr = dxr_d[i], dyr = dyr_d[i];
                double dxi = is_helm ? dxi_d[i] : 0.0;
                double dyi = is_helm ? dyi_d[i] : 0.0;
                double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                for (int32_t n = -p; n <= p; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                    int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                    double km_r = (am1 < an) ? kds_r : kms_r;
                    double km_i = (am1 < an) ? kds_i : kms_i;
                    double kp_r = (ap1 < an) ? kds_r : kms_r;
                    double kp_i = (ap1 < an) ? kds_i : kms_i;
                    double vmr = dpr_m * fr[n - 1 + off] - dpi_m * fi[n - 1 + off];
                    double vmi = dpr_m * fi[n - 1 + off] + dpi_m * fr[n - 1 + off];
                    double vpr = sign_p * (
                        dpr_p * fr[n + 1 + off] - dpi_p * fi[n + 1 + off]);
                    double vpi = sign_p * (
                        dpr_p * fi[n + 1 + off] + dpi_p * fr[n + 1 + off]);
                    mr[n + p] += (km_r * vmr - km_i * vmi)
                        + (kp_r * vpr - kp_i * vpi);
                    mi[n + p] += (km_r * vmi + km_i * vmr)
                        + (kp_r * vpi + kp_i * vpr);
                }
            }
        }
    }
}

void af_bessel2d_list3_m2p_stage(
    int32_t is_helm, int32_t p, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_leaves, int32_t l3_thresh,
    const int32_t *leaf_boxes, const int32_t *level,
    const double *centers, const double *s_lvl,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    const double *mp_re, const double *mp_im,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    const int32_t n_m = 2 * p + 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        double ur[70], ui[70], cr[70], sr[70], fr[144], fi[144];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= l3_thresh) {
                if (!is_helm) {
                    af_p2p_2d_yuk_range(
                        has_chg, has_dip, pg, kr_val, sc_re, t0, t1, s0, s1,
                        tx, ty, sx, sy, qr, dxr_d, dyr_d, pot_r, gxr_out, gyr_out
                    );
                } else {
                    af_p2p_2d_helm_range(
                        has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                        t0, t1, s0, s1, tx, ty, sx, sy,
                        qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                        pot_r, pot_i, gxr_out, gxi_out, gyr_out, gyi_out
                    );
                }
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double ss = s_lvl[level[s]], inv_ss = 1.0 / ss;
            double kds_r = 0.5 * kr_val * inv_ss, kds_i = 0.5 * ki_val * inv_ss;
            double kms_r = 0.5 * kr_val * ss, kms_i = 0.5 * ki_val * ss;
            const double *smr = mp_re + (int64_t)s * n_m;
            const double *smi = mp_im + (int64_t)s * n_m;
            for (int32_t i = t0; i < t1; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, r = hypot(dx, dy);
                double c1 = dx / r, s1_a = dy / r;
                cr[0] = 1.0; sr[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                    sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
                }
                if (!is_helm) {
                    af_scaled_k_2d(p + 1, kr_val * r, ss, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    af_scaled_h1_2d_cplx(p + 1, kr_val * r, ki_val * r, ss, ur, ui);
                }
                int32_t off = p + 1;
                for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                    double er = cr[an], ei = (n >= 0) ? sr[an] : -sr[an];
                    double br = sg * ur[an], bi = sg * ui[an];
                    fr[n + off] = br * er - bi * ei;
                    fi[n + off] = br * ei + bi * er;
                }
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                for (int32_t n = -p; n <= p; ++n) {
                    double mr = smr[n + p], mi = smi[n + p];
                    upr += mr * fr[n + off] - mi * fi[n + off];
                    upi += mr * fi[n + off] + mi * fr[n + off];
                    if (pg == 2) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                        int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                        double fm_r = (am1 > an) ? kds_r : kms_r;
                        double fm_i = (am1 > an) ? kds_i : kms_i;
                        double fp_r = (ap1 > an) ? kds_r : kms_r;
                        double fp_i = (ap1 > an) ? kds_i : kms_i;
                        double tmr = fm_r * fr[n - 1 + off] - fm_i * fi[n - 1 + off];
                        double tmi = fm_r * fi[n - 1 + off] + fm_i * fr[n - 1 + off];
                        double tpr = fp_r * fr[n + 1 + off] - fp_i * fi[n + 1 + off];
                        double tpi = fp_r * fi[n + 1 + off] + fp_i * fr[n + 1 + off];
                        double dxf_r = is_helm ? (tmr - tpr) : -(tmr + tpr);
                        double dxf_i = is_helm ? (tmi - tpi) : -(tmi + tpi);
                        double dyf_r = is_helm ? -(tmi + tpi) : -(tpi - tmi);
                        double dyf_i = is_helm ? (tmr + tpr) : (tpr - tmr);
                        gxr += mr * dxf_r - mi * dxf_i;
                        gxi += mr * dxf_i + mi * dxf_r;
                        gyr += mr * dyf_r - mi * dyf_i;
                        gyi += mr * dyf_i + mi * dyf_r;
                    }
                }
                pot_r[i] += sc_re * upr - sc_im * upi;
                if (is_helm) pot_i[i] += sc_re * upi + sc_im * upr;
                if (pg == 2) {
                    gxr_out[i] += sc_re * gxr - sc_im * gxi;
                    gyr_out[i] += sc_re * gyr - sc_im * gyi;
                    if (is_helm) {
                        gxi_out[i] += sc_re * gxi + sc_im * gxr;
                        gyi_out[i] += sc_re * gyi + sc_im * gyr;
                    }
                }
            }
        }
    }
}

void af_bessel2d_list4_p2l_stage(
    int32_t is_helm, int32_t p, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_boxes, int32_t l4_thresh,
    const int32_t *level, const int32_t *is_leaf,
    const double *centers, const double *s_lvl,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *lc_re, double *lc_im,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    const int32_t n_m = 2 * p + 1;
    const double sign_p = is_helm ? -1.0 : 1.0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (is_leaf[b] && (t1 - t0) <= l4_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                if (!is_helm) {
                    af_p2p_2d_yuk_range(
                        has_chg, has_dip, pg, kr_val, sc_re, t0, t1,
                        src_start[s], src_end[s], tx, ty, sx, sy,
                        qr, dxr_d, dyr_d, pot_r, gxr_out, gyr_out
                    );
                } else {
                    af_p2p_2d_helm_range(
                        has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                        t0, t1, src_start[s], src_end[s], tx, ty, sx, sy,
                        qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                        pot_r, pot_i, gxr_out, gxi_out, gyr_out, gyi_out
                    );
                }
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double ur[70], ui[70], cr[70], sr[70], hr[144], hi[144];
        double *tlr = lc_re + (int64_t)b * n_m;
        double *tli = lc_im + (int64_t)b * n_m;
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = bx - sx[j], dy = by - sy[j], R = hypot(dx, dy);
                double c1 = dx / R, s1_a = dy / R;
                cr[0] = 1.0; sr[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                    sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
                }
                if (!is_helm) {
                    af_scaled_k_2d(p + 1, kr_val * R, sb, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    af_scaled_h1_2d_cplx(p + 1, kr_val * R, ki_val * R, sb, ur, ui);
                }
                int32_t off = p + 1;
                for (int32_t m = -(p + 1); m <= p + 1; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    double sg = (is_helm && m < 0 && (am & 1)) ? -1.0 : 1.0;
                    double er = cr[am], ei = (m >= 0) ? sr[am] : -sr[am];
                    double br = sg * ur[am], bi = sg * ui[am];
                    hr[m + off] = br * er - bi * ei;
                    hi[m + off] = br * ei + bi * er;
                }
                if (has_chg) {
                    double qjr = qr[j], qji = is_helm ? qi[j] : 0.0;
                    for (int32_t l = -p; l <= p; ++l) {
                        int32_t al = l < 0 ? -l : l;
                        double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                        double vr = lsgn * hr[-l + off], vi = lsgn * hi[-l + off];
                        tlr[l + p] += qjr * vr - qji * vi;
                        tli[l + p] += qjr * vi + qji * vr;
                    }
                }
                if (has_dip) {
                    double dxr = dxr_d[j], dyr = dyr_d[j];
                    double dxi = is_helm ? dxi_d[j] : 0.0;
                    double dyi = is_helm ? dyi_d[j] : 0.0;
                    double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                    double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                    for (int32_t l = -p; l <= p; ++l) {
                        int32_t al = l < 0 ? -l : l;
                        double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                        int32_t m1 = 1 - l, m2 = -1 - l;
                        int32_t a1 = m1 < 0 ? -m1 : m1;
                        int32_t a2 = m2 < 0 ? -m2 : m2;
                        double f1r = (a1 > al) ? kds_r : kms_r;
                        double f1i = (a1 > al) ? kds_i : kms_i;
                        double f2r = (a2 > al) ? kds_r : kms_r;
                        double f2i = (a2 > al) ? kds_i : kms_i;
                        double t1r = dpr_m * hr[m1 + off] - dpi_m * hi[m1 + off];
                        double t1i = dpr_m * hi[m1 + off] + dpi_m * hr[m1 + off];
                        double t2r = sign_p * (
                            dpr_p * hr[m2 + off] - dpi_p * hi[m2 + off]);
                        double t2i = sign_p * (
                            dpr_p * hi[m2 + off] + dpi_p * hr[m2 + off]);
                        tlr[l + p] += lsgn * (
                            (f1r * t1r - f1i * t1i) + (f2r * t2r - f2i * t2i));
                        tli[l + p] += lsgn * (
                            (f1r * t1i + f1i * t1r) + (f2r * t2i + f2i * t2r));
                    }
                }
            }
        }
    }
}

void af_bessel2d_l2p_stage(
    int32_t is_helm, int32_t p, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_leaves,
    const int32_t *leaf_boxes, const int32_t *level,
    const double *centers, const double *s_lvl,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty,
    const double *lc_re, const double *lc_im,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    const int32_t n_m = 2 * p + 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = 0.5 * kr_val * inv_sb, kds_i = 0.5 * ki_val * inv_sb;
        double kms_r = 0.5 * kr_val * sb, kms_i = 0.5 * ki_val * sb;
        double rr[70], ri[70], cr[70], sr[70], fr[144], fi[144];
        const double *tlr = lc_re + (int64_t)b * n_m;
        const double *tli = lc_im + (int64_t)b * n_m;
        for (int32_t i = t0; i < t1; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, r = hypot(dx, dy);
            double c1 = (r > 0.0) ? (dx / r) : 1.0;
            double s1_a = (r > 0.0) ? (dy / r) : 0.0;
            cr[0] = 1.0; sr[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
            }
            if (!is_helm) {
                af_scaled_i_2d(p + 1, kr_val * r, sb, rr);
                for (int32_t n = 0; n <= p + 1; ++n) ri[n] = 0.0;
            } else {
                af_scaled_j_2d_cplx(p + 1, kr_val * r, ki_val * r, sb, rr, ri);
            }
            int32_t off = p + 1;
            for (int32_t l = -(p + 1); l <= p + 1; ++l) {
                int32_t al = l < 0 ? -l : l;
                double sg = (is_helm && l < 0 && (al & 1)) ? -1.0 : 1.0;
                double er = cr[al], ei = (l >= 0) ? sr[al] : -sr[al];
                double br = sg * rr[al], bi = sg * ri[al];
                fr[l + off] = br * er - bi * ei;
                fi[l + off] = br * ei + bi * er;
            }
            double upr = 0.0, upi = 0.0, gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
            for (int32_t l = -p; l <= p; ++l) {
                double lr = tlr[l + p], li_v = tli[l + p];
                upr += lr * fr[l + off] - li_v * fi[l + off];
                upi += lr * fi[l + off] + li_v * fr[l + off];
                if (pg == 2) {
                    int32_t al = l < 0 ? -l : l;
                    int32_t am1 = (l - 1) < 0 ? -(l - 1) : (l - 1);
                    int32_t ap1 = (l + 1) < 0 ? -(l + 1) : (l + 1);
                    double fm_r = (am1 < al) ? kds_r : kms_r;
                    double fm_i = (am1 < al) ? kds_i : kms_i;
                    double fp_r = (ap1 < al) ? kds_r : kms_r;
                    double fp_i = (ap1 < al) ? kds_i : kms_i;
                    double tmr = fm_r * fr[l - 1 + off] - fm_i * fi[l - 1 + off];
                    double tmi = fm_r * fi[l - 1 + off] + fm_i * fr[l - 1 + off];
                    double tpr = fp_r * fr[l + 1 + off] - fp_i * fi[l + 1 + off];
                    double tpi = fp_r * fi[l + 1 + off] + fp_i * fr[l + 1 + off];
                    double dxf_r = is_helm ? (tmr - tpr) : (tmr + tpr);
                    double dxf_i = is_helm ? (tmi - tpi) : (tmi + tpi);
                    double dyf_r = is_helm ? -(tmi + tpi) : -(tmi - tpi);
                    double dyf_i = is_helm ? (tmr + tpr) : (tmr - tpr);
                    gxr += lr * dxf_r - li_v * dxf_i;
                    gxi += lr * dxf_i + li_v * dxf_r;
                    gyr += lr * dyf_r - li_v * dyf_i;
                    gyi += lr * dyf_i + li_v * dyf_r;
                }
            }
            pot_r[i] += sc_re * upr - sc_im * upi;
            if (is_helm) pot_i[i] += sc_re * upi + sc_im * upr;
            if (pg == 2) {
                gxr_out[i] += sc_re * gxr - sc_im * gxi;
                gyr_out[i] += sc_re * gyr - sc_im * gyi;
                if (is_helm) {
                    gxi_out[i] += sc_re * gxi + sc_im * gxr;
                    gyi_out[i] += sc_re * gyi + sc_im * gyr;
                }
            }
        }
    }
}
"""


def build_adaptive_fmm_external_modules(
    target: str = "c",
) -> tuple[Any, ...]:
    """Return ``AOTExternalCModule`` tuple for tree builder & 2D Bessel helpers."""
    if target == "wasm":
        return ()
    from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule
    tree_funcs = (
        AOTExternalCFunc(
            name="adaptive_tree_build_handle",
            arg_names=(
                "dim",
                "n_src",
                "n_tgt",
                "same_src_tgt",
                "sx",
                "sy",
                "sz",
                "tx",
                "ty",
                "tz",
                "root_cx",
                "root_cy",
                "root_cz",
                "root_extent",
                "max_leaf_size",
                "max_level",
                "max_memory_bytes",
                "handle_out",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "int64",
                "int64 *",
            ),
            restype="int32",
            description="Dynamic-arena recursive adaptive tree + Lists 1-4.",
        ),
        AOTExternalCFunc(
            name="adaptive_tree_get_sizes",
            arg_names=("handle", "out_i32", "out_f64", "out_arena_bytes"),
            arg_dtypes=("int64", "int32 *", "double *", "int64 *"),
            restype="void",
            description="Query adaptive tree box/leaf/list sizes and build timings.",
        ),
        AOTExternalCFunc(
            name="adaptive_tree_export_and_free",
            arg_names=(
                "handle",
                "parent",
                "level",
                "children",
                "is_leaf",
                "coords_int",
                "centers",
                "level_box_starts",
                "leaf_boxes",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "src_perm",
                "src_inv_perm",
                "tgt_perm",
                "tgt_inv_perm",
                "src_soa",
                "tgt_soa",
                "l1_offs",
                "l1_boxes",
                "l2_offs",
                "l2_boxes",
                "l3_offs",
                "l3_boxes",
                "l4_offs",
                "l4_boxes",
            ),
            arg_dtypes=(
                "int64",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "double *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "double *",
                "double *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
            ),
            restype="void",
            description="Export adaptive tree arrays and free handle.",
        ),
    )

    bessel_funcs = (
        AOTExternalCFunc(
            name="af_bessel2d_direct_p2p",
            arg_names=(
                "is_helm",
                "has_chg",
                "has_dip",
                "pg",
                "kr_val",
                "ki_val",
                "sc_re",
                "sc_im",
                "n_src",
                "n_tgt",
                "sx",
                "sy",
                "tx",
                "ty",
                "qr",
                "qi",
                "dxr_d",
                "dxi_d",
                "dyr_d",
                "dyi_d",
                "pot_r",
                "pot_i",
                "gxr",
                "gxi",
                "gyr",
                "gyi",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            restype="void",
            description="2D Yukawa/Helmholtz direct P2P via K01/H01.",
        ),
        AOTExternalCFunc(
            name="af_bessel2d_list1_p2p",
            arg_names=(
                "is_helm",
                "has_chg",
                "has_dip",
                "pg",
                "kr_val",
                "ki_val",
                "sc_re",
                "sc_im",
                "n_leaves",
                "leaf_boxes",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "l1_offs",
                "l1_boxes",
                "sx",
                "sy",
                "tx",
                "ty",
                "qr",
                "qi",
                "dxr_d",
                "dxi_d",
                "dyr_d",
                "dyi_d",
                "pot_r",
                "pot_i",
                "gxr",
                "gxi",
                "gyr",
                "gyi",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            restype="void",
            description="2D Yukawa/Helmholtz List-1 P2P via K01/H01.",
        ),
        AOTExternalCFunc(
            name="af_bessel2d_p2m_stage",
            arg_names=(
                "is_helm",
                "p",
                "has_chg",
                "has_dip",
                "kr_val",
                "ki_val",
                "n_leaves",
                "leaf_boxes",
                "level",
                "centers",
                "s_lvl",
                "src_start",
                "src_end",
                "sx",
                "sy",
                "qr",
                "qi",
                "dxr_d",
                "dxi_d",
                "dyr_d",
                "dyi_d",
                "mp_re",
                "mp_im",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "int32",
                "double",
                "double",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
            ),
            restype="void",
            description="2D Yukawa/Helmholtz Graf P2M via scaled I_n/J_n.",
        ),
        AOTExternalCFunc(
            name="af_bessel2d_list3_m2p_stage",
            arg_names=(
                "is_helm",
                "p",
                "has_chg",
                "has_dip",
                "pg",
                "kr_val",
                "ki_val",
                "sc_re",
                "sc_im",
                "n_leaves",
                "l3_thresh",
                "leaf_boxes",
                "level",
                "centers",
                "s_lvl",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "l3_offs",
                "l3_boxes",
                "sx",
                "sy",
                "tx",
                "ty",
                "qr",
                "qi",
                "dxr_d",
                "dxi_d",
                "dyr_d",
                "dyi_d",
                "mp_re",
                "mp_im",
                "pot_r",
                "pot_i",
                "gxr_out",
                "gxi_out",
                "gyr_out",
                "gyi_out",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            restype="void",
            description="2D Yukawa/Helmholtz List-3 M2P via scaled K_n/H_n.",
        ),
        AOTExternalCFunc(
            name="af_bessel2d_list4_p2l_stage",
            arg_names=(
                "is_helm",
                "p",
                "has_chg",
                "has_dip",
                "pg",
                "kr_val",
                "ki_val",
                "sc_re",
                "sc_im",
                "n_boxes",
                "l4_thresh",
                "level",
                "is_leaf",
                "centers",
                "s_lvl",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "l4_offs",
                "l4_boxes",
                "sx",
                "sy",
                "tx",
                "ty",
                "qr",
                "qi",
                "dxr_d",
                "dxi_d",
                "dyr_d",
                "dyi_d",
                "lc_re",
                "lc_im",
                "pot_r",
                "pot_i",
                "gxr_out",
                "gxi_out",
                "gyr_out",
                "gyi_out",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            restype="void",
            description="2D Yukawa/Helmholtz List-4 P2L via scaled K_n/H_n.",
        ),
        AOTExternalCFunc(
            name="af_bessel2d_l2p_stage",
            arg_names=(
                "is_helm",
                "p",
                "pg",
                "kr_val",
                "ki_val",
                "sc_re",
                "sc_im",
                "n_leaves",
                "leaf_boxes",
                "level",
                "centers",
                "s_lvl",
                "tgt_start",
                "tgt_end",
                "tx",
                "ty",
                "lc_re",
                "lc_im",
                "pot_r",
                "pot_i",
                "gxr_out",
                "gxi_out",
                "gyr_out",
                "gyi_out",
            ),
            arg_dtypes=(
                "int32",
                "int32",
                "int32",
                "double",
                "double",
                "double",
                "double",
                "int32",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const int32 *",
                "const int32 *",
                "const double *",
                "const double *",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
            restype="void",
            description="2D Yukawa/Helmholtz Graf L2P via scaled I_n/J_n.",
        ),
    )

    return (
        AOTExternalCModule(
            name="adaptive_tree_builder",
            c_source=_ADAPTIVE_TREE_C_SOURCE,
            functions=tree_funcs,
            link_libs=("m",),
            description=(
                "Dynamic-arena recursive adaptive 2D quadtree / 3D octree "
                "and exact List-1/2/3/4 CSR builder."
            ),
        ),
        AOTExternalCModule(
            name="adaptive_bessel2d_special",
            c_source=_ADAPTIVE_BESSEL2D_SPECIAL_C_SOURCE,
            functions=bessel_funcs,
            link_libs=("m",),
            description=(
                "2D cylindrical Bessel/Hankel special-function P2P and "
                "P2M/List-3/List-4/L2P evaluators."
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 8. Cached Mathematical Lookup Tables & Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def wh8_and_xor8_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return read-only 8x8 Walsh--Hadamard (child-ordered) and XOR tables."""
    wh_raw = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1, 1, -1],
            [1, 1, -1, -1, 1, 1, -1, -1],
            [1, -1, -1, 1, 1, -1, -1, 1],
            [1, 1, 1, 1, -1, -1, -1, -1],
            [1, -1, 1, -1, -1, 1, -1, 1],
            [1, 1, -1, -1, -1, -1, 1, 1],
            [1, -1, -1, 1, -1, 1, 1, -1],
        ],
        dtype=np.float64,
    )
    wh8 = np.ascontiguousarray(
        wh_raw[:, [q ^ 7 for q in range(8)]], dtype=np.float64
    )
    xor8 = np.ascontiguousarray(
        np.array([[a ^ b for b in range(8)] for a in range(8)], dtype=np.int32)
    )
    wh8.setflags(write=False)
    xor8.setflags(write=False)
    return wh8, xor8


@lru_cache(maxsize=64)
def schmidt_adaptive_tables(order: int) -> dict[str, np.ndarray]:
    """Return read-only 2D Schmidt recurrence, index, and 2/2/1 diff tables."""
    from volumential.kernels.special_functions import (
        schmidt_diff_csr,
        schmidt_recurrence_tables,
    )

    p = int(order)
    p1 = p + 1
    n_sh = p1 * p1
    a_1d, b_1d, sec_c, sub_c = schmidt_recurrence_tables(p)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = schmidt_diff_csr(p)

    a_mat = np.zeros((p1, p1), dtype=np.float64)
    b_mat = np.zeros((p1, p1), dtype=np.float64)
    sec_shift = np.ascontiguousarray(sec_c[1:p1], dtype=np.float64)
    sh_cos = np.zeros((p1, p1), dtype=np.int32)
    sh_sin = np.zeros((p1, p1), dtype=np.int32)
    deg_of_sh = np.zeros(n_sh, dtype=np.int32)
    for n in range(p1):
        sh_cos[n, 0] = n * n
        deg_of_sh[n * n : (n + 1) * (n + 1)] = n
        for m in range(1, n + 1):
            base = n * n + 2 * m - 1
            sh_cos[n, m] = base
            sh_sin[n, m] = base + 1
        for m in range(n + 1):
            if n == m + 1:
                a_mat[n, m] = float(sub_c[m])
            elif n >= m + 2:
                idx_p = n * (n + 1) + m
                a_mat[n, m] = float(a_1d[idx_p])
                b_mat[n, m] = float(b_1d[idx_p])

    def _pack_csr2(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        c1 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        v1 = np.zeros(n_sh, dtype=np.float64)
        for r in range(n_sh):
            k0, k1 = int(offs[r]), int(offs[r + 1])
            if k1 > k0:
                c0[r] = int(cols[k0])
                v0[r] = float(vals[k0])
            if k1 > k0 + 1:
                c1[r] = int(cols[k0 + 1])
                v1[r] = float(vals[k0 + 1])
        return c0, c1, v0, v1

    def _pack_csr1(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        for r in range(n_sh):
            k0, k1 = int(offs[r]), int(offs[r + 1])
            if k1 > k0:
                c0[r] = int(cols[k0])
                v0[r] = float(vals[k0])
        return c0, v0

    def _pack_csr_t2(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        c1 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        v1 = np.zeros(n_sh, dtype=np.float64)
        cnt = np.zeros(n_sh, dtype=np.int32)
        for r in range(n_sh):
            for k in range(int(offs[r]), int(offs[r + 1])):
                col = int(cols[k])
                slot = int(cnt[col])
                if slot == 0:
                    c0[col] = r
                    v0[col] = float(vals[k])
                else:
                    c1[col] = r
                    v1[col] = float(vals[k])
                cnt[col] = slot + 1
        return c0, c1, v0, v1

    def _pack_csr_t1(
        offs: np.ndarray, cols: np.ndarray, vals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c0 = np.zeros(n_sh, dtype=np.int32)
        v0 = np.zeros(n_sh, dtype=np.float64)
        for r in range(n_sh):
            for k in range(int(offs[r]), int(offs[r + 1])):
                col = int(cols[k])
                c0[col] = r
                v0[col] = float(vals[k])
        return c0, v0

    dx_c0, dx_c1, dx_v0, dx_v1 = _pack_csr2(ox, cx_d, vx)
    dy_c0, dy_c1, dy_v0, dy_v1 = _pack_csr2(oy, cy_d, vy)
    dz_c0, dz_v0 = _pack_csr1(oz, cz_d, vz)
    dxt_c0, dxt_c1, dxt_v0, dxt_v1 = _pack_csr_t2(ox, cx_d, vx)
    dyt_c0, dyt_c1, dyt_v0, dyt_v1 = _pack_csr_t2(oy, cy_d, vy)
    dzt_c0, dzt_v0 = _pack_csr_t1(oz, cz_d, vz)

    inv_2n3 = np.ascontiguousarray(
        1.0 / (2.0 * np.arange(p1, dtype=np.float64) + 3.0)
    )
    k_coef = np.ascontiguousarray(
        1.0
        / (
            (2.0 * np.arange(1, p + 1, dtype=np.float64) + 1.0)
            * (2.0 * np.arange(1, p + 1, dtype=np.float64) - 1.0)
        )
    )
    w_col_idx = np.zeros((n_sh, 2 * p + 1), dtype=np.int32)
    for n in range(p1):
        s0 = n * n
        w = 2 * n + 1
        cols_n = np.arange(s0, s0 + w, dtype=np.int32)
        w_col_idx[s0 : s0 + w, :w] = cols_n[None, :]

    tbls = {
        "a_mat": a_mat,
        "b_mat": b_mat,
        "sec_shift": sec_shift,
        "sh_cos": sh_cos,
        "sh_sin": sh_sin,
        "deg_of_sh": deg_of_sh,
        "inv_2n3": inv_2n3,
        "k_coef": k_coef,
        "w_col_idx": w_col_idx,
        "dx_c0": dx_c0,
        "dx_c1": dx_c1,
        "dx_v0": dx_v0,
        "dx_v1": dx_v1,
        "dy_c0": dy_c0,
        "dy_c1": dy_c1,
        "dy_v0": dy_v0,
        "dy_v1": dy_v1,
        "dz_c0": dz_c0,
        "dz_v0": dz_v0,
        "dxt_c0": dxt_c0,
        "dxt_c1": dxt_c1,
        "dxt_v0": dxt_v0,
        "dxt_v1": dxt_v1,
        "dyt_c0": dyt_c0,
        "dyt_c1": dyt_c1,
        "dyt_v0": dyt_v0,
        "dyt_v1": dyt_v1,
        "dzt_c0": dzt_c0,
        "dzt_v0": dzt_v0,
    }
    for arr in tbls.values():
        arr.setflags(write=False)
    return tbls


@lru_cache(maxsize=64)
def miller_3d_cf_coefs(n_mil: int) -> np.ndarray:
    """Return read-only ``1 / ((2k + 3)(2k + 5))`` for ``k = 0 .. n_mil - 1``."""
    k = np.arange(max(1, int(n_mil)), dtype=np.float64)
    c = np.ascontiguousarray(1.0 / ((2.0 * k + 3.0) * (2.0 * k + 5.0)))
    c.setflags(write=False)
    return c


@lru_cache(maxsize=64)
def pascal_binom_table(order: int) -> np.ndarray:
    """Return read-only Pascal binomial table of shape ``(2*p + 2, 2*p + 2)``."""
    bn = 2 * int(order) + 2
    b = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        b[n, 0] = 1.0
        for k in range(1, n + 1):
            b[n, k] = b[n - 1, k - 1] + b[n - 1, k]
    b.setflags(write=False)
    return b


@lru_cache(maxsize=64)
def alt_sign_table(order: int) -> np.ndarray:
    """Return read-only ``(-1)^k`` for ``k = 0 .. order``."""
    k = np.arange(int(order) + 1, dtype=np.int32)
    s = np.ascontiguousarray(np.where((k & 1) == 0, 1.0, -1.0), dtype=np.float64)
    s.setflags(write=False)
    return s


def select_yukawa_squaring_steps(max_kr: float) -> int:
    """Choose scaling-and-squaring steps ``n_sq`` so ``max_kr / 2^n_sq <= 0.125``."""
    if max_kr <= 0.0:
        return 6
    if max_kr > 64.0:
        return 0
    if max_kr <= 8.0:
        return 6
    if max_kr <= 32.0:
        return 8
    return 9


def compute_miller_start(order: int, max_z: float) -> int:
    """Return safe starting index ``n_mil`` for overflow-free 3D Bessel CF."""
    n_start = int(order) + 32
    if max_z > 0.0:
        nz = math.ceil(max_z + 4.5 * math.sqrt(max(max_z, 1.0)) + 28.0)
        n_start = max(n_start, nz)
    return max(int(order) + 2, n_start)


__all__ = [
    "P2P_TILE_WIDTH",
    "_ADAPTIVE_FMM_KERNELS",
    "adaptive_fmm_schedule",
    "alt_sign_table",
    "bessel2d_m2l_level_kernel",
    "bessel2d_m2m_l2l_level_kernel",
    "build_adaptive_fmm_aot_kernels",
    "build_adaptive_fmm_external_modules",
    "compute_miller_start",
    "direct_p2p_2d_laplace_kernel",
    "direct_p2p_3d_kernel",
    "fmm3d_apply_diff_add_kernel",
    "fmm3d_diff_t_pack_kernel",
    "fmm3d_e2e_cone_kernel",
    "fmm3d_e2l_az_kernel",
    "fmm3d_e2l_rad_kernel",
    "fmm3d_l2l_level_kernel",
    "fmm3d_l2p_laplace_pg1_kernel",
    "fmm3d_l2p_laplace_pg2_kernel",
    "fmm3d_l2p_yukawa_pg2_kernel",
    "fmm3d_list3_m2p_kernel",
    "fmm3d_list4_p2l_kernel",
    "fmm3d_m2e_az_kernel",
    "fmm3d_m2e_rad_kernel",
    "fmm3d_m2m_level_kernel",
    "fmm3d_p2m_laplace_chg_kernel",
    "fmm3d_p2m_yukawa_chg_kernel",
    "fmm3d_p2m_yukawa_full_kernel",
    "fmm3d_wigner_rot_kernel",
    "lap2d_l2p_kernel",
    "lap2d_list3_m2p_kernel",
    "lap2d_list4_p2l_kernel",
    "lap2d_p2m_kernel",
    "list1_p2p_2d_laplace_chg_pg2_kernel",
    "list1_p2p_2d_laplace_full_kernel",
    "list1_p2p_3d_laplace_chg_pg2_kernel",
    "list1_p2p_3d_laplace_full_kernel",
    "list1_p2p_3d_yukawa_exact_full_kernel",
    "list1_p2p_3d_yukawa_ss_chg_pg2_kernel",
    "list1_p2p_3d_yukawa_ss_full_kernel",
    "miller_3d_cf_coefs",
    "native_c_adaptive_fmm_kernel",
    "pascal_binom_table",
    "schmidt_adaptive_tables",
    "select_yukawa_squaring_steps",
    "wh8_and_xor8_tables",
]
