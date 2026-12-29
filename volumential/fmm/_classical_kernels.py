# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Idiomatic Loopty kernels and AOT bundle builders for ``classical_kernels_native``.

Provides precision-generic (``float32``/``float64``) and multi-target
(Native-C, OpenCL, WebAssembly) Loopty ``@kernel`` definitions, checked
:class:`~loopty.Schedule` builders, and ``volumential._native`` AOT bundle
factories replacing the legacy raw C99 shared-library harness in
:mod:`volumential.fmm.classical_kernels_native`.

Covers:

1. Direct and List-1 SIMD-tiled P2P with full Hessians (``pg = 1, 2, 3``) for
   2D/3D Laplace, Yukawa, and Helmholtz;
2. Direct and List-1 SIMD-tiled P2P for 3D Stokes, 3D Maxwell (physical
   ``(E, H)`` and ``emfmm3d`` ``(E, curl E, div E)``), 2D Stokes, and 2D
   Biharmonic (scalar ``r^2 log r`` and complex Goursat ``bhfmm2d``);
3. 3D Laplace/Yukawa/Helmholtz far-field stages (L2P, List-3 M2P, List-4 P2L,
   Walsh-Hadamard octant M2M/L2L, Wigner axis rotation, E2E/E2L); and
4. 2D Laplace, Cauchy, and Bessel far-field stages (P2M, M2M, M2L, L2L, L2P).

Special-function / complex-Miller-recurrence helpers (2D ``K0/K1``, complex
``H0/H1``, scaled 2D ``I/K/J/H``, and 3D complex spherical Bessel ``j/h`` +
9-CSR-diff evaluators) are bundled transparently via
:class:`~loopty.backends.aot.AOTExternalCModule` with honest
``"external-c-unverified"`` manifest provenance and SHA-256 verification.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Ragged,
    Schedule,
    dims,
    kernel,
    let,
    scratch,
)
from loopty.math import cos, exp, log, sin, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


#: Register-resident FP64 SIMD tile width (4 x float64 = 1 AVX2 YMM register).
P2P_TILE_WIDTH: int = 4

(
    _nd_cl,
    _n_tt_cl,
    _n_st_cl,
    _n_src_cl,
    _n_tgt_cl,
    _n_bx_cl,
    _n_lv_cl,
    _n_sh_cl,
    _n_ord1_cl,
    _n_bn_cl,
    _n_m_cl,
    _n_lam_cl,
    _n_ch_cl,
    _n_ch_re_cl,
    _n_ch_im_cl,
    _n_ke_cl,
    _n_ko_cl,
    _n_act_s_cl,
    _n_act_t_cl,
    _n_bt_cl,
    _n_cpos_cl,
    _n_cneg_cl,
    _n_bw_cl,
    _n_exp_cl,
    _n_pr_cl,
    _n_c_cl,
) = dims(
    "nd_cl n_tt_cl n_st_cl n_src_cl n_tgt_cl n_bx_cl n_lv_cl "
    "n_sh_cl n_ord1_cl n_bn_cl n_m_cl n_lam_cl n_ch_cl "
    "n_ch_re_cl n_ch_im_cl n_ke_cl n_ko_cl n_act_s_cl n_act_t_cl n_bt_cl "
    "n_cpos_cl n_cneg_cl n_bw_cl n_exp_cl n_pr_cl n_c_cl"
)
_l1_nbr_cl = Ragged("l1_nbr_cl")
_l2_nbr_cl = Ragged("l2_nbr_cl")
_leaf_pts_cl = Ragged("leaf_pts_cl")
_chunk_pts_cl = Ragged("chunk_pts_cl")
_chunk_nbrs_cl = Ragged("chunk_nbrs_cl")
_pos_nbr_cl = Ragged("pos_nbr_cl")
_neg_nbr_cl = Ragged("neg_nbr_cl")
_ring_m_cl = Ragged("ring_m_cl")
_w_row_cl = Ragged("w_row_cl")
_T_cl = DType("T_cl")

_W = P2P_TILE_WIDTH


# ---------------------------------------------------------------------------
# 1. Dense LIR-AOT Direct P2P Kernels (W = 4 SIMD-tiled, 2D & 3D)
# ---------------------------------------------------------------------------


@kernel
def direct_2d_laplace_pg3_kernel(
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
):
    """SIMD-tiled 2D Laplace direct P2P with packed ``(q, dpx, dpy)`` and Hessian."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            r2_b = scratch((Fin[_W],), dtype=_T_cl)
            ir2_b = scratch((Fin[_W],), dtype=_T_cl)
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
                    ir2_b[i] = where(r2_b[i] > 0.0, 1.0, 0.0) / where(
                        r2_b[i] > 0.0, r2_b[i], 1.0
                    )
                    a2_b[i] = -2.0 * ir2_b[i] * ir2_b[i]
                    if has_chg:
                        qj = src_den[d, 0, j]
                        acc[0, i] += (
                            qj
                            * 0.5
                            * where(r2_b[i] > 0.0, 1.0, 0.0)
                            * log(where(r2_b[i] > 0.0, r2_b[i], 1.0))
                        )
                        if pg >= 2:
                            acc[1, i] += qj * ir2_b[i] * dx_b[i]
                            acc[2, i] += qj * ir2_b[i] * dy_b[i]
                        if pg == 3:
                            acc[3, i] += qj * (ir2_b[i] + a2_b[i] * dx_b[i] * dx_b[i])
                            acc[4, i] += qj * (a2_b[i] * dx_b[i] * dy_b[i])
                            acc[5, i] += qj * (ir2_b[i] + a2_b[i] * dy_b[i] * dy_b[i])
                    if has_dip:
                        px = src_den[d, 1, j]
                        py = src_den[d, 2, j]
                        al_b[i] = px * dx_b[i] + py * dy_b[i]
                        acc[0, i] -= ir2_b[i] * al_b[i]
                        if pg >= 2:
                            acc[1, i] -= ir2_b[i] * px + a2_b[i] * al_b[i] * dx_b[i]
                            acc[2, i] -= ir2_b[i] * py + a2_b[i] * al_b[i] * dy_b[i]
                        if pg == 3:
                            a3 = 8.0 * ir2_b[i] * ir2_b[i] * ir2_b[i]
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
def direct_3d_real_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_src_cl], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    kappa: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = False,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """SIMD-tiled 3D Laplace/Yukawa direct P2P with packed ``(q, dx, dy, dz)``."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            dx_b = scratch((Fin[_W],), dtype=_T_cl)
            dy_b = scratch((Fin[_W],), dtype=_T_cl)
            dz_b = scratch((Fin[_W],), dtype=_T_cl)
            r_b = scratch((Fin[_W],), dtype=_T_cl)
            ir_b = scratch((Fin[_W],), dtype=_T_cl)
            a0_b = scratch((Fin[_W],), dtype=_T_cl)
            a1_b = scratch((Fin[_W],), dtype=_T_cl)
            a2_b = scratch((Fin[_W],), dtype=_T_cl)
            a3_b = scratch((Fin[_W],), dtype=_T_cl)
            al_b = scratch((Fin[_W],), dtype=_T_cl)
            for c0 in Fin.loop(10):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for j in sx.dom:
                for i in Fin.loop(_W):
                    dx_b[i] = tx[ta, i] - sx[j]
                    dy_b[i] = ty[ta, i] - sy[j]
                    dz_b[i] = tz[ta, i] - sz[j]
                    r2 = dx_b[i] * dx_b[i] + dy_b[i] * dy_b[i] + dz_b[i] * dz_b[i]
                    r_b[i] = sqrt(where(r2 > 0.0, r2, 1.0))
                    ir_b[i] = where(r2 > 0.0, 1.0, 0.0) / r_b[i]
                    ir2 = ir_b[i] * ir_b[i]
                    if not is_yukawa:
                        a0_b[i] = ir_b[i]
                        a1_b[i] = -a0_b[i] * ir2
                        a2_b[i] = -3.0 * a1_b[i] * ir2
                        if has_dip and pg == 3:
                            a3_b[i] = -5.0 * a2_b[i] * ir2
                    else:
                        kr = kappa * r_b[i]
                        em = exp(-kr)
                        a0_b[i] = em * ir_b[i]
                        a1_b[i] = -(1.0 + kr) * a0_b[i] * ir2
                        a2_b[i] = (3.0 + 3.0 * kr + kr * kr) * a0_b[i] * ir2 * ir2
                        if has_dip and pg == 3:
                            a3_b[i] = (
                                -(15.0 + 15.0 * kr + 6.0 * kr * kr + kr * kr * kr)
                                * a0_b[i]
                                * ir2
                                * ir2
                                * ir2
                            )
                    if has_chg:
                        qj = src_den[d, 0, j]
                        acc[0, i] += qj * a0_b[i]
                        if pg >= 2:
                            acc[1, i] += qj * a1_b[i] * dx_b[i]
                            acc[2, i] += qj * a1_b[i] * dy_b[i]
                            acc[3, i] += qj * a1_b[i] * dz_b[i]
                        if pg == 3:
                            acc[4, i] += qj * (a1_b[i] + a2_b[i] * dx_b[i] * dx_b[i])
                            acc[5, i] += qj * (a2_b[i] * dx_b[i] * dy_b[i])
                            acc[6, i] += qj * (a2_b[i] * dx_b[i] * dz_b[i])
                            acc[7, i] += qj * (a1_b[i] + a2_b[i] * dy_b[i] * dy_b[i])
                            acc[8, i] += qj * (a2_b[i] * dy_b[i] * dz_b[i])
                            acc[9, i] += qj * (a1_b[i] + a2_b[i] * dz_b[i] * dz_b[i])
                    if has_dip:
                        px = src_den[d, 1, j]
                        py = src_den[d, 2, j]
                        pz = src_den[d, 3, j]
                        al_b[i] = px * dx_b[i] + py * dy_b[i] + pz * dz_b[i]
                        acc[0, i] -= a1_b[i] * al_b[i]
                        if pg >= 2:
                            acc[1, i] -= a1_b[i] * px + a2_b[i] * al_b[i] * dx_b[i]
                            acc[2, i] -= a1_b[i] * py + a2_b[i] * al_b[i] * dy_b[i]
                            acc[3, i] -= a1_b[i] * pz + a2_b[i] * al_b[i] * dz_b[i]
                        if pg == 3:
                            acc[4, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * px * dx_b[i])
                                + a3_b[i] * al_b[i] * dx_b[i] * dx_b[i]
                            )
                            acc[5, i] -= (
                                a2_b[i] * (px * dy_b[i] + py * dx_b[i])
                                + a3_b[i] * al_b[i] * dx_b[i] * dy_b[i]
                            )
                            acc[6, i] -= (
                                a2_b[i] * (px * dz_b[i] + pz * dx_b[i])
                                + a3_b[i] * al_b[i] * dx_b[i] * dz_b[i]
                            )
                            acc[7, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * py * dy_b[i])
                                + a3_b[i] * al_b[i] * dy_b[i] * dy_b[i]
                            )
                            acc[8, i] -= (
                                a2_b[i] * (py * dz_b[i] + pz * dy_b[i])
                                + a3_b[i] * al_b[i] * dy_b[i] * dz_b[i]
                            )
                            acc[9, i] -= (
                                a2_b[i] * (al_b[i] + 2.0 * pz * dz_b[i])
                                + a3_b[i] * al_b[i] * dz_b[i] * dz_b[i]
                            )
            for c1 in Fin.loop(10):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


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


# ---------------------------------------------------------------------------
# 2. Ragged List-1 SIMD-Tiled P2P Kernels (W = 4, 2D & 3D, Multi-target)
# ---------------------------------------------------------------------------


@kernel
def list1_p2p_2d_laplace_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = True,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 2D Laplace with Hessian."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[6], Fin[_W]), dtype=_T_cl)
            for c0 in Fin.loop(6):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px = let(src_den[d, 1, tb, j]) if has_dip else 0.0
                    py = let(src_den[d, 2, tb, j]) if has_dip else 0.0
                    for i in Fin.loop(_W):
                        dx = let(tx[ta, i] - xj)
                        dy = let(ty[ta, i] - yj)
                        r2 = let(dx * dx + dy * dy)
                        mask = let(where(r2 > 0.0, 1.0, 0.0))
                        sr2 = let(where(r2 > 0.0, r2, 1.0))
                        ir2 = let(mask / sr2)
                        a2 = let(-2.0 * ir2 * ir2)
                        if has_chg:
                            acc[0, i] += qj * (0.5 * mask * log(sr2))
                            if pg >= 2:
                                acc[1, i] += qj * ir2 * dx
                                acc[2, i] += qj * ir2 * dy
                            if pg == 3:
                                acc[3, i] += qj * (ir2 + a2 * dx * dx)
                                acc[4, i] += qj * (a2 * dx * dy)
                                acc[5, i] += qj * (ir2 + a2 * dy * dy)
                        if has_dip:
                            al = let(px * dx + py * dy)
                            acc[0, i] -= ir2 * al
                            if pg >= 2:
                                acc[1, i] -= ir2 * px + a2 * al * dx
                                acc[2, i] -= ir2 * py + a2 * al * dy
                            if pg == 3:
                                a3 = let(8.0 * ir2 * ir2 * ir2)
                                acc[3, i] -= (
                                    a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx
                                )
                                acc[4, i] -= (
                                    a2 * (px * dy + py * dx) + a3 * al * dx * dy
                                )
                                acc[5, i] -= (
                                    a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy
                                )
            for c1 in Fin.loop(6):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


@kernel
def list1_p2p_3d_real_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl],  # pyright: ignore
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],  # pyright: ignore
    kappa: _T_cl,  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = False,  # pyright: ignore
    pg: Const[int] = 3,  # pyright: ignore
):
    """Ragged SIMD-tiled List-1 P2P for 3D Laplace and Yukawa with Hessian."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc = scratch((Fin[10], Fin[_W]), dtype=_T_cl)
            for c0 in Fin.loop(10):
                for i0 in Fin.loop(_W):
                    acc[c0, i0] = 0.0
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj = let(sx[tb, j])
                    yj = let(sy[tb, j])
                    zj = let(sz[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px = let(src_den[d, 1, tb, j]) if has_dip else 0.0
                    py = let(src_den[d, 2, tb, j]) if has_dip else 0.0
                    pz = let(src_den[d, 3, tb, j]) if has_dip else 0.0
                    for i in Fin.loop(_W):
                        dx = let(tx[ta, i] - xj)
                        dy = let(ty[ta, i] - yj)
                        dz = let(tz[ta, i] - zj)
                        r2 = let(dx * dx + dy * dy + dz * dz)
                        r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                        ir = let(where(r2 > 0.0, 1.0, 0.0) / r)
                        ir2 = let(ir * ir)
                        if not is_yukawa:
                            a0 = ir
                            a1 = let(-ir * ir2)
                            a2 = let(-3.0 * a1 * ir2)
                            a3 = let(-5.0 * a2 * ir2)
                        else:
                            kr = let(kappa * r)
                            em = let(exp(-kr) * ir)
                            a0 = em
                            a1 = let(-(1.0 + kr) * em * ir2)
                            a2 = let((3.0 + 3.0 * kr + kr * kr) * em * ir2 * ir2)
                            a3 = let(
                                -(15.0 + 15.0 * kr + 6.0 * kr * kr + kr * kr * kr)
                                * em
                                * ir2
                                * ir2
                                * ir2
                            )
                        if has_chg:
                            acc[0, i] += qj * a0
                            if pg >= 2:
                                acc[1, i] += qj * a1 * dx
                                acc[2, i] += qj * a1 * dy
                                acc[3, i] += qj * a1 * dz
                            if pg == 3:
                                qa2 = let(qj * a2)
                                acc[4, i] += qj * a1 + qa2 * dx * dx
                                acc[5, i] += qa2 * dx * dy
                                acc[6, i] += qa2 * dx * dz
                                acc[7, i] += qj * a1 + qa2 * dy * dy
                                acc[8, i] += qa2 * dy * dz
                                acc[9, i] += qj * a1 + qa2 * dz * dz
                        if has_dip:
                            al = let(px * dx + py * dy + pz * dz)
                            acc[0, i] -= a1 * al
                            if pg >= 2:
                                a2al = let(a2 * al)
                                acc[1, i] -= a1 * px + a2al * dx
                                acc[2, i] -= a1 * py + a2al * dy
                                acc[3, i] -= a1 * pz + a2al * dz
                            if pg == 3:
                                a3al = let(a3 * al)
                                acc[4, i] -= a2 * (al + 2.0 * px * dx) + a3al * dx * dx
                                acc[5, i] -= a2 * (px * dy + py * dx) + a3al * dx * dy
                                acc[6, i] -= a2 * (px * dz + pz * dx) + a3al * dx * dz
                                acc[7, i] -= a2 * (al + 2.0 * py * dy) + a3al * dy * dy
                                acc[8, i] -= a2 * (py * dz + pz * dy) + a3al * dy * dz
                                acc[9, i] -= a2 * (al + 2.0 * pz * dz) + a3al * dz * dz
            for c1 in Fin.loop(10):
                for i1 in Fin.loop(_W):
                    out[d, c1, ta, i1] += scale * acc[c1, i1]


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


# ---------------------------------------------------------------------------
# 3. 3D Real & Helmholtz Far-Field Stages (Dense LIR-AOT & Ragged)
# ---------------------------------------------------------------------------


@kernel
def fmm3d_lap_l2p_dot_kernel(
    h_vals: Arr[Fin[_n_tgt_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    loc_d: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_c_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    tgt_box: Arr[Fin[_n_tgt_cl], Fin[_n_bx_cl]],  # pyright: ignore
    scale_c: Arr[Fin[_n_tgt_cl], Fin[_n_c_cl], _T_cl],  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[_n_c_cl], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """Evaluate 3D Laplace L2P dot products for pre-differentiated local expansions."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        for d in out.dom:
            for c in loc_d.dom[0][0]:
                acc = scratch((Fin[1],), dtype=_T_cl)
                acc[0] = 0.0
                for mu in h_vals.dom[0]:
                    acc[0] += loc_d[b, d, c, mu] * h_vals[i, mu]
                out[d, c, i] += scale_c[i, c] * acc[0]


@kernel
def fmm3d_real_m2p_contract_kernel(
    h_vals: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    mp: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    rad_w: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    src_box: Arr[Fin[_n_pr_cl], Fin[_n_bx_cl]],  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[_n_pr_cl], _T_cl],  # pyright: ignore
):
    """3D Real List-3 M2P radial-harmonic contraction over pair batch."""
    for p_idx in src_box.dom:
        sb = let(src_box[p_idx])
        for d in out.dom:
            acc = scratch((Fin[1],), dtype=_T_cl)
            acc[0] = 0.0
            for mu in h_vals.dom[0]:
                acc[0] += mp[sb, d, mu] * (rad_w[p_idx, mu] * h_vals[p_idx, mu])
            out[d, p_idx] += acc[0]


@kernel
def fmm3d_real_p2l_accum_kernel(
    h_vals: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    rad_w: Arr[Fin[_n_pr_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
    q_pair: Arr[Fin[_nd_cl], Fin[_n_pr_cl], _T_cl],  # pyright: ignore
    loc_pair: Arr[Fin[_n_pr_cl], Fin[_nd_cl], Fin[_n_sh_cl], _T_cl],  # pyright: ignore
):
    """3D Real List-4 P2L charge-weighted harmonic contribution per pair."""
    for p_idx in h_vals.dom:
        for d in q_pair.dom:
            for mu in h_vals.dom[0]:
                loc_pair[p_idx, d, mu] = (
                    q_pair[d, p_idx] * rad_w[p_idx, mu] * h_vals[p_idx, mu]
                )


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
            fr = scratch((Fin[8], Fin[_n_sh_cl]), dtype=_T_cl)
            fi = scratch((Fin[8], Fin[_n_sh_cl]), dtype=_T_cl)
            for p_o in Fin.loop(8):
                for mu in t_re.dom:
                    fr[p_o, mu] = 0.0
                    fi[p_o, mu] = 0.0
                for q_o in Fin.loop(8):
                    for mu in t_re.dom:
                        fr[p_o, mu] += (
                            wh_mat[p_o, q_o] * sgn_tbl[q_o, mu] * child_r[b, q_o, d, mu]
                        )
                        fi[p_o, mu] += (
                            wh_mat[p_o, q_o] * sgn_tbl[q_o, mu] * child_i[b, q_o, d, mu]
                        )
            for r in t_re.dom:
                acc_r = scratch((Fin[1],), dtype=_T_cl)
                acc_i = scratch((Fin[1],), dtype=_T_cl)
                acc_r[0] = 0.0
                acc_i[0] = 0.0
                for p_o in Fin.loop(8):
                    for c in t_re.dom[0]:
                        acc_r[0] += par_mask[p_o, r] * (
                            t_re[r, c] * fr[p_o, c] - t_im[r, c] * fi[p_o, c]
                        )
                        acc_i[0] += par_mask[p_o, r] * (
                            t_re[r, c] * fi[p_o, c] + t_im[r, c] * fr[p_o, c]
                        )
                out_r[b, d, r] += acc_r[0]
                out_i[b, d, r] += acc_i[0]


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
            fr = scratch((Fin[8], Fin[_n_sh_cl]), dtype=_T_cl)
            fi = scratch((Fin[8], Fin[_n_sh_cl]), dtype=_T_cl)
            for p_o in Fin.loop(8):
                for c in t_re.dom[0]:
                    fr[p_o, c] = 0.0
                    fi[p_o, c] = 0.0
            for p_o in Fin.loop(8):
                for r in t_re.dom:
                    for c in t_re.dom[0]:
                        fr[p_o, c] += par_mask[p_o, r] * (
                            t_re[r, c] * par_r[b, d, r] - t_im[r, c] * par_i[b, d, r]
                        )
                        fi[p_o, c] += par_mask[p_o, r] * (
                            t_re[r, c] * par_i[b, d, r] + t_im[r, c] * par_r[b, d, r]
                        )
            for q_o in Fin.loop(8):
                for mu in t_re.dom:
                    acc_r = scratch((Fin[1],), dtype=_T_cl)
                    acc_i = scratch((Fin[1],), dtype=_T_cl)
                    acc_r[0] = 0.0
                    acc_i[0] = 0.0
                    for p_o in Fin.loop(8):
                        acc_r[0] += wh_mat[q_o, p_o] * fr[p_o, mu]
                        acc_i[0] += wh_mat[q_o, p_o] * fi[p_o, mu]
                    child_r[b, q_o, d, mu] += sgn_tbl[q_o, mu] * acc_r[0]
                    child_i[b, q_o, d, mu] += sgn_tbl[q_o, mu] * acc_i[0]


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


# ---------------------------------------------------------------------------
# 4. 2D Laplace, Cauchy & Bessel Far-Field Stages (Dense LIR-AOT & Ragged)
# ---------------------------------------------------------------------------


@kernel
def fmm2d_lap_p2m_kernel(
    cx: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    cy: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    inv_r: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    q_idx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, Fin[_n_src_cl]],  # pyright: ignore
    src_den: Arr[Fin[_nd_cl], Fin[3], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_r: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    has_chg: Const[bool] = True,  # pyright: ignore
    has_dip: Const[bool] = True,  # pyright: ignore
):
    """2D Laplace P2M multipole expansion over adaptive leaf boxes."""
    for li in cx.dom:
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wr = let((sx[li, p_i] - cbx) * ir)
            wi = let((sy[li, p_i] - cby) * ir)
            wp_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            wp_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for k in inv_k.dom:
                if k == 0:
                    wp_r[k] = 1.0
                    wp_i[k] = 0.0
                else:
                    wp_r[k] = wp_r[k - 1] * wr - wp_i[k - 1] * wi
                    wp_i[k] = wp_r[k - 1] * wi + wp_i[k - 1] * wr
            for d in src_den.dom:
                qj = let(src_den[d, 0, src_i]) if has_chg else 0.0
                dxj = let(src_den[d, 1, src_i] * ir) if has_dip else 0.0
                dyj = let(src_den[d, 2, src_i] * ir) if has_dip else 0.0
                for k in inv_k.dom:
                    if k == 0:
                        if has_chg:
                            mp_r[li, d, k] += qj
                    else:
                        if has_chg:
                            mp_r[li, d, k] += (-qj * inv_k[k]) * wp_r[k]
                            mp_i[li, d, k] += (-qj * inv_k[k]) * wp_i[k]
                        if has_dip:
                            mp_r[li, d, k] -= dxj * wp_r[k - 1] - dyj * wp_i[k - 1]
                            mp_i[li, d, k] -= dxj * wp_i[k - 1] + dyj * wp_r[k - 1]


@kernel
def fmm2d_cauchy_p2m_kernel(
    cx: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    cy: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    inv_r: Arr[Fin[_n_lv_cl], _T_cl],  # pyright: ignore
    sx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    sy: Arr[Fin[_n_lv_cl], _leaf_pts_cl, _T_cl],  # pyright: ignore
    q_idx: Arr[Fin[_n_lv_cl], _leaf_pts_cl, Fin[_n_src_cl]],  # pyright: ignore
    den_r: Arr[Fin[_nd_cl], Fin[2], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    den_i: Arr[Fin[_nd_cl], Fin[2], Fin[_n_src_cl], _T_cl],  # pyright: ignore
    km1_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_r: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_lv_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
):
    """2D holomorphic Cauchy P2M over adaptive leaf boxes (``1/(z-z_j)`` & ``1/(z-z_j)^2``)."""
    for li in cx.dom:
        cbx = let(cx[li])
        cby = let(cy[li])
        ir = let(inv_r[li])
        ir2 = let(ir * ir)
        for p_i in sx.dom[li]:
            src_i = let(q_idx[li, p_i])
            wr = let((sx[li, p_i] - cbx) * ir)
            wi = let((sy[li, p_i] - cby) * ir)
            wp_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            wp_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for k in km1_val.dom:
                if k == 0:
                    wp_r[k] = 1.0
                    wp_i[k] = 0.0
                else:
                    wp_r[k] = wp_r[k - 1] * wr - wp_i[k - 1] * wi
                    wp_i[k] = wp_r[k - 1] * wi + wp_i[k - 1] * wr
            for d in den_r.dom:
                ajr = let(den_r[d, 0, src_i] * ir)
                aji = let(den_i[d, 0, src_i] * ir)
                bjr = let(den_r[d, 1, src_i] * ir2)
                bji = let(den_i[d, 1, src_i] * ir2)
                for k in km1_val.dom:
                    if k >= 1:
                        mp_r[li, d, k] += ajr * wp_r[k - 1] - aji * wp_i[k - 1]
                        mp_i[li, d, k] += ajr * wp_i[k - 1] + aji * wp_r[k - 1]
                    if k >= 2:
                        mp_r[li, d, k] += km1_val[k] * (
                            bjr * wp_r[k - 2] - bji * wp_i[k - 2]
                        )
                        mp_i[li, d, k] += km1_val[k] * (
                            bjr * wp_i[k - 2] + bji * wp_r[k - 2]
                        )


@kernel
def fmm2d_lap_m2m_kernel(
    child_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    child_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    zpow_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    zpow_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    rpow: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    is_cauchy: Const[bool] = False,  # pyright: ignore
):
    """2D Laplace / Cauchy M2M binomial shift contraction (dense LIR-AOT)."""
    for b in child_r.dom:
        for d in child_r.dom[0]:
            if not is_cauchy:
                for k0 in rpow.dom:
                    if k0 == 0:
                        out_r[b, d, k0] += child_r[b, d, k0]
            for k in rpow.dom:
                if k >= 1:
                    acc_r = scratch((Fin[1],), dtype=_T_cl)
                    acc_i = scratch((Fin[1],), dtype=_T_cl)
                    c0 = 0.0 if is_cauchy else child_r[b, d, 0]
                    acc_r[0] = -(c0 * inv_k[k]) * zpow_r[b, k]
                    acc_i[0] = -(c0 * inv_k[k]) * zpow_i[b, k]
                    for m in rpow.dom:
                        if m >= 1 and m <= k:
                            cf = binom[k - 1, m - 1] * rpow[m]
                            sr = child_r[b, d, m] * cf
                            si = child_i[b, d, m] * cf
                            acc_r[0] += sr * zpow_r[b, k - m] - si * zpow_i[b, k - m]
                            acc_i[0] += sr * zpow_i[b, k - m] + si * zpow_r[b, k - m]
                    out_r[b, d, k] += acc_r[0]
                    out_i[b, d, k] += acc_i[0]


@kernel
def fmm2d_lap_m2l_kernel(
    mp_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    up_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    up_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    log_r0: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    alt_sgn: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom_m2l: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    is_cauchy: Const[bool] = False,  # pyright: ignore
):
    """2D Laplace / Cauchy M2L binomial contraction over pair batch (dense AOT)."""
    for b in mp_r.dom:
        for d in mp_r.dom[0]:
            amu_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            amu_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            b0_r = scratch((Fin[1],), dtype=_T_cl)
            b0_i = scratch((Fin[1],), dtype=_T_cl)
            b0_r[0] = 0.0
            b0_i[0] = 0.0
            for m0 in inv_k.dom:
                if m0 == 0:
                    amu_r[m0] = 0.0
                    amu_i[m0] = 0.0
                    c0_init = 0.0 if is_cauchy else mp_r[b, d, m0]
                    b0_r[0] += c0_init * log_r0[b]
            for m in inv_k.dom:
                if m >= 1:
                    amu_r[m] = (
                        mp_r[b, d, m] * up_r[b, m] - mp_i[b, d, m] * up_i[b, m]
                    )
                    amu_i[m] = (
                        mp_r[b, d, m] * up_i[b, m] + mp_i[b, d, m] * up_r[b, m]
                    )
                    b0_r[0] += amu_r[m]
                    b0_i[0] += amu_i[m]
            for ell0 in inv_k.dom:
                if ell0 == 0:
                    loc_r[b, d, ell0] += b0_r[0]
                    loc_i[b, d, ell0] += b0_i[0]
            for ell in inv_k.dom:
                if ell >= 1:
                    sr = scratch((Fin[1],), dtype=_T_cl)
                    si = scratch((Fin[1],), dtype=_T_cl)
                    sr[0] = 0.0
                    si[0] = 0.0
                    for m2 in inv_k.dom:
                        if m2 >= 1:
                            sr[0] += binom_m2l[m2, ell] * amu_r[m2]
                            si[0] += binom_m2l[m2, ell] * amu_i[m2]
                    c0 = 0.0 if is_cauchy else mp_r[b, d, 0]
                    tr = c0 * (-alt_sgn[ell] * inv_k[ell]) + alt_sgn[ell] * sr[0]
                    ti = alt_sgn[ell] * si[0]
                    loc_r[b, d, ell] += tr * up_r[b, ell] - ti * up_i[b, ell]
                    loc_i[b, d, ell] += tr * up_i[b, ell] + ti * up_r[b, ell]


@kernel
def fmm2d_lap_m2l_ragged_kernel(
    cx: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    cy: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    rb: Arr[Fin[_n_bx_cl], _T_cl],  # pyright: ignore
    list2_src: Arr[Fin[_n_bx_cl], _l2_nbr_cl, Fin[_n_bx_cl]],  # pyright: ignore
    mp_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    mp_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    inv_k: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    alt_sgn: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom_m2l: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    *,
    is_cauchy: Const[bool] = False,  # pyright: ignore
):
    """Ragged box-parallel 2D Laplace / Cauchy List-2 M2L (zero pair temporaries)."""
    for b in list2_src.dom:
        tx_b = let(cx[b])
        ty_b = let(cy[b])
        r_t = let(rb[b])
        for k_idx in list2_src.dom[b]:
            sb = let(list2_src[b, k_idx])
            dzr = let(tx_b - cx[sb])
            dzi = let(ty_b - cy[sb])
            d2 = let(dzr * dzr + dzi * dzi)
            sd2 = let(where(d2 > 0.0, d2, 1.0))
            inv_d2 = let(where(d2 > 0.0, 1.0, 0.0) / sd2)
            ur = let(r_t * dzr * inv_d2)
            ui = let(-r_t * dzi * inv_d2)
            lr0 = let(0.5 * log(sd2))
            up_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            up_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
            for m0 in inv_k.dom:
                if m0 == 0:
                    up_r[m0] = 1.0
                    up_i[m0] = 0.0
                else:
                    up_r[m0] = up_r[m0 - 1] * ur - up_i[m0 - 1] * ui
                    up_i[m0] = up_r[m0 - 1] * ui + up_i[m0 - 1] * ur
            for d in mp_r.dom[0]:
                amu_r = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
                amu_i = scratch((Fin[_n_ord1_cl],), dtype=_T_cl)
                b0_r = scratch((Fin[1],), dtype=_T_cl)
                b0_i = scratch((Fin[1],), dtype=_T_cl)
                b0_r[0] = 0.0
                b0_i[0] = 0.0
                for m in inv_k.dom:
                    if m == 0:
                        amu_r[m] = 0.0
                        amu_i[m] = 0.0
                        c0_init = 0.0 if is_cauchy else mp_r[sb, d, m]
                        b0_r[0] += c0_init * lr0
                    else:
                        amu_r[m] = mp_r[sb, d, m] * up_r[m] - mp_i[sb, d, m] * up_i[m]
                        amu_i[m] = mp_r[sb, d, m] * up_i[m] + mp_i[sb, d, m] * up_r[m]
                        b0_r[0] += amu_r[m]
                        b0_i[0] += amu_i[m]
                for ell in inv_k.dom:
                    if ell == 0:
                        loc_r[b, d, ell] += b0_r[0]
                        loc_i[b, d, ell] += b0_i[0]
                    else:
                        sr = scratch((Fin[1],), dtype=_T_cl)
                        si = scratch((Fin[1],), dtype=_T_cl)
                        sr[0] = 0.0
                        si[0] = 0.0
                        for m in inv_k.dom:
                            if m >= 1:
                                sr[0] += binom_m2l[m, ell] * amu_r[m]
                                si[0] += binom_m2l[m, ell] * amu_i[m]
                        c0 = 0.0 if is_cauchy else mp_r[sb, d, 0]
                        tr = c0 * (-alt_sgn[ell] * inv_k[ell]) + alt_sgn[ell] * sr[0]
                        ti = alt_sgn[ell] * si[0]
                        loc_r[b, d, ell] += tr * up_r[ell] - ti * up_i[ell]
                        loc_i[b, d, ell] += tr * up_i[ell] + ti * up_r[ell]


@kernel
def fmm2d_lap_l2l_kernel(
    par_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    par_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    ep_r: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    ep_i: Arr[Fin[_n_bx_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    rpow: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    binom: Arr[Fin[_n_ord1_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
):
    """2D Laplace / Cauchy L2L binomial shift contraction (dense LIR-AOT)."""
    for b in par_r.dom:
        for d in par_r.dom[0]:
            for ell in rpow.dom:
                acc_r = scratch((Fin[1],), dtype=_T_cl)
                acc_i = scratch((Fin[1],), dtype=_T_cl)
                acc_r[0] = 0.0
                acc_i[0] = 0.0
                for k in rpow.dom:
                    if k >= ell:
                        acc_r[0] += binom[k, ell] * (
                            par_r[b, d, k] * ep_r[b, k - ell]
                            - par_i[b, d, k] * ep_i[b, k - ell]
                        )
                        acc_i[0] += binom[k, ell] * (
                            par_r[b, d, k] * ep_i[b, k - ell]
                            + par_i[b, d, k] * ep_r[b, k - ell]
                        )
                out_r[b, d, ell] += rpow[ell] * acc_r[0]
                out_i[b, d, ell] += rpow[ell] * acc_i[0]


@kernel
def fmm2d_lap_l2p_kernel(
    wr: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    wi: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    inv_rb: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    loc_r: Arr[Fin[_n_tgt_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_tgt_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k2_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """2D Laplace / Cauchy L2P Horner evaluation ``(f_r, f_i, f1_r, f1_i, f2_r, f2_i)``."""
    for i in wr.dom:
        for d in out.dom:
            pr = scratch((Fin[1],), dtype=_T_cl)
            pi = scratch((Fin[1],), dtype=_T_cl)
            dr = scratch((Fin[1],), dtype=_T_cl)
            di = scratch((Fin[1],), dtype=_T_cl)
            hr = scratch((Fin[1],), dtype=_T_cl)
            hi = scratch((Fin[1],), dtype=_T_cl)
            tr = scratch((Fin[1],), dtype=_T_cl)
            ti = scratch((Fin[1],), dtype=_T_cl)
            pr[0] = 0.0
            pi[0] = 0.0
            dr[0] = 0.0
            di[0] = 0.0
            hr[0] = 0.0
            hi[0] = 0.0
            for step in k_val.dom:
                ell = _n_ord1_cl - 1 - step
                tr[0] = pr[0] * wr[i] - pi[0] * wi[i] + loc_r[i, d, ell]
                ti[0] = pr[0] * wi[i] + pi[0] * wr[i] + loc_i[i, d, ell]
                pr[0] = tr[0]
                pi[0] = ti[0]
                if ell >= 1:
                    tr[0] = dr[0] * wr[i] - di[0] * wi[i] + k_val[ell] * loc_r[i, d, ell]
                    ti[0] = dr[0] * wi[i] + di[0] * wr[i] + k_val[ell] * loc_i[i, d, ell]
                    dr[0] = tr[0]
                    di[0] = ti[0]
                if ell >= 2:
                    tr[0] = hr[0] * wr[i] - hi[0] * wi[i] + k2_val[ell] * loc_r[i, d, ell]
                    ti[0] = hr[0] * wi[i] + hi[0] * wr[i] + k2_val[ell] * loc_i[i, d, ell]
                    hr[0] = tr[0]
                    hi[0] = ti[0]
            out[d, 0, i] += scale * pr[0]
            out[d, 1, i] += scale * pi[0]
            out[d, 2, i] += scale * inv_rb[i] * dr[0]
            out[d, 3, i] += scale * inv_rb[i] * di[0]
            out[d, 4, i] += scale * inv_rb[i] * inv_rb[i] * hr[0]
            out[d, 5, i] += scale * inv_rb[i] * inv_rb[i] * hi[0]


@kernel
def fmm2d_lap_l2p_indexed_kernel(
    wr: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    wi: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    inv_rb: Arr[Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
    tgt_box: Arr[Fin[_n_tgt_cl], Fin[_n_bx_cl]],  # pyright: ignore
    loc_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    loc_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    k2_val: Arr[Fin[_n_ord1_cl], _T_cl],  # pyright: ignore
    scale: _T_cl,  # pyright: ignore
    out: Arr[Fin[_nd_cl], Fin[6], Fin[_n_tgt_cl], _T_cl],  # pyright: ignore
):
    """Zero-copy indexed 2D Laplace / Cauchy L2P Horner evaluation."""
    for i in tgt_box.dom:
        b = let(tgt_box[i])
        wri = let(wr[i])
        wii = let(wi[i])
        ir = let(inv_rb[i])
        ir2 = let(ir * ir)
        for d in out.dom:
            pr = scratch((Fin[1],), dtype=_T_cl)
            pi = scratch((Fin[1],), dtype=_T_cl)
            dr = scratch((Fin[1],), dtype=_T_cl)
            di = scratch((Fin[1],), dtype=_T_cl)
            hr = scratch((Fin[1],), dtype=_T_cl)
            hi = scratch((Fin[1],), dtype=_T_cl)
            tr = scratch((Fin[1],), dtype=_T_cl)
            ti = scratch((Fin[1],), dtype=_T_cl)
            pr[0] = 0.0
            pi[0] = 0.0
            dr[0] = 0.0
            di[0] = 0.0
            hr[0] = 0.0
            hi[0] = 0.0
            for step in k_val.dom:
                ell = _n_ord1_cl - 1 - step
                lr = let(loc_r[b, d, ell])
                li_v = let(loc_i[b, d, ell])
                tr[0] = pr[0] * wri - pi[0] * wii + lr
                ti[0] = pr[0] * wii + pi[0] * wri + li_v
                pr[0] = tr[0]
                pi[0] = ti[0]
                if ell >= 1:
                    tr[0] = dr[0] * wri - di[0] * wii + k_val[ell] * lr
                    ti[0] = dr[0] * wii + di[0] * wri + k_val[ell] * li_v
                    dr[0] = tr[0]
                    di[0] = ti[0]
                if ell >= 2:
                    tr[0] = hr[0] * wri - hi[0] * wii + k2_val[ell] * lr
                    ti[0] = hr[0] * wii + hi[0] * wri + k2_val[ell] * li_v
                    hr[0] = tr[0]
                    hi[0] = ti[0]
            out[d, 0, i] += scale * pr[0]
            out[d, 1, i] += scale * pi[0]
            out[d, 2, i] += scale * ir * dr[0]
            out[d, 3, i] += scale * ir * di[0]
            out[d, 4, i] += scale * ir2 * hr[0]
            out[d, 5, i] += scale * ir2 * hi[0]


@kernel
def fmm2d_bessel_matvec_kernel(
    tr_r: Arr[Fin[_n_bx_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    tr_i: Arr[Fin[_n_bx_cl], Fin[_n_m_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    in_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    in_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    out_r: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
    out_i: Arr[Fin[_n_bx_cl], Fin[_nd_cl], Fin[_n_m_cl], _T_cl],  # pyright: ignore
):
    """2D Bessel (Yukawa/Helmholtz) complex dense M2M/M2L/L2L translation matvec."""
    for b in tr_r.dom:
        for d in in_r.dom[0]:
            for row in tr_r.dom[0]:
                acc_r = scratch((Fin[1],), dtype=_T_cl)
                acc_i = scratch((Fin[1],), dtype=_T_cl)
                acc_r[0] = 0.0
                acc_i[0] = 0.0
                for col in tr_r.dom[0][0]:
                    acc_r[0] += (
                        tr_r[b, row, col] * in_r[b, d, col]
                        - tr_i[b, row, col] * in_i[b, d, col]
                    )
                    acc_i[0] += (
                        tr_r[b, row, col] * in_i[b, d, col]
                        + tr_i[b, row, col] * in_r[b, d, col]
                    )
                out_r[b, d, row] += acc_r[0]
                out_i[b, d, row] += acc_i[0]


@kernel
def fmm3d_real_wrot_nd_kernel(
    w_mat: Arr[Fin[_n_sh_cl], _w_row_cl, _T_cl],  # pyright: ignore
    w_col_idx: Arr[Fin[_n_sh_cl], _w_row_cl, Fin[_n_sh_cl]],  # pyright: ignore
    inp: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
    out: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
):
    """SIMD-batched (``W=4``) ragged block-diagonal 3D Wigner axis rotation."""
    for bt in Fin.loop(_n_bt_cl):
        acc = scratch((Fin[_W],), dtype=_T_cl)
        for r in w_mat.dom:
            for w0 in Fin.loop(_W):
                acc[w0] = 0.0
            for k in w_mat.dom[r]:
                wv = let(w_mat[r, k])
                col = let(w_col_idx[r, k])
                for w in Fin.loop(_W):
                    acc[w] += wv * inp[bt, col, w]
            for w1 in Fin.loop(_W):
                out[bt, r, w1] = acc[w1]


@kernel
def fmm3d_real_m2e_nd_kernel(
    m_use: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
    rad_ev_re: Arr[Fin[_n_lam_cl], Fin[_n_ch_re_cl], Fin[_n_ke_cl], _T_cl],  # pyright: ignore
    rad_ec_re: Arr[Fin[_n_ch_re_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],  # pyright: ignore
    rad_ov_re: Arr[Fin[_n_lam_cl], Fin[_n_ch_re_cl], Fin[_n_ko_cl], _T_cl],  # pyright: ignore
    rad_oc_re: Arr[Fin[_n_ch_re_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],  # pyright: ignore
    rad_ev_im: Arr[Fin[_n_lam_cl], Fin[_n_ch_im_cl], Fin[_n_ke_cl], _T_cl],  # pyright: ignore
    rad_ec_im: Arr[Fin[_n_ch_im_cl], Fin[_n_ke_cl], Fin[_n_sh_cl]],  # pyright: ignore
    rad_ov_im: Arr[Fin[_n_lam_cl], Fin[_n_ch_im_cl], Fin[_n_ko_cl], _T_cl],  # pyright: ignore
    rad_oc_im: Arr[Fin[_n_ch_im_cl], Fin[_n_ko_cl], Fin[_n_sh_cl]],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],  # pyright: ignore
    az_m2e_re: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],  # pyright: ignore
    az_m2e_im: Arr[Fin[_n_exp_cl], Fin[_n_ch_im_cl], _T_cl],  # pyright: ignore
    ep_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ep_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
):
    """L1-hot per-ring SIMD-batched (``W=4``) 3D plane-wave M2E (rad + az)."""
    for bt in Fin.loop(_n_bt_cl):
        wp_re = scratch((Fin[_n_ch_re_cl], Fin[_W]), dtype=_T_cl)
        wn_re = scratch((Fin[_n_ch_re_cl], Fin[_W]), dtype=_T_cl)
        wp_im = scratch((Fin[_n_ch_im_cl], Fin[_W]), dtype=_T_cl)
        wn_im = scratch((Fin[_n_ch_im_cl], Fin[_W]), dtype=_T_cl)
        se = scratch((Fin[_W],), dtype=_T_cl)
        so = scratch((Fin[_W],), dtype=_T_cl)
        for j in ring_modes.dom:
            for cr in Fin.loop(_n_ch_re_cl):
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for ke in Fin.loop(_n_ke_cl):
                    rv = let(rad_ev_re[j, cr, ke])
                    col = let(rad_ec_re[cr, ke])
                    for w in Fin.loop(_W):
                        se[w] += rv * m_use[bt, col, w]
                for ko in Fin.loop(_n_ko_cl):
                    rv = let(rad_ov_re[j, cr, ko])
                    col = let(rad_oc_re[cr, ko])
                    for w in Fin.loop(_W):
                        so[w] += rv * m_use[bt, col, w]
                for w1 in Fin.loop(_W):
                    wp_re[cr, w1] = se[w1] + so[w1]
                    wn_re[cr, w1] = se[w1] - so[w1]
            for ci in Fin.loop(_n_ch_im_cl):
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for ke in Fin.loop(_n_ke_cl):
                    rv = let(rad_ev_im[j, ci, ke])
                    col = let(rad_ec_im[ci, ke])
                    for w in Fin.loop(_W):
                        se[w] += rv * m_use[bt, col, w]
                for ko in Fin.loop(_n_ko_cl):
                    rv = let(rad_ov_im[j, ci, ko])
                    col = let(rad_oc_im[ci, ko])
                    for w in Fin.loop(_W):
                        so[w] += rv * m_use[bt, col, w]
                for w1 in Fin.loop(_W):
                    wp_im[ci, w1] = se[w1] + so[w1]
                    wn_im[ci, w1] = se[w1] - so[w1]
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for cr in Fin.loop(_n_ch_re_cl):
                    av = let(az_m2e_re[e, cr])
                    for w in Fin.loop(_W):
                        se[w] += av * wp_re[cr, w]
                        so[w] += av * wn_re[cr, w]
                for w1 in Fin.loop(_W):
                    ep_re[bt, w1, e] = se[w1]
                    en_re[bt, w1, e] = so[w1]
                for w0 in Fin.loop(_W):
                    se[w0] = 0.0
                    so[w0] = 0.0
                for ci in Fin.loop(_n_ch_im_cl):
                    av = let(az_m2e_im[e, ci])
                    for w in Fin.loop(_W):
                        se[w] += av * wp_im[ci, w]
                        so[w] += av * wn_im[ci, w]
                for w1 in Fin.loop(_W):
                    ep_im[bt, w1, e] = se[w1]
                    en_im[bt, w1, e] = so[w1]


@kernel
def fmm3d_real_e2e_nd_kernel(
    ep_re: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ep_im: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_re: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    en_im: Arr[Fin[_nd_cl], Fin[_n_act_s_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_pos_re: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_pos_im: Arr[Fin[_n_cpos_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_neg_re: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    shift_neg_im: Arr[Fin[_n_cneg_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    pos_sidx: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_act_s_cl]],  # pyright: ignore
    pos_cid: Arr[Fin[_n_act_t_cl], _pos_nbr_cl, Fin[_n_cpos_cl]],  # pyright: ignore
    neg_sidx: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_act_s_cl]],  # pyright: ignore
    neg_cid: Arr[Fin[_n_act_t_cl], _neg_nbr_cl, Fin[_n_cneg_cl]],  # pyright: ignore
    vp_re: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vp_im: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_re: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_im: Arr[Fin[_nd_cl], Fin[_n_act_t_cl], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
):
    """Batched multi-``nd`` 3D plane-wave E2E cone shift accumulation."""
    for ti in pos_sidx.dom:
        for d in Fin.loop(_nd_cl):
            for e0 in Fin.loop(_n_exp_cl):
                vp_re[d, ti, e0] = 0.0
                vp_im[d, ti, e0] = 0.0
                vn_re[d, ti, e0] = 0.0
                vn_im[d, ti, e0] = 0.0
            for kp in pos_sidx.dom[ti]:
                si = let(pos_sidx[ti, kp])
                ci = let(pos_cid[ti, kp])
                for e in Fin.loop(_n_exp_cl):
                    er = let(ep_re[d, si, e])
                    ei = let(ep_im[d, si, e])
                    sr = let(shift_pos_re[ci, e])
                    si_v = let(shift_pos_im[ci, e])
                    vp_re[d, ti, e] += er * sr - ei * si_v
                    vp_im[d, ti, e] += er * si_v + ei * sr
            for kn in neg_sidx.dom[ti]:
                si = let(neg_sidx[ti, kn])
                ci = let(neg_cid[ti, kn])
                for e in Fin.loop(_n_exp_cl):
                    er = let(en_re[d, si, e])
                    ei = let(en_im[d, si, e])
                    sr = let(shift_neg_re[ci, e])
                    si_v = let(shift_neg_im[ci, e])
                    vn_re[d, ti, e] += er * sr - ei * si_v
                    vn_im[d, ti, e] += er * si_v + ei * sr


@kernel
def fmm3d_real_e2l_nd_kernel(
    vp_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vp_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_re: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    vn_im: Arr[Fin[_n_bt_cl], Fin[_W], Fin[_n_exp_cl], _T_cl],  # pyright: ignore
    ring_modes: Arr[Fin[_n_lam_cl], _ring_m_cl, Fin[_n_exp_cl]],  # pyright: ignore
    az_e2l_re: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],  # pyright: ignore
    az_e2l_im_pad: Arr[Fin[_n_exp_cl], Fin[_n_ch_re_cl], _T_cl],  # pyright: ignore
    rad_e2l_val: Arr[Fin[_n_sh_cl], Fin[_n_lam_cl], _T_cl],  # pyright: ignore
    sh_slot: Arr[Fin[_n_sh_cl], Fin[4]],  # pyright: ignore
    sh_c: Arr[Fin[_n_sh_cl], Fin[_n_ch_re_cl]],  # pyright: ignore
    l_rot: Arr[Fin[_n_bt_cl], Fin[_n_sh_cl], Fin[_W], _T_cl],  # pyright: ignore
):
    """Fused branchless SIMD-batched (``W=4``) 3D plane-wave E2L (az + rad)."""
    for bt in Fin.loop(_n_bt_cl):
        t_buf = scratch((Fin[4], Fin[_n_ch_re_cl], Fin[_n_lam_cl], Fin[_W]), dtype=_T_cl)
        ev_r = scratch((Fin[_W],), dtype=_T_cl)
        od_r = scratch((Fin[_W],), dtype=_T_cl)
        ev_i = scratch((Fin[_W],), dtype=_T_cl)
        od_i = scratch((Fin[_W],), dtype=_T_cl)
        acc = scratch((Fin[_W],), dtype=_T_cl)
        for sl0 in Fin.loop(4):
            for c0 in Fin.loop(_n_ch_re_cl):
                for j0 in Fin.loop(_n_lam_cl):
                    for w0 in Fin.loop(_W):
                        t_buf[sl0, c0, j0, w0] = 0.0
        for j in ring_modes.dom:
            for e_loc in ring_modes.dom[j]:
                e = let(ring_modes[j, e_loc])
                for w in Fin.loop(_W):
                    ev_r[w] = vp_re[bt, w, e] + vn_re[bt, w, e]
                    od_r[w] = vp_re[bt, w, e] - vn_re[bt, w, e]
                    ev_i[w] = vp_im[bt, w, e] + vn_im[bt, w, e]
                    od_i[w] = vp_im[bt, w, e] - vn_im[bt, w, e]
                for c in Fin.loop(_n_ch_re_cl):
                    ar = let(az_e2l_re[e, c])
                    ai = let(az_e2l_im_pad[e, c])
                    for w in Fin.loop(_W):
                        t_buf[0, c, j, w] += ar * ev_r[w]
                        t_buf[1, c, j, w] += ar * od_r[w]
                        t_buf[2, c, j, w] += ai * ev_i[w]
                        t_buf[3, c, j, w] += ai * od_i[w]
        for sh in Fin.loop(_n_sh_cl):
            sl = let(sh_slot[sh])
            ch = let(sh_c[sh])
            for w0 in Fin.loop(_W):
                acc[w0] = 0.0
            for j in Fin.loop(_n_lam_cl):
                rv = let(rad_e2l_val[sh, j])
                for w in Fin.loop(_W):
                    acc[w] += rv * t_buf[sl, ch, j, w]
            for w1 in Fin.loop(_W):
                l_rot[bt, sh, w1] = acc[w1]


# ---------------------------------------------------------------------------
# 5. Multi-Target Schedule Builders, Native-C Cache & AOT Bundle Registry
# ---------------------------------------------------------------------------

_PAR_LOOP_BY_KIND: dict[str, str] = {
    "direct_2d_laplace": "ta",
    "direct_3d_real": "ta",
    "direct_3d_helm": "ta",
    "direct_stokes3d": "ta",
    "direct_maxwell3d": "ta",
    "direct_stokes2d": "ta",
    "direct_bh2d_scalar": "ta",
    "direct_bh2d_goursat": "ta",
    "list1_2d_laplace": "ta",
    "list1_3d_real": "ta",
    "list1_3d_helm": "ta",
    "list1_stokes3d": "ta",
    "list1_maxwell3d": "ta",
    "list1_stokes2d": "li",
    "list1_bh2d_scalar": "li",
    "list1_bh2d_goursat": "ta",
    "fmm3d_lap_l2p_dot": "i",
    "fmm3d_real_m2p_contract": "p_idx",
    "fmm3d_real_p2l_accum": "p_idx",
    "fmm3d_real_wrot_nd": "bt",
    "fmm3d_real_m2e_nd": "bt",
    "fmm3d_real_e2e_nd": "ti",
    "fmm3d_real_e2l_nd": "bt",
    "fmm3d_helm_m2m": "b",
    "fmm3d_helm_l2l": "b",
    "fmm3d_helm_wigner_rot": "b",
    "fmm3d_helm_e2e_shift": "m",
    "fmm3d_helm_e2l_rad": "b",
    "fmm3d_helm_p2m_accum": "mu",
    "fmm3d_helm_l2p_accum": "i",
    "fmm2d_lap_p2m": "li",
    "fmm2d_cauchy_p2m": "li",
    "fmm2d_lap_m2m": "b",
    "fmm2d_lap_m2l": "b",
    "fmm2d_lap_m2l_ragged": "b",
    "fmm2d_lap_l2l": "b",
    "fmm2d_lap_l2p": "i",
    "fmm2d_lap_l2p_indexed": "i",
    "fmm2d_bessel_matvec": "b",
}

_CLASSICAL_KERNELS: dict[str, Any] = {
    "direct_2d_laplace": direct_2d_laplace_pg3_kernel,
    "direct_3d_real": direct_3d_real_pg3_kernel,
    "direct_3d_helm": direct_3d_helm_pg3_kernel,
    "direct_stokes3d": direct_stokes3d_kernel,
    "direct_maxwell3d": direct_maxwell3d_kernel,
    "direct_stokes2d": direct_stokes2d_kernel,
    "direct_bh2d_scalar": direct_bh2d_scalar_kernel,
    "direct_bh2d_goursat": direct_bh2d_goursat_kernel,
    "list1_2d_laplace": list1_p2p_2d_laplace_kernel,
    "list1_3d_real": list1_p2p_3d_real_kernel,
    "list1_3d_helm": list1_p2p_3d_helm_kernel,
    "list1_stokes3d": list1_p2p_stokes3d_kernel,
    "list1_maxwell3d": list1_p2p_maxwell3d_kernel,
    "list1_stokes2d": list1_p2p_stokes2d_kernel,
    "list1_bh2d_scalar": list1_p2p_bh2d_scalar_kernel,
    "list1_bh2d_goursat": list1_p2p_bh2d_goursat_kernel,
    "fmm3d_lap_l2p_dot": fmm3d_lap_l2p_dot_kernel,
    "fmm3d_real_m2p_contract": fmm3d_real_m2p_contract_kernel,
    "fmm3d_real_p2l_accum": fmm3d_real_p2l_accum_kernel,
    "fmm3d_real_wrot_nd": fmm3d_real_wrot_nd_kernel,
    "fmm3d_real_m2e_nd": fmm3d_real_m2e_nd_kernel,
    "fmm3d_real_e2e_nd": fmm3d_real_e2e_nd_kernel,
    "fmm3d_real_e2l_nd": fmm3d_real_e2l_nd_kernel,
    "fmm3d_helm_m2m": fmm3d_helm_m2m_octant_kernel,
    "fmm3d_helm_l2l": fmm3d_helm_l2l_octant_kernel,
    "fmm3d_helm_wigner_rot": fmm3d_helm_wigner_rot_kernel,
    "fmm3d_helm_e2e_shift": fmm3d_helm_e2e_shift_kernel,
    "fmm3d_helm_e2l_rad": fmm3d_helm_e2l_rad_kernel,
    "fmm3d_helm_p2m_accum": fmm3d_helm_p2m_accum_kernel,
    "fmm3d_helm_l2p_accum": fmm3d_helm_l2p_accum_kernel,
    "fmm2d_lap_p2m": fmm2d_lap_p2m_kernel,
    "fmm2d_cauchy_p2m": fmm2d_cauchy_p2m_kernel,
    "fmm2d_lap_m2m": fmm2d_lap_m2m_kernel,
    "fmm2d_lap_m2l": fmm2d_lap_m2l_kernel,
    "fmm2d_lap_m2l_ragged": fmm2d_lap_m2l_ragged_kernel,
    "fmm2d_lap_l2l": fmm2d_lap_l2l_kernel,
    "fmm2d_lap_l2p": fmm2d_lap_l2p_kernel,
    "fmm2d_lap_l2p_indexed": fmm2d_lap_l2p_indexed_kernel,
    "fmm2d_bessel_matvec": fmm2d_bessel_matvec_kernel,
}


def _specialize_classical_kernel(
    kind: str,
    dtype_str: str,
    *,
    is_yukawa: bool = False,
    has_chg: bool = True,
    has_dip: bool = False,
    has_f: bool = True,
    has_s: bool = True,
    want_p: bool = True,
    pg: int = 3,
    mode: int = 0,
    is_static: bool = False,
    is_real_k: bool = True,
    include_dip_lin: bool = True,
    is_cauchy: bool = False,
) -> Any:
    """Specialize one classical FMM ``@kernel`` for dtype and static flags."""
    if kind not in _CLASSICAL_KERNELS:
        raise ValueError(f"Unknown classical kernel kind: {kind!r}")
    base = _CLASSICAL_KERNELS[kind]
    dt = np.dtype(dtype_str)
    if kind in ("direct_2d_laplace", "list1_2d_laplace"):
        return base.specialize(
            T_cl=dt, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg)
        )
    if kind in ("direct_3d_real", "list1_3d_real"):
        return base.specialize(
            T_cl=dt,
            is_yukawa=bool(is_yukawa),
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
            pg=int(pg),
        )
    if kind in ("direct_3d_helm", "list1_3d_helm"):
        return base.specialize(
            T_cl=dt,
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
            pg=int(pg),
            is_real_k=bool(is_real_k),
        )
    if kind in ("direct_stokes3d", "list1_stokes3d", "direct_stokes2d"):
        return base.specialize(
            T_cl=dt,
            has_f=bool(has_f),
            has_s=bool(has_s),
            pg=int(pg) if int(pg) in (1, 2) else 2,
            want_p=bool(want_p),
        )
    if kind in ("direct_maxwell3d", "list1_maxwell3d"):
        return base.specialize(
            T_cl=dt,
            mode=int(mode),
            is_static=bool(is_static),
            is_real_k=bool(is_real_k),
        )
    if kind == "direct_bh2d_scalar":
        return base.specialize(
            T_cl=dt,
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
            pg=int(pg),
            include_dip_lin=bool(include_dip_lin),
        )
    if kind in ("list1_stokes2d", "list1_bh2d_scalar"):
        return base.specialize(T_cl=dt)
    if kind in ("direct_bh2d_goursat", "list1_bh2d_goursat"):
        return base.specialize(T_cl=dt, pg=int(pg))
    if kind == "fmm2d_lap_p2m":
        return base.specialize(T_cl=dt, has_chg=bool(has_chg), has_dip=bool(has_dip))
    if kind in ("fmm2d_lap_m2m", "fmm2d_lap_m2l", "fmm2d_lap_m2l_ragged"):
        return base.specialize(T_cl=dt, is_cauchy=bool(is_cauchy))
    return base.specialize(T_cl=dt)


def _apply_classical_assumptions(
    sched: Schedule,
    kern: Any,
    kind: str,
    *,
    target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for OpenCL private-scratch caps."""
    if target != "opencl":
        return sched
    if kind in ("fmm3d_helm_m2m", "fmm3d_helm_l2l"):
        return sched.assume(kern.n_sh_cl <= 1600)
    if kind == "fmm3d_real_m2e_nd":
        return sched.assume(kern.n_ch_re_cl <= 24).assume(kern.n_ch_im_cl <= 24)
    if kind == "fmm3d_real_e2l_nd":
        return sched.assume(kern.n_lam_cl <= 32).assume(kern.n_ch_re_cl <= 24)
    if kind in (
        "fmm2d_lap_p2m",
        "fmm2d_cauchy_p2m",
        "fmm2d_lap_m2l",
        "fmm2d_lap_m2l_ragged",
    ):
        return sched.assume(kern.n_ord1_cl <= 76)
    return sched


@lru_cache(maxsize=256)
def classical_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    is_yukawa: bool = False,
    has_chg: bool = True,
    has_dip: bool = False,
    has_f: bool = True,
    has_s: bool = True,
    want_p: bool = True,
    pg: int = 3,
    mode: int = 0,
    is_static: bool = False,
    is_real_k: bool = True,
    include_dip_lin: bool = True,
    is_cauchy: bool = False,
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    kern = _specialize_classical_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        has_chg=has_chg,
        has_dip=has_dip,
        has_f=has_f,
        has_s=has_s,
        want_p=want_p,
        pg=pg,
        mode=mode,
        is_static=is_static,
        is_real_k=is_real_k,
        include_dip_lin=include_dip_lin,
        is_cauchy=is_cauchy,
    )
    sched = Schedule(kern, target=target)
    sched = _apply_classical_assumptions(sched, kern, kind, target=target)
    par_name = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


@lru_cache(maxsize=256)
def native_c_classical_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    is_yukawa: bool = False,
    has_chg: bool = True,
    has_dip: bool = False,
    has_f: bool = True,
    has_s: bool = True,
    want_p: bool = True,
    pg: int = 3,
    mode: int = 0,
    is_static: bool = False,
    is_real_k: bool = True,
    include_dip_lin: bool = True,
    is_cauchy: bool = False,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and disk-cache one Native-C classical Loopty kernel."""
    kern = _specialize_classical_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        has_chg=has_chg,
        has_dip=has_dip,
        has_f=has_f,
        has_s=has_s,
        want_p=want_p,
        pg=pg,
        mode=mode,
        is_static=is_static,
        is_real_k=is_real_k,
        include_dip_lin=include_dip_lin,
        is_cauchy=is_cauchy,
    )
    par_name = _PAR_LOOP_BY_KIND[kind]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_classical_assumptions(s, kern, kind, target="c")
        if parallel:
            s = s.parallel(s.loop(par_name))
        return s.with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


def build_classical_aot_kernels(
    target: str = "c",
    *,
    dtypes: tuple[tuple[str, str], ...] = (("f32", "<f4"), ("f64", "<f8")),
) -> dict[str, Schedule]:
    """Return dense LIR-AOT checked Loopty schedules for ``classical`` bundle."""
    eff_target = "c" if target in ("c", "native") else target
    specs: dict[str, Schedule] = {}
    for dt_tag, dt_str in dtypes:
        specs[f"classical_direct_2d_lap_pg3_{dt_tag}"] = classical_schedule(
            "direct_2d_laplace", dt_str, target=eff_target, has_chg=True, has_dip=True, pg=3
        )
        specs[f"classical_direct_3d_lap_all_pg3_{dt_tag}"] = classical_schedule(
            "direct_3d_real",
            dt_str,
            target=eff_target,
            is_yukawa=False,
            has_chg=True,
            has_dip=True,
            pg=3,
        )
        specs[f"classical_direct_3d_yuk_all_pg3_{dt_tag}"] = classical_schedule(
            "direct_3d_real",
            dt_str,
            target=eff_target,
            is_yukawa=True,
            has_chg=True,
            has_dip=True,
            pg=3,
        )
        specs[f"classical_direct_3d_helm_all_pg3_{dt_tag}"] = classical_schedule(
            "direct_3d_helm",
            dt_str,
            target=eff_target,
            has_chg=True,
            has_dip=True,
            pg=3,
            is_real_k=False,
        )
        specs[f"classical_direct_stokes3d_{dt_tag}"] = classical_schedule(
            "direct_stokes3d",
            dt_str,
            target=eff_target,
            has_f=True,
            has_s=True,
            pg=2,
            want_p=True,
        )
        specs[f"classical_direct_maxwell3d_m0_{dt_tag}"] = classical_schedule(
            "direct_maxwell3d",
            dt_str,
            target=eff_target,
            mode=0,
            is_static=False,
            is_real_k=False,
        )
        specs[f"classical_direct_maxwell3d_m1_{dt_tag}"] = classical_schedule(
            "direct_maxwell3d",
            dt_str,
            target=eff_target,
            mode=1,
            is_static=False,
            is_real_k=False,
        )
        specs[f"classical_direct_stokes2d_{dt_tag}"] = classical_schedule(
            "direct_stokes2d",
            dt_str,
            target=eff_target,
            has_f=True,
            has_s=True,
            pg=2,
            want_p=True,
        )
        specs[f"classical_direct_bh2d_scalar_{dt_tag}"] = classical_schedule(
            "direct_bh2d_scalar",
            dt_str,
            target=eff_target,
            has_chg=True,
            has_dip=True,
            pg=3,
            include_dip_lin=True,
        )
        specs[f"classical_direct_bh2d_goursat_{dt_tag}"] = classical_schedule(
            "direct_bh2d_goursat", dt_str, target=eff_target, pg=3
        )
        specs[f"classical_fmm3d_helm_m2m_{dt_tag}"] = classical_schedule(
            "fmm3d_helm_m2m", dt_str, target=eff_target
        )
        specs[f"classical_fmm3d_helm_l2l_{dt_tag}"] = classical_schedule(
            "fmm3d_helm_l2l", dt_str, target=eff_target
        )
        specs[f"classical_fmm2d_lap_m2m_{dt_tag}"] = classical_schedule(
            "fmm2d_lap_m2m", dt_str, target=eff_target, is_cauchy=False
        )
        specs[f"classical_fmm2d_cauchy_m2m_{dt_tag}"] = classical_schedule(
            "fmm2d_lap_m2m", dt_str, target=eff_target, is_cauchy=True
        )
        specs[f"classical_fmm2d_lap_l2l_{dt_tag}"] = classical_schedule(
            "fmm2d_lap_l2l", dt_str, target=eff_target
        )
    return specs


# ---------------------------------------------------------------------------
# 6. Special-Function & Complex-Recurrence AOTExternalCModule Helpers
# ---------------------------------------------------------------------------

_CLASSICAL_EXT_C_HEADER: str = r"""
/* Special-function & complex-Miller-recurrence helpers bundled via
 * loopty.backends.aot.AOTExternalCModule ("external-c-unverified").
 * Freestanding ISO C99 + optional OpenMP; compatible with both native and wasm.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
"""


def _load_classical_ext_c_source() -> str:
    """Return full freestanding C99 source for the special-function AOT module."""
    return _CLASSICAL_EXT_C_HEADER + _CLASSICAL_EXT_C_BODY


def build_classical_external_modules(target: str = "c") -> tuple[Any, ...]:
    """Return ``AOTExternalCModule`` tuple for special-function helpers."""
    if target == "wasm":
        return ()
    from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule
    funcs = tuple(AOTExternalCFunc(**spec) for spec in _CLASSICAL_EXT_FUNC_SPECS)
    mod = AOTExternalCModule(
        name="classical_special_fn_ext",
        c_source=_load_classical_ext_c_source(),
        functions=funcs,
        includes=("<math.h>", "<stdint.h>", "<stdlib.h>", "<string.h>"),
        extra_cflags=("-ffast-math",),
        link_libs=("m",),
        description=(
            "Special-function Bessel/Hankel/complex-Miller-recurrence & "
            "adaptive 3D spherical-harmonic CSR far-field helpers for "
            "classical_kernels_native."
        ),
    )
    return (mod,)


def classical_aot_source_digest() -> str:
    """Return a deterministic SHA-256 tag for the classical AOT library cache."""
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def load_classical_aot_library(
    cache_dir: Path,
    *,
    auto_build: bool = True,
    verify_sha256: bool = True,
) -> Any:
    """Load (building on demand via ``loopty.aot``) the classical AOT ``.so``."""
    from loopty.backends.aot import build_library

    from volumential._native.builder import atomic_build_and_load_aot_library

    digest = classical_aot_source_digest()
    out_dir = Path(cache_dir) / f"aot_v2_{digest}"
    lib_name = "volumential_classical"

    def _build_into(stage_dir: Path) -> Any:
        ext_mods = build_classical_external_modules("c")
        f64_specs = build_classical_aot_kernels("c", dtypes=(("f64", "<f8"),))
        try:
            return build_library(
                f64_specs,
                stage_dir,
                name=lib_name,
                target="c",
                openmp=True,
                opt_level=3,
                march_native=True,
                verify_readback=True,
                build_shared=True,
                build_static=False,
                external_modules=ext_mods,
                extra_flags=("-ffast-math",),
            )
        finally:
            classical_schedule.cache_clear()

    return atomic_build_and_load_aot_library(
        out_dir,
        lib_name,
        _build_into,
        auto_build=auto_build,
        verify_sha256=verify_sha256,
    )


_CLASSICAL_EXT_FUNC_SPECS: tuple[dict[str, Any], ...] = (
    {'name': 'classical_ext_list1_2d_yukawa', 'arg_names': ('kernel_id', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'n_leaves', 'n_src', 'n_tgt', 'leaf_boxes', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l1_offs', 'l1_boxes', 'sx', 'sy', 'tx', 'ty', 'q', 'dip', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_direct_2d_yukawa', 'arg_names': ('kernel_id', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'n_src', 'n_tgt', 'sx', 'sy', 'tx', 'ty', 'q', 'dip', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'int32', 'int32', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_list1_2d_helm', 'arg_names': ('nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'sc_r', 'sc_i', 'n_leaves', 'n_src', 'n_tgt', 'leaf_boxes', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l1_offs', 'l1_boxes', 'sx', 'sy', 'tx', 'ty', 'qr', 'qi', 'dr', 'di', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_direct_2d_helm', 'arg_names': ('nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'sc_r', 'sc_i', 'n_src', 'n_tgt', 'sx', 'sy', 'tx', 'ty', 'qr', 'qi', 'dr', 'di', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_bessel2d_far_eval', 'arg_names': ('is_helm', 'p', 'nd', 'has_chg', 'has_dip', 'pg', 'kr_val', 'ki_val', 'scale_re', 'scale_im', 'root_extent', 'n_boxes', 'n_leaves', 'max_depth', 'n_src', 'n_tgt', 'list3_p2p_thresh', 'list4_p2p_thresh', 'level', 'children', 'is_leaf', 'coords_int', 'centers', 'level_box_starts', 'leaf_boxes', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l2_offs', 'l2_boxes', 'l3_offs', 'l3_boxes', 'l4_offs', 'l4_boxes', 'sx', 'sy', 'tx', 'ty', 'qr', 'qi', 'dip_r', 'dip_i', 'pot_r', 'pot_i', 'grad_r', 'grad_i', 'hess_r', 'hess_i', 'timings_out'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': 'int32'},
    {'name': 'classical_ext_fmm3d_p2m_real', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'kappa', 'root_extent', 'n_leaves', 'n_src', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'sx', 'sy', 'sz', 'q', 'dip', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'mp'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_list3_m2p_real', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'root_extent', 'n_leaves', 'n_src', 'n_tgt', 'list3_p2p_thresh', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l3_offs', 'l3_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'q', 'dip', 'mp', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_list4_p2l_real', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'root_extent', 'n_boxes', 'n_src', 'n_tgt', 'list4_p2p_thresh', 'level', 'is_leaf', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l4_offs', 'l4_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'q', 'dip', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'loc', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_l2p_real', 'arg_names': ('p', 'nd', 'pg', 'kappa', 'scale', 'root_extent', 'n_leaves', 'n_tgt', 'leaf_boxes', 'level', 'centers', 'tgt_start', 'tgt_end', 'tx', 'ty', 'tz', 'loc', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_p2m', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'kr', 'ki', 'root_extent', 'n_leaves', 'n_src', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'sx', 'sy', 'sz', 'qr', 'qi', 'dr', 'di', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'mp_re', 'mp_im'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_m2l_axis_pair', 'arg_names': ('ax', 'p', 'nd', 'inv_h', 'n_ch', 'n_ch_even', 'n_ch_odd', 'n_lam', 'k_rad_even', 'k_rad_odd', 'n_exp', 'n_act_s', 'n_act_t', 'act_s', 'act_t', 'pos_starts', 'pos_src_idx', 'pos_cid', 'neg_starts', 'neg_src_idx', 'neg_cid', 'w_fwd', 'w_bwd', 'deg_meta', 'rad_even_re', 'rad_even_im', 'rad_even_col', 'rad_odd_re', 'rad_odd_im', 'rad_odd_col', 'rad_e2l_re', 'rad_e2l_im', 'sh_to_ch', 'sh_z_par', 'ring_starts', 'az_even', 'az_odd', 'az_w_re', 'az_w_im', 'sp_pos_re', 'sp_pos_im', 'sp_neg_re', 'sp_neg_im', 'sn_pos_re', 'sn_pos_im', 'sn_neg_re', 'sn_neg_im', 'mp_re', 'mp_im', 'loc_re', 'loc_im'), 'arg_dtypes': ('int32', 'int32', 'int32', 'float64', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*'), 'restype': 'int32'},
    {'name': 'classical_ext_fmm3d_helm_list3_m2p', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'scale', 'root_extent', 'n_leaves', 'n_src', 'n_tgt', 'list3_p2p_thresh', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l3_offs', 'l3_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'qr', 'qi', 'dr', 'di', 'mp_re', 'mp_im', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_list4_p2l', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'scale', 'root_extent', 'n_boxes', 'n_src', 'n_tgt', 'list4_p2p_thresh', 'level', 'is_leaf', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l4_offs', 'l4_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'qr', 'qi', 'dr', 'di', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'loc_re', 'loc_im', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_l2p', 'arg_names': ('p', 'nd', 'pg', 'kr', 'ki', 'scale', 'root_extent', 'n_leaves', 'n_tgt', 'leaf_boxes', 'level', 'centers', 'tgt_start', 'tgt_end', 'tx', 'ty', 'tz', 'loc_re', 'loc_im', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
)

_CLASSICAL_EXT_C_BODY: str = r"""
static inline double ext_now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return 0.0;
#endif
}


static inline double pow_int_pos(double base, int32_t e) {
    double r = 1.0;
    double b = base;
    int32_t k = e;
    while (k > 0) {
        if (k & 1) r *= b;
        b *= b;
        k >>= 1;
    }
    return r;
}

/* -------------------------------------------------------------------------
 * Special Functions (2D K0/K1, 2D H0/H1, 2D Scaled I/K/J/H,
 *                    3D Reduced i/k/j/h, 3D Schmidt Solid Harmonics + Diff)
 * ------------------------------------------------------------------------- */

static const double K0_LO[17] = {
    1.21178026048336029e+00, -2.23565260569979912e-02, 7.73418115469336242e-04,
    -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
    2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
    -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
    9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
    5.32253979452648559e-16, 6.77562581205058730e-16
};
static const double K0_HI[17] = {
    1.24399065086846194e+00, -9.17485269102552917e-03, 1.44455093177430681e-04,
    -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
    4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
    -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
    3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
    9.11035952560054845e-16, 5.11029127511285249e-16
};
static const double K1_LO[17] = {
    1.38721567034869420e+00, 7.57198995319939422e-02, -1.44105155647541506e-03,
    6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
    -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
    4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
    -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
    1.25063358362186741e-15, 3.86945377700238388e-16
};
static const double K1_HI[17] = {
    1.28189654171869516e+00, 2.83288781304973890e-02, -2.47537067390524840e-04,
    5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
    -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
    2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
    -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
    8.78382334188726827e-16, 4.55517976280027422e-16
};

static inline double eval_cheb16(const double *c, double u) {
    double b1 = 0.0, b2 = 0.0;
    for (int k = 16; k >= 1; --k) {
        double b0 = 2.0 * u * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return u * b1 - b2 + c[0];
}

static inline void bessel_k01_scalar(double x, double *k0_out, double *k1_out) {
    if (x <= 2.0) {
        const double euler = 0.57721566490153286061;
        double lx = log(0.5 * x) + euler;
        double y = 0.25 * x * x;
        double term = 1.0;
        double i0 = 1.0, k0_s = 0.0;
        double i1 = 1.0, k1_s = 1.0;
        double hk = 0.0;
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
        *k0_out = sc * eval_cheb16(K0_LO, u);
        *k1_out = sc * eval_cheb16(K1_LO, u);
    } else {
        double u = (inv_x2 - 0.125) * 8.0;
        *k0_out = sc * eval_cheb16(K0_HI, u);
        *k1_out = sc * eval_cheb16(K1_HI, u);
    }
}

static const double H_S2[28] = {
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
static const double H_WS[28] = {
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

static inline void csqrt_principal(double ar, double ai, double *rr, double *ri) {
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

static inline void hankel1_01_complex(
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
        double tr = 1.0, ti = 0.0;
        double j0r = 1.0, j0i = 0.0;
        double s0r = 0.0, s0i = 0.0;
        double j1r = 1.0, j1i = 0.0;
        double s1r = 1.0, s1i = 0.0;
        double hk = 0.0;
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
        double half_zr = 0.5 * zr, half_zi = 0.5 * zi;
        double J1r = half_zr * j1r - half_zi * j1i;
        double J1i = half_zr * j1i + half_zi * j1r;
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
        *h0r = j0r - y0i;
        *h0i = j0i + y0r;
        *h1r = J1r - y1i;
        *h1i = J1i + y1r;
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double iz2r = 0.5 * zi * inv_z2;
    double iz2i = 0.5 * zr * inv_z2;
    double sum0r = 0.0, sum0i = 0.0;
    double sum1r = 0.0, sum1i = 0.0;
    for (int q = 0; q < 28; ++q) {
        double s2 = H_S2[q];
        double ws = H_WS[q];
        double ar = 1.0 + s2 * iz2r;
        double ai = s2 * iz2i;
        double sr, si;
        csqrt_principal(ar, ai, &sr, &si);
        double inv_sm2 = 1.0 / (sr * sr + si * si);
        sum0r += ws * (sr * inv_sm2);
        sum0i += ws * (-si * inv_sm2);
        double ws2 = ws * s2;
        sum1r += ws2 * sr;
        sum1i += ws2 * si;
    }
    double fac_z_r = (2.0 / M_PI) * zr * inv_z2;
    double fac_z_i = -(2.0 / M_PI) * zi * inv_z2;
    double sqr, sqi;
    csqrt_principal(fac_z_r, fac_z_i, &sqr, &sqi);
    double em = exp(-zi);
    double ph0 = zr - 0.25 * M_PI;
    double e0r = em * cos(ph0), e0i = em * sin(ph0);
    double p0r = sqr * e0r - sqi * e0i;
    double p0i = sqr * e0i + sqi * e0r;
    double c0 = 2.0 / sqrt(M_PI);
    *h0r = c0 * (p0r * sum0r - p0i * sum0i);
    *h0i = c0 * (p0r * sum0i + p0i * sum0r);
    double p1r = p0i, p1i = -p0r;
    double c1 = 4.0 / sqrt(M_PI);
    *h1r = c1 * (p1r * sum1r - p1i * sum1i);
    *h1i = c1 * (p1r * sum1i + p1i * sum1r);
}

static inline void eval_scaled_bessel_i_2d(
    int32_t p, double x, double s, double *rn_out
) {
    if (x == 0.0) {
        rn_out[0] = 1.0;
        for (int32_t n = 1; n <= p; ++n) rn_out[n] = 0.0;
        return;
    }
    double x_over_s = x / s;
    double s2 = s * s;
    int32_t n_start = p + 32;
    int32_t nx = (int32_t)ceil(x + 5.0 * sqrt(x > 1.0 ? x : 1.0) + 32.0);
    if (nx > n_start) n_start = nx;
    double q_next = 0.0, q_curr = 1.0;
    double stack_buf[160];
    double *tmp = (p + 1 <= 160) ? stack_buf : (double *)malloc((size_t)(p + 1) * sizeof(double));
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) tmp[n] = q_curr;
        double q_prev = (2.0 * (double)n / x_over_s) * q_curr + s2 * q_next;
        q_next = q_curr;
        q_curr = q_prev;
        if ((n & 15) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) tmp[k] *= sc;
        }
    }
    tmp[0] = q_curr;
    double sum_e = tmp[0];
    double sp = s;
    for (int32_t k = 1; k <= p; ++k) {
        sum_e += 2.0 * sp * tmp[k];
        sp *= s;
    }
    double sc = exp(x) / sum_e;
    for (int32_t n = 0; n <= p; ++n) rn_out[n] = tmp[n] * sc;
    if (tmp != stack_buf) free(tmp);
}

static inline void eval_scaled_bessel_k_2d(
    int32_t p, double x, double s, double *un_out
) {
    double k0, k1;
    bessel_k01_scalar(x, &k0, &k1);
    un_out[0] = k0;
    if (p >= 1) un_out[1] = s * k1;
    double inv_xs = s / x;
    double s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        un_out[n + 1] = s2 * un_out[n - 1] + (2.0 * (double)n * inv_xs) * un_out[n];
    }
}

static inline void eval_scaled_bessel_j_2d_cplx(
    int32_t p, double zr, double zi, double s, double *rr_out, double *ri_out
) {
    double zmag = hypot(zr, zi);
    if (zmag == 0.0) {
        rr_out[0] = 1.0; ri_out[0] = 0.0;
        for (int32_t n = 1; n <= p; ++n) { rr_out[n] = 0.0; ri_out[n] = 0.0; }
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2;
    double szi = -s * zi * inv_z2;
    double s2 = s * s;
    int32_t n_start = p + 36;
    int32_t nz = (int32_t)ceil(zmag + 5.0 * sqrt(zmag > 1.0 ? zmag : 1.0) + 36.0);
    if (nz > n_start) n_start = nz;
    double qnr = 0.0, qni = 0.0;
    double qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { rr_out[n] = qcr; ri_out[n] = qci; }
        double fac = 2.0 * (double)n;
        double pr = fac * (szr * qcr - szi * qci) - s2 * qnr;
        double pi = fac * (szr * qci + szi * qcr) - s2 * qni;
        qnr = qcr; qni = qci;
        qcr = pr;  qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { rr_out[k] *= sc; ri_out[k] *= sc; }
        }
    }
    rr_out[0] = qcr; ri_out[0] = qci;
    double norm_r = rr_out[0], norm_i = ri_out[0];
    double s2m = s2;
    for (int32_t m = 2; m <= p; m += 2) {
        norm_r += 2.0 * s2m * rr_out[m];
        norm_i += 2.0 * s2m * ri_out[m];
        s2m *= s2;
    }
    double inv_n2 = 1.0 / (norm_r * norm_r + norm_i * norm_i);
    double scr = norm_r * inv_n2, sci = -norm_i * inv_n2;
    for (int32_t n = 0; n <= p; ++n) {
        double tr = rr_out[n], ti = ri_out[n];
        rr_out[n] = tr * scr - ti * sci;
        ri_out[n] = tr * sci + ti * scr;
    }
}

static inline void eval_scaled_hankel1_2d_cplx(
    int32_t p, double zr, double zi, double s, double *ur_out, double *ui_out
) {
    double h0r, h0i, h1r, h1i;
    hankel1_01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
    ur_out[0] = h0r; ui_out[0] = h0i;
    if (p >= 1) { ur_out[1] = s * h1r; ui_out[1] = s * h1i; }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2;
    double s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        double fac = 2.0 * (double)n;
        double ur = ur_out[n], ui = ui_out[n];
        ur_out[n + 1] = fac * (szr * ur - szi * ui) - s2 * ur_out[n - 1];
        ui_out[n + 1] = fac * (szr * ui + szi * ur) - s2 * ui_out[n - 1];
    }
}

static inline void eval_reduced_bessel_i_3d(int32_t p, double z, double *fn_out) {
    const double z2 = z * z;
    int32_t n_start = p + 28;
    if (z > 0.0) {
        int32_t nz = (int32_t)ceil(z + 4.5 * sqrt(z > 1.0 ? z : 1.0) + 28.0);
        if (nz > n_start) n_start = nz;
    }
    double q_next = 0.0, q_curr = 1.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) fn_out[n] = q_curr;
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double q_prev = q_curr + (coef * z2) * q_next;
        q_next = q_curr; q_curr = q_prev;
        if ((n & 31) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) fn_out[k] *= sc;
        }
    }
    fn_out[0] = q_curr;
    double f0 = (z < 1.0e-3)
        ? (1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)))
        : (sinh(z) / z);
    double sc = f0 / fn_out[0];
    for (int32_t n = 0; n <= p; ++n) fn_out[n] *= sc;
}

static inline void eval_reduced_bessel_k_3d(int32_t p, double z, double *gn_out) {
    double ez = exp(-z);
    gn_out[0] = ez;
    if (p >= 1) gn_out[1] = ez * (1.0 + z);
    double z2 = z * z;
    for (int32_t n = 1; n < p; ++n) {
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n - 1));
        gn_out[n + 1] = gn_out[n] + (coef * z2) * gn_out[n - 1];
    }
}

static inline void eval_reduced_bessel_j_3d_cplx(
    int32_t p, double zr, double zi, double *fr_out, double *fi_out
) {
    double az = hypot(zr, zi);
    if (az < 1.0e-14) {
        for (int32_t n = 0; n <= p; ++n) { fr_out[n] = 1.0; fi_out[n] = 0.0; }
        return;
    }
    double z2r = zr * zr - zi * zi;
    double z2i = 2.0 * zr * zi;
    int32_t n_start = p + 36 + (int32_t)ceil(2.0 * az);
    double qnr = 0.0, qni = 0.0;
    double qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { fr_out[n] = qcr; fi_out[n] = qci; }
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double czr = coef * z2r, czi = coef * z2i;
        double pr = qcr - (czr * qnr - czi * qni);
        double pi = qci - (czr * qni + czi * qnr);
        qnr = qcr; qni = qci;
        qcr = pr;  qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { fr_out[k] *= sc; fi_out[k] *= sc; }
        }
    }
    fr_out[0] = qcr; fi_out[0] = qci;

    double f0r, f0i, f1r, f1i;
    if (az < 0.05) {
        double z4r = z2r * z2r - z2i * z2i, z4i = 2.0 * z2r * z2i;
        double z6r = z4r * z2r - z4i * z2i, z6i = z4r * z2i + z4i * z2r;
        f0r = 1.0 - z2r / 6.0 + z4r / 120.0 - z6r / 5040.0;
        f0i =     - z2i / 6.0 + z4i / 120.0 - z6i / 5040.0;
        f1r = 1.0 - z2r / 10.0 + z4r / 280.0 - z6r / 15120.0;
        f1i =     - z2i / 10.0 + z4i / 280.0 - z6i / 15120.0;
    } else {
        /* sin(zr + i*zi) = sin(zr)*cosh(zi) + i*cos(zr)*sinh(zi) */
        double s_r = sin(zr), c_r = cos(zr);
        double sh_i = sinh(zi), ch_i = cosh(zi);
        double szr = s_r * ch_i, szi = c_r * sh_i;
        double czr = c_r * ch_i, czi = -s_r * sh_i;
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2, izi = -zi * inv_z2;
        f0r = szr * izr - szi * izi;
        f0i = szr * izi + szi * izr;
        /* f1 = 3*(sin(z)/z - cos(z)) / z^2 */
        double dr = f0r - czr, di = f0i - czi;
        double inv_z2_m2 = 1.0 / (z2r * z2r + z2i * z2i);
        double iz2r = z2r * inv_z2_m2, iz2i = -z2i * inv_z2_m2;
        f1r = 3.0 * (dr * iz2r - di * iz2i);
        f1i = 3.0 * (dr * iz2i + di * iz2r);
    }
    double n0 = f0r * f0r + f0i * f0i;
    double n1 = f1r * f1r + f1i * f1i;
    double scr, sci;
    if (n0 >= n1 || p < 1) {
        double d2 = fr_out[0] * fr_out[0] + fi_out[0] * fi_out[0];
        scr = (f0r * fr_out[0] + f0i * fi_out[0]) / d2;
        sci = (f0i * fr_out[0] - f0r * fi_out[0]) / d2;
    } else {
        double d2 = fr_out[1] * fr_out[1] + fi_out[1] * fi_out[1];
        scr = (f1r * fr_out[1] + f1i * fi_out[1]) / d2;
        sci = (f1i * fr_out[1] - f1r * fi_out[1]) / d2;
    }
    for (int32_t n = 0; n <= p; ++n) {
        double tr = fr_out[n], ti = fi_out[n];
        fr_out[n] = tr * scr - ti * sci;
        fi_out[n] = tr * sci + ti * scr;
    }
}

static inline void eval_reduced_bessel_h_3d_cplx(
    int32_t p, double zr, double zi, double *gr_out, double *gi_out
) {
    double em = exp(-zi);
    double ezr = em * cos(zr), ezi = em * sin(zr);
    gr_out[0] = ezr; gi_out[0] = ezi;
    if (p >= 1) {
        /* 1 - i*(zr + i*zi) = (1 + zi) - i*zr */
        double a = 1.0 + zi, b = -zr;
        gr_out[1] = ezr * a - ezi * b;
        gi_out[1] = ezr * b + ezi * a;
    }
    double z2r = zr * zr - zi * zi;
    double z2i = 2.0 * zr * zi;
    for (int32_t n = 1; n < p; ++n) {
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n - 1));
        double czr = coef * z2r, czi = coef * z2i;
        double pr = gr_out[n - 1], pi = gi_out[n - 1];
        gr_out[n + 1] = gr_out[n] - (czr * pr - czi * pi);
        gi_out[n + 1] = gi_out[n] - (czr * pi + czi * pr);
    }
}

static inline void eval_laplace_sh_3d(
    int32_t p, double x, double y, double z,
    const double *a_nm, const double *b_nm,
    const double *sec_c, const double *sub_c,
    double *out
) {
    const double sqrt2 = 1.41421356237309504880;
    const double r2 = x * x + y * y + z * z;
    double cm = 1.0, sm = 0.0;
    for (int32_t m = 0; m <= p; ++m) {
        if (m > 0) {
            double sc = sec_c[m];
            double nc = sc * (x * cm - y * sm);
            double ns = sc * (y * cm + x * sm);
            cm = nc; sm = ns;
        }
        double c2 = cm, s2 = sm;
        if (m == 0) {
            out[0] = c2;
        } else {
            int32_t base = m * m + 2 * m - 1;
            out[base] = sqrt2 * c2;
            out[base + 1] = sqrt2 * s2;
        }
        if (m + 1 <= p) {
            double sb = sub_c[m] * z;
            double c1 = sb * c2, s1 = sb * s2;
            int32_t n1 = m + 1;
            if (m == 0) {
                out[n1 * n1] = c1;
            } else {
                int32_t base = n1 * n1 + 2 * m - 1;
                out[base] = sqrt2 * c1;
                out[base + 1] = sqrt2 * s1;
            }
            for (int32_t n = m + 2; n <= p; ++n) {
                int32_t idx_p = n * (n + 1) + m;
                double an_z = a_nm[idx_p] * z;
                double bn_r2 = b_nm[idx_p] * r2;
                double c0 = an_z * c1 - bn_r2 * c2;
                if (m == 0) {
                    out[n * n] = c0;
                } else {
                    double s0 = an_z * s1 - bn_r2 * s2;
                    int32_t base = n * n + 2 * m - 1;
                    out[base] = sqrt2 * c0;
                    out[base + 1] = sqrt2 * s0;
                    s2 = s1; s1 = s0;
                }
                c2 = c1; c1 = c0;
            }
        }
    }
}

static inline void apply_diff_csr(
    int32_t n_sh, const int32_t *offs, const int32_t *cols, const double *vals,
    const double *in, double *out
) {
    for (int32_t r = 0; r < n_sh; ++r) {
        double acc = 0.0;
        for (int32_t k = offs[r]; k < offs[r + 1]; ++k) {
            acc += vals[k] * in[cols[k]];
        }
        out[r] = acc;
    }
}

static inline void apply_diff_csr_t(
    int32_t n_sh, const int32_t *offs, const int32_t *cols, const double *vals,
    const double *in, double *out
) {
    memset(out, 0, (size_t)n_sh * sizeof(double));
    for (int32_t r = 0; r < n_sh; ++r) {
        double v = in[r];
        if (v == 0.0) continue;
        for (int32_t k = offs[r]; k < offs[r + 1]; ++k) {
            out[cols[k]] += vals[k] * v;
        }
    }
}

/* -------------------------------------------------------------------------
 * 2D Scalar P2P & Direct Kernels (Laplace, Yukawa, Helmholtz; pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */


static inline void p2p_2d_real_range_pg3(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double k2 = kappa * kappa;
    const double k3 = k2 * kappa;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 2 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 2 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double up = 0.0, gx = 0.0, gy = 0.0;
            double hxx = 0.0, hxy = 0.0, hyy = 0.0;

            if (kernel_id == 0) {
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j];
                    double r2 = dx * dx + dy * dy;
                    if (r2 == 0.0) continue;
                    double inv_r2 = 1.0 / r2;
                    double a0 = 0.5 * log(r2);
                    double a1 = inv_r2;
                    double a2 = -2.0 * inv_r2 * inv_r2;
                    double a3 = 8.0 * inv_r2 * inv_r2 * inv_r2;
                    if (has_chg) {
                        double qj = qd[j];
                        up += qj * a0;
                        if (pg >= 2) {
                            gx += qj * a1 * dx;
                            gy += qj * a1 * dy;
                        }
                        if (pg == 3) {
                            hxx += qj * (a1 + a2 * dx * dx);
                            hxy += qj * (a2 * dx * dy);
                            hyy += qj * (a1 + a2 * dy * dy);
                        }
                    }
                    if (has_dip) {
                        double px = dpx[j], py = dpy[j];
                        double alpha = px * dx + py * dy;
                        up -= a1 * alpha;
                        if (pg >= 2) {
                            gx -= a1 * px + a2 * alpha * dx;
                            gy -= a1 * py + a2 * alpha * dy;
                        }
                        if (pg == 3) {
                            hxx -= a2 * (alpha + 2.0 * px * dx) + a3 * alpha * dx * dx;
                            hxy -= a2 * (px * dy + py * dx) + a3 * alpha * dx * dy;
                            hyy -= a2 * (alpha + 2.0 * py * dy) + a3 * alpha * dy * dy;
                        }
                    }
                }
            } else {
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j];
                    double r2 = dx * dx + dy * dy;
                    if (r2 == 0.0) continue;
                    double r = sqrt(r2);
                    double inv_r = 1.0 / r;
                    double inv_r2 = inv_r * inv_r;
                    double kr = kappa * r;
                    double k0, k1;
                    bessel_k01_scalar(kr, &k0, &k1);
                    double a0 = k0;
                    double a1 = -kappa * k1 * inv_r;
                    double a2 = 0.0, a3 = 0.0;
                    if (pg >= 2 || has_dip) {
                        double kv2 = k0 + (2.0 / kr) * k1;
                        a2 = k2 * kv2 * inv_r2;
                        if (pg == 3 && has_dip) {
                            double kv3 = k1 + (4.0 / kr) * kv2;
                            a3 = -k3 * kv3 * inv_r2 * inv_r;
                        }
                    }
                    if (has_chg) {
                        double qj = qd[j];
                        up += qj * a0;
                        if (pg >= 2) {
                            gx += qj * a1 * dx;
                            gy += qj * a1 * dy;
                        }
                        if (pg == 3) {
                            hxx += qj * (a1 + a2 * dx * dx);
                            hxy += qj * (a2 * dx * dy);
                            hyy += qj * (a1 + a2 * dy * dy);
                        }
                    }
                    if (has_dip) {
                        double px = dpx[j], py = dpy[j];
                        double alpha = px * dx + py * dy;
                        up -= a1 * alpha;
                        if (pg >= 2) {
                            gx -= a1 * px + a2 * alpha * dx;
                            gy -= a1 * py + a2 * alpha * dy;
                        }
                        if (pg == 3) {
                            hxx -= a2 * (alpha + 2.0 * px * dx) + a3 * alpha * dx * dx;
                            hxy -= a2 * (px * dy + py * dx) + a3 * alpha * dx * dy;
                            hyy -= a2 * (alpha + 2.0 * py * dy) + a3 * alpha * dy * dy;
                        }
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) {
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
            }
            if (pg == 3) {
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hyyd[i] += scale * hyy;
            }
        }
    }
}

void classical_ext_list1_2d_yukawa(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_2d_real_range_pg3(
                kernel_id, nd, has_chg, has_dip, pg, kappa, scale,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy, q, dip,
                pot, grad, hess
            );
        }
    }
}

void classical_ext_direct_2d_yukawa(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_2d_real_range_pg3(
            kernel_id, nd, has_chg, has_dip, pg, kappa, scale,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy, q, dip,
            pot, grad, hess
        );
    }
}

static inline void p2p_2d_helm_range_pg3(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double k2r = kr * kr - ki * ki, k2i = 2.0 * kr * ki;
    const double k3r = k2r * kr - k2i * ki, k3i = k2r * ki + k2i * kr;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qrd = has_chg ? (qr + (int64_t)d * ns_l) : NULL;
        const double *qid = has_chg ? (qi + (int64_t)d * ns_l) : NULL;
        const double *dxrd = has_dip ? (dr + (int64_t)d * 2 * ns_l) : NULL;
        const double *dyrd = has_dip ? (dxrd + ns_l) : NULL;
        const double *dxid = has_dip ? (di + (int64_t)d * 2 * ns_l) : NULL;
        const double *dyid = has_dip ? (dxid + ns_l) : NULL;
        double *prd = pr + (int64_t)d * nt_l;
        double *pid = pi + (int64_t)d * nt_l;
        double *gxrd = (pg >= 2) ? (gr + (int64_t)d * 2 * nt_l) : NULL;
        double *gyrd = (pg >= 2) ? (gxrd + nt_l) : NULL;
        double *gxid = (pg >= 2) ? (gi + (int64_t)d * 2 * nt_l) : NULL;
        double *gyid = (pg >= 2) ? (gxid + nt_l) : NULL;
        double *hxxr = (pg == 3) ? (hr + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyr = (pg == 3) ? (hxxr + nt_l) : NULL;
        double *hyyr = (pg == 3) ? (hxxr + 2 * nt_l) : NULL;
        double *hxxi = (pg == 3) ? (hi + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyi = (pg == 3) ? (hxxi + nt_l) : NULL;
        double *hyyi = (pg == 3) ? (hxxi + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double upr = 0.0, upi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
            double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, yyr = 0.0, yyi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double zr = kr * r, zi = ki * r;
                double h0r, h0i, h1r, h1i;
                hankel1_01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
                /* A0 = H0, A1 = -(k/r)*H1 */
                double a0r = h0r, a0i = h0i;
                double a1r = -(kr * h1r - ki * h1i) * inv_r;
                double a1i = -(kr * h1i + ki * h1r) * inv_r;
                double a2r = 0.0, a2i = 0.0, a3r = 0.0, a3i = 0.0;
                if (pg >= 2 || has_dip) {
                    double inv_z2 = 1.0 / (zr * zr + zi * zi);
                    double izr = zr * inv_z2, izi = -zi * inv_z2;
                    /* H2 = (2/z)*H1 - H0 */
                    double h2r = 2.0 * (izr * h1r - izi * h1i) - h0r;
                    double h2i = 2.0 * (izr * h1i + izi * h1r) - h0i;
                    a2r = (k2r * h2r - k2i * h2i) * inv_r2;
                    a2i = (k2r * h2i + k2i * h2r) * inv_r2;
                    if (pg == 3 && has_dip) {
                        /* H3 = (4/z)*H2 - H1 */
                        double h3r = 4.0 * (izr * h2r - izi * h2i) - h1r;
                        double h3i = 4.0 * (izr * h2i + izi * h2r) - h1i;
                        double ir3 = inv_r2 * inv_r;
                        a3r = -(k3r * h3r - k3i * h3i) * ir3;
                        a3i = -(k3r * h3i + k3i * h3r) * ir3;
                    }
                }
                if (has_chg) {
                    double qjr = qrd[j], qji = qid[j];
                    upr += qjr * a0r - qji * a0i;
                    upi += qjr * a0i + qji * a0r;
                    if (pg >= 2) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        gxr += qa1r * dx; gxi += qa1i * dx;
                        gyr += qa1r * dy; gyi += qa1i * dy;
                    }
                    if (pg == 3) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        double qa2r = qjr * a2r - qji * a2i;
                        double qa2i = qjr * a2i + qji * a2r;
                        xxr += qa1r + qa2r * dx * dx;
                        xxi += qa1i + qa2i * dx * dx;
                        xyr += qa2r * dx * dy;
                        xyi += qa2i * dx * dy;
                        yyr += qa1r + qa2r * dy * dy;
                        yyi += qa1i + qa2i * dy * dy;
                    }
                }
                if (has_dip) {
                    double pxr = dxrd[j], pxi = dxid[j];
                    double pyr = dyrd[j], pyi = dyid[j];
                    double alr = pxr * dx + pyr * dy;
                    double ali = pxi * dx + pyi * dy;
                    upr -= a1r * alr - a1i * ali;
                    upi -= a1r * ali + a1i * alr;
                    if (pg >= 2) {
                        double a2alr = a2r * alr - a2i * ali;
                        double a2ali = a2r * ali + a2i * alr;
                        gxr -= (a1r * pxr - a1i * pxi) + a2alr * dx;
                        gxi -= (a1r * pxi + a1i * pxr) + a2ali * dx;
                        gyr -= (a1r * pyr - a1i * pyi) + a2alr * dy;
                        gyi -= (a1r * pyi + a1i * pyr) + a2ali * dy;
                    }
                    if (pg == 3) {
                        double a3alr = a3r * alr - a3i * ali;
                        double a3ali = a3r * ali + a3i * alr;
                        double txxr = alr + 2.0 * pxr * dx, txxi = ali + 2.0 * pxi * dx;
                        double txyr = pxr * dy + pyr * dx, txyi = pxi * dy + pyi * dx;
                        double tyyr = alr + 2.0 * pyr * dy, tyyi = ali + 2.0 * pyi * dy;
                        xxr -= (a2r * txxr - a2i * txxi) + a3alr * dx * dx;
                        xxi -= (a2r * txxi + a2i * txxr) + a3ali * dx * dx;
                        xyr -= (a2r * txyr - a2i * txyi) + a3alr * dx * dy;
                        xyi -= (a2r * txyi + a2i * txyr) + a3ali * dx * dy;
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3alr * dy * dy;
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ali * dy * dy;
                    }
                }
            }
            prd[i] += sc_r * upr - sc_i * upi;
            pid[i] += sc_r * upi + sc_i * upr;
            if (pg >= 2) {
                gxrd[i] += sc_r * gxr - sc_i * gxi;
                gxid[i] += sc_r * gxi + sc_i * gxr;
                gyrd[i] += sc_r * gyr - sc_i * gyi;
                gyid[i] += sc_r * gyi + sc_i * gyr;
            }
            if (pg == 3) {
                hxxr[i] += sc_r * xxr - sc_i * xxi;
                hxxi[i] += sc_r * xxi + sc_i * xxr;
                hxyr[i] += sc_r * xyr - sc_i * xyi;
                hxyi[i] += sc_r * xyi + sc_i * xyr;
                hyyr[i] += sc_r * yyr - sc_i * yyi;
                hyyi[i] += sc_r * yyi + sc_i * yyr;
            }
        }
    }
}

void classical_ext_list1_2d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki_i = l1_offs[b]; ki_i < l1_offs[b + 1]; ++ki_i) {
            int32_t sb = l1_boxes[ki_i];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_2d_helm_range_pg3(
                nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                qr, qi, dr, di, pr, pi, gr, gi, hr, hi
            );
        }
    }
}

void classical_ext_direct_2d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_2d_helm_range_pg3(
            nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy,
            qr, qi, dr, di, pr, pi, gr, gi, hr, hi
        );
    }
}

/* -------------------------------------------------------------------------
 * 2D Laplace Far-Field Engine (pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */

int32_t classical_ext_bessel2d_far_eval(
    int32_t is_helm, int32_t p, int32_t nd,
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double scale_re, double scale_im,
    double root_extent,
    int32_t n_boxes, int32_t n_leaves, int32_t max_depth,
    int32_t n_src, int32_t n_tgt,
    int32_t list3_p2p_thresh, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *children, const int32_t *is_leaf,
    const int32_t *coords_int, const double *centers,
    const int32_t *level_box_starts, const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l2_offs, const int32_t *l2_boxes,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dip_r, const double *dip_i,
    double *pot_r, double *pot_i, double *grad_r, double *grad_i,
    double *hess_r, double *hess_i, double *timings_out
) {
    const int32_t n_m = 2 * p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)n_m;
    const int64_t total_coeffs = (int64_t)n_boxes * box_stride;
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double kmag = hypot(kr_val, ki_val);
    /* k^2 / 4 and laplacian/2 = (-k^2/2 for helm, +kappa^2/2 for yukawa) */
    const double k2r = kr_val * kr_val - ki_val * ki_val;
    const double k2i = 2.0 * kr_val * ki_val;
    const double lap2_r = is_helm ? (-0.5 * k2r) : (0.5 * k2r);
    const double lap2_i = is_helm ? (-0.5 * k2i) : 0.0;

    double *mp_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *mp_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    if (!mp_re || !mp_im || !lc_re || !lc_im) {
        free(mp_re); free(mp_im); free(lc_re); free(lc_im);
        return -1;
    }

    double r_lvl[32], s_lvl[32];
    for (int32_t lv = 0; lv <= max_depth + 1; ++lv) {
        r_lvl[lv] = 0.5 * root_extent / (double)(1LL << lv);
        double ks = kmag * r_lvl[lv];
        if (ks < 1.0e-12) ks = 1.0e-12;
        s_lvl[lv] = (ks < 1.0) ? ks : 1.0;
    }

    /* 1. P2M */
    double t0 = ext_now_sec();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double rr_buf[76], ri_buf[76], cr_buf[76], sr_buf[76];
        double fr[160], fi[160];
        int32_t off = p + 1;
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy;
            double rho = hypot(dx, dy);
            double c1 = (rho > 0.0) ? (dx / rho) : 1.0;
            double s1_a = (rho > 0.0) ? (dy / rho) : 0.0;
            cr_buf[0] = 1.0; sr_buf[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr_buf[n] = cr_buf[n - 1] * c1 - sr_buf[n - 1] * s1_a;
                sr_buf[n] = sr_buf[n - 1] * c1 + cr_buf[n - 1] * s1_a;
            }
            if (!is_helm) {
                eval_scaled_bessel_i_2d(p + 1, kr_val * rho, sb, rr_buf);
                for (int32_t n = 0; n <= p + 1; ++n) ri_buf[n] = 0.0;
            } else {
                eval_scaled_bessel_j_2d_cplx(p + 1, kr_val * rho, ki_val * rho, sb, rr_buf, ri_buf);
            }
            for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                int32_t an = n < 0 ? -n : n;
                double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                double er = cr_buf[an], ei = (n >= 0) ? (-sr_buf[an]) : sr_buf[an];
                double br = sg * rr_buf[an], bi = sg * ri_buf[an];
                fr[n + off] = br * er - bi * ei;
                fi[n + off] = br * ei + bi * er;
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                if (has_chg) {
                    double qjr = qr[(int64_t)d * ns_l + i];
                    double qji = (is_helm && qi) ? qi[(int64_t)d * ns_l + i] : 0.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        double vr = fr[n + off], vi = fi[n + off];
                        mr[n + p] += qjr * vr - qji * vi;
                        mi[n + p] += qjr * vi + qji * vr;
                    }
                }
                if (has_dip) {
                    const double *dpr = dip_r + (int64_t)d * 2 * ns_l;
                    const double *dpi = (is_helm && dip_i) ? (dip_i + (int64_t)d * 2 * ns_l) : NULL;
                    double dxr = dpr[i], dyr = dpr[ns_l + i];
                    double dxi = dpi ? dpi[i] : 0.0, dyi = dpi ? dpi[ns_l + i] : 0.0;
                    double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                    double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                    double sign_p = is_helm ? -1.0 : 1.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                        int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                        double km_r = (am1 < an) ? kds_r : kms_r;
                        double km_i = (am1 < an) ? kds_i : kms_i;
                        double kp_r = (ap1 < an) ? kds_r : kms_r;
                        double kp_i = (ap1 < an) ? kds_i : kms_i;
                        double vm_r = dpr_m * fr[n - 1 + off] - dpi_m * fi[n - 1 + off];
                        double vm_i = dpr_m * fi[n - 1 + off] + dpi_m * fr[n - 1 + off];
                        double vp_r = sign_p * (dpr_p * fr[n + 1 + off] - dpi_p * fi[n + 1 + off]);
                        double vp_i = sign_p * (dpr_p * fi[n + 1 + off] + dpi_p * fr[n + 1 + off]);
                        mr[n + p] += (km_r * vm_r - km_i * vm_i) + (kp_r * vp_r - kp_i * vp_i);
                        mi[n + p] += (km_r * vm_i + km_i * vm_r) + (kp_r * vp_i + kp_i * vp_r);
                    }
                }
            }
        }
    }
    double t1 = ext_now_sec(); timings_out[0] = t1 - t0;

    /* 2. M2M */
    for (int32_t lv = max_depth - 1; lv >= 2; --lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double rp = r_lvl[lv], sp = s_lvl[lv], sc = s_lvl[lv + 1];
        double rho = 0.5 * sqrt(2.0) * rp;
        double rr_m[152], ri_m[152];
        if (!is_helm) {
            eval_scaled_bessel_i_2d(2 * p, kr_val * rho, sp, rr_m);
            for (int32_t k = 0; k <= 2 * p; ++k) ri_m[k] = 0.0;
        } else {
            eval_scaled_bessel_j_2d_cplx(2 * p, kr_val * rho, ki_val * rho, sp, rr_m, ri_m);
        }
        double *tr_m2m = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        double *ti_m2m = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        if (!tr_m2m || !ti_m2m) {
            free(tr_m2m); free(ti_m2m); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ratio = sc / sp;
        for (int32_t ch = 0; ch < 4; ++ch) {
            double dx = (ch & 1) ? 0.5 * rp : -0.5 * rp;
            double dy = (ch & 2) ? 0.5 * rp : -0.5 * rp;
            double phi = atan2(dy, dx);
            for (int32_t n = -p; n <= p; ++n) {
                int32_t an = n < 0 ? -n : n;
                for (int32_t m = -p; m <= p; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    int32_t dnm = n - m;
                    int32_t ad = dnm < 0 ? -dnm : dnm;
                    double sg = (is_helm && dnm < 0 && (ad & 1)) ? -1.0 : 1.0;
                    double sc_f = pow_int_pos(ratio, am) * pow_int_pos(sp, am + ad - an) * sg;
                    double ang = -(double)dnm * phi;
                    double ca = cos(ang), sa = sin(ang);
                    double br = sc_f * rr_m[ad], bi = sc_f * ri_m[ad];
                    int32_t idx = (ch * n_m + (n + p)) * n_m + (m + p);
                    tr_m2m[idx] = br * ca - bi * sa;
                    ti_m2m[idx] = br * sa + bi * ca;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || src_end[b] <= src_start[b]) continue;
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || src_end[c] <= src_start[c]) continue;
                const double *tr = tr_m2m + ch * n_m * n_m;
                const double *ti = ti_m2m + ch * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *cmr = mp_re + (int64_t)c * box_stride + (int64_t)d * n_m;
                    const double *cmi = mp_im + (int64_t)c * box_stride + (int64_t)d * n_m;
                    double *pmr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *pmi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    for (int32_t n = 0; n < n_m; ++n) {
                        const double *tr_r = tr + n * n_m, *ti_r = ti + n * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t m = 0; m < n_m; ++m) {
                            ar += tr_r[m] * cmr[m] - ti_r[m] * cmi[m];
                            ai += tr_r[m] * cmi[m] + ti_r[m] * cmr[m];
                        }
                        pmr[n] += ar; pmi[n] += ai;
                    }
                }
            }
        }
        free(tr_m2m); free(ti_m2m);
    }
    double t2 = ext_now_sec(); timings_out[1] = t2 - t1;

    /* 3. List-2 M2L */
    for (int32_t lv = 2; lv <= max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        if (b1 <= b0) continue;
        double h_lv = 2.0 * r_lvl[lv], sl = s_lvl[lv];
        double *m2l_r = (double *)calloc((size_t)(49 * n_m * n_m), sizeof(double));
        double *m2l_i = (double *)calloc((size_t)(49 * n_m * n_m), sizeof(double));
        if (!m2l_r || !m2l_i) {
            free(m2l_r); free(m2l_i); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ur[152], ui[152];
        for (int32_t dx_i = -3; dx_i <= 3; ++dx_i) {
            for (int32_t dy_i = -3; dy_i <= 3; ++dy_i) {
                if (dx_i >= -1 && dx_i <= 1 && dy_i >= -1 && dy_i <= 1) continue;
                int32_t slot = (dx_i + 3) * 7 + (dy_i + 3);
                double rx = (double)dx_i * h_lv, ry = (double)dy_i * h_lv;
                double R = hypot(rx, ry), alpha = atan2(ry, rx);
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(2 * p, kr_val * R, sl, ur);
                    for (int32_t k = 0; k <= 2 * p; ++k) ui[k] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(2 * p, kr_val * R, ki_val * R, sl, ur, ui);
                }
                double *tr = m2l_r + slot * n_m * n_m, *ti = m2l_i + slot * n_m * n_m;
                for (int32_t l = -p; l <= p; ++l) {
                    int32_t al = l < 0 ? -l : l;
                    double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t dnl = n - l, ad = dnl < 0 ? -dnl : dnl;
                        double sg = (is_helm && dnl < 0 && (ad & 1)) ? -1.0 : 1.0;
                        double cf = lsgn * sg * pow_int_pos(sl, al + an - ad);
                        double ang = (double)dnl * alpha;
                        double ca = cos(ang), sa = sin(ang);
                        double br = cf * ur[ad], bi = cf * ui[ad];
                        tr[(l + p) * n_m + (n + p)] = br * ca - bi * sa;
                        ti[(l + p) * n_m + (n + p)] = br * sa + bi * ca;
                    }
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t ls = l2_offs[b], le = l2_offs[b + 1];
            if (le <= ls) continue;
            int32_t bix = coords_int[2 * b], biy = coords_int[2 * b + 1];
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l2_boxes[ki_i];
                int32_t dx_i = bix - coords_int[2 * s], dy_i = biy - coords_int[2 * s + 1];
                int32_t slot = (dx_i + 3) * 7 + (dy_i + 3);
                const double *tr = m2l_r + slot * n_m * n_m, *ti = m2l_i + slot * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_m;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_m;
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    for (int32_t l = 0; l < n_m; ++l) {
                        const double *tr_r = tr + l * n_m, *ti_r = ti + l * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t n = 0; n < n_m; ++n) {
                            ar += tr_r[n] * smr[n] - ti_r[n] * smi[n];
                            ai += tr_r[n] * smi[n] + ti_r[n] * smr[n];
                        }
                        tlr[l] += ar; tli[l] += ai;
                    }
                }
            }
        }
        free(m2l_r); free(m2l_i);
    }
    double t3 = ext_now_sec(); timings_out[2] = t3 - t2;

    /* 4. List-3 M2P (pg = 1, 2, 3) */
    const int32_t pad = (pg == 3) ? 2 : 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l3_boxes[ki_i];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                if (!is_helm) {
                    p2p_2d_real_range_pg3(
                        1, nd, has_chg, has_dip, pg, kr_val, scale_re,
                        t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                        qr, dip_r, pot_r, grad_r, hess_r
                    );
                } else {
                    p2p_2d_helm_range_pg3(
                        nd, has_chg, has_dip, pg, kr_val, ki_val, scale_re, scale_im,
                        t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                        qr, qi, dip_r, dip_i, pot_r, pot_i, grad_r, grad_i, hess_r, hess_i
                    );
                }
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double ss = s_lvl[level[s]], inv_ss = 1.0 / ss;
            double ss2 = ss * ss, inv_ss2 = inv_ss * inv_ss;
            double kds_r = 0.5 * kr_val * inv_ss, kds_i = 0.5 * ki_val * inv_ss;
            double kms_r = 0.5 * kr_val * ss, kms_i = 0.5 * ki_val * ss;
            double qk2_r = 0.25 * k2r, qk2_i = 0.25 * k2i;
            double ur[78], ui[78], cr_b[78], sr_b[78];
            double fr[164], fi[164];
            int32_t off = p + pad;
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy;
                double r = hypot(dx, dy);
                double c1 = dx / r, s1_a = dy / r;
                cr_b[0] = 1.0; sr_b[0] = 0.0;
                for (int32_t n = 1; n <= p + pad; ++n) {
                    cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                    sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
                }
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(p + pad, kr_val * r, ss, ur);
                    for (int32_t n = 0; n <= p + pad; ++n) ui[n] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(p + pad, kr_val * r, ki_val * r, ss, ur, ui);
                }
                for (int32_t n = -(p + pad); n <= p + pad; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                    double er = cr_b[an], ei = (n >= 0) ? sr_b[an] : -sr_b[an];
                    double br = sg * ur[an], bi = sg * ui[an];
                    fr[n + off] = br * er - bi * ei;
                    fi[n + off] = br * ei + bi * er;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_m;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_m;
                    double upr = 0.0, upi = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                    double dz2r = 0.0, dz2i = 0.0, dzb2r = 0.0, dzb2i = 0.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        double mr = smr[n + p], mi = smi[n + p];
                        double vr = fr[n + off], vi = fi[n + off];
                        upr += mr * vr - mi * vi;
                        upi += mr * vi + mi * vr;
                        if (pg >= 2) {
                            int32_t an = n < 0 ? -n : n;
                            int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                            int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                            double fm_r = (am1 > an) ? kds_r : kms_r;
                            double fm_i = (am1 > an) ? kds_i : kms_i;
                            double fp_r = (ap1 > an) ? kds_r : kms_r;
                            double fp_i = (ap1 > an) ? kds_i : kms_i;
                            double tm_r = fm_r * fr[n - 1 + off] - fm_i * fi[n - 1 + off];
                            double tm_i = fm_r * fi[n - 1 + off] + fm_i * fr[n - 1 + off];
                            double tp_r = fp_r * fr[n + 1 + off] - fp_i * fi[n + 1 + off];
                            double tp_i = fp_r * fi[n + 1 + off] + fp_i * fr[n + 1 + off];
                            double dx_fr, dx_fi, dy_fr, dy_fi;
                            if (is_helm) {
                                dx_fr = tm_r - tp_r; dx_fi = tm_i - tp_i;
                                dy_fr = -(tm_i + tp_i); dy_fi = tm_r + tp_r;
                            } else {
                                dx_fr = -(tm_r + tp_r); dx_fi = -(tm_i + tp_i);
                                dy_fr = -(tp_i - tm_i); dy_fi = tp_r - tm_r;
                            }
                            gxr += mr * dx_fr - mi * dx_fi;
                            gxi += mr * dx_fi + mi * dx_fr;
                            gyr += mr * dy_fr - mi * dy_fi;
                            gyi += mr * dy_fi + mi * dy_fr;
                        }
                        if (pg == 3) {
                            int32_t an = n < 0 ? -n : n;
                            int32_t am2 = (n - 2) < 0 ? -(n - 2) : (n - 2);
                            int32_t ap2 = (n + 2) < 0 ? -(n + 2) : (n + 2);
                            double sm2 = (am2 == an) ? 1.0 : ((am2 > an) ? inv_ss2 : ss2);
                            double sp2 = (ap2 == an) ? 1.0 : ((ap2 > an) ? inv_ss2 : ss2);
                            double wm_r = sm2 * (qk2_r * fr[n - 2 + off] - qk2_i * fi[n - 2 + off]);
                            double wm_i = sm2 * (qk2_r * fi[n - 2 + off] + qk2_i * fr[n - 2 + off]);
                            double wp_r = sp2 * (qk2_r * fr[n + 2 + off] - qk2_i * fi[n + 2 + off]);
                            double wp_i = sp2 * (qk2_r * fi[n + 2 + off] + qk2_i * fr[n + 2 + off]);
                            dz2r += mr * wm_r - mi * wm_i;
                            dz2i += mr * wm_i + mi * wm_r;
                            dzb2r += mr * wp_r - mi * wp_i;
                            dzb2i += mr * wp_i + mi * wp_r;
                        }
                    }
                    pot_r[(int64_t)d * nt_l + i] += scale_re * upr - scale_im * upi;
                    if (is_helm && pot_i) pot_i[(int64_t)d * nt_l + i] += scale_re * upi + scale_im * upr;
                    if (pg >= 2) {
                        double *gpr = grad_r + (int64_t)d * 2 * nt_l;
                        gpr[i] += scale_re * gxr - scale_im * gxi;
                        gpr[nt_l + i] += scale_re * gyr - scale_im * gyi;
                        if (is_helm && grad_i) {
                            double *gpi = grad_i + (int64_t)d * 2 * nt_l;
                            gpi[i] += scale_re * gxi + scale_im * gxr;
                            gpi[nt_l + i] += scale_re * gyi + scale_im * gyr;
                        }
                    }
                    if (pg == 3) {
                        double l2u_r = lap2_r * upr - lap2_i * upi;
                        double l2u_i = lap2_r * upi + lap2_i * upr;
                        double s_r = dz2r + dzb2r, s_i = dz2i + dzb2i;
                        double d_r = dz2r - dzb2r, d_i = dz2i - dzb2i;
                        double hxx_r = s_r + l2u_r, hxx_i = s_i + l2u_i;
                        double hyy_r = -s_r + l2u_r, hyy_i = -s_i + l2u_i;
                        double hxy_r = -d_i, hxy_i = d_r;
                        double *hpr = hess_r + (int64_t)d * 3 * nt_l;
                        hpr[i] += scale_re * hxx_r - scale_im * hxx_i;
                        hpr[nt_l + i] += scale_re * hxy_r - scale_im * hxy_i;
                        hpr[2 * nt_l + i] += scale_re * hyy_r - scale_im * hyy_i;
                        if (is_helm && hess_i) {
                            double *hpi = hess_i + (int64_t)d * 3 * nt_l;
                            hpi[i] += scale_re * hxx_i + scale_im * hxx_r;
                            hpi[nt_l + i] += scale_re * hxy_i + scale_im * hxy_r;
                            hpi[2 * nt_l + i] += scale_re * hyy_i + scale_im * hyy_r;
                        }
                    }
                }
            }
        }
    }
    double t4 = ext_now_sec(); timings_out[3] = t4 - t3;

    /* 5. List-4 P2L */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l4_boxes[ki_i];
                if (!is_helm) {
                    p2p_2d_real_range_pg3(
                        1, nd, has_chg, has_dip, pg, kr_val, scale_re,
                        t0_b, t1_b, src_start[s], src_end[s],
                        n_src, n_tgt, tx, ty, sx, sy, qr, dip_r, pot_r, grad_r, hess_r
                    );
                } else {
                    p2p_2d_helm_range_pg3(
                        nd, has_chg, has_dip, pg, kr_val, ki_val, scale_re, scale_im,
                        t0_b, t1_b, src_start[s], src_end[s],
                        n_src, n_tgt, tx, ty, sx, sy,
                        qr, qi, dip_r, dip_i, pot_r, pot_i, grad_r, grad_i, hess_r, hess_i
                    );
                }
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double ur[76], ui[76], cr_b[76], sr_b[76];
        double hr[160], hi[160];
        int32_t off = p + 1;
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l4_boxes[ki_i];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = bx - sx[j], dy = by - sy[j];
                double R = hypot(dx, dy);
                double c1 = dx / R, s1_a = dy / R;
                cr_b[0] = 1.0; sr_b[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                    sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
                }
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(p + 1, kr_val * R, sb, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(p + 1, kr_val * R, ki_val * R, sb, ur, ui);
                }
                for (int32_t m = -(p + 1); m <= p + 1; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    double sg = (is_helm && m < 0 && (am & 1)) ? -1.0 : 1.0;
                    double er = cr_b[am], ei = (m >= 0) ? sr_b[am] : -sr_b[am];
                    double br = sg * ur[am], bi = sg * ui[am];
                    hr[m + off] = br * er - bi * ei;
                    hi[m + off] = br * ei + bi * er;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    if (has_chg) {
                        double qjr = qr[(int64_t)d * ns_l + j];
                        double qji = (is_helm && qi) ? qi[(int64_t)d * ns_l + j] : 0.0;
                        for (int32_t l = -p; l <= p; ++l) {
                            int32_t al = l < 0 ? -l : l;
                            double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                            double vr = lsgn * hr[-l + off], vi = lsgn * hi[-l + off];
                            tlr[l + p] += qjr * vr - qji * vi;
                            tli[l + p] += qjr * vi + qji * vr;
                        }
                    }
                    if (has_dip) {
                        const double *dpr = dip_r + (int64_t)d * 2 * ns_l;
                        const double *dpi = (is_helm && dip_i) ? (dip_i + (int64_t)d * 2 * ns_l) : NULL;
                        double dxr = dpr[j], dyr = dpr[ns_l + j];
                        double dxi = dpi ? dpi[j] : 0.0, dyi = dpi ? dpi[ns_l + j] : 0.0;
                        double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                        double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                        double sign_p = is_helm ? -1.0 : 1.0;
                        for (int32_t l = -p; l <= p; ++l) {
                            int32_t al = l < 0 ? -l : l;
                            double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                            int32_t m1 = 1 - l, m2 = -1 - l;
                            int32_t a1 = m1 < 0 ? -m1 : m1, a2 = m2 < 0 ? -m2 : m2;
                            double f1r = (a1 > al) ? kds_r : kms_r;
                            double f1i = (a1 > al) ? kds_i : kms_i;
                            double f2r = (a2 > al) ? kds_r : kms_r;
                            double f2i = (a2 > al) ? kds_i : kms_i;
                            double t1r = dpr_m * hr[m1 + off] - dpi_m * hi[m1 + off];
                            double t1i = dpr_m * hi[m1 + off] + dpi_m * hr[m1 + off];
                            double t2r = sign_p * (dpr_p * hr[m2 + off] - dpi_p * hi[m2 + off]);
                            double t2i = sign_p * (dpr_p * hi[m2 + off] + dpi_p * hr[m2 + off]);
                            tlr[l + p] += lsgn * ((f1r * t1r - f1i * t1i) + (f2r * t2r - f2i * t2i));
                            tli[l + p] += lsgn * ((f1r * t1i + f1i * t1r) + (f2r * t2i + f2i * t2r));
                        }
                    }
                }
            }
        }
    }
    double t5 = ext_now_sec(); timings_out[4] = t5 - t4;

    /* 6. L2L */
    for (int32_t lv = 2; lv < max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double rp = r_lvl[lv], sp = s_lvl[lv], sc = s_lvl[lv + 1];
        double rho = 0.5 * sqrt(2.0) * rp;
        double rr_l[152], ri_l[152];
        if (!is_helm) {
            eval_scaled_bessel_i_2d(2 * p, kr_val * rho, sp, rr_l);
            for (int32_t k = 0; k <= 2 * p; ++k) ri_l[k] = 0.0;
        } else {
            eval_scaled_bessel_j_2d_cplx(2 * p, kr_val * rho, ki_val * rho, sp, rr_l, ri_l);
        }
        double *tr_l2l = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        double *ti_l2l = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        if (!tr_l2l || !ti_l2l) {
            free(tr_l2l); free(ti_l2l); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ratio = sc / sp;
        for (int32_t ch = 0; ch < 4; ++ch) {
            double dx = (ch & 1) ? 0.5 * rp : -0.5 * rp;
            double dy = (ch & 2) ? 0.5 * rp : -0.5 * rp;
            double phi = atan2(dy, dx);
            for (int32_t l = -p; l <= p; ++l) {
                int32_t al = l < 0 ? -l : l;
                for (int32_t m = -p; m <= p; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    int32_t dml = m - l, ad = dml < 0 ? -dml : dml;
                    double sg = (is_helm && dml < 0 && (ad & 1)) ? -1.0 : 1.0;
                    double sc_f = pow_int_pos(ratio, al) * pow_int_pos(sp, al + ad - am) * sg;
                    double ang = (double)dml * phi;
                    double ca = cos(ang), sa = sin(ang);
                    double br = sc_f * rr_l[ad], bi = sc_f * ri_l[ad];
                    int32_t idx = (ch * n_m + (l + p)) * n_m + (m + p);
                    tr_l2l[idx] = br * ca - bi * sa;
                    ti_l2l[idx] = br * sa + bi * ca;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || tgt_end[b] <= tgt_start[b]) continue;
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || tgt_end[c] <= tgt_start[c]) continue;
                const double *tr = tr_l2l + ch * n_m * n_m, *ti = ti_l2l + ch * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *plr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    const double *pli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *clr = lc_re + (int64_t)c * box_stride + (int64_t)d * n_m;
                    double *cli = lc_im + (int64_t)c * box_stride + (int64_t)d * n_m;
                    for (int32_t l = 0; l < n_m; ++l) {
                        const double *tr_r = tr + l * n_m, *ti_r = ti + l * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t m = 0; m < n_m; ++m) {
                            ar += tr_r[m] * plr[m] - ti_r[m] * pli[m];
                            ai += tr_r[m] * pli[m] + ti_r[m] * plr[m];
                        }
                        clr[l] += ar; cli[l] += ai;
                    }
                }
            }
        }
        free(tr_l2l); free(ti_l2l);
    }
    double t6 = ext_now_sec(); timings_out[5] = t6 - t5;

    /* 7. L2P (pg = 1, 2, 3) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double sb2 = sb * sb, inv_sb2 = inv_sb * inv_sb;
        double kds_r = 0.5 * kr_val * inv_sb, kds_i = 0.5 * ki_val * inv_sb;
        double kms_r = 0.5 * kr_val * sb, kms_i = 0.5 * ki_val * sb;
        double qk2_r = 0.25 * k2r, qk2_i = 0.25 * k2i;
        double rr_b[78], ri_b[78], cr_b[78], sr_b[78];
        double fr[164], fi[164];
        int32_t off = p + pad;
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy;
            double r = hypot(dx, dy);
            double c1 = (r > 0.0) ? (dx / r) : 1.0;
            double s1_a = (r > 0.0) ? (dy / r) : 0.0;
            cr_b[0] = 1.0; sr_b[0] = 0.0;
            for (int32_t n = 1; n <= p + pad; ++n) {
                cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
            }
            if (!is_helm) {
                eval_scaled_bessel_i_2d(p + pad, kr_val * r, sb, rr_b);
                for (int32_t n = 0; n <= p + pad; ++n) ri_b[n] = 0.0;
            } else {
                eval_scaled_bessel_j_2d_cplx(p + pad, kr_val * r, ki_val * r, sb, rr_b, ri_b);
            }
            for (int32_t l = -(p + pad); l <= p + pad; ++l) {
                int32_t al = l < 0 ? -l : l;
                double sg = (is_helm && l < 0 && (al & 1)) ? -1.0 : 1.0;
                double er = cr_b[al], ei = (l >= 0) ? sr_b[al] : -sr_b[al];
                double br = sg * rr_b[al], bi = sg * ri_b[al];
                fr[l + off] = br * er - bi * ei;
                fi[l + off] = br * ei + bi * er;
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                const double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                double dz2r = 0.0, dz2i = 0.0, dzb2r = 0.0, dzb2i = 0.0;
                for (int32_t l = -p; l <= p; ++l) {
                    double lr = tlr[l + p], li_v = tli[l + p];
                    double vr = fr[l + off], vi = fi[l + off];
                    upr += lr * vr - li_v * vi;
                    upi += lr * vi + li_v * vr;
                    if (pg >= 2) {
                        int32_t al = l < 0 ? -l : l;
                        int32_t am1 = (l - 1) < 0 ? -(l - 1) : (l - 1);
                        int32_t ap1 = (l + 1) < 0 ? -(l + 1) : (l + 1);
                        double fm_r = (am1 < al) ? kds_r : kms_r;
                        double fm_i = (am1 < al) ? kds_i : kms_i;
                        double fp_r = (ap1 < al) ? kds_r : kms_r;
                        double fp_i = (ap1 < al) ? kds_i : kms_i;
                        double tm_r = fm_r * fr[l - 1 + off] - fm_i * fi[l - 1 + off];
                        double tm_i = fm_r * fi[l - 1 + off] + fm_i * fr[l - 1 + off];
                        double tp_r = fp_r * fr[l + 1 + off] - fp_i * fi[l + 1 + off];
                        double tp_i = fp_r * fi[l + 1 + off] + fp_i * fr[l + 1 + off];
                        double dx_fr, dx_fi, dy_fr, dy_fi;
                        if (is_helm) {
                            dx_fr = tm_r - tp_r; dx_fi = tm_i - tp_i;
                            dy_fr = -(tm_i + tp_i); dy_fi = tm_r + tp_r;
                        } else {
                            dx_fr = tm_r + tp_r; dx_fi = tm_i + tp_i;
                            dy_fr = -(tm_i - tp_i); dy_fi = tm_r - tp_r;
                        }
                        gxr += lr * dx_fr - li_v * dx_fi;
                        gxi += lr * dx_fi + li_v * dx_fr;
                        gyr += lr * dy_fr - li_v * dy_fi;
                        gyi += lr * dy_fi + li_v * dy_fr;
                    }
                    if (pg == 3) {
                        int32_t al = l < 0 ? -l : l;
                        int32_t am2 = (l - 2) < 0 ? -(l - 2) : (l - 2);
                        int32_t ap2 = (l + 2) < 0 ? -(l + 2) : (l + 2);
                        /* r_{|l|} = J/I / s^{|l|}; need s^{|m|-|l|} * r_{|m|} */
                        double sm2 = (am2 == al) ? 1.0 : ((am2 < al) ? inv_sb2 : sb2);
                        double sp2 = (ap2 == al) ? 1.0 : ((ap2 < al) ? inv_sb2 : sb2);
                        double wm_r = sm2 * (qk2_r * fr[l - 2 + off] - qk2_i * fi[l - 2 + off]);
                        double wm_i = sm2 * (qk2_r * fi[l - 2 + off] + qk2_i * fr[l - 2 + off]);
                        double wp_r = sp2 * (qk2_r * fr[l + 2 + off] - qk2_i * fi[l + 2 + off]);
                        double wp_i = sp2 * (qk2_r * fi[l + 2 + off] + qk2_i * fr[l + 2 + off]);
                        dz2r += lr * wm_r - li_v * wm_i;
                        dz2i += lr * wm_i + li_v * wm_r;
                        dzb2r += lr * wp_r - li_v * wp_i;
                        dzb2i += lr * wp_i + li_v * wp_r;
                    }
                }
                pot_r[(int64_t)d * nt_l + i] += scale_re * upr - scale_im * upi;
                if (is_helm && pot_i) pot_i[(int64_t)d * nt_l + i] += scale_re * upi + scale_im * upr;
                if (pg >= 2) {
                    double *gpr = grad_r + (int64_t)d * 2 * nt_l;
                    gpr[i] += scale_re * gxr - scale_im * gxi;
                    gpr[nt_l + i] += scale_re * gyr - scale_im * gyi;
                    if (is_helm && grad_i) {
                        double *gpi = grad_i + (int64_t)d * 2 * nt_l;
                        gpi[i] += scale_re * gxi + scale_im * gxr;
                        gpi[nt_l + i] += scale_re * gyi + scale_im * gyr;
                    }
                }
                if (pg == 3) {
                    double l2u_r = lap2_r * upr - lap2_i * upi;
                    double l2u_i = lap2_r * upi + lap2_i * upr;
                    double s_r = dz2r + dzb2r, s_i = dz2i + dzb2i;
                    double d_r = dz2r - dzb2r, d_i = dz2i - dzb2i;
                    double hxx_r = s_r + l2u_r, hxx_i = s_i + l2u_i;
                    double hyy_r = -s_r + l2u_r, hyy_i = -s_i + l2u_i;
                    double hxy_r = -d_i, hxy_i = d_r;
                    double *hpr = hess_r + (int64_t)d * 3 * nt_l;
                    hpr[i] += scale_re * hxx_r - scale_im * hxx_i;
                    hpr[nt_l + i] += scale_re * hxy_r - scale_im * hxy_i;
                    hpr[2 * nt_l + i] += scale_re * hyy_r - scale_im * hyy_i;
                    if (is_helm && hess_i) {
                        double *hpi = hess_i + (int64_t)d * 3 * nt_l;
                        hpi[i] += scale_re * hxx_i + scale_im * hxx_r;
                        hpi[nt_l + i] += scale_re * hxy_i + scale_im * hxy_r;
                        hpi[2 * nt_l + i] += scale_re * hyy_i + scale_im * hyy_r;
                    }
                }
            }
        }
    }
    double t7 = ext_now_sec(); timings_out[6] = t7 - t6;

    free(mp_re); free(mp_im); free(lc_re); free(lc_im);
    return 0;
}

/* -------------------------------------------------------------------------
 * 3D Scalar P2P & Direct Kernels (Laplace, Yukawa, Helmholtz; pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */


static inline void fast_sincos_vec(double x, double *s_out, double *c_out) {
    /* Cody-Waite range reduction to [-pi/4, pi/4] + degree-13/14 minimax
     * polynomials (accurate to < 3e-16 for |x| < 1e5, fully SIMD-vectorizable). */
    const double inv_pio2 = 0.636619772367581343075535053490057448;
    const double pio2_hi  = 1.57079632673412561417e+00;
    const double pio2_mid = 6.07710050650619224932e-11;
    const double pio2_lo  = 2.02226624879595063154e-21;
    double fn = rint(x * inv_pio2);
    int64_t q = (int64_t)fn;
    double r = ((x - fn * pio2_hi) - fn * pio2_mid) - fn * pio2_lo;
    double r2 = r * r;
    double sp = r * (1.0 + r2 * (-1.66666666666666324348e-01
                    + r2 * ( 8.33333333332248946124e-03
                    + r2 * (-1.98412698298579493134e-04
                    + r2 * ( 2.75573137070700676789e-06
                    + r2 * (-2.50507602534068634195e-08
                    + r2 *   1.58969099521155010221e-10))))));
    double cp = 1.0 + r2 * (-5.00000000000000000000e-01
                    + r2 * ( 4.16666666666666019037e-02
                    + r2 * (-1.38888888888741095749e-03
                    + r2 * ( 2.48015872894767294178e-05
                    + r2 * (-2.75573143513906633035e-07
                    + r2 * ( 2.08757232129817482790e-09
                    + r2 * (-1.13596475577881948265e-11)))))));
    int64_t q0 = q & 1;
    int64_t q1 = q & 2;
    double sv = q0 ? cp : sp;
    double cv = q0 ? -sp : cp;
    double sgn = q1 ? -1.0 : 1.0;
    *s_out = sgn * sv;
    *c_out = sgn * cv;
}

static inline void p2p_3d_real_range_pg3(
    int32_t is_yukawa, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    if (!is_yukawa && has_chg && !has_dip && pg == 3) {
        for (int32_t d = 0; d < nd; ++d) {
            const double *qd = q + (int64_t)d * ns_l;
            double *pd = pot + (int64_t)d * nt_l;
            double *gxd = grad + (int64_t)d * 3 * nt_l;
            double *gyd = gxd + nt_l;
            double *gzd = gxd + 2 * nt_l;
            double *hxxd = hess + (int64_t)d * 6 * nt_l;
            double *hxyd = hxxd + nt_l;
            double *hxzd = hxxd + 2 * nt_l;
            double *hyyd = hxxd + 3 * nt_l;
            double *hyzd = hxxd + 4 * nt_l;
            double *hzzd = hxxd + 5 * nt_l;
            for (int32_t i = t0; i < t1; ++i) {
                double txi = tx[i], tyi = ty[i], tzi = tz[i];
                double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    double mask = (r2 > 0.0) ? 1.0 : 0.0;
                    double safe_r2 = (r2 > 0.0) ? r2 : 1.0;
                    double inv_r = mask / sqrt(safe_r2);
                    double inv_r2 = inv_r * inv_r;
                    double qj = qd[j];
                    double qa0 = qj * inv_r;
                    double qa1 = -qa0 * inv_r2;
                    double qa2 = -3.0 * qa1 * inv_r2;
                    up += qa0;
                    gx += qa1 * dx;
                    gy += qa1 * dy;
                    gz += qa1 * dz;
                    hxx += qa1 + qa2 * dx * dx;
                    hxy += qa2 * dx * dy;
                    hxz += qa2 * dx * dz;
                    hyy += qa1 + qa2 * dy * dy;
                    hyz += qa2 * dy * dz;
                    hzz += qa1 + qa2 * dz * dz;
                }
                pd[i] += scale * up;
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
                gzd[i] += scale * gz;
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hxzd[i] += scale * hxz;
                hyyd[i] += scale * hyy;
                hyzd[i] += scale * hyz;
                hzzd[i] += scale * hzz;
            }
        }
        return;
    }

    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 3 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        const double *dpz = has_dip ? (dpx + 2 * ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 3 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *gzd = (pg >= 2) ? (gxd + 2 * nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hxzd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 3 * nt_l) : NULL;
        double *hyzd = (pg == 3) ? (hxxd + 4 * nt_l) : NULL;
        double *hzzd = (pg == 3) ? (hxxd + 5 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
            double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;

            #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                double mask = (r2 > 0.0) ? 1.0 : 0.0;
                double safe_r2 = (r2 > 0.0) ? r2 : 1.0;
                double r = sqrt(safe_r2);
                double inv_r = mask / r;
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;
                double inv_r7 = inv_r5 * inv_r2;
                double a0, a1, a2, a3;
                if (!is_yukawa) {
                    a0 = inv_r;
                    a1 = -inv_r3;
                    a2 = 3.0 * inv_r5;
                    a3 = -15.0 * inv_r7;
                } else {
                    double kr = kappa * r;
                    double em = exp(-kr);
                    double kr2 = kr * kr;
                    a0 = em * inv_r;
                    a1 = -(1.0 + kr) * em * inv_r3;
                    a2 = (3.0 + 3.0 * kr + kr2) * em * inv_r5;
                    a3 = -(15.0 + 15.0 * kr + 6.0 * kr2 + kr2 * kr) * em * inv_r7;
                }
                if (has_chg) {
                    double qj = qd[j];
                    up += qj * a0;
                    if (pg >= 2) {
                        gx += qj * a1 * dx;
                        gy += qj * a1 * dy;
                        gz += qj * a1 * dz;
                    }
                    if (pg == 3) {
                        double qa2 = qj * a2;
                        hxx += qj * a1 + qa2 * dx * dx;
                        hxy += qa2 * dx * dy;
                        hxz += qa2 * dx * dz;
                        hyy += qj * a1 + qa2 * dy * dy;
                        hyz += qa2 * dy * dz;
                        hzz += qj * a1 + qa2 * dz * dz;
                    }
                }
                if (has_dip) {
                    double px = dpx[j], py = dpy[j], pz = dpz[j];
                    double al = px * dx + py * dy + pz * dz;
                    up -= a1 * al;
                    if (pg >= 2) {
                        double a2al = a2 * al;
                        gx -= a1 * px + a2al * dx;
                        gy -= a1 * py + a2al * dy;
                        gz -= a1 * pz + a2al * dz;
                    }
                    if (pg == 3) {
                        double a3al = a3 * al;
                        hxx -= a2 * (al + 2.0 * px * dx) + a3al * dx * dx;
                        hxy -= a2 * (px * dy + py * dx) + a3al * dx * dy;
                        hxz -= a2 * (px * dz + pz * dx) + a3al * dx * dz;
                        hyy -= a2 * (al + 2.0 * py * dy) + a3al * dy * dy;
                        hyz -= a2 * (py * dz + pz * dy) + a3al * dy * dz;
                        hzz -= a2 * (al + 2.0 * pz * dz) + a3al * dz * dz;
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) {
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
                gzd[i] += scale * gz;
            }
            if (pg == 3) {
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hxzd[i] += scale * hxz;
                hyyd[i] += scale * hyy;
                hyzd[i] += scale * hyz;
                hzzd[i] += scale * hzz;
            }
        }
    }
}

static inline void p2p_3d_helm_range_pg3(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *qr, const double *qi,
    const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qrd = has_chg ? (qr + (int64_t)d * ns_l) : NULL;
        const double *qid = has_chg ? (qi + (int64_t)d * ns_l) : NULL;
        const double *dxrd = has_dip ? (dr + (int64_t)d * 3 * ns_l) : NULL;
        const double *dyrd = has_dip ? (dxrd + ns_l) : NULL;
        const double *dzrd = has_dip ? (dxrd + 2 * ns_l) : NULL;
        const double *dxid = has_dip ? (di + (int64_t)d * 3 * ns_l) : NULL;
        const double *dyid = has_dip ? (dxid + ns_l) : NULL;
        const double *dzid = has_dip ? (dxid + 2 * ns_l) : NULL;
        double *prd = pr + (int64_t)d * nt_l;
        double *pid = pi + (int64_t)d * nt_l;
        double *gxrd = (pg >= 2) ? (gr + (int64_t)d * 3 * nt_l) : NULL;
        double *gyrd = (pg >= 2) ? (gxrd + nt_l) : NULL;
        double *gzrd = (pg >= 2) ? (gxrd + 2 * nt_l) : NULL;
        double *gxid = (pg >= 2) ? (gi + (int64_t)d * 3 * nt_l) : NULL;
        double *gyid = (pg >= 2) ? (gxid + nt_l) : NULL;
        double *gzid = (pg >= 2) ? (gxid + 2 * nt_l) : NULL;
        double *hxxr = (pg == 3) ? (hr + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyr = (pg == 3) ? (hxxr + nt_l) : NULL;
        double *hxzr = (pg == 3) ? (hxxr + 2 * nt_l) : NULL;
        double *hyyr = (pg == 3) ? (hxxr + 3 * nt_l) : NULL;
        double *hyzr = (pg == 3) ? (hxxr + 4 * nt_l) : NULL;
        double *hzzr = (pg == 3) ? (hxxr + 5 * nt_l) : NULL;
        double *hxxi = (pg == 3) ? (hi + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyi = (pg == 3) ? (hxxi + nt_l) : NULL;
        double *hxzi = (pg == 3) ? (hxxi + 2 * nt_l) : NULL;
        double *hyyi = (pg == 3) ? (hxxi + 3 * nt_l) : NULL;
        double *hyzi = (pg == 3) ? (hxxi + 4 * nt_l) : NULL;
        double *hzzi = (pg == 3) ? (hxxi + 5 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double upr = 0.0, upi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
            double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
            double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;
                double inv_r7 = inv_r5 * inv_r2;
                /* w = -i*k*r = ki*r - i*(kr*r) */
                double wr = ki * r, wi = -kr * r;
                double em = exp(-wr);
                double ezr = em * cos(kr * r), ezi = em * sin(kr * r);
                double a0r = ezr * inv_r, a0i = ezi * inv_r;
                /* 1 + w */
                double p1r = 1.0 + wr, p1i = wi;
                double a1r = -(p1r * ezr - p1i * ezi) * inv_r3;
                double a1i = -(p1r * ezi + p1i * ezr) * inv_r3;
                double w2r = wr * wr - wi * wi, w2i = 2.0 * wr * wi;
                double p2r = 3.0 + 3.0 * wr + w2r, p2i = 3.0 * wi + w2i;
                double a2r = (p2r * ezr - p2i * ezi) * inv_r5;
                double a2i = (p2r * ezi + p2i * ezr) * inv_r5;
                double w3r = w2r * wr - w2i * wi, w3i = w2r * wi + w2i * wr;
                double p3r = 15.0 + 15.0 * wr + 6.0 * w2r + w3r;
                double p3i = 15.0 * wi + 6.0 * w2i + w3i;
                double a3r = -(p3r * ezr - p3i * ezi) * inv_r7;
                double a3i = -(p3r * ezi + p3i * ezr) * inv_r7;

                if (has_chg) {
                    double qjr = qrd[j], qji = qid[j];
                    upr += qjr * a0r - qji * a0i;
                    upi += qjr * a0i + qji * a0r;
                    if (pg >= 2) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        gxr += qa1r * dx; gxi += qa1i * dx;
                        gyr += qa1r * dy; gyi += qa1i * dy;
                        gzr += qa1r * dz; gzi += qa1i * dz;
                    }
                    if (pg == 3) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        double qa2r = qjr * a2r - qji * a2i;
                        double qa2i = qjr * a2i + qji * a2r;
                        xxr += qa1r + qa2r * dx * dx; xxi += qa1i + qa2i * dx * dx;
                        xyr += qa2r * dx * dy;        xyi += qa2i * dx * dy;
                        xzr += qa2r * dx * dz;        xzi += qa2i * dx * dz;
                        yyr += qa1r + qa2r * dy * dy; yyi += qa1i + qa2i * dy * dy;
                        yzr += qa2r * dy * dz;        yzi += qa2i * dy * dz;
                        zzr += qa1r + qa2r * dz * dz; zzi += qa1i + qa2i * dz * dz;
                    }
                }
                if (has_dip) {
                    double pxr = dxrd[j], pxi = dxid[j];
                    double pyr = dyrd[j], pyi = dyid[j];
                    double pzr = dzrd[j], pzi = dzid[j];
                    double alr = pxr * dx + pyr * dy + pzr * dz;
                    double ali = pxi * dx + pyi * dy + pzi * dz;
                    upr -= a1r * alr - a1i * ali;
                    upi -= a1r * ali + a1i * alr;
                    if (pg >= 2) {
                        double a2alr = a2r * alr - a2i * ali;
                        double a2ali = a2r * ali + a2i * alr;
                        gxr -= (a1r * pxr - a1i * pxi) + a2alr * dx;
                        gxi -= (a1r * pxi + a1i * pxr) + a2ali * dx;
                        gyr -= (a1r * pyr - a1i * pyi) + a2alr * dy;
                        gyi -= (a1r * pyi + a1i * pyr) + a2ali * dy;
                        gzr -= (a1r * pzr - a1i * pzi) + a2alr * dz;
                        gzi -= (a1r * pzi + a1i * pzr) + a2ali * dz;
                    }
                    if (pg == 3) {
                        double a3alr = a3r * alr - a3i * ali;
                        double a3ali = a3r * ali + a3i * alr;
                        double txxr = alr + 2.0 * pxr * dx, txxi = ali + 2.0 * pxi * dx;
                        double txyr = pxr * dy + pyr * dx,  txyi = pxi * dy + pyi * dx;
                        double txzr = pxr * dz + pzr * dx,  txzi = pxi * dz + pzi * dx;
                        double tyyr = alr + 2.0 * pyr * dy, tyyi = ali + 2.0 * pyi * dy;
                        double tyzr = pyr * dz + pzr * dy,  tyzi = pyi * dz + pzi * dy;
                        double tzzr = alr + 2.0 * pzr * dz, tzzi = ali + 2.0 * pzi * dz;
                        xxr -= (a2r * txxr - a2i * txxi) + a3alr * dx * dx;
                        xxi -= (a2r * txxi + a2i * txxr) + a3ali * dx * dx;
                        xyr -= (a2r * txyr - a2i * txyi) + a3alr * dx * dy;
                        xyi -= (a2r * txyi + a2i * txyr) + a3ali * dx * dy;
                        xzr -= (a2r * txzr - a2i * txzi) + a3alr * dx * dz;
                        xzi -= (a2r * txzi + a2i * txzr) + a3ali * dx * dz;
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3alr * dy * dy;
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ali * dy * dy;
                        yzr -= (a2r * tyzr - a2i * tyzi) + a3alr * dy * dz;
                        yzi -= (a2r * tyzi + a2i * tyzr) + a3ali * dy * dz;
                        zzr -= (a2r * tzzr - a2i * tzzi) + a3alr * dz * dz;
                        zzi -= (a2r * tzzi + a2i * tzzr) + a3ali * dz * dz;
                    }
                }
            }
            prd[i] += sc * upr; pid[i] += sc * upi;
            if (pg >= 2) {
                gxrd[i] += sc * gxr; gxid[i] += sc * gxi;
                gyrd[i] += sc * gyr; gyid[i] += sc * gyi;
                gzrd[i] += sc * gzr; gzid[i] += sc * gzi;
            }
            if (pg == 3) {
                hxxr[i] += sc * xxr; hxxi[i] += sc * xxi;
                hxyr[i] += sc * xyr; hxyi[i] += sc * xyi;
                hxzr[i] += sc * xzr; hxzi[i] += sc * xzi;
                hyyr[i] += sc * yyr; hyyi[i] += sc * yyi;
                hyzr[i] += sc * yzr; hyzi[i] += sc * yzi;
                hzzr[i] += sc * zzr; hzzi[i] += sc * zzi;
            }
        }
    }
}

void classical_ext_fmm3d_p2m_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip,
    double kappa, double root_extent,
    int32_t n_leaves, int32_t n_src,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy, const double *sz,
    const double *q, const double *dip,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *mp
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;
    const int32_t is_yuk = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel
    {
        double H[1600], dHx[1600], dHy[1600], dHz[1600], fn[48];
        double *dip_acc = NULL;
        if (!is_yuk && has_dip) {
            dip_acc = (double *)malloc((size_t)(3 * nd * n_sh) * sizeof(double));
        }
        #pragma omp for schedule(dynamic, 4)
        for (int32_t li = 0; li < n_leaves; ++li) {
            int32_t b = leaf_boxes[li];
            int32_t s0 = src_start[b], s1 = src_end[b];
            if (s1 <= s0) continue;
            double hb = root_extent / (double)(1LL << level[b]);
            double inv_h = 1.0 / hb;
            double kh2 = (kappa * hb) * (kappa * hb);
            double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];

            if (!is_yuk && has_dip && dip_acc) {
                memset(dip_acc, 0, (size_t)(3 * nd * n_sh) * sizeof(double));
                for (int32_t i = s0; i < s1; ++i) {
                    double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
                    double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
                    eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                    for (int32_t d = 0; d < nd; ++d) {
                        double *m_out = mp + (int64_t)b * box_stride + (int64_t)d * n_sh;
                        double *mx = dip_acc + (int64_t)(3 * d) * n_sh;
                        double *my = mx + n_sh;
                        double *mz = my + n_sh;
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        double dpx = dp[i] * inv_h;
                        double dpy = dp[ns_l + i] * inv_h;
                        double dpz = dp[2 * ns_l + i] * inv_h;
                        if (has_chg) {
                            double qj = q[(int64_t)d * ns_l + i];
                            #pragma omp simd
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                double hv = H[mu];
                                m_out[mu] += qj * hv;
                                mx[mu] += dpx * hv;
                                my[mu] += dpy * hv;
                                mz[mu] += dpz * hv;
                            }
                        } else {
                            #pragma omp simd
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                double hv = H[mu];
                                mx[mu] += dpx * hv;
                                my[mu] += dpy * hv;
                                mz[mu] += dpz * hv;
                            }
                        }
                    }
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *m_out = mp + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    const double *mx = dip_acc + (int64_t)(3 * d) * n_sh;
                    const double *my = mx + n_sh;
                    const double *mz = my + n_sh;
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, mx, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, my, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, mz, dHz);
                    #pragma omp simd
                    for (int32_t mu = 0; mu < n_sh; ++mu) {
                        m_out[mu] += dHx[mu] + dHy[mu] + dHz[mu];
                    }
                }
                continue;
            }

            for (int32_t i = s0; i < s1; ++i) {
                double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
                double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
                eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                if (is_yuk) {
                    double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                    eval_reduced_bessel_i_3d(p + (has_dip ? 1 : 0), kappa * r_phys, fn);
                }
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *m_out = mp + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qj = has_chg ? q[(int64_t)d * ns_l + i] : 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    if (has_dip) {
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        dpx = dp[i] * inv_h;
                        dpy = dp[ns_l + i] * inv_h;
                        dpz = dp[2 * ns_l + i] * inv_h;
                    }
                    if (!is_yuk) {
                        if (has_chg && has_dip) {
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                m_out[mu] += qj * H[mu] + dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu];
                            }
                        } else if (has_chg) {
                            #pragma omp simd
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                m_out[mu] += qj * H[mu];
                            }
                        } else if (has_dip) {
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                m_out[mu] += dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu];
                            }
                        }
                    } else {
                        double ddot = dpx * xh + dpy * yh + dpz * zh;
                        for (int32_t n = 0; n <= p; ++n) {
                            double fn_n = fn[n];
                            double qf = qj * fn_n;
                            if (has_dip) {
                                qf += (kh2 * fn[n + 1] / (double)(2 * n + 3)) * ddot;
                            }
                            int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                            for (int32_t mu = s_i; mu < e_i; ++mu) {
                                double val = qf * H[mu];
                                if (has_dip) {
                                    val += fn_n * (dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu]);
                                }
                                m_out[mu] += val;
                            }
                        }
                    }
                }
            }
        }
        free(dip_acc);
    }
}

void classical_ext_fmm3d_list3_m2p_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt, int32_t list3_p2p_thresh,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip, const double *mp,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double gn[48];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_3d_real_range_pg3(
                    is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, q, dip, pot, grad, hess
                );
                continue;
            }
            double hs = root_extent / (double)(1LL << level[s]);
            double inv_hs = 1.0 / hs;
            double scx = centers[3 * s], scy = centers[3 * s + 1], scz = centers[3 * s + 2];
            double fac_pot = scale * inv_hs;
            double fac_grad = fac_pot * inv_hs;
            double fac_hess = fac_grad * inv_hs;

            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, dz = tz[i] - scz;
                double xh = dx * inv_hs, yh = dy * inv_hs, zh = dz * inv_hs;
                double r = sqrt(xh * xh + yh * yh + zh * zh);
                double inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
                if (is_yukawa) {
                    eval_reduced_bessel_k_3d(p + (pg - 1), kappa * sqrt(dx * dx + dy * dy + dz * dz), gn);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *sm = mp + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double g_n = is_yukawa ? gn[n] : 1.0;
                        double g_np1 = (pg >= 2) ? (is_yukawa ? gn[n + 1] : 1.0) : 0.0;
                        double g_np2 = (pg == 3) ? (is_yukawa ? gn[n + 2] : 1.0) : 0.0;
                        double rp_g = rp * inv_r;
                        double rp_h = rp_g * inv_r;
                        double c1 = -(double)(2 * n + 1) * g_np1;
                        double c2 = (double)((2 * n + 1) * (2 * n + 3)) * g_np2;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double sh = 0.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
                        double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double mv = sm[mu];
                            sh += mv * H[mu];
                            if (pg >= 2) {
                                sdx += mv * dHx[mu]; sdy += mv * dHy[mu]; sdz += mv * dHz[mu];
                            }
                            if (pg == 3) {
                                sxx += mv * dHxx[mu]; sxy += mv * dHxy[mu]; sxz += mv * dHxz[mu];
                                syy += mv * dHyy[mu]; syz += mv * dHyz[mu]; szz += mv * dHzz[mu];
                            }
                        }
                        up += (g_n * rp) * sh;
                        if (pg >= 2) {
                            gx += rp_g * (g_n * sdx + c1 * sh * ux);
                            gy += rp_g * (g_n * sdy + c1 * sh * uy);
                            gz += rp_g * (g_n * sdz + c1 * sh * uz);
                        }
                        if (pg == 3) {
                            hxx += rp_h * (g_n * sxx + c1 * (2.0 * ux * sdx + sh) + c2 * ux * ux * sh);
                            hxy += rp_h * (g_n * sxy + c1 * (ux * sdy + uy * sdx) + c2 * ux * uy * sh);
                            hxz += rp_h * (g_n * sxz + c1 * (ux * sdz + uz * sdx) + c2 * ux * uz * sh);
                            hyy += rp_h * (g_n * syy + c1 * (2.0 * uy * sdy + sh) + c2 * uy * uy * sh);
                            hyz += rp_h * (g_n * syz + c1 * (uy * sdz + uz * sdy) + c2 * uy * uz * sh);
                            hzz += rp_h * (g_n * szz + c1 * (2.0 * uz * sdz + sh) + c2 * uz * uz * sh);
                        }
                        rp = rp_g;
                    }
                    pot[(int64_t)d * nt_l + i] += fac_pot * up;
                    if (pg >= 2) {
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += fac_grad * gx;
                        gp[nt_l + i] += fac_grad * gy;
                        gp[2 * nt_l + i] += fac_grad * gz;
                    }
                    if (pg == 3) {
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += fac_hess * hxx;
                        hp[nt_l + i] += fac_hess * hxy;
                        hp[2 * nt_l + i] += fac_hess * hxz;
                        hp[3 * nt_l + i] += fac_hess * hyy;
                        hp[4 * nt_l + i] += fac_hess * hyz;
                        hp[5 * nt_l + i] += fac_hess * hzz;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_list4_p2l_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_boxes, int32_t n_src, int32_t n_tgt, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *is_leaf, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *loc, double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                p2p_3d_real_range_pg3(
                    is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                    t0_b, t1_b, src_start[s], src_end[s], n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, q, dip, pot, grad, hess
                );
            }
            continue;
        }
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_hb = 1.0 / hb;
        double bx = centers[3 * b], by = centers[3 * b + 1], bz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], gn[48];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = sx[j] - bx, dy = sy[j] - by, dz = sz[j] - bz;
                double xh = dx * inv_hb, yh = dy * inv_hb, zh = dz * inv_hb;
                double r = sqrt(xh * xh + yh * yh + zh * zh);
                double inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (is_yukawa) {
                    eval_reduced_bessel_k_3d(p + (has_dip ? 1 : 0), kappa * sqrt(dx * dx + dy * dy + dz * dz), gn);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qj = has_chg ? (q[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    if (has_dip) {
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        double ih2 = inv_hb * inv_hb;
                        dpx = dp[j] * ih2; dpy = dp[ns_l + j] * ih2; dpz = dp[2 * ns_l + j] * ih2;
                    }
                    double ddotu = dpx * ux + dpy * uy + dpz * uz;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double g_n = is_yukawa ? gn[n] : 1.0;
                        double w_q = qj * g_n * rp;
                        double rp_g = rp * inv_r;
                        double g_np1 = has_dip ? (is_yukawa ? gn[n + 1] : 1.0) : 0.0;
                        double w_dh = g_n * rp_g;
                        double w_dr = -(double)(2 * n + 1) * g_np1 * rp_g * ddotu;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double acc = 0.0;
                            if (has_chg) acc += w_q * H[mu];
                            if (has_dip) {
                                acc += w_dh * (dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu])
                                     + w_dr * H[mu];
                            }
                            tl[mu] += acc;
                        }
                        rp = rp_g;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_l2p_real(
    int32_t p, int32_t nd, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_leaves, int32_t n_tgt,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty, const double *tz,
    const double *loc,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double gamma = kappa * hb, gamma2 = gamma * gamma, gamma4 = gamma2 * gamma2;
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];
        double sc_g = scale * inv_h;
        double sc_h = sc_g * inv_h;

        double H[1600];
        if (!is_yukawa && pg >= 2) {
            /* Pre-differentiate loc ONCE per box -> O(n_sh) dot products per target! */
            int32_t n_deriv = (pg == 3) ? 9 : 3;
            double *ld = (double *)malloc((size_t)(n_deriv * nd * n_sh) * sizeof(double));
            for (int32_t d = 0; d < nd; ++d) {
                const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double *base = ld + (int64_t)(n_deriv * d) * n_sh;
                double *lx = base;
                double *ly = base + n_sh;
                double *lz = base + 2 * n_sh;
                apply_diff_csr_t(n_sh, dx_o, dx_c, dx_v, tl, lx);
                apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, tl, ly);
                apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, tl, lz);
                if (pg == 3) {
                    apply_diff_csr_t(n_sh, dx_o, dx_c, dx_v, lx, base + 3 * n_sh);
                    apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, lx, base + 4 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, lx, base + 5 * n_sh);
                    apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, ly, base + 6 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, ly, base + 7 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, lz, base + 8 * n_sh);
                }
            }
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double xh = (tx[i] - cx) * inv_h;
                double yh = (ty[i] - cy) * inv_h;
                double zh = (tz[i] - cz) * inv_h;
                eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                for (int32_t d = 0; d < nd; ++d) {
                    const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    const double *base = ld + (int64_t)(n_deriv * d) * n_sh;
                    const double *lx = base, *ly = base + n_sh, *lz = base + 2 * n_sh;
                    if (pg == 2) {
                        double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                        #pragma omp simd reduction(+:up,gx,gy,gz)
                        for (int32_t mu = 0; mu < n_sh; ++mu) {
                            double hv = H[mu];
                            up += tl[mu] * hv; gx += lx[mu] * hv;
                            gy += ly[mu] * hv; gz += lz[mu] * hv;
                        }
                        pot[(int64_t)d * nt_l + i] += scale * up;
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                    } else {
                        const double *lxx = base + 3 * n_sh, *lxy = base + 4 * n_sh;
                        const double *lxz = base + 5 * n_sh, *lyy = base + 6 * n_sh;
                        const double *lyz = base + 7 * n_sh, *lzz = base + 8 * n_sh;
                        double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                        double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                        #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
                        for (int32_t mu = 0; mu < n_sh; ++mu) {
                            double hv = H[mu];
                            up += tl[mu] * hv;
                            gx += lx[mu] * hv; gy += ly[mu] * hv; gz += lz[mu] * hv;
                            hxx += lxx[mu] * hv; hxy += lxy[mu] * hv; hxz += lxz[mu] * hv;
                            hyy += lyy[mu] * hv; hyz += lyz[mu] * hv; hzz += lzz[mu] * hv;
                        }
                        pot[(int64_t)d * nt_l + i] += scale * up;
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += sc_h * hxx; hp[nt_l + i] += sc_h * hxy;
                        hp[2 * nt_l + i] += sc_h * hxz; hp[3 * nt_l + i] += sc_h * hyy;
                        hp[4 * nt_l + i] += sc_h * hyz; hp[5 * nt_l + i] += sc_h * hzz;
                    }
                }
            }
            free(ld);
            continue;
        }

        double dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double fn[48];
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, dz = tz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            if (is_yukawa) {
                eval_reduced_bessel_i_3d(p + (pg - 1), kappa * sqrt(dx * dx + dy * dy + dz * dz), fn);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                if (!is_yukawa) {
                    double up = 0.0;
                    #pragma omp simd reduction(+:up)
                    for (int32_t mu = 0; mu < n_sh; ++mu) up += tl[mu] * H[mu];
                    pot[(int64_t)d * nt_l + i] += scale * up;
                } else {
                    double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                    for (int32_t n = 0; n <= p; ++n) {
                        double fn_n = fn[n];
                        double c1 = (pg >= 2) ? (gamma2 / (double)(2 * n + 3)) * fn[n + 1] : 0.0;
                        double c2 = (pg == 3) ? (gamma4 / (double)((2 * n + 3) * (2 * n + 5))) * fn[n + 2] : 0.0;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double sh = 0.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
                        double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double lv = tl[mu];
                            sh += lv * H[mu];
                            if (pg >= 2) {
                                sdx += lv * dHx[mu]; sdy += lv * dHy[mu]; sdz += lv * dHz[mu];
                            }
                            if (pg == 3) {
                                sxx += lv * dHxx[mu]; sxy += lv * dHxy[mu]; sxz += lv * dHxz[mu];
                                syy += lv * dHyy[mu]; syz += lv * dHyz[mu]; szz += lv * dHzz[mu];
                            }
                        }
                        up += fn_n * sh;
                        if (pg >= 2) {
                            gx += fn_n * sdx + c1 * sh * xh;
                            gy += fn_n * sdy + c1 * sh * yh;
                            gz += fn_n * sdz + c1 * sh * zh;
                        }
                        if (pg == 3) {
                            hxx += fn_n * sxx + c1 * (2.0 * xh * sdx + sh) + c2 * xh * xh * sh;
                            hxy += fn_n * sxy + c1 * (xh * sdy + yh * sdx) + c2 * xh * yh * sh;
                            hxz += fn_n * sxz + c1 * (xh * sdz + zh * sdx) + c2 * xh * zh * sh;
                            hyy += fn_n * syy + c1 * (2.0 * yh * sdy + sh) + c2 * yh * yh * sh;
                            hyz += fn_n * syz + c1 * (yh * sdz + zh * sdy) + c2 * yh * zh * sh;
                            hzz += fn_n * szz + c1 * (2.0 * zh * sdz + sh) + c2 * zh * zh * sh;
                        }
                    }
                    pot[(int64_t)d * nt_l + i] += scale * up;
                    if (pg >= 2) {
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                    }
                    if (pg == 3) {
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += sc_h * hxx; hp[nt_l + i] += sc_h * hxy;
                        hp[2 * nt_l + i] += sc_h * hxz; hp[3 * nt_l + i] += sc_h * hyy;
                        hp[4 * nt_l + i] += sc_h * hyz; hp[5 * nt_l + i] += sc_h * hzz;
                    }
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 3D Complex Helmholtz Far-Field Engine (P2M, M2M, 6-Cone M2L, L3, L4, L2L, L2P)
 * Real & complex k (Im k >= 0), pg = 1, 2, 3, ZERO z-axis singularity!
 * ------------------------------------------------------------------------- */

void classical_ext_fmm3d_helm_p2m(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip,
    double kr, double ki, double root_extent,
    int32_t n_leaves, int32_t n_src,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy, const double *sz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *mp_re, double *mp_im
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double kh_r = kr * hb, kh_i = ki * hb;
        double neg_kh2_r = -(kh_r * kh_r - kh_i * kh_i);
        double neg_kh2_i = -(2.0 * kh_r * kh_i);
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], fnr[48], fni[48];
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            eval_reduced_bessel_j_3d_cplx(p + (has_dip ? 1 : 0), kr * r_phys, ki * r_phys, fnr, fni);
            if (has_dip) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double qjr = has_chg ? qr[(int64_t)d * ns_l + i] : 0.0;
                double qji = has_chg ? qi[(int64_t)d * ns_l + i] : 0.0;
                double dpxr = 0.0, dpxi = 0.0, dpyr = 0.0, dpyi = 0.0, dpzr = 0.0, dpzi = 0.0;
                if (has_dip) {
                    const double *dpr = dr + (int64_t)d * 3 * ns_l;
                    const double *dpi = di + (int64_t)d * 3 * ns_l;
                    dpxr = dpr[i] * inv_h; dpyr = dpr[ns_l + i] * inv_h; dpzr = dpr[2 * ns_l + i] * inv_h;
                    dpxi = dpi[i] * inv_h; dpyi = dpi[ns_l + i] * inv_h; dpzi = dpi[2 * ns_l + i] * inv_h;
                }
                double ddotr = dpxr * xh + dpyr * yh + dpzr * zh;
                double ddoti = dpxi * xh + dpyi * yh + dpzi * zh;
                for (int32_t n = 0; n <= p; ++n) {
                    double fr_n = fnr[n], fi_n = fni[n];
                    double rfr = 0.0, rfi = 0.0;
                    if (has_dip) {
                        double c = 1.0 / (double)(2 * n + 3);
                        double kfnr = c * (neg_kh2_r * fnr[n + 1] - neg_kh2_i * fni[n + 1]);
                        double kfni = c * (neg_kh2_r * fni[n + 1] + neg_kh2_i * fnr[n + 1]);
                        rfr = kfnr * ddotr - kfni * ddoti;
                        rfi = kfnr * ddoti + kfni * ddotr;
                    }
                    double qfr = qjr * fr_n - qji * fi_n + rfr;
                    double qfi = qjr * fi_n + qji * fr_n + rfi;
                    int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                    for (int32_t mu = s_i; mu < e_i; ++mu) {
                        double hv = H[mu];
                        double ar = qfr * hv, ai = qfi * hv;
                        if (has_dip) {
                            double gdr = dpxr * dHx[mu] + dpyr * dHy[mu] + dpzr * dHz[mu];
                            double gdi = dpxi * dHx[mu] + dpyi * dHy[mu] + dpzi * dHz[mu];
                            ar += fr_n * gdr - fi_n * gdi;
                            ai += fr_n * gdi + fi_n * gdr;
                        }
                        mr[mu] += ar;
                        mi[mu] += ai;
                    }
                }
            }
        }
    }
}

static inline void wigner_rotate_sh_cplx(
    int32_t n_sh, int32_t n_bw, const double *w_mat, const int32_t *deg_meta,
    const double *in_r, const double *in_i, double *out_r, double *out_i
) {
    for (int32_t r = 0; r < n_sh; ++r) {
        int32_t s0 = deg_meta[2 * r], w = deg_meta[2 * r + 1];
        const double *wr = w_mat + (int64_t)r * n_bw;
        const double *ir = in_r + s0, *ii = in_i + s0;
        double ar = 0.0, ai = 0.0;
        for (int32_t k = 0; k < w; ++k) {
            double wv = wr[k];
            ar += wv * ir[k];
            ai += wv * ii[k];
        }
        out_r[r] = ar;
        out_i[r] = ai;
    }
}

int32_t classical_ext_fmm3d_helm_m2l_axis_pair(
    int32_t ax, int32_t p, int32_t nd, double inv_h,
    int32_t n_ch, int32_t n_ch_even, int32_t n_ch_odd,
    int32_t n_lam, int32_t k_rad_even, int32_t k_rad_odd, int32_t n_exp,
    int32_t n_act_s, int32_t n_act_t,
    const int32_t *act_s, const int32_t *act_t,
    const int32_t *pos_starts, const int32_t *pos_src_idx, const int32_t *pos_cid,
    const int32_t *neg_starts, const int32_t *neg_src_idx, const int32_t *neg_cid,
    const double *w_fwd, const double *w_bwd, const int32_t *deg_meta,
    const double *rad_even_re, const double *rad_even_im, const int32_t *rad_even_col,
    const double *rad_odd_re, const double *rad_odd_im, const int32_t *rad_odd_col,
    const double *rad_e2l_re, const double *rad_e2l_im,
    const int32_t *sh_to_ch, const double *sh_z_par,
    const int32_t *ring_starts,
    const double *az_even, const double *az_odd,
    const double *az_w_re, const double *az_w_im,
    const double *sp_pos_re, const double *sp_pos_im,
    const double *sp_neg_re, const double *sp_neg_im,
    const double *sn_pos_re, const double *sn_pos_im,
    const double *sn_neg_re, const double *sn_neg_im,
    const double *mp_re, const double *mp_im,
    double *loc_re, double *loc_im
) {
    /* Each active source box has 2 cones (+z, -z), each with 2 half-circle
     * arrays (alpha and alpha+pi) of length n_exp -> stride = 2*n_exp per cone. */
    const int32_t n_sh = (p + 1) * (p + 1);
    const int32_t n_bw = 2 * p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t exp_stride = (int64_t)(2 * n_exp);

    /* Stream one density at a time to keep working set 7x smaller and L3-hot! */
    double *ep_re = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *ep_im = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *en_re = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *en_im = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    if (!ep_re || !ep_im || !en_re || !en_im) {
        free(ep_re); free(ep_im); free(en_re); free(en_im);
        return -1;
    }

    for (int32_t d = 0; d < nd; ++d) {
        /* Phase 1: M2E on active source boxes (per-thread scratch!) */
        #pragma omp parallel
        {
            double rot_r[1600], rot_i[1600];
            double *up_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *up_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *dn_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *dn_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            #pragma omp for schedule(dynamic, 4)
            for (int32_t si = 0; si < n_act_s; ++si) {
                int32_t sb = act_s[si];
                const double *src_r = mp_re + (int64_t)sb * box_stride + (int64_t)d * n_sh;
                const double *src_i = mp_im + (int64_t)sb * box_stride + (int64_t)d * n_sh;
                if (ax != 0) {
                    wigner_rotate_sh_cplx(n_sh, n_bw, w_fwd, deg_meta, src_r, src_i, rot_r, rot_i);
                    src_r = rot_r; src_i = rot_i;
                }
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    const int32_t *ce = rad_even_col + (int64_t)ch * k_rad_even;
                    const int32_t *co = rad_odd_col + (int64_t)ch * k_rad_odd;
                    for (int32_t j = 0; j < n_lam; ++j) {
                        const double *rer = rad_even_re + ((int64_t)ch * n_lam + j) * k_rad_even;
                        const double *rei = rad_even_im + ((int64_t)ch * n_lam + j) * k_rad_even;
                        const double *ror = rad_odd_re + ((int64_t)ch * n_lam + j) * k_rad_odd;
                        const double *roi = rad_odd_im + ((int64_t)ch * n_lam + j) * k_rad_odd;
                        double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                        for (int32_t k = 0; k < k_rad_even; ++k) {
                            int32_t col = ce[k];
                            ev_r += rer[k] * src_r[col] - rei[k] * src_i[col];
                            ev_i += rer[k] * src_i[col] + rei[k] * src_r[col];
                        }
                        for (int32_t k = 0; k < k_rad_odd; ++k) {
                            int32_t col = co[k];
                            od_r += ror[k] * src_r[col] - roi[k] * src_i[col];
                            od_i += ror[k] * src_i[col] + roi[k] * src_r[col];
                        }
                        int32_t idx = ch * n_lam + j;
                        up_r[idx] = ev_r + od_r; up_i[idx] = ev_i + od_i;
                        dn_r[idx] = ev_r - od_r; dn_i[idx] = ev_i - od_i;
                    }
                }
                double *opr = ep_re + (int64_t)si * exp_stride;
                double *opi = ep_im + (int64_t)si * exp_stride;
                double *onr = en_re + (int64_t)si * exp_stride;
                double *oni = en_im + (int64_t)si * exp_stride;
                for (int32_t j = 0; j < n_lam; ++j) {
                    int32_t p0 = ring_starts[j], p1 = ring_starts[j + 1];
                    for (int32_t m = p0; m < p1; ++m) {
                        const double *aev = az_even + (int64_t)m * n_ch_even;
                        const double *aod = az_odd + (int64_t)m * n_ch_odd;
                        double peu_r = 0.0, peu_i = 0.0, pou_r = 0.0, pou_i = 0.0;
                        double ped_r = 0.0, ped_i = 0.0, pod_r = 0.0, pod_i = 0.0;
                        for (int32_t c = 0; c < n_ch_even; ++c) {
                            double a = aev[c]; int32_t idx = c * n_lam + j;
                            peu_r += a * up_r[idx]; peu_i += a * up_i[idx];
                            ped_r += a * dn_r[idx]; ped_i += a * dn_i[idx];
                        }
                        for (int32_t c = 0; c < n_ch_odd; ++c) {
                            double a = aod[c]; int32_t idx = (n_ch_even + c) * n_lam + j;
                            pou_r += a * up_r[idx]; pou_i += a * up_i[idx];
                            pod_r += a * dn_r[idx]; pod_i += a * dn_i[idx];
                        }
                        opr[m] = peu_r + pou_r; opi[m] = peu_i + pou_i;
                        opr[n_exp + m] = peu_r - pou_r; opi[n_exp + m] = peu_i - pou_i;
                        onr[m] = ped_r + pod_r; oni[m] = ped_i + pod_i;
                        onr[n_exp + m] = ped_r - pod_r; oni[n_exp + m] = ped_i - pod_i;
                    }
                }
            }
            free(up_r); free(up_i); free(dn_r); free(dn_i);
        }

        /* Phase 2: E2E + E2L on active target boxes (per-thread scratch!) */
        #pragma omp parallel
        {
            double *ap_r = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *ap_i = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *an_r = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *an_i = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *cp_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cp_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cn_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cn_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double l_r[1600], l_i[1600], r_r[1600], r_i[1600];

            #pragma omp for schedule(dynamic, 4)
            for (int32_t ti = 0; ti < n_act_t; ++ti) {
                int32_t tb = act_t[ti];
                int32_t ps0 = pos_starts[ti], ps1 = pos_starts[ti + 1];
                int32_t ns0 = neg_starts[ti], ns1 = neg_starts[ti + 1];
                if (ps1 <= ps0 && ns1 <= ns0) continue;

                memset(ap_r, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(ap_i, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(an_r, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(an_i, 0, (size_t)(2 * n_exp) * sizeof(double));

                for (int32_t k = ps0; k < ps1; ++k) {
                    int32_t si = pos_src_idx[k], cid = pos_cid[k];
                    const double *sr = ep_re + (int64_t)si * exp_stride;
                    const double *si_p = ep_im + (int64_t)si * exp_stride;
                    const double *trp = sp_pos_re + (int64_t)cid * n_exp;
                    const double *tip = sp_pos_im + (int64_t)cid * n_exp;
                    const double *trn = sp_neg_re + (int64_t)cid * n_exp;
                    const double *tin = sp_neg_im + (int64_t)cid * n_exp;
                    #pragma omp simd
                    for (int32_t m = 0; m < n_exp; ++m) {
                        ap_r[m] += trp[m] * sr[m] - tip[m] * si_p[m];
                        ap_i[m] += trp[m] * si_p[m] + tip[m] * sr[m];
                        ap_r[n_exp + m] += trn[m] * sr[n_exp + m] - tin[m] * si_p[n_exp + m];
                        ap_i[n_exp + m] += trn[m] * si_p[n_exp + m] + tin[m] * sr[n_exp + m];
                    }
                }
                for (int32_t k = ns0; k < ns1; ++k) {
                    int32_t si = neg_src_idx[k], cid = neg_cid[k];
                    const double *sr = en_re + (int64_t)si * exp_stride;
                    const double *si_p = en_im + (int64_t)si * exp_stride;
                    const double *trp = sn_pos_re + (int64_t)cid * n_exp;
                    const double *tip = sn_pos_im + (int64_t)cid * n_exp;
                    const double *trn = sn_neg_re + (int64_t)cid * n_exp;
                    const double *tin = sn_neg_im + (int64_t)cid * n_exp;
                    #pragma omp simd
                    for (int32_t m = 0; m < n_exp; ++m) {
                        an_r[m] += trp[m] * sr[m] - tip[m] * si_p[m];
                        an_i[m] += trp[m] * si_p[m] + tip[m] * sr[m];
                        an_r[n_exp + m] += trn[m] * sr[n_exp + m] - tin[m] * si_p[n_exp + m];
                        an_i[n_exp + m] += trn[m] * si_p[n_exp + m] + tin[m] * sr[n_exp + m];
                    }
                }

                memset(cp_r, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cp_i, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cn_r, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cn_i, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                for (int32_t j = 0; j < n_lam; ++j) {
                    int32_t p0 = ring_starts[j], p1 = ring_starts[j + 1];
                    for (int32_t m = p0; m < p1; ++m) {
                        double wr = az_w_re[m], wi = az_w_im[m];
                        double pev_r = ap_r[m] + ap_r[n_exp + m], pev_i = ap_i[m] + ap_i[n_exp + m];
                        double pod_r = ap_r[m] - ap_r[n_exp + m], pod_i = ap_i[m] - ap_i[n_exp + m];
                        double nev_r = an_r[m] + an_r[n_exp + m], nev_i = an_i[m] + an_i[n_exp + m];
                        double nod_r = an_r[m] - an_r[n_exp + m], nod_i = an_i[m] - an_i[n_exp + m];
                        double wpev_r = wr * pev_r - wi * pev_i, wpev_i = wr * pev_i + wi * pev_r;
                        double wpod_r = wr * pod_r - wi * pod_i, wpod_i = wr * pod_i + wi * pod_r;
                        double wnev_r = wr * nev_r - wi * nev_i, wnev_i = wr * nev_i + wi * nev_r;
                        double wnod_r = wr * nod_r - wi * nod_i, wnod_i = wr * nod_i + wi * nod_r;
                        const double *aev = az_even + (int64_t)m * n_ch_even;
                        const double *aod = az_odd + (int64_t)m * n_ch_odd;
                        for (int32_t c = 0; c < n_ch_even; ++c) {
                            double a = aev[c]; int32_t idx = c * n_lam + j;
                            cp_r[idx] += a * wpev_r; cp_i[idx] += a * wpev_i;
                            cn_r[idx] += a * wnev_r; cn_i[idx] += a * wnev_i;
                        }
                        for (int32_t c = 0; c < n_ch_odd; ++c) {
                            double a = aod[c]; int32_t idx = (n_ch_even + c) * n_lam + j;
                            cp_r[idx] += a * wpod_r; cp_i[idx] += a * wpod_i;
                            cn_r[idx] += a * wnod_r; cn_i[idx] += a * wnod_i;
                        }
                    }
                }

                for (int32_t mu = 0; mu < n_sh; ++mu) {
                    int32_t ch = sh_to_ch[mu];
                    double zp = sh_z_par[mu];
                    const double *rr = rad_e2l_re + (int64_t)mu * n_lam;
                    const double *ri = rad_e2l_im + (int64_t)mu * n_lam;
                    const double *pr_c = cp_r + (int64_t)ch * n_lam;
                    const double *pi_c = cp_i + (int64_t)ch * n_lam;
                    const double *nr_c = cn_r + (int64_t)ch * n_lam;
                    const double *ni_c = cn_i + (int64_t)ch * n_lam;
                    double acc_r = 0.0, acc_i = 0.0;
                    for (int32_t j = 0; j < n_lam; ++j) {
                        double sr = pr_c[j] + zp * nr_c[j];
                        double si = pi_c[j] + zp * ni_c[j];
                        acc_r += rr[j] * sr - ri[j] * si;
                        acc_i += rr[j] * si + ri[j] * sr;
                    }
                    l_r[mu] = inv_h * acc_r;
                    l_i[mu] = inv_h * acc_i;
                }

                double *dst_r = loc_re + (int64_t)tb * box_stride + (int64_t)d * n_sh;
                double *dst_i = loc_im + (int64_t)tb * box_stride + (int64_t)d * n_sh;
                if (ax != 0) {
                    wigner_rotate_sh_cplx(n_sh, n_bw, w_bwd, deg_meta, l_r, l_i, r_r, r_i);
                    for (int32_t mu = 0; mu < n_sh; ++mu) { dst_r[mu] += r_r[mu]; dst_i[mu] += r_i[mu]; }
                } else {
                    for (int32_t mu = 0; mu < n_sh; ++mu) { dst_r[mu] += l_r[mu]; dst_i[mu] += l_i[mu]; }
                }
            }
            free(ap_r); free(ap_i); free(an_r); free(an_i);
            free(cp_r); free(cp_i); free(cn_r); free(cn_i);
        }
    }

    free(ep_re); free(ep_im); free(en_re); free(en_im);
    return 0;
}

void classical_ext_fmm3d_helm_list3_m2p(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt, int32_t list3_p2p_thresh,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *mp_re, const double *mp_im,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double gnr[48], gni[48];
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l3_boxes[ki_i];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_3d_helm_range_pg3(
                    nd, has_chg, has_dip, pg, kr, ki, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, qr, qi, dr, di, pr, pi, gr, gi, hr, hi
                );
                continue;
            }
            double hs = root_extent / (double)(1LL << level[s]);
            double inv_hs = 1.0 / hs;
            double scx = centers[3 * s], scy = centers[3 * s + 1], scz = centers[3 * s + 2];
            double fac_pot = scale * inv_hs;
            double fac_grad = fac_pot * inv_hs;
            double fac_hess = fac_grad * inv_hs;

            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, dz = tz[i] - scz;
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                double xh = dx * inv_hs, yh = dy * inv_hs, zh = dz * inv_hs;
                double r = r_phys * inv_hs, inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
                eval_reduced_bessel_h_3d_cplx(p + (pg - 1), kr * r_phys, ki * r_phys, gnr, gni);
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    double upr = 0.0, upi = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
                    double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
                    double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double gnr_n = gnr[n], gni_n = gni[n];
                        double c1r = (pg >= 2) ? (-(double)(2 * n + 1) * gnr[n + 1]) : 0.0;
                        double c1i = (pg >= 2) ? (-(double)(2 * n + 1) * gni[n + 1]) : 0.0;
                        double c2r = (pg == 3) ? ((double)((2 * n + 1) * (2 * n + 3)) * gnr[n + 2]) : 0.0;
                        double c2i = (pg == 3) ? ((double)((2 * n + 1) * (2 * n + 3)) * gni[n + 2]) : 0.0;
                        double rp_g = rp * inv_r, rp_h = rp_g * inv_r;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double shr = 0.0, shi = 0.0;
                        double sdxr = 0.0, sdxi = 0.0, sdyr = 0.0, sdyi = 0.0, sdzr = 0.0, sdzi = 0.0;
                        double sxxr = 0.0, sxxi = 0.0, sxyr = 0.0, sxyi = 0.0, sxzr = 0.0, sxzi = 0.0;
                        double syyr = 0.0, syyi = 0.0, syzr = 0.0, syzi = 0.0, szzr = 0.0, szzi = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double mr = smr[mu], mi = smi[mu], hv = H[mu];
                            shr += mr * hv; shi += mi * hv;
                            if (pg >= 2) {
                                sdxr += mr * dHx[mu]; sdxi += mi * dHx[mu];
                                sdyr += mr * dHy[mu]; sdyi += mi * dHy[mu];
                                sdzr += mr * dHz[mu]; sdzi += mi * dHz[mu];
                            }
                            if (pg == 3) {
                                sxxr += mr * dHxx[mu]; sxxi += mi * dHxx[mu];
                                sxyr += mr * dHxy[mu]; sxyi += mi * dHxy[mu];
                                sxzr += mr * dHxz[mu]; sxzi += mi * dHxz[mu];
                                syyr += mr * dHyy[mu]; syyi += mi * dHyy[mu];
                                syzr += mr * dHyz[mu]; syzi += mi * dHyz[mu];
                                szzr += mr * dHzz[mu]; szzi += mi * dHzz[mu];
                            }
                        }
                        upr += rp * (gnr_n * shr - gni_n * shi);
                        upi += rp * (gnr_n * shi + gni_n * shr);
                        if (pg >= 2) {
                            double c1shr = c1r * shr - c1i * shi, c1shi = c1r * shi + c1i * shr;
                            gxr += rp_g * (gnr_n * sdxr - gni_n * sdxi + c1shr * ux);
                            gxi += rp_g * (gnr_n * sdxi + gni_n * sdxr + c1shi * ux);
                            gyr += rp_g * (gnr_n * sdyr - gni_n * sdyi + c1shr * uy);
                            gyi += rp_g * (gnr_n * sdyi + gni_n * sdyr + c1shi * uy);
                            gzr += rp_g * (gnr_n * sdzr - gni_n * sdzi + c1shr * uz);
                            gzi += rp_g * (gnr_n * sdzi + gni_n * sdzr + c1shi * uz);
                        }
                        if (pg == 3) {
                            double c2shr = c2r * shr - c2i * shi, c2shi = c2r * shi + c2i * shr;
                            double axxr = 2.0 * ux * sdxr + shr, axxi = 2.0 * ux * sdxi + shi;
                            double axyr = ux * sdyr + uy * sdxr, axyi = ux * sdyi + uy * sdxi;
                            double axzr = ux * sdzr + uz * sdxr, axzi = ux * sdzi + uz * sdxi;
                            double ayyr = 2.0 * uy * sdyr + shr, ayyi = 2.0 * uy * sdyi + shi;
                            double ayzr = uy * sdzr + uz * sdyr, ayzi = uy * sdzi + uz * sdyi;
                            double azzr = 2.0 * uz * sdzr + shr, azzi = 2.0 * uz * sdzi + shi;
                            xxr += rp_h * ((gnr_n * sxxr - gni_n * sxxi) + (c1r * axxr - c1i * axxi) + c2shr * ux * ux);
                            xxi += rp_h * ((gnr_n * sxxi + gni_n * sxxr) + (c1r * axxi + c1i * axxr) + c2shi * ux * ux);
                            xyr += rp_h * ((gnr_n * sxyr - gni_n * sxyi) + (c1r * axyr - c1i * axyi) + c2shr * ux * uy);
                            xyi += rp_h * ((gnr_n * sxyi + gni_n * sxyr) + (c1r * axyi + c1i * axyr) + c2shi * ux * uy);
                            xzr += rp_h * ((gnr_n * sxzr - gni_n * sxzi) + (c1r * axzr - c1i * axzi) + c2shr * ux * uz);
                            xzi += rp_h * ((gnr_n * sxzi + gni_n * sxzr) + (c1r * axzi + c1i * axzr) + c2shi * ux * uz);
                            yyr += rp_h * ((gnr_n * syyr - gni_n * syyi) + (c1r * ayyr - c1i * ayyi) + c2shr * uy * uy);
                            yyi += rp_h * ((gnr_n * syyi + gni_n * syyr) + (c1r * ayyi + c1i * ayyr) + c2shi * uy * uy);
                            yzr += rp_h * ((gnr_n * syzr - gni_n * syzi) + (c1r * ayzr - c1i * ayzi) + c2shr * uy * uz);
                            yzi += rp_h * ((gnr_n * syzi + gni_n * syzr) + (c1r * ayzi + c1i * ayzr) + c2shi * uy * uz);
                            zzr += rp_h * ((gnr_n * szzr - gni_n * szzi) + (c1r * azzr - c1i * azzi) + c2shr * uz * uz);
                            zzi += rp_h * ((gnr_n * szzi + gni_n * szzr) + (c1r * azzi + c1i * azzr) + c2shi * uz * uz);
                        }
                        rp = rp_g;
                    }
                    pr[(int64_t)d * nt_l + i] += fac_pot * upr;
                    pi[(int64_t)d * nt_l + i] += fac_pot * upi;
                    if (pg >= 2) {
                        double *gpr = gr + (int64_t)d * 3 * nt_l, *gpi = gi + (int64_t)d * 3 * nt_l;
                        gpr[i] += fac_grad * gxr; gpr[nt_l + i] += fac_grad * gyr; gpr[2 * nt_l + i] += fac_grad * gzr;
                        gpi[i] += fac_grad * gxi; gpi[nt_l + i] += fac_grad * gyi; gpi[2 * nt_l + i] += fac_grad * gzi;
                    }
                    if (pg == 3) {
                        double *hpr = hr + (int64_t)d * 6 * nt_l, *hpi = hi + (int64_t)d * 6 * nt_l;
                        hpr[i] += fac_hess * xxr; hpr[nt_l + i] += fac_hess * xyr; hpr[2 * nt_l + i] += fac_hess * xzr;
                        hpr[3 * nt_l + i] += fac_hess * yyr; hpr[4 * nt_l + i] += fac_hess * yzr; hpr[5 * nt_l + i] += fac_hess * zzr;
                        hpi[i] += fac_hess * xxi; hpi[nt_l + i] += fac_hess * xyi; hpi[2 * nt_l + i] += fac_hess * xzi;
                        hpi[3 * nt_l + i] += fac_hess * yyi; hpi[4 * nt_l + i] += fac_hess * yzi; hpi[5 * nt_l + i] += fac_hess * zzi;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_helm_list4_p2l(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_boxes, int32_t n_src, int32_t n_tgt, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *is_leaf, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *loc_re, double *loc_im,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l4_boxes[ki_i];
                p2p_3d_helm_range_pg3(
                    nd, has_chg, has_dip, pg, kr, ki, scale,
                    t0_b, t1_b, src_start[s], src_end[s], n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, qr, qi, dr, di, pr, pi, gr, gi, hr, hi
                );
            }
            continue;
        }
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_hb = 1.0 / hb;
        double bx = centers[3 * b], by = centers[3 * b + 1], bz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], gnr[48], gni[48];
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l4_boxes[ki_i];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = sx[j] - bx, dy = sy[j] - by, dz = sz[j] - bz;
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                double xh = dx * inv_hb, yh = dy * inv_hb, zh = dz * inv_hb;
                double r = r_phys * inv_hb, inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                eval_reduced_bessel_h_3d_cplx(p + (has_dip ? 1 : 0), kr * r_phys, ki * r_phys, gnr, gni);
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double *tli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qjr = has_chg ? (qr[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double qji = has_chg ? (qi[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double dpxr = 0.0, dpxi = 0.0, dpyr = 0.0, dpyi = 0.0, dpzr = 0.0, dpzi = 0.0;
                    if (has_dip) {
                        const double *dpr = dr + (int64_t)d * 3 * ns_l;
                        const double *dpi = di + (int64_t)d * 3 * ns_l;
                        double ih2 = inv_hb * inv_hb;
                        dpxr = dpr[j] * ih2; dpyr = dpr[ns_l + j] * ih2; dpzr = dpr[2 * ns_l + j] * ih2;
                        dpxi = dpi[j] * ih2; dpyi = dpi[ns_l + j] * ih2; dpzi = dpi[2 * ns_l + j] * ih2;
                    }
                    double ddotr = dpxr * ux + dpyr * uy + dpzr * uz;
                    double ddoti = dpxi * ux + dpyi * uy + dpzi * uz;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double gnr_n = gnr[n], gni_n = gni[n];
                        double rp_g = rp * inv_r;
                        double wqr = rp * (qjr * gnr_n - qji * gni_n);
                        double wqi = rp * (qjr * gni_n + qji * gnr_n);
                        double wdhr = gnr_n * rp_g, wdhi = gni_n * rp_g;
                        double wdrr = 0.0, wdri = 0.0;
                        if (has_dip) {
                            double c = -(double)(2 * n + 1) * rp_g;
                            double cr = c * gnr[n + 1], ci = c * gni[n + 1];
                            wdrr = cr * ddotr - ci * ddoti;
                            wdri = cr * ddoti + ci * ddotr;
                        }
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double hv = H[mu];
                            double ar = (wqr + wdrr) * hv, ai = (wqi + wdri) * hv;
                            if (has_dip) {
                                double gdr = dpxr * dHx[mu] + dpyr * dHy[mu] + dpzr * dHz[mu];
                                double gdi = dpxi * dHx[mu] + dpyi * dHy[mu] + dpzi * dHz[mu];
                                ar += wdhr * gdr - wdhi * gdi;
                                ai += wdhr * gdi + wdhi * gdr;
                            }
                            tlr[mu] += ar; tli[mu] += ai;
                        }
                        rp = rp_g;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_helm_l2p(
    int32_t p, int32_t nd, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_leaves, int32_t n_tgt,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty, const double *tz,
    const double *loc_re, const double *loc_im,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double kh_r = kr * hb, kh_i = ki * hb;
        double g2r = -(kh_r * kh_r - kh_i * kh_i), g2i = -(2.0 * kh_r * kh_i);
        double g4r = g2r * g2r - g2i * g2i, g4i = 2.0 * g2r * g2i;
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];
        double sc_g = scale * inv_h, sc_h = sc_g * inv_h;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double fnr[48], fni[48];
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, dz = tz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            eval_reduced_bessel_j_3d_cplx(p + (pg - 1), kr * r_phys, ki * r_phys, fnr, fni);
            if (pg >= 2) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
            }
            if (pg == 3) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                const double *tli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
                double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
                double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;
                for (int32_t n = 0; n <= p; ++n) {
                    double fr_n = fnr[n], fi_n = fni[n];
                    double c1r = 0.0, c1i = 0.0, c2r = 0.0, c2i = 0.0;
                    if (pg >= 2) {
                        double c = 1.0 / (double)(2 * n + 3);
                        c1r = c * (g2r * fnr[n + 1] - g2i * fni[n + 1]);
                        c1i = c * (g2r * fni[n + 1] + g2i * fnr[n + 1]);
                    }
                    if (pg == 3) {
                        double c = 1.0 / (double)((2 * n + 3) * (2 * n + 5));
                        c2r = c * (g4r * fnr[n + 2] - g4i * fni[n + 2]);
                        c2i = c * (g4r * fni[n + 2] + g4i * fnr[n + 2]);
                    }
                    int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                    double shr = 0.0, shi = 0.0;
                    double sdxr = 0.0, sdxi = 0.0, sdyr = 0.0, sdyi = 0.0, sdzr = 0.0, sdzi = 0.0;
                    double sxxr = 0.0, sxxi = 0.0, sxyr = 0.0, sxyi = 0.0, sxzr = 0.0, sxzi = 0.0;
                    double syyr = 0.0, syyi = 0.0, syzr = 0.0, syzi = 0.0, szzr = 0.0, szzi = 0.0;
                    for (int32_t mu = s_i; mu < e_i; ++mu) {
                        double lr = tlr[mu], li_v = tli[mu], hv = H[mu];
                        shr += lr * hv; shi += li_v * hv;
                        if (pg >= 2) {
                            sdxr += lr * dHx[mu]; sdxi += li_v * dHx[mu];
                            sdyr += lr * dHy[mu]; sdyi += li_v * dHy[mu];
                            sdzr += lr * dHz[mu]; sdzi += li_v * dHz[mu];
                        }
                        if (pg == 3) {
                            sxxr += lr * dHxx[mu]; sxxi += li_v * dHxx[mu];
                            sxyr += lr * dHxy[mu]; sxyi += li_v * dHxy[mu];
                            sxzr += lr * dHxz[mu]; sxzi += li_v * dHxz[mu];
                            syyr += lr * dHyy[mu]; syyi += li_v * dHyy[mu];
                            syzr += lr * dHyz[mu]; syzi += li_v * dHyz[mu];
                            szzr += lr * dHzz[mu]; szzi += li_v * dHzz[mu];
                        }
                    }
                    upr += fr_n * shr - fi_n * shi;
                    upi += fr_n * shi + fi_n * shr;
                    if (pg >= 2) {
                        double c1shr = c1r * shr - c1i * shi, c1shi = c1r * shi + c1i * shr;
                        gxr += (fr_n * sdxr - fi_n * sdxi) + c1shr * xh;
                        gxi += (fr_n * sdxi + fi_n * sdxr) + c1shi * xh;
                        gyr += (fr_n * sdyr - fi_n * sdyi) + c1shr * yh;
                        gyi += (fr_n * sdyi + fi_n * sdyr) + c1shi * yh;
                        gzr += (fr_n * sdzr - fi_n * sdzi) + c1shr * zh;
                        gzi += (fr_n * sdzi + fi_n * sdzr) + c1shi * zh;
                    }
                    if (pg == 3) {
                        double c2shr = c2r * shr - c2i * shi, c2shi = c2r * shi + c2i * shr;
                        double axxr = 2.0 * xh * sdxr + shr, axxi = 2.0 * xh * sdxi + shi;
                        double axyr = xh * sdyr + yh * sdxr, axyi = xh * sdyi + yh * sdxi;
                        double axzr = xh * sdzr + zh * sdxr, axzi = xh * sdzi + zh * sdxi;
                        double ayyr = 2.0 * yh * sdyr + shr, ayyi = 2.0 * yh * sdyi + shi;
                        double ayzr = yh * sdzr + zh * sdyr, ayzi = yh * sdzi + zh * sdyi;
                        double azzr = 2.0 * zh * sdzr + shr, azzi = 2.0 * zh * sdzi + shi;
                        xxr += (fr_n * sxxr - fi_n * sxxi) + (c1r * axxr - c1i * axxi) + c2shr * xh * xh;
                        xxi += (fr_n * sxxi + fi_n * sxxr) + (c1r * axxi + c1i * axxr) + c2shi * xh * xh;
                        xyr += (fr_n * sxyr - fi_n * sxyi) + (c1r * axyr - c1i * axyi) + c2shr * xh * yh;
                        xyi += (fr_n * sxyi + fi_n * sxyr) + (c1r * axyi + c1i * axyr) + c2shi * xh * yh;
                        xzr += (fr_n * sxzr - fi_n * sxzi) + (c1r * axzr - c1i * axzi) + c2shr * xh * zh;
                        xzi += (fr_n * sxzi + fi_n * sxzr) + (c1r * axzi + c1i * axzr) + c2shi * xh * zh;
                        yyr += (fr_n * syyr - fi_n * syyi) + (c1r * ayyr - c1i * ayyi) + c2shr * yh * yh;
                        yyi += (fr_n * syyi + fi_n * syyr) + (c1r * ayyi + c1i * ayyr) + c2shi * yh * yh;
                        yzr += (fr_n * syzr - fi_n * syzi) + (c1r * ayzr - c1i * ayzi) + c2shr * yh * zh;
                        yzi += (fr_n * syzi + fi_n * syzr) + (c1r * ayzi + c1i * ayzr) + c2shi * yh * zh;
                        zzr += (fr_n * szzr - fi_n * szzi) + (c1r * azzr - c1i * azzi) + c2shr * zh * zh;
                        zzi += (fr_n * szzi + fi_n * szzr) + (c1r * azzi + c1i * azzr) + c2shi * zh * zh;
                    }
                }
                pr[(int64_t)d * nt_l + i] += scale * upr;
                pi[(int64_t)d * nt_l + i] += scale * upi;
                if (pg >= 2) {
                    double *gpr = gr + (int64_t)d * 3 * nt_l, *gpi = gi + (int64_t)d * 3 * nt_l;
                    gpr[i] += sc_g * gxr; gpr[nt_l + i] += sc_g * gyr; gpr[2 * nt_l + i] += sc_g * gzr;
                    gpi[i] += sc_g * gxi; gpi[nt_l + i] += sc_g * gyi; gpi[2 * nt_l + i] += sc_g * gzi;
                }
                if (pg == 3) {
                    double *hpr = hr + (int64_t)d * 6 * nt_l, *hpi = hi + (int64_t)d * 6 * nt_l;
                    hpr[i] += sc_h * xxr; hpr[nt_l + i] += sc_h * xyr; hpr[2 * nt_l + i] += sc_h * xzr;
                    hpr[3 * nt_l + i] += sc_h * yyr; hpr[4 * nt_l + i] += sc_h * yzr; hpr[5 * nt_l + i] += sc_h * zzr;
                    hpi[i] += sc_h * xxi; hpi[nt_l + i] += sc_h * xyi; hpi[2 * nt_l + i] += sc_h * xzi;
                    hpi[3 * nt_l + i] += sc_h * yyi; hpi[4 * nt_l + i] += sc_h * yzi; hpi[5 * nt_l + i] += sc_h * zzi;
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Fused Composite List-1 P2P & Direct Kernels (3D Stokes, 3D Maxwell,
 * 2D Stokes, 2D Scalar Biharmonic, 2D Goursat Biharmonic)
 * ------------------------------------------------------------------------- */"""

__all__ = [
    "P2P_TILE_WIDTH",
    "_CLASSICAL_KERNELS",
    "build_classical_aot_kernels",
    "build_classical_external_modules",
    "classical_aot_source_digest",
    "classical_schedule",
    "direct_2d_laplace_pg3_kernel",
    "direct_3d_helm_pg3_kernel",
    "direct_3d_real_pg3_kernel",
    "direct_bh2d_goursat_kernel",
    "direct_bh2d_scalar_kernel",
    "direct_maxwell3d_kernel",
    "direct_stokes2d_kernel",
    "direct_stokes3d_kernel",
    "fmm2d_bessel_matvec_kernel",
    "fmm2d_cauchy_p2m_kernel",
    "fmm2d_lap_l2l_kernel",
    "fmm2d_lap_l2p_indexed_kernel",
    "fmm2d_lap_l2p_kernel",
    "fmm2d_lap_m2l_kernel",
    "fmm2d_lap_m2l_ragged_kernel",
    "fmm2d_lap_m2m_kernel",
    "fmm2d_lap_p2m_kernel",
    "fmm3d_helm_e2e_shift_kernel",
    "fmm3d_helm_e2l_rad_kernel",
    "fmm3d_helm_l2l_octant_kernel",
    "fmm3d_helm_l2p_accum_kernel",
    "fmm3d_helm_m2m_octant_kernel",
    "fmm3d_helm_p2m_accum_kernel",
    "fmm3d_helm_wigner_rot_kernel",
    "fmm3d_lap_l2p_dot_kernel",
    "fmm3d_real_e2e_nd_kernel",
    "fmm3d_real_e2l_nd_kernel",
    "fmm3d_real_m2e_nd_kernel",
    "fmm3d_real_m2p_contract_kernel",
    "fmm3d_real_p2l_accum_kernel",
    "fmm3d_real_wrot_nd_kernel",
    "list1_p2p_2d_laplace_kernel",
    "list1_p2p_3d_helm_kernel",
    "list1_p2p_3d_real_kernel",
    "list1_p2p_bh2d_goursat_kernel",
    "list1_p2p_bh2d_scalar_kernel",
    "list1_p2p_maxwell3d_kernel",
    "list1_p2p_stokes2d_kernel",
    "list1_p2p_stokes3d_kernel",
    "load_classical_aot_library",
    "native_c_classical_kernel",
]
