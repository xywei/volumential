# SPDX-License-Identifier: MIT
"""Direct and tiled List-1 P2P Loopty kernels for adaptive 2D/3D FMM."""

from __future__ import annotations

from loopty import Arr, Const, Fin, kernel, let, scratch
from loopty.math import exp, log, sqrt, where

from volumential.fmm._adaptive_fmm_kernels._common import (
    P2P_TILE_WIDTH,
    _fast_inv_sqrt_expr,
    _horner_exp10,
    _leaf_pts_af,
    _n_leaves_af,
    _n_src_af,
    _n_stiles_af,
    _n_tgt_af,
    _n_ttiles_af,
    _T_af,
    _tile_nbrs_af,
)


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
