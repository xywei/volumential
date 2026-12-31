# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified direct and tiled List-1 P2P Loopty kernels for adaptive 2D/3D FMM."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, scratch
from loopty.math import exp, log, sqrt, where

from volumential.fmm._adaptive_fmm_kernels import _common as _c


_Anbr = Arr[Fin[_c._n_ttiles_af], _c._tile_nbrs_af, Fin[_c._n_stiles_af]]


def _emit_lap2d_pair(
    dx: Any, dy: Any, qj: Any, dpx: Any, dpy: Any, acc: Any, *, has_dip: bool,
) -> None:
    """Accumulate one 2D Laplace charge (and optional dipole) interaction."""
    r2 = let(dx * dx + dy * dy)
    r2s = let(where(r2 > 0.0, r2, 1.0))
    ir2 = let(where(r2 > 0.0, 1.0, 0.0) / r2s)
    qf = let(qj * ir2)
    ddotr = let(dpx * dx + dpy * dy) if has_dip else 0.0
    c2 = let(2.0 * ddotr * ir2 * ir2) if has_dip else 0.0
    acc[0] += qj * (0.5 * log(r2s)) - (ddotr * ir2 if has_dip else 0.0)
    acc[1] += qf * dx + (-dpx * ir2 + c2 * dx if has_dip else 0.0)
    acc[2] += qf * dy + (-dpy * ir2 + c2 * dy if has_dip else 0.0)


def _emit_3d_green_accum(
    dx: Any, dy: Any, dz: Any, ir: Any, kr: Any, em: Any, qj: Any,
    dpx: Any, dpy: Any, dpz: Any, ap: Any, ax_g: Any, ay_g: Any, az_g: Any,
    idx: Any, *, is_yukawa: bool, has_dip: bool,
) -> None:
    """Accumulate 3D Laplace/Yukawa charge (+ dipole) from ``(ir, kr, em)``."""
    ir2 = let(ir * ir)
    ir3 = let(ir2 * ir)
    g0 = let(em * ir) if is_yukawa else ir
    f1 = let((1.0 + kr) * em * ir3) if is_yukawa else ir3
    f2 = (
        let((3.0 + 3.0 * kr + kr * kr) * em * ir3 * ir2)
        if is_yukawa else let(3.0 * ir3 * ir2)
    )
    qf = let(-qj * f1)
    ddotr = let(dpx * dx + dpy * dy + dpz * dz) if has_dip else 0.0
    c2 = let(ddotr * f2) if has_dip else 0.0
    ap[idx] += (qj * g0 + ddotr * f1) if has_dip else (qj * g0)
    ax_g[idx] += (qf * dx + f1 * dpx - c2 * dx) if has_dip else (qf * dx)
    ay_g[idx] += (qf * dy + f1 * dpy - c2 * dy) if has_dip else (qf * dy)
    az_g[idx] += (qf * dz + f1 * dpz - c2 * dz) if has_dip else (qf * dz)


def _emit_3d_list1_tile(
    ta: Any, tx: Any, ty: Any, tz: Any, sx: Any, sy: Any, sz: Any, q: Any, dx_d: Any,
    dy_d: Any, dz_d: Any, nbr_tile: Any, kappa: Any, neg_kappa_scaled: Any,
    scale: Any, w_chg: Any, w_dip: Any, pot: Any, gx: Any, gy: Any, gz: Any,
    *, kernel_mode: int, is_f64: bool, n_sq: int, has_dip: bool,
) -> None:
    """Emit unified 16x16 SIMD 3D List-1 P2P body for one target tile."""
    pw, w, dt = _c.P2P_TILE_WIDTH, (Fin[_c.P2P_TILE_WIDTH],), _c._T_af
    ap, ax_g, ay_g, az_g = (scratch(w, dtype=dt) for _ in range(4))
    tx_l, ty_l, tz_l, ir_b, kr_b, em_b = (scratch(w, dtype=dt) for _ in range(6))
    for i0 in Fin.loop(pw):
        ap[i0], ax_g[i0], ay_g[i0], az_g[i0] = 0.0, 0.0, 0.0, 0.0
        tx_l[i0], ty_l[i0], tz_l[i0] = tx[ta, i0], ty[ta, i0], tz[ta, i0]
    for c in nbr_tile.dom[ta]:
        tb = let(nbr_tile[ta, c])
        for j in Fin.loop(pw):
            xj, yj, zj = let(sx[tb, j]), let(sy[tb, j]), let(sz[tb, j])
            qj = let(w_chg * q[tb, j]) if has_dip else let(q[tb, j])
            dpx = let(w_dip * dx_d[tb, j]) if has_dip else 0.0
            dpy = let(w_dip * dy_d[tb, j]) if has_dip else 0.0
            dpz = let(w_dip * dz_d[tb, j]) if has_dip else 0.0
            for i in Fin.loop(pw):
                dx, dy = let(tx_l[i] - xj), let(ty_l[i] - yj)
                dz = let(tz_l[i] - zj)
                r2 = let(dx * dx + dy * dy + dz * dz)
                if kernel_mode == 0:
                    ir_b[i] = _c._fast_inv_sqrt_expr(r2, is_f64=is_f64)
                    _emit_3d_green_accum(
                        dx, dy, dz, let(ir_b[i]), 0.0, 1.0, qj, dpx, dpy, dpz,
                        ap, ax_g, ay_g, az_g, i, is_yukawa=False, has_dip=has_dip,
                    )
                else:
                    r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
                    ir_b[i], kr_b[i] = where(r2 > 0.0, 1.0, 0.0) / r, kappa * r
                    em_b[i] = (
                        _c._horner_exp10(neg_kappa_scaled * r)
                        if kernel_mode == 1 else exp(-kr_b[i])
                    )
            if kernel_mode != 0:
                if kernel_mode == 1:
                    for _s in Fin.loop(n_sq):
                        for i2 in Fin.loop(pw):
                            em_b[i2] = em_b[i2] * em_b[i2]
                for i3 in Fin.loop(pw):
                    _emit_3d_green_accum(
                        let(tx_l[i3] - xj), let(ty_l[i3] - yj), let(tz_l[i3] - zj),
                        let(ir_b[i3]), let(kr_b[i3]), let(em_b[i3]), qj, dpx, dpy,
                        dpz, ap, ax_g, ay_g, az_g, i3, is_yukawa=True,
                        has_dip=has_dip,
                    )
    for i1 in Fin.loop(pw):
        pot[ta, i1] += scale * ap[i1]
        gx[ta, i1] += scale * ax_g[i1]
        gy[ta, i1] += scale * ay_g[i1]
        gz[ta, i1] += scale * az_g[i1]


def _emit_lap2d_list1(
    tx: Any, ty: Any, sx_nbr: Any, sy_nbr: Any, q_nbr: Any, dx_nbr: Any, dy_nbr: Any,
    scale: Any, w_chg: Any, w_dip: Any, pot: Any, gx: Any, gy: Any, *, has_dip: bool
) -> None:
    """Emit streaming List-1 2D Laplace P2P leaf loop."""
    for li in tx.dom:
        acc = scratch((Fin[3],), dtype=_c._T_af)
        for i in tx.dom[li]:
            xi, yi = let(tx[li, i]), let(ty[li, i])
            acc[0], acc[1], acc[2] = 0.0, 0.0, 0.0
            for j in sx_nbr.dom[li]:
                qj = let(w_chg * q_nbr[li, j]) if has_dip else let(q_nbr[li, j])
                dpx = let(w_dip * dx_nbr[li, j]) if has_dip else 0.0
                dpy = let(w_dip * dy_nbr[li, j]) if has_dip else 0.0
                _emit_lap2d_pair(
                    let(xi - sx_nbr[li, j]), let(yi - sy_nbr[li, j]),
                    qj, dpx, dpy, acc, has_dip=has_dip,
                )
            pot[li, i] += scale * acc[0]
            gx[li, i] += scale * acc[1]
            gy[li, i] += scale * acc[2]


@kernel
def direct_p2p_3d_kernel(
    sx: _c._As, sy: _c._As, sz: _c._As, tx: _c._At, ty: _c._At, tz: _c._At,
    q: _c._As, dx_d: _c._As, dy_d: _c._As, dz_d: _c._As, kappa: _c._Sc,
    scale: _c._Sc, w_chg: _c._Sc, w_dip: _c._Sc, pot: _c._At, gx: _c._At,
    gy: _c._At, gz: _c._At, *, is_yukawa: Const[bool] = False,
):
    """Dense 3D Laplace/Yukawa direct summation (charges/dipoles, pot+grad)."""
    for i in pot.dom:
        xi, yi, zi = let(tx[i]), let(ty[i]), let(tz[i])
        ap, ax_g, ay_g, az_g = (scratch((Fin[1],), dtype=_c._T_af) for _ in range(4))
        ap[0], ax_g[0], ay_g[0], az_g[0] = 0.0, 0.0, 0.0, 0.0
        for j in sx.dom:
            dx, dy, dz = let(xi - sx[j]), let(yi - sy[j]), let(zi - sz[j])
            r2 = let(dx * dx + dy * dy + dz * dz)
            r = let(sqrt(where(r2 > 0.0, r2, 1.0)))
            ir = let(where(r2 > 0.0, 1.0, 0.0) / r)
            kr = let(kappa * r) if is_yukawa else 0.0
            _emit_3d_green_accum(
                dx, dy, dz, ir, kr, let(exp(-kr)) if is_yukawa else 1.0,
                let(w_chg * q[j]), let(w_dip * dx_d[j]), let(w_dip * dy_d[j]),
                let(w_dip * dz_d[j]), ap, ax_g, ay_g, az_g, 0,
                is_yukawa=is_yukawa, has_dip=True,
            )
        pot[i] += scale * ap[0]
        gx[i] += scale * ax_g[0]
        gy[i] += scale * ay_g[0]
        gz[i] += scale * az_g[0]


@kernel
def direct_p2p_2d_laplace_kernel(
    sx: _c._As, sy: _c._As, tx: _c._At, ty: _c._At, q: _c._As,
    dx_d: _c._As, dy_d: _c._As, scale: _c._Sc, w_chg: _c._Sc, w_dip: _c._Sc,
    pot: _c._At, gx: _c._At, gy: _c._At,
):
    """Dense 2D Laplace direct summation (charges/dipoles, pot+grad)."""
    for i in pot.dom:
        xi, yi = let(tx[i]), let(ty[i])
        acc = scratch((Fin[3],), dtype=_c._T_af)
        acc[0], acc[1], acc[2] = 0.0, 0.0, 0.0
        for j in sx.dom:
            _emit_lap2d_pair(
                let(xi - sx[j]), let(yi - sy[j]), let(w_chg * q[j]),
                let(w_dip * dx_d[j]), let(w_dip * dy_d[j]), acc, has_dip=True,
            )
        pot[i] += scale * acc[0]
        gx[i] += scale * acc[1]
        gy[i] += scale * acc[2]


@kernel
def list1_p2p_3d_chg_kernel(
    tx: _c._Att, ty: _c._Att, tz: _c._Att, sx: _c._Ast, sy: _c._Ast, sz: _c._Ast,
    q: _c._Ast, nbr_tile: _Anbr, kappa: _c._Sc, neg_kappa_scaled: _c._Sc,
    scale: _c._Sc, pot: _c._Att, gx: _c._Att, gy: _c._Att, gz: _c._Att,
    *, kernel_mode: Const[int] = 0, is_f64: Const[bool] = True, n_sq: Const[int] = 6,
):
    """Unified 16x16 SIMD 3D charge List-1 P2P (0=Lap, 1=Yuk-SS, 2=Yuk-exact)."""
    for ta in pot.dom:
        _emit_3d_list1_tile(
            ta, tx, ty, tz, sx, sy, sz, q, None, None, None, nbr_tile, kappa,
            neg_kappa_scaled, scale, 1.0, 0.0, pot, gx, gy, gz,
            kernel_mode=kernel_mode, is_f64=is_f64, n_sq=n_sq, has_dip=False,
        )


@kernel
def list1_p2p_3d_full_kernel(
    tx: _c._Att, ty: _c._Att, tz: _c._Att, sx: _c._Ast, sy: _c._Ast, sz: _c._Ast,
    q: _c._Ast, dx_d: _c._Ast, dy_d: _c._Ast, dz_d: _c._Ast, nbr_tile: _Anbr,
    kappa: _c._Sc, neg_kappa_scaled: _c._Sc, scale: _c._Sc, w_chg: _c._Sc,
    w_dip: _c._Sc, pot: _c._Att, gx: _c._Att, gy: _c._Att, gz: _c._Att,
    *, kernel_mode: Const[int] = 0, is_f64: Const[bool] = True, n_sq: Const[int] = 6,
):
    """Unified 16x16 SIMD 3D charge+dipole List-1 P2P (0=Lap, 1=Yuk-SS, 2=Yuk-ex)."""
    for ta in pot.dom:
        _emit_3d_list1_tile(
            ta, tx, ty, tz, sx, sy, sz, q, dx_d, dy_d, dz_d, nbr_tile, kappa,
            neg_kappa_scaled, scale, w_chg, w_dip, pot, gx, gy, gz,
            kernel_mode=kernel_mode, is_f64=is_f64, n_sq=n_sq, has_dip=True,
        )


@kernel
def list1_p2p_2d_laplace_chg_pg2_kernel(
    tx: _c._Alp, ty: _c._Alp, sx_nbr: _c._Aln, sy_nbr: _c._Aln, q_nbr: _c._Aln,
    scale: _c._Sc, pot: _c._Alp, gx: _c._Alp, gy: _c._Alp,
):
    """Streaming SIMD List-1 P2P for 2D Laplace charge potential + gradient."""
    _emit_lap2d_list1(
        tx, ty, sx_nbr, sy_nbr, q_nbr, None, None, scale, 1.0, 0.0, pot, gx, gy,
        has_dip=False,
    )


@kernel
def list1_p2p_2d_laplace_full_kernel(
    tx: _c._Alp, ty: _c._Alp, sx_nbr: _c._Aln, sy_nbr: _c._Aln, q_nbr: _c._Aln,
    dx_nbr: _c._Aln, dy_nbr: _c._Aln, scale: _c._Sc, w_chg: _c._Sc, w_dip: _c._Sc,
    pot: _c._Alp, gx: _c._Alp, gy: _c._Alp,
):
    """Streaming SIMD List-1 P2P for 2D Laplace charges + dipoles."""
    _emit_lap2d_list1(
        tx, ty, sx_nbr, sy_nbr, q_nbr, dx_nbr, dy_nbr, scale, w_chg, w_dip,
        pot, gx, gy, has_dip=True,
    )
