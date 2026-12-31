# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified 3D P2P Loopty kernels (Laplace, Yukawa, Helmholtz, Stokes, Maxwell)."""

from __future__ import annotations

from typing import Any

from loopty import Arr, Const, Fin, kernel, let, scratch
from loopty.math import cos, exp, sin, sqrt, where

from volumential.fmm._classical_kernels._dims import (
    _W,
    _l1_nbr_cl,
    _n_src_cl,
    _n_st_cl,
    _n_tt_cl,
    _nd_cl,
    _T_cl,
)
from volumential.fmm._classical_kernels._p2p_2d import (
    _alloc_1d,
    _store_scaled,
    _zero_acc,
)


def _emit_3d_real_pair(
    dx: Any, dy: Any, dz: Any, qj: Any, px: Any, py: Any, pz: Any, kappa: Any,
    bufs: tuple[Any, ...], acc: Any, lane: Any, *, is_yukawa: bool, has_chg: bool, has_dip: bool, pg: int,
) -> None:
    """Accumulate one 3D Laplace or Yukawa pair (1 write/component)."""
    dx_b, dy_b, dz_b, r_b, ir_b, a0_b, a1_b, a2_b, a3_b = bufs
    dx_b[lane], dy_b[lane], dz_b[lane] = dx, dy, dz
    dxv, dyv, dzv = dx_b[lane], dy_b[lane], dz_b[lane]
    r2 = let(dxv * dxv + dyv * dyv + dzv * dzv)
    r_b[lane] = sqrt(where(r2 > 0.0, r2, 1.0))
    ir_b[lane] = where(r2 > 0.0, 1.0, 0.0) / r_b[lane]
    ir2 = let(ir_b[lane] * ir_b[lane])
    if not is_yukawa:
        a0_b[lane] = ir_b[lane]
        a1_b[lane] = -a0_b[lane] * ir2
        a2_b[lane] = -3.0 * a1_b[lane] * ir2
        a3_b[lane] = -5.0 * a2_b[lane] * ir2
    else:
        kr = let(kappa * r_b[lane])
        em = let(exp(-kr) * ir_b[lane])
        a0_b[lane], a1_b[lane] = em, -(1.0 + kr) * em * ir2
        a2_b[lane] = (3.0 + 3.0 * kr + kr * kr) * em * ir2 * ir2
        a3_b[lane] = -(15.0 + 15.0 * kr + 6.0 * kr * kr + kr * kr * kr) * em * ir2 * ir2 * ir2
    a0, a1, a2, a3 = a0_b[lane], a1_b[lane], a2_b[lane], a3_b[lane]
    al = let(px * dxv + py * dyv + pz * dzv) if has_dip else 0.0
    acc[0, lane] += (qj * a0 if has_chg else 0.0) - (a1 * al if has_dip else 0.0)
    if pg >= 2:
        a2al = let(a2 * al) if has_dip else 0.0
        acc[1, lane] += (qj * a1 * dxv if has_chg else 0.0) - (a1 * px + a2al * dxv if has_dip else 0.0)
        acc[2, lane] += (qj * a1 * dyv if has_chg else 0.0) - (a1 * py + a2al * dyv if has_dip else 0.0)
        acc[3, lane] += (qj * a1 * dzv if has_chg else 0.0) - (a1 * pz + a2al * dzv if has_dip else 0.0)
    if pg == 3:
        qa2, a3al = (let(qj * a2) if has_chg else 0.0), (let(a3 * al) if has_dip else 0.0)
        acc[4, lane] += (qj * a1 + qa2 * dxv * dxv if has_chg else 0.0) - (a2 * (al + 2.0 * px * dxv) + a3al * dxv * dxv if has_dip else 0.0)
        acc[5, lane] += (qa2 * dxv * dyv if has_chg else 0.0) - (a2 * (px * dyv + py * dxv) + a3al * dxv * dyv if has_dip else 0.0)
        acc[6, lane] += (qa2 * dxv * dzv if has_chg else 0.0) - (a2 * (px * dzv + pz * dxv) + a3al * dxv * dzv if has_dip else 0.0)
        acc[7, lane] += (qj * a1 + qa2 * dyv * dyv if has_chg else 0.0) - (a2 * (al + 2.0 * py * dyv) + a3al * dyv * dyv if has_dip else 0.0)
        acc[8, lane] += (qa2 * dyv * dzv if has_chg else 0.0) - (a2 * (py * dzv + pz * dyv) + a3al * dyv * dzv if has_dip else 0.0)
        acc[9, lane] += (qj * a1 + qa2 * dzv * dzv if has_chg else 0.0) - (a2 * (al + 2.0 * pz * dzv) + a3al * dzv * dzv if has_dip else 0.0)


def _emit_3d_helm_pair(
    dx: Any, dy: Any, dz: Any, qjr: Any, qji: Any, pxr: Any, pxi: Any, pyr: Any, pyi: Any, pzr: Any, pzi: Any,
    kr: Any, ki: Any, bufs: tuple[Any, ...], ar: Any, ai: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int, is_real_k: bool,
) -> None:
    """Accumulate one 3D complex Helmholtz pair (1 write/component)."""
    dx_b, dy_b, dz_b, r_b, ir_b, ezr_b, ezi_b, a0r_b, a0i_b, a1r_b, a1i_b, a2r_b, a2i_b = bufs
    dx_b[lane], dy_b[lane], dz_b[lane] = dx, dy, dz
    dxv, dyv, dzv = dx_b[lane], dy_b[lane], dz_b[lane]
    r2 = let(dxv * dxv + dyv * dyv + dzv * dzv)
    r_b[lane], ir_b[lane] = sqrt(where(r2 > 0.0, r2, 1.0)), where(r2 > 0.0, 1.0, 0.0) / sqrt(where(r2 > 0.0, r2, 1.0))
    rv, ir = r_b[lane], ir_b[lane]
    ir2 = let(ir * ir)
    ir3, ir5 = let(ir2 * ir), let(ir2 * ir2 * ir)
    wr, wi, em = (0.0 if is_real_k else let(ki * rv)), let(-kr * rv), (1.0 if is_real_k else let(exp(-let(ki * rv))))
    ezr_b[lane], ezi_b[lane] = em * cos(kr * rv), em * sin(kr * rv)
    ezr, ezi = ezr_b[lane], ezi_b[lane]
    a0r_b[lane], a0i_b[lane] = ezr * ir, ezi * ir
    p1r = let(1.0 + wr)
    a1r_b[lane], a1i_b[lane] = -(p1r * ezr - wi * ezi) * ir3, -(p1r * ezi + wi * ezr) * ir3
    w2r, w2i = let(wr * wr - wi * wi), let(2.0 * wr * wi)
    p2r, p2i = let(3.0 + 3.0 * wr + w2r), let(3.0 * wi + w2i)
    a2r_b[lane], a2i_b[lane] = (p2r * ezr - p2i * ezi) * ir5, (p2r * ezi + p2i * ezr) * ir5
    a0r, a0i, a1r, a1i, a2r, a2i = a0r_b[lane], a0i_b[lane], a1r_b[lane], a1i_b[lane], a2r_b[lane], a2i_b[lane]
    alr, ali = (let(pxr * dxv + pyr * dyv + pzr * dzv), let(pxi * dxv + pyi * dyv + pzi * dzv)) if has_dip else (0.0, 0.0)
    ar[0, lane] += (qjr * a0r - qji * a0i if has_chg else 0.0) - (a1r * alr - a1i * ali if has_dip else 0.0)
    ai[0, lane] += (qjr * a0i + qji * a0r if has_chg else 0.0) - (a1r * ali + a1i * alr if has_dip else 0.0)
    if pg >= 2:
        qa1r, qa1i = (let(qjr * a1r - qji * a1i), let(qjr * a1i + qji * a1r)) if has_chg else (0.0, 0.0)
        a2ar, a2ai = (let(a2r * alr - a2i * ali), let(a2r * ali + a2i * alr)) if has_dip else (0.0, 0.0)
        ar[1, lane] += (qa1r * dxv if has_chg else 0.0) - ((a1r * pxr - a1i * pxi) + a2ar * dxv if has_dip else 0.0)
        ai[1, lane] += (qa1i * dxv if has_chg else 0.0) - ((a1r * pxi + a1i * pxr) + a2ai * dxv if has_dip else 0.0)
        ar[2, lane] += (qa1r * dyv if has_chg else 0.0) - ((a1r * pyr - a1i * pyi) + a2ar * dyv if has_dip else 0.0)
        ai[2, lane] += (qa1i * dyv if has_chg else 0.0) - ((a1r * pyi + a1i * pyr) + a2ai * dyv if has_dip else 0.0)
        ar[3, lane] += (qa1r * dzv if has_chg else 0.0) - ((a1r * pzr - a1i * pzi) + a2ar * dzv if has_dip else 0.0)
        ai[3, lane] += (qa1i * dzv if has_chg else 0.0) - ((a1r * pzi + a1i * pzr) + a2ai * dzv if has_dip else 0.0)
    if pg == 3:
        qa1r, qa1i, qa2r, qa2i = (let(qjr * a1r - qji * a1i), let(qjr * a1i + qji * a1r), let(qjr * a2r - qji * a2i), let(qjr * a2i + qji * a2r)) if has_chg else (0.0, 0.0, 0.0, 0.0)
        if has_dip:
            w3r, w3i = let(w2r * wr - w2i * wi), let(w2r * wi + w2i * wr)
            p3r, p3i, ir7 = let(15.0 + 15.0 * wr + 6.0 * w2r + w3r), let(15.0 * wi + 6.0 * w2i + w3i), let(ir5 * ir2)
            a3r, a3i = let(-(p3r * ezr - p3i * ezi) * ir7), let(-(p3r * ezi + p3i * ezr) * ir7)
            a3ar, a3ai = let(a3r * alr - a3i * ali), let(a3r * ali + a3i * alr)
            txxr, txxi, txyr, txyi = let(alr + 2.0 * pxr * dxv), let(ali + 2.0 * pxi * dxv), let(pxr * dyv + pyr * dxv), let(pxi * dyv + pyi * dxv)
            txzr, txzi, tyyr, tyyi = let(pxr * dzv + pzr * dxv), let(pxi * dzv + pzi * dxv), let(alr + 2.0 * pyr * dyv), let(ali + 2.0 * pyi * dyv)
            tyzr, tyzi, tzzr, tzzi = let(pyr * dzv + pzr * dyv), let(pyi * dzv + pzi * dyv), let(alr + 2.0 * pzr * dzv), let(ali + 2.0 * pzi * dzv)
        else:
            a3ar = a3ai = txxr = txxi = txyr = txyi = txzr = txzi = tyyr = tyyi = tyzr = tyzi = tzzr = tzzi = 0.0
        ar[4, lane] += (qa1r + qa2r * dxv * dxv if has_chg else 0.0) - ((a2r * txxr - a2i * txxi) + a3ar * dxv * dxv if has_dip else 0.0)
        ai[4, lane] += (qa1i + qa2i * dxv * dxv if has_chg else 0.0) - ((a2r * txxi + a2i * txxr) + a3ai * dxv * dxv if has_dip else 0.0)
        ar[5, lane] += (qa2r * dxv * dyv if has_chg else 0.0) - ((a2r * txyr - a2i * txyi) + a3ar * dxv * dyv if has_dip else 0.0)
        ai[5, lane] += (qa2i * dxv * dyv if has_chg else 0.0) - ((a2r * txyi + a2i * txyr) + a3ai * dxv * dyv if has_dip else 0.0)
        ar[6, lane] += (qa2r * dxv * dzv if has_chg else 0.0) - ((a2r * txzr - a2i * txzi) + a3ar * dxv * dzv if has_dip else 0.0)
        ai[6, lane] += (qa2i * dxv * dzv if has_chg else 0.0) - ((a2r * txzi + a2i * txzr) + a3ai * dxv * dzv if has_dip else 0.0)
        ar[7, lane] += (qa1r + qa2r * dyv * dyv if has_chg else 0.0) - ((a2r * tyyr - a2i * tyyi) + a3ar * dyv * dyv if has_dip else 0.0)
        ai[7, lane] += (qa1i + qa2i * dyv * dyv if has_chg else 0.0) - ((a2r * tyyi + a2i * tyyr) + a3ai * dyv * dyv if has_dip else 0.0)
        ar[8, lane] += (qa2r * dyv * dzv if has_chg else 0.0) - ((a2r * tyzr - a2i * tyzi) + a3ar * dyv * dzv if has_dip else 0.0)
        ai[8, lane] += (qa2i * dyv * dzv if has_chg else 0.0) - ((a2r * tyzi + a2i * tyzr) + a3ai * dyv * dzv if has_dip else 0.0)
        ar[9, lane] += (qa1r + qa2r * dzv * dzv if has_chg else 0.0) - ((a2r * tzzr - a2i * tzzi) + a3ar * dzv * dzv if has_dip else 0.0)
        ai[9, lane] += (qa1i + qa2i * dzv * dzv if has_chg else 0.0) - ((a2r * tzzi + a2i * tzzr) + a3ai * dzv * dzv if has_dip else 0.0)


def _emit_stokes3d_pair(
    rx: Any, ry: Any, rz: Any, fxj: Any, fyj: Any, fzj: Any, mxj: Any, myj: Any, mzj: Any,
    nxj: Any, nyj: Any, nzj: Any, mdn: Any, c_f: Any, c_fp: Any, c_s: Any, c_sp: Any,
    bufs: tuple[Any, ...], acc: Any, lane: Any, *, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Accumulate one 3D Stokeslet + Stresslet pair (1 write/component)."""
    rx_b, ry_b, rz_b, ir_b, ir3_b, ir5_b, ir7_b = bufs
    rx_b[lane], ry_b[lane], rz_b[lane] = rx, ry, rz
    rxv, ryv, rzv = rx_b[lane], ry_b[lane], rz_b[lane]
    r2 = let(rxv * rxv + ryv * ryv + rzv * rzv)
    ir_b[lane] = where(r2 > 0.0, 1.0, 0.0) / sqrt(where(r2 > 0.0, r2, 1.0))
    ir = ir_b[lane]
    ir2 = let(ir * ir)
    ir3_b[lane] = ir2 * ir
    ir5_b[lane] = ir3_b[lane] * ir2
    ir7_b[lane] = ir5_b[lane] * ir2
    ir3, ir5, ir7 = ir3_b[lane], ir5_b[lane], ir7_b[lane]
    rd = let(rxv * fxj + ryv * fyj + rzv * fzj) if has_f else 0.0
    rd3 = let(rd * ir3) if has_f else 0.0
    rm, rn = (let(rxv * mxj + ryv * myj + rzv * mzj), let(rxv * nxj + ryv * nyj + rzv * nzj)) if has_s else (0.0, 0.0)
    ab = let(rm * rn) if has_s else 0.0
    ab5 = let(ab * ir5) if has_s else 0.0
    acc[0, lane] += (c_f * (fxj * ir + rd3 * rxv) if has_f else 0.0) + (c_s * ab5 * rxv if has_s else 0.0)
    acc[1, lane] += (c_f * (fyj * ir + rd3 * ryv) if has_f else 0.0) + (c_s * ab5 * ryv if has_s else 0.0)
    acc[2, lane] += (c_f * (fzj * ir + rd3 * rzv) if has_f else 0.0) + (c_s * ab5 * rzv if has_s else 0.0)
    if want_p:
        acc[3, lane] += (c_fp * rd3 if has_f else 0.0) + (c_sp * (-mdn * ir3 + 3.0 * ab5) if has_s else 0.0)
    if pg == 2:
        t5 = let(-3.0 * rd * ir5) if has_f else 0.0
        w0, w1, w2, t7 = (let(mxj * rn + nxj * rm), let(myj * rn + nyj * rm), let(mzj * rn + nzj * rm), let(-5.0 * ab * ir7)) if has_s else (0.0, 0.0, 0.0, 0.0)
        acc[4, lane] += (c_f * (rd3 + t5 * rxv * rxv) if has_f else 0.0) + (c_s * ((w0 * rxv + ab) * ir5 + t7 * rxv * rxv) if has_s else 0.0)
        acc[5, lane] += (c_f * ((-fyj * rxv + fxj * ryv) * ir3 + t5 * rxv * ryv) if has_f else 0.0) + (c_s * ((w0 * ryv) * ir5 + t7 * rxv * ryv) if has_s else 0.0)
        acc[6, lane] += (c_f * ((-fzj * rxv + fxj * rzv) * ir3 + t5 * rxv * rzv) if has_f else 0.0) + (c_s * ((w0 * rzv) * ir5 + t7 * rxv * rzv) if has_s else 0.0)
        acc[7, lane] += (c_f * ((-fxj * ryv + fyj * rxv) * ir3 + t5 * ryv * rxv) if has_f else 0.0) + (c_s * ((w1 * rxv) * ir5 + t7 * ryv * rxv) if has_s else 0.0)
        acc[8, lane] += (c_f * (rd3 + t5 * ryv * ryv) if has_f else 0.0) + (c_s * ((w1 * ryv + ab) * ir5 + t7 * ryv * ryv) if has_s else 0.0)
        acc[9, lane] += (c_f * ((-fzj * ryv + fyj * rzv) * ir3 + t5 * ryv * rzv) if has_f else 0.0) + (c_s * ((w1 * rzv) * ir5 + t7 * ryv * rzv) if has_s else 0.0)
        acc[10, lane] += (c_f * ((-fxj * rzv + fzj * rxv) * ir3 + t5 * rzv * rxv) if has_f else 0.0) + (c_s * ((w2 * rxv) * ir5 + t7 * rzv * rxv) if has_s else 0.0)
        acc[11, lane] += (c_f * ((-fyj * rzv + fzj * ryv) * ir3 + t5 * rzv * ryv) if has_f else 0.0) + (c_s * ((w2 * ryv) * ir5 + t7 * rzv * ryv) if has_s else 0.0)
        acc[12, lane] += (c_f * (rd3 + t5 * rzv * rzv) if has_f else 0.0) + (c_s * ((w2 * rzv + ab) * ir5 + t7 * rzv * rzv) if has_s else 0.0)


def _emit_maxwell3d_pair(
    rx: Any, ry: Any, rz: Any, jxr: Any, jxi: Any, jyr: Any, jyi: Any, jzr: Any, jzi: Any,
    mxr: Any, mxi: Any, myr: Any, myi: Any, mzr: Any, mzi: Any, qer: Any, qei: Any, qmr: Any, qmi: Any,
    kr: Any, ki: Any, ikr: Any, iki: Any, k2r: Any, k2i: Any, scale: Any,
    bufs: tuple[Any, ...], ar: Any, ai: Any, lane: Any, *, mode: int, is_static: bool, is_real_k: bool,
) -> None:
    """Accumulate one 3D Maxwell pair (1 write/component)."""
    rx_b, ry_b, rz_b, r_b, ir_b, a0r_b, a0i_b, a1r_b, a1i_b, a2r_b, a2i_b = bufs
    rx_b[lane], ry_b[lane], rz_b[lane] = rx, ry, rz
    rxv, ryv, rzv = rx_b[lane], ry_b[lane], rz_b[lane]
    r2 = let(rxv * rxv + ryv * ryv + rzv * rzv)
    r_b[lane], ir_b[lane] = sqrt(where(r2 > 0.0, r2, 1.0)), where(r2 > 0.0, 1.0, 0.0) / sqrt(where(r2 > 0.0, r2, 1.0))
    rv, ir = r_b[lane], ir_b[lane]
    ir2 = let(ir * ir)
    ir3, ir5 = let(ir2 * ir), let(ir2 * ir2 * ir)
    if is_static:
        a0r_b[lane], a0i_b[lane], a1r_b[lane], a1i_b[lane], a2r_b[lane], a2i_b[lane] = scale * ir, 0.0, -scale * ir3, 0.0, 3.0 * scale * ir5, 0.0
    else:
        wr, wi = (0.0 if is_real_k else let(ki * rv)), let(-kr * rv)
        em = scale if is_real_k else let(scale * exp(-wr))
        ezr, ezi = let(em * cos(kr * rv)), let(em * sin(kr * rv))
        a0r_b[lane], a0i_b[lane] = ezr * ir, ezi * ir
        p1r = let(1.0 + wr)
        a1r_b[lane], a1i_b[lane] = -(p1r * ezr - wi * ezi) * ir3, -(p1r * ezi + wi * ezr) * ir3
        w2r, w2i = let(wr * wr - wi * wi), let(2.0 * wr * wi)
        p2r, p2i = let(3.0 + 3.0 * wr + w2r), let(3.0 * wi + w2i)
        a2r_b[lane], a2i_b[lane] = (p2r * ezr - p2i * ezi) * ir5, (p2r * ezi + p2i * ezr) * ir5
    a0r, a0i, a1r, a1i, a2r, a2i = a0r_b[lane], a0i_b[lane], a1r_b[lane], a1i_b[lane], a2r_b[lane], a2i_b[lane]
    jcxr, jcxi = let(ryv * jzr - rzv * jyr), let(ryv * jzi - rzv * jyi)
    jcyr, jcyi = let(rzv * jxr - rxv * jzr), let(rzv * jxi - rxv * jzi)
    jczr, jczi = let(rxv * jyr - ryv * jxr), let(rxv * jyi - ryv * jxi)
    mcxr, mcxi = let(ryv * mzr - rzv * myr), let(ryv * mzi - rzv * myi)
    mcyr, mcyi = let(rzv * mxr - rxv * mzr), let(rzv * mxi - rxv * mzi)
    mczr, mczi = let(rxv * myr - ryv * mxr), let(rxv * myi - ryv * mxi)
    fer, fei = let(a1r * qer - a1i * qei), let(a1r * qei + a1i * qer)
    if mode == 0:
        ik0r, ik0i = (let(ikr * a0r - iki * a0i), let(ikr * a0i + iki * a0r)) if not is_static else (0.0, 0.0)
        fmr, fmi = let(a1r * qmr - a1i * qmi), let(a1r * qmi + a1i * qmr)
        ar[0, lane] += (ik0r * jxr - ik0i * jxi if not is_static else 0.0) - ((a1r * mcxr - a1i * mcxi) + fer * rxv)
        ai[0, lane] += (ik0r * jxi + ik0i * jxr if not is_static else 0.0) - ((a1r * mcxi + a1i * mcxr) + fei * rxv)
        ar[1, lane] += (ik0r * jyr - ik0i * jyi if not is_static else 0.0) - ((a1r * mcyr - a1i * mcyi) + fer * ryv)
        ai[1, lane] += (ik0r * jyi + ik0i * jyr if not is_static else 0.0) - ((a1r * mcyi + a1i * mcyr) + fei * ryv)
        ar[2, lane] += (ik0r * jzr - ik0i * jzi if not is_static else 0.0) - ((a1r * mczr - a1i * mczi) + fer * rzv)
        ai[2, lane] += (ik0r * jzi + ik0i * jzr if not is_static else 0.0) - ((a1r * mczi + a1i * mczr) + fei * rzv)
        ar[3, lane] += (ik0r * mxr - ik0i * mxi if not is_static else 0.0) + (a1r * jcxr - a1i * jcxi) - fmr * rxv
        ai[3, lane] += (ik0r * mxi + ik0i * mxr if not is_static else 0.0) + (a1r * jcxi + a1i * jcxr) - fmi * rxv
        ar[4, lane] += (ik0r * myr - ik0i * myi if not is_static else 0.0) + (a1r * jcyr - a1i * jcyi) - fmr * ryv
        ai[4, lane] += (ik0r * myi + ik0i * myr if not is_static else 0.0) + (a1r * jcyi + a1i * jcyr) - fmi * ryv
        ar[5, lane] += (ik0r * mzr - ik0i * mzi if not is_static else 0.0) + (a1r * jczr - a1i * jczi) - fmr * rzv
        ai[5, lane] += (ik0r * mzi + ik0i * mzr if not is_static else 0.0) + (a1r * jczi + a1i * jczr) - fmi * rzv
    else:
        bvr, bvi = let(a1r + (k2r * a0r - k2i * a0i)), let(a1i + (k2r * a0i + k2i * a0r))
        rmr, rmi = let(rxv * mxr + ryv * myr + rzv * mzr), let(rxv * mxi + ryv * myi + rzv * mzi)
        a2rmr, a2rmi = let(a2r * rmr - a2i * rmi), let(a2r * rmi + a2i * rmr)
        rjr, rji = let(rxv * jxr + ryv * jyr + rzv * jzr), let(rxv * jxi + ryv * jyi + rzv * jzi)
        k2a0r, k2a0i = (let(k2r * a0r - k2i * a0i), let(k2r * a0i + k2i * a0r)) if not is_static else (0.0, 0.0)
        ar[0, lane] += (a0r * jxr - a0i * jxi) + (a1r * mcxr - a1i * mcxi) + fer * rxv
        ai[0, lane] += (a0r * jxi + a0i * jxr) + (a1r * mcxi + a1i * mcxr) + fei * rxv
        ar[1, lane] += (a0r * jyr - a0i * jyi) + (a1r * mcyr - a1i * mcyi) + fer * ryv
        ai[1, lane] += (a0r * jyi + a0i * jyr) + (a1r * mcyi + a1i * mcyr) + fei * ryv
        ar[2, lane] += (a0r * jzr - a0i * jzi) + (a1r * mczr - a1i * mczi) + fer * rzv
        ai[2, lane] += (a0r * jzi + a0i * jzr) + (a1r * mczi + a1i * mczr) + fei * rzv
        ar[3, lane] += (a1r * jcxr - a1i * jcxi) + (bvr * mxr - bvi * mxi) + a2rmr * rxv
        ai[3, lane] += (a1r * jcxi + a1i * jcxr) + (bvr * mxi + bvi * mxr) + a2rmi * rxv
        ar[4, lane] += (a1r * jcyr - a1i * jcyi) + (bvr * myr - bvi * myi) + a2rmr * ryv
        ai[4, lane] += (a1r * jcyi + a1i * jcyr) + (bvr * myi + bvi * myr) + a2rmi * ryv
        ar[5, lane] += (a1r * jczr - a1i * jczi) + (bvr * mzr - bvi * mzi) + a2rmr * rzv
        ai[5, lane] += (a1r * jczi + a1i * jczr) + (bvr * mzi + bvi * mzr) + a2rmi * rzv
        ar[6, lane] += (a1r * rjr - a1i * rji) - (k2a0r * qer - k2a0i * qei if not is_static else 0.0)
        ai[6, lane] += (a1r * rji + a1i * rjr) - (k2a0r * qei + k2a0i * qer if not is_static else 0.0)


@kernel
def direct_3d_real_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl], sz: Arr[Fin[_n_src_cl], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl], kappa: _T_cl, scale: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, is_yukawa: Const[bool] = False, has_chg: Const[bool] = True, has_dip: Const[bool] = False, pg: Const[int] = 3,
):
    """SIMD-tiled 3D Laplace/Yukawa direct P2P with packed ``(q, dx, dy, dz)``."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc, bufs = scratch((Fin[10], Fin[_W]), dtype=_T_cl), _alloc_1d(9)
            _zero_acc(acc, 10)
            for j in sx.dom:
                xj, yj, zj = let(sx[j]), let(sy[j]), let(sz[j])
                qj = let(src_den[d, 0, j]) if has_chg else 0.0
                px, py, pz = (let(src_den[d, 1, j]), let(src_den[d, 2, j]), let(src_den[d, 3, j])) if has_dip else (0.0, 0.0, 0.0)
                for i in Fin.loop(_W):
                    _emit_3d_real_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), qj, px, py, pz, kappa, bufs, acc, i, is_yukawa=bool(is_yukawa), has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg))
            _store_scaled(acc, out, d, ta, 10, scale)


@kernel
def list1_p2p_3d_real_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]], kappa: _T_cl, scale: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, is_yukawa: Const[bool] = False, has_chg: Const[bool] = True, has_dip: Const[bool] = False, pg: Const[int] = 3,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Laplace and Yukawa with Hessian."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc, bufs = scratch((Fin[10], Fin[_W]), dtype=_T_cl), _alloc_1d(9)
            _zero_acc(acc, 10)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj, zj = let(sx[tb, j]), let(sy[tb, j]), let(sz[tb, j])
                    qj = let(src_den[d, 0, tb, j]) if has_chg else 0.0
                    px, py, pz = (let(src_den[d, 1, tb, j]), let(src_den[d, 2, tb, j]), let(src_den[d, 3, tb, j])) if has_dip else (0.0, 0.0, 0.0)
                    for i in Fin.loop(_W):
                        _emit_3d_real_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), qj, px, py, pz, kappa, bufs, acc, i, is_yukawa=bool(is_yukawa), has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg))
            _store_scaled(acc, out, d, ta, 10, scale)


@kernel
def direct_3d_helm_pg3_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl], sz: Arr[Fin[_n_src_cl], _T_cl],
    den_r: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[4], Fin[_n_src_cl], _T_cl],
    kr: _T_cl, ki: _T_cl, scale: _T_cl,
    out_r: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl], out_i: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = False, pg: Const[int] = 3, is_real_k: Const[bool] = True,
):
    """SIMD-tiled 3D Helmholtz direct P2P with packed complex ``(q, dx, dy, dz)``."""
    for ta in tx.dom:
        for d in den_r.dom:
            ar, ai, bufs = scratch((Fin[10], Fin[_W]), dtype=_T_cl), scratch((Fin[10], Fin[_W]), dtype=_T_cl), _alloc_1d(13)
            _zero_acc(ar, 10)
            _zero_acc(ai, 10)
            for j in sx.dom:
                xj, yj, zj = let(sx[j]), let(sy[j]), let(sz[j])
                qjr, qji = (let(den_r[d, 0, j]), let(den_i[d, 0, j])) if has_chg else (0.0, 0.0)
                pxr, pxi, pyr, pyi, pzr, pzi = (let(den_r[d, 1, j]), let(den_i[d, 1, j]), let(den_r[d, 2, j]), let(den_i[d, 2, j]), let(den_r[d, 3, j]), let(den_i[d, 3, j])) if has_dip else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                for i in Fin.loop(_W):
                    _emit_3d_helm_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), qjr, qji, pxr, pxi, pyr, pyi, pzr, pzi, kr, ki, bufs, ar, ai, i, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg), is_real_k=bool(is_real_k))
            _store_scaled(ar, out_r, d, ta, 10, scale)
            _store_scaled(ai, out_i, d, ta, 10, scale)


@kernel
def list1_p2p_3d_helm_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    den_r: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[4], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]], kr: _T_cl, ki: _T_cl, scale: _T_cl,
    out_r: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl], out_i: Arr[Fin[_nd_cl], Fin[10], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_chg: Const[bool] = True, has_dip: Const[bool] = False, pg: Const[int] = 3, is_real_k: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Helmholtz with Hessian."""
    for ta in nbr_tile.dom:
        for d in den_r.dom:
            ar, ai, bufs = scratch((Fin[10], Fin[_W]), dtype=_T_cl), scratch((Fin[10], Fin[_W]), dtype=_T_cl), _alloc_1d(13)
            _zero_acc(ar, 10)
            _zero_acc(ai, 10)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj, zj = let(sx[tb, j]), let(sy[tb, j]), let(sz[tb, j])
                    qjr, qji = (let(den_r[d, 0, tb, j]), let(den_i[d, 0, tb, j])) if has_chg else (0.0, 0.0)
                    pxr, pxi, pyr, pyi, pzr, pzi = (let(den_r[d, 1, tb, j]), let(den_i[d, 1, tb, j]), let(den_r[d, 2, tb, j]), let(den_i[d, 2, tb, j]), let(den_r[d, 3, tb, j]), let(den_i[d, 3, tb, j])) if has_dip else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    for i in Fin.loop(_W):
                        _emit_3d_helm_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), qjr, qji, pxr, pxi, pyr, pyi, pzr, pzi, kr, ki, bufs, ar, ai, i, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg), is_real_k=bool(is_real_k))
            _store_scaled(ar, out_r, d, ta, 10, scale)
            _store_scaled(ai, out_i, d, ta, 10, scale)


@kernel
def direct_stokes3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl], sz: Arr[Fin[_n_src_cl], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[9], Fin[_n_src_cl], _T_cl],
    c_f: _T_cl, c_fp: _T_cl, c_s: _T_cl, c_sp: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[13], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_f: Const[bool] = True, has_s: Const[bool] = True, pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """SIMD-tiled 3D Stokes direct P2P with packed ``(f, m, n)`` densities."""
    for ta in tx.dom:
        for d in src_den.dom:
            acc, bufs = scratch((Fin[13], Fin[_W]), dtype=_T_cl), _alloc_1d(7)
            _zero_acc(acc, 13)
            for j in sx.dom:
                xj, yj, zj = let(sx[j]), let(sy[j]), let(sz[j])
                fxj, fyj, fzj = (let(src_den[d, 0, j]), let(src_den[d, 1, j]), let(src_den[d, 2, j])) if has_f else (0.0, 0.0, 0.0)
                mxj, myj, mzj, nxj, nyj, nzj = (let(src_den[d, 3, j]), let(src_den[d, 4, j]), let(src_den[d, 5, j]), let(src_den[d, 6, j]), let(src_den[d, 7, j]), let(src_den[d, 8, j])) if has_s else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                mdn = let(mxj * nxj + myj * nyj + mzj * nzj) if has_s else 0.0
                for i in Fin.loop(_W):
                    _emit_stokes3d_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), fxj, fyj, fzj, mxj, myj, mzj, nxj, nyj, nzj, mdn, c_f, c_fp, c_s, c_sp, bufs, acc, i, has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p))
            _store_scaled(acc, out, d, ta, 13)


@kernel
def list1_p2p_stokes3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    src_den: Arr[Fin[_nd_cl], Fin[9], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]],
    c_f: _T_cl, c_fp: _T_cl, c_s: _T_cl, c_sp: _T_cl,
    out: Arr[Fin[_nd_cl], Fin[13], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, has_f: Const[bool] = True, has_s: Const[bool] = True, pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Stokes (Stokeslet + Stresslet)."""
    for ta in nbr_tile.dom:
        for d in src_den.dom:
            acc, bufs = scratch((Fin[13], Fin[_W]), dtype=_T_cl), _alloc_1d(7)
            _zero_acc(acc, 13)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj, zj = let(sx[tb, j]), let(sy[tb, j]), let(sz[tb, j])
                    fxj, fyj, fzj = (let(src_den[d, 0, tb, j]), let(src_den[d, 1, tb, j]), let(src_den[d, 2, tb, j])) if has_f else (0.0, 0.0, 0.0)
                    mxj, myj, mzj, nxj, nyj, nzj = (let(src_den[d, 3, tb, j]), let(src_den[d, 4, tb, j]), let(src_den[d, 5, tb, j]), let(src_den[d, 6, tb, j]), let(src_den[d, 7, tb, j]), let(src_den[d, 8, tb, j])) if has_s else (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    mdn = let(mxj * nxj + myj * nyj + mzj * nzj) if has_s else 0.0
                    for i in Fin.loop(_W):
                        _emit_stokes3d_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), fxj, fyj, fzj, mxj, myj, mzj, nxj, nyj, nzj, mdn, c_f, c_fp, c_s, c_sp, bufs, acc, i, has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p))
            _store_scaled(acc, out, d, ta, 13)


@kernel
def direct_maxwell3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_src_cl], _T_cl], sy: Arr[Fin[_n_src_cl], _T_cl], sz: Arr[Fin[_n_src_cl], _T_cl],
    den_r: Arr[Fin[_nd_cl], Fin[8], Fin[_n_src_cl], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[8], Fin[_n_src_cl], _T_cl],
    kr: _T_cl, ki: _T_cl, scale: _T_cl,
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl], out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, mode: Const[int] = 0, is_static: Const[bool] = False, is_real_k: Const[bool] = True,
):
    """SIMD-tiled 3D Maxwell direct P2P with packed ``(J, M, Qe, Qm)``."""
    ikr, iki, k2r, k2i = let(-ki), kr, let(kr * kr - ki * ki), let(2.0 * kr * ki)
    for ta in tx.dom:
        for d in den_r.dom:
            ar, ai, bufs = scratch((Fin[7], Fin[_W]), dtype=_T_cl), scratch((Fin[7], Fin[_W]), dtype=_T_cl), _alloc_1d(11)
            _zero_acc(ar, 7)
            _zero_acc(ai, 7)
            for j in sx.dom:
                xj, yj, zj = let(sx[j]), let(sy[j]), let(sz[j])
                jxr, jxi, jyr, jyi, jzr, jzi = let(den_r[d, 0, j]), let(den_i[d, 0, j]), let(den_r[d, 1, j]), let(den_i[d, 1, j]), let(den_r[d, 2, j]), let(den_i[d, 2, j])
                mxr, mxi, myr, myi, mzr, mzi = let(den_r[d, 3, j]), let(den_i[d, 3, j]), let(den_r[d, 4, j]), let(den_i[d, 4, j]), let(den_r[d, 5, j]), let(den_i[d, 5, j])
                qer, qei = let(den_r[d, 6, j]), let(den_i[d, 6, j])
                qmr, qmi = (let(den_r[d, 7, j]), let(den_i[d, 7, j])) if mode == 0 else (0.0, 0.0)
                for i in Fin.loop(_W):
                    _emit_maxwell3d_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), jxr, jxi, jyr, jyi, jzr, jzi, mxr, mxi, myr, myi, mzr, mzi, qer, qei, qmr, qmi, kr, ki, ikr, iki, k2r, k2i, scale, bufs, ar, ai, i, mode=int(mode), is_static=bool(is_static), is_real_k=bool(is_real_k))
            _store_scaled(ar, out_r, d, ta, 7)
            _store_scaled(ai, out_i, d, ta, 7)


@kernel
def list1_p2p_maxwell3d_kernel(
    tx: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], ty: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl], tz: Arr[Fin[_n_tt_cl], Fin[_W], _T_cl],
    sx: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sy: Arr[Fin[_n_st_cl], Fin[_W], _T_cl], sz: Arr[Fin[_n_st_cl], Fin[_W], _T_cl],
    den_r: Arr[Fin[_nd_cl], Fin[8], Fin[_n_st_cl], Fin[_W], _T_cl], den_i: Arr[Fin[_nd_cl], Fin[8], Fin[_n_st_cl], Fin[_W], _T_cl],
    nbr_tile: Arr[Fin[_n_tt_cl], _l1_nbr_cl, Fin[_n_st_cl]], kr: _T_cl, ki: _T_cl, scale: _T_cl,
    out_r: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl], out_i: Arr[Fin[_nd_cl], Fin[7], Fin[_n_tt_cl], Fin[_W], _T_cl],
    *, mode: Const[int] = 0, is_static: Const[bool] = False, is_real_k: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Maxwell (physical ``(E,H)`` & ``emfmm3d``)."""
    ikr, iki, k2r, k2i = let(-ki), kr, let(kr * kr - ki * ki), let(2.0 * kr * ki)
    for ta in nbr_tile.dom:
        for d in den_r.dom:
            ar, ai, bufs = scratch((Fin[7], Fin[_W]), dtype=_T_cl), scratch((Fin[7], Fin[_W]), dtype=_T_cl), _alloc_1d(11)
            _zero_acc(ar, 7)
            _zero_acc(ai, 7)
            for k in nbr_tile.dom[ta]:
                tb = let(nbr_tile[ta, k])
                for j in Fin.loop(_W):
                    xj, yj, zj = let(sx[tb, j]), let(sy[tb, j]), let(sz[tb, j])
                    jxr, jxi, jyr, jyi, jzr, jzi = let(den_r[d, 0, tb, j]), let(den_i[d, 0, tb, j]), let(den_r[d, 1, tb, j]), let(den_i[d, 1, tb, j]), let(den_r[d, 2, tb, j]), let(den_i[d, 2, tb, j])
                    mxr, mxi, myr, myi, mzr, mzi = let(den_r[d, 3, tb, j]), let(den_i[d, 3, tb, j]), let(den_r[d, 4, tb, j]), let(den_i[d, 4, tb, j]), let(den_r[d, 5, tb, j]), let(den_i[d, 5, tb, j])
                    qer, qei = let(den_r[d, 6, tb, j]), let(den_i[d, 6, tb, j])
                    qmr, qmi = (let(den_r[d, 7, tb, j]), let(den_i[d, 7, tb, j])) if mode == 0 else (0.0, 0.0)
                    for i in Fin.loop(_W):
                        _emit_maxwell3d_pair(let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj), jxr, jxi, jyr, jyi, jzr, jzi, mxr, mxi, myr, myi, mzr, mzi, qer, qei, qmr, qmi, kr, ki, ikr, iki, k2r, k2i, scale, bufs, ar, ai, i, mode=int(mode), is_static=bool(is_static), is_real_k=bool(is_real_k))
            _store_scaled(ar, out_r, d, ta, 7)
            _store_scaled(ai, out_i, d, ta, 7)
