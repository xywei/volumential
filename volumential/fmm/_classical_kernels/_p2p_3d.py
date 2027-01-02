# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified 3D P2P Loopty kernels (Laplace, Yukawa, Helmholtz, Stokes, Maxwell)."""

from __future__ import annotations

from typing import Any

from loopty import Const, Fin, kernel, let, scratch
from loopty.math import cos, exp, sin, sqrt, where

from volumential.fmm._classical_kernels import _dims as _d
from volumential.fmm._classical_kernels._p2p_2d import (
    _alloc_1d,
    _cm,
    _cm_let,
    _emit_src_iter,
    _src_at,
    _store_scaled,
    _zero_acc,
)


_W, _T = _d._W, _d._T_cl
_HESS3 = ((4, 0, 0), (5, 0, 1), (6, 0, 2), (7, 1, 1), (8, 1, 2), (9, 2, 2))


def _emit_3d_helm_radial(
    dx: Any, dy: Any, dz: Any, kr: Any, ki: Any, scale: Any,
    bufs: tuple[Any, ...], lane: Any, *, is_static: bool, is_real_k: bool,
) -> tuple[Any, ...]:
    """Compute 3D Helmholtz/static radial factors ``a0, a1, a2`` into lane bufs."""
    dx_b, dy_b, dz_b, r_b, ir_b, a0r_b, a0i_b, a1r_b, a1i_b, a2r_b, a2i_b = bufs
    dx_b[lane], dy_b[lane], dz_b[lane] = dx, dy, dz
    dxv, dyv, dzv = dx_b[lane], dy_b[lane], dz_b[lane]
    r2 = let(dxv * dxv + dyv * dyv + dzv * dzv)
    r_b[lane] = sqrt(where(r2 > 0.0, r2, 1.0))
    ir_b[lane] = where(r2 > 0.0, 1.0, 0.0) / r_b[lane]
    rv, ir = r_b[lane], ir_b[lane]
    ir2 = let(ir * ir)
    ir3, ir5 = let(ir2 * ir), let(ir2 * ir2 * ir)
    if is_static:
        a0r_b[lane], a0i_b[lane] = scale * ir, 0.0
        a1r_b[lane], a1i_b[lane] = -scale * ir3, 0.0
        a2r_b[lane], a2i_b[lane] = 3.0 * scale * ir5, 0.0
        ezr = ezi = wr = wi = w2r = w2i = 0.0
    else:
        wr, wi = (0.0 if is_real_k else let(ki * rv)), let(-kr * rv)
        em = scale if is_real_k else let(scale * exp(-wr))
        ezr, ezi = let(em * cos(kr * rv)), let(em * sin(kr * rv))
        a0r_b[lane], a0i_b[lane] = ezr * ir, ezi * ir
        p1r, p1i = let(1.0 + wr), wi
        r1, i1 = _cm(p1r, p1i, ezr, ezi)
        a1r_b[lane], a1i_b[lane] = -r1 * ir3, -i1 * ir3
        w2r, w2i = _cm_let(wr, wi, wr, wi)
        p2r, p2i = let(3.0 + 3.0 * wr + w2r), let(3.0 * wi + w2i)
        r2c, i2c = _cm(p2r, p2i, ezr, ezi)
        a2r_b[lane], a2i_b[lane] = r2c * ir5, i2c * ir5
    return (
        dxv, dyv, dzv, a0r_b[lane], a0i_b[lane], a1r_b[lane], a1i_b[lane],
        a2r_b[lane], a2i_b[lane], ezr, ezi, wr, wi, w2r, w2i, ir2, ir5,
    )


def _emit_3d_real_pair(
    dx: Any, dy: Any, dz: Any, qj: Any, px: Any, py: Any, pz: Any, kappa: Any,
    bufs: tuple[Any, ...], acc: Any, lane: Any,
    *, is_yukawa: bool, has_chg: bool, has_dip: bool, pg: int,
) -> None:
    """Accumulate one 3D Laplace or Yukawa pair."""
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
        a3_b[lane] = (
            -(15.0 + 15.0 * kr + 6.0 * kr * kr + kr * kr * kr)
            * em * ir2 * ir2 * ir2
        )
    a0, a1, a2, a3 = a0_b[lane], a1_b[lane], a2_b[lane], a3_b[lane]
    al = let(px * dxv + py * dyv + pz * dzv) if has_dip else 0.0
    acc[0, lane] += (qj * a0 if has_chg else 0.0) - (a1 * al if has_dip else 0.0)
    dv_l, pv_l = (dxv, dyv, dzv), (px, py, pz)
    if pg >= 2:
        a2al = let(a2 * al) if has_dip else 0.0
        for idx, (dv, pv) in enumerate(zip(dv_l, pv_l, strict=True), 1):
            acc[idx, lane] += (qj * a1 * dv if has_chg else 0.0) - (
                a1 * pv + a2al * dv if has_dip else 0.0
            )
    if pg == 3:
        qa2 = let(qj * a2) if has_chg else 0.0
        a3al = let(a3 * al) if has_dip else 0.0
        for idx, a, b in _HESS3:
            da, db, pa, pb = dv_l[a], dv_l[b], pv_l[a], pv_l[b]
            ct = (qj * a1 + qa2 * da * db) if a == b else (qa2 * da * db)
            dc = (al + 2.0 * pa * da) if a == b else (pa * db + pb * da)
            acc[idx, lane] += (ct if has_chg else 0.0) - (
                a2 * dc + a3al * da * db if has_dip else 0.0
            )


def _emit_3d_helm_pair(
    dx: Any, dy: Any, dz: Any, qs: list[tuple[Any, Any]], kr: Any, ki: Any,
    bufs: tuple[Any, ...], ar: Any, ai: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int, is_real_k: bool,
) -> None:
    """Accumulate one 3D complex Helmholtz pair."""
    (
        dxv, dyv, dzv, a0r, a0i, a1r, a1i, a2r, a2i,
        ezr, ezi, wr, wi, w2r, w2i, ir2, ir5,
    ) = _emit_3d_helm_radial(
        dx, dy, dz, kr, ki, 1.0, bufs, lane, is_static=False, is_real_k=is_real_k,
    )
    (qjr, qji), (pxr, pxi), (pyr, pyi), (pzr, pzi) = qs
    alr = let(pxr * dxv + pyr * dyv + pzr * dzv) if has_dip else 0.0
    ali = let(pxi * dxv + pyi * dyv + pzi * dzv) if has_dip else 0.0
    c0 = _cm(qjr, qji, a0r, a0i) if has_chg else (0.0, 0.0)
    d0 = _cm(a1r, a1i, alr, ali) if has_dip else (0.0, 0.0)
    ar[0, lane] += c0[0] - d0[0]
    ai[0, lane] += c0[1] - d0[1]
    dv_l, pr_l, pi_l = (dxv, dyv, dzv), (pxr, pyr, pzr), (pxi, pyi, pzi)
    if pg >= 2:
        qa1r, qa1i = _cm_let(qjr, qji, a1r, a1i) if has_chg else (0.0, 0.0)
        a2ar, a2ai = _cm_let(a2r, a2i, alr, ali) if has_dip else (0.0, 0.0)
        for idx, (dv, pr, pi_v) in enumerate(zip(dv_l, pr_l, pi_l, strict=True), 1):
            dr1, di1 = _cm(a1r, a1i, pr, pi_v) if has_dip else (0.0, 0.0)
            ar[idx, lane] += (qa1r * dv if has_chg else 0.0) - (
                dr1 + a2ar * dv if has_dip else 0.0
            )
            ai[idx, lane] += (qa1i * dv if has_chg else 0.0) - (
                di1 + a2ai * dv if has_dip else 0.0
            )
    if pg == 3:
        qa1r, qa1i = _cm_let(qjr, qji, a1r, a1i) if has_chg else (0.0, 0.0)
        qa2r, qa2i = _cm_let(qjr, qji, a2r, a2i) if has_chg else (0.0, 0.0)
        if has_dip:
            w3r, w3i = _cm_let(w2r, w2i, wr, wi)
            p3r = let(15.0 + 15.0 * wr + 6.0 * w2r + w3r)
            p3i, ir7 = let(15.0 * wi + 6.0 * w2i + w3i), let(ir5 * ir2)
            r3, i3 = _cm(p3r, p3i, ezr, ezi)
            a3ar, a3ai = _cm_let(let(-r3 * ir7), let(-i3 * ir7), alr, ali)
        else:
            a3ar, a3ai = 0.0, 0.0
        for idx, a, b in _HESS3:
            da, db = dv_l[a], dv_l[b]
            tr = (
                let(
                    alr + 2.0 * pr_l[a] * da
                    if a == b else pr_l[a] * db + pr_l[b] * da
                )
                if has_dip else 0.0
            )
            ti = (
                let(
                    ali + 2.0 * pi_l[a] * da
                    if a == b else pi_l[a] * db + pi_l[b] * da
                )
                if has_dip else 0.0
            )
            cr = (qa1r + qa2r * da * db) if a == b else (qa2r * da * db)
            ci = (qa1i + qa2i * da * db) if a == b else (qa2i * da * db)
            d2r, d2i = _cm(a2r, a2i, tr, ti) if has_dip else (0.0, 0.0)
            ar[idx, lane] += (cr if has_chg else 0.0) - (
                d2r + a3ar * da * db if has_dip else 0.0
            )
            ai[idx, lane] += (ci if has_chg else 0.0) - (
                d2i + a3ai * da * db if has_dip else 0.0
            )


def _emit_stokes3d_pair(
    rx: Any, ry: Any, rz: Any, fs: list[Any], ss: list[Any], mdn: Any,
    c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, bufs: tuple[Any, ...],
    acc: Any, lane: Any, *, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Accumulate one 3D Stokeslet + Stresslet pair."""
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
    fxj, fyj, fzj = fs
    mxj, myj, mzj, nxj, nyj, nzj = ss
    rd = let(rxv * fxj + ryv * fyj + rzv * fzj) if has_f else 0.0
    rd3 = let(rd * ir3) if has_f else 0.0
    rm = let(rxv * mxj + ryv * myj + rzv * mzj) if has_s else 0.0
    rn = let(rxv * nxj + ryv * nyj + rzv * nzj) if has_s else 0.0
    ab = let(rm * rn) if has_s else 0.0
    ab5 = let(ab * ir5) if has_s else 0.0
    rv_l = (rxv, ryv, rzv)
    for a in range(3):
        acc[a, lane] += (
            c_f * (fs[a] * ir + rd3 * rv_l[a]) if has_f else 0.0
        ) + (c_s * ab5 * rv_l[a] if has_s else 0.0)
    if want_p:
        sp = c_sp * (-mdn * ir3 + 3.0 * ab5) if has_s else 0.0
        acc[3, lane] += (c_fp * rd3 if has_f else 0.0) + sp
    if pg == 2:
        t5 = let(-3.0 * rd * ir5) if has_f else 0.0
        w_l = (
            tuple(let(ss[a] * rn + ss[3 + a] * rm) for a in range(3))
            if has_s else (0.0, 0.0, 0.0)
        )
        t7 = let(-5.0 * ab * ir7) if has_s else 0.0
        for a in range(3):
            for b in range(3):
                ra, rb = rv_l[a], rv_l[b]
                ft = (
                    (rd3 + t5 * ra * ra)
                    if a == b else ((-fs[b] * ra + fs[a] * rb) * ir3 + t5 * ra * rb)
                )
                st = (
                    ((w_l[a] * ra + ab) * ir5 + t7 * ra * ra)
                    if a == b else (w_l[a] * rb * ir5 + t7 * ra * rb)
                )
                acc[4 + 3 * a + b, lane] += (c_f * ft if has_f else 0.0) + (
                    c_s * st if has_s else 0.0
                )


def _emit_maxwell3d_pair(
    rx: Any, ry: Any, rz: Any, vs: list[tuple[Any, Any]], qmr: Any, qmi: Any,
    kr: Any, ki: Any, ikr: Any, iki: Any, k2r: Any, k2i: Any, scale: Any,
    bufs: tuple[Any, ...], ar: Any, ai: Any, lane: Any,
    *, mode: int, is_static: bool, is_real_k: bool,
) -> None:
    """Accumulate one 3D Maxwell pair."""
    rxv, ryv, rzv, a0r, a0i, a1r, a1i, a2r, a2i = _emit_3d_helm_radial(
        rx, ry, rz, kr, ki, scale, bufs, lane,
        is_static=is_static, is_real_k=is_real_k,
    )[:9]
    jr_l, ji_l = [vs[c][0] for c in range(3)], [vs[c][1] for c in range(3)]
    mr_l, mi_l = [vs[c][0] for c in range(3, 6)], [vs[c][1] for c in range(3, 6)]
    qer, qei = vs[6]
    def _cross(v: list[Any]) -> tuple[Any, Any, Any]:
        return (
            let(ryv * v[2] - rzv * v[1]), let(rzv * v[0] - rxv * v[2]),
            let(rxv * v[1] - ryv * v[0]),
        )
    jcr, jci, mcr, mci = _cross(jr_l), _cross(ji_l), _cross(mr_l), _cross(mi_l)
    fer, fei = _cm_let(a1r, a1i, qer, qei)
    rv_l = (rxv, ryv, rzv)
    if mode == 0:
        ik0r, ik0i = _cm_let(ikr, iki, a0r, a0i) if not is_static else (0.0, 0.0)
        fmr, fmi = _cm_let(a1r, a1i, qmr, qmi)
        for a in range(3):
            ej = _cm(ik0r, ik0i, jr_l[a], ji_l[a]) if not is_static else (0.0, 0.0)
            em = _cm(a1r, a1i, mcr[a], mci[a])
            ar[a, lane] += ej[0] - (em[0] + fer * rv_l[a])
            ai[a, lane] += ej[1] - (em[1] + fei * rv_l[a])
            hm = _cm(ik0r, ik0i, mr_l[a], mi_l[a]) if not is_static else (0.0, 0.0)
            hj = _cm(a1r, a1i, jcr[a], jci[a])
            ar[3 + a, lane] += hm[0] + hj[0] - fmr * rv_l[a]
            ai[3 + a, lane] += hm[1] + hj[1] - fmi * rv_l[a]
    else:
        k2a0 = _cm_let(k2r, k2i, a0r, a0i)
        bvr, bvi = let(a1r + k2a0[0]), let(a1i + k2a0[1])
        rmr = let(rxv * mr_l[0] + ryv * mr_l[1] + rzv * mr_l[2])
        rmi = let(rxv * mi_l[0] + ryv * mi_l[1] + rzv * mi_l[2])
        a2rmr, a2rmi = _cm_let(a2r, a2i, rmr, rmi)
        rjr = let(rxv * jr_l[0] + ryv * jr_l[1] + rzv * jr_l[2])
        rji = let(rxv * ji_l[0] + ryv * ji_l[1] + rzv * ji_l[2])
        for a in range(3):
            t0, t1 = _cm(a0r, a0i, jr_l[a], ji_l[a]), _cm(a1r, a1i, mcr[a], mci[a])
            ar[a, lane] += t0[0] + t1[0] + fer * rv_l[a]
            ai[a, lane] += t0[1] + t1[1] + fei * rv_l[a]
            u0, u1 = _cm(a1r, a1i, jcr[a], jci[a]), _cm(bvr, bvi, mr_l[a], mi_l[a])
            ar[3 + a, lane] += u0[0] + u1[0] + a2rmr * rv_l[a]
            ai[3 + a, lane] += u0[1] + u1[1] + a2rmi * rv_l[a]
        rj1 = _cm(a1r, a1i, rjr, rji)
        q2 = _cm(k2a0[0], k2a0[1], qer, qei) if not is_static else (0.0, 0.0)
        ar[6, lane] += rj1[0] - q2[0]
        ai[6, lane] += rj1[1] - q2[1]


def _run_3d_real_tile(
    ta: Any, tx: Any, ty: Any, tz: Any, sx: Any, sy: Any, sz: Any, src_den: Any,
    nbr_tile: Any, kappa: Any, scale: Any, out: Any,
    *, is_yukawa: bool, has_chg: bool, has_dip: bool, pg: int,
) -> None:
    """Shared tile body for 3D Laplace/Yukawa direct and List-1 P2P."""
    for d in src_den.dom:
        acc, bufs = scratch((Fin[10], Fin[_W]), dtype=_T), _alloc_1d(9)
        _zero_acc(acc, 10)
        def _step(
            tb: Any, j: Any, d_i: Any = d, ac: Any = acc, bf: Any = bufs
        ) -> None:
            xj, yj, zj = (
                let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j)),
                let(_src_at(sz, tb, j)),
            )
            qj = let(_src_at(src_den, tb, j, d_i, 0)) if has_chg else 0.0
            dp = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_dip else 0.0
                for c in (1, 2, 3)
            ]
            for i in Fin.loop(_W):
                _emit_3d_real_pair(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj),
                    qj, dp[0], dp[1], dp[2], kappa, bf, ac, i,
                    is_yukawa=is_yukawa, has_chg=has_chg, has_dip=has_dip, pg=pg,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _store_scaled(acc, out, d, ta, 10, scale)


def _run_3d_helm_tile(
    ta: Any, tx: Any, ty: Any, tz: Any, sx: Any, sy: Any, sz: Any,
    den_r: Any, den_i: Any, nbr_tile: Any, kr: Any, ki: Any, scale: Any,
    out_r: Any, out_i: Any,
    *, has_chg: bool, has_dip: bool, pg: int, is_real_k: bool,
) -> None:
    """Shared tile body for 3D Helmholtz direct and List-1 P2P."""
    for d in den_r.dom:
        ar, ai = (scratch((Fin[10], Fin[_W]), dtype=_T) for _ in range(2))
        bufs = _alloc_1d(11)
        _zero_acc(ar, 10)
        _zero_acc(ai, 10)
        def _step(
            tb: Any, j: Any, d_i: Any = d,
            ar_i: Any = ar, ai_i: Any = ai, bf: Any = bufs,
        ) -> None:
            xj, yj, zj = (
                let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j)),
                let(_src_at(sz, tb, j)),
            )
            qs = [
                (
                    let(_src_at(den_r, tb, j, d_i, c)),
                    let(_src_at(den_i, tb, j, d_i, c)),
                ) if (has_chg if c == 0 else has_dip) else (0.0, 0.0)
                for c in range(4)
            ]
            for i in Fin.loop(_W):
                _emit_3d_helm_pair(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj),
                    qs, kr, ki, bf, ar_i, ai_i, i,
                    has_chg=has_chg, has_dip=has_dip, pg=pg, is_real_k=is_real_k,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _store_scaled(ar, out_r, d, ta, 10, scale)
        _store_scaled(ai, out_i, d, ta, 10, scale)


def _run_stokes3d_tile(
    ta: Any, tx: Any, ty: Any, tz: Any, sx: Any, sy: Any, sz: Any, src_den: Any,
    nbr_tile: Any, c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, out: Any,
    *, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Shared tile body for 3D Stokes direct and List-1 P2P."""
    for d in src_den.dom:
        acc, bufs = scratch((Fin[13], Fin[_W]), dtype=_T), _alloc_1d(7)
        _zero_acc(acc, 13)
        def _step(
            tb: Any, j: Any, d_i: Any = d, ac: Any = acc, bf: Any = bufs
        ) -> None:
            xj, yj, zj = (
                let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j)),
                let(_src_at(sz, tb, j)),
            )
            fs = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_f else 0.0
                for c in range(3)
            ]
            ss = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_s else 0.0
                for c in range(3, 9)
            ]
            mdn = (
                let(ss[0] * ss[3] + ss[1] * ss[4] + ss[2] * ss[5])
                if has_s else 0.0
            )
            for i in Fin.loop(_W):
                _emit_stokes3d_pair(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj),
                    fs, ss, mdn, c_f, c_fp, c_s, c_sp, bf, ac, i,
                    has_f=has_f, has_s=has_s, pg=pg, want_p=want_p,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _store_scaled(acc, out, d, ta, 13)


def _run_maxwell3d_tile(
    ta: Any, tx: Any, ty: Any, tz: Any, sx: Any, sy: Any, sz: Any,
    den_r: Any, den_i: Any, nbr_tile: Any, kr: Any, ki: Any, ikr: Any, iki: Any,
    k2r: Any, k2i: Any, scale: Any, out_r: Any, out_i: Any,
    *, mode: int, is_static: bool, is_real_k: bool,
) -> None:
    """Shared tile body for 3D Maxwell direct and List-1 P2P."""
    for d in den_r.dom:
        ar, ai = (scratch((Fin[7], Fin[_W]), dtype=_T) for _ in range(2))
        bufs = _alloc_1d(11)
        _zero_acc(ar, 7)
        _zero_acc(ai, 7)
        def _step(
            tb: Any, j: Any, d_i: Any = d,
            ar_i: Any = ar, ai_i: Any = ai, bf: Any = bufs,
        ) -> None:
            xj, yj, zj = (
                let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j)),
                let(_src_at(sz, tb, j)),
            )
            vs = [
                (
                    let(_src_at(den_r, tb, j, d_i, c)),
                    let(_src_at(den_i, tb, j, d_i, c)),
                )
                for c in range(7)
            ]
            qmr = let(_src_at(den_r, tb, j, d_i, 7)) if mode == 0 else 0.0
            qmi = let(_src_at(den_i, tb, j, d_i, 7)) if mode == 0 else 0.0
            for i in Fin.loop(_W):
                _emit_maxwell3d_pair(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj), let(tz[ta, i] - zj),
                    vs, qmr, qmi, kr, ki, ikr, iki, k2r, k2i, scale, bf,
                    ar_i, ai_i, i,
                    mode=mode, is_static=is_static, is_real_k=is_real_k,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _store_scaled(ar, out_r, d, ta, 7)
        _store_scaled(ai, out_i, d, ta, 7)


@kernel
def direct_3d_real_pg3_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._As1, sy: _d._As1, sz: _d._As1,
    src_den: _d._Ad4, kappa: _T, scale: _T, out: _d._Ao10, *,
    is_yukawa: Const[bool] = False, has_chg: Const[bool] = True,
    has_dip: Const[bool] = False, pg: Const[int] = 3,
):
    """SIMD-tiled 3D Laplace/Yukawa direct P2P with packed ``(q, dx, dy, dz)``."""
    for ta in tx.dom:
        _run_3d_real_tile(
            ta, tx, ty, tz, sx, sy, sz, src_den, None, kappa, scale, out,
            is_yukawa=bool(is_yukawa), has_chg=bool(has_chg),
            has_dip=bool(has_dip), pg=int(pg),
        )


@kernel
def list1_p2p_3d_real_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._Ast, sy: _d._Ast, sz: _d._Ast,
    src_den: _d._At4, nbr_tile: _d._Anbr, kappa: _T, scale: _T, out: _d._Ao10, *,
    is_yukawa: Const[bool] = False, has_chg: Const[bool] = True,
    has_dip: Const[bool] = False, pg: Const[int] = 3,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Laplace and Yukawa with Hessian."""
    for ta in nbr_tile.dom:
        _run_3d_real_tile(
            ta, tx, ty, tz, sx, sy, sz, src_den, nbr_tile, kappa, scale, out,
            is_yukawa=bool(is_yukawa), has_chg=bool(has_chg),
            has_dip=bool(has_dip), pg=int(pg),
        )


@kernel
def direct_3d_helm_pg3_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._As1, sy: _d._As1, sz: _d._As1,
    den_r: _d._Ad4, den_i: _d._Ad4, kr: _T, ki: _T, scale: _T,
    out_r: _d._Ao10, out_i: _d._Ao10, *,
    has_chg: Const[bool] = True, has_dip: Const[bool] = False,
    pg: Const[int] = 3, is_real_k: Const[bool] = True,
):
    """SIMD-tiled 3D Helmholtz direct P2P with packed complex ``(q, dx..dz)``."""
    for ta in tx.dom:
        _run_3d_helm_tile(
            ta, tx, ty, tz, sx, sy, sz, den_r, den_i, None, kr, ki, scale,
            out_r, out_i, has_chg=bool(has_chg), has_dip=bool(has_dip),
            pg=int(pg), is_real_k=bool(is_real_k),
        )


@kernel
def list1_p2p_3d_helm_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._Ast, sy: _d._Ast, sz: _d._Ast,
    den_r: _d._At4, den_i: _d._At4, nbr_tile: _d._Anbr, kr: _T, ki: _T, scale: _T,
    out_r: _d._Ao10, out_i: _d._Ao10, *,
    has_chg: Const[bool] = True, has_dip: Const[bool] = False,
    pg: Const[int] = 3, is_real_k: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Helmholtz with Hessian."""
    for ta in nbr_tile.dom:
        _run_3d_helm_tile(
            ta, tx, ty, tz, sx, sy, sz, den_r, den_i, nbr_tile, kr, ki, scale,
            out_r, out_i, has_chg=bool(has_chg), has_dip=bool(has_dip),
            pg=int(pg), is_real_k=bool(is_real_k),
        )


@kernel
def direct_stokes3d_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._As1, sy: _d._As1, sz: _d._As1,
    src_den: _d._Ad9, c_f: _T, c_fp: _T, c_s: _T, c_sp: _T, out: _d._Ao13, *,
    has_f: Const[bool] = True, has_s: Const[bool] = True,
    pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """SIMD-tiled 3D Stokes direct P2P with packed ``(f, m, n)`` densities."""
    for ta in tx.dom:
        _run_stokes3d_tile(
            ta, tx, ty, tz, sx, sy, sz, src_den, None, c_f, c_fp, c_s, c_sp, out,
            has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p),
        )


@kernel
def list1_p2p_stokes3d_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._Ast, sy: _d._Ast, sz: _d._Ast,
    src_den: _d._At9, nbr_tile: _d._Anbr, c_f: _T, c_fp: _T, c_s: _T, c_sp: _T,
    out: _d._Ao13, *,
    has_f: Const[bool] = True, has_s: Const[bool] = True,
    pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Stokes (Stokeslet + Stresslet)."""
    for ta in nbr_tile.dom:
        _run_stokes3d_tile(
            ta, tx, ty, tz, sx, sy, sz, src_den, nbr_tile, c_f, c_fp, c_s, c_sp, out,
            has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p),
        )


@kernel
def direct_maxwell3d_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._As1, sy: _d._As1, sz: _d._As1,
    den_r: _d._Ad8, den_i: _d._Ad8, kr: _T, ki: _T, scale: _T,
    out_r: _d._Ao7, out_i: _d._Ao7, *,
    mode: Const[int] = 0, is_static: Const[bool] = False,
    is_real_k: Const[bool] = True,
):
    """SIMD-tiled 3D Maxwell direct P2P with packed ``(J, M, Qe, Qm)``."""
    ikr, iki = let(-ki), kr
    k2r, k2i = _cm_let(kr, ki, kr, ki)
    for ta in tx.dom:
        _run_maxwell3d_tile(
            ta, tx, ty, tz, sx, sy, sz, den_r, den_i, None, kr, ki, ikr, iki,
            k2r, k2i, scale, out_r, out_i,
            mode=int(mode), is_static=bool(is_static), is_real_k=bool(is_real_k),
        )


@kernel
def list1_p2p_maxwell3d_kernel(
    tx: _d._Att, ty: _d._Att, tz: _d._Att, sx: _d._Ast, sy: _d._Ast, sz: _d._Ast,
    den_r: _d._At8, den_i: _d._At8, nbr_tile: _d._Anbr, kr: _T, ki: _T, scale: _T,
    out_r: _d._Ao7, out_i: _d._Ao7, *,
    mode: Const[int] = 0, is_static: Const[bool] = False,
    is_real_k: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 3D Maxwell."""
    ikr, iki = let(-ki), kr
    k2r, k2i = _cm_let(kr, ki, kr, ki)
    for ta in nbr_tile.dom:
        _run_maxwell3d_tile(
            ta, tx, ty, tz, sx, sy, sz, den_r, den_i, nbr_tile, kr, ki, ikr, iki,
            k2r, k2i, scale, out_r, out_i,
            mode=int(mode), is_static=bool(is_static), is_real_k=bool(is_real_k),
        )
