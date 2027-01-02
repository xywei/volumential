# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified 2D P2P Loopty kernels (Laplace, Stokes, Scalar & Goursat Biharmonic)."""

from __future__ import annotations

from typing import Any

from loopty import Const, Fin, kernel, let, scratch
from loopty.math import log, where

from volumential.fmm._classical_kernels import _dims as _d


_W, _T = _d._W, _d._T_cl


def _cm(ar: Any, ai: Any, br: Any, bi: Any) -> tuple[Any, Any]:
    """Trace-time complex product ``(a_r + i a_i)(b_r + i b_i)``."""
    return ar * br - ai * bi, ar * bi + ai * br


def _cmc(ar: Any, ai: Any, br: Any, bi: Any) -> tuple[Any, Any]:
    """Trace-time complex product with conjugate ``(a_r + i a_i)(b_r - i b_i)``."""
    return ar * br + ai * bi, ai * br - ar * bi


def _cm_let(ar: Any, ai: Any, br: Any, bi: Any) -> tuple[Any, Any]:
    """Trace-time ``let``-bound complex product."""
    r, i = _cm(ar, ai, br, bi)
    return let(r), let(i)


def _alloc_1d(n: int) -> tuple[Any, ...]:
    """Allocate ``n`` independent ``(Fin[_W],)`` lane scratches (O(1) ISL)."""
    return tuple(scratch((Fin[_W],), dtype=_T) for _ in range(n))


def _zero_acc(acc: Any, n_c: int) -> None:
    """Zero a ``(Fin[n_c], Fin[_W])`` tile accumulator."""
    for c0 in Fin.loop(n_c):
        for i0 in Fin.loop(_W):
            acc[c0, i0] = 0.0


def _store_scaled(
    acc: Any, out: Any, d: Any, ta: Any, n_c: int, scale: Any = None
) -> None:
    """Accumulate ``acc[0..n_c, 0.._W]`` (optionally scaled) into ``out``."""
    for c1 in Fin.loop(n_c):
        for i1 in Fin.loop(_W):
            v = acc[c1, i1]
            out[d, c1, ta, i1] += v if scale is None else scale * v


def _emit_src_iter(nbr_tile: Any, ta: Any, sx: Any, body: Any) -> None:
    """Emit either direct source loop or ragged List-1 tile neighbor loop."""
    if nbr_tile is None:
        for j in sx.dom:
            body(None, j)
    else:
        for k in nbr_tile.dom[ta]:
            tb = let(nbr_tile[ta, k])
            for j in Fin.loop(_W):
                body(tb, j)


def _src_at(arr: Any, tb: Any, j: Any, d: Any = None, c: Any = None) -> Any:
    """Index a direct or tiled source coordinate / density array."""
    if d is None:
        return arr[j] if tb is None else arr[tb, j]
    return arr[d, c, j] if tb is None else arr[d, c, tb, j]


def _emit_2d_laplace_pair(
    dx: Any, dy: Any, qj: Any, px: Any, py: Any, acc: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int,
) -> None:
    """Accumulate one 2D Laplace pair into ``acc[0..5, lane]``."""
    r2 = let(dx * dx + dy * dy)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2 = let(mask / sr2)
    a0, a1 = let(0.5 * mask * log(sr2)), ir2
    a2, a3 = let(-2.0 * ir2 * ir2), let(8.0 * ir2 * ir2 * ir2)
    al = let(px * dx + py * dy) if has_dip else 0.0
    acc[0, lane] += (qj * a0 if has_chg else 0.0) - (a1 * al if has_dip else 0.0)
    if pg >= 2:
        c1 = qj * a1 if has_chg else 0.0
        for idx, dv, pv in ((1, dx, px), (2, dy, py)):
            acc[idx, lane] += (c1 * dv if has_chg else 0.0) - (
                a1 * pv + a2 * al * dv if has_dip else 0.0
            )
    if pg == 3:
        for idx, da, db, pa, pb, eq in (
            (3, dx, dx, px, px, True),
            (4, dx, dy, px, py, False),
            (5, dy, dy, py, py, True),
        ):
            dc = (al + 2.0 * pa * da) if eq else (pa * db + pb * da)
            ct = qj * ((a1 + a2 * da * db) if eq else (a2 * da * db))
            acc[idx, lane] += (ct if has_chg else 0.0) - (
                a2 * dc + a3 * al * da * db if has_dip else 0.0
            )


def _emit_stokes2d_pair(
    rx: Any, ry: Any, fxj: Any, fyj: Any, mxj: Any, myj: Any, nxj: Any, nyj: Any,
    c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, bufs: tuple[Any, ...], acc: Any,
    lane: Any, *, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Accumulate one 2D Stokeslet + Stresslet pair."""
    rx_b, ry_b, ir2_b, ir4_b, ir6_b = bufs
    rx_b[lane], ry_b[lane] = rx, ry
    rxv, ryv = rx_b[lane], ry_b[lane]
    r2 = let(rxv * rxv + ryv * ryv)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2_b[lane] = mask / sr2
    ir4_b[lane] = ir2_b[lane] * ir2_b[lane]
    ir6_b[lane] = ir4_b[lane] * ir2_b[lane]
    ir2, ir4, ir6 = ir2_b[lane], ir4_b[lane], ir6_b[lane]
    rd = let(rxv * fxj + ryv * fyj) if has_f else 0.0
    lr = let(0.5 * mask * log(sr2)) if has_f else 0.0
    rd2 = let(rd * ir2) if has_f else 0.0
    rm = let(rxv * mxj + ryv * myj) if has_s else 0.0
    rn = let(rxv * nxj + ryv * nyj) if has_s else 0.0
    ab = let(rm * rn) if has_s else 0.0
    ab4 = let(ab * ir4) if has_s else 0.0
    rv_l, fv_l = (rxv, ryv), (fxj, fyj)
    for a in range(2):
        acc[a, lane] += (
            c_f * (-fv_l[a] * lr + rd2 * rv_l[a]) if has_f else 0.0
        ) + (c_s * ab4 * rv_l[a] if has_s else 0.0)
    if want_p:
        mdn = let(mxj * nxj + myj * nyj) if has_s else 0.0
        sp = c_sp * (mdn * ir2 - 2.0 * ab4) if has_s else 0.0
        acc[2, lane] += (c_fp * rd2 if has_f else 0.0) + sp
    if pg == 2:
        t4 = let(-2.0 * rd * ir4) if has_f else 0.0
        w_l = (
            (let(mxj * rn + nxj * rm), let(myj * rn + nyj * rm))
            if has_s else (0.0, 0.0)
        )
        t6 = let(-4.0 * ab * ir6) if has_s else 0.0
        for a in range(2):
            for b in range(2):
                ra, rb = rv_l[a], rv_l[b]
                ft = (
                    (rd2 + t4 * ra * ra) if a == b
                    else ((-fv_l[b] * ra + fv_l[a] * rb) * ir2 + t4 * ra * rb)
                )
                st = (
                    ((w_l[a] * ra + ab) * ir4 + t6 * ra * ra)
                    if a == b else (w_l[a] * rb * ir4 + t6 * ra * rb)
                )
                acc[3 + 2 * a + b, lane] += (c_f * ft if has_f else 0.0) + (
                    c_s * st if has_s else 0.0
                )


def _emit_bh2d_scalar_pair(
    dx: Any, dy: Any, qj: Any, px: Any, py: Any, acc: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int, include_dip_lin: bool,
) -> None:
    """Accumulate one 2D scalar biharmonic pair into ``acc[0..5, lane]``."""
    r2 = let(dx * dx + dy * dy)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    lr, ir2 = let(0.5 * mask * log(sr2)), let(mask / sr2)
    a1, a2 = let(mask * (2.0 * lr + 1.0)), let(2.0 * ir2)
    if has_chg:
        acc[0, lane] += qj * r2 * lr
        if pg >= 2:
            acc[1, lane] += qj * a1 * dx
            acc[2, lane] += qj * a1 * dy
        if pg == 3:
            acc[3, lane] += qj * (a1 + a2 * dx * dx)
            acc[4, lane] += qj * (a2 * dx * dy)
            acc[5, lane] += qj * (a1 + a2 * dy * dy)
    if has_dip:
        a1d = let(mask * (2.0 * lr + (1.0 if include_dip_lin else 0.0)))
        al = let(px * dx + py * dy)
        acc[0, lane] -= a1d * al
        if pg >= 2:
            for idx, dv, pv in ((1, dx, px), (2, dy, py)):
                acc[idx, lane] -= a1d * pv + a2 * al * dv
                if not include_dip_lin:
                    acc[idx, lane] += (1.0 - mask) * pv
        if pg == 3:
            a3 = let(-4.0 * ir2 * ir2)
            for idx, da, db, pa, pb, eq in (
                (3, dx, dx, px, px, True),
                (4, dx, dy, px, py, False),
                (5, dy, dy, py, py, True),
            ):
                dc = (al + 2.0 * pa * da) if eq else (pa * db + pb * da)
                acc[idx, lane] -= a2 * dc + a3 * al * da * db


def _emit_bh2d_goursat_pair(
    dx: Any, dy: Any, vs: list[tuple[Any, Any]], bufs: tuple[Any, ...],
    ar: Any, ai: Any, lane: Any, *, pg: int,
) -> None:
    """Accumulate one 2D Goursat biharmonic pair."""
    dx_b, dy_b, z1r_b, z1i_b, z2r_b, z2i_b, z3r_b, z3i_b = bufs
    dx_b[lane], dy_b[lane] = dx, dy
    dxv, dyv = dx_b[lane], dy_b[lane]
    r2 = let(dxv * dxv + dyv * dyv)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2 = let(mask / sr2)
    z1r_b[lane], z1i_b[lane] = dxv * ir2, -dyv * ir2
    z1r, z1i = z1r_b[lane], z1i_b[lane]
    z2r_b[lane], z2i_b[lane] = _cm(z1r, z1i, z1r, z1i)
    z2r, z2i = z2r_b[lane], z2i_b[lane]
    z3r_b[lane], z3i_b[lane] = _cm(z2r, z2i, z1r, z1i)
    z3r, z3i = z3r_b[lane], z3i_b[lane]
    zb4r, zb4i = let(z2r * z2r - z2i * z2i), let(-2.0 * z2r * z2i)
    zz1r, zz1i = _cm_let(dxv, dyv, z1r, -z1i)
    zz2r, zz2i = _cm_let(dxv, dyv, z2r, -z2i)
    zz3r, zz3i = _cm_let(dxv, dyv, z3r, -z3i)
    zz4r, zz4i = _cm_let(dxv, dyv, zb4r, zb4i)
    tlr = let(mask * log(sr2))
    (a1r, a1i), (a2r, a2i), (b1r, b1i), (b2r, b2i), (b3r, b3i) = vs
    def _add(k: int, terms: tuple[tuple[Any, Any], ...]) -> None:
        ar[k, lane] += sum(t[0] for t in terms)
        ai[k, lane] += sum(t[1] for t in terms)
    _add(0, (
        (a1r * tlr, a1i * tlr), _cm(a2r, a2i, zz1r, zz1i), _cm(b1r, b1i, z1r, z1i),
        _cm(b2r, b2i, zz2r, zz2i), _cmc(b3r, b3i, z1r, z1i),
    ))
    if pg >= 2:
        t1, t2 = _cm(a1r, a1i, z1r, z1i), _cm(b1r, b1i, z2r, z2i)
        _add(1, (t1, (-t2[0], -t2[1])))
        _add(2, (_cmc(a2r, a2i, z1r, z1i), _cmc(b2r, b2i, z2r, z2i)))
        u1, u2 = _cm(a2r, a2i, zz2r, zz2i), _cm(b2r, b2i, zz3r, zz3i)
        u3 = _cmc(b3r, b3i, z2r, z2i)
        _add(3, (
            _cmc(a1r, a1i, z1r, z1i), (-u1[0], -u1[1]),
            (-2.0 * u2[0], -2.0 * u2[1]), (-u3[0], -u3[1]),
        ))
    if pg == 3:
        v1, v2 = _cm(a1r, a1i, z2r, z2i), _cm(b1r, b1i, z3r, z3i)
        _add(4, ((-v1[0], -v1[1]), (2.0 * v2[0], 2.0 * v2[1])))
        w1, w2 = _cmc(a2r, a2i, z2r, z2i), _cmc(b2r, b2i, z3r, z3i)
        _add(5, ((-w1[0], -w1[1]), (-2.0 * w2[0], -2.0 * w2[1])))
        q0, q1 = _cmc(a1r, a1i, z2r, z2i), _cm(a2r, a2i, zz3r, zz3i)
        q2, q3 = _cm(b2r, b2i, zz4r, zz4i), _cmc(b3r, b3i, z3r, z3i)
        _add(6, (
            (-q0[0], -q0[1]), (2.0 * q1[0], 2.0 * q1[1]),
            (6.0 * q2[0], 6.0 * q2[1]), (2.0 * q3[0], 2.0 * q3[1]),
        ))


def _emit_bh2d_goursat_store(
    ar: Any, ai: Any, out_r: Any, out_i: Any, d: Any, ta: Any, *, pg: int
) -> None:
    """Convert Goursat ``(zz, zzb, zbzb)`` accumulators and store into outputs."""
    for i1 in Fin.loop(_W):
        out_r[d, 0, ta, i1] += ar[0, i1]
        out_i[d, 0, ta, i1] += ai[0, i1]
        if pg >= 2:
            for c_g in Fin.loop(3):
                out_r[d, 1 + c_g, ta, i1] += ar[1 + c_g, i1]
                out_i[d, 1 + c_g, ta, i1] += ai[1 + c_g, i1]
        if pg == 3:
            out_r[d, 4, ta, i1] += ar[4, i1] + 2.0 * ar[5, i1] + ar[6, i1]
            out_i[d, 4, ta, i1] += ai[4, i1] + 2.0 * ai[5, i1] + ai[6, i1]
            out_r[d, 5, ta, i1] += -(ai[4, i1] - ai[6, i1])
            out_i[d, 5, ta, i1] += ar[4, i1] - ar[6, i1]
            out_r[d, 6, ta, i1] += -ar[4, i1] + 2.0 * ar[5, i1] - ar[6, i1]
            out_i[d, 6, ta, i1] += -ai[4, i1] + 2.0 * ai[5, i1] - ai[6, i1]


def _run_2d_scalar_tile(
    ta: Any, tx: Any, ty: Any, sx: Any, sy: Any, src_den: Any, nbr_tile: Any,
    scale: Any, out: Any, pair_fn: Any,
    *, has_chg: bool, has_dip: bool, pg: int, extra_kw: dict[str, Any],
) -> None:
    """Shared tile body for 2D Laplace and scalar biharmonic direct/List-1."""
    for d in src_den.dom:
        acc = scratch((Fin[6], Fin[_W]), dtype=_T)
        _zero_acc(acc, 6)
        def _step(tb: Any, j: Any, d_i: Any = d, acc_i: Any = acc) -> None:
            xj, yj = let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j))
            qj = let(_src_at(src_den, tb, j, d_i, 0)) if has_chg else 0.0
            px = let(_src_at(src_den, tb, j, d_i, 1)) if has_dip else 0.0
            py = let(_src_at(src_den, tb, j, d_i, 2)) if has_dip else 0.0
            for i in Fin.loop(_W):
                pair_fn(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj), qj, px, py,
                    acc_i, i, has_chg=has_chg, has_dip=has_dip, pg=pg, **extra_kw,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _store_scaled(acc, out, d, ta, 6, scale)


def _run_stokes2d_tile(
    ta: Any, tx: Any, ty: Any, sx: Any, sy: Any, src_den: Any, nbr_tile: Any,
    c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, out: Any,
    *, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Shared tile body for 2D Stokes direct and List-1 P2P."""
    for d in src_den.dom:
        acc, bufs = scratch((Fin[7], Fin[_W]), dtype=_T), _alloc_1d(5)
        _zero_acc(acc, 7)
        def _step(
            tb: Any, j: Any, d_i: Any = d, acc_i: Any = acc, bf: Any = bufs
        ) -> None:
            xj, yj = let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j))
            fs = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_f else 0.0
                for c in (0, 1)
            ]
            ss = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_s else 0.0
                for c in range(2, 6)
            ]
            for i in Fin.loop(_W):
                _emit_stokes2d_pair(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj),
                    fs[0], fs[1], ss[0], ss[1], ss[2], ss[3], c_f, c_fp, c_s, c_sp,
                    bf, acc_i, i, has_f=has_f, has_s=has_s, pg=pg, want_p=want_p,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _store_scaled(acc, out, d, ta, 7)


def _run_goursat_tile(
    ta: Any, tx: Any, ty: Any, sx: Any, sy: Any, den_r: Any, den_i: Any,
    nbr_tile: Any, out_r: Any, out_i: Any, *, pg: int,
) -> None:
    """Shared tile body for 2D Goursat biharmonic direct and List-1 P2P."""
    for d in den_r.dom:
        ar, ai = (scratch((Fin[7], Fin[_W]), dtype=_T) for _ in range(2))
        bufs = _alloc_1d(8)
        _zero_acc(ar, 7)
        _zero_acc(ai, 7)
        def _step(
            tb: Any, j: Any, d_i: Any = d,
            ar_i: Any = ar, ai_i: Any = ai, bf: Any = bufs,
        ) -> None:
            xj, yj = let(_src_at(sx, tb, j)), let(_src_at(sy, tb, j))
            vs = [
                (
                    let(_src_at(den_r, tb, j, d_i, c)),
                    let(_src_at(den_i, tb, j, d_i, c)),
                )
                for c in range(5)
            ]
            for i in Fin.loop(_W):
                _emit_bh2d_goursat_pair(
                    let(tx[ta, i] - xj), let(ty[ta, i] - yj), vs,
                    bf, ar_i, ai_i, i, pg=pg,
                )
        _emit_src_iter(nbr_tile, ta, sx, _step)
        _emit_bh2d_goursat_store(ar, ai, out_r, out_i, d, ta, pg=pg)


@kernel
def direct_2d_laplace_pg3_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._As1, sy: _d._As1, src_den: _d._Ad3,
    scale: _T, out: _d._Ao6, *,
    has_chg: Const[bool] = True, has_dip: Const[bool] = True, pg: Const[int] = 3,
):
    """SIMD-tiled 2D Laplace direct P2P with packed ``(q, dpx, dpy)``."""
    for ta in tx.dom:
        _run_2d_scalar_tile(
            ta, tx, ty, sx, sy, src_den, None, scale, out, _emit_2d_laplace_pair,
            has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg), extra_kw={},
        )


@kernel
def list1_p2p_2d_laplace_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._Ast, sy: _d._Ast, src_den: _d._At3,
    nbr_tile: _d._Anbr, scale: _T, out: _d._Ao6, *,
    has_chg: Const[bool] = True, has_dip: Const[bool] = True, pg: Const[int] = 3,
):
    """Ragged SIMD-tiled List-1 P2P for 2D Laplace with Hessian."""
    for ta in nbr_tile.dom:
        _run_2d_scalar_tile(
            ta, tx, ty, sx, sy, src_den, nbr_tile, scale, out, _emit_2d_laplace_pair,
            has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg), extra_kw={},
        )


@kernel
def direct_stokes2d_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._As1, sy: _d._As1, src_den: _d._Ad6,
    c_f: _T, c_fp: _T, c_s: _T, c_sp: _T, out: _d._Ao7, *,
    has_f: Const[bool] = True, has_s: Const[bool] = True,
    pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """SIMD-tiled 2D Stokes direct P2P with packed ``(f, m, n)`` densities."""
    for ta in tx.dom:
        _run_stokes2d_tile(
            ta, tx, ty, sx, sy, src_den, None, c_f, c_fp, c_s, c_sp, out,
            has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p),
        )


@kernel
def list1_p2p_stokes2d_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._Ast, sy: _d._Ast, src_den: _d._At6,
    nbr_tile: _d._Anbr, c_f: _T, c_fp: _T, c_s: _T, c_sp: _T, out: _d._Ao7, *,
    has_f: Const[bool] = True, has_s: Const[bool] = True,
    pg: Const[int] = 2, want_p: Const[bool] = True,
):
    """Ragged SIMD-tiled List-1 P2P for 2D Stokes (Stokeslet + Stresslet)."""
    for ta in nbr_tile.dom:
        _run_stokes2d_tile(
            ta, tx, ty, sx, sy, src_den, nbr_tile, c_f, c_fp, c_s, c_sp, out,
            has_f=bool(has_f), has_s=bool(has_s), pg=int(pg), want_p=bool(want_p),
        )


@kernel
def direct_bh2d_scalar_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._As1, sy: _d._As1, src_den: _d._Ad3,
    scale: _T, out: _d._Ao6, *,
    has_chg: Const[bool] = True, has_dip: Const[bool] = True,
    pg: Const[int] = 3, include_dip_lin: Const[bool] = True,
):
    """SIMD-tiled 2D scalar biharmonic direct P2P (``r^2 log r`` + dipoles)."""
    for ta in tx.dom:
        _run_2d_scalar_tile(
            ta, tx, ty, sx, sy, src_den, None, scale, out, _emit_bh2d_scalar_pair,
            has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg),
            extra_kw={"include_dip_lin": bool(include_dip_lin)},
        )


@kernel
def list1_p2p_bh2d_scalar_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._Ast, sy: _d._Ast, src_den: _d._At3,
    nbr_tile: _d._Anbr, scale: _T, out: _d._Ao6, *,
    has_chg: Const[bool] = True, has_dip: Const[bool] = True,
    pg: Const[int] = 3, include_dip_lin: Const[bool] = False,
):
    """Ragged SIMD-tiled List-1 P2P for 2D scalar biharmonic."""
    for ta in nbr_tile.dom:
        _run_2d_scalar_tile(
            ta, tx, ty, sx, sy, src_den, nbr_tile, scale, out,
            _emit_bh2d_scalar_pair, has_chg=bool(has_chg), has_dip=bool(has_dip),
            pg=int(pg), extra_kw={"include_dip_lin": bool(include_dip_lin)},
        )


@kernel
def direct_bh2d_goursat_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._As1, sy: _d._As1,
    den_r: _d._Ad5, den_i: _d._Ad5, out_r: _d._Ao7, out_i: _d._Ao7,
    *, pg: Const[int] = 3,
):
    """SIMD-tiled 2D Goursat biharmonic direct P2P with packed ``(c1..d3)``."""
    for ta in tx.dom:
        _run_goursat_tile(
            ta, tx, ty, sx, sy, den_r, den_i, None, out_r, out_i, pg=int(pg)
        )


@kernel
def list1_p2p_bh2d_goursat_kernel(
    tx: _d._Att, ty: _d._Att, sx: _d._Ast, sy: _d._Ast,
    den_r: _d._At5, den_i: _d._At5, nbr_tile: _d._Anbr,
    out_r: _d._Ao7, out_i: _d._Ao7, *, pg: Const[int] = 3,
):
    """Ragged SIMD-tiled List-1 P2P for 2D Goursat biharmonic (``bhfmm2d``)."""
    for ta in nbr_tile.dom:
        _run_goursat_tile(
            ta, tx, ty, sx, sy, den_r, den_i, nbr_tile, out_r, out_i, pg=int(pg)
        )
