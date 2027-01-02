# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified 2D P2P Loopty kernels (Laplace, Stokes, Scalar & Goursat Biharmonic)."""

from __future__ import annotations

from typing import Any

from loopty import Const, Fin, kernel, let, scratch
from loopty.math import log, sqrt, where

from volumential.fmm._classical_kernels import _dims as _d


_W, _T = _d._W, _d._T_cl
_HESS2 = ((3, 0, 0), (4, 0, 1), (5, 1, 1))
_HESS3 = ((4, 0, 0), (5, 0, 1), (6, 0, 2), (7, 1, 1), (8, 1, 2), (9, 2, 2))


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


def _emit_scalar_real_accum(
    dv_l: tuple[Any, ...], qj: Any, pv_l: tuple[Any, ...],
    a0: Any, a1: Any, a2: Any, a3: Any, acc: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int,
    a1_dip: Any = None, diag_mask: Any = None,
) -> None:
    """Accumulate real charge+dipole pot/grad/hess from radial ``(a0..a3)``."""
    a1d = a1 if a1_dip is None else a1_dip
    al = (
        let(sum(p * d for p, d in zip(pv_l, dv_l, strict=True)))
        if has_dip else 0.0
    )
    acc[0, lane] += (qj * a0 if has_chg else 0.0) - (a1d * al if has_dip else 0.0)
    if pg >= 2:
        qa1 = let(qj * a1) if has_chg else 0.0
        a2al = let(a2 * al) if has_dip else 0.0
        for idx, (dv, pv) in enumerate(zip(dv_l, pv_l, strict=True), 1):
            acc[idx, lane] += (qa1 * dv if has_chg else 0.0) - (
                a1d * pv + a2al * dv if has_dip else 0.0
            )
            if has_dip and diag_mask is not None:
                acc[idx, lane] += (1.0 - diag_mask) * pv
    if pg == 3:
        qa1 = let(qj * a1) if has_chg else 0.0
        qa2 = let(qj * a2) if has_chg else 0.0
        a3al = let(a3 * al) if has_dip else 0.0
        for idx, a, b in (_HESS2 if len(dv_l) == 2 else _HESS3):
            da, db, pa, pb = dv_l[a], dv_l[b], pv_l[a], pv_l[b]
            ct = (qa1 + qa2 * da * db) if a == b else (qa2 * da * db)
            dc = (al + 2.0 * pa * da) if a == b else (pa * db + pb * da)
            acc[idx, lane] += (ct if has_chg else 0.0) - (
                a2 * dc + a3al * da * db if has_dip else 0.0
            )


def _emit_2d_laplace_pair(
    dx: Any, dy: Any, qj: Any, px: Any, py: Any, acc: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int,
) -> None:
    """Accumulate one 2D Laplace pair into ``acc[0..5, lane]``."""
    r2 = let(dx * dx + dy * dy)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    ir2 = let(mask / sr2)
    _emit_scalar_real_accum(
        (dx, dy), qj, (px, py), let(0.5 * mask * log(sr2)), ir2,
        let(-2.0 * ir2 * ir2), let(8.0 * ir2 * ir2 * ir2), acc, lane,
        has_chg=has_chg, has_dip=has_dip, pg=pg,
    )


def _emit_bh2d_scalar_pair(
    dx: Any, dy: Any, qj: Any, px: Any, py: Any, acc: Any, lane: Any,
    *, has_chg: bool, has_dip: bool, pg: int, include_dip_lin: bool,
) -> None:
    """Accumulate one 2D scalar biharmonic pair into ``acc[0..5, lane]``."""
    r2 = let(dx * dx + dy * dy)
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    lr, ir2 = let(0.5 * mask * log(sr2)), let(mask / sr2)
    a1 = let(mask * (2.0 * lr + 1.0))
    a1d = a1 if include_dip_lin else let(mask * (2.0 * lr))
    _emit_scalar_real_accum(
        (dx, dy), qj, (px, py), r2 * lr, a1, let(2.0 * ir2),
        let(-4.0 * ir2 * ir2), acc, lane, has_chg=has_chg, has_dip=has_dip,
        pg=pg, a1_dip=a1d, diag_mask=None if include_dip_lin else mask,
    )


def _emit_stokes_pair(
    rv_in: tuple[Any, ...], fs: list[Any], ss: list[Any], mdn: Any,
    c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, bufs: tuple[Any, ...],
    acc: Any, lane: Any, *, dim: int, has_f: bool, has_s: bool,
    pg: int, want_p: bool,
) -> None:
    """Dim-generic 2D/3D Stokeslet + Stresslet pair accumulator."""
    for a in range(dim):
        bufs[a][lane] = rv_in[a]
    rv_l = tuple(bufs[a][lane] for a in range(dim))
    r2 = let(sum(r * r for r in rv_l))
    mask, sr2 = let(where(r2 > 0.0, 1.0, 0.0)), let(where(r2 > 0.0, r2, 1.0))
    if dim == 2:
        bufs[2][lane] = mask / sr2
        bufs[3][lane] = bufs[2][lane] * bufs[2][lane]
        bufs[4][lane] = bufs[3][lane] * bufs[2][lane]
        pf, ps, pg_p = bufs[2][lane], bufs[3][lane], bufs[4][lane]
        lr = let(0.5 * mask * log(sr2)) if has_f else 0.0
        iso_fac = -lr
    else:
        bufs[3][lane] = mask / sqrt(sr2)
        ir = bufs[3][lane]
        ir2 = let(ir * ir)
        bufs[4][lane] = ir2 * ir
        bufs[5][lane] = bufs[4][lane] * ir2
        bufs[6][lane] = bufs[5][lane] * ir2
        pf, ps, pg_p, iso_fac = bufs[4][lane], bufs[5][lane], bufs[6][lane], ir
    rd = let(sum(rv_l[a] * fs[a] for a in range(dim))) if has_f else 0.0
    rdf = let(rd * pf) if has_f else 0.0
    rm = let(sum(rv_l[a] * ss[a] for a in range(dim))) if has_s else 0.0
    rn = let(sum(rv_l[a] * ss[dim + a] for a in range(dim))) if has_s else 0.0
    ab = let(rm * rn) if has_s else 0.0
    abs_p = let(ab * ps) if has_s else 0.0
    for a in range(dim):
        acc[a, lane] += (
            c_f * (fs[a] * iso_fac + rdf * rv_l[a]) if has_f else 0.0
        ) + (c_s * abs_p * rv_l[a] if has_s else 0.0)
    if want_p:
        p_t = (mdn * pf - 2.0 * abs_p) if dim == 2 else (-mdn * pf + 3.0 * abs_p)
        acc[dim, lane] += (c_fp * rdf if has_f else 0.0) + (
            c_sp * p_t if has_s else 0.0
        )
    if pg == 2:
        tf = let((-float(dim) * rd) * ps) if has_f else 0.0
        w_l = (
            tuple(let(ss[a] * rn + ss[dim + a] * rm) for a in range(dim))
            if has_s else (0.0,) * dim
        )
        ts = let((-float(dim + 2) * ab) * pg_p) if has_s else 0.0
        for a in range(dim):
            for b in range(dim):
                ra, rb = rv_l[a], rv_l[b]
                ft = (
                    (rdf + tf * ra * ra) if a == b
                    else ((-fs[b] * ra + fs[a] * rb) * pf + tf * ra * rb)
                )
                st = (
                    ((w_l[a] * ra + ab) * ps + ts * ra * ra) if a == b
                    else (w_l[a] * rb * ps + ts * ra * rb)
                )
                acc[dim + 1 + dim * a + b, lane] += (
                    c_f * ft if has_f else 0.0
                ) + (c_s * st if has_s else 0.0)


def _run_stokes_tile(
    ta: Any, t_cs: tuple[Any, ...], s_cs: tuple[Any, ...], src_den: Any,
    nbr_tile: Any, c_f: Any, c_fp: Any, c_s: Any, c_sp: Any, out: Any,
    *, dim: int, has_f: bool, has_s: bool, pg: int, want_p: bool,
) -> None:
    """Dim-generic tile body for 2D/3D Stokes direct and List-1 P2P."""
    n_out, n_buf = (7, 5) if dim == 2 else (13, 7)
    for d in src_den.dom:
        acc, bufs = scratch((Fin[n_out], Fin[_W]), dtype=_T), _alloc_1d(n_buf)
        _zero_acc(acc, n_out)

        def _step(
            tb: Any, j: Any, d_i: Any = d, ac: Any = acc, bf: Any = bufs
        ) -> None:
            sv = tuple(let(_src_at(sc, tb, j)) for sc in s_cs)
            fs = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_f else 0.0
                for c in range(dim)
            ]
            ss = [
                let(_src_at(src_den, tb, j, d_i, c)) if has_s else 0.0
                for c in range(dim, 3 * dim)
            ]
            mdn = (
                let(sum(ss[a] * ss[dim + a] for a in range(dim)))
                if has_s else 0.0
            )
            for i in Fin.loop(_W):
                rv = tuple(let(t_cs[a][ta, i] - sv[a]) for a in range(dim))
                _emit_stokes_pair(
                    rv, fs, ss, mdn, c_f, c_fp, c_s, c_sp, bf, ac, i,
                    dim=dim, has_f=has_f, has_s=has_s, pg=pg, want_p=want_p,
                )

        _emit_src_iter(nbr_tile, ta, s_cs[0], _step)
        _store_scaled(acc, out, d, ta, n_out)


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
        _run_stokes_tile(
            ta, (tx, ty), (sx, sy), src_den, None, c_f, c_fp, c_s, c_sp, out,
            dim=2, has_f=bool(has_f), has_s=bool(has_s), pg=int(pg),
            want_p=bool(want_p),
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
        _run_stokes_tile(
            ta, (tx, ty), (sx, sy), src_den, nbr_tile, c_f, c_fp, c_s, c_sp, out,
            dim=2, has_f=bool(has_f), has_s=bool(has_s), pg=int(pg),
            want_p=bool(want_p),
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
