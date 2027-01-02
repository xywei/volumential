# SPDX-License-Identifier: MIT
"""Unified 1D root-finders, composite-sinh, Duffy, and 3D cut-cell quadrature."""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy import arange, array, asarray, concatenate as cat, empty, full, hypot
from numpy.linalg import norm

from . import basis as _cb
from .closest_point import _closest_point_on_surface
from .domains import SmoothDomain3D


mx, mn, nonzero, nsum, vstack, where = (
    np.maximum, np.minimum, np.nonzero, np.sum, np.vstack, np.where
)


_UNIT_5_UF, _UNIT_5_VF = _cb._UNIT_5_UF, _cb._UNIT_5_VF

def _assemble_3d_points(axis: int, const_val: Any, u: np.ndarray, v: np.ndarray):
    oth = [d for d in range(3) if d != axis]
    pts = empty((len(u), 3), float)
    pts[:, axis], pts[:, oth[0]], pts[:, oth[1]] = const_val, u, v
    return pts

def _solve_1d_root_indexed(f_idx, df_idx, lo, hi, *, tol=1e-15, max_iter=60):
    a, b = lo.astype(float, copy=True), hi.astype(float, copy=True)
    if not (n := len(a)):
        return a
    fa, fb = f_idx(arange(n), a), f_idx(arange(n), b)
    fs = mx(mx(np.abs(fa), np.abs(fb)), 1e-300)
    xs = mx(mx(np.abs(b - a), np.abs(a) + np.abs(b)), 1e-300)
    sec = df_idx is None
    ft = (tol if sec else max(tol, 8e-15)) * fs
    xt = (tol if sec else max(tol, 4e-15)) * xs
    if sec:
        dt, faw, fbw, lsa = 1e-30 * fs, fa.copy(), fb.copy(), np.zeros(n, np.int8)
        x, fbb = where(np.abs(fa) <= np.abs(fb), a, b), mn(np.abs(fa), np.abs(fb))
        act = ((b - a) > xt) & (fbb > ft)
    else:
        sft = 1e-11 * fs
        x = where(np.abs(fa) <= ft, a, where(np.abs(fb) <= ft, b, 0.5 * (a + b)))
        act = (np.abs(fa) > ft) & (np.abs(fb) > ft) & ((b - a) > xt)
    for it in range(max_iter):
        if not np.any(act):
            break
        idx = nonzero(act)[0]
        aa, ba = a[idx], b[idx]
        if sec:
            sp, mid = ba - aa, 0.5 * (aa + ba)
            if it % 6 == 5:
                xa = mid
            else:
                den = fbw[idx] - faw[idx]
                gd = np.abs(den) > dt[idx]
                xc = where(gd, aa - faw[idx] * sp / where(gd, den, 1), mid)
                xa = where((xc > aa + 0.02 * sp) & (xc < ba - 0.02 * sp), xc, mid)
            fx = f_idx(idx, xa)
            bet = (afx := np.abs(fx)) < fbb[idx]
            x[idx], fbb[idx] = where(bet, xa, x[idx]), where(bet, afx, fbb[idx])
            sa, ls = (fa[idx] > 0) == (fx > 0), lsa[idx]
            sb = ~sa
            a[idx], fa[idx] = where(sa, xa, aa), where(sa, fx, fa[idx])
            b[idx], fb[idx] = where(sb, xa, ba), where(sb, fx, fb[idx])
            faw[idx] = where(sa, fx, where(sb & (ls == 1), 0.5, 1) * faw[idx])
            fbw[idx] = where(sb, fx, where(sa & (ls == -1), 0.5, 1) * fbw[idx])
            lsa[idx] = where(sa, -1, 1)
            act[idx] = ((b[idx] - a[idx]) > xt[idx]) & (fbb[idx] > ft[idx])
            continue
        xa, faa = x[idx], fa[idx]
        fx = f_idx(idx, xa)
        conv = (np.abs(fx) <= ft[idx]) | ((ba - aa) <= xt[idx])
        if np.any(conv):
            ci, xc, fxc = idx[conv], xa[conv], fx[conv]
            dfx = df_idx(ci, xc)
            xp = where(ok := np.abs(dfx) > 0, xc - fxc / where(ok, dfx, 1), xc)
            x[ci], act[ci] = where((xp >= a[ci]) & (xp <= b[ci]), xp, xc), False
        if not np.any(rem := ~conv):
            break
        ri, xr, fxr, ar, br, far = (v[rem] for v in (idx, xa, fx, aa, ba, faa))
        sa = (far > 0) == (fxr > 0)
        ar, br, far = where(sa, xr, ar), where(~sa, xr, br), where(sa, fxr, far)
        a[ri], fa[ri], b[ri] = ar, far, br
        dfx = df_idx(ri, xr)
        dx = where(vn := np.abs(dfx) > 0, fxr / where(vn, dfx, 1.0), np.inf)
        xn = xr - dx
        sc = vn & (np.abs(dx) <= xt[ri]) & (np.abs(fxr) <= sft[ri])
        x[ri] = where(sc, np.clip(xn, ar, br),
                      where((xn > ar) & (xn < br), xn, 0.5 * (ar + br)))
        act[ri[sc]] = False
    return x

def _secant(f, lo, hi, tol=1e-14, max_iter=40):
    return _solve_1d_root_indexed(lambda _i, x: f(x), None, lo, hi,
                                  tol=tol, max_iter=max_iter)

def _roots_1d(f, df, a: float, b: float, n_scan: int = 12):
    xs = np.linspace(a, b, n_scan + 1)
    dfs, cands = df(xs), [float(xs[0])]
    if (ds := float(np.max(np.abs(dfs)))) > 0.0 and len(sc := nonzero(
        (dfs[:-1] * dfs[1:] < 0)
        & (mx(np.abs(dfs[:-1]), np.abs(dfs[1:])) > 1e-12 * ds)
    )[0]):
        cands.extend(map(float, _secant(df, xs[sc], xs[sc + 1], 1e-8, 16)))
    grid = array(sorted([*cands, *map(float, xs[1:])]), float)
    fg = f(grid)
    if not len(sc := nonzero(fg[:-1] * fg[1:] <= 0.0)[0]):
        return []
    rs = _solve_1d_root_indexed(lambda _i, x: f(x), lambda _i, x: df(x),
                                grid[sc], grid[sc + 1])
    return [float(r) for r in rs if a < r < b]

def _sinh_1d_split(
    a: float, b: float, c: float, sc: float, *,
    n_per: int = 10, sinh_div: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    gs, ws = _cb._cached_leggauss(n_per)
    t01, wt01, xs, wl = 0.5 * (gs + 1.0), 0.5 * ws, [], []
    for sgn, sp in ((-1.0, c - a), (1.0, b - c)):
        if sp <= 1e-15:
            continue
        um = math.asinh(sp / sc)
        ns = max(1, math.ceil(um / sinh_div))
        du = um / float(ns)
        u = (arange(ns, dtype=float)[:, None] * du + du * t01[None]).ravel()
        xs.append(c + sgn * sc * np.sinh(u))
        wl.append(sc * np.cosh(u) * np.tile(du * wt01, ns))
    return (cat(xs), cat(wl)) if xs else (np.zeros(0), np.zeros(0))

def _sinh_1d_bucketed(
    a_arr: np.ndarray, b_arr: np.ndarray, x_star: float, delta_arr: np.ndarray, *,
    n_per: int = 14, ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ei, ef = empty(0, np.int64), empty(0, float)
    if not len(a_arr):
        return ei, ef, ef
    spans = b_arr - a_arr
    d_out = mx(mx(a_arr - x_star, 0.0), x_star - b_arr)
    deff = mx(mx(delta_arr, 0.5 * d_out), 1e-12 * mx(spans, 1e-300))
    val = spans > 0.0
    pl, sm = val & (deff >= 0.9 * spans), val & (deff < 0.9 * spans)
    tgl, wgl = _cb._cached_leggauss(n_per)
    rp, xp, wp = [], [], []
    if np.any(pl):
        ip = nonzero(pl)[0]
        hs, md = 0.5 * spans[ip], 0.5 * (a_arr[ip] + b_arr[ip])
        rp.append(np.repeat(ip, n_per))
        xp.append((md[:, None] + hs[:, None] * tgl[None]).ravel())
        wp.append((hs[:, None] * wgl[None]).ravel())
    if np.any(sm):
        is_ = nonzero(sm)[0]
        as_, bs, ds_ = a_arr[is_], b_arr[is_], deff[is_]
        slo, shi = np.arcsinh((as_ - x_star) / ds_), np.arcsinh((bs - x_star) / ds_)
        st = (slo < -0.25) & (shi > 0.25)
        n1 = where(st, mx(1, np.ceil(-slo / ds_max).astype(int)), 0)
        n2 = mx(1, np.ceil(where(st, shi, shi - slo) / ds_max)).astype(int)
        tu, wh, z0 = 0.5 * (tgl + 1.0), 0.5 * wgl, np.zeros_like(slo)
        for m, cnts, lov, hiv in (
            (~st, n2, slo, shi), (st, n1, slo, z0), (st, n2, z0, shi)
        ):
            for ns in np.unique(cnts[m]):
                sub, nsi = m & (cnts == ns), int(ns)
                il, al, bl, dl = is_[sub], as_[sub], bs[sub], ds_[sub]
                ds = ((hiv[sub] - lov[sub]) / float(nsi))[:, None, None]
                of = arange(nsi, dtype=float)[None, :, None]
                sp = (lov[sub][:, None, None] + ds * (of + tu[None, None])).reshape(
                    len(il), -1)
                ws = np.broadcast_to(ds * wh[None, None], (len(il), nsi, n_per))
                rp.append(np.repeat(il, nsi * n_per))
                xp.append(np.clip(x_star + dl[:, None] * np.sinh(sp),
                                  al[:, None], bl[:, None]).ravel())
                wp.append((ws.reshape(len(il), -1) * dl[:, None]
                           * np.cosh(sp)).ravel())
    return (cat(rp), cat(xp), cat(wp)) if rp else (ei, ef, ef)

def _sinh_s(a, b, x_star, delta, *, n_per=14, ds_max=2.4):
    if b <= a:
        return empty(0, float), empty(0, float)
    return _sinh_1d_bucketed(array([a]), array([b]), x_star,
                             array([max(float(delta), 1e-13 * (b - a))]),
                             n_per=n_per, ds_max=ds_max)[1:]

def _duffy_rect(u0, u1, v0, v1, us, vs, nd=12):
    t, w = _cb._cached_leggauss(nd)
    sr, wsr = 0.5 * (t + 1.0), 0.5 * w
    ul, vl = max(u1 - u0, 1e-30), max(v1 - v0, 1e-30)
    dut, dvt = 1e-13 * max(ul, abs(u0), abs(u1)), 1e-13 * max(vl, abs(v0), abs(v1))
    atol, u_l, v_l, w_l = 1e-26 * ul * vl, [], [], []
    for du, dv, su, sv in (
        (u1 - us, v1 - vs, 1.0, 1.0), (us - u0, v1 - vs, -1.0, 1.0),
        (us - u0, vs - v0, -1.0, -1.0), (u1 - us, vs - v0, 1.0, -1.0),
    ):
        if du <= dut or dv <= dvt or du * dv <= atol:
            continue
        for leg, oth, swp in ((du, dv, False), (dv, du, True)):
            em = math.asinh(oth / leg)
            et, sleg = em * sr, (sr * leg)[:, None]
            ac, bc = sleg * np.ones_like(et)[None], sleg * np.sinh(et)[None]
            u_l.append((us + su * (bc if swp else ac)).ravel())
            v_l.append((vs + sv * (ac if swp else bc)).ravel())
            w_l.append(((wsr * sr)[:, None] * (
                leg * leg * np.cosh(et) * em * wsr)[None]).ravel())
    return (cat(u_l), cat(v_l), cat(w_l)) if w_l else (empty(0), empty(0), empty(0))

def _unclipped_rect_quad(
    u0, u1, v0, v1, ng, sc=None, *, sinh_n_per=14, far_mult=1.5
):
    if sc is not None:
        us, vs, dp = sc
        dub, dvb = max(u0 - us, 0.0, us - u1), max(v0 - vs, 0.0, vs - v1)
        dm = math.hypot(u1 - u0, v1 - v0)
        if math.sqrt(dub * dub + dvb * dvb + dp * dp) < far_mult * dm:
            if dp < 1e-8 * dm and dub == 0.0 and dvb == 0.0:
                return _duffy_rect(u0, u1, v0, v1, us, vs, sinh_n_per)
            dus = max(math.hypot(dvb, dp), 0.5 * dub, 1e-12 * dm)
            ug, wu = _sinh_s(u0, u1, us, dus, n_per=sinh_n_per)
            ri, vg, wv = _sinh_1d_bucketed(
                full(len(ug), v0), full(len(ug), v1), vs,
                hypot(ug - us, dp), n_per=sinh_n_per,
            )
            return ug[ri], vg, wu[ri] * wv
    t, w = _cb._cached_leggauss(ng)
    hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
    uu, vv = np.meshgrid(hu * t + 0.5 * (u0 + u1), hv * t + 0.5 * (v0 + v1),
                         indexing="ij")
    return uu.ravel(), vv.ravel(), np.outer(hu * w, hv * w).ravel()

@lru_cache(maxsize=8)
def _canonical_self_panel_duffy_rule(panel_order: int, duffy_order: int):
    p, nd = int(panel_order), int(duffy_order)
    p2, nseg, nq = p * p, nd * nd, 8 * nd * nd
    gp, _ = _cb._cached_leggauss(p)
    xi0, eta0 = (g.ravel() for g in np.meshgrid(gp, gp, indexing="ij"))
    gd, wd = _cb._cached_leggauss(nd)
    t01, wt01 = 0.5 * (gd + 1.0), 0.5 * wd
    xa, ea, ra = empty((p2, nq)), empty((p2, nq)), empty((p2, nq))
    x0, e0, si = xi0[:, None, None], eta0[:, None, None], 0
    for fax, fv, dp, cp in (
        (1, -1.0, eta0 + 1.0, xi0), (1, 1.0, 1.0 - eta0, xi0),
        (0, -1.0, xi0 + 1.0, eta0), (0, 1.0, 1.0 - xi0, eta0),
    ):
        for sgn, sp in ((-1.0, cp + 1.0), (1.0, 1.0 - cp)):
            sl, si = slice(si * nseg, (si + 1) * nseg), si + 1
            um = np.arcsinh(sp / dp)
            us = um[:, None] * t01[None]
            sv = cp[:, None] + sgn * dp[:, None] * np.sinh(us)
            sw = dp[:, None] * np.cosh(us) * (um[:, None] * wt01[None])
            w3 = dp[:, None, None] * (t01 * wt01)[None, :, None] * sw[:, None, :]
            ex, ey = ((sv[:, None, :], np.full_like(sv[:, None, :], fv)) if fax == 1
                      else (full((p2, 1, nd), fv), sv[:, None, :]))
            xa[:, sl] = (x0 + t01[None, :, None] * (ex - x0)).reshape(p2, nseg)
            ea[:, sl] = (e0 + t01[None, :, None] * (ey - e0)).reshape(p2, nseg)
            ra[:, sl] = w3.reshape(p2, nseg)
    lu = _cb._lagrange_matrix_1d(gp, xa.ravel()).reshape(p2, nq, p)
    lv = _cb._lagrange_matrix_1d(gp, ea.ravel()).reshape(p2, nq, p)
    res: Any = tuple(_cb._ro(a) for a in (xa, ea, ra, lu, lv))
    return res

def _duffy_4quad(rq, wrq, ap, wap, at, wat):
    r1f, a1f = (g.ravel() for g in np.meshgrid(rq, ap, indexing="ij"))
    r2f, a2f = (g.ravel() for g in np.meshgrid(rq, at, indexing="ij"))
    p, p2 = math.pi, math.pi * math.pi
    w1, w2 = p2 * np.outer(wrq, wap).ravel(), p2 * np.outer(wrq, wat).ravel()
    return (cat((p * r1f, -p * r1f, p * r2f * a2f, p * r2f * a2f)),
            cat((p * r1f * a1f, p * r1f * a1f, p * r2f, -p * r2f)),
            cat((w1, w1, w2, w2)))

def _build_periodic_duffy_rule(
    n_r: int = 16, n_a: int = 16, *,
    a_th_breaks=None, a_phi_breaks=None, r_breaks=None,
):
    rq, wr = _cb._composite_gl(r_breaks or [0.0, 0.35, 1.0], n_r)
    ap, wap = _cb._composite_gl(a_phi_breaks or [-1.0, 0.0, 1.0], n_a)
    at, wat = _cb._composite_gl(a_th_breaks or [-1.0, -0.25, 0.25, 1.0], n_a)
    return _duffy_4quad(rq, wr * rq, ap, wap, at, wat)

def _is_unimodal_axis(gu, gv, axis: int):
    dgu, dgv = np.diff(gu.reshape(5, 5), axis=0), np.diff(gv.reshape(5, 5), axis=1)
    td = dgu if axis == 0 else dgv
    if not (np.all(td > 0.0) or np.all(td < 0.0)):
        return False, 0.0
    mnd, mxd = float(np.min(np.abs(td))), float(np.max(np.abs(td)))
    mxd2 = max(float(np.max(np.abs(dgu))), float(np.max(np.abs(dgv))), 1e-30)
    if (mxd <= 1e-12 * max(float(np.max(hypot(gu, gv))), 1e-300)
            or mnd <= 0.20 * mxd or mnd <= 0.15 * mxd2):
        return False, 0.0
    return True, (1.0 if float(np.mean(td)) > 0.0 else -1.0)

def _make_v_ext_fn(g_loc, s2: float, vlo: float, vhi: float):
    cache: list[tuple[np.ndarray, np.ndarray]] = []
    def _v_ext(uu):
        if cache and np.array_equal(cache[0][0], uu):
            return cache[0][1]
        n, pos = len(uu), s2 > 0.0
        gv0, gv1 = g_loc(uu, full(n, vlo))[1], g_loc(uu, full(n, vhi))[1]
        ve = where((gv0 >= 0) if pos else (gv0 <= 0), vlo,
                   where((gv1 <= 0) if pos else (gv1 >= 0), vhi, 0.5 * (vlo + vhi)))
        mid = ((gv0 < 0) & (gv1 > 0)) if pos else ((gv0 > 0) & (gv1 < 0))
        if np.any(mid):
            um = uu[mid]
            ve[mid] = _solve_1d_root_indexed(
                lambda i, vv, u=um, g=g_loc: g(u[i], vv)[1], None,
                full(len(um), vlo), full(len(um), vhi), tol=1e-9, max_iter=16,
            )
        cache[:] = [(uu.copy(), ve)]
        return ve
    return _v_ext

def _root_v(fn, gfn, u_sub, lo, hi):
    return _solve_1d_root_indexed(
        lambda i, vv, uu=u_sub, f=fn: f(uu[i], vv),
        lambda i, vv, uu=u_sub, g=gfn: g(uu[i], vv)[1],
        full(len(u_sub), lo) if isinstance(lo, float) else lo,
        full(len(u_sub), hi) if isinstance(hi, float) else hi,
    )

def _quad_2d_implicit_domain(
    psi_list, u0: float, u1: float, v0: float, v1: float, *,
    ng: int = 10, sinh_center=None, sinh_n_per: int = 14,
    depth: int = 0, max_depth: int = 6, hit_max_depth=None,
):
    uf, vf = u0 + (u1 - u0) * _UNIT_5_UF, v0 + (v1 - v0) * _UNIT_5_VF
    active, dstep, e0 = [], 0.5 * math.hypot(u1 - u0, v1 - v0) / 4.0, empty(0)
    for fn, gfn in psi_list:
        vals, (gu, gv) = fn(uf, vf), gfn(uf, vf)
        gmax, vmax = float(np.max(hypot(gu, gv))), float(np.max(np.abs(vals)))
        if gmax * dstep <= 1e-14 * max(vmax, 1e-300):
            if float(np.mean(vals)) < -1e-15 * max(vmax, 1e-300):
                return e0, e0, e0
            continue
        hc = all(bool(np.any(c)) for c in (gu > 0, gu < 0, gv > 0, gv < 0))
        mgn = (3.0 if hc else 1.6) * gmax * dstep + 1e-14 * max(vmax, gmax * dstep)
        if np.all(vals < -mgn):
            return e0, e0, e0
        if not np.all(vals > mgn):
            active.append((fn, gfn, vals, gu, gv))
    if not active:
        return _unclipped_rect_quad(u0, u1, v0, v1, ng, sinh_center,
                                    sinh_n_per=sinh_n_per)
    def _mono(g, gn):
        return (bool(np.all(g > 0)) or bool(np.all(g < 0))) and (
            float(np.min(np.abs(g))) > 0.15 * float(np.max(gn) + 1e-30))
    mvf = [_mono(gv, hypot(gu, gv)) for _, _, _, gu, gv in active]
    muf = [_mono(gu, hypot(gu, gv)) for _, _, _, gu, gv in active]
    mv, mu = all(mvf), all(muf)
    uv = [(True, 0.0) if m else _is_unimodal_axis(a[3], a[4], 1)
          for m, a in zip(mvf, active, strict=True)]
    uu = [(True, 0.0) if m else _is_unimodal_axis(a[3], a[4], 0)
          for m, a in zip(muf, active, strict=True)]
    au = (depth >= 1 or max_depth == 0) and not mv and not mu
    cuv, cuu = au and all(ok for ok, _ in uv), au and all(ok for ok, _ in uu)
    if not (mv or mu or cuv or cuu):
        if depth < max_depth:
            um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
            pts = [_quad_2d_implicit_domain(
                psi_list, ua, ub, va, vb, ng=ng, sinh_center=sinh_center,
                sinh_n_per=sinh_n_per, depth=depth + 1, max_depth=max_depth,
                hit_max_depth=hit_max_depth,
            ) for ua, ub in ((u0, um), (um, u1)) for va, vb in ((v0, vm), (vm, v1))]
            ne = [p for p in pts if len(p[2])]
            return tuple(cat([p[k] for p in ne]) for k in range(3)) if ne else (
                e0, e0, e0)
        if hit_max_depth is not None:
            hit_max_depth[0] = True
    def _scm(i):
        return min(float(np.min(np.abs(a[3 + i])) / (np.max(hypot(a[3], a[4]))
                                                     + 1e-30)) for a in active)
    def _scu(i):
        return min(float(np.min(np.abs(np.diff(a[3 + i].reshape(5, 5), axis=i))))
                   for a in active)
    swap = (((not mv and mu) or (mv and mu and _scm(0) > _scm(1))) if (mv or mu)
            else (((not cuv and cuu) or (cuv and cuu and _scu(0) > _scu(1)))
                  if (cuv or cuu) else False))
    if swap:
        swp = [(lambda a, b, f=fn: f(b, a),
                lambda a, b, g=gfn: (g(b, a)[1], g(b, a)[0]))
               for fn, gfn in psi_list]
        scs = (sinh_center[1], sinh_center[0], sinh_center[2]) if (
            sinh_center) else None
        uq, vq, wq = _quad_2d_implicit_domain(
            swp, v0, v1, u0, u1, ng=ng, sinh_center=scs, sinh_n_per=sinh_n_per,
            depth=depth, max_depth=max_depth, hit_max_depth=hit_max_depth,
        )
        return vq, uq, wq
    s2l = [uv[i][1] if (cuv and uv[i][0]) else 0.0 for i in range(len(active))]
    bu, trs, vfns = [u0, u1], [], []
    for ic, (fn, gfn, _, _, _) in enumerate(active):
        for ve in (v0, v1):
            bu.extend(_roots_1d(lambda x, f=fn, v=ve: f(x, np.full_like(x, v)),
                                lambda x, g=gfn, v=ve: g(x, np.full_like(x, v))[0],
                                u0, u1))
        if (s2 := s2l[ic]) == 0.0:
            vfns.append(None)
            continue
        vfn, xsc = _make_v_ext_fn(gfn, s2, v0, v1), np.linspace(u0, u1, 13)
        vfns.append(vfn)
        for ve in (v0, v1):
            gve = gfn(xsc, np.full_like(xsc, ve))[1]
            if len(sce := nonzero(gve[:-1] * gve[1:] < 0.0)[0]):
                rc = _secant(lambda u, g=gfn, v=ve: g(u, np.full_like(u, v))[1],
                             xsc[sce], xsc[sce + 1], 1e-9, 16)
                bu.extend(float(r) for r in rc if u0 < r < u1)
        hr = fn(xsc, vfn(xsc))
        hsp = float(np.max(hr) - np.min(hr))
        if hsp > 1e-12 * max(float(np.max(np.abs(hr))), 1e-300) and (
            float(np.min(np.abs(hr))) <= 1.5 * hsp or np.any(hr[:-1] * hr[1:] <= 0)
        ):
            rtan = _roots_1d(lambda u, f=fn, vf=vfn: f(u, vf(u)),
                             lambda u, g=gfn, vf=vfn: g(u, vf(u))[0], u0, u1)
            bu.extend(rtan)
            trs.extend(rtan)
            nl, nr = abs(float(hr[0])) <= 0.6 * hsp, abs(float(hr[-1])) <= 0.6 * hsp
            if nl or nr:
                dup, dvp = 0.2 * (u1 - u0), 0.25 * (v1 - v0)
                vfe = _make_v_ext_fn(gfn, s2, v0 - dvp, v1 + dvp)
                for uao, ubo in (*([(u0 - dup, u0)] if nl else []),
                                 *([(u1, u1 + dup)] if nr else [])):
                    fab = fn(array([uao, ubo]), vfe(array([uao, ubo])))
                    if float(fab[0]) * float(fab[1]) <= 0.0:
                        trs.append(float(_secant(
                            lambda u, f=fn, vf=vfe: f(u, vf(u)),
                            array([uao]), array([ubo]), 1e-10, 18)[0]))
    bu.sort()
    uniq = [bu[0]]
    for b in bu[1:]:
        if b - uniq[-1] > 1e-13 * (u1 - u0):
            uniq.append(b)
    uniq[-1] = u1
    tgl, wgl = _cb._cached_leggauss(ng)
    s01, ws01, ttol = 0.5 * (tgl + 1.0), 0.5 * wgl, 1e-11 * (u1 - u0)
    usu, vsu, wsu = [], [], []
    for asub, bsub in itertools.pairwise(uniq):
        sp, hs = bsub - asub, 0.5 * (bsub - asub)
        ltr = max((r for r in trs if asub - hs <= r <= asub + ttol), default=None)
        rtr = min((r for r in trs if bsub - ttol <= r <= bsub + hs), default=None)
        usinh, us, du = False, 0.0, 1.0
        if sinh_center is not None:
            us, vs, dp = sinh_center
            dus, dvs = max(asub - us, 0.0, us - bsub), max(v0 - vs, 0.0, vs - v1)
            dm = math.hypot(sp, v1 - v0)
            if math.sqrt(dus * dus + dvs * dvs + dp * dp) < 1.5 * dm:
                usinh, du = True, max(math.hypot(dvs, dp), 0.5 * dus, 1e-12 * dm)
        def _qs(a_s, b_s, ub, su, _sf=usinh, _us=us, _du=du):
            sa = math.sqrt(max(su * (a_s - ub), 0.0))
            sb = math.sqrt(max(su * (b_s - ub), 0.0))
            if _sf:
                db = su * (_us - ub)
                ss = math.sqrt(dm0 := max(db, 0.0))
                de = _du if db >= 0.0 else math.hypot(_du, -db)
                ds = max(math.sqrt(dm0 + de) - ss, 1e-12 * max(sb - sa, 1e-30))
                sg, wsg = _sinh_s(sa, sb, ss, ds, n_per=sinh_n_per)
            else:
                sg, wsg = sa + (sb - sa) * s01, (sb - sa) * ws01
            return ub + su * sg * sg, 2.0 * sg * wsg
        if ltr is not None and rtr is not None:
            md = 0.5 * (asub + bsub)
            (ul, wul), (ur, wur) = _qs(asub, md, ltr, 1.0), _qs(bsub, md, rtr, -1.0)
            ug, wu = cat((ul, ur)), cat((wul, wur))
        elif ltr is not None:
            ug, wu = _qs(asub, bsub, ltr, 1.0)
        elif rtr is not None:
            ug, wu = _qs(bsub, asub, rtr, -1.0)
        elif usinh:
            ug, wu = _sinh_s(asub, bsub, us, du, n_per=sinh_n_per)
        else:
            ug, wu = 0.5 * sp * tgl + 0.5 * (asub + bsub), 0.5 * sp * wgl
        nu, ivs = len(ug), [(full(len(ug), v0), full(len(ug), v1))]
        for ic, (fn, gfn, _, _, gv) in enumerate(active):
            s2, f0, f1 = s2l[ic], fn(ug, full(nu, v0)), fn(ug, full(nu, v1))
            def _clip(arr, nd, lo_v, hi_v, f=fn, g=gfn, u=ug):
                if np.any(nd):
                    arr[nd] = _root_v(
                        f, g, u[nd],
                        lo_v if isinstance(lo_v, float) else lo_v[nd],
                        hi_v if isinstance(hi_v, float) else hi_v[nd],
                    )
            if s2 <= 0.0:
                clo, chi = full(nu, v0), full(nu, v1)
                if s2 == 0.0:
                    if float(np.mean(gv)) > 0.0:
                        _clip(clo, (f0 < 0) & (f1 > 0), v0, v1)
                        clo = where(f1 <= 0, v1 + 1.0, clo)
                    else:
                        _clip(chi, (f0 > 0) & (f1 < 0), v0, v1)
                        chi = where(f0 <= 0, v0 - 1.0, chi)
                else:
                    vfc = vfns[ic]
                    assert vfc is not None
                    fe = fn(ug, ve := vfc(ug))
                    _clip(clo, (fe > 0) & (f0 < 0), v0, ve)
                    _clip(chi, (fe > 0) & (f1 < 0), ve, v1)
                    clo = where(fe <= 0, v1 + 1.0, clo)
                ivs = [(mx(a, clo), mn(b, chi)) for a, b in ivs]
            else:
                vfc = vfns[ic]
                assert vfc is not None
                fe = fn(ug, ve := vfc(ug))
                if not np.all(fe >= 0.0):
                    c1h, c2l = where(fe >= 0, ve, v0 - 1), where(fe >= 0, ve, v1 + 1)
                    _clip(c1h, (fe < 0) & (f0 > 0), v0, ve)
                    _clip(c2l, (fe < 0) & (f1 > 0), ve, v1)
                    ev, nivs = 1e-15 * (v1 - v0), []
                    for a, b in ivs:
                        if np.any((h1 := mn(b, c1h)) > a + ev):
                            nivs.append((a, h1))
                        if np.any(b > (l2 := mx(a, c2l)) + ev):
                            nivs.append((l2, b))
                    if not (ivs := nivs):
                        break
        for loa, hia in ivs:
            if not np.any(val := hia > loa + 1e-15 * (v1 - v0)):
                continue
            ugv, wuv, lov, hiv = ug[val], wu[val], loa[val], hia[val]
            if usinh and sinh_center is not None:
                us, vs, dp = sinh_center
                ri, vgf, wvf = _sinh_1d_bucketed(lov, hiv, vs, hypot(ugv - us, dp),
                                                 n_per=sinh_n_per)
                usu.append(ugv[ri])
                vsu.append(vgf)
                wsu.append(wuv[ri] * wvf)
            else:
                hv = 0.5 * (hiv - lov)[:, None]
                vg2 = hv * tgl[None] + 0.5 * (lov + hiv)[:, None]
                usu.append(np.broadcast_to(ugv[:, None], vg2.shape).ravel())
                vsu.append(vg2.ravel())
                wsu.append((wuv[:, None] * (hv * wgl[None])).ravel())
    return (cat(usu), cat(vsu), cat(wsu)) if wsu else (e0, e0, e0)

def _empty_pnw():
    return empty((0, 3)), empty((0, 3)), empty(0)

def _stack_pnw(ps, ns, ws):
    return (vstack(ps), vstack(ns), cat(ws)) if ws else _empty_pnw()

def _face_pnw(axis: int, fc: float, side: int, uq, vq, wq):
    if not len(wq):
        return _empty_pnw()
    pts = _assemble_3d_points(axis, fc, uq, vq)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wq

def _slice_psi(domain, axis: int, coord: float, sgn: float, oth):
    return (
        lambda u, v: sgn * domain.phi(_assemble_3d_points(axis, coord, u, v)),
        lambda u, v: (
            (g := sgn * domain.grad_phi(_assemble_3d_points(axis, coord, u, v)))
            [:, oth[0]], g[:, oth[1]],
        ),
    )

def _face_quadrature(
    box_min, box_max, axis: int, side: int, domain: SmoothDomain3D,
    region_sign: float, ng: int, *, target=None, sinh_n_per: int = 14,
    max_depth_2d: int = 6, hit_max_depth=None,
):
    oth, fc = [d for d in range(3) if d != axis], float(
        box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = float(box_min[oth[0]]), float(box_max[oth[0]])
    v0, v1 = float(box_min[oth[1]]), float(box_max[oth[1]])
    sc = None
    if target is not None:
        ut, vt, dp = float(target[oth[0]]), float(target[oth[1]]), abs(
            float(target[axis]) - fc)
        du, dv = max(u0 - ut, 0.0, ut - u1), max(v0 - vt, 0.0, vt - v1)
        if math.hypot(du, dv, dp) < 1.6 * math.hypot(u1 - u0, v1 - v0):
            sc = (ut, vt, dp)
    uq, vq, wq = _quad_2d_implicit_domain(
        [_slice_psi(domain, axis, fc, region_sign, oth)], u0, u1, v0, v1, ng=ng,
        sinh_center=sc, sinh_n_per=sinh_n_per, max_depth=max_depth_2d,
        hit_max_depth=hit_max_depth,
    )
    return _face_pnw(axis, fc, side, uq, vq, wq)

def _plain_face_quadrature_near(
    target, box_min, box_max, axis: int, side: int, ng: int, *, sinh_n_per: int = 12
):
    oth, fc = [d for d in range(3) if d != axis], float(
        box_min[axis] if side < 0 else box_max[axis])
    sc = (float(target[oth[0]]), float(target[oth[1]]),
          abs(float(target[axis]) - fc))
    uq, vq, wq = _unclipped_rect_quad(
        float(box_min[oth[0]]), float(box_max[oth[0]]), float(box_min[oth[1]]),
        float(box_max[oth[1]]), ng, sc, sinh_n_per=sinh_n_per, far_mult=1.25,
    )
    return _face_pnw(axis, fc, side, uq, vq, wq)

def _curved_cap_quadrature(
    box_min, box_max, domain: SmoothDomain3D, ng: int, *, target=None,
    sinh_n_per: int = 14, depth: int = 0, max_depth: int = 4,
    max_depth_2d: int = 6, root_max=None, unresolved_out=None,
):
    rmax = box_max if root_max is None else root_max
    g1 = [np.linspace(box_min[d], box_max[d], 4) for d in range(3)]
    spts = np.stack([a.ravel() for a in np.meshgrid(*g1, indexing="ij")], 1)
    vals, grads = domain.phi(spts), domain.grad_phi(spts)
    gmax, step = float(np.max(norm(grads, axis=1))), 0.5 * float(
        norm(box_max - box_min)) / 3.0
    mgn = 1.6 * gmax * step + 1e-14 * max(float(np.max(np.abs(vals))), gmax * step)
    if np.all(vals > mgn) or np.all(vals < -mgn):
        return _empty_pnw()
    bax, bsc = -1, -1.0
    for ax in range(3):
        ga = grads[:, ax]
        if (np.all(ga > 0) or np.all(ga < 0)) and (
            sc := float(np.min(np.abs(ga)) / (gmax + 1e-300))
        ) > bsc:
            bax, bsc = ax, sc
    needs = bax < 0 or bsc < 0.25
    if needs and depth < max_depth:
        mid, pa, na, wa = 0.5 * (box_min + box_max), [], [], []
        for bits in itertools.product((0, 1), repeat=3):
            lo = array([box_min[d] if bits[d] == 0 else mid[d] for d in range(3)])
            hi = array([mid[d] if bits[d] == 0 else box_max[d] for d in range(3)])
            pq, nq, wq = _curved_cap_quadrature(
                lo, hi, domain, ng, target=target, sinh_n_per=sinh_n_per,
                depth=depth + 1, max_depth=max_depth, max_depth_2d=max_depth_2d,
                root_max=rmax, unresolved_out=unresolved_out,
            )
            if len(wq):
                pa.append(pq)
                na.append(nq)
                wa.append(wq)
        return _stack_pnw(pa, na, wa)
    if bax < 0:
        bax = int(np.argmax(np.mean(np.abs(grads), axis=0)))
    inc, oth = float(np.mean(grads[:, bax])) > 0.0, [d for d in range(3) if d != bax]
    w0, w1 = float(box_min[bax]), float(box_max[bax])
    u0, u1 = float(box_min[oth[0]]), float(box_max[oth[0]])
    v0, v1 = float(box_min[oth[1]]), float(box_max[oth[1]])
    slo, shi = (-1.0, 1.0) if inc else (1.0, -1.0)
    rmax_a = float(rmax[bax])
    int_hi = w1 < rmax_a - 1e-14 * max(w1 - w0, abs(w1), abs(rmax_a))
    eps_hi, sc_c = (1e-13 * (w1 - w0) if int_hi else 0.0), None
    if target is not None:
        dbox = float(_cb._box_dist(target, box_min, box_max))
        diam = float(norm(box_max - box_min))
        if dbox < 1.6 * diam:
            ys, ds = _closest_point_on_surface(target, domain, box_min, box_max)
            gy = domain.grad_phi(ys[None])[0]
            ct = max(abs(float(gy[bax])) / max(float(norm(gy)), 1e-30), 0.25)
            sc_c = (float(ys[oth[0]]), float(ys[oth[1]]),
                    max(ds * ct, 0.5 * dbox, 1e-12 * diam))
    uq, vq, wq = _quad_2d_implicit_domain(
        [_slice_psi(domain, bax, w0, slo, oth),
         _slice_psi(domain, bax, w1 - eps_hi, shi, oth)],
        u0, u1, v0, v1, ng=ng, sinh_center=sc_c,
        sinh_n_per=sinh_n_per, max_depth=max_depth_2d,
    )
    if not len(wq):
        return _empty_pnw()
    wr = _solve_1d_root_indexed(
        lambda i, ww: domain.phi(_assemble_3d_points(bax, ww, uq[i], vq[i])),
        lambda i, ww: domain.grad_phi(
            _assemble_3d_points(bax, ww, uq[i], vq[i]))[:, bax],
        full(len(uq), w0), full(len(uq), w1),
    )
    if int_hi:
        if not np.any(keep := wr < w1 - 1e-13 * (w1 - w0)):
            return _empty_pnw()
        uq, vq, wq, wr = uq[keep], vq[keep], wq[keep], wr[keep]
    pts = _assemble_3d_points(bax, wr, uq, vq)
    gs = domain.grad_phi(pts)
    gm = norm(gs, axis=1)
    nrm = gs / mx(gm[:, None], 1e-300)
    sw = wq * (gm / mx(np.abs(gs[:, bax]), 1e-300))
    if needs and unresolved_out is not None:
        unresolved_out.append((box_min.copy(), box_max.copy(), pts, nrm, sw))
        return _empty_pnw()
    return pts, nrm, sw

@dataclass(frozen=True)
class CutCellBoundaryQuadrature:
    """High-order surface quadrature for ``partial K_in`` and ``partial K_ext``."""

    box_center: np.ndarray
    box_width: float
    in_face_points: np.ndarray
    in_face_normals: np.ndarray
    in_face_weights: np.ndarray
    ext_face_points: np.ndarray
    ext_face_normals: np.ndarray
    ext_face_weights: np.ndarray
    cap_points: np.ndarray
    cap_normals: np.ndarray
    cap_weights: np.ndarray
    volume_fraction: float
    interior_centroid: np.ndarray
    exterior_centroid: np.ndarray
    mean_normal: np.ndarray
    in_faces_by_side: tuple[Any, ...] = ()
    ext_faces_by_side: tuple[Any, ...] = ()
    divergence_defect: float = 0.0

def build_cutcell_boundary_quadrature(
    box_center: np.ndarray | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, *, quad_order: int = 10,
    face_quad_order: int | None = None, cap_quad_order: int | None = None,
    warn_on_defect: bool = True,
) -> CutCellBoundaryQuadrature:
    """Build boundary quadrature for ``partial K_in`` and ``partial K_ext``."""
    c, h = asarray(box_center, float), float(box_width)
    bmin, bmax = c - 0.5 * h, c + 0.5 * h
    ngf = int(quad_order if face_quad_order is None else face_quad_order)
    ngc = int(quad_order if cap_quad_order is None else cap_quad_order)
    def _side(rsgn, nf, md2):
        ps, ns, ws, fl, hit = [], [], [], [], [False]
        for ax in range(3):
            for s in (-1, 1):
                p, n, w = _face_quadrature(
                    bmin, bmax, ax, s, domain, rsgn, nf, max_depth_2d=md2,
                    hit_max_depth=hit if rsgn < 0.0 else None,
                )
                if len(w):
                    ps.append(p)
                    ns.append(n)
                    ws.append(w)
                    fl.append((ax, s, p, n, w))
        return (*_stack_pnw(ps, ns, ws), fl, hit[0])
    def _ddef(iw, inn, cw, cn):
        s = (nsum(iw[:, None] * inn, 0) if len(iw) else np.zeros(3)) + (
            nsum(cw[:, None] * cn, 0) if len(cw) else np.zeros(3))
        return float(norm(s) / max(h * h, 1e-300))
    ip, inn, iw, ifl, fhit = _side(-1.0, ngf, 6)
    ep, en, ew, efl, _ = _side(+1.0, ngf, 6)
    unres: list = []
    crp, crn, crw = _curved_cap_quadrature(
        bmin, bmax, domain, ngc, max_depth=4, max_depth_2d=6, unresolved_out=unres
    )
    bp, bn, bw = ([crp], [crn], [crw]) if len(crw) else ([], [], [])
    cp, cn, cw = _stack_pnw(
        bp + [x[2] for x in unres], bn + [x[3] for x in unres],
        bw + [x[4] for x in unres],
    ) if unres else (crp, crn, crw)
    ddef, ctol, p1 = _ddef(iw, inn, cw, cn), 1e-9, len(iw) + len(cw)
    if ddef > ctol and p1 <= 160_000 and len(unres) <= 24:
        if unres and ngc >= 16 and ngf >= 16 and not fhit:
            rp, rn, rw = list(bp), list(bn), list(bw)
            for lol, hil, _, _, _ in unres:
                pq, nq, wq = _curved_cap_quadrature(
                    lol, hil, domain, ngc, max_depth=1, max_depth_2d=8, root_max=bmax
                )
                if len(wq):
                    rp.append(pq)
                    rn.append(nq)
                    rw.append(wq)
            ccp, ccn, ccw = _stack_pnw(rp, rn, rw)
            if (cd := _ddef(iw, inn, ccw, ccn)) < ddef:
                cp, cn, cw, ddef = ccp, ccn, ccw, cd
        if ddef > ctol and (ngf < 16 or ngc < 16 or fhit or p1 <= 80_000):
            bump = ngf < 16 or ngc < 16 or p1 <= 80_000
            rnf, rnc = (max(ngf + 8, 20), max(ngc + 8, 20)) if bump else (ngf, ngc)
            md2, md3 = (10 if (fhit or unres) else 6), (5 if unres else 4)
            needf = fhit or (rnf != ngf)
            cip, cin, ciw, cifl, _ = (_side(-1.0, rnf, md2) if needf
                                      else (ip, inn, iw, ifl, False))
            ccp, ccn, ccw = _curved_cap_quadrature(
                bmin, bmax, domain, rnc, max_depth=md3, max_depth_2d=md2
            )
            if (cd := _ddef(ciw, cin, ccw, ccn)) < ddef:
                ip, inn, iw, ifl = cip, cin, ciw, cifl
                cp, cn, cw, ddef = ccp, ccn, ccw, cd
                if needf:
                    ep, en, ew, efl, _ = _side(+1.0, rnf, md2)
    if warn_on_defect and ddef > ctol:
        warnings.warn(
            f"Cut-cell closure defect divergence_defect={ddef:.2e} > {ctol:.1e} "
            f"on box {tuple(round(float(v), 4) for v in c)} (h={h:.4g}).",
            UserWarning, stacklevel=2,
        )
    vb = h**3
    if len(iw) + len(cw):
        bp_, bn_, bw_ = _stack_pnw(
            [a for a, w in ((ip, iw), (cp, cw)) if len(w)],
            [a for a, w in ((inn, iw), (cn, cw)) if len(w)],
            [w for w in (iw, cw) if len(w)],
        )
        p0 = np.mean(cp, 0) if len(cw) else c
        rel = bp_ - p0[None]
        vi = max(0.0, min(vb, float(nsum(bw_ * nsum(rel * bn_, 1)) / 3.0)))
        th = vi / vb
        ci = p0 + 0.5 * nsum(bw_[:, None] * rel * rel * bn_, 0) / vi if (
            vi > 1e-18 * vb) else p0.copy()
    else:
        vi, th, ci = 0.0, 0.0, c.copy()
    ve = max(0.0, vb - vi)
    ce = (vb * c - vi * ci) / ve if ve > 1e-18 * vb else c.copy()
    na = nsum(cw[:, None] * cn, 0) if len(cw) else np.zeros(3)
    mn_ = (na / nm if (len(cw) and (nm := float(norm(na))) > 1e-15)
           else domain.outward_normal(c[None])[0])
    return CutCellBoundaryQuadrature(
        c.copy(), h, ip, inn, iw, ep, en, ew, cp, cn, cw, float(th), ci, ce, mn_,
        tuple(ifl), tuple(efl), ddef,
    )
