# SPDX-License-Identifier: MIT
"""Shared 1D root-finders, composite-sinh rules, and 4-triangle Duffy quadrature."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np

from . import basis as _cb


def _assemble_3d_points(axis: int, const_val, u: np.ndarray, v: np.ndarray):
    oth = [d for d in range(3) if d != axis]
    pts = np.empty((len(u), 3), float)
    pts[:, axis], pts[:, oth[0]], pts[:, oth[1]] = const_val, u, v
    return pts
def _init_bracket(f_idx, lo: np.ndarray, hi: np.ndarray):
    a, b = lo.astype(float, copy=True), hi.astype(float, copy=True)
    if (n := len(a)) == 0:
        return a, b, a, a, a, a
    fa, fb = f_idx(np.arange(n), a), f_idx(np.arange(n), b)
    fs = np.maximum(np.maximum(np.abs(fa), np.abs(fb)), 1e-300)
    xs = np.maximum(np.maximum(np.abs(b - a), np.abs(a) + np.abs(b)), 1e-300)
    return a, b, fa, fb, fs, xs
def _solve_1d_root_indexed(
    f_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    df_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray, hi: np.ndarray, *, tol: float = 1e-15, max_iter: int = 60,
) -> np.ndarray:
    a, b, fa, fb, fs, xs = _init_bracket(f_idx, lo, hi)
    if len(a) == 0:
        return a
    ft, xt, sft = max(tol, 8e-15) * fs, max(tol, 4e-15) * xs, 1e-11 * fs
    x = np.where(np.abs(fa) <= ft, a, np.where(np.abs(fb) <= ft, b, 0.5 * (a + b)))
    act = (np.abs(fa) > ft) & (np.abs(fb) > ft) & ((b - a) > xt)
    for _ in range(max_iter):
        if not np.any(act):
            break
        idx = np.nonzero(act)[0]
        xa, aa, ba, faa = x[idx], a[idx], b[idx], fa[idx]
        fx = f_idx(idx, xa)
        conv = (np.abs(fx) <= ft[idx]) | ((ba - aa) <= xt[idx])
        if np.any(conv):
            ci, xc, fxc = idx[conv], xa[conv], fx[conv]
            dfx = df_idx(ci, xc)
            xp = np.where(ok := np.abs(dfx) > 0, xc - fxc / np.where(ok, dfx, 1), xc)
            x[ci], act[ci] = np.where((xp >= a[ci]) & (xp <= b[ci]), xp, xc), False
        if not np.any(rem := ~conv):
            break
        ri, xr, fxr = idx[rem], xa[rem], fx[rem]
        ar, br, far = aa[rem], ba[rem], faa[rem]
        sa = (far > 0) == (fxr > 0)
        ar = np.where(sa, xr, ar)
        far, br = np.where(sa, fxr, far), np.where(~sa, xr, br)
        a[ri], fa[ri], b[ri] = ar, far, br
        dfx = df_idx(ri, xr)
        dx = np.where(vn := np.abs(dfx) > 0, fxr / np.where(vn, dfx, 1.0), np.inf)
        xn = xr - dx
        sc = vn & (np.abs(dx) <= xt[ri]) & (np.abs(fxr) <= sft[ri])
        x[ri] = np.where(
            sc, np.clip(xn, ar, br),
            np.where((xn > ar) & (xn < br), xn, 0.5 * (ar + br)),
        )
        act[ri[sc]] = False
    return x
def _solve_1d_root_secant_indexed(
    f_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray, hi: np.ndarray, *, tol: float = 1e-14, max_iter: int = 40,
) -> np.ndarray:
    a, b, fa, fb, fs, xs = _init_bracket(f_idx, lo, hi)
    if (n := len(a)) == 0:
        return a
    ft, xt, dt = tol * fs, tol * xs, 1e-30 * fs
    faw, fbw, lsa = fa.copy(), fb.copy(), np.zeros(n, np.int8)
    xb = np.where(np.abs(fa) <= np.abs(fb), a, b)
    fbb = np.minimum(np.abs(fa), np.abs(fb))
    act = ((b - a) > xt) & (fbb > ft)
    for it in range(max_iter):
        if not np.any(act):
            break
        idx = np.nonzero(act)[0]
        aa, ba = a[idx], b[idx]
        sp, mid = ba - aa, 0.5 * (aa + ba)
        if it % 6 == 5:
            xa = mid
        else:
            den = fbw[idx] - faw[idx]
            gd = np.abs(den) > dt[idx]
            xc = np.where(gd, aa - faw[idx] * sp / np.where(gd, den, 1), mid)
            xa = np.where((xc > aa + 0.02 * sp) & (xc < ba - 0.02 * sp), xc, mid)
        fx = f_idx(idx, xa)
        afx = np.abs(fx)
        bet = afx < fbb[idx]
        xb[idx], fbb[idx] = np.where(bet, xa, xb[idx]), np.where(bet, afx, fbb[idx])
        sa = (fa[idx] > 0) == (fx > 0)
        sb, ls = ~sa, lsa[idx]
        a[idx], fa[idx] = np.where(sa, xa, aa), np.where(sa, fx, fa[idx])
        b[idx], fb[idx] = np.where(sb, xa, ba), np.where(sb, fx, fb[idx])
        faw[idx] = np.where(sa, fx, np.where(sb & (ls == 1), 0.5, 1.0) * faw[idx])
        fbw[idx] = np.where(sb, fx, np.where(sa & (ls == -1), 0.5, 1.0) * fbw[idx])
        lsa[idx] = np.where(sa, -1, 1)
        act[idx] = ((b[idx] - a[idx]) > xt[idx]) & (fbb[idx] > ft[idx])
    return xb
def _solve_1d_root_secant_vec(f, lo, hi, *, tol: float = 1e-14, max_iter: int = 40):
    return _solve_1d_root_secant_indexed(
        lambda _i, x: f(x), lo, hi, tol=tol, max_iter=max_iter
    )
def _solve_1d_root_secant_2d(
    f2, u_fixed, lo, hi, *, tol: float = 1e-14, max_iter: int = 40
):
    return _solve_1d_root_secant_indexed(
        lambda i, x: f2(u_fixed[i], x), lo, hi, tol=tol, max_iter=max_iter
    )
def _find_1d_roots_with_extrema_vec(f, df, a: float, b: float, n_scan: int = 12):
    xs = np.linspace(a, b, n_scan + 1)
    dfs, cands = df(xs), [float(xs[0])]
    if (ds := float(np.max(np.abs(dfs)))) > 0.0:
        sc = np.nonzero(
            (dfs[:-1] * dfs[1:] < 0)
            & (np.maximum(np.abs(dfs[:-1]), np.abs(dfs[1:])) > 1e-12 * ds)
        )[0]
        if len(sc):
            cands.extend(float(v) for v in _solve_1d_root_secant_vec(
                df, xs[sc], xs[sc + 1], tol=1e-8, max_iter=16
            ))
    grid = np.array(sorted([*cands, *(float(v) for v in xs[1:])]), float)
    fg = f(grid)
    if len(sc := np.nonzero(fg[:-1] * fg[1:] <= 0.0)[0]) == 0:
        return []
    rs = _solve_1d_root_indexed(
        lambda _i, x: f(x), lambda _i, x: df(x), grid[sc], grid[sc + 1]
    )
    return [float(r) for r in rs if a < r < b]
def _sinh_1d_split(
    a: float, b: float, c: float, sc: float, *,
    n_per: int = 10, sinh_div: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    gs, ws = _cb._cached_leggauss(n_per)
    t01, wt01, xs, w_l = 0.5 * (gs + 1.0), 0.5 * ws, [], []
    for sgn, sp in ((-1.0, c - a), (1.0, b - c)):
        if sp <= 1e-15:
            continue
        um = math.asinh(sp / sc)
        ns = max(1, math.ceil(um / sinh_div))
        du = um / float(ns)
        u = (np.arange(ns, dtype=float)[:, None] * du + du * t01[None]).ravel()
        xs.append(c + sgn * sc * np.sinh(u))
        w_l.append(sc * np.cosh(u) * np.tile(du * wt01, ns))
    return (
        (np.concatenate(xs), np.concatenate(w_l)) if xs
        else (np.zeros(0), np.zeros(0))
    )
def _sinh_1d_bucketed(
    a_arr: np.ndarray, b_arr: np.ndarray, x_star: float, delta_arr: np.ndarray, *,
    n_per: int = 14, ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ei, ef = np.empty(0, np.int64), np.empty(0, float)
    if len(a_arr) == 0:
        return ei, ef, ef
    spans = b_arr - a_arr
    d_out = np.maximum(np.maximum(a_arr - x_star, 0.0), x_star - b_arr)
    deff = np.maximum(
        np.maximum(delta_arr, 0.5 * d_out), 1e-12 * np.maximum(spans, 1e-300)
    )
    val = spans > 0.0
    pl, sm = val & (deff >= 0.9 * spans), val & (deff < 0.9 * spans)
    tgl, wgl = _cb._cached_leggauss(n_per)
    rp, xp, wp = [], [], []
    if np.any(pl):
        ip = np.nonzero(pl)[0]
        hs, md = 0.5 * spans[ip], 0.5 * (a_arr[ip] + b_arr[ip])
        rp.append(np.repeat(ip, n_per))
        xp.append((md[:, None] + hs[:, None] * tgl[None]).ravel())
        wp.append((hs[:, None] * wgl[None]).ravel())
    if np.any(sm):
        is_ = np.nonzero(sm)[0]
        as_, bs, ds_ = a_arr[is_], b_arr[is_], deff[is_]
        slo, shi = np.arcsinh((as_ - x_star) / ds_), np.arcsinh((bs - x_star) / ds_)
        st = (slo < -0.25) & (shi > 0.25)
        n1 = np.where(st, np.maximum(1, np.ceil(-slo / ds_max).astype(int)), 0)
        n2 = np.maximum(1, np.ceil(np.where(st, shi, shi - slo) / ds_max))
        n2 = n2.astype(int)
        tu, wh, z0 = 0.5 * (tgl + 1.0), 0.5 * wgl, np.zeros_like(slo)
        for m, cnts, lov, hiv in (
            (~st, n2, slo, shi), (st, n1, slo, z0), (st, n2, z0, shi)
        ):
            for ns in np.unique(cnts[m]):
                sub, nsi = m & (cnts == ns), int(ns)
                il, al, bl, dl = is_[sub], as_[sub], bs[sub], ds_[sub]
                ds = ((hiv[sub] - lov[sub]) / float(nsi))[:, None, None]
                of = np.arange(nsi, dtype=float)[None, :, None]
                sp = (lov[sub][:, None, None] + ds * (of + tu[None, None])).reshape(
                    len(il), -1
                )
                ws = np.broadcast_to(ds * wh[None, None], (len(il), nsi, n_per))
                rp.append(np.repeat(il, nsi * n_per))
                xc = x_star + dl[:, None] * np.sinh(sp)
                xp.append(np.clip(xc, al[:, None], bl[:, None]).ravel())
                wp.append(
                    (ws.reshape(len(il), -1) * dl[:, None] * np.cosh(sp)).ravel()
                )
    return (np.concatenate(rp), np.concatenate(xp), np.concatenate(wp)) if rp else (
        ei, ef, ef
    )
def _sinh_1d_composite_scalar(
    a: float, b: float, x_star: float, delta: float, *,
    n_per: int = 14, ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray]:
    if b <= a:
        return np.empty(0, float), np.empty(0, float)
    d = np.array([max(float(delta), 1e-13 * (b - a))])
    return _sinh_1d_bucketed(
        np.array([a]), np.array([b]), x_star, d, n_per=n_per, ds_max=ds_max
    )[1:]
def _duffy_rect_quadrature(
    u0: float, u1: float, v0: float, v1: float, u_star: float, v_star: float,
    n_duffy: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 8-right-triangle polar-sinh Duffy rule on ``[u0, u1] x [v0, v1]``."""
    t, w = _cb._cached_leggauss(n_duffy)
    sr, wsr = 0.5 * (t + 1.0), 0.5 * w
    ul, vl = max(u1 - u0, 1e-30), max(v1 - v0, 1e-30)
    dut, dvt = 1e-13 * max(ul, abs(u0), abs(u1)), 1e-13 * max(vl, abs(v0), abs(v1))
    atol, us, vs, ws = 1e-26 * ul * vl, [], [], []
    for du, dv, su, sv in (
        (u1 - u_star, v1 - v_star, 1.0, 1.0), (u_star - u0, v1 - v_star, -1.0, 1.0),
        (u_star - u0, v_star - v0, -1.0, -1.0),
        (u1 - u_star, v_star - v0, 1.0, -1.0),
    ):
        if du <= dut or dv <= dvt or du * dv <= atol:
            continue
        for leg, oth, swp in ((du, dv, False), (dv, du, True)):
            em = math.asinh(oth / leg)
            et = em * sr
            sleg = (sr * leg)[:, None]
            ac, bc = sleg * np.ones_like(et)[None], sleg * np.sinh(et)[None]
            us.append((u_star + su * (bc if swp else ac)).ravel())
            vs.append((v_star + sv * (ac if swp else bc)).ravel())
            w_r = (wsr * sr)[:, None] * (leg * leg * np.cosh(et) * em * wsr)[None]
            ws.append(w_r.ravel())
    if not ws:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)
def _unclipped_rect_quad(
    u0: float, u1: float, v0: float, v1: float, ng: int,
    sinh_center: tuple[float, float, float] | None = None,
    *, sinh_n_per: int = 14, far_mult: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance-adaptive Gauss / Duffy / composite-sinh rule on unclipped rect."""
    if sinh_center is not None:
        us, vs, dp = sinh_center
        dub, dvb = max(u0 - us, 0.0, us - u1), max(v0 - vs, 0.0, vs - v1)
        dm = math.hypot(u1 - u0, v1 - v0)
        if math.sqrt(dub * dub + dvb * dvb + dp * dp) < far_mult * dm:
            if dp < 1e-8 * dm and dub == 0.0 and dvb == 0.0:
                return _duffy_rect_quadrature(u0, u1, v0, v1, us, vs, sinh_n_per)
            dus = max(math.hypot(dvb, dp), 0.5 * dub, 1e-12 * dm)
            ug, wu = _sinh_1d_composite_scalar(u0, u1, us, dus, n_per=sinh_n_per)
            ri, vg, wv = _sinh_1d_bucketed(
                np.full(len(ug), v0), np.full(len(ug), v1), vs,
                np.hypot(ug - us, dp), n_per=sinh_n_per,
            )
            return ug[ri], vg, wu[ri] * wv
    t, w = _cb._cached_leggauss(ng)
    hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
    uu, vv = np.meshgrid(
        hu * t + 0.5 * (u0 + u1), hv * t + 0.5 * (v0 + v1), indexing="ij"
    )
    return uu.ravel(), vv.ravel(), np.outer(hu * w, hv * w).ravel()
@lru_cache(maxsize=8)
def _canonical_self_panel_duffy_rule(
    panel_order: int, duffy_order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p, nd = int(panel_order), int(duffy_order)
    p2, nseg, nq = p * p, nd * nd, 8 * nd * nd
    gp, _ = _cb._cached_leggauss(p)
    xi0, eta0 = (g.ravel() for g in np.meshgrid(gp, gp, indexing="ij"))
    gd, wd = _cb._cached_leggauss(nd)
    t01, wt01 = 0.5 * (gd + 1.0), 0.5 * wd
    xa, ea, ra = np.empty((p2, nq)), np.empty((p2, nq)), np.empty((p2, nq))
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
            ex, ey = (
                (sv[:, None, :], np.full_like(sv[:, None, :], fv)) if fax == 1
                else (np.full((p2, 1, nd), fv), sv[:, None, :])
            )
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
    dphi = np.concatenate([p * r1f, -p * r1f, p * r2f * a2f, p * r2f * a2f])
    dth = np.concatenate([p * r1f * a1f, p * r1f * a1f, p * r2f, -p * r2f])
    return dphi, dth, np.concatenate([w1, w1, w2, w2])
def _build_periodic_duffy_rule(
    n_r: int = 16, n_a: int = 16, *,
    a_th_breaks: list[float] | None = None, a_phi_breaks: list[float] | None = None,
    r_breaks: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rq, wr = _cb._composite_gl(r_breaks or [0.0, 0.35, 1.0], n_r)
    ap, wap = _cb._composite_gl(a_phi_breaks or [-1.0, 0.0, 1.0], n_a)
    at, wat = _cb._composite_gl(a_th_breaks or [-1.0, -0.25, 0.25, 1.0], n_a)
    return _duffy_4quad(rq, wr * rq, ap, wap, at, wat)
