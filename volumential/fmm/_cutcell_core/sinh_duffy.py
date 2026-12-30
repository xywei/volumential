# SPDX-License-Identifier: MIT
"""Shared 1D root-finders, composite-sinh rules, and 4-triangle Duffy quadrature."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from volumential.fmm._cutcell_core.basis import (
    _cached_leggauss,
    _composite_gl,
    _lagrange_matrix_1d,
)


def _assemble_3d_points(
    axis: int, const_val: float | np.ndarray, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    other = [d for d in range(3) if d != axis]
    pts = np.empty((len(u), 3), dtype=np.float64)
    pts[:, axis], pts[:, other[0]], pts[:, other[1]] = const_val, u, v
    return pts


def _solve_1d_root_indexed(
    f_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    df_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-15,
    max_iter: int = 60,
) -> np.ndarray:
    a, b = lo.astype(np.float64, copy=True), hi.astype(np.float64, copy=True)
    if (n_tot := len(a)) == 0:
        return a
    all_i = np.arange(n_tot)
    fa, fb = f_idx(all_i, a), f_idx(all_i, b)
    xs = np.maximum(np.abs(b - a), np.maximum(np.abs(a), np.abs(b)))
    fs = np.maximum(np.abs(fa), np.abs(fb))
    ftol = max(tol, 8e-15) * np.maximum(fs, 1e-300)
    xtol = max(tol, 4e-15) * np.maximum(xs, 1e-300)
    sftol = 1e-11 * np.maximum(fs, 1e-300)

    x = np.where(
        np.abs(fa) <= ftol, a, np.where(np.abs(fb) <= ftol, b, 0.5 * (a + b))
    )
    act = (np.abs(fa) > ftol) & (np.abs(fb) > ftol) & ((b - a) > xtol)
    for _ in range(max_iter):
        if not np.any(act):
            break
        idx = np.nonzero(act)[0]
        xa, aa, ba, faa = x[idx], a[idx], b[idx], fa[idx]
        fx = f_idx(idx, xa)
        conv = (np.abs(fx) <= ftol[idx]) | ((ba - aa) <= xtol[idx])
        if np.any(conv):
            ci, xc, fxc = idx[conv], xa[conv], fx[conv]
            dfx = df_idx(ci, xc)
            ok = np.abs(dfx) > 0.0
            xp = np.where(ok, xc - fxc / np.where(ok, dfx, 1.0), xc)
            x[ci] = np.where((xp >= a[ci]) & (xp <= b[ci]), xp, xc)
            act[ci] = False
        if not np.any(rem := ~conv):
            break
        ri, xr, fxr, ar, br, far = (
            idx[rem], xa[rem], fx[rem], aa[rem], ba[rem], faa[rem]
        )
        sa = (far > 0.0) == (fxr > 0.0)
        ar, far, br = np.where(sa, xr, ar), np.where(
            sa, fxr, far
        ), np.where(~sa, xr, br)
        a[ri], fa[ri], b[ri] = ar, far, br
        dfx = df_idx(ri, xr)
        vn = np.abs(dfx) > 0.0
        dx = np.where(vn, fxr / np.where(vn, dfx, 1.0), np.inf)
        xn = xr - dx
        sc = vn & (np.abs(dx) <= xtol[ri]) & (np.abs(fxr) <= sftol[ri])
        x[ri] = np.where(
            sc, np.clip(xn, ar, br),
            np.where((xn > ar) & (xn < br), xn, 0.5 * (ar + br))
        )
        if np.any(sc):
            act[ri[sc]] = False
    return x


def _solve_1d_root_vec(
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-15,
    max_iter: int = 60,
) -> np.ndarray:
    return _solve_1d_root_indexed(
        lambda _i, x: f(x), lambda _i, x: df(x), lo, hi, tol=tol, max_iter=max_iter
    )


def _solve_1d_root_secant_indexed(
    f_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iter: int = 40,
) -> np.ndarray:
    a, b = lo.astype(np.float64, copy=True), hi.astype(np.float64, copy=True)
    if (n_tot := len(a)) == 0:
        return a
    all_i = np.arange(n_tot)
    fa, fb = f_idx(all_i, a), f_idx(all_i, b)
    xs = np.maximum(np.abs(b - a), np.abs(a) + np.abs(b))
    fs = np.maximum(np.abs(fa), np.abs(fb))
    ftol, xtol, dtol = tol * np.maximum(
        fs, 1e-300
    ), tol * np.maximum(xs, 1e-300), 1e-30 * np.maximum(fs, 1e-300)
    faw, fbw, lside = fa.copy(), fb.copy(), np.zeros(n_tot, dtype=np.int8)
    xb = np.where(np.abs(fa) <= np.abs(fb), a, b)
    fb_best = np.minimum(np.abs(fa), np.abs(fb))
    act = ((b - a) > xtol) & (fb_best > ftol)
    for it in range(max_iter):
        if not np.any(act):
            break
        idx = np.nonzero(act)[0]
        aa, ba = a[idx], b[idx]
        span, mid = ba - aa, 0.5 * (aa + ba)
        if it % 6 == 5:
            xa = mid
        else:
            den = fbw[idx] - faw[idx]
            gd = np.abs(den) > dtol[idx]
            xs_c = np.where(gd, aa - faw[idx] * span / np.where(gd, den, 1.0), mid)
            xa = np.where(
                (xs_c > aa + 0.02 * span) & (xs_c < ba - 0.02 * span), xs_c, mid
            )
        fx = f_idx(idx, xa)
        afx = np.abs(fx)
        bet = afx < fb_best[idx]
        xb[idx], fb_best[idx] = np.where(bet, xa, xb[idx]), np.where(
            bet, afx, fb_best[idx]
        )
        sa = (fa[idx] > 0.0) == (fx > 0.0)
        sb, ls = ~sa, lside[idx]
        a[idx], fa[idx] = np.where(sa, xa, aa), np.where(sa, fx, fa[idx])
        faw[idx] = np.where(
            sa, fx, np.where(sb & (ls == 1), 0.5 * faw[idx], faw[idx])
        )
        b[idx], fb[idx] = np.where(sb, xa, ba), np.where(sb, fx, fb[idx])
        fbw[idx] = np.where(
            sb, fx, np.where(sa & (ls == -1), 0.5 * fbw[idx], fbw[idx])
        )
        lside[idx] = np.where(sa, -1, 1)
        act[idx] = ((b[idx] - a[idx]) > xtol[idx]) & (fb_best[idx] > ftol[idx])
    return xb


def _solve_1d_root_secant_vec(
    f: Callable[[np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iter: int = 40,
) -> np.ndarray:
    return _solve_1d_root_secant_indexed(
        lambda _i, x: f(x), lo, hi, tol=tol, max_iter=max_iter
    )


def _solve_1d_root_secant_2d(
    f2: Callable[[np.ndarray, np.ndarray], np.ndarray],
    u_fixed: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iter: int = 40,
) -> np.ndarray:
    return _solve_1d_root_secant_indexed(
        lambda idx, x: f2(u_fixed[idx], x), lo, hi, tol=tol, max_iter=max_iter
    )


def _find_1d_roots_with_extrema_vec(
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n_scan: int = 12,
) -> list[float]:
    xs = np.linspace(a, b, n_scan + 1)
    dfs = df(xs)
    cands = [float(xs[0])]
    if (ds := float(np.max(np.abs(dfs)))) > 0.0:
        sc = np.nonzero(
            (dfs[:-1] * dfs[1:] < 0.0)
            & (np.maximum(np.abs(dfs[:-1]), np.abs(dfs[1:])) > 1e-12 * ds)
        )[0]
        if len(sc):
            cands.extend(
                float(v)
                for v in _solve_1d_root_secant_vec(
                    df, xs[sc], xs[sc + 1], tol=1e-8, max_iter=16
                )
            )
    cands.extend(float(v) for v in xs[1:])
    grid = np.array(sorted(cands), dtype=np.float64)
    fg = f(grid)
    sc = np.nonzero(fg[:-1] * fg[1:] <= 0.0)[0]
    if len(sc) == 0:
        return []
    return [float(r) for r in _solve_1d_root_vec(
        f, df, grid[sc], grid[sc + 1]
    ) if a < r < b]


def _sinh_1d_split(
    a: float, b: float, c: float, sc: float, *, n_per: int = 10,
    sinh_div: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    g_s, w_s = _cached_leggauss(n_per)
    t_01, wt_01 = 0.5 * (g_s + 1.0), 0.5 * w_s
    xs, ws = [], []
    for sign, span in ((-1.0, c - a), (1.0, b - c)):
        if span <= 1.0e-15:
            continue
        um = math.asinh(span / sc)
        n_sub = max(1, math.ceil(um / sinh_div))
        du = um / float(n_sub)
        u = (np.arange(
            n_sub, dtype=np.float64
        )[:, None] * du + du * t_01[None, :]).ravel()
        xs.append(c + sign * sc * np.sinh(u))
        ws.append(sc * np.cosh(u) * np.tile(du * wt_01, n_sub))
    if not xs:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.concatenate(xs), np.concatenate(ws)


def _sinh_1d_bucketed(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    x_star: float,
    delta_arr: np.ndarray,
    *,
    n_per: int = 14,
    ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(a_arr) == 0:
        return np.empty(0, np.int64), np.empty(
            0, np.float64
        ), np.empty(0, np.float64)
    spans = b_arr - a_arr
    d_out = np.maximum(np.maximum(a_arr - x_star, 0.0), x_star - b_arr)
    deff = np.maximum(
        np.maximum(delta_arr, 0.5 * d_out), 1e-12 * np.maximum(spans, 1e-300)
    )
    valid = spans > 0.0
    plain = valid & (deff >= 0.9 * spans)
    sinh_m = valid & ~plain
    t_gl, w_gl = _cached_leggauss(n_per)
    r_p, x_p, w_p = [], [], []

    if np.any(plain):
        ip = np.nonzero(plain)[0]
        hs, mid = 0.5 * spans[ip], 0.5 * (a_arr[ip] + b_arr[ip])
        r_p.append(np.repeat(ip, n_per))
        x_p.append((mid[:, None] + hs[:, None] * t_gl[None, :]).ravel())
        w_p.append((hs[:, None] * w_gl[None, :]).ravel())

    if np.any(sinh_m):
        is_ = np.nonzero(sinh_m)[0]
        a_s, b_s, d_s = a_arr[is_], b_arr[is_], deff[is_]
        slo, shi = np.arcsinh((a_s - x_star) / d_s), np.arcsinh((b_s - x_star) / d_s)
        strad = (slo < -0.25) & (shi > 0.25)
        n1a = np.where(
            strad, np.maximum(1, np.ceil(-slo / ds_max).astype(np.int64)), 0
        )
        n2a = np.where(
            strad,
            np.maximum(1, np.ceil(shi / ds_max).astype(np.int64)),
            np.maximum(1, np.ceil((shi - slo) / ds_max).astype(np.int64)),
        )
        tu, wh = 0.5 * (t_gl + 1.0), 0.5 * w_gl

        def _emit(il, lov, hiv, ns, al, bl, dl) -> None:
            ds = (hiv - lov) / float(ns)
            offs = np.arange(ns, dtype=np.float64)[None, :, None]
            sp = (lov[
                :, None, None
            ] + ds[:, None, None] * (offs + tu[None, None, :])).reshape(len(il), -1)
            ws = np.broadcast_to(
                ds[:, None, None] * wh[None, None, :], (len(il), ns, n_per)
            ).reshape(len(il), -1)
            r_p.append(np.repeat(il, ns * n_per))
            x_p.append(np.clip(
                x_star + dl[:, None] * np.sinh(sp), al[:, None], bl[:, None]
            ).ravel())
            w_p.append((ws * dl[:, None] * np.cosh(sp)).ravel())

        for ns in np.unique(n2a[~strad]):
            sub = (~strad) & (n2a == ns)
            _emit(
                is_[sub], slo[sub], shi[sub], int(ns), a_s[sub], b_s[sub], d_s[sub]
            )
        if np.any(strad):
            si = np.nonzero(strad)[0]
            for n1 in np.unique(n1a[si]):
                sub = si[n1a[si] == n1]
                _emit(
                    is_[sub], slo[sub], np.zeros(len(sub)), int(n1), a_s[sub],
                    b_s[sub], d_s[sub]
                )
            for n2 in np.unique(n2a[si]):
                sub = si[n2a[si] == n2]
                _emit(
                    is_[sub], np.zeros(len(sub)), shi[sub], int(n2), a_s[sub],
                    b_s[sub], d_s[sub]
                )

    if not r_p:
        return np.empty(0, np.int64), np.empty(
            0, np.float64
        ), np.empty(0, np.float64)
    return np.concatenate(r_p), np.concatenate(x_p), np.concatenate(w_p)


def _sinh_1d_composite_scalar(
    a: float, b: float, x_star: float, delta: float, *, n_per: int = 14,
    ds_max: float = 2.4
) -> tuple[np.ndarray, np.ndarray]:
    if b <= a:
        return np.empty(0, np.float64), np.empty(0, np.float64)
    _, x, w = _sinh_1d_bucketed(
        np.array([a], np.float64), np.array([b], np.float64),
        x_star, np.array([max(float(delta), 1e-13 * (b - a))], np.float64),
        n_per=n_per, ds_max=ds_max,
    )
    return x, w


def _duffy_rect_quadrature(
    u0: float, u1: float, v0: float, v1: float, u_star: float, v_star: float,
    n_duffy: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 8-right-triangle polar-sinh Duffy rule on ``[u0, u1] x [v0, v1]``."""
    t, w = _cached_leggauss(n_duffy)
    s_ref, ws_ref = 0.5 * (t + 1.0), 0.5 * w
    u_side, v_side = max(u1 - u0, 1e-30), max(v1 - v0, 1e-30)
    du_tol = max(1e-13 * u_side, 1e-13 * max(abs(u0), abs(u1)))
    dv_tol = max(1e-13 * v_side, 1e-13 * max(abs(v0), abs(v1)))
    area_tol = 1e-26 * u_side * v_side
    us, vs, ws = [], [], []
    for du, dv, su, sv in (
        (u1 - u_star, v1 - v_star, 1.0, 1.0),
        (u_star - u0, v1 - v_star, -1.0, 1.0),
        (u_star - u0, v_star - v0, -1.0, -1.0),
        (u1 - u_star, v_star - v0, 1.0, -1.0),
    ):
        if du <= du_tol or dv <= dv_tol or du * dv <= area_tol:
            continue
        for leg, other, swap in ((du, dv, False), (dv, du, True)):
            em = math.asinh(other / leg)
            eta, weta = em * s_ref, em * ws_ref
            sh, ch = np.sinh(eta), np.cosh(eta)
            w_tri = (ws_ref * s_ref)[:, None] * (leg * leg * ch * weta)[None, :]
            a_c = (s_ref * leg)[:, None] * np.ones_like(eta)[None, :]
            b_c = (s_ref * leg)[:, None] * sh[None, :]
            if not swap:
                us.append((u_star + su * a_c).ravel())
                vs.append((v_star + sv * b_c).ravel())
            else:
                us.append((u_star + su * b_c).ravel())
                vs.append((v_star + sv * a_c).ravel())
            ws.append(w_tri.ravel())
    if not ws:
        e = np.empty(0, np.float64)
        return e, e, e
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)


@lru_cache(maxsize=8)
def _canonical_self_panel_duffy_rule(
    panel_order: int, duffy_order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p, nd = int(panel_order), int(duffy_order)
    p2, nseg = p * p, nd * nd
    nq = 8 * nseg
    g_p, _ = _cached_leggauss(p)
    gu, gv = np.meshgrid(g_p, g_p, indexing="ij")
    xi0, eta0 = gu.ravel(), gv.ravel()
    g_d, w_d = _cached_leggauss(nd)
    t01, wt01 = 0.5 * (g_d + 1.0), 0.5 * w_d
    xi_a, eta_a, rw_a = np.empty((p2, nq)), np.empty((p2, nq)), np.empty((p2, nq))
    specs = (
        (1, -1.0, eta0 + 1.0, xi0), (1, 1.0, 1.0 - eta0, xi0),
        (0, -1.0, xi0 + 1.0, eta0), (0, 1.0, 1.0 - xi0, eta0)
    )
    si = 0
    for fax, fv, dp, cp in specs:
        for sgn, span in ((-1.0, cp + 1.0), (1.0, 1.0 - cp)):
            sl = slice(si * nseg, (si + 1) * nseg)
            si += 1
            um = np.arcsinh(span / dp)
            us = um[:, None] * t01[None, :]
            sv = cp[:, None] + sgn * dp[:, None] * np.sinh(us)
            sw = dp[:, None] * np.cosh(us) * (um[:, None] * wt01[None, :])
            r3 = t01[None, :, None]
            w3 = dp[:, None, None] * (t01 * wt01)[None, :, None] * sw[:, None, :]
            ex, ey = (
                sv[:, None, :], np.full_like(sv[:, None, :], fv)
            ) if fax == 1 else (np.full((p2, 1, nd), fv), sv[:, None, :])
            xi_a[:, sl] = (xi0[
                :, None, None
            ] + r3 * (ex - xi0[:, None, None])).reshape(p2, nseg)
            eta_a[:, sl] = (eta0[
                :, None, None
            ] + r3 * (ey - eta0[:, None, None])).reshape(p2, nseg)
            rw_a[:, sl] = w3.reshape(p2, nseg)
    lu = _lagrange_matrix_1d(g_p, xi_a.ravel()).reshape(p2, nq, p)
    lv = _lagrange_matrix_1d(g_p, eta_a.ravel()).reshape(p2, nq, p)
    for arr in (xi_a, eta_a, rw_a, lu, lv):
        arr.setflags(write=False)
    return xi_a, eta_a, rw_a, lu, lv


def _build_periodic_duffy_rule(
    n_r: int = 16,
    n_a: int = 16,
    *,
    a_th_breaks: list[float] | None = None,
    a_phi_breaks: list[float] | None = None,
    r_breaks: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rq, wr = _composite_gl([0.0, 0.35, 1.0] if r_breaks is None else r_breaks, n_r)
    ap, wap = _composite_gl(
        [-1.0, 0.0, 1.0] if a_phi_breaks is None else a_phi_breaks, n_a
    )
    at, wat = _composite_gl(
        [-1.0, -0.25, 0.25, 1.0] if a_th_breaks is None else a_th_breaks, n_a
    )
    rr1, aa1 = np.meshgrid(rq, ap, indexing="ij")
    rr2, aa2 = np.meshgrid(rq, at, indexing="ij")
    r1f, a1f, r2f, a2f = rr1.ravel(), aa1.ravel(), rr2.ravel(), aa2.ravel()
    w1 = (math.pi**2) * np.outer(wr * rq, wap).ravel()
    w2 = (math.pi**2) * np.outer(wr * rq, wat).ravel()
    dphi = np.concatenate([
        math.pi * r1f, -math.pi * r1f, math.pi * r2f * a2f, math.pi * r2f * a2f
    ])
    dth = np.concatenate([
        math.pi * r1f * a1f, math.pi * r1f * a1f, math.pi * r2f, -math.pi * r2f
    ])
    return dphi, dth, np.concatenate([w1, w1, w2, w2])
