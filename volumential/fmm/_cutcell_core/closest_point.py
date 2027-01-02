# SPDX-License-Identifier: MIT
"""Closest-point projections, batched torus Newton, and foot-point validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy import arange, arctan2, asarray, hypot, maximum as mx, nonzero, where
from numpy.linalg import norm

from . import domains as _cd
from .domains import SmoothDomain3D


_FP64_UNIT_ROUNDOFF: float = 2.0**-53

def position_rounding_slack(
    d2: np.ndarray | float, eta_x: np.ndarray | float
) -> np.ndarray:
    """Return twice the float64 rounding bound on a squared distance *d2*."""
    u = _FP64_UNIT_ROUNDOFF
    s = np.sqrt(mx(asarray(d2, float), 0.0)) * (1.0 + 4.0 * u) + eta_x
    return 2.02 * (2.0 * eta_x * s + eta_x * eta_x + 6.0 * u * (s + eta_x) ** 2)

def _solve_2x2_metric_abs_eig_step(a11, a12, a22, e11, e12, e22, g1, g2):
    e11s = mx(e11, 1e-300)
    l1 = np.sqrt(e11s)
    l2, l3 = e12 / l1, np.sqrt(mx(e22 - (e12 / l1) ** 2, 1e-300))
    b11, b12 = a11 / e11s, (a12 / l1 - a11 / e11s * l2) / l3
    b22 = (a22 - 2 * l2 * a12 / l1 + l2 * l2 * b11) / (l3 * l3)
    th = 0.5 * arctan2(2 * b12, b11 - b22)
    cq, sq = np.cos(th), np.sin(th)
    la = b11 * cq * cq + 2 * b12 * cq * sq + b22 * sq * sq
    lb = b11 * sq * sq - 2 * b12 * cq * sq + b22 * cq * cq
    y1, y2 = g1 / l1, (g2 - l2 * g1 / l1) / l3
    z1 = (cq * y1 + sq * y2) / mx(np.abs(la), 1e-9)
    z2 = (cq * y2 - sq * y1) / mx(np.abs(lb), 1e-9)
    dv = (sq * z1 + cq * z2) / l3
    return ((cq * z1 - sq * z2) - l2 * dv) / l1, dv

@lru_cache(maxsize=32)
def _sample_surface_param_cached(surf_param, n_per_axis: int) -> np.ndarray:
    t1 = (arange(int(n_per_axis), dtype=float) + 0.5) / float(n_per_axis)
    uu, vv = np.meshgrid(t1, t1, indexing="ij")
    arr = asarray(surf_param(uu.ravel(), vv.ravel())[0], float).copy()
    arr.setflags(write=False)
    return arr

def _as_pts3(arr, name: str) -> np.ndarray:
    p = asarray(arr, float)
    if p.ndim == 1 and p.shape[0] == 3:
        return p[None]
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (n, 3); got {p.shape}")
    return p

def _nrm1(x: np.ndarray) -> np.ndarray:
    return norm(x, axis=1)

def _dot1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=1)

def _nz(a: np.ndarray) -> np.ndarray:
    return mx(a, 1e-300)

@dataclass(frozen=True)
class ClosestPointValidationReport:
    """Structured diagnostic report for closest-point / foot-point validation."""

    valid: bool
    n_targets: int
    on_surface_ok: bool
    orthogonality_ok: bool
    global_min_ok: bool
    sign_ok: bool
    global_min_checked: bool
    max_surface_residual: float
    max_phi_residual: float
    max_parametric_residual: float
    max_orthogonality_residual: float
    max_global_excess: float
    max_sign_violation: float
    failing_indices: tuple[int, ...]
    surface_failing_indices: tuple[int, ...]
    orthogonality_failing_indices: tuple[int, ...]
    global_min_failing_indices: tuple[int, ...]
    sign_failing_indices: tuple[int, ...]
    message: str

def validate_closest_points(
    targets: np.ndarray, foot_points: np.ndarray, domain: Any, *,
    normals: np.ndarray | None = None, surface_nodes: np.ndarray | None = None,
    parametric_uv: np.ndarray | None = None, sample_surface_if_missing: bool = True,
    n_surface_samples_per_axis: int = 24, tol_surf: float = 1e-10,
    tol_orth: float = 1e-10, tol_orth_abs: float = 1e-14, tol_global: float = 1e-3,
    tol_global_abs: float = 1e-10, tol_sign: float = 1e-7, dist_eps: float = 1e-13,
    phi_eps: float = 1e-14, raise_on_failure: bool = True,
) -> ClosestPointValidationReport:
    """Independently validate closest-point / foot-point projections on *domain*."""
    tgts, fps = _as_pts3(targets, "targets"), _as_pts3(foot_points, "foot")
    tols = (tol_surf, tol_orth, tol_orth_abs, tol_global, tol_global_abs,
            tol_sign, dist_eps, phi_eps)
    if fps.shape != tgts.shape or n_surface_samples_per_axis < 2 or any(
        v < 0.0 or not math.isfinite(v) for v in tols
    ):
        raise ValueError("invalid shapes or tolerances for validate_closest_points")
    n_pts, sp_fn = len(tgts), domain.surface_parametrization
    nrm_in = None if normals is None else _as_pts3(normals, "normals")
    if nrm_in is not None and nrm_in.shape != tgts.shape:
        raise ValueError(f"normals shape {nrm_in.shape} != targets {tgts.shape}")
    uv_in = None
    if parametric_uv is not None:
        if sp_fn is None:
            raise ValueError("parametric_uv requires domain.surface_parametrization")
        uv = asarray(parametric_uv, float)
        uv_in = uv[None] if (uv.ndim == 1 and uv.shape[0] == 2) else uv
        if uv_in.shape != (n_pts, 2):
            raise ValueError(f"parametric_uv shape {uv_in.shape} incompatible")
    ref = None
    if surface_nodes is not None:
        ref = _as_pts3(surface_nodes, "surface_nodes")
        if not len(ref) or not bool(np.all(np.isfinite(ref))):
            raise ValueError("surface_nodes must be non-empty and finite")
    elif sample_surface_if_missing and sp_fn is not None:
        ref = _sample_surface_param_cached(sp_fn, int(n_surface_samples_per_axis))
    if n_pts == 0:
        return ClosestPointValidationReport(
            True, 0, True, True, True, True, ref is not None,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (), (), (), (), (), "ok",
        )
    fin = np.all(np.isfinite(tgts), 1) & np.all(np.isfinite(fps), 1)
    for opt in (nrm_in, uv_in):
        if opt is not None:
            fin &= np.all(np.isfinite(opt), 1)
    ts, fs = where(fin[:, None], tgts, 0.0), where(fin[:, None], fps, 0.0)
    span = float((domain.bbox_max - domain.bbox_min).max())
    ds = 0.5 * span if math.isfinite(span) and span > 0 else 1.0
    cn, e64 = mx(_nrm1(ts), _nrm1(fs)), 2.0 * _FP64_UNIT_ROUNDOFF
    cs, slim, deps = mx(cn, ds), tol_surf * ds + 64 * e64 * cn, dist_eps * ds
    peps, gabs = phi_eps * ds + 16 * e64 * cn, tol_global_abs * ds + 64 * e64 * cn
    pfp, gfp = domain.phi(fs), domain.grad_phi(fs)
    gm, pabs = _nrm1(gfp), where(fin, np.abs(pfp), np.inf)
    gok = gm >= 1e-30
    sres = where(fin & gok, np.abs(pfp) / _nz(gm), np.inf)
    pres, sfail = np.zeros(n_pts), (~fin) | (~np.isfinite(sres)) | (sres > slim)
    if uv_in is not None and sp_fn is not None:
        uvs = where(fin[:, None], uv_in, 0.0)
        pres = where(fin, _nrm1(fs - sp_fn(uvs[:, 0], uvs[:, 1])[0]), np.inf)
        sfail |= (~np.isfinite(pres)) | (pres > slim)
    ndom = gfp / _nz(gm[:, None])
    if nrm_in is None:
        nhat, nok, nal = ndom, gok, np.zeros(n_pts)
    else:
        nm = _nrm1(ns := where(fin[:, None], nrm_in, 0.0))
        nhat, nok = ns / _nz(nm[:, None]), (nm >= 1e-30) & gok
        nal = where(fin & nok, mx(0, 1 - _dot1(nhat, ndom)), np.inf)
    diff = ts - fs
    dist, pn = _nrm1(diff), _dot1(diff, nhat)
    tn, ao = _nrm1(diff - pn[:, None] * nhat), fin & (dist > deps)
    orel = where(fin, where(ao, tn / _nz(dist), 0.0), np.inf)
    ofail = (~fin) | (ao & ((~nok) | (tn > tol_orth * dist + tol_orth_abs * cs)))
    if ref is not None:
        mnd = np.empty(n_pts)
        for s0 in range(0, n_pts, 128):
            d = ts[s0 : s0 + 128, None] - ref[None]
            mnd[s0 : s0 + 128] = np.sqrt(mx(np.min(np.sum(d * d, 2), 1), 0.0))
        gfail = (~fin) | (dist > (1 + tol_global) * mnd + gabs)
        gex = where(fin, mx(0.0, (dist - mnd) / mx(mnd, mx(gabs, 1e-30))), np.inf)
    else:
        gfail, gex = np.zeros(n_pts, bool), np.zeros(n_pts)
    sest = domain.phi(ts) / _nz(_nrm1(domain.grad_phi(ts)))
    isi, ise, stol = ao & (sest < -peps), ao & (sest > peps), (
        tol_sign * dist + tol_orth_abs * cs
    )
    sv = where(isi, mx(0, pn), 0) + where(ise, mx(0, -pn), 0)
    sgr = where(fin, mx(where(isi | ise, sv / _nz(dist), 0.0), nal), np.inf)
    sgfail = (~fin) | (isi & (~nok | (pn > stol))) | (ise & (~nok | (pn < -stol)))
    if nrm_in is not None:
        sgfail |= (~nok) | (nal > max(tol_sign, 1e-7))
    si, oi, gi, sgi = (
        tuple(int(i) for i in nonzero(m)[0]) for m in (sfail, ofail, gfail, sgfail)
    )
    ai = tuple(int(i) for i in nonzero(sfail | ofail | gfail | sgfail)[0])
    ms, mp, mpar, mo, mg, msg = (
        float(np.max(a)) for a in (sres, pabs, pres, orel, gex, sgr)
    )
    msg_s = "ok" if not ai else (
        f"Closest-point validation failed on {domain.name!r} "
        f"({len(ai)}/{n_pts}, first={ai[:8]}): " + "; ".join(
            f"{lb} (max={mv:.3e} > tol={tl:.1e}, count={len(ix)})"
            for lb, ix, mv, tl in (
                ("on_surface", si, max(ms, mpar), tol_surf),
                ("orthogonality", oi, mo, tol_orth),
                ("global_min", gi, mg, tol_global), ("sign", sgi, msg, tol_sign),
            ) if ix
        )
    )
    rep = ClosestPointValidationReport(
        not ai, n_pts, not si, not oi, not gi, not sgi, ref is not None,
        ms, mp, mpar, mo, mg, msg, ai, si, oi, gi, sgi, msg_s,
    )
    if ai and raise_on_failure:
        raise ValueError(msg_s)
    return rep

@lru_cache(maxsize=16)
def _torus_coarse_seed_grid(rm, r0, amp, m, n, ctr):
    np_, nt = max(24, 6 * abs(int(m))), max(16, 6 * abs(int(n)))
    pf, tf = (g.ravel() for g in np.meshgrid(
        (arange(np_, dtype=float) + 0.5) * (2 * math.pi / np_),
        (arange(nt, dtype=float) + 0.5) * (2 * math.pi / nt), indexing="ij",
    ))
    pts = _cd._eval_torus_surface(pf, tf, rm, r0, amp, m, n, asarray(ctr, float))[0]
    for a in (pts, pf, tf):
        a.setflags(write=False)
    return pts, pf, tf

def _refine_torus_newton_batch(tgts, phi0, th0, rm, r0, amp, m, n, ctr):
    """Vectorized 2D Newton + abs-eig fallback on a batch of torus seeds."""
    tp = 2.0 * math.pi
    pc, tc = asarray(phi0, float) % tp, asarray(th0, float) % tp
    tgts, gs = asarray(tgts, float), max(rm, r0, 1.0)
    cs = mx(max(gs, float(norm(ctr))), _nrm1(tgts))
    def _ev(p, t):
        return _cd._eval_torus_surface_deriv2(p, t, rm, r0, amp, m, n, ctr)
    def _conv(g1, g2, q):
        return hypot(g1, g2) <= 1e-13 * mx(np.sqrt(mx(q, 0.0)), 1e-14) * gs
    x_c, n_c, *_ = _ev(pc, tc)
    q_c = _dot1(x_c - tgts, x_c - tgts)
    def _pass(mask, iters, abs_eig):
        done = ~mask
        for _ in range(iters):
            if not len(act := nonzero(~done)[0]):
                break
            x, nrm, xp, xt, xpp, xpt, xtt = _ev(pc[act], tc[act])
            d = x - tgts[act]
            x_c[act], n_c[act], q_c[act] = x, nrm, (qc := _dot1(d, d))
            conv = _conv(g1 := _dot1(d, xp), g2 := _dot1(d, xt), qc)
            done[act[conv]] = True
            if not np.any(rem := ~conv):
                break
            ai = act[rem]
            d, xp, xt, xpp, xpt, xtt = (a[rem] for a in (d, xp, xt, xpp, xpt, xtt))
            g1, g2, qc = g1[rem], g2[rem], qc[rem]
            e11, e12, e22 = _dot1(xp, xp), _dot1(xp, xt), _dot1(xt, xt)
            h11, h12, h22 = e11 + _dot1(d, xpp), e12 + _dot1(d, xpt), (
                e22 + _dot1(d, xtt)
            )
            xp2, xt2 = mx(e11, 1e-12), mx(e22, 1e-12)
            if abs_eig:
                dp, dt = _solve_2x2_metric_abs_eig_step(
                    h11, h12, h22, xp2, e12, xt2, -g1, -g2
                )
            else:
                det = h11 * h22 - h12 * h12
                gd = (h11 > 0) & (det > 1e-14 * (h11 * h22 + 1e-30))
                ds = where(gd, det, 1.0)
                dp = where(gd, -(h22 * g1 - h12 * g2) / ds, -g1 / xp2)
                dt = where(gd, -(-h12 * g1 + h11 * g2) / ds, -g2 / xt2)
                bad = dp * g1 + dt * g2 >= 0.0
                dp, dt = where(bad, -g1 / xp2, dp), where(bad, -g2 / xt2, dt)
            fac = where((sc := mx(np.abs(dp), np.abs(dt))) > 0.35,
                        0.35 / mx(sc, 1e-30), 1.0)
            dp, dt = dp * fac, dt * fac
            sm = mx(np.abs(dp), np.abs(dt))
            eq = position_rounding_slack(
                qc, 16 * _FP64_UNIT_ROUNDOFF * mx(cs[ai], 1e-30)
            )
            acc, alpha = np.zeros(len(ai), bool), np.ones(len(ai), float)
            for _ in range(10):
                if not len(pend := nonzero(~acc)[0]):
                    break
                pi = ai[pend]
                pn = (pc[pi] + alpha[pend] * dp[pend]) % tp
                tn = (tc[pi] + alpha[pend] * dt[pend]) % tp
                xn, nn, *_ = _ev(pn, tn)
                qn = _dot1(xn - tgts[pi], xn - tgts[pi])
                if np.any(ok := qn <= qc[pend] + eq[pend]):
                    oi = pi[ok]
                    pc[oi], tc[oi] = pn[ok], tn[ok]
                    x_c[oi], n_c[oi], q_c[oi] = xn[ok], nn[ok], qn[ok]
                    acc[pend[ok]] = True
                alpha[pend[~ok]] *= 0.5
            done[ai[(~acc) | (alpha * sm < 1e-14)]] = True
        x, nrm, xp, xt, *_ = _ev(pc, tc)
        d = x - tgts
        x_c[:], n_c[:], q_c[:] = x, nrm, (qc := _dot1(d, d))
        return _conv(_dot1(d, xp), _dot1(d, xt), qc)
    if not bool(np.all(ok1 := _pass(np.ones(len(pc), bool), 24, False))):
        _pass(~ok1, 32, True)
    return x_c, n_c, pc, tc, q_c

def _project_torus_closest_point_batch(
    targets, major_radius, minor_radius, wave_amp, m, n, center, *,
    seed_pts=None, seed_phi=None, seed_theta=None, tie_break_points=None,
):
    """Vectorized closest-point projection onto a smooth or wavy torus."""
    tgts = np.atleast_2d(asarray(targets, float))
    c, tp, nt = asarray(center, float), 2.0 * math.pi, len(tgts)
    if nt == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    if abs(wave_amp) == 0.0:
        d = tgts - c[None]
        rho, pc = hypot(d[:, 0], d[:, 1]), arctan2(d[:, 1], d[:, 0]) % tp
        if np.any(deg := rho < 1e-14):
            pc = pc.copy()
            if tie_break_points is not None:
                tb = np.atleast_2d(asarray(tie_break_points, float)) - c[None]
                pc[deg] = where(
                    hypot(tb[deg, 0], tb[deg, 1]) > 1e-14,
                    arctan2(tb[deg, 1], tb[deg, 0]) % tp, 0.0,
                )
            else:
                pc[deg] = 0.0
        xi = rho - major_radius
        tc = where(hypot(xi, d[:, 2]) < 1e-14, 0.0, arctan2(d[:, 2], xi) % tp)
        pts, nrms, *_ = _cd._eval_torus_surface_deriv2(
            pc, tc, major_radius, minor_radius, 0.0, 0, 0, c
        )
        return pts, nrms, pc, tc
    sp, sph, sth = (
        _torus_coarse_seed_grid(
            major_radius, minor_radius, wave_amp, m, n, tuple(map(float, c))
        ) if (seed_pts is None or seed_phi is None or seed_theta is None)
        else (seed_pts, seed_phi, seed_theta)
    )
    k6, top = min(6, len(sp)), np.empty((nt, min(6, len(sp))), np.int64)
    for s0 in range(0, nt, 256):
        sl = slice(s0, min(s0 + 256, nt))
        top[sl] = np.argpartition(
            np.sum((tgts[sl, None] - sp[None]) ** 2, 2), k6 - 1, axis=1
        )[:, :k6]
    xo, no, pco, tco, qco = _refine_torus_newton_batch(
        np.repeat(tgts, k6, 0), sph[top.ravel()], sth[top.ravel()],
        major_radius, minor_radius, wave_amp, m, n, c,
    )
    xo, no = xo.reshape(nt, k6, 3), no.reshape(nt, k6, 3)
    pco, tco, qco = pco.reshape(nt, k6), tco.reshape(nt, k6), qco.reshape(nt, k6)
    best, rows = np.argmin(qco, axis=1), arange(nt)
    if tie_break_points is not None:
        tb = np.atleast_2d(asarray(tie_break_points, float))
        qmin = qco[rows, best]
        tied = np.abs(qco - qmin[:, None]) <= 1e-13 * mx(qmin[:, None], 1.0)
        best = np.argmin(
            where(tied, np.sum((xo - tb[:, None]) ** 2, 2), np.inf), axis=1
        )
    return xo[rows, best], no[rows, best], pco[rows, best], tco[rows, best]

def _project_general_kkt_newton(target, seed, domain: SmoothDomain3D) -> np.ndarray:
    tgt = asarray(target, float)
    span = float((domain.bbox_max - domain.bbox_min).max())
    sc = max(0.5 * span if (math.isfinite(span) and span > 0) else 1.0, 1.0)
    cs, efd, ee = max(sc, float(norm(tgt))), 1e-6 * sc, np.eye(3) * (1e-6 * sc)
    def _proj(xv, iters=8):
        xp = xv.copy()
        for _ in range(iters):
            pv, gv = float(domain.phi(xp[None])[0]), domain.grad_phi(xp[None])[0]
            if (g2 := float(np.dot(gv, gv))) < 1e-60 or abs(
                pv
            ) <= 1e-14 * sc * math.sqrt(g2):
                break
            xp -= np.clip(pv / g2, -0.5 * sc, 0.5 * sc) * gv
        return xp
    def _kkt(xv):
        pv, gv = float(domain.phi(xv[None])[0]), domain.grad_phi(xv[None])[0]
        g2 = max(float(np.dot(gv, gv)), 1e-60)
        lam = -float(np.dot(xv - tgt, gv)) / g2
        return np.append((xv - tgt) + lam * gv, pv), lam, gv, g2
    x = _proj(asarray(seed, float), 10)
    for _ in range(30):
        rv, lam, gv, g2 = _kkt(x)
        gn, dist = math.sqrt(g2), float(norm(x - tgt))
        if abs(rv[3]) <= 1e-13 * sc * gn and norm(rv[:3]) <= 1e-12 * max(
            dist, 1e-14
        ):
            break
        dg = (domain.grad_phi(x[None] + ee) - domain.grad_phi(x[None] - ee)) / (
            2 * efd
        )
        jm = np.zeros((4, 4))
        jm[:3, :3] = np.eye(3) + lam * 0.5 * (dg + dg.T)
        jm[:3, 3], jm[3, :3] = gv, gv
        try:
            dx = np.linalg.solve(jm, -rv)[:3]
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(jm, -rv, rcond=1e-12)[0][:3]
        if (dn := float(norm(dx))) > 0.35 * sc:
            dx *= (0.35 * sc) / dn
        rc, alpha, moved = float(norm(rv[:3]) + abs(rv[3]) / gn), 1.0, False
        for _ in range(8):
            rt, _, _, g2t = _kkt(x + alpha * dx)
            if float(norm(rt[:3]) + abs(rt[3]) / math.sqrt(g2t)) < (
                1.0 - 1e-4 * alpha
            ) * rc:
                x, moved = x + alpha * dx, True
                break
            alpha *= 0.5
        if not moved:
            qc, nh = float(np.dot(x - tgt, x - tgt)), gv / gn
            tg = (x - tgt) - float(np.dot(x - tgt, nh)) * nh
            if float(norm(tg)) <= 1e-13 * max(dist, 1e-14):
                break
            eq = float(position_rounding_slack(
                qc, 16 * _FP64_UNIT_ROUNDOFF * max(cs, 1e-30)
            ))
            st, prog = 0.5, False
            for _ in range(12):
                xt = _proj(x - st * tg, 6)
                if float(np.dot(xt - tgt, xt - tgt)) <= qc + eq:
                    x, prog = xt, True
                    break
                st *= 0.5
            if not prog:
                break
    return _proj(x, 8)

def _closest_point_on_surface(
    target, domain: SmoothDomain3D, box_min, box_max, *, validate: bool = True
) -> tuple[np.ndarray, float]:
    tgt = asarray(target, float)
    b_mid = 0.5 * (asarray(box_min, float) + asarray(box_max, float))
    ver, p = _cd._verify_analytic_geometry(domain), domain.geometry_params
    if domain.parametric_surface is not None:
        foot = domain.parametric_surface.find_foot_points(tgt[None]).foot[0]
    elif ver == "halfspace":
        nh = (nv := asarray(p["normal"], float)) / float(norm(nv))
        foot = tgt - (float(np.dot(nh, tgt)) - float(p["offset"])) * nh
    elif ver == "ball":
        c, rad = asarray(p["center"], float), float(p["radius"])
        d, rt = tgt - c, 1e-14 * max(rad, 1e-30)
        nd = (d / r) if (r := float(norm(d))) >= rt else (
            (db / dbn) if (dbn := float(norm(db := b_mid - c))) > rt
            else np.array([1.0, 0.0, 0.0])
        )
        foot = c + rad * nd
    elif ver in {"torus", "wavy_torus"}:
        foot = _project_torus_closest_point_batch(
            tgt[None], float(p["major_radius"]), float(p["minor_radius"]),
            float(p.get("wave_amp", 0.0)), int(p.get("m", 0)), int(p.get("n", 0)),
            asarray(p.get("center", (0.0, 0.0, 0.0)), float),
            tie_break_points=b_mid[None],
        )[0][0]
    else:
        seeds = [tgt.copy(), b_mid.copy()]
        if domain.surface_parametrization is not None:
            sp = _sample_surface_param_cached(domain.surface_parametrization, 20)
            k3 = min(3, len(sp))
            idx = np.argpartition(np.sum((sp - tgt[None]) ** 2, 1), k3 - 1)[:k3]
            seeds.extend(sp[int(j)] for j in idx)
        sd = max(float((domain.bbox_max - domain.bbox_min).max()), 1.0)
        best_q, foot, fb_q, fb_foot = math.inf, tgt.copy(), math.inf, tgt.copy()
        for s0 in seeds:
            cand = _project_general_kkt_newton(tgt, s0, domain)
            qc = float(np.dot(cand - tgt, cand - tgt))
            if qc < fb_q:
                fb_q, fb_foot = qc, cand
            pv, gv = float(domain.phi(cand[None])[0]), domain.grad_phi(cand[None])[0]
            gn, dv = float(norm(gv)), cand - tgt
            if (
                math.isfinite(pv) and math.isfinite(gn) and gn > 1e-30
                and abs(pv) <= 1e-7 * sd * gn
                and float(norm(dv - float(np.dot(dv, gv / gn)) * (gv / gn)))
                <= 1e-5 * max(math.sqrt(qc), sd * 1e-12) and qc < best_q
            ):
                best_q, foot = qc, cand
        if not math.isfinite(best_q):
            foot = fb_foot
    if validate:
        validate_closest_points(tgt[None], foot[None], domain, raise_on_failure=True)
    return foot, float(norm(foot - tgt))
