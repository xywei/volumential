# SPDX-License-Identifier: MIT
"""Closest-point projection and independent foot-point validation on 3D surfaces."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from volumential.fmm._cutcell_core.closest_point import (
    _FP64_UNIT_ROUNDOFF,
    ClosestPointValidationReport,
    _as_points_3d,
    _sample_surface_param_cached,
    _solve_2x2_abs_eig_step,
    _sqdist_rounding_tolerance,
    validate_closest_points,
)
from volumential.fmm.cutcell_high_order_bvp.domains import (
    SmoothDomain3D,
    _eval_torus_surface,
    _eval_torus_surface_scalar_deriv2,
    _verify_analytic_geometry,
)


__all__ = [
    "_FP64_UNIT_ROUNDOFF",
    "ClosestPointValidationReport",
    "_as_points_3d",
    "_closest_point_on_surface",
    "_project_general_kkt_newton",
    "_project_torus_closest_point",
    "_refine_torus_newton_2d",
    "_sample_surface_param_cached",
    "_solve_2x2_abs_eig_step",
    "_sqdist_rounding_tolerance",
    "validate_closest_points",
]


@lru_cache(maxsize=16)
def _torus_coarse_seed_grid(
    major_radius: float, minor_radius: float, wave_amp: float, m: int, n: int,
    center: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_p, n_t = max(24, 6 * abs(int(m))), max(16, 6 * abs(int(n)))
    p1 = (np.arange(n_p, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_p)
    t1 = (np.arange(n_t, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_t)
    pp, tt = np.meshgrid(p1, t1, indexing="ij")
    pf, tf = pp.ravel(), tt.ravel()
    pts = _eval_torus_surface(
        pf, tf, major_radius, minor_radius, wave_amp, m, n,
        np.asarray(center, np.float64)
    )[0]
    for a in (pts, pf, tf):
        a.setflags(write=False)
    return pts, pf, tf


def _refine_torus_newton_2d(
    target: np.ndarray, phi_init: float, theta_init: float, major_radius: float,
    minor_radius: float, wave_amp: float, m: int, n: int, center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    two_pi = 2.0 * math.pi
    phi_c, th_c = float(phi_init) % two_pi, float(theta_init) % two_pi
    gs = max(major_radius, minor_radius, 1.0)
    cs = max(gs, float(np.linalg.norm(target)), float(np.linalg.norm(center)))

    def _ev(p: float, t: float) -> tuple[np.ndarray, ...]:
        return _eval_torus_surface_scalar_deriv2(
            p, t, major_radius, minor_radius, wave_amp, m, n, center
        )

    def _step(p: float, t: float, *, abs_eig: bool):
        x, nrm, xp, xt, xpp, xpt, xtt = _ev(p, t)
        d = x - target
        qc = float(np.dot(d, d))
        g1, g2 = float(np.dot(d, xp)), float(np.dot(d, xt))
        h11 = float(np.dot(xp, xp) + np.dot(d, xpp))
        h12 = float(np.dot(xp, xt) + np.dot(d, xpt))
        h22 = float(np.dot(xt, xt) + np.dot(d, xtt))
        xp2, xt2 = max(
            float(np.dot(xp, xp)), 1e-12
        ), max(float(np.dot(xt, xt)), 1e-12)
        if abs_eig:
            dp, dt = _solve_2x2_abs_eig_step(
                h11, h12, h22, g1, g2, 1e-6 * max(xp2, xt2)
            )
        else:
            det = h11 * h22 - h12 * h12
            if h11 > 0.0 and det > 1e-14 * (h11 * h22 + 1e-30):
                dp, dt = -(h22 * g1 - h12 * g2) / det, -(-h12 * g1 + h11 * g2) / det
            else:
                dp, dt = -g1 / xp2, -g2 / xt2
            if dp * g1 + dt * g2 >= 0.0:
                dp, dt = -g1 / xp2, -g2 / xt2
        if (sc := max(abs(dp), abs(dt))) > 0.35:
            dp, dt = dp * (0.35 / sc), dt * (0.35 / sc)
        return x, nrm, qc, math.hypot(g1, g2), dp, dt, max(abs(dp), abs(dt))

    def _run(p: float, t: float, iters: int, *, abs_eig: bool):
        xf, nf, qf, ok = np.zeros(3), np.array([1.0, 0.0, 0.0]), math.inf, False
        for _ in range(iters):
            xf, nf, qf, gn, dp, dt, sm = _step(p, t, abs_eig=abs_eig)
            if gn <= 1e-13 * max(math.sqrt(max(qf, 0.0)), 1e-14) * gs:
                ok = True
                break
            alpha, acc, eq = 1.0, False, _sqdist_rounding_tolerance(qf, cs)
            for _ in range(10):
                pn, tn = (p + alpha * dp) % two_pi, (t + alpha * dt) % two_pi
                xn, nn, *_ = _ev(pn, tn)
                if (qn := float(np.dot(xn - target, xn - target))) <= qf + eq:
                    p, t, xf, nf, qf, acc = pn, tn, xn, nn, qn, True
                    break
                alpha *= 0.5
            if not acc:
                break
            if alpha * sm < 1e-14:
                xf, nf, qf, gn, *_ = _step(p, t, abs_eig=abs_eig)
                ok = gn <= 1e-13 * max(math.sqrt(max(qf, 0.0)), 1e-14) * gs
                break
        return xf, nf, p, t, qf, ok

    xo, no, phi_c, th_c, qo, ok = _run(phi_c, th_c, 24, abs_eig=False)
    if not ok:
        xo, no, phi_c, th_c, qo, _ = _run(phi_c, th_c, 32, abs_eig=True)
    return xo, no, phi_c, th_c, qo


def _project_torus_closest_point(
    target: np.ndarray, major_radius: float, minor_radius: float, wave_amp: float,
    m: int, n: int, center: np.ndarray, *, seed_pts: np.ndarray | None = None,
    seed_phi: np.ndarray | None = None, seed_theta: np.ndarray | None = None,
    tie_break_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    tgt, c, two_pi = np.asarray(
        target, np.float64
    ), np.asarray(center, np.float64), 2.0 * math.pi
    if abs(wave_amp) == 0.0:
        d = tgt - c
        rho = math.hypot(float(d[0]), float(d[1]))
        if rho < 1e-14:
            tb = None if tie_break_point is None else (np.asarray(
                tie_break_point, np.float64
            ) - c)
            phi_c = (
                math.atan2(float(tb[1]), float(tb[0])) % two_pi
                if (tb is not None and math.hypot(
                    float(tb[0]), float(tb[1])
                ) > 1e-14)
                else 0.0
            )
        else:
            phi_c = math.atan2(float(d[1]), float(d[0])) % two_pi
        xi = rho - major_radius
        th_c = 0.0 if math.hypot(
            xi, float(d[2])
        ) < 1e-14 else (math.atan2(float(d[2]), xi) % two_pi)
        pt, nrm, *_ = _eval_torus_surface_scalar_deriv2(
            phi_c, th_c, major_radius, minor_radius, 0.0, 0, 0, c
        )
        return pt, nrm, phi_c, th_c

    if seed_pts is None or seed_phi is None or seed_theta is None:
        sp, sph, sth = _torus_coarse_seed_grid(
            major_radius, minor_radius, wave_amp, m, n, (
                float(c[0]), float(c[1]), float(c[2])
            )
        )
    else:
        sp, sph, sth = seed_pts, seed_phi, seed_theta
    d2 = np.sum((sp - tgt[None, :]) ** 2, axis=1)
    best_q, best_res = math.inf, None
    for j in np.argpartition(d2, min(6, len(sp)) - 1)[: min(6, len(sp))]:
        xc, nc, pc, tc, qc = _refine_torus_newton_2d(
            tgt, float(sph[j]), float(sth[j]), major_radius, minor_radius, wave_amp,
            m, n, c
        )
        if best_res is None or qc < best_q - 1e-14 * max(best_q, 1.0) or (
            tie_break_point is not None
            and abs(qc - best_q) <= 1e-13 * max(best_q, 1.0)
            and float(np.sum((xc - tie_break_point) ** 2)) < float(
                np.sum((best_res[0] - tie_break_point) ** 2)
            )
        ):
            best_q, best_res = qc, (xc, nc, pc, tc)
    assert best_res is not None
    return best_res


def _project_general_kkt_newton(
    target: np.ndarray, seed: np.ndarray, domain: SmoothDomain3D
) -> np.ndarray:
    tgt = np.asarray(target, np.float64)
    span = float(np.max(domain.bbox_max - domain.bbox_min))
    sc = max(0.5 * span if (math.isfinite(span) and span > 0.0) else 1.0, 1.0)
    cs, efd = max(sc, float(np.linalg.norm(tgt))), 1e-6 * sc
    ee = np.eye(3) * efd

    def _proj(xv: np.ndarray, iters: int = 8) -> np.ndarray:
        xp = xv.copy()
        for _ in range(iters):
            pv, gv = float(
                domain.phi(xp[None, :])[0]
            ), domain.grad_phi(xp[None, :])[0]
            g2 = float(np.dot(gv, gv))
            if g2 < 1e-60 or abs(pv) <= 1e-14 * sc * math.sqrt(g2):
                break
            xp -= np.clip(pv / g2, -0.5 * sc, 0.5 * sc) * gv
        return xp

    def _kkt(xv: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
        pv, gv = float(domain.phi(xv[None, :])[0]), domain.grad_phi(xv[None, :])[0]
        g2 = max(float(np.dot(gv, gv)), 1e-60)
        lam = -float(np.dot(xv - tgt, gv)) / g2
        rv = np.empty(4)
        rv[:3], rv[3] = (xv - tgt) + lam * gv, pv
        return rv, lam, gv, g2

    x = _proj(np.asarray(seed, np.float64).copy(), iters=10)
    for _ in range(30):
        rv, lam, gv, g2 = _kkt(x)
        gn, dist = math.sqrt(g2), float(np.linalg.norm(x - tgt))
        if abs(rv[3]) <= 1e-13 * sc * gn and float(
            np.linalg.norm(rv[:3])
        ) <= 1e-12 * max(dist, 1e-14):
            break
        dg = (
            domain.grad_phi(x[None, :] + ee) - domain.grad_phi(x[None, :] - ee)
        ) / (2.0 * efd)
        jm = np.zeros((4, 4))
        jm[:3, :3], jm[:3, 3], jm[3, :3] = (
            np.eye(3) + lam * 0.5 * (dg + dg.T), gv, gv
        )
        try:
            dx = np.linalg.solve(jm, -rv)[:3]
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(jm, -rv, rcond=1e-12)[0][:3]
        if (dn := float(np.linalg.norm(dx))) > 0.35 * sc:
            dx *= (0.35 * sc) / dn
        rc, alpha, moved = float(
            np.linalg.norm(rv[:3]) + abs(rv[3]) / gn
        ), 1.0, False
        for _ in range(8):
            rt, _, _, g2t = _kkt(x + alpha * dx)
            if float(
                np.linalg.norm(rt[:3]) + abs(rt[3]) / math.sqrt(g2t)
            ) < (1.0 - 1e-4 * alpha) * rc:
                x, moved = x + alpha * dx, True
                break
            alpha *= 0.5
        if not moved:
            qc, nh = float(np.dot(x - tgt, x - tgt)), gv / gn
            tg = (x - tgt) - float(np.dot(x - tgt, nh)) * nh
            if float(np.linalg.norm(tg)) <= 1e-13 * max(dist, 1e-14):
                break
            eq, st, prog = _sqdist_rounding_tolerance(qc, cs), 0.5, False
            for _ in range(12):
                xt = _proj(x - st * tg, iters=6)
                if float(np.dot(xt - tgt, xt - tgt)) <= qc + eq:
                    x, prog = xt, True
                    break
                st *= 0.5
            if not prog:
                break
    return _proj(x, iters=8)


def _closest_point_on_surface(
    target: np.ndarray, domain: SmoothDomain3D, box_min: np.ndarray,
    box_max: np.ndarray, *, validate: bool = True,
) -> tuple[np.ndarray, float]:
    tgt = np.asarray(target, np.float64)
    b_mid = 0.5 * (np.asarray(box_min, np.float64) + np.asarray(box_max, np.float64))
    verified = _verify_analytic_geometry(domain)
    if domain.parametric_surface is not None:
        foot = domain.parametric_surface.find_foot_points(tgt[None, :]).foot[0]
    elif verified == "halfspace":
        nv = np.asarray(domain.geometry_params["normal"], np.float64)
        nh = nv / float(np.linalg.norm(nv))
        foot = tgt - (
            float(np.dot(nh, tgt)) - float(domain.geometry_params["offset"])
        ) * nh
    elif verified == "ball":
        c, rad = np.asarray(
            domain.geometry_params["center"], np.float64
        ), float(domain.geometry_params["radius"])
        d = tgt - c
        r_tol = 1e-14 * max(rad, 1e-30)
        if (r := float(np.linalg.norm(d))) < r_tol:
            db = b_mid - c
            nd = (
                db / float(np.linalg.norm(db)) if float(np.linalg.norm(db)) > r_tol
                else np.array([1.0, 0.0, 0.0])
            )
        else:
            nd = d / r
        foot = c + rad * nd
    elif verified in {"torus", "wavy_torus"}:
        p = domain.geometry_params
        foot = _project_torus_closest_point(
            tgt, float(p["major_radius"]), float(p["minor_radius"]),
            float(p.get("wave_amp", 0.0)), int(p.get("m", 0)), int(p.get("n", 0)),
            np.asarray(
                p.get("center", (0.0, 0.0, 0.0)), np.float64
            ), tie_break_point=b_mid,
        )[0]
    else:
        seeds = [tgt.copy(), b_mid.copy()]
        if domain.surface_parametrization is not None:
            sp = _sample_surface_param_cached(domain.surface_parametrization, 20)
            d2 = np.sum((sp - tgt[None, :]) ** 2, axis=1)
            k3 = min(3, len(sp))
            seeds.extend(sp[int(j)] for j in np.argpartition(d2, k3 - 1)[:k3])
        span_d = max(float(np.max(domain.bbox_max - domain.bbox_min)), 1.0)
        best_q, foot = math.inf, tgt.copy()
        fb_q, fb_foot = math.inf, tgt.copy()
        for s0 in seeds:
            cand = _project_general_kkt_newton(tgt, s0, domain)
            qc = float(np.dot(cand - tgt, cand - tgt))
            if qc < fb_q:
                fb_q, fb_foot = qc, cand
            pv = float(domain.phi(cand[None, :])[0])
            gv = domain.grad_phi(cand[None, :])[0]
            gn = float(np.linalg.norm(gv))
            if not (math.isfinite(pv) and math.isfinite(gn) and gn > 1e-30):
                continue
            if abs(pv) > 1e-7 * span_d * gn:
                continue
            nh = gv / gn
            dv = cand - tgt
            tang = float(np.linalg.norm(dv - float(np.dot(dv, nh)) * nh))
            if tang > 1e-5 * max(math.sqrt(qc), span_d * 1e-12):
                continue
            if qc < best_q:
                best_q, foot = qc, cand
        if not math.isfinite(best_q):
            foot = fb_foot
    if validate:
        validate_closest_points(
            tgt[None, :], foot[None, :], domain, raise_on_failure=True
        )
    return foot, float(np.linalg.norm(foot - tgt))
