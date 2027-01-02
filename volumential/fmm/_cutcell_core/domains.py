# SPDX-License-Identifier: MIT
"""Smooth 3D implicit domain descriptors and analytic geometry verification."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy import arctan2, asarray, cos, hypot, maximum as mx, ndarray as _a, sin
from numpy.linalg import norm

from . import basis as _cb


if TYPE_CHECKING:
    from collections.abc import Callable

_sd = np.vstack((np.eye(3), -np.eye(3), list(itertools.product((-1, 1), repeat=3))))
_SPHERE_VERIFY_DIRS = _cb._ro(_sd / norm(_sd, axis=1, keepdims=True))

def _sh(pts, c):
    return np.atleast_2d(asarray(pts, float)) - c[None]

def _v3(a, b, c):
    return np.stack((a, b, c), -1)

def _torus_jet(phi, theta, rm, r0, amp, m, n, ctr, d2) -> Any:
    p, t = asarray(phi, float), asarray(theta, float)
    cp, sp, ct, st, z = cos(p), sin(p), cos(t), sin(t), np.zeros_like(p, float)
    r, rp, rt, rpp, rpt, rtt = np.full_like(p, r0), z, z, z, z, z
    if amp:
        cm, sm, cn, sn = cos(m * p), sin(m * p), cos(n * t), sin(n * t)
        ac = amp * cm * cn
        r, rp, rt = r0 + ac, -amp * m * sm * cn, -amp * n * cm * sn
        rpp, rpt, rtt = -m * m * ac, amp * m * n * sm * sn, -n * n * ac
    rho, r_p, r_t = rm + r * ct, rp * ct, rt * ct - r * st
    pt = _v3(rho * cp, rho * sp, r * st) + ctr
    tp = _v3(r_p * cp - rho * sp, r_p * sp + rho * cp, rp * st)
    tt = _v3(r_t * cp, r_t * sp, rt * st + r * ct)
    cr = np.cross(tp, tt)
    jac = norm(cr, axis=-1)
    nrm = cr / mx(jac[..., None], 1e-30)
    if not d2:
        return pt, nrm, jac, tp, tt
    rr, r_pt = rpp * ct - rho, rpt * ct - rp * st
    r_tt = rtt * ct - 2 * rt * st - r * ct
    tpp = _v3(rr * cp - 2 * r_p * sp, rr * sp + 2 * r_p * cp, rpp * st)
    tpt = _v3(r_pt * cp - r_t * sp, r_pt * sp + r_t * cp, rpt * st + rp * ct)
    ttt = _v3(r_tt * cp, r_tt * sp, (rtt - r) * st + 2 * rt * ct)
    return pt, nrm, tp, tt, tpp, tpt, ttt

def _eval_torus_surface(phi, theta, rm, r0, amp, m, n, ctr):
    return _torus_jet(phi, theta, rm, r0, amp, m, n, ctr, False)

def _eval_torus_surface_deriv2(phi, theta, rm, r0, amp, m, n, ctr):
    return _torus_jet(phi, theta, rm, r0, amp, m, n, ctr, True)

@dataclass(frozen=True)
class SmoothDomain3D:
    """Smooth 3D implicit domain ``Omega = {x : phi(x) < 0}``."""

    name: str
    phi: Callable[[_a], _a]
    grad_phi: Callable[[_a], _a]
    bbox_min: _a
    bbox_max: _a
    surface_parametrization: Any = None
    geometry_params: dict[str, Any] = field(default_factory=dict)
    geometry_kind: str = "general"
    parametric_surface: Any = None

    def outward_normal(self, pts: _a) -> _a:
        """Return unit outward normal ``grad phi / |grad phi|`` at ``pts``."""
        return (g := self.grad_phi(pts)) / mx(norm(g, axis=1, keepdims=True), 1e-30)

    def is_inside(self, pts: _a, *, tol: float = 0.0) -> _a:
        """Return boolean mask of points with ``phi(x) < -tol``."""
        return self.phi(pts) < -tol

def _res_chk(dom, pts, dsize, tol):
    pv, gv = dom.phi(pts), dom.grad_phi(pts)
    gm, eps = norm(gv, axis=1), float(np.finfo(float).eps)
    lim = tol * dsize + 64 * eps * float(norm(pts, axis=1).max())
    ok = bool(np.all(np.isfinite(pv)) and np.all(gm > 1e-30))
    return ok, (float(np.max(np.abs(pv) / gm)) if ok else math.inf), lim, gv, gm

def _verify_analytic_geometry(domain: SmoothDomain3D, *, tol: float = 1e-9):
    kind, p = domain.geometry_kind, domain.geometry_params
    if kind == "halfspace" and {"normal", "offset"} <= p.keys():
        nv, off = asarray(p["normal"], float), p["offset"]
        if (nm := float(norm(nv))) <= 1e-14 or not isinstance(off, int | float):
            return None
        nh = nv / nm
        t1, t2 = _cb._orthonormal_frame_from_normal(nh)[:, 1:].T
        sp = float((domain.bbox_max - domain.bbox_min).max())
        dsize, sc = max(sp, 1e-30), max(0.1 * sp, 1e-12)
        v6 = np.vstack((np.zeros(3), t1, -t1, t2, -t2, 0.5 * (t1 + t2)))
        pts, nrms = float(off) * nh + sc * v6, np.broadcast_to(nh, (6, 3))
    elif kind == "ball" and {"radius", "center"} <= p.keys():
        rr, ctr = p["radius"], asarray(p["center"], float)
        if not isinstance(rr, int | float) or float(rr) <= 0 or ctr.shape != (3,):
            return None
        dsize, nrms = float(rr), _SPHERE_VERIFY_DIRS
        pts = ctr[None] + dsize * nrms
    elif kind in {"torus", "wavy_torus"} and {
        "major_radius", "minor_radius",
    } <= p.keys():
        vs = (p["major_radius"], p["minor_radius"], p.get("wave_amp", 0.0),
              p.get("m", 0), p.get("n", 0))
        ctr = asarray(p.get("center", (0.0, 0.0, 0.0)), float)
        if not all(isinstance(v, int | float) for v in vs) or ctr.shape != (3,):
            return None
        rm, r0, amp = map(float, vs[:3])
        dsize, ls = max(abs(rm) + abs(r0) + abs(amp), 1e-30), np.linspace
        g4 = np.meshgrid(
            ls(0.13, 2 * math.pi - 0.19, 4), ls(0.21, 2 * math.pi - 0.17, 4),
            indexing="ij",
        )
        pts, nrms, *_ = _eval_torus_surface(
            g4[0].ravel(), g4[1].ravel(), rm, r0, amp, int(vs[3]), int(vs[4]), ctr
        )
    else:
        return None
    ok, merr, lim, gv, gm = _res_chk(domain, pts, dsize, tol)
    al = float(np.min(np.sum((gv / gm[:, None]) * nrms, axis=1)))
    return kind if (ok and merr <= lim and al >= 1.0 - 1e-6) else None

def _validate_bie_boundary_points(domain, boundary_points, *, tol: float = 1e-9):
    if not len(pts := np.atleast_2d(asarray(boundary_points, float))):
        return
    dsize = max(0.5 * float((domain.bbox_max - domain.bbox_min).max()), 1e-30)
    ok, merr, lim, _, _ = _res_chk(domain, pts, dsize, tol)
    if not ok or merr > lim:
        raise ValueError(
            f"domain.phi invalid on BIE boundary points "
            f"({domain.geometry_kind!r}: merr={merr:.2e}, lim={lim:.2e})"
        )

def make_halfspace_domain(
    normal: tuple[float, float, float] | _a = (1.0, 0.0, 0.0),
    offset: float = 0.0, bbox_halfwidth: float = 2.0,
) -> SmoothDomain3D:
    """Construct planar half-space ``n . x - offset < 0``."""
    nv, off, hw = asarray(normal, float), float(offset), float(bbox_halfwidth)
    n = nv / float(norm(nv))
    return SmoothDomain3D(
        "halfspace", lambda pts: np.atleast_2d(asarray(pts, float)) @ n - off,
        lambda pts: np.broadcast_to(n[None], (len(np.atleast_2d(pts)), 3)).copy(),
        np.full(3, -hw), np.full(3, hw), None,
        {"normal": n.copy(), "offset": off}, "halfspace",
    )

def make_ball_domain(
    radius: float = 1.0, center: tuple[float, float, float] | _a = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Construct smooth 3D ball ``|x - c| - R < 0``."""
    if (rad := float(radius)) <= 0.0:
        raise ValueError("radius must be positive")
    c = asarray(center, float)
    def _param(u, v):
        th, ph = np.pi * u, 2 * np.pi * v
        st = sin(th)
        nrm = _v3(st * cos(ph), st * sin(ph), cos(th))
        return c[None] + rad * nrm, nrm, (2 * np.pi**2 * rad * rad) * st
    return SmoothDomain3D(
        "ball", lambda pts: norm(_sh(pts, c), axis=1) - rad,
        lambda pts: (d := _sh(pts, c)) / mx(norm(d, axis=1, keepdims=True), 1e-30),
        c - rad, c + rad, _param,
        {"radius": rad, "center": tuple(map(float, c))}, "ball",
    )

def make_wavy_torus_domain(
    major_radius: float = 1.0, minor_radius: float = 0.35, wave_amp: float = 0.05,
    m: int = 3, n: int = 2,
    center: tuple[float, float, float] | _a = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a corrugated 3D wavy torus ``r = r0 + a cos(m phi) cos(n theta)``."""
    rm, r0, amp = float(major_radius), float(minor_radius), float(wave_amp)
    if r0 <= abs(amp) or rm <= r0 + abs(amp):
        raise ValueError("require |wave_amp| < minor_radius and r0 + |a| < R0")
    c, mi, ni = asarray(center, float), int(m), int(n)
    def _phi(pts):
        x, y, z = _sh(pts, c).T
        xi = hypot(x, y) - rm
        w = amp * cos(mi * arctan2(y, x)) * cos(ni * arctan2(z, xi)) if amp else 0.0
        return hypot(xi, z) - (r0 + w)
    def _grad(pts):
        x, y, z = _sh(pts, c).T
        rho = mx(hypot(x, y), 1e-30)
        xi, rt = rho - rm, mx(hypot(rho - rm, z), 1e-30)
        gx, gy, dp, dt = x / rho, y / rho, 0.0, 0.0
        if amp:
            ap, at = arctan2(y, x), arctan2(z, xi)
            dp = amp * mi * sin(mi * ap) * cos(ni * at) / (rho * rho)
            dt = amp * ni * cos(mi * ap) * sin(ni * at) / (rt * rt)
        return _v3(
            xi * gx / rt - dp * y - dt * z * gx,
            xi * gy / rt + dp * x - dt * z * gy, z / rt + dt * xi,
        )
    def _param(u, v):
        r = _eval_torus_surface(2 * np.pi * u, 2 * np.pi * v, rm, r0, amp, mi, ni, c)
        return r[0], r[1], (4 * np.pi**2) * r[2]
    ext = asarray((rm + r0 + abs(amp), rm + r0 + abs(amp), r0 + abs(amp)))
    return SmoothDomain3D(
        "wavy_torus", _phi, _grad, c - ext, c + ext, _param,
        {"major_radius": rm, "minor_radius": r0, "wave_amp": amp, "m": mi, "n": ni,
         "center": tuple(map(float, c))}, "wavy_torus",
    )

def make_torus_domain(
    major_radius: float = 1.0, minor_radius: float = 0.35,
    center: tuple[float, float, float] | _a = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Construct smooth 3D torus ``(rho - R)^2 + z^2 - r^2 < 0``."""
    rm, r0, c = float(major_radius), float(minor_radius), asarray(center, float)
    if r0 <= 0.0 or rm <= r0:
        raise ValueError("require 0 < minor_radius < major_radius")
    def _grad(pts):
        x, y, z = _sh(pts, c).T
        fac = 2 * (1 - rm / mx(hypot(x, y), 1e-30))
        return _v3(fac * x, fac * y, 2 * z)
    return replace(
        make_wavy_torus_domain(rm, r0, 0.0, 0, 0, c), name="torus",
        phi=lambda pts: (
            (hypot((p := _sh(pts, c))[:, 0], p[:, 1]) - rm) ** 2
            + p[:, 2] ** 2 - r0 * r0
        ), grad_phi=_grad, geometry_kind="torus",
    )

def make_parametric_domain(
    surface: Any, *, phi: Callable[[_a], _a] | None = None,
    grad_phi: Callable[[_a], _a] | None = None, name: str | None = None,
) -> SmoothDomain3D:
    """Wrap any ``ParametricSurface3D`` as a :class:`SmoothDomain3D`."""
    pts0 = surface.build_base_panels(panel_side=0.25, order=6).nodes.reshape(-1, 3)
    ad, bd = surface.param_domain
    sd, g17 = float(bd - ad), np.linspace(ad, bd, 17)
    uf, vf = (g.ravel() for g in np.meshgrid(g17, g17, indexing="ij"))
    ap = np.vstack([pts0, *(
        surface.eval_jet(np.full(len(uf), ch, np.int64), uf, vf)[:, 0, :]
        for ch in range(int(surface.n_charts))
    )])
    lo, hi = ap.min(0), ap.max(0)
    pad = 1e-3 * max(float((hi - lo).max()), 1.0)
    def _param(u01, v01):
        ua, va = (ad + sd * asarray(x, float).ravel() for x in (u01, v01))
        jet = surface.eval_jet(np.zeros(len(ua), np.int64), ua, va)
        nrm, area = surface.eval_normals_and_area(jet)
        return jet[:, 0, :], nrm, (sd * sd) * area
    def _fp(p):
        return surface.find_foot_points(np.atleast_2d(asarray(p, float)))
    return SmoothDomain3D(
        name or getattr(surface, "name", "parametric") or "parametric",
        (lambda p: -_fp(p).depth) if phi is None else phi,
        (lambda p: _fp(p).normal) if grad_phi is None else grad_phi,
        lo - pad, hi + pad, _param if surface.n_charts == 1 else None,
        {"param_domain": (ad, bd), "n_charts": int(surface.n_charts)},
        "parametric", surface,
    )
