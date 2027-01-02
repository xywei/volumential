# SPDX-License-Identifier: MIT
"""Smooth 3D implicit domain descriptors and analytic geometry verification."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb


if TYPE_CHECKING:
    from collections.abc import Callable

_sd = np.array([
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 1], [1, -1, 1], [-1, 1, 1], [-1, -1, 1],
    [1, 1, -1], [1, -1, -1], [-1, 1, -1], [-1, -1, -1],
], dtype=np.float64)
_SPHERE_VERIFY_DIRS = _cb._ro(_sd / np.linalg.norm(_sd, axis=1, keepdims=True))

def _eval_torus_surface(
    phi: np.ndarray, theta: np.ndarray, major_radius: float, minor_radius: float,
    wave_amp: float, m: int, n: int, center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cp, sp, ct, st = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta)
    if wave_amp == 0.0:
        r, drp = np.full_like(phi, minor_radius, float), np.zeros_like(phi, float)
        drt = drp
    else:
        cm, sm = np.cos(m * phi), np.sin(m * phi)
        cn, sn = np.cos(n * theta), np.sin(n * theta)
        r = minor_radius + wave_amp * cm * cn
        drp, drt = -wave_amp * m * sm * cn, -wave_amp * n * cm * sn
    rho, dp, dt = major_radius + r * ct, drp * ct, drt * ct - r * st
    tp = np.stack([dp * cp - rho * sp, dp * sp + rho * cp, drp * st], axis=-1)
    tt = np.stack([dt * cp, dt * sp, drt * st + r * ct], axis=-1)
    cr = np.cross(tp, tt)
    jac = np.linalg.norm(cr, axis=-1)
    pts = np.stack([rho * cp, rho * sp, r * st], axis=-1) + center
    return pts, cr / np.maximum(jac[..., None], 1e-30), jac, tp, tt

def _eval_torus_surface_scalar_deriv2(
    phi: float, theta: float, major_radius: float, minor_radius: float,
    wave_amp: float, m: int, n: int, center: np.ndarray,
) -> tuple[np.ndarray, ...]:
    cp, sp, ct, st = math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta)
    if wave_amp == 0.0:
        r, rp, rt, rpp, rpt, rtt = minor_radius, 0.0, 0.0, 0.0, 0.0, 0.0
    else:
        cm, sm = math.cos(m * phi), math.sin(m * phi)
        cn, sn = math.cos(n * theta), math.sin(n * theta)
        r = minor_radius + wave_amp * cm * cn
        rp, rt = -wave_amp * m * sm * cn, -wave_amp * n * cm * sn
        rpp = -wave_amp * m * m * cm * cn
        rpt, rtt = wave_amp * m * n * sm * sn, -wave_amp * n * n * cm * cn
    rho, r_p, r_t = major_radius + r * ct, rp * ct, rt * ct - r * st
    r_pp, r_pt = rpp * ct, rpt * ct - rp * st
    r_tt = rtt * ct - 2.0 * rt * st - r * ct
    pt = center + np.array([rho * cp, rho * sp, r * st])
    tp = np.array([r_p * cp - rho * sp, r_p * sp + rho * cp, rp * st])
    tt = np.array([r_t * cp, r_t * sp, rt * st + r * ct])
    tpp = np.array([
        (r_pp - rho) * cp - 2.0 * r_p * sp, (r_pp - rho) * sp + 2.0 * r_p * cp,
        rpp * st,
    ])
    tpt = np.array([r_pt * cp - r_t * sp, r_pt * sp + r_t * cp, rpt * st + rp * ct])
    ttt = np.array([r_tt * cp, r_tt * sp, (rtt - r) * st + 2.0 * rt * ct])
    cr = np.cross(tp, tt)
    return pt, cr / max(float(np.linalg.norm(cr)), 1e-30), tp, tt, tpp, tpt, ttt

@dataclass(frozen=True)
class SmoothDomain3D:
    """Smooth 3D implicit domain ``Omega = {x : phi(x) < 0}``."""

    name: str
    phi: Callable[[np.ndarray], np.ndarray]
    grad_phi: Callable[[np.ndarray], np.ndarray]
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    surface_parametrization: (
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]
        | None
    ) = None
    geometry_params: dict[str, Any] = field(default_factory=dict)
    geometry_kind: str = "general"
    parametric_surface: Any = None

    def outward_normal(self, pts: np.ndarray) -> np.ndarray:
        """Return unit outward normal ``grad phi / |grad phi|`` at ``pts``."""
        g = self.grad_phi(pts)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)

    def is_inside(self, pts: np.ndarray, *, tol: float = 0.0) -> np.ndarray:
        """Return boolean mask of points with ``phi(x) < -tol``."""
        return self.phi(pts) < -tol

def _surface_residual_check(
    domain: SmoothDomain3D, pts: np.ndarray, dom_size: float, tol: float
) -> tuple[bool, float, float, np.ndarray, np.ndarray]:
    pv, gv = domain.phi(pts), domain.grad_phi(pts)
    gm = np.linalg.norm(gv, axis=1)
    lim = tol * dom_size + 64.0 * float(np.finfo(float).eps) * float(
        np.max(np.linalg.norm(pts, axis=1))
    )
    ok = bool(np.all(np.isfinite(pv))) and bool(np.all(gm > 1e-30))
    return ok, (float(np.max(np.abs(pv) / gm)) if ok else math.inf), lim, gv, gm

def _verify_analytic_geometry(
    domain: SmoothDomain3D, *, tol: float = 1e-9
) -> str | None:
    kind, p = domain.geometry_kind, domain.geometry_params
    if kind == "halfspace" and "normal" in p and "offset" in p:
        nv, off = np.asarray(p["normal"], float), p["offset"]
        if (nm := float(np.linalg.norm(nv))) <= 1e-14 or not isinstance(
            off, int | float
        ):
            return None
        nh = nv / nm
        t1, t2 = _cb._orthonormal_frame_from_normal(nh)[:, 1:].T
        span = float(np.max(domain.bbox_max - domain.bbox_min))
        dsize, sc, p0 = max(span, 1e-30), max(span * 0.1, 1e-12), float(off) * nh
        pts = np.vstack([
            p0, p0 + sc * t1, p0 - sc * t1, p0 + sc * t2, p0 - sc * t2,
            p0 + 0.5 * sc * (t1 + t2),
        ])
        nrms = np.broadcast_to(nh[None, :], pts.shape)
    elif kind == "ball" and "radius" in p and "center" in p:
        rr, ctr = p["radius"], np.asarray(p["center"], float)
        if not isinstance(rr, int | float) or float(rr) <= 0.0 or ctr.shape != (3,):
            return None
        dsize = float(rr)
        pts, nrms = ctr[None, :] + dsize * _SPHERE_VERIFY_DIRS, _SPHERE_VERIFY_DIRS
    elif (
        kind in {"torus", "wavy_torus"}
        and "major_radius" in p and "minor_radius" in p
    ):
        rmaj, rmin = p["major_radius"], p["minor_radius"]
        amp, mr, nr = p.get("wave_amp", 0.0), p.get("m", 0), p.get("n", 0)
        ctr = np.asarray(p.get("center", (0.0, 0.0, 0.0)), float)
        if not all(
            isinstance(v, int | float) for v in (rmaj, rmin, amp, mr, nr)
        ) or ctr.shape != (3,):
            return None
        dsize = max(abs(float(rmaj)) + abs(float(rmin)) + abs(float(amp)), 1e-30)
        pp, tt = np.meshgrid(
            np.linspace(0.13, 2.0 * math.pi - 0.19, 4),
            np.linspace(0.21, 2.0 * math.pi - 0.17, 4), indexing="ij",
        )
        pts, nrms, _, _, _ = _eval_torus_surface(
            pp.ravel(), tt.ravel(), float(rmaj), float(rmin), float(amp),
            int(mr), int(nr), ctr,
        )
    else:
        return None
    ok, merr, lim, gv, gm = _surface_residual_check(domain, pts, dsize, tol)
    al = float(np.min(np.sum((gv / gm[:, None]) * nrms, axis=1)))
    return kind if (ok and merr <= lim and al >= 1.0 - 1e-6) else None

def _validate_bie_boundary_points(
    domain: SmoothDomain3D, boundary_points: np.ndarray, *, tol: float = 1e-9
) -> None:
    pts = np.atleast_2d(np.asarray(boundary_points, float))
    if len(pts) == 0:
        return
    dsize = max(0.5 * float(np.max(domain.bbox_max - domain.bbox_min)), 1e-30)
    ok, merr, lim, _, _ = _surface_residual_check(domain, pts, dsize, tol)
    if not ok or merr > lim:
        raise ValueError(
            f"domain.phi invalid on BIE boundary points "
            f"({domain.geometry_kind!r}: merr={merr:.2e}, lim={lim:.2e})"
        )

def make_halfspace_domain(
    normal: tuple[float, float, float] | np.ndarray = (1.0, 0.0, 0.0),
    offset: float = 0.0, bbox_halfwidth: float = 2.0,
) -> SmoothDomain3D:
    """Construct planar half-space ``n . x - offset < 0``."""
    n = np.asarray(normal, float)
    n, off, hw = n / float(np.linalg.norm(n)), float(offset), float(bbox_halfwidth)
    return SmoothDomain3D(
        "halfspace",
        lambda pts: np.atleast_2d(np.asarray(pts, float)) @ n - off,
        lambda pts: np.broadcast_to(n[None, :], (len(np.atleast_2d(pts)), 3)).copy(),
        np.full(3, -hw), np.full(3, hw),
        geometry_params={"normal": n.copy(), "offset": off},
        geometry_kind="halfspace",
    )

def make_ball_domain(
    radius: float = 1.0,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Construct smooth 3D ball ``|x - c| - R < 0``."""
    if (rad := float(radius)) <= 0.0:
        raise ValueError("radius must be positive")
    c = np.asarray(center, float)
    def _param(u: np.ndarray, v: np.ndarray):
        th, ph = np.pi * u, 2.0 * np.pi * v
        st = np.sin(th)
        nrm = np.column_stack([st * np.cos(ph), st * np.sin(ph), np.cos(th)])
        return c[None, :] + rad * nrm, nrm, (2.0 * (np.pi**2) * rad * rad) * st
    return SmoothDomain3D(
        "ball",
        lambda pts: np.linalg.norm(
            np.atleast_2d(np.asarray(pts, float)) - c[None, :], axis=1
        ) - rad,
        lambda pts: (d := np.atleast_2d(np.asarray(pts, float)) - c[None, :])
        / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30),
        c - rad, c + rad, _param,
        {"radius": rad, "center": (float(c[0]), float(c[1]), float(c[2]))}, "ball",
    )

def make_wavy_torus_domain(
    major_radius: float = 1.0, minor_radius: float = 0.35, wave_amp: float = 0.05,
    m: int = 3, n: int = 2,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a corrugated 3D wavy torus ``r = r0 + a cos(m phi) cos(n theta)``."""
    rm, r0, amp = float(major_radius), float(minor_radius), float(wave_amp)
    if r0 <= abs(amp) or rm <= r0 + abs(amp):
        raise ValueError("require |wave_amp| < minor_radius and r0 + |a| < R0")
    c, mi, ni = np.asarray(center, float), int(m), int(n)
    def _phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, float)) - c[None, :]
        xi = np.hypot(p[:, 0], p[:, 1]) - rm
        if amp == 0.0:
            return np.hypot(xi, p[:, 2]) - r0
        w = amp * np.cos(mi * np.arctan2(p[:, 1], p[:, 0])) * np.cos(
            ni * np.arctan2(p[:, 2], xi)
        )
        return np.hypot(xi, p[:, 2]) - (r0 + w)
    def _grad(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, float)) - c[None, :]
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        rho = np.maximum(np.hypot(x, y), 1e-30)
        xi = rho - rm
        rt = np.maximum(np.hypot(xi, z), 1e-30)
        gxr, gyr = x / rho, y / rho
        if amp == 0.0:
            return np.column_stack([(xi / rt) * gxr, (xi / rt) * gyr, z / rt])
        ap, at = np.arctan2(y, x), np.arctan2(z, xi)
        dp = amp * mi * np.sin(mi * ap) * np.cos(ni * at)
        dt = amp * ni * np.cos(mi * ap) * np.sin(ni * at)
        return np.stack([
            (xi / rt) * gxr - dp * (y / (rho * rho)) - dt * (z * gxr / (rt * rt)),
            (xi / rt) * gyr + dp * (x / (rho * rho)) - dt * (z * gyr / (rt * rt)),
            (z / rt) + dt * (xi / (rt * rt)),
        ], axis=1)
    def _param(u: np.ndarray, v: np.ndarray):
        pts, nrm, jac, _, _ = _eval_torus_surface(
            2.0 * np.pi * u, 2.0 * np.pi * v, rm, r0, amp, mi, ni, c
        )
        return pts, nrm, (4.0 * np.pi * np.pi) * jac
    rtm, rout = r0 + abs(amp), rm + r0 + abs(amp)
    return SmoothDomain3D(
        "wavy_torus", _phi, _grad, c + np.array([-rout, -rout, -rtm]),
        c + np.array([rout, rout, rtm]), _param,
        {"major_radius": rm, "minor_radius": r0, "wave_amp": amp, "m": mi, "n": ni,
         "center": (float(c[0]), float(c[1]), float(c[2]))}, "wavy_torus",
    )

def make_torus_domain(
    major_radius: float = 1.0, minor_radius: float = 0.35,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Construct smooth 3D torus ``(rho - R)^2 + z^2 - r^2 < 0``."""
    rm, r0 = float(major_radius), float(minor_radius)
    if r0 <= 0.0 or rm <= r0:
        raise ValueError("require 0 < minor_radius < major_radius")
    c = np.asarray(center, float)
    def _phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, float)) - c[None, :]
        xi = np.hypot(p[:, 0], p[:, 1]) - rm
        return xi * xi + p[:, 2] * p[:, 2] - r0 * r0
    def _grad(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, float)) - c[None, :]
        rho = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-30)
        fac = 2.0 * (rho - rm) / rho
        return np.stack([fac * p[:, 0], fac * p[:, 1], 2.0 * p[:, 2]], axis=1)
    return replace(
        make_wavy_torus_domain(rm, r0, 0.0, 0, 0, c),
        name="torus", phi=_phi, grad_phi=_grad, geometry_kind="torus",
    )

def make_parametric_domain(
    surface: Any, *, phi: Callable[[np.ndarray], np.ndarray] | None = None,
    grad_phi: Callable[[np.ndarray], np.ndarray] | None = None,
    name: str | None = None,
) -> SmoothDomain3D:
    """Wrap any ``ParametricSurface3D`` as a :class:`SmoothDomain3D`."""
    pts0 = surface.build_base_panels(panel_side=0.25, order=6).nodes.reshape(-1, 3)
    ad, bd = surface.param_domain
    sd = float(bd - ad)
    g17 = np.linspace(ad, bd, 17)
    ug, vg = np.meshgrid(g17, g17, indexing="ij")
    uf, vf = ug.ravel(), vg.ravel()
    all_pts = np.vstack([
        pts0, *(surface.eval_jet(np.full(len(uf), ch, np.int64), uf, vf)[:, 0, :]
                for ch in range(int(surface.n_charts)))
    ])
    lo, hi = np.min(all_pts, axis=0), np.max(all_pts, axis=0)
    pad = 1.0e-3 * max(float(np.max(hi - lo)), 1.0)
    def _param(u01: np.ndarray, v01: np.ndarray):
        ua = ad + sd * np.asarray(u01, float).ravel()
        va = ad + sd * np.asarray(v01, float).ravel()
        jet = surface.eval_jet(np.zeros(len(ua), np.int64), ua, va)
        nrm, area = surface.eval_normals_and_area(jet)
        return jet[:, 0, :], nrm, (sd * sd) * area
    def _fp(p: np.ndarray):
        return surface.find_foot_points(np.atleast_2d(np.asarray(p, float)))
    return SmoothDomain3D(
        name=name or getattr(surface, "name", "parametric") or "parametric",
        phi=(lambda p: -_fp(p).depth) if phi is None else phi,
        grad_phi=(lambda p: _fp(p).normal) if grad_phi is None else grad_phi,
        bbox_min=lo - pad, bbox_max=hi + pad,
        surface_parametrization=_param if surface.n_charts == 1 else None,
        geometry_params={
            "param_domain": (ad, bd), "n_charts": int(surface.n_charts),
        },
        geometry_kind="parametric", parametric_surface=surface,
    )
