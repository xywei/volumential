# SPDX-License-Identifier: MIT
"""Smooth 3D implicit domain descriptors and analytic geometry verification."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm._cutcell_core.basis import _orthonormal_frame_from_normal


if TYPE_CHECKING:
    from collections.abc import Callable


_SPHERE_VERIFY_DIRS = np.array(
    [
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)
_SPHERE_VERIFY_DIRS = _SPHERE_VERIFY_DIRS / np.linalg.norm(
    _SPHERE_VERIFY_DIRS, axis=1, keepdims=True
)
_SPHERE_VERIFY_DIRS.setflags(write=False)


def _eval_torus_surface(
    phi: np.ndarray, theta: np.ndarray, major_radius: float, minor_radius: float,
    wave_amp: float, m: int, n: int, center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cp, sp, ct, st = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta)
    if wave_amp == 0.0:
        r = np.full_like(phi, minor_radius, dtype=np.float64)
        dr_p = dr_t = np.zeros_like(phi, dtype=np.float64)
    else:
        cm, sm, cn, sn = (
            np.cos(m * phi), np.sin(m * phi), np.cos(n * theta), np.sin(n * theta)
        )
        r = minor_radius + wave_amp * cm * cn
        dr_p, dr_t = -wave_amp * m * sm * cn, -wave_amp * n * cm * sn
    rho = major_radius + r * ct
    drho_p, drho_t = dr_p * ct, dr_t * ct - r * st
    t_phi = np.stack(
        [drho_p * cp - rho * sp, drho_p * sp + rho * cp, dr_p * st], axis=-1
    )
    t_th = np.stack([drho_t * cp, drho_t * sp, dr_t * st + r * ct], axis=-1)
    cross = np.cross(t_phi, t_th)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[..., None], 1e-30)
    return np.stack(
        [rho * cp, rho * sp, r * st], axis=-1
    ) + center, nrm, jac, t_phi, t_th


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
        rpp = -wave_amp * (m * m) * cm * cn
        rpt, rtt = wave_amp * (m * n) * sm * sn, -wave_amp * (n * n) * cm * cn
    rho, rho_p, rho_t = major_radius + r * ct, rp * ct, rt * ct - r * st
    rho_pp, rho_pt = rpp * ct, rpt * ct - rp * st
    rho_tt = rtt * ct - 2.0 * rt * st - r * ct
    pt = np.array([
        float(center[0]) + rho * cp, float(center[1]) + rho * sp,
        float(center[2]) + r * st
    ])
    tp = np.array([rho_p * cp - rho * sp, rho_p * sp + rho * cp, rp * st])
    tt = np.array([rho_t * cp, rho_t * sp, rt * st + r * ct])
    tpp = np.array([
        (rho_pp - rho) * cp - 2.0 * rho_p * sp,
        (rho_pp - rho) * sp + 2.0 * rho_p * cp, rpp * st
    ])
    tpt = np.array([
        rho_pt * cp - rho_t * sp, rho_pt * sp + rho_t * cp, rpt * st + rp * ct
    ])
    ttt = np.array([rho_tt * cp, rho_tt * sp, (rtt - r) * st + 2.0 * rt * ct])
    cross = np.cross(tp, tt)
    return pt, cross / max(
        float(np.linalg.norm(cross)), 1e-30
    ), tp, tt, tpp, tpt, ttt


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
    phi_v, grad_v = domain.phi(pts), domain.grad_phi(pts)
    gmag = np.linalg.norm(grad_v, axis=1)
    lim = tol * dom_size + 64.0 * float(np.finfo(np.float64).eps) * float(
        np.max(np.linalg.norm(pts, axis=1))
    )
    ok = bool(np.all(np.isfinite(phi_v))) and bool(np.all(gmag > 1e-30))
    merr = float(np.max(np.abs(phi_v) / gmag)) if ok else math.inf
    return ok, merr, lim, grad_v, gmag


def _verify_analytic_geometry(
    domain: SmoothDomain3D, *, tol: float = 1e-9
) -> str | None:
    kind, p = domain.geometry_kind, domain.geometry_params
    if kind == "halfspace" and "normal" in p and "offset" in p:
        nv, off = np.asarray(p["normal"], np.float64), p["offset"]
        if (nm := float(np.linalg.norm(nv))) <= 1e-14 or not isinstance(
            off, int | float
        ):
            return None
        nh = nv / nm
        fr = _orthonormal_frame_from_normal(nh)
        t1, t2 = fr[:, 1], fr[:, 2]
        span = float(np.max(domain.bbox_max - domain.bbox_min))
        dsize, sc = max(span, 1e-30), max(span * 0.1, 1e-12)
        p0 = float(off) * nh
        pts = np.vstack(
            [
                p0, p0 + sc * t1, p0 - sc * t1, p0 + sc * t2, p0 - sc * t2,
                p0 + 0.5 * sc * (t1 + t2)
            ]
        )
        nrms = np.broadcast_to(nh[None, :], pts.shape)
    elif kind == "ball" and "radius" in p and "center" in p:
        rr, ctr = p["radius"], np.asarray(p["center"], np.float64)
        if not isinstance(rr, int | float) or float(rr) <= 0.0 or ctr.shape != (3,):
            return None
        dsize = float(rr)
        pts, nrms = ctr[None, :] + dsize * _SPHERE_VERIFY_DIRS, _SPHERE_VERIFY_DIRS
    elif kind in {
        "torus", "wavy_torus"
    } and "major_radius" in p and "minor_radius" in p:
        rmaj, rmin = p["major_radius"], p["minor_radius"]
        amp, mr, nr = p.get("wave_amp", 0.0), p.get("m", 0), p.get("n", 0)
        ctr = np.asarray(p.get("center", (0.0, 0.0, 0.0)), np.float64)
        if not all(isinstance(v, int | float) for v in (
            rmaj, rmin, amp, mr, nr
        )) or ctr.shape != (3,):
            return None
        dsize = max(abs(float(rmaj)) + abs(float(rmin)) + abs(float(amp)), 1e-30)
        pp, tt = np.meshgrid(
            np.linspace(0.13, 2.0 * math.pi - 0.19, 4),
            np.linspace(0.21, 2.0 * math.pi - 0.17, 4),
            indexing="ij",
        )
        pts, nrms, _, _, _ = _eval_torus_surface(
            pp.ravel(), tt.ravel(), float(rmaj), float(rmin), float(amp), int(mr),
            int(nr), ctr
        )
    else:
        return None
    ok, merr, lim, gv, gm = _surface_residual_check(domain, pts, dsize, tol)
    if not ok or merr > lim:
        return None
    if float(np.min(np.sum((gv / gm[:, None]) * nrms, axis=1))) < 1.0 - 1e-6:
        return None
    return kind


def _validate_bie_boundary_points(
    domain: SmoothDomain3D, boundary_points: np.ndarray, *, tol: float = 1e-9
) -> None:
    pts = np.atleast_2d(np.asarray(boundary_points, dtype=np.float64))
    if len(pts) == 0:
        return
    dsize = max(0.5 * float(np.max(domain.bbox_max - domain.bbox_min)), 1e-30)
    ok, merr, lim, _, _ = _surface_residual_check(domain, pts, dsize, tol)
    if not ok:
        raise ValueError(
            f"domain.phi/grad_phi invalid on BIE boundary points "
            f"(geometry_kind={domain.geometry_kind!r}, name={domain.name!r})"
        )
    if merr > lim:
        raise ValueError(
            f"domain.phi does not match BIE surface on boundary points: "
            f"max |phi|/||grad_phi|| = {merr:.2e} > {lim:.2e} "
            f"({domain.geometry_kind!r}, {domain.name!r})"
        )


def make_halfspace_domain(
    normal: tuple[float, float, float] | np.ndarray = (1.0, 0.0, 0.0),
    offset: float = 0.0,
    bbox_halfwidth: float = 2.0,
) -> SmoothDomain3D:
    """Construct planar half-space ``n . x - offset < 0``."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / float(np.linalg.norm(n))
    off = float(offset)
    hw = float(bbox_halfwidth)
    return SmoothDomain3D(
        name="halfspace",
        phi=lambda pts: np.atleast_2d(np.asarray(pts, np.float64)) @ n - off,
        grad_phi=lambda pts: np.broadcast_to(
            n[None, :], (len(np.atleast_2d(pts)), 3)
        ).copy(),
        bbox_min=np.array([-hw, -hw, -hw], dtype=np.float64),
        bbox_max=np.array([hw, hw, hw], dtype=np.float64),
        geometry_params={"normal": n.copy(), "offset": off},
        geometry_kind="halfspace",
    )


def make_ball_domain(
    radius: float = 1.0,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Construct smooth 3D ball ``|x - c| - R < 0``."""
    rad = float(radius)
    if rad <= 0.0:
        raise ValueError("radius must be positive")
    c = np.asarray(center, dtype=np.float64)

    def _phi(pts: np.ndarray) -> np.ndarray:
        return np.linalg.norm(
            np.atleast_2d(np.asarray(pts, np.float64)) - c[None, :], axis=1
        ) - rad

    def _grad(pts: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(np.asarray(pts, np.float64)) - c[None, :]
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-30)

    def _param(u: np.ndarray, v: np.ndarray) -> tuple[
        np.ndarray, np.ndarray, np.ndarray
    ]:
        th, ph = np.pi * u, 2.0 * np.pi * v
        st, ct, cp, sp = np.sin(th), np.cos(th), np.cos(ph), np.sin(ph)
        nrm = np.column_stack([st * cp, st * sp, ct])
        return c[None, :] + rad * nrm, nrm, (2.0 * (np.pi**2) * rad * rad) * st

    return SmoothDomain3D(
        name="ball", phi=_phi, grad_phi=_grad, bbox_min=c - rad, bbox_max=c + rad,
        surface_parametrization=_param,
        geometry_params={
            "radius": rad, "center": (float(c[0]), float(c[1]), float(c[2]))
        },
        geometry_kind="ball",
    )


def make_wavy_torus_domain(
    major_radius: float = 1.0, minor_radius: float = 0.35, wave_amp: float = 0.05,
    m: int = 3, n: int = 2,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a corrugated 3D wavy torus ``r = r0 + a cos(m phi) cos(n theta)``."""
    r_maj, r0, amp = float(major_radius), float(minor_radius), float(wave_amp)
    if r0 <= abs(amp) or r_maj <= r0 + abs(amp):
        raise ValueError("require |wave_amp| < minor_radius and r0 + |a| < R0")
    c, mi, ni = np.asarray(center, dtype=np.float64), int(m), int(n)

    def _phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, np.float64)) - c[None, :]
        xi = np.hypot(p[:, 0], p[:, 1]) - r_maj
        if amp == 0.0:
            return np.hypot(xi, p[:, 2]) - r0
        ap, at = np.arctan2(p[:, 1], p[:, 0]), np.arctan2(p[:, 2], xi)
        return np.hypot(xi, p[:, 2]) - (r0 + amp * np.cos(mi * ap) * np.cos(ni * at))

    def _grad(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, np.float64)) - c[None, :]
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        rho = np.maximum(np.hypot(x, y), 1e-30)
        xi = rho - r_maj
        rt = np.maximum(np.hypot(xi, z), 1e-30)
        gxr, gyr = x / rho, y / rho
        if amp == 0.0:
            return np.column_stack([(xi / rt) * gxr, (xi / rt) * gyr, z / rt])
        ap, at = np.arctan2(y, x), np.arctan2(z, xi)
        dp = amp * mi * np.sin(mi * ap) * np.cos(ni * at)
        dt = amp * ni * np.cos(mi * ap) * np.sin(ni * at)
        gx = (xi / rt) * gxr - dp * (y / (rho * rho)) - dt * (z * gxr / (rt * rt))
        gy = (xi / rt) * gyr + dp * (x / (rho * rho)) - dt * (z * gyr / (rt * rt))
        return np.stack([gx, gy, (z / rt) + dt * (xi / (rt * rt))], axis=1)

    def _param(u: np.ndarray, v: np.ndarray) -> tuple[
        np.ndarray, np.ndarray, np.ndarray
    ]:
        pts, nrm, jac, _, _ = _eval_torus_surface(
            2.0 * np.pi * u, 2.0 * np.pi * v, r_maj, r0, amp, mi, ni, c
        )
        return pts, nrm, (4.0 * np.pi * np.pi) * jac

    rt_max = r0 + abs(amp)
    r_out = r_maj + rt_max
    return SmoothDomain3D(
        name="wavy_torus", phi=_phi, grad_phi=_grad,
        bbox_min=c + np.array([-r_out, -r_out, -rt_max]),
        bbox_max=c + np.array([r_out, r_out, rt_max]),
        surface_parametrization=_param,
        geometry_params={
            "major_radius": r_maj, "minor_radius": r0, "wave_amp": amp,
            "m": mi, "n": ni, "center": (float(c[0]), float(c[1]), float(c[2])),
        },
        geometry_kind="wavy_torus",
    )


def make_torus_domain(
    major_radius: float = 1.0, minor_radius: float = 0.35,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Construct smooth 3D torus ``(rho - R)^2 + z^2 - r^2 < 0``."""
    r_maj, r_min = float(major_radius), float(minor_radius)
    if r_min <= 0.0 or r_maj <= r_min:
        raise ValueError("require 0 < minor_radius < major_radius")
    c = np.asarray(center, dtype=np.float64)

    def _phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, np.float64)) - c[None, :]
        xi = np.hypot(p[:, 0], p[:, 1]) - r_maj
        return xi * xi + p[:, 2] * p[:, 2] - r_min * r_min

    def _grad(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, np.float64)) - c[None, :]
        rho = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-30)
        fac = 2.0 * (rho - r_maj) / rho
        return np.stack([fac * p[:, 0], fac * p[:, 1], 2.0 * p[:, 2]], axis=1)

    base = make_wavy_torus_domain(r_maj, r_min, 0.0, 0, 0, c)
    return replace(
        base, name="torus", phi=_phi, grad_phi=_grad, geometry_kind="torus"
    )


def make_parametric_domain(
    surface: Any, *, phi: Callable[[np.ndarray], np.ndarray] | None = None,
    grad_phi: Callable[
        [np.ndarray], np.ndarray
    ] | None = None, name: str | None = None,
) -> SmoothDomain3D:
    """Wrap any ``ParametricSurface3D`` as a :class:`SmoothDomain3D`."""
    pts0 = surface.build_base_panels(panel_side=0.25, order=6).nodes.reshape(-1, 3)
    a_d, b_d = surface.param_domain
    span_d = float(b_d - a_d)
    ug, vg = np.meshgrid(
        np.linspace(a_d, b_d, 17), np.linspace(a_d, b_d, 17), indexing="ij"
    )
    uf, vf = ug.ravel(), vg.ravel()
    end_pts = [pts0]
    for ch in range(int(surface.n_charts)):
        end_pts.append(
            surface.eval_jet(np.full(len(uf), ch, dtype=np.int64), uf, vf)[:, 0, :]
        )
    all_pts = np.vstack(end_pts)
    lo_raw, hi_raw = np.min(all_pts, axis=0), np.max(all_pts, axis=0)
    pad = 1.0e-3 * max(float(np.max(hi_raw - lo_raw)), 1.0)
    lo_box, hi_box = lo_raw - pad, hi_raw + pad

    def _param(u01: np.ndarray, v01: np.ndarray) -> tuple[
        np.ndarray, np.ndarray, np.ndarray
    ]:
        ua = a_d + span_d * np.asarray(u01, np.float64).ravel()
        va = a_d + span_d * np.asarray(v01, np.float64).ravel()
        jet = surface.eval_jet(np.zeros(len(ua), dtype=np.int64), ua, va)
        nrm, area = surface.eval_normals_and_area(jet)
        return jet[:, 0, :], nrm, (span_d * span_d) * area

    def _phi_def(pts: np.ndarray) -> np.ndarray:
        return -surface.find_foot_points(np.atleast_2d(np.asarray(
            pts, np.float64
        ))).depth

    def _grad_def(pts: np.ndarray) -> np.ndarray:
        return surface.find_foot_points(np.atleast_2d(np.asarray(
            pts, np.float64
        ))).normal

    return SmoothDomain3D(
        name=name or getattr(surface, "name", "parametric") or "parametric",
        phi=_phi_def if phi is None else phi,
        grad_phi=_grad_def if grad_phi is None else grad_phi,
        bbox_min=lo_box, bbox_max=hi_box,
        surface_parametrization=_param if surface.n_charts == 1 else None,
        geometry_params={
            "param_domain": (a_d, b_d), "n_charts": int(surface.n_charts)
        },
        geometry_kind="parametric", parametric_surface=surface,
    )
