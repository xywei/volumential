# SPDX-License-Identifier: MIT
"""Smooth 3D implicit domains, analytic constructors, and geometry checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _orthonormal_frame_from_normal,
)


if TYPE_CHECKING:
    from collections.abc import Callable

@dataclass(frozen=True)
class SmoothDomain3D:
    """Smooth 3D domain defined by a level-set function ``phi(x) < 0`` inside.

    Args:
        name: Human-readable geometry label (informational only; never used
            for solver dispatch).
        phi: Callable mapping ``(n, 3)`` points to signed level-set values
            (negative inside, zero on boundary, positive outside).
        grad_phi: Callable mapping ``(n, 3)`` points to outward gradient
            vectors of shape ``(n, 3)``.
        bbox_min: Lower corner ``(3,)`` of a tight axis-aligned bounding box.
        bbox_max: Upper corner ``(3,)`` of a tight axis-aligned bounding box.
        surface_parametrization: Optional callable ``(u, v) -> (pts, nrm, jac)``
            on ``[0, 1] x [0, 1]`` for high-order surface integration.
        geometry_params: Dictionary of analytic geometry parameters used by
            intrinsic-chart BIE solvers.
        geometry_kind: Explicit geometry family identifier (``"general"``,
            ``"halfspace"``, ``"ball"``, ``"torus"``, or ``"wavy_torus"``).
            Analytic shortcuts and intrinsic-chart BIE solvers dispatch on
            ``geometry_kind`` (never ``name``) and validate against ``phi``.
    """

    name: str
    phi: Callable[[np.ndarray], np.ndarray]
    grad_phi: Callable[[np.ndarray], np.ndarray]
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    surface_parametrization: (
        Callable[
            [np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ]
        | None
    ) = None
    geometry_params: dict[str, float | int | tuple[float, float, float]] = field(
        default_factory=dict
    )
    geometry_kind: str = "general"

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        """Return a boolean mask indicating points strictly inside the domain."""
        return self.phi(pts) < 0.0

    def outward_normal(self, pts: np.ndarray) -> np.ndarray:
        """Return unit outward normals at ``pts`` of shape ``(n, 3)``."""
        grad = self.grad_phi(pts)
        nrm = np.linalg.norm(grad, axis=1, keepdims=True)
        return grad / np.maximum(nrm, 1e-30)


def make_halfspace_domain(
    normal: tuple[float, float, float] | np.ndarray = (1.0, 0.0, 0.0),
    offset: float = 0.0,
    bbox_halfwidth: float = 2.0,
) -> SmoothDomain3D:
    """Create a planar half-space ``dot(x, normal) - offset < 0``.

    Args:
        normal: Outward unit normal direction.
        offset: Signed plane offset along the unit normal.
        bbox_halfwidth: Half-width of the nominal bounding box.

    Returns:
        A :class:`SmoothDomain3D` representing the planar half-space.
    """
    n_vec = np.asarray(normal, dtype=np.float64)
    n_vec = n_vec / float(np.linalg.norm(n_vec))
    off = float(offset)

    def phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return p @ n_vec - off

    def grad_phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return np.broadcast_to(n_vec[None, :], p.shape).copy()

    hw = float(bbox_halfwidth)
    return SmoothDomain3D(
        name="halfspace",
        phi=phi,
        grad_phi=grad_phi,
        bbox_min=np.array([-hw, -hw, -hw], dtype=np.float64),
        bbox_max=np.array([hw, hw, hw], dtype=np.float64),
        geometry_params={
            "offset": off,
            "normal": (float(n_vec[0]), float(n_vec[1]), float(n_vec[2])),
        },
        geometry_kind="halfspace",
    )


def make_ball_domain(
    radius: float = 1.0,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a 3D ball ``|x - center| < radius``.

    Args:
        radius: Sphere radius (must be positive).
        center: Sphere center coordinates.

    Returns:
        A :class:`SmoothDomain3D` with analytic level set and spherical surface
        parametrization.
    """
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    c = np.asarray(center, dtype=np.float64)
    rad = float(radius)

    def phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - c[None, :]
        return np.sum(p * p, axis=1) - rad * rad

    def grad_phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - c[None, :]
        return 2.0 * p

    def surf_param(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.pi * u
        phi_a = 2.0 * np.pi * v
        st, ct = np.sin(theta), np.cos(theta)
        sp, cp = np.sin(phi_a), np.cos(phi_a)
        nrm = np.stack([st * cp, st * sp, ct], axis=-1)
        pts = c[None, :] + rad * nrm
        jac = (2.0 * np.pi * np.pi) * (rad * rad) * st
        return pts, nrm, jac

    return SmoothDomain3D(
        name="ball",
        phi=phi,
        grad_phi=grad_phi,
        bbox_min=c - rad,
        bbox_max=c + rad,
        surface_parametrization=surf_param,
        geometry_params={
            "radius": rad,
            "center": (float(c[0]), float(c[1]), float(c[2])),
        },
        geometry_kind="ball",
    )


def make_torus_domain(
    major_radius: float = 1.0,
    minor_radius: float = 0.35,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a smooth 3D torus around the z-axis.

    Args:
        major_radius: Distance from the z-axis to the tube centerline.
        minor_radius: Tube cross-section radius (``0 < minor < major``).
        center: Torus center coordinates.

    Returns:
        A :class:`SmoothDomain3D` with smooth level set and toroidal surface
        parametrization.
    """
    if minor_radius <= 0.0 or major_radius <= minor_radius:
        raise ValueError("require 0 < minor_radius < major_radius")
    c = np.asarray(center, dtype=np.float64)
    r_maj = float(major_radius)
    r_min = float(minor_radius)

    def phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - c[None, :]
        rho = np.hypot(p[:, 0], p[:, 1])
        xi = rho - r_maj
        return xi * xi + p[:, 2] * p[:, 2] - r_min * r_min

    def grad_phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - c[None, :]
        rho = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-30)
        fac = 2.0 * (rho - r_maj) / rho
        return np.stack([fac * p[:, 0], fac * p[:, 1], 2.0 * p[:, 2]], axis=1)

    def surf_param(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi_a = 2.0 * np.pi * u
        theta = 2.0 * np.pi * v
        cp, sp = np.cos(phi_a), np.sin(phi_a)
        ct, st = np.cos(theta), np.sin(theta)
        rho = r_maj + r_min * ct
        pts = c[None, :] + np.stack([rho * cp, rho * sp, r_min * st], axis=-1)
        nrm = np.stack([ct * cp, ct * sp, st], axis=-1)
        jac = (4.0 * np.pi * np.pi) * r_min * rho
        return pts, nrm, jac

    r_out = r_maj + r_min
    return SmoothDomain3D(
        name="torus",
        phi=phi,
        grad_phi=grad_phi,
        bbox_min=c + np.array([-r_out, -r_out, -r_min], dtype=np.float64),
        bbox_max=c + np.array([r_out, r_out, r_min], dtype=np.float64),
        surface_parametrization=surf_param,
        geometry_params={
            "major_radius": r_maj,
            "minor_radius": r_min,
            "wave_amp": 0.0,
            "m": 0,
            "n": 0,
            "center": (float(c[0]), float(c[1]), float(c[2])),
        },
        geometry_kind="torus",
    )


def make_wavy_torus_domain(
    major_radius: float = 1.0,
    minor_radius: float = 0.35,
    wave_amp: float = 0.05,
    m: int = 3,
    n: int = 2,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a corrugated 3D wavy torus ``r = r0 + a cos(m phi) cos(n theta)``.

    Args:
        major_radius: Torus major radius ``R0``.
        minor_radius: Mean tube radius ``r0``.
        wave_amp: Corrugation amplitude ``a``.
        m: Toroidal wave mode number.
        n: Poloidal wave mode number.
        center: Center coordinates.

    Returns:
        A :class:`SmoothDomain3D` with analytic level set, analytic gradient,
        and exact toroidal surface parametrization.
    """
    r_maj = float(major_radius)
    r0 = float(minor_radius)
    amp = float(wave_amp)
    if r0 <= abs(amp) or r_maj <= r0 + abs(amp):
        raise ValueError("require |wave_amp| < minor_radius and r0 + |a| < R0")
    c = np.asarray(center, dtype=np.float64)
    m_int = int(m)
    n_int = int(n)

    def phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - c[None, :]
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        rho = np.hypot(x, y)
        xi = rho - r_maj
        r_tube = np.hypot(xi, z)
        ang_phi = np.arctan2(y, x)
        ang_theta = np.arctan2(z, xi)
        r_surf = r0 + amp * np.cos(m_int * ang_phi) * np.cos(n_int * ang_theta)
        return r_tube - r_surf

    def grad_phi(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64)) - c[None, :]
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        rho = np.maximum(np.hypot(x, y), 1e-30)
        rho2 = rho * rho
        xi = rho - r_maj
        r_tube = np.maximum(np.hypot(xi, z), 1e-30)
        r_tube2 = r_tube * r_tube
        ang_phi = np.arctan2(y, x)
        ang_theta = np.arctan2(z, xi)

        cm, sm = np.cos(m_int * ang_phi), np.sin(m_int * ang_phi)
        cn, sn = np.cos(n_int * ang_theta), np.sin(n_int * ang_theta)
        d_phi_coeff = amp * m_int * sm * cn
        d_theta_coeff = amp * n_int * cm * sn
        grho_x = x / rho
        grho_y = y / rho

        gx = (
            (xi / r_tube) * grho_x
            + d_phi_coeff * (-y / rho2)
            + d_theta_coeff * (-z * grho_x / r_tube2)
        )
        gy = (
            (xi / r_tube) * grho_y
            + d_phi_coeff * (x / rho2)
            + d_theta_coeff * (-z * grho_y / r_tube2)
        )
        gz = (z / r_tube) + d_theta_coeff * (xi / r_tube2)
        return np.stack([gx, gy, gz], axis=1)

    def surf_param(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phi_a = 2.0 * np.pi * u
        theta = 2.0 * np.pi * v
        pts_s, nrm_s, jac_s, _, _ = _eval_torus_surface(
            phi_a, theta, r_maj, r0, amp, m_int, n_int, c
        )
        return pts_s, nrm_s, (4.0 * np.pi * np.pi) * jac_s

    r_max_tube = r0 + abs(amp)
    r_out = r_maj + r_max_tube
    return SmoothDomain3D(
        name="wavy_torus",
        phi=phi,
        grad_phi=grad_phi,
        bbox_min=c + np.array([-r_out, -r_out, -r_max_tube], dtype=np.float64),
        bbox_max=c + np.array([r_out, r_out, r_max_tube], dtype=np.float64),
        surface_parametrization=surf_param,
        geometry_params={
            "major_radius": r_maj,
            "minor_radius": r0,
            "wave_amp": amp,
            "m": m_int,
            "n": n_int,
            "center": (float(c[0]), float(c[1]), float(c[2])),
        },
        geometry_kind="wavy_torus",
    )


_SPHERE_VERIFY_DIRS = np.array(
    [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)
_SPHERE_VERIFY_DIRS = _SPHERE_VERIFY_DIRS / np.linalg.norm(
    _SPHERE_VERIFY_DIRS, axis=1, keepdims=True
)
_SPHERE_VERIFY_DIRS.setflags(write=False)


def _verify_analytic_geometry(
    domain: SmoothDomain3D, *, tol: float = 1e-9
) -> str | None:
    """Return validated ``geometry_kind`` if ``phi`` matches analytic params.

    Never inspects ``domain.name``: dispatches strictly on
    ``domain.geometry_kind`` and checks that sample points on the analytic
    boundary satisfy
    ``|phi(x)| / ||grad_phi(x)|| <= tol * domain_size + 64 * eps * coord_norm``
    with matching outward normal orientation.
    """
    kind = domain.geometry_kind
    params = domain.geometry_params
    domain_size = 1.0
    if kind == "halfspace" and "normal" in params and "offset" in params:
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_mag = float(np.linalg.norm(n_vec))
        off_raw = params["offset"]
        if n_mag <= 1e-14 or not isinstance(off_raw, int | float):
            return None
        n_hat = n_vec / n_mag
        frame = _orthonormal_frame_from_normal(n_hat)
        t1, t2 = frame[:, 1], frame[:, 2]
        bbox_span = float(np.max(domain.bbox_max - domain.bbox_min))
        domain_size = max(bbox_span, 1e-30)
        scale = max(bbox_span * 0.1, 1e-12)
        p0 = float(off_raw) * n_hat
        pts = np.vstack(
            [
                p0,
                p0 + scale * t1,
                p0 - scale * t1,
                p0 + scale * t2,
                p0 - scale * t2,
                p0 + 0.5 * scale * (t1 + t2),
            ]
        )
        nrms = np.broadcast_to(n_hat[None, :], pts.shape)
    elif kind == "ball" and "radius" in params and "center" in params:
        rad_raw = params["radius"]
        if not isinstance(rad_raw, int | float) or float(rad_raw) <= 0.0:
            return None
        rad = float(rad_raw)
        ctr = np.asarray(params["center"], dtype=np.float64)
        if ctr.shape != (3,):
            return None
        domain_size = rad
        pts = ctr[None, :] + rad * _SPHERE_VERIFY_DIRS
        nrms = _SPHERE_VERIFY_DIRS
    elif (
        kind in {"torus", "wavy_torus"}
        and "major_radius" in params
        and "minor_radius" in params
    ):
        rmaj_raw = params["major_radius"]
        rmin_raw = params["minor_radius"]
        amp_raw = params.get("wave_amp", 0.0)
        m_raw = params.get("m", 0)
        n_raw = params.get("n", 0)
        if not (
            isinstance(rmaj_raw, int | float)
            and isinstance(rmin_raw, int | float)
            and isinstance(amp_raw, int | float)
            and isinstance(m_raw, int | float)
            and isinstance(n_raw, int | float)
        ):
            return None
        ctr = np.asarray(params.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)
        if ctr.shape != (3,):
            return None
        domain_size = max(
            abs(float(rmaj_raw)) + abs(float(rmin_raw)) + abs(float(amp_raw)),
            1e-30,
        )
        p_ang = np.linspace(0.13, 2.0 * math.pi - 0.19, 4)
        t_ang = np.linspace(0.21, 2.0 * math.pi - 0.17, 4)
        pp, tt = np.meshgrid(p_ang, t_ang, indexing="ij")
        pts, nrms, _, _, _ = _eval_torus_surface(
            pp.ravel(),
            tt.ravel(),
            float(rmaj_raw),
            float(rmin_raw),
            float(amp_raw),
            int(m_raw),
            int(n_raw),
            ctr,
        )
    else:
        return None

    phi_v = domain.phi(pts)
    grad_v = domain.grad_phi(pts)
    grad_m = np.linalg.norm(grad_v, axis=1)
    if not bool(np.all(np.isfinite(phi_v))) or not bool(np.all(grad_m > 1e-30)):
        return None
    surf_err = np.abs(phi_v) / grad_m
    coord_norm = float(np.max(np.linalg.norm(pts, axis=1)))
    eps_fp64 = float(np.finfo(np.float64).eps)
    err_limit = tol * domain_size + 64.0 * eps_fp64 * coord_norm
    if float(np.max(surf_err)) > err_limit:
        return None
    cos_align = np.sum((grad_v / grad_m[:, None]) * nrms, axis=1)
    if float(np.min(cos_align)) < 1.0 - 1e-6:
        return None
    return kind


def _validate_bie_boundary_points(
    domain: SmoothDomain3D,
    boundary_points: np.ndarray,
    *,
    tol: float = 1e-9,
) -> None:
    """Verify all generated BIE boundary points lie on ``domain.phi == 0``."""
    pts = np.atleast_2d(np.asarray(boundary_points, dtype=np.float64))
    if len(pts) == 0:
        return
    bbox_span = float(np.max(domain.bbox_max - domain.bbox_min))
    domain_size = max(0.5 * bbox_span, 1e-30)
    coord_norm = float(np.max(np.linalg.norm(pts, axis=1)))
    eps_fp64 = float(np.finfo(np.float64).eps)
    err_limit = tol * domain_size + 64.0 * eps_fp64 * coord_norm
    phi_v = domain.phi(pts)
    grad_v = domain.grad_phi(pts)
    grad_m = np.linalg.norm(grad_v, axis=1)
    if not bool(np.all(np.isfinite(phi_v))) or not bool(np.all(grad_m > 1e-30)):
        raise ValueError(
            "domain.phi/grad_phi invalid on generated BIE boundary points "
            f"(geometry_kind={domain.geometry_kind!r}, name={domain.name!r})"
        )
    surf_err = np.abs(phi_v) / grad_m
    max_err = float(np.max(surf_err))
    if max_err > err_limit:
        raise ValueError(
            "domain.phi does not match analytic BIE surface on generated "
            f"boundary points: max |phi| / ||grad_phi|| = {max_err:.2e} "
            f"(limit {err_limit:.2e}, geometry_kind={domain.geometry_kind!r}, "
            f"name={domain.name!r})"
        )


def _eval_torus_surface(
    phi: np.ndarray,
    theta: np.ndarray,
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate torus or wavy-torus surface points, normals, Jacobian, tangents."""
    cp, sp = np.cos(phi), np.sin(phi)
    ct, st = np.cos(theta), np.sin(theta)
    if wave_amp == 0.0:
        r = np.full_like(phi, minor_radius, dtype=np.float64)
        dr_dphi = np.zeros_like(phi, dtype=np.float64)
        dr_dth = np.zeros_like(phi, dtype=np.float64)
    else:
        cm, sm = np.cos(m * phi), np.sin(m * phi)
        cn, sn = np.cos(n * theta), np.sin(n * theta)
        r = minor_radius + wave_amp * cm * cn
        dr_dphi = -wave_amp * m * sm * cn
        dr_dth = -wave_amp * n * cm * sn

    rho = major_radius + r * ct
    x = rho * cp
    y = rho * sp
    z = r * st
    drho_dphi = dr_dphi * ct
    drho_dth = dr_dth * ct - r * st

    t_phi = np.stack(
        [drho_dphi * cp - rho * sp, drho_dphi * sp + rho * cp, dr_dphi * st],
        axis=-1,
    )
    t_th = np.stack(
        [drho_dth * cp, drho_dth * sp, dr_dth * st + r * ct],
        axis=-1,
    )
    cross = np.cross(t_phi, t_th)
    jac = np.linalg.norm(cross, axis=-1)
    nrm = cross / np.maximum(jac[..., None], 1e-30)
    pts = np.stack([x, y, z], axis=-1) + center
    return pts, nrm, jac, t_phi, t_th


def _eval_torus_surface_scalar_deriv2(
    phi: float,
    theta: float,
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Evaluate scalar torus/wavy-torus point, normal, first and second derivs."""
    cp = math.cos(phi)
    sp = math.sin(phi)
    ct = math.cos(theta)
    st = math.sin(theta)
    if wave_amp == 0.0:
        r = minor_radius
        rp = 0.0
        rt = 0.0
        rpp = 0.0
        rpt = 0.0
        rtt = 0.0
    else:
        cm = math.cos(m * phi)
        sm = math.sin(m * phi)
        cn = math.cos(n * theta)
        sn = math.sin(n * theta)
        r = minor_radius + wave_amp * cm * cn
        rp = -wave_amp * m * sm * cn
        rt = -wave_amp * n * cm * sn
        rpp = -wave_amp * (m * m) * cm * cn
        rpt = wave_amp * (m * n) * sm * sn
        rtt = -wave_amp * (n * n) * cm * cn

    rho = major_radius + r * ct
    rho_p = rp * ct
    rho_t = rt * ct - r * st
    rho_pp = rpp * ct
    rho_pt = rpt * ct - rp * st
    rho_tt = rtt * ct - 2.0 * rt * st - r * ct

    pt = np.array(
        [
            float(center[0]) + rho * cp,
            float(center[1]) + rho * sp,
            float(center[2]) + r * st,
        ],
        dtype=np.float64,
    )
    tp = np.array(
        [rho_p * cp - rho * sp, rho_p * sp + rho * cp, rp * st],
        dtype=np.float64,
    )
    tt = np.array(
        [rho_t * cp, rho_t * sp, rt * st + r * ct],
        dtype=np.float64,
    )
    tpp = np.array(
        [
            (rho_pp - rho) * cp - 2.0 * rho_p * sp,
            (rho_pp - rho) * sp + 2.0 * rho_p * cp,
            rpp * st,
        ],
        dtype=np.float64,
    )
    tpt = np.array(
        [
            rho_pt * cp - rho_t * sp,
            rho_pt * sp + rho_t * cp,
            rpt * st + rp * ct,
        ],
        dtype=np.float64,
    )
    ttt = np.array(
        [rho_tt * cp, rho_tt * sp, (rtt - r) * st + 2.0 * rt * ct],
        dtype=np.float64,
    )
    cross = np.cross(tp, tt)
    jac = float(np.linalg.norm(cross))
    nrm = cross / max(jac, 1e-30)
    return pt, nrm, tp, tt, tpp, tpt, ttt
