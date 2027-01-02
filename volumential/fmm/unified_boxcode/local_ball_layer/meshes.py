# SPDX-License-Identifier: MIT
"""2D curve and 3D surface panel mesh structures and constructors."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss


LayerKernelKind = Literal["laplace", "yukawa", "helmholtz", "stokeslet"]
PotentialKind = Literal["single", "double", "stokeslet"]
LayerList1Mode = Literal["auto", "cheb_direct", "proxy_windowed"]
VALID_LAYER_KERNELS = frozenset({"laplace", "yukawa", "helmholtz", "stokeslet"})
VALID_POTENTIAL_KINDS = frozenset({"single", "double", "stokeslet"})
VALID_LAYER_LIST1_MODES = frozenset({"auto", "cheb_direct", "proxy_windowed"})
_CU, _CV = np.array([-1.0, 1.0, -1.0, 1.0]), np.array([-1.0, -1.0, 1.0, 1.0])
_f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)  # noqa: E731
def _panel_grid_2d(ue: np.ndarray, ve: np.ndarray) -> tuple[np.ndarray, ...]:
    a = lambda x, y: (g.ravel() for g in np.meshgrid(x, y, indexing="ij"))  # noqa: E731
    return (*a(0.5 * (ue[:-1] + ue[1:]), 0.5 * (ve[:-1] + ve[1:])),
            *a(0.5 * (ue[1:] - ue[:-1]), 0.5 * (ve[1:] - ve[:-1])))
class _PanelMeshMixin:
    dim: ClassVar[int]
    _h_field: ClassVar[str]
    n_panels: int
    quad_order: int
    n_nodes = property(
        lambda s: int(s.n_panels * (s.quad_order ** (s.dim - 1))),
        doc="Total number of quadrature nodes.",
    )
    min_panel_h = property(
        lambda s: float(np.min(getattr(s, s._h_field))),
        doc="Minimum panel characteristic size across the mesh.",
    )
    max_panel_h = property(
        lambda s: float(np.max(getattr(s, s._h_field))),
        doc="Maximum panel characteristic size across the mesh.",
    )
@dataclass(frozen=True)
class CurvePanelMesh2D(_PanelMeshMixin):
    """Closed smooth 2D curve discretized into Gauss--Legendre panels."""
    dim: ClassVar[int] = 2
    _h_field: ClassVar[str] = "panel_lengths"
    name: str
    n_panels: int
    quad_order: int
    nodes: np.ndarray
    normals: np.ndarray
    quad_weights: np.ndarray
    panel_lengths: np.ndarray
    theta_edges: np.ndarray
    eval_param: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]
@dataclass(frozen=True)
class SurfacePanelMesh3D(_PanelMeshMixin):
    """Closed smooth 3D surface discretized into GL quad panels."""
    dim: ClassVar[int] = 3
    _h_field: ClassVar[str] = "panel_widths"
    name: str
    n_panels: int
    quad_order: int
    nodes: np.ndarray
    normals: np.ndarray
    quad_weights: np.ndarray
    panel_nodes: np.ndarray
    panel_normals: np.ndarray
    panel_jacobians: np.ndarray
    panel_weights: np.ndarray
    panel_corners: np.ndarray
    panel_widths: np.ndarray
def _build_curve_mesh_2d(
    name: str, n_p: int, q: int,
    ev: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> CurvePanelMesh2D:
    gx, gw, ed = *leggauss(q), np.linspace(0.0, 2.0 * math.pi, n_p + 1)
    tm, th = 0.5 * (ed[:-1] + ed[1:]), 0.5 * (ed[1:] - ed[:-1])
    c, n, spd = ev(tm[:, None] + th[:, None] * gx[None])
    wp = spd * th[:, None] * gw[None]
    return CurvePanelMesh2D(
        name, int(n_p), int(q), _f64(c.reshape(-1, 2)), _f64(n.reshape(-1, 2)),
        _f64(wp.reshape(-1)), _f64(wp.sum(1)), ed, ev,
    )
def make_circle_mesh_2d(
    n_panels: int = 32, quad_order: int = 16, *, radius: float = 1.0
) -> CurvePanelMesh2D:
    """Build a smooth panel-wise Gauss--Legendre mesh on a 2D circle."""
    if n_panels < 4 or quad_order < 2:
        raise ValueError(f"Invalid circle params: {(n_panels, quad_order)!r}")
    def _ev(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(th, np.float64)
        c, s = np.cos(t), np.sin(t)
        return (np.stack([radius * c, radius * s], -1), np.stack([c, s], -1),
                np.full_like(t, float(radius)))
    return _build_curve_mesh_2d(f"circle_r{radius:g}", n_panels, quad_order, _ev)
def make_star_curve_mesh_2d(
    n_panels: int = 64, quad_order: int = 16, *, n_petals: int = 5,
    amplitude: float = 0.3,
) -> CurvePanelMesh2D:
    """Build a smooth panel-wise Gauss--Legendre mesh on a 2D star curve."""
    if n_panels < 8 or not (0.0 <= amplitude < 0.7):
        raise ValueError(f"Invalid star params: {(n_panels, amplitude)!r}")
    def _ev(th: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(th, np.float64)
        c, s = np.cos(t), np.sin(t)
        r, dr = (1.0 + amplitude * np.cos(n_petals * t),
                 -amplitude * n_petals * np.sin(n_petals * t))
        dx, dy = dr * c - r * s, dr * s + r * c
        sp = np.hypot(dx, dy)
        return np.stack([r * c, r * s], -1), np.stack([dy / sp, -dx / sp], -1), sp
    return _build_curve_mesh_2d(f"star_{n_petals}p", n_panels, quad_order, _ev)
def _assemble_surface_mesh_3d(
    name: str, q: int, ev: Callable[..., Any]
) -> SurfacePanelMesh3D:
    if q < 2 or q % 2 != 0:
        raise ValueError(f"quad_order must be even >= 2, got {q!r}")
    gx, gw = leggauss(q)
    gu, gv = np.meshgrid(gx, gx, indexing="ij")
    pn, pnrm, pj = ev(gu.ravel(), gv.ravel())
    pw = pj * (gw[:, None] * gw[None]).ravel()[None]
    return SurfacePanelMesh3D(
        name, int(pn.shape[0]), int(q), _f64(pn.reshape(-1, 3)),
        _f64(pnrm.reshape(-1, 3)), _f64(pw.reshape(-1)), _f64(pn), _f64(pnrm),
        _f64(pj), _f64(pw), _f64(ev(_CU, _CV)[0]), _f64(np.sqrt(pw.sum(1))),
    )
def _build_sphere_like_mesh_3d(
    name: str, m: int, q: int,
    rad_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> SurfacePanelMesh3D:
    if m < 1:
        raise ValueError("panels_per_face_side must be >= 1")
    faces = []
    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c0, o1, o2, no = (np.zeros(3) for _ in range(4))
                c0[ax], c0[a1], c0[a2] = -1.0, s1, s2
                c1 = c0.copy()
                c1[ax], o1[a1], o2[a2], no[a1], no[a2] = 1.0, 2 * s1, 2 * s2, s1, s2
                if float(np.dot(np.cross(o1 - c0, o2 - c0), no)) < 0.0:
                    o1, o2 = o2, o1
                faces.append(np.stack([c0, o1, o2, c1]))
    m, ed = int(m), np.linspace(-1.0, 1.0, int(m) + 1)
    n_p, fv = 12 * m * m, np.repeat(np.stack(faces), m * m, axis=0)
    um, vm, uh, vh = (np.tile(a, 12)[:, None] for a in _panel_grid_2d(ed, ed))
    def _ev(up: np.ndarray, vp: np.ndarray):
        uu, vv = um + uh * up[None], vm + vh * vp[None]
        omu, opu = 0.5 * (1.0 - uu)[..., None], 0.5 * (1.0 + uu)[..., None]
        omv, opv = 0.5 * (1.0 - vv)[..., None], 0.5 * (1.0 + vv)[..., None]
        v00, v10, v01, v11 = (fv[:, i : i + 1, :] for i in range(4))
        qv = omu * omv * v00 + opu * omv * v10 + omu * opv * v01 + opu * opv * v11
        nq = np.linalg.norm(qv, axis=-1, keepdims=True)
        qh = qv / nq
        rf, gf = rad_fn(qh.reshape(-1, 3))
        rad, grad = rf.reshape(n_p, -1, 1), gf.reshape(n_p, -1, 3)
        def _dp(dq: np.ndarray) -> np.ndarray:
            dh = (dq - np.sum(qh * dq, -1, keepdims=True) * qh) / nq
            return np.sum(grad * dh, -1, keepdims=True) * qh + rad * dh
        cr = np.cross(
            _dp((0.5 * uh)[..., None] * (omv * (v10 - v00) + opv * (v11 - v01))),
            _dp((0.5 * vh)[..., None] * (omu * (v01 - v00) + opu * (v11 - v10))),
        )
        jac = np.linalg.norm(cr, axis=-1)
        return rad * qh, cr / jac[..., None], jac
    return _assemble_surface_mesh_3d(name, q, _ev)
def make_sphere_mesh_3d(
    panels_per_face_side: int = 4, quad_order: int = 8, *, radius: float = 1.0
) -> SurfacePanelMesh3D:
    """Build a quasi-uniform 12-face quad-panel mesh on the 3D sphere."""
    return _build_sphere_like_mesh_3d(
        f"sphere_r{radius:g}", panels_per_face_side, quad_order,
        lambda qh: (np.full(len(qh), float(radius)), np.zeros_like(qh)),
    )
def make_bumpy_sphere_mesh_3d(
    panels_per_face_side: int = 4, quad_order: int = 8, *, amplitude: float = 0.15
) -> SurfacePanelMesh3D:
    """Build a smooth deformed bumpy sphere surface quad-panel mesh."""
    return _build_sphere_like_mesh_3d(
        f"bumpy_sphere_a{amplitude:g}", panels_per_face_side, quad_order,
        lambda q: (
            1.0 + amplitude * (q[:, 0] ** 2 * q[:, 1] - (1.0 / 3.0) * q[:, 2] ** 3),
            amplitude * np.stack(
                [2.0 * q[:, 0] * q[:, 1], q[:, 0] ** 2, -(q[:, 2] ** 2)], -1
            ),
        ),
    )
def make_torus_mesh_3d(
    n_u: int = 16, n_v: int = 12, quad_order: int = 8, *,
    major_radius: float = 1.0, minor_radius: float = 0.4,
) -> SurfacePanelMesh3D:
    """Build a smooth periodic quad-panel mesh on a 3D torus."""
    if n_u < 4 or n_v < 4 or not (0.0 < minor_radius < major_radius):
        raise ValueError(f"Invalid torus params: {(n_u, n_v, minor_radius)!r}")
    tmf, pmf, thf, phf = (a[:, None] for a in _panel_grid_2d(
        np.linspace(0.0, 2.0 * math.pi, n_u + 1),
        np.linspace(0.0, 2.0 * math.pi, n_v + 1),
    ))
    def _ev(up: np.ndarray, vp: np.ndarray):
        t, p = tmf + thf * up[None], pmf + phf * vp[None]
        ct, st, cp, sp = np.cos(t), np.sin(t), np.cos(p), np.sin(p)
        rho = major_radius + minor_radius * cp
        return (np.stack([rho * ct, rho * st, minor_radius * sp], -1),
                np.stack([cp * ct, cp * st, sp], -1), minor_radius * rho * thf * phf)
    return _assemble_surface_mesh_3d(
        f"torus_{major_radius:g}_{minor_radius:g}", quad_order, _ev
    )
