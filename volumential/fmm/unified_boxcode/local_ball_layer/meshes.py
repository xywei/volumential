# SPDX-License-Identifier: MIT
"""2D curve and 3D surface panel mesh structures and constructors."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss


LayerKernelKind = Literal["laplace", "yukawa", "helmholtz", "stokeslet"]
PotentialKind = Literal["single", "double", "stokeslet"]
LayerList1Mode = Literal["auto", "cheb_direct", "proxy_windowed"]

VALID_LAYER_KERNELS = frozenset({"laplace", "yukawa", "helmholtz", "stokeslet"})
VALID_POTENTIAL_KINDS = frozenset({"single", "double", "stokeslet"})
VALID_LAYER_LIST1_MODES = frozenset({"auto", "cheb_direct", "proxy_windowed"})

_CORNER_U = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
_CORNER_V = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
_SurfEvalFn = Callable[
    [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]


def _f64(a: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float64 array."""
    return np.ascontiguousarray(a, dtype=np.float64)


def _panel_grid_2d(
    ue: np.ndarray, ve: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return flattened ``(u_mid, v_mid, u_half, v_half)`` panel intervals."""
    um, vm = np.meshgrid(
        0.5 * (ue[:-1] + ue[1:]), 0.5 * (ve[:-1] + ve[1:]), indexing="ij"
    )
    uh, vh = np.meshgrid(
        0.5 * (ue[1:] - ue[:-1]), 0.5 * (ve[1:] - ve[:-1]), indexing="ij"
    )
    return um.ravel(), vm.ravel(), uh.ravel(), vh.ravel()


class _PanelMeshMixin:
    """Shared panel-mesh geometry properties for 2D curves and 3D surfaces."""

    dim: ClassVar[int]
    _h_field: ClassVar[str]
    n_panels: int
    quad_order: int

    @property
    def n_nodes(self) -> int:
        """Total number of quadrature nodes ``n_panels * quad_order**(dim - 1)``."""
        return int(self.n_panels * (self.quad_order ** (self.dim - 1)))

    @property
    def min_panel_h(self) -> float:
        """Minimum panel characteristic size across the mesh."""
        return float(np.min(getattr(self, self._h_field)))

    @property
    def max_panel_h(self) -> float:
        """Maximum panel characteristic size across the mesh."""
        return float(np.max(getattr(self, self._h_field)))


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
    """Closed smooth 3D surface discretized into tensor-product GL quad panels."""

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


def make_circle_mesh_2d(
    n_panels: int = 32, quad_order: int = 16, *, radius: float = 1.0
) -> CurvePanelMesh2D:
    """Build a smooth panel-wise Gauss--Legendre mesh on a 2D circle."""
    if n_panels < 4:
        raise ValueError(f"n_panels must be >= 4, got {n_panels!r}")
    if quad_order < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")

    def _eval(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        th = np.asarray(theta, np.float64)
        c, s = np.cos(th), np.sin(th)
        return (
            np.stack([radius * c, radius * s], -1),
            np.stack([c, s], -1), np.full_like(th, float(radius)),
        )

    return _build_curve_mesh_2d(f"circle_r{radius:g}", n_panels, quad_order, _eval)


def make_star_curve_mesh_2d(
    n_panels: int = 64, quad_order: int = 16, *, n_petals: int = 5,
    amplitude: float = 0.3,
) -> CurvePanelMesh2D:
    """Build a smooth panel-wise Gauss--Legendre mesh on a 2D star curve."""
    if n_panels < 8:
        raise ValueError(f"n_panels must be >= 8, got {n_panels!r}")
    if not (0.0 <= amplitude < 0.7):
        raise ValueError(f"amplitude must lie in [0, 0.7), got {amplitude!r}")

    def _eval(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        th = np.asarray(theta, np.float64)
        c, s = np.cos(th), np.sin(th)
        r = 1.0 + amplitude * np.cos(n_petals * th)
        dr = -amplitude * n_petals * np.sin(n_petals * th)
        dx, dy = dr * c - r * s, dr * s + r * c
        spd = np.hypot(dx, dy)
        return np.stack([r * c, r * s], -1), np.stack([dy / spd, -dx / spd], -1), spd

    return _build_curve_mesh_2d(f"star_{n_petals}p", n_panels, quad_order, _eval)


def _build_curve_mesh_2d(
    name: str, n_panels: int, quad_order: int,
    eval_param: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> CurvePanelMesh2D:
    """Assemble a :class:`CurvePanelMesh2D` from a periodic :math:`[0,2\\pi)` map."""
    gl_x, gl_w = leggauss(quad_order)
    edges = np.linspace(0.0, 2.0 * math.pi, n_panels + 1)
    tm, th = 0.5 * (edges[:-1] + edges[1:]), 0.5 * (edges[1:] - edges[:-1])
    coords, normals, speed = eval_param(tm[:, None] + th[:, None] * gl_x[None])
    w_pan = speed * th[:, None] * gl_w[None]
    return CurvePanelMesh2D(
        name=name, n_panels=int(n_panels), quad_order=int(quad_order),
        nodes=_f64(coords.reshape(-1, 2)), normals=_f64(normals.reshape(-1, 2)),
        quad_weights=_f64(w_pan.reshape(-1)), panel_lengths=_f64(w_pan.sum(axis=1)),
        theta_edges=edges, eval_param=eval_param,
    )


def _rhombic_dodecahedron_faces() -> np.ndarray:
    """Return the 12 outward-oriented rhombic faces covering :math:`S^2`."""
    faces: list[np.ndarray] = []
    for ax in range(3):
        a1, a2 = (ax + 1) % 3, (ax + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c0, o1, o2, n_o = (np.zeros(3) for _ in range(4))
                c0[ax], c0[a1], c0[a2] = -1.0, s1, s2
                c1 = c0.copy()
                c1[ax] = 1.0
                o1[a1], o2[a2], n_o[a1], n_o[a2] = 2.0 * s1, 2.0 * s2, s1, s2
                if float(np.dot(np.cross(o1 - c0, o2 - c0), n_o)) < 0.0:
                    o1, o2 = o2, o1
                faces.append(np.stack([c0, o1, o2, c1], 0))
    return np.stack(faces, 0)


def _assemble_surface_mesh_3d(
    name: str, quad_order: int, eval_fn: _SurfEvalFn
) -> SurfacePanelMesh3D:
    """Evaluate *eval_fn* on GL nodes & corners and pack a 3D panel mesh."""
    if quad_order < 2 or quad_order % 2 != 0:
        raise ValueError(
            f"quad_order must be an even integer >= 2, got {quad_order!r}"
        )
    gl_x, gl_w = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    pan_n, pan_nrm, pan_j = eval_fn(gu.ravel(), gv.ravel())
    pan_c, _, _ = eval_fn(_CORNER_U, _CORNER_V)
    pan_w = pan_j * (gl_w[:, None] * gl_w[None]).ravel()[None]
    return SurfacePanelMesh3D(
        name=name, n_panels=int(pan_n.shape[0]), quad_order=int(quad_order),
        nodes=_f64(pan_n.reshape(-1, 3)), normals=_f64(pan_nrm.reshape(-1, 3)),
        quad_weights=_f64(pan_w.reshape(-1)), panel_nodes=_f64(pan_n),
        panel_normals=_f64(pan_nrm), panel_jacobians=_f64(pan_j),
        panel_weights=_f64(pan_w), panel_corners=_f64(pan_c),
        panel_widths=_f64(np.sqrt(pan_w.sum(axis=1))),
    )


def _build_sphere_like_mesh_3d(
    name: str, panels_per_face_side: int, quad_order: int,
    radius_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> SurfacePanelMesh3D:
    """Build a 12-face rhombic-dodecahedron projected 3D surface mesh."""
    if panels_per_face_side < 1:
        raise ValueError("panels_per_face_side must be >= 1")
    m = int(panels_per_face_side)
    n_p, edges = 12 * m * m, np.linspace(-1.0, 1.0, m + 1)
    um, vm, uh, vh = _panel_grid_2d(edges, edges)
    f_v = np.repeat(_rhombic_dodecahedron_faces(), m * m, axis=0)
    um_f, vm_f = np.tile(um, 12)[:, None], np.tile(vm, 12)[:, None]
    uh_f, vh_f = np.tile(uh, 12)[:, None], np.tile(vh, 12)[:, None]

    def _eval(u_p: np.ndarray, v_p: np.ndarray):
        uu, vv = um_f + uh_f * u_p[None], vm_f + vh_f * v_p[None]
        omu, opu = 0.5 * (1.0 - uu)[..., None], 0.5 * (1.0 + uu)[..., None]
        omv, opv = 0.5 * (1.0 - vv)[..., None], 0.5 * (1.0 + vv)[..., None]
        v00, v10, v01, v11 = (f_v[:, i : i + 1, :] for i in range(4))
        q = omu * omv * v00 + opu * omv * v10 + omu * opv * v01 + opu * opv * v11
        nq = np.linalg.norm(q, axis=-1, keepdims=True)
        qh = q / nq
        rf, gf = radius_fn(qh.reshape(-1, 3))
        rad, grad = rf.reshape(n_p, -1, 1), gf.reshape(n_p, -1, 3)

        def _dp(dq: np.ndarray) -> np.ndarray:
            dh = (dq - np.sum(qh * dq, -1, keepdims=True) * qh) / nq
            return np.sum(grad * dh, -1, keepdims=True) * qh + rad * dh

        cross = np.cross(
            _dp((0.5 * uh_f)[..., None] * (omv * (v10 - v00) + opv * (v11 - v01))),
            _dp((0.5 * vh_f)[..., None] * (omu * (v01 - v00) + opu * (v11 - v10))),
        )
        jac = np.linalg.norm(cross, axis=-1)
        return rad * qh, cross / jac[..., None], jac

    return _assemble_surface_mesh_3d(name, quad_order, _eval)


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
    if n_u < 4 or n_v < 4:
        raise ValueError(f"n_u and n_v must be >= 4, got ({n_u}, {n_v})")
    if not (0.0 < minor_radius < major_radius):
        raise ValueError("Require 0 < minor_radius < major_radius")
    um, vm, uh, vh = _panel_grid_2d(
        np.linspace(0.0, 2.0 * math.pi, n_u + 1),
        np.linspace(0.0, 2.0 * math.pi, n_v + 1),
    )
    tm_f, pm_f, th_f, ph_f = um[:, None], vm[:, None], uh[:, None], vh[:, None]

    def _eval(u_p: np.ndarray, v_p: np.ndarray):
        t, p = tm_f + th_f * u_p[None], pm_f + ph_f * v_p[None]
        ct, st, cp, sp = np.cos(t), np.sin(t), np.cos(p), np.sin(p)
        rho = major_radius + minor_radius * cp
        return (
            np.stack([rho * ct, rho * st, minor_radius * sp], -1),
            np.stack([cp * ct, cp * st, sp], -1), minor_radius * rho * th_f * ph_f,
        )

    return _assemble_surface_mesh_3d(
        f"torus_{major_radius:g}_{minor_radius:g}", quad_order, _eval
    )
