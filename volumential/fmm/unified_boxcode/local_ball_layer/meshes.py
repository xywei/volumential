# SPDX-License-Identifier: MIT
"""2D curve and 3D surface panel mesh structures and constructors."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss


LayerKernelKind = Literal["laplace", "yukawa", "helmholtz", "stokeslet"]


PotentialKind = Literal["single", "double", "stokeslet"]


LayerList1Mode = Literal["auto", "cheb_direct", "proxy_windowed"]


VALID_LAYER_KERNELS: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "stokeslet"}
)


VALID_POTENTIAL_KINDS: frozenset[str] = frozenset(
    {"single", "double", "stokeslet"}
)


VALID_LAYER_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "cheb_direct", "proxy_windowed"}
)


@dataclass(frozen=True)
class CurvePanelMesh2D:
    """Closed smooth 2D curve discretized into Gauss--Legendre panels.

    Parameters
    ----------
    name:
        Human-readable geometry label (e.g. ``"circle"`` or ``"star_5"``).
    n_panels:
        Number of closed-loop curve panels.
    quad_order:
        Number of Gauss--Legendre quadrature nodes per panel.
    nodes:
        Node coordinates of shape ``(n_panels * quad_order, 2)``.
    normals:
        Outward unit normal vectors of shape ``(n_panels * quad_order, 2)``.
    quad_weights:
        Arclength quadrature weights :math:`ds_j` of shape ``(n_nodes,)``.
    panel_lengths:
        Arclength of each panel, shape ``(n_panels,)``.
    theta_edges:
        Parameter endpoints of each panel, shape ``(n_panels + 1,)``.
    eval_param:
        Callable mapping an array of parameter values :math:`\\theta` to
        ``(coords, normals, speed)`` where ``speed = |dx/dtheta|``.
    """

    name: str
    n_panels: int
    quad_order: int
    nodes: np.ndarray
    normals: np.ndarray
    quad_weights: np.ndarray
    panel_lengths: np.ndarray
    theta_edges: np.ndarray
    eval_param: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]

    @property
    def dim(self) -> int:
        """Spatial dimension (``2``)."""
        return 2

    @property
    def n_nodes(self) -> int:
        """Total number of quadrature nodes ``n_panels * quad_order``."""
        return int(self.n_panels * self.quad_order)

    @property
    def min_panel_h(self) -> float:
        """Minimum panel arclength across the curve."""
        return float(np.min(self.panel_lengths))

    @property
    def max_panel_h(self) -> float:
        """Maximum panel arclength across the curve."""
        return float(np.max(self.panel_lengths))


@dataclass(frozen=True)
class SurfacePanelMesh3D:
    """Closed smooth 3D surface discretized into tensor-product GL quad panels.

    Parameters
    ----------
    name:
        Human-readable geometry label (e.g. ``"unit_sphere"`` or ``"torus"``).
    n_panels:
        Number of surface quad panels.
    quad_order:
        Per-axis Gauss--Legendre order :math:`q` (``q * q`` nodes per panel).
    nodes:
        Flattened node coordinates of shape ``(n_panels * q * q, 3)``.
    normals:
        Outward unit normals of shape ``(n_panels * q * q, 3)``.
    quad_weights:
        Surface area weights :math:`dA_j` of shape ``(n_nodes,)``.
    panel_nodes:
        Per-panel coordinates of shape ``(n_panels, q * q, 3)``.
    panel_normals:
        Per-panel outward unit normals of shape ``(n_panels, q * q, 3)``.
    panel_jacobians:
        Per-panel surface Jacobian :math:`\\|\\partial_u x \\times \\partial_v x\\|`
        (with respect to reference coordinates :math:`(u, v) \\in [-1, 1]^2`),
        shape ``(n_panels, q * q)``.
    panel_weights:
        Per-panel quadrature weights :math:`w_u w_v J`, shape ``(n_panels, q * q)``.
    panel_corners:
        Exact 3D coordinates of the 4 reference corners
        ``((-1,-1), (+1,-1), (-1,+1), (+1,+1))`` of each panel, shape
        ``(n_panels, 4, 3)``.
    panel_widths:
        Characteristic panel diameter :math:`\\sqrt{\\text{Area}(P)}`, shape
        ``(n_panels,)``.
    """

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

    @property
    def dim(self) -> int:
        """Spatial dimension (``3``)."""
        return 3

    @property
    def n_nodes(self) -> int:
        """Total number of quadrature nodes ``n_panels * quad_order ** 2``."""
        return int(self.n_panels * self.quad_order * self.quad_order)

    @property
    def min_panel_h(self) -> float:
        """Minimum panel characteristic width across the surface."""
        return float(np.min(self.panel_widths))

    @property
    def max_panel_h(self) -> float:
        """Maximum panel characteristic width across the surface."""
        return float(np.max(self.panel_widths))


def make_circle_mesh_2d(
    n_panels: int = 32,
    quad_order: int = 16,
    *,
    radius: float = 1.0,
) -> CurvePanelMesh2D:
    """Build a smooth panel-wise Gauss--Legendre mesh on a 2D circle."""
    if n_panels < 4:
        raise ValueError(f"n_panels must be >= 4, got {n_panels!r}")
    if quad_order < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")

    def _eval(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64)
        c = np.cos(th)
        s = np.sin(th)
        coords = np.stack([radius * c, radius * s], axis=-1)
        normals = np.stack([c, s], axis=-1)
        speed = np.full_like(th, float(radius))
        return coords, normals, speed

    return _build_curve_mesh_2d(f"circle_r{radius:g}", n_panels, quad_order, _eval)


def make_star_curve_mesh_2d(
    n_panels: int = 64,
    quad_order: int = 16,
    *,
    n_petals: int = 5,
    amplitude: float = 0.3,
) -> CurvePanelMesh2D:
    """Build a smooth panel-wise Gauss--Legendre mesh on a 2D star curve.

    Parameterized by :math:`r(\\theta) = 1 + a \\cos(m \\theta)` for
    :math:`\\theta \\in [0, 2\\pi)`.
    """
    if n_panels < 8:
        raise ValueError(f"n_panels must be >= 8, got {n_panels!r}")
    if not (0.0 <= amplitude < 0.7):
        raise ValueError(f"amplitude must lie in [0, 0.7), got {amplitude!r}")

    def _eval(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        th = np.asarray(theta, dtype=np.float64)
        c = np.cos(th)
        s = np.sin(th)
        r = 1.0 + amplitude * np.cos(n_petals * th)
        dr = -amplitude * n_petals * np.sin(n_petals * th)
        x = r * c
        y = r * s
        dx = dr * c - r * s
        dy = dr * s + r * c
        spd = np.hypot(dx, dy)
        nx = dy / spd
        ny = -dx / spd
        return (
            np.stack([x, y], axis=-1),
            np.stack([nx, ny], axis=-1),
            spd,
        )

    return _build_curve_mesh_2d(
        f"star_{n_petals}p", n_panels, quad_order, _eval
    )


def _build_curve_mesh_2d(
    name: str,
    n_panels: int,
    quad_order: int,
    eval_param: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> CurvePanelMesh2D:
    """Assemble a :class:`CurvePanelMesh2D` from a periodic :math:`[0,2\\pi)` map."""
    gl_x, gl_w = leggauss(quad_order)
    theta_edges = np.linspace(0.0, 2.0 * math.pi, n_panels + 1, dtype=np.float64)
    th_mid = 0.5 * (theta_edges[:-1] + theta_edges[1:])
    th_half = 0.5 * (theta_edges[1:] - theta_edges[:-1])
    theta = th_mid[:, None] + th_half[:, None] * gl_x[None, :]
    coords, normals, speed = eval_param(theta)
    w_pan = speed * th_half[:, None] * gl_w[None, :]
    panel_lengths = np.sum(w_pan, axis=1)
    return CurvePanelMesh2D(
        name=name,
        n_panels=int(n_panels),
        quad_order=int(quad_order),
        nodes=np.ascontiguousarray(coords.reshape(-1, 2), dtype=np.float64),
        normals=np.ascontiguousarray(normals.reshape(-1, 2), dtype=np.float64),
        quad_weights=np.ascontiguousarray(w_pan.reshape(-1), dtype=np.float64),
        panel_lengths=np.ascontiguousarray(panel_lengths, dtype=np.float64),
        theta_edges=theta_edges,
        eval_param=eval_param,
    )


def _rhombic_dodecahedron_faces() -> np.ndarray:
    """Return the 12 outward-oriented rhombic faces covering :math:`S^2`.

    Each face is returned as 4 vertices ``(v00, v10, v01, v11)`` matching the
    bilinear reference corners ``((-1,-1), (+1,-1), (-1,+1), (+1,+1))``.
    """
    faces: list[np.ndarray] = []
    for axis in range(3):
        a1 = (axis + 1) % 3
        a2 = (axis + 2) % 3
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                c_neg = np.zeros(3, dtype=np.float64)
                c_neg[axis] = -1.0
                c_neg[a1] = s1
                c_neg[a2] = s2
                c_pos = c_neg.copy()
                c_pos[axis] = 1.0
                o1 = np.zeros(3, dtype=np.float64)
                o1[a1] = 2.0 * s1
                o2 = np.zeros(3, dtype=np.float64)
                o2[a2] = 2.0 * s2
                n_out = np.zeros(3, dtype=np.float64)
                n_out[a1] = s1
                n_out[a2] = s2
                v00, v10, v01, v11 = c_neg, o1, o2, c_pos
                if float(np.dot(np.cross(v10 - v00, v01 - v00), n_out)) < 0.0:
                    v10, v01 = v01, v10
                faces.append(np.stack([v00, v10, v01, v11], axis=0))
    return np.stack(faces, axis=0)


def _build_sphere_like_mesh_3d(
    name: str,
    panels_per_face_side: int,
    quad_order: int,
    radius_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
) -> SurfacePanelMesh3D:
    """Build a 12-face rhombic-dodecahedron projected 3D surface mesh.

    With ``panels_per_face_side = m`` and ``quad_order = q``, produces
    ``12 * m^2`` panels and ``12 * m^2 * q^2`` nodes (e.g. ``m=8, q=8`` gives
    exact ``N = 49,152``; ``m=16, q=8`` gives exact ``N = 196,608``).
    """
    if panels_per_face_side < 1:
        raise ValueError("panels_per_face_side must be >= 1")
    if quad_order < 2 or quad_order % 2 != 0:
        raise ValueError(
            f"quad_order must be an even integer >= 2, got {quad_order!r}"
        )

    gl_x, gl_w = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    w_ref = (gl_w[:, None] * gl_w[None, :]).ravel()

    faces = _rhombic_dodecahedron_faces()
    m = int(panels_per_face_side)
    n_panels = 12 * m * m
    n_b = quad_order * quad_order

    pan_nodes = np.empty((n_panels, n_b, 3), dtype=np.float64)
    pan_norms = np.empty((n_panels, n_b, 3), dtype=np.float64)
    pan_jac = np.empty((n_panels, n_b), dtype=np.float64)
    pan_w = np.empty((n_panels, n_b), dtype=np.float64)
    pan_corners = np.empty((n_panels, 4, 3), dtype=np.float64)

    edges = np.linspace(-1.0, 1.0, m + 1, dtype=np.float64)
    c_u = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    c_v = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    def _eval_bilinear(
        v00: np.ndarray,
        v10: np.ndarray,
        v01: np.ndarray,
        v11: np.ndarray,
        uu: np.ndarray,
        vv: np.ndarray,
        du_scale: float,
        dv_scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        om_u = 0.5 * (1.0 - uu)
        op_u = 0.5 * (1.0 + uu)
        om_v = 0.5 * (1.0 - vv)
        op_v = 0.5 * (1.0 + vv)
        q = (
            (om_u * om_v)[:, None] * v00
            + (op_u * om_v)[:, None] * v10
            + (om_u * op_v)[:, None] * v01
            + (op_u * op_v)[:, None] * v11
        )
        dq_du = 0.5 * du_scale * (
            om_v[:, None] * (v10 - v00) + op_v[:, None] * (v11 - v01)
        )
        dq_dv = 0.5 * dv_scale * (
            om_u[:, None] * (v01 - v00) + op_u[:, None] * (v11 - v10)
        )
        norm_q = np.linalg.norm(q, axis=-1, keepdims=True)
        q_hat = q / norm_q
        # d(q_hat)/du = (dq_du - (q_hat . dq_du) q_hat) / |q|
        dh_du = (
            dq_du - np.sum(q_hat * dq_du, axis=-1, keepdims=True) * q_hat
        ) / norm_q
        dh_dv = (
            dq_dv - np.sum(q_hat * dq_dv, axis=-1, keepdims=True) * q_hat
        ) / norm_q
        rad, grad_r = radius_fn(q_hat)
        pts = rad[:, None] * q_hat
        dr_du = np.sum(grad_r * dh_du, axis=-1, keepdims=True)
        dr_dv = np.sum(grad_r * dh_dv, axis=-1, keepdims=True)
        dp_du = dr_du * q_hat + rad[:, None] * dh_du
        dp_dv = dr_dv * q_hat + rad[:, None] * dh_dv
        cross = np.cross(dp_du, dp_dv)
        jac = np.linalg.norm(cross, axis=-1)
        nrm = cross / jac[:, None]
        return pts, nrm, jac

    pid = 0
    for f in range(12):
        v00, v10, v01, v11 = faces[f]
        for iu in range(m):
            u0, u1 = float(edges[iu]), float(edges[iu + 1])
            u_mid, u_half = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
            for iv in range(m):
                v0, v1 = float(edges[iv]), float(edges[iv + 1])
                v_mid, v_half = 0.5 * (v0 + v1), 0.5 * (v1 - v0)
                uu = u_mid + u_half * u_ref
                vv = v_mid + v_half * v_ref
                pts, nrm, jac = _eval_bilinear(
                    v00, v10, v01, v11, uu, vv, u_half, v_half
                )
                pan_nodes[pid] = pts
                pan_norms[pid] = nrm
                pan_jac[pid] = jac
                pan_w[pid] = jac * w_ref
                cu = u_mid + u_half * c_u
                cv = v_mid + v_half * c_v
                c_pts, _, _ = _eval_bilinear(
                    v00, v10, v01, v11, cu, cv, u_half, v_half
                )
                pan_corners[pid] = c_pts
                pid += 1

    panel_widths = np.sqrt(np.sum(pan_w, axis=1))
    return SurfacePanelMesh3D(
        name=name,
        n_panels=n_panels,
        quad_order=int(quad_order),
        nodes=np.ascontiguousarray(pan_nodes.reshape(-1, 3), dtype=np.float64),
        normals=np.ascontiguousarray(pan_norms.reshape(-1, 3), dtype=np.float64),
        quad_weights=np.ascontiguousarray(pan_w.reshape(-1), dtype=np.float64),
        panel_nodes=np.ascontiguousarray(pan_nodes, dtype=np.float64),
        panel_normals=np.ascontiguousarray(pan_norms, dtype=np.float64),
        panel_jacobians=np.ascontiguousarray(pan_jac, dtype=np.float64),
        panel_weights=np.ascontiguousarray(pan_w, dtype=np.float64),
        panel_corners=np.ascontiguousarray(pan_corners, dtype=np.float64),
        panel_widths=np.ascontiguousarray(panel_widths, dtype=np.float64),
    )


def make_sphere_mesh_3d(
    panels_per_face_side: int = 4,
    quad_order: int = 8,
    *,
    radius: float = 1.0,
) -> SurfacePanelMesh3D:
    """Build a quasi-uniform 12-face quad-panel mesh on the 3D sphere.

    Node count is ``12 * panels_per_face_side**2 * quad_order**2`` (e.g.
    ``(8, 8) -> 49,152`` and ``(16, 8) -> 196,608``).
    """

    def _rad(q_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.full(len(q_hat), float(radius), dtype=np.float64),
            np.zeros_like(q_hat),
        )

    return _build_sphere_like_mesh_3d(
        f"sphere_r{radius:g}", panels_per_face_side, quad_order, _rad
    )


def make_bumpy_sphere_mesh_3d(
    panels_per_face_side: int = 4,
    quad_order: int = 8,
    *,
    amplitude: float = 0.15,
) -> SurfacePanelMesh3D:
    """Build a smooth deformed bumpy sphere surface quad-panel mesh."""

    def _rad(q_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z = q_hat[:, 0], q_hat[:, 1], q_hat[:, 2]
        rad = 1.0 + amplitude * (x * x * y - (1.0 / 3.0) * z * z * z)
        grad = amplitude * np.stack([2.0 * x * y, x * x, -z * z], axis=-1)
        return rad, grad

    return _build_sphere_like_mesh_3d(
        f"bumpy_sphere_a{amplitude:g}", panels_per_face_side, quad_order, _rad
    )


def make_torus_mesh_3d(
    n_u: int = 16,
    n_v: int = 12,
    quad_order: int = 8,
    *,
    major_radius: float = 1.0,
    minor_radius: float = 0.4,
) -> SurfacePanelMesh3D:
    """Build a smooth periodic quad-panel mesh on a 3D torus.

    Node count is ``n_u * n_v * quad_order**2`` (e.g. ``(32, 24, 8) -> 49,152``
    and ``(64, 48, 8) -> 196,608``).
    """
    if n_u < 4 or n_v < 4:
        raise ValueError(f"n_u and n_v must be >= 4, got ({n_u}, {n_v})")
    if quad_order < 2 or quad_order % 2 != 0:
        raise ValueError(
            f"quad_order must be an even integer >= 2, got {quad_order!r}"
        )
    if not (0.0 < minor_radius < major_radius):
        raise ValueError("Require 0 < minor_radius < major_radius")

    gl_x, gl_w = leggauss(quad_order)
    gu, gv = np.meshgrid(gl_x, gl_x, indexing="ij")
    u_ref = gu.ravel()
    v_ref = gv.ravel()
    w_ref = (gl_w[:, None] * gl_w[None, :]).ravel()

    th_edges = np.linspace(0.0, 2.0 * math.pi, n_u + 1, dtype=np.float64)
    ph_edges = np.linspace(0.0, 2.0 * math.pi, n_v + 1, dtype=np.float64)
    n_panels = int(n_u * n_v)
    n_b = quad_order * quad_order

    pan_nodes = np.empty((n_panels, n_b, 3), dtype=np.float64)
    pan_norms = np.empty((n_panels, n_b, 3), dtype=np.float64)
    pan_jac = np.empty((n_panels, n_b), dtype=np.float64)
    pan_w = np.empty((n_panels, n_b), dtype=np.float64)
    pan_corners = np.empty((n_panels, 4, 3), dtype=np.float64)

    c_u = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    c_v = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    def _eval_torus(
        th: np.ndarray, ph: np.ndarray, dth: float, dph: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ct, st = np.cos(th), np.sin(th)
        cp, sp = np.cos(ph), np.sin(ph)
        rho = major_radius + minor_radius * cp
        pts = np.stack([rho * ct, rho * st, minor_radius * sp], axis=-1)
        nrm = np.stack([cp * ct, cp * st, sp], axis=-1)
        jac = minor_radius * rho * dth * dph
        return pts, nrm, jac

    pid = 0
    for iu in range(n_u):
        t0, t1 = float(th_edges[iu]), float(th_edges[iu + 1])
        t_mid, t_half = 0.5 * (t0 + t1), 0.5 * (t1 - t0)
        for iv in range(n_v):
            p0, p1 = float(ph_edges[iv]), float(ph_edges[iv + 1])
            p_mid, p_half = 0.5 * (p0 + p1), 0.5 * (p1 - p0)
            pts, nrm, jac = _eval_torus(
                t_mid + t_half * u_ref,
                p_mid + p_half * v_ref,
                t_half,
                p_half,
            )
            pan_nodes[pid] = pts
            pan_norms[pid] = nrm
            pan_jac[pid] = jac
            pan_w[pid] = jac * w_ref
            c_pts, _, _ = _eval_torus(
                t_mid + t_half * c_u, p_mid + p_half * c_v, t_half, p_half
            )
            pan_corners[pid] = c_pts
            pid += 1

    panel_widths = np.sqrt(np.sum(pan_w, axis=1))
    return SurfacePanelMesh3D(
        name=f"torus_{major_radius:g}_{minor_radius:g}",
        n_panels=n_panels,
        quad_order=int(quad_order),
        nodes=np.ascontiguousarray(pan_nodes.reshape(-1, 3), dtype=np.float64),
        normals=np.ascontiguousarray(pan_norms.reshape(-1, 3), dtype=np.float64),
        quad_weights=np.ascontiguousarray(pan_w.reshape(-1), dtype=np.float64),
        panel_nodes=np.ascontiguousarray(pan_nodes, dtype=np.float64),
        panel_normals=np.ascontiguousarray(pan_norms, dtype=np.float64),
        panel_jacobians=np.ascontiguousarray(pan_jac, dtype=np.float64),
        panel_weights=np.ascontiguousarray(pan_w, dtype=np.float64),
        panel_corners=np.ascontiguousarray(pan_corners, dtype=np.float64),
        panel_widths=np.ascontiguousarray(panel_widths, dtype=np.float64),
    )

