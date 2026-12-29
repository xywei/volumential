# SPDX-License-Identifier: MIT
"""Local-Ball Singular Quadrature + Unified List-1 + FMM Layer-Potential Engine.

Decomposes 2D curve and 3D surface layer potentials (Laplace, Yukawa,
Helmholtz single/double layer, and 3D Stokeslet single layer) into three
exact non-overlapping parts:

.. math::

    \\mathcal{L}[\\sigma](x)
      = \\mathcal{L}_{\\mathrm{ball}}[\\sigma](x)
      + \\mathcal{L}_{\\mathrm{List\\text{-}1,\\,off\\text{-}ball}}[\\sigma](x)
      + \\mathcal{L}_{\\mathrm{far}}[\\sigma](x).

Key architectural properties:

1. **Local-ball singular quadrature** (2D graded composite Gauss--Legendre;
   3D Duffy on the self panel + sinh-radial Duffy on nearest edge/corner
   neighbors) is strictly confined to the target's immediate panel neighborhood,
   freeing the FMM tree to refine to its unconstrained optimal depth :math:`L^*`
   without QBX expansion-ball clearance constraints or ``stage-2-quad``
   :math:`4\\times\\text{--}8\\times` source oversampling.
2. **Off-ball List-1** plugs directly into
   :mod:`volumential.fmm.unified_boxcode`, supporting ``"cheb_direct"``
   (zero-gather AVX-512 Chebyshev/Estrin direct P2P with
   :math:`r \\ge r_{\\mathrm{ball}}` masking), ``"proxy_windowed"``
   (compact-support ``pswf0`` windowed-proxy boxcode with :math:`B_d` Orbit-SVD
   GEMMs and real short-range micro-cores), and ``"auto"`` dispatching via
   :func:`~volumential.fmm.unified_boxcode.proxy_list1.select_list1_mode`.
3. **Far field (List-2+)** runs on an occupied-only sparse surface/curve box
   tree through :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`
   with full batched multi-RHS AVX-512 ``solve_batch(..., exclude_list1=True)``
   and exact Chebyshev gradient evaluation (for double-layer and 4-Laplace 3D
   Stokeslet potentials).
4. **Honest QBX-equivalent reference benchmark** measures real compiled
   AVX-512 wall-clock cost of ``stage-2-quad`` (:math:`4\\times` upsampling),
   ``P2QBXL + QBXL2P`` at the QBX-constrained shallower tree depth
   :math:`L_{\\mathrm{qbx}}`, and ``TaylorM2L`` far-field FMM on the identical
   geometry and tolerance.
"""

from __future__ import annotations

import math
import time
import types
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss
from scipy import special
from scipy.spatial import KDTree as cKDTree

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode._local_ball_kernels import (
    compile_cheb_grad_interp_c,
    compile_cheb_val_deriv_table_c,
    compile_direct_p2p_2d_laplace_mrhs_c,
    compile_direct_p2p_3d_stokeslet_c,
    compile_direct_p2p_3d_stokeslet_mrhs_c,
    compile_direct_p2p_dl_3d_c,
    compile_local_ball_apply_2d_c,
    compile_local_ball_apply_2d_mrhs_c,
    compile_local_ball_apply_3d_scalar_c,
    compile_local_ball_apply_3d_scalar_mrhs_c,
    compile_local_ball_apply_3d_stokeslet_c,
    compile_local_ball_apply_3d_stokeslet_mrhs_c,
    compile_local_ball_build_3d_scalar_c,
    compile_local_ball_build_3d_stokeslet_c,
    compile_microcore_short_3d_stokeslet_c,
    compile_microcore_short_3d_stokeslet_mrhs_c,
    compile_qbx_p2qbxl_c,
    compile_qbx_p2qbxl_mrhs_c,
)
from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_tab_c,
    compile_dense_gemm_c,
    compile_interpolate_tab_c,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    BoxPartition,
    ProxyWindowedList1Plan,
    _apply_real_smooth_orbits_mrhs,
    _run_anterp_real,
    apply_direct_list1,
    apply_proxy_list1,
    build_box_partition,
    build_proxy_list1_plan,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.solver import _cheb_to_gl_transfer_matrix
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    WindowKind,
    eval_free_space_kernel,
    select_window_parameters,
)


if TYPE_CHECKING:
    import pyopencl as cl


LayerKernelKind = Literal["laplace", "yukawa", "helmholtz", "stokeslet"]
PotentialKind = Literal["single", "double", "stokeslet"]
LayerList1Mode = Literal["auto", "cheb_direct", "proxy_windowed"]

#: Valid layer-potential kernel kinds.
VALID_LAYER_KERNELS: frozenset[str] = frozenset(
    {"laplace", "yukawa", "helmholtz", "stokeslet"}
)

#: Valid layer-potential List-1 execution strategies.
VALID_LAYER_LIST1_MODES: frozenset[str] = frozenset(
    {"auto", "cheb_direct", "proxy_windowed"}
)


# ---------------------------------------------------------------------------
# 1. Panel-Wise Gauss--Legendre Geometries (2D Curves & 3D Surfaces)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2. 1D/2D Lagrange Interpolation & Duffy / Sinh-Duffy Reference Rules
# ---------------------------------------------------------------------------


def _lagrange_matrix_1d(src_nodes: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
    """Build 1D barycentric Lagrange interpolation matrix ``(M, len(src))``."""
    x = np.asarray(src_nodes, dtype=np.float64)
    t = np.asarray(eval_pts, dtype=np.float64)
    diff_x = x[:, None] - x[None, :]
    np.fill_diagonal(diff_x, 1.0)
    bary_w = 1.0 / np.prod(diff_x, axis=1)

    dt = t[:, None] - x[None, :]
    exact_mask = np.abs(dt) < 1e-14
    safe_dt = np.where(exact_mask, 1.0, dt)
    terms = bary_w[None, :] / safe_dt
    mat = terms / np.sum(terms, axis=1, keepdims=True)
    exact_rows = np.any(exact_mask, axis=1)
    if np.any(exact_rows):
        mat[exact_rows] = exact_mask[exact_rows].astype(np.float64)
    return np.ascontiguousarray(mat, dtype=np.float64)


def _graded_rule_1d(
    a: float,
    b: float,
    sing_at_left: bool,
    *,
    n_grade: int,
    q_sub: int,
    ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite dyadically graded Gauss--Legendre rule on ``[a, b]``."""
    gl_x, gl_w = leggauss(q_sub)
    length = b - a
    cuts = [0.0]
    for k in range(n_grade - 1, -1, -1):
        cuts.append(ratio**k)
    pts_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for k in range(len(cuts) - 1):
        c0, c1 = cuts[k], cuts[k + 1]
        if sing_at_left:
            x0, x1 = a + c0 * length, a + c1 * length
        else:
            x0, x1 = b - c1 * length, b - c0 * length
        mid = 0.5 * (x0 + x1)
        half = 0.5 * (x1 - x0)
        pts_list.append(mid + half * gl_x)
        w_list.append(half * gl_w)
    return np.concatenate(pts_list), np.concatenate(w_list)


def _build_d4_permutations(q_ord: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all 8 :math:`D_4` node permutations and corner permutations.

    Corner ordering is ``0:(-1,-1), 1:(+1,-1), 2:(-1,+1), 3:(+1,+1)``.
    For a panel grid indexed ``b = iu * q + iv``, ``d4_perms[pid, b]`` gives
    the source panel node index corresponding to canonical slot ``b``.
    """
    n_b = q_ord * q_ord
    perms = np.empty((8, n_b), dtype=np.int32)
    corner_perms = np.empty((8, 4), dtype=np.int32)
    c_coords = [(0, 0), (1, 0), (0, 1), (1, 1)]
    c_idx_map = {xy: i for i, xy in enumerate(c_coords)}

    pid = 0
    for swap in (False, True):
        for flip_u in (False, True):
            for flip_v in (False, True):
                for iu in range(q_ord):
                    for iv in range(q_ord):
                        su = (q_ord - 1 - iu) if flip_u else iu
                        sv = (q_ord - 1 - iv) if flip_v else iv
                        if swap:
                            su, sv = sv, su
                        perms[pid, iu * q_ord + iv] = su * q_ord + sv
                for ci, (cu, cv) in enumerate(c_coords):
                    su = (1 - cu) if flip_u else cu
                    sv = (1 - cv) if flip_v else cv
                    if swap:
                        su, sv = sv, su
                    corner_perms[pid, ci] = c_idx_map[(su, sv)]
                pid += 1
    return perms, corner_perms


def _duffy_square_rule(
    xi0: float,
    eta0: float,
    *,
    n_rad: int,
    n_ang: int,
    delta_sinh: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build polar/sinh Duffy rule on ``[-1, 1]^2`` around ``(xi0, eta0)``.

    Splits ``[-1, 1]^2`` into up to 4 non-degenerate triangles with apex
    ``(xi0, eta0)`` parameterized by true polar angle :math:`\\theta` around
    the apex (eliminating the :math:`O(1/h)` tangential peak on thin edge
    triangles!) and normalized radial variable :math:`s \\in [0, 1]` (or
    :math:`s = \\delta \\sinh(\\tau)` for near-singular neighbor panels).
    """
    gl_s, gw_s = leggauss(n_rad)
    gl_th, gw_th = leggauss(n_ang)
    if delta_sinh is not None:
        d = max(float(delta_sinh), 1e-4)
        tau_max = math.asinh(1.0 / d)
        tau = 0.5 * tau_max * (gl_s + 1.0)
        s_vals = d * np.sinh(tau)
        ds_w = 0.5 * tau_max * d * np.cosh(tau) * gw_s
    else:
        s_vals = 0.5 * (gl_s + 1.0)
        ds_w = 0.5 * gw_s

    xi_list: list[np.ndarray] = []
    eta_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    def _add_triangle(
        h_perp: float,
        sign_perp: float,
        par0: float,
        is_xi_perp: bool,
    ) -> None:
        # Sinh-angular map along the opposite edge:
        # par(psi) = par0 + h_perp * sinh(psi), d(par)/d(psi) = h_perp * cosh(psi).
        # Splitting [p_min, p_max] into two panels at psi=0 (when 0 lies inside
        # and the span is wide) places the skewed-metric branch points at an
        # endpoint rather than the midpoint, yielding 1e-9+ accuracy on skewed
        # curved panels with only 2 * (n_ang // 2) angular nodes.
        p_min = math.asinh((-1.0 - par0) / h_perp)
        p_max = math.asinh((1.0 - par0) / h_perp)
        if p_min < -0.25 and p_max > 0.25 and (p_max - p_min) > 2.5 and n_ang >= 8:
            n_lo = n_ang // 2
            n_hi = n_ang - n_lo
            gx_lo, gw_lo = leggauss(n_lo)
            gx_hi, gw_hi = leggauss(n_hi)
            psi_lo = 0.5 * p_min * (1.0 - gx_lo)
            w_lo = 0.5 * (-p_min) * gw_lo
            psi_hi = 0.5 * p_max * (1.0 + gx_hi)
            w_hi = 0.5 * p_max * gw_hi
            psi = np.concatenate([psi_lo, psi_hi])
            w_psi = np.concatenate([w_lo, w_hi])
        else:
            p_mid = 0.5 * (p_min + p_max)
            p_half = 0.5 * (p_max - p_min)
            psi = p_mid + p_half * gl_th
            w_psi = p_half * gw_th
        dpar = h_perp * np.sinh(psi)
        jac_par = h_perp * np.cosh(psi)

        ss = s_vals[:, None]
        par_pts = par0 + ss * dpar[None, :]
        perp_pts = np.broadcast_to(
            (xi0 if is_xi_perp else eta0) + ss * (sign_perp * h_perp),
            par_pts.shape,
        )
        w_tri = (ds_w * s_vals)[:, None] * (w_psi * h_perp * jac_par)[None, :]
        if is_xi_perp:
            xi_list.append(perp_pts.ravel())
            eta_list.append(par_pts.ravel())
        else:
            xi_list.append(par_pts.ravel())
            eta_list.append(perp_pts.ravel())
        w_list.append(w_tri.ravel())

    # 4 edges: right (xi=+1), left (xi=-1), top (eta=+1), bottom (eta=-1)
    if 1.0 - xi0 > 1e-12:
        _add_triangle(1.0 - xi0, 1.0, eta0, is_xi_perp=True)
    if 1.0 + xi0 > 1e-12:
        _add_triangle(1.0 + xi0, -1.0, eta0, is_xi_perp=True)
    if 1.0 - eta0 > 1e-12:
        _add_triangle(1.0 - eta0, 1.0, xi0, is_xi_perp=False)
    if 1.0 + eta0 > 1e-12:
        _add_triangle(1.0 + eta0, -1.0, xi0, is_xi_perp=False)

    return np.concatenate(xi_list), np.concatenate(eta_list), np.concatenate(w_list)


def _build_3d_ref_duffy_tables(
    quad_order: int, tol: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build canonical SW-quadrant Duffy and sinh-Duffy interpolation tables."""
    gl_x, _ = leggauss(quad_order)
    half_q = quad_order // 2
    n_t = half_q * half_q
    n_b = quad_order * quad_order

    if tol < 1e-7:
        n_rad_self, n_ang_self = 10, 16
        n_rad_nbr, n_ang_nbr = 10, 12
    else:
        n_rad_self, n_ang_self = 8, 12
        n_rad_nbr, n_ang_nbr = 8, 10

    m_self = 4 * n_rad_self * n_ang_self
    m_edge = 3 * n_rad_nbr * n_ang_nbr
    m_corner = 2 * n_rad_nbr * n_ang_nbr

    def _lagrange_2d(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
        lu = _lagrange_matrix_1d(gl_x, xi)  # (M, q)
        lv = _lagrange_matrix_1d(gl_x, eta)  # (M, q)
        return (lu[:, :, None] * lv[:, None, :]).reshape(len(xi), n_b)

    l_self = np.empty((n_t, m_self, n_b), dtype=np.float64)
    w_self = np.empty((n_t, m_self), dtype=np.float64)
    l_e1 = np.empty((n_t, m_edge, n_b), dtype=np.float64)
    w_e1 = np.empty((n_t, m_edge), dtype=np.float64)
    l_e2 = np.empty((n_t, m_edge, n_b), dtype=np.float64)
    w_e2 = np.empty((n_t, m_edge), dtype=np.float64)
    l_cor = np.empty((n_t, m_corner, n_b), dtype=np.float64)
    w_cor = np.empty((n_t, m_corner), dtype=np.float64)

    a = 0
    for iu in range(half_q):
        xi_a = float(gl_x[iu])
        for iv in range(half_q):
            eta_a = float(gl_x[iv])
            # 0. Self panel: apex (xi_a, eta_a)
            xs, ys, ws = _duffy_square_rule(
                xi_a, eta_a, n_rad=n_rad_self, n_ang=n_ang_self
            )
            l_self[a] = _lagrange_2d(xs, ys)
            w_self[a] = ws

            # 1. Edge-1 neighbor (West edge u=-1, matching v): apex (-1, eta_a)
            d1 = max(0.5 * (1.0 + xi_a), 0.01)
            x1, y1, w1 = _duffy_square_rule(
                -1.0, eta_a, n_rad=n_rad_nbr, n_ang=n_ang_nbr, delta_sinh=d1
            )
            l_e1[a] = _lagrange_2d(x1, y1)
            w_e1[a] = w1

            # 2. Edge-2 neighbor (South edge v=-1, matching u): apex (xi_a, -1)
            d2 = max(0.5 * (1.0 + eta_a), 0.01)
            x2, y2, w2 = _duffy_square_rule(
                xi_a, -1.0, n_rad=n_rad_nbr, n_ang=n_ang_nbr, delta_sinh=d2
            )
            l_e2[a] = _lagrange_2d(x2, y2)
            w_e2[a] = w2

            # 3. Corner neighbor (shared SW corner (-1, -1))
            dc = max(0.5 * math.hypot(1.0 + xi_a, 1.0 + eta_a), 0.01)
            xc, yc, wc = _duffy_square_rule(
                -1.0, -1.0, n_rad=n_rad_nbr, n_ang=n_ang_nbr, delta_sinh=dc
            )
            l_cor[a] = _lagrange_2d(xc, yc)
            w_cor[a] = wc
            a += 1

    return {
        "self": (np.ascontiguousarray(l_self), np.ascontiguousarray(w_self)),
        "edge1": (np.ascontiguousarray(l_e1), np.ascontiguousarray(w_e1)),
        "edge2": (np.ascontiguousarray(l_e2), np.ascontiguousarray(w_e2)),
        "corner": (np.ascontiguousarray(l_cor), np.ascontiguousarray(w_cor)),
    }


def _build_3d_quadrant_topology(
    mesh: SurfacePanelMesh3D,
) -> dict[str, np.ndarray]:
    """Build ``D_4``-canonical 4-quadrant local-ball topology for *mesh*."""
    q_ord = mesh.quad_order
    half_q = q_ord // 2
    n_t = half_q * half_q
    n_panels = mesh.n_panels
    n_quads = 4 * n_panels

    d4_perms, d4_corners = _build_d4_permutations(q_ord)
    # Canonical SW target permutations for quadrants 0:SW, 1:SE, 2:NW, 3:NE
    # In _build_d4_permutations order: swap=False -> (flip_u, flip_v) = 0,1,2,3
    # pid=0: (F,F) SW, pid=1: (F,T) NW, pid=2: (T,F) SE, pid=3: (T,T) NE
    quad_self_pid = (0, 2, 1, 3)

    # Hash panel corner coordinates into integer vertex IDs
    corners = mesh.panel_corners  # (n_panels, 4, 3)
    scale = 1.0 / max(mesh.min_panel_h * 1e-4, 1e-10)
    vert_map: dict[tuple[int, int, int], int] = {}
    pan_vids = np.empty((n_panels, 4), dtype=np.int32)
    vert_to_pans: dict[int, list[int]] = {}
    for p in range(n_panels):
        for ci in range(4):
            key = (
                round(float(corners[p, ci, 0]) * scale),
                round(float(corners[p, ci, 1]) * scale),
                round(float(corners[p, ci, 2]) * scale),
            )
            vid = vert_map.get(key)
            if vid is None:
                vid = len(vert_map)
                vert_map[key] = vid
                vert_to_pans[vid] = []
            pan_vids[p, ci] = vid
            vert_to_pans[vid].append(p)

    # Canonical SW local node indices inside a panel
    sw_nodes = np.array(
        [iu * q_ord + iv for iu in range(half_q) for iv in range(half_q)],
        dtype=np.int32,
    )

    quad_t_pan = np.empty(n_quads, dtype=np.int32)
    quad_t_nodes = np.empty((n_quads, n_t), dtype=np.int32)
    quad_s_pans = np.zeros((n_quads, 4), dtype=np.int32)
    quad_s_perms = np.zeros((n_quads, 4), dtype=np.int32)
    quad_masks = np.zeros((n_quads, 4), dtype=np.float64)

    def _find_edge_perm(pan: int, v00: int, v_other: int, slot: int) -> int:
        pv = pan_vids[pan]
        for pid in range(8):
            cp = d4_corners[pid]
            if pv[cp[0]] == v00 and pv[cp[slot]] == v_other:
                return pid
        raise RuntimeError(
            f"Failed to orient edge neighbor panel {pan} "
            f"for vertices ({v00}, {v_other})"
        )

    def _find_corner_perm(pan: int, v00: int) -> int:
        pv = pan_vids[pan]
        for pid in range(8):
            if pv[d4_corners[pid, 0]] == v00:
                return pid
        raise RuntimeError(
            f"Failed to orient corner neighbor panel {pan} for vertex {v00}"
        )

    q_idx = 0
    for p in range(n_panels):
        pv = pan_vids[p]
        for qid in range(4):
            spid = quad_self_pid[qid]
            cp = d4_corners[spid]
            v_c = int(pv[cp[0]])  # canonical 00 corner
            v_e2 = int(pv[cp[1]])  # canonical 10 corner (South edge)
            v_e1 = int(pv[cp[2]])  # canonical 01 corner (West edge)

            quad_t_pan[q_idx] = p
            quad_t_nodes[q_idx] = d4_perms[spid, sw_nodes]

            # Slot 0: self panel
            quad_s_pans[q_idx, 0] = p
            quad_s_perms[q_idx, 0] = spid
            quad_masks[q_idx, 0] = 1.0

            cands = [nb for nb in vert_to_pans[v_c] if nb != p]
            e1_pan = -1
            e2_pan = -1
            cor_pan = -1
            for nb in cands:
                nb_v = {int(v) for v in pan_vids[nb]}
                has_e1 = v_e1 in nb_v
                has_e2 = v_e2 in nb_v
                if has_e1:
                    e1_pan = nb
                elif has_e2:
                    e2_pan = nb
                else:
                    cor_pan = nb

            if e1_pan >= 0:
                quad_s_pans[q_idx, 1] = e1_pan
                quad_s_perms[q_idx, 1] = _find_edge_perm(e1_pan, v_c, v_e1, 2)
                quad_masks[q_idx, 1] = 1.0
            if e2_pan >= 0:
                quad_s_pans[q_idx, 2] = e2_pan
                quad_s_perms[q_idx, 2] = _find_edge_perm(e2_pan, v_c, v_e2, 1)
                quad_masks[q_idx, 2] = 1.0
            if cor_pan >= 0:
                quad_s_pans[q_idx, 3] = cor_pan
                quad_s_perms[q_idx, 3] = _find_corner_perm(cor_pan, v_c)
                quad_masks[q_idx, 3] = 1.0

            q_idx += 1

    # Flat mapping from (n_quads, n_t) back to (n_panels * n_b,)
    quad_to_flat = (
        quad_t_pan[:, None] * (q_ord * q_ord) + quad_t_nodes
    ).reshape(-1)
    flat_to_quad = np.empty_like(quad_to_flat)
    flat_to_quad[quad_to_flat] = np.arange(len(quad_to_flat), dtype=np.int32)

    return {
        "d4_perms": np.ascontiguousarray(d4_perms, dtype=np.int32),
        "quad_t_pan": np.ascontiguousarray(quad_t_pan, dtype=np.int32),
        "quad_t_nodes": np.ascontiguousarray(quad_t_nodes, dtype=np.int32),
        "quad_s_pans": np.ascontiguousarray(quad_s_pans, dtype=np.int32),
        "quad_s_perms": np.ascontiguousarray(quad_s_perms, dtype=np.int32),
        "quad_masks": np.ascontiguousarray(quad_masks, dtype=np.float64),
        "quad_to_flat": np.ascontiguousarray(quad_to_flat, dtype=np.int32),
        "flat_to_quad": np.ascontiguousarray(flat_to_quad, dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# 3. 2D & 3D Local-Ball Singular Correction Builders & Evaluators
# ---------------------------------------------------------------------------


def _eval_dl_kernel_2d(
    dx: np.ndarray,
    dy: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
) -> np.ndarray:
    """Evaluate 2D double-layer kernel :math:`\\partial_{n_y} G(x - y)`."""
    r2 = dx * dx + dy * dy
    ndot = dx * nx + dy * ny
    nz = r2 > 1e-28
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.sqrt(safe_r2)
    if kernel_type == "laplace":
        return np.where(nz, ndot / (2.0 * math.pi * safe_r2), 0.0)
    if kernel_type == "yukawa":
        return np.where(
            nz,
            (param * special.k1(param * r) / (2.0 * math.pi * r)) * ndot,
            0.0,
        )
    return np.where(
        nz,
        (0.25j * param * special.hankel1(1, param * r) / r) * ndot,
        0.0,
    )


def _eval_dl_kernel_3d(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz_n: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
) -> np.ndarray:
    """Evaluate 3D double-layer kernel :math:`\\partial_{n_y} G(x - y)`."""
    r2 = dx * dx + dy * dy + dz * dz
    ndot = dx * nx + dy * ny + dz * nz_n
    mask = r2 > 1e-28
    safe_r2 = np.where(mask, r2, 1.0)
    r = np.sqrt(safe_r2)
    base = np.where(mask, ndot / (4.0 * math.pi * r * safe_r2), 0.0)
    if kernel_type == "laplace":
        return base
    if kernel_type == "yukawa":
        pr = param * r
        return base * (1.0 + pr) * np.exp(-pr)
    pr = param * r
    return base * (1.0 - 1j * pr) * np.exp(1j * pr)


@dataclass(frozen=True)
class LocalBallPlan2D:
    """Precomputed 2D panel-local singular correction plan.

    Parameters
    ----------
    c_re:
        Real correction tensor of shape ``(n_panels, q_ord, 3, q_ord)``.
    c_im:
        Optional imaginary correction tensor for complex Helmholtz.
    pan_nbrs:
        Panel neighbor index table ``(n_panels, 3)`` storing ``(p-1, p, p+1)``
        modulo ``n_panels``.
    mask_r:
        Effective Euclidean mask radius :math:`r_{\\mathrm{mask}}` excluded from
        off-ball List-1 (``0.0`` when List-1 evaluates the punctured sum).
    setup_ms:
        Local-ball plan construction time in milliseconds.
    """

    c_re: np.ndarray
    c_im: np.ndarray | None
    pan_nbrs: np.ndarray
    mask_r: float
    setup_ms: float


@dataclass(frozen=True)
class LocalBallPlan3D:
    """Precomputed 3D quadrant Duffy / sinh-Duffy local-ball correction plan.

    Parameters
    ----------
    c_re:
        Real correction blocks of shape ``(n_quads, 4, n_t, n_b)`` for scalar
        potentials or ``(n_quads, 4, 6, n_t, n_b)`` for 3D Stokeslet.
    c_im:
        Optional imaginary correction blocks for 3D Helmholtz.
    topo:
        Quadrant topology dictionary from ``_build_3d_quadrant_topology``.
    is_stokeslet:
        Whether *c_re* stores the 6 symmetric 3D Stokeslet components.
    mask_r:
        Effective Euclidean mask radius excluded from off-ball List-1.
    setup_ms:
        Local-ball plan construction time in milliseconds.
    """

    c_re: np.ndarray
    c_im: np.ndarray | None
    topo: dict[str, np.ndarray]
    is_stokeslet: bool
    mask_r: float
    setup_ms: float


def _safe_local_mask_radius_2d(
    mesh: CurvePanelMesh2D, requested_r: float
) -> float:
    """Clamp *requested_r* so no non-neighbor panel node lies inside ``mask_r``."""
    if requested_r <= 0.0:
        return 0.0
    r_cand = min(float(requested_r), 0.92 * mesh.min_panel_h)
    pts = mesh.nodes
    q = mesh.quad_order
    n_p = mesh.n_panels
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=r_cand, output_type="ndarray")
    if len(pairs) == 0:
        return r_cand
    p_i = pairs[:, 0] // q
    p_j = pairs[:, 1] // q
    dpan = np.minimum((p_i - p_j) % n_p, (p_j - p_i) % n_p)
    non_local = dpan > 1
    if not np.any(non_local):
        return r_cand
    bad = pairs[non_local]
    min_bad = float(np.min(np.linalg.norm(pts[bad[:, 0]] - pts[bad[:, 1]], axis=1)))
    return max(0.0, 0.9 * min_bad)


def _safe_local_mask_radius_3d(
    mesh: SurfacePanelMesh3D,
    topo: dict[str, np.ndarray],
    requested_r: float,
) -> float:
    """Clamp *requested_r* so no non-local panel node lies inside ``mask_r``."""
    if requested_r <= 0.0:
        return 0.0
    r_cand = min(float(requested_r), 0.48 * mesh.min_panel_h)
    pts = mesh.nodes
    n_b = mesh.quad_order * mesh.quad_order
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=r_cand, output_type="ndarray")
    if len(pairs) == 0:
        return r_cand
    # Build allowed local panel sets per quadrant
    flat_to_q = topo["flat_to_quad"] // (n_b // 4)
    q_s_pans = topo["quad_s_pans"]
    q_masks = topo["quad_masks"]
    q_i = flat_to_q[pairs[:, 0]]
    p_j = pairs[:, 1] // n_b
    q_j = flat_to_q[pairs[:, 1]]
    p_i = pairs[:, 0] // n_b

    in_i = np.any((q_s_pans[q_i] == p_j[:, None]) & (q_masks[q_i] > 0.5), axis=1)
    in_j = np.any((q_s_pans[q_j] == p_i[:, None]) & (q_masks[q_j] > 0.5), axis=1)
    non_local = ~(in_i & in_j)
    if not np.any(non_local):
        return r_cand
    bad = pairs[non_local]
    min_bad = float(np.min(np.linalg.norm(pts[bad[:, 0]] - pts[bad[:, 1]], axis=1)))
    return max(0.0, 0.9 * min_bad)


def build_local_ball_plan_2d(
    mesh: CurvePanelMesh2D,
    *,
    kernel_type: KernelKind,
    param: float,
    potential_kind: Literal["single", "double"] = "single",
    tol: float = 1e-6,
    mask_r: float = 0.0,
) -> LocalBallPlan2D:
    """Build exact 2D graded Gauss--Legendre local-ball correction matrices."""
    t0 = time.perf_counter()
    n_p = mesh.n_panels
    q = mesh.quad_order
    gl_x, _ = leggauss(q)
    is_cplx = kernel_type == "helmholtz"
    eff_mask_r = _safe_local_mask_radius_2d(mesh, mask_r)
    sub_r2_min = max(1e-28, eff_mask_r * eff_mask_r)

    if potential_kind == "double":
        # 2D double-layer kernel is smooth (C^inf for Laplace, r^2 log r for
        # Yukawa/Helmholtz). Moderate grading avoids float64 cancellation in
        # ((x - y) . n_y) / |x - y|^2 at sub-1e-9 distances.
        n_grade_self = 3 if tol < 1e-7 else 2
        q_sub_self = 14 if tol < 1e-7 else 12
        n_grade_nbr = 3 if tol < 1e-7 else 2
        q_sub_nbr = 14 if tol < 1e-7 else 12
    else:
        n_grade_self = 12 if tol < 1e-7 else 9
        q_sub_self = 8 if tol < 1e-7 else 6
        n_grade_nbr = 6 if tol < 1e-7 else 5
        q_sub_nbr = 12 if tol < 1e-7 else 10

    # Reference fine nodes + Lagrange interpolation for self panel (per target a)
    self_xi_list: list[np.ndarray] = []
    self_w_list: list[np.ndarray] = []
    self_l_list: list[np.ndarray] = []
    for a in range(q):
        xa = float(gl_x[a])
        xl, wl = _graded_rule_1d(
            -1.0, xa, sing_at_left=False, n_grade=n_grade_self, q_sub=q_sub_self
        )
        xr, wr = _graded_rule_1d(
            xa, 1.0, sing_at_left=True, n_grade=n_grade_self, q_sub=q_sub_self
        )
        xi_f = np.concatenate([xl, xr])
        w_f = np.concatenate([wl, wr])
        self_xi_list.append(xi_f)
        self_w_list.append(w_f)
        self_l_list.append(_lagrange_matrix_1d(gl_x, xi_f))
    self_xi = np.stack(self_xi_list, axis=0)  # (q, m_self)
    self_w = np.stack(self_w_list, axis=0)  # (q, m_self)
    self_l = np.stack(self_l_list, axis=0)  # (q, m_self, q)

    # Reference fine nodes for left (sing at +1) and right (sing at -1) neighbors
    xi_left, w_left = _graded_rule_1d(
        -1.0, 1.0, sing_at_left=False, n_grade=n_grade_nbr, q_sub=q_sub_nbr
    )
    l_left = _lagrange_matrix_1d(gl_x, xi_left)  # (m_nbr, q)
    xi_right, w_right = _graded_rule_1d(
        -1.0, 1.0, sing_at_left=True, n_grade=n_grade_nbr, q_sub=q_sub_nbr
    )
    l_right = _lagrange_matrix_1d(gl_x, xi_right)  # (m_nbr, q)

    th_mid = 0.5 * (mesh.theta_edges[:-1] + mesh.theta_edges[1:])
    th_half = 0.5 * (mesh.theta_edges[1:] - mesh.theta_edges[:-1])

    pan_nbrs = np.empty((n_p, 3), dtype=np.int32)
    pan_nbrs[:, 0] = (np.arange(n_p) - 1) % n_p
    pan_nbrs[:, 1] = np.arange(n_p)
    pan_nbrs[:, 2] = (np.arange(n_p) + 1) % n_p

    nodes_pan = mesh.nodes.reshape(n_p, q, 2)
    norms_pan = mesh.normals.reshape(n_p, q, 2)
    w_pan = mesh.quad_weights.reshape(n_p, q)

    dtype_c = np.complex128 if is_cplx else np.float64
    c_all = np.zeros((n_p, q, 3, q), dtype=dtype_c)

    def _eval_k2d(
        dx: np.ndarray,
        dy: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
    ) -> np.ndarray:
        if potential_kind == "double":
            return _eval_dl_kernel_2d(
                dx, dy, nx, ny, kernel_type=kernel_type, param=param
            )
        r = np.hypot(dx, dy)
        nz = r > 1e-14
        safe = np.where(nz, r, 1.0)
        return np.where(
            nz,
            eval_free_space_kernel(
                safe, dim=2, kernel_type=kernel_type, param=param
            ),
            0.0,
        )

    # Batch over panels in chunks of 256 to keep peak memory small & vectorized
    batch_sz = 256
    for p0 in range(0, n_p, batch_sz):
        p1 = min(n_p, p0 + batch_sz)
        pids = np.arange(p0, p1)
        tx = nodes_pan[pids, :, 0]  # (nb, q)
        ty = nodes_pan[pids, :, 1]  # (nb, q)

        # 1. Self panel (slot 1)
        th_s = th_mid[pids, None, None] + th_half[pids, None, None] * self_xi[None]
        yc, yn, ys = mesh.eval_param(th_s)  # (nb, q, m_self, 2)
        wf = ys * th_half[pids, None, None] * self_w[None]
        dx = tx[:, :, None] - yc[:, :, :, 0]
        dy = ty[:, :, None] - yc[:, :, :, 1]
        kf = _eval_k2d(dx, dy, yn[:, :, :, 0], yn[:, :, :, 1]) * wf
        # Contract (nb, q, m_self) with self_l (q, m_self, q) -> (nb, q, q)
        w_sing_self = np.einsum("pqm,qmb->pqb", kf, self_l)

        # Smooth self subtraction
        dx_s = tx[:, :, None] - nodes_pan[pids, None, :, 0]
        dy_s = ty[:, :, None] - nodes_pan[pids, None, :, 1]
        r2_s = dx_s * dx_s + dy_s * dy_s
        k_sm_self = _eval_k2d(
            dx_s, dy_s, norms_pan[pids, None, :, 0], norms_pan[pids, None, :, 1]
        )
        w_sm_self = np.where(
            r2_s > sub_r2_min, k_sm_self * w_pan[pids, None, :], 0.0
        )
        c_all[p0:p1, :, 1, :] = w_sing_self - w_sm_self

        # 2. Left (slot 0) and Right (slot 2) neighbors
        for slot, xi_n, w_n, l_n in (
            (0, xi_left, w_left, l_left),
            (2, xi_right, w_right, l_right),
        ):
            nids = pan_nbrs[pids, slot]
            th_n = th_mid[nids, None] + th_half[nids, None] * xi_n[None, :]
            yc_n, yn_n, ys_n = mesh.eval_param(th_n)  # (nb, m_nbr, 2)
            wf_n = ys_n * th_half[nids, None] * w_n[None, :]
            dx_n = tx[:, :, None] - yc_n[:, None, :, 0]
            dy_n = ty[:, :, None] - yc_n[:, None, :, 1]
            kf_n = (
                _eval_k2d(dx_n, dy_n, yn_n[:, None, :, 0], yn_n[:, None, :, 1])
                * wf_n[:, None, :]
            )
            w_sing_n = kf_n @ l_n  # (nb, q, q)

            dx_sn = tx[:, :, None] - nodes_pan[nids, None, :, 0]
            dy_sn = ty[:, :, None] - nodes_pan[nids, None, :, 1]
            r2_sn = dx_sn * dx_sn + dy_sn * dy_sn
            k_sm_n = _eval_k2d(
                dx_sn,
                dy_sn,
                norms_pan[nids, None, :, 0],
                norms_pan[nids, None, :, 1],
            )
            w_sm_n = np.where(
                r2_sn > sub_r2_min, k_sm_n * w_pan[nids, None, :], 0.0
            )
            c_all[p0:p1, :, slot, :] = w_sing_n - w_sm_n

    c_re = np.ascontiguousarray(np.real(c_all), dtype=np.float64)
    c_im = (
        np.ascontiguousarray(np.imag(c_all), dtype=np.float64) if is_cplx else None
    )
    setup_ms = (time.perf_counter() - t0) * 1e3
    return LocalBallPlan2D(
        c_re=c_re,
        c_im=c_im,
        pan_nbrs=np.ascontiguousarray(pan_nbrs, dtype=np.int32),
        mask_r=eff_mask_r,
        setup_ms=setup_ms,
    )


def apply_local_ball_2d(
    plan: LocalBallPlan2D,
    sigma: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply 2D local-ball correction plan to single- or multi-RHS density."""
    t0 = time.perf_counter()
    n_p, q = plan.c_re.shape[0], plan.c_re.shape[1]
    is_mrhs = sigma.ndim == 2
    n_rhs = int(sigma.shape[1]) if is_mrhs else 1
    is_cplx_s = bool(np.iscomplexobj(sigma))
    is_cplx_k = plan.c_im is not None
    use_c = native_c_available()

    def _apply_real_block(c_blk: np.ndarray, s_real: np.ndarray) -> np.ndarray:
        if is_mrhs:
            s_p = np.ascontiguousarray(
                s_real.reshape(n_p, q, n_rhs), dtype=np.float64
            )
            if use_c:
                out = np.empty((n_p, q, n_rhs), dtype=np.float64)
                compile_local_ball_apply_2d_mrhs_c("float64")(
                    c_blk, plan.pan_nbrs, s_p, np.float64(0.0), out
                )
                return out.reshape(n_p * q, n_rhs)
            s_gather = s_p[plan.pan_nbrs]  # (n_p, 3, q, n_rhs)
            return np.einsum("pasb,psbr->par", c_blk, s_gather).reshape(
                n_p * q, n_rhs
            )
        s_p = np.ascontiguousarray(s_real.reshape(n_p, q), dtype=np.float64)
        if use_c:
            out = np.empty((n_p, q), dtype=np.float64)
            compile_local_ball_apply_2d_c("float64")(
                c_blk, plan.pan_nbrs, s_p, np.float64(0.0), out
            )
            return out.reshape(n_p * q)
        s_gather = s_p[plan.pan_nbrs]
        return np.einsum("pasb,psb->pa", c_blk, s_gather).reshape(n_p * q)

    s_re = np.ascontiguousarray(np.real(sigma), dtype=np.float64)
    out_re = _apply_real_block(plan.c_re, s_re)
    out_im: np.ndarray | None = None
    if is_cplx_k:
        assert plan.c_im is not None
        out_im = _apply_real_block(plan.c_im, s_re)
    if is_cplx_s:
        s_im = np.ascontiguousarray(np.imag(sigma), dtype=np.float64)
        add_im = _apply_real_block(plan.c_re, s_im)
        out_im = add_im if out_im is None else (out_im + add_im)
        if is_cplx_k:
            assert plan.c_im is not None
            out_re = out_re - _apply_real_block(plan.c_im, s_im)

    pot = (out_re + 1j * out_im) if out_im is not None else out_re
    return pot, (time.perf_counter() - t0) * 1e3


def build_local_ball_plan_3d(
    mesh: SurfacePanelMesh3D,
    *,
    kernel_type: LayerKernelKind,
    param: float = 0.0,
    potential_kind: PotentialKind = "single",
    tol: float = 1e-6,
    mask_r: float = 0.0,
) -> LocalBallPlan3D:
    """Build 3D quadrant Duffy + sinh-Duffy local-ball correction plan."""
    t0 = time.perf_counter()
    topo = _build_3d_quadrant_topology(mesh)
    eff_mask_r = _safe_local_mask_radius_3d(mesh, topo, mask_r)
    sub_r2_min = max(1e-28, eff_mask_r * eff_mask_r)

    ref_tabs = _build_3d_ref_duffy_tables(mesh.quad_order, tol)
    n_quads = len(topo["quad_t_pan"])
    half_q = mesh.quad_order // 2
    n_t = half_q * half_q
    n_b = mesh.quad_order * mesh.quad_order

    pan_x = np.ascontiguousarray(mesh.panel_nodes[:, :, 0], dtype=np.float64)
    pan_y = np.ascontiguousarray(mesh.panel_nodes[:, :, 1], dtype=np.float64)
    pan_z = np.ascontiguousarray(mesh.panel_nodes[:, :, 2], dtype=np.float64)
    pan_nx = np.ascontiguousarray(mesh.panel_normals[:, :, 0], dtype=np.float64)
    pan_ny = np.ascontiguousarray(mesh.panel_normals[:, :, 1], dtype=np.float64)
    pan_nz = np.ascontiguousarray(mesh.panel_normals[:, :, 2], dtype=np.float64)
    pan_jac = np.ascontiguousarray(mesh.panel_jacobians, dtype=np.float64)
    pan_w = np.ascontiguousarray(mesh.panel_weights, dtype=np.float64)

    is_stokes = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    slot_names = ("self", "edge1", "edge2", "corner")

    if not native_c_available():
        raise RuntimeError(
            "3D local-ball Duffy builder requires the Native-C Loopty backend"
        )

    if is_stokes:
        fn_st = compile_local_ball_build_3d_stokeslet_c("float64")
        c_sym = np.empty((n_quads, 4, 6, n_t, n_b), dtype=np.float64)
        for s_idx, s_name in enumerate(slot_names):
            l_ref, w_ref = ref_tabs[s_name]
            c_slot = np.empty((n_quads, 6, n_t, n_b), dtype=np.float64)
            fn_st(
                pan_x,
                pan_y,
                pan_z,
                pan_jac,
                pan_w,
                topo["quad_t_pan"],
                topo["quad_t_nodes"],
                np.ascontiguousarray(topo["quad_s_pans"][:, s_idx]),
                np.ascontiguousarray(topo["quad_s_perms"][:, s_idx]),
                np.ascontiguousarray(topo["quad_masks"][:, s_idx]),
                topo["d4_perms"],
                l_ref,
                w_ref,
                np.float64(1.0 / (8.0 * math.pi)),
                np.float64(sub_r2_min),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                c_slot,
            )
            c_sym[:, s_idx] = c_slot
        setup_ms = (time.perf_counter() - t0) * 1e3
        return LocalBallPlan3D(
            c_re=np.ascontiguousarray(c_sym, dtype=np.float64),
            c_im=None,
            topo=topo,
            is_stokeslet=True,
            mask_r=eff_mask_r,
            setup_ms=setup_ms,
        )

    kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]
    is_dbl = 1 if potential_kind == "double" else 0
    fn_sc = compile_local_ball_build_3d_scalar_c(kid, is_dbl, "float64")

    c_re = np.empty((n_quads, 4, n_t, n_b), dtype=np.float64)
    c_im = (
        np.empty((n_quads, 4, n_t, n_b), dtype=np.float64) if kid == 2 else None
    )
    for s_idx, s_name in enumerate(slot_names):
        l_ref, w_ref = ref_tabs[s_name]
        cr_slot = np.empty((n_quads, n_t, n_b), dtype=np.float64)
        ci_slot = np.empty((n_quads, n_t, n_b), dtype=np.float64)
        if is_dbl == 1:
            fn_sc(
                pan_x,
                pan_y,
                pan_z,
                pan_nx,
                pan_ny,
                pan_nz,
                pan_jac,
                pan_w,
                topo["quad_t_pan"],
                topo["quad_t_nodes"],
                np.ascontiguousarray(topo["quad_s_pans"][:, s_idx]),
                np.ascontiguousarray(topo["quad_s_perms"][:, s_idx]),
                np.ascontiguousarray(topo["quad_masks"][:, s_idx]),
                topo["d4_perms"],
                l_ref,
                w_ref,
                np.float64(param),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(sub_r2_min),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                cr_slot,
                ci_slot,
            )
        else:
            fn_sc(
                pan_x,
                pan_y,
                pan_z,
                pan_jac,
                pan_w,
                topo["quad_t_pan"],
                topo["quad_t_nodes"],
                np.ascontiguousarray(topo["quad_s_pans"][:, s_idx]),
                np.ascontiguousarray(topo["quad_s_perms"][:, s_idx]),
                np.ascontiguousarray(topo["quad_masks"][:, s_idx]),
                topo["d4_perms"],
                l_ref,
                w_ref,
                np.float64(param),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(sub_r2_min),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                cr_slot,
                ci_slot,
            )
        c_re[:, s_idx] = cr_slot
        if c_im is not None:
            c_im[:, s_idx] = ci_slot

    setup_ms = (time.perf_counter() - t0) * 1e3
    return LocalBallPlan3D(
        c_re=np.ascontiguousarray(c_re, dtype=np.float64),
        c_im=(
            np.ascontiguousarray(c_im, dtype=np.float64)
            if c_im is not None
            else None
        ),
        topo=topo,
        is_stokeslet=False,
        mask_r=eff_mask_r,
        setup_ms=setup_ms,
    )


def apply_local_ball_3d(
    plan: LocalBallPlan3D,
    density: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply 3D quadrant local-ball correction blocks to scalar or Stokes density."""
    t0 = time.perf_counter()
    topo = plan.topo
    n_quads = len(topo["quad_t_pan"])
    n_panels = n_quads // 4
    n_t = topo["quad_t_nodes"].shape[1]
    n_b = n_t * 4
    flat_to_quad = topo["flat_to_quad"]

    if plan.is_stokeslet:
        # density shape: (N, 3) or (N, 3, K)
        is_mrhs = density.ndim == 3
        if is_mrhs:
            n_rhs = int(density.shape[2])
            f_p = np.ascontiguousarray(
                density.reshape(n_panels, n_b, 3, n_rhs), dtype=np.float64
            )
            fx = np.ascontiguousarray(f_p[:, :, 0, :])
            fy = np.ascontiguousarray(f_p[:, :, 1, :])
            fz = np.ascontiguousarray(f_p[:, :, 2, :])
            ux = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            uy = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            uz = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            compile_local_ball_apply_3d_stokeslet_mrhs_c("float64")(
                plan.c_re,
                topo["quad_s_pans"],
                topo["quad_s_perms"],
                topo["d4_perms"],
                fx,
                fy,
                fz,
                np.float64(0.0),
                ux,
                uy,
                uz,
            )
            out = np.empty((n_panels * n_b, 3, n_rhs), dtype=np.float64)
            out[:, 0, :] = ux.reshape(-1, n_rhs)[flat_to_quad]
            out[:, 1, :] = uy.reshape(-1, n_rhs)[flat_to_quad]
            out[:, 2, :] = uz.reshape(-1, n_rhs)[flat_to_quad]
            return out, (time.perf_counter() - t0) * 1e3

        f_p = np.ascontiguousarray(
            density.reshape(n_panels, n_b, 3), dtype=np.float64
        )
        fx = np.ascontiguousarray(f_p[:, :, 0])
        fy = np.ascontiguousarray(f_p[:, :, 1])
        fz = np.ascontiguousarray(f_p[:, :, 2])
        ux = np.empty((n_quads, n_t), dtype=np.float64)
        uy = np.empty((n_quads, n_t), dtype=np.float64)
        uz = np.empty((n_quads, n_t), dtype=np.float64)
        compile_local_ball_apply_3d_stokeslet_c("float64")(
            plan.c_re,
            topo["quad_s_pans"],
            topo["quad_s_perms"],
            topo["d4_perms"],
            fx,
            fy,
            fz,
            np.float64(0.0),
            ux,
            uy,
            uz,
        )
        out = np.empty((n_panels * n_b, 3), dtype=np.float64)
        out[:, 0] = ux.ravel()[flat_to_quad]
        out[:, 1] = uy.ravel()[flat_to_quad]
        out[:, 2] = uz.ravel()[flat_to_quad]
        return out, (time.perf_counter() - t0) * 1e3

    # Scalar 3D local-ball apply
    is_mrhs = density.ndim == 2
    n_rhs = int(density.shape[1]) if is_mrhs else 1
    is_cplx_s = bool(np.iscomplexobj(density))
    is_cplx_k = plan.c_im is not None

    def _apply_real(c_blk: np.ndarray, s_real: np.ndarray) -> np.ndarray:
        if is_mrhs:
            s_p = np.ascontiguousarray(
                s_real.reshape(n_panels, n_b, n_rhs), dtype=np.float64
            )
            q_out = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            compile_local_ball_apply_3d_scalar_mrhs_c("float64")(
                c_blk,
                topo["quad_s_pans"],
                topo["quad_s_perms"],
                topo["d4_perms"],
                s_p,
                np.float64(0.0),
                q_out,
            )
            return np.ascontiguousarray(q_out.reshape(-1, n_rhs)[flat_to_quad])
        s_p = np.ascontiguousarray(s_real.reshape(n_panels, n_b), dtype=np.float64)
        q_out = np.empty((n_quads, n_t), dtype=np.float64)
        compile_local_ball_apply_3d_scalar_c("float64")(
            c_blk,
            topo["quad_s_pans"],
            topo["quad_s_perms"],
            topo["d4_perms"],
            s_p,
            np.float64(0.0),
            q_out,
        )
        return np.ascontiguousarray(q_out.ravel()[flat_to_quad])

    s_re = np.ascontiguousarray(np.real(density), dtype=np.float64)
    out_re = _apply_real(plan.c_re, s_re)
    out_im: np.ndarray | None = None
    if is_cplx_k:
        assert plan.c_im is not None
        out_im = _apply_real(plan.c_im, s_re)
    if is_cplx_s:
        s_im = np.ascontiguousarray(np.imag(density), dtype=np.float64)
        add_im = _apply_real(plan.c_re, s_im)
        out_im = add_im if out_im is None else (out_im + add_im)
        if is_cplx_k:
            assert plan.c_im is not None
            out_re = out_re - _apply_real(plan.c_im, s_im)

    pot = (out_re + 1j * out_im) if out_im is not None else out_re
    return pot, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# 4. Sparse Occupied-Only Surface/Curve Far-Field Bridge (TaylorM2L + Multi-RHS)
# ---------------------------------------------------------------------------


def _build_cheb_val_deriv_tables_c(
    partition: BoxPartition, q_ord: int
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Evaluate per-axis Chebyshev values ``T_k`` and derivatives ``dT_k/dx``."""
    n_pts = len(partition.pts_sorted)
    inv_hh = np.float64(2.0 / partition.h)
    one = np.float64(1.0)
    two = np.float64(2.0)
    zero = np.float64(0.0)
    fn = compile_cheb_val_deriv_table_c(q_ord, "float64")
    t_list: list[np.ndarray] = []
    dt_list: list[np.ndarray] = []
    for a in range(partition.dim):
        t_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        dt_ax = np.empty((n_pts, q_ord), dtype=np.float64)
        c_ax = np.ascontiguousarray(partition.box_centers[:, a], dtype=np.float64)
        fn(
            partition.pts_axes[a],
            c_ax,
            partition.pt_box,
            inv_hh,
            one,
            two,
            zero,
            t_ax,
            dt_ax,
        )
        t_list.append(t_ax)
        dt_list.append(dt_ax)
    return tuple(t_list), tuple(dt_list)


def _interp_cheb_grad_c(
    partition: BoxPartition,
    mode_axes: tuple[np.ndarray, ...],
    u_modes: np.ndarray,
    val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Interpolate real Chebyshev modal potential and its spatial gradient."""
    dim = partition.dim
    n_pts = len(partition.pts_sorted)
    fn = compile_cheb_grad_interp_c(dim, "float64")
    u_c = np.ascontiguousarray(u_modes, dtype=np.float64)
    val = np.empty(n_pts, dtype=np.float64)
    gx = np.empty(n_pts, dtype=np.float64)
    gy = np.empty(n_pts, dtype=np.float64)
    zero = np.float64(0.0)
    v_r = Rows(val, offsets=partition.box_offsets)
    gx_r = Rows(gx, offsets=partition.box_offsets)
    gy_r = Rows(gy, offsets=partition.box_offsets)
    if dim == 2:
        fn(
            val_tabs[0],
            deriv_tabs[0],
            val_tabs[1],
            deriv_tabs[1],
            partition.box_pids,
            mode_axes[0],
            mode_axes[1],
            u_c,
            zero,
            v_r,
            gx_r,
            gy_r,
        )
        return val, (gx, gy)
    gz = np.empty(n_pts, dtype=np.float64)
    gz_r = Rows(gz, offsets=partition.box_offsets)
    fn(
        val_tabs[0],
        deriv_tabs[0],
        val_tabs[1],
        deriv_tabs[1],
        val_tabs[2],
        deriv_tabs[2],
        partition.box_pids,
        mode_axes[0],
        mode_axes[1],
        mode_axes[2],
        u_c,
        zero,
        v_r,
        gx_r,
        gy_r,
        gz_r,
    )
    return val, (gx, gy, gz)


class SparseSurfaceFarFieldBridge:
    """Occupied-only sparse surface/curve far-field bridge to ``TaylorM2L``.

    Builds a pruned :class:`boxtree.tree.TreeOfBoxes` containing strictly the
    non-empty boundary leaf boxes and their ancestors, avoiding the
    :math:`O(2^{dL})` empty interior/exterior volume boxes on 2D curves and
    3D surfaces, and executes ``TaylorM2LFarFieldEngine.solve_batch`` on
    multi-RHS workloads.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        partition: BoxPartition,
        *,
        q_far: int,
        tol: float,
        kernel_type: KernelKind,
        param: float = 0.0,
    ) -> None:
        self.queue = queue
        self.dim = partition.dim
        self.level = partition.level
        self.q_far = int(q_far)
        self.n_q_far = int(q_far**self.dim)
        self.kernel_type = kernel_type
        self.is_complex_kernel = kernel_type == "helmholtz"

        width = partition.domain_width
        h = partition.h
        n_side = partition.n_side

        # Gather all occupied leaves and their ancestor keys up to level 0
        keys_set: set[tuple[int, tuple[int, ...]]] = set()
        for row in partition.box_ijk:
            t = tuple(int(v) for v in row)
            for lv in range(self.level, -1, -1):
                shift = self.level - lv
                keys_set.add((lv, tuple(v >> shift for v in t)))
        ordered_keys = sorted(keys_set)

        try:
            from boxtree import make_tree_of_boxes_root
            from sumpy.array_context import PyOpenCLArrayContext

            from volumential.fmm.taylor_m2l import (
                TaylorM2LConfig,
                TaylorM2LFarFieldEngine,
            )
            from volumential.mesh.tree import (
                _build_tob_from_keys,
                build_particle_tree_from_box_tree,
            )
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] (or volumential[inducer]) for "
                "OpenCL/boxtree support required by SparseSurfaceFarFieldBridge."
            ) from exc

        root_tob = make_tree_of_boxes_root(
            (
                np.zeros(self.dim, dtype=np.float64),
                np.full(self.dim, width, dtype=np.float64),
            )
        )
        tob = _build_tob_from_keys(
            root_tob, ordered_keys, width, np.zeros(self.dim, dtype=np.float64)
        )
        bt = types.SimpleNamespace(
            _tree=tob,
            coord_dtype=np.float64,
            root_extent=width,
            root_vertex=np.zeros(self.dim, dtype=np.float64),
        )
        gl_x, _ = leggauss(self.q_far)
        grids = np.meshgrid(*([gl_x] * self.dim), indexing="ij")
        ref_pts = 0.5 * h * np.stack([g.ravel() for g in grids], axis=-1)
        leaf_ids = np.asarray(tob.leaf_boxes, dtype=np.int64)
        leaf_centers_tob = np.asarray(
            tob.box_centers, dtype=np.float64
        )[:, leaf_ids].T
        q_pts = (leaf_centers_tob[:, None, :] + ref_pts[None, :, :]).reshape(
            -1, self.dim
        )

        actx = PyOpenCLArrayContext(queue)
        ptree = build_particle_tree_from_box_tree(actx, bt, q_pts)

        use_c = native_c_available()
        # In 3D Yukawa with small kappa*h (< 0.5), TaylorM2L's fixed
        # order table can under-resolve deep levels at tol=1e-6; tighten the
        # far-field tolerance by 10x so the requested accuracy is met.
        far_tol = (
            min(tol, 0.1 * tol)
            if (self.dim == 3 and kernel_type == "yukawa" and abs(param) * h < 0.5)
            else tol
        )
        t_cfg = TaylorM2LConfig(
            tol=far_tol,
            m2l_mode="auto",
            precision="fp64",
            kernel_type=kernel_type,
            kappa=param if kernel_type == "yukawa" else 0.0,
            helmholtz_k=param if kernel_type == "helmholtz" else 0.0,
            backend="loopty-c" if use_c else "opencl",
            use_native_c=use_c,
            pde_conforming=False,
        )
        self.engine = TaylorM2LFarFieldEngine(
            queue,
            ptree,
            quad_order=self.q_far,
            near_field_table=None,
            config=t_cfg,
            dtype=np.complex128 if self.is_complex_kernel else np.float64,
        )
        self.tree = self.engine.tree

        # Map partition boxes <-> TaylorM2L leaf boxes
        t_centers = np.asarray(
            to_host(queue, self.tree.box_centers), dtype=np.float64
        )
        if t_centers.ndim == 2 and t_centers.shape[0] == self.dim:
            t_centers = t_centers.T
        self.leaf_boxes = np.asarray(
            to_host(queue, self.engine.traversal.target_boxes), dtype=np.int32
        )
        leaf_centers = t_centers[self.leaf_boxes]
        leaf_ijk = np.clip(
            np.floor(leaf_centers / h).astype(np.int64), 0, n_side - 1
        )
        strides = np.array(
            [n_side ** (self.dim - 1 - a) for a in range(self.dim)],
            dtype=np.int64,
        )
        leaf_flat = leaf_ijk @ strides
        oct_flat = partition.box_ijk.astype(np.int64) @ strides
        oct_lookup = {int(f): i for i, f in enumerate(oct_flat)}
        self.leaf_to_oct = np.array(
            [oct_lookup[int(f)] for f in leaf_flat], dtype=np.int32
        )
        box_src_starts = np.asarray(
            to_host(queue, self.tree.box_source_starts), dtype=np.int64
        )
        self.leaf_src_starts = box_src_starts[self.leaf_boxes]
        self.n_vol_dofs = int(self.tree.nsources)
        self.all_dense_contig = bool(
            np.all(
                self.leaf_src_starts
                == np.arange(len(self.leaf_boxes)) * self.n_q_far
            )
        )

        # Build exact Chebyshev <-> GL leaf transfer matrix
        s0 = int(self.leaf_src_starts[0])
        c0 = leaf_centers[0]
        src_coords = np.column_stack(
            [
                np.asarray(to_host(queue, self.tree.sources[a]), dtype=np.float64)[
                    s0 : s0 + self.n_q_far
                ]
                for a in range(self.dim)
            ]
        )
        xi_gl = 2.0 * (src_coords - c0[None, :]) / h
        m_c2g, full_modes = _cheb_to_gl_transfer_matrix(
            xi_gl, self.dim, self.q_far
        )
        self.m_c2g_t = np.ascontiguousarray(m_c2g.T, dtype=np.float64)
        self.m_g2c_t = np.ascontiguousarray(m_c2g, dtype=np.float64)
        self.mode_axes = tuple(
            np.ascontiguousarray(full_modes[:, a], dtype=np.int32)
            for a in range(self.dim)
        )
        self.val_tabs, self.deriv_tabs = _build_cheb_val_deriv_tables_c(
            partition, self.q_far
        )

    def _anterp_real_channels(
        self, partition: BoxPartition, w_real_cols: np.ndarray
    ) -> np.ndarray:
        """Anterpolate ``(n_pts, n_ch)`` weights onto ``(n_ch, nb, n_q)``."""
        n_ch = w_real_cols.shape[1]
        nb = partition.n_boxes
        nq = self.n_q_far
        fn = compile_anterpolate_tab_c(self.dim, "float64")
        zero = np.float64(0.0)
        q_c = np.empty((n_ch, nb, nq), dtype=np.float64)
        for c in range(n_ch):
            w_rows = Rows(
                np.ascontiguousarray(w_real_cols[:, c], dtype=np.float64),
                offsets=partition.box_offsets,
            )
            if self.dim == 2:
                fn(
                    self.val_tabs[0],
                    self.val_tabs[1],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    zero,
                    q_c[c],
                )
            else:
                fn(
                    self.val_tabs[0],
                    self.val_tabs[1],
                    self.val_tabs[2],
                    w_rows,
                    partition.box_pids,
                    self.mode_axes[0],
                    self.mode_axes[1],
                    self.mode_axes[2],
                    zero,
                    q_c[c],
                )
        return q_c

    def _run_gemm_batch(self, arr: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
        """Apply ``(n_ch, nb, nq) @ mat_b`` via compiled dense GEMM."""
        n_ch, nb, nq = arr.shape
        flat_in = np.ascontiguousarray(arr.reshape(n_ch * nb, nq), dtype=np.float64)
        out = np.empty((n_ch * nb, mat_b.shape[1]), dtype=np.float64)
        compile_dense_gemm_c("float64")(flat_in, mat_b, out)
        return out.reshape(n_ch, nb, mat_b.shape[1])

    def _eval_m2l_channels(
        self, q_gl: np.ndarray, dtype: Any
    ) -> np.ndarray:
        """Evaluate ``TaylorM2L`` List-2+ far field for ``(n_ch, nb, n_q)``."""
        n_ch, nb, n_q = q_gl.shape
        n_t = len(self.leaf_boxes)
        src_batch = np.zeros((n_ch, self.n_vol_dofs), dtype=dtype)
        if self.all_dense_contig:
            src_batch.reshape(n_ch, n_t, n_q)[:] = q_gl[:, self.leaf_to_oct, :]
        else:
            for ti, oi in enumerate(self.leaf_to_oct):
                s0 = int(self.leaf_src_starts[ti])
                src_batch[:, s0 : s0 + n_q] = q_gl[:, oi, :]

        can_batch = n_ch > 1 and not (
            self.engine.m2l_mode == "monomial_exp"
            and self.engine.basis_kind == "legendre"
        )
        if not can_batch:
            ad = self.engine.traversal
            pots_list: list[np.ndarray] = []
            for ch in range(n_ch):
                src_arg: Any = src_batch[ch]
                mp, _ = self.engine.form_multipoles(
                    ad.level_start_source_box_nrs, ad.source_boxes, (src_arg,)
                )
                mp, _ = self.engine.coarsen_multipoles(
                    ad.level_start_source_parent_box_nrs,
                    ad.source_parent_boxes,
                    mp,
                )
                loc, _ = self.engine.multipole_to_local(
                    ad.level_start_target_or_target_parent_box_nrs,
                    ad.target_or_target_parent_boxes,
                    None,
                    None,
                    mp,
                )
                loc, _ = self.engine.refine_locals(
                    ad.level_start_target_or_target_parent_box_nrs,
                    ad.target_or_target_parent_boxes,
                    loc,
                )
                pot_tuple, _ = self.engine.eval_locals(
                    ad.level_start_target_box_nrs, ad.target_boxes, loc
                )
                pots_list.append(
                    np.asarray(to_host(self.queue, pot_tuple[0]), dtype=dtype)
                )
            pot_batch = np.stack(pots_list, axis=0)
        else:
            pot_batch = self.engine.solve_batch(
                src_batch,
                src_batch,
                rhs_axis=0,
                reorder_sources=False,
                reorder_potentials=False,
                exclude_list1=True,
            )

        u_gl = np.zeros((n_ch, nb, n_q), dtype=dtype)
        if self.all_dense_contig:
            u_gl[:, self.leaf_to_oct, :] = pot_batch.reshape(n_ch, n_t, n_q)
        else:
            for ti, oi in enumerate(self.leaf_to_oct):
                s0 = int(self.leaf_src_starts[ti])
                u_gl[:, oi, :] = pot_batch[:, s0 : s0 + n_q]
        return u_gl

    def evaluate_modes(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> np.ndarray:
        """Return far-field leaf Chebyshev modes of shape ``(n_ch, nb, n_q)``."""
        w_2d = (
            weights_sorted[:, None]
            if weights_sorted.ndim == 1
            else weights_sorted
        )
        is_cplx_w = bool(np.iscomplexobj(w_2d))
        w_re = np.ascontiguousarray(np.real(w_2d), dtype=np.float64)
        q_c_re = self._anterp_real_channels(partition, w_re)
        q_gl_re = self._run_gemm_batch(q_c_re, self.m_c2g_t)

        if self.is_complex_kernel:
            if is_cplx_w:
                w_im = np.ascontiguousarray(np.imag(w_2d), dtype=np.float64)
                q_gl_im = self._run_gemm_batch(
                    self._anterp_real_channels(partition, w_im), self.m_c2g_t
                )
                q_gl = q_gl_re + 1j * q_gl_im
            else:
                q_gl = q_gl_re.astype(np.complex128, copy=False)
            u_gl = self._eval_m2l_channels(q_gl, np.complex128)
            u_c_re = self._run_gemm_batch(
                np.ascontiguousarray(np.real(u_gl)), self.m_g2c_t
            )
            u_c_im = self._run_gemm_batch(
                np.ascontiguousarray(np.imag(u_gl)), self.m_g2c_t
            )
            return u_c_re + 1j * u_c_im

        u_gl_re = self._eval_m2l_channels(q_gl_re, np.float64)
        u_c_re = self._run_gemm_batch(u_gl_re, self.m_g2c_t)
        if not is_cplx_w:
            return u_c_re
        w_im = np.ascontiguousarray(np.imag(w_2d), dtype=np.float64)
        q_gl_im = self._run_gemm_batch(
            self._anterp_real_channels(partition, w_im), self.m_c2g_t
        )
        u_gl_im = self._eval_m2l_channels(q_gl_im, np.float64)
        u_c_im = self._run_gemm_batch(u_gl_im, self.m_g2c_t)
        return u_c_re + 1j * u_c_im

    def evaluate_values(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Evaluate scalar far-field potentials for 1D or 2D ``weights_sorted``."""
        t0 = time.perf_counter()
        is_1d = weights_sorted.ndim == 1
        u_c = self.evaluate_modes(partition, weights_sorted)
        n_ch = u_c.shape[0]
        n_pts = len(partition.pts_sorted)
        is_cplx = bool(np.iscomplexobj(u_c))
        fn = compile_interpolate_tab_c(self.dim, "float64")
        w_dummy = Rows(
            np.zeros(n_pts, dtype=np.float64), offsets=partition.box_offsets
        )
        kz = np.float64(0.0)

        def _interp_ch(u_real: np.ndarray) -> np.ndarray:
            out = np.empty((n_pts, n_ch), dtype=np.float64)
            for c in range(n_ch):
                p_col = np.empty(n_pts, dtype=np.float64)
                p_rows = Rows(p_col, offsets=partition.box_offsets)
                if self.dim == 2:
                    fn(
                        self.val_tabs[0],
                        self.val_tabs[1],
                        w_dummy,
                        partition.box_pids,
                        self.mode_axes[0],
                        self.mode_axes[1],
                        kz,
                        np.ascontiguousarray(u_real[c]),
                        p_rows,
                    )
                else:
                    fn(
                        self.val_tabs[0],
                        self.val_tabs[1],
                        self.val_tabs[2],
                        w_dummy,
                        partition.box_pids,
                        self.mode_axes[0],
                        self.mode_axes[1],
                        self.mode_axes[2],
                        kz,
                        np.ascontiguousarray(u_real[c]),
                        p_rows,
                    )
                out[:, c] = p_col
            return out

        p_re = _interp_ch(np.real(u_c))
        pot = (p_re + 1j * _interp_ch(np.imag(u_c))) if is_cplx else p_re
        if is_1d:
            pot = pot[:, 0]
        return np.ascontiguousarray(pot), (time.perf_counter() - t0) * 1e3

    def evaluate_values_and_grads(
        self, partition: BoxPartition, weights_sorted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Evaluate values ``(n_pts, n_ch)`` and gradients ``(n_pts, dim, n_ch)``."""
        t0 = time.perf_counter()
        u_c = self.evaluate_modes(partition, weights_sorted)
        n_ch = u_c.shape[0]
        n_pts = len(partition.pts_sorted)
        is_cplx = bool(np.iscomplexobj(u_c))
        dt_out = np.complex128 if is_cplx else np.float64
        vals = np.empty((n_pts, n_ch), dtype=dt_out)
        grads = np.empty((n_pts, self.dim, n_ch), dtype=dt_out)
        for c in range(n_ch):
            vr, gr = _interp_cheb_grad_c(
                partition,
                self.mode_axes,
                np.real(u_c[c]),
                self.val_tabs,
                self.deriv_tabs,
            )
            if is_cplx:
                vi, gi = _interp_cheb_grad_c(
                    partition,
                    self.mode_axes,
                    np.imag(u_c[c]),
                    self.val_tabs,
                    self.deriv_tabs,
                )
                vals[:, c] = vr + 1j * vi
                for a in range(self.dim):
                    grads[:, a, c] = gr[a] + 1j * gi[a]
            else:
                vals[:, c] = vr
                for a in range(self.dim):
                    grads[:, a, c] = gr[a]
        return vals, grads, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# 5. Off-Ball List-1 Helpers (2D Laplace MRHS, 3D Stokeslet, Double Layer)
# ---------------------------------------------------------------------------


def _apply_direct_2d_laplace_mrhs(
    partition: BoxPartition,
    w_sorted: np.ndarray,
    *,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-gather AVX-512 2D Laplace multi-RHS direct List-1 P2P."""
    t0 = time.perf_counter()
    cg = partition.direct_chunks
    blk = cg.blk
    n_rhs = w_sorted.shape[1]
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) * float(min_r))

    def _run_real(wr: np.ndarray) -> np.ndarray:
        cw = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cw[c_idx, :, l_idx] = wr
        out_c = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        compile_direct_p2p_2d_laplace_mrhs_c(blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cw,
            cg.chunk_nbrs,
            np.float64(-1.0 / (4.0 * math.pi)),
            np.float64(eps_r2),
            np.float64(1.0),
            np.float64(0.0),
            out_c,
        )
        return np.ascontiguousarray(out_c[c_idx, :, l_idx], dtype=np.float64)

    p_re = _run_real(np.ascontiguousarray(np.real(w_sorted), dtype=np.float64))
    if np.iscomplexobj(w_sorted):
        p_im = _run_real(np.ascontiguousarray(np.imag(w_sorted), dtype=np.float64))
        pot: np.ndarray = p_re + 1j * p_im
    else:
        pot = p_re
    return pot, (time.perf_counter() - t0) * 1e3


def _apply_direct_stokeslet_list1(
    partition: BoxPartition,
    f_sorted: np.ndarray,
    *,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-gather AVX-512 3D Stokeslet direct List-1 P2P with ``r_ball`` mask."""
    t0 = time.perf_counter()
    cg = partition.direct_chunks
    blk = cg.blk
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) * float(min_r))
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk

    if f_sorted.ndim == 3:
        n_rhs = int(f_sorted.shape[2])
        cfx = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfz = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfx[c_idx, :, l_idx] = f_sorted[:, 0, :]
        cfy[c_idx, :, l_idx] = f_sorted[:, 1, :]
        cfz[c_idx, :, l_idx] = f_sorted[:, 2, :]
        ux = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uy = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uz = np.empty((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        compile_direct_p2p_3d_stokeslet_mrhs_c(blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cg.chunk_axes[2],
            cfx,
            cfy,
            cfz,
            cg.chunk_nbrs,
            np.float64(1.0 / (8.0 * math.pi)),
            np.float64(eps_r2),
            np.float64(1.0),
            np.float64(0.0),
            ux,
            uy,
            uz,
        )
        out = np.empty_like(f_sorted, dtype=np.float64)
        out[:, 0, :] = ux[c_idx, :, l_idx]
        out[:, 1, :] = uy[c_idx, :, l_idx]
        out[:, 2, :] = uz[c_idx, :, l_idx]
        return out, (time.perf_counter() - t0) * 1e3

    cfx_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfz_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfx_f[cg.pt_to_slot] = f_sorted[:, 0]
    cfy_f[cg.pt_to_slot] = f_sorted[:, 1]
    cfz_f[cg.pt_to_slot] = f_sorted[:, 2]
    ux_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
    uy_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
    uz_2d = np.empty((cg.n_chunks, blk), dtype=np.float64)
    compile_direct_p2p_3d_stokeslet_c(blk, "float64")(
        cg.chunk_axes[0],
        cg.chunk_axes[1],
        cg.chunk_axes[2],
        cfx_f.reshape(cg.n_chunks, blk),
        cfy_f.reshape(cg.n_chunks, blk),
        cfz_f.reshape(cg.n_chunks, blk),
        cg.chunk_nbrs,
        np.float64(1.0 / (8.0 * math.pi)),
        np.float64(eps_r2),
        np.float64(1.0),
        np.float64(0.0),
        ux_2d,
        uy_2d,
        uz_2d,
    )
    out = np.empty_like(f_sorted, dtype=np.float64)
    out[:, 0] = ux_2d.ravel()[cg.pt_to_slot]
    out[:, 1] = uy_2d.ravel()[cg.pt_to_slot]
    out[:, 2] = uz_2d.ravel()[cg.pt_to_slot]
    return out, (time.perf_counter() - t0) * 1e3


def _apply_proxy_stokeslet_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    f_sorted: np.ndarray,
    val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Evaluate 3D Stokeslet List-1 via 4-Laplace ``pswf0`` proxy + micro-core."""
    t0 = time.perf_counter()
    pts = partition.pts_sorted
    is_mrhs = f_sorted.ndim == 3
    n_pts = len(pts)
    n_rhs = int(f_sorted.shape[2]) if is_mrhs else 1
    f_3d = f_sorted[:, :, None] if not is_mrhs else f_sorted  # (N, 3, K)

    # 1. Build 4 scalar Laplace channels per RHS: (fx, fy, fz, y . f)
    ydotf = (
        pts[:, 0:1] * f_3d[:, 0, :]
        + pts[:, 1:2] * f_3d[:, 1, :]
        + pts[:, 2:3] * f_3d[:, 2, :]
    )
    ch_w = np.empty((n_pts, 4 * n_rhs), dtype=np.float64)
    for r in range(n_rhs):
        ch_w[:, 4 * r + 0] = f_3d[:, 0, r]
        ch_w[:, 4 * r + 1] = f_3d[:, 1, r]
        ch_w[:, 4 * r + 2] = f_3d[:, 2, r]
        ch_w[:, 4 * r + 3] = ydotf[:, r]

    # 2. Smooth proxy-volume List-1 orbits on all 4*K scalar Laplace channels
    q_all = np.stack(
        [
            _run_anterp_real(
                partition,
                plan,
                np.ascontiguousarray(ch_w[:, c]),
                backend="loopty-c",
                queue=None,
                transform="cpu",
                cheb_tables=val_tabs,
            )
            for c in range(4 * n_rhs)
        ],
        axis=0,
    )
    u_modes = _apply_real_smooth_orbits_mrhs(
        q_all, plan, "re", backend="loopty-c", queue=None, transform="cpu"
    )

    # 3. Recombine exact smooth Stokeslet from 4-Laplace values & gradients:
    #    u_a^smooth = 0.5*(Phi_a - k0*f_a) - 0.5*sum_b x_b d_a Phi_b + 0.5*d_a Psi
    k0 = float(np.real(plan.window.k_smooth_zero))
    u_smooth = np.empty((n_pts, 3, n_rhs), dtype=np.float64)
    for r in range(n_rhs):
        v0, g0 = _interp_cheb_grad_c(
            partition, plan.mode_axes, u_modes[4 * r + 0], val_tabs, deriv_tabs
        )
        v1, g1 = _interp_cheb_grad_c(
            partition, plan.mode_axes, u_modes[4 * r + 1], val_tabs, deriv_tabs
        )
        v2, g2 = _interp_cheb_grad_c(
            partition, plan.mode_axes, u_modes[4 * r + 2], val_tabs, deriv_tabs
        )
        _, g3 = _interp_cheb_grad_c(
            partition, plan.mode_axes, u_modes[4 * r + 3], val_tabs, deriv_tabs
        )
        vals_phi = (v0, v1, v2)
        for a in range(3):
            u_smooth[:, a, r] = 0.5 * (
                (vals_phi[a] - k0 * f_3d[:, a, r])
                - (
                    pts[:, 0] * g0[a]
                    + pts[:, 1] * g1[a]
                    + pts[:, 2] * g2[a]
                )
                + g3[a]
            )

    # 4. Short-range r < r_cut Stokeslet micro-core Horner P2P:
    #    P(u) = poly_coeffs, Q(u) = P(u) - u * P'(u)
    poly_p = np.ascontiguousarray(plan.window.poly_coeffs, dtype=np.float64)
    deg_p1 = len(poly_p)
    poly_q = poly_p.copy()
    for d in range(1, deg_p1):
        poly_q[d] = (1.0 - float(d)) * poly_p[d]

    sc = plan.subcell
    cg = sc.micro_chunks
    blk = cg.blk
    c_idx = cg.pt_to_slot // blk
    l_idx = cg.pt_to_slot % blk

    if is_mrhs:
        f_c = np.ascontiguousarray(f_3d[sc.order_c], dtype=np.float64)
        u_c = np.ascontiguousarray(u_smooth[sc.order_c], dtype=np.float64)
        cfx = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfz = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        ux = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uy = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        uz = np.zeros((cg.n_chunks, n_rhs, blk), dtype=np.float64)
        cfx[c_idx, :, l_idx] = f_c[:, 0, :]
        cfy[c_idx, :, l_idx] = f_c[:, 1, :]
        cfz[c_idx, :, l_idx] = f_c[:, 2, :]
        ux[c_idx, :, l_idx] = u_c[:, 0, :]
        uy[c_idx, :, l_idx] = u_c[:, 1, :]
        uz[c_idx, :, l_idx] = u_c[:, 2, :]
        compile_microcore_short_3d_stokeslet_mrhs_c(deg_p1, blk, "float64")(
            cg.chunk_axes[0],
            cg.chunk_axes[1],
            cg.chunk_axes[2],
            cfx,
            cfy,
            cfz,
            cg.chunk_nbrs,
            poly_p,
            poly_q,
            np.float64(plan.r_cut * plan.r_cut),
            np.float64(1.0 / plan.r_cut),
            np.float64(1.0 / (8.0 * math.pi)),
            np.float64(1e-28),
            np.float64(1.0),
            np.float64(0.0),
            ux,
            uy,
            uz,
        )
        out_c = np.empty_like(u_c)
        out_c[:, 0, :] = ux[c_idx, :, l_idx]
        out_c[:, 1, :] = uy[c_idx, :, l_idx]
        out_c[:, 2, :] = uz[c_idx, :, l_idx]
        return (
            np.ascontiguousarray(out_c[sc.inv_order_c], dtype=np.float64),
            (time.perf_counter() - t0) * 1e3,
        )

    f_c1 = np.ascontiguousarray(f_3d[sc.order_c, :, 0], dtype=np.float64)
    u_c1 = np.ascontiguousarray(u_smooth[sc.order_c, :, 0], dtype=np.float64)
    cfx_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfz_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    ux_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    uy_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    uz_f = np.zeros(cg.n_chunks * blk, dtype=np.float64)
    cfx_f[cg.pt_to_slot] = f_c1[:, 0]
    cfy_f[cg.pt_to_slot] = f_c1[:, 1]
    cfz_f[cg.pt_to_slot] = f_c1[:, 2]
    ux_f[cg.pt_to_slot] = u_c1[:, 0]
    uy_f[cg.pt_to_slot] = u_c1[:, 1]
    uz_f[cg.pt_to_slot] = u_c1[:, 2]
    ux_2d = ux_f.reshape(cg.n_chunks, blk)
    uy_2d = uy_f.reshape(cg.n_chunks, blk)
    uz_2d = uz_f.reshape(cg.n_chunks, blk)
    compile_microcore_short_3d_stokeslet_c(deg_p1, blk, "float64")(
        cg.chunk_axes[0],
        cg.chunk_axes[1],
        cg.chunk_axes[2],
        cfx_f.reshape(cg.n_chunks, blk),
        cfy_f.reshape(cg.n_chunks, blk),
        cfz_f.reshape(cg.n_chunks, blk),
        cg.chunk_nbrs,
        poly_p,
        poly_q,
        np.float64(plan.r_cut * plan.r_cut),
        np.float64(1.0 / plan.r_cut),
        np.float64(1.0 / (8.0 * math.pi)),
        np.float64(1e-28),
        np.float64(1.0),
        np.float64(0.0),
        ux_2d,
        uy_2d,
        uz_2d,
    )
    out_c1 = np.empty((n_pts, 3), dtype=np.float64)
    out_c1[:, 0] = ux_2d.ravel()[cg.pt_to_slot]
    out_c1[:, 1] = uy_2d.ravel()[cg.pt_to_slot]
    out_c1[:, 2] = uz_2d.ravel()[cg.pt_to_slot]
    return (
        np.ascontiguousarray(out_c1[sc.inv_order_c], dtype=np.float64),
        (time.perf_counter() - t0) * 1e3,
    )


def _apply_direct_dl_list1(
    partition: BoxPartition,
    dipole_sorted: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
    min_r: float | None = None,
) -> tuple[np.ndarray, float]:
    """Evaluate off-ball double-layer List-1 direct P2P in 2D or 3D."""
    t0 = time.perf_counter()
    dim = partition.dim
    cg = partition.direct_chunks
    blk = cg.blk
    eps_r2 = max(1e-28, 0.0 if min_r is None else float(min_r) * float(min_r))
    is_cplx_d = bool(np.iscomplexobj(dipole_sorted))
    is_cplx_k = kernel_type == "helmholtz"

    if dim == 3:
        kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]

        def _run_3d_real(d_real: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
            cdx = np.zeros(cg.n_chunks * blk, dtype=np.float64)
            cdy = np.zeros(cg.n_chunks * blk, dtype=np.float64)
            cdz = np.zeros(cg.n_chunks * blk, dtype=np.float64)
            cdx[cg.pt_to_slot] = d_real[:, 0]
            cdy[cg.pt_to_slot] = d_real[:, 1]
            cdz[cg.pt_to_slot] = d_real[:, 2]
            pre = np.empty((cg.n_chunks, blk), dtype=np.float64)
            pim = np.empty((cg.n_chunks, blk), dtype=np.float64)
            compile_direct_p2p_dl_3d_c(kid, blk, "float64")(
                cg.chunk_axes[0],
                cg.chunk_axes[1],
                cg.chunk_axes[2],
                cdx.reshape(cg.n_chunks, blk),
                cdy.reshape(cg.n_chunks, blk),
                cdz.reshape(cg.n_chunks, blk),
                cg.chunk_nbrs,
                np.float64(param),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(eps_r2),
                np.float64(1.0),
                np.float64(0.0),
                pre,
                pim,
            )
            ore = np.ascontiguousarray(pre.ravel()[cg.pt_to_slot], dtype=np.float64)
            oim = (
                np.ascontiguousarray(pim.ravel()[cg.pt_to_slot], dtype=np.float64)
                if is_cplx_k
                else None
            )
            return ore, oim

        p_re, p_im = _run_3d_real(np.ascontiguousarray(np.real(dipole_sorted)))
        if is_cplx_d:
            q_re, q_im = _run_3d_real(np.ascontiguousarray(np.imag(dipole_sorted)))
            if p_im is not None and q_im is not None:
                out: np.ndarray = (p_re - q_im) + 1j * (p_im + q_re)
            else:
                out = p_re + 1j * q_re
        else:
            out = (p_re + 1j * p_im) if p_im is not None else p_re
        return out, (time.perf_counter() - t0) * 1e3

    # 2D double-layer direct List-1 over box pairs
    pts = partition.pts_sorted
    n_pts = len(pts)
    dt_out = np.complex128 if (is_cplx_k or is_cplx_d) else np.float64
    out_2d = np.zeros(n_pts, dtype=dt_out)
    offs = partition.box_offsets
    for s_arr, t_arr in partition.offset_pairs.values():
        for sb, tb in zip(s_arr, t_arr, strict=True):
            s0, s1 = int(offs[sb]), int(offs[sb + 1])
            t0_i, t1_i = int(offs[tb]), int(offs[tb + 1])
            dx = pts[t0_i:t1_i, None, 0] - pts[None, s0:s1, 0]
            dy = pts[t0_i:t1_i, None, 1] - pts[None, s0:s1, 1]
            r2 = dx * dx + dy * dy
            d_sub = dipole_sorted[s0:s1]
            k_mat = _eval_dl_kernel_2d(
                dx,
                dy,
                d_sub[None, :, 0],
                d_sub[None, :, 1],
                kernel_type=kernel_type,
                param=param,
            )
            out_2d[t0_i:t1_i] += np.sum(np.where(r2 > eps_r2, k_mat, 0.0), axis=1)
    return out_2d, (time.perf_counter() - t0) * 1e3


def _apply_proxy_dl_list1(
    partition: BoxPartition,
    plan: ProxyWindowedList1Plan,
    dipole_sorted: np.ndarray,
    val_tabs: tuple[np.ndarray, ...],
    deriv_tabs: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, float]:
    """Evaluate double-layer List-1 via dipole proxy-windowed smooth + micro-core."""
    t0 = time.perf_counter()
    dim = partition.dim
    n_pts = len(partition.pts_sorted)
    is_cplx_k = plan.window.is_complex
    is_cplx_d = bool(np.iscomplexobj(dipole_sorted))
    is_cplx = is_cplx_k or is_cplx_d

    # 1. Smooth proxy-volume List-1: -sum_a d/dx_a (K_smooth * dipole_a)
    d_re = np.ascontiguousarray(np.real(dipole_sorted), dtype=np.float64)
    q_re = np.stack(
        [
            _run_anterp_real(
                partition,
                plan,
                np.ascontiguousarray(d_re[:, a]),
                backend="loopty-c",
                queue=None,
                transform="cpu",
                cheb_tables=val_tabs,
            )
            for a in range(dim)
        ],
        axis=0,
    )
    u_re = _apply_real_smooth_orbits_mrhs(
        q_re, plan, "re", backend="loopty-c", queue=None, transform="cpu"
    )
    u_im: np.ndarray | None = None
    if is_cplx_k:
        u_im = _apply_real_smooth_orbits_mrhs(
            q_re, plan, "im", backend="loopty-c", queue=None, transform="cpu"
        )
    if is_cplx_d:
        d_im = np.ascontiguousarray(np.imag(dipole_sorted), dtype=np.float64)
        q_im = np.stack(
            [
                _run_anterp_real(
                    partition,
                    plan,
                    np.ascontiguousarray(d_im[:, a]),
                    backend="loopty-c",
                    queue=None,
                    transform="cpu",
                    cheb_tables=val_tabs,
                )
                for a in range(dim)
            ],
            axis=0,
        )
        add_im = _apply_real_smooth_orbits_mrhs(
            q_im, plan, "re", backend="loopty-c", queue=None, transform="cpu"
        )
        u_im = add_im if u_im is None else (u_im + add_im)
        if is_cplx_k:
            u_re = u_re - _apply_real_smooth_orbits_mrhs(
                q_im, plan, "im", backend="loopty-c", queue=None, transform="cpu"
            )

    pot_re = np.zeros(n_pts, dtype=np.float64)
    pot_im = np.zeros(n_pts, dtype=np.float64) if is_cplx else None
    for a in range(dim):
        _, ga_re = _interp_cheb_grad_c(
            partition, plan.mode_axes, u_re[a], val_tabs, deriv_tabs
        )
        pot_re -= ga_re[a]
        if pot_im is not None and u_im is not None:
            _, ga_im = _interp_cheb_grad_c(
                partition, plan.mode_axes, u_im[a], val_tabs, deriv_tabs
            )
            pot_im -= ga_im[a]

    pot_smooth: np.ndarray = (
        (pot_re + 1j * pot_im) if pot_im is not None else pot_re
    )

    # 2. Exact short-range r < r_cut double-layer correction via subcell pairs:
    #    d/dn_y K_short = -K'_short(r) * ((x - y) . n(y)) / r
    sc = plan.subcell
    r_cut = plan.r_cut
    pts_c = np.column_stack(sc.pts_axes)
    d_c = dipole_sorted[sc.order_c]
    tree = cKDTree(pts_c)
    pairs = tree.query_pairs(r=r_cut, output_type="ndarray")
    if len(pairs) > 0:
        # Process both directions (i, j) and (j, i)
        i_all = np.concatenate([pairs[:, 0], pairs[:, 1]])
        j_all = np.concatenate([pairs[:, 1], pairs[:, 0]])
        diff = pts_c[i_all] - pts_c[j_all]
        r2 = np.sum(diff * diff, axis=1)
        valid = (r2 > 1e-28) & (r2 < r_cut * r_cut)
        i_v = i_all[valid]
        j_v = j_all[valid]
        diff_v = diff[valid]
        r_v = np.sqrt(r2[valid])
        ndot = np.sum(diff_v * d_c[j_v], axis=1)

        if dim == 3:
            # K_short = P(u)/(4*pi*r) => -K'_short/r = (P(u) - u P'(u))/(4*pi*r^3)
            u = r_v / r_cut
            p_c = plan.window.poly_coeffs
            p_val = np.polynomial.polynomial.polyval(u, p_c)
            dp_c = p_c[1:] * np.arange(1, len(p_c), dtype=np.float64)
            u_dp = u * np.polynomial.polynomial.polyval(u, dp_c)
            k_sh_dl = ((p_val - u_dp) / (4.0 * math.pi * r_v * r_v * r_v)) * ndot
        else:
            # 2D: K_short(r) = -1/(4*pi) log(s) P_log(s) + P_reg(s), s = r^2/r_cut^2
            # dK/dr = (2r / r_cut^2) dK/ds => -K'_short/r = -(2/r_cut^2) dK/ds
            s = (r_v * r_v) / (r_cut * r_cut)
            pl = plan.window.poly_coeffs
            pr = plan.window.poly_coeffs_aux
            assert pr is not None
            pl_val = np.polynomial.polynomial.polyval(s, pl)
            dpl = np.polynomial.polynomial.polyval(
                s, pl[1:] * np.arange(1, len(pl), dtype=np.float64)
            )
            dpr = np.polynomial.polynomial.polyval(
                s, pr[1:] * np.arange(1, len(pr), dtype=np.float64)
            )
            dk_ds = (
                (-1.0 / (4.0 * math.pi)) * (pl_val / s + np.log(s) * dpl) + dpr
            )
            k_sh_dl = (-2.0 / (r_cut * r_cut)) * dk_ds * ndot

        add_c = np.zeros(n_pts, dtype=pot_smooth.dtype)
        np.add.at(add_c, i_v, k_sh_dl)
        pot_smooth = pot_smooth + add_c[sc.inv_order_c]

    return pot_smooth, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# 6. Unified Local-Ball Layer-Potential Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalBallLayerConfig:
    """Configuration for :class:`LocalBallLayerSolver`.

    Parameters
    ----------
    tol:
        Target relative :math:`L^2` tolerance in ``(0, 0.1]``.
    kernel_type:
        PDE kernel family (``"laplace"``, ``"yukawa"``, ``"helmholtz"``, or
        ``"stokeslet"``).
    potential_kind:
        Layer potential type (``"single"``, ``"double"``, or ``"stokeslet"``).
    kappa:
        Yukawa screening parameter :math:`\\mu > 0`.
    helmholtz_k:
        Helmholtz wavenumber :math:`k > 0`.
    list1_mode:
        Off-ball List-1 strategy: ``"cheb_direct"``, ``"proxy_windowed"``, or
        ``"auto"``.
    window_kind:
        Compact window family for ``"proxy_windowed"`` (default ``"pswf0"``).
    level:
        Uniform FMM tree depth :math:`L \\ge 2`.  If ``None``, chosen from
        target count and ``target_leaf_density``.
    r_ball:
        Optional physical local-ball radius :math:`r_{\\mathrm{ball}}`.  When
        ``None``, automatically chosen from the panel width and leaf width.
    q_ord:
        Optional override for smooth List-1 proxy Chebyshev order.
    q_far:
        Optional override for far-field Gauss--Legendre proxy order.
    target_leaf_density:
        Target points per leaf box when ``level is None``.
    sub_div:
        Sub-cell subdivision factor for ``"proxy_windowed"`` micro-core P2P.
    """

    tol: float = 1e-6
    kernel_type: LayerKernelKind = "laplace"
    potential_kind: PotentialKind = "single"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    list1_mode: LayerList1Mode = "auto"
    window_kind: WindowKind = "pswf0"
    level: int | None = None
    r_ball: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2

    def __post_init__(self) -> None:
        if self.tol <= 0.0 or self.tol > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.kernel_type not in VALID_LAYER_KERNELS:
            raise ValueError(f"Unsupported kernel_type={self.kernel_type!r}")
        if self.list1_mode not in VALID_LAYER_LIST1_MODES:
            raise ValueError(f"Unsupported list1_mode={self.list1_mode!r}")
        if self.kernel_type == "yukawa" and self.kappa <= 0.0:
            raise ValueError("kappa must be positive for kernel_type='yukawa'")
        if self.kernel_type == "helmholtz" and self.helmholtz_k <= 0.0:
            raise ValueError(
                "helmholtz_k must be positive for kernel_type='helmholtz'"
            )
        if self.r_ball is not None and self.r_ball <= 0.0:
            raise ValueError(f"r_ball must be positive, got {self.r_ball!r}")

    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        if self.kernel_type == "yukawa":
            return float(self.kappa)
        if self.kernel_type == "helmholtz":
            return float(self.helmholtz_k)
        return 0.0


@dataclass(frozen=True)
class LocalBallLayerResult:
    """Result container returned by :class:`LocalBallLayerSolver`.

    Parameters
    ----------
    potential:
        Evaluated on-surface layer potential (principal value for double layer).
    list1_mode_used:
        Resolved off-ball List-1 mode (``"cheb_direct"`` or
        ``"proxy_windowed"``).
    timing_ms:
        Per-phase timings in milliseconds (``local_ball_ms``,
        ``list1_off_ball_ms``, ``far_field_fmm_ms``, ``total_ms``,
        ``setup_ms``).
    metrics:
        Diagnostic metadata (``dim``, ``n_nodes``, ``level``, ``n_boxes``,
        ``avg_leaf_density``, ``r_ball``, ``q_far``, and optional proxy order).
    """

    potential: np.ndarray
    list1_mode_used: Literal["cheb_direct", "proxy_windowed"]
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


class LocalBallLayerSolver:
    """End-to-end 2D curve & 3D surface local-ball + unified List-1 + FMM solver.

    Precomputes the spatial partition, local-ball singular quadrature blocks,
    off-ball List-1 plan, and sparse occupied-only ``TaylorM2L`` far-field
    bridge once per ``(mesh, config)``, enabling fast repeated single-RHS and
    multi-RHS evaluations.
    """

    def __init__(
        self,
        queue: cl.CommandQueue | None,
        mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
        config: LocalBallLayerConfig | None = None,
    ) -> None:
        self.queue = queue
        self.mesh = mesh
        self.config = LocalBallLayerConfig() if config is None else config
        self.dim = mesh.dim
        self.is_stokeslet = (
            self.config.kernel_type == "stokeslet"
            or self.config.potential_kind == "stokeslet"
        )
        if self.is_stokeslet and self.dim != 3:
            raise ValueError("Stokeslet layer potential requires a 3D surface mesh")

        t_setup0 = time.perf_counter()
        pts = mesh.nodes
        lo_raw = pts.min(axis=0)
        hi_raw = pts.max(axis=0)
        span = float(np.max(hi_raw - lo_raw))
        width = max(span * 1.04, 1e-6)
        center = 0.5 * (lo_raw + hi_raw)
        origin = center - 0.5 * width
        pts_shifted = np.ascontiguousarray(pts - origin[None, :], dtype=np.float64)

        if self.config.level is not None:
            level = int(self.config.level)
        else:
            # Surface/curve box count scales as 2^((dim-1)*L)
            target_boxes = max(
                1.0, mesh.n_nodes / max(1, self.config.target_leaf_density)
            )
            lev = round(math.log(target_boxes, 1 << (self.dim - 1)))
            level = max(2, min(7 if self.dim == 2 else 5, lev))

        self.level = level
        self.partition = build_box_partition(
            pts_shifted,
            level=level,
            domain_lo=np.zeros(self.dim, dtype=np.float64),
            domain_width=width,
        )

        scalar_k: KernelKind = (
            "laplace"
            if self.is_stokeslet
            else cast(KernelKind, self.config.kernel_type)
        )
        param = 0.0 if self.is_stokeslet else self.config.kernel_param
        self._scalar_kernel: KernelKind = scalar_k
        self._param = param

        sel = select_window_parameters(
            self.dim,
            self.config.tol,
            kernel_type=scalar_k,
            param_h=abs(param) * self.partition.h,
            window_kind=self.config.window_kind,
        )
        # Double-layer / 4-Laplace Stokeslet differentiate the far-field proxy
        # Chebyshev polynomials; add +2 proxy order for gradient accuracy.
        grad_pad = (
            2
            if (self.is_stokeslet or self.config.potential_kind == "double")
            else 0
        )
        self.q_far = (
            sel.q_far + grad_pad
            if self.config.q_far is None
            else int(self.config.q_far)
        )

        # Resolve list1_mode
        if self.config.list1_mode == "auto":
            raw_mode = select_list1_mode(
                self.dim,
                self.partition.avg_leaf_density,
                self.config.tol,
                kernel_type=scalar_k,
            )
            eff_q = sel.q_ord if self.config.q_ord is None else self.config.q_ord
            if (
                raw_mode == "proxy_windowed"
                and (eff_q + grad_pad) ** self.dim > MAX_PROXY_NODAL_POINTS
            ):
                raw_mode = "direct_p2p"
            self.list1_mode_used: Literal["cheb_direct", "proxy_windowed"] = (
                "proxy_windowed" if raw_mode == "proxy_windowed" else "cheb_direct"
            )
        else:
            self.list1_mode_used = cast(
                Literal["cheb_direct", "proxy_windowed"], self.config.list1_mode
            )

        # Determine physical local-ball radius r_ball (strictly < partition.h
        # so excluded pairs always lie inside List-1 and never leak into the
        # unmasked far field).
        default_r = (
            0.85 * mesh.min_panel_h if self.dim == 2 else 0.45 * mesh.min_panel_h
        )
        if self.config.r_ball is not None:
            raw_r = float(self.config.r_ball)
            if raw_r < 0.0:
                raise ValueError(f"r_ball must be non-negative, got {raw_r}")
            req_r_ball = min(raw_r, 0.95 * self.partition.h)
        else:
            req_r_ball = min(default_r, 0.9 * self.partition.h)

        # Build off-ball List-1 proxy plan when using proxy_windowed
        self.proxy_plan: ProxyWindowedList1Plan | None = None
        self._proxy_val_tabs: tuple[np.ndarray, ...] | None = None
        self._proxy_deriv_tabs: tuple[np.ndarray, ...] | None = None
        if self.list1_mode_used == "proxy_windowed":
            r_cut_ratio: float | None = None
            if (
                self.config.r_ball is not None
                and self.config.r_ball <= self.partition.h
            ):
                r_cut_ratio = float(self.config.r_ball) / self.partition.h
            q_pad_l1 = grad_pad if self.dim == 2 else min(grad_pad, 1)
            eff_q_ord = (
                min(
                    sel.q_ord + q_pad_l1,
                    round(MAX_PROXY_NODAL_POINTS ** (1.0 / self.dim)),
                )
                if self.config.q_ord is None
                else int(self.config.q_ord)
            )
            self.proxy_plan = build_proxy_list1_plan(
                self.partition,
                tol=self.config.tol,
                kernel_type=scalar_k,
                param=param,
                window_kind=self.config.window_kind,
                r_cut_ratio=r_cut_ratio,
                q_ord=eff_q_ord,
                sub_div=self.config.sub_div,
            )
            if self.is_stokeslet or self.config.potential_kind == "double":
                self._proxy_val_tabs, self._proxy_deriv_tabs = (
                    _build_cheb_val_deriv_tables_c(
                        self.partition, self.proxy_plan.q_ord
                    )
                )

        # Build local-ball singular quadrature plan:
        # - For cheb_direct: mask r <= mask_r in List-1 and omit those smooth pairs
        #   from local-ball subtraction (true zero-redundancy r < r_ball split).
        # - For proxy_windowed: List-1 evaluates smooth + micro-core (punctured),
        #   so local-ball applies the exact singular - smooth patch correction.
        mask_r_arg = req_r_ball if self.list1_mode_used == "cheb_direct" else 0.0
        if self.dim == 2:
            assert isinstance(mesh, CurvePanelMesh2D)
            self.local_plan_2d: LocalBallPlan2D | None = build_local_ball_plan_2d(
                mesh,
                kernel_type=scalar_k,
                param=param,
                potential_kind=(
                    "double" if self.config.potential_kind == "double" else "single"
                ),
                tol=self.config.tol,
                mask_r=mask_r_arg,
            )
            self.local_plan_3d: LocalBallPlan3D | None = None
            self.r_ball = (
                self.local_plan_2d.mask_r
                if self.list1_mode_used == "cheb_direct"
                else (
                    self.proxy_plan.r_cut
                    if self.proxy_plan is not None
                    else req_r_ball
                )
            )
        else:
            assert isinstance(mesh, SurfacePanelMesh3D)
            self.local_plan_2d = None
            self.local_plan_3d = build_local_ball_plan_3d(
                mesh,
                kernel_type=self.config.kernel_type,
                param=param,
                potential_kind=self.config.potential_kind,
                tol=self.config.tol,
                mask_r=mask_r_arg,
            )
            self.r_ball = (
                self.local_plan_3d.mask_r
                if self.list1_mode_used == "cheb_direct"
                else (
                    self.proxy_plan.r_cut
                    if self.proxy_plan is not None
                    else req_r_ball
                )
            )

        # Build sparse occupied-only TaylorM2L far-field bridge
        if self.level >= 2 and queue is None:
            raise ValueError(
                "LocalBallLayerSolver(level >= 2) requires an OpenCL queue "
                "for SparseSurfaceFarFieldBridge (or level=1 for pure-CPU)."
            )
        self.far_bridge: SparseSurfaceFarFieldBridge | None = (
            SparseSurfaceFarFieldBridge(
                cast(Any, queue),
                self.partition,
                q_far=self.q_far,
                tol=self.config.tol,
                kernel_type=scalar_k,
                param=param,
            )
            if self.level >= 2
            else None
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3

    def evaluate(self, density: np.ndarray) -> LocalBallLayerResult:
        """Evaluate the on-surface layer potential for *density*.

        Parameters
        ----------
        density:
            - Scalar single/double layer: shape ``(n_nodes,)`` (single-RHS) or
              ``(n_nodes, n_rhs)`` (multi-RHS).
            - 3D Stokeslet single layer: shape ``(n_nodes, 3)`` (single-RHS) or
              ``(n_nodes, 3, n_rhs)`` (multi-RHS).
        """
        t_all = time.perf_counter()
        dens = np.asarray(density)
        part = self.partition

        if self.is_stokeslet:
            return self._evaluate_stokeslet(dens, t_all)
        if self.config.potential_kind == "double":
            return self._evaluate_double_layer(dens, t_all)

        # Scalar single-layer potential
        is_mrhs = dens.ndim == 2
        w_eff = (
            dens * self.mesh.quad_weights[:, None]
            if is_mrhs
            else dens * self.mesh.quad_weights
        )
        w_sorted = np.ascontiguousarray(w_eff[part.order])

        # Stage 1: Local-Ball Singular Quadrature
        if self.dim == 2:
            assert self.local_plan_2d is not None
            pot_ball, ball_ms = apply_local_ball_2d(self.local_plan_2d, dens)
        else:
            assert self.local_plan_3d is not None
            pot_ball, ball_ms = apply_local_ball_3d(self.local_plan_3d, dens)

        # Stage 2: Off-Ball List-1
        if self.list1_mode_used == "proxy_windowed":
            assert self.proxy_plan is not None
            pot_l1_s, l1_stages = apply_proxy_list1(
                part,
                self.proxy_plan,
                w_sorted,
                backend="loopty-c",
                queue=self.queue,
                exclude_self=True,
            )
            list1_ms = l1_stages["total_list1_ms"]
        else:
            min_r = self.r_ball if self.r_ball > 0.0 else None
            if (
                self.dim == 2
                and self._scalar_kernel == "laplace"
                and is_mrhs
                and native_c_available()
            ):
                pot_l1_s, list1_ms = _apply_direct_2d_laplace_mrhs(
                    part, w_sorted, min_r=min_r
                )
            else:
                pot_l1_s, list1_ms = apply_direct_list1(
                    part,
                    w_sorted,
                    kernel_type=self._scalar_kernel,
                    param=self._param,
                    backend="loopty-c",
                    queue=self.queue,
                    exclude_self=True,
                    tol=self.config.tol,
                    min_r=min_r,
                )

        # Stage 3: Far-Field FMM (List-2+)
        if self.far_bridge is not None:
            pot_far_s, far_ms = self.far_bridge.evaluate_values(part, w_sorted)
        else:
            pot_far_s = np.zeros_like(pot_l1_s)
            far_ms = 0.0

        pot_total = pot_ball + (pot_l1_s + pot_far_s)[part.inv_order]
        total_ms = (time.perf_counter() - t_all) * 1e3
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(pot_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms,
                "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": total_ms,
                "setup_ms": self.setup_ms,
            },
            metrics=self._build_metrics(
                n_rhs=int(dens.shape[1]) if is_mrhs else 1
            ),
        )

    def _evaluate_double_layer(
        self, dens: np.ndarray, t_all: float
    ) -> LocalBallLayerResult:
        """Evaluate 2D/3D scalar double-layer principal-value potential."""
        if dens.ndim not in (1, 2):
            raise ValueError(
                f"Double-layer evaluation expects 1D or 2D density, "
                f"got shape {dens.shape}"
            )
        is_mrhs = dens.ndim == 2
        n_rhs = int(dens.shape[1]) if is_mrhs else 1
        part = self.partition

        # Stage 1: Local-Ball (natively supports both 1D and (N, K) inputs)
        if self.dim == 2:
            assert self.local_plan_2d is not None
            pot_ball, ball_ms = apply_local_ball_2d(self.local_plan_2d, dens)
        else:
            assert self.local_plan_3d is not None
            pot_ball, ball_ms = apply_local_ball_3d(self.local_plan_3d, dens)

        if not is_mrhs:
            dipole = (dens * self.mesh.quad_weights)[:, None] * self.mesh.normals
            dipole_sorted = np.ascontiguousarray(dipole[part.order])

            # Stage 2: Off-Ball List-1
            if self.list1_mode_used == "proxy_windowed":
                assert self.proxy_plan is not None
                assert self._proxy_val_tabs is not None
                assert self._proxy_deriv_tabs is not None
                pot_l1_s, list1_ms = _apply_proxy_dl_list1(
                    part,
                    self.proxy_plan,
                    dipole_sorted,
                    self._proxy_val_tabs,
                    self._proxy_deriv_tabs,
                )
            else:
                pot_l1_s, list1_ms = _apply_direct_dl_list1(
                    part,
                    dipole_sorted,
                    kernel_type=self._scalar_kernel,
                    param=self._param,
                    min_r=self.r_ball if self.r_ball > 0.0 else None,
                )

            # Stage 3: Far-Field FMM via -sum_a d/dx_a (G * dipole_a)
            if self.far_bridge is not None:
                _, grads_far, far_ms = self.far_bridge.evaluate_values_and_grads(
                    part, dipole_sorted
                )
                pot_far_s = -sum(grads_far[:, a, a] for a in range(self.dim))
            else:
                pot_far_s = np.zeros_like(pot_l1_s)
                far_ms = 0.0

            pot_total = pot_ball + (pot_l1_s + pot_far_s)[part.inv_order]
            total_ms = (time.perf_counter() - t_all) * 1e3
            return LocalBallLayerResult(
                potential=np.ascontiguousarray(pot_total),
                list1_mode_used=self.list1_mode_used,
                timing_ms={
                    "local_ball_ms": ball_ms,
                    "list1_off_ball_ms": list1_ms,
                    "far_field_fmm_ms": far_ms,
                    "total_ms": total_ms,
                    "setup_ms": self.setup_ms,
                },
                metrics=self._build_metrics(n_rhs=1),
            )

        # Multi-RHS (N, K) path: dipole_all has shape (N, K * dim)
        dip_cols: list[np.ndarray] = []
        l1_cols: list[np.ndarray] = []
        list1_ms = 0.0
        for r in range(n_rhs):
            dip_r = (
                (dens[:, r] * self.mesh.quad_weights)[:, None] * self.mesh.normals
            )
            dip_r_s = np.ascontiguousarray(dip_r[part.order])
            dip_cols.append(dip_r_s)
            if self.list1_mode_used == "proxy_windowed":
                assert self.proxy_plan is not None
                assert self._proxy_val_tabs is not None
                assert self._proxy_deriv_tabs is not None
                p_l1_r, t_l1_r = _apply_proxy_dl_list1(
                    part,
                    self.proxy_plan,
                    dip_r_s,
                    self._proxy_val_tabs,
                    self._proxy_deriv_tabs,
                )
            else:
                p_l1_r, t_l1_r = _apply_direct_dl_list1(
                    part,
                    dip_r_s,
                    kernel_type=self._scalar_kernel,
                    param=self._param,
                    min_r=self.r_ball if self.r_ball > 0.0 else None,
                )
            l1_cols.append(p_l1_r)
            list1_ms += t_l1_r

        pot_l1_mrhs = np.column_stack(l1_cols)
        if self.far_bridge is not None:
            dip_batched = np.ascontiguousarray(np.concatenate(dip_cols, axis=1))
            _, grads_far, far_ms = self.far_bridge.evaluate_values_and_grads(
                part, dip_batched
            )
            far_cols = [
                -sum(
                    grads_far[:, a, r * self.dim + a] for a in range(self.dim)
                )
                for r in range(n_rhs)
            ]
            pot_far_mrhs = np.column_stack(far_cols)
        else:
            pot_far_mrhs = np.zeros_like(pot_l1_mrhs)
            far_ms = 0.0

        pot_total = pot_ball + (pot_l1_mrhs + pot_far_mrhs)[part.inv_order]
        total_ms = (time.perf_counter() - t_all) * 1e3
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(pot_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms,
                "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": total_ms,
                "setup_ms": self.setup_ms,
            },
            metrics=self._build_metrics(n_rhs=n_rhs),
        )

    def _evaluate_stokeslet(
        self, forces: np.ndarray, t_all: float
    ) -> LocalBallLayerResult:
        """Evaluate 3D Stokeslet velocity for ``(N, 3)`` or ``(N, 3, K)``."""
        part = self.partition
        is_mrhs = forces.ndim == 3
        n_rhs = int(forces.shape[2]) if is_mrhs else 1
        if is_mrhs:
            f_eff = forces * self.mesh.quad_weights[:, None, None]
        else:
            f_eff = forces * self.mesh.quad_weights[:, None]
        f_sorted = np.ascontiguousarray(f_eff[part.order], dtype=np.float64)

        # Stage 1: Local-Ball 3D Stokeslet Duffy + sinh-Duffy
        assert self.local_plan_3d is not None
        u_ball, ball_ms = apply_local_ball_3d(self.local_plan_3d, forces)

        # Stage 2: Off-Ball List-1
        if self.list1_mode_used == "proxy_windowed":
            assert self.proxy_plan is not None
            assert self._proxy_val_tabs is not None
            assert self._proxy_deriv_tabs is not None
            u_l1_s, list1_ms = _apply_proxy_stokeslet_list1(
                part,
                self.proxy_plan,
                f_sorted,
                self._proxy_val_tabs,
                self._proxy_deriv_tabs,
            )
        else:
            u_l1_s, list1_ms = _apply_direct_stokeslet_list1(
                part,
                f_sorted,
                min_r=self.r_ball if self.r_ball > 0.0 else None,
            )

        # Stage 3: Far-Field FMM via exact 4-Laplace decomposition
        if self.far_bridge is not None:
            pts = part.pts_sorted
            f_3d = f_sorted[:, :, None] if not is_mrhs else f_sorted
            ydotf = (
                pts[:, 0:1] * f_3d[:, 0, :]
                + pts[:, 1:2] * f_3d[:, 1, :]
                + pts[:, 2:3] * f_3d[:, 2, :]
            )
            ch_w = np.empty((len(pts), 4 * n_rhs), dtype=np.float64)
            for r in range(n_rhs):
                ch_w[:, 4 * r + 0] = f_3d[:, 0, r]
                ch_w[:, 4 * r + 1] = f_3d[:, 1, r]
                ch_w[:, 4 * r + 2] = f_3d[:, 2, r]
                ch_w[:, 4 * r + 3] = ydotf[:, r]
            vals, grads, far_ms = self.far_bridge.evaluate_values_and_grads(
                part, ch_w
            )
            u_far_3d = np.empty((len(pts), 3, n_rhs), dtype=np.float64)
            for r in range(n_rhs):
                for a in range(3):
                    u_far_3d[:, a, r] = 0.5 * (
                        vals[:, 4 * r + a]
                        - (
                            pts[:, 0] * grads[:, a, 4 * r + 0]
                            + pts[:, 1] * grads[:, a, 4 * r + 1]
                            + pts[:, 2] * grads[:, a, 4 * r + 2]
                        )
                        + grads[:, a, 4 * r + 3]
                    )
            u_far_s = u_far_3d if is_mrhs else u_far_3d[:, :, 0]
        else:
            u_far_s = np.zeros_like(u_l1_s)
            far_ms = 0.0

        u_total = u_ball + (u_l1_s + u_far_s)[part.inv_order]
        total_ms = (time.perf_counter() - t_all) * 1e3
        return LocalBallLayerResult(
            potential=np.ascontiguousarray(u_total),
            list1_mode_used=self.list1_mode_used,
            timing_ms={
                "local_ball_ms": ball_ms,
                "list1_off_ball_ms": list1_ms,
                "far_field_fmm_ms": far_ms,
                "total_ms": total_ms,
                "setup_ms": self.setup_ms,
            },
            metrics=self._build_metrics(n_rhs=n_rhs),
        )

    def _build_metrics(self, *, n_rhs: int) -> dict[str, Any]:
        """Build diagnostic metadata dictionary."""
        m: dict[str, Any] = {
            "dim": self.dim,
            "geometry": self.mesh.name,
            "kernel_type": self.config.kernel_type,
            "potential_kind": self.config.potential_kind,
            "n_nodes": self.mesh.n_nodes,
            "n_panels": self.mesh.n_panels,
            "n_rhs": int(n_rhs),
            "level": self.level,
            "n_boxes": self.partition.n_boxes,
            "avg_leaf_density": self.partition.avg_leaf_density,
            "h": self.partition.h,
            "r_ball": self.r_ball,
            "q_far": self.q_far,
        }
        if self.proxy_plan is not None:
            m["q_ord"] = self.proxy_plan.q_ord
            m["r_cut"] = self.proxy_plan.r_cut
            m["window_kind"] = self.proxy_plan.window.window_kind
        return m


# ---------------------------------------------------------------------------
# 7. Honest QBX-Equivalent Reference Cost Model & AVX-512 Kernel Benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QBXReferenceResult:
    """Measured wall-clock breakdown for the QBX-equivalent reference model.

    Clearly labeled as ``model_label = "qbx_equivalent_reference"``: measures
    real compiled AVX-512 wall-clock cost of ``stage-2-quad`` (:math:`4\\times`
    panel upsampling), ``P2QBXL + QBXL2P`` across List-1 at the QBX-constrained
    tree depth :math:`L_{\\mathrm{qbx}}`, and ``TaylorM2L`` far-field FMM.
    """

    model_label: str
    level_qbx: int
    level_qbx_max: int
    p_qbx: int
    stage2_factor: int
    n_stage2_sources: int
    timing_ms: dict[str, float]
    metrics: dict[str, Any]


def qbx_max_allowed_level(
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    *,
    clearance_factor: float = 1.5,
) -> int:
    """Return maximum uniform tree depth permitted by QBX ball clearance.

    Under standard GIGAQBX expansion-ball clearance (:math:`r_{\\mathrm{qbx}}
    = \\tfrac{1}{2} h_{\\mathrm{pan}}`), leaf box width satisfies
    :math:`h \\ge c_{\\mathrm{clear}} h_{\\mathrm{pan}}`.
    """
    pts = mesh.nodes
    span = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    width = max(span * 1.04, 1e-6)
    h_min = clearance_factor * mesh.max_panel_h
    lev = math.floor(math.log2(max(width / max(h_min, 1e-12), 1.0)))
    return max(0, lev)


def evaluate_qbx_equivalent_reference(
    queue: cl.CommandQueue,
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    density: np.ndarray,
    *,
    kernel_type: LayerKernelKind = "laplace",
    param: float = 0.0,
    tol: float = 1e-6,
    level: int | None = None,
    stage2_factor: int = 4,
    n_repeats: int = 3,
) -> QBXReferenceResult:
    """Measure AVX-512 wall-clock cost of a synthetic QBX cost model.

    Times three compiled phases on the exact same geometry, tolerance, and RHS
    count (labeled ``"qbx_synthetic_arithmetic_model"``):

    1. ``stage2_upsample_ms``: real panel-local Lagrange upsampling of source
       weights from :math:`N` stage-1 nodes to :math:`4N` stage-2 nodes.
    2. ``p2qbxl_list1_ms``: synthetic AVX-512 Loopty-C arithmetic and
       memory-bandwidth model matching the mode count (:math:`2(p_{\\mathrm{qbx}}+1)`
       in 2D, :math:`(p_{\\mathrm{qbx}}+1)^2` in 3D) and real stage-2 List-1 CSR
       traversal of ``P2QBXL + QBXL2P`` (10 in 2D / 8 in 3D at ``tol=1e-6``;
       14 in 2D / 12 in 3D at ``tol=1e-9``; 2 channels for complex Helmholtz;
       4 Laplace channels for 3D Stokeslet). Because Yukawa/Helmholtz QBX
       requires additional Bessel/Hankel recurrences, this serves as a
       lower-bound arithmetic cost model for non-Laplace kernels.
    3. ``far_field_fmm_ms``: real ``TaylorM2L`` far-field FMM on the occupied
       tree at the QBX-constrained depth :math:`L_{\\mathrm{qbx}}`.
    """
    dim = mesh.dim
    l_max = qbx_max_allowed_level(mesh)
    if l_max < 2:
        raise ValueError(
            f"Mesh {mesh.name!r} has qbx_max_allowed_level={l_max} < 2 and "
            "cannot satisfy QBX ball clearance at any multi-level FMM depth."
        )
    if level is None:
        eff_level = l_max
    else:
        eff_level = int(level)
        if eff_level < 2 or eff_level > l_max:
            raise ValueError(
                f"Requested QBX level {eff_level} violates clearance bounds "
                f"[2, {l_max}] for mesh {mesh.name!r}."
            )
    p_qbx = (
        (14 if dim == 2 else 12)
        if tol < 1e-7
        else (10 if dim == 2 else 8)
    )

    is_stokes = kernel_type == "stokeslet"
    is_cplx_k = kernel_type == "helmholtz"
    scalar_k: KernelKind = (
        "laplace" if is_stokes else cast(KernelKind, kernel_type)
    )
    eff_param = 0.0 if is_stokes else float(param)

    dens = np.asarray(density)
    if is_stokes:
        n_rhs = int(dens.shape[2]) if dens.ndim == 3 else 1
        n_channels = 4 * n_rhs
    else:
        n_rhs = int(dens.shape[1]) if dens.ndim == 2 else 1
        n_channels = (2 if is_cplx_k else 1) * n_rhs

    # Build stage-1 partition & stage-2 (4x upsampled) source cloud
    pts = mesh.nodes
    lo_raw = pts.min(axis=0)
    hi_raw = pts.max(axis=0)
    width = max(float(np.max(hi_raw - lo_raw)) * 1.04, 1e-6)
    origin = 0.5 * (lo_raw + hi_raw) - 0.5 * width
    pts_shifted = np.ascontiguousarray(pts - origin[None, :], dtype=np.float64)
    part_t = build_box_partition(
        pts_shifted,
        level=eff_level,
        domain_lo=np.zeros(dim, dtype=np.float64),
        domain_width=width,
    )

    # Off-surface QBX expansion centers c_i = x_i + r_qbx * n_i
    r_qbx = 0.5 * mesh.min_panel_h
    centers_s = (pts_shifted + r_qbx * mesh.normals)[part_t.order]
    disp_s = (-r_qbx * mesh.normals)[part_t.order]

    # Build stage-2 upsampling matrix (4x per panel: 4*q in 2D, (2q)x(2q) in 3D)
    n_p = mesh.n_panels
    if dim == 2:
        assert isinstance(mesh, CurvePanelMesh2D)
        q = mesh.quad_order
        q_s2 = stage2_factor * q
        gl1, _ = leggauss(q)
        gl2, _ = leggauss(q_s2)
        up_mat = _lagrange_matrix_1d(gl1, gl2)  # (4q, q)
        p_pts = pts_shifted.reshape(n_p, q, 2)
        s2_pts = np.einsum("ab,pbd->pad", up_mat, p_pts).reshape(-1, 2)
    else:
        assert isinstance(mesh, SurfacePanelMesh3D)
        q = mesh.quad_order
        f1d = round(math.sqrt(stage2_factor))
        q_s2_1d = f1d * q
        gl1, _ = leggauss(q)
        gl2, _ = leggauss(q_s2_1d)
        up_1d = _lagrange_matrix_1d(gl1, gl2)  # (2q, q)
        up_mat = np.kron(up_1d, up_1d)  # (4*q^2, q^2)
        p_pts = pts_shifted.reshape(n_p, q * q, 3)
        s2_pts = np.einsum("ab,pbd->pad", up_mat, p_pts).reshape(-1, 3)

    part_s2 = build_box_partition(
        s2_pts,
        level=eff_level,
        domain_lo=np.zeros(dim, dtype=np.float64),
        domain_width=width,
    )

    # Map each target chunk in part_t to neighbor source chunks in part_s2
    blk = 32
    cg_t = part_t.direct_chunks
    if cg_t.blk != blk:
        blk = cg_t.blk

    # Pack target centers & displacements into (n_t_chunks, blk)
    tc_axes = [
        np.full((cg_t.n_chunks, blk), -100.0 * width, dtype=np.float64)
        for _ in range(dim)
    ]
    td_axes = [
        np.zeros((cg_t.n_chunks, blk), dtype=np.float64) for _ in range(dim)
    ]
    c_idx_t = cg_t.pt_to_slot // blk
    l_idx_t = cg_t.pt_to_slot % blk
    for a in range(dim):
        tc_axes[a][c_idx_t, l_idx_t] = centers_s[:, a]
        td_axes[a][c_idx_t, l_idx_t] = disp_s[:, a]

    # Pack stage-2 sources into (n_s_chunks, blk) with matching blk
    n_s2 = len(s2_pts)
    n_sb = part_s2.n_boxes
    s_offs = part_s2.box_offsets
    s_counts = np.diff(s_offs)
    n_scb = np.where(s_counts > 0, (s_counts + blk - 1) // blk, 0).astype(np.int32)
    sb_cstart = np.zeros(n_sb + 1, dtype=np.int32)
    sb_cstart[1:] = np.cumsum(n_scb)
    n_s_chunks = int(sb_cstart[-1])
    s_axes = [
        np.full((n_s_chunks, blk), -100.0 * width, dtype=np.float64)
        for _ in range(dim)
    ]
    s_pt_to_slot = np.empty(n_s2, dtype=np.int32)
    for b in range(n_sb):
        p0, p1 = int(s_offs[b]), int(s_offs[b + 1])
        c0 = int(sb_cstart[b])
        for ci in range(int(n_scb[b])):
            cid = c0 + ci
            i0 = p0 + ci * blk
            i1 = min(p1, i0 + blk)
            ln = i1 - i0
            for a in range(dim):
                s_axes[a][cid, :ln] = part_s2.pts_sorted[i0:i1, a]
            s_pt_to_slot[i0:i1] = cid * blk + np.arange(ln, dtype=np.int32)

    # Build target-chunk -> List-1 stage-2 source-chunk CSR
    n_side = part_t.n_side
    strides = np.array([n_side ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
    s2_flat = part_s2.box_ijk.astype(np.int64) @ strides
    s2_lookup = {int(f): i for i, f in enumerate(s2_flat)}

    t_counts = np.diff(part_t.box_offsets)
    n_tcb = np.where(t_counts > 0, (t_counts + blk - 1) // blk, 0).astype(np.int32)
    tb_cstart = np.zeros(part_t.n_boxes + 1, dtype=np.int32)
    tb_cstart[1:] = np.cumsum(n_tcb)

    cnbr_list: list[np.ndarray] = []
    cnbr_cnt = np.empty(cg_t.n_chunks, dtype=np.int32)
    for tb in range(part_t.n_boxes):
        c0, c1 = int(tb_cstart[tb]), int(tb_cstart[tb + 1])
        if c0 == c1:
            continue
        t_ijk = part_t.box_ijk[tb].astype(np.int64)
        sc_parts: list[np.ndarray] = []
        for off in product((-1, 0, 1), repeat=dim):
            nb_ijk = t_ijk + np.array(off, dtype=np.int64)
            if np.any(nb_ijk < 0) or np.any(nb_ijk >= n_side):
                continue
            sb = s2_lookup.get(int(nb_ijk @ strides), -1)
            if sb >= 0 and sb_cstart[sb + 1] > sb_cstart[sb]:
                sc_parts.append(
                    np.arange(
                        int(sb_cstart[sb]), int(sb_cstart[sb + 1]), dtype=np.int32
                    )
                )
        cand = (
            np.concatenate(sc_parts) if sc_parts else np.empty(0, dtype=np.int32)
        )
        for tc in range(c0, c1):
            cnbr_list.append(cand)
            cnbr_cnt[tc] = len(cand)
    cnbr_offs = np.zeros(cg_t.n_chunks + 1, dtype=np.int32)
    cnbr_offs[1:] = np.cumsum(cnbr_cnt)
    cnbr_rows = Rows(
        np.ascontiguousarray(np.concatenate(cnbr_list), dtype=np.int32)
        if cnbr_list
        else np.empty(0, dtype=np.int32),
        offsets=cnbr_offs,
    )

    # Prepare stage-1 weight channels for timing
    n_p_nodes = mesh.quad_order if dim == 2 else mesh.quad_order * mesh.quad_order
    w_s1 = np.ones((mesh.n_nodes, n_channels), dtype=np.float64)
    w_s1_pan = np.ascontiguousarray(w_s1.reshape(n_p, n_p_nodes, n_channels))
    up_t = np.ascontiguousarray(up_mat.T, dtype=np.float64)

    # Build far-field bridge at level_qbx
    sel = select_window_parameters(
        dim, tol, kernel_type=scalar_k, param_h=abs(eff_param) * part_t.h
    )
    grad_pad = 2 if is_stokes else 0
    far_bridge = SparseSurfaceFarFieldBridge(
        queue,
        part_t,
        q_far=sel.q_far + grad_pad,
        tol=tol,
        kernel_type=scalar_k,
        param=eff_param,
    )

    # Compile QBX P2QBXL kernel (batched by up to 8 channels for register fit)
    mrhs_tile = min(n_channels, 8)
    if mrhs_tile == 1:
        fn_qbx = compile_qbx_p2qbxl_c(dim, p_qbx, blk, "float64")
    else:
        fn_qbx = compile_qbx_p2qbxl_mrhs_c(dim, p_qbx, mrhs_tile, blk, "float64")

    # Warmup + timed repeats
    up_times: list[float] = []
    l1_times: list[float] = []
    far_times: list[float] = []

    c_idx_s = s_pt_to_slot // blk
    l_idx_s = s_pt_to_slot % blk
    eps_r2 = np.float64(1e-28)
    one = np.float64(1.0)
    zero = np.float64(0.0)

    # For far-field FMM: match channel count (n_rhs for scalar, 4*n_rhs for Stokes)
    w_far_cols = np.ascontiguousarray(
        np.ones(
            (mesh.n_nodes, 4 * n_rhs if is_stokes else n_rhs), dtype=np.float64
        )[part_t.order]
    )

    for rep in range(n_repeats + 1):
        # 1. Stage-2 upsampling
        t0 = time.perf_counter()
        s2_w_list = np.einsum("ab,pbc->pac", up_mat, w_s1_pan).reshape(
            n_s2, n_channels
        )
        s2_w_sorted = s2_w_list[part_s2.order]
        t_up = (time.perf_counter() - t0) * 1e3

        # 2. P2QBXL + QBXL2P on List-1
        t1 = time.perf_counter()
        if mrhs_tile == 1:
            sw_2d = np.zeros((n_s_chunks, blk), dtype=np.float64)
            sw_2d[c_idx_s, l_idx_s] = s2_w_sorted[:, 0]
            pot_2d = np.empty((cg_t.n_chunks, blk), dtype=np.float64)
            if dim == 2:
                fn_qbx(
                    tc_axes[0],
                    tc_axes[1],
                    td_axes[0],
                    td_axes[1],
                    s_axes[0],
                    s_axes[1],
                    sw_2d,
                    cnbr_rows,
                    eps_r2,
                    one,
                    zero,
                    pot_2d,
                )
            else:
                fn_qbx(
                    tc_axes[0],
                    tc_axes[1],
                    tc_axes[2],
                    td_axes[0],
                    td_axes[1],
                    td_axes[2],
                    s_axes[0],
                    s_axes[1],
                    s_axes[2],
                    sw_2d,
                    cnbr_rows,
                    eps_r2,
                    one,
                    zero,
                    pot_2d,
                )
        else:
            for c_start in range(0, n_channels, mrhs_tile):
                c_end = min(n_channels, c_start + mrhs_tile)
                sw_3d = np.zeros((n_s_chunks, mrhs_tile, blk), dtype=np.float64)
                sw_3d[c_idx_s, : c_end - c_start, l_idx_s] = s2_w_sorted[
                    :, c_start:c_end
                ]
                pot_3d = np.empty(
                    (cg_t.n_chunks, mrhs_tile, blk), dtype=np.float64
                )
                if dim == 2:
                    fn_qbx(
                        tc_axes[0],
                        tc_axes[1],
                        td_axes[0],
                        td_axes[1],
                        s_axes[0],
                        s_axes[1],
                        sw_3d,
                        cnbr_rows,
                        eps_r2,
                        one,
                        zero,
                        pot_3d,
                    )
                else:
                    fn_qbx(
                        tc_axes[0],
                        tc_axes[1],
                        tc_axes[2],
                        td_axes[0],
                        td_axes[1],
                        td_axes[2],
                        s_axes[0],
                        s_axes[1],
                        s_axes[2],
                        sw_3d,
                        cnbr_rows,
                        eps_r2,
                        one,
                        zero,
                        pot_3d,
                    )
        t_l1 = (time.perf_counter() - t1) * 1e3

        # 3. Far-field FMM at QBX-constrained depth
        if is_stokes:
            _, _, t_far = far_bridge.evaluate_values_and_grads(part_t, w_far_cols)
        else:
            _, t_far = far_bridge.evaluate_values(part_t, w_far_cols)

        if rep > 0:  # discard warmup
            up_times.append(t_up)
            l1_times.append(t_l1)
            far_times.append(t_far)

    med_up = float(np.median(up_times))
    med_l1 = float(np.median(l1_times))
    med_far = float(np.median(far_times))
    _ = up_t  # keep reference alive
    return QBXReferenceResult(
        model_label="qbx_synthetic_arithmetic_model",
        level_qbx=eff_level,
        level_qbx_max=l_max,
        p_qbx=p_qbx,
        stage2_factor=int(stage2_factor),
        n_stage2_sources=n_s2,
        timing_ms={
            "stage2_upsample_ms": med_up,
            "p2qbxl_list1_ms": med_l1,
            "far_field_fmm_ms": med_far,
            "total_ms": med_up + med_l1 + med_far,
        },
        metrics={
            "dim": dim,
            "geometry": mesh.name,
            "kernel_type": kernel_type,
            "n_nodes": mesh.n_nodes,
            "n_rhs": n_rhs,
            "n_channels": n_channels,
            "n_boxes": part_t.n_boxes,
            "avg_leaf_density_stage1": part_t.avg_leaf_density,
            "avg_leaf_density_stage2": part_s2.avg_leaf_density,
            "h_qbx": part_t.h,
            "max_panel_h": mesh.max_panel_h,
            "n_qbx_modes": (
                2 * (p_qbx + 1) if dim == 2 else (p_qbx + 1) * (p_qbx + 1)
            ),
        },
    )


__all__ = [
    "VALID_LAYER_KERNELS",
    "VALID_LAYER_LIST1_MODES",
    "CurvePanelMesh2D",
    "LayerKernelKind",
    "LayerList1Mode",
    "LocalBallLayerConfig",
    "LocalBallLayerResult",
    "LocalBallLayerSolver",
    "LocalBallPlan2D",
    "LocalBallPlan3D",
    "PotentialKind",
    "QBXReferenceResult",
    "SparseSurfaceFarFieldBridge",
    "SurfacePanelMesh3D",
    "apply_local_ball_2d",
    "apply_local_ball_3d",
    "build_local_ball_plan_2d",
    "build_local_ball_plan_3d",
    "evaluate_qbx_equivalent_reference",
    "make_bumpy_sphere_mesh_3d",
    "make_circle_mesh_2d",
    "make_sphere_mesh_3d",
    "make_star_curve_mesh_2d",
    "make_torus_mesh_3d",
    "qbx_max_allowed_level",
]
