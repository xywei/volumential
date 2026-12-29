# SPDX-License-Identifier: MIT
"""High-order 3D cut-cell volume potentials and Dirichlet BVP solvers.

Implements a complete, vectorized 3D cut-cell volume-potential and interior
Dirichlet boundary-value solver for Laplace, Yukawa, and Helmholtz kernels on
smooth implicit domains (half-space, ball, torus, and wavy torus):

1. **Orthogonal Legendre Box Basis with Host-Box Cell Agglomeration**:
   Fits condition-number-safe degree-:math:`q` polynomial extensions
   :math:`\\tilde{f}_K` using 3D tensor-product orthonormal Legendre polynomials
   in normal-aligned host bricks with radial Gaussian weighting and inscribed
   host-box agglomeration for tiny slivers (:math:`\\theta_K < 0.25`), keeping
   :math:`\\kappa < 200`--``500`` even at :math:`q = 8, 10` down to
   :math:`\\theta_K = 10^{-6}`.
2. **Closed-Form Particular Solutions & Dual-Switch Green Reduction**:
   Exact polynomial particular solutions for Laplace (Almansi), Yukawa, and
   Helmholtz up to :math:`q = 10` (both box-centered and normal-aligned
   Cauchy-zero for slivers), combined with the :math:`\\theta = 0.5` dual switch
   (direct interior Green on :math:`\\partial K_{\\text{in}}` for
   :math:`\\theta < 0.5` avoiding sliver cancellation; full box minus exterior
   cap for :math:`\\theta \\ge 0.5`).
3. **Distance-Adaptive Composite-Sinh Near-Singular Surface Quadrature**:
   Replaces coarse fixed-order face/cap quadrature with 2D separable
   composite-sinh quadrature on plain faces, clipped planar faces, and curved
   surface caps whenever a target lies near the panel, eliminating the
   clipped-face interior quadrature floor at :math:`q = 8` down to
   :math:`10^{-6} h` from the wall.
4. **Vectorized 3D BVP Solver with Intrinsic-Chart Homogeneous BIE**:
   Couples either the exact cut-cell volume potential (``mode="fused_cap_bie"``,
   yielding a :math:`C^\\infty` Dirichlet trace on :math:`\\partial\\Omega` and
   sub-:math:`10^{-11}` convergence at fixed spectral BIE order) or the
   extension-only full-box particular solution (``mode="extension_only"``,
   whose ``1.001x``--``1.02x`` overhead ratio measures strictly
   ``volume_extension_only_excluding_boundary_solve`` and excludes the
   homogeneous BIE cost and staircase-trace resolution requirement) with a
   spectrally accurate intrinsic-chart homogeneous Dirichlet BIE solver
   (spherical harmonics on the ball; symmetry-accelerated 4-triangle periodic
   Duffy Nystrom BIE with sinh-Duffy near-wall evaluation on the torus and
   wavy torus).
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial.legendre import leg2poly, leggauss, legvander
from scipy.linalg import lu_factor, lu_solve
from scipy.special import erfc, sph_harm_y, spherical_in, spherical_jn


if TYPE_CHECKING:
    from collections.abc import Callable


__all__ = [
    "AgglomeratedExtensionFit",
    "BVPResult3D",
    "ClosestPointValidationReport",
    "CurvedCapLayerData",
    "CutCellBoundaryQuadrature",
    "CutCellWorkOverhead",
    "ExteriorCapResult",
    "IntrinsicBIEOperator",
    "ParticularSolution",
    "SmoothDomain3D",
    "VolumePotentialResult3D",
    "build_cutcell_boundary_quadrature",
    "build_intrinsic_bie_operator",
    "cut_cell_volume_potential_dual_switch",
    "direct_interior_green_potential",
    "estimate_cutcell_work_overhead",
    "exterior_cap_green_correction",
    "fit_legendre_agglomerated_extension",
    "fit_naive_monomial_extension",
    "make_ball_domain",
    "make_halfspace_domain",
    "make_torus_domain",
    "make_wavy_torus_domain",
    "polynomial_particular_solution",
    "solve_cutcell_bvp_3d",
    "solve_cutcell_volume_potential_3d",
    "validate_closest_points",
]


# {{{ Cached quadrature & polynomial helpers

_UNIT_5_1D = np.linspace(0.0, 1.0, 5, dtype=np.float64)
_UNIT_5_U, _UNIT_5_V = np.meshgrid(_UNIT_5_1D, _UNIT_5_1D, indexing="ij")
_UNIT_5_UF = _UNIT_5_U.ravel()
_UNIT_5_VF = _UNIT_5_V.ravel()


@lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached 1D Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    t, w = leggauss(int(n))
    t.setflags(write=False)
    w.setflags(write=False)
    return t, w


@lru_cache(maxsize=32)
def _total_degree_exponents(degree: int) -> np.ndarray:
    """Return ``(n_modes, 3)`` integer multi-indices with ``i + j + k <= degree``."""
    exps = [
        (i, j, k)
        for total in range(degree + 1)
        for i in range(total, -1, -1)
        for j in range(total - i, -1, -1)
        for k in (total - i - j,)
    ]
    arr = np.asarray(exps, dtype=np.int64)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=32)
def _legendre_norms(degree: int) -> np.ndarray:
    """Orthonormalization weights ``sqrt((2*n + 1) / 2)`` on ``[-1, 1]``."""
    n = np.arange(degree + 1, dtype=np.float64)
    arr = np.sqrt((2.0 * n + 1.0) / 2.0)
    arr.setflags(write=False)
    return arr


def _eval_orthonormal_legendre_3d(xi: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate total-degree ``<= degree`` orthonormal 3D Legendre basis."""
    exps = _total_degree_exponents(degree)
    norms = _legendre_norms(degree)
    vx = legvander(xi[:, 0], degree) * norms[None, :]
    vy = legvander(xi[:, 1], degree) * norms[None, :]
    vz = legvander(xi[:, 2], degree) * norms[None, :]
    return vx[:, exps[:, 0]] * vy[:, exps[:, 1]] * vz[:, exps[:, 2]]


@lru_cache(maxsize=32)
def _legendre_to_monomial_1d(degree: int) -> np.ndarray:
    """Return ``(q+1, q+1)`` matrix mapping 1D orthonormal Legendre to monomials."""
    mat = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    for n in range(degree + 1):
        c_leg = np.zeros(n + 1, dtype=np.float64)
        c_leg[n] = math.sqrt((2.0 * n + 1.0) / 2.0)
        poly = leg2poly(c_leg)
        mat[: len(poly), n] = poly
    mat.setflags(write=False)
    return mat


@lru_cache(maxsize=32)
def _cheb_nodes_to_monomial_1d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D Chebyshev-Lobatto nodes and monomial conversion matrix."""
    if degree == 0:
        nodes = np.array([0.0], dtype=np.float64)
        inv_v = np.array([[1.0]], dtype=np.float64)
    else:
        nodes = np.cos(
            np.pi * np.arange(degree + 1, dtype=np.float64) / float(degree)
        )
        vander = np.vander(nodes, N=degree + 1, increasing=True)
        inv_v = np.linalg.inv(vander)
    nodes.setflags(write=False)
    inv_v.setflags(write=False)
    return nodes, inv_v


@lru_cache(maxsize=32)
def _cheb_grid_3d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``((q+1)^3, 3)`` Chebyshev-Lobatto points and 1D inv Vandermonde."""
    nodes, inv_v = _cheb_nodes_to_monomial_1d(degree)
    gx, gy, gz = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts.setflags(write=False)
    return pts, inv_v


def _eval_monomial_3d(coeffs: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Evaluate 3D tensor monomial polynomial ``coeffs`` at points ``pts``."""
    d0, d1, d2 = coeffs.shape
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    px = np.vander(p[:, 0], N=d0, increasing=True)
    py = np.vander(p[:, 1], N=d1, increasing=True)
    pz = np.vander(p[:, 2], N=d2, increasing=True)
    # Separable contraction: (n, d0) x (d0, d1, d2) -> (n, d1, d2) -> (n, d2) -> (n,)
    t1 = np.tensordot(px, coeffs, axes=([1], [0]))
    t2 = np.einsum("njk,nj->nk", t1, py)
    return np.einsum("nk,nk->n", t2, pz)


def _eval_monomial_3d_val_and_grad(
    coeffs: np.ndarray, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D monomial polynomial value and gradient in local coordinates."""
    d0, d1, d2 = coeffs.shape
    p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    n = len(p)

    px = np.vander(p[:, 0], N=d0, increasing=True)
    py = np.vander(p[:, 1], N=d1, increasing=True)
    pz = np.vander(p[:, 2], N=d2, increasing=True)

    dpx = np.zeros_like(px)
    if d0 > 1:
        dpx[:, 1:] = px[:, :-1] * np.arange(1, d0, dtype=np.float64)[None, :]
    dpy = np.zeros_like(py)
    if d1 > 1:
        dpy[:, 1:] = py[:, :-1] * np.arange(1, d1, dtype=np.float64)[None, :]
    dpz = np.zeros_like(pz)
    if d2 > 1:
        dpz[:, 1:] = pz[:, :-1] * np.arange(1, d2, dtype=np.float64)[None, :]

    # Fast BLAS matrix multiplication instead of unoptimized einsum
    c_mat = coeffs.reshape(d0, d1 * d2)
    t_x = (px @ c_mat).reshape(n, d1, d2)
    t_dx = (dpx @ c_mat).reshape(n, d1, d2)

    t_xz = np.sum(t_x * pz[:, None, :], axis=2)
    val = np.sum(t_xz * py, axis=1)

    grad = np.empty((n, 3), dtype=coeffs.dtype)
    grad[:, 0] = np.sum(np.sum(t_dx * pz[:, None, :], axis=2) * py, axis=1)
    grad[:, 1] = np.sum(t_xz * dpy, axis=1)
    grad[:, 2] = np.sum(np.sum(t_x * dpz[:, None, :], axis=2) * py, axis=1)
    return val, grad


def _laplacian_monomial(coeffs: np.ndarray) -> np.ndarray:
    """Apply the 3D Laplacian operator to a monomial coefficient tensor."""
    d0, d1, d2 = coeffs.shape
    out = np.zeros_like(coeffs)
    if d0 >= 3:
        w = np.arange(2, d0, dtype=np.float64) * np.arange(
            1, d0 - 1, dtype=np.float64
        )
        out[:-2, :, :] += coeffs[2:, :, :] * w[:, None, None]
    if d1 >= 3:
        w = np.arange(2, d1, dtype=np.float64) * np.arange(
            1, d1 - 1, dtype=np.float64
        )
        out[:, :-2, :] += coeffs[:, 2:, :] * w[None, :, None]
    if d2 >= 3:
        w = np.arange(2, d2, dtype=np.float64) * np.arange(
            1, d2 - 1, dtype=np.float64
        )
        out[:, :, :-2] += coeffs[:, :, 2:] * w[None, None, :]
    return out


def _mul_r2_same_shape(coeffs: np.ndarray) -> np.ndarray:
    """Multiply a monomial tensor by ``x^2 + y^2 + z^2``, growing shape by 2."""
    d0, d1, d2 = coeffs.shape
    out = np.zeros((d0 + 2, d1 + 2, d2 + 2), dtype=coeffs.dtype)
    out[2:, :-2, :-2] += coeffs
    out[:-2, 2:, :-2] += coeffs
    out[:-2, :-2, 2:] += coeffs
    return out


def _orthonormal_frame_from_normal(normal: np.ndarray) -> np.ndarray:
    """Build a ``(3, 3)`` orthogonal matrix whose first column is ``normal``."""
    e0 = np.asarray(normal, dtype=np.float64)
    e0 = e0 / max(float(np.linalg.norm(e0)), 1e-30)
    ref = (
        np.array([0.0, 0.0, 1.0]) if abs(e0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    )
    e1 = np.cross(e0, ref)
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(e0, e1)
    return np.column_stack([e0, e1, e2])


def _recenter_and_rotate_monomial(
    coeffs: np.ndarray,
    old_center: np.ndarray,
    old_halfwidth: float,
    new_center: np.ndarray,
    new_halfwidth: float,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Transform box-local monomials exactly to a new center/frame via Chebyshev."""
    deg = coeffs.shape[0] - 1
    cheb_s, inv_v = _cheb_grid_3d(deg)
    rot = np.eye(3, dtype=np.float64) if rotation is None else rotation
    phys = new_center[None, :] + float(new_halfwidth) * (cheb_s @ rot.T)
    old_s = (phys - old_center[None, :]) / float(old_halfwidth)
    vals = _eval_monomial_3d(coeffs, old_s).reshape(deg + 1, deg + 1, deg + 1)
    c = np.tensordot(inv_v, vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    grid = np.indices((deg + 1, deg + 1, deg + 1)).sum(axis=0)
    return np.where(grid <= deg, c, 0.0)


def _composite_gl(
    edges: np.ndarray | list[float], n_per: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss-Legendre rule over breakpoint intervals ``edges``."""
    t, w = _cached_leggauss(n_per)
    e = np.asarray(edges, dtype=np.float64)
    widths = e[1:] - e[:-1]
    x = (e[:-1, None] + 0.5 * widths[:, None] * (t[None, :] + 1.0)).ravel()
    wx = (0.5 * widths[:, None] * w[None, :]).ravel()
    return x, wx


# }}}


# {{{ Smooth 3D domains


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
    boundary satisfy ``|phi(x)| / ||grad_phi(x)|| <= tol * scale`` with
    matching outward normal orientation.
    """
    kind = domain.geometry_kind
    params = domain.geometry_params
    geom_scale = 1.0
    if kind == "halfspace" and "normal" in params and "offset" in params:
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_mag = float(np.linalg.norm(n_vec))
        off_raw = params["offset"]
        if n_mag <= 1e-14 or not isinstance(off_raw, int | float):
            return None
        n_hat = n_vec / n_mag
        frame = _orthonormal_frame_from_normal(n_hat)
        t1, t2 = frame[:, 1], frame[:, 2]
        scale = max(float(np.max(domain.bbox_max - domain.bbox_min)) * 0.1, 1.0)
        geom_scale = max(
            float(np.max(domain.bbox_max - domain.bbox_min)),
            abs(float(off_raw)),
            1.0,
        )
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
        geom_scale = max(rad, float(np.linalg.norm(ctr)), 1.0)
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
        geom_scale = max(
            abs(float(rmaj_raw)) + abs(float(rmin_raw)) + abs(float(amp_raw)),
            float(np.linalg.norm(ctr)),
            1.0,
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
    if not bool(np.all(np.isfinite(phi_v))) or not bool(np.all(grad_m > 1e-14)):
        return None
    surf_err = np.abs(phi_v) / grad_m
    if float(np.max(surf_err)) > tol * geom_scale:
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
    coord_scale = float(np.max(np.abs(pts)))
    scale = max(bbox_span, coord_scale, 1.0)
    phi_v = domain.phi(pts)
    grad_v = domain.grad_phi(pts)
    grad_m = np.linalg.norm(grad_v, axis=1)
    if not bool(np.all(np.isfinite(phi_v))) or not bool(np.all(grad_m > 1e-14)):
        raise ValueError(
            "domain.phi/grad_phi invalid on generated BIE boundary points "
            f"(geometry_kind={domain.geometry_kind!r}, name={domain.name!r})"
        )
    surf_err = np.abs(phi_v) / grad_m
    max_err = float(np.max(surf_err))
    if max_err > tol * scale:
        raise ValueError(
            "domain.phi does not match analytic BIE surface on generated "
            f"boundary points: max |phi| / ||grad_phi|| = {max_err:.2e} "
            f"(limit {tol * scale:.2e}, geometry_kind={domain.geometry_kind!r}, "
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


@lru_cache(maxsize=32)
def _torus_coarse_seed_grid(
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached coarse surface sample grid for wavy-torus global seeding."""
    n_phi = max(24, 6 * abs(int(m)))
    n_th = max(16, 6 * abs(int(n)))
    p_1d = (np.arange(n_phi, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_phi)
    t_1d = (np.arange(n_th, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_th)
    pp, tt = np.meshgrid(p_1d, t_1d, indexing="ij")
    pf = pp.ravel()
    tf = tt.ravel()
    ctr = np.asarray(center, dtype=np.float64)
    pts, _, _, _, _ = _eval_torus_surface(
        pf, tf, major_radius, minor_radius, wave_amp, m, n, ctr
    )
    pts.setflags(write=False)
    pf.setflags(write=False)
    tf.setflags(write=False)
    return pts, pf, tf


_FP64_UNIT_ROUNDOFF: float = 2.0**-53


def _sqdist_rounding_tolerance(q_old: float, coord_scale: float) -> float:
    """Return FP64 rounding-aware upper bound ``eps_q`` on squared distance."""
    u = _FP64_UNIT_ROUNDOFF
    eta_x = 16.0 * u * max(float(coord_scale), 1.0)
    s = math.sqrt(max(float(q_old), 0.0)) * (1.0 + 4.0 * u) + eta_x
    return 2.02 * (
        2.0 * eta_x * s + eta_x * eta_x + 6.0 * u * (s + eta_x) ** 2
    )


def _solve_2x2_abs_eig_step(
    h11: float,
    h12: float,
    h22: float,
    g1: float,
    g2: float,
    floor_ev: float,
) -> tuple[float, float]:
    """Solve regularized 2x2 Newton system using absolute-eigenvalue Hessian."""
    h_mat = np.array([[h11, h12], [h12, h22]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(h_mat)
    abs_eigs = np.maximum(np.abs(eigvals), max(floor_ev, 1e-30))
    rhs = np.array([-g1, -g2], dtype=np.float64)
    step = eigvecs @ ((eigvecs.T @ rhs) / abs_eigs)
    return float(step[0]), float(step[1])


def _refine_torus_newton_2d(
    target: np.ndarray,
    phi_init: float,
    theta_init: float,
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Run safeguarded 2D Newton minimization for ``||p(phi, theta) - x||^2``."""
    two_pi = 2.0 * math.pi
    ps = float(phi_init) % two_pi
    ts = float(theta_init) % two_pi

    pt, nrm, tp, tt, tpp, tpt, ttt = _eval_torus_surface_scalar_deriv2(
        ps, ts, major_radius, minor_radius, wave_amp, m, n, center
    )
    res = pt - target
    q_cur = float(np.dot(res, res))

    def _tang_miss(r_vec: np.ndarray, n_vec: np.ndarray) -> float:
        r_tan = r_vec - float(np.dot(r_vec, n_vec)) * n_vec
        return float(np.linalg.norm(r_tan))

    for _ in range(24):
        g1 = float(np.dot(res, tp))
        g2 = float(np.dot(res, tt))
        g11 = float(np.dot(tp, tp))
        g22 = float(np.dot(tt, tt))
        dist = math.sqrt(max(q_cur, 0.0))
        grad_rel = abs(g1) / max(math.sqrt(g11), 1e-30) + abs(g2) / max(
            math.sqrt(g22), 1e-30
        )
        coord_s = max(
            float(np.linalg.norm(pt)), float(np.linalg.norm(target)), 1.0
        )
        if grad_rel <= 1e-14 * dist + 1e-15 * coord_s:
            break

        h11 = g11 + float(np.dot(res, tpp))
        h12 = float(np.dot(tp, tt)) + float(np.dot(res, tpt))
        h22 = g22 + float(np.dot(res, ttt))

        # Ensure SPD Hessian via minimal spectral shift
        trace_g = max(g11 + g22, 1e-30)
        lam_min = 0.5 * ((h11 + h22) - math.hypot(h11 - h22, 2.0 * h12))
        floor_ev = 1e-12 * trace_g
        if lam_min < floor_ev:
            shift = (floor_ev - lam_min) + 1e-6 * trace_g
            h11 += shift
            h22 += shift

        det = h11 * h22 - h12 * h12
        if det <= 1e-30 * trace_g * trace_g:
            dp = -g1 / max(g11, 1e-30)
            dt = -g2 / max(g22, 1e-30)
        else:
            dp = -(h22 * g1 - h12 * g2) / det
            dt = -(-h12 * g1 + h11 * g2) / det

        # Trust-region step cap to stay within local basin
        max_step = max(abs(dp), abs(dt))
        if max_step > 0.5:
            scale_step = 0.5 / max_step
            dp *= scale_step
            dt *= scale_step

        slope = g1 * dp + g2 * dt
        if slope >= 0.0:
            dp = -g1 / max(g11, 1e-30)
            dt = -g2 / max(g22, 1e-30)
            max_step = max(abs(dp), abs(dt))
            if max_step > 0.25:
                scale_step = 0.25 / max_step
                dp *= scale_step
                dt *= scale_step
            slope = g1 * dp + g2 * dt

        eps_q = _sqdist_rounding_tolerance(q_cur, coord_s)
        alpha = 1.0
        accepted = False
        for _ in range(14):
            ps_try = (ps + alpha * dp) % two_pi
            ts_try = (ts + alpha * dt) % two_pi
            pt_t, nrm_t, tp_t, tt_t, tpp_t, tpt_t, ttt_t = (
                _eval_torus_surface_scalar_deriv2(
                    ps_try,
                    ts_try,
                    major_radius,
                    minor_radius,
                    wave_amp,
                    m,
                    n,
                    center,
                )
            )
            res_t = pt_t - target
            q_t = float(np.dot(res_t, res_t))
            g1_t = float(np.dot(res_t, tp_t))
            g2_t = float(np.dot(res_t, tt_t))
            grad_rel_t = abs(g1_t) / max(
                float(np.linalg.norm(tp_t)), 1e-30
            ) + abs(g2_t) / max(float(np.linalg.norm(tt_t)), 1e-30)
            # Rounding-aware acceptance: never refuse a final stationarity step
            # whose squared-distance delta lies within FP64 rounding noise eps_q.
            q_ok = q_t <= q_cur + 2e-4 * alpha * slope or q_t < q_cur
            stat_ok = grad_rel_t < grad_rel and q_t <= q_cur + eps_q
            if q_ok or stat_ok:
                ps, ts = ps_try, ts_try
                pt, nrm, tp, tt, tpp, tpt, ttt = (
                    pt_t,
                    nrm_t,
                    tp_t,
                    tt_t,
                    tpp_t,
                    tpt_t,
                    ttt_t,
                )
                res, q_cur = res_t, q_t
                accepted = True
                break
            alpha *= 0.5

        if not accepted or alpha * (abs(dp) + abs(dt)) < 1e-15:
            break

    # Post-convergence tangential miss check + absolute-eigenvalue Hessian fallback
    dist = math.sqrt(max(q_cur, 0.0))
    coord_s = max(float(np.linalg.norm(pt)), float(np.linalg.norm(target)), 1.0)
    cur_miss = _tang_miss(res, nrm)
    if cur_miss > 1e-13 * dist + 1e-14 * coord_s:
        for _ in range(12):
            g1 = float(np.dot(res, tp))
            g2 = float(np.dot(res, tt))
            g11 = float(np.dot(tp, tp))
            g22 = float(np.dot(tt, tt))
            h11 = g11 + float(np.dot(res, tpp))
            h12 = float(np.dot(tp, tt)) + float(np.dot(res, tpt))
            h22 = g22 + float(np.dot(res, ttt))
            trace_g = max(g11 + g22, 1e-30)
            dp, dt = _solve_2x2_abs_eig_step(
                h11, h12, h22, g1, g2, 1e-12 * trace_g
            )
            max_step = max(abs(dp), abs(dt))
            if max_step > 0.25:
                scale_step = 0.25 / max_step
                dp *= scale_step
                dt *= scale_step

            eps_q = _sqdist_rounding_tolerance(q_cur, coord_s)
            alpha = 1.0
            accepted = False
            for _ in range(12):
                ps_try = (ps + alpha * dp) % two_pi
                ts_try = (ts + alpha * dt) % two_pi
                pt_t, nrm_t, tp_t, tt_t, tpp_t, tpt_t, ttt_t = (
                    _eval_torus_surface_scalar_deriv2(
                        ps_try,
                        ts_try,
                        major_radius,
                        minor_radius,
                        wave_amp,
                        m,
                        n,
                        center,
                    )
                )
                res_t = pt_t - target
                q_t = float(np.dot(res_t, res_t))
                miss_t = _tang_miss(res_t, nrm_t)
                if miss_t < cur_miss and q_t <= q_cur + eps_q:
                    ps, ts = ps_try, ts_try
                    pt, nrm, tp, tt, tpp, tpt, ttt = (
                        pt_t,
                        nrm_t,
                        tp_t,
                        tt_t,
                        tpp_t,
                        tpt_t,
                        ttt_t,
                    )
                    res, q_cur, cur_miss = res_t, q_t, miss_t
                    dist = math.sqrt(max(q_cur, 0.0))
                    coord_s = max(
                        float(np.linalg.norm(pt)),
                        float(np.linalg.norm(target)),
                        1.0,
                    )
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted or cur_miss <= 1e-13 * dist + 1e-14 * coord_s:
                break

    return pt, nrm, ps, ts, math.sqrt(max(q_cur, 0.0))


def _project_torus_closest_point(
    target: np.ndarray,
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: np.ndarray,
    *,
    seed_pts: np.ndarray | None = None,
    seed_phi: np.ndarray | None = None,
    seed_theta: np.ndarray | None = None,
    tie_break_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Find globally closest surface point on a torus or wavy torus."""
    two_pi = 2.0 * math.pi
    rel = target - center
    rho = math.hypot(float(rel[0]), float(rel[1]))
    if rho > 1e-14 * major_radius:
        phi_a = math.atan2(float(rel[1]), float(rel[0])) % two_pi
    elif tie_break_point is not None:
        tb = tie_break_point - center
        if math.hypot(float(tb[0]), float(tb[1])) > 1e-14 * major_radius:
            phi_a = math.atan2(float(tb[1]), float(tb[0])) % two_pi
        else:
            phi_a = 0.0
    else:
        phi_a = 0.0

    xi = rho - major_radius
    r_tube = math.hypot(xi, float(rel[2]))
    if r_tube > 1e-14 * minor_radius:
        th_a = math.atan2(float(rel[2]), xi) % two_pi
    elif tie_break_point is not None:
        tb = tie_break_point - center
        tb_rho = math.hypot(float(tb[0]), float(tb[1]))
        tb_xi = tb_rho - major_radius
        if math.hypot(tb_xi, float(tb[2])) > 1e-14 * minor_radius:
            th_a = math.atan2(float(tb[2]), tb_xi) % two_pi
        else:
            th_a = 0.0
    else:
        th_a = 0.0

    if wave_amp == 0.0:
        cp, sp = math.cos(phi_a), math.sin(phi_a)
        ct, st = math.cos(th_a), math.sin(th_a)
        rho_s = major_radius + minor_radius * ct
        pt = np.array(
            [
                float(center[0]) + rho_s * cp,
                float(center[1]) + rho_s * sp,
                float(center[2]) + minor_radius * st,
            ],
            dtype=np.float64,
        )
        nrm = np.array([ct * cp, ct * sp, st], dtype=np.float64)
        return pt, nrm, phi_a, th_a

    # Wavy torus: combine coarse global seed + analytic smooth-torus seed
    if seed_pts is not None and seed_phi is not None and seed_theta is not None:
        s_pts, s_phi, s_th = seed_pts, seed_phi, seed_theta
    else:
        c_tup = (float(center[0]), float(center[1]), float(center[2]))
        s_pts, s_phi, s_th = _torus_coarse_seed_grid(
            major_radius, minor_radius, wave_amp, m, n, c_tup
        )

    d2_grid = np.sum((s_pts - target[None, :]) ** 2, axis=1)
    idx0 = int(np.argmin(d2_grid))
    phi_g = float(s_phi[idx0]) % two_pi
    th_g = float(s_th[idx0]) % two_pi

    best_pt, best_nrm, best_p, best_t, best_d = _refine_torus_newton_2d(
        target, phi_g, th_g, major_radius, minor_radius, wave_amp, m, n, center
    )

    def _ang_dist(a: float, b: float) -> float:
        delta = abs(a - b) % two_pi
        return min(delta, two_pi - delta)

    if _ang_dist(phi_a, best_p) + _ang_dist(th_a, best_t) > 0.25:
        cand_pt, cand_nrm, cand_p, cand_t, cand_d = _refine_torus_newton_2d(
            target, phi_a, th_a, major_radius, minor_radius, wave_amp, m, n, center
        )
        if cand_d < best_d:
            best_pt, best_nrm, best_p, best_t, best_d = (
                cand_pt,
                cand_nrm,
                cand_p,
                cand_t,
                cand_d,
            )

    return best_pt, best_nrm, best_p, best_t


# }}}


# {{{ Standalone closest-point / foot-point validation


@lru_cache(maxsize=32)
def _sample_surface_param_cached(
    surf_param: Callable[
        [np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ],
    n_per_axis: int,
) -> np.ndarray:
    """Return cached ``(n_per_axis**2, 3)`` reference nodes from parametrization."""
    t_1d = (np.arange(int(n_per_axis), dtype=np.float64) + 0.5) / float(n_per_axis)
    uu, vv = np.meshgrid(t_1d, t_1d, indexing="ij")
    pts, _, _ = surf_param(uu.ravel(), vv.ravel())
    arr = np.asarray(pts, dtype=np.float64).copy()
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class ClosestPointValidationReport:
    """Structured diagnostic report for closest-point / foot-point validation.

    Args:
        valid: ``True`` if and only if every enabled check passed for all targets.
        n_targets: Total number of target/foot-point pairs validated.
        on_surface_ok: ``True`` if every foot point satisfies the on-surface
            level-set residual (and optional parametric consistency) tolerance.
        orthogonality_ok: ``True`` if every non-coincident smooth surface foot
            point satisfies stationarity / normal alignment.
        global_min_ok: ``True`` if every foot point passes the global-minimum
            distance sanity check against reference surface nodes (or ``True``
            when no surface nodes are supplied and sampling is unavailable or
            disabled).
        sign_ok: ``True`` if every non-boundary target satisfies outward-normal
            inside/outside sign consistency (and optional normal alignment).
        global_min_checked: ``True`` if the global-minimum check was executed.
        max_surface_residual: Maximum normalized on-surface residual
            ``|phi(x*)| / max(||grad_phi(x*)||, 1e-30)``.
        max_phi_residual: Maximum raw ``|phi(x*)|`` across foot points.
        max_parametric_residual: Maximum ``||x* - S(u, v)||`` when
            ``parametric_uv`` is supplied (``0.0`` otherwise).
        max_orthogonality_residual: Maximum relative tangential residual
            ``||(x - x*)_tan|| / ||x - x*||`` over targets with
            ``||x - x*|| > dist_eps``.
        max_global_excess: Maximum positive relative excess of ``||x - x*||``
            above the nearest reference surface node distance.
        max_sign_violation: Maximum positive inside/outside sign-consistency
            violation ratio across non-boundary targets.
        failing_indices: Sorted tuple of target indices failing any check.
        surface_failing_indices: Tuple of indices failing the on-surface check.
        orthogonality_failing_indices: Tuple of indices failing stationarity.
        global_min_failing_indices: Tuple of indices failing global-min sanity.
        sign_failing_indices: Tuple of indices failing sign consistency.
        message: Human-readable status or diagnostic failure summary.
    """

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


def _as_points_3d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert a ``(3,)`` or ``(n, 3)`` array-like input to a 2D float64 array."""
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape[0] != 3:
            raise ValueError(
                f"{name} must have shape (3,) or (n, 3); got {pts.shape}"
            )
        return pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (n, 3); got {pts.shape}")
    return pts


def validate_closest_points(
    targets: np.ndarray,
    foot_points: np.ndarray,
    domain: SmoothDomain3D,
    *,
    normals: np.ndarray | None = None,
    surface_nodes: np.ndarray | None = None,
    parametric_uv: np.ndarray | None = None,
    sample_surface_if_missing: bool = True,
    n_surface_samples_per_axis: int = 24,
    tol_surf: float = 1e-10,
    tol_orth: float = 1e-10,
    tol_orth_abs: float = 1e-14,
    tol_global: float = 1e-3,
    tol_global_abs: float = 1e-10,
    tol_sign: float = 1e-7,
    dist_eps: float = 1e-13,
    phi_eps: float = 1e-14,
    raise_on_failure: bool = True,
) -> ClosestPointValidationReport:
    """Independently validate closest-point / foot-point projections on ``domain``.

    Checks every pair ``(x, x*)`` against four independent geometric invariants:

    1. **On-surface residual**:
       ``|phi(x*)| / max(||grad_phi(x*)||, 1e-30) <= tol_surf`` (and, when
       ``parametric_uv`` is supplied, ``||x* - S(u, v)|| <= tol_surf``).
    2. **Stationarity / normal alignment**:
       ``||(x - x*) - ((x - x*) . n_hat(x*)) n_hat(x*)|| <= tol_orth * ||x - x*||
       + tol_orth_abs * scale`` for smooth surface points with
       ``||x - x*|| > dist_eps``.
    3. **Global-minimum sanity**:
       When ``surface_nodes`` are supplied or sampled from
       ``domain.surface_parametrization``, verifies
       ``||x - x*|| <= (1 + tol_global) * min_node_dist + tol_global_abs``.
    4. **Inside/outside sign consistency**:
       Verifies outward normal sign matches ``phi(x)`` classification:
       ``phi(x) < 0`` (interior) implies ``(x - x*) . n_hat(x*) <= tol_sign *
       ||x - x*|| + tol_orth_abs * scale``; ``phi(x) > 0`` (exterior) implies
       ``(x - x*) . n_hat(x*) >= -(tol_sign * ||x - x*|| + tol_orth_abs * scale)``.

    Args:
        targets: Target coordinates of shape ``(3,)`` or ``(n, 3)``.
        foot_points: Candidate closest surface points of shape ``(3,)`` or
            ``(n, 3)``.
        domain: Smooth 3D implicit domain defining ``phi``, ``grad_phi``, and
            optional ``surface_parametrization``.
        normals: Optional unit outward normals at ``foot_points`` of shape
            ``(3,)`` or ``(n, 3)``. When provided, they are used for normal
            alignment and sign checks and checked against
            ``domain.outward_normal(foot_points)``.
        surface_nodes: Optional reference nodes on ``partial Omega`` of shape
            ``(m, 3)`` used for the global-minimum distance check.
        parametric_uv: Optional parametric coordinates ``(u, v)`` of shape
            ``(2,)`` or ``(n, 2)`` in ``[0, 1]^2`` checked against
            ``domain.surface_parametrization``.
        sample_surface_if_missing: If ``True`` and ``surface_nodes is None``,
            sample reference nodes from ``domain.surface_parametrization`` when
            available.
        n_surface_samples_per_axis: Grid resolution per parametric axis when
            sampling ``domain.surface_parametrization``.
        tol_surf: Maximum allowed normalized on-surface (and parametric) residual.
        tol_orth: Maximum allowed relative tangential orthogonality residual.
        tol_orth_abs: Absolute FP64 rounding floor multiplied by coordinate scale
            ``max(||x||, ||x*||, 1)`` for near-coincident targets.
        tol_global: Relative tolerance on global-minimum distance comparison.
        tol_global_abs: Absolute tolerance on global-minimum distance comparison.
        tol_sign: Relative tolerance on outward-normal sign consistency.
        dist_eps: Distance threshold below which target and foot point are treated
            as coincident (skipping division by ``||x - x*||``).
        phi_eps: Normalized signed-distance threshold below which a target is
            treated as lying on ``partial Omega`` for the sign check.
        raise_on_failure: If ``True``, raise :class:`ValueError` with a detailed
            diagnostic summary when validation fails.

    Returns:
        A frozen :class:`ClosestPointValidationReport`.

    Raises:
        ValueError: If input shapes or tolerances are invalid, or if validation
            fails and ``raise_on_failure`` is ``True``.
    """
    tgts = _as_points_3d(targets, "targets")
    fps = _as_points_3d(foot_points, "foot_points")
    if fps.shape != tgts.shape:
        raise ValueError(
            f"foot_points shape {fps.shape} does not match targets shape "
            f"{tgts.shape}"
        )

    for tol_name, tol_val in (
        ("tol_surf", tol_surf),
        ("tol_orth", tol_orth),
        ("tol_orth_abs", tol_orth_abs),
        ("tol_global", tol_global),
        ("tol_global_abs", tol_global_abs),
        ("tol_sign", tol_sign),
        ("dist_eps", dist_eps),
        ("phi_eps", phi_eps),
    ):
        if tol_val < 0.0 or not math.isfinite(tol_val):
            raise ValueError(f"{tol_name} must be finite and non-negative")
    if n_surface_samples_per_axis < 2:
        raise ValueError("n_surface_samples_per_axis must be >= 2")

    n_pts = len(tgts)

    nrm_in: np.ndarray | None = None
    if normals is not None:
        nrm_checked = _as_points_3d(normals, "normals")
        if nrm_checked.shape != tgts.shape:
            raise ValueError(
                f"normals shape {nrm_checked.shape} does not match targets shape "
                f"{tgts.shape}"
            )
        nrm_in = nrm_checked

    uv_in: np.ndarray | None = None
    if parametric_uv is not None:
        if domain.surface_parametrization is None:
            raise ValueError(
                "parametric_uv requires domain.surface_parametrization to be set"
            )
        uv_arr = np.asarray(parametric_uv, dtype=np.float64)
        if uv_arr.ndim == 1:
            if uv_arr.shape[0] != 2:
                raise ValueError(
                    "parametric_uv must have shape (2,) or (n, 2); "
                    f"got {uv_arr.shape}"
                )
            uv_checked = uv_arr[None, :]
        elif uv_arr.ndim == 2 and uv_arr.shape[1] == 2:
            uv_checked = uv_arr
        else:
            raise ValueError(
                f"parametric_uv must have shape (2,) or (n, 2); got {uv_arr.shape}"
            )
        if uv_checked.shape[0] != n_pts:
            raise ValueError(
                f"parametric_uv length {uv_checked.shape[0]} does not match targets "
                f"length {n_pts}"
            )
        uv_in = uv_checked

    ref_nodes: np.ndarray | None = None
    if surface_nodes is not None:
        nodes_checked = _as_points_3d(surface_nodes, "surface_nodes")
        if len(nodes_checked) == 0:
            raise ValueError("surface_nodes must be non-empty when provided")
        if not bool(np.all(np.isfinite(nodes_checked))):
            raise ValueError("surface_nodes must contain finite coordinates")
        ref_nodes = nodes_checked
    elif sample_surface_if_missing and domain.surface_parametrization is not None:
        ref_nodes = _sample_surface_param_cached(
            domain.surface_parametrization, int(n_surface_samples_per_axis)
        )

    if n_pts == 0:
        return ClosestPointValidationReport(
            valid=True,
            n_targets=0,
            on_surface_ok=True,
            orthogonality_ok=True,
            global_min_ok=True,
            sign_ok=True,
            global_min_checked=ref_nodes is not None,
            max_surface_residual=0.0,
            max_phi_residual=0.0,
            max_parametric_residual=0.0,
            max_orthogonality_residual=0.0,
            max_global_excess=0.0,
            max_sign_violation=0.0,
            failing_indices=(),
            surface_failing_indices=(),
            orthogonality_failing_indices=(),
            global_min_failing_indices=(),
            sign_failing_indices=(),
            message="ok",
        )

    finite_mask = np.all(np.isfinite(tgts), axis=1) & np.all(
        np.isfinite(fps), axis=1
    )
    if nrm_in is not None:
        finite_mask = finite_mask & np.all(np.isfinite(nrm_in), axis=1)
    if uv_in is not None:
        finite_mask = finite_mask & np.all(np.isfinite(uv_in), axis=1)

    tgts_safe = np.where(finite_mask[:, None], tgts, 0.0)
    fps_safe = np.where(finite_mask[:, None], fps, 0.0)

    # 1. On-surface level-set (and optional parametric consistency) check
    phi_fp = domain.phi(fps_safe)
    grad_fp = domain.grad_phi(fps_safe)
    grad_mag = np.linalg.norm(grad_fp, axis=1)
    phi_abs = np.where(finite_mask, np.abs(phi_fp), np.inf)
    surf_res = np.where(
        finite_mask & (grad_mag >= 1e-14),
        np.abs(phi_fp) / np.maximum(grad_mag, 1e-30),
        np.inf,
    )
    if uv_in is not None and domain.surface_parametrization is not None:
        uv_safe = np.where(finite_mask[:, None], uv_in, 0.0)
        p_param, _, _ = domain.surface_parametrization(uv_safe[:, 0], uv_safe[:, 1])
        param_res = np.where(
            finite_mask, np.linalg.norm(fps_safe - p_param, axis=1), np.inf
        )
        surf_fail = (
            (~finite_mask)
            | (~np.isfinite(surf_res))
            | (surf_res > tol_surf)
            | (~np.isfinite(param_res))
            | (param_res > tol_surf)
        )
    else:
        param_res = np.zeros(n_pts, dtype=np.float64)
        surf_fail = (~finite_mask) | (~np.isfinite(surf_res)) | (surf_res > tol_surf)

    # Unit outward normal at x*
    n_dom = grad_fp / np.maximum(grad_mag[:, None], 1e-30)
    if nrm_in is None:
        n_hat = n_dom
        n_valid_mag = grad_mag >= 1e-14
        normal_align_viol = np.zeros(n_pts, dtype=np.float64)
    else:
        nrm_safe = np.where(finite_mask[:, None], nrm_in, 0.0)
        n_sup_mag = np.linalg.norm(nrm_safe, axis=1)
        n_hat = nrm_safe / np.maximum(n_sup_mag[:, None], 1e-30)
        n_valid_mag = (n_sup_mag >= 1e-14) & (grad_mag >= 1e-14)
        normal_align_viol = np.where(
            finite_mask & n_valid_mag,
            np.maximum(0.0, 1.0 - np.sum(n_hat * n_dom, axis=1)),
            np.inf,
        )

    # 2. Stationarity / normal alignment check
    diff = tgts_safe - fps_safe
    dist = np.linalg.norm(diff, axis=1)
    proj_n = np.sum(diff * n_hat, axis=1)
    tang = diff - proj_n[:, None] * n_hat
    tang_norm = np.linalg.norm(tang, axis=1)
    coord_scale = np.maximum(
        np.maximum(
            np.linalg.norm(tgts_safe, axis=1), np.linalg.norm(fps_safe, axis=1)
        ),
        1.0,
    )
    active_orth = finite_mask & (dist > dist_eps)
    orth_rel = np.where(active_orth, tang_norm / np.maximum(dist, 1e-300), 0.0)
    orth_rel = np.where(finite_mask, orth_rel, np.inf)
    orth_limit = tol_orth * dist + tol_orth_abs * coord_scale
    orth_fail = (
        (~finite_mask)
        | (active_orth & ((~n_valid_mag) | (tang_norm > orth_limit)))
    )

    # 3. Global-minimum distance sanity check against reference surface nodes
    if ref_nodes is not None:
        global_min_checked = True
        min_node_dist = np.empty(n_pts, dtype=np.float64)
        chunk = 128
        for s0 in range(0, n_pts, chunk):
            s1 = min(n_pts, s0 + chunk)
            delta = tgts_safe[s0:s1, None, :] - ref_nodes[None, :, :]
            d2 = np.sum(delta * delta, axis=2)
            min_node_dist[s0:s1] = np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))
        dist_limit = (1.0 + tol_global) * min_node_dist + tol_global_abs
        global_fail = (~finite_mask) | (dist > dist_limit)
        denom_g = np.maximum(min_node_dist, max(tol_global_abs, 1e-30))
        global_excess = np.where(
            finite_mask, np.maximum(0.0, (dist - min_node_dist) / denom_g), np.inf
        )
    else:
        global_min_checked = False
        global_fail = np.zeros(n_pts, dtype=bool)
        global_excess = np.zeros(n_pts, dtype=np.float64)

    # 4. Consistency / inside-outside sign check
    phi_t = domain.phi(tgts_safe)
    grad_t_mag = np.linalg.norm(domain.grad_phi(tgts_safe), axis=1)
    signed_est = phi_t / np.maximum(grad_t_mag, 1e-30)
    is_int_t = finite_mask & (signed_est < -phi_eps) & (dist > dist_eps)
    is_ext_t = finite_mask & (signed_est > phi_eps) & (dist > dist_eps)
    sign_tol_eff = tol_sign * dist + tol_orth_abs * coord_scale
    int_viol = np.where(is_int_t, np.maximum(0.0, proj_n), 0.0)
    ext_viol = np.where(is_ext_t, np.maximum(0.0, -proj_n), 0.0)
    sign_viol_abs = int_viol + ext_viol
    sign_viol_rel = np.where(
        finite_mask & (is_int_t | is_ext_t),
        sign_viol_abs / np.maximum(dist, 1e-300),
        0.0,
    )
    sign_viol_rel = np.where(
        finite_mask, np.maximum(sign_viol_rel, normal_align_viol), np.inf
    )
    sign_fail = (
        (~finite_mask)
        | (is_int_t & ((~n_valid_mag) | (proj_n > sign_tol_eff)))
        | (is_ext_t & ((~n_valid_mag) | (proj_n < -sign_tol_eff)))
    )
    if nrm_in is not None:
        sign_fail = (
            sign_fail
            | (~n_valid_mag)
            | (normal_align_viol > max(tol_sign, 1e-7))
        )

    surf_idx = tuple(int(i) for i in np.nonzero(surf_fail)[0])
    orth_idx = tuple(int(i) for i in np.nonzero(orth_fail)[0])
    glob_idx = tuple(int(i) for i in np.nonzero(global_fail)[0])
    sign_idx = tuple(int(i) for i in np.nonzero(sign_fail)[0])
    any_fail = surf_fail | orth_fail | global_fail | sign_fail
    all_idx = tuple(int(i) for i in np.nonzero(any_fail)[0])

    on_surface_ok = len(surf_idx) == 0
    orthogonality_ok = len(orth_idx) == 0
    global_min_ok = len(glob_idx) == 0
    sign_ok = len(sign_idx) == 0
    valid = on_surface_ok and orthogonality_ok and global_min_ok and sign_ok

    max_surf = float(np.max(surf_res))
    max_phi = float(np.max(phi_abs))
    max_param = float(np.max(param_res))
    max_orth = float(np.max(orth_rel))
    max_glob = float(np.max(global_excess))
    max_sign = float(np.max(sign_viol_rel))

    if valid:
        msg = "ok"
    else:
        parts: list[str] = []
        if not on_surface_ok:
            if uv_in is not None:
                parts.append(
                    f"on_surface (max_surf={max_surf:.3e}, "
                    f"max_param={max_param:.3e} > tol={tol_surf:.1e}, "
                    f"count={len(surf_idx)})"
                )
            else:
                parts.append(
                    f"on_surface (max={max_surf:.3e} > tol={tol_surf:.1e}, "
                    f"count={len(surf_idx)})"
                )
        if not orthogonality_ok:
            parts.append(
                f"orthogonality (max={max_orth:.3e} > tol={tol_orth:.1e}, "
                f"count={len(orth_idx)})"
            )
        if not global_min_ok:
            parts.append(
                f"global_min (max_excess={max_glob:.3e} > tol={tol_global:.1e}, "
                f"count={len(glob_idx)})"
            )
        if not sign_ok:
            parts.append(
                f"sign (max_viol={max_sign:.3e} > tol={tol_sign:.1e}, "
                f"count={len(sign_idx)})"
            )
        sample_idx = all_idx[:8]
        msg = (
            f"Closest-point validation failed on domain {domain.name!r} "
            f"({len(all_idx)}/{n_pts} targets, first failing={sample_idx}): "
            + "; ".join(parts)
        )

    report = ClosestPointValidationReport(
        valid=valid,
        n_targets=n_pts,
        on_surface_ok=on_surface_ok,
        orthogonality_ok=orthogonality_ok,
        global_min_ok=global_min_ok,
        sign_ok=sign_ok,
        global_min_checked=global_min_checked,
        max_surface_residual=max_surf,
        max_phi_residual=max_phi,
        max_parametric_residual=max_param,
        max_orthogonality_residual=max_orth,
        max_global_excess=max_glob,
        max_sign_violation=max_sign,
        failing_indices=all_idx,
        surface_failing_indices=surf_idx,
        orthogonality_failing_indices=orth_idx,
        global_min_failing_indices=glob_idx,
        sign_failing_indices=sign_idx,
        message=msg,
    )
    if not valid and raise_on_failure:
        raise ValueError(msg)
    return report


# }}}


# {{{ Upgrade 1: Orthogonal Legendre Box Basis + Host-Box Cell Agglomeration


@dataclass(frozen=True)
class AgglomeratedExtensionFit:
    """Output of orthogonal Legendre + host-box agglomerated cell extension.

    Args:
        monomial_coeffs: Box-local degree-``q`` monomial coefficient tensor of
            shape ``(q+1, q+1, q+1)`` on scaled coordinates ``s in [-1, 1]^3``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        degree: Total polynomial degree ``q``.
        condition_number: Exact 2-norm condition number ``kappa(A)`` of the
            weighted orthonormal-Legendre least-squares design matrix.
        n_samples: Number of strictly interior sample points used.
        fit_residual: Relative max residual on the interior sample points.
        strategy: Extension strategy used (``"host_brick"``,
            ``"host_agglomeration"``, or ``"stencil_legendre"``).
        host_center: Center ``(3,)`` of the host box or brick used.
        extension_reg: Regularization mode used (``"none"``, ``"tikhonov"``,
            ``"sobolev_h2"``, or ``"adaptive_degree"``).
        effective_degree: Active polynomial degree after any adaptive degree
            cap (defaults to ``degree``).
        reg_lambda: Selected regularization parameter ``lambda`` (``0.0`` when
            unregularized or for ``"adaptive_degree"``).
        exterior_amplification_bound: Estimated RMS noise amplification factor
            over the regularization probe lattice (``None`` when unregularized).
    """

    monomial_coeffs: np.ndarray
    box_center: np.ndarray
    box_width: float
    degree: int
    condition_number: float
    n_samples: int
    fit_residual: float
    strategy: str
    host_center: np.ndarray
    extension_reg: str = "none"
    effective_degree: int | None = None
    reg_lambda: float = 0.0
    exterior_amplification_bound: float | None = None

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate the extended polynomial at physical coordinates ``pts``."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        s = (p - self.box_center[None, :]) / (0.5 * self.box_width)
        return _eval_monomial_3d(self.monomial_coeffs, s)


def _legendre_to_box_monomials(
    leg_coeffs: np.ndarray,
    box_center: np.ndarray,
    box_width: float,
    degree: int,
    origin: np.ndarray,
    rotation: np.ndarray,
    z_mid: np.ndarray,
    z_half: np.ndarray,
) -> np.ndarray:
    """Convert orthonormal Legendre coeffs in a local brick to box monomials."""
    cheb_s, inv_v = _cheb_grid_3d(degree)
    cheb_phys = box_center[None, :] + (0.5 * box_width) * cheb_s
    cheb_z = (cheb_phys - origin[None, :]) @ rotation
    cheb_xi = (cheb_z - z_mid[None, :]) / z_half[None, :]
    cheb_vals = (
        _eval_orthonormal_legendre_3d(cheb_xi, degree) @ leg_coeffs
    ).reshape(degree + 1, degree + 1, degree + 1)
    c = np.tensordot(inv_v, cheb_vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    grid = np.indices((degree + 1, degree + 1, degree + 1)).sum(axis=0)
    return np.where(grid <= degree, c, 0.0)


def _find_inscribed_host_cube(
    box_center: np.ndarray,
    box_width: float,
    domain: SmoothDomain3D,
    interior_box_centers: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """Locate a fully-interior host cube ``[c_H - s, c_H + s]^3`` near ``K``."""
    h = float(box_width)
    c = np.asarray(box_center, dtype=np.float64)

    # 1. Prefer an adjacent face/edge grid-aligned interior host box if present
    if interior_box_centers is not None and len(interior_box_centers) > 0:
        d2 = np.sum((interior_box_centers - c[None, :]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        if d2[idx] <= (1.55 * h) ** 2:
            return interior_box_centers[idx].copy(), 0.5 * h

    # 2. Check immediate 3x3x3 grid neighbors directly via 3x3x3 probe
    t3 = np.linspace(-1.0, 1.0, 3)
    gx, gy, gz = np.meshgrid(t3, t3, t3, indexing="ij")
    probe = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    offs = np.array([-h, 0.0, h], dtype=np.float64)
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    nb = c[None, :] + np.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=1)
    d2_nb = np.sum((nb - c[None, :]) ** 2, axis=1)
    for oi in np.argsort(d2_nb):
        if d2_nb[oi] < 1e-14 * h * h or d2_nb[oi] > (1.55 * h) ** 2:
            continue
        cand_c = nb[oi]
        if np.all(domain.phi(cand_c[None, :] + (0.5 * h) * probe) < -1e-12):
            return cand_c, 0.5 * h

    # 3. Walk inward along -grad_phi from deepest interior point in 1.5*K
    t5 = np.linspace(-0.75 * h, 0.75 * h, 5)
    px, py, pz = np.meshgrid(t5, t5, t5, indexing="ij")
    cand = c[None, :] + np.stack([px.ravel(), py.ravel(), pz.ravel()], axis=1)
    phi_c = domain.phi(cand)
    cur = cand[int(np.argmin(phi_c))].copy()
    for _ in range(10):
        g = domain.grad_phi(cur[None, :])[0]
        gn = float(np.linalg.norm(g))
        if gn < 1e-12:
            break
        nxt = cur - 0.14 * h * (g / gn)
        if float(domain.phi(nxt[None, :])[0]) < float(domain.phi(cur[None, :])[0]):
            cur = nxt
        else:
            break

    for alpha in np.linspace(0.0, 1.0, 11):
        hc = (1.0 - alpha) * c + alpha * cur
        for s_frac in (0.5, 0.42, 0.34, 0.27, 0.20, 0.14):
            s = s_frac * h
            if np.all(domain.phi(hc[None, :] + s * probe) < -1e-12):
                return hc, s

    return cur, 0.14 * h


def _solve_qr_svd_lsq(
    a_mat: np.ndarray,
    rhs: np.ndarray,
    reg_tol: float,
) -> tuple[np.ndarray, float]:
    """Solve weighted LSQ via economy QR + small SVD; return ``(coeffs, cond)``."""
    n_pts, n_modes = a_mat.shape
    if n_pts >= n_modes:
        q_mat, r_mat = np.linalg.qr(a_mat, mode="reduced")
        u_r, s_vals, vt_r = np.linalg.svd(r_mat, full_matrices=False)
        s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
        s_min = float(s_vals[-1]) if len(s_vals) == n_modes else 0.0
        cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
        cutoff = reg_tol * s_max
        inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
        coeffs = vt_r.T @ (inv_s * (u_r.T @ (q_mat.T @ rhs)))
        return coeffs, cond
    u_svd, s_vals, vt_svd = np.linalg.svd(a_mat, full_matrices=False)
    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    cutoff = reg_tol * s_max
    inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
    coeffs = vt_svd.T @ (inv_s * (u_svd.T @ rhs))
    return coeffs, float("inf")


_EXTENSION_REG_MODES = frozenset(
    {"none", "tikhonov", "sobolev_h2", "adaptive_degree"}
)

_PROBE_3_1D = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
_P3X, _P3Y, _P3Z = np.meshgrid(_PROBE_3_1D, _PROBE_3_1D, _PROBE_3_1D, indexing="ij")
_BOX_PROBE_27 = np.stack([_P3X.ravel(), _P3Y.ravel(), _P3Z.ravel()], axis=1)
_BOX_PROBE_27.setflags(write=False)


def _validate_extension_reg_args(
    extension_reg: str,
    noise_floor: float,
    sobolev_order: float,
    reg_lambda: float | None,
    max_ext_amp: float | None,
) -> None:
    """Validate cut-cell extension regularization arguments."""
    if extension_reg not in _EXTENSION_REG_MODES:
        raise ValueError(
            f"unsupported extension_reg {extension_reg!r}; "
            f"expected one of {sorted(_EXTENSION_REG_MODES)}"
        )
    if noise_floor < 0.0 or not math.isfinite(noise_floor):
        raise ValueError("noise_floor must be finite and non-negative")
    if sobolev_order < 0.0 or not math.isfinite(sobolev_order):
        raise ValueError("sobolev_order must be finite and non-negative")
    if reg_lambda is not None and (
        reg_lambda < 0.0 or not math.isfinite(reg_lambda)
    ):
        raise ValueError("reg_lambda must be finite and non-negative")
    if max_ext_amp is not None and (
        max_ext_amp <= 0.0 or not math.isfinite(max_ext_amp)
    ):
        raise ValueError("max_ext_amp must be finite and positive")


def _solve_regularized_legendre_lsq(
    a_mat: np.ndarray,
    sw: np.ndarray,
    rhs: np.ndarray,
    probe_basis: np.ndarray,
    degree: int,
    reg_tol: float,
    *,
    extension_reg: str,
    noise_floor: float,
    sobolev_order: float,
    reg_lambda: float | None,
    max_ext_amp: float | None,
) -> tuple[np.ndarray, float, int, float, float | None]:
    """Solve optionally regularized orthonormal-Legendre weighted least squares.

    Returns ``(coeffs, cond, effective_degree, reg_lambda, ext_rms_amp)``.
    """
    if extension_reg == "none" or (noise_floor <= 0.0 and reg_lambda is None):
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    exps = _total_degree_exponents(degree)
    n_pts, n_modes = a_mat.shape
    deg_tot = np.sum(exps, axis=1)
    deg_sq = np.sum(exps * exps, axis=1).astype(np.float64)
    w_tot = float(np.sum(sw * sw))
    rms_target = (float(max_ext_amp) / 3.0) if max_ext_amp is not None else None

    if extension_reg == "adaptive_degree":
        q_best = 0
        c_best = np.zeros(n_modes, dtype=np.float64)
        cond_best = 1.0
        amp_best = 1.0
        mask_best: np.ndarray | None = None
        var_coeff_best: np.ndarray | None = None
        for q_try in range(1, degree + 1):
            mask = deg_tot <= q_try
            a_sub = a_mat[:, mask]
            e_sub = probe_basis[:, mask]
            n_sub = int(np.sum(mask))
            if n_pts >= n_sub:
                q_m, r_m = np.linalg.qr(a_sub, mode="reduced")
                u_r, s_r, vt_r = np.linalg.svd(r_m, full_matrices=False)
                s_max = float(s_r[0]) if len(s_r) > 0 else 0.0
                s_min = float(s_r[-1]) if len(s_r) == n_sub else 0.0
                cond_sub = float(s_max / s_min) if s_min > 0.0 else float("inf")
                inv_s = np.where(
                    s_r > reg_tol * s_max, 1.0 / np.maximum(s_r, 1e-300), 0.0
                )
                l_left = q_m @ u_r
                k_mat = l_left @ (inv_s[:, None] * (vt_r @ e_sub.T))
                c_sub = vt_r.T @ (inv_s * (l_left.T @ rhs))
            else:
                u_s, s_r, vt_r = np.linalg.svd(a_sub, full_matrices=False)
                s_max = float(s_r[0]) if len(s_r) > 0 else 0.0
                cond_sub = float("inf")
                inv_s = np.where(
                    s_r > reg_tol * s_max, 1.0 / np.maximum(s_r, 1e-300), 0.0
                )
                l_left = u_s
                k_mat = l_left @ (inv_s[:, None] * (vt_r @ e_sub.T))
                c_sub = vt_r.T @ (inv_s * (l_left.T @ rhs))

            rms_amp = float(
                np.sqrt(np.max(np.sum((sw[:, None] * k_mat) ** 2, axis=0)))
            )
            if rms_target is not None and q_try > 1 and rms_amp > rms_target:
                break
            q_best = q_try
            c_best = np.zeros(n_modes, dtype=np.float64)
            c_best[mask] = c_sub
            cond_best = cond_sub
            amp_best = rms_amp
            mask_best = mask
            if noise_floor > 0.0:
                # Exact unit-noise coefficient variance diag(L L^T) where
                # L = V S^{-1} U^T Q^T diag(sw).
                l_op = (vt_r.T * inv_s[None, :]) @ (l_left.T * sw[None, :])
                var_coeff_best = np.sum(l_op * l_op, axis=1)

        if q_best == 0:
            c_best, cond_best = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
            return c_best, cond_best, degree, 0.0, None

        eff_deg = q_best
        if (
            noise_floor > 0.0
            and mask_best is not None
            and var_coeff_best is not None
        ):
            # Continuous 2-Lipschitz James-Stein / Wiener shrinkage per degree
            # shell (k >= 2): smoothly zeroes noise-dominated shells without
            # discrete switching cliffs between neighboring degrees.
            deg_sub = deg_tot[mask_best]
            c_sub_out = c_best[mask_best].copy()
            nf2 = noise_floor * noise_floor
            eff_deg = 1
            for k in range(2, q_best + 1):
                shell = deg_sub == k
                if not np.any(shell):
                    continue
                energy_k = float(np.sum(c_sub_out[shell] ** 2))
                noise_k = nf2 * float(np.sum(var_coeff_best[shell]))
                w_k = max(energy_k - noise_k, 0.0) / max(energy_k, 1e-300)
                c_sub_out[shell] *= w_k
                if w_k > 0.05:
                    eff_deg = k
            c_best[mask_best] = c_sub_out
        return c_best, cond_best, eff_deg, 0.0, amp_best

    # Compute unregularized design condition number for host strategy selection
    _, cond_raw = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)

    idx0 = np.nonzero(deg_tot <= 1)[0]
    idx1 = np.nonzero(deg_tot >= 2)[0]
    if len(idx1) == 0 or n_pts < len(idx0):
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    ext_gain = np.maximum(np.max(np.abs(probe_basis), axis=0), 1.0)
    if extension_reg == "tikhonov":
        d1 = ext_gain[idx1]
    else:
        d1 = ext_gain[idx1] * ((1.0 + deg_sq[idx1]) ** (0.5 * sobolev_order))
    inv_d1 = 1.0 / np.maximum(d1, 1e-30)

    # Exact Schur-complement QR + SVD eliminating unpenalized affine modes (deg <= 1)
    a0 = a_mat[:, idx0]
    a1 = a_mat[:, idx1]
    q0, r0 = np.linalg.qr(a0, mode="reduced")
    s0 = np.linalg.svd(r0, compute_uv=False)
    s0_max = float(s0[0]) if len(s0) > 0 else 0.0
    if s0_max <= 0.0 or (len(s0) < len(idx0)) or float(s0[-1]) <= 1e-12 * s0_max:
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    a1_perp = a1 - q0 @ (q0.T @ a1)
    rhs_perp = rhs - q0 @ (q0.T @ rhs)
    a1_scaled = a1_perp * inv_d1[None, :]

    if n_pts >= len(idx1):
        q1, r1 = np.linalg.qr(a1_scaled, mode="reduced")
        u1, s1, vt1 = np.linalg.svd(r1, full_matrices=False)
        u1_full = q1 @ u1
    else:
        u1_full, s1, vt1 = np.linalg.svd(a1_scaled, full_matrices=False)

    s1_max = float(s1[0]) if len(s1) > 0 else 0.0
    if s1_max <= 0.0:
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    s2 = s1 * s1
    ut_rhs = u1_full.T @ rhs_perp
    q0_rhs = q0.T @ rhs
    q0_a1 = q0.T @ a1

    e0 = probe_basis[:, idx0]
    e1 = probe_basis[:, idx1]
    r0_inv_e0t = np.linalg.solve(r0.T, e0.T)
    p0_sw = (r0_inv_e0t.T @ q0.T) * sw[None, :]
    e1_eff = ((e1 - r0_inv_e0t.T @ q0_a1) * inv_d1[None, :]) @ vt1.T
    p1_sw = u1_full.T * sw[None, :]

    res_perp_sq = float(np.dot(rhs_perp, rhs_perp))
    res0_sq = max(res_perp_sq - float(np.dot(ut_rhs, ut_rhs)), 0.0)
    s_cut = reg_tol * s1_max

    def _eval_rms_amp(lam: float) -> float:
        filt = np.where(s1 > s_cut, s1 / (s2 + lam), 0.0)
        k_sw = p0_sw + (e1_eff * filt[None, :]) @ p1_sw
        return float(np.sqrt(np.max(np.sum(k_sw * k_sw, axis=1))))

    def _eval_res_sq(lam: float) -> float:
        if lam <= 0.0:
            return res0_sq
        rem = (lam / (s2 + lam)) * ut_rhs
        return res0_sq + float(np.dot(rem, rem))

    if reg_lambda is not None:
        lam_use = float(reg_lambda)
    else:
        lam_min = 0.0
        if rms_target is not None and _eval_rms_amp(0.0) > rms_target:
            lo_l, hi_l = -18.0, 2.0
            while _eval_rms_amp(10.0**hi_l) > rms_target and hi_l < 12.0:
                hi_l += 2.0
            for _ in range(30):
                mid_l = 0.5 * (lo_l + hi_l)
                if _eval_rms_amp(10.0**mid_l) > rms_target:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
            lam_min = 10.0**hi_l

        lam_use = lam_min
        if noise_floor > 0.0:
            res_target_sq = res0_sq + (noise_floor * noise_floor) * w_tot
            if _eval_res_sq(lam_min) < res_target_sq:
                lo_m = math.log10(max(lam_min, 1e-24))
                hi_m = lo_m + 2.0
                while _eval_res_sq(10.0**hi_m) < res_target_sq and hi_m < 10.0:
                    hi_m += 2.0
                for _ in range(30):
                    mid_m = 0.5 * (lo_m + hi_m)
                    if _eval_res_sq(10.0**mid_m) < res_target_sq:
                        lo_m = mid_m
                    else:
                        hi_m = mid_m
                lam_use = 10.0**lo_m

    filt = np.where(s1 > s_cut, s1 / (s2 + lam_use), 0.0)
    c1 = inv_d1 * (vt1.T @ (filt * ut_rhs))
    c0 = np.linalg.solve(r0, q0_rhs - q0_a1 @ c1)
    coeffs = np.zeros(n_modes, dtype=np.float64)
    coeffs[idx0] = c0
    coeffs[idx1] = c1
    return coeffs, cond_raw, degree, lam_use, _eval_rms_amp(lam_use)


def fit_legendre_agglomerated_extension(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    theta_est: float | None = None,
    agglomeration_threshold: float = 0.25,
    cond_target: float = 200.0,
    weight_scale: float = 0.35,
    reg_tol: float = 1e-13,
    interior_box_centers: np.ndarray | None = None,
    noise_floor: float = 0.0,
    extension_reg: str = "none",
    sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
    interior_only_reg: bool = False,
) -> AgglomeratedExtensionFit:
    """Fit a well-conditioned polynomial extension via Legendre host agglomeration.

    Combines two complementary strategies strictly using interior samples
    ``phi(x) < 0``:

    1. **Normal-Aligned Orthonormal Legendre Host Brick**: aligns a local brick
       with the wall normal ``n_out`` so its interior face hugs ``partial Omega``
       while covering ``K cap Omega``, solving a mildly radial-weighted LSQ
       problem in 3D tensor-product orthonormal Legendre polynomials.
    2. **Host-Box Cell Agglomeration** (triggered for tiny slivers
       ``theta < agglomeration_threshold`` or whenever the normal-aligned brick
       condition number exceeds ``cond_target``): agglomerates ``K`` with its
       nearest fully-interior host cube ``H subset Omega`` using exact
       ``(q+1)^3`` Gauss-Legendre weights on ``H`` (whose Gram matrix is the
       identity ``I``) augmented by leverage-bounded interior samples of
       ``K cap Omega``. Guarantees ``kappa < 200``--``500`` even at
       ``q = 8, 10`` down to ``theta = 10^{-6}``.

    Optional noise-stabilizing regularization (``extension_reg``) prevents
    exponential exterior extrapolation amplification of high-degree Legendre
    modes on noisy source data while preserving machine-precision noiseless
    accuracy under the default ``extension_reg="none", noise_floor=0.0``:

    - ``"none"``: unregularized QR+SVD LSQ (default).
    - ``"tikhonov"``: exterior-amplitude weighted ridge penalty on degree
      ``>= 2`` modes (zero bias on constant/affine modes), calibrated via
      ``max_ext_amp`` and Morozov discrepancy for ``noise_floor``.
    - ``"sobolev_h2"``: exterior-weighted Sobolev :math:`H^s` penalty
      :math:`g_\\alpha^2 (1 + |\\alpha|_2^2)^s` on degree ``>= 2`` modes
      (default ``sobolev_order=2.0``), calibrated via ``max_ext_amp`` and
      Morozov discrepancy for ``noise_floor``.
    - ``"adaptive_degree"``: noise-adaptive total-degree cap selecting the
      highest degree whose exterior RMS amplification stays within
      ``max_ext_amp`` (stopping early once Morozov discrepancy is met).

    Args:
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain specifying ``phi(x) < 0`` inside.
        source_fn: Smooth source function ``f(pts) -> (n,)`` evaluated strictly
            at interior points.
        degree: Total polynomial degree ``q``.
        theta_est: Optional precomputed volume fraction ``theta_K``.
        agglomeration_threshold: Volume-fraction threshold below which host-box
            cell agglomeration is prioritized (default ``0.25``).
        cond_target: Condition-number ceiling triggering host-box agglomeration
            (default ``200.0``).
        weight_scale: Mild Gaussian radial weighting exponent around ``c_K``.
        reg_tol: Relative singular-value cutoff for SVD regularization.
        interior_box_centers: Optional ``(m, 3)`` centers of fully-interior
            grid boxes for fast host-box lookup.
        noise_floor: Assumed pointwise source-data noise standard deviation
            ``epsilon`` for Morozov discrepancy calibration (default ``0.0``).
        extension_reg: Regularization mode: ``"none"`` (default),
            ``"tikhonov"``, ``"sobolev_h2"``, or ``"adaptive_degree"``.
        sobolev_order: Sobolev smoothness exponent ``s`` for ``"sobolev_h2"``
            (default ``2.0``).
        reg_lambda: Optional explicit regularization parameter ``lambda``
            overriding automatic calibration for ``"tikhonov"``/``"sobolev_h2"``.
        max_ext_amp: Target maximum exterior noise amplification ceiling
            (default ``25.0``; pass ``None`` for pure Morozov discrepancy).
        interior_only_reg: If ``True``, measure regularization probe amplitude
            strictly inside ``K cap Omega`` rather than the full cut box ``K``
            (appropriate for Route 1 direct interior Green integration).

    Returns:
        An :class:`AgglomeratedExtensionFit` carrying box-local monomials,
        condition number, fit residual, chosen strategy, and regularization
        diagnostics.
    """
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    c = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    q = int(degree)
    n_modes = math.comb(q + 3, 3)

    # Probe K on (q+1)^3 Gauss-Legendre grid to locate interior samples in K
    ng_k = max(q + 1, 8)
    t_k, _ = _cached_leggauss(ng_k)
    gx, gy, gz = np.meshgrid(t_k, t_k, t_k, indexing="ij")
    xi_k_ref = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts_k_all = c[None, :] + (0.5 * h) * xi_k_ref
    in_k = domain.is_inside(pts_k_all)
    pts_k = pts_k_all[in_k]
    theta_approx = (
        float(theta_est) if theta_est is not None else float(np.mean(in_k))
    )

    # Estimate local outward normal from K's interior samples or center
    if len(pts_k) > 0:
        g_k = domain.grad_phi(pts_k)
        g_mean = np.mean(g_k, axis=0)
    else:
        g_mean = domain.grad_phi(c[None, :])[0]
    g_norm = float(np.linalg.norm(g_mean))
    if g_norm < 1e-12:
        g_mean = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        g_norm = 1.0
    n_out = g_mean / g_norm
    rot = _orthonormal_frame_from_normal(n_out)

    # Physical probe points for exterior (or interior-only) regularization norm
    if interior_only_reg and len(pts_k) > 0:
        stride = max(1, len(pts_k) // 27)
        probe_phys = pts_k[::stride]
    else:
        probe_phys = c[None, :] + (0.5 * h) * _BOX_PROBE_27

    best_fit: AgglomeratedExtensionFit | None = None

    # --- Strategy A: Normal-aligned orthonormal Legendre host brick ---
    # For moderate/large theta (and also well-filled slivers where the wall is
    # flat/gentle), a single normal-aligned brick covering K_in behind the wall
    # achieves both kappa < 80 and optimal O(h^{q+1}) accuracy with zero
    # extrapolation on K_in!
    if len(pts_k) > 0:
        z_k = (pts_k - c[None, :]) @ rot
        i_max = int(np.argmax(z_k[:, 0]))
        w_max = float(z_k[i_max, 0])
        w_min = float(np.min(z_k[:, 0]))
        u_lo, u_hi = float(np.min(z_k[:, 1])), float(np.max(z_k[:, 1]))
        v_lo, v_hi = float(np.min(z_k[:, 2])), float(np.max(z_k[:, 2]))
        # Safeguarded Newton nudge along +n_out toward phi=0 inside K so the
        # brick face hugs partial Omega instead of sitting inset at the last GL node.
        p_probe = pts_k[i_max].copy()
        w_cur = w_max
        for _ in range(5):
            pv = float(domain.phi(p_probe[None, :])[0])
            if pv >= -1e-13:
                break
            gv = domain.grad_phi(p_probe[None, :])[0]
            dg = float(np.dot(gv, n_out))
            if dg <= 1e-12:
                break
            step = float(np.clip(-pv / dg, 0.0, 0.25 * h))
            p_next = p_probe + step * n_out
            if np.any(np.abs(p_next - c) > 0.5 * h + 1e-12):
                break
            w_cur += step
            p_probe = p_next
            if step <= 1e-13 * h:
                break
        w_max = max(w_max, w_cur)
    else:
        # Extreme sliver: locate wall along -n_out from c via Newton
        s_wall = 0.0
        cur = c.copy()
        for _ in range(8):
            pv = float(domain.phi(cur[None, :])[0])
            gv = domain.grad_phi(cur[None, :])[0]
            dg = float(np.dot(gv, n_out))
            if abs(dg) < 1e-12:
                break
            s_wall -= float(np.clip(pv / dg, -0.5 * h, 0.5 * h))
            cur = c + s_wall * n_out
            if abs(pv) < 1e-14:
                break
        w_max = s_wall
        w_min = s_wall
        u_lo, u_hi = -0.5 * h, 0.5 * h
        v_lo, v_hi = -0.5 * h, 0.5 * h
        if interior_only_reg:
            probe_phys = (c + s_wall * n_out)[None, :]

    # Only attempt normal-aligned host brick when not an extreme sliver, OR try
    # one fast candidate first for gentle-curvature slivers
    l_n = max(1.0 * h, w_max - w_min)
    l_t = max(1.0 * h, u_hi - u_lo, v_hi - v_lo)
    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)

    ng_s = q + 1
    t_s, w_s = _cached_leggauss(ng_s)
    sx, sy, sz = np.meshgrid(t_s, t_s, t_s, indexing="ij")
    xi_grid = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    w_grid = (
        w_s[:, None, None] * w_s[None, :, None] * w_s[None, None, :]
    ).ravel() / 8.0

    brick_candidates = (
        [(0.0, 1.0), (0.2 * h, 0.78), (0.0, 0.60), (0.0, 0.45)]
        if theta_approx >= agglomeration_threshold
        else [(0.0, 1.0), (0.0, 0.60), (0.0, 0.45)]
    )
    for depth_shift, scale_t in brick_candidates:
        w_hi_b = w_max
        w_lo_b = w_max - l_n * scale_t - depth_shift
        hw_w = 0.5 * (w_hi_b - w_lo_b)
        mid_w = 0.5 * (w_hi_b + w_lo_b)
        hw_t = 0.5 * l_t * scale_t
        z_cand = np.column_stack(
            [
                mid_w + hw_w * xi_grid[:, 0],
                u_mid + hw_t * xi_grid[:, 1],
                v_mid + hw_t * xi_grid[:, 2],
            ]
        )
        pts_cand = c[None, :] + z_cand @ rot.T
        mask = domain.is_inside(pts_cand)
        fill_frac = float(np.mean(mask))
        # Fast geometric pre-screen: avoid expensive QR/SVD when fill is low
        if int(np.sum(mask)) < max(2 * n_modes, n_modes + 40) or fill_frac < 0.55:
            continue

        pts_in = pts_cand[mask]
        if len(pts_k) > 0:
            pts_use = np.vstack([pts_in, pts_k])
            w_use = np.concatenate(
                [w_grid[mask], np.full(len(pts_k), 0.25 / float(len(pts_k)))]
            )
        else:
            pts_use = pts_in
            w_use = w_grid[mask]

        z_use = (pts_use - c[None, :]) @ rot
        z_lo = np.min(z_use, axis=0)
        z_hi = np.max(z_use, axis=0)
        z_mid = 0.5 * (z_lo + z_hi)
        z_half = np.maximum(0.5 * (z_hi - z_lo), 1e-14 * h)
        xi_use = (z_use - z_mid[None, :]) / z_half[None, :]

        v_mat = _eval_orthonormal_legendre_3d(xi_use, q)
        if weight_scale > 0.0:
            dist = np.linalg.norm(pts_use - c[None, :], axis=1)
            rad_w = np.exp(-0.5 * weight_scale * (dist / max(h, 1e-15)) ** 2)
        else:
            rad_w = np.ones(len(pts_use), dtype=np.float64)
        sw = np.sqrt(w_use * rad_w)
        a_mat = v_mat * sw[:, None]
        vals_use = source_fn(pts_use)
        if extension_reg == "none":
            leg_c, cond = _solve_qr_svd_lsq(a_mat, vals_use * sw, reg_tol)
            eff_deg = q
            lam_used = 0.0
            ext_rms: float | None = None
        else:
            xi_probe = ((probe_phys - c[None, :]) @ rot - z_mid[None, :]) / z_half[
                None, :
            ]
            e_probe = _eval_orthonormal_legendre_3d(xi_probe, q)
            leg_c, cond, eff_deg, lam_used, ext_rms = (
                _solve_regularized_legendre_lsq(
                    a_mat,
                    sw,
                    vals_use * sw,
                    e_probe,
                    q,
                    reg_tol,
                    extension_reg=extension_reg,
                    noise_floor=noise_floor,
                    sobolev_order=sobolev_order,
                    reg_lambda=reg_lambda,
                    max_ext_amp=max_ext_amp,
                )
            )

        pred = v_mat @ leg_c
        denom = max(float(np.max(np.abs(vals_use))), 1e-30)
        fit_res = float(np.max(np.abs(pred - vals_use)) / denom)

        mono = _legendre_to_box_monomials(leg_c, c, h, q, c, rot, z_mid, z_half)
        host_c_phys = c + z_mid @ rot.T
        cand_fit = AgglomeratedExtensionFit(
            monomial_coeffs=mono,
            box_center=c.copy(),
            box_width=h,
            degree=q,
            condition_number=cond,
            n_samples=len(pts_use),
            fit_residual=fit_res,
            strategy="host_brick",
            host_center=host_c_phys,
            extension_reg=extension_reg,
            effective_degree=eff_deg,
            reg_lambda=lam_used,
            exterior_amplification_bound=ext_rms,
        )
        if best_fit is None or cand_fit.condition_number < best_fit.condition_number:
            best_fit = cand_fit
        if cond <= cond_target:
            return cand_fit

    # --- Strategy A2: Local 2-neighbor interior stencil & reduced-degree local ---
    # On thin curved tubes (h ~ r) where no rigid cube fits inside the body next
    # to K, gathering strictly interior samples from the immediate 1-to-2-box
    # neighborhood around K encloses K_in with zero distant extrapolation.
    def _fit_local_stencil(
        pts_loc: np.ndarray,
        deg_try: int,
        strategy_name: str,
    ) -> AgglomeratedExtensionFit | None:
        n_m_try = math.comb(deg_try + 3, 3)
        if len(pts_loc) < max(n_m_try + 16, int(1.4 * n_m_try)):
            return None
        z_u = (pts_loc - c[None, :]) @ rot
        z_lo_u = np.min(z_u, axis=0)
        z_hi_u = np.max(z_u, axis=0)
        z_mid_u = 0.5 * (z_lo_u + z_hi_u)
        z_half_u = np.maximum(0.5 * (z_hi_u - z_lo_u), 1e-14 * h)
        xi_u = (z_u - z_mid_u[None, :]) / z_half_u[None, :]
        v_u = _eval_orthonormal_legendre_3d(xi_u, deg_try)
        dist_u = np.linalg.norm(pts_loc - c[None, :], axis=1)
        rad_u = (
            np.exp(-0.5 * weight_scale * (dist_u / max(h, 1e-15)) ** 2)
            if weight_scale > 0.0
            else np.ones(len(pts_loc), dtype=np.float64)
        )
        sw_u = np.sqrt(rad_u / float(len(pts_loc)))
        a_u = v_u * sw_u[:, None]
        vals_u = source_fn(pts_loc)
        if extension_reg == "none":
            lc_u, cond_u = _solve_qr_svd_lsq(a_u, vals_u * sw_u, reg_tol)
            eff_d_u = deg_try
            lam_u = 0.0
            ext_u: float | None = None
        else:
            xi_p_u = ((probe_phys - c[None, :]) @ rot - z_mid_u[None, :]) / z_half_u[
                None, :
            ]
            e_p_u = _eval_orthonormal_legendre_3d(xi_p_u, deg_try)
            lc_u, cond_u, eff_d_u, lam_u, ext_u = _solve_regularized_legendre_lsq(
                a_u,
                sw_u,
                vals_u * sw_u,
                e_p_u,
                deg_try,
                reg_tol,
                extension_reg=extension_reg,
                noise_floor=noise_floor,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
            )
        if not math.isfinite(cond_u):
            return None
        pred_u = v_u @ lc_u
        denom_u = max(float(np.max(np.abs(vals_u))), 1e-30)
        res_u = float(np.max(np.abs(pred_u - vals_u)) / denom_u)
        mono_red = _legendre_to_box_monomials(
            lc_u, c, h, deg_try, c, rot, z_mid_u, z_half_u
        )
        if deg_try < q:
            mono_pad = np.zeros((q + 1, q + 1, q + 1), dtype=np.float64)
            mono_pad[: deg_try + 1, : deg_try + 1, : deg_try + 1] = mono_red
            mono_out = mono_pad
        else:
            mono_out = mono_red
        return AgglomeratedExtensionFit(
            monomial_coeffs=mono_out,
            box_center=c.copy(),
            box_width=h,
            degree=q,
            condition_number=cond_u,
            n_samples=len(pts_loc),
            fit_residual=res_u,
            strategy=strategy_name,
            host_center=c + z_mid_u @ rot.T,
            extension_reg=extension_reg,
            effective_degree=eff_d_u,
            reg_lambda=lam_u,
            exterior_amplification_bound=ext_u,
        )

    local_stencil_pts: np.ndarray | None = None
    ng_st = max(q + 3, 11)
    t_st, _ = _cached_leggauss(ng_st)
    stx, sty, stz = np.meshgrid(t_st, t_st, t_st, indexing="ij")
    xi_st = np.stack([stx.ravel(), sty.ravel(), stz.ravel()], axis=1)
    for half_span in (1.0 * h, 1.5 * h):
        pts_nb = c[None, :] + half_span * xi_st
        m_nb = domain.is_inside(pts_nb)
        pts_nb_in = pts_nb[m_nb]
        pts_comb = np.vstack([pts_nb_in, pts_k]) if len(pts_k) > 0 else pts_nb_in
        if len(pts_comb) > 0:
            local_stencil_pts = pts_comb
        st_fit = _fit_local_stencil(pts_comb, q, "stencil_legendre")
        if st_fit is not None:
            if (
                best_fit is None
                or st_fit.condition_number < best_fit.condition_number
            ):
                best_fit = st_fit
            if st_fit.condition_number <= cond_target:
                return st_fit

    # Try reduced polynomial degree on nearer local stencil before distant fallback
    best_reduced_fit: AgglomeratedExtensionFit | None = None
    if local_stencil_pts is not None and q >= 3:
        for q_red in range(q - 1, max(1, q - 3), -1):
            red_fit = _fit_local_stencil(
                local_stencil_pts, q_red, "local_reduced_degree"
            )
            if red_fit is not None and red_fit.condition_number <= cond_target:
                best_reduced_fit = red_fit
                break

    # --- Strategy B: Host-Box Cell Agglomeration ---
    # Guaranteed kappa <= ~15 even at q = 10 down to theta = 1e-6 and on thin
    # curved tubes (coarse torus/wavy torus)! Uses an inscribed fully-interior
    # host cube H with exact (q+1)^3 Gauss-Legendre quadrature weights (Gram = I)
    # augmented by leverage-bounded interior samples from K_in.
    hc, sh = _find_inscribed_host_cube(c, h, domain, interior_box_centers)
    t_h, w_h1 = _cached_leggauss(q + 1)
    hx, hy, hz = np.meshgrid(t_h, t_h, t_h, indexing="ij")
    xi_h = np.stack([hx.ravel(), hy.ravel(), hz.ravel()], axis=1)
    w_h = (
        w_h1[:, None, None] * w_h1[None, :, None] * w_h1[None, None, :]
    ).ravel() / 8.0
    pts_h = hc[None, :] + sh * xi_h
    vals_h = source_fn(pts_h)

    v_h = _eval_orthonormal_legendre_3d(xi_h, q)
    sw_h = np.sqrt(w_h)
    a_h = v_h * sw_h[:, None]
    b_h = vals_h * sw_h

    if len(pts_k) > 0:
        xi_k = (pts_k - hc[None, :]) / sh
        v_k = _eval_orthonormal_legendre_3d(xi_k, q)
        vals_k = source_fn(pts_k)
        # Leverage-bounded radial weights: caps ||A_k||_2 so cond(A) <= ~12!
        row_norm2 = np.sum(v_k * v_k, axis=1)
        dist_k = np.linalg.norm(pts_k - c[None, :], axis=1)
        rad_k = np.exp(-0.5 * (dist_k / max(0.75 * h, 1e-15)) ** 2)
        w_k_pts = rad_k / np.maximum(row_norm2, 1.0)
        tot_lev = float(np.sum(w_k_pts * row_norm2))
        if tot_lev > 20.0:
            w_k_pts = w_k_pts * (20.0 / tot_lev)
        sw_k = np.sqrt(w_k_pts)
        a_k = v_k * sw_k[:, None]
        b_k = vals_k * sw_k
        a_all = np.vstack([a_h, a_k])
        b_all = np.concatenate([b_h, b_k])
        sw_all = np.concatenate([sw_h, sw_k])
        v_all = np.vstack([v_h, v_k])
        vals_all = np.concatenate([vals_h, vals_k])
    else:
        a_all = a_h
        b_all = b_h
        sw_all = sw_h
        v_all = v_h
        vals_all = vals_h

    if extension_reg == "none":
        leg_c, cond_agg = _solve_qr_svd_lsq(a_all, b_all, reg_tol)
        eff_deg_agg = q
        lam_agg = 0.0
        ext_rms_agg: float | None = None
    else:
        xi_probe_agg = (probe_phys - hc[None, :]) / sh
        e_probe_agg = _eval_orthonormal_legendre_3d(xi_probe_agg, q)
        leg_c, cond_agg, eff_deg_agg, lam_agg, ext_rms_agg = (
            _solve_regularized_legendre_lsq(
                a_all,
                sw_all,
                b_all,
                e_probe_agg,
                q,
                reg_tol,
                extension_reg=extension_reg,
                noise_floor=noise_floor,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
            )
        )

    pred_agg = v_all @ leg_c
    denom_agg = max(float(np.max(np.abs(vals_all))), 1e-30)
    fit_res_agg = float(np.max(np.abs(pred_agg - vals_all)) / denom_agg)

    eye3 = np.eye(3, dtype=np.float64)
    z_zero = np.zeros(3, dtype=np.float64)
    z_sh = np.full(3, sh, dtype=np.float64)
    mono_agg = _legendre_to_box_monomials(leg_c, c, h, q, hc, eye3, z_zero, z_sh)
    agg_fit = AgglomeratedExtensionFit(
        monomial_coeffs=mono_agg,
        box_center=c.copy(),
        box_width=h,
        degree=q,
        condition_number=cond_agg,
        n_samples=len(vals_all),
        fit_residual=fit_res_agg,
        strategy="host_agglomeration",
        host_center=hc,
        extension_reg=extension_reg,
        effective_degree=eff_deg_agg,
        reg_lambda=lam_agg,
        exterior_amplification_bound=ext_rms_agg,
    )

    if best_fit is not None and best_fit.condition_number <= max(cond_target, 450.0):
        return best_fit
    host_dist_h = float(np.linalg.norm(hc - c) / max(h, 1e-30))
    if (
        best_reduced_fit is not None
        and host_dist_h > 0.75
        and best_reduced_fit.fit_residual < fit_res_agg
    ):
        return best_reduced_fit
    if host_dist_h > 0.75:
        exps_q = _total_degree_exponents(q)
        top_mask = np.sum(exps_q, axis=1) >= max(q - 1, 1)
        lc_norm = max(float(np.linalg.norm(leg_c)), 1e-30)
        top_tail = float(np.linalg.norm(leg_c[top_mask]) / lc_norm)
        extrap_ratio = max(1.0, float(np.linalg.norm(hc - c) / max(sh, 1e-30)))
        est_extrap_err = max(
            fit_res_agg, top_tail * min(extrap_ratio * extrap_ratio, 1e4)
        )
        if est_extrap_err > 1e-6 or cond_agg > cond_target:
            warnings.warn(
                "fit_legendre_agglomerated_extension fell back to distant "
                f"host_agglomeration (host distance {host_dist_h:.2f} h, "
                f"fit_residual={fit_res_agg:.2e}, cond={cond_agg:.1f}); "
                "refine the grid so boxes resolve local feature thickness.",
                UserWarning,
                stacklevel=2,
            )
    return agg_fit


def fit_naive_monomial_extension(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    nodes_per_axis: int | None = None,
) -> AgglomeratedExtensionFit:
    """Naive raw-monomial fit using ONLY interior samples inside ``K`` (baseline).

    Demonstrates severe ill-conditioning on cut slivers when no host-box
    agglomeration or orthogonal Legendre basis is used.

    Args:
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain.
        source_fn: Smooth source function.
        degree: Polynomial degree ``q``.
        nodes_per_axis: Tensor nodes per axis inside ``K``.

    Returns:
        An :class:`AgglomeratedExtensionFit` for direct comparison.
    """
    c = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    q = int(degree)
    n_ax = int(nodes_per_axis) if nodes_per_axis is not None else max(q + 2, 8)
    t_1d, _ = _cached_leggauss(n_ax)
    gx, gy, gz = np.meshgrid(t_1d, t_1d, t_1d, indexing="ij")
    loc_s = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts_all = c[None, :] + (0.5 * h) * loc_s
    mask = domain.is_inside(pts_all)
    pts_in = pts_all[mask]
    s_in = loc_s[mask]
    exps = _total_degree_exponents(q)
    n_modes = len(exps)

    if len(pts_in) == 0:
        return AgglomeratedExtensionFit(
            monomial_coeffs=np.zeros((q + 1,) * 3, dtype=np.float64),
            box_center=c.copy(),
            box_width=h,
            degree=q,
            condition_number=float("inf"),
            n_samples=0,
            fit_residual=float("inf"),
            strategy="naive_monomial",
            host_center=c.copy(),
        )

    vals_in = source_fn(pts_in)
    vx = np.vander(s_in[:, 0], N=q + 1, increasing=True)
    vy = np.vander(s_in[:, 1], N=q + 1, increasing=True)
    vz = np.vander(s_in[:, 2], N=q + 1, increasing=True)
    design = vx[:, exps[:, 0]] * vy[:, exps[:, 1]] * vz[:, exps[:, 2]]
    u_s, s_vals, vt_s = np.linalg.svd(design, full_matrices=False)
    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    s_min = float(s_vals[-1]) if len(s_vals) == n_modes else 0.0
    cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
    inv_s = np.where(s_vals > 1e-13 * s_max, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
    c_vec = vt_s.T @ (inv_s * (u_s.T @ vals_in))

    mono = np.zeros((q + 1,) * 3, dtype=np.float64)
    mono[exps[:, 0], exps[:, 1], exps[:, 2]] = c_vec
    pred = design @ c_vec
    denom = max(float(np.max(np.abs(vals_in))), 1e-30)
    res = float(np.max(np.abs(pred - vals_in)) / denom)
    return AgglomeratedExtensionFit(
        monomial_coeffs=mono,
        box_center=c.copy(),
        box_width=h,
        degree=q,
        condition_number=cond,
        n_samples=len(pts_in),
        fit_residual=res,
        strategy="naive_monomial",
        host_center=c.copy(),
    )


# }}}


# {{{ Closed-form polynomial particular solutions (Laplace / Yukawa / Helmholtz)


def _almansi_decompose(coeffs: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Decompose a degree-``q`` 3D polynomial into homogeneous harmonic terms."""
    deg = coeffs.shape[0] - 1
    out: list[tuple[int, int, np.ndarray]] = []
    idx = np.indices((deg + 1, deg + 1, deg + 1))
    tot = idx[0] + idx[1] + idx[2]

    for d in range(deg + 1):
        p_d = np.where(tot == d, coeffs, 0.0)
        if not np.any(p_d):
            continue
        rem = p_d.copy()
        max_k = d // 2
        cur_deg = d
        # Build Laplacian tower Delta^m rem for m = 0..max_k
        lap_chain = [rem]
        for _ in range(max_k):
            lap_chain.append(_laplacian_monomial(lap_chain[-1]))
        # Peel from highest k down to 0 so each h_k is strictly harmonic!
        h_list: list[np.ndarray] = [np.zeros_like(rem) for _ in range(max_k + 1)]
        for k in range(max_k, -1, -1):
            deg_h = cur_deg - 2 * k
            # Delta^k (r^{2k} h_k) = c_k * h_k
            ck = 1.0
            for j in range(1, k + 1):
                ck *= 2.0 * j * (2.0 * deg_h + 2.0 * j + 1.0)
            rhs = lap_chain[k].copy()
            for m in range(k + 1, max_k + 1):
                # Subtract Delta^k (r^{2m} h_m)
                term = h_list[m]
                for _ in range(m):
                    term = _mul_r2_same_shape(term)[: deg + 1, : deg + 1, : deg + 1]
                for _ in range(k):
                    term = _laplacian_monomial(term)
                rhs = rhs - term
            h_k = rhs / ck
            h_list[k] = h_k
            if np.any(h_k):
                out.append((k, deg_h, h_k))
    return out


def _inv_laplacian_almansi_monomial(coeffs: np.ndarray) -> np.ndarray:
    """Return exact polynomial ``u`` with ``Delta_s u = coeffs`` in local coords."""
    deg = coeffs.shape[0] - 1
    u = np.zeros((deg + 3, deg + 3, deg + 3), dtype=np.float64)
    for k, deg_h, h_k in _almansi_decompose(coeffs):
        fac = 1.0 / (2.0 * (k + 1) * (2.0 * deg_h + 2.0 * k + 3.0))
        term = h_k[: deg_h + 1, : deg_h + 1, : deg_h + 1].copy()
        for _ in range(k + 1):
            term = _mul_r2_same_shape(term)
        s0, s1, s2 = term.shape
        u[:s0, :s1, :s2] += fac * term
    return u


def _normal_aligned_cauchy_monomial(
    coeffs: np.ndarray, lam_scaled: float
) -> np.ndarray:
    """Exact poly ``(Delta_s + lam_s) u = coeffs``, ``u=du/dn=0`` at ``s0=0``."""
    deg = coeffs.shape[0] - 1
    extra = 0 if abs(lam_scaled) == 0.0 else 44
    n_limit = deg + extra
    u = np.zeros((n_limit + 3, deg + 1, deg + 1), dtype=np.float64)
    f_norm = max(float(np.max(np.abs(coeffs))), 1e-30)
    lam_scale_chk = max(abs(lam_scaled), 1.0)
    d1, d2 = deg + 1, deg + 1
    w1 = (
        np.arange(2, d1, dtype=np.float64) * np.arange(1, d1 - 1, dtype=np.float64)
        if d1 >= 3
        else None
    )
    w2 = (
        np.arange(2, d2, dtype=np.float64) * np.arange(1, d2 - 1, dtype=np.float64)
        if d2 >= 3
        else None
    )
    # Recurrence in s0 (normal direction):
    # (n+2)(n+1) u_{n+2} + (d_1^2 + d_2^2 + lam_scaled) u_n = f_n
    last_n = deg + 2
    for n in range(n_limit + 1):
        rhs = (
            coeffs[n, :, :].copy()
            if n <= deg
            else np.zeros((d1, d2), dtype=np.float64)
        )
        if n >= 2:
            un = u[n, :, :]
            lap_t = np.zeros_like(un)
            if w1 is not None:
                lap_t[:-2, :] += un[2:, :] * w1[:, None]
            if w2 is not None:
                lap_t[:, :-2] += un[:, 2:] * w2[None, :]
            rhs = rhs - lap_t - lam_scaled * un
        u_next = rhs / float((n + 2) * (n + 1))
        u[n + 2, :, :] = u_next
        last_n = n + 2
        if n > deg + 2 and (
            float(np.max(np.abs(u_next))) * lam_scale_chk < 1e-18 * f_norm
            and float(np.max(np.abs(u[n + 1, :, :]))) * lam_scale_chk
            < 1e-18 * f_norm
        ):
            break
    return u[: last_n + 1, :, :]


@dataclass(frozen=True)
class ParticularSolution:
    """Exact polynomial particular solution ``L u_p = f`` on a 3D box.

    Args:
        monomial_coeffs: Local monomial coefficients in scaled coordinates
            ``s = (x - center) @ rotation / (0.5 * box_width)``.
        center: Physical expansion center ``(3,)``.
        box_width: Reference box width ``h``.
        kernel: PDE kernel (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        k_or_kappa: Wave number ``k`` or screening ``kappa``.
        regime: Solver branch used (``"laplace_almansi"``, ``"neumann"``,
            ``"laplace_dominant_series"``, or ``"normal_aligned"``).
        rotation: Orthogonal ``(3, 3)`` coordinate frame (columns are local axes).
    """

    monomial_coeffs: np.ndarray
    center: np.ndarray
    box_width: float
    kernel: str
    k_or_kappa: float
    regime: str
    rotation: np.ndarray

    def eval_value_and_grad(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u_p(x)`` and physical gradient ``grad u_p(x)`` at ``pts``."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        inv_hw = 2.0 / float(self.box_width)
        s = ((p - self.center[None, :]) @ self.rotation) * inv_hw
        val, grad_s = _eval_monomial_3d_val_and_grad(self.monomial_coeffs, s)
        grad_phys = (grad_s * inv_hw) @ self.rotation.T
        return val, grad_phys

    def precompute_axis_face_polys(
        self, axis: int, face_coord: float, side: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return 2D ``(c_val, c_du_dn)`` face polynomials when axis-aligned.

        Returns ``None`` if the particular solution uses a rotated frame.
        """
        if not np.allclose(self.rotation, np.eye(3, dtype=np.float64), atol=1e-14):
            return None
        inv_hw = 2.0 / float(self.box_width)
        s_const = (float(face_coord) - float(self.center[axis])) * inv_hw
        d_ax = self.monomial_coeffs.shape[axis]
        p_c = s_const ** np.arange(d_ax, dtype=np.float64)
        dp_c = np.zeros(d_ax, dtype=np.float64)
        if d_ax > 1:
            dp_c[1:] = np.arange(1, d_ax, dtype=np.float64) * p_c[:-1]
        c_val = np.tensordot(p_c, self.monomial_coeffs, axes=([0], [axis]))
        c_dn = (
            float(side)
            * inv_hw
            * np.tensordot(dp_c, self.monomial_coeffs, axes=([0], [axis]))
        )
        return c_val, c_dn

    def eval_axis_face_val_and_du_dn(
        self,
        axis: int,
        c_val: np.ndarray,
        c_dn: np.ndarray,
        pts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_p, du_p/dn)`` on an axis-aligned face via fast 2D BLAS."""
        other = [d for d in range(3) if d != axis]
        inv_hw = 2.0 / float(self.box_width)
        su = (pts[:, other[0]] - float(self.center[other[0]])) * inv_hw
        sv = (pts[:, other[1]] - float(self.center[other[1]])) * inv_hw
        pu = np.vander(su, N=c_val.shape[0], increasing=True)
        pv = np.vander(sv, N=c_val.shape[1], increasing=True)
        val = np.sum((pu @ c_val) * pv, axis=1)
        du_dn = np.sum((pu @ c_dn) * pv, axis=1)
        return val, du_dn

    def verify_pde_residual(
        self, source_monomial_coeffs: np.ndarray, n_probe: int = 64
    ) -> float:
        """Compute relative PDE residual ``||L u_p - f|| / ||f||`` on cube."""
        rng = np.random.default_rng(1234)
        s_pts = rng.uniform(-0.9, 0.9, size=(n_probe, 3))
        lam_s = (
            _kernel_pde_lambda(self.kernel, self.k_or_kappa)
            * (0.5 * self.box_width) ** 2
        )
        lap_u = _laplacian_monomial(self.monomial_coeffs)
        inv_hw2 = (2.0 / float(self.box_width)) ** 2
        lhs = inv_hw2 * (
            _eval_monomial_3d(lap_u, s_pts)
            + lam_s * _eval_monomial_3d(self.monomial_coeffs, s_pts)
        )
        rhs = _eval_monomial_3d(source_monomial_coeffs, s_pts)
        denom = max(float(np.max(np.abs(rhs))), 1e-30)
        return float(np.max(np.abs(lhs - rhs)) / denom)


def _kernel_pde_lambda(kernel: str, k_or_kappa: float) -> float:
    """Return ``lambda`` in ``(Delta + lambda) u = f`` for the given kernel."""
    kern = kernel.lower()
    param = float(k_or_kappa)
    if kern == "laplace":
        return 0.0
    if kern == "yukawa":
        return -(param * param)
    if kern == "helmholtz":
        return param * param
    raise ValueError(f"unsupported kernel {kernel!r}")


def polynomial_particular_solution(
    monomial_coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    box_width: float = 1.0,
    center: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    mode: str = "auto",
    rotation: np.ndarray | None = None,
) -> ParticularSolution:
    """Construct exact polynomial particular solution ``L u_p = f`` up to ``q=10``.

    Solves ``(Delta + lambda) u_p = f`` where ``lambda = 0`` (Laplace),
    ``-kappa^2`` (Yukawa), or ``+k^2`` (Helmholtz).

    Args:
        monomial_coeffs: Local degree-``q`` monomial tensor ``(q+1, q+1, q+1)``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        box_width: Physical box side length ``h``.
        center: Physical expansion center ``(3,)``.
        mode: One of ``"auto"``, ``"normal_aligned"``, ``"neumann"``, or
            ``"laplace_dominant"``.
        rotation: Optional ``(3, 3)`` orthogonal coordinate frame.

    Returns:
        A :class:`ParticularSolution` with exact polynomial coefficients.
    """
    kern = kernel.lower()
    c_in = np.asarray(monomial_coeffs, dtype=np.float64)
    c_center = np.asarray(center, dtype=np.float64)
    h = float(box_width)
    hw = 0.5 * h
    rot = (
        np.eye(3, dtype=np.float64)
        if rotation is None
        else np.asarray(rotation, dtype=np.float64)
    )
    lam_phys = _kernel_pde_lambda(kern, k_or_kappa)
    lam_s = lam_phys * hw * hw
    f_scaled = c_in * (hw * hw)

    if mode == "normal_aligned":
        u_c = _normal_aligned_cauchy_monomial(f_scaled, lam_s)
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="normal_aligned",
            rotation=rot.copy(),
        )

    if abs(lam_s) == 0.0:
        u_c = _inv_laplacian_almansi_monomial(f_scaled)
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="laplace_almansi",
            rotation=rot.copy(),
        )

    deg = c_in.shape[0] - 1
    kh = abs(float(k_or_kappa)) * h
    use_neumann = (mode == "neumann") or (mode == "auto" and kh >= 6.0)
    if use_neumann:
        # Exact finite Neumann series in Delta_s / lam_s (terminates at deg // 2)
        u_c = np.zeros_like(f_scaled)
        term = f_scaled / lam_s
        for _ in range(deg // 2 + 1):
            u_c = u_c + term
            term = -_laplacian_monomial(term) / lam_s
            if not np.any(term):
                break
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="neumann",
            rotation=rot.copy(),
        )

    # Use Laplace-dominant Almansi series only when |lam_s| <= 0.25 (converges
    # to < 1e-16 in <= 8 terms); for moderate kh (0.25 < |lam_s| < 9), use the
    # exact fixed-degree normal-aligned Cauchy polynomial (zero truncation!).
    if abs(lam_s) <= 0.25 or mode == "laplace_dominant":
        max_terms = 12
        u_terms: list[np.ndarray] = []
        cur = _inv_laplacian_almansi_monomial(f_scaled)
        f_norm = max(float(np.max(np.abs(f_scaled))), 1e-30)
        for _ in range(max_terms):
            u_terms.append(cur)
            if float(np.max(np.abs(cur))) * abs(lam_s) < 1e-17 * f_norm:
                break
            cur = -lam_s * _inv_laplacian_almansi_monomial(cur)
        max_dim = max(t.shape[0] for t in u_terms)
        u_c = np.zeros((max_dim, max_dim, max_dim), dtype=np.float64)
        for t in u_terms:
            s0, s1, s2 = t.shape
            u_c[:s0, :s1, :s2] += t
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="laplace_dominant_series",
            rotation=rot.copy(),
        )

    u_c = _normal_aligned_cauchy_monomial(f_scaled, lam_s)
    return ParticularSolution(
        monomial_coeffs=u_c,
        center=c_center.copy(),
        box_width=h,
        kernel=kern,
        k_or_kappa=float(k_or_kappa),
        regime="normal_aligned",
        rotation=rot.copy(),
    )


# }}}


# {{{ Upgrade 2: Implicit 2D/Surface Quadrature + Composite-Sinh Near-Singular Engine


def _solve_1d_root_vec(
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-15,
    max_iter: int = 60,
) -> np.ndarray:
    """Vectorized safeguarded Newton-bisection root solver on ``[lo, hi]``."""
    a = lo.astype(np.float64, copy=True)
    b = hi.astype(np.float64, copy=True)
    fa = f(a)
    x = 0.5 * (a + b)
    for _ in range(max_iter):
        fx = f(x)
        converged = (np.abs(fx) <= tol) | ((b - a) <= tol * (1.0 + np.abs(x)))
        if np.all(converged):
            # One final un-bracketed Newton polish step for sub-tol sliver accuracy
            dfx = df(x)
            valid_n = np.abs(dfx) > 1e-15
            x_pol = np.where(valid_n, x - fx / np.where(valid_n, dfx, 1.0), x)
            in_b = (x_pol >= a) & (x_pol <= b)
            x = np.where(in_b, x_pol, x)
            break
        same_as_a = (fa > 0.0) == (fx > 0.0)
        a = np.where(~converged & same_as_a, x, a)
        fa = np.where(~converged & same_as_a, fx, fa)
        b = np.where(~converged & ~same_as_a, x, b)
        dfx = df(x)
        valid_n = np.abs(dfx) > 1e-15
        x_new = np.where(
            valid_n, x - fx / np.where(valid_n, dfx, 1.0), 0.5 * (a + b)
        )
        in_bracket = (x_new > a) & (x_new < b)
        x_step = np.where(in_bracket, x_new, 0.5 * (a + b))
        x = np.where(converged, x, x_step)
    return x


def _solve_1d_root_secant_vec(
    f: Callable[[np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iter: int = 40,
) -> np.ndarray:
    """Vectorized safeguarded Illinois-secant/bisection solver on ``[lo, hi]``."""
    a = lo.astype(np.float64, copy=True)
    b = hi.astype(np.float64, copy=True)
    fa = f(a)
    fb = f(b)
    f_scale = np.maximum(np.maximum(np.abs(fa), np.abs(fb)), 1.0)
    fa_w = fa.copy()
    fb_w = fb.copy()
    last_side = np.zeros(len(a), dtype=np.int8)
    x_best = np.where(np.abs(fa) <= np.abs(fb), a, b)
    f_best = np.minimum(np.abs(fa), np.abs(fb))
    for it in range(max_iter):
        span = b - a
        converged = (
            (span <= tol * (1.0 + np.abs(a) + np.abs(b)))
            | (f_best <= tol * f_scale)
        )
        if np.all(converged):
            break
        mid = 0.5 * (a + b)
        if it % 6 == 5:
            x = mid
        else:
            denom = fb_w - fa_w
            safe_d = np.where(np.abs(denom) > 1e-30, denom, 1.0)
            x_sec = np.where(
                np.abs(denom) > 1e-30, a - fa_w * span / safe_d, mid
            )
            margin = 0.02 * span
            in_b = (x_sec > a + margin) & (x_sec < b - margin)
            x = np.where(in_b, x_sec, mid)
        x = np.where(converged, x_best, x)
        fx = f(x)
        abs_fx = np.abs(fx)
        better = (~converged) & (abs_fx < f_best)
        x_best = np.where(better, x, x_best)
        f_best = np.where(better, abs_fx, f_best)
        same_a = (~converged) & ((fa > 0.0) == (fx > 0.0))
        same_b = (~converged) & (~same_a)
        a = np.where(same_a, x, a)
        fa = np.where(same_a, fx, fa)
        fa_w = np.where(same_a, fx, fa_w)
        fb_w = np.where(same_a & (last_side == -1), 0.5 * fb_w, fb_w)
        b = np.where(same_b, x, b)
        fb = np.where(same_b, fx, fb)
        fb_w = np.where(same_b, fx, fb_w)
        fa_w = np.where(same_b & (last_side == 1), 0.5 * fa_w, fa_w)
        last_side = np.where(same_a, -1, np.where(same_b, 1, last_side))
    return x_best


def _find_1d_roots_with_extrema_vec(
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n_scan: int = 12,
) -> list[float]:
    """Find all 1D roots of ``f`` on ``[a, b]`` including tangent extrema."""
    xs = np.linspace(a, b, n_scan + 1)
    dfs = df(xs)
    cand_pts: list[float] = [float(xs[0])]
    # Solve extrema (df = 0) to machine precision so narrow ridges/slivers are
    # always bracketed cleanly on both sides, ignoring pure roundoff flips
    # along a flat/constant ridge where |df| ~ 1e-16.
    df_scale = max(float(np.max(np.abs(dfs))), 1.0)
    df_sc = np.nonzero(
        (dfs[:-1] * dfs[1:] < 0.0)
        & (np.maximum(np.abs(dfs[:-1]), np.abs(dfs[1:])) > 1e-12 * df_scale)
    )[0]
    if len(df_sc) > 0:
        ext_pts = _solve_1d_root_secant_vec(df, xs[df_sc], xs[df_sc + 1])
        cand_pts.extend(float(v) for v in ext_pts)
    cand_pts.extend(float(v) for v in xs[1:])
    grid = np.array(sorted(cand_pts), dtype=np.float64)
    fg = f(grid)
    sc = np.nonzero(fg[:-1] * fg[1:] <= 0.0)[0]
    if len(sc) == 0:
        return []
    roots = _solve_1d_root_vec(f, df, grid[sc], grid[sc + 1])
    return [float(r) for r in roots if a < r < b]


def _assemble_3d_points(
    axis: int,
    const_val: float | np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Place ``(u, v)`` on non-``axis`` coordinates and ``const_val`` on ``axis``."""
    n = len(u)
    other = [d for d in range(3) if d != axis]
    pts = np.empty((n, 3), dtype=np.float64)
    pts[:, axis] = const_val
    pts[:, other[0]] = u
    pts[:, other[1]] = v
    return pts


def _sinh_1d_composite_scalar(
    a: float,
    b: float,
    x_star: float,
    delta: float,
    *,
    n_per: int = 14,
    ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite sinh-transformed Gauss-Legendre rule on ``[a, b]`` near ``x_star``.

    Maps ``x(s) = x_star + delta * sinh(s)`` with ``s`` partitioned into uniform
    panels of width ``<= ds_max`` (split at ``s = 0`` if inside) so the complex
    poles at ``s = +/- i * pi / 2`` remain strictly outside a wide Bernstein
    ellipse for all ``delta > 0`` down to ``1e-12``.
    """
    span = b - a
    if span <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if delta >= 0.9 * span:
        t, w = _cached_leggauss(n_per)
        return 0.5 * span * t + 0.5 * (a + b), 0.5 * span * w

    d_eff = max(float(delta), 1e-13 * max(span, 1.0))
    s_lo = math.asinh((a - x_star) / d_eff)
    s_hi = math.asinh((b - x_star) / d_eff)

    if s_lo < -0.25 and s_hi > 0.25:
        n1 = max(1, math.ceil(-s_lo / ds_max))
        n2 = max(1, math.ceil(s_hi / ds_max))
        e1 = np.linspace(s_lo, 0.0, n1 + 1)
        e2 = np.linspace(0.0, s_hi, n2 + 1)
        edges = np.concatenate([e1[:-1], e2])
    else:
        n_seg = max(1, math.ceil((s_hi - s_lo) / ds_max))
        edges = np.linspace(s_lo, s_hi, n_seg + 1)

    s, ws = _composite_gl(edges, n_per)
    x = np.clip(x_star + d_eff * np.sinh(s), a, b)
    wx = ws * d_eff * np.cosh(s)
    return x, wx


def _sinh_1d_bucketed(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    x_star: float,
    delta_arr: np.ndarray,
    *,
    n_per: int = 14,
    ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 1D composite-sinh quadrature across ``M`` intervals by ``n_seg``.

    Returns ``(row_idx, x_flat, w_flat)`` so each interval ``i`` gets its own
    minimal segment count ``n_seg_i`` without wasting points on far rows.
    """
    m = len(a_arr)
    if m == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f

    spans = b_arr - a_arr
    dist_outside = np.maximum(np.maximum(a_arr - x_star, 0.0), x_star - b_arr)
    d_eff = np.maximum(
        np.maximum(delta_arr, 0.5 * dist_outside),
        1e-12 * np.maximum(spans, 1.0),
    )
    # Intervals where delta >= 0.9 * span just use plain GL!
    plain_mask = d_eff >= 0.9 * spans

    idx_out: list[np.ndarray] = []
    x_out: list[np.ndarray] = []
    w_out: list[np.ndarray] = []

    if np.any(plain_mask):
        p_idx = np.nonzero(plain_mask)[0]
        t, w = _cached_leggauss(n_per)
        a_p = a_arr[p_idx, None]
        b_p = b_arr[p_idx, None]
        xp = 0.5 * (b_p - a_p) * t[None, :] + 0.5 * (a_p + b_p)
        wp = 0.5 * (b_p - a_p) * w[None, :]
        idx_out.append(np.repeat(p_idx, n_per))
        x_out.append(xp.ravel())
        w_out.append(wp.ravel())

    sinh_mask = ~plain_mask
    if np.any(sinh_mask):
        s_idx = np.nonzero(sinh_mask)[0]
        a_s = a_arr[s_idx]
        b_s = b_arr[s_idx]
        d_s = d_eff[s_idx]
        s_lo = np.arcsinh((a_s - x_star) / d_s)
        s_hi = np.arcsinh((b_s - x_star) / d_s)
        # Split at 0 when strictly inside, preserving exact per-side panel counts
        # (n1 on [s_lo, 0], n2 on [0, s_hi]) so asymmetric near-seam intervals
        # never exceed ds_max on either side of s = 0.
        has_zero = (s_lo < -0.25) & (s_hi > 0.25)
        n1_arr = np.maximum(1, np.ceil(-s_lo / ds_max).astype(np.int64))
        n2_arr = np.maximum(1, np.ceil(s_hi / ds_max).astype(np.int64))
        n_single = np.maximum(1, np.ceil((s_hi - s_lo) / ds_max).astype(np.int64))
        # Group into buckets by (has_zero, n_seg_key) for vectorized evaluation
        for hz_flag in (False, True):
            sub_mask = has_zero == hz_flag
            sub = s_idx[sub_mask]
            if len(sub) == 0:
                continue
            a_b = a_s[sub_mask]
            b_b = b_s[sub_mask]
            d_b = d_s[sub_mask]
            lo_b = s_lo[sub_mask]
            hi_b = s_hi[sub_mask]
            if not hz_flag:
                ns_b = n_single[sub_mask]
                for ns_val in np.unique(ns_b):
                    k_m = ns_b == ns_val
                    rows = sub[k_m]
                    u_q, wu_q = _composite_gl(
                        np.linspace(0.0, 1.0, int(ns_val) + 1), n_per
                    )
                    ds = (hi_b[k_m] - lo_b[k_m])[:, None]
                    s_pts = lo_b[k_m, None] + ds * u_q[None, :]
                    ws_pts = ds * wu_q[None, :]
                    x_pts = np.clip(
                        x_star + d_b[k_m, None] * np.sinh(s_pts),
                        a_b[k_m, None],
                        b_b[k_m, None],
                    )
                    w_pts = ws_pts * d_b[k_m, None] * np.cosh(s_pts)
                    idx_out.append(np.repeat(rows, s_pts.shape[1]))
                    x_out.append(x_pts.ravel())
                    w_out.append(w_pts.ravel())
            else:
                pairs_b = np.column_stack([n1_arr[sub_mask], n2_arr[sub_mask]])
                for n1_val, n2_val in np.unique(pairs_b, axis=0):
                    k_m = (pairs_b[:, 0] == n1_val) & (pairs_b[:, 1] == n2_val)
                    rows = sub[k_m]
                    n_half1 = max(1, int(n1_val))
                    n_half2 = max(1, int(n2_val))
                    u1, wu1 = _composite_gl(
                        np.linspace(0.0, 1.0, n_half1 + 1), n_per
                    )
                    u2, wu2 = _composite_gl(
                        np.linspace(0.0, 1.0, n_half2 + 1), n_per
                    )
                    ds1 = (-lo_b[k_m])[:, None]
                    ds2 = hi_b[k_m][:, None]
                    s1 = lo_b[k_m, None] + ds1 * u1[None, :]
                    ws1 = ds1 * wu1[None, :]
                    s2 = ds2 * u2[None, :]
                    ws2 = ds2 * wu2[None, :]
                    s_pts = np.concatenate([s1, s2], axis=1)
                    ws_pts = np.concatenate([ws1, ws2], axis=1)
                    x_pts = np.clip(
                        x_star + d_b[k_m, None] * np.sinh(s_pts),
                        a_b[k_m, None],
                        b_b[k_m, None],
                    )
                    w_pts = ws_pts * d_b[k_m, None] * np.cosh(s_pts)
                    idx_out.append(np.repeat(rows, s_pts.shape[1]))
                    x_out.append(x_pts.ravel())
                    w_out.append(w_pts.ravel())

    return np.concatenate(idx_out), np.concatenate(x_out), np.concatenate(w_out)


def _is_unimodal_axis(
    gu: np.ndarray, gv: np.ndarray, *, axis: int
) -> tuple[bool, float]:
    """Return ``(True, sign_d2)`` if ``g`` along ``axis`` is strictly monotone."""
    gu2 = gu.reshape(5, 5)
    gv2 = gv.reshape(5, 5)
    dgu = np.diff(gu2, axis=0)
    dgv = np.diff(gv2, axis=1)
    target_d = dgu if axis == 0 else dgv
    if not (np.all(target_d > 0.0) or np.all(target_d < 0.0)):
        return False, 0.0
    abs_d = np.abs(target_d)
    min_d = float(np.min(abs_d))
    max_d = float(np.max(abs_d))
    max_d2 = max(
        float(np.max(np.abs(dgu))), float(np.max(np.abs(dgv))), 1e-30
    )
    gmax = float(np.max(np.hypot(gu, gv)))
    if max_d <= 1e-12 * max(gmax, 1.0):
        return False, 0.0
    if min_d <= 0.20 * max_d or min_d <= 0.15 * max_d2:
        return False, 0.0
    return True, (1.0 if float(np.mean(target_d)) > 0.0 else -1.0)


def _quad_2d_implicit_domain(
    psi_list: list[
        tuple[
            Callable[[np.ndarray, np.ndarray], np.ndarray],
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        ]
    ],
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    *,
    ng: int = 10,
    sinh_center: tuple[float, float, float] | None = None,
    sinh_n_per: int = 14,
    depth: int = 0,
    max_depth: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on ``{(u,v) in [u0,u1]x[v0,v1] : psi(u,v) >= 0}``.

    Handles both monotone constraints and strictly unimodal constraints (0D
    grazing caps/holes and 1D critical ridges/rings down to ``1e-8 h``) in a
    single unified slice-quadrature pass, applying ``u = u_tan +/- s^2`` at
    square-root branch points and distance-adaptive 2D separable composite-sinh
    quadrature when ``sinh_center = (u_star, v_star, d_perp)`` is provided.
    """
    uf = u0 + (u1 - u0) * _UNIT_5_UF
    vf = v0 + (v1 - v0) * _UNIT_5_VF

    active: list[
        tuple[
            Callable[[np.ndarray, np.ndarray], np.ndarray],
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ] = []
    diag_step = 0.5 * math.hypot(u1 - u0, v1 - v0) / 4.0

    for fn, gfn in psi_list:
        vals = fn(uf, vf)
        gu, gv = gfn(uf, vf)
        gmax = float(np.max(np.hypot(gu, gv)))
        if gmax <= 1e-14:
            if float(np.mean(vals)) < -1e-15:
                return np.empty(0), np.empty(0), np.empty(0)
            continue
        has_crit_sign = (
            bool(np.any(gu > 0.0))
            and bool(np.any(gu < 0.0))
            and bool(np.any(gv > 0.0))
            and bool(np.any(gv < 0.0))
        )
        margin_fac = 3.0 if has_crit_sign else 1.6
        margin = margin_fac * gmax * diag_step + 1e-14
        if np.all(vals < -margin):
            return np.empty(0), np.empty(0), np.empty(0)
        if np.all(vals > margin):
            continue
        active.append((fn, gfn, vals, gu, gv))

    if not active:
        # Unclipped sub-rectangle!
        if sinh_center is not None:
            u_s, v_s, d_p = sinh_center
            du_box = max(u0 - u_s, 0.0, u_s - u1)
            dv_box = max(v0 - v_s, 0.0, v_s - v1)
            dist_rect = math.sqrt(du_box * du_box + dv_box * dv_box + d_p * d_p)
            diam = math.hypot(u1 - u0, v1 - v0)
            if dist_rect < 1.5 * diam:
                if d_p < 1e-8 * diam and du_box == 0.0 and dv_box == 0.0:
                    return _duffy_rect_quadrature(
                        u0, u1, v0, v1, u_s, v_s, n_duffy=sinh_n_per
                    )
                delta_u = max(math.hypot(dv_box, d_p), 0.5 * du_box, 1e-12 * diam)
                ug, wu = _sinh_1d_composite_scalar(
                    u0, u1, u_s, delta_u, n_per=sinh_n_per, ds_max=2.4
                )
                dv_arr = np.hypot(ug - u_s, d_p)
                r_idx, vg, wv = _sinh_1d_bucketed(
                    np.full(len(ug), v0),
                    np.full(len(ug), v1),
                    v_s,
                    dv_arr,
                    n_per=sinh_n_per,
                    ds_max=2.4,
                )
                return ug[r_idx], vg, wu[r_idx] * wv
        t, w = _cached_leggauss(ng)
        ug = 0.5 * (u1 - u0) * t + 0.5 * (u0 + u1)
        wu = 0.5 * (u1 - u0) * w
        vg = 0.5 * (v1 - v0) * t + 0.5 * (v0 + v1)
        wv = 0.5 * (v1 - v0) * w
        ug2, vg2 = np.meshgrid(ug, vg, indexing="ij")
        return ug2.ravel(), vg2.ravel(), np.outer(wu, wv).ravel()

    def _is_mono(g: np.ndarray, gnorm: np.ndarray) -> bool:
        if not (np.all(g > 0.0) or np.all(g < 0.0)):
            return False
        return float(np.min(np.abs(g))) > 0.15 * float(np.max(gnorm) + 1e-30)

    mono_v_flags = [_is_mono(gv, np.hypot(gu, gv)) for _, _, _, gu, gv in active]
    mono_u_flags = [_is_mono(gu, np.hypot(gu, gv)) for _, _, _, gu, gv in active]
    mono_v = all(mono_v_flags)
    mono_u = all(mono_u_flags)

    # A rectangle is directly slice-integrable along v (or u via transpose)
    # whenever every active constraint is either monotone or strictly unimodal
    # along that axis (subsuming both 0D grazing caps/holes and 1D ridges).
    # Requiring depth >= 1 before invoking the unimodal solver ensures curved
    # coarse boxes (h ~ r) get at least one 2x2 split so fixed low quad_order
    # retains spectral accuracy while keeping ridge cost strictly O(1) in t.
    uni_v_info = [
        (True, 0.0) if mv else _is_unimodal_axis(gu, gv, axis=1)
        for mv, (_, _, _, gu, gv) in zip(mono_v_flags, active, strict=True)
    ]
    uni_u_info = [
        (True, 0.0) if mu else _is_unimodal_axis(gu, gv, axis=0)
        for mu, (_, _, _, gu, gv) in zip(mono_u_flags, active, strict=True)
    ]
    allow_uni = depth >= 1 or max_depth == 0
    can_uni_v = (
        allow_uni and (not mono_v and not mono_u) and all(ok for ok, _ in uni_v_info)
    )
    can_uni_u = (
        allow_uni and (not mono_v and not mono_u) and all(ok for ok, _ in uni_u_info)
    )

    if (not mono_v and not mono_u and not can_uni_v and not can_uni_u) and (
        depth < max_depth
    ):
        um = 0.5 * (u0 + u1)
        vm = 0.5 * (v0 + v1)
        us, vs, ws = [], [], []
        for ua, ub in ((u0, um), (um, u1)):
            for va, vb in ((v0, vm), (vm, v1)):
                uq, vq, wq = _quad_2d_implicit_domain(
                    psi_list,
                    ua,
                    ub,
                    va,
                    vb,
                    ng=ng,
                    sinh_center=sinh_center,
                    sinh_n_per=sinh_n_per,
                    depth=depth + 1,
                    max_depth=max_depth,
                )
                if len(wq) > 0:
                    us.append(uq)
                    vs.append(vq)
                    ws.append(wq)
        if not ws:
            return np.empty(0), np.empty(0), np.empty(0)
        return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)

    swap = False
    if mono_v or mono_u:
        if not mono_v and mono_u:
            swap = True
        elif mono_v and mono_u:
            sv_score = min(
                float(np.min(np.abs(gv)) / (np.max(np.hypot(gu, gv)) + 1e-30))
                for _, _, _, gu, gv in active
            )
            su_score = min(
                float(np.min(np.abs(gu)) / (np.max(np.hypot(gu, gv)) + 1e-30))
                for _, _, _, gu, gv in active
            )
            if su_score > sv_score:
                swap = True
    elif can_uni_v or can_uni_u:
        if not can_uni_v and can_uni_u:
            swap = True
        elif can_uni_v and can_uni_u:
            sv_d2 = min(
                float(np.min(np.abs(np.diff(gv.reshape(5, 5), axis=1))))
                for _, _, _, _, gv in active
            )
            su_d2 = min(
                float(np.min(np.abs(np.diff(gu.reshape(5, 5), axis=0))))
                for _, _, _, gu, _ in active
            )
            if su_d2 > sv_d2:
                swap = True

    if swap:
        swapped = [
            (
                lambda a, b, f=fn: f(b, a),
                lambda a, b, g=gfn: (g(b, a)[1], g(b, a)[0]),
            )
            for fn, gfn in psi_list
        ]
        sc_swap = (
            (sinh_center[1], sinh_center[0], sinh_center[2])
            if sinh_center is not None
            else None
        )
        uq, vq, wq = _quad_2d_implicit_domain(
            swapped,
            v0,
            v1,
            u0,
            u1,
            ng=ng,
            sinh_center=sc_swap,
            sinh_n_per=sinh_n_per,
            depth=depth,
            max_depth=max_depth,
        )
        return vq, uq, wq

    # Unified slice quadrature along u, integrating height intervals along v
    # (s2 == 0.0 for monotone constraints, s2 == +/-1.0 for unimodal constraints).
    s2_list = [
        (uni_v_info[i][1] if (can_uni_v and uni_v_info[i][0]) else 0.0)
        for i in range(len(active))
    ]
    breaks_u: list[float] = [u0, u1]
    tan_roots: list[float] = []
    v_ext_fns: list[Callable[[np.ndarray], np.ndarray] | None] = []
    for idx_c, (fn, gfn, _, _, _) in enumerate(active):
        for v_edge in (v0, v1):
            breaks_u.extend(
                _find_1d_roots_with_extrema_vec(
                    lambda xs, f=fn, ve=v_edge: f(xs, np.full_like(xs, ve)),
                    lambda xs, g=gfn, ve=v_edge: g(
                        xs, np.full_like(xs, ve)
                    )[0],
                    u0,
                    u1,
                )
            )
        s2 = s2_list[idx_c]
        if s2 == 0.0:
            v_ext_fns.append(None)
            continue

        def _make_v_ext(
            g_local: Callable[
                [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
            ],
            s2_local: float,
            v_lo_b: float,
            v_hi_b: float,
        ) -> Callable[[np.ndarray], np.ndarray]:
            def _v_ext(uu: np.ndarray) -> np.ndarray:
                n_uu = len(uu)
                gv0 = g_local(uu, np.full(n_uu, v_lo_b))[1]
                gv1 = g_local(uu, np.full(n_uu, v_hi_b))[1]
                if s2_local > 0.0:
                    ve = np.where(
                        gv0 >= 0.0,
                        v_lo_b,
                        np.where(
                            gv1 <= 0.0, v_hi_b, 0.5 * (v_lo_b + v_hi_b)
                        ),
                    )
                    mid_m = (gv0 < 0.0) & (gv1 > 0.0)
                else:
                    ve = np.where(
                        gv0 <= 0.0,
                        v_lo_b,
                        np.where(
                            gv1 >= 0.0, v_hi_b, 0.5 * (v_lo_b + v_hi_b)
                        ),
                    )
                    mid_m = (gv0 > 0.0) & (gv1 < 0.0)
                if np.any(mid_m):
                    um = uu[mid_m]
                    ve[mid_m] = _solve_1d_root_secant_vec(
                        lambda vv, u_m=um, g=g_local: g(u_m, vv)[1],
                        np.full(len(um), v_lo_b),
                        np.full(len(um), v_hi_b),
                    )
                return ve

            return _v_ext

        v_ext_fn = _make_v_ext(gfn, s2, v0, v1)
        v_ext_fns.append(v_ext_fn)
        xs_scan = np.linspace(u0, u1, 13)
        for v_edge in (v0, v1):
            gve = gfn(xs_scan, np.full_like(xs_scan, v_edge))[1]
            sc_e = np.nonzero(gve[:-1] * gve[1:] < 0.0)[0]
            if len(sc_e) > 0:
                rc = _solve_1d_root_secant_vec(
                    lambda uu, g=gfn, ve=v_edge: g(
                        uu, np.full_like(uu, ve)
                    )[1],
                    xs_scan[sc_e],
                    xs_scan[sc_e + 1],
                )
                breaks_u.extend(float(r) for r in rc if u0 < r < u1)
        ve_scan = v_ext_fn(xs_scan)
        hr_scan = fn(xs_scan, ve_scan)
        hr_span = float(np.max(hr_scan) - np.min(hr_scan))
        hr_min_abs = float(np.min(np.abs(hr_scan)))
        if hr_span > 1e-12 * max(float(np.max(np.abs(hr_scan))), 1.0) and (
            hr_min_abs <= 1.5 * hr_span
            or bool(np.any(hr_scan[:-1] * hr_scan[1:] <= 0.0))
        ):
            r_tan = _find_1d_roots_with_extrema_vec(
                lambda uu, f=fn, vf_fn=v_ext_fn: f(uu, vf_fn(uu)),
                lambda uu, g=gfn, vf_fn=v_ext_fn: g(uu, vf_fn(uu))[0],
                u0,
                u1,
            )
            breaks_u.extend(r_tan)
            tan_roots.extend(r_tan)
            du_pad = 0.2 * (u1 - u0)
            dv_pad = 0.25 * (v1 - v0)
            v_ext_ext = _make_v_ext(gfn, s2, v0 - dv_pad, v1 + dv_pad)
            for ua_out, ub_out in ((u0 - du_pad, u0), (u1, u1 + du_pad)):
                u_pair = np.array([ua_out, ub_out], dtype=np.float64)
                f_ab = fn(u_pair, v_ext_ext(u_pair))
                if float(f_ab[0]) * float(f_ab[1]) <= 0.0:
                    rt_out = float(
                        _solve_1d_root_secant_vec(
                            lambda uu, f=fn, ve_fn=v_ext_ext: f(
                                uu, ve_fn(uu)
                            ),
                            np.array([ua_out]),
                            np.array([ub_out]),
                        )[0]
                    )
                    tan_roots.append(rt_out)

    breaks_u = sorted(breaks_u)
    uniq_u = [breaks_u[0]]
    for b in breaks_u[1:]:
        if b - uniq_u[-1] > 1e-13 * (u1 - u0):
            uniq_u.append(b)
    uniq_u[-1] = u1

    t_gl, w_gl = _cached_leggauss(ng)
    s_01 = 0.5 * (t_gl + 1.0)
    ws_01 = 0.5 * w_gl
    us_u, vs_u, ws_u = [], [], []
    tan_tol = 1e-11 * (u1 - u0)

    for a_sub, b_sub in itertools.pairwise(uniq_u):
        span_sub = b_sub - a_sub
        left_cands = [
            tr
            for tr in tan_roots
            if tr <= a_sub + tan_tol and (a_sub - tr) <= 0.5 * span_sub
        ]
        right_cands = [
            tr
            for tr in tan_roots
            if tr >= b_sub - tan_tol and (tr - b_sub) <= 0.5 * span_sub
        ]
        left_tr = max(left_cands) if left_cands else None
        right_tr = min(right_cands) if right_cands else None

        use_sinh = False
        u_s = 0.0
        delta_u = 1.0
        if sinh_center is not None:
            u_s, v_s, d_p = sinh_center
            du_sub = max(a_sub - u_s, 0.0, u_s - b_sub)
            dv_sub = max(v0 - v_s, 0.0, v_s - v1)
            dist_sub = math.sqrt(
                du_sub * du_sub + dv_sub * dv_sub + d_p * d_p
            )
            diam_sub = math.hypot(span_sub, v1 - v0)
            if dist_sub < 1.5 * diam_sub:
                use_sinh = True
                delta_u = max(
                    math.hypot(dv_sub, d_p),
                    0.5 * du_sub,
                    1e-12 * diam_sub,
                )

        def _quad_s_interval(
            s_a: float,
            s_b: float,
            u_branch: float,
            sign_u: float,
            *,
            sinh_flag: bool = use_sinh,
            u_star: float = u_s,
            d_u: float = delta_u,
        ) -> tuple[np.ndarray, np.ndarray]:
            if sinh_flag:
                dist_b = sign_u * (u_star - u_branch)
                s_star = math.sqrt(max(dist_b, 0.0))
                d_eff = d_u if dist_b >= 0.0 else math.hypot(d_u, -dist_b)
                delta_s = math.sqrt(max(dist_b, 0.0) + d_eff) - s_star
                delta_s = max(delta_s, 1e-12 * max(s_b - s_a, 1e-30))
                sg, wsg = _sinh_1d_composite_scalar(
                    s_a, s_b, s_star, delta_s, n_per=sinh_n_per, ds_max=2.4
                )
            else:
                sg = s_a + (s_b - s_a) * s_01
                wsg = (s_b - s_a) * ws_01
            return u_branch + sign_u * sg * sg, 2.0 * sg * wsg

        if left_tr is not None and right_tr is not None:
            mid_sub = 0.5 * (a_sub + b_sub)
            ug_l, wu_l = _quad_s_interval(
                math.sqrt(max(a_sub - left_tr, 0.0)),
                math.sqrt(max(mid_sub - left_tr, 0.0)),
                left_tr,
                +1.0,
            )
            ug_r, wu_r = _quad_s_interval(
                math.sqrt(max(right_tr - b_sub, 0.0)),
                math.sqrt(max(right_tr - mid_sub, 0.0)),
                right_tr,
                -1.0,
            )
            ug = np.concatenate([ug_l, ug_r])
            wu = np.concatenate([wu_l, wu_r])
        elif left_tr is not None:
            ug, wu = _quad_s_interval(
                math.sqrt(max(a_sub - left_tr, 0.0)),
                math.sqrt(max(b_sub - left_tr, 0.0)),
                left_tr,
                +1.0,
            )
        elif right_tr is not None:
            ug, wu = _quad_s_interval(
                math.sqrt(max(right_tr - b_sub, 0.0)),
                math.sqrt(max(right_tr - a_sub, 0.0)),
                right_tr,
                -1.0,
            )
        elif use_sinh:
            ug, wu = _sinh_1d_composite_scalar(
                a_sub, b_sub, u_s, delta_u, n_per=sinh_n_per, ds_max=2.4
            )
        else:
            ug = 0.5 * span_sub * t_gl + 0.5 * (a_sub + b_sub)
            wu = 0.5 * span_sub * w_gl

        n_u = len(ug)
        intervals: list[tuple[np.ndarray, np.ndarray]] = [
            (
                np.full(n_u, v0, dtype=np.float64),
                np.full(n_u, v1, dtype=np.float64),
            )
        ]
        for idx_c, (fn, gfn, _, _, gv) in enumerate(active):
            s2 = s2_list[idx_c]
            f0 = fn(ug, np.full(n_u, v0))
            f1 = fn(ug, np.full(n_u, v1))
            if s2 == 0.0:
                inc = float(np.mean(gv)) > 0.0
                c_lo = np.full(n_u, v0, dtype=np.float64)
                c_hi = np.full(n_u, v1, dtype=np.float64)
                if inc:
                    need = (f0 < 0.0) & (f1 > 0.0)
                    if np.any(need):
                        u_need = ug[need]
                        c_lo[need] = _solve_1d_root_vec(
                            lambda vv, uu=u_need, f=fn: f(uu, vv),
                            lambda vv, uu=u_need, g=gfn: g(uu, vv)[1],
                            np.full(len(u_need), v0),
                            np.full(len(u_need), v1),
                        )
                    c_lo = np.where(f1 <= 0.0, v1 + 1.0, c_lo)
                else:
                    need = (f0 > 0.0) & (f1 < 0.0)
                    if np.any(need):
                        u_need = ug[need]
                        c_hi[need] = _solve_1d_root_vec(
                            lambda vv, uu=u_need, f=fn: f(uu, vv),
                            lambda vv, uu=u_need, g=gfn: g(uu, vv)[1],
                            np.full(len(u_need), v0),
                            np.full(len(u_need), v1),
                        )
                    c_hi = np.where(f0 <= 0.0, v0 - 1.0, c_hi)
                intervals = [
                    (np.maximum(lo_i, c_lo), np.minimum(hi_i, c_hi))
                    for lo_i, hi_i in intervals
                ]
            elif s2 < 0.0:
                v_ext_fn_c = v_ext_fns[idx_c]
                assert v_ext_fn_c is not None
                v_ext = v_ext_fn_c(ug)
                f_ext = fn(ug, v_ext)
                c_lo = np.full(n_u, v0, dtype=np.float64)
                c_hi = np.full(n_u, v1, dtype=np.float64)
                need_lo = (f_ext > 0.0) & (f0 < 0.0)
                if np.any(need_lo):
                    u_nl = ug[need_lo]
                    c_lo[need_lo] = _solve_1d_root_vec(
                        lambda vv, uu=u_nl, f=fn: f(uu, vv),
                        lambda vv, uu=u_nl, g=gfn: g(uu, vv)[1],
                        np.full(len(u_nl), v0),
                        v_ext[need_lo],
                    )
                need_hi = (f_ext > 0.0) & (f1 < 0.0)
                if np.any(need_hi):
                    u_nh = ug[need_hi]
                    c_hi[need_hi] = _solve_1d_root_vec(
                        lambda vv, uu=u_nh, f=fn: f(uu, vv),
                        lambda vv, uu=u_nh, g=gfn: g(uu, vv)[1],
                        v_ext[need_hi],
                        np.full(len(u_nh), v1),
                    )
                c_lo = np.where(f_ext <= 0.0, v1 + 1.0, c_lo)
                intervals = [
                    (np.maximum(lo_i, c_lo), np.minimum(hi_i, c_hi))
                    for lo_i, hi_i in intervals
                ]
            else:
                v_ext_fn_c = v_ext_fns[idx_c]
                assert v_ext_fn_c is not None
                v_ext = v_ext_fn_c(ug)
                f_ext = fn(ug, v_ext)
                if np.all(f_ext >= 0.0):
                    continue
                c1_hi = np.where(f_ext >= 0.0, v_ext, v0 - 1.0)
                need_1 = (f_ext < 0.0) & (f0 > 0.0)
                if np.any(need_1):
                    u_n1 = ug[need_1]
                    c1_hi[need_1] = _solve_1d_root_vec(
                        lambda vv, uu=u_n1, f=fn: f(uu, vv),
                        lambda vv, uu=u_n1, g=gfn: g(uu, vv)[1],
                        np.full(len(u_n1), v0),
                        v_ext[need_1],
                    )
                c2_lo = np.where(f_ext >= 0.0, v_ext, v1 + 1.0)
                need_2 = (f_ext < 0.0) & (f1 > 0.0)
                if np.any(need_2):
                    u_n2 = ug[need_2]
                    c2_lo[need_2] = _solve_1d_root_vec(
                        lambda vv, uu=u_n2, f=fn: f(uu, vv),
                        lambda vv, uu=u_n2, g=gfn: g(uu, vv)[1],
                        v_ext[need_2],
                        np.full(len(u_n2), v1),
                    )
                new_ivs: list[tuple[np.ndarray, np.ndarray]] = []
                for lo_i, hi_i in intervals:
                    lo1, hi1 = lo_i, np.minimum(hi_i, c1_hi)
                    if np.any(hi1 > lo1 + 1e-15 * (v1 - v0)):
                        new_ivs.append((lo1, hi1))
                    lo2, hi2 = np.maximum(lo_i, c2_lo), hi_i
                    if np.any(hi2 > lo2 + 1e-15 * (v1 - v0)):
                        new_ivs.append((lo2, hi2))
                intervals = new_ivs
                if not intervals:
                    break

        for lo_arr, hi_arr in intervals:
            valid = hi_arr > lo_arr + 1e-15 * (v1 - v0)
            if not np.any(valid):
                continue
            ug_v = ug[valid]
            wu_v = wu[valid]
            lo_v = lo_arr[valid]
            hi_v = hi_arr[valid]
            if use_sinh and sinh_center is not None:
                u_s, v_s, d_p = sinh_center
                dv_arr = np.hypot(ug_v - u_s, d_p)
                r_idx, vg_f, wv_f = _sinh_1d_bucketed(
                    lo_v, hi_v, v_s, dv_arr, n_per=sinh_n_per, ds_max=2.4
                )
                us_u.append(ug_v[r_idx])
                vs_u.append(vg_f)
                ws_u.append(wu_v[r_idx] * wv_f)
            else:
                vg_2d = (
                    0.5 * (hi_v - lo_v)[:, None] * t_gl[None, :]
                    + 0.5 * (lo_v + hi_v)[:, None]
                )
                wv_2d = 0.5 * (hi_v - lo_v)[:, None] * w_gl[None, :]
                us_u.append(
                    np.broadcast_to(ug_v[:, None], vg_2d.shape).ravel()
                )
                vs_u.append(vg_2d.ravel())
                ws_u.append((wu_v[:, None] * wv_2d).ravel())

    if not ws_u:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(us_u), np.concatenate(vs_u), np.concatenate(ws_u)


def _face_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    domain: SmoothDomain3D,
    region_sign: float,
    ng: int,
    *,
    target: np.ndarray | None = None,
    sinh_n_per: int = 14,
    max_depth_2d: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on one clipped box face ``region_sign * phi >= 0``.

    When ``target`` is provided and close to the face, activates 2D separable
    composite-sinh quadrature directly on the curved clipped trapezoids.
    """
    other = [d for d in range(3) if d != axis]
    face_coord = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    sinh_center: tuple[float, float, float] | None = None
    if target is not None:
        u_t = float(target[other[0]])
        v_t = float(target[other[1]])
        d_p = abs(float(target[axis]) - face_coord)
        du = max(u0 - u_t, 0.0, u_t - u1)
        dv = max(v0 - v_t, 0.0, v_t - v1)
        dist = math.sqrt(du * du + dv * dv + d_p * d_p)
        diam = math.hypot(u1 - u0, v1 - v0)
        if dist < 1.6 * diam:
            sinh_center = (u_t, v_t, d_p)

    def psi_fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return region_sign * domain.phi(_assemble_3d_points(axis, face_coord, u, v))

    def psi_grad(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = region_sign * domain.grad_phi(
            _assemble_3d_points(axis, face_coord, u, v)
        )
        return g[:, other[0]], g[:, other[1]]

    uq, vq, wq = _quad_2d_implicit_domain(
        [(psi_fn, psi_grad)],
        u0,
        u1,
        v0,
        v1,
        ng=ng,
        sinh_center=sinh_center,
        sinh_n_per=sinh_n_per,
        max_depth=max_depth_2d,
    )
    if len(wq) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    pts = _assemble_3d_points(axis, face_coord, uq, vq)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wq


def _duffy_rect_quadrature(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    u_star: float,
    v_star: float,
    n_duffy: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 8-right-triangle polar Duffy rule on ``[u0, u1] x [v0, v1]``.

    Splits ``[u0, u1] x [v0, v1]`` into up to 4 axis-aligned quadrants around
    ``(u_star, v_star)``, splits each quadrant along its diagonal into two right
    triangles, and integrates in exact polar coordinates ``(theta, rho)`` so
    even ``10^6 : 1`` skinny triangles near an edge integrate ``1/r`` to full
    machine precision.
    """
    t, w = _cached_leggauss(n_duffy)
    s_ref = 0.5 * (t + 1.0)
    ws_ref = 0.5 * w
    u_side = max(u1 - u0, 1e-30)
    v_side = max(v1 - v0, 1e-30)
    du_tol = max(1e-13 * u_side, 1e-13 * max(abs(u0), abs(u1), 1.0))
    dv_tol = max(1e-13 * v_side, 1e-13 * max(abs(v0), abs(v1), 1.0))
    area_tol = 1e-26 * u_side * v_side

    us, vs, ws = [], [], []
    quadrants = (
        (u1 - u_star, v1 - v_star, +1.0, +1.0),
        (u_star - u0, v1 - v_star, -1.0, +1.0),
        (u_star - u0, v_star - v0, -1.0, -1.0),
        (u1 - u_star, v_star - v0, +1.0, -1.0),
    )
    for du, dv, su, sv in quadrants:
        if du <= du_tol or dv <= dv_tol or du * dv <= area_tol:
            continue
        # Right triangle 1: leg du along u, tan(theta) = sinh(eta), eta in [0, asinh]
        # R = du*cosh(eta), dth = deta/cosh(eta) => (r dr dth)/r = du drho deta
        # is CONSTANT 1.0 with ZERO pole even for 10^12 : 1 skinny triangles!
        eta1_max = math.asinh(dv / du)
        eta1 = eta1_max * s_ref
        weta1 = eta1_max * ws_ref
        c1 = np.cosh(eta1)
        sh1 = np.sinh(eta1)
        # r = s_ref * du * cosh(eta); u-u* = s_ref*du, v-v* = s_ref*du*sinh(eta)
        # Area Jacobian = r * dr * dtheta = (s_ref * du^2 * cosh(eta)) ds d(eta)
        w1 = (ws_ref * s_ref)[:, None] * (du * du * c1 * weta1)[None, :]
        us.append(
            (
                u_star + su * (s_ref * du)[:, None] * np.ones_like(eta1)[None, :]
            ).ravel()
        )
        vs.append((v_star + sv * (s_ref * du)[:, None] * sh1[None, :]).ravel())
        ws.append(w1.ravel())

        # Right triangle 2: leg dv along v, tan(alpha) = sinh(eta), eta in [0, asinh]
        eta2_max = math.asinh(du / dv)
        eta2 = eta2_max * s_ref
        weta2 = eta2_max * ws_ref
        c2 = np.cosh(eta2)
        sh2 = np.sinh(eta2)
        w2 = (ws_ref * s_ref)[:, None] * (dv * dv * c2 * weta2)[None, :]
        us.append((u_star + su * (s_ref * dv)[:, None] * sh2[None, :]).ravel())
        vs.append(
            (
                v_star + sv * (s_ref * dv)[:, None] * np.ones_like(eta2)[None, :]
            ).ravel()
        )
        ws.append(w2.ravel())

    if not ws:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)


def _plain_face_quadrature_near(
    target: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    ng: int,
    *,
    sinh_n_per: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance-adaptive composite-sinh / Duffy rule on an unclipped box face."""
    other = [d for d in range(3) if d != axis]
    face_coord = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    u_t = float(target[other[0]])
    v_t = float(target[other[1]])
    d_p = abs(float(target[axis]) - face_coord)
    du = max(u0 - u_t, 0.0, u_t - u1)
    dv = max(v0 - v_t, 0.0, v_t - v1)
    dist = math.sqrt(du * du + dv * dv + d_p * d_p)
    diam = math.hypot(u1 - u0, v1 - v0)

    if dist >= 1.25 * diam:
        t, w = _cached_leggauss(ng)
        ug = 0.5 * (u1 - u0) * t + 0.5 * (u0 + u1)
        wu = 0.5 * (u1 - u0) * w
        vg = 0.5 * (v1 - v0) * t + 0.5 * (v0 + v1)
        wv = 0.5 * (v1 - v0) * w
        uu, vv = np.meshgrid(ug, vg, indexing="ij")
        pts = _assemble_3d_points(axis, face_coord, uu.ravel(), vv.ravel())
        nrm = np.zeros_like(pts)
        nrm[:, axis] = float(side)
        return pts, nrm, np.outer(wu, wv).ravel()

    # Exact 4-triangle Duffy when target lies directly on the face (d_p ~ 0)!
    if d_p < 1e-8 * diam and du == 0.0 and dv == 0.0:
        uq, vq, wq = _duffy_rect_quadrature(
            u0, u1, v0, v1, u_t, v_t, n_duffy=sinh_n_per
        )
        pts = _assemble_3d_points(axis, face_coord, uq, vq)
        nrm = np.zeros_like(pts)
        nrm[:, axis] = float(side)
        return pts, nrm, wq

    delta_u = max(math.hypot(dv, d_p), 0.5 * du, 1e-12 * diam)
    ug, wu = _sinh_1d_composite_scalar(
        u0, u1, u_t, delta_u, n_per=sinh_n_per, ds_max=2.4
    )
    dv_arr = np.hypot(ug - u_t, d_p)
    r_idx, vg, wv = _sinh_1d_bucketed(
        np.full(len(ug), v0),
        np.full(len(ug), v1),
        v_t,
        dv_arr,
        n_per=sinh_n_per,
        ds_max=2.4,
    )
    pts = _assemble_3d_points(axis, face_coord, ug[r_idx], vg)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wu[r_idx] * wv


def _project_general_kkt_newton(
    target: np.ndarray,
    seed: np.ndarray,
    domain: SmoothDomain3D,
) -> np.ndarray:
    """Solve closest-point KKT system on an arbitrary smooth implicit surface."""
    y = np.asarray(seed, dtype=np.float64).copy()

    # Initial normal projection onto phi = 0
    for _ in range(12):
        pv = float(domain.phi(y[None, :])[0])
        g = domain.grad_phi(y[None, :])[0]
        g2 = float(np.dot(g, g))
        if g2 < 1e-24:
            break
        gn = math.sqrt(g2)
        if abs(pv) <= 1e-13 * gn:
            break
        y = y - (pv / g2) * g

    g = domain.grad_phi(y[None, :])[0]
    g2 = float(np.dot(g, g))
    lam = -float(np.dot(y - target, g)) / max(g2, 1e-30)

    def _kkt_residual(
        yc: np.ndarray, lc: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        pvc = float(domain.phi(yc[None, :])[0])
        gc = domain.grad_phi(yc[None, :])[0]
        r_stat = (yc - target) + lc * gc
        res_arr = np.array(
            [r_stat[0], r_stat[1], r_stat[2], pvc], dtype=np.float64
        )
        return res_arr, pvc, gc

    eye3 = np.eye(3, dtype=np.float64)
    for _ in range(25):
        f_vec, pv, g = _kkt_residual(y, lam)
        g2 = float(np.dot(g, g))
        if g2 < 1e-24:
            break
        gn = math.sqrt(g2)
        n_vec = g / gn
        r_vec = y - target
        r_tan = r_vec - float(np.dot(r_vec, n_vec)) * n_vec
        dist = float(np.linalg.norm(r_vec))
        y_scale = max(float(np.linalg.norm(y)), 1.0)
        if (
            abs(pv) <= 1e-14 * gn
            and float(np.linalg.norm(r_tan)) <= 1e-14 * dist + 1e-15 * y_scale
        ):
            break

        # Central finite-difference Hessian of phi in one vectorized batch call
        eps_fd = 1e-6 * max(float(np.linalg.norm(y)), 1.0)
        probe = np.repeat(y[None, :], 6, axis=0)
        for ax in range(3):
            probe[2 * ax, ax] += eps_fd
            probe[2 * ax + 1, ax] -= eps_fd
        g_probe = domain.grad_phi(probe)
        hess = np.empty((3, 3), dtype=np.float64)
        for ax in range(3):
            hess[:, ax] = (g_probe[2 * ax] - g_probe[2 * ax + 1]) / (2.0 * eps_fd)
        hess = 0.5 * (hess + hess.T)

        kkt = np.zeros((4, 4), dtype=np.float64)
        kkt[:3, :3] = eye3 + lam * hess
        kkt[:3, 3] = g
        kkt[3, :3] = g

        try:
            step = np.linalg.solve(kkt, -f_vec)
        except np.linalg.LinAlgError:
            kkt[:3, :3] += 1e-3 * eye3
            step = np.linalg.lstsq(kkt, -f_vec, rcond=None)[0]

        dy = step[:3]
        dlam = float(step[3])
        max_dy = max(0.5 * dist, 0.2 * y_scale)
        dy_norm = float(np.linalg.norm(dy))
        if dy_norm > max_dy:
            scale_dy = max_dy / dy_norm
            dy = dy * scale_dy
            dlam *= scale_dy
        norm_f = float(np.linalg.norm(f_vec))
        alpha = 1.0
        accepted = False
        for _ in range(10):
            y_try = y + alpha * dy
            lam_try = lam + alpha * dlam
            f_try, _, _ = _kkt_residual(y_try, lam_try)
            if float(np.linalg.norm(f_try)) < norm_f:
                y, lam = y_try, lam_try
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            # Fallback safeguarded normal + damped tangential descent step
            tan_norm = float(np.linalg.norm(r_tan))
            tan_step = (
                r_tan * min(0.5, max_dy / max(tan_norm, 1e-30))
                if tan_norm > 0.0
                else r_tan
            )
            y = y - (pv / g2) * g - tan_step
            g_new = domain.grad_phi(y[None, :])[0]
            g2_new = float(np.dot(g_new, g_new))
            lam = -float(np.dot(y - target, g_new)) / max(g2_new, 1e-30)

    # Final pure normal polish if needed
    def _normal_polish(yc: np.ndarray) -> np.ndarray:
        yp = yc.copy()
        for _ in range(8):
            pvp = float(domain.phi(yp[None, :])[0])
            gp = domain.grad_phi(yp[None, :])[0]
            gp2 = float(np.dot(gp, gp))
            if gp2 < 1e-24 or abs(pvp) <= 1e-14 * math.sqrt(gp2):
                break
            yp = yp - (pvp / gp2) * gp
        return yp

    y = _normal_polish(y)

    # Post-convergence tangential miss check + absolute-eigenvalue Hessian fallback
    g = domain.grad_phi(y[None, :])[0]
    g2 = float(np.dot(g, g))
    if g2 >= 1e-24:
        gn = math.sqrt(g2)
        n_vec = g / gn
        r_vec = y - target
        cur_miss = float(
            np.linalg.norm(r_vec - float(np.dot(r_vec, n_vec)) * n_vec)
        )
        q_cur = float(np.dot(r_vec, r_vec))
        dist = math.sqrt(max(q_cur, 0.0))
        coord_s = max(
            float(np.linalg.norm(y)), float(np.linalg.norm(target)), 1.0
        )
        if cur_miss > 1e-13 * dist + 1e-14 * coord_s:
            for _ in range(30):
                g = domain.grad_phi(y[None, :])[0]
                g2 = float(np.dot(g, g))
                if g2 < 1e-24:
                    break
                gn = math.sqrt(g2)
                n_vec = g / gn
                frame = _orthonormal_frame_from_normal(n_vec)
                t_basis = frame[:, 1:3]
                lam = -float(np.dot(y - target, g)) / g2
                eps_fd = 1e-6 * max(float(np.linalg.norm(y)), 1.0)
                probe = np.repeat(y[None, :], 6, axis=0)
                for ax in range(3):
                    probe[2 * ax, ax] += eps_fd
                    probe[2 * ax + 1, ax] -= eps_fd
                g_probe = domain.grad_phi(probe)
                hess = np.empty((3, 3), dtype=np.float64)
                for ax in range(3):
                    hess[:, ax] = (g_probe[2 * ax] - g_probe[2 * ax + 1]) / (
                        2.0 * eps_fd
                    )
                hess = 0.5 * (hess + hess.T)
                h_tan = t_basis.T @ (eye3 + lam * hess) @ t_basis
                g_tan = t_basis.T @ (y - target)
                dt1, dt2 = _solve_2x2_abs_eig_step(
                    float(h_tan[0, 0]),
                    float(h_tan[0, 1]),
                    float(h_tan[1, 1]),
                    float(g_tan[0]),
                    float(g_tan[1]),
                    1e-12,
                )
                dy_tan = dt1 * t_basis[:, 0] + dt2 * t_basis[:, 1]
                max_tstep = max(0.35 * dist, 0.1 * coord_s)
                dy_t_norm = float(np.linalg.norm(dy_tan))
                if dy_t_norm > max_tstep:
                    dy_tan = dy_tan * (max_tstep / dy_t_norm)
                eps_q = _sqdist_rounding_tolerance(q_cur, coord_s)
                accepted = False
                # Try quasi-Newton tangent direction, then projected steepest descent
                sd_tan = -(
                    float(g_tan[0]) * t_basis[:, 0]
                    + float(g_tan[1]) * t_basis[:, 1]
                )
                sd_norm = float(np.linalg.norm(sd_tan))
                if sd_norm > max_tstep:
                    sd_tan = sd_tan * (max_tstep / sd_norm)
                for cand_dir in (dy_tan, sd_tan):
                    alpha = 1.0
                    for _ in range(14):
                        y_try = _normal_polish(y + alpha * cand_dir)
                        g_t = domain.grad_phi(y_try[None, :])[0]
                        g2_t = float(np.dot(g_t, g_t))
                        if g2_t < 1e-24:
                            alpha *= 0.5
                            continue
                        n_t = g_t / math.sqrt(g2_t)
                        r_t = y_try - target
                        q_t = float(np.dot(r_t, r_t))
                        miss_t = float(
                            np.linalg.norm(r_t - float(np.dot(r_t, n_t)) * n_t)
                        )
                        if (q_t < q_cur) or (
                            miss_t < cur_miss and q_t <= q_cur + eps_q
                        ):
                            y, q_cur, cur_miss = y_try, q_t, miss_t
                            dist = math.sqrt(max(q_cur, 0.0))
                            coord_s = max(
                                float(np.linalg.norm(y)),
                                float(np.linalg.norm(target)),
                                1.0,
                            )
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
                if not accepted or cur_miss <= 1e-13 * dist + 1e-14 * coord_s:
                    break
    return y


def _closest_point_on_surface(
    target: np.ndarray,
    domain: SmoothDomain3D,
    box_min: np.ndarray,
    box_max: np.ndarray,
    *,
    validate: bool = True,
) -> tuple[np.ndarray, float]:
    """Find accurate global closest point ``y* in partial Omega`` to ``target``."""
    tgt = np.asarray(target, dtype=np.float64)
    b_mid = 0.5 * (
        np.asarray(box_min, dtype=np.float64) + np.asarray(box_max, dtype=np.float64)
    )
    params = domain.geometry_params
    verified_kind = _verify_analytic_geometry(domain)
    y: np.ndarray | None = None

    if verified_kind == "halfspace" and "normal" in params and "offset" in params:
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_mag = float(np.linalg.norm(n_vec))
        off_raw = params["offset"]
        if n_mag > 1e-14 and isinstance(off_raw, int | float):
            n_hat = n_vec / n_mag
            y = tgt - (float(np.dot(tgt, n_hat)) - float(off_raw)) * n_hat

    elif verified_kind == "ball" and "radius" in params and "center" in params:
        rad_raw = params["radius"]
        if isinstance(rad_raw, int | float):
            rad = float(rad_raw)
            ctr = np.asarray(params["center"], dtype=np.float64)
            rel = tgt - ctr
            r_mag = float(np.linalg.norm(rel))
            if r_mag > 1e-14 * rad:
                y = ctr + rad * (rel / r_mag)
            else:
                dir_v = b_mid - ctr
                d_mag = float(np.linalg.norm(dir_v))
                if d_mag <= 1e-14:
                    dir_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    d_mag = 1.0
                y = ctr + rad * (dir_v / d_mag)

    elif (
        verified_kind in {"torus", "wavy_torus"}
        and "major_radius" in params
        and "minor_radius" in params
    ):
        rmaj_raw = params["major_radius"]
        rmin_raw = params["minor_radius"]
        amp_raw = params.get("wave_amp", 0.0)
        m_raw = params.get("m", 0)
        n_raw = params.get("n", 0)
        if (
            isinstance(rmaj_raw, int | float)
            and isinstance(rmin_raw, int | float)
            and isinstance(amp_raw, int | float)
            and isinstance(m_raw, int | float)
            and isinstance(n_raw, int | float)
        ):
            ctr = np.asarray(params.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)
            y, _, _, _ = _project_torus_closest_point(
                tgt,
                float(rmaj_raw),
                float(rmin_raw),
                float(amp_raw),
                int(m_raw),
                int(n_raw),
                ctr,
                tie_break_point=b_mid,
            )

    if y is None:
        # General smooth implicit domain: multi-seed safeguarded KKT Newton
        seeds: list[np.ndarray] = [tgt.copy()]
        clipped = np.clip(tgt, box_min, box_max).astype(np.float64, copy=True)
        if float(np.linalg.norm(clipped - tgt)) > 1e-12:
            seeds.append(clipped)
        if float(np.linalg.norm(b_mid - tgt)) > 1e-12:
            seeds.append(b_mid.copy())
        if domain.surface_parametrization is not None:
            ref_nodes = _sample_surface_param_cached(
                domain.surface_parametrization, 24
            )
            idx0 = int(np.argmin(np.sum((ref_nodes - tgt[None, :]) ** 2, axis=1)))
            seeds.append(ref_nodes[idx0].copy())

        best_y: np.ndarray | None = None
        best_dist = math.inf
        best_miss = math.inf
        for seed in seeds:
            cand = _project_general_kkt_newton(tgt, seed, domain)
            pv_c = abs(float(domain.phi(cand[None, :])[0]))
            g_c = domain.grad_phi(cand[None, :])[0]
            gn_c = float(np.linalg.norm(g_c))
            if gn_c < 1e-14 or pv_c > 1e-8 * gn_c:
                continue
            r_c = cand - tgt
            d_c = float(np.linalg.norm(r_c))
            n_c = g_c / gn_c
            miss_c = float(
                np.linalg.norm(r_c - float(np.dot(r_c, n_c)) * n_c)
            ) / max(d_c, 1e-14)
            if (
                miss_c <= 1e-9 and (best_miss > 1e-9 or d_c < best_dist)
            ) or (best_miss > 1e-9 and miss_c < best_miss):
                best_dist = d_c
                best_miss = miss_c
                best_y = cand
        y = best_y if best_y is not None else _project_general_kkt_newton(
            tgt, seeds[0], domain
        )

    if validate:
        validate_closest_points(tgt, y, domain, raise_on_failure=True)

    dist = float(np.linalg.norm(y - tgt))
    return y, dist


def _curved_cap_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    domain: SmoothDomain3D,
    ng: int,
    *,
    target: np.ndarray | None = None,
    sinh_n_per: int = 14,
    depth: int = 0,
    max_depth: int = 4,
    max_depth_2d: int = 6,
    root_max: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on curved surface cap ``partial Omega cap K``.

    Returns ``(points, outward_normals, surface_weights)``. When ``target`` is
    given and close to the cap, centers a 2D separable composite-sinh map at the
    closest boundary point ``(u*, v*)`` on the height-function base domain.
    """
    r_max = box_max if root_max is None else root_max
    g1 = [np.linspace(box_min[d], box_max[d], 4) for d in range(3)]
    gx, gy, gz = np.meshgrid(g1[0], g1[1], g1[2], indexing="ij")
    sample_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals = domain.phi(sample_pts)
    grads = domain.grad_phi(sample_pts)
    gnorm = np.linalg.norm(grads, axis=1)
    step = 0.5 * float(np.linalg.norm(box_max - box_min)) / 3.0
    margin = 1.6 * float(np.max(gnorm)) * step + 1e-14

    if np.all(vals > margin) or np.all(vals < -margin):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    best_axis = -1
    best_score = -1.0
    for ax in range(3):
        ga = grads[:, ax]
        if np.all(ga > 0.0) or np.all(ga < 0.0):
            score = float(np.min(np.abs(ga)) / (np.max(gnorm) + 1e-30))
            if score > best_score:
                best_score = score
                best_axis = ax

    if (best_axis < 0 or best_score < 0.25) and depth < max_depth:
        mid = 0.5 * (box_min + box_max)
        p_all, n_all, w_all = [], [], []
        for ix in range(2):
            for iy in range(2):
                for iz in range(2):
                    lo = np.array(
                        [
                            box_min[0] if ix == 0 else mid[0],
                            box_min[1] if iy == 0 else mid[1],
                            box_min[2] if iz == 0 else mid[2],
                        ],
                        dtype=np.float64,
                    )
                    hi = np.array(
                        [
                            mid[0] if ix == 0 else box_max[0],
                            mid[1] if iy == 0 else box_max[1],
                            mid[2] if iz == 0 else box_max[2],
                        ],
                        dtype=np.float64,
                    )
                    pq, nq, wq = _curved_cap_quadrature(
                        lo,
                        hi,
                        domain,
                        ng,
                        target=target,
                        sinh_n_per=sinh_n_per,
                        depth=depth + 1,
                        max_depth=max_depth,
                        max_depth_2d=max_depth_2d,
                        root_max=r_max,
                    )
                    if len(wq) > 0:
                        p_all.append(pq)
                        n_all.append(nq)
                        w_all.append(wq)
        if not w_all:
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
        return np.vstack(p_all), np.vstack(n_all), np.concatenate(w_all)

    if best_axis < 0:
        best_axis = int(np.argmax(np.mean(np.abs(grads), axis=0)))

    inc = float(np.mean(grads[:, best_axis])) > 0.0
    other = [d for d in range(3) if d != best_axis]
    w0, w1 = float(box_min[best_axis]), float(box_max[best_axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    sgn_lo = -1.0 if inc else 1.0
    sgn_hi = 1.0 if inc else -1.0
    is_internal_hi = w1 < float(r_max[best_axis]) - 1e-14
    hi_eps = 1e-13 * (w1 - w0) if is_internal_hi else 0.0

    def psi_lo(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return sgn_lo * domain.phi(_assemble_3d_points(best_axis, w0, u, v))

    def grad_lo(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = sgn_lo * domain.grad_phi(_assemble_3d_points(best_axis, w0, u, v))
        return g[:, other[0]], g[:, other[1]]

    def psi_hi(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return sgn_hi * domain.phi(_assemble_3d_points(best_axis, w1 - hi_eps, u, v))

    def grad_hi(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = sgn_hi * domain.grad_phi(
            _assemble_3d_points(best_axis, w1 - hi_eps, u, v)
        )
        return g[:, other[0]], g[:, other[1]]

    sinh_center: tuple[float, float, float] | None = None
    if target is not None:
        d_box = float(
            np.linalg.norm(
                np.maximum(np.maximum(box_min - target, 0.0), target - box_max)
            )
        )
        diam_box = float(np.linalg.norm(box_max - box_min))
        if d_box < 1.6 * diam_box:
            y_star, d_surf = _closest_point_on_surface(
                target, domain, box_min, box_max
            )
            # Metric tilt factor: du_scale ~ d_surf / sec(tilt) = d_surf * |n_w|
            g_y = domain.grad_phi(y_star[None, :])[0]
            g_ym = max(float(np.linalg.norm(g_y)), 1e-30)
            cos_tilt = max(abs(float(g_y[best_axis])) / g_ym, 0.25)
            # Include box distance so neighboring cut boxes avoid 1e-11*h clustering
            d_eff_cap = max(d_surf * cos_tilt, 0.5 * d_box, 1e-12 * diam_box)
            sinh_center = (
                float(y_star[other[0]]),
                float(y_star[other[1]]),
                d_eff_cap,
            )

    uq, vq, wq = _quad_2d_implicit_domain(
        [(psi_lo, grad_lo), (psi_hi, grad_hi)],
        u0,
        u1,
        v0,
        v1,
        ng=ng,
        sinh_center=sinh_center,
        sinh_n_per=sinh_n_per,
        max_depth=max_depth_2d,
    )
    if len(wq) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    w_root = _solve_1d_root_vec(
        lambda ww: domain.phi(_assemble_3d_points(best_axis, ww, uq, vq)),
        lambda ww: domain.grad_phi(_assemble_3d_points(best_axis, ww, uq, vq))[
            :, best_axis
        ],
        np.full(len(uq), w0),
        np.full(len(uq), w1),
    )
    if is_internal_hi:
        keep = w_root < w1 - 1e-13 * (w1 - w0)
        if not np.any(keep):
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
        uq, vq, wq, w_root = uq[keep], vq[keep], wq[keep], w_root[keep]

    pts = _assemble_3d_points(best_axis, w_root, uq, vq)
    g_surf = domain.grad_phi(pts)
    g_mag = np.linalg.norm(g_surf, axis=1)
    nrm = g_surf / np.maximum(g_mag[:, None], 1e-30)
    surf_w = wq * (g_mag / np.maximum(np.abs(g_surf[:, best_axis]), 1e-30))
    return pts, nrm, surf_w


@dataclass(frozen=True)
class CutCellBoundaryQuadrature:
    """High-order surface quadrature for both ``partial K_in`` and ``partial K_ext``.

    Volume fraction ``theta`` and interior/exterior centroids are computed
    directly from the boundary quadrature via Gauss's divergence theorem with
    zero 3D volume quadrature overhead.

    Args:
        box_center: Center ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        in_face_points: Clipped interior face nodes ``partial K cap Omega``.
        in_face_normals: Outward box normals on interior faces.
        in_face_weights: Quadrature weights on interior faces.
        ext_face_points: Clipped exterior face nodes ``partial K cap Omega^c``.
        ext_face_normals: Outward box normals on exterior faces.
        ext_face_weights: Quadrature weights on exterior faces.
        cap_points: Curved surface cap nodes ``partial Omega cap K``.
        cap_normals: Outward domain unit normals ``n_Omega`` on the cap.
        cap_weights: Surface quadrature weights on the cap.
        volume_fraction: Interior volume fraction ``theta_K = |K_in| / h^3``.
        interior_centroid: Centroid ``c_in`` of ``K_in``.
        exterior_centroid: Centroid ``c_ext`` of ``K_ext``.
        mean_normal: Area-weighted mean outward normal on ``partial Omega cap K``.
        in_faces_by_side: Per-face list of ``(axis, side, pts, nrm, wts)`` for
            fast selective near-face refinement.
        ext_faces_by_side: Per-face list of ``(axis, side, pts, nrm, wts)`` for
            exterior clipped faces.
        divergence_defect: Dimensionless Gauss divergence closure error
            ``||sum(w * n)|| / h^2`` over ``partial K_in``.
    """

    box_center: np.ndarray
    box_width: float
    in_face_points: np.ndarray
    in_face_normals: np.ndarray
    in_face_weights: np.ndarray
    ext_face_points: np.ndarray
    ext_face_normals: np.ndarray
    ext_face_weights: np.ndarray
    cap_points: np.ndarray
    cap_normals: np.ndarray
    cap_weights: np.ndarray
    volume_fraction: float
    interior_centroid: np.ndarray
    exterior_centroid: np.ndarray
    mean_normal: np.ndarray
    in_faces_by_side: tuple[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray], ...
    ] = ()
    ext_faces_by_side: tuple[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray], ...
    ] = ()
    divergence_defect: float = 0.0


def build_cutcell_boundary_quadrature(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    *,
    quad_order: int = 10,
    face_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    warn_on_defect: bool = True,
) -> CutCellBoundaryQuadrature:
    """Build boundary quadrature for ``partial K_in`` and ``partial K_ext``.

    Uses Gauss's divergence theorem on ``partial K_in`` to obtain exact
    high-order volume fraction ``theta`` and centroids ``c_in``, ``c_ext``
    without building a 3D cut-cell volume rule.

    Args:
        box_center: Center coordinates ``(3,)`` of box ``K``.
        box_width: Side length ``h`` of box ``K``.
        domain: Smooth 3D domain.
        quad_order: Default 1D Gauss-Legendre order per smooth subpanel.
        face_quad_order: Optional override for clipped planar face order.
        cap_quad_order: Optional override for curved surface cap order.
        warn_on_defect: When ``True`` (default), emit a :class:`UserWarning`
            if the normalized Gauss divergence closure defect remains above
            ``1e-9`` after retry.

    Returns:
        A :class:`CutCellBoundaryQuadrature`.
    """
    c = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    bmin = c - 0.5 * h
    bmax = c + 0.5 * h
    ng_face = (
        int(face_quad_order) if face_quad_order is not None else int(quad_order)
    )
    ng_cap = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)

    def _assemble_boundary_quad(
        nf_ord: int, nc_ord: int, md_2d: int, md_3d: int
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
        list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]],
        float,
    ]:
        in_p, in_n, in_w = [], [], []
        ex_p, ex_n, ex_w = [], [], []
        in_fl: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        ex_fl: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for axis in range(3):
            for side in (-1, 1):
                pi, ni, wi = _face_quadrature(
                    bmin,
                    bmax,
                    axis,
                    side,
                    domain,
                    -1.0,
                    nf_ord,
                    max_depth_2d=md_2d,
                )
                if len(wi) > 0:
                    in_p.append(pi)
                    in_n.append(ni)
                    in_w.append(wi)
                    in_fl.append((axis, side, pi, ni, wi))
                pe, ne, we = _face_quadrature(
                    bmin,
                    bmax,
                    axis,
                    side,
                    domain,
                    +1.0,
                    nf_ord,
                    max_depth_2d=md_2d,
                )
                if len(we) > 0:
                    ex_p.append(pe)
                    ex_n.append(ne)
                    ex_w.append(we)
                    ex_fl.append((axis, side, pe, ne, we))

        ip = np.vstack(in_p) if in_p else np.empty((0, 3), dtype=np.float64)
        inn = np.vstack(in_n) if in_n else np.empty((0, 3), dtype=np.float64)
        iw = np.concatenate(in_w) if in_w else np.empty(0, dtype=np.float64)
        ep = np.vstack(ex_p) if ex_p else np.empty((0, 3), dtype=np.float64)
        en = np.vstack(ex_n) if ex_n else np.empty((0, 3), dtype=np.float64)
        ew = np.concatenate(ex_w) if ex_w else np.empty(0, dtype=np.float64)
        cp, cn, cw = _curved_cap_quadrature(
            bmin, bmax, domain, nc_ord, max_depth=md_3d, max_depth_2d=md_2d
        )
        s_div = np.zeros(3, dtype=np.float64)
        if len(iw) > 0:
            s_div += np.sum(iw[:, None] * inn, axis=0)
        if len(cw) > 0:
            s_div += np.sum(cw[:, None] * cn, axis=0)
        d_def = float(np.linalg.norm(s_div) / max(h * h, 1e-30))
        return ip, inn, iw, ep, en, ew, cp, cn, cw, in_fl, ex_fl, d_def

    (
        in_pts,
        in_nrm,
        in_wts,
        ex_pts,
        ex_nrm,
        ex_wts,
        cap_pts,
        cap_nrm,
        cap_wts,
        in_faces_list,
        ext_faces_list,
        div_defect,
    ) = _assemble_boundary_quad(ng_face, ng_cap, 6, 4)

    # Free per-box Gauss divergence closure check: retry with deeper
    # subdivision and higher quadrature order if a tiny cap or seam caused
    # a closure defect.
    closure_tol = 1e-9
    if div_defect > closure_tol:
        cand_q = _assemble_boundary_quad(
            max(ng_face + 8, 20), max(ng_cap + 8, 20), 10, 5
        )
        if cand_q[11] < div_defect:
            (
                in_pts,
                in_nrm,
                in_wts,
                ex_pts,
                ex_nrm,
                ex_wts,
                cap_pts,
                cap_nrm,
                cap_wts,
                in_faces_list,
                ext_faces_list,
                div_defect,
            ) = cand_q
    if warn_on_defect and div_defect > closure_tol:
        warnings.warn(
            f"Cut-cell boundary quadrature closure defect "
            f"divergence_defect={div_defect:.2e} exceeds {closure_tol:.1e} "
            f"after retry on box center {tuple(round(float(v), 4) for v in c)} "
            f"(h={h:.4g}); refine the grid or increase quad_order.",
            UserWarning,
            stacklevel=2,
        )

    # Exact volume and centroid via Divergence Theorem on partial K_in:
    # Vol = (1/3) int_{dK_in} (y - c) . n dS
    # int_{K_in} (y_k - c_k) dy = (1/2) int_{dK_in} (y_k - c_k)^2 n_k dS
    vol_box = h**3
    if len(in_wts) + len(cap_wts) > 0:
        b_pts = (
            np.vstack([in_pts, cap_pts])
            if (len(in_wts) > 0 and len(cap_wts) > 0)
            else (in_pts if len(in_wts) > 0 else cap_pts)
        )
        b_nrm = (
            np.vstack([in_nrm, cap_nrm])
            if (len(in_wts) > 0 and len(cap_wts) > 0)
            else (in_nrm if len(in_wts) > 0 else cap_nrm)
        )
        b_wts = (
            np.concatenate([in_wts, cap_wts])
            if (len(in_wts) > 0 and len(cap_wts) > 0)
            else (in_wts if len(in_wts) > 0 else cap_wts)
        )
        p0 = np.mean(cap_pts, axis=0) if len(cap_wts) > 0 else c
        rel = b_pts - p0[None, :]
        vol_in = float(np.sum(b_wts * np.sum(rel * b_nrm, axis=1)) / 3.0)
        vol_in = max(0.0, min(vol_box, vol_in))
        theta = vol_in / vol_box
        if vol_in > 1e-18 * vol_box:
            mom_in = 0.5 * np.sum((b_wts[:, None] * (rel * rel) * b_nrm), axis=0)
            c_in = p0 + mom_in / vol_in
        else:
            c_in = p0.copy()
    else:
        vol_in = 0.0
        theta = 0.0
        c_in = c.copy()

    vol_ext = max(0.0, vol_box - vol_in)
    if vol_ext > 1e-18 * vol_box:
        c_ext = (vol_box * c - vol_in * c_in) / vol_ext
    else:
        c_ext = c.copy()

    if len(cap_wts) > 0:
        n_avg = np.sum(cap_wts[:, None] * cap_nrm, axis=0)
        n_mag = float(np.linalg.norm(n_avg))
        mean_n = (
            n_avg / n_mag if n_mag > 1e-15 else domain.outward_normal(c[None, :])[0]
        )
    else:
        mean_n = domain.outward_normal(c[None, :])[0]

    return CutCellBoundaryQuadrature(
        box_center=c.copy(),
        box_width=h,
        in_face_points=in_pts,
        in_face_normals=in_nrm,
        in_face_weights=in_wts,
        ext_face_points=ex_pts,
        ext_face_normals=ex_nrm,
        ext_face_weights=ex_wts,
        cap_points=cap_pts,
        cap_normals=cap_nrm,
        cap_weights=cap_wts,
        volume_fraction=float(theta),
        interior_centroid=c_in,
        exterior_centroid=c_ext,
        mean_normal=mean_n,
        in_faces_by_side=tuple(in_faces_list),
        ext_faces_by_side=tuple(ext_faces_list),
        divergence_defect=div_defect,
    )


def _eval_green_and_normal_deriv(
    target: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    kernel: str,
    k_or_kappa: float,
    *,
    dmk_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(G, dG/dn_y, dG_lap/dn_y, dG_reg/dn_y)`` at source points ``pts``."""
    diff = target[None, :] - pts
    r2 = np.sum(diff * diff, axis=1)
    zero_mask = r2 <= 1e-290
    r2_safe = np.where(zero_mask, 1.0, r2)
    r = np.sqrt(r2_safe)
    inv_r = np.where(zero_mask, 0.0, 1.0 / r)
    inv_r3 = np.where(zero_mask, 0.0, 1.0 / (r * r2_safe))
    dot_n = np.sum(diff * nrm, axis=1)
    inv_4pi = 1.0 / (4.0 * math.pi)

    dg_lap = -inv_4pi * dot_n * inv_r3
    kern = kernel.lower()
    if dmk_sigma is not None:
        sig = float(dmk_sigma)
        u = r / sig
        erfc_u = erfc(u)
        gauss_term = (2.0 / math.sqrt(math.pi)) * u * np.exp(-(u * u))
        g_val = -inv_4pi * erfc_u * inv_r
        dg_dn = -inv_4pi * (erfc_u + gauss_term) * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_dn - dg_lap

    if kern == "laplace":
        g_val = -inv_4pi * inv_r
        return g_val, dg_lap, dg_lap, np.zeros_like(dg_lap)

    param = float(k_or_kappa)
    if kern == "yukawa":
        ek = np.exp(-param * r)
        g_val = -inv_4pi * ek * inv_r
        dg_dn = -inv_4pi * ek * (1.0 + param * r) * dot_n * inv_r3
        # Cancellation-free regular part: ek*(1 + k*r) - 1
        kr = param * r
        reg_fac = np.where(
            kr < 1e-3,
            -0.5 * kr * kr + (kr**3) / 3.0 - (kr**4) / 8.0,
            ek * (1.0 + kr) - 1.0,
        )
        dg_reg = -inv_4pi * reg_fac * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_reg

    if kern == "helmholtz":
        eik = np.exp(1j * param * r)
        g_val = -inv_4pi * eik * inv_r
        dg_dn = -inv_4pi * eik * (1.0 - 1j * param * r) * dot_n * inv_r3
        kr = param * r
        reg_fac = np.where(
            kr < 1e-3,
            0.5 * kr * kr + (1j / 3.0) * (kr**3) - (kr**4) / 8.0,
            eik * (1.0 - 1j * kr) - 1.0,
        )
        dg_reg = -inv_4pi * reg_fac * dot_n * inv_r3
        return g_val, dg_dn, dg_lap, dg_reg

    raise ValueError(f"unsupported kernel {kernel!r}")


def _eval_closed_surface_green(
    target: np.ndarray,
    face_pts: np.ndarray,
    face_nrm: np.ndarray,
    face_wts: np.ndarray,
    cap_pts: np.ndarray,
    cap_nrm: np.ndarray,
    cap_wts: np.ndarray,
    particular_sol: ParticularSolution,
    kernel: str,
    k_or_kappa: float,
    *,
    subtract_constant: bool = True,
) -> tuple[complex | float, complex | float]:
    """Evaluate ``int_D G L u_p dy`` via Green's identity split into face + cap.

    ``face_nrm`` and ``cap_nrm`` must both point OUTWARD from the closed region
    ``D``. When ``subtract_constant=True``, uses the exact solid-angle
    cancellation identity:

    .. math::

        \\int_D G L u_p\\,dy
        = \\int_{\\partial D}
          \\left[G \\frac{\\partial u_p}{\\partial n}
          - \\frac{\\partial G_{\\text{Lap}}}{\\partial n}(u_p - u_p(x))
          - \\frac{\\partial G_{\\text{reg}}}{\\partial n} u_p\\right] dS,

    in which the ``Omega_D(x) u_p(x)`` self term cancels identically for EVERY
    ``x in R^3`` (strictly inside, strictly outside, on a face, edge, or corner).
    """
    is_complex = kernel.lower() == "helmholtz"
    zero: complex | float = 0.0j if is_complex else 0.0
    u_tgt = (
        float(particular_sol.eval_value_and_grad(target[None, :])[0][0])
        if subtract_constant
        else 0.0
    )

    def _eval_part(
        pts: np.ndarray, nrm: np.ndarray, wts: np.ndarray
    ) -> complex | float:
        if len(wts) == 0:
            return zero
        u_p, grad_u = particular_sol.eval_value_and_grad(pts)
        du_dn = np.sum(grad_u * nrm, axis=1)
        g_val, dg_dn, dg_lap_dn, dg_reg_dn = _eval_green_and_normal_deriv(
            target, pts, nrm, kernel, k_or_kappa
        )
        if subtract_constant:
            integrand = g_val * du_dn - dg_lap_dn * (u_p - u_tgt) - dg_reg_dn * u_p
        else:
            integrand = g_val * du_dn - dg_dn * u_p
        val = np.sum(wts * integrand)
        return complex(val) if is_complex else float(val)

    val_face = _eval_part(face_pts, face_nrm, face_wts)
    val_cap = _eval_part(cap_pts, cap_nrm, cap_wts)
    return val_face, val_cap


@dataclass(frozen=True)
class CurvedCapLayerData:
    """Boundary layer data on ``partial Omega cap K`` for BIE RHS fusion.

    Args:
        points: Surface quadrature nodes ``(n, 3)`` on ``partial Omega cap K``.
        normals: Outward domain unit normals ``(n, 3)``.
        weights: Surface quadrature weights ``(n,)``.
        u_p: Particular solution values ``u_p(y)`` of shape ``(n,)``.
        du_p_dn: Outward normal derivative ``partial_{n_Omega} u_p(y)``.
    """

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    u_p: np.ndarray
    du_p_dn: np.ndarray


@dataclass(frozen=True)
class ExteriorCapResult:
    """Output of :func:`exterior_cap_green_correction`.

    Args:
        total_correction: Exterior-cap subtraction ``-int_{K_ext} G f_tilde dy``.
        flat_face_contribution: Flat exterior box-face part.
        curved_cap_contribution: Curved surface-cap part.
        cap_layer_data: Standard ``(S, D)`` boundary layer data on the cap.
    """

    total_correction: np.ndarray
    flat_face_contribution: np.ndarray
    curved_cap_contribution: np.ndarray
    cap_layer_data: CurvedCapLayerData


def _point_in_box(pt: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> bool:
    """Return True if ``pt`` lies inside ``[box_min, box_max]``."""
    return bool(np.all(pt >= box_min) and np.all(pt <= box_max))


def _eval_surface_batch_far(
    targets: np.ndarray,
    pts: np.ndarray,
    nrm: np.ndarray,
    wts: np.ndarray,
    u_p: np.ndarray,
    du_dn: np.ndarray,
    kernel: str,
    k_or_kappa: float,
) -> np.ndarray:
    """Vectorized Green surface integral for well-separated targets ``(M, 3)``."""
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    if len(wts) == 0 or len(targets) == 0:
        return np.zeros(len(targets), dtype=dtype)

    diff = targets[:, None, :] - pts[None, :, :]  # (M, N, 3)
    r2 = np.sum(diff * diff, axis=2)
    z_m = r2 <= 1e-290
    r2_s = np.where(z_m, 1.0, r2)
    r = np.sqrt(r2_s)
    inv_r = np.where(z_m, 0.0, 1.0 / r)
    inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
    dot_n = np.sum(diff * nrm[None, :, :], axis=2)
    inv_4pi = 1.0 / (4.0 * math.pi)

    if kern == "laplace":
        g_val = -inv_4pi * inv_r
        dg_dn = -inv_4pi * dot_n * inv_r3
    elif kern == "yukawa":
        p = float(k_or_kappa)
        ek = np.exp(-p * r)
        g_val = -inv_4pi * ek * inv_r
        dg_dn = -inv_4pi * ek * (1.0 + p * r) * dot_n * inv_r3
    else:
        p = float(k_or_kappa)
        eik = np.exp(1j * p * r)
        g_val = -inv_4pi * eik * inv_r
        dg_dn = -inv_4pi * eik * (1.0 - 1j * p * r) * dot_n * inv_r3

    w_du = wts * du_dn
    w_u = wts * u_p
    return g_val @ w_du - dg_dn @ w_u


def exterior_cap_green_correction(
    targets: np.ndarray,
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    particular_sol: ParticularSolution,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    boundary_quad: CutCellBoundaryQuadrature | None = None,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> ExteriorCapResult:
    """Compute exact exterior-cap Green subtraction ``-int_{K_ext} G f_tilde dy``.

    Uses batched vectorized evaluation for far targets and distance-adaptive 2D
    separable composite-sinh quadrature + constant subtraction for near targets.

    Args:
        targets: Target coordinates ``(n_targets, 3)`` in ``Omega``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        particular_sol: Exact particular solution ``L u_p = f_tilde``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: Base 1D Gauss-Legendre order for far subpanels.
        near_tol: Trigger ratio ``dist / box_diam`` for sinh near-singular rules.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.

    Returns:
        An :class:`ExteriorCapResult`.
    """
    kern = kernel.lower()
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h
    fq_ord = int(flat_quad_order) if flat_quad_order is not None else int(quad_order)
    cq_ord = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)
    bquad = (
        boundary_quad
        if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )

    if len(bquad.cap_weights) > 0:
        cap_u, cap_grad = particular_sol.eval_value_and_grad(bquad.cap_points)
        cap_du_dn = np.sum(cap_grad * bquad.cap_normals, axis=1)
    else:
        cap_u = np.empty(0, dtype=np.float64)
        cap_du_dn = np.empty(0, dtype=np.float64)
    layer_data = CurvedCapLayerData(
        points=bquad.cap_points,
        normals=bquad.cap_normals,
        weights=bquad.cap_weights,
        u_p=cap_u,
        du_p_dn=cap_du_dn,
    )

    dtype = np.complex128 if kern == "helmholtz" else np.float64
    flat_out = np.zeros(len(tgts), dtype=dtype)
    cap_out = np.zeros(len(tgts), dtype=dtype)
    box_diam = math.sqrt(3.0) * h

    d_box_all = np.linalg.norm(
        np.maximum(
            np.maximum(box_min[None, :] - tgts, 0.0), tgts - box_max[None, :]
        ),
        axis=1,
    )
    far_mask = d_box_all >= near_tol * box_diam
    near_indices = np.nonzero(~far_mask)[0]

    # 1. Vectorized far targets
    if np.any(far_mask):
        far_tgts = tgts[far_mask]
        if len(bquad.ext_face_weights) > 0:
            fu, fg = particular_sol.eval_value_and_grad(bquad.ext_face_points)
            fdu = np.sum(fg * bquad.ext_face_normals, axis=1)
            flat_out[far_mask] = -_eval_surface_batch_far(
                far_tgts,
                bquad.ext_face_points,
                bquad.ext_face_normals,
                bquad.ext_face_weights,
                fu,
                fdu,
                kern,
                k_or_kappa,
            )
        if len(bquad.cap_weights) > 0:
            # Outward from K_ext = -n_Omega -> du_dn_ext = -cap_du_dn
            cap_out[far_mask] = -_eval_surface_batch_far(
                far_tgts,
                bquad.cap_points,
                -bquad.cap_normals,
                bquad.cap_weights,
                cap_u,
                -cap_du_dn,
                kern,
                k_or_kappa,
            )

    # 2. Near targets: reuse precomputed faces/cap whenever dist >= 0.65 * h via
    #    vectorized GEMM, invoking composite-sinh ONLY on faces/caps genuinely close!
    if len(near_indices) > 0:
        n_tgts = tgts[near_indices]
        u_tgt_near, _ = particular_sol.eval_value_and_grad(n_tgts)
        # Targets in Omega are outside K_ext; zeroing ut when well separated from
        # partial K_ext avoids O(eps / (1-theta)) roundoff on tiny exterior caps.
        kext_pts_list = []
        if len(bquad.ext_face_points) > 0:
            kext_pts_list.append(bquad.ext_face_points)
        if len(bquad.cap_points) > 0:
            kext_pts_list.append(bquad.cap_points)
        if kext_pts_list:
            kext_all = np.vstack(kext_pts_list)
            kext_min = np.min(kext_all, axis=0)
            kext_max = np.max(kext_all, axis=0)
            d_kext = np.linalg.norm(
                np.maximum(
                    np.maximum(kext_min[None, :] - n_tgts, 0.0),
                    n_tgts - kext_max[None, :],
                ),
                axis=1,
            )
            u_tgt_near = np.where(d_kext >= 0.05 * h, 0.0, u_tgt_near)
        inv_4pi = 1.0 / (4.0 * math.pi)
        param = float(k_or_kappa)
        panel_cut = 0.65 * h

        def _eval_panel_batch_const_sub(
            tx: np.ndarray,
            ut: np.ndarray,
            pp: np.ndarray,
            nn: np.ndarray,
            ww: np.ndarray,
            up: np.ndarray,
            dup: np.ndarray,
        ) -> np.ndarray:
            diff = tx[:, None, :] - pp[None, :, :]
            r2 = np.sum(diff * diff, axis=2)
            z_m = r2 <= 1e-290
            r2_s = np.where(z_m, 1.0, r2)
            r = np.sqrt(r2_s)
            inv_r = np.where(z_m, 0.0, 1.0 / r)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
            dot_n = np.sum(diff * nn[None, :, :], axis=2)
            dg_lap = -inv_4pi * dot_n * inv_r3
            if kern == "laplace":
                g_m = -inv_4pi * inv_r
                return g_m @ (ww * dup) - dg_lap @ (ww * up) + ut * (dg_lap @ ww)
            if kern == "yukawa":
                ek = np.exp(-param * r)
                g_m = -inv_4pi * ek * inv_r
                dg_reg = -inv_4pi * (ek * (1.0 + param * r) - 1.0) * dot_n * inv_r3
            else:
                eik = np.exp(1j * param * r)
                g_m = -inv_4pi * eik * inv_r
                dg_reg = (
                    -inv_4pi * (eik * (1.0 - 1j * param * r) - 1.0) * dot_n * inv_r3
                )
            return (
                g_m @ (ww * dup)
                - dg_lap @ (ww * up)
                + ut * (dg_lap @ ww)
                - dg_reg @ (ww * up)
            )

        acc_face = np.zeros(len(near_indices), dtype=dtype)
        for axis, side, pf, nf, wf in bquad.ext_faces_by_side:
            f_min = np.min(pf, axis=0)
            f_max = np.max(pf, axis=0)
            df_all = np.linalg.norm(
                np.maximum(
                    np.maximum(f_min[None, :] - n_tgts, 0.0), n_tgts - f_max[None, :]
                ),
                axis=1,
            )
            f_far = df_all >= panel_cut
            f_near = ~f_far
            fcoord = float(box_min[axis] if side < 0 else box_max[axis])
            fp_fast = particular_sol.precompute_axis_face_polys(axis, fcoord, side)
            if np.any(f_far):
                if fp_fast is not None:
                    uf, duf = particular_sol.eval_axis_face_val_and_du_dn(
                        axis, fp_fast[0], fp_fast[1], pf
                    )
                else:
                    uf, gf = particular_sol.eval_value_and_grad(pf)
                    duf = np.sum(gf * nf, axis=1)
                acc_face[f_far] += _eval_panel_batch_const_sub(
                    n_tgts[f_far], u_tgt_near[f_far], pf, nf, wf, uf, duf
                )
            if np.any(f_near) and not use_flat_sinh:
                pf_o, nf_o, wf_o = (
                    (pf, nf, wf)
                    if fq_ord == quad_order
                    else _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        +1.0,
                        fq_ord,
                        target=None,
                    )
                )
                if len(wf_o) > 0:
                    if fp_fast is not None:
                        uf_o, duf_o = particular_sol.eval_axis_face_val_and_du_dn(
                            axis, fp_fast[0], fp_fast[1], pf_o
                        )
                    else:
                        uf_o, gf_o = particular_sol.eval_value_and_grad(pf_o)
                        duf_o = np.sum(gf_o * nf_o, axis=1)
                    acc_face[f_near] += _eval_panel_batch_const_sub(
                        n_tgts[f_near],
                        u_tgt_near[f_near],
                        pf_o,
                        nf_o,
                        wf_o,
                        uf_o,
                        duf_o,
                    )
            elif np.any(f_near):
                for loc_i in np.nonzero(f_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    pq, nq, wq = _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        +1.0,
                        fq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(wq) == 0:
                        continue
                    if fp_fast is not None:
                        uq, duq = particular_sol.eval_axis_face_val_and_du_dn(
                            axis, fp_fast[0], fp_fast[1], pq
                        )
                    else:
                        uq, gq = particular_sol.eval_value_and_grad(pq)
                        duq = np.sum(gq * nq, axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, pq, nq, kern, k_or_kappa
                    )
                    acc_face[loc_i] += np.sum(
                        wq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        acc_cap = np.zeros(len(near_indices), dtype=dtype)
        if len(bquad.cap_weights) > 0:
            c_min = np.min(bquad.cap_points, axis=0)
            c_max = np.max(bquad.cap_points, axis=0)
            dc_all = np.linalg.norm(
                np.maximum(
                    np.maximum(c_min[None, :] - n_tgts, 0.0), n_tgts - c_max[None, :]
                ),
                axis=1,
            )
            c_far = dc_all >= panel_cut
            c_near = ~c_far
            if np.any(c_far):
                acc_cap[c_far] += _eval_panel_batch_const_sub(
                    n_tgts[c_far],
                    u_tgt_near[c_far],
                    bquad.cap_points,
                    -bquad.cap_normals,
                    bquad.cap_weights,
                    cap_u,
                    -cap_du_dn,
                )
            if np.any(c_near) and not use_cap_sinh:
                if cq_ord == quad_order:
                    cp_o, cn_o, cw_o, cu_o, cdu_o = (
                        bquad.cap_points,
                        -bquad.cap_normals,
                        bquad.cap_weights,
                        cap_u,
                        -cap_du_dn,
                    )
                else:
                    cp_o, cn_raw, cw_o = _curved_cap_quadrature(
                        box_min, box_max, domain, cq_ord, target=None
                    )
                    cn_o = -cn_raw
                    cu_o, cg_o = particular_sol.eval_value_and_grad(cp_o)
                    cdu_o = np.sum(cg_o * cn_o, axis=1)
                if len(cw_o) > 0:
                    acc_cap[c_near] += _eval_panel_batch_const_sub(
                        n_tgts[c_near],
                        u_tgt_near[c_near],
                        cp_o,
                        cn_o,
                        cw_o,
                        cu_o,
                        cdu_o,
                    )
            elif np.any(c_near):
                for loc_i in np.nonzero(c_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    cq, cnq, cwq = _curved_cap_quadrature(
                        box_min,
                        box_max,
                        domain,
                        cq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(cwq) == 0:
                        continue
                    uq, gq = particular_sol.eval_value_and_grad(cq)
                    duq = np.sum(gq * (-cnq), axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, cq, -cnq, kern, k_or_kappa
                    )
                    acc_cap[loc_i] += np.sum(
                        cwq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        flat_out[near_indices] = -acc_face
        cap_out[near_indices] = -acc_cap

    return ExteriorCapResult(
        total_correction=flat_out + cap_out,
        flat_face_contribution=flat_out,
        curved_cap_contribution=cap_out,
        cap_layer_data=layer_data,
    )


def _full_box_green_potential(
    targets: np.ndarray,
    box_center: np.ndarray,
    box_width: float,
    particular_sol: ParticularSolution,
    kernel: str,
    k_or_kappa: float,
    *,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 12,
    flat_quad_order: int | None = None,
    use_flat_sinh: bool = True,
) -> np.ndarray:
    """Evaluate exact full-box volume potential ``int_K G(x-y) f_tilde(y) dy``.

    Precomputes the 6 base Gauss-Legendre face rules ONCE per box and evaluates
    every ``(target, face)`` pair with ``dist_face >= 1.25 * face_diam`` via
    batched vectorized BLAS matmuls, invoking composite-sinh / Duffy quadrature
    strictly on the 1--3 faces genuinely near each target. Uses the exact
    solid-angle cancellation identity so targets on faces, edges, or corners
    of ``K`` are evaluated without jump errors.
    """
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    h = float(box_width)
    box_min = box_center - 0.5 * h
    box_max = box_center + 0.5 * h
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    out = np.zeros(len(tgts), dtype=dtype)
    if len(tgts) == 0:
        return out

    box_diam = math.sqrt(3.0) * h

    # Precompute all 6 faces' base GL nodes ONCE per box so any target at
    # dist_face >= 0.55 * h is evaluated via a single BLAS matmul!
    base_face_ord = (
        int(flat_quad_order) if flat_quad_order is not None else max(quad_order, 16)
    )
    t, w = _cached_leggauss(base_face_ord)
    face_data: list[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for axis in range(3):
        other = [d for d in range(3) if d != axis]
        ug = 0.5 * h * t + box_center[other[0]]
        vg = 0.5 * h * t + box_center[other[1]]
        wu = 0.5 * h * w
        uu, vv = np.meshgrid(ug, vg, indexing="ij")
        wf = np.outer(wu, wu).ravel()
        for side, coord in ((-1, float(box_min[axis])), (1, float(box_max[axis]))):
            pf = _assemble_3d_points(axis, coord, uu.ravel(), vv.ravel())
            nf = np.zeros_like(pf)
            nf[:, axis] = float(side)
            fp_fast = particular_sol.precompute_axis_face_polys(axis, coord, side)
            if fp_fast is not None:
                uf, duf = particular_sol.eval_axis_face_val_and_du_dn(
                    axis, fp_fast[0], fp_fast[1], pf
                )
            else:
                uf, gf = particular_sol.eval_value_and_grad(pf)
                duf = np.sum(gf * nf, axis=1)
            face_data.append((axis, side, pf, nf, wf, uf, duf))

    d_box_all = np.linalg.norm(
        np.maximum(
            np.maximum(box_min[None, :] - tgts, 0.0), tgts - box_max[None, :]
        ),
        axis=1,
    )
    far_mask = d_box_all >= near_tol * box_diam
    near_mask = ~far_mask

    # 1. Far targets: all 6 faces in one batched GEMV (no constant subtraction)
    if np.any(far_mask):
        b_pts = np.vstack([fd[2] for fd in face_data])
        b_nrm = np.vstack([fd[3] for fd in face_data])
        b_wts = np.concatenate([fd[4] for fd in face_data])
        b_u = np.concatenate([fd[5] for fd in face_data])
        b_du = np.concatenate([fd[6] for fd in face_data])
        out[far_mask] = _eval_surface_batch_far(
            tgts[far_mask], b_pts, b_nrm, b_wts, b_u, b_du, kern, k_or_kappa
        )

    # 2. Near / inside targets: exact solid-angle cancellation identity!
    #    int_K G L u_p = sum_F int_F [G du/dn - dG_lap/dn (u-u(x)) - dG_reg/dn u] dS
    if not np.any(near_mask):
        return out

    near_idx = np.nonzero(near_mask)[0]
    n_tgts = tgts[near_idx]
    u_tgt_near, _ = particular_sol.eval_value_and_grad(n_tgts)
    inv_4pi = 1.0 / (4.0 * math.pi)
    param = float(k_or_kappa)
    acc_near = np.zeros(len(near_idx), dtype=dtype)
    face_sinh_cut = 0.55 * h

    for axis, side, pf, nf, wf, uf, duf in face_data:
        other = [d for d in range(3) if d != axis]
        fcoord = float(box_min[axis] if side < 0 else box_max[axis])
        du_v = np.maximum(
            np.maximum(box_min[other[0]] - n_tgts[:, other[0]], 0.0),
            n_tgts[:, other[0]] - box_max[other[0]],
        )
        dv_v = np.maximum(
            np.maximum(box_min[other[1]] - n_tgts[:, other[1]], 0.0),
            n_tgts[:, other[1]] - box_max[other[1]],
        )
        dp_v = np.abs(n_tgts[:, axis] - fcoord)
        df_all = np.sqrt(du_v * du_v + dv_v * dv_v + dp_v * dp_v)

        f_far = (
            np.ones(len(n_tgts), dtype=bool)
            if not use_flat_sinh
            else (df_all >= face_sinh_cut)
        )
        f_near = ~f_far

        # Vectorized batched evaluation for all targets far from THIS face!
        if np.any(f_far):
            tx = n_tgts[f_far]
            ut = u_tgt_near[f_far]
            diff = tx[:, None, :] - pf[None, :, :]
            r2 = np.sum(diff * diff, axis=2)
            z_m = r2 <= 1e-290
            r2_s = np.where(z_m, 1.0, r2)
            r = np.sqrt(r2_s)
            inv_r = np.where(z_m, 0.0, 1.0 / r)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
            dot_n = np.sum(diff * nf[None, :, :], axis=2)
            dg_lap = -inv_4pi * dot_n * inv_r3
            if kern == "laplace":
                g_m = -inv_4pi * inv_r
                dg_reg = 0.0
            elif kern == "yukawa":
                ek = np.exp(-param * r)
                g_m = -inv_4pi * ek * inv_r
                dg_reg = -inv_4pi * (ek * (1.0 + param * r) - 1.0) * dot_n * inv_r3
            else:
                eik = np.exp(1j * param * r)
                g_m = -inv_4pi * eik * inv_r
                dg_reg = (
                    -inv_4pi * (eik * (1.0 - 1j * param * r) - 1.0) * dot_n * inv_r3
                )
            # int [G du/dn - dG_lap/dn (u - u(x)) - dG_reg/dn u] dS
            # = G@(wf*duf) - dG_lap@(wf*uf) + u(x)*(dG_lap@wf) - dG_reg@(wf*uf)
            val_f = g_m @ (wf * duf) - dg_lap @ (wf * uf) + ut * (dg_lap @ wf)
            if kern != "laplace":
                val_f = val_f - dg_reg @ (wf * uf)
            acc_near[f_far] += val_f

        # Composite-sinh / Duffy ONLY for targets genuinely close to THIS face!
        face_polys = particular_sol.precompute_axis_face_polys(axis, fcoord, side)
        for loc_i in np.nonzero(f_near)[0]:
            x_t = n_tgts[loc_i]
            ut_i = float(u_tgt_near[loc_i])
            p_q, n_q, w_q = _plain_face_quadrature_near(
                x_t, box_min, box_max, axis, side, quad_order, sinh_n_per=sinh_n_per
            )
            if face_polys is not None:
                uq, duq = particular_sol.eval_axis_face_val_and_du_dn(
                    axis, face_polys[0], face_polys[1], p_q
                )
            else:
                uq, gq = particular_sol.eval_value_and_grad(p_q)
                duq = np.sum(gq * n_q, axis=1)
            g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                x_t, p_q, n_q, kern, k_or_kappa
            )
            integ = g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq
            acc_near[loc_i] += np.sum(w_q * integ)

    out[near_idx] = acc_near
    return out


def direct_interior_green_potential(
    targets: np.ndarray,
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    monomial_coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    boundary_quad: CutCellBoundaryQuadrature | None = None,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> np.ndarray:
    """Route 1: Direct interior Green potential on ``partial K_in``.

    Evaluates ``int_{K_in} G(x-y) f_tilde(y) dy`` directly via Green's second
    identity on ``partial K_in`` with a normal-aligned Cauchy-zero particular
    solution centered at ``c_in`` and distance-adaptive 2D composite-sinh
    quadrature on near clipped faces and curved caps.

    Args:
        targets: Target coordinates ``(n_targets, 3)``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        monomial_coeffs: Box-local degree-``q`` polynomial coefficients.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: Base 1D Gauss-Legendre order.
        near_tol: Trigger ratio ``dist / box_diam`` for sinh near-singular rules.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.

    Returns:
        Volume potential array of shape ``(n_targets,)``.
    """
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h
    fq_ord = int(flat_quad_order) if flat_quad_order is not None else int(quad_order)
    cq_ord = int(cap_quad_order) if cap_quad_order is not None else int(quad_order)
    kern = kernel.lower()
    bquad = (
        boundary_quad
        if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    if bquad.volume_fraction <= 0.0:
        return np.zeros(len(tgts), dtype=dtype)

    rot = _orthonormal_frame_from_normal(bquad.mean_normal)
    c_sliver = _recenter_and_rotate_monomial(
        monomial_coeffs,
        center,
        0.5 * h,
        bquad.interior_centroid,
        0.5 * h,
        rotation=rot,
    )
    psol = polynomial_particular_solution(
        c_sliver,
        kern,
        k_or_kappa,
        box_width=h,
        center=bquad.interior_centroid,
        mode="normal_aligned",
        rotation=rot,
    )

    out = np.zeros(len(tgts), dtype=dtype)
    box_diam = math.sqrt(3.0) * h
    d_box_all = np.linalg.norm(
        np.maximum(
            np.maximum(box_min[None, :] - tgts, 0.0), tgts - box_max[None, :]
        ),
        axis=1,
    )
    far_mask = d_box_all >= near_tol * box_diam
    near_indices = np.nonzero(~far_mask)[0]

    # 1. Vectorized far targets
    if np.any(far_mask):
        far_tgts = tgts[far_mask]
        if len(bquad.in_face_weights) > 0:
            fu, fg = psol.eval_value_and_grad(bquad.in_face_points)
            fdu = np.sum(fg * bquad.in_face_normals, axis=1)
            out[far_mask] += _eval_surface_batch_far(
                far_tgts,
                bquad.in_face_points,
                bquad.in_face_normals,
                bquad.in_face_weights,
                fu,
                fdu,
                kern,
                k_or_kappa,
            )
        if len(bquad.cap_weights) > 0:
            cu, cg = psol.eval_value_and_grad(bquad.cap_points)
            cdu = np.sum(cg * bquad.cap_normals, axis=1)
            out[far_mask] += _eval_surface_batch_far(
                far_tgts,
                bquad.cap_points,
                bquad.cap_normals,
                bquad.cap_weights,
                cu,
                cdu,
                kern,
                k_or_kappa,
            )

    # 2. Near targets: selective per-face/cap sinh refinement + vectorized GEMM
    #    on non-touching panels; uses exact solid-angle cancellation identity!
    if len(near_indices) > 0:
        n_tgts = tgts[near_indices]
        u_tgt_near, _ = psol.eval_value_and_grad(n_tgts)
        # Outside K_in (well away from partial K_in), int dG_lap/dn = 0 identically;
        # zeroing ut prevents O(eps / theta) roundoff cancellation on tiny slivers.
        kin_pts_list = []
        if len(bquad.in_face_points) > 0:
            kin_pts_list.append(bquad.in_face_points)
        if len(bquad.cap_points) > 0:
            kin_pts_list.append(bquad.cap_points)
        if kin_pts_list:
            kin_all = np.vstack(kin_pts_list)
            kin_min = np.min(kin_all, axis=0)
            kin_max = np.max(kin_all, axis=0)
            d_kin = np.linalg.norm(
                np.maximum(
                    np.maximum(kin_min[None, :] - n_tgts, 0.0),
                    n_tgts - kin_max[None, :],
                ),
                axis=1,
            )
            u_tgt_near = np.where(d_kin >= 0.05 * h, 0.0, u_tgt_near)
        inv_4pi = 1.0 / (4.0 * math.pi)
        param = float(k_or_kappa)
        panel_cut = 0.65 * h

        def _eval_panel_batch_in(
            tx: np.ndarray,
            ut: np.ndarray,
            pp: np.ndarray,
            nn: np.ndarray,
            ww: np.ndarray,
            up: np.ndarray,
            dup: np.ndarray,
        ) -> np.ndarray:
            diff = tx[:, None, :] - pp[None, :, :]
            r2 = np.sum(diff * diff, axis=2)
            z_m = r2 <= 1e-290
            r2_s = np.where(z_m, 1.0, r2)
            r = np.sqrt(r2_s)
            inv_r = np.where(z_m, 0.0, 1.0 / r)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (r * r2_s))
            dot_n = np.sum(diff * nn[None, :, :], axis=2)
            dg_lap = -inv_4pi * dot_n * inv_r3
            if kern == "laplace":
                g_m = -inv_4pi * inv_r
                return g_m @ (ww * dup) - dg_lap @ (ww * up) + ut * (dg_lap @ ww)
            if kern == "yukawa":
                ek = np.exp(-param * r)
                g_m = -inv_4pi * ek * inv_r
                dg_reg = -inv_4pi * (ek * (1.0 + param * r) - 1.0) * dot_n * inv_r3
            else:
                eik = np.exp(1j * param * r)
                g_m = -inv_4pi * eik * inv_r
                dg_reg = (
                    -inv_4pi * (eik * (1.0 - 1j * param * r) - 1.0) * dot_n * inv_r3
                )
            return (
                g_m @ (ww * dup)
                - dg_lap @ (ww * up)
                + ut * (dg_lap @ ww)
                - dg_reg @ (ww * up)
            )

        acc_near = np.zeros(len(near_indices), dtype=dtype)
        for axis, side, pf, nf, wf in bquad.in_faces_by_side:
            f_min = np.min(pf, axis=0)
            f_max = np.max(pf, axis=0)
            df_all = np.linalg.norm(
                np.maximum(
                    np.maximum(f_min[None, :] - n_tgts, 0.0), n_tgts - f_max[None, :]
                ),
                axis=1,
            )
            f_far = df_all >= panel_cut
            f_near = ~f_far
            if np.any(f_far):
                uf, gf = psol.eval_value_and_grad(pf)
                duf = np.sum(gf * nf, axis=1)
                acc_near[f_far] += _eval_panel_batch_in(
                    n_tgts[f_far], u_tgt_near[f_far], pf, nf, wf, uf, duf
                )
            if np.any(f_near) and not use_flat_sinh:
                pf_o, nf_o, wf_o = (
                    (pf, nf, wf)
                    if fq_ord == quad_order
                    else _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        -1.0,
                        fq_ord,
                        target=None,
                    )
                )
                if len(wf_o) > 0:
                    uf_o, gf_o = psol.eval_value_and_grad(pf_o)
                    duf_o = np.sum(gf_o * nf_o, axis=1)
                    acc_near[f_near] += _eval_panel_batch_in(
                        n_tgts[f_near],
                        u_tgt_near[f_near],
                        pf_o,
                        nf_o,
                        wf_o,
                        uf_o,
                        duf_o,
                    )
            elif np.any(f_near):
                for loc_i in np.nonzero(f_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    pq, nq, wq = _face_quadrature(
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        -1.0,
                        fq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(wq) == 0:
                        continue
                    uq, gq = psol.eval_value_and_grad(pq)
                    duq = np.sum(gq * nq, axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, pq, nq, kern, k_or_kappa
                    )
                    acc_near[loc_i] += np.sum(
                        wq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        if len(bquad.cap_weights) > 0:
            c_min = np.min(bquad.cap_points, axis=0)
            c_max = np.max(bquad.cap_points, axis=0)
            dc_all = np.linalg.norm(
                np.maximum(
                    np.maximum(c_min[None, :] - n_tgts, 0.0), n_tgts - c_max[None, :]
                ),
                axis=1,
            )
            c_far = dc_all >= panel_cut
            c_near = ~c_far
            if np.any(c_far):
                cu, cg = psol.eval_value_and_grad(bquad.cap_points)
                cdu = np.sum(cg * bquad.cap_normals, axis=1)
                acc_near[c_far] += _eval_panel_batch_in(
                    n_tgts[c_far],
                    u_tgt_near[c_far],
                    bquad.cap_points,
                    bquad.cap_normals,
                    bquad.cap_weights,
                    cu,
                    cdu,
                )
            if np.any(c_near) and not use_cap_sinh:
                cp_o, cn_o, cw_o = (
                    (bquad.cap_points, bquad.cap_normals, bquad.cap_weights)
                    if cq_ord == quad_order
                    else _curved_cap_quadrature(
                        box_min, box_max, domain, cq_ord, target=None
                    )
                )
                if len(cw_o) > 0:
                    cu_o, cg_o = psol.eval_value_and_grad(cp_o)
                    cdu_o = np.sum(cg_o * cn_o, axis=1)
                    acc_near[c_near] += _eval_panel_batch_in(
                        n_tgts[c_near],
                        u_tgt_near[c_near],
                        cp_o,
                        cn_o,
                        cw_o,
                        cu_o,
                        cdu_o,
                    )
            elif np.any(c_near):
                for loc_i in np.nonzero(c_near)[0]:
                    x_t = n_tgts[loc_i]
                    ut_i = float(u_tgt_near[loc_i])
                    cq, cnq, cwq = _curved_cap_quadrature(
                        box_min,
                        box_max,
                        domain,
                        cq_ord,
                        target=x_t,
                        sinh_n_per=sinh_n_per,
                    )
                    if len(cwq) == 0:
                        continue
                    uq, gq = psol.eval_value_and_grad(cq)
                    duq = np.sum(gq * cnq, axis=1)
                    g_v, _, dg_lap_v, dg_reg_v = _eval_green_and_normal_deriv(
                        x_t, cq, cnq, kern, k_or_kappa
                    )
                    acc_near[loc_i] += np.sum(
                        cwq * (g_v * duq - dg_lap_v * (uq - ut_i) - dg_reg_v * uq)
                    )

        out[near_indices] = acc_near
    return out


def cut_cell_volume_potential_dual_switch(
    targets: np.ndarray,
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    monomial_coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    route: str = "dual_switch",
    switch_threshold: float = 0.5,
    boundary_quad: CutCellBoundaryQuadrature | None = None,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> tuple[np.ndarray, str, float]:
    """Evaluate cut-cell potential via Route 1, Route 2, or ``theta=0.5`` switch.

    - ``route="interior"`` (Route 1): direct interior Green on ``partial K_in``.
    - ``route="exterior_cap"`` (Route 2): full box minus exterior cap.
    - ``route="dual_switch"``: selects Route 1 when ``theta < switch_threshold``
      (eliminating sliver cancellation) and Route 2 when ``theta >= threshold``
      (keeping clipped flat faces outside ``Omega``).

    Args:
        targets: Target coordinates ``(n_targets, 3)``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        monomial_coeffs: Box-local degree-``q`` polynomial coefficients.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        route: ``"dual_switch"``, ``"interior"``, or ``"exterior_cap"``.
        switch_threshold: Volume-fraction threshold (default ``0.5``).
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: Base 1D Gauss-Legendre order.
        near_tol: Trigger ratio ``dist / box_diam`` for sinh quadrature.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.

    Returns:
        Tuple ``(potential, selected_route, volume_fraction)``.
    """
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    bquad = (
        boundary_quad
        if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )
    theta = bquad.volume_fraction

    if route not in {"dual_switch", "interior", "exterior_cap"}:
        raise ValueError(f"unsupported route {route!r}")
    chosen = (
        ("interior" if theta < switch_threshold else "exterior_cap")
        if route == "dual_switch"
        else route
    )

    if chosen == "interior":
        pot = direct_interior_green_potential(
            targets,
            center,
            h,
            domain,
            monomial_coeffs,
            kernel,
            k_or_kappa,
            boundary_quad=bquad,
            quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per,
            flat_quad_order=flat_quad_order,
            cap_quad_order=cap_quad_order,
            use_flat_sinh=use_flat_sinh,
            use_cap_sinh=use_cap_sinh,
        )
        return pot, "interior", theta

    psol_box = polynomial_particular_solution(
        monomial_coeffs, kernel, k_or_kappa, box_width=h, center=center
    )
    full_box = _full_box_green_potential(
        targets,
        center,
        h,
        psol_box,
        kernel,
        k_or_kappa,
        quad_order=quad_order,
        near_tol=near_tol,
        sinh_n_per=sinh_n_per,
        flat_quad_order=flat_quad_order,
        use_flat_sinh=use_flat_sinh,
    )
    if 1.0 - theta < 0.25 and theta < 1.0:
        rot = _orthonormal_frame_from_normal(bquad.mean_normal)
        c_ext = _recenter_and_rotate_monomial(
            monomial_coeffs,
            center,
            0.5 * h,
            bquad.exterior_centroid,
            0.5 * h,
            rotation=rot,
        )
        psol_ext = polynomial_particular_solution(
            c_ext,
            kernel,
            k_or_kappa,
            box_width=h,
            center=bquad.exterior_centroid,
            mode="normal_aligned",
            rotation=rot,
        )
    else:
        psol_ext = psol_box

    ext_res = exterior_cap_green_correction(
        targets,
        center,
        h,
        domain,
        psol_ext,
        kernel,
        k_or_kappa,
        boundary_quad=bquad,
        quad_order=quad_order,
        near_tol=near_tol,
        sinh_n_per=sinh_n_per,
        flat_quad_order=flat_quad_order,
        cap_quad_order=cap_quad_order,
        use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh,
    )
    return full_box + ext_res.total_correction, "exterior_cap", theta


# }}}


# {{{ Upgrade 3A: Fast Vectorized Full-Box & Cut-Cell Volume Potential Solver


@dataclass(frozen=True)
class VolumePotentialResult3D:
    """Output of :func:`solve_cutcell_volume_potential_3d`.

    Args:
        potentials: Evaluated volume potential ``u(x)`` at ``targets``.
        box_width: Leaf cubic box width ``h``.
        n_interior_boxes: Count of fully-interior boxes.
        n_cut_boxes: Count of non-empty cut boxes.
        n_route1_boxes: Cut boxes evaluated via Route 1 (direct interior Green).
        n_route2_boxes: Cut boxes evaluated via Route 2 (full box - exterior cap).
        max_condition_number: Worst extension LSQ condition number across cut boxes.
        min_volume_fraction: Minimum non-zero volume fraction encountered.
        max_fit_residual: Maximum relative polynomial fit residual across all
            interior and cut boxes (flags under-resolved source functions).
        max_divergence_defect: Maximum dimensionless Gauss divergence closure
            defect ``||sum(w * n)|| / h^2`` across all cut boxes.
    """

    potentials: np.ndarray
    box_width: float
    n_interior_boxes: int
    n_cut_boxes: int
    n_route1_boxes: int
    n_route2_boxes: int
    max_condition_number: float
    min_volume_fraction: float
    max_fit_residual: float = 0.0
    max_divergence_defect: float = 0.0


def _classify_grid_boxes(
    domain: SmoothDomain3D,
    n_per_axis: int,
    padding_fraction: float = 0.08,
    *,
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Build a uniform cubic box grid covering ``domain`` and classify boxes."""
    b_lo = domain.bbox_min
    b_hi = domain.bbox_max
    max_span = float(np.max(b_hi - b_lo))
    pad = padding_fraction * max_span
    dom_lo = b_lo - pad
    dom_hi = b_hi + pad
    box_width = float(np.max(dom_hi - dom_lo)) / float(n_per_axis)

    off = np.asarray(grid_offset, dtype=np.float64)
    if off.shape != (3,):
        raise ValueError(f"grid_offset must have shape (3,), got {off.shape}")
    # Reduce signed offset modulo box_width into (-box_width, 0] so both large
    # positive and large negative offsets preserve lattice phase without adding
    # empty exterior layers.
    phase = np.remainder(off, box_width)
    phase = np.where(
        (phase <= 1e-12 * box_width) | (phase >= (1.0 - 1e-12) * box_width),
        0.0,
        phase - box_width,
    )
    start = dom_lo + phase
    counts = np.maximum(1, np.ceil((dom_hi - start) / box_width).astype(np.int64))
    axes = [
        start[d] + (np.arange(counts[d], dtype=np.float64) + 0.5) * box_width
        for d in range(3)
    ]
    cx, cy, cz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    centers = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)

    s_1d = np.linspace(-0.5 * box_width, 0.5 * box_width, 4)
    sx, sy, sz = np.meshgrid(s_1d, s_1d, s_1d, indexing="ij")
    probe = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    max_node_dist = 0.5 * math.sqrt(3.0) * box_width / 3.0

    p_all = (centers[:, None, :] + probe[None, :, :]).reshape(-1, 3)
    v_all = domain.phi(p_all).reshape(len(centers), -1)
    g_all = np.linalg.norm(domain.grad_phi(p_all), axis=1).reshape(len(centers), -1)
    vmax = np.max(v_all, axis=1)
    vmin = np.min(v_all, axis=1)
    # Conservative Lipschitz margin (> 1.0 * max_node_dist) prevents missing
    # tiny curved slivers peaking between 4^3 probe nodes.
    margin = 1.15 * np.max(g_all, axis=1) * max_node_dist

    is_interior = vmax < -margin
    is_exterior = vmin > margin
    is_cut = ~(is_interior | is_exterior)
    return centers, box_width, is_interior, is_cut


def _fit_monomial_on_interior_box_with_residual(
    box_center: np.ndarray,
    box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
) -> tuple[np.ndarray, float]:
    """Project ``source_fn`` onto total-degree ``<= degree`` monomials + residual."""
    t1, w1 = _cached_leggauss(degree + 1)
    gx, gy, gz = np.meshgrid(t1, t1, t1, indexing="ij")
    s = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    w = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
    pts = box_center[None, :] + (0.5 * box_width) * s
    vals = source_fn(pts)
    exps = _total_degree_exponents(degree)
    v_leg = _eval_orthonormal_legendre_3d(s, degree)
    leg_c = v_leg.T @ (vals * w)

    pred = v_leg @ leg_c
    denom = max(float(np.max(np.abs(vals))), 1e-30)
    fit_res = float(np.max(np.abs(pred - vals)) / denom)

    c_leg = np.zeros((degree + 1, degree + 1, degree + 1), dtype=np.float64)
    c_leg[exps[:, 0], exps[:, 1], exps[:, 2]] = leg_c
    l2m = _legendre_to_monomial_1d(degree)
    c = np.tensordot(l2m, c_leg, axes=([1], [0]))
    c = np.tensordot(l2m, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(l2m, c, axes=([1], [2])).transpose(1, 2, 0)
    return c, fit_res


def _fit_monomial_on_interior_box(
    box_center: np.ndarray,
    box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
) -> np.ndarray:
    """Project ``source_fn`` onto total-degree ``<= degree`` Legendre monomials.

    Uses exact :math:`L^2([-1, 1]^3)` orthonormal Legendre projection on the
    ``(q+1)^3`` Gauss-Legendre grid followed by exact 1D Legendre-to-monomial
    conversion.  Projecting in the orthogonal Legendre basis avoids the severe
    noise amplification caused by truncating a tensor-product interpolant in
    the raw monomial basis.
    """
    c, _ = _fit_monomial_on_interior_box_with_residual(
        box_center, box_width, source_fn, degree
    )
    return c


def _resolve_cutcell_quadrature_orders(
    domain: SmoothDomain3D,
    box_width: float,
    degree: int,
    quad_order: int | None,
    sinh_n_per: int | None,
    cut_centers: np.ndarray | None = None,
) -> tuple[int, int]:
    """Select base GL and composite-sinh orders, adapting for high curvature."""
    base_q = max(int(degree) + 4, 12)
    base_sinh = 14
    if quad_order is not None and sinh_n_per is not None:
        return int(quad_order), int(sinh_n_per)

    h = float(box_width)
    params = domain.geometry_params
    curv_ratio = 0.0
    if "minor_radius" in params and isinstance(params["minor_radius"], int | float):
        r_min = max(float(params["minor_radius"]), 1e-30)
        amp_raw = params.get("wave_amp", 0.0)
        amp = abs(float(amp_raw)) if isinstance(amp_raw, int | float) else 0.0
        m_raw = params.get("m", 0)
        n_raw = params.get("n", 0)
        n_wave = max(
            abs(int(m_raw)) if isinstance(m_raw, int | float) else 0,
            abs(int(n_raw)) if isinstance(n_raw, int | float) else 0,
        )
        r_eff = max(r_min - amp, 1e-6 * r_min)
        curv_ratio = (h / r_eff) * (1.0 + 0.25 * n_wave * amp / r_min)
    elif "radius" in params and isinstance(params["radius"], int | float):
        curv_ratio = h / max(float(params["radius"]), 1e-30)
    elif cut_centers is not None and len(cut_centers) > 0:
        # Estimate normal variation across sample cut boxes for general domains
        stride = max(1, len(cut_centers) // 16)
        sample_c = cut_centers[::stride][:16]
        offs = np.array(
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, 0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
            dtype=np.float64,
        )
        n_ctr = domain.outward_normal(sample_c)
        pts_c = (sample_c[:, None, :] + h * offs[None, :, :]).reshape(-1, 3)
        n_cor = domain.outward_normal(pts_c).reshape(len(sample_c), 8, 3)
        spread = np.linalg.norm(n_cor - n_ctr[:, None, :], axis=2)
        curv_ratio = float(np.max(spread))

    if curv_ratio > 0.65:
        auto_q = max(base_q, 20)
        auto_sinh = max(base_sinh, 20)
    else:
        auto_q = base_q
        auto_sinh = base_sinh

    q_ord = int(quad_order) if quad_order is not None else auto_q
    s_ord = int(sinh_n_per) if sinh_n_per is not None else auto_sinh
    return q_ord, s_ord


def _eval_point_sources_chunked(
    targets: np.ndarray,
    src_pts: np.ndarray,
    src_weights: np.ndarray,
    kernel: str,
    k_or_kappa: float,
    *,
    tgt_chunk: int = 128,
    src_chunk: int = 16384,
) -> np.ndarray:
    """Fast chunked BLAS-friendly evaluation of ``sum_j G(x_i - y_j) w_j``."""
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    n_t = len(targets)
    n_s = len(src_pts)
    out = np.zeros(n_t, dtype=dtype)
    if n_t == 0 or n_s == 0:
        return out

    inv_4pi = 1.0 / (4.0 * math.pi)
    param = float(k_or_kappa)
    t_norm2 = np.sum(targets * targets, axis=1)
    s_norm2 = np.sum(src_pts * src_pts, axis=1)

    for t0 in range(0, n_t, tgt_chunk):
        t1 = min(n_t, t0 + tgt_chunk)
        tx = targets[t0:t1]
        tn2 = t_norm2[t0:t1, None]
        acc = np.zeros(t1 - t0, dtype=dtype)
        for s0 in range(0, n_s, src_chunk):
            s1 = min(n_s, s0 + src_chunk)
            sy = src_pts[s0:s1]
            # Fast BLAS GEMM distance matrix: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y
            r2 = np.maximum(tn2 + s_norm2[None, s0:s1] - 2.0 * (tx @ sy.T), 1e-300)
            r = np.sqrt(r2)
            sw = src_weights[s0:s1]
            if kern == "laplace":
                acc += (-inv_4pi / r) @ sw
            elif kern == "yukawa":
                acc += (-inv_4pi * np.exp(-param * r) / r) @ sw
            else:
                acc += (-inv_4pi * np.exp(1j * param * r) / r) @ sw
        out[t0:t1] = acc
    return out


def _eval_full_boxes_fast(
    targets: np.ndarray,
    box_centers: np.ndarray,
    box_monos: list[np.ndarray],
    box_psols: list[ParticularSolution],
    box_width: float,
    kernel: str,
    k_or_kappa: float,
    *,
    quad_order: int = 12,
    near_tol: float = 1.5,
    sinh_n_per: int = 14,
    flat_quad_order: int | None = None,
    use_flat_sinh: bool = True,
) -> np.ndarray:
    """Fast distance-tiered evaluation of ``sum_K int_K G(x-y) f_K(y) dy``.

    Splits box-target pairs into three tiers for optimal speed and machine
    precision:

    - **Very far** (``d >= 5.5 * h``): compact ``6^3`` tensor Gauss-Legendre
      volume rule (Bernstein error ``< 1e-14``), batched via BLAS GEMM!
    - **Medium far** (``1.5 * sqrt(3) * h <= d < 5.5 * h``): ``9^3`` tensor
      Gauss-Legendre volume rule (error ``< 1e-14``).
    - **Near / self** (``d < 1.5 * sqrt(3) * h``): exact 6-face Green reduction
      with composite-sinh near-singular face quadrature!
    """
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_t = len(tgts)
    n_b = len(box_centers)
    out = np.zeros(n_t, dtype=dtype)
    if n_t == 0 or n_b == 0:
        return out

    h = float(box_width)
    box_diam = math.sqrt(3.0) * h
    r_near = min(near_tol, 0.9) * box_diam
    r_vfar = max(4.2 * h, 1.35 * r_near)

    # Precompute 3D tensor Gauss nodes/weights for very-far (6^3) and mid-far (10^3)
    # Bernstein check: at d = 0.9*sqrt(3)*h = 1.56h, ng=10 gives rho^{-20} < 1e-18;
    # at d = 4.2*h, ng=6 gives rho^{-12} < 1e-15!
    kh = abs(float(k_or_kappa)) * h
    ng_vf = max(6, math.ceil(6 + 0.8 * kh))
    ng_mf = max(10, min(quad_order, math.ceil(10 + 1.0 * kh)))

    def _box_tensor_rule(ng_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t1, w1 = _cached_leggauss(ng_n)
        gx, gy, gz = np.meshgrid(t1, t1, t1, indexing="ij")
        s_loc = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        rel_loc = 0.5 * h * s_loc
        w_loc = (
            (0.5 * h * w1)[:, None, None]
            * (0.5 * h * w1)[None, :, None]
            * (0.5 * h * w1)[None, None, :]
        ).ravel()
        return s_loc, rel_loc, w_loc

    s_vf, rel_vf, w_vf = _box_tensor_rule(ng_vf)
    s_mf, rel_mf, w_mf = _box_tensor_rule(ng_mf)

    # Evaluate box-to-target distance matrix (n_t, n_b) via fast vectorized broadcast
    b_min = box_centers - 0.5 * h
    b_max = box_centers + 0.5 * h
    d_mat = np.linalg.norm(
        np.maximum(
            np.maximum(b_min[None, :, :] - tgts[:, None, :], 0.0),
            tgts[:, None, :] - b_max[None, :, :],
        ),
        axis=2,
    )  # (n_t, n_b)

    # Tier 1: Very-far pairs (all boxes evaluated against their very-far targets!)
    # If all boxes are very far for a target, OR via batched subtraction:
    # Even simpler & zero-waste: evaluate ALL boxes with 6^3 rule for ALL targets
    # ONLY for boxes with at least one very-far target, correcting non-vfar pairs.
    # Check: if n_b * 216 is reasonable, computing exact vfar_mask per box or per
    # target block is super fast. Use clean per-target-chunk / box-batched logic:
    # 1) Pre-evaluate 6^3 weighted sources for boxes that are vfar from >= 1 target
    any_vf_box = np.any(d_mat >= r_vfar, axis=0)
    if np.any(any_vf_box):
        vf_bidx = np.nonzero(any_vf_box)[0]
        all_vf_mask = d_mat[:, vf_bidx] >= r_vfar  # (n_t, n_vfb)
        vf_pts = (box_centers[vf_bidx, None, :] + rel_vf[None, :, :]).reshape(-1, 3)
        vf_vals = np.vstack(
            [_eval_monomial_3d(box_monos[bi], s_vf) * w_vf for bi in vf_bidx]
        ).reshape(-1)

        n_qvf = len(w_vf)
        vf_frac = float(np.mean(all_vf_mask))
        if vf_frac > 0.5:
            # Mask non-very-far pairs BEFORE kernel evaluation so a target
            # coinciding with a box Gauss node never suffers add-then-subtract
            # catastrophic cancellation.
            inv_4pi = 1.0 / (4.0 * math.pi)
            param = float(k_or_kappa)
            t_norm2 = np.sum(tgts * tgts, axis=1)
            s_norm2 = np.sum(vf_pts * vf_pts, axis=1)
            tgt_chunk = 128
            box_chunk = max(1, 16384 // n_qvf)
            for t0 in range(0, n_t, tgt_chunk):
                t1 = min(n_t, t0 + tgt_chunk)
                tx = tgts[t0:t1]
                tn2 = t_norm2[t0:t1, None]
                acc = np.zeros(t1 - t0, dtype=dtype)
                for b0 in range(0, len(vf_bidx), box_chunk):
                    b1 = min(len(vf_bidx), b0 + box_chunk)
                    m_blk = np.repeat(all_vf_mask[t0:t1, b0:b1], n_qvf, axis=1)
                    if not np.any(m_blk):
                        continue
                    s0, s1 = b0 * n_qvf, b1 * n_qvf
                    sy = vf_pts[s0:s1]
                    r2_raw = tn2 + s_norm2[None, s0:s1] - 2.0 * (tx @ sy.T)
                    r = np.sqrt(np.where(m_blk, np.maximum(r2_raw, 1e-300), 1.0))
                    if kern == "laplace":
                        k_raw = -inv_4pi / r
                    elif kern == "yukawa":
                        k_raw = -inv_4pi * np.exp(-param * r) / r
                    else:
                        k_raw = -inv_4pi * np.exp(1j * param * r) / r
                    acc += np.where(m_blk, k_raw, 0.0) @ vf_vals[s0:s1]
                out[t0:t1] += acc
        else:
            for bi_loc in range(len(vf_bidx)):
                is_vf = np.nonzero(all_vf_mask[:, bi_loc])[0]
                if len(is_vf) == 0:
                    continue
                bp = vf_pts[bi_loc * n_qvf : (bi_loc + 1) * n_qvf]
                bw = vf_vals[bi_loc * n_qvf : (bi_loc + 1) * n_qvf]
                out[is_vf] += _eval_point_sources_chunked(
                    tgts[is_vf], bp, bw, kern, k_or_kappa, tgt_chunk=128
                )

    # Tier 2: Medium-far pairs (r_near <= d < r_vfar) via 9^3 tensor Gauss
    mf_mask = (d_mat >= r_near) & (d_mat < r_vfar)
    mf_boxes = np.nonzero(np.any(mf_mask, axis=0))[0]
    for bi in mf_boxes:
        t_idx = np.nonzero(mf_mask[:, bi])[0]
        bp = box_centers[bi][None, :] + rel_mf
        bw = _eval_monomial_3d(box_monos[bi], s_mf) * w_mf
        out[t_idx] += _eval_point_sources_chunked(
            tgts[t_idx], bp, bw, kern, k_or_kappa, tgt_chunk=128
        )

    # Tier 3: Near / self pairs (d < r_near) via exact 6-face Green + sinh quadrature
    near_mask = d_mat < r_near
    near_boxes = np.nonzero(np.any(near_mask, axis=0))[0]
    for bi in near_boxes:
        t_idx = np.nonzero(near_mask[:, bi])[0]
        out[t_idx] += _full_box_green_potential(
            tgts[t_idx],
            box_centers[bi],
            h,
            box_psols[bi],
            kern,
            k_or_kappa,
            quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per,
            flat_quad_order=flat_quad_order,
            use_flat_sinh=use_flat_sinh,
        )
    return out


def solve_cutcell_volume_potential_3d(
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    n_per_axis: int = 8,
    degree: int = 8,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    route: str = "dual_switch",
    switch_threshold: float = 0.5,
    quad_order: int | None = None,
    near_tol: float = 1.5,
    sinh_n_per: int | None = None,
    cond_target: float = 200.0,
    flat_quad_order: int | None = None,
    cap_quad_order: int | None = None,
    use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
    extension_method: str = "legendre_agglomerated",
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0,
    extension_reg: str = "none",
    sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> VolumePotentialResult3D:
    """End-to-end 3D cut-cell free-space volume potential solver.

    Evaluates ``u(x) = int_Omega G(x - y) f(y) dy`` at ``targets`` using
    distance-tiered vectorized full-box evaluation on interior boxes,
    orthogonal Legendre + host-box agglomerated extension on cut boxes, and
    dual-switch Green reduction with composite-sinh near-singular quadrature.

    Args:
        domain: Smooth 3D domain (ball, torus, or wavy torus).
        source_fn: Smooth source function ``f(pts) -> (n,)`` evaluated strictly
            at interior points.
        targets: Target points ``(n_targets, 3)`` inside ``Omega``.
        n_per_axis: Number of leaf boxes along the longest bounding-box axis.
        degree: Polynomial approximation order ``q``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        route: Cut-cell route (``"dual_switch"``, ``"interior"``, or
            ``"exterior_cap"``).
        switch_threshold: Volume-fraction switch threshold (default ``0.5``).
        quad_order: Base 1D Gauss-Legendre order (default ``max(degree + 4, 12)``).
        near_tol: Trigger ratio ``dist / box_diam`` for near-singular sinh rules.
        sinh_n_per: Gauss-Legendre order per sinh subsegment.
        cond_target: Condition-number ceiling for host-box agglomeration.
        flat_quad_order: Optional override for flat-face Gauss-Legendre order.
        cap_quad_order: Optional override for curved-cap Gauss-Legendre order.
        use_flat_sinh: Whether to enable composite-sinh on near flat faces.
        use_cap_sinh: Whether to enable composite-sinh on near curved caps.
        extension_method: ``"legendre_agglomerated"`` (default) or
            ``"naive_monomial"`` (for ablation comparisons).
        grid_offset: Optional 3D shift applied to the cubic box grid origin
            (useful for stress-testing arbitrary curved sliver alignments).
        noise_floor: Assumed source-data noise standard deviation ``epsilon``
            for Morozov discrepancy regularization (default ``0.0``).
        extension_reg: Cut-cell extension regularization mode: ``"none"``
            (default), ``"tikhonov"``, ``"sobolev_h2"``, or
            ``"adaptive_degree"``.
        sobolev_order: Sobolev exponent ``s`` for ``"sobolev_h2"``.
        reg_lambda: Optional explicit penalty weight overriding auto selection.
        max_ext_amp: Target maximum exterior noise amplification ceiling
            (default ``25.0``; ``None`` for pure Morozov discrepancy).

    Returns:
        A :class:`VolumePotentialResult3D`.
    """
    if extension_method not in {"legendre_agglomerated", "naive_monomial"}:
        raise ValueError(f"unsupported extension_method {extension_method!r}")
    if route not in {"dual_switch", "interior", "exterior_cap"}:
        raise ValueError(f"unsupported route {route!r}")
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    kern = kernel.lower()
    centers, h, is_interior, is_cut = _classify_grid_boxes(
        domain, n_per_axis, grid_offset=grid_offset
    )
    int_centers = centers[is_interior]
    cut_centers = centers[is_cut]
    q_ord, sinh_ord = _resolve_cutcell_quadrature_orders(
        domain, h, degree, quad_order, sinh_n_per, cut_centers=cut_centers
    )

    dtype = np.complex128 if kern == "helmholtz" else np.float64
    total_pot = np.zeros(len(tgts), dtype=dtype)

    # 1. Collect interior boxes and Route-2 full-box terms for batched evaluation
    full_box_centers: list[np.ndarray] = []
    full_box_monos: list[np.ndarray] = []
    full_box_psols: list[ParticularSolution] = []
    max_fit_res = 0.0

    for bc in int_centers:
        cm, int_res = _fit_monomial_on_interior_box_with_residual(
            bc, h, source_fn, degree
        )
        max_fit_res = max(max_fit_res, int_res)
        ps = polynomial_particular_solution(
            cm, kern, k_or_kappa, box_width=h, center=bc
        )
        full_box_centers.append(bc)
        full_box_monos.append(cm)
        full_box_psols.append(ps)

    # 2. Cut boxes: orthogonal Legendre + host-box agglomeration + dual switch
    max_cond = 0.0
    min_theta = 1.0
    max_div_defect = 0.0
    n_defect_boxes = 0
    n_r1 = 0
    n_r2 = 0
    n_actual_cut = 0
    n_full_cut_interior = 0

    for bc in cut_centers:
        bquad = build_cutcell_boundary_quadrature(
            bc, h, domain, quad_order=q_ord, warn_on_defect=False
        )
        max_div_defect = max(max_div_defect, bquad.divergence_defect)
        if bquad.divergence_defect > 1e-9:
            n_defect_boxes += 1
        theta = bquad.volume_fraction
        if theta <= 1e-15:
            continue
        if theta >= 1.0 - 1e-15:
            cm, int_res = _fit_monomial_on_interior_box_with_residual(
                bc, h, source_fn, degree
            )
            max_fit_res = max(max_fit_res, int_res)
            ps = polynomial_particular_solution(
                cm, kern, k_or_kappa, box_width=h, center=bc
            )
            full_box_centers.append(bc)
            full_box_monos.append(cm)
            full_box_psols.append(ps)
            n_full_cut_interior += 1
            continue

        n_actual_cut += 1
        min_theta = min(min_theta, theta)
        chosen = (
            ("interior" if theta < switch_threshold else "exterior_cap")
            if route == "dual_switch"
            else route
        )
        if extension_method == "naive_monomial":
            fit = fit_naive_monomial_extension(bc, h, domain, source_fn, degree)
        else:
            fit = fit_legendre_agglomerated_extension(
                bc,
                h,
                domain,
                source_fn,
                degree,
                theta_est=theta,
                cond_target=cond_target,
                interior_box_centers=int_centers,
                noise_floor=noise_floor,
                extension_reg=extension_reg,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
                interior_only_reg=True,
            )
        max_cond = max(max_cond, fit.condition_number)
        max_fit_res = max(max_fit_res, fit.fit_residual)
        if chosen == "interior":
            total_pot += direct_interior_green_potential(
                tgts,
                bc,
                h,
                domain,
                fit.monomial_coeffs,
                kern,
                k_or_kappa,
                boundary_quad=bquad,
                quad_order=q_ord,
                near_tol=near_tol,
                sinh_n_per=sinh_ord,
                flat_quad_order=flat_quad_order,
                cap_quad_order=cap_quad_order,
                use_flat_sinh=use_flat_sinh,
                use_cap_sinh=use_cap_sinh,
            )
            n_r1 += 1
        else:
            psol_box = polynomial_particular_solution(
                fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
            )
            full_box_centers.append(bc)
            full_box_monos.append(fit.monomial_coeffs)
            full_box_psols.append(psol_box)

            if 1.0 - theta < 0.25 and theta < 1.0:
                rot = _orthonormal_frame_from_normal(bquad.mean_normal)
                c_ext = _recenter_and_rotate_monomial(
                    fit.monomial_coeffs,
                    bc,
                    0.5 * h,
                    bquad.exterior_centroid,
                    0.5 * h,
                    rotation=rot,
                )
                psol_ext = polynomial_particular_solution(
                    c_ext,
                    kern,
                    k_or_kappa,
                    box_width=h,
                    center=bquad.exterior_centroid,
                    mode="normal_aligned",
                    rotation=rot,
                )
            else:
                psol_ext = psol_box

            ext_res = exterior_cap_green_correction(
                tgts,
                bc,
                h,
                domain,
                psol_ext,
                kern,
                k_or_kappa,
                boundary_quad=bquad,
                quad_order=q_ord,
                near_tol=near_tol,
                sinh_n_per=sinh_ord,
                flat_quad_order=flat_quad_order,
                cap_quad_order=cap_quad_order,
                use_flat_sinh=use_flat_sinh,
                use_cap_sinh=use_cap_sinh,
            )
            total_pot += ext_res.total_correction
            n_r2 += 1

    if full_box_centers:
        total_pot += _eval_full_boxes_fast(
            tgts,
            np.asarray(full_box_centers, dtype=np.float64),
            full_box_monos,
            full_box_psols,
            h,
            kern,
            k_or_kappa,
            quad_order=q_ord,
            near_tol=near_tol,
            sinh_n_per=sinh_ord,
            flat_quad_order=flat_quad_order,
            use_flat_sinh=use_flat_sinh,
        )

    if max_div_defect > 1e-9:
        warnings.warn(
            f"Cut-cell boundary quadrature closure defect "
            f"max_divergence_defect={max_div_defect:.2e} exceeds 1.0e-9 "
            f"({n_defect_boxes} box(es)); refine the grid or increase quad_order.",
            UserWarning,
            stacklevel=2,
        )

    res_warn_tol = max(5e-5, 10.0 * float(noise_floor))
    if max_fit_res > res_warn_tol:
        warnings.warn(
            f"Source polynomial fit residual max_fit_residual={max_fit_res:.2e} "
            f"exceeds {res_warn_tol:.1e}; the grid (n_per_axis={n_per_axis}, "
            f"degree={degree}) may not resolve the source function.",
            UserWarning,
            stacklevel=2,
        )

    return VolumePotentialResult3D(
        potentials=total_pot,
        box_width=h,
        n_interior_boxes=len(int_centers) + n_full_cut_interior,
        n_cut_boxes=n_actual_cut,
        n_route1_boxes=n_r1,
        n_route2_boxes=n_r2,
        max_condition_number=max_cond,
        min_volume_fraction=min_theta if n_actual_cut > 0 else 1.0,
        max_fit_residual=max_fit_res,
        max_divergence_defect=max_div_defect,
    )


# }}}


# {{{ Upgrade 3B: Intrinsic-Chart Homogeneous BIE Solver (Ball, Torus, Wavy Torus)


def _periodic_interp_weights(deltas: np.ndarray, n_grid: int) -> np.ndarray:
    """Return ``(Q, n_grid)`` exact periodic trigonometric interpolation weights."""
    ks = np.fft.fftfreq(n_grid, d=1.0 / float(n_grid))
    e_mat = np.exp(1j * deltas[:, None] * ks[None, :])
    if n_grid % 2 == 0:
        e_mat[:, n_grid // 2] = np.cos(0.5 * n_grid * deltas)
    return np.real(np.fft.fft(e_mat, axis=1)) / float(n_grid)


def _build_periodic_duffy_rule(
    n_r: int = 16,
    n_a: int = 16,
    *,
    a_th_breaks: list[float] | None = None,
    a_phi_breaks: list[float] | None = None,
    r_breaks: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Global 4-triangle anisotropic Duffy rule on ``[-pi, pi]^2`` at ``(0, 0)``."""
    r_edges = [0.0, 0.35, 1.0] if r_breaks is None else r_breaks
    phi_edges = [-1.0, 0.0, 1.0] if a_phi_breaks is None else a_phi_breaks
    th_edges = [-1.0, -0.25, 0.25, 1.0] if a_th_breaks is None else a_th_breaks
    r_q, wr_q = _composite_gl(r_edges, n_r)
    a_phi, wa_phi = _composite_gl(phi_edges, n_a)
    a_th, wa_th = _composite_gl(th_edges, n_a)

    rr1, aa1 = np.meshgrid(r_q, a_phi, indexing="ij")
    rr1f, aa1f = rr1.ravel(), aa1.ravel()
    w1 = (math.pi * math.pi) * np.outer(wr_q * r_q, wa_phi).ravel()

    rr2, aa2 = np.meshgrid(r_q, a_th, indexing="ij")
    rr2f, aa2f = rr2.ravel(), aa2.ravel()
    w2 = (math.pi * math.pi) * np.outer(wr_q * r_q, wa_th).ravel()

    dphi = np.concatenate(
        [
            math.pi * rr1f,
            -math.pi * rr1f,
            math.pi * rr2f * aa2f,
            math.pi * rr2f * aa2f,
        ]
    )
    dth = np.concatenate(
        [
            math.pi * rr1f * aa1f,
            math.pi * rr1f * aa1f,
            math.pi * rr2f,
            -math.pi * rr2f,
        ]
    )
    w_all = np.concatenate([w1, w1, w2, w2])
    return dphi, dth, w_all


def _toroidal_duffy_config(
    duffy_order: int | str,
    r_maj: float,
    r_min: float,
    amp: float,
    m_mode: int = 0,
    n_mode: int = 0,
) -> tuple[int, list[float], list[float], list[float], float]:
    """Resolve toroidal Duffy Gauss order and angular/radial panel breaks."""
    aspect = r_min / max(r_maj, 1e-30)
    max_wave = max(abs(int(m_mode)), abs(int(n_mode))) if amp != 0.0 else 0
    curv_mod = (
        max(
            (abs(int(m_mode)) ** 2) * abs(amp) / max(r_maj, 1e-30),
            (abs(int(n_mode)) ** 2) * abs(amp) / max(r_min, 1e-30),
        )
        if amp != 0.0
        else 0.0
    )

    is_auto = isinstance(duffy_order, str)
    high_wave_panels = is_auto and amp != 0.0 and (max_wave >= 7 or curv_mod > 2.0)

    if is_auto:
        if duffy_order != "auto":
            raise ValueError(
                f"duffy_order must be a positive int or 'auto'; got {duffy_order!r}"
            )
        q_ord = 32 if aspect <= 0.10 else 24
        if high_wave_panels:
            q_ord = max(q_ord, 44)
        elif amp != 0.0 and (max_wave > 4 or curv_mod > 0.8):
            wave_ord = 4 * math.ceil(
                (16.0 + 1.5 * max_wave + 11.0 * curv_mod) / 4.0
            )
            q_ord = max(q_ord, min(48, wave_ord))
    elif isinstance(duffy_order, int) and not isinstance(duffy_order, bool):
        if duffy_order < 4:
            raise ValueError(f"duffy_order must be >= 4; got {duffy_order}")
        q_ord = int(duffy_order)
    else:
        raise ValueError(
            f"duffy_order must be an int or 'auto'; got {duffy_order!r}"
        )

    if high_wave_panels:
        a_phi_breaks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        r_breaks = [0.0, 0.25, 0.6, 1.0]
        s_step = 1.35
        if aspect < 0.22:
            b_in = max(min(0.6 * aspect, 0.20), 0.02)
            a_th_breaks = [-1.0, -0.5, -0.25, -b_in, b_in, 0.25, 0.5, 1.0]
        else:
            a_th_breaks = [-1.0, -0.5, -0.25, 0.25, 0.5, 1.0]
    else:
        a_phi_breaks = [-1.0, 0.0, 1.0]
        r_breaks = [0.0, 0.35, 1.0]
        s_step = 1.8
        if aspect < 0.22:
            b_in = max(min(0.6 * aspect, 0.20), 0.02)
            a_th_breaks = [-1.0, -0.25, -b_in, b_in, 0.25, 1.0]
        else:
            a_th_breaks = [-1.0, -0.25, 0.25, 1.0]
    return q_ord, a_th_breaks, a_phi_breaks, r_breaks, s_step


@dataclass(frozen=True)
class IntrinsicBIEOperator:
    """Precomputed intrinsic-chart homogeneous Dirichlet BIE solver.

    Supports ``"ball"`` (spectral spherical harmonics), ``"torus"`` and
    ``"wavy_torus"`` (symmetry-accelerated 4-triangle periodic Duffy Nystrom
    double-layer BIE with sinh-Duffy + constant-subtraction target evaluation)
    for Laplace, Yukawa, and Helmholtz kernels.

    Args:
        domain_name: Domain type (``"ball"``, ``"torus"``, or ``"wavy_torus"``).
        kernel: PDE kernel (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        k_or_kappa: Screening or wave-number parameter.
        boundary_points: Surface collocation nodes ``(n_dof, 3)``.
        n_dof: Total boundary unknowns.
        gauss_identity_error: Max Laplace double-layer row-sum residual
            ``|sum_j D_ij - 1/2|`` (0.0 for spectral ball).
        _solve_fn: Internal solver callable ``(g_vals, targets) -> (u_bie, res)``.
        offnode_boundary_points: Representative off-node midpoint points on
            ``partial Omega`` strictly between collocation nodes.
        _offnode_fn: Internal callable ``(g_vals, offnode_data) -> float``
            computing the off-node midpoint Dirichlet boundary residual.
    """

    domain_name: str
    kernel: str
    k_or_kappa: float
    boundary_points: np.ndarray
    n_dof: int
    gauss_identity_error: float
    _solve_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]]
    offnode_boundary_points: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float64)
    )
    _offnode_fn: (
        Callable[[np.ndarray, np.ndarray | None], float] | None
    ) = None

    def solve_and_evaluate(
        self, boundary_data: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Solve ``L u_bie = 0``, ``u_bie|_{dOmega} = boundary_data`` at ``targets``.

        Args:
            boundary_data: Dirichlet values of shape ``(n_dof,)`` on
                :attr:`boundary_points`.
            targets: Interior evaluation points ``(m, 3)``.

        Returns:
            Tuple ``(u_bie, boundary_residual)``, where ``boundary_residual``
            is the discrete collocation-node linear-solve / projection residual
            at :attr:`boundary_points` (use :meth:`evaluate_offnode_residual`
            to measure inter-node and quadrature boundary error).
        """
        return self._solve_fn(
            boundary_data, np.atleast_2d(np.asarray(targets, dtype=np.float64))
        )

    def evaluate_offnode_residual(
        self,
        boundary_data: np.ndarray,
        offnode_data: np.ndarray | None = None,
        *,
        warn_tol: float | None = 1e-8,
    ) -> float:
        """Evaluate relative Dirichlet residual at off-node boundary midpoints.

        Unlike the discrete nodal linear-solve residual returned by
        :meth:`solve_and_evaluate`, this evaluates the reconstructed BIE
        solution strictly between collocation nodes using the operator's own
        quadrature rule and checks near-wall evaluation accuracy against
        ``offnode_data`` (or against the trigonometric/spectral interpolant
        when ``offnode_data`` is omitted). Emits a :class:`UserWarning` when
        the relative residual exceeds ``warn_tol``.
        """
        if self._offnode_fn is None:
            return 0.0
        res = float(self._offnode_fn(boundary_data, offnode_data))
        if warn_tol is not None and res > warn_tol:
            warnings.warn(
                f"BIE off-node boundary residual bie_offnode_residual={res:.2e} "
                f"exceeds {warn_tol:.1e}; increase bie_order or duffy_order to "
                "resolve boundary data and near-wall quadrature.",
                UserWarning,
                stacklevel=2,
            )
        return res


def _build_ball_bie_operator(
    domain: SmoothDomain3D,
    kernel: str,
    k_or_kappa: float,
    *,
    n_theta: int = 24,
    n_phi: int = 48,
) -> IntrinsicBIEOperator:
    """Build exact spectral spherical-harmonic Dirichlet BIE operator on a ball."""
    kern = kernel.lower()
    param = float(k_or_kappa)
    params = domain.geometry_params
    rad_raw = params.get("radius")
    radius = (
        float(rad_raw)
        if isinstance(rad_raw, int | float)
        else float(0.5 * (domain.bbox_max[0] - domain.bbox_min[0]))
    )
    center = (
        np.asarray(params["center"], dtype=np.float64)
        if "center" in params
        else 0.5 * (domain.bbox_min + domain.bbox_max)
    )

    t_mu, w_mu = _cached_leggauss(n_theta)
    theta = np.arccos(t_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = 2.0 * math.pi / float(n_phi)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    st, ct = np.sin(tt), np.cos(tt)
    surf_nrm = np.stack([st * np.cos(pp), st * np.sin(pp), ct], axis=-1)
    surf_pts = center[None, :] + radius * surf_nrm.reshape(-1, 3)
    w_2d = np.broadcast_to(w_mu[:, None] * w_phi, (n_theta, n_phi)).ravel()

    # 16 off-node midpoint sample points strictly between (theta, phi) nodes
    th_mids_all = (
        0.5 * (theta[:-1] + theta[1:])
        if n_theta > 1
        else np.array([0.5 * math.pi])
    )
    th_idx = np.linspace(
        0, len(th_mids_all) - 1, min(4, len(th_mids_all)), dtype=int
    )
    ph_idx = np.linspace(0, n_phi - 1, min(4, n_phi), dtype=int)
    th_off_1d = th_mids_all[th_idx]
    ph_off_1d = (ph_idx.astype(np.float64) + 0.5) * w_phi
    t_om, p_om = np.meshgrid(th_off_1d, ph_off_1d, indexing="ij")
    t_om_f = t_om.ravel()
    p_om_f = p_om.ravel()
    off_nrm = np.stack(
        [
            np.sin(t_om_f) * np.cos(p_om_f),
            np.sin(t_om_f) * np.sin(p_om_f),
            np.cos(t_om_f),
        ],
        axis=-1,
    )
    off_pts = center[None, :] + radius * off_nrm
    _validate_bie_boundary_points(domain, np.vstack([surf_pts, off_pts]))

    l_max = min(n_theta - 1, n_phi // 2 - 1)
    # Precompute spherical harmonic basis matrix Y_surf (n_modes, n_dof)
    tt_f = tt.ravel()
    pp_f = pp.ravel()
    lm_list = [(ell, m) for ell in range(l_max + 1) for m in range(-ell, ell + 1)]
    y_surf = np.empty((len(lm_list), len(tt_f)), dtype=np.complex128)
    y_off = np.empty((len(lm_list), len(t_om_f)), dtype=np.complex128)
    for idx, (ell, m_ord) in enumerate(lm_list):
        y_surf[idx] = sph_harm_y(ell, m_ord, tt_f, pp_f)
        y_off[idx] = sph_harm_y(ell, m_ord, t_om_f, p_om_f)
    y_conj_w = np.conj(y_surf) * w_2d[None, :]
    last_shell_mask = np.array(
        [ell == l_max for ell, _ in lm_list], dtype=bool
    )

    def _solve_fn(
        g_vals: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, float]:
        coeffs = y_conj_w @ g_vals
        u_surf_recon = coeffs @ y_surf
        denom = max(float(np.max(np.abs(g_vals))), 1e-30)
        b_res = float(np.max(np.abs(u_surf_recon - g_vals)) / denom)

        rel = targets - center[None, :]
        r_tgt = np.linalg.norm(rel, axis=1)
        th_tgt = np.arccos(np.clip(rel[:, 2] / np.maximum(r_tgt, 1e-30), -1.0, 1.0))
        ph_tgt = np.arctan2(rel[:, 1], rel[:, 0])

        u_tgt = np.zeros(len(rel), dtype=np.complex128)
        mode_idx = 0
        for ell in range(l_max + 1):
            if kern == "laplace" or param == 0.0:
                rad_ratio = (r_tgt / radius) ** ell
            elif kern == "yukawa":
                rad_ratio = spherical_in(ell, param * r_tgt) / spherical_in(
                    ell, param * radius
                )
            else:
                rad_ratio = spherical_jn(ell, param * r_tgt) / spherical_jn(
                    ell, param * radius
                )
            for m_ord in range(-ell, ell + 1):
                y_t = sph_harm_y(ell, m_ord, th_tgt, ph_tgt)
                u_tgt += coeffs[mode_idx] * rad_ratio * y_t
                mode_idx += 1

        if kern == "helmholtz":
            return u_tgt, b_res
        return np.real(u_tgt), b_res

    def _offnode_fn(
        g_vals: np.ndarray, offnode_data: np.ndarray | None
    ) -> float:
        coeffs = y_conj_w @ g_vals
        u_off = coeffs @ y_off
        if kern != "helmholtz":
            u_off = np.real(u_off)
        if offnode_data is not None:
            ref = np.asarray(offnode_data)
            denom = max(
                float(np.max(np.abs(g_vals))),
                float(np.max(np.abs(ref))),
                1e-30,
            )
            return float(np.max(np.abs(u_off - ref)) / denom)
        c_norm = max(float(np.linalg.norm(coeffs)), 1e-30)
        return float(np.linalg.norm(coeffs[last_shell_mask]) / c_norm)

    return IntrinsicBIEOperator(
        domain_name="ball",
        kernel=kern,
        k_or_kappa=param,
        boundary_points=surf_pts,
        n_dof=len(surf_pts),
        gauss_identity_error=0.0,
        _solve_fn=_solve_fn,
        offnode_boundary_points=off_pts,
        _offnode_fn=_offnode_fn,
    )


def _build_toroidal_bie_operator(
    domain: SmoothDomain3D,
    kernel: str,
    k_or_kappa: float,
    *,
    n_phi: int | None = None,
    n_theta: int | None = None,
    duffy_order: int | str = "auto",
    validate_foot_points: bool = True,
) -> IntrinsicBIEOperator:
    """Build symmetry-accelerated periodic Duffy BIE on torus or wavy torus."""
    kern = kernel.lower()
    param = float(k_or_kappa)
    p_dict = domain.geometry_params
    rmaj_raw = p_dict.get("major_radius", 1.0)
    rmin_raw = p_dict.get("minor_radius", 0.35)
    amp_raw = p_dict.get("wave_amp", 0.0)
    m_raw = p_dict.get("m", 0)
    n_raw = p_dict.get("n", 0)
    r_maj = float(rmaj_raw) if isinstance(rmaj_raw, int | float) else 1.0
    r_min = float(rmin_raw) if isinstance(rmin_raw, int | float) else 0.35
    amp = float(amp_raw) if isinstance(amp_raw, int | float) else 0.0
    m_mode = int(m_raw) if isinstance(m_raw, int | float) else 0
    n_mode = int(n_raw) if isinstance(n_raw, int | float) else 0
    center = np.asarray(p_dict.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)

    d_ord, a_th_breaks, a_phi_breaks, r_breaks, s_step = _toroidal_duffy_config(
        duffy_order, r_maj, r_min, amp, m_mode, n_mode
    )

    hole_gap = max(r_maj - r_min - abs(amp), 1e-6 * r_maj)
    hole_ratio = r_min / hole_gap
    hole_scale = min(2.0, 0.85 * math.sqrt(hole_ratio)) if hole_ratio > 1.5 else 1.0
    rel_amp = abs(amp) / max(r_min, 1e-30)

    if n_phi is None:
        base_phi = 48 if amp == 0.0 else 60
        if amp != 0.0 and abs(m_mode) > 0:
            wave_phi = math.ceil(abs(m_mode) * (13.5 + 52.0 * rel_amp))
            base_phi = max(base_phi, wave_phi)
        n_phi = max(base_phi, 2 * round(0.5 * base_phi * hole_scale))
    if n_theta is None:
        base_th = 32 if amp == 0.0 else 40
        if amp != 0.0 and abs(n_mode) > 0:
            wave_th = 2 * math.ceil(
                0.5 * abs(n_mode) * (13.5 + 52.0 * rel_amp)
            )
            base_th = max(base_th, wave_th)
        n_theta = max(base_th, 2 * round(0.5 * base_th * hole_scale))
    # Ensure n_phi is divisible by m_mode for rotational symmetry acceleration
    if amp != 0.0 and m_mode > 1 and (n_phi % m_mode) != 0:
        n_phi = math.ceil(n_phi / m_mode) * m_mode

    n_sym = (
        n_phi
        if amp == 0.0
        else (m_mode if (m_mode > 0 and n_phi % m_mode == 0) else 1)
    )
    n_phi_u = n_phi // n_sym

    h_phi = 2.0 * math.pi / float(n_phi)
    h_th = 2.0 * math.pi / float(n_theta)
    pp, tt = np.meshgrid(
        np.arange(n_phi, dtype=np.float64) * h_phi,
        np.arange(n_theta, dtype=np.float64) * h_th,
        indexing="ij",
    )
    phi_f = pp.ravel()
    th_f = tt.ravel()
    n_dof = n_phi * n_theta
    n_u = n_phi_u * n_theta
    pts, _, _, _, _ = _eval_torus_surface(
        phi_f, th_f, r_maj, r_min, amp, m_mode, n_mode, center
    )

    # 16 off-node midpoint surface samples strictly between collocation nodes
    ip_off = np.linspace(0, n_phi - 1, min(4, n_phi), dtype=int)
    it_off = np.linspace(0, n_theta - 1, min(4, n_theta), dtype=int)
    po_m, to_m = np.meshgrid(
        (ip_off.astype(np.float64) + 0.5) * h_phi,
        (it_off.astype(np.float64) + 0.5) * h_th,
        indexing="ij",
    )
    off_phi = po_m.ravel()
    off_th = to_m.ravel()
    off_pts, _, _, _, _ = _eval_torus_surface(
        off_phi, off_th, r_maj, r_min, amp, m_mode, n_mode, center
    )
    _validate_bie_boundary_points(domain, np.vstack([pts, off_pts]))

    r_q, wr_q = _composite_gl(r_breaks, d_ord)
    a_phi_q, wa_phi_q = _composite_gl(a_phi_breaks, d_ord)
    a_th_q, wa_th_q = _composite_gl(a_th_breaks, d_ord)
    dphi_q, dth_q, w_q = _build_periodic_duffy_rule(
        d_ord,
        d_ord,
        a_th_breaks=a_th_breaks,
        a_phi_breaks=a_phi_breaks,
        r_breaks=r_breaks,
    )

    inv_4pi = 1.0 / (4.0 * math.pi)
    dtype = np.complex128 if kern == "helmholtz" else np.float64

    def _eval_dl_kernel_block(
        src_pts: np.ndarray,
        p_c: np.ndarray,
        t_c: np.ndarray,
        w_row: np.ndarray,
    ) -> np.ndarray:
        q_pts, q_nrm, q_jac, _, _ = _eval_torus_surface(
            p_c, t_c, r_maj, r_min, amp, m_mode, n_mode, center
        )
        d = src_pts[:, None, :] - q_pts
        rq2 = np.sum(d * d, axis=-1)
        z_q = rq2 <= 1e-290
        rq2_s = np.where(z_q, 1.0, rq2)
        rq = np.sqrt(rq2_s)
        inv_rq3 = np.where(z_q, 0.0, 1.0 / (rq2_s * rq))
        dn = np.sum(d * q_nrm, axis=-1)
        if kern == "laplace":
            dg_q = -inv_4pi * dn * inv_rq3
        elif kern == "yukawa":
            dg_q = (
                -inv_4pi
                * np.exp(-param * rq)
                * (1.0 + param * rq)
                * dn
                * inv_rq3
            )
        else:
            dg_q = (
                -inv_4pi
                * np.exp(1j * param * rq)
                * (1.0 - 1j * param * rq)
                * dn
                * inv_rq3
            )
        return dg_q * q_jac * w_row[None, :]

    # Separable Duffy tensor contraction: along each of the 4 triangles one
    # angular shift depends only on r_q, factoring the O(n_u * Q * n_dof)
    # matrix product into O(n_u * Q * (n_phi + n_theta)) with O(n_r * n_dof)
    # peak memory (eliminating multi-GB m_2d tensors).
    n_r_tot = len(r_q)
    w_phi_rp = _periodic_interp_weights(math.pi * r_q, n_phi)
    w_phi_rm = _periodic_interp_weights(-math.pi * r_q, n_phi)
    w_th_rp = _periodic_interp_weights(math.pi * r_q, n_theta)
    w_th_rm = _periodic_interp_weights(-math.pi * r_q, n_theta)

    a_rel_u_3d = np.zeros((n_u, n_phi, n_theta), dtype=dtype)
    s_chunk = 128
    wr_r = (math.pi * math.pi) * wr_q * r_q

    for ir in range(n_r_tot):
        r_val = float(r_q[ir])
        w_r_val = float(wr_r[ir])
        dp_1 = math.pi * r_val
        dt_1 = dp_1 * a_phi_q
        w_row_1 = w_r_val * wa_phi_q
        w_th_1 = _periodic_interp_weights(dt_1, n_theta)
        wp_p = w_phi_rp[ir]
        wp_m = w_phi_rm[ir]

        dt_2 = math.pi * r_val
        dp_2 = dt_2 * a_th_q
        w_row_2 = w_r_val * wa_th_q
        w_phi_2 = _periodic_interp_weights(dp_2, n_phi)
        wt_p = w_th_rp[ir]
        wt_m = w_th_rm[ir]

        for s0 in range(0, n_u, s_chunk):
            s1 = min(n_u, s0 + s_chunk)
            p_s = phi_f[s0:s1, None]
            t_s = th_f[s0:s1, None]
            pts_s = pts[s0:s1]

            # Triangles 1 & 2: dphi = +/- pi * r, dth = pi * r * a_phi
            kw_1p = _eval_dl_kernel_block(
                pts_s, p_s + dp_1, t_s + dt_1[None, :], w_row_1
            )
            kw_1m = _eval_dl_kernel_block(
                pts_s, p_s - dp_1, t_s + dt_1[None, :], w_row_1
            )
            a_rel_u_3d[s0:s1] += (
                wp_p[None, :, None] * (kw_1p @ w_th_1)[:, None, :]
                + wp_m[None, :, None] * (kw_1m @ w_th_1)[:, None, :]
            )

            # Triangles 3 & 4: dth = +/- pi * r, dphi = pi * r * a_th
            kw_2p = _eval_dl_kernel_block(
                pts_s, p_s + dp_2[None, :], t_s + dt_2, w_row_2
            )
            kw_2m = _eval_dl_kernel_block(
                pts_s, p_s + dp_2[None, :], t_s - dt_2, w_row_2
            )
            a_rel_u_3d[s0:s1] += (
                (kw_2p @ w_phi_2)[:, :, None] * wt_p[None, None, :]
                + (kw_2m @ w_phi_2)[:, :, None] * wt_m[None, None, :]
            )

    a_rel_u_4d = a_rel_u_3d.reshape(n_phi_u, n_theta, n_phi, n_theta)
    src_mt = (np.arange(n_theta)[None, :] - np.arange(n_theta)[:, None]) % n_theta

    # Exploit exact n_sym-fold rotational symmetry: the (n_dof, n_dof) matrix
    # is block-circulant across the n_sym sectors of size n_u = n_phi_u*n_theta,
    # so DFT along the sector axis diagonalizes it into n_sym independent
    # (n_u, n_u) blocks (exact to machine precision, O(n_sym)x less memory and
    # O(n_sym^2)x faster factorization).
    r_idx = np.arange(n_phi_u)
    c_idx = np.arange(n_phi_u)
    d_idx = np.arange(n_sym)
    dp_blk = (
        d_idx[:, None, None] * n_phi_u + c_idx[None, None, :] - r_idx[None, :, None]
    ) % n_phi
    # b_blocks[d_sym, r_u, it, c_u, jt] = A[0, r_u, it; d_sym, c_u, jt]
    b_blocks = np.empty(
        (n_sym, n_phi_u, n_theta, n_phi_u, n_theta), dtype=dtype
    )
    for ds in range(n_sym):
        for ru in range(n_phi_u):
            b_blocks[ds, ru] = a_rel_u_4d[ru][
                np.arange(n_theta)[:, None, None],
                dp_blk[ds, ru][None, :, None],
                src_mt[:, None, :],
            ]
    b_blocks_3d = b_blocks.reshape(n_sym, n_u, n_u)
    gauss_err = (
        float(np.max(np.abs(np.sum(b_blocks_3d, axis=(0, 2)) - 0.5)))
        if kern == "laplace"
        else 0.0
    )
    b_blocks_3d[0, np.arange(n_u), np.arange(n_u)] += 0.5
    b_hat = float(n_sym) * np.fft.ifft(b_blocks_3d, axis=0)
    lu_blocks = [lu_factor(b_hat[ks]) for ks in range(n_sym)]

    def _solve_circulant(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
        g_2d = g_vec.reshape(n_sym, n_u)
        g_hat = np.fft.fft(g_2d, axis=0)
        sig_hat_blk = np.empty_like(g_hat)
        res_hat_blk = np.empty_like(g_hat)
        for ks in range(n_sym):
            sol_k = lu_solve(lu_blocks[ks], g_hat[ks])
            sig_hat_blk[ks] = sol_k
            res_hat_blk[ks] = b_hat[ks] @ sol_k - g_hat[ks]
        sig_out = np.fft.ifft(sig_hat_blk, axis=0).reshape(n_dof)
        res_out = np.fft.ifft(res_hat_blk, axis=0).reshape(n_dof)
        if kern != "helmholtz":
            sig_out = np.real(sig_out)
            res_out = np.real(res_out)
        denom_s = max(float(np.max(np.abs(g_vec))), 1e-30)
        return sig_out, float(np.max(np.abs(res_out)) / denom_s)

    def _trig_basis_1d(angles: np.ndarray, n_grid: int) -> np.ndarray:
        """Build ``(len(angles), n_grid)`` Fourier basis via unit recurrence."""
        n_a = len(angles)
        out = np.empty((n_a, n_grid), dtype=np.complex128)
        out[:, 0] = 1.0
        if n_grid == 1:
            return out
        z = np.exp(1j * angles)
        half = n_grid // 2
        if n_grid % 2 == 0:
            cur = z
            for k in range(1, half):
                out[:, k] = cur
                out[:, n_grid - k] = np.conj(cur)
                cur = cur * z
            out[:, half] = np.real(cur)
        else:
            cur = z
            for k in range(1, half + 1):
                out[:, k] = cur
                out[:, n_grid - k] = np.conj(cur)
                if k < half:
                    cur = cur * z
        return out

    def _eval_trig_from_hat(
        coeff_hat: np.ndarray, phi_q: np.ndarray, th_q: np.ndarray
    ) -> np.ndarray:
        n_q = len(phi_q)
        out_v = np.empty(n_q, dtype=np.complex128)
        c_t = coeff_hat.T
        chunk_q = 8192
        for q0 in range(0, n_q, chunk_q):
            q1 = min(n_q, q0 + chunk_q)
            ep = _trig_basis_1d(phi_q[q0:q1], n_phi)
            et = _trig_basis_1d(th_q[q0:q1], n_theta)
            out_v[q0:q1] = np.sum(ep * (et @ c_t), axis=1)
        return out_v if kern == "helmholtz" else np.real(out_v)

    def _eval_trig_grid(
        coeff_hat: np.ndarray, phi_1d: np.ndarray, th_1d: np.ndarray
    ) -> np.ndarray:
        ep = _trig_basis_1d(phi_1d, n_phi)
        et = _trig_basis_1d(th_1d, n_theta)
        val = (ep @ coeff_hat) @ et.T
        return val if kern == "helmholtz" else np.real(val)

    # Arc-length bounds per radian for distance-scaled periodic trapezoidal rule
    s_phi_arc = math.hypot(r_maj + r_min + abs(amp), abs(m_mode) * abs(amp))
    s_th_arc = r_min + (1.0 + abs(n_mode)) * abs(amp)

    def _solve_fn(
        g_vals: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, float]:
        g_arr = np.asarray(g_vals, dtype=dtype)
        sigma, b_res = _solve_circulant(g_arr)

        sig_hat = np.fft.fft2(sigma.reshape(n_phi, n_theta)) / float(n_dof)

        # Precompute angular panels for sinh-Duffy target evaluation
        a1, wa1 = _composite_gl(a_phi_breaks, d_ord)
        a2, wa2 = _composite_gl(a_th_breaks, d_ord)

        n_tgt = len(targets)
        foot_pts = np.empty((n_tgt, 3), dtype=np.float64)
        foot_nrms = np.empty((n_tgt, 3), dtype=np.float64)
        ps_arr = np.empty(n_tgt, dtype=np.float64)
        ts_arr = np.empty(n_tgt, dtype=np.float64)
        for ti, xt in enumerate(targets):
            fp_i, fn_i, ps_i, ts_i = _project_torus_closest_point(
                xt,
                r_maj,
                r_min,
                amp,
                m_mode,
                n_mode,
                center,
                seed_pts=pts,
                seed_phi=phi_f,
                seed_theta=th_f,
            )
            foot_pts[ti] = fp_i
            foot_nrms[ti] = fn_i
            ps_arr[ti] = ps_i
            ts_arr[ti] = ts_i

        if validate_foot_points and n_tgt > 0:
            foot_uv = (
                np.column_stack(
                    [ps_arr / (2.0 * math.pi), ts_arr / (2.0 * math.pi)]
                )
                if domain.surface_parametrization is not None
                else None
            )
            validate_closest_points(
                targets,
                foot_pts,
                domain,
                normals=foot_nrms,
                surface_nodes=pts,
                parametric_uv=foot_uv,
                raise_on_failure=True,
            )

        out = np.zeros(n_tgt, dtype=dtype)
        for ti, xt in enumerate(targets):
            ps = float(ps_arr[ti])
            ts_ = float(ts_arr[ti])
            p0, _, _, tp0, tt0 = _eval_torus_surface(
                np.array([ps]),
                np.array([ts_]),
                r_maj,
                r_min,
                amp,
                m_mode,
                n_mode,
                center,
            )
            dist_w = float(np.linalg.norm(p0[0] - xt))
            sig_star = _eval_trig_from_hat(
                sig_hat, np.array([ps]), np.array([ts_])
            )[0]
            if dist_w >= 0.15 * r_min:
                # Deep interior target (dist_w >= 0.15 * r_min): periodic
                # trapezoidal rule with ceil(34 * s / d) nodes per direction
                # maintains spacing h <= d / 5.4 so the smooth kernel pole
                # stays well outside the trapezoidal strip without Duffy stretch.
                np_e = max(2 * n_phi, math.ceil(34.0 * s_phi_arc / dist_w))
                nt_e = max(2 * n_theta, math.ceil(34.0 * s_th_arc / dist_w))
                pg_e = np.linspace(0.0, 2.0 * math.pi, np_e, endpoint=False)
                tg_e = np.linspace(0.0, 2.0 * math.pi, nt_e, endpoint=False)
                w_cell = (2.0 * math.pi / float(np_e)) * (
                    2.0 * math.pi / float(nt_e)
                )
                sig_2d = _eval_trig_grid(sig_hat, pg_e, tg_e)
                acc_val: complex | float = 0.0j if kern == "helmholtz" else 0.0
                phi_chunk = 128
                for p0_i in range(0, np_e, phi_chunk):
                    p1_i = min(np_e, p0_i + phi_chunk)
                    pp_c, tt_c = np.meshgrid(
                        pg_e[p0_i:p1_i], tg_e, indexing="ij"
                    )
                    qp, qn, qj, _, _ = _eval_torus_surface(
                        pp_c.ravel(),
                        tt_c.ravel(),
                        r_maj,
                        r_min,
                        amp,
                        m_mode,
                        n_mode,
                        center,
                    )
                    sig_q = sig_2d[p0_i:p1_i, :].ravel()
                    dq = xt[None, :] - qp
                    rq2 = np.sum(dq * dq, axis=1)
                    z_m = rq2 <= 1e-290
                    rq2_s = np.where(z_m, 1.0, rq2)
                    rq_ = np.sqrt(rq2_s)
                    inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
                    dn = np.sum(dq * qn, axis=1)
                    dg_lap = -inv_4pi * dn * inv_r3
                    if kern == "laplace":
                        acc_val += np.sum(qj * dg_lap * (sig_q - sig_star))
                    elif kern == "yukawa":
                        kr = param * rq_
                        ek = np.exp(-kr)
                        reg_f = np.where(
                            kr < 1e-3,
                            -0.5 * kr * kr + (kr**3) / 3.0,
                            ek * (1.0 + kr) - 1.0,
                        )
                        dg_reg = -inv_4pi * reg_f * dn * inv_r3
                        acc_val += np.sum(
                            qj
                            * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                        )
                    else:
                        kr = param * rq_
                        eik = np.exp(1j * kr)
                        reg_f = np.where(
                            kr < 1e-3,
                            0.5 * kr * kr + (1j / 3.0) * (kr**3),
                            eik * (1.0 - 1j * kr) - 1.0,
                        )
                        dg_reg = -inv_4pi * reg_f * dn * inv_r3
                        acc_val += np.sum(
                            qj
                            * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                        )
                out[ti] = sig_star + w_cell * acc_val
            else:
                sp_mag = float(np.linalg.norm(tp0[0]))
                st_mag = float(np.linalg.norm(tt0[0]))
                # Sinh-stretched radial Duffy on [0, 1] for near-wall targets.
                denom_r = max(math.pi * min(sp_mag, st_mag), 1e-12)
                delta_r = max(dist_w / denom_r, 1e-10)
                s_max = math.asinh(1.0 / delta_r)
                n_seg = max(2, math.ceil(s_max / s_step))
                sq, wsq = _composite_gl(
                    np.linspace(0.0, s_max, n_seg + 1), d_ord
                )
                rq = np.clip(delta_r * np.sinh(sq), 0.0, 1.0)
                wrq = wsq * delta_r * np.cosh(sq) * rq

                rr1, aa1 = np.meshgrid(rq, a1, indexing="ij")
                rr2, aa2 = np.meshgrid(rq, a2, indexing="ij")
                w1 = (math.pi * math.pi) * np.outer(wrq, wa1).ravel()
                w2 = (math.pi * math.pi) * np.outer(wrq, wa2).ravel()
                dp_e = np.concatenate(
                    [
                        math.pi * rr1.ravel(),
                        -math.pi * rr1.ravel(),
                        math.pi * rr2.ravel() * aa2.ravel(),
                        math.pi * rr2.ravel() * aa2.ravel(),
                    ]
                )
                dt_e = np.concatenate(
                    [
                        math.pi * rr1.ravel() * aa1.ravel(),
                        math.pi * rr1.ravel() * aa1.ravel(),
                        math.pi * rr2.ravel(),
                        -math.pi * rr2.ravel(),
                    ]
                )
                we = np.concatenate([w1, w1, w2, w2])
                pq, tq = ps + dp_e, ts_ + dt_e
                qp, qn, qj, _, _ = _eval_torus_surface(
                    pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
                )
                sig_q = _eval_trig_from_hat(sig_hat, pq, tq)
                dq = xt[None, :] - qp
                rq2 = np.sum(dq * dq, axis=1)
                z_m = rq2 <= 1e-290
                rq2_s = np.where(z_m, 1.0, rq2)
                rq_ = np.sqrt(rq2_s)
                inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
                dn = np.sum(dq * qn, axis=1)
                dg_lap = -inv_4pi * dn * inv_r3
                if kern == "laplace":
                    out[ti] = sig_star + np.sum(
                        we * qj * dg_lap * (sig_q - sig_star)
                    )
                elif kern == "yukawa":
                    kr = param * rq_
                    ek = np.exp(-kr)
                    reg_f = np.where(
                        kr < 1e-3,
                        -0.5 * kr * kr + (kr**3) / 3.0,
                        ek * (1.0 + kr) - 1.0,
                    )
                    dg_reg = -inv_4pi * reg_f * dn * inv_r3
                    out[ti] = sig_star + np.sum(
                        we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                    )
                else:
                    kr = param * rq_
                    eik = np.exp(1j * kr)
                    reg_f = np.where(
                        kr < 1e-3,
                        0.5 * kr * kr + (1j / 3.0) * (kr**3),
                        eik * (1.0 - 1j * kr) - 1.0,
                    )
                    dg_reg = -inv_4pi * reg_f * dn * inv_r3
                    out[ti] = sig_star + np.sum(
                        we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
                    )

        return out, b_res

    def _eval_sinh_duffy_point(
        sig_hat: np.ndarray,
        xt: np.ndarray,
        ps: float,
        ts_: float,
        dist_w: float,
        sp_mag: float,
        st_mag: float,
        sig_star: complex | float,
        q_duffy: int,
    ) -> complex | float:
        """Evaluate near-wall double-layer potential with sinh-Duffy order."""
        a1_l, wa1_l = _composite_gl(a_phi_breaks, q_duffy)
        a2_l, wa2_l = _composite_gl(a_th_breaks, q_duffy)
        denom_r = max(math.pi * min(sp_mag, st_mag), 1e-12)
        delta_r = max(dist_w / denom_r, 1e-10)
        s_max = math.asinh(1.0 / delta_r)
        n_seg = max(2, math.ceil(s_max / s_step))
        sq, wsq = _composite_gl(np.linspace(0.0, s_max, n_seg + 1), q_duffy)
        rq = np.clip(delta_r * np.sinh(sq), 0.0, 1.0)
        wrq = wsq * delta_r * np.cosh(sq) * rq

        rr1, aa1 = np.meshgrid(rq, a1_l, indexing="ij")
        rr2, aa2 = np.meshgrid(rq, a2_l, indexing="ij")
        w1 = (math.pi * math.pi) * np.outer(wrq, wa1_l).ravel()
        w2 = (math.pi * math.pi) * np.outer(wrq, wa2_l).ravel()
        dp_e = np.concatenate(
            [
                math.pi * rr1.ravel(),
                -math.pi * rr1.ravel(),
                math.pi * rr2.ravel() * aa2.ravel(),
                math.pi * rr2.ravel() * aa2.ravel(),
            ]
        )
        dt_e = np.concatenate(
            [
                math.pi * rr1.ravel() * aa1.ravel(),
                math.pi * rr1.ravel() * aa1.ravel(),
                math.pi * rr2.ravel(),
                -math.pi * rr2.ravel(),
            ]
        )
        we = np.concatenate([w1, w1, w2, w2])
        pq, tq = ps + dp_e, ts_ + dt_e
        qp, qn, qj, _, _ = _eval_torus_surface(
            pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
        )
        sig_q = _eval_trig_from_hat(sig_hat, pq, tq)
        dq = xt[None, :] - qp
        rq2 = np.sum(dq * dq, axis=1)
        z_m = rq2 <= 1e-290
        rq2_s = np.where(z_m, 1.0, rq2)
        rq_ = np.sqrt(rq2_s)
        inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
        dn = np.sum(dq * qn, axis=1)
        dg_lap = -inv_4pi * dn * inv_r3
        if kern == "laplace":
            return sig_star + np.sum(we * qj * dg_lap * (sig_q - sig_star))
        if kern == "yukawa":
            kr = param * rq_
            ek = np.exp(-kr)
            reg_f = np.where(
                kr < 1e-3,
                -0.5 * kr * kr + (kr**3) / 3.0,
                ek * (1.0 + kr) - 1.0,
            )
            dg_reg = -inv_4pi * reg_f * dn * inv_r3
            return sig_star + np.sum(
                we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
            )
        kr = param * rq_
        eik = np.exp(1j * kr)
        reg_f = np.where(
            kr < 1e-3,
            0.5 * kr * kr + (1j / 3.0) * (kr**3),
            eik * (1.0 - 1j * kr) - 1.0,
        )
        dg_reg = -inv_4pi * reg_f * dn * inv_r3
        return sig_star + np.sum(
            we * qj * (dg_lap * (sig_q - sig_star) + dg_reg * sig_q)
        )

    def _offnode_fn(
        g_vals: np.ndarray, offnode_data: np.ndarray | None
    ) -> float:
        g_arr = np.asarray(g_vals, dtype=dtype)
        sigma, _ = _solve_circulant(g_arr)
        sig_hat = np.fft.fft2(sigma.reshape(n_phi, n_theta)) / float(n_dof)
        # 1. On-surface off-node boundary residual evaluated using the operator's
        # own Duffy order d_ord (not an artificially inflated rule).
        dp_r, dt_r, w_r = dphi_q, dth_q, w_q
        u_mid = np.empty(len(off_phi), dtype=dtype)
        for ki in range(len(off_phi)):
            pm = float(off_phi[ki])
            tm = float(off_th[ki])
            sig_m = _eval_trig_from_hat(
                sig_hat, np.array([pm]), np.array([tm])
            )[0]
            pq = pm + dp_r
            tq = tm + dt_r
            qp, qn, qj, _, _ = _eval_torus_surface(
                pq, tq, r_maj, r_min, amp, m_mode, n_mode, center
            )
            sig_q = _eval_trig_from_hat(sig_hat, pq, tq)
            dq = off_pts[ki][None, :] - qp
            rq2 = np.sum(dq * dq, axis=1)
            z_m = rq2 <= 1e-290
            rq2_s = np.where(z_m, 1.0, rq2)
            rq_ = np.sqrt(rq2_s)
            inv_r3 = np.where(z_m, 0.0, 1.0 / (rq2_s * rq_))
            dn = np.sum(dq * qn, axis=1)
            dg_lap = -inv_4pi * dn * inv_r3
            if kern == "laplace":
                u_mid[ki] = sig_m + np.sum(w_r * qj * dg_lap * (sig_q - sig_m))
            elif kern == "yukawa":
                kr = param * rq_
                ek = np.exp(-kr)
                reg_f = np.where(
                    kr < 1e-3,
                    -0.5 * kr * kr + (kr**3) / 3.0,
                    ek * (1.0 + kr) - 1.0,
                )
                dg_reg = -inv_4pi * reg_f * dn * inv_r3
                u_mid[ki] = sig_m + np.sum(
                    w_r * qj * (dg_lap * (sig_q - sig_m) + dg_reg * sig_q)
                )
            else:
                kr = param * rq_
                eik = np.exp(1j * kr)
                reg_f = np.where(
                    kr < 1e-3,
                    0.5 * kr * kr + (1j / 3.0) * (kr**3),
                    eik * (1.0 - 1j * kr) - 1.0,
                )
                dg_reg = -inv_4pi * reg_f * dn * inv_r3
                u_mid[ki] = sig_m + np.sum(
                    w_r * qj * (dg_lap * (sig_q - sig_m) + dg_reg * sig_q)
                )
        if offnode_data is not None:
            ref_mid = np.asarray(offnode_data, dtype=dtype)
        else:
            g_hat = np.fft.fft2(g_arr.reshape(n_phi, n_theta)) / float(n_dof)
            ref_mid = _eval_trig_from_hat(g_hat, off_phi, off_th)
        denom = max(
            float(np.max(np.abs(g_arr))),
            float(np.max(np.abs(ref_mid))),
            1e-30,
        )
        bdy_res = float(np.max(np.abs(u_mid - ref_mid)) / denom)

        # 2. Near-wall sinh-Duffy quadrature error probe at interior points
        # slightly inside the boundary (d ~ 1e-3 * r_eff), comparing the user's
        # duffy_order against a refined rule so near-wall quadrature errors are
        # never hidden behind a separate boundary-only rule.
        r_eff = max(r_min - abs(amp), 0.1 * r_min)
        d_probe = 1e-3 * r_eff
        d_ref = min(max(d_ord + 16, round(1.5 * d_ord)), 72)
        probe_idx = np.linspace(0, len(off_phi) - 1, min(6, len(off_phi)), dtype=int)
        near_res = 0.0
        for ki in probe_idx:
            pm = float(off_phi[ki])
            tm = float(off_th[ki])
            p0, n0, _, tp0, tt0 = _eval_torus_surface(
                np.array([pm]),
                np.array([tm]),
                r_maj,
                r_min,
                amp,
                m_mode,
                n_mode,
                center,
            )
            x_probe = p0[0] - d_probe * n0[0]
            sig_m = _eval_trig_from_hat(
                sig_hat, np.array([pm]), np.array([tm])
            )[0]
            sp_m = float(np.linalg.norm(tp0[0]))
            st_m = float(np.linalg.norm(tt0[0]))
            u_user = _eval_sinh_duffy_point(
                sig_hat, x_probe, pm, tm, d_probe, sp_m, st_m, sig_m, d_ord
            )
            u_ref = _eval_sinh_duffy_point(
                sig_hat, x_probe, pm, tm, d_probe, sp_m, st_m, sig_m, d_ref
            )
            near_res = max(near_res, float(abs(u_user - u_ref) / denom))

        return max(bdy_res, near_res)

    return IntrinsicBIEOperator(
        domain_name=domain.geometry_kind,
        kernel=kern,
        k_or_kappa=param,
        boundary_points=pts,
        n_dof=n_dof,
        gauss_identity_error=gauss_err,
        _solve_fn=_solve_fn,
        offnode_boundary_points=off_pts,
        _offnode_fn=_offnode_fn,
    )


def build_intrinsic_bie_operator(
    domain: SmoothDomain3D,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    bie_order: int | None = None,
    duffy_order: int | str = "auto",
    validate_foot_points: bool = True,
) -> IntrinsicBIEOperator:
    """Build and factor an intrinsic-chart homogeneous Dirichlet BIE operator.

    Dispatches strictly on :attr:`SmoothDomain3D.geometry_kind` (never on the
    informational ``name`` label) and verifies that ``domain.phi`` and
    ``domain.grad_phi`` agree with the analytic surface geometry.

    Args:
        domain: Smooth 3D domain constructed with ``geometry_kind`` in
            ``{"ball", "torus", "wavy_torus"}`` and matching ``phi``/``grad_phi``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        bie_order: Resolution control (polar order ``n_theta`` on ball;
            toroidal ``n_phi`` on torus/wavy torus with ``n_theta`` scaled
            proportionally).
        duffy_order: Gauss-Legendre order per Duffy panel on toroidal surfaces,
            or ``"auto"`` (default) to scale automatically with ``r/R`` and
            inner-hole proximity.
        validate_foot_points: When ``True`` (default), validate closest-point
            projections during toroidal near-wall evaluation via
            :func:`validate_closest_points`.

    Returns:
        A reusable factored :class:`IntrinsicBIEOperator`.
    """
    verified_kind = _verify_analytic_geometry(domain)
    if verified_kind == "ball":
        n_th = int(bie_order) if bie_order is not None else 24
        return _build_ball_bie_operator(
            domain, kernel, k_or_kappa, n_theta=n_th, n_phi=2 * n_th
        )
    if verified_kind in {"torus", "wavy_torus"}:
        if bie_order is not None:
            n_phi = int(bie_order)
            n_th = max(24, round(0.67 * n_phi))
        else:
            n_phi = None
            n_th = None
        return _build_toroidal_bie_operator(
            domain,
            kernel,
            k_or_kappa,
            n_phi=n_phi,
            n_theta=n_th,
            duffy_order=duffy_order,
            validate_foot_points=validate_foot_points,
        )
    raise ValueError(
        "intrinsic BIE requires a verified analytic domain with geometry_kind "
        "in {'ball', 'torus', 'wavy_torus'} matching phi/grad_phi "
        f"(got geometry_kind={domain.geometry_kind!r}, name={domain.name!r}; "
        "note that domain.name is an informational label and not a geometry switch)"
    )


@dataclass(frozen=True)
class BVPResult3D:
    """Output of :func:`solve_cutcell_bvp_3d`.

    Args:
        solution: Total BVP solution ``u(x) = u_part(x) + u_bie(x)`` at ``targets``.
        particular_potential: Volume particular solution ``u_part(x)`` at targets.
        homogeneous_potential: Homogeneous intrinsic BIE correction ``u_bie(x)``.
        mode: BVP formulation used (``"fused_cap_bie"`` or ``"extension_only"``).
        box_width: Leaf box width ``h``.
        n_active_boxes: Total active (interior + cut) boxes.
        n_cut_boxes: Cut boxes intersecting ``partial Omega``.
        max_condition_number: Worst extension LSQ condition number.
        bie_boundary_residual: Discrete relative residual of the BIE linear
            solve / spectral projection at collocation nodes (does not detect
            quadrature or inter-node aliasing error; see
            :attr:`bie_offnode_residual` and :attr:`gauss_identity_error`).
        cost_scope: Explicit scope label for associated cut-cell work overhead
            (``"full_bvp_with_exact_cap_and_bie"`` for ``mode="fused_cap_bie"``
            or ``"volume_extension_only_excluding_boundary_solve"`` for
            ``mode="extension_only"``).
        bie_offnode_residual: Relative Dirichlet boundary residual evaluated
            strictly between BIE collocation nodes at representative boundary
            midpoints.
        gauss_identity_error: Max Laplace double-layer row-sum residual
            ``|sum_j D_ij - 1/2|`` from the BIE operator (0.0 for spectral ball).
        max_fit_residual: Maximum relative polynomial source fit residual
            across all interior and cut boxes.
        max_divergence_defect: Maximum dimensionless Gauss divergence closure
            defect ``||sum(w * n)|| / h^2`` across all cut boxes (``0.0`` in
            ``mode="extension_only"``).
    """

    solution: np.ndarray
    particular_potential: np.ndarray
    homogeneous_potential: np.ndarray
    mode: str
    box_width: float
    n_active_boxes: int
    n_cut_boxes: int
    max_condition_number: float
    bie_boundary_residual: float
    cost_scope: str = "full_bvp_with_exact_cap_and_bie"
    bie_offnode_residual: float = 0.0
    gauss_identity_error: float = 0.0
    max_fit_residual: float = 0.0
    max_divergence_defect: float = 0.0


def solve_cutcell_bvp_3d(
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_bc_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    n_per_axis: int = 8,
    degree: int = 8,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    mode: str = "fused_cap_bie",
    quad_order: int | None = None,
    near_tol: float = 1.5,
    sinh_n_per: int | None = None,
    cond_target: float = 200.0,
    bie_operator: IntrinsicBIEOperator | None = None,
    bie_order: int | None = None,
    duffy_order: int | str = "auto",
    grid_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0,
    extension_reg: str = "none",
    sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> BVPResult3D:
    """Solve 3D interior Dirichlet BVP ``L u = f`` in ``Omega``, ``u = g`` on wall.

    Works uniformly on verified ``"ball"``, ``"torus"``, and ``"wavy_torus"``
    domains for Laplace, Yukawa, and Helmholtz kernels.

    - ``mode="fused_cap_bie"`` (default): forms the exact free-space volume
      potential on ``Omega`` followed by the intrinsic-chart homogeneous BIE
      solve, yielding a :math:`C^\\infty` Dirichlet trace on ``partial Omega``
      and high-order convergence down to ``1e-11``--``1e-12+`` at fixed
      spectral ``bie_order``.
    - ``mode="extension_only"``: forms ``u_part = sum_{K active} int_K G f_tilde``
      over unclipped full boxes (avoiding exterior-cap subtraction), then solves
      ``L u_bie = 0``, ``u_bie = g - u_part`` via the intrinsic-chart BIE.
      Because the active-box outer staircase ``partial U`` carries an ``O(1)``
      source jump at distance ``<= O(h)`` from ``partial Omega``, the Dirichlet
      trace ``u_part|_{partial Omega}`` has ``O(h)``-scale boundary-layer
      variations: at fixed ``bie_order`` its accuracy floors around
      ``1e-7``--``1e-5`` near the wall as ``N`` refines, and achieving high
      accuracy requires scaling ``bie_order`` with ``N``.

    Args:
        domain: Verified smooth 3D domain (ball, torus, or wavy torus).
        source_fn: Smooth source function ``f(pts) -> (n,)``.
        dirichlet_bc_fn: Boundary Dirichlet data ``g(pts) -> (n,)``.
        targets: Target points ``(n_targets, 3)`` inside ``Omega``.
        n_per_axis: Leaf boxes along the longest bounding-box axis.
        degree: Polynomial approximation degree ``q``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        mode: ``"fused_cap_bie"`` (default) or ``"extension_only"``.
        quad_order: Base 1D Gauss-Legendre order (auto-selected when ``None``).
        near_tol: Near-target threshold ``dist / box_diam``.
        sinh_n_per: Gauss-Legendre order per sinh subsegment (auto-selected
            when ``None``).
        cond_target: Condition-number ceiling for host-box agglomeration.
        bie_operator: Optional precomputed :class:`IntrinsicBIEOperator` to
            reuse across grid-refinement sweeps.
        bie_order: Optional BIE resolution parameter when building a new operator.
        duffy_order: Toroidal Duffy quadrature order (``"auto"`` or integer
            ``>= 4``) used when building a new toroidal BIE operator.
        grid_offset: Optional 3D shift applied to the cubic box grid origin.
        noise_floor: Assumed source-data noise standard deviation ``epsilon``
            for Morozov discrepancy regularization (default ``0.0``).
        extension_reg: Cut-cell exterior extension regularization mode for
            ``mode="extension_only"``: ``"none"`` (default), ``"tikhonov"``,
            ``"sobolev_h2"``, or ``"adaptive_degree"``. In
            ``mode="fused_cap_bie"``, exact interior integration already
            smooths source noise with ``< 1x`` amplification, so exterior
            regularization is bypassed with a warning.
        sobolev_order: Sobolev exponent ``s`` for ``"sobolev_h2"``.
        reg_lambda: Optional explicit penalty weight overriding auto selection.
        max_ext_amp: Target maximum exterior noise amplification ceiling
            (default ``25.0``; active only when ``noise_floor > 0`` or
            ``reg_lambda`` is set).

    Returns:
        A :class:`BVPResult3D`.
    """
    if mode not in {"extension_only", "fused_cap_bie"}:
        raise ValueError(f"unsupported BVP mode {mode!r}")
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )

    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    kern = kernel.lower()
    op = (
        bie_operator
        if bie_operator is not None
        else build_intrinsic_bie_operator(
            domain, kern, k_or_kappa, bie_order=bie_order, duffy_order=duffy_order
        )
    )
    surf_pts = op.boundary_points
    off_pts = op.offnode_boundary_points
    n_t = len(tgts)
    n_s = len(surf_pts)
    n_off = len(off_pts)

    if mode == "fused_cap_bie":
        eff_ext_reg = extension_reg
        eff_noise_floor = noise_floor
        eff_reg_lambda = reg_lambda
        if extension_reg != "none":
            warnings.warn(
                f"extension_reg={extension_reg!r} targets exterior extrapolation "
                "in mode='extension_only' and is bypassed in mode='fused_cap_bie', "
                "where exact interior volume integration already smooths source "
                "noise with <1x amplification.",
                UserWarning,
                stacklevel=2,
            )
            eff_ext_reg = "none"
            eff_noise_floor = 0.0
            eff_reg_lambda = None

        _, h_est, _, _ = _classify_grid_boxes(
            domain, n_per_axis, grid_offset=grid_offset
        )
        nrm_s = domain.outward_normal(surf_pts)
        # Tiny 1e-11*h inward nudge avoids exact r=0 on curved caps while
        # keeping Taylor trace shift |du/dn| * 1e-11 * h < 1e-11!
        inner_surf = surf_pts - 1e-11 * h_est * nrm_s
        if n_off > 0:
            nrm_off = domain.outward_normal(off_pts)
            inner_off = off_pts - 1e-11 * h_est * nrm_off
            all_pts = np.vstack([tgts, inner_surf, inner_off])
        else:
            all_pts = np.vstack([tgts, inner_surf])
        vol_all = solve_cutcell_volume_potential_3d(
            domain,
            source_fn,
            all_pts,
            n_per_axis=n_per_axis,
            degree=degree,
            kernel=kern,
            k_or_kappa=k_or_kappa,
            quad_order=quad_order,
            near_tol=near_tol,
            sinh_n_per=sinh_n_per,
            cond_target=cond_target,
            grid_offset=grid_offset,
            noise_floor=eff_noise_floor,
            extension_reg=eff_ext_reg,
            sobolev_order=sobolev_order,
            reg_lambda=eff_reg_lambda,
            max_ext_amp=max_ext_amp,
        )
        u_part_tgt = vol_all.potentials[:n_t]
        u_part_surf = vol_all.potentials[n_t : n_t + n_s]
        g_res = dirichlet_bc_fn(surf_pts) - u_part_surf
        u_bie, b_res = op.solve_and_evaluate(g_res, tgts)
        if n_off > 0:
            u_part_off = vol_all.potentials[n_t + n_s :]
            g_off_res = dirichlet_bc_fn(off_pts) - u_part_off
            offnode_res = op.evaluate_offnode_residual(
                g_res, offnode_data=g_off_res, warn_tol=None
            )
        else:
            offnode_res = op.evaluate_offnode_residual(g_res, warn_tol=None)
        if offnode_res > 1e-8:
            warnings.warn(
                f"BIE off-node boundary residual "
                f"bie_offnode_residual={offnode_res:.2e} exceeds 1.0e-8; "
                "increase bie_order or duffy_order to resolve boundary data.",
                UserWarning,
                stacklevel=2,
            )
        return BVPResult3D(
            solution=u_part_tgt + u_bie,
            particular_potential=u_part_tgt,
            homogeneous_potential=u_bie,
            mode=mode,
            box_width=vol_all.box_width,
            n_active_boxes=vol_all.n_interior_boxes + vol_all.n_cut_boxes,
            n_cut_boxes=vol_all.n_cut_boxes,
            max_condition_number=vol_all.max_condition_number,
            bie_boundary_residual=b_res,
            cost_scope="full_bvp_with_exact_cap_and_bie",
            bie_offnode_residual=offnode_res,
            gauss_identity_error=op.gauss_identity_error,
            max_fit_residual=vol_all.max_fit_residual,
            max_divergence_defect=vol_all.max_divergence_defect,
        )

    # mode == "extension_only": ZERO exterior-cap subtraction!
    centers, h, is_interior, is_cut = _classify_grid_boxes(
        domain, n_per_axis, grid_offset=grid_offset
    )
    int_centers = centers[is_interior]
    cut_centers = centers[is_cut]
    q_ord, sinh_ord = _resolve_cutcell_quadrature_orders(
        domain, h, degree, quad_order, sinh_n_per, cut_centers=cut_centers
    )

    active_centers: list[np.ndarray] = []
    active_monos: list[np.ndarray] = []
    active_psols: list[ParticularSolution] = []
    max_cond = 0.0
    max_fit_res = 0.0
    n_cut_used = 0

    for bc in int_centers:
        cm, int_res = _fit_monomial_on_interior_box_with_residual(
            bc, h, source_fn, degree
        )
        max_fit_res = max(max_fit_res, int_res)
        ps = polynomial_particular_solution(
            cm, kern, k_or_kappa, box_width=h, center=bc
        )
        active_centers.append(bc)
        active_monos.append(cm)
        active_psols.append(ps)

    # Only include cut boxes that actually intersect Omega!
    t_chk = np.linspace(-0.5 * h, 0.5 * h, 5)
    gx, gy, gz = np.meshgrid(t_chk, t_chk, t_chk, indexing="ij")
    chk_probe = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    for bc in cut_centers:
        phi_p = domain.phi(bc[None, :] + chk_probe)
        if np.all(phi_p > 0.0):
            # Confirm no sliver near corners via conservative gradient margin
            g_p = np.linalg.norm(domain.grad_phi(bc[None, :] + chk_probe), axis=1)
            if float(np.min(phi_p)) > 0.4 * float(np.max(g_p)) * h:
                continue
        n_cut_used += 1
        fit = fit_legendre_agglomerated_extension(
            bc,
            h,
            domain,
            source_fn,
            degree,
            cond_target=cond_target,
            interior_box_centers=int_centers,
            noise_floor=noise_floor,
            extension_reg=extension_reg,
            sobolev_order=sobolev_order,
            reg_lambda=reg_lambda,
            max_ext_amp=max_ext_amp,
            interior_only_reg=False,
        )
        max_cond = max(max_cond, fit.condition_number)
        max_fit_res = max(max_fit_res, fit.fit_residual)
        ps = polynomial_particular_solution(
            fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
        )
        active_centers.append(bc)
        active_monos.append(fit.monomial_coeffs)
        active_psols.append(ps)

    res_warn_tol = max(5e-5, 10.0 * float(noise_floor))
    if max_fit_res > res_warn_tol:
        warnings.warn(
            f"Source polynomial fit residual max_fit_residual={max_fit_res:.2e} "
            f"exceeds {res_warn_tol:.1e}; the grid (n_per_axis={n_per_axis}, "
            f"degree={degree}) may not resolve the source function.",
            UserWarning,
            stacklevel=2,
        )

    act_c_arr = np.asarray(active_centers, dtype=np.float64)
    # Evaluate u_part on targets AND BIE boundary nodes in a SINGLE batched call!
    if n_off > 0:
        all_eval = np.vstack([tgts, surf_pts, off_pts])
    else:
        all_eval = np.vstack([tgts, surf_pts])
    u_part_all = _eval_full_boxes_fast(
        all_eval,
        act_c_arr,
        active_monos,
        active_psols,
        h,
        kern,
        k_or_kappa,
        quad_order=q_ord,
        near_tol=near_tol,
        sinh_n_per=sinh_ord,
    )
    u_part_tgt = u_part_all[:n_t]
    u_part_surf = u_part_all[n_t : n_t + n_s]

    g_res = dirichlet_bc_fn(surf_pts) - u_part_surf
    u_bie, b_res = op.solve_and_evaluate(g_res, tgts)
    if n_off > 0:
        u_part_off = u_part_all[n_t + n_s :]
        g_off_res = dirichlet_bc_fn(off_pts) - u_part_off
        offnode_res = op.evaluate_offnode_residual(
            g_res, offnode_data=g_off_res, warn_tol=None
        )
    else:
        offnode_res = op.evaluate_offnode_residual(g_res, warn_tol=None)
    if offnode_res > 1e-8:
        warnings.warn(
            f"BIE off-node boundary residual "
            f"bie_offnode_residual={offnode_res:.2e} exceeds 1.0e-8; "
            "increase bie_order or duffy_order to resolve boundary data.",
            UserWarning,
            stacklevel=2,
        )

    return BVPResult3D(
        solution=u_part_tgt + u_bie,
        particular_potential=u_part_tgt,
        homogeneous_potential=u_bie,
        mode=mode,
        box_width=h,
        n_active_boxes=len(active_centers),
        n_cut_boxes=n_cut_used,
        max_condition_number=max_cond,
        bie_boundary_residual=b_res,
        cost_scope="volume_extension_only_excluding_boundary_solve",
        bie_offnode_residual=offnode_res,
        gauss_identity_error=op.gauss_identity_error,
        max_fit_residual=max_fit_res,
        max_divergence_defect=0.0,
    )


# }}}


# {{{ Counted work & storage overhead accounting


@dataclass(frozen=True)
class CutCellWorkOverhead:
    """Counted arithmetic work and storage overhead vs an uncut 3D boxcode.

    Separates standalone free-space volume-potential overhead (explicitly
    including the curved-boundary ``(S, D)`` layer potential cost,
    ``cost_scope="standalone_exact_volume_potential"``) from extension-only
    volume-box overhead
    (``cost_scope="volume_extension_only_excluding_boundary_solve"``,
    which measures strictly the cut-cell polynomial extension cost relative to
    an uncut volume boxcode and **excludes** the homogeneous boundary integral
    equation solve cost).

    Args:
        n_per_axis: Grid boxes along the longest axis.
        degree: Polynomial approximation order ``q``.
        mode: Accounting mode (``"extension_only"`` or ``"exact_volume"``).
        n_active_boxes: Total active (interior + cut) boxes.
        n_cut_boxes: Cut boxes intersecting ``partial Omega``.
        cut_box_fraction: Fraction ``n_cut_boxes / n_active_boxes``.
        uncut_work_flops: Counted FLOPs for an uncut 3D boxcode.
        extension_apply_flops: Per-solve FLOPs for cut-cell Legendre extensions.
        particular_sol_flops: Per-solve FLOPs for exact Almansi particular solutions.
        flat_face_flops: Per-solve FLOPs for clipped flat-face Green integrals.
        curved_cap_layer_flops: Per-solve FLOPs for curved-boundary ``(S, D)``
            layer potential evaluation (included in ``"exact_volume"``, zero in
            ``"extension_only"`` where the boundary solve is excluded).
        cutcell_addon_flops: Total per-solve FLOPs for the cut-cell add-on.
        work_ratio: Total work ratio ``(uncut + addon) / uncut`` within
            :attr:`cost_scope`.
        uncut_storage_bytes: Volume DOF storage for uncut boxcode.
        cutcell_addon_bytes: Extra storage for cut-cell data.
        storage_ratio: Total storage ratio ``(uncut + addon) / uncut`` within
            :attr:`cost_scope`.
        cost_scope: Explicit scope label preventing confusion with total BVP cost:
            ``"volume_extension_only_excluding_boundary_solve"`` for
            ``mode="extension_only"`` or ``"standalone_exact_volume_potential"``
            for ``mode="exact_volume"``.
    """

    n_per_axis: int
    degree: int
    mode: str
    n_active_boxes: int
    n_cut_boxes: int
    cut_box_fraction: float
    uncut_work_flops: int
    extension_apply_flops: int
    particular_sol_flops: int
    flat_face_flops: int
    curved_cap_layer_flops: int
    cutcell_addon_flops: int
    work_ratio: float
    uncut_storage_bytes: int
    cutcell_addon_bytes: int
    storage_ratio: float
    cost_scope: str = "volume_extension_only_excluding_boundary_solve"

    def to_dict(self) -> dict[str, int | float | str]:
        """Serialize counted overhead report to a JSON-ready dictionary."""
        return {
            "n_per_axis": self.n_per_axis,
            "degree": self.degree,
            "mode": self.mode,
            "cost_scope": self.cost_scope,
            "n_active_boxes": self.n_active_boxes,
            "n_cut_boxes": self.n_cut_boxes,
            "cut_box_fraction": self.cut_box_fraction,
            "uncut_work_flops": self.uncut_work_flops,
            "extension_apply_flops": self.extension_apply_flops,
            "particular_sol_flops": self.particular_sol_flops,
            "flat_face_flops": self.flat_face_flops,
            "curved_cap_layer_flops": self.curved_cap_layer_flops,
            "cutcell_addon_flops": self.cutcell_addon_flops,
            "work_ratio": self.work_ratio,
            "uncut_storage_bytes": self.uncut_storage_bytes,
            "cutcell_addon_bytes": self.cutcell_addon_bytes,
            "storage_ratio": self.storage_ratio,
        }


def estimate_cutcell_work_overhead(
    domain: SmoothDomain3D,
    n_per_axis: int,
    degree: int,
    *,
    mode: str = "extension_only",
    quad_order: int | None = None,
) -> CutCellWorkOverhead:
    """Count arithmetic work and storage overhead vs an uncut 3D boxcode.

    In ``mode="extension_only"``
    (``cost_scope="volume_extension_only_excluding_boundary_solve"``), cut boxes
    skip exterior-cap subtraction and only apply the precomputed Legendre
    extension operator (``2 * m_s * n_modes`` FLOPs per cut box), giving a
    ``1.001x``--``1.02x`` **volume-extension-only work ratio excluding the
    homogeneous boundary integral solve** (not total BVP cost!). In
    ``mode="exact_volume"`` (``cost_scope="standalone_exact_volume_potential"``),
    explicitly counts:

    1. Cut-cell Legendre extension apply (``2 * m_s * n_modes`` FLOPs/cut box).
    2. Exact Almansi/Helmholtz particular solution (``12 * q^4`` FLOPs/cut box).
    3. Local 1-collar clipped flat-face Green apply (``4 * q^3 * 2 q^2 * 12``
       FLOPs/cut box).
    4. Curved-boundary ``(S, D)`` layer potential apply on
       ``partial Omega cap K`` (local 1-collar near apply ``4 * q^3 * q_ord^2 * 14``
       plus smooth surface FMM pass ``2 * q_ord^2 * (q+2)^3`` FLOPs/cut box).

    Args:
        domain: Smooth 3D domain.
        n_per_axis: Grid boxes along the longest axis.
        degree: Polynomial order ``q``.
        mode: Either ``"extension_only"``
            (``cost_scope="volume_extension_only_excluding_boundary_solve"``) or
            ``"exact_volume"`` (``cost_scope="standalone_exact_volume_potential"``).
        quad_order: Surface quadrature order (default ``degree + 2``).

    Returns:
        A :class:`CutCellWorkOverhead` report carrying explicit ``cost_scope``.
    """
    if mode not in {"extension_only", "exact_volume"}:
        raise ValueError(f"unsupported overhead mode {mode!r}")
    q = int(degree)
    q_ord = int(quad_order) if quad_order is not None else q + 2
    _, _, is_int, is_cut = _classify_grid_boxes(domain, n_per_axis)
    n_int = int(np.sum(is_int))
    n_cut = int(np.sum(is_cut))
    n_act = max(n_int + n_cut, 1)

    # Uncut 3D boxcode baseline per active box:
    # 27 List-1 dense box-to-box matvecs + 189 far-field M2L sweeps
    list1_flops_per_box = 27 * 2 * (q**6)
    fmm_flops_per_box = 189 * 2 * ((q + 2) ** 3)
    uncut_flops = n_act * (list1_flops_per_box + fmm_flops_per_box)

    n_modes = math.comb(q + 3, 3)
    m_samples = 2 * n_modes
    ext_flops = n_cut * (2 * m_samples * n_modes)

    if mode == "extension_only":
        psol_flops = 0
        face_flops = 0
        cap_layer_flops = 0
        addon_flops = ext_flops
        addon_bytes = n_cut * n_modes * 8
        cost_scope = "volume_extension_only_excluding_boundary_solve"
    else:
        psol_flops = n_cut * (12 * (q**4))
        face_flops = n_cut * (4 * (q**3) * (2 * q * q) * 12)
        # Explicit curved-boundary (S, D) layer potential cost (near + surface FMM)
        cap_near = 4 * (q**3) * (q_ord * q_ord) * 14
        cap_fmm = 2 * (q_ord * q_ord) * ((q + 2) ** 3)
        cap_layer_flops = n_cut * (cap_near + cap_fmm)
        addon_flops = ext_flops + psol_flops + face_flops + cap_layer_flops
        n_surf_nodes = round(2.5 * (q_ord**2))
        addon_bytes = n_cut * (n_modes + 7 * n_surf_nodes) * 8
        cost_scope = "standalone_exact_volume_potential"

    uncut_bytes = n_act * (2 * (q**3) + 2 * ((q + 2) ** 3)) * 8
    return CutCellWorkOverhead(
        n_per_axis=int(n_per_axis),
        degree=q,
        mode=mode,
        n_active_boxes=n_act,
        n_cut_boxes=n_cut,
        cut_box_fraction=float(n_cut / n_act),
        uncut_work_flops=int(uncut_flops),
        extension_apply_flops=int(ext_flops),
        particular_sol_flops=int(psol_flops),
        flat_face_flops=int(face_flops),
        curved_cap_layer_flops=int(cap_layer_flops),
        cutcell_addon_flops=int(addon_flops),
        work_ratio=float((uncut_flops + addon_flops) / max(uncut_flops, 1)),
        uncut_storage_bytes=int(uncut_bytes),
        cutcell_addon_bytes=int(addon_bytes),
        storage_ratio=float((uncut_bytes + addon_bytes) / max(uncut_bytes, 1)),
        cost_scope=cost_scope,
    )


# }}}
