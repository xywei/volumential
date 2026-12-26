# SPDX-License-Identifier: MIT
"""3D cut-cell volume potentials via particular-solution Green subtraction.

Implements a high-order 3D cut-cell volume-potential method combining:

1. **Neighborhood-regularized polynomial extension**
   (:func:`fit_regularized_cell_extension`): fits a local degree-:math:`q`
   polynomial :math:`\\tilde{f}_K` on each cut leaf box :math:`K` from interior
   samples gathered over a :math:`3 \\times 3 \\times 3` neighbor stencil
   (radius :math:`R \\approx 2h`) in stencil-normalized Legendre coordinates,
   keeping the least-squares condition number :math:`O(1)` even as the interior
   volume fraction :math:`\\theta = |K \\cap \\Omega| / |K| \\to 10^{-6}`.
2. **Exact closed-form polynomial particular solution**
   (:func:`polynomial_particular_solution`): solves
   :math:`\\mathcal{L} \\tilde{u}_p = \\tilde{f}_K` analytically for 3D
   Laplace (:math:`\\Delta`), Yukawa (:math:`\\Delta - \\kappa^2`), and
   Helmholtz (:math:`\\Delta + k^2`) using an exact Almansi harmonic
   decomposition plus convergent radial Laplace-dominant power series at
   small/moderate wave numbers and exact finite Neumann series at large wave
   numbers, as well as a normal-aligned Cauchy-zero formulation for thin
   slivers.
3. **Exact exterior-cap and direct-interior Green reduction**
   (:func:`exterior_cap_green_correction`,
   :func:`direct_interior_green_potential`,
   :func:`cut_cell_volume_potential_dual_switch`): converts cut-cell volume
   integrals into high-order surface integrals over flat clipped box faces and
   the curved surface cap :math:`\\partial\\Omega \\cap K` (which produces
   standard :math:`(S, D)` layer data that fuses directly into boundary
   integral equation right-hand sides), supports an adaptive dual switch at
   :math:`\\theta = 0.5` to prevent cancellation for tiny slivers and avoid
   near-singular interior faces for mostly-interior cells, and includes a
   windowed short-range mode for :math:`\\operatorname{erfc}(r/\\sigma)/(4\\pi r)`.
4. **End-to-end 3D cut-cell volume-potential and BVP drivers**
   (:func:`solve_cutcell_volume_potential_3d`,
   :func:`solve_cutcell_bvp_3d`,
   :func:`estimate_cutcell_work_overhead`) for smooth 3D bodies including balls,
   tori, and wavy tori.
"""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss as _np_leggauss, legvander
from scipy.optimize import brentq
from scipy.special import erfc


@lru_cache(maxsize=64)
def leggauss(deg: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached 1D Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    t, w = _np_leggauss(int(deg))
    t.setflags(write=False)
    w.setflags(write=False)
    return t, w


__all__ = [
    "BVPResult3D",
    "CellExtensionFit",
    "CurvedCapLayerData",
    "CutCellBoundaryQuadrature",
    "CutCellWorkOverhead",
    "ExteriorCapResult",
    "ParticularSolution",
    "SmoothDomain3D",
    "VolumePotentialResult3D",
    "build_cutcell_boundary_quadrature",
    "cut_cell_volume_potential_dual_switch",
    "direct_interior_green_potential",
    "estimate_cutcell_work_overhead",
    "exterior_cap_green_correction",
    "fit_naive_sliver_extension",
    "fit_regularized_cell_extension",
    "make_ball_domain",
    "make_halfspace_domain",
    "make_torus_domain",
    "make_wavy_torus_domain",
    "polynomial_particular_solution",
    "solve_cutcell_bvp_3d",
    "solve_cutcell_volume_potential_3d",
]


_VALID_KERNELS = frozenset({"laplace", "yukawa", "helmholtz"})


def _ensure_real_values(vals: np.ndarray, context: str) -> np.ndarray:
    """Validate that source/coefficient inputs are real-valued float64 arrays."""
    arr = np.asarray(vals)
    if np.iscomplexobj(arr):
        raise ValueError(
            f"{context} expects real-valued source inputs; for complex sources, "
            "solve real and imaginary parts separately."
        )
    return np.asarray(arr, dtype=np.float64)


# {{{ Smooth 3D domain definitions


@dataclass(frozen=True)
class SmoothDomain3D:
    """Smooth 3D domain defined by a level-set function ``phi(x) < 0`` inside."""

    #: Human-readable geometry label.
    name: str
    #: Signed level-set callable ``(n, 3) -> (n,)`` (negative inside).
    phi: Callable[[np.ndarray], np.ndarray]
    #: Outward gradient callable ``(n, 3) -> (n, 3)``.
    grad_phi: Callable[[np.ndarray], np.ndarray]
    #: Lower corner ``(3,)`` of a tight axis-aligned bounding box.
    bbox_min: np.ndarray
    #: Upper corner ``(3,)`` of a tight axis-aligned bounding box.
    bbox_max: np.ndarray
    #: Optional global surface parametrization ``(u, v) -> (pts, nrm, jac)``.
    surface_parametrization: (
        Callable[
            [np.ndarray, np.ndarray],
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ]
        | None
    ) = None

    def is_inside(self, pts: np.ndarray) -> np.ndarray:
        """Return a boolean mask indicating points strictly inside the domain."""
        return self.phi(pts) < 0.0

    def outward_normal(self, pts: np.ndarray) -> np.ndarray:
        """Return unit outward normals at ``pts`` of shape ``(n, 3)``."""
        grad = self.grad_phi(pts)
        nrm = np.linalg.norm(grad, axis=1, keepdims=True)
        return grad / np.maximum(nrm, 1e-30)


def make_halfspace_domain(
    normal: tuple[float, float, float] | np.ndarray = (-1.0, 0.0, 0.0),
    offset: float = 0.0,
    bbox_halfwidth: float = 2.0,
) -> SmoothDomain3D:
    """Create a planar half-space ``dot(x, normal) - offset < 0``.

    Args:
        normal: Outward unit normal direction.
        offset: Signed plane offset along the unit normal.
        bbox_halfwidth: Half-width of the nominal bounding box.

    Returns:
        A :class:`SmoothDomain3D` representing the half-space.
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
        A :class:`SmoothDomain3D` with analytic signed distance and spherical
        surface parametrization.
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
        st = np.sin(theta)
        ct = np.cos(theta)
        sp = np.sin(phi_a)
        cp = np.cos(phi_a)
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
    )


def make_torus_domain(
    major_radius: float = 1.0,
    minor_radius: float = 0.35,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a smooth 3D torus around the z-axis.

    Args:
        major_radius: Distance from the z-axis to the tube centerline.
        minor_radius: Tube cross-section radius (must be smaller than
            ``major_radius``).
        center: Torus center coordinates.

    Returns:
        A :class:`SmoothDomain3D` with smooth polynomial-in-tube level set and
        toroidal surface parametrization.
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
    )


def make_wavy_torus_domain(
    major_radius: float = 1.0,
    minor_radius: float = 0.35,
    wave_amp: float = 0.05,
    m: int = 3,
    n: int = 2,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SmoothDomain3D:
    """Create a 3D wavy torus ``r = r0 + a * cos(m * phi) * cos(n * theta)``.

    Args:
        major_radius: Torus major radius ``R0``.
        minor_radius: Mean tube radius ``r0``.
        wave_amp: Corrugation amplitude ``a`` (must satisfy
            ``abs(a) < minor_radius`` and ``minor_radius + abs(a) < major_radius``).
        m: Toroidal wave mode number.
        n: Poloidal wave mode number.
        center: Center coordinates.

    Returns:
        A :class:`SmoothDomain3D` with analytic level set, analytic gradient,
        and exact ``(phi, theta)`` surface parametrization.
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

        cm = np.cos(m_int * ang_phi)
        sm = np.sin(m_int * ang_phi)
        cn = np.cos(n_int * ang_theta)
        sn = np.sin(n_int * ang_theta)

        # grad(r_tube) = (xi/r_tube) grad(rho) + (z/r_tube) e_z
        # grad(ang_phi) = (-y/rho^2, x/rho^2, 0)
        # grad(ang_theta) = (-z * grad(rho) + xi * e_z) / r_tube^2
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
        ang_phi = 2.0 * np.pi * u
        ang_theta = 2.0 * np.pi * v
        cp, sp = np.cos(ang_phi), np.sin(ang_phi)
        ct, st = np.cos(ang_theta), np.sin(ang_theta)
        cm, sm = np.cos(m_int * ang_phi), np.sin(m_int * ang_phi)
        cn, sn = np.cos(n_int * ang_theta), np.sin(n_int * ang_theta)

        r_s = r0 + amp * cm * cn
        dr_dphi = -amp * m_int * sm * cn
        dr_dtheta = -amp * n_int * cm * sn

        rho = r_maj + r_s * ct
        pts = c[None, :] + np.stack([rho * cp, rho * sp, r_s * st], axis=-1)

        # Tangent vectors with respect to (ang_phi, ang_theta)
        drho_dphi = dr_dphi * ct
        d_phi = np.stack(
            [
                drho_dphi * cp - rho * sp,
                drho_dphi * sp + rho * cp,
                dr_dphi * st,
            ],
            axis=-1,
        )
        drho_dtheta = dr_dtheta * ct - r_s * st
        d_theta = np.stack(
            [
                drho_dtheta * cp,
                drho_dtheta * sp,
                dr_dtheta * st + r_s * ct,
            ],
            axis=-1,
        )
        # Cross product d_theta x d_phi; orient outward using grad_phi
        cross = np.cross(d_theta, d_phi)
        cross_norm = np.linalg.norm(cross, axis=-1)
        nrm = cross / np.maximum(cross_norm[..., None], 1e-30)
        # Ensure outward orientation matching grad_phi
        g_ref = grad_phi(pts.reshape(-1, 3)).reshape(pts.shape)
        dot_sign = np.where(
            np.sum(nrm * g_ref, axis=-1, keepdims=True) >= 0.0, 1.0, -1.0
        )
        nrm = nrm * dot_sign
        jac = (4.0 * np.pi * np.pi) * cross_norm
        return pts, nrm, jac

    r_max = r0 + abs(amp)
    r_out = r_maj + r_max
    return SmoothDomain3D(
        name="wavy_torus",
        phi=phi,
        grad_phi=grad_phi,
        bbox_min=c + np.array([-r_out, -r_out, -r_max], dtype=np.float64),
        bbox_max=c + np.array([r_out, r_out, r_max], dtype=np.float64),
        surface_parametrization=surf_param,
    )


# }}}


# {{{ Polynomial basis helpers


@lru_cache(maxsize=32)
def _total_degree_exponents(degree: int) -> np.ndarray:
    """Return integer multi-indices ``(i, j, l)`` with ``i + j + l <= degree``."""
    return np.array(
        [
            (i, j, d - i - j)
            for d in range(degree + 1)
            for i in range(d, -1, -1)
            for j in range(d - i, -1, -1)
        ],
        dtype=np.int64,
    )


@lru_cache(maxsize=32)
def _legendre_norms(degree: int) -> np.ndarray:
    """Orthonormal L2([-1,1]^3) Legendre scaling factors for total degree."""
    ijk = _total_degree_exponents(degree)
    return np.sqrt(np.prod(2.0 * ijk + 1.0, axis=1) / 8.0)


def _eval_legendre_design(xi: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate orthonormal total-degree Legendre basis at ``xi`` of shape (n, 3)."""
    ijk = _total_degree_exponents(degree)
    norms = _legendre_norms(degree)
    vx = legvander(xi[:, 0], degree)
    vy = legvander(xi[:, 1], degree)
    vz = legvander(xi[:, 2], degree)
    return (vx[:, ijk[:, 0]] * vy[:, ijk[:, 1]] * vz[:, ijk[:, 2]]) * norms[None, :]


@lru_cache(maxsize=16)
def _cheb_nodes_to_monomial_1d(degree: int) -> np.ndarray:
    """Matrix mapping values at ``degree + 1`` Chebyshev nodes to monomials."""
    n = degree + 1
    k = np.arange(n, dtype=np.float64)
    nodes = np.cos(np.pi * (2.0 * k + 1.0) / (2.0 * n))
    vand = np.vander(nodes, N=n, increasing=True)
    return np.linalg.inv(vand)


@lru_cache(maxsize=16)
def _cheb_grid_3d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """3D tensor Chebyshev nodes in ``[-1, 1]^3`` and 1D node-to-monomial map."""
    n = degree + 1
    k = np.arange(n, dtype=np.float64)
    nodes_1d = np.cos(np.pi * (2.0 * k + 1.0) / (2.0 * n))
    gx, gy, gz = np.meshgrid(nodes_1d, nodes_1d, nodes_1d, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    return pts, _cheb_nodes_to_monomial_1d(degree)


def _eval_monomial_3d(coeffs: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Evaluate 3D monomial polynomial ``coeffs[i,j,l]`` at points ``(n, 3)``."""
    n0, n1, n2 = coeffs.shape
    p0 = np.vander(pts[:, 0], N=n0, increasing=True)
    p1 = np.vander(pts[:, 1], N=n1, increasing=True)
    p2 = np.vander(pts[:, 2], N=n2, increasing=True)
    # Separable BLAS contraction: O(n * (n0*n1*n2)) without 4-index blowup
    c_flat = np.ascontiguousarray(coeffs).reshape(n0 * n1, n2)
    tmp = (p2 @ c_flat.T).reshape(len(pts), n0, n1)
    tmp_1 = np.sum(tmp * p1[:, None, :], axis=2)
    return np.sum(tmp_1 * p0, axis=1)


def _eval_monomial_3d_val_and_grad(
    coeffs: np.ndarray, pts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D monomial polynomial and its gradient at points ``(n, 3)``."""
    n0, n1, n2 = coeffs.shape
    n_pts = len(pts)
    p0 = np.vander(pts[:, 0], N=n0, increasing=True)
    p1 = np.vander(pts[:, 1], N=n1, increasing=True)
    p2 = np.vander(pts[:, 2], N=n2, increasing=True)

    dp0 = np.zeros_like(p0)
    if n0 > 1:
        dp0[:, 1:] = p0[:, :-1] * np.arange(1, n0, dtype=np.float64)[None, :]
    dp1 = np.zeros_like(p1)
    if n1 > 1:
        dp1[:, 1:] = p1[:, :-1] * np.arange(1, n1, dtype=np.float64)[None, :]
    dp2 = np.zeros_like(p2)
    if n2 > 1:
        dp2[:, 1:] = p2[:, :-1] * np.arange(1, n2, dtype=np.float64)[None, :]

    c_flat = np.ascontiguousarray(coeffs).reshape(n0 * n1, n2)
    t_p2 = (p2 @ c_flat.T).reshape(n_pts, n0, n1)
    t_p1 = np.sum(t_p2 * p1[:, None, :], axis=2)
    val = np.sum(t_p1 * p0, axis=1)
    g0 = np.sum(t_p1 * dp0, axis=1)
    g1 = np.sum(np.sum(t_p2 * dp1[:, None, :], axis=2) * p0, axis=1)
    t_dp2 = (dp2 @ c_flat.T).reshape(n_pts, n0, n1)
    g2 = np.sum(np.sum(t_dp2 * p1[:, None, :], axis=2) * p0, axis=1)
    return val, np.stack([g0, g1, g2], axis=1)


def _laplacian_monomial(coeffs: np.ndarray) -> np.ndarray:
    """Apply the 3D coordinate Laplacian to a monomial tensor ``coeffs``."""
    n0, n1, n2 = coeffs.shape
    out = np.zeros_like(coeffs)
    if n0 > 2:
        f0 = np.arange(2, n0, dtype=np.float64)
        out[:-2, :, :] += coeffs[2:, :, :] * (f0 * (f0 - 1.0))[:, None, None]
    if n1 > 2:
        f1 = np.arange(2, n1, dtype=np.float64)
        out[:, :-2, :] += coeffs[:, 2:, :] * (f1 * (f1 - 1.0))[None, :, None]
    if n2 > 2:
        f2 = np.arange(2, n2, dtype=np.float64)
        out[:, :, :-2] += coeffs[:, :, 2:] * (f2 * (f2 - 1.0))[None, None, :]
    return out


def _mul_r2_same_shape(coeffs: np.ndarray) -> np.ndarray:
    """Multiply a monomial tensor by ``s0^2 + s1^2 + s2^2`` within its shape."""
    out = np.zeros_like(coeffs)
    out[2:, :, :] += coeffs[:-2, :, :]
    out[:, 2:, :] += coeffs[:, :-2, :]
    out[:, :, 2:] += coeffs[:, :, :-2]
    return out


def _recenter_and_rotate_monomial(
    coeffs: np.ndarray,
    old_center: np.ndarray,
    old_halfwidth: float,
    new_center: np.ndarray,
    new_halfwidth: float,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Convert box-local monomials exactly to a shifted/rotated frame.

    The new local coordinates ``t`` relate to physical coordinates ``x`` by
    ``x = new_center + new_halfwidth * (rotation @ t)`` (or ``rotation = I``).
    """
    q = coeffs.shape[0] - 1
    t_pts, inv_v = _cheb_grid_3d(q)
    if rotation is not None:
        phys = new_center[None, :] + new_halfwidth * (t_pts @ rotation.T)
    else:
        phys = new_center[None, :] + new_halfwidth * t_pts
    s_old = (phys - old_center[None, :]) / old_halfwidth
    vals = _eval_monomial_3d(coeffs, s_old).reshape(q + 1, q + 1, q + 1)
    # Separable 3D inverse Vandermonde transform
    c = np.tensordot(inv_v, vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    # Zero out tiny roundoff above total degree q
    grid = np.indices((q + 1, q + 1, q + 1)).sum(axis=0)
    return np.where(grid <= q, c, 0.0)


# }}}


# {{{ Step 1: Neighborhood-regularized polynomial extension


@dataclass(frozen=True)
class CellExtensionFit:
    """Result of fitting a degree-``q`` polynomial extension on a cut box."""

    #: Box-local scaled monomial coefficients ``(q + 1, q + 1, q + 1)``.
    monomial_coeffs: np.ndarray
    #: Center ``(3,)`` of the target box.
    box_center: np.ndarray
    #: Side length ``h`` of the target box.
    box_width: float
    #: Total polynomial degree ``q``.
    degree: int
    #: 2-norm condition number of the weighted least-squares Vandermonde matrix.
    condition_number: float
    #: Number of interior sample points used in the fit.
    n_samples: int
    #: Relative max residual on the interior fit samples.
    fit_residual: float
    #: Sampling radius (in physical units) used to collect interior samples.
    stencil_radius: float

    def eval_points(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate the extended polynomial at physical points ``(n, 3)``."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        s = (p - self.box_center[None, :]) / (0.5 * self.box_width)
        return _eval_monomial_3d(self.monomial_coeffs, s)


def _solve_weighted_legendre_fit(
    sample_pts: np.ndarray,
    sample_vals: np.ndarray,
    box_center: np.ndarray,
    box_width: float,
    degree: int,
    *,
    weight_scale: float = 1.0,
    stencil_radius: float = 1.0,
    reg_tol: float = 1e-13,
) -> CellExtensionFit:
    """Fit orthonormal Legendre polynomial in PCA-aligned stencil coordinates."""
    sample_vals = _ensure_real_values(sample_vals, "fit_regularized_cell_extension")
    n_modes = math.comb(degree + 3, 3)
    n_pts = len(sample_pts)
    if n_pts == 0:
        return CellExtensionFit(
            monomial_coeffs=np.zeros((degree + 1,) * 3, dtype=np.float64),
            box_center=box_center.copy(),
            box_width=float(box_width),
            degree=degree,
            condition_number=float("inf"),
            n_samples=0,
            fit_residual=float("inf"),
            stencil_radius=float(stencil_radius),
        )

    # Align local fit frame to the principal axes of the interior sample cloud
    # (automatically aligns with wall normal + tangent plane on curved cuts!)
    mean_pt = np.mean(sample_pts, axis=0)
    centered = sample_pts - mean_pt[None, :]
    if n_pts >= 4:
        cov = (centered.T @ centered) / float(n_pts)
        _, pca_frame = np.linalg.eigh(cov)
    else:
        pca_frame = np.eye(3, dtype=np.float64)

    z_rot = centered @ pca_frame
    z_lo = np.min(z_rot, axis=0)
    z_hi = np.max(z_rot, axis=0)
    z_mid = 0.5 * (z_lo + z_hi)
    z_half = np.maximum(0.5 * (z_hi - z_lo), 1e-15 * box_width)
    xi = (z_rot - z_mid[None, :]) / z_half[None, :]

    design = _eval_legendre_design(xi, degree)

    # Mild radial weighting prioritizing points near the cut box
    if weight_scale > 0.0:
        dist = np.linalg.norm(sample_pts - box_center[None, :], axis=1)
        rad_ref = max(stencil_radius, 0.5 * box_width)
        weights = np.exp(-0.5 * weight_scale * (dist / rad_ref) ** 2)
    else:
        weights = np.ones(n_pts, dtype=np.float64)
    sqrt_w = np.sqrt(weights)
    a_mat = design * sqrt_w[:, None]
    rhs = sample_vals * sqrt_w

    # Economy QR + tiny (n_modes x n_modes) SVD: exact cond(A) = cond(R) at
    # O(n_pts * n_modes^2) instead of full tall SVD
    if n_pts >= n_modes:
        q_mat, r_mat = np.linalg.qr(a_mat, mode="reduced")
        u_r, s_vals, vt_r = np.linalg.svd(r_mat, full_matrices=False)
        s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
        s_min = float(s_vals[-1]) if len(s_vals) == n_modes else 0.0
        cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
        cutoff = reg_tol * s_max
        inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
        leg_coeffs = vt_r.T @ (inv_s * (u_r.T @ (q_mat.T @ rhs)))
    else:
        u_svd, s_vals, vt_svd = np.linalg.svd(a_mat, full_matrices=False)
        cond = float("inf")
        cutoff = reg_tol * float(s_vals[0]) if len(s_vals) > 0 else 0.0
        inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
        leg_coeffs = vt_svd.T @ (inv_s * (u_svd.T @ rhs))

    pred_samples = design @ leg_coeffs
    denom = max(float(np.max(np.abs(sample_vals))), 1e-30)
    fit_res = float(np.max(np.abs(pred_samples - sample_vals)) / denom)

    # Exact basis conversion to box-local monomials on s in [-1, 1]^3 via
    # tensor Chebyshev collocation on K
    cheb_s, inv_v = _cheb_grid_3d(degree)
    cheb_phys = box_center[None, :] + (0.5 * box_width) * cheb_s
    cheb_z = (cheb_phys - mean_pt[None, :]) @ pca_frame
    cheb_xi = (cheb_z - z_mid[None, :]) / z_half[None, :]
    cheb_vals = (_eval_legendre_design(cheb_xi, degree) @ leg_coeffs).reshape(
        degree + 1, degree + 1, degree + 1
    )
    c = np.tensordot(inv_v, cheb_vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    grid = np.indices((degree + 1, degree + 1, degree + 1)).sum(axis=0)
    mono = np.where(grid <= degree, c, 0.0)

    return CellExtensionFit(
        monomial_coeffs=mono,
        box_center=box_center.copy(),
        box_width=float(box_width),
        degree=degree,
        condition_number=cond,
        n_samples=n_pts,
        fit_residual=fit_res,
        stencil_radius=float(stencil_radius),
    )


def fit_regularized_cell_extension(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    neighbor_radius: float = 1.6,
    nodes_per_axis: int | None = None,
    weight_scale: float = 2.0,
    reg_tol: float = 1e-13,
    precomputed_samples: tuple[np.ndarray, np.ndarray] | None = None,
) -> CellExtensionFit:
    """Fit a condition-number-safe polynomial extension on a cut box ``K``.

    Gathers interior sample points from the :math:`3 \\times 3 \\times 3`
    neighbor-box stencil within radius ``neighbor_radius * box_width`` (or
    filters ``precomputed_samples`` when provided) and solves a weighted
    least-squares fit in stencil-normalized orthonormal Legendre coordinates.

    Args:
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain specifying the interior ``phi(x) < 0``.
        source_fn: Smooth source function ``f(pts) -> (n,)`` evaluated ONLY at
            interior points.
        degree: Total polynomial degree ``q``.
        neighbor_radius: Stencil cutoff radius in units of ``box_width``
            (default ``2.0``).
        nodes_per_axis: Tensor Gauss-Legendre nodes per box axis when generating
            the local :math:`3 \\times 3 \\times 3` neighbor stencil (default
            ``max(degree + 1, 6)``).
        weight_scale: Mild Gaussian radial weight exponent (0 gives unweighted
            least squares).
        reg_tol: Relative singular-value cutoff for SVD regularization.
        precomputed_samples: Optional tuple ``(interior_pts, interior_vals)``
            of pre-sampled interior points and values to reuse across boxes.

    Returns:
        A :class:`CellExtensionFit` containing box-local monomial coefficients,
        condition number, sample count, and fit residual.
    """
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    n_modes = math.comb(degree + 3, 3)
    min_samples = max(int(2.5 * n_modes), n_modes + 24)
    max_samples = max(int(4.5 * n_modes), 360)
    rad = float(neighbor_radius) * h

    if precomputed_samples is not None:
        all_pts, all_vals = precomputed_samples
        diff = all_pts - center[None, :]
        d2 = np.sum(diff * diff, axis=1)
        best_fit: CellExtensionFit | None = None
        # Try compact radius first; expand if sample count is low or
        # conditioning indicates insufficient normal-direction planes.
        for r_mult in (1.0, 1.3, 1.7, 2.2):
            r_cur = rad * r_mult
            in_rad = np.nonzero(d2 <= r_cur * r_cur)[0]
            if len(in_rad) < min_samples:
                continue
            if len(in_rad) > max_samples:
                # Deterministic anti-aliased subsample preserving 3D planes
                rng_sub = np.random.default_rng(17)
                idx = rng_sub.choice(in_rad, size=max_samples, replace=False)
            else:
                idx = in_rad
            r_eff = float(np.sqrt(np.max(d2[idx])))
            cand_fit = _solve_weighted_legendre_fit(
                all_pts[idx],
                all_vals[idx],
                center,
                h,
                degree,
                weight_scale=weight_scale,
                stencil_radius=r_eff,
                reg_tol=reg_tol,
            )
            if (
                best_fit is None
                or cand_fit.condition_number < best_fit.condition_number
            ):
                best_fit = cand_fit
            if cand_fit.condition_number < 2.0e3:
                return cand_fit
        if best_fit is not None and math.isfinite(best_fit.condition_number):
            return best_fit
        k_take = min(len(all_pts), max(min_samples, max_samples))
        if k_take == 0:
            return _solve_weighted_legendre_fit(
                np.empty((0, 3)),
                np.empty(0),
                center,
                h,
                degree,
                weight_scale=weight_scale,
                stencil_radius=rad,
                reg_tol=reg_tol,
            )
        idx = (
            np.arange(len(all_pts))
            if k_take == len(all_pts)
            else np.argpartition(d2, k_take - 1)[:k_take]
        )
        r_eff = float(np.sqrt(np.max(d2[idx])))
        return _solve_weighted_legendre_fit(
            all_pts[idx],
            all_vals[idx],
            center,
            h,
            degree,
            weight_scale=weight_scale,
            stencil_radius=r_eff,
            reg_tol=reg_tol,
        )

    n_ax = int(nodes_per_axis) if nodes_per_axis is not None else max(degree + 1, 6)
    t_1d, _ = leggauss(n_ax)
    local_1d = 0.5 * h * t_1d
    gx, gy, gz = np.meshgrid(local_1d, local_1d, local_1d, indexing="ij")
    box_nodes = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    best_local: CellExtensionFit | None = None
    pts_in = np.empty((0, 3), dtype=np.float64)
    r_cur = rad
    for half_stencil, r_mult in ((1, 1.0), (2, 1.35), (2, 1.8), (3, 2.4)):
        r_cur = rad * r_mult
        offsets = np.arange(-half_stencil, half_stencil + 1, dtype=np.float64) * h
        ox, oy, oz = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        nb_centers = center[None, :] + np.stack(
            [ox.ravel(), oy.ravel(), oz.ravel()], axis=1
        )
        cand = (nb_centers[:, None, :] + box_nodes[None, :, :]).reshape(-1, 3)
        d2 = np.sum((cand - center[None, :]) ** 2, axis=1)
        cand = cand[d2 <= r_cur * r_cur]
        if len(cand) == 0:
            continue
        inside_mask = domain.is_inside(cand)
        pts_in = cand[inside_mask]
        if len(pts_in) >= min_samples:
            if len(pts_in) > max_samples:
                rng_sub = np.random.default_rng(17)
                take = rng_sub.choice(len(pts_in), size=max_samples, replace=False)
                pts_in = pts_in[take]
            vals_in = source_fn(pts_in)
            cand_fit = _solve_weighted_legendre_fit(
                pts_in,
                vals_in,
                center,
                h,
                degree,
                weight_scale=weight_scale,
                stencil_radius=r_cur,
                reg_tol=reg_tol,
            )
            if (
                best_local is None
                or cand_fit.condition_number < best_local.condition_number
            ):
                best_local = cand_fit
            if cand_fit.condition_number < 2.0e3:
                return cand_fit

    if best_local is not None:
        return best_local

    # Final fallback using whatever interior points were gathered
    vals_in = source_fn(pts_in) if len(pts_in) > 0 else np.empty(0, dtype=np.float64)
    return _solve_weighted_legendre_fit(
        pts_in,
        vals_in,
        center,
        h,
        degree,
        weight_scale=weight_scale,
        stencil_radius=r_cur,
        reg_tol=reg_tol,
    )


def fit_naive_sliver_extension(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    nodes_per_axis: int | None = None,
) -> CellExtensionFit:
    """Naive single-cell sliver polynomial fit using ONLY interior nodes in ``K``.

    Provided as a baseline to quantify the condition-number explosion and loss
    of accuracy suffered by single-cell sliver extrapolation compared to
    :func:`fit_regularized_cell_extension`.

    Args:
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain specifying the interior ``phi(x) < 0``.
        source_fn: Smooth source function ``f(pts) -> (n,)``.
        degree: Total polynomial degree ``q``.
        nodes_per_axis: Tensor Gauss-Legendre nodes per axis inside ``K``
            (default ``max(degree + 2, 8)``).

    Returns:
        A :class:`CellExtensionFit` evaluated in box-local Legendre coordinates
        from single-cell interior nodes only.
    """
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    n_ax = int(nodes_per_axis) if nodes_per_axis is not None else max(degree + 2, 8)
    t_1d, _ = leggauss(n_ax)
    gx, gy, gz = np.meshgrid(t_1d, t_1d, t_1d, indexing="ij")
    s_nodes = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    phys = center[None, :] + (0.5 * h) * s_nodes
    inside = domain.is_inside(phys)
    pts_in = phys[inside]
    s_in = s_nodes[inside]
    n_pts = len(pts_in)
    n_modes = math.comb(degree + 3, 3)

    if n_pts == 0:
        return CellExtensionFit(
            monomial_coeffs=np.zeros((degree + 1,) * 3, dtype=np.float64),
            box_center=center.copy(),
            box_width=h,
            degree=degree,
            condition_number=float("inf"),
            n_samples=0,
            fit_residual=float("inf"),
            stencil_radius=0.5 * math.sqrt(3.0) * h,
        )

    vals_in = source_fn(pts_in)
    # Naive fit directly in box-local [-1, 1]^3 Legendre basis without stencil
    design = _eval_legendre_design(s_in, degree)
    u_svd, s_vals, vt_svd = np.linalg.svd(design, full_matrices=False)
    if len(s_vals) < n_modes or s_vals[0] == 0.0:
        cond = float("inf")
    else:
        s_min = float(s_vals[-1])
        cond = float(s_vals[0] / s_min) if s_min > 0.0 else float("inf")

    cutoff = 1e-13 * float(s_vals[0]) if len(s_vals) > 0 else 0.0
    inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
    leg_coeffs = vt_svd.T @ (inv_s * (u_svd.T @ vals_in))

    pred = design @ leg_coeffs
    denom = max(float(np.max(np.abs(vals_in))), 1e-30)
    fit_res = float(np.max(np.abs(pred - vals_in)) / denom)

    cheb_s, inv_v = _cheb_grid_3d(degree)
    cheb_vals = (_eval_legendre_design(cheb_s, degree) @ leg_coeffs).reshape(
        degree + 1, degree + 1, degree + 1
    )
    c = np.tensordot(inv_v, cheb_vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    grid = np.indices((degree + 1, degree + 1, degree + 1)).sum(axis=0)
    mono = np.where(grid <= degree, c, 0.0)

    return CellExtensionFit(
        monomial_coeffs=mono,
        box_center=center.copy(),
        box_width=h,
        degree=degree,
        condition_number=cond,
        n_samples=n_pts,
        fit_residual=fit_res,
        stencil_radius=0.5 * math.sqrt(3.0) * h,
    )


# }}}


# {{{ Step 2: Exact closed-form polynomial particular solution


def _almansi_decompose(coeffs: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Decompose 3D monomial polynomial ``coeffs`` into harmonic Almansi terms.

    Returns a list of ``(n_deg, j_pow, h_coeffs)`` such that
    ``p(s) = sum (r^2)^{j_pow} * h_coeffs(s)`` with ``Delta_s h_coeffs == 0``
    and ``h_coeffs`` homogeneous of degree ``n_deg``.
    """
    n_side = coeffs.shape[0]
    grid = np.indices((n_side, n_side, n_side)).sum(axis=0)
    nz = coeffs != 0.0
    if not np.any(nz):
        return []
    d_max = int(np.max(grid[nz]))
    terms: dict[tuple[int, int], np.ndarray] = {}

    for d in range(d_max + 1):
        side = max(n_side, d + 1)
        rem = np.zeros((side, side, side), dtype=coeffs.dtype)
        rem[:n_side, :n_side, :n_side] = np.where(grid == d, coeffs, 0.0)
        if not np.any(rem):
            continue
        for j in range(d // 2, -1, -1):
            n_deg = d - 2 * j
            tmp = rem
            denom = 1.0
            for t in range(1, j + 1):
                tmp = _laplacian_monomial(tmp)
                denom *= float(2 * t * (2 * t + 2 * n_deg + 1))
            h_nj = tmp[: n_deg + 1, : n_deg + 1, : n_deg + 1] / denom
            if np.any(h_nj):
                key = (n_deg, j)
                if key in terms:
                    terms[key] = terms[key] + h_nj
                else:
                    terms[key] = h_nj.copy()
                if j > 0:
                    sub = np.zeros_like(rem)
                    sub[: n_deg + 1, : n_deg + 1, : n_deg + 1] = h_nj
                    for _ in range(j):
                        sub = _mul_r2_same_shape(sub)
                    rem = rem - sub

    return [(n_deg, j, arr) for (n_deg, j), arr in terms.items()]


def _inv_laplacian_almansi_monomial(coeffs: np.ndarray) -> np.ndarray:
    """Exact closed-form monomial right inverse of ``Delta_s`` via Almansi."""
    harm_terms = _almansi_decompose(coeffs)
    if not harm_terms:
        n_out = coeffs.shape[0] + 2
        return np.zeros((n_out, n_out, n_out), dtype=coeffs.dtype)
    max_d_out = max(n_deg + 2 * j + 2 for n_deg, j, _ in harm_terms)
    out = np.zeros((max_d_out + 1, max_d_out + 1, max_d_out + 1), dtype=coeffs.dtype)
    for n_deg, j, h_nj in harm_terms:
        fac = 1.0 / float((2 * j + 2) * (2 * j + 2 * n_deg + 3))
        d_out = n_deg + 2 * j + 2
        buf = np.zeros((d_out + 1, d_out + 1, d_out + 1), dtype=coeffs.dtype)
        buf[: n_deg + 1, : n_deg + 1, : n_deg + 1] = fac * h_nj
        for _ in range(j + 1):
            buf = _mul_r2_same_shape(buf)
        out[: d_out + 1, : d_out + 1, : d_out + 1] += buf
    return out


def _normal_aligned_cauchy_monomial(
    coeffs: np.ndarray, lam_scaled: float, max_extra: int = 64
) -> np.ndarray:
    """Solve ``(Delta_s - lam_scaled) u = f`` with ``u(0,.,.) = d_0 u(0,.,.) = 0``.

    Every nonzero term carries at least two powers of ``s_0``, preventing
    cancellation on thin slivers aligned with axis 0.
    """
    n = coeffs.shape[0]
    n0 = n + 2 if lam_scaled == 0.0 else n + 2 + max_extra
    u = np.zeros((n0, n, n), dtype=np.result_type(coeffs, lam_scaled, np.float64))
    fac = np.arange(2, n, dtype=np.float64)
    fac = fac * (fac - 1.0)
    c_norm = max(float(np.max(np.abs(coeffs))), 1e-30)
    last_active = n + 1

    for i in range(2, n0):
        rhs = np.zeros((n, n), dtype=u.dtype)
        if i - 2 < n:
            rhs += coeffs[i - 2]
        if n > 2:
            rhs[:-2, :] -= u[i - 2, 2:, :] * fac[:, None]
            rhs[:, :-2] -= u[i - 2, :, 2:] * fac[None, :]
        if lam_scaled != 0.0:
            rhs += lam_scaled * u[i - 2]
        u[i] = rhs / float(i * (i - 1))
        if i >= n + 3:
            # Check BOTH even and odd parity chains before stopping early
            tail_both = max(
                float(np.max(np.abs(u[i]))), float(np.max(np.abs(u[i - 1])))
            )
            last_active = i
            if tail_both < 1e-17 * c_norm:
                break
        elif i >= n + 2:
            last_active = i

    return u[: last_active + 1]


@dataclass
class ParticularSolution:
    """Exact closed-form particular solution satisfying ``L u_p = f_tilde``."""

    #: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    kernel: str
    #: Wave number ``k`` (Helmholtz) or screening ``kappa`` (Yukawa).
    k_or_kappa: float
    #: Expansion center ``(3,)`` in physical coordinates.
    center: np.ndarray
    #: Local scaling half-width ``a = h / 2``.
    halfwidth: float
    #: Solver branch used (Almansi, Neumann, series, or normal-aligned).
    regime: str
    #: Optional ``(3, 3)`` orthogonal frame for rotated local axes.
    rotation: np.ndarray | None = None
    #: Explicit 3D monomial coefficients when in polynomial form.
    monomial_coeffs: np.ndarray | None = None
    #: Compact Almansi harmonic terms and radial series coefficients.
    almansi_terms: list[Any] = field(default_factory=list)

    def _phys_to_local(self, pts: np.ndarray) -> np.ndarray:
        """Map physical coordinates ``(n, 3)`` to local scaled coordinates."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        rel = (p - self.center[None, :]) / self.halfwidth
        if self.rotation is not None:
            return rel @ self.rotation
        return rel

    def eval_value_and_grad(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_p(x), grad_x u_p(x))`` at physical points ``(n, 3)``."""
        s = self._phys_to_local(pts)
        inv_a = 1.0 / self.halfwidth

        if self.monomial_coeffs is not None:
            val, grad_s = _eval_monomial_3d_val_and_grad(self.monomial_coeffs, s)
            if self.rotation is not None:
                grad_x = (grad_s @ self.rotation.T) * inv_a
            else:
                grad_x = grad_s * inv_a
            return val, grad_x

        # Compact Almansi radial-series evaluation: u_p(s) = sum g(r^2) h_n(s)
        r2 = np.sum(s * s, axis=1)
        val = np.zeros(len(s), dtype=np.float64)
        grad_s = np.zeros_like(s, dtype=np.float64)

        for _n_deg, j_pow, h_nj, rad_coeffs in self.almansi_terms:
            h_val, h_grad = _eval_monomial_3d_val_and_grad(h_nj, s)
            # g(r^2) = sum_{m=0}^{M} rad_coeffs[m] * (r^2)^{j_pow + m + 1}
            # Evaluate Horner in r^2 for g and dg/d(r^2)
            n_m = len(rad_coeffs)
            p_base = r2**j_pow if j_pow > 0 else np.ones_like(r2)
            g_inner = np.zeros_like(r2)
            dg_inner = np.zeros_like(r2)
            for m in range(n_m - 1, -1, -1):
                pwr = j_pow + m + 1
                g_inner = g_inner * r2 + rad_coeffs[m]
                dg_inner = dg_inner * r2 + float(pwr) * rad_coeffs[m]
            g_val = g_inner * (p_base * r2)
            dg_dr2 = dg_inner * p_base
            val += g_val * h_val
            grad_s += (2.0 * dg_dr2 * h_val)[:, None] * s + g_val[:, None] * h_grad

        grad_x = (
            (grad_s @ self.rotation.T) * inv_a
            if self.rotation is not None
            else grad_s * inv_a
        )
        return val, grad_x

    def eval_pde_operator(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate the exact PDE operator ``L u_p(x)`` at physical points."""
        s = self._phys_to_local(pts)
        inv_a2 = 1.0 / (self.halfwidth * self.halfwidth)
        lam_phys = _kernel_pde_lambda(self.kernel, self.k_or_kappa)

        if self.monomial_coeffs is not None:
            lap_c = _laplacian_monomial(self.monomial_coeffs)
            lap_val = _eval_monomial_3d(lap_c, s) * inv_a2
            if lam_phys == 0.0:
                return lap_val
            u_val = _eval_monomial_3d(self.monomial_coeffs, s)
            return lap_val - lam_phys * u_val

        # Analytic Delta_s( (r^2)^k h_n ) = 2k(2k + 2n + 1) (r^2)^{k-1} h_n
        r2 = np.sum(s * s, axis=1)
        u_val = np.zeros(len(s), dtype=np.float64)
        lap_s_val = np.zeros(len(s), dtype=np.float64)
        for n_deg, j_pow, h_nj, rad_coeffs in self.almansi_terms:
            h_val = _eval_monomial_3d(h_nj, s)
            n_m = len(rad_coeffs)
            p_base = r2**j_pow if j_pow > 0 else np.ones_like(r2)
            g_inner = np.zeros_like(r2)
            lap_inner = np.zeros_like(r2)
            for m in range(n_m - 1, -1, -1):
                k_pwr = j_pow + m + 1
                g_inner = g_inner * r2 + rad_coeffs[m]
                lap_inner = lap_inner * r2 + (
                    rad_coeffs[m] * float(2 * k_pwr * (2 * k_pwr + 2 * n_deg + 1))
                )
            u_val += (g_inner * p_base * r2) * h_val
            lap_s_val += (lap_inner * p_base) * h_val
        return lap_s_val * inv_a2 - lam_phys * u_val


def _kernel_pde_lambda(kernel: str, k_or_kappa: float) -> float:
    """Return ``lambda`` in ``(Delta - lambda) u = f``."""
    k = kernel.lower()
    if k not in _VALID_KERNELS:
        raise ValueError(
            f"unsupported kernel {kernel!r}; choose from {_VALID_KERNELS}"
        )
    if k == "laplace":
        return 0.0
    if k == "yukawa":
        return float(k_or_kappa) ** 2
    return -(float(k_or_kappa) ** 2)


def polynomial_particular_solution(
    coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    box_width: float = 2.0,
    center: np.ndarray | tuple[float, float, float] | None = None,
    mode: str = "auto",
    rotation: np.ndarray | None = None,
) -> ParticularSolution:
    """Compute an exact closed-form particular solution ``L u_p = f_tilde``.

    Given 3D monomial coefficients ``coeffs`` (shape ``(q + 1, q + 1, q + 1)``)
    in local scaled coordinates ``s = (x - center) / (box_width / 2)`` (rotated
    by ``rotation`` if provided), solves:

    - **Laplace**: ``Delta u_p = f_tilde`` via exact :math:`O(q^3)` Almansi
      homogeneous recursion.
    - **Yukawa**: ``(Delta - kappa^2) u_p = f_tilde`` via exact finite Neumann
      series for large ``kappa * h`` and cancellation-free Almansi
      Laplace-dominant power series for small/moderate ``kappa * h``.
    - **Helmholtz**: ``(Delta + k^2) u_p = f_tilde`` via exact finite Neumann
      sum for large ``k * h`` and cancellation-free Almansi Laplace-dominant
      power series for small/moderate ``k * h``.

    Args:
        coeffs: Monomial coefficient array of shape ``(q + 1, q + 1, q + 1)``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening parameter ``kappa`` (Yukawa) or wave number ``k``
            (Helmholtz). Ignored for Laplace.
        box_width: Side length ``h`` of the local coordinate box.
        center: Physical center ``(3,)`` of the local coordinates (default
            origin).
        mode: Branch selector: ``"auto"``, ``"neumann"``, ``"series"``, or
            ``"normal_aligned"`` (zero Cauchy data on ``s_0 = 0`` for thin
            slivers).
        rotation: Optional ``(3, 3)`` orthogonal matrix whose columns are the
            local coordinate basis vectors.

    Returns:
        A :class:`ParticularSolution` instance supporting exact value, gradient,
        and PDE operator evaluation.
    """
    kern = kernel.lower()
    if kern not in _VALID_KERNELS:
        raise ValueError(
            f"unsupported kernel {kernel!r}; choose from {_VALID_KERNELS}"
        )
    c_arr = _ensure_real_values(coeffs, "polynomial_particular_solution")
    if c_arr.ndim != 3 or len(set(c_arr.shape)) != 1:
        raise ValueError("coeffs must be a cubic 3D array of shape (q+1, q+1, q+1)")
    a = 0.5 * float(box_width)
    a2 = a * a
    ctr = (
        np.zeros(3, dtype=np.float64)
        if center is None
        else np.asarray(center, dtype=np.float64).copy()
    )
    rot = None if rotation is None else np.asarray(rotation, dtype=np.float64).copy()
    param = float(k_or_kappa)
    lam_phys = _kernel_pde_lambda(kern, param)
    lam_scaled = lam_phys * a2

    if mode == "normal_aligned":
        u_mono = _normal_aligned_cauchy_monomial(a2 * c_arr, lam_scaled)
        return ParticularSolution(
            kernel=kern,
            k_or_kappa=param,
            center=ctr,
            halfwidth=a,
            regime="normal_aligned_cauchy",
            rotation=rot,
            monomial_coeffs=u_mono,
        )

    if kern == "laplace" or param == 0.0:
        u_mono = _inv_laplacian_almansi_monomial(a2 * c_arr)
        return ParticularSolution(
            kernel=kern,
            k_or_kappa=0.0,
            center=ctr,
            halfwidth=a,
            regime="laplace_almansi",
            rotation=rot,
            monomial_coeffs=u_mono,
        )

    # Decide between exact finite Neumann series (large k*a) and Almansi
    # Laplace-dominant series (small/moderate k*a) to prevent cancellation.
    kt = abs(param) * a
    nz_idx = np.nonzero(c_arr)
    eff_deg = (
        int(np.max(nz_idx[0] + nz_idx[1] + nz_idx[2]))
        if len(nz_idx[0]) > 0
        else 0
    )
    # Neumann growth factor scales like (d*(d-1)/kt^2)^(d//2); switch once
    # kt >= max(2.5, 0.85 * eff_deg) so Neumann terms stay O(1) with 0 cancellation.
    use_neumann = (mode == "neumann") or (
        mode == "auto" and kt >= max(2.5, 0.85 * float(eff_deg))
    )

    if use_neumann:
        # (Delta_s - lam_scaled) u = a^2 f
        # => u = -a^2/lam_scaled * sum (Delta_s/lam_scaled)^j f
        # Iterate through eff_deg // 2 + 1 (covering full tensor degree up to 3*q)
        # until Delta^j f vanishes identically.
        u_mono = np.zeros_like(c_arr, dtype=np.float64)
        cur = (a2 * c_arr).copy()
        inv_lam = 1.0 / lam_scaled
        scale = -inv_lam
        for _ in range(eff_deg // 2 + 1):
            u_mono += scale * cur
            cur = _laplacian_monomial(cur)
            if not np.any(cur):
                break
            scale *= inv_lam
        return ParticularSolution(
            kernel=kern,
            k_or_kappa=param,
            center=ctr,
            halfwidth=a,
            regime="neumann",
            rotation=rot,
            monomial_coeffs=u_mono,
        )

    # Small/moderate kt: exact Almansi harmonic decomposition + convergent 1D
    # radial series g_{n,j}(r^2) = sum_{m>=0} c_m (r^2)^{j+m+1}
    harm_terms = _almansi_decompose(a2 * c_arr)
    almansi_radial: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    # Maximum r^2 on [-1, 1]^3 is 3.0; allow slight safety margin 3.5
    r2_bound = 3.5
    for n_deg, j_pow, h_nj in harm_terms:
        cm = 1.0 / float((2 * j_pow + 2) * (2 * j_pow + 2 * n_deg + 3))
        rad_list = [cm]
        max_term = abs(cm) * (r2_bound ** (j_pow + 1))
        for m in range(1, 64):
            k_pwr = j_pow + m + 1
            cm = cm * lam_scaled / float(2 * k_pwr * (2 * k_pwr + 2 * n_deg + 1))
            rad_list.append(cm)
            cur_bound = abs(cm) * (r2_bound**k_pwr)
            max_term = max(max_term, cur_bound)
            if cur_bound < 1e-17 * max(max_term, 1e-300):
                break
        almansi_radial.append(
            (n_deg, j_pow, h_nj, np.asarray(rad_list, dtype=np.float64))
        )

    return ParticularSolution(
        kernel=kern,
        k_or_kappa=param,
        center=ctr,
        halfwidth=a,
        regime="laplace_dominant_series",
        rotation=rot,
        monomial_coeffs=None,
        almansi_terms=almansi_radial,
    )


# }}}


# {{{ High-order implicit height-function quadrature for cut cells


def _solve_1d_root_vec(
    f_vec: Callable[[np.ndarray], np.ndarray],
    df_vec: Callable[[np.ndarray], np.ndarray] | None,
    a: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-15,
) -> np.ndarray:
    """Vectorized safeguarded Newton + bisection for bracketed 1D roots."""
    lo = np.asarray(a, dtype=np.float64).copy()
    hi = np.asarray(b, dtype=np.float64).copy()
    flo = f_vec(lo)
    fhi = f_vec(hi)
    f_scale = np.maximum(np.abs(flo), np.abs(fhi))

    # Immediately lock any exact endpoint roots
    x = 0.5 * (lo + hi)
    done = np.zeros(len(lo), dtype=bool)
    at_lo = np.abs(flo) == 0.0
    at_hi = (~at_lo) & (np.abs(fhi) == 0.0)
    x = np.where(at_lo, lo, np.where(at_hi, hi, x))
    done |= at_lo | at_hi
    if np.all(done):
        return x

    # 12 bisection steps shrink bracket by 2^-12, then safeguarded Newton
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        fmid = f_vec(mid)
        hit = (~done) & (np.abs(fmid) == 0.0)
        x = np.where(hit, mid, x)
        done |= hit
        same = (flo * fmid) > 0.0
        lo = np.where((~done) & same, mid, lo)
        flo = np.where((~done) & same, fmid, flo)
        hi = np.where((~done) & (~same), mid, hi)
        if np.all(done):
            return x

    x = np.where(done, x, 0.5 * (lo + hi))
    if df_vec is not None:
        for _ in range(16):
            if np.all(done):
                break
            fx = f_vec(x)
            dfx = df_vec(x)
            scale = np.maximum(
                f_scale, np.abs(dfx) * np.maximum(1.0, np.abs(x))
            )
            tol_x = tol * np.maximum(1.0, np.abs(x))
            converged_now = (np.abs(fx) <= tol * scale) | ((hi - lo) <= tol_x)
            done |= converged_now
            if np.all(done):
                break
            has_df = np.abs(dfx) > 1e-300
            safe_df = np.where(has_df, dfx, 1.0)
            cand = x - np.where(has_df, fx / safe_df, 0.0)
            in_bracket = (cand > lo) & (cand < hi)
            x_next = np.where(in_bracket, cand, 0.5 * (lo + hi))
            fx_next = f_vec(x_next)
            hit = (~done) & (np.abs(fx_next) <= tol * scale)
            same = (flo * fx_next) > 0.0
            lo = np.where((~done) & (~hit) & same, x_next, lo)
            flo = np.where((~done) & (~hit) & same, fx_next, flo)
            hi = np.where((~done) & (~hit) & (~same), x_next, hi)
            x = np.where(done, x, x_next)
            done |= hit
    else:
        for _ in range(44):
            if np.all(done):
                break
            mid = 0.5 * (lo + hi)
            fmid = f_vec(mid)
            tol_x = tol * np.maximum(1.0, np.abs(mid))
            hit = (~done) & ((np.abs(fmid) == 0.0) | ((hi - lo) <= tol_x))
            x = np.where(hit, mid, x)
            done |= hit
            same = (flo * fmid) > 0.0
            lo = np.where((~done) & same, mid, lo)
            flo = np.where((~done) & same, fmid, flo)
            hi = np.where((~done) & (~same), mid, hi)
        x = np.where(done, x, 0.5 * (lo + hi))
    return x


_UNIT_5 = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
_UNIT_5_U, _UNIT_5_V = np.meshgrid(_UNIT_5, _UNIT_5, indexing="ij")
_UNIT_5_UF = _UNIT_5_U.ravel()
_UNIT_5_VF = _UNIT_5_V.ravel()
_UNIT_11 = np.linspace(0.0, 1.0, 11, dtype=np.float64)


def _find_1d_roots_with_extrema_vec(
    f_vec: Callable[[np.ndarray], np.ndarray],
    df_vec: Callable[[np.ndarray], np.ndarray] | None,
    a: float,
    b: float,
) -> list[float]:
    """Vectorized scan + brentq root finder on ``(a, b)``, catching grazing caps."""
    xs = a + (b - a) * _UNIT_11
    if df_vec is not None:
        dfs = df_vec(xs)
        ch_df = np.nonzero(dfs[:-1] * dfs[1:] < 0.0)[0]
        if len(ch_df) > 0:
            extra = []
            for i in ch_df:
                with contextlib.suppress(ValueError):
                    extra.append(
                        float(
                            brentq(
                                lambda t: float(df_vec(np.array([t]))[0]),
                                float(xs[i]),
                                float(xs[i + 1]),
                                xtol=1e-14,
                            )
                        )
                    )
            if extra:
                xs = np.sort(
                    np.concatenate([xs, np.asarray(extra, dtype=np.float64)])
                )

    fs = f_vec(xs)
    roots: list[float] = []
    # Exact zeros
    for idx_z in np.nonzero(fs == 0.0)[0]:
        roots.append(float(xs[idx_z]))
    # Sign changes
    for i in np.nonzero(fs[:-1] * fs[1:] < 0.0)[0]:
        roots.append(
            float(
                brentq(
                    lambda t: float(f_vec(np.array([t]))[0]),
                    float(xs[i]),
                    float(xs[i + 1]),
                    xtol=1e-15,
                    rtol=1e-15,
                )
            )
        )

    span = b - a
    out: list[float] = []
    for r in sorted(roots):
        if a + 1e-13 * span < r < b - 1e-13 * span and (
            not out or abs(r - out[-1]) > 1e-12 * span
        ):
            out.append(r)
    return out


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
    ng: int = 8,
    depth: int = 0,
    max_depth: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on ``{(u,v) in [u0,u1]x[v0,v1] : psi(u,v) >= 0}``."""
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
    rect_span = math.hypot(u1 - u0, v1 - v0)
    diag_step = 0.5 * rect_span / 4.0

    for fn, gfn in psi_list:
        vals = fn(uf, vf)
        gu, gv = gfn(uf, vf)
        gmax = float(np.max(np.hypot(gu, gv)))
        vmax = float(np.max(np.abs(vals)))
        # Handle genuinely constant constraint on this 2D rectangle (e.g.
        # planar cut parallel to the base plane) in a scale-invariant way:
        # avoid spurious 4^max_depth recursion while preserving small nonzero
        # gradients of arbitrarily scaled level sets.
        if gmax * rect_span <= 1e-13 * vmax:
            mean_v = float(np.mean(vals))
            if mean_v < 0.0:
                return np.empty(0), np.empty(0), np.empty(0)
            continue
        margin = 1.6 * gmax * diag_step + 1e-14 * max(vmax, gmax * rect_span)
        if np.all(vals < -margin):
            return np.empty(0), np.empty(0), np.empty(0)
        if np.all(vals > margin):
            continue
        active.append((fn, gfn, vals, gu, gv))

    t, w = leggauss(ng)
    if not active:
        ug = 0.5 * (u1 - u0) * t + 0.5 * (u0 + u1)
        wu = 0.5 * (u1 - u0) * w
        vg = 0.5 * (v1 - v0) * t + 0.5 * (v0 + v1)
        wv = 0.5 * (v1 - v0) * w
        ug2, vg2 = np.meshgrid(ug, vg, indexing="ij")
        return ug2.ravel(), vg2.ravel(), np.outer(wu, wv).ravel()

    def _is_mono(g: np.ndarray, gnorm: np.ndarray) -> bool:
        if not (np.all(g > 0.0) or np.all(g < 0.0)):
            return False
        g_abs = np.abs(g)
        g_peak = float(np.max(gnorm))
        return g_peak > 0.0 and float(np.min(g_abs)) > 0.15 * g_peak

    mono_v = all(_is_mono(gv, np.hypot(gu, gv)) for _, _, _, gu, gv in active)
    mono_u = all(_is_mono(gu, np.hypot(gu, gv)) for _, _, _, gu, gv in active)

    if (not mono_v and not mono_u) and depth < max_depth:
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

    if swap:
        swapped = [
            (
                lambda a, b, f=fn: f(b, a),
                lambda a, b, g=gfn: (g(b, a)[1], g(b, a)[0]),
            )
            for fn, gfn in psi_list
        ]
        uq, vq, wq = _quad_2d_implicit_domain(
            swapped, v0, v1, u0, u1, ng=ng, depth=depth, max_depth=max_depth
        )
        return vq, uq, wq

    # Sweep along u, height along v
    breaks = [u0, u1]
    for fn, gfn, _, _, _ in active:
        for v_edge in (v0, v1):
            breaks.extend(
                _find_1d_roots_with_extrema_vec(
                    lambda xs, f=fn, ve=v_edge: f(xs, np.full_like(xs, ve)),
                    lambda xs, g=gfn, ve=v_edge: g(xs, np.full_like(xs, ve))[0],
                    u0,
                    u1,
                )
            )
    breaks = sorted(breaks)
    uniq = [breaks[0]]
    for b in breaks[1:]:
        if b - uniq[-1] > 1e-13 * (u1 - u0):
            uniq.append(b)
    uniq[-1] = u1

    us, vs, ws = [], [], []
    for a_sub, b_sub in itertools.pairwise(uniq):
        ug = 0.5 * (b_sub - a_sub) * t + 0.5 * (a_sub + b_sub)
        wu = 0.5 * (b_sub - a_sub) * w
        v_lo = np.full(ng, v0, dtype=np.float64)
        v_hi = np.full(ng, v1, dtype=np.float64)

        for fn, gfn, _, _, gv in active:
            inc = float(np.mean(gv)) > 0.0
            f0 = fn(ug, np.full(ng, v0))
            f1 = fn(ug, np.full(ng, v1))
            if inc:
                need = (f0 < 0.0) & (f1 > 0.0)
                if np.any(need):
                    u_need = ug[need]
                    r = _solve_1d_root_vec(
                        lambda vv, uu=u_need, f=fn: f(uu, vv),
                        lambda vv, uu=u_need, g=gfn: g(uu, vv)[1],
                        np.full(len(u_need), v0),
                        np.full(len(u_need), v1),
                    )
                    v_lo[need] = np.maximum(v_lo[need], r)
                v_lo = np.where(f1 <= 0.0, v1 + 1.0, v_lo)
            else:
                need = (f0 > 0.0) & (f1 < 0.0)
                if np.any(need):
                    u_need = ug[need]
                    r = _solve_1d_root_vec(
                        lambda vv, uu=u_need, f=fn: f(uu, vv),
                        lambda vv, uu=u_need, g=gfn: g(uu, vv)[1],
                        np.full(len(u_need), v0),
                        np.full(len(u_need), v1),
                    )
                    v_hi[need] = np.minimum(v_hi[need], r)
                v_hi = np.where(f0 <= 0.0, v0 - 1.0, v_hi)

        valid = v_hi > v_lo + 1e-15 * (v1 - v0)
        if not np.any(valid):
            continue
        ug_v = ug[valid]
        wu_v = wu[valid]
        lo_v = v_lo[valid]
        hi_v = v_hi[valid]
        vg_2d = (
            0.5 * (hi_v - lo_v)[:, None] * t[None, :] + 0.5 * (lo_v + hi_v)[:, None]
        )
        wv_2d = 0.5 * (hi_v - lo_v)[:, None] * w[None, :]
        us.append(np.broadcast_to(ug_v[:, None], vg_2d.shape).ravel())
        vs.append(vg_2d.ravel())
        ws.append((wu_v[:, None] * wv_2d).ravel())

    if not ws:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)


def _assemble_3d_points(
    axis: int,
    const_val: float | np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Place ``(u, v)`` on non-``axis`` coords and ``const_val`` on ``axis``."""
    n = len(u)
    other = [d for d in range(3) if d != axis]
    pts = np.empty((n, 3), dtype=np.float64)
    pts[:, axis] = const_val
    pts[:, other[0]] = u
    pts[:, other[1]] = v
    return pts


def _face_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    domain: SmoothDomain3D,
    region_sign: float,
    ng: int,
    *,
    u_bounds: tuple[float, float] | None = None,
    v_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on one clipped box face ``region_sign * phi >= 0``.

    ``region_sign = +1.0`` integrates the exterior portion ``phi >= 0``;
    ``region_sign = -1.0`` integrates the interior portion ``phi <= 0``.
    """
    other = [d for d in range(3) if d != axis]
    face_coord = box_min[axis] if side < 0 else box_max[axis]
    u0, u1 = (
        (float(box_min[other[0]]), float(box_max[other[0]]))
        if u_bounds is None
        else u_bounds
    )
    v0, v1 = (
        (float(box_min[other[1]]), float(box_max[other[1]]))
        if v_bounds is None
        else v_bounds
    )

    def psi_fn(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        pts = _assemble_3d_points(axis, face_coord, u, v)
        return region_sign * domain.phi(pts)

    def psi_grad(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = _assemble_3d_points(axis, face_coord, u, v)
        g = region_sign * domain.grad_phi(pts)
        return g[:, other[0]], g[:, other[1]]

    uq, vq, wq = _quad_2d_implicit_domain(
        [(psi_fn, psi_grad)], u0, u1, v0, v1, ng=ng
    )
    if len(wq) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    pts = _assemble_3d_points(axis, face_coord, uq, vq)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wq


def _curved_cap_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    domain: SmoothDomain3D,
    ng: int,
    *,
    depth: int = 0,
    max_depth: int = 4,
    root_max: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on the curved surface cap ``partial Omega cap K``.

    Normals returned are the outward unit normals ``n_Omega`` of ``Omega``.
    When called recursively on subdivided octants, ``root_max`` enforces
    half-open ownership ``[lo, hi)`` on internal split planes so a surface
    coincident with a subdivision plane is never double-counted.
    """
    r_max = box_max if root_max is None else root_max
    # Sample on 4x4x4 grid inside box to check sign change and choose height axis
    g1 = [np.linspace(box_min[d], box_max[d], 4) for d in range(3)]
    gx, gy, gz = np.meshgrid(g1[0], g1[1], g1[2], indexing="ij")
    sample_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals = domain.phi(sample_pts)
    grads = domain.grad_phi(sample_pts)
    gnorm = np.linalg.norm(grads, axis=1)
    g_peak = float(np.max(gnorm))
    v_peak = float(np.max(np.abs(vals)))
    step = 0.5 * float(np.linalg.norm(box_max - box_min)) / 3.0
    margin = 1.6 * g_peak * step + 1e-14 * max(v_peak, g_peak * step)

    if np.all(vals > margin) or np.all(vals < -margin):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    # Pick axis along which d(phi)/d(x_k) is strictly monotonic and largest
    best_axis = -1
    best_score = -1.0
    for ax in range(3):
        ga = grads[:, ax]
        if g_peak > 0.0 and (np.all(ga > 0.0) or np.all(ga < 0.0)):
            score = float(np.min(np.abs(ga))) / g_peak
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
                        depth=depth + 1,
                        max_depth=max_depth,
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

    # Base domain where a root w in [w0, w1] exists:
    # if inc: phi(u, v, w0) <= 0 AND phi(u, v, w1) >= 0
    # if not inc: phi(u, v, w0) >= 0 AND phi(u, v, w1) <= 0
    sgn_lo = -1.0 if inc else 1.0
    sgn_hi = 1.0 if inc else -1.0
    # Half-open upper face exclusion when w1 is an interior split plane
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

    uq, vq, wq = _quad_2d_implicit_domain(
        [(psi_lo, grad_lo), (psi_hi, grad_hi)], u0, u1, v0, v1, ng=ng
    )
    if len(wq) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

    # Solve phi(u, v, w) = 0 along best_axis for all base quadrature points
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
    nrm = g_surf / np.maximum(g_mag[:, None], 1e-300)
    surf_w = wq * (g_mag / np.maximum(np.abs(g_surf[:, best_axis]), 1e-300))
    return pts, nrm, surf_w


def _cut_cell_volume_quadrature(
    box_min: np.ndarray,
    box_max: np.ndarray,
    domain: SmoothDomain3D,
    *,
    region_sign: float = -1.0,
    ng: int = 8,
    depth: int = 0,
    max_depth: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """High-order 3D volume quadrature on ``K cap {region_sign * phi >= 0}``.

    ``region_sign = -1.0`` integrates the interior ``K_in = K cap Omega``.
    ``region_sign = +1.0`` integrates the exterior ``K_ext = K \\ Omega``.
    """
    g1 = [np.linspace(box_min[d], box_max[d], 4) for d in range(3)]
    gx, gy, gz = np.meshgrid(g1[0], g1[1], g1[2], indexing="ij")
    sample_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    vals = region_sign * domain.phi(sample_pts)
    grads = region_sign * domain.grad_phi(sample_pts)
    gnorm = np.linalg.norm(grads, axis=1)
    step = 0.5 * float(np.linalg.norm(box_max - box_min)) / 3.0
    margin = 1.6 * float(np.max(gnorm)) * step + 1e-14

    t, w = leggauss(ng)
    if np.all(vals < -margin):
        return np.empty((0, 3)), np.empty(0)
    if np.all(vals > margin):
        xs = [
            0.5 * (box_max[d] - box_min[d]) * t + 0.5 * (box_min[d] + box_max[d])
            for d in range(3)
        ]
        ws = [0.5 * (box_max[d] - box_min[d]) * w for d in range(3)]
        x3, y3, z3 = np.meshgrid(xs[0], xs[1], xs[2], indexing="ij")
        w3 = (
            ws[0][:, None, None] * ws[1][None, :, None] * ws[2][None, None, :]
        ).ravel()
        return np.stack([x3.ravel(), y3.ravel(), z3.ravel()], axis=1), w3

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
        p_all, w_all = [], []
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
                    pq, wq = _cut_cell_volume_quadrature(
                        lo,
                        hi,
                        domain,
                        region_sign=region_sign,
                        ng=ng,
                        depth=depth + 1,
                        max_depth=max_depth,
                    )
                    if len(wq) > 0:
                        p_all.append(pq)
                        w_all.append(wq)
        if not w_all:
            return np.empty((0, 3)), np.empty(0)
        return np.vstack(p_all), np.concatenate(w_all)

    if best_axis < 0:
        best_axis = int(np.argmax(np.mean(np.abs(grads), axis=0)))

    inc = float(np.mean(grads[:, best_axis])) > 0.0
    other = [d for d in range(3) if d != best_axis]
    w0, w1 = float(box_min[best_axis]), float(box_max[best_axis])
    u0, u1 = float(box_min[other[0]]), float(box_max[other[0]])
    v0, v1 = float(box_min[other[1]]), float(box_max[other[1]])

    # Partition base [u0,u1]x[v0,v1] into:
    # (a) full columns where region_sign * phi >= 0 at BOTH w0 and w1, and
    # (b) cut columns where region_sign * phi changes sign between w0 and w1.
    # For inc=True: full means psi(w0) >= 0; cut means psi(w0) <= 0 and psi(w1) >= 0.
    # For inc=False: full means psi(w1) >= 0;
    # cut means psi(w0) >= 0 and psi(w1) <= 0.
    def _psi_at(w_c: float, sgn: float):
        return (
            lambda u, v, wc=w_c, sg=sgn: (
                sg
                * region_sign
                * domain.phi(_assemble_3d_points(best_axis, wc, u, v))
            ),
            lambda u, v, wc=w_c, sg=sgn: (
                sg
                * region_sign
                * domain.grad_phi(_assemble_3d_points(best_axis, wc, u, v))[
                    :, other[0]
                ],
                sg
                * region_sign
                * domain.grad_phi(_assemble_3d_points(best_axis, wc, u, v))[
                    :, other[1]
                ],
            ),
        )

    p_parts, w_parts = [], []
    # (a) Full columns
    full_cond = [_psi_at(w0, 1.0)] if inc else [_psi_at(w1, 1.0)]
    uf, vf, wf = _quad_2d_implicit_domain(full_cond, u0, u1, v0, v1, ng=ng)
    if len(wf) > 0:
        wg_1d = 0.5 * (w1 - w0) * t + 0.5 * (w0 + w1)
        ww_1d = 0.5 * (w1 - w0) * w
        u_exp = np.repeat(uf, ng)
        v_exp = np.repeat(vf, ng)
        w_exp = np.tile(wg_1d, len(uf))
        wt_exp = (wf[:, None] * ww_1d[None, :]).ravel()
        p_parts.append(_assemble_3d_points(best_axis, w_exp, u_exp, v_exp))
        w_parts.append(wt_exp)

    # (b) Cut columns
    cut_cond = (
        [_psi_at(w0, -1.0), _psi_at(w1, 1.0)]
        if inc
        else [_psi_at(w0, 1.0), _psi_at(w1, -1.0)]
    )
    uc, vc, wc = _quad_2d_implicit_domain(cut_cond, u0, u1, v0, v1, ng=ng)
    if len(wc) > 0:
        w_root = _solve_1d_root_vec(
            lambda ww: domain.phi(_assemble_3d_points(best_axis, ww, uc, vc)),
            lambda ww: domain.grad_phi(_assemble_3d_points(best_axis, ww, uc, vc))[
                :, best_axis
            ],
            np.full(len(uc), w0),
            np.full(len(uc), w1),
        )
        lo_c = w_root if inc else np.full(len(uc), w0)
        hi_c = np.full(len(uc), w1) if inc else w_root
        w_grid = (
            0.5 * (hi_c - lo_c)[:, None] * t[None, :] + 0.5 * (lo_c + hi_c)[:, None]
        )
        wt_grid = (0.5 * (hi_c - lo_c) * wc)[:, None] * w[None, :]
        u_exp = np.repeat(uc, ng)
        v_exp = np.repeat(vc, ng)
        p_parts.append(_assemble_3d_points(best_axis, w_grid.ravel(), u_exp, v_exp))
        w_parts.append(wt_grid.ravel())

    if not w_parts:
        return np.empty((0, 3)), np.empty(0)
    return np.vstack(p_parts), np.concatenate(w_parts)


@dataclass(frozen=True)
class CutCellBoundaryQuadrature:
    """High-order surface quadrature for a cut box ``K``."""

    #: Center ``(3,)`` of box ``K``.
    box_center: np.ndarray
    #: Side length ``h`` of box ``K``.
    box_width: float
    #: Interior volume fraction ``theta = |K cap Omega| / |K|``.
    volume_fraction: float
    #: Centroid ``(3,)`` of ``K_in = K cap Omega``.
    interior_centroid: np.ndarray
    #: Centroid ``(3,)`` of ``K_ext = K \ Omega``.
    exterior_centroid: np.ndarray
    #: Mean outward unit normal ``n_Omega`` on the curved cap.
    mean_normal: np.ndarray
    #: Quadrature points ``(n_ef, 3)`` on flat exterior faces.
    ext_face_points: np.ndarray
    #: Outward box normals ``(n_ef, 3)`` on exterior faces.
    ext_face_normals: np.ndarray
    #: Quadrature weights ``(n_ef,)`` on exterior faces.
    ext_face_weights: np.ndarray
    #: Quadrature points ``(n_if, 3)`` on flat interior faces.
    in_face_points: np.ndarray
    #: Outward box normals ``(n_if, 3)`` on interior faces.
    in_face_normals: np.ndarray
    #: Quadrature weights ``(n_if,)`` on interior faces.
    in_face_weights: np.ndarray
    #: Quadrature points ``(n_c, 3)`` on curved cap ``partial Omega cap K``.
    cap_points: np.ndarray
    #: Outward domain normals ``n_Omega`` of shape ``(n_c, 3)``.
    cap_normals: np.ndarray
    #: Surface quadrature weights ``(n_c,)`` on the curved cap.
    cap_weights: np.ndarray


def build_cutcell_boundary_quadrature(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    *,
    quad_order: int = 8,
) -> CutCellBoundaryQuadrature:
    """Build high-order surface quadrature for ``partial K_ext`` and ``K_in``.

    Args:
        box_center: Center coordinates ``(3,)`` of box ``K``.
        box_width: Side length ``h`` of box ``K``.
        domain: Smooth 3D domain ``Omega``.
        quad_order: 1D Gauss-Legendre order per smooth subpanel.

    Returns:
        A :class:`CutCellBoundaryQuadrature` containing clipped flat faces,
        curved surface cap, exact volume fraction, and centroids.
    """
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h

    ef_p, ef_n, ef_w = [], [], []
    if_p, if_n, if_w = [], [], []
    for axis in range(3):
        for side in (-1, 1):
            pe, ne, we = _face_quadrature(
                box_min, box_max, axis, side, domain, +1.0, quad_order
            )
            if len(we) > 0:
                ef_p.append(pe)
                ef_n.append(ne)
                ef_w.append(we)
            pi, ni, wi = _face_quadrature(
                box_min, box_max, axis, side, domain, -1.0, quad_order
            )
            if len(wi) > 0:
                if_p.append(pi)
                if_n.append(ni)
                if_w.append(wi)

    cap_p, cap_n, cap_w = _curved_cap_quadrature(
        box_min, box_max, domain, quad_order
    )

    ext_pts = np.vstack(ef_p) if ef_p else np.empty((0, 3))
    ext_nrm = np.vstack(ef_n) if ef_n else np.empty((0, 3))
    ext_wts = np.concatenate(ef_w) if ef_w else np.empty(0)
    in_pts = np.vstack(if_p) if if_p else np.empty((0, 3))
    in_nrm = np.vstack(if_n) if if_n else np.empty((0, 3))
    in_wts = np.concatenate(if_w) if if_w else np.empty(0)

    # Exact volume and centroid via divergence theorem on partial K_in:
    # V = (1/3) int (y - c).n dS
    # V * (centroid - c)_d = (1/2) int (y_d - c_d)^2 n_d dS
    # (uses only the surface quadrature already computed -- O(0) extra cost!)
    if len(in_wts) > 0 or len(cap_w) > 0:
        b_pts = (
            np.vstack([in_pts, cap_p])
            if (len(in_wts) > 0 and len(cap_w) > 0)
            else (in_pts if len(in_wts) > 0 else cap_p)
        )
        b_nrm = (
            np.vstack([in_nrm, cap_n])
            if (len(in_wts) > 0 and len(cap_w) > 0)
            else (in_nrm if len(in_wts) > 0 else cap_n)
        )
        b_wts = (
            np.concatenate([in_wts, cap_w])
            if (len(in_wts) > 0 and len(cap_w) > 0)
            else (in_wts if len(in_wts) > 0 else cap_w)
        )
        rel = b_pts - center[None, :]
        vol_in = float(np.sum(b_wts * np.sum(rel * b_nrm, axis=1)) / 3.0)
        vol_in = max(0.0, min(vol_in, h**3))
        if vol_in > 1e-18 * (h**3):
            mom_in = 0.5 * np.sum(b_wts[:, None] * (rel * rel) * b_nrm, axis=0)
            in_centroid = center + mom_in / vol_in
        else:
            in_centroid = (
                np.average(cap_p, axis=0, weights=cap_w)
                if len(cap_w) > 0
                else center.copy()
            )
    else:
        vol_in = 0.0
        in_centroid = center.copy()

    box_vol = h**3
    theta = float(np.clip(vol_in / box_vol, 0.0, 1.0))
    vol_ext = max(0.0, box_vol - vol_in)
    if vol_ext > 1e-18 * box_vol:
        # Exact complementary centroid:
        # box_vol * center = vol_in * c_in + vol_ext * c_ext
        ext_centroid = (box_vol * center - vol_in * in_centroid) / vol_ext
    else:
        ext_centroid = (
            np.average(cap_p, axis=0, weights=cap_w)
            if len(cap_w) > 0
            else center.copy()
        )

    if len(cap_w) > 0:
        mn = np.sum(cap_w[:, None] * cap_n, axis=0)
        mn_norm = float(np.linalg.norm(mn))
        mean_nrm = mn / mn_norm if mn_norm > 1e-30 else np.array([1.0, 0.0, 0.0])
    else:
        mean_nrm = domain.outward_normal(center[None, :])[0]

    return CutCellBoundaryQuadrature(
        box_center=center.copy(),
        box_width=h,
        volume_fraction=theta,
        interior_centroid=in_centroid,
        exterior_centroid=ext_centroid,
        mean_normal=mean_nrm,
        ext_face_points=ext_pts,
        ext_face_normals=ext_nrm,
        ext_face_weights=ext_wts,
        in_face_points=in_pts,
        in_face_normals=in_nrm,
        in_face_weights=in_wts,
        cap_points=cap_p,
        cap_normals=cap_n,
        cap_weights=cap_w,
    )


# }}}


# {{{ Step 3: Green's kernels, exterior-cap subtraction, Route 1/2/Dual-Switch, DMK


def _eval_green_and_normal_deriv(
    target: np.ndarray,
    src_pts: np.ndarray,
    src_nrm: np.ndarray,
    kernel: str,
    k_or_kappa: float,
    *,
    dmk_sigma: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``G(x - y)``, ``dG/dn_y``, ``dG_lap/dn_y``, and ``dG_reg/dn_y``.

    Uses the PDE fundamental-solution convention ``L_y G(x - y) = delta(x - y)``:

    - Laplace: ``G(r) = -1 / (4 pi r)``
    - Yukawa: ``G(r) = -exp(-kappa r) / (4 pi r)``
    - Helmholtz: ``G(r) = -exp(i k r) / (4 pi r)``
    - Windowed-DMK short-range (when ``dmk_sigma`` is given for Laplace):
      ``G_short(r) = -erfc(r / sigma) / (4 pi r)``
    """
    diff = target[None, :] - src_pts
    r2 = np.sum(diff * diff, axis=1)
    r = np.sqrt(np.maximum(r2, 1e-300))
    # dr/dy = -(x - y)/r, so (dr/dn_y) = -dot(x - y, n_y) / r
    dot_dn = np.sum(diff * src_nrm, axis=1)
    inv_4pi = 1.0 / (4.0 * math.pi)
    dg_lap_dn = -inv_4pi * dot_dn / (r * r2)

    if dmk_sigma is not None:
        sig = float(dmk_sigma)
        u = r / sig
        erfc_u = erfc(u)
        exp_u2 = np.exp(-(u * u))
        g_val = -inv_4pi * erfc_u / r
        # dG_short/dr = (1/(4pi)) * [erfc(r/sig)/r^2
        #   + (2/(sqrt(pi)*sig*r)) exp(-(r/sig)^2)]
        # dG_short/dn_y = (dG_short/dr) * (-dot(x-y, n_y)/r)
        dg_dr = inv_4pi * (
            erfc_u / r2 + (2.0 / (math.sqrt(math.pi) * sig * r)) * exp_u2
        )
        dg_dn = dg_dr * (-dot_dn / r)
        dg_reg_dn = dg_dn - dg_lap_dn
        return g_val, dg_dn, dg_lap_dn, dg_reg_dn

    kern = kernel.lower()
    param = float(k_or_kappa)
    if kern == "laplace" or param == 0.0:
        g_val = -inv_4pi / r
        if kern == "helmholtz":
            g_val = g_val.astype(np.complex128)
            dg_c = dg_lap_dn.astype(np.complex128)
            return g_val, dg_c, dg_lap_dn, np.zeros_like(dg_c)
        return g_val, dg_lap_dn, dg_lap_dn, np.zeros_like(dg_lap_dn)

    if kern == "yukawa":
        kap = param
        kr = kap * r
        ekr = np.exp(-kr)
        g_val = -inv_4pi * ekr / r
        dg_dn = -inv_4pi * ekr * (1.0 + kr) * dot_dn / (r * r2)
        # Cancellation-free regular part: (exp(-kr)*(1+kr) - 1) / r^2
        small = kr < 1e-3
        kr_s = np.where(small, kr, 1.0)
        # (exp(-z)*(1+z) - 1) / z^2 = -1/2 + z/3 - z^2/8 + z^3/30
        reg_ratio_small = -(0.5 - kr_s / 3.0 + (kr_s**2) / 8.0 - (kr_s**3) / 30.0)
        reg_factor = np.where(
            small,
            reg_ratio_small * (kap * kap),
            (ekr * (1.0 + kr) - 1.0) / r2,
        )
        dg_reg_dn = -inv_4pi * reg_factor * (dot_dn / r)
        return g_val, dg_dn, dg_lap_dn, dg_reg_dn

    # Helmholtz (complex128)
    k = param
    kr = k * r
    eikr = np.exp(1j * kr)
    g_val = -inv_4pi * eikr / r
    dg_dn = -inv_4pi * eikr * (1.0 - 1j * kr) * dot_dn / (r * r2)
    small = kr < 1e-3
    kr_s = np.where(small, kr, 1.0)
    # (exp(i z)*(1 - i z) - 1) / z^2 = +1/2 + i z/3 - z^2/8 - i z^3/30
    reg_ratio_small = 0.5 + 1j * kr_s / 3.0 - (kr_s**2) / 8.0 - 1j * (kr_s**3) / 30.0
    reg_factor = np.where(
        small,
        reg_ratio_small * (k * k),
        (eikr * (1.0 - 1j * kr) - 1.0) / r2,
    )
    dg_reg_dn = -inv_4pi * reg_factor * (dot_dn / r)
    return g_val, dg_dn, dg_lap_dn, dg_reg_dn


def _dmk_gaussian_divergence_flux(
    target: np.ndarray,
    surf_pts: np.ndarray,
    surf_nrm: np.ndarray,
    particular_sol: ParticularSolution,
    sigma: float,
    box_min_z: float,
    box_max_z: float,
) -> np.ndarray:
    """Evaluate exact surface flux ``F_3(y) * n_{y,3}`` for the DMK Gaussian tail.

    Since ``Delta G_short = delta - Phi_sigma`` with
    ``Phi_sigma(r) = exp(-r^2/sigma^2) / (pi^(3/2) sigma^3)``, Green's second
    identity on ``D`` produces the smooth volume term
    ``int_D Phi_sigma(x-y) u_p(y) dy = int_{partial D} F_3(y) n_{y,3} dS_y``,
    where ``partial_{y_3} F_3(y) = Phi_sigma(x - y) u_p(y)`` is computed in
    exact closed form along ``z = y_3 - x_3`` with zero cancellation.
    """
    if particular_sol.monomial_coeffs is None:
        raise ValueError(
            "DMK short-range mode requires monomial particular solution"
        )
    # Convert particular solution to x-centered physical coordinates
    c_u = particular_sol.monomial_coeffs
    q_u = max(c_u.shape) - 1
    # Evaluate u_p(y_1, y_2, x_3 + z) as a 1D polynomial in z at each (y_1, y_2)
    # using Chebyshev nodes along z in [-h, h] or exact monomial expansion in z!
    # Since u_p is already a polynomial of degree <= q_u in y_3, expanding around
    # x_3 in physical z = y_3 - x_3 is exact via Taylor/Chebyshev along z!
    nz = q_u + 1
    # Shift u_p along z to x_3 using exact Vandermonde on [-1, 1] scaled by 1.0
    k_idx = np.arange(nz, dtype=np.float64)
    z_nodes = np.cos(np.pi * (2.0 * k_idx + 1.0) / (2.0 * nz))
    inv_vz = np.linalg.inv(np.vander(z_nodes, N=nz, increasing=True))

    n_pts = len(surf_pts)
    # Evaluate u_p(y_1, y_2, x_3 + z_k) for all k in 0..nz-1
    xy = surf_pts[:, :2]
    eval_pts = np.empty((n_pts * nz, 3), dtype=np.float64)
    eval_pts[:, 0] = np.repeat(xy[:, 0], nz)
    eval_pts[:, 1] = np.repeat(xy[:, 1], nz)
    eval_pts[:, 2] = target[2] + np.tile(z_nodes, n_pts)
    u_samples, _ = particular_sol.eval_value_and_grad(eval_pts)
    # poly_z[p, m] = coeff of (y_3 - x_3)^m in u_p(y_1, y_2, y_3)
    poly_z = u_samples.reshape(n_pts, nz) @ inv_vz.T

    z = surf_pts[:, 2] - target[2]
    sig = float(sigma)
    sig2 = sig * sig
    u = z / sig
    exp_z = np.exp(-(u * u))

    # Choose cancellation-free integration constant branch based on target[2]
    j_vals = np.zeros((n_pts, nz), dtype=np.float64)
    if target[2] <= box_min_z:
        # z >= 0 on box: J_m^+(z) = -int_z^inf t^m exp(-t^2/sig^2) dt
        j_vals[:, 0] = -0.5 * math.sqrt(math.pi) * sig * erfc(u)
        if nz > 1:
            j_vals[:, 1] = -0.5 * sig2 * exp_z
        for m in range(2, nz):
            j_vals[:, m] = (
                -0.5 * sig2 * (z ** (m - 1)) * exp_z
                + 0.5 * float(m - 1) * sig2 * j_vals[:, m - 2]
            )
    elif target[2] >= box_max_z:
        # z <= 0 on box: J_m^-(z) = int_{-inf}^z t^m exp(-t^2/sig^2) dt
        # = (-1)^{m+1} J_m^+(-z)
        up = -u
        zp = -z
        jp0 = -0.5 * math.sqrt(math.pi) * sig * erfc(up)
        j_vals[:, 0] = -jp0
        if nz > 1:
            jp1 = -0.5 * sig2 * exp_z
            j_vals[:, 1] = jp1
        jp_prev2 = jp0
        jp_prev1 = -0.5 * sig2 * exp_z if nz > 1 else np.zeros_like(z)
        for m in range(2, nz):
            jp_cur = (
                -0.5 * sig2 * (zp ** (m - 1)) * exp_z
                + 0.5 * float(m - 1) * sig2 * jp_prev2
            )
            j_vals[:, m] = ((-1.0) ** (m + 1)) * jp_cur
            jp_prev2, jp_prev1 = jp_prev1, jp_cur
    else:
        # Target z lies within box z-slab: J_m(z) = int_0^z t^m exp(-t^2/sig^2) dt
        from scipy.special import erf

        j_vals[:, 0] = 0.5 * math.sqrt(math.pi) * sig * erf(u)
        if nz > 1:
            j_vals[:, 1] = 0.5 * sig2 * (1.0 - exp_z)
        for m in range(2, nz):
            j_vals[:, m] = (
                -0.5 * sig2 * (z ** (m - 1)) * exp_z
                + 0.5 * float(m - 1) * sig2 * j_vals[:, m - 2]
            )

    rho2 = (surf_pts[:, 0] - target[0]) ** 2 + (surf_pts[:, 1] - target[1]) ** 2
    prefac = np.exp(-rho2 / sig2) / (math.pi**1.5 * sig**3)
    f3 = prefac * np.sum(poly_z * j_vals, axis=1)
    return f3 * surf_nrm[:, 2]


def _adaptive_face_quadrature_near_target(
    target: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    domain: SmoothDomain3D,
    region_sign: float,
    ng: int,
    near_tol: float,
    *,
    u_bounds: tuple[float, float] | None = None,
    v_bounds: tuple[float, float] | None = None,
    depth: int = 0,
    max_depth: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Targeted 2D quadtree refinement on a clipped flat face near ``target``."""
    other = [d for d in range(3) if d != axis]
    face_coord = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = (
        (float(box_min[other[0]]), float(box_max[other[0]]))
        if u_bounds is None
        else u_bounds
    )
    v0, v1 = (
        (float(box_min[other[1]]), float(box_max[other[1]]))
        if v_bounds is None
        else v_bounds
    )

    # Minimum distance from target to this 2D sub-rectangle in 3D
    du = max(u0 - target[other[0]], 0.0, target[other[0]] - u1)
    dv = max(v0 - target[other[1]], 0.0, target[other[1]] - v1)
    dw = abs(target[axis] - face_coord)
    dist = math.sqrt(du * du + dv * dv + dw * dw)
    diam = math.hypot(u1 - u0, v1 - v0)

    if dist >= near_tol * diam or depth >= max_depth or diam < 1e-9:
        ng_eff = ng if depth <= 3 else max(ng - 2, 6)
        return _face_quadrature(
            box_min,
            box_max,
            axis,
            side,
            domain,
            region_sign,
            ng_eff,
            u_bounds=(u0, u1),
            v_bounds=(v0, v1),
        )

    # Quick empty / strictly-interior check before subdividing
    su = np.linspace(u0, u1, 3)
    sv = np.linspace(v0, v1, 3)
    uu, vv = np.meshgrid(su, sv, indexing="ij")
    pts_c = _assemble_3d_points(axis, face_coord, uu.ravel(), vv.ravel())
    vals_c = region_sign * domain.phi(pts_c)
    g_c = region_sign * domain.grad_phi(pts_c)
    g_peak = float(np.max(np.linalg.norm(g_c, axis=1)))
    v_peak = float(np.max(np.abs(vals_c)))
    margin = 1.6 * g_peak * (0.5 * diam) + 1e-14 * max(v_peak, g_peak * diam)
    if np.all(vals_c < -margin):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    if np.all(vals_c > margin):
        return _adaptive_plain_face_quadrature(
            target,
            box_min,
            box_max,
            axis,
            side,
            ng,
            near_tol,
            u_bounds=(u0, u1),
            v_bounds=(v0, v1),
            depth=depth,
            max_depth=max_depth,
        )

    um = 0.5 * (u0 + u1)
    vm = 0.5 * (v0 + v1)
    p_all, n_all, w_all = [], [], []
    for ua, ub in ((u0, um), (um, u1)):
        for va, vb in ((v0, vm), (vm, v1)):
            pq, nq, wq = _adaptive_face_quadrature_near_target(
                target,
                box_min,
                box_max,
                axis,
                side,
                domain,
                region_sign,
                ng,
                near_tol,
                u_bounds=(ua, ub),
                v_bounds=(va, vb),
                depth=depth + 1,
                max_depth=max_depth,
            )
            if len(wq) > 0:
                p_all.append(pq)
                n_all.append(nq)
                w_all.append(wq)
    if not w_all:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    return np.vstack(p_all), np.vstack(n_all), np.concatenate(w_all)


def _adaptive_cap_quadrature_near_target(
    target: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    domain: SmoothDomain3D,
    ng: int,
    near_tol: float,
    *,
    depth: int = 0,
    max_depth: int = 20,
    root_max: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Targeted octree refinement of the curved cap ``partial Omega cap K``."""
    r_max = box_max if root_max is None else root_max
    # Distance from target to 3D subbox
    d_vec = np.maximum(np.maximum(box_min - target, 0.0), target - box_max)
    dist = float(np.linalg.norm(d_vec))
    diam = float(np.linalg.norm(box_max - box_min))

    if dist >= near_tol * diam or depth >= max_depth or diam < 1e-9:
        ng_eff = ng if depth <= 3 else max(ng - 2, 6)
        return _curved_cap_quadrature(
            box_min, box_max, domain, ng_eff, root_max=r_max
        )

    # Check if surface actually intersects this subbox
    c_mid = 0.5 * (box_min + box_max)
    v_mid = float(domain.phi(c_mid[None, :])[0])
    g_mid = float(np.linalg.norm(domain.grad_phi(c_mid[None, :])[0]))
    if abs(v_mid) > 1.5 * g_mid * diam + 1e-12:
        # Confirm on corners
        corners = np.array(
            [
                [
                    box_min[0] if (m & 1) == 0 else box_max[0],
                    box_min[1] if (m & 2) == 0 else box_max[1],
                    box_min[2] if (m & 4) == 0 else box_max[2],
                ]
                for m in range(8)
            ],
            dtype=np.float64,
        )
        vc = domain.phi(corners)
        if np.all(vc > 0.0) or np.all(vc < 0.0):
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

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
                pq, nq, wq = _adaptive_cap_quadrature_near_target(
                    target,
                    lo,
                    hi,
                    domain,
                    ng,
                    near_tol,
                    depth=depth + 1,
                    max_depth=max_depth,
                    root_max=r_max,
                )
                if len(wq) > 0:
                    p_all.append(pq)
                    n_all.append(nq)
                    w_all.append(wq)
    if not w_all:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    return np.vstack(p_all), np.vstack(n_all), np.concatenate(w_all)


@dataclass(frozen=True)
class CurvedCapLayerData:
    """Boundary layer data on ``partial Omega cap K`` for BIE RHS fusion.

    The curved-cap contribution to the exterior-cap subtraction equals
    ``S[du_p_dn] - D[u_p]`` over ``partial Omega cap K`` with outward normal
    ``n_Omega``, so it fuses directly into standard single/double-layer BIE
    representations on ``partial Omega``.
    """

    #: Surface quadrature nodes ``(n, 3)`` on ``partial Omega cap K``.
    points: np.ndarray
    #: Outward domain unit normals ``(n, 3)``.
    normals: np.ndarray
    #: Surface quadrature weights ``(n,)``.
    weights: np.ndarray
    #: Particular solution values ``u_p(y)`` of shape ``(n,)``.
    u_p: np.ndarray
    #: Outward normal derivative ``partial_{n_Omega} u_p(y)`` of shape ``(n,)``.
    du_p_dn: np.ndarray


@dataclass(frozen=True)
class ExteriorCapResult:
    """Output of :func:`exterior_cap_green_correction`."""

    #: Total exterior-cap subtraction ``-int_{K_ext} G f_tilde dy``.
    total_correction: np.ndarray
    #: Contribution from flat exterior faces ``partial K cap Omega^c``.
    flat_face_contribution: np.ndarray
    #: Contribution from curved surface cap ``partial Omega cap K``.
    curved_cap_contribution: np.ndarray
    #: Standard ``(S, D)`` boundary layer data for BIE RHS fusion.
    cap_layer_data: CurvedCapLayerData
    #: Number of targets skipped due to 1-collar localization in DMK mode.
    n_skipped_collar: int = 0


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
    target_inside_region: bool,
    subtract_constant: bool = True,
    dmk_sigma: float | None = None,
    box_min_z: float = -1.0,
    box_max_z: float = 1.0,
) -> tuple[complex | float, complex | float]:
    """Evaluate ``int_{partial D} (G du_p/dn - dG/dn u_p) dS`` split into face + cap.

    ``face_nrm`` and ``cap_nrm`` must both point OUTWARD from the closed region
    ``D``. Uses exact Laplace constant-density subtraction when
    ``subtract_constant`` is enabled to remove near-singular double-layer
    amplification.
    """
    is_complex = kernel.lower() == "helmholtz"
    zero = 0.0j if is_complex else 0.0
    u_tgt = (
        float(particular_sol.eval_value_and_grad(target[None, :])[0][0])
        if subtract_constant and dmk_sigma is None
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
            target, pts, nrm, kernel, k_or_kappa, dmk_sigma=dmk_sigma
        )
        if subtract_constant and dmk_sigma is None:
            integrand = g_val * du_dn - dg_lap_dn * (u_p - u_tgt) - dg_reg_dn * u_p
        else:
            integrand = g_val * du_dn - dg_dn * u_p
        val = np.sum(wts * integrand)
        if dmk_sigma is not None:
            flux = _dmk_gaussian_divergence_flux(
                target, pts, nrm, particular_sol, dmk_sigma, box_min_z, box_max_z
            )
            # int_D G_short f dy = int_{dD} (G_short du/dn - dG_short/dn u) dS
            #                      - int_D Phi_sigma u dy
            val = val - np.sum(wts * flux)
        return complex(val) if is_complex else float(val)

    val_face = _eval_part(face_pts, face_nrm, face_wts)
    val_cap = _eval_part(cap_pts, cap_nrm, cap_wts)

    # Restore exact Gauss-identity constant for target_inside_region:
    # int_{dD} dG_lap/dn dS = 1 if target in D else 0, so subtracting u_tgt from
    # (-dG_lap/dn * u_p) omitted (-u_tgt * 1_{target in D}).
    if subtract_constant and dmk_sigma is None and target_inside_region:
        val_cap = val_cap - u_tgt
    return val_face, val_cap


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
    dmk_sigma: float | None = None,
    quad_order: int = 8,
    near_tol: float = 0.75,
) -> ExteriorCapResult:
    """Compute exact exterior-cap Green subtraction ``-int_{K_ext} G f_tilde dy``.

    Splits ``partial K_ext`` into flat exterior box faces
    ``partial K cap Omega^c`` and curved surface cap ``partial Omega cap K``,
    returning both contributions and the curved-cap ``(S, D)`` layer data
    ``(u_p, du_p/dn)`` suitable for direct BIE RHS fusion.

    When ``dmk_sigma`` is set (Laplace windowed-DMK short-range mode with
    ``G_short(r) = -erfc(r / sigma) / (4 pi r)``), targets farther than
    ``6.2 * dmk_sigma`` from ``K`` are skipped automatically (strict 1-collar
    localization for ``sigma <= h / 6``).

    Args:
        targets: Target coordinates ``(n_targets, 3)`` in ``Omega`` (outside
            ``K_ext``).
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        particular_sol: Exact particular solution satisfying
            ``L u_p = f_tilde`` on ``K``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        dmk_sigma: Optional Gaussian splitting scale ``sigma`` for windowed-DMK
            short-range mode (Laplace only).
        quad_order: 1D Gauss-Legendre order per smooth subpanel.
        near_tol: Trigger ratio ``dist / diam`` for targeted near-wall
            refinement.

    Returns:
        An :class:`ExteriorCapResult` with total correction, flat-face and
        curved-cap splits, and BIE-fusable :class:`CurvedCapLayerData`.
    """
    kern = kernel.lower()
    if dmk_sigma is not None and kern != "laplace":
        raise ValueError("windowed-DMK short-range mode currently supports laplace")
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h
    bquad = (
        boundary_quad
        if boundary_quad is not None
        else build_cutcell_boundary_quadrature(
            center, h, domain, quad_order=quad_order
        )
    )

    # Precompute BIE-fusable (S, D) layer data on the base curved cap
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
    skipped = 0
    box_diam = math.sqrt(3.0) * h
    collar_cut = 6.2 * float(dmk_sigma) if dmk_sigma is not None else float("inf")

    for i, x_tgt in enumerate(tgts):
        d_box = float(
            np.linalg.norm(
                np.maximum(np.maximum(box_min - x_tgt, 0.0), x_tgt - box_max)
            )
        )
        if d_box > collar_cut:
            skipped += 1
            continue

        if d_box >= near_tol * box_diam and (
            dmk_sigma is None or box_diam <= 2.5 * float(dmk_sigma)
        ):
            # Far from K: reuse cached base quadrature directly
            vf, vc = _eval_closed_surface_green(
                x_tgt,
                bquad.ext_face_points,
                bquad.ext_face_normals,
                bquad.ext_face_weights,
                bquad.cap_points,
                -bquad.cap_normals,  # outward from K_ext = -n_Omega
                bquad.cap_weights,
                particular_sol,
                kern,
                k_or_kappa,
                target_inside_region=False,
                subtract_constant=False,
                dmk_sigma=dmk_sigma,
                box_min_z=float(box_min[2]),
                box_max_z=float(box_max[2]),
            )
        else:
            # Near K: targeted 2D refinement on faces & curved cap around x_tgt
            fp_list, fn_list, fw_list = [], [], []
            for axis in range(3):
                for side in (-1, 1):
                    pf, nf, wf = _adaptive_face_quadrature_near_target(
                        x_tgt,
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        +1.0,
                        quad_order,
                        near_tol,
                    )
                    if len(wf) > 0:
                        fp_list.append(pf)
                        fn_list.append(nf)
                        fw_list.append(wf)
            f_pts = np.vstack(fp_list) if fp_list else np.empty((0, 3))
            f_nrm = np.vstack(fn_list) if fn_list else np.empty((0, 3))
            f_wts = np.concatenate(fw_list) if fw_list else np.empty(0)
            c_pts, c_nrm, c_wts = _adaptive_cap_quadrature_near_target(
                x_tgt, box_min, box_max, domain, quad_order, near_tol
            )
            vf, vc = _eval_closed_surface_green(
                x_tgt,
                f_pts,
                f_nrm,
                f_wts,
                c_pts,
                -c_nrm,
                c_wts,
                particular_sol,
                kern,
                k_or_kappa,
                target_inside_region=False,
                subtract_constant=False,
                dmk_sigma=dmk_sigma,
                box_min_z=float(box_min[2]),
                box_max_z=float(box_max[2]),
            )

        # Minus sign: exterior-cap correction is -int_{K_ext} G f_tilde dy
        flat_out[i] = -vf
        cap_out[i] = -vc

    return ExteriorCapResult(
        total_correction=flat_out + cap_out,
        flat_face_contribution=flat_out,
        curved_cap_contribution=cap_out,
        cap_layer_data=layer_data,
        n_skipped_collar=skipped,
    )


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


def _point_in_box(pt: np.ndarray, box_min: np.ndarray, box_max: np.ndarray) -> bool:
    """Return True if ``pt`` lies inside ``[box_min, box_max]``."""
    return bool(np.all(pt >= box_min) and np.all(pt <= box_max))


def _adaptive_plain_face_quadrature(
    target: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
    axis: int,
    side: int,
    ng: int,
    near_tol: float,
    *,
    u_bounds: tuple[float, float] | None = None,
    v_bounds: tuple[float, float] | None = None,
    depth: int = 0,
    max_depth: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast targeted 2D quadtree quadrature on an unclipped rectangular face."""
    other = [d for d in range(3) if d != axis]
    face_coord = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = (
        (float(box_min[other[0]]), float(box_max[other[0]]))
        if u_bounds is None
        else u_bounds
    )
    v0, v1 = (
        (float(box_min[other[1]]), float(box_max[other[1]]))
        if v_bounds is None
        else v_bounds
    )
    du = max(u0 - target[other[0]], 0.0, target[other[0]] - u1)
    dv = max(v0 - target[other[1]], 0.0, target[other[1]] - v1)
    dw = abs(target[axis] - face_coord)
    dist = math.sqrt(du * du + dv * dv + dw * dw)
    diam = math.hypot(u1 - u0, v1 - v0)

    if dist >= near_tol * diam or depth >= max_depth or diam < 1e-9:
        ng_eff = ng if depth <= 3 else max(ng - 2, 6)
        t, w = leggauss(ng_eff)
        ug = 0.5 * (u1 - u0) * t + 0.5 * (u0 + u1)
        wu = 0.5 * (u1 - u0) * w
        vg = 0.5 * (v1 - v0) * t + 0.5 * (v0 + v1)
        wv = 0.5 * (v1 - v0) * w
        uu, vv = np.meshgrid(ug, vg, indexing="ij")
        pts = _assemble_3d_points(axis, face_coord, uu.ravel(), vv.ravel())
        nrm = np.zeros_like(pts)
        nrm[:, axis] = float(side)
        return pts, nrm, np.outer(wu, wv).ravel()

    um = 0.5 * (u0 + u1)
    vm = 0.5 * (v0 + v1)
    p_all, n_all, w_all = [], [], []
    for ua, ub in ((u0, um), (um, u1)):
        for va, vb in ((v0, vm), (vm, v1)):
            pq, nq, wq = _adaptive_plain_face_quadrature(
                target,
                box_min,
                box_max,
                axis,
                side,
                ng,
                near_tol,
                u_bounds=(ua, ub),
                v_bounds=(va, vb),
                depth=depth + 1,
                max_depth=max_depth,
            )
            p_all.append(pq)
            n_all.append(nq)
            w_all.append(wq)
    return np.vstack(p_all), np.vstack(n_all), np.concatenate(w_all)


def _full_box_green_potential(
    targets: np.ndarray,
    box_center: np.ndarray,
    box_width: float,
    particular_sol: ParticularSolution,
    kernel: str,
    k_or_kappa: float,
    *,
    quad_order: int = 8,
    near_tol: float = 0.75,
) -> np.ndarray:
    """Evaluate exact full-box volume potential ``int_K G(x-y) f_tilde(y) dy``."""
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    h = float(box_width)
    box_min = box_center - 0.5 * h
    box_max = box_center + 0.5 * h
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    out = np.zeros(len(tgts), dtype=dtype)

    # Precompute base 6-face Gauss-Legendre quadrature for far targets
    t, w = leggauss(quad_order)
    fp_list, fn_list, fw_list = [], [], []
    for axis in range(3):
        other = [d for d in range(3) if d != axis]
        u_g = 0.5 * h * t + box_center[other[0]]
        v_g = 0.5 * h * t + box_center[other[1]]
        wu = 0.5 * h * w
        uu, vv = np.meshgrid(u_g, v_g, indexing="ij")
        wf = np.outer(wu, wu).ravel()
        for side, coord in ((-1.0, box_min[axis]), (1.0, box_max[axis])):
            pf = _assemble_3d_points(axis, coord, uu.ravel(), vv.ravel())
            nf = np.zeros_like(pf)
            nf[:, axis] = side
            fp_list.append(pf)
            fn_list.append(nf)
            fw_list.append(wf)
    base_pts = np.vstack(fp_list)
    base_nrm = np.vstack(fn_list)
    base_wts = np.concatenate(fw_list)
    box_diam = math.sqrt(3.0) * h

    for i, x_tgt in enumerate(tgts):
        inside_box = _point_in_box(x_tgt, box_min, box_max)
        d_box = float(
            np.linalg.norm(
                np.maximum(np.maximum(box_min - x_tgt, 0.0), x_tgt - box_max)
            )
        )
        if not inside_box and d_box >= near_tol * box_diam:
            vf, vc = _eval_closed_surface_green(
                x_tgt,
                base_pts,
                base_nrm,
                base_wts,
                np.empty((0, 3)),
                np.empty((0, 3)),
                np.empty(0),
                particular_sol,
                kern,
                k_or_kappa,
                target_inside_region=False,
                subtract_constant=False,
            )
            out[i] = vf + vc
        else:
            fp_n, fn_n, fw_n = [], [], []
            for axis in range(3):
                for side in (-1, 1):
                    pf, nf, wf = _adaptive_plain_face_quadrature(
                        x_tgt,
                        box_min,
                        box_max,
                        axis,
                        side,
                        quad_order,
                        near_tol,
                    )
                    fp_n.append(pf)
                    fn_n.append(nf)
                    fw_n.append(wf)
            vf, vc = _eval_closed_surface_green(
                x_tgt,
                np.vstack(fp_n),
                np.vstack(fn_n),
                np.concatenate(fw_n),
                np.empty((0, 3)),
                np.empty((0, 3)),
                np.empty(0),
                particular_sol,
                kern,
                k_or_kappa,
                target_inside_region=inside_box,
            )
            u_self = (
                float(particular_sol.eval_value_and_grad(x_tgt[None, :])[0][0])
                if inside_box
                else 0.0
            )
            out[i] = u_self + vf + vc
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
    quad_order: int = 8,
    near_tol: float = 0.75,
) -> np.ndarray:
    """Route 1: Direct interior Green potential on ``partial K_in``.

    Computes ``int_{K_in} G(x-y) f_tilde(y) dy`` directly via Green's second
    identity on ``partial K_in = (partial K cap Omega) cup (partial Omega cap K)``
    using a normal-aligned Cauchy-zero particular solution centered at the
    sliver centroid ``c_in``. Eliminates catastrophic cancellation even for
    extreme slivers ``theta = 10^{-6}``.

    Args:
        targets: Target coordinates ``(n_targets, 3)``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        monomial_coeffs: Box-local degree-``q`` polynomial coefficients of
            ``f_tilde`` on ``K``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: 1D Gauss-Legendre order per smooth subpanel.
        near_tol: Near-target refinement threshold ``dist / diam``.

    Returns:
        Volume potential array of shape ``(n_targets,)``.
    """
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    center = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    box_min = center - 0.5 * h
    box_max = center + 0.5 * h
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

    # Center normal-aligned Cauchy-zero particular solution at sliver centroid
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
    for i, x_tgt in enumerate(tgts):
        in_kin = _point_in_box(x_tgt, box_min, box_max) and bool(
            domain.is_inside(x_tgt[None, :])[0]
        )
        d_box = float(
            np.linalg.norm(
                np.maximum(np.maximum(box_min - x_tgt, 0.0), x_tgt - box_max)
            )
        )
        if not in_kin and d_box >= near_tol * box_diam:
            vf, vc = _eval_closed_surface_green(
                x_tgt,
                bquad.in_face_points,
                bquad.in_face_normals,
                bquad.in_face_weights,
                bquad.cap_points,
                bquad.cap_normals,  # outward from K_in = +n_Omega
                bquad.cap_weights,
                psol,
                kern,
                k_or_kappa,
                target_inside_region=False,
                subtract_constant=False,
            )
            out[i] = vf + vc
        else:
            fp_list, fn_list, fw_list = [], [], []
            for axis in range(3):
                for side in (-1, 1):
                    pf, nf, wf = _adaptive_face_quadrature_near_target(
                        x_tgt,
                        box_min,
                        box_max,
                        axis,
                        side,
                        domain,
                        -1.0,
                        quad_order,
                        near_tol,
                    )
                    if len(wf) > 0:
                        fp_list.append(pf)
                        fn_list.append(nf)
                        fw_list.append(wf)
            f_pts = np.vstack(fp_list) if fp_list else np.empty((0, 3))
            f_nrm = np.vstack(fn_list) if fn_list else np.empty((0, 3))
            f_wts = np.concatenate(fw_list) if fw_list else np.empty(0)
            c_pts, c_nrm, c_wts = _adaptive_cap_quadrature_near_target(
                x_tgt, box_min, box_max, domain, quad_order, near_tol
            )
            vf, vc = _eval_closed_surface_green(
                x_tgt,
                f_pts,
                f_nrm,
                f_wts,
                c_pts,
                c_nrm,
                c_wts,
                psol,
                kern,
                k_or_kappa,
                target_inside_region=in_kin,
                subtract_constant=(in_kin or d_box < 0.25 * box_diam),
            )
            u_self = (
                float(psol.eval_value_and_grad(x_tgt[None, :])[0][0])
                if in_kin
                else 0.0
            )
            out[i] = u_self + vf + vc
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
    quad_order: int = 8,
    near_tol: float = 0.75,
) -> tuple[np.ndarray, str, float]:
    """Evaluate a cut-cell potential via Route 1, Route 2, or Adaptive Dual Switch.

    - ``route="interior"`` (Route 1): direct interior Green on ``partial K_in``.
    - ``route="exterior_cap"`` (Route 2): full box ``int_K G f_tilde`` minus
      exterior cap ``int_{K_ext} G f_tilde`` via ``partial K_ext``.
    - ``route="dual_switch"`` (Adaptive Dual Switch): selects Route 1 when
      ``theta < switch_threshold`` (zero cancellation on tiny slivers) and
      Route 2 when ``theta >= switch_threshold`` (avoids near-singular interior
      box faces on mostly-interior cells).

    Args:
        targets: Target coordinates ``(n_targets, 3)``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain ``Omega``.
        monomial_coeffs: Box-local degree-``q`` polynomial coefficients.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        route: One of ``"dual_switch"``, ``"interior"``, or ``"exterior_cap"``.
        switch_threshold: Volume fraction threshold for the dual switch
            (default ``0.5``).
        boundary_quad: Optional precomputed :class:`CutCellBoundaryQuadrature`.
        quad_order: 1D Gauss-Legendre order per smooth subpanel.
        near_tol: Near-target refinement threshold ``dist / diam``.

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
        )
        return pot, "interior", theta

    # Route 2: Full box minus exterior cap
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
    )
    # Use normal-aligned Cauchy-zero centered on K_ext when 1 - theta is small
    # so even theta -> 1^- has zero cancellation on the exterior cap.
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
    )
    return full_box + ext_res.total_correction, "exterior_cap", theta


# }}}


# {{{ Step 4: End-to-end 3D cut-cell volume potential & BVP drivers + work accounting


@dataclass(frozen=True)
class VolumePotentialResult3D:
    """Output of :func:`solve_cutcell_volume_potential_3d`."""

    #: Evaluated volume potential at ``targets``, shape ``(n,)``.
    potentials: np.ndarray
    #: Leaf box width ``h``.
    box_width: float
    #: Number of fully interior leaf boxes.
    n_interior_boxes: int
    #: Number of cut leaf boxes intersecting ``partial Omega``.
    n_cut_boxes: int
    #: Cut boxes evaluated by Route 1 (direct interior Green).
    n_route1_boxes: int
    #: Cut boxes evaluated by Route 2 (box minus exterior cap).
    n_route2_boxes: int
    #: Worst least-squares condition number across all cut-box extensions.
    max_condition_number: float
    #: Smallest nonzero cut-box volume fraction encountered.
    min_volume_fraction: float


def _eval_far_box_gauss(
    targets: np.ndarray,
    box_centers: np.ndarray,
    box_width: float,
    box_values: np.ndarray,
    t_1d: np.ndarray,
    w_1d: np.ndarray,
    kernel: str,
    k_or_kappa: float,
) -> np.ndarray:
    """Vectorized 3D tensor Gauss-Legendre volume integral for far boxes."""
    kern = kernel.lower()
    dtype = np.complex128 if kern == "helmholtz" else np.float64
    if len(box_centers) == 0:
        return np.zeros(len(targets), dtype=dtype)

    h = float(box_width)
    gx, gy, gz = np.meshgrid(
        0.5 * h * t_1d, 0.5 * h * t_1d, 0.5 * h * t_1d, indexing="ij"
    )
    rel_nodes = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    w_loc = (
        (0.5 * h * w_1d)[:, None, None]
        * (0.5 * h * w_1d)[None, :, None]
        * (0.5 * h * w_1d)[None, None, :]
    ).ravel()

    src_pts = (box_centers[:, None, :] + rel_nodes[None, :, :]).reshape(-1, 3)
    src_w = (box_values * w_loc[None, :]).reshape(-1)

    inv_4pi = 1.0 / (4.0 * math.pi)
    out = np.zeros(len(targets), dtype=dtype)
    # Chunk over targets for cache locality
    for i, x_tgt in enumerate(targets):
        diff = x_tgt[None, :] - src_pts
        r = np.sqrt(np.sum(diff * diff, axis=1))
        if kern == "laplace":
            g = -inv_4pi / r
        elif kern == "yukawa":
            g = -inv_4pi * np.exp(-float(k_or_kappa) * r) / r
        else:
            g = -inv_4pi * np.exp(1j * float(k_or_kappa) * r) / r
        out[i] = np.dot(g, src_w)
    return out


def _classify_grid_boxes(
    domain: SmoothDomain3D,
    n_per_axis: int,
    padding_fraction: float = 0.08,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Build a uniform cubic box grid covering ``domain`` and classify boxes.

    Returns ``(box_centers, box_width, is_interior, is_cut)``.
    """
    b_lo = domain.bbox_min
    b_hi = domain.bbox_max
    span = b_hi - b_lo
    max_span = float(np.max(span))
    pad = padding_fraction * max_span
    dom_lo = b_lo - pad
    dom_hi = b_hi + pad
    box_width = float(np.max(dom_hi - dom_lo)) / float(n_per_axis)

    counts = np.maximum(1, np.ceil((dom_hi - dom_lo) / box_width).astype(np.int64))
    axes = [
        dom_lo[d] + (np.arange(counts[d], dtype=np.float64) + 0.5) * box_width
        for d in range(3)
    ]
    cx, cy, cz = np.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    centers = np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=1)

    # Evaluate domain.phi on a 4x4x4 probe grid for every box overlapping the
    # declared domain bounding box [bbox_min, bbox_max]; boxes strictly outside
    # the domain bounding box are guaranteed exterior by SmoothDomain3D's contract.
    # Never finalize classification from corner gradients alone (non-distance
    # level sets such as tanh(c * phi) can have tiny gradients at corners).
    half_w = 0.5 * box_width
    in_bbox = np.all(
        (centers + half_w >= b_lo[None, :]) & (centers - half_w <= b_hi[None, :]),
        axis=1,
    )
    cand_idx = np.nonzero(in_bbox)[0]

    is_interior = np.zeros(len(centers), dtype=bool)
    is_exterior = ~in_bbox

    if len(cand_idx) > 0:
        half_diag = 0.5 * math.sqrt(3.0) * box_width
        max_node_dist = half_diag / 3.0
        s_1d = np.linspace(-half_w, half_w, 4)
        sx, sy, sz = np.meshgrid(s_1d, s_1d, s_1d, indexing="ij")
        probe = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)

        cand_centers = centers[cand_idx]
        p_all = (cand_centers[:, None, :] + probe[None, :, :]).reshape(-1, 3)
        v_all = domain.phi(p_all).reshape(len(cand_centers), -1)
        vmax = np.max(v_all, axis=1)
        vmin = np.min(v_all, axis=1)

        # Boxes whose 4x4x4 probe already changes sign are immediately cut;
        # only evaluate grad_phi on same-sign boxes to check boundary margin.
        same_sign = (vmax < 0.0) | (vmin > 0.0)
        ss_local = np.nonzero(same_sign)[0]
        if len(ss_local) > 0:
            ss_centers = cand_centers[ss_local]
            p_ss = (ss_centers[:, None, :] + probe[None, :, :]).reshape(-1, 3)
            g_ss = np.linalg.norm(domain.grad_phi(p_ss), axis=1).reshape(
                len(ss_centers), -1
            )
            margin = 0.75 * np.max(g_ss, axis=1) * max_node_dist
            ss_global = cand_idx[ss_local]
            is_interior[ss_global] = vmax[ss_local] < -margin
            is_exterior[ss_global] = vmin[ss_local] > margin

    is_cut = ~(is_interior | is_exterior)

    return centers, box_width, is_interior, is_cut


def _fit_monomial_on_interior_box(
    box_center: np.ndarray,
    box_width: float,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
) -> np.ndarray:
    """Interpolate ``source_fn`` on a fully interior box into local monomials."""
    cheb_s, inv_v = _cheb_grid_3d(degree)
    pts = box_center[None, :] + (0.5 * box_width) * cheb_s
    vals = _ensure_real_values(
        source_fn(pts), "_fit_monomial_on_interior_box"
    ).reshape(degree + 1, degree + 1, degree + 1)
    c = np.tensordot(inv_v, vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    return c


def solve_cutcell_volume_potential_3d(
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    n_per_axis: int = 8,
    degree: int = 6,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    route: str = "dual_switch",
    switch_threshold: float = 0.5,
    quad_order: int | None = None,
    neighbor_radius: float = 1.6,
    near_tol: float = 0.75,
) -> VolumePotentialResult3D:
    """End-to-end 3D cut-cell volume potential solver on a smooth domain.

    Evaluates ``u(x) = int_Omega G(x - y) f(y) dy`` at ``targets`` by combining
    standard full-box volume evaluation on interior/Route-2 boxes with
    neighborhood-regularized polynomial extension and exact particular-solution
    Green reduction on cut boxes.

    Args:
        domain: Smooth 3D domain (e.g. ball, torus, or wavy torus).
        source_fn: Smooth source function ``f(pts) -> (n,)`` defined on ``Omega``.
        targets: Target coordinates ``(n_targets, 3)`` inside ``Omega``.
        n_per_axis: Number of boxes along the longest bounding-box axis.
        degree: Polynomial approximation order ``q``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        route: Cut-cell evaluation route (``"dual_switch"``, ``"interior"``, or
            ``"exterior_cap"``).
        switch_threshold: Volume fraction threshold for the dual switch.
        quad_order: 1D Gauss-Legendre quadrature order (default
            ``max(degree + 2, 8)``).
        neighbor_radius: Extension stencil radius in box widths.
        near_tol: Near-target refinement threshold.

    Returns:
        A :class:`VolumePotentialResult3D` with evaluated potentials and
        diagnostic metrics.
    """
    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    kern = kernel.lower()
    q_ord = int(quad_order) if quad_order is not None else max(degree + 2, 8)
    centers, h, is_interior, is_cut = _classify_grid_boxes(domain, n_per_axis)

    # Pre-sample interior nodes across all active boxes once for fast stencil fits
    n_samp_ax = max(degree + 1, 6)
    t_s, _ = leggauss(n_samp_ax)
    sx, sy, sz = np.meshgrid(
        0.5 * h * t_s, 0.5 * h * t_s, 0.5 * h * t_s, indexing="ij"
    )
    loc_samp = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    active_centers = centers[is_interior | is_cut]
    all_cand = (active_centers[:, None, :] + loc_samp[None, :, :]).reshape(-1, 3)
    in_mask = domain.is_inside(all_cand)
    pre_pts = all_cand[in_mask]
    pre_vals = _ensure_real_values(
        source_fn(pre_pts), "solve_cutcell_volume_potential_3d"
    )

    dtype = np.complex128 if kern == "helmholtz" else np.float64
    total_pot = np.zeros(len(tgts), dtype=dtype)

    # 1. Fully interior boxes: far targets via tensor Gauss, near targets via exact
    #    full-box Green particular solution (zero 3D Duffy singularity)
    t_v, w_v = leggauss(q_ord)
    gx, gy, gz = np.meshgrid(
        0.5 * h * t_v, 0.5 * h * t_v, 0.5 * h * t_v, indexing="ij"
    )
    loc_v = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    box_diam = math.sqrt(3.0) * h

    int_centers = centers[is_interior]
    if len(int_centers) > 0:
        # Compute per-box distance to closest target to split far vs near
        far_box_idx = []
        near_box_idx = []
        for bi, bc in enumerate(int_centers):
            bmin = bc - 0.5 * h
            bmax = bc + 0.5 * h
            d_all = np.linalg.norm(
                np.maximum(
                    np.maximum(bmin[None, :] - tgts, 0.0), tgts - bmax[None, :]
                ),
                axis=1,
            )
            if float(np.min(d_all)) >= 1.2 * box_diam:
                far_box_idx.append(bi)
            else:
                near_box_idx.append(bi)

        if far_box_idx:
            fc = int_centers[far_box_idx]
            fpts = (fc[:, None, :] + loc_v[None, :, :]).reshape(-1, 3)
            fvals = _ensure_real_values(
                source_fn(fpts), "solve_cutcell_volume_potential_3d"
            ).reshape(len(fc), -1)
            total_pot += _eval_far_box_gauss(
                tgts, fc, h, fvals, t_v, w_v, kern, k_or_kappa
            )

        for bi in near_box_idx:
            bc = int_centers[bi]
            bmin = bc - 0.5 * h
            bmax = bc + 0.5 * h
            d_all = np.linalg.norm(
                np.maximum(
                    np.maximum(bmin[None, :] - tgts, 0.0), tgts - bmax[None, :]
                ),
                axis=1,
            )
            far_t = d_all >= 1.2 * box_diam
            near_t = ~far_t
            if np.any(far_t):
                fpts = bc[None, :] + loc_v
                fvals = source_fn(fpts)[None, :]
                total_pot[far_t] += _eval_far_box_gauss(
                    tgts[far_t], bc[None, :], h, fvals, t_v, w_v, kern, k_or_kappa
                )
            if np.any(near_t):
                c_mono = _fit_monomial_on_interior_box(bc, h, source_fn, degree)
                psol = polynomial_particular_solution(
                    c_mono, kern, k_or_kappa, box_width=h, center=bc
                )
                total_pot[near_t] += _full_box_green_potential(
                    tgts[near_t],
                    bc,
                    h,
                    psol,
                    kern,
                    k_or_kappa,
                    quad_order=q_ord,
                    near_tol=near_tol,
                )

    # 2. Cut boxes: neighborhood-regularized extension + exact Green reduction
    cut_centers = centers[is_cut]
    max_cond = 0.0
    min_theta = 1.0
    n_r1 = 0
    n_r2 = 0
    n_actual_cut = 0

    for bc in cut_centers:
        bquad = build_cutcell_boundary_quadrature(bc, h, domain, quad_order=q_ord)
        theta = bquad.volume_fraction
        if theta <= 1e-15:
            continue
        if theta >= 1.0 - 1e-15:
            # Effectively full interior box
            c_mono = _fit_monomial_on_interior_box(bc, h, source_fn, degree)
            psol = polynomial_particular_solution(
                c_mono, kern, k_or_kappa, box_width=h, center=bc
            )
            total_pot += _full_box_green_potential(
                tgts,
                bc,
                h,
                psol,
                kern,
                k_or_kappa,
                quad_order=q_ord,
                near_tol=near_tol,
            )
            continue

        n_actual_cut += 1
        min_theta = min(min_theta, theta)
        fit = fit_regularized_cell_extension(
            bc,
            h,
            domain,
            source_fn,
            degree,
            neighbor_radius=neighbor_radius,
            precomputed_samples=(pre_pts, pre_vals),
        )
        max_cond = max(max_cond, fit.condition_number)
        pot_c, chosen, _ = cut_cell_volume_potential_dual_switch(
            tgts,
            bc,
            h,
            domain,
            fit.monomial_coeffs,
            kern,
            k_or_kappa,
            route=route,
            switch_threshold=switch_threshold,
            boundary_quad=bquad,
            quad_order=q_ord,
            near_tol=near_tol,
        )
        total_pot += pot_c
        if chosen == "interior":
            n_r1 += 1
        else:
            n_r2 += 1

    return VolumePotentialResult3D(
        potentials=total_pot,
        box_width=h,
        n_interior_boxes=len(int_centers),
        n_cut_boxes=n_actual_cut,
        n_route1_boxes=n_r1,
        n_route2_boxes=n_r2,
        max_condition_number=max_cond,
        min_volume_fraction=min_theta if n_actual_cut > 0 else 1.0,
    )


@dataclass(frozen=True)
class BVPResult3D:
    """Output of :func:`solve_cutcell_bvp_3d`."""

    #: Total BVP solution ``u(x)`` at ``targets``, shape ``(n,)``.
    solution: np.ndarray
    #: Volume particular solution ``u_part(x)`` at ``targets``.
    particular_potential: np.ndarray
    #: Homogeneous harmonic/Yukawa/Helmholtz BIE correction at ``targets``.
    homogeneous_potential: np.ndarray
    #: BVP formulation used (``"extension_only"`` or ``"fused_cap_bie"``).
    mode: str
    #: Leaf box width ``h``.
    box_width: float
    #: Worst extension least-squares condition number.
    max_condition_number: float
    #: Max relative residual on the BIE boundary nodes.
    bie_boundary_residual: float


def _evaluate_ball_bie_homogeneous(
    radius: float,
    center: np.ndarray,
    bc_residual_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    kernel: str,
    k_or_kappa: float,
    *,
    n_theta: int = 16,
    n_phi: int = 32,
) -> tuple[np.ndarray, float]:
    """Solve an interior Dirichlet BVP ``L u_harm = 0``, ``u_harm = g`` on a ball.

    Uses spectral spherical-harmonic expansion on Gauss-Legendre theta x uniform
    phi quadrature nodes for machine-precision homogeneous evaluation down to
    arbitrary near-wall distances without close-evaluation loss.
    """
    from scipy.special import ive, sph_harm_y, spherical_jn

    kern = kernel.lower()
    t_mu, w_mu = leggauss(n_theta)
    theta = np.arccos(t_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = 2.0 * math.pi / float(n_phi)

    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    st, ct = np.sin(tt), np.cos(tt)
    surf_nrm = np.stack([st * np.cos(pp), st * np.sin(pp), ct], axis=-1)
    surf_pts = center[None, :] + radius * surf_nrm.reshape(-1, 3)
    g_vals = bc_residual_fn(surf_pts).reshape(n_theta, n_phi)
    w_2d = w_mu[:, None] * w_phi

    l_max = min(n_theta - 1, n_phi // 2 - 1)
    rel = np.atleast_2d(targets) - center[None, :]
    r_tgt = np.linalg.norm(rel, axis=1)
    th_tgt = np.arccos(np.clip(rel[:, 2] / np.maximum(r_tgt, 1e-30), -1.0, 1.0))
    ph_tgt = np.arctan2(rel[:, 1], rel[:, 0])

    u_tgt = np.zeros(len(rel), dtype=np.complex128)
    u_surf_recon = np.zeros((n_theta, n_phi), dtype=np.complex128)
    param = float(k_or_kappa)

    for ell in range(l_max + 1):
        if kern == "laplace" or param == 0.0:
            rad_ratio = (r_tgt / radius) ** ell
        elif kern == "yukawa":
            kp = abs(param)
            z_rad = kp * radius
            z_tgt = kp * r_tgt
            ive_rad = float(ive(ell + 0.5, z_rad))
            if ive_rad == 0.0:
                rad_ratio = (r_tgt / radius) ** ell
            else:
                zero_mask = z_tgt <= 1e-150
                safe_z = np.where(zero_mask, 1.0, z_tgt)
                rad_ratio = (
                    np.sqrt(z_rad / safe_z)
                    * np.exp(safe_z - z_rad)
                    * (ive(ell + 0.5, safe_z) / ive_rad)
                )
                center_val = (
                    math.sqrt(2.0 * z_rad / math.pi)
                    * math.exp(-z_rad)
                    / ive_rad
                    if ell == 0
                    else 0.0
                )
                rad_ratio = np.where(zero_mask, center_val, rad_ratio)
        else:
            rad_ratio = spherical_jn(ell, param * r_tgt) / spherical_jn(
                ell, param * radius
            )
        for m_ord in range(-ell, ell + 1):
            y_surf = sph_harm_y(ell, m_ord, tt, pp)
            coeff = np.sum(w_2d * g_vals * np.conj(y_surf))
            u_surf_recon += coeff * y_surf
            y_tgt = sph_harm_y(ell, m_ord, th_tgt, ph_tgt)
            u_tgt += coeff * rad_ratio * y_tgt

    denom = max(float(np.max(np.abs(g_vals))), 1e-30)
    b_res = float(np.max(np.abs(u_surf_recon - g_vals)) / denom)
    if kern == "helmholtz":
        return u_tgt, b_res
    return np.real(u_tgt), b_res


def solve_cutcell_bvp_3d(
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_bc_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    n_per_axis: int = 8,
    degree: int = 6,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    mode: str = "extension_only",
    quad_order: int | None = None,
    neighbor_radius: float = 2.0,
    bie_order: int = 16,
) -> BVPResult3D:
    """Solve 3D interior Dirichlet BVP ``L u = f`` in ``Omega``, ``u = g`` on wall.

    Supports two mathematically equivalent cut-cell BVP formulations:

    - ``mode="extension_only"``: uses ONLY the neighborhood-regularized
      extension ``f_tilde`` on all active boxes (interior + cut) to form an
      exact particular solution ``u_part(x) = sum_{K active} int_K G f_tilde``
      WITHOUT needing exterior-cap subtraction at all, followed by the smooth
      homogeneous BIE solve ``u_harm|_{dOmega} = g - u_part|_{dOmega}``.
    - ``mode="fused_cap_bie"``: uses exact cut-cell volume potential (with
      exterior-cap subtraction) plus homogeneous BIE solve where the curved-cap
      layer data fuses into the BIE boundary right-hand side.

    Currently uses the exact spherical-harmonic homogeneous BIE solver on ball
    domains (``domain.name == "ball"``).

    Args:
        domain: Smooth 3D ball domain.
        source_fn: Smooth source function ``f(pts) -> (n,)``.
        dirichlet_bc_fn: Boundary Dirichlet data ``g(pts) -> (n,)``.
        targets: Target points ``(n_targets, 3)`` inside ``Omega``.
        n_per_axis: Leaf boxes along each axis.
        degree: Polynomial approximation degree ``q``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening or wave-number parameter.
        mode: Either ``"extension_only"`` or ``"fused_cap_bie"``.
        quad_order: 1D Gauss-Legendre quadrature order.
        neighbor_radius: Extension stencil radius in box widths.
        bie_order: Polar order ``n_theta`` (with ``2 * bie_order`` azimuthal
            nodes) for the boundary solve.

    Returns:
        A :class:`BVPResult3D` containing total, particular, and homogeneous
        potentials along with extension conditioning and boundary residual.
    """
    if domain.name != "ball":
        raise ValueError("solve_cutcell_bvp_3d currently supports ball domains")
    if mode not in {"extension_only", "fused_cap_bie"}:
        raise ValueError(f"unsupported BVP mode {mode!r}")

    tgts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    kern = kernel.lower()
    q_ord = int(quad_order) if quad_order is not None else max(degree + 2, 8)
    center = 0.5 * (domain.bbox_min + domain.bbox_max)
    radius = float(0.5 * (domain.bbox_max[0] - domain.bbox_min[0]))

    if mode == "fused_cap_bie":
        vol_tgt = solve_cutcell_volume_potential_3d(
            domain,
            source_fn,
            tgts,
            n_per_axis=n_per_axis,
            degree=degree,
            kernel=kern,
            k_or_kappa=k_or_kappa,
            quad_order=q_ord,
            neighbor_radius=neighbor_radius,
        )

        def bc_res_fused(surf_pts: np.ndarray) -> np.ndarray:
            # Evaluate interior boundary limit strictly inside Omega to avoid
            # hitting r = 0 on the curved cap.
            inner_pts = center[None, :] + (1.0 - 1e-9) * (surf_pts - center[None, :])
            v_surf = solve_cutcell_volume_potential_3d(
                domain,
                source_fn,
                inner_pts,
                n_per_axis=n_per_axis,
                degree=degree,
                kernel=kern,
                k_or_kappa=k_or_kappa,
                quad_order=q_ord,
                neighbor_radius=neighbor_radius,
            )
            return dirichlet_bc_fn(surf_pts) - v_surf.potentials

        u_harm, b_res = _evaluate_ball_bie_homogeneous(
            radius,
            center,
            bc_res_fused,
            tgts,
            kern,
            k_or_kappa,
            n_theta=bie_order,
            n_phi=2 * bie_order,
        )
        return BVPResult3D(
            solution=vol_tgt.potentials + u_harm,
            particular_potential=vol_tgt.potentials,
            homogeneous_potential=u_harm,
            mode=mode,
            box_width=vol_tgt.box_width,
            max_condition_number=vol_tgt.max_condition_number,
            bie_boundary_residual=b_res,
        )

    # mode == "extension_only": NO exterior-cap subtraction needed!
    # Every active box (interior + cut) carries its extended smooth polynomial
    # f_tilde_K, and u_part(x) = sum_{K active} int_K G(x-y) f_tilde_K(y) dy
    # satisfies L u_part = f + O(h^q) everywhere inside Omega!
    centers, h, is_interior, is_cut = _classify_grid_boxes(domain, n_per_axis)
    n_samp_ax = max(degree + 1, 6)
    t_s, _ = leggauss(n_samp_ax)
    sx, sy, sz = np.meshgrid(
        0.5 * h * t_s, 0.5 * h * t_s, 0.5 * h * t_s, indexing="ij"
    )
    loc_samp = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    active_centers = centers[is_interior | is_cut]
    all_cand = (active_centers[:, None, :] + loc_samp[None, :, :]).reshape(-1, 3)
    in_mask = domain.is_inside(all_cand)
    pre_pts = all_cand[in_mask]
    pre_vals = _ensure_real_values(source_fn(pre_pts), "solve_cutcell_bvp_3d")

    # Fit polynomial on every active box (exact interpolation on interior,
    # neighborhood-regularized extension on cut boxes)
    box_monos: list[tuple[np.ndarray, np.ndarray, ParticularSolution]] = []
    max_cond = 0.0
    for bc in centers[is_interior]:
        c_m = _fit_monomial_on_interior_box(bc, h, source_fn, degree)
        ps = polynomial_particular_solution(
            c_m, kern, k_or_kappa, box_width=h, center=bc
        )
        box_monos.append((bc, c_m, ps))
    for bc in centers[is_cut]:
        fit = fit_regularized_cell_extension(
            bc,
            h,
            domain,
            source_fn,
            degree,
            neighbor_radius=neighbor_radius,
            precomputed_samples=(pre_pts, pre_vals),
        )
        max_cond = max(max_cond, fit.condition_number)
        ps = polynomial_particular_solution(
            fit.monomial_coeffs, kern, k_or_kappa, box_width=h, center=bc
        )
        box_monos.append((bc, fit.monomial_coeffs, ps))

    t_v, w_v = leggauss(q_ord)
    gx, gy, gz = np.meshgrid(
        0.5 * h * t_v, 0.5 * h * t_v, 0.5 * h * t_v, indexing="ij"
    )
    loc_v = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    box_diam = math.sqrt(3.0) * h
    dtype = np.complex128 if kern == "helmholtz" else np.float64

    def _eval_full_active_boxes(eval_pts: np.ndarray) -> np.ndarray:
        res = np.zeros(len(eval_pts), dtype=dtype)
        for bc, c_m, ps in box_monos:
            bmin = bc - 0.5 * h
            bmax = bc + 0.5 * h
            d_all = np.linalg.norm(
                np.maximum(
                    np.maximum(bmin[None, :] - eval_pts, 0.0),
                    eval_pts - bmax[None, :],
                ),
                axis=1,
            )
            far_m = d_all >= 1.2 * box_diam
            near_m = ~far_m
            if np.any(far_m):
                s_loc = loc_v / (0.5 * h)
                f_loc = _eval_monomial_3d(c_m, s_loc)[None, :]
                res[far_m] += _eval_far_box_gauss(
                    eval_pts[far_m],
                    bc[None, :],
                    h,
                    f_loc,
                    t_v,
                    w_v,
                    kern,
                    k_or_kappa,
                )
            if np.any(near_m):
                res[near_m] += _full_box_green_potential(
                    eval_pts[near_m], bc, h, ps, kern, k_or_kappa, quad_order=q_ord
                )
        return res

    u_part_tgt = _eval_full_active_boxes(tgts)

    def bc_res_ext(surf_pts: np.ndarray) -> np.ndarray:
        return dirichlet_bc_fn(surf_pts) - _eval_full_active_boxes(surf_pts)

    u_harm, b_res = _evaluate_ball_bie_homogeneous(
        radius,
        center,
        bc_res_ext,
        tgts,
        kern,
        k_or_kappa,
        n_theta=bie_order,
        n_phi=2 * bie_order,
    )
    return BVPResult3D(
        solution=u_part_tgt + u_harm,
        particular_potential=u_part_tgt,
        homogeneous_potential=u_harm,
        mode=mode,
        box_width=h,
        max_condition_number=max_cond,
        bie_boundary_residual=b_res,
    )


@dataclass(frozen=True)
class CutCellWorkOverhead:
    """Counted arithmetic work and storage overhead vs an uncut boxcode."""

    #: Grid boxes per axis.
    n_per_axis: int
    #: Polynomial order ``q``.
    degree: int
    #: Total active (interior + cut) boxes.
    n_active_boxes: int
    #: Cut boxes intersecting ``partial Omega``.
    n_cut_boxes: int
    #: Fraction ``n_cut_boxes / n_active_boxes``.
    cut_box_fraction: float
    #: Counted FLOPs for an uncut 3D boxcode (List 1 + far-field FMM).
    uncut_work_flops: int
    #: Counted FLOPs for cut-cell extension, particular solution, and cap Green.
    cutcell_addon_flops: int
    #: Total work ratio ``(uncut + addon) / uncut``.
    work_ratio: float
    #: Volume DOF storage for uncut boxcode.
    uncut_storage_bytes: int
    #: Extra storage for cut-cell polynomials and surface-cap quadrature.
    cutcell_addon_bytes: int
    #: Total storage ratio ``(uncut + addon) / uncut``.
    storage_ratio: float


def estimate_cutcell_work_overhead(
    domain: SmoothDomain3D,
    n_per_axis: int,
    degree: int,
    *,
    quad_order: int | None = None,
) -> CutCellWorkOverhead:
    """Count arithmetic work and storage overhead of the cut-cell add-on vs boxcode.

    Counts exact operations on the classified 3D box grid for ``domain``:

    - **Uncut boxcode baseline**: per active box, 3D List 1 dense box-to-box
      matvecs (27 neighbors, ``27 * 2 * q^6`` FLOPs) plus far-field FMM M2L
      sweeps (``189 * 2 * (q + 2)^3`` FLOPs).
    - **Cut-cell per-solve add-on** (only on ``n_cut_boxes = O(N^{2/3})``):

      1. Stencil extension apply using precomputed geometry QR:
         ``2 * m_s * n_modes`` FLOPs.
      2. Exact Almansi particular solution: ``~12 * q^4`` FLOPs per cut box.
      3. Local 1-collar flat-face Green apply (the curved cap fuses directly
         into the BIE pass; ``~2 * q^2`` clipped exterior face nodes evaluated
         on ``~4`` touching interior boxes at ``q^3`` nodes):
         ``4 * q^3 * (2 * q^2) * 12`` FLOPs per cut box.

    Args:
        domain: Smooth 3D domain.
        n_per_axis: Grid boxes along longest axis.
        degree: Polynomial order ``q``.
        quad_order: Surface quadrature order (default ``degree + 2``).

    Returns:
        A :class:`CutCellWorkOverhead` report.
    """
    q = int(degree)
    q_ord = int(quad_order) if quad_order is not None else q + 2
    _, _, is_int, is_cut = _classify_grid_boxes(domain, n_per_axis)
    n_int = int(np.sum(is_int))
    n_cut = int(np.sum(is_cut))
    n_act = max(n_int + n_cut, 1)

    # Conservative uncut boxcode baseline FLOPs per active box:
    # - 27 List-1 dense box-to-box matvecs (2 * (q^3)^2 = 2 q^6 each)
    # - plus FMM far-field M2L (189 * 2 * (q+2)^3)
    list1_flops_per_box = 27 * 2 * (q**6)
    fmm_flops_per_box = 189 * 2 * ((q + 2) ** 3)
    uncut_flops = n_act * (list1_flops_per_box + fmm_flops_per_box)

    # Per-solve cut-cell add-on FLOPs (strictly on cut boxes only):
    n_modes = math.comb(q + 3, 3)
    m_samples = 3 * n_modes
    ext_apply_flops = 2 * m_samples * n_modes
    almansi_flops = 12 * (q**4)
    n_face_nodes = 2 * (q * q)
    cap_eval_flops = 4 * (q**3) * n_face_nodes * 12
    addon_flops = n_cut * (ext_apply_flops + almansi_flops + cap_eval_flops)

    # Storage (bytes, float64 = 8 bytes):
    # Uncut boxcode stores volume density + potential + multipole/local buffers
    uncut_bytes = n_act * (2 * (q**3) + 2 * ((q + 2) ** 3)) * 8
    # Cut-cell stores compact polynomial coeffs (n_modes) + clipped face/cap data
    n_surf_nodes = round(2.5 * (q_ord**2))
    addon_bytes = n_cut * (n_modes + 7 * n_surf_nodes) * 8

    return CutCellWorkOverhead(
        n_per_axis=int(n_per_axis),
        degree=q,
        n_active_boxes=n_act,
        n_cut_boxes=n_cut,
        cut_box_fraction=float(n_cut / n_act),
        uncut_work_flops=int(uncut_flops),
        cutcell_addon_flops=int(addon_flops),
        work_ratio=float((uncut_flops + addon_flops) / max(uncut_flops, 1)),
        uncut_storage_bytes=int(uncut_bytes),
        cutcell_addon_bytes=int(addon_bytes),
        storage_ratio=float((uncut_bytes + addon_bytes) / max(uncut_bytes, 1)),
    )


# }}}
