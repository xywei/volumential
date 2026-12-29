# SPDX-License-Identifier: MIT
"""Unified PDE recurrence dispatcher, grid P2M/L2P builder, and audit helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.pde_recurrence.recurrences.bessel import (
    eval_helmholtz_2d,
    eval_helmholtz_3d,
    eval_yukawa_2d,
    eval_yukawa_3d,
)
from volumential.fmm.pde_recurrence.recurrences.higher_order import (
    eval_anisotropic_elliptic,
    eval_multi_helmholtz,
    eval_polyharmonic,
)
from volumential.fmm.pde_recurrence.recurrences.laplace import (
    _as_points,
    _column_equilibrate,
    _default_radius,
    eval_laplace_2d,
    eval_laplace_3d,
)
from volumential.fmm.pde_recurrence.recurrences.vector import (
    eval_maxwell_3d,
    eval_navier_3d,
    eval_stokes_2d,
    eval_stokes_3d,
)
from volumential.fmm.pde_recurrence.symmetry import detect_pde_symmetry


# ---------------------------------------------------------------------------
# 9. Unified Dispatcher, Volume-Grid P2M/L2P Builder, & Conditioning Audit
# ---------------------------------------------------------------------------


def eval_pde_recurrence_basis(
    pts: np.ndarray,
    order: int,
    pde: Any,
    *,
    dim: int | None = None,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
    **kwargs: Any,
) -> Any:
    """Evaluate the appropriate :math:`L^2(B^d)` recurrence basis for *pde*.

    Detects PDE symmetry via
    :func:`~volumential.fmm.pde_recurrence.symmetry.detect_pde_symmetry` and
    dispatches to the exact scalar or vector recurrence evaluator. Raises
    ``ValueError`` if *pde* does not admit an exact recurrence reduction.
    """
    sym = detect_pde_symmetry(pde, dim=dim, **kwargs)
    if not sym.has_recurrence:
        raise ValueError(
            f"PDE does not admit an exact recurrence basis ({sym.reason}); "
            "use the orthonormal Legendre basis instead."
        )

    if sym.family in ("laplace", "helmholtz", "yukawa"):
        if sym.affine_matrix is not None or sym.drift_vector is not None:
            return eval_anisotropic_elliptic(
                pts,
                order,
                sym,
                radius=radius,
                return_grad=return_grad,
                equilibrate=equilibrate,
            )
        if sym.family == "laplace":
            return (
                eval_laplace_2d(
                    pts,
                    order,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
                if sym.dim == 2
                else eval_laplace_3d(
                    pts,
                    order,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
            )
        if sym.family == "helmholtz":
            k_val = sym.k or 0.0
            return (
                eval_helmholtz_2d(
                    pts,
                    order,
                    k_val,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
                if sym.dim == 2
                else eval_helmholtz_3d(
                    pts,
                    order,
                    k_val,
                    radius=radius,
                    return_grad=return_grad,
                    equilibrate=equilibrate,
                )
            )
        kap_val = sym.kappa or 0.0
        return (
            eval_yukawa_2d(
                pts,
                order,
                kap_val,
                radius=radius,
                return_grad=return_grad,
                equilibrate=equilibrate,
            )
            if sym.dim == 2
            else eval_yukawa_3d(
                pts,
                order,
                kap_val,
                radius=radius,
                return_grad=return_grad,
                equilibrate=equilibrate,
            )
        )

    if sym.family in ("polyharmonic", "multi_helmholtz"):
        if sym.family == "polyharmonic":
            m_ord = sym.polyharmonic_order or 2

            def _eval_ho(
                x_in: np.ndarray, r_in: float | None, *, eq: bool
            ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
                return eval_polyharmonic(
                    x_in,
                    order,
                    dim=sym.dim,
                    polyharmonic_order=m_ord,
                    radius=r_in,
                    return_grad=return_grad,
                    equilibrate=eq,
                )

        else:
            assert isinstance(sym.effective_wavenumber, tuple)
            roots_ho = sym.effective_wavenumber

            def _eval_ho(
                x_in: np.ndarray, r_in: float | None, *, eq: bool
            ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
                return eval_multi_helmholtz(
                    x_in,
                    order,
                    roots_ho,
                    dim=sym.dim,
                    radius=r_in,
                    return_grad=return_grad,
                    equilibrate=eq,
                )

        if sym.affine_matrix is None and sym.drift_vector is None:
            return _eval_ho(pts, radius, eq=equilibrate)

        x_arr = _as_points(pts, sym.dim)
        r_sc = _default_radius(sym.dim, radius)
        l_inv = (
            np.eye(sym.dim)
            if sym.affine_matrix is None
            else np.linalg.inv(sym.affine_matrix)
        )
        x_t = x_arr @ l_inv.T
        r_t = r_sc * float(np.linalg.norm(l_inv, ord=2))
        # Equilibrate only AFTER applying the drift gauge & chain rule
        res = _eval_ho(x_t, r_t, eq=False)
        if sym.drift_vector is not None:
            b_t = np.asarray(sym.drift_vector, dtype=np.float64)
            g_fac = np.exp(-(x_t @ b_t))
            if return_grad:
                assert isinstance(res, tuple)
                v_v, v_g = res
                vals = v_v * g_fac[:, None]
                g_t = (v_g - v_v[:, :, None] * b_t[None, None, :]) * g_fac[
                    :, None, None
                ]
                grad_out = np.einsum("nmk,kj->nmj", g_t, l_inv)
                if equilibrate:
                    vals, grad_eq, _ = _column_equilibrate(vals, grad_out)
                    assert grad_eq is not None
                    return vals, grad_eq
                return vals, grad_out
            assert isinstance(res, np.ndarray)
            vals = res * g_fac[:, None]
            if equilibrate:
                vals, _, _ = _column_equilibrate(vals)
            return vals
        if return_grad:
            assert isinstance(res, tuple)
            vals = res[0]
            grad_out = np.einsum("nmk,kj->nmj", res[1], l_inv)
            if equilibrate:
                vals, grad_eq, _ = _column_equilibrate(vals, grad_out)
                assert grad_eq is not None
                return vals, grad_eq
            return vals, grad_out
        assert isinstance(res, np.ndarray)
        if equilibrate:
            res, _, _ = _column_equilibrate(res)
        return res

    if sym.family == "stokes":
        mu = sym.viscosity if sym.viscosity is not None else 1.0
        return (
            eval_stokes_2d(pts, order, viscosity=mu, radius=radius)
            if sym.dim == 2
            else eval_stokes_3d(pts, order, viscosity=mu, radius=radius)
        )

    if sym.family == "navier":
        nu = sym.poisson_ratio if sym.poisson_ratio is not None else 0.25
        return eval_navier_3d(pts, order, poisson_ratio=nu, radius=radius)

    # sym.family == "maxwell"
    k_val = sym.k if sym.k is not None else 1.0
    return eval_maxwell_3d(pts, order, k_val, radius=radius)


@dataclass(frozen=True)
class GridP2ML2POperators:
    """Volume-grid ``P2M`` and ``L2P`` operators on a :math:`q^d` GL grid."""

    p2m: np.ndarray
    l2p: np.ndarray
    nodes: np.ndarray
    weights: np.ndarray
    dim: int
    order: int
    q_order: int


def build_grid_p2m_l2p(
    pde: Any,
    order: int,
    q_order: int,
    *,
    dim: int = 3,
    half_extent: float = 1.0,
    radius: float | None = None,
    **kwargs: Any,
) -> GridP2ML2POperators:
    """Build volume-grid ``P2M`` and ``L2P`` matrices on a :math:`q^d`
    tensor Gauss--Legendre grid over :math:`[-h, h]^d` in :math:`O(q^d p^{d-1})`
    time.

    ``l2p`` has shape ``(q^d, n_modes)`` (evaluating basis functions at grid
    nodes) and ``p2m = l2p.T * weights[None, :]`` has shape ``(n_modes, q^d)``
    (exact adjoint Gauss--Legendre quadrature projection).
    """
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    h = float(half_extent)
    if h <= 0.0:
        raise ValueError(f"half_extent must be > 0, got {half_extent!r}")
    t1, w1 = leggauss(q)
    x1 = h * t1
    w1_s = h * w1

    if dim == 2:
        gx, gy = np.meshgrid(x1, x1, indexing="ij")
        nodes = np.column_stack([gx.ravel(), gy.ravel()])
        weights = np.outer(w1_s, w1_s).ravel()
    elif dim == 3:
        gx, gy, gz = np.meshgrid(x1, x1, x1, indexing="ij")
        nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        weights = (
            w1_s[:, None, None] * w1_s[None, :, None] * w1_s[None, None, :]
        ).ravel()
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")

    r_sc = math.sqrt(float(dim)) * h if radius is None else float(radius)
    l2p = eval_pde_recurrence_basis(
        nodes, order, pde, dim=dim, radius=r_sc, **kwargs
    )
    if not isinstance(l2p, np.ndarray) or l2p.ndim != 2:
        raise TypeError("build_grid_p2m_l2p currently expects a scalar PDE family.")
    p2m = np.ascontiguousarray(l2p.T * weights[None, :], dtype=np.float64)
    return GridP2ML2POperators(
        p2m=p2m,
        l2p=np.ascontiguousarray(l2p, dtype=np.float64),
        nodes=np.ascontiguousarray(nodes, dtype=np.float64),
        weights=np.ascontiguousarray(weights, dtype=np.float64),
        dim=dim,
        order=int(order),
        q_order=q,
    )


@dataclass(frozen=True)
class ConditioningReport:
    """Numerical conditioning audit of a recurrence basis on cube and ball."""

    family: str
    dim: int
    order: int
    n_modes: int
    cond_ball: float
    cond_ball_equilibrated: float
    cond_cube: float
    cond_cube_equilibrated: float


def _sample_unit_ball_quadrature(
    dim: int, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic high-order quadrature rule on the unit ball."""
    p = int(order)
    # Radial Gauss-Legendre on [0, 1]
    n_r = max(p + 6, 12)
    tr, wr = leggauss(n_r)
    r = 0.5 * (tr + 1.0)
    w_rad = 0.5 * wr * (r ** (dim - 1))

    if dim == 2:
        n_th = max(2 * p + 6, 24)
        th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
        w_th = (2.0 * math.pi) / float(n_th)
        rr, tt = np.meshgrid(r, th, indexing="ij")
        pts = np.column_stack([(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()])
        wts = np.broadcast_to(w_rad[:, None] * w_th, rr.shape).ravel()
        return pts, wts

    # 3D: Gauss-Legendre in mu = cos(theta) and uniform in phi
    n_mu = max(p + 4, 10)
    n_phi = max(2 * p + 4, 20)
    mu, w_mu = leggauss(n_mu)
    sin_th = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    w_phi = (2.0 * math.pi) / float(n_phi)

    r3 = r[:, None, None]
    s3 = sin_th[None, :, None]
    c3 = mu[None, :, None]
    cp = np.cos(phi)[None, None, :]
    sp = np.sin(phi)[None, None, :]

    x = (r3 * s3 * cp).ravel()
    y = (r3 * s3 * sp).ravel()
    z = np.broadcast_to(r3 * c3, (n_r, n_mu, n_phi)).ravel()
    wts = w_rad[:, None, None] * w_mu[None, :, None] * w_phi
    wts = np.broadcast_to(wts, (n_r, n_mu, n_phi)).ravel()
    return np.column_stack([x, y, z]), wts


def _weighted_cond(mat: np.ndarray, weights: np.ndarray) -> float:
    """Compute 2-norm condition number of ``diag(sqrt(w)) @ mat``."""
    sw = np.sqrt(np.maximum(weights, 0.0))
    wm = mat * sw[:, None]
    svals = np.linalg.svd(wm, compute_uv=False)
    if svals.size == 0 or svals[-1] <= 0.0:
        return float("inf")
    return float(svals[0] / svals[-1])


def measure_basis_conditioning(
    pde: Any,
    order: int,
    *,
    dim: int = 3,
    radius: float | None = None,
    **kwargs: Any,
) -> ConditioningReport:
    """Measure weighted :math:`L^2` condition numbers of a scalar recurrence
    basis on both the ball :math:`B_R^d` and the cube :math:`[-1, 1]^d`
    (raw and column-equilibrated).
    """
    sym = detect_pde_symmetry(pde, dim=dim, **kwargs)
    r_sc = _default_radius(sym.dim, radius)
    p = int(order)

    # 1. Ball quadrature on B_R^d
    ball_u, ball_wu = _sample_unit_ball_quadrature(sym.dim, p)
    ball_pts = ball_u * r_sc
    ball_w = ball_wu * (r_sc**sym.dim)
    v_ball = eval_pde_recurrence_basis(ball_pts, p, sym, radius=r_sc)
    assert isinstance(v_ball, np.ndarray) and v_ball.ndim == 2
    cond_ball = _weighted_cond(v_ball, ball_w)
    v_ball_eq, _, _ = _column_equilibrate(v_ball * np.sqrt(ball_w)[:, None])
    s_beq = np.linalg.svd(v_ball_eq, compute_uv=False)
    cond_ball_eq = float(s_beq[0] / s_beq[-1]) if s_beq[-1] > 0.0 else float("inf")

    # 2. Cube quadrature on [-1, 1]^d
    q_cube = min(max(p + 3, 8), 24 if sym.dim == 3 else 48)
    grid = build_grid_p2m_l2p(
        sym, p, q_cube, dim=sym.dim, half_extent=1.0, radius=r_sc
    )
    cond_cube = _weighted_cond(grid.l2p, grid.weights)
    v_cube_eq, _, _ = _column_equilibrate(grid.l2p * np.sqrt(grid.weights)[:, None])
    s_ceq = np.linalg.svd(v_cube_eq, compute_uv=False)
    cond_cube_eq = float(s_ceq[0] / s_ceq[-1]) if s_ceq[-1] > 0.0 else float("inf")

    return ConditioningReport(
        family=sym.family,
        dim=sym.dim,
        order=p,
        n_modes=int(v_ball.shape[1]),
        cond_ball=cond_ball,
        cond_ball_equilibrated=cond_ball_eq,
        cond_cube=cond_cube,
        cond_cube_equilibrated=cond_cube_eq,
    )


