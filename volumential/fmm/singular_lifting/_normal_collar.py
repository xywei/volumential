# SPDX-License-Identifier: MIT
"""Mechanism 3: Normal-collar Gauss--Jacobi scale collapse (2D & 3D)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.special import roots_jacobi

from volumential.fmm.singular_lifting._types import (
    BoundaryMesh2D,
    BoundaryMesh3D,
    SingularField,
    _as_points,
)


# ---------------------------------------------------------------------------
# Mechanism 3: Normal-Collar Scale Collapse (2D & 3D)
# ---------------------------------------------------------------------------


def normal_collar_collapse_2d(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    g_boundary: np.ndarray,
    *,
    alpha: float,
    delta: float,
    curvatures: np.ndarray | float = 1.0,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> np.ndarray:
    """Collapse a 2D boundary-cusp collar volume integral onto the boundary.

    Evaluates the 2D Laplace volume potential for a density supported in the
    interior normal collar :math:`y(s, d) = y_b(s) - d\\,n(s)`,
    :math:`d \\in (0, \\delta)`, of the form

    .. math::

        f(y(s, d)) = d^\\alpha\\,g(s)\\,\\chi(d / \\delta),
        \\qquad \\alpha > -1,

    by applying Gauss--Jacobi quadrature with weight :math:`(1 + t)^\\alpha`
    in the normal distance :math:`d = \\frac{\\delta}{2}(1 + t)` to collapse
    the 2D singular volume integral directly into a smooth 1D boundary layer
    potential with zero volume grading.

    Parameters
    ----------
    targets : numpy.ndarray
        Off-collar target evaluation points of shape ``(n_targets, 2)``.
    boundary_points : numpy.ndarray
        Boundary quadrature nodes of shape ``(n_boundary, 2)``.
    boundary_normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_boundary, 2)``.
    boundary_weights : numpy.ndarray
        Boundary arc-length quadrature weights of shape ``(n_boundary,)``.
    g_boundary : numpy.ndarray
        Smooth tangential density :math:`g(s)` of shape ``(n_boundary,)``.
    alpha : float
        Boundary-cusp exponent (:math:`\\alpha > -1`, e.g. ``-0.5`` or ``0.5``).
    delta : float
        Normal collar thickness :math:`\\delta > 0`.
    curvatures : numpy.ndarray or float
        Inward signed boundary curvature :math:`\\kappa(s)` (``1 / R`` on a
        disk of radius ``R``). Determines the collar Jacobian
        :math:`J(s, d) = 1 - \\kappa(s) d`.
    cutoff_fn : collections.abc.Callable or None
        Smooth radial profile :math:`\\chi(\\tau)` on :math:`\\tau \\in [0, 1]`.
        Defaults to :math:`\\chi \\equiv 1`.
    n_normal : int
        Number of Gauss--Jacobi nodes in the normal direction (default 16).

    Returns
    -------
    numpy.ndarray
        Volume potential values at *targets*, shape ``(n_targets,)``.
    """
    if alpha <= -1.0:
        raise ValueError(f"alpha must be > -1 for integrability, got {alpha}.")
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}.")

    x = _as_points(targets, 2)
    y_b = _as_points(boundary_points, 2)
    n_b = _as_points(boundary_normals, 2)
    wts = np.asarray(boundary_weights, dtype=np.float64)
    g_b = np.asarray(g_boundary, dtype=np.float64)
    kappa = np.broadcast_to(
        np.asarray(curvatures, dtype=np.float64), (y_b.shape[0],)
    )

    # Gauss-Jacobi on [-1, 1] with weight (1 - t)^0 * (1 + t)^alpha
    t_nodes, t_weights = roots_jacobi(n_normal, 0.0, float(alpha))
    tau = 0.5 * (1.0 + t_nodes)  # in (0, 1)
    d_nodes = delta * tau
    chi_vals = (
        np.ones_like(tau)
        if cutoff_fn is None
        else np.asarray(cutoff_fn(tau), dtype=np.float64)
    )
    # d^alpha dd = (delta / 2)^(alpha + 1) * (1 + t)^alpha dt
    base_d_weights = ((0.5 * delta) ** (alpha + 1.0)) * t_weights * chi_vals

    # Collapse normal shells into effective boundary-weighted potential
    out = np.zeros(x.shape[0], dtype=np.float64)
    gw = g_b * wts  # (nb,)
    for dk, wk in zip(d_nodes, base_d_weights, strict=True):
        jac = 1.0 - kappa * dk  # (nb,)
        shell_pts = y_b - dk * n_b  # (nb, 2)
        diff = shell_pts[None, :, :] - x[:, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        g_kern = (1.0 / (2.0 * np.pi)) * np.log(r)
        out += wk * (g_kern @ (jac * gw))

    return out


def normal_collar_collapse_3d(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    g_boundary: np.ndarray,
    *,
    alpha: float,
    delta: float,
    mean_curvature: np.ndarray | float = 1.0,
    gauss_curvature: np.ndarray | float = 1.0,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> np.ndarray:
    """Collapse a 3D boundary-cusp collar volume integral onto the boundary.

    Evaluates the 3D Laplace volume potential for a density supported in the
    interior normal collar :math:`y(s, d) = y_b(s) - d\\,n(s)`,
    :math:`d \\in (0, \\delta)`, of the form

    .. math::

        f(y(s, d)) = d^\\alpha\\,g(s)\\,\\chi(d / \\delta),
        \\qquad \\alpha > -1,

    using Gauss--Jacobi quadrature in :math:`d` and the exact surface-parallel
    Jacobian
    :math:`J(s, d) = 1 - 2 H_{\\mathrm{mean}}(s) d + K_{\\mathrm{gauss}}(s) d^2`
    (which equals :math:`(1 - d/R)^2` on a sphere of radius :math:`R`).

    Parameters
    ----------
    targets : numpy.ndarray
        Off-collar target evaluation points of shape ``(n_targets, 3)``.
    boundary_points : numpy.ndarray
        Surface quadrature nodes of shape ``(n_boundary, 3)``.
    boundary_normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_boundary, 3)``.
    boundary_weights : numpy.ndarray
        Surface-area quadrature weights of shape ``(n_boundary,)``.
    g_boundary : numpy.ndarray
        Smooth surface density :math:`g(s)` of shape ``(n_boundary,)``.
    alpha : float
        Boundary-cusp exponent (:math:`\\alpha > -1`, e.g. ``-0.5`` or ``0.5``).
    delta : float
        Normal collar thickness :math:`\\delta > 0`.
    mean_curvature : numpy.ndarray or float
        Mean curvature :math:`H_{\\mathrm{mean}}` (``1 / R`` on a sphere).
    gauss_curvature : numpy.ndarray or float
        Gaussian curvature :math:`K_{\\mathrm{gauss}}` (``1 / R**2`` on a sphere).
    cutoff_fn : collections.abc.Callable or None
        Smooth radial profile :math:`\\chi(\\tau)` on :math:`\\tau \\in [0, 1]`.
        Defaults to :math:`\\chi \\equiv 1`.
    n_normal : int
        Number of Gauss--Jacobi nodes in the normal direction (default 16).

    Returns
    -------
    numpy.ndarray
        Volume potential values at *targets*, shape ``(n_targets,)``.
    """
    if alpha <= -1.0:
        raise ValueError(f"alpha must be > -1 for integrability, got {alpha}.")
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}.")

    x = _as_points(targets, 3)
    y_b = _as_points(boundary_points, 3)
    n_b = _as_points(boundary_normals, 3)
    wts = np.asarray(boundary_weights, dtype=np.float64)
    g_b = np.asarray(g_boundary, dtype=np.float64)
    h_mean = np.broadcast_to(
        np.asarray(mean_curvature, dtype=np.float64), (y_b.shape[0],)
    )
    k_gauss = np.broadcast_to(
        np.asarray(gauss_curvature, dtype=np.float64), (y_b.shape[0],)
    )

    t_nodes, t_weights = roots_jacobi(n_normal, 0.0, float(alpha))
    tau = 0.5 * (1.0 + t_nodes)
    d_nodes = delta * tau
    chi_vals = (
        np.ones_like(tau)
        if cutoff_fn is None
        else np.asarray(cutoff_fn(tau), dtype=np.float64)
    )
    base_d_weights = ((0.5 * delta) ** (alpha + 1.0)) * t_weights * chi_vals

    out = np.zeros(x.shape[0], dtype=np.float64)
    gw = g_b * wts
    for dk, wk in zip(d_nodes, base_d_weights, strict=True):
        jac = 1.0 - 2.0 * h_mean * dk + k_gauss * (dk * dk)
        shell_pts = y_b - dk * n_b
        diff = shell_pts[None, :, :] - x[:, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        g_kern = -1.0 / (4.0 * np.pi * r)
        out += wk * (g_kern @ (jac * gw))

    return out


def build_normal_collar_field_2d(
    boundary: BoundaryMesh2D,
    g_boundary: np.ndarray,
    *,
    alpha: float,
    delta: float,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> SingularField:
    """Wrap :func:`normal_collar_collapse_2d` as a :class:`SingularField`."""
    if boundary.curvatures is None:
        raise ValueError(
            "boundary.curvatures must be provided for 2D normal-collar collapse."
        )
    g_b = np.asarray(g_boundary, dtype=np.float64).copy()
    curv = np.asarray(boundary.curvatures, dtype=np.float64).copy()

    def _eval(targets: np.ndarray) -> np.ndarray:
        return normal_collar_collapse_2d(
            targets,
            boundary.points,
            boundary.normals,
            boundary.weights,
            g_b,
            alpha=alpha,
            delta=delta,
            curvatures=curv,
            cutoff_fn=cutoff_fn,
            n_normal=n_normal,
        )

    return SingularField(
        ndim=2,
        kind="normal_collar_collapse",
        eval_fn=_eval,
        n_boundary_nodes=boundary.points.shape[0],
        description=(
            f"2D normal-collar collapse (alpha={alpha}, delta={delta}, "
            f"n_normal={n_normal})"
        ),
        metadata={"alpha": alpha, "delta": delta, "n_normal": n_normal},
    )


def build_normal_collar_field_3d(
    boundary: BoundaryMesh3D,
    g_boundary: np.ndarray,
    *,
    alpha: float,
    delta: float,
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> SingularField:
    """Wrap :func:`normal_collar_collapse_3d` as a :class:`SingularField`."""
    if boundary.mean_curvature is None or boundary.gauss_curvature is None:
        raise ValueError(
            "boundary.mean_curvature and boundary.gauss_curvature must be "
            "provided for 3D normal-collar collapse."
        )
    g_b = np.asarray(g_boundary, dtype=np.float64).copy()
    h_mean = np.asarray(boundary.mean_curvature, dtype=np.float64).copy()
    k_gauss = np.asarray(boundary.gauss_curvature, dtype=np.float64).copy()

    def _eval(targets: np.ndarray) -> np.ndarray:
        return normal_collar_collapse_3d(
            targets,
            boundary.points,
            boundary.normals,
            boundary.weights,
            g_b,
            alpha=alpha,
            delta=delta,
            mean_curvature=h_mean,
            gauss_curvature=k_gauss,
            cutoff_fn=cutoff_fn,
            n_normal=n_normal,
        )

    return SingularField(
        ndim=3,
        kind="normal_collar_collapse",
        eval_fn=_eval,
        n_boundary_nodes=boundary.points.shape[0],
        description=(
            f"3D normal-collar collapse (alpha={alpha}, delta={delta}, "
            f"n_normal={n_normal})"
        ),
        metadata={"alpha": alpha, "delta": delta, "n_normal": n_normal},
    )
