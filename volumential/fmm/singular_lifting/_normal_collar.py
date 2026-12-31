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


def _normal_collar_collapse_impl(
    ndim: int,
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    g_boundary: np.ndarray,
    *,
    alpha: float,
    delta: float,
    jac_fn: Callable[[float], np.ndarray],
    cutoff_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_normal: int = 16,
) -> np.ndarray:
    """Dimension-generic Gauss--Jacobi normal-collar scale collapse."""
    if alpha <= -1.0:
        raise ValueError(f"alpha must be > -1 for integrability, got {alpha}.")
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}.")

    x = _as_points(targets, ndim)
    y_b, n_b = _as_points(boundary_points, ndim), _as_points(boundary_normals, ndim)
    gw = np.asarray(g_boundary, dtype=np.float64) * np.asarray(
        boundary_weights, dtype=np.float64
    )

    t_nodes, t_weights = roots_jacobi(n_normal, 0.0, float(alpha))
    tau = 0.5 * (1.0 + t_nodes)
    chi = (
        np.ones_like(tau)
        if cutoff_fn is None
        else np.asarray(cutoff_fn(tau), dtype=np.float64)
    )
    base_w = ((0.5 * delta) ** (alpha + 1.0)) * t_weights * chi

    out = np.zeros(x.shape[0], dtype=np.float64)
    for dk, wk in zip(delta * tau, base_w, strict=True):
        diff = (y_b - dk * n_b)[None, :, :] - x[:, None, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        g_kern = (
            (1.0 / (2.0 * np.pi)) * np.log(r)
            if ndim == 2
            else -1.0 / (4.0 * np.pi * r)
        )
        out += wk * (g_kern @ (jac_fn(float(dk)) * gw))
    return out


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
    """Collapse a 2D boundary-cusp collar volume integral onto the boundary."""
    y_b = _as_points(boundary_points, 2)
    kappa = np.broadcast_to(
        np.asarray(curvatures, dtype=np.float64), (y_b.shape[0],)
    )
    return _normal_collar_collapse_impl(
        2,
        targets,
        y_b,
        boundary_normals,
        boundary_weights,
        g_boundary,
        alpha=alpha,
        delta=delta,
        jac_fn=lambda dk: 1.0 - kappa * dk,
        cutoff_fn=cutoff_fn,
        n_normal=n_normal,
    )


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
    """Collapse a 3D boundary-cusp collar volume integral onto the boundary."""
    y_b = _as_points(boundary_points, 3)
    h_mean = np.broadcast_to(
        np.asarray(mean_curvature, dtype=np.float64), (y_b.shape[0],)
    )
    k_gauss = np.broadcast_to(
        np.asarray(gauss_curvature, dtype=np.float64), (y_b.shape[0],)
    )
    return _normal_collar_collapse_impl(
        3,
        targets,
        y_b,
        boundary_normals,
        boundary_weights,
        g_boundary,
        alpha=alpha,
        delta=delta,
        jac_fn=lambda dk: 1.0 - 2.0 * h_mean * dk + k_gauss * (dk * dk),
        cutoff_fn=cutoff_fn,
        n_normal=n_normal,
    )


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
    g_b, curv = (
        np.asarray(g_boundary, dtype=np.float64).copy(),
        np.asarray(boundary.curvatures, dtype=np.float64).copy(),
    )
    return SingularField(
        ndim=2,
        kind="normal_collar_collapse",
        eval_fn=lambda t: normal_collar_collapse_2d(
            t,
            boundary.points,
            boundary.normals,
            boundary.weights,
            g_b,
            alpha=alpha,
            delta=delta,
            curvatures=curv,
            cutoff_fn=cutoff_fn,
            n_normal=n_normal,
        ),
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
    hm, kg = (
        np.asarray(boundary.mean_curvature, dtype=np.float64).copy(),
        np.asarray(boundary.gauss_curvature, dtype=np.float64).copy(),
    )
    return SingularField(
        ndim=3,
        kind="normal_collar_collapse",
        eval_fn=lambda t: normal_collar_collapse_3d(
            t,
            boundary.points,
            boundary.normals,
            boundary.weights,
            g_b,
            alpha=alpha,
            delta=delta,
            mean_curvature=hm,
            gauss_curvature=kg,
            cutoff_fn=cutoff_fn,
            n_normal=n_normal,
        ),
        n_boundary_nodes=boundary.points.shape[0],
        description=(
            f"3D normal-collar collapse (alpha={alpha}, delta={delta}, "
            f"n_normal={n_normal})"
        ),
        metadata={"alpha": alpha, "delta": delta, "n_normal": n_normal},
    )
