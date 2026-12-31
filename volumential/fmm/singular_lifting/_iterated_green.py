# SPDX-License-Identifier: MIT
"""Mechanism 1: Exact iterated-kernel Green lifting operators (2D & 3D)."""

from __future__ import annotations

import numpy as np

from volumential.fmm.singular_lifting._kernels import helmholtz_iterated_kernel_3d
from volumential.fmm.singular_lifting._types import (
    BoundaryMesh2D,
    BoundaryMesh3D,
    SingularField,
    _as_points,
    _safe_log_s,
)


def _iterated_green_lift_impl(
    ndim: int,
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    kernel: str = "laplace",
    wavenumber: complex | float = 0.0,
) -> np.ndarray:
    """Dimension-generic iterated-kernel Green lifting onto the boundary."""
    x = _as_points(targets, ndim)
    y = _as_points(boundary_points, ndim)
    n_vec = _as_points(boundary_normals, ndim)
    wts = np.asarray(boundary_weights, dtype=np.float64)
    w_val, dn_w = np.asarray(w_boundary), np.asarray(dn_w_boundary)

    diff = y[None, :, :] - x[:, None, :]
    s = np.sum(diff * diff, axis=-1)
    n_dot_d = np.sum(diff * n_vec[None, :, :], axis=-1)

    if ndim == 2:
        ls = _safe_log_s(s)
        c1 = 1.0 / (16.0 * np.pi)
        h_val = c1 * s * (ls - 2.0)
        dn_h = np.where(s > 0.0, (2.0 * c1) * (ls - 1.0) * n_dot_d, 0.0)
    else:
        r = np.sqrt(s)
        inv_r = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
        if kernel == "laplace":
            h_val = -r / (8.0 * np.pi)
            dn_h = (-1.0 / (8.0 * np.pi)) * inv_r * n_dot_d
        elif kernel == "helmholtz":
            h_val, dh_dr = helmholtz_iterated_kernel_3d(r, wavenumber)
            dn_h = dh_dr * inv_r * n_dot_d
        else:
            raise ValueError(
                f"Unsupported kernel {kernel!r}; expected 'laplace' or 'helmholtz'."
            )

    return (dn_h * w_val[None, :] - h_val * dn_w[None, :]) @ wts


def iterated_green_lift_2d(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
) -> np.ndarray:
    """Lift a 2D Laplace volume potential of a harmonic field onto the boundary."""
    return _iterated_green_lift_impl(
        2,
        targets,
        boundary_points,
        boundary_normals,
        boundary_weights,
        w_boundary,
        dn_w_boundary,
    )


def iterated_green_lift_3d(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    kernel: str = "laplace",
    wavenumber: complex | float = 0.0,
) -> np.ndarray:
    """Lift a 3D Laplace/Helmholtz volume potential onto :math:`\\partial\\Omega`."""
    return _iterated_green_lift_impl(
        3,
        targets,
        boundary_points,
        boundary_normals,
        boundary_weights,
        w_boundary,
        dn_w_boundary,
        kernel=kernel,
        wavenumber=wavenumber,
    )


def build_iterated_green_lift_field_2d(
    boundary: BoundaryMesh2D,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    description: str = "2D Laplace iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_2d` as a :class:`SingularField`."""
    w_b, dn_w_b = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    return SingularField(
        ndim=2,
        kind="iterated_green_lift",
        eval_fn=lambda t: iterated_green_lift_2d(
            t, boundary.points, boundary.normals, boundary.weights, w_b, dn_w_b
        ),
        n_boundary_nodes=boundary.points.shape[0],
        description=description,
        metadata={"kernel": "laplace"},
    )


def build_iterated_green_lift_field_3d(
    boundary: BoundaryMesh3D,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    kernel: str = "laplace",
    wavenumber: complex | float = 0.0,
    description: str = "3D iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_3d` as a :class:`SingularField`."""
    w_b, dn_w_b = np.asarray(w_boundary).copy(), np.asarray(dn_w_boundary).copy()
    return SingularField(
        ndim=3,
        kind="iterated_green_lift",
        eval_fn=lambda t: iterated_green_lift_3d(
            t,
            boundary.points,
            boundary.normals,
            boundary.weights,
            w_b,
            dn_w_b,
            kernel=kernel,
            wavenumber=wavenumber,
        ),
        n_boundary_nodes=boundary.points.shape[0],
        description=description,
        metadata={"kernel": kernel, "wavenumber": wavenumber},
    )
