# SPDX-License-Identifier: MIT
"""Mechanism 1: Exact iterated-kernel Green lifting operators (2D & 3D)."""

from __future__ import annotations

import numpy as np

from volumential.fmm.singular_lifting._kernels import (
    helmholtz_iterated_kernel_3d,
)
from volumential.fmm.singular_lifting._types import (
    BoundaryMesh2D,
    BoundaryMesh3D,
    SingularField,
    _as_points,
    _safe_log_s,
)


# ---------------------------------------------------------------------------
# Mechanism 1: Exact Iterated-Kernel Green Lifting (2D & 3D)
# ---------------------------------------------------------------------------


def iterated_green_lift_2d(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
) -> np.ndarray:
    """Lift a 2D Laplace volume potential of a harmonic field onto the boundary.

    For any function :math:`w` satisfying :math:`\\Delta w = 0` in
    :math:`\\Omega \\subset \\mathbb{R}^2` (including corner-singular fields
    such as :math:`r^{2/3}\\sin(\\frac{2}{3}\\theta)`), evaluates

    .. math::

        \\int_\\Omega G_{2\\mathrm{D}}(x - y)\\,w(y)\\,dy
        = \\int_{\\partial\\Omega}
          \\Big(\\partial_{n_y} H_{2\\mathrm{D}}(x - y)\\,w(y)
          - H_{2\\mathrm{D}}(x - y)\\,\\partial_n w(y)\\Big)\\,dS_y

    with zero volume quadrature and no interior singularity at :math:`y = x`.

    Parameters
    ----------
    targets : numpy.ndarray
        Target evaluation points of shape ``(n_targets, 2)``.
    boundary_points : numpy.ndarray
        Boundary quadrature points of shape ``(n_boundary, 2)``.
    boundary_normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_boundary, 2)``.
    boundary_weights : numpy.ndarray
        Boundary arc-length quadrature weights of shape ``(n_boundary,)``.
    w_boundary : numpy.ndarray
        Dirichlet trace :math:`w|_{\\partial\\Omega}` of shape ``(n_boundary,)``.
    dn_w_boundary : numpy.ndarray
        Outward Neumann trace :math:`\\partial_n w|_{\\partial\\Omega}` of shape
        ``(n_boundary,)``.

    Returns
    -------
    numpy.ndarray
        Volume potential values at *targets*, shape ``(n_targets,)``.
    """
    x = _as_points(targets, 2)
    y = _as_points(boundary_points, 2)
    n_vec = _as_points(boundary_normals, 2)
    wts = np.asarray(boundary_weights, dtype=np.float64)
    w_val = np.asarray(w_boundary)
    dn_w = np.asarray(dn_w_boundary)

    # d[i, j, :] = y[j] - x[i]
    diff = y[None, :, :] - x[:, None, :]
    s = np.sum(diff * diff, axis=-1)
    n_dot_d = np.sum(diff * n_vec[None, :, :], axis=-1)

    log_s = _safe_log_s(s)
    c1 = 1.0 / (16.0 * np.pi)
    h_val = c1 * s * (log_s - 2.0)
    # nabla_y H(y - x) = 2 f1'(s) (y - x) = (log(s) - 1) / (8 pi) * (y - x)
    dn_h = np.where(s > 0.0, (2.0 * c1) * (log_s - 1.0) * n_dot_d, 0.0)

    integrand = dn_h * w_val[None, :] - h_val * dn_w[None, :]
    return integrand @ wts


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
    """Lift a 3D Laplace or Helmholtz volume potential to :math:`\\partial\\Omega`.

    Evaluates

    .. math::

        \\int_\\Omega G(x - y)\\,w(y)\\,dy
        = \\int_{\\partial\\Omega}
          \\Big(\\partial_{n_y} H(x - y)\\,w(y)
          - H(x - y)\\,\\partial_n w(y)\\Big)\\,dS_y

    for any field :math:`w` satisfying :math:`\\Delta w = 0` (when
    ``kernel="laplace"``) or :math:`(\\Delta + k^2) w = 0` (when
    ``kernel="helmholtz"``).

    Parameters
    ----------
    targets : numpy.ndarray
        Target evaluation points of shape ``(n_targets, 3)``.
    boundary_points : numpy.ndarray
        Boundary quadrature points of shape ``(n_boundary, 3)``.
    boundary_normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_boundary, 3)``.
    boundary_weights : numpy.ndarray
        Surface-area quadrature weights of shape ``(n_boundary,)``.
    w_boundary : numpy.ndarray
        Dirichlet trace :math:`w|_{\\partial\\Omega}` of shape ``(n_boundary,)``.
    dn_w_boundary : numpy.ndarray
        Outward Neumann trace :math:`\\partial_n w|_{\\partial\\Omega}` of shape
        ``(n_boundary,)``.
    kernel : str
        PDE kernel family: ``"laplace"`` (default) or ``"helmholtz"``.
    wavenumber : complex or float
        Helmholtz wavenumber :math:`k` (required when ``kernel="helmholtz"``).

    Returns
    -------
    numpy.ndarray
        Volume potential values at *targets*, shape ``(n_targets,)``.
    """
    x = _as_points(targets, 3)
    y = _as_points(boundary_points, 3)
    n_vec = _as_points(boundary_normals, 3)
    wts = np.asarray(boundary_weights, dtype=np.float64)
    w_val = np.asarray(w_boundary)
    dn_w = np.asarray(dn_w_boundary)

    diff = y[None, :, :] - x[:, None, :]
    r = np.sqrt(np.sum(diff * diff, axis=-1))
    n_dot_d = np.sum(diff * n_vec[None, :, :], axis=-1)
    inv_r = np.zeros_like(r)
    mask = r > 0.0
    inv_r[mask] = 1.0 / r[mask]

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

    integrand = dn_h * w_val[None, :] - h_val * dn_w[None, :]
    return integrand @ wts


def build_iterated_green_lift_field_2d(
    boundary: BoundaryMesh2D,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    description: str = "2D Laplace iterated-kernel Green lift",
) -> SingularField:
    """Wrap :func:`iterated_green_lift_2d` as a :class:`SingularField`."""
    w_b = np.asarray(w_boundary).copy()
    dn_w_b = np.asarray(dn_w_boundary).copy()

    def _eval(targets: np.ndarray) -> np.ndarray:
        return iterated_green_lift_2d(
            targets,
            boundary.points,
            boundary.normals,
            boundary.weights,
            w_b,
            dn_w_b,
        )

    return SingularField(
        ndim=2,
        kind="iterated_green_lift",
        eval_fn=_eval,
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
    w_b = np.asarray(w_boundary).copy()
    dn_w_b = np.asarray(dn_w_boundary).copy()

    def _eval(targets: np.ndarray) -> np.ndarray:
        return iterated_green_lift_3d(
            targets,
            boundary.points,
            boundary.normals,
            boundary.weights,
            w_b,
            dn_w_b,
            kernel=kernel,
            wavenumber=wavenumber,
        )

    return SingularField(
        ndim=3,
        kind="iterated_green_lift",
        eval_fn=_eval,
        n_boundary_nodes=boundary.points.shape[0],
        description=description,
        metadata={"kernel": kernel, "wavenumber": wavenumber},
    )
