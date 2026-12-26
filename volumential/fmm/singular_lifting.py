# SPDX-License-Identifier: MIT
"""Composite ``BoxField ⊕ SingularField`` singular-volume lifting operators.

Implements three volume-singularity elimination mechanisms that achieve
high-order accuracy on coarse uniform box meshes with zero volume grading:

1. **Iterated-Kernel Green Lifting** (:func:`iterated_green_lift_2d`,
   :func:`iterated_green_lift_3d`): lifts volume potentials
   :math:`\\int_\\Omega G(x-y)\\,w(y)\\,dy` of PDE-homogeneous (possibly
   corner-singular) fields :math:`\\mathcal{L}w = 0` purely onto
   :math:`\\partial\\Omega` via the iterated kernel :math:`\\mathcal{L}H = G`,
   requiring only boundary traces :math:`(w, \\partial_n w)` and no knowledge
   of the corner singularity exponent.
2. **Variable-Coefficient Corner Peeling**
   (:func:`peel_variable_coeff_corner`): splits a Lippmann--Schwinger
   product :math:`c(y) w(y)` around a corner :math:`x_*` into Taylor terms
   :math:`P_m(y) w(y)` lifted exactly to :math:`\\partial\\Omega` via
   polyharmonic kernels :math:`H^{(1)}, H^{(2)}, H^{(3)}` and a smoother
   remainder :math:`(c(y) - P_m(y)) w(y)` integrated on an ungraded uniform
   box mesh.
3. **Normal-Collar Scale Collapse** (:func:`normal_collar_collapse_2d`,
   :func:`normal_collar_collapse_3d`): collapses boundary-cusp volume
   densities :math:`f(x) = d(x)^\\alpha g(s) \\chi(d/\\delta)` (for any
   :math:`\\alpha > -1`, including :math:`\\alpha = -1/2` and
   :math:`\\alpha = +1/2`) along the normal coordinate :math:`d \\in [0, \\delta]`
   via Gauss--Jacobi quadrature directly into a smooth boundary layer
   potential on :math:`\\partial\\Omega`.

Sign convention
---------------
All free-space Green's functions follow the PDE convention
:math:`\\mathcal{L} G = \\delta`:

- 2D Laplace (:math:`\\mathcal{L} = \\Delta`):
  :math:`G(r) = \\frac{1}{2\\pi}\\log r`,
  :math:`H^{(1)}(r) = \\frac{r^2}{8\\pi}(\\log r - 1)`.
- 3D Laplace (:math:`\\mathcal{L} = \\Delta`):
  :math:`G(r) = -\\frac{1}{4\\pi r}`,
  :math:`H^{(1)}(r) = -\\frac{r}{8\\pi}`.
- 3D Helmholtz (:math:`\\mathcal{L} = \\Delta + k^2`):
  :math:`G_k(r) = -\\frac{e^{ikr}}{4\\pi r}`,
  :math:`H_k(r) = \\frac{i e^{ikr}}{8\\pi k}`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_jacobi


# ---------------------------------------------------------------------------
# CompositeField data model: u = u_box (+) u_sing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxField:
    """Smooth volume-box component :math:`u_{\\mathrm{box}}` of a composite field.

    Parameters
    ----------
    ndim : int
        Spatial dimension (2 or 3).
    eval_fn : collections.abc.Callable
        Function mapping an array of targets with shape ``(n_targets, ndim)``
        to an array of field values with shape ``(n_targets,)``.
    n_boxes : int
        Number of uniform (ungraded) volume boxes.
    order : int
        Tensor-product polynomial order per box.
    description : str
        Human-readable summary of the volume component.
    metadata : dict
        Extra diagnostics (such as box mesh spacing or remainder norms).
    """

    ndim: int
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boxes: int = 0
    order: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the smooth volume component at *targets*."""
        pts = _as_points(targets, self.ndim)
        return np.asarray(self.eval_fn(pts))


@dataclass(frozen=True)
class SingularField:
    """Singular lifted or collapsed component :math:`u_{\\mathrm{sing}}`.

    Parameters
    ----------
    ndim : int
        Spatial dimension (2 or 3).
    kind : str
        Mechanism identifier (e.g. ``"iterated_green_lift"``,
        ``"variable_coeff_peel"``, ``"normal_collar_collapse"``).
    eval_fn : collections.abc.Callable
        Function mapping an array of targets with shape ``(n_targets, ndim)``
        to an array of field values with shape ``(n_targets,)``.
    n_boundary_nodes : int
        Number of boundary quadrature nodes used by the singular lift.
    description : str
        Human-readable summary of the singular representation.
    metadata : dict
        Extra diagnostics (peel order, cusp exponent, etc.).
    """

    ndim: int
    kind: str
    eval_fn: Callable[[np.ndarray], np.ndarray]
    n_boundary_nodes: int = 0
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the singular component at *targets*."""
        pts = _as_points(targets, self.ndim)
        return np.asarray(self.eval_fn(pts))


@dataclass(frozen=True)
class CompositeField:
    """Direct-sum field :math:`u = u_{\\mathrm{box}} \\oplus u_{\\mathrm{sing}}`.

    Combines an ungraded smooth volume representation :attr:`box_field` with
    a boundary-lifted or scale-collapsed singular representation
    :attr:`singular_field`. Either component may be ``None`` (for example,
    pure harmonic lifting has ``box_field=None``) or may also be provided as a
    plain array or callable for lightweight prototyping.

    Parameters
    ----------
    box_field : BoxField or numpy.ndarray or None
        Smooth volume component :math:`u_{\\mathrm{box}}` (may also be a
        callable).
    singular_field : SingularField or numpy.ndarray or None
        Singular component :math:`u_{\\mathrm{sing}}` (may also be a
        callable).
    """

    box_field: BoxField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    singular_field: (
        SingularField | Callable[[np.ndarray], np.ndarray] | np.ndarray | None
    )

    def _eval_part(
        self,
        part: BoxField | SingularField | Callable[[np.ndarray], np.ndarray]
        | np.ndarray | None,
        targets: np.ndarray,
    ) -> np.ndarray | None:
        if part is None:
            return None
        if isinstance(part, (BoxField, SingularField)):
            return part.evaluate(targets)
        if callable(part):
            return np.asarray(part(targets))
        return np.asarray(part)

    def evaluate_components(
        self, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_box, u_sing)`` separately at *targets*."""
        pts = np.asarray(targets, dtype=np.float64)
        n_tgt = pts.shape[0] if pts.ndim >= 2 else 1
        u_box = self._eval_part(self.box_field, pts)
        u_sing = self._eval_part(self.singular_field, pts)
        if u_box is None and u_sing is None:
            zeros = np.zeros(n_tgt, dtype=np.float64)
            return zeros, zeros.copy()
        if u_box is None:
            assert u_sing is not None
            u_box = np.zeros_like(u_sing)
        if u_sing is None:
            u_sing = np.zeros_like(u_box)
        return u_box, u_sing

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate :math:`u_{\\mathrm{box}} + u_{\\mathrm{sing}}` at *targets*."""
        u_box, u_sing = self.evaluate_components(targets)
        return u_box + u_sing

    def summary(self) -> dict[str, Any]:
        """Return a structured summary of box and singular field metadata."""
        return {
            "has_box_field": self.box_field is not None,
            "has_singular_field": self.singular_field is not None,
            "n_boxes": (
                self.box_field.n_boxes
                if isinstance(self.box_field, BoxField)
                else 0
            ),
            "box_order": (
                self.box_field.order
                if isinstance(self.box_field, BoxField)
                else 0
            ),
            "n_boundary_nodes": (
                self.singular_field.n_boundary_nodes
                if isinstance(self.singular_field, SingularField)
                else 0
            ),
            "singular_kind": (
                self.singular_field.kind
                if isinstance(self.singular_field, SingularField)
                else None
            ),
            "zero_volume_grading": True,
        }


@dataclass(frozen=True)
class BoundaryMesh2D:
    """Quadrature discretization of a 2D closed curve :math:`\\partial\\Omega`.

    Parameters
    ----------
    points : numpy.ndarray
        Boundary quadrature nodes of shape ``(n_nodes, 2)``.
    normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_nodes, 2)``.
    weights : numpy.ndarray
        Arc-length quadrature weights of shape ``(n_nodes,)``.
    curvatures : numpy.ndarray or None
        Signed inward curvature :math:`\\kappa` (``1 / R`` for a disk of
        radius ``R``) of shape ``(n_nodes,)``, used for normal-collar Jacobian
        factors :math:`J(d) = 1 - \\kappa d`.
    """

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    curvatures: np.ndarray | None = None


@dataclass(frozen=True)
class BoundaryMesh3D:
    """Quadrature discretization of a 3D closed surface :math:`\\partial\\Omega`.

    Parameters
    ----------
    points : numpy.ndarray
        Boundary quadrature nodes of shape ``(n_nodes, 3)``.
    normals : numpy.ndarray
        Outward unit normal vectors of shape ``(n_nodes, 3)``.
    weights : numpy.ndarray
        Surface-area quadrature weights of shape ``(n_nodes,)``.
    mean_curvature : numpy.ndarray or None
        Mean curvature :math:`H_{\\mathrm{mean}} = (\\kappa_1 + \\kappa_2)/2`
        (``1 / R`` for a sphere of radius ``R``) of shape ``(n_nodes,)``.
    gauss_curvature : numpy.ndarray or None
        Gaussian curvature :math:`K_{\\mathrm{gauss}} = \\kappa_1 \\kappa_2`
        (``1 / R**2`` for a sphere of radius ``R``) of shape ``(n_nodes,)``.
    """

    points: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    mean_curvature: np.ndarray | None = None
    gauss_curvature: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Internal geometry & validation helpers
# ---------------------------------------------------------------------------


def _as_points(arr: np.ndarray, ndim: int) -> np.ndarray:
    """Normalize point coordinates to a float64 array of shape ``(n, ndim)``."""
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape[0] != ndim:
            raise ValueError(
                f"Expected point with {ndim} coordinates, got shape {pts.shape}."
            )
        return pts.reshape(1, ndim)
    if pts.ndim != 2 or pts.shape[1] != ndim:
        raise ValueError(
            f"Expected points of shape (n, {ndim}), got shape {pts.shape}."
        )
    return pts


def _safe_log_s(s: np.ndarray) -> np.ndarray:
    """Compute ``log(s)`` safely with 0 where ``s == 0``."""
    out = np.zeros_like(s, dtype=np.float64)
    mask = s > 0.0
    out[mask] = np.log(s[mask])
    return out


# ---------------------------------------------------------------------------
# Free-space Green's functions and polyharmonic / iterated kernels
# ---------------------------------------------------------------------------


def laplace_green_2d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 2D Laplace Green's function :math:`G(r) = \\frac{1}{2\\pi}\\log r`.

    Satisfies :math:`\\Delta G = \\delta` in :math:`\\mathbb{R}^2`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    return (1.0 / (2.0 * np.pi)) * np.log(r_arr)


def laplace_iterated_kernel_2d(
    r: np.ndarray | float, order: int = 1
) -> np.ndarray:
    """Evaluate 2D polyharmonic iterated kernel :math:`H^{(m)}(r)`.

    Satisfies :math:`\\Delta H^{(m)} = H^{(m-1)}` with
    :math:`H^{(0)}(r) = G_{2\\mathrm{D}}(r) = \\frac{1}{2\\pi}\\log r`:

    .. math::

        H^{(m)}(r) = \\frac{r^{2m}}{2\\pi\\,4^m (m!)^2}
                     \\left(\\log r - \\mathcal{H}_m\\right),

    where :math:`\\mathcal{H}_m = \\sum_{j=1}^m 1/j` is the *m*-th harmonic
    number.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    r_arr = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_2d(r_arr)
    harmonic_num = sum(1.0 / j for j in range(1, order + 1))
    denom = 2.0 * np.pi * (4.0**order) * (math.factorial(order) ** 2)
    out = np.zeros_like(r_arr, dtype=np.float64)
    mask = r_arr > 0.0
    rm = r_arr[mask]
    out[mask] = (rm ** (2 * order) / denom) * (np.log(rm) - harmonic_num)
    return out


def laplace_green_3d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 3D Laplace Green's function :math:`G(r) = -\\frac{1}{4\\pi r}`.

    Satisfies :math:`\\Delta G = \\delta` in :math:`\\mathbb{R}^3`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    return -1.0 / (4.0 * np.pi * r_arr)


def laplace_iterated_kernel_3d(
    r: np.ndarray | float, order: int = 1
) -> np.ndarray:
    """Evaluate 3D polyharmonic iterated kernel :math:`H^{(m)}(r)`.

    Satisfies :math:`\\Delta H^{(m)} = H^{(m-1)}` with
    :math:`H^{(0)}(r) = G_{3\\mathrm{D}}(r) = -\\frac{1}{4\\pi r}`:

    .. math::

        H^{(m)}(r) = -\\frac{r^{2m - 1}}{4\\pi\\,(2m)!}.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    r_arr = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_3d(r_arr)
    denom = 4.0 * np.pi * math.factorial(2 * order)
    return -(r_arr ** (2 * order - 1)) / denom


def helmholtz_green_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> np.ndarray:
    """Evaluate 3D Helmholtz Green's function :math:`G_k(r) = -e^{ikr}/(4\\pi r)`.

    Satisfies :math:`(\\Delta + k^2) G_k = \\delta` in :math:`\\mathbb{R}^3`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    k = complex(wavenumber)
    return -np.exp(1j * k * r_arr) / (4.0 * np.pi * r_arr)


def helmholtz_iterated_kernel_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Helmholtz iterated kernel :math:`H_k(r)` and :math:`H_k'(r)`.

    For :math:`k \\neq 0`,

    .. math::

        H_k(r) = \\frac{i e^{ikr}}{8\\pi k}, \\qquad
        H_k'(r) = -\\frac{e^{ikr}}{8\\pi},

    satisfies :math:`(\\Delta + k^2) H_k = G_k = -\\frac{e^{ikr}}{4\\pi r}`
    everywhere in :math:`\\mathbb{R}^3`.

    Returns
    -------
    h_val : numpy.ndarray
        Values of :math:`H_k(r)`.
    dh_dr : numpy.ndarray
        Radial derivative :math:`H_k'(r)`.
    """
    k = complex(wavenumber)
    if k == 0.0:
        raise ValueError("wavenumber must be nonzero for Helmholtz kernel.")
    r_arr = np.asarray(r, dtype=np.float64)
    exp_ikr = np.exp(1j * k * r_arr)
    h_val = (1j / (8.0 * np.pi * k)) * exp_ikr
    dh_dr = (-1.0 / (8.0 * np.pi)) * exp_ikr
    return h_val, dh_dr


def _polyharmonic_radial_jet_2d(
    s: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{2\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    log_s = _safe_log_s(s)
    c1 = 1.0 / (16.0 * np.pi)
    c2 = 1.0 / (256.0 * np.pi)
    c3 = 1.0 / (9216.0 * np.pi)

    f1 = c1 * s * (log_s - 2.0)
    f1_p = np.where(s > 0.0, c1 * (log_s - 1.0), 0.0)

    f2 = c2 * (s**2) * (log_s - 3.0)
    f2_p = c2 * s * (2.0 * log_s - 5.0)
    f2_pp = np.where(s > 0.0, c2 * (2.0 * log_s - 3.0), 0.0)

    f3_p = c3 * (s**2) * (3.0 * log_s - 10.0)
    f3_pp = c3 * s * (6.0 * log_s - 17.0)
    f3_ppp = np.where(s > 0.0, c3 * (6.0 * log_s - 11.0), 0.0)

    return {
        "f1": f1,
        "f1_p": f1_p,
        "f2": f2,
        "f2_p": f2_p,
        "f2_pp": f2_pp,
        "f3_p": f3_p,
        "f3_pp": f3_pp,
        "f3_ppp": f3_ppp,
    }


def _polyharmonic_radial_jet_3d(
    s: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{3\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    r = np.sqrt(s)
    inv_r = np.zeros_like(r)
    mask = r > 0.0
    inv_r[mask] = 1.0 / r[mask]

    f1 = -r / (8.0 * np.pi)
    f1_p = -inv_r / (16.0 * np.pi)

    f2 = -(r**3) / (96.0 * np.pi)
    f2_p = -r / (64.0 * np.pi)
    f2_pp = -inv_r / (128.0 * np.pi)

    f3_p = -(r**3) / (1152.0 * np.pi)
    f3_pp = -r / (768.0 * np.pi)
    f3_ppp = -inv_r / (1536.0 * np.pi)

    return {
        "f1": f1,
        "f1_p": f1_p,
        "f2": f2,
        "f2_p": f2_p,
        "f2_pp": f2_pp,
        "f3_p": f3_p,
        "f3_pp": f3_pp,
        "f3_ppp": f3_ppp,
    }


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


# ---------------------------------------------------------------------------
# Mechanism 2: Variable-Coefficient Corner Peeling (Polyharmonic Almansi Lift)
# ---------------------------------------------------------------------------


def polyharmonic_polynomial_lift_kernel(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    *,
    corner: np.ndarray,
    c0: float = 0.0,
    c1: np.ndarray | None = None,
    q_mat: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate lifting kernel :math:`K(x, y)` and :math:`\\partial_{n_y} K(x, y)`.

    Constructs the exact polyharmonic lifting kernel satisfying

    .. math::

        \\Delta_y K(x, y)
        = \\big(c_0 + c_1 \\cdot \\xi + \\xi^T Q \\xi\\big)\\,G(x - y),
        \\qquad \\xi = y - x_*,

    in 2D or 3D, where :math:`Q = Q^T = \\frac{1}{2}\\nabla^2 c(x_*)`.
    Applying Green's second identity to :math:`K` and any harmonic field
    :math:`w` (:math:`\\Delta w = 0`) lifts the entire polynomial-weighted
    product :math:`P_2(y) w(y)` onto :math:`\\partial\\Omega` using only
    :math:`(w, \\partial_n w)` on :math:`\\partial\\Omega`.

    Parameters
    ----------
    targets : numpy.ndarray
        Target points of shape ``(n_targets, ndim)``.
    boundary_points : numpy.ndarray
        Boundary points of shape ``(n_boundary, ndim)``.
    boundary_normals : numpy.ndarray
        Outward unit normals of shape ``(n_boundary, ndim)``.
    corner : numpy.ndarray
        Expansion center :math:`x_*` of shape ``(ndim,)``.
    c0 : float
        Constant Taylor coefficient :math:`c(x_*)`.
    c1 : numpy.ndarray or None
        Linear Taylor coefficient :math:`\\nabla c(x_*)` of shape ``(ndim,)``.
    q_mat : numpy.ndarray or None
        Symmetric quadratic matrix :math:`Q = \\frac{1}{2}\\nabla^2 c(x_*)`
        of shape ``(ndim, ndim)``.

    Returns
    -------
    k_val : numpy.ndarray
        Kernel values :math:`K(x_i, y_j)` of shape ``(n_targets, n_boundary)``.
    dn_k : numpy.ndarray
        Outward normal derivatives :math:`\\partial_{n_y} K(x_i, y_j)` of
        shape ``(n_targets, n_boundary)``.
    """
    ndim = boundary_points.shape[1]
    if ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D points, got ndim={ndim}.")

    x = _as_points(targets, ndim)
    y = _as_points(boundary_points, ndim)
    n_vec = _as_points(boundary_normals, ndim)
    x_star = np.asarray(corner, dtype=np.float64).reshape(ndim)

    diff = y[None, :, :] - x[:, None, :]  # (nt, nb, d)
    s = np.sum(diff * diff, axis=-1)  # (nt, nb)
    n_dot_d = np.sum(diff * n_vec[None, :, :], axis=-1)  # (nt, nb)
    xi = y - x_star[None, :]  # (nb, d)

    jet = (
        _polyharmonic_radial_jet_2d(s)
        if ndim == 2
        else _polyharmonic_radial_jet_3d(s)
    )
    f1 = jet["f1"]
    f1_p = jet["f1_p"]
    f2 = jet["f2"]
    f2_p = jet["f2_p"]
    f2_pp = jet["f2_pp"]
    f3_p = jet["f3_p"]
    f3_pp = jet["f3_pp"]
    f3_ppp = jet["f3_ppp"]

    k_val = float(c0) * f1
    dn_k = (2.0 * float(c0)) * f1_p * n_dot_d

    if c1 is not None:
        c1_vec = np.asarray(c1, dtype=np.float64).reshape(ndim)
        c1_dot_xi = xi @ c1_vec  # (nb,)
        c1_dot_n = n_vec @ c1_vec  # (nb,)
        c1_dot_d = np.einsum("ijk,k->ij", diff, c1_vec)  # (nt, nb)

        k_val = k_val + c1_dot_xi[None, :] * f1 - 4.0 * f2_p * c1_dot_d
        dn_k = (
            dn_k
            + (f1 - 4.0 * f2_p) * c1_dot_n[None, :]
            + (2.0 * f1_p * c1_dot_xi[None, :] - 8.0 * f2_pp * c1_dot_d)
            * n_dot_d
        )

    if q_mat is not None:
        q = np.asarray(q_mat, dtype=np.float64).reshape(ndim, ndim)
        q = 0.5 * (q + q.T)
        tr_q = float(np.trace(q))

        q_xi = xi @ q  # (nb, d)
        xi_q_xi = np.sum(xi * q_xi, axis=-1)  # (nb,)
        n_q_xi = np.sum(n_vec * q_xi, axis=-1)  # (nb,)

        q_d = np.einsum("ijk,kl->ijl", diff, q)  # (nt, nb, d)
        xi_q_d = np.einsum("ijk,jk->ij", diff, q_xi)  # (nt, nb)
        d_q_d = np.sum(diff * q_d, axis=-1)  # (nt, nb)
        n_q_d = np.sum(n_vec[None, :, :] * q_d, axis=-1)  # (nt, nb)

        k_val = (
            k_val
            + xi_q_xi[None, :] * f1
            - 8.0 * f2_p * xi_q_d
            + tr_q * (16.0 * f3_p - 2.0 * f2)
            + 32.0 * f3_pp * d_q_d
        )
        dn_k = (
            dn_k
            + (2.0 * f1 - 8.0 * f2_p) * n_q_xi[None, :]
            + (64.0 * f3_pp - 8.0 * f2_p) * n_q_d
            + (
                2.0 * f1_p * xi_q_xi[None, :]
                - 16.0 * f2_pp * xi_q_d
                + tr_q * (32.0 * f3_pp - 4.0 * f2_p)
                + 64.0 * f3_ppp * d_q_d
            )
            * n_dot_d
        )

    return k_val, dn_k


def lift_polynomial_harmonic_product(
    targets: np.ndarray,
    boundary_points: np.ndarray,
    boundary_normals: np.ndarray,
    boundary_weights: np.ndarray,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    *,
    corner: np.ndarray,
    c0: float = 0.0,
    c1: np.ndarray | None = None,
    q_mat: np.ndarray | None = None,
) -> np.ndarray:
    """Lift :math:`\\int_\\Omega G(x-y)\\,P_2(y)\\,w(y)\\,dy` onto the boundary.

    Evaluates the exact volume potential of
    :math:`(c_0 + c_1 \\cdot (y - x_*) + (y - x_*)^T Q (y - x_*)) w(y)` for
    any harmonic function :math:`w` in 2D or 3D purely from boundary data
    :math:`(w, \\partial_n w)`.
    """
    wts = np.asarray(boundary_weights, dtype=np.float64)
    w_val = np.asarray(w_boundary)
    dn_w = np.asarray(dn_w_boundary)

    k_val, dn_k = polyharmonic_polynomial_lift_kernel(
        targets,
        boundary_points,
        boundary_normals,
        corner=corner,
        c0=c0,
        c1=c1,
        q_mat=q_mat,
    )
    integrand = dn_k * w_val[None, :] - k_val * dn_w[None, :]
    return integrand @ wts


def _estimate_taylor_2d(
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    corner: np.ndarray,
    step: float = 1e-4,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Estimate ``(c0, grad_c, 0.5 * hess_c)`` at *corner* via central stencils."""
    x0 = np.asarray(corner, dtype=np.float64).reshape(2)
    h = float(step)
    e0 = np.array([h, 0.0])
    e1 = np.array([0.0, h])
    stencil = np.array(
        [
            x0,
            x0 + e0,
            x0 - e0,
            x0 + 2.0 * e0,
            x0 - 2.0 * e0,
            x0 + e1,
            x0 - e1,
            x0 + 2.0 * e1,
            x0 - 2.0 * e1,
            x0 + e0 + e1,
            x0 + e0 - e1,
            x0 - e0 + e1,
            x0 - e0 - e1,
        ],
        dtype=np.float64,
    )
    vals = np.asarray(coeff_fn(stencil), dtype=np.float64).reshape(-1)
    c0 = float(vals[0])
    # 4th-order central first derivatives
    dc_dx = (-vals[3] + 8.0 * vals[1] - 8.0 * vals[2] + vals[4]) / (12.0 * h)
    dc_dy = (-vals[7] + 8.0 * vals[5] - 8.0 * vals[6] + vals[8]) / (12.0 * h)
    c1 = np.array([dc_dx, dc_dy], dtype=np.float64)
    # 4th-order diagonal and mixed second derivatives
    d2_xx = (
        -vals[3] + 16.0 * vals[1] - 30.0 * vals[0] + 16.0 * vals[2] - vals[4]
    ) / (12.0 * h * h)
    d2_yy = (
        -vals[7] + 16.0 * vals[5] - 30.0 * vals[0] + 16.0 * vals[6] - vals[8]
    ) / (12.0 * h * h)
    d2_xy_1 = (vals[9] - vals[10] - vals[11] + vals[12]) / (4.0 * h * h)
    stencil2 = np.array(
        [
            x0 + 2.0 * e0 + 2.0 * e1,
            x0 + 2.0 * e0 - 2.0 * e1,
            x0 - 2.0 * e0 + 2.0 * e1,
            x0 - 2.0 * e0 - 2.0 * e1,
        ],
        dtype=np.float64,
    )
    v2 = np.asarray(coeff_fn(stencil2), dtype=np.float64).reshape(-1)
    d2_xy_2 = (v2[0] - v2[1] - v2[2] + v2[3]) / (16.0 * h * h)
    d2_xy = (4.0 * d2_xy_1 - d2_xy_2) / 3.0
    q_mat = 0.5 * np.array([[d2_xx, d2_xy], [d2_xy, d2_yy]], dtype=np.float64)
    return c0, c1, q_mat


def _barycentric_weights_1d(nodes: np.ndarray) -> np.ndarray:
    """Compute 1D barycentric Lagrange interpolation weights."""
    diff = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diff, 1.0)
    return 1.0 / np.prod(diff, axis=1)


def _lagrange_interp_matrix_1d(
    src_nodes: np.ndarray, eval_nodes: np.ndarray
) -> np.ndarray:
    """Return 1D Lagrange interpolation matrix of shape ``(len(eval), len(src))``."""
    bary = _barycentric_weights_1d(src_nodes)
    diff = eval_nodes[:, None] - src_nodes[None, :]
    exact = np.abs(diff) < 1e-14
    safe_diff = np.where(exact, 1.0, diff)
    mat = bary[None, :] / safe_diff
    mat /= np.sum(mat, axis=1, keepdims=True)
    # Fix rows where an evaluation node coincides with a source node
    hit_rows, hit_cols = np.where(exact)
    if hit_rows.size:
        mat[hit_rows, :] = 0.0
        mat[hit_rows, hit_cols] = 1.0
    return mat


def _duffy_box_log_integral_2d(
    target: np.ndarray,
    box: np.ndarray,
    box_coeffs: np.ndarray,
    gl_nodes: np.ndarray,
    *,
    n_u: int = 18,
    n_v: int = 28,
) -> float:
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` via sinh-Duffy."""
    x0, x1, y0, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])

    # Four triangles connecting target x to the four edges of the box.
    # Cubic radial mapping u = t^3 desingularizes u * log(u) to t^5 * log(t),
    # and s = d_perp * sinh(sigma) removes edge-proximity poles completely.
    t_ref, wt_ref = leggauss(n_u)
    t_pts = 0.5 * (t_ref + 1.0)
    wt_pts = 0.5 * wt_ref
    u_pts = t_pts**3
    du_dt = 3.0 * (t_pts**2)

    sig_ref, wsig_ref = leggauss(n_v)

    corners = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64
    )
    total = 0.0
    hx = 0.5 * (x1 - x0)
    cx = 0.5 * (x0 + x1)
    hy = 0.5 * (y1 - y0)
    cy = 0.5 * (y0 + y1)

    for edge_idx in range(4):
        p1 = corners[edge_idx]
        p2 = corners[(edge_idx + 1) % 4]
        edge = p2 - p1
        elen = float(np.linalg.norm(edge))
        t_hat = edge / elen
        # Outward normal for CCW box edges
        n_hat = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
        d_perp = float(np.dot(p1 - target, n_hat))
        if d_perp < 1e-15:
            continue

        s1 = float(np.dot(p1 - target, t_hat))
        s2 = float(np.dot(p2 - target, t_hat))
        sig1 = math.asinh(s1 / d_perp)
        sig2 = math.asinh(s2 / d_perp)
        sig = 0.5 * (sig2 - sig1) * sig_ref + 0.5 * (sig1 + sig2)
        wsig = 0.5 * (sig2 - sig1) * wsig_ref

        s_pts = d_perp * np.sinh(sig)
        ds_dsig = d_perp * np.cosh(sig)
        dirs = d_perp * n_hat[None, :] + s_pts[:, None] * t_hat[None, :]
        dir_norm = ds_dsig  # sqrt(d_perp^2 + s^2) = d_perp * cosh(sig)

        # Points y(u, sig) = target + u * dir(sig), shape (n_u, n_v, 2)
        y_pts = target[None, None, :] + u_pts[:, None, None] * dirs[None, :, :]
        xi = (y_pts[..., 0] - cx) / hx
        eta = (y_pts[..., 1] - cy) / hy

        mat_x = _lagrange_interp_matrix_1d(gl_nodes, xi.ravel())
        mat_y = _lagrange_interp_matrix_1d(gl_nodes, eta.ravel())
        tmp = mat_x @ box_coeffs
        f_interp = np.sum(tmp * mat_y, axis=-1).reshape(n_u, n_v)

        r = u_pts[:, None] * dir_norm[None, :]
        g_val = (1.0 / (2.0 * np.pi)) * np.log(r)
        # Area element: d_perp * (u * du_dt) * ds_dsig * dt * dsig
        jac = d_perp * (u_pts * du_dt)[:, None] * ds_dsig[None, :]
        total += float(
            np.sum(g_val * f_interp * jac * wt_pts[:, None] * wsig[None, :])
        )

    return total


def _sinh_box_log_integral_2d(
    target: np.ndarray,
    box: np.ndarray,
    box_coeffs: np.ndarray,
    gl_nodes: np.ndarray,
    *,
    n_pts: int = 24,
) -> float:
    """Integrate :math:`G_{2\\mathrm{D}}(x-y) I_{B,p}[f](y)` for near targets.

    Uses the 1D sinh substitution :math:`z = t_k + d_{\\mathrm{box}} \\sinh(\\sigma)`
    along each axis so every quadrature node stays strictly inside the box
    while clustering exponentially near the closest boundary point.
    """
    x0, x1, y0, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    tx, ty = float(target[0]), float(target[1])
    dx_out = max(x0 - tx, 0.0, tx - x1)
    dy_out = max(y0 - ty, 0.0, ty - y1)
    d_box = max(math.hypot(dx_out, dy_out), 1e-12)

    def _sinh_1d(a: float, b: float, c_tgt: float) -> tuple[np.ndarray, np.ndarray]:
        if a < c_tgt < b:
            p1, w1 = _sinh_1d(a, c_tgt, c_tgt)
            p2, w2 = _sinh_1d(c_tgt, b, c_tgt)
            return np.concatenate([p1, p2]), np.concatenate([w1, w2])
        sig1 = math.asinh((a - c_tgt) / d_box)
        sig2 = math.asinh((b - c_tgt) / d_box)
        n_use = max(n_pts, math.ceil(2.5 * abs(sig2 - sig1)))
        sr, wsr = leggauss(n_use)
        sig = 0.5 * (sig2 - sig1) * sr + 0.5 * (sig1 + sig2)
        wsig = 0.5 * (sig2 - sig1) * wsr
        pts = c_tgt + d_box * np.sinh(sig)
        wts = d_box * np.cosh(sig) * wsig
        return pts, wts

    sx, wx = _sinh_1d(x0, x1, tx)
    sy, wy = _sinh_1d(y0, y1, ty)

    cx = 0.5 * (x0 + x1)
    hx = 0.5 * (x1 - x0)
    cy = 0.5 * (y0 + y1)
    hy = 0.5 * (y1 - y0)
    mx = _lagrange_interp_matrix_1d(gl_nodes, (sx - cx) / hx)
    my = _lagrange_interp_matrix_1d(gl_nodes, (sy - cy) / hy)
    f_sub = mx @ box_coeffs @ my.T

    dx_s = sx[:, None] - tx
    dy_s = sy[None, :] - ty
    r_s = np.hypot(dx_s, dy_s)
    g_s = (1.0 / (2.0 * np.pi)) * np.log(r_s)
    return float(np.sum(g_s * f_sub * wx[:, None] * wy[None, :]))


def evaluate_uniform_box_potential_2d(
    targets: np.ndarray,
    boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray],
    *,
    box_order: int = 8,
    near_subdiv: int = 4,
    duffy_order: int = 18,
) -> np.ndarray:
    """Evaluate 2D Laplace volume potential on a uniform ungraded box mesh.

    Represents *density_fn* on each box by its tensor-product Gauss--Legendre
    interpolant :math:`I_{B,p}[f]` of order ``box_order`` and integrates
    :math:`G_{2\\mathrm{D}}(x-y)\\,I_{B,p}[f](y)` over every box using:

    - Exact Duffy polar-triangle quadrature for the box containing *x*,
    - Subdivided high-order Gauss--Legendre quadrature for colleague boxes
      within :math:`1.6 h` of *x*,
    - Direct ``box_order x box_order`` Gauss--Legendre quadrature for far
      boxes.

    This isolates pure volume-density approximation error on a uniform box
    mesh with zero near-target kernel quadrature error.

    Parameters
    ----------
    targets : numpy.ndarray
        Target coordinates of shape ``(n_targets, 2)``.
    boxes : numpy.ndarray
        Uniform box bounds ``[x0, x1, y0, y1]`` of shape ``(n_boxes, 4)``.
    density_fn : collections.abc.Callable
        Volume density :math:`f(y)` mapping ``(n, 2)`` to ``(n,)``.
    box_order : int
        1D Gauss--Legendre order per box (default 8).
    near_subdiv : int
        Number of 1D sub-panels per axis on near non-self boxes (default 4).
    duffy_order : int
        1D Gauss--Legendre order for Duffy self-box integration (default 18).

    Returns
    -------
    numpy.ndarray
        Volume potential values at *targets*, shape ``(n_targets,)``.
    """
    tgts = _as_points(targets, 2)
    box_arr = np.asarray(boxes, dtype=np.float64)
    if box_arr.ndim != 2 or box_arr.shape[1] != 4:
        raise ValueError(
            f"Expected boxes of shape (n_boxes, 4), got {box_arr.shape}."
        )

    gl_x, gl_w = leggauss(box_order)
    n_boxes = box_arr.shape[0]

    # Sample density on p x p Gauss-Legendre nodes of every box
    cx = 0.5 * (box_arr[:, 0] + box_arr[:, 1])
    cy = 0.5 * (box_arr[:, 2] + box_arr[:, 3])
    hx = 0.5 * (box_arr[:, 1] - box_arr[:, 0])
    hy = 0.5 * (box_arr[:, 3] - box_arr[:, 2])

    xs = cx[:, None] + hx[:, None] * gl_x[None, :]  # (nb, p)
    ys = cy[:, None] + hy[:, None] * gl_x[None, :]  # (nb, p)
    grid_x = np.broadcast_to(xs[:, :, None], (n_boxes, box_order, box_order))
    grid_y = np.broadcast_to(ys[:, None, :], (n_boxes, box_order, box_order))
    all_pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
    box_vals = np.asarray(density_fn(all_pts), dtype=np.float64).reshape(
        n_boxes, box_order, box_order
    )
    box_wts = (
        (hx * hy)[:, None, None] * gl_w[None, :, None] * gl_w[None, None, :]
    )  # (nb, p, p)

    # Precompute subdivided Gauss-Legendre interpolation rule for near boxes
    sub_gl_x, sub_gl_w = leggauss(max(box_order + 6, 14))
    sub_nodes_list = []
    sub_wts_list = []
    edges = np.linspace(-1.0, 1.0, near_subdiv + 1)
    for idx in range(near_subdiv):
        a, b = edges[idx], edges[idx + 1]
        sub_nodes_list.append(0.5 * (b - a) * sub_gl_x + 0.5 * (a + b))
        sub_wts_list.append(0.5 * (b - a) * sub_gl_w)
    sub_xi = np.concatenate(sub_nodes_list)
    sub_wi = np.concatenate(sub_wts_list)
    sub_interp = _lagrange_interp_matrix_1d(gl_x, sub_xi)  # (m, p)

    out = np.zeros(tgts.shape[0], dtype=np.float64)
    box_h = np.maximum(box_arr[:, 1] - box_arr[:, 0], box_arr[:, 3] - box_arr[:, 2])

    for ti, tgt in enumerate(tgts):
        dx_c = tgt[0] - cx
        dy_c = tgt[1] - cy
        cheb_dist = np.maximum(np.abs(dx_c), np.abs(dy_c))

        # Far boxes: vectorized p x p Gauss-Legendre
        is_near = cheb_dist < 2.2 * box_h
        far_idx = np.where(~is_near)[0]
        if far_idx.size:
            pts_far = np.stack(
                [grid_x[far_idx], grid_y[far_idx]], axis=-1
            )  # (nf, p, p, 2)
            diff_far = pts_far - tgt[None, None, None, :]
            r_far = np.sqrt(np.sum(diff_far * diff_far, axis=-1))
            g_far = (1.0 / (2.0 * np.pi)) * np.log(r_far)
            out[ti] += float(np.sum(g_far * box_vals[far_idx] * box_wts[far_idx]))

        # Near boxes: sinh-Duffy for self/boundary-touching, subdivided GL otherwise
        for bi in np.where(is_near)[0]:
            b = box_arr[bi]
            inside_or_edge = (
                b[0] - 1e-12 <= tgt[0] <= b[1] + 1e-12
                and b[2] - 1e-12 <= tgt[1] <= b[3] + 1e-12
            )
            if inside_or_edge:
                out[ti] += _duffy_box_log_integral_2d(
                    tgt,
                    b,
                    box_vals[bi],
                    gl_x,
                    n_u=duffy_order,
                    n_v=duffy_order + 10,
                )
            else:
                dx_out = max(b[0] - tgt[0], 0.0, tgt[0] - b[1])
                dy_out = max(b[2] - tgt[1], 0.0, tgt[1] - b[3])
                if math.hypot(dx_out, dy_out) < 0.25 * box_h[bi]:
                    out[ti] += _sinh_box_log_integral_2d(
                        tgt,
                        b,
                        box_vals[bi],
                        gl_x,
                        n_pts=max(duffy_order + 8, 26),
                    )
                else:
                    f_sub = sub_interp @ box_vals[bi] @ sub_interp.T  # (m, m)
                    sx = cx[bi] + hx[bi] * sub_xi
                    sy = cy[bi] + hy[bi] * sub_xi
                    dx_s = sx[:, None] - tgt[0]
                    dy_s = sy[None, :] - tgt[1]
                    r_s = np.sqrt(dx_s * dx_s + dy_s * dy_s)
                    g_s = (1.0 / (2.0 * np.pi)) * np.log(r_s)
                    w_s = (hx[bi] * hy[bi]) * sub_wi[:, None] * sub_wi[None, :]
                    out[ti] += float(np.sum(g_s * f_sub * w_s))

    return out


def compute_box_l2_approximation_error_2d(
    boxes: np.ndarray,
    density_fn: Callable[[np.ndarray], np.ndarray],
    *,
    box_order: int = 8,
    ref_order: int = 20,
) -> float:
    """Measure the :math:`L^2` box-interpolation error of *density_fn*.

    Uses a higher-order Gauss--Legendre grid (with corner subdivision on boxes
    touching the origin) to measure how accurately a uniform box mesh of order
    ``box_order`` resolves *density_fn*.
    """
    box_arr = np.asarray(boxes, dtype=np.float64)
    gl_x, _ = leggauss(box_order)
    ref_x, ref_w = leggauss(ref_order)
    interp_mat = _lagrange_interp_matrix_1d(gl_x, ref_x)

    err_sq = 0.0
    for b in box_arr:
        cx = 0.5 * (b[0] + b[1])
        cy = 0.5 * (b[2] + b[3])
        hx = 0.5 * (b[1] - b[0])
        hy = 0.5 * (b[3] - b[2])

        xs = cx + hx * gl_x
        ys = cy + hy * gl_x
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        f_box = np.asarray(
            density_fn(np.column_stack([gx.ravel(), gy.ravel()])),
            dtype=np.float64,
        ).reshape(box_order, box_order)

        rx = cx + hx * ref_x
        ry = cy + hy * ref_x
        rgx, rgy = np.meshgrid(rx, ry, indexing="ij")
        f_ref = np.asarray(
            density_fn(np.column_stack([rgx.ravel(), rgy.ravel()])),
            dtype=np.float64,
        ).reshape(ref_order, ref_order)

        f_interp = interp_mat @ f_box @ interp_mat.T
        w_ref = (hx * hy) * ref_w[:, None] * ref_w[None, :]
        err_sq += float(np.sum(((f_ref - f_interp) ** 2) * w_ref))

    return float(np.sqrt(err_sq))


def peel_variable_coeff_corner(
    boundary: BoundaryMesh2D,
    w_boundary: np.ndarray,
    dn_w_boundary: np.ndarray,
    coeff_fn: Callable[[np.ndarray], np.ndarray],
    w_fn: Callable[[np.ndarray], np.ndarray],
    *,
    corner: tuple[float, float] = (0.0, 0.0),
    peel_order: int = 2,
    boxes: np.ndarray | None = None,
    n_boxes_per_unit: int = 8,
    box_order: int = 8,
    coeff_taylor: tuple[float, np.ndarray | None, np.ndarray | None] | None = None,
) -> CompositeField:
    """Build a :class:`CompositeField` for a variable-coefficient corner product.

    Decomposes the 2D Lippmann--Schwinger volume potential
    :math:`\\int_\\Omega G_{2\\mathrm{D}}(x-y)\\,c(y)\\,w(y)\\,dy` as

    .. math::

        u(x) = u_{\\mathrm{box}}(x) + u_{\\mathrm{sing}}(x),

    where:

    - :math:`u_{\\mathrm{sing}}` lifts the Taylor polynomial part
      :math:`P_m(y)\\,w(y)` (degree ``peel_order`` in ``{-1, 0, 1, 2}``)
      around ``corner`` purely onto :math:`\\partial\\Omega` via the exact
      polyharmonic kernels :math:`H^{(1)}, H^{(2)}, H^{(3)}`, and
    - :math:`u_{\\mathrm{box}}` integrates the smoothed remainder
      :math:`(c(y) - P_m(y))\\,w(y)` on an ungraded uniform box mesh.

    Setting ``peel_order=-1`` produces the unpeeled baseline (all work in
    ``box_field``, ``singular_field=None``).

    Parameters
    ----------
    boundary : BoundaryMesh2D
        Boundary quadrature discretization of :math:`\\partial\\Omega`.
    w_boundary : numpy.ndarray
        Dirichlet trace :math:`w|_{\\partial\\Omega}`.
    dn_w_boundary : numpy.ndarray
        Outward Neumann trace :math:`\\partial_n w|_{\\partial\\Omega}`.
    coeff_fn : collections.abc.Callable
        Smooth variable coefficient :math:`c(y)`, mapping ``(n, 2)`` to ``(n,)``.
    w_fn : collections.abc.Callable
        Harmonic corner-singular field :math:`w(y)`, mapping ``(n, 2)`` to ``(n,)``.
    corner : tuple
        Corner coordinates :math:`x_*` (default ``(0.0, 0.0)``).
    peel_order : int
        Polynomial peeling order: ``-1`` (none), ``0`` (constant :math:`c_0`),
        ``1`` (constant + linear :math:`c_0 + c_1 \\cdot \\xi`), or ``2``
        (through quadratic :math:`\\xi^T Q \\xi`). Defaults to ``2``.
    boxes : numpy.ndarray or None
        Uniform box mesh of shape ``(n_boxes, 4)``. If ``None``, builds a
        uniform L-shape mesh on :math:`[-1, 1]^2 \\setminus (0, 1)^2` with
        ``n_boxes_per_unit`` boxes per unit length.
    n_boxes_per_unit : int
        Uniform boxes per unit edge when ``boxes is None`` (default 8).
    box_order : int
        1D Gauss--Legendre polynomial order per box (default 8).
    coeff_taylor : tuple or None
        Exact ``(c0, c1, q_mat)`` Taylor data at ``corner`` where
        ``q_mat = 0.5 * hess_c(corner)``. If omitted, estimated by 4th-order
        central differences.

    Returns
    -------
    CompositeField
        Composite ``BoxField ⊕ SingularField`` representation.
    """
    if peel_order not in (-1, 0, 1, 2):
        raise ValueError(
            f"peel_order must be in {{-1, 0, 1, 2}}, got {peel_order}."
        )

    x_star = np.asarray(corner, dtype=np.float64).reshape(2)
    box_mesh = (
        build_lshape_uniform_boxes_2d(n_per_unit=n_boxes_per_unit)
        if boxes is None
        else np.asarray(boxes, dtype=np.float64)
    )

    if peel_order == -1:
        c0_use = 0.0
        c1_use: np.ndarray | None = None
        q_use: np.ndarray | None = None
    else:
        if coeff_taylor is None:
            c0_all, c1_all, q_all = _estimate_taylor_2d(coeff_fn, x_star)
        else:
            c0_all, c1_all, q_all = coeff_taylor
        c0_use = float(c0_all)
        c1_use = (
            None
            if peel_order < 1 or c1_all is None
            else np.asarray(c1_all, dtype=np.float64).reshape(2)
        )
        q_use = (
            None
            if peel_order < 2 or q_all is None
            else np.asarray(q_all, dtype=np.float64).reshape(2, 2)
        )

    def _peeled_poly(pts: np.ndarray) -> np.ndarray:
        if peel_order == -1:
            return np.zeros(pts.shape[0], dtype=np.float64)
        xi = pts - x_star[None, :]
        val = np.full(pts.shape[0], c0_use, dtype=np.float64)
        if c1_use is not None:
            val = val + xi @ c1_use
        if q_use is not None:
            val = val + np.einsum("ij,jk,ik->i", xi, q_use, xi)
        return val

    def _remainder_density(pts: np.ndarray) -> np.ndarray:
        rem_coeff = np.asarray(coeff_fn(pts), dtype=np.float64) - _peeled_poly(pts)
        return rem_coeff * np.asarray(w_fn(pts), dtype=np.float64)

    def _eval_box(targets: np.ndarray) -> np.ndarray:
        return evaluate_uniform_box_potential_2d(
            targets,
            box_mesh,
            _remainder_density,
            box_order=box_order,
        )

    box_field = BoxField(
        ndim=2,
        eval_fn=_eval_box,
        n_boxes=box_mesh.shape[0],
        order=box_order,
        description=(
            f"Uniform box remainder (peel_order={peel_order}, "
            f"n_boxes={box_mesh.shape[0]}, p={box_order})"
        ),
        metadata={
            "peel_order": peel_order,
            "remainder_density_fn": _remainder_density,
        },
    )

    if peel_order == -1:
        return CompositeField(box_field=box_field, singular_field=None)

    w_b = np.asarray(w_boundary).copy()
    dn_w_b = np.asarray(dn_w_boundary).copy()

    def _eval_sing(targets: np.ndarray) -> np.ndarray:
        return lift_polynomial_harmonic_product(
            targets,
            boundary.points,
            boundary.normals,
            boundary.weights,
            w_b,
            dn_w_b,
            corner=x_star,
            c0=c0_use,
            c1=c1_use,
            q_mat=q_use,
        )

    singular_field = SingularField(
        ndim=2,
        kind="variable_coeff_peel",
        eval_fn=_eval_sing,
        n_boundary_nodes=boundary.points.shape[0],
        description=(
            f"Polyharmonic variable-coeff peel (order={peel_order}) "
            f"on {boundary.points.shape[0]} boundary nodes"
        ),
        metadata={"peel_order": peel_order, "corner": tuple(x_star.tolist())},
    )
    return CompositeField(box_field=box_field, singular_field=singular_field)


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


# ---------------------------------------------------------------------------
# Boundary & uniform-box geometry builders
# ---------------------------------------------------------------------------


def _dyadic_1d_intervals(
    length: float,
    n_levels: int,
    *,
    grade_start: bool = True,
    grade_end: bool = False,
) -> list[tuple[float, float]]:
    """Build 1D dyadic corner-graded subintervals on ``[0, length]``."""
    if grade_start and grade_end:
        half = 0.5 * length
        left = _dyadic_1d_intervals(
            half, n_levels, grade_start=True, grade_end=False
        )
        right = [(length - b, length - a) for a, b in reversed(left)]
        return left + right
    if grade_end and not grade_start:
        left = _dyadic_1d_intervals(
            length, n_levels, grade_start=True, grade_end=False
        )
        return [(length - b, length - a) for a, b in reversed(left)]
    if not grade_start and not grade_end:
        return [(0.0, length)]

    # Geometric dyadic panels from 0 to length: [0, 2^-L], [2^-L, 2^{-(L-1)}], ...
    cuts = [0.0] + [length * (2.0 ** (-k)) for k in range(n_levels, -1, -1)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _quadrature_on_segment_2d(
    p0: np.ndarray,
    p1: np.ndarray,
    normal: np.ndarray,
    *,
    n_gl: int,
    n_levels: int = 0,
    grade_start: bool = False,
    grade_end: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Gauss--Legendre (optionally corner-graded) nodes on a 2D segment.

    Nodes on end-graded panels are constructed from small offsets relative to
    the graded endpoint ``p1`` (avoiding floating-point cancellation at deep
    dyadic levels).
    """
    gl_x, gl_w = leggauss(n_gl)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    tangent = vec / length

    def _map_from_anchor(
        anchor: np.ndarray,
        direction: np.ndarray,
        seg_len: float,
        levels: int,
        *,
        reverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        intervals = (
            _dyadic_1d_intervals(
                seg_len, levels, grade_start=True, grade_end=False
            )
            if levels > 0
            else [(0.0, seg_len)]
        )
        p_blocks = []
        w_blocks = []
        for a, b in intervals:
            s_pts = 0.5 * (b - a) * gl_x + 0.5 * (a + b)
            s_wts = 0.5 * (b - a) * gl_w
            p_blocks.append(anchor[None, :] + s_pts[:, None] * direction[None, :])
            w_blocks.append(s_wts)
        pts_arr = np.vstack(p_blocks)
        wts_arr = np.concatenate(w_blocks)
        if reverse:
            return pts_arr[::-1].copy(), wts_arr[::-1].copy()
        return pts_arr, wts_arr

    if grade_start and grade_end and n_levels > 0:
        half = 0.5 * length
        pts_l, wts_l = _map_from_anchor(p0, tangent, half, n_levels)
        pts_r, wts_r = _map_from_anchor(
            p1, -tangent, half, n_levels, reverse=True
        )
        pts = np.vstack([pts_l, pts_r])
        wts = np.concatenate([wts_l, wts_r])
    elif grade_end and not grade_start and n_levels > 0:
        pts, wts = _map_from_anchor(
            p1, -tangent, length, n_levels, reverse=True
        )
    elif grade_start and n_levels > 0:
        pts, wts = _map_from_anchor(p0, tangent, length, n_levels)
    else:
        pts, wts = _map_from_anchor(p0, tangent, length, 0)

    nrms = np.broadcast_to(normal[None, :], pts.shape).copy()
    return pts, nrms, wts


def build_disk_boundary_2d(
    radius: float = 1.0, n_theta: int = 128
) -> BoundaryMesh2D:
    """Build a spectrally accurate periodic trapezoidal mesh on a circle."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    points = radius * np.column_stack([cos_t, sin_t])
    normals = np.column_stack([cos_t, sin_t])
    weights = np.full(n_theta, 2.0 * np.pi * radius / n_theta, dtype=np.float64)
    curvatures = np.full(n_theta, 1.0 / radius, dtype=np.float64)
    return BoundaryMesh2D(
        points=points,
        normals=normals,
        weights=weights,
        curvatures=curvatures,
    )


def build_sector_boundary_2d(
    radius: float = 1.0,
    angle: float = 1.5 * np.pi,
    *,
    n_gl_edge: int = 16,
    n_dyadic_levels: int = 52,
    n_arc_panels: int = 6,
    n_gl_arc: int = 16,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for a 2D circular sector.

    The sector is :math:`\\{(r\\cos\\theta, r\\sin\\theta) : 0 < r < R,\\;
    0 < \\theta < \\text{angle}\\}` (default :math:`270^\\circ`). Only the 1D
    straight edges are dyadically graded toward the corner at the origin; no
    volume mesh is created.
    """
    origin = np.array([0.0, 0.0], dtype=np.float64)
    end1 = np.array([radius, 0.0], dtype=np.float64)
    end2 = np.array(
        [radius * math.cos(angle), radius * math.sin(angle)], dtype=np.float64
    )
    # Outward normals for 0 < theta < angle:
    # along theta = 0: outward is (0, -1)
    # along theta = angle: outward is (-sin(angle), cos(angle))
    n1 = np.array([0.0, -1.0], dtype=np.float64)
    n2 = np.array([-math.sin(angle), math.cos(angle)], dtype=np.float64)

    p_e1, n_e1, w_e1 = _quadrature_on_segment_2d(
        origin,
        end1,
        n1,
        n_gl=n_gl_edge,
        n_levels=n_dyadic_levels,
        grade_start=True,
    )
    p_e2, n_e2, w_e2 = _quadrature_on_segment_2d(
        origin,
        end2,
        n2,
        n_gl=n_gl_edge,
        n_levels=n_dyadic_levels,
        grade_start=True,
    )

    gl_x, gl_w = leggauss(n_gl_arc)
    arc_edges = np.linspace(0.0, angle, n_arc_panels + 1)
    p_arc_list = []
    n_arc_list = []
    w_arc_list = []
    for i in range(n_arc_panels):
        a, b = arc_edges[i], arc_edges[i + 1]
        th = 0.5 * (b - a) * gl_x + 0.5 * (a + b)
        wt = 0.5 * (b - a) * gl_w * radius
        n_arc = np.column_stack([np.cos(th), np.sin(th)])
        p_arc_list.append(radius * n_arc)
        n_arc_list.append(n_arc)
        w_arc_list.append(wt)

    points = np.vstack([p_e1, *p_arc_list, p_e2])
    normals = np.vstack([n_e1, *n_arc_list, n_e2])
    weights = np.concatenate([w_e1, *w_arc_list, w_e2])
    curvatures = np.concatenate(
        [
            np.zeros(p_e1.shape[0], dtype=np.float64),
            np.full(sum(len(p) for p in p_arc_list), 1.0 / radius, dtype=np.float64),
            np.zeros(p_e2.shape[0], dtype=np.float64),
        ]
    )
    return BoundaryMesh2D(
        points=points, normals=normals, weights=weights, curvatures=curvatures
    )


def build_lshape_boundary_2d(
    half_size: float = 1.0,
    *,
    n_gl_edge: int = 16,
    n_dyadic_levels: int = 52,
    n_smooth_panels: int = 4,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for the L-shape domain.

    The domain is :math:`\\Omega_L = [-L, L]^2 \\setminus (0, L)^2`, with
    re-entrant :math:`270^\\circ` corner at :math:`(0, 0)` spanning angles
    :math:`\\theta \\in [\\pi/2, 2\\pi]`.
    """
    sz = float(half_size)
    # 6 boundary edges in counterclockwise order:
    # (0, 0) -> (L, 0) [re-entrant start], normal (0, 1)
    # (L, 0) -> (L, -L), normal (1, 0)
    # (L, -L) -> (-L, -L), normal (0, -1)
    # (-L, -L) -> (-L, L), normal (-1, 0)
    # (-L, L) -> (0, L), normal (0, 1)
    # (0, L) -> (0, 0) [re-entrant end], normal (1, 0)
    edges = [
        (
            np.array([0.0, 0.0]),
            np.array([sz, 0.0]),
            np.array([0.0, 1.0]),
            True,
            False,
        ),
        (
            np.array([sz, 0.0]),
            np.array([sz, -sz]),
            np.array([1.0, 0.0]),
            False,
            False,
        ),
        (
            np.array([sz, -sz]),
            np.array([-sz, -sz]),
            np.array([0.0, -1.0]),
            False,
            False,
        ),
        (
            np.array([-sz, -sz]),
            np.array([-sz, sz]),
            np.array([-1.0, 0.0]),
            False,
            False,
        ),
        (
            np.array([-sz, sz]),
            np.array([0.0, sz]),
            np.array([0.0, 1.0]),
            False,
            False,
        ),
        (
            np.array([0.0, sz]),
            np.array([0.0, 0.0]),
            np.array([1.0, 0.0]),
            False,
            True,
        ),
    ]

    pts_list = []
    nrms_list = []
    wts_list = []
    for p0, p1, nrm, g_start, g_end in edges:
        if g_start or g_end:
            p, n, w = _quadrature_on_segment_2d(
                p0,
                p1,
                nrm,
                n_gl=n_gl_edge,
                n_levels=n_dyadic_levels,
                grade_start=g_start,
                grade_end=g_end,
            )
            pts_list.append(p)
            nrms_list.append(n)
            wts_list.append(w)
        else:
            # Split smooth edges into equal panels
            ts = np.linspace(0.0, 1.0, n_smooth_panels + 1)
            for j in range(n_smooth_panels):
                q0 = (1.0 - ts[j]) * p0 + ts[j] * p1
                q1 = (1.0 - ts[j + 1]) * p0 + ts[j + 1] * p1
                p, n, w = _quadrature_on_segment_2d(q0, q1, nrm, n_gl=n_gl_edge)
                pts_list.append(p)
                nrms_list.append(n)
                wts_list.append(w)

    points = np.vstack(pts_list)
    return BoundaryMesh2D(
        points=points,
        normals=np.vstack(nrms_list),
        weights=np.concatenate(wts_list),
        curvatures=np.zeros(points.shape[0], dtype=np.float64),
    )


def build_lshape_uniform_boxes_2d(
    n_per_unit: int = 4, half_size: float = 1.0
) -> np.ndarray:
    """Tile :math:`[-L, L]^2 \\setminus (0, L)^2` with ``3 * n_per_unit**2`` boxes.

    Every box is an identical square of side :math:`h = L / n_{\\mathrm{per\\_unit}}`
    with zero volume grading.
    """
    if n_per_unit < 1:
        raise ValueError(f"n_per_unit must be >= 1, got {n_per_unit}.")
    sz = float(half_size)
    quadrants = [(-sz, 0.0, -sz, 0.0), (0.0, sz, -sz, 0.0), (-sz, 0.0, 0.0, sz)]
    boxes = []
    for qx0, qx1, qy0, qy1 in quadrants:
        xs = np.linspace(qx0, qx1, n_per_unit + 1)
        ys = np.linspace(qy0, qy1, n_per_unit + 1)
        for ix in range(n_per_unit):
            for iy in range(n_per_unit):
                boxes.append([xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]])
    return np.asarray(boxes, dtype=np.float64)


def build_sphere_boundary_3d(
    radius: float = 1.0, n_theta: int = 24, n_phi: int = 48
) -> BoundaryMesh3D:
    """Build a tensor Gauss--Legendre / trapezoidal quadrature on a sphere."""
    mu, w_mu = leggauss(n_theta)  # mu = cos(theta) in [-1, 1]
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_phi = 2.0 * np.pi / n_phi

    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    nx = (sin_th[:, None] * cos_phi[None, :]).ravel()
    ny = (sin_th[:, None] * sin_phi[None, :]).ravel()
    nz = np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel()

    normals = np.column_stack([nx, ny, nz])
    points = radius * normals
    weights = (
        (radius * radius * w_phi)
        * np.broadcast_to(w_mu[:, None], (n_theta, n_phi)).ravel()
    )
    n_nodes = points.shape[0]
    return BoundaryMesh3D(
        points=points,
        normals=normals,
        weights=weights,
        mean_curvature=np.full(n_nodes, 1.0 / radius, dtype=np.float64),
        gauss_curvature=np.full(n_nodes, 1.0 / (radius * radius), dtype=np.float64),
    )


def build_cube_boundary_3d(
    half_size: float = 1.0, n_per_axis: int = 16
) -> BoundaryMesh3D:
    """Build a 6-face tensor Gauss--Legendre surface mesh on :math:`[-L, L]^3`."""
    sz = float(half_size)
    gl_x, gl_w = leggauss(n_per_axis)
    u = sz * gl_x
    w_1d = sz * gl_w
    uu, vv = np.meshgrid(u, u, indexing="ij")
    ww = (w_1d[:, None] * w_1d[None, :]).ravel()
    u_flat = uu.ravel()
    v_flat = vv.ravel()
    ones = np.ones_like(u_flat)

    pts_list = []
    nrms_list = []
    wts_list = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            coords = [None, None, None]
            nrm = [0.0, 0.0, 0.0]
            other = [a for a in range(3) if a != axis]
            coords[axis] = sign * sz * ones
            coords[other[0]] = u_flat
            coords[other[1]] = v_flat
            nrm[axis] = sign
            pts_list.append(np.column_stack(coords))
            nrm_arr = np.array(nrm, dtype=np.float64)
            nrms_list.append(np.tile(nrm_arr, (len(u_flat), 1)))
            wts_list.append(ww.copy())

    points = np.vstack(pts_list)
    zeros = np.zeros(points.shape[0], dtype=np.float64)
    return BoundaryMesh3D(
        points=points,
        normals=np.vstack(nrms_list),
        weights=np.concatenate(wts_list),
        mean_curvature=zeros,
        gauss_curvature=zeros.copy(),
    )
