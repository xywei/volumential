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

import contextlib
import math as math
from collections.abc import Callable as Callable
from dataclasses import dataclass as dataclass, field as field
from typing import Any as Any

import numpy as np  # noqa: F401
from numpy.polynomial.legendre import leggauss as leggauss
from scipy.special import roots_jacobi as roots_jacobi

from volumential.fmm.singular_lifting._boundaries import (
    _dyadic_1d_intervals as _dyadic_1d_intervals,
    _quadrature_on_segment_2d as _quadrature_on_segment_2d,
    build_cube_boundary_3d,
    build_disk_boundary_2d,
    build_lshape_boundary_2d,
    build_lshape_uniform_boxes_2d,
    build_sector_boundary_2d,
    build_sphere_boundary_3d,
)
from volumential.fmm.singular_lifting._corner_peeling import (
    _barycentric_weights_1d as _barycentric_weights_1d,
    _duffy_box_log_integral_2d as _duffy_box_log_integral_2d,
    _estimate_taylor_2d as _estimate_taylor_2d,
    _lagrange_interp_matrix_1d as _lagrange_interp_matrix_1d,
    _sinh_box_log_integral_2d as _sinh_box_log_integral_2d,
    compute_box_l2_approximation_error_2d,
    evaluate_uniform_box_potential_2d,
    lift_polynomial_harmonic_product,
    peel_variable_coeff_corner,
    polyharmonic_polynomial_lift_kernel,
)
from volumential.fmm.singular_lifting._iterated_green import (
    build_iterated_green_lift_field_2d,
    build_iterated_green_lift_field_3d,
    iterated_green_lift_2d,
    iterated_green_lift_3d,
)
from volumential.fmm.singular_lifting._kernels import (
    _polyharmonic_radial_jet_2d as _polyharmonic_radial_jet_2d,
    _polyharmonic_radial_jet_3d as _polyharmonic_radial_jet_3d,
    helmholtz_green_3d,
    helmholtz_iterated_kernel_3d,
    laplace_green_2d,
    laplace_green_3d,
    laplace_iterated_kernel_2d,
    laplace_iterated_kernel_3d,
)
from volumential.fmm.singular_lifting._normal_collar import (
    build_normal_collar_field_2d,
    build_normal_collar_field_3d,
    normal_collar_collapse_2d,
    normal_collar_collapse_3d,
)
from volumential.fmm.singular_lifting._types import (
    BoundaryMesh2D,
    BoundaryMesh3D,
    BoxField,
    CompositeField,
    SingularField,
    _as_points as _as_points,
    _safe_log_s as _safe_log_s,
)


__all__ = [
    "BoundaryMesh2D",
    "BoundaryMesh3D",
    "BoxField",
    "CompositeField",
    "SingularField",
    "build_cube_boundary_3d",
    "build_disk_boundary_2d",
    "build_iterated_green_lift_field_2d",
    "build_iterated_green_lift_field_3d",
    "build_lshape_boundary_2d",
    "build_lshape_uniform_boxes_2d",
    "build_normal_collar_field_2d",
    "build_normal_collar_field_3d",
    "build_sector_boundary_2d",
    "build_sphere_boundary_3d",
    "compute_box_l2_approximation_error_2d",
    "evaluate_uniform_box_potential_2d",
    "helmholtz_green_3d",
    "helmholtz_iterated_kernel_3d",
    "iterated_green_lift_2d",
    "iterated_green_lift_3d",
    "laplace_green_2d",
    "laplace_green_3d",
    "laplace_iterated_kernel_2d",
    "laplace_iterated_kernel_3d",
    "lift_polynomial_harmonic_product",
    "normal_collar_collapse_2d",
    "normal_collar_collapse_3d",
    "peel_variable_coeff_corner",
    "polyharmonic_polynomial_lift_kernel",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
