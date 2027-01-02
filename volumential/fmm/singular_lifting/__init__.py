# SPDX-License-Identifier: MIT
"""Zero-volume-grading singular lifting and boundary-collar scale collapse."""

from __future__ import annotations

import contextlib

from volumential.fmm.singular_lifting._core import (
    BoundaryMesh2D,
    BoundaryMesh3D,
    BoxField,
    CompositeField,
    SingularField,
    _dyadic_1d_intervals as _dyadic_1d_intervals,
    _quadrature_on_segment_2d as _quadrature_on_segment_2d,
    build_cube_boundary_3d,
    build_disk_boundary_2d,
    build_iterated_green_lift_field_2d,
    build_iterated_green_lift_field_3d,
    build_lshape_boundary_2d,
    build_lshape_uniform_boxes_2d,
    build_normal_collar_field_2d,
    build_normal_collar_field_3d,
    build_sector_boundary_2d,
    build_sphere_boundary_3d,
    helmholtz_green_3d,
    helmholtz_iterated_kernel_3d,
    iterated_green_lift_2d,
    iterated_green_lift_3d,
    laplace_green_2d,
    laplace_green_3d,
    laplace_iterated_kernel_2d,
    laplace_iterated_kernel_3d,
    normal_collar_collapse_2d,
    normal_collar_collapse_3d,
)
from volumential.fmm.singular_lifting._peeling import (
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


__all__ = [
    "BoundaryMesh2D", "BoundaryMesh3D", "BoxField", "CompositeField",
    "SingularField", "build_cube_boundary_3d", "build_disk_boundary_2d",
    "build_iterated_green_lift_field_2d", "build_iterated_green_lift_field_3d",
    "build_lshape_boundary_2d", "build_lshape_uniform_boxes_2d",
    "build_normal_collar_field_2d", "build_normal_collar_field_3d",
    "build_sector_boundary_2d", "build_sphere_boundary_3d",
    "compute_box_l2_approximation_error_2d", "evaluate_uniform_box_potential_2d",
    "helmholtz_green_3d", "helmholtz_iterated_kernel_3d",
    "iterated_green_lift_2d", "iterated_green_lift_3d",
    "laplace_green_2d", "laplace_green_3d", "laplace_iterated_kernel_2d",
    "laplace_iterated_kernel_3d", "lift_polynomial_harmonic_product",
    "normal_collar_collapse_2d", "normal_collar_collapse_3d",
    "peel_variable_coeff_corner", "polyharmonic_polynomial_lift_kernel",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
