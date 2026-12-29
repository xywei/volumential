# SPDX-License-Identifier: MIT
"""Composite closed-loop Lippmann-Schwinger solver and normal-collar collapse.

Implements a unified two-component field representation
(``BoxField + SingularField``) for variable-coefficient elliptic PDEs and
singular boundary-collar sources with zero volume mesh grading:

1. **Closed-loop 2D L-shape Lippmann-Schwinger GMRES solver**: solves
   ``(-Delta + c(x)) u = f`` with Dirichlet data on the non-convex
   270-degree L-shape domain where ``u ~ r^(2/3)`` near the reentrant corner.
   Both the smooth coarse-box volume density and the RCIP-compressed boundary
   density are solved jointly inside GMRES; inside every matvec, the singular
   coupling ``c(x) w_layer(sigma)`` is lifted to boundary integrals via
   iterated Green kernels and Almansi polynomial peeling from the live
   boundary traces of ``sigma``. Viewed through the classical Multiple
   Reciprocity Method (MRM; Nowak & Brebbia 1989), this scheme truncates
   iterated-kernel lifting at 1--2 singular peeling steps and hands the
   resulting smooth remainder to the unfitted boxcode, avoiding MRM's
   high-order polyharmonic divergence and cancellation.
2. **Closed-loop 3D variable-coefficient Laplace and Helmholtz solvers**:
   verifies joint GMRES solution of ``(-Delta - k^2 + c(x)) u = f`` on 3D
   domains (unit ball for Laplace and Helmholtz, and uniform-box cube for
   Laplace) using the 3D iterated kernels ``H(r) = -r / (8 pi)`` and
   ``H_k(r) = -i exp(i k r) / (8 pi k)`` with Almansi linear/quadratic
   peeling.
3. **Variable-curvature normal-collar scale collapse and singular-RHS BVP**:
   evaluates volume potentials of boundary-singular densities
   ``d(x)^alpha g(s) chi(d / delta)`` on variable-curvature 2D curves
   (ellipse, starfish) and 3D surfaces (ellipsoid ``1:1.5:2.5``, wavy torus)
   using the exact Weingarten principal-curvature Jacobian
   ``J(s, d) = (1 - kappa_1(s) d)(1 - kappa_2(s) d)`` and solves a full
   ``d^(-1/2)`` singular-RHS Poisson BVP on curved domains to ``< 1e-10``
   with zero volume grading.
"""


from __future__ import annotations

import contextlib
from collections.abc import Callable  # noqa: F401
from pathlib import Path  # noqa: F401
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm.composite_ls_solver._ball_3d import (
    Ball3DCompositeLSResult,
    _ball_3d_polar_lift_counts as _ball_3d_polar_lift_counts,
    _build_ball_3d_radial_green_matrix as _build_ball_3d_radial_green_matrix,
    _complex_matmul_fast as _complex_matmul_fast,
    _eval_3d_almansi_green_lift as _eval_3d_almansi_green_lift,
    _hankel_sph_h1 as _hankel_sph_h1,
    _real_spherical_harmonics_basis as _real_spherical_harmonics_basis,
    make_3d_ball_manufactured_problem,
    solve_ball_3d_composite_ls,
    verify_cube_3d_almansi_green_lift,
)
from volumential.fmm.composite_ls_solver._benchmarks import (
    run_composite_ls_benchmarks,
)
from volumential.fmm.composite_ls_solver._collar import (
    Curve2DGeometry,
    SingularRHSBVPResult,
    Surface3DGeometry,
    _weingarten_principal_curvatures as _weingarten_principal_curvatures,
    collar_cutoff_chi,
    evaluate_collar_potential_2d,
    evaluate_collar_potential_2d_on_boundary,
    evaluate_collar_potential_3d,
    make_ellipse_2d,
    make_ellipsoid_3d,
    make_starfish_2d,
    make_wavy_torus_3d,
    solve_singular_rhs_poisson_bvp_2d,
)
from volumential.fmm.composite_ls_solver._kernels import (
    _GAUSS_RULE_CACHE as _GAUSS_RULE_CACHE,
    _GL_QUAD_CACHE as _GL_QUAD_CACHE,
    QuadraticCoeff,
    _build_gaussian_transform_rule as _build_gaussian_transform_rule,
    _eval_1d_gauss_leg_batch as _eval_1d_gauss_leg_batch,
    _eval_2d_box_potential_points as _eval_2d_box_potential_points,
    _eval_2d_box_potential_tensor as _eval_2d_box_potential_tensor,
    _eval_3d_box_potential_points as _eval_3d_box_potential_points,
    _eval_3d_box_potential_tensor as _eval_3d_box_potential_tensor,
    _get_gl as _get_gl,
    _safe_rel_norm as _safe_rel_norm,
    helmholtz_3d_iterated_kernel,
    laplace_2d_iterated_kernel,
    laplace_3d_iterated_kernel,
    verify_iterated_kernel_identities,
)
from volumential.fmm.composite_ls_solver._lshape_rcip import (
    _LSHAPE_BDY_CACHE as _LSHAPE_BDY_CACHE,
    LShapeRCIPBoundary,
    _almansi_2d_grad_kernels as _almansi_2d_grad_kernels,
    _build_dl_block_ho as _build_dl_block_ho,
    _build_lshape_almansi_lift_matrices as _build_lshape_almansi_lift_matrices,
    _cauchy_panel_weights_leg as _cauchy_panel_weights_leg,
    _eval_almansi_panel_close as _eval_almansi_panel_close,
    _eval_lshape_dl_potential as _eval_lshape_dl_potential,
    _rcip_corner_operator as _rcip_corner_operator,
    build_lshape_rcip_boundary,
)
from volumential.fmm.composite_ls_solver._lshape_solver import (
    CompositeLSSolveResult,
    ExactLShapeSingularSolution,
    UniformLShapeBoxMesh,
    _build_lshape_box_to_targets_operator as _build_lshape_box_to_targets_operator,
    _build_lshape_box_volume_operator as _build_lshape_box_volume_operator,
    _default_lshape_interior_targets as _default_lshape_interior_targets,
    build_lshape_uniform_boxes,
    compare_lshape_naive_vs_composite,
    solve_lshape_composite_ls,
)


__all__ = [
    "Ball3DCompositeLSResult",
    "CompositeLSSolveResult",
    "Curve2DGeometry",
    "ExactLShapeSingularSolution",
    "LShapeRCIPBoundary",
    "QuadraticCoeff",
    "SingularRHSBVPResult",
    "Surface3DGeometry",
    "UniformLShapeBoxMesh",
    "build_lshape_rcip_boundary",
    "build_lshape_uniform_boxes",
    "collar_cutoff_chi",
    "compare_lshape_naive_vs_composite",
    "evaluate_collar_potential_2d",
    "evaluate_collar_potential_2d_on_boundary",
    "evaluate_collar_potential_3d",
    "helmholtz_3d_iterated_kernel",
    "laplace_2d_iterated_kernel",
    "laplace_3d_iterated_kernel",
    "make_3d_ball_manufactured_problem",
    "make_ellipse_2d",
    "make_ellipsoid_3d",
    "make_starfish_2d",
    "make_wavy_torus_3d",
    "run_composite_ls_benchmarks",
    "solve_ball_3d_composite_ls",
    "solve_lshape_composite_ls",
    "solve_singular_rhs_poisson_bvp_2d",
    "verify_cube_3d_almansi_green_lift",
    "verify_iterated_kernel_identities",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
