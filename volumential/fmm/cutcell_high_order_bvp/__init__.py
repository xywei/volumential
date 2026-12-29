# SPDX-License-Identifier: MIT
"""High-order 3D cut-cell volume potentials and Dirichlet BVP solvers.

Implements a complete, vectorized 3D cut-cell volume-potential and interior
Dirichlet boundary-value solver for Laplace, Yukawa, and Helmholtz kernels on
smooth implicit domains (half-space, ball, torus, and wavy torus):

1. **Orthogonal Legendre Box Basis with Host-Box Cell Agglomeration**:
   Fits condition-number-safe degree-:math:`q` polynomial extensions
   :math:`\\tilde{f}_K` using 3D tensor-product orthonormal Legendre polynomials
   in normal-aligned host bricks with radial Gaussian weighting and inscribed
   host-box agglomeration for tiny slivers (:math:`\\theta_K < 0.25`), keeping
   :math:`\\kappa < 200`--``500`` even at :math:`q = 8, 10` down to
   :math:`\\theta_K = 10^{-6}`.
2. **Closed-Form Particular Solutions & Dual-Switch Green Reduction**:
   Exact polynomial particular solutions for Laplace (Almansi), Yukawa, and
   Helmholtz up to :math:`q = 10` (both box-centered and normal-aligned
   Cauchy-zero for slivers), combined with the :math:`\\theta = 0.5` dual switch
   (direct interior Green on :math:`\\partial K_{\\text{in}}` for
   :math:`\\theta < 0.5` avoiding sliver cancellation; full box minus exterior
   cap for :math:`\\theta \\ge 0.5`).
3. **Distance-Adaptive Composite-Sinh Near-Singular Surface Quadrature**:
   Replaces coarse fixed-order face/cap quadrature with 2D separable
   composite-sinh quadrature on plain faces, clipped planar faces, and curved
   surface caps whenever a target lies near the panel, eliminating the
   clipped-face interior quadrature floor at :math:`q = 8` down to
   :math:`10^{-6} h` from the wall.
4. **Vectorized 3D BVP Solver with Intrinsic-Chart Homogeneous BIE**:
   Couples either the exact cut-cell volume potential (``mode="fused_cap_bie"``,
   yielding a :math:`C^\\infty` Dirichlet trace on :math:`\\partial\\Omega` and
   sub-:math:`10^{-11}` convergence at fixed spectral BIE order) or the
   extension-only full-box particular solution (``mode="extension_only"``,
   whose ``1.001x``--``1.02x`` overhead ratio measures strictly
   ``volume_extension_only_excluding_boundary_solve`` and excludes the
   homogeneous BIE cost and staircase-trace resolution requirement) with a
   spectrally accurate intrinsic-chart homogeneous Dirichlet BIE solver
   (spherical harmonics on the ball; symmetry-accelerated 4-triangle periodic
   Duffy Nystrom BIE with sinh-Duffy near-wall evaluation on the torus and
   wavy torus).
"""

from __future__ import annotations

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _UNIT_5_1D as _UNIT_5_1D,
    _UNIT_5_U as _UNIT_5_U,
    _UNIT_5_UF as _UNIT_5_UF,
    _UNIT_5_V as _UNIT_5_V,
    _UNIT_5_VF as _UNIT_5_VF,
    _cached_leggauss as _cached_leggauss,
    _cheb_grid_3d as _cheb_grid_3d,
    _cheb_nodes_to_monomial_1d as _cheb_nodes_to_monomial_1d,
    _composite_gl as _composite_gl,
    _eval_monomial_3d as _eval_monomial_3d,
    _eval_monomial_3d_val_and_grad as _eval_monomial_3d_val_and_grad,
    _eval_orthonormal_legendre_3d as _eval_orthonormal_legendre_3d,
    _laplacian_monomial as _laplacian_monomial,
    _legendre_norms as _legendre_norms,
    _legendre_to_monomial_1d as _legendre_to_monomial_1d,
    _mul_r2_same_shape as _mul_r2_same_shape,
    _orthonormal_frame_from_normal as _orthonormal_frame_from_normal,
    _recenter_and_rotate_monomial as _recenter_and_rotate_monomial,
    _total_degree_exponents as _total_degree_exponents,
)
from volumential.fmm.cutcell_high_order_bvp._quad_2d import (
    _assemble_3d_points as _assemble_3d_points,
    _duffy_rect_quadrature as _duffy_rect_quadrature,
    _find_1d_roots_with_extrema_vec as _find_1d_roots_with_extrema_vec,
    _is_unimodal_axis as _is_unimodal_axis,
    _quad_2d_implicit_domain as _quad_2d_implicit_domain,
    _sinh_1d_bucketed as _sinh_1d_bucketed,
    _sinh_1d_composite_scalar as _sinh_1d_composite_scalar,
    _solve_1d_root_secant_vec as _solve_1d_root_secant_vec,
    _solve_1d_root_vec as _solve_1d_root_vec,
)
from volumential.fmm.cutcell_high_order_bvp.bie import (
    IntrinsicBIEOperator,
    _build_ball_bie_operator as _build_ball_bie_operator,
    _build_periodic_duffy_rule as _build_periodic_duffy_rule,
    _build_toroidal_bie_operator as _build_toroidal_bie_operator,
    _periodic_interp_weights as _periodic_interp_weights,
    _toroidal_duffy_config as _toroidal_duffy_config,
    build_intrinsic_bie_operator,
)
from volumential.fmm.cutcell_high_order_bvp.bvp import (
    BVPResult3D,
    CutCellWorkOverhead,
    estimate_cutcell_work_overhead,
    solve_cutcell_bvp_3d,
)
from volumential.fmm.cutcell_high_order_bvp.closest_point import (
    _FP64_UNIT_ROUNDOFF as _FP64_UNIT_ROUNDOFF,
    ClosestPointValidationReport,
    _as_points_3d as _as_points_3d,
    _closest_point_on_surface as _closest_point_on_surface,
    _project_general_kkt_newton as _project_general_kkt_newton,
    _project_torus_closest_point as _project_torus_closest_point,
    _refine_torus_newton_2d as _refine_torus_newton_2d,
    _sample_surface_param_cached as _sample_surface_param_cached,
    _solve_2x2_abs_eig_step as _solve_2x2_abs_eig_step,
    _sqdist_rounding_tolerance as _sqdist_rounding_tolerance,
    _torus_coarse_seed_grid as _torus_coarse_seed_grid,
    validate_closest_points,
)
from volumential.fmm.cutcell_high_order_bvp.domains import (
    _SPHERE_VERIFY_DIRS as _SPHERE_VERIFY_DIRS,
    SmoothDomain3D,
    _eval_torus_surface as _eval_torus_surface,
    _eval_torus_surface_scalar_deriv2 as _eval_torus_surface_scalar_deriv2,
    _validate_bie_boundary_points as _validate_bie_boundary_points,
    _verify_analytic_geometry as _verify_analytic_geometry,
    make_ball_domain,
    make_halfspace_domain,
    make_torus_domain,
    make_wavy_torus_domain,
)
from volumential.fmm.cutcell_high_order_bvp.extension import (
    _BOX_PROBE_27 as _BOX_PROBE_27,
    _EXTENSION_REG_MODES as _EXTENSION_REG_MODES,
    _P3X as _P3X,
    _P3Y as _P3Y,
    _P3Z as _P3Z,
    _PROBE_3_1D as _PROBE_3_1D,
    AgglomeratedExtensionFit,
    _find_inscribed_host_cube as _find_inscribed_host_cube,
    _legendre_to_box_monomials as _legendre_to_box_monomials,
    _solve_qr_svd_lsq as _solve_qr_svd_lsq,
    _solve_regularized_legendre_lsq as _solve_regularized_legendre_lsq,
    _validate_extension_reg_args as _validate_extension_reg_args,
    fit_legendre_agglomerated_extension,
    fit_naive_monomial_extension,
)
from volumential.fmm.cutcell_high_order_bvp.green import (
    CurvedCapLayerData,
    ExteriorCapResult,
    _eval_closed_surface_green as _eval_closed_surface_green,
    _eval_green_and_normal_deriv as _eval_green_and_normal_deriv,
    _eval_surface_batch_far as _eval_surface_batch_far,
    _full_box_green_potential as _full_box_green_potential,
    _point_in_box as _point_in_box,
    cut_cell_volume_potential_dual_switch,
    direct_interior_green_potential,
    exterior_cap_green_correction,
)
from volumential.fmm.cutcell_high_order_bvp.particular import (
    ParticularSolution,
    _almansi_decompose as _almansi_decompose,
    _inv_laplacian_almansi_monomial as _inv_laplacian_almansi_monomial,
    _kernel_pde_lambda as _kernel_pde_lambda,
    _normal_aligned_cauchy_monomial as _normal_aligned_cauchy_monomial,
    polynomial_particular_solution,
)
from volumential.fmm.cutcell_high_order_bvp.quadrature import (
    CutCellBoundaryQuadrature,
    _curved_cap_quadrature as _curved_cap_quadrature,
    _face_quadrature as _face_quadrature,
    _plain_face_quadrature_near as _plain_face_quadrature_near,
    build_cutcell_boundary_quadrature,
)
from volumential.fmm.cutcell_high_order_bvp.volume import (
    VolumePotentialResult3D,
    _classify_grid_boxes as _classify_grid_boxes,
    _eval_full_boxes_fast as _eval_full_boxes_fast,
    _eval_point_sources_chunked as _eval_point_sources_chunked,
    _fit_monomial_on_interior_box as _fit_monomial_on_interior_box,
    _fit_monomial_on_interior_box_with_residual as _fit_monomial_on_interior_box_with_residual,  # noqa: E501
    _resolve_cutcell_quadrature_orders as _resolve_cutcell_quadrature_orders,
    solve_cutcell_volume_potential_3d,
)


__all__ = [
    "AgglomeratedExtensionFit",
    "BVPResult3D",
    "ClosestPointValidationReport",
    "CurvedCapLayerData",
    "CutCellBoundaryQuadrature",
    "CutCellWorkOverhead",
    "ExteriorCapResult",
    "IntrinsicBIEOperator",
    "ParticularSolution",
    "SmoothDomain3D",
    "VolumePotentialResult3D",
    "build_cutcell_boundary_quadrature",
    "build_intrinsic_bie_operator",
    "cut_cell_volume_potential_dual_switch",
    "direct_interior_green_potential",
    "estimate_cutcell_work_overhead",
    "exterior_cap_green_correction",
    "fit_legendre_agglomerated_extension",
    "fit_naive_monomial_extension",
    "make_ball_domain",
    "make_halfspace_domain",
    "make_torus_domain",
    "make_wavy_torus_domain",
    "polynomial_particular_solution",
    "solve_cutcell_bvp_3d",
    "solve_cutcell_volume_potential_3d",
    "validate_closest_points",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, '__module__', '').startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
