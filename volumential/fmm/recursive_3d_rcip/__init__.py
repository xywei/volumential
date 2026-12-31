# SPDX-License-Identifier: MIT
"""True level-by-level recursive 3D RCIP, Redheffer doubling, and close evaluation.

Implements kernel-agnostic recursive compressed inverse preconditioning (RCIP)
for Laplace, Yukawa (screened Laplace), and Helmholtz double-layer boundary
integral equations on piecewise-smooth 2D/3D domains without any singularity-
exponent search:

1. **Exact Redheffer star-product doubling and fixed-point acceleration**
   (:class:`RedhefferScattering`, :func:`redheffer_star`,
   :func:`redheffer_power`, :func:`redheffer_fixed_point`):
   recasts scale-invariant buffered-shell RCIP steps as exact two-port
   scattering maps and computes :math:`2^m` dyadic levels in :math:`m`
   single-LU Woodbury squarings (matching explicit recursion to
   :math:`< 10^{-13}`), accelerating both scale-invariant Laplace cones/corners
   and the deep asymptotic sub-levels (:math:`k r \\ll 1`) of Yukawa and
   Helmholtz.
2. **True level-by-level recursive 3D shell RCIP**
   (:func:`solve_3d_curved_edge_recursive_rcip`,
   :func:`solve_3d_vertex_recursive_rcip`):
   replaces single-shot :math:`O(n_{\\mathrm{sub}}^3)` fine Schur inversions
   with shell-by-shell recursive compression of fixed-size local shell blocks
   in :math:`O(n_{\\mathrm{sub}})` (and :math:`O(\\log n_{\\mathrm{sub}})` on
   scale-invariant / deep asymptotic levels) combined with a cancellation-free
   Laplace perturbation split :math:`G_k = G_0 + (G_k - G_0)` and windowed
   smooth-patch coarse reduction across the 3D cube, Fichera corner, ball
   octant, 60-degree curved lens, and non-planar variable-dihedral ridge.
3. **High-order close-to-corner, close-to-edge, and close-to-vertex
   evaluation** (:func:`evaluate_2d_close_potential`,
   :func:`solve_2d_corner_recursive_rcip`):
   reconstructs the fine graded density on all active dyadic shells with exact
   boundary-data defect correction and evaluates near-boundary potentials down
   to :math:`10^{-6} h` (2D) and :math:`10^{-8} h` (3D) via projected Newton
   closest-point search and split ``sinh`` barycentric quadrature.
4. **Chebyshev-in-dihedral-angle hybrid curved-ridge RCIP setup compression**
   (:func:`build_chebyshev_wedge_rcip_table`,
   :func:`solve_3d_ridge_chebyshev_rcip`,
   :func:`compute_ridge_equivalent_fine_matvecs`):
   keeps the top :math:`L_{\\mathrm{top}}` true 3D curved graded levels in the
   coarse system (preserving full 3D curvature and along-edge azimuthal
   coupling) while compressing the deep dyadic shells via Redheffer-doubled 2D
   normal-plane wedge RCIP interpolated by Chebyshev barycentric Lagrange
   interpolation in the local dihedral angle :math:`\\theta` (and arm-length
   ratio :math:`\\log \\gamma` when tilted), cutting total single-RHS FLOPs on
   the non-axisymmetric variable-dihedral curved ridge from ``>60`` down to
   ``<6`` equivalent uncompressed fine-mesh matvecs.
"""

from __future__ import annotations

from collections.abc import (
    Callable,  # noqa: F401 (get_type_hints on rebound dataclasses)
)

import numpy as np  # noqa: F401 (get_type_hints on rebound dataclasses)

from volumential.fmm.recursive_3d_rcip._lens_3d import (
    _assemble_axi_panel_modes as _assemble_axi_panel_modes,
    _dlp_axi_3d as _dlp_axi_3d,
    _solve_3d_lens_recursive_rcip as _solve_3d_lens_recursive_rcip,
)
from volumential.fmm.recursive_3d_rcip._ridge_direct import (
    _assemble_ridge_panel_batched as _assemble_ridge_panel_batched,
    _solve_3d_ridge_recursive_rcip as _solve_3d_ridge_recursive_rcip,
)
from volumential.fmm.recursive_3d_rcip._vertex_compress import (
    _build_3d_vertex_power_band_base as _build_3d_vertex_power_band_base,
    _Cluster3DCompression as _Cluster3DCompression,
    _compress_cluster_3d as _compress_cluster_3d,
    compute_adaptive_vertex_depth,
)
from volumential.fmm.recursive_3d_rcip._vertex_polyhedra import (
    TARGET_DISTANCE_BANDS,
    build_orthogonal_kite_polyhedron_domain,
    compute_midpoint_matched_edge_cuts,
    make_five_exterior_sources,
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    make_unseen_oblique_triangular_prism_domain,
    sample_stratified_interior_targets,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
    wrap_multipatch_box_hardened_domain,
)
from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _build_cluster_step_ops as _build_cluster_step_ops,
    _cluster_at_origin as _cluster_at_origin,
    _cluster_shell_quads as _cluster_shell_quads,
    _edge_cluster_dihedral_and_ratio as _edge_cluster_dihedral_and_ratio,
    _eval_face_quad_block as _eval_face_quad_block,
    _eval_face_quad_nodes as _eval_face_quad_nodes,
    composite_polar_sinh_quad,
    eval_face_quad_block_hardened,
)
from volumential.fmm.recursive_3d_rcip.corner_2d import (
    CornerArm2D,
    CornerCluster2D,
    PolygonCurve2D,
    RecursiveRCIP2DResult,
    _compress_single_corner_2d_fast as _compress_single_corner_2d_fast,
    _Corner2DCompression as _Corner2DCompression,
    _corner_2d_opening_and_ratio as _corner_2d_opening_and_ratio,
    _eval_2d_self_shell_mat as _eval_2d_self_shell_mat,
    _eval_2d_shell_close as _eval_2d_shell_close,
    _eval_corner_shell_2d as _eval_corner_shell_2d,
    _make_arc_arm as _make_arc_arm,
    _make_straight_arm as _make_straight_arm,
    _polygon_from_ccw_vertices as _polygon_from_ccw_vertices,
    _swap_lr_perm_2d as _swap_lr_perm_2d,
    benchmark_redheffer_doubling_2d,
    evaluate_2d_close_potential,
    make_2d_curved_corner,
    make_2d_lshape,
    make_2d_sharp_wedge,
    solve_2d_corner_recursive_rcip,
)
from volumential.fmm.recursive_3d_rcip.edge_geometry import (
    RecursiveRCIP3DEdgeResult,
    SphericalLens3D,
    VariableDihedralRidge3D,
    compute_ridge_equivalent_fine_matvecs,
    ridge_local_cross_section_params,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _build_2side_step_ops as _build_2side_step_ops,
    barycentric_lagrange_batch,
    barycentric_lagrange_matrix,
    dlp_kernel_2d,
    dlp_kernel_3d_diff_from_laplace,
    dlp_kernel_3d_split,
    free_space_green_2d,
    free_space_green_3d,
    gl_panel,
    sinh_polar_rect_quad,
    sinh_quad_1d,
    sinh_quad_1d_batch,
    step_prolongation_1d,
    trigonometric_interp_matrix,
)
from volumential.fmm.recursive_3d_rcip.redheffer import (
    RedhefferScattering,
    build_rcip_redheffer_step,
    redheffer_apply,
    redheffer_apply_level,
    redheffer_fixed_point,
    redheffer_power,
    redheffer_power_table,
    redheffer_star,
    schur_rcip_step,
)
from volumential.fmm.recursive_3d_rcip.ridge_chebyshev import (
    RidgeChebyshevRCIPOperator,
    _assemble_ridge_shell_block_fast as _assemble_ridge_shell_block_fast,
    _eval_ridge_shells_close_batch as _eval_ridge_shells_close_batch,
    build_3d_ridge_chebyshev_rcip_operator,
    solve_3d_curved_edge_recursive_rcip,
    solve_3d_ridge_chebyshev_rcip,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    HardenedVertexDomain3D,
    RecursiveRCIP3DVertexResult,
    RecursiveVertexDomain3D,
    SmoothCoarsePatch3D,
    VertexCluster3D,
    VertexConfig,
    VertexFace3D,
    _canonicalize_orthogonal_3face as _canonicalize_orthogonal_3face,
    _make_ball_octant_patch_eval as _make_ball_octant_patch_eval,
    _make_bilinear_flat_face as _make_bilinear_flat_face,
    _make_flat_vertex_face as _make_flat_vertex_face,
    make_recursive_ball_octant_domain,
    make_recursive_cube_domain,
    make_recursive_fichera_domain,
    make_recursive_multipatch_box_domain,
    make_recursive_tetrahedron_domain,
)
from volumential.fmm.recursive_3d_rcip.vertex_solver import (
    EquivalentFineMatvecCost,
    HardenedVertexSolveResult,
    compare_unmatched_vs_matched_skewed_vertex,
    compute_equivalent_fine_matvecs,
    compute_localized_window_sparsity,
    measure_3d_vertex_setup_scaling,
    solve_3d_vertex_recursive_rcip,
    solve_hardened_3d_vertex_rcip,
)
from volumential.fmm.recursive_3d_rcip.wedge_table import (
    ChebyshevWedgeRCIPTable,
    WedgeRCIPBlock,
    build_2d_wedge_rcip_block,
    build_chebyshev_wedge_rcip_table,
)


__all__ = [
    "TARGET_DISTANCE_BANDS",
    "ChebyshevWedgeRCIPTable",
    "CornerArm2D",
    "CornerCluster2D",
    "EquivalentFineMatvecCost",
    "HardenedVertexDomain3D",
    "HardenedVertexSolveResult",
    "PolygonCurve2D",
    "RecursiveRCIP2DResult",
    "RecursiveRCIP3DEdgeResult",
    "RecursiveRCIP3DVertexResult",
    "RecursiveVertexDomain3D",
    "RedhefferScattering",
    "RidgeChebyshevRCIPOperator",
    "SmoothCoarsePatch3D",
    "SphericalLens3D",
    "VariableDihedralRidge3D",
    "VertexCluster3D",
    "VertexConfig",
    "VertexFace3D",
    "WedgeRCIPBlock",
    "barycentric_lagrange_batch",
    "barycentric_lagrange_matrix",
    "benchmark_redheffer_doubling_2d",
    "build_2d_wedge_rcip_block",
    "build_3d_ridge_chebyshev_rcip_operator",
    "build_chebyshev_wedge_rcip_table",
    "build_orthogonal_kite_polyhedron_domain",
    "build_rcip_redheffer_step",
    "compare_unmatched_vs_matched_skewed_vertex",
    "composite_polar_sinh_quad",
    "compute_adaptive_vertex_depth",
    "compute_equivalent_fine_matvecs",
    "compute_localized_window_sparsity",
    "compute_midpoint_matched_edge_cuts",
    "compute_ridge_equivalent_fine_matvecs",
    "dlp_kernel_2d",
    "dlp_kernel_3d_diff_from_laplace",
    "dlp_kernel_3d_split",
    "eval_face_quad_block_hardened",
    "evaluate_2d_close_potential",
    "free_space_green_2d",
    "free_space_green_3d",
    "gl_panel",
    "make_2d_curved_corner",
    "make_2d_lshape",
    "make_2d_sharp_wedge",
    "make_five_exterior_sources",
    "make_recursive_ball_octant_domain",
    "make_recursive_cube_domain",
    "make_recursive_fichera_domain",
    "make_recursive_multipatch_box_domain",
    "make_recursive_tetrahedron_domain",
    "make_skewed_tetrahedron_domain",
    "make_unseen_asymmetric_4face_pyramid_domain",
    "make_unseen_oblique_triangular_prism_domain",
    "measure_3d_vertex_setup_scaling",
    "redheffer_apply",
    "redheffer_apply_level",
    "redheffer_fixed_point",
    "redheffer_power",
    "redheffer_power_table",
    "redheffer_star",
    "ridge_local_cross_section_params",
    "sample_stratified_interior_targets",
    "schur_rcip_step",
    "sinh_polar_rect_quad",
    "sinh_quad_1d",
    "sinh_quad_1d_batch",
    "solve_2d_corner_recursive_rcip",
    "solve_3d_curved_edge_recursive_rcip",
    "solve_3d_ridge_chebyshev_rcip",
    "solve_3d_vertex_recursive_rcip",
    "solve_hardened_3d_vertex_rcip",
    "step_prolongation_1d",
    "trigonometric_interp_matrix",
    "wrap_ball_octant_hardened_domain",
    "wrap_cube_hardened_domain",
    "wrap_fichera_hardened_domain",
    "wrap_multipatch_box_hardened_domain",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
