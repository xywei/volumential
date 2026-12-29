# SPDX-License-Identifier: MIT
"""Hardened 3D vertex RCIP: strip-width matching, close eval, and multi-source suite.

Extends :mod:`volumential.fmm.recursive_3d_rcip` without modifying it, adding:

1. **Empirical edge-midpoint strip-width matching on skewed 3D vertices**
   (:func:`compute_midpoint_matched_edge_cuts`,
   :func:`make_skewed_tetrahedron_domain`,
   :func:`make_unseen_asymmetric_4face_pyramid_domain`):
   two-stage recursive 3D vertex RCIP where every edge meeting at a skewed
   polyhedral vertex matches physical perpendicular strip widths across both
   incident faces at the edge midpoint and vertex-edge seams.  Because
   midpoint strip-width matching is an empirical geometric grading heuristic,
   this module supports direct unmatched-vs-matched comparisons on both a
   skewed tetrahedron and an independently constructed unseen asymmetric
   4-face skewed pyramid.
2. **Metric-isotropic composite polar-sinh close evaluation down to
   :math:`10^{-6} h`** (:func:`composite_polar_sinh_quad`,
   :func:`eval_face_quad_block_hardened`):
   replaces single-panel 1D ``sinh`` quadrature and orthogonal-only flat
   projections with exact non-orthogonal Gram / projected Gauss-Newton
   closest-point search and composite radial-``sinh`` polar quadrature, plus
   full downward fine-density reconstruction on both vertex and edge clusters.
3. **Multi-source and stratified 100+ random-target evaluation harness**
   (:func:`make_five_exterior_sources`,
   :func:`sample_stratified_interior_targets`,
   :func:`solve_hardened_3d_vertex_rcip`):
   reuses compressed local RCIP operators and complementary coupling across
   5 distinct exterior sources (explicitly including a near-boundary source at
   distance :math:`0.5 h`) and evaluates 100+ stratified random interior
   targets across log-distance bands from :math:`h` down to :math:`10^{-6} h`.
4. **Transparent equivalent-fine-matvec cost model**
   (:class:`EquivalentFineMatvecCost`,
   :func:`compute_equivalent_fine_matvecs`):
   explicitly counts local recursive RCIP setup FLOPs and compressed GMRES
   solve FLOPs normalized by a clearly stated uncompressed fine-mesh dense
   matvec unit.
"""

from __future__ import annotations

from volumential.fmm.vertex_rcip_hardening.cluster_compression import (
    _build_cluster_step_ops_matched as _build_cluster_step_ops_matched,
    _cluster_shell_quads_matched as _cluster_shell_quads_matched,
    _compress_cluster_hardened as _compress_cluster_hardened,
    _HardenedClusterCompression as _HardenedClusterCompression,
    _reconstruct_cluster_fine_shells as _reconstruct_cluster_fine_shells,
)
from volumential.fmm.vertex_rcip_hardening.cost import (
    EquivalentFineMatvecCost,
    HardenedVertexSolveResult,
    compute_adaptive_vertex_depth,
    compute_equivalent_fine_matvecs,
)
from volumential.fmm.vertex_rcip_hardening.domains import (
    _box_signed_distance as _box_signed_distance,
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    make_unseen_oblique_triangular_prism_domain,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
    wrap_multipatch_box_hardened_domain,
)
from volumential.fmm.vertex_rcip_hardening.geometry import (
    HardenedVertexDomain3D,
    _convex_polyhedron_signed_distance as _convex_polyhedron_signed_distance,
    _decompose_triangle_two_stage as _decompose_triangle_two_stage,
    _graded_edge_breaks as _graded_edge_breaks,
    _make_flat_bilinear_face as _make_flat_bilinear_face,
    _make_flat_parallelogram_face as _make_flat_parallelogram_face,
    _polyhedron_exact_distance_to_faces as _polyhedron_exact_distance_to_faces,
    build_orthogonal_kite_polyhedron_domain,
    compute_midpoint_matched_edge_cuts,
)
from volumential.fmm.vertex_rcip_hardening.quadrature import (
    _bary_matrix_quiet as _bary_matrix_quiet,
    _closest_point_flat_quad as _closest_point_flat_quad,
    _closest_point_general_quad as _closest_point_general_quad,
    _composite_sinh_1d_batch as _composite_sinh_1d_batch,
    _eval_face_quad_nodes_fast as _eval_face_quad_nodes_fast,
    _gl_panel as _gl_panel,
    _leggauss_cached as _leggauss_cached,
    _quad_n_dof as _quad_n_dof,
    _quad_orders as _quad_orders,
    composite_polar_sinh_quad,
    eval_face_quad_block_hardened,
)
from volumential.fmm.vertex_rcip_hardening.sampling import (
    TARGET_DISTANCE_BANDS,
    _place_exterior_source_at_distance as _place_exterior_source_at_distance,
    make_five_exterior_sources,
    sample_stratified_interior_targets,
)
from volumential.fmm.vertex_rcip_hardening.solver import (
    _solve_two_stage_vertex_rcip as _solve_two_stage_vertex_rcip,
    compare_unmatched_vs_matched_skewed_vertex,
    solve_hardened_3d_vertex_rcip,
)
from volumential.fmm.vertex_rcip_hardening.two_stage_ops import (
    _build_kite_core_faces as _build_kite_core_faces,
    _build_kite_core_step_ops as _build_kite_core_step_ops,
    _build_kite_shell_quads as _build_kite_shell_quads,
    _build_param_core_quads as _build_param_core_quads,
    _build_param_shell_quads as _build_param_shell_quads,
    _detect_vertex_edges_signed as _detect_vertex_edges_signed,
    _edge_station_indices as _edge_station_indices,
    _eval_2d_wedge_strip_early_stop as _eval_2d_wedge_strip_early_stop,
    _eval_face_obj_quads_mat as _eval_face_obj_quads_mat,
    _get_2d_wedge_defect_cached as _get_2d_wedge_defect_cached,
    _side_quad as _side_quad,
    _unwind_2d_wedge_strip_quads as _unwind_2d_wedge_strip_quads,
)


__all__ = [
    "TARGET_DISTANCE_BANDS",
    "EquivalentFineMatvecCost",
    "HardenedVertexDomain3D",
    "HardenedVertexSolveResult",
    "build_orthogonal_kite_polyhedron_domain",
    "compare_unmatched_vs_matched_skewed_vertex",
    "composite_polar_sinh_quad",
    "compute_adaptive_vertex_depth",
    "compute_equivalent_fine_matvecs",
    "compute_midpoint_matched_edge_cuts",
    "eval_face_quad_block_hardened",
    "make_five_exterior_sources",
    "make_skewed_tetrahedron_domain",
    "make_unseen_asymmetric_4face_pyramid_domain",
    "make_unseen_oblique_triangular_prism_domain",
    "sample_stratified_interior_targets",
    "solve_hardened_3d_vertex_rcip",
    "wrap_ball_octant_hardened_domain",
    "wrap_cube_hardened_domain",
    "wrap_fichera_hardened_domain",
    "wrap_multipatch_box_hardened_domain",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
