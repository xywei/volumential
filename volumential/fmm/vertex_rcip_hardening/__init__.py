# SPDX-License-Identifier: MIT
"""Backwards-compatible facade over the unified 3D vertex RCIP core.

Re-exports all hardened 3D vertex RCIP domain, quadrature, compression, cost,
and solver entry points from :mod:`volumential.fmm.recursive_3d_rcip`.

.. py:class:: HardenedVertexDomain3D
   :noindexentry:

   Re-export of :class:`volumential.fmm.recursive_3d_rcip.HardenedVertexDomain3D`.

.. py:function:: solve_hardened_3d_vertex_rcip(*args, **kwargs)
   :noindexentry:

   Re-export of
   :func:`volumential.fmm.recursive_3d_rcip.solve_hardened_3d_vertex_rcip`.
"""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_compress import (
    _Cluster3DCompression as _HardenedClusterCompression,  # noqa: F401
    _compress_cluster_hardened as _compress_cluster_hardened,
    _reconstruct_cluster_fine_shells as _reconstruct_cluster_fine_shells,
    compute_adaptive_vertex_depth,
)
from volumential.fmm.recursive_3d_rcip._vertex_polyhedra import (
    TARGET_DISTANCE_BANDS,
    _box_signed_distance as _box_signed_distance,
    _convex_polyhedron_signed_distance as _convex_polyhedron_signed_distance,
    _decompose_triangle_two_stage as _decompose_triangle_two_stage,
    _graded_edge_breaks as _graded_edge_breaks,
    _place_exterior_source_at_distance as _place_exterior_source_at_distance,
    _polyhedron_exact_distance_to_faces as _polyhedron_exact_distance_to_faces,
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
    _build_cluster_step_ops as _build_cluster_step_ops_matched,  # noqa: F401
    _closest_point_flat_quad as _closest_point_flat_quad,
    _closest_point_general_quad as _closest_point_general_quad,
    _cluster_shell_quads as _cluster_shell_quads_matched,  # noqa: F401
    _composite_sinh_1d_batch as _composite_sinh_1d_batch,
    _eval_face_quad_nodes as _eval_face_quad_nodes_fast,  # noqa: F401
    _quad_n_dof as _quad_n_dof,
    _quad_orders as _quad_orders,
    composite_polar_sinh_quad,
    eval_face_quad_block_hardened,
)
from volumential.fmm.recursive_3d_rcip._vertex_two_stage import (
    _build_kite_core_faces as _build_kite_core_faces,
    _build_kite_core_step_ops as _build_kite_core_step_ops,
    _build_kite_shell_quads as _build_kite_shell_quads,
    _compress_two_stage_clusters as _compress_two_stage_clusters,
    _detect_vertex_edges_signed as _detect_vertex_edges_signed,
    _edge_station_indices as _edge_station_indices,
    _eval_2d_wedge_strip_early_stop as _eval_2d_wedge_strip_early_stop,
    _eval_face_obj_quads_mat as _eval_face_obj_quads_mat,
    _evaluate_two_stage_potentials as _evaluate_two_stage_potentials,
    _get_2d_wedge_defect_cached as _get_2d_wedge_defect_cached,
    _side_quad as _side_quad,
    _unwind_2d_wedge_strip_quads as _unwind_2d_wedge_strip_quads,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _bary_matrix_quiet as _bary_matrix_quiet,
    _leggauss_cached as _leggauss_cached,
    gl_panel as _gl_panel,  # noqa: F401
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    HardenedVertexDomain3D,
    _make_flat_bilinear_face as _make_flat_bilinear_face,
    _make_flat_vertex_face as _make_flat_parallelogram_face,  # noqa: F401
)
from volumential.fmm.recursive_3d_rcip.vertex_solver import (
    EquivalentFineMatvecCost,
    HardenedVertexSolveResult,
    _solve_two_stage_vertex_rcip as _solve_two_stage_vertex_rcip,
    compare_unmatched_vs_matched_skewed_vertex,
    compute_equivalent_fine_matvecs,
    solve_hardened_3d_vertex_rcip,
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
