# SPDX-License-Identifier: MIT
"""Level-by-level recursive 3D RCIP, Redheffer doubling, and close evaluation."""

from __future__ import annotations

from collections.abc import Callable  # noqa: F401 (get_type_hints)

import numpy as np  # noqa: F401 (get_type_hints)

from . import (
    _lens_3d as _l3,
    _ridge_direct as _rd,
    _vertex_compress as _vc,
    _vertex_quad as _vq,
    corner_2d as _c2,
    primitives as _pr,
    ridge_chebyshev as _rc,
    vertex_domains as _vd,
)
from ._precond import (
    VertexBlockPreconditioner,
    build_vertex_bie_linear_operator,
    build_vertex_block_preconditioner,
)
from ._vertex_compress import compute_adaptive_vertex_depth
from ._vertex_polyhedra import (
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
from ._vertex_quad import composite_polar_sinh_quad, eval_face_quad_block_hardened
from .corner_2d import (
    CornerArm2D,
    CornerCluster2D,
    PolygonCurve2D,
    RecursiveRCIP2DResult,
    benchmark_redheffer_doubling_2d,
    evaluate_2d_close_potential,
    make_2d_curved_corner,
    make_2d_lshape,
    make_2d_sharp_wedge,
    solve_2d_corner_recursive_rcip,
)
from .edge_geometry import (
    RecursiveRCIP3DEdgeResult,
    SphericalLens3D,
    VariableDihedralRidge3D,
    compute_ridge_equivalent_fine_matvecs,
    ridge_local_cross_section_params,
)
from .primitives import (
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
from .redheffer import (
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
from .ridge_chebyshev import (
    RidgeChebyshevRCIPOperator,
    build_3d_ridge_chebyshev_rcip_operator,
    solve_3d_curved_edge_recursive_rcip,
    solve_3d_ridge_chebyshev_rcip,
)
from .vertex_domains import (
    HardenedVertexDomain3D,
    RecursiveRCIP3DVertexResult,
    RecursiveVertexDomain3D,
    SmoothCoarsePatch3D,
    VertexCluster3D,
    VertexConfig,
    VertexFace3D,
    make_recursive_ball_octant_domain,
    make_recursive_cube_domain,
    make_recursive_fichera_domain,
    make_recursive_multipatch_box_domain,
    make_recursive_tetrahedron_domain,
)
from .vertex_solver import (
    EquivalentFineMatvecCost,
    HardenedVertexSolveResult,
    compare_unmatched_vs_matched_skewed_vertex,
    compute_equivalent_fine_matvecs,
    compute_localized_window_sparsity,
    measure_3d_vertex_setup_scaling,
    solve_3d_vertex_recursive_rcip,
    solve_hardened_3d_vertex_rcip,
)
from .wedge_table import (
    ChebyshevWedgeRCIPTable,
    WedgeRCIPBlock,
    build_2d_wedge_rcip_block,
    build_chebyshev_wedge_rcip_table,
)


_assemble_axi_panel_modes = _l3._assemble_axi_panel_modes
_dlp_axi_3d = _l3._dlp_axi_3d
_solve_3d_lens_recursive_rcip = _l3._solve_3d_lens_recursive_rcip
_assemble_ridge_panel_batched = _rd._assemble_ridge_panel_batched
_solve_3d_ridge_recursive_rcip = _rd._solve_3d_ridge_recursive_rcip
_build_3d_vertex_power_band_base = _vc._build_3d_vertex_power_band_base
_Cluster3DCompression = _vc._Cluster3DCompression
_compress_cluster_3d = _vc._compress_cluster_3d
_build_cluster_step_ops = _vq._build_cluster_step_ops
_cluster_at_origin = _vq._cluster_at_origin
_cluster_shell_quads = _vq._cluster_shell_quads
_edge_cluster_dihedral_and_ratio = _vq._edge_cluster_dihedral_and_ratio
_eval_face_quad_block = _vq._eval_face_quad_block
_eval_face_quad_nodes = _vq._eval_face_quad_nodes
_compress_single_corner_2d_fast = _c2._compress_single_corner_2d_fast
_Corner2DCompression = _c2._Corner2DCompression
_corner_2d_opening_and_ratio = _c2._corner_2d_opening_and_ratio
_eval_2d_self_shell_mat = _c2._eval_2d_self_shell_mat
_eval_2d_shell_close = _c2._eval_2d_shell_close
_eval_corner_shell_2d = _c2._eval_corner_shell_2d
_make_arc_arm = _c2._make_arc_arm
_make_straight_arm = _c2._make_straight_arm
_polygon_from_ccw_vertices = _c2._polygon_from_ccw_vertices
_swap_lr_perm_2d = _c2._swap_lr_perm_2d
_build_2side_step_ops = _pr._build_2side_step_ops
_assemble_ridge_shell_block_fast = _rc._assemble_ridge_shell_block_fast
_eval_ridge_shells_close_batch = _rc._eval_ridge_shells_close_batch
_canonicalize_orthogonal_3face = _vd._canonicalize_orthogonal_3face
_make_ball_octant_patch_eval = _vd._make_ball_octant_patch_eval
_make_bilinear_flat_face = _vd._make_bilinear_flat_face
_make_flat_vertex_face = _vd._make_flat_vertex_face

__all__ = [
    "TARGET_DISTANCE_BANDS", "ChebyshevWedgeRCIPTable", "CornerArm2D",
    "CornerCluster2D", "EquivalentFineMatvecCost", "HardenedVertexDomain3D",
    "HardenedVertexSolveResult", "PolygonCurve2D", "RecursiveRCIP2DResult",
    "RecursiveRCIP3DEdgeResult", "RecursiveRCIP3DVertexResult",
    "RecursiveVertexDomain3D", "RedhefferScattering", "RidgeChebyshevRCIPOperator",
    "SmoothCoarsePatch3D", "SphericalLens3D", "VariableDihedralRidge3D",
    "VertexBlockPreconditioner", "VertexCluster3D", "VertexConfig",
    "VertexFace3D", "WedgeRCIPBlock",
    "barycentric_lagrange_batch", "barycentric_lagrange_matrix",
    "benchmark_redheffer_doubling_2d", "build_2d_wedge_rcip_block",
    "build_3d_ridge_chebyshev_rcip_operator", "build_chebyshev_wedge_rcip_table",
    "build_orthogonal_kite_polyhedron_domain", "build_rcip_redheffer_step",
    "build_vertex_bie_linear_operator", "build_vertex_block_preconditioner",
    "compare_unmatched_vs_matched_skewed_vertex", "composite_polar_sinh_quad",
    "compute_adaptive_vertex_depth", "compute_equivalent_fine_matvecs",
    "compute_localized_window_sparsity", "compute_midpoint_matched_edge_cuts",
    "compute_ridge_equivalent_fine_matvecs", "dlp_kernel_2d",
    "dlp_kernel_3d_diff_from_laplace", "dlp_kernel_3d_split",
    "eval_face_quad_block_hardened", "evaluate_2d_close_potential",
    "free_space_green_2d", "free_space_green_3d", "gl_panel",
    "make_2d_curved_corner", "make_2d_lshape", "make_2d_sharp_wedge",
    "make_five_exterior_sources", "make_recursive_ball_octant_domain",
    "make_recursive_cube_domain", "make_recursive_fichera_domain",
    "make_recursive_multipatch_box_domain", "make_recursive_tetrahedron_domain",
    "make_skewed_tetrahedron_domain",
    "make_unseen_asymmetric_4face_pyramid_domain",
    "make_unseen_oblique_triangular_prism_domain",
    "measure_3d_vertex_setup_scaling", "redheffer_apply",
    "redheffer_apply_level", "redheffer_fixed_point", "redheffer_power",
    "redheffer_power_table", "redheffer_star", "ridge_local_cross_section_params",
    "sample_stratified_interior_targets", "schur_rcip_step",
    "sinh_polar_rect_quad", "sinh_quad_1d", "sinh_quad_1d_batch",
    "solve_2d_corner_recursive_rcip", "solve_3d_curved_edge_recursive_rcip",
    "solve_3d_ridge_chebyshev_rcip", "solve_3d_vertex_recursive_rcip",
    "solve_hardened_3d_vertex_rcip", "step_prolongation_1d",
    "trigonometric_interp_matrix", "wrap_ball_octant_hardened_domain",
    "wrap_cube_hardened_domain", "wrap_fichera_hardened_domain",
    "wrap_multipatch_box_hardened_domain",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        _o.__module__ = __name__
del _n, _o
