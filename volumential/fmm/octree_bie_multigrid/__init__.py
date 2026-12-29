# SPDX-License-Identifier: MIT
"""Mesh-generic, PDE-generic, RCIP-compatible octree BIE multigrid.

Implements an :math:`O(N)` algebraic-geometric multigrid preconditioner
for boundary integral equations across all three classical operator orders
(:math:`2s = -1` first-kind single-layer, :math:`2s = 0` second-kind
double-layer / CFIE, and :math:`2s = +1` first-kind hypersingular) and
both scalar and 3D vector PDE systems (Laplace, Yukawa, Helmholtz CFIE,
3D rotated anisotropic diffusion, 3D Stokes, and 3D Navier linear
elasticity), built directly on a sparse occupied 2D quadtree or 3D octree
without any coarse surface remeshing.

Prior Literature
----------------
This module builds directly on five foundational lines of prior work:

- **FMM-box multigrid without coarse surface meshes for single-layer BIEs**:
  Steinbach (2003) and Of (2006, PhD thesis; 2007, *Bericht 0807*, TU Graz;
  2008), who introduced box-local hierarchical spaces directly on an FMM
  octree for :math:`H^{-1/2}` single-layer equations.
- **Coarse-mesh-free multigrid for hypersingular BIEs**:
  Hackbusch, L\\"ohndorf & Sauter (2005/2006), who constructed coarse-mesh-free
  multigrid hierarchies for :math:`H^{+1/2}` hypersingular operators via
  hierarchical node thinning.
- **Restricted 3D octree hat/spline functions & local surface-sheet splitting**:
  Chuang, Luo, Brown, Rusinkiewicz & Kazhdan (2009) and Chuang & Kazhdan
  (2015), who introduced restricted 3D octree trilinear/spline bases and
  local surface-sheet splitting for surface Poisson PDEs in computer graphics.
- **Hierarchical rank-structured (:math:`\\mathcal{H}^2`) multigrid**:
  Sushnikova, Turkiyyah, Chow & Keyes (2026, *SIAM Journal on Scientific
  Computing* 48(1):A286--A308; ``arXiv:2501.17656``), who introduced
  :math:`\\mathcal{H}^2`-MG combining nested :math:`\\mathcal{H}^2`-matrix
  representations with algebraic multigrid cycles for dense kernel and BIE
  linear systems.
- **Inverse Fast Multipole Method (IFMM) preconditioners**:
  Ambikasaran & Darve (2014, ``arXiv:1407.1572``) and Coulier, Pouransari &
  Darve (2017, *SIAM Journal on Scientific Computing* 39(3):A761--A796;
  ``arXiv:1508.01835``), who use FMM/:math:`\\mathcal{H}^2` tree structures
  directly for fast approximate factorization and black-box preconditioning
  of dense BIE systems.

Architecture
------------
1. **Mesh-Generic Sparse Occupied Box Tree**
   (:class:`~volumential.tree.occupied.OccupiedBoxTree`):
   Partitions arbitrary boundary quadrature nodes (quad patches, unstructured
   triangles, 2D graded corner meshes, or general surface point clouds) into
   occupied Cartesian boxes with exact PDE admissibility near-neighbor
   (List-1) and well-separated interaction (List-2) lists.
2. **Unified Operator-Order Bases** (:class:`OrthonormalBoxLevel`,
   :class:`TrilinearHatLevel`, and :func:`auto_multigrid_config`):

   - *Order* :math:`2s = 0` *(SKIE)*: per-box :math:`W^{1/2}`-orthonormal
     Legendre bases :math:`Q_B` (:math:`Q_B^H Q_B = I`, or
     :math:`I_3 \\otimes Q_B` for 3D vector PDEs) with topology-general
     :math:`k_B \\ge 1` local-sheet splitting and selective algebraic List-1
     strong-coupling smoothing.
   - *Order* :math:`2s = -1` *(Single-layer FKIE)*: per-box
     :math:`S_{BB}`-energy-orthonormal bases (:math:`Q_B^T S_{BB} Q_B = I`)
     with Lanczos-damped symmetric W-cycles for PCG.
   - *Order* :math:`2s = +1` *(Hypersingular FKIE)*: :math:`C^0`-conforming
     sheet-split trilinear octree hats (:class:`TrilinearHatLevel`) with exact
     dyadic ``1, 1/2, 1/4, 1/8`` refinement stencils, coupled per-vertex
     :math:`k_v \\times k_v` sheet-block smoothing, and zero overlapping
     Schwarz.
3. **Dipole-Separated Skeleton List-2 Interactions**:
   Double-layer kernels :math:`\\nabla_y G(\\mathbf{x}-\\mathbf{y}) \\cdot
   \\mathbf{n}(\\mathbf{y})` and 3D vector stresslet / traction kernels
   :math:`\\mathcal{D}_{ija}(\\mathbf{x}-\\mathbf{y}) n_a(\\mathbf{y})` are
   factored into smooth coordinate tensors multiplied by per-box dipole
   moment matrices, remaining accurate even when a coarse box straddles a
   sharp corner, edge, or vertex.
4. **PDE-Genericity & RCIP Corner/Edge/Vertex Coupling**:
   Supports scalar Laplace, Yukawa, Helmholtz CFIE, non-classical 3D rotated
   anisotropic diffusion (:mod:`volumential.fmm.nonclassical_pde_fmm`), 3D
   vector Stokes (Stokeslet + Stresslet), and 3D Navier linear elasticity
   (Kelvinlet + Traction), and couples directly to RCIP-compressed corner,
   curved-edge, and vertex systems (:mod:`volumential.fmm.recursive_3d_rcip`).
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: F401
from typing import Literal  # noqa: F401

import numpy as np  # noqa: F401
from scipy import sparse as sps  # noqa: F401

from volumential.fmm.nonclassical_pde_fmm import NonClassicalPDESpec  # noqa: F401
from volumential.fmm.octree_bie_multigrid.hat_topology import (
    _build_sheet_split_trilinear_hat_topology,  # noqa: F401
    _build_trilinear_child_to_parent_shifts,  # noqa: F401
    _build_trilinear_hat_topology as _build_trilinear_hat_topology,
    _eval_trilinear_local_basis as _eval_trilinear_local_basis,
    _sheets_connected_at_vertex as _sheets_connected_at_vertex,
    _trilinear_corner_offsets as _trilinear_corner_offsets,
)
from volumential.fmm.octree_bie_multigrid.hypersingular_bie import (
    TriangularHypersingularBIEOperator,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    _aniso_inv_and_pref as _aniso_inv_and_pref,
    _build_bsr_from_box_pairs as _build_bsr_from_box_pairs,
    _build_reverse_pair_map as _build_reverse_pair_map,
    _eval_list2_blocks_batched as _eval_list2_blocks_batched,
    _eval_list2_skel_kernels as _eval_list2_skel_kernels,
    _eval_vec_list2_blocks_batched as _eval_vec_list2_blocks_batched,
    _eval_vec_list2_skel_kernels as _eval_vec_list2_skel_kernels,
    _symmetrize_box_pair_blocks as _symmetrize_box_pair_blocks,
    eval_multigrid_dl_grad_y,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_dl_tensor,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.linalg import (
    _apply_csr_gs_sweep as _apply_csr_gs_sweep,
    _batch_invert_blocks as _batch_invert_blocks,
    _batch_ras_own_rows as _batch_ras_own_rows,
    _compute_block_norm as _compute_block_norm,
    _estimate_complex_smoother_omega as _estimate_complex_smoother_omega,
    _estimate_spd_smoother_omega as _estimate_spd_smoother_omega,
    _safe_invert_small_block as _safe_invert_small_block,
    _safe_invert_spd_block as _safe_invert_spd_block,
    _safe_invert_spd_pinv_block as _safe_invert_spd_pinv_block,
    _safe_ras_own_rows as _safe_ras_own_rows,
    _safe_spd_cholesky_factor as _safe_spd_cholesky_factor,
)
from volumential.fmm.octree_bie_multigrid.meshes import (
    TriangularSurfaceMesh,
    _build_ring_unit_sphere_triangulation as _build_ring_unit_sphere_triangulation,
    _build_touching_tri_neighbors as _build_touching_tri_neighbors,
    _eval_curved_tri_with_tangents as _eval_curved_tri_with_tangents,
    _translate_tri_mesh as _translate_tri_mesh,
    combine_tri_meshes,
    make_concentric_shells_tri_mesh,
    make_icosphere_tri_mesh,
    make_perforated_plate_tri_mesh,
    make_prolate_spheroid_tri_mesh,
    make_three_fiber_bundle_tri_mesh,
    make_three_spheres_tri_mesh,
    make_triangulated_wavy_torus_mesh,
    make_twisted_ribbon_tri_mesh,
    make_two_fiber_bundle_tri_mesh,
    make_two_spheres_tri_mesh,
    make_two_wavy_tori_tri_mesh,
)
from volumential.fmm.octree_bie_multigrid.multigrid import (
    OctreeBIEMultigrid,
)
from volumential.fmm.octree_bie_multigrid.quadrature import (
    _fe_triangle_basis_and_grad as _fe_triangle_basis_and_grad,
    _triangle_closest_point_uv as _triangle_closest_point_uv,
    _triangle_duffy_self_nodes as _triangle_duffy_self_nodes,
    _triangle_dunavant_rule as _triangle_dunavant_rule,
    _triangle_lagrange_eval as _triangle_lagrange_eval,
    _triangle_near_singular_sinh_nodes as _triangle_near_singular_sinh_nodes,
)
from volumential.fmm.octree_bie_multigrid.rcip import (
    CornerVCycleComparisonResult,
    build_2d_graded_corner_bie,
    build_2d_rcip_compressed_bie,
    run_2d_corner_vcycle_comparison,
    run_3d_cube_vertex_rcip_vcycle,
    run_3d_lens_rcip_vcycle,
)
from volumential.fmm.octree_bie_multigrid.sheets import (
    _compute_boundary_entities as _compute_boundary_entities,
    _compute_element_normals as _compute_element_normals,
    _group_child_sheets_topology as _group_child_sheets_topology,
    _LocalSheetMeta as _LocalSheetMeta,
    _partition_mesh_topology_sheets as _partition_mesh_topology_sheets,
    _partition_normal_sheets as _partition_normal_sheets,
    _partition_point_cloud_6d_sheets as _partition_point_cloud_6d_sheets,
    _prefilter_entity_neighbors as _prefilter_entity_neighbors,
    _prefilter_entity_neighbors_csr as _prefilter_entity_neighbors_csr,
    _refine_component_normal_wrap as _refine_component_normal_wrap,
)
from volumential.fmm.octree_bie_multigrid.solvers import (
    solve_bie_gmres_mg,
    solve_bie_pcg_mg,
)
from volumential.fmm.octree_bie_multigrid.surface_bie import (
    AnisotropicPatchBIEOperator,
    TriangularSurfaceBIEOperator,
    _detect_close_sheet_pairs_and_mismatch as _detect_close_sheet_pairs_and_mismatch,
)
from volumential.fmm.octree_bie_multigrid.tree import (
    _batched_bounded_skeleton_id as _batched_bounded_skeleton_id,
    _bounded_skeleton_id as _bounded_skeleton_id,
    _near_offsets_for_spec as _near_offsets_for_spec,
    _rank_revealing_orthonormal_basis as _rank_revealing_orthonormal_basis,
    _scale_points_isotropically as _scale_points_isotropically,
    _select_qr_skeletons as _select_qr_skeletons,
    build_occupied_box_tree,
)
from volumential.fmm.octree_bie_multigrid.types import (
    _SPD_CYCLE_MODES as _SPD_CYCLE_MODES,
    _VALID_BASIS_MODES as _VALID_BASIS_MODES,
    _VALID_CYCLE_MODES as _VALID_CYCLE_MODES,
    _VALID_MG_FAMILIES as _VALID_MG_FAMILIES,
    _VALID_SCHWARZ_VARIANTS as _VALID_SCHWARZ_VARIANTS,
    _VALID_SHEET_SPLIT_STRS as _VALID_SHEET_SPLIT_STRS,
    _VALID_SMOOTHER_MODES as _VALID_SMOOTHER_MODES,
    _VALID_STRONG_NORMS as _VALID_STRONG_NORMS,
    _VECTOR_MG_FAMILIES as _VECTOR_MG_FAMILIES,
    BasisMode,
    CycleMode,
    CycleType,
    List2BuildMode,
    MatvecBackendMode,
    MGKernelFamily,
    MultigridKernelSpec,
    OctreeMGResult,
    OctreeMultigridConfig,
    OctreeMultigridStats,
    OperatorOrder,
    OrthonormalBoxLevel,
    SchwarzVariant,
    SheetSplitMode,
    SmootherMode,
    StrongCouplingNorm,
    TopLevelMode,
    TrilinearHatLevel,
    _mg_arr_f64 as _mg_arr_f64,
    _mg_arr_i32 as _mg_arr_i32,
    _mg_arr_i64 as _mg_arr_i64,
    _slender_bottom_box_guard as _slender_bottom_box_guard,
    auto_multigrid_config,
)
from volumential.fmm.octree_bie_multigrid.vector_bie import (
    TriangularVectorSurfaceBIEOperator,
)


__all__ = [
    "AnisotropicPatchBIEOperator",
    "BasisMode",
    "CornerVCycleComparisonResult",
    "CycleMode",
    "CycleType",
    "List2BuildMode",
    "MGKernelFamily",
    "MatvecBackendMode",
    "MultigridKernelSpec",
    "OctreeBIEMultigrid",
    "OctreeMGResult",
    "OctreeMultigridConfig",
    "OctreeMultigridStats",
    "OperatorOrder",
    "OrthonormalBoxLevel",
    "SchwarzVariant",
    "SheetSplitMode",
    "SmootherMode",
    "StrongCouplingNorm",
    "TopLevelMode",
    "TriangularHypersingularBIEOperator",
    "TriangularSurfaceBIEOperator",
    "TriangularSurfaceMesh",
    "TriangularVectorSurfaceBIEOperator",
    "TrilinearHatLevel",
    "auto_multigrid_config",
    "build_2d_graded_corner_bie",
    "build_2d_rcip_compressed_bie",
    "build_occupied_box_tree",
    "combine_tri_meshes",
    "eval_multigrid_dl_grad_y",
    "eval_multigrid_dl_kernel",
    "eval_multigrid_sl_kernel",
    "eval_multigrid_vec_dl_kernel",
    "eval_multigrid_vec_dl_tensor",
    "eval_multigrid_vec_sl_kernel",
    "make_concentric_shells_tri_mesh",
    "make_icosphere_tri_mesh",
    "make_perforated_plate_tri_mesh",
    "make_prolate_spheroid_tri_mesh",
    "make_three_fiber_bundle_tri_mesh",
    "make_three_spheres_tri_mesh",
    "make_triangulated_wavy_torus_mesh",
    "make_twisted_ribbon_tri_mesh",
    "make_two_fiber_bundle_tri_mesh",
    "make_two_spheres_tri_mesh",
    "make_two_wavy_tori_tri_mesh",
    "run_2d_corner_vcycle_comparison",
    "run_3d_cube_vertex_rcip_vcycle",
    "run_3d_lens_rcip_vcycle",
    "solve_bie_gmres_mg",
    "solve_bie_pcg_mg",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if (
        _export_obj is not None
        and getattr(_export_obj, "__module__", "").startswith(f"{__name__}.")
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
