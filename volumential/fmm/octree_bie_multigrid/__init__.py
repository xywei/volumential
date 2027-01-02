# SPDX-License-Identifier: MIT
"""Mesh-generic, PDE-generic, RCIP-compatible 2D/3D octree BIE multigrid."""

from __future__ import annotations

from volumential.fmm.octree_bie_multigrid.kernels import (
    _eval_vec_list2_blocks_batched as _eval_vec_list2_blocks_batched,
    build_occupied_box_tree,
    eval_multigrid_dl_grad_y,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_dl_tensor,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.meshes import (
    TriangularSurfaceMesh,
    _build_touching_tri_neighbors as _build_touching_tri_neighbors,
    _triangle_dunavant_rule as _triangle_dunavant_rule,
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
from volumential.fmm.octree_bie_multigrid.multigrid import OctreeBIEMultigrid
from volumential.fmm.octree_bie_multigrid.operators import (
    AnisotropicPatchBIEOperator,
    TriangularHypersingularBIEOperator,
    TriangularSurfaceBIEOperator,
    TriangularVectorSurfaceBIEOperator,
)
from volumential.fmm.octree_bie_multigrid.rcip import (
    CornerVCycleComparisonResult,
    build_2d_graded_corner_bie,
    build_2d_rcip_compressed_bie,
    run_2d_corner_vcycle_comparison,
    run_3d_cube_vertex_rcip_vcycle,
    run_3d_lens_rcip_vcycle,
)
from volumential.fmm.octree_bie_multigrid.solvers import (
    solve_bie_gmres_mg,
    solve_bie_pcg_mg,
)
from volumential.fmm.octree_bie_multigrid.types import (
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
    auto_multigrid_config,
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

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        _o.__module__ = __name__
del _n, _o
