# SPDX-License-Identifier: MIT
"""Curved-cell local polynomial extension, lender rule, panel splitting, and BVPs.

Implements a modular 3D cut-cell source-extension and boundary-discretization
framework for Laplace, Yukawa, and Helmholtz volume potentials and Dirichlet,
Neumann, and Mixed/Robin boundary value problems on uniform and 2:1 balanced
adaptive octrees.
"""

from __future__ import annotations

from volumential.fmm.cutcell_local_fit._normal_hybrid import (
    NormalCollarRecord,
    load_extension_geometry,
    save_extension_geometry,
)
from volumential.fmm.cutcell_local_fit.adaptive import (
    AdaptiveCutCellExtension,
    AdaptiveExtensionResult,
    BalancedOctree3D,
)
from volumential.fmm.cutcell_local_fit.basis import (
    candidate_box_schedule,
    eval_legendre_product_basis,
    roberts_r3_sequence,
    select_order_adaptive_params,
)
from volumential.fmm.cutcell_local_fit.benchmarks import (
    BenchmarkSource3D,
    add_nodal_noise,
    make_benchmark_body,
    make_benchmark_source,
)
from volumential.fmm.cutcell_local_fit.bvp import (
    CutCellBVPResult,
    adaptive_volume_potential_at_points,
    solve_adaptive_cutcell_laplace_bvp,
    solve_cutcell_bvp,
    solve_cutcell_laplace_bvp,
)
from volumential.fmm.cutcell_local_fit.extension import (
    ExtensionDiagnostics,
    LenderReachData,
    LocalCutCellExtension,
    LocalExtensionResult,
    select_lender_and_degree,
)
from volumential.fmm.cutcell_local_fit.lens import (
    LensDomain3D,
    LensDrawAuditResult,
    LensTargetSet,
    draw_lens_target_set,
    run_fixed_lens_target_draw_suite,
)
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutCellFitRecord,
    CutPieceGeometry,
    compute_cut_piece,
    filter_connected_samples,
    select_ordinary_leaf_degree,
)
from volumential.fmm.cutcell_local_fit.panels import (
    FaceJumpIndex,
    PanelRefinementResult,
    adapt_panels_by_direct_misfit,
    adapt_panels_by_face_jumps,
    compute_panel_jump_indicator,
    direct_panel_misfit,
)
from volumential.fmm.cutcell_local_fit.surface import (
    FootSearchResult,
    ParametricSurface3D,
    SurfacePanelMesh,
    position_rounding_slack,
)
from volumential.fmm.cutcell_local_fit.surface_bie import (
    check_double_layer_identity,
)


__all__ = [
    "AdaptiveCutCellExtension",
    "AdaptiveExtensionResult",
    "BalancedOctree3D",
    "BenchmarkSource3D",
    "CutCellBVPResult",
    "CutCellFitRecord",
    "CutPieceGeometry",
    "ExtensionDiagnostics",
    "FaceJumpIndex",
    "FootSearchResult",
    "LenderReachData",
    "LensDomain3D",
    "LensDrawAuditResult",
    "LensTargetSet",
    "LocalCutCellExtension",
    "LocalExtensionResult",
    "NormalCollarRecord",
    "PanelRefinementResult",
    "ParametricSurface3D",
    "SurfacePanelMesh",
    "adapt_panels_by_direct_misfit",
    "adapt_panels_by_face_jumps",
    "adaptive_volume_potential_at_points",
    "add_nodal_noise",
    "candidate_box_schedule",
    "check_double_layer_identity",
    "compute_cut_piece",
    "compute_panel_jump_indicator",
    "direct_panel_misfit",
    "draw_lens_target_set",
    "eval_legendre_product_basis",
    "filter_connected_samples",
    "load_extension_geometry",
    "make_benchmark_body",
    "make_benchmark_source",
    "position_rounding_slack",
    "roberts_r3_sequence",
    "run_fixed_lens_target_draw_suite",
    "save_extension_geometry",
    "select_lender_and_degree",
    "select_order_adaptive_params",
    "select_ordinary_leaf_degree",
    "solve_adaptive_cutcell_laplace_bvp",
    "solve_cutcell_bvp",
    "solve_cutcell_laplace_bvp",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith((f"{__name__}.", "volumential.fmm._cutcell_core.")):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
