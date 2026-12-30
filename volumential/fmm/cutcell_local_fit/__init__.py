# SPDX-License-Identifier: MIT
"""Curved-cell local polynomial extension, lender rule, panel splitting, and adaptive
trees.

Implements a modular 3D cut-cell source-extension and boundary-discretization
framework for the 3D Laplace volume potential and Dirichlet boundary value
problem :math:`-\\Delta \\phi = f` in :math:`\\Omega`, :math:`\\phi = b` on
:math:`\\partial\\Omega`, written as :math:`\\phi = V[F] + D[\\mu]` with
:math:`V` the Newton potential :math:`1 / (4\\pi r)` and :math:`D[1] = -1`
inside :math:`\\Omega`:

1. **Rounding-aware nearest boundary foot search**
   (:class:`ParametricSurface3D`, :class:`FootSearchResult`):
   parametric star-shaped (6-chart gnomonic cube-face) and doubly periodic
   Fourier surfaces with analytical first and second derivatives, exact
   floating-point position rounding bounds :math:`\\eta_x`, rounding-aware
   Newton acceptance slack
   :math:`\\varepsilon = 2.02[2\\eta_x s + \\eta_x^2 + 6 u (s + \\eta_x)^2]`,
   and second-stage absolute-eigenvalue Hessian recovery whenever the
   tangential sideways miss exceeds :math:`10^{-13}`.
2. **Local cut-leaf least-squares extension and ordinary degree selection**
   (:class:`LocalCutCellExtension`, :class:`CutCellFitRecord`,
   :func:`select_ordinary_leaf_degree`):
   fits total-degree 9, 11, and 12 orthonormalized Legendre polynomials to
   connected interior Gauss--Legendre nodes inside normal-aligned candidate
   boxes selected by noise amplification :math:`S \\le 10` and a 48-direction
   test-function family error :math:`E_{\\text{fam}} \\le 10^{-8}` (enforcing
   the interpolated noise-gain bound :math:`S'(n) \\le 10` for
   :math:`n \\ge 8`). Also supports the oversampled cut-cell source fit
   following Fryklund and Greengard (2023) using interior Roberts (2018)
   :math:`R_3` samples (``oversample_cut_cells=True``) in a compact
   :math:`1.25\\,h` total-degree-11 window with regularized :math:`K`-fitted
   nodal storage projection.
3. **Tiny-leaf lender rule with borrowing-cell degree selection**
   (:class:`LenderReachData`, :func:`select_lender_and_degree`):
   for cut leaves with volume fraction :math:`v < L_s = 3 \\times 10^{-2}` (or
   without an admissible own fit), evaluates geometry-only reach numbers
   :math:`r_\\ell(K, j)` and :math:`R_n(K, j)` on a read set at the borrowing
   leaf :math:`K` (interior rule points read through the :math:`8^3`-node
   interpolant of :math:`K`, plus near-boundary exterior nodes weighted by
   :math:`(q + \\sqrt{1 + q^2})^{-16}`) and chooses both the neighbor lender
   :math:`j` and the truncation degree :math:`n` *at the borrowing leaf*.
4. **Jump-driven adaptive surface panel splitting and direct misfit test**
   (:class:`FaceJumpIndex`, :class:`SurfacePanelMesh`,
   :func:`adapt_panels_by_face_jumps`, :func:`adapt_panels_by_direct_misfit`):
   refines :math:`16 \\times 16` Gauss--Legendre surface panels where volume
   density jumps across leaf faces cause non-smooth traces on
   :math:`\\partial\\Omega`, supporting the baseline :math:`|\\sin\\beta|`
   weight, the analytical :math:`2\\sin^2\\beta` factor-of-2 constant
   correction, edge-only distance reading on uncrossed faces, and a direct
   :math:`8 \\times 8` extra-point trace misfit alternative.
5. **Fixed-lens edge target evaluation suite**
   (:class:`LensDomain3D`, :func:`draw_lens_target_set`,
   :func:`run_fixed_lens_target_draw_suite`):
   constructs the rotated two-quadric lens with a curved edge and evaluates
   100 random target-point draws on the fixed body, contrasting foot-relative
   evaluation against position-based / height-to-edge-distance ratio
   switching.
6. **Adaptive 2:1 balanced octree local extension**
   (:class:`BalancedOctree3D`, :class:`AdaptiveCutCellExtension`,
   :func:`adaptive_volume_potential_at_points`):
   extends the local fit, node thinning for finer neighbor leaves, interpolated
   noise-gain screening, tiny-leaf lender rule, and jump-driven panel rule to
   face/edge/corner 2:1 balanced adaptive octrees.

References
----------

- M. H. Langston, *An adaptive fast multipole method-based PDE solver in three
  dimensions*, Ph.D. thesis, New York University, 2012.
- C. L. Epstein, F. Fryklund, and S. Jiang, *An accurate and efficient scheme
  for function extensions on smooth domains*, arXiv:2206.11318, 2022.
- F. Fryklund and L. Greengard, *An FMM accelerated Poisson solver for
  complicated geometries in the plane using function extension*, SIAM Journal
  on Scientific Computing 45(6), A3001--A3019, 2023.
- M. Roberts, *The unreasonable effectiveness of quasirandom sequences*,
  Extreme Learning, 2018.
- Y. Lipman, D. Cohen-Or, and D. Levin, *Error bounds and optimal neighborhoods
  for MLS approximation*, Eurographics Symposium on Geometry Processing, 2006.
- Direct trace misfit adaptive surface refinement: arXiv:2002.04143 and
  arXiv:2610.26745.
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
    "solve_cutcell_laplace_bvp",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
