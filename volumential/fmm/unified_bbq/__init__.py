# SPDX-License-Identifier: MIT
"""Unified BBQ (Ball + RKE) 3D Surface Solver Across All Geometries.

Unifies Ball-Based Quadrature (**BBQ = Ball + RKE**) inside a single surface
solver interface (:class:`UnifiedBBQSurfaceSolver`) spanning every 3D surface
regularity class:

1. **Smooth surfaces** (e.g., triaxial ellipsoids, wavy/smooth tori):
   Automatic dihedral classification verifies smooth seams
   (:math:`\\theta \\approx 180^\\circ`) and dispatches to single-level
   :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator` with compiled
   near/far BIE application, two-level spectral coarse GMRES preconditioning
   (:class:`~volumential.fmm.fast_surface_bie.TwoLevelCoarseBIEPreconditioner`),
   and analytic :math:`O(p^2)` local-ball off-surface evaluation down to
   :math:`10^{-6} h`.
2. **Curved sharp edges & variable-dihedral ridges** (e.g., 60-degree curved
   lens and non-planar variable-dihedral curved ridges):
   Unrefined coarse BBQ panels across a sharp crease leave the corner density
   singularity :math:`\\sigma(s) \\sim s^{\\alpha - 1}` unresolved (saturating
   around :math:`5 \\times 10^{-4}` on the 60-degree lens). Automatic feature
   classification detects sharp seams (:math:`\\theta \\ne 180^\\circ`) and
   upgrades to nested dyadic RKE shells + recursive Schur/Redheffer RCIP
   density compression (and hybrid top-:math:`L_{\\mathrm{top}}` +
   Chebyshev-in-:math:`(\\theta, \\log \\gamma)` RCIP for variable-dihedral
   ridges) coupled directly into the coarse global BIE system, with fine-shell
   unwinding for close evaluation down to :math:`10^{-6} h`.
3. **3D vertices & corners** (e.g., 3D cube, curved ball octant, 3D Fichera
   corner):
   Detects rank-3 corner normal fans / vertex clusters and dispatches to
   two-stage edge-first + nested RKE vertex-shell RCIP with Redheffer binary
   doubling (see ``solve_hardened_3d_vertex_rcip``) and metric-isotropic
   composite polar-``sinh`` close evaluation down to :math:`10^{-6} h`.

Supports Laplace, Yukawa (:math:`\\kappa > 0`), and Helmholtz (:math:`k > 0`)
across all four geometry classes, plus 3D Stokeslet on smooth surfaces.
"""


from __future__ import annotations

import contextlib
from collections.abc import Sequence  # noqa: F401
from typing import Any, Literal  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm.compressed_bbq import (  # noqa: F401
    BBQKernelSpec,
    IntrinsicPatchSurface,
)
from volumential.fmm.recursive_3d_rcip import (  # noqa: F401
    ChebyshevWedgeRCIPTable,
    RecursiveVertexDomain3D,
    SphericalLens3D,
    VariableDihedralRidge3D,
)
from volumential.fmm.unified_bbq._classification import (
    BBQFeatureClassification,
    SeamDihedralInfo,
    _classify_curved_edge_surface as _classify_curved_edge_surface,
    _classify_intrinsic_patch_surface as _classify_intrinsic_patch_surface,
    _classify_vertex_domain as _classify_vertex_domain,
    classify_surface_features,
)
from volumential.fmm.unified_bbq._comparison import (
    LensComparisonResult,
    compare_lens_unrefined_vs_unified_bbq,
)
from volumential.fmm.unified_bbq._config import (
    UnifiedBBQConfig,
    UnifiedBBQResult,
    _summarize_band_errors as _summarize_band_errors,
)
from volumential.fmm.unified_bbq._lens_backend import (
    _AxisymmetricLensRKERecipBackend as _AxisymmetricLensRKERecipBackend,
)
from volumential.fmm.unified_bbq._patches import (
    _PATCH_ANALYTIC_REGISTRY as _PATCH_ANALYTIC_REGISTRY,
    FeatureClass,
    GeometryInput,
    GeometryKind,
    _register_patch_analytic as _register_patch_analytic,
    make_cube_patch_surface,
    make_lens_patch_surface,
)
from volumential.fmm.unified_bbq._sampling import (
    _ensure_hardened_vertex_domain as _ensure_hardened_vertex_domain,
    _lens_signed_distance as _lens_signed_distance,
    _ridge_signed_distance as _ridge_signed_distance,
    _ridge_surface_z_bounds as _ridge_surface_z_bounds,
    _surface_min_distance as _surface_min_distance,
    characteristic_patch_width,
    make_five_exterior_sources_for_geometry,
    sample_stratified_targets_for_geometry,
)
from volumential.fmm.unified_bbq._solver import UnifiedBBQSurfaceSolver
from volumential.fmm.vertex_rcip_hardening import (  # noqa: F401
    HardenedVertexDomain3D,
)


__all__ = [
    "BBQFeatureClassification",
    "FeatureClass",
    "GeometryInput",
    "GeometryKind",
    "LensComparisonResult",
    "SeamDihedralInfo",
    "UnifiedBBQConfig",
    "UnifiedBBQResult",
    "UnifiedBBQSurfaceSolver",
    "characteristic_patch_width",
    "classify_surface_features",
    "compare_lens_unrefined_vs_unified_bbq",
    "make_cube_patch_surface",
    "make_five_exterior_sources_for_geometry",
    "make_lens_patch_surface",
    "sample_stratified_targets_for_geometry",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
