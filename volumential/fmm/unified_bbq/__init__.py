# SPDX-License-Identifier: MIT
"""Unified BBQ (Ball + RKE) 3D Surface Solver Across All Geometries."""

from __future__ import annotations

import contextlib

from volumential.fmm.unified_bbq._patches import (
    _PATCH_ANALYTIC_REGISTRY as _PATCH_ANALYTIC_REGISTRY,
    BBQFeatureClassification,
    FeatureClass,
    GeometryInput,
    GeometryKind,
    SeamDihedralInfo,
    _register_patch_analytic as _register_patch_analytic,
    characteristic_patch_width,
    classify_surface_features,
    make_cube_patch_surface,
    make_five_exterior_sources_for_geometry,
    make_lens_patch_surface,
    sample_stratified_targets_for_geometry,
)
from volumential.fmm.unified_bbq._solver import (
    LensComparisonResult,
    UnifiedBBQConfig,
    UnifiedBBQResult,
    UnifiedBBQSurfaceSolver,
    _AxisymmetricLensRKERecipBackend as _AxisymmetricLensRKERecipBackend,
    compare_lens_unrefined_vs_unified_bbq,
)


__all__ = [
    "BBQFeatureClassification", "FeatureClass", "GeometryInput", "GeometryKind",
    "LensComparisonResult", "SeamDihedralInfo", "UnifiedBBQConfig",
    "UnifiedBBQResult", "UnifiedBBQSurfaceSolver", "characteristic_patch_width",
    "classify_surface_features", "compare_lens_unrefined_vs_unified_bbq",
    "make_cube_patch_surface", "make_five_exterior_sources_for_geometry",
    "make_lens_patch_surface", "sample_stratified_targets_for_geometry",
]
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
