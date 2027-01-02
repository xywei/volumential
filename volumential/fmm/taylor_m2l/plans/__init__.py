# SPDX-License-Identifier: MIT
"""Device operator uploads, 6-cone CSR/merge-shift, and hierarchy plans."""

from __future__ import annotations

from typing import Any

from volumential.fmm.taylor_m2l.basis import _bind_subpackage


__all__ = [
    "BesselLevelDeviceOps", "DirectConeCSR", "DyadicTraversalAdapter1D",
    "DyadicTraversalPlan1D", "DyadicTree1D", "DyadicTreeGeometry1D",
    "LevelHierarchyPlan", "LevelM2LPlan", "List4DevicePlan", "List34LevelPlan",
    "MergeShiftYPlan", "MergeShiftZPlan", "MonomialLevelDeviceOps",
    "SVDConePairDeviceOps", "SVDLevelDeviceOps", "build_1d_dyadic_plan",
    "build_level_m2l_plan", "upload_bessel_level_ops",
    "upload_monomial_level_ops", "upload_svd_level_ops",
]

_bind_subpackage(
    globals(), __name__, ("_types", "_dyadic_1d", "_m2l_plan", "_upload"), __all__
)


def __getattr__(name: str) -> Any:
    """Resolve attributes dynamically if not statically bound."""
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
