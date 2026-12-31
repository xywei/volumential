# SPDX-License-Identifier: MIT
"""Device operator uploads, 6-cone CSR/merge-shift plans, and hierarchy plans."""

from __future__ import annotations

import contextlib

from volumential.fmm.taylor_m2l.plans._dyadic_1d import (
    DyadicTraversalAdapter1D,
    DyadicTraversalPlan1D,
    DyadicTree1D,
    DyadicTreeGeometry1D,
    build_1d_dyadic_plan,
)
from volumential.fmm.taylor_m2l.plans._m2l_plan import (
    _build_merge_shift_y_plan as _build_merge_shift_y_plan,
    _build_merge_shift_z_plan as _build_merge_shift_z_plan,
    build_level_m2l_plan,
)
from volumential.fmm.taylor_m2l.plans._types import (
    BesselLevelDeviceOps,
    DirectConeCSR,
    LevelHierarchyPlan,
    LevelM2LPlan,
    List4DevicePlan,
    List34LevelPlan,
    MergeShiftYPlan,
    MergeShiftZPlan,
    MonomialLevelDeviceOps,
    SVDConePairDeviceOps,
    SVDLevelDeviceOps,
    _encode_sep_offset_luts as _encode_sep_offset_luts,
)
from volumential.fmm.taylor_m2l.plans._upload import (
    _kernel_axis_refl_signs as _kernel_axis_refl_signs,
    upload_bessel_level_ops,
    upload_monomial_level_ops,
    upload_svd_level_ops,
)


__all__ = [
    "BesselLevelDeviceOps", "DirectConeCSR", "DyadicTraversalAdapter1D",
    "DyadicTraversalPlan1D", "DyadicTree1D", "DyadicTreeGeometry1D",
    "LevelHierarchyPlan", "LevelM2LPlan", "List4DevicePlan", "List34LevelPlan",
    "MergeShiftYPlan", "MergeShiftZPlan", "MonomialLevelDeviceOps",
    "SVDConePairDeviceOps", "SVDLevelDeviceOps", "build_1d_dyadic_plan",
    "build_level_m2l_plan", "upload_bessel_level_ops",
    "upload_monomial_level_ops", "upload_svd_level_ops",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
