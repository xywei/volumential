# SPDX-License-Identifier: MIT
"""Pure-host C99/OpenMP 3D point and volume FMMs (zero PyOpenCL, zero boxtree)."""

from __future__ import annotations

import contextlib

from volumential.fmm.fast_native_fmm._host_hierarchy import (
    _build_host_hierarchy_plan as _build_host_hierarchy_plan,
    _build_host_level_m2l_plan as _build_host_level_m2l_plan,
    _get_host_level_m2l_ops as _get_host_level_m2l_ops,
    _HostDirectCone as _HostDirectCone,
    _HostHierarchyPlan as _HostHierarchyPlan,
    _HostLevelM2LPlan as _HostLevelM2LPlan,
)
from volumential.fmm.fast_native_fmm._loopty_ops import direct_sum_3d
from volumential.fmm.fast_native_fmm._point_fmm import (
    FastNativePointFMM,
    fast_native_point_fmm,
    make_fast_native_point_fmm,
)
from volumential.fmm.fast_native_fmm._types import (
    FastKernelKind,
    FastNativePointFMMConfig,
    FastNativePointFMMTiming,
    FastNativeVolumeFMMConfig,
    FastNativeVolumeFMMTiming,
    KernelNormalization,
    PointsLayout,
)
from volumential.fmm.fast_native_fmm._volume_fmm import (
    FastNativeVolumeFMM,
    clear_fast_native_volume_table_cache,
    make_fast_native_volume_fmm,
)


__all__ = [
    "FastKernelKind", "FastNativePointFMM", "FastNativePointFMMConfig",
    "FastNativePointFMMTiming", "FastNativeVolumeFMM", "FastNativeVolumeFMMConfig",
    "FastNativeVolumeFMMTiming", "KernelNormalization", "PointsLayout",
    "clear_fast_native_volume_table_cache", "direct_sum_3d",
    "fast_native_point_fmm", "make_fast_native_point_fmm",
    "make_fast_native_volume_fmm",
]

for _name in __all__:
    _obj = globals().get(_name)
    if _obj is not None and getattr(_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _obj.__module__ = __name__
del _name, _obj
