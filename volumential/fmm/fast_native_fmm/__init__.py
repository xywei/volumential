# SPDX-License-Identifier: MIT
"""First-class compiled C99/OpenMP near-field + native-C far-field 3D FMM.

Provides two end-to-end pure-host (zero PyOpenCL, zero ``boxtree``) 3D FMM
modes for 3D Laplace (:math:`1/(4\\pi r)` or :math:`1/r`) and 3D Yukawa
(:math:`e^{-\\kappa r}/(4\\pi r)` or :math:`e^{-\\kappa r}/r`):

1. :class:`FastNativePointFMM` — Compiled C99 + OpenMP/SIMD List-1 P2P
   near-field (SoA memory layout, 2-phase parity-colored Newton's third-law
   colleague symmetry with zero atomics, AVX2/FMA reciprocal-square-root and
   vectorized exponential fast paths) directly paired with
   :mod:`volumential.fmm.exp_m2l`'s native-C 6-cone exponential
   far-field engine and compiled C99/OpenMP :math:`O(p^2)`
   scattered ``P2M``/``L2P`` kernels.
2. :class:`FastNativeVolumeFMM` — Smooth 3D volume potential FMM on uniform
   :math:`(2^L)^3` Gauss--Legendre box grids pairing
   :mod:`volumential.fmm.list1_factored_table`'s :math:`O(q^4)` factored
   List-1 tables (applied via L3-resident C99/OpenMP :math:`B_3`
   gather/scatter, fused octant butterfly decode, and BLAS DGEMM with zero
   Python per-box loops) directly with :mod:`volumential.fmm.exp_m2l`
   far-field M2M/M2L/L2L and batched BLAS DGEMM volume ``P2M``/``L2P``.
"""


from __future__ import annotations

import contextlib
from typing import Any as Any, Literal as Literal

import numpy as np  # noqa: F401

from volumential._runtime.native_c_backend import SolverCalls as SolverCalls
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY as DEFAULT_PRECISION_POLICY,
    PrecisionPolicy as PrecisionPolicy,
)
from volumential.fmm.fast_native_fmm._host_hierarchy import (
    _build_host_hierarchy_plan as _build_host_hierarchy_plan,
    _build_host_level_m2l_ops_cached as _build_host_level_m2l_ops_cached,
    _build_host_level_m2l_plan as _build_host_level_m2l_plan,
    _build_host_merge_shift_y as _build_host_merge_shift_y,
    _build_host_merge_shift_z as _build_host_merge_shift_z,
    _get_host_level_m2l_ops as _get_host_level_m2l_ops,
    _HostDirectCone as _HostDirectCone,
    _HostHierarchyPlan as _HostHierarchyPlan,
    _HostLevelM2LOps as _HostLevelM2LOps,
    _HostLevelM2LPlan as _HostLevelM2LPlan,
    _HostMergeShiftY as _HostMergeShiftY,
    _HostMergeShiftZ as _HostMergeShiftZ,
    _PureHostExpM2LHierarchy as _PureHostExpM2LHierarchy,
)
from volumential.fmm.fast_native_fmm._loopty_ops import (
    _build_leaf_p2p_tiles as _build_leaf_p2p_tiles,
    _pack_points_into_tiles as _pack_points_into_tiles,
    _run_b3_gather_loopty as _run_b3_gather_loopty,
    _run_b3_scatter_add_loopty as _run_b3_scatter_add_loopty,
    _run_direct_eval_loopty as _run_direct_eval_loopty,
    _run_l2p_schmidt_loopty as _run_l2p_schmidt_loopty,
    _run_octant_decode_loopty as _run_octant_decode_loopty,
    _run_octree_bin_and_reorder_loopty as _run_octree_bin_and_reorder_loopty,
    _run_p2m_schmidt_loopty as _run_p2m_schmidt_loopty,
    _run_p2p_list1_loopty as _run_p2p_list1_loopty,
    direct_sum_3d,
)
from volumential.fmm.fast_native_fmm._point_fmm import (
    FastNativePointFMM,
    fast_native_point_fmm,
    make_fast_native_point_fmm,
)
from volumential.fmm.fast_native_fmm._types import (
    _FOUR_PI as _FOUR_PI,
    _INV_4PI as _INV_4PI,
    _METHOD_OF_TABLE as _METHOD_OF_TABLE,
    FastKernelKind as _FastKernelKind,
    FastNativePointFMMConfig,
    FastNativePointFMMTiming,
    FastNativeVolumeFMMConfig,
    FastNativeVolumeFMMTiming,
    KernelNormalization as _KernelNormalization,
    PointsLayout as _PointsLayout,
    _normalize_points_3d as _normalize_points_3d,
    _openmp_threads as _openmp_threads,
    _select_point_fmm_level as _select_point_fmm_level,
    _select_point_fmm_order as _select_point_fmm_order,
    _validate_kernel_args as _validate_kernel_args,
)
from volumential.fmm.fast_native_fmm._volume_fmm import (
    FastNativeVolumeFMM,
    _resolve_uniform_near_field as _resolve_uniform_near_field,
    clear_fast_native_volume_table_cache,
    make_fast_native_volume_fmm,
)
from volumential.fmm.list1_factored_table import (
    FactoringMode as FactoringMode,
    List1FactoredTable as List1FactoredTable,
)
from volumential.fmm.list1_fold import List1Fold as List1Fold
from volumential.fmm.list1_sog_table import List1SOGTable as List1SOGTable
from volumential.fmm.near_field_manager import NearFieldReport as NearFieldReport
from volumential.fmm.near_field_selection import (
    DensityKind as DensityKind,
    NearFieldChoice as NearFieldChoice,
    NearFieldMethod as NearFieldMethod,
    NearFieldOption as NearFieldOption,
)


#: Supported 3D kernel families for fast native FMM.
FastKernelKind = _FastKernelKind

#: Supported kernel normalizations (``1/(4*pi*r)`` or raw ``1/r``).
KernelNormalization = _KernelNormalization

#: Explicit layout selector for 3D point coordinate arrays.
PointsLayout = _PointsLayout


__all__ = [
    "FastKernelKind",
    "FastNativePointFMM",
    "FastNativePointFMMConfig",
    "FastNativePointFMMTiming",
    "FastNativeVolumeFMM",
    "FastNativeVolumeFMMConfig",
    "FastNativeVolumeFMMTiming",
    "KernelNormalization",
    "PointsLayout",
    "clear_fast_native_volume_table_cache",
    "direct_sum_3d",
    "fast_native_point_fmm",
    "make_fast_native_point_fmm",
    "make_fast_native_volume_fmm",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
