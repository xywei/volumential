# SPDX-License-Identifier: MIT
"""Loopty AOT & Native-C adaptive 2D & 3D arbitrary-point FMM (Lists 1--4)."""

from __future__ import annotations

import contextlib
from typing import Any, Literal  # noqa: F401 (get_type_hints on rebound exports)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)

from volumential.fmm.adaptive_native_fmm._far_field_3d import (
    _run_adaptive_fmm3d_l2l_level as _run_adaptive_fmm3d_l2l_level,
    _run_adaptive_fmm3d_m2l_axis_pair as _run_adaptive_fmm3d_m2l_axis_pair,
    _run_adaptive_fmm3d_m2m_level as _run_adaptive_fmm3d_m2m_level,
    _run_adaptive_fmm3d_p2m as _run_adaptive_fmm3d_p2m,
)
from volumential.fmm.adaptive_native_fmm._numpy_eval import (
    _apply_csr_np as _apply_csr_np,
    _direct_eval_numpy as _direct_eval_numpy,
    _eval_adaptive_fmm_numpy as _eval_adaptive_fmm_numpy,
)
from volumential.fmm.adaptive_native_fmm._operators import (
    _build_m2l_3d_ops_cached as _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached as _build_octant_m2m_matrix_cached,
    _M2L3DOperators as _M2L3DOperators,
)
from volumential.fmm.adaptive_native_fmm.direct import (
    adaptive_direct_eval,
    build_adaptive_tree,
)
from volumential.fmm.adaptive_native_fmm.driver import (
    AdaptiveNativeFMM,
    adaptive_fmm_eval,
)
from volumential.fmm.adaptive_native_fmm.runtime import (
    _get_adaptive_aot_lib as _get_adaptive_aot_lib,
    _get_adaptive_kernels_mod as _get_adaptive_kernels_mod,
    _resolve_backend as _resolve_backend,
    adaptive_native_c_available,
)
from volumential.fmm.adaptive_native_fmm.types import (
    AdaptiveFMMResult,
    AdaptiveFMMTiming,
    AdaptiveKernelKind,
    KernelNormalization,
    _default_max_leaf_size as _default_max_leaf_size,
    _kernel_scale as _kernel_scale,
    _normalize_densities as _normalize_densities,
    _peak_rss_mb as _peak_rss_mb,
    _select_order as _select_order,
)
from volumential.kernels.special_functions import (
    schmidt_diff_csr as _schmidt_diff_csr,  # noqa: F401
    schmidt_mode_parities as _schmidt_mode_parities,  # noqa: F401
    schmidt_recurrence_tables as _schmidt_recurrence_tables,  # noqa: F401
)
from volumential.tree.adaptive import (
    AdaptiveBackendMode as AdaptiveBackendMode,
    AdaptiveTree as AdaptiveTree,
    AdaptiveTreeConfig as AdaptiveTreeConfig,
    Level3DConePlan as _Level3DConePlan,  # noqa: F401
    build_3d_cone_plans as _build_3d_cone_plans,  # noqa: F401
)
from volumential.tree.geometry import (
    PointsLayout as PointsLayout,
    compute_bounding_cube as compute_bounding_cube,
    normalize_points as _normalize_points,  # noqa: F401
)


__all__ = [
    "AdaptiveFMMResult",
    "AdaptiveFMMTiming",
    "AdaptiveKernelKind",
    "AdaptiveNativeFMM",
    "KernelNormalization",
    "adaptive_direct_eval",
    "adaptive_fmm_eval",
    "adaptive_native_c_available",
    "build_adaptive_tree",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
