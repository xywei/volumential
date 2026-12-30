# SPDX-License-Identifier: MIT
"""Loopty AOT & Native-C adaptive 2D & 3D arbitrary-point FMM (Lists 1--4).

Provides a self-contained, pure-host (zero ``boxtree``, zero PyOpenCL, zero
Python box loops) adaptive Fast Multipole Method in both 2D and 3D backed by
idiomatic precision-generic Loopty ``@kernel`` primitives
(``volumential.fmm._adaptive_fmm_kernels``) and SHA-256 verified
``volumential._native`` AOT bundles, with automatic pure-NumPy/SciPy
fallback when optional compilation dependencies are absent:

- **Adaptive 2D Quadtree & 3D Octree + Exact List-1/2/3/4**:
  Dynamic-arena recursive tree builder compiled through
  ``loopty.backends.aot.AOTExternalCModule`` handling wildly non-uniform,
  clustered, and curved-surface point clouds, separate ``sources != targets``,
  ``nd >= 1`` multi-density vectors, charges, dipoles, or charges + dipoles,
  and ``pg = 1`` (potential) or ``pg = 2`` (potential + gradient), bounded by
  an explicit flat C arena memory budget.
- **2D Kernels**:
  Laplace (:math:`\\log r` / :math:`-\\frac{1}{2\\pi}\\log r` via scaled complex
  Cauchy multipoles), Yukawa (:math:`K_0(\\kappa r)` /
  :math:`\\frac{1}{2\\pi}K_0(\\kappa r)` via scaled modified Bessel Graf
  expansions), and low/mid-:math:`kH` Helmholtz (:math:`H_0^{(1)}(kr)` /
  :math:`\\frac{i}{4}H_0^{(1)}(kr)` via scaled cylindrical Hankel/Bessel Graf
  expansions).
- **3D Kernels**:
  Laplace (:math:`1/r` / :math:`1/(4\\pi r)`), Yukawa
  (:math:`e^{-\\kappa r}/r` / :math:`e^{-\\kappa r}/(4\\pi r)`), and
  Helmholtz (:math:`e^{ikr}/r` / :math:`e^{ikr}/(4\\pi r)` with real or
  complex wavenumber :math:`\\operatorname{Im} k \\ge 0`, seamlessly spanning
  low/mid-:math:`kD` 6-cone Sommerfeld plane-wave M2L and moderate/high-:math:`kD`
  wideband Rokhlin spherical signatures), using trig-free Cartesian Schmidt real
  solid harmonics (immune to vertical z-axis :math:`\\sin\\theta = 0`
  singularities for both ``pg = 1`` and ``pg = 2``), Walsh--Hadamard 8-child
  butterfly M2M/L2L, and exact Cartesian List-3 M2P / List-4 P2L.
"""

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
from volumential.fmm.adaptive_native_fmm._ggq_tables import (
    _LAPLACE_GGQ_TABLES as _LAPLACE_GGQ_TABLES,
)
from volumential.fmm.adaptive_native_fmm._numpy_eval import (
    _apply_csr_np as _apply_csr_np,
    _direct_eval_numpy as _direct_eval_numpy,
    _eval_adaptive_fmm_numpy as _eval_adaptive_fmm_numpy,
    _eval_bessel2d_far_numpy as _eval_bessel2d_far_numpy,
    _eval_fmm3d_far_numpy as _eval_fmm3d_far_numpy,
    _eval_lap2d_far_numpy as _eval_lap2d_far_numpy,
)
from volumential.fmm.adaptive_native_fmm._operators import (
    _bessel2d_m2l_tables_cached as _bessel2d_m2l_tables_cached,
    _bessel2d_m2m_l2l_tables_cached as _bessel2d_m2m_l2l_tables_cached,
    _build_m2l_3d_ops_cached as _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached as _build_octant_m2m_matrix_cached,
    _build_wigner_axis_rotations_cached as _build_wigner_axis_rotations_cached,
    _build_yukawa_radial_rule as _build_yukawa_radial_rule,
    _lap2d_m2l_tables_cached as _lap2d_m2l_tables_cached,
    _lap2d_m2m_l2l_tables_cached as _lap2d_m2m_l2l_tables_cached,
    _lap2d_order_vectors as _lap2d_order_vectors,
    _M2L3DOperators as _M2L3DOperators,
    _pick_azimuthal_rings_yukawa as _pick_azimuthal_rings_yukawa,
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
    _ADAPTIVE_AOT_CACHE as _ADAPTIVE_AOT_CACHE,
    _SHARED_LIB_SUFFIX as _SHARED_LIB_SUFFIX,
    _adaptive_aot_cache_key as _adaptive_aot_cache_key,
    _AdaptiveTilePlan as _AdaptiveTilePlan,
    _bind_lap2d_unpadded_p2p as _bind_lap2d_unpadded_p2p,
    _bind_tiled_p2p_stage as _bind_tiled_p2p_stage,
    _build_leaf_point_plan as _build_leaf_point_plan,
    _build_list34_tile_plan as _build_list34_tile_plan,
    _build_tile_plan as _build_tile_plan,
    _cache_dir as _cache_dir,
    _cpu_isa_tag as _cpu_isa_tag,
    _ensure_f64_1d as _ensure_f64_1d,
    _ensure_i32_1d as _ensure_i32_1d,
    _get_adaptive_aot_lib as _get_adaptive_aot_lib,
    _get_adaptive_clib as _get_adaptive_clib,
    _get_adaptive_kernels_mod as _get_adaptive_kernels_mod,
    _LeafPointPlan as _LeafPointPlan,
    _List34TilePlan as _List34TilePlan,
    _pack_box_ranges_to_tiles as _pack_box_ranges_to_tiles,
    _resolve_backend as _resolve_backend,
    _unpack_tiled_into_1d as _unpack_tiled_into_1d,
    adaptive_native_c_available,
)
from volumential.fmm.adaptive_native_fmm.types import (
    _CONE_AXIS as _CONE_AXIS,
    _INV_2PI as _INV_2PI,
    _INV_4PI as _INV_4PI,
    _NEG_INV_2PI as _NEG_INV_2PI,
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
from volumential.kernels.greens import (
    direct_scalar_eval_numpy as direct_scalar_eval_numpy,
)
from volumential.kernels.special_functions import (
    eval_reduced_bessel_i_3d as _eval_reduced_bessel_i_np,  # noqa: F401
    eval_reduced_bessel_k_3d as _eval_reduced_bessel_k_np,  # noqa: F401
    eval_schmidt_solid_harmonics as _eval_schmidt_solid_harmonics_np,  # noqa: F401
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
    build_adaptive_tree_numpy as _build_adaptive_tree_numpy,  # noqa: F401
)
from volumential.tree.geometry import (
    PointsLayout as PointsLayout,
    canonical_list2_cone_tables_3d as _canonical_list2_cone_tables,  # noqa: F401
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
