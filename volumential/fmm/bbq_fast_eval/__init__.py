# SPDX-License-Identifier: MIT
"""High-performance compiled C99+OpenMP BBQ (Ball + RKE) 3D surface evaluators.

Provides two complementary acceleration paths for high-order 3D boundary
integral layer potentials (Laplace, Yukawa, and Helmholtz single-layer,
double-layer, and CFIE operators) on smooth curved intrinsic-patch surfaces:

1. **GIGAQBX-Style Ball-Expansion-to-Local** (:class:`BallLocalExpansionBBQ`):
   Single-evaluation accelerator that eliminates the per-target smooth kernel
   loop by accumulating far-field octree M2L/L2L contributions and near
   non-self smooth panel P2L contributions directly into compact spherical-
   harmonic/Bessel local expansions inside surface patch balls, combining a
   fused compiled L2P pass with matrix-free compiled C99+OpenMP BBQ
   (Ball + RKE) polar/sinh-graded singular quadrature.

2. **Hybrid Precompute for Repeated Evaluations** (:class:`HybridPrecomputeBBQ`):
   Iterative-solve accelerator that precomputes the entire near-field operator
   in compiled C99+OpenMP using pair-class-aware hybrid storage (contiguous
   dense blocks for self and edge-sharing pairs; analytic ball-expansion
   factored transfers ``"ball_p2l_l2p"`` or rank-checked randomized SVD
   ``"adaptive_svd"`` with a strict dense-fallback guard for vertex-sharing
   and near non-touching pairs).  Every runtime ``apply()`` executes zero
   near-field kernel evaluations and couples directly with two-level spectral
   coarse-grid preconditioning (:class:`TwoLevelSpectralPreconditioner`).

3. **Target-Specific Addition-Theorem Summation** (:class:`TargetSpecificBBQ`):
   Per-node ``O(p)`` addition-theorem BBQ (Ball + RKE) evaluator that collapses
   the ``(p + 1)^2`` spherical-harmonic local expansion into a 1D ``p + 1``
   Legendre recurrence ``P_l(a_hat . b_hat)`` around each target's own ball
   center ``c_i``, paired with matrix-free compiled BBQ (Ball + RKE) singular
   quadrature and the matched compiled octree FMM far field.  The same ``O(p)``
   addition-theorem reduction generalizes directly to isotropic and reducible
   orthonormal sphere bases (biharmonic, modified biharmonic, rotated
   anisotropic diffusion via ``A^{-1/2}``, and advection-diffusion via
   exponential rescaling to Yukawa; see
   :func:`eval_reducible_pde_addition_theorem`).

4. **Unified Front-End & Compiled Baselines**:
   :class:`FastBBQEvaluator` dispatches across ``"ball_local"``,
   ``"target_specific"``, ``"hybrid_precompute"``, and ``"auto"`` modes using
   an explicit breakeven crossover model.  :class:`CompiledQBXBaseline`
   (``O(p)`` Target-Specific QBX, ``TSQBX``) and
   :class:`CompiledPolarDuffyReference` provide apples-to-apples compiled
   C99+OpenMP reference evaluators for head-to-head benchmarking.
"""

from __future__ import annotations

from volumential.fmm.bbq_fast_eval._backend import (
    _can_use_compiled as _can_use_compiled,
    _f64p as _f64p,
    _get_bbq_fast_lib as _get_bbq_fast_lib,
    _i32p as _i32p,
    _i64p as _i64p,
    _loopty_bbq_l2p_add_c128 as _loopty_bbq_l2p_add_c128,
    _loopty_bbq_l2p_add_f64 as _loopty_bbq_l2p_add_f64,
    _loopty_bbq_smooth_rows_apply_c128 as _loopty_bbq_smooth_rows_apply_c128,
    _loopty_bbq_smooth_rows_apply_f64 as _loopty_bbq_smooth_rows_apply_f64,
    _loopty_octree_m2l_apply_mats_c128 as _loopty_octree_m2l_apply_mats_c128,
    _loopty_octree_m2l_apply_mats_f64 as _loopty_octree_m2l_apply_mats_f64,
    _set_bbq_omp_threads as _set_bbq_omp_threads,
    bbq_fast_backend_available,
    bbq_fast_backend_info,
)
from volumential.fmm.bbq_fast_eval._hybrid_setup import (
    _pack_csr_row_tasks as _pack_csr_row_tasks,
    _randomized_or_exact_svd_compress as _randomized_or_exact_svd_compress,
    _select_analytic_ball_order_for_pair as _select_analytic_ball_order_for_pair,
)
from volumential.fmm.bbq_fast_eval._octree_fmm import (
    _CompiledOctreeFarField as _CompiledOctreeFarField,
)
from volumential.fmm.bbq_fast_eval._quadrature import (
    _barycentric_weights_1d as _barycentric_weights_1d,
    _build_panel_upsampling_geometry as _build_panel_upsampling_geometry,
    _build_self_polar_sinh_table as _build_self_polar_sinh_table,
    _cached_bary_diff_1d as _cached_bary_diff_1d,
    _cached_check_sphere_basis as _cached_check_sphere_basis,
    _gl_sphere_quadrature as _gl_sphere_quadrature,
    _lagrange_1d_val_deriv_safe as _lagrange_1d_val_deriv_safe,
    _select_ball_order as _select_ball_order,
    _select_quadrature_params as _select_quadrature_params,
    _SelfPolarSinhTable as _SelfPolarSinhTable,
)
from volumential.fmm.bbq_fast_eval.ball_local import (
    BallLocalExpansionBBQ,
)
from volumential.fmm.bbq_fast_eval.evaluator import (
    CompiledPolarDuffyReference,
    CompiledQBXBaseline,
    FastBBQEvaluator,
    estimate_breakeven_evals,
)
from volumential.fmm.bbq_fast_eval.hybrid import (
    HybridPrecomputeBBQ,
    TwoLevelSpectralPreconditioner,
)
from volumential.fmm.bbq_fast_eval.specs import (
    _FAMILY_TO_CODE as _FAMILY_TO_CODE,
    _KERNEL_HELMHOLTZ as _KERNEL_HELMHOLTZ,
    _KERNEL_LAPLACE as _KERNEL_LAPLACE,
    _KERNEL_YUKAWA as _KERNEL_YUKAWA,
    BallCenterMode,
    FarFieldMode,
    FastBBQApplyStats,
    FastBBQGMRESResult,
    FastBBQMode,
    FastBBQOperatorSpec,
    FastKernelFamily,
    HybridCompressionMode,
    PairClassCompressionStats,
    PairClassKind,
    ReduciblePDEKind,
    _estimate_hybrid_near_bytes as _estimate_hybrid_near_bytes,
    default_bbq_memory_budget_bytes,
)
from volumential.fmm.bbq_fast_eval.target_specific import (
    TargetSpecificBBQ,
    _eval_addthm_numpy_pair as _eval_addthm_numpy_pair,
    eval_reducible_pde_addition_theorem,
)


__all__ = [
    "BallCenterMode",
    "BallLocalExpansionBBQ",
    "CompiledPolarDuffyReference",
    "CompiledQBXBaseline",
    "FarFieldMode",
    "FastBBQApplyStats",
    "FastBBQEvaluator",
    "FastBBQGMRESResult",
    "FastBBQMode",
    "FastBBQOperatorSpec",
    "FastKernelFamily",
    "HybridCompressionMode",
    "HybridPrecomputeBBQ",
    "PairClassCompressionStats",
    "PairClassKind",
    "ReduciblePDEKind",
    "TargetSpecificBBQ",
    "TwoLevelSpectralPreconditioner",
    "bbq_fast_backend_available",
    "bbq_fast_backend_info",
    "default_bbq_memory_budget_bytes",
    "estimate_breakeven_evals",
    "eval_reducible_pde_addition_theorem",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
