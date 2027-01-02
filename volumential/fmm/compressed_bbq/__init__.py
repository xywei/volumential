# SPDX-License-Identifier: MIT
"""Compressed Local-Ball Expansion (BBQ) 3D surface layer-potential solver."""

from __future__ import annotations

from typing import Any

from volumential.fmm._bie_common.bbq_core import (
    LocalBallExpansion,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_solid_harmonics_and_grad,
)
from volumential.fmm.compressed_bbq.compression import (
    CompressedBlock,
    _build_self_patch_blocks as _build_self_patch_blocks,
    _compress_dense_block_svd as _compress_dense_block_svd,
    _compute_panel_corners as _compute_panel_corners,
    _early_stop_row_id_proxy as _early_stop_row_id_proxy,
    _eval_separable_sinh_row as _eval_separable_sinh_row,
    _quadrature_orders_for_tol as _quadrature_orders_for_tol,
    _recompress_factored_to_block as _recompress_factored_to_block,
    _sinh_1d_rule as _sinh_1d_rule,
    _svd_to_row_id as _svd_to_row_id,
    build_polar_sinh_rule,
    classify_panel_pair,
)
from volumential.fmm.compressed_bbq.geometry import (
    IntrinsicPatchSurface,
    _cached_bary_data as _cached_bary_data,
    _cached_leggauss as _cached_leggauss,
    _rhombic_dodecahedron_faces as _rhombic_dodecahedron_faces,
    _sample_sphere_mapped_patches as _sample_sphere_mapped_patches,
    build_intrinsic_patch_surface,
    closest_point_on_patch_batch,
    eval_intrinsic_patch_chart,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
    make_ellipsoid_patch_surface,
    make_sphere_patch_surface,
    make_wavy_torus_patch_surface,
)
from volumential.fmm.compressed_bbq.kernels import (
    VALID_KERNEL_FAMILIES,
    VALID_LAYER_KINDS,
    VALID_PAIR_KINDS,
    VALID_SETUP_MODES,
    BBQKernelSpec,
    KernelFamily,
    LayerKind,
    PairKind,
    SetupMode,
    eval_windowed_kernel,
    greens_boundary_data_3d,
)
from volumential.fmm.compressed_bbq.operator import (
    ApplyExecutionCounters,
    BBQBenchmarkResult,
    BBQCostMetrics,
    CompressedBBQConfig,
    CompressedBBQOperator,
    FarFieldFMMCost,
    PairClassStats,
    PolarDuffyQuadratureReference,
    ReferenceCostReport,
    _build_upsampling_table as _build_upsampling_table,
    _estimate_full_dense_svd_baseline as _estimate_full_dense_svd_baseline,
    _rel_l2 as _rel_l2,
    benchmark_compressed_bbq_case,
    estimate_smooth_far_field_fmm_cost,
    run_compressed_bbq_benchmark_suite,
)


def __getattr__(name: str) -> Any:
    """Resolve deprecated alias ``DirectRadialQuadratureReference``."""
    if name == "DirectRadialQuadratureReference":
        return PolarDuffyQuadratureReference
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "VALID_KERNEL_FAMILIES", "VALID_LAYER_KINDS", "VALID_PAIR_KINDS",
    "VALID_SETUP_MODES", "ApplyExecutionCounters", "BBQBenchmarkResult",
    "BBQCostMetrics", "BBQKernelSpec", "CompressedBBQConfig",
    "CompressedBBQOperator", "CompressedBlock", "FarFieldFMMCost",
    "IntrinsicPatchSurface", "KernelFamily", "LayerKind", "LocalBallExpansion",
    "PairClassStats", "PairKind", "PolarDuffyQuadratureReference",
    "ReferenceCostReport", "SetupMode", "benchmark_compressed_bbq_case",
    "build_intrinsic_patch_surface", "build_polar_sinh_rule",
    "classify_panel_pair", "closest_point_on_patch_batch",
    "estimate_smooth_far_field_fmm_cost", "eval_bbq_outgoing_and_grad",
    "eval_bbq_regular_basis", "eval_intrinsic_patch_chart",
    "eval_intrinsic_patch_chart_batched", "eval_solid_harmonics_and_grad",
    "eval_windowed_kernel", "greens_boundary_data_3d", "lagrange_1d_val_deriv",
    "make_ellipsoid_patch_surface", "make_sphere_patch_surface",
    "make_wavy_torus_patch_surface", "run_compressed_bbq_benchmark_suite",
]
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(
        (f"{__name__}.", "volumential.fmm._bie_common.")
    ):
        _o.__module__ = __name__
del _n, _o
