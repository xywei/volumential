# SPDX-License-Identifier: MIT
"""Compressed Local-Ball Expansion (BBQ) 3D surface layer-potential solver.

Combines four algorithmic components for high-order 3D boundary integral
equations on smooth curved surfaces (Laplace, Yukawa, Helmholtz, and 3D
Stokeslet):

1. **Intrinsic Patch-Native Local Charts**:
   Each curved surface patch is represented solely in its intrinsic reference
   chart :math:`(u, v) \\in [-1, 1]^2` via tensor-product Gauss--Legendre
   interpolation and differentiation, giving exact coordinate differences
   :math:`x - y(u, v)`, surface Jacobian :math:`J(u, v)`, and outward unit
   normal :math:`n(u, v)` without cross-seam ambient polynomial Gibbs error.

2. **Analytic Local-Ball PDE Expansions (BBQ)**:
   Constructs pole-free Cartesian local-ball PDE expansions (regular solid
   harmonics for Laplace, spherical Bessel--harmonic bases for Yukawa and
   Helmholtz, and the exact 4-Laplace harmonic representation for 3D
   Stokeslet) inside tangent balls :math:`B(c, R)`.  Evaluating any number of
   close off-surface targets (:math:`10^{-3} h` to :math:`10^{-1} h`) inside
   a ball costs :math:`O((p + 1)^2) = O(1)` per target with no per-target
   adaptive quadrature.

3. **Direct Full-Kernel & Windowed-DMK Touching Compression**:
   Supports both direct full-kernel (:math:`G_{\\mathrm{full}}`, default
   ``windowed_dmk=False``) touching-patch compression via Proxy-Ring Row-ID
   (with exact dense break-even fallback and optional seam-strip splitting,
   leaving zero near-set :math:`G_{\\mathrm{long}}` work so List-2+ far-field
   interactions match a standard :math:`1/r` FMM identically) and exact
   :math:`C^\\infty` Windowed-DMK splitting
   :math:`G = G_{\\mathrm{long}} + G_{\\mathrm{short}}`
   (``windowed_dmk=True``, with full honest accounting of the upsampled
   near-set :math:`G_{\\mathrm{long}}` summation).

4. **Head-to-Head Benchmark Harness vs Uncompressed Polar-Duffy Reference**:
   Compares Compressed BBQ against both a full-dense-SVD baseline and an
   internal uncompressed polar/sinh-radial Duffy quadrature reference
   (:class:`PolarDuffyQuadratureReference`, not Jiang & Greengard's released
   DRQ implementation) on exact counted setup FLOPs, four-component per-apply
   FLOPs, storage, 20-iteration GMRES solve cost, and measured wall times
   across triaxial ellipsoids, curved wavy tori, and spheres.
"""

from __future__ import annotations

from typing import Any

from volumential.fmm.compressed_bbq.benchmark import (
    BBQBenchmarkResult,
    PolarDuffyQuadratureReference,
    ReferenceCostReport,
    _estimate_full_dense_svd_baseline as _estimate_full_dense_svd_baseline,
    _rel_l2 as _rel_l2,
    benchmark_compressed_bbq_case,
    run_compressed_bbq_benchmark_suite,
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
from volumential.fmm.compressed_bbq.config import (
    ApplyExecutionCounters,
    BBQCostMetrics,
    CompressedBBQConfig,
    FarFieldFMMCost,
    PairClassStats,
    _build_upsampling_table as _build_upsampling_table,
    estimate_smooth_far_field_fmm_cost,
)
from volumential.fmm.compressed_bbq.expansions import (
    LocalBallExpansion,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_solid_harmonics_and_grad,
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
from volumential.fmm.compressed_bbq.operator import CompressedBBQOperator


def __getattr__(name: str) -> Any:
    """Resolve deprecated compatibility aliases on module attribute access.

    Exposes ``DirectRadialQuadratureReference`` as a backwards-compatibility
    alias for :class:`PolarDuffyQuadratureReference` (an internal uncompressed
    polar-Duffy reference, NOT Jiang & Greengard's released DRQ software).
    """
    if name == "DirectRadialQuadratureReference":
        return PolarDuffyQuadratureReference
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "VALID_KERNEL_FAMILIES",
    "VALID_LAYER_KINDS",
    "VALID_PAIR_KINDS",
    "VALID_SETUP_MODES",
    "ApplyExecutionCounters",
    "BBQBenchmarkResult",
    "BBQCostMetrics",
    "BBQKernelSpec",
    "CompressedBBQConfig",
    "CompressedBBQOperator",
    "CompressedBlock",
    "FarFieldFMMCost",
    "IntrinsicPatchSurface",
    "KernelFamily",
    "LayerKind",
    "LocalBallExpansion",
    "PairClassStats",
    "PairKind",
    "PolarDuffyQuadratureReference",
    "ReferenceCostReport",
    "SetupMode",
    "benchmark_compressed_bbq_case",
    "build_intrinsic_patch_surface",
    "build_polar_sinh_rule",
    "classify_panel_pair",
    "closest_point_on_patch_batch",
    "estimate_smooth_far_field_fmm_cost",
    "eval_bbq_outgoing_and_grad",
    "eval_bbq_regular_basis",
    "eval_intrinsic_patch_chart",
    "eval_intrinsic_patch_chart_batched",
    "eval_solid_harmonics_and_grad",
    "eval_windowed_kernel",
    "greens_boundary_data_3d",
    "lagrange_1d_val_deriv",
    "make_ellipsoid_patch_surface",
    "make_sphere_patch_surface",
    "make_wavy_torus_patch_surface",
    "run_compressed_bbq_benchmark_suite",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if (
        _export_obj is not None
        and getattr(_export_obj, "__module__", "").startswith(f"{__name__}.")
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
