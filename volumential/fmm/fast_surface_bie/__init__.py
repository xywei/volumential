# SPDX-License-Identifier: MIT
"""Loopty-compiled near-field evaluators and two-level BIE preconditioner."""

from __future__ import annotations

import contextlib
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401

from volumential.fmm._surface_bie_kernels import (  # noqa: F401
    make_rows as _make_rows,
    native_c_surface_bie_kernel as _surface_bie_kernel,
)
from volumential.fmm.compressed_bbq import (
    CompressedBBQOperator as CompressedBBQOperator,
    CompressedBlock as CompressedBlock,
    IntrinsicPatchSurface as IntrinsicPatchSurface,
    KernelFamily as KernelFamily,
)
from volumential.fmm.fast_surface_bie._backend import (
    _FAMILY_TO_CODE as _FAMILY_TO_CODE,
    _KERNEL_HELMHOLTZ as _KERNEL_HELMHOLTZ,
    _KERNEL_LAPLACE as _KERNEL_LAPLACE,
    _KERNEL_YUKAWA as _KERNEL_YUKAWA,
    LowRankFormat,
    NearBackendMode,
    _assemble_coarse_far_matrix_loopty as _assemble_coarse_far_matrix_loopty,
    _expand_block_to_dense as _expand_block_to_dense,
    _is_full_index as _is_full_index,
    _pack_far_csr as _pack_far_csr,
    compiled_backend_available,
    compiled_backend_info,
)
from volumential.fmm.fast_surface_bie.benchmarks import (
    CompiledNearFieldBenchmark,
    PreconditionedGMRESBenchmark,
    SurfaceBIEGMRESResult,
    _default_source_and_test_points as _default_source_and_test_points,
    _eval_direct_potential_at_targets as _eval_direct_potential_at_targets,
    benchmark_compiled_near_field,
    benchmark_two_level_gmres,
    make_smooth_torus_patch_surface,
    solve_surface_bie_gmres,
)
from volumential.fmm.fast_surface_bie.far_field import (
    CompiledFarFieldDirect,
    CompiledSurfaceBIEOperator,
)
from volumential.fmm.fast_surface_bie.near_field import (
    CompiledDenseNearField,
    CompiledHybridNearField,
    CompiledNearFieldStats,
)
from volumential.fmm.fast_surface_bie.preconditioner import (
    TwoLevelCoarseBIEPreconditioner,
    TwoLevelPreconditionerStats,
    _project_block_to_coarse as _project_block_to_coarse,
    _sample_coarse_patch_geometry as _sample_coarse_patch_geometry,
    build_spectral_grid_transfer_1d,
    prolongate_patch_field,
    restrict_patch_field,
)


__all__ = [
    "CompiledDenseNearField", "CompiledFarFieldDirect", "CompiledHybridNearField",
    "CompiledNearFieldBenchmark", "CompiledNearFieldStats",
    "CompiledSurfaceBIEOperator", "LowRankFormat", "NearBackendMode",
    "PreconditionedGMRESBenchmark", "SurfaceBIEGMRESResult",
    "TwoLevelCoarseBIEPreconditioner", "TwoLevelPreconditionerStats",
    "benchmark_compiled_near_field", "benchmark_two_level_gmres",
    "build_spectral_grid_transfer_1d", "compiled_backend_available",
    "compiled_backend_info", "make_smooth_torus_patch_surface",
    "prolongate_patch_field", "restrict_patch_field", "solve_surface_bie_gmres",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
