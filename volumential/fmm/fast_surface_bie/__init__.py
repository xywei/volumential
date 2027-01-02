# SPDX-License-Identifier: MIT
"""Compiled Loopty near/far evaluators and two-level coarse surface BIE solver."""

from __future__ import annotations

import contextlib

from volumential.fmm.fast_surface_bie._backend import (
    _FAMILY_TO_CODE as _FAMILY_TO_CODE,
    _KERNEL_HELMHOLTZ as _KERNEL_HELMHOLTZ,
    _KERNEL_LAPLACE as _KERNEL_LAPLACE,
    _KERNEL_YUKAWA as _KERNEL_YUKAWA,
    LowRankFormat,
    NearBackendMode,
    _assemble_coarse_far_matrix_loopty as _assemble_coarse_far_matrix_loopty,
    _pack_far_csr as _pack_far_csr,
    compiled_backend_available,
    compiled_backend_info,
)
from volumential.fmm.fast_surface_bie.benchmarks import (
    CompiledNearFieldBenchmark,
    PreconditionedGMRESBenchmark,
    SurfaceBIEGMRESResult,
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
del _n, _o, contextlib
