# SPDX-License-Identifier: MIT
"""Loopty-compiled near-field evaluators and two-level BIE preconditioner.

Accelerates smooth 3D surface boundary integral equations built on
:mod:`volumential.fmm.compressed_bbq` with two complementary components:

1. **Loopty Native-C Batched Near-Field Evaluators**:
   Compiles symbolic, precision-generic Loopty ``@kernel`` definitions
   (``volumential.fmm._surface_bie_kernels``) with automatic pure-NumPy
   fallback for both:

   - :class:`CompiledDenseNearField` — contiguous target-grouped CSR dense
     ``(n_b, n_b)`` near-field blocks (matching uncompressed Polar-Duffy near
     storage and work), and
   - :class:`CompiledHybridNearField` — target-grouped CSR direct
     :math:`G_{\\mathrm{full}}` hybrid blocks combining dense blocks (self
     patches and high-rank edge pairs above break-even) with low-rank Row-ID
     or :math:`U (V x)` blocks (vertex-sharing and near non-touching pairs).

2. **Two-Level Spectral Coarse-Grid Surface BIE Preconditioner**:
   :class:`TwoLevelCoarseBIEPreconditioner` restricts fine patch densities
   (:math:`q = 10\\text{--}12`) to coarse Legendre modes
   (:math:`q_{\\mathrm{coarse}} = 4\\text{--}5`) via exact separable 1D
   :math:`L^2`-orthogonal spectral restriction, assembles the coarse BIE
   operator by exact Galerkin projection of the fine near-field blocks plus
   compiled coarse far-field evaluation, factors the small coarse matrix via
   dense LU, and applies right preconditioning with optional block-diagonal
   self-patch high-frequency smoothing.
"""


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
    "CompiledDenseNearField",
    "CompiledFarFieldDirect",
    "CompiledHybridNearField",
    "CompiledNearFieldBenchmark",
    "CompiledNearFieldStats",
    "CompiledSurfaceBIEOperator",
    "LowRankFormat",
    "NearBackendMode",
    "PreconditionedGMRESBenchmark",
    "SurfaceBIEGMRESResult",
    "TwoLevelCoarseBIEPreconditioner",
    "TwoLevelPreconditionerStats",
    "benchmark_compiled_near_field",
    "benchmark_two_level_gmres",
    "build_spectral_grid_transfer_1d",
    "compiled_backend_available",
    "compiled_backend_info",
    "make_smooth_torus_patch_surface",
    "prolongate_patch_field",
    "restrict_patch_field",
    "solve_surface_bie_gmres",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
