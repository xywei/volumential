# SPDX-License-Identifier: MIT
"""Mixed-precision Flexible GMRES (FGMRES) and Iterative Refinement solvers.

Provides production-grade right-preconditioned Flexible GMRES (Saad 1993) with
DGKS-reorthogonalized Modified Gram-Schmidt and complex-safe Givens rotations,
operating transparently on both NumPy host arrays and PyOpenCL
:class:`pyopencl.array.Array` GPU-resident Krylov basis vectors without
host-device round-trips during Arnoldi orthogonalization.

Built on top of :func:`fgmres`:

- :func:`mixed_precision_iterative_refinement`: FP64 outer residual defect
  correction with unit-norm residual scaling, adaptive inner tolerances,
  stagnation/overflow detection, and automatic multi-tier precision escalation
  (``fp16_mixed -> fp32 -> fp64``).
- :func:`mixed_precision_fgmres`: FP64 outer Flexible GMRES preconditioned by
  a fast low-precision inner GMRES solver (single-tier ``fp32`` /
  ``fp16_mixed`` or seamless 2-tier cascade ``fp16_mixed -> fp32 -> fp64``
  within a single Krylov basis).
- :func:`solve_volume_ie_mixed_precision`: high-level Volumential convenience
  driver for second-kind volume integral equations
  :math:`(I + \\operatorname{diag}(c)\\,K)\\sigma = f` (or
  :math:`(I + K\\operatorname{diag}(c))u = f`) using paired ``FP64`` +
  ``FP32``/``FP16-mixed`` Box-DMK, table-backed DMK, or PDE-conforming FMM
  operators sharing the same tree and geometry.
"""


from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping, Sequence  # noqa: F401
from typing import Any, Literal  # noqa: F401

import numpy as np  # noqa: F401

from volumential.solvers.mixed_precision._fgmres import (
    MixedPrecisionSolveResult,
    _apply_givens as _apply_givens,
    _as_matvec_callable as _as_matvec_callable,
    _compute_givens as _compute_givens,
    _is_cl_array as _is_cl_array,
    _solve_upper_triangular as _solve_upper_triangular,
    _VectorOps as _VectorOps,
    fgmres,
)
from volumential.solvers.mixed_precision.refinement import (
    _DEFAULT_TIER_MAX_TOL as _DEFAULT_TIER_MAX_TOL,
    _DEFAULT_TIER_MIN_TOL as _DEFAULT_TIER_MIN_TOL,
    _TIER_ORDER as _TIER_ORDER,
    _AdaptiveInnerPreconditioner as _AdaptiveInnerPreconditioner,
    _check_dynamic_range_safe_for_tier as _check_dynamic_range_safe_for_tier,
    _normalize_inner_tiers as _normalize_inner_tiers,
    _normalize_tier_name as _normalize_tier_name,
    _run_inner_gmres as _run_inner_gmres,
    _select_inner_tol as _select_inner_tol,
    _tier_work_dtype as _tier_work_dtype,
    mixed_precision_fgmres,
    mixed_precision_iterative_refinement,
)
from volumential.solvers.mixed_precision.volume_ie import (
    _default_inner_eps as _default_inner_eps,
    _make_second_kind_op as _make_second_kind_op,
    _resolve_dmk_kernel as _resolve_dmk_kernel,
    _resolve_sumpy_kernel as _resolve_sumpy_kernel,
    solve_volume_ie_mixed_precision,
)


__all__ = [
    "MixedPrecisionSolveResult",
    "fgmres",
    "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement",
    "solve_volume_ie_mixed_precision",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
