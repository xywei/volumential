# SPDX-License-Identifier: MIT
"""High-performance compiled Loopty+OpenMP BBQ (Ball + RKE) 3D surface evaluators."""

from __future__ import annotations

from volumential.fmm.bbq_fast_eval._backend import (
    _lagrange_1d_val_deriv_safe as _lagrange_1d_val_deriv_safe,
    bbq_fast_backend_available,
    bbq_fast_backend_info,
)
from volumential.fmm.bbq_fast_eval.ball_local import (
    BallLocalExpansionBBQ,
    CompiledQBXBaseline,
    TargetSpecificBBQ,
    eval_reducible_pde_addition_theorem,
)
from volumential.fmm.bbq_fast_eval.hybrid import (
    CompiledPolarDuffyReference,
    FastBBQEvaluator,
    HybridPrecomputeBBQ,
    TwoLevelSpectralPreconditioner,
    estimate_breakeven_evals,
)
from volumential.fmm.bbq_fast_eval.specs import (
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
    default_bbq_memory_budget_bytes,
)


__all__ = [
    "BallCenterMode", "BallLocalExpansionBBQ", "CompiledPolarDuffyReference",
    "CompiledQBXBaseline", "FarFieldMode", "FastBBQApplyStats", "FastBBQEvaluator",
    "FastBBQGMRESResult", "FastBBQMode", "FastBBQOperatorSpec", "FastKernelFamily",
    "HybridCompressionMode", "HybridPrecomputeBBQ", "PairClassCompressionStats",
    "PairClassKind", "ReduciblePDEKind", "TargetSpecificBBQ",
    "TwoLevelSpectralPreconditioner", "bbq_fast_backend_available",
    "bbq_fast_backend_info", "default_bbq_memory_budget_bytes",
    "estimate_breakeven_evals", "eval_reducible_pde_addition_theorem",
]
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        _o.__module__ = __name__
del _n, _o
