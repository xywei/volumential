# SPDX-License-Identifier: MIT
"""Unified Krylov, mixed-precision, and two-level volume-scattering solvers."""

from __future__ import annotations

import importlib
from typing import Any


_SUBMODULES: frozenset[str] = frozenset({"krylov", "mixed_precision", "two_level"})
_EXPORTS: dict[str, str] = {
    "KrylovSolveResult": "volumential.solvers.krylov",
    "MixedPrecisionSolveResult": "volumential.solvers.mixed_precision",
    "fgmres": "volumential.solvers.mixed_precision",
    "gmres": "volumential.solvers.krylov",
    "resolve_solver_precision_budget": "volumential.solvers.krylov",
    "mixed_precision_fgmres": "volumential.solvers.mixed_precision",
    "mixed_precision_iterative_refinement": "volumential.solvers.mixed_precision",
    "solve_volume_ie_mixed_precision": "volumential.solvers.mixed_precision",
    "BoxTransferOperators": "volumential.solvers.two_level",
    "TwoLevelPreconditioner": "volumential.solvers.two_level",
    "TwoLevelSolveResult": "volumential.solvers.two_level",
    "build_box_transfer_operators": "volumential.solvers.two_level",
    "build_lippmann_schwinger_operator": "volumential.solvers.two_level",
    "two_level_lippmann_schwinger_solve": "volumential.solvers.two_level",
}
__all__ = [
    "BoxTransferOperators",
    "KrylovSolveResult",
    "MixedPrecisionSolveResult",
    "TwoLevelPreconditioner",
    "TwoLevelSolveResult",
    "build_box_transfer_operators",
    "build_lippmann_schwinger_operator",
    "fgmres",
    "gmres",
    "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement",
    "resolve_solver_precision_budget",
    "solve_volume_ie_mixed_precision",
    "two_level_lippmann_schwinger_solve",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public :mod:`volumential.solvers` exports (PEP 562)."""
    if name in _SUBMODULES:
        val = importlib.import_module(f"volumential.solvers.{name}")
    elif (mod := _EXPORTS.get(name)) is not None:
        val = getattr(importlib.import_module(mod), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return sorted module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__, *_SUBMODULES})
