# SPDX-License-Identifier: MIT
"""Mixed-precision Flexible GMRES (FGMRES) and Iterative Refinement solvers."""

from __future__ import annotations

import importlib
from typing import Any


__all__ = [
    "MixedPrecisionSolveResult", "fgmres", "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement", "solve_volume_ie_mixed_precision",
]

def __getattr__(name: str) -> Any:
    """Lazily resolve public :mod:`volumential.solvers` exports (PEP 562)."""
    mod = "volumential.solvers.mixed_precision"
    if name == "mixed_precision":
        val = importlib.import_module(mod)
    elif name in __all__:
        val = getattr(importlib.import_module(mod), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = val
    return val

def __dir__() -> list[str]:
    """Return sorted module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__, "mixed_precision"})
