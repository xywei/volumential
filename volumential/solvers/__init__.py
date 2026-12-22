# SPDX-License-Identifier: MIT
"""Mixed-precision Flexible GMRES (FGMRES) and Iterative Refinement solvers.

Exports:

- :class:`~volumential.solvers.mixed_precision.MixedPrecisionSolveResult`
- :func:`~volumential.solvers.mixed_precision.fgmres`
- :func:`~volumential.solvers.mixed_precision.mixed_precision_iterative_refinement`
- :func:`~volumential.solvers.mixed_precision.mixed_precision_fgmres`
- :func:`~volumential.solvers.mixed_precision.solve_volume_ie_mixed_precision`
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS: dict[str, tuple[str, str]] = {
    "MixedPrecisionSolveResult": (
        "volumential.solvers.mixed_precision",
        "MixedPrecisionSolveResult",
    ),
    "fgmres": ("volumential.solvers.mixed_precision", "fgmres"),
    "mixed_precision_fgmres": (
        "volumential.solvers.mixed_precision",
        "mixed_precision_fgmres",
    ),
    "mixed_precision_iterative_refinement": (
        "volumential.solvers.mixed_precision",
        "mixed_precision_iterative_refinement",
    ),
    "solve_volume_ie_mixed_precision": (
        "volumential.solvers.mixed_precision",
        "solve_volume_ie_mixed_precision",
    ),
}

_SUBMODULES: frozenset[str] = frozenset({"mixed_precision"})

__all__ = [
    "MixedPrecisionSolveResult",
    "fgmres",
    "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement",
    "solve_volume_ie_mixed_precision",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public :mod:`volumential.solvers` exports (PEP 562)."""
    target = _EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f"volumential.solvers.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__, *_SUBMODULES})
