# SPDX-License-Identifier: MIT
"""Mixed-precision Flexible GMRES (FGMRES) and Iterative Refinement solvers.

Accelerates second-kind volume integral equations (Lippmann-Schwinger,
screened Poisson, variable-coefficient Helmholtz) to full 12-14 digit ``FP64``
accuracy in typically 2-5 outer ``FP64`` operator applies by preconditioning
with fast ``fp32`` or ``fp16_mixed`` inner DMK / PDE-conforming FMM solvers.

Choosing an entry point
-----------------------
- :func:`~volumential.solvers.mixed_precision.solve_volume_ie_mixed_precision`
  — high-level driver building paired ``FP64`` and narrow-precision operators
  on one tree geometry.
- :func:`~volumential.solvers.mixed_precision.mixed_precision_fgmres` —
  recommended default for general operator pairs ``(A_fp64, A_low)`` or
  multi-tier cascades ``{"fp16_mixed": A16, "fp32": A32}``.
- :func:`~volumential.solvers.mixed_precision.mixed_precision_iterative_refinement`
  — safeguarded ``FP64`` outer defect correction with automatic precision
  escalation for well-conditioned systems.
- :func:`~volumential.solvers.mixed_precision.fgmres` — standalone
  right-preconditioned FGMRES with DGKS reorthogonalization (host NumPy or
  device-resident OpenCL arrays).
- :class:`~volumential.solvers.mixed_precision.MixedPrecisionSolveResult` —
  structured convergence, escalation, and timing telemetry.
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
