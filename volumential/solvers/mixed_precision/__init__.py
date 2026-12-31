# SPDX-License-Identifier: MIT
"""Mixed-precision Flexible GMRES (FGMRES) and Iterative Refinement solvers."""

from __future__ import annotations

import contextlib

from volumential.solvers.mixed_precision._fgmres import (
    MixedPrecisionSolveResult,
    fgmres,
    mixed_precision_fgmres,
    mixed_precision_iterative_refinement,
)
from volumential.solvers.mixed_precision._volume_ie import (
    solve_volume_ie_mixed_precision,
)


__all__ = [
    "MixedPrecisionSolveResult",
    "fgmres",
    "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement",
    "solve_volume_ie_mixed_precision",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
