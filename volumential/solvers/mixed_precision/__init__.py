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
    "MixedPrecisionSolveResult", "fgmres", "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement", "solve_volume_ie_mixed_precision",
]
for _n in __all__:
    with contextlib.suppress(AttributeError, TypeError):
        globals()[_n].__module__ = __name__
del _n, contextlib
