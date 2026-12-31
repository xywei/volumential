# SPDX-License-Identifier: MIT
"""Compatibility re-exports for equivalent-fine-matvec FLOP accounting."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip.vertex_solver import (
    EquivalentFineMatvecCost,
    HardenedVertexSolveResult,
    compute_equivalent_fine_matvecs,
)


__all__ = [
    "EquivalentFineMatvecCost",
    "HardenedVertexSolveResult",
    "compute_equivalent_fine_matvecs",
]
