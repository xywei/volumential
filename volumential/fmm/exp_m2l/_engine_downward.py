# SPDX-License-Identifier: MIT
"""Downward (L2L/L2P) helpers for ExpM2LFarFieldEngine."""

from __future__ import annotations

from typing import Any

from volumential.fmm.driver import BoxIndexArray, StageResult
from volumential.fmm.exp_m2l._engine_far import _run_hierarchy_stage
from volumential.fmm.taylor_m2l.engine._far_downward import (
    _eval_locals_impl,
    _solve_impl,
    _solve_in_memory_impl,
)


def _refine_locals_impl(
    self: Any, _ls: BoxIndexArray, _bx: BoxIndexArray, local_exps: list[Any],
) -> StageResult:
    return _run_hierarchy_stage(self, local_exps, upward=False)


__all__ = [
    "_eval_locals_impl", "_refine_locals_impl", "_solve_impl",
    "_solve_in_memory_impl",
]
