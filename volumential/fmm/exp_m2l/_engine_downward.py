# SPDX-License-Identifier: MIT
"""Downward (L2L/L2P) helpers for ExpM2LFarFieldEngine."""

from __future__ import annotations

from typing import Any

from volumential.fmm.driver import BoxIndexArray, StageResult
from volumential.fmm.exp_m2l._engine_far import _run_hierarchy_stage, _run_leaf_stage
from volumential.fmm.taylor_m2l.engine._far_downward import (
    _solve_impl,
    _solve_in_memory_impl,
)


def _refine_locals_impl(
    self: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray, local_exps: list[Any],
) -> StageResult:
    """L2L: translate parent local expansions downward via WH or RSR."""
    del level_start_target_or_target_parent_box_nrs, target_or_target_parent_boxes
    return _run_hierarchy_stage(self, local_exps, upward=False)

def _eval_locals_impl(
    self: Any, level_start_target_box_nrs: BoxIndexArray,
    target_boxes: BoxIndexArray, local_exps: list[Any],
) -> StageResult:
    """L2P: evaluate local expansions at leaf nodes (or PDE-conforming fused)."""
    return _run_leaf_stage(
        self, level_start_target_box_nrs, target_boxes, local_exps, is_p2m=False
    )

__all__ = [
    "_eval_locals_impl", "_refine_locals_impl", "_solve_impl",
    "_solve_in_memory_impl",
]
