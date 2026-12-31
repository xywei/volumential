# SPDX-License-Identifier: MIT
"""Compatibility re-exports for two-stage 3D vertex close evaluation."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_two_stage import (
    _evaluate_two_stage_potentials,
)


__all__ = ["_evaluate_two_stage_potentials"]
