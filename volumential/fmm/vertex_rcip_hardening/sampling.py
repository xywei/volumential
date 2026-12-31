# SPDX-License-Identifier: MIT
"""Compatibility re-exports for multi-source and stratified target sampling."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_polyhedra import (
    TARGET_DISTANCE_BANDS,
    _place_exterior_source_at_distance,
    make_five_exterior_sources,
    sample_stratified_interior_targets,
)


__all__ = [
    "TARGET_DISTANCE_BANDS",
    "_place_exterior_source_at_distance",
    "make_five_exterior_sources",
    "sample_stratified_interior_targets",
]
