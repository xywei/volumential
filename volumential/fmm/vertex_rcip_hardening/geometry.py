# SPDX-License-Identifier: MIT
"""Compatibility re-exports for hardened polyhedral geometry helpers."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_polyhedra import (
    _box_signed_distance,
    _convex_polyhedron_signed_distance,
    _decompose_triangle_two_stage,
    _graded_edge_breaks,
    _polyhedron_exact_distance_to_faces,
    compute_midpoint_matched_edge_cuts,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    _make_flat_bilinear_face,
    _make_flat_vertex_face as _make_flat_parallelogram_face,
)


__all__ = [
    "_box_signed_distance",
    "_convex_polyhedron_signed_distance",
    "_decompose_triangle_two_stage",
    "_graded_edge_breaks",
    "_make_flat_bilinear_face",
    "_make_flat_parallelogram_face",
    "_polyhedron_exact_distance_to_faces",
    "compute_midpoint_matched_edge_cuts",
]
