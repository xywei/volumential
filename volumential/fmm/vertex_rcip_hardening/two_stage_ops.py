# SPDX-License-Identifier: MIT
"""Compatibility re-exports for two-stage 2D-wedge and kite operators."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_two_stage import (
    _build_kite_core_faces,
    _build_kite_core_step_ops,
    _build_kite_shell_quads,
    _detect_vertex_edges_signed,
    _edge_station_indices,
    _eval_2d_wedge_strip_early_stop,
    _eval_face_obj_quads_mat,
    _get_2d_wedge_defect_cached,
    _side_quad,
    _unwind_2d_wedge_strip_quads,
)


__all__ = [
    "_build_kite_core_faces",
    "_build_kite_core_step_ops",
    "_build_kite_shell_quads",
    "_detect_vertex_edges_signed",
    "_edge_station_indices",
    "_eval_2d_wedge_strip_early_stop",
    "_eval_face_obj_quads_mat",
    "_get_2d_wedge_defect_cached",
    "_side_quad",
    "_unwind_2d_wedge_strip_quads",
]
