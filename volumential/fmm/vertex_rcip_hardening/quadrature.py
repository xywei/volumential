# SPDX-License-Identifier: MIT
"""Compatibility re-exports for hardened 3D vertex quadrature."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _build_cluster_step_ops as _build_cluster_step_ops_matched,
    _closest_point_flat_quad,
    _closest_point_general_quad,
    _cluster_shell_quads as _cluster_shell_quads_matched,
    _composite_sinh_1d_batch,
    _eval_face_quad_nodes as _eval_face_quad_nodes_fast,
    _quad_n_dof,
    _quad_orders,
    composite_polar_sinh_quad,
    eval_face_quad_block_hardened,
)


__all__ = [
    "_build_cluster_step_ops_matched",
    "_closest_point_flat_quad",
    "_closest_point_general_quad",
    "_cluster_shell_quads_matched",
    "_composite_sinh_1d_batch",
    "_eval_face_quad_nodes_fast",
    "_quad_n_dof",
    "_quad_orders",
    "composite_polar_sinh_quad",
    "eval_face_quad_block_hardened",
]
