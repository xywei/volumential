# SPDX-License-Identifier: MIT
"""Compatibility re-exports for two-stage 3D vertex cluster compression."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_two_stage import (
    _compress_two_stage_clusters,
)


__all__ = ["_compress_two_stage_clusters"]
