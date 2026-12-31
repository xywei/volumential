# SPDX-License-Identifier: MIT
"""Compatibility re-exports for hardened cluster compression."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_compress import (
    _Cluster3DCompression as _HardenedClusterCompression,
    _compress_cluster_hardened,
    _reconstruct_cluster_fine_shells,
    compute_adaptive_vertex_depth,
)


__all__ = [
    "_HardenedClusterCompression",
    "_compress_cluster_hardened",
    "_reconstruct_cluster_fine_shells",
    "compute_adaptive_vertex_depth",
]
