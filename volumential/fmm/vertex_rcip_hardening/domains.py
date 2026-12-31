# SPDX-License-Identifier: MIT
"""Compatibility re-exports for hardened 3D polyhedral domains."""

from __future__ import annotations

from volumential.fmm.recursive_3d_rcip._vertex_polyhedra import (
    build_orthogonal_kite_polyhedron_domain,
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    make_unseen_oblique_triangular_prism_domain,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
    wrap_multipatch_box_hardened_domain,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    HardenedVertexDomain3D,
)


__all__ = [
    "HardenedVertexDomain3D",
    "build_orthogonal_kite_polyhedron_domain",
    "make_skewed_tetrahedron_domain",
    "make_unseen_asymmetric_4face_pyramid_domain",
    "make_unseen_oblique_triangular_prism_domain",
    "wrap_ball_octant_hardened_domain",
    "wrap_cube_hardened_domain",
    "wrap_fichera_hardened_domain",
    "wrap_multipatch_box_hardened_domain",
]
