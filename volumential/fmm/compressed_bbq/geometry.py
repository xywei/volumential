# SPDX-License-Identifier: MIT
"""Thin re-exports of shared intrinsic patch-surface geometry."""

from __future__ import annotations

from volumential.fmm._bie_common.patch_surface import (
    IntrinsicPatchSurface,
    _rhombic_dodecahedron_faces,
    _sample_sphere_mapped_patches,
    build_intrinsic_patch_surface,
    closest_point_on_patch_batch,
    make_ellipsoid_patch_surface,
    make_sphere_patch_surface,
    make_wavy_torus_patch_surface,
)
from volumential.fmm._bie_common.quadrature import (
    cached_bary_data as _cached_bary_data,
    cached_leggauss as _cached_leggauss,
    eval_intrinsic_patch_chart,
    eval_intrinsic_patch_chart_batched,
    eval_patch_tensor_grid,
    lagrange_1d_val_deriv,
)


__all__ = [
    "IntrinsicPatchSurface",
    "_cached_bary_data",
    "_cached_leggauss",
    "_rhombic_dodecahedron_faces",
    "_sample_sphere_mapped_patches",
    "build_intrinsic_patch_surface",
    "closest_point_on_patch_batch",
    "eval_intrinsic_patch_chart",
    "eval_intrinsic_patch_chart_batched",
    "eval_patch_tensor_grid",
    "lagrange_1d_val_deriv",
    "make_ellipsoid_patch_surface",
    "make_sphere_patch_surface",
    "make_wavy_torus_patch_surface",
]
