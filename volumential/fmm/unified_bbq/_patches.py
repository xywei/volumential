# SPDX-License-Identifier: MIT
"""Geometry type aliases, analytic patch registry, and quad-patch builders."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime._weak_cache import WeakIdentityMap
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    build_intrinsic_patch_surface,
)
from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    SphericalLens3D,
    VariableDihedralRidge3D,
)
from volumential.fmm.vertex_rcip_hardening import (
    HardenedVertexDomain3D,
)


FeatureClass = Literal["smooth", "edge", "vertex"]
GeometryKind = Literal["intrinsic_patch", "curved_edge", "vertex_domain"]
GeometryInput = (
    IntrinsicPatchSurface
    | SphericalLens3D
    | VariableDihedralRidge3D
    | HardenedVertexDomain3D
    | RecursiveVertexDomain3D
)

# Registry mapping patched sharp-edge IntrinsicPatchSurface objects back to
# their exact analytic ridge geometry when constructed by make_lens_patch_surface.
# Uses WeakIdentityMap so frozen dataclasses containing numpy arrays (unhashable)
# are auto-evicted on GC without any id() address-reuse collision risk.
_PATCH_ANALYTIC_REGISTRY: WeakIdentityMap[
    IntrinsicPatchSurface, SphericalLens3D | VariableDihedralRidge3D
] = WeakIdentityMap()


def _register_patch_analytic(
    surf: IntrinsicPatchSurface,
    analytic: SphericalLens3D | VariableDihedralRidge3D,
) -> None:
    """Associate a patched IntrinsicPatchSurface with its analytic geometry."""
    _PATCH_ANALYTIC_REGISTRY[surf] = analytic


# ---------------------------------------------------------------------------
# 1. Patched Surface Builders for Sharp-Edge & Vertex Blind Classification
# ---------------------------------------------------------------------------


def make_lens_patch_surface(
    lens: SphericalLens3D | None = None,
    *,
    subdivisions: int = 1,
    quad_order: int = 10,
    inner_frac: float = 0.45,
) -> IntrinsicPatchSurface:
    """Build a closed non-singular quad-patch surface of a 3D curved lens.

    Decomposes each spherical cap into 5 smooth non-singular quadrilateral
    charts (1 central square plus 4 annular outer sectors meeting the circular
    equator smoothly without any polar Jacobian degeneracy), optionally
    subdivided by ``subdivisions x subdivisions`` per macro-patch, for
    ``10 * subdivisions**2`` patches total.

    Every intra-cap seam is :math:`C^\\infty` smooth (:math:`180^\\circ`),
    while every equatorial seam between the upper and lower caps carries the
    exact interior dihedral angle ``2 * half_angle_deg`` (default ``60`` deg).

    Parameters
    ----------
    lens:
        Optional :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D`
        geometry (defaults to the canonical 60-degree lens of radius ``0.5``).
    subdivisions:
        Number of uniform subdivisions along each axis of the 5 macro-charts
        per cap (``>= 1``).
    quad_order:
        Per-axis Gauss--Legendre quadrature order ``q`` per patch (``>= 2``).
    inner_frac:
        Half-side of the central square chart as a fraction of ``lens.radius``
        (must lie in ``(0.2, 0.65)``).

    Returns
    -------
    IntrinsicPatchSurface
        Closed outward-oriented quad-patch surface of the curved lens.
    """
    if subdivisions < 1:
        raise ValueError(f"subdivisions must be >= 1, got {subdivisions!r}")
    if not (0.2 < inner_frac < 0.65):
        raise ValueError(
            f"inner_frac must lie in (0.2, 0.65), got {inner_frac!r}"
        )

    lens_obj = SphericalLens3D() if lens is None else lens
    r_eq = lens_obj.radius
    a = inner_frac * r_eq
    rs = lens_obj.sphere_r
    z_off = lens_obj.z_off
    gl_x, _ = leggauss(quad_order)

    def _cap_z(x: np.ndarray, y: np.ndarray, cap: int) -> np.ndarray:
        r2 = np.minimum(x * x + y * y, r_eq * r_eq)
        return cap * (np.sqrt(np.maximum(rs * rs - r2, 0.0)) - z_off)

    def _eval_macro(
        chart_id: int, cap: int, u_m: np.ndarray, v_m: np.ndarray
    ) -> np.ndarray:
        # u_m, v_m in [-1, 1]
        if chart_id == 0:
            x = a * u_m
            y = a * v_m
        else:
            rot_idx = chart_id - 1
            s = 0.5 * (1.0 + u_m)
            ang = 0.25 * math.pi * v_m
            x0 = (1.0 - s) * a + s * (r_eq * np.cos(ang))
            y0 = (1.0 - s) * (a * v_m) + s * (r_eq * np.sin(ang))
            c_r = math.cos(0.5 * math.pi * rot_idx)
            s_r = math.sin(0.5 * math.pi * rot_idx)
            x = c_r * x0 - s_r * y0
            y = s_r * x0 + c_r * y0
        z = _cap_z(x, y, cap)
        return np.stack([x, y, z], axis=-1)

    edges = np.linspace(-1.0, 1.0, subdivisions + 1)
    panels: list[np.ndarray] = []
    for cap in (+1, -1):
        for chart_id in range(5):
            for iu in range(subdivisions):
                ua, ub = float(edges[iu]), float(edges[iu + 1])
                u_loc = 0.5 * (ub - ua) * gl_x + 0.5 * (ua + ub)
                for iv in range(subdivisions):
                    va, vb = float(edges[iv]), float(edges[iv + 1])
                    v_loc = 0.5 * (vb - va) * gl_x + 0.5 * (va + vb)
                    gu, gv = np.meshgrid(u_loc, v_loc, indexing="ij")
                    if cap < 0:
                        # Reverse v-axis orientation on lower cap for outward normal
                        gv = gv[:, ::-1]
                    pts = _eval_macro(chart_id, cap, gu, gv)
                    panels.append(pts.reshape(-1, 3))

    panel_nodes = np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64)
    surf = build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=(
            f"patched_{lens_obj.name}_sub{subdivisions}_q{quad_order}"
        ),
    )
    _register_patch_analytic(surf, lens_obj)
    return surf


def make_cube_patch_surface(
    half_width: float = 0.5,
    *,
    panels_per_face_side: int = 1,
    quad_order: int = 8,
) -> IntrinsicPatchSurface:
    """Build a closed quad-patch surface of the cube ``[-a, a]^3``.

    Useful for testing automatic blind classification of 3D vertices (8 corners
    with rank-3 normal fans), 12 sharp 90-degree edges, and smooth interior
    face patches (when ``panels_per_face_side >= 3``).

    Parameters
    ----------
    half_width:
        Half side length :math:`a > 0` of the cube ``[-a, a]^3``.
    panels_per_face_side:
        Number of quad subdivisions along each face axis (``>= 1``).
    quad_order:
        Per-axis Gauss--Legendre quadrature order ``q`` per patch (``>= 2``).

    Returns
    -------
    IntrinsicPatchSurface
        Closed outward-oriented quad-patch cube surface.
    """
    if half_width <= 0.0:
        raise ValueError(f"half_width must be > 0, got {half_width!r}")
    if panels_per_face_side < 1:
        raise ValueError(
            f"panels_per_face_side must be >= 1, got {panels_per_face_side!r}"
        )

    a = float(half_width)
    gl_x, _ = leggauss(quad_order)
    edges = np.linspace(-a, a, panels_per_face_side + 1)

    # (center, tangent_u, tangent_v) with tangent_u x tangent_v = outward
    faces = (
        (
            np.array([a, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            np.array([-a, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
        ),
        (
            np.array([0.0, a, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
        (
            np.array([0.0, -a, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            np.array([0.0, 0.0, a]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ),
        (
            np.array([0.0, 0.0, -a]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
    )

    panels: list[np.ndarray] = []
    for c0, tu, tv in faces:
        for iu in range(panels_per_face_side):
            ua, ub = float(edges[iu]), float(edges[iu + 1])
            u_loc = 0.5 * (ub - ua) * gl_x + 0.5 * (ua + ub)
            for iv in range(panels_per_face_side):
                va, vb = float(edges[iv]), float(edges[iv + 1])
                v_loc = 0.5 * (vb - va) * gl_x + 0.5 * (va + vb)
                gu, gv = np.meshgrid(u_loc, v_loc, indexing="ij")
                pts = (
                    c0[None, None, :]
                    + gu[:, :, None] * tu[None, None, :]
                    + gv[:, :, None] * tv[None, None, :]
                )
                panels.append(pts.reshape(-1, 3))

    panel_nodes = np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64)
    return build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=f"patched_cube_m{panels_per_face_side}_q{quad_order}",
    )

