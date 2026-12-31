# SPDX-License-Identifier: MIT
"""Geometry type aliases, analytic patch registry, and quad-patch builders."""

from __future__ import annotations

import math
from typing import Any, Literal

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
from volumential.fmm.vertex_rcip_hardening import HardenedVertexDomain3D


FeatureClass = Literal["smooth", "edge", "vertex"]
GeometryKind = Literal["intrinsic_patch", "curved_edge", "vertex_domain"]
GeometryInput = (
    IntrinsicPatchSurface
    | SphericalLens3D
    | VariableDihedralRidge3D
    | HardenedVertexDomain3D
    | RecursiveVertexDomain3D
)

# ABA-safe weak-identity registry mapping patched sharp-edge surfaces back to
# their exact analytic ridge geometry without any bare id() calls.
_PATCH_ANALYTIC_REGISTRY: WeakIdentityMap[
    IntrinsicPatchSurface, SphericalLens3D | VariableDihedralRidge3D
] = WeakIdentityMap()


def _register_patch_analytic(
    surf: IntrinsicPatchSurface,
    analytic: SphericalLens3D | VariableDihedralRidge3D,
) -> None:
    """Associate a patched IntrinsicPatchSurface with its analytic geometry."""
    _PATCH_ANALYTIC_REGISTRY[surf] = analytic


def _build_two_cap_disk_panels(
    r_eq: float,
    z_cap_fn: Any,
    *,
    subdivisions: int,
    quad_order: int,
    inner_frac: float,
) -> np.ndarray:
    """Assemble 5-macro-chart-per-cap quad panels over disk of radius ``r_eq``."""
    a = inner_frac * r_eq
    gl_x, _ = leggauss(quad_order)

    def _eval_macro(
        chart_id: int, cap: int, u_m: np.ndarray, v_m: np.ndarray
    ) -> np.ndarray:
        if chart_id == 0:
            x, y = a * u_m, a * v_m
        else:
            rot_idx = chart_id - 1
            s, ang = 0.5 * (1.0 + u_m), 0.25 * math.pi * v_m
            x0 = (1.0 - s) * a + s * (r_eq * np.cos(ang))
            y0 = (1.0 - s) * (a * v_m) + s * (r_eq * np.sin(ang))
            c_r, s_r = (
                math.cos(0.5 * math.pi * rot_idx),
                math.sin(0.5 * math.pi * rot_idx),
            )
            x, y = c_r * x0 - s_r * y0, s_r * x0 + c_r * y0
        return np.stack([x, y, z_cap_fn(x, y, cap)], axis=-1)

    edges = np.linspace(-1.0, 1.0, subdivisions + 1)
    panels: list[np.ndarray] = []
    for cap in (+1, -1):
        for chart_id in range(5):
            for iu in range(subdivisions):
                u_loc = 0.5 * (edges[iu + 1] - edges[iu]) * gl_x + 0.5 * (
                    edges[iu] + edges[iu + 1]
                )
                for iv in range(subdivisions):
                    v_loc = 0.5 * (edges[iv + 1] - edges[iv]) * gl_x + 0.5 * (
                        edges[iv] + edges[iv + 1]
                    )
                    gu, gv = np.meshgrid(u_loc, v_loc, indexing="ij")
                    if cap < 0:
                        gv = gv[:, ::-1]
                    panels.append(_eval_macro(chart_id, cap, gu, gv).reshape(-1, 3))
    return np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64)


def make_lens_patch_surface(
    lens: SphericalLens3D | None = None,
    *,
    subdivisions: int = 1,
    quad_order: int = 10,
    inner_frac: float = 0.45,
) -> IntrinsicPatchSurface:
    """Build a closed non-singular quad-patch surface of a 3D curved lens."""
    if subdivisions < 1:
        raise ValueError(f"subdivisions must be >= 1, got {subdivisions!r}")
    if not (0.2 < inner_frac < 0.65):
        raise ValueError(f"inner_frac must lie in (0.2, 0.65), got {inner_frac!r}")
    lens_obj = SphericalLens3D() if lens is None else lens
    r_eq, rs, z_off = lens_obj.radius, lens_obj.sphere_r, lens_obj.z_off
    panel_nodes = _build_two_cap_disk_panels(
        r_eq,
        lambda x, y, cap: (
            cap
            * (
                np.sqrt(
                    np.maximum(rs * rs - np.minimum(x * x + y * y, r_eq * r_eq), 0.0)
                )
                - z_off
            )
        ),
        subdivisions=subdivisions,
        quad_order=quad_order,
        inner_frac=inner_frac,
    )
    surf = build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=f"patched_{lens_obj.name}_sub{subdivisions}_q{quad_order}",
    )
    _register_patch_analytic(surf, lens_obj)
    return surf


def _make_ridge_patch_surface(
    ridge: VariableDihedralRidge3D, *, subdivisions: int = 1, quad_order: int = 8
) -> IntrinsicPatchSurface:
    """Build a closed quad-patch surface of a ``VariableDihedralRidge3D``."""
    a = ridge.radius

    def _ridge_z(x: np.ndarray, y: np.ndarray, cap: int) -> np.ndarray:
        r = np.minimum(np.hypot(x, y), a)
        phi = np.arctan2(y, x)
        z_base = ridge.saddle_amp * r * r * np.cos(2.0 * phi)
        half_t = (
            0.5
            * ((a * a - r * r) / a)
            * (ridge.slope_mean + ridge.slope_var * (r / a) * np.cos(phi))
        )
        return z_base + cap * half_t

    panel_nodes = _build_two_cap_disk_panels(
        a,
        _ridge_z,
        subdivisions=subdivisions,
        quad_order=quad_order,
        inner_frac=0.45,
    )
    surf = build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=f"patched_{ridge.name}_sub{subdivisions}_q{quad_order}",
    )
    _register_patch_analytic(surf, ridge)
    return surf


def _make_vertex_domain_patch_surface(
    dom: HardenedVertexDomain3D | RecursiveVertexDomain3D, *, quad_order: int = 6
) -> IntrinsicPatchSurface:
    """Sample all faces of a 3D vertex domain into an ``IntrinsicPatchSurface``."""
    raw = dom.domain if isinstance(dom, HardenedVertexDomain3D) else dom
    gl_x, _ = leggauss(quad_order)
    t = 0.5 * (gl_x + 1.0)
    gu, gv = np.meshgrid(t, t, indexing="ij")
    uf, vf = gu.ravel(), gv.ravel()
    panels: list[np.ndarray] = []
    for cl in raw.clusters:
        for face in cl.faces:
            pts, nrms, _ = face.eval_fn(uf, vf)
            p_grid = pts.reshape(quad_order, quad_order, 3)
            # Ensure panel (u, v) tangent cross product matches outward normal
            du = p_grid[-1, 0] - p_grid[0, 0]
            dv = p_grid[0, -1] - p_grid[0, 0]
            if float(np.dot(np.cross(du, dv), nrms[0])) < 0.0:
                p_grid = p_grid[:, ::-1, :]
            panels.append(p_grid.reshape(-1, 3))
    return build_intrinsic_patch_surface(
        np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64),
        quad_order,
        name=f"patched_{raw.name}_q{quad_order}",
    )


def make_cube_patch_surface(
    half_width: float = 0.5, *, panels_per_face_side: int = 1, quad_order: int = 8
) -> IntrinsicPatchSurface:
    """Build a closed quad-patch surface of the cube ``[-a, a]^3``."""
    if half_width <= 0.0:
        raise ValueError(f"half_width must be > 0, got {half_width!r}")
    if panels_per_face_side < 1:
        raise ValueError(
            f"panels_per_face_side must be >= 1, got {panels_per_face_side!r}"
        )
    a = float(half_width)
    gl_x, _ = leggauss(quad_order)
    edges = np.linspace(-a, a, panels_per_face_side + 1)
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
            u_loc = 0.5 * (edges[iu + 1] - edges[iu]) * gl_x + 0.5 * (
                edges[iu] + edges[iu + 1]
            )
            for iv in range(panels_per_face_side):
                v_loc = 0.5 * (edges[iv + 1] - edges[iv]) * gl_x + 0.5 * (
                    edges[iv] + edges[iv + 1]
                )
                gu, gv = np.meshgrid(u_loc, v_loc, indexing="ij")
                panels.append(
                    (
                        c0[None, None, :]
                        + gu[:, :, None] * tu[None, None, :]
                        + gv[:, :, None] * tv[None, None, :]
                    ).reshape(-1, 3)
                )
    return build_intrinsic_patch_surface(
        np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64),
        quad_order,
        name=f"patched_cube_m{panels_per_face_side}_q{quad_order}",
    )
