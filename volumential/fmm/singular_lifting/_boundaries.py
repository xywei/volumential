# SPDX-License-Identifier: MIT
"""Boundary panel quadrature and uniform box mesh builders (2D & 3D)."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.singular_lifting._types import (
    BoundaryMesh2D,
    BoundaryMesh3D,
)


# ---------------------------------------------------------------------------
# Boundary & uniform-box geometry builders
# ---------------------------------------------------------------------------


def _dyadic_1d_intervals(
    length: float,
    n_levels: int,
    *,
    grade_start: bool = True,
    grade_end: bool = False,
) -> list[tuple[float, float]]:
    """Build 1D dyadic corner-graded subintervals on ``[0, length]``."""
    if grade_start and grade_end:
        half = 0.5 * length
        left = _dyadic_1d_intervals(
            half, n_levels, grade_start=True, grade_end=False
        )
        right = [(length - b, length - a) for a, b in reversed(left)]
        return left + right
    if grade_end and not grade_start:
        left = _dyadic_1d_intervals(
            length, n_levels, grade_start=True, grade_end=False
        )
        return [(length - b, length - a) for a, b in reversed(left)]
    if not grade_start and not grade_end:
        return [(0.0, length)]

    # Geometric dyadic panels from 0 to length: [0, 2^-L], [2^-L, 2^{-(L-1)}], ...
    cuts = [0.0] + [length * (2.0 ** (-k)) for k in range(n_levels, -1, -1)]
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _quadrature_on_segment_2d(
    p0: np.ndarray,
    p1: np.ndarray,
    normal: np.ndarray,
    *,
    n_gl: int,
    n_levels: int = 0,
    grade_start: bool = False,
    grade_end: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build Gauss--Legendre (optionally corner-graded) nodes on a 2D segment.

    Nodes on end-graded panels are constructed from small offsets relative to
    the graded endpoint ``p1`` (avoiding floating-point cancellation at deep
    dyadic levels).
    """
    gl_x, gl_w = leggauss(n_gl)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    tangent = vec / length

    def _map_from_anchor(
        anchor: np.ndarray,
        direction: np.ndarray,
        seg_len: float,
        levels: int,
        *,
        reverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        intervals = (
            _dyadic_1d_intervals(
                seg_len, levels, grade_start=True, grade_end=False
            )
            if levels > 0
            else [(0.0, seg_len)]
        )
        p_blocks = []
        w_blocks = []
        for a, b in intervals:
            s_pts = 0.5 * (b - a) * gl_x + 0.5 * (a + b)
            s_wts = 0.5 * (b - a) * gl_w
            p_blocks.append(anchor[None, :] + s_pts[:, None] * direction[None, :])
            w_blocks.append(s_wts)
        pts_arr = np.vstack(p_blocks)
        wts_arr = np.concatenate(w_blocks)
        if reverse:
            return pts_arr[::-1].copy(), wts_arr[::-1].copy()
        return pts_arr, wts_arr

    if grade_start and grade_end and n_levels > 0:
        half = 0.5 * length
        pts_l, wts_l = _map_from_anchor(p0, tangent, half, n_levels)
        pts_r, wts_r = _map_from_anchor(
            p1, -tangent, half, n_levels, reverse=True
        )
        pts = np.vstack([pts_l, pts_r])
        wts = np.concatenate([wts_l, wts_r])
    elif grade_end and not grade_start and n_levels > 0:
        pts, wts = _map_from_anchor(
            p1, -tangent, length, n_levels, reverse=True
        )
    elif grade_start and n_levels > 0:
        pts, wts = _map_from_anchor(p0, tangent, length, n_levels)
    else:
        pts, wts = _map_from_anchor(p0, tangent, length, 0)

    nrms = np.broadcast_to(normal[None, :], pts.shape).copy()
    return pts, nrms, wts


def build_disk_boundary_2d(
    radius: float = 1.0, n_theta: int = 128
) -> BoundaryMesh2D:
    """Build a spectrally accurate periodic trapezoidal mesh on a circle."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    points = radius * np.column_stack([cos_t, sin_t])
    normals = np.column_stack([cos_t, sin_t])
    weights = np.full(n_theta, 2.0 * np.pi * radius / n_theta, dtype=np.float64)
    curvatures = np.full(n_theta, 1.0 / radius, dtype=np.float64)
    return BoundaryMesh2D(
        points=points,
        normals=normals,
        weights=weights,
        curvatures=curvatures,
    )


def build_sector_boundary_2d(
    radius: float = 1.0,
    angle: float = 1.5 * np.pi,
    *,
    n_gl_edge: int = 16,
    n_dyadic_levels: int = 52,
    n_arc_panels: int = 6,
    n_gl_arc: int = 16,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for a 2D circular sector.

    The sector is :math:`\\{(r\\cos\\theta, r\\sin\\theta) : 0 < r < R,\\;
    0 < \\theta < \\text{angle}\\}` (default :math:`270^\\circ`). Only the 1D
    straight edges are dyadically graded toward the corner at the origin; no
    volume mesh is created.
    """
    origin = np.array([0.0, 0.0], dtype=np.float64)
    end1 = np.array([radius, 0.0], dtype=np.float64)
    end2 = np.array(
        [radius * math.cos(angle), radius * math.sin(angle)], dtype=np.float64
    )
    # Outward normals for 0 < theta < angle:
    # along theta = 0: outward is (0, -1)
    # along theta = angle: outward is (-sin(angle), cos(angle))
    n1 = np.array([0.0, -1.0], dtype=np.float64)
    n2 = np.array([-math.sin(angle), math.cos(angle)], dtype=np.float64)

    p_e1, n_e1, w_e1 = _quadrature_on_segment_2d(
        origin,
        end1,
        n1,
        n_gl=n_gl_edge,
        n_levels=n_dyadic_levels,
        grade_start=True,
    )
    p_e2, n_e2, w_e2 = _quadrature_on_segment_2d(
        origin,
        end2,
        n2,
        n_gl=n_gl_edge,
        n_levels=n_dyadic_levels,
        grade_start=True,
    )

    gl_x, gl_w = leggauss(n_gl_arc)
    arc_edges = np.linspace(0.0, angle, n_arc_panels + 1)
    p_arc_list = []
    n_arc_list = []
    w_arc_list = []
    for i in range(n_arc_panels):
        a, b = arc_edges[i], arc_edges[i + 1]
        th = 0.5 * (b - a) * gl_x + 0.5 * (a + b)
        wt = 0.5 * (b - a) * gl_w * radius
        n_arc = np.column_stack([np.cos(th), np.sin(th)])
        p_arc_list.append(radius * n_arc)
        n_arc_list.append(n_arc)
        w_arc_list.append(wt)

    points = np.vstack([p_e1, *p_arc_list, p_e2])
    normals = np.vstack([n_e1, *n_arc_list, n_e2])
    weights = np.concatenate([w_e1, *w_arc_list, w_e2])
    curvatures = np.concatenate(
        [
            np.zeros(p_e1.shape[0], dtype=np.float64),
            np.full(sum(len(p) for p in p_arc_list), 1.0 / radius, dtype=np.float64),
            np.zeros(p_e2.shape[0], dtype=np.float64),
        ]
    )
    return BoundaryMesh2D(
        points=points, normals=normals, weights=weights, curvatures=curvatures
    )


def build_lshape_boundary_2d(
    half_size: float = 1.0,
    *,
    n_gl_edge: int = 16,
    n_dyadic_levels: int = 52,
    n_smooth_panels: int = 4,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for the L-shape domain.

    The domain is :math:`\\Omega_L = [-L, L]^2 \\setminus (0, L)^2`, with
    re-entrant :math:`270^\\circ` corner at :math:`(0, 0)` spanning angles
    :math:`\\theta \\in [\\pi/2, 2\\pi]`.
    """
    sz = float(half_size)
    # 6 boundary edges in counterclockwise order:
    # (0, 0) -> (L, 0) [re-entrant start], normal (0, 1)
    # (L, 0) -> (L, -L), normal (1, 0)
    # (L, -L) -> (-L, -L), normal (0, -1)
    # (-L, -L) -> (-L, L), normal (-1, 0)
    # (-L, L) -> (0, L), normal (0, 1)
    # (0, L) -> (0, 0) [re-entrant end], normal (1, 0)
    edges = [
        (
            np.array([0.0, 0.0]),
            np.array([sz, 0.0]),
            np.array([0.0, 1.0]),
            True,
            False,
        ),
        (
            np.array([sz, 0.0]),
            np.array([sz, -sz]),
            np.array([1.0, 0.0]),
            False,
            False,
        ),
        (
            np.array([sz, -sz]),
            np.array([-sz, -sz]),
            np.array([0.0, -1.0]),
            False,
            False,
        ),
        (
            np.array([-sz, -sz]),
            np.array([-sz, sz]),
            np.array([-1.0, 0.0]),
            False,
            False,
        ),
        (
            np.array([-sz, sz]),
            np.array([0.0, sz]),
            np.array([0.0, 1.0]),
            False,
            False,
        ),
        (
            np.array([0.0, sz]),
            np.array([0.0, 0.0]),
            np.array([1.0, 0.0]),
            False,
            True,
        ),
    ]

    pts_list = []
    nrms_list = []
    wts_list = []
    for p0, p1, nrm, g_start, g_end in edges:
        if g_start or g_end:
            p, n, w = _quadrature_on_segment_2d(
                p0,
                p1,
                nrm,
                n_gl=n_gl_edge,
                n_levels=n_dyadic_levels,
                grade_start=g_start,
                grade_end=g_end,
            )
            pts_list.append(p)
            nrms_list.append(n)
            wts_list.append(w)
        else:
            # Split smooth edges into equal panels
            ts = np.linspace(0.0, 1.0, n_smooth_panels + 1)
            for j in range(n_smooth_panels):
                q0 = (1.0 - ts[j]) * p0 + ts[j] * p1
                q1 = (1.0 - ts[j + 1]) * p0 + ts[j + 1] * p1
                p, n, w = _quadrature_on_segment_2d(q0, q1, nrm, n_gl=n_gl_edge)
                pts_list.append(p)
                nrms_list.append(n)
                wts_list.append(w)

    points = np.vstack(pts_list)
    return BoundaryMesh2D(
        points=points,
        normals=np.vstack(nrms_list),
        weights=np.concatenate(wts_list),
        curvatures=np.zeros(points.shape[0], dtype=np.float64),
    )


def build_lshape_uniform_boxes_2d(
    n_per_unit: int = 4, half_size: float = 1.0
) -> np.ndarray:
    """Tile :math:`[-L, L]^2 \\setminus (0, L)^2` with ``3 * n_per_unit**2`` boxes.

    Every box is an identical square of side :math:`h = L / n_{\\mathrm{per\\_unit}}`
    with zero volume grading.
    """
    if n_per_unit < 1:
        raise ValueError(f"n_per_unit must be >= 1, got {n_per_unit}.")
    sz = float(half_size)
    quadrants = [(-sz, 0.0, -sz, 0.0), (0.0, sz, -sz, 0.0), (-sz, 0.0, 0.0, sz)]
    boxes = []
    for qx0, qx1, qy0, qy1 in quadrants:
        xs = np.linspace(qx0, qx1, n_per_unit + 1)
        ys = np.linspace(qy0, qy1, n_per_unit + 1)
        for ix in range(n_per_unit):
            for iy in range(n_per_unit):
                boxes.append([xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]])
    return np.asarray(boxes, dtype=np.float64)


def build_sphere_boundary_3d(
    radius: float = 1.0, n_theta: int = 24, n_phi: int = 48
) -> BoundaryMesh3D:
    """Build a tensor Gauss--Legendre / trapezoidal quadrature on a sphere."""
    mu, w_mu = leggauss(n_theta)  # mu = cos(theta) in [-1, 1]
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_phi = 2.0 * np.pi / n_phi

    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)

    nx = (sin_th[:, None] * cos_phi[None, :]).ravel()
    ny = (sin_th[:, None] * sin_phi[None, :]).ravel()
    nz = np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel()

    normals = np.column_stack([nx, ny, nz])
    points = radius * normals
    weights = (
        (radius * radius * w_phi)
        * np.broadcast_to(w_mu[:, None], (n_theta, n_phi)).ravel()
    )
    n_nodes = points.shape[0]
    return BoundaryMesh3D(
        points=points,
        normals=normals,
        weights=weights,
        mean_curvature=np.full(n_nodes, 1.0 / radius, dtype=np.float64),
        gauss_curvature=np.full(n_nodes, 1.0 / (radius * radius), dtype=np.float64),
    )


def build_cube_boundary_3d(
    half_size: float = 1.0, n_per_axis: int = 16
) -> BoundaryMesh3D:
    """Build a 6-face tensor Gauss--Legendre surface mesh on :math:`[-L, L]^3`."""
    sz = float(half_size)
    gl_x, gl_w = leggauss(n_per_axis)
    u = sz * gl_x
    w_1d = sz * gl_w
    uu, vv = np.meshgrid(u, u, indexing="ij")
    ww = (w_1d[:, None] * w_1d[None, :]).ravel()
    u_flat = uu.ravel()
    v_flat = vv.ravel()
    ones = np.ones_like(u_flat)

    pts_list = []
    nrms_list = []
    wts_list = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            coords = [None, None, None]
            nrm = [0.0, 0.0, 0.0]
            other = [a for a in range(3) if a != axis]
            coords[axis] = sign * sz * ones
            coords[other[0]] = u_flat
            coords[other[1]] = v_flat
            nrm[axis] = sign
            pts_list.append(np.column_stack(coords))
            nrm_arr = np.array(nrm, dtype=np.float64)
            nrms_list.append(np.tile(nrm_arr, (len(u_flat), 1)))
            wts_list.append(ww.copy())

    points = np.vstack(pts_list)
    zeros = np.zeros(points.shape[0], dtype=np.float64)
    return BoundaryMesh3D(
        points=points,
        normals=np.vstack(nrms_list),
        weights=np.concatenate(wts_list),
        mean_curvature=zeros,
        gauss_curvature=zeros.copy(),
    )
