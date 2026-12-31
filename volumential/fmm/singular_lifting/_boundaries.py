# SPDX-License-Identifier: MIT
"""Boundary panel quadrature and uniform box mesh builders (2D & 3D)."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.singular_lifting._types import BoundaryMesh2D, BoundaryMesh3D


def _dyadic_1d_intervals(
    length: float,
    n_levels: int,
    *,
    grade_start: bool = True,
    grade_end: bool = False,
) -> list[tuple[float, float]]:
    """Build 1D dyadic corner-graded subintervals on ``[0, length]``."""
    if grade_start and grade_end:
        left = _dyadic_1d_intervals(
            0.5 * length, n_levels, grade_start=True, grade_end=False
        )
        return left + [(length - b, length - a) for a, b in reversed(left)]
    if grade_end and not grade_start:
        left = _dyadic_1d_intervals(
            length, n_levels, grade_start=True, grade_end=False
        )
        return [(length - b, length - a) for a, b in reversed(left)]
    if not grade_start and not grade_end:
        return [(0.0, length)]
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
    """Build Gauss--Legendre (optionally corner-graded) nodes on a 2D segment."""
    gl_x, gl_w = leggauss(n_gl)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    tangent = vec / length

    def _map(
        anchor: np.ndarray,
        direction: np.ndarray,
        seg_len: float,
        levels: int,
        *,
        rev: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        ivs = (
            _dyadic_1d_intervals(seg_len, levels, grade_start=True, grade_end=False)
            if levels > 0
            else [(0.0, seg_len)]
        )
        pts = np.vstack(
            [
                anchor[None, :]
                + (0.5 * (b - a) * gl_x + 0.5 * (a + b))[:, None]
                * direction[None, :]
                for a, b in ivs
            ]
        )
        wts = np.concatenate([0.5 * (b - a) * gl_w for a, b in ivs])
        return (pts[::-1].copy(), wts[::-1].copy()) if rev else (pts, wts)

    if grade_start and grade_end and n_levels > 0:
        pl, wl = _map(p0, tangent, 0.5 * length, n_levels)
        pr, wr = _map(p1, -tangent, 0.5 * length, n_levels, rev=True)
        pts, wts = np.vstack([pl, pr]), np.concatenate([wl, wr])
    elif grade_end and not grade_start and n_levels > 0:
        pts, wts = _map(p1, -tangent, length, n_levels, rev=True)
    else:
        pts, wts = _map(p0, tangent, length, n_levels if grade_start else 0)
    return pts, np.broadcast_to(normal[None, :], pts.shape).copy(), wts


def build_disk_boundary_2d(
    radius: float = 1.0, n_theta: int = 128
) -> BoundaryMesh2D:
    """Build a spectrally accurate periodic trapezoidal mesh on a circle."""
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    nrms = np.column_stack([np.cos(th), np.sin(th)])
    return BoundaryMesh2D(
        points=radius * nrms,
        normals=nrms,
        weights=np.full(n_theta, 2.0 * np.pi * radius / n_theta, dtype=np.float64),
        curvatures=np.full(n_theta, 1.0 / radius, dtype=np.float64),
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
    """Build a 1D corner-graded boundary mesh for a 2D circular sector."""
    origin = np.zeros(2, dtype=np.float64)
    p1, n1, w1 = _quadrature_on_segment_2d(
        origin,
        np.array([radius, 0.0]),
        np.array([0.0, -1.0]),
        n_gl=n_gl_edge,
        n_levels=n_dyadic_levels,
        grade_start=True,
    )
    p2, n2, w2 = _quadrature_on_segment_2d(
        origin,
        np.array([radius * math.cos(angle), radius * math.sin(angle)]),
        np.array([-math.sin(angle), math.cos(angle)]),
        n_gl=n_gl_edge,
        n_levels=n_dyadic_levels,
        grade_start=True,
    )

    gl_x, gl_w = leggauss(n_gl_arc)
    edges = np.linspace(0.0, angle, n_arc_panels + 1)
    arc_th = np.concatenate(
        [
            0.5 * (edges[i + 1] - edges[i]) * gl_x + 0.5 * (edges[i] + edges[i + 1])
            for i in range(n_arc_panels)
        ]
    )
    arc_w = np.concatenate(
        [
            0.5 * (edges[i + 1] - edges[i]) * gl_w * radius
            for i in range(n_arc_panels)
        ]
    )
    arc_n = np.column_stack([np.cos(arc_th), np.sin(arc_th)])
    return BoundaryMesh2D(
        points=np.vstack([p1, radius * arc_n, p2]),
        normals=np.vstack([n1, arc_n, n2]),
        weights=np.concatenate([w1, arc_w, w2]),
        curvatures=np.concatenate(
            [
                np.zeros(len(p1)),
                np.full(len(arc_th), 1.0 / radius),
                np.zeros(len(p2)),
            ]
        ),
    )


def build_lshape_boundary_2d(
    half_size: float = 1.0,
    *,
    n_gl_edge: int = 16,
    n_dyadic_levels: int = 52,
    n_smooth_panels: int = 4,
) -> BoundaryMesh2D:
    """Build a 1D corner-graded boundary mesh for the L-shape domain."""
    sz = float(half_size)
    edges = (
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
    )
    pts_l, nrms_l, wts_l = [], [], []
    for p0, p1, nrm, gs, ge in edges:
        if gs or ge:
            p, n, w = _quadrature_on_segment_2d(
                p0,
                p1,
                nrm,
                n_gl=n_gl_edge,
                n_levels=n_dyadic_levels,
                grade_start=gs,
                grade_end=ge,
            )
            pts_l.append(p)
            nrms_l.append(n)
            wts_l.append(w)
        else:
            ts = np.linspace(0.0, 1.0, n_smooth_panels + 1)
            for j in range(n_smooth_panels):
                p, n, w = _quadrature_on_segment_2d(
                    (1.0 - ts[j]) * p0 + ts[j] * p1,
                    (1.0 - ts[j + 1]) * p0 + ts[j + 1] * p1,
                    nrm,
                    n_gl=n_gl_edge,
                )
                pts_l.append(p)
                nrms_l.append(n)
                wts_l.append(w)
    points = np.vstack(pts_l)
    return BoundaryMesh2D(
        points=points,
        normals=np.vstack(nrms_l),
        weights=np.concatenate(wts_l),
        curvatures=np.zeros(len(points)),
    )


def build_lshape_uniform_boxes_2d(
    n_per_unit: int = 4, half_size: float = 1.0
) -> np.ndarray:
    """Tile :math:`[-L, L]^2 \\setminus (0, L)^2` with ``3*n_per_unit**2`` boxes."""
    if n_per_unit < 1:
        raise ValueError(f"n_per_unit must be >= 1, got {n_per_unit}.")
    sz = float(half_size)
    boxes = []
    for qx0, qx1, qy0, qy1 in (
        (-sz, 0.0, -sz, 0.0),
        (0.0, sz, -sz, 0.0),
        (-sz, 0.0, 0.0, sz),
    ):
        xs, ys = (
            np.linspace(qx0, qx1, n_per_unit + 1),
            np.linspace(qy0, qy1, n_per_unit + 1),
        )
        boxes.extend(
            [xs[ix], xs[ix + 1], ys[iy], ys[iy + 1]]
            for ix in range(n_per_unit)
            for iy in range(n_per_unit)
        )
    return np.asarray(boxes, dtype=np.float64)


def build_sphere_boundary_3d(
    radius: float = 1.0, n_theta: int = 24, n_phi: int = 48
) -> BoundaryMesh3D:
    """Build a tensor Gauss--Legendre / trapezoidal quadrature on a sphere."""
    mu, w_mu = leggauss(n_theta)
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    normals = np.column_stack(
        [
            (sin_th[:, None] * np.cos(phi)[None, :]).ravel(),
            (sin_th[:, None] * np.sin(phi)[None, :]).ravel(),
            np.broadcast_to(mu[:, None], (n_theta, n_phi)).ravel(),
        ]
    )
    weights = (radius * radius * 2.0 * np.pi / n_phi) * np.broadcast_to(
        w_mu[:, None], (n_theta, n_phi)
    ).ravel()
    n_nodes = len(normals)
    return BoundaryMesh3D(
        points=radius * normals,
        normals=normals,
        weights=weights,
        mean_curvature=np.full(n_nodes, 1.0 / radius),
        gauss_curvature=np.full(n_nodes, 1.0 / (radius * radius)),
    )


def build_cube_boundary_3d(
    half_size: float = 1.0, n_per_axis: int = 16
) -> BoundaryMesh3D:
    """Build a 6-face tensor Gauss--Legendre surface mesh on :math:`[-L, L]^3`."""
    sz = float(half_size)
    gl_x, gl_w = leggauss(n_per_axis)
    u, w1 = sz * gl_x, sz * gl_w
    uu, vv = np.meshgrid(u, u, indexing="ij")
    uf, vf, ww = uu.ravel(), vv.ravel(), (w1[:, None] * w1[None, :]).ravel()
    ones = np.ones_like(uf)
    pts_l, nrms_l, wts_l = [], [], []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        for sign in (-1.0, 1.0):
            coords: list[np.ndarray | None] = [None, None, None]
            coords[axis], coords[other[0]], coords[other[1]] = (
                sign * sz * ones,
                uf,
                vf,
            )
            nrm = np.zeros(3, dtype=np.float64)
            nrm[axis] = sign
            pts_l.append(np.column_stack([c for c in coords if c is not None]))
            nrms_l.append(np.tile(nrm, (len(uf), 1)))
            wts_l.append(ww.copy())
    points = np.vstack(pts_l)
    zeros = np.zeros(len(points), dtype=np.float64)
    return BoundaryMesh3D(
        points=points,
        normals=np.vstack(nrms_l),
        weights=np.concatenate(wts_l),
        mean_curvature=zeros,
        gauss_curvature=zeros.copy(),
    )
