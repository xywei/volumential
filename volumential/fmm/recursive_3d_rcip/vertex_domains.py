# SPDX-License-Identifier: MIT
"""3D vertex-cluster domain specifications and benchmark polyhedral geometries."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Geometry 3: True Level-by-Level Recursive 3D Vertex Shell RCIP
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VertexFace3D:
    """Parametric quadrilateral face anchored at a 3D vertex ``(u, v) = (0, 0)``.

    Parameters:
        eval_fn: Callable ``(u, v) -> (pos, normal, jac)`` on ``[0, 1]^2``.
        plane_id: Non-negative plane group ID for coplanar zero-skip, or ``-1``
            for curved faces.
        flat_geom: Optional ``(origin, e1, e2, normal)`` for analytic flat
            closest-point projection.
        plane_info: Optional ``(point_on_plane, unit_normal)`` for fast exact
            coplanar skip on non-parallelogram flat faces (e.g., quarter-disks).
        at_origin: Optional factory returning the same face with its vertex at
            the origin, so that positions are offsets from the vertex.
    """

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]
    plane_id: int = -1
    flat_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    plane_info: tuple[np.ndarray, np.ndarray] | None = None
    at_origin: Callable[[], VertexFace3D] | None = None


@dataclass(frozen=True)
class VertexCluster3D:
    """Collection of faces meeting at a 3D vertex, edge midpoint, or smooth patch.

    Parameters:
        kind: One of ``"vertex"`` (2D radial L-shells around ``(0, 0)``),
            ``"edge"`` (1D dyadic shells across ``u in [0, 1]``), or
            ``"smooth"`` (unrefined smooth patch).
        faces: Tuple of :class:`VertexFace3D` patches in canonical order.
        anchor: 3D reference coordinate of the cluster vertex/center.
        congruence_key: Hashable geometric congruence key so isometric clusters
            share local recursive compression when enabled.
        scale_invariant: ``True`` if all faces are flat and meet at ``anchor``
            so Laplace shells are strictly scale-invariant.
    """

    kind: str
    faces: tuple[VertexFace3D, ...]
    anchor: np.ndarray
    congruence_key: str
    scale_invariant: bool = True


@dataclass(frozen=True)
class SmoothCoarsePatch3D:
    """Smooth coarse surface patch used for windowed smooth-patch reduction.

    Parameters:
        eval_fn: Callable ``(u, v) -> (pos, normal, jac)`` on ``[0, 1]^2``.
        p_coarse: Coarse Gauss-Legendre order per axis.
        plane_id: Coplanar plane group ID or ``-1`` for curved patches.
    """

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ]
    p_coarse: int
    plane_id: int = -1


@dataclass(frozen=True)
class RecursiveVertexDomain3D:
    """Closed 3D piecewise-smooth domain decomposed into recursive clusters.

    Parameters:
        name: Human-readable domain name.
        clusters: Tuple of disjoint :class:`VertexCluster3D` regions covering
            the boundary.
        coarse_patches: Smooth coarse patches defining the smooth-patch coarse
            DOF count ``n_coarse``.
        interior_target: Default interior verification point.
        near_vertex_target: Default close-to-vertex verification point.
        near_vertex_cluster_idx: Cluster index owning ``near_vertex_target``.
        exterior_source: Default exterior point source.
        window_rho: Gaussian window length scale ``rho`` for windowed reduction.
        edge_cuts: Relative across-edge cuts on ``[0, 1]`` within each L-shell.
    """

    name: str
    clusters: tuple[VertexCluster3D, ...]
    coarse_patches: tuple[SmoothCoarsePatch3D, ...]
    interior_target: np.ndarray
    near_vertex_target: np.ndarray
    near_vertex_cluster_idx: int
    exterior_source: np.ndarray
    window_rho: float
    edge_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0)


@dataclass(frozen=True)
class RecursiveRCIP3DVertexResult:
    """Result summary for a true recursive shell-by-shell 3D vertex RCIP solve.

    Parameters:
        geometry: Domain name.
        pde: PDE name.
        param: PDE parameter.
        p_shell: Gauss-Legendre order per recursive shell sub-quad.
        n_sub: Number of dyadic recursive refinement levels.
        n_coarse: Smooth-patch coarse DOF count.
        n_outer_shell: Compressed outer buffered-shell DOF count across clusters.
        n_fine: Equivalent fine dyadically graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        flops_reduction: Dense matvec FLOP ratio ``(n_fine / n_coarse)**2``.
        n_unique_clusters_compressed: Number of distinct local clusters compressed.
        n_doubled_levels: Number of deep levels compressed via Redheffer doubling.
        gmres_iters: GMRES iteration count on the compressed system.
        local_setup_time_s: Wall-clock seconds for recursive local shell RCIP.
        setup_time_s: Total setup wall-clock seconds.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at the interior target.
        err_near_vertex: Relative potential error at the close-to-vertex target.
        near_vertex_distance: Physical distance from the target to the vertex.
    """

    geometry: str
    pde: str
    param: float
    p_shell: int
    n_sub: int
    n_coarse: int
    n_outer_shell: int
    n_fine: int
    compression_ratio: float
    flops_reduction: float
    n_unique_clusters_compressed: int
    n_doubled_levels: int
    gmres_iters: int
    local_setup_time_s: float
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_vertex: float
    near_vertex_distance: float


def _make_flat_vertex_face(
    origin: Sequence[float] | np.ndarray,
    e1: Sequence[float] | np.ndarray,
    e2: Sequence[float] | np.ndarray,
    normal: Sequence[float] | np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Construct a flat parallelogram :class:`VertexFace3D` on ``[0, 1]^2``."""
    o_v = np.array(origin, dtype=float)
    e1_v = np.array(e1, dtype=float)
    e2_v = np.array(e2, dtype=float)
    n_v = np.array(normal, dtype=float)
    n_v = n_v / float(np.linalg.norm(n_v))
    jac_val = float(np.linalg.norm(np.cross(e1_v, e2_v)))

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub, vb = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        pos = o_v + ub[..., None] * e1_v + vb[..., None] * e2_v
        nrm = np.broadcast_to(n_v, pos.shape).copy()
        jac = np.full(ub.shape, jac_val, dtype=float)
        return pos, nrm, jac

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=(o_v, e1_v, e2_v, n_v),
        at_origin=lambda: _make_flat_vertex_face(
            np.zeros(3), e1_v, e2_v, n_v, plane_id
        ),
    )


def _canonicalize_orthogonal_3face(
    faces: Sequence[VertexFace3D],
) -> tuple[VertexFace3D, ...]:
    """Order 3 orthogonal flat faces cyclically so isometric vertices match."""
    if len(faces) != 3:
        return tuple(faces)
    geoms = [f.flat_geom for f in faces]
    if any(g is None for g in geoms):
        return tuple(faces)
    # Orient each face so (e1_i, e2_i) follows cyclic order around vertex diagonal:
    # For face i, align e2_i with e1_{(i+1)%3} by swapping (e1, e2) if needed.
    ordered: list[VertexFace3D] = [faces[0]]
    g0 = faces[0].flat_geom
    assert g0 is not None
    cur_e2 = g0[2]
    remaining = list(faces[1:])
    while remaining:
        matched = False
        for idx, cand in enumerate(remaining):
            gc = cand.flat_geom
            assert gc is not None
            if float(np.linalg.norm(gc[1] - cur_e2)) < 1e-12:
                ordered.append(cand)
                cur_e2 = gc[2]
                remaining.pop(idx)
                matched = True
                break
            if float(np.linalg.norm(gc[2] - cur_e2)) < 1e-12:
                swapped = _make_flat_vertex_face(
                    gc[0], gc[2], gc[1], gc[3], cand.plane_id
                )
                ordered.append(swapped)
                cur_e2 = gc[1]
                remaining.pop(idx)
                matched = True
                break
        if not matched:
            ordered.extend(remaining)
            break
    return tuple(ordered)


def make_recursive_cube_domain(
    p_coarse: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the 3D unit cube ``[0, 1]^3`` decomposed into 8 vertex clusters.

    Parameters:
        p_coarse: Smooth-patch coarse Gauss-Legendre order on each of the 6
            cube faces.
        near_vertex_distance: Coordinate offset for ``near_vertex_target``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    plane_map = {
        (0, 0, -1): 0,
        (0, 0, 1): 1,
        (-1, 0, 0): 2,
        (1, 0, 0): 3,
        (0, -1, 0): 4,
        (0, 1, 0): 5,
    }
    clusters: list[VertexCluster3D] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                orig = (
                    0.0 if sx < 0 else 1.0,
                    0.0 if sy < 0 else 1.0,
                    0.0 if sz < 0 else 1.0,
                )
                ex = (-0.5 * sx, 0.0, 0.0)
                ey = (0.0, -0.5 * sy, 0.0)
                ez = (0.0, 0.0, -0.5 * sz)
                nx = (float(sx), 0.0, 0.0)
                ny = (0.0, float(sy), 0.0)
                nz = (0.0, 0.0, float(sz))
                raw_faces = (
                    _make_flat_vertex_face(
                        orig, ex, ey, nz, plane_map[(0, 0, sz)]
                    ),
                    _make_flat_vertex_face(
                        orig, ey, ez, nx, plane_map[(sx, 0, 0)]
                    ),
                    _make_flat_vertex_face(
                        orig, ez, ex, ny, plane_map[(0, sy, 0)]
                    ),
                )
                faces = _canonicalize_orthogonal_3face(raw_faces)
                clusters.append(
                    VertexCluster3D(
                        kind="vertex",
                        faces=faces,
                        anchor=np.array(orig, dtype=float),
                        congruence_key="cube_90_vertex_L0.5",
                        scale_invariant=True,
                    )
                )

    coarse_specs = [
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), 0),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, +1.0), 1),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), 2),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (+1.0, 0.0, 0.0), 3),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 4),
        ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, +1.0, 0.0), 5),
    ]
    coarse_patches = tuple(
        SmoothCoarsePatch3D(
            eval_fn=_make_flat_vertex_face(o, e1, e2, nrm, pid).eval_fn,
            p_coarse=p_coarse,
            plane_id=pid,
        )
        for o, e1, e2, nrm, pid in coarse_specs
    )
    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_cube_vertex",
        clusters=tuple(clusters),
        coarse_patches=coarse_patches,
        interior_target=np.array([0.35, 0.42, 0.58], dtype=float),
        near_vertex_target=np.array([d_n, d_n, d_n], dtype=float),
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.55, -0.45, -0.50], dtype=float),
        window_rho=0.50,
    )


def make_recursive_fichera_domain(
    p_coarse_small: int = 8,
    p_coarse_large: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` recursively.

    Partitions all 24 ``0.5 x 0.5`` boundary squares into canonical vertex,
    saddle, straight-edge, and smooth face-center clusters with only 4 distinct
    singular congruence types (re-entrant vertex, convex vertex, saddle vertex,
    and straight 90-degree edge).

    Parameters:
        p_coarse_small: Coarse order on ``0.5 x 0.5`` smooth patches.
        p_coarse_large: Coarse order on ``1.0 x 1.0`` outer smooth patches.
        near_vertex_distance: Distance from the re-entrant origin ``(0, 0, 0)``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    subcubes = [
        (ix, iy, iz)
        for ix in (0, 1)
        for iy in (0, 1)
        for iz in (0, 1)
        if not (ix == 1 and iy == 1 and iz == 1)
    ]
    subcube_set = set(subcubes)
    plane_id_map: dict[tuple[int, int, int, float], int] = {}

    def _plane_id(nrm: tuple[int, int, int], pt: np.ndarray) -> int:
        offset = round(float(np.dot(nrm, pt)), 4)
        key = (nrm[0], nrm[1], nrm[2], offset)
        if key not in plane_id_map:
            plane_id_map[key] = len(plane_id_map)
        return plane_id_map[key]

    quads_by_vertex: dict[
        tuple[float, float, float],
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
    ] = {}

    for ix, iy, iz in subcubes:
        x0, y0, z0 = -0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz
        specs = [
            ((-1, 0, 0), (x0, y0, z0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            ((+1, 0, 0), (x0 + 0.5, y0, z0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            ((0, -1, 0), (x0, y0, z0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0)),
            ((0, +1, 0), (x0, y0 + 0.5, z0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0)),
            ((0, 0, -1), (x0, y0, z0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
            ((0, 0, +1), (x0, y0, z0 + 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
        ]
        for nrm_i, orig, e1, e2 in specs:
            if (ix + nrm_i[0], iy + nrm_i[1], iz + nrm_i[2]) in subcube_set:
                continue
            o_v = np.array(orig, dtype=float)
            v1 = np.array(e1, dtype=float)
            v2 = np.array(e2, dtype=float)
            n_v = np.array(nrm_i, dtype=float)
            pid = _plane_id(nrm_i, o_v)
            for s1 in (0, 1):
                for s2 in (0, 1):
                    corner = o_v + s1 * v1 + s2 * v2
                    q_e1 = (0.5 if s1 == 0 else -0.5) * v1
                    q_e2 = (0.5 if s2 == 0 else -0.5) * v2
                    vkey = (
                        round(float(corner[0]), 4),
                        round(float(corner[1]), 4),
                        round(float(corner[2]), 4),
                    )
                    quads_by_vertex.setdefault(vkey, []).append(
                        (corner, q_e1, q_e2, n_v, pid)
                    )

    clusters: list[VertexCluster3D] = []
    reent_idx = 0

    for vkey, qlist in sorted(quads_by_vertex.items()):
        anchor = np.array(vkey, dtype=float)
        m = len(qlist)
        uniq_n = {tuple(q[3].tolist()) for q in qlist}
        pos_dots = sum(
            1
            for i in range(m)
            for j in range(m)
            if float(np.dot(qlist[i][1] + qlist[i][2], qlist[j][3])) > 1e-9
        )
        neg_dots = sum(
            1
            for i in range(m)
            for j in range(m)
            if float(np.dot(qlist[i][1] + qlist[i][2], qlist[j][3])) < -1e-9
        )

        if len(uniq_n) == 1:
            # 4 coplanar smooth quadrants -> merge into 1 smooth 0.5 x 0.5 patch!
            n_v = qlist[0][3]
            pid = qlist[0][4]
            # Span along the two axes perpendicular to n_v
            axes = [
                np.eye(3)[ax]
                for ax in range(3)
                if abs(float(n_v[ax])) < 0.5
            ]
            o_m = anchor - 0.25 * axes[0] - 0.25 * axes[1]
            face = _make_flat_vertex_face(
                o_m, 0.5 * axes[0], 0.5 * axes[1], n_v, pid
            )
            clusters.append(
                VertexCluster3D(
                    kind="smooth",
                    faces=(face,),
                    anchor=anchor,
                    congruence_key="fichera_smooth_0.5",
                    scale_invariant=True,
                )
            )
        elif m == 4 and len(uniq_n) == 2:
            # Straight 90-deg edge midpoint: merge each coplanar pair into one
            # 0.25 (across-edge u) x 0.5 (along-edge v) strip!
            by_plane: dict[int, list[Any]] = {}
            for q in qlist:
                by_plane.setdefault(q[4], []).append(q)
            edge_faces: list[VertexFace3D] = []
            plane_items = list(by_plane.values())
            # Edge tangent axis is perpendicular to both plane normals
            n0 = plane_items[0][0][3]
            n1 = plane_items[1][0][3]
            t_edge = np.cross(n0, n1)
            t_edge = t_edge / float(np.linalg.norm(t_edge))
            for pair in plane_items:
                n_v = pair[0][3]
                pid = pair[0][4]
                # Find the vector perpendicular to t_edge (across-edge direction)
                q0_e1, q0_e2 = pair[0][1], pair[0][2]
                e_across = (
                    q0_e1
                    if abs(float(np.dot(q0_e1, t_edge))) < 1e-9
                    else q0_e2
                )
                o_s = anchor - 0.25 * t_edge
                edge_faces.append(
                    _make_flat_vertex_face(
                        o_s, e_across, 0.5 * t_edge, n_v, pid
                    )
                )
            clusters.append(
                VertexCluster3D(
                    kind="edge",
                    faces=tuple(edge_faces),
                    anchor=anchor,
                    congruence_key="fichera_straight_edge_90",
                    scale_invariant=True,
                )
            )
        elif m == 3 and pos_dots > 0 and neg_dots == 0:
            # Re-entrant Fichera origin vertex (0, 0, 0)!
            raw = tuple(
                _make_flat_vertex_face(c, e1, e2, n, pid)
                for c, e1, e2, n, pid in qlist
            )
            reent_idx = len(clusters)
            clusters.append(
                VertexCluster3D(
                    kind="vertex",
                    faces=_canonicalize_orthogonal_3face(raw),
                    anchor=anchor,
                    congruence_key="fichera_reentrant_270",
                    scale_invariant=True,
                )
            )
        elif m == 3 and neg_dots > 0:
            # Convex 90-degree vertex (L=0.25)
            raw = tuple(
                _make_flat_vertex_face(c, e1, e2, n, pid)
                for c, e1, e2, n, pid in qlist
            )
            clusters.append(
                VertexCluster3D(
                    kind="vertex",
                    faces=_canonicalize_orthogonal_3face(raw),
                    anchor=anchor,
                    congruence_key="fichera_convex_90_L0.25",
                    scale_invariant=True,
                )
            )
        else:
            # 5-quadrant saddle vertex at (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5).
            # Canonicalize by cyclic axis of the 0.5 coordinate!
            ax_hi = int(np.argmax(np.abs(anchor)))
            # Cyclic permutation basis (e_a, e_b, e_c) where anchor = 0.5 * e_a
            e_a = np.eye(3)[ax_hi]
            e_b = np.eye(3)[(ax_hi + 1) % 3]
            e_c = np.eye(3)[(ax_hi + 2) % 3]
            # 5 canonical faces in exact cyclic order:
            # 0: plane +e_a, quadrant (-e_b, -e_c)
            # 1: plane +e_a, quadrant (+e_b, -e_c)
            # 2: plane +e_a, quadrant (-e_b, +e_c)
            # 3: reentrant plane +e_b, quadrant (-e_a, +e_c)
            # 4: reentrant plane +e_c, quadrant (-e_a, +e_b)
            pid_a = _plane_id(
                tuple(int(x) for x in e_a), anchor  # type: ignore[arg-type]
            )
            pid_b = _plane_id(
                tuple(int(x) for x in e_b), anchor  # type: ignore[arg-type]
            )
            pid_c = _plane_id(
                tuple(int(x) for x in e_c), anchor  # type: ignore[arg-type]
            )
            saddle_faces = (
                _make_flat_vertex_face(anchor, -0.25 * e_b, -0.25 * e_c, e_a, pid_a),
                _make_flat_vertex_face(anchor, +0.25 * e_b, -0.25 * e_c, e_a, pid_a),
                _make_flat_vertex_face(anchor, -0.25 * e_b, +0.25 * e_c, e_a, pid_a),
                _make_flat_vertex_face(anchor, -0.25 * e_a, +0.25 * e_c, e_b, pid_b),
                _make_flat_vertex_face(anchor, -0.25 * e_a, +0.25 * e_b, e_c, pid_c),
            )
            clusters.append(
                VertexCluster3D(
                    kind="vertex",
                    faces=saddle_faces,
                    anchor=anchor,
                    congruence_key="fichera_saddle_5face",
                    scale_invariant=True,
                )
            )

    # 15 smooth coarse patches (3 outer 1x1 + 3 reentrant + 9 outer L 0.5x0.5)
    coarse_patches_list: list[SmoothCoarsePatch3D] = []
    for o, e1, e2, nrm, pid in [
        ((-0.5, -0.5, -0.5), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), 0),
        ((-0.5, -0.5, -0.5), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 1),
        ((-0.5, -0.5, -0.5), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), 2),
    ]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(o, e1, e2, nrm, pid).eval_fn,
                p_coarse=p_coarse_large,
                plane_id=pid,
            )
        )
    for o, e1, e2, nrm, pid in [
        ((0.0, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (+1.0, 0.0, 0.0), 3),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0), (0.0, +1.0, 0.0), 4),
        ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, +1.0), 5),
    ]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(o, e1, e2, nrm, pid).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=pid,
            )
        )
    for y0, z0 in [(-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(
                    (0.5, y0, z0),
                    (0.0, 0.5, 0.0),
                    (0.0, 0.0, 0.5),
                    (1.0, 0.0, 0.0),
                    6,
                ).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=6,
            )
        )
    for z0, x0 in [(-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(
                    (x0, 0.5, z0),
                    (0.0, 0.0, 0.5),
                    (0.5, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    7,
                ).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=7,
            )
        )
    for x0, y0 in [(-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)]:
        coarse_patches_list.append(
            SmoothCoarsePatch3D(
                eval_fn=_make_flat_vertex_face(
                    (x0, y0, 0.5),
                    (0.5, 0.0, 0.0),
                    (0.0, 0.5, 0.0),
                    (0.0, 0.0, 1.0),
                    8,
                ).eval_fn,
                p_coarse=p_coarse_small,
                plane_id=8,
            )
        )

    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_fichera_corner",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches_list),
        interior_target=np.array([-0.22, -0.18, 0.15], dtype=float),
        near_vertex_target=np.array([-d_n, -d_n, -d_n], dtype=float),
        near_vertex_cluster_idx=reent_idx,
        exterior_source=np.array([0.65, 0.70, 0.75], dtype=float),
        window_rho=0.45,
        edge_cuts=(0.0, 0.04, 0.20, 0.55, 1.0),
    )


def _make_ball_octant_patch_eval(
    patch_id: int,
    flip_u: bool = False,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build exact evaluator for one of the 12 smooth patches of the ball octant."""

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u_in = np.asarray(u, dtype=float)
        if flip_u:
            u_in = 1.0 - u_in
        ub, vb = np.broadcast_arrays(u_in, np.asarray(v, dtype=float))
        if patch_id < 3:
            s2 = 1.0 + ub * ub + vb * vb
            s = np.sqrt(s2)
            inv_s = 1.0 / s
            c0 = inv_s
            c1 = ub * inv_s
            c2 = vb * inv_s
            jac = inv_s / s2
            if patch_id == 0:
                pos = np.stack([c0, c1, c2], axis=-1)
            elif patch_id == 1:
                pos = np.stack([c2, c0, c1], axis=-1)
            else:
                pos = np.stack([c1, c2, c0], axis=-1)
            return pos, pos.copy(), jac

        face_idx = (patch_id - 3) // 3
        sub = (patch_id - 3) % 3
        if sub == 0:
            a_c = 0.5 * ub
            b_c = 0.5 * vb
            da_du = np.full_like(ub, 0.5)
            da_dv = np.zeros_like(ub)
            db_du = np.zeros_like(ub)
            db_dv = np.full_like(ub, 0.5)
        elif sub == 1:
            th = (0.25 * math.pi) * vb
            ct = np.cos(th)
            st = np.sin(th)
            a_c = (1.0 - ub) * 0.5 + ub * ct
            b_c = (1.0 - ub) * (0.5 * vb) + ub * st
            da_du = ct - 0.5
            da_dv = ub * (-0.25 * math.pi * st)
            db_du = st - 0.5 * vb
            db_dv = (1.0 - ub) * 0.5 + ub * (0.25 * math.pi * ct)
        else:
            th = (0.25 * math.pi) * vb
            ct = np.cos(th)
            st = np.sin(th)
            b_c = (1.0 - ub) * 0.5 + ub * ct
            a_c = (1.0 - ub) * (0.5 * vb) + ub * st
            db_du = ct - 0.5
            db_dv = ub * (-0.25 * math.pi * st)
            da_du = st - 0.5 * vb
            da_dv = (1.0 - ub) * 0.5 + ub * (0.25 * math.pi * ct)

        jac = np.abs(da_du * db_dv - da_dv * db_du)
        z0 = np.zeros_like(a_c)
        if face_idx == 0:
            pos = np.stack([a_c, b_c, z0], axis=-1)
            nrm = np.broadcast_to(
                np.array([0.0, 0.0, -1.0], dtype=float), pos.shape
            ).copy()
        elif face_idx == 1:
            pos = np.stack([z0, a_c, b_c], axis=-1)
            nrm = np.broadcast_to(
                np.array([-1.0, 0.0, 0.0], dtype=float), pos.shape
            ).copy()
        else:
            pos = np.stack([b_c, z0, a_c], axis=-1)
            nrm = np.broadcast_to(
                np.array([0.0, -1.0, 0.0], dtype=float), pos.shape
            ).copy()
        return pos, nrm, jac

    return _eval


def make_recursive_ball_octant_domain(
    p_coarse: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the unit ball octant partitioned into 4 vertex clusters.

    Contains 1 flat origin vertex cluster ``(0, 0, 0)`` and 3 cyclically
    isometric curved-edge vertex clusters at ``(1, 0, 0)``, ``(0, 1, 0)``, and
    ``(0, 0, 1)``.

    Parameters:
        p_coarse: Smooth-patch coarse Gauss-Legendre order per axis.
        near_vertex_distance: Distance from the origin vertex ``(0, 0, 0)``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    # Cluster 0: flat origin (0, 0, 0) with 3 flat [0, 0.5]^2 squares
    c0_faces = _canonicalize_orthogonal_3face(
        (
            _make_flat_vertex_face(
                (0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, -1.0),
                0,
            ),
            _make_flat_vertex_face(
                (0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0),
                (0.0, 0.0, 0.5),
                (-1.0, 0.0, 0.0),
                1,
            ),
            _make_flat_vertex_face(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.5),
                (0.5, 0.0, 0.0),
                (0.0, -1.0, 0.0),
                2,
            ),
        )
    )
    c0 = VertexCluster3D(
        kind="vertex",
        faces=c0_faces,
        anchor=np.array([0.0, 0.0, 0.0], dtype=float),
        congruence_key="ball_octant_origin_flat",
        scale_invariant=True,
    )

    # Clusters 1, 2, 3: cyclically isometric curved vertices at axes (1,0,0), etc.
    plane_normals = {
        0: np.array([0.0, 0.0, -1.0], dtype=float),
        1: np.array([-1.0, 0.0, 0.0], dtype=float),
        2: np.array([0.0, -1.0, 0.0], dtype=float),
    }
    origin_zero = np.zeros(3, dtype=float)
    curved_specs = [
        (np.array([1.0, 0.0, 0.0]), (0, -1), (4, 0), (11, 2)),
        (np.array([0.0, 1.0, 0.0]), (1, -1), (7, 1), (5, 0)),
        (np.array([0.0, 0.0, 1.0]), (2, -1), (10, 2), (8, 1)),
    ]
    clusters: list[VertexCluster3D] = [c0]
    for anchor, (sph_id, sph_pl), (f1_id, f1_pl), (f2_id, f2_pl) in curved_specs:
        faces = (
            VertexFace3D(
                eval_fn=_make_ball_octant_patch_eval(sph_id, flip_u=False),
                plane_id=sph_pl,
                flat_geom=None,
                plane_info=None,
            ),
            VertexFace3D(
                eval_fn=_make_ball_octant_patch_eval(f1_id, flip_u=True),
                plane_id=f1_pl,
                flat_geom=None,
                plane_info=(origin_zero, plane_normals[f1_pl]),
            ),
            VertexFace3D(
                eval_fn=_make_ball_octant_patch_eval(f2_id, flip_u=True),
                plane_id=f2_pl,
                flat_geom=None,
                plane_info=(origin_zero, plane_normals[f2_pl]),
            ),
        )
        clusters.append(
            VertexCluster3D(
                kind="vertex",
                faces=faces,
                anchor=anchor,
                congruence_key="ball_octant_curved_vertex",
                scale_invariant=False,
            )
        )

    coarse_patches = tuple(
        SmoothCoarsePatch3D(
            eval_fn=_make_ball_octant_patch_eval(pid, flip_u=False),
            p_coarse=p_coarse,
            plane_id=-1 if pid < 3 else (pid - 3) // 3,
        )
        for pid in range(12)
    )
    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_ball_octant",
        clusters=tuple(clusters),
        coarse_patches=coarse_patches,
        interior_target=np.array([0.32, 0.28, 0.36], dtype=float),
        near_vertex_target=np.array([d_n, d_n, d_n], dtype=float),
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.55, -0.45, -0.50], dtype=float),
        window_rho=0.45,
    )


def _make_bilinear_flat_face(
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
    normal: np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Construct a flat bilinear quad :class:`VertexFace3D` anchored at ``v00``."""
    p00 = np.asarray(v00, dtype=float)
    p10 = np.asarray(v10, dtype=float)
    p11 = np.asarray(v11, dtype=float)
    p01 = np.asarray(v01, dtype=float)
    n_v = np.asarray(normal, dtype=float)
    n_v = n_v / float(np.linalg.norm(n_v))
    e1 = p10 - p00
    e2 = p01 - p00
    d12 = p11 - p10 - p01 + p00

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub, vb = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        pos = (
            p00
            + ub[..., None] * e1
            + vb[..., None] * e2
            + (ub * vb)[..., None] * d12
        )
        du = e1 + vb[..., None] * d12
        dv = e2 + ub[..., None] * d12
        jac = np.linalg.norm(np.cross(du, dv), axis=-1)
        nrm = np.broadcast_to(n_v, pos.shape).copy()
        return pos, nrm, jac

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=None,
        plane_info=(p00, n_v),
        at_origin=lambda: _make_bilinear_flat_face(
            np.zeros(3), e1, p11 - p00, e2, n_v, plane_id
        ),
    )


def make_recursive_tetrahedron_domain(
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct a skewed 3D tetrahedron decomposed into 4 vertex clusters.

    Splits each of the 4 non-orthogonal triangular faces around its barycenter
    and edge midpoints into 3 exact flat bilinear quads anchored at the
    incident vertices, covering the closed tetrahedron with zero gaps or
    overlap and distinct non-orthogonal dihedral angles (53--78 degrees).

    Parameters:
        p_coarse: Smooth-patch coarse Gauss-Legendre order on each face.
        near_vertex_distance: Physical distance from the sharp apex ``(0,0,0)``
            for ``near_vertex_target``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.25, 0.90, 0.0],
            [0.30, 0.25, 0.85],
        ],
        dtype=float,
    )
    centroid = np.mean(verts, axis=0)
    # 4 triangular faces: vertex triples
    tri_faces = [
        (0, 2, 1),
        (0, 1, 3),
        (1, 2, 3),
        (2, 0, 3),
    ]
    vert_faces: list[list[VertexFace3D]] = [[] for _ in range(4)]
    coarse_patches: list[SmoothCoarsePatch3D] = []

    for f_id, (i0, i1, i2) in enumerate(tri_faces):
        a, b, c = verts[i0], verts[i1], verts[i2]
        nrm = np.cross(b - a, c - a)
        nrm = nrm / float(np.linalg.norm(nrm))
        if float(np.dot(nrm, a - centroid)) < 0.0:
            nrm = -nrm
        m_tri = (a + b + c) / 3.0
        e_ab = 0.5 * (a + b)
        e_bc = 0.5 * (b + c)
        e_ca = 0.5 * (c + a)
        tri_quads = [
            (i0, _make_bilinear_flat_face(a, e_ab, m_tri, e_ca, nrm, f_id)),
            (i1, _make_bilinear_flat_face(b, e_bc, m_tri, e_ab, nrm, f_id)),
            (i2, _make_bilinear_flat_face(c, e_ca, m_tri, e_bc, nrm, f_id)),
        ]
        for vi, qf in tri_quads:
            vert_faces[vi].append(qf)
            coarse_patches.append(
                SmoothCoarsePatch3D(
                    eval_fn=qf.eval_fn,
                    p_coarse=p_coarse,
                    plane_id=f_id,
                )
            )

    clusters = tuple(
        VertexCluster3D(
            kind="vertex",
            faces=tuple(vert_faces[vi]),
            anchor=verts[vi].copy(),
            congruence_key=f"skew_tet_v{vi}",
            scale_invariant=False,
        )
        for vi in range(4)
    )
    inward = centroid - verts[0]
    inward = inward / float(np.linalg.norm(inward))
    return RecursiveVertexDomain3D(
        name="3d_skewed_tetrahedron",
        clusters=clusters,
        coarse_patches=tuple(coarse_patches),
        interior_target=centroid.copy(),
        near_vertex_target=verts[0] + float(near_vertex_distance) * inward,
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.45, -0.40, -0.35], dtype=float),
        window_rho=0.45,
    )


def make_recursive_multipatch_box_domain(
    n_edge_segs: int = 2,
    p_coarse: int = 6,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Build a multi-patch 3D box ``[0, L]^3`` with sparse localized RCIP windows.

    Partitions each face of ``[0, L]^3`` (with ``L = 1 + 0.5 * n_edge_segs``)
    into ``(n_edge_segs + 2)^2`` uniform ``0.5 x 0.5`` tiles:

    - 8 isometric 3-face convex vertex clusters (one congruence key),
    - ``12 * n_edge_segs`` isometric 2-face straight edge clusters (one key),
    - ``6 * n_edge_segs^2`` interior smooth coarse patches.

    Unlike single-vertex toy boxes where one window covers most DOFs, this
    multi-patch domain has genuinely sparse localized RCIP windows
    (``NNZ << 50%``).

    Parameters:
        n_edge_segs: Number of ``0.5``-length interior edge segments per box
            edge (``>= 1``; default ``2`` gives ``L = 2`` with 56 tiles).
        p_coarse: Gauss-Legendre order on each interior smooth coarse patch.
        near_vertex_distance: Coordinate offset for the near-vertex target at
            the origin corner ``(0, 0, 0)``.

    Returns:
        :class:`RecursiveVertexDomain3D` instance.
    """
    if n_edge_segs < 1:
        raise ValueError("n_edge_segs must be >= 1")
    side = 1.0 + 0.5 * n_edge_segs
    h = 0.5
    plane_map = {
        (0, 0, -1): 0,
        (0, 0, 1): 1,
        (-1, 0, 0): 2,
        (1, 0, 0): 3,
        (0, -1, 0): 4,
        (0, 1, 0): 5,
    }

    clusters: list[VertexCluster3D] = []
    # 8 isometric convex 90-degree vertex clusters (arm length h = 0.5)
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                vx = ix * side
                vy = iy * side
                vz = iz * side
                dx = h if ix == 0 else -h
                dy = h if iy == 0 else -h
                dz = h if iz == 0 else -h
                nx = -1 if ix == 0 else 1
                ny = -1 if iy == 0 else 1
                nz = -1 if iz == 0 else 1
                v_pt = (vx, vy, vz)
                raw = (
                    _make_flat_vertex_face(
                        v_pt, (dx, 0.0, 0.0), (0.0, dy, 0.0), (0, 0, nz),
                        plane_map[(0, 0, nz)],
                    ),
                    _make_flat_vertex_face(
                        v_pt, (0.0, dy, 0.0), (0.0, 0.0, dz), (nx, 0, 0),
                        plane_map[(nx, 0, 0)],
                    ),
                    _make_flat_vertex_face(
                        v_pt, (0.0, 0.0, dz), (dx, 0.0, 0.0), (0, ny, 0),
                        plane_map[(0, ny, 0)],
                    ),
                )
                clusters.append(
                    VertexCluster3D(
                        kind="vertex",
                        faces=_canonicalize_orthogonal_3face(raw),
                        anchor=np.array(v_pt, dtype=float),
                        congruence_key="multipatch_box_vertex_90",
                        scale_invariant=True,
                    )
                )

    # 12 * n_edge_segs isometric straight 90-degree edge clusters
    basis = np.eye(3, dtype=float)
    for ax in range(3):
        ax1 = (ax + 1) % 3
        ax2 = (ax + 2) % 3
        t_vec = basis[ax]
        for s1 in (0, 1):
            for s2 in (0, 1):
                c1 = s1 * side
                c2 = s2 * side
                in1 = (h if s1 == 0 else -h) * basis[ax1]
                in2 = (h if s2 == 0 else -h) * basis[ax2]
                n1_v = (-1.0 if s1 == 0 else 1.0) * basis[ax1]
                n2_v = (-1.0 if s2 == 0 else 1.0) * basis[ax2]
                pid1 = plane_map[
                    (int(n1_v[0]), int(n1_v[1]), int(n1_v[2]))
                ]
                pid2 = plane_map[
                    (int(n2_v[0]), int(n2_v[1]), int(n2_v[2]))
                ]
                for seg in range(n_edge_segs):
                    start = (
                        (h + seg * h) * t_vec
                        + c1 * basis[ax1]
                        + c2 * basis[ax2]
                    )
                    anchor = start + 0.5 * h * t_vec
                    # Face 0 lies on plane n1_v (across-edge direction in2)
                    # Face 1 lies on plane n2_v (across-edge direction in1)
                    f0 = _make_flat_vertex_face(
                        start, in2, h * t_vec, n1_v, pid1
                    )
                    f1 = _make_flat_vertex_face(
                        start, in1, h * t_vec, n2_v, pid2
                    )
                    clusters.append(
                        VertexCluster3D(
                            kind="edge",
                            faces=(f0, f1),
                            anchor=anchor,
                            congruence_key="multipatch_box_edge_90",
                            scale_invariant=True,
                        )
                    )

    # 6 * n_edge_segs^2 smooth interior coarse patches (each 0.5 x 0.5)
    coarse_patches: list[SmoothCoarsePatch3D] = []
    for ax in range(3):
        ax1 = (ax + 1) % 3
        ax2 = (ax + 2) % 3
        for s_face in (0, 1):
            n_v = (-1.0 if s_face == 0 else 1.0) * basis[ax]
            pid = plane_map[(int(n_v[0]), int(n_v[1]), int(n_v[2]))]
            c_face = s_face * side * basis[ax]
            for i1 in range(n_edge_segs):
                for i2 in range(n_edge_segs):
                    orig = (
                        c_face
                        + (h + i1 * h) * basis[ax1]
                        + (h + i2 * h) * basis[ax2]
                    )
                    face_tile = _make_flat_vertex_face(
                        orig, h * basis[ax1], h * basis[ax2], n_v, pid
                    )
                    anchor = orig + 0.5 * h * (basis[ax1] + basis[ax2])
                    clusters.append(
                        VertexCluster3D(
                            kind="smooth",
                            faces=(face_tile,),
                            anchor=anchor,
                            congruence_key="multipatch_box_smooth_0.5",
                            scale_invariant=True,
                        )
                    )
                    coarse_patches.append(
                        SmoothCoarsePatch3D(
                            eval_fn=face_tile.eval_fn,
                            p_coarse=p_coarse,
                            plane_id=pid,
                        )
                    )

    d_n = near_vertex_distance / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name=f"3d_multipatch_box_{n_edge_segs}seg",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches),
        interior_target=np.array(
            [0.42 * side, 0.48 * side, 0.53 * side], dtype=float
        ),
        near_vertex_target=np.array([d_n, d_n, d_n], dtype=float),
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.65, -0.55, -0.60], dtype=float),
        window_rho=0.45,
        edge_cuts=(0.0, 0.125, 0.5, 1.0),
    )
