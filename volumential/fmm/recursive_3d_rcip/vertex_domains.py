# SPDX-License-Identifier: MIT
"""3D vertex-cluster domain specs, unified config, and benchmark geometries."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VertexConfig:
    """Unified configuration for standard and hardened 3D vertex RCIP solves.

    Parameters:
        p_shell: Gauss-Legendre order per recursive shell sub-quad.
        p_core: Optional inner core Gauss-Legendre order.
        n_sub: Number of dyadic recursive refinement levels.
        use_doubling: Enable Redheffer binary squaring on scale-invariant levels.
        reuse_congruent_clusters: Reuse local compression across congruent clusters.
        rtol: GMRES relative convergence tolerance.
        l_rhs_exact: Top dyadic vertex levels using exact Schur RHS compression.
        hardened: Enable hardened close-eval quadrature and multi-source harness.
        use_two_stage_edge_rcip: Enable two-stage 2D-wedge edge compression.
        n_edge_deep: Base across-edge dyadic refinement depth for two-stage mode.
        l_top_nonlaplace: Top explicit perturbation levels for Yukawa/Helmholtz.
        l_top_curved: Top explicit curved levels before tangent-cone doubling.
        adaptive_depth: Adapt vertex/edge depth from sharpest dihedral angle.
        p_edge: Optional across-edge Gauss-Legendre order for 2D-wedge strips.
        basis: Local terminal cluster basis (``"dyadic_rcip"`` or ``"power_band"``).
        power_band: Radial power range for ``basis="power_band"``.
        power_tol: Truncation tolerance for ``basis="power_band"``.
        power_outer_shells: Outer dyadic shells around terminal power-band block.
    """

    p_shell: int = 6
    p_core: int | None = None
    n_sub: int = 16
    use_doubling: bool = True
    reuse_congruent_clusters: bool = True
    rtol: float = 1e-13
    l_rhs_exact: int = 4
    hardened: bool = False
    use_two_stage_edge_rcip: bool = True
    n_edge_deep: int = 20
    l_top_nonlaplace: int = 12
    l_top_curved: int = 20
    adaptive_depth: bool = True
    p_edge: int | None = None
    basis: str = "dyadic_rcip"
    power_band: tuple[float, float] = (0.25, 25.0)
    power_tol: float = 1e-6
    power_outer_shells: int = 2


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
            coplanar skip on non-parallelogram flat faces.
        at_origin: Optional factory returning the same face shifted to the origin.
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
        kind: One of ``"vertex"``, ``"edge"``, or ``"smooth"``.
        faces: Tuple of :class:`VertexFace3D` patches in canonical order.
        anchor: 3D reference coordinate of the cluster vertex/center.
        congruence_key: Hashable geometric congruence key for sharing compression.
        scale_invariant: ``True`` if all faces are flat and meet at ``anchor``.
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
        clusters: Tuple of disjoint :class:`VertexCluster3D` regions.
        coarse_patches: Smooth coarse patches defining ``n_coarse``.
        interior_target: Default interior verification point.
        near_vertex_target: Default close-to-vertex verification point.
        near_vertex_cluster_idx: Cluster index owning ``near_vertex_target``.
        exterior_source: Default exterior point source.
        window_rho: Gaussian window length scale ``rho``.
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
class HardenedVertexDomain3D:
    """3D piecewise-smooth domain with strip-width matching and distance metadata.

    Parameters:
        domain: Underlying :class:`RecursiveVertexDomain3D`.
        cluster_face_cuts: Optional per-cluster edge-cut overrides.
        h_patch: Characteristic patch width ``h`` for source/target calibration.
        signed_distance_fn: Callable mapping ``(N, 3)`` points to signed distance.
        anchor_vertices: Array of shape ``(n_v, 3)`` of domain vertex coordinates.
        edge_segments: Tuple of ``(p_start, p_end)`` 3D edge segments.
        face_planes: Tuple of ``(point_on_face, outward_unit_normal)`` specs.
        metadata: Extra geometry diagnostics dictionary.
        kite_cluster_specs: Optional per-cluster orthogonal-kite descriptors.
    """

    domain: RecursiveVertexDomain3D
    cluster_face_cuts: tuple[Any, ...] | None
    h_patch: float
    signed_distance_fn: Callable[[np.ndarray], np.ndarray]
    anchor_vertices: np.ndarray
    edge_segments: tuple[tuple[np.ndarray, np.ndarray], ...]
    face_planes: tuple[tuple[np.ndarray, np.ndarray], ...]
    metadata: dict[str, Any]
    kite_cluster_specs: tuple[Any, ...] | None = None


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
        n_unique_clusters_compressed: Distinct local clusters compressed.
        n_doubled_levels: Deep levels compressed via Redheffer doubling.
        gmres_iters: GMRES iteration count on the compressed system.
        local_setup_time_s: Wall-clock seconds for local shell RCIP.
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
        return (
            pos,
            np.broadcast_to(n_v, pos.shape).copy(),
            np.full(ub.shape, jac_val, dtype=float),
        )

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=(o_v, e1_v, e2_v, n_v),
        plane_info=(o_v, n_v),
        at_origin=lambda: _make_flat_vertex_face(
            np.zeros(3), e1_v, e2_v, n_v, plane_id
        ),
    )


def _make_bilinear_flat_face(
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
    normal: np.ndarray,
    plane_id: int,
    *,
    detect_parallelogram: bool = False,
) -> VertexFace3D:
    """Construct a flat bilinear quad :class:`VertexFace3D` anchored at ``v00``."""
    p00 = np.asarray(v00, dtype=float)
    p10 = np.asarray(v10, dtype=float)
    p11 = np.asarray(v11, dtype=float)
    p01 = np.asarray(v01, dtype=float)
    n_v = np.asarray(normal, dtype=float)
    n_v = n_v / float(np.linalg.norm(n_v))
    e1, e2 = p10 - p00, p01 - p00
    d12 = p11 - p10 - p01 + p00
    is_para = detect_parallelogram and float(np.linalg.norm(d12)) < 1e-13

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
        jac = np.linalg.norm(
            np.cross(e1 + vb[..., None] * d12, e2 + ub[..., None] * d12), axis=-1
        )
        return pos, np.broadcast_to(n_v, pos.shape).copy(), jac

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=(p00, e1, e2, n_v) if is_para else None,
        plane_info=(p00, n_v),
        at_origin=lambda: _make_bilinear_flat_face(
            np.zeros(3),
            e1,
            p11 - p00,
            e2,
            n_v,
            plane_id,
            detect_parallelogram=detect_parallelogram,
        ),
    )


def _make_flat_bilinear_face(
    p00: np.ndarray,
    p10: np.ndarray,
    p01: np.ndarray,
    p11: np.ndarray,
    normal: np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Create a planar bilinear quad ordered ``(p00, p10, p01, p11)``."""
    return _make_bilinear_flat_face(
        p00, p10, p11, p01, normal, plane_id, detect_parallelogram=True
    )


def _canonicalize_orthogonal_3face(
    faces: Sequence[VertexFace3D],
) -> tuple[VertexFace3D, ...]:
    """Order 3 orthogonal flat faces cyclically so isometric vertices match."""
    if len(faces) != 3 or any(f.flat_geom is None for f in faces):
        return tuple(faces)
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
            elif float(np.linalg.norm(gc[2] - cur_e2)) < 1e-12:
                ordered.append(
                    _make_flat_vertex_face(gc[0], gc[2], gc[1], gc[3], cand.plane_id)
                )
                cur_e2 = gc[1]
            else:
                continue
            remaining.pop(idx)
            matched = True
            break
        if not matched:
            ordered.extend(remaining)
            break
    return tuple(ordered)


_BOX_PLANE_MAP = {
    (0, 0, -1): 0,
    (0, 0, 1): 1,
    (-1, 0, 0): 2,
    (1, 0, 0): 3,
    (0, -1, 0): 4,
    (0, 1, 0): 5,
}


def make_recursive_cube_domain(
    p_coarse: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the 3D unit cube ``[0, 1]^3`` decomposed into 8 vertex clusters."""
    clusters: list[VertexCluster3D] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                orig = (
                    0.0 if sx < 0 else 1.0,
                    0.0 if sy < 0 else 1.0,
                    0.0 if sz < 0 else 1.0,
                )
                ex, ey, ez = (
                    (-0.5 * sx, 0.0, 0.0),
                    (0.0, -0.5 * sy, 0.0),
                    (0.0, 0.0, -0.5 * sz),
                )
                raw = (
                    _make_flat_vertex_face(
                        orig,
                        ex,
                        ey,
                        (0.0, 0.0, float(sz)),
                        _BOX_PLANE_MAP[(0, 0, sz)],
                    ),
                    _make_flat_vertex_face(
                        orig,
                        ey,
                        ez,
                        (float(sx), 0.0, 0.0),
                        _BOX_PLANE_MAP[(sx, 0, 0)],
                    ),
                    _make_flat_vertex_face(
                        orig,
                        ez,
                        ex,
                        (0.0, float(sy), 0.0),
                        _BOX_PLANE_MAP[(0, sy, 0)],
                    ),
                )
                clusters.append(
                    VertexCluster3D(
                        kind="vertex",
                        faces=_canonicalize_orthogonal_3face(raw),
                        anchor=np.array(orig, dtype=float),
                        congruence_key="cube_90_vertex_L0.5",
                        scale_invariant=True,
                    )
                )
    coarse_specs = [
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0), 0),
        ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1),
        ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0), 2),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 3),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 4),
        ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 5),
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
    """Construct the Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` recursively."""
    subcubes = [
        (ix, iy, iz)
        for ix in (0, 1)
        for iy in (0, 1)
        for iz in (0, 1)
        if not (ix == iy == iz == 1)
    ]
    subcube_set = set(subcubes)
    plane_id_map: dict[tuple[int, int, int, float], int] = {}

    def _plane_id(nrm: tuple[int, int, int], pt: np.ndarray) -> int:
        key = (nrm[0], nrm[1], nrm[2], round(float(np.dot(nrm, pt)), 4))
        return plane_id_map.setdefault(key, len(plane_id_map))

    quads_by_v: dict[
        tuple[float, float, float],
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
    ] = {}
    for ix, iy, iz in subcubes:
        x0, y0, z0 = -0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz
        for nrm_i, orig, e1, e2 in (
            ((-1, 0, 0), (x0, y0, z0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            ((1, 0, 0), (x0 + 0.5, y0, z0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
            ((0, -1, 0), (x0, y0, z0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0)),
            ((0, 1, 0), (x0, y0 + 0.5, z0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.0)),
            ((0, 0, -1), (x0, y0, z0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
            ((0, 0, 1), (x0, y0, z0 + 0.5), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)),
        ):
            if (ix + nrm_i[0], iy + nrm_i[1], iz + nrm_i[2]) in subcube_set:
                continue
            o_v, v1, v2, n_v = (
                np.array(orig),
                np.array(e1),
                np.array(e2),
                np.array(nrm_i, dtype=float),
            )
            pid = _plane_id(nrm_i, o_v)
            for s1 in (0, 1):
                for s2 in (0, 1):
                    c_pt = o_v + s1 * v1 + s2 * v2
                    vkey = (
                        round(float(c_pt[0]), 4),
                        round(float(c_pt[1]), 4),
                        round(float(c_pt[2]), 4),
                    )
                    quads_by_v.setdefault(vkey, []).append(
                        (
                            c_pt,
                            (0.5 if s1 == 0 else -0.5) * v1,
                            (0.5 if s2 == 0 else -0.5) * v2,
                            n_v,
                            pid,
                        )
                    )

    clusters: list[VertexCluster3D] = []
    reent_idx = 0
    eye3 = np.eye(3, dtype=float)
    for vkey, qlist in sorted(quads_by_v.items()):
        anchor = np.array(vkey, dtype=float)
        m = len(qlist)
        uniq_n = {tuple(q[3].tolist()) for q in qlist}
        pos_dots = sum(
            1
            for a in qlist
            for b in qlist
            if float(np.dot(a[1] + a[2], b[3])) > 1e-9
        )
        neg_dots = sum(
            1
            for a in qlist
            for b in qlist
            if float(np.dot(a[1] + a[2], b[3])) < -1e-9
        )
        if len(uniq_n) == 1:
            n_v, pid = qlist[0][3], qlist[0][4]
            axes = [eye3[ax] for ax in range(3) if abs(float(n_v[ax])) < 0.5]
            face = _make_flat_vertex_face(
                anchor - 0.25 * axes[0] - 0.25 * axes[1],
                0.5 * axes[0],
                0.5 * axes[1],
                n_v,
                pid,
            )
            clusters.append(
                VertexCluster3D(
                    "smooth", (face,), anchor, "fichera_smooth_0.5", True
                )
            )
        elif m == 4 and len(uniq_n) == 2:
            by_pl: dict[int, list[Any]] = {}
            for q in qlist:
                by_pl.setdefault(q[4], []).append(q)
            items = list(by_pl.values())
            t_e = np.cross(items[0][0][3], items[1][0][3])
            t_e = t_e / float(np.linalg.norm(t_e))
            efaces = tuple(
                _make_flat_vertex_face(
                    anchor - 0.25 * t_e,
                    pr[0][1]
                    if abs(float(np.dot(pr[0][1], t_e))) < 1e-9
                    else pr[0][2],
                    0.5 * t_e,
                    pr[0][3],
                    pr[0][4],
                )
                for pr in items
            )
            clusters.append(
                VertexCluster3D(
                    "edge", efaces, anchor, "fichera_straight_edge_90", True
                )
            )
        elif m == 3:
            raw = tuple(
                _make_flat_vertex_face(c, e1, e2, n, pid)
                for c, e1, e2, n, pid in qlist
            )
            is_reent = pos_dots > 0 and neg_dots == 0
            if is_reent:
                reent_idx = len(clusters)
            clusters.append(
                VertexCluster3D(
                    "vertex",
                    _canonicalize_orthogonal_3face(raw),
                    anchor,
                    "fichera_reentrant_270"
                    if is_reent
                    else "fichera_convex_90_L0.25",
                    True,
                )
            )
        else:
            ax = int(np.argmax(np.abs(anchor)))
            ea, eb, ec = eye3[ax], eye3[(ax + 1) % 3], eye3[(ax + 2) % 3]
            pa = _plane_id((int(ea[0]), int(ea[1]), int(ea[2])), anchor)
            pb = _plane_id((int(eb[0]), int(eb[1]), int(eb[2])), anchor)
            pc = _plane_id((int(ec[0]), int(ec[1]), int(ec[2])), anchor)
            sfaces = (
                _make_flat_vertex_face(anchor, -0.25 * eb, -0.25 * ec, ea, pa),
                _make_flat_vertex_face(anchor, 0.25 * eb, -0.25 * ec, ea, pa),
                _make_flat_vertex_face(anchor, -0.25 * eb, 0.25 * ec, ea, pa),
                _make_flat_vertex_face(anchor, -0.25 * ea, 0.25 * ec, eb, pb),
                _make_flat_vertex_face(anchor, -0.25 * ea, 0.25 * eb, ec, pc),
            )
            clusters.append(
                VertexCluster3D(
                    "vertex", sfaces, anchor, "fichera_saddle_5face", True
                )
            )

    coarse_list: list[SmoothCoarsePatch3D] = []
    for ax in range(3):
        ea, eb, ec = eye3[ax], eye3[(ax + 1) % 3], eye3[(ax + 2) % 3]
        coarse_list.append(
            SmoothCoarsePatch3D(
                _make_flat_vertex_face((-0.5, -0.5, -0.5), eb, ec, -ea, ax).eval_fn,
                p_coarse_large,
                ax,
            )
        )
        coarse_list.append(
            SmoothCoarsePatch3D(
                _make_flat_vertex_face(
                    (0.0, 0.0, 0.0), 0.5 * eb, 0.5 * ec, ea, ax + 3
                ).eval_fn,
                p_coarse_small,
                ax + 3,
            )
        )
        for s1, s2 in ((-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)):
            orig_l = 0.5 * ea + s1 * eb + s2 * ec
            coarse_list.append(
                SmoothCoarsePatch3D(
                    _make_flat_vertex_face(
                        orig_l, 0.5 * eb, 0.5 * ec, ea, ax + 6
                    ).eval_fn,
                    p_coarse_small,
                    ax + 6,
                )
            )

    d_n = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        name="3d_fichera_corner",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_list),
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
        u_in = (
            1.0 - np.asarray(u, dtype=float)
            if flip_u
            else np.asarray(u, dtype=float)
        )
        ub, vb = np.broadcast_arrays(u_in, np.asarray(v, dtype=float))
        if patch_id < 3:
            s2 = 1.0 + ub * ub + vb * vb
            inv_s = 1.0 / np.sqrt(s2)
            c0, c1, c2 = inv_s, ub * inv_s, vb * inv_s
            cols = ([c0, c1, c2], [c2, c0, c1], [c1, c2, c0])[patch_id]
            pos = np.stack(cols, axis=-1)
            return pos, pos.copy(), inv_s / s2

        face_idx, sub = divmod(patch_id - 3, 3)
        if sub == 0:
            a_c, b_c = 0.5 * ub, 0.5 * vb
            jac = np.full_like(ub, 0.25)
        else:
            th = (0.25 * math.pi) * vb
            ct, st = np.cos(th), np.sin(th)
            p_a = (1.0 - ub) * 0.5 + ub * ct
            p_b = (1.0 - ub) * (0.5 * vb) + ub * st
            da_u, da_v = ct - 0.5, ub * (-0.25 * math.pi * st)
            db_u, db_v = st - 0.5 * vb, (1.0 - ub) * 0.5 + ub * (0.25 * math.pi * ct)
            a_c, b_c = (p_a, p_b) if sub == 1 else (p_b, p_a)
            jac = np.abs(da_u * db_v - da_v * db_u)
        z0 = np.zeros_like(a_c)
        stacks = ([a_c, b_c, z0], [z0, a_c, b_c], [b_c, z0, a_c])
        normals = ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
        pos = np.stack(stacks[face_idx], axis=-1)
        return (
            pos,
            np.broadcast_to(
                np.array(normals[face_idx], dtype=float), pos.shape
            ).copy(),
            jac,
        )

    return _eval


def make_recursive_ball_octant_domain(
    p_coarse: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the unit ball octant partitioned into 4 vertex clusters."""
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
    clusters: list[VertexCluster3D] = [
        VertexCluster3D(
            "vertex", c0_faces, np.zeros(3), "ball_octant_origin_flat", True
        )
    ]
    p_nrms = {
        0: np.array([0.0, 0.0, -1.0]),
        1: np.array([-1.0, 0.0, 0.0]),
        2: np.array([0.0, -1.0, 0.0]),
    }
    z0 = np.zeros(3)
    for anchor, (sid, spl), (f1, p1), (f2, p2) in (
        (np.array([1.0, 0.0, 0.0]), (0, -1), (4, 0), (11, 2)),
        (np.array([0.0, 1.0, 0.0]), (1, -1), (7, 1), (5, 0)),
        (np.array([0.0, 0.0, 1.0]), (2, -1), (10, 2), (8, 1)),
    ):
        faces = (
            VertexFace3D(_make_ball_octant_patch_eval(sid, False), spl),
            VertexFace3D(
                _make_ball_octant_patch_eval(f1, True),
                p1,
                plane_info=(z0, p_nrms[p1]),
            ),
            VertexFace3D(
                _make_ball_octant_patch_eval(f2, True),
                p2,
                plane_info=(z0, p_nrms[p2]),
            ),
        )
        clusters.append(
            VertexCluster3D(
                "vertex", faces, anchor, "ball_octant_curved_vertex", False
            )
        )
    coarse_patches = tuple(
        SmoothCoarsePatch3D(
            _make_ball_octant_patch_eval(pid, False),
            p_coarse,
            -1 if pid < 3 else (pid - 3) // 3,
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


def make_recursive_tetrahedron_domain(
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct a skewed 3D tetrahedron decomposed into 4 vertex clusters."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.25, 0.90, 0.0], [0.30, 0.25, 0.85]],
        dtype=float,
    )
    centroid = np.mean(verts, axis=0)
    vert_faces: list[list[VertexFace3D]] = [[] for _ in range(4)]
    coarse_patches: list[SmoothCoarsePatch3D] = []
    for f_id, (i0, i1, i2) in enumerate(
        ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
    ):
        a, b, c = verts[i0], verts[i1], verts[i2]
        nrm = np.cross(b - a, c - a)
        nrm = nrm / float(np.linalg.norm(nrm))
        if float(np.dot(nrm, a - centroid)) < 0.0:
            nrm = -nrm
        m_tri, e_ab, e_bc, e_ca = (
            (a + b + c) / 3.0,
            0.5 * (a + b),
            0.5 * (b + c),
            0.5 * (c + a),
        )
        for vi, qf in (
            (i0, _make_bilinear_flat_face(a, e_ab, m_tri, e_ca, nrm, f_id)),
            (i1, _make_bilinear_flat_face(b, e_bc, m_tri, e_ab, nrm, f_id)),
            (i2, _make_bilinear_flat_face(c, e_ca, m_tri, e_bc, nrm, f_id)),
        ):
            vert_faces[vi].append(qf)
            coarse_patches.append(SmoothCoarsePatch3D(qf.eval_fn, p_coarse, f_id))
    clusters = tuple(
        VertexCluster3D(
            "vertex",
            tuple(vert_faces[vi]),
            verts[vi].copy(),
            f"skew_tet_v{vi}",
            False,
        )
        for vi in range(4)
    )
    inward = (centroid - verts[0]) / float(np.linalg.norm(centroid - verts[0]))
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
    """Build a multi-patch 3D box ``[0, L]^3`` with sparse localized RCIP windows."""
    if n_edge_segs < 1:
        raise ValueError("n_edge_segs must be >= 1")
    side, h = 1.0 + 0.5 * n_edge_segs, 0.5
    clusters: list[VertexCluster3D] = []
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                v_pt = (ix * side, iy * side, iz * side)
                dx, dy, dz = (
                    (h if ix == 0 else -h),
                    (h if iy == 0 else -h),
                    (h if iz == 0 else -h),
                )
                nx, ny, nz = (
                    (-1 if ix == 0 else 1),
                    (-1 if iy == 0 else 1),
                    (-1 if iz == 0 else 1),
                )
                raw = (
                    _make_flat_vertex_face(
                        v_pt,
                        (dx, 0.0, 0.0),
                        (0.0, dy, 0.0),
                        (0, 0, nz),
                        _BOX_PLANE_MAP[(0, 0, nz)],
                    ),
                    _make_flat_vertex_face(
                        v_pt,
                        (0.0, dy, 0.0),
                        (0.0, 0.0, dz),
                        (nx, 0, 0),
                        _BOX_PLANE_MAP[(nx, 0, 0)],
                    ),
                    _make_flat_vertex_face(
                        v_pt,
                        (0.0, 0.0, dz),
                        (dx, 0.0, 0.0),
                        (0, ny, 0),
                        _BOX_PLANE_MAP[(0, ny, 0)],
                    ),
                )
                clusters.append(
                    VertexCluster3D(
                        "vertex",
                        _canonicalize_orthogonal_3face(raw),
                        np.array(v_pt),
                        "multipatch_box_vertex_90",
                        True,
                    )
                )

    basis = np.eye(3, dtype=float)
    for ax in range(3):
        ax1, ax2 = (ax + 1) % 3, (ax + 2) % 3
        t_v = basis[ax]
        for s1 in (0, 1):
            for s2 in (0, 1):
                in1 = (h if s1 == 0 else -h) * basis[ax1]
                in2 = (h if s2 == 0 else -h) * basis[ax2]
                n1 = (-1.0 if s1 == 0 else 1.0) * basis[ax1]
                n2 = (-1.0 if s2 == 0 else 1.0) * basis[ax2]
                pid1 = _BOX_PLANE_MAP[(int(n1[0]), int(n1[1]), int(n1[2]))]
                pid2 = _BOX_PLANE_MAP[(int(n2[0]), int(n2[1]), int(n2[2]))]
                for seg in range(n_edge_segs):
                    st = (
                        (h + seg * h) * t_v
                        + s1 * side * basis[ax1]
                        + s2 * side * basis[ax2]
                    )
                    clusters.append(
                        VertexCluster3D(
                            "edge",
                            (
                                _make_flat_vertex_face(st, in2, h * t_v, n1, pid1),
                                _make_flat_vertex_face(st, in1, h * t_v, n2, pid2),
                            ),
                            st + 0.5 * h * t_v,
                            "multipatch_box_edge_90",
                            True,
                        )
                    )

    coarse_patches: list[SmoothCoarsePatch3D] = []
    for ax in range(3):
        ax1, ax2 = (ax + 1) % 3, (ax + 2) % 3
        for sf in (0, 1):
            n_v = (-1.0 if sf == 0 else 1.0) * basis[ax]
            pid = _BOX_PLANE_MAP[(int(n_v[0]), int(n_v[1]), int(n_v[2]))]
            c_face = sf * side * basis[ax]
            for i1 in range(n_edge_segs):
                for i2 in range(n_edge_segs):
                    orig = (
                        c_face
                        + (h + i1 * h) * basis[ax1]
                        + (h + i2 * h) * basis[ax2]
                    )
                    ft = _make_flat_vertex_face(
                        orig, h * basis[ax1], h * basis[ax2], n_v, pid
                    )
                    clusters.append(
                        VertexCluster3D(
                            "smooth",
                            (ft,),
                            orig + 0.5 * h * (basis[ax1] + basis[ax2]),
                            "multipatch_box_smooth_0.5",
                            True,
                        )
                    )
                    coarse_patches.append(
                        SmoothCoarsePatch3D(ft.eval_fn, p_coarse, pid)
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
