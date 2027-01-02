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
    """Unified configuration for standard and hardened 3D vertex RCIP solves."""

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
    """Parametric quadrilateral face anchored at a 3D vertex ``(u, v) = (0, 0)``."""

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray],
    ]
    plane_id: int = -1
    flat_geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    plane_info: tuple[np.ndarray, np.ndarray] | None = None
    at_origin: Callable[[], VertexFace3D] | None = None
    bilinear_geom: np.ndarray | None = None

@dataclass(frozen=True)
class VertexCluster3D:
    """Collection of faces meeting at a 3D vertex, edge midpoint, or smooth patch."""

    kind: str
    faces: tuple[VertexFace3D, ...]
    anchor: np.ndarray
    congruence_key: str
    scale_invariant: bool = True

@dataclass(frozen=True)
class SmoothCoarsePatch3D:
    """Smooth coarse surface patch used for windowed smooth-patch reduction."""

    eval_fn: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray],
    ]
    p_coarse: int
    plane_id: int = -1

@dataclass(frozen=True)
class RecursiveVertexDomain3D:
    """Closed 3D piecewise-smooth domain decomposed into recursive clusters."""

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
    """3D piecewise-smooth domain with strip-width matching and distance data."""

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
    """Result summary for a true recursive shell-by-shell 3D vertex RCIP solve."""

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

def _pack_geom(p00, e1, e2, d12, nv) -> np.ndarray:
    g = np.ascontiguousarray(np.vstack([p00, e1, e2, d12, nv]), dtype=np.float64)
    g.setflags(write=False)
    return g

def _make_flat_vertex_face(origin, e1, e2, normal, plane_id: int) -> VertexFace3D:
    ov, e1v, e2v, nv = (np.array(x, float) for x in (origin, e1, e2, normal))
    nv = nv / float(np.linalg.norm(nv))
    jv = float(np.linalg.norm(np.cross(e1v, e2v)))

    def _ev(u, v):
        ub, vb = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        pos = ov + ub[..., None] * e1v + vb[..., None] * e2v
        return pos, np.broadcast_to(nv, pos.shape).copy(), np.full(ub.shape, jv)

    return VertexFace3D(
        _ev, plane_id, (ov, e1v, e2v, nv), (ov, nv),
        lambda: _make_flat_vertex_face(np.zeros(3), e1v, e2v, nv, plane_id),
        _pack_geom(ov, e1v, e2v, np.zeros(3), nv),
    )

def _make_bilinear_flat_face(
    v00, v10, v11, v01, normal, plane_id: int, *, detect_parallelogram: bool = False,
) -> VertexFace3D:
    p00, p10, p11, p01 = (np.asarray(x, float) for x in (v00, v10, v11, v01))
    nv = np.asarray(normal, float)
    nv = nv / float(np.linalg.norm(nv))
    e1, e2, d12 = p10 - p00, p01 - p00, p11 - p10 - p01 + p00
    is_p = detect_parallelogram and float(np.linalg.norm(d12)) < 1e-13

    def _ev(u, v):
        ub, vb = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
        pos = (
            p00 + ub[..., None] * e1 + vb[..., None] * e2
            + (ub * vb)[..., None] * d12
        )
        t1, t2 = e1 + vb[..., None] * d12, e2 + ub[..., None] * d12
        return (
            pos, np.broadcast_to(nv, pos.shape).copy(),
            np.linalg.norm(np.cross(t1, t2), axis=-1),
        )

    return VertexFace3D(
        _ev, plane_id, (p00, e1, e2, nv) if is_p else None, (p00, nv),
        lambda: _make_bilinear_flat_face(
            np.zeros(3), e1, p11 - p00, e2, nv, plane_id,
            detect_parallelogram=detect_parallelogram,
        ),
        _pack_geom(p00, e1, e2, d12, nv),
    )

def _make_flat_bilinear_face(p00, p10, p01, p11, normal, plane_id: int):
    return _make_bilinear_flat_face(
        p00, p10, p11, p01, normal, plane_id, detect_parallelogram=True,
    )

def _canonicalize_orthogonal_3face(faces: Sequence[VertexFace3D]):
    if len(faces) != 3 or any(f.flat_geom is None for f in faces):
        return tuple(faces)
    assert faces[0].flat_geom is not None
    ordered, cur_e2, rem = [faces[0]], faces[0].flat_geom[2], list(faces[1:])
    while rem:
        for idx, cand in enumerate(rem):
            assert cand.flat_geom is not None
            g = cand.flat_geom
            if float(np.linalg.norm(g[1] - cur_e2)) < 1e-12:
                ordered.append(cand)
                cur_e2 = g[2]
            elif float(np.linalg.norm(g[2] - cur_e2)) < 1e-12:
                ordered.append(
                    _make_flat_vertex_face(g[0], g[2], g[1], g[3], cand.plane_id),
                )
                cur_e2 = g[1]
            else:
                continue
            rem.pop(idx)
            break
        else:
            ordered.extend(rem)
            break
    return tuple(ordered)

_BOX_PLANE_MAP = {
    (0, 0, -1): 0, (0, 0, 1): 1, (-1, 0, 0): 2,
    (1, 0, 0): 3, (0, -1, 0): 4, (0, 1, 0): 5,
}

def _box_pid(nv) -> int:
    return _BOX_PLANE_MAP[(int(nv[0]), int(nv[1]), int(nv[2]))]

def _box_vertex_clusters(side: float, h: float, key: str) -> list[VertexCluster3D]:
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                o = tuple(0.0 if s < 0 else side for s in (sx, sy, sz))
                ex, ey, ez = (-h * sx, 0, 0), (0, -h * sy, 0), (0, 0, -h * sz)
                raw = tuple(
                    _make_flat_vertex_face(o, a, b, n, _box_pid(n))
                    for a, b, n in (
                        (ex, ey, (0, 0, sz)), (ey, ez, (sx, 0, 0)),
                        (ez, ex, (0, sy, 0)),
                    )
                )
                out.append(VertexCluster3D(
                    "vertex", _canonicalize_orthogonal_3face(raw),
                    np.array(o), key, True,
                ))
    return out

def make_recursive_cube_domain(
    p_coarse: int = 10, near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the 3D unit cube ``[0, 1]^3`` decomposed into 8 vertex clusters."""
    e3 = np.eye(3)
    cp = tuple(
        SmoothCoarsePatch3D(
            _make_flat_vertex_face(
                sf * e3[a], e3[(a + 1) % 3], e3[(a + 2) % 3],
                (2 * sf - 1) * e3[a], _box_pid((2 * sf - 1) * e3[a]),
            ).eval_fn,
            p_coarse, _box_pid((2 * sf - 1) * e3[a]),
        )
        for a in (2, 0, 1) for sf in (0, 1)
    )
    dn = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        "3d_cube_vertex",
        tuple(_box_vertex_clusters(1.0, 0.5, "cube_90_vertex_L0.5")),
        cp, np.array([0.35, 0.42, 0.58]), np.array([dn, dn, dn]), 0,
        np.array([-0.55, -0.45, -0.50]), 0.50,
    )

def make_recursive_fichera_domain(
    p_coarse_small: int = 8, p_coarse_large: int = 10,
    near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` recursively."""
    subs = [
        (i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1) if i + j + k < 3
    ]
    sub_set, pmap, e3 = set(subs), {}, np.eye(3)

    def _pid(nrm, pt):
        k = (int(nrm[0]), int(nrm[1]), int(nrm[2]), round(float(nrm @ pt), 4))
        return pmap.setdefault(k, len(pmap))

    by_v: dict[tuple[float, ...], list[Any]] = {}
    for ix, iy, iz in subs:
        base = np.array([-0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz])
        for ax in range(3):
            for sgn in (-1, 1):
                ni = tuple(sgn if a == ax else 0 for a in range(3))
                if (ix + ni[0], iy + ni[1], iz + ni[2]) in sub_set:
                    continue
                ov = base + (0.5 * e3[ax] if sgn > 0 else 0.0)
                v1, v2 = 0.5 * e3[(ax + 1) % 3], 0.5 * e3[(ax + 2) % 3]
                nv, pid = sgn * e3[ax], _pid(ni, ov)
                for s1 in (0, 1):
                    for s2 in (0, 1):
                        cp = ov + s1 * v1 + s2 * v2
                        vk = tuple(round(float(x), 4) for x in cp)
                        by_v.setdefault(vk, []).append(
                            (cp, (0.5 - s1) * v1, (0.5 - s2) * v2, nv, pid),
                        )
    clusters, ridx = [], 0
    for vk, ql in sorted(by_v.items()):
        anc, m = np.array(vk, float), len(ql)
        un = {tuple(q[3].tolist()) for q in ql}
        if len(un) == 1:
            nv, pid = ql[0][3], ql[0][4]
            ax = [e3[i] for i in range(3) if abs(float(nv[i])) < 0.5]
            f_sm = _make_flat_vertex_face(
                anc - 0.25 * (ax[0] + ax[1]), 0.5 * ax[0], 0.5 * ax[1], nv, pid,
            )
            clusters.append(
                VertexCluster3D("smooth", (f_sm,), anc, "fichera_smooth_0.5"),
            )
        elif m == 4 and len(un) == 2:
            bpl: dict[int, list[Any]] = {}
            for q in ql:
                bpl.setdefault(q[4], []).append(q)
            it = list(bpl.values())
            te = np.cross(it[0][0][3], it[1][0][3])
            te = te / float(np.linalg.norm(te))
            ef = tuple(
                _make_flat_vertex_face(
                    anc - 0.25 * te,
                    p[0][1] if abs(float(p[0][1] @ te)) < 1e-9 else p[0][2],
                    0.5 * te, p[0][3], p[0][4],
                )
                for p in it
            )
            clusters.append(
                VertexCluster3D("edge", ef, anc, "fichera_straight_edge_90"),
            )
        elif m == 3:
            raw = tuple(_make_flat_vertex_face(*q) for q in ql)
            dots = [float((a[1] + a[2]) @ b[3]) for a in ql for b in ql]
            is_r = any(d > 1e-9 for d in dots) and not any(d < -1e-9 for d in dots)
            if is_r:
                ridx = len(clusters)
            key = "fichera_reentrant_270" if is_r else "fichera_convex_90_L0.25"
            clusters.append(
                VertexCluster3D(
                    "vertex", _canonicalize_orthogonal_3face(raw), anc, key,
                ),
            )
        else:
            ax = int(np.argmax(np.abs(anc)))
            ea, eb, ec = e3[ax], e3[(ax + 1) % 3], e3[(ax + 2) % 3]
            pa, pb, pc = (_pid(v, anc) for v in (ea, eb, ec))
            sf = (
                _make_flat_vertex_face(anc, -0.25 * eb, -0.25 * ec, ea, pa),
                _make_flat_vertex_face(anc, 0.25 * eb, -0.25 * ec, ea, pa),
                _make_flat_vertex_face(anc, -0.25 * eb, 0.25 * ec, ea, pa),
                _make_flat_vertex_face(anc, -0.25 * ea, 0.25 * ec, eb, pb),
                _make_flat_vertex_face(anc, -0.25 * ea, 0.25 * eb, ec, pc),
            )
            clusters.append(
                VertexCluster3D("vertex", sf, anc, "fichera_saddle_5face"),
            )
    clist = []
    for ax in range(3):
        ea, eb, ec = e3[ax], e3[(ax + 1) % 3], e3[(ax + 2) % 3]
        clist.extend((
            SmoothCoarsePatch3D(
                _make_flat_vertex_face((-0.5, -0.5, -0.5), eb, ec, -ea, ax).eval_fn,
                p_coarse_large, ax,
            ),
            SmoothCoarsePatch3D(
                _make_flat_vertex_face(
                    (0, 0, 0), 0.5 * eb, 0.5 * ec, ea, ax + 3,
                ).eval_fn,
                p_coarse_small, ax + 3,
            ),
        ))
        for s1, s2 in ((-0.5, -0.5), (0.0, -0.5), (-0.5, 0.0)):
            clist.append(SmoothCoarsePatch3D(
                _make_flat_vertex_face(
                    0.5 * ea + s1 * eb + s2 * ec, 0.5 * eb, 0.5 * ec, ea, ax + 6,
                ).eval_fn,
                p_coarse_small, ax + 6,
            ))
    dn = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        "3d_fichera_corner", tuple(clusters), tuple(clist),
        np.array([-0.22, -0.18, 0.15]), np.array([-dn, -dn, -dn]),
        ridx, np.array([0.65, 0.70, 0.75]), 0.45, (0.0, 0.04, 0.20, 0.55, 1.0),
    )

def _make_ball_octant_patch_eval(patch_id: int, flip_u: bool = False):
    def _ev(u, v):
        ui = 1.0 - np.asarray(u, float) if flip_u else np.asarray(u, float)
        ub, vb = np.broadcast_arrays(ui, np.asarray(v, float))
        if patch_id < 3:
            s2 = 1.0 + ub * ub + vb * vb
            isv = 1.0 / np.sqrt(s2)
            c0, c1, c2 = isv, ub * isv, vb * isv
            pos = np.stack(
                ([c0, c1, c2], [c2, c0, c1], [c1, c2, c0])[patch_id], -1,
            )
            return pos, pos.copy(), isv / s2
        fi, sub = divmod(patch_id - 3, 3)
        if sub == 0:
            ac, bc, jac = 0.5 * ub, 0.5 * vb, np.full_like(ub, 0.25)
        else:
            th = (0.25 * math.pi) * vb
            ct, st = np.cos(th), np.sin(th)
            pa, pb = (1 - ub) * 0.5 + ub * ct, (1 - ub) * (0.5 * vb) + ub * st
            dau, dav = ct - 0.5, ub * (-0.25 * math.pi * st)
            dbu, dbv = st - 0.5 * vb, (1 - ub) * 0.5 + ub * (0.25 * math.pi * ct)
            ac, bc = (pa, pb) if sub == 1 else (pb, pa)
            jac = np.abs(dau * dbv - dav * dbu)
        z0 = np.zeros_like(ac)
        pos = np.stack(([ac, bc, z0], [z0, ac, bc], [bc, z0, ac])[fi], -1)
        nrm = np.array(([0, 0, -1], [-1, 0, 0], [0, -1, 0])[fi], float)
        return pos, np.broadcast_to(nrm, pos.shape).copy(), jac

    return _ev

def make_recursive_ball_octant_domain(
    p_coarse: int = 10, near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct the unit ball octant partitioned into 4 vertex clusters."""
    c0 = _canonicalize_orthogonal_3face((
        _make_flat_vertex_face((0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, -1), 0),
        _make_flat_vertex_face((0, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (-1, 0, 0), 1),
        _make_flat_vertex_face((0, 0, 0), (0, 0, 0.5), (0.5, 0, 0), (0, -1, 0), 2),
    ))
    z0, e3 = np.zeros(3), np.eye(3)
    pn = {0: -e3[2], 1: -e3[0], 2: -e3[1]}
    clusters = [
        VertexCluster3D("vertex", c0, z0.copy(), "ball_octant_origin_flat"),
        *(
            VertexCluster3D(
                "vertex",
                (
                    VertexFace3D(_make_ball_octant_patch_eval(sid, False), -1),
                    VertexFace3D(
                        _make_ball_octant_patch_eval(f1, True), p1,
                        plane_info=(z0, pn[p1]),
                    ),
                    VertexFace3D(
                        _make_ball_octant_patch_eval(f2, True), p2,
                        plane_info=(z0, pn[p2]),
                    ),
                ),
                e3[sid].copy(), "ball_octant_curved_vertex", False,
            )
            for sid, (f1, p1), (f2, p2) in (
                (0, (4, 0), (11, 2)), (1, (7, 1), (5, 0)), (2, (10, 2), (8, 1)),
            )
        ),
    ]
    cp = tuple(
        SmoothCoarsePatch3D(
            _make_ball_octant_patch_eval(i, False), p_coarse,
            -1 if i < 3 else (i - 3) // 3,
        )
        for i in range(12)
    )
    dn = float(near_vertex_distance) / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        "3d_ball_octant", tuple(clusters), cp, np.array([0.32, 0.28, 0.36]),
        np.array([dn, dn, dn]), 0, np.array([-0.55, -0.45, -0.50]), 0.45,
    )

def make_recursive_tetrahedron_domain(
    p_coarse: int = 8, near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Construct a skewed 3D tetrahedron decomposed into 4 vertex clusters."""
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0.25, 0.90, 0], [0.30, 0.25, 0.85]], float,
    )
    ctr, vf, cp = np.mean(verts, axis=0), [[] for _ in range(4)], []
    for fid, (i0, i1, i2) in enumerate(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))):
        a, b, c = verts[i0], verts[i1], verts[i2]
        n0 = np.cross(b - a, c - a)
        sgn = -1.0 if float(n0 @ (a - ctr)) < 0 else 1.0
        nrm = sgn * n0 / float(np.linalg.norm(n0))
        mt = (a + b + c) / 3
        eab, ebc, eca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        for vi, qf in (
            (i0, _make_bilinear_flat_face(a, eab, mt, eca, nrm, fid)),
            (i1, _make_bilinear_flat_face(b, ebc, mt, eab, nrm, fid)),
            (i2, _make_bilinear_flat_face(c, eca, mt, ebc, nrm, fid)),
        ):
            vf[vi].append(qf)
            cp.append(SmoothCoarsePatch3D(qf.eval_fn, p_coarse, fid))
    clusters = tuple(
        VertexCluster3D(
            "vertex", tuple(vf[i]), verts[i].copy(), f"skew_tet_v{i}", False,
        )
        for i in range(4)
    )
    inw = (ctr - verts[0]) / float(np.linalg.norm(ctr - verts[0]))
    return RecursiveVertexDomain3D(
        "3d_skewed_tetrahedron", clusters, tuple(cp), ctr.copy(),
        verts[0] + float(near_vertex_distance) * inw, 0,
        np.array([-0.45, -0.40, -0.35]), 0.45,
    )

def make_recursive_multipatch_box_domain(
    n_edge_segs: int = 2, p_coarse: int = 6, near_vertex_distance: float = 1e-5,
) -> RecursiveVertexDomain3D:
    """Build a multi-patch 3D box ``[0, L]^3`` with sparse localized RCIP windows."""
    if n_edge_segs < 1:
        raise ValueError("n_edge_segs must be >= 1")
    side, h, e3 = 1.0 + 0.5 * n_edge_segs, 0.5, np.eye(3)
    clusters = _box_vertex_clusters(side, h, "multipatch_box_vertex_90")
    cp = []
    for ax in range(3):
        a1, a2, tv = (ax + 1) % 3, (ax + 2) % 3, e3[ax]
        for s1 in (0, 1):
            for s2 in (0, 1):
                in1 = (h if s1 == 0 else -h) * e3[a1]
                in2 = (h if s2 == 0 else -h) * e3[a2]
                n1, n2 = (2 * s1 - 1) * e3[a1], (2 * s2 - 1) * e3[a2]
                p1, p2 = _box_pid(n1), _box_pid(n2)
                for seg in range(n_edge_segs):
                    st = (
                        (h + seg * h) * tv + s1 * side * e3[a1] + s2 * side * e3[a2]
                    )
                    ef = (
                        _make_flat_vertex_face(st, in2, h * tv, n1, p1),
                        _make_flat_vertex_face(st, in1, h * tv, n2, p2),
                    )
                    clusters.append(VertexCluster3D(
                        "edge", ef, st + 0.5 * h * tv, "multipatch_box_edge_90",
                    ))
            nv = (2 * s1 - 1) * e3[ax]
            pid = _box_pid(nv)
            for i1 in range(n_edge_segs):
                for i2 in range(n_edge_segs):
                    o = (
                        s1 * side * e3[ax]
                        + h * ((1 + i1) * e3[a1] + (1 + i2) * e3[a2])
                    )
                    ft = _make_flat_vertex_face(o, h * e3[a1], h * e3[a2], nv, pid)
                    clusters.append(VertexCluster3D(
                        "smooth", (ft,), o + 0.5 * h * (e3[a1] + e3[a2]),
                        "multipatch_box_smooth_0.5",
                    ))
                    cp.append(SmoothCoarsePatch3D(ft.eval_fn, p_coarse, pid))
    dn = near_vertex_distance / math.sqrt(3.0)
    return RecursiveVertexDomain3D(
        f"3d_multipatch_box_{n_edge_segs}seg", tuple(clusters), tuple(cp),
        np.array([0.42 * side, 0.48 * side, 0.53 * side]), np.array([dn, dn, dn]),
        0, np.array([-0.65, -0.55, -0.60]), 0.45, (0.0, 0.125, 0.5, 1.0),
    )
