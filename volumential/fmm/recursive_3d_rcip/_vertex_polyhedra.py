# SPDX-License-Identifier: MIT
"""Hardened polyhedral builders, domain wrappers, multi-source & target samplers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    HardenedVertexDomain3D,
    RecursiveVertexDomain3D,
    SmoothCoarsePatch3D,
    VertexCluster3D,
    VertexFace3D,
    _make_flat_bilinear_face,
    _make_flat_vertex_face,
    make_recursive_ball_octant_domain,
    make_recursive_cube_domain,
    make_recursive_fichera_domain,
    make_recursive_multipatch_box_domain,
)


def compute_midpoint_matched_edge_cuts(
    width_a: float,
    width_b: float,
    base_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0),
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute matched across-edge cuts across incident faces of a skewed edge."""
    if width_a <= 0.0 or width_b <= 0.0:
        raise ValueError("Incident face strip widths must be positive")
    if len(base_cuts) < 2 or base_cuts[0] != 0.0 or base_cuts[-1] != 1.0:
        raise ValueError("base_cuts must start at 0.0 and end at 1.0")
    ratio = min(width_a, width_b) / max(width_a, width_b)
    narrow = tuple(float(c) for c in base_cuts)
    if ratio >= 0.92:
        return narrow, narrow
    wide = [0.0, *(float(ratio * c) for c in base_cuts[1:])]
    cur = wide[-1]
    while cur < 0.72:
        nxt = min(1.0, max(cur * 2.0, cur + 0.18))
        if nxt < 0.90:
            wide.append(float(nxt))
        cur = nxt
    wide.append(1.0) if wide[-1] < 1.0 - 1e-12 else wide.__setitem__(-1, 1.0)
    wide_t = tuple(wide)
    return (narrow, wide_t) if width_a <= width_b else (wide_t, narrow)


def _convex_polyhedron_signed_distance(
    pts: np.ndarray, planes: Sequence[tuple[np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Compute exact signed distance to a convex polyhedron (negative inside)."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    sd = np.stack([(p - fp[None, :]) @ fn for fp, fn in planes], axis=-1)
    max_sd = np.max(sd, axis=-1)
    out = np.linalg.norm(np.maximum(sd, 0.0), axis=-1)
    return np.where(max_sd <= 0.0, max_sd, np.maximum(max_sd, out))


def _polyhedron_exact_distance_to_faces(
    pts: np.ndarray,
    triangles: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute exact unsigned Euclidean distance from points to triangular faces."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    best_d2 = np.full(len(p), np.inf, dtype=float)
    for a, b, c in triangles:
        ab, ac, ap = b - a, c - a, p - a[None, :]
        d1, d2 = ap @ ab, ap @ ac
        g11, g12, g22 = float(ab @ ab), float(ab @ ac), float(ac @ ac)
        det = max(g11 * g22 - g12 * g12, 1e-30)
        u, v = (g22 * d1 - g12 * d2) / det, (-g12 * d1 + g11 * d2) / det
        inside = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        cand = a[None, :] + u[:, None] * ab[None, :] + v[:, None] * ac[None, :]
        d2_tri = np.where(inside, np.sum((p - cand) ** 2, axis=-1), np.inf)
        for s0, s1 in ((a, b), (b, c), (c, a)):
            seg = s1 - s0
            t = np.clip(
                ((p - s0[None, :]) @ seg) / max(float(seg @ seg), 1e-30), 0.0, 1.0
            )
            d2_tri = np.minimum(
                d2_tri,
                np.sum(
                    (p - (s0[None, :] + t[:, None] * seg[None, :])) ** 2, axis=-1
                ),
            )
        best_d2 = np.minimum(best_d2, d2_tri)
    return np.sqrt(best_d2)


def _polyhedron_signed_distance_fn(
    face_planes: Sequence[tuple[np.ndarray, np.ndarray]],
    triangles: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Callable[[np.ndarray], np.ndarray]:
    """Build exact signed-distance callable for a triangulated convex polyhedron."""

    def _signed_dist(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        sd_pl = np.max(
            np.stack([(p - fp[None, :]) @ fn for fp, fn in face_planes], axis=-1),
            axis=-1,
        )
        u_d = _polyhedron_exact_distance_to_faces(p, triangles)
        return np.where(sd_pl <= 0.0, -u_d, u_d)

    return _signed_dist


def _box_signed_distance(
    pts: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """Exact signed distance to axis-aligned box ``[lo, hi]`` (negative inside)."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    d_ax = np.maximum(lo[None, :] - p, p - hi[None, :])
    return np.linalg.norm(np.maximum(d_ax, 0.0), axis=-1) + np.minimum(
        np.max(d_ax, axis=-1), 0.0
    )


def _orient_polyhedron_faces(
    v_arr: np.ndarray,
    face_lists: Sequence[Sequence[int]],
    centroid: np.ndarray,
    name: str,
) -> tuple[
    list[tuple[int, ...]],
    dict[int, np.ndarray],
    list[tuple[np.ndarray, np.ndarray]],
    list[tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    """Orient polygonal faces outward and triangulate them for exact distance."""
    cycles, normals, planes, tris = [], {}, [], []
    for pid, cyc_raw in enumerate(face_lists):
        cyc = tuple(int(i) for i in cyc_raw)
        if len(cyc) < 3:
            raise ValueError(f"Face {pid} must have >= 3 vertices, got {len(cyc)}")
        p0, p1, p2 = v_arr[cyc[0]], v_arr[cyc[1]], v_arr[cyc[2]]
        n_v = np.cross(p1 - p0, p2 - p0)
        n_norm = float(np.linalg.norm(n_v))
        if n_norm < 1e-14:
            raise ValueError(f"Degenerate face {pid} in {name}")
        n_v = n_v / n_norm
        if float(np.dot(n_v, centroid - p0)) > 0.0:
            n_v, cyc = -n_v, tuple(reversed(cyc))
        cycles.append(cyc)
        normals[pid] = n_v
        planes.append((v_arr[cyc[0]].copy(), n_v.copy()))
        tris.extend(
            (v_arr[cyc[0]].copy(), v_arr[cyc[k]].copy(), v_arr[cyc[k + 1]].copy())
            for k in range(1, len(cyc) - 1)
        )
    return cycles, normals, planes, tris


def _edge_stats(
    edge_widths: dict[tuple[int, int], list[tuple[float, int]]],
    face_normals: dict[int, np.ndarray],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute per-edge dihedral angles (deg) and strip-width ratios."""
    dihs, ratios = {}, {}
    for ek, ((w0, p0), (w1, p1)) in sorted(edge_widths.items()):
        key = f"{ek[0]}-{ek[1]}"
        dihs[key] = math.degrees(
            math.acos(
                float(
                    np.clip(-np.dot(face_normals[p0], face_normals[p1]), -1.0, 1.0)
                )
            )
        )
        ratios[key] = max(w0, w1) / min(w0, w1)
    return dihs, ratios


def _pack_polyhedron_domain(
    name: str,
    v_arr: np.ndarray,
    centroid: np.ndarray,
    clusters: list[VertexCluster3D],
    smooth_faces: Sequence[tuple[VertexFace3D, np.ndarray]],
    smooth_key_prefix: str,
    p_coarse: int,
    h_patch: float,
    near_vertex_distance: float,
    base_cuts: tuple[float, ...],
    exterior_source: np.ndarray,
    edge_segments: Sequence[tuple[np.ndarray, np.ndarray]],
    face_planes: Sequence[tuple[np.ndarray, np.ndarray]],
    triangles: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    meta: dict[str, Any],
    *,
    cluster_cuts: list[Any] | None = None,
    kite_specs: list[Any] | None = None,
) -> HardenedVertexDomain3D:
    """Append smooth clusters and pack a :class:`HardenedVertexDomain3D`."""
    coarse_patches: list[SmoothCoarsePatch3D] = []
    for si, (sf, anc) in enumerate(smooth_faces):
        clusters.append(
            VertexCluster3D("smooth", (sf,), anc, f"{smooth_key_prefix}_{si}", True)
        )
        if cluster_cuts is not None:
            cluster_cuts.append(None)
        if kite_specs is not None:
            kite_specs.append(None)
        coarse_patches.append(SmoothCoarsePatch3D(sf.eval_fn, p_coarse, sf.plane_id))
    inward = (centroid - v_arr[0]) / float(np.linalg.norm(centroid - v_arr[0]))
    dom = RecursiveVertexDomain3D(
        name=name,
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches),
        interior_target=centroid.copy(),
        near_vertex_target=v_arr[0] + float(near_vertex_distance) * inward,
        near_vertex_cluster_idx=0,
        exterior_source=exterior_source,
        window_rho=1.5 * h_patch,
        edge_cuts=base_cuts,
    )
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=None if cluster_cuts is None else tuple(cluster_cuts),
        h_patch=h_patch,
        signed_distance_fn=_polyhedron_signed_distance_fn(face_planes, triangles),
        anchor_vertices=v_arr.copy(),
        edge_segments=tuple(edge_segments),
        face_planes=tuple(face_planes),
        metadata=meta,
        kite_cluster_specs=None if kite_specs is None else tuple(kite_specs),
    )


def _decompose_triangle_two_stage(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    n_out: np.ndarray,
    plane_id: int,
    alpha: float = 0.25,
) -> tuple[
    list[tuple[int, VertexFace3D, float, float]],
    list[tuple[tuple[int, int], VertexFace3D, float]],
    list[VertexFace3D],
]:
    """Partition triangle ``(v0, v1, v2)`` into parallelograms, traps, and core."""
    verts = (v0, v1, v2)
    area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
    vert_quads, edge_quads = [], []
    for li in range(3):
        j1, j2 = (li + 1) % 3, (li + 2) % 3
        va_p, vb_p, vc_p = verts[li], verts[j1], verts[j2]
        d1, d2 = vb_p - va_p, vc_p - va_p
        w_v = alpha * (2.0 * area / float(np.linalg.norm(d1)))
        w_u = alpha * (2.0 * area / float(np.linalg.norm(d2)))
        vert_quads.append(
            (
                li,
                _make_flat_vertex_face(
                    va_p, alpha * d1, alpha * d2, n_out, plane_id
                ),
                w_u,
                w_v,
            )
        )
        p00 = (1.0 - alpha) * va_p + alpha * vb_p
        p01 = alpha * va_p + (1.0 - alpha) * vb_p
        p10 = (1.0 - 2.0 * alpha) * va_p + alpha * vb_p + alpha * vc_p
        p11 = alpha * va_p + (1.0 - 2.0 * alpha) * vb_p + alpha * vc_p
        edge_quads.append(
            (
                (li, j1),
                _make_flat_bilinear_face(p00, p10, p01, p11, n_out, plane_id),
                w_v,
            )
        )
    ts = [
        (1.0 - 2.0 * alpha) * verts[k]
        + alpha * verts[(k + 1) % 3]
        + alpha * verts[(k + 2) % 3]
        for k in range(3)
    ]
    ctr = sum(ts) / 3.0
    mids = [0.5 * (ts[k] + ts[(k + 1) % 3]) for k in range(3)]
    smooth_quads = [
        _make_flat_bilinear_face(
            ts[k], mids[k], mids[(k - 1) % 3], ctr, n_out, plane_id
        )
        for k in range(3)
    ]
    return vert_quads, edge_quads, smooth_quads


def _graded_edge_breaks(
    seg_len: float, r_start: float, r_end: float, seg_cap: float
) -> np.ndarray:
    """Build along-edge breakpoints in ``[0, 1]`` graded smoothly at vertex seams."""
    if seg_len <= 1e-15:
        return np.array([0.0, 1.0], dtype=float)
    left, right = [0.0], [seg_len]
    s_lo = min(0.55 * r_start, 0.25 * seg_len)
    s_hi = min(0.55 * r_end, 0.25 * seg_len)
    if s_lo < 0.70 * seg_cap and s_lo + s_hi < 0.85 * seg_len:
        left.append(s_lo)
    if s_hi < 0.70 * seg_cap and left[-1] + s_hi < 0.92 * seg_len:
        right.append(seg_len - s_hi)
    right.reverse()
    gap = right[0] - left[-1]
    n_mid = max(1, math.ceil(gap / max(seg_cap, 1e-12))) + 1
    mid_pts = (
        list(np.linspace(left[-1], right[0], n_mid))[1:-1] if gap > 1e-12 else []
    )
    pts = np.asarray(left + mid_pts + right, dtype=float) / seg_len
    pts[0], pts[-1] = 0.0, 1.0
    return pts


def build_orthogonal_kite_polyhedron_domain(
    name: str,
    verts: np.ndarray,
    face_vertex_lists: Sequence[Sequence[int]],
    *,
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
    base_cuts: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    exterior_source: np.ndarray | None = None,
    edge_max_seg_len: float | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> HardenedVertexDomain3D:
    """Partition a convex 3D polyhedron into scale-invariant orthogonal kites."""
    v_arr = np.asarray(verts, dtype=float)
    n_verts, centroid = len(v_arr), np.mean(v_arr, axis=0)
    face_cycles, face_normals, face_planes, triangles = _orient_polyhedron_faces(
        v_arr, face_vertex_lists, centroid, name
    )
    face_inradius, face_angles, edge_set = {}, {}, set()
    for pid, cyc in enumerate(face_cycles):
        m, f_ctr, min_d = len(cyc), np.mean(v_arr[list(cyc)], axis=0), math.inf
        for loc in range(m):
            ga, gb, gp = cyc[loc], cyc[(loc + 1) % m], cyc[(loc - 1) % m]
            edge_set.add((min(ga, gb), max(ga, gb)))
            en, ep = v_arr[gb] - v_arr[ga], v_arr[gp] - v_arr[ga]
            ln, lp = float(np.linalg.norm(en)), float(np.linalg.norm(ep))
            face_angles[(pid, ga)] = math.acos(
                float(np.clip(np.dot(en, ep) / (ln * lp), -1.0, 1.0))
            )
            t_hat, rel_c = en / ln, f_ctr - v_arr[ga]
            min_d = min(
                min_d,
                float(np.linalg.norm(rel_c - float(np.dot(rel_c, t_hat)) * t_hat)),
            )
        face_inradius[pid] = min_d

    r_vert = np.full(n_verts, math.inf, dtype=float)
    for ea, eb in edge_set:
        elen = float(np.linalg.norm(v_arr[eb] - v_arr[ea]))
        r_vert[ea] = min(r_vert[ea], 0.28 * elen)
        r_vert[eb] = min(r_vert[eb], 0.28 * elen)
    for pid, cyc in enumerate(face_cycles):
        for gv in cyc:
            r_vert[gv] = min(
                r_vert[gv],
                0.55
                * face_inradius[pid]
                / max(math.tan(0.5 * face_angles[(pid, gv)]), 1e-6),
            )

    edge_segments = [
        (v_arr[ea].copy(), v_arr[eb].copy()) for ea, eb in sorted(edge_set)
    ]
    h_patch = float(
        0.25 * np.mean([float(np.linalg.norm(a - b)) for a, b in edge_segments])
    )
    seg_cap = 0.95 * h_patch if edge_max_seg_len is None else float(edge_max_seg_len)

    vert_fd: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_verts)}
    edge_fd: dict[tuple[int, int], list[dict[str, Any]]] = {}
    smooth_faces: list[tuple[VertexFace3D, np.ndarray]] = []
    edge_widths: dict[tuple[int, int], list[tuple[float, int]]] = {}

    for pid, cyc in enumerate(face_cycles):
        m, n_out = len(cyc), face_normals[pid]
        f_ctr = np.mean(v_arr[list(cyc)], axis=0)
        c_pts, h_kites, a_pts, m_inward = {}, {}, {}, {}
        for loc in range(m):
            gv, gn, gp = cyc[loc], cyc[(loc + 1) % m], cyc[(loc - 1) % m]
            t1 = (v_arr[gn] - v_arr[gv]) / float(
                np.linalg.norm(v_arr[gn] - v_arr[gv])
            )
            t2 = (v_arr[gp] - v_arr[gv]) / float(
                np.linalg.norm(v_arr[gp] - v_arr[gv])
            )
            m1, m2 = np.cross(n_out, t1), np.cross(n_out, t2)
            if float(np.dot(m1, f_ctr - v_arr[gv])) < 0.0:
                m1 = -m1
            if float(np.dot(m2, f_ctr - v_arr[gv])) < 0.0:
                m2 = -m2
            rv = float(r_vert[gv])
            h_k = rv * math.tan(0.5 * face_angles[(pid, gv)])
            a1, a2 = v_arr[gv] + rv * t1, v_arr[gv] + rv * t2
            c_pt = a1 + h_k * m1
            c_pts[loc], h_kites[loc] = c_pt, h_k
            a_pts[(loc, (loc + 1) % m)], a_pts[(loc, (loc - 1) % m)] = a1, a2
            m_inward[(loc, (loc + 1) % m)], m_inward[(loc, (loc - 1) % m)] = m1, m2
            vert_fd[gv].append(
                {
                    "pid": pid,
                    "n_out": n_out.copy(),
                    "v_pt": v_arr[gv].copy(),
                    "r_v": rv,
                    "h_k": h_k,
                    "e1": (min(gv, gn), max(gv, gn)),
                    "t1": t1.copy(),
                    "m1": m1.copy(),
                    "e2": (min(gv, gp), max(gv, gp)),
                    "t2": t2.copy(),
                    "m2": m2.copy(),
                    "c_pt": c_pt.copy(),
                }
            )
        for loc_a in range(m):
            loc_b = (loc_a + 1) % m
            ga, gb = cyc[loc_a], cyc[loc_b]
            ek = (min(ga, gb), max(ga, gb))
            la_c, lb_c = (loc_a, loc_b) if ga < gb else (loc_b, loc_a)
            pa, pb, m_in = (
                a_pts[(la_c, lb_c)],
                a_pts[(lb_c, la_c)],
                m_inward[(la_c, lb_c)],
            )
            w_rect = 0.70 * min(h_kites[la_c], h_kites[lb_c])
            qa_t, qb_t = pa + w_rect * m_in, pb + w_rect * m_in
            edge_fd.setdefault(ek, []).append(
                {
                    "pid": pid,
                    "n_out": n_out.copy(),
                    "pa": pa.copy(),
                    "pb": pb.copy(),
                    "m_in": m_in.copy(),
                    "w_rect": w_rect,
                }
            )
            edge_widths.setdefault(ek, []).append((w_rect, pid))
            n_br = max(
                1,
                math.ceil(
                    float(np.linalg.norm(pb - pa)) / max(1.15 * seg_cap, 1e-12)
                ),
            )
            for va_b, vb_b in pairwise(np.linspace(0.0, 1.0, n_br + 1)):
                q00 = (1.0 - va_b) * qa_t + va_b * qb_t
                q01 = (1.0 - vb_b) * qa_t + vb_b * qb_t
                q10 = (1.0 - va_b) * c_pts[la_c] + va_b * c_pts[lb_c]
                q11 = (1.0 - vb_b) * c_pts[la_c] + vb_b * c_pts[lb_c]
                smooth_faces.append(
                    (
                        _make_flat_bilinear_face(q00, q10, q01, q11, n_out, pid),
                        0.25 * (q00 + q10 + q01 + q11),
                    )
                )
        c_list = [c_pts[loc] for loc in range(m)]
        ctr_c = np.mean(np.vstack(c_list), axis=0)
        mids = [0.5 * (c_list[loc] + c_list[(loc + 1) % m]) for loc in range(m)]
        for loc in range(m):
            p00, p10, p01, p11 = c_list[loc], mids[loc], mids[(loc - 1) % m], ctr_c
            f_raw = _make_flat_bilinear_face(p00, p10, p01, p11, n_out, pid)
            max_side = max(
                float(np.linalg.norm(a - b))
                for a, b in ((p10, p00), (p11, p01), (p01, p00), (p11, p10))
            )
            if max_side > 0.90 * h_patch:
                s_pts = np.linspace(
                    0.0, 1.0, (3 if max_side > 1.80 * h_patch else 2) + 1
                )
                for u0, u1 in pairwise(s_pts):
                    for v0, v1 in pairwise(s_pts):
                        b4 = f_raw.eval_fn(
                            np.array([u0, u1, u0, u1]), np.array([v0, v0, v1, v1])
                        )[0]
                        smooth_faces.append(
                            (
                                _make_flat_bilinear_face(
                                    b4[0], b4[1], b4[2], b4[3], n_out, pid
                                ),
                                np.mean(b4, axis=0),
                            )
                        )
            else:
                smooth_faces.append((f_raw, 0.25 * (p00 + p10 + p01 + p11)))

    edge_dih, edge_rat = _edge_stats(edge_widths, face_normals)
    clusters: list[VertexCluster3D] = []
    kite_specs: list[Any] = []
    for vi in range(n_verts):
        fds = vert_fd[vi]
        kfaces = tuple(
            _make_flat_bilinear_face(
                fd["v_pt"],
                fd["v_pt"] + fd["r_v"] * fd["t1"],
                fd["v_pt"] + fd["r_v"] * fd["t2"],
                fd["c_pt"],
                fd["n_out"],
                fd["pid"],
            )
            for fd in fds
        )
        clusters.append(
            VertexCluster3D(
                "vertex", kfaces, v_arr[vi].copy(), f"{name}_kite_v{vi}", True
            )
        )
        kite_specs.append({"kind": "kite_vertex", "fdatas": tuple(fds)})

    for ek, (ed0, ed1) in sorted(edge_fd.items()):
        pa, pb = ed0["pa"], ed0["pb"]
        v_br = _graded_edge_breaks(
            float(np.linalg.norm(pb - pa)),
            float(r_vert[ek[0]]),
            float(r_vert[ek[1]]),
            seg_cap,
        )
        for va_b, vb_b in pairwise(v_br):
            pa_s = (1.0 - va_b) * pa + va_b * pb
            pb_s = (1.0 - vb_b) * pa + vb_b * pb
            efaces = tuple(
                _make_flat_bilinear_face(
                    pa_s,
                    pa_s + ed["w_rect"] * ed["m_in"],
                    pb_s,
                    pb_s + ed["w_rect"] * ed["m_in"],
                    ed["n_out"],
                    ed["pid"],
                )
                for ed in (ed0, ed1)
            )
            slen = round(float(np.linalg.norm(pb_s - pa_s)), 8)
            clusters.append(
                VertexCluster3D(
                    "edge",
                    efaces,
                    0.5 * (pa_s + pb_s),
                    f"{name}_kite_e{ek[0]}_{ek[1]}_L{slen}",
                    False,
                )
            )
            kite_specs.append(
                {
                    "kind": "kite_edge",
                    "w0": float(ed0["w_rect"]),
                    "w1": float(ed1["w_rect"]),
                    "n0": ed0["n_out"].copy(),
                    "n1": ed1["n_out"].copy(),
                    "m0": ed0["m_in"].copy(),
                    "m1": ed1["m_in"].copy(),
                }
            )

    ext_src = (
        centroid + np.array([-0.55, -0.45, -0.50])
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    meta: dict[str, Any] = {
        "matched": True,
        "partition_mode": "orthogonal_kite_two_stage",
        "vertex_truncation_radii": [float(r) for r in r_vert],
        "edge_dihedrals_deg": edge_dih,
        "edge_width_ratios": edge_rat,
        "max_width_ratio": max(edge_rat.values()),
        "min_dihedral_deg": min(edge_dih.values()),
        "max_dihedral_deg": max(edge_dih.values()),
        "n_vertices": n_verts,
        "n_edges": len(edge_segments),
        "n_faces": len(face_cycles),
        **(extra_metadata or {}),
    }
    return _pack_polyhedron_domain(
        name,
        v_arr,
        centroid,
        clusters,
        smooth_faces,
        f"{name}_kite_smooth",
        p_coarse,
        h_patch,
        near_vertex_distance,
        base_cuts,
        ext_src,
        edge_segments,
        face_planes,
        triangles,
        meta,
        kite_specs=kite_specs,
    )


def _build_barycentric_polyhedron_domain(
    name: str,
    key_prefix: str,
    verts: np.ndarray,
    tri_faces: Sequence[tuple[int, int, int]],
    quad_base: tuple[int, int, int, int] | None,
    *,
    matched: bool,
    base_cuts: tuple[float, ...],
    p_coarse: int,
    near_vertex_distance: float,
    exterior_source: np.ndarray,
    extra_metadata: dict[str, Any] | None = None,
) -> HardenedVertexDomain3D:
    """Build barycentric ``alpha=0.25`` two-stage domain for comparisons."""
    alpha, n_verts, centroid = 0.25, len(verts), np.mean(verts, axis=0)
    all_faces: Sequence[Sequence[int]] = list(tri_faces) + (
        [] if quad_base is None else [quad_base]
    )
    _, face_normals, face_planes, triangles = _orient_polyhedron_faces(
        verts, all_faces, centroid, name
    )
    vert_ent: dict[int, list[Any]] = {i: [] for i in range(n_verts)}
    edge_ent: dict[tuple[int, int], list[tuple[VertexFace3D, float, int]]] = {}
    smooth_faces: list[tuple[VertexFace3D, np.ndarray]] = []

    for pid, (i0, i1, i2) in enumerate(tri_faces):
        n_v = face_normals[pid]
        v_qs, e_qs, s_qs = _decompose_triangle_two_stage(
            verts[i0], verts[i1], verts[i2], n_v, plane_id=pid, alpha=alpha
        )
        g_idx = (i0, i1, i2)
        for loc_i, f_obj, wu, wv in v_qs:
            gv, gu, gvn = (
                g_idx[loc_i],
                g_idx[(loc_i + 1) % 3],
                g_idx[(loc_i + 2) % 3],
            )
            vert_ent[gv].append(
                (
                    f_obj,
                    (min(gv, gvn), max(gv, gvn)),
                    (min(gv, gu), max(gv, gu)),
                    wu,
                    wv,
                )
            )
        for (la, lb), f_obj, w_p in e_qs:
            ga, gb = g_idx[la], g_idx[lb]
            ef = f_obj
            if ga > gb:
                c4 = f_obj.eval_fn(
                    np.array([0.0, 1.0, 0.0, 1.0]), np.array([1.0, 1.0, 0.0, 0.0])
                )[0]
                ef = _make_flat_bilinear_face(c4[0], c4[1], c4[2], c4[3], n_v, pid)
            edge_ent.setdefault((min(ga, gb), max(ga, gb)), []).append(
                (ef, w_p, pid)
            )
        smooth_faces.extend(
            (sf, sf.eval_fn(np.array([0.5]), np.array([0.5]))[0][0]) for sf in s_qs
        )

    if quad_base is not None:
        base_pid = len(tri_faces)
        b_pts = [verts[k] for k in quad_base]
        n_base = face_normals[base_pid]

        def _bp(s: float, t: float) -> np.ndarray:
            return (
                (1.0 - s) * (1.0 - t) * b_pts[0]
                + s * (1.0 - t) * b_pts[1]
                + s * t * b_pts[2]
                + (1.0 - s) * t * b_pts[3]
            )

        def _pw(sa: np.ndarray, sb: np.ndarray, pt: np.ndarray) -> float:
            t_hat = (sb - sa) / float(np.linalg.norm(sb - sa))
            vec = pt - sa
            return float(np.linalg.norm(vec - float(np.dot(vec, t_hat)) * t_hat))

        uv_c = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for k in range(4):
            gv, gu, gvn = (
                quad_base[k],
                quad_base[(k + 1) % 4],
                quad_base[(k - 1) % 4],
            )
            c0, c1, c2 = (
                np.array(uv_c[k]),
                np.array(uv_c[(k + 1) % 4]),
                np.array(uv_c[(k - 1) % 4]),
            )
            du_v, dv_v = alpha * (c1 - c0), alpha * (c2 - c0)
            q00, q10, q01, q11 = (
                _bp(*c0),
                _bp(*(c0 + du_v)),
                _bp(*(c0 + dv_v)),
                _bp(*(c0 + du_v + dv_v)),
            )
            vert_ent[gv].append(
                (
                    _make_flat_bilinear_face(q00, q10, q01, q11, n_base, base_pid),
                    (min(gv, gvn), max(gv, gvn)),
                    (min(gv, gu), max(gv, gu)),
                    _pw(verts[gv], verts[gvn], q11),
                    _pw(verts[gv], verts[gu], q11),
                )
            )
            e00 = _bp(*(c0 + du_v))
            e01 = _bp(*(c1 - du_v))
            e10 = _bp(*(c0 + du_v + dv_v))
            e11 = _bp(*(c1 - du_v + dv_v))
            if gv > gu:
                e00, e01, e10, e11 = e01, e00, e11, e10
            edge_ent.setdefault((min(gv, gu), max(gv, gu)), []).append(
                (
                    _make_flat_bilinear_face(e00, e10, e01, e11, n_base, base_pid),
                    _pw(verts[gv], verts[gu], 0.5 * (e10 + e11)),
                    base_pid,
                )
            )
        smooth_faces.append(
            (
                _make_flat_bilinear_face(
                    _bp(alpha, alpha),
                    _bp(1.0 - alpha, alpha),
                    _bp(alpha, 1.0 - alpha),
                    _bp(1.0 - alpha, 1.0 - alpha),
                    n_base,
                    base_pid,
                ),
                _bp(0.5, 0.5),
            )
        )

    edge_widths = {
        ek: [(w0, p0), (w1, p1)]
        for ek, ((_, w0, p0), (_, w1, p1)) in edge_ent.items()
    }
    edge_dih, edge_rat = _edge_stats(edge_widths, face_normals)
    bc_t = tuple(float(c) for c in base_cuts)
    edge_cuts_map = {
        ek: dict(
            zip(
                (p0, p1),
                compute_midpoint_matched_edge_cuts(w0, w1, base_cuts=base_cuts)
                if matched
                else (bc_t, bc_t),
                strict=True,
            )
        )
        for ek, ((_, w0, p0), (_, w1, p1)) in edge_ent.items()
    }
    tag = "m" if matched else "u"
    clusters: list[VertexCluster3D] = []
    cluster_cuts: list[Any] = []
    for vi in range(n_verts):
        ents = vert_ent[vi]
        fv = tuple(e[0] for e in ents)
        clusters.append(
            VertexCluster3D(
                "vertex",
                fv,
                verts[vi].copy(),
                f"{key_prefix}_v{vi}_{tag}",
                all(f.flat_geom is not None for f in fv),
            )
        )
        cluster_cuts.append(
            tuple(
                (
                    edge_cuts_map[e[1]][e[0].plane_id],
                    edge_cuts_map[e[2]][e[0].plane_id],
                )
                for e in ents
            )
        )
    edge_segments = []
    for ek, ((f0, _, p0), (f1, _, p1)) in sorted(edge_ent.items()):
        edge_segments.append((verts[ek[0]].copy(), verts[ek[1]].copy()))
        clusters.append(
            VertexCluster3D(
                "edge",
                (f0, f1),
                0.5 * (verts[ek[0]] + verts[ek[1]]),
                f"{key_prefix}_e{ek[0]}_{ek[1]}_{tag}",
                False,
            )
        )
        cluster_cuts.append((edge_cuts_map[ek][p0], edge_cuts_map[ek][p1]))

    h_patch = float(
        alpha * np.mean([np.linalg.norm(a - b) for a, b in edge_segments])
    )
    meta: dict[str, Any] = {
        "matched": matched,
        "edge_dihedrals_deg": edge_dih,
        "edge_width_ratios": edge_rat,
        "max_width_ratio": max(edge_rat.values()),
        "min_dihedral_deg": min(edge_dih.values()),
        "max_dihedral_deg": max(edge_dih.values()),
        **(extra_metadata or {}),
    }
    return _pack_polyhedron_domain(
        name,
        verts,
        centroid,
        clusters,
        smooth_faces,
        f"{key_prefix}_smooth",
        p_coarse,
        h_patch,
        near_vertex_distance,
        base_cuts,
        exterior_source,
        edge_segments,
        face_planes,
        triangles,
        meta,
        cluster_cuts=cluster_cuts,
    )


def make_skewed_tetrahedron_domain(
    matched: bool = True,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Build a skewed 3D tetrahedron with optional midpoint strip-width matching."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.30, 0.0, 0.0], [0.24, 0.60, 0.0], [0.18, 0.14, 0.38]],
        dtype=float,
    )
    triples = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    ext_src = np.mean(verts, axis=0) + np.array([-0.55, -0.45, -0.50], dtype=float)
    if matched:
        return build_orthogonal_kite_polyhedron_domain(
            "3d_skewed_tetrahedron_matched",
            verts,
            triples,
            p_coarse=p_coarse,
            near_vertex_distance=near_vertex_distance,
            base_cuts=base_cuts,
            exterior_source=ext_src,
        )
    return _build_barycentric_polyhedron_domain(
        "3d_skewed_tetrahedron_unmatched",
        "skew_tet",
        verts,
        triples,
        None,
        matched=False,
        base_cuts=base_cuts,
        p_coarse=p_coarse,
        near_vertex_distance=near_vertex_distance,
        exterior_source=ext_src,
    )


def make_unseen_asymmetric_4face_pyramid_domain(
    matched: bool = True,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Build an independently specified unseen asymmetric 4-face skewed pyramid."""
    verts = np.array(
        [
            [0.25, 0.18, 0.52],
            [0.00, 0.00, 0.00],
            [1.10, 0.00, 0.00],
            [0.85, 0.75, 0.00],
            [0.15, 0.55, 0.00],
        ],
        dtype=float,
    )
    lat = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)]
    ext_src = np.array([-0.45, -0.40, 0.85], dtype=float)
    extra = {"is_blind_unseen_test": True, "apex_n_faces": 4}
    if matched:
        return build_orthogonal_kite_polyhedron_domain(
            "3d_unseen_4face_pyramid_matched",
            verts,
            [*lat, (1, 4, 3, 2)],
            p_coarse=p_coarse,
            near_vertex_distance=near_vertex_distance,
            base_cuts=base_cuts,
            exterior_source=ext_src,
            extra_metadata=extra,
        )
    return _build_barycentric_polyhedron_domain(
        "3d_unseen_4face_pyramid_unmatched",
        "unseen_pyr",
        verts,
        lat,
        (1, 2, 3, 4),
        matched=False,
        base_cuts=base_cuts,
        p_coarse=p_coarse,
        near_vertex_distance=near_vertex_distance,
        exterior_source=ext_src,
        extra_metadata=extra,
    )


def make_unseen_oblique_triangular_prism_domain(
    matched: bool = True,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Build a second blind unseen non-orthogonal sheared oblique prism domain."""
    base_tri = np.array(
        [[0.00, 0.00, 0.00], [1.05, 0.00, 0.00], [0.22, 0.68, 0.00]], dtype=float
    )
    s_dir, p_n, p_rhs = (
        np.array([0.34, 0.21, 0.56]),
        np.array([0.18, -0.14, 1.0]),
        0.58,
    )
    denom = float(np.dot(p_n, s_dir))
    top_tri = np.vstack(
        [v + ((p_rhs - float(np.dot(p_n, v))) / denom) * s_dir for v in base_tri]
    )
    tag = "matched" if matched else "unmatched"
    return build_orthogonal_kite_polyhedron_domain(
        f"3d_unseen_oblique_prism_{tag}",
        np.vstack([base_tri, top_tri]),
        [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
        p_coarse=p_coarse,
        near_vertex_distance=near_vertex_distance,
        base_cuts=base_cuts,
        exterior_source=np.array([-0.42, -0.38, -0.35], dtype=float),
        extra_metadata={
            "is_blind_unseen_test": True,
            "is_second_blind_unseen_test": True,
            "topology": "oblique_sheared_triangular_prism",
        },
    )


def _wrap_box_domain(
    base: RecursiveVertexDomain3D,
    side: float,
    edge_cuts: tuple[float, ...],
    metadata: dict[str, Any],
) -> HardenedVertexDomain3D:
    """Wrap an axis-aligned ``[0, side]^3`` domain with exact signed distance."""
    dom = replace(base, edge_cuts=edge_cuts)
    lo, hi = np.zeros(3, dtype=float), np.full(3, side, dtype=float)
    verts = np.array(
        [[x, y, z] for x in (0.0, side) for y in (0.0, side) for z in (0.0, side)],
        dtype=float,
    )
    edges = tuple(
        (verts[i].copy(), verts[j].copy())
        for i in range(8)
        for j in range(i + 1, 8)
        if abs(float(np.linalg.norm(verts[i] - verts[j])) - side) < 1e-12
    )
    planes = (
        (np.zeros(3), np.array([-1.0, 0.0, 0.0])),
        (np.array([side, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.zeros(3), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, side, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.zeros(3), np.array([0.0, 0.0, -1.0])),
        (np.array([0.0, 0.0, side]), np.array([0.0, 0.0, 1.0])),
    )
    return HardenedVertexDomain3D(
        dom,
        None,
        0.5,
        lambda pts: _box_signed_distance(pts, lo, hi),
        verts,
        edges,
        planes,
        metadata,
    )


def wrap_cube_hardened_domain(
    p_coarse: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the 3D unit cube ``[0, 1]^3`` with exact signed-distance metadata."""
    base = make_recursive_cube_domain(
        p_coarse=p_coarse, near_vertex_distance=near_vertex_distance
    )
    return _wrap_box_domain(
        base, 1.0, edge_cuts, {"geometry": "3d_cube_vertex", "side": 1.0}
    )


def wrap_ball_octant_hardened_domain(
    p_coarse: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the 3D curved unit ball octant with exact signed-distance metadata."""
    dom = replace(
        make_recursive_ball_octant_domain(
            p_coarse=p_coarse, near_vertex_distance=near_vertex_distance
        ),
        edge_cuts=edge_cuts,
    )

    def _octant_sd(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        d_pl, d_sp = np.max(-p, axis=-1), np.linalg.norm(p, axis=-1) - 1.0
        p_pos = np.maximum(p, 0.0)
        r_pos = np.linalg.norm(p_pos, axis=-1, keepdims=True)
        p_proj = np.where(r_pos > 1.0, p_pos / np.maximum(r_pos, 1e-30), p_pos)
        return np.where(
            (d_pl <= 0.0) & (d_sp <= 0.0),
            np.maximum(d_pl, d_sp),
            np.linalg.norm(p - p_proj, axis=-1),
        )

    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    edges = tuple((verts[0].copy(), verts[i].copy()) for i in (1, 2, 3))
    planes = tuple((np.zeros(3), -np.eye(3)[i]) for i in range(3))
    return HardenedVertexDomain3D(
        dom,
        None,
        0.5,
        _octant_sd,
        verts,
        edges,
        planes,
        {"geometry": "3d_ball_octant", "radius": 1.0},
    )


def wrap_fichera_hardened_domain(
    p_coarse_small: int = 8,
    p_coarse_large: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the 3D Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` with distance."""
    dom = replace(
        make_recursive_fichera_domain(
            p_coarse_small=p_coarse_small,
            p_coarse_large=p_coarse_large,
            near_vertex_distance=near_vertex_distance,
        ),
        edge_cuts=edge_cuts,
    )
    lo_b, hi_b, lo_c, hi_c = (
        np.full(3, -0.5),
        np.full(3, 0.5),
        np.zeros(3),
        np.full(3, 0.5),
    )
    sub_los = [
        np.array([-0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz])
        for ix in (0, 1)
        for iy in (0, 1)
        for iz in (0, 1)
        if not (ix == iy == iz == 1)
    ]

    def _fichera_sd(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        sd_b, sd_c = (
            _box_signed_distance(p, lo_b, hi_b),
            _box_signed_distance(p, lo_c, hi_c),
        )
        out_min = np.full(len(p), np.inf, dtype=float)
        for s_lo in sub_los:
            out_min = np.minimum(
                out_min, np.maximum(_box_signed_distance(p, s_lo, s_lo + 0.5), 0.0)
            )
        return np.where(
            (sd_b <= 0.0) & (sd_c >= 0.0), np.maximum(sd_b, -sd_c), out_min
        )

    reent_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [-0.5, -0.5, -0.5],
        ],
        dtype=float,
    )
    edges = (
        (np.zeros(3), np.array([0.5, 0.0, 0.0])),
        (np.zeros(3), np.array([0.0, 0.5, 0.0])),
        (np.zeros(3), np.array([0.0, 0.0, 0.5])),
        (np.full(3, -0.5), np.array([0.5, -0.5, -0.5])),
        (np.full(3, -0.5), np.array([-0.5, 0.5, -0.5])),
        (np.full(3, -0.5), np.array([-0.5, -0.5, 0.5])),
    )
    eye3 = np.eye(3)
    planes = tuple((np.zeros(3), eye3[i]) for i in range(3)) + tuple(
        (-0.5 * eye3[i], -eye3[i]) for i in range(3)
    )
    return HardenedVertexDomain3D(
        dom,
        None,
        0.25,
        _fichera_sd,
        reent_verts,
        edges,
        planes,
        {"geometry": "3d_fichera_corner"},
    )


def wrap_multipatch_box_hardened_domain(
    n_edge_segs: int = 1,
    p_coarse: int = 6,
    edge_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the sparse multi-patch 3D box ``[0, L]^3`` with exact distance."""
    from volumential.fmm.recursive_3d_rcip.vertex_solver import (
        compute_localized_window_sparsity,
    )

    base = make_recursive_multipatch_box_domain(
        n_edge_segs=n_edge_segs,
        p_coarse=p_coarse,
        near_vertex_distance=near_vertex_distance,
    )
    dom = replace(base, edge_cuts=edge_cuts)
    side = 1.0 + 0.5 * n_edge_segs
    return _wrap_box_domain(
        base,
        side,
        edge_cuts,
        {
            "geometry": dom.name,
            "n_edge_segs": n_edge_segs,
            "box_side": side,
            "sparsity_p5": compute_localized_window_sparsity(dom, p_shell=5),
        },
    )


TARGET_DISTANCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("1e-6h_to_1e-5h", 1e-6, 1e-5),
    ("1e-5h_to_1e-4h", 1e-5, 1e-4),
    ("1e-4h_to_1e-2h", 1e-4, 1e-2),
    ("1e-2h_to_1h", 1e-2, 1.0),
)


def _place_exterior_source_at_distance(
    hdom: HardenedVertexDomain3D,
    base_pt: np.ndarray,
    direction: np.ndarray,
    target_dist: float,
) -> np.ndarray:
    """Place an exterior source along ``base_pt + t * direction`` at distance."""
    d_hat = np.asarray(direction, dtype=float)
    d_hat = d_hat / float(np.linalg.norm(d_hat))

    def sd(t: float) -> float:
        return float(hdom.signed_distance_fn((base_pt + t * d_hat)[None, :])[0])

    t_lo, t_hi = 0.0, max(target_dist * 1.5, 1e-3)
    while sd(t_hi) < target_dist and t_hi <= 1e4:
        t_hi *= 2.0
    for _ in range(52):
        t_mid = 0.5 * (t_lo + t_hi)
        if sd(t_mid) < target_dist:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return base_pt + 0.5 * (t_lo + t_hi) * d_hat


def make_five_exterior_sources(hdom: HardenedVertexDomain3D) -> list[dict[str, Any]]:
    """Construct 5 distinct exterior point sources including one at ``0.5 h``."""
    h, ctr, v0 = hdom.h_patch, hdom.domain.interior_target, hdom.anchor_vertices[0]
    out_v0 = v0 - ctr
    if float(np.linalg.norm(out_v0)) < 1e-12:
        out_v0 = np.ones(3, dtype=float)
    if "fichera" in hdom.domain.name:
        specs = [
            ("near_0.5h_reentrant", [0.0, 0.0, 0.0], [1.0, 0.9, 1.1], 0.50 * h),
            ("near_0.9h_face", [-0.5, -0.1, 0.1], [-1.0, 0.15, -0.1], 0.90 * h),
            ("mid_1.3h_edge", [0.25, 0.0, 0.0], [0.2, 1.0, 0.85], 1.30 * h),
            ("mid_2.0h_corner", [-0.5, -0.5, -0.5], [-1.0, -0.8, -0.9], 2.00 * h),
            ("far_3.5h_diag", [0.5, -0.2, -0.2], [1.0, 0.6, -0.7], 3.50 * h),
        ]
    elif "ball_octant" in hdom.domain.name:
        specs = [
            ("near_0.5h_origin", [0.0, 0.0, 0.0], [-1.0, -0.85, -0.95], 0.50 * h),
            ("near_0.9h_curved", [0.58, 0.58, 0.58], [0.6, 0.55, 0.58], 0.90 * h),
            ("mid_1.3h_edge", [0.5, 0.0, 0.0], [0.1, -1.0, -0.8], 1.30 * h),
            ("mid_2.0h_axis", [1.0, 0.0, 0.0], [1.0, -0.4, 0.35], 2.00 * h),
            ("far_3.5h_diag", [0.0, 0.0, 0.0], [-0.7, 0.4, -1.0], 3.50 * h),
        ]
    else:
        e0_mid = 0.5 * (hdom.edge_segments[0][0] + hdom.edge_segments[0][1])
        p_f0, n_f0 = hdom.face_planes[0]
        p_f1, n_f1 = hdom.face_planes[min(1, len(hdom.face_planes) - 1)]
        _, n_f2 = hdom.face_planes[min(2, len(hdom.face_planes) - 1)]
        v_last = hdom.anchor_vertices[-1]
        specs = [
            ("near_0.5h_vertex", v0, out_v0, 0.50 * h),
            ("near_0.9h_face", 0.5 * (p_f0 + ctr), n_f0, 0.90 * h),
            ("mid_1.3h_edge", e0_mid, e0_mid - ctr, 1.30 * h),
            ("mid_2.0h_face2", 0.5 * (p_f1 + ctr), n_f1 + 0.3 * n_f2, 2.00 * h),
            ("far_3.5h_opp", v_last, v_last - ctr, 3.50 * h),
        ]
    sources = []
    for name, b_pt, d_vec, t_d in specs:
        coord = _place_exterior_source_at_distance(
            hdom,
            np.asarray(b_pt, dtype=float),
            np.asarray(d_vec, dtype=float),
            float(t_d),
        )
        actual_d = float(hdom.signed_distance_fn(coord[None, :])[0])
        sources.append(
            {
                "name": name,
                "coord": coord,
                "dist_to_boundary": actual_d,
                "dist_over_h": actual_d / h,
            }
        )
    return sources


def sample_stratified_interior_targets(
    hdom: HardenedVertexDomain3D,
    n_per_band: int = 30,
    seed: int = 20261226,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sample deterministic random interior targets stratified across log bands."""
    rng = np.random.default_rng(seed)
    h, ctr = hdom.h_patch, hdom.domain.interior_target.copy()
    verts, edges = hdom.anchor_vertices, hdom.edge_segments
    uug, vvg = np.meshgrid(
        np.linspace(0.08, 0.92, 5), np.linspace(0.08, 0.92, 5), indexing="ij"
    )
    evals = [f.eval_fn(uug, vvg) for cl in hdom.domain.clusters for f in cl.faces]
    bnd_pts = np.vstack([e[0].reshape(-1, 3) for e in evals])
    bnd_nrms = np.vstack([e[1].reshape(-1, 3) for e in evals])

    def _refine_inward(
        anc: np.ndarray, in_dir: np.ndarray, d_goal: float
    ) -> tuple[np.ndarray, float] | None:
        d_hat = in_dir / max(float(np.linalg.norm(in_dir)), 1e-15)

        def sd(t: float) -> float:
            return float(hdom.signed_distance_fn((anc + t * d_hat)[None, :])[0])

        t_probe = max(1e-10 * h, 0.25 * d_goal)
        sd_p = sd(t_probe)
        if sd_p >= 0.0:
            return None
        t_lo, t_hi, prev_d = 0.0, max(d_goal, t_probe), -sd_p
        for _ in range(24):
            sd_hi = sd(t_hi)
            if sd_hi >= 0.0:
                return None
            if -sd_hi >= d_goal:
                break
            if -sd_hi <= prev_d * 1.02 and t_hi > 4.0 * d_goal:
                return None
            prev_d, t_hi = -sd_hi, t_hi * 1.8
        else:
            if -sd(t_hi) < d_goal:
                return None
        for _ in range(44):
            t_mid = 0.5 * (t_lo + t_hi)
            sd_m = sd(t_mid)
            if sd_m >= 0.0:
                return None
            if -sd_m < d_goal:
                t_lo = t_mid
            else:
                t_hi = t_mid
        pt = anc + 0.5 * (t_lo + t_hi) * d_hat
        sd_f = float(hdom.signed_distance_fn(pt[None, :])[0])
        return (pt, -sd_f) if sd_f < 0.0 else None

    all_pts, all_dists, all_bands = [], [], []
    max_ctr_d = -float(hdom.signed_distance_fn(ctr[None, :])[0])
    for b_name, lo_fac, hi_fac in TARGET_DISTANCE_BANDS:
        d_lo = lo_fac * h
        d_hi = min(hi_fac * h, 0.96 * max_ctr_d)
        if d_hi <= d_lo * 1.05:
            d_hi = max(d_lo * 1.2, 0.95 * max_ctr_d)
        count = attempts = 0
        while count < n_per_band and attempts < n_per_band * 80:
            attempts += 1
            d_goal = math.exp(rng.uniform(math.log(d_lo), math.log(d_hi)))
            mode = count % 3
            if mode == 0:
                anc = verts[int(rng.integers(0, len(verts)))]
                inward = (ctr - anc) + rng.standard_normal(3) * (
                    0.25 * float(np.linalg.norm(ctr - anc))
                )
            elif mode == 1:
                ea, eb = edges[int(rng.integers(0, len(edges)))]
                s_e = float(rng.uniform(0.08, 0.92))
                anc = (1.0 - s_e) * ea + s_e * eb
                inward = (ctr - anc) + rng.standard_normal(3) * (
                    0.20 * float(np.linalg.norm(ctr - anc))
                )
            else:
                bi = int(rng.integers(0, len(bnd_pts)))
                anc, inward = (
                    bnd_pts[bi],
                    -bnd_nrms[bi] + 0.15 * rng.standard_normal(3),
                )
            res = _refine_inward(anc, inward, d_goal)
            if res is not None and d_lo * 0.85 <= res[1] <= hi_fac * h * 1.05:
                all_pts.append(res[0])
                all_dists.append(res[1])
                all_bands.append(b_name)
                count += 1
        while count < n_per_band:
            d_goal = math.exp(rng.uniform(math.log(d_lo), math.log(d_hi)))
            anc = verts[count % len(verts)]
            res = _refine_inward(anc, ctr - anc, d_goal)
            all_pts.append(res[0] if res is not None else ctr.copy())
            all_dists.append(res[1] if res is not None else max_ctr_d)
            all_bands.append(b_name)
            count += 1
    return np.vstack(all_pts), np.array(all_dists, dtype=float), all_bands
