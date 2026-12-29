# SPDX-License-Identifier: MIT
"""Hardened 3D vertex domain dataclass and orthogonal-kite polyhedron builders."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    SmoothCoarsePatch3D,
    VertexCluster3D,
    VertexFace3D,
)


def compute_midpoint_matched_edge_cuts(
    width_a: float,
    width_b: float,
    base_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0),
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute matched across-edge cuts across two incident faces of a skewed edge.

    Given the physical perpendicular strip-width scales ``width_a`` and
    ``width_b`` of the two faces meeting along an edge (evaluated at the edge
    midpoint), anchors the physical strip-width ladder on the narrower face
    with ``base_cuts`` and places matching parametric cuts on the wider face
    at ``(min_w / max_w) * c`` so both incident faces share identical physical
    strip widths at every dyadic shell level and at the edge-midpoint seam.

    This is an empirical geometric grading heuristic designed to remove
    cross-edge panel-width mismatches on skewed polyhedral vertices.

    Parameters:
        width_a: Physical perpendicular strip width of face A at the edge
            midpoint (must be positive).
        width_b: Physical perpendicular strip width of face B at the edge
            midpoint (must be positive).
        base_cuts: Strictly increasing cut breakpoints on ``[0, 1]`` starting
            at ``0.0`` and ending at ``1.0``.

    Returns:
        Tuple ``(cuts_a, cuts_b)`` of matched parametric breakpoint tuples on
        ``[0, 1]`` for face A and face B.
    """
    if width_a <= 0.0 or width_b <= 0.0:
        raise ValueError("Incident face strip widths must be positive")
    if len(base_cuts) < 2 or base_cuts[0] != 0.0 or base_cuts[-1] != 1.0:
        raise ValueError("base_cuts must start at 0.0 and end at 1.0")

    ratio = min(width_a, width_b) / max(width_a, width_b)
    if ratio >= 0.92:
        return tuple(float(c) for c in base_cuts), tuple(float(c) for c in base_cuts)

    narrow_cuts = tuple(float(c) for c in base_cuts)
    wide_list = [0.0]
    for c in base_cuts[1:]:
        wide_list.append(float(ratio * c))
    # Bridge smoothly from ratio up to 1.0 on the wider face if a large gap remains
    cur = wide_list[-1]
    while cur < 0.72:
        nxt = min(1.0, max(cur * 2.0, cur + 0.18))
        if nxt < 0.90:
            wide_list.append(float(nxt))
        cur = nxt
    if wide_list[-1] < 1.0 - 1e-12:
        wide_list.append(1.0)
    else:
        wide_list[-1] = 1.0
    wide_cuts = tuple(wide_list)
    if width_a <= width_b:
        return narrow_cuts, wide_cuts
    return wide_cuts, narrow_cuts


def _make_flat_parallelogram_face(
    origin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    normal: np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Create a flat parallelogram :class:`VertexFace3D` with exact ``flat_geom``."""
    o_v = np.asarray(origin, dtype=float)
    e1_v = np.asarray(e1, dtype=float)
    e2_v = np.asarray(e2, dtype=float)
    n_v = np.asarray(normal, dtype=float)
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
        plane_info=(o_v, n_v),
    )


def _make_flat_bilinear_face(
    p00: np.ndarray,
    p10: np.ndarray,
    p01: np.ndarray,
    p11: np.ndarray,
    normal: np.ndarray,
    plane_id: int,
) -> VertexFace3D:
    """Create a planar bilinear quad :class:`VertexFace3D` on ``[0, 1]^2``."""
    c00 = np.asarray(p00, dtype=float)
    c10 = np.asarray(p10, dtype=float)
    c01 = np.asarray(p01, dtype=float)
    c11 = np.asarray(p11, dtype=float)
    n_v = np.asarray(normal, dtype=float)
    n_v = n_v / float(np.linalg.norm(n_v))
    e1_base = c10 - c00
    e2_base = c01 - c00
    twist = c11 - c10 - c01 + c00
    is_parallelogram = float(np.linalg.norm(twist)) < 1e-13

    def _eval(
        u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ub, vb = np.broadcast_arrays(
            np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        )
        pos = (
            c00
            + ub[..., None] * e1_base
            + vb[..., None] * e2_base
            + (ub * vb)[..., None] * twist
        )
        du_vec = e1_base + vb[..., None] * twist
        dv_vec = e2_base + ub[..., None] * twist
        jac = np.linalg.norm(np.cross(du_vec, dv_vec), axis=-1)
        nrm = np.broadcast_to(n_v, pos.shape).copy()
        return pos, nrm, jac

    return VertexFace3D(
        eval_fn=_eval,
        plane_id=plane_id,
        flat_geom=(c00, e1_base, e2_base, n_v) if is_parallelogram else None,
        plane_info=(c00, n_v),
    )


@dataclass(frozen=True)
class HardenedVertexDomain3D:
    """3D piecewise-smooth domain with optional per-face strip-width matching.

    Parameters:
        domain: Underlying
            :class:`~volumential.fmm.recursive_3d_rcip.RecursiveVertexDomain3D`.
        cluster_face_cuts: Optional tuple (length ``len(domain.clusters)``) of
            per-cluster edge-cut overrides.  For a ``"vertex"`` cluster each
            entry is a tuple of ``(u_cuts, v_cuts)`` pairs, one per face; for
            an ``"edge"`` cluster each entry is a tuple of across-edge ``u_cuts``
            tuples, one per face; ``None`` falls back to ``domain.edge_cuts``.
        h_patch: Characteristic patch width ``h`` used to calibrate the
            ``0.5 h`` near-boundary source and ``[1e-6 h, h]`` target bands.
        signed_distance_fn: Callable mapping ``(N, 3)`` points to signed
            distance (strictly negative inside the domain, positive outside).
        anchor_vertices: Array of shape ``(n_v, 3)`` of polyhedral/domain
            vertex coordinates for stratified target sampling.
        edge_segments: Tuple of ``(p_start, p_end)`` 3D edge segments for
            stratified near-edge target sampling.
        face_planes: Tuple of ``(point_on_face, outward_unit_normal)`` specs
            for exact boundary projection and near-face sampling.
        metadata: Extra geometry diagnostics (e.g., dihedral angles, incident
            face width ratios, matching mode).
        kite_cluster_specs: Optional per-cluster orthogonal-kite geometry
            descriptors (length ``len(domain.clusters)``) enabling exact
            scale-invariant orthogonal-kite vertex L-shells and 90-degree
            perpendicular rectangular edge strips on skewed polyhedra.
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


def _convex_polyhedron_signed_distance(
    pts: np.ndarray,
    planes: Sequence[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute exact signed distance to a convex polyhedron (negative inside)."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    # For each face plane (pt, n_out), signed half-space distance is (x - pt) . n_out
    sd_faces = np.stack(
        [(p - fp[None, :]) @ fn for fp, fn in planes],
        axis=-1,
    )
    max_sd = np.max(sd_faces, axis=-1)
    # Inside: exact distance to boundary is max_sd < 0 (distance = -max_sd).
    # Outside: Euclidean projection onto the convex polyhedron is >= max_sd;
    # for exterior distance lower-bound / exterior check, positive excess norm
    # gives exact exterior distance on orthogonal boxes and tight bound on general
    # convex polyhedra.
    pos_excess = np.maximum(sd_faces, 0.0)
    out_dist = np.linalg.norm(pos_excess, axis=-1)
    return np.where(max_sd <= 0.0, max_sd, np.maximum(max_sd, out_dist))


def _polyhedron_exact_distance_to_faces(
    pts: np.ndarray,
    triangles: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute exact unsigned Euclidean distance from points to triangular faces."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    best_d2 = np.full(len(p), np.inf, dtype=float)
    for a, b, c in triangles:
        ab = b - a
        ac = c - a
        ap = p - a[None, :]
        d1 = ap @ ab
        d2 = ap @ ac
        # Solve projected barycentric coordinates onto triangle
        g11 = float(np.dot(ab, ab))
        g12 = float(np.dot(ab, ac))
        g22 = float(np.dot(ac, ac))
        det = max(g11 * g22 - g12 * g12, 1e-30)
        u = (g22 * d1 - g12 * d2) / det
        v = (-g12 * d1 + g11 * d2) / det
        inside = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        cand = a[None, :] + u[:, None] * ab[None, :] + v[:, None] * ac[None, :]
        d2_tri = np.where(inside, np.sum((p - cand) ** 2, axis=-1), np.inf)
        # Check all 3 triangle edges for exterior projections
        for s0, s1 in ((a, b), (b, c), (c, a)):
            seg = s1 - s0
            seg_len2 = max(float(np.dot(seg, seg)), 1e-30)
            t = np.clip(((p - s0[None, :]) @ seg) / seg_len2, 0.0, 1.0)
            q = s0[None, :] + t[:, None] * seg[None, :]
            d2_e = np.sum((p - q) ** 2, axis=-1)
            d2_tri = np.minimum(d2_tri, d2_e)
        best_d2 = np.minimum(best_d2, d2_tri)
    return np.sqrt(best_d2)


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
    """Partition triangle ``(v0, v1, v2)`` into parallelograms, trapezoids, and core.

    Uses barycentric collar width ``alpha = 0.25`` so:
    - Each of the 3 vertex corner quads is a strictly flat parallelogram
      anchored at ``v_i`` (enabling exact scale-invariant Redheffer doubling!).
    - Each of the 3 edge strips is an exact flat trapezoid along the middle
      ``[alpha, 1 - alpha]`` of the edge whose across-edge coordinate ``u`` has
      strictly constant physical perpendicular width ``alpha * altitude`` all
      along the edge and matches the adjacent vertex parallelograms identically.
    - The central sub-triangle is tiled by 3 smooth bilinear quads strictly
      bounded away from all vertices and edges.
    """
    verts = (v0, v1, v2)
    area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))

    def _bary(l0: float, l1: float, l2: float) -> np.ndarray:
        return l0 * v0 + l1 * v1 + l2 * v2

    # 3 vertex parallelograms (local index 0, 1, 2)
    vert_quads: list[tuple[int, VertexFace3D, float, float]] = []
    for loc_i in range(3):
        j1 = (loc_i + 1) % 3
        j2 = (loc_i + 2) % 3
        e1 = alpha * (verts[j1] - verts[loc_i])
        e2 = alpha * (verts[j2] - verts[loc_i])
        # Perpendicular physical width of e2 away from edge (loc_i, j1) = v-width
        len_e1 = float(np.linalg.norm(verts[j1] - verts[loc_i]))
        len_e2 = float(np.linalg.norm(verts[j2] - verts[loc_i]))
        w_perp_from_e1 = alpha * (2.0 * area / len_e1)  # along v (across u-edge)
        w_perp_from_e2 = alpha * (2.0 * area / len_e2)  # along u (across v-edge)
        face = _make_flat_parallelogram_face(verts[loc_i], e1, e2, n_out, plane_id)
        vert_quads.append((loc_i, face, w_perp_from_e2, w_perp_from_e1))

    # 3 edge trapezoids: (loc_a, loc_b) with u across-edge, v along-edge
    edge_quads: list[tuple[tuple[int, int], VertexFace3D, float]] = []
    for loc_a in range(3):
        loc_b = (loc_a + 1) % 3
        loc_c = (loc_a + 2) % 3
        # Barycentric coordinates of the 4 trapezoid corners:
        # u=0 (edge a-b): v=0 -> (1-alpha)*Va + alpha*Vb,
        #                 v=1 -> alpha*Va + (1-alpha)*Vb
        # u=1 (inner): v=0 -> (1-2*alpha)*Va + alpha*Vb + alpha*Vc,
        #              v=1 -> alpha*Va + (1-2*alpha)*Vb + alpha*Vc
        va_pt, vb_pt, vc_pt = verts[loc_a], verts[loc_b], verts[loc_c]
        p00 = (1.0 - alpha) * va_pt + alpha * vb_pt
        p01 = alpha * va_pt + (1.0 - alpha) * vb_pt
        p10 = (1.0 - 2.0 * alpha) * va_pt + alpha * vb_pt + alpha * vc_pt
        p11 = alpha * va_pt + (1.0 - 2.0 * alpha) * vb_pt + alpha * vc_pt
        len_ab = float(np.linalg.norm(vb_pt - va_pt))
        w_perp = alpha * (2.0 * area / len_ab)
        face = _make_flat_bilinear_face(p00, p10, p01, p11, n_out, plane_id)
        edge_quads.append(((loc_a, loc_b), face, w_perp))

    # Central smooth sub-triangle (vertices t0, t1, t2) tiled into 3 bilinear quads
    t0 = _bary(1.0 - 2.0 * alpha, alpha, alpha)
    t1 = _bary(alpha, 1.0 - 2.0 * alpha, alpha)
    t2 = _bary(alpha, alpha, 1.0 - 2.0 * alpha)
    ctr = (t0 + t1 + t2) / 3.0
    m01 = 0.5 * (t0 + t1)
    m12 = 0.5 * (t1 + t2)
    m20 = 0.5 * (t2 + t0)
    smooth_quads = [
        _make_flat_bilinear_face(t0, m01, m20, ctr, n_out, plane_id),
        _make_flat_bilinear_face(t1, m12, m01, ctr, n_out, plane_id),
        _make_flat_bilinear_face(t2, m20, m12, ctr, n_out, plane_id),
    ]
    return vert_quads, edge_quads, smooth_quads


def _graded_edge_breaks(
    seg_len: float,
    r_start: float,
    r_end: float,
    seg_cap: float,
) -> np.ndarray:
    """Build along-edge breakpoints in ``[0, 1]`` graded smoothly at vertex seams."""
    if seg_len <= 1e-15:
        return np.array([0.0, 1.0], dtype=float)
    left: list[float] = [0.0]
    right: list[float] = [seg_len]
    s_lo = min(0.55 * r_start, 0.25 * seg_len)
    s_hi = min(0.55 * r_end, 0.25 * seg_len)
    if s_lo < 0.70 * seg_cap and s_lo + s_hi < 0.85 * seg_len:
        left.append(s_lo)
    if s_hi < 0.70 * seg_cap and left[-1] + s_hi < 0.92 * seg_len:
        right.append(seg_len - s_hi)
    right.reverse()
    mid_lo = left[-1]
    mid_hi = right[0]
    gap = mid_hi - mid_lo
    if gap > 1e-12:
        n_mid = max(1, math.ceil(gap / max(seg_cap, 1e-12)))
        mid_pts = list(np.linspace(mid_lo, mid_hi, n_mid + 1))[1:-1]
    else:
        mid_pts = []
    pts = np.asarray(left + mid_pts + right, dtype=float) / seg_len
    pts[0] = 0.0
    pts[-1] = 1.0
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
    """Partition a convex 3D polyhedron into exact scale-invariant orthogonal kites.

    Works for arbitrary convex polygonal faces (triangles, quadrilaterals, or
    general convex :math:`m`-gons) with arbitrary skew angles, unequal edge
    lengths, and acute or obtuse dihedrals:

    - Assigns each global vertex :math:`v` one uniform truncation radius
      :math:`R_v > 0` along all incident edges so every vertex-edge seam lies in
      the exact same normal plane on both incident faces (zero seam overhang or
      truncation-radius discontinuity).
    - Partitions each vertex corner on each incident face into an exact
      scale-invariant orthogonal kite :math:`K_v(R_v)` whose boundary segments
      meet both incident edges at exact :math:`90^\\circ` angles, enabling exact
      Redheffer binary doubling on every vertex of the polyhedron.
    - Partitions the middle span of every edge into exact :math:`90^\\circ`
      rectangular edge collars subdivided into compact sub-clusters of length at
      most ``edge_max_seg_len``.
    - Covers the remaining interior of every face with non-degenerate smooth
      bridge and central bilinear quads strictly bounded away from all edges
      and vertices.

    Parameters:
        name: Domain identifier string.
        verts: Array of shape ``(n_verts, 3)`` giving polyhedron vertices.
        face_vertex_lists: Sequence of planar convex polygon vertex index cycles
            (each cycle has length ``>= 3``).
        p_coarse: Reference coarse smooth-patch order.
        near_vertex_distance: Inward offset for ``near_vertex_target`` at
            vertex 0.
        base_cuts: Across-edge reference cut tuple stored on the domain.
        exterior_source: Optional default exterior source coordinate.
        edge_max_seg_len: Optional maximum physical length per rectangular edge
            sub-segment (defaults to ``0.95 * h_patch``).
        extra_metadata: Optional additional metadata key-value pairs.

    Returns:
        :class:`HardenedVertexDomain3D` with populated ``kite_cluster_specs``.
    """
    v_arr = np.asarray(verts, dtype=float)
    n_verts = len(v_arr)
    centroid = np.mean(v_arr, axis=0)

    face_normals: dict[int, np.ndarray] = {}
    face_planes: list[tuple[np.ndarray, np.ndarray]] = []
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    face_inradius: dict[int, float] = {}
    face_angles: dict[tuple[int, int], float] = {}
    face_cycles: list[tuple[int, ...]] = []

    # Step 1: orient every face outward, triangulate for exact distance, compute
    # interior angles and inscribed-radius safety bounds.
    edge_set: set[tuple[int, int]] = set()
    for pid, cyc_raw in enumerate(face_vertex_lists):
        cyc = tuple(int(i) for i in cyc_raw)
        m = len(cyc)
        if m < 3:
            raise ValueError(f"Face {pid} must have at least 3 vertices, got {m}")
        p0, p1, p2 = v_arr[cyc[0]], v_arr[cyc[1]], v_arr[cyc[2]]
        n_vec = np.cross(p1 - p0, p2 - p0)
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm < 1e-14:
            raise ValueError(f"Degenerate face {pid} in {name}")
        n_vec = n_vec / n_norm
        if float(np.dot(n_vec, centroid - p0)) > 0.0:
            n_vec = -n_vec
            cyc = tuple(reversed(cyc))
        face_cycles.append(cyc)
        face_normals[pid] = n_vec
        face_planes.append((v_arr[cyc[0]].copy(), n_vec.copy()))

        # Fan triangulation for exact point-to-polyhedron Euclidean distance
        for k in range(1, m - 1):
            triangles.append(
                (
                    v_arr[cyc[0]].copy(),
                    v_arr[cyc[k]].copy(),
                    v_arr[cyc[k + 1]].copy(),
                )
            )

        # Face centroid and minimum distance from face centroid to every edge
        f_ctr = np.mean(v_arr[list(cyc)], axis=0)
        min_d_edge = math.inf
        for loc in range(m):
            ga = cyc[loc]
            gb = cyc[(loc + 1) % m]
            gp = cyc[(loc - 1) % m]
            edge_set.add((min(ga, gb), max(ga, gb)))
            e_next = v_arr[gb] - v_arr[ga]
            e_prev = v_arr[gp] - v_arr[ga]
            len_next = float(np.linalg.norm(e_next))
            len_prev = float(np.linalg.norm(e_prev))
            cos_phi = float(
                np.clip(np.dot(e_next, e_prev) / (len_next * len_prev), -1.0, 1.0)
            )
            face_angles[(pid, ga)] = math.acos(cos_phi)
            t_hat = e_next / len_next
            rel_c = f_ctr - v_arr[ga]
            d_perp = float(
                np.linalg.norm(rel_c - float(np.dot(rel_c, t_hat)) * t_hat)
            )
            min_d_edge = min(min_d_edge, d_perp)
        face_inradius[pid] = min_d_edge

    # Step 2: compute one uniform global truncation radius R_v per vertex so all
    # orthogonal kites stay strictly disjoint and strictly inside every face.
    r_vert = np.full(n_verts, math.inf, dtype=float)
    for ea, eb in edge_set:
        elen = float(np.linalg.norm(v_arr[eb] - v_arr[ea]))
        r_vert[ea] = min(r_vert[ea], 0.28 * elen)
        r_vert[eb] = min(r_vert[eb], 0.28 * elen)
    for pid, cyc in enumerate(face_cycles):
        for gv in cyc:
            phi = face_angles[(pid, gv)]
            tan_half = max(math.tan(0.5 * phi), 1e-6)
            r_vert[gv] = min(r_vert[gv], 0.55 * face_inradius[pid] / tan_half)

    # Characteristic patch width h_patch = 0.25 * mean(edge_lengths)
    edge_list_sorted = sorted(edge_set)
    edge_segments = tuple(
        (v_arr[ea].copy(), v_arr[eb].copy()) for ea, eb in edge_list_sorted
    )
    h_patch = float(
        0.25 * np.mean([float(np.linalg.norm(a - b)) for a, b in edge_segments])
    )
    seg_cap = (
        0.95 * h_patch if edge_max_seg_len is None else float(edge_max_seg_len)
    )

    # Step 3: decompose each face into orthogonal kites, 90-deg edge rectangles,
    # non-degenerate bridge quads, and subdivided central smooth quads.
    vert_face_data: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_verts)}
    edge_face_data: dict[tuple[int, int], list[dict[str, Any]]] = {}
    smooth_faces: list[tuple[VertexFace3D, np.ndarray]] = []
    face_width_by_edge: dict[tuple[int, int], list[tuple[float, int]]] = {}

    for pid, cyc in enumerate(face_cycles):
        m = len(cyc)
        n_out = face_normals[pid]
        f_ctr = np.mean(v_arr[list(cyc)], axis=0)
        c_pts: dict[int, np.ndarray] = {}
        h_kites: dict[int, float] = {}
        a_pts: dict[tuple[int, int], np.ndarray] = {}
        m_inward: dict[tuple[int, int], np.ndarray] = {}

        for loc in range(m):
            gv = cyc[loc]
            g_next = cyc[(loc + 1) % m]
            g_prev = cyc[(loc - 1) % m]
            t1 = v_arr[g_next] - v_arr[gv]
            t1 = t1 / float(np.linalg.norm(t1))
            t2 = v_arr[g_prev] - v_arr[gv]
            t2 = t2 / float(np.linalg.norm(t2))
            m1 = np.cross(n_out, t1)
            if float(np.dot(m1, f_ctr - v_arr[gv])) < 0.0:
                m1 = -m1
            m2 = np.cross(n_out, t2)
            if float(np.dot(m2, f_ctr - v_arr[gv])) < 0.0:
                m2 = -m2
            phi = face_angles[(pid, gv)]
            h_k = float(r_vert[gv]) * math.tan(0.5 * phi)
            a1 = v_arr[gv] + float(r_vert[gv]) * t1
            a2 = v_arr[gv] + float(r_vert[gv]) * t2
            c_pt = a1 + h_k * m1
            c_pts[loc] = c_pt
            h_kites[loc] = h_k
            a_pts[(loc, (loc + 1) % m)] = a1
            a_pts[(loc, (loc - 1) % m)] = a2
            m_inward[(loc, (loc + 1) % m)] = m1
            m_inward[(loc, (loc - 1) % m)] = m2
            vert_face_data[gv].append(
                {
                    "pid": pid,
                    "n_out": n_out.copy(),
                    "v_pt": v_arr[gv].copy(),
                    "r_v": float(r_vert[gv]),
                    "h_k": h_k,
                    "e1": (min(gv, g_next), max(gv, g_next)),
                    "t1": t1.copy(),
                    "m1": m1.copy(),
                    "e2": (min(gv, g_prev), max(gv, g_prev)),
                    "t2": t2.copy(),
                    "m2": m2.copy(),
                    "c_pt": c_pt.copy(),
                }
            )

        # Edge strips (exact 90-degree rectangles!) and smooth bridge quads
        for loc_a in range(m):
            loc_b = (loc_a + 1) % m
            ga, gb = cyc[loc_a], cyc[loc_b]
            ek = (min(ga, gb), max(ga, gb))
            la_c, lb_c = (loc_a, loc_b) if ga < gb else (loc_b, loc_a)
            pa = a_pts[(la_c, lb_c)]
            pb = a_pts[(lb_c, la_c)]
            m_in = m_inward[(la_c, lb_c)]
            h_a, h_b = h_kites[la_c], h_kites[lb_c]
            w_rect = 0.70 * min(h_a, h_b)
            qa_top = pa + w_rect * m_in
            qb_top = pb + w_rect * m_in
            e_face = _make_flat_bilinear_face(pa, qa_top, pb, qb_top, n_out, pid)
            edge_face_data.setdefault(ek, []).append(
                {
                    "pid": pid,
                    "n_out": n_out.copy(),
                    "face": e_face,
                    "pa": pa.copy(),
                    "pb": pb.copy(),
                    "m_in": m_in.copy(),
                    "w_rect": w_rect,
                }
            )
            face_width_by_edge.setdefault(ek, []).append((w_rect, pid))

            # Smooth bridge quad between edge rectangle and central face polygon
            seg_len = float(np.linalg.norm(pb - pa))
            n_br = max(1, math.ceil(seg_len / max(1.15 * seg_cap, 1e-12)))
            for va_b, vb_b in pairwise(np.linspace(0.0, 1.0, n_br + 1)):
                q00 = (1.0 - va_b) * qa_top + va_b * qb_top
                q01 = (1.0 - vb_b) * qa_top + vb_b * qb_top
                q10 = (1.0 - va_b) * c_pts[la_c] + va_b * c_pts[lb_c]
                q11 = (1.0 - vb_b) * c_pts[la_c] + vb_b * c_pts[lb_c]
                sf = _make_flat_bilinear_face(q00, q10, q01, q11, n_out, pid)
                smooth_faces.append((sf, 0.25 * (q00 + q10 + q01 + q11)))

        # Central smooth convex m-gon (c_pts[0..m-1]) tiled into m bilinear quads
        # around its centroid, splitting any large smooth quad 2x2.
        c_list = [c_pts[loc] for loc in range(m)]
        ctr_c = np.mean(np.vstack(c_list), axis=0)
        mids = [0.5 * (c_list[loc] + c_list[(loc + 1) % m]) for loc in range(m)]
        for loc in range(m):
            p00 = c_list[loc]
            p10 = mids[loc]
            p01 = mids[(loc - 1) % m]
            p11 = ctr_c
            f_raw = _make_flat_bilinear_face(p00, p10, p01, p11, n_out, pid)
            max_side = max(
                float(np.linalg.norm(p10 - p00)),
                float(np.linalg.norm(p11 - p01)),
                float(np.linalg.norm(p01 - p00)),
                float(np.linalg.norm(p11 - p10)),
            )
            if max_side > 0.90 * h_patch:
                n_split = 3 if max_side > 1.80 * h_patch else 2
                s_pts = np.linspace(0.0, 1.0, n_split + 1)
                for u0, u1 in pairwise(s_pts):
                    for v0, v1 in pairwise(s_pts):
                        b00 = f_raw.eval_fn(np.array([u0]), np.array([v0]))[0][0]
                        b10 = f_raw.eval_fn(np.array([u1]), np.array([v0]))[0][0]
                        b01 = f_raw.eval_fn(np.array([u0]), np.array([v1]))[0][0]
                        b11 = f_raw.eval_fn(np.array([u1]), np.array([v1]))[0][0]
                        sf = _make_flat_bilinear_face(b00, b10, b01, b11, n_out, pid)
                        smooth_faces.append((sf, 0.25 * (b00 + b10 + b01 + b11)))
            else:
                smooth_faces.append((f_raw, 0.25 * (p00 + p10 + p01 + p11)))

    # Step 4: assemble clusters + orthogonal-kite specs + diagnostics
    edge_dihedrals: dict[str, float] = {}
    edge_width_ratios: dict[str, float] = {}
    for ek, lst in sorted(face_width_by_edge.items()):
        (w0, pid0), (w1, pid1) = lst
        dih_deg = math.degrees(
            math.acos(
                float(
                    np.clip(
                        -np.dot(face_normals[pid0], face_normals[pid1]), -1.0, 1.0
                    )
                )
            )
        )
        edge_dihedrals[f"{ek[0]}-{ek[1]}"] = dih_deg
        edge_width_ratios[f"{ek[0]}-{ek[1]}"] = max(w0, w1) / min(w0, w1)

    clusters: list[VertexCluster3D] = []
    kite_specs: list[Any] = []

    # Vertex clusters (one per polyhedron vertex, all strictly scale-invariant!)
    for vi in range(n_verts):
        fdatas = vert_face_data[vi]
        kite_faces = tuple(
            _make_flat_bilinear_face(
                fd["v_pt"],
                fd["v_pt"] + fd["r_v"] * fd["t1"],
                fd["v_pt"] + fd["r_v"] * fd["t2"],
                fd["c_pt"],
                fd["n_out"],
                fd["pid"],
            )
            for fd in fdatas
        )
        clusters.append(
            VertexCluster3D(
                kind="vertex",
                faces=kite_faces,
                anchor=v_arr[vi].copy(),
                congruence_key=f"{name}_kite_v{vi}",
                scale_invariant=True,
            )
        )
        kite_specs.append({"kind": "kite_vertex", "fdatas": tuple(fdatas)})

    # Middle edge sub-clusters (exact 90-deg rectangles, seam-graded sub-segments!)
    for ek, lst in sorted(edge_face_data.items()):
        ed0, ed1 = lst[0], lst[1]
        pa, pb = ed0["pa"], ed0["pb"]
        seg_len = float(np.linalg.norm(pb - pa))
        v_breaks = _graded_edge_breaks(
            seg_len,
            float(r_vert[ek[0]]),
            float(r_vert[ek[1]]),
            seg_cap,
        )
        for _seg_i, (va_b, vb_b) in enumerate(pairwise(v_breaks)):
            pa_s = (1.0 - va_b) * pa + va_b * pb
            pb_s = (1.0 - vb_b) * pa + vb_b * pb
            sub_len = float(np.linalg.norm(pb_s - pa_s))
            f0_s = _make_flat_bilinear_face(
                pa_s,
                pa_s + ed0["w_rect"] * ed0["m_in"],
                pb_s,
                pb_s + ed0["w_rect"] * ed0["m_in"],
                ed0["n_out"],
                ed0["pid"],
            )
            f1_s = _make_flat_bilinear_face(
                pa_s,
                pa_s + ed1["w_rect"] * ed1["m_in"],
                pb_s,
                pb_s + ed1["w_rect"] * ed1["m_in"],
                ed1["n_out"],
                ed1["pid"],
            )
            clusters.append(
                VertexCluster3D(
                    kind="edge",
                    faces=(f0_s, f1_s),
                    anchor=0.5 * (pa_s + pb_s),
                    congruence_key=(
                        f"{name}_kite_e{ek[0]}_{ek[1]}_L{round(sub_len, 8)}"
                    ),
                    scale_invariant=False,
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

    # Smooth interior & bridge patches
    coarse_patches: list[SmoothCoarsePatch3D] = []
    for si, (sf, anchor_s) in enumerate(smooth_faces):
        clusters.append(
            VertexCluster3D(
                kind="smooth",
                faces=(sf,),
                anchor=anchor_s,
                congruence_key=f"{name}_kite_smooth_{si}",
                scale_invariant=True,
            )
        )
        kite_specs.append(None)
        coarse_patches.append(
            SmoothCoarsePatch3D(
                eval_fn=sf.eval_fn,
                p_coarse=p_coarse,
                plane_id=sf.plane_id,
            )
        )

    inward_v0 = centroid - v_arr[0]
    inward_v0 = inward_v0 / float(np.linalg.norm(inward_v0))
    near_target = v_arr[0] + float(near_vertex_distance) * inward_v0

    def _signed_dist(pts: np.ndarray) -> np.ndarray:
        p_in = np.atleast_2d(np.asarray(pts, dtype=float))
        sd_planes = np.max(
            np.stack(
                [(p_in - fp[None, :]) @ fn for fp, fn in face_planes], axis=-1
            ),
            axis=-1,
        )
        exact_u = _polyhedron_exact_distance_to_faces(p_in, triangles)
        return np.where(sd_planes <= 0.0, -exact_u, exact_u)

    ext_src = (
        centroid + np.array([-0.55, -0.45, -0.50], dtype=float)
        if exterior_source is None
        else np.asarray(exterior_source, dtype=float)
    )
    dom = RecursiveVertexDomain3D(
        name=name,
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches),
        interior_target=centroid.copy(),
        near_vertex_target=near_target,
        near_vertex_cluster_idx=0,
        exterior_source=ext_src,
        window_rho=1.5 * h_patch,
        edge_cuts=base_cuts,
    )
    meta: dict[str, Any] = {
        "matched": True,
        "partition_mode": "orthogonal_kite_two_stage",
        "vertex_truncation_radii": [float(r) for r in r_vert],
        "edge_dihedrals_deg": edge_dihedrals,
        "edge_width_ratios": edge_width_ratios,
        "max_width_ratio": max(edge_width_ratios.values()),
        "min_dihedral_deg": min(edge_dihedrals.values()),
        "max_dihedral_deg": max(edge_dihedrals.values()),
        "n_vertices": n_verts,
        "n_edges": len(edge_list_sorted),
        "n_faces": len(face_cycles),
        "grading_note": (
            "Exact orthogonal-kite vertex partition with uniform per-vertex "
            "truncation radii, 90-degree rectangular edge collars, and "
            "two-stage 2D-wedge residual-corrected edge compression."
        ),
    }
    if extra_metadata:
        meta.update(extra_metadata)
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=None,
        h_patch=h_patch,
        signed_distance_fn=_signed_dist,
        anchor_vertices=v_arr.copy(),
        edge_segments=edge_segments,
        face_planes=tuple(face_planes),
        metadata=meta,
        kite_cluster_specs=tuple(kite_specs),
    )
