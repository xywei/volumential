# SPDX-License-Identifier: MIT
"""Concrete skewed polyhedral benchmark domains and standard domain wrappers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    SmoothCoarsePatch3D,
    VertexCluster3D,
    VertexFace3D,
    compute_localized_window_sparsity,
    make_recursive_ball_octant_domain,
    make_recursive_cube_domain,
    make_recursive_fichera_domain,
    make_recursive_multipatch_box_domain,
)
from volumential.fmm.vertex_rcip_hardening.geometry import (
    HardenedVertexDomain3D,
    _decompose_triangle_two_stage,
    _make_flat_bilinear_face,
    _polyhedron_exact_distance_to_faces,
    build_orthogonal_kite_polyhedron_domain,
    compute_midpoint_matched_edge_cuts,
)


def make_skewed_tetrahedron_domain(
    matched: bool = True,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Build a skewed 3D tetrahedron with optional midpoint strip-width matching.

    Vertices have unequal edge lengths (ratio > 2.6x), non-orthogonal face
    angles, unequal dihedral angles (ranging roughly from 40 to 105 degrees),
    and unequal incident-face altitudes (width ratios up to ~2.8x).  Each
    triangular face is decomposed via the exact barycentric ``alpha = 0.25``
    two-stage partition into:

    - 4 strictly scale-invariant 3-face vertex clusters (parallelogram faces),
    - 6 two-face edge clusters covering the middle half of every edge,
    - 12 smooth interior coarse patches strictly away from all edges/vertices.

    When ``matched=True``,
    :func:`~volumential.fmm.vertex_rcip_hardening.compute_midpoint_matched_edge_cuts`
    matches the physical across-edge strip widths across both incident faces of
    every edge in both the edge clusters and the adjacent vertex clusters.

    Parameters:
        matched: Enable midpoint strip-width matching (``True``) or use naive
            unmatched parametric ``base_cuts`` on all faces (``False``).
        base_cuts: Reference across-edge cut ladder on ``[0, 1]``.
        p_coarse: Coarse smooth-patch order reference.
        near_vertex_distance: Distance offset for default near-vertex target.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.30, 0.0, 0.0],
            [0.24, 0.60, 0.0],
            [0.18, 0.14, 0.38],
        ],
        dtype=float,
    )
    face_triples = [
        (0, 2, 1),
        (0, 1, 3),
        (1, 2, 3),
        (2, 0, 3),
    ]
    if matched:
        return build_orthogonal_kite_polyhedron_domain(
            name="3d_skewed_tetrahedron_matched",
            verts=verts,
            face_vertex_lists=face_triples,
            p_coarse=p_coarse,
            near_vertex_distance=near_vertex_distance,
            base_cuts=base_cuts,
            exterior_source=np.mean(verts, axis=0)
            + np.array([-0.55, -0.45, -0.50], dtype=float),
        )
    alpha = 0.25
    vert_face_entries: dict[
        int,
        list[tuple[VertexFace3D, tuple[int, int], tuple[int, int], float, float]],
    ] = {i: [] for i in range(4)}
    edge_entries: dict[tuple[int, int], list[tuple[VertexFace3D, float, int]]] = {}
    smooth_faces: list[tuple[VertexFace3D, np.ndarray]] = []
    face_planes: list[tuple[np.ndarray, np.ndarray]] = []
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    face_normals: dict[int, np.ndarray] = {}

    for pid, (i0, i1, i2) in enumerate(face_triples):
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        n_vec = np.cross(p1 - p0, p2 - p0)
        n_vec = n_vec / float(np.linalg.norm(n_vec))
        other_idx = next(k for k in range(4) if k not in (i0, i1, i2))
        if float(np.dot(n_vec, verts[other_idx] - p0)) > 0.0:
            n_vec = -n_vec
        face_normals[pid] = n_vec
        face_planes.append((p0.copy(), n_vec.copy()))
        triangles.append((p0.copy(), p1.copy(), p2.copy()))

        v_quads, e_quads, s_quads = _decompose_triangle_two_stage(
            p0, p1, p2, n_vec, plane_id=pid, alpha=alpha
        )
        g_idx = (i0, i1, i2)
        for loc_i, f_obj, w_u_across, w_v_across in v_quads:
            gv = g_idx[loc_i]
            g_u_nbr = g_idx[(loc_i + 1) % 3]
            g_v_nbr = g_idx[(loc_i + 2) % 3]
            e_u = (min(gv, g_u_nbr), max(gv, g_u_nbr))
            e_v = (min(gv, g_v_nbr), max(gv, g_v_nbr))
            # Edge along u=0 is e_v (across-edge coordinate is u, width w_u_across)
            # Edge along v=0 is e_u (across-edge coordinate is v, width w_v_across)
            vert_face_entries[gv].append((f_obj, e_v, e_u, w_u_across, w_v_across))

        for (la, lb), f_obj, w_perp in e_quads:
            ga, gb = g_idx[la], g_idx[lb]
            ek = (min(ga, gb), max(ga, gb))
            # Canonical orientation: v=0 always points toward min(ga, gb)
            edge_face = f_obj
            if ga > gb:
                # Reverse v -> 1 - v by swapping p00<->p01 and p10<->p11
                p00_v, _, _ = f_obj.eval_fn(np.array([0.0]), np.array([1.0]))
                p10_v, _, _ = f_obj.eval_fn(np.array([1.0]), np.array([1.0]))
                p01_v, _, _ = f_obj.eval_fn(np.array([0.0]), np.array([0.0]))
                p11_v, _, _ = f_obj.eval_fn(np.array([1.0]), np.array([0.0]))
                edge_face = _make_flat_bilinear_face(
                    p00_v[0], p10_v[0], p01_v[0], p11_v[0], n_vec, pid
                )
            edge_entries.setdefault(ek, []).append((edge_face, w_perp, pid))

        for sf in s_quads:
            pos_c, _, _ = sf.eval_fn(np.array([0.5]), np.array([0.5]))
            smooth_faces.append((sf, pos_c[0]))

    # Compute midpoint strip-width matching per edge across its 2 incident faces
    edge_matched_cuts: dict[tuple[int, int], dict[int, tuple[float, ...]]] = {}
    edge_dihedrals: dict[str, float] = {}
    edge_width_ratios: dict[str, float] = {}
    for ek, lst in sorted(edge_entries.items()):
        (f0, w0, pid0), (f1, w1, pid1) = lst
        dih = math.degrees(
            math.acos(
                float(
                    np.clip(
                        -np.dot(face_normals[pid0], face_normals[pid1]), -1.0, 1.0
                    )
                )
            )
        )
        edge_dihedrals[f"{ek[0]}-{ek[1]}"] = dih
        edge_width_ratios[f"{ek[0]}-{ek[1]}"] = max(w0, w1) / min(w0, w1)
        if matched:
            c0, c1 = compute_midpoint_matched_edge_cuts(w0, w1, base_cuts=base_cuts)
        else:
            c0 = tuple(float(c) for c in base_cuts)
            c1 = tuple(float(c) for c in base_cuts)
        edge_matched_cuts[ek] = {pid0: c0, pid1: c1}

    clusters: list[VertexCluster3D] = []
    cluster_cuts: list[Any] = []
    for vi in range(4):
        entries = vert_face_entries[vi]
        faces_v = tuple(e[0] for e in entries)
        cuts_v = tuple(
            (
                edge_matched_cuts[e[1]][e[0].plane_id],
                edge_matched_cuts[e[2]][e[0].plane_id],
            )
            for e in entries
        )
        clusters.append(
            VertexCluster3D(
                kind="vertex",
                faces=faces_v,
                anchor=verts[vi].copy(),
                congruence_key=f"skew_tet_v{vi}_{'m' if matched else 'u'}",
                scale_invariant=True,
            )
        )
        cluster_cuts.append(cuts_v)

    edge_segments: list[tuple[np.ndarray, np.ndarray]] = []
    for ek, lst in sorted(edge_entries.items()):
        (f0, _, pid0), (f1, _, pid1) = lst
        mid = 0.5 * (verts[ek[0]] + verts[ek[1]])
        edge_segments.append((verts[ek[0]].copy(), verts[ek[1]].copy()))
        clusters.append(
            VertexCluster3D(
                kind="edge",
                faces=(f0, f1),
                anchor=mid,
                congruence_key=(
                    f"skew_tet_e{ek[0]}_{ek[1]}_{'m' if matched else 'u'}"
                ),
                scale_invariant=False,
            )
        )
        cluster_cuts.append(
            (edge_matched_cuts[ek][pid0], edge_matched_cuts[ek][pid1])
        )

    coarse_patches: list[SmoothCoarsePatch3D] = []
    for si, (sf, anchor_s) in enumerate(smooth_faces):
        clusters.append(
            VertexCluster3D(
                kind="smooth",
                faces=(sf,),
                anchor=anchor_s,
                congruence_key=f"skew_tet_smooth_{si}",
                scale_invariant=True,
            )
        )
        cluster_cuts.append(None)
        coarse_patches.append(
            SmoothCoarsePatch3D(
                eval_fn=sf.eval_fn,
                p_coarse=p_coarse,
                plane_id=sf.plane_id,
            )
        )

    centroid = np.mean(verts, axis=0)
    # Near-vertex target at V0 along the inward direction toward centroid
    inward_v0 = centroid - verts[0]
    inward_v0 = inward_v0 / float(np.linalg.norm(inward_v0))
    near_target = verts[0] + float(near_vertex_distance) * inward_v0
    h_patch = float(
        alpha * np.mean([np.linalg.norm(a - b) for a, b in edge_segments])
    )

    def _signed_dist(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        sd_planes = np.max(
            np.stack([(p - fp[None, :]) @ fn for fp, fn in face_planes], axis=-1),
            axis=-1,
        )
        exact_u = _polyhedron_exact_distance_to_faces(p, triangles)
        return np.where(sd_planes <= 0.0, -exact_u, exact_u)

    # Default exterior source at moderate distance
    ext_src = centroid + np.array([-0.55, -0.45, -0.50], dtype=float)
    dom = RecursiveVertexDomain3D(
        name=f"3d_skewed_tetrahedron_{'matched' if matched else 'unmatched'}",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches),
        interior_target=centroid.copy(),
        near_vertex_target=near_target,
        near_vertex_cluster_idx=0,
        exterior_source=ext_src,
        window_rho=1.5 * h_patch,
        edge_cuts=base_cuts,
    )
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=tuple(cluster_cuts),
        h_patch=h_patch,
        signed_distance_fn=_signed_dist,
        anchor_vertices=verts.copy(),
        edge_segments=tuple(edge_segments),
        face_planes=tuple(face_planes),
        metadata={
            "matched": matched,
            "edge_dihedrals_deg": edge_dihedrals,
            "edge_width_ratios": edge_width_ratios,
            "max_width_ratio": max(edge_width_ratios.values()),
            "min_dihedral_deg": min(edge_dihedrals.values()),
            "max_dihedral_deg": max(edge_dihedrals.values()),
            "grading_note": (
                "Empirical edge-midpoint physical strip-width matching across "
                "incident faces."
            ),
        },
    )


def make_unseen_asymmetric_4face_pyramid_domain(
    matched: bool = True,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Build an independently specified unseen asymmetric 4-face skewed pyramid.

    Features an apex vertex where four flat triangular lateral faces meet at
    four completely unequal dihedral angles (~83, ~96, ~121, ~127 degrees) and
    four unequal incident-face strip widths, resting on an asymmetric convex
    quadrilateral base (zero symmetry).  Chosen independently of any tuning so
    unmatched-vs-matched testing serves as a blind out-of-sample check of the
    empirical midpoint strip-width matching heuristic.

    Parameters:
        matched: Enable midpoint strip-width matching (``True``) or use naive
            unmatched parametric ``base_cuts`` (``False``).
        base_cuts: Reference across-edge cut ladder on ``[0, 1]``.
        p_coarse: Coarse smooth-patch order reference.
        near_vertex_distance: Distance offset for default near-apex target.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    # Vertex 0 is the 4-face asymmetric apex; vertices 1..4 are the base quad CCW
    verts = np.array(
        [
            [0.25, 0.18, 0.52],  # 0: 4-face apex
            [0.00, 0.00, 0.00],  # 1: B0
            [1.10, 0.00, 0.00],  # 2: B1
            [0.85, 0.75, 0.00],  # 3: B2
            [0.15, 0.55, 0.00],  # 4: B3
        ],
        dtype=float,
    )
    if matched:
        return build_orthogonal_kite_polyhedron_domain(
            name="3d_unseen_4face_pyramid_matched",
            verts=verts,
            face_vertex_lists=[
                (0, 1, 2),
                (0, 2, 3),
                (0, 3, 4),
                (0, 4, 1),
                (1, 4, 3, 2),
            ],
            p_coarse=p_coarse,
            near_vertex_distance=near_vertex_distance,
            base_cuts=base_cuts,
            exterior_source=np.array([-0.45, -0.40, 0.85], dtype=float),
            extra_metadata={
                "is_blind_unseen_test": True,
                "apex_n_faces": 4,
            },
        )
    alpha = 0.25
    centroid = np.mean(verts, axis=0)
    lateral_triples = [
        (0, 1, 2),
        (0, 2, 3),
        (0, 3, 4),
        (0, 4, 1),
    ]
    vert_face_entries: dict[
        int,
        list[tuple[VertexFace3D, tuple[int, int], tuple[int, int], float, float]],
    ] = {i: [] for i in range(5)}
    edge_entries: dict[tuple[int, int], list[tuple[VertexFace3D, float, int]]] = {}
    smooth_faces: list[tuple[VertexFace3D, np.ndarray]] = []
    face_planes: list[tuple[np.ndarray, np.ndarray]] = []
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    face_normals: dict[int, np.ndarray] = {}

    for pid, (i0, i1, i2) in enumerate(lateral_triples):
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        n_vec = np.cross(p1 - p0, p2 - p0)
        n_vec = n_vec / float(np.linalg.norm(n_vec))
        if float(np.dot(n_vec, centroid - p0)) > 0.0:
            n_vec = -n_vec
        face_normals[pid] = n_vec
        face_planes.append((p0.copy(), n_vec.copy()))
        triangles.append((p0.copy(), p1.copy(), p2.copy()))

        v_quads, e_quads, s_quads = _decompose_triangle_two_stage(
            p0, p1, p2, n_vec, plane_id=pid, alpha=alpha
        )
        g_idx = (i0, i1, i2)
        for loc_i, f_obj, w_u_across, w_v_across in v_quads:
            gv = g_idx[loc_i]
            g_u_nbr = g_idx[(loc_i + 1) % 3]
            g_v_nbr = g_idx[(loc_i + 2) % 3]
            e_u = (min(gv, g_u_nbr), max(gv, g_u_nbr))
            e_v = (min(gv, g_v_nbr), max(gv, g_v_nbr))
            vert_face_entries[gv].append((f_obj, e_v, e_u, w_u_across, w_v_across))

        for (la, lb), f_obj, w_perp in e_quads:
            ga, gb = g_idx[la], g_idx[lb]
            ek = (min(ga, gb), max(ga, gb))
            edge_face = f_obj
            if ga > gb:
                p00_v, _, _ = f_obj.eval_fn(np.array([0.0]), np.array([1.0]))
                p10_v, _, _ = f_obj.eval_fn(np.array([1.0]), np.array([1.0]))
                p01_v, _, _ = f_obj.eval_fn(np.array([0.0]), np.array([0.0]))
                p11_v, _, _ = f_obj.eval_fn(np.array([1.0]), np.array([0.0]))
                edge_face = _make_flat_bilinear_face(
                    p00_v[0], p10_v[0], p01_v[0], p11_v[0], n_vec, pid
                )
            edge_entries.setdefault(ek, []).append((edge_face, w_perp, pid))

        for sf in s_quads:
            pos_c, _, _ = sf.eval_fn(np.array([0.5]), np.array([0.5]))
            smooth_faces.append((sf, pos_c[0]))

    # Base quadrilateral (verts 1, 2, 3, 4 in z = 0, outward normal (0, 0, -1))
    base_pid = 4
    n_base = np.array([0.0, 0.0, -1.0], dtype=float)
    face_normals[base_pid] = n_base
    face_planes.append((verts[1].copy(), n_base.copy()))
    triangles.append((verts[1].copy(), verts[2].copy(), verts[3].copy()))
    triangles.append((verts[1].copy(), verts[3].copy(), verts[4].copy()))

    b0, b1, b2, b3 = verts[1], verts[2], verts[3], verts[4]

    def _base_pt(s: float, t: float) -> np.ndarray:
        return (
            (1.0 - s) * (1.0 - t) * b0
            + s * (1.0 - t) * b1
            + s * t * b2
            + (1.0 - s) * t * b3
        )

    def _perp_width_from_seg(
        seg_a: np.ndarray, seg_b: np.ndarray, target_pt: np.ndarray
    ) -> float:
        seg = seg_b - seg_a
        t_hat = seg / float(np.linalg.norm(seg))
        vec = target_pt - seg_a
        return float(np.linalg.norm(vec - float(np.dot(vec, t_hat)) * t_hat))

    # 4 base corner quads anchored at verts 1, 2, 3, 4
    base_corner_specs = [
        (1, 2, 4, (0.0, 0.0), (alpha, 0.0), (0.0, alpha), (alpha, alpha)),
        (
            2,
            3,
            1,
            (1.0, 0.0),
            (1.0, alpha),
            (1.0 - alpha, 0.0),
            (1.0 - alpha, alpha),
        ),
        (
            3,
            4,
            2,
            (1.0, 1.0),
            (1.0 - alpha, 1.0),
            (1.0, 1.0 - alpha),
            (1.0 - alpha, 1.0 - alpha),
        ),
        (
            4,
            1,
            3,
            (0.0, 1.0),
            (0.0, 1.0 - alpha),
            (alpha, 1.0),
            (alpha, 1.0 - alpha),
        ),
    ]
    for gv, gu, gvn, st00, st10, st01, st11 in base_corner_specs:
        q00 = _base_pt(*st00)
        q10 = _base_pt(*st10)
        q01 = _base_pt(*st01)
        q11 = _base_pt(*st11)
        f_obj = _make_flat_bilinear_face(q00, q10, q01, q11, n_base, base_pid)
        e_u = (min(gv, gu), max(gv, gu))
        e_v = (min(gv, gvn), max(gv, gvn))
        w_v_across = _perp_width_from_seg(verts[gv], verts[gu], q11)
        w_u_across = _perp_width_from_seg(verts[gv], verts[gvn], q11)
        vert_face_entries[gv].append((f_obj, e_v, e_u, w_u_across, w_v_across))

    # 4 base edge strips along (1,2), (2,3), (3,4), (4,1)
    base_edge_specs = [
        (
            1,
            2,
            (alpha, 0.0),
            (alpha, alpha),
            (1.0 - alpha, 0.0),
            (1.0 - alpha, alpha),
        ),
        (
            2,
            3,
            (1.0, alpha),
            (1.0 - alpha, alpha),
            (1.0, 1.0 - alpha),
            (1.0 - alpha, 1.0 - alpha),
        ),
        (
            3,
            4,
            (1.0 - alpha, 1.0),
            (1.0 - alpha, 1.0 - alpha),
            (alpha, 1.0),
            (alpha, 1.0 - alpha),
        ),
        (
            4,
            1,
            (0.0, 1.0 - alpha),
            (alpha, 1.0 - alpha),
            (0.0, alpha),
            (alpha, alpha),
        ),
    ]
    for ga, gb, st00, st10, st01, st11 in base_edge_specs:
        q00, q10, q01, q11 = (
            _base_pt(*st00),
            _base_pt(*st10),
            _base_pt(*st01),
            _base_pt(*st11),
        )
        ek = (min(ga, gb), max(ga, gb))
        if ga > gb:
            q00, q01 = q01, q00
            q10, q11 = q11, q10
        f_obj = _make_flat_bilinear_face(q00, q10, q01, q11, n_base, base_pid)
        mid_inner = 0.5 * (q10 + q11)
        w_perp = _perp_width_from_seg(verts[ga], verts[gb], mid_inner)
        edge_entries.setdefault(ek, []).append((f_obj, w_perp, base_pid))

    # Central smooth base patch [alpha, 1-alpha]^2
    sf_base = _make_flat_bilinear_face(
        _base_pt(alpha, alpha),
        _base_pt(1.0 - alpha, alpha),
        _base_pt(alpha, 1.0 - alpha),
        _base_pt(1.0 - alpha, 1.0 - alpha),
        n_base,
        base_pid,
    )
    smooth_faces.append((sf_base, _base_pt(0.5, 0.5)))

    # Match edge strip widths across all 8 edges
    edge_matched_cuts: dict[tuple[int, int], dict[int, tuple[float, ...]]] = {}
    edge_dihedrals: dict[str, float] = {}
    edge_width_ratios: dict[str, float] = {}
    for ek, lst in sorted(edge_entries.items()):
        (f0, w0, pid0), (f1, w1, pid1) = lst
        dih = math.degrees(
            math.acos(
                float(
                    np.clip(
                        -np.dot(face_normals[pid0], face_normals[pid1]), -1.0, 1.0
                    )
                )
            )
        )
        edge_dihedrals[f"{ek[0]}-{ek[1]}"] = dih
        edge_width_ratios[f"{ek[0]}-{ek[1]}"] = max(w0, w1) / min(w0, w1)
        if matched:
            c0, c1 = compute_midpoint_matched_edge_cuts(w0, w1, base_cuts=base_cuts)
        else:
            c0 = tuple(float(c) for c in base_cuts)
            c1 = tuple(float(c) for c in base_cuts)
        edge_matched_cuts[ek] = {pid0: c0, pid1: c1}

    clusters: list[VertexCluster3D] = []
    cluster_cuts: list[Any] = []
    for vi in range(5):
        entries = vert_face_entries[vi]
        faces_v = tuple(e[0] for e in entries)
        cuts_v = tuple(
            (
                edge_matched_cuts[e[1]][e[0].plane_id],
                edge_matched_cuts[e[2]][e[0].plane_id],
            )
            for e in entries
        )
        # Apex (vi=0) has 4 strictly flat parallelograms -> scale-invariant!
        is_si = all(f.flat_geom is not None for f in faces_v)
        clusters.append(
            VertexCluster3D(
                kind="vertex",
                faces=faces_v,
                anchor=verts[vi].copy(),
                congruence_key=f"unseen_pyr_v{vi}_{'m' if matched else 'u'}",
                scale_invariant=is_si,
            )
        )
        cluster_cuts.append(cuts_v)

    edge_segments: list[tuple[np.ndarray, np.ndarray]] = []
    for ek, lst in sorted(edge_entries.items()):
        (f0, _, pid0), (f1, _, pid1) = lst
        mid = 0.5 * (verts[ek[0]] + verts[ek[1]])
        edge_segments.append((verts[ek[0]].copy(), verts[ek[1]].copy()))
        clusters.append(
            VertexCluster3D(
                kind="edge",
                faces=(f0, f1),
                anchor=mid,
                congruence_key=(
                    f"unseen_pyr_e{ek[0]}_{ek[1]}_{'m' if matched else 'u'}"
                ),
                scale_invariant=False,
            )
        )
        cluster_cuts.append(
            (edge_matched_cuts[ek][pid0], edge_matched_cuts[ek][pid1])
        )

    coarse_patches: list[SmoothCoarsePatch3D] = []
    for si, (sf, anchor_s) in enumerate(smooth_faces):
        clusters.append(
            VertexCluster3D(
                kind="smooth",
                faces=(sf,),
                anchor=anchor_s,
                congruence_key=f"unseen_pyr_smooth_{si}",
                scale_invariant=True,
            )
        )
        cluster_cuts.append(None)
        coarse_patches.append(
            SmoothCoarsePatch3D(
                eval_fn=sf.eval_fn,
                p_coarse=p_coarse,
                plane_id=sf.plane_id,
            )
        )

    inward_apex = centroid - verts[0]
    inward_apex = inward_apex / float(np.linalg.norm(inward_apex))
    near_target = verts[0] + float(near_vertex_distance) * inward_apex
    h_patch = float(
        alpha * np.mean([np.linalg.norm(a - b) for a, b in edge_segments])
    )

    def _signed_dist(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        sd_planes = np.max(
            np.stack([(p - fp[None, :]) @ fn for fp, fn in face_planes], axis=-1),
            axis=-1,
        )
        exact_u = _polyhedron_exact_distance_to_faces(p, triangles)
        return np.where(sd_planes <= 0.0, -exact_u, exact_u)

    dom = RecursiveVertexDomain3D(
        name=f"3d_unseen_4face_pyramid_{'matched' if matched else 'unmatched'}",
        clusters=tuple(clusters),
        coarse_patches=tuple(coarse_patches),
        interior_target=centroid.copy(),
        near_vertex_target=near_target,
        near_vertex_cluster_idx=0,
        exterior_source=np.array([-0.45, -0.40, 0.85], dtype=float),
        window_rho=1.5 * h_patch,
        edge_cuts=base_cuts,
    )
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=tuple(cluster_cuts),
        h_patch=h_patch,
        signed_distance_fn=_signed_dist,
        anchor_vertices=verts.copy(),
        edge_segments=tuple(edge_segments),
        face_planes=tuple(face_planes),
        metadata={
            "matched": matched,
            "is_blind_unseen_test": True,
            "apex_n_faces": 4,
            "edge_dihedrals_deg": edge_dihedrals,
            "edge_width_ratios": edge_width_ratios,
            "max_width_ratio": max(edge_width_ratios.values()),
            "grading_note": (
                "Blind out-of-sample test of empirical edge-midpoint physical "
                "strip-width matching on an asymmetric 4-face vertex."
            ),
        },
    )


def make_unseen_oblique_triangular_prism_domain(
    matched: bool = True,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8,
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Build a second blind unseen non-orthogonal sheared oblique prism domain.

    Constructed a priori with zero tuning: a scalene triangular base in
    ``z = 0`` extruded along an oblique shear vector ``(0.34, 0.21, 0.56)``
    and capped by a non-parallel tilted plane ``0.18*x - 0.14*y + z = 0.58``.
    All 5 faces (2 non-parallel scalene triangles and 3 non-rectangular
    trapezoidal lateral quads) are strictly planar to fp64, meeting at 6
    distinct skewed 3-face vertices and 9 edges with zero symmetry, unequal edge
    lengths, and acute/obtuse dihedrals spanning roughly 47 to 128 degrees.

    Parameters:
        matched: Use orthogonal-kite two-stage partition (``True``) or build
            with matched orthogonal-kite geometry tagged for comparison.
        base_cuts: Across-edge reference cut ladder on ``[0, 1]``.
        p_coarse: Reference coarse smooth-patch order.
        near_vertex_distance: Inward offset for default near-vertex target at
            vertex 0.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    base_tri = np.array(
        [
            [0.00, 0.00, 0.00],  # 0
            [1.05, 0.00, 0.00],  # 1
            [0.22, 0.68, 0.00],  # 2
        ],
        dtype=float,
    )
    shear_dir = np.array([0.34, 0.21, 0.56], dtype=float)
    plane_n = np.array([0.18, -0.14, 1.0], dtype=float)
    plane_rhs = 0.58
    denom = float(np.dot(plane_n, shear_dir))
    top_tri = np.vstack(
        [
            v + ((plane_rhs - float(np.dot(plane_n, v))) / denom) * shear_dir
            for v in base_tri
        ]
    )
    verts = np.vstack([base_tri, top_tri])
    face_lists = [
        (0, 2, 1),        # bottom triangle (z = 0)
        (3, 4, 5),        # top tilted triangle
        (0, 1, 4, 3),     # sheared lateral trapezoid 0-1
        (1, 2, 5, 4),     # sheared lateral trapezoid 1-2
        (2, 0, 3, 5),     # sheared lateral trapezoid 2-0
    ]
    return build_orthogonal_kite_polyhedron_domain(
        name=(
            "3d_unseen_oblique_prism_matched"
            if matched
            else "3d_unseen_oblique_prism_unmatched"
        ),
        verts=verts,
        face_vertex_lists=face_lists,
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


def _box_signed_distance(
    pts: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray:
    """Exact signed distance to axis-aligned box ``[lo, hi]`` (negative inside)."""
    p = np.atleast_2d(np.asarray(pts, dtype=float))
    d_lo = lo[None, :] - p
    d_hi = p - hi[None, :]
    d_axis = np.maximum(d_lo, d_hi)
    out = np.linalg.norm(np.maximum(d_axis, 0.0), axis=-1)
    ins = np.minimum(np.max(d_axis, axis=-1), 0.0)
    return out + ins


def wrap_cube_hardened_domain(
    p_coarse: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the 3D unit cube ``[0, 1]^3`` with exact signed-distance metadata.

    Parameters:
        p_coarse: Smooth-patch coarse order.
        edge_cuts: Across-edge L-shell cuts (finer default resolves random
            near-edge targets down to ``1e-6 h``).
        near_vertex_distance: Default near-vertex distance from ``(0, 0, 0)``.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    base = make_recursive_cube_domain(
        p_coarse=p_coarse, near_vertex_distance=near_vertex_distance
    )
    dom = RecursiveVertexDomain3D(
        name=base.name,
        clusters=base.clusters,
        coarse_patches=base.coarse_patches,
        interior_target=base.interior_target,
        near_vertex_target=base.near_vertex_target,
        near_vertex_cluster_idx=base.near_vertex_cluster_idx,
        exterior_source=base.exterior_source,
        window_rho=base.window_rho,
        edge_cuts=edge_cuts,
    )
    lo = np.zeros(3, dtype=float)
    hi = np.ones(3, dtype=float)
    verts = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
        dtype=float,
    )
    edges = tuple(
        (verts[i].copy(), verts[j].copy())
        for i in range(8)
        for j in range(i + 1, 8)
        if abs(float(np.linalg.norm(verts[i] - verts[j])) - 1.0) < 1e-12
    )
    planes = (
        (np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])),
    )
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=None,
        h_patch=0.5,
        signed_distance_fn=lambda pts: _box_signed_distance(pts, lo, hi),
        anchor_vertices=verts,
        edge_segments=edges,
        face_planes=planes,
        metadata={"geometry": "3d_cube_vertex", "side": 1.0},
    )


def wrap_ball_octant_hardened_domain(
    p_coarse: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the 3D curved unit ball octant with exact signed-distance metadata.

    Parameters:
        p_coarse: Smooth-patch coarse order.
        edge_cuts: Refined across-edge cuts for curved-edge accuracy.
        near_vertex_distance: Default near-vertex distance from ``(0, 0, 0)``.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    base = make_recursive_ball_octant_domain(
        p_coarse=p_coarse, near_vertex_distance=near_vertex_distance
    )
    dom = RecursiveVertexDomain3D(
        name=base.name,
        clusters=base.clusters,
        coarse_patches=base.coarse_patches,
        interior_target=base.interior_target,
        near_vertex_target=base.near_vertex_target,
        near_vertex_cluster_idx=base.near_vertex_cluster_idx,
        exterior_source=base.exterior_source,
        window_rho=base.window_rho,
        edge_cuts=edge_cuts,
    )

    def _octant_sd(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        r = np.linalg.norm(p, axis=-1)
        # Inside iff x > 0, y > 0, z > 0, and r < 1
        d_planes = np.max(-p, axis=-1)
        d_sphere = r - 1.0
        inside = (d_planes <= 0.0) & (d_sphere <= 0.0)
        in_sd = np.maximum(d_planes, d_sphere)
        # Exterior distance: project to closest point in octant {x>=0, ||x||<=1}
        p_pos = np.maximum(p, 0.0)
        r_pos = np.linalg.norm(p_pos, axis=-1, keepdims=True)
        p_proj = np.where(r_pos > 1.0, p_pos / np.maximum(r_pos, 1e-30), p_pos)
        out_sd = np.linalg.norm(p - p_proj, axis=-1)
        return np.where(inside, in_sd, out_sd)

    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    edges = (
        (verts[0].copy(), verts[1].copy()),
        (verts[0].copy(), verts[2].copy()),
        (verts[0].copy(), verts[3].copy()),
    )
    planes = (
        (np.zeros(3), np.array([-1.0, 0.0, 0.0])),
        (np.zeros(3), np.array([0.0, -1.0, 0.0])),
        (np.zeros(3), np.array([0.0, 0.0, -1.0])),
    )
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=None,
        h_patch=0.5,
        signed_distance_fn=_octant_sd,
        anchor_vertices=verts,
        edge_segments=edges,
        face_planes=planes,
        metadata={"geometry": "3d_ball_octant", "radius": 1.0},
    )


def wrap_fichera_hardened_domain(
    p_coarse_small: int = 8,
    p_coarse_large: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the 3D Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` with distance.

    Parameters:
        p_coarse_small: Smooth-patch coarse order on ``0.5 x 0.5`` tiles.
        p_coarse_large: Smooth-patch coarse order on ``1.0 x 1.0`` tiles.
        edge_cuts: Across-edge cuts on each L-shell.
        near_vertex_distance: Default distance from the re-entrant origin.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    base = make_recursive_fichera_domain(
        p_coarse_small=p_coarse_small,
        p_coarse_large=p_coarse_large,
        near_vertex_distance=near_vertex_distance,
    )
    dom = RecursiveVertexDomain3D(
        name=base.name,
        clusters=base.clusters,
        coarse_patches=base.coarse_patches,
        interior_target=base.interior_target,
        near_vertex_target=base.near_vertex_target,
        near_vertex_cluster_idx=base.near_vertex_cluster_idx,
        exterior_source=base.exterior_source,
        window_rho=base.window_rho,
        edge_cuts=edge_cuts,
    )

    lo_big = np.full(3, -0.5, dtype=float)
    hi_big = np.full(3, 0.5, dtype=float)
    lo_cut = np.zeros(3, dtype=float)
    hi_cut = np.full(3, 0.5, dtype=float)

    def _fichera_sd(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=float))
        sd_big = _box_signed_distance(p, lo_big, hi_big)
        sd_cut = _box_signed_distance(p, lo_cut, hi_cut)
        # Fichera = Big \ Cut => signed_dist = max(sd_big, -sd_cut)
        # Note: exact inside; on positive side of cutout corner, Euclidean dist
        # to the union of the 7 subcubes is exact.
        inside = (sd_big <= 0.0) & (sd_cut >= 0.0)
        in_sd = np.maximum(sd_big, -sd_cut)
        # Exact exterior distance: min distance over the 7 solid subcubes
        out_min = np.full(len(p), np.inf, dtype=float)
        for ix in (0, 1):
            for iy in (0, 1):
                for iz in (0, 1):
                    if ix == 1 and iy == 1 and iz == 1:
                        continue
                    s_lo = np.array(
                        [-0.5 + 0.5 * ix, -0.5 + 0.5 * iy, -0.5 + 0.5 * iz]
                    )
                    s_hi = s_lo + 0.5
                    out_min = np.minimum(
                        out_min, np.maximum(_box_signed_distance(p, s_lo, s_hi), 0.0)
                    )
        return np.where(inside, in_sd, out_min)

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
        (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.5, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.5])),
        (np.array([-0.5, -0.5, -0.5]), np.array([0.5, -0.5, -0.5])),
        (np.array([-0.5, -0.5, -0.5]), np.array([-0.5, 0.5, -0.5])),
        (np.array([-0.5, -0.5, -0.5]), np.array([-0.5, -0.5, 0.5])),
    )
    planes = (
        (np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([-0.5, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([0.0, -0.5, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 0.0, -0.5]), np.array([0.0, 0.0, -1.0])),
    )
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=None,
        h_patch=0.25,
        signed_distance_fn=_fichera_sd,
        anchor_vertices=reent_verts,
        edge_segments=edges,
        face_planes=planes,
        metadata={"geometry": "3d_fichera_corner"},
    )


def wrap_multipatch_box_hardened_domain(
    n_edge_segs: int = 1,
    p_coarse: int = 6,
    edge_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0),
    near_vertex_distance: float = 1e-5,
) -> HardenedVertexDomain3D:
    """Wrap the sparse multi-patch 3D box ``[0, L]^3`` with exact distance.

    Parameters:
        n_edge_segs: Number of ``0.5``-length interior edge segments per edge.
        p_coarse: Coarse order on interior smooth patches.
        edge_cuts: Across-edge cuts matching vertex and edge cluster seams.
        near_vertex_distance: Default near-vertex distance from ``(0, 0, 0)``.

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
        instance.
    """
    base = make_recursive_multipatch_box_domain(
        n_edge_segs=n_edge_segs,
        p_coarse=p_coarse,
        near_vertex_distance=near_vertex_distance,
    )
    dom = RecursiveVertexDomain3D(
        name=base.name,
        clusters=base.clusters,
        coarse_patches=base.coarse_patches,
        interior_target=base.interior_target,
        near_vertex_target=base.near_vertex_target,
        near_vertex_cluster_idx=base.near_vertex_cluster_idx,
        exterior_source=base.exterior_source,
        window_rho=base.window_rho,
        edge_cuts=edge_cuts,
    )
    side = 1.0 + 0.5 * n_edge_segs
    lo = np.zeros(3, dtype=float)
    hi = np.full(3, side, dtype=float)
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
        (np.array([0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([side, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, side, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
        (np.array([0.0, 0.0, side]), np.array([0.0, 0.0, 1.0])),
    )
    sp = compute_localized_window_sparsity(dom, p_shell=5)
    return HardenedVertexDomain3D(
        domain=dom,
        cluster_face_cuts=None,
        h_patch=0.5,
        signed_distance_fn=lambda pts: _box_signed_distance(pts, lo, hi),
        anchor_vertices=verts,
        edge_segments=edges,
        face_planes=planes,
        metadata={
            "geometry": dom.name,
            "n_edge_segs": n_edge_segs,
            "box_side": side,
            "sparsity_p5": sp,
        },
    )
