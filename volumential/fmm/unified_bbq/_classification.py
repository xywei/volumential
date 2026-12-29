# SPDX-License-Identifier: MIT
"""Automatic geometric feature classification (smooth / edge / vertex)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    SphericalLens3D,
    VariableDihedralRidge3D,
)
from volumential.fmm.unified_bbq._patches import (
    FeatureClass,
    GeometryInput,
    GeometryKind,
)
from volumential.fmm.vertex_rcip_hardening import (
    HardenedVertexDomain3D,
)


# ---------------------------------------------------------------------------
# 2. Automatic Geometric Feature Classification (smooth / edge / vertex)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeamDihedralInfo:
    """Measured dihedral geometry across a shared surface seam.

    Parameters
    ----------
    patch_a:
        First patch or face index.
    patch_b:
        Second patch or face index.
    dihedral_deg:
        Interior dihedral angle in degrees (``180`` for smooth, ``< 180`` for
        convex creases, ``> 180`` for re-entrant creases).
    crease_angle_deg:
        Deviation :math:`|\\theta - 180^\\circ|` from smoothness in degrees.
    is_sharp:
        Whether ``crease_angle_deg`` exceeds the smoothness threshold.
    is_reentrant:
        Whether the seam is re-entrant (:math:`\\theta > 180^\\circ`).
    """

    patch_a: int
    patch_b: int
    dihedral_deg: float
    crease_angle_deg: float
    is_sharp: bool
    is_reentrant: bool


@dataclass(frozen=True)
class BBQFeatureClassification:
    """Automatic geometric feature classification for unified BBQ dispatch.

    Inspects patch/cluster connectivity, outward unit normals across shared
    seams, and 3D corner normal fans to classify every patch or cluster into
    ``"smooth"``, ``"edge"``, or ``"vertex"``.
    """

    geometry_name: str
    geometry_kind: GeometryKind
    dominant_class: FeatureClass
    patch_classes: tuple[FeatureClass, ...]
    n_smooth: int
    n_edge: int
    n_vertex: int
    n_sharp_seams: int
    n_3d_vertices: int
    dihedral_min_deg: float
    dihedral_max_deg: float
    has_reentrant_features: bool
    is_variable_dihedral: bool
    sharp_seams: tuple[SeamDihedralInfo, ...]
    selected_strategy: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize classification diagnostics to a JSON-friendly dict."""
        return {
            "geometry_name": self.geometry_name,
            "geometry_kind": self.geometry_kind,
            "dominant_class": self.dominant_class,
            "n_smooth": self.n_smooth,
            "n_edge": self.n_edge,
            "n_vertex": self.n_vertex,
            "n_sharp_seams": self.n_sharp_seams,
            "n_3d_vertices": self.n_3d_vertices,
            "dihedral_min_deg": self.dihedral_min_deg,
            "dihedral_max_deg": self.dihedral_max_deg,
            "has_reentrant_features": self.has_reentrant_features,
            "is_variable_dihedral": self.is_variable_dihedral,
            "selected_strategy": self.selected_strategy,
        }


def _classify_intrinsic_patch_surface(
    surface: IntrinsicPatchSurface,
    *,
    smooth_angle_tol_deg: float,
) -> BBQFeatureClassification:
    """Classify every patch of a blind IntrinsicPatchSurface via dihedral normals."""
    n_p = surface.n_panels
    q = surface.quad_order
    p_grid = surface.panel_nodes.reshape(n_p, q, q, 3)

    # Evaluate exact edge midpoints + interior edge samples and corners
    # 4 edges: (u=-1, v=t), (u=+1, v=t), (v=-1, u=t), (v=+1, u=t)
    t_samp = np.array([-0.4, 0.0, 0.4], dtype=np.float64)
    u_pts = np.concatenate(
        [
            np.full_like(t_samp, -1.0),
            np.full_like(t_samp, 1.0),
            t_samp,
            t_samp,
        ]
    )
    v_pts = np.concatenate(
        [
            t_samp,
            t_samp,
            np.full_like(t_samp, -1.0),
            np.full_like(t_samp, 1.0),
        ]
    )
    lu_e, du_e = lagrange_1d_val_deriv(surface.gl_x, u_pts)
    lv_e, dv_e = lagrange_1d_val_deriv(surface.gl_x, v_pts)
    e_pos, e_nrm, _ = eval_intrinsic_patch_chart_batched(
        p_grid, lu_e, du_e, lv_e, dv_e
    )
    # Shape: (n_p, 4, 3, 3) -> (panel, edge_id, sample_id, xyz)
    e_pos = e_pos.reshape(n_p, 4, 3, 3)
    e_nrm = e_nrm.reshape(n_p, 4, 3, 3)
    e_mid = e_pos[:, :, 1, :]  # (n_p, 4, 3)

    # Corner coordinates and normals at (-1,-1), (1,-1), (1,1), (-1,1)
    cu = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
    cv = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    lu_c, du_c = lagrange_1d_val_deriv(surface.gl_x, cu)
    lv_c, dv_c = lagrange_1d_val_deriv(surface.gl_x, cv)
    c_pos, c_nrm, _ = eval_intrinsic_patch_chart_batched(
        p_grid, lu_c, du_c, lv_c, dv_c
    )  # (n_p, 4, 3)

    # Edge-to-corner local indices matching the 4 edges above
    edge_corner_pairs = ((0, 3), (1, 2), (0, 1), (3, 2))
    tol_pos = max(2e-2 * surface.min_panel_h, 1e-6)

    # Group coinciding patch corners into unique mesh vertices
    vert_coords: list[np.ndarray] = []
    vert_patches: list[set[int]] = []
    vert_normals: list[list[np.ndarray]] = []
    corner_to_vert = np.empty((n_p, 4), dtype=np.int64)
    for pid in range(n_p):
        for cid in range(4):
            pt = c_pos[pid, cid]
            found = -1
            for vid, vc in enumerate(vert_coords):
                if float(np.linalg.norm(pt - vc)) <= tol_pos:
                    found = vid
                    break
            if found < 0:
                found = len(vert_coords)
                vert_coords.append(pt.copy())
                vert_patches.append(set())
                vert_normals.append([])
            corner_to_vert[pid, cid] = found
            vert_patches[found].add(pid)
            vert_normals[found].append(c_nrm[pid, cid])

    # Match shared seams across touching patch pairs and measure dihedral angles
    sharp_seams: list[SeamDihedralInfo] = []
    all_dihedrals: list[float] = []
    sharp_edge_patches: set[int] = set()
    vert_sharp_edge_sets: list[set[tuple[int, int]]] = [
        set() for _ in range(len(vert_coords))
    ]

    for i in range(n_p):
        for j in surface.touching_neighbors[i]:
            if j <= i:
                continue
            # Find matching edge pair between patch i and patch j
            d_mid = np.linalg.norm(
                e_mid[i, :, None, :] - e_mid[j, None, :, :], axis=-1
            )
            ei, ej = np.unravel_index(int(np.argmin(d_mid)), d_mid.shape)
            if float(d_mid[ei, ej]) > tol_pos:
                continue
            # Match forward or reversed sample order along the shared edge
            ni_s = e_nrm[i, ei]
            nj_s = e_nrm[j, ej]
            if float(np.linalg.norm(e_pos[i, ei, 0] - e_pos[j, ej, 0])) > float(
                np.linalg.norm(e_pos[i, ei, 0] - e_pos[j, ej, 2])
            ):
                nj_s = nj_s[::-1]

            dots = np.clip(np.sum(ni_s * nj_s, axis=-1), -1.0, 1.0)
            crease_deg = float(np.mean(np.rad2deg(np.arccos(dots))))

            # Determine convex vs re-entrant using center offset relative to normal
            seam_mid = 0.5 * (e_mid[i, ei] + e_mid[j, ej])
            side_dot = float(np.dot(surface.panel_centers[j] - seam_mid, ni_s[1]))
            is_reentrant = bool(
                crease_deg > smooth_angle_tol_deg and side_dot > 1e-10
            )
            dihedral_deg = (
                180.0 + crease_deg if is_reentrant else 180.0 - crease_deg
            )
            all_dihedrals.append(dihedral_deg)
            is_sharp = crease_deg > smooth_angle_tol_deg
            if is_sharp:
                sharp_seams.append(
                    SeamDihedralInfo(
                        patch_a=i,
                        patch_b=j,
                        dihedral_deg=dihedral_deg,
                        crease_angle_deg=crease_deg,
                        is_sharp=True,
                        is_reentrant=is_reentrant,
                    )
                )
                sharp_edge_patches.add(i)
                sharp_edge_patches.add(j)
                c0, c1 = edge_corner_pairs[int(ei)]
                v0 = int(corner_to_vert[i, c0])
                v1 = int(corner_to_vert[i, c1])
                ekey = (min(v0, v1), max(v0, v1))
                vert_sharp_edge_sets[v0].add(ekey)
                vert_sharp_edge_sets[v1].add(ekey)

    # Identify true 3D vertices: >= 3 incident sharp edges OR rank-3 normal fan
    s3_thresh = math.sin(math.radians(smooth_angle_tol_deg))
    vertex_patches: set[int] = set()
    n_3d_vertices = 0
    for vid in range(len(vert_coords)):
        n_sharp_inc = len(vert_sharp_edge_sets[vid])
        n_mat = np.asarray(vert_normals[vid], dtype=np.float64)
        svals = (
            np.linalg.svd(n_mat, compute_uv=False)
            if len(n_mat) >= 3
            else np.zeros(3)
        )
        is_rank3 = len(svals) >= 3 and float(svals[2]) > s3_thresh
        if n_sharp_inc >= 3 or (n_sharp_inc >= 2 and is_rank3):
            n_3d_vertices += 1
            vertex_patches.update(vert_patches[vid])

    patch_classes: list[FeatureClass] = []
    for pid in range(n_p):
        if pid in vertex_patches:
            patch_classes.append("vertex")
        elif pid in sharp_edge_patches:
            patch_classes.append("edge")
        else:
            patch_classes.append("smooth")

    n_smooth = patch_classes.count("smooth")
    n_edge = patch_classes.count("edge")
    n_vertex = patch_classes.count("vertex")
    if n_vertex > 0:
        dominant: FeatureClass = "vertex"
        strategy = "two_stage_rke_rcip_vertex_bbq"
    elif n_edge > 0:
        dominant = "edge"
        sharp_angles = [s.dihedral_deg for s in sharp_seams]
        is_var = (max(sharp_angles) - min(sharp_angles)) > 0.5
        strategy = (
            "rke_rcip_chebyshev_ridge_bbq" if is_var else "rke_rcip_edge_bbq"
        )
    else:
        dominant = "smooth"
        strategy = "single_level_bbq_two_level_gmres"

    sharp_angles = [s.dihedral_deg for s in sharp_seams]
    if sharp_angles:
        d_min = float(min(sharp_angles))
        d_max = float(max(sharp_angles))
        is_var_dih = (d_max - d_min) > 0.5
    elif all_dihedrals:
        d_min = float(min(all_dihedrals))
        d_max = float(max(all_dihedrals))
        is_var_dih = False
    else:
        d_min = 180.0
        d_max = 180.0
        is_var_dih = False

    return BBQFeatureClassification(
        geometry_name=surface.name,
        geometry_kind="intrinsic_patch",
        dominant_class=dominant,
        patch_classes=tuple(patch_classes),
        n_smooth=n_smooth,
        n_edge=n_edge,
        n_vertex=n_vertex,
        n_sharp_seams=len(sharp_seams),
        n_3d_vertices=n_3d_vertices,
        dihedral_min_deg=d_min,
        dihedral_max_deg=d_max,
        has_reentrant_features=any(s.is_reentrant for s in sharp_seams),
        is_variable_dihedral=is_var_dih,
        sharp_seams=tuple(sharp_seams),
        selected_strategy=strategy,
    )


def _classify_curved_edge_surface(
    geometry: SphericalLens3D | VariableDihedralRidge3D,
    *,
    smooth_angle_tol_deg: float,
    n_edge_samples: int,
) -> BBQFeatureClassification:
    """Classify an analytic curved-edge or variable-dihedral ridge surface."""
    phi = np.linspace(0.0, 2.0 * math.pi, max(n_edge_samples, 16), endpoint=False)
    u_zero = np.zeros_like(phi)
    _, n_pos, _ = geometry.eval_surface(+1, phi, u_zero)
    _, n_neg, _ = geometry.eval_surface(-1, phi, u_zero)
    dots = np.clip(np.sum(n_pos * n_neg, axis=-1), -1.0, 1.0)
    dihedrals = np.rad2deg(math.pi - np.arccos(dots))
    d_min = float(np.min(dihedrals))
    d_max = float(np.max(dihedrals))
    crease_max = float(np.max(np.abs(180.0 - dihedrals)))
    is_sharp = crease_max > smooth_angle_tol_deg
    is_var = (d_max - d_min) > 0.5

    # Logical macro-strip decomposition: 2 edge strips (upper/lower) + 2 smooth caps
    if is_sharp:
        patch_classes: tuple[FeatureClass, ...] = (
            "edge",
            "edge",
            "smooth",
            "smooth",
        )
        seam = SeamDihedralInfo(
            patch_a=0,
            patch_b=1,
            dihedral_deg=0.5 * (d_min + d_max),
            crease_angle_deg=abs(180.0 - 0.5 * (d_min + d_max)),
            is_sharp=True,
            is_reentrant=False,
        )
        sharp_seams = (seam,)
        dominant: FeatureClass = "edge"
        strategy = (
            "rke_rcip_chebyshev_ridge_bbq"
            if (isinstance(geometry, VariableDihedralRidge3D) or is_var)
            else "rke_rcip_edge_bbq"
        )
    else:
        patch_classes = ("smooth", "smooth", "smooth", "smooth")
        sharp_seams = ()
        dominant = "smooth"
        strategy = "single_level_bbq_two_level_gmres"

    return BBQFeatureClassification(
        geometry_name=geometry.name,
        geometry_kind="curved_edge",
        dominant_class=dominant,
        patch_classes=patch_classes,
        n_smooth=patch_classes.count("smooth"),
        n_edge=patch_classes.count("edge"),
        n_vertex=0,
        n_sharp_seams=len(sharp_seams),
        n_3d_vertices=0,
        dihedral_min_deg=d_min,
        dihedral_max_deg=d_max,
        has_reentrant_features=False,
        is_variable_dihedral=is_var,
        sharp_seams=sharp_seams,
        selected_strategy=strategy,
    )


def _classify_vertex_domain(
    geometry: HardenedVertexDomain3D | RecursiveVertexDomain3D,
    *,
    smooth_angle_tol_deg: float,
) -> BBQFeatureClassification:
    """Classify clusters and face dihedral angles of a 3D vertex domain."""
    dom = (
        geometry.domain
        if isinstance(geometry, HardenedVertexDomain3D)
        else geometry
    )
    patch_classes: list[FeatureClass] = []
    sharp_seams: list[SeamDihedralInfo] = []
    dihedrals: list[float] = []
    n_3d_vertices = 0

    u_probe = np.array([0.25], dtype=np.float64)
    v_probe = np.array([0.25], dtype=np.float64)
    u_org = np.array([1e-4], dtype=np.float64)
    v_org = np.array([1e-4], dtype=np.float64)

    for cid, cl in enumerate(dom.clusters):
        face_nrms: list[np.ndarray] = []
        face_pts: list[np.ndarray] = []
        for f in cl.faces:
            p_c, _, _ = f.eval_fn(u_probe, v_probe)
            _, n_0, _ = f.eval_fn(u_org, v_org)
            face_pts.append(p_c[0])
            face_nrms.append(n_0[0])

        n_f = len(cl.faces)
        has_sharp_pair = False
        for fa in range(n_f):
            for fb in range(fa + 1, n_f):
                dot_n = float(
                    np.clip(np.dot(face_nrms[fa], face_nrms[fb]), -1.0, 1.0)
                )
                crease = math.degrees(math.acos(dot_n))
                if crease > smooth_angle_tol_deg:
                    has_sharp_pair = True
                    # Convex vs re-entrant from face centroid relative to normal
                    p_ref = face_pts[fb] - face_pts[fa]
                    is_reent = float(np.dot(p_ref, face_nrms[fa])) > 1e-10
                    dih = 180.0 + crease if is_reent else 180.0 - crease
                    dihedrals.append(dih)
                    sharp_seams.append(
                        SeamDihedralInfo(
                            patch_a=cid * 10 + fa,
                            patch_b=cid * 10 + fb,
                            dihedral_deg=dih,
                            crease_angle_deg=crease,
                            is_sharp=True,
                            is_reentrant=is_reent,
                        )
                    )

        if cl.kind == "vertex" or (n_f >= 3 and has_sharp_pair):
            patch_classes.append("vertex")
            n_3d_vertices += 1
        elif cl.kind == "edge" or has_sharp_pair:
            patch_classes.append("edge")
        else:
            patch_classes.append("smooth")

    n_smooth = patch_classes.count("smooth")
    n_edge = patch_classes.count("edge")
    n_vertex = patch_classes.count("vertex")
    dominant: FeatureClass = (
        "vertex" if n_vertex > 0 else ("edge" if n_edge > 0 else "smooth")
    )
    d_min = float(min(dihedrals)) if dihedrals else 180.0
    d_max = float(max(dihedrals)) if dihedrals else 180.0
    return BBQFeatureClassification(
        geometry_name=dom.name,
        geometry_kind="vertex_domain",
        dominant_class=dominant,
        patch_classes=tuple(patch_classes),
        n_smooth=n_smooth,
        n_edge=n_edge,
        n_vertex=n_vertex,
        n_sharp_seams=len(sharp_seams),
        n_3d_vertices=n_3d_vertices,
        dihedral_min_deg=d_min,
        dihedral_max_deg=d_max,
        has_reentrant_features=any(s.is_reentrant for s in sharp_seams),
        is_variable_dihedral=(d_max - d_min) > 0.5,
        sharp_seams=tuple(sharp_seams),
        selected_strategy="two_stage_rke_rcip_vertex_bbq",
    )


def classify_surface_features(
    geometry: GeometryInput,
    *,
    smooth_angle_tol_deg: float = 10.0,
    n_edge_samples: int = 32,
) -> BBQFeatureClassification:
    """Automatically classify surface patches/clusters into smooth, edge, or vertex.

    Inspects patch connectivity, outward normal continuity across seams, and
    3D corner normal fans across blind
    :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` meshes,
    analytic curved-edge surfaces
    (:class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D`,
    :class:`~volumential.fmm.recursive_3d_rcip.VariableDihedralRidge3D`), and
    3D vertex domains
    (:class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`,
    :class:`~volumential.fmm.recursive_3d_rcip.RecursiveVertexDomain3D`).

    Parameters
    ----------
    geometry:
        Any supported 3D surface geometry.
    smooth_angle_tol_deg:
        Maximum deviation from :math:`180^\\circ` dihedral angle (in degrees)
        still considered smooth (default ``10.0``).
    n_edge_samples:
        Number of azimuthal stations sampled along analytic curved ridges.

    Returns
    -------
    BBQFeatureClassification
        Complete patch/cluster feature breakdown and selected BBQ strategy.
    """
    if isinstance(geometry, IntrinsicPatchSurface):
        return _classify_intrinsic_patch_surface(
            geometry, smooth_angle_tol_deg=smooth_angle_tol_deg
        )
    if isinstance(geometry, (SphericalLens3D, VariableDihedralRidge3D)):
        return _classify_curved_edge_surface(
            geometry,
            smooth_angle_tol_deg=smooth_angle_tol_deg,
            n_edge_samples=n_edge_samples,
        )
    if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
        return _classify_vertex_domain(
            geometry, smooth_angle_tol_deg=smooth_angle_tol_deg
        )
    raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")

