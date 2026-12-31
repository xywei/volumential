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
from volumential.fmm.vertex_rcip_hardening import HardenedVertexDomain3D


@dataclass(frozen=True)
class SeamDihedralInfo:
    """Measured dihedral geometry across a shared surface seam."""

    patch_a: int
    patch_b: int
    dihedral_deg: float
    crease_angle_deg: float
    is_sharp: bool
    is_reentrant: bool


@dataclass(frozen=True)
class BBQFeatureClassification:
    """Automatic geometric feature classification for unified BBQ dispatch."""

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
    surface: IntrinsicPatchSurface, *, smooth_angle_tol_deg: float
) -> BBQFeatureClassification:
    """Classify every patch of a blind IntrinsicPatchSurface via dihedral normals."""
    n_p, q = surface.n_panels, surface.quad_order
    p_grid = surface.panel_nodes.reshape(n_p, q, q, 3)

    t_s = np.array([-0.4, 0.0, 0.4], dtype=np.float64)
    u_pts = np.concatenate(
        [np.full_like(t_s, -1.0), np.full_like(t_s, 1.0), t_s, t_s]
    )
    v_pts = np.concatenate(
        [t_s, t_s, np.full_like(t_s, -1.0), np.full_like(t_s, 1.0)]
    )
    lu_e, du_e = lagrange_1d_val_deriv(surface.gl_x, u_pts)
    lv_e, dv_e = lagrange_1d_val_deriv(surface.gl_x, v_pts)
    e_pos, e_nrm, _ = eval_intrinsic_patch_chart_batched(
        p_grid, lu_e, du_e, lv_e, dv_e
    )
    e_pos, e_nrm = e_pos.reshape(n_p, 4, 3, 3), e_nrm.reshape(n_p, 4, 3, 3)
    e_mid = e_pos[:, :, 1, :]

    lu_c, du_c = lagrange_1d_val_deriv(
        surface.gl_x, np.array([-1.0, 1.0, 1.0, -1.0])
    )
    lv_c, dv_c = lagrange_1d_val_deriv(
        surface.gl_x, np.array([-1.0, -1.0, 1.0, 1.0])
    )
    c_pos, c_nrm, _ = eval_intrinsic_patch_chart_batched(
        p_grid, lu_c, du_c, lv_c, dv_c
    )

    edge_corners = ((0, 3), (1, 2), (0, 1), (3, 2))
    tol_pos = max(2e-2 * surface.min_panel_h, 1e-6)
    vert_coords: list[np.ndarray] = []
    vert_patches: list[set[int]] = []
    vert_normals: list[list[np.ndarray]] = []
    corner_to_vert = np.empty((n_p, 4), dtype=np.int64)
    for pid in range(n_p):
        for cid in range(4):
            pt = c_pos[pid, cid]
            found = next(
                (
                    vid
                    for vid, vc in enumerate(vert_coords)
                    if float(np.linalg.norm(pt - vc)) <= tol_pos
                ),
                -1,
            )
            if found < 0:
                found = len(vert_coords)
                vert_coords.append(pt.copy())
                vert_patches.append(set())
                vert_normals.append([])
            corner_to_vert[pid, cid] = found
            vert_patches[found].add(pid)
            vert_normals[found].append(c_nrm[pid, cid])

    sharp_seams: list[SeamDihedralInfo] = []
    all_dihedrals: list[float] = []
    sharp_edge_patches: set[int] = set()
    vert_sharp_edges: list[set[tuple[int, int]]] = [
        set() for _ in range(len(vert_coords))
    ]

    for i in range(n_p):
        for j in surface.touching_neighbors[i]:
            if j <= i:
                continue
            d_mid = np.linalg.norm(
                e_mid[i, :, None, :] - e_mid[j, None, :, :], axis=-1
            )
            ei, ej = np.unravel_index(int(np.argmin(d_mid)), d_mid.shape)
            if float(d_mid[ei, ej]) > tol_pos:
                continue
            ni_s, nj_s = e_nrm[i, ei], e_nrm[j, ej]
            if float(np.linalg.norm(e_pos[i, ei, 0] - e_pos[j, ej, 0])) > float(
                np.linalg.norm(e_pos[i, ei, 0] - e_pos[j, ej, 2])
            ):
                nj_s = nj_s[::-1]
            crease_deg = float(
                np.mean(
                    np.rad2deg(
                        np.arccos(np.clip(np.sum(ni_s * nj_s, axis=-1), -1.0, 1.0))
                    )
                )
            )
            side_dot = float(
                np.dot(
                    surface.panel_centers[j] - 0.5 * (e_mid[i, ei] + e_mid[j, ej]),
                    ni_s[1],
                )
            )
            is_reent = bool(crease_deg > smooth_angle_tol_deg and side_dot > 1e-10)
            dih = 180.0 + crease_deg if is_reent else 180.0 - crease_deg
            all_dihedrals.append(dih)
            if crease_deg > smooth_angle_tol_deg:
                sharp_seams.append(
                    SeamDihedralInfo(i, j, dih, crease_deg, True, is_reent)
                )
                sharp_edge_patches.update((i, j))
                c0, c1 = edge_corners[int(ei)]
                v0, v1 = int(corner_to_vert[i, c0]), int(corner_to_vert[i, c1])
                ekey = (min(v0, v1), max(v0, v1))
                vert_sharp_edges[v0].add(ekey)
                vert_sharp_edges[v1].add(ekey)

    s3_thresh = math.sin(math.radians(smooth_angle_tol_deg))
    vertex_patches: set[int] = set()
    n_3d_verts = 0
    for vid in range(len(vert_coords)):
        n_inc = len(vert_sharp_edges[vid])
        n_mat = np.asarray(vert_normals[vid], dtype=np.float64)
        svals = (
            np.linalg.svd(n_mat, compute_uv=False)
            if len(n_mat) >= 3
            else np.zeros(3)
        )
        if n_inc >= 3 or (
            n_inc >= 2 and len(svals) >= 3 and float(svals[2]) > s3_thresh
        ):
            n_3d_verts += 1
            vertex_patches.update(vert_patches[vid])

    patch_classes: tuple[FeatureClass, ...] = tuple(
        "vertex"
        if pid in vertex_patches
        else ("edge" if pid in sharp_edge_patches else "smooth")
        for pid in range(n_p)
    )
    n_smooth, n_edge, n_vertex = (
        patch_classes.count("smooth"),
        patch_classes.count("edge"),
        patch_classes.count("vertex"),
    )
    sharp_angles = [s.dihedral_deg for s in sharp_seams]
    if sharp_angles:
        d_min, d_max = float(min(sharp_angles)), float(max(sharp_angles))
        is_var = (d_max - d_min) > 0.5
    elif all_dihedrals:
        d_min, d_max, is_var = (
            float(min(all_dihedrals)),
            float(max(all_dihedrals)),
            False,
        )
    else:
        d_min, d_max, is_var = 180.0, 180.0, False
    if n_vertex > 0:
        dominant: FeatureClass = "vertex"
        strategy = "two_stage_rke_rcip_vertex_bbq"
    elif n_edge > 0:
        dominant = "edge"
        strategy = "rke_rcip_chebyshev_ridge_bbq" if is_var else "rke_rcip_edge_bbq"
    else:
        dominant = "smooth"
        strategy = "single_level_bbq_two_level_gmres"
    return BBQFeatureClassification(
        surface.name,
        "intrinsic_patch",
        dominant,
        patch_classes,
        n_smooth,
        n_edge,
        n_vertex,
        len(sharp_seams),
        n_3d_verts,
        d_min,
        d_max,
        any(s.is_reentrant for s in sharp_seams),
        is_var,
        tuple(sharp_seams),
        strategy,
    )


def _classify_curved_edge_surface(
    geometry: SphericalLens3D | VariableDihedralRidge3D,
    *,
    smooth_angle_tol_deg: float,
    n_edge_samples: int,
) -> BBQFeatureClassification:
    """Classify an analytic curved-edge or variable-dihedral ridge surface."""
    phi = np.linspace(0.0, 2.0 * math.pi, max(n_edge_samples, 16), endpoint=False)
    _, n_pos, _ = geometry.eval_surface(+1, phi, np.zeros_like(phi))
    _, n_neg, _ = geometry.eval_surface(-1, phi, np.zeros_like(phi))
    dihedrals = np.rad2deg(
        math.pi - np.arccos(np.clip(np.sum(n_pos * n_neg, axis=-1), -1.0, 1.0))
    )
    d_min, d_max = float(np.min(dihedrals)), float(np.max(dihedrals))
    is_sharp, is_var = (
        float(np.max(np.abs(180.0 - dihedrals))) > smooth_angle_tol_deg,
        (d_max - d_min) > 0.5,
    )
    if is_sharp:
        patch_classes: tuple[FeatureClass, ...] = (
            "edge",
            "edge",
            "smooth",
            "smooth",
        )
        mid = 0.5 * (d_min + d_max)
        sharp_seams: tuple[SeamDihedralInfo, ...] = (
            SeamDihedralInfo(0, 1, mid, abs(180.0 - mid), True, False),
        )
        dominant: FeatureClass = "edge"
        strategy = (
            "rke_rcip_chebyshev_ridge_bbq"
            if (isinstance(geometry, VariableDihedralRidge3D) or is_var)
            else "rke_rcip_edge_bbq"
        )
    else:
        patch_classes, sharp_seams, dominant, strategy = (
            ("smooth",) * 4,
            (),
            "smooth",
            "single_level_bbq_two_level_gmres",
        )
    return BBQFeatureClassification(
        geometry.name,
        "curved_edge",
        dominant,
        patch_classes,
        patch_classes.count("smooth"),
        patch_classes.count("edge"),
        0,
        len(sharp_seams),
        0,
        d_min,
        d_max,
        False,
        is_var,
        sharp_seams,
        strategy,
    )


def _classify_vertex_domain(
    geometry: HardenedVertexDomain3D | RecursiveVertexDomain3D,
    *,
    smooth_angle_tol_deg: float,
) -> BBQFeatureClassification:
    """Classify clusters and face dihedral angles of a 3D vertex domain."""
    dom = (
        geometry.domain if isinstance(geometry, HardenedVertexDomain3D) else geometry
    )
    patch_classes: list[FeatureClass] = []
    sharp_seams: list[SeamDihedralInfo] = []
    dihedrals: list[float] = []
    n_3d_verts = 0
    u_p, u_0 = np.array([0.25]), np.array([1e-4])
    for cid, cl in enumerate(dom.clusters):
        f_pts = [f.eval_fn(u_p, u_p)[0][0] for f in cl.faces]
        f_nrms = [f.eval_fn(u_0, u_0)[1][0] for f in cl.faces]
        has_sharp = False
        for fa in range(len(cl.faces)):
            for fb in range(fa + 1, len(cl.faces)):
                crease = math.degrees(
                    math.acos(
                        float(np.clip(np.dot(f_nrms[fa], f_nrms[fb]), -1.0, 1.0))
                    )
                )
                if crease > smooth_angle_tol_deg:
                    has_sharp = True
                    is_reent = (
                        float(np.dot(f_pts[fb] - f_pts[fa], f_nrms[fa])) > 1e-10
                    )
                    dih = 180.0 + crease if is_reent else 180.0 - crease
                    dihedrals.append(dih)
                    sharp_seams.append(
                        SeamDihedralInfo(
                            cid * 10 + fa, cid * 10 + fb, dih, crease, True, is_reent
                        )
                    )
        if cl.kind == "vertex" or (len(cl.faces) >= 3 and has_sharp):
            patch_classes.append("vertex")
            n_3d_verts += 1
        else:
            patch_classes.append(
                "edge" if (cl.kind == "edge" or has_sharp) else "smooth"
            )
    n_s, n_e, n_v = (
        patch_classes.count("smooth"),
        patch_classes.count("edge"),
        patch_classes.count("vertex"),
    )
    d_min, d_max = (
        (float(min(dihedrals)), float(max(dihedrals)))
        if dihedrals
        else (180.0, 180.0)
    )
    dom_cls: FeatureClass = (
        "vertex" if n_v > 0 else ("edge" if n_e > 0 else "smooth")
    )
    return BBQFeatureClassification(
        dom.name,
        "vertex_domain",
        dom_cls,
        tuple(patch_classes),
        n_s,
        n_e,
        n_v,
        len(sharp_seams),
        n_3d_verts,
        d_min,
        d_max,
        any(s.is_reentrant for s in sharp_seams),
        (d_max - d_min) > 0.5,
        tuple(sharp_seams),
        "two_stage_rke_rcip_vertex_bbq",
    )


def classify_surface_features(
    geometry: GeometryInput,
    *,
    smooth_angle_tol_deg: float = 10.0,
    n_edge_samples: int = 32,
) -> BBQFeatureClassification:
    """Classify surface patches/clusters into smooth, edge, or vertex."""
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
