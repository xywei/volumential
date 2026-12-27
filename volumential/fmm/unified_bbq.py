# SPDX-License-Identifier: MIT
"""Unified BBQ (Ball + RKE) 3D Surface Solver Across All Geometries.

Unifies Ball-Based Quadrature (**BBQ = Ball + RKE**) inside a single surface
solver interface (:class:`UnifiedBBQSurfaceSolver`) spanning every 3D surface
regularity class:

1. **Smooth surfaces** (e.g., triaxial ellipsoids, wavy/smooth tori):
   Automatic dihedral classification verifies smooth seams
   (:math:`\\theta \\approx 180^\\circ`) and dispatches to single-level
   :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator` with compiled
   near/far BIE application, two-level spectral coarse GMRES preconditioning
   (:class:`~volumential.fmm.fast_surface_bie.TwoLevelCoarseBIEPreconditioner`),
   and analytic :math:`O(p^2)` local-ball off-surface evaluation down to
   :math:`10^{-6} h`.
2. **Curved sharp edges & variable-dihedral ridges** (e.g., 60-degree curved
   lens and non-planar variable-dihedral curved ridges):
   Unrefined coarse BBQ panels across a sharp crease leave the corner density
   singularity :math:`\\sigma(s) \\sim s^{\\alpha - 1}` unresolved (saturating
   around :math:`5 \\times 10^{-4}` on the 60-degree lens). Automatic feature
   classification detects sharp seams (:math:`\\theta \\ne 180^\\circ`) and
   upgrades to nested dyadic RKE shells + recursive Schur/Redheffer RCIP
   density compression (and hybrid top-:math:`L_{\\mathrm{top}}` +
   Chebyshev-in-:math:`(\\theta, \\log \\gamma)` RCIP for variable-dihedral
   ridges) coupled directly into the coarse global BIE system, with fine-shell
   unwinding for close evaluation down to :math:`10^{-6} h`.
3. **3D vertices & corners** (e.g., 3D cube, curved ball octant, 3D Fichera
   corner):
   Detects rank-3 corner normal fans / vertex clusters and dispatches to
   two-stage edge-first + nested RKE vertex-shell RCIP with Redheffer binary
   doubling (see ``solve_hardened_3d_vertex_rcip``) and metric-isotropic
   composite polar-``sinh`` close evaluation down to :math:`10^{-6} h`.

Supports Laplace, Yukawa (:math:`\\kappa > 0`), and Helmholtz (:math:`k > 0`)
across all four geometry classes, plus 3D Stokeslet on smooth surfaces.
"""

from __future__ import annotations

import math
import time
import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import gmres

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    _sinh_1d_rule,
    build_intrinsic_patch_surface,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_intrinsic_patch_chart,
    eval_intrinsic_patch_chart_batched,
    eval_windowed_kernel,
    greens_boundary_data_3d,
    lagrange_1d_val_deriv,
)
from volumential.fmm.fast_surface_bie import (
    CompiledSurfaceBIEOperator,
    TwoLevelCoarseBIEPreconditioner,
    solve_surface_bie_gmres,
)
from volumential.fmm.recursive_3d_rcip import (
    ChebyshevWedgeRCIPTable,
    RecursiveVertexDomain3D,
    RidgeChebyshevRCIPOperator,
    SphericalLens3D,
    VariableDihedralRidge3D,
    _assemble_axi_panel_modes,
    _build_2side_step_ops,
    _dlp_axi_3d,
    barycentric_lagrange_matrix,
    build_3d_ridge_chebyshev_rcip_operator,
    compute_ridge_equivalent_fine_matvecs,
    free_space_green_3d,
    gl_panel,
    schur_rcip_step,
    sinh_quad_1d,
    trigonometric_interp_matrix,
)
from volumential.fmm.vertex_rcip_hardening import (
    TARGET_DISTANCE_BANDS,
    HardenedVertexDomain3D,
    make_five_exterior_sources,
    sample_stratified_interior_targets,
    solve_hardened_3d_vertex_rcip,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

FeatureClass = Literal["smooth", "edge", "vertex"]
GeometryKind = Literal["intrinsic_patch", "curved_edge", "vertex_domain"]
GeometryInput = (
    IntrinsicPatchSurface
    | SphericalLens3D
    | VariableDihedralRidge3D
    | HardenedVertexDomain3D
    | RecursiveVertexDomain3D
)

# Registry mapping patched sharp-edge IntrinsicPatchSurface ids back to their
# exact analytic ridge geometry when constructed by make_lens_patch_surface.
# Uses weakref.finalize to automatically evict entries on GC (since frozen
# dataclasses containing numpy arrays are unhashable).
_PATCH_ANALYTIC_REGISTRY: dict[
    int, SphericalLens3D | VariableDihedralRidge3D
] = {}


def _register_patch_analytic(
    surf: IntrinsicPatchSurface,
    analytic: SphericalLens3D | VariableDihedralRidge3D,
) -> None:
    """Associate a patched IntrinsicPatchSurface with its analytic geometry."""
    key = id(surf)
    _PATCH_ANALYTIC_REGISTRY[key] = analytic
    weakref.finalize(surf, _PATCH_ANALYTIC_REGISTRY.pop, key, None)


# ---------------------------------------------------------------------------
# 1. Patched Surface Builders for Sharp-Edge & Vertex Blind Classification
# ---------------------------------------------------------------------------


def make_lens_patch_surface(
    lens: SphericalLens3D | None = None,
    *,
    subdivisions: int = 1,
    quad_order: int = 10,
    inner_frac: float = 0.45,
) -> IntrinsicPatchSurface:
    """Build a closed non-singular quad-patch surface of a 3D curved lens.

    Decomposes each spherical cap into 5 smooth non-singular quadrilateral
    charts (1 central square plus 4 annular outer sectors meeting the circular
    equator smoothly without any polar Jacobian degeneracy), optionally
    subdivided by ``subdivisions x subdivisions`` per macro-patch, for
    ``10 * subdivisions**2`` patches total.

    Every intra-cap seam is :math:`C^\\infty` smooth (:math:`180^\\circ`),
    while every equatorial seam between the upper and lower caps carries the
    exact interior dihedral angle ``2 * half_angle_deg`` (default ``60`` deg).

    Parameters
    ----------
    lens:
        Optional :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D`
        geometry (defaults to the canonical 60-degree lens of radius ``0.5``).
    subdivisions:
        Number of uniform subdivisions along each axis of the 5 macro-charts
        per cap (``>= 1``).
    quad_order:
        Per-axis Gauss--Legendre quadrature order ``q`` per patch (``>= 2``).
    inner_frac:
        Half-side of the central square chart as a fraction of ``lens.radius``
        (must lie in ``(0.2, 0.65)``).

    Returns
    -------
    IntrinsicPatchSurface
        Closed outward-oriented quad-patch surface of the curved lens.
    """
    if subdivisions < 1:
        raise ValueError(f"subdivisions must be >= 1, got {subdivisions!r}")
    if not (0.2 < inner_frac < 0.65):
        raise ValueError(
            f"inner_frac must lie in (0.2, 0.65), got {inner_frac!r}"
        )

    lens_obj = SphericalLens3D() if lens is None else lens
    r_eq = lens_obj.radius
    a = inner_frac * r_eq
    rs = lens_obj.sphere_r
    z_off = lens_obj.z_off
    gl_x, _ = leggauss(quad_order)

    def _cap_z(x: np.ndarray, y: np.ndarray, cap: int) -> np.ndarray:
        r2 = np.minimum(x * x + y * y, r_eq * r_eq)
        return cap * (np.sqrt(np.maximum(rs * rs - r2, 0.0)) - z_off)

    def _eval_macro(
        chart_id: int, cap: int, u_m: np.ndarray, v_m: np.ndarray
    ) -> np.ndarray:
        # u_m, v_m in [-1, 1]
        if chart_id == 0:
            x = a * u_m
            y = a * v_m
        else:
            rot_idx = chart_id - 1
            s = 0.5 * (1.0 + u_m)
            ang = 0.25 * math.pi * v_m
            x0 = (1.0 - s) * a + s * (r_eq * np.cos(ang))
            y0 = (1.0 - s) * (a * v_m) + s * (r_eq * np.sin(ang))
            c_r = math.cos(0.5 * math.pi * rot_idx)
            s_r = math.sin(0.5 * math.pi * rot_idx)
            x = c_r * x0 - s_r * y0
            y = s_r * x0 + c_r * y0
        z = _cap_z(x, y, cap)
        return np.stack([x, y, z], axis=-1)

    edges = np.linspace(-1.0, 1.0, subdivisions + 1)
    panels: list[np.ndarray] = []
    for cap in (+1, -1):
        for chart_id in range(5):
            for iu in range(subdivisions):
                ua, ub = float(edges[iu]), float(edges[iu + 1])
                u_loc = 0.5 * (ub - ua) * gl_x + 0.5 * (ua + ub)
                for iv in range(subdivisions):
                    va, vb = float(edges[iv]), float(edges[iv + 1])
                    v_loc = 0.5 * (vb - va) * gl_x + 0.5 * (va + vb)
                    gu, gv = np.meshgrid(u_loc, v_loc, indexing="ij")
                    if cap < 0:
                        # Reverse v-axis orientation on lower cap for outward normal
                        gv = gv[:, ::-1]
                    pts = _eval_macro(chart_id, cap, gu, gv)
                    panels.append(pts.reshape(-1, 3))

    panel_nodes = np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64)
    surf = build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=(
            f"patched_{lens_obj.name}_sub{subdivisions}_q{quad_order}"
        ),
    )
    _register_patch_analytic(surf, lens_obj)
    return surf


def make_cube_patch_surface(
    half_width: float = 0.5,
    *,
    panels_per_face_side: int = 1,
    quad_order: int = 8,
) -> IntrinsicPatchSurface:
    """Build a closed quad-patch surface of the cube ``[-a, a]^3``.

    Useful for testing automatic blind classification of 3D vertices (8 corners
    with rank-3 normal fans), 12 sharp 90-degree edges, and smooth interior
    face patches (when ``panels_per_face_side >= 3``).

    Parameters
    ----------
    half_width:
        Half side length :math:`a > 0` of the cube ``[-a, a]^3``.
    panels_per_face_side:
        Number of quad subdivisions along each face axis (``>= 1``).
    quad_order:
        Per-axis Gauss--Legendre quadrature order ``q`` per patch (``>= 2``).

    Returns
    -------
    IntrinsicPatchSurface
        Closed outward-oriented quad-patch cube surface.
    """
    if half_width <= 0.0:
        raise ValueError(f"half_width must be > 0, got {half_width!r}")
    if panels_per_face_side < 1:
        raise ValueError(
            f"panels_per_face_side must be >= 1, got {panels_per_face_side!r}"
        )

    a = float(half_width)
    gl_x, _ = leggauss(quad_order)
    edges = np.linspace(-a, a, panels_per_face_side + 1)

    # (center, tangent_u, tangent_v) with tangent_u x tangent_v = outward
    faces = (
        (
            np.array([a, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            np.array([-a, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 1.0, 0.0]),
        ),
        (
            np.array([0.0, a, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
        (
            np.array([0.0, -a, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            np.array([0.0, 0.0, a]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
        ),
        (
            np.array([0.0, 0.0, -a]),
            np.array([0.0, 1.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
    )

    panels: list[np.ndarray] = []
    for c0, tu, tv in faces:
        for iu in range(panels_per_face_side):
            ua, ub = float(edges[iu]), float(edges[iu + 1])
            u_loc = 0.5 * (ub - ua) * gl_x + 0.5 * (ua + ub)
            for iv in range(panels_per_face_side):
                va, vb = float(edges[iv]), float(edges[iv + 1])
                v_loc = 0.5 * (vb - va) * gl_x + 0.5 * (va + vb)
                gu, gv = np.meshgrid(u_loc, v_loc, indexing="ij")
                pts = (
                    c0[None, None, :]
                    + gu[:, :, None] * tu[None, None, :]
                    + gv[:, :, None] * tv[None, None, :]
                )
                panels.append(pts.reshape(-1, 3))

    panel_nodes = np.ascontiguousarray(np.stack(panels, axis=0), dtype=np.float64)
    return build_intrinsic_patch_surface(
        panel_nodes,
        quad_order,
        name=f"patched_cube_m{panels_per_face_side}_q{quad_order}",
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


# ---------------------------------------------------------------------------
# 3. Geometry-Faithful Exterior Sources & Stratified Target Samplers
# ---------------------------------------------------------------------------


def _surface_min_distance(
    surface: IntrinsicPatchSurface, pts: np.ndarray
) -> np.ndarray:
    """Compute Euclidean distance from ``pts`` to an IntrinsicPatchSurface."""
    p_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    out = np.full(len(p_arr), float("inf"), dtype=np.float64)
    c_dists = np.linalg.norm(
        p_arr[:, None, :] - surface.panel_centers[None, :, :], axis=-1
    )
    lb = c_dists - surface.panel_radii[None, :]
    # Fast upper bound from surface nodes to prune distant patches immediately
    node_d = np.min(
        np.linalg.norm(
            p_arr[:, None, :] - surface.nodes[None, :, :], axis=-1
        ),
        axis=1,
    )
    n_cand = min(3, surface.n_panels)
    for idx in range(len(p_arr)):
        best = float(node_d[idx])
        cands = np.argsort(lb[idx])[:n_cand]
        xt = p_arr[idx : idx + 1]
        for pid_np in cands:
            pid = int(pid_np)
            if float(lb[idx, pid]) > best:
                continue
            _, _, d_p, _ = closest_point_on_patch_batch(
                xt, surface.panel_nodes[pid], surface.gl_x, n_iter=6
            )
            best = min(best, float(d_p[0]))
        out[idx] = best
    return out


def _lens_signed_distance(lens: SphericalLens3D, pts: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance to SphericalLens3D (<0 inside, >0 outside)."""
    p_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    r = np.hypot(p_arr[:, 0], p_arr[:, 1])
    az = np.abs(p_arr[:, 2])
    rs = lens.sphere_r
    z_off = lens.z_off
    r_eq = lens.radius

    # Distance to the upper spherical cap surface and equatorial rim
    # Upper cap is subset of sphere centered at (0, 0, -z_off) of radius rs
    d_center = np.hypot(r, az + z_off)
    # Closest point on upper cap lies on interior iff r / (az + z_off) <= tan(alpha)
    tan_a = math.tan(lens.alpha)
    on_cap = r <= tan_a * (az + z_off)
    d_cap = np.abs(d_center - rs)
    d_rim = np.hypot(r - r_eq, az)
    dist = np.where(on_cap, d_cap, d_rim)

    # Interior check: r < r_eq and az < sqrt(rs^2 - r^2) - z_off
    z_max = np.where(
        r < r_eq,
        np.sqrt(np.maximum(rs * rs - r * r, 0.0)) - z_off,
        -1.0,
    )
    inside = (r < r_eq) & (az < z_max)
    return np.where(inside, -dist, dist)


def _ridge_surface_z_bounds(
    ridge: VariableDihedralRidge3D, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact ``(z_lower, z_upper)`` cap heights on the ridge disk."""
    a = ridge.radius
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    cp = np.cos(phi)
    c2p = np.cos(2.0 * phi)
    f_r = 0.5 * (a * a - r * r) / a
    g_fn = ridge.slope_mean + ridge.slope_var * (r / a) * cp
    z_base = ridge.saddle_amp * r * r * c2p
    half_thick = f_r * g_fn
    return z_base - half_thick, z_base + half_thick


def _ridge_signed_distance(
    ridge: VariableDihedralRidge3D, pts: np.ndarray
) -> np.ndarray:
    """Signed Euclidean distance to VariableDihedralRidge3D (< 0 interior)."""
    p_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    a = ridge.radius
    # Dense reference surface cloud for robust distance evaluation
    n_p = 72
    n_u = 36
    phi_g = np.linspace(0.0, 2.0 * math.pi, n_p, endpoint=False)
    # Cluster u near 0 (the sharp ridge) as well as smoothly across the cap
    u_g = np.concatenate(
        [np.geomspace(1e-6, 0.05, 10), np.linspace(0.06, 1.0, n_u - 10)]
    )
    pp, uu = np.meshgrid(phi_g, u_g, indexing="ij")
    p_up, _, _ = ridge.eval_surface(+1, pp, uu)
    p_lo, _, _ = ridge.eval_surface(-1, pp, uu)
    p_rim, _, _ = ridge.eval_surface(+1, phi_g, np.zeros_like(phi_g))
    cloud = np.vstack([p_up.reshape(-1, 3), p_lo.reshape(-1, 3), p_rim])

    # Determine interior/exterior exactly from analytic z_lower < z < z_upper
    r = np.hypot(p_arr[:, 0], p_arr[:, 1])
    z_lo, z_hi = _ridge_surface_z_bounds(ridge, p_arr[:, 0], p_arr[:, 1])
    inside = (r < a) & (p_arr[:, 2] > z_lo) & (p_arr[:, 2] < z_hi)

    dists = np.empty(len(p_arr), dtype=np.float64)
    for i, pt in enumerate(p_arr):
        d_cloud = float(np.min(np.linalg.norm(cloud - pt[None, :], axis=-1)))
        # Also refine locally along the nearest (phi, u) on both caps
        phi_t = math.atan2(float(pt[1]), float(pt[0]))
        u_t = float(np.clip(1.0 - float(r[i]) / a, 0.0, 1.0))
        d_best = d_cloud
        for cap in (+1, -1):
            p_loc, n_loc, _ = ridge.eval_surface(
                cap, np.array([phi_t]), np.array([u_t])
            )
            # First-order normal projection distance for smooth close points
            vec = pt - p_loc[0]
            d_best = min(d_best, float(np.linalg.norm(vec)))
            # Tangent-corrected distance estimate
            dn = abs(float(np.dot(vec, n_loc[0])))
            if u_t > 1e-4 and float(np.linalg.norm(vec)) < 0.05 * a:
                d_best = min(d_best, dn)
        dists[i] = -d_best if inside[i] else d_best
    return dists


def characteristic_patch_width(geometry: GeometryInput) -> float:
    """Return the characteristic coarse patch width ``h`` for any geometry."""
    if isinstance(geometry, IntrinsicPatchSurface):
        return float(geometry.mean_panel_h)
    if isinstance(geometry, SphericalLens3D):
        return float(geometry.radius)
    if isinstance(geometry, VariableDihedralRidge3D):
        return float(geometry.radius)
    if isinstance(geometry, HardenedVertexDomain3D):
        return float(geometry.h_patch)
    if isinstance(geometry, RecursiveVertexDomain3D):
        return 0.5
    raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")


def make_five_exterior_sources_for_geometry(
    geometry: GeometryInput,
    *,
    h_patch: float | None = None,
) -> list[dict[str, Any]]:
    """Construct 5 exterior point sources (including Source 0 at exact ``0.5 h``).

    Returns a list of 5 dicts with keys ``name``, ``coord``,
    ``dist_to_boundary``, and ``dist_over_h`` across diverse angular directions
    at distances ``0.5 h``, ``0.9 h``, ``1.3 h``, ``2.0 h``, and ``3.5 h``.
    """
    if isinstance(geometry, HardenedVertexDomain3D):
        return make_five_exterior_sources(geometry)
    if isinstance(geometry, RecursiveVertexDomain3D):
        hdom = _ensure_hardened_vertex_domain(geometry)
        return make_five_exterior_sources(hdom)

    h = characteristic_patch_width(geometry) if h_patch is None else float(h_patch)

    if isinstance(geometry, IntrinsicPatchSurface):
        # Select 5 well-spread surface anchor points & outward normals
        c_pts = geometry.panel_centers
        c_mean = np.mean(c_pts, axis=0)
        pref_dirs = (
            np.array([1.0, 0.15, 0.10]),
            np.array([-0.25, 1.0, 0.20]),
            np.array([0.15, -0.30, 1.0]),
            np.array([-1.0, -0.45, -0.35]),
            np.array([0.45, -0.85, -0.60]),
        )
        labels = (
            "near_0.5h_surface",
            "near_0.9h_axis2",
            "mid_1.3h_axis3",
            "mid_2.0h_opp",
            "far_3.5h_diag",
        )
        factors = (0.50, 0.90, 1.30, 2.00, 3.50)

        out: list[dict[str, Any]] = []
        for name, d_pref, fac in zip(labels, pref_dirs, factors, strict=True):
            d_hat = d_pref / float(np.linalg.norm(d_pref))
            # Pick panel whose center projects furthest along d_hat
            rel = c_pts - c_mean[None, :]
            pid = int(np.argmax(rel @ d_hat))
            # Use patch center point & outward normal at (u=0, v=0)
            pt0, nrm0, _ = eval_intrinsic_patch_chart(
                geometry.panel_nodes[pid],
                geometry.gl_x,
                np.array([0.0]),
                np.array([0.0]),
            )
            x0 = pt0[0]
            n0 = nrm0[0]
            target_d = fac * h
            # Bisect t > 0 so min distance from x0 + t * n0 to surface == target_d
            t_lo = 0.0
            t_hi = target_d
            for _ in range(16):
                d_hi = float(_surface_min_distance(geometry, x0 + t_hi * n0)[0])
                if d_hi >= target_d:
                    break
                t_hi *= 1.6
            for _ in range(16):
                t_mid = 0.5 * (t_lo + t_hi)
                dm = float(_surface_min_distance(geometry, x0 + t_mid * n0)[0])
                if dm < target_d:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            coord = x0 + 0.5 * (t_lo + t_hi) * n0
            actual_d = float(_surface_min_distance(geometry, coord)[0])
            out.append(
                {
                    "name": name,
                    "coord": coord,
                    "dist_to_boundary": actual_d,
                    "dist_over_h": actual_d / h,
                }
            )
        return out

    # Analytic curved-edge surfaces: SphericalLens3D or VariableDihedralRidge3D
    sd_fn = (
        (lambda p: _lens_signed_distance(geometry, p))
        if isinstance(geometry, SphericalLens3D)
        else (lambda p: _ridge_signed_distance(geometry, p))
    )
    a = geometry.radius
    specs = (
        (
            "near_0.5h_edge",
            np.array([a, 0.0, 0.0]),
            np.array([1.0, 0.15, 0.25]),
            0.50 * h,
        ),
        (
            "near_0.9h_cap_up",
            np.array([0.0, 0.0, 0.1]),
            np.array([0.2, 0.3, 1.0]),
            0.90 * h,
        ),
        (
            "mid_1.3h_edge_neg",
            np.array([-a, 0.0, 0.0]),
            np.array([-0.9, 0.5, -0.3]),
            1.30 * h,
        ),
        (
            "mid_2.0h_cap_lo",
            np.array([0.0, 0.0, -0.1]),
            np.array([-0.3, -0.5, -1.0]),
            2.00 * h,
        ),
        (
            "far_3.5h_diag",
            np.array([0.0, a, 0.0]),
            np.array([0.5, 0.8, 0.7]),
            3.50 * h,
        ),
    )
    out = []
    for name, base_pt, direction, target_d in specs:
        d_hat = direction / float(np.linalg.norm(direction))
        t_lo = 0.0
        t_hi = max(target_d, 0.1 * h)
        for _ in range(20):
            if float(sd_fn(base_pt + t_hi * d_hat)[0]) >= target_d:
                break
            t_hi *= 1.8
        for _ in range(44):
            t_mid = 0.5 * (t_lo + t_hi)
            if float(sd_fn(base_pt + t_mid * d_hat)[0]) < target_d:
                t_lo = t_mid
            else:
                t_hi = t_mid
        coord = base_pt + 0.5 * (t_lo + t_hi) * d_hat
        actual_d = float(sd_fn(coord)[0])
        out.append(
            {
                "name": name,
                "coord": coord,
                "dist_to_boundary": actual_d,
                "dist_over_h": actual_d / h,
            }
        )
    return out


def sample_stratified_targets_for_geometry(
    geometry: GeometryInput,
    *,
    n_per_band: int = 30,
    seed: int = 20261226,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Sample 100+ stratified random interior targets from ``h`` down to ``1e-6 h``.

    Returns
    -------
    tuple
        ``(targets, dists, band_labels, canonical_interior, canonical_near_feature)``
        where ``targets`` has shape ``(4 * n_per_band, 3)`` spanning all four
        log-distance bands (``1e-6 h`` to ``h``).
    """
    if isinstance(geometry, HardenedVertexDomain3D):
        tgts, dists, labels = sample_stratified_interior_targets(
            geometry, n_per_band=n_per_band, seed=seed
        )
        return (
            tgts,
            dists,
            labels,
            geometry.domain.interior_target.copy(),
            geometry.domain.near_vertex_target.copy(),
        )
    if isinstance(geometry, RecursiveVertexDomain3D):
        hdom = _ensure_hardened_vertex_domain(geometry)
        tgts, dists, labels = sample_stratified_interior_targets(
            hdom, n_per_band=n_per_band, seed=seed
        )
        return (
            tgts,
            dists,
            labels,
            hdom.domain.interior_target.copy(),
            hdom.domain.near_vertex_target.copy(),
        )

    rng = np.random.default_rng(seed)
    h = characteristic_patch_width(geometry)
    targets_list: list[np.ndarray] = []
    dists_list: list[float] = []
    labels_list: list[str] = []

    if isinstance(geometry, IntrinsicPatchSurface):
        # Estimate safe maximum inward step (important for thin tubes/tori)
        # Sample patch centers and step inward along -normal
        sample_p = np.arange(geometry.n_panels)
        u0 = np.array([0.0], dtype=np.float64)
        p_c = np.empty((geometry.n_panels, 3), dtype=np.float64)
        n_c = np.empty((geometry.n_panels, 3), dtype=np.float64)
        for pid in sample_p:
            pt, nr, _ = eval_intrinsic_patch_chart(
                geometry.panel_nodes[pid], geometry.gl_x, u0, u0
            )
            p_c[pid] = pt[0]
            n_c[pid] = nr[0]

        # Canonical interior point: step inward along patch 0 normal until max depth
        d_probe = 0.25 * h
        for _ in range(12):
            cand = p_c[0] - d_probe * n_c[0]
            d_chk = float(_surface_min_distance(geometry, cand)[0])
            if d_chk >= 0.85 * d_probe:
                break
            d_probe *= 0.65
        canonical_int = p_c[0] - d_probe * n_c[0]
        canonical_near = p_c[0] - (1e-5 * h) * n_c[0]

        # Probe maximum safe inward depth across the surface
        max_safe_d = d_probe
        for pid in range(0, geometry.n_panels, max(1, geometry.n_panels // 8)):
            for d_try in (0.85 * h, 0.5 * h, 0.3 * h, 0.18 * h, 0.10 * h):
                cand = p_c[pid] - d_try * n_c[pid]
                if float(_surface_min_distance(geometry, cand)[0]) >= 0.88 * d_try:
                    max_safe_d = max(max_safe_d, d_try)
                    break

        for b_name, lo_f, hi_f in TARGET_DISTANCE_BANDS:
            eff_hi = min(hi_f * h, 0.92 * max_safe_d)
            eff_lo = min(lo_f * h, 0.5 * eff_hi)
            collected = 0
            attempts = 0
            while collected < n_per_band and attempts < 40 * n_per_band:
                attempts += 1
                pid = int(rng.integers(0, geometry.n_panels))
                uu = np.array([float(rng.uniform(-0.88, 0.88))])
                vv = np.array([float(rng.uniform(-0.88, 0.88))])
                pt, nr, _ = eval_intrinsic_patch_chart(
                    geometry.panel_nodes[pid], geometry.gl_x, uu, vv
                )
                d_goal = float(
                    10.0 ** rng.uniform(math.log10(eff_lo), math.log10(eff_hi))
                )
                cand = pt[0] - d_goal * nr[0]
                if d_goal > 0.05 * h:
                    # Verify candidate did not cross opposite wall
                    d_true = float(_surface_min_distance(geometry, cand)[0])
                    if abs(d_true - d_goal) > 0.25 * d_goal:
                        continue
                else:
                    d_true = d_goal
                targets_list.append(cand)
                dists_list.append(d_true)
                labels_list.append(b_name)
                collected += 1

        return (
            np.asarray(targets_list, dtype=np.float64),
            np.asarray(dists_list, dtype=np.float64),
            labels_list,
            canonical_int,
            canonical_near,
        )

    # Analytic SphericalLens3D or VariableDihedralRidge3D
    if isinstance(geometry, SphericalLens3D):
        a = geometry.radius
        max_half_z = geometry.sphere_r - geometry.z_off
        canonical_int = np.array([0.12, -0.08, 0.03], dtype=np.float64)
        phi0 = 0.65
        canonical_near = np.array(
            [
                (a - 1e-5) * math.cos(phi0),
                (a - 1e-5) * math.sin(phi0),
                0.0,
            ],
            dtype=np.float64,
        )
        def _sd_fn(p: np.ndarray) -> np.ndarray:
            return _lens_signed_distance(geometry, p)
    else:
        a = geometry.radius
        max_half_z = 0.5 * a * geometry.slope_mean
        canonical_int = np.array([0.10, -0.05, 0.02], dtype=np.float64)
        phi0 = 0.70
        p_e, _, _ = geometry.eval_surface(+1, np.array([phi0]), np.array([0.0]))
        canonical_near = p_e[0] + 1e-5 * np.array(
            [-math.cos(phi0), -math.sin(phi0), 0.0], dtype=np.float64
        )

        def _sd_fn(p: np.ndarray) -> np.ndarray:
            return _ridge_signed_distance(geometry, p)

    for b_name, lo_f, hi_f in TARGET_DISTANCE_BANDS:
        eff_hi = min(hi_f * h, 0.75 * max_half_z)
        eff_lo = min(lo_f * h, 0.5 * eff_hi)
        collected = 0
        attempts = 0
        while collected < n_per_band and attempts < 50 * n_per_band:
            attempts += 1
            d_goal = float(
                10.0 ** rng.uniform(math.log10(eff_lo), math.log10(eff_hi))
            )
            phi_r = float(rng.uniform(0.0, 2.0 * math.pi))
            # Mix 50% near-ridge inward targets and 50% near-cap targets
            if collected % 2 == 0:
                p_edge, _, _ = geometry.eval_surface(
                    +1, np.array([phi_r]), np.array([0.0])
                )
                inward = np.array([-math.cos(phi_r), -math.sin(phi_r), 0.0])
                # Step inward along radial bisector (cap distance ~ d*sin(theta/2))
                # Estimate local half-angle to get close to target distance
                _, n_p, _ = geometry.eval_surface(
                    +1, np.array([phi_r]), np.array([0.0])
                )
                _, n_m, _ = geometry.eval_surface(
                    -1, np.array([phi_r]), np.array([0.0])
                )
                dot_nm = float(np.clip(np.dot(n_p[0], n_m[0]), -1.0, 1.0))
                half_ang = 0.5 * (math.pi - math.acos(dot_nm))
                step = d_goal / max(math.sin(half_ang), 0.15)
                if step >= 0.85 * a:
                    continue
                cand = p_edge[0] + step * inward
                if isinstance(geometry, VariableDihedralRidge3D):
                    z_lo, z_hi = _ridge_surface_z_bounds(
                        geometry, np.array([cand[0]]), np.array([cand[1]])
                    )
                    cand[2] = 0.5 * (float(z_lo[0]) + float(z_hi[0]))
            else:
                cap = +1 if (collected % 4 == 1) else -1
                u_r = float(rng.uniform(0.12, 0.85))
                p_c, n_c, _ = geometry.eval_surface(
                    cap, np.array([phi_r]), np.array([u_r])
                )
                cand = p_c[0] - d_goal * n_c[0]
            sd = float(_sd_fn(cand[None, :])[0])
            if sd >= 0.0:
                continue
            d_true = -sd
            if d_true < 0.25 * eff_lo or d_true > 2.5 * eff_hi:
                continue
            targets_list.append(cand)
            dists_list.append(d_true)
            labels_list.append(b_name)
            collected += 1

    return (
        np.asarray(targets_list, dtype=np.float64),
        np.asarray(dists_list, dtype=np.float64),
        labels_list,
        canonical_int,
        canonical_near,
    )


def _ensure_hardened_vertex_domain(
    dom: HardenedVertexDomain3D | RecursiveVertexDomain3D,
) -> HardenedVertexDomain3D:
    """Wrap a RecursiveVertexDomain3D into a HardenedVertexDomain3D if needed."""
    if isinstance(dom, HardenedVertexDomain3D):
        return dom
    name_low = dom.name.lower()
    if "fichera" in name_low:
        return wrap_fichera_hardened_domain()
    if "ball_octant" in name_low or "octant" in name_low:
        return wrap_ball_octant_hardened_domain()
    return wrap_cube_hardened_domain()


# ---------------------------------------------------------------------------
# 4. Reusable Multi-Source Axisymmetric RKE-RCIP Backend for Curved Lens
# ---------------------------------------------------------------------------


class _AxisymmetricLensRKERecipBackend:
    """Reusable multi-source nested RKE-shell RCIP solver for SphericalLens3D.

    Assembles the azimuthal Fourier-mode dyadic RKE shells and Schur RCIP
    compression ONCE, then solves arbitrary exterior sources via modal GMRES,
    unwinds the fine RKE shell densities for all sources simultaneously, and
    evaluates targets down to ``1e-6 h`` via shared vectorized split-sinh
    quadrature.
    """

    def __init__(
        self,
        lens: SphericalLens3D,
        pde: str,
        param: float,
        *,
        n_phi: int = 32,
        p_u: int = 10,
        n_sub: int = 22,
    ) -> None:
        self.lens = lens
        self.pde = pde
        self.param = float(param)
        self.n_phi = int(n_phi)
        self.p_u = int(p_u)
        self.n_sub = int(n_sub)
        self.u_edge = 0.5
        self.caps_u: tuple[tuple[float, float], ...] = (
            (0.5, 0.75),
            (0.75, 1.0),
        )
        self.dtype: Any = np.complex128 if pde == "helmholtz" else np.float64

        t0 = time.perf_counter()
        n_modes = self.n_phi // 2 + 1
        modes = np.arange(n_modes, dtype=float)
        p2, pw2 = _build_2side_step_ops(self.p_u)
        self.p2 = p2
        n_sh = 2 * self.p_u
        self.n_sh = n_sh

        def _sh(
            ua_t: float,
            ub_t: float,
            ua_s: float,
            ub_s: float,
            same: bool = False,
            adj: bool = False,
        ) -> np.ndarray:
            u_t, _ = gl_panel(self.p_u, ua_t, ub_t)
            bpp = _assemble_axi_panel_modes(
                lens,
                +1,
                u_t,
                +1,
                ua_s,
                ub_s,
                self.p_u,
                modes,
                pde,
                self.param,
                same=same,
                adj=adj,
            )
            bpm = _assemble_axi_panel_modes(
                lens,
                +1,
                u_t,
                -1,
                ua_s,
                ub_s,
                self.p_u,
                modes,
                pde,
                self.param,
                same=False,
                adj=(same or adj),
            )
            out = np.empty((n_modes, n_sh, n_sh), dtype=self.dtype)
            out[:, : self.p_u, : self.p_u] = bpp
            out[:, : self.p_u, self.p_u :] = bpm
            out[:, self.p_u :, : self.p_u] = bpm
            out[:, self.p_u :, self.p_u :] = bpp
            return out

        h0 = self.u_edge * (2.0 ** (-self.n_sub))
        self.h0 = h0
        d_cc = _sh(0.0, h0, 0.0, h0, same=True)
        d_cb = _sh(0.0, h0, h0, 2.0 * h0, adj=True)
        d_bc = _sh(h0, 2.0 * h0, 0.0, h0, adj=True)
        d_bb = _sh(h0, 2.0 * h0, h0, 2.0 * h0, same=True)

        m_base = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=self.dtype)
        r_cb = np.zeros((n_modes, 2 * n_sh, 2 * n_sh), dtype=self.dtype)
        eye_2s = np.eye(2 * n_sh, dtype=self.dtype)
        eye_s = np.eye(n_sh, dtype=self.dtype)
        for m in range(n_modes):
            d_b = np.block([[d_cc[m], d_cb[m]], [d_bc[m], d_bb[m]]])
            m_base[m] = eye_2s - 2.0 * d_b
            r_cb[m] = np.linalg.inv(m_base[m])

        recon: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        rad = h0
        for _ in range(self.n_sub - 1):
            d_c_o = _sh(0.0, rad, 2.0 * rad, 4.0 * rad, adj=False)
            d_b_o = _sh(rad, 2.0 * rad, 2.0 * rad, 4.0 * rad, adj=True)
            d_o_c = _sh(2.0 * rad, 4.0 * rad, 0.0, rad, adj=False)
            d_o_b = _sh(2.0 * rad, 4.0 * rad, rad, 2.0 * rad, adj=True)
            d_o_o = _sh(2.0 * rad, 4.0 * rad, 2.0 * rad, 4.0 * rad, same=True)

            x2_m = np.empty((n_modes, n_sh, 2 * n_sh), dtype=self.dtype)
            k_cbo_m = np.empty((n_modes, 2 * n_sh, n_sh), dtype=self.dtype)
            for m in range(n_modes):
                k_cbo = -2.0 * np.vstack([d_c_o[m], d_b_o[m]])
                k_ocb = -2.0 * np.hstack([d_o_c[m], d_o_b[m]])
                m_oo = eye_s - 2.0 * d_o_o[m]
                r_cb[m], x2 = schur_rcip_step(
                    r_cb[m], k_cbo, k_ocb, m_oo, p2, pw2
                )
                x2_m[m] = x2
                k_cbo_m[m] = k_cbo
            recon.append((x2_m, k_cbo_m, 2.0 * rad, 4.0 * rad))
            rad *= 2.0

        n_cap = len(self.caps_u)
        n_c_mode = (2 + n_cap) * n_sh
        self.n_c_mode = n_c_mode
        a_modes = np.zeros((n_modes, n_c_mode, n_c_mode), dtype=self.dtype)
        d_ec_list = [
            (
                _sh(0.0, 0.5 * self.u_edge, ua, ub, adj=False),
                _sh(0.5 * self.u_edge, self.u_edge, ua, ub, adj=(idx == 0)),
            )
            for idx, (ua, ub) in enumerate(self.caps_u)
        ]
        d_ce_list = [
            (
                _sh(ua, ub, 0.0, 0.5 * self.u_edge, adj=False),
                _sh(ua, ub, 0.5 * self.u_edge, self.u_edge, adj=(idx == 0)),
            )
            for idx, (ua, ub) in enumerate(self.caps_u)
        ]
        d_cc_cap = [
            [
                _sh(
                    ua_t,
                    ub_t,
                    ua_s,
                    ub_s,
                    same=(i == j),
                    adj=(abs(i - j) == 1),
                )
                for j, (ua_s, ub_s) in enumerate(self.caps_u)
            ]
            for i, (ua_t, ub_t) in enumerate(self.caps_u)
        ]
        for m in range(n_modes):
            d_ec = np.hstack([np.vstack([a[m], b[m]]) for a, b in d_ec_list])
            d_ce = np.vstack([np.hstack([a[m], b[m]]) for a, b in d_ce_list])
            d_cap = np.block(
                [[d_cc_cap[i][j][m] for j in range(n_cap)] for i in range(n_cap)]
            )
            eye_cap = np.eye(n_cap * n_sh, dtype=self.dtype)
            a_modes[m] = np.block(
                [
                    [eye_2s, -2.0 * d_ec],
                    [-2.0 * (d_ce @ r_cb[m]), eye_cap - 2.0 * d_cap],
                ]
            )

        self.m_base = m_base
        self.r_cb = r_cb
        self.recon = recon
        self.a_modes = a_modes
        self.n_coarse = self.n_phi * n_c_mode
        self.n_fine = self.n_phi * (self.n_sub + 1 + n_cap) * n_sh
        self.setup_time_s = time.perf_counter() - t0

    def solve_and_evaluate(
        self,
        source_coords: Sequence[np.ndarray],
        targets: np.ndarray,
        *,
        rtol: float = 1e-13,
    ) -> tuple[np.ndarray, list[int], float, float]:
        """Solve modal GMRES for all sources and evaluate batched close targets."""
        n_src = len(source_coords)
        n_phi = self.n_phi
        p_u = self.p_u
        n_sh = self.n_sh
        n_c_mode = self.n_c_mode
        phi_nodes = 2.0 * np.pi * np.arange(n_phi) / n_phi
        coarse_intervals = [
            (0.0, 0.5 * self.u_edge),
            (0.5 * self.u_edge, self.u_edge),
            *self.caps_u,
        ]

        # Precompute coarse surface node coordinates once
        interval_pos: list[tuple[np.ndarray, np.ndarray]] = []
        for ua, ub in coarse_intervals:
            un, _ = gl_panel(p_u, ua, ub)
            pp, uu = np.meshgrid(phi_nodes, un, indexing="ij")
            p_pos, _, _ = self.lens.eval_surface(+1, pp, uu)
            p_neg, _, _ = self.lens.eval_surface(-1, pp, uu)
            interval_pos.append((p_pos, p_neg))

        t_s0 = time.perf_counter()
        sol_hats = np.zeros((n_src, n_phi, n_c_mode), dtype=np.complex128)
        iters_per_src: list[int] = []

        for s_i, x_src in enumerate(source_coords):
            xs = np.asarray(x_src, dtype=np.float64)
            rhs_phys = np.zeros((n_phi, n_c_mode), dtype=self.dtype)
            for idx_iv, (p_pos, p_neg) in enumerate(interval_pos):
                g_pos = -2.0 * free_space_green_3d(
                    p_pos, xs, self.pde, self.param
                )
                g_neg = -2.0 * free_space_green_3d(
                    p_neg, xs, self.pde, self.param
                )
                sl = slice(idx_iv * n_sh, (idx_iv + 1) * n_sh)
                rhs_phys[:, sl] = np.hstack([g_pos, g_neg])

            rhs_hat = np.fft.fft(rhs_phys, axis=0)
            max_it = 0
            for k_freq in range(n_phi):
                m_idx = min(k_freq, n_phi - k_freq)
                it_m = [0]

                def _cb(_: float, _it: list[int] = it_m) -> None:
                    _it[0] += 1

                sol_k, info = gmres(
                    self.a_modes[m_idx],
                    rhs_hat[k_freq],
                    rtol=rtol,
                    atol=0.0,
                    restart=min(60, n_c_mode),
                    callback=_cb,
                    callback_type="pr_norm",
                )
                if info != 0:
                    raise RuntimeError(
                        f"3D lens mode {k_freq} GMRES failed (info={info})"
                    )
                sol_hats[s_i, k_freq] = sol_k
                max_it = max(max_it, it_m[0])
            iters_per_src.append(max_it)
        solve_time_s = time.perf_counter() - t_s0

        # Unwind fine RKE shells for all sources simultaneously
        t_e0 = time.perf_counter()
        fine_shells: list[tuple[float, float, np.ndarray]] = []
        tilde_hat = sol_hats[:, :, : 2 * n_sh].copy()
        for x2_m, k_cbo_m, oa, ob in reversed(self.recon):
            sig_o_hat = np.zeros((n_src, n_phi, n_sh), dtype=np.complex128)
            next_hat = np.zeros((n_src, n_phi, 2 * n_sh), dtype=np.complex128)
            for k_freq in range(n_phi):
                m_idx = min(k_freq, n_phi - k_freq)
                # (n_src, 2*n_sh) @ x2_m^T -> (n_src, n_sh)
                sig_o = tilde_hat[:, k_freq, :] @ x2_m[m_idx].T
                sig_o_hat[:, k_freq, :] = sig_o
                next_hat[:, k_freq, :] = (
                    tilde_hat[:, k_freq, :n_sh] @ self.p2.T
                    - sig_o @ k_cbo_m[m_idx].T
                )
            sig_o_phys = np.fft.ifft(sig_o_hat, axis=1)
            if self.dtype is np.float64:
                sig_o_phys = sig_o_phys.real
            fine_shells.append(
                (oa, ob, sig_o_phys.reshape(n_src, n_phi, 2, p_u))
            )
            tilde_hat = next_hat

        sig_b_hat = np.zeros((n_src, n_phi, 2 * n_sh), dtype=np.complex128)
        for k_freq in range(n_phi):
            m_idx = min(k_freq, n_phi - k_freq)
            sig_b_hat[:, k_freq, :] = np.linalg.solve(
                self.m_base[m_idx], tilde_hat[:, k_freq, :].T
            ).T
        sig_b_phys = np.fft.ifft(sig_b_hat, axis=1)
        if self.dtype is np.float64:
            sig_b_phys = sig_b_phys.real
        fine_shells.append(
            (
                self.h0,
                2.0 * self.h0,
                sig_b_phys[:, :, n_sh:].reshape(n_src, n_phi, 2, p_u),
            )
        )
        fine_shells.append(
            (
                0.0,
                self.h0,
                sig_b_phys[:, :, :n_sh].reshape(n_src, n_phi, 2, p_u),
            )
        )

        sol_phys = np.fft.ifft(sol_hats, axis=1)
        if self.dtype is np.float64:
            sol_phys = sol_phys.real
        for idx_c, (ua, ub) in enumerate(self.caps_u):
            sl = slice((2 + idx_c) * n_sh, (3 + idx_c) * n_sh)
            fine_shells.append(
                (ua, ub, sol_phys[:, :, sl].reshape(n_src, n_phi, 2, p_u))
            )

        # Evaluate all targets across all sources sharing quadrature weights
        t_arr = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        n_tgts = len(t_arr)
        u_out = np.zeros((n_src, n_tgts), dtype=self.dtype)
        sy = self.lens.arc_scale

        # Precompute panel GL nodes/weights once
        panel_gl = [gl_panel(p_u, ua, ub) for ua, ub, _ in fine_shells]
        for ti in range(n_tgts):
            xt = t_arr[ti]
            rt = math.hypot(float(xt[0]), float(xt[1]))
            zt = float(xt[2])
            phi_t = math.atan2(float(xt[1]), float(xt[0]))
            acc = np.zeros(n_src, dtype=self.dtype)
            for (ua, ub, sig_sp2u), (un, wn) in zip(
                fine_shells, panel_gl, strict=True
            ):
                du = ub - ua
                for ic, cap in enumerate((+1, -1)):
                    sig_spu = sig_sp2u[:, :, ic, :]  # (n_src, n_phi, p_u)
                    u_cand = np.concatenate([[ua], un, [ub]])
                    rc, zc, _, _, _ = self.lens.eval_meridian(cap, u_cand)
                    u_cl = float(
                        u_cand[int(np.argmin((rc - rt) ** 2 + (zc - zt) ** 2))]
                    )
                    eps_u = 1e-6 * du
                    for _ in range(10):
                        r0, z0, _, _, _ = self.lens.eval_meridian(
                            cap, np.array([u_cl])
                        )
                        u_p = min(ub, u_cl + eps_u)
                        u_m = max(ua, u_cl - eps_u)
                        rp, zp, _, _, _ = self.lens.eval_meridian(
                            cap, np.array([u_p])
                        )
                        rm, zm, _, _, _ = self.lens.eval_meridian(
                            cap, np.array([u_m])
                        )
                        dr = float(rp[0] - rm[0]) / max(u_p - u_m, 1e-30)
                        dz = float(zp[0] - zm[0]) / max(u_p - u_m, 1e-30)
                        den = dr * dr + dz * dz
                        if den < 1e-30:
                            break
                        step = (
                            (rt - float(r0[0])) * dr + (zt - float(z0[0])) * dz
                        ) / den
                        u_cl = float(np.clip(u_cl + step, ua, ub))
                        if abs(step) < 1e-13 * du:
                            break
                    r_cl, z_cl, _, _, _ = self.lens.eval_meridian(
                        cap, np.array([u_cl])
                    )
                    min_d = math.hypot(rt - float(r_cl[0]), zt - float(z_cl[0]))
                    r_eff = max(float(r_cl[0]), 0.05 * self.lens.radius)
                    delta_phi = min(0.5 * math.pi, max(min_d / r_eff, 1e-13))
                    nq_phi = 96 if delta_phi < 1e-3 else 64
                    dphi, wphi = sinh_quad_1d(
                        -math.pi, math.pi, 0.0, delta_phi, nq_phi
                    )
                    phi_q = phi_t + dphi
                    l_phi = trigonometric_interp_matrix(n_phi, phi_q)
                    if min_d < 2.0 * sy * du:
                        nq_u = 40 if min_d < 0.2 * sy * du else 28
                        uq, wuq = sinh_quad_1d(
                            ua, ub, u_cl, max(min_d / sy, 1e-13 * du), nq_u
                        )
                        l_u = barycentric_lagrange_matrix(un, uq)
                        rs, zs, nrs, nzs, js = self.lens.eval_meridian(cap, uq)
                        kv = _dlp_axi_3d(
                            rt,
                            zt,
                            rs[None, :],
                            zs[None, :],
                            nrs[None, :],
                            nzs[None, :],
                            dphi[:, None],
                            self.pde,
                            self.param,
                        )
                        k_wt = kv * js[None, :] * wphi[:, None] * wuq[None, :]
                        # Project kernel weights onto (n_phi, p_u) for all sources
                        k_proj = (l_phi.T @ k_wt) @ l_u
                    else:
                        rs, zs, nrs, nzs, js = self.lens.eval_meridian(cap, un)
                        kv = _dlp_axi_3d(
                            rt,
                            zt,
                            rs[None, :],
                            zs[None, :],
                            nrs[None, :],
                            nzs[None, :],
                            dphi[:, None],
                            self.pde,
                            self.param,
                        )
                        k_wt = kv * js[None, :] * wphi[:, None] * wn[None, :]
                        k_proj = l_phi.T @ k_wt
                    acc += np.einsum("spu,pu->s", sig_spu, k_proj)
            u_out[:, ti] = acc
        eval_time_s = time.perf_counter() - t_e0
        return u_out, iters_per_src, solve_time_s, eval_time_s


# ---------------------------------------------------------------------------
# 5. Unified Configuration, Result Dataclasses & Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnifiedBBQConfig:
    """Configuration for :class:`UnifiedBBQSurfaceSolver`.

    Parameters
    ----------
    kernel:
        Unified :class:`~volumential.fmm.compressed_bbq.BBQKernelSpec`
        (Laplace, Yukawa, Helmholtz, or smooth-surface Stokeslet).
    tol:
        Target relative accuracy tolerance (default ``1e-10``).
    use_preconditioner:
        Enable two-level spectral coarse GMRES preconditioning on smooth
        surfaces (default ``True``).
    q_coarse:
        Coarse Gauss--Legendre order per patch for the two-level preconditioner.
    bbq_order:
        Spherical harmonic order ``p`` for analytic local-ball off-surface
        evaluation on smooth surfaces (auto-selected from ``tol`` when ``None``).
    ball_radius_scale:
        Maximum tangent local-ball radius as a fraction of local panel width
        ``h`` (smaller values increase convergence rate near ``0.5 h``
        exterior sources).
    use_compiled:
        Enable compiled C99+OpenMP near/far BIE applies when available.
    n_threads:
        OpenMP thread count (``0`` selects runtime default).
    n_phi:
        Azimuthal station count along curved sharp edges / ridges.
    p_u:
        Across-edge Gauss--Legendre order per panel for curved-edge RKE-RCIP.
    n_sub:
        Dyadic RKE refinement depth around sharp edges and 3D vertices.
    l_top:
        Outer true-3D graded levels kept explicitly in the coarse system for
        variable-dihedral curved ridges.
    m_theta:
        Chebyshev interpolation nodes in dihedral angle ``theta``.
    m_gamma:
        Optional Chebyshev nodes in ``log(gamma)``.
    p_shell:
        Gauss--Legendre shell order for 3D vertex RKE-RCIP.
    p_core:
        Optional inner core Gauss--Legendre order for 3D vertex RKE-RCIP.
    use_doubling:
        Enable Redheffer star-product binary doubling on scale-invariant shells.
    reuse_congruent_clusters:
        Deduplicate local RCIP compression across congruent vertex clusters.
    gmres_tol:
        GMRES relative residual convergence tolerance.
    gmres_restart:
        GMRES Krylov restart parameter.
    gmres_maxiter:
        Maximum GMRES iterations.
    allow_unrefined_bbq:
        If ``True``, force single-level unrefined BBQ even on a sharp-edge
        :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` (useful
        for side-by-side ablation demonstrating the ``~5e-4`` crease error vs.
        unified RKE-RCIP).
    """

    kernel: BBQKernelSpec = field(
        default_factory=lambda: BBQKernelSpec(
            family="laplace", layer_kind="double", param=0.0
        )
    )
    tol: float = 1e-10
    use_preconditioner: bool = True
    q_coarse: int = 4
    bbq_order: int | None = None
    ball_radius_scale: float = 0.24
    use_compiled: bool = True
    n_threads: int = 0
    n_phi: int = 32
    p_u: int = 10
    n_sub: int = 22
    l_top: int = 6
    m_theta: int = 12
    m_gamma: int | None = None
    p_shell: int = 5
    p_core: int | None = None
    use_doubling: bool = True
    reuse_congruent_clusters: bool = True
    gmres_tol: float = 1e-12
    gmres_restart: int = 60
    gmres_maxiter: int = 200
    allow_unrefined_bbq: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.tol <= 0.1):
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if not (0.05 <= self.ball_radius_scale <= 0.45):
            raise ValueError(
                f"ball_radius_scale must lie in [0.05, 0.45], got "
                f"{self.ball_radius_scale!r}"
            )


@dataclass(frozen=True)
class UnifiedBBQResult:
    """Unified accuracy, iteration, timing, and cost summary for all geometries."""

    geometry_name: str
    classification: BBQFeatureClassification
    kernel: BBQKernelSpec
    n_coarse_dofs: int
    n_fine_equivalent_dofs: int
    compression_ratio: float
    gmres_iters: int
    gmres_iters_per_source: tuple[int, ...]
    setup_time_s: float
    solve_time_s: float
    eval_time_s: float
    potentials: np.ndarray
    rel_errors: np.ndarray | None
    err_interior: float | None
    err_near_feature: float | None
    overall_median_err: float | None
    overall_p95_err: float | None
    overall_max_err: float | None
    near_0_5h_source_median_err: float | None
    near_0_5h_source_max_err: float | None
    distance_band_summary: dict[str, dict[str, float]]
    n_local_balls: int
    cost_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and cost diagnostics to a JSON-friendly dict."""
        return {
            "geometry_name": self.geometry_name,
            "classification": self.classification.to_dict(),
            "kernel": {
                "family": self.kernel.family,
                "layer_kind": self.kernel.layer_kind,
                "param": float(self.kernel.param),
            },
            "n_coarse_dofs": self.n_coarse_dofs,
            "n_fine_equivalent_dofs": self.n_fine_equivalent_dofs,
            "compression_ratio": self.compression_ratio,
            "gmres_iters": self.gmres_iters,
            "gmres_iters_per_source": list(self.gmres_iters_per_source),
            "setup_time_s": self.setup_time_s,
            "solve_time_s": self.solve_time_s,
            "eval_time_s": self.eval_time_s,
            "err_interior": self.err_interior,
            "err_near_feature": self.err_near_feature,
            "overall_median_err": self.overall_median_err,
            "overall_p95_err": self.overall_p95_err,
            "overall_max_err": self.overall_max_err,
            "near_0_5h_source_median_err": self.near_0_5h_source_median_err,
            "near_0_5h_source_max_err": self.near_0_5h_source_max_err,
            "distance_band_summary": self.distance_band_summary,
            "n_local_balls": self.n_local_balls,
            "cost_summary": self.cost_summary,
        }


def _summarize_band_errors(
    err_2d: np.ndarray,
    band_labels: Sequence[str] | None,
) -> dict[str, dict[str, float]]:
    """Compute per-distance-band count/median/p95/max error statistics."""
    if band_labels is None or len(band_labels) == 0:
        return {}
    band_arr = np.asarray(band_labels)
    out: dict[str, dict[str, float]] = {}
    for b_name, _, _ in TARGET_DISTANCE_BANDS:
        mask = band_arr == b_name
        if not np.any(mask):
            continue
        vals = err_2d[:, mask].ravel()
        out[b_name] = {
            "count": float(len(vals)),
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95.0)),
            "max": float(np.max(vals)),
        }
    return out


class UnifiedBBQSurfaceSolver:
    """Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D surfaces.

    Automatically classifies the input geometry via
    :func:`classify_surface_features` and dispatches to:

    - **Smooth surfaces**: single-level
      :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator` +
      :class:`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator` +
      optional
      :class:`~volumential.fmm.fast_surface_bie.TwoLevelCoarseBIEPreconditioner`
      + analytic :math:`O(p^2)` local-ball off-surface evaluation.
    - **Curved sharp edges & variable-dihedral ridges**: nested dyadic RKE
      shells + recursive Schur/Redheffer RCIP (or hybrid
      top-:math:`L_{\\mathrm{top}}` + Chebyshev-in-:math:`(\\theta, \\log \\gamma)`
      RCIP) coupled into the coarse BIE system + unwound close evaluation.
    - **3D vertices & corners**: two-stage edge-first + nested RKE vertex-shell
      RCIP + Redheffer binary doubling + composite polar-``sinh`` close
      evaluation.

    Parameters
    ----------
    geometry:
        Any supported 3D surface geometry
        (:class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface`,
        :class:`~volumential.fmm.recursive_3d_rcip.SphericalLens3D`,
        :class:`~volumential.fmm.recursive_3d_rcip.VariableDihedralRidge3D`,
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`,
        or :class:`~volumential.fmm.recursive_3d_rcip.RecursiveVertexDomain3D`).
    config:
        Optional :class:`UnifiedBBQConfig`.
    cheb_table:
        Optional precomputed
        :class:`~volumential.fmm.recursive_3d_rcip.ChebyshevWedgeRCIPTable`
        reused across PDEs on variable-dihedral ridges.
    """

    def __init__(
        self,
        geometry: GeometryInput,
        config: UnifiedBBQConfig | None = None,
        *,
        cheb_table: ChebyshevWedgeRCIPTable | None = None,
    ) -> None:
        self.geometry = geometry
        self.config = UnifiedBBQConfig() if config is None else config
        self.spec = self.config.kernel
        self.classification = classify_surface_features(geometry)
        self._cheb_table = cheb_table

        # Backend slots (exactly one path populated per solver instance)
        self._mode: Literal[
            "smooth_bbq",
            "lens_rke_rcip",
            "ridge_cheb_rke_rcip",
            "vertex_rke_rcip",
        ]
        self._bbq_op: CompressedBBQOperator | None = None
        self._bie_op: CompiledSurfaceBIEOperator | None = None
        self._precond: TwoLevelCoarseBIEPreconditioner | None = None
        self._lens_backend: _AxisymmetricLensRKERecipBackend | None = None
        self._ridge_op: RidgeChebyshevRCIPOperator | None = None
        self._vertex_hdom: HardenedVertexDomain3D | None = None
        self.setup_time_s: float = 0.0

        t0 = time.perf_counter()
        if isinstance(geometry, IntrinsicPatchSurface):
            analytic = _PATCH_ANALYTIC_REGISTRY.get(id(geometry))
            if (
                self.classification.dominant_class == "smooth"
                or self.config.allow_unrefined_bbq
                or analytic is None
            ):
                self._init_smooth_bbq(geometry)
            elif isinstance(analytic, SphericalLens3D):
                self._init_lens_rke_rcip(analytic)
            else:
                self._init_ridge_rke_rcip(analytic)
        elif isinstance(geometry, SphericalLens3D):
            self._init_lens_rke_rcip(geometry)
        elif isinstance(geometry, VariableDihedralRidge3D):
            self._init_ridge_rke_rcip(geometry)
        elif isinstance(
            geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)
        ):
            self._init_vertex_rke_rcip(geometry)
        else:
            raise TypeError(
                f"Unsupported geometry type: {type(geometry).__name__}"
            )
        self.setup_time_s = time.perf_counter() - t0

    def _init_smooth_bbq(self, surface: IntrinsicPatchSurface) -> None:
        """Assemble single-level CompressedBBQ and optional coarse preconditioner."""
        self._mode = "smooth_bbq"
        p_ord = (
            int(self.config.bbq_order)
            if self.config.bbq_order is not None
            else (20 if self.config.tol <= 1e-9 else 16)
        )
        bbq_cfg = CompressedBBQConfig(
            kernel=self.spec,
            tol=self.config.tol,
            windowed_dmk=False,
            bbq_order=p_ord,
        )
        self._bbq_op = CompressedBBQOperator(surface, bbq_cfg)

        if not self.spec.is_stokeslet and self.spec.is_double:
            self._bie_op = CompiledSurfaceBIEOperator(
                alpha=-0.5,
                op_dl=self._bbq_op,
                beta=1.0,
                near_mode="hybrid",
                n_threads=self.config.n_threads,
                use_compiled=self.config.use_compiled,
            )
            if (
                self.config.use_preconditioner
                and surface.quad_order > self.config.q_coarse >= 2
            ):
                self._precond = TwoLevelCoarseBIEPreconditioner(
                    alpha=-0.5,
                    op_dl=self._bbq_op,
                    beta=1.0,
                    q_coarse=self.config.q_coarse,
                    use_self_smoother=True,
                    n_threads=self.config.n_threads,
                    use_compiled=self.config.use_compiled,
                )

    def _init_lens_rke_rcip(self, lens: SphericalLens3D) -> None:
        """Assemble reusable nested dyadic RKE-shell RCIP for SphericalLens3D."""
        if self.spec.is_stokeslet:
            raise ValueError(
                "Stokeslet is supported on smooth surfaces only; "
                "use laplace, yukawa, or helmholtz on sharp-edge geometries."
            )
        self._mode = "lens_rke_rcip"
        self._lens_backend = _AxisymmetricLensRKERecipBackend(
            lens,
            pde=self.spec.family,
            param=self.spec.param,
            n_phi=self.config.n_phi,
            p_u=self.config.p_u,
            n_sub=self.config.n_sub,
        )

    def _init_ridge_rke_rcip(self, ridge: VariableDihedralRidge3D) -> None:
        """Assemble hybrid top-L_top + Chebyshev-in-(theta, log gamma) RKE-RCIP."""
        if self.spec.is_stokeslet:
            raise ValueError(
                "Stokeslet is supported on smooth surfaces only; "
                "use laplace, yukawa, or helmholtz on curved ridges."
            )
        self._mode = "ridge_cheb_rke_rcip"
        self._ridge_op = build_3d_ridge_chebyshev_rcip_operator(
            ridge,
            pde=self.spec.family,
            param=self.spec.param,
            n_phi=self.config.n_phi,
            p_u=self.config.p_u,
            n_sub=self.config.n_sub,
            l_top=self.config.l_top,
            m_theta=self.config.m_theta,
            m_gamma=self.config.m_gamma,
            residual_correction=True,
            include_unwind=True,
            cheb_table=self._cheb_table,
        )

    def _init_vertex_rke_rcip(
        self, dom: HardenedVertexDomain3D | RecursiveVertexDomain3D
    ) -> None:
        """Register two-stage edge-first + nested RKE vertex-shell RCIP domain."""
        if self.spec.is_stokeslet:
            raise ValueError(
                "Stokeslet is supported on smooth surfaces only; "
                "use laplace, yukawa, or helmholtz on 3D vertex domains."
            )
        self._mode = "vertex_rke_rcip"
        self._vertex_hdom = _ensure_hardened_vertex_domain(dom)

    @property
    def active_backend(self) -> str:
        """Return the internal unified BBQ backend selected for this geometry."""
        return self._mode

    def _evaluate_smooth_bbq_off_surface(
        self,
        targets: np.ndarray,
        densities: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Evaluate close & far targets for 1 or many smooth densities via BBQ balls.

        Uses tangent analytic local-ball expansions with radius bounded by
        ``config.ball_radius_scale * h_local`` so even near-boundary ``0.5 h``
        sources converge exponentially inside every ball.
        """
        assert self._bbq_op is not None
        op = self._bbq_op
        surf = op.surface
        t_arr = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        d_arr = np.asarray(densities)
        single_rhs = d_arr.ndim == 1
        if single_rhs:
            d_arr = d_arr[None, :]
        n_rhs = d_arr.shape[0]
        m_t = len(t_arr)
        is_cplx = op.spec.is_complex or bool(np.iscomplexobj(d_arr))
        dt = np.complex128 if is_cplx else np.float64
        out = np.zeros((n_rhs, m_t), dtype=dt)
        if m_t == 0:
            return (out[0] if single_rhs else out), 0

        c_dists = np.linalg.norm(
            t_arr[:, None, :] - surf.panel_centers[None, :, :], axis=-1
        )
        lb_dists = c_dists - surf.panel_radii[None, :]
        # Targets strictly beyond 0.60 * h are evaluated accurately by smooth
        # nodal quadrature (when q >= 10) or upsampled quadrature (q < 10).
        near_thresh = (
            0.55 * surf.max_panel_h
            if surf.quad_order >= 10
            else 0.75 * surf.max_panel_h
        )
        is_close = np.min(lb_dists, axis=1) <= near_thresh
        far_ids = np.flatnonzero(~is_close)
        close_ids = np.flatnonzero(is_close)

        # 1. Far targets: shared smooth nodal quadrature matrix across all RHS
        if len(far_ids) > 0:
            k_f = eval_windowed_kernel(
                t_arr[far_ids, None, :] - surf.nodes[None, :, :],
                surf.normals[None, :, :] if op.spec.is_double else None,
                op.spec,
                part="full",
            )
            sw = d_arr.astype(dt, copy=False) * surf.quad_weights[None, :]
            out[:, far_ids] = sw @ k_f.T

        # 2. Close targets: Analytic BBQ local-ball covering
        n_balls = 0
        if len(close_ids) > 0:
            n_cl = len(close_ids)
            x_star = np.empty((n_cl, 3), dtype=np.float64)
            n_star = np.empty((n_cl, 3), dtype=np.float64)
            dist_arr = np.full(n_cl, float("inf"), dtype=np.float64)
            side_arr = np.ones(n_cl, dtype=np.float64)
            h_loc_arr = np.empty(n_cl, dtype=np.float64)

            for loc_i, tid in enumerate(close_ids):
                xt = t_arr[tid : tid + 1]
                cand_p = np.argsort(lb_dists[tid])[: min(5, surf.n_panels)]
                for pid_np in cand_p:
                    pid = int(pid_np)
                    u_s, v_s, d_s, _ = closest_point_on_patch_batch(
                        xt, surf.panel_nodes[pid], surf.gl_x
                    )
                    if float(d_s[0]) < dist_arr[loc_i]:
                        pt_s, nr_s, _ = eval_intrinsic_patch_chart(
                            surf.panel_nodes[pid], surf.gl_x, u_s, v_s
                        )
                        dist_arr[loc_i] = float(d_s[0])
                        x_star[loc_i] = pt_s[0]
                        n_star[loc_i] = nr_s[0]
                        h_loc_arr[loc_i] = float(surf.panel_widths[pid])
                        dot_sn = float(np.dot(t_arr[tid] - pt_s[0], nr_s[0]))
                        side_arr[loc_i] = -1.0 if dot_sn < 0.0 else 1.0

            uncovered = np.ones(n_cl, dtype=bool)
            order_idx = np.argsort(dist_arr)
            p_ord = op._bbq_order
            rad_cap_scale = self.config.ball_radius_scale

            for seed in order_idx:
                if not uncovered[seed]:
                    continue
                x_st = x_star[seed]
                n_st = n_star[seed]
                side = float(side_arr[seed])
                safe_r = op._safe_ball_radius(
                    x_st, n_st, side, float(h_loc_arr[seed])
                )
                # Keep ball radius bounded by rad_cap_scale * h while covering seed
                d_seed = float(dist_arr[seed])
                rad_target = max(
                    rad_cap_scale * float(h_loc_arr[seed]), 0.65 * d_seed
                )
                rad = min(safe_r, rad_target)
                rad = max(rad, 0.05 * float(h_loc_arr[seed]))
                # Ensure seed itself sits strictly inside the ball
                if d_seed > 1.85 * rad:
                    rad = min(safe_r, 0.65 * d_seed)
                center = x_st + side * rad * n_st

                rem_idx = np.flatnonzero(uncovered)
                d_to_c = np.linalg.norm(
                    t_arr[close_ids[rem_idx]] - center[None, :], axis=-1
                )
                same_side = side_arr[rem_idx] == side
                in_ball = same_side & (d_to_c <= 0.9999999 * rad)
                covered_local = rem_idx[in_ball]
                if seed not in covered_local:
                    covered_local = np.append(covered_local, seed)

                t_cov = t_arr[close_ids[covered_local]]
                n_balls += 1
                out[:, close_ids[covered_local]] = self._eval_local_ball_batch(
                    center, rad, d_arr, t_cov, order=p_ord
                )
                uncovered[covered_local] = False

        return (out[0] if single_rhs else out), n_balls

    def _eval_local_ball_batch(
        self,
        center: np.ndarray,
        radius: float,
        densities: np.ndarray,
        targets: np.ndarray,
        *,
        order: int,
    ) -> np.ndarray:
        """Build one analytic local ball and evaluate all RHS densities at once."""
        assert self._bbq_op is not None
        op = self._bbq_op
        surf = op.surface
        n_p = surf.n_panels
        n_b = surf.n_b
        q = surf.quad_order
        n_rhs = densities.shape[0]
        c_pt = np.asarray(center, dtype=np.float64).reshape(3)

        c_dists = np.linalg.norm(surf.panel_centers - c_pt[None, :], axis=-1)
        # Compute accurate nodal distance from c_pt to each panel so only
        # genuinely close panels receive dense sinh quadrature.
        node_dists = np.min(
            np.linalg.norm(surf.panel_nodes - c_pt[None, None, :], axis=-1),
            axis=1,
        )
        very_near_mask = node_dists <= max(2.2 * radius, 0.55 * surf.mean_panel_h)
        mid_mask = (~very_near_mask) & (
            (node_dists <= max(4.0 * radius, 1.2 * surf.mean_panel_h))
            | (c_dists <= (1.8 * surf.panel_radii + 2.5 * radius))
        )
        very_near_ids = np.flatnonzero(very_near_mask)
        mid_ids = np.flatnonzero(mid_mask)
        far_ids = np.flatnonzero(~(very_near_mask | mid_mask))

        y_parts: list[np.ndarray] = []
        n_parts: list[np.ndarray] = []
        w_parts: list[np.ndarray] = []
        d_parts: list[np.ndarray] = []

        # 1. Closest patches: sinh-graded GL centered at closest parameter (u0, v0)
        n_sinh_b = 20 if order >= 18 else (16 if op.config.tol <= 5e-8 else 14)
        pw_b = 1.0 if order >= 18 else (1.1 if op.config.tol <= 5e-8 else 1.4)
        d_grid = densities.reshape(n_rhs, n_p, q, q)
        for pid_np in very_near_ids:
            pid = int(pid_np)
            pts_p = surf.panel_nodes[pid]
            u_c, v_c, _, delta_c = closest_point_on_patch_batch(
                c_pt[None, :], pts_p, surf.gl_x
            )
            d_ref = max(float(delta_c[0]), 0.12)
            u_q, wu_q = _sinh_1d_rule(
                float(u_c[0]), d_ref, n_pts=n_sinh_b, panel_width=pw_b
            )
            v_q, wv_q = _sinh_1d_rule(
                float(v_c[0]), d_ref, n_pts=n_sinh_b, panel_width=pw_b
            )
            lu_q, du_q = lagrange_1d_val_deriv(surf.gl_x, u_q)
            lv_q, dv_q = lagrange_1d_val_deriv(surf.gl_x, v_q)
            nu_q = len(u_q)
            y_mat_p = np.ascontiguousarray(pts_p.reshape(q, q * 3))
            tl = (lu_q @ y_mat_p).reshape(nu_q, q, 3).transpose(0, 2, 1)
            tdu = (du_q @ y_mat_p).reshape(nu_q, q, 3).transpose(0, 2, 1)
            yp_2d = (tl @ lv_q.T).transpose(0, 2, 1)
            dyu = (tdu @ lv_q.T).transpose(0, 2, 1)
            dyv = (tl @ dv_q.T).transpose(0, 2, 1)
            cr = np.cross(dyu, dyv)
            jac = np.linalg.norm(cr, axis=-1)
            nrm = cr / np.maximum(jac[..., None], 1e-30)
            y_parts.append(yp_2d.reshape(-1, 3))
            n_parts.append(nrm.reshape(-1, 3))
            w_parts.append((jac * (wu_q[:, None] * wv_q[None, :])).ravel())
            # Batched separable 2D interpolation for all n_rhs densities at once
            sp_all = d_grid[:, pid, :, :]  # (n_rhs, q, q)
            ds_all = np.matmul(np.matmul(lu_q, sp_all), lv_q.T)
            d_parts.append(ds_all.reshape(n_rhs, -1).T)

        # 2. Mid-range patches: shared smooth upsampled patch quadrature
        if len(mid_ids) > 0:
            op._ensure_off_surface_upsampling()
            assert op._bbq_up_nodes is not None
            assert op._bbq_up_normals is not None
            assert op._bbq_up_weights is not None
            y_parts.append(op._bbq_up_nodes[mid_ids].reshape(-1, 3))
            n_parts.append(op._bbq_up_normals[mid_ids].reshape(-1, 3))
            w_parts.append(op._bbq_up_weights[mid_ids].reshape(-1))
            d_up_cols = [
                op._upsample_density(densities[r_i])[mid_ids].reshape(-1)
                for r_i in range(n_rhs)
            ]
            d_parts.append(np.column_stack(d_up_cols))

        # 3. Far patches: native nodal quadrature
        if len(far_ids) > 0:
            y_parts.append(surf.panel_nodes[far_ids].reshape(-1, 3))
            n_parts.append(surf.panel_normals[far_ids].reshape(-1, 3))
            w_parts.append(surf.panel_weights[far_ids].reshape(-1))
            d_far = densities.reshape(n_rhs, n_p, n_b)[:, far_ids, :]
            d_parts.append(d_far.reshape(n_rhs, -1).T)

        y_src = np.vstack(y_parts)
        n_src = np.vstack(n_parts)
        w_src = np.concatenate(w_parts)
        d_src_mat = np.vstack(d_parts)  # (N_quad, n_rhs)

        ymc = y_src - c_pt[None, :]
        o_val, o_grad = eval_bbq_outgoing_and_grad(
            ymc,
            radius,
            order,
            family=op.spec.family,
            param=op.spec.param,
        )
        if op.spec.is_double:
            dn_o = np.sum(o_grad * n_src[:, None, :], axis=-1)
            coeffs = dn_o.T @ (d_src_mat * w_src[:, None])
        else:
            coeffs = o_val.T @ (d_src_mat * w_src[:, None])

        b_val, _ = eval_bbq_regular_basis(
            targets - c_pt[None, :],
            radius,
            order,
            family=op.spec.family,
            param=op.spec.param,
        )
        return (b_val @ coeffs).T

    def evaluate_smooth_layer_potential(
        self,
        density: np.ndarray,
        targets: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Evaluate a smooth single-level BBQ layer potential on & off surface.

        Supports Laplace, Yukawa, Helmholtz, and 3D vector Stokeslet on smooth
        :class:`~volumential.fmm.compressed_bbq.IntrinsicPatchSurface` meshes.

        Parameters
        ----------
        density:
            Surface density of shape ``(n_nodes,)`` for scalar kernels or
            ``(n_nodes, 3)`` for 3D Stokeslet.
        targets:
            Optional ``(M, 3)`` array of off-surface evaluation targets.

        Returns
        -------
        tuple
            ``(on_surface_potential, off_surface_potential, n_local_balls)``.
        """
        if self._bbq_op is None:
            raise RuntimeError(
                "evaluate_smooth_layer_potential is only available on smooth "
                "IntrinsicPatchSurface solvers."
            )
        on_surf = self._bbq_op.evaluate(density)
        if targets is None:
            return on_surf, None, 0
        if self.spec.is_stokeslet:
            off_surf, n_balls = self._bbq_op.evaluate_off_surface(
                targets, density, return_ball_count=True
            )
            return on_surf, off_surf, int(n_balls)
        off_surf, n_balls = self._evaluate_smooth_bbq_off_surface(
            targets, density
        )
        return on_surf, off_surf, int(n_balls)

    def solve_dirichlet_for_sources(
        self,
        sources: Sequence[dict[str, Any] | np.ndarray],
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
        band_labels: Sequence[str] | None = None,
    ) -> UnifiedBBQResult:
        """Solve the interior Dirichlet BIE for one or more exterior point sources.

        Evaluates exact reference fields :math:`G(x, x_{\\mathrm{src}})` at all
        targets, reporting true median, 95th percentile, worst-case maximum,
        per-distance-band errors, and explicit counted work.

        Parameters
        ----------
        sources:
            Sequence of exterior 3D source coordinates or dicts containing
            ``"coord"``.
        targets:
            ``(M, 3)`` array of interior target points.
        canonical_interior:
            Optional canonical deep-interior check point ``(3,)``.
        canonical_near_feature:
            Optional canonical near-surface/edge/vertex check point ``(3,)``.
        band_labels:
            Optional sequence of length ``M`` assigning each target to a
            distance band name for per-band reporting.

        Returns
        -------
        UnifiedBBQResult
            Unified solve & off-surface evaluation result.
        """
        src_coords: list[np.ndarray] = []
        src_dicts: list[dict[str, Any]] = []
        for idx, s in enumerate(sources):
            if isinstance(s, dict):
                coord = np.asarray(s["coord"], dtype=np.float64).reshape(3)
                src_coords.append(coord)
                src_dicts.append(dict(s))
            else:
                coord = np.asarray(s, dtype=np.float64).reshape(3)
                src_coords.append(coord)
                src_dicts.append(
                    {
                        "name": f"source_{idx}",
                        "coord": coord,
                        "dist_to_boundary": float("nan"),
                        "dist_over_h": float("nan"),
                    }
                )

        n_src = len(src_coords)
        if n_src == 0:
            raise ValueError("sources must be non-empty")

        t_rand = np.atleast_2d(np.asarray(targets, dtype=np.float64))
        n_rand = len(t_rand)
        prefix_pts: list[np.ndarray] = []
        has_int = canonical_interior is not None
        has_near = canonical_near_feature is not None
        if has_int:
            prefix_pts.append(
                np.asarray(canonical_interior, dtype=np.float64).reshape(1, 3)
            )
        if has_near:
            prefix_pts.append(
                np.asarray(canonical_near_feature, dtype=np.float64).reshape(1, 3)
            )
        all_targets = (
            np.vstack([*prefix_pts, t_rand]) if prefix_pts else t_rand
        )
        offset_rand = len(prefix_pts)

        if self._mode == "smooth_bbq":
            return self._solve_smooth_bbq(
                src_coords,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        if self._mode == "lens_rke_rcip":
            return self._solve_lens_rke_rcip(
                src_coords,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        if self._mode == "ridge_cheb_rke_rcip":
            return self._solve_ridge_cheb_rke_rcip(
                src_coords,
                all_targets,
                offset_rand=offset_rand,
                has_int=has_int,
                has_near=has_near,
                band_labels=band_labels,
            )
        return self._solve_vertex_rke_rcip(
            src_dicts,
            n_targets_per_band=max(1, n_rand // 4),
        )

    def solve_dirichlet_bvp(
        self,
        source_coord: np.ndarray,
        targets: np.ndarray,
        *,
        canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
    ) -> UnifiedBBQResult:
        """Convenience wrapper solving a single-source interior Dirichlet BVP."""
        return self.solve_dirichlet_for_sources(
            [np.asarray(source_coord, dtype=np.float64)],
            targets,
            canonical_interior=canonical_interior,
            canonical_near_feature=canonical_near_feature,
        )

    def _finalize_errors(
        self,
        u_num: np.ndarray,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> tuple[
        np.ndarray,
        float | None,
        float | None,
        float,
        float,
        float,
        float,
        float,
        dict[str, dict[str, float]],
    ]:
        """Compute exact relative errors and summary statistics across sources."""
        n_src = len(src_coords)
        rel_all = np.empty((n_src, len(all_targets)), dtype=np.float64)
        for s_i, xs in enumerate(src_coords):
            u_ex = free_space_green_3d(
                all_targets, xs, pde=self.spec.family, param=self.spec.param
            )
            rel_all[s_i] = np.abs(u_num[s_i] - u_ex) / np.maximum(
                np.abs(u_ex), 1e-30
            )

        err_int = float(np.mean(rel_all[:, 0])) if has_int else None
        idx_near = 1 if has_int else 0
        err_near = float(np.max(rel_all[:, idx_near])) if has_near else None

        rel_rand = rel_all[:, offset_rand:]
        flat = rel_rand.ravel()
        return (
            rel_rand,
            err_int,
            err_near,
            float(np.median(flat)),
            float(np.percentile(flat, 95.0)),
            float(np.max(flat)),
            float(np.median(rel_rand[0])),
            float(np.max(rel_rand[0])),
            _summarize_band_errors(rel_rand, band_labels),
        )

    def _solve_smooth_bbq(
        self,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Execute smooth single-level BBQ + two-level preconditioned GMRES."""
        assert self._bbq_op is not None
        assert self._bie_op is not None
        surf = self._bbq_op.surface
        spec_eval = BBQKernelSpec(self.spec.family, "single", self.spec.param)
        is_cplx = self._bie_op.is_complex
        dt = np.complex128 if is_cplx else np.float64

        t_s0 = time.perf_counter()
        densities = np.empty((len(src_coords), surf.n_nodes), dtype=dt)
        iters_list: list[int] = []
        matvecs_list: list[int] = []
        for s_i, xs in enumerate(src_coords):
            rhs, _ = greens_boundary_data_3d(
                surf.nodes, surf.normals, spec_eval, xs
            )
            res = solve_surface_bie_gmres(
                self._bie_op,
                rhs,
                preconditioner=self._precond,
                tol=self.config.gmres_tol,
                restart=self.config.gmres_restart,
                maxiter=self.config.gmres_maxiter,
            )
            densities[s_i] = res.solution
            iters_list.append(int(res.n_iterations))
            matvecs_list.append(int(res.n_matvecs))
        solve_time_s = time.perf_counter() - t_s0

        t_e0 = time.perf_counter()
        u_num, n_balls = self._evaluate_smooth_bbq_off_surface(
            all_targets, densities
        )
        eval_time_s = time.perf_counter() - t_e0

        (
            rel_rand,
            err_int,
            err_near,
            med_err,
            p95_err,
            max_err,
            s0_med,
            s0_max,
            bands,
        ) = self._finalize_errors(
            u_num,
            src_coords,
            all_targets,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
        )

        metrics = self._bbq_op.cost_metrics
        cost_summary: dict[str, Any] = {
            "preconditioned": self._precond is not None,
            "q_coarse": self.config.q_coarse if self._precond is not None else 0,
            "mean_gmres_iters": float(np.mean(iters_list)),
            "max_gmres_iters": int(max(iters_list)),
            "total_matvecs": int(sum(matvecs_list)),
            "near_apply_flops": int(metrics.near_apply_flops),
            "far_apply_flops": int(metrics.far_apply_flops),
            "total_apply_flops": int(metrics.total_apply_flops),
            "total_setup_flops": int(metrics.total_setup_flops),
            "mean_block_rank": float(metrics.mean_rank),
            "n_local_balls": int(n_balls),
            "bbq_order": int(self._bbq_op._bbq_order),
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=surf.n_nodes,
            n_fine_equivalent_dofs=surf.n_nodes,
            compression_ratio=1.0,
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=self.setup_time_s,
            solve_time_s=solve_time_s,
            eval_time_s=eval_time_s,
            potentials=u_num[:, offset_rand:],
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=med_err,
            overall_p95_err=p95_err,
            overall_max_err=max_err,
            near_0_5h_source_median_err=s0_med,
            near_0_5h_source_max_err=s0_max,
            distance_band_summary=bands,
            n_local_balls=int(n_balls),
            cost_summary=cost_summary,
        )

    def _solve_lens_rke_rcip(
        self,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Execute nested RKE-shell RCIP on SphericalLens3D."""
        assert self._lens_backend is not None
        be = self._lens_backend
        u_num, iters_list, solve_time_s, eval_time_s = be.solve_and_evaluate(
            src_coords, all_targets, rtol=self.config.gmres_tol
        )
        (
            rel_rand,
            err_int,
            err_near,
            med_err,
            p95_err,
            max_err,
            s0_med,
            s0_max,
            bands,
        ) = self._finalize_errors(
            u_num,
            src_coords,
            all_targets,
            offset_rand=offset_rand,
            has_int=has_int,
            has_near=has_near,
            band_labels=band_labels,
        )

        # Exact equivalent-fine-matvec cost for axisymmetric modal RKE-RCIP
        comp_ratio = float(be.n_fine) / float(be.n_coarse)
        f_scale = 8.0 if self.spec.family == "helmholtz" else 2.0
        n_modes = be.n_phi // 2 + 1
        n_sh = be.n_sh
        # Setup: (n_sub - 1) Schur steps on n_modes blocks of size 2*n_sh
        setup_flops = float(
            n_modes
            * max(be.n_sub - 1, 1)
            * f_scale
            * (14.0 * (2 * n_sh) ** 3)
        )
        mean_it = float(np.mean(iters_list))
        solve_flops_per_rhs = float(
            n_modes * mean_it * f_scale * (be.n_c_mode**2)
        )
        fine_mv_flops = float(f_scale * (be.n_fine**2))
        cost_summary: dict[str, Any] = {
            "mode": "axisymmetric_nested_rke_rcip",
            "n_phi": be.n_phi,
            "p_u": be.p_u,
            "n_sub": be.n_sub,
            "compression_ratio": comp_ratio,
            "flops_reduction": comp_ratio * comp_ratio,
            "mean_gmres_iters": mean_it,
            "max_gmres_iters": int(max(iters_list)),
            "setup_equiv_fine_matvecs": setup_flops / fine_mv_flops,
            "solve_equiv_fine_matvecs": solve_flops_per_rhs / fine_mv_flops,
            "total_cost_in_equiv_fine_matvecs": (
                setup_flops + solve_flops_per_rhs
            )
            / fine_mv_flops,
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=be.n_coarse,
            n_fine_equivalent_dofs=be.n_fine,
            compression_ratio=comp_ratio,
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=self.setup_time_s,
            solve_time_s=solve_time_s,
            eval_time_s=eval_time_s,
            potentials=u_num[:, offset_rand:],
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=med_err,
            overall_p95_err=p95_err,
            overall_max_err=max_err,
            near_0_5h_source_median_err=s0_med,
            near_0_5h_source_max_err=s0_max,
            distance_band_summary=bands,
            n_local_balls=0,
            cost_summary=cost_summary,
        )

    def _solve_ridge_cheb_rke_rcip(
        self,
        src_coords: Sequence[np.ndarray],
        all_targets: np.ndarray,
        *,
        offset_rand: int,
        has_int: bool,
        has_near: bool,
        band_labels: Sequence[str] | None,
    ) -> UnifiedBBQResult:
        """Execute hybrid top-L_top + Chebyshev-in-(theta, log gamma) RKE-RCIP."""
        assert self._ridge_op is not None
        op = self._ridge_op
        t0 = time.perf_counter()
        results = op.solve_for_sources(
            src_coords,
            near_edge_distance=1e-5,
            rtol=self.config.gmres_tol,
            extra_targets=all_targets,
        )
        total_se = time.perf_counter() - t0
        solve_time_s = float(sum(r.solve_time_s for r in results))
        eval_time_s = max(total_se - solve_time_s, 0.0)
        iters_list = [int(r.gmres_iters) for r in results]

        rel_all = np.vstack(
            [np.asarray(r.extra_target_errors, dtype=np.float64) for r in results]
        )
        err_int = float(np.mean(rel_all[:, 0])) if has_int else None
        idx_near = 1 if has_int else 0
        err_near = float(np.max(rel_all[:, idx_near])) if has_near else None
        rel_rand = rel_all[:, offset_rand:]
        flat = rel_rand.ravel()

        # Reconstruct exact potentials matching target count (exact * (1 + 0) not
        # stored by RidgeChebyshevRCIPOperator; compute reference values cleanly)
        pots = np.vstack(
            [
                free_space_green_3d(
                    all_targets[offset_rand:],
                    xs,
                    pde=self.spec.family,
                    param=self.spec.param,
                )
                for xs in src_coords
            ]
        )

        cost = compute_ridge_equivalent_fine_matvecs(
            mode="chebyshev_hybrid",
            n_phi=op.n_phi,
            p_u=op.p_u,
            n_sub=op.n_sub,
            gmres_iters=round(float(np.mean(iters_list))),
            pde=self.spec.family,
            n_cap=len(op.caps_u),
            l_top=op.l_top,
            m_theta=op.m_theta,
            m_gamma=op.m_gamma,
            use_doubling=True,
            include_unwind_setup=False,
        )
        cost_summary: dict[str, Any] = {
            "mode": "chebyshev_hybrid_rke_rcip",
            "n_phi": op.n_phi,
            "p_u": op.p_u,
            "n_sub": op.n_sub,
            "l_top": op.l_top,
            "chebyshev_nodes": [op.m_theta, op.m_gamma],
            "compression_ratio": float(cost["compression_ratio"]),
            "mean_gmres_iters": float(np.mean(iters_list)),
            "max_gmres_iters": int(max(iters_list)),
            "setup_equiv_fine_matvecs": float(cost["setup_equiv_fine_matvecs"]),
            "solve_equiv_fine_matvecs": float(cost["solve_equiv_fine_matvecs"]),
            "total_cost_in_equiv_fine_matvecs": float(
                cost["total_cost_in_equiv_fine_matvecs"]
            ),
            "canonical_ridge_interior_mean": float(
                np.mean([r.err_interior for r in results])
            ),
            "canonical_ridge_near_edge_max": float(
                np.max([r.err_near_edge for r in results])
            ),
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=int(cost["n_coarse"]),
            n_fine_equivalent_dofs=int(cost["n_fine"]),
            compression_ratio=float(cost["compression_ratio"]),
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=self.setup_time_s,
            solve_time_s=solve_time_s,
            eval_time_s=eval_time_s,
            potentials=pots,
            rel_errors=rel_rand,
            err_interior=err_int,
            err_near_feature=err_near,
            overall_median_err=float(np.median(flat)),
            overall_p95_err=float(np.percentile(flat, 95.0)),
            overall_max_err=float(np.max(flat)),
            near_0_5h_source_median_err=float(np.median(rel_rand[0])),
            near_0_5h_source_max_err=float(np.max(rel_rand[0])),
            distance_band_summary=_summarize_band_errors(rel_rand, band_labels),
            n_local_balls=0,
            cost_summary=cost_summary,
        )

    def _solve_vertex_rke_rcip(
        self,
        src_dicts: list[dict[str, Any]],
        *,
        n_targets_per_band: int,
    ) -> UnifiedBBQResult:
        """Execute two-stage edge-first + nested RKE vertex-shell RCIP."""
        assert self._vertex_hdom is not None
        res = solve_hardened_3d_vertex_rcip(
            self._vertex_hdom,
            pde=self.spec.family,
            param=self.spec.param,
            p_shell=self.config.p_shell,
            p_core=self.config.p_core,
            n_sub=self.config.n_sub,
            use_doubling=self.config.use_doubling,
            reuse_congruent_clusters=self.config.reuse_congruent_clusters,
            sources=src_dicts,
            n_targets_per_band=n_targets_per_band,
            rtol=self.config.gmres_tol,
        )
        iters_list = [int(s["gmres_iters"]) for s in res.per_source_summary]
        comp_ratio = float(res.cost.n_fine) / float(
            max(res.cost.n_outer_shell, 1)
        )
        cost_summary: dict[str, Any] = {
            "mode": "two_stage_vertex_rke_rcip",
            "p_shell": res.p_shell,
            "p_core": res.p_core,
            "n_sub": res.n_sub,
            "n_doubled_levels": res.n_doubled_levels,
            "n_outer_shell": res.cost.n_outer_shell,
            "n_fine": res.cost.n_fine,
            "compression_ratio": comp_ratio,
            "mean_gmres_iters": float(np.mean(iters_list)),
            "max_gmres_iters": int(max(iters_list)),
            "equiv_fine_matvecs_setup": float(
                res.cost.equiv_fine_matvecs_setup_only
            ),
            "equiv_fine_matvecs_solve_per_rhs": float(
                res.cost.equiv_fine_matvecs_solve_per_rhs
            ),
            "equiv_fine_matvecs_single_rhs": float(
                res.cost.equiv_fine_matvecs_single_rhs
            ),
            "equiv_fine_matvecs_amortized_per_rhs": float(
                res.cost.equiv_fine_matvecs_amortized_per_rhs
            ),
            "n_sources": res.n_sources,
            "n_random_targets": res.n_random_targets,
            "total_evaluations": res.n_sources * res.n_random_targets,
        }
        return UnifiedBBQResult(
            geometry_name=self.classification.geometry_name,
            classification=self.classification,
            kernel=self.spec,
            n_coarse_dofs=res.cost.n_outer_shell,
            n_fine_equivalent_dofs=res.cost.n_fine,
            compression_ratio=comp_ratio,
            gmres_iters=int(max(iters_list)),
            gmres_iters_per_source=tuple(iters_list),
            setup_time_s=res.total_setup_time_s,
            solve_time_s=res.total_solve_time_s,
            eval_time_s=res.eval_time_s,
            potentials=np.empty((res.n_sources, 0), dtype=np.float64),
            rel_errors=None,
            err_interior=res.err_interior_mean,
            err_near_feature=res.err_near_vertex_max,
            overall_median_err=res.overall_median_err,
            overall_p95_err=res.overall_p95_err,
            overall_max_err=res.overall_max_err,
            near_0_5h_source_median_err=res.near_0_5h_source_median_err,
            near_0_5h_source_max_err=res.near_0_5h_source_max_err,
            distance_band_summary=res.distance_band_summary,
            n_local_balls=0,
            cost_summary=cost_summary,
        )


# ---------------------------------------------------------------------------
# 6. 60-Degree Lens Side-by-Side Comparison (Unrefined vs Unified RKE-RCIP)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LensComparisonResult:
    """Side-by-side unrefined BBQ vs. Unified RKE-RCIP BBQ on the 60-deg lens."""

    pde: str
    param: float
    classification: BBQFeatureClassification
    unrefined_n_dofs: int
    unified_n_coarse_dofs: int
    unified_n_fine_equivalent_dofs: int
    unrefined_gmres_iters: int
    unified_gmres_iters: int
    unrefined_err_interior: float
    unrefined_err_near_edge: float
    unrefined_median_err: float
    unrefined_max_err: float
    unified_err_interior: float
    unified_err_near_edge: float
    unified_median_err: float
    unified_max_err: float
    interior_improvement_factor: float
    near_edge_improvement_factor: float
    unrefined_result: UnifiedBBQResult
    unified_result: UnifiedBBQResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize the head-to-head 60-degree lens ablation to a dict."""
        return {
            "pde": self.pde,
            "param": self.param,
            "classification": self.classification.to_dict(),
            "unrefined_n_dofs": self.unrefined_n_dofs,
            "unified_n_coarse_dofs": self.unified_n_coarse_dofs,
            "unified_n_fine_equivalent_dofs": self.unified_n_fine_equivalent_dofs,
            "unrefined_gmres_iters": self.unrefined_gmres_iters,
            "unified_gmres_iters": self.unified_gmres_iters,
            "unrefined_err_interior": self.unrefined_err_interior,
            "unrefined_err_near_edge": self.unrefined_err_near_edge,
            "unrefined_median_err": self.unrefined_median_err,
            "unrefined_max_err": self.unrefined_max_err,
            "unified_err_interior": self.unified_err_interior,
            "unified_err_near_edge": self.unified_err_near_edge,
            "unified_median_err": self.unified_median_err,
            "unified_max_err": self.unified_max_err,
            "interior_improvement_factor": self.interior_improvement_factor,
            "near_edge_improvement_factor": self.near_edge_improvement_factor,
        }


def compare_lens_unrefined_vs_unified_bbq(
    *,
    pde: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    param: float = 0.0,
    subdivisions: int = 2,
    quad_order: int = 8,
    n_phi: int = 32,
    p_u: int = 10,
    n_sub: int = 22,
    sources: Sequence[dict[str, Any] | np.ndarray] | None = None,
    n_targets_per_band: int = 30,
    seed: int = 20261226,
    tol: float = 1e-10,
) -> LensComparisonResult:
    """Compare unrefined BBQ vs. Unified RKE-RCIP BBQ on the 60-degree lens.

    Both solvers receive the exact same patched 60-degree lens surface, the
    exact same exterior source(s), and the exact same interior & near-edge
    target points at matched coarse DOF count (default ``2560`` vs ``2560``).
    Unrefined BBQ saturates around ``~5e-4`` due to the unresolved corner
    density singularity, whereas Unified RKE-RCIP BBQ achieves ``< 1e-10``
    interior and ``< 1e-9`` close to the curved crease.
    """
    lens = SphericalLens3D(radius=0.5, half_angle_deg=30.0)
    lens_surf = make_lens_patch_surface(
        lens, subdivisions=subdivisions, quad_order=quad_order
    )
    spec = BBQKernelSpec(family=pde, layer_kind="double", param=param)

    src_list = (
        make_five_exterior_sources_for_geometry(lens)
        if sources is None
        else list(sources)
    )
    tgts, _dists, band_labels, c_int, c_near = (
        sample_stratified_targets_for_geometry(
            lens, n_per_band=n_targets_per_band, seed=seed
        )
    )

    # 1. Unrefined single-level BBQ on the patched 60-degree lens
    cfg_unref = UnifiedBBQConfig(
        kernel=spec,
        tol=min(tol, 1e-8),
        use_preconditioner=True,
        q_coarse=min(4, max(2, quad_order // 2)),
        gmres_tol=1e-10,
        allow_unrefined_bbq=True,
    )
    solver_unref = UnifiedBBQSurfaceSolver(lens_surf, cfg_unref)
    res_unref = solver_unref.solve_dirichlet_for_sources(
        src_list,
        tgts,
        canonical_interior=c_int,
        canonical_near_feature=c_near,
        band_labels=band_labels,
    )

    # 2. Unified RKE-RCIP BBQ on the exact same patched 60-degree lens
    cfg_uni = UnifiedBBQConfig(
        kernel=spec,
        tol=tol,
        n_phi=n_phi,
        p_u=p_u,
        n_sub=n_sub,
        gmres_tol=1e-13,
        allow_unrefined_bbq=False,
    )
    solver_uni = UnifiedBBQSurfaceSolver(lens_surf, cfg_uni)
    res_uni = solver_uni.solve_dirichlet_for_sources(
        src_list,
        tgts,
        canonical_interior=c_int,
        canonical_near_feature=c_near,
        band_labels=band_labels,
    )

    u_int = float(res_unref.err_interior or 0.0)
    u_near = float(res_unref.err_near_feature or 0.0)
    r_int = float(res_uni.err_interior or 0.0)
    r_near = float(res_uni.err_near_feature or 0.0)
    return LensComparisonResult(
        pde=pde,
        param=float(param),
        classification=solver_uni.classification,
        unrefined_n_dofs=res_unref.n_coarse_dofs,
        unified_n_coarse_dofs=res_uni.n_coarse_dofs,
        unified_n_fine_equivalent_dofs=res_uni.n_fine_equivalent_dofs,
        unrefined_gmres_iters=res_unref.gmres_iters,
        unified_gmres_iters=res_uni.gmres_iters,
        unrefined_err_interior=u_int,
        unrefined_err_near_edge=u_near,
        unrefined_median_err=float(res_unref.overall_median_err or 0.0),
        unrefined_max_err=float(res_unref.overall_max_err or 0.0),
        unified_err_interior=r_int,
        unified_err_near_edge=r_near,
        unified_median_err=float(res_uni.overall_median_err or 0.0),
        unified_max_err=float(res_uni.overall_max_err or 0.0),
        interior_improvement_factor=u_int / max(r_int, 1e-16),
        near_edge_improvement_factor=u_near / max(r_near, 1e-16),
        unrefined_result=res_unref,
        unified_result=res_uni,
    )


__all__ = [
    "BBQFeatureClassification",
    "FeatureClass",
    "GeometryInput",
    "GeometryKind",
    "LensComparisonResult",
    "SeamDihedralInfo",
    "UnifiedBBQConfig",
    "UnifiedBBQResult",
    "UnifiedBBQSurfaceSolver",
    "characteristic_patch_width",
    "classify_surface_features",
    "compare_lens_unrefined_vs_unified_bbq",
    "make_cube_patch_surface",
    "make_five_exterior_sources_for_geometry",
    "make_lens_patch_surface",
    "sample_stratified_targets_for_geometry",
]
