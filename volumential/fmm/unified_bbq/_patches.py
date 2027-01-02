# SPDX-License-Identifier: MIT
"""Patch builders, feature classification, and geometry-faithful samplers."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np

from volumential._runtime._weak_cache import WeakIdentityMap
from volumential.fmm._bie_common.quadrature import (
    cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    build_intrinsic_patch_surface,
    closest_point_on_patch_batch,
    eval_intrinsic_patch_chart,
)
from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    SphericalLens3D,
    VariableDihedralRidge3D,
)
from volumential.fmm.vertex_rcip_hardening import (
    TARGET_DISTANCE_BANDS,
    HardenedVertexDomain3D,
    make_five_exterior_sources,
    sample_stratified_interior_targets,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
)


FeatureClass = Literal["smooth", "edge", "vertex"]
GeometryKind = Literal["intrinsic_patch", "curved_edge", "vertex_domain"]
GeometryInput = (
    IntrinsicPatchSurface | SphericalLens3D | VariableDihedralRidge3D
    | HardenedVertexDomain3D | RecursiveVertexDomain3D
)

# ABA-safe weak-identity registry mapping patched sharp-edge surfaces back to
# their exact analytic ridge geometry without any bare id() calls.
_PATCH_ANALYTIC_REGISTRY: WeakIdentityMap[
    IntrinsicPatchSurface, SphericalLens3D | VariableDihedralRidge3D
] = WeakIdentityMap()


def _register_patch_analytic(
    surf: IntrinsicPatchSurface,
    analytic: SphericalLens3D | VariableDihedralRidge3D,
) -> None:
    """Associate a patched IntrinsicPatchSurface with its analytic geometry."""
    _PATCH_ANALYTIC_REGISTRY[surf] = analytic


def _subpanel_gl(edges: np.ndarray, gl_x: np.ndarray) -> np.ndarray:
    """Map 1D GL nodes onto each subinterval of ``edges`` -> ``(m, q)``."""
    return (
        0.5 * (edges[:-1] + edges[1:])[:, None]
        + 0.5 * (edges[1:] - edges[:-1])[:, None] * gl_x[None, :]
    )


def _ridge_surface_z_bounds(
    ridge: VariableDihedralRidge3D, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact ``(z_lower, z_upper)`` cap heights on the ridge disk."""
    a, r = ridge.radius, np.minimum(np.hypot(x, y), ridge.radius)
    phi = np.arctan2(y, x)
    zb = ridge.saddle_amp * r * r * np.cos(2.0 * phi)
    ht = 0.5 * ((a * a - r * r) / a) * (
        ridge.slope_mean + ridge.slope_var * (r / a) * np.cos(phi)
    )
    return zb - ht, zb + ht


def _build_two_cap_surface(
    an: SphericalLens3D | VariableDihedralRidge3D, z_fn: Any,
    sub_n: int, q: int, ifrac: float,
) -> IntrinsicPatchSurface:
    """Build 5-macro-chart-per-cap surface over disk and register analytic obj."""
    r_eq, a = an.radius, ifrac * an.radius
    sub = _subpanel_gl(np.linspace(-1.0, 1.0, sub_n + 1), cached_leggauss(q)[0])
    panels = []
    for cap in (+1, -1):
        for cid in range(5):
            ang0 = 0.5 * math.pi * (cid - 1) if cid else 0.0
            cr, sr = math.cos(ang0), math.sin(ang0)
            for ul in sub:
                for vl in sub:
                    gu, gv = np.meshgrid(ul, vl, indexing="ij")
                    gv = gv[:, ::-1] if cap < 0 else gv
                    if cid == 0:
                        x, y = a * gu, a * gv
                    else:
                        s, ang = 0.5 * (1.0 + gu), 0.25 * math.pi * gv
                        x0 = (1.0 - s) * a + s * (r_eq * np.cos(ang))
                        y0 = (1.0 - s) * (a * gv) + s * (r_eq * np.sin(ang))
                        x, y = cr * x0 - sr * y0, sr * x0 + cr * y0
                    panels.append(
                        np.stack([x, y, z_fn(x, y, cap)], -1).reshape(-1, 3)
                    )
    surf = build_intrinsic_patch_surface(
        np.ascontiguousarray(np.stack(panels, 0), np.float64), q,
        name=f"patched_{an.name}_sub{sub_n}_q{q}",
    )
    _register_patch_analytic(surf, an)
    return surf


def make_lens_patch_surface(
    lens: SphericalLens3D | None = None,
    *, subdivisions: int = 1, quad_order: int = 10, inner_frac: float = 0.45,
) -> IntrinsicPatchSurface:
    """Build a closed non-singular quad-patch surface of a 3D curved lens."""
    if subdivisions < 1 or not (0.2 < inner_frac < 0.65):
        raise ValueError("Invalid subdivisions or inner_frac")
    lo = SphericalLens3D() if lens is None else lens
    r2m, rs2, z0 = lo.radius**2, lo.sphere_r**2, lo.z_off
    return _build_two_cap_surface(
        lo,
        lambda x, y, c: c * (
            np.sqrt(np.maximum(rs2 - np.minimum(x * x + y * y, r2m), 0.0)) - z0
        ),
        subdivisions, quad_order, inner_frac,
    )


def _make_ridge_patch_surface(
    ridge: VariableDihedralRidge3D, *, subdivisions: int = 1, quad_order: int = 8
) -> IntrinsicPatchSurface:
    """Build a closed quad-patch surface of a ``VariableDihedralRidge3D``."""
    return _build_two_cap_surface(
        ridge,
        lambda x, y, c: _ridge_surface_z_bounds(ridge, x, y)[1 if c > 0 else 0],
        subdivisions, quad_order, 0.45,
    )


def _make_vertex_domain_patch_surface(
    dom: HardenedVertexDomain3D | RecursiveVertexDomain3D, *, quad_order: int = 6
) -> IntrinsicPatchSurface:
    """Sample all faces of a 3D vertex domain into an ``IntrinsicPatchSurface``."""
    raw = dom.domain if isinstance(dom, HardenedVertexDomain3D) else dom
    t = 0.5 * (cached_leggauss(quad_order)[0] + 1.0)
    uf, vf = (a.ravel() for a in np.meshgrid(t, t, indexing="ij"))
    panels = []
    for cl in raw.clusters:
        for face in cl.faces:
            pts, nrms, _ = face.eval_fn(uf, vf)
            pg = pts.reshape(quad_order, quad_order, 3)
            e0, e1 = pg[-1, 0] - pg[0, 0], pg[0, -1] - pg[0, 0]
            if float(np.dot(np.cross(e0, e1), nrms[0])) < 0.0:
                pg = pg[:, ::-1, :]
            panels.append(pg.reshape(-1, 3))
    return build_intrinsic_patch_surface(
        np.ascontiguousarray(np.stack(panels, 0), np.float64),
        quad_order, name=f"patched_{raw.name}_q{quad_order}",
    )


def make_cube_patch_surface(
    half_width: float = 0.5, *, panels_per_face_side: int = 1, quad_order: int = 8
) -> IntrinsicPatchSurface:
    """Build a closed quad-patch surface of the cube ``[-a, a]^3``."""
    if half_width <= 0.0 or panels_per_face_side < 1:
        raise ValueError("half_width must be > 0 and panels_per_face_side >= 1")
    a, ex, ey, ez = float(half_width), *np.eye(3)
    sub = _subpanel_gl(
        np.linspace(-a, a, panels_per_face_side + 1), cached_leggauss(quad_order)[0]
    )
    faces = (
        (a * ex, ey, ez), (-a * ex, ez, ey), (a * ey, ez, ex),
        (-a * ey, ex, ez), (a * ez, ex, ey), (-a * ez, ey, ex),
    )
    panels = [
        (c0 + gu[:, :, None] * tu + gv[:, :, None] * tv).reshape(-1, 3)
        for c0, tu, tv in faces for ul in sub for vl in sub
        for gu, gv in (np.meshgrid(ul, vl, indexing="ij"),)
    ]
    return build_intrinsic_patch_surface(
        np.ascontiguousarray(np.stack(panels, 0), np.float64),
        quad_order, name=f"patched_cube_m{panels_per_face_side}_q{quad_order}",
    )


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
            f.name: getattr(self, f.name) for f in fields(self)
            if f.name not in {"patch_classes", "sharp_seams"}
        }


def _make_classification(
    name: str, kind: GeometryKind, pcls: tuple[FeatureClass, ...],
    seams: tuple[SeamDihedralInfo, ...], n_3dv: int, d_min: float, d_max: float,
    is_v: bool, strategy: str | None = None,
) -> BBQFeatureClassification:
    """Build a ``BBQFeatureClassification`` with derived counts and strategy."""
    ns, ne, nv = pcls.count("smooth"), pcls.count("edge"), pcls.count("vertex")
    dom: FeatureClass = "vertex" if nv > 0 else ("edge" if ne > 0 else "smooth")
    def_s = (
        "two_stage_rke_rcip_vertex_bbq" if nv > 0 else (
            ("rke_rcip_chebyshev_ridge_bbq" if is_v else "rke_rcip_edge_bbq")
            if ne > 0 else "single_level_bbq_two_level_gmres"
        )
    )
    return BBQFeatureClassification(
        name, kind, dom, pcls, ns, ne, nv, len(seams), n_3dv, d_min, d_max,
        any(s.is_reentrant for s in seams), is_v, seams,
        def_s if strategy is None else strategy,
    )


def _classify_intrinsic_patch_surface(
    surface: IntrinsicPatchSurface, *, smooth_angle_tol_deg: float
) -> BBQFeatureClassification:
    """Classify every patch of a blind IntrinsicPatchSurface via dihedral normals."""
    np_, q = surface.n_panels, surface.quad_order
    pg, ts = surface.panel_nodes.reshape(np_, q, q, 3), np.array([-0.4, 0.0, 0.4])
    up = np.concatenate([np.full_like(ts, -1.0), np.full_like(ts, 1.0), ts, ts])
    vp = np.concatenate([ts, ts, np.full_like(ts, -1.0), np.full_like(ts, 1.0)])
    ep, en, _ = eval_intrinsic_patch_chart_batched(
        pg, *lagrange_1d_val_deriv(surface.gl_x, up),
        *lagrange_1d_val_deriv(surface.gl_x, vp),
    )
    ep, en = ep.reshape(np_, 4, 3, 3), en.reshape(np_, 4, 3, 3)
    em = ep[:, :, 1, :]
    cp, cn, _ = eval_intrinsic_patch_chart_batched(
        pg, *lagrange_1d_val_deriv(surface.gl_x, np.array([-1.0, 1.0, 1.0, -1.0])),
        *lagrange_1d_val_deriv(surface.gl_x, np.array([-1.0, -1.0, 1.0, 1.0])),
    )
    tol_p = max(2e-2 * surface.min_panel_h, 1e-6)
    v_co: list[np.ndarray] = []
    v_pa: list[set[int]] = []
    v_nr: list[list[np.ndarray]] = []
    c2v = np.empty((np_, 4), np.int64)
    for pid in range(np_):
        for cid in range(4):
            pt = cp[pid, cid]
            fnd = next(
                (v for v, vc in enumerate(v_co) if np.linalg.norm(pt - vc) <= tol_p),
                -1,
            )
            if fnd < 0:
                fnd = len(v_co)
                v_co.append(pt.copy())
                v_pa.append(set())
                v_nr.append([])
            c2v[pid, cid] = fnd
            v_pa[fnd].add(pid)
            v_nr[fnd].append(cn[pid, cid])
    ecorn = ((0, 3), (1, 2), (0, 1), (3, 2))
    seams, dihs, edge_p = [], [], set()
    v_se: list[set[tuple[int, int]]] = [set() for _ in range(len(v_co))]
    for i in range(np_):
        for j in surface.touching_neighbors[i]:
            if j <= i:
                continue
            dm = np.linalg.norm(em[i, :, None, :] - em[j, None, :, :], axis=-1)
            ei, ej = np.unravel_index(int(np.argmin(dm)), dm.shape)
            if float(dm[ei, ej]) > tol_p:
                continue
            ni_s, nj_s = en[i, ei], en[j, ej]
            if np.linalg.norm(ep[i, ei, 0] - ep[j, ej, 0]) > np.linalg.norm(
                ep[i, ei, 0] - ep[j, ej, 2]
            ):
                nj_s = nj_s[::-1]
            dots = np.clip(np.sum(ni_s * nj_s, -1), -1.0, 1.0)
            cr_d = float(np.mean(np.rad2deg(np.arccos(dots))))
            mid = 0.5 * (em[i, ei] + em[j, ej])
            sdot = float(np.dot(surface.panel_centers[j] - mid, ni_s[1]))
            reent = bool(cr_d > smooth_angle_tol_deg and sdot > 1e-10)
            dih = 180.0 + cr_d if reent else 180.0 - cr_d
            dihs.append(dih)
            if cr_d > smooth_angle_tol_deg:
                seams.append(SeamDihedralInfo(i, j, dih, cr_d, True, reent))
                edge_p.update((i, j))
                c0, c1 = ecorn[int(ei)]
                v0, v1 = int(c2v[i, c0]), int(c2v[i, c1])
                ek = (min(v0, v1), max(v0, v1))
                v_se[v0].add(ek)
                v_se[v1].add(ek)
    s3t, vert_p, n_3dv = math.sin(math.radians(smooth_angle_tol_deg)), set(), 0
    for vid in range(len(v_co)):
        n_inc, nm = len(v_se[vid]), np.asarray(v_nr[vid], float)
        sv = np.linalg.svd(nm, compute_uv=False) if len(nm) >= 3 else np.zeros(3)
        if n_inc >= 3 or (n_inc >= 2 and len(sv) >= 3 and float(sv[2]) > s3t):
            n_3dv += 1
            vert_p.update(v_pa[vid])
    pcls: tuple[FeatureClass, ...] = tuple(
        "vertex" if p in vert_p else ("edge" if p in edge_p else "smooth")
        for p in range(np_)
    )
    angs = [s.dihedral_deg for s in seams] or dihs
    d_min, d_max = (float(min(angs)), float(max(angs))) if angs else (180.0, 180.0)
    return _make_classification(
        surface.name, "intrinsic_patch", pcls, tuple(seams), n_3dv,
        d_min, d_max, bool(seams and (d_max - d_min) > 0.5),
    )


def classify_surface_features(
    geometry: GeometryInput,
    *, smooth_angle_tol_deg: float = 10.0, n_edge_samples: int = 32,
) -> BBQFeatureClassification:
    """Classify surface patches/clusters into smooth, edge, or vertex."""
    if isinstance(geometry, IntrinsicPatchSurface):
        return _classify_intrinsic_patch_surface(
            geometry, smooth_angle_tol_deg=smooth_angle_tol_deg
        )
    if isinstance(geometry, (SphericalLens3D, VariableDihedralRidge3D)):
        phi = np.linspace(0, 2 * math.pi, max(n_edge_samples, 16), endpoint=False)
        z0 = np.zeros_like(phi)
        n_p, n_m = geometry.eval_surface(+1, phi, z0)[1], geometry.eval_surface(
            -1, phi, z0
        )[1]
        dih = np.rad2deg(
            math.pi - np.arccos(np.clip(np.sum(n_p * n_m, -1), -1.0, 1.0))
        )
        d_min, d_max = float(np.min(dih)), float(np.max(dih))
        is_v = (d_max - d_min) > 0.5
        if float(np.max(np.abs(180.0 - dih))) > smooth_angle_tol_deg:
            mid = 0.5 * (d_min + d_max)
            seams: tuple[SeamDihedralInfo, ...] = (
                SeamDihedralInfo(0, 1, mid, abs(180.0 - mid), True, False),
            )
            pcls: tuple[FeatureClass, ...] = ("edge", "edge", "smooth", "smooth")
            strategy: str | None = (
                "rke_rcip_chebyshev_ridge_bbq"
                if (isinstance(geometry, VariableDihedralRidge3D) or is_v)
                else "rke_rcip_edge_bbq"
            )
        else:
            pcls = ("smooth", "smooth", "smooth", "smooth")
            seams, strategy = (), None
        return _make_classification(
            geometry.name, "curved_edge", pcls, seams, 0, d_min, d_max, is_v,
            strategy,
        )
    if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
        dom = (
            geometry.domain
            if isinstance(geometry, HardenedVertexDomain3D) else geometry
        )
        vpcls: list[FeatureClass] = []
        vseams, dihs, n_3dv = [], [], 0
        up, u0 = np.array([0.25]), np.array([1e-4])
        for cid, cl in enumerate(dom.clusters):
            fp = [f.eval_fn(up, up)[0][0] for f in cl.faces]
            fn = [f.eval_fn(u0, u0)[1][0] for f in cl.faces]
            has_sh = False
            for fa in range(len(cl.faces)):
                for fb in range(fa + 1, len(cl.faces)):
                    cr = math.degrees(
                        math.acos(float(np.clip(np.dot(fn[fa], fn[fb]), -1.0, 1.0)))
                    )
                    if cr > smooth_angle_tol_deg:
                        has_sh = True
                        re = float(np.dot(fp[fb] - fp[fa], fn[fa])) > 1e-10
                        dh = 180.0 + cr if re else 180.0 - cr
                        dihs.append(dh)
                        vseams.append(SeamDihedralInfo(
                            cid * 10 + fa, cid * 10 + fb, dh, cr, True, re
                        ))
            if cl.kind == "vertex" or (len(cl.faces) >= 3 and has_sh):
                vpcls.append("vertex")
                n_3dv += 1
            else:
                vpcls.append("edge" if (cl.kind == "edge" or has_sh) else "smooth")
        d_min, d_max = (
            (float(min(dihs)), float(max(dihs))) if dihs else (180.0, 180.0)
        )
        return _make_classification(
            dom.name, "vertex_domain", tuple(vpcls), tuple(vseams), n_3dv,
            d_min, d_max, (d_max - d_min) > 0.5, "two_stage_rke_rcip_vertex_bbq",
        )
    raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")


def _surface_min_distance(
    surface: IntrinsicPatchSurface, pts: np.ndarray
) -> np.ndarray:
    """Compute Euclidean distance from ``pts`` to an IntrinsicPatchSurface."""
    pa = np.atleast_2d(np.asarray(pts, float))
    out = np.full(len(pa), float("inf"))
    lb = (
        np.linalg.norm(pa[:, None] - surface.panel_centers[None], axis=-1)
        - surface.panel_radii[None]
    )
    nd = np.min(np.linalg.norm(pa[:, None] - surface.nodes[None], axis=-1), axis=1)
    nc = min(3, surface.n_panels)
    for i in range(len(pa)):
        best = float(nd[i])
        for pid in map(int, np.argsort(lb[i])[:nc]):
            if float(lb[i, pid]) <= best:
                d = closest_point_on_patch_batch(
                    pa[i : i + 1], surface.panel_nodes[pid], surface.gl_x, n_iter=6
                )[2][0]
                best = min(best, float(d))
        out[i] = best
    return out


def _lens_signed_distance(lens: SphericalLens3D, pts: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance to SphericalLens3D (<0 inside, >0 outside)."""
    pa = np.atleast_2d(np.asarray(pts, float))
    r, az = np.hypot(pa[:, 0], pa[:, 1]), np.abs(pa[:, 2])
    rs, z0, req = lens.sphere_r, lens.z_off, lens.radius
    dist = np.where(
        r <= math.tan(lens.alpha) * (az + z0),
        np.abs(np.hypot(r, az + z0) - rs), np.hypot(r - req, az),
    )
    zmax = np.where(r < req, np.sqrt(np.maximum(rs * rs - r * r, 0.0)) - z0, -1.0)
    return np.where((r < req) & (az < zmax), -dist, dist)


def _ridge_signed_distance(
    ridge: VariableDihedralRidge3D, pts: np.ndarray
) -> np.ndarray:
    """Signed Euclidean distance to VariableDihedralRidge3D (< 0 interior)."""
    pa, a = np.atleast_2d(np.asarray(pts, float)), ridge.radius
    pg = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    ug = np.concatenate([np.geomspace(1e-6, 0.05, 10), np.linspace(0.06, 1.0, 26)])
    pp, uu = np.meshgrid(pg, ug, indexing="ij")
    cloud = np.vstack([
        ridge.eval_surface(+1, pp, uu)[0].reshape(-1, 3),
        ridge.eval_surface(-1, pp, uu)[0].reshape(-1, 3),
        ridge.eval_surface(+1, pg, np.zeros_like(pg))[0],
    ])
    r = np.hypot(pa[:, 0], pa[:, 1])
    zlo, zhi = _ridge_surface_z_bounds(ridge, pa[:, 0], pa[:, 1])
    ins, dists = (r < a) & (pa[:, 2] > zlo) & (pa[:, 2] < zhi), np.empty(len(pa))
    for i, pt in enumerate(pa):
        db = float(np.min(np.linalg.norm(cloud - pt[None], axis=-1)))
        pht = math.atan2(float(pt[1]), float(pt[0]))
        ut = float(np.clip(1.0 - float(r[i]) / a, 0.0, 1.0))
        for cap in (+1, -1):
            pl, nl, _ = ridge.eval_surface(cap, np.array([pht]), np.array([ut]))
            vec = pt - pl[0]
            vn = float(np.linalg.norm(vec))
            db = min(db, vn)
            if ut > 1e-4 and vn < 0.05 * a:
                db = min(db, abs(float(np.dot(vec, nl[0]))))
        dists[i] = -db if ins[i] else db
    return dists


def characteristic_patch_width(geometry: GeometryInput) -> float:
    """Return the characteristic coarse patch width ``h`` for any geometry."""
    if isinstance(geometry, IntrinsicPatchSurface):
        return float(geometry.mean_panel_h)
    if isinstance(geometry, (SphericalLens3D, VariableDihedralRidge3D)):
        return float(geometry.radius)
    if isinstance(geometry, HardenedVertexDomain3D):
        return float(geometry.h_patch)
    if isinstance(geometry, RecursiveVertexDomain3D):
        return 0.5
    raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")


def _ensure_hardened_vertex_domain(
    dom: HardenedVertexDomain3D | RecursiveVertexDomain3D,
) -> HardenedVertexDomain3D:
    """Wrap a RecursiveVertexDomain3D into a HardenedVertexDomain3D if needed."""
    if isinstance(dom, HardenedVertexDomain3D):
        return dom
    nl = dom.name.lower()
    if "fichera" in nl:
        return wrap_fichera_hardened_domain()
    return (
        wrap_ball_octant_hardened_domain()
        if "octant" in nl else wrap_cube_hardened_domain()
    )


def make_five_exterior_sources_for_geometry(
    geometry: GeometryInput, *, h_patch: float | None = None
) -> list[dict[str, Any]]:
    """Construct 5 exterior point sources (including Source 0 at exact ``0.5 h``)."""
    if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
        return make_five_exterior_sources(_ensure_hardened_vertex_domain(geometry))
    h = characteristic_patch_width(geometry) if h_patch is None else float(h_patch)
    if isinstance(geometry, IntrinsicPatchSurface):
        cp, cm = geometry.panel_centers, np.mean(geometry.panel_centers, 0)
        u0 = np.array([0.0])
        items = []
        for nm, dp, fac in (
            ("near_0.5h_surface", [1.0, 0.15, 0.10], 0.50),
            ("near_0.9h_axis2", [-0.25, 1.0, 0.20], 0.90),
            ("mid_1.3h_axis3", [0.15, -0.30, 1.0], 1.30),
            ("mid_2.0h_opp", [-1.0, -0.45, -0.35], 2.00),
            ("far_3.5h_diag", [0.45, -0.85, -0.60], 3.50),
        ):
            dv = np.asarray(dp, float)
            pid = int(np.argmax((cp - cm[None]) @ (dv / np.linalg.norm(dv))))
            p0, n0, _ = eval_intrinsic_patch_chart(
                geometry.panel_nodes[pid], geometry.gl_x, u0, u0
            )
            items.append((nm, p0[0], n0[0], fac * h))
        dist_fn: Any = lambda p: _surface_min_distance(geometry, p)  # noqa: E731
        n_exp, n_bis, ef = 16, 16, 1.6
    else:
        a = geometry.radius
        dist_fn = (
            (lambda p: _lens_signed_distance(geometry, p))
            if isinstance(geometry, SphericalLens3D)
            else (lambda p: _ridge_signed_distance(geometry, p))
        )
        items = [
            (nm, np.asarray(bp, float), np.asarray(dr, float), fac * h)
            for nm, bp, dr, fac in (
                ("near_0.5h_edge", [a, 0.0, 0.0], [1.0, 0.15, 0.25], 0.50),
                ("near_0.9h_cap_up", [0.0, 0.0, 0.1], [0.2, 0.3, 1.0], 0.90),
                ("mid_1.3h_edge_neg", [-a, 0.0, 0.0], [-0.9, 0.5, -0.3], 1.30),
                ("mid_2.0h_cap_lo", [0.0, 0.0, -0.1], [-0.3, -0.5, -1.0], 2.00),
                ("far_3.5h_diag", [0.0, a, 0.0], [0.5, 0.8, 0.7], 3.50),
            )
        ]
        n_exp, n_bis, ef = 20, 44, 1.8
    out: list[dict[str, Any]] = []
    for name, bp, dr, td in items:
        dh, tlo, thi = dr / float(np.linalg.norm(dr)), 0.0, max(td, 1e-6)
        for _ in range(n_exp):
            if float(dist_fn(bp + thi * dh)[0]) >= td:
                break
            thi *= ef
        for _ in range(n_bis):
            tm = 0.5 * (tlo + thi)
            if float(dist_fn(bp + tm * dh)[0]) < td:
                tlo = tm
            else:
                thi = tm
        co = bp + 0.5 * (tlo + thi) * dh
        ad = float(dist_fn(co)[0])
        out.append({
            "name": name, "coord": co, "dist_to_boundary": ad, "dist_over_h": ad / h,
        })
    return out


def sample_stratified_targets_for_geometry(
    geometry: GeometryInput, *, n_per_band: int = 30, seed: int = 20261226
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Sample stratified random interior targets from ``h`` down to ``1e-6 h``."""
    if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
        hd = _ensure_hardened_vertex_domain(geometry)
        tg, ds, lb = sample_stratified_interior_targets(
            hd, n_per_band=n_per_band, seed=seed
        )
        return (
            tg, ds, lb,
            hd.domain.interior_target.copy(), hd.domain.near_vertex_target.copy(),
        )
    rng, h = np.random.default_rng(seed), characteristic_patch_width(geometry)
    if isinstance(geometry, IntrinsicPatchSurface):
        pg = geometry.panel_nodes.reshape(
            geometry.n_panels, geometry.quad_order, geometry.quad_order, 3
        )
        lu0, du0 = lagrange_1d_val_deriv(geometry.gl_x, np.array([0.0]))
        pc, nc, _ = eval_intrinsic_patch_chart_batched(pg, lu0, du0, lu0, du0)
        pc, nc, dp = pc[:, 0], nc[:, 0], 0.25 * h
        for _ in range(12):
            d0 = float(_surface_min_distance(geometry, pc[0] - dp * nc[0])[0])
            if d0 >= 0.85 * dp:
                break
            dp *= 0.65
        c_int, c_near, ms = pc[0] - dp * nc[0], pc[0] - (1e-5 * h) * nc[0], dp
        for pid in range(0, geometry.n_panels, max(1, geometry.n_panels // 8)):
            for dt in (0.85 * h, 0.5 * h, 0.3 * h, 0.18 * h, 0.10 * h):
                d_ = float(
                    _surface_min_distance(geometry, pc[pid] - dt * nc[pid])[0]
                )
                if d_ >= 0.88 * dt:
                    ms = max(ms, dt)
                    break

        def _draw_patch(_c: int, dg: float, _lo: float, _hi: float) -> Any:
            pid = int(rng.integers(0, geometry.n_panels))
            pt, nr, _ = eval_intrinsic_patch_chart(
                geometry.panel_nodes[pid], geometry.gl_x,
                np.array([float(rng.uniform(-0.88, 0.88))]),
                np.array([float(rng.uniform(-0.88, 0.88))]),
            )
            cand = pt[0] - dg * nr[0]
            if dg <= 0.05 * h:
                return cand, dg
            dt = float(_surface_min_distance(geometry, cand)[0])
            return None if abs(dt - dg) > 0.25 * dg else (cand, dt)

        draw: Any = _draw_patch
        max_d, max_m = 0.92 * ms, 40
    else:
        a = geometry.radius
        if isinstance(geometry, SphericalLens3D):
            mhz = geometry.sphere_r - geometry.z_off
            c_int = np.array([0.12, -0.08, 0.03])
            c_near = np.array(
                [(a - 1e-5) * math.cos(0.65), (a - 1e-5) * math.sin(0.65), 0.0]
            )
            sd: Any = lambda p: _lens_signed_distance(geometry, p)  # noqa: E731
        else:
            mhz = 0.5 * a * geometry.slope_mean
            c_int = np.array([0.10, -0.05, 0.02])
            pe = geometry.eval_surface(+1, np.array([0.70]), np.array([0.0]))[0][0]
            c_near = pe + 1e-5 * np.array([-math.cos(0.70), -math.sin(0.70), 0.0])
            sd = lambda p: _ridge_signed_distance(geometry, p)  # noqa: E731

        def _draw_edge(col: int, dg: float, elo: float, ehi: float) -> Any:
            phr = float(rng.uniform(0.0, 2.0 * math.pi))
            if col % 2 == 0:
                ph_a, z_a = np.array([phr]), np.array([0.0])
                pe, np_, _ = geometry.eval_surface(+1, ph_a, z_a)
                _, nm_, _ = geometry.eval_surface(-1, ph_a, z_a)
                dot = float(np.clip(np.dot(np_[0], nm_[0]), -1.0, 1.0))
                stp = dg / max(math.sin(0.5 * (math.pi - math.acos(dot))), 0.15)
                if stp >= 0.85 * a:
                    return None
                cand = pe[0] + stp * np.array([-math.cos(phr), -math.sin(phr), 0.0])
                if isinstance(geometry, VariableDihedralRidge3D):
                    zl, zh = _ridge_surface_z_bounds(
                        geometry, np.array([cand[0]]), np.array([cand[1]])
                    )
                    cand[2] = 0.5 * (float(zl[0]) + float(zh[0]))
            else:
                pc_, nc_, _ = geometry.eval_surface(
                    +1 if col % 4 == 1 else -1, np.array([phr]),
                    np.array([float(rng.uniform(0.12, 0.85))]),
                )
                cand = pc_[0] - dg * nc_[0]
            sv = float(sd(cand[None])[0])
            if sv >= 0.0 or -sv < 0.25 * elo or -sv > 2.5 * ehi:
                return None
            return cand, -sv

        draw = _draw_edge
        max_d, max_m = 0.75 * mhz, 50
    tl, dl, ll = [], [], []
    for bn, lof, hif in TARGET_DISTANCE_BANDS:
        ehi = min(hif * h, max_d)
        elo, col, att = min(lof * h, 0.5 * ehi), 0, 0
        l_lo, l_hi = math.log10(elo), math.log10(ehi)
        while col < n_per_band and att < max_m * n_per_band:
            att += 1
            res = draw(col, float(10.0 ** rng.uniform(l_lo, l_hi)), elo, ehi)
            if res is not None:
                tl.append(res[0])
                dl.append(res[1])
                ll.append(bn)
                col += 1
    return np.asarray(tl), np.asarray(dl), ll, c_int, c_near
