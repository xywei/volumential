# SPDX-License-Identifier: MIT
"""Geometry-faithful exterior source and stratified interior target samplers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    closest_point_on_patch_batch,
    eval_intrinsic_patch_chart,
)
from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    SphericalLens3D,
    VariableDihedralRidge3D,
)
from volumential.fmm.unified_bbq._patches import GeometryInput
from volumential.fmm.vertex_rcip_hardening import (
    TARGET_DISTANCE_BANDS,
    HardenedVertexDomain3D,
    make_five_exterior_sources,
    sample_stratified_interior_targets,
    wrap_ball_octant_hardened_domain,
    wrap_cube_hardened_domain,
    wrap_fichera_hardened_domain,
)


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

