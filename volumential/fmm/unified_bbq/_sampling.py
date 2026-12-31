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


def _surface_min_distance(
    surface: IntrinsicPatchSurface, pts: np.ndarray
) -> np.ndarray:
    """Compute Euclidean distance from ``pts`` to an IntrinsicPatchSurface."""
    p_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    out = np.full(len(p_arr), float("inf"), dtype=np.float64)
    lb = (
        np.linalg.norm(
            p_arr[:, None, :] - surface.panel_centers[None, :, :], axis=-1
        )
        - surface.panel_radii[None, :]
    )
    node_d = np.min(
        np.linalg.norm(p_arr[:, None, :] - surface.nodes[None, :, :], axis=-1),
        axis=1,
    )
    n_cand = min(3, surface.n_panels)
    for idx in range(len(p_arr)):
        best = float(node_d[idx])
        for pid_np in np.argsort(lb[idx])[:n_cand]:
            pid = int(pid_np)
            if float(lb[idx, pid]) <= best:
                best = min(
                    best,
                    float(
                        closest_point_on_patch_batch(
                            p_arr[idx : idx + 1],
                            surface.panel_nodes[pid],
                            surface.gl_x,
                            n_iter=6,
                        )[2][0]
                    ),
                )
        out[idx] = best
    return out


def _lens_signed_distance(lens: SphericalLens3D, pts: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance to SphericalLens3D (<0 inside, >0 outside)."""
    p_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    r, az = np.hypot(p_arr[:, 0], p_arr[:, 1]), np.abs(p_arr[:, 2])
    rs, z_off, r_eq = lens.sphere_r, lens.z_off, lens.radius
    on_cap = r <= math.tan(lens.alpha) * (az + z_off)
    dist = np.where(
        on_cap, np.abs(np.hypot(r, az + z_off) - rs), np.hypot(r - r_eq, az)
    )
    z_max = np.where(
        r < r_eq, np.sqrt(np.maximum(rs * rs - r * r, 0.0)) - z_off, -1.0
    )
    return np.where((r < r_eq) & (az < z_max), -dist, dist)


def _ridge_surface_z_bounds(
    ridge: VariableDihedralRidge3D, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact ``(z_lower, z_upper)`` cap heights on the ridge disk."""
    a, r, phi = ridge.radius, np.hypot(x, y), np.arctan2(y, x)
    z_base = ridge.saddle_amp * r * r * np.cos(2.0 * phi)
    half_t = (
        0.5
        * ((a * a - r * r) / a)
        * (ridge.slope_mean + ridge.slope_var * (r / a) * np.cos(phi))
    )
    return z_base - half_t, z_base + half_t


def _ridge_signed_distance(
    ridge: VariableDihedralRidge3D, pts: np.ndarray
) -> np.ndarray:
    """Signed Euclidean distance to VariableDihedralRidge3D (< 0 interior)."""
    p_arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    a = ridge.radius
    phi_g = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    u_g = np.concatenate([np.geomspace(1e-6, 0.05, 10), np.linspace(0.06, 1.0, 26)])
    pp, uu = np.meshgrid(phi_g, u_g, indexing="ij")
    cloud = np.vstack(
        [
            ridge.eval_surface(+1, pp, uu)[0].reshape(-1, 3),
            ridge.eval_surface(-1, pp, uu)[0].reshape(-1, 3),
            ridge.eval_surface(+1, phi_g, np.zeros_like(phi_g))[0],
        ]
    )
    r = np.hypot(p_arr[:, 0], p_arr[:, 1])
    z_lo, z_hi = _ridge_surface_z_bounds(ridge, p_arr[:, 0], p_arr[:, 1])
    inside = (r < a) & (p_arr[:, 2] > z_lo) & (p_arr[:, 2] < z_hi)
    dists = np.empty(len(p_arr), dtype=np.float64)
    for i, pt in enumerate(p_arr):
        d_best = float(np.min(np.linalg.norm(cloud - pt[None, :], axis=-1)))
        phi_t, u_t = (
            math.atan2(float(pt[1]), float(pt[0])),
            float(np.clip(1.0 - float(r[i]) / a, 0.0, 1.0)),
        )
        for cap in (+1, -1):
            p_loc, n_loc, _ = ridge.eval_surface(
                cap, np.array([phi_t]), np.array([u_t])
            )
            vec = pt - p_loc[0]
            vn = float(np.linalg.norm(vec))
            d_best = min(d_best, vn)
            if u_t > 1e-4 and vn < 0.05 * a:
                d_best = min(d_best, abs(float(np.dot(vec, n_loc[0]))))
        dists[i] = -d_best if inside[i] else d_best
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


def _bisect_exterior_point(
    base_pt: np.ndarray,
    direction: np.ndarray,
    target_d: float,
    dist_fn: Any,
    *,
    n_expand: int,
    n_bisect: int,
    expand_factor: float,
) -> tuple[np.ndarray, float]:
    """Bisect along ``base_pt + t * d_hat`` to reach ``dist_fn == target_d``."""
    d_hat = direction / float(np.linalg.norm(direction))
    t_lo, t_hi = 0.0, max(target_d, 1e-6)
    for _ in range(n_expand):
        if float(dist_fn(base_pt + t_hi * d_hat)[0]) >= target_d:
            break
        t_hi *= expand_factor
    for _ in range(n_bisect):
        t_mid = 0.5 * (t_lo + t_hi)
        if float(dist_fn(base_pt + t_mid * d_hat)[0]) < target_d:
            t_lo = t_mid
        else:
            t_hi = t_mid
    coord = base_pt + 0.5 * (t_lo + t_hi) * d_hat
    return coord, float(dist_fn(coord)[0])


def make_five_exterior_sources_for_geometry(
    geometry: GeometryInput, *, h_patch: float | None = None
) -> list[dict[str, Any]]:
    """Construct 5 exterior point sources (including Source 0 at exact ``0.5 h``)."""
    if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
        return make_five_exterior_sources(_ensure_hardened_vertex_domain(geometry))
    h = characteristic_patch_width(geometry) if h_patch is None else float(h_patch)

    if isinstance(geometry, IntrinsicPatchSurface):
        c_pts, c_mean = (
            geometry.panel_centers,
            np.mean(geometry.panel_centers, axis=0),
        )
        specs = (
            ("near_0.5h_surface", np.array([1.0, 0.15, 0.10]), 0.50),
            ("near_0.9h_axis2", np.array([-0.25, 1.0, 0.20]), 0.90),
            ("mid_1.3h_axis3", np.array([0.15, -0.30, 1.0]), 1.30),
            ("mid_2.0h_opp", np.array([-1.0, -0.45, -0.35]), 2.00),
            ("far_3.5h_diag", np.array([0.45, -0.85, -0.60]), 3.50),
        )
        out: list[dict[str, Any]] = []
        for name, d_pref, fac in specs:
            pid = int(
                np.argmax(
                    (c_pts - c_mean[None, :])
                    @ (d_pref / float(np.linalg.norm(d_pref)))
                )
            )
            pt0, nrm0, _ = eval_intrinsic_patch_chart(
                geometry.panel_nodes[pid],
                geometry.gl_x,
                np.array([0.0]),
                np.array([0.0]),
            )
            coord, actual_d = _bisect_exterior_point(
                pt0[0],
                nrm0[0],
                fac * h,
                lambda p: _surface_min_distance(geometry, p),
                n_expand=16,
                n_bisect=16,
                expand_factor=1.6,
            )
            out.append(
                {
                    "name": name,
                    "coord": coord,
                    "dist_to_boundary": actual_d,
                    "dist_over_h": actual_d / h,
                }
            )
        return out

    sd_fn = (
        (lambda p: _lens_signed_distance(geometry, p))
        if isinstance(geometry, SphericalLens3D)
        else (lambda p: _ridge_signed_distance(geometry, p))
    )
    a = geometry.radius
    a_specs = (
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
    for name, base_pt, direction, target_d in a_specs:
        coord, actual_d = _bisect_exterior_point(
            base_pt,
            direction,
            target_d,
            sd_fn,
            n_expand=20,
            n_bisect=44,
            expand_factor=1.8,
        )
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
    geometry: GeometryInput, *, n_per_band: int = 30, seed: int = 20261226
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Sample stratified random interior targets from ``h`` down to ``1e-6 h``."""
    if isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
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

    rng, h = np.random.default_rng(seed), characteristic_patch_width(geometry)
    targets_l: list[np.ndarray] = []
    dists_l: list[float] = []
    labels_l: list[str] = []

    if isinstance(geometry, IntrinsicPatchSurface):
        u0 = np.array([0.0], dtype=np.float64)
        p_c, n_c = np.empty((geometry.n_panels, 3)), np.empty((geometry.n_panels, 3))
        for pid in range(geometry.n_panels):
            pt, nr, _ = eval_intrinsic_patch_chart(
                geometry.panel_nodes[pid], geometry.gl_x, u0, u0
            )
            p_c[pid], n_c[pid] = pt[0], nr[0]
        d_probe = 0.25 * h
        for _ in range(12):
            if (
                float(_surface_min_distance(geometry, p_c[0] - d_probe * n_c[0])[0])
                >= 0.85 * d_probe
            ):
                break
            d_probe *= 0.65
        canonical_int, canonical_near = (
            p_c[0] - d_probe * n_c[0],
            p_c[0] - (1e-5 * h) * n_c[0],
        )
        max_safe = d_probe
        for pid in range(0, geometry.n_panels, max(1, geometry.n_panels // 8)):
            for d_try in (0.85 * h, 0.5 * h, 0.3 * h, 0.18 * h, 0.10 * h):
                if (
                    float(
                        _surface_min_distance(geometry, p_c[pid] - d_try * n_c[pid])[
                            0
                        ]
                    )
                    >= 0.88 * d_try
                ):
                    max_safe = max(max_safe, d_try)
                    break
        for b_name, lo_f, hi_f in TARGET_DISTANCE_BANDS:
            eff_hi = min(hi_f * h, 0.92 * max_safe)
            eff_lo = min(lo_f * h, 0.5 * eff_hi)
            collected = attempts = 0
            while collected < n_per_band and attempts < 40 * n_per_band:
                attempts += 1
                pid = int(rng.integers(0, geometry.n_panels))
                pt, nr, _ = eval_intrinsic_patch_chart(
                    geometry.panel_nodes[pid],
                    geometry.gl_x,
                    np.array([float(rng.uniform(-0.88, 0.88))]),
                    np.array([float(rng.uniform(-0.88, 0.88))]),
                )
                d_goal = float(
                    10.0 ** rng.uniform(math.log10(eff_lo), math.log10(eff_hi))
                )
                cand = pt[0] - d_goal * nr[0]
                d_true = (
                    float(_surface_min_distance(geometry, cand)[0])
                    if d_goal > 0.05 * h
                    else d_goal
                )
                if d_goal > 0.05 * h and abs(d_true - d_goal) > 0.25 * d_goal:
                    continue
                targets_l.append(cand)
                dists_l.append(d_true)
                labels_l.append(b_name)
                collected += 1
        return (
            np.asarray(targets_l),
            np.asarray(dists_l),
            labels_l,
            canonical_int,
            canonical_near,
        )

    a = geometry.radius
    if isinstance(geometry, SphericalLens3D):
        max_hz = geometry.sphere_r - geometry.z_off
        canonical_int = np.array([0.12, -0.08, 0.03], dtype=np.float64)
        canonical_near = np.array(
            [(a - 1e-5) * math.cos(0.65), (a - 1e-5) * math.sin(0.65), 0.0],
            dtype=np.float64,
        )
        sd_fn = lambda p: _lens_signed_distance(geometry, p)  # noqa: E731
    else:
        max_hz = 0.5 * a * geometry.slope_mean
        canonical_int = np.array([0.10, -0.05, 0.02], dtype=np.float64)
        p_e = geometry.eval_surface(+1, np.array([0.70]), np.array([0.0]))[0][0]
        canonical_near = p_e + 1e-5 * np.array(
            [-math.cos(0.70), -math.sin(0.70), 0.0]
        )
        sd_fn = lambda p: _ridge_signed_distance(geometry, p)  # noqa: E731

    for b_name, lo_f, hi_f in TARGET_DISTANCE_BANDS:
        eff_hi = min(hi_f * h, 0.75 * max_hz)
        eff_lo = min(lo_f * h, 0.5 * eff_hi)
        collected = attempts = 0
        while collected < n_per_band and attempts < 50 * n_per_band:
            attempts += 1
            d_goal = float(
                10.0 ** rng.uniform(math.log10(eff_lo), math.log10(eff_hi))
            )
            phi_r = float(rng.uniform(0.0, 2.0 * math.pi))
            if collected % 2 == 0:
                p_edge, n_p, _ = geometry.eval_surface(
                    +1, np.array([phi_r]), np.array([0.0])
                )
                _, n_m, _ = geometry.eval_surface(
                    -1, np.array([phi_r]), np.array([0.0])
                )
                half_ang = 0.5 * (
                    math.pi
                    - math.acos(float(np.clip(np.dot(n_p[0], n_m[0]), -1.0, 1.0)))
                )
                step = d_goal / max(math.sin(half_ang), 0.15)
                if step >= 0.85 * a:
                    continue
                cand = p_edge[0] + step * np.array(
                    [-math.cos(phi_r), -math.sin(phi_r), 0.0]
                )
                if isinstance(geometry, VariableDihedralRidge3D):
                    z_lo, z_hi = _ridge_surface_z_bounds(
                        geometry, np.array([cand[0]]), np.array([cand[1]])
                    )
                    cand[2] = 0.5 * (float(z_lo[0]) + float(z_hi[0]))
            else:
                p_c, n_c, _ = geometry.eval_surface(
                    +1 if collected % 4 == 1 else -1,
                    np.array([phi_r]),
                    np.array([float(rng.uniform(0.12, 0.85))]),
                )
                cand = p_c[0] - d_goal * n_c[0]
            sd = float(sd_fn(cand[None, :])[0])
            if sd >= 0.0 or -sd < 0.25 * eff_lo or -sd > 2.5 * eff_hi:
                continue
            targets_l.append(cand)
            dists_l.append(-sd)
            labels_l.append(b_name)
            collected += 1
    return (
        np.asarray(targets_l),
        np.asarray(dists_l),
        labels_l,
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
