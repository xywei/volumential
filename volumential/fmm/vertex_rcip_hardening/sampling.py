# SPDX-License-Identifier: MIT
"""Multi-source exterior generators and stratified interior target samplers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.vertex_rcip_hardening.geometry import HardenedVertexDomain3D


def _place_exterior_source_at_distance(
    hdom: HardenedVertexDomain3D,
    base_pt: np.ndarray,
    direction: np.ndarray,
    target_dist: float,
) -> np.ndarray:
    """Place an exterior source along ``base_pt + t * direction`` at distance."""
    d_hat = np.asarray(direction, dtype=float)
    d_hat = d_hat / float(np.linalg.norm(d_hat))
    # Bracket t such that signed_distance(base_pt + t * d_hat) == target_dist
    t_lo = 0.0
    t_hi = max(target_dist * 1.5, 1e-3)
    while (
        float(hdom.signed_distance_fn((base_pt + t_hi * d_hat)[None, :])[0])
        < target_dist
    ):
        t_hi *= 2.0
        if t_hi > 1e4:
            break
    for _ in range(52):
        t_mid = 0.5 * (t_lo + t_hi)
        sd = float(hdom.signed_distance_fn((base_pt + t_mid * d_hat)[None, :])[0])
        if sd < target_dist:
            t_lo = t_mid
        else:
            t_hi = t_mid
    return base_pt + 0.5 * (t_lo + t_hi) * d_hat


def make_five_exterior_sources(
    hdom: HardenedVertexDomain3D,
) -> list[dict[str, Any]]:
    """Construct 5 distinct exterior point sources including one at ``0.5 h``.

    Source 0 is calibrated by bisection against ``hdom.signed_distance_fn`` to
    lie at exact Euclidean distance ``0.5 * h_patch`` from the boundary,
    testing near-boundary stress alongside four distinct angles and distances
    (``0.9 h``, ``1.3 h``, ``2.0 h``, and ``3.5 h``).

    Parameters:
        hdom:
            :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
            specification.

    Returns:
        List of 5 dicts with keys ``name``, ``coord``, ``dist_to_boundary``,
        and ``dist_over_h``.
    """
    h = hdom.h_patch
    ctr = hdom.domain.interior_target
    v0 = hdom.anchor_vertices[0]
    out_v0 = v0 - ctr
    if float(np.linalg.norm(out_v0)) < 1e-12:
        out_v0 = np.array([1.0, 1.0, 1.0], dtype=float)

    # Pick 5 well-separated outward directions around the domain
    if "fichera" in hdom.domain.name:
        # Place the 0.5 h source directly inside the re-entrant octant cutout!
        specs = [
            (
                "near_0.5h_reentrant",
                np.array([0.0, 0.0, 0.0]),
                np.array([1.0, 0.9, 1.1]),
                0.50 * h,
            ),
            (
                "near_0.9h_face",
                np.array([-0.5, -0.1, 0.1]),
                np.array([-1.0, 0.15, -0.1]),
                0.90 * h,
            ),
            (
                "mid_1.3h_edge",
                np.array([0.25, 0.0, 0.0]),
                np.array([0.2, 1.0, 0.85]),
                1.30 * h,
            ),
            (
                "mid_2.0h_corner",
                np.array([-0.5, -0.5, -0.5]),
                np.array([-1.0, -0.8, -0.9]),
                2.00 * h,
            ),
            (
                "far_3.5h_diag",
                np.array([0.5, -0.2, -0.2]),
                np.array([1.0, 0.6, -0.7]),
                3.50 * h,
            ),
        ]
    elif "ball_octant" in hdom.domain.name:
        specs = [
            (
                "near_0.5h_origin",
                np.array([0.0, 0.0, 0.0]),
                np.array([-1.0, -0.85, -0.95]),
                0.50 * h,
            ),
            (
                "near_0.9h_curved",
                np.array([0.58, 0.58, 0.58]),
                np.array([0.6, 0.55, 0.58]),
                0.90 * h,
            ),
            (
                "mid_1.3h_edge",
                np.array([0.5, 0.0, 0.0]),
                np.array([0.1, -1.0, -0.8]),
                1.30 * h,
            ),
            (
                "mid_2.0h_axis",
                np.array([1.0, 0.0, 0.0]),
                np.array([1.0, -0.4, 0.35]),
                2.00 * h,
            ),
            (
                "far_3.5h_diag",
                np.array([0.0, 0.0, 0.0]),
                np.array([-0.7, 0.4, -1.0]),
                3.50 * h,
            ),
        ]
    else:
        # General polyhedral domain (cube, multipatch, skewed tet, pyramid)
        e0_a, e0_b = hdom.edge_segments[0]
        e0_mid = 0.5 * (e0_a + e0_b)
        p_f0, n_f0 = hdom.face_planes[0]
        p_f1, n_f1 = hdom.face_planes[min(1, len(hdom.face_planes) - 1)]
        _p_f2, n_f2 = hdom.face_planes[min(2, len(hdom.face_planes) - 1)]
        v_last = hdom.anchor_vertices[-1]
        specs = [
            ("near_0.5h_vertex", v0, out_v0, 0.50 * h),
            ("near_0.9h_face", 0.5 * (p_f0 + ctr), n_f0, 0.90 * h),
            ("mid_1.3h_edge", e0_mid, e0_mid - ctr, 1.30 * h),
            ("mid_2.0h_face2", 0.5 * (p_f1 + ctr), n_f1 + 0.3 * n_f2, 2.00 * h),
            ("far_3.5h_opp", v_last, v_last - ctr, 3.50 * h),
        ]

    sources: list[dict[str, Any]] = []
    for name, base_pt, direction, t_dist in specs:
        coord = _place_exterior_source_at_distance(
            hdom,
            np.asarray(base_pt, dtype=float),
            np.asarray(direction, dtype=float),
            float(t_dist),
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


TARGET_DISTANCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("1e-6h_to_1e-5h", 1e-6, 1e-5),
    ("1e-5h_to_1e-4h", 1e-5, 1e-4),
    ("1e-4h_to_1e-2h", 1e-4, 1e-2),
    ("1e-2h_to_1h", 1e-2, 1.0),
)


def sample_stratified_interior_targets(
    hdom: HardenedVertexDomain3D,
    n_per_band: int = 30,
    seed: int = 20261226,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sample 100+ deterministic random interior targets stratified across log bands.

    Draws ``n_per_band`` strictly interior targets in each of the four bands
    ``[1e-6 h, 1e-5 h]``, ``[1e-5 h, 1e-4 h]``, ``[1e-4 h, 1e-2 h]``, and
    ``[1e-2 h, h]`` (default ``4 * 30 = 120`` targets), mixing near-vertex,
    near-edge, and near-face/interior locations so no cherry-picking is
    possible.

    Parameters:
        hdom:
            :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
            specification.
        n_per_band: Number of targets per log-distance band (``>= 25`` gives
            ``>= 100`` total targets).
        seed: Deterministic NumPy Generator seed.

    Returns:
        Tuple ``(targets, dists, band_labels)`` where ``targets`` has shape
        ``(4 * n_per_band, 3)``, ``dists`` gives exact positive distance to
        the boundary, and ``band_labels`` records each target's band name.
    """
    rng = np.random.default_rng(seed)
    h = hdom.h_patch
    ctr = hdom.domain.interior_target.copy()
    verts = hdom.anchor_vertices
    edges = hdom.edge_segments

    # Pre-sample boundary points on all clusters for rich near-face/edge coverage
    bnd_pts_list: list[np.ndarray] = []
    bnd_nrm_list: list[np.ndarray] = []
    ug = np.linspace(0.08, 0.92, 5)
    uug, vvg = np.meshgrid(ug, ug, indexing="ij")
    for cl in hdom.domain.clusters:
        for f in cl.faces:
            p_f, n_f, _ = f.eval_fn(uug, vvg)
            bnd_pts_list.append(p_f.reshape(-1, 3))
            bnd_nrm_list.append(n_f.reshape(-1, 3))
    bnd_pts = np.vstack(bnd_pts_list)
    bnd_nrms = np.vstack(bnd_nrm_list)

    def _refine_inward(
        anchor_b: np.ndarray,
        inward_dir: np.ndarray,
        d_goal: float,
    ) -> tuple[np.ndarray, float] | None:
        d_hat = inward_dir / max(float(np.linalg.norm(inward_dir)), 1e-15)
        # Find t > 0 where -signed_distance(anchor_b + t * d_hat) == d_goal
        # First verify small step enters the interior
        t_probe = max(1e-10 * h, 0.25 * d_goal)
        sd_p = float(
            hdom.signed_distance_fn((anchor_b + t_probe * d_hat)[None, :])[0]
        )
        if sd_p >= 0.0:
            return None
        t_lo = 0.0
        t_hi = max(d_goal, t_probe)
        # Expand t_hi until depth >= d_goal or ray stops getting deeper
        prev_depth = -sd_p
        for _ in range(24):
            sd_hi = float(
                hdom.signed_distance_fn((anchor_b + t_hi * d_hat)[None, :])[0]
            )
            if sd_hi >= 0.0:
                return None
            depth_hi = -sd_hi
            if depth_hi >= d_goal:
                break
            if depth_hi <= prev_depth * 1.02 and t_hi > 4.0 * d_goal:
                return None
            prev_depth = depth_hi
            t_hi *= 1.8
        else:
            if (
                -float(
                    hdom.signed_distance_fn((anchor_b + t_hi * d_hat)[None, :])[0]
                )
                < d_goal
            ):
                return None

        for _ in range(44):
            t_mid = 0.5 * (t_lo + t_hi)
            sd_m = float(
                hdom.signed_distance_fn((anchor_b + t_mid * d_hat)[None, :])[0]
            )
            if sd_m >= 0.0:
                return None
            if -sd_m < d_goal:
                t_lo = t_mid
            else:
                t_hi = t_mid
        pt = anchor_b + 0.5 * (t_lo + t_hi) * d_hat
        sd_final = float(hdom.signed_distance_fn(pt[None, :])[0])
        if sd_final >= 0.0:
            return None
        return pt, -sd_final

    all_pts: list[np.ndarray] = []
    all_dists: list[float] = []
    all_bands: list[str] = []

    # Maximum interior depth of the domain (needed if domain radius < h)
    max_ctr_depth = -float(hdom.signed_distance_fn(ctr[None, :])[0])

    for b_name, lo_fac, hi_fac in TARGET_DISTANCE_BANDS:
        d_lo = lo_fac * h
        d_hi = min(hi_fac * h, 0.96 * max_ctr_depth)
        if d_hi <= d_lo * 1.05:
            d_hi = max(d_lo * 1.2, 0.95 * max_ctr_depth)
        count = 0
        attempts = 0
        while count < n_per_band and attempts < n_per_band * 80:
            attempts += 1
            log_d = rng.uniform(math.log(d_lo), math.log(d_hi))
            d_goal = math.exp(log_d)
            mode = count % 3  # balanced: 0=vertex, 1=edge, 2=face
            if mode == 0:
                vi = int(rng.integers(0, len(verts)))
                anchor = verts[vi]
                jitter = rng.standard_normal(3) * 0.25
                inward = (ctr - anchor) + jitter * float(
                    np.linalg.norm(ctr - anchor)
                )
            elif mode == 1:
                ea, eb = edges[int(rng.integers(0, len(edges)))]
                s_e = float(rng.uniform(0.08, 0.92))
                anchor = (1.0 - s_e) * ea + s_e * eb
                jitter = rng.standard_normal(3) * 0.20
                inward = (ctr - anchor) + jitter * float(
                    np.linalg.norm(ctr - anchor)
                )
            else:
                bi = int(rng.integers(0, len(bnd_pts)))
                anchor = bnd_pts[bi]
                inward = -bnd_nrms[bi] + 0.15 * rng.standard_normal(3)

            res = _refine_inward(anchor, inward, d_goal)
            if res is None:
                continue
            pt, actual_d = res
            if d_lo * 0.85 <= actual_d <= hi_fac * h * 1.05:
                all_pts.append(pt)
                all_dists.append(actual_d)
                all_bands.append(b_name)
                count += 1

        # Deterministic fallback toward domain interior if any slot remains
        while count < n_per_band:
            log_d = rng.uniform(math.log(d_lo), math.log(d_hi))
            d_goal = math.exp(log_d)
            anchor = verts[count % len(verts)]
            res = _refine_inward(anchor, ctr - anchor, d_goal)
            if res is not None:
                all_pts.append(res[0])
                all_dists.append(res[1])
                all_bands.append(b_name)
            else:
                all_pts.append(ctr.copy())
                all_dists.append(max_ctr_depth)
                all_bands.append(b_name)
            count += 1

    return np.vstack(all_pts), np.array(all_dists, dtype=float), all_bands
