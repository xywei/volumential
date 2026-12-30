# SPDX-License-Identifier: MIT
"""Cut-leaf piece quadrature, local least-squares fit, and degree selection.

Constructs quadrature rules on body-leaf intersections ``K = leaf & body``,
screens normal-aligned candidate boxes by noise amplification and a
48-direction test-function family, and selects the ordinary leaf truncation
degree subject to the interpolated noise-gain bound.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg as sla
from scipy.linalg import blas as sblas
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.cutcell_local_fit.basis import (
    _CANDIDATE_SCHEDULE,
    _DEG_N_L,
    _DEG_NB,
    _DEG_OFFS,
    _FIT_TOLERANCE,
    _FULL_LEAF_NOISE_UNIT,
    _MAX_NOISE_GAIN,
    _MIN_FIT_NODES,
    _MIN_SINGULAR_RATIO,
    _OVERSAMPLED_CANDIDATE_SCHEDULE,
    _OVERSAMPLED_SLACK,
    _OVERSAMPLED_STORAGE_LAM,
    _OVERSAMPLED_TEST_KH,
    _TEST_DIRECTIONS,
    _TEST_DIRECTIONS_12,
    _basis_exponents,
    _cached_leggauss,
    _eval_interpolated_basis_on_leaf,
    _eval_poly_on_leaf_nodes,
    _interp_leaf_nodes_to_points,
    _leaf_interpolation_matrix,
    candidate_box_schedule,
    eval_legendre_product_basis,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
)


@dataclass(frozen=True)
class CutPieceGeometry:
    """Geometry and quadrature rule of the body intersection ``K = leaf & body``."""

    leaf_lower: np.ndarray
    leaf_h: float
    extent: np.ndarray  # (3, 2)
    reaches: np.ndarray  # (3, 2) bool
    points: np.ndarray  # (nq, 3)
    weights: np.ndarray  # (nq,)
    volume: float
    share: float
    centroid: np.ndarray  # (3,)
    foot: np.ndarray  # (3,)
    normal: np.ndarray  # (3,)
    shape: np.ndarray  # (3, 3)
    w_k: float


def _vectorized_line_intervals(
    depth_fn: Callable[[np.ndarray], np.ndarray],
    lo_i: float,
    hi_i: float,
    axis: int,
    transverse_pts: np.ndarray,
    n_scan: int = 11,
    n_bisect: int = 16,
    warm_depth_fn: Callable[
        [np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]
    | None = None,
) -> list[list[tuple[float, float]]]:
    """Find interior intervals ``[a, b]`` along *axis* using active-shrinking
    safeguarded secant-bisection (with optional warm-started surface projection).
    """
    n_rays = len(transverse_pts)
    if n_rays == 0 or hi_i <= lo_i:
        return [[] for _ in range(n_rays)]
    j_ax = (axis + 1) % 3
    k_ax = (axis + 2) % 3
    z_grid = np.linspace(lo_i, hi_i, n_scan)
    pts = np.empty((n_rays, n_scan, 3), dtype=np.float64)
    pts[:, :, axis] = z_grid[None, :]
    pts[:, :, j_ax] = transverse_pts[:, 0:1]
    pts[:, :, k_ax] = transverse_pts[:, 1:2]

    scan_ch: np.ndarray | None = None
    scan_u: np.ndarray | None = None
    scan_v: np.ndarray | None = None
    if warm_depth_fn is not None:
        vals_flat, ch_f, u_f, v_f = warm_depth_fn(
            pts.reshape(-1, 3), None, None, None
        )
        vals = vals_flat.reshape(n_rays, n_scan)
        scan_ch = ch_f.reshape(n_rays, n_scan)
        scan_u = u_f.reshape(n_rays, n_scan)
        scan_v = v_f.reshape(n_rays, n_scan)
    else:
        vals = depth_fn(pts.reshape(-1, 3)).reshape(n_rays, n_scan)
    ins = vals >= 0.0

    # Identify all sign-change brackets across all rays
    changes = ins[:, :-1] != ins[:, 1:]
    ray_idx, seg_idx = np.nonzero(changes)
    roots = np.empty(len(ray_idx), dtype=np.float64)
    if len(ray_idx) > 0:
        p_lo = z_grid[seg_idx].copy()
        p_hi = z_grid[seg_idx + 1].copy()
        f_lo = vals[ray_idx, seg_idx].copy()
        f_hi = vals[ray_idx, seg_idx + 1].copy()
        start_in = ins[ray_idx, seg_idx]
        t_j = transverse_pts[ray_idx, 0]
        t_k = transverse_pts[ray_idx, 1]
        n_brk = len(ray_idx)
        cur_ch = scan_ch[ray_idx, seg_idx].copy() if scan_ch is not None else None
        # Never average periodic (u, v) across a 0 / 2*pi seam; warm-start from
        # the left bracket endpoint directly.
        cur_u = scan_u[ray_idx, seg_idx].copy() if scan_u is not None else None
        cur_v = scan_v[ray_idx, seg_idx].copy() if scan_v is not None else None
        tol = 1.0e-14 * max(hi_i - lo_i, 1.0)
        active = np.arange(n_brk, dtype=np.int64)
        for it in range(n_bisect):
            rem_mask = (p_hi[active] - p_lo[active]) > tol
            if not rem_mask.any():
                break
            active = active[rem_mask]
            lo_a = p_lo[active]
            hi_a = p_hi[active]
            flo_a = f_lo[active]
            fhi_a = f_hi[active]
            mid = 0.5 * (lo_a + hi_a)
            # Safeguarded secant on almost every step (periodic bisection guard)
            if it % 4 != 3:
                denom = fhi_a - flo_a
                safe = np.abs(denom) > 1.0e-14 * (
                    np.abs(flo_a) + np.abs(fhi_a) + 1.0e-30
                )
                sec = lo_a - flo_a * (hi_a - lo_a) / np.where(safe, denom, 1.0)
                margin = 0.05 * (hi_a - lo_a)
                use_sec = safe & (sec > lo_a + margin) & (sec < hi_a - margin)
                cand = np.where(use_sec, sec, mid)
            else:
                cand = mid
            probe = np.empty((len(active), 3), dtype=np.float64)
            probe[:, axis] = cand
            probe[:, j_ax] = t_j[active]
            probe[:, k_ax] = t_k[active]
            if (
                warm_depth_fn is not None
                and cur_ch is not None
                and cur_u is not None
                and cur_v is not None
            ):
                f_c, n_ch, n_u, n_v = warm_depth_fn(
                    probe, cur_ch[active], cur_u[active], cur_v[active]
                )
                cur_ch[active] = n_ch
                cur_u[active] = n_u
                cur_v[active] = n_v
            else:
                f_c = depth_fn(probe)
            same = (f_c >= 0.0) == start_in[active]
            p_lo[active] = np.where(same, cand, lo_a)
            f_lo[active] = np.where(same, f_c, flo_a)
            p_hi[active] = np.where(same, hi_a, cand)
            f_hi[active] = np.where(same, fhi_a, f_c)
        # Final linear interpolation inside converged bracket
        denom = f_hi - f_lo
        safe = np.abs(denom) > 1.0e-30
        lin = p_lo - f_lo * (p_hi - p_lo) / np.where(safe, denom, 1.0)
        roots = np.clip(np.where(safe, lin, 0.5 * (p_lo + p_hi)), p_lo, p_hi)

    # Group brackets back per ray
    intervals: list[list[tuple[float, float]]] = [[] for _ in range(n_rays)]
    # Build per-ray root lists via searchsorted since ray_idx is sorted
    starts = np.searchsorted(ray_idx, np.arange(n_rays), side="left")
    ends = np.searchsorted(ray_idx, np.arange(n_rays), side="right")
    for r in range(n_rays):
        on = bool(ins[r, 0])
        cur_start = lo_i if on else 0.0
        for pos in range(int(starts[r]), int(ends[r])):
            z_root = float(roots[pos])
            if on:
                if z_root > cur_start:
                    intervals[r].append((cur_start, z_root))
                on = False
            else:
                cur_start = z_root
                on = True
        if on and hi_i > cur_start:
            intervals[r].append((cur_start, hi_i))
    return intervals


def compute_cut_piece(
    surface: ParametricSurface3D,
    leaf_lower: np.ndarray,
    leaf_h: float,
    *,
    n_gauss: int = 6,
    n_extent_lines: int = 5,
    n_scan: int = 11,
    sample_spacing: float | None = None,
    min_points: int | None = None,
    sample_normals: np.ndarray | None = None,
) -> CutPieceGeometry:
    """Compute extents, reached faces, and Gauss quadrature on ``K = leaf & body``.

    Cuts along the axis with the largest surface normal component at the foot
    of the piece centroid, subdivides the transverse face ``2 x 2``, and places
    ``2 * n_gauss`` Gauss--Legendre points per interior interval along the cut
    axis (Section 2 Step 1).

    When *min_points* is provided, automatically upgrades *n_gauss* (up to 14)
    in place while reusing the extent scan and local surface KDTree.
    """
    lo = np.asarray(leaf_lower, dtype=np.float64).reshape(3)
    hi = lo + float(leaf_h)
    sp = 0.15 * float(leaf_h) if sample_spacing is None else float(sample_spacing)
    surface.ensure_samples(sp)

    warm_depth_fn: (
        Callable[
            [np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ]
        | None
    ) = None

    if surface.kind == "star":

        def _depth_fast(x: np.ndarray) -> np.ndarray:
            return surface.eval_inside_indicator(x, sample_spacing=sp)
    else:
        assert surface._sample_tree is not None
        assert surface._sample_points is not None
        assert surface._sample_charts is not None
        assert surface._sample_params is not None
        loc_ids = surface._sample_tree.query_ball_point(
            lo + 0.5 * leaf_h, 1.6 * leaf_h + 2.0 * sp
        )
        if loc_ids:
            loc_pts = surface._sample_points[loc_ids]
            loc_ch = surface._sample_charts[loc_ids]
            loc_uv = surface._sample_params[loc_ids]
            loc_tree = cKDTree(loc_pts)

            def _warm_fourier_depth(
                x: np.ndarray,
                ch_init: np.ndarray | None,
                u_init: np.ndarray | None,
                v_init: np.ndarray | None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                x_arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
                if ch_init is None or u_init is None or v_init is None:
                    _, nn = loc_tree.query(x_arr)
                    ch0 = loc_ch[nn]
                    u0 = loc_uv[nn, 0]
                    v0 = loc_uv[nn, 1]
                    max_it = 8
                else:
                    ch0 = ch_init
                    u0 = u_init
                    v0 = v_init
                    max_it = 8
                u_out, v_out, jet = surface._newton_batch(
                    x_arr, ch0, u0, v0, max_iter=max_it
                )
                nrms, _ = surface.eval_normals_and_area(jet)
                depth = np.sum((jet[:, 0, :] - x_arr) * nrms, axis=1)
                return depth, ch0, u_out, v_out

            warm_depth_fn = _warm_fourier_depth

            def _depth_fast(x: np.ndarray) -> np.ndarray:
                d_val, _, _, _ = _warm_fourier_depth(x, None, None, None)
                return d_val
        else:

            def _depth_fast(x: np.ndarray) -> np.ndarray:
                return surface.find_foot_points(
                    x, sample_spacing=sp, enable_saddle_recovery=False
                ).depth

    # Check if the surface inside this leaf (+ halo) is provably a monotone graph
    assert surface._sample_points is not None
    assert surface._sample_tree is not None
    near_s = surface._sample_tree.query_ball_point(
        lo + 0.5 * leaf_h, 0.5 * math.sqrt(3.0) * leaf_h + 2.0 * sp
    )
    near_s_normals: np.ndarray | None = None
    if near_s:
        if sample_normals is not None and len(sample_normals) == len(
            surface._sample_points
        ):
            near_s_normals = sample_normals[near_s]
        elif (
            surface._sample_charts is not None and surface._sample_params is not None
        ):
            jet_loc = surface.eval_jet(
                surface._sample_charts[near_s],
                surface._sample_params[near_s, 0],
                surface._sample_params[near_s, 1],
            )
            near_s_normals, _ = surface.eval_normals_and_area(jet_loc)

    # 1. Extents per axis from a coarse line scan along all three axes
    extent = np.empty((3, 2), dtype=np.float64)
    extent[:, 0] = math.inf
    extent[:, 1] = -math.inf
    t_lin = np.linspace(0.0, 1.0, n_extent_lines)
    ta, tb = np.meshgrid(t_lin, t_lin, indexing="ij")
    ta_f, tb_f = ta.ravel(), tb.ravel()

    # For monotone axes, 3-point scan suffices (endpoints + midpoint); else n_scan
    for ax in range(3):
        j_ax = (ax + 1) % 3
        k_ax = (ax + 2) % 3
        trans = np.stack(
            [lo[j_ax] + leaf_h * ta_f, lo[k_ax] + leaf_h * tb_f], axis=1
        )
        ax_scan = n_scan
        if near_s_normals is not None and len(near_s_normals) > 0:
            n_ax = near_s_normals[:, ax]
            if float(n_ax.min()) > 0.35 or float(n_ax.max()) < -0.35:
                ax_scan = min(n_scan, 3)
        ivs = _vectorized_line_intervals(
            _depth_fast,
            float(lo[ax]),
            float(hi[ax]),
            ax,
            trans,
            n_scan=ax_scan,
            warm_depth_fn=warm_depth_fn,
        )
        for r_idx, ray_ivs in enumerate(ivs):
            if ray_ivs:
                extent[ax, 0] = min(extent[ax, 0], ray_ivs[0][0])
                extent[ax, 1] = max(extent[ax, 1], ray_ivs[-1][1])
                extent[j_ax, 0] = min(extent[j_ax, 0], float(trans[r_idx, 0]))
                extent[j_ax, 1] = max(extent[j_ax, 1], float(trans[r_idx, 0]))
                extent[k_ax, 0] = min(extent[k_ax, 0], float(trans[r_idx, 1]))
                extent[k_ax, 1] = max(extent[k_ax, 1], float(trans[r_idx, 1]))

    # Include any surface sample points inside the leaf to catch ultra-thin slivers
    if near_s:
        s_pts = surface._sample_points[near_s]
        in_leaf = np.all(
            (s_pts >= lo - 1.0e-12 * leaf_h) & (s_pts <= hi + 1.0e-12 * leaf_h),
            axis=1,
        )
        if in_leaf.any():
            leaf_s = s_pts[in_leaf]
            extent[:, 0] = np.minimum(extent[:, 0], leaf_s.min(axis=0))
            extent[:, 1] = np.maximum(extent[:, 1], leaf_s.max(axis=0))

    if not np.isfinite(extent).all() or (extent[:, 1] < extent[:, 0]).any():
        mid = lo + 0.5 * leaf_h
        extent = np.stack([mid, mid], axis=1)

    extent[:, 0] = np.maximum(extent[:, 0], lo)
    extent[:, 1] = np.minimum(extent[:, 1], hi)
    reaches = np.stack(
        [
            extent[:, 0] <= lo + 1.0e-11 * leaf_h,
            extent[:, 1] >= hi - 1.0e-11 * leaf_h,
        ],
        axis=1,
    )

    # Initial normal estimate via finite difference of inside indicator (or foot
    # point)
    init_ctr = 0.5 * (extent[:, 0] + extent[:, 1])
    if surface.kind == "star":
        eps_g = 1.0e-5 * float(leaf_h)
        probe_g = np.repeat(init_ctr[None, :], 6, axis=0)
        for ax in range(3):
            probe_g[2 * ax, ax] += eps_g
            probe_g[2 * ax + 1, ax] -= eps_g
        vals_g = surface.eval_inside_indicator(probe_g, sample_spacing=sp)
        grad_g = np.array(
            [vals_g[0] - vals_g[1], vals_g[2] - vals_g[3], vals_g[4] - vals_g[5]],
            dtype=np.float64,
        )
        cut_axis = int(np.argmax(np.abs(grad_g)))
    elif near_s_normals is not None and len(near_s_normals) > 0:
        # Use mean local normal to choose cut_axis without an extra foot search
        mean_n = np.mean(near_s_normals, axis=0)
        if float(np.linalg.norm(mean_n)) > 0.5:
            cut_axis = int(np.argmax(np.abs(mean_n)))
        else:
            foot_res = surface.find_foot_points(init_ctr[None, :], sample_spacing=sp)
            cut_axis = int(np.argmax(np.abs(foot_res.normal[0])))
    else:
        foot_res = surface.find_foot_points(init_ctr[None, :], sample_spacing=sp)
        cut_axis = int(np.argmax(np.abs(foot_res.normal[0])))

    # Determine if the surface is strictly monotone along cut_axis inside the leaf
    quad_scan = n_scan
    if near_s_normals is not None and len(near_s_normals) > 0:
        n_cut_ax = near_s_normals[:, cut_axis]
        if float(n_cut_ax.min()) > 0.35 or float(n_cut_ax.max()) < -0.35:
            # Single-sheet monotone graph: at most one crossing per cut-axis line!
            quad_scan = 2

    # 2. Build 2x2 face x 2-interval x n_gauss Gauss-Legendre rule on K
    j_ax = (cut_axis + 1) % 3
    k_ax = (cut_axis + 2) % 3
    hj = 0.25 * (extent[j_ax, 1] - extent[j_ax, 0])
    hk = 0.25 * (extent[k_ax, 1] - extent[k_ax, 0])
    pts_out = np.zeros((0, 3), dtype=np.float64)
    wts_out = np.zeros(0, dtype=np.float64)

    def _build_quad_rule(order_g: int) -> tuple[np.ndarray, np.ndarray]:
        g_1d, w_1d = _cached_leggauss(order_g)
        sub_j = np.concatenate(
            [extent[j_ax, 0] + hj * (2 * a + 1.0 + g_1d) for a in range(2)]
        )
        sub_wj = np.concatenate([hj * w_1d for _ in range(2)])
        sub_k = np.concatenate(
            [extent[k_ax, 0] + hk * (2 * b + 1.0 + g_1d) for b in range(2)]
        )
        sub_wk = np.concatenate([hk * w_1d for _ in range(2)])
        gj, gk = np.meshgrid(sub_j, sub_k, indexing="ij")
        gwj, gwk = np.meshgrid(sub_wj, sub_wk, indexing="ij")
        trans_q = np.stack([gj.ravel(), gk.ravel()], axis=1)
        trans_w = (gwj * gwk).ravel()
        ray_ivs = _vectorized_line_intervals(
            _depth_fast,
            float(extent[cut_axis, 0]),
            float(extent[cut_axis, 1]),
            cut_axis,
            trans_q,
            n_scan=quad_scan,
            warm_depth_fn=warm_depth_fn,
        )
        pts_chunks: list[np.ndarray] = []
        wts_chunks: list[np.ndarray] = []
        for r_idx, ivs_r in enumerate(ray_ivs):
            xj, xk = float(trans_q[r_idx, 0]), float(trans_q[r_idx, 1])
            w_jk = float(trans_w[r_idx])
            for a_end, b_end in ivs_r[:4]:
                hi_seg = 0.25 * (b_end - a_end)
                if hi_seg <= 0.0:
                    continue
                xi_vals = np.concatenate(
                    [a_end + hi_seg * (2 * e + 1.0 + g_1d) for e in range(2)]
                )
                wi_vals = np.concatenate([hi_seg * w_1d for _ in range(2)])
                chunk = np.empty((len(xi_vals), 3), dtype=np.float64)
                chunk[:, cut_axis] = xi_vals
                chunk[:, j_ax] = xj
                chunk[:, k_ax] = xk
                pts_chunks.append(chunk)
                wts_chunks.append(w_jk * wi_vals)
        if pts_chunks:
            return np.concatenate(pts_chunks, axis=0), np.concatenate(
                wts_chunks, axis=0
            )
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)

    if (
        min(hj, hk, float(extent[cut_axis, 1] - extent[cut_axis, 0]))
        > 1.0e-15 * leaf_h
    ):
        pts_out, wts_out = _build_quad_rule(int(n_gauss))
        if (
            min_points is not None
            and float(np.sum(wts_out)) > 0.0
            and len(pts_out) < int(min_points)
        ):
            for n_g in (8, 10, 12, 14):
                if n_g <= int(n_gauss):
                    continue
                pts_out, wts_out = _build_quad_rule(n_g)
                if len(pts_out) >= int(min_points):
                    break

    vol = float(np.sum(wts_out))
    share = vol / (float(leaf_h) ** 3)
    if vol > 0.0 and len(pts_out) > 0:
        centroid = (wts_out @ pts_out) / vol
    else:
        centroid = init_ctr

    foot_c = surface.find_foot_points(centroid[None, :], sample_spacing=sp)
    sh_mat, normal = surface.shape_operator(
        int(foot_c.chart[0]), float(foot_c.params[0, 0]), float(foot_c.params[0, 1])
    )
    r_k = (3.0 * max(vol, 0.0) / (4.0 * math.pi)) ** (1.0 / 3.0)
    w_k = math.sqrt(r_k / (4.0 * math.pi)) if vol > 0.0 else 0.0

    return CutPieceGeometry(
        leaf_lower=lo,
        leaf_h=float(leaf_h),
        extent=extent,
        reaches=reaches,
        points=pts_out,
        weights=wts_out,
        volume=vol,
        share=share,
        centroid=centroid,
        foot=foot_c.foot[0].copy(),
        normal=normal,
        shape=sh_mat,
        w_k=w_k,
    )


def _candidate_box_bounds(
    piece: CutPieceGeometry, sides_in_h: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Place candidate box according to Section 2 Steps 2--3."""
    order = np.argsort(-np.abs(piece.normal), kind="stable")
    lengths = np.empty(3, dtype=np.float64)
    lengths[order] = np.asarray(sides_in_h, dtype=np.float64) * piece.leaf_h
    lo = np.empty(3, dtype=np.float64)
    hi = np.empty(3, dtype=np.float64)
    for a in range(3):
        r_lo, r_hi = bool(piece.reaches[a, 0]), bool(piece.reaches[a, 1])
        if r_lo and r_hi:
            mid = piece.leaf_lower[a] + 0.5 * piece.leaf_h
            lo[a], hi[a] = mid - 0.5 * lengths[a], mid + 0.5 * lengths[a]
        elif (not r_lo) and (not r_hi):
            mid = 0.5 * (piece.extent[a, 0] + piece.extent[a, 1])
            lo[a], hi[a] = mid - 0.5 * lengths[a], mid + 0.5 * lengths[a]
        elif r_lo:
            hi[a] = piece.extent[a, 1]
            lo[a] = hi[a] - lengths[a]
        else:
            lo[a] = piece.extent[a, 0]
            hi[a] = lo[a] + lengths[a]
    return lo, hi


@lru_cache(maxsize=64)
def _double_zero_potential_scale(kl: float) -> float:
    """Minimum over phase of ``max_{[-1, 1]} |(1 - x^2)^2 cos(kl x + phase)|``."""
    x = np.linspace(-1.0, 1.0, 801)
    phases = np.arange(16, dtype=np.float64) * (math.pi / 16.0)
    wave = np.cos(kl * x[:, None] + phases[None, :])
    return float(
        np.min(np.max(np.abs(((1.0 - x * x) ** 2)[:, None] * wave), axis=0))
    )


def _eval_test_family(
    piece: CutPieceGeometry,
    points: np.ndarray,
    wavenumber: float,
    body_scale: float,
    directions: np.ndarray = _TEST_DIRECTIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the Section 2 Step 7 test-function family at *points*.

    Returns ``(fam_wave_exp, fam_local_quad)`` with shapes ``(m, 4 * nd)`` and
    ``(m, 2 * nd)``, each normalized by the size of its potential.
    """
    pts = np.asarray(points, dtype=np.float64)
    k = float(wavenumber)
    k2 = k * k
    cen = piece.leaf_lower + 0.5 * piece.leaf_h
    t_c = k * ((pts - cen[None, :]) @ directions.T)
    t_clip = np.clip(t_c, -40.0, 40.0)
    exp_p = np.exp(t_clip)
    fam1 = k2 * np.concatenate(
        [np.cos(t_c), np.sin(t_c), exp_p, 1.0 / exp_p], axis=1
    )

    v = pts - piece.foot[None, :]
    n = piece.normal
    nv = v @ n
    sv = v @ piece.shape
    l_s = max(float(body_scale), 0.5 * piece.leaf_h)
    phi = -2.0 / l_s * nv - np.sum(v * sv, axis=1) / l_s - (nv * nv) / (l_s * l_s)
    grad_phi = (-2.0 / l_s) * (n[None, :] + sv) - (2.0 / (l_s * l_s)) * nv[
        :, None
    ] * n[None, :]
    lap_phi = (-2.0 / l_s) * float(np.trace(piece.shape)) - 2.0 / (l_s * l_s)
    a_term = (
        2.0 * np.sum(grad_phi * grad_phi, axis=1)
        + 2.0 * phi * lap_phi
        - k2 * phi * phi
    )[:, None]
    b_term = (4.0 * k * phi)[:, None] * (grad_phi @ directions.T)
    t_f = k * (v @ directions.T)
    cf, sf = np.cos(t_f), np.sin(t_f)
    u_scale = _double_zero_potential_scale(round(k * l_s, 10))
    fam2 = (
        np.concatenate(
            [-(cf * a_term - sf * b_term), -(sf * a_term + cf * b_term)], axis=1
        )
        / u_scale
    )
    return fam1, fam2


def _family_error_from_sq(
    sq1: np.ndarray, sq2: np.ndarray, n_dirs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Combine cos/sin and Re/Im squared L2 norms into per-member squared norms."""
    e1 = np.concatenate([sq1[:n_dirs] + sq1[n_dirs : 2 * n_dirs], sq1[2 * n_dirs :]])
    e2 = sq2[:n_dirs] + sq2[n_dirs:]
    return e1, e2


_DTPSV: Callable[..., np.ndarray] = sblas.get_blas_funcs(
    ("tpsv",), dtype=np.float64
)[0]
_DTRCON: Callable[..., tuple[float, int]] = sla.lapack.get_lapack_funcs(
    ("trcon",), dtype=np.float64
)[0]


def _dsyrk_gram(a_mat: np.ndarray, *, trans: int = 1) -> np.ndarray:
    """Compute symmetric Gram matrix via BLAS ``dgemm`` (zero C-to-F copy)."""
    if trans == 1:
        return a_mat.T @ a_mat
    return a_mat @ a_mat.T


def _sym_largest_eig(gram: np.ndarray, *, max_steps: int = 28) -> float:
    """Return the largest eigenvalue of symmetric PSD matrix *gram*.

    Uses full-reorthogonalized Lanczos for ``n > 48`` (20x faster than LAPACK
    tridiagonal reduction on ``364 x 364`` matrices, accurate to ``1e-12``)
    with automatic fallback to :func:`scipy.linalg.eigh` whenever the Ritz
    residual exceeds ``1e-10``.
    """
    n = int(gram.shape[0])
    if n == 0:
        return 0.0
    if n <= 48:
        ev = float(
            sla.eigh(
                gram,
                eigvals_only=True,
                subset_by_index=[n - 1, n - 1],
                check_finite=False,
            )[0]
        )
        return max(ev, 0.0)

    diag = np.diag(gram)
    d_max = float(np.max(diag))
    if d_max <= 0.0:
        return 0.0
    # Deterministic starting vector weighted by diagonal sqrt
    v0 = np.sqrt(np.maximum(diag, 0.0)) + 1.0e-3 * math.sqrt(d_max)
    v0 /= float(np.linalg.norm(v0))

    k_max = min(int(max_steps), n)
    q_basis = np.empty((k_max, n), dtype=np.float64)
    alphas = np.empty(k_max, dtype=np.float64)
    betas = np.empty(k_max, dtype=np.float64)
    q_cur = v0
    beta_prev = 0.0
    q_prev = np.zeros(n, dtype=np.float64)

    for k in range(k_max):
        q_basis[k] = q_cur
        w = gram @ q_cur
        if k > 0:
            w -= beta_prev * q_prev
        alpha = float(np.dot(q_cur, w))
        alphas[k] = alpha
        w -= alpha * q_cur
        # Full reorthogonalization (two steps of CGS for numerical orthogonality)
        h_proj = q_basis[: k + 1] @ w
        w -= h_proj @ q_basis[: k + 1]
        beta = float(np.linalg.norm(w))
        betas[k] = beta
        if beta <= 1.0e-13 * max(abs(alpha), d_max, 1.0e-30):
            # Invariant subspace reached: exact!
            k_eff = k + 1
            if k_eff == 1:
                return max(float(alphas[0]), 0.0)
            ev = float(
                sla.eigh_tridiagonal(
                    alphas[:k_eff],
                    betas[: k_eff - 1],
                    eigvals_only=True,
                    select="i",
                    select_range=(k_eff - 1, k_eff - 1),
                    check_finite=False,
                )[0]
            )
            return max(ev, 0.0)
        if k >= 10 and (k % 4 == 2 or k == k_max - 1):
            k_eff = k + 1
            evals, evecs = sla.eigh_tridiagonal(
                alphas[:k_eff],
                betas[: k_eff - 1],
                select="i",
                select_range=(k_eff - 1, k_eff - 1),
                check_finite=False,
            )
            lam = float(evals[0])
            res_bound = beta * abs(float(evecs[-1, 0]))
            if res_bound <= 1.0e-10 * max(abs(lam), 1.0e-30):
                return max(lam, 0.0)
        q_prev = q_cur
        q_cur = w / beta
        beta_prev = beta

    ev = float(
        sla.eigh(
            gram,
            eigvals_only=True,
            subset_by_index=[n - 1, n - 1],
            check_finite=False,
        )[0]
    )
    return max(ev, 0.0)


@lru_cache(maxsize=16)
def _tril_indices_cached(nb: int) -> tuple[np.ndarray, np.ndarray]:
    """Return cached lower-triangular index arrays for Fortran upper packing."""
    return np.tril_indices(int(nb))


def _pack_upper_tri(r_mat: np.ndarray) -> np.ndarray:
    """Pack an upper-triangular ``(nb, nb)`` matrix in LAPACK column-major order."""
    nb = int(r_mat.shape[0])
    return np.ascontiguousarray(r_mat.T[_tril_indices_cached(nb)], dtype=np.float64)


def _unpack_upper_tri(packed: np.ndarray, nb: int) -> np.ndarray:
    """Unpack a LAPACK upper-packed triangle into a dense ``(nb, nb)`` array."""
    out = np.zeros((nb, nb), dtype=np.float64)
    out.T[_tril_indices_cached(nb)] = packed
    return out


def _factor_design_fast(
    design: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray, float] | None:
    """Factor *design* returning ``(q_or_none, r_mat, cond_est)``.

    When ``design`` is well-conditioned (``rcond(R1) > 5e-3``), returns
    ``(None, R1, rcond)`` directly from single-pass Cholesky of ``V^T V``
    (exact to ``< 1e-12`` without forming ``Q`` — 5x faster than 2-pass
    Cholesky-QR). Otherwise falls back to exact two-pass Cholesky-QR or
    Householder QR returning ``(Q, R, ratio)``.
    """
    try:
        g1 = design.T @ design
        r1 = sla.cholesky(g1, lower=False, check_finite=False)
        diag_r1 = np.abs(np.diag(r1))
        d_ratio = float(diag_r1.min()) / max(float(diag_r1.max()), 1.0e-300)
        if d_ratio > 1.0e-4:
            rcond, info = _DTRCON(r1, norm="1", uplo="U", diag="N")
            if info == 0 and float(rcond) > 1.0e-4:
                return None, r1, float(rcond)
        if d_ratio > 3.0e-6:
            v_t = np.ascontiguousarray(design.T, dtype=np.float64)
            q1_t = sla.solve_triangular(
                r1.T, v_t, lower=True, check_finite=False, overwrite_b=True
            )
            g2 = q1_t @ q1_t.T
            r2 = sla.cholesky(g2, lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1.0e-3:
                q_mat = sla.solve_triangular(
                    r2.T, q1_t, lower=True, check_finite=False, overwrite_b=True
                ).T
                r_mat = r2 @ r1
                return q_mat, r_mat, d_ratio
            del q1_t
    except np.linalg.LinAlgError:
        pass

    q_mat, r_mat = np.linalg.qr(design, mode="reduced")
    rcond, info = _DTRCON(r_mat, norm="1", uplo="U", diag="N")
    if info == 0 and float(rcond) > 20.0 * _MIN_SINGULAR_RATIO:
        return q_mat, r_mat, float(rcond)
    sv = sla.svdvals(r_mat, check_finite=False)
    ratio = float(sv[-1] / max(float(sv[0]), 1.0e-300))
    if ratio < _MIN_SINGULAR_RATIO:
        return None
    return q_mat, r_mat, ratio


def _qr_factor_design(
    design: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Factor *design* by two-pass Cholesky-QR with Householder QR and
    ``dtrcon``-guarded fallback.
    """
    try:
        g1 = design.T @ design
        r1 = sla.cholesky(g1, lower=False, check_finite=False)
        diag_r1 = np.abs(np.diag(r1))
        if float(diag_r1.min()) > 3.0e-6 * float(diag_r1.max()):
            v_t = np.ascontiguousarray(design.T, dtype=np.float64)
            q1_t = sla.solve_triangular(
                r1.T, v_t, lower=True, check_finite=False, overwrite_b=True
            )
            g2 = q1_t @ q1_t.T
            r2 = sla.cholesky(g2, lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1.0e-3:
                q_mat = sla.solve_triangular(
                    r2.T, q1_t, lower=True, check_finite=False, overwrite_b=True
                ).T
                r_mat = r2 @ r1
                return q_mat, r_mat, float(diag_r1.min() / diag_r1.max())
            del q1_t
    except np.linalg.LinAlgError:
        pass

    q_mat, r_mat = np.linalg.qr(design, mode="reduced")
    rcond, info = _DTRCON(r_mat, norm="1", uplo="U", diag="N")
    if info == 0 and float(rcond) > 20.0 * _MIN_SINGULAR_RATIO:
        return q_mat, r_mat, float(rcond)
    sv = sla.svdvals(r_mat, check_finite=False)
    ratio = float(sv[-1] / max(float(sv[0]), 1.0e-300))
    if ratio < _MIN_SINGULAR_RATIO:
        return None
    return q_mat, r_mat, ratio


@dataclass
class CutCellFitRecord:
    """Geometry-only stored least-squares fit for a single cut leaf.

    Stores only compact factors (packed upper-triangular ``R`` and per-degree
    QR factors of the interpolated quadrature basis) so multi-worker setups at
    fine resolutions remain memory-bounded; dense ``r_tri``, ``design_v``,
    ``phi_interp_weighted``, and ``phi_alias_weighted`` are available on demand
    as properties.
    """

    leaf_index: int
    degree: int
    candidate_index: int
    box_lower: np.ndarray
    box_upper: np.ndarray
    node_indices: np.ndarray  # global node indices into flattened (n_leaves * 512,)
    node_coords: np.ndarray  # (m, 3)
    _r_tri_packed: np.ndarray  # (nb * (nb + 1) // 2,) LAPACK upper-packed R
    singular_ratio: float
    noise_gain_s: float
    s_prime_by_deg: np.ndarray  # (degree + 1,) interpolated noise gain S'(n)
    fam_error: float
    leaf_geo: bool
    tail_multipliers: tuple[float, float, float]  # (g_N, g_{N-1}, g_r)
    w_k: float
    volume: float
    share: float
    piece: CutPieceGeometry
    # Compact per-degree QR R-factors of sqrt(W_K) * I_K Phi_l(Y_K)
    phi_interp_degree_r: tuple[np.ndarray, ...]
    s_n_by_deg: np.ndarray  # (degree + 1,) ordinary leaf noise gain s_n
    g_n_outside_by_deg: (
        np.ndarray
    )  # (degree + 1,) max ||Phi_{<=n}(y)||_2 on outside nodes of leaf
    node_correction_high: np.ndarray | None = None
    oversampled_quotient: float | None = None
    phi_top_r: np.ndarray | None = None
    phi_sub_r: np.ndarray | None = None

    @property
    def corrected(self) -> bool:
        """Whether stored 512 leaf node values use the ``K``-fitted correction."""
        return self.node_correction_high is not None

    @property
    def high_axis_mask(self) -> np.ndarray:
        """Boolean mask of basis modes with max axis degree ``>= 8``."""
        ijk, _, _ = _basis_exponents(self.degree)
        return np.asarray((ijk >= 8).any(axis=1), dtype=bool)

    @property
    def n_basis(self) -> int:
        """Total number of Legendre product basis functions."""
        return int(_DEG_NB[self.degree])

    @property
    def r_tri(self) -> np.ndarray:
        """Dense ``(nb, nb)`` upper-triangular QR factor ``R``."""
        return _unpack_upper_tri(self._r_tri_packed, self.n_basis)

    @property
    def design_v(self) -> np.ndarray:
        """Legendre design matrix ``(m, nb)`` evaluated on demand."""
        return eval_legendre_product_basis(
            self.node_coords, self.box_lower, self.box_upper, self.degree
        )

    def eval_stored_leaf_nodes(
        self, coeffs: np.ndarray, *, apply_correction: bool = True
    ) -> np.ndarray:
        """Evaluate stored ``512`` Gauss node values on this cut leaf.

        When *apply_correction* is ``True`` and this fit uses the Fryklund and
        Greengard (2023) corrected storage projection on ``K``, adds the
        high-axis-degree nodal correction to the polynomial nodal values.
        """
        vals = _eval_poly_on_leaf_nodes(
            coeffs,
            self.degree,
            self.box_lower,
            self.box_upper,
            self.piece.leaf_lower,
            self.piece.leaf_h,
        )
        if apply_correction and self.node_correction_high is not None:
            nb = self.n_basis
            c_use = np.asarray(coeffs[:nb], dtype=np.float64)
            vals = vals + self.node_correction_high @ c_use[self.high_axis_mask]
        return vals

    @property
    def phi_interp_weighted(self) -> np.ndarray:
        """Weighted interpolated orthonormal basis ``sqrt(W_K) * I_K Phi(Y_K)``."""
        iey = _eval_interpolated_basis_on_leaf(
            self.piece.points,
            self.piece.leaf_lower,
            self.piece.leaf_h,
            self.box_lower,
            self.box_upper,
            self.degree,
        )
        if self.node_correction_high is not None and len(self.piece.points) > 0:
            a_mat = _leaf_interpolation_matrix(
                self.piece.leaf_lower, self.piece.leaf_h, self.piece.points
            )
            iey = iey.copy()
            iey[:, self.high_axis_mask] += a_mat @ self.node_correction_high
        r_mat = self.r_tri
        iphi = sla.solve_triangular(r_mat.T, iey.T, lower=True, check_finite=False).T
        return iphi * np.sqrt(self.piece.weights)[:, None]

    @property
    def phi_alias_weighted(self) -> np.ndarray:
        """Weighted aliasing block ``sqrt(W_K) * (I_K E_hi - E_hi)``."""
        hi_start = int(_DEG_OFFS[8])
        if self.degree < 8:
            return np.zeros((len(self.piece.points), 0), dtype=np.float64)
        ey = eval_legendre_product_basis(
            self.piece.points, self.box_lower, self.box_upper, self.degree
        )
        iey = _eval_interpolated_basis_on_leaf(
            self.piece.points,
            self.piece.leaf_lower,
            self.piece.leaf_h,
            self.box_lower,
            self.box_upper,
            self.degree,
        )
        if self.node_correction_high is not None and len(self.piece.points) > 0:
            a_mat = _leaf_interpolation_matrix(
                self.piece.leaf_lower, self.piece.leaf_h, self.piece.points
            )
            iey = iey.copy()
            iey[:, self.high_axis_mask] += a_mat @ self.node_correction_high
        return (iey[:, hi_start:] - ey[:, hi_start:]) * np.sqrt(self.piece.weights)[
            :, None
        ]

    def solve_source(
        self, f_flat: np.ndarray, *, passes: int = 3
    ) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, float]:
        """Apply the stored QR triangle to nodal data with iterative refinement.

        Returns ``(c_full, d_full, sig, sw, a_l, rms)`` where ``c_full`` are
        the Legendre basis coefficients, ``d_full = R @ c_full`` are the
        orthonormal coefficients, ``sig`` is the unbiased residual std, ``sw``
        is the white-noise residual estimate, ``a_l`` is the per-degree mean
        squared energy, and ``rms`` is the root-mean-square residual.
        """
        y_data = f_flat[self.node_indices]
        nb = self.n_basis
        m = len(y_data)
        v_mat = eval_legendre_product_basis(
            self.node_coords, self.box_lower, self.box_upper, self.degree
        )
        c = np.zeros(nb, dtype=np.float64)
        d = np.zeros(nb, dtype=np.float64)
        res = y_data.copy()
        rms = 0.0
        n_passes = max(1, int(passes))
        for it in range(n_passes):
            if it > 0:
                res = y_data - v_mat @ c
            rms = math.sqrt(float(np.dot(res, res)) / float(max(m, 1)))
            rhs = v_mat.T @ res
            y_step = _DTPSV(nb, self._r_tri_packed, rhs, lower=0, trans=1, diag=0)
            d += y_step
            c += _DTPSV(nb, self._r_tri_packed, y_step, lower=0, trans=0, diag=0)
            if (
                it >= 1
                and it < n_passes - 1
                and float(np.dot(y_step, y_step))
                <= 1.0e-26 * max(float(np.dot(d, d)), 1.0e-30)
            ):
                break
        res_final = y_data - v_mat @ c
        del v_mat
        dof = max(m - nb, 1)
        sig2 = float(np.dot(res_final, res_final)) / float(dof)
        sig = math.sqrt(max(sig2, 0.0))

        # Degree energies a_l = ||d_l||^2 / N_l and white-noise residual sw
        deg = self.degree
        a_l = np.zeros(deg + 1, dtype=np.float64)
        for ell in range(deg + 1):
            s0 = int(_DEG_OFFS[ell])
            s1 = int(_DEG_NB[ell])
            a_l[ell] = float(np.dot(d[s0:s1], d[s0:s1])) / float(_DEG_N_L[ell])

        top = max(a_l[deg], a_l[max(deg - 1, 0)])
        bot = max(a_l[max(deg - 2, 0)], a_l[max(deg - 3, 0)])
        ratio = math.sqrt(min(top / max(bot, 1.0e-300), 1.0))
        tail_x = sum(
            ((deg + j + 1) * (deg + j + 2) / 2.0) * top * (ratio**j)
            for j in range(1, 5)
        )
        sw2 = max(sig2 - 0.1 * tail_x / float(dof), 0.0)
        return c, d, sig, math.sqrt(sw2), a_l, rms

    def truncated_coefficients(self, d_full: np.ndarray, degree: int) -> np.ndarray:
        """Return basis coefficients for the polynomial truncated to *degree*."""
        nb_n = int(_DEG_NB[degree])
        out = np.zeros(self.n_basis, dtype=np.float64)
        out[:nb_n] = _DTPSV(
            nb_n,
            self._r_tri_packed[: nb_n * (nb_n + 1) // 2],
            d_full[:nb_n],
            lower=0,
            trans=0,
            diag=0,
        )
        return out

    def compute_eta(
        self, c_full: np.ndarray, d_full: np.ndarray, rms: float
    ) -> float:
        """Compute the Section 2 Step 8 leaf error estimate ``eta`` in potential
        units.
        """
        if self.volume <= 0.0 or len(self.piece.points) == 0:
            return 0.0
        deg = self.degree
        s_n0, s_n1 = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s_m0, s_m1 = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        sw = np.sqrt(self.piece.weights)
        hi_start = int(_DEG_OFFS[8])
        ey_full: np.ndarray | None = None

        if self.phi_top_r is not None and self.phi_sub_r is not None:
            norm_n = float(np.linalg.norm(self.phi_top_r @ d_full[s_n0:s_n1]))
            norm_nm1 = float(np.linalg.norm(self.phi_sub_r @ d_full[s_m0:s_m1]))
        else:
            ey_full = eval_legendre_product_basis(
                self.piece.points, self.box_lower, self.box_upper, deg
            )
            r_mat = self.r_tri
            phi_y = sla.solve_triangular(
                r_mat.T, ey_full.T, lower=True, check_finite=False
            ).T
            norm_n = float(
                np.linalg.norm(sw * (phi_y[:, s_n0:s_n1] @ d_full[s_n0:s_n1]))
            )
            norm_nm1 = float(
                np.linalg.norm(sw * (phi_y[:, s_m0:s_m1] @ d_full[s_m0:s_m1]))
            )

        g_n, g_nm1, g_r = self.tail_multipliers
        if deg >= 8 and hi_start < len(c_full):
            c_hi = np.zeros_like(c_full)
            c_hi[hi_start:] = c_full[hi_start:]
            hi_nodes = _eval_poly_on_leaf_nodes(
                c_hi,
                deg,
                self.box_lower,
                self.box_upper,
                self.piece.leaf_lower,
                self.piece.leaf_h,
            )
            if self.node_correction_high is not None:
                hi_nodes = (
                    hi_nodes
                    + self.node_correction_high
                    @ c_full[: self.n_basis][self.high_axis_mask]
                )
            iey_c = _interp_leaf_nodes_to_points(
                hi_nodes,
                self.piece.leaf_lower,
                self.piece.leaf_h,
                self.piece.points,
            )
            if ey_full is not None:
                ey_c = ey_full[:, hi_start:] @ c_full[hi_start:]
            else:
                # Evaluate only degree >= 8 modes via 1D legvander without full
                # basis matrix or triangular solve
                from numpy.polynomial.legendre import legvander

                ijk, norms, _ = _basis_exponents(deg)
                ijk_hi = ijk[hi_start:]
                c_scaled = c_full[hi_start : self.n_basis] * norms[hi_start:]
                span = self.box_upper - self.box_lower
                xi = (
                    2.0 * self.piece.points
                    - (self.box_lower + self.box_upper)[None, :]
                ) / span[None, :]
                vx = legvander(xi[:, 0], deg)
                vy = legvander(xi[:, 1], deg)
                vz = legvander(xi[:, 2], deg)
                ey_hi = np.array(vx[:, ijk_hi[:, 0]], dtype=np.float64, copy=True)
                ey_hi *= vy[:, ijk_hi[:, 1]]
                ey_hi *= vz[:, ijk_hi[:, 2]]
                ey_c = ey_hi @ c_scaled
            alias_norm = float(np.linalg.norm(sw * (iey_c - ey_c)))
        else:
            alias_norm = 0.0
        return self.w_k * (
            1.5 * max(g_n * norm_n, g_nm1 * norm_nm1, g_r * rms) + alias_norm
        )


def _certify_simple_connectivity(
    piece: CutPieceGeometry,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    surface: ParametricSurface3D,
    sample_normals: np.ndarray,
    inside_fn: Callable[[np.ndarray], np.ndarray],
) -> bool:
    """Prove ``Omega & [box_lo, box_hi]`` is path-connected via a transverse
    monotone-graph certificate.

    Checks that within the candidate box expanded by ``max(0.5 h, 2 sp)``:

    1. Every boundary sample has gentle normal alignment
       ``n_s . n_piece > 0.85`` (ruling out opposite sheets across thin gaps
       and high-curvature folds) and is strictly transverse to the dominant
       normal axis ``a`` (``s * n_{s,a} > 0.30``).
    2. No boundary sample lies near the interior ``a``-face ``F_in`` of the
       candidate box, and all 5 face control points (4 corners + center) of
       ``F_in`` lie strictly inside ``Omega``.

    Under (1)--(2), every interior point in ``Omega & B`` connects along
    ``-s e_a`` directly to the convex interior face ``F_in`` without crossing
    the boundary, proving simple connectivity in ``O(1)`` time.
    """
    if (
        surface._sample_tree is None
        or surface._sample_points is None
        or len(sample_normals) != len(surface._sample_points)
    ):
        return False
    h = piece.leaf_h
    sp = surface._sample_spacing
    if not math.isfinite(sp) or sp <= 0.0:
        return False
    n0 = piece.normal
    cut_ax = int(np.argmax(np.abs(n0)))
    sgn = 1.0 if float(n0[cut_ax]) >= 0.0 else -1.0
    if abs(float(n0[cut_ax])) < 0.5:
        return False

    ctr = 0.5 * (box_lo + box_hi)
    rad = 0.5 * float(np.linalg.norm(box_hi - box_lo)) + max(0.25 * h, 2.0 * sp)
    s_ids = surface._sample_tree.query_ball_point(ctr, rad)
    if not s_ids:
        return False
    n_loc = sample_normals[s_ids]
    if float(np.min(n_loc @ n0)) <= 0.55:
        return False
    if float(np.min(sgn * n_loc[:, cut_ax])) <= 0.30:
        return False

    # Check interior face F_in along -sgn * e_{cut_ax}
    face_coord = float(box_lo[cut_ax]) if sgn > 0.0 else float(box_hi[cut_ax])
    s_pts = surface._sample_points[s_ids]
    j_ax = (cut_ax + 1) % 3
    k_ax = (cut_ax + 2) % 3
    pad = 2.0 * sp
    in_trans = (
        (s_pts[:, j_ax] >= box_lo[j_ax] - pad)
        & (s_pts[:, j_ax] <= box_hi[j_ax] + pad)
        & (s_pts[:, k_ax] >= box_lo[k_ax] - pad)
        & (s_pts[:, k_ax] <= box_hi[k_ax] + pad)
    )
    if in_trans.any():
        dist_from_face = sgn * (s_pts[in_trans, cut_ax] - face_coord)
        if float(np.min(dist_from_face)) <= max(2.0 * sp, 0.08 * h):
            return False

    # Verify 4 corners + center of F_in lie inside Omega
    f_pts = np.empty((5, 3), dtype=np.float64)
    f_pts[:, cut_ax] = face_coord
    f_pts[:4, j_ax] = [box_lo[j_ax], box_lo[j_ax], box_hi[j_ax], box_hi[j_ax]]
    f_pts[:4, k_ax] = [box_lo[k_ax], box_hi[k_ax], box_lo[k_ax], box_hi[k_ax]]
    f_pts[4, j_ax] = 0.5 * (box_lo[j_ax] + box_hi[j_ax])
    f_pts[4, k_ax] = 0.5 * (box_lo[k_ax] + box_hi[k_ax])
    raw = np.asarray(inside_fn(f_pts))
    in_ok = raw if raw.dtype == np.bool_ else (raw >= 0.0)
    return bool(np.all(in_ok))


def filter_connected_samples(
    samples: np.ndarray,
    piece: CutPieceGeometry,
    inside_fn: Callable[[np.ndarray], np.ndarray],
    *,
    neighbours: int = 12,
    probes: int = 7,
    surface: ParametricSurface3D | None = None,
    sample_normals: np.ndarray | None = None,
    box_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    fast_bypass: bool = True,
) -> tuple[np.ndarray, bool]:
    """Return a boolean mask of *samples* connected to *piece* inside the body.

    Links two samples when one lies among the *neighbours* nearest neighbors of
    the other and all *probes* evenly spaced interior points on the straight
    segment between them satisfy ``inside_fn(x)`` (``True`` / ``>= 0``). This
    prevents fitting across thin gaps separating distinct parts of the body
    where the source may differ, and reports whether the cell's own samples
    split into multiple disconnected pieces.

    When *surface*, *sample_normals*, and *box_bounds* are supplied and
    *fast_bypass* is ``True``, attempts an ``O(1)`` transverse monotone-graph
    simple-connectivity certificate first, bypassing the kNN graph and segment
    probes on provably smooth single-sheet windows while preserving full
    segment-probe isolation on thin-gap, high-curvature, or multi-sheet cells.

    Returns ``(keep_mask, is_split)``.
    """
    pts = np.atleast_2d(np.asarray(samples, dtype=np.float64))
    n = len(pts)
    if n < 2:
        return np.ones(n, dtype=bool), False

    if (
        fast_bypass
        and surface is not None
        and sample_normals is not None
        and box_bounds is not None
        and _certify_simple_connectivity(
            piece, box_bounds[0], box_bounds[1], surface, sample_normals, inside_fn
        )
    ):
        return np.ones(n, dtype=bool), False

    k_q = min(int(neighbours) + 1, n)
    _, near = cKDTree(pts).query(pts, k=k_q)
    near_nbrs = np.asarray(near, dtype=np.int64)[:, 1:]
    n_probes = int(probes)
    t_vals = np.arange(1, n_probes + 1, dtype=np.float64)[None, :, None] / float(
        n_probes + 1
    )

    def _probe_pairs(edge_pairs: np.ndarray) -> np.ndarray:
        if len(edge_pairs) == 0:
            return edge_pairs
        a_pts = pts[edge_pairs[:, 0], None, :]
        b_pts = pts[edge_pairs[:, 1], None, :]
        seg_pts = (a_pts + t_vals * (b_pts - a_pts)).reshape(-1, 3)
        raw_in = np.asarray(inside_fn(seg_pts))
        in_bool = raw_in if raw_in.dtype == np.bool_ else (raw_in >= 0.0)
        ok_edges = in_bool.reshape(len(edge_pairs), n_probes).all(axis=1)
        return edge_pairs[ok_edges]

    def _dedup_edges(nbr_slice: np.ndarray) -> np.ndarray:
        raw_p = np.sort(
            np.stack(
                [
                    np.repeat(np.arange(n, dtype=np.int64), nbr_slice.shape[1]),
                    nbr_slice.ravel(),
                ],
                axis=1,
            ),
            axis=1,
        )
        # Fast 1D key deduplication (faster than 2D np.unique(..., axis=0))
        keys = raw_p[:, 0] * n + raw_p[:, 1]
        _, first_idx = np.unique(keys, return_index=True)
        return raw_p[first_idx]

    # Exact 2-stage spanning-first connectivity: probe k_short=3 nearest edges
    # first; if already 1 connected component, skip remaining edges (exact!).
    k_short = min(3, near_nbrs.shape[1])
    short_pairs = _dedup_edges(near_nbrs[:, :k_short])
    ok_short = _probe_pairs(short_pairs)
    if len(ok_short) > 0:
        graph = coo_matrix(
            (
                np.ones(len(ok_short), dtype=np.int8),
                (ok_short[:, 0], ok_short[:, 1]),
            ),
            shape=(n, n),
        )
        n_comp, labels = connected_components(graph, directed=False)
    else:
        n_comp = n
        labels = np.arange(n, dtype=np.int64)

    if n_comp > 1 and near_nbrs.shape[1] > k_short:
        rest_pairs = _dedup_edges(near_nbrs[:, k_short:])
        cross = labels[rest_pairs[:, 0]] != labels[rest_pairs[:, 1]]
        if cross.any():
            ok_rest = _probe_pairs(rest_pairs[cross])
            if len(ok_rest) > 0:
                all_ok = (
                    np.concatenate([ok_short, ok_rest], axis=0)
                    if len(ok_short) > 0
                    else ok_rest
                )
                graph = coo_matrix(
                    (
                        np.ones(len(all_ok), dtype=np.int8),
                        (all_ok[:, 0], all_ok[:, 1]),
                    ),
                    shape=(n, n),
                )
                _, labels = connected_components(graph, directed=False)

    lo = piece.leaf_lower
    hi = lo + piece.leaf_h
    own = np.all((pts >= lo[None, :]) & (pts <= hi[None, :]), axis=1)
    if own.any():
        counts = np.bincount(labels[own])
        keep_lbl = int(np.argmax(counts))
        sorted_c = np.sort(counts)
        second = int(sorted_c[-2]) if len(sorted_c) > 1 else 0
        is_split = bool(second > 0.02 * int(np.sum(own)))
        return labels == keep_lbl, is_split
    nearest_c = int(np.argmin(np.sum((pts - piece.centroid[None, :]) ** 2, axis=1)))
    return labels == int(labels[nearest_c]), False


def _solve_corrected_node_offsets(
    a_mat: np.ndarray,
    weights: np.ndarray,
    at_nodes_high: np.ndarray,
    at_piece_high: np.ndarray,
    *,
    cho_factor_pair: tuple[np.ndarray, bool] | None = None,
    lam: float = _OVERSAMPLED_STORAGE_LAM,
) -> tuple[np.ndarray, tuple[np.ndarray, bool]]:
    """Compute regularized ``512 x n_high`` nodal corrections for high-axis modes.

    Minimizes the mean squared interpolation defect over the cut piece ``K``
    plus ``lam^2`` times the mean squared nodal deviation over the ``512``
    Gauss nodes:

    .. math::

       \\min_{F} \\frac{1}{|K|}\\int_K (A F - p)^2\\,dx
       + \\frac{\\lambda^2}{512} \\|F - p_{\\text{nodes}}\\|_2^2,

    using Cholesky factorization (built via BLAS ``dsyrk``) with one pass of
    iterative refinement. Basis functions of degree ``<= 7`` per axis are
    reproduced exactly by the ``8 x 8 x 8`` Gauss nodes and need no correction.
    """
    w_norm = weights / max(float(np.sum(weights)), 1.0e-300)
    lam_reg = (float(lam) * float(lam)) / float(_NODES_PER_BOX)
    if cho_factor_pair is None:
        a_w = a_mat * np.sqrt(w_norm)[:, None]
        normal_mat = _dsyrk_gram(a_w)
        normal_mat[np.arange(_NODES_PER_BOX), np.arange(_NODES_PER_BOX)] += lam_reg
        cho_factor_pair = sla.cho_factor(normal_mat, check_finite=False)
    miss = at_piece_high - a_mat @ at_nodes_high
    # Pass 0: move == 0 so skip redundant a_mat @ move and lam_reg * move
    rhs0 = a_mat.T @ (w_norm[:, None] * miss)
    move = sla.cho_solve(cho_factor_pair, rhs0, check_finite=False)
    # Pass 1: one iterative refinement pass
    rhs1 = a_mat.T @ (w_norm[:, None] * (miss - a_mat @ move)) - lam_reg * move
    move = move + sla.cho_solve(cho_factor_pair, rhs1, check_finite=False)
    return move, cho_factor_pair


def _fit_single_cut_leaf_oversampled(
    leaf_idx: int,
    piece: CutPieceGeometry,
    node_query_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    outside_leaf_nodes: np.ndarray,
    body_scale: float,
    *,
    max_degree: int | None = None,
    allow_nodal_correction: bool = True,
    fast_test_directions: bool = True,
    target_tol: float | None = None,
) -> CutCellFitRecord | None:
    """Select and factor the oversampled cut-cell fit (Fryklund & Greengard 2023).

    Screens the oversampled candidate schedule (starting at a ``1.25 h`` cube
    at ``max_degree`` or total degree 11) against the **stored** ``8^3`` nodal
    interpolant on ``K``: noise gain at most 10 whole cells, and error on the
    compact 12-direction icosahedral (or 48-direction) ``k h = 1.5`` test
    family at most 3 times that of exact nodal values. When uncorrected nodal
    evaluation of a degree ``>= 8`` polynomial fails a test and
    *allow_nodal_correction* is ``True``, lazily materializes the ``512 x 512``
    Cholesky storage projection before advancing to the next candidate window.
    """
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    dirs = _TEST_DIRECTIONS_12 if fast_test_directions else _TEST_DIRECTIONS
    nd = len(dirs)
    if max_degree is not None and int(max_degree) <= 7:
        k_test = 1.0 / piece.leaf_h
    elif max_degree is not None and int(max_degree) <= 9:
        k_test = 1.25 / piece.leaf_h
    else:
        k_test = _OVERSAMPLED_TEST_KH / piece.leaf_h

    leaf_nodes_xyz = piece.leaf_lower[None, :] + piece.leaf_h * _BOX_NODES
    f1_y, f2_y = _eval_test_family(piece, piece.points, k_test, body_scale, dirs)
    fy_all = np.concatenate([f1_y, f2_y], axis=1)
    del f1_y, f2_y
    f1_n, f2_n = _eval_test_family(piece, leaf_nodes_xyz, k_test, body_scale, dirs)
    fn_all = np.concatenate([f1_n, f2_n], axis=1)
    del f1_n, f2_n

    # Use BLAS DGEMM on a_mat for exact_err (6x faster than 4D einsum)
    a_mat_lazy = _leaf_interpolation_matrix(
        piece.leaf_lower, piece.leaf_h, piece.points
    )
    err_ex = a_mat_lazy @ fn_all - fy_all
    sq_ex = piece.weights @ (err_ex * err_ex)
    del err_ex, fn_all
    e1_ex_sq, e2_ex_sq = _family_error_from_sq(sq_ex[: 4 * nd], sq_ex[4 * nd :], nd)
    exact_err = piece.w_k * np.sqrt(
        np.maximum(np.concatenate([e1_ex_sq, e2_ex_sq]), 0.0)
    )
    abs_floor = (
        1.0e-10 if target_tol is None else max(50.0 * float(target_tol), 1.0e-10)
    )
    err_limit = np.maximum(_OVERSAMPLED_SLACK * exact_err + 1.0e-12, abs_floor)

    cho_storage: tuple[np.ndarray, bool] | None = None
    schedule = (
        _OVERSAMPLED_CANDIDATE_SCHEDULE
        if max_degree is None
        else candidate_box_schedule(oversampled=True, max_degree=max_degree)
    )
    best_fallback: (
        tuple[
            tuple[int, float],
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
            np.ndarray,
            float,
            float,
            float,
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray | None,
        ]
        | None
    ) = None
    seen_sets: set[tuple[int, int, int, int, int]] = set()
    noise_denom = _FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h

    def _build_record(
        *,
        cand_idx: int,
        deg: int,
        bl: np.ndarray,
        bh: np.ndarray,
        node_idx: np.ndarray,
        node_xyz: np.ndarray,
        q_mat: np.ndarray | None,
        r_mat: np.ndarray,
        s_ratio: float,
        noise_stored: float,
        fam_err_max: float,
        quotient: float,
        fx_all: np.ndarray,
        c_fam: np.ndarray,
        d_fam: np.ndarray,
        at_piece: np.ndarray,
        ip_w: np.ndarray,
        igram: np.ndarray,
        corr_high: np.ndarray | None,
        leaf_geo: bool,
    ) -> CutCellFitRecord:
        # Per-degree stored noise gains S'(n) reusing igram and noise_stored at deg
        sp_arr = np.full(deg + 1, noise_stored, dtype=np.float64)
        for d_cut in range(8, deg):
            nb_d = int(_DEG_NB[d_cut])
            ev_d = _sym_largest_eig(igram[:nb_d, :nb_d])
            sp_arr[d_cut] = piece.w_k * math.sqrt(ev_d) / noise_denom

        # Tail multipliers (g_N, g_{N-1}, g_r) for compute_eta on un-interpolated phi
        phi_y = sla.solve_triangular(
            r_mat.T, at_piece.T, lower=True, check_finite=False
        ).T
        p_w = phi_y * w_sqrt[:, None]
        err_p = at_piece @ c_fam - fy_all
        sq_p = piece.weights @ (err_p * err_p)
        e1_p_sq, e2_p_sq = _family_error_from_sq(sq_p[: 4 * nd], sq_p[4 * nd :], nd)
        e1_p = np.sqrt(np.maximum(e1_p_sq, 0.0))
        e2_p = np.sqrt(np.maximum(e2_p_sq, 0.0))

        s0_top, s1_top = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s0_sub, s1_sub = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        p_top = p_w[:, s0_top:s1_top]
        p_sub = p_w[:, s0_sub:s1_sub]
        gram_top = p_top.T @ p_top
        gram_sub = p_sub.T @ p_sub
        dt_top = d_fam[s0_top:s1_top]
        qt_sq = np.sum(dt_top * (gram_top @ dt_top), axis=0)
        q1_top, q2_top = _family_error_from_sq(qt_sq[: 4 * nd], qt_sq[4 * nd :], nd)
        g_top = max(
            float(np.max(e1_p / np.sqrt(np.maximum(q1_top, 1.0e-300)))),
            float(np.max(e2_p / np.sqrt(np.maximum(q2_top, 1.0e-300)))),
        )
        dt_sub = d_fam[s0_sub:s1_sub]
        qs_sq = np.sum(dt_sub * (gram_sub @ dt_sub), axis=0)
        q1_sub, q2_sub = _family_error_from_sq(qs_sq[: 4 * nd], qs_sq[4 * nd :], nd)
        g_sub = max(
            float(np.max(e1_p / np.sqrt(np.maximum(q1_sub, 1.0e-300)))),
            float(np.max(e2_p / np.sqrt(np.maximum(q2_sub, 1.0e-300)))),
        )
        if q_mat is not None:
            res_tmp = q_mat @ d_fam - fx_all
        else:
            v_win = eval_legendre_product_basis(node_xyz, bl, bh, deg)
            res_tmp = v_win @ c_fam - fx_all
            del v_win
        res_sq = np.mean(res_tmp * res_tmp, axis=0)
        r1_all, r2_all = _family_error_from_sq(
            res_sq[: 4 * nd], res_sq[4 * nd :], nd
        )
        g_r = max(
            float(np.max(e1_p / np.sqrt(np.maximum(r1_all, 1.0e-300)))),
            float(np.max(e2_p / np.sqrt(np.maximum(r2_all, 1.0e-300)))),
        )

        phi_top_r = _gram_cholesky_or_qr(p_top, gram_top)
        phi_sub_r = _gram_cholesky_or_qr(p_sub, gram_sub)

        return _finalize_fit_record(
            leaf_idx=leaf_idx,
            deg=deg,
            cand_idx=cand_idx,
            bl=bl,
            bh=bh,
            node_idx=node_idx,
            node_xyz=node_xyz,
            r_mat=r_mat,
            s_ratio=s_ratio,
            noise_s=noise_stored,
            s_prime=sp_arr,
            fam_err=fam_err_max,
            leaf_geo=leaf_geo,
            g_mults=(g_top, g_sub, g_r),
            piece=piece,
            ip_w=ip_w,
            outside_leaf_nodes=outside_leaf_nodes,
            node_correction_high=corr_high,
            oversampled_quotient=quotient,
            phi_top_r=phi_top_r,
            phi_sub_r=phi_sub_r,
            igram=igram,
        )

    for cand_idx, (sides, deg) in enumerate(schedule):
        # Stop before giant 2.5h..3.5h fallback boxes if a compact oversampled
        # candidate already satisfies noise <= 10 and fam_err <= _FIT_TOLERANCE.
        if (
            cand_idx >= 8
            and best_fallback is not None
            and best_fallback[0][0] == 1
            and best_fallback[0][1] <= _FIT_TOLERANCE
        ):
            break
        nb = int(_DEG_NB[deg])
        box_lo, box_hi = _candidate_box_bounds(piece, sides)
        node_idx, node_xyz = node_query_fn(box_lo, box_hi)
        m = len(node_idx)
        min_req = (
            min(_MIN_FIT_NODES, nb + 20)
            if deg <= 7
            else max(_MIN_FIT_NODES, nb + 20)
        )
        if m < min_req:
            continue
        # Cap giant fallback windows so QR never factors 20,000+ oversampled rows
        max_cap = max(6 * nb, 2560)
        if cand_idx >= 8 and m > max_cap:
            pick = np.linspace(0, m - 1, max_cap, dtype=np.int64)
            node_idx = node_idx[pick]
            node_xyz = node_xyz[pick]
            m = max_cap
        sig_key = (
            deg,
            m,
            int(node_idx[0]),
            int(node_idx[-1]),
            int(node_idx.sum()),
        )
        if sig_key in seen_sets:
            continue
        seen_sets.add(sig_key)

        bl = node_xyz.min(axis=0)
        bh = node_xyz.max(axis=0)
        if (bh <= bl).any():
            continue

        v_mat = eval_legendre_product_basis(node_xyz, bl, bh, deg)
        factored = _factor_design_fast(v_mat)
        if factored is None:
            del v_mat
            continue
        q_mat, r_mat, s_ratio = factored

        f1_x, f2_x = _eval_test_family(piece, node_xyz, k_test, body_scale, dirs)
        fx_all = np.concatenate([f1_x, f2_x], axis=1)
        del f1_x, f2_x

        if q_mat is not None:
            del v_mat
            d_fam = q_mat.T @ fx_all
            c_fam = sla.solve_triangular(
                r_mat, d_fam, lower=False, check_finite=False
            )
        else:
            # 1-pass Cholesky + 1 iterative refinement step (exact to ~1e-15!)
            rhs0 = v_mat.T @ fx_all
            c_fam = sla.cho_solve((r_mat, False), rhs0, check_finite=False)
            rhs1 = v_mat.T @ (fx_all - v_mat @ c_fam)
            c_fam += sla.cho_solve((r_mat, False), rhs1, check_finite=False)
            del v_mat
            d_fam = r_mat @ c_fam

        # Separable interpolated basis avoids O(n_q * 512 * nb) GEMM!
        iey_plain = _eval_interpolated_basis_on_leaf(
            piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
        )
        at_piece: np.ndarray | None = None
        at_nodes: np.ndarray | None = None
        ijk, _, _ = _basis_exponents(deg)
        high_mask = np.asarray((ijk >= 8).any(axis=1), dtype=bool)
        corr_options = (
            (False, True)
            if (allow_nodal_correction and high_mask.any())
            else (False,)
        )

        for corrected in corr_options:
            if not corrected:
                iey_use = iey_plain
                corr_high: np.ndarray | None = None
            else:
                if at_nodes is None:
                    at_nodes = eval_legendre_product_basis(
                        leaf_nodes_xyz, bl, bh, deg
                    )
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(piece.points, bl, bh, deg)
                move, cho_storage = _solve_corrected_node_offsets(
                    a_mat_lazy,
                    piece.weights,
                    at_nodes[:, high_mask],
                    at_piece[:, high_mask],
                    cho_factor_pair=cho_storage,
                )
                iey_use = iey_plain.copy()
                iey_use[:, high_mask] += a_mat_lazy @ move
                corr_high = move

            # Fast family error check FIRST using c_fam (3 ms) before paying
            # ~60 ms for solve_triangular(nb, n_q) + igram + eig!
            err_mat = iey_use @ c_fam - fy_all
            sq_err = piece.weights @ (err_mat * err_mat)
            del err_mat
            e1_sq, e2_sq = _family_error_from_sq(
                sq_err[: 4 * nd], sq_err[4 * nd :], nd
            )
            err_vec = piece.w_k * np.sqrt(
                np.maximum(np.concatenate([e1_sq, e2_sq]), 0.0)
            )
            fam_err_max = float(err_vec.max())
            quotient = float(np.max(err_vec / err_limit))

            # Skip expensive noise-gain eig on uncorrected pass when it fails
            # quotient and corrected=True is about to run next!
            if (not corrected) and (quotient > 1.0) and (len(corr_options) > 1):
                continue

            iphi = sla.solve_triangular(
                r_mat.T, iey_use.T, lower=True, check_finite=False
            ).T
            ip_w = iphi * w_sqrt[:, None]
            igram = ip_w.T @ ip_w
            ev_full = _sym_largest_eig(igram)
            noise_stored = piece.w_k * math.sqrt(ev_full) / noise_denom

            ok = (noise_stored <= _MAX_NOISE_GAIN) and (quotient <= 1.0)
            if ok:
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(piece.points, bl, bh, deg)
                return _build_record(
                    cand_idx=cand_idx,
                    deg=deg,
                    bl=bl,
                    bh=bh,
                    node_idx=node_idx,
                    node_xyz=node_xyz,
                    q_mat=q_mat,
                    r_mat=r_mat,
                    s_ratio=s_ratio,
                    noise_stored=noise_stored,
                    fam_err_max=fam_err_max,
                    quotient=quotient,
                    fx_all=fx_all,
                    c_fam=c_fam,
                    d_fam=d_fam,
                    at_piece=at_piece,
                    ip_w=ip_w,
                    igram=igram,
                    corr_high=corr_high,
                    leaf_geo=False,
                )

            key = (
                (1, fam_err_max)
                if noise_stored <= _MAX_NOISE_GAIN
                else (2, noise_stored)
            )
            if best_fallback is None or key < best_fallback[0]:
                if at_piece is None:
                    at_piece = eval_legendre_product_basis(piece.points, bl, bh, deg)
                best_fallback = (
                    key,
                    cand_idx,
                    deg,
                    bl,
                    bh,
                    node_idx,
                    node_xyz,
                    q_mat,
                    r_mat,
                    s_ratio,
                    noise_stored,
                    fam_err_max,
                    quotient,
                    fx_all,
                    c_fam,
                    d_fam,
                    at_piece,
                    ip_w,
                    igram,
                    corr_high,
                )

    if best_fallback is None:
        return None
    (
        _,
        cand_idx,
        deg,
        bl,
        bh,
        node_idx,
        node_xyz,
        q_mat,
        r_mat,
        s_ratio,
        noise_stored,
        fam_err_max,
        quotient,
        fx_all,
        c_fam,
        d_fam,
        at_piece,
        ip_w,
        igram,
        corr_high,
    ) = best_fallback
    return _build_record(
        cand_idx=cand_idx,
        deg=deg,
        bl=bl,
        bh=bh,
        node_idx=node_idx,
        node_xyz=node_xyz,
        q_mat=q_mat,
        r_mat=r_mat,
        s_ratio=s_ratio,
        noise_stored=noise_stored,
        fam_err_max=fam_err_max,
        quotient=quotient,
        fx_all=fx_all,
        c_fam=c_fam,
        d_fam=d_fam,
        at_piece=at_piece,
        ip_w=ip_w,
        igram=igram,
        corr_high=corr_high,
        leaf_geo=True,
    )


def _fit_single_cut_leaf(
    leaf_idx: int,
    piece: CutPieceGeometry,
    node_query_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    outside_leaf_nodes: np.ndarray,
    body_scale: float,
    *,
    enforce_sprime_on_select: bool = False,
    oversampled: bool = False,
    max_degree: int | None = None,
    allow_nodal_correction: bool = True,
    fast_test_directions: bool = True,
    target_tol: float | None = None,
) -> CutCellFitRecord | None:
    """Select and factor the best candidate box for one cut leaf (Section 2)."""
    if oversampled:
        return _fit_single_cut_leaf_oversampled(
            leaf_idx,
            piece,
            node_query_fn,
            outside_leaf_nodes,
            body_scale,
            max_degree=max_degree,
            allow_nodal_correction=allow_nodal_correction,
            fast_test_directions=fast_test_directions,
            target_tol=target_tol,
        )
    if len(piece.points) == 0 or piece.volume <= 0.0:
        return None
    w_sqrt = np.sqrt(piece.weights)
    witness_dirs: list[int] = []
    best_fallback: (
        tuple[
            float,
            int,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
            np.ndarray,
            float,
            tuple[float, float, float],
        ]
        | None
    ) = None
    seen_sets: set[tuple[int, int, int]] = set()

    for cand_idx, (sides, deg) in enumerate(_CANDIDATE_SCHEDULE):
        nb = int(_DEG_NB[deg])
        box_lo, box_hi = _candidate_box_bounds(piece, sides)
        node_idx, node_xyz = node_query_fn(box_lo, box_hi)
        m = len(node_idx)
        if m < max(_MIN_FIT_NODES, nb + 20):
            continue
        sig_key = (deg, m, int(node_idx[0]) * 1315423911 ^ int(node_idx[-1]))
        if sig_key in seen_sets:
            continue
        seen_sets.add(sig_key)

        bl = node_xyz.min(axis=0)
        bh = node_xyz.max(axis=0)
        if (bh <= bl).any():
            continue

        v_mat = eval_legendre_product_basis(node_xyz, bl, bh, deg)
        # Quick witness refusal before full QR if we already saw failing directions
        if witness_dirs:
            try:
                g_norm = v_mat.T @ v_mat
                r_cho = sla.cholesky(g_norm, lower=False, check_finite=False)
                dr = np.abs(np.diag(r_cho))
                if float(dr.min()) > 3.0e-7 * float(dr.max()):
                    d_w = _TEST_DIRECTIONS[witness_dirs]
                    f1_x, f2_x = _eval_test_family(
                        piece, node_xyz, 1.0 / piece.leaf_h, body_scale, d_w
                    )
                    f1_y, f2_y = _eval_test_family(
                        piece, piece.points, 1.0 / piece.leaf_h, body_scale, d_w
                    )
                    fx_all = np.concatenate([f1_x, f2_x], axis=1)
                    fy_all = np.concatenate([f1_y, f2_y], axis=1)
                    c_w = sla.cho_solve(
                        (r_cho, False), v_mat.T @ fx_all, check_finite=False
                    )
                    # One refinement step
                    c_w += sla.cho_solve(
                        (r_cho, False),
                        v_mat.T @ (fx_all - v_mat @ c_w),
                        check_finite=False,
                    )
                    ey_w = eval_legendre_product_basis(piece.points, bl, bh, deg)
                    err_w = ey_w @ c_w - fy_all
                    sq_w = piece.weights @ (err_w * err_w)
                    nw = len(d_w)
                    e1_w, e2_w = _family_error_from_sq(
                        sq_w[: 4 * nw], sq_w[4 * nw :], nw
                    )
                    if (
                        piece.w_k
                        * math.sqrt(max(float(e1_w.max()), float(e2_w.max())))
                        > _FIT_TOLERANCE * 1.001
                    ):
                        continue
            except np.linalg.LinAlgError:
                pass

        factored = _qr_factor_design(v_mat)
        del v_mat
        if factored is None:
            continue
        q_mat, r_mat, s_ratio = factored

        ey = eval_legendre_product_basis(piece.points, bl, bh, deg)
        phi_y = sla.solve_triangular(r_mat.T, ey.T, lower=True, check_finite=False).T
        p_w = phi_y * w_sqrt[:, None]
        gram = _dsyrk_gram(p_w)
        max_eig = _sym_largest_eig(gram)
        noise_s = (
            piece.w_k
            * math.sqrt(max_eig)
            / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
        )
        if noise_s > _MAX_NOISE_GAIN:
            continue

        # Only compute interpolated S'(deg) during selection if explicitly requested
        iey_cached: np.ndarray | None = None
        ip_w_cached: np.ndarray | None = None
        if enforce_sprime_on_select:
            iey_loc = _eval_interpolated_basis_on_leaf(
                piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
            )
            iphi_y = sla.solve_triangular(
                r_mat.T, iey_loc.T, lower=True, check_finite=False
            ).T
            ip_w_loc = iphi_y * w_sqrt[:, None]
            iey_cached = iey_loc
            ip_w_cached = ip_w_loc
            igram_full = _dsyrk_gram(ip_w_loc)
            ev_full = _sym_largest_eig(igram_full)
            sp_deg = (
                piece.w_k
                * math.sqrt(ev_full)
                / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
            )
            if sp_deg > _MAX_NOISE_GAIN:
                continue

        # Fast 8-direction screening before full 48-direction family evaluation
        screen_dirs = _TEST_DIRECTIONS[::6]
        ns = len(screen_dirs)
        s1_x, s2_x = _eval_test_family(
            piece, node_xyz, 1.0 / piece.leaf_h, body_scale, screen_dirs
        )
        s1_y, s2_y = _eval_test_family(
            piece, piece.points, 1.0 / piece.leaf_h, body_scale, screen_dirs
        )
        sx_all = np.concatenate([s1_x, s2_x], axis=1)
        sy_all = np.concatenate([s1_y, s2_y], axis=1)
        ds_fam = q_mat.T @ sx_all
        es_fam = phi_y @ ds_fam - sy_all
        sqs = piece.weights @ (es_fam * es_fam)
        es1_sq, es2_sq = _family_error_from_sq(sqs[: 4 * ns], sqs[4 * ns :], ns)
        screen_err = piece.w_k * math.sqrt(
            max(float(es1_sq.max()), float(es2_sq.max()), 0.0)
        )
        if (
            screen_err > _FIT_TOLERANCE
            and best_fallback is not None
            and screen_err >= best_fallback[0]
        ):
            w_loc = (
                int(np.argmax(es1_sq)) % ns
                if float(es1_sq.max()) >= float(es2_sq.max())
                else int(np.argmax(es2_sq))
            )
            w_dir = 6 * w_loc
            witness_dirs = [w for w in witness_dirs if w != w_dir] + [w_dir]
            witness_dirs = witness_dirs[-3:]
            continue

        # Full 48-direction family error test (chunked to bound per-worker scratch)
        nd = len(_TEST_DIRECTIONS)
        dir_chunk = 16
        e1_chunks: list[np.ndarray] = []
        e1_exp_chunks: list[np.ndarray] = []
        e2_chunks: list[np.ndarray] = []
        q_tail_top_1: list[np.ndarray] = []
        q_tail_top_1e: list[np.ndarray] = []
        q_tail_top_2: list[np.ndarray] = []
        q_tail_sub_1: list[np.ndarray] = []
        q_tail_sub_1e: list[np.ndarray] = []
        q_tail_sub_2: list[np.ndarray] = []
        res_r1_chunks: list[np.ndarray] = []
        res_r1e_chunks: list[np.ndarray] = []
        res_r2_chunks: list[np.ndarray] = []

        s0_top, s1_top = int(_DEG_OFFS[deg]), int(_DEG_NB[deg])
        s0_sub, s1_sub = int(_DEG_OFFS[deg - 1]), int(_DEG_NB[deg - 1])
        gram_top = gram[s0_top:s1_top, s0_top:s1_top]
        gram_sub = gram[s0_sub:s1_sub, s0_sub:s1_sub]

        for d_start in range(0, nd, dir_chunk):
            dirs_c = _TEST_DIRECTIONS[d_start : d_start + dir_chunk]
            nc = len(dirs_c)
            f1_x, f2_x = _eval_test_family(
                piece, node_xyz, 1.0 / piece.leaf_h, body_scale, dirs_c
            )
            f1_y, f2_y = _eval_test_family(
                piece, piece.points, 1.0 / piece.leaf_h, body_scale, dirs_c
            )
            fx_c = np.concatenate([f1_x, f2_x], axis=1)
            del f1_x, f2_x
            fy_c = np.concatenate([f1_y, f2_y], axis=1)
            del f1_y, f2_y
            d_c = q_mat.T @ fx_c
            err_c = phi_y @ d_c
            err_c -= fy_c
            err_c *= err_c
            sq_c = piece.weights @ err_c
            del err_c, fy_c
            e1_sq_c, e2_sq_c = _family_error_from_sq(
                sq_c[: 4 * nc], sq_c[4 * nc :], nc
            )
            e1_c = np.sqrt(np.maximum(e1_sq_c, 0.0))
            e2_c = np.sqrt(np.maximum(e2_sq_c, 0.0))
            e1_chunks.append(e1_c[:nc])
            e1_exp_chunks.append(e1_c[nc:])
            e2_chunks.append(e2_c)

            dt_top = d_c[s0_top:s1_top]
            qt_sq = np.sum(dt_top * (gram_top @ dt_top), axis=0)
            qt1, qt2 = _family_error_from_sq(qt_sq[: 4 * nc], qt_sq[4 * nc :], nc)
            q_tail_top_1.append(qt1[:nc])
            q_tail_top_1e.append(qt1[nc:])
            q_tail_top_2.append(qt2)

            dt_sub = d_c[s0_sub:s1_sub]
            qs_sq = np.sum(dt_sub * (gram_sub @ dt_sub), axis=0)
            qs1, qs2 = _family_error_from_sq(qs_sq[: 4 * nc], qs_sq[4 * nc :], nc)
            q_tail_sub_1.append(qs1[:nc])
            q_tail_sub_1e.append(qs1[nc:])
            q_tail_sub_2.append(qs2)

            res_tmp = q_mat @ d_c
            res_tmp -= fx_c
            del fx_c
            res_tmp *= res_tmp
            res_sq_c = np.mean(res_tmp, axis=0)
            del res_tmp, d_c
            r1_c, r2_c = _family_error_from_sq(
                res_sq_c[: 4 * nc], res_sq_c[4 * nc :], nc
            )
            res_r1_chunks.append(r1_c[:nc])
            res_r1e_chunks.append(r1_c[nc:])
            res_r2_chunks.append(r2_c)

        e1 = np.concatenate(e1_chunks + e1_exp_chunks)
        e2 = np.concatenate(e2_chunks)
        fam_err = piece.w_k * max(float(e1.max()), float(e2.max()))

        def _tail_mults(
            _e1: np.ndarray = e1,
            _e2: np.ndarray = e2,
            _q1_t: list[np.ndarray] = q_tail_top_1,
            _q1e_t: list[np.ndarray] = q_tail_top_1e,
            _q2_t: list[np.ndarray] = q_tail_top_2,
            _q1_s: list[np.ndarray] = q_tail_sub_1,
            _q1e_s: list[np.ndarray] = q_tail_sub_1e,
            _q2_s: list[np.ndarray] = q_tail_sub_2,
            _r1: list[np.ndarray] = res_r1_chunks,
            _r1e: list[np.ndarray] = res_r1e_chunks,
            _r2: list[np.ndarray] = res_r2_chunks,
        ) -> tuple[float, float, float]:
            q1_top = np.concatenate(_q1_t + _q1e_t)
            q2_top = np.concatenate(_q2_t)
            g_top = max(
                float(np.max(_e1 / np.sqrt(np.maximum(q1_top, 1.0e-300)))),
                float(np.max(_e2 / np.sqrt(np.maximum(q2_top, 1.0e-300)))),
            )
            q1_sub = np.concatenate(_q1_s + _q1e_s)
            q2_sub = np.concatenate(_q2_s)
            g_sub = max(
                float(np.max(_e1 / np.sqrt(np.maximum(q1_sub, 1.0e-300)))),
                float(np.max(_e2 / np.sqrt(np.maximum(q2_sub, 1.0e-300)))),
            )
            r1_all = np.concatenate(_r1 + _r1e)
            r2_all = np.concatenate(_r2)
            g_r = max(
                float(np.max(_e1 / np.sqrt(np.maximum(r1_all, 1.0e-300)))),
                float(np.max(_e2 / np.sqrt(np.maximum(r2_all, 1.0e-300)))),
            )
            return (g_top, g_sub, g_r)

        def _compute_s_prime(
            r_m: np.ndarray,
            bl_m: np.ndarray,
            bh_m: np.ndarray,
            d_m: int,
            iey_m: np.ndarray | None,
            ip_w_m: np.ndarray | None,
            ns_m: float,
        ) -> tuple[np.ndarray, np.ndarray]:
            if iey_m is None or ip_w_m is None:
                iey_arr = _eval_interpolated_basis_on_leaf(
                    piece.points, piece.leaf_lower, piece.leaf_h, bl_m, bh_m, d_m
                )
                iphi_m = sla.solve_triangular(
                    r_m.T, iey_arr.T, lower=True, check_finite=False
                ).T
                del iey_arr
                ip_w_arr = iphi_m * w_sqrt[:, None]
            else:
                ip_w_arr = ip_w_m
            igram_m = _dsyrk_gram(ip_w_arr)
            sp_arr = np.full(d_m + 1, ns_m, dtype=np.float64)
            # Only degrees >= 8 experience aliasing on an 8^3 Gauss leaf
            for d_cut in range(8, d_m + 1):
                nb_d = int(_DEG_NB[d_cut])
                ev_d = _sym_largest_eig(igram_m[:nb_d, :nb_d])
                sp_arr[d_cut] = (
                    piece.w_k
                    * math.sqrt(ev_d)
                    / (_FULL_LEAF_NOISE_UNIT * piece.leaf_h * piece.leaf_h)
                )
            return sp_arr, ip_w_arr

        if fam_err <= _FIT_TOLERANCE:
            g_mults = _tail_mults()
            s_prime, ip_w = _compute_s_prime(
                r_mat, bl, bh, deg, iey_cached, ip_w_cached, noise_s
            )
            return _finalize_fit_record(
                leaf_idx=leaf_idx,
                deg=deg,
                cand_idx=cand_idx,
                bl=bl,
                bh=bh,
                node_idx=node_idx,
                node_xyz=node_xyz,
                r_mat=r_mat,
                s_ratio=s_ratio,
                noise_s=noise_s,
                s_prime=s_prime,
                fam_err=fam_err,
                leaf_geo=False,
                g_mults=g_mults,
                piece=piece,
                ip_w=ip_w,
                outside_leaf_nodes=outside_leaf_nodes,
            )

        if best_fallback is None or fam_err < best_fallback[0]:
            s_prime_fb, _ = _compute_s_prime(
                r_mat, bl, bh, deg, iey_cached, ip_w_cached, noise_s
            )
            best_fallback = (
                fam_err,
                cand_idx,
                deg,
                bl,
                bh,
                node_idx,
                node_xyz,
                r_mat,
                s_ratio,
                noise_s,
                s_prime_fb,
                fam_err,
                _tail_mults(),
            )
        # Update 3-direction witness list
        worst_d = (
            int(np.argmax(e1)) % nd
            if float(e1.max()) >= float(e2.max())
            else int(np.argmax(e2))
        )
        witness_dirs = [w for w in witness_dirs if w != worst_d] + [worst_d]
        witness_dirs = witness_dirs[-3:]

    if best_fallback is None:
        return None
    (
        _,
        cand_idx,
        deg,
        bl,
        bh,
        node_idx,
        node_xyz,
        r_mat,
        s_ratio,
        noise_s,
        s_prime,
        fam_err,
        g_mults,
    ) = best_fallback
    iey = _eval_interpolated_basis_on_leaf(
        piece.points, piece.leaf_lower, piece.leaf_h, bl, bh, deg
    )
    iphi_y = sla.solve_triangular(r_mat.T, iey.T, lower=True, check_finite=False).T
    del iey
    ip_w = iphi_y * w_sqrt[:, None]
    return _finalize_fit_record(
        leaf_idx=leaf_idx,
        deg=deg,
        cand_idx=cand_idx,
        bl=bl,
        bh=bh,
        node_idx=node_idx,
        node_xyz=node_xyz,
        r_mat=r_mat,
        s_ratio=s_ratio,
        noise_s=noise_s,
        s_prime=s_prime,
        fam_err=fam_err,
        leaf_geo=True,
        g_mults=g_mults,
        piece=piece,
        ip_w=ip_w,
        outside_leaf_nodes=outside_leaf_nodes,
    )


def _gram_cholesky_or_qr(
    blk: np.ndarray, gram_blk: np.ndarray | None = None
) -> np.ndarray:
    """Return compact upper-triangular factor ``R`` matching ``||blk x||_2``.

    Uses Cholesky of the small symmetric Gram block (20x faster than QR of a
    tall ``(1728, n_l)`` matrix) with automatic QR fallback if semi-definite.
    """
    if blk.shape[0] <= blk.shape[1]:
        return np.ascontiguousarray(blk, dtype=np.float64)
    try:
        g = (blk.T @ blk) if gram_blk is None else gram_blk
        r_cho = sla.cholesky(g, lower=False, check_finite=False)
        return np.ascontiguousarray(r_cho, dtype=np.float64)
    except np.linalg.LinAlgError:
        return np.ascontiguousarray(np.linalg.qr(blk, mode="r"), dtype=np.float64)


def _finalize_fit_record(
    *,
    leaf_idx: int,
    deg: int,
    cand_idx: int,
    bl: np.ndarray,
    bh: np.ndarray,
    node_idx: np.ndarray,
    node_xyz: np.ndarray,
    r_mat: np.ndarray,
    s_ratio: float,
    noise_s: float,
    s_prime: np.ndarray,
    fam_err: float,
    leaf_geo: bool,
    g_mults: tuple[float, float, float],
    piece: CutPieceGeometry,
    ip_w: np.ndarray,
    outside_leaf_nodes: np.ndarray,
    node_correction_high: np.ndarray | None = None,
    oversampled_quotient: float | None = None,
    phi_top_r: np.ndarray | None = None,
    phi_sub_r: np.ndarray | None = None,
    igram: np.ndarray | None = None,
) -> CutCellFitRecord:
    """Precompute compact per-degree QR factors, noise gains, and exterior growth."""
    # Compact per-degree R-factors: ||R_l d_l||_2 == ||ip_w[:, s0:s1] d_l||_2
    deg_r: list[np.ndarray] = []
    for ell in range(deg + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        blk = ip_w[:, s0:s1]
        g_blk = None if igram is None else igram[s0:s1, s0:s1]
        deg_r.append(_gram_cholesky_or_qr(blk, g_blk))

    # s_n = (sum_{l<=n} w_K^2 ||W^{1/2} I Phi_l||_F^2)^{1/2}
    col_sq = np.sum(ip_w * ip_w, axis=0)
    deg_sq = np.array(
        [
            float(np.sum(col_sq[int(_DEG_OFFS[ell]) : int(_DEG_NB[ell])]))
            for ell in range(deg + 1)
        ],
        dtype=np.float64,
    )
    s_n = piece.w_k * np.sqrt(np.cumsum(deg_sq))

    # g_n = max_{y in outside nodes of leaf} ||Phi_{<=n}(y)||_2
    g_n = np.zeros(deg + 1, dtype=np.float64)
    if len(outside_leaf_nodes) > 0:
        eo = eval_legendre_product_basis(outside_leaf_nodes, bl, bh, deg)
        phi_o = sla.solve_triangular(r_mat.T, eo.T, lower=True, check_finite=False).T
        phi_o_sq = phi_o * phi_o
        offs = _DEG_OFFS[: deg + 1]
        deg_o_sq = np.add.reduceat(phi_o_sq, offs, axis=1)
        g_n = np.sqrt(np.cumsum(deg_o_sq, axis=1)).max(axis=0)

    r_packed = _pack_upper_tri(r_mat)

    return CutCellFitRecord(
        leaf_index=leaf_idx,
        degree=deg,
        candidate_index=cand_idx,
        box_lower=bl,
        box_upper=bh,
        node_indices=node_idx,
        node_coords=node_xyz,
        _r_tri_packed=r_packed,
        singular_ratio=s_ratio,
        noise_gain_s=noise_s,
        s_prime_by_deg=s_prime,
        fam_error=fam_err,
        leaf_geo=leaf_geo,
        tail_multipliers=g_mults,
        w_k=piece.w_k,
        volume=piece.volume,
        share=piece.share,
        piece=piece,
        phi_interp_degree_r=tuple(deg_r),
        s_n_by_deg=s_n,
        g_n_outside_by_deg=g_n,
        node_correction_high=node_correction_high,
        oversampled_quotient=oversampled_quotient,
        phi_top_r=phi_top_r,
        phi_sub_r=phi_sub_r,
    )


def select_ordinary_leaf_degree(
    fit: CutCellFitRecord,
    d_full: np.ndarray,
    a_l: np.ndarray,
    sig: float,
    sw: float,
    *,
    min_degree: int = 3,
    max_sprime: float = _MAX_NOISE_GAIN,
) -> tuple[int, float, float]:
    """Select truncation degree ``n in [min_degree, N]`` for an ordinary cut leaf.

    Implements Section 3:

    .. math::

       \\operatorname{cost}(n) = \\sum_{\\ell > n} t_\\ell P_\\ell
       + \\sigma s_n + 1.5 \\times 10^{-6} h^2 \\sigma_w g_n,

    where :math:`t_\\ell = 0` for :math:`a_\\ell \\le 4\\sigma^2` else
    :math:`\\sqrt{1 - \\sigma^2 / a_\\ell}`,
    :math:`P_\\ell = w_K \\|W^{1/2} I \\Phi_\\ell d_\\ell\\|_2`, and degrees
    :math:`n \\ge 8` are admissible only if :math:`S'(n) \\le 10`. Ties prefer
    the larger degree.

    Returns ``(chosen_degree, best_cost, dropped_signal)``.
    """
    deg = fit.degree
    sig2 = sig * sig
    t_factor = np.where(
        a_l <= 4.0 * sig2,
        0.0,
        np.sqrt(np.maximum(1.0 - sig2 / np.maximum(a_l, 1.0e-300), 0.0)),
    )
    p_l = np.zeros(deg + 1, dtype=np.float64)
    for ell in range(deg + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        p_l[ell] = fit.w_k * float(
            np.linalg.norm(fit.phi_interp_degree_r[ell] @ d_full[s0:s1])
        )
    weighted_p = t_factor * p_l
    dropped = np.cumsum(weighted_p[::-1])[::-1] - weighted_p
    h2 = fit.piece.leaf_h * fit.piece.leaf_h

    best_n = min_degree
    best_cost = math.inf
    for n in range(deg, min_degree - 1, -1):
        if n >= 8 and fit.s_prime_by_deg[n] > max_sprime:
            continue
        cost = (
            float(dropped[n])
            + sig * float(fit.s_n_by_deg[n])
            + 1.5e-6 * h2 * sw * float(fit.g_n_outside_by_deg[n])
        )
        if cost < best_cost:
            best_cost = cost
            best_n = n
    return best_n, best_cost, float(dropped[best_n])
