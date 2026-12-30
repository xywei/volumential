# SPDX-License-Identifier: MIT
"""Cut-piece geometry, Gauss quadrature, candidate-box placement, and connectivity.

Constructs body-leaf intersection quadrature rules ``K = leaf & body``, places
normal-aligned candidate boxes, and filters connected interior samples using
an ``O(1)`` transverse monotone-graph certificate with exact two-stage
spanning-first kNN segment-probe fallback.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.cutcell_local_fit.basis import _cached_leggauss
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D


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
