# SPDX-License-Identifier: MIT
"""Cut-piece geometry, Gauss quadrature, candidate-box placement, connectivity."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _cached_leggauss,
    _candidate_box_bounds_core,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D


@dataclass(frozen=True)
class CutPieceGeometry:
    """Geometry and quadrature rule of the body intersection ``K = leaf & body``."""

    leaf_lower: np.ndarray
    leaf_h: float
    extent: np.ndarray
    reaches: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    volume: float
    share: float
    centroid: np.ndarray
    foot: np.ndarray
    normal: np.ndarray
    shape: np.ndarray
    w_k: float


def _vectorized_line_intervals(
    depth_fn: Callable[[np.ndarray], np.ndarray], lo_i: float, hi_i: float,
    axis: int, transverse_pts: np.ndarray, n_scan: int = 11, n_bisect: int = 16,
    warm_depth_fn: Callable[
        [np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ] | None = None,
) -> list[list[tuple[float, float]]]:
    n_rays = len(transverse_pts)
    if n_rays == 0 or hi_i <= lo_i:
        return [[] for _ in range(n_rays)]
    j_ax, k_ax = (axis + 1) % 3, (axis + 2) % 3
    z_g = np.linspace(lo_i, hi_i, n_scan)
    pts = np.empty((n_rays, n_scan, 3), dtype=np.float64)
    pts[:, :, axis], pts[:, :, j_ax], pts[:, :, k_ax] = (
        z_g[None, :], transverse_pts[:, 0:1], transverse_pts[:, 1:2]
    )
    s_ch = s_u = s_v = None
    if warm_depth_fn is not None:
        vf, cf, uf, vvf = warm_depth_fn(pts.reshape(-1, 3), None, None, None)
        vals, s_ch, s_u, s_v = (a.reshape(n_rays, n_scan) for a in (vf, cf, uf, vvf))
    else:
        vals = depth_fn(pts.reshape(-1, 3)).reshape(n_rays, n_scan)
    ins = vals >= 0.0
    ray_idx, seg_idx = np.nonzero(ins[:, :-1] != ins[:, 1:])
    roots = np.empty(len(ray_idx), dtype=np.float64)
    if len(ray_idx):
        p_lo, p_hi = z_g[seg_idx].copy(), z_g[seg_idx + 1].copy()
        f_lo, f_hi = vals[ray_idx, seg_idx].copy(), vals[ray_idx, seg_idx + 1].copy()
        st_in = ins[ray_idx, seg_idx]
        t_j, t_k = transverse_pts[ray_idx, 0], transverse_pts[ray_idx, 1]
        c_ch = s_ch[ray_idx, seg_idx].copy() if s_ch is not None else None
        c_u = s_u[ray_idx, seg_idx].copy() if s_u is not None else None
        c_v = s_v[ray_idx, seg_idx].copy() if s_v is not None else None
        tol = 1e-14 * max(hi_i - lo_i, 1.0)
        act = np.arange(len(ray_idx), dtype=np.int64)
        for it in range(n_bisect):
            if len(act := act[(p_hi[act] - p_lo[act]) > tol]) == 0:
                break
            la, ha, fla, fha = p_lo[act], p_hi[act], f_lo[act], f_hi[act]
            mid = 0.5 * (la + ha)
            if it % 4 != 3:
                den = fha - fla
                safe = np.abs(den) > 1e-14 * (np.abs(fla) + np.abs(fha) + 1e-30)
                sec = la - fla * (ha - la) / np.where(safe, den, 1.0)
                ok_s = (
                    safe & (sec > la + 0.05 * (ha - la))
                    & (sec < ha - 0.05 * (ha - la))
                )
                cand = np.where(ok_s, sec, mid)
            else:
                cand = mid
            pr = np.empty((len(act), 3))
            pr[:, axis], pr[:, j_ax], pr[:, k_ax] = cand, t_j[act], t_k[act]
            if (
                warm_depth_fn is not None
                and c_ch is not None and c_u is not None and c_v is not None
            ):
                f_c, c_ch[act], c_u[act], c_v[act] = warm_depth_fn(
                    pr, c_ch[act], c_u[act], c_v[act]
                )
            else:
                f_c = depth_fn(pr)
            same = (f_c >= 0.0) == st_in[act]
            p_lo[act], f_lo[act] = np.where(same, cand, la), np.where(same, f_c, fla)
            p_hi[act], f_hi[act] = np.where(same, ha, cand), np.where(same, fha, f_c)
        den = f_hi - f_lo
        safe = np.abs(den) > 1e-30
        sec_f = p_lo - f_lo * (p_hi - p_lo) / np.where(safe, den, 1.0)
        roots = np.clip(np.where(safe, sec_f, 0.5 * (p_lo + p_hi)), p_lo, p_hi)
    ivs: list[list[tuple[float, float]]] = [[] for _ in range(n_rays)]
    st_a = np.searchsorted(ray_idx, np.arange(n_rays), "left")
    en_a = np.searchsorted(ray_idx, np.arange(n_rays), "right")
    for r in range(n_rays):
        on, cs = bool(ins[r, 0]), (lo_i if bool(ins[r, 0]) else 0.0)
        for pos in range(int(st_a[r]), int(en_a[r])):
            zr = float(roots[pos])
            if on:
                if zr > cs:
                    ivs[r].append((cs, zr))
                on = False
            else:
                cs, on = zr, True
        if on and hi_i > cs:
            ivs[r].append((cs, hi_i))
    return ivs


def compute_cut_piece(
    surface: ParametricSurface3D, leaf_lower: np.ndarray, leaf_h: float, *,
    n_gauss: int = 6, n_extent_lines: int = 5, n_scan: int = 11,
    sample_spacing: float | None = None, min_points: int | None = None,
    sample_normals: np.ndarray | None = None,
) -> CutPieceGeometry:
    """Compute extents, reached faces, and Gauss quadrature on cut leaf ``K``."""
    lo = np.asarray(leaf_lower, float).reshape(3)
    hi = lo + float(leaf_h)
    sp = 0.15 * float(leaf_h) if sample_spacing is None else float(sample_spacing)
    surface.ensure_samples(sp)
    assert surface._sample_tree is not None and surface._sample_points is not None
    warm_fn = None
    if surface.kind == "star":
        def depth_fast(x: np.ndarray) -> np.ndarray:
            return surface.eval_inside_indicator(x, sample_spacing=sp)
    else:
        assert surface._sample_charts is not None
        assert surface._sample_params is not None
        loc_ids = surface._sample_tree.query_ball_point(
            lo + 0.5 * leaf_h, 1.6 * leaf_h + 2.0 * sp
        )
        if loc_ids:
            lt = cKDTree(surface._sample_points[loc_ids])
            lch = surface._sample_charts[loc_ids]
            luv = surface._sample_params[loc_ids]

            def _warm(x, ci, ui, vi):
                xa = np.atleast_2d(np.asarray(x, float))
                if ci is None or ui is None or vi is None:
                    nn = lt.query(xa)[1]
                    ch0, u0, v0 = lch[nn], luv[nn, 0], luv[nn, 1]
                else:
                    ch0, u0, v0 = ci, ui, vi
                uo, vo, jet = surface._newton_batch(xa, ch0, u0, v0, max_iter=8)
                nrm_j = surface.eval_normals_and_area(jet)[0]
                return np.sum((jet[:, 0, :] - xa) * nrm_j, axis=1), ch0, uo, vo

            warm_fn = _warm

            def depth_fast(x: np.ndarray) -> np.ndarray:
                return _warm(x, None, None, None)[0]
        else:
            def depth_fast(x: np.ndarray) -> np.ndarray:
                return surface.find_foot_points(
                    x, sample_spacing=sp, enable_saddle_recovery=False
                ).depth

    near_s = surface._sample_tree.query_ball_point(
        lo + 0.5 * leaf_h, 0.5 * math.sqrt(3.0) * leaf_h + 2.0 * sp
    )
    near_n: np.ndarray | None = None
    if near_s:
        if (
            sample_normals is not None
            and len(sample_normals) == len(surface._sample_points)
        ):
            near_n = sample_normals[near_s]
        elif (
            surface._sample_charts is not None
            and surface._sample_params is not None
        ):
            near_n = surface.eval_normals_and_area(surface.eval_jet(
                surface._sample_charts[near_s],
                surface._sample_params[near_s, 0],
                surface._sample_params[near_s, 1],
            ))[0]

    def _mono(ax: int) -> bool:
        return bool(
            near_n is not None and len(near_n)
            and (
                float(near_n[:, ax].min()) > 0.35
                or float(near_n[:, ax].max()) < -0.35
            )
        )

    extent = np.tile(np.array([math.inf, -math.inf]), (3, 1))
    g_ext = np.linspace(0.0, 1.0, n_extent_lines)
    ta, tb = np.meshgrid(g_ext, g_ext, indexing="ij")
    ta_f, tb_f = ta.ravel(), tb.ravel()
    for ax in range(3):
        ja, ka = (ax + 1) % 3, (ax + 2) % 3
        trans = np.stack([lo[ja] + leaf_h * ta_f, lo[ka] + leaf_h * tb_f], axis=1)
        rays = _vectorized_line_intervals(
            depth_fast, float(lo[ax]), float(hi[ax]), ax, trans,
            n_scan=min(n_scan, 3) if _mono(ax) else n_scan, warm_depth_fn=warm_fn,
        )
        for ri, rivs in enumerate(rays):
            if rivs:
                extent[ax, 0] = min(extent[ax, 0], rivs[0][0])
                extent[ax, 1] = max(extent[ax, 1], rivs[-1][1])
                for a_t, c_t in (
                    (ja, float(trans[ri, 0])), (ka, float(trans[ri, 1]))
                ):
                    extent[a_t, 0] = min(extent[a_t, 0], c_t)
                    extent[a_t, 1] = max(extent[a_t, 1], c_t)
    if near_s:
        sp_pts = surface._sample_points[near_s]
        in_l = np.all(
            (sp_pts >= lo - 1e-12 * leaf_h) & (sp_pts <= hi + 1e-12 * leaf_h), 1
        )
        if in_l.any():
            extent[:, 0] = np.minimum(extent[:, 0], sp_pts[in_l].min(axis=0))
            extent[:, 1] = np.maximum(extent[:, 1], sp_pts[in_l].max(axis=0))
    if not np.isfinite(extent).all() or (extent[:, 1] < extent[:, 0]).any():
        mid = lo + 0.5 * leaf_h
        extent = np.stack([mid, mid], axis=1)
    extent[:, 0] = np.maximum(extent[:, 0], lo)
    extent[:, 1] = np.minimum(extent[:, 1], hi)
    reaches = np.stack(
        [extent[:, 0] <= lo + 1e-11 * leaf_h, extent[:, 1] >= hi - 1e-11 * leaf_h], 1
    )
    init_ctr = 0.5 * (extent[:, 0] + extent[:, 1])
    if surface.kind == "star":
        eg, pg = 1e-5 * float(leaf_h), np.repeat(init_ctr[None, :], 6, axis=0)
        for ax in range(3):
            pg[2 * ax, ax] += eg
            pg[2 * ax + 1, ax] -= eg
        vg = surface.eval_inside_indicator(pg, sample_spacing=sp)
        grads = np.abs([vg[0] - vg[1], vg[2] - vg[3], vg[4] - vg[5]])
        cut_ax = int(np.argmax(grads))
    elif (
        near_n is not None and len(near_n)
        and float(np.linalg.norm(near_n.mean(0))) > 0.5
    ):
        cut_ax = int(np.argmax(np.abs(near_n.mean(0))))
    else:
        fc0 = surface.find_foot_points(init_ctr[None, :], sample_spacing=sp)
        cut_ax = int(np.argmax(np.abs(fc0.normal[0])))
    q_scan = 2 if _mono(cut_ax) else n_scan
    ja, ka = (cut_ax + 1) % 3, (cut_ax + 2) % 3
    hj = 0.25 * (extent[ja, 1] - extent[ja, 0])
    hk = 0.25 * (extent[ka, 1] - extent[ka, 0])
    pts_out, wts_out = np.zeros((0, 3)), np.zeros(0)

    def _build_q(ord_g: int) -> tuple[np.ndarray, np.ndarray]:
        g1, w1 = _cached_leggauss(ord_g)
        sj = np.concatenate(
            [extent[ja, 0] + hj * (2 * a + 1.0 + g1) for a in range(2)]
        )
        sk = np.concatenate(
            [extent[ka, 0] + hk * (2 * b + 1.0 + g1) for b in range(2)]
        )
        gj, gk = np.meshgrid(sj, sk, indexing="ij")
        tq = np.stack([gj.ravel(), gk.ravel()], 1)
        tw = np.outer(np.tile(hj * w1, 2), np.tile(hk * w1, 2)).ravel()
        pch, wch = [], []
        rays_q = _vectorized_line_intervals(
            depth_fast, float(extent[cut_ax, 0]), float(extent[cut_ax, 1]),
            cut_ax, tq, n_scan=q_scan, warm_depth_fn=warm_fn,
        )
        for ri, ir in enumerate(rays_q):
            xj, xk, wjk = float(tq[ri, 0]), float(tq[ri, 1]), float(tw[ri])
            for ae, be in ir[:4]:
                if (hse := 0.25 * (be - ae)) <= 0.0:
                    continue
                xi_v = np.concatenate(
                    [ae + hse * (2 * e + 1.0 + g1) for e in range(2)]
                )
                ch = np.empty((len(xi_v), 3))
                ch[:, cut_ax], ch[:, ja], ch[:, ka] = xi_v, xj, xk
                pch.append(ch)
                wch.append(wjk * np.tile(hse * w1, 2))
        return (
            (np.concatenate(pch), np.concatenate(wch))
            if pch else (np.zeros((0, 3)), np.zeros(0))
        )

    if min(hj, hk, float(extent[cut_ax, 1] - extent[cut_ax, 0])) > 1e-15 * leaf_h:
        pts_out, wts_out = _build_q(int(n_gauss))
        if (
            min_points is not None and float(np.sum(wts_out)) > 0.0
            and len(pts_out) < int(min_points)
        ):
            for ng in (8, 10, 12, 14):
                if ng > int(n_gauss):
                    pts_out, wts_out = _build_q(ng)
                    if len(pts_out) >= int(min_points):
                        break
    vol = float(np.sum(wts_out))
    ctr = (wts_out @ pts_out) / vol if (vol > 0.0 and len(pts_out)) else init_ctr
    fc = surface.find_foot_points(ctr[None, :], sample_spacing=sp)
    sh_m, nrm = surface.shape_operator(
        int(fc.chart[0]), float(fc.params[0, 0]), float(fc.params[0, 1])
    )
    rk = (3.0 * max(vol, 0.0) / (4.0 * math.pi)) ** (1.0 / 3.0)
    w_k = math.sqrt(rk / (4.0 * math.pi)) if vol > 0.0 else 0.0
    return CutPieceGeometry(
        lo, float(leaf_h), extent, reaches, pts_out, wts_out,
        vol, vol / (float(leaf_h) ** 3), ctr, fc.foot[0].copy(), nrm, sh_m, w_k,
    )


def _candidate_box_bounds(
    piece: CutPieceGeometry, sides_in_h: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    return _candidate_box_bounds_core(
        piece.normal, piece.reaches, piece.extent,
        piece.leaf_lower, piece.leaf_h, sides_in_h,
    )


def _certify_simple_connectivity(
    piece: CutPieceGeometry, box_lo: np.ndarray, box_hi: np.ndarray,
    surface: ParametricSurface3D, sample_normals: np.ndarray,
    inside_fn: Callable[[np.ndarray], np.ndarray],
) -> bool:
    if (
        surface._sample_tree is None or surface._sample_points is None
        or len(sample_normals) != len(surface._sample_points)
    ):
        return False
    h, sp, n0 = piece.leaf_h, surface._sample_spacing, piece.normal
    cut_ax = int(np.argmax(np.abs(n0)))
    sgn = 1.0 if float(n0[cut_ax]) >= 0.0 else -1.0
    if not math.isfinite(sp) or sp <= 0.0 or abs(float(n0[cut_ax])) < 0.5:
        return False
    rad = 0.5 * float(np.linalg.norm(box_hi - box_lo)) + max(0.25 * h, 2.0 * sp)
    s_ids = surface._sample_tree.query_ball_point(0.5 * (box_lo + box_hi), rad)
    if not s_ids:
        return False
    nl = sample_normals[s_ids]
    if float(np.min(nl @ n0)) <= 0.55 or float(np.min(sgn * nl[:, cut_ax])) <= 0.30:
        return False
    f_c = float(box_lo[cut_ax]) if sgn > 0.0 else float(box_hi[cut_ax])
    sp_pts = surface._sample_points[s_ids]
    ja, ka, pad = (cut_ax + 1) % 3, (cut_ax + 2) % 3, 2.0 * sp
    in_t = (
        (sp_pts[:, ja] >= box_lo[ja] - pad) & (sp_pts[:, ja] <= box_hi[ja] + pad)
        & (sp_pts[:, ka] >= box_lo[ka] - pad) & (sp_pts[:, ka] <= box_hi[ka] + pad)
    )
    if in_t.any() and (
        float(np.min(sgn * (sp_pts[in_t, cut_ax] - f_c))) <= max(2.0 * sp, 0.08 * h)
    ):
        return False
    fp = np.empty((5, 3))
    fp[:, cut_ax] = f_c
    fp[:4, ja] = [box_lo[ja], box_lo[ja], box_hi[ja], box_hi[ja]]
    fp[:4, ka] = [box_lo[ka], box_hi[ka], box_lo[ka], box_hi[ka]]
    fp[4, ja] = 0.5 * (box_lo[ja] + box_hi[ja])
    fp[4, ka] = 0.5 * (box_lo[ka] + box_hi[ka])
    raw = np.asarray(inside_fn(fp))
    return bool(np.all(raw if raw.dtype == np.bool_ else (raw >= 0.0)))


def filter_connected_samples(
    samples: np.ndarray, piece: CutPieceGeometry,
    inside_fn: Callable[[np.ndarray], np.ndarray], *,
    neighbours: int = 12, probes: int = 7,
    surface: ParametricSurface3D | None = None,
    sample_normals: np.ndarray | None = None,
    box_bounds: tuple[np.ndarray, np.ndarray] | None = None,
    fast_bypass: bool = True,
) -> tuple[np.ndarray, bool]:
    """Return ``(keep_mask, is_split)`` of *samples* connected to *piece*."""
    pts = np.atleast_2d(np.asarray(samples, float))
    n = len(pts)
    if n < 2 or (
        fast_bypass and surface is not None and sample_normals is not None
        and box_bounds is not None
        and _certify_simple_connectivity(
            piece, box_bounds[0], box_bounds[1], surface, sample_normals, inside_fn
        )
    ):
        return np.ones(n, dtype=bool), False
    nbrs = np.asarray(
        cKDTree(pts).query(pts, k=min(int(neighbours) + 1, n))[1], np.int64
    )[:, 1:]
    np_ = int(probes)
    tv = np.arange(1, np_ + 1, dtype=np.float64)[None, :, None] / float(np_ + 1)

    def _probe(ep: np.ndarray) -> np.ndarray:
        if len(ep) == 0:
            return ep
        seg = pts[ep[:, 0], None, :] + tv * (
            pts[ep[:, 1], None, :] - pts[ep[:, 0], None, :]
        )
        raw = np.asarray(inside_fn(seg.reshape(-1, 3)))
        ok = raw if raw.dtype == np.bool_ else (raw >= 0.0)
        return ep[ok.reshape(len(ep), np_).all(1)]

    def _dedup(ns: np.ndarray) -> np.ndarray:
        src = np.repeat(np.arange(n, dtype=np.int64), ns.shape[1])
        rp = np.sort(np.stack([src, ns.ravel()], 1), axis=1)
        return rp[np.unique(rp[:, 0] * n + rp[:, 1], return_index=True)[1]]

    def _cc(edges: np.ndarray) -> tuple[int, np.ndarray]:
        if len(edges) == 0:
            return n, np.arange(n, dtype=np.int64)
        mat = coo_matrix(
            (np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])), shape=(n, n)
        )
        return connected_components(mat, directed=False)

    ks = min(3, nbrs.shape[1])
    ok_s = _probe(_dedup(nbrs[:, :ks]))
    n_c, labels = _cc(ok_s)
    if n_c > 1 and nbrs.shape[1] > ks:
        rp = _dedup(nbrs[:, ks:])
        cr = labels[rp[:, 0]] != labels[rp[:, 1]]
        if cr.any() and len(ok_r := _probe(rp[cr])):
            _, labels = _cc(np.concatenate([ok_s, ok_r]) if len(ok_s) else ok_r)
    lo, hi = piece.leaf_lower, piece.leaf_lower + piece.leaf_h
    if (own := np.all((pts >= lo[None, :]) & (pts <= hi[None, :]), axis=1)).any():
        cnts = np.bincount(labels[own])
        sc = np.sort(cnts)
        split = bool((int(sc[-2]) if len(sc) > 1 else 0) > 0.02 * int(own.sum()))
        return labels == int(np.argmax(cnts)), split
    nc = int(np.argmin(np.sum((pts - piece.centroid[None, :]) ** 2, 1)))
    return labels == int(labels[nc]), False
