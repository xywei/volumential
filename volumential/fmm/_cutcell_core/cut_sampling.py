# SPDX-License-Identifier: MIT
"""Cut-piece geometry, Gauss quadrature, candidate-box placement, connectivity."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy import int64 as _i64, ndarray as _a
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree as cKDTree

from .basis import _cached_leggauss, _candidate_box_bounds_core
from .geometry import ParametricSurface3D


@dataclass(frozen=True)
class CutPieceGeometry:
    """Geometry and quadrature rule of the body intersection ``K = leaf & body``."""

    leaf_lower: _a
    leaf_h: float
    extent: _a
    reaches: _a
    points: _a
    weights: _a
    volume: float
    share: float
    centroid: _a
    foot: _a
    normal: _a
    shape: _a
    w_k: float

def _is_in(inside_fn: Callable[[_a], _a], pts: _a) -> _a:
    raw = np.asarray(inside_fn(pts))
    return raw if raw.dtype == np.bool_ else (raw >= 0.0)

def _vectorized_line_intervals(
    depth_fn: Callable[[_a], _a], lo_i: float, hi_i: float, axis: int,
    transverse_pts: _a, n_scan: int = 11, n_bisect: int = 16,
    warm_depth_fn: Any = None,
) -> list[list[tuple[float, float]]]:
    n_rays = len(transverse_pts)
    if n_rays == 0 or hi_i <= lo_i:
        return [[] for _ in range(n_rays)]
    ja, ka = (axis + 1) % 3, (axis + 2) % 3
    z_g = np.linspace(lo_i, hi_i, n_scan)
    pts = np.empty((n_rays, n_scan, 3))
    pts[:, :, axis] = z_g[None]
    pts[:, :, ja], pts[:, :, ka] = transverse_pts[:, 0:1], transverse_pts[:, 1:2]
    if warm_depth_fn is not None:
        vals, *st0 = (
            a.reshape(n_rays, n_scan)
            for a in warm_depth_fn(pts.reshape(-1, 3), None, None, None)
        )
    else:
        vals, st0 = depth_fn(pts.reshape(-1, 3)).reshape(n_rays, n_scan), []
    ins = vals >= 0.0
    ri_a, si_a = np.nonzero(ins[:, :-1] != ins[:, 1:])
    roots = np.empty(len(ri_a))
    if len(ri_a):
        p_lo, p_hi = z_g[si_a].copy(), z_g[si_a + 1].copy()
        f_lo, f_hi = vals[ri_a, si_a].copy(), vals[ri_a, si_a + 1].copy()
        st_in = ins[ri_a, si_a]
        t_j, t_k = transverse_pts[ri_a, 0], transverse_pts[ri_a, 1]
        st = [s[ri_a, si_a].copy() for s in st0]
        tol, act = 1e-14 * max(hi_i - lo_i, 1.0), np.arange(len(ri_a), dtype=_i64)
        for it in range(n_bisect):
            if len(act := act[(p_hi[act] - p_lo[act]) > tol]) == 0:
                break
            la, ha, fla, fha = p_lo[act], p_hi[act], f_lo[act], f_hi[act]
            mid, dx = 0.5 * (la + ha), ha - la
            if it % 4 != 3:
                den = fha - fla
                safe = np.abs(den) > 1e-14 * (np.abs(fla) + np.abs(fha) + 1e-30)
                sec = la - fla * dx / np.where(safe, den, 1.0)
                cand = np.where(
                    safe & (sec > la + 0.05 * dx) & (sec < ha - 0.05 * dx), sec, mid
                )
            else:
                cand = mid
            pr = np.empty((len(act), 3))
            pr[:, axis], pr[:, ja], pr[:, ka] = cand, t_j[act], t_k[act]
            if warm_depth_fn is not None and st:
                f_c, *nv = warm_depth_fn(pr, st[0][act], st[1][act], st[2][act])
                for s_arr, n_arr in zip(st, nv, strict=True):
                    s_arr[act] = n_arr
            else:
                f_c = depth_fn(pr)
            same = (f_c >= 0.0) == st_in[act]
            p_lo[act], f_lo[act] = np.where(same, cand, la), np.where(same, f_c, fla)
            p_hi[act], f_hi[act] = np.where(same, ha, cand), np.where(same, fha, f_c)
        den = f_hi - f_lo
        safe = np.abs(den) > 1e-30
        sec_f = p_lo - f_lo * (p_hi - p_lo) / np.where(safe, den, 1.0)
        roots = np.clip(np.where(safe, sec_f, 0.5 * (p_lo + p_hi)), p_lo, p_hi)
    st_a = np.searchsorted(ri_a, np.arange(n_rays), "left")
    en_a = np.searchsorted(ri_a, np.arange(n_rays), "right")
    ivs: list[list[tuple[float, float]]] = []
    for r in range(n_rays):
        cs = ([lo_i] if bool(ins[r, 0]) else []) + [
            float(roots[p]) for p in range(int(st_a[r]), int(en_a[r]))
        ]
        if len(cs) % 2:
            cs.append(hi_i)
        ivs.append(
            [(cs[i], cs[i + 1]) for i in range(0, len(cs), 2) if cs[i + 1] > cs[i]]
        )
    return ivs

def compute_cut_piece(
    surface: ParametricSurface3D, leaf_lower: _a, leaf_h: float, *,
    n_gauss: int = 6, n_extent_lines: int = 5, n_scan: int = 11,
    sample_spacing: float | None = None, min_points: int | None = None,
    sample_normals: _a | None = None,
) -> CutPieceGeometry:
    """Compute extents, reached faces, and Gauss quadrature on cut leaf ``K``."""
    lo, lh = np.asarray(leaf_lower, float).reshape(3), float(leaf_h)
    hi = lo + lh
    sp = 0.15 * lh if sample_spacing is None else float(sample_spacing)
    surface.ensure_samples(sp)
    st, sp_all = surface._sample_tree, surface._sample_points
    sc_all, suv = surface._sample_charts, surface._sample_params
    assert st is not None and sp_all is not None
    warm_fn: Any = None
    def _depth_fast(x: _a) -> _a:
        return surface.eval_inside_indicator(x, sample_spacing=sp)
    if surface.kind != "star":
        assert sc_all is not None and suv is not None
        if loc := st.query_ball_point(lo + 0.5 * lh, 1.6 * lh + 2.0 * sp):
            lt, lch, luv = cKDTree(sp_all[loc]), sc_all[loc], suv[loc]
            def _warm(x, ci, ui, vi):
                xa = np.atleast_2d(np.asarray(x, float))
                if ci is None or ui is None or vi is None:
                    nn = lt.query(xa)[1]
                    ch0, u0, v0 = lch[nn], luv[nn, 0], luv[nn, 1]
                else:
                    ch0, u0, v0 = ci, ui, vi
                uo, vo, jet = surface._newton_batch(xa, ch0, u0, v0, max_iter=8)
                nrm_j = surface.eval_normals_and_area(jet)[0]
                return np.sum((jet[:, 0] - xa) * nrm_j, 1), ch0, uo, vo
            warm_fn = _warm
            def _depth_fast(x: _a) -> _a:
                return _warm(x, None, None, None)[0]
    near_s = st.query_ball_point(lo + 0.5 * lh, 0.5 * math.sqrt(3) * lh + 2 * sp)
    near_n: _a | None = None
    if near_s:
        if sample_normals is not None and len(sample_normals) == len(sp_all):
            near_n = sample_normals[near_s]
        elif sc_all is not None and suv is not None:
            near_n = surface.eval_normals_and_area(
                surface.eval_jet(sc_all[near_s], suv[near_s, 0], suv[near_s, 1])
            )[0]
    def _mono(ax: int) -> bool:
        return bool(near_n is not None and len(near_n) and (
            float(near_n[:, ax].min()) > 0.35 or float(near_n[:, ax].max()) < -0.35
        ))
    ext = np.tile(np.array([math.inf, -math.inf]), (3, 1))
    ge = np.linspace(0.0, 1.0, n_extent_lines)
    ta_f, tb_f = (g.ravel() for g in np.meshgrid(ge, ge, indexing="ij"))
    for ax in range(3):
        ja, ka = (ax + 1) % 3, (ax + 2) % 3
        tr = np.stack([lo[ja] + lh * ta_f, lo[ka] + lh * tb_f], 1)
        for ri, rv in enumerate(_vectorized_line_intervals(
            _depth_fast, float(lo[ax]), float(hi[ax]), ax, tr,
            n_scan=min(n_scan, 3) if _mono(ax) else n_scan, warm_depth_fn=warm_fn,
        )):
            if rv:
                ext[ax] = [min(ext[ax, 0], rv[0][0]), max(ext[ax, 1], rv[-1][1])]
                for at, ct in ((ja, float(tr[ri, 0])), (ka, float(tr[ri, 1]))):
                    ext[at] = [min(ext[at, 0], ct), max(ext[at, 1], ct)]
    if near_s:
        sp_p = sp_all[near_s]
        in_l = np.all((sp_p >= lo - 1e-12 * lh) & (sp_p <= hi + 1e-12 * lh), 1)
        if in_l.any():
            ext[:, 0] = np.minimum(ext[:, 0], sp_p[in_l].min(0))
            ext[:, 1] = np.maximum(ext[:, 1], sp_p[in_l].max(0))
    if not np.isfinite(ext).all() or (ext[:, 1] < ext[:, 0]).any():
        ext = np.stack([lo + 0.5 * lh, lo + 0.5 * lh], 1)
    ext[:, 0], ext[:, 1] = np.maximum(ext[:, 0], lo), np.minimum(ext[:, 1], hi)
    reaches = np.stack(
        [ext[:, 0] <= lo + 1e-11 * lh, ext[:, 1] >= hi - 1e-11 * lh], 1
    )
    init_ctr = 0.5 * (ext[:, 0] + ext[:, 1])
    if surface.kind == "star":
        pg = init_ctr + 1e-5 * lh * np.vstack([np.eye(3), -np.eye(3)])
        vg = surface.eval_inside_indicator(pg, sample_spacing=sp)
        cut_ax = int(np.argmax(np.abs(vg[:3] - vg[3:])))
    elif near_n is not None and len(near_n) and float(
        np.linalg.norm(near_n.mean(0))
    ) > 0.5:
        cut_ax = int(np.argmax(np.abs(near_n.mean(0))))
    else:
        fc0 = surface.find_foot_points(init_ctr[None], sample_spacing=sp)
        cut_ax = int(np.argmax(np.abs(fc0.normal[0])))
    ja, ka = (cut_ax + 1) % 3, (cut_ax + 2) % 3
    q_scan = 2 if _mono(cut_ax) else n_scan
    hj, hk = 0.25 * (ext[ja, 1] - ext[ja, 0]), 0.25 * (ext[ka, 1] - ext[ka, 0])
    pts_o, wts_o = np.zeros((0, 3)), np.zeros(0)
    if min(hj, hk, float(ext[cut_ax, 1] - ext[cut_ax, 0])) > 1e-15 * lh:
        ords = [int(n_gauss), *(g for g in (8, 10, 12, 14) if g > int(n_gauss))]
        for ng in ords:
            g1, w1 = _cached_leggauss(ng)
            g2 = np.concatenate([1.0 + g1, 3.0 + g1])
            gj, gk = np.meshgrid(
                ext[ja, 0] + hj * g2, ext[ka, 0] + hk * g2, indexing="ij"
            )
            tq = np.stack([gj.ravel(), gk.ravel()], 1)
            tw = np.outer(np.tile(hj * w1, 2), np.tile(hk * w1, 2)).ravel()
            pch, wch = [], []
            for ri, ir in enumerate(_vectorized_line_intervals(
                _depth_fast, float(ext[cut_ax, 0]), float(ext[cut_ax, 1]), cut_ax,
                tq, n_scan=q_scan, warm_depth_fn=warm_fn,
            )):
                xj, xk, wjk = float(tq[ri, 0]), float(tq[ri, 1]), float(tw[ri])
                for ae, be in ir[:4]:
                    if (hse := 0.25 * (be - ae)) <= 0.0:
                        continue
                    ch = np.empty((len(g2), 3))
                    ch[:, cut_ax], ch[:, ja], ch[:, ka] = ae + hse * g2, xj, xk
                    pch.append(ch)
                    wch.append(wjk * np.tile(hse * w1, 2))
            pts_o = np.concatenate(pch) if pch else np.zeros((0, 3))
            wts_o = np.concatenate(wch) if wch else np.zeros(0)
            if min_points is None or float(wts_o.sum()) <= 0 or len(pts_o) >= int(
                min_points
            ):
                break
    vol = float(np.sum(wts_o))
    ctr = (wts_o @ pts_o) / vol if (vol > 0.0 and len(pts_o)) else init_ctr
    fc = surface.find_foot_points(ctr[None], sample_spacing=sp)
    sh_m, nrm = surface.shape_operator(
        int(fc.chart[0]), float(fc.params[0, 0]), float(fc.params[0, 1])
    )
    rk = (3.0 * max(vol, 0.0) / (4.0 * math.pi)) ** (1.0 / 3.0)
    w_k = math.sqrt(rk / (4.0 * math.pi)) if vol > 0.0 else 0.0
    return CutPieceGeometry(
        lo, lh, ext, reaches, pts_o, wts_o, vol, vol / (lh**3), ctr,
        fc.foot[0].copy(), nrm, sh_m, w_k,
    )

def _candidate_box_bounds(
    piece: CutPieceGeometry, sides_in_h: tuple[float, float, float],
) -> tuple[_a, _a]:
    return _candidate_box_bounds_core(
        piece.normal, piece.reaches, piece.extent,
        piece.leaf_lower, piece.leaf_h, sides_in_h,
    )

def _certify_simple_connectivity(
    piece: CutPieceGeometry, box_lo: _a, box_hi: _a,
    surface: ParametricSurface3D, sample_normals: _a, inside_fn: Callable[[_a], _a],
) -> bool:
    st, sp_all = surface._sample_tree, surface._sample_points
    if st is None or sp_all is None or len(sample_normals) != len(sp_all):
        return False
    h, sp, n0 = piece.leaf_h, surface._sample_spacing, piece.normal
    cax = int(np.argmax(np.abs(n0)))
    sgn = 1.0 if float(n0[cax]) >= 0.0 else -1.0
    if not math.isfinite(sp) or sp <= 0.0 or abs(float(n0[cax])) < 0.5:
        return False
    rad = 0.5 * float(np.linalg.norm(box_hi - box_lo)) + max(0.25 * h, 2.0 * sp)
    if not (s_ids := st.query_ball_point(0.5 * (box_lo + box_hi), rad)):
        return False
    nl = sample_normals[s_ids]
    if float(np.min(nl @ n0)) <= 0.55 or float(np.min(sgn * nl[:, cax])) <= 0.30:
        return False
    f_c, pad = float(box_lo[cax] if sgn > 0 else box_hi[cax]), 2.0 * sp
    ja, ka, sp_p = (cax + 1) % 3, (cax + 2) % 3, sp_all[s_ids]
    in_t = (
        (sp_p[:, ja] >= box_lo[ja] - pad) & (sp_p[:, ja] <= box_hi[ja] + pad)
        & (sp_p[:, ka] >= box_lo[ka] - pad) & (sp_p[:, ka] <= box_hi[ka] + pad)
    )
    if in_t.any() and float(np.min(sgn * (sp_p[in_t, cax] - f_c))) <= max(
        pad, 0.08 * h
    ):
        return False
    fp = np.empty((5, 3))
    j0, j1, k0, k1 = box_lo[ja], box_hi[ja], box_lo[ka], box_hi[ka]
    fp[:, cax], fp[:, ja], fp[:, ka] = (
        f_c, [j0, j0, j1, j1, 0.5 * (j0 + j1)], [k0, k1, k0, k1, 0.5 * (k0 + k1)]
    )
    return bool(np.all(_is_in(inside_fn, fp)))

def filter_connected_samples(
    samples: _a, piece: CutPieceGeometry, inside_fn: Callable[[_a], _a], *,
    neighbours: int = 12, probes: int = 7,
    surface: ParametricSurface3D | None = None,
    sample_normals: _a | None = None, box_bounds: tuple[_a, _a] | None = None,
    fast_bypass: bool = True,
) -> tuple[_a, bool]:
    """Return ``(keep_mask, is_split)`` of *samples* connected to *piece*."""
    pts = np.atleast_2d(np.asarray(samples, float))
    n = len(pts)
    if n < 2 or (
        fast_bypass and surface is not None and sample_normals is not None
        and box_bounds is not None and _certify_simple_connectivity(
            piece, box_bounds[0], box_bounds[1], surface, sample_normals, inside_fn
        )
    ):
        return np.ones(n, bool), False
    nbrs = np.asarray(
        cKDTree(pts).query(pts, k=min(int(neighbours) + 1, n))[1], _i64
    )[:, 1:]
    np_ = int(probes)
    tv = np.arange(1, np_ + 1, dtype=float)[None, :, None] / float(np_ + 1)
    def _probe(ep: _a) -> _a:
        if len(ep) == 0:
            return ep
        seg = pts[ep[:, 0], None] + tv * (pts[ep[:, 1], None] - pts[ep[:, 0], None])
        return ep[_is_in(inside_fn, seg.reshape(-1, 3)).reshape(len(ep), np_).all(1)]
    def _dedup(ns: _a) -> _a:
        rp = np.sort(np.stack(
            [np.repeat(np.arange(n, dtype=_i64), ns.shape[1]), ns.ravel()], 1
        ), 1)
        return rp[np.unique(rp[:, 0] * n + rp[:, 1], return_index=True)[1]]
    def _cc(e: _a) -> tuple[int, _a]:
        if len(e) == 0:
            return n, np.arange(n, dtype=_i64)
        mat = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), (n, n))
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
    if (own := np.all((pts >= lo[None]) & (pts <= hi[None]), 1)).any():
        cnts = np.bincount(labels[own])
        sc = np.sort(cnts)
        spl = (int(sc[-2]) if len(sc) > 1 else 0) > 0.02 * int(own.sum())
        return labels == int(np.argmax(cnts)), bool(spl)
    nc = int(np.argmin(np.sum((pts - piece.centroid[None]) ** 2, 1)))
    return labels == int(labels[nc]), False
