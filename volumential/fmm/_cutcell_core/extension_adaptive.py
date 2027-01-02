# SPDX-License-Identifier: MIT
"""Adaptive 2:1 balanced octree local cut-cell extension."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy import int64 as _i64, ndarray as _a
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree as cKDTree

from . import basis as _cb, cut_sampling as _cs, extension_grid as _eg
from .geometry import ParametricSurface3D
from .local_fit import _fit_single_cut_leaf
from volumential.mesh import _uniform_boxes as _ub


class BalancedOctree3D:
    """2:1 face/edge/corner-balanced adaptive octree on ``[-1, 1]^3``."""

    def __init__(self, base_level: int = 3) -> None:
        if base_level < 1:
            raise ValueError("base_level must be at least 1")
        n = 1 << int(base_level)
        self.levels = np.full(n**3, int(base_level), _i64)
        self.ijk = _cb._grid_3d(np.arange(n, dtype=_i64))
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self.h = 2.0 / (2.0**self.levels)
        self.lower = -1.0 + self.h[:, None] * self.ijk
        self.centers = self.lower + 0.5 * self.h[:, None]
        self._leaf_map = {
            (int(lv), int(c[0]), int(c[1]), int(c[2])): i
            for i, (lv, c) in enumerate(zip(self.levels, self.ijk, strict=True))
        }

    @property
    def n_leaves(self) -> int:
        """Total number of octree leaves."""
        return len(self.levels)

    def _violations(self) -> _a:
        must = np.zeros(self.n_leaves, bool)
        for lf in range(int(self.levels.max()), 1, -1):
            if len(fids := np.flatnonzero(self.levels == lf)) == 0:
                continue
            for lc in range(lf - 2, 0, -1):
                anc = np.unique(self.ijk[fids] >> (lf - lc), axis=0)
                cand = (anc[:, None] + _eg._NEIGHBOR_OFFSETS_27[None]).reshape(-1, 3)
                for cx, cy, cz in cand[np.all((cand >= 0) & (cand < (1 << lc)), 1)]:
                    if (
                        hit := self._leaf_map.get((lc, int(cx), int(cy), int(cz)))
                    ) is not None:
                        must[hit] = True
        return must

    def is_2to1_balanced(self) -> bool:
        """Return ``True`` if every touching leaf pair differs by at most 1 level."""
        return not bool(self._violations().any())

    def refine_and_balance(self, refine_mask: _a) -> int:
        """Refine marked leaves and restore strict 2:1 face/edge/corner balance."""
        cur, n_splits = np.asarray(refine_mask, bool).reshape(self.n_leaves), 0
        while True:
            if len(sids := np.flatnonzero(cur)):
                n_splits += len(sids)
                kp = np.flatnonzero(~cur)
                kids = (self.ijk[sids] * 2)[:, None] + _eg._OCT_CHILD_OFFS[None]
                self.levels = np.concatenate(
                    [self.levels[kp], np.repeat(self.levels[sids] + 1, 8)]
                )
                self.ijk = np.concatenate([self.ijk[kp], kids.reshape(-1, 3)])
                self._rebuild_index()
            if not (cur := self._violations()).any():
                return n_splits

    def leaf_neighbors(self, leaf_idx: int) -> _a:
        """Return indices of all leaves touching *leaf_idx*."""
        lo, h0 = self.lower[leaf_idx], self.h[leaf_idx]
        hi, eps = lo + h0, 1e-12 * h0
        ok = (self.lower <= hi + eps) & (self.lower + self.h[:, None] >= lo - eps)
        touch = np.all(ok, 1)
        touch[leaf_idx] = False
        return np.flatnonzero(touch)

@dataclass(frozen=True)
class AdaptiveExtensionResult:
    """Output of :class:`AdaptiveCutCellExtension` on a 2:1 balanced octree."""

    tree: BalancedOctree3D
    density_filled: _a
    leaf_lower: _a
    leaf_h: _a
    leaf_levels: _a
    inner_ids: _a
    cut_ids: _a
    outside_ids: _a
    chosen_lender: _a
    chosen_degree: _a
    leaf_eta_total: _a
    eta_abs: float
    max_sprime_used: float
    n_passes: int
    n_borrowed_leaves: int
    is_balanced: bool

class AdaptiveCutCellExtension:
    """Adaptive 2:1 balanced octree local cut-cell extension (Section 12)."""

    def __init__(
        self, surface: ParametricSurface3D, *, base_level: int = 3,
        max_level: int = 6, outside_layer_width: float = 1.5,
        lender_search_limit: float = _cb._LENDER_SEARCH_LIMIT,
        piece_gauss_order: int = 6,
    ) -> None:
        self.surface = surface
        self.base_level, self.max_level = int(base_level), int(max_level)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.piece_gauss_order = int(piece_gauss_order)

    def _classify(self, tree: BalancedOctree3D):
        min_h = float(np.min(tree.h))
        sp = 0.15 * min_h
        self.surface.ensure_samples(sp)
        cd = self.surface.find_foot_points(tree.centers, sample_spacing=sp).depth
        cls = np.where(cd > 0.0, 2, 0).astype(np.int8)
        near = np.flatnonzero(np.abs(cd) < (0.5 * math.sqrt(3) + 1e-9) * tree.h)
        ins_m = np.repeat((cls == 2)[:, None], _ub.NODES_PER_BOX, 1)
        st, sp_p = self.surface._sample_tree, self.surface._sample_points
        assert st is not None and sp_p is not None
        has_w = np.zeros(tree.n_leaves, bool)
        if len(near):
            balls = st.query_ball_point(
                tree.centers[near], 0.5 * math.sqrt(3) * tree.h[near] + sp
            )
            for i, c in zip(near, balls, strict=True):
                if c:
                    lo, hi = tree.lower[i], tree.lower[i] + float(tree.h[i])
                    sc = sp_p[c]
                    ok = (sc >= lo - 1e-12) & (sc <= hi + 1e-12)
                    has_w[i] = bool(ok.all(1).any())
        bs = _eg._classify_near_boxes(
            tree.lower, tree.h, near, has_w,
            lambda p: self.surface.eval_inside_indicator(p, sample_spacing=sp),
            cls, ins_m, max(float(np.max(cd)), 0.5 * min_h), chunk=128,
        )
        return cls, ins_m, np.flatnonzero(cls == 2), np.flatnonzero(cls == 1), bs

    def _query_nodes(
        self, tree: BalancedOctree3D, act_ids: _a, act_in: _a,
        pc: _cs.CutPieceGeometry, blo: _a, bhi: _a,
    ) -> tuple[_a, _a]:
        lo_a, h_a, h_t = tree.lower[act_ids], tree.h[act_ids], pc.leaf_h
        ov = (lo_a <= bhi[None]) & (lo_a + h_a[:, None] >= blo[None])
        idx_p, xyz_p = [], []
        for r in np.flatnonzero(np.all(ov, 1)):
            if not act_in[r].any():
                continue
            pts = lo_a[r][None] + float(h_a[r]) * _ub.BOX_NODES
            in_b = np.all((pts >= blo[None]) & (pts <= bhi[None]), 1)
            if len(loc := np.flatnonzero(act_in[r] & in_b)) == 0:
                continue
            if (rat := h_t / float(h_a[r])) > 1.5:
                loc = loc[:: max(1, round(rat**3))]
            idx_p.append(int(r) * _ub.NODES_PER_BOX + loc)
            xyz_p.append(pts[loc])
        if not idx_p:
            return np.zeros(0, _i64), np.zeros((0, 3))
        ai, ax = np.concatenate(idx_p), np.concatenate(xyz_p, 0)
        if len(ax) > 1:
            vi = np.floor((ax - ax.min(0)[None]) / (0.25 * h_t)).astype(_i64)
            occ = np.zeros(tuple(int(vi[:, a].max()) + 1 for a in range(3)), bool)
            occ[tuple(vi.T)] = True
            lbl = ndimage_label(occ, np.ones((3, 3, 3), np.int8))
            assert isinstance(lbl, tuple)
            if int(lbl[1]) > 1:
                vl = np.asarray(lbl[0], _i64)
                nc = int(np.argmin(np.sum((ax - pc.centroid[None]) ** 2, 1)))
                kp = vl[tuple(vi.T)] == int(vl[tuple(vi[nc])])
                ai, ax = ai[kp], ax[kp]
        return ai, ax

    def fit_and_extend(
        self, rhs_fn: Callable[[_a], _a], *, tau_eta: float = 3e-9,
        potential_scale_m: float = 1.0, max_passes: int = 5,
        lender_mode: Literal["lender", "none"] = "lender", noise_eps: float = 0.0,
        noise_seed: int = 79, enforce_sprime_on_select: bool = True,
        initial_refine_fn: Callable[[BalancedOctree3D], _a] | None = None,
        workers: int = 1,
    ) -> AdaptiveExtensionResult:
        """Build an adapted 2:1 balanced octree and extend *rhs_fn*."""
        tree, ml = BalancedOctree3D(self.base_level), self.max_level
        olw, srf = self.outside_layer_width, self.surface
        if (
            initial_refine_fn is not None
            and (im := np.asarray(initial_refine_fn(tree), bool)).any()
        ):
            tree.refine_and_balance(im)
        for p_idx in range(max_passes):
            for step in range(ml + 1):
                cls, ins_all, in_ids, cut_ids, bscale = self._classify(tree)
                if len(cut_ids) == 0 or step == ml:
                    break
                o0 = np.flatnonzero(cls == 0)
                ds, nc = cKDTree(tree.centers[cut_ids]).query(tree.centers[o0])
                nh = tree.h[cut_ids[nc]]
                lim = (olw + math.sqrt(3)) * np.maximum(tree.h[o0], nh)
                sp = (ds < lim) & (tree.h[o0] > nh * 1.01) & (tree.levels[o0] < ml)
                if not sp.any():
                    break
                m = np.zeros(tree.n_leaves, bool)
                m[o0[sp]] = True
                tree.refine_and_balance(m)
            lo, th, lv = tree.lower, tree.h, tree.levels
            act_ids = np.concatenate([in_ids, cut_ids])
            act_in, n_in, n_cut = ins_all[act_ids], len(in_ids), len(cut_ids)
            f_act = _eg._sample_active_nodes(
                lo[act_ids], th[act_ids], act_in, rhs_fn, noise_eps, noise_seed
            )
            f_flat, sp_min = f_act.reshape(-1), 0.15 * float(np.min(th))
            built = _cb._map_parallel(
                lambda k, _c=cut_ids, _a=act_ids, _ai=act_in, _ni=n_in, _bs=bscale,
                _sp=sp_min, _lo=lo, _th=th: (
                    pc := _cs.compute_cut_piece(
                        srf, _lo[int(_c[k])], float(_th[int(_c[k])]),
                        n_gauss=self.piece_gauss_order, sample_spacing=_sp,
                    ),
                    _fit_single_cut_leaf(
                        k, pc,
                        lambda b0, b1, _pc=pc: self._query_nodes(
                            tree, _a, _ai, _pc, b0, b1
                        ),
                        _lo[int(_c[k])][None]
                        + float(_th[int(_c[k])]) * _ub.BOX_NODES[~_ai[_ni + k]],
                        _bs, enforce_sprime_on_select=enforce_sprime_on_select,
                    ),
                ),
                range(n_cut), workers,
            )
            pieces, fits = [b[0] for b in built], [b[1] for b in built]
            shares = np.array([p.share for p in pieces])
            fit_ids = [k for k, fk in enumerate(fits) if fk is not None]
            d_l, a_l, sig_a, sw_a, own_deg, own_eta, own_drop = (
                _eg._solve_cut_fits_common(fits, f_flat, fit_ids, 1)
            )
            no_fit = np.array([fk is None for fk in fits], bool)
            leaf_eta = np.where(no_fit, math.inf, own_eta + own_drop)
            in_eta = np.array([
                _cb._estimate_inner_leaf_eta(f_act[i : i + 1], float(th[in_ids[i]]))
                for i in range(n_in)
            ])
            tau = float(tau_eta) * max(float(potential_scale_m), 1e-30)
            ref = np.zeros(tree.n_leaves, bool)
            ref[in_ids[(in_eta > tau) & (lv[in_ids] < ml)]] = 1
            ref[cut_ids[(no_fit | (leaf_eta > tau)) & (lv[cut_ids] < ml)]] = 1
            if ref.any() and p_idx < max_passes - 1:
                tree.refine_and_balance(ref)
                continue
            o_all = np.flatnonzero(cls == 0)
            if len(o_all):
                d_o, c_o = cKDTree(tree.centers[cut_ids]).query(tree.centers[o_all])
                rad = (olw + 0.5 * math.sqrt(3)) * np.maximum(
                    th[o_all], th[cut_ids[c_o]]
                )
                ko = np.array([
                    d_o[i] < rad[i]
                    or bool((cls[tree.leaf_neighbors(int(oid))] > 0).any())
                    for i, oid in enumerate(o_all)
                ], bool)
                out_ids, don = o_all[ko], np.asarray(c_o, _i64)[ko]
            else:
                out_ids = don = np.zeros(0, _i64)
            layer_don = np.concatenate([np.arange(n_cut, dtype=_i64), don])
            ch_len, ch_deg = np.arange(n_cut, dtype=_i64), own_deg.copy()
            if lender_mode == "lender":
                l2c = np.full(tree.n_leaves, -1, _i64)
                l2c[cut_ids] = np.arange(n_cut, dtype=_i64)
                all_lids = np.concatenate([cut_ids, out_ids])
                for k in (
                    int(kr) for kr in np.flatnonzero(
                        (shares < self.lender_search_limit) | no_fit
                    )
                ):
                    lid, h_k = int(cut_ids[k]), float(th[int(cut_ids[k])])
                    cands = ([k] if fits[k] is not None else []) + sorted(
                        int(l2c[nl]) for nl in tree.leaf_neighbors(lid)
                        if l2c[nl] >= 0 and fits[int(l2c[nl])] is not None
                    )
                    if not cands:
                        continue
                    cl = all_lids[np.flatnonzero(layer_don == k)]
                    z_o, d_oo = _eg._sample_outside_reach_pts(
                        srf, lo[cl], th[cl], h_k, sp_min
                    )
                    rch = _eg._compute_lender_reach(
                        k, lo[lid], h_k, pieces[k], z_o, d_oo, cands, fits
                    )
                    ch_len[k], ch_deg[k], _ = _eg.select_lender_and_degree(
                        rch, a_l, sig_a, sw_a
                    )
            fids = np.concatenate([in_ids, cut_ids, out_ids])
            dens = np.zeros((len(fids), _ub.NODES_PER_BOX))
            dens[:n_in] = f_act[:n_in]
            _eg._fill_layer_density(
                dens, n_in, n_cut, layer_don, fits, d_l,
                ch_len, ch_deg, lo[fids], th[fids],
            )
            fin = leaf_eta[np.isfinite(leaf_eta)]
            eta_abs = max(
                float(fin.max()) if len(fin) else 0.0,
                float(in_eta.max()) if len(in_eta) else 0.0,
            )
            return AdaptiveExtensionResult(
                tree, dens, lo[fids].copy(), th[fids].copy(), lv[fids].copy(),
                in_ids, cut_ids, out_ids, ch_len, ch_deg, leaf_eta, eta_abs,
                _eg._max_sprime_used(fits, ch_len, ch_deg), p_idx + 1,
                int(np.sum(ch_len != np.arange(n_cut))), tree.is_2to1_balanced(),
            )
        raise RuntimeError("adaptive extension loop terminated unexpectedly")
