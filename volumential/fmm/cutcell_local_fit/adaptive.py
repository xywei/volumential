# SPDX-License-Identifier: MIT
"""Adaptive 2:1 balanced octree and local cut-cell polynomial extension."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _LENDER_SEARCH_LIMIT,
    _NEIGHBOR_OFFSETS_26,
    _estimate_inner_leaf_eta,
    _map_parallel,
)
from volumential.fmm.cutcell_local_fit._extension_setup import (
    _classify_near_boxes,
    _compute_lender_reach,
    _fill_layer_density,
    _max_sprime_used,
    _sample_active_nodes,
    _sample_outside_reach_pts,
    _solve_cut_fits_common,
    select_lender_and_degree,
)
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutPieceGeometry,
    _fit_single_cut_leaf,
    compute_cut_piece,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
)


_OCT_CHILD_OFFS = np.array(
    [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.int64
)
_NEIGHBOR_OFFSETS_27 = np.vstack([np.zeros((1, 3), np.int64), _NEIGHBOR_OFFSETS_26])


class BalancedOctree3D:
    """2:1 face/edge/corner-balanced adaptive octree on ``[-1, 1]^3``."""

    def __init__(self, base_level: int = 3) -> None:
        if base_level < 1:
            raise ValueError("base_level must be at least 1")
        n = 1 << int(base_level)
        g = np.arange(n, dtype=np.int64)
        gi, gj, gk = np.meshgrid(g, g, g, indexing="ij")
        self.levels = np.full(n**3, int(base_level), dtype=np.int64)
        self.ijk = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self.h = 2.0 / (2.0**self.levels)
        self.lower = -1.0 + self.h[:, None] * self.ijk
        self.centers = self.lower + 0.5 * self.h[:, None]
        self._leaf_map = {
            (int(self.levels[i]), int(self.ijk[i, 0]),
             int(self.ijk[i, 1]), int(self.ijk[i, 2])): i
            for i in range(len(self.levels))
        }

    @property
    def n_leaves(self) -> int:
        """Total number of octree leaves."""
        return len(self.levels)

    def _has_finer_neighbor_violation(self) -> np.ndarray:
        must_split = np.zeros(self.n_leaves, dtype=bool)
        for l_fine in range(int(self.levels.max()), 1, -1):
            if len(fine_ids := np.flatnonzero(self.levels == l_fine)) == 0:
                continue
            for l_coarse in range(l_fine - 2, 0, -1):
                anc = np.unique(self.ijk[fine_ids] >> (l_fine - l_coarse), axis=0)
                lim = 1 << l_coarse
                cand = (
                    anc[:, None, :] + _NEIGHBOR_OFFSETS_27[None, :, :]
                ).reshape(-1, 3)
                for cx, cy, cz in cand[np.all((cand >= 0) & (cand < lim), axis=1)]:
                    hit = self._leaf_map.get((l_coarse, int(cx), int(cy), int(cz)))
                    if hit is not None:
                        must_split[hit] = True
        return must_split

    def is_2to1_balanced(self) -> bool:
        """Return ``True`` if every touching leaf pair differs by at most 1 level."""
        return not bool(self._has_finer_neighbor_violation().any())

    def _split_mask_once(self, mask: np.ndarray) -> None:
        if len(split_ids := np.flatnonzero(mask)) == 0:
            return
        keep_ids = np.flatnonzero(~mask)
        self.levels = np.concatenate([
            self.levels[keep_ids], np.repeat(self.levels[split_ids] + 1, 8)
        ])
        kids = (
            (self.ijk[split_ids] * 2)[:, None, :] + _OCT_CHILD_OFFS[None, :, :]
        ).reshape(-1, 3)
        self.ijk = np.concatenate([self.ijk[keep_ids], kids])
        self._rebuild_index()

    def refine_and_balance(self, refine_mask: np.ndarray) -> int:
        """Refine marked leaves and restore strict 2:1 face/edge/corner balance."""
        mask = np.asarray(refine_mask, dtype=bool).reshape(self.n_leaves)
        n_splits = 0
        if mask.any():
            n_splits += int(mask.sum())
            self._split_mask_once(mask)
        while (viol := self._has_finer_neighbor_violation()).any():
            n_splits += int(viol.sum())
            self._split_mask_once(viol)
        return n_splits

    def leaf_neighbors(self, leaf_idx: int) -> np.ndarray:
        """Return indices of all leaves touching *leaf_idx*."""
        lo, hi = self.lower[leaf_idx], self.lower[leaf_idx] + self.h[leaf_idx]
        eps = 1e-12 * self.h[leaf_idx]
        touch = np.all(
            (self.lower <= hi[None, :] + eps)
            & (self.lower + self.h[:, None] >= lo[None, :] - eps),
            axis=1,
        )
        touch[leaf_idx] = False
        return np.flatnonzero(touch)


@dataclass(frozen=True)
class AdaptiveExtensionResult:
    """Output of :class:`AdaptiveCutCellExtension` on a 2:1 balanced octree."""

    tree: BalancedOctree3D
    density_filled: np.ndarray
    leaf_lower: np.ndarray
    leaf_h: np.ndarray
    leaf_levels: np.ndarray
    inner_ids: np.ndarray
    cut_ids: np.ndarray
    outside_ids: np.ndarray
    chosen_lender: np.ndarray
    chosen_degree: np.ndarray
    leaf_eta_total: np.ndarray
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
        lender_search_limit: float = _LENDER_SEARCH_LIMIT,
        piece_gauss_order: int = 6,
    ) -> None:
        self.surface = surface
        self.base_level, self.max_level = int(base_level), int(max_level)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.piece_gauss_order = int(piece_gauss_order)

    def _classify_tree(self, tree: BalancedOctree3D):
        min_h = float(np.min(tree.h))
        sp = 0.15 * min_h
        self.surface.ensure_samples(sp)
        c_depth = self.surface.find_foot_points(
            tree.centers, sample_spacing=sp
        ).depth
        cls = np.where(c_depth > 0.0, 2, 0).astype(np.int8)
        near = np.flatnonzero(
            np.abs(c_depth) < (0.5 * math.sqrt(3.0) + 1e-9) * tree.h
        )
        inside_m = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
        assert self.surface._sample_points is not None
        s_pts = self.surface._sample_points
        has_wall, s_tree = np.zeros(tree.n_leaves, dtype=bool), cKDTree(s_pts)
        for idx in near:
            lo, hv = tree.lower[idx], float(tree.h[idx])
            cand = s_tree.query_ball_point(
                tree.centers[idx], 0.5 * math.sqrt(3.0) * hv + sp
            )
            if cand and np.any(
                np.all(
                    (s_pts[cand] >= lo - 1e-12) & (s_pts[cand] <= lo + hv + 1e-12),
                    axis=1,
                )
            ):
                has_wall[idx] = True
        bs = _classify_near_boxes(
            tree.lower, tree.h, near, has_wall,
            lambda p: self.surface.eval_inside_indicator(p, sample_spacing=sp),
            cls, inside_m, max(float(np.max(c_depth)), 0.5 * min_h), chunk=128,
        )
        return cls, inside_m, np.flatnonzero(cls == 2), np.flatnonzero(cls == 1), bs

    def _refine_outside_layer(self, tree: BalancedOctree3D) -> None:
        for _ in range(self.max_level):
            cls, _, _, cut_ids, _ = self._classify_tree(tree)
            if len(cut_ids) == 0:
                return
            out_ids = np.flatnonzero(cls == 0)
            dists, near_c = cKDTree(tree.centers[cut_ids]).query(
                tree.centers[out_ids]
            )
            near_h = tree.h[cut_ids[near_c]]
            lim = (self.outside_layer_width + math.sqrt(3.0)) * np.maximum(
                tree.h[out_ids], near_h
            )
            split_o = (
                (dists < lim) & (tree.h[out_ids] > near_h * 1.01)
                & (tree.levels[out_ids] < self.max_level)
            )
            if not split_o.any():
                return
            m = np.zeros(tree.n_leaves, dtype=bool)
            m[out_ids[split_o]] = True
            tree.refine_and_balance(m)

    def _query_thinned_connected_nodes(
        self, tree: BalancedOctree3D, active_ids: np.ndarray,
        active_inside: np.ndarray, piece: CutPieceGeometry,
        box_lo: np.ndarray, box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo_a, h_a = tree.lower[active_ids], tree.h[active_ids]
        ov = (lo_a <= box_hi[None, :]) & (lo_a + h_a[:, None] >= box_lo[None, :])
        idx_p, xyz_p, h_t = [], [], piece.leaf_h
        for row in np.flatnonzero(np.all(ov, axis=1)):
            if not active_inside[row].any():
                continue
            pts = lo_a[row][None, :] + float(h_a[row]) * _BOX_NODES
            in_b = np.all(
                (pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1
            )
            loc = np.flatnonzero(active_inside[row] & in_b)
            if len(loc) == 0:
                continue
            if (ratio := h_t / float(h_a[row])) > 1.5:
                loc = loc[:: max(1, round(ratio**3))]
            idx_p.append(int(row) * _NODES_PER_BOX + loc)
            xyz_p.append(pts[loc])
        if not idx_p:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        all_idx, all_xyz = np.concatenate(idx_p), np.concatenate(xyz_p, axis=0)
        if len(all_xyz) > 1:
            v_ijk = np.floor(
                (all_xyz - all_xyz.min(axis=0)[None, :]) / (0.25 * h_t)
            ).astype(np.int64)
            occ = np.zeros(
                tuple(int(v_ijk[:, a].max()) + 1 for a in range(3)), dtype=bool
            )
            occ[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]] = True
            lbl_res = ndimage_label(occ, np.ones((3, 3, 3), dtype=np.int8))
            assert isinstance(lbl_res, tuple)
            if int(lbl_res[1]) > 1:
                v_lbl = np.asarray(lbl_res[0], dtype=np.int64)
                d2_c = np.sum((all_xyz - piece.centroid[None, :]) ** 2, axis=1)
                nc = int(np.argmin(d2_c))
                tl = int(v_lbl[v_ijk[nc, 0], v_ijk[nc, 1], v_ijk[nc, 2]])
                keep = v_lbl[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]] == tl
                all_idx, all_xyz = all_idx[keep], all_xyz[keep]
        return all_idx, all_xyz

    def fit_and_extend(
        self, rhs_fn: Callable[[np.ndarray], np.ndarray], *,
        tau_eta: float = 3.0e-9, potential_scale_m: float = 1.0,
        max_passes: int = 5, lender_mode: Literal["lender", "none"] = "lender",
        noise_eps: float = 0.0, noise_seed: int = 79,
        enforce_sprime_on_select: bool = True,
        initial_refine_fn: Callable[[BalancedOctree3D], np.ndarray] | None = None,
        workers: int = 1,
    ) -> AdaptiveExtensionResult:
        """Build an adapted 2:1 balanced octree and extend *rhs_fn*."""
        tree = BalancedOctree3D(base_level=self.base_level)
        if (
            initial_refine_fn is not None
            and (init_m := np.asarray(initial_refine_fn(tree), bool)).any()
        ):
            tree.refine_and_balance(init_m)

        for p_idx in range(max_passes):
            self._refine_outside_layer(tree)
            cls, inside_all, inner_ids, cut_ids, body_scale = self._classify_tree(
                tree
            )
            active_ids = np.concatenate([inner_ids, cut_ids])
            active_inside = inside_all[active_ids]
            n_inner, n_cut = len(inner_ids), len(cut_ids)
            f_act = _sample_active_nodes(
                tree.lower[active_ids], tree.h[active_ids],
                active_inside, rhs_fn, noise_eps, noise_seed,
            )
            f_flat, sp_min = f_act.reshape(-1), 0.15 * float(np.min(tree.h))

            def _build_cut(
                k: int, _c=cut_ids, _a=active_ids, _ai=active_inside,
                _ni=n_inner, _bs=body_scale, _sp=sp_min,
            ):
                lid = int(_c[k])
                lo_k, h_k = tree.lower[lid], float(tree.h[lid])
                piece = compute_cut_piece(
                    self.surface, lo_k, h_k,
                    n_gauss=self.piece_gauss_order, sample_spacing=_sp,
                )
                return piece, _fit_single_cut_leaf(
                    k, piece,
                    lambda bl, bh: self._query_thinned_connected_nodes(
                        tree, _a, _ai, piece, bl, bh
                    ),
                    lo_k[None, :] + h_k * _BOX_NODES[~_ai[_ni + k]], _bs,
                    enforce_sprime_on_select=enforce_sprime_on_select,
                )

            built_c = _map_parallel(_build_cut, range(n_cut), workers)
            pieces, fits = [it[0] for it in built_c], [it[1] for it in built_c]
            shares = np.array([p.share for p in pieces])
            fit_ids = [k for k, fk in enumerate(fits) if fk is not None]
            d_list, a_list, sig_a, sw_a, own_deg, own_eta, own_drop = (
                _solve_cut_fits_common(fits, f_flat, fit_ids, 1)
            )
            leaf_eta = own_eta + own_drop
            for k, fk in enumerate(fits):
                if fk is None:
                    leaf_eta[k] = math.inf
            inner_eta = np.array([
                _estimate_inner_leaf_eta(
                    f_act[i : i + 1], float(tree.h[inner_ids[i]])
                )
                for i in range(n_inner)
            ])
            tau_abs = float(tau_eta) * max(float(potential_scale_m), 1e-30)
            ref_m = np.zeros(tree.n_leaves, dtype=bool)
            ref_m[inner_ids[
                (inner_eta > tau_abs) & (tree.levels[inner_ids] < self.max_level)
            ]] = True
            bad_c = np.array([f is None for f in fits], bool) | (leaf_eta > tau_abs)
            ref_m[cut_ids[bad_c & (tree.levels[cut_ids] < self.max_level)]] = True
            if ref_m.any() and p_idx < max_passes - 1:
                tree.refine_and_balance(ref_m)
                continue

            cut_tree = cKDTree(tree.centers[cut_ids])
            out_ids_l, out_don_l = [], []
            for oid in np.flatnonzero(cls == 0):
                d_c, c_loc = cut_tree.query(tree.centers[oid])
                rad_o = (self.outside_layer_width + 0.5 * math.sqrt(3.0)) * max(
                    float(tree.h[oid]), float(tree.h[cut_ids[c_loc]])
                )
                if d_c < rad_o or bool(
                    np.any(cls[tree.leaf_neighbors(int(oid))] > 0)
                ):
                    out_ids_l.append(int(oid))
                    out_don_l.append(int(c_loc))
            out_ids = np.asarray(out_ids_l, dtype=np.int64)
            layer_donor = np.concatenate([
                np.arange(n_cut, dtype=np.int64),
                np.asarray(out_don_l, dtype=np.int64),
            ])
            chosen_lender = np.arange(n_cut, dtype=np.int64)
            chosen_degree = own_deg.copy()
            if lender_mode == "lender":
                l2c = np.full(tree.n_leaves, -1, dtype=np.int64)
                l2c[cut_ids] = np.arange(n_cut, dtype=np.int64)
                all_lids = np.concatenate([cut_ids, out_ids])
                tiny_m = (shares < self.lender_search_limit) | np.array(
                    [f is None for f in fits], bool
                )
                for k in (int(kr) for kr in np.flatnonzero(tiny_m)):
                    lid, h_k = int(cut_ids[k]), float(tree.h[int(cut_ids[k])])
                    cands = ([k] if fits[k] is not None else []) + sorted(
                        int(l2c[nl]) for nl in tree.leaf_neighbors(lid)
                        if l2c[nl] >= 0 and fits[int(l2c[nl])] is not None
                    )
                    if not cands:
                        continue
                    clids = all_lids[np.flatnonzero(layer_donor == k)]
                    z_o, d_o = _sample_outside_reach_pts(
                        self.surface, tree.lower[clids], tree.h[clids], h_k, sp_min
                    )
                    reach = _compute_lender_reach(
                        k, tree.lower[lid], h_k, pieces[k], z_o, d_o, cands, fits
                    )
                    chosen_lender[k], chosen_degree[k], _ = select_lender_and_degree(
                        reach, a_list, sig_a, sw_a
                    )

            filled_ids = np.concatenate([inner_ids, cut_ids, out_ids])
            density = np.zeros((len(filled_ids), _NODES_PER_BOX), dtype=np.float64)
            density[:n_inner] = f_act[:n_inner]
            _fill_layer_density(
                density, n_inner, n_cut, layer_donor, fits, d_list,
                chosen_lender, chosen_degree,
                tree.lower[filled_ids], tree.h[filled_ids],
            )
            fin_eta = leaf_eta[np.isfinite(leaf_eta)]
            eta_abs = max(
                float(fin_eta.max()) if len(fin_eta) else 0.0,
                float(inner_eta.max()) if len(inner_eta) else 0.0,
            )
            return AdaptiveExtensionResult(
                tree, density, tree.lower[filled_ids].copy(),
                tree.h[filled_ids].copy(), tree.levels[filled_ids].copy(),
                inner_ids, cut_ids, out_ids, chosen_lender, chosen_degree,
                leaf_eta, eta_abs,
                _max_sprime_used(fits, chosen_lender, chosen_degree),
                p_idx + 1, int(np.sum(chosen_lender != np.arange(n_cut))),
                tree.is_2to1_balanced(),
            )
        raise RuntimeError("adaptive extension loop terminated unexpectedly")
