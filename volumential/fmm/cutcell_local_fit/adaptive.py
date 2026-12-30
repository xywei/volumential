# SPDX-License-Identifier: MIT
"""Adaptive 2:1 balanced octree and local cut-cell polynomial extension."""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _LENDER_SEARCH_LIMIT,
    _NEIGHBOR_OFFSETS_26,
    _SUB_NODES_64_IDX,
    _estimate_inner_leaf_eta,
    _eval_poly_on_leaf_nodes,
)
from volumential.fmm.cutcell_local_fit.benchmarks import add_nodal_noise
from volumential.fmm.cutcell_local_fit.extension import (
    _compute_lender_reach,
    select_lender_and_degree,
)
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutPieceGeometry,
    _fit_single_cut_leaf,
    compute_cut_piece,
    select_ordinary_leaf_degree,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
    tensor_points as _tensor_points,
)


_OCT_CHILD_OFFS = np.array(
    [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.int64
)
_NEIGHBOR_OFFSETS_27 = np.vstack([
    np.zeros((1, 3), dtype=np.int64), _NEIGHBOR_OFFSETS_26
])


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
        self._leaf_map = {(
            int(self.levels[i]), int(self.ijk[i, 0]), int(self.ijk[i, 1]),
            int(self.ijk[i, 2])
        ): i for i in range(len(self.levels))}

    @property
    def n_leaves(self) -> int:
        """Total number of octree leaves."""
        return len(self.levels)

    def _has_finer_neighbor_violation(self) -> np.ndarray:
        must_split = np.zeros(self.n_leaves, dtype=bool)
        for l_fine in range(int(self.levels.max()), 1, -1):
            fine_ids = np.flatnonzero(self.levels == l_fine)
            if len(fine_ids) == 0:
                continue
            for l_coarse in range(l_fine - 2, 0, -1):
                anc = np.unique(self.ijk[fine_ids] >> (l_fine - l_coarse), axis=0)
                lim = 1 << l_coarse
                cand = (anc[
                    :, None, :
                ] + _NEIGHBOR_OFFSETS_27[None, :, :]).reshape(-1, 3)
                cand = cand[np.all((cand >= 0) & (cand < lim), axis=1)]
                for cx, cy, cz in cand:
                    hit = self._leaf_map.get((l_coarse, int(cx), int(cy), int(cz)))
                    if hit is not None:
                        must_split[hit] = True
        return must_split

    def is_2to1_balanced(self) -> bool:
        """Return ``True`` if every touching leaf pair differs by at most 1 level."""
        return not bool(self._has_finer_neighbor_violation().any())

    def _split_mask_once(self, mask: np.ndarray) -> None:
        split_ids = np.flatnonzero(mask)
        if len(split_ids) == 0:
            return
        keep_ids = np.flatnonzero(~mask)
        self.levels = np.concatenate([
            self.levels[keep_ids], np.repeat(self.levels[split_ids] + 1, 8)
        ])
        self.ijk = np.concatenate([
            self.ijk[keep_ids],
            ((self.ijk[split_ids] * 2)[
                :, None, :
            ] + _OCT_CHILD_OFFS[None, :, :]).reshape(-1, 3)
        ])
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
        """Return indices of all leaves touching *leaf_idx* at a face, edge, or
        corner."""
        lo, hi = self.lower[leaf_idx], self.lower[leaf_idx] + self.h[leaf_idx]
        eps = 1.0e-12 * self.h[leaf_idx]
        touch = np.all(
            (self.lower <= hi[None, :] + eps) & (
                self.lower + self.h[:, None] >= lo[None, :] - eps
            ),
            axis=1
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
        max_level: int = 6,
        outside_layer_width: float = 1.5,
        lender_search_limit: float = _LENDER_SEARCH_LIMIT,
        piece_gauss_order: int = 6,
    ) -> None:
        self.surface = surface
        self.base_level, self.max_level = int(base_level), int(max_level)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.piece_gauss_order = int(piece_gauss_order)

    def _classify_tree(self, tree: BalancedOctree3D) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, float
    ]:
        min_h = float(np.min(tree.h))
        sp = 0.15 * min_h
        self.surface.ensure_samples(sp)
        c_depth = self.surface.find_foot_points(
            tree.centers, sample_spacing=sp
        ).depth
        cls = np.where(c_depth > 0.0, 2, 0).astype(np.int8)
        near = np.flatnonzero(
            np.abs(c_depth) < (0.5 * math.sqrt(3.0) + 1.0e-9) * tree.h
        )
        inside_mask = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
        lat_9, body_scale = _tensor_points(np.linspace(0.0, 1.0, 9)), max(
            float(np.max(c_depth)), 0.5 * min_h
        )

        assert self.surface._sample_points is not None
        s_pts = self.surface._sample_points
        has_wall, s_tree = np.zeros(tree.n_leaves, dtype=bool), cKDTree(s_pts)
        for idx in near:
            lo, hi_v = tree.lower[idx], float(tree.h[idx])
            cand = s_tree.query_ball_point(
                tree.centers[idx], 0.5 * math.sqrt(3.0) * hi_v + sp
            )
            if cand and np.any(np.all(
                (s_pts[cand] >= lo - 1e-12) & (s_pts[cand] <= lo + hi_v + 1e-12),
                axis=1
            )):
                has_wall[idx] = True

        for start in range(0, len(near), 128):
            b = near[start : start + 128]
            d_nod = self.surface.eval_inside_indicator(
                (tree.lower[b][:, None, :] + tree.h[b][
                    :, None, None
                ] * _BOX_NODES[None, :, :]).reshape(-1, 3),
                sample_spacing=sp
            ).reshape(len(b), _NODES_PER_BOX)
            d_lat = self.surface.eval_inside_indicator(
                (tree.lower[b][:, None, :] + tree.h[b][
                    :, None, None
                ] * lat_9[None, :, :]).reshape(-1, 3),
                sample_spacing=sp
            ).reshape(len(b), len(lat_9))
            inside_mask[b] = d_nod >= 0.0
            body_scale = max(body_scale, float(np.max(d_nod)))
            mn, mx = np.minimum(
                d_nod.min(axis=1), d_lat.min(axis=1)
            ), np.maximum(d_nod.max(axis=1), d_lat.max(axis=1))
            cls[b] = np.where(
                has_wall[b] | ((mn < 0.0) & (mx > 0.0)), 1, np.where(mx > 0.0, 2, 0)
            )
        return (
            cls, inside_mask, np.flatnonzero(cls == 2), np.flatnonzero(cls == 1),
            body_scale
        )

    def _refine_outside_layer(self, tree: BalancedOctree3D) -> None:
        for _ in range(self.max_level):
            cls, _, _, cut_ids, _ = self._classify_tree(tree)
            if len(cut_ids) == 0:
                return
            out_ids = np.flatnonzero(cls == 0)
            dists, near_c = cKDTree(
                tree.centers[cut_ids]
            ).query(tree.centers[out_ids])
            near_h = tree.h[cut_ids[near_c]]
            split_o = (
                (dists < (self.outside_layer_width + math.sqrt(3.0)) * np.maximum(
                    tree.h[out_ids], near_h
                ))
                & (tree.h[out_ids] > near_h * 1.01)
                & (tree.levels[out_ids] < self.max_level)
            )
            if not split_o.any():
                return
            m = np.zeros(tree.n_leaves, dtype=bool)
            m[out_ids[split_o]] = True
            tree.refine_and_balance(m)

    def _query_thinned_connected_nodes(
        self, tree: BalancedOctree3D, active_ids: np.ndarray,
        active_inside: np.ndarray,
        piece: CutPieceGeometry, box_lo: np.ndarray, box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo_a, h_a = tree.lower[active_ids], tree.h[active_ids]
        cand_rows = np.flatnonzero(np.all(
            (lo_a <= box_hi[None, :]) & (lo_a + h_a[:, None] >= box_lo[None, :]),
            axis=1
        ))
        idx_p, xyz_p, h_t = [], [], piece.leaf_h
        for row in cand_rows:
            if not active_inside[row].any():
                continue
            pts = lo_a[row][None, :] + float(h_a[row]) * _BOX_NODES
            loc = np.flatnonzero(active_inside[row] & np.all(
                (pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1
            ))
            if len(loc) == 0:
                continue
            if (ratio := h_t / float(h_a[row])) > 1.5:
                loc = loc[:: max(1, round(ratio**3))]
            idx_p.append(int(row) * _NODES_PER_BOX + loc)
            xyz_p.append(pts[loc])
        if not idx_p:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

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
                nc = int(np.argmin(np.sum(
                    (all_xyz - piece.centroid[None, :]) ** 2, axis=1
                )))
                keep = v_lbl[
                    v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]
                ] == int(v_lbl[v_ijk[nc, 0], v_ijk[nc, 1], v_ijk[nc, 2]])
                all_idx, all_xyz = all_idx[keep], all_xyz[keep]
        return all_idx, all_xyz

    def fit_and_extend(
        self, rhs_fn: Callable[[np.ndarray], np.ndarray], *, tau_eta: float = 3.0e-9,
        potential_scale_m: float = 1.0, max_passes: int = 5, lender_mode: Literal[
            "lender", "none"
        ] = "lender",
        noise_eps: float = 0.0, noise_seed: int = 79,
        enforce_sprime_on_select: bool = True,
        initial_refine_fn: Callable[
            [BalancedOctree3D], np.ndarray
        ] | None = None, workers: int = 1,
    ) -> AdaptiveExtensionResult:
        """Build an adapted 2:1 balanced octree and extend *rhs_fn* (Section 12)."""
        tree = BalancedOctree3D(base_level=self.base_level)
        if initial_refine_fn is not None and (init_m := np.asarray(
            initial_refine_fn(tree), dtype=bool
        )).any():
            tree.refine_and_balance(init_m)

        for p_idx in range(max_passes):
            self._refine_outside_layer(tree)
            (cls, inside_all, inner_ids, cut_ids, body_scale) = (
                self._classify_tree(tree)
            )
            active_ids = np.concatenate([inner_ids, cut_ids])
            active_inside, n_inner, n_cut = (
                inside_all[active_ids], len(inner_ids), len(cut_ids)
            )

            f_act = np.zeros((len(active_ids), _NODES_PER_BOX), dtype=np.float64)
            coords_act = (tree.lower[active_ids][:, None, :] + tree.h[active_ids][
                :, None, None
            ] * _BOX_NODES[None, :, :]).reshape(-1, 3)
            in_flat = active_inside.reshape(-1)
            f_in = np.asarray(
                rhs_fn(coords_act[in_flat]), dtype=np.float64
            ).reshape(-1)
            f_act.reshape(-1)[in_flat] = add_nodal_noise(
                f_in, noise_eps, noise_seed
            ) if noise_eps > 0.0 else f_in
            f_flat, sp_min = f_act.reshape(-1), 0.15 * float(np.min(tree.h))

            def _build_cut(
                k: int, _c=cut_ids, _a=active_ids, _ai=active_inside, _ni=n_inner,
                _bs=body_scale, _sp=sp_min
            ):
                lid = int(_c[k])
                lo_k, h_k = tree.lower[lid], float(tree.h[lid])
                piece = compute_cut_piece(
                    self.surface, lo_k, h_k, n_gauss=self.piece_gauss_order,
                    sample_spacing=_sp
                )
                fit_k = _fit_single_cut_leaf(
                    k, piece, lambda bl, bh: self._query_thinned_connected_nodes(
                        tree, _a, _ai, piece, bl, bh
                    ),
                    lo_k[None, :] + h_k * _BOX_NODES[~_ai[_ni + k]], _bs,
                    enforce_sprime_on_select=enforce_sprime_on_select,
                )
                return piece, fit_k

            if int(workers) > 1 and n_cut > 4:
                with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                    built_c = list(pool.map(_build_cut, range(n_cut)))
            else:
                built_c = [_build_cut(k) for k in range(n_cut)]

            pieces, fits = [it[0] for it in built_c], [it[1] for it in built_c]
            shares = np.array([p.share for p in pieces])
            d_list: list[np.ndarray | None] = [None] * n_cut
            a_list: list[np.ndarray | None] = [None] * n_cut
            sig_arr, sw_arr, own_deg, leaf_eta = (
                np.zeros(n_cut), np.zeros(n_cut), np.full(n_cut, 3, dtype=np.int64),
                np.zeros(n_cut)
            )
            for k, fk in enumerate(fits):
                if fk is None:
                    leaf_eta[k] = math.inf
                    continue
                c_k, d_k, sig_k, sw_k, a_k, rms_k = fk.solve_source(f_flat)
                d_list[k], a_list[k], sig_arr[k], sw_arr[k] = d_k, a_k, sig_k, sw_k
                own_deg[k], _, drop_k = select_ordinary_leaf_degree(
                    fk, d_k, a_k, sig_k, sw_k
                )
                leaf_eta[k] = fk.compute_eta(c_k, d_k, rms_k) + drop_k

            inner_eta = np.array([_estimate_inner_leaf_eta(
                f_act[i : i + 1], float(tree.h[inner_ids[i]])
            ) for i in range(n_inner)])
            tau_abs = float(tau_eta) * max(float(potential_scale_m), 1.0e-30)
            ref_m = np.zeros(tree.n_leaves, dtype=bool)
            ref_m[
                inner_ids[
                    (inner_eta > tau_abs) & (tree.levels[inner_ids] < self.max_level)
                ]
            ] = True
            bad_cut = np.array(
                [f is None for f in fits], dtype=bool
            ) | (leaf_eta > tau_abs)
            ref_m[cut_ids[bad_cut & (tree.levels[cut_ids] < self.max_level)]] = True
            if ref_m.any() and p_idx < max_passes - 1:
                tree.refine_and_balance(ref_m)
                continue

            cut_tree = cKDTree(tree.centers[cut_ids])
            out_ids_l, out_don_l = [], []
            for oid in np.flatnonzero(cls == 0):
                d_c, c_loc = cut_tree.query(tree.centers[oid])
                if d_c < (self.outside_layer_width + 0.5 * math.sqrt(3.0)) * max(
                    float(tree.h[oid]), float(tree.h[cut_ids[c_loc]])
                ) or bool(np.any(cls[tree.leaf_neighbors(int(oid))] > 0)):
                    out_ids_l.append(int(oid))
                    out_don_l.append(int(c_loc))
            out_ids = np.asarray(out_ids_l, dtype=np.int64)
            layer_donor = np.concatenate([
                np.arange(n_cut, dtype=np.int64),
                np.asarray(out_don_l, dtype=np.int64)
            ])

            chosen_lender, chosen_degree = np.arange(
                n_cut, dtype=np.int64
            ), own_deg.copy()
            if lender_mode == "lender":
                leaf_to_cut = np.full(tree.n_leaves, -1, dtype=np.int64)
                leaf_to_cut[cut_ids] = np.arange(n_cut, dtype=np.int64)
                sub_bn, all_layer_lids = (
                    _BOX_NODES[_SUB_NODES_64_IDX], np.concatenate([cut_ids, out_ids])
                )
                for k_raw in np.flatnonzero(
                    (shares < self.lender_search_limit)
                    | np.array([f is None for f in fits], dtype=bool)
                ):
                    k, lid = int(k_raw), int(cut_ids[int(k_raw)])
                    h_k = float(tree.h[lid])
                    cands = ([k] if fits[k] is not None else []) + sorted(
                        int(leaf_to_cut[nl]) for nl in tree.leaf_neighbors(lid)
                        if leaf_to_cut[nl] >= 0
                        and fits[int(leaf_to_cut[nl])] is not None
                    )
                    if not cands:
                        continue
                    clids = all_layer_lids[np.flatnonzero(layer_donor == k)]
                    z_out = (tree.lower[clids][:, None, :] + tree.h[clids][
                        :, None, None
                    ] * sub_bn[None, :, :]).reshape(-1, 3)
                    d_out = self.surface.find_foot_points(
                        z_out, sample_spacing=sp_min
                    ).depth
                    ko = (d_out < 0.0) & (d_out > -0.3 * h_k)
                    chosen_lender[k], chosen_degree[k], _ = select_lender_and_degree(
                        _compute_lender_reach(
                            k, tree.lower[lid], h_k, pieces[k], z_out[ko], d_out[ko],
                            cands, fits
                        ),
                        a_list, sig_arr, sw_arr,
                    )

            filled_ids = np.concatenate([inner_ids, cut_ids, out_ids])
            density = np.zeros((len(filled_ids), _NODES_PER_BOX), dtype=np.float64)
            density[:n_inner] = f_act[:n_inner]
            trunc_c = [
                fits[int(chosen_lender[k])].truncated_coefficients(
                    d_list[int(chosen_lender[k])], int(chosen_degree[k])
                )  # type: ignore[union-attr,arg-type]
                if (
                    fits[int(chosen_lender[k])] is not None
                    and d_list[int(chosen_lender[k])] is not None
                ) else None
                for k in range(n_cut)
            ]
            for row_off, don_k in enumerate(layer_donor):
                k = int(don_k)
                fj, ck = fits[int(chosen_lender[k])], trunc_c[k]
                if fj is not None and ck is not None:
                    lid = int(filled_ids[n_inner + row_off])
                    density[n_inner + row_off] = _eval_poly_on_leaf_nodes(
                        ck, fj.degree, fj.box_lower, fj.box_upper, tree.lower[lid],
                        float(tree.h[lid])
                    )

            fin_eta = leaf_eta[np.isfinite(leaf_eta)]
            return AdaptiveExtensionResult(
                tree, density, tree.lower[filled_ids].copy(),
                tree.h[filled_ids].copy(), tree.levels[filled_ids].copy(),
                inner_ids, cut_ids, out_ids, chosen_lender, chosen_degree, leaf_eta,
                max(
                    float(fin_eta.max()) if len(fin_eta) else 0.0,
                    float(inner_eta.max()) if len(inner_eta) else 0.0
                ),
                max(
                    (
                        float(fj.s_prime_by_deg[int(chosen_degree[k])]) for k
                        in range(n_cut)
                        if (fj := fits[int(chosen_lender[k])]) is not None
                    ),
                    default=0.0
                ),
                p_idx + 1, int(
                    np.sum(chosen_lender != np.arange(n_cut))
                ), tree.is_2to1_balanced(),
            )
        raise RuntimeError("adaptive extension loop terminated unexpectedly")
