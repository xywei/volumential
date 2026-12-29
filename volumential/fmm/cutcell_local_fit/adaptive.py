# SPDX-License-Identifier: MIT
"""Adaptive 2:1 balanced octree and local cut-cell polynomial extension.

Implements face/edge/corner 2:1 balanced adaptive octrees on ``[-1, 1]^3``
and extends local least-squares fitting, finer-neighbor node thinning,
interpolated noise-gain screening, and the tiny-leaf lender rule to
adaptive meshes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.cutcell_local_fit.basis import (
    _LENDER_SEARCH_LIMIT,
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
    CutCellFitRecord,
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


class BalancedOctree3D:
    """2:1 face/edge/corner-balanced adaptive octree on ``[-1, 1]^3``.

    Each leaf is identified by ``(level, ix, iy, iz)`` with
    ``ix, iy, iz in [0, 2**level)`` and side ``h = 2 / 2**level``.
    """

    def __init__(self, base_level: int = 3) -> None:
        if base_level < 1:
            raise ValueError("base_level must be at least 1")
        n = 1 << int(base_level)
        grid = np.arange(n, dtype=np.int64)
        gi, gj, gk = np.meshgrid(grid, grid, grid, indexing="ij")
        self.levels = np.full(n**3, int(base_level), dtype=np.int64)
        self.ijk = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Rebuild lookup dictionaries and geometry arrays."""
        self.h = 2.0 / (2.0**self.levels)
        self.lower = -1.0 + self.h[:, None] * self.ijk
        self.centers = self.lower + 0.5 * self.h[:, None]
        self._leaf_map: dict[tuple[int, int, int, int], int] = {
            (
                int(self.levels[i]),
                int(self.ijk[i, 0]),
                int(self.ijk[i, 1]),
                int(self.ijk[i, 2]),
            ): i
            for i in range(len(self.levels))
        }

    @property
    def n_leaves(self) -> int:
        """Total number of octree leaves."""
        return len(self.levels)

    def _has_finer_neighbor_violation(self) -> np.ndarray:
        """Return boolean mask of leaves that must split to satisfy 2:1
        face/edge/corner
        balance.
        """
        must_split = np.zeros(self.n_leaves, dtype=bool)
        max_lvl = int(self.levels.max())
        # Group leaves by level and propagate upward from finest to coarsest
        # A leaf at level L violates 2:1 balance if any leaf at level >= L+2 touches
        # it
        # Equivalently: project every leaf at level l >= 3 to its ancestor at level
        # l-2 and
        # mark any existing leaf at level l-2 that is a 26-neighbor of that ancestor!
        for l_fine in range(max_lvl, 1, -1):
            fine_ids = np.flatnonzero(self.levels == l_fine)
            if len(fine_ids) == 0:
                continue
            # Ancestor at level (l_fine - 1) must have all 26 neighbors present at
            # level >= l_fine - 1;
            # therefore any existing leaf at level <= l_fine - 2 whose
            # 26-neighborhood contains the
            # ancestor at that coarse level must split.
            for l_coarse in range(l_fine - 2, 0, -1):
                shift = l_fine - l_coarse
                anc = np.unique(self.ijk[fine_ids] >> shift, axis=0)
                lim = 1 << l_coarse
                for cell in anc:
                    cx, cy, cz = int(cell[0]), int(cell[1]), int(cell[2])
                    for dx in (-1, 0, 1):
                        nx = cx + dx
                        if nx < 0 or nx >= lim:
                            continue
                        for dy in (-1, 0, 1):
                            ny = cy + dy
                            if ny < 0 or ny >= lim:
                                continue
                            for dz in (-1, 0, 1):
                                nz = cz + dz
                                if nz < 0 or nz >= lim:
                                    continue
                                hit = self._leaf_map.get((l_coarse, nx, ny, nz))
                                if hit is not None:
                                    must_split[hit] = True
        return must_split

    def is_2to1_balanced(self) -> bool:
        """Return ``True`` if every face-, edge-, and corner-touching leaf pair
        differs
        by at most 1 level.
        """
        return not bool(self._has_finer_neighbor_violation().any())

    def _split_mask_once(self, mask: np.ndarray) -> None:
        """Replace leaves selected by *mask* with their 8 octree children."""
        split_ids = np.flatnonzero(mask)
        if len(split_ids) == 0:
            return
        keep_ids = np.flatnonzero(~mask)
        child_offs = np.array(
            [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)],
            dtype=np.int64,
        )
        new_lvl = np.repeat(self.levels[split_ids] + 1, 8)
        new_ijk = (
            (self.ijk[split_ids] * 2)[:, None, :] + child_offs[None, :, :]
        ).reshape(-1, 3)
        self.levels = np.concatenate([self.levels[keep_ids], new_lvl], axis=0)
        self.ijk = np.concatenate([self.ijk[keep_ids], new_ijk], axis=0)
        self._rebuild_index()

    def refine_and_balance(self, refine_mask: np.ndarray) -> int:
        """Refine marked leaves and restore strict 2:1 face/edge/corner balance.

        Returns the total number of split operations performed.
        """
        mask = np.asarray(refine_mask, dtype=bool).reshape(self.n_leaves)
        n_splits = 0
        if mask.any():
            n_splits += int(np.sum(mask))
            self._split_mask_once(mask)
        while True:
            viol = self._has_finer_neighbor_violation()
            if not viol.any():
                break
            n_splits += int(np.sum(viol))
            self._split_mask_once(viol)
        return n_splits

    def leaf_neighbors(self, leaf_idx: int) -> np.ndarray:
        """Return indices of all leaves touching *leaf_idx* at a face, edge, or
        corner.
        """
        lo = self.lower[leaf_idx]
        hi = lo + self.h[leaf_idx]
        eps = 1.0e-12 * self.h[leaf_idx]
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
    """Adaptive 2:1 balanced octree local cut-cell extension (Section 12).

    Implements:

    - Multi-level leaf classification and outside-layer refinement so every
      near-boundary outside leaf is no coarser than its donor cut leaf,
    - Candidate-box node lookup across multi-level leaves with **finer-leaf
      node thinning** (at most 512 nodes per cell of side ``h``),
    - Interpolated noise-gain screening ``S'(n) <= 10`` (addressing the
      Section 12 noise-gain limit),
    - Iterative ``eta > tau`` adaptive refinement with strict 2:1
      face/edge/corner balancing, and
    - Full support for the tiny-leaf lender rule and noisy sources on adaptive
      trees.
    """

    def __init__(
        self,
        surface: ParametricSurface3D,
        *,
        base_level: int = 3,
        max_level: int = 6,
        outside_layer_width: float = 1.5,
        lender_search_limit: float = _LENDER_SEARCH_LIMIT,
        piece_gauss_order: int = 6,
    ) -> None:
        self.surface = surface
        self.base_level = int(base_level)
        self.max_level = int(max_level)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.piece_gauss_order = int(piece_gauss_order)

    def _classify_tree(
        self, tree: BalancedOctree3D
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Classify octree leaves into outside (0), cut (1), inner (2)."""
        min_h = float(np.min(tree.h))
        sp = 0.15 * min_h
        self.surface.ensure_samples(sp)
        c_depth = self.surface.find_foot_points(
            tree.centers, sample_spacing=sp
        ).depth
        cls = np.where(c_depth > 0.0, 2, 0).astype(np.int8)
        reach = (0.5 * math.sqrt(3.0) + 1.0e-9) * tree.h
        near = np.flatnonzero(np.abs(c_depth) < reach)

        inside_mask = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
        lat_9 = _tensor_points(np.linspace(0.0, 1.0, 9))
        body_scale = max(float(np.max(c_depth)), 0.5 * min_h)

        # Check which leaves contain boundary samples
        assert self.surface._sample_points is not None
        s_pts = self.surface._sample_points
        has_wall = np.zeros(tree.n_leaves, dtype=bool)
        s_tree = cKDTree(s_pts)
        for idx in near:
            lo = tree.lower[idx]
            h_i = float(tree.h[idx])
            cand = s_tree.query_ball_point(
                tree.centers[idx], 0.5 * math.sqrt(3.0) * h_i + sp
            )
            if cand:
                ps = s_pts[cand]
                if np.any(
                    np.all((ps >= lo - 1.0e-12) & (ps <= lo + h_i + 1.0e-12), axis=1)
                ):
                    has_wall[idx] = True

        for start in range(0, len(near), 128):
            batch = near[start : start + 128]
            x_nod = (
                tree.lower[batch][:, None, :]
                + tree.h[batch][:, None, None] * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            d_nod = self.surface.eval_inside_indicator(
                x_nod, sample_spacing=sp
            ).reshape(len(batch), _NODES_PER_BOX)
            x_lat = (
                tree.lower[batch][:, None, :]
                + tree.h[batch][:, None, None] * lat_9[None, :, :]
            ).reshape(-1, 3)
            d_lat = self.surface.eval_inside_indicator(
                x_lat, sample_spacing=sp
            ).reshape(len(batch), len(lat_9))
            inside_mask[batch] = d_nod >= 0.0
            body_scale = max(body_scale, float(np.max(d_nod)))
            mn = np.minimum(d_nod.min(axis=1), d_lat.min(axis=1))
            mx = np.maximum(d_nod.max(axis=1), d_lat.max(axis=1))
            cls[batch] = np.where(
                has_wall[batch] | ((mn < 0.0) & (mx > 0.0)),
                1,
                np.where(mx > 0.0, 2, 0),
            )

        inner_ids = np.flatnonzero(cls == 2)
        cut_ids = np.flatnonzero(cls == 1)
        return cls, inside_mask, inner_ids, cut_ids, body_scale

    def _refine_outside_layer(self, tree: BalancedOctree3D) -> None:
        """Split near-boundary outside leaves coarser than their donor cut leaf."""
        for _ in range(self.max_level):
            cls, _, _, cut_ids, _ = self._classify_tree(tree)
            if len(cut_ids) == 0:
                return
            out_ids = np.flatnonzero(cls == 0)
            cut_tree = cKDTree(tree.centers[cut_ids])
            dists, near_c = cut_tree.query(tree.centers[out_ids])
            near_cut_h = tree.h[cut_ids[near_c]]
            split_out = (
                (
                    dists
                    < (self.outside_layer_width + math.sqrt(3.0))
                    * np.maximum(tree.h[out_ids], near_cut_h)
                )
                & (tree.h[out_ids] > near_cut_h * 1.01)
                & (tree.levels[out_ids] < self.max_level)
            )
            if not split_out.any():
                return
            mask = np.zeros(tree.n_leaves, dtype=bool)
            mask[out_ids[split_out]] = True
            tree.refine_and_balance(mask)

    def _query_thinned_connected_nodes(
        self,
        tree: BalancedOctree3D,
        active_ids: np.ndarray,
        active_inside: np.ndarray,
        piece: CutPieceGeometry,
        box_lo: np.ndarray,
        box_hi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query connected interior nodes in ``[box_lo, box_hi]``, thinning finer
        leaves
        (Section 12).
        """
        lo_a = tree.lower[active_ids]
        h_a = tree.h[active_ids]
        overlaps = np.all(
            (lo_a <= box_hi[None, :]) & (lo_a + h_a[:, None] >= box_lo[None, :]),
            axis=1,
        )
        cand_rows = np.flatnonzero(overlaps)
        if len(cand_rows) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

        idx_parts: list[np.ndarray] = []
        xyz_parts: list[np.ndarray] = []
        h_target = piece.leaf_h

        for act_row in cand_rows:
            h_leaf = float(h_a[act_row])
            lo_leaf = lo_a[act_row]
            in_mask = active_inside[act_row]
            if not in_mask.any():
                continue
            pts = lo_leaf[None, :] + h_leaf * _BOX_NODES
            in_box = in_mask & np.all(
                (pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1
            )
            loc_ids = np.flatnonzero(in_box)
            if len(loc_ids) == 0:
                continue
            # Thin finer leaves so density matches at most 512 nodes per cell of side
            # h_target
            ratio = h_target / h_leaf
            if ratio > 1.5:
                stride = max(1, round(ratio**3))
                loc_ids = loc_ids[::stride]
            idx_parts.append(int(act_row) * _NODES_PER_BOX + loc_ids)
            xyz_parts.append(pts[loc_ids])

        if not idx_parts:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

        all_idx = np.concatenate(idx_parts)
        all_xyz = np.concatenate(xyz_parts, axis=0)

        # Connected-component filter on a 0.25*h_target C voxel grid
        if len(all_xyz) > 1:
            vox_h = 0.25 * h_target
            lo_min = all_xyz.min(axis=0)
            v_ijk = np.floor((all_xyz - lo_min[None, :]) / vox_h).astype(np.int64)
            shape = tuple(int(v_ijk[:, a].max()) + 1 for a in range(3))
            occ = np.zeros(shape, dtype=bool)
            occ[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]] = True
            lbl_res = ndimage_label(occ, np.ones((3, 3, 3), dtype=np.int8))
            assert isinstance(lbl_res, tuple)
            v_labels = np.asarray(lbl_res[0], dtype=np.int64)
            n_comp = int(lbl_res[1])
            if n_comp > 1:
                nearest_c = int(
                    np.argmin(
                        np.sum((all_xyz - piece.centroid[None, :]) ** 2, axis=1)
                    )
                )
                keep_lbl = int(
                    v_labels[
                        v_ijk[nearest_c, 0],
                        v_ijk[nearest_c, 1],
                        v_ijk[nearest_c, 2],
                    ]
                )
                node_lbl = v_labels[v_ijk[:, 0], v_ijk[:, 1], v_ijk[:, 2]]
                keep = node_lbl == keep_lbl
                all_idx = all_idx[keep]
                all_xyz = all_xyz[keep]

        return all_idx, all_xyz

    def fit_and_extend(
        self,
        rhs_fn: Callable[[np.ndarray], np.ndarray],
        *,
        tau_eta: float = 3.0e-9,
        potential_scale_m: float = 1.0,
        max_passes: int = 5,
        lender_mode: Literal["lender", "none"] = "lender",
        noise_eps: float = 0.0,
        noise_seed: int = 79,
        enforce_sprime_on_select: bool = True,
        initial_refine_fn: Callable[[BalancedOctree3D], np.ndarray] | None = None,
        workers: int = 1,
    ) -> AdaptiveExtensionResult:
        """Build an adapted 2:1 balanced octree and extend *rhs_fn* (Section 12)."""
        tree = BalancedOctree3D(base_level=self.base_level)
        if initial_refine_fn is not None:
            init_m = np.asarray(initial_refine_fn(tree), dtype=bool)
            if init_m.any():
                tree.refine_and_balance(init_m)

        n_passes = 0
        for p_idx in range(max_passes):
            n_passes = p_idx + 1
            self._refine_outside_layer(tree)
            cls, inside_all, inner_ids, cut_ids, body_scale = self._classify_tree(
                tree
            )
            active_ids = np.concatenate([inner_ids, cut_ids], axis=0)
            active_inside = inside_all[active_ids]
            n_inner = len(inner_ids)
            n_cut = len(cut_ids)

            # Sample source on interior nodes
            f_act = np.zeros((len(active_ids), _NODES_PER_BOX), dtype=np.float64)
            coords_act = (
                tree.lower[active_ids][:, None, :]
                + tree.h[active_ids][:, None, None] * _BOX_NODES[None, :, :]
            ).reshape(-1, 3)
            in_flat = active_inside.reshape(-1)
            f_in = np.asarray(rhs_fn(coords_act[in_flat]), dtype=np.float64).reshape(
                -1
            )
            if noise_eps > 0.0:
                f_in = add_nodal_noise(f_in, noise_eps, noise_seed)
            f_act.reshape(-1)[in_flat] = f_in
            f_flat = f_act.reshape(-1)

            # Compute pieces & local fits on all cut leaves
            sp_min_cur = 0.15 * float(np.min(tree.h))

            def _build_adap_cut(
                k: int,
                *,
                _cut_ids: np.ndarray = cut_ids,
                _act_ids: np.ndarray = active_ids,
                _act_in: np.ndarray = active_inside,
                _n_in: int = n_inner,
                _b_scale: float = body_scale,
                _sp_min: float = sp_min_cur,
            ) -> tuple[CutPieceGeometry, CutCellFitRecord | None]:
                lid = int(_cut_ids[k])
                lo_k = tree.lower[lid]
                h_k = float(tree.h[lid])
                piece = compute_cut_piece(
                    self.surface,
                    lo_k,
                    h_k,
                    n_gauss=self.piece_gauss_order,
                    sample_spacing=_sp_min,
                )
                out_mask = ~_act_in[_n_in + k]
                out_nodes = lo_k[None, :] + h_k * _BOX_NODES[out_mask]

                def _q_nodes(
                    b_lo: np.ndarray,
                    b_hi: np.ndarray,
                ) -> tuple[np.ndarray, np.ndarray]:
                    return self._query_thinned_connected_nodes(
                        tree, _act_ids, _act_in, piece, b_lo, b_hi
                    )

                fit_k = _fit_single_cut_leaf(
                    k,
                    piece,
                    _q_nodes,
                    out_nodes,
                    _b_scale,
                    enforce_sprime_on_select=enforce_sprime_on_select,
                )
                return piece, fit_k

            if int(workers) > 1 and n_cut > 4:
                with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                    built_c = list(pool.map(_build_adap_cut, range(n_cut)))
            else:
                built_c = [_build_adap_cut(k) for k in range(n_cut)]

            pieces: list[CutPieceGeometry] = [it[0] for it in built_c]
            fits: list[CutCellFitRecord | None] = [it[1] for it in built_c]
            shares = np.array([p.share for p in pieces], dtype=np.float64)

            # Solve fits and compute eta on cut and inner leaves
            c_list: list[np.ndarray | None] = [None] * n_cut
            d_list: list[np.ndarray | None] = [None] * n_cut
            a_list: list[np.ndarray | None] = [None] * n_cut
            sig_arr = np.zeros(n_cut, dtype=np.float64)
            sw_arr = np.zeros(n_cut, dtype=np.float64)
            own_deg = np.full(n_cut, 3, dtype=np.int64)
            leaf_eta = np.zeros(n_cut, dtype=np.float64)
            for k in range(n_cut):
                fk = fits[k]
                if fk is None:
                    leaf_eta[k] = math.inf
                    continue
                c_k, d_k, sig_k, sw_k, a_k, rms_k = fk.solve_source(f_flat)
                c_list[k], d_list[k], a_list[k] = c_k, d_k, a_k
                sig_arr[k], sw_arr[k] = sig_k, sw_k
                deg_k, _, drop_k = select_ordinary_leaf_degree(
                    fk, d_k, a_k, sig_k, sw_k
                )
                own_deg[k] = deg_k
                leaf_eta[k] = fk.compute_eta(c_k, d_k, rms_k) + drop_k

            # Inner leaf eta per leaf
            inner_eta = np.array(
                [
                    _estimate_inner_leaf_eta(
                        f_act[i : i + 1], float(tree.h[inner_ids[i]])
                    )
                    for i in range(n_inner)
                ],
                dtype=np.float64,
            )

            # Check refinement criteria
            tau_abs = float(tau_eta) * max(float(potential_scale_m), 1.0e-30)
            refine_mask = np.zeros(tree.n_leaves, dtype=bool)
            for i in range(n_inner):
                lid = int(inner_ids[i])
                if inner_eta[i] > tau_abs and int(tree.levels[lid]) < self.max_level:
                    refine_mask[lid] = True
            for k in range(n_cut):
                lid = int(cut_ids[k])
                no_fit = fits[k] is None
                if (leaf_eta[k] > tau_abs or no_fit) and int(
                    tree.levels[lid]
                ) < self.max_level:
                    refine_mask[lid] = True

            if refine_mask.any() and p_idx < max_passes - 1:
                tree.refine_and_balance(refine_mask)
                continue

            # Final pass: build outside layer, apply optional lender rule, assemble
            # density
            out_cand = np.flatnonzero(cls == 0)
            cut_tree = cKDTree(tree.centers[cut_ids])
            out_ids_list: list[int] = []
            out_donor_list: list[int] = []
            for oid in out_cand:
                h_o = float(tree.h[oid])
                d_c, c_loc = cut_tree.query(tree.centers[oid])
                c_id = int(cut_ids[c_loc])
                h_c = float(tree.h[c_id])
                nbrs = tree.leaf_neighbors(int(oid))
                touches_act = bool(np.any(cls[nbrs] > 0))
                if (
                    d_c
                    < (self.outside_layer_width + 0.5 * math.sqrt(3.0))
                    * max(h_o, h_c)
                    or touches_act
                ):
                    out_ids_list.append(int(oid))
                    out_donor_list.append(int(c_loc))
            out_ids = np.asarray(out_ids_list, dtype=np.int64)
            out_donors = np.asarray(out_donor_list, dtype=np.int64)
            layer_donor = np.concatenate(
                [np.arange(n_cut, dtype=np.int64), out_donors], axis=0
            )

            chosen_lender = np.arange(n_cut, dtype=np.int64)
            chosen_degree = own_deg.copy()
            if lender_mode == "lender":
                leaf_to_cut = np.full(tree.n_leaves, -1, dtype=np.int64)
                leaf_to_cut[cut_ids] = np.arange(n_cut, dtype=np.int64)
                tiny_k = np.flatnonzero(
                    (shares < self.lender_search_limit)
                    | np.array([f is None for f in fits], dtype=bool)
                )
                sub_box_nodes = _BOX_NODES[_SUB_NODES_64_IDX]
                sp_min = 0.15 * float(np.min(tree.h))
                for k_raw in tiny_k:
                    k = int(k_raw)
                    lid = int(cut_ids[k])
                    h_k = float(tree.h[lid])
                    nbr_leaves = tree.leaf_neighbors(lid)
                    nbr_cuts = sorted(
                        int(leaf_to_cut[nl])
                        for nl in nbr_leaves
                        if leaf_to_cut[nl] >= 0
                    )
                    cands = ([k] if fits[k] is not None else []) + [
                        j for j in nbr_cuts if fits[j] is not None
                    ]
                    if not cands:
                        continue
                    child_rows = np.flatnonzero(layer_donor == k)
                    child_lids = np.concatenate([cut_ids, out_ids])[child_rows]
                    z_out = (
                        tree.lower[child_lids][:, None, :]
                        + tree.h[child_lids][:, None, None]
                        * sub_box_nodes[None, :, :]
                    ).reshape(-1, 3)
                    d_out = self.surface.find_foot_points(
                        z_out, sample_spacing=sp_min
                    ).depth
                    keep_o = (d_out < 0.0) & (d_out > -0.3 * h_k)
                    reach = _compute_lender_reach(
                        leaf_idx=k,
                        leaf_lower=tree.lower[lid],
                        leaf_h=h_k,
                        piece=pieces[k],
                        outside_points=z_out[keep_o],
                        outside_depths=d_out[keep_o],
                        candidate_lenders=cands,
                        fits=fits,
                    )
                    j_sel, n_sel, _ = select_lender_and_degree(
                        reach, a_list, sig_arr, sw_arr
                    )
                    chosen_lender[k] = j_sel
                    chosen_degree[k] = n_sel

            filled_ids = np.concatenate([inner_ids, cut_ids, out_ids], axis=0)
            density = np.zeros((len(filled_ids), _NODES_PER_BOX), dtype=np.float64)
            density[:n_inner] = f_act[:n_inner]
            trunc_c: list[np.ndarray | None] = [None] * n_cut
            for k in range(n_cut):
                j = int(chosen_lender[k])
                fj = fits[j]
                dj = d_list[j]
                if fj is not None and dj is not None:
                    trunc_c[k] = fj.truncated_coefficients(dj, int(chosen_degree[k]))
            for row_off, don_k in enumerate(layer_donor):
                k = int(don_k)
                j = int(chosen_lender[k])
                fj = fits[j]
                ck = trunc_c[k]
                if fj is None or ck is None:
                    continue
                lid = int(filled_ids[n_inner + row_off])
                density[n_inner + row_off] = _eval_poly_on_leaf_nodes(
                    ck,
                    fj.degree,
                    fj.box_lower,
                    fj.box_upper,
                    tree.lower[lid],
                    float(tree.h[lid]),
                )

            max_sp = 0.0
            for k in range(n_cut):
                fj = fits[int(chosen_lender[k])]
                if fj is not None:
                    max_sp = max(
                        max_sp, float(fj.s_prime_by_deg[int(chosen_degree[k])])
                    )

            finite_eta = leaf_eta[np.isfinite(leaf_eta)]
            eta_abs = max(
                float(np.max(finite_eta)) if len(finite_eta) else 0.0,
                float(np.max(inner_eta)) if len(inner_eta) else 0.0,
            )
            return AdaptiveExtensionResult(
                tree=tree,
                density_filled=density,
                leaf_lower=tree.lower[filled_ids].copy(),
                leaf_h=tree.h[filled_ids].copy(),
                leaf_levels=tree.levels[filled_ids].copy(),
                inner_ids=inner_ids,
                cut_ids=cut_ids,
                outside_ids=out_ids,
                chosen_lender=chosen_lender,
                chosen_degree=chosen_degree,
                leaf_eta_total=leaf_eta,
                eta_abs=eta_abs,
                max_sprime_used=max_sp,
                n_passes=n_passes,
                n_borrowed_leaves=int(np.sum(chosen_lender != np.arange(n_cut))),
                is_balanced=tree.is_2to1_balanced(),
            )

        raise RuntimeError("adaptive extension loop terminated unexpectedly")
