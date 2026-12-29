# SPDX-License-Identifier: MIT
"""Adaptive octree and per-level operator setup for 3D wideband Helmholtz FMM."""

from __future__ import annotations

import math
import time

import numpy as np

from volumential.fmm.wideband_helmholtz_3d._operators import (
    _R2_TO_RAD_ID,
    _build_axis_wigner_tables,
    _build_coaxial_m2m_l2l,
    _build_crossover_bridge_mats,
    _build_octant_phase_shifts,
    _build_octant_wigner_tables,
    _build_pw_level_plans,
    _build_rokhlin_grid,
    _build_rokhlin_polar_transfer,
    _select_crossover_kh,
    _select_default_ncrit,
    _select_low_order,
    _select_rokhlin_bandwidth,
)
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _INV_4PI,
    ROKHLIN_TILE_WIDTH,
    WidebandHelmholtz3DConfig,
    _build_octree_and_lists_numpy,
    _LevelOp3D,
    _load_c_lib,
    _normalize_points_3d,
    _rows,
)


class _WidebandHelmholtz3DSetupBase:
    """Tree and per-level operator setup methods for 3D wideband Helmholtz FMM."""

    def __init__(
        self,
        sources: np.ndarray,
        *,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz3DConfig | None = None,
    ) -> None:
        self._cfg = config if config is not None else WidebandHelmholtz3DConfig()
        self._k = complex(self._cfg.k)
        self._tol = float(self._cfg.tol)
        self._alpha = _INV_4PI if self._cfg.normalization == "green" else 1.0
        self._lib = _load_c_lib() if self._cfg.use_native_c else None
        self._backend = "c99_openmp" if self._lib is not None else "numpy"
        self._num_threads = (
            int(self._cfg.num_threads) if self._cfg.num_threads is not None else 0
        )

        sx, sy, sz = _normalize_points_3d(
            sources, self._cfg.points_layout, "sources"
        )
        self._n_src = int(sx.size)
        if targets is None:
            self._same_src_tgt = True
            tx, ty, tz = sx, sy, sz
            self._n_tgt = self._n_src
        else:
            self._same_src_tgt = False
            tx, ty, tz = _normalize_points_3d(
                targets, self._cfg.points_layout, "targets"
            )
            self._n_tgt = int(tx.size)

        # Bounding cube
        t_tree0 = time.perf_counter()
        if self._n_src == 0 and self._n_tgt == 0:
            root_cx, root_cy, root_cz, root_size = 0.0, 0.0, 0.0, 1.0
        else:
            all_x = sx if self._same_src_tgt else np.concatenate([sx, tx])
            all_y = sy if self._same_src_tgt else np.concatenate([sy, ty])
            all_z = sz if self._same_src_tgt else np.concatenate([sz, tz])
            xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            zmin, zmax = float(np.min(all_z)), float(np.max(all_z))
            root_cx = 0.5 * (xmin + xmax)
            root_cy = 0.5 * (ymin + ymax)
            root_cz = 0.5 * (zmin + zmax)
            span = max(xmax - xmin, ymax - ymin, zmax - zmin, 1e-12)
            root_size = span * (1.0 + 1e-7)

        self._root_size = root_size
        kd_est = abs(self._k) * root_size
        self._ncrit = (
            int(self._cfg.ncrit)
            if self._cfg.ncrit is not None
            else _select_default_ncrit(self._n_src, self._n_tgt, self._tol, kd_est)
        )

        # Build octree & Lists 1-4
        if self._lib is not None and (self._n_src > 0 or self._n_tgt > 0):
            src_perm = np.empty(max(self._n_src, 1), dtype=np.int32)
            tgt_perm = np.empty(max(self._n_tgt, 1), dtype=np.int32)
            nb_arr = np.zeros(1, dtype=np.int32)
            nl_arr = np.zeros(1, dtype=np.int32)
            ml_arr = np.zeros(1, dtype=np.int32)
            tree_h = np.zeros(1, dtype=np.int64)
            rc = int(
                self._lib.build_octree_3d_c(
                    self._n_src,
                    sx,
                    sy,
                    sz,
                    self._n_tgt,
                    tx,
                    ty,
                    tz,
                    1 if self._same_src_tgt else 0,
                    root_cx,
                    root_cy,
                    root_cz,
                    root_size,
                    self._ncrit,
                    self._cfg.max_level,
                    src_perm,
                    tgt_perm,
                    nb_arr,
                    nl_arr,
                    ml_arr,
                    tree_h,
                )
            )
            if rc != 0:
                raise MemoryError("3D octree allocation failed")
            tree_handle = int(tree_h[0])
            n_boxes = int(nb_arr[0])
            self._n_boxes = n_boxes
            self._n_leaves = int(nl_arr[0])
            self._max_level = int(ml_arr[0])
            self._parent = np.empty(n_boxes, dtype=np.int32)
            self._level = np.empty(n_boxes, dtype=np.int32)
            self._ix = np.empty(n_boxes, dtype=np.int32)
            self._iy = np.empty(n_boxes, dtype=np.int32)
            self._iz = np.empty(n_boxes, dtype=np.int32)
            self._children = np.empty((n_boxes, 8), dtype=np.int32)
            self._is_leaf = np.empty(n_boxes, dtype=np.int32)
            self._src_start = np.empty(n_boxes, dtype=np.int32)
            self._src_end = np.empty(n_boxes, dtype=np.int32)
            self._tgt_start = np.empty(n_boxes, dtype=np.int32)
            self._tgt_end = np.empty(n_boxes, dtype=np.int32)
            self._cx = np.empty(n_boxes, dtype=np.float64)
            self._cy = np.empty(n_boxes, dtype=np.float64)
            self._cz = np.empty(n_boxes, dtype=np.float64)
            self._size = np.empty(n_boxes, dtype=np.float64)
            try:
                self._lib.export_octree_3d_c(
                    tree_handle,
                    self._parent,
                    self._level,
                    self._ix,
                    self._iy,
                    self._iz,
                    self._children.ravel(),
                    self._is_leaf,
                    self._src_start,
                    self._src_end,
                    self._tgt_start,
                    self._tgt_end,
                    self._cx,
                    self._cy,
                    self._cz,
                    self._size,
                )
                lists_h = np.zeros(1, dtype=np.int64)
                rc_l = int(self._lib.build_lists_3d_c(tree_handle, lists_h))
                lists_handle = int(lists_h[0])
                if rc_l != 0 or lists_handle == 0:
                    raise MemoryError("3D interaction list allocation failed")
                try:
                    n1_arr = np.zeros(1, dtype=np.int32)
                    n2_arr = np.zeros(1, dtype=np.int32)
                    n3_arr = np.zeros(1, dtype=np.int32)
                    n4_arr = np.zeros(1, dtype=np.int32)
                    self._lib.get_list_counts_3d_c(
                        lists_handle,
                        n1_arr,
                        n2_arr,
                        n3_arr,
                        n4_arr,
                    )
                    n1, n2, n3, n4 = (
                        int(n1_arr[0]),
                        int(n2_arr[0]),
                        int(n3_arr[0]),
                        int(n4_arr[0]),
                    )
                    l1_t = np.empty(max(n1, 1), dtype=np.int32)
                    l1_s = np.empty(max(n1, 1), dtype=np.int32)
                    l2_t = np.empty(max(n2, 1), dtype=np.int32)
                    l2_s = np.empty(max(n2, 1), dtype=np.int32)
                    l3_t = np.empty(max(n3, 1), dtype=np.int32)
                    l3_s = np.empty(max(n3, 1), dtype=np.int32)
                    l4_t = np.empty(max(n4, 1), dtype=np.int32)
                    l4_s = np.empty(max(n4, 1), dtype=np.int32)
                    self._lib.export_lists_3d_c(
                        lists_handle,
                        l1_t,
                        l1_s,
                        l2_t,
                        l2_s,
                        l3_t,
                        l3_s,
                        l4_t,
                        l4_s,
                    )
                    l1_t, l1_s = l1_t[:n1], l1_s[:n1]
                    l2_t, l2_s = l2_t[:n2], l2_s[:n2]
                    l3_t, l3_s = l3_t[:n3], l3_s[:n3]
                    l4_t, l4_s = l4_t[:n4], l4_s[:n4]
                finally:
                    self._lib.free_lists_3d_c(lists_handle)
            finally:
                self._lib.free_octree_3d_c(tree_handle)
            self._src_perm = src_perm[: self._n_src]
            self._tgt_perm = tgt_perm[: self._n_tgt]
        else:
            td = _build_octree_and_lists_numpy(
                sx,
                sy,
                sz,
                tx,
                ty,
                tz,
                self._same_src_tgt,
                root_cx,
                root_cy,
                root_cz,
                root_size,
                self._ncrit,
                self._cfg.max_level,
            )
            self._n_boxes = td["n_boxes"]
            self._n_leaves = td["n_leaves"]
            self._max_level = td["max_level"]
            self._parent = td["parent"]
            self._level = td["level"]
            self._ix = td["ix"]
            self._iy = td["iy"]
            self._iz = td["iz"]
            self._children = td["children"]
            self._is_leaf = td["is_leaf"]
            self._src_start = td["src_start"]
            self._src_end = td["src_end"]
            self._tgt_start = td["tgt_start"]
            self._tgt_end = td["tgt_end"]
            self._cx = td["cx"]
            self._cy = td["cy"]
            self._cz = td["cz"]
            self._size = td["size"]
            self._src_perm = td["src_perm"]
            self._tgt_perm = td["tgt_perm"]
            l1_t, l1_s = td["l1_tgt"], td["l1_src"]
            l2_t, l2_s = td["l2_tgt"], td["l2_src"]
            l3_t, l3_s = td["l3_tgt"], td["l3_src"]
            l4_t, l4_s = td["l4_tgt"], td["l4_src"]

        # Leaf-contiguous SoA coordinates
        self._sx_ord = np.ascontiguousarray(sx[self._src_perm], dtype=np.float64)
        self._sy_ord = np.ascontiguousarray(sy[self._src_perm], dtype=np.float64)
        self._sz_ord = np.ascontiguousarray(sz[self._src_perm], dtype=np.float64)
        if self._same_src_tgt:
            self._tx_ord = self._sx_ord
            self._ty_ord = self._sy_ord
            self._tz_ord = self._sz_ord
        else:
            self._tx_ord = np.ascontiguousarray(tx[self._tgt_perm], dtype=np.float64)
            self._ty_ord = np.ascontiguousarray(ty[self._tgt_perm], dtype=np.float64)
            self._tz_ord = np.ascontiguousarray(tz[self._tgt_perm], dtype=np.float64)

        self._tree_s = time.perf_counter() - t_tree0

        # Setup stage: build CSR interaction lists and adaptive level operators.
        t_setup0 = time.perf_counter()
        self._build_csr_and_level_ops(l1_t, l1_s, l2_t, l2_s, l3_t, l3_s, l4_t, l4_s)
        self._setup_s = time.perf_counter() - t_setup0

    def _build_csr_and_level_ops(
        self,
        l1_t: np.ndarray,
        l1_s: np.ndarray,
        l2_t: np.ndarray,
        l2_s: np.ndarray,
        l3_t: np.ndarray,
        l3_s: np.ndarray,
        l4_t: np.ndarray,
        l4_s: np.ndarray,
    ) -> None:
        """Organize Lists 1--4 into CSR buffers and precompute level operators."""
        # 1. Promote small List-3 / leaf-target List-4 pairs directly into List-1 P2P
        # (cheaper and exact when source or target count is below harmonic cost).
        p2p_thresh = 48
        extra_l1_t: list[np.ndarray] = []
        extra_l1_s: list[np.ndarray] = []
        if l3_s.size > 0:
            ns_l3 = self._src_end[l3_s] - self._src_start[l3_s]
            small_l3 = ns_l3 <= p2p_thresh
            if np.any(small_l3):
                extra_l1_t.append(l3_t[small_l3])
                extra_l1_s.append(l3_s[small_l3])
                l3_t = l3_t[~small_l3]
                l3_s = l3_s[~small_l3]
        if l4_t.size > 0:
            nt_l4 = self._tgt_end[l4_t] - self._tgt_start[l4_t]
            small_l4 = (self._is_leaf[l4_t] == 1) & (nt_l4 <= p2p_thresh)
            if np.any(small_l4):
                extra_l1_t.append(l4_t[small_l4])
                extra_l1_s.append(l4_s[small_l4])
                l4_t = l4_t[~small_l4]
                l4_s = l4_s[~small_l4]
        if extra_l1_t:
            l1_t = np.concatenate([l1_t, *extra_l1_t])
            l1_s = np.concatenate([l1_s, *extra_l1_s])

        # List 1 CSR grouped by target leaf (sorted by tgt_start so leaves
        # partition [0, n_tgt) contiguously for zero-copy Loopty Rows views).
        tgt_leaves = np.flatnonzero(
            (self._is_leaf == 1) & (self._tgt_end > self._tgt_start)
        ).astype(np.int32)
        if tgt_leaves.size > 0:
            tgt_leaves = tgt_leaves[np.argsort(self._tgt_start[tgt_leaves])]
        self._l1_tgt_leaves = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
        leaf_to_l1 = np.full(self._n_boxes, -1, dtype=np.int32)
        leaf_to_l1[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
        if l1_t.size > 0:
            order = np.argsort(leaf_to_l1[l1_t], kind="stable")
            l1_t_s = l1_t[order]
            l1_s_s = l1_s[order]
            counts = np.bincount(leaf_to_l1[l1_t_s], minlength=tgt_leaves.size)
            ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
            np.cumsum(counts, out=ptr[1:])
            self._l1_ptr = ptr
            self._l1_src_boxes = np.ascontiguousarray(l1_s_s, dtype=np.int32)
        else:
            self._l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
            self._l1_src_boxes = np.empty(0, dtype=np.int32)

        # 2. Level-local indexing for levels 2..max_level
        self._level_boxes: dict[int, np.ndarray] = {}
        self._box_to_loc = np.full(self._n_boxes, -1, dtype=np.int32)
        self._level_src_leaves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_tgt_leaves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for ell in range(2, self._max_level + 1):
            b_ids = np.flatnonzero(self._level == ell).astype(np.int32)
            self._level_boxes[ell] = b_ids
            self._box_to_loc[b_ids] = np.arange(b_ids.size, dtype=np.int32)

            sl_mask = (self._is_leaf[b_ids] == 1) & (
                self._src_end[b_ids] > self._src_start[b_ids]
            )
            sl_loc = np.flatnonzero(sl_mask).astype(np.int32)
            self._level_src_leaves[ell] = (
                np.ascontiguousarray(b_ids[sl_loc], dtype=np.int32),
                np.ascontiguousarray(sl_loc, dtype=np.int32),
            )

            tl_mask = (self._is_leaf[b_ids] == 1) & (
                self._tgt_end[b_ids] > self._tgt_start[b_ids]
            )
            tl_loc = np.flatnonzero(tl_mask).astype(np.int32)
            self._level_tgt_leaves[ell] = (
                np.ascontiguousarray(b_ids[tl_loc], dtype=np.int32),
                np.ascontiguousarray(tl_loc, dtype=np.int32),
            )

        for ell in range(2, self._max_level):
            p_ids = self._level_boxes[ell]
            c_ids = self._level_boxes[ell + 1]
            ch_raw = self._children[p_ids]  # (n_p, 8)
            pc_loc = np.where(
                ch_raw >= 0, self._box_to_loc[np.maximum(ch_raw, 0)], -1
            ).astype(np.int32)
            self._parent_children_loc[ell] = np.ascontiguousarray(
                pc_loc, dtype=np.int32
            )

            par_of_c = self._parent[c_ids]
            par_loc = self._box_to_loc[par_of_c].astype(np.int32)
            oct_c = (
                (self._ix[c_ids] & 1)
                | ((self._iy[c_ids] & 1) << 1)
                | ((self._iz[c_ids] & 1) << 2)
            ).astype(np.int32)
            self._child_parent_loc[ell + 1] = (
                np.ascontiguousarray(par_loc, dtype=np.int32),
                np.ascontiguousarray(oct_c, dtype=np.int32),
            )

        # 3. Group List 3 by source box level, List 4 by target box level
        self._l3_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l3_s.size > 0:
            s_lvls = self._level[l3_s]
            for ell in range(2, self._max_level + 1):
                m = s_lvls == ell
                if not np.any(m):
                    continue
                lt = l3_t[m]
                ls = l3_s[m]
                uniq_t, inv = np.unique(lt, return_inverse=True)
                ord_ = np.argsort(inv, kind="stable")
                ls_o = ls[ord_]
                cnt = np.bincount(inv[ord_], minlength=uniq_t.size)
                ptr = np.zeros(uniq_t.size + 1, dtype=np.int32)
                np.cumsum(cnt, out=ptr[1:])
                self._l3_by_level[ell] = (
                    np.ascontiguousarray(uniq_t, dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(ls_o, dtype=np.int32),
                    np.ascontiguousarray(self._box_to_loc[ls_o], dtype=np.int32),
                )

        self._l4_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l4_t.size > 0:
            t_lvls = self._level[l4_t]
            for ell in range(2, self._max_level + 1):
                m = t_lvls == ell
                if not np.any(m):
                    continue
                lt = l4_t[m]
                ls = l4_s[m]
                uniq_t, inv = np.unique(lt, return_inverse=True)
                ord_ = np.argsort(inv, kind="stable")
                ls_o = ls[ord_]
                cnt = np.bincount(inv[ord_], minlength=uniq_t.size)
                ptr = np.zeros(uniq_t.size + 1, dtype=np.int32)
                np.cumsum(cnt, out=ptr[1:])
                self._l4_by_level[ell] = (
                    np.ascontiguousarray(uniq_t, dtype=np.int32),
                    np.ascontiguousarray(self._box_to_loc[uniq_t], dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(ls_o, dtype=np.int32),
                )

        # 4. Select low- vs high-frequency regime per level & build operators
        kh_cross = _select_crossover_kh(self._tol, self._cfg.crossover_kh)
        self._level_ops: dict[int, _LevelOp3D] = {}
        max_low_p = 0

        for ell in range(2, self._max_level + 1):
            b_ids = self._level_boxes[ell]
            h_ell = self._root_size / float(1 << ell)
            kr_h = self._k.real * h_ell
            ki_h = self._k.imag * h_ell
            # High-frequency Rokhlin regime needs kr*H >= kh_cross and mild damping.
            # (ki*H <= 2.5 keeps exp(0.866 * ki * H) <= 9 on S^2, zero FP64 loss).
            is_high = (kr_h >= kh_cross) and (ki_h <= 2.5)
            rscale = 0.5 * math.sqrt(3.0) * h_ell
            if is_high:
                l_bw = _select_rokhlin_bandwidth(self._k, h_ell, self._tol)
                grid = _build_rokhlin_grid(self._k, h_ell, l_bw)
                # List 3/4 truncation for a point + one box (radius sqrt(3)/2 H).
                digits = max(2.0, -math.log10(max(min(self._tol, 1e-1), 1e-14)))
                x_half = 0.5 * math.sqrt(3.0) * abs(self._k) * h_ell
                l_eff = min(
                    l_bw,
                    max(
                        4,
                        math.ceil(
                                x_half
                                + 1.25
                                * (digits**0.75)
                                * (max(x_half, 1.0) ** (1.0 / 3.0))
                                + 2.0
                            ),
                    ),
                )
                self._level_ops[ell] = _LevelOp3D(
                    level=ell,
                    box_size=h_ell,
                    is_high=True,
                    p=0,
                    rscale=rscale,
                    grid=grid,
                    l_eff_list34=l_eff,
                )
            else:
                p_ord = _select_low_order(abs(self._k) * h_ell, self._tol)
                max_low_p = max(max_low_p, p_ord)
                self._level_ops[ell] = _LevelOp3D(
                    level=ell,
                    box_size=h_ell,
                    is_high=False,
                    p=p_ord,
                    rscale=rscale,
                    grid=None,
                )

        # Shared cached Wigner rotation tables for all low-frequency levels
        self._max_low_p = max_low_p
        if max_low_p > 0:
            (
                self._d_pos,
                self._d_neg,
                self._d_off,
                self._c_phi_tab,
                self._s_phi_tab,
            ) = _build_octant_wigner_tables(max_low_p)
            (
                self._rot_y_r,
                self._rot_y_i,
                self._rot_x_r,
                self._rot_x_i,
                self._rot_off,
            ) = _build_axis_wigner_tables(max_low_p)
        else:
            self._d_pos = self._d_neg = self._c_phi_tab = self._s_phi_tab = np.empty(
                0, dtype=np.float64
            )
            self._d_off = self._rot_off = np.empty(0, dtype=np.int32)
            self._rot_y_r = self._rot_y_i = self._rot_x_r = self._rot_x_i = np.empty(
                0, dtype=np.float64
            )

        # Group List-2 pairs by level and build M2L plans
        l2_by_lvl: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = self._level[l2_t]
            for ell in range(2, self._max_level + 1):
                m = l2_lvls == ell
                if np.any(m):
                    l2_by_lvl[ell] = (l2_t[m], l2_s[m])

        for ell, op in self._level_ops.items():
            n_lvl = self._level_boxes[ell].size
            if ell not in l2_by_lvl:
                continue
            lt_g, ls_g = l2_by_lvl[ell]
            lt_loc = self._box_to_loc[lt_g]
            ls_loc = self._box_to_loc[ls_g]
            dx = self._ix[lt_g] - self._ix[ls_g]
            dy = self._iy[lt_g] - self._iy[ls_g]
            dz = self._iz[lt_g] - self._iz[ls_g]

            if not op.is_high:
                op.pw_z, op.pw_y, op.pw_x = _build_pw_level_plans(
                    self._k, op.box_size, op.p, op.rscale, self._tol
                )
                # Partition List-2 pairs into 6 mutually exclusive cones:
                # ±z: |dz|>=2; ±y: |dz|<=1,|dy|>=2; ±x: |dz|<=1,|dy|<=1,|dx|>=2
                m_zp = dz >= 2
                m_zn = dz <= -2
                m_rem_z = (~m_zp) & (~m_zn)
                m_yp = m_rem_z & (dy >= 2)
                m_yn = m_rem_z & (dy <= -2)
                m_rem_y = m_rem_z & (~m_yp) & (~m_yn)
                m_xp = m_rem_y & (dx >= 2)
                m_xn = m_rem_y & (dx <= -2)

                def _build_cone_csr(
                    mask: np.ndarray,
                    du: np.ndarray,
                    dv: np.ndarray,
                    dw_abs: np.ndarray,
                    n_lvl_cur: int = n_lvl,
                    lt_cur: np.ndarray = lt_loc,
                    ls_cur: np.ndarray = ls_loc,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    if not np.any(mask):
                        return (
                            np.zeros(n_lvl_cur + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        )
                    t_c = lt_cur[mask]
                    s_c = ls_cur[mask]
                    uv_c = ((du[mask] + 3) * 7 + (dv[mask] + 3)).astype(np.int32)
                    dw_c = dw_abs[mask].astype(np.int32)
                    ord_ = np.argsort(t_c, kind="stable")
                    t_c = t_c[ord_]
                    cnt = np.bincount(t_c, minlength=n_lvl_cur)
                    ptr = np.zeros(n_lvl_cur + 1, dtype=np.int32)
                    np.cumsum(cnt, out=ptr[1:])
                    return (
                        ptr,
                        np.ascontiguousarray(s_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(uv_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(dw_c[ord_], dtype=np.int32),
                    )

                # Rotated frame offsets:
                # ±z: (u, v, w) = (dx, dy, dz)
                # ±y via R_y2z (x'=z, y'=x, z'=y): (u, v, w) = (dz, dx, dy)
                # ±x via R_x2z (x'=y, y'=z, z'=x): (u, v, w) = (dy, dz, dx)
                op.m2l_cones = {
                    "+z": _build_cone_csr(m_zp, dx, dy, dz),
                    "-z": _build_cone_csr(m_zn, dx, dy, -dz),
                    "+y": _build_cone_csr(m_yp, dz, dx, dy),
                    "-y": _build_cone_csr(m_yn, dz, dx, -dy),
                    "+x": _build_cone_csr(m_xp, dy, dz, dx),
                    "-x": _build_cone_csr(m_xn, dy, dz, -dx),
                }
            else:
                # Group List-2 pairs by canonical cousin offset (dx, dy, dz)
                code = ((dx + 3) * 49 + (dy + 3) * 7 + (dz + 3)).astype(np.int32)
                ord_ = np.argsort(code, kind="stable")
                code_s = code[ord_]
                src_s = ls_loc[ord_]
                tgt_s = lt_loc[ord_]
                uniq_codes, _starts, counts = np.unique(
                    code_s, return_index=True, return_counts=True
                )
                n_c = int(uniq_codes.size)
                c_ptr = np.zeros(n_c + 1, dtype=np.int32)
                np.cumsum(counts, out=c_ptr[1:])
                c_rad = np.empty(n_c, dtype=np.int32)
                c_dx = np.empty(n_c, dtype=np.float64)
                c_dy = np.empty(n_c, dtype=np.float64)
                c_dz = np.empty(n_c, dtype=np.float64)
                for idx_c, cc in enumerate(uniq_codes):
                    cc_i = int(cc)
                    ddx = (cc_i // 49) - 3
                    ddy = ((cc_i % 49) // 7) - 3
                    ddz = (cc_i % 7) - 3
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    c_rad[idx_c] = _R2_TO_RAD_ID[r2]
                    inv_r = 1.0 / math.sqrt(float(r2))
                    c_dx[idx_c] = ddx * inv_r
                    c_dy[idx_c] = ddy * inv_r
                    c_dz[idx_c] = ddz * inv_r
                op.rokhlin_cousins = (
                    c_rad,
                    c_dx,
                    c_dy,
                    c_dz,
                    c_ptr,
                    np.ascontiguousarray(src_s, dtype=np.int32),
                    np.ascontiguousarray(tgt_s, dtype=np.int32),
                )
                assert op.grid is not None
                n_dir = op.grid.n_dir
                n_dir_pad = (
                    (n_dir + ROKHLIN_TILE_WIDTH - 1) // ROKHLIN_TILE_WIDTH
                ) * ROKHLIN_TILE_WIDTH
                n_tiles = n_dir_pad // ROKHLIN_TILE_WIDTH
                op.rokhlin_n_dir_pad = n_dir_pad
                sx_pad = np.zeros(n_dir_pad, dtype=np.float64)
                sy_pad = np.zeros(n_dir_pad, dtype=np.float64)
                sz_pad = np.zeros(n_dir_pad, dtype=np.float64)
                sx_pad[:n_dir] = op.grid.dir_x
                sy_pad[:n_dir] = op.grid.dir_y
                sz_pad[:n_dir] = op.grid.dir_z
                op.rokhlin_sx_t = sx_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                op.rokhlin_sy_t = sy_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                op.rokhlin_sz_t = sz_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                if self._lib is not None:
                    op.rokhlin_p_src_rows = _rows(
                        np.ascontiguousarray(src_s, dtype=np.int32), offsets=c_ptr
                    )
                    op.rokhlin_p_tgt_rows = _rows(
                        np.ascontiguousarray(tgt_s, dtype=np.int32), offsets=c_ptr
                    )

        # 4b. Precompute Loopty high-frequency leaf P2M & L2P descriptors
        for ell, op in self._level_ops.items():
            if not op.is_high:
                continue
            sl_ids, _sl_locs = self._level_src_leaves[ell]
            if sl_ids.size > 0:
                op.p2m_leaf_cx = np.ascontiguousarray(
                    self._cx[sl_ids], dtype=np.float64
                )
                op.p2m_leaf_cy = np.ascontiguousarray(
                    self._cy[sl_ids], dtype=np.float64
                )
                op.p2m_leaf_cz = np.ascontiguousarray(
                    self._cz[sl_ids], dtype=np.float64
                )
                sl_cnts = (self._src_end[sl_ids] - self._src_start[sl_ids]).astype(
                    np.int32
                )
                sl_ptr = np.zeros(sl_ids.size + 1, dtype=np.int32)
                np.cumsum(sl_cnts, out=sl_ptr[1:])
                sl_vals = np.concatenate(
                    [
                        np.arange(
                            int(self._src_start[b_id]),
                            int(self._src_end[b_id]),
                            dtype=np.int32,
                        )
                        for b_id in sl_ids
                    ]
                )
                if self._lib is not None:
                    op.p2m_leaf_src_rows = _rows(sl_vals, offsets=sl_ptr)

            tl_ids, tl_locs = self._level_tgt_leaves[ell]
            if tl_ids.size > 0:
                tl_cnts = (self._tgt_end[tl_ids] - self._tgt_start[tl_ids]).astype(
                    np.int32
                )
                tgt_idx = np.concatenate(
                    [
                        np.arange(
                            int(self._tgt_start[b_id]),
                            int(self._tgt_end[b_id]),
                            dtype=np.int32,
                        )
                        for b_id in tl_ids
                    ]
                )
                tgt_loc = np.repeat(tl_locs, tl_cnts).astype(np.int32)
                tgt_box = np.repeat(tl_ids, tl_cnts)
                op.l2p_tgt_idx = np.ascontiguousarray(tgt_idx, dtype=np.int32)
                op.l2p_tgt_loc = np.ascontiguousarray(tgt_loc, dtype=np.int32)
                op.l2p_rx = np.ascontiguousarray(
                    self._tx_ord[tgt_idx] - self._cx[tgt_box], dtype=np.float64
                )
                op.l2p_ry = np.ascontiguousarray(
                    self._ty_ord[tgt_idx] - self._cy[tgt_box], dtype=np.float64
                )
                op.l2p_rz = np.ascontiguousarray(
                    self._tz_ord[tgt_idx] - self._cz[tgt_box], dtype=np.float64
                )

        # 5. Build inter-level M2M/L2L transfer operators (stored on parent ell).
        for ell in range(2, self._max_level):
            op_p = self._level_ops[ell]
            op_c = self._level_ops[ell + 1]
            if not op_p.is_high and not op_c.is_high:
                delta = 0.25 * math.sqrt(3.0) * op_p.box_size
                (
                    op_p.coax_m2m_r,
                    op_p.coax_m2m_i,
                    op_p.coax_l2l_r,
                    op_p.coax_l2l_i,
                ) = _build_coaxial_m2m_l2l(
                    op_p.p, op_c.p, self._k, op_p.rscale, op_c.rscale, delta
                )
            elif op_p.is_high and op_c.is_high:
                assert op_p.grid is not None and op_c.grid is not None
                (
                    op_p.i_even,
                    op_p.i_odd,
                    op_p.an_even,
                    op_p.an_odd,
                ) = _build_rokhlin_polar_transfer(op_c.grid, op_p.grid)
                (
                    op_p.sh_up_r,
                    op_p.sh_up_i,
                    op_p.sh_dn_r,
                    op_p.sh_dn_i,
                ) = _build_octant_phase_shifts(self._k, op_p.box_size, op_p.grid)
            elif op_p.is_high and not op_c.is_high:
                # Exact crossover bridge (low-freq child -> high-freq parent)
                assert op_p.grid is not None
                (
                    op_p.bridge_b_r,
                    op_p.bridge_b_i,
                    op_p.bridge_a_r,
                    op_p.bridge_a_i,
                ) = _build_crossover_bridge_mats(
                    op_c.p, self._k, op_c.rscale, op_p.grid
                )
                (
                    op_p.sh_up_r,
                    op_p.sh_up_i,
                    op_p.sh_dn_r,
                    op_p.sh_dn_i,
                ) = _build_octant_phase_shifts(self._k, op_p.box_size, op_p.grid)
