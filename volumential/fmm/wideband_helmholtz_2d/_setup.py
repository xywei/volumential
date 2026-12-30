# SPDX-License-Identifier: MIT
"""Adaptive quadtree construction and per-level Graf/Rokhlin operator setup."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.wideband_helmholtz_2d._math import (
    _CANONICAL_L2_BASE7,
    _CANONICAL_L2_OFFSETS,
    _L2_OFF_BASE,
    _L2_OFF_FLIP,
    _L2_OFF_ROTQ,
    _rokhlin_mode_tables,
    _scaled_bessel_seq,
    _scaled_hankel_seq,
    _select_multipole_order,
    _select_rokhlin_params,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    _SIG_CHUNK_BYTES,
    WidebandHelmholtz2DConfig,
    _build_tree_and_lists_numpy,
    _LevelOps,
    _make_readonly,
    _rows,
)


class _WidebandHelmholtz2DSetupBase:
    """Tree and per-level operator construction methods for 2D wideband FMM."""

    _config: WidebandHelmholtz2DConfig
    _k: complex
    _n_src: int
    _n_tgt: int
    _same_src_tgt: bool
    _lib: Any | None
    _ncrit: int
    _root_side: float
    _num_threads: int

    def _build_tree(
        self,
        sx: np.ndarray,
        sy: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        root_cx: float,
        root_cy: float,
        root_side: float,
    ) -> None:
        """Build the adaptive quadtree, reorder points, and assemble Lists 1--4."""
        if self._lib is not None and (self._n_src > 0 or self._n_tgt > 0):
            lib = self._lib
            src_perm = np.empty(max(1, self._n_src), dtype=np.int32)
            tgt_perm = np.empty(max(1, self._n_tgt), dtype=np.int32)
            n_boxes_arr = np.zeros(1, dtype=np.int32)
            max_lvl_arr = np.zeros(1, dtype=np.int32)
            lvl_start = np.zeros(self._config.max_level + 2, dtype=np.int32)
            lvl_end = np.zeros(self._config.max_level + 2, dtype=np.int32)
            boxes_handle_arr = np.zeros(1, dtype=np.int64)

            rc = lib.build_quadtree_2d_c(
                self._n_src,
                sx,
                sy,
                self._n_tgt,
                tx,
                ty,
                1 if self._same_src_tgt else 0,
                root_cx,
                root_cy,
                root_side,
                self._ncrit,
                self._config.max_level,
                src_perm,
                tgt_perm,
                n_boxes_arr,
                max_lvl_arr,
                lvl_start,
                lvl_end,
                boxes_handle_arr,
            )
            if rc != 0:
                raise MemoryError("AOT quadtree allocation failed")
            boxes_handle = int(boxes_handle_arr[0])
            try:
                n_boxes = int(n_boxes_arr[0])
                max_lvl = int(max_lvl_arr[0])
                level = np.empty(n_boxes, dtype=np.int32)
                ix = np.empty(n_boxes, dtype=np.int32)
                iy = np.empty(n_boxes, dtype=np.int32)
                parent = np.empty(n_boxes, dtype=np.int32)
                children = np.empty((n_boxes, 4), dtype=np.int32)
                src_start = np.empty(n_boxes, dtype=np.int32)
                src_end = np.empty(n_boxes, dtype=np.int32)
                tgt_start = np.empty(n_boxes, dtype=np.int32)
                tgt_end = np.empty(n_boxes, dtype=np.int32)
                is_leaf = np.empty(n_boxes, dtype=np.int32)
                cx = np.empty(n_boxes, dtype=np.float64)
                cy = np.empty(n_boxes, dtype=np.float64)
                side = np.empty(n_boxes, dtype=np.float64)

                lib.export_boxes_2d_c(
                    boxes_handle,
                    n_boxes,
                    level,
                    ix,
                    iy,
                    parent,
                    children,
                    src_start,
                    src_end,
                    tgt_start,
                    tgt_end,
                    is_leaf,
                    cx,
                    cy,
                    side,
                )

                lists_handle_arr = np.zeros(1, dtype=np.int64)
                rc_l = lib.build_lists_2d_c(boxes_handle, n_boxes, lists_handle_arr)
                lists_handle = int(lists_handle_arr[0])
                if rc_l != 0 or lists_handle == 0:
                    raise MemoryError("AOT interaction-list allocation failed")
                try:
                    n1_arr = np.zeros(1, dtype=np.int32)
                    n2_arr = np.zeros(1, dtype=np.int32)
                    n3_arr = np.zeros(1, dtype=np.int32)
                    n4_arr = np.zeros(1, dtype=np.int32)
                    lib.get_list_counts_2d_c(
                        lists_handle, n1_arr, n2_arr, n3_arr, n4_arr
                    )
                    n1_v = int(n1_arr[0])
                    n2_v = int(n2_arr[0])
                    n3_v = int(n3_arr[0])
                    n4_v = int(n4_arr[0])
                    l1_t = np.empty(max(1, n1_v), dtype=np.int32)
                    l1_s = np.empty(max(1, n1_v), dtype=np.int32)
                    l2_t = np.empty(max(1, n2_v), dtype=np.int32)
                    l2_s = np.empty(max(1, n2_v), dtype=np.int32)
                    l3_t = np.empty(max(1, n3_v), dtype=np.int32)
                    l3_s = np.empty(max(1, n3_v), dtype=np.int32)
                    l4_t = np.empty(max(1, n4_v), dtype=np.int32)
                    l4_s = np.empty(max(1, n4_v), dtype=np.int32)
                    lib.export_lists_2d_c(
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
                    l1_t, l1_s = l1_t[:n1_v], l1_s[:n1_v]
                    l2_t, l2_s = l2_t[:n2_v], l2_s[:n2_v]
                    l3_t, l3_s = l3_t[:n3_v], l3_s[:n3_v]
                    l4_t, l4_s = l4_t[:n4_v], l4_s[:n4_v]
                finally:
                    lib.free_lists_2d_c(lists_handle)
            finally:
                lib.free_boxes_2d_c(boxes_handle)

            src_perm = src_perm[: self._n_src]
            tgt_perm = tgt_perm[: self._n_tgt]
            lvl_start = lvl_start[: max_lvl + 1]
            lvl_end = lvl_end[: max_lvl + 1]
        else:
            td = _build_tree_and_lists_numpy(
                sx,
                sy,
                tx,
                ty,
                self._same_src_tgt,
                root_cx,
                root_cy,
                root_side,
                self._ncrit,
                self._config.max_level,
            )
            n_boxes = td["n_boxes"]
            max_lvl = td["max_level"]
            lvl_start = td["lvl_start"]
            lvl_end = td["lvl_end"]
            level = td["level"]
            ix = td["ix"]
            iy = td["iy"]
            parent = td["parent"]
            children = td["children"]
            src_start = td["src_start"]
            src_end = td["src_end"]
            tgt_start = td["tgt_start"]
            tgt_end = td["tgt_end"]
            is_leaf = td["is_leaf"]
            cx = td["cx"]
            cy = td["cy"]
            side = td["side"]
            src_perm = td["src_perm"]
            tgt_perm = td["tgt_perm"]
            l1_t, l1_s = td["l1_t"], td["l1_s"]
            l2_t, l2_s = td["l2_t"], td["l2_s"]
            l3_t, l3_s = td["l3_t"], td["l3_s"]
            l4_t, l4_s = td["l4_t"], td["l4_s"]

        self._n_boxes = n_boxes
        self._max_level = max_lvl
        self._lvl_start = lvl_start
        self._lvl_end = lvl_end
        self._level = level
        self._ix = ix
        self._iy = iy
        self._parent = parent
        self._children = children
        self._src_start = src_start
        self._src_end = src_end
        self._tgt_start = tgt_start
        self._tgt_end = tgt_end
        self._is_leaf = is_leaf
        self._cx = cx
        self._cy = cy
        self._side = side
        self._src_perm = src_perm
        self._tgt_perm = tgt_perm
        self._n_leaves = int(np.sum(is_leaf))

        # Reorder coordinates into contiguous per-box slices
        self._sx_ord = np.ascontiguousarray(sx[src_perm], dtype=np.float64)
        self._sy_ord = np.ascontiguousarray(sy[src_perm], dtype=np.float64)
        if self._same_src_tgt:
            self._tx_ord = self._sx_ord
            self._ty_ord = self._sy_ord
        else:
            self._tx_ord = np.ascontiguousarray(tx[tgt_perm], dtype=np.float64)
            self._ty_ord = np.ascontiguousarray(ty[tgt_perm], dtype=np.float64)

        # Build target-leaf CSR for List 1 (P2P)
        tgt_leaves = np.flatnonzero((is_leaf == 1) & (tgt_end > tgt_start)).astype(
            np.int32
        )
        self._tgt_leaf_ids = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
        if l1_t.size > 0 and tgt_leaves.size > 0:
            box_to_li = np.full(n_boxes, -1, dtype=np.int32)
            box_to_li[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
            li_idx = box_to_li[l1_t]
            order = np.argsort(li_idx, kind="stable")
            li_sorted = li_idx[order]
            self._l1_src_boxes = np.ascontiguousarray(l1_s[order], dtype=np.int32)
            cnts = np.bincount(li_sorted, minlength=tgt_leaves.size)
            self._l1_ptr = np.ascontiguousarray(
                np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                dtype=np.int32,
            )
        else:
            self._l1_src_boxes = np.empty(0, dtype=np.int32)
            self._l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)

        # Build per-level List-2 CSR (with canonical 0..39 offset IDs)
        self._l2_by_level: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = level[l2_t]
            dx_all = ix[l2_t] - ix[l2_s]
            dy_all = iy[l2_t] - iy[l2_s]
            # Vectorized canonical offset ID: raw = (dy+3)*7 + (dx+3)
            raw = (dy_all + 3) * 7 + (dx_all + 3)
            skip = np.where(
                raw > 32, 9, np.where(raw > 25, 6, np.where(raw > 18, 3, 0))
            )
            off_all = (raw - skip).astype(np.int32)

            for ell in range(2, max_lvl + 1):
                mask = l2_lvls == ell
                n_lvl = int(lvl_end[ell] - lvl_start[ell])
                if not np.any(mask):
                    self._l2_by_level[ell] = (
                        np.zeros(n_lvl + 1, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                    )
                    continue
                b0 = int(lvl_start[ell])
                tl = l2_t[mask] - b0
                sl = l2_s[mask] - b0
                oids = off_all[mask]
                order = np.argsort(tl, kind="stable")
                tl_s = tl[order]
                cnts = np.bincount(tl_s, minlength=n_lvl)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                self._l2_by_level[ell] = (
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                    np.ascontiguousarray(oids[order], dtype=np.int32),
                )

        # Per-source-level grouped List-3 CSR (M2P: finer src -> coarser leaf)
        self._l3_by_src_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l3_s.size > 0:
            l3_src_lvls = level[l3_s]
            for ell in range(2, max_lvl + 1):
                mask = l3_src_lvls == ell
                if not np.any(mask):
                    continue
                b0 = int(lvl_start[ell])
                tb = l3_t[mask]
                sl = l3_s[mask] - b0
                # Group by unique tgt_leaf box so OpenMP has zero race conditions
                uniq_tb, inv = np.unique(tb, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                cnts = np.bincount(inv[order], minlength=uniq_tb.size)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                self._l3_by_src_level[ell] = (
                    np.ascontiguousarray(tgt_start[uniq_tb], dtype=np.int32),
                    np.ascontiguousarray(tgt_end[uniq_tb], dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                )

        # Per-target-level grouped List-4 CSR (P2L: coarser leaf -> finer tgt)
        self._l4_by_tgt_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l4_t.size > 0:
            l4_tgt_lvls = level[l4_t]
            for ell in range(2, max_lvl + 1):
                mask = l4_tgt_lvls == ell
                if not np.any(mask):
                    continue
                b0 = int(lvl_start[ell])
                tl = l4_t[mask] - b0
                sb = l4_s[mask]
                uniq_tl, inv = np.unique(tl, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                cnts = np.bincount(inv[order], minlength=uniq_tl.size)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                sb_ord = sb[order]
                self._l4_by_tgt_level[ell] = (
                    np.ascontiguousarray(uniq_tl, dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(src_start[sb_ord], dtype=np.int32),
                    np.ascontiguousarray(src_end[sb_ord], dtype=np.int32),
                )

        # Per-level parent/child local index tables & leaf lists
        self._level_leaves_src: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._level_leaves_tgt: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_has_src: dict[int, np.ndarray] = {}

        for ell in range(2, max_lvl + 1):
            b0, b1 = int(lvl_start[ell]), int(lvl_end[ell])
            boxes_ell = np.arange(b0, b1, dtype=np.int32)
            self._level_has_src[ell] = np.ascontiguousarray(
                (src_end[boxes_ell] > src_start[boxes_ell]).astype(np.int32),
                dtype=np.int32,
            )
            ls_mask = (is_leaf[boxes_ell] == 1) & (
                src_end[boxes_ell] > src_start[boxes_ell]
            )
            ls_loc = np.flatnonzero(ls_mask).astype(np.int32)
            ls_glb = boxes_ell[ls_loc]
            self._level_leaves_src[ell] = (
                np.ascontiguousarray(ls_loc, dtype=np.int32),
                np.ascontiguousarray(src_start[ls_glb], dtype=np.int32),
                np.ascontiguousarray(src_end[ls_glb], dtype=np.int32),
                np.ascontiguousarray(cx[ls_glb], dtype=np.float64),
                np.ascontiguousarray(cy[ls_glb], dtype=np.float64),
            )
            lt_mask = (is_leaf[boxes_ell] == 1) & (
                tgt_end[boxes_ell] > tgt_start[boxes_ell]
            )
            lt_loc = np.flatnonzero(lt_mask).astype(np.int32)
            lt_glb = boxes_ell[lt_loc]
            self._level_leaves_tgt[ell] = (
                np.ascontiguousarray(lt_loc, dtype=np.int32),
                np.ascontiguousarray(tgt_start[lt_glb], dtype=np.int32),
                np.ascontiguousarray(tgt_end[lt_glb], dtype=np.int32),
                np.ascontiguousarray(cx[lt_glb], dtype=np.float64),
                np.ascontiguousarray(cy[lt_glb], dtype=np.float64),
            )

        for ell in range(2, max_lvl):
            p0, p1 = int(lvl_start[ell]), int(lvl_end[ell])
            c0, c1 = int(lvl_start[ell + 1]), int(lvl_end[ell + 1])
            ch = children[p0:p1].copy()
            ch_loc = np.where(ch >= 0, ch - c0, -1).astype(np.int32)
            self._parent_children_loc[ell] = np.ascontiguousarray(
                ch_loc, dtype=np.int32
            )

            c_boxes = np.arange(c0, c1, dtype=np.int32)
            par_loc = np.ascontiguousarray(
                (parent[c_boxes] - p0).astype(np.int32), dtype=np.int32
            )
            # Determine child quadrant from (ix % 2) | ((iy % 2) << 1)
            quad = np.ascontiguousarray(
                ((ix[c_boxes] & 1) | ((iy[c_boxes] & 1) << 1)).astype(np.int32),
                dtype=np.int32,
            )
            self._child_parent_loc[ell + 1] = (par_loc, quad)

        # Build read-only Loopty CSR/index tables for zero-overhead checking
        self._l2_d4_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for ell, (ptr, sl, oids) in self._l2_by_level.items():
            ptr64 = np.ascontiguousarray(ptr, dtype=np.int64)
            trow = np.ascontiguousarray(
                (2 * _L2_OFF_BASE[oids] + _L2_OFF_FLIP[oids]).astype(np.int32),
                dtype=np.int32,
            )
            rotq = np.ascontiguousarray(
                _L2_OFF_ROTQ[oids].astype(np.int32), dtype=np.int32
            )
            _make_readonly(ptr, sl, oids, ptr64, trow, rotq)
            self._l2_d4_by_level[ell] = (ptr64, sl, trow, rotq)

        self._m2m_csr_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._l2l_active_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for ell in range(2, max_lvl):
            ch_loc = self._parent_children_loc[ell]
            valid_mask = ch_loc >= 0
            p_rows, q_cols = np.nonzero(valid_mask)
            cnts = np.sum(valid_mask, axis=1, dtype=np.int64)
            pc_ptr = np.ascontiguousarray(
                np.concatenate(([0], np.cumsum(cnts, dtype=np.int64))),
                dtype=np.int64,
            )
            pc_child = np.ascontiguousarray(
                ch_loc[p_rows, q_cols], dtype=np.int32
            )
            pc_quad = np.ascontiguousarray(q_cols, dtype=np.int32)
            _make_readonly(pc_ptr, pc_child, pc_quad)
            self._m2m_csr_by_level[ell] = (pc_ptr, pc_child, pc_quad)

            par_loc, quad = self._child_parent_loc[ell + 1]
            act = np.flatnonzero(par_loc >= 0).astype(np.int32)
            act_par = np.ascontiguousarray(par_loc[act], dtype=np.int32)
            act_quad = np.ascontiguousarray(quad[act], dtype=np.int32)
            _make_readonly(act, act_par, act_quad)
            self._l2l_active_by_level[ell + 1] = (act, act_par, act_quad)

    def _build_level_operators(self) -> None:
        """Precompute low-frequency Graf and high-frequency Rokhlin tables."""
        self._level_ops: dict[int, _LevelOps] = {}
        if self._max_level < 2:
            return

        k = self._k
        tol = self._config.tol
        kabs = abs(k)

        # First pass: select (p, rscale, is_high, l_rok, p_sig) per level
        for ell in range(2, self._max_level + 1):
            h = self._root_side / float(1 << ell)
            p = _select_multipole_order(k, h, tol)
            is_high, l_rok, p_sig = _select_rokhlin_params(
                k, h, tol, p, self._config.crossover_kh
            )
            rscale = 1.0 if is_high else min(1.0, 0.5 * kabs * h)
            if rscale <= 0.0:
                rscale = 1.0
            self._level_ops[ell] = _LevelOps(
                level=ell,
                h=h,
                p=p,
                rscale=rscale,
                is_high=is_high,
                L_rokhlin=l_rok,
                P_sig=p_sig,
            )

        # Build M2L operators at each level ell >= 2
        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            h = op.h
            p = op.p
            if op.is_high:
                # 7 canonical D4-orbit Rokhlin diagonal tables of length p_sig
                # (5.71x smaller & faster than 40 explicit offsets; build only
                # orbits active in this level's List 2).
                l_rok = op.L_rokhlin
                p_sig = op.P_sig
                op.pack_bins, op.pack_sc_r, op.pack_sc_i = _rokhlin_mode_tables(
                    p, p_sig, 1.0, inverse_scale=False
                )
                (
                    op.unpack_bins,
                    op.unpack_sc_r,
                    op.unpack_sc_i,
                ) = _rokhlin_mode_tables(
                    p, p_sig, 1.0, inverse_scale=True
                )
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is None or l2_entry[2].size == 0:
                    continue
                active_orbit = np.zeros(7, dtype=np.int32)
                active_orbit[_L2_OFF_BASE[l2_entry[2]]] = 1

                if self._lib is not None:
                    t7_r = np.zeros((7, p_sig), dtype=np.float64)
                    t7_i = np.zeros((7, p_sig), dtype=np.float64)
                    rc = self._lib.build_rokhlin_tables_7_c(
                        l_rok,
                        p_sig,
                        h,
                        k.real,
                        k.imag,
                        active_orbit,
                        self._num_threads,
                        t7_r,
                        t7_i,
                    )
                    if rc != 0:
                        raise MemoryError("AOT Rokhlin table build failed")
                    op.T_high_r = t7_r
                    op.T_high_i = t7_i
                else:
                    t7 = np.zeros((7, p_sig), dtype=np.complex128)
                    qs = np.arange(-l_rok, l_rok + 1, dtype=np.int32)
                    iq = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                        qs & 3
                    ]
                    q_bins = np.where(qs >= 0, qs, p_sig + qs)
                    signs = np.where((np.arange(1, l_rok + 1) & 1) == 1, -1.0, 1.0)
                    for o_id, (dx, dy) in enumerate(_CANONICAL_L2_BASE7):
                        if not active_orbit[o_id]:
                            continue
                        d_len = h * math.hypot(float(dx), float(dy))
                        h_pos = _scaled_hankel_seq(l_rok, k * d_len, 1.0)
                        h_full = np.empty(2 * l_rok + 1, dtype=np.complex128)
                        h_full[l_rok:] = h_pos
                        h_full[:l_rok] = (signs * h_pos[1:])[::-1]
                        phi0 = math.atan2(float(dy), float(dx))
                        t_hat = np.zeros(p_sig, dtype=np.complex128)
                        t_hat[q_bins] = iq * h_full * np.exp(-1j * qs * phi0)
                        t7[o_id] = np.fft.ifft(t_hat) * float(p_sig)
                    op.T_high_r = np.ascontiguousarray(t7.real, dtype=np.float64)
                    op.T_high_i = np.ascontiguousarray(t7.imag, dtype=np.float64)

                # Build mirrored 14-row quadrant layout (14, 4, P_sig // 4)
                q_sig = p_sig // 4
                rev_idx = (-np.arange(p_sig, dtype=np.int32)) % p_sig
                t14_r = np.empty((14, 4, q_sig), dtype=np.float64)
                t14_i = np.empty((14, 4, q_sig), dtype=np.float64)
                for o_id in range(7):
                    t14_r[2 * o_id] = op.T_high_r[o_id].reshape(4, q_sig)
                    t14_i[2 * o_id] = op.T_high_i[o_id].reshape(4, q_sig)
                    t14_r[2 * o_id + 1] = op.T_high_r[o_id, rev_idx].reshape(
                        4, q_sig
                    )
                    t14_i[2 * o_id + 1] = op.T_high_i[o_id, rev_idx].reshape(
                        4, q_sig
                    )
                op.T14_r = np.ascontiguousarray(t14_r, dtype=np.float64)
                op.T14_i = np.ascontiguousarray(t14_i, dtype=np.float64)

                # Precompute read-only D4 M2L chunk plan for auto_checking_once
                l2_ptr64, l2_sl_ro, l2_trow, l2_rotq = self._l2_d4_by_level[ell]
                n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
                ch_b = max(1, min(n_lvl, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)))
                d4_chunks: list[Any] = []
                if self._lib is not None:
                    for cb0 in range(0, n_lvl, ch_b):
                        cb1 = min(n_lvl, cb0 + ch_b)
                        e0 = int(l2_ptr64[cb0])
                        e1 = int(l2_ptr64[cb1])
                        if e0 >= e1:
                            continue
                        if cb0 == 0 and cb1 == n_lvl:
                            ptr_u, sl_u, tr_u, rq_u = (
                                l2_ptr64,
                                l2_sl_ro,
                                l2_trow,
                                l2_rotq,
                            )
                        else:
                            ptr_u = np.ascontiguousarray(
                                l2_ptr64[cb0 : cb1 + 1] - e0, dtype=np.int64
                            )
                            sl_u = np.ascontiguousarray(
                                l2_sl_ro[e0:e1], dtype=np.int32
                            )
                            tr_u = np.ascontiguousarray(
                                l2_trow[e0:e1], dtype=np.int32
                            )
                            rq_u = np.ascontiguousarray(
                                l2_rotq[e0:e1], dtype=np.int32
                            )
                            _make_readonly(ptr_u, sl_u, tr_u, rq_u)
                        dst_b = np.arange(cb0, cb1, dtype=np.int32)
                        _make_readonly(dst_b)
                        d4_chunks.append(
                            (
                                cb0,
                                cb1,
                                e1 - e0,
                                _rows(sl_u, offsets=ptr_u),
                                _rows(tr_u, offsets=ptr_u),
                                _rows(rq_u, offsets=ptr_u),
                                dst_b,
                            )
                        )
                op.m2l_d4_chunks = tuple(d4_chunks)
            else:
                # 40 canonical low-frequency Graf M2L matrices (40, 2p+1, 2p+1)
                nterms = 2 * p + 1
                rs = op.rscale
                ns = np.arange(-p, p + 1, dtype=np.int32)
                abs_n = np.abs(ns)
                diff = ns[None, :] - ns[:, None]
                extra_exp = abs_n[:, None] + abs_n[None, :] - np.abs(diff)
                rs_pows = rs ** np.arange(0, 2 * p + 1, dtype=np.float64)
                rs_mat = rs_pows[extra_exp]

                dist_cache_low: dict[int, np.ndarray] = {}
                m2l_mats = np.zeros((40, nterms, nterms), dtype=np.complex128)
                qs = np.arange(-2 * p, 2 * p + 1, dtype=np.int32)
                diff_idx = diff + 2 * p

                for oid in range(40):
                    dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
                    dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
                    r2_int = dx * dx + dy * dy
                    if r2_int not in dist_cache_low:
                        d_len = h * math.sqrt(float(r2_int))
                        w_pos = _scaled_hankel_seq(2 * p, k * d_len, rs)
                        w_full = np.empty(4 * p + 1, dtype=np.complex128)
                        w_full[2 * p :] = w_pos
                        signs = np.where(
                            (np.arange(1, 2 * p + 1) & 1) == 1, -1.0, 1.0
                        )
                        w_full[: 2 * p] = (signs * w_pos[1:])[::-1]
                        dist_cache_low[r2_int] = w_full
                    w_full = dist_cache_low[r2_int]
                    phi_d = math.atan2(float(dy), float(dx))
                    h_ang = w_full * np.exp(1j * qs * phi_d)
                    m2l_mats[oid] = rs_mat * h_ang[diff_idx]

                op.m2l_low_r = np.ascontiguousarray(m2l_mats.real, dtype=np.float64)
                op.m2l_low_i = np.ascontiguousarray(m2l_mats.imag, dtype=np.float64)
                op.m2l_low_t_r = np.ascontiguousarray(
                    m2l_mats.real.transpose(0, 2, 1), dtype=np.float64
                )
                op.m2l_low_t_i = np.ascontiguousarray(
                    m2l_mats.imag.transpose(0, 2, 1), dtype=np.float64
                )

        # Build M2M / L2L shift operators between parent ell and child ell+1
        for ell in range(2, self._max_level):
            op_p = self._level_ops[ell]
            op_c = self._level_ops[ell + 1]
            hp = op_p.h
            d_vecs = [
                (-0.25 * hp, -0.25 * hp),
                (+0.25 * hp, -0.25 * hp),
                (-0.25 * hp, +0.25 * hp),
                (+0.25 * hp, +0.25 * hp),
            ]
            if op_p.is_high:
                p_sig_p = op_p.P_sig
                (
                    op_p.m2m_pack_bins,
                    op_p.m2m_pack_sc_r,
                    op_p.m2m_pack_sc_i,
                ) = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=False
                )
                (
                    op_p.l2l_unpack_bins,
                    op_p.l2l_unpack_sc_r,
                    op_p.l2l_unpack_sc_i,
                ) = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=True
                )
                if self._lib is not None:
                    from loopty.runtime import set_num_threads

                    from volumential.fmm._wideband_2d_kernels import (
                        ROKHLIN_CHILD_SX,
                        ROKHLIN_CHILD_SY,
                        native_c_wideband_2d_kernel,
                    )

                    if self._num_threads > 0:
                        set_num_threads(self._num_threads)
                    up_r = np.empty((4, p_sig_p), dtype=np.float64)
                    up_i = np.empty((4, p_sig_p), dtype=np.float64)
                    dn_r = np.empty((4, p_sig_p), dtype=np.float64)
                    dn_i = np.empty((4, p_sig_p), dtype=np.float64)
                    k_sh = native_c_wideband_2d_kernel(
                        "build_rokhlin_shifts",
                        "<f8",
                        parallel=(self._num_threads != 1 and p_sig_p >= 256),
                        is_real_k=(k.imag == 0.0),
                    )
                    k_sh(
                        sx_q=ROKHLIN_CHILD_SX,
                        sy_q=ROKHLIN_CHILD_SY,
                        hp=float(hp),
                        dtheta=float((2.0 * math.pi) / float(p_sig_p)),
                        kr=float(k.real),
                        ki=float(k.imag),
                        up_r=up_r,
                        up_i=up_i,
                        dn_r=dn_r,
                        dn_i=dn_i,
                    )
                    op_p.shift_up_r = up_r
                    op_p.shift_up_i = up_i
                    op_p.shift_dn_r = dn_r
                    op_p.shift_dn_i = dn_i
                else:
                    theta = (2.0 * math.pi / float(p_sig_p)) * np.arange(
                        p_sig_p, dtype=np.float64
                    )
                    cs, sn = np.cos(theta), np.sin(theta)
                    sh_up = np.empty((4, p_sig_p), dtype=np.complex128)
                    sh_dn = np.empty((4, p_sig_p), dtype=np.complex128)
                    for q, (dx, dy) in enumerate(d_vecs):
                        phase = k * (dx * cs + dy * sn)
                        sh_up[q] = np.exp(-1j * phase)
                        sh_dn[q] = np.exp(+1j * phase)
                    op_p.shift_up_r = np.ascontiguousarray(
                        sh_up.real, dtype=np.float64
                    )
                    op_p.shift_up_i = np.ascontiguousarray(
                        sh_up.imag, dtype=np.float64
                    )
                    op_p.shift_dn_r = np.ascontiguousarray(
                        sh_dn.real, dtype=np.float64
                    )
                    op_p.shift_dn_i = np.ascontiguousarray(
                        sh_dn.imag, dtype=np.float64
                    )

                # Precompute read-only chunk plans for high-freq M2M and L2L
                pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                n_lvl_p = int(self._lvl_end[ell] - self._lvl_start[ell])
                max_slots = max(4, _SIG_CHUNK_BYTES // max(16 * p_sig_p, 1))
                m2m_chunks: list[Any] = []
                if self._lib is not None and pc_child.size > 0:
                    pb0 = 0
                    while pb0 < n_lvl_p:
                        e0 = int(pc_ptr[pb0])
                        pb1 = pb0 + 1
                        while (
                            pb1 < n_lvl_p
                            and int(pc_ptr[pb1 + 1]) - e0 <= max_slots
                        ):
                            pb1 += 1
                        e1 = int(pc_ptr[pb1])
                        n_sl = e1 - e0
                        if n_sl > 0:
                            ch_sl = np.ascontiguousarray(
                                pc_child[e0:e1], dtype=np.int32
                            )
                            c_ptr_loc = np.ascontiguousarray(
                                pc_ptr[pb0 : pb1 + 1] - e0, dtype=np.int64
                            )
                            c_slots = np.arange(n_sl, dtype=np.int32)
                            c_quad = np.ascontiguousarray(
                                pc_quad[e0:e1], dtype=np.int32
                            )
                            _make_readonly(ch_sl, c_ptr_loc, c_slots, c_quad)
                            m2m_chunks.append(
                                (
                                    pb0,
                                    pb1,
                                    ch_sl,
                                    _rows(c_slots, offsets=c_ptr_loc),
                                    _rows(c_quad, offsets=c_ptr_loc),
                                )
                            )
                        pb0 = pb1
                op_p.m2m_hi_chunks = tuple(m2m_chunks)

                l2l_chunks: list[Any] = []
                if self._lib is not None and pc_child.size > 0:
                    has_ch = np.flatnonzero(np.diff(pc_ptr) > 0).astype(np.int32)
                    idx0 = 0
                    while idx0 < has_ch.size:
                        idx1 = idx0 + 1
                        c_cnt = int(
                            pc_ptr[has_ch[idx0] + 1] - pc_ptr[has_ch[idx0]]
                        )
                        while idx1 < has_ch.size:
                            add_c = int(
                                pc_ptr[has_ch[idx1] + 1] - pc_ptr[has_ch[idx1]]
                            )
                            if c_cnt + add_c > max_slots:
                                break
                            c_cnt += add_c
                            idx1 += 1
                        p_sub = np.ascontiguousarray(
                            has_ch[idx0:idx1], dtype=np.int32
                        )
                        pair_p_list: list[np.ndarray] = []
                        pair_c_list: list[np.ndarray] = []
                        pair_q_list: list[np.ndarray] = []
                        for loc_pi, p_id in enumerate(p_sub):
                            e0 = int(pc_ptr[p_id])
                            e1 = int(pc_ptr[p_id + 1])
                            pair_p_list.append(
                                np.full(e1 - e0, loc_pi, dtype=np.int32)
                            )
                            pair_c_list.append(pc_child[e0:e1])
                            pair_q_list.append(pc_quad[e0:e1])
                        pair_p = np.ascontiguousarray(
                            np.concatenate(pair_p_list), dtype=np.int32
                        )
                        pair_c = np.ascontiguousarray(
                            np.concatenate(pair_c_list), dtype=np.int32
                        )
                        pair_q = np.ascontiguousarray(
                            np.concatenate(pair_q_list), dtype=np.int32
                        )
                        _make_readonly(p_sub, pair_p, pair_c, pair_q)
                        l2l_chunks.append((p_sub, pair_p, pair_c, pair_q))
                        idx0 = idx1
                op_p.l2l_hi_chunks = tuple(l2l_chunks)
            else:
                # Low-to-low Graf M2M and L2L matrices
                p_p, p_c = op_p.p, op_c.p
                rs_p, rs_c = op_p.rscale, op_c.rscale
                d_len = 0.25 * math.sqrt(2.0) * hp
                q_max = p_p + p_c
                j_pos = _scaled_bessel_seq(q_max, k * d_len, rs_p)
                j_full = np.empty(2 * q_max + 1, dtype=np.complex128)
                j_full[q_max:] = j_pos
                signs = np.where((np.arange(1, q_max + 1) & 1) == 1, -1.0, 1.0)
                j_full[:q_max] = (signs * j_pos[1:])[::-1]

                ns_p = np.arange(-p_p, p_p + 1, dtype=np.int32)
                ns_c = np.arange(-p_c, p_c + 1, dtype=np.int32)
                rho = rs_c / rs_p

                # M2M: rho^|m| * rs_p^(|m|+|n-m|-|n|) * j_scaled * e^{-i(n-m)phi}
                diff_m2m = ns_p[:, None] - ns_c[None, :]
                exp_m2m = (
                    np.abs(ns_c)[None, :] + np.abs(diff_m2m) - np.abs(ns_p)[:, None]
                )
                scale_m2m = (rho ** np.abs(ns_c)[None, :]) * (rs_p**exp_m2m)

                # L2L: rho^|n| * rs_p^(|n|+|m-n|-|m|) * j_scaled * e^{+i(m-n)phi}
                diff_l2l = ns_p[None, :] - ns_c[:, None]
                exp_l2l = (
                    np.abs(ns_c)[:, None] + np.abs(diff_l2l) - np.abs(ns_p)[None, :]
                )
                scale_l2l = (rho ** np.abs(ns_c)[:, None]) * (rs_p**exp_l2l)

                m2m_mats = np.empty(
                    (4, 2 * p_p + 1, 2 * p_c + 1), dtype=np.complex128
                )
                l2l_mats = np.empty(
                    (4, 2 * p_c + 1, 2 * p_p + 1), dtype=np.complex128
                )
                qs_all = np.arange(-q_max, q_max + 1, dtype=np.int32)
                idx_m2m = diff_m2m + q_max
                idx_l2l = diff_l2l + q_max

                for q, (dx, dy) in enumerate(d_vecs):
                    phi_d = math.atan2(dy, dx)
                    j_neg = j_full * np.exp(-1j * qs_all * phi_d)
                    j_pos_ang = j_full * np.exp(+1j * qs_all * phi_d)
                    m2m_mats[q] = scale_m2m * j_neg[idx_m2m]
                    l2l_mats[q] = scale_l2l * j_pos_ang[idx_l2l]

                op_p.m2m_low_r = np.ascontiguousarray(
                    m2m_mats.real, dtype=np.float64
                )
                op_p.m2m_low_i = np.ascontiguousarray(
                    m2m_mats.imag, dtype=np.float64
                )
                op_p.m2m_low_t_r = np.ascontiguousarray(
                    m2m_mats.real.transpose(0, 2, 1), dtype=np.float64
                )
                op_p.m2m_low_t_i = np.ascontiguousarray(
                    m2m_mats.imag.transpose(0, 2, 1), dtype=np.float64
                )
                op_p.l2l_low_r = np.ascontiguousarray(
                    l2l_mats.real, dtype=np.float64
                )
                op_p.l2l_low_i = np.ascontiguousarray(
                    l2l_mats.imag, dtype=np.float64
                )
                op_p.l2l_low_t_r = np.ascontiguousarray(
                    l2l_mats.real.transpose(0, 2, 1), dtype=np.float64
                )
                op_p.l2l_low_t_i = np.ascontiguousarray(
                    l2l_mats.imag.transpose(0, 2, 1), dtype=np.float64
                )
