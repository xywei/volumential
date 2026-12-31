# SPDX-License-Identifier: MIT
"""Adaptive quadtree CSR setup and per-level Graf/Rokhlin operator builder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm._wideband_core import (
    build_adaptive_tree_pair_dict,
    build_list1_csr,
    group_pairs_by_level_csr,
    make_readonly as _make_readonly,
    rows_view as _rows,
)
from volumential.fmm.wideband_helmholtz_2d._math import (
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
    _LevelOps,
)


def _cast_opt(arr: np.ndarray, rdt: np.dtype[Any]) -> np.ndarray:
    """Return contiguous array cast to ``rdt``."""
    return np.ascontiguousarray(arr, dtype=rdt)


class _WidebandHelmholtz2DSetupBase:
    """Tree CSR and per-level Graf/Rokhlin operator setup for 2D wideband FMM."""

    _config: WidebandHelmholtz2DConfig
    _k: complex
    _rdt: np.dtype[Any]
    _r_str: str
    _c_str: str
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
        """Build adaptive quadtree via shared core and assemble 2D CSR lists."""
        td = build_adaptive_tree_pair_dict(
            2,
            (sx, sy),
            (tx, ty),
            same_src_tgt=self._same_src_tgt,
            root_center=(root_cx, root_cy),
            root_side=root_side,
            ncrit=self._ncrit,
            max_level=self._config.max_level,
            use_native_c=bool(self._config.use_native_c),
            key_style="wh2d",
        )
        self._root_side = float(td["root_side"])
        n_boxes = int(td["n_boxes"])
        max_lvl = int(td["max_level"])
        lvl_start = td["lvl_start"]
        lvl_end = td["lvl_end"]
        level = td["level"]
        ix, iy = td["ix"], td["iy"]
        parent, children = td["parent"], td["children"]
        src_start, src_end = td["src_start"], td["src_end"]
        tgt_start, tgt_end = td["tgt_start"], td["tgt_end"]
        is_leaf = td["is_leaf"]
        cx = _cast_opt(td["cx"], self._rdt)
        cy = _cast_opt(td["cy"], self._rdt)
        src_perm, tgt_perm = td["src_perm"], td["tgt_perm"]
        l1_t, l1_s = td["l1_t"], td["l1_s"]
        l2_t, l2_s = td["l2_t"], td["l2_s"]
        l3_t, l3_s = td["l3_t"], td["l3_s"]
        l4_t, l4_s = td["l4_t"], td["l4_s"]

        self._n_boxes = n_boxes
        self._max_level = max_lvl
        self._lvl_start = lvl_start
        self._lvl_end = lvl_end
        self._level = level
        self._ix, self._iy = ix, iy
        self._parent, self._children = parent, children
        self._src_start, self._src_end = src_start, src_end
        self._tgt_start, self._tgt_end = tgt_start, tgt_end
        self._is_leaf = is_leaf
        self._cx, self._cy = cx, cy
        self._side = td["side"]
        self._src_perm, self._tgt_perm = src_perm, tgt_perm
        self._n_leaves = int(np.sum(is_leaf))

        self._sx_ord = _cast_opt(sx[src_perm], self._rdt)
        self._sy_ord = _cast_opt(sy[src_perm], self._rdt)
        if self._same_src_tgt:
            self._tx_ord, self._ty_ord = self._sx_ord, self._sy_ord
        else:
            self._tx_ord = _cast_opt(tx[tgt_perm], self._rdt)
            self._ty_ord = _cast_opt(ty[tgt_perm], self._rdt)

        # List 1 target-leaf CSR
        self._tgt_leaf_ids, self._l1_ptr, self._l1_src_boxes = build_list1_csr(
            n_boxes, is_leaf, tgt_start, tgt_end, l1_t, l1_s
        )

        # Per-level List-2 CSR with canonical 0..39 offset IDs
        self._l2_by_level: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = level[l2_t]
            raw = (iy[l2_t] - iy[l2_s] + 3) * 7 + (ix[l2_t] - ix[l2_s] + 3)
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
                cnts = np.bincount(tl[order], minlength=n_lvl)
                ptr = np.zeros(n_lvl + 1, dtype=np.int32)
                np.cumsum(cnts, out=ptr[1:])
                self._l2_by_level[ell] = (
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                    np.ascontiguousarray(oids[order], dtype=np.int32),
                )

        # Grouped List-3 (by source level) & List-4 (by target level) CSRs
        self._l3_by_src_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {
            ell: (
                np.ascontiguousarray(tgt_start[u_tb], dtype=np.int32),
                np.ascontiguousarray(tgt_end[u_tb], dtype=np.int32),
                ptr,
                np.ascontiguousarray(s_ord - int(lvl_start[ell]), dtype=np.int32),
            )
            for ell, (u_tb, ptr, s_ord) in group_pairs_by_level_csr(
                l3_t, l3_s, level, max_lvl, key_is_level_box=False
            ).items()
        }
        self._l4_by_tgt_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {
            ell: (
                np.ascontiguousarray(u_tb - int(lvl_start[ell]), dtype=np.int32),
                ptr,
                np.ascontiguousarray(src_start[s_ord], dtype=np.int32),
                np.ascontiguousarray(src_end[s_ord], dtype=np.int32),
            )
            for ell, (u_tb, ptr, s_ord) in group_pairs_by_level_csr(
                l4_t, l4_s, level, max_lvl, key_is_level_box=True
            ).items()
        }

        # Per-level leaf lists & parent-child local tables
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
            ls_loc = np.flatnonzero(
                (is_leaf[boxes_ell] == 1)
                & (src_end[boxes_ell] > src_start[boxes_ell])
            ).astype(np.int32)
            ls_glb = boxes_ell[ls_loc]
            self._level_leaves_src[ell] = (
                ls_loc,
                np.ascontiguousarray(src_start[ls_glb], dtype=np.int32),
                np.ascontiguousarray(src_end[ls_glb], dtype=np.int32),
                _cast_opt(cx[ls_glb], self._rdt),
                _cast_opt(cy[ls_glb], self._rdt),
            )
            lt_loc = np.flatnonzero(
                (is_leaf[boxes_ell] == 1)
                & (tgt_end[boxes_ell] > tgt_start[boxes_ell])
            ).astype(np.int32)
            lt_glb = boxes_ell[lt_loc]
            self._level_leaves_tgt[ell] = (
                lt_loc,
                np.ascontiguousarray(tgt_start[lt_glb], dtype=np.int32),
                np.ascontiguousarray(tgt_end[lt_glb], dtype=np.int32),
                _cast_opt(cx[lt_glb], self._rdt),
                _cast_opt(cy[lt_glb], self._rdt),
            )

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
            p0, p1 = int(lvl_start[ell]), int(lvl_end[ell])
            c0, c1 = int(lvl_start[ell + 1]), int(lvl_end[ell + 1])
            ch = children[p0:p1]
            ch_loc = np.ascontiguousarray(
                np.where(ch >= 0, ch - c0, -1), dtype=np.int32
            )
            self._parent_children_loc[ell] = ch_loc
            c_boxes = np.arange(c0, c1, dtype=np.int32)
            par_loc = np.ascontiguousarray(parent[c_boxes] - p0, dtype=np.int32)
            quad = np.ascontiguousarray(
                (ix[c_boxes] & 1) | ((iy[c_boxes] & 1) << 1), dtype=np.int32
            )
            self._child_parent_loc[ell + 1] = (par_loc, quad)

            valid = ch_loc >= 0
            p_rows, q_cols = np.nonzero(valid)
            pc_ptr = np.zeros(ch_loc.shape[0] + 1, dtype=np.int64)
            np.cumsum(np.sum(valid, axis=1, dtype=np.int64), out=pc_ptr[1:])
            pc_child = np.ascontiguousarray(ch_loc[p_rows, q_cols], dtype=np.int32)
            pc_quad = np.ascontiguousarray(q_cols, dtype=np.int32)
            _make_readonly(pc_ptr, pc_child, pc_quad)
            self._m2m_csr_by_level[ell] = (pc_ptr, pc_child, pc_quad)

            act = np.flatnonzero(par_loc >= 0).astype(np.int32)
            act_par = np.ascontiguousarray(par_loc[act], dtype=np.int32)
            act_quad = np.ascontiguousarray(quad[act], dtype=np.int32)
            _make_readonly(act, act_par, act_quad)
            self._l2l_active_by_level[ell + 1] = (act, act_par, act_quad)

    def _build_level_operators(self) -> None:
        """Precompute per-level low-freq Graf and high-freq Rokhlin operators."""
        self._level_ops: dict[int, _LevelOps] = {}
        if self._max_level < 2:
            return
        k = self._k
        tol = self._config.tol
        kabs = abs(k)
        rdt = self._rdt

        for ell in range(2, self._max_level + 1):
            h = self._root_side / float(1 << ell)
            p = _select_multipole_order(k, h, tol)
            is_high, l_rok, p_sig = _select_rokhlin_params(
                k,
                h,
                tol,
                p,
                self._config.crossover_kh,
                eps_mach=max(5e-16, 4.0 * float(np.finfo(rdt).eps)),
            )
            rscale = 1.0 if is_high else min(1.0, 0.5 * kabs * h)
            self._level_ops[ell] = _LevelOps(
                level=ell,
                h=h,
                p=p,
                rscale=rscale if rscale > 0.0 else 1.0,
                is_high=is_high,
                L_rokhlin=l_rok,
                P_sig=p_sig,
            )

        # Per-level M2L operators
        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            h, p = op.h, op.p
            if op.is_high:
                l_rok, p_sig = op.L_rokhlin, op.P_sig
                pb, pr, pi = _rokhlin_mode_tables(p, p_sig, 1.0, inverse_scale=False)
                ub, ur, ui = _rokhlin_mode_tables(p, p_sig, 1.0, inverse_scale=True)
                op.pack_bins, op.pack_sc_r, op.pack_sc_i = (
                    pb,
                    _cast_opt(pr, rdt),
                    _cast_opt(pi, rdt),
                )
                op.unpack_bins, op.unpack_sc_r, op.unpack_sc_i = (
                    ub,
                    _cast_opt(ur, rdt),
                    _cast_opt(ui, rdt),
                )
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is None or l2_entry[2].size == 0:
                    continue
                active_orbit = np.zeros(7, dtype=np.int32)
                active_orbit[_L2_OFF_BASE[l2_entry[2]]] = 1
                assert self._lib is not None
                t7_r, t7_i = self._lib.build_rokhlin_tables_7(
                    l_rok, p_sig, h, k.real, k.imag, active_orbit, self._num_threads
                )
                t7_r_c = _cast_opt(t7_r, rdt)
                t7_i_c = _cast_opt(t7_i, rdt)
                q_sig = p_sig // 4
                rev_idx = (-np.arange(p_sig, dtype=np.int32)) % p_sig
                t14_r = np.empty((14, 4, q_sig), dtype=rdt)
                t14_i = np.empty((14, 4, q_sig), dtype=rdt)
                for o_id in range(7):
                    t14_r[2 * o_id] = t7_r_c[o_id].reshape(4, q_sig)
                    t14_i[2 * o_id] = t7_i_c[o_id].reshape(4, q_sig)
                    t14_r[2 * o_id + 1] = t7_r_c[o_id, rev_idx].reshape(4, q_sig)
                    t14_i[2 * o_id + 1] = t7_i_c[o_id, rev_idx].reshape(4, q_sig)
                op.T14_r = np.ascontiguousarray(t14_r, dtype=rdt)
                op.T14_i = np.ascontiguousarray(t14_i, dtype=rdt)

                l2_ptr64, l2_sl_ro, l2_trow, l2_rotq = self._l2_d4_by_level[ell]
                n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
                ch_b = max(1, min(n_lvl, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)))
                d4_chunks: list[Any] = []
                if self._lib is not None:
                    for cb0 in range(0, n_lvl, ch_b):
                        cb1 = min(n_lvl, cb0 + ch_b)
                        e0, e1 = int(l2_ptr64[cb0]), int(l2_ptr64[cb1])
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
                nterms = 2 * p + 1
                rs = op.rscale
                ns = np.arange(-p, p + 1, dtype=np.int32)
                abs_n = np.abs(ns)
                diff = ns[None, :] - ns[:, None]
                rs_mat = (rs ** np.arange(0, 2 * p + 1, dtype=np.float64))[
                    abs_n[:, None] + abs_n[None, :] - np.abs(diff)
                ]
                dist_cache: dict[int, np.ndarray] = {}
                m2l_mats = np.zeros((40, nterms, nterms), dtype=np.complex128)
                qs = np.arange(-2 * p, 2 * p + 1, dtype=np.int32)
                diff_idx = diff + 2 * p
                signs = np.where((np.arange(1, 2 * p + 1) & 1) == 1, -1.0, 1.0)
                for oid in range(40):
                    dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
                    dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
                    r2_int = dx * dx + dy * dy
                    if r2_int not in dist_cache:
                        w_pos = _scaled_hankel_seq(
                            2 * p, k * (h * math.sqrt(float(r2_int))), rs
                        )
                        w_full = np.empty(4 * p + 1, dtype=np.complex128)
                        w_full[2 * p :] = w_pos
                        w_full[: 2 * p] = (signs * w_pos[1:])[::-1]
                        dist_cache[r2_int] = w_full
                    h_ang = dist_cache[r2_int] * np.exp(1j * qs * math.atan2(dy, dx))
                    m2l_mats[oid] = rs_mat * h_ang[diff_idx]
                op.m2l_low_t_r = _cast_opt(m2l_mats.real.transpose(0, 2, 1), rdt)
                op.m2l_low_t_i = _cast_opt(m2l_mats.imag.transpose(0, 2, 1), rdt)

        # Inter-level M2M / L2L shift operators
        for ell in range(2, self._max_level):
            op_p, op_c = self._level_ops[ell], self._level_ops[ell + 1]
            hp = op_p.h
            d_vecs = [
                (-0.25 * hp, -0.25 * hp),
                (+0.25 * hp, -0.25 * hp),
                (-0.25 * hp, +0.25 * hp),
                (+0.25 * hp, +0.25 * hp),
            ]
            if op_p.is_high:
                p_sig_p = op_p.P_sig
                mb, mr, mi = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=False
                )
                lb, lr, li = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=True
                )
                op_p.m2m_pack_bins = mb
                op_p.m2m_pack_sc_r = _cast_opt(mr, rdt)
                op_p.m2m_pack_sc_i = _cast_opt(mi, rdt)
                op_p.l2l_unpack_bins = lb
                op_p.l2l_unpack_sc_r = _cast_opt(lr, rdt)
                op_p.l2l_unpack_sc_i = _cast_opt(li, rdt)

                from volumential.fmm._wideband_2d_kernels import (
                    ROKHLIN_CHILD_SX,
                    ROKHLIN_CHILD_SY,
                    native_c_wideband_2d_kernel,
                )
                from volumential.fmm._wideband_core import apply_num_threads

                apply_num_threads(self._num_threads)
                up_r = np.empty((4, p_sig_p), dtype=rdt)
                up_i = np.empty((4, p_sig_p), dtype=rdt)
                dn_r = np.empty((4, p_sig_p), dtype=rdt)
                dn_i = np.empty((4, p_sig_p), dtype=rdt)
                native_c_wideband_2d_kernel(
                    "build_rokhlin_shifts",
                    self._r_str,
                    parallel=(self._num_threads != 1 and p_sig_p >= 256),
                    is_real_k=(k.imag == 0.0),
                )(
                    sx_q=_cast_opt(ROKHLIN_CHILD_SX, rdt),
                    sy_q=_cast_opt(ROKHLIN_CHILD_SY, rdt),
                    hp=rdt.type(hp),
                    dtheta=rdt.type((2.0 * math.pi) / float(p_sig_p)),
                    kr=rdt.type(k.real),
                    ki=rdt.type(k.imag),
                    up_r=up_r,
                    up_i=up_i,
                    dn_r=dn_r,
                    dn_i=dn_i,
                )
                op_p.shift_up_r, op_p.shift_up_i = up_r, up_i
                op_p.shift_dn_r, op_p.shift_dn_i = dn_r, dn_i

                # Precompute chunk plans for high-freq M2M & L2L
                pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                n_lvl_p = int(self._lvl_end[ell] - self._lvl_start[ell])
                max_slots = max(4, _SIG_CHUNK_BYTES // max(16 * p_sig_p, 1))
                m2m_chunks: list[Any] = []
                l2l_chunks: list[Any] = []
                if self._lib is not None and pc_child.size > 0:
                    pb0 = 0
                    while pb0 < n_lvl_p:
                        e0 = int(pc_ptr[pb0])
                        pb1 = pb0 + 1
                        while (
                            pb1 < n_lvl_p and int(pc_ptr[pb1 + 1]) - e0 <= max_slots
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
                    has_ch = np.flatnonzero(np.diff(pc_ptr) > 0).astype(np.int32)
                    idx0 = 0
                    while idx0 < has_ch.size:
                        idx1 = idx0 + 1
                        c_cnt = int(pc_ptr[has_ch[idx0] + 1] - pc_ptr[has_ch[idx0]])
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
                        pp_l, pc_l, pq_l = [], [], []
                        for loc_pi, p_id in enumerate(p_sub):
                            e0, e1 = int(pc_ptr[p_id]), int(pc_ptr[p_id + 1])
                            pp_l.append(np.full(e1 - e0, loc_pi, dtype=np.int32))
                            pc_l.append(pc_child[e0:e1])
                            pq_l.append(pc_quad[e0:e1])
                        pair_p = np.ascontiguousarray(
                            np.concatenate(pp_l), dtype=np.int32
                        )
                        pair_c = np.ascontiguousarray(
                            np.concatenate(pc_l), dtype=np.int32
                        )
                        pair_q = np.ascontiguousarray(
                            np.concatenate(pq_l), dtype=np.int32
                        )
                        _make_readonly(p_sub, pair_p, pair_c, pair_q)
                        l2l_chunks.append((p_sub, pair_p, pair_c, pair_q))
                        idx0 = idx1
                op_p.m2m_hi_chunks = tuple(m2m_chunks)
                op_p.l2l_hi_chunks = tuple(l2l_chunks)
            else:
                p_p, p_c = op_p.p, op_c.p
                rs_p, rs_c = op_p.rscale, op_c.rscale
                q_max = p_p + p_c
                j_pos = _scaled_bessel_seq(
                    q_max, k * (0.25 * math.sqrt(2.0) * hp), rs_p
                )
                j_full = np.empty(2 * q_max + 1, dtype=np.complex128)
                j_full[q_max:] = j_pos
                signs = np.where((np.arange(1, q_max + 1) & 1) == 1, -1.0, 1.0)
                j_full[:q_max] = (signs * j_pos[1:])[::-1]
                ns_p = np.arange(-p_p, p_p + 1, dtype=np.int32)
                ns_c = np.arange(-p_c, p_c + 1, dtype=np.int32)
                rho = rs_c / rs_p
                diff_m2m = ns_p[:, None] - ns_c[None, :]
                scale_m2m = (rho ** np.abs(ns_c)[None, :]) * (
                    rs_p
                    ** (
                        np.abs(ns_c)[None, :]
                        + np.abs(diff_m2m)
                        - np.abs(ns_p)[:, None]
                    )
                )
                diff_l2l = ns_p[None, :] - ns_c[:, None]
                scale_l2l = (rho ** np.abs(ns_c)[:, None]) * (
                    rs_p
                    ** (
                        np.abs(ns_c)[:, None]
                        + np.abs(diff_l2l)
                        - np.abs(ns_p)[None, :]
                    )
                )
                m2m_mats = np.empty(
                    (4, 2 * p_p + 1, 2 * p_c + 1), dtype=np.complex128
                )
                l2l_mats = np.empty(
                    (4, 2 * p_c + 1, 2 * p_p + 1), dtype=np.complex128
                )
                qs_all = np.arange(-q_max, q_max + 1, dtype=np.int32)
                for q, (dx, dy) in enumerate(d_vecs):
                    phi_d = math.atan2(dy, dx)
                    m2m_mats[q] = (
                        scale_m2m
                        * (j_full * np.exp(-1j * qs_all * phi_d))[diff_m2m + q_max]
                    )
                    l2l_mats[q] = (
                        scale_l2l
                        * (j_full * np.exp(+1j * qs_all * phi_d))[diff_l2l + q_max]
                    )
                op_p.m2m_low_t_r = _cast_opt(m2m_mats.real.transpose(0, 2, 1), rdt)
                op_p.m2m_low_t_i = _cast_opt(m2m_mats.imag.transpose(0, 2, 1), rdt)
                op_p.l2l_low_t_r = _cast_opt(l2l_mats.real.transpose(0, 2, 1), rdt)
                op_p.l2l_low_t_i = _cast_opt(l2l_mats.imag.transpose(0, 2, 1), rdt)
