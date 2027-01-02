# SPDX-License-Identifier: MIT
"""Adaptive quadtree CSR setup and per-level Graf/Rokhlin operator builder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm._wideband_core import (
    WidebandHelmholtzBase,
    apply_num_threads,
    build_list1_csr,
    cast_contiguous as _cast,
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


class _WidebandHelmholtz2DSetupBase(WidebandHelmholtzBase):
    """Tree CSR and per-level Graf/Rokhlin operator setup for 2D wideband FMM."""

    _config: WidebandHelmholtz2DConfig
    _root_side: float

    def _build_tree(
        self, s_coords: tuple[np.ndarray, ...], t_coords: tuple[np.ndarray, ...],
        center: tuple[float, ...], root_side: float,
    ) -> None:
        """Build adaptive quadtree via shared core and assemble 2D CSR lists."""
        td = self._bind_tree_common(  # type: ignore[attr-defined]
            s_coords, t_coords, center, root_side, key_style="wh2d"
        )
        self._root_side = float(td["root_side"])
        self._lvl_start, self._lvl_end, self._side = (
            td["lvl_start"], td["lvl_end"], td["side"],
        )
        n_boxes, max_lvl = self._n_boxes, self._max_level  # type: ignore[attr-defined]
        lvl_start, lvl_end, level = self._lvl_start, self._lvl_end, self._level  # type: ignore[attr-defined]
        ix, iy, parent, children = self._ix, self._iy, self._parent, self._children  # type: ignore[attr-defined]
        src_start, src_end = self._src_start, self._src_end  # type: ignore[attr-defined]
        tgt_start, tgt_end, is_leaf = self._tgt_start, self._tgt_end, self._is_leaf  # type: ignore[attr-defined]
        cx, cy = self._cx, self._cy  # type: ignore[attr-defined]

        if self._config.include_near_field:
            self._tgt_leaf_ids, self._l1_ptr, self._l1_src_boxes = build_list1_csr(
                n_boxes, is_leaf, tgt_start, tgt_end, td["l1_t"], td["l1_s"]
            )
        else:
            self._tgt_leaf_ids = np.empty(0, dtype=np.int32)
            self._l1_ptr = np.zeros(1, dtype=np.int32)
            self._l1_src_boxes = np.empty(0, dtype=np.int32)
        self._l2_by_level: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        l2_t, l2_s = td["l2_t"], td["l2_s"]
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
                        np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
                    )
                    continue
                b0 = int(lvl_start[ell])
                tl, sl, oids = l2_t[mask] - b0, l2_s[mask] - b0, off_all[mask]
                ord_ = np.argsort(tl, kind="stable")
                ptr = np.zeros(n_lvl + 1, dtype=np.int32)
                np.cumsum(np.bincount(tl[ord_], minlength=n_lvl), out=ptr[1:])
                self._l2_by_level[ell] = (
                    ptr, np.ascontiguousarray(sl[ord_], np.int32),
                    np.ascontiguousarray(oids[ord_], np.int32),
                )

        self._l3_by_src_level = {
            ell: (
                np.ascontiguousarray(tgt_start[u_tb], np.int32),
                np.ascontiguousarray(tgt_end[u_tb], np.int32), ptr,
                np.ascontiguousarray(s_ord - int(lvl_start[ell]), np.int32),
            )
            for ell, (u_tb, ptr, s_ord) in group_pairs_by_level_csr(
                td["l3_t"], td["l3_s"], level, max_lvl, key_is_level_box=False
            ).items()
        }
        self._l4_by_tgt_level = {
            ell: (
                np.ascontiguousarray(u_tb - int(lvl_start[ell]), np.int32), ptr,
                np.ascontiguousarray(src_start[s_ord], np.int32),
                np.ascontiguousarray(src_end[s_ord], np.int32),
            )
            for ell, (u_tb, ptr, s_ord) in group_pairs_by_level_csr(
                td["l4_t"], td["l4_s"], level, max_lvl, key_is_level_box=True
            ).items()
        }

        self._level_leaves_src: dict[int, tuple[np.ndarray, ...]] = {}
        self._level_leaves_tgt: dict[int, tuple[np.ndarray, ...]] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_has_src: dict[int, np.ndarray] = {}
        for ell in range(2, max_lvl + 1):
            b0, b1 = int(lvl_start[ell]), int(lvl_end[ell])
            boxes_ell = np.arange(b0, b1, dtype=np.int32)
            has_s = (src_end[boxes_ell] > src_start[boxes_ell]).astype(np.int32)
            self._level_has_src[ell] = np.ascontiguousarray(has_s, np.int32)
            for dst_map, st_a, en_a in (
                (self._level_leaves_src, src_start, src_end),
                (self._level_leaves_tgt, tgt_start, tgt_end),
            ):
                loc = np.flatnonzero(
                    (is_leaf[boxes_ell] == 1) & (en_a[boxes_ell] > st_a[boxes_ell])
                ).astype(np.int32)
                glb = boxes_ell[loc]
                dst_map[ell] = (
                    loc, np.ascontiguousarray(st_a[glb], np.int32),
                    np.ascontiguousarray(en_a[glb], np.int32),
                    _cast(cx[glb], self._rdt), _cast(cy[glb], self._rdt),
                )

        self._l2_d4_by_level: dict[int, tuple[np.ndarray, ...]] = {}
        for ell, (ptr, sl, oids) in self._l2_by_level.items():
            ptr64 = np.ascontiguousarray(ptr, dtype=np.int64)
            trow_v = (2 * _L2_OFF_BASE[oids] + _L2_OFF_FLIP[oids]).astype(np.int32)
            trow = np.ascontiguousarray(trow_v, np.int32)
            rotq = np.ascontiguousarray(
                _L2_OFF_ROTQ[oids].astype(np.int32), np.int32
            )
            _make_readonly(ptr, sl, oids, ptr64, trow, rotq)
            self._l2_d4_by_level[ell] = (ptr64, sl, trow, rotq)

        self._m2m_csr_by_level: dict[int, tuple[np.ndarray, ...]] = {}
        self._l2l_active_by_level: dict[int, tuple[np.ndarray, ...]] = {}
        for ell in range(2, max_lvl):
            p0, p1 = int(lvl_start[ell]), int(lvl_end[ell])
            c0, c1 = int(lvl_start[ell + 1]), int(lvl_end[ell + 1])
            ch = children[p0:p1]
            ch_loc = np.ascontiguousarray(np.where(ch >= 0, ch - c0, -1), np.int32)
            self._parent_children_loc[ell] = ch_loc
            c_boxes = np.arange(c0, c1, dtype=np.int32)
            par_loc = np.ascontiguousarray(parent[c_boxes] - p0, np.int32)
            quad = np.ascontiguousarray(
                (ix[c_boxes] & 1) | ((iy[c_boxes] & 1) << 1), np.int32
            )
            self._child_parent_loc[ell + 1] = (par_loc, quad)
            valid = ch_loc >= 0
            p_rows, q_cols = np.nonzero(valid)
            pc_ptr = np.zeros(ch_loc.shape[0] + 1, dtype=np.int64)
            np.cumsum(np.sum(valid, axis=1, dtype=np.int64), out=pc_ptr[1:])
            pc_child = np.ascontiguousarray(ch_loc[p_rows, q_cols], np.int32)
            pc_quad = np.ascontiguousarray(q_cols, np.int32)
            _make_readonly(pc_ptr, pc_child, pc_quad)
            self._m2m_csr_by_level[ell] = (pc_ptr, pc_child, pc_quad)
            act = np.flatnonzero(par_loc >= 0).astype(np.int32)
            act_par = np.ascontiguousarray(par_loc[act], np.int32)
            act_quad = np.ascontiguousarray(quad[act], np.int32)
            _make_readonly(act, act_par, act_quad)
            self._l2l_active_by_level[ell + 1] = (act, act_par, act_quad)

    def _build_level_operators(self) -> None:
        """Precompute per-level low-freq Graf and high-freq Rokhlin operators."""
        self._level_ops: dict[int, _LevelOps] = {}
        if self._max_level < 2:
            return
        k, tol, kabs, rdt = self._k, self._config.tol, abs(self._k), self._rdt
        eps_m = max(5e-16, 4.0 * float(np.finfo(rdt).eps))
        for ell in range(2, self._max_level + 1):
            h = self._root_side / float(1 << ell)
            p = _select_multipole_order(k, h, tol)
            is_high, l_rok, p_sig = _select_rokhlin_params(
                k, h, tol, p, self._config.crossover_kh, eps_mach=eps_m
            )
            rs = 1.0 if is_high else min(1.0, 0.5 * kabs * h)
            self._level_ops[ell] = _LevelOps(
                level=ell, h=h, p=p, rscale=rs if rs > 0.0 else 1.0,
                is_high=is_high, L_rokhlin=l_rok, P_sig=p_sig,
            )

        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            h, p = op.h, op.p
            if op.is_high:
                p_sig = op.P_sig
                pb, pr, pi = _rokhlin_mode_tables(p, p_sig, 1.0, inverse_scale=False)
                ub, ur, ui = _rokhlin_mode_tables(p, p_sig, 1.0, inverse_scale=True)
                op.pack_bins = pb
                op.pack_sc_r, op.pack_sc_i = _cast(pr, rdt), _cast(pi, rdt)
                op.unpack_bins = ub
                op.unpack_sc_r, op.unpack_sc_i = _cast(ur, rdt), _cast(ui, rdt)
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is None or l2_entry[2].size == 0:
                    continue
                active_orbit = np.zeros(7, dtype=np.int32)
                active_orbit[_L2_OFF_BASE[l2_entry[2]]] = 1
                assert self._lib is not None
                t7_r, t7_i = self._lib.build_rokhlin_tables_7(
                    op.L_rokhlin, p_sig, h, k.real, k.imag,
                    active_orbit, self._num_threads,
                )
                t7_rc, t7_ic = _cast(t7_r, rdt), _cast(t7_i, rdt)
                q_sig = p_sig // 4
                rev = (-np.arange(p_sig, dtype=np.int32)) % p_sig
                t14_r = np.empty((14, 4, q_sig), dtype=rdt)
                t14_i = np.empty((14, 4, q_sig), dtype=rdt)
                for oid in range(7):
                    t14_r[2 * oid] = t7_rc[oid].reshape(4, q_sig)
                    t14_i[2 * oid] = t7_ic[oid].reshape(4, q_sig)
                    t14_r[2 * oid + 1] = t7_rc[oid, rev].reshape(4, q_sig)
                    t14_i[2 * oid + 1] = t7_ic[oid, rev].reshape(4, q_sig)
                op.T14_r, op.T14_i = _cast(t14_r, rdt), _cast(t14_i, rdt)
                l2_ptr64, l2_sl_ro, l2_trow, l2_rotq = self._l2_d4_by_level[ell]
                n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
                ch_b = max(1, min(n_lvl, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)))
                d4_chunks: list[Any] = []
                for cb0 in range(0, n_lvl, ch_b):
                    cb1 = min(n_lvl, cb0 + ch_b)
                    e0, e1 = int(l2_ptr64[cb0]), int(l2_ptr64[cb1])
                    if e0 >= e1:
                        continue
                    if cb0 == 0 and cb1 == n_lvl:
                        ptr_u, sl_u, tr_u, rq_u = (
                            l2_ptr64, l2_sl_ro, l2_trow, l2_rotq,
                        )
                    else:
                        ptr_u = np.ascontiguousarray(
                            l2_ptr64[cb0 : cb1 + 1] - e0, np.int64
                        )
                        sl_u = np.ascontiguousarray(l2_sl_ro[e0:e1], np.int32)
                        tr_u = np.ascontiguousarray(l2_trow[e0:e1], np.int32)
                        rq_u = np.ascontiguousarray(l2_rotq[e0:e1], np.int32)
                        _make_readonly(ptr_u, sl_u, tr_u, rq_u)
                    dst_b = np.arange(cb0, cb1, dtype=np.int32)
                    _make_readonly(dst_b)
                    d4_chunks.append((
                        cb0, cb1, e1 - e0, _rows(sl_u, offsets=ptr_u),
                        _rows(tr_u, offsets=ptr_u), _rows(rq_u, offsets=ptr_u),
                        dst_b,
                    ))
                op.m2l_d4_chunks = tuple(d4_chunks)
            else:
                nterms, rs = 2 * p + 1, op.rscale
                ns = np.arange(-p, p + 1, dtype=np.int32)
                abs_n, diff = np.abs(ns), ns[None, :] - ns[:, None]
                rs_mat = (rs ** np.arange(0, nterms, dtype=np.float64))[
                    abs_n[:, None] + abs_n[None, :] - np.abs(diff)
                ]
                dist_cache: dict[int, np.ndarray] = {}
                m2l = np.zeros((40, nterms, nterms), dtype=np.complex128)
                qs = np.arange(-2 * p, 2 * p + 1, dtype=np.int32)
                signs = np.where((np.arange(1, 2 * p + 1) & 1) == 1, -1.0, 1.0)
                for oid in range(40):
                    dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
                    dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
                    r2_i = dx * dx + dy * dy
                    if r2_i not in dist_cache:
                        z_r = k * (h * math.sqrt(float(r2_i)))
                        w_pos = _scaled_hankel_seq(2 * p, z_r, rs)
                        w_full = np.empty(4 * p + 1, dtype=np.complex128)
                        w_full[2 * p :] = w_pos
                        w_full[: 2 * p] = (signs * w_pos[1:])[::-1]
                        dist_cache[r2_i] = w_full
                    m2l[oid] = rs_mat * (
                        dist_cache[r2_i] * np.exp(1j * qs * math.atan2(dy, dx))
                    )[diff + 2 * p]
                op.m2l_low_t_r = _cast(m2l.real.transpose(0, 2, 1), rdt)
                op.m2l_low_t_i = _cast(m2l.imag.transpose(0, 2, 1), rdt)

        for ell in range(2, self._max_level):
            op_p, op_c = self._level_ops[ell], self._level_ops[ell + 1]
            hp = op_p.h
            if op_p.is_high:
                p_sig_p = op_p.P_sig
                mb, mr, mi = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=False
                )
                lb, lr, li = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=True
                )
                op_p.m2m_pack_bins = mb
                op_p.m2m_pack_sc_r = _cast(mr, rdt)
                op_p.m2m_pack_sc_i = _cast(mi, rdt)
                op_p.l2l_unpack_bins = lb
                op_p.l2l_unpack_sc_r, op_p.l2l_unpack_sc_i = (
                    _cast(lr, rdt), _cast(li, rdt),
                )
                from volumential.fmm._wideband_2d_kernels import (
                    ROKHLIN_CHILD_SX,
                    ROKHLIN_CHILD_SY,
                    native_c_wideband_2d_kernel,
                )

                apply_num_threads(self._num_threads)
                up_r = np.empty((4, p_sig_p), dtype=rdt)
                up_i = np.empty((4, p_sig_p), dtype=rdt)
                dn_r = np.empty((4, p_sig_p), dtype=rdt)
                dn_i = np.empty((4, p_sig_p), dtype=rdt)
                native_c_wideband_2d_kernel(
                    "build_rokhlin_shifts", self._r_str,
                    parallel=(self._num_threads != 1 and p_sig_p >= 256),
                    is_real_k=(k.imag == 0.0),
                )(
                    sx_q=_cast(ROKHLIN_CHILD_SX, rdt),
                    sy_q=_cast(ROKHLIN_CHILD_SY, rdt),
                    hp=rdt.type(hp),
                    dtheta=rdt.type((2.0 * math.pi) / float(p_sig_p)),
                    kr=rdt.type(k.real), ki=rdt.type(k.imag),
                    up_r=up_r, up_i=up_i, dn_r=dn_r, dn_i=dn_i,
                )
                op_p.shift_up_r, op_p.shift_up_i = up_r, up_i
                op_p.shift_dn_r, op_p.shift_dn_i = dn_r, dn_i
                pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                n_lvl_p = int(self._lvl_end[ell] - self._lvl_start[ell])
                max_sl = max(4, _SIG_CHUNK_BYTES // max(16 * p_sig_p, 1))
                m2m_ch: list[Any] = []
                l2l_ch: list[Any] = []
                if self._lib is not None and pc_child.size > 0:
                    pb0 = 0
                    while pb0 < n_lvl_p:
                        e0, pb1 = int(pc_ptr[pb0]), pb0 + 1
                        while pb1 < n_lvl_p and int(pc_ptr[pb1 + 1]) - e0 <= max_sl:
                            pb1 += 1
                        e1 = int(pc_ptr[pb1])
                        if e1 > e0:
                            ch_sl = np.ascontiguousarray(pc_child[e0:e1], np.int32)
                            c_ptr_loc = np.ascontiguousarray(
                                pc_ptr[pb0 : pb1 + 1] - e0, np.int64
                            )
                            c_slots = np.arange(e1 - e0, dtype=np.int32)
                            c_quad = np.ascontiguousarray(pc_quad[e0:e1], np.int32)
                            _make_readonly(ch_sl, c_ptr_loc, c_slots, c_quad)
                            m2m_ch.append((
                                pb0, pb1, ch_sl, _rows(c_slots, offsets=c_ptr_loc),
                                _rows(c_quad, offsets=c_ptr_loc),
                            ))
                        pb0 = pb1
                    has_ch = np.flatnonzero(np.diff(pc_ptr) > 0).astype(np.int32)
                    idx0 = 0
                    while idx0 < has_ch.size:
                        idx1 = idx0 + 1
                        cnt = int(pc_ptr[has_ch[idx0] + 1] - pc_ptr[has_ch[idx0]])
                        while idx1 < has_ch.size:
                            h1 = has_ch[idx1]
                            add_c = int(pc_ptr[h1 + 1] - pc_ptr[h1])
                            if cnt + add_c > max_sl:
                                break
                            cnt += add_c
                            idx1 += 1
                        p_sub = np.ascontiguousarray(has_ch[idx0:idx1], np.int32)
                        pp_l, pc_l, pq_l = [], [], []
                        for loc_pi, pid in enumerate(p_sub):
                            e0, e1 = int(pc_ptr[pid]), int(pc_ptr[pid + 1])
                            pp_l.append(np.full(e1 - e0, loc_pi, dtype=np.int32))
                            pc_l.append(pc_child[e0:e1])
                            pq_l.append(pc_quad[e0:e1])
                        pair_p = np.ascontiguousarray(np.concatenate(pp_l), np.int32)
                        pair_c = np.ascontiguousarray(np.concatenate(pc_l), np.int32)
                        pair_q = np.ascontiguousarray(np.concatenate(pq_l), np.int32)
                        _make_readonly(p_sub, pair_p, pair_c, pair_q)
                        l2l_ch.append((p_sub, pair_p, pair_c, pair_q))
                        idx0 = idx1
                op_p.m2m_hi_chunks, op_p.l2l_hi_chunks = tuple(m2m_ch), tuple(l2l_ch)
            else:
                p_p, p_c, rs_p, rs_c = op_p.p, op_c.p, op_p.rscale, op_c.rscale
                q_max = p_p + p_c
                z_sh = k * (0.25 * math.sqrt(2.0) * hp)
                j_pos = _scaled_bessel_seq(q_max, z_sh, rs_p)
                j_full = np.empty(2 * q_max + 1, dtype=np.complex128)
                j_full[q_max:] = j_pos
                signs = np.where((np.arange(1, q_max + 1) & 1) == 1, -1.0, 1.0)
                j_full[:q_max] = (signs * j_pos[1:])[::-1]
                ns_p = np.arange(-p_p, p_p + 1, dtype=np.int32)
                ns_c = np.arange(-p_c, p_c + 1, dtype=np.int32)
                ap, ac, rho = np.abs(ns_p), np.abs(ns_c), rs_c / rs_p
                dm = ns_p[:, None] - ns_c[None, :]
                sm = (rho ** ac[None, :]) * (
                    rs_p ** (ac[None, :] + np.abs(dm) - ap[:, None])
                )
                dl = ns_p[None, :] - ns_c[:, None]
                sl_m = (rho ** ac[:, None]) * (
                    rs_p ** (ac[:, None] + np.abs(dl) - ap[None, :])
                )
                m2m_m = np.empty((4, 2 * p_p + 1, 2 * p_c + 1), dtype=np.complex128)
                l2l_m = np.empty((4, 2 * p_c + 1, 2 * p_p + 1), dtype=np.complex128)
                qs_all = np.arange(-q_max, q_max + 1, dtype=np.int32)
                d_vecs = (
                    (-0.25 * hp, -0.25 * hp), (+0.25 * hp, -0.25 * hp),
                    (-0.25 * hp, +0.25 * hp), (+0.25 * hp, +0.25 * hp),
                )
                for q, (dx, dy) in enumerate(d_vecs):
                    phi_d = math.atan2(dy, dx)
                    jm = (j_full * np.exp(-1j * qs_all * phi_d))[dm + q_max]
                    jl = (j_full * np.exp(+1j * qs_all * phi_d))[dl + q_max]
                    m2m_m[q], l2l_m[q] = sm * jm, sl_m * jl
                op_p.m2m_low_t_r = _cast(m2m_m.real.transpose(0, 2, 1), rdt)
                op_p.m2m_low_t_i = _cast(m2m_m.imag.transpose(0, 2, 1), rdt)
                op_p.l2l_low_t_r = _cast(l2l_m.real.transpose(0, 2, 1), rdt)
                op_p.l2l_low_t_i = _cast(l2l_m.imag.transpose(0, 2, 1), rdt)
