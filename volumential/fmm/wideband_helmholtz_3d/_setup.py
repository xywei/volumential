# SPDX-License-Identifier: MIT
"""Adaptive octree and per-level operator setup for 3D wideband Helmholtz FMM."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from volumential.fmm._wideband_core import (
    build_adaptive_tree_pair_dict,
    build_list1_csr,
    compute_bounding_box,
    group_pairs_by_level_csr,
    resolve_wideband_dtype,
)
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
    _LevelOp3D,
    _load_c_lib,
    _normalize_points_3d,
    _rows,
)


def _cast(arr: np.ndarray, rdt: np.dtype[Any]) -> np.ndarray:
    """Return a C-contiguous view/copy cast to ``rdt``."""
    return np.ascontiguousarray(arr, dtype=rdt)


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
        self._config = self._cfg
        self._k = complex(self._cfg.k)
        self._tol = float(self._cfg.tol)
        self._alpha = _INV_4PI if self._cfg.normalization == "green" else 1.0
        self._cdt, self._rdt, self._c_str, self._r_str = resolve_wideband_dtype(
            self._cfg.dtype
        )
        self._lib = _load_c_lib(self._r_str)
        self._backend = (
            "c99_openmp"
            if (self._lib is not None and self._cfg.use_native_c)
            else "loopty_serial"
        )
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

        t_tree0 = time.perf_counter()
        center, root_size = compute_bounding_box(
            (sx, sy, sz),
            (tx, ty, tz),
            same_src_tgt=self._same_src_tgt,
            pad_rel=1e-7,
            min_span=1e-12,
        )
        self._root_size = root_size
        self._ncrit = (
            int(self._cfg.ncrit)
            if self._cfg.ncrit is not None
            else _select_default_ncrit(
                self._n_src, self._n_tgt, self._tol, abs(self._k) * root_size
            )
        )

        td = build_adaptive_tree_pair_dict(
            3,
            (sx, sy, sz),
            (tx, ty, tz),
            same_src_tgt=self._same_src_tgt,
            root_center=center,
            root_side=root_size,
            ncrit=self._ncrit,
            max_level=self._cfg.max_level,
            use_native_c=bool(self._cfg.use_native_c),
            key_style="wh3d",
        )
        self._root_size = float(td.get("root_side", root_size))
        self._n_boxes = int(td["n_boxes"])
        self._n_leaves = int(td["n_leaves"])
        self._max_level = int(td["max_level"])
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
        self._cx_f64 = np.ascontiguousarray(td["cx"], dtype=np.float64)
        self._cy_f64 = np.ascontiguousarray(td["cy"], dtype=np.float64)
        self._cz_f64 = np.ascontiguousarray(td["cz"], dtype=np.float64)
        self._cx = _cast(self._cx_f64, self._rdt)
        self._cy = _cast(self._cy_f64, self._rdt)
        self._cz = _cast(self._cz_f64, self._rdt)
        self._size = td["size"]
        self._src_perm = td["src_perm"]
        self._tgt_perm = td["tgt_perm"]

        self._sx_ord = _cast(sx[self._src_perm], self._rdt)
        self._sy_ord = _cast(sy[self._src_perm], self._rdt)
        self._sz_ord = _cast(sz[self._src_perm], self._rdt)
        if self._same_src_tgt:
            self._tx_ord, self._ty_ord, self._tz_ord = (
                self._sx_ord,
                self._sy_ord,
                self._sz_ord,
            )
        else:
            self._tx_ord = _cast(tx[self._tgt_perm], self._rdt)
            self._ty_ord = _cast(ty[self._tgt_perm], self._rdt)
            self._tz_ord = _cast(tz[self._tgt_perm], self._rdt)
        self._tree_s = time.perf_counter() - t_tree0

        t_setup0 = time.perf_counter()
        self._build_csr_and_level_ops(
            td["l1_tgt"],
            td["l1_src"],
            td["l2_tgt"],
            td["l2_src"],
            td["l3_tgt"],
            td["l3_src"],
            td["l4_tgt"],
            td["l4_src"],
        )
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
        rdt = self._rdt
        p2p_thresh = 48
        extra_l1_t: list[np.ndarray] = []
        extra_l1_s: list[np.ndarray] = []
        if l3_s.size > 0:
            small_l3 = (self._src_end[l3_s] - self._src_start[l3_s]) <= p2p_thresh
            if np.any(small_l3):
                extra_l1_t.append(l3_t[small_l3])
                extra_l1_s.append(l3_s[small_l3])
                l3_t, l3_s = l3_t[~small_l3], l3_s[~small_l3]
        if l4_t.size > 0:
            small_l4 = (self._is_leaf[l4_t] == 1) & (
                (self._tgt_end[l4_t] - self._tgt_start[l4_t]) <= p2p_thresh
            )
            if np.any(small_l4):
                extra_l1_t.append(l4_t[small_l4])
                extra_l1_s.append(l4_s[small_l4])
                l4_t, l4_s = l4_t[~small_l4], l4_s[~small_l4]
        if extra_l1_t:
            l1_t = np.concatenate([l1_t, *extra_l1_t])
            l1_s = np.concatenate([l1_s, *extra_l1_s])

        self._l1_tgt_leaves, self._l1_ptr, self._l1_src_boxes = build_list1_csr(
            self._n_boxes,
            self._is_leaf,
            self._tgt_start,
            self._tgt_end,
            l1_t,
            l1_s,
            sort_by_tgt_start=True,
        )

        # Level-local indexing for levels 2..max_level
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
            sl_loc = np.flatnonzero(
                (self._is_leaf[b_ids] == 1)
                & (self._src_end[b_ids] > self._src_start[b_ids])
            ).astype(np.int32)
            self._level_src_leaves[ell] = (
                np.ascontiguousarray(b_ids[sl_loc], dtype=np.int32),
                np.ascontiguousarray(sl_loc, dtype=np.int32),
            )
            tl_loc = np.flatnonzero(
                (self._is_leaf[b_ids] == 1)
                & (self._tgt_end[b_ids] > self._tgt_start[b_ids])
            ).astype(np.int32)
            self._level_tgt_leaves[ell] = (
                np.ascontiguousarray(b_ids[tl_loc], dtype=np.int32),
                np.ascontiguousarray(tl_loc, dtype=np.int32),
            )

        for ell in range(2, self._max_level):
            p_ids = self._level_boxes[ell]
            c_ids = self._level_boxes[ell + 1]
            ch_raw = self._children[p_ids]
            self._parent_children_loc[ell] = np.ascontiguousarray(
                np.where(ch_raw >= 0, self._box_to_loc[np.maximum(ch_raw, 0)], -1),
                dtype=np.int32,
            )
            oct_c = (
                (self._ix[c_ids] & 1)
                | ((self._iy[c_ids] & 1) << 1)
                | ((self._iz[c_ids] & 1) << 2)
            ).astype(np.int32)
            self._child_parent_loc[ell + 1] = (
                np.ascontiguousarray(
                    self._box_to_loc[self._parent[c_ids]], dtype=np.int32
                ),
                np.ascontiguousarray(oct_c, dtype=np.int32),
            )

        # Group List 3 by source box level and List 4 by target box level
        self._l3_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {
            ell: (
                u_t,
                ptr,
                ls_o,
                np.ascontiguousarray(self._box_to_loc[ls_o], dtype=np.int32),
            )
            for ell, (u_t, ptr, ls_o) in group_pairs_by_level_csr(
                l3_t, l3_s, self._level, self._max_level, key_is_level_box=False
            ).items()
        }
        self._l4_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {
            ell: (
                u_t,
                np.ascontiguousarray(self._box_to_loc[u_t], dtype=np.int32),
                ptr,
                ls_o,
            )
            for ell, (u_t, ptr, ls_o) in group_pairs_by_level_csr(
                l4_t, l4_s, self._level, self._max_level, key_is_level_box=True
            ).items()
        }

        # Select low- vs high-frequency regime per level & build operators
        kh_cross = _select_crossover_kh(self._tol, self._cfg.crossover_kh)
        if rdt == np.float32 and self._cfg.crossover_kh is None:
            kh_cross = max(kh_cross, 14.0)
        max_h_amp = 2.5e3 if rdt == np.float64 else 32.0

        self._level_ops: dict[int, _LevelOp3D] = {}
        max_low_p = 0
        for ell in range(2, self._max_level + 1):
            h_ell = self._root_size / float(1 << ell)
            is_high = (self._k.real * h_ell >= kh_cross) and (
                self._k.imag * h_ell <= 2.5
            )
            rscale = 0.5 * math.sqrt(3.0) * h_ell
            if is_high:
                l_bw = _select_rokhlin_bandwidth(
                    self._k, h_ell, self._tol, max_h_amp=max_h_amp
                )
                grid = _build_rokhlin_grid(self._k, h_ell, l_bw)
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
                    rokhlin_c_rev_r=_cast(grid.c_rev_r, rdt),
                    rokhlin_c_rev_i=_cast(grid.c_rev_i, rdt),
                    rokhlin_a_rev=_cast(grid.a_rev, rdt),
                    rokhlin_b_rev=_cast(grid.b_rev, rdt),
                    rokhlin_dir_x=_cast(grid.dir_x, rdt),
                    rokhlin_dir_y=_cast(grid.dir_y, rdt),
                    rokhlin_dir_z=_cast(grid.dir_z, rdt),
                    rokhlin_weights=_cast(grid.weights, rdt),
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
                m_zp = dz >= 2
                m_zn = dz <= -2
                m_rem_z = (~m_zp) & (~m_zn)
                m_yp = m_rem_z & (dy >= 2)
                m_yn = m_rem_z & (dy <= -2)
                m_rem_y = m_rem_z & (~m_yp) & (~m_yn)
                m_xp = m_rem_y & (dx >= 2)
                m_xn = m_rem_y & (dx <= -2)

                def _cone_csr(
                    mask: np.ndarray,
                    du: np.ndarray,
                    dv: np.ndarray,
                    dw_abs: np.ndarray,
                    n_cur: int = n_lvl,
                    lt_c: np.ndarray = lt_loc,
                    ls_c: np.ndarray = ls_loc,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    if not np.any(mask):
                        return (
                            np.zeros(n_cur + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        )
                    t_c = lt_c[mask]
                    ord_ = np.argsort(t_c, kind="stable")
                    cnt = np.bincount(t_c[ord_], minlength=n_cur)
                    ptr = np.zeros(n_cur + 1, dtype=np.int32)
                    np.cumsum(cnt, out=ptr[1:])
                    uv_c = ((du[mask] + 3) * 7 + (dv[mask] + 3)).astype(np.int32)
                    return (
                        ptr,
                        np.ascontiguousarray(ls_c[mask][ord_], dtype=np.int32),
                        np.ascontiguousarray(uv_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(dw_abs[mask][ord_], dtype=np.int32),
                    )

                op.m2l_cones = {
                    "+z": _cone_csr(m_zp, dx, dy, dz),
                    "-z": _cone_csr(m_zn, dx, dy, -dz),
                    "+y": _cone_csr(m_yp, dz, dx, dy),
                    "-y": _cone_csr(m_yn, dz, dx, -dy),
                    "+x": _cone_csr(m_xp, dy, dz, dx),
                    "-x": _cone_csr(m_xn, dy, dz, -dx),
                }
            else:
                code = ((dx + 3) * 49 + (dy + 3) * 7 + (dz + 3)).astype(np.int32)
                ord_ = np.argsort(code, kind="stable")
                src_s = np.ascontiguousarray(ls_loc[ord_], dtype=np.int32)
                tgt_s = np.ascontiguousarray(lt_loc[ord_], dtype=np.int32)
                uniq_codes, counts = np.unique(code[ord_], return_counts=True)
                n_c = int(uniq_codes.size)
                c_ptr = np.zeros(n_c + 1, dtype=np.int32)
                np.cumsum(counts, out=c_ptr[1:])
                c_rad = np.empty(n_c, dtype=np.int32)
                c_dx = np.empty(n_c, dtype=rdt)
                c_dy = np.empty(n_c, dtype=rdt)
                c_dz = np.empty(n_c, dtype=rdt)
                for idx_c, cc in enumerate(uniq_codes):
                    cc_i = int(cc)
                    ddx, ddy, ddz = (
                        (cc_i // 49) - 3,
                        ((cc_i % 49) // 7) - 3,
                        (cc_i % 7) - 3,
                    )
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    c_rad[idx_c] = _R2_TO_RAD_ID[r2]
                    inv_r = 1.0 / math.sqrt(float(r2))
                    c_dx[idx_c] = ddx * inv_r
                    c_dy[idx_c] = ddy * inv_r
                    c_dz[idx_c] = ddz * inv_r
                op.rokhlin_cousins = (c_rad, c_dx, c_dy, c_dz, c_ptr, src_s, tgt_s)
                assert op.grid is not None
                n_dir = op.grid.n_dir
                n_dir_pad = (
                    (n_dir + ROKHLIN_TILE_WIDTH - 1) // ROKHLIN_TILE_WIDTH
                ) * ROKHLIN_TILE_WIDTH
                n_tiles = n_dir_pad // ROKHLIN_TILE_WIDTH
                op.rokhlin_n_dir_pad = n_dir_pad
                sx_pad = np.zeros(n_dir_pad, dtype=rdt)
                sy_pad = np.zeros(n_dir_pad, dtype=rdt)
                sz_pad = np.zeros(n_dir_pad, dtype=rdt)
                sx_pad[:n_dir] = op.grid.dir_x
                sy_pad[:n_dir] = op.grid.dir_y
                sz_pad[:n_dir] = op.grid.dir_z
                op.rokhlin_sx_t = sx_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                op.rokhlin_sy_t = sy_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                op.rokhlin_sz_t = sz_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                if self._lib is not None:
                    op.rokhlin_p_src_rows = _rows(src_s, offsets=c_ptr)
                    op.rokhlin_p_tgt_rows = _rows(tgt_s, offsets=c_ptr)

        # Precompute Loopty high-frequency leaf P2M & L2P descriptors
        for ell, op in self._level_ops.items():
            if not op.is_high:
                continue
            sl_ids, _sl_locs = self._level_src_leaves[ell]
            if sl_ids.size > 0:
                op.p2m_leaf_cx = _cast(self._cx_f64[sl_ids], rdt)
                op.p2m_leaf_cy = _cast(self._cy_f64[sl_ids], rdt)
                op.p2m_leaf_cz = _cast(self._cz_f64[sl_ids], rdt)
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
                tgt_box = np.repeat(tl_ids, tl_cnts)
                op.l2p_tgt_idx = np.ascontiguousarray(tgt_idx, dtype=np.int32)
                op.l2p_tgt_loc = np.ascontiguousarray(
                    np.repeat(tl_locs, tl_cnts), dtype=np.int32
                )
                op.l2p_rx = _cast(self._tx_ord[tgt_idx] - self._cx[tgt_box], rdt)
                op.l2p_ry = _cast(self._ty_ord[tgt_idx] - self._cy[tgt_box], rdt)
                op.l2p_rz = _cast(self._tz_ord[tgt_idx] - self._cz[tgt_box], rdt)

        # Build inter-level M2M/L2L transfer operators (stored on parent ell)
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
