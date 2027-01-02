# SPDX-License-Identifier: MIT
"""Adaptive octree and per-level operator setup for 3D wideband Helmholtz FMM."""

from __future__ import annotations

import math
import time

import numpy as np

from volumential.fmm._wideband_core import (
    WidebandHelmholtzBase,
    build_list1_csr,
    cast_contiguous as _cast,
    group_pairs_by_level_csr,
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
    _rows,
)


class _WidebandHelmholtz3DSetupBase(WidebandHelmholtzBase):
    """Tree and per-level operator setup methods for 3D wideband Helmholtz FMM."""

    def _setup_3d(
        self, sources: np.ndarray, *, targets: np.ndarray | None = None,
        config: WidebandHelmholtz3DConfig | None = None,
    ) -> None:
        cfg = config if config is not None else WidebandHelmholtz3DConfig()
        alpha = _INV_4PI if cfg.normalization == "green" else 1.0
        s_coords, t_coords, center, root_size = self._init_common_setup(  # type: ignore[attr-defined]
            sources, targets, cfg, alpha=alpha, load_lib=_load_c_lib,
            pts_dtype=np.dtype(np.float64), pad_rel=1e-7, min_span=1e-12,
            auto_ncrit=_select_default_ncrit,
        )
        t_tree0 = time.perf_counter()
        td = self._bind_tree_common(  # type: ignore[attr-defined]
            s_coords, t_coords, center, root_size, key_style="wh3d"
        )
        self._root_size = float(td.get("root_side", root_size))
        self._size = td["size"]
        self._tree_s = time.perf_counter() - t_tree0
        t_setup0 = time.perf_counter()
        self._build_csr_and_level_ops(
            td["l1_tgt"], td["l1_src"], td["l2_tgt"], td["l2_src"],
            td["l3_tgt"], td["l3_src"], td["l4_tgt"], td["l4_src"],
        )
        self._setup_s = time.perf_counter() - t_setup0

    def _build_csr_and_level_ops(
        self, l1_t: np.ndarray, l1_s: np.ndarray, l2_t: np.ndarray,
        l2_s: np.ndarray, l3_t: np.ndarray, l3_s: np.ndarray,
        l4_t: np.ndarray, l4_s: np.ndarray,
    ) -> None:
        """Organize Lists 1--4 into CSR buffers and precompute level operators."""
        rdt = self._rdt  # type: ignore[attr-defined]
        extra_t: list[np.ndarray] = []
        extra_s: list[np.ndarray] = []
        if l3_s.size > 0:
            sm3 = (self._src_end[l3_s] - self._src_start[l3_s]) <= 48
            if np.any(sm3):
                extra_t.append(l3_t[sm3])
                extra_s.append(l3_s[sm3])
                l3_t, l3_s = l3_t[~sm3], l3_s[~sm3]
        if l4_t.size > 0:
            sm4 = (self._is_leaf[l4_t] == 1) & (
                (self._tgt_end[l4_t] - self._tgt_start[l4_t]) <= 48
            )
            if np.any(sm4):
                extra_t.append(l4_t[sm4])
                extra_s.append(l4_s[sm4])
                l4_t, l4_s = l4_t[~sm4], l4_s[~sm4]
        if extra_t:
            l34_t = np.concatenate(extra_t)
            l34_s = np.concatenate(extra_s)
            (
                self._l34_p2p_tgt_leaves,
                self._l34_p2p_ptr,
                self._l34_p2p_src_boxes,
            ) = build_list1_csr(
                self._n_boxes, self._is_leaf, self._tgt_start, self._tgt_end,
                l34_t, l34_s, sort_by_tgt_start=True,
            )
        else:
            self._l34_p2p_tgt_leaves = np.empty(0, dtype=np.int32)
            self._l34_p2p_ptr = np.zeros(1, dtype=np.int32)
            self._l34_p2p_src_boxes = np.empty(0, dtype=np.int32)

        if self._cfg.include_near_field:
            self._l1_tgt_leaves, self._l1_ptr, self._l1_src_boxes = build_list1_csr(
                self._n_boxes, self._is_leaf, self._tgt_start, self._tgt_end,
                l1_t, l1_s, sort_by_tgt_start=True,
            )
        else:
            self._l1_tgt_leaves = np.empty(0, dtype=np.int32)
            self._l1_ptr = np.zeros(1, dtype=np.int32)
            self._l1_src_boxes = np.empty(0, dtype=np.int32)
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
            for dst, st, en in (
                (self._level_src_leaves, self._src_start, self._src_end),
                (self._level_tgt_leaves, self._tgt_start, self._tgt_end),
            ):
                loc = np.flatnonzero(
                    (self._is_leaf[b_ids] == 1) & (en[b_ids] > st[b_ids])
                ).astype(np.int32)
                dst[ell] = (
                    np.ascontiguousarray(b_ids[loc], np.int32),
                    np.ascontiguousarray(loc, np.int32),
                )
        for ell in range(2, self._max_level):
            p_ids, c_ids = self._level_boxes[ell], self._level_boxes[ell + 1]
            ch_raw = self._children[p_ids]
            self._parent_children_loc[ell] = np.ascontiguousarray(
                np.where(ch_raw >= 0, self._box_to_loc[np.maximum(ch_raw, 0)], -1),
                np.int32,
            )
            oct_c = (
                (self._ix[c_ids] & 1) | ((self._iy[c_ids] & 1) << 1)
                | ((self._iz[c_ids] & 1) << 2)
            ).astype(np.int32)
            p_ids_l = self._box_to_loc[self._parent[c_ids]]
            self._child_parent_loc[ell + 1] = (
                np.ascontiguousarray(p_ids_l, np.int32),
                np.ascontiguousarray(oct_c, np.int32),
            )

        self._l3_by_level = {
            ell: (
                u_t, ptr, ls_o,
                np.ascontiguousarray(self._box_to_loc[ls_o], np.int32),
            )
            for ell, (u_t, ptr, ls_o) in group_pairs_by_level_csr(
                l3_t, l3_s, self._level, self._max_level, key_is_level_box=False
            ).items()
        }
        self._l4_by_level = {
            ell: (
                u_t, np.ascontiguousarray(self._box_to_loc[u_t], np.int32),
                ptr, ls_o,
            )
            for ell, (u_t, ptr, ls_o) in group_pairs_by_level_csr(
                l4_t, l4_s, self._level, self._max_level, key_is_level_box=True
            ).items()
        }

        cfg, k, tol = self._cfg, self._k, self._tol  # type: ignore[attr-defined]
        kh_cross = _select_crossover_kh(tol, cfg.crossover_kh)
        if rdt == np.float32 and cfg.crossover_kh is None:
            kh_cross = max(kh_cross, 14.0)
        max_h_amp = 2.5e3 if rdt == np.float64 else 32.0
        digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))

        self._level_ops: dict[int, _LevelOp3D] = {}
        max_low_p = 0
        for ell in range(2, self._max_level + 1):
            h_ell = self._root_size / float(1 << ell)
            is_high = (k.real * h_ell >= kh_cross) and (k.imag * h_ell <= 2.5)
            rscale = 0.5 * math.sqrt(3.0) * h_ell
            if is_high:
                l_bw = _select_rokhlin_bandwidth(k, h_ell, tol, max_h_amp=max_h_amp)
                grid = _build_rokhlin_grid(k, h_ell, l_bw)
                xh = 0.5 * math.sqrt(3.0) * abs(k) * h_ell
                l_e = math.ceil(
                    xh + 1.25 * (digits**0.75) * (max(xh, 1.0) ** (1.0 / 3.0)) + 2.0
                )
                l_eff = min(l_bw, max(4, l_e))
                self._level_ops[ell] = _LevelOp3D(
                    level=ell, box_size=h_ell, is_high=True, p=0, rscale=rscale,
                    grid=grid, l_eff_list34=l_eff,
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
                p_ord = _select_low_order(abs(k) * h_ell, tol)
                max_low_p = max(max_low_p, p_ord)
                self._level_ops[ell] = _LevelOp3D(
                    level=ell, box_size=h_ell, is_high=False, p=p_ord,
                    rscale=rscale, grid=None,
                )

        self._max_low_p = max_low_p
        if max_low_p > 0:
            (
                self._d_pos, self._d_neg, self._d_off,
                self._c_phi_tab, self._s_phi_tab,
            ) = _build_octant_wigner_tables(max_low_p)
            (
                self._rot_y_r, self._rot_y_i, self._rot_x_r,
                self._rot_x_i, self._rot_off,
            ) = _build_axis_wigner_tables(max_low_p)
        else:
            e64, e32 = np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
            self._d_pos = self._d_neg = self._c_phi_tab = self._s_phi_tab = e64
            self._rot_y_r = self._rot_y_i = self._rot_x_r = self._rot_x_i = e64
            self._d_off = self._rot_off = e32

        l2_by_lvl: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = self._level[l2_t]
            for ell in range(2, self._max_level + 1):
                m = l2_lvls == ell
                if np.any(m):
                    l2_by_lvl[ell] = (l2_t[m], l2_s[m])

        for ell, op in self._level_ops.items():
            n_lvl = self._level_boxes[ell].size
            if ell in l2_by_lvl:
                lt_g, ls_g = l2_by_lvl[ell]
                lt_loc, ls_loc = self._box_to_loc[lt_g], self._box_to_loc[ls_g]
                dx = self._ix[lt_g] - self._ix[ls_g]
                dy = self._iy[lt_g] - self._iy[ls_g]
                dz = self._iz[lt_g] - self._iz[ls_g]
                if not op.is_high:
                    op.pw_z, op.pw_y, op.pw_x = _build_pw_level_plans(
                        k, op.box_size, op.p, op.rscale, tol
                    )
                    m_zp, m_zn = dz >= 2, dz <= -2
                    m_rz = (~m_zp) & (~m_zn)
                    m_yp, m_yn = m_rz & (dy >= 2), m_rz & (dy <= -2)
                    m_ry = m_rz & (~m_yp) & (~m_yn)

                    def _cone(
                        mask: np.ndarray, du: np.ndarray, dv: np.ndarray,
                        dw_abs: np.ndarray, nc: int = n_lvl,
                        ltc: np.ndarray = lt_loc, lsc: np.ndarray = ls_loc,
                    ) -> tuple[np.ndarray, ...]:
                        if not np.any(mask):
                            e = np.empty(0, dtype=np.int32)
                            return np.zeros(nc + 1, dtype=np.int32), e, e, e
                        tc = ltc[mask]
                        o = np.argsort(tc, kind="stable")
                        ptr = np.zeros(nc + 1, dtype=np.int32)
                        np.cumsum(np.bincount(tc[o], minlength=nc), out=ptr[1:])
                        uv = ((du[mask] + 3) * 7 + (dv[mask] + 3)).astype(np.int32)
                        return (
                            ptr, np.ascontiguousarray(lsc[mask][o], np.int32),
                            np.ascontiguousarray(uv[o], np.int32),
                            np.ascontiguousarray(dw_abs[mask][o], np.int32),
                        )

                    op.m2l_cones = {
                        "+z": _cone(m_zp, dx, dy, dz),
                        "-z": _cone(m_zn, dx, dy, -dz),
                        "+y": _cone(m_yp, dz, dx, dy),
                        "-y": _cone(m_yn, dz, dx, -dy),
                        "+x": _cone(m_ry & (dx >= 2), dy, dz, dx),
                        "-x": _cone(m_ry & (dx <= -2), dy, dz, -dx),
                    }
                else:
                    s_code = (dx + 3) * 49 + (dy + 3) * 7 + (dz + 3)
                    code = s_code.astype(np.int32)
                    ord_ = np.argsort(code, kind="stable")
                    src_s = np.ascontiguousarray(ls_loc[ord_], np.int32)
                    tgt_s = np.ascontiguousarray(lt_loc[ord_], np.int32)
                    uc, cnts = np.unique(code[ord_], return_counts=True)
                    n_c = int(uc.size)
                    c_ptr = np.zeros(n_c + 1, dtype=np.int32)
                    np.cumsum(cnts, out=c_ptr[1:])
                    c_rad = np.empty(n_c, dtype=np.int32)
                    c_dx, c_dy, c_dz = (
                        np.empty(n_c, dtype=rdt), np.empty(n_c, dtype=rdt),
                        np.empty(n_c, dtype=rdt),
                    )
                    for idx_c, cc in enumerate(uc):
                        ci = int(cc)
                        ddx = (ci // 49) - 3
                        ddy, ddz = ((ci % 49) // 7) - 3, (ci % 7) - 3
                        r2 = ddx * ddx + ddy * ddy + ddz * ddz
                        c_rad[idx_c] = _R2_TO_RAD_ID[r2]
                        inv_r = 1.0 / math.sqrt(float(r2))
                        c_dx[idx_c], c_dy[idx_c], c_dz[idx_c] = (
                            ddx * inv_r, ddy * inv_r, ddz * inv_r,
                        )
                    op.rokhlin_cousins = (
                        c_rad, c_dx, c_dy, c_dz, c_ptr, src_s, tgt_s,
                    )
                    assert op.grid is not None
                    nd, tw = op.grid.n_dir, ROKHLIN_TILE_WIDTH
                    ndp = ((nd + tw - 1) // tw) * tw
                    nt_t = ndp // tw
                    op.rokhlin_n_dir_pad = ndp
                    sxp = np.zeros(ndp, rdt)
                    syp = np.zeros(ndp, rdt)
                    szp = np.zeros(ndp, rdt)
                    sxp[:nd], syp[:nd], szp[:nd] = (
                        op.grid.dir_x, op.grid.dir_y, op.grid.dir_z,
                    )
                    op.rokhlin_sx_t = sxp.reshape(nt_t, tw)
                    op.rokhlin_sy_t = syp.reshape(nt_t, tw)
                    op.rokhlin_sz_t = szp.reshape(nt_t, tw)
                    if self._lib is not None:  # type: ignore[attr-defined]
                        op.rokhlin_p_src_rows = _rows(src_s, offsets=c_ptr)
                        op.rokhlin_p_tgt_rows = _rows(tgt_s, offsets=c_ptr)

            if op.is_high:
                sl_ids, _ = self._level_src_leaves[ell]
                if sl_ids.size > 0:
                    op.p2m_leaf_cx = _cast(self._cx_f64[sl_ids], rdt)
                    op.p2m_leaf_cy = _cast(self._cy_f64[sl_ids], rdt)
                    op.p2m_leaf_cz = _cast(self._cz_f64[sl_ids], rdt)
                    sl_ptr = np.zeros(sl_ids.size + 1, dtype=np.int32)
                    sl_c = self._src_end[sl_ids] - self._src_start[sl_ids]
                    np.cumsum(sl_c, out=sl_ptr[1:])
                    ss, se = self._src_start, self._src_end
                    sl_vals = np.concatenate([
                        np.arange(int(ss[b]), int(se[b]), dtype=np.int32)
                        for b in sl_ids
                    ])
                    if self._lib is not None:  # type: ignore[attr-defined]
                        op.p2m_leaf_src_rows = _rows(sl_vals, offsets=sl_ptr)
                tl_ids, tl_locs = self._level_tgt_leaves[ell]
                if tl_ids.size > 0:
                    ts, te = self._tgt_start, self._tgt_end
                    tl_cnts = (te[tl_ids] - ts[tl_ids]).astype(np.int32)
                    t_idx = np.concatenate([
                        np.arange(int(ts[b]), int(te[b]), dtype=np.int32)
                        for b in tl_ids
                    ])
                    t_box = np.repeat(tl_ids, tl_cnts)
                    op.l2p_tgt_idx = np.ascontiguousarray(t_idx, np.int32)
                    op.l2p_tgt_loc = np.ascontiguousarray(
                        np.repeat(tl_locs, tl_cnts), np.int32
                    )
                    op.l2p_rx = _cast(self._tx_ord[t_idx] - self._cx[t_box], rdt)
                    op.l2p_ry = _cast(self._ty_ord[t_idx] - self._cy[t_box], rdt)
                    op.l2p_rz = _cast(self._tz_ord[t_idx] - self._cz[t_box], rdt)

        for ell in range(2, self._max_level):
            op_p, op_c = self._level_ops[ell], self._level_ops[ell + 1]
            if not op_p.is_high and not op_c.is_high:
                cm_r, cm_i, cl_r, cl_i = _build_coaxial_m2m_l2l(
                    op_p.p, op_c.p, k, op_p.rscale, op_c.rscale,
                    0.25 * math.sqrt(3.0) * op_p.box_size,
                )
                op_p.coax_m2m_r, op_p.coax_m2m_i = cm_r, cm_i
                op_p.coax_l2l_r, op_p.coax_l2l_i = cl_r, cl_i
            elif op_p.is_high:
                assert op_p.grid is not None
                if op_c.is_high:
                    assert op_c.grid is not None
                    op_p.i_even, op_p.i_odd, op_p.an_even, op_p.an_odd = (
                        _build_rokhlin_polar_transfer(op_c.grid, op_p.grid)
                    )
                else:
                    br, bi, ar, ai = _build_crossover_bridge_mats(
                        op_c.p, k, op_c.rscale, op_p.grid
                    )
                    op_p.bridge_b_r, op_p.bridge_b_i = br, bi
                    op_p.bridge_a_r, op_p.bridge_a_i = ar, ai
                op_p.sh_up_r, op_p.sh_up_i, op_p.sh_dn_r, op_p.sh_dn_i = (
                    _build_octant_phase_shifts(k, op_p.box_size, op_p.grid)
                )
