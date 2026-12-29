# SPDX-License-Identifier: MIT
"""Streaming upward, M2L, List-3/4, and downward far-field passes for 3D FMM."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm.wideband_helmholtz_3d.specs import (
    _DUMMY_F64,
    _DUMMY_I32,
    ROKHLIN_TILE_WIDTH,
    native_c_wideband_3d_kernel,
)


def _run_far_field_3d(
    self: Any,
    lib: Any | None,
    *,
    n_tgt: int,
    has_chg: bool,
    cr: np.ndarray,
    ci: np.ndarray,
    has_dip: bool,
    pxr: np.ndarray,
    pxi: np.ndarray,
    pyr: np.ndarray,
    pyi: np.ndarray,
    pzr: np.ndarray,
    pzi: np.ndarray,
    kr: float,
    ki: float,
    is_real_k: bool,
    nt: int,
    use_par: bool,
    pg: int,
    pot_r: np.ndarray,
    pot_i: np.ndarray,
    gx_r: np.ndarray,
    gx_i: np.ndarray,
    gy_r: np.ndarray,
    gy_i: np.ndarray,
    gz_r: np.ndarray,
    gz_i: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Execute level-streaming upward, M2L, List-3/4, downward, and L2P passes."""
    p2m_s = upward_s = m2l_s = downward_s = l2p_s = list3_s = list4_s = 0.0
    live_far_bytes = 0
    peak_far_bytes = 0

    def _track_add(nbytes: int) -> None:
        nonlocal live_far_bytes, peak_far_bytes
        live_far_bytes += nbytes
        peak_far_bytes = max(peak_far_bytes, live_far_bytes)

    def _track_sub(nbytes: int) -> None:
        nonlocal live_far_bytes
        live_far_bytes = max(0, live_far_bytes - nbytes)

    l_bufs_r: dict[int, np.ndarray] = {}
    l_bufs_i: dict[int, np.ndarray] = {}
    l_bufs_c: dict[int, np.ndarray] = {}
    prev_mr: np.ndarray | None = None
    prev_mi: np.ndarray | None = None
    prev_mc: np.ndarray | None = None
    prev_bytes = 0

    # (A) Streaming Upward Pass:
    # P2M -> M2M(child->ell) -> free child -> List 3 -> List 2 M2L.
    for ell in range(self._max_level, 1, -1):
        op = self._level_ops[ell]
        n_lvl = self._level_boxes[ell].size
        width = (
            op.grid.n_dir
            if (op.is_high and op.grid is not None)
            else ((op.p + 1) * (op.p + 1))
        )
        m_bytes = n_lvl * width * 16

        if lib is not None:
            mr = np.zeros((n_lvl, width), dtype=np.float64)
            mi = np.zeros((n_lvl, width), dtype=np.float64)
            mc_arr: np.ndarray | None = None
        else:
            mr = mi = np.empty(0, dtype=np.float64)
            mc_arr = np.zeros((n_lvl, width), dtype=np.complex128)
        _track_add(m_bytes)

        # (i) P2M for source leaves at level ell
        tp0 = time.perf_counter()
        sl_ids, sl_locs = self._level_src_leaves[ell]
        if sl_ids.size > 0:
            if lib is not None:
                if not op.is_high:
                    rc = int(
                        lib.eval_p2m_low_3d_c(
                            sl_ids.size,
                            sl_ids,
                            sl_locs,
                            self._src_start,
                            self._src_end,
                            self._cx,
                            self._cy,
                            self._cz,
                            self._sx_ord,
                            self._sy_ord,
                            self._sz_ord,
                            1 if has_chg else 0,
                            cr,
                            ci,
                            1 if has_dip else 0,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            kr,
                            ki,
                            op.p,
                            op.rscale,
                            nt,
                            mr.ravel(),
                            mi.ravel(),
                        )
                    )
                    if rc != 0:
                        raise MemoryError("Low-freq P2M failed")
                else:
                    assert (
                        op.grid is not None
                        and op.p2m_leaf_cx is not None
                        and op.p2m_leaf_cy is not None
                        and op.p2m_leaf_cz is not None
                        and op.p2m_leaf_src_rows is not None
                    )
                    if not has_dip:
                        p2m_knl = native_c_wideband_3d_kernel(
                            "p2m_high",
                            dtype_str="<f8",
                            parallel=use_par,
                            is_real_k=is_real_k,
                        )
                        p2m_knl(
                            sl_locs,
                            op.p2m_leaf_src_rows,
                            op.p2m_leaf_cx,
                            op.p2m_leaf_cy,
                            op.p2m_leaf_cz,
                            self._sx_ord,
                            self._sy_ord,
                            self._sz_ord,
                            cr,
                            ci,
                            kr,
                            ki,
                            op.grid.dir_x,
                            op.grid.dir_y,
                            op.grid.dir_z,
                            mr,
                            mi,
                        )
                    else:
                        cr_use = (
                            cr
                            if has_chg
                            else np.zeros(self._n_src, dtype=np.float64)
                        )
                        ci_use = (
                            ci
                            if has_chg
                            else np.zeros(self._n_src, dtype=np.float64)
                        )
                        p2m_dip_knl = native_c_wideband_3d_kernel(
                            "p2m_high_dip",
                            dtype_str="<f8",
                            parallel=use_par,
                            is_real_k=is_real_k,
                        )
                        p2m_dip_knl(
                            sl_locs,
                            op.p2m_leaf_src_rows,
                            op.p2m_leaf_cx,
                            op.p2m_leaf_cy,
                            op.p2m_leaf_cz,
                            self._sx_ord,
                            self._sy_ord,
                            self._sz_ord,
                            cr_use,
                            ci_use,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            1.0 if has_chg else 0.0,
                            kr,
                            ki,
                            op.grid.dir_x,
                            op.grid.dir_y,
                            op.grid.dir_z,
                            mr,
                            mi,
                        )
            else:
                assert mc_arr is not None
                self._p2m_level_numpy(
                    ell,
                    op,
                    has_chg,
                    cr,
                    ci,
                    has_dip,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    mc_arr,
                )
        p2m_s += time.perf_counter() - tp0

        # (ii) Upward M2M from child level ell+1 -> ell, then free child M.
        if ell < self._max_level:
            tu0 = time.perf_counter()
            op_c = self._level_ops[ell + 1]
            pc_loc = self._parent_children_loc[ell]
            if lib is not None:
                assert prev_mr is not None and prev_mi is not None
                if not op.is_high and not op_c.is_high:
                    assert (
                        op.coax_m2m_r is not None
                        and op.coax_m2m_i is not None
                    )
                    rc = int(
                        lib.eval_m2m_low_3d_c(
                            n_lvl,
                            pc_loc.ravel(),
                            op.p,
                            op_c.p,
                            self._max_low_p + 1,
                            self._d_pos,
                            self._d_neg,
                            self._d_off,
                            self._c_phi_tab.ravel(),
                            self._s_phi_tab.ravel(),
                            op.coax_m2m_r.ravel(),
                            op.coax_m2m_i.ravel(),
                            prev_mr.ravel(),
                            prev_mi.ravel(),
                            mr.ravel(),
                            mi.ravel(),
                            nt,
                        )
                    )
                elif op.is_high and op_c.is_high:
                    assert (
                        op.grid is not None
                        and op_c.grid is not None
                        and op.i_even is not None
                        and op.i_odd is not None
                        and op.sh_up_r is not None
                        and op.sh_up_i is not None
                    )
                    rc = int(
                        lib.eval_m2m_high_3d_c(
                            n_lvl,
                            pc_loc.ravel(),
                            op_c.grid.L,
                            op_c.grid.n_th,
                            op_c.grid.n_ph,
                            op.grid.n_th,
                            op.grid.n_ph,
                            op.i_even.ravel(),
                            op.i_odd.ravel(),
                            op.sh_up_r.ravel(),
                            op.sh_up_i.ravel(),
                            prev_mr.ravel(),
                            prev_mi.ravel(),
                            mr.ravel(),
                            mi.ravel(),
                            nt,
                        )
                    )
                else:
                    assert (
                        op.grid is not None
                        and op.bridge_b_r is not None
                        and op.bridge_b_i is not None
                        and op.sh_up_r is not None
                        and op.sh_up_i is not None
                    )
                    rc = int(
                        lib.eval_low_to_high_m2m_3d_c(
                            n_lvl,
                            pc_loc.ravel(),
                            op_c.p,
                            op.grid.n_th,
                            op.grid.n_ph,
                            op.bridge_b_r.ravel(),
                            op.bridge_b_i.ravel(),
                            op.sh_up_r.ravel(),
                            op.sh_up_i.ravel(),
                            prev_mr.ravel(),
                            prev_mi.ravel(),
                            mr.ravel(),
                            mi.ravel(),
                            nt,
                        )
                    )
                if rc != 0:
                    raise MemoryError("Upward M2M failed")
            else:
                assert prev_mc is not None and mc_arr is not None
                self._m2m_numpy(ell, op, op_c, prev_mc, mc_arr)
            upward_s += time.perf_counter() - tu0
            prev_mr = prev_mi = prev_mc = None
            _track_sub(prev_bytes)
            prev_bytes = 0

        # (iii) List 3 M2P from level ell source boxes
        if ell in self._l3_by_level:
            tl3 = time.perf_counter()
            if lib is not None:
                t_leaves, l3_ptr, s_boxes, s_locs = self._l3_by_level[ell]
                if not op.is_high:
                    rc = int(
                        lib.eval_list3_low_3d_c(
                            t_leaves.size,
                            t_leaves,
                            l3_ptr,
                            s_boxes,
                            s_locs,
                            self._tgt_start,
                            self._tgt_end,
                            self._cx,
                            self._cy,
                            self._cz,
                            self._tx_ord,
                            self._ty_ord,
                            self._tz_ord,
                            kr,
                            ki,
                            op.p,
                            op.rscale,
                            pg,
                            nt,
                            mr.ravel(),
                            mi.ravel(),
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                            gz_r,
                            gz_i,
                        )
                    )
                else:
                    assert op.grid is not None
                    rc = int(
                        lib.eval_list3_high_3d_c(
                            t_leaves.size,
                            t_leaves,
                            l3_ptr,
                            s_boxes,
                            s_locs,
                            self._src_start,
                            self._src_end,
                            self._tgt_start,
                            self._tgt_end,
                            self._cx,
                            self._cy,
                            self._cz,
                            self._sx_ord,
                            self._sy_ord,
                            self._sz_ord,
                            self._tx_ord,
                            self._ty_ord,
                            self._tz_ord,
                            1 if has_chg else 0,
                            cr,
                            ci,
                            1 if has_dip else 0,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            kr,
                            ki,
                            op.l_eff_list34,
                            op.grid.n_dir,
                            op.grid.dir_x,
                            op.grid.dir_y,
                            op.grid.dir_z,
                            op.grid.weights,
                            pg,
                            nt,
                            mr.ravel(),
                            mi.ravel(),
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                            gz_r,
                            gz_i,
                        )
                    )
                if rc != 0:
                    raise MemoryError("List 3 M2P failed")
            else:
                assert mc_arr is not None
                pot_c = np.zeros(n_tgt, dtype=np.complex128)
                gx_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                gy_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                gz_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                self._list3_level_numpy(
                    ell,
                    op,
                    mc_arr,
                    has_chg,
                    cr,
                    ci,
                    has_dip,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    pg,
                    pot_c,
                    gx_c,
                    gy_c,
                    gz_c,
                )
                pot_r += pot_c.real
                pot_i += pot_c.imag
                if (
                    pg == 2
                    and gx_c is not None
                    and gy_c is not None
                    and gz_c is not None
                ):
                    gx_r += gx_c.real
                    gx_i += gx_c.imag
                    gy_r += gy_c.real
                    gy_i += gy_c.imag
                    gz_r += gz_c.real
                    gz_i += gz_c.imag
            list3_s += time.perf_counter() - tl3

        # (iv) Allocate L[ell] and execute List 2 M2L immediately
        tm0 = time.perf_counter()
        if lib is not None:
            lr = np.zeros((n_lvl, width), dtype=np.float64)
            li = np.zeros((n_lvl, width), dtype=np.float64)
            l_bufs_r[ell] = lr
            l_bufs_i[ell] = li
        else:
            lc_arr = np.zeros((n_lvl, width), dtype=np.complex128)
            l_bufs_c[ell] = lc_arr
        _track_add(m_bytes)

        if not op.is_high and op.m2l_cones is not None:
            if lib is not None:
                axis_calls = [
                    (
                        op.pw_z,
                        0,
                        _DUMMY_F64,
                        _DUMMY_F64,
                        _DUMMY_I32,
                        op.m2l_cones["+z"],
                        op.m2l_cones["-z"],
                    ),
                    (
                        op.pw_y,
                        1,
                        self._rot_y_r,
                        self._rot_y_i,
                        self._rot_off,
                        op.m2l_cones["+y"],
                        op.m2l_cones["-y"],
                    ),
                    (
                        op.pw_x,
                        1,
                        self._rot_x_r,
                        self._rot_x_i,
                        self._rot_off,
                        op.m2l_cones["+x"],
                        op.m2l_cones["-x"],
                    ),
                ]
                for (
                    plan,
                    use_r,
                    rr_p,
                    ri_p,
                    ro_p,
                    pos_c,
                    neg_c,
                ) in axis_calls:
                    if plan is None:
                        continue
                    if pos_c[1].size == 0 and neg_c[1].size == 0:
                        continue
                    pw_bytes = 2 * n_lvl * plan.n_dir * 16
                    _track_add(pw_bytes)
                    rc = int(
                        lib.eval_m2l_pw_axis_3d_c(
                            n_lvl,
                            op.p,
                            use_r,
                            rr_p,
                            ri_p,
                            ro_p,
                            plan.n_rad,
                            plan.n_dir,
                            plan.ring_off,
                            plan.ring_m,
                            plan.cos_phi,
                            plan.sin_phi,
                            plan.qm2e_r.ravel(),
                            plan.qm2e_i.ravel(),
                            plan.qe2l_r.ravel(),
                            plan.qe2l_i.ravel(),
                            plan.t_uv_r.ravel(),
                            plan.t_uv_i.ravel(),
                            plan.t_w_r.ravel(),
                            plan.t_w_i.ravel(),
                            pos_c[0],
                            pos_c[1],
                            pos_c[2],
                            pos_c[3],
                            neg_c[0],
                            neg_c[1],
                            neg_c[2],
                            neg_c[3],
                            mr.ravel(),
                            mi.ravel(),
                            lr.ravel(),
                            li.ravel(),
                            nt,
                        )
                    )
                    _track_sub(pw_bytes)
                    if rc != 0:
                        raise MemoryError("Plane-wave M2L failed")
            else:
                assert mc_arr is not None
                self._m2l_pw_level_numpy(op, mc_arr, l_bufs_c[ell])
        elif (
            op.is_high
            and op.rokhlin_cousins is not None
            and op.grid is not None
        ):
            if lib is not None:
                c_rad, c_dx, c_dy, c_dz, _c_ptr, _p_src, _p_tgt = (
                    op.rokhlin_cousins
                )
                assert (
                    op.rokhlin_sx_t is not None
                    and op.rokhlin_sy_t is not None
                    and op.rokhlin_sz_t is not None
                    and op.rokhlin_p_src_rows is not None
                    and op.rokhlin_p_tgt_rows is not None
                )
                n_dir = op.grid.n_dir
                n_dir_pad = op.rokhlin_n_dir_pad
                n_tiles = n_dir_pad // ROKHLIN_TILE_WIDTH
                rok_knl = native_c_wideband_3d_kernel(
                    "m2l_rokhlin",
                    dtype_str="<c16",
                    parallel=use_par,
                )
                if n_dir == n_dir_pad:
                    rok_knl(
                        c_rad,
                        c_dx,
                        c_dy,
                        c_dz,
                        op.rokhlin_p_src_rows,
                        op.rokhlin_p_tgt_rows,
                        op.rokhlin_sx_t,
                        op.rokhlin_sy_t,
                        op.rokhlin_sz_t,
                        op.grid.c_rev_r,
                        op.grid.c_rev_i,
                        op.grid.a_rev,
                        op.grid.b_rev,
                        mr.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        mi.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        lr.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        li.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                    )
                else:
                    fr_pad = np.zeros((n_lvl, n_dir_pad), dtype=np.float64)
                    fi_pad = np.zeros((n_lvl, n_dir_pad), dtype=np.float64)
                    fr_pad[:, :n_dir] = mr
                    fi_pad[:, :n_dir] = mi
                    gr_pad = np.zeros(
                        (n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        dtype=np.float64,
                    )
                    gi_pad = np.zeros(
                        (n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        dtype=np.float64,
                    )
                    rok_knl(
                        c_rad,
                        c_dx,
                        c_dy,
                        c_dz,
                        op.rokhlin_p_src_rows,
                        op.rokhlin_p_tgt_rows,
                        op.rokhlin_sx_t,
                        op.rokhlin_sy_t,
                        op.rokhlin_sz_t,
                        op.grid.c_rev_r,
                        op.grid.c_rev_i,
                        op.grid.a_rev,
                        op.grid.b_rev,
                        fr_pad.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        fi_pad.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                        gr_pad,
                        gi_pad,
                    )
                    lr += gr_pad.reshape(n_lvl, n_dir_pad)[:, :n_dir]
                    li += gi_pad.reshape(n_lvl, n_dir_pad)[:, :n_dir]
            else:
                assert mc_arr is not None
                self._m2l_rokhlin_level_numpy(op, mc_arr, l_bufs_c[ell])
        m2l_s += time.perf_counter() - tm0

        # Retain M[ell] only for parent M2M (or free at ell == 2).
        if ell > 2:
            prev_mr, prev_mi, prev_mc, prev_bytes = mr, mi, mc_arr, m_bytes
        else:
            _track_sub(m_bytes)

    # (B) Streaming Downward Pass: List 4 -> L2P -> L2L -> free L[ell].
    for ell in range(2, self._max_level + 1):
        op = self._level_ops[ell]
        n_lvl = self._level_boxes[ell].size
        width = (
            op.grid.n_dir
            if (op.is_high and op.grid is not None)
            else ((op.p + 1) * (op.p + 1))
        )
        l_bytes = n_lvl * width * 16

        # (i) List 4 P2L into level ell
        if ell in self._l4_by_level:
            tl4 = time.perf_counter()
            if lib is not None:
                t_boxes, t_locs, l4_ptr, s_boxes = self._l4_by_level[ell]
                lr, li = l_bufs_r[ell], l_bufs_i[ell]
                if not op.is_high:
                    rc = int(
                        lib.eval_list4_low_3d_c(
                            t_boxes.size,
                            t_boxes,
                            t_locs,
                            l4_ptr,
                            s_boxes,
                            self._src_start,
                            self._src_end,
                            self._cx,
                            self._cy,
                            self._cz,
                            self._sx_ord,
                            self._sy_ord,
                            self._sz_ord,
                            1 if has_chg else 0,
                            cr,
                            ci,
                            1 if has_dip else 0,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            kr,
                            ki,
                            op.p,
                            op.rscale,
                            nt,
                            lr.ravel(),
                            li.ravel(),
                        )
                    )
                else:
                    assert op.grid is not None
                    rc = int(
                        lib.eval_list4_high_3d_c(
                            t_boxes.size,
                            t_boxes,
                            t_locs,
                            l4_ptr,
                            s_boxes,
                            self._src_start,
                            self._src_end,
                            self._tgt_start,
                            self._tgt_end,
                            self._cx,
                            self._cy,
                            self._cz,
                            self._sx_ord,
                            self._sy_ord,
                            self._sz_ord,
                            self._tx_ord,
                            self._ty_ord,
                            self._tz_ord,
                            1 if has_chg else 0,
                            cr,
                            ci,
                            1 if has_dip else 0,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            kr,
                            ki,
                            op.l_eff_list34,
                            op.grid.n_dir,
                            op.grid.dir_x,
                            op.grid.dir_y,
                            op.grid.dir_z,
                            pg,
                            nt,
                            lr.ravel(),
                            li.ravel(),
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                            gz_r,
                            gz_i,
                        )
                    )
                if rc != 0:
                    raise MemoryError("List 4 P2L failed")
            else:
                pot_c = np.zeros(n_tgt, dtype=np.complex128)
                gx_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                gy_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                gz_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                self._list4_level_numpy(
                    ell,
                    op,
                    l_bufs_c[ell],
                    has_chg,
                    cr,
                    ci,
                    has_dip,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    pg,
                    pot_c,
                    gx_c,
                    gy_c,
                    gz_c,
                )
                pot_r += pot_c.real
                pot_i += pot_c.imag
                if (
                    pg == 2
                    and gx_c is not None
                    and gy_c is not None
                    and gz_c is not None
                ):
                    gx_r += gx_c.real
                    gx_i += gx_c.imag
                    gy_r += gy_c.real
                    gy_i += gy_c.imag
                    gz_r += gz_c.real
                    gz_i += gz_c.imag
            list4_s += time.perf_counter() - tl4

        # (ii) L2P for target leaves at level ell
        tl_ids, tl_locs = self._level_tgt_leaves[ell]
        if tl_ids.size > 0:
            tlp = time.perf_counter()
            if lib is not None:
                lr, li = l_bufs_r[ell], l_bufs_i[ell]
                if not op.is_high:
                    rc = int(
                        lib.eval_l2p_low_3d_c(
                            tl_ids.size,
                            tl_ids,
                            tl_locs,
                            self._tgt_start,
                            self._tgt_end,
                            self._cx,
                            self._cy,
                            self._cz,
                            self._tx_ord,
                            self._ty_ord,
                            self._tz_ord,
                            kr,
                            ki,
                            op.p,
                            op.rscale,
                            pg,
                            nt,
                            lr.ravel(),
                            li.ravel(),
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                            gz_r,
                            gz_i,
                        )
                    )
                    if rc != 0:
                        raise MemoryError("Low-freq L2P failed")
                else:
                    assert (
                        op.grid is not None
                        and op.l2p_tgt_idx is not None
                        and op.l2p_tgt_loc is not None
                        and op.l2p_rx is not None
                        and op.l2p_ry is not None
                        and op.l2p_rz is not None
                    )
                    if pg == 1:
                        l2p_knl = native_c_wideband_3d_kernel(
                            "l2p_high",
                            dtype_str="<f8",
                            parallel=use_par,
                            is_real_k=is_real_k,
                        )
                        l2p_knl(
                            op.l2p_tgt_idx,
                            op.l2p_tgt_loc,
                            op.l2p_rx,
                            op.l2p_ry,
                            op.l2p_rz,
                            kr,
                            ki,
                            op.grid.dir_x,
                            op.grid.dir_y,
                            op.grid.dir_z,
                            op.grid.weights,
                            lr,
                            li,
                            pot_r,
                            pot_i,
                        )
                    else:
                        l2p_g_knl = native_c_wideband_3d_kernel(
                            "l2p_high_grad",
                            dtype_str="<f8",
                            parallel=use_par,
                            is_real_k=is_real_k,
                        )
                        l2p_g_knl(
                            op.l2p_tgt_idx,
                            op.l2p_tgt_loc,
                            op.l2p_rx,
                            op.l2p_ry,
                            op.l2p_rz,
                            kr,
                            ki,
                            op.grid.dir_x,
                            op.grid.dir_y,
                            op.grid.dir_z,
                            op.grid.weights,
                            lr,
                            li,
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                            gz_r,
                            gz_i,
                        )
            else:
                pot_c = np.zeros(n_tgt, dtype=np.complex128)
                gx_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                gy_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                gz_c = (
                    np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                )
                self._l2p_level_numpy(
                    ell, op, l_bufs_c[ell], pg, pot_c, gx_c, gy_c, gz_c
                )
                pot_r += pot_c.real
                pot_i += pot_c.imag
                if (
                    pg == 2
                    and gx_c is not None
                    and gy_c is not None
                    and gz_c is not None
                ):
                    gx_r += gx_c.real
                    gx_i += gx_c.imag
                    gy_r += gy_c.real
                    gy_i += gy_c.imag
                    gz_r += gz_c.real
                    gz_i += gz_c.imag
            l2p_s += time.perf_counter() - tlp

        # (iii) Downward L2L to level ell+1
        if ell < self._max_level:
            td0 = time.perf_counter()
            op_c = self._level_ops[ell + 1]
            par_loc, oct_c = self._child_parent_loc[ell + 1]
            if lib is not None:
                lr, li = l_bufs_r[ell], l_bufs_i[ell]
                lcr, lci = l_bufs_r[ell + 1], l_bufs_i[ell + 1]
                if not op.is_high and not op_c.is_high:
                    assert (
                        op.coax_l2l_r is not None
                        and op.coax_l2l_i is not None
                    )
                    rc = int(
                        lib.eval_l2l_low_3d_c(
                            par_loc.size,
                            par_loc,
                            oct_c,
                            op.p,
                            op_c.p,
                            self._max_low_p + 1,
                            self._d_pos,
                            self._d_neg,
                            self._d_off,
                            self._c_phi_tab.ravel(),
                            self._s_phi_tab.ravel(),
                            op.coax_l2l_r.ravel(),
                            op.coax_l2l_i.ravel(),
                            lr.ravel(),
                            li.ravel(),
                            lcr.ravel(),
                            lci.ravel(),
                            nt,
                        )
                    )
                elif op.is_high and op_c.is_high:
                    assert (
                        op.grid is not None
                        and op_c.grid is not None
                        and op.an_even is not None
                        and op.an_odd is not None
                        and op.sh_dn_r is not None
                        and op.sh_dn_i is not None
                    )
                    rc = int(
                        lib.eval_l2l_high_3d_c(
                            par_loc.size,
                            par_loc,
                            oct_c,
                            op_c.grid.L,
                            op_c.grid.n_th,
                            op_c.grid.n_ph,
                            op.grid.n_th,
                            op.grid.n_ph,
                            op.an_even.ravel(),
                            op.an_odd.ravel(),
                            op.sh_dn_r.ravel(),
                            op.sh_dn_i.ravel(),
                            lr.ravel(),
                            li.ravel(),
                            lcr.ravel(),
                            lci.ravel(),
                            nt,
                        )
                    )
                else:
                    assert (
                        op.grid is not None
                        and op.bridge_a_r is not None
                        and op.bridge_a_i is not None
                        and op.sh_dn_r is not None
                        and op.sh_dn_i is not None
                    )
                    rc = int(
                        lib.eval_high_to_low_l2l_3d_c(
                            par_loc.size,
                            par_loc,
                            oct_c,
                            op_c.p,
                            op.grid.n_th,
                            op.grid.n_ph,
                            op.bridge_a_r.ravel(),
                            op.bridge_a_i.ravel(),
                            op.sh_dn_r.ravel(),
                            op.sh_dn_i.ravel(),
                            lr.ravel(),
                            li.ravel(),
                            lcr.ravel(),
                            lci.ravel(),
                            nt,
                        )
                    )
                if rc != 0:
                    raise MemoryError("Downward L2L failed")
            else:
                self._l2l_numpy(
                    ell, op, op_c, l_bufs_c[ell], l_bufs_c[ell + 1]
                )
            downward_s += time.perf_counter() - td0

        # Free L[ell] immediately
        if lib is not None:
            del l_bufs_r[ell], l_bufs_i[ell]
        else:
            del l_bufs_c[ell]
        _track_sub(l_bytes)

    return (
        p2m_s,
        upward_s,
        m2l_s,
        downward_s,
        l2p_s,
        list3_s,
        list4_s,
        peak_far_bytes,
    )
