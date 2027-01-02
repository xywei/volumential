# SPDX-License-Identifier: MIT
"""Unified 100%-Loopty level-streaming far-field evaluator for 3D wideband FMM."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm._wideband_core import distinct_grad_buffers
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _DUMMY_F64,
    _DUMMY_I32,
    ROKHLIN_TILE_WIDTH,
    native_c_wideband_3d_kernel,
)


def _run_rokhlin_m2l_3d(
    op: Any, n_lvl: int, rdt: np.dtype[Any], c_str: str, use_par: bool,
    mr: np.ndarray, mi: np.ndarray, lr: np.ndarray, li: np.ndarray,
) -> None:
    """Execute tiled Loopty Rokhlin Clenshaw M2L for one high-frequency 3D level."""
    c_rad, c_dx, c_dy, c_dz = op.rokhlin_cousins[:4]
    n_dir, n_dir_pad = op.grid.n_dir, op.rokhlin_n_dir_pad
    n_tiles = n_dir_pad // ROKHLIN_TILE_WIDTH
    rok_knl = native_c_wideband_3d_kernel(
        "m2l_rokhlin", dtype_str=c_str, parallel=use_par
    )
    common = (
        c_rad, c_dx, c_dy, c_dz, op.rokhlin_p_src_rows, op.rokhlin_p_tgt_rows,
        op.rokhlin_sx_t, op.rokhlin_sy_t, op.rokhlin_sz_t,
        op.rokhlin_c_rev_r, op.rokhlin_c_rev_i, op.rokhlin_a_rev, op.rokhlin_b_rev,
    )
    if n_dir == n_dir_pad:
        rok_knl(
            *common,
            mr.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
            mi.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
            lr.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
            li.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
        )
        return
    fr_pad = np.zeros((n_lvl, n_dir_pad), rdt)
    fi_pad = np.zeros((n_lvl, n_dir_pad), rdt)
    fr_pad[:, :n_dir], fi_pad[:, :n_dir] = mr, mi
    gr_pad = np.zeros((n_lvl, n_tiles, ROKHLIN_TILE_WIDTH), rdt)
    gi_pad = np.zeros((n_lvl, n_tiles, ROKHLIN_TILE_WIDTH), rdt)
    rok_knl(
        *common,
        fr_pad.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
        fi_pad.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
        gr_pad, gi_pad,
    )
    lr += gr_pad.reshape(n_lvl, n_dir_pad)[:, :n_dir]
    li += gi_pad.reshape(n_lvl, n_dir_pad)[:, :n_dir]


def _run_far_field_3d(
    solver: Any, lib: Any, *, has_chg: bool, cr: np.ndarray, ci: np.ndarray,
    has_dip: bool, pxr: np.ndarray, pxi: np.ndarray, pyr: np.ndarray,
    pyi: np.ndarray, pzr: np.ndarray, pzi: np.ndarray, kr: float, ki: float,
    is_real_k: bool, nt: int, use_par: bool, pg: int, pot_r: np.ndarray,
    pot_i: np.ndarray, gx_r: np.ndarray, gx_i: np.ndarray, gy_r: np.ndarray,
    gy_i: np.ndarray, gz_r: np.ndarray, gz_i: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Execute 100%-Loopty level-streaming upward, M2L, List-3/4, downward, L2P."""
    p2m_s = upward_s = m2l_s = downward_s = l2p_s = list3_s = list4_s = 0.0
    live_bytes = peak_bytes = 0
    rdt, r_str, c_str = solver._rdt, solver._r_str, solver._c_str
    item_c = 2 * rdt.itemsize

    def _add(nb: int) -> None:
        nonlocal live_bytes, peak_bytes
        live_bytes += nb
        peak_bytes = max(peak_bytes, live_bytes)

    def _sub(nb: int) -> None:
        nonlocal live_bytes
        live_bytes = max(0, live_bytes - nb)

    bundle = lib.stage_bundle
    gb = distinct_grad_buffers(3, pg, rdt, gx_r, gx_i, gy_r, gy_i, gz_r, gz_i)
    hc_i, hd_i = (1 if has_chg else 0), (1 if has_dip else 0)

    def _sh_s2e(
        tb: np.ndarray, tl: np.ndarray, ptr: np.ndarray, sb: np.ndarray,
        op: Any, is_sing: int, out_r: np.ndarray, out_i: np.ndarray,
    ) -> None:
        p1 = (op.p + 1) if has_dip else op.p
        bundle["eval_sh_src_to_exp_3d_lir"](
            tb, tl, ptr, sb, solver._src_start, solver._src_end,
            solver._cx, solver._cy, solver._cz,
            solver._sx_ord, solver._sy_ord, solver._sz_ord,
            hc_i, cr, ci, hd_i, pxr, pxi, pyr, pyi, pzr, pzi,
            kr, ki, op.p, p1, p1 + 1, (p1 + 1) * (p1 + 1),
            op.rscale, is_sing, out_r, out_i,
        )

    def _sh_e2t(
        tl: np.ndarray, ptr: np.ndarray, sb: np.ndarray, sl: np.ndarray,
        op: Any, is_sing: int, er: np.ndarray, ei: np.ndarray,
    ) -> None:
        p1 = (op.p + 1) if pg == 2 else op.p
        bundle["eval_sh_exp_to_tgt_3d_lir"](
            tl, ptr, sb, sl, solver._tgt_start, solver._tgt_end,
            solver._cx, solver._cy, solver._cz,
            solver._tx_ord, solver._ty_ord, solver._tz_ord,
            kr, ki, op.p, p1, p1 + 1, (p1 + 1) * (p1 + 1),
            op.rscale, pg, is_sing, er, ei, pot_r, pot_i, *gb,
        )

    l_bufs_r: dict[int, np.ndarray] = {}
    l_bufs_i: dict[int, np.ndarray] = {}
    prev_mr: np.ndarray | None = None
    prev_mi: np.ndarray | None = None
    prev_bytes = 0

    for ell in range(solver._max_level, 1, -1):
        op = solver._level_ops[ell]
        n_lvl = solver._level_boxes[ell].size
        width = (
            op.grid.n_dir
            if (op.is_high and op.grid is not None)
            else (op.p + 1) ** 2
        )
        m_bytes = n_lvl * width * item_c
        mr, mi = np.zeros((n_lvl, width), rdt), np.zeros((n_lvl, width), rdt)
        _add(m_bytes)

        tp0 = time.perf_counter()
        sl_ids, sl_locs = solver._level_src_leaves[ell]
        if sl_ids.size > 0:
            if not op.is_high:
                _sh_s2e(
                    sl_ids, sl_locs, np.arange(sl_ids.size + 1, dtype=np.int32),
                    sl_ids, op, 0, mr, mi,
                )
            elif not has_dip:
                knl_p2m = native_c_wideband_3d_kernel(
                    "p2m_high", dtype_str=r_str,
                    parallel=use_par, is_real_k=is_real_k,
                )
                knl_p2m(
                    sl_locs, op.p2m_leaf_src_rows, op.p2m_leaf_cx, op.p2m_leaf_cy,
                    op.p2m_leaf_cz, solver._sx_ord, solver._sy_ord, solver._sz_ord,
                    cr, ci, kr, ki, op.rokhlin_dir_x, op.rokhlin_dir_y,
                    op.rokhlin_dir_z, mr, mi,
                )
            else:
                cr_u = cr if has_chg else np.zeros(solver._n_src, dtype=rdt)
                ci_u = ci if has_chg else np.zeros(solver._n_src, dtype=rdt)
                knl_p2m = native_c_wideband_3d_kernel(
                    "p2m_high_dip", dtype_str=r_str,
                    parallel=use_par, is_real_k=is_real_k,
                )
                knl_p2m(
                    sl_locs, op.p2m_leaf_src_rows, op.p2m_leaf_cx, op.p2m_leaf_cy,
                    op.p2m_leaf_cz, solver._sx_ord, solver._sy_ord, solver._sz_ord,
                    cr_u, ci_u, pxr, pxi, pyr, pyi, pzr, pzi,
                    1.0 if has_chg else 0.0, kr, ki,
                    op.rokhlin_dir_x, op.rokhlin_dir_y, op.rokhlin_dir_z, mr, mi,
                )
        p2m_s += time.perf_counter() - tp0

        if ell < solver._max_level:
            tu0 = time.perf_counter()
            op_c = solver._level_ops[ell + 1]
            pc_loc = solver._parent_children_loc[ell]
            assert prev_mr is not None and prev_mi is not None
            if not op.is_high and not op_c.is_high:
                bundle["eval_m2m_low_3d_lir"](
                    pc_loc, op.p, op_c.p, min(op.p, op_c.p),
                    solver._d_pos, solver._d_neg, solver._d_off,
                    solver._c_phi_tab, solver._s_phi_tab,
                    op.coax_m2m_r, op.coax_m2m_i, prev_mr, prev_mi, mr, mi,
                )
            elif op.is_high and op_c.is_high:
                nt_c, np_c = op_c.grid.n_th, op_c.grid.n_ph
                nt_p, np_p = op.grid.n_th, op.grid.n_ph
                bundle["eval_m2m_high_3d_lir"](
                    pc_loc, op_c.grid.L, op.i_even, op.i_odd,
                    op.sh_up_r.reshape(8, nt_p, np_p),
                    op.sh_up_i.reshape(8, nt_p, np_p),
                    prev_mr.reshape(prev_mr.shape[0], nt_c, np_c),
                    prev_mi.reshape(prev_mi.shape[0], nt_c, np_c),
                    mr.reshape(n_lvl, nt_p, np_p), mi.reshape(n_lvl, nt_p, np_p),
                )
            else:
                nt_p, np_p = op.grid.n_th, op.grid.n_ph
                bundle["eval_low_to_high_m2m_3d_lir"](
                    pc_loc, op_c.p, op.bridge_b_r, op.bridge_b_i,
                    op.sh_up_r.reshape(8, nt_p, np_p),
                    op.sh_up_i.reshape(8, nt_p, np_p),
                    prev_mr, prev_mi,
                    mr.reshape(n_lvl, nt_p, np_p), mi.reshape(n_lvl, nt_p, np_p),
                )
            upward_s += time.perf_counter() - tu0
            prev_mr = prev_mi = None
            _sub(prev_bytes)
            prev_bytes = 0

        if ell in solver._l3_by_level:
            tl3 = time.perf_counter()
            t_leaves, l3_ptr, s_boxes, s_locs = solver._l3_by_level[ell]
            if not op.is_high:
                _sh_e2t(t_leaves, l3_ptr, s_boxes, s_locs, op, 1, mr, mi)
            else:
                bundle["eval_list3_high_3d_lir"](
                    t_leaves, l3_ptr, s_boxes, s_locs,
                    solver._src_start, solver._src_end,
                    solver._tgt_start, solver._tgt_end,
                    solver._cx, solver._cy, solver._cz,
                    solver._sx_ord, solver._sy_ord, solver._sz_ord,
                    solver._tx_ord, solver._ty_ord, solver._tz_ord,
                    hc_i, cr, ci, hd_i, pxr, pxi, pyr, pyi, pzr, pzi,
                    kr, ki, op.l_eff_list34, op.l_eff_list34 + 1,
                    op.grid.dir_x, op.grid.dir_y, op.grid.dir_z, op.grid.weights,
                    pg, mr, mi, pot_r, pot_i, *gb,
                )
            list3_s += time.perf_counter() - tl3

        tm0 = time.perf_counter()
        lr, li = np.zeros((n_lvl, width), rdt), np.zeros((n_lvl, width), rdt)
        l_bufs_r[ell], l_bufs_i[ell] = lr, li
        _add(m_bytes)
        if not op.is_high and op.m2l_cones is not None:
            ro = solver._rot_off
            axes = (
                (op.pw_z, 0, _DUMMY_F64, _DUMMY_F64, _DUMMY_I32, "+z", "-z"),
                (op.pw_y, 1, solver._rot_y_r, solver._rot_y_i, ro, "+y", "-y"),
                (op.pw_x, 1, solver._rot_x_r, solver._rot_x_i, ro, "+x", "-x"),
            )
            for plan, use_r, rr_p, ri_p, ro_p, kp, kn in axes:
                pos_c, neg_c = op.m2l_cones[kp], op.m2l_cones[kn]
                if plan is None or (pos_c[1].size == 0 and neg_c[1].size == 0):
                    continue
                pw_b = 2 * n_lvl * plan.n_dir * 16
                _add(pw_b)
                lib.run_m2l_pw_axis(
                    n_boxes=n_lvl, p=op.p, use_rot=use_r, rot_r=rr_p, rot_i=ri_p,
                    rot_off=ro_p, plan=plan, pos_csr=pos_c, neg_csr=neg_c,
                    m_r=mr, m_i=mi, l_r=lr, l_i=li, num_threads=nt,
                )
                _sub(pw_b)
        elif op.is_high and op.rokhlin_cousins is not None and op.grid is not None:
            _run_rokhlin_m2l_3d(op, n_lvl, rdt, c_str, use_par, mr, mi, lr, li)
        m2l_s += time.perf_counter() - tm0
        if ell > 2:
            prev_mr, prev_mi, prev_bytes = mr, mi, m_bytes
        else:
            _sub(m_bytes)

    for ell in range(2, solver._max_level + 1):
        op = solver._level_ops[ell]
        n_lvl = solver._level_boxes[ell].size
        width = (
            op.grid.n_dir
            if (op.is_high and op.grid is not None)
            else (op.p + 1) ** 2
        )
        lr, li = l_bufs_r[ell], l_bufs_i[ell]

        if ell in solver._l4_by_level:
            tl4 = time.perf_counter()
            t_boxes, t_locs, l4_ptr, s_boxes = solver._l4_by_level[ell]
            if not op.is_high:
                _sh_s2e(t_boxes, t_locs, l4_ptr, s_boxes, op, 1, lr, li)
            else:
                bundle["eval_list4_high_3d_lir"](
                    t_boxes, t_locs, l4_ptr, s_boxes,
                    solver._src_start, solver._src_end,
                    solver._tgt_start, solver._tgt_end,
                    solver._cx, solver._cy, solver._cz,
                    solver._sx_ord, solver._sy_ord, solver._sz_ord,
                    solver._tx_ord, solver._ty_ord, solver._tz_ord,
                    hc_i, cr, ci, hd_i, pxr, pxi, pyr, pyi, pzr, pzi,
                    kr, ki, op.l_eff_list34, op.l_eff_list34 + 1,
                    op.grid.dir_x, op.grid.dir_y, op.grid.dir_z,
                    pg, lr, li, pot_r, pot_i, *gb,
                )
            list4_s += time.perf_counter() - tl4

        tl_ids, tl_locs = solver._level_tgt_leaves[ell]
        if tl_ids.size > 0:
            tlp = time.perf_counter()
            if not op.is_high:
                _sh_e2t(
                    tl_ids, np.arange(tl_ids.size + 1, dtype=np.int32),
                    tl_ids, tl_locs, op, 0, lr, li,
                )
            else:
                l2p_knl = native_c_wideband_3d_kernel(
                    "l2p_high" if pg == 1 else "l2p_high_grad",
                    dtype_str=r_str, parallel=use_par, is_real_k=is_real_k,
                )
                base_args = (
                    op.l2p_tgt_idx, op.l2p_tgt_loc, op.l2p_rx, op.l2p_ry, op.l2p_rz,
                    kr, ki, op.rokhlin_dir_x, op.rokhlin_dir_y, op.rokhlin_dir_z,
                    op.rokhlin_weights, lr, li, pot_r, pot_i,
                )
                if pg == 1:
                    l2p_knl(*base_args)
                else:
                    l2p_knl(*base_args, gx_r, gx_i, gy_r, gy_i, gz_r, gz_i)
            l2p_s += time.perf_counter() - tlp

        if ell < solver._max_level:
            td0 = time.perf_counter()
            op_c = solver._level_ops[ell + 1]
            par_loc, oct_c = solver._child_parent_loc[ell + 1]
            lcr, lci = l_bufs_r[ell + 1], l_bufs_i[ell + 1]
            if not op.is_high and not op_c.is_high:
                bundle["eval_l2l_low_3d_lir"](
                    par_loc, oct_c, op.p, op_c.p, min(op.p, op_c.p),
                    solver._d_pos, solver._d_neg, solver._d_off,
                    solver._c_phi_tab, solver._s_phi_tab,
                    op.coax_l2l_r, op.coax_l2l_i, lr, li, lcr, lci,
                )
            elif op.is_high and op_c.is_high:
                nt_c, np_c = op_c.grid.n_th, op_c.grid.n_ph
                nt_p, np_p = op.grid.n_th, op.grid.n_ph
                bundle["eval_l2l_high_3d_lir"](
                    par_loc, oct_c, op_c.grid.L, op.an_even, op.an_odd,
                    op.sh_dn_r.reshape(8, nt_p, np_p),
                    op.sh_dn_i.reshape(8, nt_p, np_p),
                    lr.reshape(n_lvl, nt_p, np_p), li.reshape(n_lvl, nt_p, np_p),
                    lcr.reshape(lcr.shape[0], nt_c, np_c),
                    lci.reshape(lci.shape[0], nt_c, np_c),
                )
            else:
                nt_p, np_p = op.grid.n_th, op.grid.n_ph
                bundle["eval_high_to_low_l2l_3d_lir"](
                    par_loc, oct_c, op_c.p, op.bridge_a_r, op.bridge_a_i,
                    op.sh_dn_r.reshape(8, nt_p, np_p),
                    op.sh_dn_i.reshape(8, nt_p, np_p),
                    lr.reshape(n_lvl, nt_p, np_p), li.reshape(n_lvl, nt_p, np_p),
                    lcr, lci,
                )
            downward_s += time.perf_counter() - td0
        del l_bufs_r[ell], l_bufs_i[ell]
        _sub(n_lvl * width * item_c)

    if solver._l34_p2p_src_boxes.size > 0:
        tl34 = time.perf_counter()
        bundle["eval_p2p_list1_3d_lir"](
            solver._l34_p2p_tgt_leaves, solver._l34_p2p_ptr,
            solver._l34_p2p_src_boxes, solver._src_start, solver._src_end,
            solver._tgt_start, solver._tgt_end,
            solver._sx_ord, solver._sy_ord, solver._sz_ord,
            solver._tx_ord, solver._ty_ord, solver._tz_ord,
            hc_i, cr, ci, hd_i, pxr, pxi, pyr, pyi, pzr, pzi,
            kr, ki, 0, pg, pot_r, pot_i, *gb,
        )
        list3_s += time.perf_counter() - tl34

    return p2m_s, upward_s, m2l_s, downward_s, l2p_s, list3_s, list4_s, peak_bytes
