# SPDX-License-Identifier: MIT
"""Pre-bound Loopty Native-C 3D FMM kernel workspace builder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._far_field_3d import (
    _active_parents_and_children,
    _build_m2l_3d_axis_step,
)
from volumential.fmm.adaptive_native_fmm._operators import (
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached,
)
from volumential.fmm.adaptive_native_fmm.runtime import (
    _bind_tiled_p2p_stage,
    _get_adaptive_kernels_mod,
)
from volumential.kernels.special_functions import (
    schmidt_mode_parities as _schmidt_mode_parities,
)


def _diff_args(
    tbls: dict[str, np.ndarray], *, transpose: bool = False
) -> tuple[Any, ...]:
    """Return fixed-width Schmidt diff table args (forward or transpose)."""
    p = "t" if transpose else ""
    return (
        tbls[f"dx{p}_c0"], tbls[f"dx{p}_c1"], tbls[f"dx{p}_v0"], tbls[f"dx{p}_v1"],
        tbls[f"dy{p}_c0"], tbls[f"dy{p}_c1"], tbls[f"dy{p}_v0"], tbls[f"dy{p}_v1"],
        tbls[f"dz{p}_c0"], tbls[f"dz{p}_v0"],
    )


def _gather_leaf_coords(
    soa: np.ndarray, lp: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return contiguous (x, y, z) vectors ordered by leaf point plan *lp*."""
    if lp.is_contiguous:
        return tuple(
            np.ascontiguousarray(soa[ax], dtype=np.float64) for ax in range(3)
        )  # type: ignore[return-value]
    idx = lp.gather_idx
    assert idx is not None
    return tuple(
        np.ascontiguousarray(soa[ax][idx], dtype=np.float64) for ax in range(3)
    )  # type: ignore[return-value]


def _get_fmm3d_workspace_impl(
    self: Any,
    order: int,
    has_chg: int,
    has_dip: int,
    pg: int,
    l3_th: int,
    l4_th: int,
) -> dict[str, Any]:
    """Build or return cached pre-bound 3D FMM kernel workspace."""
    key = (
        int(order), int(has_chg), int(has_dip), int(pg), int(l3_th), int(l4_th)
    )
    cached = self._fmm3d_ws_cache.get(key)
    if cached is not None:
        return cached

    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    tree, plan = self.tree, self._tile_plan
    assert plan is not None
    l34 = self._get_l34_plan(l3_th, l4_th)
    n_sh = (order + 1) ** 2
    is_yuk, sc = int(self.kappa > 0.0), float(self.scale.real)
    pars_i32 = np.ascontiguousarray(_schmidt_mode_parities(order), dtype=np.int32)
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    tbls = af_k.schmidt_adaptive_tables(order)
    sh_tbl = (tbls["a_mat"], tbls["b_mat"], tbls["sec_shift"])
    sh_idx = (tbls["sh_cos"], tbls["sh_sin"])
    diff_fwd = _diff_args(tbls, transpose=False)
    diff_tr = _diff_args(tbls, transpose=True)

    src_lp, tgt_lp = plan.src_leaf_plan, plan.tgt_leaf_plan
    sx_v, sy_v, sz_v = _gather_leaf_coords(tree.src_soa, src_lp)
    tx_v, ty_v, tz_v = _gather_leaf_coords(tree.tgt_soa, tgt_lp)
    src_offs_i64 = np.ascontiguousarray(src_lp.offsets, dtype=np.int64)
    tgt_offs_i64 = np.ascontiguousarray(tgt_lp.offsets, dtype=np.int64)
    sx_r, sy_r, sz_r = (Rows(v, offsets=src_offs_i64) for v in (sx_v, sy_v, sz_v))
    tx_r, ty_r, tz_r = (Rows(v, offsets=tgt_offs_i64) for v in (tx_v, ty_v, tz_v))

    q_src, dx_src, dy_src, dz_src = (np.zeros_like(sx_v) for _ in range(4))
    q_t, dx_t, dy_t, dz_t, zero_tile = (
        np.zeros_like(plan.stile_valid) for _ in range(5)
    )
    mp_d, mp_src, loc_d = (
        np.zeros((tree.n_boxes, n_sh), dtype=np.float64) for _ in range(3)
    )
    pot_t, gx_t, gy_t, gz_t = (
        np.zeros((plan.n_ttiles, 16), dtype=np.float64) for _ in range(4)
    )
    pot_v, gx_v, gy_v, gz_v = (np.zeros_like(tx_v) for _ in range(4))

    max_l1_dist = (
        2.0 * math.sqrt(3.0) * (tree.root_extent / float(1 << plan.min_leaf_level))
    )
    b_l1 = _bind_tiled_p2p_stage(
        3, self.kappa, sc, bool(has_chg), bool(has_dip),
        plan.tx_t, plan.ty_t, plan.tz_t, plan.sx_t, plan.sy_t, plan.sz_t,
        q_t, dx_t, dy_t, dz_t, plan.l1_offs, plan.l1_nbrs, max_l1_dist,
        pot_t, gx_t, gy_t, gz_t,
    )

    b_p2m_chg = b_p2m_dip = None
    if src_lp.leaf_boxes.size > 0:
        if is_yuk == 0:
            kn_chg = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_p2m_laplace_chg", "<f8"
            )
            dummy_mil = af_k.miller_3d_cf_coefs(1)

            def _bind_lap_p2m(vals: np.ndarray, out_mp: np.ndarray) -> Any:
                return kn_chg.bind(
                    src_lp.leaf_boxes, src_lp.cx, src_lp.cy, src_lp.cz,
                    src_lp.inv_h, sx_r, sy_r, sz_r, Rows(vals, offsets=src_offs_i64),
                    *sh_tbl, dummy_mil, *sh_idx, 0.0, out_mp,
                )

            if has_chg:
                b_p2m_chg = _bind_lap_p2m(q_src, mp_d)
            if has_dip:
                mx_p, my_p, mz_p = (np.zeros_like(mp_d) for _ in range(3))
                b_dx, b_dy, b_dz = (
                    _bind_lap_p2m(v, m)
                    for v, m in ((dx_src, mx_p), (dy_src, my_p), (dz_src, mz_p))
                )
                b_df = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_apply_diff_add", "<f8"
                ).bind(
                    src_lp.leaf_boxes, src_lp.inv_h, mx_p, my_p, mz_p,
                    *diff_fwd, mp_d,
                )
                b_p2m_dip = (mx_p, my_p, mz_p, b_dx, b_dy, b_dz, b_df)
        else:
            h_max = tree.root_extent / float(1 << src_lp.min_leaf_level)
            n_mil = af_k.compute_miller_start(
                order + int(bool(has_dip)), self.kappa * 0.5 * math.sqrt(3.0) * h_max
            )
            miller_c = af_k.miller_3d_cf_coefs(n_mil)
            if has_chg and not has_dip:
                b_p2m_chg = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_p2m_yukawa_chg", "<f8"
                ).bind(
                    src_lp.leaf_boxes, src_lp.cx, src_lp.cy, src_lp.cz,
                    src_lp.inv_h, sx_r, sy_r, sz_r,
                    Rows(q_src, offsets=src_offs_i64),
                    *sh_tbl, miller_c, *sh_idx, self.kappa, mp_d,
                )
            else:
                g2_s = np.ascontiguousarray(
                    (self.kappa / src_lp.inv_h) ** 2, dtype=np.float64
                )
                b_p2m_chg = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_p2m_yukawa_full", "<f8"
                ).bind(
                    src_lp.leaf_boxes, src_lp.cx, src_lp.cy, src_lp.cz,
                    src_lp.inv_h, g2_s, sx_r, sy_r, sz_r,
                    Rows(q_src, offsets=src_offs_i64),
                    Rows(dx_src, offsets=src_offs_i64),
                    Rows(dy_src, offsets=src_offs_i64),
                    Rows(dz_src, offsets=src_offs_i64),
                    *sh_tbl, miller_c, *sh_idx, tbls["deg_of_sh"], tbls["inv_2n3"],
                    *diff_fwd, self.kappa, float(bool(has_chg)),
                    float(bool(has_dip)), mp_d,
                )

    m2m_levels: list[Any] = []
    for lv in range(tree.max_depth - 1, 1, -1):
        act = _active_parents_and_children(
            tree, int(tree.level_box_starts[lv]),
            int(tree.level_box_starts[lv + 1]), is_src=True,
        )
        if act is None:
            continue
        par_b, ch_safe, has_src = act
        h_c = tree.root_extent / float(1 << (lv + 1))
        g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
        t_mat = np.ascontiguousarray(
            _build_octant_m2m_matrix_cached(order, g_c), dtype=np.float64
        )
        kn = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_m2m_level", "<f8", parallel=par_b.size >= 32
        )
        m2m_levels.append(
            kn.bind(
                par_b, ch_safe, np.ascontiguousarray(has_src.astype(np.float64)),
                wh8, xor8, pars_i32, t_mat, mp_src, mp_d,
            )
        )

    m2l_steps: list[dict[str, Any]] = []
    w_col_idx = tbls["w_col_idx"]
    for cp in self._cone_plans_3d or ():
        h_lv = tree.root_extent / float(1 << cp.level)
        g_k = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_lv:.12g}")
        ops = _build_m2l_3d_ops_cached(order, g_k, float(self.tol))
        for ax in range(3):
            ax_plan = cp.axes[ax]
            if ax_plan is None:
                continue
            act_s, act_t, ps, psi, pci, ns_a, nsi, nci = ax_plan
            step = _build_m2l_3d_axis_step(
                ax, 1.0 / h_lv, ops, w_col_idx,
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci,
            )
            if step is not None:
                m2l_steps.append(step)

    b_l3_pack = b_l3_m2p = None
    l3_act_tt = np.zeros(0, dtype=np.int64)
    l3_act_offs = np.zeros(0, dtype=np.int32)
    pot_p, gx_p, gy_p, gz_p = (np.zeros((0, 16), dtype=np.float64) for _ in range(4))
    if l34.l3_has_m2p:
        l3_cnt = np.diff(l34.l3_m2p_offs)
        l3_act_tt = np.nonzero(l3_cnt > 0)[0]
        l3_ptt = np.ascontiguousarray(
            np.repeat(l3_act_tt.astype(np.int32), l3_cnt[l3_act_tt]), dtype=np.int32
        )
        l3_act_offs = l34.l3_m2p_offs[l3_act_tt]
        n_l3 = int(l34.l3_m2p_sboxes.size)
        mp4 = np.empty((tree.n_boxes, 4, n_sh), dtype=np.float64)
        pot_p, gx_p, gy_p, gz_p = (np.empty((n_l3, 16)) for _ in range(4))
        b_l3_pack = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_diff_t_pack", "<f8"
        ).bind(np.arange(tree.n_boxes, dtype=np.int32), mp_d, *diff_tr, mp4)
        b_l3_m2p = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_list3_m2p", "<f8", is_yukawa=bool(is_yuk)
        ).bind(
            l3_ptt, l34.l3_m2p_sboxes, plan.tx_t, plan.ty_t, plan.tz_t,
            plan.box_cx, plan.box_cy, plan.box_cz, plan.box_inv_h, mp4,
            *sh_tbl, tbls["k_coef"], *sh_idx, self.kappa, sc,
            pot_p, gx_p, gy_p, gz_p,
        )

    max_l34 = math.sqrt(3.0) * tree.root_extent
    l3_q_t = (
        np.zeros_like(l34.l3_extra_valid)
        if l34.l3_has_p2p
        else np.zeros((0, 16), dtype=np.float64)
    )
    l3_dx_t, l3_dy_t, l3_dz_t = (np.zeros_like(l3_q_t) for _ in range(3))
    b_l3_p2p = (
        _bind_tiled_p2p_stage(
            3, self.kappa, sc, bool(has_chg), bool(has_dip),
            plan.tx_t, plan.ty_t, plan.tz_t,
            l34.l3_extra_sx, l34.l3_extra_sy, l34.l3_extra_sz,
            l3_q_t, l3_dx_t, l3_dy_t, l3_dz_t, l34.l3_p2p_offs, l34.l3_p2p_stiles,
            max_l34, pot_t, gx_t, gy_t, gz_t,
        )
        if l34.l3_has_p2p
        else None
    )

    b_l4_p2l = b_l4_dip = None
    l4_act_tboxes = np.zeros(0, dtype=np.int32)
    l4_act_offs = np.zeros(0, dtype=np.int32)
    loc_p = np.zeros((0, n_sh), dtype=np.float64)
    if l34.l4_has_p2l:
        kn_l4 = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_list4_p2l", "<f8", is_yukawa=bool(is_yuk)
        )
        l4_cnt = np.diff(l34.l4_p2l_offs)
        l4_rel = np.nonzero(l4_cnt > 0)[0]
        l4_rep = np.repeat(l4_rel, l4_cnt[l4_rel])
        l4_act_offs = l34.l4_p2l_offs[l4_rel]
        l4_act_tboxes = np.ascontiguousarray(
            l34.l4_p2l_tboxes[l4_rel], dtype=np.int32
        )
        loc_p = np.empty((int(l34.l4_p2l_stiles.size), n_sh), dtype=np.float64)
        l4_head = (
            np.ascontiguousarray(l34.l4_p2l_cx[l4_rep], dtype=np.float64),
            np.ascontiguousarray(l34.l4_p2l_cy[l4_rep], dtype=np.float64),
            np.ascontiguousarray(l34.l4_p2l_cz[l4_rep], dtype=np.float64),
            np.ascontiguousarray(l34.l4_p2l_inv_h[l4_rep], dtype=np.float64),
            l34.l4_p2l_stiles, plan.sx_t, plan.sy_t, plan.sz_t,
        )
        l4_tail = (*sh_tbl, tbls["k_coef"], *sh_idx, self.kappa)
        b_l4_p2l = kn_l4.bind(
            *l4_head, q_t, dx_t, dy_t, dz_t, *l4_tail,
            float(bool(has_chg)), float(bool(has_dip)), 0.0, loc_p,
        )
        if has_dip:
            mx_l, my_l, mz_l = (np.zeros((tree.n_boxes, n_sh)) for _ in range(3))
            b_lx, b_ly, b_lz = (
                kn_l4.bind(
                    *l4_head, dt, zero_tile, zero_tile, zero_tile,
                    *l4_tail, 0.0, 0.0, 1.0, loc_p,
                )
                for dt in (dx_t, dy_t, dz_t)
            )
            b_ldf = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_apply_diff_add", "<f8"
            ).bind(
                l4_act_tboxes, np.ones(l4_act_tboxes.size, dtype=np.float64),
                mx_l, my_l, mz_l, *diff_fwd, loc_d,
            )
            b_l4_dip = (mx_l, my_l, mz_l, b_lx, b_ly, b_lz, b_ldf)

    b_l4_p2p = (
        _bind_tiled_p2p_stage(
            3, self.kappa, sc, bool(has_chg), bool(has_dip),
            plan.tx_t, plan.ty_t, plan.tz_t, plan.sx_t, plan.sy_t, plan.sz_t,
            q_t, dx_t, dy_t, dz_t, l34.l4_p2p_offs, l34.l4_p2p_stiles,
            max_l34, pot_t, gx_t, gy_t, gz_t,
        )
        if l34.l4_has_p2p
        else None
    )

    l2l_levels: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
    for lv in range(2, tree.max_depth):
        act = _active_parents_and_children(
            tree, int(tree.level_box_starts[lv]),
            int(tree.level_box_starts[lv + 1]), is_src=False,
        )
        if act is None:
            continue
        par_b, ch_safe, has_tgt = act
        h_c = tree.root_extent / float(1 << (lv + 1))
        g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
        t_mat = np.ascontiguousarray(
            _build_octant_m2m_matrix_cached(order, g_c), dtype=np.float64
        )
        ch_out = np.empty((par_b.size, 8, n_sh), dtype=np.float64)
        kn = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_l2l_level", "<f8", parallel=par_b.size >= 32
        )
        l2l_levels.append((
            ch_safe[has_tgt], has_tgt, ch_out,
            kn.bind(par_b, wh8, xor8, pars_i32, t_mat, loc_d, ch_out),
        ))

    b_l2p_pack = b_l2p = None
    if tgt_lp.leaf_boxes.size > 0:
        pot_r = Rows(pot_v, offsets=tgt_offs_i64)
        if is_yuk == 0 and pg == 1:
            b_l2p = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2p_laplace_pg1", "<f8"
            ).bind(
                tgt_lp.leaf_boxes, tgt_lp.cx, tgt_lp.cy, tgt_lp.cz,
                tgt_lp.inv_h, tx_r, ty_r, tz_r, loc_d, *sh_tbl, *sh_idx, sc, pot_r,
            )
        elif is_yuk == 0:
            loc4 = np.empty((tgt_lp.leaf_boxes.size, 4, n_sh), dtype=np.float64)
            b_l2p_pack = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_diff_t_pack", "<f8"
            ).bind(tgt_lp.leaf_boxes, loc_d, *diff_tr, loc4)
            b_l2p = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2p_laplace_pg2", "<f8"
            ).bind(
                tgt_lp.cx, tgt_lp.cy, tgt_lp.cz, tgt_lp.inv_h,
                tx_r, ty_r, tz_r, loc4, *sh_tbl, *sh_idx, sc, pot_r,
                Rows(gx_v, offsets=tgt_offs_i64), Rows(gy_v, offsets=tgt_offs_i64),
                Rows(gz_v, offsets=tgt_offs_i64),
            )
        else:
            h_max = tree.root_extent / float(1 << tgt_lp.min_leaf_level)
            n_mil = af_k.compute_miller_start(
                order + 1, self.kappa * 0.5 * math.sqrt(3.0) * h_max
            )
            g2_t = np.ascontiguousarray(
                (self.kappa / tgt_lp.inv_h) ** 2, dtype=np.float64
            )
            b_l2p = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2p_yukawa_pg2", "<f8"
            ).bind(
                tgt_lp.leaf_boxes, tgt_lp.cx, tgt_lp.cy, tgt_lp.cz,
                tgt_lp.inv_h, g2_t, tx_r, ty_r, tz_r, loc_d, *sh_tbl,
                af_k.miller_3d_cf_coefs(n_mil), *sh_idx,
                tbls["deg_of_sh"], tbls["inv_2n3"], *diff_fwd, self.kappa, sc, pot_r,
                Rows(gx_v, offsets=tgt_offs_i64), Rows(gy_v, offsets=tgt_offs_i64),
                Rows(gz_v, offsets=tgt_offs_i64),
            )

    ws: dict[str, Any] = {
        "l34": l34, "q_src": q_src, "dx_src": dx_src, "dy_src": dy_src,
        "dz_src": dz_src, "q_t": q_t, "dx_t": dx_t, "dy_t": dy_t, "dz_t": dz_t,
        "l3_q_t": l3_q_t, "l3_dx_t": l3_dx_t, "l3_dy_t": l3_dy_t,
        "l3_dz_t": l3_dz_t, "mp_d": mp_d, "mp_src": mp_src, "loc_d": loc_d,
        "pot_t": pot_t, "gx_t": gx_t, "gy_t": gy_t, "gz_t": gz_t,
        "pot_v": pot_v, "gx_v": gx_v, "gy_v": gy_v, "gz_v": gz_v,
        "b_l1": b_l1, "b_p2m_chg": b_p2m_chg, "b_p2m_dip": b_p2m_dip,
        "m2m_levels": m2m_levels, "m2l_steps": m2l_steps,
        "b_l3_pack": b_l3_pack, "b_l3_m2p": b_l3_m2p, "l3_act_tt": l3_act_tt,
        "l3_act_offs": l3_act_offs, "pot_p": pot_p, "gx_p": gx_p, "gy_p": gy_p,
        "gz_p": gz_p, "b_l3_p2p": b_l3_p2p, "b_l4_p2l": b_l4_p2l,
        "b_l4_dip": b_l4_dip, "l4_act_tboxes": l4_act_tboxes,
        "l4_act_offs": l4_act_offs, "loc_p": loc_p, "b_l4_p2p": b_l4_p2p,
        "l2l_levels": l2l_levels, "b_l2p_pack": b_l2p_pack, "b_l2p": b_l2p,
    }
    self._fmm3d_ws_cache[key] = ws
    return ws
