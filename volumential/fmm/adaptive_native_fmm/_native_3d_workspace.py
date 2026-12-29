# SPDX-License-Identifier: MIT
"""Pre-bound Loopty Native-C 3D FMM kernel workspace builder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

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
        int(order),
        int(has_chg),
        int(has_dip),
        int(pg),
        int(l3_th),
        int(l4_th),
    )
    cached = self._fmm3d_ws_cache.get(key)
    if cached is not None:
        return cached

    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    tree = self.tree
    assert self._tile_plan is not None
    plan = self._tile_plan
    l34 = self._get_l34_plan(l3_th, l4_th)
    n_sh = (order + 1) ** 2
    is_yuk = 1 if self.kappa > 0.0 else 0
    sc = float(self.scale.real)
    pars = _schmidt_mode_parities(order)
    pars_i32 = np.ascontiguousarray(pars, dtype=np.int32)
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    tbls = af_k.schmidt_adaptive_tables(order)

    src_lp = plan.src_leaf_plan
    tgt_lp = plan.tgt_leaf_plan
    sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
    tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]
    if src_lp.is_contiguous:
        sx_v = np.ascontiguousarray(sx, dtype=np.float64)
        sy_v = np.ascontiguousarray(sy, dtype=np.float64)
        sz_v = np.ascontiguousarray(sz, dtype=np.float64)
    else:
        assert src_lp.gather_idx is not None
        sx_v = np.ascontiguousarray(sx[src_lp.gather_idx], dtype=np.float64)
        sy_v = np.ascontiguousarray(sy[src_lp.gather_idx], dtype=np.float64)
        sz_v = np.ascontiguousarray(sz[src_lp.gather_idx], dtype=np.float64)
    if tgt_lp.is_contiguous:
        tx_v = np.ascontiguousarray(tx, dtype=np.float64)
        ty_v = np.ascontiguousarray(ty, dtype=np.float64)
        tz_v = np.ascontiguousarray(tz, dtype=np.float64)
    else:
        assert tgt_lp.gather_idx is not None
        tx_v = np.ascontiguousarray(tx[tgt_lp.gather_idx], dtype=np.float64)
        ty_v = np.ascontiguousarray(ty[tgt_lp.gather_idx], dtype=np.float64)
        tz_v = np.ascontiguousarray(tz[tgt_lp.gather_idx], dtype=np.float64)

    src_offs_i64 = np.ascontiguousarray(src_lp.offsets, dtype=np.int64)
    tgt_offs_i64 = np.ascontiguousarray(tgt_lp.offsets, dtype=np.int64)
    sx_r = Rows(sx_v, offsets=src_offs_i64)
    sy_r = Rows(sy_v, offsets=src_offs_i64)
    sz_r = Rows(sz_v, offsets=src_offs_i64)
    tx_r = Rows(tx_v, offsets=tgt_offs_i64)
    ty_r = Rows(ty_v, offsets=tgt_offs_i64)
    tz_r = Rows(tz_v, offsets=tgt_offs_i64)

    q_src = np.zeros_like(sx_v)
    dx_src = np.zeros_like(sx_v)
    dy_src = np.zeros_like(sx_v)
    dz_src = np.zeros_like(sx_v)
    q_t = np.zeros_like(plan.stile_valid)
    dx_t = np.zeros_like(plan.stile_valid)
    dy_t = np.zeros_like(plan.stile_valid)
    dz_t = np.zeros_like(plan.stile_valid)
    zero_tile = np.zeros_like(plan.stile_valid)
    mp_d = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
    mp_src = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
    loc_d = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
    pot_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    gx_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    gy_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    gz_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    pot_v = np.zeros_like(tx_v)
    gx_v = np.zeros_like(tx_v)
    gy_v = np.zeros_like(tx_v)
    gz_v = np.zeros_like(tx_v)

    # Near-field List-1
    max_l1_dist = (
        2.0
        * math.sqrt(3.0)
        * (tree.root_extent / float(1 << plan.min_leaf_level))
    )
    b_l1 = _bind_tiled_p2p_stage(
        3,
        self.kappa,
        sc,
        bool(has_chg),
        bool(has_dip),
        plan.tx_t,
        plan.ty_t,
        plan.tz_t,
        plan.sx_t,
        plan.sy_t,
        plan.sz_t,
        q_t,
        dx_t,
        dy_t,
        dz_t,
        plan.l1_offs,
        plan.l1_nbrs,
        max_l1_dist,
        pot_t,
        gx_t,
        gy_t,
        gz_t,
    )

    # 1. P2M
    b_p2m_chg = None
    b_p2m_dip = None
    if src_lp.leaf_boxes.size > 0:
        if is_yuk == 0:
            kn_chg = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_p2m_laplace_chg", "<f8"
            )
            if has_chg:
                b_p2m_chg = kn_chg.bind(
                    src_lp.leaf_boxes,
                    src_lp.cx,
                    src_lp.cy,
                    src_lp.cz,
                    src_lp.inv_h,
                    sx_r,
                    sy_r,
                    sz_r,
                    Rows(q_src, offsets=src_offs_i64),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    mp_d,
                )
            if has_dip:
                mx_p = np.zeros_like(mp_d)
                my_p = np.zeros_like(mp_d)
                mz_p = np.zeros_like(mp_d)
                b_dx = kn_chg.bind(
                    src_lp.leaf_boxes,
                    src_lp.cx,
                    src_lp.cy,
                    src_lp.cz,
                    src_lp.inv_h,
                    sx_r,
                    sy_r,
                    sz_r,
                    Rows(dx_src, offsets=src_offs_i64),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    mx_p,
                )
                b_dy = kn_chg.bind(
                    src_lp.leaf_boxes,
                    src_lp.cx,
                    src_lp.cy,
                    src_lp.cz,
                    src_lp.inv_h,
                    sx_r,
                    sy_r,
                    sz_r,
                    Rows(dy_src, offsets=src_offs_i64),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    my_p,
                )
                b_dz = kn_chg.bind(
                    src_lp.leaf_boxes,
                    src_lp.cx,
                    src_lp.cy,
                    src_lp.cz,
                    src_lp.inv_h,
                    sx_r,
                    sy_r,
                    sz_r,
                    Rows(dz_src, offsets=src_offs_i64),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    mz_p,
                )
                kn_diff = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_apply_diff_add", "<f8"
                )
                b_df = kn_diff.bind(
                    src_lp.leaf_boxes,
                    src_lp.inv_h,
                    mx_p,
                    my_p,
                    mz_p,
                    tbls["dx_c0"],
                    tbls["dx_c1"],
                    tbls["dx_v0"],
                    tbls["dx_v1"],
                    tbls["dy_c0"],
                    tbls["dy_c1"],
                    tbls["dy_v0"],
                    tbls["dy_v1"],
                    tbls["dz_c0"],
                    tbls["dz_v0"],
                    mp_d,
                )
                b_p2m_dip = (mx_p, my_p, mz_p, b_dx, b_dy, b_dz, b_df)
        else:
            h_max_leaf = tree.root_extent / float(1 << src_lp.min_leaf_level)
            max_kr = self.kappa * 0.5 * math.sqrt(3.0) * h_max_leaf
            n_mil = af_k.compute_miller_start(
                order + (1 if has_dip else 0), max_kr
            )
            miller_c = af_k.miller_3d_cf_coefs(n_mil)
            if has_chg and not has_dip:
                kn_yc = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_p2m_yukawa_chg", "<f8"
                )
                b_p2m_chg = kn_yc.bind(
                    src_lp.leaf_boxes,
                    src_lp.cx,
                    src_lp.cy,
                    src_lp.cz,
                    src_lp.inv_h,
                    sx_r,
                    sy_r,
                    sz_r,
                    Rows(q_src, offsets=src_offs_i64),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    miller_c,
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    self.kappa,
                    mp_d,
                )
            else:
                gamma2_s = np.ascontiguousarray(
                    (self.kappa / src_lp.inv_h) ** 2, dtype=np.float64
                )
                kn_yf = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_p2m_yukawa_full", "<f8"
                )
                b_p2m_chg = kn_yf.bind(
                    src_lp.leaf_boxes,
                    src_lp.cx,
                    src_lp.cy,
                    src_lp.cz,
                    src_lp.inv_h,
                    gamma2_s,
                    sx_r,
                    sy_r,
                    sz_r,
                    Rows(q_src, offsets=src_offs_i64),
                    Rows(dx_src, offsets=src_offs_i64),
                    Rows(dy_src, offsets=src_offs_i64),
                    Rows(dz_src, offsets=src_offs_i64),
                    tbls["a_mat"],
                    tbls["b_mat"],
                    tbls["sec_shift"],
                    miller_c,
                    tbls["sh_cos"],
                    tbls["sh_sin"],
                    tbls["deg_of_sh"],
                    tbls["inv_2n3"],
                    tbls["dx_c0"],
                    tbls["dx_c1"],
                    tbls["dx_v0"],
                    tbls["dx_v1"],
                    tbls["dy_c0"],
                    tbls["dy_c1"],
                    tbls["dy_v0"],
                    tbls["dy_v1"],
                    tbls["dz_c0"],
                    tbls["dz_v0"],
                    self.kappa,
                    1.0 if has_chg else 0.0,
                    1.0 if has_dip else 0.0,
                    mp_d,
                )

    # 2. M2M levels
    m2m_levels: list[Any] = []
    for lv in range(tree.max_depth - 1, 1, -1):
        b0 = int(tree.level_box_starts[lv])
        b1 = int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        cands = np.arange(b0, b1, dtype=np.int32)
        par_boxes = np.ascontiguousarray(
            cands[
                (tree.is_leaf[cands] == 0)
                & (tree.src_end[cands] > tree.src_start[cands])
            ],
            dtype=np.int32,
        )
        if par_boxes.size == 0:
            continue
        ch = tree.children[par_boxes]
        valid = ch >= 0
        ch_safe = np.where(valid, ch, 0).astype(np.int32, copy=False)
        has_src = valid & (tree.src_end[ch_safe] > tree.src_start[ch_safe])
        if not np.any(has_src):
            continue
        h_c = tree.root_extent / float(1 << (lv + 1))
        g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
        t_mat = np.ascontiguousarray(
            _build_octant_m2m_matrix_cached(order, g_c), dtype=np.float64
        )
        kn_m2m = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_m2m_level", "<f8", parallel=par_boxes.size >= 32
        )
        m2m_levels.append(
            kn_m2m.bind(
                par_boxes,
                np.ascontiguousarray(ch_safe, dtype=np.int32),
                np.ascontiguousarray(has_src.astype(np.float64)),
                wh8,
                xor8,
                pars_i32,
                t_mat,
                mp_src,
                mp_d,
            )
        )

    # 3. List-2 M2L steps
    w_col_idx = tbls["w_col_idx"]
    m2l_steps: list[dict[str, Any]] = []
    assert self._cone_plans_3d is not None
    for cone_plan in self._cone_plans_3d:
        h_lv = tree.root_extent / float(1 << cone_plan.level)
        inv_h_f = 1.0 / h_lv
        g_k = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_lv:.12g}")
        ops = _build_m2l_3d_ops_cached(order, g_k, self.tol)
        n_ch = int(ops.n_ch)
        n_ch_re = int(ops.n_ch_re)
        n_ch_im = n_ch - n_ch_re
        n_lam = int(ops.n_lam)
        ch_is_imag_f = np.ascontiguousarray(ops.ch_is_imag, dtype=np.float64)
        for ax in range(3):
            entry = cone_plan.axes[ax]
            if entry is None:
                continue
            act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
            n_act_s = int(act_s.size)
            n_act_t = int(act_t.size)
            if n_act_s == 0 or n_act_t == 0:
                continue
            par_s = n_act_s >= 32
            kn_wrot_s = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_wigner_rot", "<f8", parallel=par_s
            )
            kn_m2e_rad = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_m2e_rad", "<f8", parallel=par_s
            )
            kn_m2e_az = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_m2e_az", "<f8", parallel=par_s
            )
            n_exp = int(ops.mode_counts[ax])
            w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
            w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
            ring_modes_rows = Rows(
                np.arange(n_exp, dtype=np.int32),
                offsets=np.ascontiguousarray(
                    ops.ring_starts[ax], dtype=np.int64
                ),
            )
            m_sub = np.empty((n_act_s, n_sh), dtype=np.float64)
            m_rot = (
                np.empty((n_act_s, n_sh), dtype=np.float64)
                if ax != 0
                else None
            )
            b_wrot_fwd = (
                kn_wrot_s.bind(w_fwd, w_col_idx, m_sub, m_rot)
                if ax != 0
                else None
            )
            m_use = m_rot if m_rot is not None else m_sub
            wp = np.empty((n_act_s, n_lam, n_ch), dtype=np.float64)
            wn = np.empty((n_act_s, n_lam, n_ch), dtype=np.float64)
            wp_re = np.empty((n_act_s, n_lam, n_ch_re), dtype=np.float64)
            wp_im = np.empty((n_act_s, n_lam, n_ch_im), dtype=np.float64)
            wn_re = np.empty((n_act_s, n_lam, n_ch_re), dtype=np.float64)
            wn_im = np.empty((n_act_s, n_lam, n_ch_im), dtype=np.float64)
            ep_re = np.empty((n_act_s, n_exp), dtype=np.float64)
            ep_im = np.empty((n_act_s, n_exp), dtype=np.float64)
            en_re = np.empty((n_act_s, n_exp), dtype=np.float64)
            en_im = np.empty((n_act_s, n_exp), dtype=np.float64)
            b_m2e_rad = kn_m2e_rad.bind(
                m_use,
                ops.rad_even_val,
                ops.rad_even_col,
                ops.rad_odd_val,
                ops.rad_odd_col,
                wp,
                wn,
            )
            b_m2e_az = kn_m2e_az.bind(
                wp_re,
                wp_im,
                wn_re,
                wn_im,
                ops.ring_of_mode[ax],
                ops.az_m2e_re[ax],
                ops.az_m2e_im[ax],
                ep_re,
                ep_im,
                en_re,
                en_im,
            )
            sh_pos_re = ops.shift_re[2 * ax]
            sh_pos_im = ops.shift_im[2 * ax]
            sh_neg_re = ops.shift_re[2 * ax + 1]
            sh_neg_im = ops.shift_im[2 * ax + 1]
            chunks: list[dict[str, Any]] = []
            chunk_t = min(n_act_t, 256)
            for t0 in range(0, n_act_t, chunk_t):
                t1 = min(t0 + chunk_t, n_act_t)
                nt_c = t1 - t0
                par_t = nt_c >= 32
                kn_e2e = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_e2e_cone", "<f8", parallel=par_t
                )
                kn_e2l_az = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_e2l_az", "<f8", parallel=par_t
                )
                kn_e2l_rad = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_e2l_rad", "<f8", parallel=par_t
                )
                kn_wrot_t = af_k.native_c_adaptive_fmm_kernel(
                    "fmm3d_wigner_rot", "<f8", parallel=par_t
                )
                ps0, ps1 = int(ps[t0]), int(ps[t1])
                ns0, ns1 = int(ns_a[t0]), int(ns_a[t1])
                ps_loc = np.ascontiguousarray(
                    ps[t0 : t1 + 1] - ps0, dtype=np.int64
                )
                ns_loc = np.ascontiguousarray(
                    ns_a[t0 : t1 + 1] - ns0, dtype=np.int64
                )
                psi_loc = np.ascontiguousarray(psi[ps0:ps1], dtype=np.int32)
                pci_loc = np.ascontiguousarray(pci[ps0:ps1], dtype=np.int32)
                nsi_loc = np.ascontiguousarray(nsi[ns0:ns1], dtype=np.int32)
                nci_loc = np.ascontiguousarray(nci[ns0:ns1], dtype=np.int32)
                vp_r = np.empty((nt_c, n_exp), dtype=np.float64)
                vp_i = np.empty((nt_c, n_exp), dtype=np.float64)
                vn_r = np.empty((nt_c, n_exp), dtype=np.float64)
                vn_i = np.empty((nt_c, n_exp), dtype=np.float64)
                t_ev = np.empty((nt_c, n_lam, n_ch), dtype=np.float64)
                t_od = np.empty((nt_c, n_lam, n_ch), dtype=np.float64)
                l_rot = np.empty((nt_c, n_sh), dtype=np.float64)
                l_out = (
                    np.empty((nt_c, n_sh), dtype=np.float64)
                    if ax != 0
                    else None
                )
                b_e2e = kn_e2e.bind(
                    ep_re,
                    ep_im,
                    en_re,
                    en_im,
                    sh_pos_re,
                    sh_pos_im,
                    sh_neg_re,
                    sh_neg_im,
                    Rows(psi_loc, offsets=ps_loc),
                    Rows(pci_loc, offsets=ps_loc),
                    Rows(nsi_loc, offsets=ns_loc),
                    Rows(nci_loc, offsets=ns_loc),
                    vp_r,
                    vp_i,
                    vn_r,
                    vn_i,
                )
                b_e2l_az = kn_e2l_az.bind(
                    vp_r,
                    vp_i,
                    vn_r,
                    vn_i,
                    ring_modes_rows,
                    ops.az_e2l[ax],
                    ch_is_imag_f,
                    t_ev,
                    t_od,
                )
                b_e2l_rad = kn_e2l_rad.bind(
                    t_ev,
                    t_od,
                    ops.rad_e2l_val,
                    ops.sh_to_ch,
                    ops.sh_z_par,
                    l_rot,
                )
                b_wrot_bwd = (
                    kn_wrot_t.bind(w_bwd, w_col_idx, l_rot, l_out)
                    if ax != 0
                    else None
                )
                chunks.append(
                    {
                        "b_e2e": b_e2e,
                        "b_e2l_az": b_e2l_az,
                        "b_e2l_rad": b_e2l_rad,
                        "b_wrot_bwd": b_wrot_bwd,
                        "out_buf": l_out if l_out is not None else l_rot,
                        "act_t": act_t[t0:t1],
                    }
                )
            m2l_steps.append(
                {
                    "act_s": act_s,
                    "inv_h": inv_h_f,
                    "n_ch_re": n_ch_re,
                    "m_sub": m_sub,
                    "wp": wp,
                    "wn": wn,
                    "wp_re": wp_re,
                    "wp_im": wp_im,
                    "wn_re": wn_re,
                    "wn_im": wn_im,
                    "b_wrot_fwd": b_wrot_fwd,
                    "b_m2e_rad": b_m2e_rad,
                    "b_m2e_az": b_m2e_az,
                    "chunks": chunks,
                }
            )

    # 4. List-3 M2P & P2P
    b_l3_pack = None
    b_l3_m2p = None
    l3_act_tt = np.zeros(0, dtype=np.int64)
    l3_act_offs = np.zeros(0, dtype=np.int32)
    pot_p = np.zeros((0, 16), dtype=np.float64)
    gx_p = np.zeros((0, 16), dtype=np.float64)
    gy_p = np.zeros((0, 16), dtype=np.float64)
    gz_p = np.zeros((0, 16), dtype=np.float64)
    if l34.l3_has_m2p:
        kn_pack = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_diff_t_pack", "<f8"
        )
        kn_l3 = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_list3_m2p", "<f8", is_yukawa=bool(is_yuk)
        )
        l3_counts = np.diff(l34.l3_m2p_offs)
        l3_act_tt = np.nonzero(l3_counts > 0)[0]
        l3_pair_tt = np.ascontiguousarray(
            np.repeat(l3_act_tt.astype(np.int32), l3_counts[l3_act_tt]),
            dtype=np.int32,
        )
        l3_act_offs = l34.l3_m2p_offs[l3_act_tt]
        n_l3_pairs = int(l34.l3_m2p_sboxes.size)
        all_boxes = np.arange(tree.n_boxes, dtype=np.int32)
        mp4 = np.empty((tree.n_boxes, 4, n_sh), dtype=np.float64)
        pot_p = np.empty((n_l3_pairs, 16), dtype=np.float64)
        gx_p = np.empty((n_l3_pairs, 16), dtype=np.float64)
        gy_p = np.empty((n_l3_pairs, 16), dtype=np.float64)
        gz_p = np.empty((n_l3_pairs, 16), dtype=np.float64)
        b_l3_pack = kn_pack.bind(
            all_boxes,
            mp_d,
            tbls["dxt_c0"],
            tbls["dxt_c1"],
            tbls["dxt_v0"],
            tbls["dxt_v1"],
            tbls["dyt_c0"],
            tbls["dyt_c1"],
            tbls["dyt_v0"],
            tbls["dyt_v1"],
            tbls["dzt_c0"],
            tbls["dzt_v0"],
            mp4,
        )
        b_l3_m2p = kn_l3.bind(
            l3_pair_tt,
            l34.l3_m2p_sboxes,
            plan.tx_t,
            plan.ty_t,
            plan.tz_t,
            plan.box_cx,
            plan.box_cy,
            plan.box_cz,
            plan.box_inv_h,
            mp4,
            tbls["a_mat"],
            tbls["b_mat"],
            tbls["sec_shift"],
            tbls["k_coef"],
            tbls["sh_cos"],
            tbls["sh_sin"],
            self.kappa,
            sc,
            pot_p,
            gx_p,
            gy_p,
            gz_p,
        )

    max_l34_dist = math.sqrt(3.0) * tree.root_extent
    l3_q_t = (
        np.zeros_like(l34.l3_extra_valid)
        if l34.l3_has_p2p
        else np.zeros((0, 16), dtype=np.float64)
    )
    l3_dx_t = np.zeros_like(l3_q_t)
    l3_dy_t = np.zeros_like(l3_q_t)
    l3_dz_t = np.zeros_like(l3_q_t)
    b_l3_p2p = (
        _bind_tiled_p2p_stage(
            3,
            self.kappa,
            sc,
            bool(has_chg),
            bool(has_dip),
            plan.tx_t,
            plan.ty_t,
            plan.tz_t,
            l34.l3_extra_sx,
            l34.l3_extra_sy,
            l34.l3_extra_sz,
            l3_q_t,
            l3_dx_t,
            l3_dy_t,
            l3_dz_t,
            l34.l3_p2p_offs,
            l34.l3_p2p_stiles,
            max_l34_dist,
            pot_t,
            gx_t,
            gy_t,
            gz_t,
        )
        if l34.l3_has_p2p
        else None
    )

    # 5. List-4 P2L & P2P
    b_l4_p2l = None
    b_l4_dip = None
    l4_act_tboxes = np.zeros(0, dtype=np.int32)
    l4_act_offs = np.zeros(0, dtype=np.int32)
    loc_p = np.zeros((0, n_sh), dtype=np.float64)
    if l34.l4_has_p2l:
        kn_l4 = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_list4_p2l", "<f8", is_yukawa=bool(is_yuk)
        )
        l4_counts = np.diff(l34.l4_p2l_offs)
        l4_act_rel = np.nonzero(l4_counts > 0)[0]
        l4_rep = np.repeat(l4_act_rel, l4_counts[l4_act_rel])
        l4_pair_cx = np.ascontiguousarray(
            l34.l4_p2l_cx[l4_rep], dtype=np.float64
        )
        l4_pair_cy = np.ascontiguousarray(
            l34.l4_p2l_cy[l4_rep], dtype=np.float64
        )
        l4_pair_cz = np.ascontiguousarray(
            l34.l4_p2l_cz[l4_rep], dtype=np.float64
        )
        l4_pair_inv_h = np.ascontiguousarray(
            l34.l4_p2l_inv_h[l4_rep], dtype=np.float64
        )
        l4_act_offs = l34.l4_p2l_offs[l4_act_rel]
        l4_act_tboxes = np.ascontiguousarray(
            l34.l4_p2l_tboxes[l4_act_rel], dtype=np.int32
        )
        n_l4_pairs = int(l34.l4_p2l_stiles.size)
        loc_p = np.empty((n_l4_pairs, n_sh), dtype=np.float64)
        w_chg = 1.0 if has_chg else 0.0
        w_dip = 1.0 if has_dip else 0.0
        b_l4_p2l = kn_l4.bind(
            l4_pair_cx,
            l4_pair_cy,
            l4_pair_cz,
            l4_pair_inv_h,
            l34.l4_p2l_stiles,
            plan.sx_t,
            plan.sy_t,
            plan.sz_t,
            q_t,
            dx_t,
            dy_t,
            dz_t,
            tbls["a_mat"],
            tbls["b_mat"],
            tbls["sec_shift"],
            tbls["k_coef"],
            tbls["sh_cos"],
            tbls["sh_sin"],
            self.kappa,
            w_chg,
            w_dip,
            0.0,
            loc_p,
        )
        if has_dip:
            mx_l = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
            my_l = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
            mz_l = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
            b_lx = kn_l4.bind(
                l4_pair_cx,
                l4_pair_cy,
                l4_pair_cz,
                l4_pair_inv_h,
                l34.l4_p2l_stiles,
                plan.sx_t,
                plan.sy_t,
                plan.sz_t,
                dx_t,
                zero_tile,
                zero_tile,
                zero_tile,
                tbls["a_mat"],
                tbls["b_mat"],
                tbls["sec_shift"],
                tbls["k_coef"],
                tbls["sh_cos"],
                tbls["sh_sin"],
                self.kappa,
                0.0,
                0.0,
                1.0,
                loc_p,
            )
            b_ly = kn_l4.bind(
                l4_pair_cx,
                l4_pair_cy,
                l4_pair_cz,
                l4_pair_inv_h,
                l34.l4_p2l_stiles,
                plan.sx_t,
                plan.sy_t,
                plan.sz_t,
                dy_t,
                zero_tile,
                zero_tile,
                zero_tile,
                tbls["a_mat"],
                tbls["b_mat"],
                tbls["sec_shift"],
                tbls["k_coef"],
                tbls["sh_cos"],
                tbls["sh_sin"],
                self.kappa,
                0.0,
                0.0,
                1.0,
                loc_p,
            )
            b_lz = kn_l4.bind(
                l4_pair_cx,
                l4_pair_cy,
                l4_pair_cz,
                l4_pair_inv_h,
                l34.l4_p2l_stiles,
                plan.sx_t,
                plan.sy_t,
                plan.sz_t,
                dz_t,
                zero_tile,
                zero_tile,
                zero_tile,
                tbls["a_mat"],
                tbls["b_mat"],
                tbls["sec_shift"],
                tbls["k_coef"],
                tbls["sh_cos"],
                tbls["sh_sin"],
                self.kappa,
                0.0,
                0.0,
                1.0,
                loc_p,
            )
            kn_diff = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_apply_diff_add", "<f8"
            )
            ones_l4 = np.ones(l4_act_tboxes.size, dtype=np.float64)
            b_ldf = kn_diff.bind(
                l4_act_tboxes,
                ones_l4,
                mx_l,
                my_l,
                mz_l,
                tbls["dx_c0"],
                tbls["dx_c1"],
                tbls["dx_v0"],
                tbls["dx_v1"],
                tbls["dy_c0"],
                tbls["dy_c1"],
                tbls["dy_v0"],
                tbls["dy_v1"],
                tbls["dz_c0"],
                tbls["dz_v0"],
                loc_d,
            )
            b_l4_dip = (mx_l, my_l, mz_l, b_lx, b_ly, b_lz, b_ldf)

    b_l4_p2p = (
        _bind_tiled_p2p_stage(
            3,
            self.kappa,
            sc,
            bool(has_chg),
            bool(has_dip),
            plan.tx_t,
            plan.ty_t,
            plan.tz_t,
            plan.sx_t,
            plan.sy_t,
            plan.sz_t,
            q_t,
            dx_t,
            dy_t,
            dz_t,
            l34.l4_p2p_offs,
            l34.l4_p2p_stiles,
            max_l34_dist,
            pot_t,
            gx_t,
            gy_t,
            gz_t,
        )
        if l34.l4_has_p2p
        else None
    )

    # 6. L2L levels
    l2l_levels: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
    for lv in range(2, tree.max_depth):
        b0 = int(tree.level_box_starts[lv])
        b1 = int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        cands = np.arange(b0, b1, dtype=np.int32)
        par_boxes = np.ascontiguousarray(
            cands[
                (tree.is_leaf[cands] == 0)
                & (tree.tgt_end[cands] > tree.tgt_start[cands])
            ],
            dtype=np.int32,
        )
        if par_boxes.size == 0:
            continue
        ch = tree.children[par_boxes]
        valid = ch >= 0
        ch_safe = np.where(valid, ch, 0).astype(np.int32, copy=False)
        has_tgt = valid & (tree.tgt_end[ch_safe] > tree.tgt_start[ch_safe])
        if not np.any(has_tgt):
            continue
        h_c = tree.root_extent / float(1 << (lv + 1))
        g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
        t_mat = np.ascontiguousarray(
            _build_octant_m2m_matrix_cached(order, g_c), dtype=np.float64
        )
        ch_out = np.empty((par_boxes.size, 8, n_sh), dtype=np.float64)
        valid_c = ch_safe[has_tgt]
        kn_l2l = af_k.native_c_adaptive_fmm_kernel(
            "fmm3d_l2l_level", "<f8", parallel=par_boxes.size >= 32
        )
        b_l2l = kn_l2l.bind(
            par_boxes, wh8, xor8, pars_i32, t_mat, loc_d, ch_out
        )
        l2l_levels.append((valid_c, has_tgt, ch_out, b_l2l))

    # 7. L2P
    b_l2p_pack = None
    b_l2p = None
    if tgt_lp.leaf_boxes.size > 0:
        if is_yuk == 0 and pg == 1:
            kn_l2p1 = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2p_laplace_pg1", "<f8"
            )
            b_l2p = kn_l2p1.bind(
                tgt_lp.leaf_boxes,
                tgt_lp.cx,
                tgt_lp.cy,
                tgt_lp.cz,
                tgt_lp.inv_h,
                tx_r,
                ty_r,
                tz_r,
                loc_d,
                tbls["a_mat"],
                tbls["b_mat"],
                tbls["sec_shift"],
                tbls["sh_cos"],
                tbls["sh_sin"],
                sc,
                Rows(pot_v, offsets=tgt_offs_i64),
            )
        elif is_yuk == 0:
            kn_pack = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_diff_t_pack", "<f8"
            )
            kn_l2p2 = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2p_laplace_pg2", "<f8"
            )
            loc4 = np.empty(
                (tgt_lp.leaf_boxes.size, 4, n_sh), dtype=np.float64
            )
            b_l2p_pack = kn_pack.bind(
                tgt_lp.leaf_boxes,
                loc_d,
                tbls["dxt_c0"],
                tbls["dxt_c1"],
                tbls["dxt_v0"],
                tbls["dxt_v1"],
                tbls["dyt_c0"],
                tbls["dyt_c1"],
                tbls["dyt_v0"],
                tbls["dyt_v1"],
                tbls["dzt_c0"],
                tbls["dzt_v0"],
                loc4,
            )
            b_l2p = kn_l2p2.bind(
                tgt_lp.cx,
                tgt_lp.cy,
                tgt_lp.cz,
                tgt_lp.inv_h,
                tx_r,
                ty_r,
                tz_r,
                loc4,
                tbls["a_mat"],
                tbls["b_mat"],
                tbls["sec_shift"],
                tbls["sh_cos"],
                tbls["sh_sin"],
                sc,
                Rows(pot_v, offsets=tgt_offs_i64),
                Rows(gx_v, offsets=tgt_offs_i64),
                Rows(gy_v, offsets=tgt_offs_i64),
                Rows(gz_v, offsets=tgt_offs_i64),
            )
        else:
            h_max_leaf = tree.root_extent / float(1 << tgt_lp.min_leaf_level)
            max_kr = self.kappa * 0.5 * math.sqrt(3.0) * h_max_leaf
            n_mil = af_k.compute_miller_start(order + 1, max_kr)
            miller_c = af_k.miller_3d_cf_coefs(n_mil)
            gamma2_t = np.ascontiguousarray(
                (self.kappa / tgt_lp.inv_h) ** 2, dtype=np.float64
            )
            kn_ly = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2p_yukawa_pg2", "<f8"
            )
            b_l2p = kn_ly.bind(
                tgt_lp.leaf_boxes,
                tgt_lp.cx,
                tgt_lp.cy,
                tgt_lp.cz,
                tgt_lp.inv_h,
                gamma2_t,
                tx_r,
                ty_r,
                tz_r,
                loc_d,
                tbls["a_mat"],
                tbls["b_mat"],
                tbls["sec_shift"],
                miller_c,
                tbls["sh_cos"],
                tbls["sh_sin"],
                tbls["deg_of_sh"],
                tbls["inv_2n3"],
                tbls["dx_c0"],
                tbls["dx_c1"],
                tbls["dx_v0"],
                tbls["dx_v1"],
                tbls["dy_c0"],
                tbls["dy_c1"],
                tbls["dy_v0"],
                tbls["dy_v1"],
                tbls["dz_c0"],
                tbls["dz_v0"],
                self.kappa,
                sc,
                Rows(pot_v, offsets=tgt_offs_i64),
                Rows(gx_v, offsets=tgt_offs_i64),
                Rows(gy_v, offsets=tgt_offs_i64),
                Rows(gz_v, offsets=tgt_offs_i64),
            )

    ws: dict[str, Any] = {
        "l34": l34,
        "q_src": q_src,
        "dx_src": dx_src,
        "dy_src": dy_src,
        "dz_src": dz_src,
        "q_t": q_t,
        "dx_t": dx_t,
        "dy_t": dy_t,
        "dz_t": dz_t,
        "l3_q_t": l3_q_t,
        "l3_dx_t": l3_dx_t,
        "l3_dy_t": l3_dy_t,
        "l3_dz_t": l3_dz_t,
        "mp_d": mp_d,
        "mp_src": mp_src,
        "loc_d": loc_d,
        "pot_t": pot_t,
        "gx_t": gx_t,
        "gy_t": gy_t,
        "gz_t": gz_t,
        "pot_v": pot_v,
        "gx_v": gx_v,
        "gy_v": gy_v,
        "gz_v": gz_v,
        "b_l1": b_l1,
        "b_p2m_chg": b_p2m_chg,
        "b_p2m_dip": b_p2m_dip,
        "m2m_levels": m2m_levels,
        "m2l_steps": m2l_steps,
        "b_l3_pack": b_l3_pack,
        "b_l3_m2p": b_l3_m2p,
        "l3_act_tt": l3_act_tt,
        "l3_act_offs": l3_act_offs,
        "pot_p": pot_p,
        "gx_p": gx_p,
        "gy_p": gy_p,
        "gz_p": gz_p,
        "b_l3_p2p": b_l3_p2p,
        "b_l4_p2l": b_l4_p2l,
        "b_l4_dip": b_l4_dip,
        "l4_act_tboxes": l4_act_tboxes,
        "l4_act_offs": l4_act_offs,
        "loc_p": loc_p,
        "b_l4_p2p": b_l4_p2p,
        "l2l_levels": l2l_levels,
        "b_l2p_pack": b_l2p_pack,
        "b_l2p": b_l2p,
    }
    self._fmm3d_ws_cache[key] = ws
    return ws
