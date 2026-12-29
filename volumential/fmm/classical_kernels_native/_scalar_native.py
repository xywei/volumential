# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Native Loopty workspace builder and evaluator helpers for AdaptiveClassicalFMM."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached,
    _schmidt_diff_csr,
    _schmidt_mode_parities,
    _schmidt_recurrence_tables,
)
from volumential.fmm.classical_kernels_native._helm3d_ops import (
    _build_m2l_3d_helm_ops_cached,
    _build_octant_m2m_helm3d_cached,
)
from volumential.fmm.classical_kernels_native._lap2d_loopty import (
    _eval_lap2d_far_loopty,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _EMPTY_F64,
    _P2P_W,
    _f64,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _get_list1_tile_plan,
    _helm3d_wh_tables,
    _i32,
    _pad_targets_w4,
    _run_list1_2d_lap_loopty,
    _run_list1_3d_helm_loopty,
    _run_list1_3d_real_loopty,
)


def _get_fmm3d_far_workspace_impl(self: Any, order: int, nd: int) -> dict[str, Any]:
    """Build or return cached batched multi-``nd`` 3D real FMM far-field workspace."""
    key = (int(order), int(nd))
    cached = self._fmm3d_far_ws_cache.get(key)
    if cached is not None:
        return cached

    from loopty import Rows

    from volumential.fmm.adaptive_native_fmm import _get_adaptive_kernels_mod

    af_k = _get_adaptive_kernels_mod()
    tree = self.tree
    n_sh = (order + 1) ** 2
    is_yuk = 1 if self.kappa > 0.0 else 0
    pars_i32 = np.ascontiguousarray(_schmidt_mode_parities(order), dtype=np.int32)
    wh8, xor8 = af_k.wh8_and_xor8_tables()

    mp_d = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
    mp_src = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
    loc_d = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)

    # 1. M2M levels (pre-bound per-d; skipped automatically when empty)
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

    # 2. List-2 M2L steps (W=4 SIMD-batched, L1-hot, branchless Loopty!)
    m2l_steps: list[dict[str, Any]] = []
    assert self._cone_plans_3d is not None
    for cone_plan in self._cone_plans_3d:
        h_lv = tree.root_extent / float(1 << cone_plan.level)
        inv_h_f = 1.0 / h_lv
        g_k = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_lv:.12g}")
        ops = _build_m2l_3d_ops_cached(order, g_k, self.tol)
        n_ch_re = int(ops.n_ch_re)
        n_ch_im = int(ops.n_ch) - n_ch_re
        rad_ev_re = np.ascontiguousarray(
            ops.rad_even_val[:n_ch_re].transpose(1, 0, 2), dtype=np.float64
        )
        rad_ec_re = np.ascontiguousarray(ops.rad_even_col[:n_ch_re], dtype=np.int32)
        rad_ov_re = np.ascontiguousarray(
            ops.rad_odd_val[:n_ch_re].transpose(1, 0, 2), dtype=np.float64
        )
        rad_oc_re = np.ascontiguousarray(ops.rad_odd_col[:n_ch_re], dtype=np.int32)
        rad_ev_im = np.ascontiguousarray(
            ops.rad_even_val[n_ch_re:].transpose(1, 0, 2), dtype=np.float64
        )
        rad_ec_im = np.ascontiguousarray(ops.rad_even_col[n_ch_re:], dtype=np.int32)
        rad_ov_im = np.ascontiguousarray(
            ops.rad_odd_val[n_ch_re:].transpose(1, 0, 2), dtype=np.float64
        )
        rad_oc_im = np.ascontiguousarray(ops.rad_odd_col[n_ch_re:], dtype=np.int32)
        is_im_sh = ops.ch_is_imag[ops.sh_to_ch] >= 0.5
        is_odd_sh = ops.sh_z_par <= 0.0
        sh_slot = np.ascontiguousarray(
            is_im_sh.astype(np.int32) * 2 + is_odd_sh.astype(np.int32),
            dtype=np.int32,
        )
        sh_c = np.ascontiguousarray(
            np.where(is_im_sh, ops.sh_to_ch - n_ch_re, ops.sh_to_ch),
            dtype=np.int32,
        )
        # Pack block-diagonal Wigner matrices as exact ragged Rows (zero padding!)
        w_offs = np.empty(n_sh + 1, dtype=np.int64)
        w_offs[0] = 0
        w_cols_list: list[np.ndarray] = []
        for r_i in range(n_sh):
            s0_i = int(ops.deg_meta[r_i, 0])
            w_i = int(ops.deg_meta[r_i, 1])
            w_offs[r_i + 1] = w_offs[r_i] + w_i
            w_cols_list.append(np.arange(s0_i, s0_i + w_i, dtype=np.int32))
        w_col_rows = Rows(
            np.ascontiguousarray(np.concatenate(w_cols_list), dtype=np.int32),
            offsets=w_offs,
        )

        def _pack_w_rows(
            w_dense: np.ndarray,
            deg_meta: np.ndarray = ops.deg_meta,
            offs: np.ndarray = w_offs,
        ) -> Any:
            vals = [
                w_dense[r_i, : int(deg_meta[r_i, 1])]
                for r_i in range(n_sh)
            ]
            return Rows(
                np.ascontiguousarray(np.concatenate(vals), dtype=np.float64),
                offsets=offs,
            )

        w_rows_fwd = (None, _pack_w_rows(ops.w_z2y), _pack_w_rows(ops.w_z2x))
        w_rows_bwd = (None, _pack_w_rows(ops.w_y2z), _pack_w_rows(ops.w_x2z))

        for ax in range(3):
            entry = cone_plan.axes[ax]
            if entry is None:
                continue
            act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
            n_act_s = int(act_s.size)
            n_act_t = int(act_t.size)
            if n_act_s == 0 or n_act_t == 0:
                continue
            n_act_s_pad = ((n_act_s + 3) // 4) * 4
            n_bt_s_per_d = n_act_s_pad // 4
            n_bt_s = nd * n_bt_s_per_d
            par_s = n_bt_s >= 8
            kn_wrot_s = _get_classical_native_kernel(
                "fmm3d_real_wrot_nd", parallel=par_s
            )
            kn_m2e = _get_classical_native_kernel(
                "fmm3d_real_m2e_nd", parallel=par_s
            )
            n_exp = int(ops.mode_counts[ax])
            w_fwd_r = w_rows_fwd[ax]
            w_bwd_r = w_rows_bwd[ax]
            ring_modes_rows = Rows(
                np.arange(n_exp, dtype=np.int32),
                offsets=np.ascontiguousarray(
                    ops.ring_starts[ax], dtype=np.int64
                ),
            )
            n_ch_pad = max(n_ch_re, n_ch_im)
            az_e2l_re_pad = np.zeros((n_exp, n_ch_pad), dtype=np.float64)
            az_e2l_re_pad[:, :n_ch_re] = ops.az_e2l[ax][:, :n_ch_re]
            az_e2l_im_pad = np.zeros((n_exp, n_ch_pad), dtype=np.float64)
            az_e2l_im_pad[:, :n_ch_im] = ops.az_e2l[ax][:, n_ch_re:]

            m_pad = (
                np.zeros((n_act_s_pad, nd, n_sh), dtype=np.float64)
                if n_act_s_pad != n_act_s
                else None
            )
            m_sub = np.empty((n_bt_s, n_sh, 4), dtype=np.float64)
            m_rot = (
                np.empty((n_bt_s, n_sh, 4), dtype=np.float64)
                if ax != 0
                else None
            )
            b_wrot_fwd = (
                kn_wrot_s.bind(w_fwd_r, w_col_rows, m_sub, m_rot)
                if ax != 0
                else None
            )
            m_use = m_rot if m_rot is not None else m_sub
            ep_re = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
            ep_im = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
            en_re = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
            en_im = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
            b_m2e = kn_m2e.bind(
                m_use,
                rad_ev_re,
                rad_ec_re,
                rad_ov_re,
                rad_oc_re,
                rad_ev_im,
                rad_ec_im,
                rad_ov_im,
                rad_oc_im,
                ring_modes_rows,
                ops.az_m2e_re[ax],
                ops.az_m2e_im[ax],
                ep_re.reshape(n_bt_s, 4, n_exp),
                ep_im.reshape(n_bt_s, 4, n_exp),
                en_re.reshape(n_bt_s, 4, n_exp),
                en_im.reshape(n_bt_s, 4, n_exp),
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
                nt_c_pad = ((nt_c + 3) // 4) * 4
                n_bt_t_per_d = nt_c_pad // 4
                n_bt_t = nd * n_bt_t_per_d
                par_t_e2e = (nt_c_pad * nd) >= 32
                par_t_w4 = n_bt_t >= 8
                kn_e2e = _get_classical_native_kernel(
                    "fmm3d_real_e2e_nd", parallel=par_t_e2e
                )
                kn_e2l = _get_classical_native_kernel(
                    "fmm3d_real_e2l_nd", parallel=par_t_w4
                )
                kn_wrot_t = _get_classical_native_kernel(
                    "fmm3d_real_wrot_nd", parallel=par_t_w4
                )
                ps0, ps1 = int(ps[t0]), int(ps[t1])
                ns0, ns1 = int(ns_a[t0]), int(ns_a[t1])
                ps_loc_raw = np.ascontiguousarray(
                    ps[t0 : t1 + 1] - ps0, dtype=np.int64
                )
                ns_loc_raw = np.ascontiguousarray(
                    ns_a[t0 : t1 + 1] - ns0, dtype=np.int64
                )
                if nt_c_pad != nt_c:
                    pad_n = nt_c_pad - nt_c
                    ps_loc = np.concatenate(
                        [ps_loc_raw, np.full(pad_n, ps_loc_raw[-1], dtype=np.int64)]
                    )
                    ns_loc = np.concatenate(
                        [ns_loc_raw, np.full(pad_n, ns_loc_raw[-1], dtype=np.int64)]
                    )
                else:
                    ps_loc = ps_loc_raw
                    ns_loc = ns_loc_raw
                psi_loc = np.ascontiguousarray(psi[ps0:ps1], dtype=np.int32)
                pci_loc = np.ascontiguousarray(pci[ps0:ps1], dtype=np.int32)
                nsi_loc = np.ascontiguousarray(nsi[ns0:ns1], dtype=np.int32)
                nci_loc = np.ascontiguousarray(nci[ns0:ns1], dtype=np.int32)
                vp_r = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                vp_i = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                vn_r = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                vn_i = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                l_rot = np.empty((n_bt_t, n_sh, 4), dtype=np.float64)
                l_out = (
                    np.empty((n_bt_t, n_sh, 4), dtype=np.float64)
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
                b_e2l = kn_e2l.bind(
                    vp_r.reshape(n_bt_t, 4, n_exp),
                    vp_i.reshape(n_bt_t, 4, n_exp),
                    vn_r.reshape(n_bt_t, 4, n_exp),
                    vn_i.reshape(n_bt_t, 4, n_exp),
                    ring_modes_rows,
                    az_e2l_re_pad,
                    az_e2l_im_pad,
                    ops.rad_e2l_val,
                    sh_slot,
                    sh_c,
                    l_rot,
                )
                b_wrot_bwd = (
                    kn_wrot_t.bind(w_bwd_r, w_col_rows, l_rot, l_out)
                    if ax != 0
                    else None
                )
                chunks.append(
                    {
                        "b_e2e": b_e2e,
                        "b_e2l": b_e2l,
                        "b_wrot_bwd": b_wrot_bwd,
                        "out_buf": l_out if l_out is not None else l_rot,
                        "act_t": act_t[t0:t1],
                        "nt_c": nt_c,
                        "nt_c_pad": nt_c_pad,
                        "n_bt_t_per_d": n_bt_t_per_d,
                    }
                )
            m2l_steps.append(
                {
                    "act_s": act_s,
                    "n_act_s": n_act_s,
                    "n_bt_s_per_d": n_bt_s_per_d,
                    "n_bt_s": n_bt_s,
                    "inv_h": inv_h_f,
                    "m_pad": m_pad,
                    "m_sub": m_sub,
                    "b_wrot_fwd": b_wrot_fwd,
                    "b_m2e": b_m2e,
                    "chunks": chunks,
                }
            )

    # 3. L2L levels (pre-bound per-d; skipped automatically when empty)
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

    ws = {
        "mp_d": mp_d,
        "mp_src": mp_src,
        "loc_d": loc_d,
        "m2m_levels": m2m_levels,
        "m2l_steps": m2l_steps,
        "l2l_levels": l2l_levels,
    }
    self._fmm3d_far_ws_cache[key] = ws
    return ws


def _evaluate_c_impl(
    self: Any,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    nd: int,
    order: int,
    pg: int,
    list3_p2p_threshold: int | None,
    list4_p2p_threshold: int | None,
    skip_list1: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
    """Execute all stages via verified Loopty AOT / Native-C kernels."""
    aot_lib = _get_classical_aot_lib()
    tree = self.tree
    has_chg = 1 if q_soa is not None else 0
    has_dip = 1 if d_soa is not None else 0

    if self.dim == 2:
        l3_th = (
            int(list3_p2p_threshold)
            if list3_p2p_threshold is not None
            else max(8, order // 2)
        )
        l4_th = (
            int(list4_p2p_threshold)
            if list4_p2p_threshold is not None
            else max(8, order // 2)
        )
        sx, sy = tree.src_soa[0], tree.src_soa[1]
        tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
        t_arr = np.zeros(7, dtype=np.float64)

        if self.kernel == "helmholtz":
            qr = (
                None
                if q_soa is None
                else np.ascontiguousarray(np.real(q_soa), dtype=np.float64)
            )
            qi = (
                None
                if q_soa is None
                else np.ascontiguousarray(np.imag(q_soa), dtype=np.float64)
            )
            dr = (
                None
                if d_soa is None
                else np.ascontiguousarray(np.real(d_soa), dtype=np.float64)
            )
            di = (
                None
                if d_soa is None
                else np.ascontiguousarray(np.imag(d_soa), dtype=np.float64)
            )
            pot_r = np.zeros((nd, tree.n_tgt), dtype=np.float64)
            pot_i = np.zeros((nd, tree.n_tgt), dtype=np.float64)
            grad_r = (
                np.zeros((nd, 2, tree.n_tgt), dtype=np.float64)
                if pg >= 2
                else None
            )
            grad_i = (
                np.zeros((nd, 2, tree.n_tgt), dtype=np.float64)
                if pg >= 2
                else None
            )
            hess_r = (
                np.zeros((nd, 3, tree.n_tgt), dtype=np.float64)
                if pg == 3
                else None
            )
            hess_i = (
                np.zeros((nd, 3, tree.n_tgt), dtype=np.float64)
                if pg == 3
                else None
            )

            near_s = 0.0
            if not skip_list1:
                tn0 = time.perf_counter()
                aot_lib.classical_ext_list1_2d_helm(
                    nd, has_chg, has_dip, pg,
                    float(self.helmholtz_k.real), float(self.helmholtz_k.imag),
                    float(self.scale.real), float(self.scale.imag),
                    tree.n_leaves, tree.n_src, tree.n_tgt,
                    _i32(tree.leaf_boxes), _i32(tree.src_start), _i32(tree.src_end),
                    _i32(tree.tgt_start), _i32(tree.tgt_end),
                    _i32(tree.list1_offsets), _i32(tree.list1_boxes),
                    _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                    _f64(qr), _f64(qi), _f64(dr), _f64(di),
                    _f64(pot_r), _f64(pot_i),
                    _f64(grad_r), _f64(grad_i),
                    _f64(hess_r), _f64(hess_i),
                )
                near_s = time.perf_counter() - tn0

            rc = aot_lib.classical_ext_bessel2d_far_eval(
                1, order, nd, has_chg, has_dip, pg,
                float(self.helmholtz_k.real), float(self.helmholtz_k.imag),
                float(self.scale.real), float(self.scale.imag),
                tree.root_extent, tree.n_boxes, tree.n_leaves,
                tree.max_depth, tree.n_src, tree.n_tgt, l3_th, l4_th,
                _i32(tree.level), _i32(tree.children), _i32(tree.is_leaf),
                _i32(tree.coords_int), _f64(tree.centers),
                _i32(tree.level_box_starts), _i32(tree.leaf_boxes),
                _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list2_offsets), _i32(tree.list2_boxes),
                _i32(tree.list3_offsets), _i32(tree.list3_boxes),
                _i32(tree.list4_offsets), _i32(tree.list4_boxes),
                _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                _f64(qr), _f64(qi), _f64(dr), _f64(di),
                _f64(pot_r), _f64(pot_i),
                _f64(grad_r), _f64(grad_i),
                _f64(hess_r), _f64(hess_i),
                t_arr,
            )
            if rc != 0:
                raise MemoryError("2D Helmholtz AOT far-field allocation failed")
            pot_out = pot_r + 1j * pot_i
            grad_out = None if pg == 1 else (grad_r + 1j * grad_i)  # type: ignore[operator]
            hess_out = None if pg < 3 else (hess_r + 1j * hess_i)  # type: ignore[operator]
            return (
                pot_out,
                grad_out,
                hess_out,
                (*[float(v) for v in t_arr], near_s),
            )

        # 2D Laplace or Yukawa (real)
        pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        grad = (
            np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
        )
        hess = (
            np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg == 3 else None
        )
        sc = float(self.scale.real)
        near_s = 0.0
        if self.kernel == "laplace":
            if not skip_list1:
                tn0 = time.perf_counter()
                _run_list1_2d_lap_loopty(
                    tree, q_soa, d_soa,
                    scale=sc, pg=pg, pot=pot, grad=grad, hess=hess,
                )
                near_s = time.perf_counter() - tn0
            far_t = _eval_lap2d_far_loopty(
                tree, q_soa, d_soa,
                order=order, scale=sc, pg=pg, pot=pot, grad=grad, hess=hess,
            )
            return pot, grad, hess, (*far_t, near_s)

        # 2D Yukawa (special-function K0/K1 + scaled I/K Miller recurrence via AOT)
        if not skip_list1:
            tn0 = time.perf_counter()
            aot_lib.classical_ext_list1_2d_yukawa(
                1, nd, has_chg, has_dip, pg, self.kappa, sc,
                tree.n_leaves, tree.n_src, tree.n_tgt,
                _i32(tree.leaf_boxes), _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list1_offsets), _i32(tree.list1_boxes),
                _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                _f64(q_soa), _f64(d_soa),
                _f64(pot), _f64(grad), _f64(hess),
            )
            near_s = time.perf_counter() - tn0
        rc = aot_lib.classical_ext_bessel2d_far_eval(
            0, order, nd, has_chg, has_dip, pg,
            self.kappa, 0.0, sc, 0.0,
            tree.root_extent, tree.n_boxes, tree.n_leaves,
            tree.max_depth, tree.n_src, tree.n_tgt, l3_th, l4_th,
            _i32(tree.level), _i32(tree.children), _i32(tree.is_leaf),
            _i32(tree.coords_int), _f64(tree.centers),
            _i32(tree.level_box_starts), _i32(tree.leaf_boxes),
            _i32(tree.src_start), _i32(tree.src_end),
            _i32(tree.tgt_start), _i32(tree.tgt_end),
            _i32(tree.list2_offsets), _i32(tree.list2_boxes),
            _i32(tree.list3_offsets), _i32(tree.list3_boxes),
            _i32(tree.list4_offsets), _i32(tree.list4_boxes),
            _f64(sx), _f64(sy), _f64(tx), _f64(ty),
            _f64(q_soa), _EMPTY_F64, _f64(d_soa), _EMPTY_F64,
            _f64(pot), _EMPTY_F64, _f64(grad), _EMPTY_F64,
            _f64(hess), _EMPTY_F64, t_arr,
        )
        if rc != 0:
            raise MemoryError("2D Yukawa AOT far-field allocation failed")
        return pot, grad, hess, (*[float(v) for v in t_arr], near_s)

    # 3D Kernels
    n_sh = (order + 1) ** 2
    l3_th = (
        int(list3_p2p_threshold)
        if list3_p2p_threshold is not None
        else max(16, n_sh // 4)
    )
    l4_th = (
        int(list4_p2p_threshold)
        if list4_p2p_threshold is not None
        else max(16, n_sh // 4)
    )
    sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
    tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]
    sc = float(self.scale.real)
    a_nm, b_nm, sec_c, sub_c = _schmidt_recurrence_tables(order)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(order)
    assert self._cone_plans_3d is not None

    if self.kernel == "helmholtz":
        kr, ki = float(self.helmholtz_k.real), float(self.helmholtz_k.imag)
        qr = (
            None
            if q_soa is None
            else np.ascontiguousarray(np.real(q_soa), dtype=np.float64)
        )
        qi = (
            None
            if q_soa is None
            else np.ascontiguousarray(np.imag(q_soa), dtype=np.float64)
        )
        dr = (
            None
            if d_soa is None
            else np.ascontiguousarray(np.real(d_soa), dtype=np.float64)
        )
        di = (
            None
            if d_soa is None
            else np.ascontiguousarray(np.imag(d_soa), dtype=np.float64)
        )
        pot_r = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        pot_i = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        grad_r = (
            np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
        )
        grad_i = (
            np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
        )
        hess_r = (
            np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None
        )
        hess_i = (
            np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None
        )

        near_s = 0.0
        l1_plan = _get_list1_tile_plan(tree)
        if l1_plan.is_all_to_all:
            if not skip_list1:
                tn0 = time.perf_counter()
                (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tree.tgt_soa, 3)
                den_r = np.zeros((nd, 4, tree.n_src), dtype=np.float64)
                den_i = np.zeros((nd, 4, tree.n_src), dtype=np.float64)
                if qr is not None and qi is not None:
                    den_r[:, 0, :] = qr
                    den_i[:, 0, :] = qi
                if dr is not None and di is not None:
                    den_r[:, 1:4, :] = dr
                    den_i[:, 1:4, :] = di
                out_r = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                out_i = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                aot_lib.classical_direct_3d_helm_all_pg3_f64(
                    tx_t, ty_t, tz_t,
                    np.ascontiguousarray(sx, dtype=np.float64),
                    np.ascontiguousarray(sy, dtype=np.float64),
                    np.ascontiguousarray(sz, dtype=np.float64),
                    den_r, den_i, kr, ki, sc, out_r, out_i,
                )
                fr = out_r.reshape(nd, 10, n_tt * _P2P_W)[:, :, : tree.n_tgt]
                fi = out_i.reshape(nd, 10, n_tt * _P2P_W)[:, :, : tree.n_tgt]
                pot_r[:] = fr[:, 0, :]
                pot_i[:] = fi[:, 0, :]
                if grad_r is not None and grad_i is not None:
                    grad_r[:] = fr[:, 1:4, :]
                    grad_i[:] = fi[:, 1:4, :]
                if hess_r is not None and hess_i is not None:
                    hess_r[:] = fr[:, 4:10, :]
                    hess_i[:] = fi[:, 4:10, :]
                near_s = time.perf_counter() - tn0
            pot_out = pot_r + 1j * pot_i
            grad_out = None if pg == 1 else (grad_r + 1j * grad_i)  # type: ignore[operator]
            hess_out = None if pg < 3 else (hess_r + 1j * hess_i)  # type: ignore[operator]
            return (
                pot_out,
                grad_out,
                hess_out,
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, near_s),
            )
        if not skip_list1:
            tn0 = time.perf_counter()
            _run_list1_3d_helm_loopty(
                tree, qr, qi, dr, di,
                kr=kr, ki=ki, scale=sc, pg=pg,
                pot_r=pot_r, pot_i=pot_i,
                grad_r=grad_r, grad_i=grad_i,
                hess_r=hess_r, hess_i=hess_i,
            )
            near_s = time.perf_counter() - tn0

        coeff_bytes = 4 * tree.n_boxes * nd * n_sh * 8
        if coeff_bytes > self.config.max_memory_bytes:
            raise MemoryError(
                f"3D Helmholtz expansion buffers ({coeff_bytes} B) exceed "
                f"max_memory_bytes={self.config.max_memory_bytes}"
            )
        mp_re = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
        mp_im = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
        loc_re = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
        loc_im = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)

        tp0 = time.perf_counter()
        aot_lib.classical_ext_fmm3d_helm_p2m(
            order, nd, has_chg, has_dip, kr, ki, tree.root_extent,
            tree.n_leaves, tree.n_src,
            _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
            _i32(tree.src_start), _i32(tree.src_end),
            _f64(sx), _f64(sy), _f64(sz),
            _f64(qr), _f64(qi), _f64(dr), _f64(di),
            _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
            _i32(ox), _i32(cx_d), _f64(vx),
            _i32(oy), _i32(cy_d), _f64(vy),
            _i32(oz), _i32(cz_d), _f64(vz),
            mp_re, mp_im,
        )
        p2m_s = time.perf_counter() - tp0

        # 3D Helmholtz M2M via verified Loopty LIR-AOT Walsh-Hadamard kernel
        tm0 = time.perf_counter()
        sgn_tbl, wh_m2m, wh_l2l, par_mask = _helm3d_wh_tables(order)
        for lv in range(tree.max_depth - 1, 1, -1):
            b0, b1 = (
                int(tree.level_box_starts[lv]),
                int(tree.level_box_starts[lv + 1]),
            )
            if b1 <= b0:
                continue
            act_p = [
                bi
                for bi in range(b0, b1)
                if not tree.is_leaf[bi] and tree.src_end[bi] > tree.src_start[bi]
            ]
            if not act_p:
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            kh_c = self.helmholtz_k * h_c
            t_re, t_im = _build_octant_m2m_helm3d_cached(
                order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            n_ap = len(act_p)
            ch_r = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
            ch_i = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
            for idx_p, bi in enumerate(act_p):
                for q_o in range(8):
                    ci = int(tree.children[bi, q_o])
                    if ci >= 0 and tree.src_end[ci] > tree.src_start[ci]:
                        ch_r[idx_p, q_o] = mp_re[ci]
                        ch_i[idx_p, q_o] = mp_im[ci]
            out_pr = np.zeros((n_ap, nd, n_sh), dtype=np.float64)
            out_pi = np.zeros((n_ap, nd, n_sh), dtype=np.float64)
            aot_lib.classical_fmm3d_helm_m2m_f64(
                ch_r, ch_i, sgn_tbl, wh_m2m, par_mask,
                _f64(t_re), _f64(t_im), out_pr, out_pi,
            )
            act_p_arr = np.asarray(act_p, dtype=np.intp)
            mp_re[act_p_arr] += out_pr
            mp_im[act_p_arr] += out_pi
        m2m_s = time.perf_counter() - tm0

        tml0 = time.perf_counter()
        for plan in self._cone_plans_3d:
            h_lv = tree.root_extent / float(1 << plan.level)
            inv_h = 1.0 / h_lv
            kh_lv = self.helmholtz_k * h_lv
            ops_h = _build_m2l_3d_helm_ops_cached(
                order,
                float(f"{kh_lv.real:.12g}"),
                float(f"{kh_lv.imag:.12g}"),
                self.tol,
            )
            for ax in range(3):
                entry = plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                w_fwd = (
                    None
                    if ax == 0
                    else (ops_h.w_z2y if ax == 1 else ops_h.w_z2x)
                )
                w_bwd = (
                    None
                    if ax == 0
                    else (ops_h.w_y2z if ax == 1 else ops_h.w_x2z)
                )
                rc = aot_lib.classical_ext_fmm3d_helm_m2l_axis_pair(
                    ax, order, nd, inv_h,
                    ops_h.n_ch, ops_h.n_ch_even, ops_h.n_ch_odd, ops_h.n_lam,
                    ops_h.k_rad_even, ops_h.k_rad_odd, ops_h.mode_counts[ax],
                    int(act_s.size), int(act_t.size),
                    _i32(act_s), _i32(act_t),
                    _i32(ps), _i32(psi), _i32(pci),
                    _i32(ns_a), _i32(nsi), _i32(nci),
                    _f64(w_fwd), _f64(w_bwd), _i32(ops_h.deg_meta),
                    _f64(ops_h.rad_even_re), _f64(ops_h.rad_even_im), _i32(ops_h.rad_even_col),
                    _f64(ops_h.rad_odd_re), _f64(ops_h.rad_odd_im), _i32(ops_h.rad_odd_col),
                    _f64(ops_h.rad_e2l_re), _f64(ops_h.rad_e2l_im),
                    _i32(ops_h.sh_to_ch), _f64(ops_h.sh_z_par),
                    _i32(ops_h.ring_starts[ax]),
                    _f64(ops_h.az_even[ax]), _f64(ops_h.az_odd[ax]),
                    _f64(ops_h.az_w_re[ax]), _f64(ops_h.az_w_im[ax]),
                    _f64(ops_h.shift_pos_re[2 * ax]), _f64(ops_h.shift_pos_im[2 * ax]),
                    _f64(ops_h.shift_neg_re[2 * ax]), _f64(ops_h.shift_neg_im[2 * ax]),
                    _f64(ops_h.shift_pos_re[2 * ax + 1]), _f64(ops_h.shift_pos_im[2 * ax + 1]),
                    _f64(ops_h.shift_neg_re[2 * ax + 1]), _f64(ops_h.shift_neg_im[2 * ax + 1]),
                    mp_re, mp_im, loc_re, loc_im,
                )
                if rc != 0:
                    raise MemoryError(
                        "3D Helmholtz plane-wave M2L allocation failed"
                    )
        m2l_s = time.perf_counter() - tml0

        tl3_0 = time.perf_counter()
        if tree.list3_boxes.size > 0:
            aot_lib.classical_ext_fmm3d_helm_list3_m2p(
                order, nd, has_chg, has_dip, pg, kr, ki, sc, tree.root_extent,
                tree.n_leaves, tree.n_src, tree.n_tgt, l3_th,
                _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
                _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list3_offsets), _i32(tree.list3_boxes),
                _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
                _f64(qr), _f64(qi), _f64(dr), _f64(di), mp_re, mp_im,
                _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                _i32(ox), _i32(cx_d), _f64(vx),
                _i32(oy), _i32(cy_d), _f64(vy),
                _i32(oz), _i32(cz_d), _f64(vz),
                pot_r, pot_i, _f64(grad_r), _f64(grad_i), _f64(hess_r), _f64(hess_i),
            )
        list3_s = time.perf_counter() - tl3_0

        tl4_0 = time.perf_counter()
        if tree.list4_boxes.size > 0:
            aot_lib.classical_ext_fmm3d_helm_list4_p2l(
                order, nd, has_chg, has_dip, pg, kr, ki, sc, tree.root_extent,
                tree.n_boxes, tree.n_src, tree.n_tgt, l4_th,
                _i32(tree.level), _i32(tree.is_leaf), _f64(tree.centers),
                _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list4_offsets), _i32(tree.list4_boxes),
                _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
                _f64(qr), _f64(qi), _f64(dr), _f64(di),
                _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                _i32(ox), _i32(cx_d), _f64(vx),
                _i32(oy), _i32(cy_d), _f64(vy),
                _i32(oz), _i32(cz_d), _f64(vz),
                loc_re, loc_im,
                pot_r, pot_i, _f64(grad_r), _f64(grad_i), _f64(hess_r), _f64(hess_i),
            )
        list4_s = time.perf_counter() - tl4_0

        # 3D Helmholtz L2L via verified Loopty LIR-AOT Walsh-Hadamard kernel
        tl2l_0 = time.perf_counter()
        for lv in range(2, tree.max_depth):
            b0, b1 = (
                int(tree.level_box_starts[lv]),
                int(tree.level_box_starts[lv + 1]),
            )
            if b1 <= b0:
                continue
            act_p = [
                bi
                for bi in range(b0, b1)
                if not tree.is_leaf[bi] and tree.tgt_end[bi] > tree.tgt_start[bi]
            ]
            if not act_p:
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            kh_c = self.helmholtz_k * h_c
            t_re, t_im = _build_octant_m2m_helm3d_cached(
                order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            n_ap = len(act_p)
            act_p_arr = np.asarray(act_p, dtype=np.intp)
            par_r = np.ascontiguousarray(loc_re[act_p_arr])
            par_i = np.ascontiguousarray(loc_im[act_p_arr])
            ch_r = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
            ch_i = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
            aot_lib.classical_fmm3d_helm_l2l_f64(
                par_r, par_i, sgn_tbl, wh_l2l, par_mask,
                _f64(t_re), _f64(t_im), ch_r, ch_i,
            )
            for idx_p, bi in enumerate(act_p):
                for q_o in range(8):
                    ci = int(tree.children[bi, q_o])
                    if ci >= 0 and tree.tgt_end[ci] > tree.tgt_start[ci]:
                        loc_re[ci] += ch_r[idx_p, q_o]
                        loc_im[ci] += ch_i[idx_p, q_o]
        l2l_s = time.perf_counter() - tl2l_0

        tl2p_0 = time.perf_counter()
        aot_lib.classical_ext_fmm3d_helm_l2p(
            order, nd, pg, kr, ki, sc, tree.root_extent,
            tree.n_leaves, tree.n_tgt,
            _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
            _i32(tree.tgt_start), _i32(tree.tgt_end),
            _f64(tx), _f64(ty), _f64(tz),
            loc_re, loc_im,
            _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
            _i32(ox), _i32(cx_d), _f64(vx),
            _i32(oy), _i32(cy_d), _f64(vy),
            _i32(oz), _i32(cz_d), _f64(vz),
            pot_r, pot_i, _f64(grad_r), _f64(grad_i), _f64(hess_r), _f64(hess_i),
        )
        l2p_s = time.perf_counter() - tl2p_0
        pot_out = pot_r + 1j * pot_i
        grad_out = None if pg == 1 else (grad_r + 1j * grad_i)  # type: ignore[operator]
        hess_out = None if pg < 3 else (hess_r + 1j * hess_i)  # type: ignore[operator]
        return (
            pot_out,
            grad_out,
            hess_out,
            (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
        )

    # 3D Laplace & 3D Yukawa (Loopty List-1 P2P + adaptive_native_fmm far-field)
    is_yuk = 1 if self.kappa > 0.0 else 0
    pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
    grad = np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
    hess = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None

    near_s = 0.0
    if not skip_list1:
        tn0 = time.perf_counter()
        _run_list1_3d_real_loopty(
            tree, q_soa, d_soa,
            is_yukawa=bool(is_yuk), kappa=self.kappa, scale=sc, pg=pg,
            pot=pot, grad=grad, hess=hess,
        )
        near_s = time.perf_counter() - tn0

    coeff_bytes = 2 * tree.n_boxes * nd * n_sh * 8
    if coeff_bytes > self.config.max_memory_bytes:
        raise MemoryError(
            f"3D expansion buffers ({coeff_bytes} B) exceed "
            f"max_memory_bytes={self.config.max_memory_bytes}"
        )
    mp = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
    loc = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
    ws = self._get_fmm3d_far_workspace(order, nd)

    tp0 = time.perf_counter()
    aot_lib.classical_ext_fmm3d_p2m_real(
        order, nd, has_chg, has_dip, self.kappa, tree.root_extent,
        tree.n_leaves, tree.n_src,
        _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
        _i32(tree.src_start), _i32(tree.src_end),
        _f64(sx), _f64(sy), _f64(sz),
        _f64(q_soa), _f64(d_soa),
        _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
        _i32(ox), _i32(cx_d), _f64(vx),
        _i32(oy), _i32(cy_d), _f64(vy),
        _i32(oz), _i32(cz_d), _f64(vz),
        mp,
    )
    p2m_s = time.perf_counter() - tp0

    tm0 = time.perf_counter()
    if ws["m2m_levels"]:
        mp_d = ws["mp_d"]
        mp_src = ws["mp_src"]
        for d in range(nd):
            mp_d[:] = mp[:, d, :]
            for b_m2m in ws["m2m_levels"]:
                mp_src[:] = mp_d
                b_m2m()
            mp[:, d, :] = mp_d
    m2m_s = time.perf_counter() - tm0

    tml0 = time.perf_counter()
    for step in ws["m2l_steps"]:
        n_bt_s_per_d = step["n_bt_s_per_d"]
        n_bt_s = step["n_bt_s"]
        m_pad = step["m_pad"]
        if m_pad is not None:
            m_pad[: step["n_act_s"]] = mp[step["act_s"]]
            m_src_blk = m_pad
        else:
            m_src_blk = mp[step["act_s"]]
        step["m_sub"][:] = (
            m_src_blk.reshape(n_bt_s_per_d, 4, nd, n_sh)
            .transpose(2, 0, 3, 1)
            .reshape(n_bt_s, n_sh, 4)
        )
        if step["b_wrot_fwd"] is not None:
            step["b_wrot_fwd"]()
        step["b_m2e"]()
        inv_h_f = step["inv_h"]
        for ch_step in step["chunks"]:
            ch_step["b_e2e"]()
            ch_step["b_e2l"]()
            if ch_step["b_wrot_bwd"] is not None:
                ch_step["b_wrot_bwd"]()
            out_unpacked = (
                ch_step["out_buf"]
                .reshape(nd, ch_step["n_bt_t_per_d"], n_sh, 4)
                .transpose(1, 3, 0, 2)
                .reshape(ch_step["nt_c_pad"], nd, n_sh)[: ch_step["nt_c"]]
            )
            loc[ch_step["act_t"]] += inv_h_f * out_unpacked
    m2l_s = time.perf_counter() - tml0

    tl3_0 = time.perf_counter()
    if tree.list3_boxes.size > 0:
        aot_lib.classical_ext_fmm3d_list3_m2p_real(
            order, nd, has_chg, has_dip, pg, self.kappa, sc, tree.root_extent,
            tree.n_leaves, tree.n_src, tree.n_tgt, l3_th,
            _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
            _i32(tree.src_start), _i32(tree.src_end),
            _i32(tree.tgt_start), _i32(tree.tgt_end),
            _i32(tree.list3_offsets), _i32(tree.list3_boxes),
            _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
            _f64(q_soa), _f64(d_soa), mp,
            _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
            _i32(ox), _i32(cx_d), _f64(vx),
            _i32(oy), _i32(cy_d), _f64(vy),
            _i32(oz), _i32(cz_d), _f64(vz),
            pot, _f64(grad), _f64(hess),
        )
    list3_s = time.perf_counter() - tl3_0

    tl4_0 = time.perf_counter()
    if tree.list4_boxes.size > 0:
        aot_lib.classical_ext_fmm3d_list4_p2l_real(
            order, nd, has_chg, has_dip, pg, self.kappa, sc, tree.root_extent,
            tree.n_boxes, tree.n_src, tree.n_tgt, l4_th,
            _i32(tree.level), _i32(tree.is_leaf), _f64(tree.centers),
            _i32(tree.src_start), _i32(tree.src_end),
            _i32(tree.tgt_start), _i32(tree.tgt_end),
            _i32(tree.list4_offsets), _i32(tree.list4_boxes),
            _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
            _f64(q_soa), _f64(d_soa),
            _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
            _i32(ox), _i32(cx_d), _f64(vx),
            _i32(oy), _i32(cy_d), _f64(vy),
            _i32(oz), _i32(cz_d), _f64(vz),
            loc, pot, _f64(grad), _f64(hess),
        )
    list4_s = time.perf_counter() - tl4_0

    tl2l_0 = time.perf_counter()
    if ws["l2l_levels"]:
        loc_d = ws["loc_d"]
        for d in range(nd):
            loc_d[:] = loc[:, d, :]
            for valid_c, has_tgt, ch_out, b_l2l in ws["l2l_levels"]:
                b_l2l()
                loc_d[valid_c] += ch_out[has_tgt]
            loc[:, d, :] = loc_d
    l2l_s = time.perf_counter() - tl2l_0

    tl2p_0 = time.perf_counter()
    aot_lib.classical_ext_fmm3d_l2p_real(
        order, nd, pg, self.kappa, sc, tree.root_extent,
        tree.n_leaves, tree.n_tgt,
        _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
        _i32(tree.tgt_start), _i32(tree.tgt_end),
        _f64(tx), _f64(ty), _f64(tz), loc,
        _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
        _i32(ox), _i32(cx_d), _f64(vx),
        _i32(oy), _i32(cy_d), _f64(vy),
        _i32(oz), _i32(cz_d), _f64(vz),
        pot, _f64(grad), _f64(hess),
    )
    l2p_s = time.perf_counter() - tl2p_0
    return (
        pot,
        grad,
        hess,
        (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
    )
