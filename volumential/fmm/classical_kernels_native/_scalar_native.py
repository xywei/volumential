# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pure Loopty AOT / Native-C workspace builders and evaluators for AdaptiveClassicalFMM."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from volumential.fmm._classical_kernels._lir_special import (
    BESSEL_K_TABLE,
    HANKEL_S2_TABLE,
    HANKEL_WS_TABLE,
)
from volumential.fmm.adaptive_native_fmm import (
    AdaptiveTree,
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
    _build_tile_plan_from_pairs,
    _f64,
    _f64_1d,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _get_list1_tile_plan,
    _helm3d_wh_tables,
    _i64,
    _run_direct_cplx_tile,
    _run_list1_2d_lap_loopty,
    _run_list1_3d_helm_loopty,
    _run_list1_3d_real_loopty,
)


def _split_csr_pairs(
    boxes: np.ndarray, box_offs: np.ndarray, box_src: np.ndarray, *, is_small: Any = None
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Compact and optionally partition box-indexed CSR pairs into ``(small, large)`` CSR tuples."""
    s_tb, s_of, s_sr, l_tb, l_of, l_sr = [], [0], [], [], [0], []
    for b_raw in boxes:
        bi = int(b_raw)
        sb_s, sb_l = [], []
        for ki in range(int(box_offs[bi]), int(box_offs[bi + 1])):
            sb = int(box_src[ki])
            (sb_s if (is_small is not None and is_small(bi, sb)) else sb_l).append(sb)
        if sb_s:
            s_tb.append(bi)
            s_sr.extend(sb_s)
            s_of.append(len(s_sr))
        if sb_l:
            l_tb.append(bi)
            l_sr.extend(sb_l)
            l_of.append(len(l_sr))
    return (
        (np.asarray(s_tb, dtype=np.int64), np.asarray(s_of, dtype=np.int64), np.asarray(s_sr, dtype=np.int64)),
        (np.asarray(l_tb, dtype=np.int64), np.asarray(l_of, dtype=np.int64), np.asarray(l_sr, dtype=np.int64)),
    )


def _pack_wigner_rows(deg_meta: np.ndarray, *w_mats: np.ndarray) -> tuple[Any, list[Any]]:
    """Pack block-diagonal Wigner rotation matrices into exact ragged ``Rows``."""
    from loopty import Rows

    n_sh = int(deg_meta.shape[0])
    w_offs = np.zeros(n_sh + 1, dtype=np.int64)
    np.cumsum(deg_meta[:, 1], out=w_offs[1:])
    cols = np.ascontiguousarray(np.concatenate([np.arange(int(deg_meta[r, 0]), int(deg_meta[r, 0]) + int(deg_meta[r, 1]), dtype=np.int32) for r in range(n_sh)]), dtype=np.int32)
    return Rows(cols, offsets=w_offs), [Rows(np.ascontiguousarray(np.concatenate([wm[r, : int(deg_meta[r, 1])] for r in range(n_sh)]), dtype=np.float64), offsets=w_offs) for wm in w_mats]


def _get_fmm3d_far_workspace_impl(self: Any, order: int, nd: int) -> dict[str, Any]:
    """Build or return cached batched multi-``nd`` 3D real FMM far-field workspace."""
    key = (int(order), int(nd))
    if key in self._fmm3d_far_ws_cache:
        return self._fmm3d_far_ws_cache[key]
    from loopty import Rows

    from volumential.fmm.adaptive_native_fmm import _get_adaptive_kernels_mod

    af_k, tree, n_sh, is_yuk = _get_adaptive_kernels_mod(), self.tree, (order + 1) ** 2, self.kappa > 0.0
    pars_i32 = np.ascontiguousarray(_schmidt_mode_parities(order), dtype=np.int32)
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    mp_d, mp_src, loc_d = np.zeros((tree.n_boxes, n_sh)), np.zeros((tree.n_boxes, n_sh)), np.zeros((tree.n_boxes, n_sh))

    def _level_shifts(lv_range: range, *, is_l2l: bool) -> list[Any]:
        out, (starts, ends) = [], ((tree.tgt_start, tree.tgt_end) if is_l2l else (tree.src_start, tree.src_end))
        for lv in lv_range:
            cands = np.arange(int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1]), dtype=np.int32)
            par_b = np.ascontiguousarray(cands[(tree.is_leaf[cands] == 0) & (ends[cands] > starts[cands])], dtype=np.int32)
            if par_b.size == 0:
                continue
            ch = tree.children[par_b]
            ch_safe = np.where(ch >= 0, ch, 0).astype(np.int32, copy=False)
            has_c = (ch >= 0) & (ends[ch_safe] > starts[ch_safe])
            if not np.any(has_c):
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            t_mat = _f64(_build_octant_m2m_matrix_cached(order, float(f"{self.kappa * h_c:.12g}") if is_yuk else 0.0))
            kn = af_k.native_c_adaptive_fmm_kernel("fmm3d_l2l_level" if is_l2l else "fmm3d_m2m_level", "<f8", parallel=par_b.size >= 32)
            if is_l2l:
                ch_out = np.empty((par_b.size, 8, n_sh))
                out.append((ch_safe[has_c], has_c, ch_out, kn.bind(par_b, wh8, xor8, pars_i32, t_mat, loc_d, ch_out)))
            else:
                out.append(kn.bind(par_b, np.ascontiguousarray(ch_safe), np.ascontiguousarray(has_c.astype(np.float64)), wh8, xor8, pars_i32, t_mat, mp_src, mp_d))
        return out

    m2m_levels, l2l_levels, m2l_steps = _level_shifts(range(tree.max_depth - 1, 1, -1), is_l2l=False), _level_shifts(range(2, tree.max_depth), is_l2l=True), []
    assert self._cone_plans_3d is not None
    for cone_plan in self._cone_plans_3d:
        h_lv = tree.root_extent / float(1 << cone_plan.level)
        ops = _build_m2l_3d_ops_cached(order, float(f"{self.kappa * h_lv:.12g}") if is_yuk else 0.0, self.tol)
        ncr, nci = int(ops.n_ch_re), int(ops.n_ch) - int(ops.n_ch_re)
        rad_args = (_f64(ops.rad_even_val[:ncr].transpose(1, 0, 2)), np.ascontiguousarray(ops.rad_even_col[:ncr], dtype=np.int32), _f64(ops.rad_odd_val[:ncr].transpose(1, 0, 2)), np.ascontiguousarray(ops.rad_odd_col[:ncr], dtype=np.int32), _f64(ops.rad_even_val[ncr:].transpose(1, 0, 2)), np.ascontiguousarray(ops.rad_even_col[ncr:], dtype=np.int32), _f64(ops.rad_odd_val[ncr:].transpose(1, 0, 2)), np.ascontiguousarray(ops.rad_odd_col[ncr:], dtype=np.int32))
        is_im_sh = ops.ch_is_imag[ops.sh_to_ch] >= 0.5
        sh_slot = np.ascontiguousarray(is_im_sh.astype(np.int32) * 2 + (ops.sh_z_par <= 0.0).astype(np.int32), dtype=np.int32)
        sh_c = np.ascontiguousarray(np.where(is_im_sh, ops.sh_to_ch - ncr, ops.sh_to_ch), dtype=np.int32)
        w_col, w_vals = _pack_wigner_rows(ops.deg_meta, ops.w_z2y, ops.w_z2x, ops.w_y2z, ops.w_x2z)
        w_fwd_t, w_bwd_t = (None, w_vals[0], w_vals[1]), (None, w_vals[2], w_vals[3])

        for ax in range(3):
            entry = cone_plan.axes[ax]
            if entry is None:
                continue
            act_s, act_t, ps, psi, pci, ns_a, nsi, nci_a = entry
            n_act_s, n_act_t = int(act_s.size), int(act_t.size)
            if n_act_s == 0 or n_act_t == 0:
                continue
            n_act_s_pad = ((n_act_s + 3) // 4) * 4
            n_bt_s_per_d, n_exp = n_act_s_pad // 4, int(ops.mode_counts[ax])
            n_bt_s = nd * n_bt_s_per_d
            ring_modes = Rows(np.arange(n_exp, dtype=np.int32), offsets=_i64(ops.ring_starts[ax]))
            az_re_p, az_im_p = np.zeros((n_exp, max(ncr, nci))), np.zeros((n_exp, max(ncr, nci)))
            az_re_p[:, :ncr], az_im_p[:, :nci] = ops.az_e2l[ax][:, :ncr], ops.az_e2l[ax][:, ncr:]
            m_pad = np.zeros((n_act_s_pad, nd, n_sh)) if n_act_s_pad != n_act_s else None
            m_sub, m_rot = np.empty((n_bt_s, n_sh, 4)), (np.empty((n_bt_s, n_sh, 4)) if ax != 0 else None)
            b_wf = _get_classical_native_kernel("fmm3d_real_wrot_nd", parallel=n_bt_s >= 8).bind(w_fwd_t[ax], w_col, m_sub, m_rot) if ax != 0 else None
            ep_r, ep_i, en_r, en_i = (np.empty((nd, n_act_s_pad, n_exp)) for _ in range(4))
            b_m2e = _get_classical_native_kernel("fmm3d_real_m2e_nd", parallel=n_bt_s >= 8).bind(m_rot if m_rot is not None else m_sub, *rad_args, ring_modes, ops.az_m2e_re[ax], ops.az_m2e_im[ax], ep_r.reshape(n_bt_s, 4, n_exp), ep_i.reshape(n_bt_s, 4, n_exp), en_r.reshape(n_bt_s, 4, n_exp), en_i.reshape(n_bt_s, 4, n_exp))
            chunks = []
            for t0 in range(0, n_act_t, min(n_act_t, 256)):
                t1 = min(t0 + 256, n_act_t)
                nt_c = t1 - t0
                nt_c_pad = ((nt_c + 3) // 4) * 4
                n_bt_t_per_d, n_bt_t = nt_c_pad // 4, nd * (nt_c_pad // 4)
                ps0, ps1, ns0, ns1 = int(ps[t0]), int(ps[t1]), int(ns_a[t0]), int(ns_a[t1])
                ps_loc, ns_loc = _i64(ps[t0 : t1 + 1] - ps0), _i64(ns_a[t0 : t1 + 1] - ns0)
                if nt_c_pad != nt_c:
                    ps_loc = np.concatenate([ps_loc, np.full(nt_c_pad - nt_c, ps_loc[-1], dtype=np.int64)])
                    ns_loc = np.concatenate([ns_loc, np.full(nt_c_pad - nt_c, ns_loc[-1], dtype=np.int64)])
                vp_r, vp_i, vn_r, vn_i = (np.empty((nd, nt_c_pad, n_exp)) for _ in range(4))
                l_rot, l_out = np.empty((n_bt_t, n_sh, 4)), (np.empty((n_bt_t, n_sh, 4)) if ax != 0 else None)
                b_e2e = _get_classical_native_kernel("fmm3d_real_e2e_nd", parallel=(nt_c_pad * nd) >= 32).bind(ep_r, ep_i, en_r, en_i, ops.shift_re[2 * ax], ops.shift_im[2 * ax], ops.shift_re[2 * ax + 1], ops.shift_im[2 * ax + 1], Rows(np.ascontiguousarray(psi[ps0:ps1], dtype=np.int32), offsets=ps_loc), Rows(np.ascontiguousarray(pci[ps0:ps1], dtype=np.int32), offsets=ps_loc), Rows(np.ascontiguousarray(nsi[ns0:ns1], dtype=np.int32), offsets=ns_loc), Rows(np.ascontiguousarray(nci_a[ns0:ns1], dtype=np.int32), offsets=ns_loc), vp_r, vp_i, vn_r, vn_i)
                b_e2l = _get_classical_native_kernel("fmm3d_real_e2l_nd", parallel=n_bt_t >= 8).bind(vp_r.reshape(n_bt_t, 4, n_exp), vp_i.reshape(n_bt_t, 4, n_exp), vn_r.reshape(n_bt_t, 4, n_exp), vn_i.reshape(n_bt_t, 4, n_exp), ring_modes, az_re_p, az_im_p, ops.rad_e2l_val, sh_slot, sh_c, l_rot)
                b_wb = _get_classical_native_kernel("fmm3d_real_wrot_nd", parallel=n_bt_t >= 8).bind(w_bwd_t[ax], w_col, l_rot, l_out) if ax != 0 else None
                chunks.append({"b_e2e": b_e2e, "b_e2l": b_e2l, "b_wrot_bwd": b_wb, "out_buf": l_out if l_out is not None else l_rot, "act_t": act_t[t0:t1], "nt_c": nt_c, "nt_c_pad": nt_c_pad, "n_bt_t_per_d": n_bt_t_per_d})
            m2l_steps.append({"act_s": act_s, "n_act_s": n_act_s, "n_bt_s_per_d": n_bt_s_per_d, "n_bt_s": n_bt_s, "inv_h": 1.0 / h_lv, "m_pad": m_pad, "m_sub": m_sub, "b_wrot_fwd": b_wf, "b_m2e": b_m2e, "chunks": chunks})

    ws = {"mp_d": mp_d, "mp_src": mp_src, "loc_d": loc_d, "m2m_levels": m2m_levels, "m2l_steps": m2l_steps, "l2l_levels": l2l_levels}
    self._fmm3d_far_ws_cache[key] = ws
    return ws


def _run_2d_box_pairs_p2p(
    aot_lib: Any, is_helm: bool, nd: int, has_chg: int, has_dip: int, pg: int,
    kr: float, ki: float, sc_r: float, sc_i: float, tree: AdaptiveTree,
    tb: np.ndarray, po: np.ndarray, ps: np.ndarray,
    qr: np.ndarray | None, qi: np.ndarray | None, dr: np.ndarray | None, di: np.ndarray | None,
    out_r: np.ndarray, out_i: np.ndarray,
) -> None:
    """Execute 2D Yukawa/Helmholtz box-pair P2P via unified Loopty LIR-AOT kernels."""
    if tb.size == 0 or ps.size == 0:
        return
    sx, sy, tx, ty = _f64(tree.src_soa[0]), _f64(tree.src_soa[1]), _f64(tree.tgt_soa[0]), _f64(tree.tgt_soa[1])
    t_s, t_e, s_s, s_e = _i64(tree.tgt_start), _i64(tree.tgt_end), _i64(tree.src_start), _i64(tree.src_end)
    if is_helm:
        aot_lib.classical_p2p_2d_helm_f64(0, nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i, int(tb.size), tree.n_src, tree.n_tgt, _i64(tb), t_s, t_e, s_s, s_e, _i64(po), _i64(ps), tx, ty, sx, sy, _f64_1d(qr), _f64_1d(qi), _f64_1d(dr), _f64_1d(di), HANKEL_S2_TABLE, HANKEL_WS_TABLE, out_r.ravel(), out_i.ravel())
    else:
        aot_lib.classical_p2p_2d_yuk_f64(0, nd, has_chg, has_dip, pg, kr, sc_r, int(tb.size), tree.n_src, tree.n_tgt, _i64(tb), t_s, t_e, s_s, s_e, _i64(po), _i64(ps), tx, ty, sx, sy, _f64_1d(qr), _f64_1d(dr), BESSEL_K_TABLE, out_r.ravel())


def _eval_bessel2d_far_loopty(
    aot_lib: Any, tree: AdaptiveTree, *, is_helm: bool, order: int, nd: int, has_chg: int, has_dip: int,
    pg: int, kr: float, ki: float, sc_r: float, sc_i: float, l3_th: int, l4_th: int,
    qr: np.ndarray | None, qi: np.ndarray | None, dr: np.ndarray | None, di: np.ndarray | None,
    out_r: np.ndarray, out_i: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Pure Loopty 7-stage 2D Yukawa/Helmholtz Graf far-field (zero raw C99!)."""
    from loopty import Rows

    p, n_m, is_h_i = int(order), 2 * int(order) + 1, 1 if is_helm else 0
    r_lvl = np.array([0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)])
    s_lvl = np.clip(math.hypot(kr, ki) * r_lvl, 1.0e-12, 1.0)
    sx, sy, tx, ty = _f64(tree.src_soa[0]), _f64(tree.src_soa[1]), _f64(tree.tgt_soa[0]), _f64(tree.tgt_soa[1])
    leaf_b, lvl_i64, cen_f = _i64(tree.leaf_boxes), _i64(tree.level), _f64(tree.centers.ravel())
    s_s, s_e, t_s, t_e = _i64(tree.src_start), _i64(tree.src_end), _i64(tree.tgt_start), _i64(tree.tgt_end)
    mp_r, mp_i, lc_r, lc_i = np.zeros((tree.n_boxes, nd, n_m)), np.zeros((tree.n_boxes, nd, n_m)), np.zeros((tree.n_boxes, nd, n_m)), np.zeros((tree.n_boxes, nd, n_m))
    b2_tbls = (BESSEL_K_TABLE, HANKEL_S2_TABLE, HANKEL_WS_TABLE)

    def _radial(radii: np.ndarray, scales: np.ndarray, *, singular: bool) -> np.ndarray:
        rr, ri = np.zeros(radii.size * n_m), np.zeros(radii.size * n_m)
        aot_lib.classical_bessel2d_radial_f64(is_h_i, 1 if singular else 0, 2 * p, int(radii.size), kr, ki, _f64(radii), _f64(scales), *b2_tbls, rr, ri)
        return (rr + 1j * ri).reshape(int(radii.size), n_m)

    t0 = time.perf_counter()
    if tree.n_leaves > 0:
        ws_n = max(1, tree.n_leaves) * (4 * p + 14)
        aot_lib.classical_bessel2d_p2m_f64(is_h_i, p, nd, has_chg, has_dip, kr, ki, tree.n_leaves, tree.n_src, leaf_b, lvl_i64, s_lvl, cen_f, s_s, s_e, sx, sy, _f64_1d(qr), _f64_1d(qi), _f64_1d(dr), _f64_1d(di), *b2_tbls, np.empty(ws_n), np.empty(ws_n), mp_r.ravel(), mp_i.ravel())
    t1 = time.perf_counter()

    ns_p, mv_kern = np.arange(-p, p + 1), _get_classical_native_kernel("fmm2d_bessel_matvec", parallel=True)
    an_p = np.abs(ns_p)

    def _run_shift_level(lv: int, *, is_l2l: bool) -> None:
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            return
        rp, sp, sc_l = float(r_lvl[lv]), float(s_lvl[lv]), float(s_lvl[lv + 1])
        rr = _radial(np.array([0.5 * math.sqrt(2.0) * rp]), np.array([sp]), singular=False)[0]
        diff = (ns_p[None, :] - ns_p[:, None]) if is_l2l else (ns_p[:, None] - ns_p[None, :])
        ad = np.abs(diff)
        sg = np.where((diff < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        a_r, a_c = (an_p[:, None], an_p[None, :]) if is_l2l else (an_p[None, :], an_p[:, None])
        scf = ((sc_l / sp) ** a_r) * (sp ** (a_r + ad - a_c)) * sg
        t_ch = [scf * rr[ad] * np.exp((1j if is_l2l else -1j) * diff * math.atan2(0.5 * rp if (ch & 2) else -0.5 * rp, 0.5 * rp if (ch & 1) else -0.5 * rp)) for ch in range(4)]
        starts, ends = (tree.tgt_start, tree.tgt_end) if is_l2l else (tree.src_start, tree.src_end)
        arr_r, arr_i = (lc_r, lc_i) if is_l2l else (mp_r, mp_i)
        for ch in range(4):
            pairs = [(bi, int(tree.children[bi, ch])) for bi in range(b0, b1) if not tree.is_leaf[bi] and ends[bi] > starts[bi] and tree.children[bi, ch] >= 0 and ends[int(tree.children[bi, ch])] > starts[int(tree.children[bi, ch])]]
            if not pairs:
                continue
            pa, ca = np.asarray([x[0] for x in pairs], dtype=np.intp), np.asarray([x[1] for x in pairs], dtype=np.intp)
            s_i, d_i = (pa, ca) if is_l2l else (ca, pa)
            n_e = int(s_i.size)
            ou_r, ou_i = np.zeros((n_e, nd, n_m)), np.zeros((n_e, nd, n_m))
            mv_kern(np.broadcast_to(_f64(np.real(t_ch[ch])), (n_e, n_m, n_m)).copy(), np.broadcast_to(_f64(np.imag(t_ch[ch])), (n_e, n_m, n_m)).copy(), _f64(arr_r[s_i]), _f64(arr_i[s_i]), ou_r, ou_i)
            arr_r[d_i] += ou_r
            arr_i[d_i] += ou_i

    for lv in range(tree.max_depth - 1, 1, -1):
        _run_shift_level(lv, is_l2l=False)
    t2 = time.perf_counter()

    dnl = ns_p[None, :] - ns_p[:, None]
    ad_l2 = np.abs(dnl)
    sg_l2, lsgn_1d = (np.where((dnl < 0) & ((ad_l2 & 1) == 1), -1.0, 1.0) if is_helm else 1.0), (np.ones(n_m) if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0))
    m2l_kern = _get_classical_native_kernel("fmm2d_bessel_m2l_ragged", parallel=True)
    for lv in range(2, tree.max_depth + 1):
        tb_l, of_l, sr_l, sl_l, keys_l, slot_map = [], [0], [], [], [], {}
        for bi in range(int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])):
            ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
            if le <= ls:
                continue
            tb_l.append(bi)
            bix, biy = int(tree.coords_int[bi, 0]), int(tree.coords_int[bi, 1])
            for ki_i in range(ls, le):
                sb = int(tree.list2_boxes[ki_i])
                key = (bix - int(tree.coords_int[sb, 0]), biy - int(tree.coords_int[sb, 1]))
                sid = slot_map.setdefault(key, len(keys_l))
                if sid == len(keys_l):
                    keys_l.append(key)
                sr_l.append(sb)
                sl_l.append(sid)
            of_l.append(len(sr_l))
        if not sr_l:
            continue
        h_lv, sl = 2.0 * float(r_lvl[lv]), float(s_lvl[lv])
        uu_all = _radial(np.array([math.hypot(dx * h_lv, dy * h_lv) for dx, dy in keys_l]), np.full(len(keys_l), sl), singular=True)
        cf = lsgn_1d[:, None] * sg_l2 * (sl ** (an_p[:, None] + an_p[None, :] - ad_l2))
        m2l_c = np.array([cf * uu_all[sid, ad_l2] * np.exp(1j * dnl * math.atan2(dy * h_lv, dx * h_lv)) for sid, (dx, dy) in enumerate(keys_l)], dtype=np.complex128)
        of_a = np.asarray(of_l, dtype=np.int64)
        m2l_kern(np.asarray(tb_l, dtype=np.int32), Rows(np.asarray(sr_l, dtype=np.int32), offsets=of_a), Rows(np.asarray(sl_l, dtype=np.int32), offsets=of_a), _f64(np.real(m2l_c)), _f64(np.imag(m2l_c)), mp_r, mp_i, lc_r, lc_i)
    t3 = time.perf_counter()

    ws_eval_stride = 4 * (p + pg) + 8
    if tree.list3_boxes.size > 0:
        (s3_tb, s3_of, s3_sr), (l3_tb, l3_of, l3_sr) = _split_csr_pairs(tree.leaf_boxes, tree.list3_offsets, tree.list3_boxes, is_small=lambda _b, sb: (int(tree.src_end[sb]) - int(tree.src_start[sb])) <= l3_th)
        _run_2d_box_pairs_p2p(aot_lib, is_helm, nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i, tree, s3_tb, s3_of, s3_sr, qr, qi, dr, di, out_r, out_i)
        if l3_tb.size > 0:
            ws_n = int(l3_tb.size) * ws_eval_stride
            aot_lib.classical_bessel2d_eval_f64(is_h_i, 0, p, nd, pg, kr, ki, sc_r, sc_i, int(l3_tb.size), tree.n_tgt, l3_tb, lvl_i64, s_lvl, cen_f, t_s, t_e, l3_of, l3_sr, tx, ty, mp_r.ravel(), mp_i.ravel(), *b2_tbls, np.empty(ws_n), np.empty(ws_n), out_r.ravel(), out_i.ravel())
    t4 = time.perf_counter()

    if tree.list4_boxes.size > 0:
        (s4_tb, s4_of, s4_sr), (l4_tb, l4_of, l4_sr) = _split_csr_pairs(np.arange(tree.n_boxes, dtype=np.int64), tree.list4_offsets, tree.list4_boxes, is_small=lambda b, _sb: bool(tree.is_leaf[b]) and (int(tree.tgt_end[b]) - int(tree.tgt_start[b])) <= l4_th)
        _run_2d_box_pairs_p2p(aot_lib, is_helm, nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i, tree, s4_tb, s4_of, s4_sr, qr, qi, dr, di, out_r, out_i)
        if l4_tb.size > 0:
            ws_n = int(l4_tb.size) * (4 * p + 14)
            aot_lib.classical_bessel2d_list4_p2l_f64(is_h_i, p, nd, has_chg, has_dip, kr, ki, int(l4_tb.size), tree.n_src, l4_tb, lvl_i64, s_lvl, cen_f, s_s, s_e, l4_of, l4_sr, sx, sy, _f64_1d(qr), _f64_1d(qi), _f64_1d(dr), _f64_1d(di), *b2_tbls, np.empty(ws_n), np.empty(ws_n), lc_r.ravel(), lc_i.ravel())
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        _run_shift_level(lv, is_l2l=True)
    t6 = time.perf_counter()

    if tree.n_leaves > 0:
        ws_n = tree.n_leaves * ws_eval_stride
        aot_lib.classical_bessel2d_eval_f64(is_h_i, 1, p, nd, pg, kr, ki, sc_r, sc_i, tree.n_leaves, tree.n_tgt, leaf_b, lvl_i64, s_lvl, cen_f, t_s, t_e, np.arange(tree.n_leaves + 1, dtype=np.int64), leaf_b, tx, ty, lc_r.ravel(), lc_i.ravel(), *b2_tbls, np.empty(ws_n), np.empty(ws_n), out_r.ravel(), out_i.ravel())
    t7 = time.perf_counter()
    return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)


def _run_helm3d_m2l_axis_loopty(
    ax: int, nd: int, inv_h: float, ops_h: Any, entry: tuple[np.ndarray, ...],
    mp_re: np.ndarray, mp_im: np.ndarray, loc_re: np.ndarray, loc_im: np.ndarray,
) -> None:
    """Execute one 3D Helmholtz M2L axis-pair using pure polyhedral Loopty kernels."""
    from loopty import Rows

    act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
    n_act_s, n_act_t = int(act_s.size), int(act_t.size)
    if n_act_s == 0 or n_act_t == 0:
        return
    n_sh, n_exp = int(ops_h.n_sh), int(ops_h.mode_counts[ax])
    ring_modes = Rows(np.arange(n_exp, dtype=np.int32), offsets=_i64(ops_h.ring_starts[ax]))
    pos_o, neg_o = _i64(ps), _i64(ns_a)
    pos_si, pos_ci = Rows(np.ascontiguousarray(psi, dtype=np.int32), offsets=pos_o), Rows(np.ascontiguousarray(pci, dtype=np.int32), offsets=pos_o)
    neg_si, neg_ci = Rows(np.ascontiguousarray(nsi, dtype=np.int32), offsets=neg_o), Rows(np.ascontiguousarray(nci, dtype=np.int32), offsets=neg_o)
    kn_m2e, kn_e2e, kn_e2l = _get_classical_native_kernel("fmm3d_helm_m2e", parallel=n_act_s >= 16), _get_classical_native_kernel("fmm3d_helm_e2e", parallel=n_act_t >= 16), _get_classical_native_kernel("fmm3d_helm_e2l", parallel=n_act_t >= 16)

    w_col = w_fwd = w_bwd = kn_ws = kn_wt = None
    if ax != 0:
        w_col, w_vals = _pack_wigner_rows(ops_h.deg_meta, ops_h.w_z2y if ax == 1 else ops_h.w_z2x, ops_h.w_y2z if ax == 1 else ops_h.w_x2z)
        w_fwd, w_bwd = w_vals[0], w_vals[1]
        kn_ws, kn_wt = _get_classical_native_kernel("fmm3d_real_wrot_nd", parallel=n_act_s >= 32), _get_classical_native_kernel("fmm3d_real_wrot_nd", parallel=n_act_t >= 32)

    def _wrot_pair(kn_w: Any, w_r: Any, ar: np.ndarray, ai: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_b = int(ar.shape[0])
        n_pad = ((n_b + 3) // 4) * 4
        n_bt, buf = n_pad // 4, np.zeros((2, n_pad, n_sh))
        buf[0, :n_b], buf[1, :n_b] = ar, ai
        in_w = np.ascontiguousarray(buf.reshape(2, n_bt, 4, n_sh).transpose(0, 1, 3, 2).reshape(2 * n_bt, n_sh, 4))
        out_w = np.empty_like(in_w)
        kn_w(w_r, w_col, in_w, out_w)
        unp = out_w.reshape(2, n_bt, n_sh, 4).transpose(0, 1, 3, 2).reshape(2, n_pad, n_sh)[:, :n_b, :]
        return _f64(unp[0]), _f64(unp[1])

    ep_r, ep_i, en_r, en_i = (np.empty((n_act_s, 2, n_exp)) for _ in range(4))
    ap_r, ap_i, an_r, an_i = (np.empty((n_act_t, 2, n_exp)) for _ in range(4))
    lt_r, lt_i = np.empty((n_act_t, n_sh)), np.empty((n_act_t, n_sh))
    for d in range(nd):
        sr, si = _f64(mp_re[act_s, d]), _f64(mp_im[act_s, d])
        if ax != 0:
            sr, si = _wrot_pair(kn_ws, w_fwd, sr, si)
        kn_m2e(sr, si, ops_h.rad_even_re, ops_h.rad_even_im, ops_h.rad_even_col, ops_h.rad_odd_re, ops_h.rad_odd_im, ops_h.rad_odd_col, ring_modes, ops_h.az_even[ax], ops_h.az_odd[ax], ep_r, ep_i, en_r, en_i)
        kn_e2e(ep_r, ep_i, en_r, en_i, ops_h.shift_pos_re[2 * ax], ops_h.shift_pos_im[2 * ax], ops_h.shift_neg_re[2 * ax], ops_h.shift_neg_im[2 * ax], ops_h.shift_pos_re[2 * ax + 1], ops_h.shift_pos_im[2 * ax + 1], ops_h.shift_neg_re[2 * ax + 1], ops_h.shift_neg_im[2 * ax + 1], pos_si, pos_ci, neg_si, neg_ci, ap_r, ap_i, an_r, an_i)
        kn_e2l(ap_r, ap_i, an_r, an_i, ring_modes, ops_h.az_even[ax], ops_h.az_odd[ax], ops_h.az_w_re[ax], ops_h.az_w_im[ax], ops_h.rad_e2l_re, ops_h.rad_e2l_im, ops_h.sh_to_ch, ops_h.sh_z_par, inv_h, lt_r, lt_i)
        lr_u, li_u = _wrot_pair(kn_wt, w_bwd, lt_r, lt_i) if ax != 0 else (lt_r, lt_i)
        loc_re[act_t, d] += lr_u
        loc_im[act_t, d] += li_u


def _unpack_scalar_out(
    out_r: np.ndarray, out_i: np.ndarray, dim: int, pg: int, is_helm: bool
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Unpack ``(nd, 6|10, n_tgt)`` real/imag buffers into ``(pot, grad, hess)``."""
    g_end, h_end = 1 + dim, 1 + dim + (3 if dim == 2 else 6)
    if is_helm:
        return out_r[:, 0, :] + 1j * out_i[:, 0, :], (None if pg == 1 else out_r[:, 1:g_end, :] + 1j * out_i[:, 1:g_end, :]), (None if pg < 3 else out_r[:, g_end:h_end, :] + 1j * out_i[:, g_end:h_end, :])
    return np.ascontiguousarray(out_r[:, 0, :]), (None if pg == 1 else np.ascontiguousarray(out_r[:, 1:g_end, :])), (None if pg < 3 else np.ascontiguousarray(out_r[:, g_end:h_end, :]))


def _evaluate_c_impl(
    self: Any, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    nd: int, order: int, pg: int, list3_p2p_threshold: int | None, list4_p2p_threshold: int | None, skip_list1: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
    """Execute all stages via 100% checked Loopty AOT / Native-C kernels."""
    aot_lib, tree, is_helm = _get_classical_aot_lib(), self.tree, self.kernel == "helmholtz"
    has_chg, has_dip = (1 if q_soa is not None else 0), (1 if d_soa is not None else 0)
    qr, qi = (None if q_soa is None else _f64(np.real(q_soa))), (None if (q_soa is None or not is_helm) else _f64(np.imag(q_soa)))
    dr, di = (None if d_soa is None else _f64(np.real(d_soa))), (None if (d_soa is None or not is_helm) else _f64(np.imag(d_soa)))
    kr = float(self.helmholtz_k.real) if is_helm else float(self.kappa)
    ki = float(self.helmholtz_k.imag) if is_helm else 0.0

    if self.dim == 2:
        sc_r, sc_i = float(self.scale.real), float(self.scale.imag)
        if self.kernel == "laplace":
            pot, grad, hess, near_s = np.zeros((nd, tree.n_tgt)), (np.zeros((nd, 2, tree.n_tgt)) if pg >= 2 else None), (np.zeros((nd, 3, tree.n_tgt)) if pg == 3 else None), 0.0
            if not skip_list1:
                tn0 = time.perf_counter()
                _run_list1_2d_lap_loopty(tree, q_soa, d_soa, scale=sc_r, pg=pg, pot=pot, grad=grad, hess=hess)
                near_s = time.perf_counter() - tn0
            far_t = _eval_lap2d_far_loopty(tree, q_soa, d_soa, order=order, scale=sc_r, pg=pg, pot=pot, grad=grad, hess=hess)
            return pot, grad, hess, (*far_t, near_s)
        l3_th = int(list3_p2p_threshold) if list3_p2p_threshold is not None else max(8, order // 2)
        l4_th = int(list4_p2p_threshold) if list4_p2p_threshold is not None else max(8, order // 2)
        out_r, out_i, near_s = np.zeros((nd, 6, tree.n_tgt)), (np.zeros((nd, 6, tree.n_tgt)) if is_helm else _EMPTY_F64), 0.0
        if not skip_list1:
            tn0 = time.perf_counter()
            _, (l1_tb, l1_of, l1_sr) = _split_csr_pairs(tree.leaf_boxes, tree.list1_offsets, tree.list1_boxes)
            _run_2d_box_pairs_p2p(aot_lib, is_helm, nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i, tree, l1_tb, l1_of, l1_sr, qr, qi, dr, di, out_r, out_i)
            near_s = time.perf_counter() - tn0
        far_t = _eval_bessel2d_far_loopty(aot_lib, tree, is_helm=is_helm, order=order, nd=nd, has_chg=has_chg, has_dip=has_dip, pg=pg, kr=kr, ki=ki, sc_r=sc_r, sc_i=sc_i, l3_th=l3_th, l4_th=l4_th, qr=qr, qi=qi, dr=dr, di=di, out_r=out_r, out_i=out_i)
        return *_unpack_scalar_out(out_r, out_i, 2, pg, is_helm), (*far_t, near_s)

    n_sh, pde_kind, sc = (order + 1) ** 2, (2 if is_helm else (1 if self.kappa > 0.0 else 0)), float(self.scale.real)
    l3_th = int(list3_p2p_threshold) if list3_p2p_threshold is not None else max(16, n_sh // 4)
    l4_th = int(list4_p2p_threshold) if list4_p2p_threshold is not None else max(16, n_sh // 4)
    out_r, out_i, near_s = np.zeros((nd, 10, tree.n_tgt)), (np.zeros((nd, 10, tree.n_tgt)) if is_helm else _EMPTY_F64), 0.0

    def _run_3d_p2p_plan(plan_p2p: Any) -> None:
        if not plan_p2p.has_pairs:
            return
        if is_helm:
            _run_list1_3d_helm_loopty(tree, qr, qi, dr, di, kr=kr, ki=ki, scale=sc, pg=pg, pot_r=out_r[:, 0, :], pot_i=out_i[:, 0, :], grad_r=out_r[:, 1:4, :], grad_i=out_i[:, 1:4, :], hess_r=out_r[:, 4:10, :], hess_i=out_i[:, 4:10, :], plan=plan_p2p)
        else:
            _run_list1_3d_real_loopty(tree, qr, dr, is_yukawa=(pde_kind == 1), kappa=self.kappa, scale=sc, pg=pg, pot=out_r[:, 0, :], grad=out_r[:, 1:4, :], hess=out_r[:, 4:10, :], plan=plan_p2p)

    l1_plan = _get_list1_tile_plan(tree)
    if is_helm and l1_plan.is_all_to_all:
        if not skip_list1:
            tn0 = time.perf_counter()
            er = ([] if qr is None else [(0, qr)]) + ([] if dr is None else [(1 + a, dr[:, a, :]) for a in range(3)])
            ei = ([] if qi is None else [(0, qi)]) + ([] if di is None else [(1 + a, di[:, a, :]) for a in range(3)])
            out_r[:], out_i[:] = _run_direct_cplx_tile(aot_lib.classical_direct_3d_helm_all_pg3_f64, 3, tree.src_soa, tree.tgt_soa, nd, 4, 10, er, ei, kr, ki, sc)
            near_s = time.perf_counter() - tn0
        return *_unpack_scalar_out(out_r, out_i, 3, pg, True), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, near_s)
    if not skip_list1:
        tn0 = time.perf_counter()
        _run_3d_p2p_plan(l1_plan)
        near_s = time.perf_counter() - tn0

    coeff_bytes = (4 if is_helm else 2) * tree.n_boxes * nd * n_sh * 8
    if coeff_bytes > self.config.max_memory_bytes:
        raise MemoryError(f"3D expansion buffers ({coeff_bytes} B) exceed max_memory_bytes={self.config.max_memory_bytes}")

    a_nm, b_nm, sec_c, sub_c = _schmidt_recurrence_tables(order)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(order)
    sh_tbls = (_f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c), _i64(ox), _i64(cx_d), _f64(vx), _i64(oy), _i64(cy_d), _f64(vy), _i64(oz), _i64(cz_d), _f64(vz))
    h_lvl = np.array([tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)])
    leaf_b, lvl_i64, cen_f = _i64(tree.leaf_boxes), _i64(tree.level), _f64(tree.centers.ravel())
    s_s, s_e, t_s, t_e = _i64(tree.src_start), _i64(tree.src_end), _i64(tree.tgt_start), _i64(tree.tgt_end)
    sx, sy, sz, tx, ty, tz = _f64(tree.src_soa[0]), _f64(tree.src_soa[1]), _f64(tree.src_soa[2]), _f64(tree.tgt_soa[0]), _f64(tree.tgt_soa[1]), _f64(tree.tgt_soa[2])
    mp_r, mp_i = np.zeros((tree.n_boxes, nd, n_sh)), (np.zeros((tree.n_boxes, nd, n_sh)) if is_helm else _EMPTY_F64)
    loc_r, loc_i = np.zeros((tree.n_boxes, nd, n_sh)), (np.zeros((tree.n_boxes, nd, n_sh)) if is_helm else _EMPTY_F64)
    ws_real = None if is_helm else self._get_fmm3d_far_workspace(order, nd)

    tp0 = time.perf_counter()
    if tree.n_leaves > 0:
        aot_lib.classical_fmm3d_p2m_f64(pde_kind, order, nd, has_chg, has_dip, kr, ki, tree.n_leaves, tree.n_src, leaf_b, lvl_i64, h_lvl, cen_f, s_s, s_e, sx, sy, sz, _f64_1d(qr), _f64_1d(qi), _f64_1d(dr), _f64_1d(di), *sh_tbls, np.empty(tree.n_leaves * 4 * n_sh), mp_r.ravel(), mp_i.ravel())
    p2m_s = time.perf_counter() - tp0

    def _run_helm_shift(*, is_l2l: bool) -> None:
        sgn_tbl, wh_m2m, wh_l2l, par_mask = _helm3d_wh_tables(order)
        starts, ends = (tree.tgt_start, tree.tgt_end) if is_l2l else (tree.src_start, tree.src_end)
        for lv in (range(2, tree.max_depth) if is_l2l else range(tree.max_depth - 1, 1, -1)):
            act_p = [bi for bi in range(int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])) if not tree.is_leaf[bi] and ends[bi] > starts[bi]]
            if not act_p:
                continue
            kh_c = self.helmholtz_k * (tree.root_extent / float(1 << (lv + 1)))
            t_re, t_im = _build_octant_m2m_helm3d_cached(order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}"))
            ap_a, ch_r, ch_i = np.asarray(act_p, dtype=np.intp), np.zeros((len(act_p), 8, nd, n_sh)), np.zeros((len(act_p), 8, nd, n_sh))
            if is_l2l:
                aot_lib.classical_fmm3d_helm_l2l_f64(_f64(loc_r[ap_a]), _f64(loc_i[ap_a]), sgn_tbl, wh_l2l, par_mask, _f64(t_re), _f64(t_im), ch_r, ch_i)
                for i_p, bi in enumerate(act_p):
                    for q_o in range(8):
                        ci = int(tree.children[bi, q_o])
                        if ci >= 0 and ends[ci] > starts[ci]:
                            loc_r[ci] += ch_r[i_p, q_o]
                            loc_i[ci] += ch_i[i_p, q_o]
            else:
                for i_p, bi in enumerate(act_p):
                    for q_o in range(8):
                        ci = int(tree.children[bi, q_o])
                        if ci >= 0 and ends[ci] > starts[ci]:
                            ch_r[i_p, q_o], ch_i[i_p, q_o] = mp_r[ci], mp_i[ci]
                op_r, op_i = np.zeros((len(act_p), nd, n_sh)), np.zeros((len(act_p), nd, n_sh))
                aot_lib.classical_fmm3d_helm_m2m_f64(ch_r, ch_i, sgn_tbl, wh_m2m, par_mask, _f64(t_re), _f64(t_im), op_r, op_i)
                mp_r[ap_a] += op_r
                mp_i[ap_a] += op_i

    tm0 = time.perf_counter()
    if is_helm:
        _run_helm_shift(is_l2l=False)
    elif ws_real is not None and ws_real["m2m_levels"]:
        mp_d, mp_src = ws_real["mp_d"], ws_real["mp_src"]
        for d in range(nd):
            mp_d[:] = mp_r[:, d, :]
            for b_m2m in ws_real["m2m_levels"]:
                mp_src[:] = mp_d
                b_m2m()
            mp_r[:, d, :] = mp_d
    m2m_s = time.perf_counter() - tm0

    tml0 = time.perf_counter()
    if is_helm:
        assert self._cone_plans_3d is not None
        for plan in self._cone_plans_3d:
            h_lv = tree.root_extent / float(1 << plan.level)
            kh_lv = self.helmholtz_k * h_lv
            ops_h = _build_m2l_3d_helm_ops_cached(order, float(f"{kh_lv.real:.12g}"), float(f"{kh_lv.imag:.12g}"), self.tol)
            for ax in range(3):
                if plan.axes[ax] is not None:
                    _run_helm3d_m2l_axis_loopty(ax, nd, 1.0 / h_lv, ops_h, plan.axes[ax], mp_r, mp_i, loc_r, loc_i)
    elif ws_real is not None:
        for step in ws_real["m2l_steps"]:
            m_pad = step["m_pad"]
            if m_pad is not None:
                m_pad[: step["n_act_s"]] = mp_r[step["act_s"]]
            step["m_sub"][:] = (m_pad if m_pad is not None else mp_r[step["act_s"]]).reshape(step["n_bt_s_per_d"], 4, nd, n_sh).transpose(2, 0, 3, 1).reshape(step["n_bt_s"], n_sh, 4)
            if step["b_wrot_fwd"] is not None:
                step["b_wrot_fwd"]()
            step["b_m2e"]()
            for ch_s in step["chunks"]:
                ch_s["b_e2e"]()
                ch_s["b_e2l"]()
                if ch_s["b_wrot_bwd"] is not None:
                    ch_s["b_wrot_bwd"]()
                loc_r[ch_s["act_t"]] += step["inv_h"] * ch_s["out_buf"].reshape(nd, ch_s["n_bt_t_per_d"], n_sh, 4).transpose(1, 3, 0, 2).reshape(ch_s["nt_c_pad"], nd, n_sh)[: ch_s["nt_c"]]
    m2l_s = time.perf_counter() - tml0

    tl3_0 = time.perf_counter()
    if tree.list3_boxes.size > 0:
        (s3_tb, s3_of, s3_sr), (l3_tb, l3_of, l3_sr) = _split_csr_pairs(tree.leaf_boxes, tree.list3_offsets, tree.list3_boxes, is_small=lambda _b, sb: (int(tree.src_end[sb]) - int(tree.src_start[sb])) <= l3_th)
        if s3_tb.size > 0:
            _run_3d_p2p_plan(_build_tile_plan_from_pairs(tree, s3_tb, s3_of, s3_sr))
        if l3_tb.size > 0:
            aot_lib.classical_fmm3d_eval_f64(pde_kind, 0, order, nd, pg, kr, ki, sc, int(l3_tb.size), tree.n_tgt, l3_tb, lvl_i64, h_lvl, cen_f, t_s, t_e, l3_of, l3_sr, tx, ty, tz, mp_r.ravel(), mp_i.ravel(), *sh_tbls, np.empty(int(l3_tb.size) * 10 * n_sh), out_r.ravel(), out_i.ravel())
    list3_s = time.perf_counter() - tl3_0

    tl4_0 = time.perf_counter()
    if tree.list4_boxes.size > 0:
        (s4_tb, s4_of, s4_sr), (l4_tb, l4_of, l4_sr) = _split_csr_pairs(np.arange(tree.n_boxes, dtype=np.int64), tree.list4_offsets, tree.list4_boxes, is_small=lambda b, _sb: bool(tree.is_leaf[b]) and (int(tree.tgt_end[b]) - int(tree.tgt_start[b])) <= l4_th)
        if s4_tb.size > 0:
            _run_3d_p2p_plan(_build_tile_plan_from_pairs(tree, s4_tb, s4_of, s4_sr))
        if l4_tb.size > 0:
            aot_lib.classical_fmm3d_list4_p2l_f64(pde_kind, order, nd, has_chg, has_dip, kr, ki, int(l4_tb.size), tree.n_src, l4_tb, lvl_i64, h_lvl, cen_f, s_s, s_e, l4_of, l4_sr, sx, sy, sz, _f64_1d(qr), _f64_1d(qi), _f64_1d(dr), _f64_1d(di), *sh_tbls, np.empty(int(l4_tb.size) * 4 * n_sh), loc_r.ravel(), loc_i.ravel())
    list4_s = time.perf_counter() - tl4_0

    tl2l_0 = time.perf_counter()
    if is_helm:
        _run_helm_shift(is_l2l=True)
    elif ws_real is not None and ws_real["l2l_levels"]:
        loc_d = ws_real["loc_d"]
        for d in range(nd):
            loc_d[:] = loc_r[:, d, :]
            for valid_c, has_tgt, ch_out, b_l2l in ws_real["l2l_levels"]:
                b_l2l()
                loc_d[valid_c] += ch_out[has_tgt]
            loc_r[:, d, :] = loc_d
    l2l_s = time.perf_counter() - tl2l_0

    tl2p_0 = time.perf_counter()
    if tree.n_leaves > 0:
        aot_lib.classical_fmm3d_eval_f64(pde_kind, 1, order, nd, pg, kr, ki, sc, tree.n_leaves, tree.n_tgt, leaf_b, lvl_i64, h_lvl, cen_f, t_s, t_e, np.arange(tree.n_leaves + 1, dtype=np.int64), leaf_b, tx, ty, tz, loc_r.ravel(), loc_i.ravel(), *sh_tbls, np.empty(tree.n_leaves * 10 * n_sh), out_r.ravel(), out_i.ravel())
    l2p_s = time.perf_counter() - tl2p_0
    return *_unpack_scalar_out(out_r, out_i, 3, pg, is_helm), (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s)
