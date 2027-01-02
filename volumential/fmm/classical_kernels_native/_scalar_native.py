# SPDX-License-Identifier: MIT
"""Pure Loopty AOT/Native-C scalar FMM engine for adaptive & classical FMM."""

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
from volumential.fmm.adaptive_native_fmm._far_field_3d import (
    _active_parents_and_children,
    _build_real_m2l_axis_step,
    _exec_real_m2l_step,
    _pack_w4,
    _pack_wigner_rows,
    _prep_real_m2l_tables,
    _unpack_w4,
)
from volumential.fmm.adaptive_native_fmm._operators import (
    _build_m2l_3d_helm_ops_cached,
    _build_octant_m2m_helm3d_cached,
)
from volumential.fmm.classical_kernels_native._lap2d_loopty import (
    _eval_lap2d_far_loopty,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _build_tile_plan_from_pairs,
    _f64,
    _f64_1d,
    _get_classical_aot_lib,
    _get_classical_lir_stage,
    _get_classical_native_kernel,
    _get_list1_tile_plan,
    _helm3d_wh_tables,
    _i64,
    _run_direct_cplx_tile,
    _run_list1_scalar_loopty,
    _scalar_entries,
    _split_csr_pairs,
)


def _dispatch_list34(
    tree: AdaptiveTree, l3_th: int, l4_th: int, p2p_fn: Any, l3_fn: Any, l4_fn: Any
) -> tuple[float, float]:
    """Split List-3/4 pairs by threshold and run small P2P + far M2P/P2L."""
    t0 = time.perf_counter()
    if tree.list3_boxes.size > 0:
        s3, l3 = _split_csr_pairs(
            tree.leaf_boxes, tree.list3_offsets, tree.list3_boxes,
            is_small=lambda _b, sb: (
                int(tree.src_end[sb]) - int(tree.src_start[sb])
            ) <= l3_th,
        )
        if s3[0].size > 0:
            p2p_fn(*s3)
        if l3[0].size > 0:
            l3_fn(*l3)
    t1 = time.perf_counter()
    if tree.list4_boxes.size > 0:
        s4, l4 = _split_csr_pairs(
            range(tree.n_boxes), tree.list4_offsets, tree.list4_boxes,
            is_small=lambda b, _sb: (
                bool(tree.is_leaf[b])
                and (int(tree.tgt_end[b]) - int(tree.tgt_start[b])) <= l4_th
            ),
        )
        if s4[0].size > 0:
            p2p_fn(*s4)
        if l4[0].size > 0:
            l4_fn(*l4)
    return t1 - t0, time.perf_counter() - t1


def _get_fmm3d_far_workspace_impl(
    self: Any, order: int, nd: int, *, tol: float | None = None
) -> dict[str, Any]:
    """Build or return cached batched multi-``nd`` 3D real FMM workspace."""
    tol_use = float(self.tol if tol is None else tol)
    key = (int(order), int(nd), tol_use)
    if key in self._fmm3d_far_ws_cache:
        return self._fmm3d_far_ws_cache[key]
    from volumential.fmm.adaptive_native_fmm import _get_adaptive_kernels_mod

    af_k, tree = _get_adaptive_kernels_mod(), self.tree
    n_sh, is_yuk = (order + 1) ** 2, self.kappa > 0.0
    pars_i32 = np.ascontiguousarray(_schmidt_mode_parities(order), np.int32)
    wh8, xor8 = af_k.wh8_and_xor8_tables()
    mp_d, mp_src, loc_d = (np.zeros((tree.n_boxes, n_sh)) for _ in range(3))

    def _level_shifts(lv_range: range, *, is_l2l: bool) -> list[Any]:
        out: list[Any] = []
        for lv in lv_range:
            sel = _active_parents_and_children(
                tree, int(tree.level_box_starts[lv]),
                int(tree.level_box_starts[lv + 1]), is_src=not is_l2l,
            )
            if sel is None:
                continue
            par_b, ch_safe, has_c = sel
            h_c = tree.root_extent / float(1 << (lv + 1))
            gk = float(f"{self.kappa * h_c:.12g}") if is_yuk else 0.0
            t_mat = _f64(_build_octant_m2m_matrix_cached(order, gk))
            kn = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2l_level" if is_l2l else "fmm3d_m2m_level",
                "<f8", parallel=par_b.size >= 32,
            )
            if is_l2l:
                ch_out = np.empty((par_b.size, 8, n_sh))
                out.append((
                    ch_safe[has_c], has_c, ch_out,
                    kn.bind(par_b, wh8, xor8, pars_i32, t_mat, loc_d, ch_out),
                ))
            else:
                out.append(kn.bind(
                    par_b, ch_safe, _f64(has_c.astype(np.float64)),
                    wh8, xor8, pars_i32, t_mat, mp_src, mp_d,
                ))
        return out

    m2l_steps: list[dict[str, Any]] = []
    assert self._cone_plans_3d is not None
    for cone_plan in self._cone_plans_3d:
        h_lv = tree.root_extent / float(1 << cone_plan.level)
        gk = float(f"{self.kappa * h_lv:.12g}") if is_yuk else 0.0
        ops = _build_m2l_3d_ops_cached(order, gk, tol_use)
        rad_args, sh_slot, sh_c = _prep_real_m2l_tables(ops)
        w_col, w_vals = _pack_wigner_rows(
            ops.deg_meta, ops.w_z2y, ops.w_z2x, ops.w_y2z, ops.w_x2z
        )
        w_fwd_t, w_bwd_t = (None, w_vals[0], w_vals[1]), (None, w_vals[2], w_vals[3])
        for ax in range(3):
            entry = cone_plan.axes[ax]
            if entry is not None:
                step = _build_real_m2l_axis_step(
                    ops, ax, entry, nd, 1.0 / h_lv, rad_args, sh_slot, sh_c,
                    w_col, w_fwd_t[ax], w_bwd_t[ax], chunk_t=256,
                )
                if step is not None:
                    m2l_steps.append(step)

    ws = {
        "mp_d": mp_d, "mp_src": mp_src, "loc_d": loc_d, "m2l_steps": m2l_steps,
        "m2m_levels": _level_shifts(range(tree.max_depth - 1, 1, -1), is_l2l=False),
        "l2l_levels": _level_shifts(range(2, tree.max_depth), is_l2l=True),
    }
    self._fmm3d_far_ws_cache[key] = ws
    return ws


def _run_2d_box_pairs_p2p(
    is_helm: bool, nd: int, pg: int,
    kr: float, ki: float, sc_r: float, sc_i: float, tree: AdaptiveTree,
    tb: np.ndarray, po: np.ndarray, ps: np.ndarray,
    qr: np.ndarray | None, qi: np.ndarray | None, dr: np.ndarray | None,
    di: np.ndarray | None, out_r: np.ndarray, out_i: np.ndarray | None,
) -> None:
    """Execute 2D Yukawa/Helmholtz box-pair P2P via ``Optional[Arr]`` LIR."""
    if tb.size == 0 or ps.size == 0:
        return
    opt_arrs = {
        "qr": None if qr is None else _f64_1d(qr),
        "qi": None if qi is None else _f64_1d(qi),
        "dr": None if dr is None else _f64_1d(dr),
        "di": None if di is None else _f64_1d(di),
        "out_i": None if out_i is None else out_i.ravel(),
    }
    fn = _get_classical_lir_stage(
        "p2p_2d_bessel",
        tgt_boxes=True, tgt_start=True, tgt_end=True,
        src_start=True, src_end=True, pair_offs=True, pair_src=True,
        **{k: (None if v is None else True) for k, v in opt_arrs.items()},
    )
    fn(
        is_helm=int(is_helm), nd=nd, pg=pg, kr=kr, ki=ki, sc_r=sc_r, sc_i=sc_i,
        n_work=int(tb.size), n_src=tree.n_src, n_tgt=tree.n_tgt,
        tx=_f64(tree.tgt_soa[0]), ty=_f64(tree.tgt_soa[1]),
        sx=_f64(tree.src_soa[0]), sy=_f64(tree.src_soa[1]),
        k_tbl=BESSEL_K_TABLE, h_s2=HANKEL_S2_TABLE, h_ws=HANKEL_WS_TABLE,
        out_r=out_r.ravel(), tgt_boxes=_i64(tb), tgt_start=_i64(tree.tgt_start),
        tgt_end=_i64(tree.tgt_end), src_start=_i64(tree.src_start),
        src_end=_i64(tree.src_end), pair_offs=_i64(po), pair_src=_i64(ps),
        **{k: v for k, v in opt_arrs.items() if v is not None},
    )


def _eval_bessel2d_far_loopty(
    aot_lib: Any, tree: AdaptiveTree, *, is_helm: bool, order: int, nd: int,
    pg: int, kr: float, ki: float, sc_r: float,
    sc_i: float, l3_th: int, l4_th: int, qr: np.ndarray | None,
    qi: np.ndarray | None, dr: np.ndarray | None, di: np.ndarray | None,
    out_r: np.ndarray, out_i: np.ndarray | None,
) -> tuple[float, float, float, float, float, float, float]:
    """Pure Loopty 7-stage 2D Yukawa/Helmholtz Graf far-field."""
    from loopty import Rows

    p, n_m, is_h_i = int(order), 2 * int(order) + 1, int(is_helm)
    r_lvl = np.array([
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ])
    s_lvl = np.clip(math.hypot(kr, ki) * r_lvl, 1.0e-12, 1.0)
    sx, sy = _f64(tree.src_soa[0]), _f64(tree.src_soa[1])
    tx, ty = _f64(tree.tgt_soa[0]), _f64(tree.tgt_soa[1])
    leaf_b, lvl_i64 = _i64(tree.leaf_boxes), _i64(tree.level)
    cen_f = _f64(tree.centers.ravel())
    s_s, s_e = _i64(tree.src_start), _i64(tree.src_end)
    t_s, t_e = _i64(tree.tgt_start), _i64(tree.tgt_end)
    mp_r, mp_i, lc_r, lc_i = (
        np.zeros((tree.n_boxes, nd, n_m)) for _ in range(4)
    )
    b2_tbls = (BESSEL_K_TABLE, HANKEL_S2_TABLE, HANKEL_WS_TABLE)

    def _radial(radii: np.ndarray, scales: np.ndarray, *, sing: bool) -> np.ndarray:
        rr, ri = np.zeros(radii.size * n_m), np.zeros(radii.size * n_m)
        aot_lib.classical_bessel2d_radial_f64(
            is_h_i, int(sing), 2 * p, int(radii.size), kr, ki,
            _f64(radii), _f64(scales), *b2_tbls, rr, ri,
        )
        return (rr + 1j * ri).reshape(int(radii.size), n_m)

    src_opt = {
        "qr": None if qr is None else _f64_1d(qr),
        "qi": None if qi is None else _f64_1d(qi),
        "dr": None if dr is None else _f64_1d(dr),
        "di": None if di is None else _f64_1d(di),
    }
    b2_src_fn = _get_classical_lir_stage(
        "bessel2d_src",
        **{k: (None if v is None else True) for k, v in src_opt.items()},
    )
    b2_eval_fn = _get_classical_lir_stage(
        "bessel2d_eval", out_i=None if out_i is None else True,
    )

    def _b2_src(
        is_p2l: int, tb: np.ndarray, po: np.ndarray, ps: np.ndarray,
        dst_r: np.ndarray, dst_i: np.ndarray,
    ) -> None:
        ws_n = max(1, int(tb.size)) * (4 * p + 14)
        b2_src_fn(
            is_helm=is_h_i, is_p2l=is_p2l, p=p, nd=nd, kr=kr, ki=ki,
            n_tbox=int(tb.size), n_src=tree.n_src, tgt_boxes=tb, level=lvl_i64,
            s_lvl=s_lvl, centers=cen_f, src_start=s_s, src_end=s_e,
            pair_offs=po, pair_src=ps, sx=sx, sy=sy,
            k_tbl=BESSEL_K_TABLE, h_s2=HANKEL_S2_TABLE, h_ws=HANKEL_WS_TABLE,
            ws_r=np.empty(ws_n), ws_i=np.empty(ws_n),
            out_re=dst_r.ravel(), out_im=dst_i.ravel(),
            **{k: v for k, v in src_opt.items() if v is not None},
        )

    def _b2_eval(
        is_loc: int, tb: np.ndarray, po: np.ndarray, ps: np.ndarray,
        cr: np.ndarray, ci: np.ndarray,
    ) -> None:
        ws_n = max(1, int(tb.size)) * (4 * (p + pg) + 8)
        kw_o = {} if out_i is None else {"out_i": out_i.ravel()}
        b2_eval_fn(
            is_helm=is_h_i, is_local=is_loc, p=p, nd=nd, pg=pg, kr=kr, ki=ki,
            sc_r=sc_r, sc_i=sc_i, n_tbox=int(tb.size), n_tgt=tree.n_tgt,
            tgt_boxes=tb, level=lvl_i64, s_lvl=s_lvl, centers=cen_f,
            tgt_start=t_s, tgt_end=t_e, pair_offs=po, pair_src=ps, tx=tx, ty=ty,
            c_re=cr.ravel(), c_im=ci.ravel(),
            k_tbl=BESSEL_K_TABLE, h_s2=HANKEL_S2_TABLE, h_ws=HANKEL_WS_TABLE,
            ws_r=np.empty(ws_n), ws_i=np.empty(ws_n),
            out_r=out_r.ravel(), **kw_o,
        )

    t0 = time.perf_counter()
    if tree.n_leaves > 0:
        _b2_src(
            0, leaf_b, np.arange(tree.n_leaves + 1, dtype=np.int64), leaf_b,
            mp_r, mp_i,
        )
    t1 = time.perf_counter()

    ns_p = np.arange(-p, p + 1)
    an_p = np.abs(ns_p)
    mv_kern = _get_classical_native_kernel("fmm2d_bessel_matvec", parallel=True)

    def _run_shift_level(lv: int, *, is_l2l: bool) -> None:
        sel = _active_parents_and_children(
            tree, int(tree.level_box_starts[lv]),
            int(tree.level_box_starts[lv + 1]), is_src=not is_l2l,
        )
        if sel is None:
            return
        par_b, ch_safe, has_c = sel
        rp, sp, sc_l = float(r_lvl[lv]), float(s_lvl[lv]), float(s_lvl[lv + 1])
        rr = _radial(
            np.array([0.5 * math.sqrt(2.0) * rp]), np.array([sp]), sing=False
        )[0]
        diff = (
            (ns_p[None, :] - ns_p[:, None]) if is_l2l
            else (ns_p[:, None] - ns_p[None, :])
        )
        ad = np.abs(diff)
        sg = np.where((diff < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        a_r, a_c = (
            (an_p[:, None], an_p[None, :]) if is_l2l
            else (an_p[None, :], an_p[:, None])
        )
        scf = ((sc_l / sp) ** a_r) * (sp ** (a_r + ad - a_c)) * sg * rr[ad]
        arr_r, arr_i = (lc_r, lc_i) if is_l2l else (mp_r, mp_i)
        for ch in range(4):
            mask = has_c[:, ch]
            if not np.any(mask):
                continue
            pa, ca = par_b[mask].astype(np.intp), ch_safe[mask, ch].astype(np.intp)
            phi = math.atan2(
                0.5 * rp if (ch & 2) else -0.5 * rp,
                0.5 * rp if (ch & 1) else -0.5 * rp,
            )
            t_m = scf * np.exp((1j if is_l2l else -1j) * diff * phi)
            s_i, d_i = (pa, ca) if is_l2l else (ca, pa)
            n_e = int(s_i.size)
            ou_r, ou_i = np.zeros((n_e, nd, n_m)), np.zeros((n_e, nd, n_m))
            mv_kern(
                np.broadcast_to(_f64(np.real(t_m)), (n_e, n_m, n_m)).copy(),
                np.broadcast_to(_f64(np.imag(t_m)), (n_e, n_m, n_m)).copy(),
                _f64(arr_r[s_i]), _f64(arr_i[s_i]), ou_r, ou_i,
            )
            arr_r[d_i] += ou_r
            arr_i[d_i] += ou_i

    for lv in range(tree.max_depth - 1, 1, -1):
        _run_shift_level(lv, is_l2l=False)
    t2 = time.perf_counter()

    dnl = ns_p[None, :] - ns_p[:, None]
    ad_l2 = np.abs(dnl)
    sg_l2 = np.where((dnl < 0) & ((ad_l2 & 1) == 1), -1.0, 1.0) if is_helm else 1.0
    lsgn_1d = np.ones(n_m) if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0)
    m2l_kern = _get_classical_native_kernel("fmm2d_bessel_m2l_ragged", parallel=True)
    for lv in range(2, tree.max_depth + 1):
        tb_l, of_l, sr_l, sl_l, keys_l = [], [0], [], [], []
        slot_map: dict[tuple[int, int], int] = {}
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        for bi in range(b0, b1):
            ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
            if le <= ls:
                continue
            tb_l.append(bi)
            bix, biy = int(tree.coords_int[bi, 0]), int(tree.coords_int[bi, 1])
            for ki_i in range(ls, le):
                sb = int(tree.list2_boxes[ki_i])
                key = (
                    bix - int(tree.coords_int[sb, 0]),
                    biy - int(tree.coords_int[sb, 1]),
                )
                sid = slot_map.setdefault(key, len(keys_l))
                if sid == len(keys_l):
                    keys_l.append(key)
                sr_l.append(sb)
                sl_l.append(sid)
            of_l.append(len(sr_l))
        if not sr_l:
            continue
        h_lv, sl = 2.0 * float(r_lvl[lv]), float(s_lvl[lv])
        uu_all = _radial(
            np.array([math.hypot(dx * h_lv, dy * h_lv) for dx, dy in keys_l]),
            np.full(len(keys_l), sl), sing=True,
        )
        cf = (
            lsgn_1d[:, None] * sg_l2
            * (sl ** (an_p[:, None] + an_p[None, :] - ad_l2))
        )
        m2l_c = np.array([
            cf * uu_all[sid, ad_l2] * np.exp(
                1j * dnl * math.atan2(dy * h_lv, dx * h_lv)
            )
            for sid, (dx, dy) in enumerate(keys_l)
        ], dtype=np.complex128)
        of_a = np.asarray(of_l, dtype=np.int64)
        m2l_kern(
            np.asarray(tb_l, dtype=np.int32),
            Rows(np.asarray(sr_l, dtype=np.int32), offsets=of_a),
            Rows(np.asarray(sl_l, dtype=np.int32), offsets=of_a),
            _f64(np.real(m2l_c)), _f64(np.imag(m2l_c)), mp_r, mp_i, lc_r, lc_i,
        )
    t3 = time.perf_counter()

    l3_s, l4_s = _dispatch_list34(
        tree, l3_th, l4_th,
        lambda tb, po, ps: _run_2d_box_pairs_p2p(
            is_helm, nd, pg, kr, ki, sc_r, sc_i, tree,
            tb, po, ps, qr, qi, dr, di, out_r, out_i,
        ),
        lambda tb, po, ps: _b2_eval(0, tb, po, ps, mp_r, mp_i),
        lambda tb, po, ps: _b2_src(1, tb, po, ps, lc_r, lc_i),
    )
    t5 = time.perf_counter()
    for lv in range(2, tree.max_depth):
        _run_shift_level(lv, is_l2l=True)
    t6 = time.perf_counter()
    if tree.n_leaves > 0:
        _b2_eval(
            1, leaf_b, np.arange(tree.n_leaves + 1, dtype=np.int64), leaf_b,
            lc_r, lc_i,
        )
    return t1 - t0, t2 - t1, t3 - t2, l3_s, l4_s, t6 - t5, time.perf_counter() - t6


def _run_helm3d_m2l_axis_loopty(
    ax: int, nd: int, inv_h: float, ops_h: Any, entry: tuple[np.ndarray, ...],
    mp_re: np.ndarray, mp_im: np.ndarray, loc_re: np.ndarray, loc_im: np.ndarray,
) -> None:
    """Execute one 3D Helmholtz M2L axis-pair using polyhedral Loopty kernels."""
    from loopty import Rows

    act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
    n_act_s, n_act_t = int(act_s.size), int(act_t.size)
    if n_act_s == 0 or n_act_t == 0:
        return
    n_sh, n_exp = int(ops_h.n_sh), int(ops_h.mode_counts[ax])
    ring_modes = Rows(
        np.arange(n_exp, dtype=np.int32), offsets=_i64(ops_h.ring_starts[ax])
    )
    pos_o, neg_o = _i64(ps), _i64(ns_a)
    rows_e2e = (
        Rows(np.ascontiguousarray(psi, np.int32), offsets=pos_o),
        Rows(np.ascontiguousarray(pci, np.int32), offsets=pos_o),
        Rows(np.ascontiguousarray(nsi, np.int32), offsets=neg_o),
        Rows(np.ascontiguousarray(nci, np.int32), offsets=neg_o),
    )
    kn_m2e = _get_classical_native_kernel("fmm3d_helm_m2e", parallel=n_act_s >= 16)
    kn_e2e = _get_classical_native_kernel("fmm3d_helm_e2e", parallel=n_act_t >= 16)
    kn_e2l = _get_classical_native_kernel("fmm3d_helm_e2l", parallel=n_act_t >= 16)

    w_col = w_fwd = w_bwd = kn_ws = kn_wt = None
    if ax != 0:
        w_col, w_vals = _pack_wigner_rows(
            ops_h.deg_meta,
            ops_h.w_z2y if ax == 1 else ops_h.w_z2x,
            ops_h.w_y2z if ax == 1 else ops_h.w_x2z,
        )
        w_fwd, w_bwd = w_vals[0], w_vals[1]
        kn_ws = _get_classical_native_kernel(
            "fmm3d_real_wrot_nd", parallel=n_act_s >= 32
        )
        kn_wt = _get_classical_native_kernel(
            "fmm3d_real_wrot_nd", parallel=n_act_t >= 32
        )

    def _wrot_pair(
        kn_w: Any, w_r: Any, ar: np.ndarray, ai: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        n_b = int(ar.shape[0])
        n_pad = ((n_b + 3) // 4) * 4
        in_w = _pack_w4(np.stack((ar, ai), axis=1), n_pad)
        out_w = np.empty_like(in_w)
        kn_w(w_r, w_col, in_w, out_w)
        unp = _unpack_w4(out_w, 2, n_pad, n_b)
        return _f64(unp[:, 0, :]), _f64(unp[:, 1, :])

    ep_r, ep_i, en_r, en_i = (np.empty((n_act_s, 2, n_exp)) for _ in range(4))
    ap_r, ap_i, an_r, an_i = (np.empty((n_act_t, 2, n_exp)) for _ in range(4))
    lt_r, lt_i = np.empty((n_act_t, n_sh)), np.empty((n_act_t, n_sh))
    c0, c1 = 2 * ax, 2 * ax + 1
    for d in range(nd):
        sr, si = _f64(mp_re[act_s, d]), _f64(mp_im[act_s, d])
        if ax != 0:
            sr, si = _wrot_pair(kn_ws, w_fwd, sr, si)
        kn_m2e(
            sr, si, ops_h.rad_even_re, ops_h.rad_even_im, ops_h.rad_even_col,
            ops_h.rad_odd_re, ops_h.rad_odd_im, ops_h.rad_odd_col, ring_modes,
            ops_h.az_even[ax], ops_h.az_odd[ax], ep_r, ep_i, en_r, en_i,
        )
        kn_e2e(
            ep_r, ep_i, en_r, en_i,
            ops_h.shift_pos_re[c0], ops_h.shift_pos_im[c0],
            ops_h.shift_neg_re[c0], ops_h.shift_neg_im[c0],
            ops_h.shift_pos_re[c1], ops_h.shift_pos_im[c1],
            ops_h.shift_neg_re[c1], ops_h.shift_neg_im[c1],
            *rows_e2e, ap_r, ap_i, an_r, an_i,
        )
        kn_e2l(
            ap_r, ap_i, an_r, an_i, ring_modes, ops_h.az_even[ax], ops_h.az_odd[ax],
            ops_h.az_w_re[ax], ops_h.az_w_im[ax], ops_h.rad_e2l_re, ops_h.rad_e2l_im,
            ops_h.sh_to_ch, ops_h.sh_z_par, inv_h, lt_r, lt_i,
        )
        lr_u, li_u = (
            _wrot_pair(kn_wt, w_bwd, lt_r, lt_i) if ax != 0 else (lt_r, lt_i)
        )
        loc_re[act_t, d] += lr_u
        loc_im[act_t, d] += li_u


def _unpack_scalar_out(
    out_r: np.ndarray, out_i: np.ndarray | None, dim: int, pg: int, is_helm: bool
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Unpack ``(nd, 6|10, n_tgt)`` real/imag buffers into ``(pot, grad, hess)``."""
    g_end = 1 + dim
    h_end = g_end + (3 if dim == 2 else 6)
    comb = (
        (lambda s: out_r[:, s, :] + 1j * out_i[:, s, :])
        if (is_helm and out_i is not None)
        else (lambda s: np.ascontiguousarray(out_r[:, s, :]))
    )
    return (
        comb(0), None if pg == 1 else comb(slice(1, g_end)),
        None if pg < 3 else comb(slice(g_end, h_end)),
    )


def _evaluate_c_impl(
    self: Any, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    nd: int, order: int, pg: int, list3_p2p_threshold: int | None,
    list4_p2p_threshold: int | None, skip_list1: bool,
    eval_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
    """Execute all stages via 100% checked Loopty AOT / Native-C kernels."""
    aot_lib, tree = _get_classical_aot_lib(), self.tree
    is_helm = self.kernel == "helmholtz"
    tol_use = float(self.tol if eval_tol is None else eval_tol)
    qr = None if q_soa is None else _f64(np.real(q_soa))
    qi = None if (q_soa is None or not is_helm) else _f64(np.imag(q_soa))
    dr = None if d_soa is None else _f64(np.real(d_soa))
    di = None if (d_soa is None or not is_helm) else _f64(np.imag(d_soa))
    kr = float(self.helmholtz_k.real) if is_helm else float(self.kappa)
    ki = float(self.helmholtz_k.imag) if is_helm else 0.0
    has_far = (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    )

    if self.dim == 2:
        sc_r, sc_i = float(self.scale.real), float(self.scale.imag)
        if self.kernel == "laplace":
            pot = np.zeros((nd, tree.n_tgt))
            grad = np.zeros((nd, 2, tree.n_tgt)) if pg >= 2 else None
            hess = np.zeros((nd, 3, tree.n_tgt)) if pg == 3 else None
            near_s = 0.0
            if not skip_list1:
                tn0 = time.perf_counter()
                _run_list1_scalar_loopty(
                    2, tree, q_soa, d_soa, pot_r=pot, grad_r=grad, hess_r=hess,
                    scale=sc_r,
                )
                near_s = time.perf_counter() - tn0
            if not has_far:
                return pot, grad, hess, (0.0,) * 7 + (near_s,)
            far_t = _eval_lap2d_far_loopty(
                tree, q_soa, d_soa, order=order, scale=sc_r, pg=pg,
                pot=pot, grad=grad, hess=hess,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            return pot, grad, hess, (*far_t, near_s)
        dflt2 = max(8, order // 2)
        l3_th = dflt2 if list3_p2p_threshold is None else int(list3_p2p_threshold)
        l4_th = dflt2 if list4_p2p_threshold is None else int(list4_p2p_threshold)
        out_r = np.zeros((nd, 6, tree.n_tgt))
        out_i = np.zeros((nd, 6, tree.n_tgt)) if is_helm else None
        near_s = 0.0
        if not skip_list1:
            tn0 = time.perf_counter()
            _, (l1_tb, l1_of, l1_sr) = _split_csr_pairs(
                tree.leaf_boxes, tree.list1_offsets, tree.list1_boxes
            )
            _run_2d_box_pairs_p2p(
                is_helm, nd, pg, kr, ki, sc_r, sc_i,
                tree, l1_tb, l1_of, l1_sr, qr, qi, dr, di, out_r, out_i,
            )
            near_s = time.perf_counter() - tn0
        if not has_far:
            return (
                *_unpack_scalar_out(out_r, out_i, 2, pg, is_helm),
                (0.0,) * 7 + (near_s,),
            )
        far_t = _eval_bessel2d_far_loopty(
            aot_lib, tree, is_helm=is_helm, order=order, nd=nd,
            pg=pg, kr=kr, ki=ki, sc_r=sc_r, sc_i=sc_i,
            l3_th=l3_th, l4_th=l4_th, qr=qr, qi=qi, dr=dr, di=di,
            out_r=out_r, out_i=out_i,
        )
        return *_unpack_scalar_out(out_r, out_i, 2, pg, is_helm), (*far_t, near_s)

    n_sh = (order + 1) ** 2
    pde_kind = 2 if is_helm else (1 if self.kappa > 0.0 else 0)
    sc = float(self.scale.real)
    dflt3 = max(16, n_sh // 4)
    l3_th = dflt3 if list3_p2p_threshold is None else int(list3_p2p_threshold)
    l4_th = dflt3 if list4_p2p_threshold is None else int(list4_p2p_threshold)
    out_r = np.zeros((nd, 10, tree.n_tgt))
    out_i = np.zeros((nd, 10, tree.n_tgt)) if is_helm else None
    near_s = 0.0

    def _run_3d_p2p(plan_p2p: Any) -> None:
        if plan_p2p.has_pairs:
            _run_list1_scalar_loopty(
                3, tree, qr, dr, pot_r=out_r[:, 0, :], grad_r=out_r[:, 1:4, :],
                hess_r=out_r[:, 4:10, :], scale=sc, is_yukawa=(pde_kind == 1),
                kappa=self.kappa, is_helm=is_helm, kr=kr, ki=ki, qi=qi, di=di,
                pot_i=out_i[:, 0, :] if (is_helm and out_i is not None) else None,
                grad_i=(
                    out_i[:, 1:4, :] if (is_helm and out_i is not None) else None
                ),
                hess_i=(
                    out_i[:, 4:10, :] if (is_helm and out_i is not None) else None
                ),
                plan=plan_p2p,
            )

    l1_plan = _get_list1_tile_plan(tree)
    if is_helm and l1_plan.is_all_to_all:
        assert out_i is not None
        if not skip_list1:
            tn0 = time.perf_counter()
            out_r[:], out_i[:] = _run_direct_cplx_tile(
                aot_lib.classical_direct_3d_helm_all_pg3_f64, 3, tree.src_soa,
                tree.tgt_soa, nd, 4, 10, _scalar_entries(qr, dr, 3),
                _scalar_entries(qi, di, 3), kr, ki, sc,
            )
            near_s = time.perf_counter() - tn0
        return *_unpack_scalar_out(out_r, out_i, 3, pg, True), (0.0,) * 7 + (near_s,)
    if not skip_list1:
        tn0 = time.perf_counter()
        _run_3d_p2p(l1_plan)
        near_s = time.perf_counter() - tn0
    if not has_far:
        return (
            *_unpack_scalar_out(out_r, out_i, 3, pg, is_helm),
            (0.0,) * 7 + (near_s,),
        )

    coeff_bytes = (4 if is_helm else 2) * tree.n_boxes * nd * n_sh * 8
    if coeff_bytes > self.config.max_memory_bytes:
        raise MemoryError(
            f"3D expansion buffers ({coeff_bytes} B) exceed "
            f"max_memory_bytes={self.config.max_memory_bytes}"
        )

    a_nm, b_nm, sec_c, sub_c = _schmidt_recurrence_tables(order)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(order)
    sh_tbls = (
        _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
        _i64(ox), _i64(cx_d), _f64(vx), _i64(oy), _i64(cy_d), _f64(vy),
        _i64(oz), _i64(cz_d), _f64(vz),
    )
    h_lvl = np.array([
        tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ])
    leaf_b, lvl_i64 = _i64(tree.leaf_boxes), _i64(tree.level)
    cen_f = _f64(tree.centers.ravel())
    s_s, s_e = _i64(tree.src_start), _i64(tree.src_end)
    t_s, t_e = _i64(tree.tgt_start), _i64(tree.tgt_end)
    sx, sy, sz = (_f64(tree.src_soa[a]) for a in range(3))
    tx, ty, tz = (_f64(tree.tgt_soa[a]) for a in range(3))
    mp_r, loc_r = (np.zeros((tree.n_boxes, nd, n_sh)) for _ in range(2))
    mp_i = np.zeros((tree.n_boxes, nd, n_sh)) if is_helm else None
    loc_i = np.zeros((tree.n_boxes, nd, n_sh)) if is_helm else None
    ws_real = (
        None if is_helm
        else _get_fmm3d_far_workspace_impl(self, order, nd, tol=tol_use)
    )
    sh_kw = {
        "a_nm": sh_tbls[0], "b_nm": sh_tbls[1], "sec_c": sh_tbls[2],
        "sub_c": sh_tbls[3], "dx_o": sh_tbls[4], "dx_c": sh_tbls[5],
        "dx_v": sh_tbls[6], "dy_o": sh_tbls[7], "dy_c": sh_tbls[8],
        "dy_v": sh_tbls[9], "dz_o": sh_tbls[10], "dz_c": sh_tbls[11],
        "dz_v": sh_tbls[12],
    }
    f3_src_opt = {
        "qr": None if qr is None else _f64_1d(qr),
        "qi": None if qi is None else _f64_1d(qi),
        "dr": None if dr is None else _f64_1d(dr),
        "di": None if di is None else _f64_1d(di),
    }
    f3_src_fn = _get_classical_lir_stage(
        "fmm3d_src",
        **{k: (None if v is None else True) for k, v in f3_src_opt.items()},
        out_i=True if is_helm else None,
    )
    f3_eval_fn = _get_classical_lir_stage(
        "fmm3d_eval",
        c_i=True if is_helm else None,
        out_i=True if is_helm else None,
    )

    def _f3_src(
        is_p2l: int, tb: np.ndarray, po: np.ndarray, ps: np.ndarray,
        dst_r: np.ndarray, dst_i: np.ndarray | None,
    ) -> None:
        kw_oi = {} if dst_i is None else {"out_i": dst_i.ravel()}
        f3_src_fn(
            pde_kind=pde_kind, is_p2l=is_p2l, p=order, nd=nd, kr=kr, ki=ki,
            n_tbox=int(tb.size), n_src=tree.n_src, tgt_boxes=tb, level=lvl_i64,
            h_lvl=h_lvl, centers=cen_f, src_start=s_s, src_end=s_e,
            pair_offs=po, pair_src=ps, sx=sx, sy=sy, sz=sz, **sh_kw,
            ws=np.empty(int(tb.size) * 4 * n_sh), out_r=dst_r.ravel(),
            **{k: v for k, v in f3_src_opt.items() if v is not None}, **kw_oi,
        )

    def _f3_eval(
        is_loc: int, tb: np.ndarray, po: np.ndarray, ps: np.ndarray,
        cr: np.ndarray, ci: np.ndarray | None,
    ) -> None:
        kw_c = {}
        if ci is not None:
            kw_c["c_i"] = ci.ravel()
        if out_i is not None:
            kw_c["out_i"] = out_i.ravel()
        f3_eval_fn(
            pde_kind=pde_kind, is_local=is_loc, p=order, nd=nd, pg=pg,
            kr=kr, ki=ki, scale=sc, n_tbox=int(tb.size), n_tgt=tree.n_tgt,
            tgt_boxes=tb, level=lvl_i64, h_lvl=h_lvl, centers=cen_f,
            tgt_start=t_s, tgt_end=t_e, pair_offs=po, pair_src=ps,
            tx=tx, ty=ty, tz=tz, c_r=cr.ravel(), **sh_kw,
            ws=np.empty(int(tb.size) * 10 * n_sh), out_r=out_r.ravel(), **kw_c,
        )

    t0 = time.perf_counter()
    if tree.n_leaves > 0:
        _f3_src(
            0, leaf_b, np.arange(tree.n_leaves + 1, dtype=np.int64), leaf_b,
            mp_r, mp_i,
        )
    t1 = time.perf_counter()

    def _run_helm_shift(*, is_l2l: bool) -> None:
        assert mp_i is not None and loc_i is not None
        sgn_tbl, wh_m2m, wh_l2l, par_mask = _helm3d_wh_tables(order)
        lvs = (
            range(2, tree.max_depth) if is_l2l else range(tree.max_depth - 1, 1, -1)
        )
        for lv in lvs:
            sel = _active_parents_and_children(
                tree, int(tree.level_box_starts[lv]),
                int(tree.level_box_starts[lv + 1]), is_src=not is_l2l,
            )
            if sel is None:
                continue
            par_b, ch_safe, has_c = sel
            kh_c = self.helmholtz_k * (tree.root_extent / float(1 << (lv + 1)))
            t_re, t_im = _build_octant_m2m_helm3d_cached(
                order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            ap_a, vc = par_b.astype(np.intp), ch_safe[has_c].astype(np.intp)
            ch_r, ch_i = (np.zeros((par_b.size, 8, nd, n_sh)) for _ in range(2))
            if is_l2l:
                aot_lib.classical_fmm3d_helm_l2l_f64(
                    _f64(loc_r[ap_a]), _f64(loc_i[ap_a]), sgn_tbl, wh_l2l,
                    par_mask, _f64(t_re), _f64(t_im), ch_r, ch_i,
                )
                loc_r[vc] += ch_r[has_c]
                loc_i[vc] += ch_i[has_c]
            else:
                ch_r[has_c], ch_i[has_c] = mp_r[vc], mp_i[vc]
                op_r, op_i = (np.zeros((par_b.size, nd, n_sh)) for _ in range(2))
                aot_lib.classical_fmm3d_helm_m2m_f64(
                    ch_r, ch_i, sgn_tbl, wh_m2m, par_mask,
                    _f64(t_re), _f64(t_im), op_r, op_i,
                )
                mp_r[ap_a] += op_r
                mp_i[ap_a] += op_i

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
    t2 = time.perf_counter()

    if is_helm:
        assert (
            self._cone_plans_3d is not None
            and mp_i is not None and loc_i is not None
        )
        for plan in self._cone_plans_3d:
            h_lv = tree.root_extent / float(1 << plan.level)
            kh_lv = self.helmholtz_k * h_lv
            ops_h = _build_m2l_3d_helm_ops_cached(
                order, float(f"{kh_lv.real:.12g}"), float(f"{kh_lv.imag:.12g}"),
                tol_use,
            )
            for ax in range(3):
                if plan.axes[ax] is not None:
                    _run_helm3d_m2l_axis_loopty(
                        ax, nd, 1.0 / h_lv, ops_h, plan.axes[ax],
                        mp_r, mp_i, loc_r, loc_i,
                    )
    elif ws_real is not None:
        for step in ws_real["m2l_steps"]:
            _exec_real_m2l_step(step, nd, mp_r, loc_r)
    t3 = time.perf_counter()

    l3_s, l4_s = _dispatch_list34(
        tree, l3_th, l4_th,
        lambda tb, po, ps: _run_3d_p2p(
            _build_tile_plan_from_pairs(tree, tb, po, ps)
        ),
        lambda tb, po, ps: _f3_eval(0, tb, po, ps, mp_r, mp_i),
        lambda tb, po, ps: _f3_src(1, tb, po, ps, loc_r, loc_i),
    )
    t5 = time.perf_counter()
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
    t6 = time.perf_counter()
    if tree.n_leaves > 0:
        _f3_eval(
            1, leaf_b, np.arange(tree.n_leaves + 1, dtype=np.int64), leaf_b,
            loc_r, loc_i,
        )
    st = (t1 - t0, t2 - t1, t3 - t2, l3_s, l4_s, t6 - t5, time.perf_counter() - t6,
          near_s)
    return *_unpack_scalar_out(out_r, out_i, 3, pg, is_helm), st
