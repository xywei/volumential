# SPDX-License-Identifier: MIT
"""Native Loopty 2D Laplace and 2D Yukawa/Helmholtz FMM execution helpers."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm._operators import (
    _bessel2d_m2l_tables_cached,
    _bessel2d_m2m_l2l_tables_cached,
    _lap2d_m2l_tables_cached,
    _lap2d_m2m_l2l_tables_cached,
    _lap2d_order_vectors,
)
from volumential.fmm.adaptive_native_fmm.direct import _split_2d_cplx_densities
from volumential.fmm.adaptive_native_fmm.runtime import (
    _bind_lap2d_unpadded_p2p,
    _ensure_i32_1d,
    _gather_leaf_into,
    _get_adaptive_aot_lib,
    _get_adaptive_kernels_mod,
    _scatter_leaf_add,
    _unpack_tiled_into_1d,
)
from volumential.tree.adaptive import AdaptiveTree


def _build_2d_quadrant_steps(
    tree: AdaptiveTree, *, upward: bool
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Build ``(level, quadrant, parent_boxes, child_boxes)`` for 2D M2M/L2L."""
    lv_range = (
        range(tree.max_depth - 1, 1, -1) if upward else range(2, tree.max_depth)
    )
    starts = tree.src_start if upward else tree.tgt_start
    ends = tree.src_end if upward else tree.tgt_end
    steps: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for lv in lv_range:
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        cands = np.arange(b0, b1, dtype=np.int32)
        p_boxes = cands[(tree.is_leaf[cands] == 0) & (ends[cands] > starts[cands])]
        if p_boxes.size == 0:
            continue
        for q in range(4):
            ch_q = tree.children[p_boxes, q]
            ok_q = ch_q >= 0
            if not np.any(ok_q):
                continue
            c_ok = ch_q[ok_q]
            has_p = ends[c_ok] > starts[c_ok]
            if np.any(has_p):
                steps.append((lv, q, p_boxes[ok_q][has_p], c_ok[has_p]))
    return steps


def _build_2d_level_l2_plans(
    tree: AdaptiveTree,
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute per-level List-2 active target boxes and 49-slot offsets."""
    plans: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if tree.list2_boxes.size == 0:
        return plans
    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0 or int(tree.list2_offsets[b1]) <= int(tree.list2_offsets[b0]):
            continue
        counts = np.diff(tree.list2_offsets[b0 : b1 + 1])
        act_rel = np.nonzero(counts > 0)[0]
        tboxes = np.ascontiguousarray(b0 + act_rel, dtype=np.int32)
        c_act = counts[act_rel]
        o_act = np.zeros(tboxes.size + 1, dtype=np.int64)
        np.cumsum(c_act, out=o_act[1:])
        sboxes = np.ascontiguousarray(
            np.concatenate(
                [
                    tree.list2_boxes[
                        int(tree.list2_offsets[int(b)]) : int(
                            tree.list2_offsets[int(b) + 1]
                        )
                    ]
                    for b in tboxes
                ]
            ),
            dtype=np.int32,
        )
        dxy = tree.coords_int[np.repeat(tboxes, c_act)] - tree.coords_int[sboxes]
        slots = np.ascontiguousarray(
            (dxy[:, 0] + 3) * 7 + (dxy[:, 1] + 3), dtype=np.int32
        )
        plans.append((lv, tboxes, o_act, sboxes, slots))
    return plans


def _get_lap2d_workspace_impl(
    self: Any,
    order: int,
    has_chg: int,
    has_dip: int,
    pg: int,
    l3_th: int,
    l4_th: int,
) -> dict[str, Any]:
    """Build or return cached pre-bound 2D Laplace kernel workspace."""
    key = (int(order), int(has_chg), int(has_dip), int(pg), int(l3_th), int(l4_th))
    cached = self._lap2d_ws_cache.get(key)
    if cached is not None:
        return cached
    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    tree = self.tree
    assert self._tile_plan is not None
    plan = self._tile_plan
    l34 = self._get_l34_plan(l3_th, l4_th)
    sc, p1 = float(self.scale.real), order + 1

    inv_k, k_rev, alt_l, inv_k_alt = _lap2d_order_vectors(order)
    m2m_r, m2m_i, l2l_r, l2l_i = _lap2d_m2m_l2l_tables_cached(order)
    m2l_r, m2l_i = _lap2d_m2l_tables_cached(order)
    m2m_r_t = tuple(np.ascontiguousarray(m2m_r[q].T) for q in range(4))
    m2m_i_t = tuple(np.ascontiguousarray(m2m_i[q].T) for q in range(4))
    l2l_r_t = tuple(np.ascontiguousarray(l2l_r[q].T) for q in range(4))
    l2l_i_t = tuple(np.ascontiguousarray(l2l_i[q].T) for q in range(4))

    src_lp, tgt_lp = plan.src_leaf_plan, plan.tgt_leaf_plan
    ns_v, nt_v = int(src_lp.offsets[-1]), int(tgt_lp.offsets[-1])
    sx_v, sy_v = (np.empty(ns_v, dtype=np.float64) for _ in range(2))
    tx_v, ty_v = (np.empty(nt_v, dtype=np.float64) for _ in range(2))
    if sx_v.size > 0:
        _gather_leaf_into(sx_v, tree.src_soa[0], src_lp)
        _gather_leaf_into(sy_v, tree.src_soa[1], src_lp)
    if tx_v.size > 0:
        _gather_leaf_into(tx_v, tree.tgt_soa[0], tgt_lp)
        _gather_leaf_into(ty_v, tree.tgt_soa[1], tgt_lp)
    src_offs_i64 = np.ascontiguousarray(src_lp.offsets, dtype=np.int64)
    tgt_offs_i64 = np.ascontiguousarray(tgt_lp.offsets, dtype=np.int64)

    mp_re, mp_im, lc_re, lc_im = (
        np.zeros((tree.n_boxes, p1), dtype=np.float64) for _ in range(4)
    )
    q_src, dx_src, dy_src = (np.zeros_like(sx_v) for _ in range(3))
    q_t, dx_t, dy_t = (np.zeros_like(plan.stile_valid) for _ in range(3))
    pot_t, gx_t, gy_t = (
        np.zeros((plan.n_ttiles, 16), dtype=np.float64) for _ in range(3)
    )
    pot_v, gx_v, gy_v = (np.zeros_like(tx_v) for _ in range(3))
    w_chg, w_dip = float(bool(has_chg)), float(bool(has_dip))

    def _bind_p2p(pairs: list[tuple[int, list[int]]]) -> Any:
        if not pairs:
            return None
        return _bind_lap2d_unpadded_p2p(
            tree, pairs, scale=sc, has_chg=bool(has_chg), has_dip=bool(has_dip)
        )

    b_l1 = _bind_p2p([
        (
            int(b),
            tree.list1_boxes[
                int(tree.list1_offsets[int(b)]) : int(tree.list1_offsets[int(b) + 1])
            ].tolist(),
        )
        for b in tgt_lp.leaf_boxes
    ])

    b_p2m = None
    if src_lp.leaf_boxes.size > 0:
        b_p2m = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_p2m", "<f8", parallel=src_lp.leaf_boxes.size >= 32
        ).bind(
            src_lp.leaf_boxes, src_lp.cx, src_lp.cy, src_lp.inv_r,
            Rows(sx_v, offsets=src_offs_i64), Rows(sy_v, offsets=src_offs_i64),
            Rows(q_src, offsets=src_offs_i64), Rows(dx_src, offsets=src_offs_i64),
            Rows(dy_src, offsets=src_offs_i64), inv_k, w_chg, w_dip, mp_re, mp_im,
        )

    m2m_steps = _build_2d_quadrant_steps(tree, upward=True)
    l2l_steps = _build_2d_quadrant_steps(tree, upward=False)
    m2l_levels = [
        (
            math.log(tree.root_extent / float(1 << lv)),
            tboxes,
            o_act[:-1],
            sboxes,
            af_k.native_c_adaptive_fmm_kernel(
                "bessel2d_m2l_level", "<f8", parallel=tboxes.size >= 32
            ).bind(
                tboxes, Rows(sboxes, offsets=o_act), Rows(slots, offsets=o_act),
                m2l_r, m2l_i, mp_re, mp_im, lc_re, lc_im,
            ),
        )
        for lv, tboxes, o_act, sboxes, slots in _build_2d_level_l2_plans(tree)
    ]

    b_l3_m2p = None
    if l34.l3_has_m2p:
        l3_rows = Rows(
            l34.l3_m2p_sboxes,
            offsets=np.ascontiguousarray(l34.l3_m2p_offs, dtype=np.int64),
        )
        b_l3_m2p = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_list3_m2p", "<f8", parallel=l34.l3_m2p_sboxes.size >= 32
        ).bind(
            plan.tx_t, plan.ty_t, l3_rows, plan.box_cx, plan.box_cy, plan.box_r,
            mp_re, mp_im, k_rev, sc, pot_t, gx_t, gy_t,
        )

    l3_p2p_pairs = [
        (int(b), s_list)
        for b in (tgt_lp.leaf_boxes if l34.l3_has_p2p else ())
        if (
            s_list := [
                int(sb)
                for sb in tree.list3_boxes[
                    int(tree.list3_offsets[int(b)]) : int(
                        tree.list3_offsets[int(b) + 1]
                    )
                ]
                if 0 < int(tree.src_end[int(sb)] - tree.src_start[int(sb)]) <= l3_th
            ]
        )
    ]
    b_l3_p2p = _bind_p2p(l3_p2p_pairs)

    b_l4_p2l = None
    if l34.l4_has_p2l:
        l4_rows = Rows(
            l34.l4_p2l_stiles,
            offsets=np.ascontiguousarray(l34.l4_p2l_offs, dtype=np.int64),
        )
        b_l4_p2l = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_list4_p2l", "<f8", parallel=l34.l4_p2l_tboxes.size >= 32
        ).bind(
            l34.l4_p2l_tboxes, l34.l4_p2l_cx, l34.l4_p2l_cy, l34.l4_p2l_r, l4_rows,
            plan.sx_t, plan.sy_t, q_t, dx_t, dy_t, alt_l, inv_k_alt, w_chg, w_dip,
            lc_re, lc_im,
        )

    l4_p2p_pairs = [
        (
            b,
            tree.list4_boxes[
                int(tree.list4_offsets[b]) : int(tree.list4_offsets[b + 1])
            ].tolist(),
        )
        for b in (range(tree.n_boxes) if l34.l4_has_p2p else ())
        if int(tree.list4_offsets[b + 1]) > int(tree.list4_offsets[b])
        and int(tree.is_leaf[b])
        and 0 < int(tree.tgt_end[b] - tree.tgt_start[b]) <= l4_th
    ]
    b_l4_p2p = _bind_p2p(l4_p2p_pairs)

    b_l2p = None
    if tgt_lp.leaf_boxes.size > 0:
        b_l2p = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_l2p", "<f8", parallel=tgt_lp.leaf_boxes.size >= 32
        ).bind(
            tgt_lp.leaf_boxes, tgt_lp.cx, tgt_lp.cy, tgt_lp.inv_r,
            Rows(tx_v, offsets=tgt_offs_i64), Rows(ty_v, offsets=tgt_offs_i64),
            lc_re, lc_im, k_rev, sc, Rows(pot_v, offsets=tgt_offs_i64),
            Rows(gx_v, offsets=tgt_offs_i64), Rows(gy_v, offsets=tgt_offs_i64),
        )

    ws: dict[str, Any] = {
        "l34": l34, "mp_re": mp_re, "mp_im": mp_im, "lc_re": lc_re, "lc_im": lc_im,
        "q_src": q_src, "dx_src": dx_src, "dy_src": dy_src, "q_t": q_t, "dx_t": dx_t,
        "dy_t": dy_t, "pot_t": pot_t, "gx_t": gx_t, "gy_t": gy_t, "pot_v": pot_v,
        "gx_v": gx_v, "gy_v": gy_v, "b_l1": b_l1, "b_p2m": b_p2m,
        "m2m_steps": m2m_steps, "m2m_r_t": m2m_r_t, "m2m_i_t": m2m_i_t,
        "m2l_levels": m2l_levels, "b_l3_m2p": b_l3_m2p, "b_l3_p2p": b_l3_p2p,
        "b_l4_p2l": b_l4_p2l, "b_l4_p2p": b_l4_p2p, "l2l_steps": l2l_steps,
        "l2l_r_t": l2l_r_t, "l2l_i_t": l2l_i_t, "b_l2p": b_l2p,
    }
    self._lap2d_ws_cache[key] = ws
    return ws


def _evaluate_lap2d_c_impl(
    self: Any,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    nd: int,
    order: int,
    pg: int,
    l3_th: int,
    l4_th: int,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
    """Execute 2D Laplace adaptive FMM via pre-bound Loopty Native-C kernels."""
    tree = self.tree
    assert self._tile_plan is not None
    plan = self._tile_plan
    ws = _get_lap2d_workspace_impl(
        self, order, int(q_soa is not None), int(d_soa is not None), pg, l3_th, l4_th
    )
    l34, src_lp, tgt_lp = ws["l34"], plan.src_leaf_plan, plan.tgt_leaf_plan

    pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
    grad = np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg == 2 else None
    near_s = p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0
    mp_re, mp_im, lc_re, lc_im = ws["mp_re"], ws["mp_im"], ws["lc_re"], ws["lc_im"]
    pot_t, gx_t, gy_t = ws["pot_t"], ws["gx_t"], ws["gy_t"]
    pot_v, gx_v, gy_v = ws["pot_v"], ws["gx_v"], ws["gy_v"]
    has_far = (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    )

    def _run_unpadded(p2p_ws: dict[str, Any], d_idx: int) -> None:
        s_idx = p2p_ws["src_idx"]
        if q_soa is not None:
            p2p_ws["q_v"][:] = q_soa[d_idx][s_idx]
        if d_soa is not None:
            p2p_ws["dx_v"][:] = d_soa[d_idx, 0][s_idx]
            p2p_ws["dy_v"][:] = d_soa[d_idx, 1][s_idx]
        for k in ("pot_v", "gx_v", "gy_v"):
            p2p_ws[k].fill(0.0)
        p2p_ws["bound"]()
        t_idx = p2p_ws["tgt_idx"]
        pot[d_idx, t_idx] += p2p_ws["pot_v"]
        if pg == 2 and grad is not None:
            grad[d_idx, 0, t_idx] += p2p_ws["gx_v"]
            grad[d_idx, 1, t_idx] += p2p_ws["gy_v"]

    for d in range(nd):
        if q_soa is not None:
            if l34.l4_has_p2l:
                np.multiply(
                    q_soa[d][plan.stile_src_idx], plan.stile_valid, out=ws["q_t"]
                )
            _gather_leaf_into(ws["q_src"], q_soa[d], src_lp)
        if d_soa is not None:
            for ax, tk, sk in ((0, "dx_t", "dx_src"), (1, "dy_t", "dy_src")):
                if l34.l4_has_p2l:
                    np.multiply(
                        d_soa[d, ax][plan.stile_src_idx], plan.stile_valid,
                        out=ws[tk],
                    )
                _gather_leaf_into(ws[sk], d_soa[d, ax], src_lp)
        for buf in (
            pot_t, gx_t, gy_t, mp_re, mp_im, lc_re, lc_im, pot_v, gx_v, gy_v,
        ):
            buf.fill(0.0)

        t0 = time.perf_counter()
        if ws["b_l1"] is not None:
            _run_unpadded(ws["b_l1"], d)
        near_s += time.perf_counter() - t0
        if not has_far:
            continue

        t0 = time.perf_counter()
        if ws["b_p2m"] is not None:
            ws["b_p2m"]()
        p2m_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        for _lv, q, p_q, c_q in ws["m2m_steps"]:
            in_r, in_i = mp_re[c_q], mp_im[c_q]
            mp_re[p_q] += in_r @ ws["m2m_r_t"][q] - in_i @ ws["m2m_i_t"][q]
            mp_im[p_q] += in_r @ ws["m2m_i_t"][q] + in_i @ ws["m2m_r_t"][q]
        m2m_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        for log_h, tboxes, o_starts, sboxes, b_m2l in ws["m2l_levels"]:
            b_m2l()
            lc_re[tboxes, 0] += log_h * np.add.reduceat(mp_re[sboxes, 0], o_starts)
        m2l_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        if ws["b_l3_m2p"] is not None:
            ws["b_l3_m2p"]()
        if ws["b_l3_p2p"] is not None:
            _run_unpadded(ws["b_l3_p2p"], d)
        list3_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        if ws["b_l4_p2l"] is not None:
            ws["b_l4_p2l"]()
        if ws["b_l4_p2p"] is not None:
            _run_unpadded(ws["b_l4_p2p"], d)
        list4_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        for _lv, q, p_q, c_q in ws["l2l_steps"]:
            in_r, in_i = lc_re[p_q], lc_im[p_q]
            lc_re[c_q] += in_r @ ws["l2l_r_t"][q] - in_i @ ws["l2l_i_t"][q]
            lc_im[c_q] += in_r @ ws["l2l_i_t"][q] + in_i @ ws["l2l_r_t"][q]
        l2l_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        if ws["b_l2p"] is not None:
            ws["b_l2p"]()
        _unpack_tiled_into_1d(pot[d], pot_t, plan)
        _scatter_leaf_add(pot[d], pot_v, tgt_lp)
        if pg == 2 and grad is not None:
            for ax, gt, gv in ((0, gx_t, gx_v), (1, gy_t, gy_v)):
                _unpack_tiled_into_1d(grad[d, ax], gt, plan)
                _scatter_leaf_add(grad[d, ax], gv, tgt_lp)
        l2p_s += time.perf_counter() - t0

    return pot, grad, (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s)


def _evaluate_bessel2d_c_impl(
    self: Any,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    nd: int,
    order: int,
    pg: int,
    l3_th: int,
    l4_th: int,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
    """Execute 2D Yukawa/Helmholtz FMM via Loopty AOT + LIR StageBundle."""
    from loopty import Rows

    lib, af_k, tree = _get_adaptive_aot_lib(), _get_adaptive_kernels_mod(), self.tree
    is_helm = self.kernel == "helmholtz"
    is_helm_i, has_chg, has_dip = (
        int(is_helm), int(q_soa is not None), int(d_soa is not None),
    )
    kr_val = float(self.helmholtz_k.real) if is_helm else float(self.kappa)
    ki_val = float(self.helmholtz_k.imag) if is_helm else 0.0
    sc_re, sc_im = (
        float(self.scale.real),
        (float(self.scale.imag) if is_helm else 0.0),
    )

    sx, sy = (
        np.ascontiguousarray(tree.src_soa[i], dtype=np.float64) for i in range(2)
    )
    tx, ty = (
        np.ascontiguousarray(tree.tgt_soa[i], dtype=np.float64) for i in range(2)
    )
    is_leaf_i32 = np.ascontiguousarray(tree.is_leaf, dtype=np.int32)
    n_m, kmag = 2 * order + 1, math.hypot(kr_val, ki_val)
    s_lvl = np.ascontiguousarray(
        [
            min(1.0, max(kmag * (0.5 * tree.root_extent / float(1 << lv)), 1.0e-12))
            for lv in range(tree.max_depth + 2)
        ],
        dtype=np.float64,
    )

    pot_r, pot_i = (
        np.zeros((nd, tree.n_tgt), dtype=np.float64),
        np.zeros((nd, tree.n_tgt), dtype=np.float64),
    )
    grad_r = np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg == 2 else None
    grad_i = np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg == 2 else None
    z_src = np.zeros(tree.n_src, dtype=np.float64)
    z_g0, z_g1, z_g2, z_g3 = (
        np.zeros(tree.n_tgt, dtype=np.float64) for _ in range(4)
    )
    l1_b, l3_b, l4_b = (
        _ensure_i32_1d(a)
        for a in (tree.list1_boxes, tree.list3_boxes, tree.list4_boxes)
    )

    bundle = af_k.get_adaptive_lir_bundle()
    k_cheb, h_quad = af_k.K_CHEB_TABLE, af_k.H_QUAD_TABLE
    st_l1, st_p2m = bundle["bessel2d_list1_p2p"], bundle["bessel2d_p2m"]
    st_l3, st_l4, st_l2p = (
        bundle["bessel2d_list3_m2p"], bundle["bessel2d_list4_p2l"],
        bundle["bessel2d_l2p"],
    )
    kn_m2l = af_k.native_c_adaptive_fmm_kernel("bessel2d_m2l_level", "<f8")
    trans_fns = (
        lib.adaptive_bessel2d_trans_q0, lib.adaptive_bessel2d_trans_q1,
        lib.adaptive_bessel2d_trans_q2, lib.adaptive_bessel2d_trans_q3,
    )
    lvl_l2_plans = _build_2d_level_l2_plans(tree)
    has_far = (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    )

    m2m_steps = _build_2d_quadrant_steps(tree, upward=True)
    l2l_steps = _build_2d_quadrant_steps(tree, upward=False)

    def _run_m2m_or_l2l(
        arr_re: np.ndarray, arr_im: np.ndarray, *, upward: bool
    ) -> None:
        steps = m2m_steps if upward else l2l_steps
        for lv, q, p_q, c_q in steps:
            m2m_r, m2m_i, l2l_r, l2l_i = _bessel2d_m2m_l2l_tables_cached(
                is_helm, order, kr_val, ki_val, float(s_lvl[lv]),
                float(s_lvl[lv + 1]), tree.root_extent / float(1 << (lv + 1)),
            )
            tr_r, tr_i = (m2m_r, m2m_i) if upward else (l2l_r, l2l_i)
            src_idx, dst_idx = (c_q, p_q) if upward else (p_q, c_q)
            in_r = np.ascontiguousarray(arr_re[src_idx], dtype=np.float64)
            in_i = np.ascontiguousarray(arr_im[src_idx], dtype=np.float64)
            out_r, out_i = np.empty_like(in_r), np.empty_like(in_i)
            trans_fns[q](in_r, in_i, tr_r, tr_i, out_r, out_i)
            arr_re[dst_idx] += out_r
            arr_im[dst_idx] += out_i

    near_s = p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0
    for d in range(nd):
        qr_d, qi_d, dxr_d, dxi_d, dyr_d, dyi_d = _split_2d_cplx_densities(
            q_soa, d_soa, d, is_helm, z_src
        )
        pr_d, pi_d = pot_r[d], pot_i[d]
        gxr_d = grad_r[d, 0] if grad_r is not None else z_g0
        gxi_d = grad_i[d, 0] if grad_i is not None else z_g1
        gyr_d = grad_r[d, 1] if grad_r is not None else z_g2
        gyi_d = grad_i[d, 1] if grad_i is not None else z_g3

        t0 = time.perf_counter()
        if tree.list1_boxes.size > 0:
            st_l1(
                is_helm_i, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                k_cheb, h_quad, tree.leaf_boxes, tree.src_start, tree.src_end,
                tree.tgt_start, tree.tgt_end, tree.list1_offsets, l1_b, sx, sy, tx,
                ty, qr_d, qi_d, dxr_d, dxi_d, dyr_d, dyi_d, pr_d, pi_d, gxr_d, gxi_d,
                gyr_d, gyi_d,
            )
        near_s += time.perf_counter() - t0
        if not has_far:
            continue

        mp_re, mp_im, lc_re, lc_im = (
            np.zeros((tree.n_boxes, n_m), dtype=np.float64) for _ in range(4)
        )
        t0 = time.perf_counter()
        st_p2m(
            is_helm_i, order, has_chg, has_dip, kr_val, ki_val, k_cheb, h_quad,
            tree.leaf_boxes, tree.level, tree.centers, s_lvl, tree.src_start,
            tree.src_end, sx, sy, qr_d, qi_d, dxr_d, dxi_d, dyr_d, dyi_d, mp_re,
            mp_im,
        )
        p2m_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        _run_m2m_or_l2l(mp_re, mp_im, upward=True)
        m2m_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        for lv, tboxes, o_act, sboxes, slots in lvl_l2_plans:
            m2l_r, m2l_i = _bessel2d_m2l_tables_cached(
                is_helm, order, kr_val, ki_val, float(s_lvl[lv]),
                tree.root_extent / float(1 << lv),
            )
            kn_m2l(
                tboxes, Rows(sboxes, offsets=o_act), Rows(slots, offsets=o_act),
                m2l_r, m2l_i, mp_re, mp_im, lc_re, lc_im,
            )
        m2l_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        if tree.list3_boxes.size > 0:
            st_l3(
                is_helm_i, order, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                l3_th, k_cheb, h_quad, tree.leaf_boxes, tree.level, tree.centers,
                s_lvl, tree.src_start, tree.src_end, tree.tgt_start, tree.tgt_end,
                tree.list3_offsets, l3_b, sx, sy, tx, ty, qr_d, qi_d, dxr_d, dxi_d,
                dyr_d, dyi_d, mp_re, mp_im, pr_d, pi_d, gxr_d, gxi_d, gyr_d, gyi_d,
            )
        list3_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        if tree.list4_boxes.size > 0:
            st_l4(
                is_helm_i, order, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                l4_th, k_cheb, h_quad, tree.level, is_leaf_i32, tree.centers, s_lvl,
                tree.src_start, tree.src_end, tree.tgt_start, tree.tgt_end,
                tree.list4_offsets, l4_b, sx, sy, tx, ty, qr_d, qi_d, dxr_d, dxi_d,
                dyr_d, dyi_d, lc_re, lc_im, pr_d, pi_d, gxr_d, gxi_d, gyr_d, gyi_d,
            )
        list4_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        _run_m2m_or_l2l(lc_re, lc_im, upward=False)
        l2l_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        st_l2p(
            is_helm_i, order, pg, kr_val, ki_val, sc_re, sc_im, k_cheb, h_quad,
            tree.leaf_boxes, tree.level, tree.centers, s_lvl, tree.tgt_start,
            tree.tgt_end, tx, ty, lc_re, lc_im, pr_d, pi_d, gxr_d, gxi_d, gyr_d,
            gyi_d,
        )
        l2p_s += time.perf_counter() - t0

    pot_out = (pot_r + 1j * pot_i) if is_helm else pot_r
    grad_out = None if pg == 1 else ((grad_r + 1j * grad_i) if is_helm else grad_r)  # type: ignore[operator]
    return (
        pot_out, grad_out,
        (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
    )
