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
from volumential.fmm.adaptive_native_fmm.runtime import (
    _bind_lap2d_unpadded_p2p,
    _ensure_i32_1d,
    _get_adaptive_aot_lib,
    _get_adaptive_kernels_mod,
    _unpack_tiled_into_1d,
)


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
    key = (
        int(order),
        int(has_chg),
        int(has_dip),
        int(pg),
        int(l3_th),
        int(l4_th),
    )
    cached = self._lap2d_ws_cache.get(key)
    if cached is not None:
        return cached

    from loopty import Rows

    af_k = _get_adaptive_kernels_mod()
    tree = self.tree
    assert self._tile_plan is not None
    plan = self._tile_plan
    l34 = self._get_l34_plan(l3_th, l4_th)
    sc = float(self.scale.real)
    p1 = order + 1

    inv_k, k_rev, alt_l, inv_k_alt = _lap2d_order_vectors(order)
    m2m_r, m2m_i, l2l_r, l2l_i = _lap2d_m2m_l2l_tables_cached(order)
    m2l_r, m2l_i = _lap2d_m2l_tables_cached(order)
    m2m_r_t = tuple(np.ascontiguousarray(m2m_r[q].T) for q in range(4))
    m2m_i_t = tuple(np.ascontiguousarray(m2m_i[q].T) for q in range(4))
    l2l_r_t = tuple(np.ascontiguousarray(l2l_r[q].T) for q in range(4))
    l2l_i_t = tuple(np.ascontiguousarray(l2l_i[q].T) for q in range(4))

    src_lp = plan.src_leaf_plan
    tgt_lp = plan.tgt_leaf_plan
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    if src_lp.is_contiguous:
        sx_v = np.ascontiguousarray(sx, dtype=np.float64)
        sy_v = np.ascontiguousarray(sy, dtype=np.float64)
    else:
        assert src_lp.gather_idx is not None
        sx_v = np.ascontiguousarray(sx[src_lp.gather_idx], dtype=np.float64)
        sy_v = np.ascontiguousarray(sy[src_lp.gather_idx], dtype=np.float64)
    if tgt_lp.is_contiguous:
        tx_v = np.ascontiguousarray(tx, dtype=np.float64)
        ty_v = np.ascontiguousarray(ty, dtype=np.float64)
    else:
        assert tgt_lp.gather_idx is not None
        tx_v = np.ascontiguousarray(tx[tgt_lp.gather_idx], dtype=np.float64)
        ty_v = np.ascontiguousarray(ty[tgt_lp.gather_idx], dtype=np.float64)

    src_offs_i64 = np.ascontiguousarray(src_lp.offsets, dtype=np.int64)
    tgt_offs_i64 = np.ascontiguousarray(tgt_lp.offsets, dtype=np.int64)
    sx_rows = Rows(sx_v, offsets=src_offs_i64)
    sy_rows = Rows(sy_v, offsets=src_offs_i64)
    tx_rows = Rows(tx_v, offsets=tgt_offs_i64)
    ty_rows = Rows(ty_v, offsets=tgt_offs_i64)

    mp_re = np.zeros((tree.n_boxes, p1), dtype=np.float64)
    mp_im = np.zeros((tree.n_boxes, p1), dtype=np.float64)
    lc_re = np.zeros((tree.n_boxes, p1), dtype=np.float64)
    lc_im = np.zeros((tree.n_boxes, p1), dtype=np.float64)

    q_src = np.zeros_like(sx_v)
    dx_src = np.zeros_like(sx_v)
    dy_src = np.zeros_like(sx_v)
    q_t = np.zeros_like(plan.stile_valid)
    dx_t = np.zeros_like(plan.stile_valid)
    dy_t = np.zeros_like(plan.stile_valid)
    pot_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    gx_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    gy_t = np.zeros((plan.n_ttiles, 16), dtype=np.float64)
    pot_v = np.zeros_like(tx_v)
    gx_v = np.zeros_like(tx_v)
    gy_v = np.zeros_like(tx_v)

    w_chg = 1.0 if has_chg else 0.0
    w_dip = 1.0 if has_dip else 0.0

    b_l1 = _bind_lap2d_unpadded_p2p(
        tree,
        [
            (
                int(b),
                [
                    int(tree.list1_boxes[k])
                    for k in range(
                        int(tree.list1_offsets[int(b)]),
                        int(tree.list1_offsets[int(b) + 1]),
                    )
                ],
            )
            for b in tgt_lp.leaf_boxes
        ],
        scale=sc,
        has_chg=bool(has_chg),
        has_dip=bool(has_dip),
    )

    b_p2m = None
    if src_lp.leaf_boxes.size > 0:
        kn_p2m = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_p2m", "<f8", parallel=src_lp.leaf_boxes.size >= 32
        )
        b_p2m = kn_p2m.bind(
            src_lp.leaf_boxes,
            src_lp.cx,
            src_lp.cy,
            src_lp.inv_r,
            sx_rows,
            sy_rows,
            Rows(q_src, offsets=src_offs_i64),
            Rows(dx_src, offsets=src_offs_i64),
            Rows(dy_src, offsets=src_offs_i64),
            inv_k,
            w_chg,
            w_dip,
            mp_re,
            mp_im,
        )

    m2m_steps: list[tuple[int, np.ndarray, np.ndarray]] = []
    for lv in range(tree.max_depth - 1, 1, -1):
        b0 = int(tree.level_box_starts[lv])
        b1 = int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        cands = np.arange(b0, b1, dtype=np.int32)
        p_boxes = cands[
            (tree.is_leaf[cands] == 0)
            & (tree.src_end[cands] > tree.src_start[cands])
        ]
        if p_boxes.size == 0:
            continue
        for q in range(4):
            ch_q = tree.children[p_boxes, q]
            ok_q = ch_q >= 0
            if not np.any(ok_q):
                continue
            c_ok = ch_q[ok_q]
            has_s = tree.src_end[c_ok] > tree.src_start[c_ok]
            if not np.any(has_s):
                continue
            m2m_steps.append((q, p_boxes[ok_q][has_s], c_ok[has_s]))

    l2l_steps: list[tuple[int, np.ndarray, np.ndarray]] = []
    for lv in range(2, tree.max_depth):
        b0 = int(tree.level_box_starts[lv])
        b1 = int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        cands = np.arange(b0, b1, dtype=np.int32)
        p_boxes = cands[
            (tree.is_leaf[cands] == 0)
            & (tree.tgt_end[cands] > tree.tgt_start[cands])
        ]
        if p_boxes.size == 0:
            continue
        for q in range(4):
            ch_q = tree.children[p_boxes, q]
            ok_q = ch_q >= 0
            if not np.any(ok_q):
                continue
            c_ok = ch_q[ok_q]
            has_t = tree.tgt_end[c_ok] > tree.tgt_start[c_ok]
            if not np.any(has_t):
                continue
            l2l_steps.append((q, p_boxes[ok_q][has_t], c_ok[has_t]))

    m2l_levels: list[
        tuple[float, np.ndarray, np.ndarray, np.ndarray, Any]
    ] = []
    if tree.list2_boxes.size > 0:
        for lv in range(2, tree.max_depth + 1):
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            offs_lv = tree.list2_offsets[b0 : b1 + 1]
            if int(offs_lv[-1]) <= int(offs_lv[0]):
                continue
            counts = np.diff(offs_lv)
            act_rel = np.nonzero(counts > 0)[0]
            tboxes = np.ascontiguousarray(b0 + act_rel, dtype=np.int32)
            c_act = counts[act_rel]
            o_act = np.zeros(tboxes.size + 1, dtype=np.int64)
            np.cumsum(c_act, out=o_act[1:])
            s_chunks = [
                tree.list2_boxes[
                    int(tree.list2_offsets[int(b)]) : int(
                        tree.list2_offsets[int(b) + 1]
                    )
                ]
                for b in tboxes
            ]
            sboxes = np.ascontiguousarray(
                np.concatenate(s_chunks), dtype=np.int32
            )
            t_rep = np.repeat(tboxes, c_act)
            dxy = tree.coords_int[t_rep] - tree.coords_int[sboxes]
            slots = np.ascontiguousarray(
                (dxy[:, 0] + 3) * 7 + (dxy[:, 1] + 3), dtype=np.int32
            )
            log_h = math.log(tree.root_extent / float(1 << lv))
            kn_m2l = af_k.native_c_adaptive_fmm_kernel(
                "bessel2d_m2l_level", "<f8", parallel=tboxes.size >= 32
            )
            b_m2l = kn_m2l.bind(
                tboxes,
                Rows(sboxes, offsets=o_act),
                Rows(slots, offsets=o_act),
                m2l_r,
                m2l_i,
                mp_re,
                mp_im,
                lc_re,
                lc_im,
            )
            m2l_levels.append((log_h, tboxes, o_act[:-1], sboxes, b_m2l))

    b_l3_m2p = None
    if l34.l3_has_m2p:
        kn_l3 = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_list3_m2p",
            "<f8",
            parallel=l34.l3_m2p_sboxes.size >= 32,
        )
        b_l3_m2p = kn_l3.bind(
            plan.tx_t,
            plan.ty_t,
            Rows(
                l34.l3_m2p_sboxes,
                offsets=np.ascontiguousarray(l34.l3_m2p_offs, dtype=np.int64),
            ),
            plan.box_cx,
            plan.box_cy,
            plan.box_r,
            mp_re,
            mp_im,
            k_rev,
            sc,
            pot_t,
            gx_t,
            gy_t,
        )

    l3_p2p_pairs: list[tuple[int, list[int]]] = []
    if l34.l3_has_p2p:
        for b_val in tgt_lp.leaf_boxes:
            b = int(b_val)
            ls = int(tree.list3_offsets[b])
            le = int(tree.list3_offsets[b + 1])
            s_list = [
                int(tree.list3_boxes[k])
                for k in range(ls, le)
                if 0
                < int(
                    tree.src_end[int(tree.list3_boxes[k])]
                    - tree.src_start[int(tree.list3_boxes[k])]
                )
                <= l3_th
            ]
            if s_list:
                l3_p2p_pairs.append((b, s_list))
    b_l3_p2p = (
        _bind_lap2d_unpadded_p2p(
            tree,
            l3_p2p_pairs,
            scale=sc,
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
        )
        if l3_p2p_pairs
        else None
    )

    b_l4_p2l = None
    if l34.l4_has_p2l:
        kn_l4 = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_list4_p2l",
            "<f8",
            parallel=l34.l4_p2l_tboxes.size >= 32,
        )
        b_l4_p2l = kn_l4.bind(
            l34.l4_p2l_tboxes,
            l34.l4_p2l_cx,
            l34.l4_p2l_cy,
            l34.l4_p2l_r,
            Rows(
                l34.l4_p2l_stiles,
                offsets=np.ascontiguousarray(l34.l4_p2l_offs, dtype=np.int64),
            ),
            plan.sx_t,
            plan.sy_t,
            q_t,
            dx_t,
            dy_t,
            alt_l,
            inv_k_alt,
            w_chg,
            w_dip,
            lc_re,
            lc_im,
        )

    l4_p2p_pairs: list[tuple[int, list[int]]] = []
    if l34.l4_has_p2p:
        for b in range(tree.n_boxes):
            ls = int(tree.list4_offsets[b])
            le = int(tree.list4_offsets[b + 1])
            nt_b = int(tree.tgt_end[b] - tree.tgt_start[b])
            if le > ls and int(tree.is_leaf[b]) and 0 < nt_b <= l4_th:
                l4_p2p_pairs.append(
                    (
                        b,
                        [int(tree.list4_boxes[k]) for k in range(ls, le)],
                    )
                )
    b_l4_p2p = (
        _bind_lap2d_unpadded_p2p(
            tree,
            l4_p2p_pairs,
            scale=sc,
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
        )
        if l4_p2p_pairs
        else None
    )

    b_l2p = None
    if tgt_lp.leaf_boxes.size > 0:
        kn_l2p = af_k.native_c_adaptive_fmm_kernel(
            "lap2d_l2p", "<f8", parallel=tgt_lp.leaf_boxes.size >= 32
        )
        b_l2p = kn_l2p.bind(
            tgt_lp.leaf_boxes,
            tgt_lp.cx,
            tgt_lp.cy,
            tgt_lp.inv_r,
            tx_rows,
            ty_rows,
            lc_re,
            lc_im,
            k_rev,
            sc,
            Rows(pot_v, offsets=tgt_offs_i64),
            Rows(gx_v, offsets=tgt_offs_i64),
            Rows(gy_v, offsets=tgt_offs_i64),
        )

    ws: dict[str, Any] = {
        "l34": l34,
        "mp_re": mp_re,
        "mp_im": mp_im,
        "lc_re": lc_re,
        "lc_im": lc_im,
        "q_src": q_src,
        "dx_src": dx_src,
        "dy_src": dy_src,
        "q_t": q_t,
        "dx_t": dx_t,
        "dy_t": dy_t,
        "pot_t": pot_t,
        "gx_t": gx_t,
        "gy_t": gy_t,
        "pot_v": pot_v,
        "gx_v": gx_v,
        "gy_v": gy_v,
        "b_l1": b_l1,
        "b_p2m": b_p2m,
        "m2m_steps": m2m_steps,
        "m2m_r_t": m2m_r_t,
        "m2m_i_t": m2m_i_t,
        "m2l_levels": m2l_levels,
        "b_l3_m2p": b_l3_m2p,
        "b_l3_p2p": b_l3_p2p,
        "b_l4_p2l": b_l4_p2l,
        "b_l4_p2p": b_l4_p2p,
        "l2l_steps": l2l_steps,
        "l2l_r_t": l2l_r_t,
        "l2l_i_t": l2l_i_t,
        "b_l2p": b_l2p,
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
    has_chg = 1 if q_soa is not None else 0
    has_dip = 1 if d_soa is not None else 0
    ws = self._get_lap2d_workspace(order, has_chg, has_dip, pg, l3_th, l4_th)
    l34 = ws["l34"]
    src_lp = plan.src_leaf_plan
    tgt_lp = plan.tgt_leaf_plan

    pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
    grad = (
        np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg == 2 else None
    )

    near_s = p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0
    mp_re = ws["mp_re"]
    mp_im = ws["mp_im"]
    lc_re = ws["lc_re"]
    lc_im = ws["lc_im"]
    pot_t = ws["pot_t"]
    gx_t = ws["gx_t"]
    gy_t = ws["gy_t"]
    pot_v = ws["pot_v"]
    gx_v = ws["gx_v"]
    gy_v = ws["gy_v"]

    def _run_unpadded(p2p_ws: dict[str, Any], d_idx: int) -> None:
        s_idx = p2p_ws["src_idx"]
        if q_soa is not None:
            p2p_ws["q_v"][:] = q_soa[d_idx][s_idx]
        if d_soa is not None:
            p2p_ws["dx_v"][:] = d_soa[d_idx, 0][s_idx]
            p2p_ws["dy_v"][:] = d_soa[d_idx, 1][s_idx]
        p2p_ws["pot_v"].fill(0.0)
        p2p_ws["gx_v"].fill(0.0)
        p2p_ws["gy_v"].fill(0.0)
        p2p_ws["bound"]()
        t_idx = p2p_ws["tgt_idx"]
        pot[d_idx, t_idx] += p2p_ws["pot_v"]
        if pg == 2 and grad is not None:
            grad[d_idx, 0, t_idx] += p2p_ws["gx_v"]
            grad[d_idx, 1, t_idx] += p2p_ws["gy_v"]

    for d in range(nd):
        if q_soa is not None:
            qd = q_soa[d]
            if l34.l4_has_p2l:
                np.multiply(
                    qd[plan.stile_src_idx], plan.stile_valid, out=ws["q_t"]
                )
            if src_lp.is_contiguous:
                ws["q_src"][:] = qd
            else:
                assert src_lp.gather_idx is not None
                ws["q_src"][:] = qd[src_lp.gather_idx]
        if d_soa is not None:
            dx_d, dy_d = d_soa[d, 0], d_soa[d, 1]
            if l34.l4_has_p2l:
                np.multiply(
                    dx_d[plan.stile_src_idx], plan.stile_valid, out=ws["dx_t"]
                )
                np.multiply(
                    dy_d[plan.stile_src_idx], plan.stile_valid, out=ws["dy_t"]
                )
            if src_lp.is_contiguous:
                ws["dx_src"][:] = dx_d
                ws["dy_src"][:] = dy_d
            else:
                assert src_lp.gather_idx is not None
                ws["dx_src"][:] = dx_d[src_lp.gather_idx]
                ws["dy_src"][:] = dy_d[src_lp.gather_idx]

        pot_t.fill(0.0)
        gx_t.fill(0.0)
        gy_t.fill(0.0)
        mp_re.fill(0.0)
        mp_im.fill(0.0)
        lc_re.fill(0.0)
        lc_im.fill(0.0)
        pot_v.fill(0.0)
        gx_v.fill(0.0)
        gy_v.fill(0.0)

        # Near-field List-1 (unpadded streaming SIMD)
        t0 = time.perf_counter()
        if ws["b_l1"] is not None:
            _run_unpadded(ws["b_l1"], d)
        near_s += time.perf_counter() - t0

        has_far = (
            tree.list2_boxes.size > 0
            or tree.list3_boxes.size > 0
            or tree.list4_boxes.size > 0
        )
        if not has_far:
            continue

        # 1. P2M
        t0 = time.perf_counter()
        if ws["b_p2m"] is not None:
            ws["b_p2m"]()
        p2m_s += time.perf_counter() - t0

        # 2. M2M (BLAS batched quadrant translation)
        t0 = time.perf_counter()
        m2m_r_t = ws["m2m_r_t"]
        m2m_i_t = ws["m2m_i_t"]
        for q, p_q, c_q in ws["m2m_steps"]:
            in_r = mp_re[c_q]
            in_i = mp_im[c_q]
            mp_re[p_q] += in_r @ m2m_r_t[q] - in_i @ m2m_i_t[q]
            mp_im[p_q] += in_r @ m2m_i_t[q] + in_i @ m2m_r_t[q]
        m2m_s += time.perf_counter() - t0

        # 3. List-2 M2L
        t0 = time.perf_counter()
        for log_h, tboxes, o_starts, sboxes, b_m2l in ws["m2l_levels"]:
            b_m2l()
            lc_re[tboxes, 0] += log_h * np.add.reduceat(
                mp_re[sboxes, 0], o_starts
            )
        m2l_s += time.perf_counter() - t0

        # 4. List-3 M2P (+ P2P fallback)
        t0 = time.perf_counter()
        if ws["b_l3_m2p"] is not None:
            ws["b_l3_m2p"]()
        if ws["b_l3_p2p"] is not None:
            _run_unpadded(ws["b_l3_p2p"], d)
        list3_s += time.perf_counter() - t0

        # 5. List-4 P2L (+ P2P fallback)
        t0 = time.perf_counter()
        if ws["b_l4_p2l"] is not None:
            ws["b_l4_p2l"]()
        if ws["b_l4_p2p"] is not None:
            _run_unpadded(ws["b_l4_p2p"], d)
        list4_s += time.perf_counter() - t0

        # 6. L2L (BLAS batched quadrant translation)
        t0 = time.perf_counter()
        l2l_r_t = ws["l2l_r_t"]
        l2l_i_t = ws["l2l_i_t"]
        for q, p_q, c_q in ws["l2l_steps"]:
            in_r = lc_re[p_q]
            in_i = lc_im[p_q]
            lc_re[c_q] += in_r @ l2l_r_t[q] - in_i @ l2l_i_t[q]
            lc_im[c_q] += in_r @ l2l_i_t[q] + in_i @ l2l_r_t[q]
        l2l_s += time.perf_counter() - t0

        # 7. L2P
        t0 = time.perf_counter()
        if ws["b_l2p"] is not None:
            ws["b_l2p"]()
        _unpack_tiled_into_1d(pot[d], pot_t, plan)
        if tgt_lp.is_contiguous:
            pot[d] += pot_v
        else:
            assert tgt_lp.gather_idx is not None
            pot[d, tgt_lp.gather_idx] += pot_v
        if pg == 2 and grad is not None:
            _unpack_tiled_into_1d(grad[d, 0], gx_t, plan)
            _unpack_tiled_into_1d(grad[d, 1], gy_t, plan)
            if tgt_lp.is_contiguous:
                grad[d, 0] += gx_v
                grad[d, 1] += gy_v
            else:
                assert tgt_lp.gather_idx is not None
                grad[d, 0, tgt_lp.gather_idx] += gx_v
                grad[d, 1, tgt_lp.gather_idx] += gy_v
        l2p_s += time.perf_counter() - t0

    return (
        pot,
        grad,
        (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
    )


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
    """Execute 2D Yukawa/Helmholtz FMM via Loopty AOT M2M/L2L/M2L + special C."""
    from loopty import Rows

    lib = _get_adaptive_aot_lib()
    af_k = _get_adaptive_kernels_mod()
    tree = self.tree
    is_helm = self.kernel == "helmholtz"
    is_helm_i = 1 if is_helm else 0
    has_chg = 1 if q_soa is not None else 0
    has_dip = 1 if d_soa is not None else 0

    kr_val = float(self.helmholtz_k.real) if is_helm else float(self.kappa)
    ki_val = float(self.helmholtz_k.imag) if is_helm else 0.0
    sc_re = float(self.scale.real)
    sc_im = float(self.scale.imag) if is_helm else 0.0

    sx = np.ascontiguousarray(tree.src_soa[0], dtype=np.float64)
    sy = np.ascontiguousarray(tree.src_soa[1], dtype=np.float64)
    tx = np.ascontiguousarray(tree.tgt_soa[0], dtype=np.float64)
    ty = np.ascontiguousarray(tree.tgt_soa[1], dtype=np.float64)
    is_leaf_i32 = np.ascontiguousarray(tree.is_leaf, dtype=np.int32)

    n_m = 2 * order + 1
    kmag = math.hypot(kr_val, ki_val)
    s_lvl = np.ascontiguousarray(
        [
            min(
                1.0,
                max(
                    kmag * (0.5 * tree.root_extent / float(1 << lv)),
                    1.0e-12,
                ),
            )
            for lv in range(tree.max_depth + 2)
        ],
        dtype=np.float64,
    )

    pot_r = np.zeros((nd, tree.n_tgt), dtype=np.float64)
    pot_i = np.zeros((nd, tree.n_tgt), dtype=np.float64)
    grad_r = (
        np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg == 2 else None
    )
    grad_i = (
        np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg == 2 else None
    )
    dummy_f = np.zeros(1, dtype=np.float64)
    l1_boxes_arg = _ensure_i32_1d(tree.list1_boxes)
    l3_boxes_arg = _ensure_i32_1d(tree.list3_boxes)
    l4_boxes_arg = _ensure_i32_1d(tree.list4_boxes)

    kn_m2l = af_k.native_c_adaptive_fmm_kernel("bessel2d_m2l_level", "<f8")
    trans_fns = (
        lib.adaptive_bessel2d_trans_q0,
        lib.adaptive_bessel2d_trans_q1,
        lib.adaptive_bessel2d_trans_q2,
        lib.adaptive_bessel2d_trans_q3,
    )

    # Precompute per-level List-2 active boxes and 49-slot offsets once
    lvl_l2_plans: list[
        tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    if tree.list2_boxes.size > 0:
        for lv in range(2, tree.max_depth + 1):
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            offs_lv = tree.list2_offsets[b0 : b1 + 1]
            if int(offs_lv[-1]) <= int(offs_lv[0]):
                continue
            counts = np.diff(offs_lv)
            act_rel = np.nonzero(counts > 0)[0]
            tboxes = np.ascontiguousarray(b0 + act_rel, dtype=np.int32)
            c_act = counts[act_rel]
            o_act = np.zeros(tboxes.size + 1, dtype=np.int32)
            np.cumsum(c_act, out=o_act[1:])
            s_chunks = [
                tree.list2_boxes[
                    int(tree.list2_offsets[int(b)]) : int(
                        tree.list2_offsets[int(b) + 1]
                    )
                ]
                for b in tboxes
            ]
            sboxes = np.ascontiguousarray(
                np.concatenate(s_chunks), dtype=np.int32
            )
            t_rep = np.repeat(tboxes, c_act)
            dxy = tree.coords_int[t_rep] - tree.coords_int[sboxes]
            slots = np.ascontiguousarray(
                (dxy[:, 0] + 3) * 7 + (dxy[:, 1] + 3), dtype=np.int32
            )
            lvl_l2_plans.append((lv, tboxes, o_act, sboxes, slots))

    near_s = p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0

    for d in range(nd):
        qr_d = (
            np.ascontiguousarray(np.real(q_soa[d]), dtype=np.float64)
            if q_soa is not None
            else dummy_f
        )
        qi_d = (
            np.ascontiguousarray(np.imag(q_soa[d]), dtype=np.float64)
            if (q_soa is not None and is_helm)
            else dummy_f
        )
        dxr_d = (
            np.ascontiguousarray(np.real(d_soa[d, 0]), dtype=np.float64)
            if d_soa is not None
            else dummy_f
        )
        dxi_d = (
            np.ascontiguousarray(np.imag(d_soa[d, 0]), dtype=np.float64)
            if (d_soa is not None and is_helm)
            else dummy_f
        )
        dyr_d = (
            np.ascontiguousarray(np.real(d_soa[d, 1]), dtype=np.float64)
            if d_soa is not None
            else dummy_f
        )
        dyi_d = (
            np.ascontiguousarray(np.imag(d_soa[d, 1]), dtype=np.float64)
            if (d_soa is not None and is_helm)
            else dummy_f
        )
        pr_d = pot_r[d]
        pi_d = pot_i[d]
        gxr_d = grad_r[d, 0] if grad_r is not None else dummy_f
        gxi_d = grad_i[d, 0] if grad_i is not None else dummy_f
        gyr_d = grad_r[d, 1] if grad_r is not None else dummy_f
        gyi_d = grad_i[d, 1] if grad_i is not None else dummy_f

        # Near-field List 1
        t0 = time.perf_counter()
        if tree.list1_boxes.size > 0:
            lib.af_bessel2d_list1_p2p(
                is_helm_i,
                has_chg,
                has_dip,
                pg,
                kr_val,
                ki_val,
                sc_re,
                sc_im,
                tree.n_leaves,
                tree.leaf_boxes,
                tree.src_start,
                tree.src_end,
                tree.tgt_start,
                tree.tgt_end,
                tree.list1_offsets,
                l1_boxes_arg,
                sx,
                sy,
                tx,
                ty,
                qr_d,
                qi_d,
                dxr_d,
                dxi_d,
                dyr_d,
                dyi_d,
                pr_d,
                pi_d,
                gxr_d,
                gxi_d,
                gyr_d,
                gyi_d,
            )
        near_s += time.perf_counter() - t0

        has_far = (
            tree.list2_boxes.size > 0
            or tree.list3_boxes.size > 0
            or tree.list4_boxes.size > 0
        )
        if not has_far:
            continue

        mp_re = np.zeros((tree.n_boxes, n_m), dtype=np.float64)
        mp_im = np.zeros((tree.n_boxes, n_m), dtype=np.float64)
        lc_re = np.zeros((tree.n_boxes, n_m), dtype=np.float64)
        lc_im = np.zeros((tree.n_boxes, n_m), dtype=np.float64)

        # 1. P2M
        t0 = time.perf_counter()
        lib.af_bessel2d_p2m_stage(
            is_helm_i,
            order,
            has_chg,
            has_dip,
            kr_val,
            ki_val,
            tree.n_leaves,
            tree.leaf_boxes,
            tree.level,
            tree.centers,
            s_lvl,
            tree.src_start,
            tree.src_end,
            sx,
            sy,
            qr_d,
            qi_d,
            dxr_d,
            dxi_d,
            dyr_d,
            dyi_d,
            mp_re,
            mp_im,
        )
        p2m_s += time.perf_counter() - t0

        # 2. M2M (Loopty AOT dense batched translation)
        t0 = time.perf_counter()
        for lv in range(tree.max_depth - 1, 1, -1):
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            cands = np.arange(b0, b1, dtype=np.int32)
            act_m = (tree.is_leaf[cands] == 0) & (
                tree.src_end[cands] > tree.src_start[cands]
            )
            p_boxes = cands[act_m]
            if p_boxes.size == 0:
                continue
            h_child = tree.root_extent / float(1 << (lv + 1))
            m2m_r, m2m_i, _, _ = _bessel2d_m2m_l2l_tables_cached(
                is_helm,
                order,
                kr_val,
                ki_val,
                float(s_lvl[lv]),
                float(s_lvl[lv + 1]),
                h_child,
            )
            for q in range(4):
                ch_q = tree.children[p_boxes, q]
                ok_q = ch_q >= 0
                if not np.any(ok_q):
                    continue
                c_ok = ch_q[ok_q]
                has_s = tree.src_end[c_ok] > tree.src_start[c_ok]
                if not np.any(has_s):
                    continue
                p_q = p_boxes[ok_q][has_s]
                c_q = c_ok[has_s]
                in_r = np.ascontiguousarray(mp_re[c_q], dtype=np.float64)
                in_i = np.ascontiguousarray(mp_im[c_q], dtype=np.float64)
                out_r = np.empty_like(in_r)
                out_i = np.empty_like(in_i)
                trans_fns[q](in_r, in_i, m2m_r, m2m_i, out_r, out_i)
                mp_re[p_q] += out_r
                mp_im[p_q] += out_i
        m2m_s += time.perf_counter() - t0

        # 3. List-2 M2L (Loopty Native-C kernel)
        t0 = time.perf_counter()
        for lv, tboxes, o_act, sboxes, slots in lvl_l2_plans:
            h_lv = tree.root_extent / float(1 << lv)
            m2l_r, m2l_i = _bessel2d_m2l_tables_cached(
                is_helm, order, kr_val, ki_val, float(s_lvl[lv]), h_lv
            )
            kn_m2l(
                tboxes,
                Rows(sboxes, offsets=o_act),
                Rows(slots, offsets=o_act),
                m2l_r,
                m2l_i,
                mp_re,
                mp_im,
                lc_re,
                lc_im,
            )
        m2l_s += time.perf_counter() - t0

        # 4. List-3 M2P
        t0 = time.perf_counter()
        if tree.list3_boxes.size > 0:
            lib.af_bessel2d_list3_m2p_stage(
                is_helm_i,
                order,
                has_chg,
                has_dip,
                pg,
                kr_val,
                ki_val,
                sc_re,
                sc_im,
                tree.n_leaves,
                l3_th,
                tree.leaf_boxes,
                tree.level,
                tree.centers,
                s_lvl,
                tree.src_start,
                tree.src_end,
                tree.tgt_start,
                tree.tgt_end,
                tree.list3_offsets,
                l3_boxes_arg,
                sx,
                sy,
                tx,
                ty,
                qr_d,
                qi_d,
                dxr_d,
                dxi_d,
                dyr_d,
                dyi_d,
                mp_re,
                mp_im,
                pr_d,
                pi_d,
                gxr_d,
                gxi_d,
                gyr_d,
                gyi_d,
            )
        list3_s += time.perf_counter() - t0

        # 5. List-4 P2L
        t0 = time.perf_counter()
        if tree.list4_boxes.size > 0:
            lib.af_bessel2d_list4_p2l_stage(
                is_helm_i,
                order,
                has_chg,
                has_dip,
                pg,
                kr_val,
                ki_val,
                sc_re,
                sc_im,
                tree.n_boxes,
                l4_th,
                tree.level,
                is_leaf_i32,
                tree.centers,
                s_lvl,
                tree.src_start,
                tree.src_end,
                tree.tgt_start,
                tree.tgt_end,
                tree.list4_offsets,
                l4_boxes_arg,
                sx,
                sy,
                tx,
                ty,
                qr_d,
                qi_d,
                dxr_d,
                dxi_d,
                dyr_d,
                dyi_d,
                lc_re,
                lc_im,
                pr_d,
                pi_d,
                gxr_d,
                gxi_d,
                gyr_d,
                gyi_d,
            )
        list4_s += time.perf_counter() - t0

        # 6. L2L (Loopty AOT dense batched translation)
        t0 = time.perf_counter()
        for lv in range(2, tree.max_depth):
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            cands = np.arange(b0, b1, dtype=np.int32)
            act_m = (tree.is_leaf[cands] == 0) & (
                tree.tgt_end[cands] > tree.tgt_start[cands]
            )
            p_boxes = cands[act_m]
            if p_boxes.size == 0:
                continue
            h_child = tree.root_extent / float(1 << (lv + 1))
            _, _, l2l_r, l2l_i = _bessel2d_m2m_l2l_tables_cached(
                is_helm,
                order,
                kr_val,
                ki_val,
                float(s_lvl[lv]),
                float(s_lvl[lv + 1]),
                h_child,
            )
            for q in range(4):
                ch_q = tree.children[p_boxes, q]
                ok_q = ch_q >= 0
                if not np.any(ok_q):
                    continue
                c_ok = ch_q[ok_q]
                has_t = tree.tgt_end[c_ok] > tree.tgt_start[c_ok]
                if not np.any(has_t):
                    continue
                p_q = p_boxes[ok_q][has_t]
                c_q = c_ok[has_t]
                in_r = np.ascontiguousarray(lc_re[p_q], dtype=np.float64)
                in_i = np.ascontiguousarray(lc_im[p_q], dtype=np.float64)
                out_r = np.empty_like(in_r)
                out_i = np.empty_like(in_i)
                trans_fns[q](in_r, in_i, l2l_r, l2l_i, out_r, out_i)
                lc_re[c_q] += out_r
                lc_im[c_q] += out_i
        l2l_s += time.perf_counter() - t0

        # 7. L2P
        t0 = time.perf_counter()
        lib.af_bessel2d_l2p_stage(
            is_helm_i,
            order,
            pg,
            kr_val,
            ki_val,
            sc_re,
            sc_im,
            tree.n_leaves,
            tree.leaf_boxes,
            tree.level,
            tree.centers,
            s_lvl,
            tree.tgt_start,
            tree.tgt_end,
            tx,
            ty,
            lc_re,
            lc_im,
            pr_d,
            pi_d,
            gxr_d,
            gxi_d,
            gyr_d,
            gyi_d,
        )
        l2p_s += time.perf_counter() - t0

    if is_helm:
        pot_out = pot_r + 1j * pot_i
        grad_out = (
            None
            if pg == 1
            else (grad_r + 1j * grad_i)  # type: ignore[operator]
        )
    else:
        pot_out = pot_r
        grad_out = grad_r
    return (
        pot_out,
        grad_out,
        (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
    )
