# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Loopty 2D Laplace and Cauchy far-field tree plans and evaluators."""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm import AdaptiveTree
from volumential.fmm.classical_kernels_native.runtime import (
    _binom_table_2d,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
)


@dataclass(frozen=True)
class _Lap2DTreePlan:
    """Cached 2D tree CSR & geometry tables for Loopty 2D Laplace/Cauchy far-field."""

    r_lvl: tuple[float, ...]
    cx: np.ndarray
    cy: np.ndarray
    rb: np.ndarray
    # Active leaf sources for P2M
    src_leaves: np.ndarray
    leaf_cx: np.ndarray
    leaf_cy: np.ndarray
    leaf_inv_r: np.ndarray
    leaf_sx_rows: Any
    leaf_sy_rows: Any
    leaf_idx_rows: Any
    # List-2 CSR for M2L
    list2_rows: Any
    has_list2: bool
    # Level parent-child edge tables for M2M & L2L
    m2m_levels: tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray], ...]
    l2l_levels: tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray], ...]
    # Target-indexed L2P tables
    tgt_box: np.ndarray
    tgt_wr: np.ndarray
    tgt_wi: np.ndarray
    tgt_inv_rb: np.ndarray
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_lap2d_tree_plan(tree: AdaptiveTree) -> _Lap2DTreePlan:
    """Build (and cache on *tree*) 2D Laplace/Cauchy Loopty far-field tables."""
    cached = getattr(tree, "_classical_lap2d_plan", None)
    if cached is not None:
        return cached

    from loopty import Rows

    r_lvl = tuple(
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    )
    r_lvl_arr = np.asarray(r_lvl, dtype=np.float64)
    cx = np.ascontiguousarray(tree.centers[:, 0], dtype=np.float64)
    cy = np.ascontiguousarray(tree.centers[:, 1], dtype=np.float64)
    rb = np.ascontiguousarray(r_lvl_arr[tree.level], dtype=np.float64)

    # Active source leaves for P2M
    src_leaves_list: list[int] = []
    sx_chunks: list[np.ndarray] = []
    sy_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    lens: list[int] = []
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        src_leaves_list.append(bi)
        sx_chunks.append(sx[s0:s1])
        sy_chunks.append(sy[s0:s1])
        idx_chunks.append(np.arange(s0, s1, dtype=np.int32))
        lens.append(s1 - s0)
    src_leaves = np.asarray(src_leaves_list, dtype=np.intp)
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    if lens:
        np.cumsum(lens, out=offs[1:])
    offs.setflags(write=False)
    if src_leaves.size > 0:
        sx_cat = np.ascontiguousarray(np.concatenate(sx_chunks), dtype=np.float64)
        sy_cat = np.ascontiguousarray(np.concatenate(sy_chunks), dtype=np.float64)
        idx_cat = np.ascontiguousarray(np.concatenate(idx_chunks), dtype=np.int32)
        idx_cat.setflags(write=False)
        leaf_sx_rows = Rows(sx_cat, offsets=offs)
        leaf_sy_rows = Rows(sy_cat, offsets=offs)
        leaf_idx_rows = Rows(idx_cat, offsets=offs)
        leaf_cx = np.ascontiguousarray(cx[src_leaves], dtype=np.float64)
        leaf_cy = np.ascontiguousarray(cy[src_leaves], dtype=np.float64)
        leaf_inv_r = np.ascontiguousarray(1.0 / rb[src_leaves], dtype=np.float64)
    else:
        leaf_sx_rows = leaf_sy_rows = leaf_idx_rows = None
        leaf_cx = leaf_cy = leaf_inv_r = np.empty(0, dtype=np.float64)

    # List-2 CSR for M2L
    has_list2 = bool(tree.list2_boxes.size > 0)
    if has_list2:
        l2_b = np.ascontiguousarray(tree.list2_boxes, dtype=np.int32)
        l2_o = np.ascontiguousarray(tree.list2_offsets, dtype=np.int64)
        l2_b.setflags(write=False)
        l2_o.setflags(write=False)
        list2_rows = Rows(l2_b, offsets=l2_o)
    else:
        list2_rows = None

    # Per-level parent-child edges for M2M & L2L
    m2m_levels: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb_lv = 1.0 / r_lvl[lv]
        p_list: list[int] = []
        c_list: list[int] = []
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                ci = int(tree.children[bi, ch])
                if ci >= 0 and tree.src_end[ci] > tree.src_start[ci]:
                    p_list.append(bi)
                    c_list.append(ci)
        if p_list:
            pa = np.asarray(p_list, dtype=np.intp)
            ca = np.asarray(c_list, dtype=np.intp)
            z0 = ((cx[ca] - cx[pa]) + 1j * (cy[ca] - cy[pa])) * inv_rb_lv
            m2m_levels.append((lv, pa, ca, z0))

    l2l_levels: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb_lv = 1.0 / r_lvl[lv]
        p_list = []
        c_list = []
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                ci = int(tree.children[bi, ch])
                if ci >= 0 and tree.tgt_end[ci] > tree.tgt_start[ci]:
                    p_list.append(bi)
                    c_list.append(ci)
        if p_list:
            pa = np.asarray(p_list, dtype=np.intp)
            ca = np.asarray(c_list, dtype=np.intp)
            e0 = ((cx[ca] - cx[pa]) + 1j * (cy[ca] - cy[pa])) * inv_rb_lv
            l2l_levels.append((lv, pa, ca, e0))

    # Target-indexed L2P tables
    n_tgt = int(tree.n_tgt)
    tgt_box = np.zeros(n_tgt, dtype=np.int32)
    tgt_wr = np.zeros(n_tgt, dtype=np.float64)
    tgt_wi = np.zeros(n_tgt, dtype=np.float64)
    tgt_inv_rb = np.zeros(n_tgt, dtype=np.float64)
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        ir = 1.0 / rb[bi]
        tgt_box[t0:t1] = bi
        tgt_inv_rb[t0:t1] = ir
        tgt_wr[t0:t1] = (tx[t0:t1] - cx[bi]) * ir
        tgt_wi[t0:t1] = (ty[t0:t1] - cy[bi]) * ir
    tgt_box.setflags(write=False)

    plan = _Lap2DTreePlan(
        r_lvl=r_lvl,
        cx=cx,
        cy=cy,
        rb=rb,
        src_leaves=src_leaves,
        leaf_cx=leaf_cx,
        leaf_cy=leaf_cy,
        leaf_inv_r=leaf_inv_r,
        leaf_sx_rows=leaf_sx_rows,
        leaf_sy_rows=leaf_sy_rows,
        leaf_idx_rows=leaf_idx_rows,
        list2_rows=list2_rows,
        has_list2=has_list2,
        m2m_levels=tuple(m2m_levels),
        l2l_levels=tuple(l2l_levels),
        tgt_box=tgt_box,
        tgt_wr=tgt_wr,
        tgt_wi=tgt_wi,
        tgt_inv_rb=tgt_inv_rb,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_lap2d_plan = plan  # type: ignore[attr-defined]
    return plan


def _group_m2m_parent_slots(pa: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition child-to-parent indices into disjoint slots (no ``np.add.at``)."""
    slots_pa: list[list[int]] = []
    slots_idx: list[list[int]] = []
    seen_counts: dict[int, int] = {}
    for idx, p_raw in enumerate(pa.tolist()):
        p_id = int(p_raw)
        slot = seen_counts.get(p_id, 0)
        seen_counts[p_id] = slot + 1
        if slot == len(slots_pa):
            slots_pa.append([])
            slots_idx.append([])
        slots_pa[slot].append(p_id)
        slots_idx[slot].append(idx)
    return [
        (np.asarray(p_l, dtype=np.intp), np.asarray(i_l, dtype=np.intp))
        for p_l, i_l in zip(slots_pa, slots_idx, strict=True)
    ]


def _get_lap2d_far_workspace(
    tree: AdaptiveTree,
    plan: _Lap2DTreePlan,
    p: int,
    nd: int,
    scale: float,
    *,
    has_chg: bool = True,
    has_dip: bool = True,
) -> dict[str, Any]:
    """Return cached pre-bound 2D Laplace far-field Loopty kernel workspace."""
    key = ("lap2d", int(p), int(nd), float(scale), bool(has_chg), bool(has_dip))
    ws = plan.bound_cache.get(key)
    if ws is not None:
        return ws

    binom, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, _ = _binom_table_2d(p)
    mp_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    mp_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)

    src_den = np.zeros((nd, 3, tree.n_src), dtype=np.float64)
    mp_lr = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
    mp_li = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
    b_p2m = None
    if plan.src_leaves.size > 0:
        p2m_kern = _get_classical_native_kernel(
            "fmm2d_lap_p2m",
            has_chg=True,
            has_dip=bool(has_dip),
            parallel=plan.src_leaves.size >= 128,
        )
        b_p2m = p2m_kern.bind(
            cx=plan.leaf_cx,
            cy=plan.leaf_cy,
            inv_r=plan.leaf_inv_r,
            sx=plan.leaf_sx_rows,
            sy=plan.leaf_sy_rows,
            q_idx=plan.leaf_idx_rows,
            src_den=src_den,
            inv_k=inv_k,
            mp_r=mp_lr,
            mp_i=mp_li,
        )

    b_m2l = None
    if plan.has_list2:
        m2l_kern = _get_classical_native_kernel(
            "fmm2d_lap_m2l_ragged",
            is_cauchy=False,
            parallel=tree.n_boxes >= 32,
        )
        b_m2l = m2l_kern.bind(
            cx=plan.cx,
            cy=plan.cy,
            rb=plan.rb,
            list2_src=plan.list2_rows,
            mp_r=mp_r,
            mp_i=mp_i,
            inv_k=inv_k,
            alt_sgn=alt_sgn,
            binom_m2l=binom_m2l,
            loc_r=loc_r,
            loc_i=loc_i,
        )

    out_l2p = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64)
    b_l2p = None
    if tree.n_tgt > 0:
        l2p_kern = _get_classical_native_kernel(
            "fmm2d_lap_l2p_indexed", parallel=tree.n_tgt >= 4096
        )
        b_l2p = l2p_kern.bind(
            wr=plan.tgt_wr,
            wi=plan.tgt_wi,
            inv_rb=plan.tgt_inv_rb,
            tgt_box=plan.tgt_box,
            loc_r=loc_r,
            loc_i=loc_i,
            k_val=k_val,
            k2_val=k2_val,
            scale=float(scale),
            out=out_l2p,
        )

    exps = np.arange(p + 1, dtype=np.int32)
    m2m_seq_kern = _get_classical_native_kernel(
        "fmm2d_lap_m2m", is_cauchy=False, parallel=False
    )
    l2l_seq_kern = _get_classical_native_kernel("fmm2d_lap_l2l", parallel=False)
    m2m_steps = []
    for _lv, pa, ca, z0 in plan.m2m_levels:
        zp = np.power(z0[:, None], exps[None, :])
        zp_r = np.ascontiguousarray(np.real(zp), dtype=np.float64)
        zp_i = np.ascontiguousarray(np.imag(zp), dtype=np.float64)
        in_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        in_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        b_m2m = (
            m2m_seq_kern.bind(
                in_r, in_i, zp_r, zp_i, rpow, inv_k, binom, out_r, out_i
            )
            if ca.size < 128
            else None
        )
        slots = _group_m2m_parent_slots(pa)
        m2m_steps.append((slots, ca, zp_r, zp_i, in_r, in_i, out_r, out_i, b_m2m))
    l2l_steps = []
    for _lv, pa, ca, e0 in plan.l2l_levels:
        ep = np.power(e0[:, None], exps[None, :])
        ep_r = np.ascontiguousarray(np.real(ep), dtype=np.float64)
        ep_i = np.ascontiguousarray(np.imag(ep), dtype=np.float64)
        in_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        in_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        b_l2l = (
            l2l_seq_kern.bind(in_r, in_i, ep_r, ep_i, rpow, binom, out_r, out_i)
            if ca.size < 128
            else None
        )
        l2l_steps.append((pa, ca, ep_r, ep_i, in_r, in_i, out_r, out_i, b_l2l))

    ws = {
        "binom": binom,
        "inv_k": inv_k,
        "rpow": rpow,
        "mp_r": mp_r,
        "mp_i": mp_i,
        "loc_r": loc_r,
        "loc_i": loc_i,
        "src_den": src_den,
        "mp_lr": mp_lr,
        "mp_li": mp_li,
        "out_l2p": out_l2p,
        "b_p2m": b_p2m,
        "b_m2l": b_m2l,
        "b_l2p": b_l2p,
        "m2m_steps": m2m_steps,
        "l2l_steps": l2l_steps,
    }
    plan.bound_cache[key] = ws
    return ws


def _eval_lap2d_far_loopty(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    order: int,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> tuple[float, float, float, float, float, float, float]:
    """Run 2D Laplace far-field (P2M/M2M/M2L/L3/L4/L2L/L2P) via pre-bound Loopty kernels."""
    p = max(2, int(order))
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    plan = _get_lap2d_tree_plan(tree)
    aot_lib = _get_classical_aot_lib()
    ws = _get_lap2d_far_workspace(
        tree,
        plan,
        p,
        nd,
        float(scale),
        has_chg=(q_soa is not None),
        has_dip=(d_soa is not None),
    )
    mp_r = ws["mp_r"]
    mp_i = ws["mp_i"]
    loc_r = ws["loc_r"]
    loc_i = ws["loc_i"]
    binom = ws["binom"]
    inv_k = ws["inv_k"]
    rpow = ws["rpow"]
    mp_r.fill(0.0)
    mp_i.fill(0.0)
    loc_r.fill(0.0)
    loc_i.fill(0.0)

    # 1. P2M (pre-bound Loopty Native-C)
    t0 = time.perf_counter()
    if ws["b_p2m"] is not None:
        src_den = ws["src_den"]
        src_den.fill(0.0)
        if q_soa is not None:
            src_den[:, 0, :] = q_soa
        if d_soa is not None:
            src_den[:, 1, :] = d_soa[:, 0, :]
            src_den[:, 2, :] = d_soa[:, 1, :]
        ws["mp_lr"].fill(0.0)
        ws["mp_li"].fill(0.0)
        ws["b_p2m"]()
        mp_r[plan.src_leaves] = ws["mp_lr"]
        mp_i[plan.src_leaves] = ws["mp_li"]
    t1 = time.perf_counter()

    # 2. M2M (pre-bound sequential Loopty for small levels; LIR-AOT for large)
    for slots, ca, zp_r, zp_i, in_r, in_i, out_r, out_i, b_m2m in ws["m2m_steps"]:
        in_r[:] = mp_r[ca]
        in_i[:] = mp_i[ca]
        out_r.fill(0.0)
        out_i.fill(0.0)
        if b_m2m is not None:
            b_m2m()
        else:
            aot_lib.classical_fmm2d_lap_m2m_f64(
                in_r, in_i, zp_r, zp_i, rpow, inv_k, binom, out_r, out_i
            )
        for pa_s, idx_s in slots:
            mp_r[pa_s] += out_r[idx_s]
            mp_i[pa_s] += out_i[idx_s]
    t2 = time.perf_counter()

    # 3. M2L (pre-bound Loopty Native-C ragged, zero temporaries)
    if ws["b_m2l"] is not None:
        ws["b_m2l"]()
    t3 = time.perf_counter()

    # 4. List-3 M2P (only on adaptive non-uniform trees)
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    if tree.list3_boxes.size > 0:
        mp_c = mp_r + 1j * mp_i
        for b_val in tree.leaf_boxes:
            bi = int(b_val)
            ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
            t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
            if le <= ls or t1_b <= t0_b:
                continue
            zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
            for ki in range(ls, le):
                s = int(tree.list3_boxes[ki])
                rs = plan.r_lvl[int(tree.level[s])]
                inv_rs = 1.0 / rs
                zd = zt - (plan.cx[s] + 1j * plan.cy[s])
                w = rs / zd
                wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
                a0 = mp_c[s, :, 0]
                val = a0[:, None] * np.log(np.abs(zd))[None, :] + (mp_c[s, :, 1:] @ wp.T)
                pot[:, t0_b:t1_b] += scale * np.real(val)
                if grad is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    df = (mp_c[s, :, 1:] * ks[None, :]) @ wp_m1.T
                    fp = a0[:, None] / zd[None, :] - inv_rs * (w * w)[None, :] * df
                    grad[:, 0, t0_b:t1_b] += scale * np.real(fp)
                    grad[:, 1, t0_b:t1_b] += scale * (-np.imag(fp))
                if hess is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    d2f = (mp_c[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T
                    fpp = (
                        -a0[:, None] / (zd * zd)[None, :]
                        + (inv_rs * inv_rs) * (w**3)[None, :] * d2f
                    )
                    fxx = scale * np.real(fpp)
                    fxy = scale * (-np.imag(fpp))
                    hess[:, 0, t0_b:t1_b] += fxx
                    hess[:, 1, t0_b:t1_b] += fxy
                    hess[:, 2, t0_b:t1_b] += -fxx
    t4 = time.perf_counter()

    # 5. List-4 P2L (only on adaptive non-uniform trees)
    if tree.list4_boxes.size > 0:
        sgn_l4 = np.where((np.arange(1, p + 1) & 1) == 1, 1.0, -1.0)
        for bi in range(tree.n_boxes):
            ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
            if le <= ls:
                continue
            rb_i = plan.r_lvl[int(tree.level[bi])]
            inv_rb_i = 1.0 / rb_i
            zb = plan.cx[bi] + 1j * plan.cy[bi]
            for ki in range(ls, le):
                s = int(tree.list4_boxes[ki])
                s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
                z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
                u = rb_i / z0
                up = np.power(u[:, None], np.arange(1, p + 2)[None, :])
                if q_soa is not None:
                    qs = q_soa[:, s0:s1]
                    c0_add = qs @ np.log(np.abs(z0))
                    ck_add = (qs @ up[:, :p]) * (sgn_l4 / ks)[None, :]
                    loc_r[bi, :, 0] += c0_add
                    loc_r[bi, :, 1:] += np.real(ck_add)
                    loc_i[bi, :, 1:] += np.imag(ck_add)
                if d_soa is not None:
                    dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_rb_i
                    c0_d = dc @ u
                    ck_d = (dc @ up[:, 1 : p + 1]) * sgn_l4[None, :]
                    loc_r[bi, :, 0] -= np.real(c0_d)
                    loc_i[bi, :, 0] -= np.imag(c0_d)
                    loc_r[bi, :, 1:] += np.real(ck_d)
                    loc_i[bi, :, 1:] += np.imag(ck_d)
    t5 = time.perf_counter()

    # 6. L2L (pre-bound sequential Loopty for small levels; LIR-AOT for large)
    for pa, ca, ep_r, ep_i, in_r, in_i, out_r, out_i, b_l2l in ws["l2l_steps"]:
        in_r[:] = loc_r[pa]
        in_i[:] = loc_i[pa]
        out_r.fill(0.0)
        out_i.fill(0.0)
        if b_l2l is not None:
            b_l2l()
        else:
            aot_lib.classical_fmm2d_lap_l2l_f64(
                in_r, in_i, ep_r, ep_i, rpow, binom, out_r, out_i
            )
        loc_r[ca] += out_r
        loc_i[ca] += out_i
    t6 = time.perf_counter()

    # 7. L2P (pre-bound Loopty Native-C zero-copy indexed Horner)
    if ws["b_l2p"] is not None:
        out_l2p = ws["out_l2p"]
        out_l2p.fill(0.0)
        ws["b_l2p"]()
        pot += out_l2p[:, 0, :]
        if grad is not None:
            grad[:, 0, :] += out_l2p[:, 2, :]
            grad[:, 1, :] -= out_l2p[:, 3, :]
        if hess is not None:
            hess[:, 0, :] += out_l2p[:, 4, :]
            hess[:, 1, :] -= out_l2p[:, 5, :]
            hess[:, 2, :] -= out_l2p[:, 4, :]
    t7 = time.perf_counter()
    return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)


def _eval_cauchy2d_far_loopty(
    tree: AdaptiveTree,
    a_flat: np.ndarray,
    b_flat: np.ndarray,
    *,
    order: int,
    pg: int,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    tuple[float, float, float, float, float, float, float],
]:
    """Run 2D holomorphic Cauchy far-field via Loopty kernels."""
    p = max(2, int(order))
    nd = int(a_flat.shape[0])
    plan = _get_lap2d_tree_plan(tree)
    aot_lib = _get_classical_aot_lib()
    binom, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, km1_val = _binom_table_2d(p)
    mp_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    mp_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    f0 = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
    f1 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg >= 2 else None
    f2 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None

    # 1. P2M
    t0 = time.perf_counter()
    if plan.src_leaves.size > 0:
        den_r = np.zeros((nd, 2, tree.n_src), dtype=np.float64)
        den_i = np.zeros((nd, 2, tree.n_src), dtype=np.float64)
        den_r[:, 0, :] = np.real(a_flat)
        den_i[:, 0, :] = np.imag(a_flat)
        den_r[:, 1, :] = np.real(b_flat)
        den_i[:, 1, :] = np.imag(b_flat)
        mp_lr = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
        mp_li = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
        p2m_kern = _get_classical_native_kernel("fmm2d_cauchy_p2m")
        p2m_kern(
            cx=plan.leaf_cx,
            cy=plan.leaf_cy,
            inv_r=plan.leaf_inv_r,
            sx=plan.leaf_sx_rows,
            sy=plan.leaf_sy_rows,
            q_idx=plan.leaf_idx_rows,
            den_r=den_r,
            den_i=den_i,
            km1_val=km1_val,
            mp_r=mp_lr,
            mp_i=mp_li,
        )
        mp_r[plan.src_leaves] = mp_lr
        mp_i[plan.src_leaves] = mp_li
    t1 = time.perf_counter()

    # 2. M2M
    exps = np.arange(p + 1, dtype=np.int32)
    for _lv, pa, ca, z0 in plan.m2m_levels:
        zp = np.power(z0[:, None], exps[None, :])
        out_r = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        aot_lib.classical_fmm2d_cauchy_m2m_f64(
            np.ascontiguousarray(mp_r[ca]),
            np.ascontiguousarray(mp_i[ca]),
            np.ascontiguousarray(np.real(zp)),
            np.ascontiguousarray(np.imag(zp)),
            rpow,
            inv_k,
            binom,
            out_r,
            out_i,
        )
        np.add.at(mp_r, pa, out_r)
        np.add.at(mp_i, pa, out_i)
    t2 = time.perf_counter()

    # 3. M2L
    if plan.has_list2:
        m2l_kern = _get_classical_native_kernel(
            "fmm2d_lap_m2l_ragged", is_cauchy=True
        )
        m2l_kern(
            cx=plan.cx,
            cy=plan.cy,
            rb=plan.rb,
            list2_src=plan.list2_rows,
            mp_r=mp_r,
            mp_i=mp_i,
            inv_k=inv_k,
            alt_sgn=alt_sgn,
            binom_m2l=binom_m2l,
            loc_r=loc_r,
            loc_i=loc_i,
        )
    t3 = time.perf_counter()

    # 4. List-3 M2P
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    if tree.list3_boxes.size > 0:
        mp_c = mp_r + 1j * mp_i
        for b_val in tree.leaf_boxes:
            bi = int(b_val)
            ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
            t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
            if le <= ls or t1_b <= t0_b:
                continue
            zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
            for ki in range(ls, le):
                s = int(tree.list3_boxes[ki])
                rs = plan.r_lvl[int(tree.level[s])]
                inv_rs = 1.0 / rs
                zd = zt - (plan.cx[s] + 1j * plan.cy[s])
                w = rs / zd
                wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
                f0[:, t0_b:t1_b] += mp_c[s, :, 1:] @ wp.T
                if f1 is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    f1[:, t0_b:t1_b] -= (
                        inv_rs
                        * (w * w)[None, :]
                        * ((mp_c[s, :, 1:] * ks[None, :]) @ wp_m1.T)
                    )
                if f2 is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    f2[:, t0_b:t1_b] += (
                        (inv_rs * inv_rs)
                        * (w**3)[None, :]
                        * ((mp_c[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T)
                    )
    t4 = time.perf_counter()

    # 5. List-4 P2L
    if tree.list4_boxes.size > 0:
        ls_arr = np.arange(0, p + 1, dtype=np.float64)
        sgn_l4 = np.where((np.arange(0, p + 1) & 1) == 0, 1.0, -1.0)
        for bi in range(tree.n_boxes):
            ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
            if le <= ls:
                continue
            rb_i = plan.r_lvl[int(tree.level[bi])]
            inv_rb_i = 1.0 / rb_i
            zb = plan.cx[bi] + 1j * plan.cy[bi]
            for ki in range(ls, le):
                s = int(tree.list4_boxes[ki])
                s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
                z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
                u = rb_i / z0
                up = np.power(u[:, None], np.arange(1, p + 3)[None, :])
                add_c = ((a_flat[:, s0:s1] * inv_rb_i) @ up[:, : p + 1]) * sgn_l4[None, :]
                add_c += (
                    (b_flat[:, s0:s1] * (inv_rb_i * inv_rb_i)) @ up[:, 1 : p + 2]
                ) * (sgn_l4 * (ls_arr + 1.0))[None, :]
                loc_r[bi] += np.real(add_c)
                loc_i[bi] += np.imag(add_c)
    t5 = time.perf_counter()

    # 6. L2L
    for _lv, pa, ca, e0 in plan.l2l_levels:
        ep = np.power(e0[:, None], exps[None, :])
        out_r = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        aot_lib.classical_fmm2d_lap_l2l_f64(
            np.ascontiguousarray(loc_r[pa]),
            np.ascontiguousarray(loc_i[pa]),
            np.ascontiguousarray(np.real(ep)),
            np.ascontiguousarray(np.imag(ep)),
            rpow,
            binom,
            out_r,
            out_i,
        )
        loc_r[ca] += out_r
        loc_i[ca] += out_i
    t6 = time.perf_counter()

    # 7. L2P
    if tree.n_tgt > 0:
        out_l2p = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64)
        l2p_kern = _get_classical_native_kernel("fmm2d_lap_l2p_indexed")
        l2p_kern(
            wr=plan.tgt_wr,
            wi=plan.tgt_wi,
            inv_rb=plan.tgt_inv_rb,
            tgt_box=plan.tgt_box,
            loc_r=loc_r,
            loc_i=loc_i,
            k_val=k_val,
            k2_val=k2_val,
            scale=1.0,
            out=out_l2p,
        )
        f0 += out_l2p[:, 0, :] + 1j * out_l2p[:, 1, :]
        if f1 is not None:
            f1 += out_l2p[:, 2, :] + 1j * out_l2p[:, 3, :]
        if f2 is not None:
            f2 += out_l2p[:, 4, :] + 1j * out_l2p[:, 5, :]
    t7 = time.perf_counter()
    return f0, f1, f2, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)
