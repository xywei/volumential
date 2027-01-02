# SPDX-License-Identifier: MIT
"""Loopty 2D Laplace and Cauchy far-field tree plans and evaluators."""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm import AdaptiveTree
from volumential.fmm.adaptive_native_fmm._numpy_eval import (
    _eval_holo2d_list3_np,
    _eval_holo2d_list4_np,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _binom_table_2d,
    _build_tile_plan_from_pairs,
    _f64,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _run_list1_2d_lap_loopty,
)


@dataclass(frozen=True)
class _Lap2DTreePlan:
    """Cached 2D tree CSR & geometry tables for 2D Laplace/Cauchy far-field."""

    r_lvl: tuple[float, ...]
    cx: np.ndarray
    cy: np.ndarray
    rb: np.ndarray
    src_leaves: np.ndarray
    leaf_cx: np.ndarray
    leaf_cy: np.ndarray
    leaf_inv_r: np.ndarray
    leaf_sx_rows: Any
    leaf_sy_rows: Any
    leaf_idx_rows: Any
    list2_rows: Any
    has_list2: bool
    m2m_levels: tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray], ...]
    l2l_levels: tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray], ...]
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
        0.5 * tree.root_extent / float(1 << lv)
        for lv in range(tree.max_depth + 2)
    )
    cx, cy = _f64(tree.centers[:, 0]), _f64(tree.centers[:, 1])
    rb = _f64(np.asarray(r_lvl, dtype=np.float64)[tree.level])
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    s_lv, sx_c, sy_c, idx_c, lens = [], [], [], [], []
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 > s0:
            s_lv.append(bi)
            sx_c.append(sx[s0:s1])
            sy_c.append(sy[s0:s1])
            idx_c.append(np.arange(s0, s1, dtype=np.int32))
            lens.append(s1 - s0)
    src_leaves = np.asarray(s_lv, dtype=np.intp)
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    if lens:
        np.cumsum(lens, out=offs[1:])
    offs.setflags(write=False)
    if src_leaves.size > 0:
        idx_cat = np.ascontiguousarray(np.concatenate(idx_c), dtype=np.int32)
        idx_cat.setflags(write=False)
        leaf_sx_r = Rows(_f64(np.concatenate(sx_c)), offsets=offs)
        leaf_sy_r = Rows(_f64(np.concatenate(sy_c)), offsets=offs)
        leaf_idx_r = Rows(idx_cat, offsets=offs)
        leaf_cx, leaf_cy = _f64(cx[src_leaves]), _f64(cy[src_leaves])
        leaf_inv_r = _f64(1.0 / rb[src_leaves])
    else:
        leaf_sx_r = leaf_sy_r = leaf_idx_r = None
        leaf_cx = leaf_cy = leaf_inv_r = np.empty(0, dtype=np.float64)

    has_list2 = bool(tree.list2_boxes.size > 0)
    list2_rows = None
    if has_list2:
        l2_b = np.ascontiguousarray(tree.list2_boxes, dtype=np.int32)
        l2_o = np.ascontiguousarray(tree.list2_offsets, dtype=np.int64)
        l2_b.setflags(write=False)
        l2_o.setflags(write=False)
        list2_rows = Rows(l2_b, offsets=l2_o)

    def _collect(lv_rng: range, st: np.ndarray, en: np.ndarray) -> tuple[Any, ...]:
        out = []
        for lv in lv_rng:
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            edges = [
                (bi, int(tree.children[bi, ch]))
                for bi in range(b0, b1)
                if not tree.is_leaf[bi] and en[bi] > st[bi]
                for ch in range(4)
                if tree.children[bi, ch] >= 0
                and en[int(tree.children[bi, ch])] > st[int(tree.children[bi, ch])]
            ]
            if edges:
                pa = np.asarray([e[0] for e in edges], dtype=np.intp)
                ca = np.asarray([e[1] for e in edges], dtype=np.intp)
                z0 = ((cx[ca] - cx[pa]) + 1j * (cy[ca] - cy[pa])) / r_lvl[lv]
                out.append((lv, pa, ca, z0))
        return tuple(out)

    m2m_lvls = _collect(
        range(tree.max_depth - 1, 1, -1), tree.src_start, tree.src_end
    )
    l2l_lvls = _collect(range(2, tree.max_depth), tree.tgt_start, tree.tgt_end)

    n_tgt = int(tree.n_tgt)
    tgt_box = np.zeros(n_tgt, dtype=np.int32)
    tgt_wr, tgt_wi, tgt_inv_rb = (np.zeros(n_tgt) for _ in range(3))
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 > t0:
            ir = 1.0 / rb[bi]
            tgt_box[t0:t1], tgt_inv_rb[t0:t1] = bi, ir
            tgt_wr[t0:t1], tgt_wi[t0:t1] = (tx[t0:t1] - cx[bi]) * ir, (
                ty[t0:t1] - cy[bi]
            ) * ir
    tgt_box.setflags(write=False)

    plan = _Lap2DTreePlan(
        r_lvl, cx, cy, rb, src_leaves, leaf_cx, leaf_cy, leaf_inv_r, leaf_sx_r,
        leaf_sy_r, leaf_idx_r, list2_rows, has_list2, m2m_lvls, l2l_lvls,
        tgt_box, tgt_wr, tgt_wi, tgt_inv_rb,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_lap2d_plan = plan  # type: ignore[attr-defined]
    return plan


def _group_m2m_parent_slots(pa: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition child-to-parent indices into disjoint slots."""
    s_pa: list[list[int]] = []
    s_idx: list[list[int]] = []
    seen: dict[int, int] = {}
    for idx, p_raw in enumerate(pa.tolist()):
        p_id = int(p_raw)
        slot = seen.get(p_id, 0)
        seen[p_id] = slot + 1
        if slot == len(s_pa):
            s_pa.append([])
            s_idx.append([])
        s_pa[slot].append(p_id)
        s_idx[slot].append(idx)
    return [
        (np.asarray(pl, np.intp), np.asarray(il, np.intp))
        for pl, il in zip(s_pa, s_idx, strict=True)
    ]


def _get_lap2d_far_workspace(
    tree: AdaptiveTree, plan: _Lap2DTreePlan, p: int, nd: int, scale: float, *,
    has_chg: bool = True, has_dip: bool = True, is_cauchy: bool = False,
) -> dict[str, Any]:
    """Return cached pre-bound 2D Laplace or Cauchy far-field workspace."""
    key = (
        "cauchy2d" if is_cauchy else "lap2d",
        int(p), int(nd), float(scale), bool(has_chg), bool(has_dip),
    )
    if key in plan.bound_cache:
        return plan.bound_cache[key]
    binom, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, km1_val = (
        _binom_table_2d(p)
    )
    mp_r, mp_i, loc_r, loc_i = (
        np.zeros((tree.n_boxes, nd, p + 1)) for _ in range(4)
    )
    mp_lr, mp_li = (np.zeros((plan.src_leaves.size, nd, p + 1)) for _ in range(2))
    src_den = None if is_cauchy else np.zeros((nd, 3, tree.n_src))
    den_r = np.zeros((nd, 2, tree.n_src)) if is_cauchy else None
    den_i = np.zeros((nd, 2, tree.n_src)) if is_cauchy else None

    b_p2m = None
    if plan.src_leaves.size > 0:
        par = plan.src_leaves.size >= 128
        common_p2m = {
            "cx": plan.leaf_cx, "cy": plan.leaf_cy, "inv_r": plan.leaf_inv_r,
            "sx": plan.leaf_sx_rows, "sy": plan.leaf_sy_rows,
            "q_idx": plan.leaf_idx_rows, "mp_r": mp_lr, "mp_i": mp_li,
        }
        if is_cauchy:
            b_p2m = _get_classical_native_kernel(
                "fmm2d_cauchy_p2m", parallel=par
            ).bind(den_r=den_r, den_i=den_i, km1_val=km1_val, **common_p2m)
        else:
            b_p2m = _get_classical_native_kernel(
                "fmm2d_lap_p2m", has_chg=True, has_dip=bool(has_dip), parallel=par
            ).bind(src_den=src_den, inv_k=inv_k, **common_p2m)

    b_m2l = (
        _get_classical_native_kernel(
            "fmm2d_lap_m2l_ragged", is_cauchy=is_cauchy,
            parallel=tree.n_boxes >= 32,
        ).bind(
            cx=plan.cx, cy=plan.cy, rb=plan.rb, list2_src=plan.list2_rows,
            mp_r=mp_r, mp_i=mp_i, inv_k=inv_k, alt_sgn=alt_sgn,
            binom_m2l=binom_m2l, loc_r=loc_r, loc_i=loc_i,
        )
        if plan.has_list2
        else None
    )
    out_l2p = np.zeros((nd, 6, tree.n_tgt))
    b_l2p = (
        _get_classical_native_kernel(
            "fmm2d_lap_l2p_indexed", parallel=tree.n_tgt >= 4096
        ).bind(
            wr=plan.tgt_wr, wi=plan.tgt_wi, inv_rb=plan.tgt_inv_rb,
            tgt_box=plan.tgt_box, loc_r=loc_r, loc_i=loc_i, k_val=k_val,
            k2_val=k2_val, scale=float(scale), out=out_l2p,
        )
        if tree.n_tgt > 0
        else None
    )

    exps = np.arange(p + 1, dtype=np.int32)
    m2m_seq = _get_classical_native_kernel(
        "fmm2d_lap_m2m", is_cauchy=is_cauchy, parallel=False
    )
    l2l_seq = _get_classical_native_kernel("fmm2d_lap_l2l", parallel=False)
    m2m_steps, l2l_steps = [], []
    for _lv, pa, ca, z0 in plan.m2m_levels:
        zp = np.power(z0[:, None], exps[None, :])
        zpr, zpi = _f64(np.real(zp)), _f64(np.imag(zp))
        inr, ini, outr, outi = (np.empty((ca.size, nd, p + 1)) for _ in range(4))
        bm = (
            m2m_seq.bind(inr, ini, zpr, zpi, rpow, inv_k, binom, outr, outi)
            if ca.size < 128
            else None
        )
        m2m_steps.append(
            (_group_m2m_parent_slots(pa), ca, zpr, zpi, inr, ini, outr, outi, bm)
        )
    for _lv, pa, ca, e0 in plan.l2l_levels:
        ep = np.power(e0[:, None], exps[None, :])
        epr, epi = _f64(np.real(ep)), _f64(np.imag(ep))
        inr, ini, outr, outi = (np.empty((ca.size, nd, p + 1)) for _ in range(4))
        bl = (
            l2l_seq.bind(inr, ini, epr, epi, rpow, binom, outr, outi)
            if ca.size < 128
            else None
        )
        l2l_steps.append((pa, ca, epr, epi, inr, ini, outr, outi, bl))

    ws = {
        "binom": binom, "inv_k": inv_k, "rpow": rpow, "mp_r": mp_r, "mp_i": mp_i,
        "loc_r": loc_r, "loc_i": loc_i, "src_den": src_den, "den_r": den_r,
        "den_i": den_i, "mp_lr": mp_lr, "mp_li": mp_li, "out_l2p": out_l2p,
        "b_p2m": b_p2m, "b_m2l": b_m2l, "b_l2p": b_l2p, "m2m_steps": m2m_steps,
        "l2l_steps": l2l_steps,
    }
    plan.bound_cache[key] = ws
    return ws


def _run_2d_holo_far_loopty(
    tree: AdaptiveTree, *, is_cauchy: bool, order: int, nd: int, scale: float,
    pg: int, q_soa: np.ndarray | None = None, d_soa: np.ndarray | None = None,
    a_flat: np.ndarray | None = None, b_flat: np.ndarray | None = None,
    pot: np.ndarray | None = None, grad: np.ndarray | None = None,
    hess: np.ndarray | None = None, list3_p2p_threshold: int | None = None,
    list4_p2p_threshold: int | None = None,
) -> tuple[
    np.ndarray | None, np.ndarray | None, np.ndarray | None,
    tuple[float, float, float, float, float, float, float],
]:
    """Shared 7-stage Loopty far-field driver for 2D Laplace and Cauchy."""
    p = max(2, int(order))
    plan, aot_lib = _get_lap2d_tree_plan(tree), _get_classical_aot_lib()
    ws = _get_lap2d_far_workspace(
        tree, plan, p, nd, float(scale), has_chg=(q_soa is not None),
        has_dip=(d_soa is not None), is_cauchy=is_cauchy,
    )
    mp_r, mp_i, loc_r, loc_i = ws["mp_r"], ws["mp_i"], ws["loc_r"], ws["loc_i"]
    for arr in (mp_r, mp_i, loc_r, loc_i):
        arr.fill(0.0)
    cdt = np.complex128
    f0 = np.zeros((nd, tree.n_tgt), cdt) if is_cauchy else None
    f1 = np.zeros((nd, tree.n_tgt), cdt) if (is_cauchy and pg >= 2) else None
    f2 = np.zeros((nd, tree.n_tgt), cdt) if (is_cauchy and pg == 3) else None

    ts = [time.perf_counter()]
    if ws["b_p2m"] is not None:
        if is_cauchy:
            assert a_flat is not None and b_flat is not None
            ws["den_r"][:, 0, :], ws["den_i"][:, 0, :] = (
                np.real(a_flat), np.imag(a_flat)
            )
            ws["den_r"][:, 1, :], ws["den_i"][:, 1, :] = (
                np.real(b_flat), np.imag(b_flat)
            )
        else:
            ws["src_den"].fill(0.0)
            if q_soa is not None:
                ws["src_den"][:, 0, :] = q_soa
            if d_soa is not None:
                ws["src_den"][:, 1:3, :] = d_soa
        ws["mp_lr"].fill(0.0)
        ws["mp_li"].fill(0.0)
        ws["b_p2m"]()
        mp_r[plan.src_leaves], mp_i[plan.src_leaves] = ws["mp_lr"], ws["mp_li"]
    ts.append(time.perf_counter())

    aot_m2m = (
        aot_lib.classical_fmm2d_cauchy_m2m_f64
        if is_cauchy
        else aot_lib.classical_fmm2d_lap_m2m_f64
    )
    for slots, ca, zpr, zpi, inr, ini, outr, outi, b_m2m in ws["m2m_steps"]:
        inr[:], ini[:] = mp_r[ca], mp_i[ca]
        outr.fill(0.0)
        outi.fill(0.0)
        if b_m2m is not None:
            b_m2m()
        else:
            aot_m2m(
                inr, ini, zpr, zpi, ws["rpow"], ws["inv_k"], ws["binom"], outr, outi
            )
        for pa_s, idx_s in slots:
            mp_r[pa_s] += outr[idx_s]
            mp_i[pa_s] += outi[idx_s]
    ts.append(time.perf_counter())

    if ws["b_m2l"] is not None:
        ws["b_m2l"]()
    ts.append(time.perf_counter())

    dflt2 = max(8, p // 2)
    l3_th = dflt2 if list3_p2p_threshold is None else int(list3_p2p_threshold)
    l4_th = dflt2 if list4_p2p_threshold is None else int(list4_p2p_threshold)

    def _run_small_p2p(
        boxes: Any, offs: np.ndarray, srcs: np.ndarray, pred: Any
    ) -> None:
        tb_l, of_l, sr_l = [], [0], []
        for b_raw in boxes:
            bi = int(b_raw)
            cur = [
                int(srcs[ki])
                for ki in range(int(offs[bi]), int(offs[bi + 1]))
                if pred(bi, int(srcs[ki]))
            ]
            if cur:
                tb_l.append(bi)
                sr_l.extend(cur)
                of_l.append(len(sr_l))
        if sr_l:
            assert pot is not None
            tb_a = np.asarray(tb_l, dtype=np.int64)
            of_a = np.asarray(of_l, dtype=np.int64)
            sr_a = np.asarray(sr_l, dtype=np.int64)
            _run_list1_2d_lap_loopty(
                tree, q_soa, d_soa, scale=scale, pg=pg, pot=pot, grad=grad,
                hess=hess, plan=_build_tile_plan_from_pairs(tree, tb_a, of_a, sr_a),
            )

    if tree.list3_boxes.size > 0:
        l3_small = (
            (lambda bi, s: (int(tree.src_end[s]) - int(tree.src_start[s])) <= l3_th)
            if (not is_cauchy and l3_th > 0)
            else None
        )
        if l3_small is not None:
            _run_small_p2p(
                tree.leaf_boxes, tree.list3_offsets, tree.list3_boxes, l3_small
            )
        _eval_holo2d_list3_np(
            tree, plan.r_lvl, mp_r + 1j * mp_i, p, scale, pg, is_cauchy,
            f0, f1, f2, pot, grad, hess, skip_pair=l3_small,
        )
    ts.append(time.perf_counter())

    if tree.list4_boxes.size > 0:
        l4_small = (
            (
                lambda bi, s: bool(tree.is_leaf[bi])
                and (
                    (int(tree.src_end[s]) - int(tree.src_start[s])) <= l4_th
                    or (int(tree.tgt_end[bi]) - int(tree.tgt_start[bi])) <= l4_th
                )
            )
            if (not is_cauchy and l4_th > 0)
            else None
        )
        if l4_small is not None:
            _run_small_p2p(
                range(tree.n_boxes), tree.list4_offsets, tree.list4_boxes, l4_small
            )
        _eval_holo2d_list4_np(
            tree, plan.r_lvl, p, is_cauchy, q_soa, d_soa, a_flat, b_flat,
            loc_r, loc_i, skip_pair=l4_small,
        )
    ts.append(time.perf_counter())

    for pa, ca, epr, epi, inr, ini, outr, outi, b_l2l in ws["l2l_steps"]:
        inr[:], ini[:] = loc_r[pa], loc_i[pa]
        outr.fill(0.0)
        outi.fill(0.0)
        if b_l2l is not None:
            b_l2l()
        else:
            aot_lib.classical_fmm2d_lap_l2l_f64(
                inr, ini, epr, epi, ws["rpow"], ws["binom"], outr, outi
            )
        loc_r[ca] += outr
        loc_i[ca] += outi
    ts.append(time.perf_counter())

    if ws["b_l2p"] is not None:
        out_l2p = ws["out_l2p"]
        out_l2p.fill(0.0)
        ws["b_l2p"]()
        if is_cauchy:
            assert f0 is not None
            f0 += out_l2p[:, 0, :] + 1j * out_l2p[:, 1, :]
            if f1 is not None:
                f1 += out_l2p[:, 2, :] + 1j * out_l2p[:, 3, :]
            if f2 is not None:
                f2 += out_l2p[:, 4, :] + 1j * out_l2p[:, 5, :]
        else:
            assert pot is not None
            pot += out_l2p[:, 0, :]
            if grad is not None:
                grad[:, 0, :] += out_l2p[:, 2, :]
                grad[:, 1, :] -= out_l2p[:, 3, :]
            if hess is not None:
                hess[:, 0, :] += out_l2p[:, 4, :]
                hess[:, 1, :] -= out_l2p[:, 5, :]
                hess[:, 2, :] -= out_l2p[:, 4, :]
    ts.append(time.perf_counter())
    st = tuple(ts[i + 1] - ts[i] for i in range(7))
    return f0, f1, f2, st  # type: ignore[return-value]


def _eval_lap2d_far_loopty(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    order: int, scale: float, pg: int, pot: np.ndarray, grad: np.ndarray | None,
    hess: np.ndarray | None, list3_p2p_threshold: int | None = None,
    list4_p2p_threshold: int | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """Run 2D Laplace far-field via pre-bound Loopty kernels."""
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    return _run_2d_holo_far_loopty(
        tree, is_cauchy=False, order=order, nd=nd, scale=scale, pg=pg,
        q_soa=q_soa, d_soa=d_soa, pot=pot, grad=grad, hess=hess,
        list3_p2p_threshold=list3_p2p_threshold,
        list4_p2p_threshold=list4_p2p_threshold,
    )[3]


def _eval_cauchy2d_far_loopty(
    tree: AdaptiveTree, a_flat: np.ndarray, b_flat: np.ndarray,
    *, order: int, pg: int,
) -> tuple[
    np.ndarray, np.ndarray | None, np.ndarray | None,
    tuple[float, float, float, float, float, float, float],
]:
    """Run 2D holomorphic Cauchy far-field via Loopty kernels."""
    f0, f1, f2, st = _run_2d_holo_far_loopty(
        tree, is_cauchy=True, order=order, nd=int(a_flat.shape[0]), scale=1.0,
        pg=pg, a_flat=a_flat, b_flat=b_flat,
    )
    assert f0 is not None
    return f0, f1, f2, st
