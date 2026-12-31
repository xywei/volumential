# SPDX-License-Identifier: MIT
"""Unified FMM stage executors and helpers for the sumpy-based ``fpnd`` wrangler."""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from typing import Any

import numpy as np

import pyopencl as cl
import pyopencl.array as cl_array
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.fmm import SumpyExpansionWrangler

from volumential._runtime.device import to_host
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.list4 import apply_geometry_groups, build_geometry_groups
from volumential.fmm.native_driver._m2l import (
    _gather_and_preproc,
    _prepare_m2l_level,
    _preproc_and_fft,
    _run_m2l_and_postprocess,
)
from volumential.tables.list1 import apply_list1_tables, apply_list1_tables_batch


logger = logging.getLogger("volumential.fmm.sumpy")
_SUMPY_BASE_RUN_OPENCL_FFT = SumpyExpansionWrangler.run_opencl_fft


def _pkg_attr(name: str, default: Any) -> Any:
    val = getattr(sys.modules.get("volumential.fmm.sumpy"), name, None)
    return default if val is None else val


def _clone_source_side_tree_as_targets(tree: Any, queue: cl.CommandQueue):
    req = (
        "user_source_ids", "sources", "box_source_starts",
        "box_source_counts_nonchild", "box_source_counts_cumul",
    )
    if any(getattr(tree, k, None) is None for k in req):
        return None
    if (usrc := to_host(queue, tree.user_source_ids)) is None:
        return None
    inv = np.empty_like(usrc)
    inv[usrc] = np.arange(len(usrc), dtype=usrc.dtype)
    bmin = getattr(tree, "box_source_bounding_box_min", None)
    bmax = getattr(tree, "box_source_bounding_box_max", None)
    try:
        return replace(
            tree, sources_are_targets=True, targets=tree.sources,
            target_radii=tree.source_radii,
            sorted_target_ids=cl_array.to_device(queue, np.ascontiguousarray(inv)),
            box_target_starts=tree.box_source_starts,
            box_target_counts_nonchild=tree.box_source_counts_nonchild,
            box_target_counts_cumul=tree.box_source_counts_cumul,
            box_target_bounding_box_min=(
                bmin if bmin is not None
                else getattr(tree, "box_target_bounding_box_min", None)
            ),
            box_target_bounding_box_max=(
                bmax if bmax is not None
                else getattr(tree, "box_target_bounding_box_max", None)
            ),
        )
    except TypeError:
        return None


def _gather_coordinates(queue: cl.CommandQueue, sources: Any, indices: np.ndarray):
    gd = cl_array.to_device(queue, indices.reshape(-1))
    return np.stack([
        ax.with_queue(queue)[gd].get().reshape(indices.shape) for ax in sources
    ])


def _upload_upsampled_device(queue: cl.CommandQueue, up: Any) -> tuple:
    dev = lambda a: cl_array.to_device(queue, a)  # noqa: E731
    return (
        up, dev(up.gather), dev(up.matrix),
        {
            "sources": obj_array_1d([
                dev(up.sources[i]) for i in range(up.sources.shape[0])
            ]),
            "box_source_starts": dev(up.box_source_starts),
            "box_source_counts_nonchild": dev(up.box_source_counts_nonchild),
        },
    )


def _apply_upsampled_weights(actx: Any, sw: Any, up: Any, g: Any, m: Any) -> Any:
    out = [up.upsample_device(actx, w, g, m) for w in sw]
    return obj_array_1d(out) if isinstance(sw, np.ndarray) else out


def _prepare_src_kw(
    wrangler: Any, actx: Any, boxes: BoxIndexArray, order: int | None,
    src_weights: FMMArray, kw: dict[str, Any],
) -> tuple[FMMArray, bool]:
    if (pl := wrangler._get_upsampled_source_device_payload(boxes, order)) is None:
        kw.update(wrangler.box_source_list_kwargs())
        return src_weights, False
    up, g, m, skw = pl
    kw.update(skw)
    return _apply_upsampled_weights(actx, src_weights, up, g, m), True


def _empty_stage(wrangler: Any, zero_method: str, t0: Any) -> StageResult:
    wrangler._last_stage_zero = True
    out = (
        None if getattr(wrangler, "_driver_skip_empty_stage_alloc", False)
        else getattr(wrangler, zero_method)(wrangler._actx)
    )
    return out, wrangler._stage_timing(t0)


def _pde_ready(wrangler: Any, *pairs: tuple[Any, str]) -> bool:
    return bool(
        wrangler._pde_conforming_active()
        and wrangler._pde_conforming_engine is not None
        and all(a is getattr(wrangler.traversal, attr) for a, attr in pairs)
    )


def _resolve_table_level(
    wrangler: Any, out_knl: Any, tbls: Any = None
) -> tuple[Any, float, int]:
    if tbls is None:
        rc = getattr(wrangler, "_kernel_repr_cache", None)
        kn = repr(out_knl) if rc is None else rc.setdefault(out_knl, repr(out_knl))
        tbls = wrangler.near_field_table[kn]
    ext0 = tbls[0].source_box_extent
    lev0 = int(np.round(np.log(wrangler.tree.root_extent / ext0) / np.log(2)))
    return tbls, ext0, lev0


def _nonempty_levels(wrangler: Any, cache_key: str, lstarts_ary: Any):
    ls = wrangler._host_level_starts(cache_key, lstarts_ary)
    for lv in range(wrangler.tree.nlevels):
        s0, s1 = int(ls[lv]), int(ls[lv + 1])
        if s0 != s1:
            yield lv, s0, s1


def _form_multipoles_sumpy_cached(
    wrangler: Any, actx: Any, level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray, src_weights: FMMArray,
) -> FMMArray:
    mpoles = wrangler.multipole_expansion_zeros(actx)
    kw = dict(wrangler.extra_kwargs)
    p2m_str, _ = _prepare_src_kw(
        wrangler, actx, source_boxes, wrangler.p2m_quadrature_order, src_weights, kw
    )
    for lv, s0, s1 in _nonempty_levels(
        wrangler, "p2m_level_starts", level_start_source_box_nrs
    ):
        bi, vw = wrangler.multipole_expansions_view(mpoles, lv)
        res = wrangler.tree_indep.p2m(wrangler.level_orders[lv])(
            actx, source_boxes=source_boxes[s0:s1],
            centers=wrangler.tree.box_centers, strengths=p2m_str,
            tgt_expansions=vw, tgt_base_ibox=bi,
            rscale=wrangler.level_to_rscale(lv), **kw,
        )
        assert res is vw
    return mpoles


def form_multipoles(
    wrangler: Any, level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray, src_weights: FMMArray,
) -> StageResult:
    """P2M: form multipole expansions in *source_boxes*."""
    if _pde_ready(
        wrangler, (level_start_source_box_nrs, "level_start_source_box_nrs"),
        (source_boxes, "source_boxes"),
    ) and (
        wrangler.p2m_quadrature_order is None
        or wrangler.p2m_quadrature_order <= wrangler.quad_order
    ):
        return wrangler._pde_conforming_engine.form_multipoles(
            level_start_source_box_nrs, source_boxes, src_weights
        )
    return wrangler._timed_sumpy_stage(
        _form_multipoles_sumpy_cached,
        level_start_source_box_nrs, source_boxes, src_weights,
    )


def _run_tree_translation_cached(
    wrangler: Any, lstarts_ary: BoxIndexArray, boxes_ary: BoxIndexArray,
    exps: FMMArray, *, is_m2m: bool,
) -> StageResult:
    t0, actx = wrangler._start_stage_timing(), wrangler._actx
    cattr = "_m2m_level_plan_cache" if is_m2m else "_l2l_level_plan_cache"
    cache = getattr(wrangler, cattr)
    if cache is None or cache[0] is not lstarts_ary or cache[1] is not boxes_ary:
        ls = wrangler._host_level_starts(
            "m2m_level_starts" if is_m2m else "l2l_level_starts", lstarts_ary
        )
        levels = (
            ((s, s - 1) for s in range(wrangler.tree.nlevels - 1, 2, -1))
            if is_m2m else ((t - 1, t) for t in range(1, wrangler.tree.nlevels))
        )
        kfn = wrangler.tree_indep.m2m if is_m2m else wrangler.tree_indep.l2l
        plan = [
            (
                sl, tl, kfn(wrangler.level_orders[sl], wrangler.level_orders[tl]),
                boxes_ary[int(ls[tl]) : int(ls[tl + 1])],
                wrangler.level_to_rscale(sl), wrangler.level_to_rscale(tl),
            )
            for sl, tl in levels if int(ls[tl]) != int(ls[tl + 1])
        ]
        cache = (lstarts_ary, boxes_ary, plan)
        setattr(wrangler, cattr, cache)
    vfn = (
        wrangler.multipole_expansions_view if is_m2m
        else wrangler.local_expansions_view
    )
    rkw = (
        {"box_child_ids": wrangler.tree.box_child_ids}
        if is_m2m else {"box_parent_ids": wrangler.tree.box_parent_ids}
    )
    for sl, tl, knl, tslice, srs, trs in cache[2]:
        sb, sv = vfn(exps, sl)
        tb, tv = vfn(exps, tl)
        res = knl(
            actx, src_expansions=sv, src_base_ibox=sb, tgt_expansions=tv,
            tgt_base_ibox=tb, target_boxes=tslice,
            centers=wrangler.tree.box_centers, src_rscale=srs, tgt_rscale=trs,
            **rkw, **wrangler.kernel_extra_kwargs,
        )
        assert res is tv
    return exps, wrangler._stage_timing(t0)


def coarsen_multipoles(
    wrangler: Any, level_start_source_parent_box_nrs: BoxIndexArray,
    source_parent_boxes: BoxIndexArray, mpoles: FMMArray,
) -> StageResult:
    """M2M: accumulate child multipole expansions into their parents."""
    return _run_tree_translation_cached(
        wrangler, level_start_source_parent_box_nrs, source_parent_boxes,
        mpoles, is_m2m=True,
    )


def refine_locals(
    wrangler: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray, local_exps: FMMArray,
) -> StageResult:
    """L2L: push each parent's local expansion down to its children."""
    return _run_tree_translation_cached(
        wrangler, level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes, local_exps, is_m2m=False,
    )


def eval_locals(
    wrangler: Any, level_start_target_box_nrs: BoxIndexArray,
    target_boxes: BoxIndexArray, local_exps: FMMArray,
) -> StageResult:
    """L2P: evaluate local expansions at targets."""
    if _pde_ready(
        wrangler, (level_start_target_box_nrs, "level_start_target_box_nrs"),
        (target_boxes, "target_boxes"),
    ):
        out_pot, wrangler._pde_accumulate_pot = wrangler._pde_accumulate_pot, None
        return wrangler._pde_conforming_engine.eval_locals(
            level_start_target_box_nrs, target_boxes, local_exps, out_pot=out_pot
        )
    t0, actx = wrangler._start_stage_timing(), wrangler._actx
    pot = wrangler.output_zeros(actx)
    kw = {**wrangler.kernel_extra_kwargs, **wrangler.box_target_list_kwargs()}
    for lv, s0, s1 in _nonempty_levels(
        wrangler, "l2p_level_starts", level_start_target_box_nrs
    ):
        bi, vw = wrangler.local_expansions_view(local_exps, lv)
        pres = wrangler.tree_indep.l2p(wrangler.level_orders[lv])(
            actx, src_expansions=vw, src_base_ibox=bi,
            target_boxes=target_boxes[s0:s1], centers=wrangler.tree.box_centers,
            result=pot, rscale=wrangler.level_to_rscale(lv), **kw,
        )
        for pi, ri in zip(pot, pres, strict=True):
            assert pi is ri
    return pot, wrangler._stage_timing(t0)


def eval_direct_single_out_kernel(
    wrangler: Any, out_pot: FMMArray, out_kernel: Any, target_boxes: BoxIndexArray,
    neighbor_source_boxes_starts: BoxIndexArray,
    neighbor_source_boxes_lists: BoxIndexArray, mode_coefs: FMMArray,
    near_field_tables: Any = None, list1_extra_kwargs: Any = None,
) -> tuple[FMMArray, object]:
    """Near-field (List 1) contribution to *out_pot* for one target kernel."""
    tbls, ext0, lev0 = _resolve_table_level(wrangler, out_kernel, near_field_tables)
    l1_kw = (
        wrangler.list1_extra_kwargs if list1_extra_kwargs is None
        else list1_extra_kwargs
    )
    res, evt = _pkg_attr("apply_list1_tables", apply_list1_tables)(
        wrangler, queue=wrangler.queue, tree=wrangler.tree, out_pot=out_pot,
        out_kernel=out_kernel, near_field_tables=tbls, list1_extra_kwargs=l1_kw,
        table_root_extent=ext0, table_starting_level=lev0,
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        mode_coefs=mode_coefs,
    )
    assert res is out_pot
    return out_pot, evt


def eval_direct(
    wrangler: Any, target_boxes: BoxIndexArray,
    neighbor_source_boxes_starts: BoxIndexArray,
    neighbor_source_boxes_lists: BoxIndexArray, mode_coefs: FMMArray,
) -> StageResult:
    """Near-field stage: PDE-conforming compressed List 1 or table pass."""
    if _pde_ready(
        wrangler, (target_boxes, "target_boxes"),
        (neighbor_source_boxes_starts, "neighbor_source_boxes_starts"),
        (neighbor_source_boxes_lists, "neighbor_source_boxes_lists"),
    ):
        return wrangler._pde_conforming_engine.eval_direct(
            mode_coefs, defer_decode=bool(wrangler._pde_defer_list1_decode)
        )
    t0, pot = wrangler._start_stage_timing(), wrangler.output_zeros()
    for i, knl in enumerate(wrangler.tree_indep.target_kernels):
        pot[i], _ = wrangler.eval_direct_single_out_kernel(
            pot[i], knl, target_boxes, neighbor_source_boxes_starts,
            neighbor_source_boxes_lists, mode_coefs,
        )
    return pot, wrangler._stage_timing(t0)


def eval_direct_batch(
    wrangler: Any, target_boxes: BoxIndexArray,
    neighbor_source_boxes_starts: BoxIndexArray,
    neighbor_source_boxes_lists: BoxIndexArray, mode_coefs_batch: Any, *,
    rhs_axis: int = 0,
) -> StageResult:
    """Batched multi-RHS List 1 via PDE-conforming or table GEMM kernels."""
    if _pde_ready(
        wrangler, (target_boxes, "target_boxes"),
        (neighbor_source_boxes_starts, "neighbor_source_boxes_starts"),
        (neighbor_source_boxes_lists, "neighbor_source_boxes_lists"),
    ):
        return wrangler._pde_conforming_engine.eval_direct_batch(
            mode_coefs_batch, defer_decode=bool(wrangler._pde_defer_list1_decode),
            rhs_axis=rhs_axis,
        )
    t0, is_tr = wrangler._start_stage_timing(), rhs_axis in (1, -1)
    is_dev = isinstance(mode_coefs_batch, cl_array.Array)
    n_rhs, ntgt = int(mode_coefs_batch.shape[1 if is_tr else 0]), int(wrangler.tree.ntargets)  # noqa: E501
    osh = (ntgt, n_rhs) if is_tr else (n_rhs, ntgt)
    pot: Any = obj_array_1d([
        cl_array.zeros(wrangler.queue, osh, dtype=wrangler.dtype) if is_dev
        else np.zeros(osh, dtype=wrangler.dtype)
        for _ in wrangler.tree_indep.target_kernels
    ])
    apply_b = _pkg_attr("apply_list1_tables_batch", apply_list1_tables_batch)
    for i, knl in enumerate(wrangler.tree_indep.target_kernels):
        tbls, ext0, lev0 = _resolve_table_level(wrangler, knl)
        pot[i], _ = apply_b(
            wrangler, queue=wrangler.queue, tree=wrangler.tree,
            out_pot_batch=pot[i], out_kernel=knl, near_field_tables=tbls,
            list1_extra_kwargs=wrangler.list1_extra_kwargs,
            table_root_extent=ext0, table_starting_level=lev0,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_source_boxes_starts,
            neighbor_source_boxes_lists=neighbor_source_boxes_lists,
            mode_coefs_batch=mode_coefs_batch, rhs_axis=rhs_axis,
        )
    return pot, wrangler._stage_timing(t0)


def resolve_m2l_max_work_bytes(wrangler: Any) -> int:
    """Return per-buffer M2L workspace byte budget for preprocessed/FFT M2L."""
    if wrangler.m2l_max_work_bytes is not None:
        return int(wrangler.m2l_max_work_bytes)
    raw = getattr(getattr(wrangler.queue, "device", None), "global_mem_size", None)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return min(4 * 1024**3, max(64 * 1024**2, raw // 16))
    return 1024**3


def multipole_to_local(
    wrangler: Any, level_start_target_box_nrs: BoxIndexArray,
    target_boxes: BoxIndexArray, src_box_starts: BoxIndexArray,
    src_box_lists: BoxIndexArray, mpole_exps: FMMArray,
) -> StageResult:
    """M2L: translate List 2 multipole expansions into local expansions."""
    t0, actx = wrangler._start_stage_timing(), wrangler._actx
    if not (
        wrangler.tree_indep.m2l_translation.use_preprocessing
        and wrangler.supports_translation_classes
    ):
        return SumpyExpansionWrangler.multipole_to_local(
            wrangler, actx, level_start_target_box_nrs, target_boxes,
            src_box_starts, src_box_lists, mpole_exps,
        ), wrangler._stage_timing(t0)

    local_exps = wrangler.local_expansion_zeros(actx)
    use_fft = bool(wrangler.tree_indep.m2l_translation.use_fft)
    pre_dt = np.dtype(wrangler.preprocessed_mpole_dtype)
    budget, queue = wrangler._resolve_m2l_max_work_bytes(), actx.queue

    pc = wrangler._m2l_level_plan_cache
    if (
        pc is None or pc[0] is not level_start_target_box_nrs
        or pc[1] is not target_boxes or pc[2] is not src_box_starts
        or pc[3] != budget or pc[4] is not wrangler.translation_classes_data
    ):
        tr_cls = wrangler.m2l_translation_class_level_start_box_nrs()
        tls, plans = wrangler.tree_level_start_box_nrs, []
        for lv, s0, s1 in _nonempty_levels(
            wrangler, "m2l_level_starts", level_start_target_box_nrs
        ):
            n_lb = int(tls[lv + 1]) - int(tls[lv])
            if tr_cls[lv] == tr_cls[lv + 1] or n_lb <= 0:
                continue
            if (lvl := _prepare_m2l_level(wrangler, lv)) is None:
                continue
            n_pre, n_post, _, _, pkw, _, pre_k, m2l_k, post_k, rscale = lvl
            plans.append((
                lv, s0, s1, n_lb, n_pre, n_post,
                max(n_pre, n_post, 1) * int(pre_dt.itemsize), pkw, pre_k, m2l_k,
                post_k, rscale, target_boxes[s0:s1], src_box_starts[s0 : s1 + 1],
            ))
        pc = (
            level_start_target_box_nrs, target_boxes, src_box_starts, budget,
            wrangler.translation_classes_data, plans,
        )
        wrangler._m2l_level_plan_cache = pc

    for (
        lv, s0, s1, n_lb, n_pre, n_post, bpb, pkw,
        pre_k, m2l_k, post_k, rscale, t_sl, st_sl,
    ) in pc[5]:
        sb, sv = wrangler.multipole_expansions_view(mpole_exps, lv)
        tb, tv = wrangler.local_expansions_view(local_exps, lv)
        if n_lb * bpb <= budget:
            pf = _preproc_and_fft(
                wrangler, actx, pre_k, sv, n_lb, n_pre, pre_dt, rscale, use_fft
            )
            _run_m2l_and_postprocess(
                wrangler, actx, queue, m2l_k, post_k, pf, int(sb), tv, None,
                n_lb, n_post, pre_dt, int(tb), t_sl, st_sl, src_box_lists,
                rscale, use_fft, pkw, {},
            )
            del pf
            continue
        n_tgts = s1 - s0
        ch_t = min(n_tgts, 1 << (max(1, budget // bpb).bit_length() - 1))
        cap_step = max(1, ch_t // 4)
        st_h = np.asarray(actx.to_numpy(st_sl), np.int64)
        tb_h = np.asarray(actx.to_numpy(t_sl), np.int64)
        s_dt, st_dt = np.dtype(src_box_lists.dtype), np.dtype(src_box_starts.dtype)
        seen, remap = np.zeros(n_lb, np.bool_), np.empty(n_lb, s_dt)
        lt_full = actx.from_numpy(np.arange(ch_t, dtype=target_boxes.dtype))
        tr_all = pkw["m2l_translation_classes_lists"]
        c_pre = {
            k: v for k, v in pkw.items() if k != "m2l_translation_classes_lists"
        }
        for c0 in range(0, n_tgts, ch_t):
            c1 = min(c0 + ch_t, n_tgts)
            e0, e1 = int(st_h[c0]), int(st_h[c1])
            if e0 == e1:
                continue
            n_ct = c1 - c0
            rel_s = np.asarray(actx.to_numpy(src_box_lists[e0:e1]), np.int64) - int(sb)  # noqa: E501
            seen[rel_s] = True
            us = np.flatnonzero(seen)
            seen[us] = False
            n_u = int(us.size)
            remap[us] = np.arange(n_u, dtype=s_dt)
            rm_d = actx.from_numpy(np.ascontiguousarray(remap[rel_s], s_dt))
            cs_d = actx.from_numpy(
                np.ascontiguousarray(st_h[c0 : c1 + 1] - e0, st_dt)
            )
            src_cap = (
                ((n_u + cap_step - 1) // cap_step) * cap_step if use_fft else n_u
            )
            pf = _gather_and_preproc(
                wrangler, actx, queue, pre_k, sv, us, src_cap, n_pre, pre_dt, rscale,
                use_fft,
            )
            _run_m2l_and_postprocess(
                wrangler, actx, queue, m2l_k, post_k, pf, 0, tv,
                tb_h[c0:c1] - int(tb), n_ct, n_post, pre_dt, 0, lt_full[:n_ct],
                cs_d, rm_d, rscale, use_fft,
                {**c_pre, "m2l_translation_classes_lists": tr_all[e0:e1]}, {},
            )
            del pf, rm_d, cs_d
    return local_exps, wrangler._stage_timing(t0)


def eval_multipoles(
    wrangler: Any, target_boxes_by_source_level: BoxIndexArray,
    source_boxes_by_level: BoxIndexArray, mpole_exps: FMMArray,
) -> StageResult:
    """M2P: evaluate List 3 multipole expansions at targets."""
    t0 = wrangler._start_stage_timing()
    if all(len(tb) == 0 for tb in target_boxes_by_source_level):
        return _empty_stage(wrangler, "output_zeros", t0)
    wrangler._last_stage_zero = False
    return SumpyExpansionWrangler.eval_multipoles(
        wrangler, wrangler._actx, target_boxes_by_source_level,
        source_boxes_by_level, mpole_exps,
    ), wrangler._stage_timing(t0)


def form_locals(
    wrangler: Any, level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray, lists: BoxIndexArray, src_weights: FMMArray,
) -> StageResult:
    """P2L: form local expansions from List 4 sources."""
    t0 = wrangler._start_stage_timing()
    if len(lists) == 0:
        return _empty_stage(wrangler, "local_expansion_zeros", t0)
    wrangler._last_stage_zero = False
    up = wrangler._get_list4_upsampled_sources(
        lists, lambda a: a.get(wrangler.queue),
        lambda s, idx: _gather_coordinates(wrangler.queue, s, idx),
        compute_fine_sources=not wrangler.list4_precompute,
    )
    if up is None:
        return SumpyExpansionWrangler.form_locals(
            wrangler, wrangler._actx, level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes, starts, lists, src_weights,
        ), wrangler._stage_timing(t0)
    if wrangler.list4_precompute:
        key = (
            up, target_or_target_parent_boxes, starts, lists,
            level_start_target_or_target_parent_box_nrs,
        )
        c = wrangler._list4_geometry_cache
        if c is None or any(a is not b for a, b in zip(key, c[0], strict=True)):
            wrangler._list4_geometry_cache = key, build_geometry_groups(
                wrangler, up, target_or_target_parent_boxes, starts, lists,
                level_starts=wrangler._actx.to_numpy(
                    level_start_target_or_target_parent_box_nrs
                ),
            )
        (weights,) = src_weights
        return (
            apply_geometry_groups(
                wrangler, wrangler._list4_geometry_cache[1], weights
            ),
            wrangler._stage_timing(t0),
        )
    dev = wrangler._list4_upsampled_device
    if dev is None or dev[0] is not up:
        dev = wrangler._list4_upsampled_device = _upload_upsampled_device(
            wrangler.queue, up
        )
    _, g, m, skw = dev
    actx = wrangler._actx
    up_w = _apply_upsampled_weights(actx, src_weights, up, g, m)
    local_exps = wrangler.local_expansion_zeros(actx)
    kw = {**wrangler.extra_kwargs, **skw}
    for lv, s0, s1 in _nonempty_levels(
        wrangler, "p2l_level_starts", level_start_target_or_target_parent_box_nrs
    ):
        bi, vw = wrangler.local_expansions_view(local_exps, lv)
        res = wrangler.tree_indep.p2l(wrangler.level_orders[lv])(
            actx, target_boxes=target_or_target_parent_boxes[s0:s1],
            source_box_starts=starts[s0 : s1 + 1], source_box_lists=lists,
            centers=wrangler.tree.box_centers, strengths=up_w,
            tgt_expansions=vw, tgt_base_ibox=bi,
            rscale=wrangler.level_to_rscale(lv), **kw,
        )
        assert res is vw
    return local_exps, wrangler._stage_timing(t0)


def eval_direct_p2p(
    wrangler: Any, target_boxes: BoxIndexArray, source_box_starts: BoxIndexArray,
    source_box_lists: BoxIndexArray, src_weights: FMMArray,
) -> StageResult:
    """Evaluate close-list interactions directly via P2P."""
    t0, pot = wrangler._start_stage_timing(), wrangler.output_zeros(wrangler._actx)
    if int(source_box_lists.size) == 0:
        return pot, wrangler._stage_timing(t0)
    kw = {
        **wrangler.extra_kwargs, **wrangler.self_extra_kwargs,
        **wrangler.box_target_list_kwargs(),
    }
    p2p_str, upsampled = _prepare_src_kw(
        wrangler, wrangler._actx, source_box_lists,
        wrangler.close_quadrature_order, src_weights, kw,
    )
    max_ns = wrangler.max_nsources_in_one_box
    if upsampled:
        max_ns = int(wrangler.close_quadrature_order) ** wrangler.tree.dimensions
        if wrangler.tree_indep.exclude_self:
            if wrangler._no_exclude_target_to_source_dev is None:
                wrangler._no_exclude_target_to_source_dev = cl_array.to_device(
                    wrangler.queue, np.full(wrangler.tree.ntargets, -1, np.int32)
                )
            kw["target_to_source"] = wrangler._no_exclude_target_to_source_dev
    elif isinstance(kw.get("target_to_source"), np.ndarray):
        kw["target_to_source"] = cl_array.to_device(
            wrangler.queue, kw["target_to_source"]
        )
    pres = wrangler.tree_indep.p2p()(
        wrangler._actx, target_boxes=target_boxes,
        source_box_starts=source_box_starts, source_box_lists=source_box_lists,
        strength=p2p_str, result=pot, max_nsources_in_one_box=max_ns,
        max_ntargets_in_one_box=wrangler.max_ntargets_in_one_box, **kw,
    )
    for pi, ri in zip(pot, pres, strict=True):
        assert pi is ri
    return pot, wrangler._stage_timing(t0)
