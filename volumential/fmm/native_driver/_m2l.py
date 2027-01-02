# SPDX-License-Identifier: MIT
"""Unified single- and multi-RHS List-2 (M2L) stage executors for native FMM."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import SumpyTimingFuture
from volumential._runtime.tensor_ops import gather_boxes, scatter_boxes
from volumential._runtime.traversal import TraversalPlan, _pairs_to_csr
from volumential.fmm.driver._helpers import _add_array_inplace, _CombinedTimingFuture
from volumential.fmm.native_driver._helpers import (
    _array_nbytes,
    _call_stage,
    _encode_list2_edge_classes,
    _is_sumpy_preprocessed_m2l,
    _m2l_work_layout,
    _map_rhs_pair,
    _require_pyopencl,
    _to_dev_if_queue,
    _to_host_np,
)
from volumential.fmm.native_driver.plan import (
    NativeFMMPlan,
    NativeTranslationClassesInfo,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.driver import FMMArray

def _query_list2_for_level(
    plan: TraversalPlan, totp_lev: np.ndarray, lev: int,
    dtt_cache: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    empty = np.empty(0, dtype=np.int32)
    if totp_lev.size == 0 or lev < 2:
        return empty, empty, dtt_cache
    if plan.resolved_mode == "dual_tree":
        if dtt_cache is None:
            dtt_cache = plan.query_list2_pairs(queue=None)
        at, as_ = dtt_cache
        mask = plan.geometry.box_levels[at] == lev if at.size > 0 else None
        if mask is None or not np.any(mask):
            return empty, empty, dtt_cache
        return (
            np.ascontiguousarray(at[mask], np.int32),
            np.ascontiguousarray(as_[mask], np.int32), dtt_cache,
        )
    return (*plan._query_list2_morton_for_boxes(totp_lev, queue=None), dtt_cache)

def _invalidate_m2l_tc_caches(wrangler: Any) -> None:
    if isinstance(inst := getattr(wrangler, "__dict__", None), dict):
        for a in list(inst):
            if a not in (
                "translation_classes_data", "supports_translation_classes",
            ) and ("translation_class" in a or "multipole_to_local_precompute" in a):
                inst.pop(a, None)
    if hasattr(wrangler, "_m2l_level_plan_cache"):
        wrangler._m2l_level_plan_cache = None

@contextmanager
def _with_native_tc(
    wrangler: Any, adapter: Any, queue: Any, *, require: bool = True
) -> Iterator[NativeTranslationClassesInfo | None]:
    if not require and not getattr(wrangler, "supports_translation_classes", False):
        yield None
        return
    orig = getattr(wrangler, "translation_classes_data", None)
    ntc = adapter.build_translation_classes_data(queue=queue)
    swapped = orig is not ntc and not isinstance(orig, NativeTranslationClassesInfo)
    if orig is not ntc:
        wrangler.translation_classes_data = ntc
        if swapped:
            _invalidate_m2l_tc_caches(wrangler)
    try:
        yield ntc
    finally:
        if swapped:
            wrangler.translation_classes_data = orig
            _invalidate_m2l_tc_caches(wrangler)

def _prepare_m2l_level(
    wrangler: Any, lev: int, *, use_real_layout: bool = False
) -> tuple[Any, ...] | None:
    ord_ = int(wrangler.level_orders[lev])
    if (nf := getattr(wrangler.tree_indep, "m2l_preproc_postproc_nexprs", None)):
        n_pre, n_post = nf(ord_)
    else:
        mp_e = wrangler.tree_indep.multipole_expansion(ord_)
        lc_e = wrangler.tree_indep.local_expansion(ord_)
        mt = lc_e.m2l_translation
        n_pre = int(mt.preprocess_multipole_nexprs(lc_e, mp_e))
        n_post = int(mt.postprocess_local_nexprs(lc_e, mp_e))
    pkw: dict[str, Any] = {}
    wrangler._add_m2l_precompute_kwargs(pkw, lev)
    if (dep := pkw.get("m2l_translation_classes_dependent_data")) is not None and dep.size == 0:  # noqa: E501
        return None
    n_work, w_dt, m2l_kw, ifft_kw = (
        _m2l_work_layout(wrangler, n_post) if use_real_layout
        else (n_post, np.dtype(wrangler.preprocessed_mpole_dtype), {}, {})
    )
    return (
        n_pre, n_post, n_work, w_dt, pkw, ifft_kw,
        wrangler.tree_indep.m2l_preprocess_mpole_kernel(ord_, ord_),
        wrangler.tree_indep.m2l(
            ord_, ord_, wrangler.supports_translation_classes, **m2l_kw
        ),
        wrangler.tree_indep.m2l_postprocess_local_kernel(ord_, ord_),
        wrangler.level_to_rscale(lev),
    )

def _preproc_and_fft(
    wrangler: Any, actx: Any, pre_knl: Any, src_exp: Any, n_rows: int,
    n_pre: int, dtype: np.dtype[Any], rscale: Any, use_fft: bool,
    wait_for: list[Any] | None = None,
) -> Any:
    buf = actx.np.zeros((n_rows, n_pre), dtype=dtype)
    pre_knl(
        actx, src_expansions=src_exp, preprocessed_src_expansions=buf,
        src_rscale=rscale, **({"wait_for": wait_for} if wait_for else {}),
        **wrangler.kernel_extra_kwargs,
    )
    if not use_fft:
        return buf
    fft_b = wrangler.run_opencl_fft(actx, buf, inverse=False)
    del buf
    return fft_b

def _gather_and_preproc(
    wrangler: Any, actx: Any, queue: Any, pre_knl: Any, src_view: Any,
    uniq_src: np.ndarray, cap: int, n_pre: int, pre_dt: np.dtype[Any],
    rscale: Any, use_fft: bool,
) -> Any:
    n_u = int(uniq_src.size)
    s_chk = actx.np.zeros((cap, int(src_view.shape[1])), dtype=wrangler.dtype)
    ud = _require_pyopencl()[1].to_device(
        queue, np.ascontiguousarray(uniq_src, np.int32)
    )
    _, g_ev = gather_boxes(queue, src_view, ud, out_dev=s_chk[:n_u])
    del ud
    out = _preproc_and_fft(
        wrangler, actx, pre_knl, s_chk, cap, n_pre, pre_dt, rscale, use_fft, [g_ev]
    )
    del s_chk
    return out

def _run_m2l_and_postprocess(
    wrangler: Any, actx: Any, queue: Any, m2l_knl: Any, post_knl: Any,
    src_exp: Any, src_base: int, tgt_view: Any, tgt_rel: np.ndarray | None,
    w_rows: int, n_work: int, w_dt: np.dtype[Any], tgt_base_arg: int,
    tgt_dev: Any, st_dev: Any, ls_dev: Any, rscale: Any, use_fft: bool,
    m2l_extra: dict[str, Any], ifft_kw: dict[str, Any],
) -> None:
    work = actx.np.zeros((w_rows, n_work), dtype=w_dt)
    m2l_knl(
        actx, src_expansions=src_exp, src_base_ibox=src_base, tgt_expansions=work,
        tgt_base_ibox=tgt_base_arg, target_boxes=tgt_dev, src_box_starts=st_dev,
        src_box_lists=ls_dev, centers=wrangler.tree.box_centers, src_rscale=rscale,
        tgt_rscale=rscale, **m2l_extra, **wrangler.kernel_extra_kwargs,
    )
    loc_ifft = (
        wrangler.run_opencl_fft(actx, work, inverse=True, **ifft_kw)
        if use_fft else work
    )
    if use_fft:
        del work
    t_out, contig = tgt_view, True
    if tgt_rel is not None:
        n_ct = int(tgt_rel.size)
        contig = (
            int(tgt_rel[-1]) - int(tgt_rel[0]) + 1 == n_ct
            and bool(np.all(np.diff(tgt_rel) == 1))
        )
        t_out = (
            tgt_view[int(tgt_rel[0]) : int(tgt_rel[0]) + n_ct] if contig
            else actx.np.zeros((n_ct, int(tgt_view.shape[1])), dtype=tgt_view.dtype)
        )
    post_knl(
        actx, tgt_expansions=t_out, tgt_expansions_before_postprocessing=loc_ifft,
        src_rscale=rscale, tgt_rscale=rscale, **wrangler.kernel_extra_kwargs,
    )
    if tgt_rel is not None and not contig:
        tr_d = _require_pyopencl()[1].to_device(
            queue, np.ascontiguousarray(tgt_rel, np.int32)
        )
        scatter_boxes(queue, t_out, tr_d, tgt_view, accumulate=False)
        del t_out, tr_d
    del loc_ifft

def _run_chunked_sumpy_m2l_level(
    wrangler: Any, actx: Any, queue: Any, sv: Any, sb: int, tv: Any, tb: int,
    n_lb: int, n_tgts: int, n_pre: int, n_post: int, bpb: int, budget: int,
    pre_dt: np.dtype[Any], use_fft: bool, pkw: dict[str, Any],
    pre_k: Any, m2l_k: Any, post_k: Any, rscale: Any,
    t_sl: Any, st_sl: Any, src_box_lists: Any,
) -> None:
    if n_lb * bpb <= budget:
        pf = _preproc_and_fft(
            wrangler, actx, pre_k, sv, n_lb, n_pre, pre_dt, rscale, use_fft
        )
        _run_m2l_and_postprocess(
            wrangler, actx, queue, m2l_k, post_k, pf, sb, tv, None, n_lb, n_post,
            pre_dt, tb, t_sl, st_sl, src_box_lists, rscale, use_fft, pkw, {},
        )
        del pf
        return
    ch_t = min(n_tgts, 1 << (max(1, budget // bpb).bit_length() - 1))
    cap_step = max(1, ch_t // 4)
    st_h = np.asarray(actx.to_numpy(st_sl), np.int64)
    tb_h = np.asarray(actx.to_numpy(t_sl), np.int64)
    s_dt, st_dt = np.dtype(src_box_lists.dtype), np.dtype(st_sl.dtype)
    seen, remap = np.zeros(n_lb, np.bool_), np.empty(n_lb, s_dt)
    lt_full = actx.from_numpy(np.arange(ch_t, dtype=t_sl.dtype))
    tr_all = pkw["m2l_translation_classes_lists"]
    c_pre = {k: v for k, v in pkw.items() if k != "m2l_translation_classes_lists"}
    for c0 in range(0, n_tgts, ch_t):
        c1 = min(c0 + ch_t, n_tgts)
        e0, e1 = int(st_h[c0]), int(st_h[c1])
        if e0 == e1:
            continue
        n_ct = c1 - c0
        rel_s = np.asarray(actx.to_numpy(src_box_lists[e0:e1]), np.int64) - sb
        seen[rel_s] = True
        us = np.flatnonzero(seen)
        seen[us] = False
        n_u = int(us.size)
        remap[us] = np.arange(n_u, dtype=s_dt)
        rm_d = actx.from_numpy(np.ascontiguousarray(remap[rel_s], s_dt))
        cs_d = actx.from_numpy(np.ascontiguousarray(st_h[c0 : c1 + 1] - e0, st_dt))
        cap = ((n_u + cap_step - 1) // cap_step) * cap_step if use_fft else n_u
        pf = _gather_and_preproc(
            wrangler, actx, queue, pre_k, sv, us, cap, n_pre, pre_dt, rscale, use_fft
        )
        _run_m2l_and_postprocess(
            wrangler, actx, queue, m2l_k, post_k, pf, 0, tv, tb_h[c0:c1] - tb,
            n_ct, n_post, pre_dt, 0, lt_full[:n_ct], cs_d, rm_d, rscale, use_fft,
            {**c_pre, "m2l_translation_classes_lists": tr_all[e0:e1]}, {},
        )
        del pf, rm_d, cs_d

def _execute_native_m2l_preprocessed_list(
    native_plan: NativeFMMPlan, wrangler: Any, mpole_exps_list: list[Any],
    actx: Any, queue: cl.CommandQueue,
) -> tuple[list[Any], Any, int]:
    cl = _require_pyopencl()[0]
    t_start = cl.enqueue_marker(queue)
    adapter, plan, geom = (
        native_plan.traversal, native_plan.traversal_plan, native_plan.geometry
    )
    lstarts = adapter._structural_host["level_start_target_or_target_parent_box_nrs"]
    totp_all = adapter._structural_host["target_or_target_parent_boxes"]
    n_rhs = len(mpole_exps_list)
    locs = [wrangler.local_expansion_zeros(actx) for _ in range(n_rhs)]
    use_fft = bool(wrangler.tree_indep.m2l_translation.use_fft)
    pre_dt = np.dtype(wrangler.preprocessed_mpole_dtype)
    budget = (
        wrangler._resolve_m2l_max_work_bytes()
        if hasattr(wrangler, "_resolve_m2l_max_work_bytes") else 512 * 1024 * 1024
    )
    box_ls = _to_host_np(wrangler.tree.level_start_box_nrs, queue)
    max_ch, peak_csr, dtt_c = max(1, int(native_plan.m2l_chunk_boxes)), 0, None
    with _with_native_tc(wrangler, adapter, queue) as ntc:
        assert ntc is not None
        tr_cls = wrangler.m2l_translation_class_level_start_box_nrs()
        for lev in range(2, adapter.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            n_lb = int(box_ls[lev + 1]) - int(box_ls[lev])
            if s0 == s1 or n_lb <= 0 or int(tr_cls[lev]) == int(tr_cls[lev + 1]):
                continue
            if (lvl := _prepare_m2l_level(wrangler, lev, use_real_layout=True)) is None:  # noqa: E501
                continue
            (n_pre, n_post, n_work, w_dt, pkw, ifft_kw,
             pre_k, m2l_k, post_k, rscale) = lvl
            ch_pre = {
                k: v for k, v in pkw.items() if k != "m2l_translation_classes_lists"
            }
            totp_lev = totp_all[s0:s1]
            n_tgts = int(totp_lev.size)
            bpb = max(n_pre, n_post, 1) * int(pre_dt.itemsize)
            full_pre, ch_t = n_lb * bpb <= budget, min(
                n_tgts, max_ch, max(1, budget // bpb)
            )
            chunks = []
            for c0 in range(0, n_tgts, ch_t):
                c1 = min(c0 + ch_t, n_tgts)
                tc = totp_lev[c0:c1]
                tp, sp, dtt_c = _query_list2_for_level(plan, tc, lev, dtt_c)
                if tp.size == 0:
                    continue
                _, st_h, ls_h = _pairs_to_csr(tc, tp, sp)
                if ls_h.size == 0:
                    continue
                tc_h = _encode_list2_edge_classes(
                    geom.box_coords, np.repeat(tc, np.diff(st_h)), ls_h, geom.dim,
                    int(ntc.level_starts_host[lev]),
                )
                chunks.append((c0, c1, tc, st_h, ls_h, tc_h))
            if not chunks:
                continue
            for k_i in range(n_rhs):
                sb, sv = wrangler.multipole_expansions_view(
                    mpole_exps_list[k_i], lev
                )
                tb, tv = wrangler.local_expansions_view(locs[k_i], lev)
                pre_lvl = (
                    _preproc_and_fft(
                        wrangler, actx, pre_k, sv, n_lb, n_pre, pre_dt, rscale,
                        use_fft,
                    ) if full_pre else None
                )
                for c0, c1, tc, st_h, ls_h, tc_h in chunks:
                    n_ct = int(tc.size)
                    st_d, tc_d = actx.from_numpy(st_h), actx.from_numpy(tc_h)
                    whole, tmp_s = pre_lvl is not None and c0 == 0 and c1 == n_tgts, None  # noqa: E501
                    if whole:
                        ls_d, tgt_d = actx.from_numpy(ls_h), actx.from_numpy(tc)
                        s_arg, sb_a, w_rows, tb_a = pre_lvl, int(sb), n_lb, int(tb)
                    else:
                        tgt_d = actx.from_numpy(np.arange(n_ct, dtype=np.int32))
                        w_rows, tb_a = n_ct, 0
                        if pre_lvl is not None:
                            ls_d, s_arg, sb_a = (
                                actx.from_numpy(ls_h), pre_lvl, int(sb)
                            )
                        else:
                            us, inv = np.unique(
                                ls_h.astype(np.int64) - int(sb), return_inverse=True
                            )
                            ls_d = actx.from_numpy(np.ascontiguousarray(inv, np.int32))  # noqa: E501
                            tmp_s = _gather_and_preproc(
                                wrangler, actx, queue, pre_k, sv, us, int(us.size),
                                n_pre, pre_dt, rscale, use_fft,
                            )
                            s_arg, sb_a = tmp_s, 0
                    peak_csr = max(
                        peak_csr,
                        _array_nbytes(st_d) + _array_nbytes(ls_d)
                        + _array_nbytes(tc_d),
                    )
                    _run_m2l_and_postprocess(
                        wrangler, actx, queue, m2l_k, post_k, s_arg, sb_a, tv,
                        None if whole else (tc - int(tb)), w_rows, n_work, w_dt,
                        tb_a, tgt_d, st_d, ls_d, rscale, use_fft,
                        {**ch_pre, "m2l_translation_classes_lists": tc_d}, ifft_kw,
                    )
                    del st_d, ls_d, tc_d, tgt_d, tmp_s
                del pre_lvl
    end_m = cl.enqueue_marker(queue)
    return locs, SumpyTimingFuture(queue, [], markers=(t_start, end_m)), peak_csr

def _execute_native_m2l_batch(
    native_plan: NativeFMMPlan, wrangler: Any, mpole_exps_list: list[Any], *,
    actx: Any, queue: cl.CommandQueue | None, boxtree_style: bool,
) -> tuple[list[Any], Any, int]:
    if not (n_rhs := len(mpole_exps_list)):
        return [], None, 0
    adapter, plan = native_plan.traversal, native_plan.traversal_plan
    if plan.resolved_mode == "explicit_csr":
        with _with_native_tc(wrangler, adapter, queue, require=False):
            st, ls = adapter._ensure_l2_csr()
            locs, fut = _map_rhs_pair(
                n_rhs, lambda k: _call_stage(
                    wrangler, "multipole_to_local",
                    adapter.level_start_target_or_target_parent_box_nrs,
                    adapter.target_or_target_parent_boxes, st, ls,
                    mpole_exps_list[k], actx=actx, boxtree_style=boxtree_style,
                )
            )
        return locs, fut, _array_nbytes(st) + _array_nbytes(ls)
    if _is_sumpy_preprocessed_m2l(wrangler) and actx is not None and queue is not None:  # noqa: E501
        return _execute_native_m2l_preprocessed_list(
            native_plan, wrangler, mpole_exps_list, actx, queue
        )
    locs = [
        wrangler.local_expansion_zeros(actx) if boxtree_style
        else wrangler.local_expansion_zeros() for _ in range(n_rhs)
    ]
    lstarts = adapter._structural_host["level_start_target_or_target_parent_box_nrs"]
    totp_all = adapter._structural_host["target_or_target_parent_boxes"]
    peak_csr, futs, dtt_c = 0, [], None
    for lev in range(2, adapter.nlevels):
        s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
        if s0 == s1:
            continue
        totp_lev = totp_all[s0:s1]
        tl, sl, dtt_c = _query_list2_for_level(plan, totp_lev, lev, dtt_c)
        if tl.size == 0:
            continue
        _, st_h, ls_h = _pairs_to_csr(totp_lev, tl, sl)
        if ls_h.size == 0:
            continue
        ll_h = np.zeros(adapter.nlevels + 1, dtype=np.int32)
        ll_h[lev + 1 :] = int(totp_lev.size)
        ll_a, tp_a, st_a, ls_a = (
            _to_dev_if_queue(a, adapter.queue) for a in (ll_h, totp_lev, st_h, ls_h)
        )
        peak_csr = max(peak_csr, _array_nbytes(st_a) + _array_nbytes(ls_a))
        for k_i in range(n_rhs):
            lr, fut = _call_stage(
                wrangler, "multipole_to_local", ll_a, tp_a, st_a, ls_a,
                mpole_exps_list[k_i], actx=actx, boxtree_style=boxtree_style,
            )
            if fut is not None:
                futs.append(fut)
            locs[k_i] = _add_array_inplace(locs[k_i], lr)
            del lr
        del ll_a, tp_a, st_a, ls_a
    return locs, (_CombinedTimingFuture(futs) if futs else None), peak_csr

def _execute_native_m2l(
    native_plan: NativeFMMPlan, wrangler: Any, mpole_exps: FMMArray, *,
    actx: Any, queue: cl.CommandQueue | None, boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    locs, fut, peak = _execute_native_m2l_batch(
        native_plan, wrangler, [mpole_exps],
        actx=actx, queue=queue, boxtree_style=boxtree_style,
    )
    return locs[0], fut, peak
