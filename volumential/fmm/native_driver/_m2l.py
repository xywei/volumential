# SPDX-License-Identifier: MIT
"""Native List-2 (M2L) stage executors for ``volumential.fmm.native_driver``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import SumpyTimingFuture
from volumential._runtime.tensor_ops import gather_boxes, scatter_boxes
from volumential._runtime.traversal import TraversalPlan, _pairs_to_csr
from volumential.fmm.native_driver._helpers import (
    _array_nbytes,
    _call_stage,
    _encode_list2_edge_classes,
    _is_cl_array,
    _is_sumpy_preprocessed_m2l,
    _m2l_work_layout,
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
    plan: TraversalPlan,
    totp_lev: np.ndarray,
    lev: int,
    dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """Query List-2 pairs ``(tboxes, sboxes)`` restricted to *totp_lev* on *lev*."""
    if totp_lev.size == 0 or lev < 2:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, dtt_l2_cache
    if plan.resolved_mode == "dual_tree":
        if dtt_l2_cache is None:
            dtt_l2_cache = plan.query_list2_pairs(queue=None)
        all_t, all_s = dtt_l2_cache
        if all_t.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, dtt_l2_cache
        geom = plan.geometry
        mask = geom.box_levels[all_t] == lev
        if not np.any(mask):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, dtt_l2_cache
        return (
            np.ascontiguousarray(all_t[mask], dtype=np.int32),
            np.ascontiguousarray(all_s[mask], dtype=np.int32),
            dtt_l2_cache,
        )
    # implicit_morton: O(1) Morton hash lookup for ONLY totp_lev (zero global CSR).
    t_lev, s_lev = plan._query_list2_morton_for_boxes(totp_lev, queue=None)
    return t_lev, s_lev, dtt_l2_cache


def _invalidate_m2l_tc_caches(wrangler: Any) -> None:
    """Clear memoized M2L translation-class caches on *wrangler* after a TC swap."""
    inst_dict = getattr(wrangler, "__dict__", None)
    if isinstance(inst_dict, dict):
        for attr in list(inst_dict.keys()):
            if attr in (
                "translation_classes_data",
                "supports_translation_classes",
            ):
                continue
            if (
                "translation_class" in attr
                or "multipole_to_local_precompute" in attr
            ):
                inst_dict.pop(attr, None)
    if hasattr(wrangler, "_m2l_level_plan_cache"):
        wrangler._m2l_level_plan_cache = None


def _execute_native_m2l_sumpy_preprocessed(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps: FMMArray,
    actx: Any,
    queue: cl.CommandQueue,
) -> tuple[FMMArray, Any, int]:
    """Stream level/chunk preprocessed/FFT M2L with zero global List-2 CSR."""
    cl, cla = _require_pyopencl()
    timing_start = cl.enqueue_marker(queue)
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan
    geom = native_plan.geometry
    lstarts_totp = adapter._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    totp_all = adapter._structural_host["target_or_target_parent_boxes"]

    # Ensure wrangler has native canonical translation-class distance vectors.
    if getattr(wrangler, "translation_classes_data", None) is None or not isinstance(
        wrangler.translation_classes_data, NativeTranslationClassesInfo
    ):
        orig_tc = getattr(wrangler, "translation_classes_data", None)
    else:
        orig_tc = wrangler.translation_classes_data

    native_tc = adapter.build_translation_classes_data(queue=queue)
    swapped_non_native = not isinstance(orig_tc, NativeTranslationClassesInfo)
    if swapped_non_native:
        wrangler.translation_classes_data = native_tc
        _invalidate_m2l_tc_caches(wrangler)

    local_exps = wrangler.local_expansion_zeros(actx)
    tr_classes = wrangler.m2l_translation_class_level_start_box_nrs()
    use_fft = bool(wrangler.tree_indep.m2l_translation.use_fft)
    preproc_dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
    preproc_itemsize = int(preproc_dtype.itemsize)
    budget_bytes = (
        wrangler._resolve_m2l_max_work_bytes()
        if hasattr(wrangler, "_resolve_m2l_max_work_bytes")
        else 512 * 1024 * 1024
    )
    box_lstarts = _to_host_np(wrangler.tree.level_start_box_nrs, queue)
    max_chunk = max(1, int(native_plan.m2l_chunk_boxes))
    peak_csr_bytes = 0
    dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None = None

    try:
        for lev in range(2, adapter.nlevels):
            start = int(lstarts_totp[lev])
            stop = int(lstarts_totp[lev + 1])
            if start == stop or int(tr_classes[lev]) == int(tr_classes[lev + 1]):
                continue

            box_start = int(box_lstarts[lev])
            box_stop = int(box_lstarts[lev + 1])
            n_level_boxes = box_stop - box_start
            if n_level_boxes <= 0:
                continue

            order = int(wrangler.level_orders[lev])
            mpole_expn = wrangler.tree_indep.multipole_expansion(order)
            local_expn = wrangler.tree_indep.local_expansion(order)
            m2l_trans = local_expn.m2l_translation
            n_preproc = int(
                m2l_trans.preprocess_multipole_nexprs(local_expn, mpole_expn)
            )
            n_postproc = int(
                m2l_trans.postprocess_local_nexprs(local_expn, mpole_expn)
            )
            n_work, work_dtype, m2l_kwargs, ifft_kwargs = _m2l_work_layout(
                wrangler, n_postproc
            )

            precompute_kwargs: dict[str, Any] = {}
            wrangler._add_m2l_precompute_kwargs(precompute_kwargs, lev)
            if (
                "m2l_translation_classes_dependent_data" in precompute_kwargs
                and precompute_kwargs["m2l_translation_classes_dependent_data"].size
                == 0
            ):
                continue

            preprocess_mpole_kernel = (
                wrangler.tree_indep.m2l_preprocess_mpole_kernel(order, order)
            )
            m2l_knl = wrangler.tree_indep.m2l(
                order,
                order,
                wrangler.supports_translation_classes,
                **m2l_kwargs,
            )
            postprocess_local_kernel = (
                wrangler.tree_indep.m2l_postprocess_local_kernel(order, order)
            )
            src_base_ibox, source_mpoles_view = wrangler.multipole_expansions_view(
                mpole_exps, lev
            )
            tgt_base_ibox, target_locals_view = wrangler.local_expansions_view(
                local_exps, lev
            )
            rscale = wrangler.level_to_rscale(lev)

            totp_lev = totp_all[start:stop]
            n_lev_tgts = int(totp_lev.size)
            bytes_per_box = max(n_preproc, n_postproc, 1) * preproc_itemsize
            level_work_bytes = n_level_boxes * bytes_per_box

            # Bound both FFT workspace and temporary List-2 CSR per chunk.
            max_tgt_fft = max(1, budget_bytes // bytes_per_box)
            chunk_tgt = min(n_lev_tgts, max_chunk, max_tgt_fft)

            # Precompute full-level preprocessed multipoles if within budget.
            preproc_level: Any = None
            if level_work_bytes <= budget_bytes:
                preproc_tmp = actx.np.zeros(
                    (n_level_boxes, n_preproc), dtype=preproc_dtype
                )
                preprocess_mpole_kernel(
                    actx,
                    src_expansions=source_mpoles_view,
                    preprocessed_src_expansions=preproc_tmp,
                    src_rscale=rscale,
                    **wrangler.kernel_extra_kwargs,
                )
                if use_fft:
                    preproc_level = wrangler.run_opencl_fft(
                        actx, preproc_tmp, inverse=False
                    )
                    del preproc_tmp
                else:
                    preproc_level = preproc_tmp

            chunk_precompute = {
                k: v
                for k, v in precompute_kwargs.items()
                if k != "m2l_translation_classes_lists"
            }
            ncoeff_src = int(source_mpoles_view.shape[1])
            ncoeff_tgt = int(target_locals_view.shape[1])

            for c0 in range(0, n_lev_tgts, chunk_tgt):
                c1 = min(c0 + chunk_tgt, n_lev_tgts)
                tgt_chunk = totp_lev[c0:c1]
                n_chunk_tgt = int(tgt_chunk.size)

                t_pairs, s_pairs, dtt_l2_cache = _query_list2_for_level(
                    plan, tgt_chunk, lev, dtt_l2_cache
                )
                if t_pairs.size == 0:
                    continue

                _, st_chunk_h, ls_chunk_h = _pairs_to_csr(
                    tgt_chunk, t_pairs, s_pairs
                )
                if ls_chunk_h.size == 0:
                    continue

                counts_chunk = np.diff(st_chunk_h)
                t_rep = np.repeat(tgt_chunk, counts_chunk)
                tc_chunk_h = _encode_list2_edge_classes(
                    geom.box_coords,
                    t_rep,
                    ls_chunk_h,
                    geom.dim,
                    int(native_tc.level_starts_host[lev]),
                )

                st_dev = actx.from_numpy(st_chunk_h)
                tc_dev = actx.from_numpy(tc_chunk_h)
                tgt_rel_h = tgt_chunk - int(tgt_base_ibox)

                if preproc_level is not None and c0 == 0 and c1 == n_lev_tgts:
                    # Single-chunk fast path for the whole level.
                    ls_dev = actx.from_numpy(ls_chunk_h)
                    tgt_dev = actx.from_numpy(tgt_chunk)
                    chunk_csr_bytes = (
                        _array_nbytes(st_dev)
                        + _array_nbytes(ls_dev)
                        + _array_nbytes(tc_dev)
                    )
                    peak_csr_bytes = max(peak_csr_bytes, chunk_csr_bytes)

                    work = actx.np.zeros(
                        (n_level_boxes, n_work), dtype=work_dtype
                    )
                    m2l_knl(
                        actx,
                        src_expansions=preproc_level,
                        src_base_ibox=int(src_base_ibox),
                        tgt_expansions=work,
                        tgt_base_ibox=int(tgt_base_ibox),
                        target_boxes=tgt_dev,
                        src_box_starts=st_dev,
                        src_box_lists=ls_dev,
                        centers=wrangler.tree.box_centers,
                        src_rscale=rscale,
                        tgt_rscale=rscale,
                        m2l_translation_classes_lists=tc_dev,
                        **chunk_precompute,
                        **wrangler.kernel_extra_kwargs,
                    )
                    del ls_dev, tgt_dev, st_dev, tc_dev
                    local_ifft = (
                        wrangler.run_opencl_fft(
                            actx, work, inverse=True, **ifft_kwargs
                        )
                        if use_fft
                        else work
                    )
                    if use_fft:
                        del work
                    postprocess_local_kernel(
                        actx,
                        tgt_expansions=target_locals_view,
                        tgt_expansions_before_postprocessing=local_ifft,
                        src_rscale=rscale,
                        tgt_rscale=rscale,
                        **wrangler.kernel_extra_kwargs,
                    )
                    del local_ifft
                    continue

                # Chunked path: remap local target/source indices cleanly.
                local_tgt_dev = actx.from_numpy(
                    np.arange(n_chunk_tgt, dtype=np.int32)
                )
                if preproc_level is not None:
                    src_exp_arg = preproc_level
                    src_base_arg = int(src_base_ibox)
                    ls_dev = actx.from_numpy(ls_chunk_h)
                    tmp_src_buf = None
                else:
                    rel_src = ls_chunk_h.astype(np.int64) - int(src_base_ibox)
                    uniq_rel_src, inv_idx = np.unique(rel_src, return_inverse=True)
                    n_uniq_src = int(uniq_rel_src.size)
                    ls_dev = actx.from_numpy(
                        np.ascontiguousarray(inv_idx, dtype=np.int32)
                    )
                    src_mpoles_chunk = actx.np.zeros(
                        (n_uniq_src, ncoeff_src), dtype=wrangler.dtype
                    )
                    uniq_dev = cla.to_device(
                        queue, np.ascontiguousarray(uniq_rel_src, dtype=np.int32)
                    )
                    _, g_evt = gather_boxes(
                        queue,
                        source_mpoles_view,
                        uniq_dev,
                        out_dev=src_mpoles_chunk,
                    )
                    del uniq_dev
                    preproc_tmp = actx.np.zeros(
                        (n_uniq_src, n_preproc), dtype=preproc_dtype
                    )
                    preprocess_mpole_kernel(
                        actx,
                        src_expansions=src_mpoles_chunk,
                        preprocessed_src_expansions=preproc_tmp,
                        src_rscale=rscale,
                        wait_for=[g_evt],
                        **wrangler.kernel_extra_kwargs,
                    )
                    del src_mpoles_chunk
                    if use_fft:
                        tmp_src_buf = wrangler.run_opencl_fft(
                            actx, preproc_tmp, inverse=False
                        )
                        del preproc_tmp
                    else:
                        tmp_src_buf = preproc_tmp
                    src_exp_arg = tmp_src_buf
                    src_base_arg = 0

                chunk_csr_bytes = (
                    _array_nbytes(st_dev)
                    + _array_nbytes(ls_dev)
                    + _array_nbytes(tc_dev)
                )
                peak_csr_bytes = max(peak_csr_bytes, chunk_csr_bytes)

                work = actx.np.zeros((n_chunk_tgt, n_work), dtype=work_dtype)
                m2l_knl(
                    actx,
                    src_expansions=src_exp_arg,
                    src_base_ibox=src_base_arg,
                    tgt_expansions=work,
                    tgt_base_ibox=0,
                    target_boxes=local_tgt_dev,
                    src_box_starts=st_dev,
                    src_box_lists=ls_dev,
                    centers=wrangler.tree.box_centers,
                    src_rscale=rscale,
                    tgt_rscale=rscale,
                    m2l_translation_classes_lists=tc_dev,
                    **chunk_precompute,
                    **wrangler.kernel_extra_kwargs,
                )
                del st_dev, ls_dev, tc_dev, local_tgt_dev
                if tmp_src_buf is not None:
                    del tmp_src_buf
                local_ifft = (
                    wrangler.run_opencl_fft(
                        actx, work, inverse=True, **ifft_kwargs
                    )
                    if use_fft
                    else work
                )
                if use_fft:
                    del work

                is_contiguous = int(tgt_rel_h[-1]) - int(
                    tgt_rel_h[0]
                ) + 1 == n_chunk_tgt and bool(np.all(np.diff(tgt_rel_h) == 1))
                if is_contiguous:
                    t0_idx = int(tgt_rel_h[0])
                    tgt_out = target_locals_view[t0_idx : t0_idx + n_chunk_tgt]
                else:
                    tgt_out = actx.np.zeros(
                        (n_chunk_tgt, ncoeff_tgt), dtype=wrangler.dtype
                    )
                postprocess_local_kernel(
                    actx,
                    tgt_expansions=tgt_out,
                    tgt_expansions_before_postprocessing=local_ifft,
                    src_rscale=rscale,
                    tgt_rscale=rscale,
                    **wrangler.kernel_extra_kwargs,
                )
                if not is_contiguous:
                    tgt_rel_dev = cla.to_device(
                        queue, np.ascontiguousarray(tgt_rel_h, dtype=np.int32)
                    )
                    scatter_boxes(
                        queue,
                        tgt_out,
                        tgt_rel_dev,
                        target_locals_view,
                        accumulate=False,
                    )
                    del tgt_out, tgt_rel_dev
                del local_ifft

            if preproc_level is not None:
                del preproc_level
    finally:
        if swapped_non_native:
            wrangler.translation_classes_data = orig_tc
            _invalidate_m2l_tc_caches(wrangler)

    end_marker = cl.enqueue_marker(queue)
    return (
        local_exps,
        SumpyTimingFuture(queue, [], markers=(timing_start, end_marker)),
        peak_csr_bytes,
    )


def _execute_native_m2l(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps: FMMArray,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    """Execute Stage 4 (List 2 M2L) driven directly by ``native_plan``."""
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    # Explicit CSR mode: pass prebuilt native CSR directly in one call.
    if plan.resolved_mode == "explicit_csr":
        orig_tc = getattr(wrangler, "translation_classes_data", None)
        swapped_tc = False
        if getattr(wrangler, "supports_translation_classes", False):
            native_tc = adapter.build_translation_classes_data(queue=queue)
            if orig_tc is not native_tc:
                wrangler.translation_classes_data = native_tc
                swapped_tc = True
                if not isinstance(orig_tc, NativeTranslationClassesInfo):
                    _invalidate_m2l_tc_caches(wrangler)
        st, ls = adapter._ensure_l2_csr()
        try:
            res, fut = _call_stage(
                wrangler,
                "multipole_to_local",
                adapter.level_start_target_or_target_parent_box_nrs,
                adapter.target_or_target_parent_boxes,
                st,
                ls,
                mpole_exps,
                actx=actx,
                boxtree_style=boxtree_style,
            )
        finally:
            if swapped_tc and not isinstance(orig_tc, NativeTranslationClassesInfo):
                wrangler.translation_classes_data = orig_tc
                _invalidate_m2l_tc_caches(wrangler)
        return res, fut, _array_nbytes(st) + _array_nbytes(ls)

    # Sumpy preprocessed/FFT M2L in implicit_morton / dual_tree mode:
    # stream level-by-level & chunk-by-chunk with ZERO global List-2 CSR!
    if (
        _is_sumpy_preprocessed_m2l(wrangler)
        and actx is not None
        and queue is not None
    ):
        return _execute_native_m2l_sumpy_preprocessed(
            native_plan, wrangler, mpole_exps, actx, queue
        )

    # Generic / FMMLib / non-preprocessed Sumpy wrangler in zero-CSR mode:
    # stream one level at a time using temporary single-level CSR.
    local_exps = (
        wrangler.local_expansion_zeros(actx)
        if boxtree_style
        else wrangler.local_expansion_zeros()
    )
    lstarts_totp = adapter._structural_host[
        "level_start_target_or_target_parent_box_nrs"
    ]
    totp_all = adapter._structural_host["target_or_target_parent_boxes"]
    peak_csr_bytes = 0
    futs: list[Any] = []
    dtt_l2_cache: tuple[np.ndarray, np.ndarray] | None = None

    for lev in range(2, adapter.nlevels):
        s0 = int(lstarts_totp[lev])
        s1 = int(lstarts_totp[lev + 1])
        if s0 == s1:
            continue
        totp_lev = totp_all[s0:s1]
        t_lev, s_lev, dtt_l2_cache = _query_list2_for_level(
            plan, totp_lev, lev, dtt_l2_cache
        )
        if t_lev.size == 0:
            continue
        _, st_h, ls_h = _pairs_to_csr(totp_lev, t_lev, s_lev)
        if ls_h.size == 0:
            continue

        lev_lstarts_h = np.zeros(adapter.nlevels + 1, dtype=np.int32)
        lev_lstarts_h[lev + 1 :] = int(totp_lev.size)

        lev_lstarts = _to_dev_if_queue(lev_lstarts_h, adapter.queue)
        lev_totp = _to_dev_if_queue(totp_lev, adapter.queue)
        lev_st = _to_dev_if_queue(st_h, adapter.queue)
        lev_ls = _to_dev_if_queue(ls_h, adapter.queue)
        peak_csr_bytes = max(
            peak_csr_bytes, _array_nbytes(lev_st) + _array_nbytes(lev_ls)
        )

        lev_res, fut = _call_stage(
            wrangler,
            "multipole_to_local",
            lev_lstarts,
            lev_totp,
            lev_st,
            lev_ls,
            mpole_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        del lev_lstarts, lev_totp, lev_st, lev_ls
        if fut is not None:
            futs.append(fut)
        if (
            _is_cl_array(local_exps)
            and _is_cl_array(lev_res)
            and local_exps.shape == lev_res.shape
            and local_exps.dtype == lev_res.dtype
        ):
            local_exps += lev_res
        else:
            local_exps = local_exps + lev_res
        del lev_res

    from volumential.fmm.driver import _CombinedTimingFuture

    combined_fut = _CombinedTimingFuture(futs) if futs else None
    return local_exps, combined_fut, peak_csr_bytes
