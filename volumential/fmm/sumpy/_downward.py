# SPDX-License-Identifier: MIT
"""Downward-pass (M2L, M2P, P2L, L2L, L2P, P2P) helpers for sumpy FMM."""

from __future__ import annotations

from typing import Any

import numpy as np

import pyopencl as cl
import pyopencl.array
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.fmm import SumpyExpansionWrangler

from volumential._runtime.tensor_ops import gather_boxes, scatter_boxes
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.list4 import apply_geometry_groups, build_geometry_groups


def resolve_m2l_max_work_bytes(wrangler: Any) -> int:
    """Return per-buffer M2L workspace byte budget for preprocessed/FFT M2L."""
    if wrangler.m2l_max_work_bytes is not None:
        return int(wrangler.m2l_max_work_bytes)
    dev = getattr(wrangler.queue, "device", None)
    raw_mem = getattr(dev, "global_mem_size", None)
    if (
        isinstance(raw_mem, int)
        and not isinstance(raw_mem, bool)
        and raw_mem > 0
    ):
        return min(4 * 1024**3, max(64 * 1024**2, raw_mem // 16))
    return 1024**3


def multipole_to_local_chunked(
    wrangler: Any,
    actx: Any,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
    mpole_exps: FMMArray,
) -> FMMArray:
    """Level-by-level (and target-chunked on huge levels) preprocessed M2L.

    Avoids upstream :mod:`sumpy`'s upfront all-level FFT workspace allocation
    and bounds peak per-level M2L scratch memory by splitting massive levels
    (e.g. ``L = 8`` 3D grids with ``2M+`` boxes) into Morton-aligned target
    chunks with compact per-chunk unique source gathers.
    """
    local_exps = wrangler.local_expansion_zeros(actx)
    use_fft = bool(wrangler.tree_indep.m2l_translation.use_fft)
    preproc_dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
    preproc_itemsize = int(preproc_dtype.itemsize)
    budget_bytes = wrangler._resolve_m2l_max_work_bytes()
    queue = actx.queue

    plan_cache = wrangler._m2l_level_plan_cache
    if (
        plan_cache is None
        or plan_cache[0] is not level_start_target_or_target_parent_box_nrs
        or plan_cache[1] is not target_or_target_parent_boxes
        or plan_cache[2] is not starts
        or plan_cache[3] != budget_bytes
        or plan_cache[4] is not wrangler.translation_classes_data
    ):
        level_start_target_box_nrs = wrangler._host_level_starts(
            "m2l_level_starts",
            level_start_target_or_target_parent_box_nrs,
        )
        tr_classes = wrangler.m2l_translation_class_level_start_box_nrs()
        level_plans: list[dict[str, Any]] = []
        for lev in range(wrangler.tree.nlevels):
            start = int(level_start_target_box_nrs[lev])
            stop = int(level_start_target_box_nrs[lev + 1])
            if start == stop or tr_classes[lev] == tr_classes[lev + 1]:
                continue

            box_start = int(wrangler.tree_level_start_box_nrs[lev])
            box_stop = int(wrangler.tree_level_start_box_nrs[lev + 1])
            n_level_boxes = box_stop - box_start
            if n_level_boxes <= 0:
                continue

            order = wrangler.level_orders[lev]
            nexprs_fn = getattr(
                wrangler.tree_indep, "m2l_preproc_postproc_nexprs", None
            )
            if nexprs_fn is not None:
                n_preproc, n_postproc = nexprs_fn(order)
            else:
                mpole_expn = wrangler.tree_indep.multipole_expansion(order)
                local_expn = wrangler.tree_indep.local_expansion(order)
                m2l_trans = local_expn.m2l_translation
                n_preproc = int(
                    m2l_trans.preprocess_multipole_nexprs(
                        local_expn, mpole_expn
                    )
                )
                n_postproc = int(
                    m2l_trans.postprocess_local_nexprs(
                        local_expn, mpole_expn
                    )
                )

            precompute_kwargs: dict[str, Any] = {}
            wrangler._add_m2l_precompute_kwargs(precompute_kwargs, lev)
            if (
                "m2l_translation_classes_dependent_data" in precompute_kwargs
                and precompute_kwargs[
                    "m2l_translation_classes_dependent_data"
                ].size
                == 0
            ):
                continue

            bytes_per_box = max(n_preproc, n_postproc, 1) * preproc_itemsize
            level_work_bytes = n_level_boxes * bytes_per_box
            level_plans.append(
                {
                    "lev": lev,
                    "start": start,
                    "stop": stop,
                    "n_level_boxes": n_level_boxes,
                    "n_preproc": n_preproc,
                    "n_postproc": n_postproc,
                    "bytes_per_box": bytes_per_box,
                    "level_work_bytes": level_work_bytes,
                    "precompute_kwargs": precompute_kwargs,
                    "preprocess_mpole_kernel": (
                        wrangler.tree_indep.m2l_preprocess_mpole_kernel(
                            order, order
                        )
                    ),
                    "m2l": wrangler.tree_indep.m2l(
                        order, order, wrangler.supports_translation_classes
                    ),
                    "postprocess_local_kernel": (
                        wrangler.tree_indep.m2l_postprocess_local_kernel(
                            order, order
                        )
                    ),
                    "rscale": wrangler.level_to_rscale(lev),
                    "tgt_boxes_slice": target_or_target_parent_boxes[
                        start:stop
                    ],
                    "starts_slice": starts[start : stop + 1],
                }
            )
        plan_cache = (
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            budget_bytes,
            wrangler.translation_classes_data,
            level_plans,
        )
        wrangler._m2l_level_plan_cache = plan_cache

    for lp_entry in plan_cache[5]:
        lev = lp_entry["lev"]
        start = lp_entry["start"]
        stop = lp_entry["stop"]
        n_level_boxes = lp_entry["n_level_boxes"]
        n_preproc = lp_entry["n_preproc"]
        n_postproc = lp_entry["n_postproc"]
        bytes_per_box = lp_entry["bytes_per_box"]
        level_work_bytes = lp_entry["level_work_bytes"]
        precompute_kwargs = lp_entry["precompute_kwargs"]
        preprocess_mpole_kernel = lp_entry["preprocess_mpole_kernel"]
        m2l = lp_entry["m2l"]
        postprocess_local_kernel = lp_entry["postprocess_local_kernel"]
        rscale = lp_entry["rscale"]

        src_base_ibox, source_mpoles_view = wrangler.multipole_expansions_view(
            mpole_exps, lev
        )
        tgt_base_ibox, target_locals_view = wrangler.local_expansions_view(
            local_exps, lev
        )

        def _run_m2l_block(
            src_mpoles: Any,
            n_src_boxes: int,
            n_tgt_boxes: int,
            src_base: int,
            tgt_base: int,
            tgt_boxes_arg: Any,
            src_starts_arg: Any,
            src_lists_arg: Any,
            m2l_extra_kw: dict[str, Any],
            preproc_wait: list[Any] | None = None,
            *,
            _n_preproc: int = n_preproc,
            _n_postproc: int = n_postproc,
            _pre_knl: Any = preprocess_mpole_kernel,
            _m2l_knl: Any = m2l,
            _rscale: Any = rscale,
        ) -> Any:
            preproc = actx.np.zeros(
                (n_src_boxes, _n_preproc), dtype=preproc_dtype
            )
            pp_kw = {"wait_for": preproc_wait} if preproc_wait else {}
            _pre_knl(
                actx,
                src_expansions=src_mpoles,
                preprocessed_src_expansions=preproc,
                src_rscale=_rscale,
                **pp_kw,
                **wrangler.kernel_extra_kwargs,
            )
            preproc_fft = (
                wrangler.run_opencl_fft(actx, preproc, inverse=False)
                if use_fft
                else preproc
            )
            if use_fft:
                del preproc
            work = actx.np.zeros(
                (n_tgt_boxes, _n_postproc), dtype=preproc_dtype
            )
            _m2l_knl(
                actx,
                src_expansions=preproc_fft,
                src_base_ibox=src_base,
                tgt_expansions=work,
                tgt_base_ibox=tgt_base,
                target_boxes=tgt_boxes_arg,
                src_box_starts=src_starts_arg,
                src_box_lists=src_lists_arg,
                centers=wrangler.tree.box_centers,
                src_rscale=_rscale,
                tgt_rscale=_rscale,
                **m2l_extra_kw,
                **wrangler.kernel_extra_kwargs,
            )
            del preproc_fft
            if not use_fft:
                return work
            local_ifft = wrangler.run_opencl_fft(actx, work, inverse=True)
            del work
            return local_ifft

        if level_work_bytes <= budget_bytes:
            local_ifft = _run_m2l_block(
                source_mpoles_view,
                n_level_boxes,
                n_level_boxes,
                int(src_base_ibox),
                int(tgt_base_ibox),
                lp_entry["tgt_boxes_slice"],
                lp_entry["starts_slice"],
                lists,
                precompute_kwargs,
            )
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

        # Target-chunked path for massive levels exceeding budget_bytes.
        n_lev_tgts = stop - start
        max_tgt = max(1, budget_bytes // bytes_per_box)
        chunk_tgt = min(n_lev_tgts, 1 << (max_tgt.bit_length() - 1))
        cap_step = max(1, chunk_tgt // 4)

        starts_lev_host = np.asarray(
            actx.to_numpy(starts[start : stop + 1]), dtype=np.int64
        )
        tgt_boxes_lev_host = np.asarray(
            actx.to_numpy(target_or_target_parent_boxes[start:stop]),
            dtype=np.int64,
        )
        src_box_dtype = np.dtype(lists.dtype)
        tgt_box_dtype = np.dtype(target_or_target_parent_boxes.dtype)
        starts_dtype = np.dtype(starts.dtype)
        ncoeff_src = int(source_mpoles_view.shape[1])
        ncoeff_tgt = int(target_locals_view.shape[1])

        seen = np.zeros(n_level_boxes, dtype=np.bool_)
        remap = np.empty(n_level_boxes, dtype=src_box_dtype)
        local_tgt_boxes_full = actx.from_numpy(
            np.arange(chunk_tgt, dtype=tgt_box_dtype)
        )
        tr_lists_all = precompute_kwargs["m2l_translation_classes_lists"]
        chunk_precompute = {
            k: v
            for k, v in precompute_kwargs.items()
            if k != "m2l_translation_classes_lists"
        }

        for rel_c_start in range(0, n_lev_tgts, chunk_tgt):
            rel_c_stop = min(rel_c_start + chunk_tgt, n_lev_tgts)
            n_chunk_tgt = rel_c_stop - rel_c_start
            edge_start = int(starts_lev_host[rel_c_start])
            edge_stop = int(starts_lev_host[rel_c_stop])
            if edge_start == edge_stop:
                continue

            rel_src_edges = np.asarray(
                actx.to_numpy(lists[edge_start:edge_stop]), dtype=np.int64
            ) - int(src_base_ibox)
            seen[rel_src_edges] = True
            uniq_rel_src = np.flatnonzero(seen)
            seen[uniq_rel_src] = False
            n_uniq_src = int(uniq_rel_src.size)
            remap[uniq_rel_src] = np.arange(n_uniq_src, dtype=src_box_dtype)

            remapped_lists_dev = actx.from_numpy(
                np.ascontiguousarray(remap[rel_src_edges], dtype=src_box_dtype)
            )
            chunk_starts_dev = actx.from_numpy(
                np.ascontiguousarray(
                    starts_lev_host[rel_c_start : rel_c_stop + 1] - edge_start,
                    dtype=starts_dtype,
                )
            )
            src_cap = (
                (((n_uniq_src + cap_step - 1) // cap_step) * cap_step)
                if use_fft
                else n_uniq_src
            )
            src_mpoles_chunk = actx.np.zeros(
                (src_cap, ncoeff_src), dtype=wrangler.dtype
            )
            uniq_rel_src_dev = cl.array.to_device(
                queue, np.ascontiguousarray(uniq_rel_src, dtype=np.int32)
            )
            _, g_evt = gather_boxes(
                queue,
                source_mpoles_view,
                uniq_rel_src_dev,
                out_dev=src_mpoles_chunk[:n_uniq_src],
            )
            del uniq_rel_src_dev

            local_ifft = _run_m2l_block(
                src_mpoles_chunk,
                src_cap,
                n_chunk_tgt,
                0,
                0,
                local_tgt_boxes_full[:n_chunk_tgt],
                chunk_starts_dev,
                remapped_lists_dev,
                {
                    **chunk_precompute,
                    "m2l_translation_classes_lists": tr_lists_all[
                        edge_start:edge_stop
                    ],
                },
                preproc_wait=[g_evt],
            )
            del src_mpoles_chunk, remapped_lists_dev, chunk_starts_dev

            tgt_rel_host = tgt_boxes_lev_host[rel_c_start:rel_c_stop] - int(
                tgt_base_ibox
            )
            is_contiguous = (
                int(tgt_rel_host[-1]) - int(tgt_rel_host[0]) + 1 == n_chunk_tgt
                and bool(np.all(np.diff(tgt_rel_host) == 1))
            )
            t0_idx = int(tgt_rel_host[0])
            tgt_out = (
                target_locals_view[t0_idx : t0_idx + n_chunk_tgt]
                if is_contiguous
                else actx.np.zeros((n_chunk_tgt, ncoeff_tgt), dtype=wrangler.dtype)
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
                tgt_rel_dev = cl.array.to_device(
                    queue, np.ascontiguousarray(tgt_rel_host, dtype=np.int32)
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

    return local_exps


def form_locals(
    wrangler: Any,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    starts: BoxIndexArray,
    lists: BoxIndexArray,
    src_weights: FMMArray,
) -> StageResult:
    """P2L: form local expansions from List 4 sources."""
    timing_start = wrangler._start_stage_timing()
    if len(lists) == 0:
        wrangler._last_stage_zero = True
        out = (
            None
            if getattr(wrangler, "_driver_skip_empty_stage_alloc", False)
            else wrangler.local_expansion_zeros(wrangler._actx)
        )
        return out, wrangler._stage_timing(timing_start)
    wrangler._last_stage_zero = False

    def gather_coordinates(sources, indices):
        gather = cl.array.to_device(wrangler.queue, indices.reshape(-1))
        return np.stack(
            [
                axis.with_queue(wrangler.queue)[gather]
                .get()
                .reshape(indices.shape)
                for axis in sources
            ]
        )

    upsampled = wrangler._get_list4_upsampled_sources(
        lists,
        lambda ary: ary.get(wrangler.queue),
        gather_coordinates,
        compute_fine_sources=not wrangler.list4_precompute,
    )
    if upsampled is None:
        local_exps = SumpyExpansionWrangler.form_locals(
            wrangler,
            wrangler._actx,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        )
        return local_exps, wrangler._stage_timing(timing_start)

    if wrangler.list4_precompute:
        arrays = (
            upsampled,
            target_or_target_parent_boxes,
            starts,
            lists,
            level_start_target_or_target_parent_box_nrs,
        )
        cache = wrangler._list4_geometry_cache
        if cache is None or any(
            a is not b for a, b in zip(arrays, cache[0], strict=True)
        ):
            groups = build_geometry_groups(
                wrangler,
                upsampled,
                target_or_target_parent_boxes,
                starts,
                lists,
                level_starts=wrangler._actx.to_numpy(
                    level_start_target_or_target_parent_box_nrs
                ),
            )
            wrangler._list4_geometry_cache = arrays, groups
        (weights,) = src_weights
        result = apply_geometry_groups(
            wrangler, wrangler._list4_geometry_cache[1], weights
        )
        return result, wrangler._stage_timing(timing_start)

    device = wrangler._list4_upsampled_device
    if device is None or device[0] is not upsampled:
        queue = wrangler.queue
        device = (
            upsampled,
            cl.array.to_device(queue, upsampled.gather),
            cl.array.to_device(queue, upsampled.matrix),
            {
                "sources": obj_array_1d(
                    [
                        cl.array.to_device(queue, upsampled.sources[i])
                        for i in range(upsampled.sources.shape[0])
                    ]
                ),
                "box_source_starts": cl.array.to_device(
                    queue, upsampled.box_source_starts
                ),
                "box_source_counts_nonchild": cl.array.to_device(
                    queue, upsampled.box_source_counts_nonchild
                ),
            },
        )
        wrangler._list4_upsampled_device = device
    _, gather, matrix, source_kwargs = device

    upsampled_weights = [
        upsampled.upsample_device(wrangler._actx, weights, gather, matrix)
        for weights in src_weights
    ]
    if isinstance(src_weights, np.ndarray):
        upsampled_weights = obj_array_1d(upsampled_weights)

    actx = wrangler._actx
    local_exps = wrangler.local_expansion_zeros(actx)
    level_starts = wrangler._host_level_starts(
        "p2l_level_starts",
        level_start_target_or_target_parent_box_nrs,
    )
    kwargs = dict(wrangler.extra_kwargs)
    kwargs.update(source_kwargs)

    for lev in range(wrangler.tree.nlevels):
        start, stop = level_starts[lev : lev + 2]
        if start == stop:
            continue
        p2l = wrangler.tree_indep.p2l(wrangler.level_orders[lev])
        target_level_start_ibox, target_local_exps_view = (
            wrangler.local_expansions_view(local_exps, lev)
        )
        result = p2l(
            actx,
            target_boxes=target_or_target_parent_boxes[start:stop],
            source_box_starts=starts[start : stop + 1],
            source_box_lists=lists,
            centers=wrangler.tree.box_centers,
            strengths=upsampled_weights,
            tgt_expansions=target_local_exps_view,
            tgt_base_ibox=target_level_start_ibox,
            rscale=wrangler.level_to_rscale(lev),
            **kwargs,
        )
        assert result is target_local_exps_view

    return local_exps, wrangler._stage_timing(timing_start)


def refine_locals_cached(
    wrangler: Any,
    actx: Any,
    level_start_target_or_target_parent_box_nrs: BoxIndexArray,
    target_or_target_parent_boxes: BoxIndexArray,
    local_exps: FMMArray,
) -> FMMArray:
    """Run Sumpy L2L with cached host level starts and per-level slices."""
    cache = wrangler._l2l_level_plan_cache
    if (
        cache is None
        or cache[0] is not level_start_target_or_target_parent_box_nrs
        or cache[1] is not target_or_target_parent_boxes
    ):
        level_starts = wrangler._host_level_starts(
            "l2l_level_starts",
            level_start_target_or_target_parent_box_nrs,
        )
        plan: list[tuple[int, int, Any, Any, float, float]] = []
        for target_lev in range(1, wrangler.tree.nlevels):
            start = int(level_starts[target_lev])
            stop = int(level_starts[target_lev + 1])
            if start == stop:
                continue
            source_lev = target_lev - 1
            l2l = wrangler.tree_indep.l2l(
                wrangler.level_orders[source_lev],
                wrangler.level_orders[target_lev],
            )
            plan.append(
                (
                    source_lev,
                    target_lev,
                    l2l,
                    target_or_target_parent_boxes[start:stop],
                    wrangler.level_to_rscale(source_lev),
                    wrangler.level_to_rscale(target_lev),
                )
            )
        cache = (
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            plan,
        )
        wrangler._l2l_level_plan_cache = cache

    box_parent_ids = wrangler.tree.box_parent_ids
    box_centers = wrangler.tree.box_centers
    kernel_extra = wrangler.kernel_extra_kwargs
    for (
        source_lev,
        target_lev,
        l2l,
        tgt_boxes_slice,
        src_rscale,
        tgt_rscale,
    ) in cache[2]:
        source_level_start_ibox, source_local_exps_view = (
            wrangler.local_expansions_view(local_exps, source_lev)
        )
        target_level_start_ibox, target_local_exps_view = (
            wrangler.local_expansions_view(local_exps, target_lev)
        )
        local_exps_res = l2l(
            actx,
            src_expansions=source_local_exps_view,
            src_base_ibox=source_level_start_ibox,
            tgt_expansions=target_local_exps_view,
            tgt_base_ibox=target_level_start_ibox,
            target_boxes=tgt_boxes_slice,
            box_parent_ids=box_parent_ids,
            centers=box_centers,
            src_rscale=src_rscale,
            tgt_rscale=tgt_rscale,
            **kernel_extra,
        )
        assert local_exps_res is target_local_exps_view
    return local_exps


def eval_locals_sumpy_cached(
    wrangler: Any,
    actx: Any,
    level_start_target_box_nrs: BoxIndexArray,
    target_boxes: BoxIndexArray,
    local_exps: FMMArray,
) -> FMMArray:
    """Run Sumpy L2P with cached host level starts (no per-solve host sync)."""
    pot = wrangler.output_zeros(actx)
    level_starts = wrangler._host_level_starts(
        "l2p_level_starts", level_start_target_box_nrs
    )
    kwargs = dict(wrangler.kernel_extra_kwargs)
    kwargs.update(wrangler.box_target_list_kwargs())
    for lev in range(wrangler.tree.nlevels):
        start = int(level_starts[lev])
        stop = int(level_starts[lev + 1])
        if start == stop:
            continue
        l2p = wrangler.tree_indep.l2p(wrangler.level_orders[lev])
        source_level_start_ibox, source_local_exps_view = (
            wrangler.local_expansions_view(local_exps, lev)
        )
        pot_res = l2p(
            actx,
            src_expansions=source_local_exps_view,
            src_base_ibox=source_level_start_ibox,
            target_boxes=target_boxes[start:stop],
            centers=wrangler.tree.box_centers,
            result=pot,
            rscale=wrangler.level_to_rscale(lev),
            **kwargs,
        )
        for pot_i, pot_res_i in zip(pot, pot_res, strict=True):
            assert pot_i is pot_res_i
    return pot


def eval_direct_p2p(
    wrangler: Any,
    target_boxes: BoxIndexArray,
    source_box_starts: BoxIndexArray,
    source_box_lists: BoxIndexArray,
    src_weights: FMMArray,
) -> StageResult:
    """Evaluate close-list interactions directly via P2P."""
    timing_start = wrangler._start_stage_timing()
    pot = wrangler.output_zeros(wrangler._actx)
    if int(source_box_lists.size) == 0:
        return pot, wrangler._stage_timing(timing_start)

    kwargs = {
        **wrangler.extra_kwargs,
        **wrangler.self_extra_kwargs,
        **wrangler.box_target_list_kwargs(),
    }
    p2p_strengths = src_weights
    max_nsources = wrangler.max_nsources_in_one_box

    upsampled_payload = wrangler._get_upsampled_source_device_payload(
        source_box_lists, wrangler.close_quadrature_order
    )
    if upsampled_payload is not None:
        upsampled, gather, matrix, source_kwargs = upsampled_payload
        upsampled_weights = [
            upsampled.upsample_device(wrangler._actx, weights, gather, matrix)
            for weights in src_weights
        ]
        if isinstance(src_weights, np.ndarray):
            upsampled_weights = obj_array_1d(upsampled_weights)
        p2p_strengths = upsampled_weights
        kwargs.update(source_kwargs)
        max_nsources = (
            int(wrangler.close_quadrature_order) ** wrangler.tree.dimensions
        )
        if wrangler.tree_indep.exclude_self:
            if wrangler._no_exclude_target_to_source_dev is None:
                wrangler._no_exclude_target_to_source_dev = cl.array.to_device(
                    wrangler.queue,
                    np.full(wrangler.tree.ntargets, -1, dtype=np.int32),
                )
            kwargs["target_to_source"] = wrangler._no_exclude_target_to_source_dev
    else:
        kwargs.update(wrangler.box_source_list_kwargs())
        if isinstance(kwargs.get("target_to_source"), np.ndarray):
            kwargs["target_to_source"] = cl.array.to_device(
                wrangler.queue, kwargs["target_to_source"]
            )

    pot_res = wrangler.tree_indep.p2p()(
        wrangler._actx,
        target_boxes=target_boxes,
        source_box_starts=source_box_starts,
        source_box_lists=source_box_lists,
        strength=p2p_strengths,
        result=pot,
        max_nsources_in_one_box=max_nsources,
        max_ntargets_in_one_box=wrangler.max_ntargets_in_one_box,
        **kwargs,
    )
    for pot_i, pot_res_i in zip(pot, pot_res, strict=True):
        assert pot_i is pot_res_i
    return pot, wrangler._stage_timing(timing_start)
