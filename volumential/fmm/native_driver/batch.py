# SPDX-License-Identifier: MIT
"""Multi-RHS batched native volume FMM driver and batch stage executors."""

from __future__ import annotations

import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture
from volumential._runtime.out_of_core import (
    StreamRunStats,
    SubtreeStreamConfig,
    plan_subtree_stream,
)
from volumential._runtime.tensor_ops import scatter_boxes
from volumential._runtime.traversal import _pairs_to_csr
from volumential.fmm.native_driver._helpers import (
    NativeTraversalMode,
    _array_nbytes,
    _call_stage,
    _encode_list2_edge_classes,
    _is_boxtree_style_wrangler,
    _is_cl_array,
    _is_sumpy_preprocessed_m2l,
    _m2l_work_layout,
    _require_pyopencl,
    _resolve_wrangler_actx,
    _to_dev_if_queue,
    _to_host_np,
    validate_traversal_mode,
)
from volumential.fmm.native_driver._m2l import (
    _execute_native_m2l,
    _invalidate_m2l_tc_caches,
    _query_list2_for_level,
)
from volumential.fmm.native_driver._near_lists import (
    _execute_list1_out_of_core_field,
    _execute_native_list3,
    _execute_native_list4,
)
from volumential.fmm.native_driver.plan import (
    NativeFMMPlan,
    NativeTranslationClassesInfo,
    NativeTraversalAdapter,
    _populate_memory_stats,
    build_native_fmm_plan,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.driver import (
        ExpansionWranglerInterface,
        WranglerProtocol,
    )


def _normalize_batch_field_2d(
    arr: Any,
    dtype: Any,
    *,
    rhs_axis: int,
    expected_length: int | None,
    field_name: str,
) -> tuple[Any, bool, bool]:
    """Normalize a 2D multi-RHS array to ``(K, N)`` preserving device residency."""
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    is_trailing = rhs_axis in (1, -1)
    is_dev = _is_cl_array(arr)
    if is_dev:
        _, cla = _require_pyopencl()
        if arr.ndim != 2:
            raise ValueError(
                f"{field_name} must be 2D of shape (K, N) or (N, K), got {arr.shape}"
            )
        q_arr = arr.queue
        host_np = arr.get(queue=q_arr)
        kn = np.ascontiguousarray(host_np.T if is_trailing else host_np, dtype=dtype)
        if expected_length is not None and int(kn.shape[1]) != int(expected_length):
            raise ValueError(
                f"{field_name} has N={kn.shape[1]}, expected {expected_length}"
            )
        if (
            not is_trailing
            and np.dtype(arr.dtype) == np.dtype(dtype)
            and arr.flags.c_contiguous
        ):
            return arr, True, False
        return cla.to_device(q_arr, kn), True, is_trailing
    host_np = np.asarray(arr)
    if host_np.ndim != 2:
        raise ValueError(
            f"{field_name} must be 2D of shape (K, N) or (N, K), got {host_np.shape}"
        )
    kn = np.ascontiguousarray(host_np.T if is_trailing else host_np, dtype=dtype)
    if expected_length is not None and int(kn.shape[1]) != int(expected_length):
        raise ValueError(
            f"{field_name} has N={kn.shape[1]}, expected {expected_length}"
        )
    return kn, False, is_trailing


def _stack_batch_rows(
    rows: list[Any],
    queue: cl.CommandQueue | None,
) -> Any:
    """Stack 1D rows into a contiguous ``(K, N)`` array without host copies."""
    n_rhs = len(rows)
    r0 = rows[0]
    if _is_cl_array(r0):
        cl, cla = _require_pyopencl()
        assert queue is not None
        n_col = int(r0.size)
        row_bytes = int(r0.nbytes)
        out_dev = cla.empty(queue, (n_rhs, n_col), dtype=r0.dtype)
        for k_i, r_k in enumerate(rows):
            wait = list(getattr(r_k, "events", ())) or None
            ev = cl.enqueue_copy(
                queue,
                out_dev.base_data,
                r_k.base_data,
                dst_offset=int(out_dev.offset) + k_i * row_bytes,
                src_offset=int(r_k.offset),
                byte_count=row_bytes,
                wait_for=wait,
            )
            out_dev.add_event(ev)
        return out_dev
    return np.ascontiguousarray(np.stack([np.asarray(r) for r in rows], axis=0))


def _apply_batch_rows(
    arr_kn: Any,
    fn: Any,
    queue: cl.CommandQueue | None,
) -> Any:
    """Apply a per-RHS 1D callable *fn* to every row of a ``(K, N)`` array."""
    n_rhs = int(arr_kn.shape[0])
    if n_rhs == 0:
        return arr_kn
    is_dev = _is_cl_array(arr_kn)
    if is_dev:
        assert queue is not None
        rows = [fn(arr_kn[k].copy(queue=queue)) for k in range(n_rhs)]
        return _stack_batch_rows(rows, queue)
    rows_h = [np.asarray(fn(np.ascontiguousarray(arr_kn[k]))) for k in range(n_rhs)]
    return np.ascontiguousarray(np.stack(rows_h, axis=0))


def _reorder_batch_rows(
    wrangler: Any,
    arr_kn: Any,
    method_name: str,
    queue: cl.CommandQueue | None,
) -> Any:
    """Reorder every RHS row of a ``(K, N)`` array using *wrangler*."""
    fn = getattr(wrangler, method_name)
    return _apply_batch_rows(arr_kn, fn, queue)


def _execute_native_m2l_batch(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps_list: list[Any],
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[list[Any], Any, int]:
    """Execute Stage 4 (List 2 M2L) for ``K`` RHSs amortizing traversal setup."""
    from volumential.fmm.driver import _CombinedTimingFuture

    n_rhs = len(mpole_exps_list)
    if n_rhs == 0:
        return [], None, 0
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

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
        l2_bytes = _array_nbytes(st) + _array_nbytes(ls)
        locals_list: list[Any] = []
        futs: list[Any] = []
        try:
            for mp in mpole_exps_list:
                loc, fut = _call_stage(
                    wrangler,
                    "multipole_to_local",
                    adapter.level_start_target_or_target_parent_box_nrs,
                    adapter.target_or_target_parent_boxes,
                    st,
                    ls,
                    mp,
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                locals_list.append(loc)
                if fut is not None:
                    futs.append(fut)
        finally:
            if swapped_tc and not isinstance(orig_tc, NativeTranslationClassesInfo):
                wrangler.translation_classes_data = orig_tc
                _invalidate_m2l_tc_caches(wrangler)
        return locals_list, (_CombinedTimingFuture(futs) if futs else None), l2_bytes

    # Zero-CSR / streaming mode: amortize List-2 pair queries & translation-class
    # encoding ONCE across all K RHSs per level/chunk!
    if (
        _is_sumpy_preprocessed_m2l(wrangler)
        and actx is not None
        and queue is not None
    ):
        cl, cla = _require_pyopencl()
        timing_start = cl.enqueue_marker(queue)
        geom = native_plan.geometry
        lstarts_totp = adapter._structural_host[
            "level_start_target_or_target_parent_box_nrs"
        ]
        totp_all = adapter._structural_host["target_or_target_parent_boxes"]
        orig_tc = getattr(wrangler, "translation_classes_data", None)
        native_tc = adapter.build_translation_classes_data(queue=queue)
        swapped_non_native_b = not isinstance(orig_tc, NativeTranslationClassesInfo)
        if swapped_non_native_b:
            wrangler.translation_classes_data = native_tc
            _invalidate_m2l_tc_caches(wrangler)

        locals_list = [wrangler.local_expansion_zeros(actx) for _ in range(n_rhs)]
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
                    and precompute_kwargs[
                        "m2l_translation_classes_dependent_data"
                    ].size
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
                rscale = wrangler.level_to_rscale(lev)
                totp_lev = totp_all[start:stop]
                n_lev_tgts = int(totp_lev.size)
                bytes_per_box = max(n_preproc, n_postproc, 1) * preproc_itemsize
                max_tgt_fft = max(1, budget_bytes // bytes_per_box)
                chunk_tgt = min(n_lev_tgts, max_chunk, max_tgt_fft)

                chunk_precompute = {
                    k: v
                    for k, v in precompute_kwargs.items()
                    if k != "m2l_translation_classes_lists"
                }

                # Build level chunks ONCE and reuse across all K RHSs.
                chunks_meta = []
                for c0 in range(0, n_lev_tgts, chunk_tgt):
                    c1 = min(c0 + chunk_tgt, n_lev_tgts)
                    tgt_chunk = totp_lev[c0:c1]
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
                    ls_dev = actx.from_numpy(ls_chunk_h)
                    tc_dev = actx.from_numpy(tc_chunk_h)
                    tgt_dev = actx.from_numpy(tgt_chunk)
                    peak_csr_bytes = max(
                        peak_csr_bytes,
                        _array_nbytes(st_dev)
                        + _array_nbytes(ls_dev)
                        + _array_nbytes(tc_dev),
                    )
                    chunks_meta.append(
                        (
                            c0,
                            c1,
                            tgt_chunk,
                            tgt_dev,
                            st_dev,
                            ls_dev,
                            tc_dev,
                            ls_chunk_h,
                        )
                    )

                if not chunks_meta:
                    continue

                for k_i in range(n_rhs):
                    src_base_ibox, source_mpoles_view = (
                        wrangler.multipole_expansions_view(mpole_exps_list[k_i], lev)
                    )
                    tgt_base_ibox, target_locals_view = (
                        wrangler.local_expansions_view(locals_list[k_i], lev)
                    )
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

                    for (
                        _c0,
                        _c1,
                        tgt_chunk,
                        _tgt_dev,
                        st_dev,
                        ls_dev,
                        tc_dev,
                        _,
                    ) in chunks_meta:
                        n_chunk_tgt = int(tgt_chunk.size)
                        tgt_rel_h = tgt_chunk - int(tgt_base_ibox)
                        local_tgt_dev = actx.from_numpy(
                            np.arange(n_chunk_tgt, dtype=np.int32)
                        )
                        work = actx.np.zeros(
                            (n_chunk_tgt, n_work), dtype=work_dtype
                        )
                        m2l_knl(
                            actx,
                            src_expansions=preproc_level,
                            src_base_ibox=src_base_ibox,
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
                        local_ifft = (
                            wrangler.run_opencl_fft(
                                actx, work, inverse=True, **ifft_kwargs
                            )
                            if use_fft
                            else work
                        )
                        if use_fft:
                            del work
                        is_contiguous = (
                            int(tgt_rel_h[-1]) - int(tgt_rel_h[0]) + 1 == n_chunk_tgt
                            and bool(np.all(np.diff(tgt_rel_h) == 1))
                        )
                        if is_contiguous:
                            t0_idx = int(tgt_rel_h[0])
                            t1_idx = t0_idx + n_chunk_tgt
                            tgt_out = target_locals_view[t0_idx:t1_idx]
                        else:
                            tgt_out = actx.np.zeros(
                                (n_chunk_tgt, int(target_locals_view.shape[1])),
                                dtype=target_locals_view.dtype,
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
                            tgt_rel_i32 = np.ascontiguousarray(
                                tgt_rel_h, dtype=np.int32
                            )
                            tgt_rel_dev = cla.to_device(queue, tgt_rel_i32)
                            scatter_boxes(
                                queue,
                                tgt_out,
                                tgt_rel_dev,
                                target_locals_view,
                                accumulate=False,
                            )
                            del tgt_out, tgt_rel_dev
                        del local_ifft
                    del preproc_level
        finally:
            if swapped_non_native_b:
                wrangler.translation_classes_data = orig_tc
                _invalidate_m2l_tc_caches(wrangler)

        end_marker = cl.enqueue_marker(queue)
        return (
            locals_list,
            SumpyTimingFuture(queue, [], markers=(timing_start, end_marker)),
            peak_csr_bytes,
        )

    locals_list = []
    futs = []
    peak_csr = 0
    for mp in mpole_exps_list:
        loc, fut, l2_b = _execute_native_m2l(
            native_plan,
            wrangler,
            mp,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        locals_list.append(loc)
        if fut is not None:
            futs.append(fut)
        peak_csr = max(peak_csr, l2_b)
    return locals_list, (_CombinedTimingFuture(futs) if futs else None), peak_csr


def _execute_list1_out_of_core_batch(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    src_func_kn: Any,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[Any, StreamRunStats, int]:
    """Stream List 1 across ``K`` RHSs amortizing Morton chunk and CSR setup."""
    from volumential.fmm.driver import _as_obj_array

    n_rhs = int(src_func_kn.shape[0])
    is_dev = _is_cl_array(src_func_kn)

    # Reuse the single-RHS out-of-core chunk partition and amortize chunk CSR
    # construction across all K RHSs when chunking directly over List 1.
    adapter = native_plan.traversal
    geom = native_plan.geometry
    plan = native_plan.traversal_plan
    assert geom.leaf_box_ids is not None

    if (
        not boxtree_style
        and queue is not None
        and hasattr(wrangler, "eval_direct_batch")
        and getattr(wrangler, "near_field_table", None) is not None
    ):
        all_t, all_s = plan.query_list1_pairs(queue=None)
        ooc_plan = native_plan.ooc_plan
        if ooc_plan is None:
            ooc_plan = plan_subtree_stream(
                geom,
                config=SubtreeStreamConfig(
                    max_vram_bytes=max(
                        4096,
                        64
                        * max(1, geom.n_leaves)
                        * int(np.dtype(wrangler.dtype).itemsize),
                    ),
                    n_ring_slots=3,
                    precision_bytes=int(np.dtype(wrangler.dtype).itemsize),
                ),
                dofs_per_box=1,
                halo_scope="list1",
                traversal_plan=plan,
                queue=None,
            )
        ntargets = int(adapter.tree.ntargets)
        n_tk = len(wrangler.tree_indep.target_kernels)
        pot_arrs = [
            _require_pyopencl()[1].zeros(
                queue, (n_rhs, ntargets), dtype=wrangler.dtype
            )
            if is_dev
            else np.zeros((n_rhs, ntargets), dtype=wrangler.dtype)
            for _ in range(n_tk)
        ]
        peak_csr = 0
        t0 = time.perf_counter()
        for ch in ooc_plan.chunks:
            owned = np.sort(ch.owned_boxes)
            mask = np.isin(all_t, owned)
            _, st_h, ls_h = _pairs_to_csr(owned, all_t[mask], all_s[mask])
            t_arg = _to_dev_if_queue(owned, adapter.queue)
            st_arg = _to_dev_if_queue(st_h, adapter.queue)
            ls_arg = _to_dev_if_queue(ls_h, adapter.queue)
            peak_csr = max(peak_csr, _array_nbytes(st_arg) + _array_nbytes(ls_arg))
            chunk_pot, _ = wrangler.eval_direct_batch(
                t_arg, st_arg, ls_arg, src_func_kn, rhs_axis=0
            )
            for ti in range(n_tk):
                pot_arrs[ti] = pot_arrs[ti] + chunk_pot[ti]
        wall_ms = (time.perf_counter() - t0) * 1.0e3
        total_bytes = int(src_func_kn.nbytes)
        stats = StreamRunStats(
            n_chunks=ooc_plan.n_chunks,
            n_ring_slots_used=ooc_plan.active_ring_slots,
            total_h2d_bytes=total_bytes,
            total_d2h_bytes=total_bytes,
            peak_allocated_device_bytes=peak_csr,
            max_vram_bytes=ooc_plan.config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=0.0,
            compute_ms=wall_ms,
            d2h_ms=0.0,
            achieved_effective_gbs=0.0,
            overlap_efficiency=0.0,
            backend="opencl",
            used_loopty_ooc=False,
            device_profiling_used=False,
            memmap_used=False,
        )
        return obj_array_1d(pot_arrs), stats, peak_csr

    # Generic out-of-core fallback preserving exact StreamRunStats per RHS.
    per_k_pots: list[Any] = []
    last_stats: StreamRunStats | None = None
    peak_csr = 0
    for k_i in range(n_rhs):
        field_k = (
            src_func_kn[k_i].copy(queue=queue)
            if (is_dev and queue is not None)
            else np.ascontiguousarray(src_func_kn[k_i])
        )
        fpots, st_k, ch_csr = _execute_list1_out_of_core_field(
            native_plan,
            wrangler,
            field_k,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        per_k_pots.append(_as_obj_array(fpots))
        last_stats = st_k
        peak_csr = max(peak_csr, ch_csr)
    assert last_stats is not None
    n_out = len(per_k_pots[0])
    stacked_out = []
    for o_i in range(n_out):
        h_stack = np.stack(
            [_to_host_np(per_k_pots[k_i][o_i], queue) for k_i in range(n_rhs)],
            axis=0,
        )
        stacked_out.append(
            _require_pyopencl()[1].to_device(queue, np.ascontiguousarray(h_stack))
            if (is_dev and queue is not None)
            else np.ascontiguousarray(h_stack)
        )
    return obj_array_1d(stacked_out), last_stats, peak_csr


def drive_native_fmm_batch(
    plan_or_tree: NativeFMMPlan | NativeTraversalAdapter | Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol | Any,
    src_weights_batch: Any,
    src_func_batch: Any = None,
    *,
    rhs_axis: int = 0,
    traversal_mode: NativeTraversalMode = "auto",
    out_of_core: bool = False,
    ooc_config: SubtreeStreamConfig | None = None,
    max_vram_bytes: int | None = None,
    m2l_chunk_boxes: int | None = None,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    list1_only: bool = False,
    exclude_list1: bool = False,
    check_finite: bool = False,
    canonical_src_weights: bool = False,
    transform: str = "auto",
    n_rhs_hint: int | None = None,
) -> Any:
    """Execute batched multi-RHS volume FMM for ``K`` simultaneous source densities.

    Amortizes :class:`NativeFMMPlan` traversal construction, List-1/List-2 CSR
    and translation-class metadata, PDE-conforming orbit table loads, and
    optional ``out_of_core=True`` Morton subtree chunking across all ``K`` RHSs.

    Parameters
    ----------
    plan_or_tree:
        A :class:`NativeFMMPlan`, :class:`NativeTraversalAdapter`, or tree.
    expansion_wrangler:
        A Volumential or Sumpy expansion wrangler (with or without
        PDE-conforming acceleration).
    src_weights_batch:
        Far-field source weights of shape ``(K, N)`` (``rhs_axis=0``) or
        ``(N, K)`` (``rhs_axis=-1``).
    src_func_batch:
        Near-field bare source densities of shape ``(K, N)`` or ``(N, K)``
        (defaults to *src_weights_batch*).
    rhs_axis:
        Axis indexing the ``K`` right-hand sides: ``0`` for ``(K, N)``
        (default) or ``-1`` / ``1`` for ``(N, K)``.
    traversal_mode, out_of_core, ooc_config, max_vram_bytes, m2l_chunk_boxes:
        Passed through to :func:`build_native_fmm_plan`.
    timing_data, memory_stats:
        Optional dicts updated with stage timing and memory summaries.
    reorder_sources, reorder_potentials, list1_only, exclude_list1, check_finite:
        Same semantics as :func:`drive_native_fmm`.
    canonical_src_weights, transform, n_rhs_hint:
        Same semantics as :func:`drive_native_fmm`.

    Returns
    -------
    Any
        Computed potentials of shape ``(K, N)`` (when ``rhs_axis=0``) or
        ``(N, K)`` (when ``rhs_axis=-1``), or a 1D object array of such arrays
        for multi-target-kernel wranglers, matching :func:`drive_native_fmm`
        for every ``k in range(K)``.
    """
    from volumential.fmm.driver import (
        TimingRecorder,
        _as_obj_array,
        _CombinedTimingFuture,
        _consume_stage_zero,
        _contains_nonfinite,
        _env_flag_enabled,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    wrangler: Any = expansion_wrangler
    boxtree_style = _is_boxtree_style_wrangler(wrangler)
    recorder = TimingRecorder()

    if src_func_batch is None:
        src_func_batch = src_weights_batch

    wrangler_queue = getattr(wrangler, "queue", None)
    if wrangler_queue is None:
        setup_actx = getattr(
            getattr(wrangler, "tree_indep", None), "_setup_actx", None
        )
        wrangler_queue = getattr(setup_actx, "queue", None)

    if isinstance(plan_or_tree, NativeFMMPlan):
        adapter_queue = plan_or_tree.traversal.queue
    elif isinstance(plan_or_tree, NativeTraversalAdapter):
        adapter_queue = plan_or_tree.queue
    else:
        adapter_queue = None

    inferred_queue = wrangler_queue if wrangler_queue is not None else adapter_queue
    is_fmmlib_wrangler = getattr(wrangler, "_fmmlib_actx", None) is not None or (
        not boxtree_style
        and isinstance(getattr(wrangler, "traversal", None), NativeTraversalAdapter)
        and wrangler.traversal.queue is None
    )
    plan_queue = None if is_fmmlib_wrangler else inferred_queue

    # Infer K before building the plan so traversal_mode="auto" sees the true K.
    raw_shape = (
        src_weights_batch.shape
        if hasattr(src_weights_batch, "shape")
        else np.asarray(src_weights_batch).shape
    )
    if len(raw_shape) != 2:
        raise ValueError(
            "src_weights_batch must be 2D of shape (K, N) or (N, K), "
            f"got {raw_shape}"
        )
    is_trailing = rhs_axis in (1, -1)
    n_rhs_val = int(raw_shape[1] if is_trailing else raw_shape[0])
    eff_rhs_hint = max(n_rhs_val, 1) if n_rhs_hint is None else int(n_rhs_hint)

    native_plan = build_native_fmm_plan(
        plan_or_tree,
        traversal_mode=traversal_mode,
        queue=plan_queue,
        transform=transform,
        n_rhs_hint=eff_rhs_hint,
        max_vram_bytes=max_vram_bytes,
        out_of_core=out_of_core,
        ooc_config=ooc_config,
        m2l_chunk_boxes=m2l_chunk_boxes,
    )
    adapter = native_plan.traversal
    tree = adapter.tree
    expected_src = getattr(tree, "nsources", None)
    if expected_src is None:
        expected_src = getattr(tree, "ntargets", None)

    src_w_kn, w_is_dev, _ = _normalize_batch_field_2d(
        src_weights_batch,
        wrangler.dtype,
        rhs_axis=rhs_axis,
        expected_length=expected_src,
        field_name="src_weights_batch",
    )
    src_f_kn, f_is_dev, _ = _normalize_batch_field_2d(
        src_func_batch,
        wrangler.dtype,
        rhs_axis=rhs_axis,
        expected_length=expected_src,
        field_name="src_func_batch",
    )
    if int(src_w_kn.shape[0]) != int(src_f_kn.shape[0]):
        raise ValueError(
            f"RHS count mismatch: src_weights_batch has K={src_w_kn.shape[0]}, "
            f"src_func_batch has K={src_f_kn.shape[0]}"
        )
    queue = (
        src_f_kn.queue
        if _is_cl_array(src_f_kn)
        else src_w_kn.queue
        if _is_cl_array(src_w_kn)
        else inferred_queue
    )
    actx = _resolve_wrangler_actx(wrangler, queue)

    # Ensure device residency for OpenCL wranglers (matching drive_native_fmm).
    if queue is not None and not is_fmmlib_wrangler:
        _, cla_mod = _require_pyopencl()
        if not _is_cl_array(src_w_kn):
            src_w_kn = cla_mod.to_device(queue, np.ascontiguousarray(src_w_kn))
        if not _is_cl_array(src_f_kn):
            src_f_kn = cla_mod.to_device(queue, np.ascontiguousarray(src_f_kn))

    if reorder_sources:
        src_w_kn = _reorder_batch_rows(wrangler, src_w_kn, "reorder_sources", queue)
        src_f_kn = _reorder_batch_rows(wrangler, src_f_kn, "reorder_sources", queue)

    eff_check_finite = bool(check_finite) or _env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    pass_ctx_fn = getattr(wrangler, "fmm_pass_context", None)
    pass_ctx = (
        pass_ctx_fn(
            direct_evaluation=False,
            list1_only=bool(list1_only),
            n_fields=1,
            check_finite=eff_check_finite or bool(native_plan.out_of_core),
            canonical_src_weights=bool(canonical_src_weights),
        )
        if pass_ctx_fn is not None
        else nullcontext()
    )

    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    use_pde_batch = bool(
        not boxtree_style
        and not native_plan.out_of_core
        and pde_active_fn is not None
        and pde_engine is not None
        and pde_active_fn()
        and getattr(wrangler, "traversal", None) is adapter
        and hasattr(pde_engine, "eval_direct_batch")
    )

    peak_stage_csr_bytes = 0
    ooc_stats: StreamRunStats | None = None

    def _finalize_batch_result(pot_obj_kn: Any) -> Any:
        pot_obj = _as_obj_array(pot_obj_kn)
        n_out = len(pot_obj)
        cur_fields = [
            _reorder_batch_rows(wrangler, p_item, "reorder_potentials", queue)
            if reorder_potentials
            else p_item
            for p_item in pot_obj
        ]
        finalize_fn = getattr(wrangler, "finalize_potentials", None)
        if finalize_fn is not None and n_rhs_val > 0:
            fin_per_field: list[list[Any]] = [[] for _ in range(n_out)]
            for k_i in range(n_rhs_val):
                row_obj = obj_array_1d(
                    [
                        f[k_i].copy(queue=queue)
                        if (_is_cl_array(f) and queue is not None)
                        else np.ascontiguousarray(f[k_i])
                        for f in cur_fields
                    ]
                )
                fin_k = _as_obj_array(
                    finalize_fn(actx, row_obj)
                    if boxtree_style
                    else finalize_fn(row_obj)
                )
                for o_i in range(n_out):
                    fin_per_field[o_i].append(fin_k[o_i])
            cur_fields = [
                _stack_batch_rows(fin_per_field[o_i], queue)
                for o_i in range(n_out)
            ]
        out_fields = []
        for p_field in cur_fields:
            p_cur = p_field
            if is_trailing:
                host_nk = np.ascontiguousarray(_to_host_np(p_cur, queue).T)
                keep_dev = (
                    (w_is_dev or f_is_dev)
                    and queue is not None
                    and not is_fmmlib_wrangler
                )
                p_cur = (
                    _require_pyopencl()[1].to_device(queue, host_nk)
                    if keep_dev
                    else host_nk
                )
            elif not (w_is_dev or f_is_dev) and _is_cl_array(p_cur):
                p_cur = _to_host_np(p_cur, queue)
            out_fields.append(p_cur)
        if len(out_fields) == 1:
            return out_fields[0]
        return obj_array_1d(out_fields)

    with pass_ctx:
        # Stage 1 & 2: Upward pass (P2M + M2M)
        mpole_exps_list: list[Any] = []
        if not list1_only:
            if use_pde_batch and hasattr(pde_engine, "form_multipoles_batch"):
                mpole_exps_list, fut = pde_engine.form_multipoles_batch(
                    adapter.level_start_source_box_nrs,
                    adapter.source_boxes,
                    [src_w_kn],
                    rhs_axis=0,
                )
                if fut is not None:
                    recorder.add("form_multipoles", fut)
            else:
                futs_p2m: list[Any] = []
                for k_i in range(n_rhs_val):
                    sw_k = (
                        src_w_kn[k_i].copy(queue=queue)
                        if (_is_cl_array(src_w_kn) and queue is not None)
                        else np.ascontiguousarray(src_w_kn[k_i])
                    )
                    mp_k, fut_k = _call_stage(
                        wrangler,
                        "form_multipoles",
                        adapter.level_start_source_box_nrs,
                        adapter.source_boxes,
                        [sw_k] if boxtree_style else obj_array_1d([sw_k]),
                        actx=actx,
                        boxtree_style=boxtree_style,
                    )
                    mpole_exps_list.append(mp_k)
                    if fut_k is not None:
                        futs_p2m.append(fut_k)
                if futs_p2m:
                    recorder.add("form_multipoles", _CombinedTimingFuture(futs_p2m))

            futs_m2m: list[Any] = []
            for k_i in range(n_rhs_val):
                mp_k, fut_k = _call_stage(
                    wrangler,
                    "coarsen_multipoles",
                    adapter.level_start_source_parent_box_nrs,
                    adapter.source_parent_boxes,
                    mpole_exps_list[k_i],
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                mpole_exps_list[k_i] = mp_k
                if fut_k is not None:
                    futs_m2m.append(fut_k)
            if futs_m2m:
                recorder.add("coarsen_multipoles", _CombinedTimingFuture(futs_m2m))

        # Stage 3: Near-field List 1 (batched GEMM / orbit-resident / OOC!)
        if exclude_list1 and not list1_only:
            ntargets = int(tree.ntargets)
            n_tk = (
                len(wrangler.tree_indep.target_kernels)
                if hasattr(wrangler, "tree_indep")
                and hasattr(wrangler.tree_indep, "target_kernels")
                else 1
            )
            potentials = obj_array_1d(
                [
                    _require_pyopencl()[1].zeros(
                        queue, (n_rhs_val, ntargets), dtype=wrangler.dtype
                    )
                    if (queue is not None and not is_fmmlib_wrangler)
                    else np.zeros((n_rhs_val, ntargets), dtype=wrangler.dtype)
                    for _ in range(n_tk)
                ]
            )
            fut_l1: Any = None
            l1_bytes = 0
        elif native_plan.out_of_core:
            potentials, ooc_stats, l1_bytes = _execute_list1_out_of_core_batch(
                native_plan,
                wrangler,
                src_f_kn,
                actx=actx,
                queue=queue,
                boxtree_style=boxtree_style,
            )
            fut_l1 = None
        elif use_pde_batch:
            defer_decode = bool(
                getattr(wrangler, "_pde_defer_list1_decode", False)
                and not list1_only
                and hasattr(pde_engine, "eval_locals_batch")
            )
            potentials, fut_l1 = pde_engine.eval_direct_batch(
                src_f_kn, defer_decode=defer_decode, rhs_axis=0
            )
            potentials = _as_obj_array(potentials)
            l1_bytes = 0
        elif (
            not boxtree_style
            and hasattr(wrangler, "eval_direct_batch")
            and getattr(wrangler, "near_field_table", None) is not None
        ):
            if native_plan.traversal_plan.resolved_mode == "explicit_csr":
                st, ls = adapter._ensure_l1_csr()
            else:
                t_host = adapter._structural_host["target_boxes"]
                l1_t, l1_s = native_plan.traversal_plan.query_list1_pairs(queue=None)
                _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
                st = _to_dev_if_queue(st_h, adapter.queue)
                ls = _to_dev_if_queue(ls_h, adapter.queue)
            l1_bytes = _array_nbytes(st) + _array_nbytes(ls)
            potentials, fut_l1 = wrangler.eval_direct_batch(
                adapter.target_boxes, st, ls, src_f_kn, rhs_axis=0
            )
            potentials = _as_obj_array(potentials)
        else:
            if native_plan.traversal_plan.resolved_mode == "explicit_csr":
                st, ls = adapter._ensure_l1_csr()
            else:
                t_host = adapter._structural_host["target_boxes"]
                l1_t, l1_s = native_plan.traversal_plan.query_list1_pairs(queue=None)
                _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
                st = _to_dev_if_queue(st_h, adapter.queue)
                ls = _to_dev_if_queue(ls_h, adapter.queue)
            l1_bytes = _array_nbytes(st) + _array_nbytes(ls)
            per_k_p: list[Any] = []
            futs_l1: list[Any] = []
            for k_i in range(n_rhs_val):
                sf_k = (
                    src_f_kn[k_i].copy(queue=queue)
                    if (_is_cl_array(src_f_kn) and queue is not None)
                    else np.ascontiguousarray(src_f_kn[k_i])
                )
                pk, fk = _call_stage(
                    wrangler,
                    "eval_direct",
                    adapter.target_boxes,
                    st,
                    ls,
                    [sf_k] if boxtree_style else sf_k,
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                per_k_p.append(_as_obj_array(pk))
                if fk is not None:
                    futs_l1.append(fk)
            n_out = len(per_k_p[0])
            potentials = obj_array_1d(
                [
                    _require_pyopencl()[1].to_device(
                        queue,
                        np.ascontiguousarray(
                            np.stack(
                                [
                                    _to_host_np(per_k_p[k_i][o_i], queue)
                                    for k_i in range(n_rhs_val)
                                ],
                                axis=0,
                            )
                        ),
                    )
                    if (queue is not None and not is_fmmlib_wrangler)
                    else np.ascontiguousarray(
                        np.stack(
                            [
                                _to_host_np(per_k_p[k_i][o_i], queue)
                                for k_i in range(n_rhs_val)
                            ],
                            axis=0,
                        )
                    )
                    for o_i in range(n_out)
                ]
            )
            fut_l1 = _CombinedTimingFuture(futs_l1) if futs_l1 else None

        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l1_bytes)
        if fut_l1 is not None:
            recorder.add("eval_direct", fut_l1)
        if eff_check_finite and _contains_nonfinite(potentials, queue=queue):
            raise RuntimeError("batched native List 1 produced non-finite values")

        if list1_only:
            result = _finalize_batch_result(potentials)
            native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
            native_plan.last_ooc_stats = ooc_stats
            if timing_data is not None:
                timing_data.update(recorder.summarize())
            if memory_stats is not None:
                _populate_memory_stats(memory_stats, native_plan)
            return result

        # Stage 4: Far-field List 2 (M2L) — amortized across all K RHSs
        local_exps_list, fut_m2l, l2_bytes = _execute_native_m2l_batch(
            native_plan,
            wrangler,
            mpole_exps_list,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l2_bytes)
        if fut_m2l is not None:
            recorder.add("multipole_to_local", fut_m2l)

        # Stage 5: Adaptive List 3 (M2P)
        futs_l3: list[Any] = []
        for k_i in range(n_rhs_val):
            mp_res, fut_k, l3_b = _execute_native_list3(
                native_plan,
                wrangler,
                mpole_exps_list[k_i],
                actx=actx,
                boxtree_style=boxtree_style,
            )
            peak_stage_csr_bytes = max(peak_stage_csr_bytes, l3_b)
            if fut_k is not None:
                futs_l3.append(fut_k)
            if not _consume_stage_zero(wrangler) and mp_res is not None:
                mp_arr = _as_obj_array(mp_res)
                for o_i in range(len(potentials)):
                    if _is_cl_array(potentials[o_i]) and queue is not None:
                        potentials[o_i][k_i] += mp_arr[o_i]
                    else:
                        potentials[o_i][k_i] = potentials[o_i][k_i] + _to_host_np(
                            mp_arr[o_i], queue
                        )
        del mpole_exps_list
        if futs_l3:
            recorder.add("eval_multipoles", _CombinedTimingFuture(futs_l3))

        # Stage 6a: Adaptive List 4 (P2L)
        futs_l4: list[Any] = []
        for k_i in range(n_rhs_val):
            sw_k = (
                src_w_kn[k_i].copy(queue=queue)
                if (_is_cl_array(src_w_kn) and queue is not None)
                else np.ascontiguousarray(src_w_kn[k_i])
            )
            loc_res, fut_k, l4_b = _execute_native_list4(
                native_plan,
                wrangler,
                [sw_k] if boxtree_style else obj_array_1d([sw_k]),
                actx=actx,
                boxtree_style=boxtree_style,
            )
            peak_stage_csr_bytes = max(peak_stage_csr_bytes, l4_b)
            if fut_k is not None:
                futs_l4.append(fut_k)
            if not _consume_stage_zero(wrangler) and loc_res is not None:
                local_exps_list[k_i] = local_exps_list[k_i] + loc_res
        if futs_l4:
            recorder.add("form_locals", _CombinedTimingFuture(futs_l4))

        # Stage 6b: Downward pass L2L (refine_locals)
        futs_l2l: list[Any] = []
        for k_i in range(n_rhs_val):
            loc_k, fut_k = _call_stage(
                wrangler,
                "refine_locals",
                adapter.level_start_target_or_target_parent_box_nrs,
                adapter.target_or_target_parent_boxes,
                local_exps_list[k_i],
                actx=actx,
                boxtree_style=boxtree_style,
            )
            local_exps_list[k_i] = loc_k
            if fut_k is not None:
                futs_l2l.append(fut_k)
        if futs_l2l:
            recorder.add("refine_locals", _CombinedTimingFuture(futs_l2l))

        # Stage 6c: Downward pass L2P (eval_locals)
        if use_pde_batch and hasattr(pde_engine, "eval_locals_batch"):
            potentials, fut_l2p = pde_engine.eval_locals_batch(
                adapter.level_start_target_box_nrs,
                adapter.target_boxes,
                local_exps_list,
                out_pot_batch=potentials,
            )
            if fut_l2p is not None:
                recorder.add("eval_locals", fut_l2p)
        else:
            futs_l2p: list[Any] = []
            for k_i in range(n_rhs_val):
                lp_k, fut_k = _call_stage(
                    wrangler,
                    "eval_locals",
                    adapter.level_start_target_box_nrs,
                    adapter.target_boxes,
                    local_exps_list[k_i],
                    actx=actx,
                    boxtree_style=boxtree_style,
                )
                if fut_k is not None:
                    futs_l2p.append(fut_k)
                lp_arr = _as_obj_array(lp_k)
                for o_i in range(len(potentials)):
                    if _is_cl_array(potentials[o_i]) and queue is not None:
                        potentials[o_i][k_i] += lp_arr[o_i]
                    else:
                        potentials[o_i][k_i] = potentials[o_i][k_i] + _to_host_np(
                            lp_arr[o_i], queue
                        )
            if futs_l2p:
                recorder.add("eval_locals", _CombinedTimingFuture(futs_l2p))
        del local_exps_list

    result = _finalize_batch_result(potentials)
    native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
    native_plan.last_ooc_stats = ooc_stats
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    if memory_stats is not None:
        _populate_memory_stats(memory_stats, native_plan)
    return result
