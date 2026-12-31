# SPDX-License-Identifier: MIT
"""Native List-1 (OOC/streaming), List-3, and List-4 stage executors."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime._weak_cache import queue_identity_token
from volumential._runtime.out_of_core import (
    OutOfCoreSubtreeDriver,
    StreamRunStats,
    SubtreeChunkSpec,
    SubtreeStreamConfig,
    plan_subtree_stream,
)
from volumential._runtime.traversal import _pairs_to_csr
from volumential.fmm.native_driver._helpers import (
    _array_nbytes,
    _call_stage,
    _is_cl_array,
    _require_pyopencl,
    _to_dev_if_queue,
    _to_host_np,
)
from volumential.fmm.native_driver.plan import (
    NativeFMMPlan,
    _build_list3_by_level_host,
    _plan_auto_ooc_stream,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.driver import FMMArray


def _execute_native_list3(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    mpole_exps: FMMArray,
    *,
    actx: Any,
    boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    """Execute Stage 5 (adaptive List 3 M2P) driven directly by ``native_plan``."""
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    if plan.resolved_mode == "explicit_csr":
        tboxes_by_lev, info_by_lev = adapter._ensure_l3_data()
        res, fut = _call_stage(
            wrangler,
            "eval_multipoles",
            tboxes_by_lev,
            info_by_lev,
            mpole_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        l3_bytes = sum(_array_nbytes(a) for a in tboxes_by_lev) + sum(
            _array_nbytes(inf.starts)
            + _array_nbytes(inf.lists)
            + _array_nbytes(inf.nonempty_indices)
            for inf in info_by_lev
        )
        return res, fut, l3_bytes

    l3_t, l3_s = plan.query_list3_pairs(queue=None)
    if l3_t.size == 0:
        if getattr(wrangler, "_driver_skip_empty_stage_alloc", False):
            wrangler._last_stage_zero = True
            return None, None, 0
        out = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )
        return out, None, 0

    tboxes_h, info_h = _build_list3_by_level_host(
        l3_t,
        l3_s,
        adapter._structural_host["target_boxes"],
        native_plan.geometry.box_levels,
        native_plan.geometry.n_boxes,
        adapter.nlevels,
    )
    if adapter.queue is not None:
        tboxes_arg: list[Any] = [
            _to_dev_if_queue(a, adapter.queue) for a in tboxes_h
        ]
        info_arg = [inf.to_device(adapter.queue) for inf in info_h]
    else:
        tboxes_arg = list(tboxes_h)
        info_arg = info_h

    l3_bytes = sum(_array_nbytes(a) for a in tboxes_arg) + sum(
        _array_nbytes(inf.starts)
        + _array_nbytes(inf.lists)
        + _array_nbytes(inf.nonempty_indices)
        for inf in info_arg
    )
    res, fut = _call_stage(
        wrangler,
        "eval_multipoles",
        tboxes_arg,
        info_arg,
        mpole_exps,
        actx=actx,
        boxtree_style=boxtree_style,
    )
    return res, fut, l3_bytes


def _execute_native_list4(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    src_weights: FMMArray,
    *,
    actx: Any,
    boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    """Execute Stage 6 (adaptive List 4 P2L) driven directly by ``native_plan``."""
    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    if plan.resolved_mode == "explicit_csr":
        st, ls = adapter._ensure_l4_csr()
        res, fut = _call_stage(
            wrangler,
            "form_locals",
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes,
            st,
            ls,
            src_weights,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        return res, fut, _array_nbytes(st) + _array_nbytes(ls)

    l4_t, l4_s = plan.query_list4_pairs(queue=None)
    if l4_t.size == 0:
        if getattr(wrangler, "_driver_skip_empty_stage_alloc", False):
            wrangler._last_stage_zero = True
            return None, None, 0
        out = (
            wrangler.local_expansion_zeros(actx)
            if boxtree_style
            else wrangler.local_expansion_zeros()
        )
        return out, None, 0

    totp_h = adapter._structural_host["target_or_target_parent_boxes"]
    _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
    st = _to_dev_if_queue(st_h, adapter.queue)
    ls = _to_dev_if_queue(ls_h, adapter.queue)
    l4_bytes = _array_nbytes(st) + _array_nbytes(ls)
    res, fut = _call_stage(
        wrangler,
        "form_locals",
        adapter.level_start_target_or_target_parent_box_nrs,
        adapter.target_or_target_parent_boxes,
        st,
        ls,
        src_weights,
        actx=actx,
        boxtree_style=boxtree_style,
    )
    return res, fut, l4_bytes


def _execute_list1_out_of_core_field(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    field: Any,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
) -> tuple[FMMArray, StreamRunStats, int]:
    """Stream List 1 near-field evaluation via ``OutOfCoreSubtreeDriver``."""
    from volumential.fmm.driver import (
        _add_obj_arrays,
        _as_obj_array,
        _is_obj_array,
    )

    adapter = native_plan.traversal
    geom = native_plan.geometry
    tree = adapter.tree
    plan = native_plan.traversal_plan
    assert geom.leaf_box_ids is not None
    leaf_ids = geom.leaf_box_ids
    n_leaves = geom.n_leaves

    field_host = _to_host_np(field, queue)
    is_complex = np.iscomplexobj(field_host)
    real_dtype = (
        np.dtype(np.float32)
        if field_host.dtype in (np.dtype(np.float32), np.dtype(np.complex64))
        else np.dtype(np.float64)
    )
    prec_bytes = int(real_dtype.itemsize)

    box_src_starts = _to_host_np(tree.box_source_starts, queue)
    box_src_counts = _to_host_np(tree.box_source_counts_nonchild, queue)
    box_tgt_starts = _to_host_np(tree.box_target_starts, queue)
    box_tgt_counts = _to_host_np(tree.box_target_counts_nonchild, queue)

    leaf_src_counts = box_src_counts[leaf_ids]
    leaf_tgt_counts = box_tgt_counts[leaf_ids]
    uniform_leaf_dofs = bool(
        n_leaves > 0
        and np.all(leaf_src_counts == leaf_src_counts[0])
        and np.all(leaf_tgt_counts == leaf_src_counts[0])
        and int(leaf_src_counts[0]) > 0
    )

    if not uniform_leaf_dofs:
        # Irregular particle counts per leaf: still partition by Morton chunks
        # and evaluate chunk-local List 1 CSR with exact halo union.
        all_t, all_s = plan.query_list1_pairs(queue=None)
        ooc_plan = native_plan.ooc_plan
        if ooc_plan is None:
            ooc_plan = plan_subtree_stream(
                geom,
                config=SubtreeStreamConfig(
                    max_vram_bytes=max(4096, 64 * max(1, n_leaves) * prec_bytes),
                    n_ring_slots=3,
                    precision_bytes=prec_bytes,
                ),
                dofs_per_box=1,
                halo_scope="list1",
                traversal_plan=plan,
                queue=None,
            )
        pot_total = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )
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
            chunk_pot, _ = _call_stage(
                wrangler,
                "eval_direct",
                t_arg,
                st_arg,
                ls_arg,
                [field] if boxtree_style else field,
                actx=actx,
                boxtree_style=boxtree_style,
            )
            pot_total = _add_obj_arrays(pot_total, chunk_pot, inplace=True)
        wall_ms = (time.perf_counter() - t0) * 1.0e3
        stats = StreamRunStats(
            n_chunks=ooc_plan.n_chunks,
            n_ring_slots_used=ooc_plan.active_ring_slots,
            total_h2d_bytes=field_host.nbytes,
            total_d2h_bytes=field_host.nbytes,
            peak_allocated_device_bytes=peak_csr,
            max_vram_bytes=ooc_plan.config.max_vram_bytes,
            wall_ms=wall_ms,
            h2d_ms=0.0,
            compute_ms=wall_ms,
            d2h_ms=0.0,
            achieved_effective_gbs=0.0,
            overlap_efficiency=0.0,
            backend="opencl" if queue is not None else "cpu",
            used_loopty_ooc=False,
            device_profiling_used=False,
            memmap_used=False,
        )
        return pot_total, stats, peak_csr

    # Uniform q^d volume-box layout: stream directly through OutOfCoreSubtreeDriver!
    n_q = int(leaf_src_counts[0])
    real_dofs_per_box = n_q * (2 if is_complex else 1)

    # Pack leaf values into (n_leaves, real_dofs_per_box) real view.
    # Fast zero-allocation slice when leaf source starts are contiguous in
    # tree order (avoiding an O(n_leaves * n_q) int64 index table).
    leaf_src_starts = box_src_starts[leaf_ids].astype(np.intp, copy=False)
    src_is_contiguous = bool(
        n_leaves > 0
        and field_host.ndim == 1
        and (
            n_leaves == 1
            or np.all(np.diff(leaf_src_starts) == n_q)
        )
    )
    if src_is_contiguous:
        s0 = int(leaf_src_starts[0])
        src_leaves = np.ascontiguousarray(
            field_host[s0 : s0 + n_leaves * n_q].reshape(n_leaves, n_q)
        )
    else:
        src_box_idx = (
            leaf_src_starts[:, None]
            + np.arange(n_q, dtype=np.intp)[None, :]
        )
        src_leaves = np.ascontiguousarray(field_host[src_box_idx])
    if is_complex:
        src_stream = np.ascontiguousarray(
            src_leaves.view(real_dtype).reshape(n_leaves, real_dofs_per_box)
        )
    else:
        src_stream = np.ascontiguousarray(
            src_leaves.astype(real_dtype, copy=False).reshape(n_leaves, n_q)
        )

    # Reuse cached OOC chunk plan, pre-bucketed List-1 pairs, and ring driver
    # on NativeFMMPlan across repeated drive_native_fmm calls (ABA-safe via
    # monotonic/handle queue token + live compute_queue identity check).
    ooc_cache_key = (real_dofs_per_box, prec_bytes, queue_identity_token(queue))
    cached_entry = native_plan._ooc_runtime_cache.get(ooc_cache_key)
    if (
        cached_entry is not None
        and not cached_entry[2].is_closed
        and cached_entry[2].compute_queue is queue
    ):
        ooc_plan, chunk_pairs, ooc_driver = cached_entry
    else:
        if cached_entry is not None:
            _, _, stale_drv = native_plan._ooc_runtime_cache.pop(ooc_cache_key)
            stale_drv.close()
        ooc_plan = native_plan.ooc_plan
        if (
            ooc_plan is None
            or ooc_plan.dofs_per_box != real_dofs_per_box
            or ooc_plan.config.precision_bytes != prec_bytes
        ):
            adapted_ooc_cfg: SubtreeStreamConfig | None = None
            if (
                native_plan.ooc_config is not None
                and native_plan.ooc_plan is not None
                and native_plan.ooc_plan.dofs_per_box == real_dofs_per_box
            ):
                adapted_ooc_cfg = replace(
                    native_plan.ooc_config, precision_bytes=prec_bytes
                )
            _, ooc_plan = _plan_auto_ooc_stream(
                geom,
                plan,
                dofs_per_box=real_dofs_per_box,
                precision_bytes=prec_bytes,
                max_vram_bytes=(
                    adapted_ooc_cfg.max_vram_bytes
                    if adapted_ooc_cfg is not None
                    else None
                ),
                ooc_config=adapted_ooc_cfg,
                queue=queue,
            )

        # Pre-bucket List-1 pairs by chunk (disjoint owned targets).
        all_t, all_s = plan.query_list1_pairs(queue=None)
        chunk_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
        for ch in ooc_plan.chunks:
            chunk_of_box[ch.owned_boxes] = ch.chunk_index
        chunk_pairs = []
        if all_t.size > 0:
            p_ch = chunk_of_box[all_t]
            order = np.argsort(p_ch, kind="stable")
            st_t, st_s = all_t[order], all_s[order]
            cnts = np.bincount(p_ch, minlength=ooc_plan.n_chunks)
            offs = np.zeros(ooc_plan.n_chunks + 1, dtype=np.intp)
            np.cumsum(cnts, out=offs[1:])
            for cid in range(ooc_plan.n_chunks):
                p0, p1 = int(offs[cid]), int(offs[cid + 1])
                chunk_pairs.append(
                    (
                        np.ascontiguousarray(st_t[p0:p1], dtype=np.int32),
                        np.ascontiguousarray(st_s[p0:p1], dtype=np.int32),
                    )
                )
        else:
            empty_i32 = np.empty(0, dtype=np.int32)
            chunk_pairs = [
                (empty_i32, empty_i32) for _ in range(ooc_plan.n_chunks)
            ]

        ooc_driver = OutOfCoreSubtreeDriver(
            ooc_plan,
            queue=queue,
            prefer_loopty_ooc=False,
        )
        if len(native_plan._ooc_runtime_cache) >= 4:
            old_key = next(iter(native_plan._ooc_runtime_cache))
            _, _, old_drv = native_plan._ooc_runtime_cache.pop(old_key)
            old_drv.close()
        native_plan._ooc_runtime_cache[ooc_cache_key] = (
            ooc_plan,
            chunk_pairs,
            ooc_driver,
        )

    # Probe output kernel count & dtype from wrangler.output_zeros().
    proto_pot = (
        wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
    )
    proto_oa = _as_obj_array(proto_pot)
    n_out_knls = len(proto_oa)
    out_was_obj = _is_obj_array(proto_pot)
    out_dtypes = [np.dtype(p.dtype) for p in proto_oa]
    out_on_dev = [_is_cl_array(p) for p in proto_oa]
    del proto_pot, proto_oa

    peak_csr_bytes = 0
    # Collect per-output-kernel host results when multi-kernel; single-kernel
    # writes directly into OutOfCoreSubtreeDriver's out_dev buffer!
    use_host_out_buf = n_out_knls > 1 or (
        out_dtypes[0].kind == "c" and not is_complex
    )
    multi_out_host: list[np.ndarray] | None = (
        [np.zeros(int(tree.ntargets), dtype=dt) for dt in out_dtypes]
        if use_host_out_buf
        else None
    )

    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    use_pde_chunk = bool(
        not boxtree_style
        and pde_active_fn is not None
        and pde_engine is not None
        and pde_active_fn()
        and getattr(wrangler, "traversal", None) is adapter
    )

    def _eval_chunk(
        chunk_spec: SubtreeChunkSpec,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        q_comp: Any,
        wait_for: Any,
    ) -> Any:
        nonlocal peak_csr_bytes
        if q_comp is not None and wait_for:
            cl_mod, _ = _require_pyopencl()
            cl_mod.wait_for_events(list(wait_for))

        # Reconstruct host view of ONLY owned + halo source boxes from staged ring.
        if q_comp is not None:
            src_h = (
                src_dev.get(queue=q_comp)
                if src_dev.size > 0
                else np.empty(src_dev.shape, dtype=real_dtype)
            )
            halo_h = (
                halo_src_dev.get(queue=q_comp)
                if halo_src_dev.size > 0
                else np.empty(halo_src_dev.shape, dtype=real_dtype)
            )
        else:
            src_h = np.asarray(src_dev)
            halo_h = np.asarray(halo_src_dev)

        def _unpack_field(arr_r: np.ndarray) -> np.ndarray:
            if arr_r.shape[0] == 0:
                return np.empty((0, n_q), dtype=field_host.dtype)
            if is_complex:
                return (
                    np.ascontiguousarray(arr_r)
                    .view(field_host.dtype)
                    .reshape(-1, n_q)
                )
            return arr_r.astype(field_host.dtype, copy=False).reshape(-1, n_q)

        owned_vals = _unpack_field(src_h)
        halo_vals = _unpack_field(halo_h)

        # Populate a sparse source field containing ONLY owned U halo boxes.
        chunk_field_host = np.zeros(field_host.shape, dtype=field_host.dtype)
        owned_boxes = chunk_spec.owned_boxes
        halo_boxes = chunk_spec.halo_boxes
        if owned_boxes.size > 0:
            idx_o = (
                box_src_starts[owned_boxes, None].astype(np.intp)
                + np.arange(n_q, dtype=np.intp)[None, :]
            )
            chunk_field_host[idx_o] = owned_vals
        if halo_boxes.size > 0:
            idx_h = (
                box_src_starts[halo_boxes, None].astype(np.intp)
                + np.arange(n_q, dtype=np.intp)[None, :]
            )
            chunk_field_host[idx_h] = halo_vals

        field_arg = (
            _require_pyopencl()[1].to_device(queue, chunk_field_host)
            if _is_cl_array(field) and queue is not None
            else chunk_field_host
        )
        if use_pde_chunk:
            assert pde_engine is not None
            pde_engine.clear_transient_state()
            chunk_pot, _ = pde_engine.eval_direct(field_arg, defer_decode=False)
        else:
            t_ch, s_ch = chunk_pairs[chunk_spec.chunk_index]
            _, st_h, ls_h = _pairs_to_csr(owned_boxes, t_ch, s_ch)

            t_arg = _to_dev_if_queue(owned_boxes, adapter.queue)
            st_arg = _to_dev_if_queue(st_h, adapter.queue)
            ls_arg = _to_dev_if_queue(ls_h, adapter.queue)
            peak_csr_bytes = max(
                peak_csr_bytes, _array_nbytes(st_arg) + _array_nbytes(ls_arg)
            )
            chunk_pot, _ = _call_stage(
                wrangler,
                "eval_direct",
                t_arg,
                st_arg,
                ls_arg,
                [field_arg] if boxtree_style else field_arg,
                actx=actx,
                boxtree_style=boxtree_style,
            )
        pot_oa = _as_obj_array(chunk_pot)
        tgt_idx_o = (
            box_tgt_starts[owned_boxes, None].astype(np.intp)
            + np.arange(n_q, dtype=np.intp)[None, :]
        )
        if multi_out_host is not None:
            for k_idx in range(n_out_knls):
                pk_h = _to_host_np(pot_oa[k_idx], queue)
                multi_out_host[k_idx][tgt_idx_o] = pk_h[tgt_idx_o]
            out_chunk_r = np.zeros(out_dev.shape, dtype=real_dtype)
        else:
            p0_h = _to_host_np(pot_oa[0], queue)
            owned_pot = np.ascontiguousarray(p0_h[tgt_idx_o])
            if is_complex:
                out_chunk_r = np.ascontiguousarray(
                    owned_pot.view(real_dtype).reshape(
                        owned_boxes.size, real_dofs_per_box
                    )
                )
            else:
                out_chunk_r = np.ascontiguousarray(
                    owned_pot.astype(real_dtype, copy=False).reshape(
                        owned_boxes.size, n_q
                    )
                )

        if q_comp is not None:
            cl_mod, _ = _require_pyopencl()
            if out_chunk_r.nbytes == 0:
                return cl_mod.enqueue_marker(q_comp)
            return cl_mod.enqueue_copy(
                q_comp, out_dev.data, out_chunk_r, is_blocking=True
            )
        np.copyto(out_dev, out_chunk_r)
        return None

    out_stream_arr, stats = ooc_driver.execute(
        src_stream, _eval_chunk, zero_outputs=False
    )

    if multi_out_host is not None:
        comps = [
            (
                _require_pyopencl()[1].to_device(queue, arr)
                if out_on_dev[k] and queue is not None
                else arr
            )
            for k, arr in enumerate(multi_out_host)
        ]
        result = obj_array_1d(comps) if (out_was_obj or len(comps) > 1) else comps[0]
        return result, stats, peak_csr_bytes

    # Scatter single-kernel streamed leaf results back into tree target order.
    if is_complex:
        out_leaves = (
            np.ascontiguousarray(out_stream_arr)
            .view(out_dtypes[0])
            .reshape(n_leaves, n_q)
        )
    else:
        out_leaves = np.ascontiguousarray(
            out_stream_arr, dtype=out_dtypes[0]
        ).reshape(n_leaves, n_q)
    full_pot_host = np.zeros(int(tree.ntargets), dtype=out_dtypes[0])
    leaf_tgt_starts = box_tgt_starts[leaf_ids].astype(np.intp, copy=False)
    tgt_is_contiguous = bool(
        n_leaves > 0
        and (
            n_leaves == 1
            or np.all(np.diff(leaf_tgt_starts) == n_q)
        )
    )
    if tgt_is_contiguous:
        t0 = int(leaf_tgt_starts[0])
        full_pot_host[t0 : t0 + n_leaves * n_q] = out_leaves.ravel()
    else:
        tgt_box_idx = (
            leaf_tgt_starts[:, None]
            + np.arange(n_q, dtype=np.intp)[None, :]
        )
        full_pot_host[tgt_box_idx] = out_leaves
    full_pot: Any = (
        _require_pyopencl()[1].to_device(queue, full_pot_host)
        if out_on_dev[0] and queue is not None
        else full_pot_host
    )
    if out_was_obj:
        full_pot = obj_array_1d([full_pot])
    return full_pot, stats, peak_csr_bytes


def _execute_native_list1(
    native_plan: NativeFMMPlan,
    wrangler: Any,
    src_func: np.ndarray,
    *,
    actx: Any,
    queue: cl.CommandQueue | None,
    boxtree_style: bool,
    check_finite: bool,
    exclude_list1: bool,
    list1_only: bool,
) -> tuple[FMMArray, Any, int, StreamRunStats | None]:
    """Execute Stage 3 (List 1 near field) via PDE-conforming, OOC, or native CSR."""
    from volumential.fmm.driver import (
        _add_obj_arrays,
        _CombinedTimingFuture,
        _contains_nonfinite,
    )

    if exclude_list1 and not list1_only:
        pot = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )
        return pot, None, 0, None

    adapter = native_plan.traversal
    plan = native_plan.traversal_plan

    # Out-of-core Morton subtree halo streaming path.
    if native_plan.out_of_core:
        potentials = None
        last_stats: StreamRunStats | None = None
        peak_csr = 0
        for idx_s, field in enumerate(src_func):
            fpots, stats, ch_csr = _execute_list1_out_of_core_field(
                native_plan,
                wrangler,
                field,
                actx=actx,
                queue=queue,
                boxtree_style=boxtree_style,
            )
            if check_finite and _contains_nonfinite(fpots, queue=queue):
                raise RuntimeError(
                    f"out-of-core list1 produced non-finite values for field {idx_s}"
                )
            last_stats = stats
            peak_csr = max(peak_csr, ch_csr)
            potentials = (
                fpots
                if potentials is None
                else _add_obj_arrays(potentials, fpots, inplace=True)
            )
        assert potentials is not None
        return potentials, None, peak_csr, last_stats

    # PDE-conforming engine hook: route directly into the engine without
    # materializing whole-tree CSR on NativeTraversalAdapter.
    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    if (
        not boxtree_style
        and pde_active_fn is not None
        and pde_engine is not None
        and pde_active_fn()
        and getattr(wrangler, "traversal", None) is adapter
    ):
        futs: list[Any] = []
        potentials = None
        defer_decode = bool(getattr(wrangler, "_pde_defer_list1_decode", False))
        for idx_s, field in enumerate(src_func):
            fpots, fut = pde_engine.eval_direct(field, defer_decode=defer_decode)
            if check_finite and _contains_nonfinite(fpots, queue=queue):
                raise RuntimeError(
                    f"PDE-conforming list1 non-finite values for field {idx_s}"
                )
            futs.append(fut)
            potentials = (
                fpots if potentials is None else _add_obj_arrays(potentials, fpots)
            )
        assert potentials is not None
        return potentials, _CombinedTimingFuture(futs), 0, None

    # Standard List 1 path (explicit_csr uses prebuilt CSR; implicit_morton /
    # dual_tree builds an ephemeral List-1 CSR for the call and drops it).
    if plan.resolved_mode == "explicit_csr":
        st, ls = adapter._ensure_l1_csr()
    else:
        t_host = adapter._structural_host["target_boxes"]
        l1_t, l1_s = plan.query_list1_pairs(queue=None)
        _, st_h, ls_h = _pairs_to_csr(t_host, l1_t, l1_s)
        st = _to_dev_if_queue(st_h, adapter.queue)
        ls = _to_dev_if_queue(ls_h, adapter.queue)
    l1_csr_bytes = _array_nbytes(st) + _array_nbytes(ls)

    if boxtree_style:
        pot, fut = _call_stage(
            wrangler,
            "eval_direct",
            adapter.target_boxes,
            st,
            ls,
            list(src_func),
            actx=actx,
            boxtree_style=True,
        )
        return pot, fut, l1_csr_bytes, None

    futs = []
    potentials = None
    for idx_s, field in enumerate(src_func):
        fpots, fut = _call_stage(
            wrangler,
            "eval_direct",
            adapter.target_boxes,
            st,
            ls,
            field,
            actx=actx,
            boxtree_style=False,
        )
        if check_finite and _contains_nonfinite(fpots, queue=queue):
            raise RuntimeError(
                f"table-based list1 produced non-finite values for field {idx_s}; "
                "check near-field table data integrity"
            )
        futs.append(fut)
        potentials = (
            fpots if potentials is None else _add_obj_arrays(potentials, fpots)
        )
    assert potentials is not None
    return potentials, _CombinedTimingFuture(futs), l1_csr_bytes, None
