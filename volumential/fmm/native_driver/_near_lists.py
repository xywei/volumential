# SPDX-License-Identifier: MIT
"""Native List-1 (OOC/streaming), List-3, and List-4 stage executors."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime._weak_cache import queue_identity_token
from volumential._runtime.out_of_core import (
    OutOfCoreSubtreeDriver,
    StreamRunStats,
    SubtreeStreamConfig,
    plan_subtree_stream,
)
from volumential._runtime.traversal import _pairs_to_csr
from volumential.fmm.driver._helpers import (
    _add_obj_arrays,
    _as_obj_array,
    _CombinedTimingFuture,
    _contains_nonfinite,
    _is_obj_array,
)
from volumential.fmm.native_driver._helpers import (
    _active_pde_engine,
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
    _list3_nbytes,
    _OocCacheVal,
    _plan_auto_ooc_stream,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.driver import FMMArray


def _get_l1_csr(native_plan: NativeFMMPlan) -> tuple[Any, Any, int]:
    adapter, plan = native_plan.traversal, native_plan.traversal_plan
    if plan.resolved_mode == "explicit_csr":
        st, ls = adapter._ensure_l1_csr()
    else:
        l1_t, l1_s = plan.query_list1_pairs(queue=None)
        _, st_h, ls_h = _pairs_to_csr(
            adapter._structural_host["target_boxes"], l1_t, l1_s
        )
        st, ls = (
            _to_dev_if_queue(st_h, adapter.queue),
            _to_dev_if_queue(ls_h, adapter.queue),
        )
    return st, ls, _array_nbytes(st) + _array_nbytes(ls)


def _empty_stage_zero(
    wrangler: Any, zero_method: str, actx: Any, boxtree_style: bool
) -> tuple[Any, None, int]:
    if getattr(wrangler, "_driver_skip_empty_stage_alloc", False):
        wrangler._last_stage_zero = True
        return None, None, 0
    fn = getattr(wrangler, zero_method)
    return (fn(actx) if boxtree_style else fn()), None, 0


def _run_chunked_list1_csr(
    native_plan: NativeFMMPlan, prec_bytes: int, total_bytes: int,
    backend: Literal["opencl", "cpu"], eval_ch: Callable[[Any, Any, Any], None],
) -> tuple[StreamRunStats, int]:
    adapter, plan, geom = (
        native_plan.traversal, native_plan.traversal_plan, native_plan.geometry
    )
    all_t, all_s = plan.query_list1_pairs(queue=None)
    ooc_plan = native_plan.ooc_plan
    if ooc_plan is None:
        ooc_plan = plan_subtree_stream(
            geom,
            config=SubtreeStreamConfig(
                max_vram_bytes=max(4096, 64 * max(1, geom.n_leaves) * prec_bytes),
                n_ring_slots=3, precision_bytes=prec_bytes,
            ),
            dofs_per_box=1, halo_scope="list1", traversal_plan=plan, queue=None,
        )
    peak_csr, t0 = 0, time.perf_counter()
    for ch in ooc_plan.chunks:
        owned = np.sort(ch.owned_boxes)
        mask = np.isin(all_t, owned)
        _, st_h, ls_h = _pairs_to_csr(owned, all_t[mask], all_s[mask])
        t_a = _to_dev_if_queue(owned, adapter.queue)
        st_a = _to_dev_if_queue(st_h, adapter.queue)
        ls_a = _to_dev_if_queue(ls_h, adapter.queue)
        peak_csr = max(peak_csr, _array_nbytes(st_a) + _array_nbytes(ls_a))
        eval_ch(t_a, st_a, ls_a)
    wall = (time.perf_counter() - t0) * 1.0e3
    return StreamRunStats(
        ooc_plan.n_chunks, ooc_plan.active_ring_slots, total_bytes, total_bytes,
        peak_csr, ooc_plan.config.max_vram_bytes, wall, 0.0, wall, 0.0, 0.0, 0.0,
        backend, False, False, False,
    ), peak_csr


def _pack_real(
    arr: np.ndarray, rdt: np.dtype[Any], n_rows: int, n_q: int, is_cplx: bool
) -> np.ndarray:
    return np.ascontiguousarray(
        arr.view(rdt).reshape(n_rows, 2 * n_q) if is_cplx
        else arr.astype(rdt, copy=False).reshape(n_rows, n_q)
    )


def _unpack_real(
    arr_r: np.ndarray, dt: np.dtype[Any], n_q: int, is_cplx: bool
) -> np.ndarray:
    if arr_r.shape[0] == 0:
        return np.empty((0, n_q), dtype=dt)
    return (
        np.ascontiguousarray(arr_r).view(dt).reshape(-1, n_q) if is_cplx
        else np.ascontiguousarray(arr_r, dtype=dt).reshape(-1, n_q)
    )


def _leaf_transfer(
    flat: np.ndarray, starts: np.ndarray, n_q: int, *,
    values: np.ndarray | None = None,
) -> np.ndarray:
    nl = int(starts.size)
    contig = (
        nl > 0 and flat.ndim == 1
        and (nl == 1 or bool(np.all(np.diff(starts) == n_q)))
    )
    if contig:
        s0 = int(starts[0])
        if values is None:
            return np.ascontiguousarray(flat[s0 : s0 + nl * n_q].reshape(nl, n_q))
        flat[s0 : s0 + nl * n_q] = values.ravel()
        return flat
    idx = starts[:, None] + np.arange(n_q, dtype=np.intp)[None, :]
    if values is None:
        return np.ascontiguousarray(flat[idx])
    flat[idx] = values
    return flat


def _get_or_build_ooc_runtime(
    native_plan: NativeFMMPlan, real_dofs: int, pb: int, queue: Any
) -> _OocCacheVal:
    key = (real_dofs, pb, queue_identity_token(queue))
    entry = native_plan._ooc_runtime_cache.get(key)
    if (
        entry is not None and not entry[2].is_closed
        and entry[2].compute_queue is queue
    ):
        return entry
    if entry is not None:
        native_plan._ooc_runtime_cache.pop(key)[2].close()
    geom, plan, ooc_plan = (
        native_plan.geometry, native_plan.traversal_plan, native_plan.ooc_plan
    )
    if (
        ooc_plan is None or ooc_plan.dofs_per_box != real_dofs
        or ooc_plan.config.precision_bytes != pb
    ):
        acfg = (
            replace(native_plan.ooc_config, precision_bytes=pb)
            if (
                native_plan.ooc_config is not None
                and native_plan.ooc_plan is not None
                and native_plan.ooc_plan.dofs_per_box == real_dofs
            )
            else None
        )
        _, ooc_plan = _plan_auto_ooc_stream(
            geom, plan, dofs_per_box=real_dofs, precision_bytes=pb,
            max_vram_bytes=None if acfg is None else acfg.max_vram_bytes,
            ooc_config=acfg, queue=queue,
        )
    all_t, all_s = plan.query_list1_pairs(queue=None)
    ch_of = np.full(geom.n_boxes, -1, dtype=np.int32)
    for ch in ooc_plan.chunks:
        ch_of[ch.owned_boxes] = ch.chunk_index
    if all_t.size > 0:
        p_ch = ch_of[all_t]
        order = np.argsort(p_ch, kind="stable")
        st_t, st_s = all_t[order], all_s[order]
        offs = np.zeros(ooc_plan.n_chunks + 1, dtype=np.intp)
        np.cumsum(np.bincount(p_ch, minlength=ooc_plan.n_chunks), out=offs[1:])
        chunk_pairs = [
            (
                np.ascontiguousarray(st_t[int(offs[c]) : int(offs[c + 1])], np.int32),  # noqa: E501
                np.ascontiguousarray(st_s[int(offs[c]) : int(offs[c + 1])], np.int32),  # noqa: E501
            )
            for c in range(ooc_plan.n_chunks)
        ]
    else:
        e32 = np.empty(0, dtype=np.int32)
        chunk_pairs = [(e32, e32) for _ in range(ooc_plan.n_chunks)]
    drv = OutOfCoreSubtreeDriver(ooc_plan, queue=queue, prefer_loopty_ooc=False)
    if len(native_plan._ooc_runtime_cache) >= 4:
        native_plan._ooc_runtime_cache.pop(
            next(iter(native_plan._ooc_runtime_cache))
        )[2].close()
    native_plan._ooc_runtime_cache[key] = (ooc_plan, chunk_pairs, drv)
    return ooc_plan, chunk_pairs, drv


def _execute_native_list3_batch(
    native_plan: NativeFMMPlan, wrangler: Any, mpole_list: list[Any], *,
    actx: Any, boxtree_style: bool,
) -> tuple[list[Any], Any, int]:
    adapter, plan = native_plan.traversal, native_plan.traversal_plan
    if plan.resolved_mode == "explicit_csr":
        tb_a, inf_a = adapter._ensure_l3_data()
    else:
        l3_t, l3_s = plan.query_list3_pairs(queue=None)
        if l3_t.size == 0:
            z = [_empty_stage_zero(wrangler, "output_zeros", actx, boxtree_style)[0]
                 for _ in mpole_list]
            return z, None, 0
        tb_h, inf_h = _build_list3_by_level_host(
            l3_t, l3_s, adapter._structural_host["target_boxes"],
            native_plan.geometry.box_levels, native_plan.geometry.n_boxes,
            adapter.nlevels,
        )
        tb_a = (
            [_to_dev_if_queue(a, adapter.queue) for a in tb_h]
            if adapter.queue is not None else list(tb_h)
        )
        inf_a = (
            [i.to_device(adapter.queue) for i in inf_h]
            if adapter.queue is not None else inf_h
        )
    res, futs = [], []
    for mp in mpole_list:
        r, f = _call_stage(
            wrangler, "eval_multipoles", tb_a, inf_a, mp,
            actx=actx, boxtree_style=boxtree_style,
        )
        res.append(r)
        if f is not None:
            futs.append(f)
    return res, (_CombinedTimingFuture(futs) if futs else None), _list3_nbytes(
        tb_a, inf_a
    )


def _execute_native_list3(
    native_plan: NativeFMMPlan, wrangler: Any, mpole_exps: FMMArray, *,
    actx: Any, boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    res, fut, nb = _execute_native_list3_batch(
        native_plan, wrangler, [mpole_exps], actx=actx, boxtree_style=boxtree_style
    )
    return res[0], fut, nb


def _execute_native_list4_batch(
    native_plan: NativeFMMPlan, wrangler: Any, sw_list: list[Any], *,
    actx: Any, boxtree_style: bool,
) -> tuple[list[Any], Any, int]:
    adapter, plan = native_plan.traversal, native_plan.traversal_plan
    if plan.resolved_mode == "explicit_csr":
        st, ls = adapter._ensure_l4_csr()
    else:
        l4_t, l4_s = plan.query_list4_pairs(queue=None)
        if l4_t.size == 0:
            z = [
                _empty_stage_zero(
                    wrangler, "local_expansion_zeros", actx, boxtree_style
                )[0]
                for _ in sw_list
            ]
            return z, None, 0
        _, st_h, ls_h = _pairs_to_csr(
            adapter._structural_host["target_or_target_parent_boxes"], l4_t, l4_s
        )
        st = _to_dev_if_queue(st_h, adapter.queue)
        ls = _to_dev_if_queue(ls_h, adapter.queue)
    res, futs = [], []
    for sw in sw_list:
        r, f = _call_stage(
            wrangler, "form_locals",
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes, st, ls, sw,
            actx=actx, boxtree_style=boxtree_style,
        )
        res.append(r)
        if f is not None:
            futs.append(f)
    return (
        res, (_CombinedTimingFuture(futs) if futs else None),
        _array_nbytes(st) + _array_nbytes(ls),
    )


def _execute_native_list4(
    native_plan: NativeFMMPlan, wrangler: Any, src_weights: FMMArray, *,
    actx: Any, boxtree_style: bool,
) -> tuple[FMMArray, Any, int]:
    res, fut, nb = _execute_native_list4_batch(
        native_plan, wrangler, [src_weights], actx=actx, boxtree_style=boxtree_style
    )
    return res[0], fut, nb


def _execute_list1_out_of_core_field(
    native_plan: NativeFMMPlan, wrangler: Any, field: Any, *,
    actx: Any, queue: cl.CommandQueue | None, boxtree_style: bool,
) -> tuple[FMMArray, StreamRunStats, int]:
    adapter, geom = native_plan.traversal, native_plan.geometry
    tree = adapter.tree
    assert geom.leaf_box_ids is not None
    lids, nl = geom.leaf_box_ids, geom.n_leaves

    field_h = _to_host_np(field, queue)
    is_cplx = np.iscomplexobj(field_h)
    rdt = (
        np.dtype(np.float32)
        if field_h.dtype in (np.dtype(np.float32), np.dtype(np.complex64))
        else np.dtype(np.float64)
    )
    pb = int(rdt.itemsize)
    bs_st = _to_host_np(tree.box_source_starts, queue)
    bs_cnt = _to_host_np(tree.box_source_counts_nonchild, queue)
    bt_st = _to_host_np(tree.box_target_starts, queue)
    bt_cnt = _to_host_np(tree.box_target_counts_nonchild, queue)
    lsc = bs_cnt[lids]
    if not (
        nl > 0 and bool(np.all(lsc == lsc[0]))
        and bool(np.all(bt_cnt[lids] == lsc[0])) and int(lsc[0]) > 0
    ):
        pot_tot = (
            wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
        )

        def _eval_irreg(t_a: Any, st_a: Any, ls_a: Any) -> None:
            nonlocal pot_tot
            cp, _ = _call_stage(
                wrangler, "eval_direct", t_a, st_a, ls_a,
                [field] if boxtree_style else field,
                actx=actx, boxtree_style=boxtree_style,
            )
            pot_tot = _add_obj_arrays(pot_tot, cp, inplace=True)

        stats, p_csr = _run_chunked_list1_csr(
            native_plan, pb, field_h.nbytes,
            "opencl" if queue else "cpu", _eval_irreg,
        )
        return pot_tot, stats, p_csr

    n_q = int(lsc[0])
    src_stream = _pack_real(
        _leaf_transfer(field_h, bs_st[lids].astype(np.intp, copy=False), n_q),
        rdt, nl, n_q, is_cplx,
    )
    _, chunk_pairs, ooc_drv = _get_or_build_ooc_runtime(
        native_plan, n_q * (2 if is_cplx else 1), pb, queue
    )
    proto = wrangler.output_zeros(actx) if boxtree_style else wrangler.output_zeros()
    poa = _as_obj_array(proto)
    n_out, was_obj = len(poa), _is_obj_array(proto)
    out_dts, out_dev_f = [np.dtype(p.dtype) for p in poa], [_is_cl_array(p) for p in poa]  # noqa: E501
    del proto, poa

    peak_csr = 0
    multi_h = (
        [np.zeros(int(tree.ntargets), dtype=dt) for dt in out_dts]
        if (n_out > 1 or (out_dts[0].kind == "c" and not is_cplx)) else None
    )
    pde_eng = _active_pde_engine(wrangler, adapter, boxtree_style=boxtree_style)
    q_offs = np.arange(n_q, dtype=np.intp)[None, :]

    def _eval_chunk(spec, s_dev, h_dev, out_d, q_c, wf) -> Any:
        nonlocal peak_csr
        if q_c is not None and wf:
            _require_pyopencl()[0].wait_for_events(list(wf))

        cf_h = np.zeros(field_h.shape, dtype=field_h.dtype)
        for bx, d in ((spec.owned_boxes, s_dev), (spec.halo_boxes, h_dev)):
            if bx.size > 0:
                raw = (
                    np.asarray(d) if q_c is None
                    else d.get(queue=q_c) if d.size > 0 else np.empty(d.shape, rdt)
                )
                cf_h[bs_st[bx, None].astype(np.intp) + q_offs] = _unpack_real(
                    raw, field_h.dtype, n_q, is_cplx
                )
        f_arg = (
            _require_pyopencl()[1].to_device(queue, cf_h)
            if (_is_cl_array(field) and queue is not None) else cf_h
        )
        if pde_eng is not None:
            pde_eng.clear_transient_state()
            cp, _ = pde_eng.eval_direct(f_arg, defer_decode=False)
        else:
            t_ch, s_ch = chunk_pairs[spec.chunk_index]
            _, st_h, ls_h = _pairs_to_csr(spec.owned_boxes, t_ch, s_ch)
            t_a = _to_dev_if_queue(spec.owned_boxes, adapter.queue)
            st_a = _to_dev_if_queue(st_h, adapter.queue)
            ls_a = _to_dev_if_queue(ls_h, adapter.queue)
            peak_csr = max(peak_csr, _array_nbytes(st_a) + _array_nbytes(ls_a))
            cp, _ = _call_stage(
                wrangler, "eval_direct", t_a, st_a, ls_a,
                [f_arg] if boxtree_style else f_arg,
                actx=actx, boxtree_style=boxtree_style,
            )
        pot_oa = _as_obj_array(cp)
        t_idx = bt_st[spec.owned_boxes, None].astype(np.intp) + q_offs
        if multi_h is not None:
            for ki in range(n_out):
                multi_h[ki][t_idx] = _to_host_np(pot_oa[ki], queue)[t_idx]
            out_r = np.zeros(out_d.shape, dtype=rdt)
        else:
            out_r = _pack_real(
                np.ascontiguousarray(_to_host_np(pot_oa[0], queue)[t_idx]),
                rdt, spec.owned_boxes.size, n_q, is_cplx,
            )
        if q_c is not None:
            cl_m = _require_pyopencl()[0]
            return (
                cl_m.enqueue_marker(q_c) if out_r.nbytes == 0
                else cl_m.enqueue_copy(q_c, out_d.data, out_r, is_blocking=True)
            )
        np.copyto(out_d, out_r)
        return None

    out_arr, stats = ooc_drv.execute(src_stream, _eval_chunk, zero_outputs=False)
    if multi_h is not None:
        comps = [
            _require_pyopencl()[1].to_device(queue, a)
            if (out_dev_f[k] and queue is not None) else a
            for k, a in enumerate(multi_h)
        ]
        return (
            obj_array_1d(comps) if (was_obj or len(comps) > 1) else comps[0]
        ), stats, peak_csr
    full_h = _leaf_transfer(
        np.zeros(int(tree.ntargets), dtype=out_dts[0]),
        bt_st[lids].astype(np.intp, copy=False), n_q,
        values=_unpack_real(out_arr, out_dts[0], n_q, is_cplx),
    )
    full_p: Any = (
        _require_pyopencl()[1].to_device(queue, full_h)
        if (out_dev_f[0] and queue is not None) else full_h
    )
    return (obj_array_1d([full_p]) if was_obj else full_p), stats, peak_csr


def _eval_l1_fields(
    src_func: np.ndarray, eval_one: Callable[[Any], tuple[Any, Any]],
    err_tpl: str, check_finite: bool, queue: Any, *, inplace: bool = False,
) -> tuple[Any, list[Any]]:
    futs, pots = [], None
    for idx_s, field in enumerate(src_func):
        fp, fut = eval_one(field)
        if check_finite and _contains_nonfinite(fp, queue=queue):
            raise RuntimeError(err_tpl.format(idx_s=idx_s))
        futs.append(fut)
        pots = fp if pots is None else _add_obj_arrays(pots, fp, inplace=inplace)
    assert pots is not None
    return pots, futs


def _execute_native_list1(
    native_plan: NativeFMMPlan, wrangler: Any, src_func: np.ndarray, *,
    actx: Any, queue: cl.CommandQueue | None, boxtree_style: bool,
    check_finite: bool, exclude_list1: bool, list1_only: bool,
) -> tuple[FMMArray, Any, int, StreamRunStats | None]:
    if exclude_list1 and not list1_only:
        pot = (
            wrangler.output_zeros(actx) if boxtree_style
            else wrangler.output_zeros()
        )
        return pot, None, 0, None

    adapter = native_plan.traversal
    if native_plan.out_of_core:
        last_stats, peak_csr = None, 0

        def _ooc_one(f: Any) -> tuple[Any, None]:
            nonlocal last_stats, peak_csr
            fp, st, cb = _execute_list1_out_of_core_field(
                native_plan, wrangler, f,
                actx=actx, queue=queue, boxtree_style=boxtree_style,
            )
            last_stats, peak_csr = st, max(peak_csr, cb)
            return fp, None

        pots, _ = _eval_l1_fields(
            src_func, _ooc_one,
            "out-of-core list1 produced non-finite values for field {idx_s}",
            check_finite, queue, inplace=True,
        )
        return pots, None, peak_csr, last_stats

    if (
        pde_eng := _active_pde_engine(wrangler, adapter, boxtree_style=boxtree_style)
    ) is not None:
        defer = bool(getattr(wrangler, "_pde_defer_list1_decode", False))
        pots, futs = _eval_l1_fields(
            src_func, lambda f: pde_eng.eval_direct(f, defer_decode=defer),
            "PDE-conforming list1 non-finite values for field {idx_s}",
            check_finite, queue,
        )
        return pots, _CombinedTimingFuture(futs), 0, None

    st, ls, csr_b = _get_l1_csr(native_plan)
    if boxtree_style:
        pot, fut = _call_stage(
            wrangler, "eval_direct", adapter.target_boxes, st, ls,
            list(src_func), actx=actx, boxtree_style=True,
        )
        return pot, fut, csr_b, None

    pots, futs = _eval_l1_fields(
        src_func,
        lambda f: _call_stage(
            wrangler, "eval_direct", adapter.target_boxes, st, ls, f,
            actx=actx, boxtree_style=False,
        ),
        "table-based list1 produced non-finite values for field {idx_s}; "
        "check near-field table data integrity",
        check_finite, queue,
    )
    return pots, _CombinedTimingFuture(futs), csr_b, None
