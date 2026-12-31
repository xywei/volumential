# SPDX-License-Identifier: MIT
"""Multi-RHS batched native volume FMM driver using shared 6-stage orchestrator."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.out_of_core import StreamRunStats, SubtreeStreamConfig
from volumential.fmm.driver._drive import _run_fmm_stages
from volumential.fmm.driver._helpers import (
    _as_obj_array,
    _CombinedTimingFuture,
    _contains_nonfinite,
)
from volumential.fmm.driver._protocols import TimingRecorder
from volumential.fmm.native_driver._helpers import (
    NativeTraversalMode,
    _active_pde_engine,
    _call_stage,
    _finish_native_stats,
    _infer_native_queues,
    _is_boxtree_style_wrangler,
    _is_cl_array,
    _make_native_pass_ctx,
    _require_pyopencl,
    _resolve_wrangler_actx,
    _to_host_np,
    validate_traversal_mode,
)
from volumential.fmm.native_driver._m2l import _execute_native_m2l_batch
from volumential.fmm.native_driver._near_lists import (
    _execute_list1_out_of_core_field,
    _execute_native_list3_batch,
    _execute_native_list4_batch,
    _get_l1_csr,
    _run_chunked_list1_csr,
)
from volumential.fmm.native_driver.plan import (
    NativeFMMPlan,
    NativeTraversalAdapter,
    build_native_fmm_plan,
)


if TYPE_CHECKING:
    import pyopencl as cl

    from volumential.fmm.driver import ExpansionWranglerInterface, WranglerProtocol


def _normalize_batch_field_2d(
    arr: Any, dtype: Any, *, rhs_axis: int, expected_length: int | None,
    field_name: str,
) -> tuple[Any, bool]:
    if rhs_axis not in (0, 1, -1):
        raise ValueError(f"rhs_axis must be 0 or -1 (or 1), got {rhs_axis!r}")
    is_tr, is_dev = rhs_axis in (1, -1), _is_cl_array(arr)
    host_np = arr.get(queue=arr.queue) if is_dev else np.asarray(arr)
    if host_np.ndim != 2:
        raise ValueError(
            f"{field_name} must be 2D of shape (K, N) or (N, K), got {host_np.shape}"
        )
    kn = np.ascontiguousarray(host_np.T if is_tr else host_np, dtype=dtype)
    if expected_length is not None and int(kn.shape[1]) != int(expected_length):
        raise ValueError(
            f"{field_name} has N={kn.shape[1]}, expected {expected_length}"
        )
    if is_dev:
        if (
            not is_tr and np.dtype(arr.dtype) == np.dtype(dtype)
            and arr.flags.c_contiguous
        ):
            return arr, True
        return _require_pyopencl()[1].to_device(arr.queue, kn), True
    return kn, False


def _slice_row(arr_kn: Any, k_i: int, queue: cl.CommandQueue | None) -> Any:
    return (
        arr_kn[k_i].copy(queue=queue)
        if (_is_cl_array(arr_kn) and queue is not None)
        else np.ascontiguousarray(arr_kn[k_i])
    )


def _stack_batch_rows(rows: list[Any], queue: cl.CommandQueue | None) -> Any:
    r0 = rows[0]
    if _is_cl_array(r0):
        cl, cla = _require_pyopencl()
        assert queue is not None
        rb = int(r0.nbytes)
        out_d = cla.empty(queue, (len(rows), int(r0.size)), dtype=r0.dtype)
        for k_i, r_k in enumerate(rows):
            out_d.add_event(
                cl.enqueue_copy(
                    queue, out_d.base_data, r_k.base_data,
                    dst_offset=int(out_d.offset) + k_i * rb,
                    src_offset=int(r_k.offset), byte_count=rb,
                    wait_for=list(getattr(r_k, "events", ())) or None,
                )
            )
        return out_d
    return np.ascontiguousarray(np.stack([np.asarray(r) for r in rows], axis=0))


def _stack_per_rhs(
    per_k: list[np.ndarray], queue: cl.CommandQueue | None, *, to_device: bool
) -> Any:
    out = []
    for o_i in range(len(per_k[0])):
        h = np.ascontiguousarray(
            np.stack([_to_host_np(r[o_i], queue) for r in per_k], axis=0)
        )
        out.append(
            _require_pyopencl()[1].to_device(queue, h)
            if (to_device and queue is not None) else h
        )
    return obj_array_1d(out)


def _accum_rows(
    pots: np.ndarray, deltas: list[Any], queue: cl.CommandQueue | None
) -> np.ndarray:
    for k_i, delta in enumerate(deltas):
        if delta is None:
            continue
        for o_i, d_i in enumerate(_as_obj_array(delta)):
            if _is_cl_array(pots[o_i]) and queue is not None:
                pots[o_i][k_i] += d_i
            else:
                pots[o_i][k_i] = pots[o_i][k_i] + _to_host_np(d_i, queue)
    return pots


def _reorder_batch_rows(
    wrangler: Any, arr_kn: Any, method_name: str, queue: cl.CommandQueue | None
) -> Any:
    if (n_rhs := int(arr_kn.shape[0])) == 0:
        return arr_kn
    fn = getattr(wrangler, method_name)
    return _stack_batch_rows(
        [fn(_slice_row(arr_kn, k, queue)) for k in range(n_rhs)], queue
    )


def _map_rhs_pair(
    n_rhs: int, fn: Callable[[int], tuple[Any, Any]]
) -> tuple[list[Any], Any]:
    res, futs = [], []
    for k in range(n_rhs):
        r, f = fn(k)
        res.append(r)
        if f is not None:
            futs.append(f)
    return res, (_CombinedTimingFuture(futs) if futs else None)


def _exec_batch_list1(
    native_plan: NativeFMMPlan, wrangler: Any, sf_kn: Any, *, n_rhs: int,
    use_dev: bool, use_pde: bool, pde_eng: Any, exclude_list1: bool,
    list1_only: bool, actx: Any, queue: Any, boxtree_style: bool,
) -> tuple[Any, Any, StreamRunStats | None, int]:
    adapter, tree = native_plan.traversal, native_plan.traversal.tree
    if exclude_list1 and not list1_only:
        ntgt = int(tree.ntargets)
        n_tk = len(
            getattr(getattr(wrangler, "tree_indep", None), "target_kernels", (None,))
        )
        return obj_array_1d([
            _require_pyopencl()[1].zeros(queue, (n_rhs, ntgt), wrangler.dtype)
            if use_dev else np.zeros((n_rhs, ntgt), dtype=wrangler.dtype)
            for _ in range(n_tk)
        ]), None, None, 0
    has_batch_l1 = (
        not boxtree_style and hasattr(wrangler, "eval_direct_batch")
        and getattr(wrangler, "near_field_table", None) is not None
    )
    if native_plan.out_of_core:
        is_dev = _is_cl_array(sf_kn)
        if has_batch_l1 and queue is not None:
            ntgt = int(tree.ntargets)
            n_tk = len(wrangler.tree_indep.target_kernels)
            pa = [
                _require_pyopencl()[1].zeros(queue, (n_rhs, ntgt), wrangler.dtype)
                if is_dev else np.zeros((n_rhs, ntgt), dtype=wrangler.dtype)
                for _ in range(n_tk)
            ]
            def _ch(t_a: Any, st_a: Any, ls_a: Any) -> None:
                cp, _ = wrangler.eval_direct_batch(
                    t_a, st_a, ls_a, sf_kn, rhs_axis=0
                )
                for ti in range(n_tk):
                    pa[ti] = pa[ti] + cp[ti]
            st, cb = _run_chunked_list1_csr(
                native_plan, int(np.dtype(wrangler.dtype).itemsize),
                int(sf_kn.nbytes), "opencl", _ch,
            )
            return obj_array_1d(pa), None, st, cb
        per_k, last_st, p_csr = [], None, 0
        for k in range(n_rhs):
            fp, st_k, cb = _execute_list1_out_of_core_field(
                native_plan, wrangler, _slice_row(sf_kn, k, queue),
                actx=actx, queue=queue, boxtree_style=boxtree_style,
            )
            per_k.append(_as_obj_array(fp))
            last_st, p_csr = st_k, max(p_csr, cb)
        return _stack_per_rhs(per_k, queue, to_device=is_dev), None, last_st, p_csr
    if use_pde:
        defer = bool(
            getattr(wrangler, "_pde_defer_list1_decode", False)
            and not list1_only and hasattr(pde_eng, "eval_locals_batch")
        )
        pots, fut = pde_eng.eval_direct_batch(sf_kn, defer_decode=defer, rhs_axis=0)
        return _as_obj_array(pots), fut, None, 0
    st, ls, l1_b = _get_l1_csr(native_plan)
    if has_batch_l1:
        pots, fut = wrangler.eval_direct_batch(
            adapter.target_boxes, st, ls, sf_kn, rhs_axis=0
        )
        return _as_obj_array(pots), fut, None, l1_b
    per_k, fut = _map_rhs_pair(
        n_rhs,
        lambda k: _call_stage(
            wrangler, "eval_direct", adapter.target_boxes, st, ls,
            [_slice_row(sf_kn, k, queue)] if boxtree_style
            else _slice_row(sf_kn, k, queue),
            actx=actx, boxtree_style=boxtree_style,
        ),
    )
    return (
        _stack_per_rhs([_as_obj_array(p) for p in per_k], queue, to_device=use_dev),
        fut, None, l1_b,
    )


def drive_native_fmm_batch(
    plan_or_tree: NativeFMMPlan | NativeTraversalAdapter | Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol | Any,
    src_weights_batch: Any, src_func_batch: Any = None, *,
    rhs_axis: int = 0, traversal_mode: NativeTraversalMode = "auto",
    out_of_core: bool = False, ooc_config: SubtreeStreamConfig | None = None,
    max_vram_bytes: int | None = None, m2l_chunk_boxes: int | None = None,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True, reorder_potentials: bool = True,
    list1_only: bool = False, exclude_list1: bool = False,
    check_finite: bool = False, canonical_src_weights: bool = False,
    transform: str = "auto", n_rhs_hint: int | None = None,
) -> Any:
    """Execute batched multi-RHS volume FMM for ``K`` simultaneous densities."""
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    wrangler: Any = expansion_wrangler
    boxtree_style = _is_boxtree_style_wrangler(wrangler)
    recorder = TimingRecorder()
    if src_func_batch is None:
        src_func_batch = src_weights_batch
    inf_q, plan_q, is_fmmlib = _infer_native_queues(
        plan_or_tree, wrangler, boxtree_style
    )
    raw_sh = (
        src_weights_batch.shape if hasattr(src_weights_batch, "shape")
        else np.asarray(src_weights_batch).shape
    )
    if len(raw_sh) != 2:
        raise ValueError(
            f"src_weights_batch must be 2D of shape (K, N) or (N, K), got {raw_sh}"
        )
    is_tr = rhs_axis in (1, -1)
    n_rhs = int(raw_sh[1] if is_tr else raw_sh[0])
    native_plan = build_native_fmm_plan(
        plan_or_tree, traversal_mode=traversal_mode, queue=plan_q,
        transform=transform,
        n_rhs_hint=max(n_rhs, 1) if n_rhs_hint is None else int(n_rhs_hint),
        max_vram_bytes=max_vram_bytes, out_of_core=out_of_core,
        ooc_config=ooc_config, m2l_chunk_boxes=m2l_chunk_boxes,
    )
    adapter = native_plan.traversal
    exp = getattr(adapter.tree, "nsources", None) or getattr(
        adapter.tree, "ntargets", None
    )
    sw_kn, w_dev = _normalize_batch_field_2d(
        src_weights_batch, wrangler.dtype, rhs_axis=rhs_axis,
        expected_length=exp, field_name="src_weights_batch",
    )
    sf_kn, f_dev = _normalize_batch_field_2d(
        src_func_batch, wrangler.dtype, rhs_axis=rhs_axis,
        expected_length=exp, field_name="src_func_batch",
    )
    if int(sw_kn.shape[0]) != int(sf_kn.shape[0]):
        raise ValueError(
            f"RHS count mismatch: {sw_kn.shape[0]} vs {sf_kn.shape[0]}"
        )
    queue = (
        sf_kn.queue if _is_cl_array(sf_kn)
        else sw_kn.queue if _is_cl_array(sw_kn) else inf_q
    )
    actx = _resolve_wrangler_actx(wrangler, queue)
    use_dev = queue is not None and not is_fmmlib
    if use_dev:
        cla = _require_pyopencl()[1]
        if not _is_cl_array(sw_kn):
            sw_kn = cla.to_device(queue, np.ascontiguousarray(sw_kn))
        if not _is_cl_array(sf_kn):
            sf_kn = cla.to_device(queue, np.ascontiguousarray(sf_kn))
    if reorder_sources:
        sw_kn = _reorder_batch_rows(wrangler, sw_kn, "reorder_sources", queue)
        sf_kn = _reorder_batch_rows(wrangler, sf_kn, "reorder_sources", queue)

    eff_cf, pass_ctx = _make_native_pass_ctx(
        wrangler, native_plan, list1_only=list1_only, n_fields=1,
        check_finite=check_finite, canonical_src_weights=canonical_src_weights,
    )
    pde_eng = (
        None if native_plan.out_of_core
        else _active_pde_engine(wrangler, adapter, boxtree_style=boxtree_style)
    )
    use_pde = pde_eng is not None and hasattr(pde_eng, "eval_direct_batch")
    peak_csr, ooc_stats = 0, None

    def _track(res: Any, fut: Any, b: int) -> tuple[Any, Any]:
        nonlocal peak_csr
        peak_csr = max(peak_csr, b)
        return res, fut

    def _finalize(pot_kn: Any) -> Any:
        pot_obj = _as_obj_array(pot_kn)
        cur = [
            _reorder_batch_rows(wrangler, p, "reorder_potentials", queue)
            if reorder_potentials else p
            for p in pot_obj
        ]
        if (fin_fn := getattr(wrangler, "finalize_potentials", None)) and n_rhs > 0:
            rows = []
            for k in range(n_rhs):
                rk = obj_array_1d([_slice_row(f, k, queue) for f in cur])
                rows.append(_as_obj_array(fin_fn(actx, rk) if boxtree_style else fin_fn(rk)))  # noqa: E501
            cur = [
                _stack_batch_rows([r[o] for r in rows], queue)
                for o in range(len(pot_obj))
            ]
        keep_dev = (w_dev or f_dev) and use_dev
        out = []
        for p_item in cur:
            if is_tr:
                h_nk = np.ascontiguousarray(_to_host_np(p_item, queue).T)
                val = (
                    _require_pyopencl()[1].to_device(queue, h_nk)
                    if keep_dev else h_nk
                )
            elif not (w_dev or f_dev) and _is_cl_array(p_item):
                val = _to_host_np(p_item, queue)
            else:
                val = p_item
            out.append(val)
        return out[0] if len(out) == 1 else obj_array_1d(out)

    def _eval_l1(sf: Any) -> tuple[Any, Any]:
        nonlocal ooc_stats
        pots, fut, ooc_stats, b = _exec_batch_list1(
            native_plan, wrangler, sf, n_rhs=n_rhs, use_dev=use_dev,
            use_pde=use_pde, pde_eng=pde_eng, exclude_list1=exclude_list1,
            list1_only=list1_only, actx=actx, queue=queue,
            boxtree_style=boxtree_style,
        )
        if eff_cf and _contains_nonfinite(pots, queue=queue):
            raise RuntimeError("batched native List 1 produced non-finite values")
        return _track(pots, fut, b)

    def _eval_p2m(sw: Any) -> tuple[Any, Any]:
        if use_pde and hasattr(pde_eng, "form_multipoles_batch"):
            assert pde_eng is not None
            return pde_eng.form_multipoles_batch(
                adapter.level_start_source_box_nrs, adapter.source_boxes,
                [sw], rhs_axis=0,
            )
        return _map_rhs_pair(
            n_rhs,
            lambda k: _call_stage(
                wrangler, "form_multipoles", adapter.level_start_source_box_nrs,
                adapter.source_boxes,
                [_slice_row(sw, k, queue)] if boxtree_style
                else obj_array_1d([_slice_row(sw, k, queue)]),
                actx=actx, boxtree_style=boxtree_style,
            ),
        )

    def _eval_l2p(locs: list[Any], pots: np.ndarray) -> tuple[Any, Any]:
        if use_pde and hasattr(pde_eng, "eval_locals_batch"):
            assert pde_eng is not None
            return pde_eng.eval_locals_batch(
                adapter.level_start_target_box_nrs, adapter.target_boxes,
                locs, out_pot_batch=pots,
            )
        lps, fut = _map_rhs_pair(
            n_rhs,
            lambda k: _call_stage(
                wrangler, "eval_locals", adapter.level_start_target_box_nrs,
                adapter.target_boxes, locs[k],
                actx=actx, boxtree_style=boxtree_style,
            ),
        )
        return _accum_rows(pots, lps, queue), fut

    with pass_ctx:
        res = _run_fmm_stages(
            adapter, wrangler, sw_kn, sf_kn, list1_only=list1_only,
            reorder_potentials=reorder_potentials, recorder=recorder,
            eval_p2m=_eval_p2m,
            eval_m2m=lambda mps: _map_rhs_pair(
                n_rhs,
                lambda k: _call_stage(
                    wrangler, "coarsen_multipoles",
                    adapter.level_start_source_parent_box_nrs,
                    adapter.source_parent_boxes, mps[k],
                    actx=actx, boxtree_style=boxtree_style,
                ),
            ),
            eval_list1=_eval_l1,
            eval_m2l=lambda mps: _track(
                *_execute_native_m2l_batch(
                    native_plan, wrangler, mps,
                    actx=actx, queue=queue, boxtree_style=boxtree_style,
                )
            ),
            eval_list3=lambda mps: _track(
                *_execute_native_list3_batch(
                    native_plan, wrangler, mps,
                    actx=actx, boxtree_style=boxtree_style,
                )
            ),
            eval_list4=lambda sw: _track(
                *_execute_native_list4_batch(
                    native_plan, wrangler, [
                        [_slice_row(sw, k, queue)] if boxtree_style
                        else obj_array_1d([_slice_row(sw, k, queue)])
                        for k in range(n_rhs)
                    ],
                    actx=actx, boxtree_style=boxtree_style,
                )
            ),
            eval_l2l=lambda locs: _map_rhs_pair(
                n_rhs,
                lambda k: _call_stage(
                    wrangler, "refine_locals",
                    adapter.level_start_target_or_target_parent_box_nrs,
                    adapter.target_or_target_parent_boxes, locs[k],
                    actx=actx, boxtree_style=boxtree_style,
                ),
            ),
            eval_l2p=_eval_l2p,
            accum_pots=lambda p, ds: _accum_rows(p, ds, queue),
            accum_locals=lambda ls, ds: [
                a if b is None else a + b for a, b in zip(ls, ds, strict=True)
            ],
            finalize_fn=_finalize,
            boxtree_style=False, actx=actx,
        )

    _finish_native_stats(
        native_plan, peak_csr, ooc_stats, recorder, timing_data, memory_stats
    )
    return res
