# SPDX-License-Identifier: MIT
"""Two-pass volume FMM driver and shared 6-stage FMM orchestrator."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, Literal

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential.fmm.driver import _helpers as _h
from volumential.fmm.driver._protocols import (
    ExpansionWranglerInterface,
    ExtentAwareWranglerProtocol,
    FMMArray,
    TimingRecorder,
    WranglerProtocol,
    logger,
)
from volumential.mesh.interpolation import interpolate_volume_potential


def _prepare_source_fields(
    tree: Any, wrangler: Any, src_weights: Any, src_func: Any, *, list1_only: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    exp = None if tree is None else (
        getattr(tree, "nsources", None) or getattr(tree, "ntargets", None)
    )
    sw = _h._normalize_source_fields(
        src_weights, wrangler.dtype, expected_length=exp, field_name="src_weights"
    )
    sf = _h._normalize_source_fields(
        src_func, wrangler.dtype, expected_length=exp, field_name="src_func"
    )
    if len(sw) != len(sf):
        raise ValueError("src_weights and src_func must have the same field count")
    if (vfn := getattr(wrangler, "validate_source_fields", None)) is not None:
        vfn(len(sw), list1_only=list1_only)
    return sw, sf, len(sw)


def _invoke_wrangler_stage(
    wrangler: Any, method_name: str, *args: Any,
    actx: Any = None, boxtree_style: bool = False,
) -> tuple[Any, Any]:
    fn = getattr(wrangler, method_name)
    if boxtree_style:
        return fn(actx, *args), None
    out = fn(*args)
    return out if (isinstance(out, tuple) and len(out) == 2) else (out, None)


def _finalize_potentials(
    wrangler: Any, pots: Any, *, reorder_potentials: bool,
    boxtree_style: bool = False, actx: Any = None,
) -> FMMArray:
    res = wrangler.reorder_potentials(pots) if reorder_potentials else pots
    if reorder_potentials:
        del pots
    return (
        wrangler.finalize_potentials(actx, res) if boxtree_style
        else wrangler.finalize_potentials(res)
    )


def _run_fmm_stages(
    traversal: Any, wrangler: Any, src_weights: Any, src_func: Any, *,
    list1_only: bool, reorder_potentials: bool, recorder: TimingRecorder | None,
    eval_list1: Callable[[Any], tuple[Any, Any]],
    eval_m2l: Callable[[Any], tuple[Any, Any]],
    eval_list3: Callable[[Any], tuple[Any, Any]],
    eval_list4: Callable[[Any], tuple[Any, Any]],
    after_list4: Callable[[Any, Any], Any] | None = None,
    eval_p2m: Callable[[Any], tuple[Any, Any]] | None = None,
    eval_m2m: Callable[[Any], tuple[Any, Any]] | None = None,
    eval_l2l: Callable[[Any], tuple[Any, Any]] | None = None,
    eval_l2p: Callable[[Any, Any], tuple[Any, Any]] | None = None,
    accum_pots: Callable[[Any, Any], Any] | None = None,
    accum_locals: Callable[[Any, Any], Any] | None = None,
    finalize_fn: Callable[[Any], Any] | None = None,
    allow_pde_acc_inplace: bool = True, boxtree_style: bool = False,
    actx: Any = None, drop_src_weights_before_m2l: bool = False,
) -> FMMArray:
    def _rec(stage: str, fut: Any) -> None:
        if recorder is not None and fut is not None:
            recorder.add(stage, fut)

    def _call(name: str, *args: Any) -> Any:
        res, fut = _invoke_wrangler_stage(
            wrangler, name, *args, actx=actx, boxtree_style=boxtree_style
        )
        _rec(name, fut)
        return res

    fin = finalize_fn or (
        lambda p: _finalize_potentials(
            wrangler, p, reorder_potentials=reorder_potentials,
            boxtree_style=boxtree_style, actx=actx,
        )
    )
    add_p = accum_pots or (lambda a, b: _h._add_obj_arrays(a, b, inplace=True))
    add_l = accum_locals or _h._add_array_inplace

    mp: Any = None
    if not list1_only:
        if eval_p2m is not None:
            mp, fut = eval_p2m(src_weights)
            _rec("form_multipoles", fut)
        else:
            mp = _call(
                "form_multipoles", traversal.level_start_source_box_nrs,
                traversal.source_boxes,
                list(src_weights) if boxtree_style else src_weights,
            )
        if eval_m2m is not None:
            mp, fut = eval_m2m(mp)
            _rec("coarsen_multipoles", fut)
        else:
            mp = _call(
                "coarsen_multipoles", traversal.level_start_source_parent_box_nrs,
                traversal.source_parent_boxes, mp,
            )
    pots, fut = eval_list1(src_func)
    _rec("eval_direct", fut)
    src_func = None
    if list1_only:
        return fin(pots)
    if drop_src_weights_before_m2l:
        src_weights = None

    loc, fut = eval_m2l(mp)
    _rec("multipole_to_local", fut)
    mp_res, fut = eval_list3(mp)
    del mp
    _rec("eval_multipoles", fut)
    if not _h._consume_stage_zero(wrangler) and mp_res is not None:
        pots = add_p(pots, mp_res)
    del mp_res

    l4_w = (
        list(src_weights) if (boxtree_style and src_weights is not None)
        else src_weights
    )
    loc_res, fut = eval_list4(l4_w)
    _rec("form_locals", fut)
    if not _h._consume_stage_zero(wrangler) and loc_res is not None:
        loc = add_l(loc, loc_res)
    del loc_res
    if after_list4 is not None:
        pots = after_list4(src_weights, pots)
    src_weights = None

    if eval_l2l is not None:
        loc, fut = eval_l2l(loc)
        _rec("refine_locals", fut)
    else:
        loc = _call(
            "refine_locals", traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes, loc,
        )
    if eval_l2p is not None:
        lpot, fut = eval_l2p(loc, pots)
        _rec("eval_locals", fut)
    else:
        acc = (
            allow_pde_acc_inplace and not boxtree_style
            and hasattr(wrangler, "_pde_accumulate_pot")
            and getattr(wrangler, "_pde_driver_pass_active", False)
        )
        if acc:
            wrangler._pde_accumulate_pot = pots
        try:
            lpot = _call(
                "eval_locals", traversal.level_start_target_box_nrs,
                traversal.target_boxes, loc,
            )
        finally:
            if acc:
                wrangler._pde_accumulate_pot = None
    del loc
    if lpot is not pots:
        pots = add_p(pots, lpot)
    del lpot
    return fin(pots)


def _run_direct_p2p(
    traversal: Any, wrangler: Any, src_weights: np.ndarray, queue: Any, *,
    reorder_potentials: bool,
) -> FMMArray:
    if len(src_weights) > 1:
        raise NotImplementedError(
            "direct_evaluation=True with multiple source fields is not supported"
        )
    ti = getattr(wrangler, "tree_indep", None)
    if ti is None or not hasattr(ti, "target_kernels"):
        raise NotImplementedError(
            "direct_evaluation=True requires tree_indep.target_kernels "
            f"(got {type(wrangler).__name__})"
        )
    try:
        from sumpy import P2P
    except ImportError as exc:
        raise ImportError(
            "direct_evaluation=True requires optional 'sumpy'. "
            "Install volumential[bie] (or volumential[inducer])."
        ) from exc

    cl, cla = _h._require_pyopencl()
    from volumential._runtime.device import _resolve_queue, direct_self_map

    s_actx = getattr(ti, "_setup_actx", None)
    p2p_q = (
        getattr(s_actx, "queue", None) or _resolve_queue(queue, traversal, ti)
        if s_actx is not None else _resolve_queue(queue, traversal, ti)
    )
    if s_actx is None:
        if not isinstance(p2p_q, cl.CommandQueue):
            raise TypeError(
                "direct_evaluation=True requires a pyopencl.CommandQueue or "
                f"tree_indep._setup_actx (got {type(p2p_q).__name__})"
            )
        from sumpy.array_context import PyOpenCLArrayContext

        s_actx = PyOpenCLArrayContext(p2p_q)
    _dev = lambda a: (  # noqa: E731
        None if a is None else (
            cla.to_device(p2p_q, np.ascontiguousarray(a))
            if isinstance(p2p_q, cl.CommandQueue) and not isinstance(a, cla.Array)
            else a
        )
    )
    t2s = (
        _dev(direct_self_map(
            traversal.tree, getattr(wrangler, "self_extra_kwargs", None) or {}, p2p_q
        ))
        if getattr(ti, "exclude_self", False) else None
    )
    p2p = P2P(
        ti.target_kernels, t2s is not None,
        value_dtypes=[wrangler.dtype] * len(ti.target_kernels),
    )
    pkw = {
        **(getattr(wrangler, "source_extra_kwargs", None) or {}),
        **(getattr(wrangler, "kernel_extra_kwargs", None) or {}),
        **({"target_to_source": t2s} if t2s is not None else {}),
    }
    p2p_out = p2p(
        s_actx, obj_array_1d([_dev(ax) for ax in traversal.tree.targets]),
        obj_array_1d([_dev(ax) for ax in traversal.tree.sources]),
        (_dev(src_weights[0]),), **pkw,
    )
    wfn = getattr(wrangler, "wrap_direct_p2p_output", None)
    pots = (
        wfn(p2p_out) if wfn is not None
        else (p2p_out[0] if len(p2p_out) == 1 else obj_array_1d(list(p2p_out)))
    )
    return _finalize_potentials(
        wrangler, pots, reorder_potentials=reorder_potentials
    )


def drive_volume_fmm(
    traversal: Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol,
    src_weights: Any, src_func: Any, direct_evaluation: bool = False,
    timing_data: dict[str, Any] | None = None, reorder_sources: bool = True,
    reorder_potentials: bool = True, *, extent_aware: bool = False,
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree",
    out_of_core: bool = False, ooc_config: Any = None,
    max_vram_bytes: int | None = None,
    memory_stats: dict[str, Any] | None = None, **kwargs: Any,
) -> FMMArray:
    """Evaluate a volume potential via the two-pass FMM plus table-driven List 1."""
    from volumential.fmm.native_driver import (
        NativeFMMPlan,
        NativeTraversalAdapter,
        drive_native_fmm,
        validate_traversal_mode,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=True)
    if "allow_list1_p2p_fallback" in kwargs:
        raise TypeError(
            "drive_volume_fmm no longer accepts allow_list1_p2p_fallback; "
            "non-finite list1 table results now raise an error"
        )
    is_nat = isinstance(traversal, (NativeFMMPlan, NativeTraversalAdapter))
    if not direct_evaluation and (
        traversal_mode != "boxtree" or is_nat or out_of_core
        or ooc_config is not None
    ):
        if extent_aware:
            raise NotImplementedError(
                "extent_aware=True is only supported with traversal_mode='boxtree'"
            )
        eff = (
            traversal.requested_mode if (traversal_mode == "boxtree" and is_nat)
            else ("auto" if traversal_mode == "boxtree" else traversal_mode)
        )
        nkw = {k: v for k, v in kwargs.items() if k != "auto_interpolate_targets"}
        for k in (
            "list1_only", "exclude_list1", "check_finite", "canonical_src_weights"
        ):
            nkw[k] = bool(nkw.pop(k, False))
        return drive_native_fmm(
            traversal, expansion_wrangler, src_weights, src_func,
            traversal_mode=eff, out_of_core=out_of_core, ooc_config=ooc_config,
            max_vram_bytes=max_vram_bytes, timing_data=timing_data,
            memory_stats=memory_stats, reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials, **nkw,
        )

    assert isinstance(
        expansion_wrangler, (ExpansionWranglerInterface, WranglerProtocol)
    )
    wrangler: Any = expansion_wrangler
    recorder = TimingRecorder() if timing_data is not None else None
    logger.info("start fmm")
    list1_only = bool(kwargs.get("list1_only", False))
    auto_interp = bool(kwargs.pop("auto_interpolate_targets", True))
    src_weights, src_func, ns = _prepare_source_fields(
        getattr(traversal, "tree", None), wrangler, src_weights, src_func,
        list1_only=list1_only,
    )
    inv_pot = getattr(wrangler, "potential_kind", 1) == 2
    if inv_pot and direct_evaluation:
        raise ValueError(
            "global point summation omits the fractional self/exterior terms; "
            "use the table-based fractional evaluation"
        )
    queue = (
        src_func[0].queue if _h._is_cl_array(src_func[0])
        else src_weights[0].queue if _h._is_cl_array(src_weights[0])
        else getattr(wrangler, "queue", None)
    )
    if (pfn := getattr(wrangler, "prepare_driver_inputs", None)) is not None:
        traversal, src_weights, src_func, queue = pfn(
            traversal, src_weights, src_func, queue
        )
    close_lists = (
        [] if list1_only else _h._get_extent_close_lists(traversal, extent_aware)
    )
    if close_lists and not isinstance(
        expansion_wrangler, ExtentAwareWranglerProtocol
    ):
        raise TypeError(
            f"{type(wrangler).__name__} lacks eval_direct_p2p for extent-aware FMM"
        )
    tree = getattr(traversal, "tree", None)
    if (gc := getattr(wrangler, "_coincident_tree_guard_cache", None)) is None:
        gc = wrangler._coincident_tree_guard_cache = weakref.WeakKeyDictionary()
    if tree is not None and not getattr(tree, "sources_are_targets", False):
        _h._maybe_guard_coincident_source_target_tree(tree, queue, cache=gc)

    can_i = getattr(wrangler, "can_auto_interpolate_targets", None)
    if (
        auto_interp and can_i is not None and can_i() and not direct_evaluation
        and tree is not None and not getattr(tree, "sources_are_targets", False)
    ):
        if close_lists:
            raise ValueError(
                "source-only rebuilding would discard the extent-aware traversal; "
                "supply a table-compatible target layout and "
                "auto_interpolate_targets=False"
            )
        src_t, src_w = wrangler.build_source_only_context(traversal, queue)
        src_res = drive_volume_fmm(
            src_t, src_w, src_weights, src_func, direct_evaluation=False,
            timing_data=timing_data, reorder_sources=reorder_sources,
            reorder_potentials=False, auto_interpolate_targets=False, **kwargs,
        )
        interp = obj_array_1d([
            interpolate_volume_potential(
                tree.targets, src_t, src_w, p_i,
                potential_in_tree_order=True, use_mode_to_source_ids=True,
            )
            for p_i in _h._as_obj_array(src_res)
        ])
        return _finalize_potentials(
            wrangler, interp, reorder_potentials=reorder_potentials
        )
    if inv_pot and tree is not None and not tree.sources_are_targets:
        raise ValueError(
            "fractional list 1 requires the target density on source nodes; "
            "use a source-node tree or Sumpy's automatic target interpolation"
        )
    if reorder_sources:
        for i in range(ns):
            src_weights[i] = wrangler.reorder_sources(src_weights[i])
            src_func[i] = wrangler.reorder_sources(src_func[i])

    cf = bool(kwargs.get("check_finite", False)) or _h._env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    pctx = getattr(wrangler, "fmm_pass_context", None)
    pass_ctx = (
        pctx(
            direct_evaluation=direct_evaluation, list1_only=list1_only, n_fields=ns,
            check_finite=cf,
            canonical_src_weights=bool(kwargs.get("canonical_src_weights", False)),
        )
        if pctx is not None else nullcontext()
    )
    has_tf = hasattr(wrangler, "_driver_collect_timings")
    prev_tf = getattr(wrangler, "_driver_collect_timings", True) if has_tf else True
    if has_tf:
        wrangler._driver_collect_timings = timing_data is not None

    def _eval_l1(sf: Any) -> tuple[Any, Any]:
        if kwargs.get("exclude_list1") and not list1_only:
            return wrangler.output_zeros(), None
        futs, pots = [], None
        for idx_s, field in enumerate(sf):
            fp, fut = wrangler.eval_direct(
                traversal.target_boxes, traversal.neighbor_source_boxes_starts,
                traversal.neighbor_source_boxes_lists, field,
            )
            if cf and _h._contains_nonfinite(fp):
                raise RuntimeError(
                    f"table-based list1 produced non-finite values for field {idx_s}"
                )
            if recorder is not None:
                futs.append(fut)
            pots = fp if pots is None else _h._add_obj_arrays(pots, fp)
        assert pots is not None
        return pots, (_h._CombinedTimingFuture(futs) if recorder else None)

    bigger = getattr(traversal, "from_sep_bigger_lists", None)
    drop_sw = bool(
        getattr(wrangler, "_driver_skip_empty_stage_alloc", False)
        and bigger is not None and len(bigger) == 0 and not close_lists
    )
    try:
        with pass_ctx:
            if direct_evaluation:
                return _run_direct_p2p(
                    traversal, wrangler, src_weights, queue,
                    reorder_potentials=reorder_potentials,
                )
            t = traversal
            result = _run_fmm_stages(
                t, wrangler, src_weights, src_func, list1_only=list1_only,
                reorder_potentials=reorder_potentials, recorder=recorder,
                eval_list1=_eval_l1,
                eval_m2l=lambda mp: wrangler.multipole_to_local(
                    t.level_start_target_or_target_parent_box_nrs,
                    t.target_or_target_parent_boxes, t.from_sep_siblings_starts,
                    t.from_sep_siblings_lists, mp,
                ),
                eval_list3=lambda mp: wrangler.eval_multipoles(
                    t.target_boxes_sep_smaller_by_source_level,
                    t.from_sep_smaller_by_level, mp,
                ),
                eval_list4=lambda sw: wrangler.form_locals(
                    t.level_start_target_or_target_parent_box_nrs,
                    t.target_or_target_parent_boxes, t.from_sep_bigger_starts,
                    t.from_sep_bigger_lists, sw,
                ),
                after_list4=(
                    lambda sw, p: _h._apply_extent_close_lists(
                        t, close_lists, wrangler, sw, p, recorder
                    )
                ) if close_lists else None,
                drop_src_weights_before_m2l=drop_sw,
            )
    finally:
        if has_tf:
            wrangler._driver_collect_timings = prev_tf

    if timing_data is not None and recorder is not None:
        timing_data.update(recorder.summarize())
    if list1_only:
        logger.warning("only list 1 results are returned")
    else:
        logger.info("fmm complete")
    return result
