# SPDX-License-Identifier: MIT
"""Single-field top-level native volume FMM driver."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.out_of_core import StreamRunStats, SubtreeStreamConfig
from volumential.fmm.native_driver._helpers import (
    NativeTraversalMode,
    _call_stage,
    _is_boxtree_style_wrangler,
    _is_cl_array,
    _resolve_wrangler_actx,
    logger,
    validate_traversal_mode,
)
from volumential.fmm.native_driver._m2l import _execute_native_m2l
from volumential.fmm.native_driver._near_lists import (
    _execute_native_list1,
    _execute_native_list3,
    _execute_native_list4,
)
from volumential.fmm.native_driver.plan import (
    NativeFMMPlan,
    NativeTraversalAdapter,
    _populate_memory_stats,
    build_native_fmm_plan,
)


if TYPE_CHECKING:
    from volumential.fmm.driver import (
        ExpansionWranglerInterface,
        FMMArray,
        WranglerProtocol,
    )


def drive_native_fmm(
    plan_or_tree: NativeFMMPlan | NativeTraversalAdapter | Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol | Any,
    src_weights: Any,
    src_func: Any = None,
    *,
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
    n_rhs_hint: int = 1,
) -> FMMArray:
    """Execute all 6 FMM stages using ``volumential._runtime.traversal``.

    Completely bypasses ``boxtree.traversal`` and ``boxtree.fmm.drive_fmm``:
    upward pass (P2M + M2M), near-field List 1 (with optional out-of-core
    Morton subtree halo streaming or PDE-conforming leaf engine), far-field
    List 2 (M2L, streamed level-by-level/chunk-by-chunk in ``implicit_morton``
    and ``dual_tree`` modes), adaptive List 3 (M2P) and List 4 (P2L), and
    downward pass (L2L + L2P) all execute directly against
    :class:`NativeFMMPlan`.

    Parameters
    ----------
    plan_or_tree:
        A :class:`NativeFMMPlan`, :class:`NativeTraversalAdapter`, or particle
        tree object (e.g. ``tree`` or ``traversal.tree``).
    expansion_wrangler:
        A :class:`~volumential.fmm.driver.WranglerProtocol` /
        :class:`~volumential.fmm.driver.ExpansionWranglerInterface` wrangler
        (``FPNDSumpyExpansionWrangler``, ``FPNDFMMLibExpansionWrangler``, with
        or without PDE-conforming engines) or a standard
        ``sumpy.fmm.SumpyExpansionWrangler``.
    src_weights:
        Far-field source weights (density times quadrature weights).
    src_func:
        Near-field bare source density (defaults to *src_weights* for particle
        wranglers).
    traversal_mode:
        Native traversal strategy: ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    out_of_core:
        When ``True``, stream List 1 near-field evaluation through
        ``OutOfCoreSubtreeDriver`` using thin Morton surface halos.
    ooc_config:
        Optional ``SubtreeStreamConfig`` for out-of-core streaming.
    max_vram_bytes:
        Optional VRAM budget in bytes for traversal mode selection, M2L
        chunking, and out-of-core List 1 streaming.
    m2l_chunk_boxes:
        Optional maximum number of target boxes per streaming List 2 M2L batch.
    timing_data:
        Optional dict updated with per-stage wall-time summaries.
    memory_stats:
        Optional dict populated with resident and peak-stage interaction-list
        VRAM accounting from :class:`NativeFMMMemoryReport`.
    reorder_sources:
        Reorder input source arrays from user order to tree order.
    reorder_potentials:
        Reorder output potentials from tree order back to user order.
    list1_only:
        Evaluate only List 1 near-field interactions.
    exclude_list1:
        Skip List 1 near-field interactions (far-field only).
    check_finite:
        Verify finite near-field outputs.
    canonical_src_weights:
        Hint that *src_weights* match canonical GL box weights.
    transform:
        Loopty schedule hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    n_rhs_hint:
        Expected multi-RHS reuse hint for ``traversal_mode="auto"``.

    Returns
    -------
    FMMArray
        Computed volume or particle potential array(s).
    """
    from volumential.fmm.driver import (
        TimingRecorder,
        _add_obj_arrays,
        _consume_stage_zero,
        _env_flag_enabled,
        _normalize_source_fields,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    wrangler: Any = expansion_wrangler
    boxtree_style = _is_boxtree_style_wrangler(wrangler)
    recorder = TimingRecorder()
    logger.info(
        "start native fmm (mode=%s, out_of_core=%s)", traversal_mode, out_of_core
    )

    if src_func is None:
        src_func = src_weights

    # Infer queue from inputs, wrangler, or adapter.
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

    # Build or reuse NativeFMMPlan (zero boxtree.traversal!).
    # Note: FMMLib wranglers operate on host NumPy traversal arrays.
    is_fmmlib_wrangler = getattr(wrangler, "_fmmlib_actx", None) is not None or (
        not boxtree_style
        and isinstance(getattr(wrangler, "traversal", None), NativeTraversalAdapter)
        and wrangler.traversal.queue is None
    )
    plan_queue = None if is_fmmlib_wrangler else inferred_queue

    native_plan = build_native_fmm_plan(
        plan_or_tree,
        traversal_mode=traversal_mode,
        queue=plan_queue,
        transform=transform,
        n_rhs_hint=n_rhs_hint,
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

    src_weights = _normalize_source_fields(
        src_weights,
        wrangler.dtype,
        expected_length=expected_src,
        field_name="src_weights",
    )
    src_func = _normalize_source_fields(
        src_func,
        wrangler.dtype,
        expected_length=expected_src,
        field_name="src_func",
    )
    ns = len(src_weights)
    if ns != len(src_func):
        raise ValueError("src_weights and src_func must have the same field count")

    validate_fn = getattr(wrangler, "validate_source_fields", None)
    if validate_fn is not None:
        validate_fn(ns, list1_only=list1_only)

    queue = (
        src_func[0].queue
        if _is_cl_array(src_func[0])
        else src_weights[0].queue
        if _is_cl_array(src_weights[0])
        else inferred_queue
    )
    prepare_fn = getattr(wrangler, "prepare_driver_inputs", None)
    if prepare_fn is not None:
        prepared_trav, src_weights, src_func, queue = prepare_fn(
            adapter, src_weights, src_func, queue
        )
        if isinstance(prepared_trav, NativeTraversalAdapter):
            adapter = prepared_trav
            native_plan.traversal = adapter

    actx = _resolve_wrangler_actx(wrangler, queue)

    if reorder_sources:
        for i in range(ns):
            src_weights[i] = wrangler.reorder_sources(src_weights[i])
            src_func[i] = wrangler.reorder_sources(src_func[i])

    eff_check_finite = bool(check_finite) or _env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    pass_ctx_fn = getattr(wrangler, "fmm_pass_context", None)
    # Disable deferred PDE-conforming List-1 decode when out-of-core streaming
    # evaluates List 1 outside the PDE-conforming engine's internal cache.
    pass_ctx = (
        pass_ctx_fn(
            direct_evaluation=False,
            list1_only=bool(list1_only),
            n_fields=ns,
            check_finite=eff_check_finite or bool(native_plan.out_of_core),
            canonical_src_weights=bool(canonical_src_weights),
        )
        if pass_ctx_fn is not None
        else nullcontext()
    )

    peak_stage_csr_bytes = 0
    ooc_stats: StreamRunStats | None = None

    with pass_ctx:
        # Stage 1 & 2: Upward pass (P2M + M2M)
        mpole_exps: Any = None
        if not list1_only:
            mpole_exps, fut = _call_stage(
                wrangler,
                "form_multipoles",
                adapter.level_start_source_box_nrs,
                adapter.source_boxes,
                list(src_weights) if boxtree_style else src_weights,
                actx=actx,
                boxtree_style=boxtree_style,
            )
            recorder.add("form_multipoles", fut)

            mpole_exps, fut = _call_stage(
                wrangler,
                "coarsen_multipoles",
                adapter.level_start_source_parent_box_nrs,
                adapter.source_parent_boxes,
                mpole_exps,
                actx=actx,
                boxtree_style=boxtree_style,
            )
            recorder.add("coarsen_multipoles", fut)

        # Stage 3: Near-field List 1
        potentials, fut, l1_bytes, ooc_stats = _execute_native_list1(
            native_plan,
            wrangler,
            src_func,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
            check_finite=eff_check_finite,
            exclude_list1=exclude_list1,
            list1_only=list1_only,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l1_bytes)
        if fut is not None:
            recorder.add("eval_direct", fut)
        src_func = None

        if list1_only:
            result = (
                wrangler.reorder_potentials(potentials)
                if reorder_potentials
                else potentials
            )
            result = (
                wrangler.finalize_potentials(actx, result)
                if boxtree_style
                else wrangler.finalize_potentials(result)
            )
            native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
            native_plan.last_ooc_stats = ooc_stats
            if timing_data is not None:
                timing_data.update(recorder.summarize())
            if memory_stats is not None:
                _populate_memory_stats(memory_stats, native_plan)
            return result

        # Stage 4: Far-field List 2 (M2L)
        local_exps, fut, l2_bytes = _execute_native_m2l(
            native_plan,
            wrangler,
            mpole_exps,
            actx=actx,
            queue=queue,
            boxtree_style=boxtree_style,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l2_bytes)
        if fut is not None:
            recorder.add("multipole_to_local", fut)

        # Stage 5: Adaptive cross-level List 3 (M2P)
        mpole_res, fut, l3_bytes = _execute_native_list3(
            native_plan,
            wrangler,
            mpole_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        del mpole_exps
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l3_bytes)
        if fut is not None:
            recorder.add("eval_multipoles", fut)
        if not _consume_stage_zero(wrangler) and mpole_res is not None:
            potentials = _add_obj_arrays(potentials, mpole_res, inplace=True)
        del mpole_res

        # Stage 6a: Adaptive cross-level List 4 (P2L)
        local_res, fut, l4_bytes = _execute_native_list4(
            native_plan,
            wrangler,
            list(src_weights) if boxtree_style else src_weights,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        peak_stage_csr_bytes = max(peak_stage_csr_bytes, l4_bytes)
        if fut is not None:
            recorder.add("form_locals", fut)
        if not _consume_stage_zero(wrangler) and local_res is not None:
            if (
                _is_cl_array(local_exps)
                and _is_cl_array(local_res)
                and local_exps.dtype
                == np.result_type(local_exps.dtype, local_res.dtype)
                and local_exps.shape == local_res.shape
            ):
                local_exps += local_res
            else:
                local_exps = local_exps + local_res
        del local_res
        src_weights = None

        # Stage 6b: Downward pass L2L (refine_locals)
        local_exps, fut = _call_stage(
            wrangler,
            "refine_locals",
            adapter.level_start_target_or_target_parent_box_nrs,
            adapter.target_or_target_parent_boxes,
            local_exps,
            actx=actx,
            boxtree_style=boxtree_style,
        )
        if fut is not None:
            recorder.add("refine_locals", fut)

        # Stage 6c: Downward pass L2P (eval_locals)
        acc_inplace = (
            not boxtree_style
            and hasattr(wrangler, "_pde_accumulate_pot")
            and getattr(wrangler, "_pde_driver_pass_active", False)
            and not native_plan.out_of_core
        )
        if acc_inplace:
            wrangler._pde_accumulate_pot = potentials
        try:
            local_pot, fut = _call_stage(
                wrangler,
                "eval_locals",
                adapter.level_start_target_box_nrs,
                adapter.target_boxes,
                local_exps,
                actx=actx,
                boxtree_style=boxtree_style,
            )
        finally:
            if acc_inplace:
                wrangler._pde_accumulate_pot = None
        del local_exps
        if fut is not None:
            recorder.add("eval_locals", fut)
        if local_pot is not potentials:
            potentials = _add_obj_arrays(potentials, local_pot, inplace=True)
        del local_pot

    result = (
        wrangler.reorder_potentials(potentials) if reorder_potentials else potentials
    )
    if reorder_potentials:
        del potentials
    result = (
        wrangler.finalize_potentials(actx, result)
        if boxtree_style
        else wrangler.finalize_potentials(result)
    )

    native_plan.last_peak_stage_csr_bytes = peak_stage_csr_bytes
    native_plan.last_ooc_stats = ooc_stats
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    if memory_stats is not None:
        _populate_memory_stats(memory_stats, native_plan)
        pde_eng = getattr(wrangler, "_pde_conforming_engine", None)
        prec_trace = getattr(pde_eng, "precision_trace", None)
        if prec_trace is not None:
            memory_stats["precision"] = prec_trace.summary()
        else:
            w_rep = getattr(wrangler, "precision_report", None)
            if w_rep is not None:
                memory_stats["precision"] = w_rep.to_dict()
    logger.info("native fmm complete")
    return result
