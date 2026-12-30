# SPDX-License-Identifier: MIT
"""Two-pass volume FMM driver with table-driven List 1 near-field evaluation."""

from __future__ import annotations

import weakref
from contextlib import nullcontext
from typing import Any, Literal

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential.fmm.driver._helpers import (
    _add_obj_arrays,
    _apply_extent_close_lists,
    _as_obj_array,
    _CombinedTimingFuture,
    _consume_stage_zero,
    _contains_nonfinite,
    _env_flag_enabled,
    _get_extent_close_lists,
    _is_cl_array,
    _maybe_guard_coincident_source_target_tree,
    _normalize_source_fields,
    _require_pyopencl,
)
from volumential.fmm.driver._protocols import (
    ExpansionWranglerInterface,
    ExtentAwareWranglerProtocol,
    FMMArray,
    TimingRecorder,
    WranglerProtocol,
    logger,
)
from volumential.mesh.interpolation import interpolate_volume_potential


def drive_volume_fmm(
    traversal: Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol,
    src_weights: Any,
    src_func: Any,
    direct_evaluation: bool = False,
    timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    *,
    extent_aware: bool = False,
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree",
    out_of_core: bool = False,
    ooc_config: Any = None,
    max_vram_bytes: int | None = None,
    memory_stats: dict[str, Any] | None = None,
    **kwargs: Any,
) -> FMMArray:
    """Evaluate a volume potential via the two-pass FMM plus table-driven List 1.

    :arg traversal: A :mod:`boxtree` FMM traversal, a
        :class:`~volumential.fmm.native_driver.NativeTraversalAdapter`, a
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`, or a particle
        tree when ``traversal_mode != "boxtree"``.
    :arg expansion_wrangler: A :class:`WranglerProtocol` /
        :class:`ExpansionWranglerInterface` implementation.
    :arg src_weights: Source density multiplied by quadrature weights (far field).
    :arg src_func: Bare source density (near-field table contraction).
    :arg direct_evaluation: Bypass FMM and run a global direct P2P sum.
    :arg timing_data: Optional dict updated with per-stage wall-time summaries.
    :arg reorder_sources: Reorder inputs from user order to tree order.
    :arg reorder_potentials: Reorder outputs from tree order back to user order.
    :arg extent_aware: Evaluate separated extent-based close lists via P2P.
    :arg traversal_mode: Traversal strategy: ``"boxtree"`` (default,
        backwards-compatible), ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``. Any native mode dispatches to
        :func:`~volumential.fmm.native_driver.drive_native_fmm`.
    :arg out_of_core: Stream List 1 through Morton subtree halos via
        :func:`~volumential.fmm.native_driver.drive_native_fmm`.
    :arg ooc_config: Optional ``SubtreeStreamConfig`` for out-of-core streaming.
    :arg max_vram_bytes: Optional VRAM budget in bytes for native mode.
    :arg memory_stats: Optional dict populated with native VRAM accounting.
    """
    from volumential.fmm.native_driver import (
        NativeFMMPlan,
        NativeTraversalAdapter,
        drive_native_fmm,
        validate_traversal_mode,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=True)
    is_native_input = isinstance(
        traversal, (NativeFMMPlan, NativeTraversalAdapter)
    )
    if not direct_evaluation and (
        traversal_mode != "boxtree"
        or is_native_input
        or out_of_core
        or ooc_config is not None
    ):
        if extent_aware:
            raise NotImplementedError(
                "extent_aware=True is currently only supported with "
                "traversal_mode='boxtree'"
            )
        eff_mode = (
            traversal.requested_mode
            if (traversal_mode == "boxtree" and is_native_input)
            else ("auto" if traversal_mode == "boxtree" else traversal_mode)
        )
        native_kw = dict(kwargs)
        native_kw.pop("auto_interpolate_targets", None)
        if "allow_list1_p2p_fallback" in native_kw:
            raise TypeError(
                "drive_volume_fmm no longer accepts allow_list1_p2p_fallback; "
                "non-finite list1 table results now raise an error"
            )
        return drive_native_fmm(
            traversal,
            expansion_wrangler,
            src_weights,
            src_func,
            traversal_mode=eff_mode,
            out_of_core=out_of_core,
            ooc_config=ooc_config,
            max_vram_bytes=max_vram_bytes,
            timing_data=timing_data,
            memory_stats=memory_stats,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=bool(native_kw.pop("list1_only", False)),
            exclude_list1=bool(native_kw.pop("exclude_list1", False)),
            check_finite=bool(native_kw.pop("check_finite", False)),
            canonical_src_weights=bool(
                native_kw.pop("canonical_src_weights", False)
            ),
            **native_kw,
        )

    wrangler: Any = expansion_wrangler
    assert isinstance(wrangler, (ExpansionWranglerInterface, WranglerProtocol))
    recorder = TimingRecorder() if timing_data is not None else None
    logger.info("start fmm")

    expected_src = None
    if hasattr(traversal, "tree"):
        expected_src = getattr(traversal.tree, "nsources", None)
        if expected_src is None:
            expected_src = getattr(traversal.tree, "ntargets", None)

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

    inverse_potential = getattr(wrangler, "potential_kind", 1) == 2
    if inverse_potential and direct_evaluation:
        raise ValueError(
            "global point summation omits the fractional self and exterior terms; "
            "use the table-based fractional evaluation"
        )
    list1_only = bool(kwargs.get("list1_only", False))
    auto_interpolate_targets = bool(kwargs.pop("auto_interpolate_targets", True))
    if "allow_list1_p2p_fallback" in kwargs:
        raise TypeError(
            "drive_volume_fmm no longer accepts allow_list1_p2p_fallback; "
            "non-finite list1 table results now raise an error"
        )

    validate_fn = getattr(wrangler, "validate_source_fields", None)
    if validate_fn is not None:
        validate_fn(ns, list1_only=list1_only)

    queue = (
        src_func[0].queue
        if _is_cl_array(src_func[0])
        else src_weights[0].queue
        if _is_cl_array(src_weights[0])
        else getattr(wrangler, "queue", None)
    )
    prepare_fn = getattr(wrangler, "prepare_driver_inputs", None)
    if prepare_fn is not None:
        traversal, src_weights, src_func, queue = prepare_fn(
            traversal, src_weights, src_func, queue
        )

    close_lists = (
        [] if list1_only else _get_extent_close_lists(traversal, extent_aware)
    )
    if close_lists and not isinstance(wrangler, ExtentAwareWranglerProtocol):
        raise TypeError(
            f"{type(wrangler).__name__} does not implement eval_direct_p2p "
            "required for extent-aware close-list evaluation"
        )
    tree = getattr(traversal, "tree", None)
    guard_cache = getattr(wrangler, "_coincident_tree_guard_cache", None)
    if guard_cache is None:
        guard_cache = weakref.WeakKeyDictionary()
        wrangler._coincident_tree_guard_cache = guard_cache
    if tree is not None and not getattr(tree, "sources_are_targets", False):
        _maybe_guard_coincident_source_target_tree(tree, queue, cache=guard_cache)

    can_interp_fn = getattr(wrangler, "can_auto_interpolate_targets", None)
    if (
        auto_interpolate_targets
        and can_interp_fn is not None
        and can_interp_fn()
        and not direct_evaluation
        and tree is not None
        and not getattr(tree, "sources_are_targets", False)
    ):
        if close_lists:
            raise ValueError(
                "source-only rebuilding would discard the extent-aware traversal; "
                "supply a table-compatible target layout and "
                "auto_interpolate_targets=False"
            )
        src_trav, src_wrangler = wrangler.build_source_only_context(
            traversal, queue
        )
        src_res = drive_volume_fmm(
            src_trav,
            src_wrangler,
            src_weights,
            src_func,
            direct_evaluation=False,
            timing_data=timing_data,
            reorder_sources=reorder_sources,
            reorder_potentials=False,
            auto_interpolate_targets=False,
            **kwargs,
        )
        interp = [
            interpolate_volume_potential(
                tree.targets,
                src_trav,
                src_wrangler,
                pot_i,
                potential_in_tree_order=True,
                use_mode_to_source_ids=True,
            )
            for pot_i in _as_obj_array(src_res)
        ]
        result = obj_array_1d(interp)
        if reorder_potentials:
            result = wrangler.reorder_potentials(result)
        return wrangler.finalize_potentials(result)

    if inverse_potential and tree is not None and not tree.sources_are_targets:
        raise ValueError(
            "fractional list 1 requires the target density on source nodes; "
            "use a source-node tree or Sumpy's automatic target interpolation"
        )

    if reorder_sources:
        for i in range(ns):
            src_weights[i] = wrangler.reorder_sources(src_weights[i])
            src_func[i] = wrangler.reorder_sources(src_func[i])

    check_finite = bool(kwargs.get("check_finite", False)) or _env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    canonical_src_weights = bool(kwargs.get("canonical_src_weights", False))
    pass_ctx_fn = getattr(wrangler, "fmm_pass_context", None)
    pass_ctx = (
        pass_ctx_fn(
            direct_evaluation=direct_evaluation,
            list1_only=list1_only,
            n_fields=ns,
            check_finite=check_finite,
            canonical_src_weights=canonical_src_weights,
        )
        if pass_ctx_fn is not None
        else nullcontext()
    )

    has_timing_flag = hasattr(wrangler, "_driver_collect_timings")
    prev_collect_timings = (
        getattr(wrangler, "_driver_collect_timings", True)
        if has_timing_flag
        else True
    )
    if has_timing_flag:
        wrangler._driver_collect_timings = timing_data is not None

    try:
        with pass_ctx:
            if not direct_evaluation and not list1_only:
                mpole_exps, fut = wrangler.form_multipoles(
                    traversal.level_start_source_box_nrs,
                    traversal.source_boxes,
                    src_weights,
                )
                if recorder is not None:
                    recorder.add("form_multipoles", fut)
                mpole_exps, fut = wrangler.coarsen_multipoles(
                    traversal.level_start_source_parent_box_nrs,
                    traversal.source_parent_boxes,
                    mpole_exps,
                )
                if recorder is not None:
                    recorder.add("coarsen_multipoles", fut)

            if direct_evaluation:
                if ns > 1:
                    raise NotImplementedError(
                        "direct_evaluation=True with multiple source fields "
                        "is not supported"
                    )
                tree_indep = getattr(wrangler, "tree_indep", None)
                if tree_indep is None or not hasattr(tree_indep, "target_kernels"):
                    raise NotImplementedError(
                        "direct_evaluation=True requires a wrangler with "
                        f"tree_indep.target_kernels (got {type(wrangler).__name__})"
                    )

                try:
                    from sumpy import P2P
                except ImportError as exc:
                    raise ImportError(
                        "direct_evaluation=True requires optional BIE/symbolic "
                        "dependencies ('sumpy'). Install volumential[bie] "
                        "(or volumential[inducer])."
                    ) from exc

                cl, cla = _require_pyopencl()
                from volumential._runtime.device import (
                    _resolve_queue,
                    direct_self_map,
                )

                setup_actx = getattr(tree_indep, "_setup_actx", None)
                if setup_actx is not None:
                    p2p_actx = setup_actx
                    p2p_queue = getattr(setup_actx, "queue", None)
                    if p2p_queue is None:
                        p2p_queue = _resolve_queue(queue, traversal, tree_indep)
                else:
                    p2p_queue = _resolve_queue(queue, traversal, tree_indep)
                    if not isinstance(p2p_queue, cl.CommandQueue):
                        raise TypeError(
                            "direct_evaluation=True requires a "
                            "pyopencl.CommandQueue or tree_indep._setup_actx "
                            f"(got {type(p2p_queue).__name__})"
                        )
                    from sumpy.array_context import PyOpenCLArrayContext

                    p2p_actx = PyOpenCLArrayContext(p2p_queue)

                self_extra = getattr(wrangler, "self_extra_kwargs", None) or {}
                t2s = (
                    direct_self_map(
                        traversal.tree,
                        self_extra,
                        p2p_queue,
                    )
                    if getattr(tree_indep, "exclude_self", False)
                    else None
                )
                if (
                    t2s is not None
                    and isinstance(p2p_queue, cl.CommandQueue)
                    and not isinstance(t2s, cla.Array)
                ):
                    t2s = cla.to_device(p2p_queue, np.ascontiguousarray(t2s))

                p2p = P2P(
                    tree_indep.target_kernels,
                    t2s is not None,
                    value_dtypes=[wrangler.dtype] * len(tree_indep.target_kernels),
                )
                p2p_kwargs: dict[str, Any] = {}
                for attr in ("source_extra_kwargs", "kernel_extra_kwargs"):
                    extra = getattr(wrangler, attr, None)
                    if extra is not None:
                        p2p_kwargs.update(extra)
                if t2s is not None:
                    p2p_kwargs["target_to_source"] = t2s

                p2p_targets = traversal.tree.targets
                p2p_sources = traversal.tree.sources
                p2p_weights = src_weights[0]
                if isinstance(p2p_queue, cl.CommandQueue):
                    if not isinstance(p2p_targets[0], cla.Array):
                        p2p_targets = obj_array_1d(
                            [
                                cla.to_device(
                                    p2p_queue, np.ascontiguousarray(ax)
                                )
                                for ax in p2p_targets
                            ]
                        )
                    if not isinstance(p2p_sources[0], cla.Array):
                        p2p_sources = obj_array_1d(
                            [
                                cla.to_device(
                                    p2p_queue, np.ascontiguousarray(ax)
                                )
                                for ax in p2p_sources
                            ]
                        )
                    if not isinstance(p2p_weights, cla.Array):
                        p2p_weights = cla.to_device(
                            p2p_queue, np.ascontiguousarray(p2p_weights)
                        )

                p2p_out = p2p(
                    p2p_actx,
                    p2p_targets,
                    p2p_sources,
                    (p2p_weights,),
                    **p2p_kwargs,
                )
                wrap_fn = getattr(wrangler, "wrap_direct_p2p_output", None)
                if wrap_fn is not None:
                    potentials = wrap_fn(p2p_out)
                else:
                    potentials = (
                        p2p_out[0]
                        if len(p2p_out) == 1
                        else obj_array_1d(list(p2p_out))
                    )
                result = (
                    wrangler.reorder_potentials(potentials)
                    if reorder_potentials
                    else potentials
                )
                return wrangler.finalize_potentials(result)

            # List 1 near-field direct evaluation
            if kwargs.get("exclude_list1") and not list1_only:
                potentials = wrangler.output_zeros()
            else:
                futs = []
                potentials = None
                for idx_s, field in enumerate(src_func):
                    fpots, fut = wrangler.eval_direct(
                        traversal.target_boxes,
                        traversal.neighbor_source_boxes_starts,
                        traversal.neighbor_source_boxes_lists,
                        field,
                    )
                    if check_finite and _contains_nonfinite(fpots):
                        raise RuntimeError(
                            "table-based list1 evaluation produced non-finite "
                            f"values for field {idx_s}; "
                            "check near-field table data integrity"
                        )
                    if recorder is not None:
                        futs.append(fut)
                    potentials = (
                        fpots
                        if potentials is None
                        else _add_obj_arrays(potentials, fpots)
                    )
                assert potentials is not None
                if recorder is not None:
                    recorder.add("eval_direct", _CombinedTimingFuture(futs))
            # src_func is never read after eval_direct; drop reordered copy promptly.
            src_func = None

            if list1_only:
                result = (
                    wrangler.reorder_potentials(potentials)
                    if reorder_potentials
                    else potentials
                )
                result = wrangler.finalize_potentials(result)
                if timing_data is not None and recorder is not None:
                    timing_data.update(recorder.summarize())
                logger.warning("only list 1 results are returned")
                return result

            # If List 4 and extent close lists are both empty on an FPND wrangler,
            # drop reordered src_weights before M2L to reduce peak device VRAM.
            bigger_lists = getattr(traversal, "from_sep_bigger_lists", None)
            if (
                getattr(wrangler, "_driver_skip_empty_stage_alloc", False)
                and bigger_lists is not None
                and len(bigger_lists) == 0
                and not close_lists
            ):
                src_weights = None

            # Far-field downward pass (Lists 2, 3, 4, L2L, L2P)
            local_exps, fut = wrangler.multipole_to_local(
                traversal.level_start_target_or_target_parent_box_nrs,
                traversal.target_or_target_parent_boxes,
                traversal.from_sep_siblings_starts,
                traversal.from_sep_siblings_lists,
                mpole_exps,
            )
            if recorder is not None:
                recorder.add("multipole_to_local", fut)

            mpole_res, fut = wrangler.eval_multipoles(
                traversal.target_boxes_sep_smaller_by_source_level,
                traversal.from_sep_smaller_by_level,
                mpole_exps,
            )
            del mpole_exps
            if recorder is not None:
                recorder.add("eval_multipoles", fut)
            if not _consume_stage_zero(wrangler):
                potentials = _add_obj_arrays(potentials, mpole_res, inplace=True)
            del mpole_res

            local_res, fut = wrangler.form_locals(
                traversal.level_start_target_or_target_parent_box_nrs,
                traversal.target_or_target_parent_boxes,
                traversal.from_sep_bigger_starts,
                traversal.from_sep_bigger_lists,
                src_weights,
            )
            if recorder is not None:
                recorder.add("form_locals", fut)
            if not _consume_stage_zero(wrangler):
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

            potentials = _apply_extent_close_lists(
                traversal, close_lists, wrangler, src_weights, potentials, recorder
            )
            src_weights = None

            local_exps, fut = wrangler.refine_locals(
                traversal.level_start_target_or_target_parent_box_nrs,
                traversal.target_or_target_parent_boxes,
                local_exps,
            )
            if recorder is not None:
                recorder.add("refine_locals", fut)

            acc_inplace = hasattr(wrangler, "_pde_accumulate_pot") and getattr(
                wrangler, "_pde_driver_pass_active", False
            )
            if acc_inplace:
                wrangler._pde_accumulate_pot = potentials
            try:
                local_res, fut = wrangler.eval_locals(
                    traversal.level_start_target_box_nrs,
                    traversal.target_boxes,
                    local_exps,
                )
            finally:
                if acc_inplace:
                    wrangler._pde_accumulate_pot = None
            del local_exps
            if recorder is not None:
                recorder.add("eval_locals", fut)
            if local_res is not potentials:
                potentials = _add_obj_arrays(potentials, local_res, inplace=True)
            del local_res
    finally:
        if has_timing_flag:
            wrangler._driver_collect_timings = prev_collect_timings

    result = (
        wrangler.reorder_potentials(potentials)
        if reorder_potentials
        else potentials
    )
    if reorder_potentials:
        del potentials
    result = wrangler.finalize_potentials(result)
    if timing_data is not None and recorder is not None:
        timing_data.update(recorder.summarize())
    logger.info("fmm complete")
    return result
