# SPDX-License-Identifier: MIT
"""Single-field top-level native volume FMM driver."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from volumential._runtime.out_of_core import SubtreeStreamConfig
from volumential.fmm.driver._drive import _prepare_source_fields, _run_fmm_stages
from volumential.fmm.driver._protocols import TimingRecorder
from volumential.fmm.native_driver._helpers import (
    NativeTraversalMode,
    _finish_native_stats,
    _infer_native_queues,
    _is_boxtree_style_wrangler,
    _is_cl_array,
    _make_native_pass_ctx,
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
    src_weights: Any, src_func: Any = None, *,
    traversal_mode: NativeTraversalMode = "auto", out_of_core: bool = False,
    ooc_config: SubtreeStreamConfig | None = None,
    max_vram_bytes: int | None = None, m2l_chunk_boxes: int | None = None,
    timing_data: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    reorder_sources: bool = True, reorder_potentials: bool = True,
    list1_only: bool = False, exclude_list1: bool = False,
    check_finite: bool = False, canonical_src_weights: bool = False,
    transform: str = "auto", n_rhs_hint: int = 1,
) -> FMMArray:
    """Execute all 6 FMM stages using ``volumential._runtime.traversal``."""
    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    wrangler: Any = expansion_wrangler
    boxtree_style = _is_boxtree_style_wrangler(wrangler)
    recorder = TimingRecorder()
    logger.info(
        "start native fmm (mode=%s, out_of_core=%s)", traversal_mode, out_of_core
    )
    if src_func is None:
        src_func = src_weights

    inf_q, plan_q, _ = _infer_native_queues(plan_or_tree, wrangler, boxtree_style)
    native_plan = build_native_fmm_plan(
        plan_or_tree, traversal_mode=traversal_mode, queue=plan_q,
        transform=transform, n_rhs_hint=n_rhs_hint, max_vram_bytes=max_vram_bytes,
        out_of_core=out_of_core, ooc_config=ooc_config,
        m2l_chunk_boxes=m2l_chunk_boxes,
    )
    adapter = native_plan.traversal
    src_weights, src_func, ns = _prepare_source_fields(
        adapter.tree, wrangler, src_weights, src_func, list1_only=list1_only
    )
    queue = (
        src_func[0].queue if _is_cl_array(src_func[0])
        else src_weights[0].queue if _is_cl_array(src_weights[0]) else inf_q
    )
    if (pfn := getattr(wrangler, "prepare_driver_inputs", None)) is not None:
        pt, src_weights, src_func, queue = pfn(adapter, src_weights, src_func, queue)
        if isinstance(pt, NativeTraversalAdapter):
            adapter = native_plan.traversal = pt
    actx = _resolve_wrangler_actx(wrangler, queue)
    if reorder_sources:
        for i in range(ns):
            src_weights[i] = wrangler.reorder_sources(src_weights[i])
            src_func[i] = wrangler.reorder_sources(src_func[i])

    eff_cf, pass_ctx = _make_native_pass_ctx(
        wrangler, native_plan, list1_only=list1_only, n_fields=ns,
        check_finite=check_finite, canonical_src_weights=canonical_src_weights,
    )
    peak_csr, ooc_stats = 0, None

    def _track(res: Any, fut: Any, b: int) -> tuple[Any, Any]:
        nonlocal peak_csr
        peak_csr = max(peak_csr, b)
        return res, fut

    def _eval_l1(sf: Any) -> tuple[Any, Any]:
        nonlocal ooc_stats
        pots, fut, b, ooc_stats = _execute_native_list1(
            native_plan, wrangler, sf, actx=actx, queue=queue,
            boxtree_style=boxtree_style, check_finite=eff_cf,
            exclude_list1=exclude_list1, list1_only=list1_only,
        )
        return _track(pots, fut, b)

    with pass_ctx:
        result = _run_fmm_stages(
            adapter, wrangler, src_weights, src_func,
            list1_only=list1_only, reorder_potentials=reorder_potentials,
            recorder=recorder, eval_list1=_eval_l1,
            eval_m2l=lambda mp: _track(
                *_execute_native_m2l(
                    native_plan, wrangler, mp, actx=actx, queue=queue,
                    boxtree_style=boxtree_style,
                )
            ),
            eval_list3=lambda mp: _track(
                *_execute_native_list3(
                    native_plan, wrangler, mp, actx=actx,
                    boxtree_style=boxtree_style,
                )
            ),
            eval_list4=lambda sw: _track(
                *_execute_native_list4(
                    native_plan, wrangler, sw, actx=actx,
                    boxtree_style=boxtree_style,
                )
            ),
            allow_pde_acc_inplace=not native_plan.out_of_core,
            boxtree_style=boxtree_style, actx=actx,
        )

    _finish_native_stats(
        native_plan, peak_csr, ooc_stats, recorder, timing_data, memory_stats,
        wrangler=None if list1_only else wrangler,
    )
    logger.info("native fmm complete")
    return result
