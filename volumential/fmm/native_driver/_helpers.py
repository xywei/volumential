# SPDX-License-Identifier: MIT
"""Low-level array, canonical List-2 class, and wrangler helpers for native FMM."""

from __future__ import annotations

import itertools
import logging
import sys
from collections.abc import Callable
from contextlib import nullcontext
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_host
from volumential._runtime.traversal import NativeTreeGeometry
from volumential.fmm.driver._drive import _invoke_wrangler_stage as _call_stage
from volumential.fmm.driver._helpers import (
    _CombinedTimingFuture,
    _env_flag_enabled,
    _is_cl_array,
    _require_pyopencl,
)
from volumential.fmm.driver._protocols import TimingRecorder


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

logger = logging.getLogger(__name__)
NativeTraversalMode = Literal[
    "auto", "implicit_morton", "dual_tree", "explicit_csr"
]
FMMTraversalMode = Literal[
    "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
]
VALID_NATIVE_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"auto", "implicit_morton", "dual_tree", "explicit_csr"}
)
VALID_FMM_TRAVERSAL_MODES = VALID_NATIVE_TRAVERSAL_MODES | {"boxtree"}

def validate_traversal_mode(mode: str, *, allow_boxtree: bool = True) -> str:
    """Validate *mode* against allowed FMM traversal mode names."""
    valid = (
        VALID_FMM_TRAVERSAL_MODES if allow_boxtree else VALID_NATIVE_TRAVERSAL_MODES
    )
    if not isinstance(mode, str) or mode not in valid:
        raise ValueError(
            f"unknown traversal_mode={mode!r}; expected one of {sorted(valid)}"
        )
    return mode

def _to_host_np(arr: Any, queue: cl.CommandQueue | None = None) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if queue is not None and _is_cl_array(arr):
        return np.asarray(to_host(queue, arr))
    if hasattr(arr, "get"):
        return np.asarray(arr.get(queue) if queue is not None else arr.get())
    return np.asarray(arr)

def _tree_to_host(tree: Any, queue: cl.CommandQueue) -> Any:
    from dataclasses import fields as dc_fields, is_dataclass, replace

    def _c(v: Any) -> Any:
        if _is_cl_array(v):
            return v.get(queue=queue)
        if isinstance(v, np.ndarray) and v.dtype == object:
            return obj_array_1d([_c(x) for x in v.flat])
        if isinstance(v, tuple):
            return tuple(_c(x) for x in v)
        return [_c(x) for x in v] if isinstance(v, list) else v

    if is_dataclass(tree) and not isinstance(tree, type):
        return replace(
            tree, **{f.name: _c(getattr(tree, f.name)) for f in dc_fields(tree)}
        )
    return tree.get(queue) if callable(getattr(tree, "get", None)) else tree

def _to_dev_if_queue(
    arr: np.ndarray, queue: cl.CommandQueue | None
) -> np.ndarray | pyopencl.array.Array:
    host = np.ascontiguousarray(arr)
    return host if queue is None else _require_pyopencl()[1].to_device(queue, host)

def _array_nbytes(arr: Any) -> int:
    if arr is None:
        return 0
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return sum(_array_nbytes(x) for x in arr.flat)
    if isinstance((nb := getattr(arr, "nbytes", None)), (int, np.integer)):
        return int(nb)
    sz, dt = getattr(arr, "size", None), getattr(arr, "dtype", None)
    return int(sz) * int(np.dtype(dt).itemsize) if (sz is not None and dt) else 0

@lru_cache(maxsize=2)
def _canonical_list2_offsets(dim: int) -> tuple[np.ndarray, np.ndarray]:
    if dim not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    offs = [
        p for p in itertools.product(range(-3, 4), repeat=dim)
        if max(abs(c) for c in p) >= 2
    ]
    lut = np.full(7**dim, -1, dtype=np.int32)
    for cid, pt in enumerate(offs):
        idx = 0
        for c in pt:
            idx = idx * 7 + (c + 3)
        lut[idx] = cid
    return np.asarray(offs, dtype=np.int32), lut

def _encode_list2_edge_classes(
    box_coords: np.ndarray, tboxes: np.ndarray, sboxes: np.ndarray,
    dim: int, level_class_offset: int,
) -> np.ndarray:
    if tboxes.size == 0:
        return np.empty(0, dtype=np.int32)
    _, lut = _canonical_list2_offsets(dim)
    diff = box_coords[tboxes] - box_coords[sboxes]
    packed = diff[:, 0] + 3
    for ax in range(1, dim):
        packed = packed * 7 + (diff[:, ax] + 3)
    if np.any((lids := lut[packed]) < 0):
        raise ValueError("non-List-2 offset while encoding translation classes")
    return np.ascontiguousarray(lids + np.int32(level_class_offset), np.int32)

def _group_boxes_by_level(
    box_ids: np.ndarray, box_levels: np.ndarray, nlevels: int
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.ascontiguousarray(box_ids, dtype=np.int32)
    if ids.size == 0:
        return np.empty(0, dtype=np.int32), np.zeros(nlevels + 1, dtype=np.int32)
    levs = box_levels[ids]
    sids = np.ascontiguousarray(ids[np.argsort(levs, kind="stable")], np.int32)
    starts = np.zeros(nlevels + 1, dtype=np.int32)
    np.cumsum(np.bincount(levs, minlength=nlevels)[:nlevels], out=starts[1:])
    return sids, starts

def _ancestors_mask(
    seed: np.ndarray, geom: NativeTreeGeometry, *, include_seed: bool
) -> np.ndarray:
    geom.ensure_hierarchy()
    assert geom.parent_box_ids is not None
    mask = seed.copy() if include_seed else np.zeros(geom.n_boxes, dtype=bool)
    cur = np.flatnonzero(seed)
    while cur.size > 0:
        ps = np.unique(geom.parent_box_ids[cur[geom.box_levels[cur] > 0]])
        if (np_ := ps[~mask[ps]] if ps.size > 0 else ps).size == 0:
            break
        mask[np_], cur = True, np_
    return mask

def _extract_structural_box_lists(
    tree: Any, geom: NativeTreeGeometry, queue: cl.CommandQueue | None
) -> dict[str, np.ndarray]:
    nb, b_levs = geom.n_boxes, geom.box_levels
    nlev = int(getattr(tree, "nlevels", geom.n_levels))
    _m = lambda a, fb: (  # noqa: E731
        (_to_host_np(r, queue)[:nb] > 0) if (r := getattr(tree, a, None)) is not None
        else fb
    )
    sm = _m("box_source_counts_nonchild", geom.is_leaf_mask == 1)
    rsc = getattr(tree, "box_source_counts_cumul", None)
    spm = (
        (_to_host_np(rsc, queue)[:nb] > 0) & (geom.is_leaf_mask == 0)
        if rsc is not None else _ancestors_mask(sm, geom, include_seed=False)
    )
    sat = bool(getattr(tree, "sources_are_targets", False))
    tm = sm if sat else _m("box_target_counts_nonchild", geom.is_leaf_mask == 1)
    rtc = None if sat else getattr(tree, "box_target_counts_cumul", None)
    totm = (
        (sm | spm) if sat else (_to_host_np(rtc, queue)[:nb] > 0)
        if rtc is not None else _ancestors_mask(tm, geom, include_seed=True)
    )
    _g = lambda m: _group_boxes_by_level(  # noqa: E731
        np.flatnonzero(m).astype(np.int32), b_levs, nlev
    )
    sb, lss = _g(sm)
    spb, lssp = _g(spm)
    tb, lst = (sb, lss) if sat else _g(tm)
    totp, lstotp = _g(totm)
    return {
        "source_boxes": sb, "level_start_source_box_nrs": lss,
        "source_parent_boxes": spb, "level_start_source_parent_box_nrs": lssp,
        "target_boxes": tb, "level_start_target_box_nrs": lst,
        "target_or_target_parent_boxes": totp,
        "level_start_target_or_target_parent_box_nrs": lstotp,
    }

def _is_boxtree_style_wrangler(wrangler: Any) -> bool:
    cls = getattr(
        sys.modules.get("volumential.fmm.driver"), "ExpansionWranglerInterface", None
    )
    return not (cls is not None and isinstance(wrangler, cls)) and hasattr(
        wrangler, "tree_indep"
    )

def _resolve_wrangler_actx(wrangler: Any, queue: cl.CommandQueue | None) -> Any:
    actx = getattr(wrangler, "_actx", None) or getattr(
        getattr(wrangler, "tree_indep", None), "_setup_actx", None
    )
    if actx is not None or queue is None:
        return actx
    from sumpy.array_context import PyOpenCLArrayContext

    return PyOpenCLArrayContext(queue)

def _is_sumpy_preprocessed_m2l(wrangler: Any) -> bool:
    mt = getattr(getattr(wrangler, "tree_indep", None), "m2l_translation", None)
    return bool(
        mt is not None and getattr(mt, "use_preprocessing", False)
        and getattr(wrangler, "supports_translation_classes", False)
    )

def _m2l_work_layout(
    wrangler: Any, n_postproc: int
) -> tuple[int, np.dtype[Any], dict[str, Any], dict[str, Any]]:
    dt = np.dtype(wrangler.preprocessed_mpole_dtype)
    if not getattr(wrangler, "m2l_use_real_fft", False):
        return n_postproc, dt, {}, {}
    return (
        n_postproc // 2 + 1, np.result_type(dt, np.complex64),
        {"m2l_use_real_fft": True}, {"n": n_postproc},
    )

def _infer_native_queues(
    plan_or_tree: Any, wrangler: Any, boxtree_style: bool
) -> tuple[Any, Any, bool]:
    from volumential.fmm.native_driver.plan import (
        NativeFMMPlan,
        NativeTraversalAdapter,
    )

    wq = getattr(wrangler, "queue", None) or getattr(
        getattr(getattr(wrangler, "tree_indep", None), "_setup_actx", None),
        "queue", None,
    )
    aq = (
        plan_or_tree.traversal.queue if isinstance(plan_or_tree, NativeFMMPlan)
        else plan_or_tree.queue if isinstance(plan_or_tree, NativeTraversalAdapter)
        else None
    )
    inf_q = aq if wq is None else wq
    is_fmmlib = getattr(wrangler, "_fmmlib_actx", None) is not None or (
        not boxtree_style
        and isinstance(getattr(wrangler, "traversal", None), NativeTraversalAdapter)
        and wrangler.traversal.queue is None
    )
    return inf_q, (None if is_fmmlib else inf_q), is_fmmlib

def _prepare_native_run(
    plan_or_tree: Any, wrangler: Any, *, traversal_mode: NativeTraversalMode,
    out_of_core: bool, ooc_config: Any, max_vram_bytes: int | None,
    m2l_chunk_boxes: int | None, transform: str, n_rhs_hint: int,
) -> tuple[bool, Any, bool, Any, Any, TimingRecorder]:
    from volumential.fmm.native_driver.plan import build_native_fmm_plan

    validate_traversal_mode(traversal_mode, allow_boxtree=False)
    bt = _is_boxtree_style_wrangler(wrangler)
    inf_q, plan_q, is_fl = _infer_native_queues(plan_or_tree, wrangler, bt)
    plan = build_native_fmm_plan(
        plan_or_tree, traversal_mode=traversal_mode, queue=plan_q,
        transform=transform, n_rhs_hint=n_rhs_hint, max_vram_bytes=max_vram_bytes,
        out_of_core=out_of_core, ooc_config=ooc_config,
        m2l_chunk_boxes=m2l_chunk_boxes,
    )
    return bt, inf_q, is_fl, plan, plan.traversal, TimingRecorder()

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

def _make_native_pass_ctx(
    wrangler: Any, native_plan: Any, *, list1_only: bool, n_fields: int,
    check_finite: bool, canonical_src_weights: bool,
) -> tuple[bool, Any]:
    eff_cf = bool(check_finite) or _env_flag_enabled("VOLUMENTIAL_CHECK_FINITE")
    pctx = getattr(wrangler, "fmm_pass_context", None)
    ctx = (
        pctx(
            direct_evaluation=False, list1_only=bool(list1_only),
            n_fields=n_fields, check_finite=eff_cf or bool(native_plan.out_of_core),
            canonical_src_weights=bool(canonical_src_weights),
        )
        if pctx is not None else nullcontext()
    )
    return eff_cf, ctx

def _active_pde_engine(
    wrangler: Any, adapter: Any, *, boxtree_style: bool
) -> Any | None:
    if boxtree_style or getattr(wrangler, "traversal", None) is not adapter:
        return None
    act, eng = (
        getattr(wrangler, "_pde_conforming_active", None),
        getattr(wrangler, "_pde_conforming_engine", None),
    )
    return eng if (act is not None and eng is not None and act()) else None

def _finish_native_stats(
    native_plan: Any, peak_csr: int, ooc_stats: Any, recorder: Any,
    timing_data: dict[str, Any] | None, memory_stats: dict[str, Any] | None, *,
    wrangler: Any = None,
) -> None:
    from volumential.fmm.native_driver.plan import _populate_memory_stats

    native_plan.last_peak_stage_csr_bytes = peak_csr
    native_plan.last_ooc_stats = ooc_stats
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    if memory_stats is not None:
        _populate_memory_stats(memory_stats, native_plan)
        if wrangler is not None:
            pt = getattr(
                getattr(wrangler, "_pde_conforming_engine", None),
                "precision_trace", None,
            )
            if pt is not None:
                memory_stats["precision"] = pt.summary()
            elif (wr := getattr(wrangler, "precision_report", None)) is not None:
                memory_stats["precision"] = wr.to_dict()


_ = (_is_cl_array, _require_pyopencl, _call_stage)
