# SPDX-License-Identifier: MIT
"""High-level cached List-1 out-of-core streaming volume evaluator."""

from __future__ import annotations

import inspect
import math
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential._runtime._weak_cache import (
    queue_identity_token,
    weak_object_token,
)
from volumential._runtime.out_of_core._allocator import StreamRunStats
from volumential._runtime.out_of_core._config import SubtreeStreamConfig
from volumential._runtime.out_of_core._driver import OutOfCoreSubtreeDriver
from volumential._runtime.out_of_core._planner import (
    SubtreeChunkPlan,
    SubtreeChunkSpec,
    plan_subtree_stream,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    TraversalPlan,
)


@dataclass(frozen=True)
class List1ChunkContext:
    """Chunk-local List-1 pairs indexed into ``src_dev`` and ``halo_src_dev``.

    Every target leaf ``local_t`` lies in ``[0, n_owned)``. Every source leaf
    ``local_s`` lies in ``[0, n_owned + n_halo)``, where ``local_s < n_owned``
    indexes ``src_dev[local_s]`` and ``local_s >= n_owned`` indexes
    ``halo_src_dev[local_s - n_owned]``.
    """

    chunk_spec: SubtreeChunkSpec
    geometry: NativeTreeGeometry
    pair_target_boxes: np.ndarray
    pair_source_boxes: np.ndarray
    pair_local_targets: np.ndarray
    pair_local_sources: np.ndarray
    n_owned: int
    n_halo: int


def _build_chunk_list1_contexts(
    plan: SubtreeChunkPlan,
    *,
    list1_pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[List1ChunkContext]:
    """Extract exact disjoint per-chunk List-1 pair contexts."""
    assert plan.traversal_plan is not None
    active_plan = plan.traversal_plan
    geom = active_plan.geometry
    if list1_pairs is not None:
        all_t, all_s = list1_pairs
    else:
        all_t, all_s = active_plan.query_list1_pairs(queue=None)
    chunk_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    for ch in plan.chunks:
        chunk_of_box[ch.owned_boxes] = ch.chunk_index

    offsets = np.zeros(plan.n_chunks + 1, dtype=np.intp)
    if all_t.size > 0:
        pair_chunks = chunk_of_box[all_t]
        order = np.argsort(pair_chunks, kind="stable")
        sorted_t, sorted_s = all_t[order], all_s[order]
        np.cumsum(np.bincount(pair_chunks, minlength=plan.n_chunks), out=offsets[1:])
    else:
        sorted_t = sorted_s = np.empty(0, dtype=np.int32)

    local_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    contexts: list[List1ChunkContext] = []
    for ch in plan.chunks:
        cid, owned, halo, n_owned, n_halo = (
            ch.chunk_index, ch.owned_boxes, ch.halo_boxes, ch.n_owned, ch.n_halo
        )
        p0, p1 = int(offsets[cid]), int(offsets[cid + 1])
        t_boxes = np.ascontiguousarray(sorted_t[p0:p1], dtype=np.int32)
        s_boxes = np.ascontiguousarray(sorted_s[p0:p1], dtype=np.int32)

        local_of_box[owned] = np.arange(n_owned, dtype=np.int32)
        if n_halo > 0:
            local_of_box[halo] = np.arange(n_owned, n_owned + n_halo, dtype=np.int32)

        local_t = np.ascontiguousarray(local_of_box[t_boxes], dtype=np.int32)
        local_s = np.ascontiguousarray(local_of_box[s_boxes], dtype=np.int32)
        if t_boxes.size > 0 and (
            np.any(local_t < 0) or np.any(local_t >= n_owned) or np.any(local_s < 0)
        ):
            raise RuntimeError(
                f"chunk {cid}: List-1 pair references box outside owned union halo"
            )

        local_of_box[owned] = -1
        if n_halo > 0:
            local_of_box[halo] = -1

        contexts.append(
            List1ChunkContext(
                chunk_spec=ch, geometry=geom, pair_target_boxes=t_boxes,
                pair_source_boxes=s_boxes, pair_local_targets=local_t,
                pair_local_sources=local_s, n_owned=n_owned, n_halo=n_halo,
            )
        )
    return contexts


def _count_positional_params(fn: Callable[..., Any]) -> int | None:
    """Return positional parameter count of ``fn``, or ``None`` if variadic."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    count = 0
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            return None
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


@dataclass
class _CachedList1Bundle:
    """Cached plan, List-1 chunk contexts, and ring driver for a geometry."""

    plan: SubtreeChunkPlan
    list1_contexts: tuple[List1ChunkContext, ...]
    driver: OutOfCoreSubtreeDriver
    tplan_ref: weakref.ReferenceType[TraversalPlan] | None
    queue_is_context: bool


_STREAM_CACHE_LOCK = threading.RLock()
_MAX_PER_GEOM_STREAM_CACHE = 4
_MAX_GLOBAL_STREAM_CACHE = 16
# Global LRU indexes hold ONLY weakrefs to geometries/plans so dropping a user
# geometry or plan immediately frees cached plans, contexts, and device rings
# (100% immune to id() ABA reuse and zero reference retention at module scope).
_GLOBAL_STREAM_LRU: OrderedDict[
    tuple[int, tuple[Any, ...]],
    tuple[weakref.ReferenceType[NativeTreeGeometry], tuple[Any, ...]],
] = OrderedDict()
_GLOBAL_PLAN_LRU: OrderedDict[
    tuple[int, tuple[Any, ...]],
    tuple[weakref.ReferenceType[SubtreeChunkPlan], tuple[Any, ...]],
] = OrderedDict()


def _get_geom_cache(
    geom: NativeTreeGeometry, *, create: bool = False
) -> OrderedDict[tuple[Any, ...], _CachedList1Bundle] | None:
    """Return the per-geometry bounded streaming cache stored on *geom*."""
    cache = getattr(geom, "_ooc_stream_cache", None)
    if cache is None and create:
        cache = OrderedDict()
        geom._ooc_stream_cache = cache  # type: ignore[attr-defined]
    return cache


def _queue_cache_token(queue: Any | None) -> tuple[bool, int]:
    """Return a hashable collision-free token identifying an OpenCL queue/context
    or ``None``.
    """
    if queue is None:
        return (False, 0)
    is_ctx = hasattr(queue, "devices") and not hasattr(queue, "device")
    return (is_ctx, queue_identity_token(queue))


def _evict_global_plan_entry(
    _dead_ref: Any, global_key: tuple[int, tuple[Any, ...]]
) -> None:
    """Remove a dead plan's entry from ``_GLOBAL_PLAN_LRU`` on GC."""
    with _STREAM_CACHE_LOCK:
        cur = _GLOBAL_PLAN_LRU.get(global_key)
        if cur is not None and cur[0] is _dead_ref:
            _GLOBAL_PLAN_LRU.pop(global_key, None)


def _evict_global_stream_entry(
    _dead_ref: Any, global_key: tuple[int, tuple[Any, ...]]
) -> None:
    """Remove a dead geometry's entry from ``_GLOBAL_STREAM_LRU`` on GC."""
    with _STREAM_CACHE_LOCK:
        cur = _GLOBAL_STREAM_LRU.get(global_key)
        if cur is not None and cur[0] is _dead_ref:
            _GLOBAL_STREAM_LRU.pop(global_key, None)


def _evict_bundle_on_tplan_gc(
    _dead_ref: Any,
    geom_ref: weakref.ReferenceType[NativeTreeGeometry],
    subkey: tuple[Any, ...],
    global_key: tuple[int, tuple[Any, ...]],
) -> None:
    """Close and evict a cached stream bundle when its ``TraversalPlan`` dies."""
    evicted: _CachedList1Bundle | None = None
    with _STREAM_CACHE_LOCK:
        geom = geom_ref()
        if geom is not None:
            per_geom = _get_geom_cache(geom, create=False)
            if per_geom is not None:
                cand = per_geom.get(subkey)
                if cand is not None and cand.tplan_ref is _dead_ref:
                    evicted = per_geom.pop(subkey, None)
                    _GLOBAL_STREAM_LRU.pop(global_key, None)
    if evicted is not None:
        evicted.driver.close()


def _driver_matches_queue(
    driver: OutOfCoreSubtreeDriver, queue: Any | None, *, queue_is_context: bool
) -> bool:
    """Verify *driver* is bound to the exact live *queue* object (ABA-safe)."""
    if queue is None:
        return driver.compute_queue is None
    if queue_is_context:
        return driver._context is queue
    return driver.compute_queue is queue


def clear_stream_cache() -> None:
    """Close and evict all internally cached out-of-core streaming drivers."""
    with _STREAM_CACHE_LOCK:
        for gref, subkey in list(_GLOBAL_STREAM_LRU.values()):
            geom = gref()
            if geom is not None:
                per_geom = _get_geom_cache(geom, create=False)
                if per_geom is not None:
                    bundle = per_geom.pop(subkey, None)
                    if bundle is not None:
                        bundle.driver.close()
        _GLOBAL_STREAM_LRU.clear()

        for pref, subkey in list(_GLOBAL_PLAN_LRU.values()):
            plan = pref()
            if plan is not None:
                per_plan = plan._runtime_cache.get("drivers")
                if isinstance(per_plan, OrderedDict):
                    drv = per_plan.pop(subkey, None)
                    if drv is not None:
                        drv.close()
                plan._runtime_cache.pop("list1_contexts", None)
        _GLOBAL_PLAN_LRU.clear()


def _get_or_build_plan_list1_contexts(
    plan: SubtreeChunkPlan, *, use_cache: bool
) -> tuple[List1ChunkContext, ...]:
    """Return cached or freshly extracted per-chunk List-1 contexts for *plan*."""
    if not use_cache:
        return tuple(_build_chunk_list1_contexts(plan))
    with _STREAM_CACHE_LOCK:
        cached = plan._runtime_cache.get("list1_contexts")
        if cached is not None:
            return cached
    built = tuple(_build_chunk_list1_contexts(plan))
    with _STREAM_CACHE_LOCK:
        plan._runtime_cache["list1_contexts"] = built
    return built


def _get_or_build_plan_driver(
    plan: SubtreeChunkPlan,
    *,
    queue: Any | None,
    profile: bool,
    prefer_loopty_ooc: bool,
    pinned_staging: bool | None,
    use_cache: bool,
) -> OutOfCoreSubtreeDriver:
    """Return a cached or newly constructed ``OutOfCoreSubtreeDriver`` for *plan*."""
    if not use_cache:
        return OutOfCoreSubtreeDriver(
            plan,
            queue=queue,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
        )
    q_is_ctx, q_tok = _queue_cache_token(queue)
    subkey = (
        q_is_ctx,
        q_tok,
        bool(profile),
        bool(prefer_loopty_ooc),
        pinned_staging,
    )
    plan_tok = weak_object_token(plan)
    global_key = (plan_tok, subkey)
    with _STREAM_CACHE_LOCK:
        per_plan = plan._runtime_cache.get("drivers")
        if isinstance(per_plan, OrderedDict) and subkey in per_plan:
            drv = per_plan[subkey]
            if not drv.is_closed and _driver_matches_queue(
                drv, queue, queue_is_context=q_is_ctx
            ):
                per_plan.move_to_end(subkey)
                if global_key in _GLOBAL_PLAN_LRU:
                    _GLOBAL_PLAN_LRU.move_to_end(global_key)
                return drv
            per_plan.pop(subkey).close()
            _GLOBAL_PLAN_LRU.pop(global_key, None)

    drv = OutOfCoreSubtreeDriver(
        plan,
        queue=queue,
        profile=profile,
        prefer_loopty_ooc=prefer_loopty_ooc,
        pinned_staging=pinned_staging,
    )
    with _STREAM_CACHE_LOCK:
        per_plan = plan._runtime_cache.get("drivers")
        if not isinstance(per_plan, OrderedDict):
            per_plan = OrderedDict()
            plan._runtime_cache["drivers"] = per_plan
        per_plan[subkey] = drv
        per_plan.move_to_end(subkey)
        _GLOBAL_PLAN_LRU[global_key] = (
            weakref.ref(
                plan,
                lambda r, gk=global_key: _evict_global_plan_entry(r, gk),
            ),
            subkey,
        )
        _GLOBAL_PLAN_LRU.move_to_end(global_key)

        while len(per_plan) > _MAX_PER_GEOM_STREAM_CACHE:
            ev_subkey, evicted = per_plan.popitem(last=False)
            evicted.close()
            _GLOBAL_PLAN_LRU.pop((plan_tok, ev_subkey), None)

        while len(_GLOBAL_PLAN_LRU) > _MAX_GLOBAL_STREAM_CACHE:
            _, (ev_pref, ev_subkey) = _GLOBAL_PLAN_LRU.popitem(last=False)
            ev_plan = ev_pref()
            if ev_plan is not None:
                ev_map = ev_plan._runtime_cache.get("drivers")
                if isinstance(ev_map, OrderedDict) and ev_subkey in ev_map:
                    ev_map.pop(ev_subkey).close()
    return drv


def _get_or_build_list1_bundle(
    geom: NativeTreeGeometry,
    *,
    config: SubtreeStreamConfig,
    dofs_per_box: int,
    operator_bytes: int,
    traversal_plan: TraversalPlan | None,
    queue: Any | None,
    target_chunks: int | None,
    profile: bool,
    prefer_loopty_ooc: bool,
    pinned_staging: bool | None,
) -> _CachedList1Bundle:
    """Return a cached or newly built ``(plan, contexts, driver)`` bundle."""
    q_is_ctx, q_tok = _queue_cache_token(queue)
    tplan_tok = (
        weak_object_token(traversal_plan) if traversal_plan is not None else 0
    )
    subkey = (
        config,
        int(dofs_per_box),
        int(operator_bytes),
        target_chunks,
        tplan_tok,
        q_is_ctx,
        q_tok,
        bool(profile),
        bool(prefer_loopty_ooc),
        pinned_staging,
    )
    geom_tok = weak_object_token(geom)
    global_key = (geom_tok, subkey)

    with _STREAM_CACHE_LOCK:
        per_geom = _get_geom_cache(geom, create=False)
        if per_geom is not None and subkey in per_geom:
            bundle = per_geom[subkey]
            tplan_ok = (
                traversal_plan is None
                if bundle.tplan_ref is None
                else (bundle.tplan_ref() is traversal_plan)
            )
            queue_ok = _driver_matches_queue(
                bundle.driver, queue, queue_is_context=bundle.queue_is_context
            )
            if not bundle.driver.is_closed and tplan_ok and queue_ok:
                per_geom.move_to_end(subkey)
                if global_key in _GLOBAL_STREAM_LRU:
                    _GLOBAL_STREAM_LRU.move_to_end(global_key)
                return bundle
            per_geom.pop(subkey).driver.close()
            _GLOBAL_STREAM_LRU.pop(global_key, None)

    plan = plan_subtree_stream(
        geom,
        config=config,
        dofs_per_box=dofs_per_box,
        operator_bytes=operator_bytes,
        halo_scope="list1",
        traversal_plan=traversal_plan,
        queue=queue,
        target_chunks=target_chunks,
    )
    contexts = tuple(_build_chunk_list1_contexts(plan))
    driver = OutOfCoreSubtreeDriver(
        plan,
        queue=queue,
        profile=profile,
        prefer_loopty_ooc=prefer_loopty_ooc,
        pinned_staging=pinned_staging,
    )
    geom_wref = weakref.ref(
        geom, lambda r, gk=global_key: _evict_global_stream_entry(r, gk)
    )
    tplan_wref = (
        weakref.ref(
            traversal_plan,
            lambda r, gr=geom_wref, sk=subkey, gk=global_key: (
                _evict_bundle_on_tplan_gc(r, gr, sk, gk)
            ),
        )
        if traversal_plan is not None
        else None
    )
    bundle = _CachedList1Bundle(
        plan=plan,
        list1_contexts=contexts,
        driver=driver,
        tplan_ref=tplan_wref,
        queue_is_context=q_is_ctx,
    )

    with _STREAM_CACHE_LOCK:
        per_geom = _get_geom_cache(geom, create=True)
        assert per_geom is not None
        per_geom[subkey] = bundle
        per_geom.move_to_end(subkey)
        _GLOBAL_STREAM_LRU[global_key] = (geom_wref, subkey)
        _GLOBAL_STREAM_LRU.move_to_end(global_key)

        while len(per_geom) > _MAX_PER_GEOM_STREAM_CACHE:
            ev_subkey, ev_bundle = per_geom.popitem(last=False)
            ev_bundle.driver.close()
            _GLOBAL_STREAM_LRU.pop((geom_tok, ev_subkey), None)

        while len(_GLOBAL_STREAM_LRU) > _MAX_GLOBAL_STREAM_CACHE:
            _, (ev_gref, ev_subkey) = _GLOBAL_STREAM_LRU.popitem(last=False)
            ev_geom = ev_gref()
            if ev_geom is not None:
                ev_map = _get_geom_cache(ev_geom, create=False)
                if ev_map is not None and ev_subkey in ev_map:
                    ev_map.pop(ev_subkey).driver.close()

    return bundle


def stream_list1_out_of_core(
    geom: NativeTreeGeometry,
    src_values: np.ndarray,
    interaction_fn: Callable[..., Any],
    *,
    config: SubtreeStreamConfig,
    queue: Any | None = None,
    out_values: np.ndarray | None = None,
    operator_bytes: int = 0,
    traversal_plan: TraversalPlan | None = None,
    plan: SubtreeChunkPlan | None = None,
    driver: OutOfCoreSubtreeDriver | None = None,
    list1_contexts: Sequence[List1ChunkContext] | None = None,
    target_chunks: int | None = None,
    zero_outputs: bool | None = None,
    pinned_staging: bool | None = None,
    use_cache: bool = True,
    profile: bool = False,
    prefer_loopty_ooc: bool = False,
) -> tuple[np.ndarray, SubtreeChunkPlan, StreamRunStats]:
    """Evaluate a List-1 near-field volume operator out-of-core via Morton halos.

    Partitions leaf boxes in DFS Morton order into VRAM-bounded chunks,
    extracts exact List-1 surface halos via ``extract_subtree_halos``, and
    streams chunks through ``OutOfCoreSubtreeDriver``.

    Repeated calls with the same ``geom``, ``config``, and ``queue`` automatically
    reuse the pre-built ``SubtreeChunkPlan``, per-chunk ``List1ChunkContext``
    descriptors, and pre-allocated ``OutOfCoreSubtreeDriver`` ring buffers via
    a bounded weakref-keyed cache (immune to ``id()`` ABA reuse). Callers may
    also pass an explicit pre-built ``plan=`` or ``driver=`` directly, or set
    ``use_cache=False`` to bypass caching.

    ``interaction_fn`` may use either of two signatures:

    1. **Device-native chunk evaluator (6 positional arguments)**::

           interaction_fn(list1_ctx, src_dev, halo_src_dev, out_dev, queue, wait_for)

       Writes chunk results into ``out_dev`` in-place and optionally returns
       an OpenCL ``Event`` chained directly into D2H. Pass
       ``zero_outputs=False`` (or set ``interaction_fn.overwrites_output = True``)
       when the kernel completely overwrites ``out_dev`` to skip redundant
       device zero-fills.
    2. **Pairwise host interaction kernel (3 or 4 positional arguments)**::

           interaction_fn(pair_t_boxes, pair_s_boxes, pair_src_values)
           interaction_fn(geom, pair_t_boxes, pair_s_boxes, pair_src_values)

       Returns per-pair contributions of shape ``(n_pairs, *dof_shape)``,
       which are accumulated into ``out_dev`` for each target box.
    """
    if src_values.ndim < 1:
        raise ValueError(
            f"src_values must be at least 1D, got shape {src_values.shape!r}"
        )
    dof_shape = tuple(int(d) for d in src_values.shape[1:])
    dofs_per_box = math.prod(dof_shape) if dof_shape else 1

    owns_transient_driver = False
    if driver is not None:
        if plan is not None and driver.plan is not plan:
            raise ValueError(
                "explicit plan does not match driver.plan in "
                "stream_list1_out_of_core"
            )
        active_plan = driver.plan
        active_driver = driver
        active_contexts: Sequence[List1ChunkContext] = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else _get_or_build_plan_list1_contexts(active_plan, use_cache=use_cache)
        )
    elif plan is not None:
        active_plan = plan
        active_contexts = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else _get_or_build_plan_list1_contexts(active_plan, use_cache=use_cache)
        )
        active_driver = _get_or_build_plan_driver(
            active_plan,
            queue=queue,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
            use_cache=use_cache,
        )
        owns_transient_driver = not use_cache
    elif use_cache:
        bundle = _get_or_build_list1_bundle(
            geom,
            config=config,
            dofs_per_box=dofs_per_box,
            operator_bytes=operator_bytes,
            traversal_plan=traversal_plan,
            queue=queue,
            target_chunks=target_chunks,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
        )
        active_plan = bundle.plan
        active_contexts = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else bundle.list1_contexts
        )
        active_driver = bundle.driver
    else:
        active_plan = plan_subtree_stream(
            geom,
            config=config,
            dofs_per_box=dofs_per_box,
            operator_bytes=operator_bytes,
            halo_scope="list1",
            traversal_plan=traversal_plan,
            queue=queue,
            target_chunks=target_chunks,
        )
        active_contexts = (
            tuple(list1_contexts)
            if list1_contexts is not None
            else tuple(_build_chunk_list1_contexts(active_plan))
        )
        active_driver = OutOfCoreSubtreeDriver(
            active_plan,
            queue=queue,
            profile=profile,
            prefer_loopty_ooc=prefer_loopty_ooc,
            pinned_staging=pinned_staging,
        )
        owns_transient_driver = True

    n_pos = _count_positional_params(interaction_fn)
    is_device_chunk_fn = n_pos is None or n_pos >= 6

    if zero_outputs is None:
        if not is_device_chunk_fn:
            # Pairwise host wrapper always writes a full fresh out_host array.
            resolved_zero_outputs = False
        else:
            resolved_zero_outputs = not bool(
                getattr(interaction_fn, "overwrites_output", False)
            )
    else:
        resolved_zero_outputs = bool(zero_outputs)

    def _eval_chunk(
        chunk_spec: SubtreeChunkSpec,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        q: Any,
        wait_for: Any,
    ) -> Any:
        ctx = active_contexts[chunk_spec.chunk_index]
        if is_device_chunk_fn:
            return interaction_fn(ctx, src_dev, halo_src_dev, out_dev, q, wait_for)

        if q is not None:
            import pyopencl as cl

            if wait_for:
                cl.wait_for_events(list(wait_for))
            src_host = (
                src_dev.get(queue=q) if src_dev.size > 0
                else np.empty(src_dev.shape, dtype=src_dev.dtype)
            )
            halo_host = (
                halo_src_dev.get(queue=q) if halo_src_dev.size > 0
                else np.empty(halo_src_dev.shape, dtype=halo_src_dev.dtype)
            )
        else:
            src_host, halo_host = src_dev, halo_src_dev

        combined = (
            np.concatenate([src_host, halo_host], axis=0)
            if halo_host.shape[0] > 0
            else src_host
        )
        out_host = np.zeros(out_dev.shape, dtype=out_dev.dtype)
        if ctx.pair_target_boxes.size > 0:
            args = (
                ctx.pair_target_boxes,
                ctx.pair_source_boxes,
                combined[ctx.pair_local_sources],
            )
            raw = (
                interaction_fn(geom, *args)
                if n_pos == 4
                else interaction_fn(*args)
            )
            np.add.at(
                out_host,
                ctx.pair_local_targets,
                np.asarray(raw, dtype=out_dev.dtype),
            )

        if q is not None:
            import pyopencl as cl

            if out_host.nbytes == 0:
                return cl.enqueue_marker(q)
            return cl.enqueue_copy(q, out_dev.data, out_host, is_blocking=False)
        np.copyto(out_dev, out_host)
        return None

    try:
        out_arr, stats = active_driver.execute(
            src_values,
            _eval_chunk,
            out_values=out_values,
            zero_outputs=resolved_zero_outputs,
        )
    finally:
        if owns_transient_driver:
            active_driver.close()
    return out_arr, active_plan, stats
