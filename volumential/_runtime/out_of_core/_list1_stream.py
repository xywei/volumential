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

from volumential._runtime._weak_cache import queue_identity_token, weak_object_token
from volumential._runtime.out_of_core._config import SubtreeStreamConfig
from volumential._runtime.out_of_core._planner import (
    OutOfCoreSubtreeDriver,
    StreamRunStats,
    SubtreeChunkPlan,
    SubtreeChunkSpec,
    plan_subtree_stream,
)
from volumential._runtime.traversal import NativeTreeGeometry, TraversalPlan


@dataclass(frozen=True)
class List1ChunkContext:
    """Chunk-local List-1 pairs indexed into ``src_dev`` and ``halo_src_dev``."""

    chunk_spec: SubtreeChunkSpec
    geometry: NativeTreeGeometry
    pair_target_boxes: np.ndarray
    pair_source_boxes: np.ndarray
    pair_local_targets: np.ndarray
    pair_local_sources: np.ndarray
    n_owned: int
    n_halo: int


def _partition_pairs_by_chunk(
    all_t: np.ndarray, all_s: np.ndarray, plan: SubtreeChunkPlan, n_boxes: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition global ``(target, source)`` pairs into per-chunk slices."""
    i32 = np.int32
    if not all_t.size:
        e = np.empty(0, dtype=i32)
        return [(e, e) for _ in range(plan.n_chunks)]
    cob = np.full(n_boxes, -1, dtype=i32)
    for ch in plan.chunks:
        cob[ch.owned_boxes] = ch.chunk_index
    pc = cob[all_t]
    od = np.argsort(pc, kind="stable")
    st, ss = all_t[od], all_s[od]
    offs = np.zeros(plan.n_chunks + 1, dtype=np.intp)
    np.cumsum(np.bincount(pc, minlength=plan.n_chunks), out=offs[1:])
    return [
        (np.ascontiguousarray(st[int(offs[c]) : int(offs[c + 1])], i32),
         np.ascontiguousarray(ss[int(offs[c]) : int(offs[c + 1])], i32))
        for c in range(plan.n_chunks)
    ]


def _build_chunk_list1_contexts(
    plan: SubtreeChunkPlan,
    *, list1_pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[List1ChunkContext]:
    """Extract exact disjoint per-chunk List-1 pair contexts."""
    assert plan.traversal_plan is not None
    tp, geom, i32 = plan.traversal_plan, plan.traversal_plan.geometry, np.int32
    all_t, all_s = list1_pairs or tp.query_list1_pairs(queue=None)
    chunk_pairs = _partition_pairs_by_chunk(all_t, all_s, plan, geom.n_boxes)
    lob, ctxs = np.full(geom.n_boxes, -1, dtype=i32), []
    for ch, (tb, sb) in zip(plan.chunks, chunk_pairs, strict=True):
        cid, own, hal = ch.chunk_index, ch.owned_boxes, ch.halo_boxes
        no, nh = ch.n_owned, ch.n_halo
        lob[own] = np.arange(no, dtype=i32)
        if nh:
            lob[hal] = np.arange(no, no + nh, dtype=i32)
        lt, ls = np.ascontiguousarray(lob[tb], i32), np.ascontiguousarray(
            lob[sb], i32
        )
        if tb.size and (np.any(lt < 0) or np.any(lt >= no) or np.any(ls < 0)):
            raise RuntimeError(f"chunk {cid}: List-1 pair outside owned union halo")
        lob[own] = -1
        if nh:
            lob[hal] = -1
        ctxs.append(List1ChunkContext(ch, geom, tb, sb, lt, ls, no, nh))
    return ctxs


def _count_pos_params(fn: Callable[..., Any]) -> int | None:
    try:
        ps = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return None
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in ps):
        return None
    ok = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return sum(p.kind in ok for p in ps)


@dataclass
class _CachedList1Bundle:
    """Cached plan, List-1 chunk contexts, and ring driver for a geometry."""

    plan: SubtreeChunkPlan
    list1_contexts: tuple[List1ChunkContext, ...]
    driver: OutOfCoreSubtreeDriver
    tplan_ref: weakref.ReferenceType[TraversalPlan] | None
    queue_is_context: bool


_STREAM_CACHE_LOCK = threading.RLock()
_MAX_PER_GEOM_STREAM_CACHE, _MAX_GLOBAL_STREAM_CACHE = 4, 16
_GLOBAL_STREAM_LRU: OrderedDict[Any, Any] = OrderedDict()
_GLOBAL_PLAN_LRU: OrderedDict[Any, Any] = OrderedDict()


def _bucket(
    owner: Any, is_plan: bool, create: bool = False
) -> OrderedDict[tuple[Any, ...], Any] | None:
    if is_plan:
        c = owner._runtime_cache.get("drivers")
        if isinstance(c, OrderedDict):
            return c
        if create:
            owner._runtime_cache["drivers"] = (c := OrderedDict())
            return c
        return None
    if (c := getattr(owner, "_ooc_stream_cache", None)) is None and create:
        owner._ooc_stream_cache = (c := OrderedDict())
    return c


def _driver_ok(drv: OutOfCoreSubtreeDriver, queue: Any | None, is_ctx: bool) -> bool:
    if drv.is_closed:
        return False
    return (
        drv.compute_queue is None if queue is None
        else ((drv._context is queue) if is_ctx else (drv.compute_queue is queue))
    )


def _cached_get_or_build(
    owner: Any, is_plan: bool, subkey: tuple[Any, ...], glru: OrderedDict[Any, Any],
    is_valid: Callable[[Any], bool], close_fn: Callable[[Any], None],
    build_fn: Callable[[Any, tuple[int, tuple[Any, ...]]], Any],
) -> Any:
    tok = weak_object_token(owner)
    gkey = (tok, subkey)
    with _STREAM_CACHE_LOCK:
        if (omap := _bucket(owner, is_plan)) is not None and subkey in omap:
            if is_valid(entry := omap[subkey]):
                omap.move_to_end(subkey)
                if gkey in glru:
                    glru.move_to_end(gkey)
                return entry
            close_fn(omap.pop(subkey))
            glru.pop(gkey, None)

    def _on_gc(r: Any) -> None:
        with _STREAM_CACHE_LOCK:
            if (cur := glru.get(gkey)) is not None and cur[0] is r:
                glru.pop(gkey, None)

    owref = weakref.ref(owner, _on_gc)
    entry = build_fn(owref, gkey)
    with _STREAM_CACHE_LOCK:
        omap = _bucket(owner, is_plan, True)
        assert omap is not None
        omap[subkey], glru[gkey] = entry, (owref, subkey)
        omap.move_to_end(subkey)
        glru.move_to_end(gkey)
        while len(omap) > _MAX_PER_GEOM_STREAM_CACHE:
            ev_sk, ev_val = omap.popitem(last=False)
            close_fn(ev_val)
            glru.pop((tok, ev_sk), None)
        while len(glru) > _MAX_GLOBAL_STREAM_CACHE:
            ev_ref, ev_sk = glru.popitem(last=False)[1]
            em = _bucket(o, is_plan) if (o := ev_ref()) is not None else None
            if em is not None and ev_sk in em:
                close_fn(em.pop(ev_sk))
    return entry


def clear_stream_cache() -> None:
    """Close and evict all internally cached out-of-core streaming drivers."""
    with _STREAM_CACHE_LOCK:
        for glru, is_plan, close_fn in (
            (_GLOBAL_STREAM_LRU, False, lambda b: b.driver.close()),
            (_GLOBAL_PLAN_LRU, True, lambda d: d.close()),
        ):
            for ref, sk in list(glru.values()):
                if (owner := ref()) is not None:
                    bkt = _bucket(owner, is_plan)
                    if bkt is not None and (v := bkt.pop(sk, None)) is not None:
                        close_fn(v)
                    if isinstance(owner, SubtreeChunkPlan):
                        owner._runtime_cache.pop("list1_contexts", None)
            glru.clear()


def stream_list1_out_of_core(
    geom: NativeTreeGeometry, src_values: np.ndarray,
    interaction_fn: Callable[..., Any], *, config: SubtreeStreamConfig,
    queue: Any | None = None, out_values: np.ndarray | None = None,
    operator_bytes: int = 0, traversal_plan: TraversalPlan | None = None,
    plan: SubtreeChunkPlan | None = None,
    driver: OutOfCoreSubtreeDriver | None = None,
    list1_contexts: Sequence[List1ChunkContext] | None = None,
    target_chunks: int | None = None, zero_outputs: bool | None = None,
    pinned_staging: bool | None = None, use_cache: bool = True,
    profile: bool = False, prefer_loopty_ooc: bool = False,
) -> tuple[np.ndarray, SubtreeChunkPlan, StreamRunStats]:
    """Evaluate a List-1 near-field volume operator out-of-core via Morton halos."""
    if src_values.ndim < 1:
        raise ValueError(f"src_values must be >= 1D, got {src_values.shape!r}")
    dofs_pb = math.prod(int(d) for d in src_values.shape[1:]) or 1
    drv_kw: dict[str, Any] = {
        "queue": queue, "profile": profile,
        "prefer_loopty_ooc": prefer_loopty_ooc, "pinned_staging": pinned_staging,
    }
    q_ctx = (
        queue is not None and hasattr(queue, "devices")
        and not hasattr(queue, "device")
    )
    psk = (
        q_ctx, 0 if queue is None else queue_identity_token(queue),
        bool(profile), bool(prefer_loopty_ooc), pinned_staging,
    )
    owns_drv, ctxs = False, None

    def _mk_plan() -> SubtreeChunkPlan:
        return plan_subtree_stream(
            geom, config=config, dofs_per_box=dofs_pb, operator_bytes=operator_bytes,
            halo_scope="list1", traversal_plan=traversal_plan, queue=queue,
            target_chunks=target_chunks,
        )

    if driver is not None:
        if plan is not None and driver.plan is not plan:
            raise ValueError("explicit plan does not match driver.plan")
        a_plan, a_drv = driver.plan, driver
    elif plan is not None:
        a_plan = plan
        if use_cache:
            a_drv = _cached_get_or_build(
                a_plan, True, psk, _GLOBAL_PLAN_LRU,
                lambda d: _driver_ok(d, queue, q_ctx), lambda d: d.close(),
                lambda _r, _gk: OutOfCoreSubtreeDriver(a_plan, **drv_kw),
            )
        else:
            a_drv, owns_drv = OutOfCoreSubtreeDriver(a_plan, **drv_kw), True
    elif use_cache:
        t_tok = weak_object_token(traversal_plan) if traversal_plan else 0
        sk = (config, int(dofs_pb), int(operator_bytes), target_chunks, t_tok, *psk)

        def _build_b(
            gwref: Any, gk: tuple[int, tuple[Any, ...]]
        ) -> _CachedList1Bundle:
            pl = _mk_plan()

            def _on_tp_gc(dead: Any) -> None:
                ev = None
                with _STREAM_CACHE_LOCK:
                    pg = _bucket(g, False) if (g := gwref()) is not None else None
                    if pg is not None and (c := pg.get(sk)) and c.tplan_ref is dead:
                        ev = pg.pop(sk, None)
                        _GLOBAL_STREAM_LRU.pop(gk, None)
                if ev is not None:
                    ev.driver.close()

            tw = weakref.ref(traversal_plan, _on_tp_gc) if traversal_plan else None
            return _CachedList1Bundle(
                pl, tuple(_build_chunk_list1_contexts(pl)),
                OutOfCoreSubtreeDriver(pl, **drv_kw), tw, q_ctx,
            )

        b = _cached_get_or_build(
            geom, False, sk, _GLOBAL_STREAM_LRU,
            lambda x: _driver_ok(x.driver, queue, x.queue_is_context) and (
                traversal_plan is None if x.tplan_ref is None
                else (x.tplan_ref() is traversal_plan)
            ),
            lambda x: x.driver.close(), _build_b,
        )
        a_plan, a_drv, ctxs = b.plan, b.driver, b.list1_contexts
    else:
        a_plan, owns_drv = _mk_plan(), True
        a_drv = OutOfCoreSubtreeDriver(a_plan, **drv_kw)

    if list1_contexts is not None:
        ctxs = tuple(list1_contexts)
    elif ctxs is None:
        with _STREAM_CACHE_LOCK:
            ctxs = a_plan._runtime_cache.get("list1_contexts") if use_cache else None
        if ctxs is None:
            ctxs = tuple(_build_chunk_list1_contexts(a_plan))
            if use_cache:
                with _STREAM_CACHE_LOCK:
                    a_plan._runtime_cache["list1_contexts"] = ctxs
    n_pos = _count_pos_params(interaction_fn)
    is_dev = n_pos is None or n_pos >= 6
    rz = (
        (is_dev and not bool(getattr(interaction_fn, "overwrites_output", False)))
        if zero_outputs is None else bool(zero_outputs)
    )

    def _eval(
        ch: SubtreeChunkSpec, sd: Any, hd: Any, od: Any, q: Any, wf: Any
    ) -> Any:
        ctx = ctxs[ch.chunk_index]
        if is_dev:
            return interaction_fn(ctx, sd, hd, od, q, wf)
        if q is not None:
            import pyopencl as cl

            if wf:
                cl.wait_for_events(list(wf))
            sh = sd.get(queue=q) if sd.size else np.empty(sd.shape, sd.dtype)
            hh = hd.get(queue=q) if hd.size else np.empty(hd.shape, hd.dtype)
        else:
            sh, hh = sd, hd
        comb = np.concatenate([sh, hh], 0) if hh.shape[0] else sh
        oh = np.zeros(od.shape, od.dtype)
        if ctx.pair_target_boxes.size:
            args = (
                ctx.pair_target_boxes, ctx.pair_source_boxes,
                comb[ctx.pair_local_sources],
            )
            raw = (
                interaction_fn(geom, *args) if n_pos == 4 else interaction_fn(*args)
            )
            np.add.at(oh, ctx.pair_local_targets, np.asarray(raw, od.dtype))
        if q is not None:
            import pyopencl as cl

            return (
                cl.enqueue_marker(q) if oh.nbytes == 0
                else cl.enqueue_copy(q, od.data, oh, is_blocking=False)
            )
        np.copyto(od, oh)
        return None

    try:
        out_arr, stats = a_drv.execute(
            src_values, _eval, out_values=out_values, zero_outputs=rz
        )
    finally:
        if owns_drv:
            a_drv.close()
    return out_arr, a_plan, stats
