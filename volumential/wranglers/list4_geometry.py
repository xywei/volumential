# SPDX-License-Identifier: MIT
"""Opt-in Laplace List 4 P2L maps for repeated solves on a fixed tree."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from itertools import pairwise
from weakref import WeakKeyDictionary

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from loopty import Rows
from pytools.obj_array import new_1d as obj_array_1d

from volumential.dmk.loopy_kernels import resolve_transform_kind
from volumential.wranglers._list_loopty_kernels import (
    ensure_contiguous_1d,
    list4_geometry_schedule,
)


_LIST4_COMPILED_CACHE: WeakKeyDictionary = WeakKeyDictionary()


@dataclass(frozen=True)
class _LevelPlan:
    """CSR source pairs and their translation matrices for one target level."""

    lev_start: int
    lev_stop: int
    n_lev_boxes: int
    dst_box: cla.Array
    counts: cla.Array
    starts: cla.Array
    matrix_ids: cla.Array
    source_rows: cla.Array
    matrices: cla.Array


def _get_list4_compiled(
    wrangler,
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_size: int,
    *,
    split_k: bool,
):
    """Return a cached compiled Loopty call for :func:`apply_geometry_groups`."""
    eff_wg = int(wg_size) if (transform_kind == "gpu" and split_k) else 1
    key = (id(queue), transform_kind, eff_wg, bool(split_k))

    local_cache = getattr(wrangler, "_list4_loopty_compiled", None)
    if local_cache is None:
        local_cache = {}
        wrangler._list4_loopty_compiled = local_cache
    cached = local_cache.get(key)
    if cached is not None:
        return cached

    ctx = queue.context
    try:
        ctx_cache = _LIST4_COMPILED_CACHE.get(ctx)
        if ctx_cache is None:
            ctx_cache = {}
            _LIST4_COMPILED_CACHE[ctx] = ctx_cache
    except TypeError:
        ctx_cache = None

    if ctx_cache is not None:
        ref = ctx_cache.get(key)
        if ref is not None:
            shared = ref()
            if shared is not None and shared.queue == queue:
                local_cache[key] = shared
                return shared

    sched = list4_geometry_schedule(transform_kind, eff_wg, split_k=split_k)
    compiled = sched.compiled(queue).checking_once(
        "gather", "dst_box", "pairs", "matrix_ids", "source_rows"
    )
    if ctx_cache is not None:
        try:
            ctx_cache[key] = weakref.ref(compiled)
        except TypeError:
            pass
    local_cache[key] = compiled
    return compiled


def _unit_columns(wrangler, level, nodes, center):
    """Evaluate the actual sumpy P2L on one unit source per synthetic target."""
    queue = wrangler.queue

    def upload(x):
        return cla.to_device(queue, np.ascontiguousarray(x))

    n = nodes.shape[1]
    order = wrangler.level_orders[level]
    ncoeff = len(wrangler.tree_indep.local_expansion(order))
    ids = upload(np.arange(n, dtype=np.int32))
    target = center
    cols = wrangler.tree_indep.p2l(order)(
        wrangler._actx,
        target_boxes=ids,
        source_box_starts=upload(np.arange(n + 1, dtype=np.int32)),
        source_box_lists=ids,
        box_source_starts=ids,
        box_source_counts_nonchild=upload(np.ones(n, dtype=np.int32)),
        centers=upload(target),
        sources=obj_array_1d([upload(x) for x in nodes]),
        strengths=obj_array_1d([upload(np.ones(n))]),
        tgt_expansions=cla.empty(queue, (n, ncoeff), np.float64),
        tgt_base_ibox=0,
        rscale=wrangler.level_to_rscale(level),
    )
    return cols.get(queue)


def build_geometry_groups(wrangler, layout, targets, starts, lists, *, level_starts):
    """Compose unit-source P2L columns with interpolation once per geometry."""
    q = wrangler.queue
    centers = wrangler.tree.box_centers.get(q)
    levels = wrangler.tree.box_levels.get(q)
    target_ids = targets.get(q)
    starts_host = starts.get(q)
    sources = lists.get(q)
    offsets = wrangler.local_expansions_level_starts()
    plans = []

    def upload_i32(x):
        return cla.to_device(q, np.ascontiguousarray(x, dtype=np.int32))

    def upload_i64(x):
        return cla.to_device(q, np.ascontiguousarray(x, dtype=np.int64))

    for level, (lo, hi) in enumerate(pairwise(level_starts)):
        source = sources[starts_host[lo] : starts_host[hi]]
        if not source.size:
            continue
        target = np.repeat(target_ids[lo:hi], np.diff(starts_host[lo : hi + 1]))
        valid = layout.box_source_counts_nonchild[source] != 0
        source, target = source[valid], target[valid]
        if not source.size:
            continue

        # Preserve the CSR pair order and identify representative translations.
        keys = np.column_stack(
            (levels[source], (centers[:, target] - centers[:, source]).T)
        )
        _, first, matrix_ids = np.unique(
            keys, axis=0, return_index=True, return_inverse=True
        )
        nfine, ncoarse = layout.matrix.shape
        starts_fine = layout.box_source_starts[source[first]]
        order = wrangler.level_orders[level]
        ncoeff = len(wrangler.tree_indep.local_expansion(order))
        bank = np.empty((len(first), ncoeff, ncoarse), dtype=np.float64)
        # Bound the synthetic P2L output to 8 MiB per batch.
        batch = max(1, (8 * 1024**2) // (8 * ncoeff * nfine))
        for begin in range(0, len(first), batch):
            end = min(begin + batch, len(first))
            fine = starts_fine[begin:end, None] + np.arange(nfine)
            nodes = layout.sources[:, fine.ravel()]
            tgt = np.repeat(centers[:, target[first[begin:end]]], nfine, axis=1)
            coeffs = _unit_columns(wrangler, level, nodes, tgt)
            coeffs = coeffs.reshape(end - begin, nfine, ncoeff)
            bank[begin:end] = coeffs.transpose(0, 2, 1) @ layout.matrix

        # Consecutive equal targets form one output row.
        row_starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
        starts_level = np.r_[row_starts, len(target)]
        counts_level = np.diff(starts_level)
        lev_start = int(offsets[level])
        lev_stop = int(offsets[level + 1])
        n_lev_boxes = (lev_stop - lev_start) // ncoeff
        dst_box = target[row_starts] - wrangler.tree_level_start_box_nrs[level]

        plans.append(
            _LevelPlan(
                lev_start=lev_start,
                lev_stop=lev_stop,
                n_lev_boxes=n_lev_boxes,
                dst_box=upload_i32(dst_box),
                counts=upload_i64(counts_level),
                starts=upload_i32(starts_level),
                matrix_ids=upload_i32(matrix_ids),
                source_rows=upload_i32(np.searchsorted(layout.source_boxes, source)),
                matrices=cla.to_device(q, np.ascontiguousarray(bank, dtype=np.float64)),
            )
        )
    return upload_i32(layout.gather), plans


def apply_geometry_groups(wrangler, groups, strengths):
    """Accumulate all source pairs with a single launch per nonempty level."""
    queue = wrangler.queue
    result = wrangler.local_expansion_zeros(wrangler._actx)
    weights = strengths.with_queue(queue)
    if weights.dtype.kind == "c":
        raise ValueError("a real Laplace geometry plan needs real strengths")
    weights = ensure_contiguous_1d(queue, weights)
    if weights.dtype != np.float64:
        weights = weights.astype(np.float64)

    gather, plans = groups
    transform_kind, wg_size = resolve_transform_kind(queue, "auto")

    for plan in plans:
        _, ncoeff, _ = plan.matrices.shape
        out_level = result[plan.lev_start : plan.lev_stop].reshape(
            plan.n_lev_boxes, ncoeff
        )
        arrays = (
            result,
            weights,
            gather,
            plan.dst_box,
            plan.counts,
            plan.starts,
            plan.matrix_ids,
            plan.source_rows,
            plan.matrices,
        )
        wait_for = [e for a in arrays for e in a.events]

        def _launch(kind: str):
            split_k = kind == "gpu" and ncoeff > wg_size
            compiled = _get_list4_compiled(
                wrangler, queue, kind, wg_size, split_k=split_k
            )
            compiled(
                wait_for=wait_for or None,
                out=out_level,
                weights=weights,
                gather=gather,
                dst_box=plan.dst_box,
                pairs=plan.counts,
                matrix_ids=Rows(plan.matrix_ids, offsets=plan.starts),
                source_rows=Rows(plan.source_rows, offsets=plan.starts),
                matrices=plan.matrices,
            )
            return compiled.last_event

        try:
            evt = _launch(transform_kind)
        except cl.LogicError as exc:
            if (
                transform_kind == "gpu"
                and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
            ):
                evt = _launch("cpu")
            else:
                raise

        if evt is not None:
            result.add_event(evt)
    return result
