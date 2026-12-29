# SPDX-License-Identifier: MIT
"""Upward-pass (P2M, M2M) and List-1 near-field helpers for sumpy FMM."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

import pyopencl as cl
import pyopencl.array
from pytools.obj_array import new_1d as obj_array_1d

from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.tables.list1 import apply_list1_tables, apply_list1_tables_batch


def _current_apply_list1_tables():
    """Resolve ``apply_list1_tables`` through the public package for patching."""
    pkg = sys.modules.get("volumential.fmm.sumpy")
    if pkg is not None:
        fn = getattr(pkg, "apply_list1_tables", None)
        if fn is not None:
            return fn
    return apply_list1_tables


def _current_apply_list1_tables_batch():
    """Resolve ``apply_list1_tables_batch`` through the public package."""
    pkg = sys.modules.get("volumential.fmm.sumpy")
    if pkg is not None:
        fn = getattr(pkg, "apply_list1_tables_batch", None)
        if fn is not None:
            return fn
    return apply_list1_tables_batch


def form_multipoles_sumpy_cached(
    wrangler: Any,
    actx: Any,
    level_start_source_box_nrs: BoxIndexArray,
    source_boxes: BoxIndexArray,
    src_weights: FMMArray,
) -> FMMArray:
    """Run Sumpy P2M with cached host level starts (no per-solve host sync)."""
    mpoles = wrangler.multipole_expansion_zeros(actx)
    level_starts = wrangler._host_level_starts(
        "p2m_level_starts", level_start_source_box_nrs
    )
    kwargs = dict(wrangler.extra_kwargs)
    p2m_strengths = src_weights
    upsampled_payload = wrangler._get_upsampled_source_device_payload(
        source_boxes, wrangler.p2m_quadrature_order
    )
    if upsampled_payload is not None:
        upsampled, gather, matrix, source_kwargs = upsampled_payload
        upsampled_weights = [
            upsampled.upsample_device(actx, weights, gather, matrix)
            for weights in src_weights
        ]
        if isinstance(src_weights, np.ndarray):
            upsampled_weights = obj_array_1d(upsampled_weights)
        p2m_strengths = upsampled_weights
        kwargs.update(source_kwargs)
    else:
        kwargs.update(wrangler.box_source_list_kwargs())
    for lev in range(wrangler.tree.nlevels):
        start = int(level_starts[lev])
        stop = int(level_starts[lev + 1])
        if start == stop:
            continue
        p2m = wrangler.tree_indep.p2m(wrangler.level_orders[lev])
        level_start_ibox, mpoles_view = wrangler.multipole_expansions_view(
            mpoles, lev
        )
        mpoles_res = p2m(
            actx,
            source_boxes=source_boxes[start:stop],
            centers=wrangler.tree.box_centers,
            strengths=p2m_strengths,
            tgt_expansions=mpoles_view,
            tgt_base_ibox=level_start_ibox,
            rscale=wrangler.level_to_rscale(lev),
            **kwargs,
        )
        assert mpoles_res is mpoles_view
    return mpoles


def coarsen_multipoles_cached(
    wrangler: Any,
    actx: Any,
    level_start_source_parent_box_nrs: BoxIndexArray,
    source_parent_boxes: BoxIndexArray,
    mpoles: FMMArray,
) -> FMMArray:
    """Run Sumpy M2M with cached host level starts and per-level slices."""
    cache = wrangler._m2m_level_plan_cache
    if (
        cache is None
        or cache[0] is not level_start_source_parent_box_nrs
        or cache[1] is not source_parent_boxes
    ):
        level_starts = wrangler._host_level_starts(
            "m2m_level_starts", level_start_source_parent_box_nrs
        )
        plan: list[tuple[int, int, Any, Any, float, float]] = []
        for source_level in range(wrangler.tree.nlevels - 1, 2, -1):
            target_level = source_level - 1
            start = int(level_starts[target_level])
            stop = int(level_starts[target_level + 1])
            if start == stop:
                continue
            m2m = wrangler.tree_indep.m2m(
                wrangler.level_orders[source_level],
                wrangler.level_orders[target_level],
            )
            plan.append(
                (
                    source_level,
                    target_level,
                    m2m,
                    source_parent_boxes[start:stop],
                    wrangler.level_to_rscale(source_level),
                    wrangler.level_to_rscale(target_level),
                )
            )
        cache = (
            level_start_source_parent_box_nrs,
            source_parent_boxes,
            plan,
        )
        wrangler._m2m_level_plan_cache = cache

    box_child_ids = wrangler.tree.box_child_ids
    box_centers = wrangler.tree.box_centers
    kernel_extra = wrangler.kernel_extra_kwargs
    for (
        source_level,
        target_level,
        m2m,
        tgt_boxes_slice,
        src_rscale,
        tgt_rscale,
    ) in cache[2]:
        source_level_start_ibox, source_mpoles_view = (
            wrangler.multipole_expansions_view(mpoles, source_level)
        )
        target_level_start_ibox, target_mpoles_view = (
            wrangler.multipole_expansions_view(mpoles, target_level)
        )
        mpoles_res = m2m(
            actx,
            src_expansions=source_mpoles_view,
            src_base_ibox=source_level_start_ibox,
            tgt_expansions=target_mpoles_view,
            tgt_base_ibox=target_level_start_ibox,
            target_boxes=tgt_boxes_slice,
            box_child_ids=box_child_ids,
            centers=box_centers,
            src_rscale=src_rscale,
            tgt_rscale=tgt_rscale,
            **kernel_extra,
        )
        assert mpoles_res is target_mpoles_view
    return mpoles


def eval_direct_single_out_kernel(
    wrangler: Any,
    out_pot: FMMArray,
    out_kernel: Any,
    target_boxes: BoxIndexArray,
    neighbor_source_boxes_starts: BoxIndexArray,
    neighbor_source_boxes_lists: BoxIndexArray,
    mode_coefs: FMMArray,
    near_field_tables: Any = None,
    list1_extra_kwargs: Any = None,
) -> tuple[FMMArray, object]:
    """Near-field (List 1) contribution to *out_pot* for one target kernel."""
    repr_cache = getattr(wrangler, "_kernel_repr_cache", None)
    if repr_cache is None:
        kname = repr(out_kernel)
    else:
        kname = repr_cache.get(out_kernel)
        if kname is None:
            kname = repr(out_kernel)
            repr_cache[out_kernel] = kname
    if near_field_tables is None:
        near_field_tables = wrangler.near_field_table[kname]
    if list1_extra_kwargs is None:
        list1_extra_kwargs = wrangler.list1_extra_kwargs

    table_root_extent = near_field_tables[0].source_box_extent
    table_starting_level = int(
        np.round(
            np.log(wrangler.tree.root_extent / table_root_extent) / np.log(2)
        )
    )

    apply_fn = _current_apply_list1_tables()
    res, evt = apply_fn(
        wrangler,
        queue=wrangler.queue,
        tree=wrangler.tree,
        out_pot=out_pot,
        out_kernel=out_kernel,
        near_field_tables=near_field_tables,
        list1_extra_kwargs=list1_extra_kwargs,
        table_root_extent=table_root_extent,
        table_starting_level=table_starting_level,
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        mode_coefs=mode_coefs,
    )
    assert res is out_pot
    return out_pot, evt


def eval_direct(
    wrangler: Any,
    target_boxes: BoxIndexArray,
    neighbor_source_boxes_starts: BoxIndexArray,
    neighbor_source_boxes_lists: BoxIndexArray,
    mode_coefs: FMMArray,
) -> StageResult:
    """Near-field stage: PDE-conforming compressed List 1 or table pass."""
    if (
        wrangler._pde_conforming_active()
        and wrangler._pde_conforming_engine is not None
        and target_boxes is wrangler.traversal.target_boxes
        and neighbor_source_boxes_starts
        is wrangler.traversal.neighbor_source_boxes_starts
        and neighbor_source_boxes_lists
        is wrangler.traversal.neighbor_source_boxes_lists
    ):
        return wrangler._pde_conforming_engine.eval_direct(
            mode_coefs, defer_decode=bool(wrangler._pde_defer_list1_decode)
        )
    timing_start = wrangler._start_stage_timing()
    pot = wrangler.output_zeros()
    for i, out_knl in enumerate(wrangler.tree_indep.target_kernels):
        pot[i], _ = wrangler.eval_direct_single_out_kernel(
            pot[i],
            out_knl,
            target_boxes,
            neighbor_source_boxes_starts,
            neighbor_source_boxes_lists,
            mode_coefs,
        )
    return pot, wrangler._stage_timing(timing_start)


def eval_direct_batch(
    wrangler: Any,
    target_boxes: BoxIndexArray,
    neighbor_source_boxes_starts: BoxIndexArray,
    neighbor_source_boxes_lists: BoxIndexArray,
    mode_coefs_batch: Any,
    *,
    rhs_axis: int = 0,
) -> StageResult:
    """Batched multi-RHS List 1 via PDE-conforming or table GEMM kernels."""
    if (
        wrangler._pde_conforming_active()
        and wrangler._pde_conforming_engine is not None
        and target_boxes is wrangler.traversal.target_boxes
        and neighbor_source_boxes_starts
        is wrangler.traversal.neighbor_source_boxes_starts
        and neighbor_source_boxes_lists
        is wrangler.traversal.neighbor_source_boxes_lists
    ):
        return wrangler._pde_conforming_engine.eval_direct_batch(
            mode_coefs_batch,
            defer_decode=bool(wrangler._pde_defer_list1_decode),
            rhs_axis=rhs_axis,
        )
    timing_start = wrangler._start_stage_timing()
    is_trailing = rhs_axis in (1, -1)
    is_dev = isinstance(mode_coefs_batch, cl.array.Array)
    shape = mode_coefs_batch.shape
    n_rhs = int(shape[1] if is_trailing else shape[0])
    ntargets = int(wrangler.tree.ntargets)
    out_shape = (ntargets, n_rhs) if is_trailing else (n_rhs, ntargets)
    pot_arrs = [
        cl.array.zeros(wrangler.queue, out_shape, dtype=wrangler.dtype)
        if is_dev
        else np.zeros(out_shape, dtype=wrangler.dtype)
        for _ in wrangler.tree_indep.target_kernels
    ]
    pot = obj_array_1d(pot_arrs)
    repr_cache = getattr(wrangler, "_kernel_repr_cache", None)
    apply_batch_fn = _current_apply_list1_tables_batch()
    for i, out_knl in enumerate(wrangler.tree_indep.target_kernels):
        kname = (
            repr(out_knl)
            if repr_cache is None
            else repr_cache.setdefault(out_knl, repr(out_knl))
        )
        near_field_tables = wrangler.near_field_table[kname]
        table_root_extent = near_field_tables[0].source_box_extent
        table_starting_level = int(
            np.round(
                np.log(wrangler.tree.root_extent / table_root_extent) / np.log(2)
            )
        )
        pot[i], _ = apply_batch_fn(
            wrangler,
            queue=wrangler.queue,
            tree=wrangler.tree,
            out_pot_batch=pot[i],
            out_kernel=out_knl,
            near_field_tables=near_field_tables,
            list1_extra_kwargs=wrangler.list1_extra_kwargs,
            table_root_extent=table_root_extent,
            table_starting_level=table_starting_level,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_source_boxes_starts,
            neighbor_source_boxes_lists=neighbor_source_boxes_lists,
            mode_coefs_batch=mode_coefs_batch,
            rhs_axis=rhs_axis,
        )
    return pot, wrangler._stage_timing(timing_start)
