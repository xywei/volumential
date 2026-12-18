# SPDX-License-Identifier: MIT
"""Device-resident Loopty 0.8 tree kernels for :mod:`volumential.mesh.tree`.

Provides top-level polymorphic ``@kernel`` definitions and checked OpenCL
schedules used by :func:`~volumential.mesh.tree.build_particle_tree_from_box_tree`
to build :class:`boxtree.Tree` objects in parallel without per-box Python loops:

- :func:`tree_remap_boxes_kernel`
- :func:`tree_fill_parent_ids_kernel`
- :func:`tree_level_accumulate_counts_kernel`
- :func:`tree_level_propagate_dfs_starts_kernel`
- :func:`tree_scale_box_ranges_kernel`
- :func:`tree_scatter_leaf_order_kernel`
- :func:`tree_build_leaf_perms_kernel`
- :func:`tree_reorder_leaf_axis_kernel`
- :func:`tree_leaf_radii_kernel`
- :func:`tree_leaf_axis_bbox_kernel`
- :func:`tree_level_accumulate_bbox_kernel`
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Distinct,
    DType,
    Fin,
    Int,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
)
from loopty.math import where

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import (
    attach_event,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import parallel_1d
from volumential._runtime.tensor_ops import gather_boxes


T_id = DType("T_id", default=Int, kind="integer")
T_cnt = DType("T_cnt", default=Int, kind="integer")
T_pid = DType("T_pid", default=Int, kind="integer")
T_flag = DType("T_flag", default=Int, kind="integer")
T_lvl = DType("T_lvl", default=Int, kind="integer")
T_coord = DType("T_coord", default=Real, kind="inexact")

n_children, n_boxes, dim, n_edges, n_level, n_leaves, n_q = dims(
    "n_children n_boxes dim n_edges n_level n_leaves n_q"
)


# {{{ Top-level loopty 0.8 @kernel definitions


@kernel
def tree_remap_boxes_kernel(
    old_child_ids: Arr[Fin[n_children], Fin[n_boxes], Fin[n_boxes]],
    old_centers: Arr[Fin[dim], Fin[n_boxes], T_coord],
    old_levels: Arr[Fin[n_boxes], T_lvl],
    box_order_old: Arr[Fin[n_boxes], Fin[n_boxes]],
    old_to_new: Arr[Fin[n_boxes], T_id],
    new_child_ids: Arr[Fin[n_children], Fin[n_boxes], T_id],
    new_child_ids_t: Arr[Fin[n_boxes], Fin[n_children], T_id],
    new_centers: Arr[Fin[dim], Fin[n_boxes], T_coord],
    new_levels: Arr[Fin[n_boxes], T_lvl],
    box_flags: Arr[Fin[n_boxes], T_flag],
    subtree_leaves: Arr[Fin[n_boxes], T_cnt],
    box_nonchild: Arr[Fin[n_boxes], T_cnt],
    n_q_points: Int,
    leaf_flag: Int,
    parent_flag: Int,
):
    """Remap children, centers, levels, flags, and leaf counts into BFS order."""
    for b in box_order_old.dom:
        old_b = box_order_old[b]
        for ax in new_centers.dom:
            new_centers[ax, b] = old_centers[ax, old_b]
        new_levels[b] = old_levels[old_b]
        for c in new_child_ids.dom:
            old_kid = old_child_ids[c, old_b]
            mapped_kid = where(old_kid != 0, old_to_new[old_kid], 0)
            new_child_ids[c, b] = mapped_kid
            new_child_ids_t[b, c] = mapped_kid
        n_kids = reduce_sum(
            where(old_child_ids[c, old_b] != 0, 1, 0) for c in new_child_ids.dom
        )
        box_flags[b] = where(n_kids == 0, leaf_flag, parent_flag)
        subtree_leaves[b] = where(n_kids == 0, 1, 0)
        box_nonchild[b] = where(n_kids == 0, n_q_points, 0)


@kernel
def tree_fill_parent_ids_kernel(
    edge_children: Arr[Fin[n_edges], Distinct[Fin[n_boxes]]],
    edge_parents: Arr[Fin[n_edges], T_id],
    box_parent_ids: Arr[Fin[n_boxes], T_id],
):
    """Scatter parent box IDs into ``box_parent_ids`` for every non-root child."""
    for e in edge_children.dom:
        box_parent_ids[edge_children[e]] = edge_parents[e]


@kernel
def tree_level_accumulate_counts_kernel(
    child_ids_level: Arr[Fin[n_level], Fin[n_children], Fin[n_boxes]],
    subtree_leaves_in: Arr[Fin[n_boxes], T_id],
    subtree_leaves_out: Arr[Fin[n_level], T_id],
):
    """Accumulate subtree leaf counts bottom-up for one tree level."""
    for i in subtree_leaves_out.dom:
        child_sum = reduce_sum(
            where(
                child_ids_level[i, c] != 0,
                subtree_leaves_in[child_ids_level[i, c]],
                0,
            )
            for c in child_ids_level.dom[i]
        )
        subtree_leaves_out[i] = where(child_sum > 0, child_sum, 1)


@kernel
def tree_level_propagate_dfs_starts_kernel(
    level_box_ids: Arr[Fin[n_level], Fin[n_boxes]],
    parent_ids_level: Arr[Fin[n_level], Fin[n_boxes]],
    child_ids_t: Arr[Fin[n_boxes], Fin[n_children], Fin[n_boxes]],
    subtree_leaves: Arr[Fin[n_boxes], T_id],
    box_leaf_start_in: Arr[Fin[n_boxes], T_id],
    box_leaf_start_out: Arr[Fin[n_level], T_id],
):
    """Propagate DFS leaf start offsets top-down from parents for one level."""
    for i in level_box_ids.dom:
        b = level_box_ids[i]
        p = parent_ids_level[i]
        slot_b = reduce_sum(
            where(child_ids_t[p, c0] == b, c0, 0) for c0 in child_ids_t.dom[p]
        )
        prefix = reduce_sum(
            where(
                (c1 < slot_b) & (child_ids_t[p, c1] != 0),
                subtree_leaves[child_ids_t[p, c1]],
                0,
            )
            for c1 in child_ids_t.dom[p]
        )
        box_leaf_start_out[i] = box_leaf_start_in[p] + prefix


@kernel
def tree_scale_box_ranges_kernel(
    box_leaf_start: Arr[Fin[n_boxes], T_id],
    subtree_leaves: Arr[Fin[n_boxes], T_id],
    box_starts: Arr[Fin[n_boxes], T_id],
    box_cumul: Arr[Fin[n_boxes], T_id],
    n_q_points: np.int64,
):
    """Convert leaf-indexed DFS starts and counts to particle-indexed ranges."""
    for b in box_starts.dom:
        box_starts[b] = box_leaf_start[b] * n_q_points
        box_cumul[b] = subtree_leaves[b] * n_q_points


@kernel
def tree_scatter_leaf_order_kernel(
    leaf_dfs_pos: Arr[Fin[n_leaves], Distinct[Fin[n_leaves]]],
    leaf_new_box_ids: Arr[Fin[n_leaves], T_id],
    dfs_to_old_leaf: Arr[Fin[n_leaves], T_cnt],
    dfs_leaf_box_ids: Arr[Fin[n_leaves], T_id],
):
    """Invert ``old_leaf -> dfs_leaf`` permutation and gather DFS leaf box IDs."""
    for old_leaf in leaf_dfs_pos.dom:
        dfs_idx = leaf_dfs_pos[old_leaf]
        dfs_to_old_leaf[dfs_idx] = old_leaf
        dfs_leaf_box_ids[dfs_idx] = leaf_new_box_ids[old_leaf]


@kernel
def tree_build_leaf_perms_kernel(
    dfs_to_old_leaf: Arr[Fin[n_leaves], Fin[n_leaves]],
    leaf_dfs_pos: Arr[Fin[n_leaves], Fin[n_leaves]],
    particle_perm: Arr[Fin[n_leaves], Fin[n_q], T_pid],
    inv_particle_perm: Arr[Fin[n_leaves], Fin[n_q], T_pid],
    n_q_val: np.int64,
):
    """Build forward and inverse DFS particle permutations using 64-bit offsets."""
    for leaf in dfs_to_old_leaf.dom:
        old_leaf = dfs_to_old_leaf[leaf]
        dfs_of_leaf = leaf_dfs_pos[leaf]
        for q in particle_perm.dom[leaf]:
            particle_perm[leaf, q] = old_leaf * n_q_val + q
            inv_particle_perm[leaf, q] = dfs_of_leaf * n_q_val + q


@kernel
def tree_reorder_leaf_axis_kernel(
    q_points_ax: Arr[Fin[n_leaves], Fin[n_q], T_coord],
    dfs_to_old_leaf: Arr[Fin[n_leaves], Fin[n_leaves]],
    reordered_ax: Arr[Fin[n_leaves], Fin[n_q], T_coord],
):
    """Reorder one coordinate axis of leaf quadrature nodes into DFS order.

    Operating per axis keeps flat array indexing bounded by ``n_leaves * n_q``
    instead of ``dim * n_leaves * n_q``, avoiding ``int32`` wraparound above
    ``2^31 / dim`` DOFs (e.g. 3D ``q=14, L=7`` at 719.3M DOFs).
    """
    for leaf in dfs_to_old_leaf.dom:
        old_leaf = dfs_to_old_leaf[leaf]
        for q in reordered_ax.dom[leaf]:
            reordered_ax[leaf, q] = q_points_ax[old_leaf, q]


@kernel
def tree_leaf_radii_kernel(
    dfs_leaf_box_ids: Arr[Fin[n_leaves], Fin[n_boxes]],
    box_radii_by_box: Arr[Fin[n_boxes], T_coord],
    target_radii: Arr[Fin[n_leaves], Fin[n_q], T_coord],
):
    """Fill per-particle target radii for every DFS-ordered leaf box."""
    for leaf in dfs_leaf_box_ids.dom:
        rad = box_radii_by_box[dfs_leaf_box_ids[leaf]]
        for q in target_radii.dom[leaf]:
            target_radii[leaf, q] = rad


@kernel
def tree_leaf_axis_bbox_kernel(
    reordered_ax: Arr[Fin[n_leaves], Fin[n_q], T_coord],
    dfs_leaf_box_ids: Arr[Fin[n_leaves], Distinct[Fin[n_boxes]]],
    box_radii_by_box: Arr[Fin[n_boxes], T_coord],
    lower_ax: Arr[Fin[n_boxes], T_coord],
    upper_ax: Arr[Fin[n_boxes], T_coord],
):
    """Compute one coordinate axis of leaf target bounding boxes on device."""
    for leaf in dfs_leaf_box_ids.dom:
        b = dfs_leaf_box_ids[leaf]
        rad = box_radii_by_box[b]
        if reordered_ax.dom[leaf].size > 0:
            lo = reduce_min(reordered_ax[leaf, q] for q in reordered_ax.dom[leaf])
            hi = reduce_max(reordered_ax[leaf, q] for q in reordered_ax.dom[leaf])
            lower_ax[b] = lo - rad
            upper_ax[b] = hi + rad


@kernel
def tree_level_accumulate_bbox_kernel(
    child_ids_level: Arr[Fin[n_level], Fin[n_children], Fin[n_boxes]],
    level_box_ids: Arr[Fin[n_level], Fin[n_boxes]],
    lower_in: Arr[Fin[dim], Fin[n_boxes], T_coord],
    upper_in: Arr[Fin[dim], Fin[n_boxes], T_coord],
    lower_out: Arr[Fin[dim], Fin[n_level], T_coord],
    upper_out: Arr[Fin[dim], Fin[n_level], T_coord],
    big_pos: T_coord,
    big_neg: T_coord,
):
    """Propagate target bounding boxes bottom-up across one tree level."""
    for ax in lower_out.dom:
        for i in lower_out.dom[ax]:
            b = level_box_ids[i]
            if child_ids_level.dom[i].size > 0:
                has_kid = reduce_sum(
                    where(child_ids_level[i, c0] != 0, 1, 0)
                    for c0 in child_ids_level.dom[i]
                )
                kid_lo = reduce_min(
                    where(
                        child_ids_level[i, c1] != 0,
                        lower_in[ax, child_ids_level[i, c1]],
                        big_pos,
                    )
                    for c1 in child_ids_level.dom[i]
                )
                kid_hi = reduce_max(
                    where(
                        child_ids_level[i, c2] != 0,
                        upper_in[ax, child_ids_level[i, c2]],
                        big_neg,
                    )
                    for c2 in child_ids_level.dom[i]
                )
                lower_out[ax, i] = where(has_kid > 0, kid_lo, lower_in[ax, b])
                upper_out[ax, i] = where(has_kid > 0, kid_hi, upper_in[ax, b])


# }}}


# {{{ Checked OpenCL schedules


@lru_cache(maxsize=16)
def tree_remap_boxes_schedule(transform_kind: str, wg_size: int = 128) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_remap_boxes_kernel``."""
    k = tree_remap_boxes_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_fill_parent_ids_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_fill_parent_ids_kernel``."""
    k = tree_fill_parent_ids_kernel
    return parallel_1d(k, k.e, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_level_accumulate_counts_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build an OpenCL schedule for ``tree_level_accumulate_counts_kernel``."""
    k = tree_level_accumulate_counts_kernel
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_level_propagate_dfs_starts_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build an OpenCL schedule for ``tree_level_propagate_dfs_starts_kernel``."""
    k = tree_level_propagate_dfs_starts_kernel
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_scale_box_ranges_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_scale_box_ranges_kernel``."""
    k = tree_scale_box_ranges_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_scatter_leaf_order_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_scatter_leaf_order_kernel``."""
    k = tree_scatter_leaf_order_kernel
    return parallel_1d(k, k.old_leaf, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_build_leaf_perms_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_build_leaf_perms_kernel``."""
    k = tree_build_leaf_perms_kernel
    return parallel_1d(k, k.leaf, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_reorder_leaf_axis_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_reorder_leaf_axis_kernel``."""
    k = tree_reorder_leaf_axis_kernel
    return parallel_1d(k, k.leaf, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_leaf_radii_schedule(transform_kind: str, wg_size: int = 128) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_leaf_radii_kernel``."""
    k = tree_leaf_radii_kernel
    return parallel_1d(k, k.leaf, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_leaf_axis_bbox_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_leaf_axis_bbox_kernel``."""
    k = tree_leaf_axis_bbox_kernel
    return parallel_1d(k, k.leaf, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def tree_level_accumulate_bbox_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_level_accumulate_bbox_kernel``."""
    k = tree_level_accumulate_bbox_kernel
    base = (
        Schedule(k, target="opencl").on_groups(k.ax, axis=1)
        if transform_kind == "gpu"
        else None
    )
    return parallel_1d(k, k.i, transform_kind, wg_size, base=base, allow_auto=False)


# }}}


# {{{ Device wrappers


def _pad_2d_axis1_device(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    aligned_cols: int,
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Zero-pad a 2D ``(rows, cols)`` array to ``(rows, aligned_cols)``."""
    rows, cols = int(src_dev.shape[0]), int(src_dev.shape[1])
    deps = collect_events(wait_for, src_dev)
    if aligned_cols == cols:
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        return src_dev, evt
    out_dev = cla.zeros(queue, (rows, aligned_cols), dtype=src_dev.dtype)
    zero_deps = collect_events(deps, out_dev)
    itemsize = int(src_dev.dtype.itemsize)
    row_bytes = cols * itemsize
    copy_evts: list[cl.Event] = []
    if row_bytes > 0:
        for r in range(rows):
            copy_evts.append(
                cl.enqueue_copy(
                    queue,
                    out_dev.data,
                    src_dev.data,
                    dst_offset=r * aligned_cols * itemsize,
                    src_offset=r * cols * itemsize,
                    byte_count=row_bytes,
                    wait_for=zero_deps or None,
                )
            )
    evt = cl.enqueue_marker(queue, wait_for=copy_evts or zero_deps or None)
    attach_event(out_dev, evt)
    return out_dev, evt


def build_particle_tree_arrays_device(
    queue: cl.CommandQueue,
    *,
    old_child_ids_host: np.ndarray,
    old_centers_host: np.ndarray,
    old_levels_host: np.ndarray,
    box_order_old_host: np.ndarray,
    old_to_new_host: np.ndarray,
    edge_children_host: np.ndarray,
    edge_parents_host: np.ndarray,
    bfs_level_starts_host: np.ndarray,
    old_leaf_boxes_host: np.ndarray,
    q_points_host: np.ndarray,
    root_extent: float,
    box_id_dtype: np.dtype,
    box_level_dtype: np.dtype,
    coord_dtype: np.dtype,
    flag_dtype: np.dtype,
    leaf_flag: int,
    parent_flag: int,
    target_extent_factor: float = 0.0,
) -> dict[str, Any]:
    """Run all Loopty 0.8 kernels for ``build_particle_tree_from_box_tree``."""
    tf, wg_size = resolve_transform_kind(queue, "auto", wg_size=128)
    n_children = int(old_child_ids_host.shape[0])
    n_boxes = int(old_child_ids_host.shape[1])
    dim = int(old_centers_host.shape[0])
    n_leaves = int(old_leaf_boxes_host.size)
    n_pts = int(q_points_host.shape[0])
    n_q_points = n_pts // n_leaves
    aligned_nboxes = ((n_boxes + 31) // 32) * 32

    box_id_dtype = np.dtype(box_id_dtype)
    box_level_dtype = np.dtype(box_level_dtype)
    coord_dtype = np.dtype(coord_dtype)
    flag_dtype = np.dtype(flag_dtype)
    pid_dtype = (
        np.dtype(np.int32)
        if box_id_dtype == np.dtype(np.int32)
        else box_id_dtype
    )
    max_box_id = int(np.iinfo(box_id_dtype).max)
    max_pid = int(np.iinfo(pid_dtype).max)
    if n_boxes > max_box_id:
        raise OverflowError(
            f"box count {n_boxes} exceeds {box_id_dtype} limit ({max_box_id})"
        )
    if n_pts > max_pid:
        raise OverflowError(
            f"particle count {n_pts} exceeds boxtree {pid_dtype} limit ({max_pid}); "
            "reduce refinement level or quadrature order"
        )
    # Fin[n] index arrays use int32 (loopty 0.8 Fin storage width for n < 2^31);
    # count/start/permutation arithmetic uses int64 so every store discharges
    # statically without 32-bit overflow host-replay checks, then casts on device.
    fin_dtype = np.dtype(np.int32)
    cnt_dtype = np.dtype(np.int64)

    def _cast_dev(
        arr_dev: cla.Array, target_dtype: np.dtype, wait: cl.Event
    ) -> cla.Array:
        attach_event(arr_dev, wait)
        if np.dtype(arr_dev.dtype) == target_dtype:
            return arr_dev
        cl.enqueue_barrier(queue, wait_for=[wait])
        return arr_dev.with_queue(queue).astype(target_dtype, queue=queue)

    # Upload compact inputs once
    old_child_ids_dev = cla.to_device(
        queue, np.ascontiguousarray(old_child_ids_host, dtype=fin_dtype)
    )
    old_centers_dev = cla.to_device(
        queue, np.ascontiguousarray(old_centers_host, dtype=coord_dtype)
    )
    old_levels_dev = cla.to_device(
        queue, np.ascontiguousarray(old_levels_host, dtype=box_level_dtype)
    )
    box_order_old_dev = cla.to_device(
        queue, np.ascontiguousarray(box_order_old_host, dtype=fin_dtype)
    )
    old_to_new_dev = cla.to_device(
        queue, np.ascontiguousarray(old_to_new_host, dtype=fin_dtype)
    )

    # 1. Remap child IDs, centers, levels, flags, and leaf/nonchild counts
    new_child_ids_unpadded = cla.empty(queue, (n_children, n_boxes), dtype=fin_dtype)
    child_ids_t_dev = cla.empty(queue, (n_boxes, n_children), dtype=fin_dtype)
    new_centers_unpadded = cla.empty(queue, (dim, n_boxes), dtype=coord_dtype)
    new_levels_dev = cla.empty(queue, (n_boxes,), dtype=box_level_dtype)
    box_flags_dev = cla.empty(queue, (n_boxes,), dtype=flag_dtype)
    subtree_leaves_dev = cla.empty(queue, (n_boxes,), dtype=cnt_dtype)
    box_nonchild_dev = cla.empty(queue, (n_boxes,), dtype=cnt_dtype)

    evt = tree_remap_boxes_schedule(tf, wg_size).launch(
        queue,
        wait_for=None,
        auto_events=False,
        old_child_ids=old_child_ids_dev,
        old_centers=old_centers_dev,
        old_levels=old_levels_dev,
        box_order_old=box_order_old_dev,
        old_to_new=old_to_new_dev,
        new_child_ids=new_child_ids_unpadded,
        new_child_ids_t=child_ids_t_dev,
        new_centers=new_centers_unpadded,
        new_levels=new_levels_dev,
        box_flags=box_flags_dev,
        subtree_leaves=subtree_leaves_dev,
        box_nonchild=box_nonchild_dev,
        n_q_points=int(n_q_points),
        leaf_flag=int(leaf_flag),
        parent_flag=int(parent_flag),
    )

    # 2. Fill box_parent_ids in parallel
    box_parent_ids_dev = cla.zeros(queue, (n_boxes,), dtype=fin_dtype)
    if edge_children_host.size > 0:
        edge_children_dev = cla.to_device(
            queue, np.ascontiguousarray(edge_children_host, dtype=fin_dtype)
        )
        edge_parents_dev = cla.to_device(
            queue, np.ascontiguousarray(edge_parents_host, dtype=fin_dtype)
        )
        evt = tree_fill_parent_ids_schedule(tf, wg_size).launch(
            queue,
            wait_for=collect_events([evt], box_parent_ids_dev) or None,
            auto_events=False,
            edge_children=edge_children_dev,
            edge_parents=edge_parents_dev,
            box_parent_ids=box_parent_ids_dev,
        )

    # 3. Bottom-up per-level subtree leaf count accumulation
    n_bfs_levels = int(bfs_level_starts_host.size) - 1
    cnt_itemsize = int(cnt_dtype.itemsize)
    if n_bfs_levels > 1:
        accum_sched = tree_level_accumulate_counts_schedule(tf, wg_size)
        for lev in range(n_bfs_levels - 2, -1, -1):
            l0 = int(bfs_level_starts_host[lev])
            l1 = int(bfs_level_starts_host[lev + 1])
            n_lev = l1 - l0
            if n_lev <= 0:
                continue
            out_lev = cla.empty(queue, (n_lev,), dtype=cnt_dtype)
            evt = accum_sched.launch(
                queue,
                wait_for=[evt],
                checking_once=("child_ids_level",),
                auto_events=False,
                child_ids_level=child_ids_t_dev[l0:l1],
                subtree_leaves_in=subtree_leaves_dev,
                subtree_leaves_out=out_lev,
            )
            evt = cl.enqueue_copy(
                queue,
                subtree_leaves_dev.data,
                out_lev.data,
                dst_offset=l0 * cnt_itemsize,
                src_offset=0,
                byte_count=n_lev * cnt_itemsize,
                wait_for=[evt],
            )

    # 4. Top-down per-level exact DFS leaf-start propagation
    box_leaf_start_dev = cla.zeros(queue, (n_boxes,), dtype=cnt_dtype)
    evt = cl.enqueue_marker(
        queue, wait_for=collect_events([evt], box_leaf_start_dev)
    )
    all_box_ids_dev = cla.to_device(queue, np.arange(n_boxes, dtype=fin_dtype))
    if n_bfs_levels > 1:
        prop_sched = tree_level_propagate_dfs_starts_schedule(tf, wg_size)
        for lev in range(1, n_bfs_levels):
            l0 = int(bfs_level_starts_host[lev])
            l1 = int(bfs_level_starts_host[lev + 1])
            n_lev = l1 - l0
            if n_lev <= 0:
                continue
            out_lev = cla.empty(queue, (n_lev,), dtype=cnt_dtype)
            evt = prop_sched.launch(
                queue,
                wait_for=[evt],
                checking_once=("child_ids_t", "level_box_ids", "parent_ids_level"),
                auto_events=False,
                level_box_ids=all_box_ids_dev[l0:l1],
                parent_ids_level=box_parent_ids_dev[l0:l1],
                child_ids_t=child_ids_t_dev,
                subtree_leaves=subtree_leaves_dev,
                box_leaf_start_in=box_leaf_start_dev,
                box_leaf_start_out=out_lev,
            )
            evt = cl.enqueue_copy(
                queue,
                box_leaf_start_dev.data,
                out_lev.data,
                dst_offset=l0 * cnt_itemsize,
                src_offset=0,
                byte_count=n_lev * cnt_itemsize,
                wait_for=[evt],
            )

    # 5. Convert leaf starts/counts into particle starts/cumul
    box_starts_dev = cla.empty(queue, (n_boxes,), dtype=cnt_dtype)
    box_cumul_dev = cla.empty(queue, (n_boxes,), dtype=cnt_dtype)
    evt = tree_scale_box_ranges_schedule(tf, wg_size).launch(
        queue,
        wait_for=[evt],
        auto_events=False,
        box_leaf_start=box_leaf_start_dev,
        subtree_leaves=subtree_leaves_dev,
        box_starts=box_starts_dev,
        box_cumul=box_cumul_dev,
        n_q_points=np.int64(n_q_points),
    )

    # 6. Invert leaf DFS permutation and reorder quadrature points on device
    leaf_new_box_ids_host = np.ascontiguousarray(
        old_to_new_host[old_leaf_boxes_host], dtype=fin_dtype
    )
    leaf_new_box_ids_dev = cla.to_device(queue, leaf_new_box_ids_host)
    leaf_dfs_pos_2d, evt = gather_boxes(
        queue,
        box_leaf_start_dev.reshape(n_boxes, 1),
        leaf_new_box_ids_dev,
        transform=tf,
        wait_for=[evt],
    )
    leaf_dfs_pos_dev = _cast_dev(leaf_dfs_pos_2d.reshape(n_leaves), fin_dtype, evt)
    dfs_to_old_leaf_i64 = cla.empty(queue, (n_leaves,), dtype=cnt_dtype)
    dfs_leaf_box_ids_dev = cla.empty(queue, (n_leaves,), dtype=fin_dtype)
    evt = tree_scatter_leaf_order_schedule(tf, wg_size).launch(
        queue,
        wait_for=collect_events([evt], leaf_dfs_pos_dev) or None,
        auto_events=False,
        leaf_dfs_pos=leaf_dfs_pos_dev,
        leaf_new_box_ids=leaf_new_box_ids_dev,
        dfs_to_old_leaf=dfs_to_old_leaf_i64,
        dfs_leaf_box_ids=dfs_leaf_box_ids_dev,
    )
    dfs_to_old_leaf_dev = _cast_dev(dfs_to_old_leaf_i64, fin_dtype, evt)

    particle_perm_2d = cla.empty(queue, (n_leaves, n_q_points), dtype=cnt_dtype)
    inv_particle_perm_2d = cla.empty(queue, (n_leaves, n_q_points), dtype=cnt_dtype)
    evt = tree_build_leaf_perms_schedule(tf, wg_size).launch(
        queue,
        wait_for=collect_events([evt], dfs_to_old_leaf_dev) or None,
        auto_events=False,
        dfs_to_old_leaf=dfs_to_old_leaf_dev,
        leaf_dfs_pos=leaf_dfs_pos_dev,
        particle_perm=particle_perm_2d,
        inv_particle_perm=inv_particle_perm_2d,
        n_q_val=np.int64(n_q_points),
    )

    # Reorder each coordinate axis independently as a 2D (n_leaves, n_q_points)
    # buffer so flat OpenCL indexing stays <= n_pts (avoiding 3*N > 2^31-1
    # int32 wraparound) and peak device upload/buffer memory is cut ~3x.
    reorder_axis_sched = tree_reorder_leaf_axis_schedule(tf, wg_size)
    source_axes_2d: list[cla.Array] = []
    for ax in range(dim):
        q_ax_dev = cla.to_device(
            queue,
            np.ascontiguousarray(q_points_host[:, ax], dtype=coord_dtype).reshape(
                n_leaves, n_q_points
            ),
        )
        reordered_ax = cla.empty(queue, (n_leaves, n_q_points), dtype=coord_dtype)
        evt = reorder_axis_sched.launch(
            queue,
            wait_for=collect_events([evt], q_ax_dev, dfs_to_old_leaf_dev) or None,
            checking_once=("dfs_to_old_leaf",),
            auto_events=False,
            q_points_ax=q_ax_dev,
            dfs_to_old_leaf=dfs_to_old_leaf_dev,
            reordered_ax=reordered_ax,
        )
        attach_event(reordered_ax, evt)
        source_axes_2d.append(reordered_ax)
        del q_ax_dev

    # 7. Optional bottom-up bounding boxes and target radii
    target_radii_dev: cla.Array | None = None
    target_min_dev: cla.Array | None = None
    target_max_dev: cla.Array | None = None
    if target_extent_factor:
        old_lv_f64 = np.asarray(old_levels_host, dtype=np.float64)
        box_radii_host = (
            float(target_extent_factor)
            * float(root_extent)
            * np.exp2(-old_lv_f64[box_order_old_host])
        ).astype(coord_dtype)
        box_radii_dev = cla.to_device(queue, np.ascontiguousarray(box_radii_host))
        target_radii_2d = cla.empty(queue, (n_leaves, n_q_points), dtype=coord_dtype)
        evt = tree_leaf_radii_schedule(tf, wg_size).launch(
            queue,
            wait_for=collect_events([evt], box_radii_dev) or None,
            auto_events=False,
            dfs_leaf_box_ids=dfs_leaf_box_ids_dev,
            box_radii_by_box=box_radii_dev,
            target_radii=target_radii_2d,
        )
        lower_unpadded = cla.zeros(queue, (dim, n_boxes), dtype=coord_dtype)
        upper_unpadded = cla.zeros(queue, (dim, n_boxes), dtype=coord_dtype)
        leaf_bbox_sched = tree_leaf_axis_bbox_schedule(tf, wg_size)
        for ax in range(dim):
            evt = leaf_bbox_sched.launch(
                queue,
                wait_for=collect_events(
                    [evt], source_axes_2d[ax], lower_unpadded, upper_unpadded
                )
                or None,
                checking_once=("dfs_leaf_box_ids",),
                auto_events=False,
                reordered_ax=source_axes_2d[ax],
                dfs_leaf_box_ids=dfs_leaf_box_ids_dev,
                box_radii_by_box=box_radii_dev,
                lower_ax=lower_unpadded[ax],
                upper_ax=upper_unpadded[ax],
            )
        coord_itemsize = int(coord_dtype.itemsize)
        if n_bfs_levels > 1:
            bbox_sched = tree_level_accumulate_bbox_schedule(tf, wg_size)
            big_pos = float(np.finfo(coord_dtype).max)
            big_neg = -big_pos
            for lev in range(n_bfs_levels - 2, -1, -1):
                l0 = int(bfs_level_starts_host[lev])
                l1 = int(bfs_level_starts_host[lev + 1])
                n_lev = l1 - l0
                if n_lev <= 0:
                    continue
                lo_lev = cla.empty(queue, (dim, n_lev), dtype=coord_dtype)
                hi_lev = cla.empty(queue, (dim, n_lev), dtype=coord_dtype)
                evt = bbox_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("child_ids_level", "level_box_ids"),
                    auto_events=False,
                    child_ids_level=child_ids_t_dev[l0:l1],
                    level_box_ids=all_box_ids_dev[l0:l1],
                    lower_in=lower_unpadded,
                    upper_in=upper_unpadded,
                    lower_out=lo_lev,
                    upper_out=hi_lev,
                    big_pos=big_pos,
                    big_neg=big_neg,
                )
                copy_evts: list[cl.Event] = []
                for ax in range(dim):
                    copy_evts.append(
                        cl.enqueue_copy(
                            queue,
                            lower_unpadded.data,
                            lo_lev.data,
                            dst_offset=(ax * n_boxes + l0) * coord_itemsize,
                            src_offset=(ax * n_lev) * coord_itemsize,
                            byte_count=n_lev * coord_itemsize,
                            wait_for=[evt],
                        )
                    )
                    copy_evts.append(
                        cl.enqueue_copy(
                            queue,
                            upper_unpadded.data,
                            hi_lev.data,
                            dst_offset=(ax * n_boxes + l0) * coord_itemsize,
                            src_offset=(ax * n_lev) * coord_itemsize,
                            byte_count=n_lev * coord_itemsize,
                            wait_for=[evt],
                        )
                    )
                evt = cl.enqueue_marker(queue, wait_for=copy_evts)

        target_radii_dev = target_radii_2d.reshape(n_pts)
        attach_event(target_radii_dev, evt)
        target_min_dev, evt = _pad_2d_axis1_device(
            queue, lower_unpadded, aligned_nboxes, wait_for=[evt]
        )
        target_max_dev, evt = _pad_2d_axis1_device(
            queue, upper_unpadded, aligned_nboxes, wait_for=[evt]
        )

    # Pad 2D box arrays to aligned_nboxes; per-axis source arrays are already 1D.
    box_centers_dev, evt = _pad_2d_axis1_device(
        queue, new_centers_unpadded, aligned_nboxes, wait_for=[evt]
    )
    new_child_ids_cast = _cast_dev(new_child_ids_unpadded, box_id_dtype, evt)
    box_child_ids_dev, evt = _pad_2d_axis1_device(
        queue, new_child_ids_cast, aligned_nboxes, wait_for=[evt]
    )
    source_axes_dev = [ax_2d.reshape(n_pts) for ax_2d in source_axes_2d]
    for ax_1d in source_axes_dev:
        attach_event(ax_1d, evt)

    attach_event(new_levels_dev, evt)
    attach_event(box_flags_dev, evt)

    return {
        "box_centers": box_centers_dev,
        "box_parent_ids": _cast_dev(box_parent_ids_dev, box_id_dtype, evt),
        "box_child_ids": box_child_ids_dev,
        "box_levels": new_levels_dev,
        "box_flags": box_flags_dev,
        "sources": source_axes_dev,
        "user_source_ids": _cast_dev(
            particle_perm_2d.reshape(n_pts), pid_dtype, evt
        ),
        "sorted_target_ids": _cast_dev(
            inv_particle_perm_2d.reshape(n_pts), pid_dtype, evt
        ),
        "box_starts": _cast_dev(box_starts_dev, box_id_dtype, evt),
        "box_nonchild": _cast_dev(box_nonchild_dev, box_id_dtype, evt),
        "box_cumul": _cast_dev(box_cumul_dev, box_id_dtype, evt),
        "target_radii": target_radii_dev,
        "target_min": target_min_dev,
        "target_max": target_max_dev,
        "aligned_nboxes": aligned_nboxes,
    }


# }}}


__all__ = [
    "build_particle_tree_arrays_device",
    "tree_build_leaf_perms_kernel",
    "tree_build_leaf_perms_schedule",
    "tree_fill_parent_ids_kernel",
    "tree_fill_parent_ids_schedule",
    "tree_leaf_axis_bbox_kernel",
    "tree_leaf_axis_bbox_schedule",
    "tree_leaf_radii_kernel",
    "tree_leaf_radii_schedule",
    "tree_level_accumulate_bbox_kernel",
    "tree_level_accumulate_bbox_schedule",
    "tree_level_accumulate_counts_kernel",
    "tree_level_accumulate_counts_schedule",
    "tree_level_propagate_dfs_starts_kernel",
    "tree_level_propagate_dfs_starts_schedule",
    "tree_remap_boxes_kernel",
    "tree_remap_boxes_schedule",
    "tree_reorder_leaf_axis_kernel",
    "tree_reorder_leaf_axis_schedule",
    "tree_scale_box_ranges_kernel",
    "tree_scale_box_ranges_schedule",
    "tree_scatter_leaf_order_kernel",
    "tree_scatter_leaf_order_schedule",
]
