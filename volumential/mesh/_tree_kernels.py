# SPDX-License-Identifier: MIT
"""Device-resident Loopty tree kernels and shared OpenCL/boxtree lazy loaders."""

from __future__ import annotations

import sys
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

from volumential._runtime.device import (
    attach_event,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import parallel_1d
from volumential._runtime.tensor_ops import gather_boxes


def _is_cl_array(obj: Any) -> bool:
    cls = getattr(sys.modules.get("pyopencl.array"), "Array", None)
    return cls is not None and isinstance(obj, cls)

def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support.") from exc
    return cl_mod, cla_mod

def _require_pyopencl_array() -> Any:
    return _require_pyopencl()[1]

def _require_boxtree() -> Any:
    try:
        import boxtree as bt_mod
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for boxtree support.") from exc
    return bt_mod

T_id = DType("T_id", default=Int, kind="integer")
T_cnt = DType("T_cnt", default=Int, kind="integer")
T_pid = DType("T_pid", default=Int, kind="integer")
T_flag = DType("T_flag", default=Int, kind="integer")
T_lvl = DType("T_lvl", default=Int, kind="integer")
T_coord = DType("T_coord", default=Real, kind="inexact")
n_children, n_boxes, dim, n_edges, n_level, n_leaves, n_q = dims(
    "n_children n_boxes dim n_edges n_level n_leaves n_q"
)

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
    n_q_points: Int, leaf_flag: Int, parent_flag: Int,
):
    """Remap children, centers, levels, flags, and leaf counts into BFS order."""
    for b in box_order_old.dom:
        ob = box_order_old[b]
        for ax in new_centers.dom:
            new_centers[ax, b] = old_centers[ax, ob]
        new_levels[b] = old_levels[ob]
        for c in new_child_ids.dom:
            ok = old_child_ids[c, ob]
            mk = where(ok != 0, old_to_new[ok], 0)
            new_child_ids[c, b], new_child_ids_t[b, c] = mk, mk
        nk = reduce_sum(
            where(old_child_ids[c, ob] != 0, 1, 0) for c in new_child_ids.dom
        )
        box_flags[b] = where(nk == 0, leaf_flag, parent_flag)
        subtree_leaves[b] = where(nk == 0, 1, 0)
        box_nonchild[b] = where(nk == 0, n_q_points, 0)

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
        cs = reduce_sum(
            where(child_ids_level[i, c] != 0,
                  subtree_leaves_in[child_ids_level[i, c]], 0)
            for c in child_ids_level.dom[i]
        )
        subtree_leaves_out[i] = where(cs > 0, cs, 1)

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
        b, p = level_box_ids[i], parent_ids_level[i]
        sb = reduce_sum(
            where(child_ids_t[p, c0] == b, c0, 0) for c0 in child_ids_t.dom[p]
        )
        pf = reduce_sum(
            where((c1 < sb) & (child_ids_t[p, c1] != 0),
                  subtree_leaves[child_ids_t[p, c1]], 0)
            for c1 in child_ids_t.dom[p]
        )
        box_leaf_start_out[i] = box_leaf_start_in[p] + pf

@kernel
def tree_scale_box_ranges_kernel(
    box_leaf_start: Arr[Fin[n_boxes], T_id], subtree_leaves: Arr[Fin[n_boxes], T_id],
    box_starts: Arr[Fin[n_boxes], T_id], box_cumul: Arr[Fin[n_boxes], T_id],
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
        di = leaf_dfs_pos[old_leaf]
        dfs_to_old_leaf[di] = old_leaf
        dfs_leaf_box_ids[di] = leaf_new_box_ids[old_leaf]

@kernel
def tree_build_leaf_perms_kernel(
    dfs_to_old_leaf: Arr[Fin[n_leaves], Fin[n_leaves]],
    leaf_dfs_pos: Arr[Fin[n_leaves], Fin[n_leaves]],
    particle_perm: Arr[Fin[n_leaves], Fin[n_q], T_pid],
    inv_particle_perm: Arr[Fin[n_leaves], Fin[n_q], T_pid], n_q_val: np.int64,
):
    """Build forward and inverse DFS particle permutations using 64-bit offsets."""
    for leaf in dfs_to_old_leaf.dom:
        ol, dl = dfs_to_old_leaf[leaf], leaf_dfs_pos[leaf]
        for q in particle_perm.dom[leaf]:
            particle_perm[leaf, q] = ol * n_q_val + q
            inv_particle_perm[leaf, q] = dl * n_q_val + q

@kernel
def tree_reorder_leaf_axis_kernel(
    q_points_ax: Arr[Fin[n_leaves], Fin[n_q], T_coord],
    dfs_to_old_leaf: Arr[Fin[n_leaves], Fin[n_leaves]],
    reordered_ax: Arr[Fin[n_leaves], Fin[n_q], T_coord],
):
    """Reorder one coordinate axis of leaf quadrature nodes into DFS order."""
    for leaf in dfs_to_old_leaf.dom:
        ol = dfs_to_old_leaf[leaf]
        for q in reordered_ax.dom[leaf]:
            reordered_ax[leaf, q] = q_points_ax[ol, q]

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
    lower_ax: Arr[Fin[n_boxes], T_coord], upper_ax: Arr[Fin[n_boxes], T_coord],
):
    """Compute one coordinate axis of leaf target bounding boxes on device."""
    for leaf in dfs_leaf_box_ids.dom:
        b = dfs_leaf_box_ids[leaf]
        rad = box_radii_by_box[b]
        if reordered_ax.dom[leaf].size > 0:
            lower_ax[b] = reduce_min(
                reordered_ax[leaf, q] for q in reordered_ax.dom[leaf]) - rad
            upper_ax[b] = reduce_max(
                reordered_ax[leaf, q] for q in reordered_ax.dom[leaf]) + rad

@kernel
def tree_level_accumulate_bbox_kernel(
    child_ids_level: Arr[Fin[n_level], Fin[n_children], Fin[n_boxes]],
    level_box_ids: Arr[Fin[n_level], Fin[n_boxes]],
    lower_in: Arr[Fin[dim], Fin[n_boxes], T_coord],
    upper_in: Arr[Fin[dim], Fin[n_boxes], T_coord],
    lower_out: Arr[Fin[dim], Fin[n_level], T_coord],
    upper_out: Arr[Fin[dim], Fin[n_level], T_coord],
    big_pos: T_coord, big_neg: T_coord,
):
    """Propagate target bounding boxes bottom-up across one tree level."""
    for ax in lower_out.dom:
        for i in lower_out.dom[ax]:
            b = level_box_ids[i]
            if child_ids_level.dom[i].size > 0:
                hk = reduce_sum(where(child_ids_level[i, c0] != 0, 1, 0)
                                for c0 in child_ids_level.dom[i])
                lo = reduce_min(
                    where(child_ids_level[i, c1] != 0,
                          lower_in[ax, child_ids_level[i, c1]], big_pos)
                    for c1 in child_ids_level.dom[i]
                )
                hi = reduce_max(
                    where(child_ids_level[i, c2] != 0,
                          upper_in[ax, child_ids_level[i, c2]], big_neg)
                    for c2 in child_ids_level.dom[i]
                )
                lower_out[ax, i] = where(hk > 0, lo, lower_in[ax, b])
                upper_out[ax, i] = where(hk > 0, hi, upper_in[ax, b])

def _s1d(kern: Any, loop_name: str):
    @lru_cache(maxsize=16)
    def _sched(transform_kind: str, wg_size: int = 128) -> Schedule:
        return parallel_1d(kern, getattr(kern, loop_name), transform_kind,
                           wg_size, allow_auto=False)
    _sched.__doc__ = f"Build a checked OpenCL schedule for ``{kern.term.name}``."
    return _sched

tree_remap_boxes_schedule = _s1d(tree_remap_boxes_kernel, "b")
tree_fill_parent_ids_schedule = _s1d(tree_fill_parent_ids_kernel, "e")
tree_level_accumulate_counts_schedule = _s1d(
    tree_level_accumulate_counts_kernel, "i"
)
tree_level_propagate_dfs_starts_schedule = _s1d(
    tree_level_propagate_dfs_starts_kernel, "i"
)
tree_scale_box_ranges_schedule = _s1d(tree_scale_box_ranges_kernel, "b")
tree_scatter_leaf_order_schedule = _s1d(tree_scatter_leaf_order_kernel, "old_leaf")
tree_build_leaf_perms_schedule = _s1d(tree_build_leaf_perms_kernel, "leaf")
tree_reorder_leaf_axis_schedule = _s1d(tree_reorder_leaf_axis_kernel, "leaf")
tree_leaf_radii_schedule = _s1d(tree_leaf_radii_kernel, "leaf")
tree_leaf_axis_bbox_schedule = _s1d(tree_leaf_axis_bbox_kernel, "leaf")

@lru_cache(maxsize=16)
def tree_level_accumulate_bbox_schedule(
    transform_kind: str, wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``tree_level_accumulate_bbox_kernel``."""
    k = tree_level_accumulate_bbox_kernel
    base = (Schedule(k, target="opencl").on_groups(k.ax, axis=1)
            if transform_kind == "gpu" else None)
    return parallel_1d(k, k.i, transform_kind, wg_size, base=base, allow_auto=False)

def _pad_axis1(q, src, aligned: int, wait_for=None):
    cl, cla = _require_pyopencl()
    rows, cols = int(src.shape[0]), int(src.shape[1])
    deps = collect_events(wait_for, src)
    if aligned == cols:
        return src, cl.enqueue_marker(q, wait_for=deps or None)
    out = cla.zeros(q, (rows, aligned), dtype=src.dtype)
    zd, isz = collect_events(deps, out), int(src.dtype.itemsize)
    rb = cols * isz
    cev = [cl.enqueue_copy(q, out.data, src.data, dst_offset=r * aligned * isz,
                           src_offset=r * cols * isz, byte_count=rb,
                           wait_for=zd or None) for r in range(rows)] if rb else []
    evt = cl.enqueue_marker(q, wait_for=cev or zd or None)
    attach_event(out, evt)
    return out, evt

def _bfs_ranges(starts: np.ndarray, *, rev: bool):
    nl = int(starts.size) - 1
    for lv in (range(nl - 2, -1, -1) if rev else range(1, nl)):
        if (l1 := int(starts[lv + 1])) > (l0 := int(starts[lv])):
            yield l0, l1, l1 - l0

def build_particle_tree_arrays_device(
    queue, *, old_child_ids_host, old_centers_host, old_levels_host,
    box_order_old_host, old_to_new_host, edge_children_host, edge_parents_host,
    bfs_level_starts_host, old_leaf_boxes_host, q_points_host, root_extent: float,
    box_id_dtype, box_level_dtype, coord_dtype, flag_dtype,
    leaf_flag: int, parent_flag: int, target_extent_factor: float = 0.0,
) -> dict[str, Any]:
    """Run all Loopty kernels for ``build_particle_tree_from_box_tree``."""
    cl, cla = _require_pyopencl()
    tf, wg = resolve_transform_kind(queue, "auto", wg_size=128)
    n_ch, n_b = map(int, old_child_ids_host.shape)
    dim, n_lv, n_pts = (int(old_centers_host.shape[0]),
                        int(old_leaf_boxes_host.size), int(q_points_host.shape[0]))
    n_q_pts, anb = n_pts // n_lv, ((n_b + 31) // 32) * 32
    bid_dt, blv_dt = np.dtype(box_id_dtype), np.dtype(box_level_dtype)
    crd_dt, flg_dt = np.dtype(coord_dtype), np.dtype(flag_dtype)
    pid_dt = np.dtype(np.int32) if bid_dt == np.dtype(np.int32) else bid_dt
    if n_b > int(np.iinfo(bid_dt).max) or n_pts > int(np.iinfo(pid_dt).max):
        raise OverflowError(f"count ({n_b} boxes, {n_pts} pts) exceeds {bid_dt}")
    fin_dt, cnt_dt = np.dtype(np.int32), np.dtype(np.int64)
    csz_i = int(cnt_dt.itemsize)

    def _cast(a, dt, w):
        attach_event(a, w)
        if np.dtype(a.dtype) == dt:
            return a
        cl.enqueue_barrier(queue, wait_for=[w])
        return a.with_queue(queue).astype(dt, queue=queue)

    def _up(a, dt):
        return cla.to_device(queue, np.ascontiguousarray(a, dtype=dt))

    def _emp(sh, dt):
        return cla.empty(queue, sh, dtype=dt)

    def _run(sc, deps=None, chk=(), **kw):
        lkw = {"wait_for": deps, "auto_events": False, **kw}
        if chk:
            lkw["checking_once"] = chk
        return sc.launch(queue, **lkw)

    nc_u, c_t = _emp((n_ch, n_b), fin_dt), _emp((n_b, n_ch), fin_dt)
    ncen_u, nlv_d = _emp((dim, n_b), crd_dt), _emp((n_b,), blv_dt)
    bflg_d, slv_d, bnch_d = (
        _emp((n_b,), flg_dt), _emp((n_b,), cnt_dt), _emp((n_b,), cnt_dt)
    )
    evt = _run(
        tree_remap_boxes_schedule(tf, wg),
        old_child_ids=_up(old_child_ids_host, fin_dt),
        old_centers=_up(old_centers_host, crd_dt),
        old_levels=_up(old_levels_host, blv_dt),
        box_order_old=_up(box_order_old_host, fin_dt),
        old_to_new=_up(old_to_new_host, fin_dt), new_child_ids=nc_u,
        new_child_ids_t=c_t, new_centers=ncen_u, new_levels=nlv_d,
        box_flags=bflg_d, subtree_leaves=slv_d, box_nonchild=bnch_d,
        n_q_points=int(n_q_pts), leaf_flag=int(leaf_flag),
        parent_flag=int(parent_flag),
    )
    bpar_d = cla.zeros(queue, (n_b,), dtype=fin_dt)
    if edge_children_host.size > 0:
        evt = _run(tree_fill_parent_ids_schedule(tf, wg),
                   collect_events([evt], bpar_d) or None,
                   edge_children=_up(edge_children_host, fin_dt),
                   edge_parents=_up(edge_parents_host, fin_dt),
                   box_parent_ids=bpar_d)
    def _sweep(sched, rev, dst, chk, make_kw, e):
        for l0, l1, nl in _bfs_ranges(bfs_level_starts_host, rev=rev):
            ol = _emp((nl,), cnt_dt)
            e = _run(sched, [e], chk, **make_kw(l0, l1, ol))
            e = cl.enqueue_copy(queue, dst.data, ol.data, dst_offset=l0 * csz_i,
                                src_offset=0, byte_count=nl * csz_i, wait_for=[e])
        return e

    evt = _sweep(tree_level_accumulate_counts_schedule(tf, wg), True, slv_d,
                 ("child_ids_level",), lambda l0, l1, ol: {
                     "child_ids_level": c_t[l0:l1], "subtree_leaves_in": slv_d,
                     "subtree_leaves_out": ol}, evt)
    bls_d = cla.zeros(queue, (n_b,), dtype=cnt_dt)
    evt = cl.enqueue_marker(queue, wait_for=collect_events([evt], bls_d))
    all_b = cla.to_device(queue, np.arange(n_b, dtype=fin_dt))
    evt = _sweep(tree_level_propagate_dfs_starts_schedule(tf, wg), False, bls_d,
                 ("child_ids_t", "level_box_ids", "parent_ids_level"),
                 lambda l0, l1, ol: {
                     "level_box_ids": all_b[l0:l1],
                     "parent_ids_level": bpar_d[l0:l1],
                     "child_ids_t": c_t, "subtree_leaves": slv_d,
                     "box_leaf_start_in": bls_d, "box_leaf_start_out": ol}, evt)
    bst_d, bcm_d = _emp((n_b,), cnt_dt), _emp((n_b,), cnt_dt)
    evt = _run(tree_scale_box_ranges_schedule(tf, wg), [evt], box_leaf_start=bls_d,
               subtree_leaves=slv_d, box_starts=bst_d, box_cumul=bcm_d,
               n_q_points=np.int64(n_q_pts))
    lnb_d = _up(old_to_new_host[old_leaf_boxes_host], fin_dt)
    lpos_2d, evt = gather_boxes(queue, bls_d.reshape(n_b, 1), lnb_d,
                                transform=tf, wait_for=[evt])
    lpos_d = _cast(lpos_2d.reshape(n_lv), fin_dt, evt)
    d2o_64, dlbid_d = _emp((n_lv,), cnt_dt), _emp((n_lv,), fin_dt)
    evt = _run(tree_scatter_leaf_order_schedule(tf, wg),
               collect_events([evt], lpos_d) or None, leaf_dfs_pos=lpos_d,
               leaf_new_box_ids=lnb_d, dfs_to_old_leaf=d2o_64,
               dfs_leaf_box_ids=dlbid_d)
    d2o_d = _cast(d2o_64, fin_dt, evt)
    pperm, iperm = _emp((n_lv, n_q_pts), cnt_dt), _emp((n_lv, n_q_pts), cnt_dt)
    evt = _run(tree_build_leaf_perms_schedule(tf, wg),
               collect_events([evt], d2o_d) or None, dfs_to_old_leaf=d2o_d,
               leaf_dfs_pos=lpos_d, particle_perm=pperm, inv_particle_perm=iperm,
               n_q_val=np.int64(n_q_pts))
    reorder_s, src_2d = tree_reorder_leaf_axis_schedule(tf, wg), []
    for ax in range(dim):
        q_ax = _up(q_points_host[:, ax].reshape(n_lv, n_q_pts), crd_dt)
        rax = _emp((n_lv, n_q_pts), crd_dt)
        evt = _run(reorder_s, collect_events([evt], q_ax, d2o_d) or None,
                   ("dfs_to_old_leaf",), q_points_ax=q_ax, dfs_to_old_leaf=d2o_d,
                   reordered_ax=rax)
        attach_event(rax, evt)
        src_2d.append(rax)
    tr_d = tmin_d = tmax_d = None
    if target_extent_factor:
        olv = np.asarray(old_levels_host, np.float64)[box_order_old_host]
        brad_d = _up(float(target_extent_factor) * float(root_extent)
                     * np.exp2(-olv), crd_dt)
        tr_2d = _emp((n_lv, n_q_pts), crd_dt)
        evt = _run(tree_leaf_radii_schedule(tf, wg),
                   collect_events([evt], brad_d) or None, dfs_leaf_box_ids=dlbid_d,
                   box_radii_by_box=brad_d, target_radii=tr_2d)
        lo_u, hi_u = cla.zeros(queue, (dim, n_b), crd_dt), cla.zeros(
            queue, (dim, n_b), crd_dt
        )
        lb_s = tree_leaf_axis_bbox_schedule(tf, wg)
        for ax in range(dim):
            evt = _run(lb_s, collect_events([evt], src_2d[ax], lo_u, hi_u) or None,
                       ("dfs_leaf_box_ids",), reordered_ax=src_2d[ax],
                       dfs_leaf_box_ids=dlbid_d, box_radii_by_box=brad_d,
                       lower_ax=lo_u[ax], upper_ax=hi_u[ax])
        csz, bb_s = int(crd_dt.itemsize), tree_level_accumulate_bbox_schedule(tf, wg)
        big = float(np.finfo(crd_dt).max)
        for l0, l1, nl in _bfs_ranges(bfs_level_starts_host, rev=True):
            lo_l, hi_l = _emp((dim, nl), crd_dt), _emp((dim, nl), crd_dt)
            evt = _run(bb_s, [evt], ("child_ids_level", "level_box_ids"),
                       child_ids_level=c_t[l0:l1], level_box_ids=all_b[l0:l1],
                       lower_in=lo_u, upper_in=hi_u, lower_out=lo_l, upper_out=hi_l,
                       big_pos=big, big_neg=-big)
            evt = cl.enqueue_marker(queue, wait_for=[
                cl.enqueue_copy(queue, dst.data, src.data,
                                dst_offset=(ax * n_b + l0) * csz,
                                src_offset=(ax * nl) * csz, byte_count=nl * csz,
                                wait_for=[evt])
                for ax in range(dim) for dst, src in ((lo_u, lo_l), (hi_u, hi_l))
            ])
        tr_d = tr_2d.reshape(n_pts)
        attach_event(tr_d, evt)
        tmin_d, evt = _pad_axis1(queue, lo_u, anb, [evt])
        tmax_d, evt = _pad_axis1(queue, hi_u, anb, [evt])
    bcen_d, evt = _pad_axis1(queue, ncen_u, anb, [evt])
    bcid_d, evt = _pad_axis1(queue, _cast(nc_u, bid_dt, evt), anb, [evt])
    src_d = [a.reshape(n_pts) for a in src_2d]
    for a in (*src_d, nlv_d, bflg_d):
        attach_event(a, evt)
    return {
        "box_centers": bcen_d, "box_parent_ids": _cast(bpar_d, bid_dt, evt),
        "box_child_ids": bcid_d, "box_levels": nlv_d, "box_flags": bflg_d,
        "sources": src_d,
        "user_source_ids": _cast(pperm.reshape(n_pts), pid_dt, evt),
        "sorted_target_ids": _cast(iperm.reshape(n_pts), pid_dt, evt),
        "box_starts": _cast(bst_d, bid_dt, evt),
        "box_nonchild": _cast(bnch_d, bid_dt, evt),
        "box_cumul": _cast(bcm_d, bid_dt, evt), "target_radii": tr_d,
        "target_min": tmin_d, "target_max": tmax_d, "aligned_nboxes": anb,
    }

__all__ = [  # noqa: PLE0604
    "build_particle_tree_arrays_device",
    *(f"tree_{n}_{s}" for n in (
        "build_leaf_perms", "fill_parent_ids", "leaf_axis_bbox", "leaf_radii",
        "level_accumulate_bbox", "level_accumulate_counts",
        "level_propagate_dfs_starts", "remap_boxes", "reorder_leaf_axis",
        "scale_box_ranges", "scatter_leaf_order",
    ) for s in ("kernel", "schedule")),
]
