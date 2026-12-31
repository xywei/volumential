# SPDX-License-Identifier: MIT
"""Free-form box-to-point volume potential interpolation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from loopty import Rows

from volumential._runtime.device import resolve_transform_kind, to_device, to_host
from volumential._runtime.tensor_ops import (
    count_out_of_range,
    expand_csr_row_ids,
    gather_boxes,
    scatter_boxes,
)
from volumential.mesh.interpolation._helpers import (
    _is_cl_array,
    _prepare_box_centers_device,
    _require_boxtree_actx_cls,
    _require_pyopencl,
    _stack_axis_arrays_device,
)
from volumential.mesh.interpolation._kernels import (
    box_extents_from_levels_schedule,
    box_mode_invert_schedule,
    box_mode_match_schedule,
    build_box_slot_idx_schedule,
    build_tbox_slot_idx_schedule,
    remap_box_pot_idx_schedule,
    volume_interp_pair_schedule,
    volume_interp_reduce_schedule,
)
from volumential.mesh.lagrange import barycentric_lagrange_weights


def _ensure_interpolation_target_coverage(mult, queue):
    if queue is not None and _is_cl_array(mult):
        if int(mult.size) == 0:
            return
        hi = (1 << 31) if np.dtype(mult.dtype) == np.int32 else (1 << 63) - 1
        nm = count_out_of_range(queue, mult, 1, hi)
    elif mult is None or int(np.size(mult)) == 0:
        nm = 0
    else:
        nm = int(np.count_nonzero(to_host(queue, mult) <= 0))
    if nm > 0:
        raise ValueError(
            f"interpolation did not cover all targets "
            f"({nm} targets missed by interpolation lookup)"
        )

def _compute_interpolation_lookup_tol(tree, tol=1e-12):
    ext = float(abs(getattr(tree, "root_extent", 1.0)))
    ext = 1.0 if (not np.isfinite(ext) or ext == 0.0) else ext
    t = max(float(tol), 64.0 * np.finfo(np.dtype(tree.coord_dtype)).eps * ext)
    cap = 0.25 * ext / (1 << max(int(getattr(tree, "nlevels", 1)) - 1, 0))
    return min(t, cap) if cap > 0 else t

def compute_barycentric_lagrange_params(q_order):
    """1D Gauss-Legendre nodes on ``[0, 1]`` and barycentric Lagrange weights."""
    pts = np.asarray(
        (np.polynomial.legendre.leggauss(q_order)[0] + 1.0) * 0.5, np.float64
    )
    w = np.ones(1, np.float64) if q_order == 1 else barycentric_lagrange_weights(pts)
    return pts, w

def _read_scalar_at(arr, idx: int, queue):
    return (
        arr[idx : idx + 1].get(queue)[0]
        if queue is not None and _is_cl_array(arr) else to_host(queue, arr)[idx]
    )

def _default_match_tol(ip_dt, src_dts, match_tol) -> float:
    if match_tol is not None:
        return float(match_tol)
    c = np.result_type(ip_dt, *src_dts)
    return (
        max(1e-12, 32 * float(np.finfo(c).eps))
        if np.issubdtype(c, np.floating) else 1e-12
    )

def _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue):
    tb = getattr(traversal, "target_boxes", None)
    if tb is None:
        return None
    if _is_cl_array(tb):
        if int(tb.size) == 0:
            return None
        bid = int(_read_scalar_at(tb, 0, queue))
    else:
        tbh = to_host(queue, tb)
        if tbh.size == 0:
            return None
        bid = int(tbh[0])
    st = int(_read_scalar_at(tree.box_target_starts, bid, queue))
    cnt = int(_read_scalar_at(tree.box_target_counts_cumul, bid, queue))
    if cnt < q_order**tree.dimensions:
        return None
    ext = float(tree.root_extent) * (
        0.5 ** int(_read_scalar_at(tree.box_levels, bid, queue))
    )
    bc, tx = tree.box_centers, tree.targets[0]
    cx = float(
        (bc[:, bid].get(queue)[0] if bc.flags.f_contiguous
         else bc[0, bid : bid + 1].get(queue)[0])
        if queue is not None and _is_cl_array(bc) else to_host(queue, bc)[0, bid]
    )
    xb = (
        tx[st : st + cnt].get(queue) if queue is not None and _is_cl_array(tx)
        else to_host(queue, tx)[st : st + cnt]
    )
    pts = np.sort(np.unique(np.round((xb - cx) / ext + 0.5, decimals=14)))
    return pts if len(pts) == q_order else None

def _build_box_mode_to_source_ids_host(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    if traversal.target_boxes is None:
        return None
    if len(tboxes := to_host(queue, traversal.target_boxes)) == 0:
        return None
    starts = to_host(queue, tree.box_target_starts)
    counts = to_host(queue, tree.box_target_counts_cumul)
    levels = to_host(queue, tree.box_levels)
    centers = to_host(queue, tree.box_centers)
    srcs = [to_host(queue, tree.sources[ax]) for ax in range(tree.dimensions)]
    em = q_order**tree.dimensions
    m2s = np.arange(len(srcs[0]), dtype=np.int32)
    tol = _default_match_tol(
        interp_points_1d.dtype, [c.dtype for c in srcs], match_tol
    )
    for bid in map(int, tboxes):
        st, cnt = int(starts[bid]), int(counts[bid])
        if cnt != em:
            continue
        ext = float(tree.root_extent) * (0.5 ** int(levels[bid]))
        mids = np.zeros(cnt, dtype=np.int32)
        for ax in range(tree.dimensions):
            tplt = (srcs[ax][st : st + cnt] - float(centers[ax, bid])) / ext + 0.5
            dist = np.abs(tplt[:, None] - interp_points_1d[None, :])
            if (md := float(np.max(np.min(dist, axis=1)))) > tol:
                raise ValueError(
                    f"could not build mode-to-source ids for box {bid}: "
                    f"unmatched_interp_node (max_dist={md:.3e}, tol={tol:.3e})"
                )
            mids = mids * q_order + np.argmin(dist, axis=1).astype(np.int32)
        if len(np.unique(mids)) != em:
            raise ValueError(
                f"could not build mode-to-source ids for box {bid}: "
                "duplicate_mode_ids"
            )
        m2s[st + mids] = np.arange(st, st + cnt, dtype=np.int32)
    return _require_pyopencl()[1].to_device(queue, m2s)

def _build_box_mode_to_source_ids(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    if (tb_raw := getattr(traversal, "target_boxes", None)) is None:
        return None
    dim = int(tree.dimensions)
    if (
        queue is None or dim not in (1, 2, 3)
        or not _is_cl_array(tree.sources[0]) or not _is_cl_array(tb_raw)
    ):
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )
    _, cla = _require_pyopencl()
    if (ntb := int(tb_raw.size)) == 0:
        return None
    nsrcs, q_order, em = len(tree.sources[0]), int(q_order), int(q_order) ** dim
    ipts = np.ascontiguousarray(interp_points_1d, dtype=np.float64)
    tol = _default_match_tol(
        ipts.dtype, [c.dtype for c in tree.sources[:dim]], match_tol
    )
    tb_d = to_device(queue, tb_raw, dtype=np.int32, contiguous=True)
    blv_d = to_device(queue, tree.box_levels, contiguous=True)
    cdt = np.dtype(np.result_type(tree.sources[0].dtype, tree.box_centers.dtype))
    tbv = cla.empty(queue, (ntb,), np.int32)
    tbs = cla.empty(queue, (ntb, em), np.int32)
    tf, wg = resolve_transform_kind(queue)
    build_tbox_slot_idx_schedule(tf, wg).launch(
        queue, auto_events=True, checking_once=("target_boxes",), target_boxes=tb_d,
        box_starts=to_device(
            queue, tree.box_target_starts, dtype=np.int32, contiguous=True
        ),
        box_counts=to_device(queue, tree.box_target_counts_cumul, contiguous=True),
        n_sources=np.int32(nsrcs),
        mode_offsets=cla.arange(queue, em, dtype=np.int32),
        tbox_valid=tbv, tbox_slot_idx=tbs,
    )
    bmids, bunm = (
        cla.empty(queue, (ntb, em), np.int64), cla.empty(queue, (ntb, em), np.int64)
    )
    box_mode_match_schedule(dim, tf, wg).launch(
        queue, auto_events=True, checking_once=("target_boxes", "tbox_slot_idx"),
        target_boxes=tb_d,
        box_centers=_prepare_box_centers_device(
            queue, tree.box_centers, dim, int(blv_d.size), cdt
        ),
        box_levels=blv_d,
        src_coords=_stack_axis_arrays_device(queue, tree.sources[:dim], cdt),
        tbox_valid=tbv, tbox_slot_idx=tbs,
        interp_points_1d=to_device(queue, ipts, dtype=np.float64),
        root_extent=np.float64(tree.root_extent), tol=np.float64(tol),
        box_mode_ids=bmids, box_unmatched=bunm,
    )
    if count_out_of_range(queue, bunm.ravel(), 0, 1) > 0:
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )
    bmcnt, inv_s = (
        cla.empty(queue, (ntb, em), np.int64), cla.empty(queue, (ntb, em), np.int64)
    )
    box_mode_invert_schedule(tf, wg).launch(
        queue, auto_events=True, checking_once=("box_mode_ids",), tbox_valid=tbv,
        box_mode_ids=bmids.astype(np.int32, queue=queue), tbox_slot_idx=tbs,
        box_mode_counts=bmcnt, inv_src_slot=inv_s,
    )
    if count_out_of_range(queue, bmcnt.ravel(), 1, 2) > 0:
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )
    m2s, ninv = cla.arange(queue, nsrcs, dtype=np.int32), count_out_of_range(
        queue, tbv, 1, 2
    )
    inv32 = inv_s.astype(np.int32, queue=queue)
    if ninv == 0:
        scatter_boxes(queue, inv32.ravel(), tbs.ravel(), m2s, accumulate=False)
    elif ninv < ntb:
        vr = cla.to_device(
            queue, np.flatnonzero(tbv.get(queue) != 0).astype(np.int32)
        )
        vs, es = gather_boxes(queue, tbs, vr)
        vv, ev = gather_boxes(queue, inv32, vr)
        scatter_boxes(
            queue, vv.ravel(), vs.ravel(), m2s, accumulate=False, wait_for=[es, ev]
        )
    return m2s

@lru_cache(maxsize=32)
def _mode_axis_table(dim: int, q_order: int) -> np.ndarray:
    nm = int(q_order) ** int(dim)
    rem, axes = np.arange(nm, dtype=np.int32), np.empty((int(dim), nm), np.int32)
    for ax in range(int(dim) - 1, -1, -1):
        axes[ax], rem = rem % int(q_order), rem // int(q_order)
    return np.ascontiguousarray(axes)


def interpolate_volume_potential(
    target_points, traversal, wrangler, potential,
    potential_in_tree_order=False, target_radii=None, **kwargs,
):
    """Interpolate a box-mesh volume potential onto arbitrary *target_points*."""
    if wrangler is not None:
        dim = next(iter(wrangler.near_field_table.values()))[0].dim
        tree = wrangler.tree
        q = getattr(potential, "queue", None) or wrangler.queue
        q_order, dtype = wrangler.quad_order, wrangler.dtype
    else:
        dim, tree, q = kwargs["dim"], kwargs["tree"], kwargs["queue"]
        q_order, dtype = kwargs["q_order"], kwargs["dtype"]
    dim, q_order = int(dim), int(q_order)
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"unsupported dimension {dim}")
    _, cla = _require_pyopencl()
    n_pts = len(target_points[0])
    if hasattr(tree, "to_device") and not _is_cl_array(tree.box_centers):
        tree = tree.to_device(q)
    if (
        hasattr(traversal, "to_device") and hasattr(traversal, "target_boxes")
        and not _is_cl_array(traversal.target_boxes)
    ):
        traversal = traversal.to_device(q)
    assert dim == len(target_points)
    if bad := [k for k in (
        "lbl_lookup", "balls_near_box_starts",
        "balls_near_box_lists", "use_numpy_interpolation",
    ) if k in kwargs]:
        raise TypeError(
            "interpolate_volume_potential no longer accepts legacy interpolation "
            f"arguments: {', '.join(sorted(bad))}"
        )
    starts = kwargs.get("leaves_near_ball_starts")
    lists = kwargs.get("leaves_near_ball_lists")
    if (starts is None) != (lists is None):
        raise ValueError(
            "leaves_near_ball_starts and leaves_near_ball_lists "
            "must be provided together"
        )
    odt = np.dtype(dtype)
    if n_pts == 0:
        return cla.zeros(q, 0, dtype=odt)
    if starts is None:
        from boxtree.area_query import AreaQueryBuilder

        actx = _require_boxtree_actx_cls()(q)
        if target_radii is None:
            tol = _compute_interpolation_lookup_tol(tree)
            target_radii = cla.to_device(
                q, np.full(n_pts, tol, dtype=np.dtype(tree.coord_dtype))
            )
        aq, evt = AreaQueryBuilder(actx)(actx, tree, target_points, target_radii)
        if evt is not None:
            evt.wait()
        starts, lists = aq.leaves_near_ball_starts, aq.leaves_near_ball_lists
    st_i = to_device(q, starts, dtype=np.int32, contiguous=True)
    ls_i = to_device(q, lists, dtype=np.int32, contiguous=True)
    n_pairs = int(ls_i.size)
    i1d = _infer_tree_local_interp_points_1d(tree, traversal, q_order, q)
    if i1d is None:
        blp_h, blw_h = compute_barycentric_lagrange_params(q_order)
    else:
        blp_h = np.asarray(i1d, np.float64)
        blw_h = np.ones(1, np.float64) if len(blp_h) == 1 else (
            barycentric_lagrange_weights(blp_h)
        )
    m2s = (
        _build_box_mode_to_source_ids(
            tree, traversal, q_order, blp_h, q,
            match_tol=kwargs.pop("mode_to_source_match_tol", None),
        ) if kwargs.pop("use_mode_to_source_ids", False) else None
    )
    nm, blv_d = q_order**dim, to_device(q, tree.box_levels, contiguous=True)
    nb, nsrcs = int(blv_d.size), len(tree.sources[0])
    tf, wg = resolve_transform_kind(q)
    bv_d, bp_d = cla.empty(q, (nb,), np.int32), cla.empty(q, (nb, nm), np.int32)
    build_box_slot_idx_schedule(tf, wg).launch(
        q, auto_events=True,
        box_starts=to_device(
            q, tree.box_target_starts, dtype=np.int32, contiguous=True
        ),
        box_counts=to_device(q, tree.box_target_counts_cumul, contiguous=True),
        n_sources=np.int32(nsrcs), mode_offsets=cla.arange(q, nm, dtype=np.int32),
        box_valid=bv_d, box_slot_idx=bp_d,
    )
    if n_pairs == 0 or count_out_of_range(q, bv_d, 1, 2) == nb:
        _ensure_interpolation_target_coverage(np.zeros(n_pts, dtype=np.int32), q)
        return cla.zeros(q, n_pts, dtype=odt)
    rem_s = remap_box_pot_idx_schedule(tf, wg)
    for tbl in (m2s, None if potential_in_tree_order else tree.user_source_ids):
        if tbl is not None:
            rem = cla.empty(q, (nb, nm), dtype=np.int32)
            rem_s.launch(
                q, auto_events=True, checking_once=("in_idx",), box_valid=bv_d,
                in_idx=bp_d,
                table=to_device(q, tbl, dtype=np.int32, contiguous=True),
                out_idx=rem,
            )
            bp_d = rem
    cdt = np.dtype(np.result_type(target_points[0].dtype, tree.box_centers.dtype))
    pot_d = to_device(q, potential, contiguous=True)
    ptpid, _ = expand_csr_row_ids(q, st_i, n_pairs)
    pval = cla.empty(
        q, n_pairs, dtype=np.dtype(np.result_type(pot_d.dtype, np.float64))
    )
    pvld, bext = cla.empty(q, n_pairs, np.int32), cla.empty(q, (nb,), np.float64)
    box_extents_from_levels_schedule(tf, wg).launch(
        q, auto_events=True, box_levels=blv_d,
        root_extent=np.float64(tree.root_extent), out=bext,
    )
    volume_interp_pair_schedule(dim, tf, wg).launch(
        q, auto_events=True,
        checking_once=("box_pot_idx", "mode_axis", "pair_tpid", "pair_box"),
        target_coords=_stack_axis_arrays_device(q, target_points, cdt),
        box_centers=_prepare_box_centers_device(q, tree.box_centers, dim, nb, cdt),
        box_extents=bext, box_valid=bv_d, box_pot_idx=bp_d,
        mode_axis=to_device(q, _mode_axis_table(dim, q_order)),
        blpoints=to_device(q, blp_h), blweights=to_device(q, blw_h),
        potential=pot_d, pair_tpid=ptpid, pair_box=ls_i,
        pair_val=pval, pair_valid=pvld,
    )
    p_out, mult = cla.empty(q, n_pts, odt), cla.empty(q, n_pts, np.int32)
    volume_interp_reduce_schedule(tf, wg).launch(
        q, auto_events=True, checking_once=("pair_val", "pair_valid"),
        pair_val=Rows(pval, offsets=st_i), pair_valid=Rows(pvld, offsets=st_i),
        p_out=p_out, multiplicity=mult,
    )
    _ensure_interpolation_target_coverage(mult, q)
    return p_out
