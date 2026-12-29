# SPDX-License-Identifier: MIT
"""Free-form box-to-point volume potential interpolation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from loopty import Rows

import pyopencl as cl
import pyopencl.array as cla
from boxtree.array_context import (
    PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
)

from volumential._runtime.device import resolve_transform_kind, to_device, to_host
from volumential._runtime.tensor_ops import (
    count_out_of_range,
    expand_csr_row_ids,
    scatter_boxes,
)
from volumential.mesh.interpolation._helpers import (
    _prepare_box_centers_device,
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


def _ensure_interpolation_target_coverage(multiplicity, queue):
    """Raise ``ValueError`` if any target has non-positive multiplicity."""
    if queue is not None and isinstance(multiplicity, cla.Array):
        if int(multiplicity.size) == 0:
            return
        hi = (
            (1 << 31)
            if np.dtype(multiplicity.dtype) == np.int32
            else ((1 << 63) - 1)
        )
        n_missing = count_out_of_range(queue, multiplicity, 1, hi)
    elif multiplicity is None or int(np.size(multiplicity)) == 0:
        # Nothing to check, and no host copy for it.
        n_missing = 0
    else:
        host = to_host(queue, multiplicity)
        n_missing = int(np.count_nonzero(host <= 0))
    if n_missing > 0:
        raise ValueError(
            "interpolation did not cover all targets "
            f"({n_missing} targets missed by interpolation lookup)"
        )


def _compute_interpolation_lookup_tol(tree, tol=1e-12):
    coord_dtype = np.dtype(tree.coord_dtype)
    root_extent = float(abs(getattr(tree, "root_extent", 1.0)))
    if not np.isfinite(root_extent) or root_extent == 0.0:
        root_extent = 1.0
    tol = max(float(tol), 64.0 * np.finfo(coord_dtype).eps * root_extent)
    leaf_diam_cap = (
        0.25 * root_extent / (1 << max(int(getattr(tree, "nlevels", 1)) - 1, 0))
    )
    return min(tol, leaf_diam_cap) if leaf_diam_cap > 0 else tol


def compute_barycentric_lagrange_params(q_order):
    """1D Gauss-Legendre nodes on ``[0, 1]`` and barycentric Lagrange weights."""
    pts = np.asarray(
        (np.polynomial.legendre.leggauss(q_order)[0] + 1.0) * 0.5,
        dtype=np.float64,
    )
    if q_order == 1:
        return pts, np.ones(1, dtype=np.float64)
    return pts, barycentric_lagrange_weights(pts)


def _read_scalar_at(arr, idx: int, queue):
    """Read a single scalar element ``arr[idx]`` from a device or host array."""
    if queue is not None and isinstance(arr, cla.Array):
        return arr[idx : idx + 1].get(queue)[0]
    return to_host(queue, arr)[idx]


def _default_match_tol(interp_pts_dtype, src_dtypes, match_tol) -> float:
    """Return tolerance for matching box particles to 1D reference nodes."""
    if match_tol is not None:
        return float(match_tol)
    common = np.result_type(interp_pts_dtype, *src_dtypes)
    if np.issubdtype(common, np.floating):
        return max(1e-12, 32 * float(np.finfo(common).eps))
    return 1e-12


def _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue):
    """Infer 1D reference nodes inside a leaf box from tree geometry."""
    tboxes = getattr(traversal, "target_boxes", None)
    if tboxes is None:
        return None
    if isinstance(tboxes, cla.Array):
        if int(tboxes.size) == 0:
            return None
        box_id = int(_read_scalar_at(tboxes, 0, queue))
    else:
        tb_host = to_host(queue, tboxes)
        if tb_host.size == 0:
            return None
        box_id = int(tb_host[0])

    start = int(_read_scalar_at(tree.box_target_starts, box_id, queue))
    count = int(_read_scalar_at(tree.box_target_counts_cumul, box_id, queue))
    if count < q_order**tree.dimensions:
        return None
    extent = float(tree.root_extent) * (
        0.5 ** int(_read_scalar_at(tree.box_levels, box_id, queue))
    )
    bc = tree.box_centers
    if queue is not None and isinstance(bc, cla.Array):
        center_x = float(
            bc[:, box_id].get(queue)[0]
            if bc.flags.f_contiguous
            else bc[0, box_id : box_id + 1].get(queue)[0]
        )
    else:
        center_x = float(to_host(queue, bc)[0, box_id])
    tx = tree.targets[0]
    x_box = (
        tx[start : start + count].get(queue)
        if queue is not None and isinstance(tx, cla.Array)
        else to_host(queue, tx)[start : start + count]
    )
    pts = np.sort(
        np.unique(np.round((x_box - center_x) / extent + 0.5, decimals=14))
    )
    return pts if len(pts) == q_order else None


def _build_box_mode_to_source_ids_host(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    """Host reference path (and error-diagnostic fallback) for mode mapping."""
    if traversal.target_boxes is None:
        return None
    target_boxes = to_host(queue, traversal.target_boxes)
    if len(target_boxes) == 0:
        return None

    starts = to_host(queue, tree.box_target_starts)
    counts = to_host(queue, tree.box_target_counts_cumul)
    levels = to_host(queue, tree.box_levels)
    centers = to_host(queue, tree.box_centers)
    src_coords = [
        to_host(queue, tree.sources[ax]) for ax in range(tree.dimensions)
    ]

    expected_modes = q_order**tree.dimensions
    mode_to_source = np.arange(len(src_coords[0]), dtype=np.int32)
    tol = _default_match_tol(
        interp_points_1d.dtype, [c.dtype for c in src_coords], match_tol
    )

    for box_id in map(int, target_boxes):
        start, count = int(starts[box_id]), int(counts[box_id])
        if count != expected_modes:
            continue
        extent = float(tree.root_extent) * (0.5 ** int(levels[box_id]))
        axis_ids = []
        for ax in range(tree.dimensions):
            tplt = (
                src_coords[ax][start : start + count] - float(centers[ax, box_id])
            ) / extent + 0.5
            dist = np.abs(tplt[:, None] - interp_points_1d[None, :])
            ids = np.argmin(dist, axis=1)
            max_dist = float(np.max(np.min(dist, axis=1)))
            if max_dist > tol:
                raise ValueError(
                    f"could not build mode-to-source ids for box {box_id}: "
                    f"unmatched_interp_node (max_dist={max_dist:.3e}, "
                    f"tol={tol:.3e})"
                )
            axis_ids.append(ids)

        mode_ids = axis_ids[0].astype(np.int32)
        for ax in range(1, tree.dimensions):
            mode_ids = mode_ids * q_order + axis_ids[ax]
        if len(np.unique(mode_ids)) != expected_modes:
            raise ValueError(
                f"could not build mode-to-source ids for box {box_id}: "
                "duplicate_mode_ids"
            )
        mode_to_source[start + mode_ids] = np.arange(
            start, start + count, dtype=np.int32
        )

    return cl.array.to_device(queue, mode_to_source)


def _build_box_mode_to_source_ids(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    """Map per-box lexicographic mode ids to source indices in tree order."""
    tboxes_raw = getattr(traversal, "target_boxes", None)
    if tboxes_raw is None:
        return None
    dim = int(tree.dimensions)
    if (
        queue is None
        or dim not in (1, 2, 3)
        or not isinstance(tree.sources[0], cla.Array)
        or not isinstance(tboxes_raw, cla.Array)
    ):
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )
    if int(tboxes_raw.size) == 0:
        return None

    n_sources, q_order = len(tree.sources[0]), int(q_order)
    expected_modes = q_order**dim
    interp_pts_arr = np.ascontiguousarray(interp_points_1d, dtype=np.float64)
    tol = _default_match_tol(
        interp_pts_arr.dtype, [c.dtype for c in tree.sources[:dim]], match_tol
    )

    n_tboxes = int(tboxes_raw.size)
    target_boxes_dev = to_device(queue, tboxes_raw, dtype=np.int32, contiguous=True)
    box_starts_dev = to_device(
        queue, tree.box_target_starts, dtype=np.int32, contiguous=True
    )
    box_counts_dev = to_device(
        queue, tree.box_target_counts_cumul, contiguous=True
    )
    box_levels_dev = to_device(queue, tree.box_levels, contiguous=True)
    coord_dtype = np.dtype(
        np.result_type(tree.sources[0].dtype, tree.box_centers.dtype)
    )
    n_boxes = int(box_levels_dev.size)
    box_centers_dev = _prepare_box_centers_device(
        queue, tree.box_centers, dim, n_boxes, coord_dtype
    )
    src_coords_dev = _stack_axis_arrays_device(
        queue, tree.sources[:dim], coord_dtype
    )
    interp_pts_dev = to_device(queue, interp_pts_arr, dtype=np.float64)
    mode_offsets_dev = cla.arange(queue, expected_modes, dtype=np.int32)

    tbox_valid_dev = cla.empty(queue, (n_tboxes,), dtype=np.int32)
    tbox_slot_idx_dev = cla.empty(
        queue, (n_tboxes, expected_modes), dtype=np.int32
    )
    tf, wg_size = resolve_transform_kind(queue)
    build_tbox_slot_idx_schedule(tf, wg_size).launch(
        queue,
        auto_events=True,
        checking_once=("target_boxes",),
        target_boxes=target_boxes_dev,
        box_starts=box_starts_dev,
        box_counts=box_counts_dev,
        n_sources=np.int32(n_sources),
        mode_offsets=mode_offsets_dev,
        tbox_valid=tbox_valid_dev,
        tbox_slot_idx=tbox_slot_idx_dev,
    )

    box_mode_ids_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int64)
    box_unmatched_dev = cla.empty(
        queue, (n_tboxes, expected_modes), dtype=np.int64
    )
    box_mode_match_schedule(dim, tf, wg_size).launch(
        queue,
        auto_events=True,
        checking_once=("target_boxes", "tbox_slot_idx"),
        target_boxes=target_boxes_dev,
        box_centers=box_centers_dev,
        box_levels=box_levels_dev,
        src_coords=src_coords_dev,
        tbox_valid=tbox_valid_dev,
        tbox_slot_idx=tbox_slot_idx_dev,
        interp_points_1d=interp_pts_dev,
        root_extent=np.float64(tree.root_extent),
        tol=np.float64(tol),
        box_mode_ids=box_mode_ids_dev,
        box_unmatched=box_unmatched_dev,
    )
    if count_out_of_range(queue, box_unmatched_dev.ravel(), 0, 1) > 0:
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )

    box_mode_counts_dev = cla.empty(
        queue, (n_tboxes, expected_modes), dtype=np.int64
    )
    inv_src_slot_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int64)
    box_mode_invert_schedule(tf, wg_size).launch(
        queue,
        auto_events=True,
        checking_once=("box_mode_ids",),
        tbox_valid=tbox_valid_dev,
        box_mode_ids=box_mode_ids_dev.astype(np.int32, queue=queue),
        tbox_slot_idx=tbox_slot_idx_dev,
        box_mode_counts=box_mode_counts_dev,
        inv_src_slot=inv_src_slot_dev,
    )
    if count_out_of_range(queue, box_mode_counts_dev.ravel(), 1, 2) > 0:
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )

    mode_to_source_dev = cla.arange(queue, n_sources, dtype=np.int32)
    n_invalid = count_out_of_range(queue, tbox_valid_dev, 1, 2)
    inv_src_i32 = inv_src_slot_dev.astype(np.int32, queue=queue)
    if n_invalid == 0:
        scatter_boxes(
            queue,
            inv_src_i32.ravel(),
            tbox_slot_idx_dev.ravel(),
            mode_to_source_dev,
            accumulate=False,
        )
    elif n_invalid < n_tboxes:
        valid_rows_dev = cla.to_device(
            queue, np.flatnonzero(tbox_valid_dev.get(queue) != 0).astype(np.int32)
        )
        from volumential._runtime.tensor_ops import gather_boxes

        valid_slots, evt_s = gather_boxes(queue, tbox_slot_idx_dev, valid_rows_dev)
        valid_vals, evt_v = gather_boxes(queue, inv_src_i32, valid_rows_dev)
        scatter_boxes(
            queue,
            valid_vals.ravel(),
            valid_slots.ravel(),
            mode_to_source_dev,
            accumulate=False,
            wait_for=[evt_s, evt_v],
        )
    return mode_to_source_dev


@lru_cache(maxsize=32)
def _mode_axis_table(dim: int, q_order: int) -> np.ndarray:
    """Return ``(dim, q_order**dim)`` int32 per-axis 1D indices."""
    n_modes = int(q_order) ** int(dim)
    mids = np.arange(n_modes, dtype=np.int32)
    axes = np.empty((int(dim), n_modes), dtype=np.int32)
    rem = mids
    for ax in range(int(dim) - 1, -1, -1):
        axes[ax] = rem % int(q_order)
        rem = rem // int(q_order)
    return np.ascontiguousarray(axes)


def interpolate_volume_potential(
    target_points,
    traversal,
    wrangler,
    potential,
    potential_in_tree_order=False,
    target_radii=None,
    **kwargs,
):
    """Interpolate a box-mesh volume potential onto arbitrary *target_points*."""
    if wrangler is not None:
        dim = next(iter(wrangler.near_field_table.values()))[0].dim
        tree = wrangler.tree
        queue = getattr(potential, "queue", None) or wrangler.queue
        q_order = wrangler.quad_order
        dtype = wrangler.dtype
    else:
        dim, tree, queue = kwargs["dim"], kwargs["tree"], kwargs["queue"]
        q_order, dtype = kwargs["q_order"], kwargs["dtype"]

    dim = int(dim)
    q_order = int(q_order)
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"unsupported dimension {dim}")

    n_points = len(target_points[0])
    if hasattr(tree, "to_device") and not isinstance(
        tree.box_centers, cl.array.Array
    ):
        tree = tree.to_device(queue)
    if (
        hasattr(traversal, "to_device")
        and hasattr(traversal, "target_boxes")
        and not isinstance(traversal.target_boxes, cl.array.Array)
    ):
        traversal = traversal.to_device(queue)
    assert dim == len(target_points)

    deprecated = [
        k
        for k in (
            "lbl_lookup",
            "balls_near_box_starts",
            "balls_near_box_lists",
            "use_numpy_interpolation",
        )
        if k in kwargs
    ]
    if deprecated:
        raise TypeError(
            "interpolate_volume_potential no longer accepts legacy interpolation "
            f"arguments: {', '.join(sorted(deprecated))}"
        )

    starts = kwargs.get("leaves_near_ball_starts")
    lists = kwargs.get("leaves_near_ball_lists")
    if (starts is None) != (lists is None):
        raise ValueError(
            "leaves_near_ball_starts and leaves_near_ball_lists must be "
            "provided together"
        )

    output_dtype = np.dtype(dtype)
    if n_points == 0:
        return cla.zeros(queue, 0, dtype=output_dtype)

    evt = None
    if starts is None:
        from boxtree.area_query import AreaQueryBuilder

        actx = BoxtreePyOpenCLArrayContext(queue)
        if target_radii is None:
            tol = _compute_interpolation_lookup_tol(tree)
            target_radii = cl.array.to_device(
                queue, np.full(n_points, tol, dtype=np.dtype(tree.coord_dtype))
            )
        area_query, evt = AreaQueryBuilder(actx)(
            actx, tree, target_points, target_radii
        )
        starts = area_query.leaves_near_ball_starts
        lists = area_query.leaves_near_ball_lists

    if evt is not None:
        evt.wait()

    starts_i32_dev = to_device(queue, starts, dtype=np.int32, contiguous=True)
    lists_i32_dev = to_device(queue, lists, dtype=np.int32, contiguous=True)
    n_pairs = int(lists_i32_dev.size)

    interp_1d = _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue)
    if interp_1d is None:
        blpoints_host, blweights_host = compute_barycentric_lagrange_params(q_order)
    else:
        blpoints_host = np.asarray(interp_1d, dtype=np.float64)
        blweights_host = (
            np.ones(1, dtype=np.float64)
            if len(blpoints_host) == 1
            else barycentric_lagrange_weights(blpoints_host)
        )

    mode_to_source_ids = None
    if kwargs.pop("use_mode_to_source_ids", False):
        mode_to_source_ids = _build_box_mode_to_source_ids(
            tree,
            traversal,
            q_order,
            blpoints_host,
            queue,
            match_tol=kwargs.pop("mode_to_source_match_tol", None),
        )

    n_box_modes_expected = q_order**dim
    box_levels_dev = to_device(queue, tree.box_levels, contiguous=True)
    n_boxes = int(box_levels_dev.size)
    box_starts_dev = to_device(
        queue, tree.box_target_starts, dtype=np.int32, contiguous=True
    )
    box_counts_dev = to_device(
        queue, tree.box_target_counts_cumul, contiguous=True
    )
    n_sources = len(tree.sources[0])

    tf, wg_size = resolve_transform_kind(queue)
    box_valid_dev = cla.empty(queue, (n_boxes,), dtype=np.int32)
    box_slot_idx_dev = cla.empty(
        queue, (n_boxes, n_box_modes_expected), dtype=np.int32
    )
    build_box_slot_idx_schedule(tf, wg_size).launch(
        queue,
        auto_events=True,
        box_starts=box_starts_dev,
        box_counts=box_counts_dev,
        n_sources=np.int32(n_sources),
        mode_offsets=cla.arange(queue, n_box_modes_expected, dtype=np.int32),
        box_valid=box_valid_dev,
        box_slot_idx=box_slot_idx_dev,
    )

    if n_pairs == 0 or count_out_of_range(queue, box_valid_dev, 1, 2) == n_boxes:
        _ensure_interpolation_target_coverage(
            np.zeros(n_points, dtype=np.int32), queue
        )
        return cla.zeros(queue, n_points, dtype=output_dtype)

    box_pot_idx_dev = box_slot_idx_dev
    remap_sched = remap_box_pot_idx_schedule(tf, wg_size)
    for perm_tbl in (
        mode_to_source_ids,
        None if potential_in_tree_order else tree.user_source_ids,
    ):
        if perm_tbl is not None:
            remapped_dev = cla.empty(
                queue, (n_boxes, n_box_modes_expected), dtype=np.int32
            )
            remap_sched.launch(
                queue,
                auto_events=True,
                checking_once=("in_idx",),
                box_valid=box_valid_dev,
                in_idx=box_pot_idx_dev,
                table=to_device(
                    queue, perm_tbl, dtype=np.int32, contiguous=True
                ),
                out_idx=remapped_dev,
            )
            box_pot_idx_dev = remapped_dev

    coord_dtype = np.dtype(
        np.result_type(target_points[0].dtype, tree.box_centers.dtype)
    )
    potential_dev = to_device(queue, potential, contiguous=True)
    work_dtype = np.dtype(np.result_type(potential_dev.dtype, np.float64))
    pair_tpid_dev, _ = expand_csr_row_ids(queue, starts_i32_dev, n_pairs)
    pair_val_dev = cla.empty(queue, n_pairs, dtype=work_dtype)
    pair_valid_dev = cla.empty(queue, n_pairs, dtype=np.int32)
    box_extents_dev = cla.empty(queue, (n_boxes,), dtype=np.float64)
    box_extents_from_levels_schedule(tf, wg_size).launch(
        queue,
        auto_events=True,
        box_levels=box_levels_dev,
        root_extent=np.float64(tree.root_extent),
        out=box_extents_dev,
    )
    volume_interp_pair_schedule(dim, tf, wg_size).launch(
        queue,
        auto_events=True,
        checking_once=("box_pot_idx", "mode_axis", "pair_tpid", "pair_box"),
        target_coords=_stack_axis_arrays_device(queue, target_points, coord_dtype),
        box_centers=_prepare_box_centers_device(
            queue, tree.box_centers, dim, n_boxes, coord_dtype
        ),
        box_extents=box_extents_dev,
        box_valid=box_valid_dev,
        box_pot_idx=box_pot_idx_dev,
        mode_axis=to_device(queue, _mode_axis_table(dim, q_order)),
        blpoints=to_device(queue, blpoints_host),
        blweights=to_device(queue, blweights_host),
        potential=potential_dev,
        pair_tpid=pair_tpid_dev,
        pair_box=lists_i32_dev,
        pair_val=pair_val_dev,
        pair_valid=pair_valid_dev,
    )
    p_out = cla.empty(queue, n_points, dtype=output_dtype)
    multiplicity = cla.empty(queue, n_points, dtype=np.int32)
    volume_interp_reduce_schedule(tf, wg_size).launch(
        queue,
        auto_events=True,
        checking_once=("pair_val", "pair_valid"),
        pair_val=Rows(pair_val_dev, offsets=starts_i32_dev),
        pair_valid=Rows(pair_valid_dev, offsets=starts_i32_dev),
        p_out=p_out,
        multiplicity=multiplicity,
    )
    _ensure_interpolation_target_coverage(multiplicity, queue)
    return p_out
