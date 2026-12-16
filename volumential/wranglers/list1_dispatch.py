# SPDX-License-Identifier: MIT
"""Table-driven List 1 dispatch shared by both wranglers.

The sumpy and FMMLib wranglers evaluate the near field the same way: pick the
evaluation dtype, fetch the device payload of the combined tables, validate the
box layout and kernel scaling policy, build or reuse the canonical-orbit CSR
plan, and launch the Loopty List 1 evaluator in
:mod:`volumential.wranglers.list1_gemm`.  :func:`apply_list1_tables` is that
common body.  Each backend's ``eval_direct_single_out_kernel`` keeps its own
signature and its own steps before and after it: the FMMLib wrangler moves
host inputs to the device, finishes the result and divides by its scale
factor; the sumpy wrangler accepts per-call table and keyword overrides.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pyopencl as cl
import pyopencl.array as cla

from volumential.wranglers.box_layout import (
    _array_layout_cache_token,
    _compute_box_local_ids,
    _validate_table_box_particle_layout_cached,
)
from volumential.wranglers.kernel_symmetry import (
    CASE_ENCODING_BIAS_DEFAULT,
    _extract_symmetry_source_direction,
    check_single_table_source_levels,
    get_kernel_scaling_policy,
    scaling_power_and_log_flag,
    warn_case_encoding_drift,
)
from volumential.wranglers.list1_gemm import (
    build_list1_loopy_plan,
    execute_list1_loopy,
    upload_grouped_orbit_matrices,
)
from volumential.wranglers.table_data import _table_data_fingerprint


def _list1_eval_dtype(configured_dtype, out_kernel):
    """The dtype List 1 evaluates *out_kernel* in, given the wrangler's dtype."""
    configured_dtype = np.dtype(configured_dtype)
    if out_kernel.is_complex_valued:
        if configured_dtype.kind == "c":
            return configured_dtype
        return np.complex64 if configured_dtype == np.float32 else np.complex128
    if configured_dtype.kind == "f":
        return configured_dtype
    return np.float32 if configured_dtype == np.complex64 else np.float64


def apply_list1_tables(
    wrangler,
    *,
    queue,
    tree,
    out_pot,
    out_kernel,
    near_field_tables,
    list1_extra_kwargs,
    table_root_extent,
    table_starting_level,
    target_boxes,
    neighbor_source_boxes_starts,
    neighbor_source_boxes_lists,
    mode_coefs,
):
    """Evaluate the List 1 contribution of *near_field_tables* into *out_pot*.

    :arg wrangler: the calling wrangler; read for ``dtype``,
        ``source_extra_kwargs``, ``potential_kind``, the layout validation
        cache, and the near-field payload cache.
    :arg tree: the device tree the boxes and particles refer to.
    :arg near_field_tables: the tables of *out_kernel*, coarsest level first.
    :arg table_root_extent: source box extent of the first table, as the
        caller defines it.
    :arg table_starting_level: tree level the first table is built for.
    :returns: ``(result, event)`` from the evaluator.  All inputs must already
        be on the device; *result* is *out_pot* updated in place.
    """
    extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
    list1_backend = extra_kwargs.get("list1_backend", "auto")
    if list1_backend not in ("auto", "loopy"):
        raise ValueError(
            f"unknown list1_backend={list1_backend!r}; expected 'auto' or 'loopy'"
        )
    list1_transform = extra_kwargs.get("list1_transform", "auto")
    if list1_transform not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown list1_transform={list1_transform!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )

    table0 = near_field_tables[0]
    n_tables = len(near_field_tables)

    if n_tables > 1:
        val_cache = wrangler._table_layout_validation_cache
        min_lev_key = (
            "min_lev",
            _array_layout_cache_token(target_boxes, queue),
            float(table0.source_box_extent),
        )
        if val_cache is None or min_lev_key not in val_cache:
            min_lev = np.min(tree.box_levels.get(queue)[target_boxes.get(queue)])
            largest_cell_extent = tree.root_extent * 0.5**min_lev
            if not table0.source_box_extent >= (largest_cell_extent - 1e-15):
                raise RuntimeError(
                    "Insufficient list of tables: the "
                    "coarsest level mesh cells at level "
                    + str(min_lev)
                    + " are not covered."
                )
            if val_cache is not None:
                val_cache.add(min_lev_key)

    symmetry_source_direction = _extract_symmetry_source_direction(
        out_kernel,
        wrangler.source_extra_kwargs,
        queue,
    )
    for table in near_field_tables:
        table.symmetry_source_direction = symmetry_source_direction

    eval_dtype = _list1_eval_dtype(wrangler.dtype, out_kernel)
    cache_key = (
        repr(out_kernel),
        tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in near_field_tables),
        tuple(int(np.asarray(tbl.data).size) for tbl in near_field_tables),
        tuple(_table_data_fingerprint(tbl.data) for tbl in near_field_tables),
        np.dtype(eval_dtype).str,
        None
        if symmetry_source_direction is None
        else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(
        cache_key,
        queue,
        table0,
        near_field_tables,
        eval_dtype,
    )

    table_data_shapes = payload["table_data_shapes"]
    assert table_data_shapes["n_q_points"] == len(table0.mode_normalizers)

    policy = get_kernel_scaling_policy(
        out_kernel, n_tables, extra_kwargs, box_name="sbox"
    )
    scaling_info = scaling_power_and_log_flag(out_kernel, n_tables, extra_kwargs)
    if scaling_info is None:
        raise ValueError(
            f"unsupported custom List 1 scaling policy for {out_kernel!r}: "
            f"scaling_code={policy.scaling_code!r}, "
            f"displacement_code={policy.displacement_code!r}"
        )
    scaling_power, has_log_disp = scaling_info
    case_encoding_bias = float(
        extra_kwargs.get("case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT)
    )

    check_single_table_source_levels(
        queue,
        policy,
        neighbor_source_boxes_lists,
        tree.box_levels,
        table_starting_level,
        validation_cache=wrangler._table_layout_validation_cache,
    )
    warn_case_encoding_drift(
        queue=queue,
        dim=int(out_kernel.dim),
        box_centers=tree.box_centers,
        box_levels=tree.box_levels,
        root_extent=float(tree.root_extent),
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        encoding_shift=int(payload["shift"]),
        warn_tol=extra_kwargs.get("case_encoding_warn_tol"),
    )

    list1_buf_cache = getattr(wrangler, "_list1_tree_buf_cache", None)
    if list1_buf_cache is None:
        list1_buf_cache = {}
        wrangler._list1_tree_buf_cache = list1_buf_cache

    local_ids_key = (
        "local_ids",
        _array_layout_cache_token(tree.sorted_target_ids, queue),
        int(table0.n_q_points),
    )
    particle_local_ids = list1_buf_cache.get(local_ids_key)
    if particle_local_ids is None:
        particle_local_ids = _compute_box_local_ids(queue, tree, table0.n_q_points)
        list1_buf_cache[local_ids_key] = particle_local_ids

    _validate_table_box_particle_layout_cached(
        queue,
        tree,
        target_boxes,
        neighbor_source_boxes_lists,
        table0.n_q_points,
        wrangler._table_layout_validation_cache,
    )

    aligned_nboxes = tree.box_centers.shape[1]
    counts_key = (
        "counts_nonchild",
        _array_layout_cache_token(tree.box_target_counts_nonchild, queue),
        int(aligned_nboxes),
    )
    counts_nonchild_dev = list1_buf_cache.get(counts_key)
    if counts_nonchild_dev is None:
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(tree.box_target_counts_nonchild)] = (
            tree.box_target_counts_nonchild.get(queue)
        )
        counts_nonchild_dev = cla.to_device(queue, counts_host)
        list1_buf_cache[counts_key] = counts_nonchild_dev

    orbit_data = payload["get_grouped_orbit_matrices"]()
    orbit_dev = payload.get("canon_orbit_dev")
    if orbit_dev is None or payload.get("canon_orbit_owner") is not orbit_data:
        orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
        payload["canon_orbit_owner"] = orbit_data
        payload["canon_orbit_dev"] = orbit_dev
        payload["list1_loopy_plans"] = OrderedDict()

    plan_cache: OrderedDict = payload.setdefault("list1_loopy_plans", OrderedDict())
    plan_key = (
        _array_layout_cache_token(target_boxes, queue),
        _array_layout_cache_token(neighbor_source_boxes_starts, queue),
        _array_layout_cache_token(neighbor_source_boxes_lists, queue),
        _array_layout_cache_token(tree.box_target_starts, queue),
        float(table_root_extent),
        int(table_starting_level),
        case_encoding_bias,
        scaling_power,
        has_log_disp,
        policy.mode == "per_level_tables",
        int(wrangler.potential_kind),
    )
    if plan_key in plan_cache:
        plan = plan_cache[plan_key]
        plan_cache.move_to_end(plan_key)
    else:
        plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=orbit_data,
            box_centers=tree.box_centers.get(queue),
            box_levels=tree.box_levels.get(queue),
            box_target_starts=tree.box_target_starts.get(queue),
            box_target_counts=counts_nonchild_dev.get(queue),
            particle_local_ids=particle_local_ids.get(queue),
            target_boxes=target_boxes.get(queue),
            neighbor_source_boxes_starts=neighbor_source_boxes_starts.get(queue),
            neighbor_source_boxes_lists=neighbor_source_boxes_lists.get(queue),
            root_extent=float(tree.root_extent),
            table_root_extent=float(table_root_extent),
            table_starting_level=int(table_starting_level),
            case_encoding_bias=case_encoding_bias,
            scaling_power=scaling_power,
            has_log_disp=has_log_disp,
            per_level_tables=(policy.mode == "per_level_tables"),
            potential_kind=int(wrangler.potential_kind),
        )
        if plan is None:
            raise RuntimeError(
                "List 1 canonical-orbit evaluation requires full quadrature "
                "boxes (0 or n_q particles per active box)."
            )
        plan_cache[plan_key] = plan
        while len(plan_cache) > 8:
            plan_cache.popitem(last=False)

    return execute_list1_loopy(
        wrangler=wrangler,
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=mode_coefs,
        out_pot=out_pot,
        transform=list1_transform,
    )
