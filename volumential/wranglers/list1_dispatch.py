"""Table-driven List 1 dispatch shared by both wranglers.

The sumpy and FMMLib wranglers evaluate the near field the same way: pick the
evaluation dtype, fetch the device payload of the combined tables, choose the
reconstruction arguments for the table layout, check the box layout and launch
the wrangler's :class:`volumential.list1.NearFieldFromCSR` for those inputs,
which the wrangler keeps between calls.  :func:`apply_list1_tables` is that
common body.  Each backend's ``eval_direct_single_out_kernel`` keeps its own
signature and its own steps before and after it: the FMMLib wrangler moves
host inputs to the device, finishes the result and divides by its scale
factor; the sumpy wrangler accepts per-call table and keyword overrides.
"""

__copyright__ = "Copyright (C) 2026 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import numpy as np

import pyopencl as cl
import pyopencl.array

from volumential.wranglers.arithmetic_orbits import (
    _ARITHMETIC_RECONSTRUCTION_KINDS,
)
from volumential.wranglers.box_layout import (
    _compute_box_local_ids,
    _validate_table_box_particle_layout_cached,
)
from volumential.wranglers.kernel_symmetry import (
    _extract_symmetry_source_direction,
)
from volumential.wranglers.list1_evaluators import get_list1_evaluator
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


def _list1_reconstruction_kwargs(payload, reconstruction_kind):
    """The evaluator arguments that address entries of the payload's layout."""
    if reconstruction_kind in _ARITHMETIC_RECONSTRUCTION_KINDS:
        return {
            "arithmetic_case_orbit_ranks": payload[
                "arithmetic_case_orbit_ranks_dev"
            ],
            "arithmetic_case_axis_perm": payload["arithmetic_case_axis_perm_dev"],
            "arithmetic_case_axis_sign": payload["arithmetic_case_axis_sign_dev"],
            "arithmetic_case_axis_group": payload[
                "arithmetic_case_axis_group_dev"
            ],
            "arithmetic_case_value_offsets": payload[
                "arithmetic_case_value_offsets_dev"
            ],
            "arithmetic_axis_sign_power": payload[
                "arithmetic_axis_sign_power_dev"
            ],
            "arithmetic_axis_direction_signs": payload[
                "arithmetic_axis_direction_signs_dev"
            ],
            "arithmetic_direction_sign_axis": payload[
                "arithmetic_direction_sign_axis"
            ],
        }
    if reconstruction_kind == "generated-orbit":
        return {
            "reconstruction_qpoint_map": payload["reconstruction_qpoint_map_dev"],
            "reconstruction_case_map": payload["reconstruction_case_map_dev"],
            "reconstruction_signs": payload["reconstruction_signs_dev"],
            "reconstruction_lookup_keys": payload["reconstruction_lookup_keys_dev"],
            "reconstruction_lookup_values": payload[
                "reconstruction_lookup_values_dev"
            ],
            "reconstruction_sign_lookup_keys": payload[
                "reconstruction_sign_lookup_keys_dev"
            ],
            "reconstruction_sign_lookup_values": payload[
                "reconstruction_sign_lookup_values_dev"
            ],
        }
    return {
        "mode_qpoint_map": payload["mode_qpoint_map_dev"],
        "mode_case_map": payload["mode_case_map_dev"],
        "mode_case_scale": payload["mode_case_scale_dev"],
        "table_entry_ids": payload["table_entry_ids_dev"],
        "table_entry_scales": payload["table_entry_scales_dev"],
    }


def _get_list1_evaluator(
    wrangler, out_kernel, table_data_shapes, list1_extra_kwargs
):
    """The List 1 evaluator for *out_kernel* on the given table layout.

    The evaluator is kept on *wrangler* and handed back on later calls with the
    same inputs, see
    :func:`volumential.wranglers.list1_evaluators.get_list1_evaluator`.
    """
    return get_list1_evaluator(
        wrangler,
        out_kernel,
        table_data_shapes,
        potential_kind=wrangler.potential_kind,
        extra_kwargs=list1_extra_kwargs,
    )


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
    """Add the List 1 contribution of *near_field_tables* to *out_pot*.

    :arg wrangler: the calling wrangler; read for ``dtype``,
        ``source_extra_kwargs``, ``potential_kind``, the layout validation
        cache, the near-field payload cache and the List 1 evaluators it keeps.
    :arg tree: the device tree the boxes and particles refer to.
    :arg near_field_tables: the tables of *out_kernel*, coarsest level first.
    :arg table_root_extent: source box extent of the first table, as the
        caller defines it.
    :arg table_starting_level: tree level the first table is built for.
    :returns: ``(result, event)`` from the evaluator.  All inputs must already
        be on the device; *result* is *out_pot* updated in place.
    """
    table0 = near_field_tables[0]

    if len(near_field_tables) > 1:
        # this checks that the boxes at the coarsest level
        # and allows for some round-off error
        min_lev = np.min(tree.box_levels.get(queue)[target_boxes.get(queue)])
        largest_cell_extent = tree.root_extent * 0.5**min_lev
        if not table0.source_box_extent >= (largest_cell_extent - 1e-15):
            raise RuntimeError(
                "Insufficient list of tables: the "
                "coarsest level mesh cells at level "
                + str(min_lev)
                + " are not covered."
            )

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
    reconstruction_kind = table_data_shapes.get("reconstruction_kind", "dense")

    near_field = _get_list1_evaluator(
        wrangler, out_kernel, table_data_shapes, list1_extra_kwargs
    )
    reconstruction_kwargs = _list1_reconstruction_kwargs(
        payload, reconstruction_kind
    )

    particle_local_ids = _compute_box_local_ids(queue, tree, table0.n_q_points)

    _validate_table_box_particle_layout_cached(
        queue,
        tree,
        target_boxes,
        neighbor_source_boxes_lists,
        table0.n_q_points,
        wrangler._table_layout_validation_cache,
    )

    aligned_nboxes = tree.box_centers.shape[1]
    source_counts_nonchild = np.zeros(aligned_nboxes, dtype=np.int32)
    target_counts_nonchild = np.zeros(aligned_nboxes, dtype=np.int32)
    source_counts_nonchild[: len(tree.box_target_counts_nonchild)] = (
        tree.box_target_counts_nonchild.get(queue)
    )
    target_counts_nonchild[: len(tree.box_target_counts_nonchild)] = (
        tree.box_target_counts_nonchild.get(queue)
    )
    source_counts_nonchild = cl.array.to_device(queue, source_counts_nonchild)
    target_counts_nonchild = cl.array.to_device(queue, target_counts_nonchild)

    # NOTE: box_sources for this evaluation should be "box_targets".
    # This is due to the special features of how box-FMM works.

    return near_field(
        queue,
        result=out_pot,
        box_centers=tree.box_centers,
        box_levels=tree.box_levels,
        box_source_counts_nonchild=source_counts_nonchild,
        box_source_starts=tree.box_target_starts,
        box_target_counts_nonchild=target_counts_nonchild,
        box_target_starts=tree.box_target_starts,
        case_indices=payload["case_indices_dev"],
        encoding_base=payload["base"],
        encoding_shift=payload["shift"],
        mode_nmlz_combined=payload["mode_nmlz_dev"],
        exterior_mode_nmlz_combined=payload["exterior_mode_nmlz_dev"],
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        root_extent=tree.root_extent,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        mode_coefs=mode_coefs,
        source_mode_ids=particle_local_ids,
        table_data_combined=payload["table_data_dev"],
        target_boxes=target_boxes,
        target_point_ids=particle_local_ids,
        table_root_extent=table_root_extent,
        table_starting_level=table_starting_level,
        **reconstruction_kwargs,
    )

# vim: filetype=pyopencl:foldmethod=marker
