# SPDX-License-Identifier: MIT
"""Fully device-resident 4-stage FMM tree construction and traversal (Layer 0)."""

from __future__ import annotations

import contextlib

from volumential._runtime.device_traversal._backend import (
    DeviceBackend,
    DeviceTraversalMode,
    ResolvedDeviceBackend,
    detect_device_primitives,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._colleague import (
    BrickLocalTraversal,
    ColleagueTable,
    build_colleague_table,
    build_device_traversal_plan,
    extract_brick_local_traversal,
)
from volumential._runtime.device_traversal._cooperative import (
    CooperativeEvalResult,
    DeviceCooperativeDualTree,
    cooperative_dual_tree_eval,
)
from volumential._runtime.device_traversal._kernels import (
    blelloch_add_offsets_i32_kernel,
    blelloch_scan_blocks_i32_kernel,
    colleague_build_level_kernel,
    colleague_list1_case_kernel,
    colleague_list2_query_kernel,
    coop_ballot_mac_step_kernel,
    device_morton_encode_2d_kernel,
    device_morton_encode_3d_kernel,
    device_morton_encode_kernel,
    fused_m2p_laplace_2d_kernel,
    fused_m2p_laplace_3d_kernel,
    fused_m2p_laplace_kernel,
    fused_p2p_laplace_2d_kernel,
    fused_p2p_laplace_3d_kernel,
    fused_p2p_laplace_kernel,
    iota_i32_kernel,
    karras_count_octree_boxes_kernel,
    karras_emit_octree_boxes_kernel,
    karras_radix_tree_kernel,
    karras_resolve_oct_rep_kernel,
    karras_scatter_parents_side_kernel,
    octree_gather_and_geom_kernel,
    octree_link_parents_kernel,
    radix_apply_scatter_kernel,
    radix_compute_pos_8bit_kernel,
    radix_histogram_8bit_kernel,
    reorder_points_kernel,
    scatter_children_unique_kernel,
)
from volumential._runtime.device_traversal._schedules import (
    _KERNEL_SPECS as _KERNEL_SPECS,
    _coop_ballot_step_c as _coop_ballot_step_c,
    _coop_ballot_step_ocl as _coop_ballot_step_ocl,
    _ocl_schedule as _ocl_schedule,
    device_exclusive_scan,
    device_radix_sort_pairs,
)
from volumential._runtime.device_traversal._tree import (
    DeviceTree,
    DeviceTreeBuilder,
    build_device_tree,
)
from volumential._runtime.schedule import nat_size_handle as nat_size_handle


__all__ = [
    "BrickLocalTraversal", "ColleagueTable", "CooperativeEvalResult",
    "DeviceBackend", "DeviceCooperativeDualTree", "DeviceTraversalMode",
    "DeviceTree", "DeviceTreeBuilder", "ResolvedDeviceBackend",
    "blelloch_add_offsets_i32_kernel", "blelloch_scan_blocks_i32_kernel",
    "build_colleague_table", "build_device_traversal_plan", "build_device_tree",
    "colleague_build_level_kernel", "colleague_list1_case_kernel",
    "colleague_list2_query_kernel", "coop_ballot_mac_step_kernel",
    "cooperative_dual_tree_eval", "detect_device_primitives",
    "device_exclusive_scan", "device_morton_encode_2d_kernel",
    "device_morton_encode_3d_kernel", "device_morton_encode_kernel",
    "device_radix_sort_pairs", "extract_brick_local_traversal",
    "fused_m2p_laplace_2d_kernel", "fused_m2p_laplace_3d_kernel",
    "fused_m2p_laplace_kernel", "fused_p2p_laplace_2d_kernel",
    "fused_p2p_laplace_3d_kernel", "fused_p2p_laplace_kernel",
    "iota_i32_kernel", "karras_count_octree_boxes_kernel",
    "karras_emit_octree_boxes_kernel", "karras_radix_tree_kernel",
    "karras_resolve_oct_rep_kernel", "karras_scatter_parents_side_kernel",
    "octree_gather_and_geom_kernel", "octree_link_parents_kernel",
    "radix_apply_scatter_kernel", "radix_compute_pos_8bit_kernel",
    "radix_histogram_8bit_kernel", "reorder_points_kernel",
    "resolve_device_backend", "scatter_children_unique_kernel",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
