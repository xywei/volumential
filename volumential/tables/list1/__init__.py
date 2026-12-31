# SPDX-License-Identifier: MIT
"""Portable device-resident Loopty and host-BLAS List 1 table evaluators."""

from __future__ import annotations

import contextlib
from collections.abc import Callable as Callable, Sequence as Sequence
from typing import Any as Any

import numpy as np  # noqa: F401
from loopty import Schedule as Schedule

from volumential.tables.list1._blas_host import (
    List1HostBlasPlan,
    build_list1_host_blas_plan,
    execute_list1_host_blas,
)
from volumential.tables.list1._execute import (
    _CSR_PAIR_CHECK_ONCE as _CSR_PAIR_CHECK_ONCE,
    _LOCAL_PAIR_CHECK_ONCE as _LOCAL_PAIR_CHECK_ONCE,
    List1CanonGPUBucket,
    List1CanonGPUPlan,
    _choose_list1_batch_tile_k as _choose_list1_batch_tile_k,
    _choose_list1_local_params as _choose_list1_local_params,
    _copy_back_batch_output as _copy_back_batch_output,
    _get_or_build_list1_gpu_plan as _get_or_build_list1_gpu_plan,
    _launch_batch_tiled_k as _launch_batch_tiled_k,
    _launch_checked as _launch_checked,
    _list1_eval_dtype as _list1_eval_dtype,
    _normalize_batch_rhs_axis as _normalize_batch_rhs_axis,
    _record_wrangler_executor as _record_wrangler_executor,
    _zero_pair_plan as _zero_pair_plan,
    apply_list1_tables,
    apply_list1_tables_batch,
    build_list1_canon_gpu_plan,
    build_list1_implicit_bd_plan,
    build_list1_loopy_plan,
    execute_list1_implicit_bd,
    execute_list1_implicit_bd_batch,
    execute_list1_loopy,
    execute_list1_loopy_batch,
)
from volumential.tables.list1._fused import (
    FusedPointQuadList1Correction,
    _extract_list1_tree_host as _extract_list1_tree_host,
    _finalize_fused_list1_orbit_plan as _finalize_fused_list1_orbit_plan,
    _validate_near_field_tables as _validate_near_field_tables,
)
from volumential.tables.list1._kernels import (
    T_coef as T_coef,
    T_mat as T_mat,
    T_res as T_res,
    T_work as T_work,
    list1_add_disp,
    list1_add_disp_batch,
    list1_add_disp_batch_schedule,
    list1_add_disp_schedule,
    list1_add_ext,
    list1_add_ext_batch,
    list1_add_ext_batch_schedule,
    list1_add_ext_schedule,
    list1_box_disp_mass,
    list1_box_disp_mass_batch,
    list1_box_disp_mass_batch_schedule,
    list1_box_disp_mass_schedule,
    list1_canon_csr_batch,
    list1_canon_csr_batch_schedule,
    list1_canon_csr_cpu_staged,
    list1_canon_csr_cpu_staged_schedule,
    list1_canon_csr_gpu,
    list1_canon_csr_gpu_schedule,
    list1_canon_local_gpu,
    list1_canon_local_gpu_schedule,
    list1_implicit_b2_csr,
    list1_implicit_b2_csr_batch,
    list1_implicit_b2_csr_batch_schedule,
    list1_implicit_b2_csr_schedule,
    list1_implicit_b3_csr,
    list1_implicit_b3_csr_batch,
    list1_implicit_b3_csr_batch_schedule,
    list1_implicit_b3_csr_schedule,
    list1_zero_targets,
    list1_zero_targets_batch,
    list1_zero_targets_batch_schedule,
    list1_zero_targets_schedule,
    max_pairs as max_pairs,
    n_active_boxes as n_active_boxes,
    n_b as n_b,
    n_cases as n_cases,
    n_kg as n_kg,
    n_mats as n_mats,
    n_pts as n_pts,
    n_q as n_q,
    n_rhs as n_rhs,
    n_tables as n_tables,
    n_tboxes as n_tboxes,
    pairs as pairs,
    q_ord as q_ord,
    tile_k as tile_k,
)
from volumential.tables.list1._orbits import (
    _GROUPED_ORBIT_BASE_CACHE as _GROUPED_ORBIT_BASE_CACHE,
    CovariantOrbitDeviceBundle,
    GroupedOrbitDeviceData,
    GroupedOrbitMatrices,
    GroupedOrbitMetadata,
    ImplicitBdOrbitDeviceData,
    List1CanonicalCSRPlan,
    List1ImplicitBdCSRPlan,
    _arithmetic_block_window as _arithmetic_block_window,
    _dense_block_window as _dense_block_window,
    _resolve_implicit_bd_mats_dev as _resolve_implicit_bd_mats_dev,
    _resolve_orbit_mats_dev as _resolve_orbit_mats_dev,
    _to_device_transposed as _to_device_transposed,
    _unpack_arithmetic_canonical_matrices as _unpack_arithmetic_canonical_matrices,
    _unpack_dense_canonical_matrices as _unpack_dense_canonical_matrices,
    build_covariant_orbit_device_data,
    build_grouped_orbit_matrices,
    build_grouped_orbit_metadata,
    unpack_single_orbit_matrix,
    upload_grouped_orbit_matrices,
    upload_implicit_bd_orbit_matrices,
)
from volumential.tables.orbits import (
    CovariantDerivativeOrbitSpec as CovariantDerivativeOrbitSpec,
)
from volumential.tables.table import (
    CovariantDerivativeTableSet as CovariantDerivativeTableSet,
    NearFieldInteractionTable as NearFieldInteractionTable,
)


__all__ = [
    "CovariantOrbitDeviceBundle", "FusedPointQuadList1Correction",
    "GroupedOrbitDeviceData", "GroupedOrbitMatrices", "GroupedOrbitMetadata",
    "ImplicitBdOrbitDeviceData", "List1CanonGPUBucket", "List1CanonGPUPlan",
    "List1CanonicalCSRPlan", "List1HostBlasPlan", "List1ImplicitBdCSRPlan",
    "apply_list1_tables", "apply_list1_tables_batch",
    "build_covariant_orbit_device_data", "build_grouped_orbit_matrices",
    "build_grouped_orbit_metadata", "build_list1_canon_gpu_plan",
    "build_list1_host_blas_plan", "build_list1_implicit_bd_plan",
    "build_list1_loopy_plan", "execute_list1_host_blas",
    "execute_list1_implicit_bd", "execute_list1_implicit_bd_batch",
    "execute_list1_loopy", "execute_list1_loopy_batch",
    "list1_add_disp", "list1_add_disp_batch", "list1_add_disp_batch_schedule",
    "list1_add_disp_schedule", "list1_add_ext", "list1_add_ext_batch",
    "list1_add_ext_batch_schedule", "list1_add_ext_schedule",
    "list1_box_disp_mass", "list1_box_disp_mass_batch",
    "list1_box_disp_mass_batch_schedule", "list1_box_disp_mass_schedule",
    "list1_canon_csr_batch", "list1_canon_csr_batch_schedule",
    "list1_canon_csr_cpu_staged", "list1_canon_csr_cpu_staged_schedule",
    "list1_canon_csr_gpu", "list1_canon_csr_gpu_schedule",
    "list1_canon_local_gpu", "list1_canon_local_gpu_schedule",
    "list1_implicit_b2_csr", "list1_implicit_b2_csr_batch",
    "list1_implicit_b2_csr_batch_schedule", "list1_implicit_b2_csr_schedule",
    "list1_implicit_b3_csr", "list1_implicit_b3_csr_batch",
    "list1_implicit_b3_csr_batch_schedule", "list1_implicit_b3_csr_schedule",
    "list1_zero_targets", "list1_zero_targets_batch",
    "list1_zero_targets_batch_schedule", "list1_zero_targets_schedule",
    "unpack_single_orbit_matrix", "upload_grouped_orbit_matrices",
    "upload_implicit_bd_orbit_matrices",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
