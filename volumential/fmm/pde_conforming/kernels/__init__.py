# SPDX-License-Identifier: MIT
"""Polymorphic ``loopty`` kernels and OpenCL schedules for PDE-conforming FMM."""

from __future__ import annotations

from typing import Any

from volumential.fmm.pde_conforming.kernels import (
    _case_runners,
    _ops,
    _orbit_runners,
    _outer_ops,
    _plans,
    _runners,
    _schedules,
)


__all__ = [
    "PDEList1CPUPlan", "PDEList1CPUTileBucket", "PDEList1GPUBucket",
    "PDEList1GPUPlan", "PDEList1OrbitCSRGroup", "PDEList1OrbitPlan",
    "PDEList1OrbitStep", "PDEList1SVDFactors", "PDEList1StreamPlan",
    "PDEList1StreamStep", "build_pde_list1_cpu_plan", "build_pde_list1_gpu_plan",
    "build_pde_list1_orbit_plan", "build_pde_list1_stream_plan",
    "pad_2d_host_for_gemm", "pde_box_disp_mass", "pde_box_disp_mass_batch",
    "pde_box_disp_mass_batch_schedule", "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp", "pde_compressed_list1_add_disp_batch",
    "pde_compressed_list1_add_disp_batch_schedule",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_cpu_tiled", "pde_compressed_list1_cpu_tiled_schedule",
    "pde_compressed_list1_csr", "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_gpu_outer", "pde_compressed_list1_gpu_outer_schedule",
    "pde_compressed_list1_gpu_tiled", "pde_compressed_list1_gpu_tiled_schedule",
    "pde_compressed_list1_gpu_tiled_tail",
    "pde_compressed_list1_gpu_tiled_tail_schedule",
    "pde_compressed_list1_local_gpu", "pde_compressed_list1_local_gpu_schedule",
    "pde_conforming_stage_bundle", "pde_dense_gemm_gpu",
    "pde_dense_gemm_gpu_schedule", "pde_direct_add_l2p",
    "pde_direct_add_l2p_batch", "pde_direct_add_l2p_batch_schedule",
    "pde_direct_add_l2p_schedule", "pde_extract_modes",
    "pde_extract_modes_batch_box_scale",
    "pde_extract_modes_batch_box_scale_schedule", "pde_extract_modes_box_scale",
    "pde_extract_modes_box_scale_schedule", "pde_extract_modes_schedule",
    "pde_gather_scale_slice", "pde_gather_scale_slice_batch",
    "pde_gather_scale_slice_batch_schedule", "pde_gather_scale_slice_schedule",
    "pde_list1_svd_project", "pde_list1_svd_project_outer_gpu",
    "pde_list1_svd_project_outer_gpu_schedule", "pde_list1_svd_project_schedule",
    "pde_list1_svd_project_tail_gpu", "pde_list1_svd_project_tail_gpu_schedule",
    "pde_list1_svd_reconstruct", "pde_list1_svd_reconstruct_outer_gpu",
    "pde_list1_svd_reconstruct_outer_gpu_schedule",
    "pde_list1_svd_reconstruct_schedule", "pde_list1_svd_reconstruct_tail_gpu",
    "pde_list1_svd_reconstruct_tail_gpu_schedule", "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_batch",
    "pde_octant_butterfly_scatter_batch_schedule",
    "pde_octant_butterfly_scatter_schedule", "pde_orbit_list1_batch_csr_cpu",
    "pde_orbit_list1_batch_csr_cpu_schedule", "pde_orbit_list1_batch_csr_gpu",
    "pde_orbit_list1_batch_csr_gpu_schedule", "pde_orbit_list1_batch_outer_gpu",
    "pde_orbit_list1_batch_outer_gpu_schedule", "pde_orbit_list1_batch_svd_project",
    "pde_orbit_list1_batch_svd_project_schedule",
    "pde_orbit_list1_batch_svd_reconstruct",
    "pde_orbit_list1_batch_svd_reconstruct_schedule", "pde_orbit_list1_batch_tiled",
    "pde_orbit_list1_batch_tiled_schedule", "pde_orbit_list1_csr",
    "pde_orbit_list1_csr_schedule", "pde_orbit_list1_flat",
    "pde_orbit_list1_flat_schedule", "pde_orbit_list1_outer_gpu",
    "pde_orbit_list1_outer_gpu_schedule", "pde_orbit_list1_svd_project",
    "pde_orbit_list1_svd_project_schedule", "pde_orbit_list1_svd_reconstruct",
    "pde_orbit_list1_svd_reconstruct_schedule", "pde_orbit_list1_tiled",
    "pde_orbit_list1_tiled_schedule", "pde_parity_block_gemm_box_scale_gpu",
    "pde_parity_block_gemm_box_scale_gpu_schedule", "pde_parity_block_gemm_gpu",
    "pde_parity_block_gemm_gpu_schedule", "pde_parity_matvec",
    "pde_parity_matvec_box_scale", "pde_parity_matvec_box_scale_schedule",
    "pde_parity_matvec_out_scale", "pde_parity_matvec_out_scale_schedule",
    "pde_parity_matvec_schedule", "pde_stream_case_list1",
    "pde_stream_case_list1_batch_tiled",
    "pde_stream_case_list1_batch_tiled_schedule", "pde_stream_case_list1_gemm",
    "pde_stream_case_list1_gemm_schedule", "pde_stream_case_list1_outer_gpu",
    "pde_stream_case_list1_outer_gpu_schedule", "pde_stream_case_list1_schedule",
    "pde_stream_case_list1_tiled", "pde_stream_case_list1_tiled_schedule",
    "pde_unpack_fp16_col_scaled", "pde_unpack_fp16_col_scaled_schedule",
    "pde_verify_canonical_weights", "pde_verify_canonical_weights_schedule",
    "pde_zero_2d", "pde_zero_2d_schedule", "run_box_disp_mass",
    "run_box_disp_mass_batch", "run_case_list1_batch", "run_compressed_list1_csr",
    "run_dense_gemm_gpu", "run_direct_add_l2p", "run_direct_add_l2p_batch",
    "run_extract_modes", "run_extract_modes_batch", "run_fp16_case_list1",
    "run_gather_scale_slice", "run_gather_scale_slice_batch",
    "run_octant_butterfly_scatter", "run_octant_butterfly_scatter_batch",
    "run_orbit_resident_list1", "run_orbit_resident_list1_batch",
    "run_parity_matvec", "run_resident_case_list1_gpu", "run_resident_hybrid_list1",
    "run_streamed_list1", "run_svd_list1_steps", "run_verify_canonical_weights",
]

_PRIV_NAMES = (
    "_MAX_I32", "_OUTER_ACC_BUDGET_BYTES", "_STREAM_GEMM_L2_THRESHOLD_BYTES",
    "_StreamOuterRunner", "_SVDTwoStageRunner", "_bd_parity_sign_expr",
    "_build_gpu_plan_from_dev", "_choose_gpu_gemm_list1_params",
    "_choose_gpu_outer_product_params", "_choose_gpu_stream_tile_b",
    "_choose_gpu_tiled_list1_wg", "_choose_local_list1_params",
    "_choose_pde_batch_tile_k", "_choose_svd_tile_b", "_compact_index_array",
    "_dev_max_wg_l0", "_is_wg_error", "_launch_pde_tiled_k",
    "_make_resident_dispatcher", "_maybe_add_disp_mass",
    "_maybe_add_disp_mass_batch", "_noop_marker", "_require_pyopencl",
    "_run_case_grouped_list1", "_run_cpu_plan_remainder",
    "_should_use_streamed_gemm", "_tiled_step_kwargs", "_zero_device_buffer",
)

for _m in (
    _ops, _outer_ops, _schedules, _plans, _runners, _case_runners, _orbit_runners
):
    for _k in (*__all__, *_PRIV_NAMES):
        if _k not in globals() and hasattr(_m, _k):
            globals()[_k] = getattr(_m, _k)
del _m, _k


def __getattr__(name: str) -> Any:
    """Resolve re-exported symbols for static type checkers."""
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
