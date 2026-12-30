# SPDX-License-Identifier: MIT
# ruff: noqa: F401
"""Batched multi-RHS Native-C backend for :class:`TaylorM2LFarFieldEngine`.

Lifts natural single-RHS ``@kernel``s onto trailing batch axis ``k`` via
:meth:`~loopty.Schedule.batch` and :meth:`~loopty.Schedule.split`
(``tail="peel"``), compiling each solver family (pack/unpack, far-field,
PDE-conforming List 1) in **1 ``cc`` invocation** via
:class:`~loopty.StageBundle` with automatic scoped FTZ+DAZ
(:meth:`~loopty.Schedule.with_ftz`).
"""

from __future__ import annotations

from volumential.fmm.taylor_m2l._batch_native_c._bundle import (
    _TILED_K_VALUES,
    _b_e2e_fp16_knl,
    _b_far_bundle,
    _b_pack_bundle,
    _b_pde_bundle,
    _build_b_add_disp_sched,
    _build_b_box_disp_mass_sched,
    _build_b_compressed_list1_sched,
    _build_b_dense_matvec_sched,
    _build_b_e2e_fp16_sched,
    _build_b_e2e_merge_sched,
    _build_b_e2e_precomp_sched,
    _build_b_e2e_precomp_tiled_sched,
    _build_b_e2e_split_y_sched,
    _build_b_e2e_split_z_sched,
    _build_b_e2t_az_sched,
    _build_b_e2t_rad_sched,
    _build_b_extract_k_minor_sched,
    _build_b_gather_k_major_sched,
    _build_b_gather_leaf_sched,
    _build_b_l2l_sched,
    _build_b_l2p_sched,
    _build_b_l2p_tiled_sched,
    _build_b_list34_sched,
    _build_b_m2m_sched,
    _build_b_monopole_sched,
    _build_b_octant_butterfly_sched,
    _build_b_orbit_apply_sched,
    _build_b_orbit_pack_sched,
    _build_b_p2m_sched,
    _build_b_p2m_tiled_sched,
    _build_b_pack_lead_perm_sched,
    _build_b_pack_trail_perm_sched,
    _build_b_parity_matvec_sched,
    _build_b_scatter_pot_sched,
    _build_b_sparse_sched,
    _build_b_stream_step_sched,
    _build_b_svd_m2l_sched,
    _build_b_svd_proj_sched,
    _build_b_t2e_az_sched,
    _build_b_t2e_rad_sched,
    _build_b_transpose_sched,
    _build_b_unpack_lead_perm_sched,
    _build_b_wh_bwd_sched,
    _build_b_wh_fwd_sched,
    _is_tiled_k,
    _list1_tile_ph,
    all_taylor_batch_native_c_schedules,
    clear_taylor_batch_native_c_cache,
)
from volumential.fmm.taylor_m2l._batch_native_c._executors_far import (
    _cached_transpose_2d,
    _cached_transpose_last2,
    _decompose_k_chunks,
    _run_batch_e2e_precomp_native_c,
    _run_chunk_solve_batch_native_c,
    _unwrap_single_pot,
    run_taylor_level_monomial_exp_m2l_batch_native_c,
    run_taylor_level_svd_m2l_batch_native_c,
    run_taylor_solve_batch_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._executors_pde import (
    _maybe_add_disp_mass_batch_native_c,
    _pair_range,
    _run_orbit_list1_batch_native_c,
    _run_parity_matvec_batch_native_c,
    _run_stream_list1_batch_native_c,
    decode_pde_u_h_batch_native_c,
    encode_pde_src_modes_batch_native_c,
    eval_pde_direct_batch_native_c,
)
from volumential.fmm.taylor_m2l._batch_native_c._kernels_far import (
    _M2L_BOX_CHUNK,
    _taylor_dense_matvec_single,
    _taylor_e2e_merge_single,
    _taylor_e2e_precomp_csr_single,
    _taylor_e2e_precomp_fp16_csr_single,
    _taylor_e2e_split_y_single,
    _taylor_e2e_split_z_single,
    _taylor_e2t_azimuthal_single,
    _taylor_e2t_radial_cone_single,
    _taylor_gather_leaf_single,
    _taylor_l2l_apply_wh_single,
    _taylor_l2p_single,
    _taylor_list34_csr_single,
    _taylor_m2m_apply_wh_single,
    _taylor_monopole_csr_single,
    _taylor_octant_wh_bwd_single,
    _taylor_octant_wh_fwd_single,
    _taylor_p2m_single,
    _taylor_scatter_pot_single,
    _taylor_sparse_apply_single,
    _taylor_svd_m2l_csr_single,
    _taylor_t2e_azimuthal_single,
    _taylor_t2e_radial_cone_single,
    taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel,
    taylor_batch_extract_modes_to_k_minor_cpu_kernel,
    taylor_batch_gather_to_k_major_cpu_kernel,
    taylor_batch_pack_leading_perm_cpu_kernel,
    taylor_batch_pack_trailing_perm_cpu_kernel,
    taylor_batch_transpose_cpu_kernel,
    taylor_batch_unpack_leading_perm_cpu_kernel,
)
from volumential.fmm.taylor_m2l._batch_native_c._kernels_pde import (
    _taylor_add_disp_single,
    _taylor_box_disp_mass_single,
    _taylor_compressed_list1_csr_single,
    _taylor_octant_butterfly_single,
    _taylor_orbit_apply_single,
    _taylor_orbit_pack_single,
    _taylor_parity_matvec_bscale_single,
    _taylor_parity_matvec_single,
    _taylor_stream_step_single,
    _taylor_svd_proj_single,
)


# Backward-compatible kernel aliases preserving every public symbol in __all__.
taylor_batch_pack_leading_cpu_kernel = taylor_batch_transpose_cpu_kernel
taylor_batch_unpack_leading_cpu_kernel = taylor_batch_transpose_cpu_kernel
taylor_batch_extract_modes_cpu_kernel = (
    taylor_batch_extract_modes_to_k_minor_cpu_kernel
)
taylor_batch_gather_box_weights_cpu_kernel = _taylor_gather_leaf_single
taylor_batch_scatter_pot_cpu_kernel = _taylor_scatter_pot_single
taylor_batch_p2m_cpu_kernel = _taylor_p2m_single
taylor_batch_p2m_tiled_cpu_kernel = _taylor_p2m_single
taylor_batch_octant_wh_fwd_cpu_kernel = _taylor_octant_wh_fwd_single
taylor_batch_m2m_apply_wh_cpu_kernel = _taylor_m2m_apply_wh_single
taylor_batch_m2m_apply_wh_tiled_cpu_kernel = _taylor_m2m_apply_wh_single
taylor_batch_l2l_apply_wh_cpu_kernel = _taylor_l2l_apply_wh_single
taylor_batch_octant_wh_bwd_cpu_kernel = _taylor_octant_wh_bwd_single
taylor_batch_l2p_cpu_kernel = _taylor_l2p_single
taylor_batch_l2p_tiled_cpu_kernel = _taylor_l2p_single
taylor_batch_sparse_apply_cpu_kernel = _taylor_sparse_apply_single
taylor_batch_sparse_apply_tiled_cpu_kernel = _taylor_sparse_apply_single
taylor_batch_t2e_radial_cone_cpu_kernel = _taylor_t2e_radial_cone_single
taylor_batch_t2e_radial_cone_tiled_cpu_kernel = _taylor_t2e_radial_cone_single
taylor_batch_t2e_azimuthal_cpu_kernel = _taylor_t2e_azimuthal_single
taylor_batch_t2e_azimuthal_tiled_cpu_kernel = _taylor_t2e_azimuthal_single
taylor_batch_t2e_azimuthal_k_tiled_cpu_kernel = _taylor_t2e_azimuthal_single
taylor_batch_e2e_precomp_csr_cpu_kernel = _taylor_e2e_precomp_csr_single
taylor_batch_e2e_precomp_csr_tiled_cpu_kernel = _taylor_e2e_precomp_csr_single
taylor_batch_e2e_precomp_csr_tail_tiled_cpu_kernel = _taylor_e2e_precomp_csr_single
taylor_batch_e2e_precomp_fp16_csr_cpu_kernel = _taylor_e2e_precomp_fp16_csr_single
taylor_batch_e2e_precomp_fp16_csr_tiled_cpu_kernel = (
    _taylor_e2e_precomp_fp16_csr_single
)
taylor_batch_e2e_precomp_fp16_csr_tail_tiled_cpu_kernel = (
    _taylor_e2e_precomp_fp16_csr_single
)
taylor_batch_monopole_csr_cpu_kernel = _taylor_monopole_csr_single
taylor_batch_e2e_merge_cpu_kernel = _taylor_e2e_merge_single
taylor_batch_e2e_merge_tiled_cpu_kernel = _taylor_e2e_merge_single
taylor_batch_e2e_split_z_cpu_kernel = _taylor_e2e_split_z_single
taylor_batch_e2e_split_z_tiled_cpu_kernel = _taylor_e2e_split_z_single
taylor_batch_e2e_split_y_cpu_kernel = _taylor_e2e_split_y_single
taylor_batch_e2e_split_y_tiled_cpu_kernel = _taylor_e2e_split_y_single
taylor_batch_e2t_azimuthal_cpu_kernel = _taylor_e2t_azimuthal_single
taylor_batch_e2t_azimuthal_tiled_cpu_kernel = _taylor_e2t_azimuthal_single
taylor_batch_e2t_radial_cone_cpu_kernel = _taylor_e2t_radial_cone_single
taylor_batch_e2t_radial_cone_tiled_cpu_kernel = _taylor_e2t_radial_cone_single
taylor_batch_dense_matvec_cpu_kernel = _taylor_dense_matvec_single
taylor_batch_dense_matvec_tiled_cpu_kernel = _taylor_dense_matvec_single
taylor_batch_svd_m2l_csr_cpu_kernel = _taylor_svd_m2l_csr_single
taylor_batch_svd_m2l_csr_tiled_cpu_kernel = _taylor_svd_m2l_csr_single
taylor_batch_list34_csr_cpu_kernel = _taylor_list34_csr_single
taylor_batch_parity_matvec_cpu_kernel = _taylor_parity_matvec_single
taylor_batch_parity_matvec_tiled_cpu_kernel = _taylor_parity_matvec_single
taylor_batch_parity_matvec_box_scale_cpu_kernel = _taylor_parity_matvec_bscale_single
taylor_batch_parity_matvec_bscale_tiled_cpu_kernel = (
    _taylor_parity_matvec_bscale_single
)
taylor_batch_octant_butterfly_scatter_cpu_kernel = _taylor_octant_butterfly_single
taylor_batch_octant_butterfly_tiled_cpu_kernel = _taylor_octant_butterfly_single
taylor_batch_box_disp_mass_cpu_kernel = _taylor_box_disp_mass_single
taylor_batch_add_disp_cpu_kernel = _taylor_add_disp_single
taylor_batch_orbit_pack_src_cpu_kernel = _taylor_orbit_pack_single
taylor_batch_orbit_pack_tiled_cpu_kernel = _taylor_orbit_pack_single
taylor_batch_orbit_apply_scatter_cpu_kernel = _taylor_orbit_apply_single
taylor_batch_orbit_apply_tiled_cpu_kernel = _taylor_orbit_apply_single
taylor_batch_orbit_apply_tail_tiled_cpu_kernel = _taylor_orbit_apply_single
taylor_batch_svd_proj_cpu_kernel = _taylor_svd_proj_single
taylor_batch_svd_proj_tiled_cpu_kernel = _taylor_svd_proj_single
taylor_batch_svd_proj_tail_tiled_cpu_kernel = _taylor_svd_proj_single
taylor_batch_stream_step_cpu_kernel = _taylor_stream_step_single
taylor_batch_stream_step_tiled_cpu_kernel = _taylor_stream_step_single
taylor_batch_stream_step_tail_tiled_cpu_kernel = _taylor_stream_step_single
taylor_batch_compressed_list1_csr_cpu_kernel = _taylor_compressed_list1_csr_single
taylor_batch_compressed_list1_csr_tiled_cpu_kernel = (
    _taylor_compressed_list1_csr_single
)
taylor_batch_compressed_list1_csr_tail_tiled_cpu_kernel = (
    _taylor_compressed_list1_csr_single
)

__all__ = [
    "all_taylor_batch_native_c_schedules",
    "clear_taylor_batch_native_c_cache",
    "decode_pde_u_h_batch_native_c",
    "encode_pde_src_modes_batch_native_c",
    "eval_pde_direct_batch_native_c",
    "run_taylor_level_monomial_exp_m2l_batch_native_c",
    "run_taylor_level_svd_m2l_batch_native_c",
    "run_taylor_solve_batch_native_c",
    "taylor_batch_add_disp_cpu_kernel",
    "taylor_batch_box_disp_mass_cpu_kernel",
    "taylor_batch_compressed_list1_csr_cpu_kernel",
    "taylor_batch_compressed_list1_csr_tail_tiled_cpu_kernel",
    "taylor_batch_compressed_list1_csr_tiled_cpu_kernel",
    "taylor_batch_dense_matvec_cpu_kernel",
    "taylor_batch_dense_matvec_tiled_cpu_kernel",
    "taylor_batch_e2e_merge_cpu_kernel",
    "taylor_batch_e2e_merge_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_csr_cpu_kernel",
    "taylor_batch_e2e_precomp_csr_tail_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_csr_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_fp16_csr_cpu_kernel",
    "taylor_batch_e2e_precomp_fp16_csr_tail_tiled_cpu_kernel",
    "taylor_batch_e2e_precomp_fp16_csr_tiled_cpu_kernel",
    "taylor_batch_e2e_split_y_cpu_kernel",
    "taylor_batch_e2e_split_y_tiled_cpu_kernel",
    "taylor_batch_e2e_split_z_cpu_kernel",
    "taylor_batch_e2e_split_z_tiled_cpu_kernel",
    "taylor_batch_e2t_azimuthal_cpu_kernel",
    "taylor_batch_e2t_azimuthal_tiled_cpu_kernel",
    "taylor_batch_e2t_radial_cone_cpu_kernel",
    "taylor_batch_e2t_radial_cone_tiled_cpu_kernel",
    "taylor_batch_extract_modes_cpu_kernel",
    "taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel",
    "taylor_batch_extract_modes_to_k_minor_cpu_kernel",
    "taylor_batch_gather_box_weights_cpu_kernel",
    "taylor_batch_gather_to_k_major_cpu_kernel",
    "taylor_batch_l2l_apply_wh_cpu_kernel",
    "taylor_batch_l2p_cpu_kernel",
    "taylor_batch_l2p_tiled_cpu_kernel",
    "taylor_batch_list34_csr_cpu_kernel",
    "taylor_batch_m2m_apply_wh_cpu_kernel",
    "taylor_batch_m2m_apply_wh_tiled_cpu_kernel",
    "taylor_batch_monopole_csr_cpu_kernel",
    "taylor_batch_octant_butterfly_scatter_cpu_kernel",
    "taylor_batch_octant_butterfly_tiled_cpu_kernel",
    "taylor_batch_octant_wh_bwd_cpu_kernel",
    "taylor_batch_octant_wh_fwd_cpu_kernel",
    "taylor_batch_orbit_apply_scatter_cpu_kernel",
    "taylor_batch_orbit_apply_tail_tiled_cpu_kernel",
    "taylor_batch_orbit_apply_tiled_cpu_kernel",
    "taylor_batch_orbit_pack_src_cpu_kernel",
    "taylor_batch_orbit_pack_tiled_cpu_kernel",
    "taylor_batch_p2m_cpu_kernel",
    "taylor_batch_p2m_tiled_cpu_kernel",
    "taylor_batch_pack_leading_cpu_kernel",
    "taylor_batch_pack_leading_perm_cpu_kernel",
    "taylor_batch_pack_trailing_perm_cpu_kernel",
    "taylor_batch_parity_matvec_box_scale_cpu_kernel",
    "taylor_batch_parity_matvec_bscale_tiled_cpu_kernel",
    "taylor_batch_parity_matvec_cpu_kernel",
    "taylor_batch_parity_matvec_tiled_cpu_kernel",
    "taylor_batch_scatter_pot_cpu_kernel",
    "taylor_batch_sparse_apply_cpu_kernel",
    "taylor_batch_sparse_apply_tiled_cpu_kernel",
    "taylor_batch_stream_step_cpu_kernel",
    "taylor_batch_stream_step_tail_tiled_cpu_kernel",
    "taylor_batch_stream_step_tiled_cpu_kernel",
    "taylor_batch_svd_m2l_csr_cpu_kernel",
    "taylor_batch_svd_m2l_csr_tiled_cpu_kernel",
    "taylor_batch_svd_proj_cpu_kernel",
    "taylor_batch_svd_proj_tail_tiled_cpu_kernel",
    "taylor_batch_svd_proj_tiled_cpu_kernel",
    "taylor_batch_t2e_azimuthal_cpu_kernel",
    "taylor_batch_t2e_azimuthal_k_tiled_cpu_kernel",
    "taylor_batch_t2e_azimuthal_tiled_cpu_kernel",
    "taylor_batch_t2e_radial_cone_cpu_kernel",
    "taylor_batch_t2e_radial_cone_tiled_cpu_kernel",
    "taylor_batch_transpose_cpu_kernel",
    "taylor_batch_unpack_leading_cpu_kernel",
    "taylor_batch_unpack_leading_perm_cpu_kernel",
]
