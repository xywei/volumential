# SPDX-License-Identifier: MIT
"""Pure-Loopty ``v0.21.0`` polyhedral & LIR kernels for OMG-BIE.

Provides **zero raw embedded C99**:

- **15 multi-target polyhedral ``@kernel``s** (``c``/``opencl``/``wasm``,
  real & complex, 2D & 3D) in :mod:`._poly_kernels`.
- **21 checked non-polyhedral Loopty LIR ``@kernel``s** (real & complex,
  2D & 3D, including batched leaf topological BFS and heapsort-merge leaf
  curl CSR extraction) compiled in **1 ``cc`` invocation** via
  :class:`~loopty.StageBundle`, plus :mod:`loopty.linalg` and
  :func:`loopty.runtime.set_num_threads`.
"""

from __future__ import annotations

from volumential.fmm._omg_bie_kernels._bundle import (
    _OMG_LIR_KERNELS,
    load_omg_bie_stage_bundle,
)
from volumential.fmm._omg_bie_kernels._csr_smoothers import (
    mg_apply_leaf_block_jacobi_lir_kernel,
    mg_apply_leaf_ras_lir_kernel,
    mg_apply_vertex_sheet_block_lir_kernel,
    mg_batched_leaf_topo_bfs_lir_kernel,
    mg_compute_block_norms_lir_kernel,
    mg_csr_gs_sweep_lir_kernel,
    mg_extract_leaf_curl_csr_lir_kernel,
    mg_leaf_curl_spmm_batched_lir_kernel,
)
from volumential.fmm._omg_bie_kernels._dispatch import (
    OmgBieHelperLibrary,
    load_omg_bie_aot_helpers,
    omg_bie_aot_helpers_available,
)
from volumential.fmm._omg_bie_kernels._ext_builders import (
    _OMG_EXT_C_SOURCE,
    EXTERNAL_C_HELPER_RATIONALE,
    _omg_ext_func_specs,
)
from volumential.fmm._omg_bie_kernels._leaf_projection import (
    mg_project_leaf_list1_lir_kernel,
    mg_project_maue_leaf_diag_sparse_lir_kernel,
    mg_project_maue_leaf_list1_lir_kernel,
    mg_project_vec_leaf_list1_lir_kernel,
)
from volumential.fmm._omg_bie_kernels._linalg_kernels import (
    compiled_small_cholesky_inv,
    compiled_small_inv,
    compiled_small_lu_solve,
    compiled_small_rrqr_id,
    mg_batch_invert_blocks_lir_kernel,
    mg_batch_ras_own_rows_lir_kernel,
    mg_batched_bounded_skel_id_lir_kernel,
)
from volumential.fmm._omg_bie_kernels._pair_eval import (
    mg_eval_list2_scalar_lir_kernel,
    mg_eval_list2_vec_lir_kernel,
    mg_eval_maue_pairs_lir_kernel,
    mg_eval_tri_near_pairs_lir_kernel,
    mg_eval_vec_leaf_pairs_lir_kernel,
    mg_eval_vec_tri_near_pairs_lir_kernel,
)
from volumential.fmm._omg_bie_kernels._poly_kernels import (
    _DIM_KERNELS,
    _DUMMY_F64,
    _DUMMY_I8,
    _DUMMY_I32,
    _DUMMY_I64,
    _OMG_BIE_KERNELS,
    _OUTER_LOOP_NAME,
    _apply_omg_bie_c_schedule,
    _specialize_omg_bie_kernel,
    mg_apply_box_l1_kernel,
    mg_apply_box_l12_kernel,
    mg_apply_bsr_matvec_k_kernel,
    mg_apply_vec_far_direct_kernel,
    mg_apply_vec_list2_dl_kernel,
    mg_apply_vec_list2_sl_kernel,
    mg_apply_vertex_sheet_unsplit_kernel,
    mg_galerkin_upward_stage1_kernel,
    mg_galerkin_upward_stage2_kernel,
    mg_hat_gather_kernel,
    mg_hat_scatter_add_csr_kernel,
    mg_leaf_curl_spmm_kernel,
    mg_modal_to_skel_kernel,
    mg_skel_to_modal_add_kernel,
    mg_symmetrize_box_pairs_kernel,
    native_c_omg_bie_kernel,
    omg_bie_schedule,
    rows_view,
    set_omg_omp_threads,
)


__all__ = [
    "EXTERNAL_C_HELPER_RATIONALE", "_DIM_KERNELS", "_DUMMY_F64", "_DUMMY_I8",
    "_DUMMY_I32", "_DUMMY_I64", "_OMG_BIE_KERNELS", "_OMG_EXT_C_SOURCE",
    "_OMG_LIR_KERNELS", "_OUTER_LOOP_NAME", "OmgBieHelperLibrary",
    "_apply_omg_bie_c_schedule", "_omg_ext_func_specs",
    "_specialize_omg_bie_kernel", "compiled_small_cholesky_inv",
    "compiled_small_inv", "compiled_small_lu_solve", "compiled_small_rrqr_id",
    "load_omg_bie_aot_helpers", "load_omg_bie_stage_bundle",
    "mg_apply_box_l1_kernel", "mg_apply_box_l12_kernel",
    "mg_apply_bsr_matvec_k_kernel", "mg_apply_leaf_block_jacobi_lir_kernel",
    "mg_apply_leaf_ras_lir_kernel", "mg_apply_vec_far_direct_kernel",
    "mg_apply_vec_list2_dl_kernel", "mg_apply_vec_list2_sl_kernel",
    "mg_apply_vertex_sheet_block_lir_kernel",
    "mg_apply_vertex_sheet_unsplit_kernel", "mg_batch_invert_blocks_lir_kernel",
    "mg_batch_ras_own_rows_lir_kernel", "mg_batched_bounded_skel_id_lir_kernel",
    "mg_batched_leaf_topo_bfs_lir_kernel", "mg_compute_block_norms_lir_kernel",
    "mg_csr_gs_sweep_lir_kernel", "mg_eval_list2_scalar_lir_kernel",
    "mg_eval_list2_vec_lir_kernel", "mg_eval_maue_pairs_lir_kernel",
    "mg_eval_tri_near_pairs_lir_kernel", "mg_eval_vec_leaf_pairs_lir_kernel",
    "mg_eval_vec_tri_near_pairs_lir_kernel",
    "mg_extract_leaf_curl_csr_lir_kernel", "mg_galerkin_upward_stage1_kernel",
    "mg_galerkin_upward_stage2_kernel", "mg_hat_gather_kernel",
    "mg_hat_scatter_add_csr_kernel", "mg_leaf_curl_spmm_batched_lir_kernel",
    "mg_leaf_curl_spmm_kernel", "mg_modal_to_skel_kernel",
    "mg_project_leaf_list1_lir_kernel",
    "mg_project_maue_leaf_diag_sparse_lir_kernel",
    "mg_project_maue_leaf_list1_lir_kernel",
    "mg_project_vec_leaf_list1_lir_kernel", "mg_skel_to_modal_add_kernel",
    "mg_symmetrize_box_pairs_kernel", "native_c_omg_bie_kernel",
    "omg_bie_aot_helpers_available", "omg_bie_schedule", "rows_view",
    "set_omg_omp_threads",
]
