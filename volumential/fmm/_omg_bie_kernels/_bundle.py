# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` builder for OMG-BIE LIR kernels."""

from __future__ import annotations

import threading
from typing import Any

from loopty import Schedule, StageBundle

from volumential.fmm._omg_bie_kernels._csr_smoothers import (
    mg_apply_leaf_block_jacobi_lir_kernel,
    mg_apply_leaf_ras_lir_kernel,
    mg_apply_vertex_sheet_block_lir_kernel,
    mg_compute_block_norms_lir_kernel,
    mg_csr_gs_sweep_lir_kernel,
    mg_leaf_curl_spmm_batched_lir_kernel,
)
from volumential.fmm._omg_bie_kernels._leaf_projection import (
    mg_project_leaf_list1_lir_kernel,
    mg_project_maue_leaf_diag_sparse_lir_kernel,
    mg_project_maue_leaf_list1_lir_kernel,
    mg_project_vec_leaf_list1_lir_kernel,
)
from volumential.fmm._omg_bie_kernels._linalg_kernels import (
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


_OMG_LIR_KERNELS: dict[str, Any] = {
    "csr_gs_sweep": mg_csr_gs_sweep_lir_kernel,
    "vertex_sheet_block": mg_apply_vertex_sheet_block_lir_kernel,
    "leaf_block_jacobi": mg_apply_leaf_block_jacobi_lir_kernel,
    "leaf_ras": mg_apply_leaf_ras_lir_kernel,
    "leaf_curl_spmm_batched": mg_leaf_curl_spmm_batched_lir_kernel,
    "compute_block_norms": mg_compute_block_norms_lir_kernel,
    "eval_tri_near_pairs": mg_eval_tri_near_pairs_lir_kernel,
    "eval_maue_pairs": mg_eval_maue_pairs_lir_kernel,
    "eval_vec_tri_near_pairs": mg_eval_vec_tri_near_pairs_lir_kernel,
    "eval_vec_leaf_pairs": mg_eval_vec_leaf_pairs_lir_kernel,
    "eval_list2_scalar": mg_eval_list2_scalar_lir_kernel,
    "eval_list2_vec": mg_eval_list2_vec_lir_kernel,
    "project_leaf_list1": mg_project_leaf_list1_lir_kernel,
    "project_vec_leaf_list1": mg_project_vec_leaf_list1_lir_kernel,
    "project_maue_leaf_list1": mg_project_maue_leaf_list1_lir_kernel,
    "project_maue_leaf_diag_sparse": mg_project_maue_leaf_diag_sparse_lir_kernel,
    "batch_invert_blocks": mg_batch_invert_blocks_lir_kernel,
    "batch_ras_own_rows": mg_batch_ras_own_rows_lir_kernel,
    "batched_bounded_skel_id": mg_batched_bounded_skel_id_lir_kernel,
}

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"initialized": False, "bundle": None}


def _build_omg_stage_schedules() -> dict[str, Schedule]:
    """Build checked :class:`~loopty.Schedule` entries for all 19 LIR kernels."""
    return {
        "csr_gs_sweep": Schedule(mg_csr_gs_sweep_lir_kernel),
        "vertex_sheet_block": Schedule(mg_apply_vertex_sheet_block_lir_kernel),
        "leaf_block_jacobi": Schedule(
            mg_apply_leaf_block_jacobi_lir_kernel
        ).schedule_dynamic(
            "b",
            policy="guided",
            waive_reason="disjoint leaf ranges [starts[b], ends[b])",
        ),
        "leaf_ras": Schedule(mg_apply_leaf_ras_lir_kernel).schedule_dynamic(
            "b",
            policy="guided",
            waive_reason="disjoint leaf ranges [starts[b], ends[b])",
        ),
        "leaf_curl_spmm_batched": Schedule(
            mg_leaf_curl_spmm_batched_lir_kernel
        ).schedule_dynamic(
            "b",
            policy="guided",
            waive_reason="disjoint leaf output slices at cproj_offsets[b]",
        ),
        "compute_block_norms": Schedule(
            mg_compute_block_norms_lir_kernel
        ).schedule_dynamic(
            "b",
            policy="guided",
            waive_reason="disjoint block workspaces and out_norms[b]",
        ),
        "eval_tri_near_pairs": Schedule(
            mg_eval_tri_near_pairs_lir_kernel
        ).schedule_dynamic(
            "p",
            policy="guided",
            waive_reason="disjoint pair outputs out_blocks[p]",
        ),
        "eval_maue_pairs": Schedule(
            mg_eval_maue_pairs_lir_kernel
        ).schedule_dynamic(
            "p",
            policy="guided",
            waive_reason="disjoint pair outputs out_blocks[p]",
        ),
        "eval_vec_tri_near_pairs": Schedule(
            mg_eval_vec_tri_near_pairs_lir_kernel
        ).schedule_dynamic(
            "p",
            policy="guided",
            waive_reason="disjoint pair outputs out_blocks[p]",
        ),
        "eval_vec_leaf_pairs": Schedule(
            mg_eval_vec_leaf_pairs_lir_kernel
        ).schedule_dynamic(
            "kp",
            policy="guided",
            waive_reason="disjoint pair slices at out_offsets[kp]",
        ),
        "eval_list2_scalar": Schedule(
            mg_eval_list2_scalar_lir_kernel
        ).schedule_dynamic(
            "loc_p",
            policy="guided",
            waive_reason="disjoint pair/mirror slots and chunk workspaces",
        ),
        "eval_list2_vec": Schedule(
            mg_eval_list2_vec_lir_kernel
        ).schedule_dynamic(
            "loc_p",
            policy="guided",
            waive_reason="disjoint pair outputs and chunk workspaces",
        ),
        "project_leaf_list1": Schedule(
            mg_project_leaf_list1_lir_kernel
        ).schedule_dynamic(
            "loc_p",
            policy="guided",
            waive_reason=(
                "disjoint pair outputs, diag_out[bt==bs], and chunk workspaces"
            ),
        ),
        "project_vec_leaf_list1": Schedule(
            mg_project_vec_leaf_list1_lir_kernel
        ).schedule_dynamic(
            "loc_p",
            policy="guided",
            waive_reason=(
                "disjoint pair outputs, diag_out[bt==bs], and chunk workspaces"
            ),
        ),
        "project_maue_leaf_list1": Schedule(
            mg_project_maue_leaf_list1_lir_kernel
        ).schedule_dynamic(
            "loc_p",
            policy="guided",
            waive_reason="disjoint pair/mirror outputs and chunk workspaces",
        ),
        "project_maue_leaf_diag_sparse": Schedule(
            mg_project_maue_leaf_diag_sparse_lir_kernel
        ).schedule_dynamic(
            "loc_b",
            policy="guided",
            waive_reason="disjoint leaf diagonal slices and chunk workspaces",
        ),
        "batch_invert_blocks": Schedule(
            mg_batch_invert_blocks_lir_kernel
        ).schedule_dynamic(
            "loc_b",
            policy="guided",
            waive_reason="disjoint block slices and bounded chunk workspaces",
        ),
        "batch_ras_own_rows": Schedule(
            mg_batch_ras_own_rows_lir_kernel
        ).schedule_dynamic(
            "loc_p",
            policy="guided",
            waive_reason="disjoint patch slices and bounded chunk workspaces",
        ),
        "batched_bounded_skel_id": Schedule(
            mg_batched_bounded_skel_id_lir_kernel
        ).schedule_dynamic(
            "b",
            policy="guided",
            waive_reason="disjoint box workspaces and output slices",
        ),
    }


def load_omg_bie_stage_bundle() -> Any | None:
    """Compile (once, 1 ``cc`` call, disk-cached) the OMG ``StageBundle``."""
    if _BUNDLE_STATE["initialized"]:
        return _BUNDLE_STATE["bundle"]
    with _BUNDLE_LOCK:
        if _BUNDLE_STATE["initialized"]:
            return _BUNDLE_STATE["bundle"]
        stages = _build_omg_stage_schedules()
        compiled: Any | None = None
        for omp, nat in ((True, True), (False, True), (False, False)):
            try:
                bundle = StageBundle.from_stages(
                    stages,
                    name="volumential_omg_bie_v020",
                    openmp=omp,
                    opt_level=3,
                    native=nat,
                    extra_flags=(
                        "-funroll-loops",
                        "-fno-math-errno",
                        "-fno-trapping-math",
                    ),
                    cache=True,
                )
                compiled = bundle.compile()
                break
            except Exception:
                continue
        _BUNDLE_STATE["bundle"] = compiled
        _BUNDLE_STATE["initialized"] = True
        return _BUNDLE_STATE["bundle"]
