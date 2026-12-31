# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` builder for OMG-BIE LIR kernels."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from loopty import (
    Schedule,
    StageBundle,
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
    "batched_leaf_topo_bfs": mg_batched_leaf_topo_bfs_lir_kernel,
    "extract_leaf_curl_csr": mg_extract_leaf_curl_csr_lir_kernel,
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

# Kernels that specialize over (T_lir, is_c) or (T_lir,) for real + complex
_POLY_DTYPE_SPEC: dict[str, tuple[bool, str | None, str]] = {
    "csr_gs_sweep": (False, None, ""),
    "leaf_block_jacobi": (False, "b", "disjoint leaf ranges [starts[b], ends[b])"),
    "leaf_ras": (False, "b", "disjoint leaf ranges [starts[b], ends[b])"),
    "compute_block_norms": (True, "b", "disjoint block workspaces and out_norms[b]"),
    "eval_tri_near_pairs": (True, "p", "disjoint pair outputs out_blocks[p]"),
    "eval_list2_scalar": (True, "loc_p",
    "disjoint pair/mirror slots and workspaces"),
    "project_leaf_list1": (True, "loc_p",
    "disjoint pair/diag outputs and workspaces"),
    "batch_invert_blocks": (True, "loc_b", "disjoint block slices and workspaces"),
    "batch_ras_own_rows": (True, "loc_p", "disjoint patch slices and workspaces"),
}

_REAL_ONLY_PAR: dict[str, tuple[str | None, str]] = {
    "vertex_sheet_block": (None, ""),
    "batched_leaf_topo_bfs": (None, ""),
    "extract_leaf_curl_csr": ("b", "disjoint leaf raw/output slices"),
    "leaf_curl_spmm_batched": ("b",
    "disjoint leaf output slices at cproj_offsets[b]"),
    "eval_maue_pairs": ("p", "disjoint pair outputs out_blocks[p]"),
    "eval_vec_tri_near_pairs": ("p", "disjoint pair outputs out_blocks[p]"),
    "eval_vec_leaf_pairs": ("kp", "disjoint pair slices at out_offsets[kp]"),
    "eval_list2_vec": ("loc_p", "disjoint pair outputs and chunk workspaces"),
    "project_vec_leaf_list1": ("loc_p", "disjoint pair/diag outputs and workspaces"),
    "project_maue_leaf_list1": ("loc_p",
    "disjoint pair/mirror outputs and workspaces"),
    "project_maue_leaf_diag_sparse": ("loc_b", "disjoint leaf diagonal slices"),
    "batched_bounded_skel_id": ("b", "disjoint box workspaces and output slices"),
}

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"initialized": False, "bundle": None}


def _sched_with_par(kern: Any, loop_var: str | None, reason: str) -> Schedule:
    """Wrap *kern* in a :class:`~loopty.Schedule` with optional dynamic OpenMP."""
    sc = Schedule(kern)
    if loop_var is not None:
        sc = sc.schedule_dynamic(loop_var, policy="guided", waive_reason=reason)
    return sc


def _build_omg_stage_schedules() -> dict[str, Schedule]:
    """Build checked :class:`~loopty.Schedule` entries for all LIR stages."""
    stages: dict[str, Schedule] = {}
    for name, (has_isc, loop_var, reason) in _POLY_DTYPE_SPEC.items():
        base = _OMG_LIR_KERNELS[name]
        for suffix, dt, is_c in (
            ("", np.dtype("<f8"), False),
            ("_c16", np.dtype("<c16"), True),
        ):
            kw: dict[str, Any] = {"T_lir": dt}
            if has_isc:
                kw["is_c"] = is_c
            stages[f"{name}{suffix}"] = _sched_with_par(
                base.specialize(**kw), loop_var, reason
            )
    for name, (loop_var, reason) in _REAL_ONLY_PAR.items():
        stages[name] = _sched_with_par(_OMG_LIR_KERNELS[name], loop_var, reason)
    return stages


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
                    name="volumential_omg_bie_v021_c8g4",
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
