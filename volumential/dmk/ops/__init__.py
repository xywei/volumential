# SPDX-License-Identifier: MIT
"""Device-resident Loopty kernels and OpenCL wrappers for multilevel DMK."""

from __future__ import annotations

import contextlib

from volumential._runtime.device import resolve_transform_kind
from volumential._runtime.tensor_ops import (
    contract_axis,
    gather_boxes,
    gather_leaf_particles,
    permute_leaf_local_schedule as permute_leaf_local_schedule,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)
from volumential.dmk.ops import (
    _common as _c,
    _kernels as _k,
    pw as _pw,
    schedules as _sc,
)
from volumential.dmk.ops._common import split_neighbor_sentinels
from volumential.dmk.ops.pw import (
    dmk_fill_contiguous_leaf_weights,
    dmk_fill_uniform_leaf_gather,
    dmk_permute_channels,
    dmk_verify_uniform_leaf_axis,
    pw_colleague_translate,
    pw_colleague_translate_batch,
    pw_directional_colleague_translate,
    pw_directional_colleague_translate_batch,
)
from volumential.dmk.ops.sog import (
    _run_chunked_sog_sweeps as _run_chunked_sog_sweeps,
    box_dmk_apply_laplacian_tail,
    box_dmk_apply_laplacian_tail_batch,
    box_dmk_csr_sog,
    box_dmk_csr_sog_batch,
    box_dmk_directional_sog,
    box_dmk_directional_sog_batch,
    box_dmk_sog_self,
    box_dmk_sog_self_batch,
)


for _n in (
    "_CPU_FUSED_SOG_SELF_CAP", "_SOG_TRANSPOSE_PERM_CACHE",
    "_get_sog_transpose_perm_dev", "_gpu_3d_group_schedule",
    "_pw_axis_shift_schedule_impl", "_require_pyopencl",
    "_sog_sweep_schedule_impl", "_validate_transform",
    "T_idx", "T_out", "T_shift", "T_src", "T_sym", "T_val",
    "n_ax", "n_boxes", "n_cases", "n_ch", "n_ch_outer", "n_in", "n_in_boxes",
    "n_inner", "n_levs", "n_m", "n_out", "n_out_boxes", "n_outer", "n_pairs",
    "n_pts", "n_q", "n_rhs", "n_sc0", "n_sc1", "n_sc2", "n_src", "n_tgt",
    "nk0", "nk1", "nk2", "pairs", "q_ord",
):
    globals()[_n] = getattr(_c, _n)
for _n in (
    "_finish_empty_out", "_launch_2d", "_prepare_directional_neighbors",
    "_prepare_pair_shift_ids", "_resolve_out_buffer", "_validate_leaf_cube",
    "_validate_leaf_cube_batch", "_validate_pw_src_sym",
    "_validate_pw_src_sym_batch",
):
    globals()[_n] = getattr(_pw, _n)
for _mod in (_k, _sc):
    for _n, _o in vars(_mod).items():
        if _n.endswith(("_kernel", "_schedule")):
            globals()[_n] = _o

__all__ = [
    "box_dmk_apply_laplacian_tail", "box_dmk_apply_laplacian_tail_batch",
    "box_dmk_csr_sog", "box_dmk_csr_sog_axis_first_kernel",
    "box_dmk_csr_sog_axis_mid_kernel", "box_dmk_csr_sog_axis_schedule",
    "box_dmk_csr_sog_batch", "box_dmk_csr_sog_reduce_kernel",
    "box_dmk_csr_sog_reduce_schedule", "box_dmk_directional_sog",
    "box_dmk_directional_sog_batch", "box_dmk_laplacian_2d_batch_self_kernel",
    "box_dmk_laplacian_2d_batch_step_kernel", "box_dmk_laplacian_2d_self_kernel",
    "box_dmk_laplacian_2d_step_kernel", "box_dmk_laplacian_3d_batch_self_kernel",
    "box_dmk_laplacian_3d_batch_step_kernel", "box_dmk_laplacian_3d_self_kernel",
    "box_dmk_laplacian_3d_step_kernel", "box_dmk_laplacian_batch_schedule",
    "box_dmk_laplacian_schedule", "box_dmk_scaled_add_batch_kernel",
    "box_dmk_scaled_add_batch_schedule", "box_dmk_scaled_add_kernel",
    "box_dmk_scaled_add_schedule", "box_dmk_sog_reduce_kernel",
    "box_dmk_sog_reduce_schedule", "box_dmk_sog_self",
    "box_dmk_sog_self_2d_fused_kernel", "box_dmk_sog_self_3d_fused_kernel",
    "box_dmk_sog_self_batch", "box_dmk_sog_self_fused_schedule",
    "box_dmk_sog_self_reduce_kernel", "box_dmk_sog_self_reduce_schedule",
    "box_dmk_sog_self_sweep_first_kernel", "box_dmk_sog_self_sweep_mid_kernel",
    "box_dmk_sog_self_sweep_schedule", "box_dmk_sog_sweep_first_kernel",
    "box_dmk_sog_sweep_mid_kernel", "box_dmk_sog_sweep_schedule",
    "contract_axis", "dmk_fill_contiguous_leaf_weights",
    "dmk_fill_contiguous_leaf_weights_kernel",
    "dmk_fill_contiguous_leaf_weights_schedule", "dmk_fill_uniform_leaf_gather",
    "dmk_fill_uniform_leaf_gather_kernel",
    "dmk_fill_uniform_leaf_gather_schedule", "dmk_permute_channels",
    "dmk_permute_channels_kernel", "dmk_permute_channels_schedule",
    "dmk_verify_uniform_leaf_axis", "dmk_verify_uniform_leaf_axis_kernel",
    "dmk_verify_uniform_leaf_axis_schedule", "gather_boxes",
    "gather_leaf_particles", "pw_axis_shift_kernel", "pw_axis_shift_schedule",
    "pw_axis_shift_slice_kernel", "pw_axis_shift_slice_schedule",
    "pw_axis_shift_symbol_batch_kernel", "pw_axis_shift_symbol_batch_schedule",
    "pw_axis_shift_symbol_kernel", "pw_axis_shift_symbol_schedule",
    "pw_colleague_translate", "pw_colleague_translate_2d_batch_kernel",
    "pw_colleague_translate_2d_kernel", "pw_colleague_translate_3d_batch_kernel",
    "pw_colleague_translate_3d_kernel", "pw_colleague_translate_batch",
    "pw_colleague_translate_batch_schedule", "pw_colleague_translate_schedule",
    "pw_directional_colleague_translate",
    "pw_directional_colleague_translate_batch", "resolve_transform_kind",
    "scale_sog_mats_kernel", "scale_sog_mats_schedule",
    "scatter_add_leaf_particles", "scatter_boxes", "split_neighbor_sentinels",
    "split_optional_index_kernel", "split_optional_index_schedule",
    "tensor_contract_nd",
]
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _mod, _n, _o
