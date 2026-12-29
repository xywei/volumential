# SPDX-License-Identifier: MIT
"""Device-resident ``loopty 0.11`` kernels and OpenCL wrappers for multilevel DMK.

Implements all DMK-specific OpenCL execution primitives as top-level
polymorphic ``loopty.kernel`` definitions with checked CPU and GPU schedules
launched directly via ``Schedule.launch(..., auto_events=True)``:

- :func:`pw_colleague_translate`: general count-free ``Ragged`` CSR colleague
  plane-wave translation supporting scalar (``1x1``) and matrix/dyadic
  (``n_out x n_in``) Fourier symbols in 2D and 3D.
- :func:`pw_directional_colleague_translate`: factored 1D directional
  plane-wave colleague translation on complete Cartesian non-leaf lattices
  with Hermitian half-space symmetry and pre-split neighbor sentinel masks.
- :func:`box_dmk_directional_sog`, :func:`box_dmk_sog_self`, and
  :func:`box_dmk_csr_sog`: uniform, fused self-only, and 2:1 adaptive Box-DMK
  Sum-of-Gaussians (SOG) local sweeps with branch-free vectorized CPU schedules
  and coalesced/``__local`` GPU schedules.
- :func:`box_dmk_apply_laplacian_tail`: fused leaf-box Laplacian asymptotic
  tail correction.

Generic tensor and leaf-particle primitives (``contract_axis``,
``tensor_contract_nd``, ``gather_boxes``, ``scatter_boxes``,
``gather_leaf_particles``, ``scatter_add_leaf_particles``) are
re-exported from ``volumential._runtime.tensor_ops``."""

from __future__ import annotations

import contextlib

from volumential._runtime.device import (
    resolve_transform_kind as resolve_transform_kind,
)
from volumential._runtime.tensor_ops import (
    contract_axis as contract_axis,
    gather_boxes as gather_boxes,
    gather_leaf_particles as gather_leaf_particles,
    permute_leaf_local_schedule as permute_leaf_local_schedule,
    scatter_add_leaf_particles as scatter_add_leaf_particles,
    scatter_boxes as scatter_boxes,
    tensor_contract_nd as tensor_contract_nd,
)
from volumential.dmk.ops._common import (
    _CPU_FUSED_SOG_SELF_CAP as _CPU_FUSED_SOG_SELF_CAP,
    _SOG_TRANSPOSE_PERM_CACHE as _SOG_TRANSPOSE_PERM_CACHE,
    T_idx as T_idx,
    T_out as T_out,
    T_shift as T_shift,
    T_src as T_src,
    T_sym as T_sym,
    T_val as T_val,
    _get_sog_transpose_perm_dev as _get_sog_transpose_perm_dev,
    _gpu_3d_group_schedule as _gpu_3d_group_schedule,
    _pw_axis_shift_schedule_impl as _pw_axis_shift_schedule_impl,
    _require_pyopencl as _require_pyopencl,
    _sog_sweep_schedule_impl as _sog_sweep_schedule_impl,
    _validate_transform as _validate_transform,
    n_ax as n_ax,
    n_boxes as n_boxes,
    n_cases as n_cases,
    n_ch as n_ch,
    n_ch_outer as n_ch_outer,
    n_in as n_in,
    n_in_boxes as n_in_boxes,
    n_inner as n_inner,
    n_levs as n_levs,
    n_m as n_m,
    n_out as n_out,
    n_out_boxes as n_out_boxes,
    n_outer as n_outer,
    n_pairs as n_pairs,
    n_pts as n_pts,
    n_q as n_q,
    n_rhs as n_rhs,
    n_sc0 as n_sc0,
    n_sc1 as n_sc1,
    n_sc2 as n_sc2,
    n_src as n_src,
    n_tgt as n_tgt,
    nk0 as nk0,
    nk1 as nk1,
    nk2 as nk2,
    pairs as pairs,
    q_ord as q_ord,
    split_neighbor_sentinels,
)
from volumential.dmk.ops._kernels_pw import (
    dmk_fill_contiguous_leaf_weights_kernel,
    dmk_fill_uniform_leaf_gather_kernel,
    dmk_permute_channels_kernel,
    dmk_verify_uniform_leaf_axis_kernel,
    pw_axis_shift_kernel,
    pw_axis_shift_slice_kernel,
    pw_axis_shift_symbol_batch_kernel,
    pw_axis_shift_symbol_kernel,
    pw_colleague_translate_2d_batch_kernel,
    pw_colleague_translate_2d_kernel,
    pw_colleague_translate_3d_batch_kernel,
    pw_colleague_translate_3d_kernel,
    scale_sog_mats_kernel,
    split_optional_index_kernel,
)
from volumential.dmk.ops._kernels_sog import (
    box_dmk_csr_sog_axis_first_kernel,
    box_dmk_csr_sog_axis_mid_kernel,
    box_dmk_csr_sog_reduce_kernel,
    box_dmk_laplacian_2d_batch_self_kernel,
    box_dmk_laplacian_2d_batch_step_kernel,
    box_dmk_laplacian_2d_self_kernel,
    box_dmk_laplacian_2d_step_kernel,
    box_dmk_laplacian_3d_batch_self_kernel,
    box_dmk_laplacian_3d_batch_step_kernel,
    box_dmk_laplacian_3d_self_kernel,
    box_dmk_laplacian_3d_step_kernel,
    box_dmk_scaled_add_batch_kernel,
    box_dmk_scaled_add_kernel,
    box_dmk_sog_reduce_kernel,
    box_dmk_sog_self_2d_fused_kernel,
    box_dmk_sog_self_3d_fused_kernel,
    box_dmk_sog_self_reduce_kernel,
    box_dmk_sog_self_sweep_first_kernel,
    box_dmk_sog_self_sweep_mid_kernel,
    box_dmk_sog_sweep_first_kernel,
    box_dmk_sog_sweep_mid_kernel,
)
from volumential.dmk.ops._launch import (
    _finish_empty_out as _finish_empty_out,
    _launch_2d as _launch_2d,
    _prepare_directional_neighbors as _prepare_directional_neighbors,
    _prepare_pair_shift_ids as _prepare_pair_shift_ids,
    _resolve_out_buffer as _resolve_out_buffer,
    _validate_leaf_cube as _validate_leaf_cube,
    _validate_leaf_cube_batch as _validate_leaf_cube_batch,
    _validate_pw_src_sym as _validate_pw_src_sym,
    _validate_pw_src_sym_batch as _validate_pw_src_sym_batch,
)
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
from volumential.dmk.ops.schedules import (
    box_dmk_csr_sog_axis_schedule,
    box_dmk_csr_sog_reduce_schedule,
    box_dmk_laplacian_batch_schedule,
    box_dmk_laplacian_schedule,
    box_dmk_scaled_add_batch_schedule,
    box_dmk_scaled_add_schedule,
    box_dmk_sog_reduce_schedule,
    box_dmk_sog_self_fused_schedule,
    box_dmk_sog_self_reduce_schedule,
    box_dmk_sog_self_sweep_schedule,
    box_dmk_sog_sweep_schedule,
    dmk_fill_contiguous_leaf_weights_schedule,
    dmk_fill_uniform_leaf_gather_schedule,
    dmk_permute_channels_schedule,
    dmk_verify_uniform_leaf_axis_schedule,
    pw_axis_shift_schedule,
    pw_axis_shift_slice_schedule,
    pw_axis_shift_symbol_batch_schedule,
    pw_axis_shift_symbol_schedule,
    pw_colleague_translate_batch_schedule,
    pw_colleague_translate_schedule,
    scale_sog_mats_schedule,
    split_optional_index_schedule,
)
from volumential.dmk.ops.sog import (
    _run_chunked_sog_sweeps as _run_chunked_sog_sweeps,
    box_dmk_apply_laplacian_tail,
    box_dmk_csr_sog,
    box_dmk_directional_sog,
    box_dmk_sog_self,
)
from volumential.dmk.ops.sog_batch import (
    box_dmk_apply_laplacian_tail_batch,
    box_dmk_csr_sog_batch,
    box_dmk_directional_sog_batch,
    box_dmk_sog_self_batch,
)


__all__ = [
    "box_dmk_apply_laplacian_tail",
    "box_dmk_apply_laplacian_tail_batch",
    "box_dmk_csr_sog",
    "box_dmk_csr_sog_axis_first_kernel",
    "box_dmk_csr_sog_axis_mid_kernel",
    "box_dmk_csr_sog_axis_schedule",
    "box_dmk_csr_sog_batch",
    "box_dmk_csr_sog_reduce_kernel",
    "box_dmk_csr_sog_reduce_schedule",
    "box_dmk_directional_sog",
    "box_dmk_directional_sog_batch",
    "box_dmk_laplacian_2d_batch_self_kernel",
    "box_dmk_laplacian_2d_batch_step_kernel",
    "box_dmk_laplacian_2d_self_kernel",
    "box_dmk_laplacian_2d_step_kernel",
    "box_dmk_laplacian_3d_batch_self_kernel",
    "box_dmk_laplacian_3d_batch_step_kernel",
    "box_dmk_laplacian_3d_self_kernel",
    "box_dmk_laplacian_3d_step_kernel",
    "box_dmk_laplacian_batch_schedule",
    "box_dmk_laplacian_schedule",
    "box_dmk_scaled_add_batch_kernel",
    "box_dmk_scaled_add_batch_schedule",
    "box_dmk_scaled_add_kernel",
    "box_dmk_scaled_add_schedule",
    "box_dmk_sog_reduce_kernel",
    "box_dmk_sog_reduce_schedule",
    "box_dmk_sog_self",
    "box_dmk_sog_self_2d_fused_kernel",
    "box_dmk_sog_self_3d_fused_kernel",
    "box_dmk_sog_self_batch",
    "box_dmk_sog_self_fused_schedule",
    "box_dmk_sog_self_reduce_kernel",
    "box_dmk_sog_self_reduce_schedule",
    "box_dmk_sog_self_sweep_first_kernel",
    "box_dmk_sog_self_sweep_mid_kernel",
    "box_dmk_sog_self_sweep_schedule",
    "box_dmk_sog_sweep_first_kernel",
    "box_dmk_sog_sweep_mid_kernel",
    "box_dmk_sog_sweep_schedule",
    "contract_axis",
    "dmk_fill_contiguous_leaf_weights",
    "dmk_fill_contiguous_leaf_weights_kernel",
    "dmk_fill_contiguous_leaf_weights_schedule",
    "dmk_fill_uniform_leaf_gather",
    "dmk_fill_uniform_leaf_gather_kernel",
    "dmk_fill_uniform_leaf_gather_schedule",
    "dmk_permute_channels",
    "dmk_permute_channels_kernel",
    "dmk_permute_channels_schedule",
    "dmk_verify_uniform_leaf_axis",
    "dmk_verify_uniform_leaf_axis_kernel",
    "dmk_verify_uniform_leaf_axis_schedule",
    "gather_boxes",
    "gather_leaf_particles",
    "pw_axis_shift_kernel",
    "pw_axis_shift_schedule",
    "pw_axis_shift_slice_kernel",
    "pw_axis_shift_slice_schedule",
    "pw_axis_shift_symbol_batch_kernel",
    "pw_axis_shift_symbol_batch_schedule",
    "pw_axis_shift_symbol_kernel",
    "pw_axis_shift_symbol_schedule",
    "pw_colleague_translate",
    "pw_colleague_translate_2d_batch_kernel",
    "pw_colleague_translate_2d_kernel",
    "pw_colleague_translate_3d_batch_kernel",
    "pw_colleague_translate_3d_kernel",
    "pw_colleague_translate_batch",
    "pw_colleague_translate_batch_schedule",
    "pw_colleague_translate_schedule",
    "pw_directional_colleague_translate",
    "pw_directional_colleague_translate_batch",
    "resolve_transform_kind",
    "scale_sog_mats_kernel",
    "scale_sog_mats_schedule",
    "scatter_add_leaf_particles",
    "scatter_boxes",
    "split_neighbor_sentinels",
    "split_optional_index_kernel",
    "split_optional_index_schedule",
    "tensor_contract_nd",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
