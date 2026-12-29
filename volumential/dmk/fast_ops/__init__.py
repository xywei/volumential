# SPDX-License-Identifier: MIT
"""High-throughput Loopty kernels for symmetric plane-wave, octant, and FP16 DMK ops.

Provides mathematically exact, device-resident ``loopty`` kernels and OpenCL
wrappers that accelerate the dominant 3D DMK solver bottlenecks without
changing any numerical approximation:

- **Even/odd real-split symmetric 3D plane-wave transforms**
  (:func:`dmk_sym_proxy2pw_3d`, :func:`dmk_sym_pw2proxy_3d`): exploits exact
  antisymmetry of proxy nodes (``x[P - 1 - p] = -x[p]``) and symmetric
  Fourier grids (``k[-m] = -k[m]``) to cut FLOPs by **4x** using pure real
  arithmetic, fused L1-prefolded 2-kernel passes on CPU, and coalesced
  3-stage real kernels on GPU.
- **Fused indexed FP16 pack+scatter** (:func:`scatter_pack_fp16_boxes`):
  replaces multi-kernel copy + unpack + absmax + quantize + dual-scatter
  sequences with a single fused kernel and zero intermediate allocations.
- **Tree-factored 3D octant transfers** (:func:`dmk_real_contract_axis`,
  :func:`dmk_gather_octants_3d`, :func:`dmk_scatter_octants_3d`,
  :func:`dmk_gather_octant_leaves_3d`, :func:`dmk_scatter_octant_leaves_3d`):
  factors 8-octant 3D parent/child and leaf/parent tensor contractions into
  three 1D sweeps (1.71x fewer FLOPs for Proxy2Parent/Parent2Child and
  3.0--3.5x fewer FLOPs for Leaf2Parent/Parent2Leaf) with fused octant I/O.
"""

from __future__ import annotations

import contextlib
from collections.abc import (
    Sequence,  # noqa: F401 (get_type_hints on rebound exports)
)
from typing import TYPE_CHECKING, Any  # noqa: F401 (get_type_hints on rebound exports)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)

from volumential.dmk.fast_ops._common import (
    _CPU_SYM_PW_SCRATCH_CAP as _CPU_SYM_PW_SCRATCH_CAP,
    T_cplx as T_cplx,
    T_idx as T_idx,
    T_val as T_val,
    _decode_fp16_bits as _decode_fp16_bits,
    _encode_fp16_bits_from_scratch as _encode_fp16_bits_from_scratch,
    _require_pyopencl as _require_pyopencl,
    build_symmetric_pw_half_inv_mats,
    build_symmetric_pw_real_mats,
    n_ch as n_ch,
    n_dst as n_dst,
    n_full as n_full,
    n_in as n_in,
    n_inner as n_inner,
    n_m as n_m,
    n_nh as n_nh,
    n_out as n_out,
    n_outer as n_outer,
    n_p as n_p,
    n_pe as n_pe,
    n_po as n_po,
    n_pts as n_pts,
    n_q as n_q,
    n_sel as n_sel,
    n_src as n_src,
    nb as nb,
    q_ord as q_ord,
)
from volumential.dmk.fast_ops._launchers import (
    _launch_2d_fast as _launch_2d_fast,
    dmk_gather_octant_leaves_3d,
    dmk_gather_octants_3d,
    dmk_real_contract_axis,
    dmk_scatter_octant_leaves_3d,
    dmk_scatter_octants_3d,
    dmk_sym_proxy2pw_3d,
    dmk_sym_pw2proxy_3d,
    scatter_pack_fp16_boxes,
    transpose_3d_batch,
)
from volumential.dmk.fast_ops._pw_kernels import (
    p2pw_sym_ax0_prefold_cpu_kernel,
    p2pw_sym_ax21_fused_cpu_kernel,
    p2pw_sym_planar_full_gpu_kernel,
    p2pw_sym_planar_to_cplx_gpu_kernel,
    p2pw_sym_real_half_kernel,
    pw2p_sym_ax0_prefold_cpu_kernel,
    pw2p_sym_ax12_fused_cpu_kernel,
    pw2p_sym_cplx_to_planar_gpu_kernel,
    pw2p_sym_half_real_kernel,
    pw2p_sym_planar_full_gpu_kernel,
)
from volumential.dmk.fast_ops._schedules import (
    _gpu_3d_sym_sched as _gpu_3d_sym_sched,
    dmk_gather_octant_leaves_3d_schedule,
    dmk_gather_octants_3d_schedule,
    dmk_real_contract_last_cpu_schedule,
    dmk_real_contract_mid_cpu_schedule,
    dmk_scatter_octant_leaves_3d_schedule,
    dmk_scatter_octants_3d_schedule,
    p2pw_sym_ax0_prefold_cpu_schedule,
    p2pw_sym_ax21_fused_cpu_schedule,
    p2pw_sym_planar_full_gpu_schedule,
    p2pw_sym_real_half_schedule,
    pw2p_sym_ax0_prefold_cpu_schedule,
    pw2p_sym_ax12_fused_cpu_schedule,
    pw2p_sym_full_gpu_schedule,
    pw2p_sym_half_real_schedule,
    scatter_pack_fp16_boxes_schedule,
    transpose_3d_batch_schedule,
)
from volumential.dmk.fast_ops._tree_kernels import (
    dmk_gather_octant_leaves_3d_fp16_kernel,
    dmk_gather_octant_leaves_3d_fp16_unweighted_kernel,
    dmk_gather_octant_leaves_3d_kernel,
    dmk_gather_octant_leaves_3d_unweighted_kernel,
    dmk_gather_octants_3d_fp16_kernel,
    dmk_gather_octants_3d_kernel,
    dmk_real_contract_last_cpu_kernel,
    dmk_real_contract_mid_cpu_kernel,
    dmk_scatter_octant_leaves_3d_kernel,
    dmk_scatter_octants_3d_fp16_kernel,
    dmk_scatter_octants_3d_kernel,
    scatter_pack_fp16_boxes_kernel,
    transpose_3d_batch_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl  # noqa: F401
    import pyopencl.array as cla  # noqa: F401


__all__ = [
    "build_symmetric_pw_half_inv_mats",
    "build_symmetric_pw_real_mats",
    "dmk_gather_octant_leaves_3d",
    "dmk_gather_octant_leaves_3d_fp16_kernel",
    "dmk_gather_octant_leaves_3d_fp16_unweighted_kernel",
    "dmk_gather_octant_leaves_3d_kernel",
    "dmk_gather_octant_leaves_3d_schedule",
    "dmk_gather_octant_leaves_3d_unweighted_kernel",
    "dmk_gather_octants_3d",
    "dmk_gather_octants_3d_fp16_kernel",
    "dmk_gather_octants_3d_kernel",
    "dmk_gather_octants_3d_schedule",
    "dmk_real_contract_axis",
    "dmk_real_contract_last_cpu_kernel",
    "dmk_real_contract_last_cpu_schedule",
    "dmk_real_contract_mid_cpu_kernel",
    "dmk_real_contract_mid_cpu_schedule",
    "dmk_scatter_octant_leaves_3d",
    "dmk_scatter_octant_leaves_3d_kernel",
    "dmk_scatter_octant_leaves_3d_schedule",
    "dmk_scatter_octants_3d",
    "dmk_scatter_octants_3d_fp16_kernel",
    "dmk_scatter_octants_3d_kernel",
    "dmk_scatter_octants_3d_schedule",
    "dmk_sym_proxy2pw_3d",
    "dmk_sym_pw2proxy_3d",
    "p2pw_sym_ax0_prefold_cpu_kernel",
    "p2pw_sym_ax0_prefold_cpu_schedule",
    "p2pw_sym_ax21_fused_cpu_kernel",
    "p2pw_sym_ax21_fused_cpu_schedule",
    "p2pw_sym_planar_full_gpu_kernel",
    "p2pw_sym_planar_full_gpu_schedule",
    "p2pw_sym_planar_to_cplx_gpu_kernel",
    "p2pw_sym_real_half_kernel",
    "p2pw_sym_real_half_schedule",
    "pw2p_sym_ax0_prefold_cpu_kernel",
    "pw2p_sym_ax0_prefold_cpu_schedule",
    "pw2p_sym_ax12_fused_cpu_kernel",
    "pw2p_sym_ax12_fused_cpu_schedule",
    "pw2p_sym_cplx_to_planar_gpu_kernel",
    "pw2p_sym_full_gpu_schedule",
    "pw2p_sym_half_real_kernel",
    "pw2p_sym_half_real_schedule",
    "pw2p_sym_planar_full_gpu_kernel",
    "scatter_pack_fp16_boxes",
    "scatter_pack_fp16_boxes_kernel",
    "scatter_pack_fp16_boxes_schedule",
    "transpose_3d_batch",
    "transpose_3d_batch_kernel",
    "transpose_3d_batch_schedule",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
