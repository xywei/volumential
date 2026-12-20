# SPDX-License-Identifier: MIT
"""Polymorphic ``loopty 0.11`` kernels and portable OpenCL schedules for PDE-conforming FMM.

All leaf-stage operators are concise, top-level polymorphic ``@kernel`` definitions
with statically checked CPU and GPU OpenCL schedules:

- ``pde_extract_modes`` and ``pde_extract_modes_box_scale``: gather selected
  Chebyshev modes from ``q^d`` tensors (optionally scaled per box).
- ``pde_verify_canonical_weights``: zero-temporary coalesced per-box check
  confirming ``src_weights == src_func * w`` without materializing
  ``O(N)`` inverse-weight or mask buffers.
- ``pde_box_disp_mass``: 2D Laplace rank-1 displacement mass per active box.
- ``pde_parity_matvec``, ``pde_parity_matvec_box_scale``, and
  ``pde_parity_matvec_out_scale``: :math:`2^d`-way parity-blocked CSR matvecs.
- ``pde_parity_block_gemm_gpu`` and ``pde_parity_block_gemm_box_scale_gpu``:
  coalesced box-register-tiled GPU parity-block GEMM kernels for octant-folded
  operators (``V_H_oct``, ``S_up_oct``, ``tail_oct``).
- ``pde_octant_butterfly_scatter``: reconstruct :math:`q^d` GL nodes from
  positive-octant parity sectors and scatter into tree-order potentials.
- ``pde_compressed_list1_csr``: unified count-free ragged CSR List 1 kernel
  using ``Schedule.expand_reduction`` for SIMD-ordered CPU execution and
  adaptive ``Schedule.parallel_for`` fallback on GPU.
- ``pde_compressed_list1_local_gpu``: cooperative ``__local``-staged GPU List 1
  kernel that loads each neighbor's source modes once per work-group and
  streams coalesced ``T_cases_T[case, m, h]`` tiles across warps.
- ``pde_compressed_list1_gpu_tiled``, ``pde_compressed_list1_gpu_outer``, and
  ``pde_compressed_list1_gpu_tiled_tail``: register-tiled and 2D outer-product
  register-blocked shared-stencil GPU List 1 kernels for large 3D harmonic
  bases (unbounded ``n_src`` and ``n_tgt``) with unit-stride coalesced
  ``T_cases_T[case, m, h]`` loads and zero ``__local`` or barrier overhead.
- ``pde_stream_case_list1``, ``pde_stream_case_list1_tiled``, and
  ``pde_stream_case_list1_outer_gpu``: single-case List 1 accumulation kernels
  driven by ``loopty.stream_batches`` for double-buffered host-streamed and
  resident hybrid high-order 3D tables without device VRAM blowup.
- ``pde_list1_svd_project``, ``pde_list1_svd_project_outer_gpu``,
  ``pde_list1_svd_project_tail_gpu``, ``pde_list1_svd_reconstruct``,
  ``pde_list1_svd_reconstruct_outer_gpu``, and
  ``pde_list1_svd_reconstruct_tail_gpu``: two-stage register-tiled and 2D
  outer-product coalesced low-rank SVD List 1 kernels
  (``tmp = (scale * src_l2) @ U_c`` followed by ``u_H += tmp @ V_c``) for
  adaptive orbit-level low-rank compression in both resident and streamed modes.
- ``pde_compressed_list1_add_disp``: rank-1 2D Laplace displacement sum.
- ``pde_direct_add_l2p`` and ``pde_gather_scale_slice``: zero-copy strided
  local-expansion prefix accumulation and tail gathering.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    Scratch,
    dims,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
    stream_batches,
)
from loopty.math import bit_and, exp2, imag, real, rshift, where

from volumential._runtime.device import (
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import (
    iter_csr_degree_buckets,
    next_pow2_at_least,
    parallel_1d,
    parallel_2d,
    select_1d_schedule,
    select_2d_schedule,
    specialize_schedule,
)
from volumential._runtime.tensor_ops import scatter_boxes
from volumential.fmm.pde_conforming.basis import (
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
)


T_val = DType("T_val", default=Real, kind="inexact")
T_in = DType("T_in", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")
T_scale = DType("T_scale", default=Real, kind="inexact")

#: Per-case byte threshold above which streamed/hybrid dense List 1 cases use
#: the 2D ``__local`` K-tiled GEMM kernel instead of zero-barrier register
#: tiling (16 MiB keeps 3D ``q <= 14`` dense cases L2-resident and barrier-free).
_STREAM_GEMM_L2_THRESHOLD_BYTES: int = 16 * 1024 * 1024

(
    n_boxes,
    n_q,
    n_modes,
    n_src,
    n_x_boxes,
    n_in,
    n_out,
    n_out_boxes,
    n_par,
    n_oct,
    n_pts,
    n_active_boxes,
    n_cases,
    n_tgt,
    n_tboxes,
    n_b,
    max_pairs,
    n_loc_boxes,
    n_copy,
    n_lev_boxes,
    n_slice,
    n_g,
    n_p,
    tile_b,
    k_max,
    n_h_tiles,
    n_m_tiles,
    reg_b,
    wg_y,
    reg_h,
    wg_x,
    tile_m,
    n_src_pad,
    n_tgt_pad,
    n_slots,
    n_lanes,
    reg_m,
    wg_m,
    n_m_pad,
    n_k_pad,
    n_n_pad,
    n_t_tgt,
    n_rank,
    n_sb,
    tile_h,
    wg_h,
) = dims(
    "n_boxes n_q n_modes n_src n_x_boxes n_in n_out n_out_boxes "
    "n_par n_oct n_pts n_active_boxes n_cases n_tgt n_tboxes n_b "
    "max_pairs n_loc_boxes n_copy n_lev_boxes n_slice n_g n_p tile_b k_max "
    "n_h_tiles n_m_tiles reg_b wg_y reg_h wg_x tile_m n_src_pad n_tgt_pad "
    "n_slots n_lanes reg_m wg_m n_m_pad n_k_pad n_n_pad n_t_tgt n_rank "
    "n_sb tile_h wg_h"
)


# {{{ Top-level loopty @kernel definitions


@kernel
def pde_extract_modes(
    x: Arr[Fin[n_boxes], Fin[n_q], T_val],
    mode_idx: Arr[Fin[n_modes], Fin[n_q]],
    out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Gather selected Chebyshev modal indices from full ``q^d`` box tensors."""
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = x[b, mode_idx[m]]


@kernel
def pde_extract_modes_box_scale(
    x: Arr[Fin[n_boxes], Fin[n_q], T_val],
    mode_idx: Arr[Fin[n_modes], Fin[n_q]],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Gather selected Chebyshev modes from ``q^d`` tensors with per-box scaling."""
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = box_scale[b] * x[b, mode_idx[m]]


@kernel
def pde_zero_2d(out: Arr[Fin[n_tboxes], Fin[n_tgt], T_val]):
    """Zero a 2D (possibly strided) device array."""
    for b in out.dom:
        for h in out.dom[b]:
            out[b, h] = 0.0


@kernel
def pde_verify_canonical_weights(
    n_b_iters: Nat,
    n_t_iters: Nat,
    b_off: Nat,
    t_off: Nat,
    src_w: Arr[Fin[n_pts], T_val],
    src_f: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    inv_w_unit: Arr[Fin[n_q], Real],
    inv_box_vol: Arr[Fin[n_active_boxes], Real],
    slot_diff: Arr[Fin[n_slots], Fin[n_lanes], Real],
    slot_ref: Arr[Fin[n_slots], Fin[n_lanes], Real],
    *,
    n_slots: Const[int] = 256,
    n_lanes: Const[int] = 64,
    is_complex: Const[bool] = False,
):
    """Reduce max mismatch between unweighted ``src_w`` and ``src_f`` on a fixed grid."""
    for slot in slot_diff.dom:
        for lane in slot_diff.dom[slot]:
            if (
                n_b_iters > 0
                and n_t_iters > 0
                and b_off >= 0
                and t_off >= 0
                and b_off + n_b_iters * n_slots <= n_active_boxes
                and t_off + n_t_iters * n_lanes <= n_q
            ):
                if is_complex:
                    slot_diff[slot, lane] = reduce_max(
                        abs(
                            real(
                                src_w[
                                    box_gidx[
                                        b_off + kb * n_slots + slot,
                                        t_off + kt * n_lanes + lane,
                                    ]
                                ]
                            )
                            * (
                                inv_box_vol[b_off + kb * n_slots + slot]
                                * inv_w_unit[t_off + kt * n_lanes + lane]
                            )
                            - real(
                                src_f[
                                    box_gidx[
                                        b_off + kb * n_slots + slot,
                                        t_off + kt * n_lanes + lane,
                                    ]
                                ]
                            )
                        )
                        + abs(
                            imag(
                                src_w[
                                    box_gidx[
                                        b_off + kb * n_slots + slot,
                                        t_off + kt * n_lanes + lane,
                                    ]
                                ]
                            )
                            * (
                                inv_box_vol[b_off + kb * n_slots + slot]
                                * inv_w_unit[t_off + kt * n_lanes + lane]
                            )
                            - imag(
                                src_f[
                                    box_gidx[
                                        b_off + kb * n_slots + slot,
                                        t_off + kt * n_lanes + lane,
                                    ]
                                ]
                            )
                        )
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )
                    slot_ref[slot, lane] = reduce_max(
                        abs(
                            real(
                                src_f[
                                    box_gidx[
                                        b_off + kb * n_slots + slot,
                                        t_off + kt * n_lanes + lane,
                                    ]
                                ]
                            )
                        )
                        + abs(
                            imag(
                                src_f[
                                    box_gidx[
                                        b_off + kb * n_slots + slot,
                                        t_off + kt * n_lanes + lane,
                                    ]
                                ]
                            )
                        )
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )
                else:
                    slot_diff[slot, lane] = reduce_max(
                        abs(
                            src_w[
                                box_gidx[
                                    b_off + kb * n_slots + slot,
                                    t_off + kt * n_lanes + lane,
                                ]
                            ]
                            * (
                                inv_box_vol[b_off + kb * n_slots + slot]
                                * inv_w_unit[t_off + kt * n_lanes + lane]
                            )
                            - src_f[
                                box_gidx[
                                    b_off + kb * n_slots + slot,
                                    t_off + kt * n_lanes + lane,
                                ]
                            ]
                        )
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )
                    slot_ref[slot, lane] = reduce_max(
                        abs(
                            src_f[
                                box_gidx[
                                    b_off + kb * n_slots + slot,
                                    t_off + kt * n_lanes + lane,
                                ]
                            ]
                        )
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )


@kernel
def pde_box_disp_mass(
    src_act: Arr[Fin[n_boxes], Fin[n_src], T_val],
    disp_w_src: Arr[Fin[n_src], T_val],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_boxes], T_val],
):
    """Compute per-box 2D Laplace rank-1 displacement mass from active modes."""
    for b in out.dom:
        out[b] = box_scale[b] * reduce_sum(
            disp_w_src[m] * src_act[b, m] for m in disp_w_src.dom
        )


@kernel
def pde_parity_matvec(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply a :math:`2^d`-way parity-blocked CSR matrix across indexed boxes."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            if accumulate:
                out[dst_idx[b], r] += reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )
            else:
                out[dst_idx[b], r] = reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )


@kernel
def pde_parity_matvec_box_scale(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_out],
):
    """Apply a parity-blocked CSR matrix with per-box scaling."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            out[dst_idx[b], r] = box_scale[b] * reduce_sum(
                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                for k in mat_vals.dom[r]
            )


@kernel
def pde_parity_matvec_out_scale(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    out_scale: Arr[Fin[n_out], T_val],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply a parity-blocked CSR matrix with per-output-row scaling."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            if accumulate:
                out[dst_idx[b], r] += out_scale[r] * reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )
            else:
                out[dst_idx[b], r] = out_scale[r] * reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )


@kernel
def pde_parity_block_gemm_gpu(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_T: Arr[Fin[n_par], Fin[k_max], Fin[n_oct], T_val],
    col_idx: Arr[Fin[n_par], Fin[k_max], Fin[n_in]],
    src_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_out_boxes]]],
    out: Arr[Fin[n_out_boxes], Fin[n_par], Fin[n_oct], T_out],
    *,
    tile_b: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Coalesced register-tiled GPU parity-block GEMM for octant-folded operators."""
    for g in src_idx.dom:
        for s in mat_T.dom:
            for r in mat_T.dom[s, 0]:
                y = scratch(src_idx.dom[g], dtype=T_val)
                for bi0 in src_idx.dom[g]:
                    y[bi0] = 0.0
                for k in mat_T.dom[s]:
                    m_val = mat_T[s, k, r]
                    c_k = col_idx[s, k]
                    for bi in src_idx.dom[g]:
                        y[bi] += x[src_idx[g, bi], c_k] * m_val
                for bi_o in src_idx.dom[g]:
                    if accumulate:
                        out[dst_idx[g, bi_o], s, r] += y[bi_o]
                    else:
                        out[dst_idx[g, bi_o], s, r] = y[bi_o]


@kernel
def pde_parity_block_gemm_box_scale_gpu(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_T: Arr[Fin[n_par], Fin[k_max], Fin[n_oct], T_val],
    col_idx: Arr[Fin[n_par], Fin[k_max], Fin[n_in]],
    src_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_out_boxes]]],
    box_scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    out: Arr[Fin[n_out_boxes], Fin[n_par], Fin[n_oct], T_out],
    *,
    tile_b: Const[int] = 8,
):
    """Coalesced register-tiled GPU parity-block GEMM with per-box scaling."""
    for g in src_idx.dom:
        for s in mat_T.dom:
            for r in mat_T.dom[s, 0]:
                y = scratch(src_idx.dom[g], dtype=T_val)
                for bi0 in src_idx.dom[g]:
                    y[bi0] = 0.0
                for k in mat_T.dom[s]:
                    m_val = mat_T[s, k, r]
                    c_k = col_idx[s, k]
                    for bi in src_idx.dom[g]:
                        y[bi] += x[src_idx[g, bi], c_k] * m_val
                for bi_o in src_idx.dom[g]:
                    out[dst_idx[g, bi_o], s, r] = box_scale[g, bi_o] * y[bi_o]


@kernel
def pde_octant_butterfly_scatter(
    y_oct: Arr[Fin[n_boxes], Fin[n_par], Fin[n_oct], T_val],
    node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],
    node_par_signs: Arr[Fin[n_q], Fin[n_par], T_val],
    tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter."""
    for b in y_oct.dom:
        for t in node_oct_idx.dom:
            if accumulate:
                pot[tgt_gidx[b, t]] += reduce_sum(
                    node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                    for p in node_par_signs.dom[t]
                )
            else:
                pot[tgt_gidx[b, t]] = reduce_sum(
                    node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                    for p in node_par_signs.dom[t]
                )


@kernel
def pde_compressed_list1_csr(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate compressed List 1 CSR pairs directly into ``u_H (n_tboxes, n_tgt)``."""
    for ti in u_H.dom:
        for h in u_H.dom[ti]:
            u_H[ti, h] = reduce_sum(
                pair_scale[ti, p]
                * src_l2[pair_sbox[ti, p], m]
                * T_cases_T[pair_case_idx[ti, p], m, h]
                for p in pair_sbox.dom[ti]
                for m in src_l2.dom[0]
            )


@kernel
def pde_compressed_list1_cpu_tiled(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
):
    """CPU 4-box register-tiled List 1 kernel sharing ``T_cases_T[case, m, h]`` rows."""
    for g in tbox_idx.dom:
        for bi0 in tbox_idx.dom[g]:
            for h0 in u_H.dom[0]:
                u_H[tbox_idx[g, bi0], h0] = 0.0
        for p in pair_case_idx.dom:
            for m in src_l2.dom[0]:
                for h in u_H.dom[0]:
                    for bi in tbox_idx.dom[g]:
                        u_H[tbox_idx[g, bi], h] += (
                            pair_scale[g, p, bi]
                            * src_l2[pair_sbox[g, p, bi], m]
                            * T_cases_T[pair_case_idx[p], m, h]
                        )


@kernel
def pde_compressed_list1_local_gpu(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_b], Fin[max_pairs], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_b], Fin[max_pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_b], Fin[max_pairs], T_val],
    x_loc: Scratch[Fin[n_b], Fin[max_pairs], Fin[n_src], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``T_cases_T``."""
    for bi in tbox_idx.dom:
        y_loc = scratch(u_H.dom[0], dtype=T_val)
        for h0 in u_H.dom[0]:
            y_loc[h0] = 0.0
        for p in pair_sbox.dom[bi]:
            for ms in src_l2.dom[0]:
                x_loc[bi, p, ms] = pair_scale[bi, p] * src_l2[pair_sbox[bi, p], ms]
            for h in u_H.dom[0]:
                y_loc[h] += reduce_sum(
                    x_loc[bi, p, m] * T_cases_T[pair_case_idx[bi, p], m, h]
                    for m in src_l2.dom[0]
                )
        for h_out in u_H.dom[0]:
            u_H[tbox_idx[bi], h_out] = y_loc[h_out]


@kernel
def pde_compressed_list1_gpu_tiled(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """GPU register-tiled shared-stencil List 1 kernel with coalesced ``T_cases_T``."""
    for g in tbox_idx.dom:
        for h in u_H.dom[0]:
            y = scratch(tbox_idx.dom[g], dtype=T_val)
            for bi0 in tbox_idx.dom[g]:
                y[bi0] = 0.0
            for p in pair_case_idx.dom:
                for m in src_l2.dom[0]:
                    t_val = T_cases_T[pair_case_idx[p], m, h]
                    for bi in tbox_idx.dom[g]:
                        y[bi] += (
                            pair_scale[g, p, bi] * src_l2[pair_sbox[g, p, bi], m]
                        ) * t_val
            for bi_out in tbox_idx.dom[g]:
                u_H[tbox_idx[g, bi_out], h] = y[bi_out]


@kernel
def pde_stream_case_list1(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate one streamed List 1 case matrix ``T_case`` into ``u_H``."""
    for b in tbox_idx.dom:
        for h in u_H.dom[0]:
            u_H[tbox_idx[b], h] += reduce_sum(
                (scale[b] * src_l2[sbox_idx[b], m]) * T_case[m, h]
                for m in src_l2.dom[0]
            )


@kernel
def pde_stream_case_list1_tiled(
    n_h: Nat,
    t_h_offset: Nat,
    u_h_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_t_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Register-tiled GPU streamed List 1 case kernel accumulating ``T_case`` into ``u_H``."""
    for g in tbox_idx.dom:
        for h in Fin[n_h]:
            if (
                t_h_offset >= 0
                and u_h_offset >= 0
                and t_h_offset + h < n_t_tgt
                and u_h_offset + h < n_tgt
            ):
                y = scratch(tbox_idx.dom[g], dtype=T_val)
                for bi0 in tbox_idx.dom[g]:
                    y[bi0] = 0.0
                for m in src_l2.dom[0]:
                    t_val = T_case[m, t_h_offset + h]
                    for bi in tbox_idx.dom[g]:
                        y[bi] += (scale[g, bi] * src_l2[sbox_idx[g, bi], m]) * t_val
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], u_h_offset + h] += y[bi_out]


@kernel
def pde_stream_case_list1_gemm(
    n_gh: Nat,
    n_gk: Nat,
    n_krem: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[reg_m], Fin[wg_m], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[reg_m], Fin[wg_m], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[reg_m], Fin[wg_m], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    reg_m: Const[int] = 4,
    wg_m: Const[int] = 16,
    reg_n: Const[int] = 4,
    wg_n: Const[int] = 16,
    bk: Const[int] = 16,
):
    """2D ``__local`` K-tiled register-blocked case-GEMM accumulating ``T_case`` into ``u_H``."""
    bm = reg_m * wg_m
    bn = reg_n * wg_n
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if (
                n_gk >= 0
                and n_krem >= 0
                and gh * bn + bn <= n_tgt
                and n_gk * bk + n_krem <= n_src
            ):
                acc = scratch((wg_m, wg_n, reg_m, reg_n), dtype=T_val)
                for lm0 in acc.dom:
                    for ln0 in acc.dom[lm0]:
                        for r0 in acc.dom[lm0, ln0]:
                            for c0 in acc.dom[lm0, ln0, r0]:
                                acc[lm0, ln0, r0, c0] = 0.0
                for gk in Fin[n_gk]:
                    a_loc = scratch((bm, bk + 1), dtype=T_val)
                    b_loc = scratch((bk, bn + 1), dtype=T_val)
                    for lm_a in acc.dom:
                        for ln_a in b_loc.dom:
                            for r_a in acc.dom[lm_a, 0]:
                                a_loc[r_a * wg_m + lm_a, ln_a] = (
                                    scale[g, r_a, lm_a]
                                    * src_l2[
                                        sbox_idx[g, r_a, lm_a],
                                        gk * bk + ln_a,
                                    ]
                                )
                    for lm_b in b_loc.dom:
                        for ln_b in acc.dom[0]:
                            for c_b in acc.dom[0, ln_b, 0]:
                                b_loc[lm_b, c_b * wg_n + ln_b] = T_case[
                                    gk * bk + lm_b,
                                    gh * bn + c_b * wg_n + ln_b,
                                ]
                    for lm_c in acc.dom:
                        for ln_c in acc.dom[lm_c]:
                            for kk in b_loc.dom:
                                for r_c in acc.dom[lm_c, ln_c]:
                                    a_v = a_loc[r_c * wg_m + lm_c, kk]
                                    for c_c in acc.dom[lm_c, ln_c, r_c]:
                                        acc[lm_c, ln_c, r_c, c_c] += (
                                            a_v * b_loc[kk, c_c * wg_n + ln_c]
                                        )
                for lm_r in acc.dom:
                    for ln_r in acc.dom[lm_r]:
                        for kr in Fin[n_krem]:
                            for r_r in acc.dom[lm_r, ln_r]:
                                a_r = (
                                    scale[g, r_r, lm_r]
                                    * src_l2[sbox_idx[g, r_r, lm_r], n_gk * bk + kr]
                                )
                                for c_r in acc.dom[lm_r, ln_r, r_r]:
                                    acc[lm_r, ln_r, r_r, c_r] += a_r * T_case[
                                        n_gk * bk + kr, gh * bn + c_r * wg_n + ln_r
                                    ]
                for lm_w in acc.dom:
                    for ln_w in acc.dom[lm_w]:
                        for r_w in acc.dom[lm_w, ln_w]:
                            for c_w in acc.dom[lm_w, ln_w, r_w]:
                                u_H[
                                    tbox_idx[g, r_w, lm_w],
                                    gh * bn + c_w * wg_n + ln_w,
                                ] += acc[lm_w, ln_w, r_w, c_w]


@kernel
def pde_dense_gemm_gpu(
    n_gm: Nat,
    n_gn: Nat,
    n_gk: Nat,
    a: Arr[Fin[n_m_pad], Fin[n_k_pad], T_val],
    b: Arr[Fin[n_k_pad], Fin[n_n_pad], T_val],
    c: Arr[Fin[n_m_pad], Fin[n_n_pad], T_val],
    *,
    reg_m: Const[int] = 4,
    wg_m: Const[int] = 16,
    reg_n: Const[int] = 4,
    wg_n: Const[int] = 16,
    bk: Const[int] = 16,
):
    """Padded 2D ``__local`` K-tiled register-blocked GPU GEMM ``c = a @ b``."""
    bm = reg_m * wg_m
    bn = reg_n * wg_n
    for gm in Fin[n_gm]:
        for gn in Fin[n_gn]:
            if (
                n_gk >= 0
                and gm * bm + bm <= n_m_pad
                and gn * bn + bn <= n_n_pad
                and n_gk * bk <= n_k_pad
            ):
                acc = scratch((wg_m, wg_n, reg_m, reg_n), dtype=T_val)
                for lm0 in acc.dom:
                    for ln0 in acc.dom[lm0]:
                        for r0 in acc.dom[lm0, ln0]:
                            for c0 in acc.dom[lm0, ln0, r0]:
                                acc[lm0, ln0, r0, c0] = 0.0
                for gk in Fin[n_gk]:
                    a_loc = scratch((bm, bk + 1), dtype=T_val)
                    b_loc = scratch((bk, bn + 1), dtype=T_val)
                    for lm_a in acc.dom:
                        for ln_a in b_loc.dom:
                            for r_a in acc.dom[lm_a, 0]:
                                a_loc[r_a * wg_m + lm_a, ln_a] = a[
                                    gm * bm + r_a * wg_m + lm_a,
                                    gk * bk + ln_a,
                                ]
                    for lm_b in b_loc.dom:
                        for ln_b in acc.dom[0]:
                            for c_b in acc.dom[0, ln_b, 0]:
                                b_loc[lm_b, c_b * wg_n + ln_b] = b[
                                    gk * bk + lm_b,
                                    gn * bn + c_b * wg_n + ln_b,
                                ]
                    for lm_c in acc.dom:
                        for ln_c in acc.dom[lm_c]:
                            for kk in b_loc.dom:
                                for r_c in acc.dom[lm_c, ln_c]:
                                    a_v = a_loc[r_c * wg_m + lm_c, kk]
                                    for c_c in acc.dom[lm_c, ln_c, r_c]:
                                        acc[lm_c, ln_c, r_c, c_c] += (
                                            a_v * b_loc[kk, c_c * wg_n + ln_c]
                                        )
                for lm_w in acc.dom:
                    for ln_w in acc.dom[lm_w]:
                        for r_w in acc.dom[lm_w, ln_w]:
                            for c_w in acc.dom[lm_w, ln_w, r_w]:
                                c[
                                    gm * bm + r_w * wg_m + lm_w,
                                    gn * bn + c_w * wg_n + ln_w,
                                ] = acc[lm_w, ln_w, r_w, c_w]


@kernel
def pde_list1_svd_project(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_case: Arr[Fin[n_src], Fin[n_rank], T_val],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Register-tiled coalesced SVD stage-1 projection ``tmp = (scale * src_l2) @ U_case``."""
    for g in sbox_idx.dom:
        for k in U_case.dom[0]:
            y = scratch(sbox_idx.dom[g], dtype=T_val)
            for bi0 in sbox_idx.dom[g]:
                y[bi0] = 0.0
            for m in src_l2.dom[0]:
                u_val = U_case[m, k]
                for bi in sbox_idx.dom[g]:
                    y[bi] += src_l2[sbox_idx[g, bi], m] * u_val
            for bi_out in sbox_idx.dom[g]:
                tmp[g, bi_out, k] = scale[g, bi_out] * y[bi_out]


@kernel
def pde_list1_svd_reconstruct(
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_case: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Register-tiled coalesced SVD stage-2 accumulation ``u_H[tbox] += tmp @ V_case``."""
    for g in tbox_idx.dom:
        for h in u_H.dom[0]:
            y = scratch(tbox_idx.dom[g], dtype=T_val)
            for bi0 in tbox_idx.dom[g]:
                y[bi0] = 0.0
            for k in V_case.dom:
                v_val = V_case[k, h]
                for bi in tbox_idx.dom[g]:
                    y[bi] += tmp[g, bi, k] * v_val
            for bi_out in tbox_idx.dom[g]:
                u_H[tbox_idx[g, bi_out], h] += y[bi_out]


@kernel
def pde_compressed_list1_gpu_outer(
    n_gh: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[n_sb], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[n_sb], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[n_sb], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product shared-stencil GPU List 1 kernel.

    Each work-item computes an unrolled ``tile_b x tile_h`` register tile across
    ``tile_b`` boxes and ``tile_h`` strided target harmonics (spacing ``wg_h``),
    reusing every scaled ``src_l2`` load ``tile_h`` times and every coalesced
    ``T_cases_T`` load ``tile_b`` times with zero ``__local`` memory or barriers.
    Sub-tiling along ``n_sb`` allows zero-copy reshaping of any ``cpu_plan``
    whose ``tile_b`` is a multiple of this kernel's ``tile_b``.
    """
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for sb in tbox_idx.dom[g]:
            for gh in Fin[n_gh]:
                if gh * bn + bn <= n_tgt:
                    acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                    for lh in acc.dom:
                        for bi0 in acc.dom[lh]:
                            for hi0 in acc.dom[lh, bi0]:
                                acc[lh, bi0, hi0] = 0.0
                        for p in pair_case_idx.dom:
                            for m in src_l2.dom[0]:
                                for bi in acc.dom[lh]:
                                    a_v = (
                                        pair_scale[g, p, sb, bi]
                                        * src_l2[pair_sbox[g, p, sb, bi], m]
                                    )
                                    for hi in acc.dom[lh, bi]:
                                        acc[lh, bi, hi] += (
                                            a_v
                                            * T_cases_T[
                                                pair_case_idx[p],
                                                m,
                                                gh * bn + hi * wg_h + lh,
                                            ]
                                        )
                        for bi_o in acc.dom[lh]:
                            for hi_o in acc.dom[lh, bi_o]:
                                u_H[
                                    tbox_idx[g, sb, bi_o],
                                    gh * bn + hi_o * wg_h + lh,
                                ] = acc[lh, bi_o, hi_o]


@kernel
def pde_compressed_list1_gpu_tiled_tail(
    n_h: Nat,
    h_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Offset-aware 1-harmonic tail for ``pde_compressed_list1_gpu_outer``."""
    for g in tbox_idx.dom:
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < n_tgt:
                y = scratch(tbox_idx.dom[g], dtype=T_val)
                for bi0 in tbox_idx.dom[g]:
                    y[bi0] = 0.0
                for p in pair_case_idx.dom:
                    for m in src_l2.dom[0]:
                        t_val = T_cases_T[pair_case_idx[p], m, h_offset + h]
                        for bi in tbox_idx.dom[g]:
                            y[bi] += (
                                pair_scale[g, p, bi] * src_l2[pair_sbox[g, p, bi], m]
                            ) * t_val
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], h_offset + h] = y[bi_out]


@kernel
def pde_stream_case_list1_outer_gpu(
    n_gh: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_t_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product single-case List 1 GPU kernel.

    Accumulates ``u_H[tbox, 0 : n_gh*bn] += (scale * src_l2[sbox]) @ T_case``
    using an unrolled ``tile_b x tile_h`` register tile per work-item with
    branch-free 32-bit inner-loop indexing and zero ``__local`` memory.
    """
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * bn + bn <= n_t_tgt and gh * bn + bn <= n_tgt:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for m in src_l2.dom[0]:
                        for bi in acc.dom[lh]:
                            a_v = src_l2[sbox_idx[g, bi], m]
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * T_case[m, gh * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        sc = scale[g, bi_o]
                        for hi_o in acc.dom[lh, bi_o]:
                            u_H[
                                tbox_idx[g, bi_o], gh * bn + hi_o * wg_h + lh
                            ] += sc * acc[lh, bi_o, hi_o]


@kernel
def pde_list1_svd_project_outer_gpu(
    n_gk: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_case: Arr[Fin[n_src], Fin[n_rank], T_val],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    *,
    tile_b: Const[int] = 8,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product SVD stage-1 projection GPU kernel."""
    bn = tile_h * wg_h
    for g in sbox_idx.dom:
        for gk in Fin[n_gk]:
            if gk * bn + bn <= n_rank:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for m in src_l2.dom[0]:
                        for bi in acc.dom[lh]:
                            a_v = src_l2[sbox_idx[g, bi], m]
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * U_case[m, gk * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        sc = scale[g, bi_o]
                        for hi_o in acc.dom[lh, bi_o]:
                            tmp[g, bi_o, gk * bn + hi_o * wg_h + lh] = (
                                sc * acc[lh, bi_o, hi_o]
                            )


@kernel
def pde_list1_svd_project_tail_gpu(
    n_k: Nat,
    k_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_case: Arr[Fin[n_src], Fin[n_rank], T_val],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Offset-aware 1-mode tail for ``pde_list1_svd_project_outer_gpu``."""
    for g in sbox_idx.dom:
        for k in Fin[n_k]:
            if k_offset >= 0 and k_offset + k < n_rank:
                y = scratch(sbox_idx.dom[g], dtype=T_val)
                for bi0 in sbox_idx.dom[g]:
                    y[bi0] = 0.0
                for m in src_l2.dom[0]:
                    u_val = U_case[m, k_offset + k]
                    for bi in sbox_idx.dom[g]:
                        y[bi] += src_l2[sbox_idx[g, bi], m] * u_val
                for bi_out in sbox_idx.dom[g]:
                    tmp[g, bi_out, k_offset + k] = scale[g, bi_out] * y[bi_out]


@kernel
def pde_list1_svd_reconstruct_outer_gpu(
    n_gh: Nat,
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_case: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product SVD stage-2 reconstruction GPU kernel."""
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * bn + bn <= n_tgt:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for k in V_case.dom:
                        for bi in acc.dom[lh]:
                            a_v = tmp[g, bi, k]
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * V_case[k, gh * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        for hi_o in acc.dom[lh, bi_o]:
                            u_H[
                                tbox_idx[g, bi_o], gh * bn + hi_o * wg_h + lh
                            ] += acc[lh, bi_o, hi_o]


@kernel
def pde_list1_svd_reconstruct_tail_gpu(
    n_h: Nat,
    h_offset: Nat,
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_case: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Offset-aware 1-harmonic tail for ``pde_list1_svd_reconstruct_outer_gpu``."""
    for g in tbox_idx.dom:
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < n_tgt:
                y = scratch(tbox_idx.dom[g], dtype=T_val)
                for bi0 in tbox_idx.dom[g]:
                    y[bi0] = 0.0
                for k in V_case.dom:
                    v_val = V_case[k, h_offset + h]
                    for bi in tbox_idx.dom[g]:
                        y[bi] += tmp[g, bi, k] * v_val
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], h_offset + h] += y[bi_out]


@kernel
def pde_compressed_list1_add_disp(
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_active_boxes], T_val],
    u_H_col0: Arr[Fin[n_tboxes], T_val],
):
    """Add per-pair 2D Laplace rank-1 displacement masses into constant mode ``u_H[:, 0]``."""
    for ti in u_H_col0.dom:
        u_H_col0[ti] += reduce_sum(
            box_disp_mass[pair_sbox[ti, p]] for p in pair_sbox.dom[ti]
        )


@kernel
def pde_direct_add_l2p(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_copy], T_in],
    tgt_pos: Arr[Fin[n_lev_boxes], Distinct[Fin[n_tboxes]]],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    h_scale: Arr[Fin[n_copy], T_scale],
    u_H: Arr[Fin[n_tboxes], Fin[n_copy], T_out],
):
    """Add ``rscale``-scaled local-expansion prefix directly into ``u_H``."""
    for b in tgt_pos.dom:
        for h in h_scale.dom:
            u_H[tgt_pos[b], h] += h_scale[h] * local_exps[loc_idx[b], h]


@kernel
def pde_gather_scale_slice(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_slice], T_in],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    slice_scale: Arr[Fin[n_slice], T_scale],
    slice_out: Arr[Fin[n_lev_boxes], Fin[n_slice], T_out],
):
    """Gather and scale a column slice of local-expansion coefficients on device."""
    for b in loc_idx.dom:
        for k in slice_scale.dom:
            slice_out[b, k] = slice_scale[k] * local_exps[loc_idx[b], k]


# }}}


# {{{ Checked CPU / GPU OpenCL schedules


@lru_cache(maxsize=64)
def pde_extract_modes_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes``."""
    return parallel_2d(
        pde_extract_modes,
        pde_extract_modes.b,
        pde_extract_modes.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_extract_modes_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes_box_scale``."""
    return parallel_2d(
        pde_extract_modes_box_scale,
        pde_extract_modes_box_scale.b,
        pde_extract_modes_box_scale.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_zero_2d_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_zero_2d``."""
    return parallel_2d(
        pde_zero_2d,
        pde_zero_2d.b,
        pde_zero_2d.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_verify_canonical_weights_schedule(
    transform_kind: str = "cpu",
    wg_size: int = 64,
    *,
    n_slots: int | None = None,
    is_complex: bool = False,
) -> Schedule:
    """Build a checked fixed-grid coalesced schedule for ``pde_verify_canonical_weights``."""
    slots = (
        (64 if transform_kind == "cpu" else 256)
        if n_slots is None
        else int(n_slots)
    )
    if slots < 1 or slots > 1024:
        raise ValueError(f"n_slots must be in [1, 1024], got {slots!r}")
    if transform_kind == "cpu":
        k = pde_verify_canonical_weights.specialize(
            n_slots=slots, n_lanes=1, is_complex=bool(is_complex)
        )
        return Schedule(k, target="opencl").on_groups(k.slot)
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    k = pde_verify_canonical_weights.specialize(
        n_slots=slots, n_lanes=wg, is_complex=bool(is_complex)
    )
    return (
        Schedule(k, target="opencl")
        .split(k.lane, wg)
        .on_groups(k.slot, axis=0)
        .on_groups(k.lane.outer, axis=1)
        .on_items(k.lane.inner, axis=0)
    )


@lru_cache(maxsize=32)
def pde_box_disp_mass_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_box_disp_mass``."""
    return parallel_1d(
        pde_box_disp_mass, pde_box_disp_mass.b, transform_kind, wg_size
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec``."""
    return parallel_2d(
        pde_parity_matvec,
        pde_parity_matvec.b,
        pde_parity_matvec.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_box_scale``."""
    return parallel_2d(
        pde_parity_matvec_box_scale,
        pde_parity_matvec_box_scale.b,
        pde_parity_matvec_box_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_out_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_out_scale``."""
    return parallel_2d(
        pde_parity_matvec_out_scale,
        pde_parity_matvec_out_scale.b,
        pde_parity_matvec_out_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_parity_block_gemm_gpu_schedule(
    tile_b: int = 8, wg_size: int = 64
) -> Schedule:
    """Build a checked GPU register-tiled schedule for ``pde_parity_block_gemm_gpu``."""
    tb = int(tile_b)
    wg = int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})"
        )
    k = pde_parity_block_gemm_gpu.specialize(tile_b=tb)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.r, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.s, axis=1)
        .on_groups(k.r.outer, axis=2)
        .on_items(k.r.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_o)
    )


@lru_cache(maxsize=32)
def pde_parity_block_gemm_box_scale_gpu_schedule(
    tile_b: int = 8, wg_size: int = 64
) -> Schedule:
    """Build a checked GPU register-tiled schedule for ``pde_parity_block_gemm_box_scale_gpu``."""
    tb = int(tile_b)
    wg = int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})"
        )
    k = pde_parity_block_gemm_box_scale_gpu.specialize(tile_b=tb)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.r, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.s, axis=1)
        .on_groups(k.r.outer, axis=2)
        .on_items(k.r.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_o)
    )


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter``."""
    return parallel_2d(
        pde_octant_butterfly_scatter,
        pde_octant_butterfly_scatter.b,
        pde_octant_butterfly_scatter.t,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_csr_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_csr``.

    On CPU, uses ``Schedule.expand_reduction`` so ``h`` is the unit-stride
    innermost SIMD loop over ``T_cases_T[case, m, h]`` and ``u_H[ti, h]``.
    """
    k = pde_compressed_list1_csr
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.ti)
    return parallel_2d(k, k.ti, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=8)
def pde_compressed_list1_cpu_tiled_schedule(tile_b: int = 4) -> Schedule:
    """Build a checked CPU register-tiled OpenCL schedule for ``pde_compressed_list1_cpu_tiled``."""
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    k = pde_compressed_list1_cpu_tiled.specialize(tile_b=tb)
    return Schedule(k, target="opencl").on_groups(k.g).unroll(k.bi)


@lru_cache(maxsize=64)
def pde_compressed_list1_local_gpu_schedule(
    n_src_cap: int,
    n_tgt_cap: int,
    wg_size: int = 64,
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    src_cap = int(n_src_cap)
    tgt_cap = int(n_tgt_cap)
    wg = int(wg_size)
    if src_cap < 1 or tgt_cap < 1 or wg < 1:
        raise ValueError(
            f"n_src_cap, n_tgt_cap, and wg_size must be >= 1, "
            f"got {n_src_cap!r}, {n_tgt_cap!r}, {wg_size!r}"
        )
    if src_cap <= wg or tgt_cap <= wg:
        raise ValueError(
            f"n_src_cap and n_tgt_cap must exceed wg_size so all l.0 loops "
            f"share static extent wg_size; got ({src_cap}, {tgt_cap}, wg={wg})"
        )
    k = pde_compressed_list1_local_gpu
    return (
        Schedule(k, target="opencl")
        .assume(k.n_src <= src_cap)
        .assume(k.n_tgt <= tgt_cap)
        .set_memory(k.y_loc, "local")
        .contract(k.x_loc, lambda bi, p, s: s, memory="local")
        .on_groups(k.bi)
        .split(k.h0, wg)
        .split(k.ms, wg)
        .split(k.h, wg)
        .split(k.h_out, wg)
        .on_items(k.h0.inner, k.ms.inner, k.h.inner, k.h_out.inner, axis=0)
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_tiled_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU register-tiled OpenCL schedule for ``pde_compressed_list1_gpu_tiled``."""
    tb = int(tile_b)
    wg = int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got {tile_b!r}, {wg_size!r}"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_compressed_list1_gpu_tiled.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.h, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=64)
def pde_stream_case_list1_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_stream_case_list1``.

    On CPU, expands the reduction so ``h`` is the unit-stride innermost SIMD
    loop over ``T_case[m, h]`` and ``u_H[tbox_idx[b], h]``.
    """
    k = pde_stream_case_list1
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.b)
    return parallel_2d(k, k.b, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_stream_case_list1_tiled_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked zero-barrier GPU register-tiled schedule for ``pde_stream_case_list1_tiled``."""
    tb = int(tile_b)
    wg = int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got {tile_b!r}, {wg_size!r}"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_stream_case_list1_tiled.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.h, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=64)
def pde_stream_case_list1_gemm_schedule(
    reg_m: int = 4,
    wg_m: int = 16,
    reg_n: int = 4,
    wg_n: int = 16,
    bk: int = 16,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D ``__local`` K-tiled GPU schedule for ``pde_stream_case_list1_gemm``."""
    rm, wm, rn, wn, bk_v = (
        int(reg_m),
        int(wg_m),
        int(reg_n),
        int(wg_n),
        int(bk),
    )
    if min(rm, wm, rn, wn, bk_v) < 1 or bk_v > min(wm, wn):
        raise ValueError(
            f"invalid GEMM tile params: {(rm, wm, rn, wn, bk_v)!r}"
        )
    spec_kwargs: dict[str, Any] = {
        "reg_m": rm,
        "wg_m": wm,
        "reg_n": rn,
        "wg_n": wn,
        "bk": bk_v,
    }
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_stream_case_list1_gemm.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .contract(k.a_loc, memory="local", pad=(0, 1))
        .contract(k.b_loc, memory="local", pad=(0, 1))
        .on_groups(k.gh, axis=0)
        .on_groups(k.g, axis=1)
        .on_items(k.ln0, k.ln_a, k.ln_b, k.ln_c, k.ln_r, k.ln_w, axis=0)
        .on_items(k.lm0, k.lm_a, k.lm_b, k.lm_c, k.lm_r, k.lm_w, axis=1)
        .unroll(k.r0)
        .unroll(k.c0)
        .unroll(k.r_a)
        .unroll(k.c_b)
        .unroll(k.r_c)
        .unroll(k.c_c)
        .unroll(k.r_r)
        .unroll(k.c_r)
        .unroll(k.r_w)
        .unroll(k.c_w)
    )


@lru_cache(maxsize=64)
def pde_dense_gemm_gpu_schedule(
    reg_m: int = 4,
    wg_m: int = 16,
    reg_n: int = 4,
    wg_n: int = 16,
    bk: int = 16,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D ``__local`` K-tiled GPU schedule for ``pde_dense_gemm_gpu``."""
    rm, wm, rn, wn, bk_v = (
        int(reg_m),
        int(wg_m),
        int(reg_n),
        int(wg_n),
        int(bk),
    )
    if min(rm, wm, rn, wn, bk_v) < 1 or bk_v > min(wm, wn):
        raise ValueError(
            f"invalid dense GEMM tile params: {(rm, wm, rn, wn, bk_v)!r}"
        )
    spec_kwargs: dict[str, Any] = {
        "reg_m": rm,
        "wg_m": wm,
        "reg_n": rn,
        "wg_n": wn,
        "bk": bk_v,
    }
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_dense_gemm_gpu.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .contract(k.a_loc, memory="local", pad=(0, 1))
        .contract(k.b_loc, memory="local", pad=(0, 1))
        .on_groups(k.gn, axis=0)
        .on_groups(k.gm, axis=1)
        .on_items(k.ln0, k.ln_a, k.ln_b, k.ln_c, k.ln_w, axis=0)
        .on_items(k.lm0, k.lm_a, k.lm_b, k.lm_c, k.lm_w, axis=1)
        .unroll(k.r0)
        .unroll(k.c0)
        .unroll(k.r_a)
        .unroll(k.c_b)
        .unroll(k.r_c)
        .unroll(k.c_c)
        .unroll(k.r_w)
        .unroll(k.c_w)
    )


@lru_cache(maxsize=64)
def pde_list1_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-unrolled schedule for ``pde_list1_svd_project``."""
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_list1_svd_project.specialize(**spec_kwargs)
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .set_memory(k.y, "private")
            .on_groups(k.g)
            .unroll(k.bi0)
            .unroll(k.bi)
            .unroll(k.bi_out)
        )
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.k, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.k.outer, axis=1)
        .on_items(k.k.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-unrolled schedule for ``pde_list1_svd_reconstruct``."""
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_list1_svd_reconstruct.specialize(**spec_kwargs)
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .set_memory(k.y, "private")
            .on_groups(k.g)
            .unroll(k.bi0)
            .unroll(k.bi)
            .unroll(k.bi_out)
        )
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.h, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_outer_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_compressed_list1_gpu_outer``."""
    tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
    if min(tb, th, wg) < 1:
        raise ValueError(
            f"tile_b, tile_h, and wg_h must be >= 1, got ({tile_b!r}, {tile_h!r}, {wg_h!r})"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_compressed_list1_gpu_outer.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.g, axis=0)
        .on_groups(k.sb, axis=1)
        .on_groups(k.gh, axis=2)
        .on_items(k.lh, axis=0)
        .unroll(k.bi0)
        .unroll(k.hi0)
        .unroll(k.bi)
        .unroll(k.hi)
        .unroll(k.bi_o)
        .unroll(k.hi_o)
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_tiled_tail_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU tail schedule for ``pde_compressed_list1_gpu_tiled_tail``."""
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got {tile_b!r}, {wg_size!r}"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_compressed_list1_gpu_tiled_tail.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.h, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=64)
def pde_stream_case_list1_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_stream_case_list1_outer_gpu``."""
    tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
    if min(tb, th, wg) < 1:
        raise ValueError(
            f"tile_b, tile_h, and wg_h must be >= 1, got ({tile_b!r}, {tile_h!r}, {wg_h!r})"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_stream_case_list1_outer_gpu.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.g, axis=0)
        .on_groups(k.gh, axis=1)
        .on_items(k.lh, axis=0)
        .unroll(k.bi0)
        .unroll(k.hi0)
        .unroll(k.bi)
        .unroll(k.hi)
        .unroll(k.bi_o)
        .unroll(k.hi_o)
    )


@lru_cache(maxsize=64)
def pde_list1_svd_project_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_list1_svd_project_outer_gpu``."""
    tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
    if min(tb, th, wg) < 1:
        raise ValueError(
            f"tile_b, tile_h, and wg_h must be >= 1, got ({tile_b!r}, {tile_h!r}, {wg_h!r})"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_list1_svd_project_outer_gpu.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.g, axis=0)
        .on_groups(k.gk, axis=1)
        .on_items(k.lh, axis=0)
        .unroll(k.bi0)
        .unroll(k.hi0)
        .unroll(k.bi)
        .unroll(k.hi)
        .unroll(k.bi_o)
        .unroll(k.hi_o)
    )


@lru_cache(maxsize=64)
def pde_list1_svd_project_tail_gpu_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU tail schedule for ``pde_list1_svd_project_tail_gpu``."""
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got {tile_b!r}, {wg_size!r}"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_list1_svd_project_tail_gpu.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.k, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.k.outer, axis=1)
        .on_items(k.k.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_list1_svd_reconstruct_outer_gpu``."""
    tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
    if min(tb, th, wg) < 1:
        raise ValueError(
            f"tile_b, tile_h, and wg_h must be >= 1, got ({tile_b!r}, {tile_h!r}, {wg_h!r})"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_list1_svd_reconstruct_outer_gpu.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.g, axis=0)
        .on_groups(k.gh, axis=1)
        .on_items(k.lh, axis=0)
        .unroll(k.bi0)
        .unroll(k.hi0)
        .unroll(k.bi)
        .unroll(k.hi)
        .unroll(k.bi_o)
        .unroll(k.hi_o)
    )


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_tail_gpu_schedule(
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU tail schedule for ``pde_list1_svd_reconstruct_tail_gpu``."""
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got {tile_b!r}, {wg_size!r}"
        )
    spec_kwargs: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_list1_svd_reconstruct_tail_gpu.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y, "private")
        .split(k.h, wg)
        .on_groups(k.g, axis=0)
        .on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
        .unroll(k.bi0)
        .unroll(k.bi)
        .unroll(k.bi_out)
    )


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_add_disp``."""
    return parallel_1d(
        pde_compressed_list1_add_disp,
        pde_compressed_list1_add_disp.ti,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=64)
def pde_direct_add_l2p_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_direct_add_l2p``."""
    return parallel_2d(
        pde_direct_add_l2p,
        pde_direct_add_l2p.b,
        pde_direct_add_l2p.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_gather_scale_slice_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_gather_scale_slice``."""
    return parallel_2d(
        pde_gather_scale_slice,
        pde_gather_scale_slice.b,
        pde_gather_scale_slice.k,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


# }}}


# {{{ Portable GPU degree-bucketed packing & local-memory selection


@dataclass(frozen=True)
class PDEList1GPUBucket:
    """One dense degree bucket of target boxes for cooperative ``__local`` GPU List 1."""

    tbox_idx_dev: cla.Array  # (n_b,) int32
    pair_sbox_dev: cla.Array  # (n_b, max_pairs) int32
    pair_case_idx_dev: cla.Array  # (n_b, max_pairs) int32
    pair_scale_dev: cla.Array  # (n_b, max_pairs) T_val


@dataclass(frozen=True)
class PDEList1GPUPlan:
    """Cached degree-bucketed GPU List 1 plan for ``pde_compressed_list1_local_gpu``."""

    buckets: tuple[PDEList1GPUBucket, ...]
    has_empty_boxes: bool


@dataclass(frozen=True)
class PDEList1CPUTileBucket:
    """One shared-stencil tile bucket for ``pde_compressed_list1_cpu_tiled``."""

    tbox_idx_dev: cla.Array  # (n_g, tile_b) int32
    pair_sbox_dev: cla.Array  # (n_g, n_p, tile_b) int32
    pair_case_idx_dev: cla.Array  # (n_p,) int32
    pair_scale_dev: cla.Array  # (n_g, n_p, tile_b) T_val


@dataclass(frozen=True)
class PDEList1CPUPlan:
    """Cached shared-stencil box-tiled plan for ``pde_compressed_list1_{cpu,gpu}_tiled``."""

    tile_b: int
    buckets: tuple[PDEList1CPUTileBucket, ...]
    has_empty_boxes: bool
    rem_tbox_idx_dev: cla.Array | None
    rem_csr_starts_dev: cla.Array | None
    rem_pair_sbox_dev: cla.Array | None
    rem_pair_case_idx_dev: cla.Array | None
    rem_pair_scale_dev: cla.Array | None


@dataclass(frozen=True)
class PDEList1StreamStep:
    """One conflict-free case round for double-buffered streamed List 1."""

    case_id: int
    n_pairs: int
    tbox_idx_dev: cla.Array  # (n_pairs,) int32, Distinct[Fin[n_tboxes]]
    sbox_idx_dev: cla.Array  # (n_pairs,) int32
    scale_dev: cla.Array  # (n_pairs,) T_val
    tiled_tbox_idx_dev: cla.Array | None  # (n_g, tile_b) int32
    tiled_sbox_idx_dev: cla.Array | None  # (n_g, tile_b) int32
    tiled_scale_dev: cla.Array | None  # (n_g, tile_b) T_val


@dataclass(frozen=True)
class PDEList1StreamPlan:
    """Case-grouped, conflict-free streaming List 1 plan for ``loopty.stream_batches``."""

    n_tboxes: int
    tile_b: int
    pad_rows: int
    steps: tuple[PDEList1StreamStep, ...]
    _tbox_buf: cla.Array | None = None
    _sbox_buf: cla.Array | None = None
    _scale_buf: cla.Array | None = None


@dataclass(frozen=True)
class PDEList1SVDFactors:
    """Low-rank SVD factors ``T_case ≈ U_c @ V_c`` for compressed List 1 cases.

    Stores per-case factors ``U_c (n_src, r_c)`` and ``V_c (r_c, n_tgt)`` on
    host (for ``loopty.stream_batches``) or on device (for resident execution),
    along with per-case ranks and dense-vs-factored accounting metadata.
    """

    ranks: dict[int, int]
    factors_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    factors_dev: dict[int, tuple[cla.Array, cla.Array]] | None = None
    dense_case_ids: frozenset[int] = frozenset()
    n_src: int = 0
    n_tgt: int = 0
    total_dense_bytes: int = 0
    total_effective_bytes: int = 0


def _choose_svd_tile_b(
    queue: cl.CommandQueue,
    transform_kind: str,
    plan_tile_b: int,
    dtype: np.dtype[Any],
    *,
    use_tiled: bool,
) -> int:
    """Choose a zero-spill register tile width dividing *plan_tile_b* for SVD kernels."""
    if not use_tiled or int(plan_tile_b) <= 1:
        return 1
    tb_plan = int(plan_tile_b)
    if transform_kind == "cpu":
        candidates: tuple[int, ...] = (4, 2, 1)
    else:
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        dt = np.dtype(dtype)
        is_complex = dt.kind == "c"
        if is_complex:
            candidates = (8, 4, 2, 1) if max_wg >= 512 else (4, 2, 1)
        elif dt == np.dtype(np.float32):
            candidates = (16, 12, 8, 4, 2, 1)
        else:
            candidates = (16, 12, 8, 4, 2, 1) if max_wg >= 512 else (8, 4, 2, 1)
    for cand in candidates:
        if tb_plan % cand == 0:
            return cand
    return 1


def _choose_gpu_gemm_list1_params(
    queue: cl.CommandQueue,
    n_src: int,
    n_tgt: int,
    dtype: np.dtype[Any],
    *,
    allow_small_gpu: bool = False,
) -> tuple[int, int, int, int, int] | None:
    """Return ``(reg_m, wg_m, reg_n, wg_n, bk)`` for 2D ``__local`` case-GEMM, or ``None``.

    Activates automatically on discrete GPUs (``cl.device_type.GPU`` with
    ``max_wg >= 512``) for 3D high-order bases (``n_tgt >= 128`` and
    ``n_src >= 64``), and optionally on integrated GPUs or CPU OpenCL drivers
    (``allow_small_gpu=True``) for orbit GEMMs and parity testing.
    """
    dev = queue.device
    is_gpu = bool(int(getattr(dev, "type", 0)) & int(cl.device_type.GPU))
    max_wg = int(getattr(dev, "max_work_group_size", 64))
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    max_l0 = int(wi_sizes[0]) if wi_sizes and len(wi_sizes) >= 1 else max_wg
    max_l1 = int(wi_sizes[1]) if wi_sizes and len(wi_sizes) >= 2 else max_wg
    local_mem = int(getattr(dev, "local_mem_size", 0))
    if not allow_small_gpu and (
        not is_gpu or max_wg < 512 or int(n_tgt) < 128 or int(n_src) < 64
    ):
        return None
    dt = np.dtype(dtype)
    itemsize = int(dt.itemsize)
    is_complex = dt.kind == "c"
    if not is_gpu:
        candidates = [(2, 8, 2, 8, 8)]
    elif is_complex:
        candidates = [(2, 16, 2, 16, 8)]
    elif max_wg >= 512:
        candidates = [(4, 16, 4, 16, 16), (2, 16, 2, 16, 16)]
    else:
        candidates = [(2, 16, 2, 16, 16)]
    for rm, wm, rn, wn, bk in candidates:
        if max_wg < wm * wn or max_l0 < wm or max_l1 < wn:
            continue
        bm = rm * wm
        bn = rn * wn
        if int(n_tgt) < bn:
            continue
        loc_bytes = (bm * (bk + 1) + bk * (bn + 1)) * itemsize
        if local_mem >= loc_bytes * 2:
            return (rm, wm, rn, wn, bk)
    return None


def _should_use_streamed_gemm(
    n_src_val: int,
    n_tgt_val: int,
    dtype: np.dtype[Any],
    *,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
) -> bool:
    """Return ``True`` when dense streamed/hybrid cases should use 2D ``__local`` GEMM.

    When a single case matrix ``T_case`` fits comfortably in GPU L2 cache
    (``<= gemm_threshold_bytes``, default 16 MiB — covering all 3D ``q <= 14``
    tables), the zero-barrier register-tiled ``pde_stream_case_list1_tiled``
    kernel outperforms barrier-heavy 2D ``__local`` GEMM by 3x+.
    """
    if force_gemm:
        return True
    case_bytes = int(n_src_val) * int(n_tgt_val) * int(np.dtype(dtype).itemsize)
    return case_bytes > int(gemm_threshold_bytes)


def _choose_gpu_stream_tile_b(
    queue: cl.CommandQueue,
    n_tgt: int,
    dtype: np.dtype[Any],
    *,
    n_src: int | None = None,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
) -> int:
    """Choose box tile width ``tile_b`` for GPU case-grouped List 1."""
    if n_src is not None and _should_use_streamed_gemm(
        n_src,
        n_tgt,
        dtype,
        force_gemm=force_gemm,
        gemm_threshold_bytes=gemm_threshold_bytes,
    ):
        gemm_params = _choose_gpu_gemm_list1_params(
            queue, n_src, n_tgt, dtype, allow_small_gpu=bool(force_gemm)
        )
        if gemm_params is not None:
            return int(gemm_params[0] * gemm_params[1])
    dt = np.dtype(dtype)
    max_wg = int(getattr(queue.device, "max_work_group_size", 64))
    if dt == np.dtype(np.float32) and int(n_tgt) >= 128:
        # 16 float32 boxes/thread = 64 B private regs, doubling GPU occupancy
        # vs tile_b=24 (25% -> 50%) while retaining high T_case reuse.
        return 16
    if max_wg >= 512 and int(n_tgt) >= 128:
        return 12 if dt.kind == "c" else 24
    if dt == np.dtype(np.complex64) and int(n_tgt) >= 128:
        return 8
    return 4 if dt.kind == "c" else 8


def build_pde_list1_stream_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    *,
    tile_b: int = 1,
) -> PDEList1StreamPlan:
    """Group List 1 CSR pairs by ``case_id`` into conflict-free ``Distinct`` rounds.

    Within each active ``case_id``, pairs are partitioned into the minimal
    number of rounds (typically 1; >1 only when symmetry folding or general
    stencils map multiple neighbors of one target box to the same ``case_id``)
    such that ``tbox_idx`` is strictly ``Distinct`` in every round.  When
    ``tile_b > 1``, each round is zero-scale padded to a multiple of ``tile_b``
    using distinct dummy target indices ``n_tboxes .. n_tboxes + pad_rows - 1``
    so one contiguous device allocation serves both tiled GPU and flat views.
    """
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    n_tboxes_val = max(int(starts.size) - 1, 0)
    n_pairs_val = int(starts[-1]) if starts.size else 0
    if n_tboxes_val == 0 or n_pairs_val == 0:
        return PDEList1StreamPlan(
            n_tboxes=n_tboxes_val,
            tile_b=tb,
            pad_rows=0,
            steps=(),
        )

    counts = np.diff(starts)
    pair_tbox = np.repeat(np.arange(n_tboxes_val, dtype=np.int32), counts)
    sbox_h = np.asarray(pair_sbox_host[:n_pairs_val], dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host[:n_pairs_val], dtype=np.int32)
    scale_h = np.asarray(pair_scale_host[:n_pairs_val])

    # Stable sort by case_id preserves non-decreasing pair_tbox inside each case.
    order = np.argsort(cid_h, kind="stable")
    cids_s = cid_h[order]
    tbox_s = pair_tbox[order]
    sbox_s = sbox_h[order]
    scale_s = scale_h[order]

    splits = np.flatnonzero(np.diff(cids_s)) + 1
    bounds = np.concatenate(([0], splits, [n_pairs_val]))

    raw_steps: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    pad_rows = 0
    for i in range(bounds.size - 1):
        a, b = int(bounds[i]), int(bounds[i + 1])
        cid = int(cids_s[a])
        tb_c = tbox_s[a:b]
        sb_c = sbox_s[a:b]
        sc_c = scale_s[a:b]

        if tb_c.size <= 1 or bool(np.all(tb_c[1:] != tb_c[:-1])):
            rounds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
                (tb_c, sb_c, sc_c)
            ]
        else:
            run_starts = np.concatenate(
                ([0], np.flatnonzero(tb_c[1:] != tb_c[:-1]) + 1)
            )
            run_lens = np.diff(np.concatenate((run_starts, [tb_c.size])))
            run_id = np.repeat(np.arange(run_starts.size), run_lens)
            occ = np.arange(tb_c.size, dtype=np.int32) - run_starts[run_id]
            n_rounds = int(occ.max()) + 1
            rounds = [
                (tb_c[occ == r], sb_c[occ == r], sc_c[occ == r])
                for r in range(n_rounds)
            ]

        for tb_r, sb_r, sc_r in rounds:
            n_r = int(tb_r.size)
            if tb > 1:
                n_g_val = (n_r + tb - 1) // tb
                n_alloc = n_g_val * tb
                n_pad = n_alloc - n_r
                if n_pad > 0:
                    pad_rows = max(pad_rows, n_pad)
                    tb_pad = np.concatenate(
                        (
                            tb_r,
                            np.arange(
                                n_tboxes_val, n_tboxes_val + n_pad, dtype=np.int32
                            ),
                        )
                    )
                    sb_pad = np.concatenate(
                        (sb_r, np.zeros(n_pad, dtype=np.int32))
                    )
                    sc_pad = np.concatenate(
                        (sc_r, np.zeros(n_pad, dtype=scale_h.dtype))
                    )
                else:
                    tb_pad, sb_pad, sc_pad = tb_r, sb_r, sc_r
            else:
                n_alloc = n_r
                tb_pad, sb_pad, sc_pad = tb_r, sb_r, sc_r
            raw_steps.append((cid, n_r, n_alloc, tb_pad, sb_pad, sc_pad))

    tbox_all = np.ascontiguousarray(
        np.concatenate([s[3] for s in raw_steps]), dtype=np.int32
    )
    sbox_all = np.ascontiguousarray(
        np.concatenate([s[4] for s in raw_steps]), dtype=np.int32
    )
    scale_all = np.ascontiguousarray(
        np.concatenate([s[5] for s in raw_steps]), dtype=scale_h.dtype
    )

    tbox_buf = cla.to_device(queue, tbox_all)
    sbox_buf = cla.to_device(queue, sbox_all)
    scale_buf = cla.to_device(queue, scale_all)

    steps: list[PDEList1StreamStep] = []
    off = 0
    for cid, n_r, n_alloc, _, _, _ in raw_steps:
        tb_flat = tbox_buf[off : off + n_r]
        sb_flat = sbox_buf[off : off + n_r]
        sc_flat = scale_buf[off : off + n_r]
        if tb > 1:
            n_g_val = n_alloc // tb
            tb_tiled: cla.Array | None = tbox_buf[off : off + n_alloc].reshape(
                n_g_val, tb
            )
            sb_tiled: cla.Array | None = sbox_buf[off : off + n_alloc].reshape(
                n_g_val, tb
            )
            sc_tiled: cla.Array | None = scale_buf[off : off + n_alloc].reshape(
                n_g_val, tb
            )
        else:
            tb_tiled = None
            sb_tiled = None
            sc_tiled = None
        steps.append(
            PDEList1StreamStep(
                case_id=cid,
                n_pairs=n_r,
                tbox_idx_dev=tb_flat,
                sbox_idx_dev=sb_flat,
                scale_dev=sc_flat,
                tiled_tbox_idx_dev=tb_tiled,
                tiled_sbox_idx_dev=sb_tiled,
                tiled_scale_dev=sc_tiled,
            )
        )
        off += n_alloc

    return PDEList1StreamPlan(
        n_tboxes=n_tboxes_val,
        tile_b=tb,
        pad_rows=pad_rows,
        steps=tuple(steps),
        _tbox_buf=tbox_buf,
        _sbox_buf=sbox_buf,
        _scale_buf=scale_buf,
    )


def _choose_local_list1_params(
    queue: cl.CommandQueue,
    n_src: int,
    n_tgt: int,
    itemsize: int,
) -> tuple[int, int, int] | None:
    """Choose portable ``(n_src_cap, n_tgt_cap, wg_size)`` respecting device limits.

    Cooperative 1-WG-per-box ``__local`` staging is selected only when
    ``n_src <= 144`` and ``n_tgt <= 64`` (covering 2D ``q <= 12`` and 3D
    ``q <= 4`` where it delivers 1.15x-1.62x speedups).  Larger 3D stencils
    route to the flat per-(box, target) ``pde_compressed_list1_csr`` kernel to
    preserve GPU SM occupancy.
    """
    if int(n_src) > 144 or int(n_tgt) > 64:
        return None
    dev = queue.device
    max_wg = int(dev.max_work_group_size)
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    local_mem = int(dev.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None

    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    target_wg = 32
    wg = max(min(target_wg, max_wg_pow2), 1)

    # Ensure src_cap > wg and tgt_cap > wg so ms.inner and h.inner share static l.0 extent wg.
    min_cap = max(32, 2 * wg)
    src_cap = next_pow2_at_least(n_src, min_cap)
    tgt_cap = next_pow2_at_least(n_tgt, min_cap)
    if (src_cap + tgt_cap) * int(itemsize) > local_mem // 2:
        return None
    return src_cap, tgt_cap, wg


def _choose_gpu_outer_product_params(
    queue: cl.CommandQueue,
    plan_tile_b: int,
    n_col: int,
    dtype: np.dtype[Any],
    *,
    mode: str,
) -> tuple[int, int, int] | None:
    """Choose ``(sub_b, tile_h, wg_h)`` for 2D outer-product GPU List 1, or ``None``.

    Enforces a strict ``<= 128 B`` private register accumulator budget
    (``sub_b * tile_h * itemsize <= 128``), ``wg_h = 32`` (zero Loopty static
    cost-model warnings across integrated and discrete GPUs), exact divisibility
    ``plan_tile_b % sub_b == 0`` for zero-copy buffer reshaping, and only
    enables each mode where live GPU measurements confirm a real speedup over
    the 1-harmonic register-tiled baseline (no tail-launch regressions).
    """
    tb_plan = int(plan_tile_b)
    nc = int(n_col)
    if tb_plan < 2 or nc < 64:
        return None
    dev = queue.device
    max_wg = int(getattr(dev, "max_work_group_size", 64))
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    wg_h_val = 32
    if max_wg < wg_h_val:
        return None

    dt = np.dtype(dtype)
    itemsize = int(dt.itemsize)
    # Double-precision dtypes (float64 / complex128) benefit substantially from
    # 2D outer-product register blocking (1.12x-1.36x verified on live GPU);
    # single-precision (float32 / complex64) stays on Wave-8g single-launch
    # high-occupancy tiling so tail launches never regress small/medium solves.
    if dt not in (np.dtype(np.float64), np.dtype(np.complex128)):
        return None

    if mode == "resident":
        if dt == np.dtype(np.float64):
            # (4, 4, 32) [128 B] excels when remainder mod 128 is small (e.g.
            # 3D q=8 n_tgt=400 -> 1.12x); otherwise (8, 2, 32) [128 B] gives a
            # consistent 1.02x-1.14x win across 3D q=6, 10 with tiny tails.
            if nc >= 256 and (nc % 128) <= 32:
                cands: tuple[tuple[int, int], ...] = ((4, 4), (8, 2), (4, 2))
            elif nc >= 128:
                cands = ((8, 2), (4, 2))
            else:
                return None
        else:
            # complex128: enable for large 3D tables (n_tgt >= 400).
            if nc < 400:
                return None
            cands = ((4, 2),)
    elif mode == "stream":
        # Enable for 3D q >= 8 (n_tgt >= 256) or exact mod-64 multiples >= 128
        # where live GPU benchmarks confirm 1.16x-1.36x speedups.
        if nc < 256 and not (nc >= 128 and nc % 64 == 0):
            return None
        cands = ((4, 2),) if dt == np.dtype(np.complex128) else ((8, 2), (4, 2))
    elif mode in ("svd_proj", "svd_recon"):
        # Enable only when compute per step amortizes any tail launch:
        # svd_proj needs rank >= 128 (exact mod-64 or <=20% tail);
        # svd_recon needs n_tgt >= 512 (fp64) or >= 256 (complex128), or exact
        # mod-64 >= 256.
        bn_svd = 2 * wg_h_val
        rem_svd = nc % bn_svd
        if mode == "svd_proj":
            if nc < 2 * bn_svd or (rem_svd != 0 and rem_svd * 5 > nc):
                return None
        else:
            min_recon = 256 if dt == np.dtype(np.complex128) else 512
            if nc < min_recon and not (nc >= 256 and rem_svd == 0):
                return None
            if rem_svd != 0 and rem_svd * 5 > nc:
                return None
        cands = ((4, 2),) if dt == np.dtype(np.complex128) else ((8, 2), (4, 2))
    else:
        raise ValueError(f"unknown outer-product mode: {mode!r}")

    for sub_b, th in cands:
        if (
            tb_plan % sub_b == 0
            and sub_b * th * itemsize <= 128
            and nc >= th * wg_h_val
        ):
            return (sub_b, th, wg_h_val)
    return None


def _choose_gpu_tiled_list1_wg(queue: cl.CommandQueue, n_tgt: int) -> int:
    """Choose portable 1D work-group size along ``h`` for ``pde_compressed_list1_gpu_tiled``."""
    dev = queue.device
    max_wg = int(dev.max_work_group_size)
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    if max_wg < 1:
        return 1
    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    target_wg = (
        128
        if (max_wg >= 512 and int(n_tgt) >= 128)
        else (64 if int(n_tgt) >= 64 else 32)
    )
    return max(min(target_wg, max_wg_pow2), 1)


def build_pde_list1_gpu_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
) -> PDEList1GPUPlan:
    """Pack CSR List 1 pairs into vectorized degree buckets on *queue*."""
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    has_empty = bool(np.any(counts == 0))
    if not np.any(counts > 0):
        return PDEList1GPUPlan(buckets=(), has_empty_boxes=has_empty)

    sbox_h = np.asarray(pair_sbox_host, dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host, dtype=np.int32)
    scale_h = np.asarray(pair_scale_host)
    buckets = [
        PDEList1GPUBucket(
            tbox_idx_dev=cla.to_device(
                queue, np.ascontiguousarray(rows, dtype=np.int32)
            ),
            pair_sbox_dev=cla.to_device(queue, sbox_2d),
            pair_case_idx_dev=cla.to_device(queue, cid_2d),
            pair_scale_dev=cla.to_device(queue, scale_2d),
        )
        for rows, (sbox_2d, cid_2d, scale_2d) in iter_csr_degree_buckets(
            starts,
            (sbox_h, cid_h, scale_h),
            max_pad_fraction=0.125,
            min_bucket_boxes=64,
        )
    ]
    return PDEList1GPUPlan(buckets=tuple(buckets), has_empty_boxes=has_empty)


def build_pde_list1_cpu_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    *,
    tile_b: int = 4,
) -> PDEList1CPUPlan | None:
    """Pack CSR List 1 pairs into shared-stencil ``tile_b``-box CPU buckets.

    Boxes sharing identical neighbor case-index sequences are tiled in groups
    of *tile_b* so each ``T_cases_T[case, m, h]`` row is loaded once and reused
    across *tile_b* target boxes in registers.  Returns ``None`` when fewer
    than half of the pairs can be tiled (e.g. tiny or highly irregular meshes).
    """
    tb = int(tile_b)
    if tb < 2:
        raise ValueError(f"tile_b must be >= 2, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    total_pairs = int(starts[-1]) if starts.size else 0
    if total_pairs == 0 or counts.size < tb:
        return None

    has_empty = bool(np.any(counts == 0))
    sbox_h = np.asarray(pair_sbox_host, dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host, dtype=np.int32)
    scale_h = np.asarray(pair_scale_host)

    buckets: list[PDEList1CPUTileBucket] = []
    rem_rows_list: list[np.ndarray] = []
    tiled_pairs = 0

    for deg in np.unique(counts[counts > 0]).tolist():
        deg_i = int(deg)
        rows = np.flatnonzero(counts == deg_i)
        if rows.size < tb:
            rem_rows_list.append(rows)
            continue
        gather = starts[rows][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
        cids_2d = cid_h[gather]
        if bool(np.all(cids_2d == cids_2d[0:1])):
            groups: list[tuple[np.ndarray, np.ndarray]] = [(rows, cids_2d[0])]
        else:
            uniq_cids, inv = np.unique(cids_2d, axis=0, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            inv_s = inv[order]
            rows_s = rows[order]
            splits = np.flatnonzero(np.diff(inv_s)) + 1
            grp_bounds = np.concatenate(([0], splits, [rows_s.size]))
            groups = [
                (rows_s[grp_bounds[i] : grp_bounds[i + 1]], uniq_cids[inv_s[grp_bounds[i]]])
                for i in range(grp_bounds.size - 1)
            ]

        for grp_rows, case_seq in groups:
            n_g_val = int(grp_rows.size) // tb
            if n_g_val == 0:
                rem_rows_list.append(grp_rows)
                continue
            used = grp_rows[: n_g_val * tb]
            if grp_rows.size > used.size:
                rem_rows_list.append(grp_rows[used.size :])
            g_idx = starts[used][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
            sbox_t = np.ascontiguousarray(
                sbox_h[g_idx].reshape(n_g_val, tb, deg_i).transpose(0, 2, 1),
                dtype=np.int32,
            )
            scale_t = np.ascontiguousarray(
                scale_h[g_idx].reshape(n_g_val, tb, deg_i).transpose(0, 2, 1)
            )
            buckets.append(
                PDEList1CPUTileBucket(
                    tbox_idx_dev=cla.to_device(
                        queue, np.ascontiguousarray(used.reshape(n_g_val, tb), dtype=np.int32)
                    ),
                    pair_sbox_dev=cla.to_device(queue, sbox_t),
                    pair_case_idx_dev=cla.to_device(
                        queue, np.ascontiguousarray(case_seq, dtype=np.int32)
                    ),
                    pair_scale_dev=cla.to_device(queue, scale_t),
                )
            )
            tiled_pairs += n_g_val * tb * deg_i

    if not buckets or tiled_pairs * 2 < total_pairs:
        return None

    if rem_rows_list:
        rem_rows = np.concatenate(rem_rows_list)
        rem_cnts = counts[rem_rows]
        rem_starts = np.zeros(rem_rows.size + 1, dtype=np.int32)
        np.cumsum(rem_cnts, out=rem_starts[1:])
        rem_flat = np.concatenate(
            [np.arange(starts[r], starts[r + 1], dtype=np.int64) for r in rem_rows]
        )
        rem_tbox_dev = cla.to_device(queue, np.ascontiguousarray(rem_rows, dtype=np.int32))
        rem_starts_dev = cla.to_device(queue, rem_starts)
        rem_sbox_dev = cla.to_device(queue, np.ascontiguousarray(sbox_h[rem_flat], dtype=np.int32))
        rem_cid_dev = cla.to_device(queue, np.ascontiguousarray(cid_h[rem_flat], dtype=np.int32))
        rem_scale_dev = cla.to_device(queue, np.ascontiguousarray(scale_h[rem_flat]))
    else:
        rem_tbox_dev = None
        rem_starts_dev = None
        rem_sbox_dev = None
        rem_cid_dev = None
        rem_scale_dev = None

    return PDEList1CPUPlan(
        tile_b=tb,
        buckets=tuple(buckets),
        has_empty_boxes=has_empty,
        rem_tbox_idx_dev=rem_tbox_dev,
        rem_csr_starts_dev=rem_starts_dev,
        rem_pair_sbox_dev=rem_sbox_dev,
        rem_pair_case_idx_dev=rem_cid_dev,
        rem_pair_scale_dev=rem_scale_dev,
    )


def _build_gpu_plan_from_dev(
    queue: cl.CommandQueue,
    csr_starts_dev: cla.Array,
    sbox_vals: cla.Array,
    cid_vals: cla.Array,
    scale_vals: cla.Array,
    n_pairs: int,
    wait_for: Sequence[cl.Event] | None = None,
) -> PDEList1GPUPlan:
    """Build a fresh :class:`PDEList1GPUPlan` from device CSR buffers.

    Waits for *wait_for* and pending CSR array events before reading back to
    host, and handles zero-size pair buffers without dereferencing ``.data``.
    """
    deps = collect_events(wait_for, csr_starts_dev, sbox_vals, cid_vals, scale_vals)
    if deps:
        cl.wait_for_events(deps)
    starts_h = (
        np.empty(0, dtype=np.int32)
        if int(csr_starts_dev.size) == 0
        else csr_starts_dev.get(queue=queue)
    )
    if int(n_pairs) == 0 or int(sbox_vals.size) == 0:
        sbox_h = np.empty(0, dtype=np.int32)
        cid_h = np.empty(0, dtype=np.int32)
        scale_h = np.empty(0, dtype=scale_vals.dtype)
    else:
        sbox_h = sbox_vals.get(queue=queue)
        cid_h = cid_vals.get(queue=queue)
        scale_h = scale_vals.get(queue=queue)
    return build_pde_list1_gpu_plan(queue, starts_h, sbox_h, cid_h, scale_h)


# }}}


# {{{ Runtime launch wrappers


def run_extract_modes(
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    mode_idx_dev: cla.Array,
    out_dev: cla.Array,
    *,
    box_scale_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_extract_modes`` (or ``pde_extract_modes_box_scale``) on *queue*."""
    if box_scale_dev is not None:
        sched = specialize_schedule(
            select_2d_schedule(
                pde_extract_modes_box_scale_schedule,
                queue,
                transform,
                int(out_dev.shape[1]),
                int(out_dev.shape[0]),
            ),
            ("T_val", np.dtype(out_dev.dtype)),
        )
        return sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=("mode_idx",),
            auto_events=True,
            x=x_dev,
            mode_idx=mode_idx_dev,
            box_scale=box_scale_dev,
            out=out_dev,
        )
    sched = specialize_schedule(
        select_2d_schedule(
            pde_extract_modes_schedule,
            queue,
            transform,
            int(out_dev.shape[1]),
            int(out_dev.shape[0]),
        ),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("mode_idx",),
        auto_events=True,
        x=x_dev,
        mode_idx=mode_idx_dev,
        out=out_dev,
    )


def run_verify_canonical_weights(
    queue: cl.CommandQueue,
    src_w_dev: cla.Array,
    src_f_dev: cla.Array,
    box_gidx_dev: cla.Array,
    inv_w_unit_dev: cla.Array,
    inv_box_vol_dev: cla.Array,
    *,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[float, float]:
    """Return ``(diff_max, ref_max)`` verifying ``src_w == src_f * w`` with O(1) temp memory."""
    n_act, n_q_val = int(box_gidx_dev.shape[0]), int(box_gidx_dev.shape[1])
    if n_act == 0 or n_q_val == 0:
        return 0.0, 0.0
    val_dt = np.dtype(src_f_dev.dtype)
    is_complex = val_dt.kind == "c"
    kind, wg = resolve_transform_kind(queue, transform)
    if kind == "cpu":
        n_slots_val = next(s for s in (64, 16, 4, 1) if s <= n_act)
        n_lanes_val = 1
        sched = specialize_schedule(
            pde_verify_canonical_weights_schedule(
                "cpu", n_slots=n_slots_val, is_complex=is_complex
            ),
            ("T_val", val_dt),
        )
    else:
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        wi_sizes = getattr(queue.device, "max_work_item_sizes", None)
        if wi_sizes:
            max_wg = min(max_wg, int(wi_sizes[0]))
        max_wg_pow2 = 1 << (max(max_wg, 1).bit_length() - 1)
        lane_cap = min(max(wg, 32), max_wg_pow2, 64, n_q_val)
        n_slots_val = next(s for s in (256, 64, 16, 4, 1) if s <= n_act)
        n_lanes_val = next(
            lane_sz for lane_sz in (64, 32, 16, 4, 1) if lane_sz <= lane_cap
        )
        sched = specialize_schedule(
            pde_verify_canonical_weights_schedule(
                "gpu", n_lanes_val, n_slots=n_slots_val, is_complex=is_complex
            ),
            ("T_val", val_dt),
        )
    b_windows = [(0, n_act // n_slots_val)]
    if n_act % n_slots_val != 0:
        b_windows.append((n_act - n_slots_val, 1))
    t_windows = [(0, n_q_val // n_lanes_val)]
    if n_q_val % n_lanes_val != 0:
        t_windows.append((n_q_val - n_lanes_val, 1))
    slot_diff = cla.empty(
        queue, (n_slots_val, n_lanes_val), dtype=np.float64, allocator=allocator
    )
    slot_ref = cla.empty(
        queue, (n_slots_val, n_lanes_val), dtype=np.float64, allocator=allocator
    )
    diff_max = 0.0
    ref_max = 0.0
    cur_wait = wait_for
    for b_off_val, n_b_it in b_windows:
        for t_off_val, n_t_it in t_windows:
            evt = sched.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("box_gidx",),
                auto_events=True,
                n_b_iters=n_b_it,
                n_t_iters=n_t_it,
                b_off=b_off_val,
                t_off=t_off_val,
                src_w=src_w_dev,
                src_f=src_f_dev,
                box_gidx=box_gidx_dev,
                inv_w_unit=inv_w_unit_dev,
                inv_box_vol=inv_box_vol_dev,
                slot_diff=slot_diff,
                slot_ref=slot_ref,
            )
            evt.wait()
            diff_max = max(diff_max, float(np.max(slot_diff.get(queue=queue))))
            ref_max = max(ref_max, float(np.max(slot_ref.get(queue=queue))))
            cur_wait = None
    del slot_diff, slot_ref
    return diff_max, ref_max


def run_box_disp_mass(
    queue: cl.CommandQueue,
    src_act_dev: cla.Array,
    disp_w_src_dev: cla.Array,
    box_scale_dev: cla.Array,
    out_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass`` on *queue*."""
    sched = specialize_schedule(
        select_1d_schedule(pde_box_disp_mass_schedule, queue, transform),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        src_act=src_act_dev,
        disp_w_src=disp_w_src_dev,
        box_scale=box_scale_dev,
        out=out_dev,
    )


def run_parity_matvec(
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    pmat: _ParitySparseMatrixDev,
    out_dev: cla.Array,
    *,
    src_idx_dev: cla.Array,
    dst_idx_dev: cla.Array,
    box_scale_dev: cla.Array | None = None,
    out_scale_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch the appropriate parity-blocked CSR matvec kernel on *queue*."""
    if box_scale_dev is not None and out_scale_dev is not None:
        raise ValueError("box_scale_dev and out_scale_dev cannot both be set")
    if box_scale_dev is not None and accumulate:
        raise ValueError("box_scale_dev with accumulate=True is not supported")

    n_out_val = int(pmat.n_out)
    n_boxes_val = int(src_idx_dev.size)
    val_dt = np.dtype(x_dev.dtype)
    out_dt = np.dtype(out_dev.dtype)

    # Coalesced register-tiled GPU parity-block GEMM fast path for octant-folded
    # operators (V_H_oct, S_up_oct, tail_oct): reuses each transposed parity block
    # across ``tile_b`` boxes in registers with unit-stride coalesced mat_T/out.
    kind, _wg = resolve_transform_kind(queue, transform)
    if (
        kind == "gpu"
        and n_boxes_val > 0
        and n_out_val > 0
        and out_scale_dev is None
        and pmat.block_mat_t_dev is not None
        and pmat.block_col_idx_dev is not None
        and pmat.n_par_blocks > 0
        and pmat.n_block_rows >= 4
        and out_dev.flags.c_contiguous
        and src_idx_dev.flags.c_contiguous
        and dst_idx_dev.flags.c_contiguous
        and (box_scale_dev is None or box_scale_dev.flags.c_contiguous)
    ):
        dev = queue.device
        max_wg = int(getattr(dev, "max_work_group_size", 64))
        max_wis = getattr(dev, "max_work_item_sizes", (max_wg,))
        max_l0 = int(max_wis[0]) if max_wis else max_wg
        # Keep register accumulator <= 16 doubles (8 complex128) on iGPUs/complex
        # and up to 16 doubles on discrete GPUs with >= 512 max work-group size.
        pref_tb = 16 if (val_dt.itemsize <= 8 and max_wg >= 512) else 8
        tb = pref_tb if n_boxes_val >= pref_tb else (8 if n_boxes_val >= 8 else 0)
        wg_r = min(
            max_wg,
            max_l0,
            64,
            max(16, next_pow2_at_least(int(pmat.n_block_rows))),
        )
        if tb > 0 and wg_r >= 16 and (wg_r & (wg_r - 1)) == 0:
            n_g_val = n_boxes_val // tb
            n_full = n_g_val * tb
            out_3d = out_dev.reshape(
                int(out_dev.shape[0]), pmat.n_par_blocks, pmat.n_block_rows
            )
            src_g = (
                src_idx_dev.reshape(n_g_val, tb)
                if n_full == n_boxes_val
                else src_idx_dev[:n_full].reshape(n_g_val, tb)
            )
            dst_g = (
                dst_idx_dev.reshape(n_g_val, tb)
                if n_full == n_boxes_val
                else dst_idx_dev[:n_full].reshape(n_g_val, tb)
            )
            blk_check = ("col_idx", "src_idx", "dst_idx")
            if box_scale_dev is not None:
                bs_g = (
                    box_scale_dev.reshape(n_g_val, tb)
                    if n_full == n_boxes_val
                    else box_scale_dev[:n_full].reshape(n_g_val, tb)
                )
                sched = specialize_schedule(
                    pde_parity_block_gemm_box_scale_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt),
                    ("T_out", out_dt),
                )
                evt = sched.launch(
                    queue,
                    wait_for=wait_for,
                    checking_once=blk_check,
                    auto_events=True,
                    x=x_dev,
                    mat_T=pmat.block_mat_t_dev,
                    col_idx=pmat.block_col_idx_dev,
                    src_idx=src_g,
                    dst_idx=dst_g,
                    box_scale=bs_g,
                    out=out_3d,
                )
            else:
                sched = specialize_schedule(
                    pde_parity_block_gemm_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt),
                    ("T_out", out_dt),
                    ("accumulate", bool(accumulate)),
                )
                evt = sched.launch(
                    queue,
                    wait_for=wait_for,
                    checking_once=blk_check,
                    auto_events=True,
                    x=x_dev,
                    mat_T=pmat.block_mat_t_dev,
                    col_idx=pmat.block_col_idx_dev,
                    src_idx=src_g,
                    dst_idx=dst_g,
                    out=out_3d,
                )
            if n_full == n_boxes_val:
                out_dev.add_event(evt)
                return evt
            # Handle the < tile_b remainder boxes with CSR fallback
            wait_for = [evt]
            src_idx_dev = src_idx_dev[n_full:]
            dst_idx_dev = dst_idx_dev[n_full:]
            if box_scale_dev is not None:
                box_scale_dev = box_scale_dev[n_full:]
            n_boxes_val = int(src_idx_dev.size)
    mat_vals = Rows(pmat.mat_vals_dev, offsets=pmat.row_starts_dev)
    col_idx = Rows(pmat.col_idx_dev, offsets=pmat.row_starts_dev)
    check_args = ("mat_vals", "col_idx", "src_idx", "dst_idx")
    if box_scale_dev is not None:
        sched = specialize_schedule(
            select_2d_schedule(
                pde_parity_matvec_box_scale_schedule,
                queue,
                transform,
                n_out_val,
                n_boxes_val,
            ),
            ("T_val", val_dt),
            ("T_out", out_dt),
        )
        return sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=check_args,
            auto_events=True,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            box_scale=box_scale_dev,
            out=out_dev,
        )
    if out_scale_dev is not None:
        sched = specialize_schedule(
            select_2d_schedule(
                pde_parity_matvec_out_scale_schedule,
                queue,
                transform,
                n_out_val,
                n_boxes_val,
            ),
            ("T_val", val_dt),
            ("T_out", out_dt),
            ("accumulate", bool(accumulate)),
        )
        return sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=check_args,
            auto_events=True,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            out_scale=out_scale_dev,
            out=out_dev,
        )
    sched = specialize_schedule(
        select_2d_schedule(
            pde_parity_matvec_schedule, queue, transform, n_out_val, n_boxes_val
        ),
        ("T_val", val_dt),
        ("T_out", out_dt),
        ("accumulate", bool(accumulate)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=check_args,
        auto_events=True,
        x=x_dev,
        mat_vals=mat_vals,
        col_idx=col_idx,
        src_idx=src_idx_dev,
        dst_idx=dst_idx_dev,
        out=out_dev,
    )


def run_octant_butterfly_scatter(
    queue: cl.CommandQueue,
    y_oct_dev: cla.Array,
    oct_meta: _OctantButterflyMeta,
    tgt_gidx_dev: cla.Array,
    pot_dev: cla.Array,
    *,
    accumulate: bool,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter`` on *queue*."""
    n_boxes_val = int(y_oct_dev.shape[0])
    val_dt = np.dtype(y_oct_dev.dtype)
    out_dt = np.dtype(pot_dev.dtype)
    par_signs_dev = oct_meta.node_par_signs_dev
    if np.dtype(par_signs_dev.dtype) != val_dt:
        par_signs_dev = par_signs_dev.with_queue(queue).astype(val_dt, queue=queue)
    sched = specialize_schedule(
        select_2d_schedule(
            pde_octant_butterfly_scatter_schedule,
            queue,
            transform,
            int(oct_meta.n_q),
            n_boxes_val,
        ),
        ("T_val", val_dt),
        ("T_out", out_dt),
        ("accumulate", bool(accumulate)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("node_oct_idx", "tgt_gidx"),
        auto_events=True,
        y_oct=y_oct_dev.reshape(n_boxes_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
    )


def _zero_device_buffer(
    queue: cl.CommandQueue,
    arr: cla.Array,
    wait_for: Sequence[cl.Event] | None,
    *,
    transform: str = "auto",
) -> cl.Event:
    """Fill device array *arr* with zeros and attach its event."""
    deps = collect_events(wait_for, arr) or None
    if arr.flags.c_contiguous:
        evt = cl.enqueue_fill_buffer(
            queue,
            arr.base_data,
            np.uint8(0),
            int(getattr(arr, "offset", 0)),
            int(arr.nbytes),
            wait_for=deps,
        )
        arr.add_event(evt)
        return evt
    sched = specialize_schedule(
        select_2d_schedule(
            pde_zero_2d_schedule,
            queue,
            transform,
            int(arr.shape[1]),
            int(arr.shape[0]),
        ),
        ("T_val", np.dtype(arr.dtype)),
    )
    return sched.launch(queue, wait_for=deps, auto_events=True, out=arr)


class _StreamOuterRunner:
    """2D outer-product streamed case launcher compatible with ``loopty.stream_batches``.

    Runs ``pde_stream_case_list1_outer_gpu`` over the full ``n_gh * bn`` target
    column prefix and (when ``h_rem > 0``) a zero-copy ``pde_stream_case_list1_tiled``
    tail on the same device ``T_case`` buffer, avoiding duplicate H2D transfers.
    """

    def __init__(
        self,
        outer_sched: Schedule,
        tail_sched: Schedule | None,
        n_gh: int,
        h_main: int,
        h_rem: int,
    ) -> None:
        """Bind outer-product main and optional tail schedules."""
        self.outer_sched = outer_sched
        self.tail_sched = tail_sched
        self.n_gh = int(n_gh)
        self.h_main = int(h_main)
        self.h_rem = int(h_rem)

    def launch(
        self,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        src_l2: cla.Array,
        T_case: cla.Array,
        tbox_idx: cla.Array,
        sbox_idx: cla.Array,
        scale: cla.Array,
        u_H: cla.Array,
    ) -> cl.Event:
        """Launch outer-product main tile plus optional tail on device ``T_case``."""
        has_tail = self.tail_sched is not None and self.h_rem > 0
        evt = self.outer_sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=checking_once,
            auto_events=(auto_events and not has_tail),
            n_gh=self.n_gh,
            src_l2=src_l2,
            T_case=T_case,
            tbox_idx=tbox_idx,
            sbox_idx=sbox_idx,
            scale=scale,
            u_H=u_H,
        )
        if has_tail:
            assert self.tail_sched is not None
            evt = self.tail_sched.launch(
                queue,
                wait_for=[evt],
                checking_once=checking_once,
                auto_events=auto_events,
                n_h=self.h_rem,
                t_h_offset=self.h_main,
                u_h_offset=self.h_main,
                src_l2=src_l2,
                T_case=T_case,
                tbox_idx=tbox_idx,
                sbox_idx=sbox_idx,
                scale=scale,
                u_H=u_H,
            )
        return evt


class _SVDTwoStageRunner:
    """Two-stage low-rank List 1 launcher compatible with ``loopty.stream_batches``."""

    def __init__(
        self,
        proj_sched: Schedule,
        recon_sched: Schedule,
        tile_b: int,
        *,
        proj_outer_sched: Schedule | None = None,
        proj_tail_sched: Schedule | None = None,
        proj_bn: int = 0,
        recon_outer_sched: Schedule | None = None,
        recon_tail_sched: Schedule | None = None,
        recon_bn: int = 0,
    ) -> None:
        """Bind stage-1 projection and stage-2 reconstruction Loopty schedules."""
        self.proj_sched = proj_sched
        self.recon_sched = recon_sched
        self.tile_b = int(tile_b)
        self.proj_outer_sched = proj_outer_sched
        self.proj_tail_sched = proj_tail_sched
        self.proj_bn = int(proj_bn)
        self.recon_outer_sched = recon_outer_sched
        self.recon_tail_sched = recon_tail_sched
        self.recon_bn = int(recon_bn)

    def launch(
        self,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        src_l2: cla.Array,
        U_case: cla.Array,
        V_case: cla.Array,
        sbox_idx: cla.Array,
        scale: cla.Array,
        tbox_idx: cla.Array,
        u_H: cla.Array,
        tmp_buf: cla.Array,
    ) -> cl.Event:
        """Launch ``tmp = (scale * src_l2) @ U_case`` then ``u_H += tmp @ V_case``."""
        n_g_step = int(sbox_idx.shape[0])
        rank_step = int(U_case.shape[1])
        n_tgt_step = int(u_H.shape[1])
        tmp_view = tmp_buf[: n_g_step * self.tile_b * rank_step].reshape(
            n_g_step, self.tile_b, rank_step
        )
        proj_check = tuple(a for a in checking_once if a == "sbox_idx")
        recon_check = tuple(a for a in checking_once if a == "tbox_idx")

        use_proj_outer = (
            self.proj_outer_sched is not None
            and self.proj_bn > 0
            and rank_step >= 2 * self.proj_bn
            and (
                rank_step % self.proj_bn == 0
                or (rank_step % self.proj_bn) * 5 <= rank_step
            )
        )
        if use_proj_outer:
            assert self.proj_outer_sched is not None
            n_gk_step = rank_step // self.proj_bn
            k_main = n_gk_step * self.proj_bn
            k_rem = rank_step - k_main
            evt1 = self.proj_outer_sched.launch(
                queue,
                wait_for=wait_for,
                checking_once=proj_check,
                auto_events=False,
                n_gk=n_gk_step,
                src_l2=src_l2,
                U_case=U_case,
                sbox_idx=sbox_idx,
                scale=scale,
                tmp=tmp_view,
            )
            if k_rem > 0:
                assert self.proj_tail_sched is not None
                evt1 = self.proj_tail_sched.launch(
                    queue,
                    wait_for=[evt1],
                    checking_once=proj_check,
                    auto_events=False,
                    n_k=k_rem,
                    k_offset=k_main,
                    src_l2=src_l2,
                    U_case=U_case,
                    sbox_idx=sbox_idx,
                    scale=scale,
                    tmp=tmp_view,
                )
        else:
            evt1 = self.proj_sched.launch(
                queue,
                wait_for=wait_for,
                checking_once=proj_check,
                auto_events=False,
                src_l2=src_l2,
                U_case=U_case,
                sbox_idx=sbox_idx,
                scale=scale,
                tmp=tmp_view,
            )

        use_recon_outer = (
            self.recon_outer_sched is not None
            and self.recon_bn > 0
            and n_tgt_step >= self.recon_bn
        )
        if use_recon_outer:
            assert self.recon_outer_sched is not None
            n_gh_step = n_tgt_step // self.recon_bn
            h_main = n_gh_step * self.recon_bn
            h_rem = n_tgt_step - h_main
            evt2 = self.recon_outer_sched.launch(
                queue,
                wait_for=[evt1],
                checking_once=recon_check,
                auto_events=(auto_events and h_rem == 0),
                n_gh=n_gh_step,
                tmp=tmp_view,
                V_case=V_case,
                tbox_idx=tbox_idx,
                u_H=u_H,
            )
            if h_rem > 0:
                assert self.recon_tail_sched is not None
                evt2 = self.recon_tail_sched.launch(
                    queue,
                    wait_for=[evt2],
                    checking_once=recon_check,
                    auto_events=auto_events,
                    n_h=h_rem,
                    h_offset=h_main,
                    tmp=tmp_view,
                    V_case=V_case,
                    tbox_idx=tbox_idx,
                    u_H=u_H,
                )
            return evt2

        return self.recon_sched.launch(
            queue,
            wait_for=[evt1],
            checking_once=recon_check,
            auto_events=auto_events,
            tmp=tmp_view,
            V_case=V_case,
            tbox_idx=tbox_idx,
            u_H=u_H,
        )


def run_svd_list1_steps(
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    svd_factors: PDEList1SVDFactors,
    stream_plan: PDEList1StreamPlan,
    steps: Sequence[PDEList1StreamStep],
    u_H_dev: cla.Array,
    *,
    transform: str = "auto",
    slots: int = 2,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Accumulate low-rank SVD List 1 *steps* into ``u_H_dev`` (resident or streamed).

    Uses a single reusable device buffer ``tmp_buf`` sized to the maximum
    single-step ``(n_rows * r_c)`` across *steps*, executing the two coalesced
    register-unrolled kernels ``pde_list1_svd_project`` and
    ``pde_list1_svd_reconstruct``.  When ``svd_factors.factors_dev`` is
    populated, launches directly on resident device factors with zero H2D
    traffic; otherwise streams ``(U_c, V_c)`` host pairs via
    ``loopty.stream_batches``.
    """
    active_steps = tuple(
        step for step in steps if int(svd_factors.ranks.get(step.case_id, 0)) > 0
    )
    if not active_steps or u_H_dev.size == 0:
        deps = collect_events(wait_for, src_l2_dev, u_H_dev)
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    val_dt = np.dtype(u_H_dev.dtype)
    n_tgt_val = int(u_H_dev.shape[1])
    kind, _wg = resolve_transform_kind(queue, transform)
    use_pinned = bool(queue.device.type & cl.device_type.GPU)

    use_tiled = (
        stream_plan.tile_b > 1
        and all(step.tiled_tbox_idx_dev is not None for step in active_steps)
        and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
    )
    svd_tb = _choose_svd_tile_b(
        queue, kind, stream_plan.tile_b, val_dt, use_tiled=use_tiled
    )
    max_rank = max(int(svd_factors.ranks[s.case_id]) for s in active_steps)
    proj_outer_params: tuple[int, int, int] | None = None
    recon_outer_params: tuple[int, int, int] | None = None
    if kind == "gpu" and use_tiled:
        recon_outer_params = _choose_gpu_outer_product_params(
            queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="svd_recon"
        )
        proj_outer_params = _choose_gpu_outer_product_params(
            queue, stream_plan.tile_b, max_rank, val_dt, mode="svd_proj"
        )
        if recon_outer_params is not None:
            svd_tb = recon_outer_params[0]
        elif proj_outer_params is not None:
            svd_tb = proj_outer_params[0]
    u_h_use = u_H_dev if svd_tb > 1 else u_H_dev[: stream_plan.n_tboxes]

    max_rows = max(
        (
            int(s.tiled_tbox_idx_dev.size)
            if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None)
            else int(s.n_pairs)
        )
        for s in active_steps
    )
    tmp_buf = cla.empty(
        queue, (max_rows * max_rank,), dtype=val_dt, allocator=allocator
    )

    proj_outer_sched: Schedule | None = None
    proj_tail_sched: Schedule | None = None
    proj_bn = 0
    recon_outer_sched: Schedule | None = None
    recon_tail_sched: Schedule | None = None
    recon_bn = 0
    if kind == "cpu":
        proj_sched = pde_list1_svd_project_schedule("cpu", svd_tb, val_dtype=val_dt)
        recon_sched = pde_list1_svd_reconstruct_schedule(
            "cpu", svd_tb, val_dtype=val_dt
        )
    else:
        wg_proj = _choose_gpu_tiled_list1_wg(queue, max_rank)
        wg_recon = _choose_gpu_tiled_list1_wg(queue, n_tgt_val)
        proj_sched = pde_list1_svd_project_schedule(
            "gpu", svd_tb, wg_proj, val_dtype=val_dt
        )
        recon_sched = pde_list1_svd_reconstruct_schedule(
            "gpu", svd_tb, wg_recon, val_dtype=val_dt
        )
        # Allow any step whose exact rank_step qualifies for outer-product proj
        # (even if max_rank itself had an awkward remainder) whenever svd_tb fits.
        if (
            svd_tb > 1
            and val_dt in (np.dtype(np.float64), np.dtype(np.complex128))
            and svd_tb * 2 * val_dt.itemsize <= 128
            and (proj_outer_params is not None or recon_outer_params is not None)
        ):
            op_th = 2
            op_wg = 32
            if proj_outer_params is not None or any(
                int(svd_factors.ranks[s.case_id]) >= 2 * op_th * op_wg
                and (
                    int(svd_factors.ranks[s.case_id]) % (op_th * op_wg) == 0
                    or (int(svd_factors.ranks[s.case_id]) % (op_th * op_wg)) * 5
                    <= int(svd_factors.ranks[s.case_id])
                )
                for s in active_steps
            ):
                proj_outer_sched = pde_list1_svd_project_outer_gpu_schedule(
                    svd_tb, op_th, op_wg, val_dtype=val_dt
                )
                proj_tail_sched = pde_list1_svd_project_tail_gpu_schedule(
                    svd_tb, wg_proj, val_dtype=val_dt
                )
                proj_bn = op_th * op_wg
            if recon_outer_params is not None:
                _, r_th, r_wg = recon_outer_params
                recon_outer_sched = pde_list1_svd_reconstruct_outer_gpu_schedule(
                    svd_tb, r_th, r_wg, val_dtype=val_dt
                )
                recon_tail_sched = pde_list1_svd_reconstruct_tail_gpu_schedule(
                    svd_tb, wg_recon, val_dtype=val_dt
                )
                recon_bn = r_th * r_wg

    runner = _SVDTwoStageRunner(
        proj_sched,
        recon_sched,
        svd_tb,
        proj_outer_sched=proj_outer_sched,
        proj_tail_sched=proj_tail_sched,
        proj_bn=proj_bn,
        recon_outer_sched=recon_outer_sched,
        recon_tail_sched=recon_tail_sched,
        recon_bn=recon_bn,
    )
    step_kw = []
    for step in active_steps:
        if svd_tb > 1:
            assert step.tiled_tbox_idx_dev is not None
            assert step.tiled_sbox_idx_dev is not None
            assert step.tiled_scale_dev is not None
            step_kw.append(
                {
                    "tbox_idx": step.tiled_tbox_idx_dev.reshape(-1, svd_tb),
                    "sbox_idx": step.tiled_sbox_idx_dev.reshape(-1, svd_tb),
                    "scale": step.tiled_scale_dev.reshape(-1, svd_tb),
                }
            )
        else:
            step_kw.append(
                {
                    "tbox_idx": step.tbox_idx_dev.reshape(step.n_pairs, 1),
                    "sbox_idx": step.sbox_idx_dev.reshape(step.n_pairs, 1),
                    "scale": step.scale_dev.reshape(step.n_pairs, 1),
                }
            )

    if svd_factors.factors_dev is not None:
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt: cl.Event | None = None
        last_idx = len(active_steps) - 1
        for i, (step, skw) in enumerate(zip(active_steps, step_kw, strict=True)):
            u_dev, v_dev = svd_factors.factors_dev[step.case_id]
            evt = runner.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("sbox_idx", "tbox_idx"),
                auto_events=(i == last_idx),
                src_l2=src_l2_dev,
                U_case=u_dev,
                V_case=v_dev,
                u_H=u_h_use,
                tmp_buf=tmp_buf,
                **skw,
            )
            cur_wait = [evt]
        assert evt is not None
    else:
        assert svd_factors.factors_host is not None
        batches = [
            {
                "U_case": svd_factors.factors_host[step.case_id][0],
                "V_case": svd_factors.factors_host[step.case_id][1],
            }
            for step in active_steps
        ]
        evt = stream_batches(
            runner,
            queue,
            batches,
            fixed_kwargs={
                "src_l2": src_l2_dev,
                "u_H": u_h_use,
                "tmp_buf": tmp_buf,
            },
            step_kwargs=step_kw,
            checking_once=("sbox_idx", "tbox_idx"),
            wait_for=wait_for,
            slots=slots,
            pinned=use_pinned,
        )

    tmp_buf.add_event(evt)
    u_H_dev.add_event(evt)
    del tmp_buf
    return evt


def run_streamed_list1(
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    T_cases_T_host: np.ndarray | Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: cla.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: cla.Array | None = None,
    csr_starts_dev: cla.Array | None = None,
    pair_sbox_dev: cla.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    slots: int = 2,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute double-buffered host-streamed compressed List 1 via ``loopty.stream_batches``.

    Zeroes ``u_H_dev`` first, then streams each active dense case matrix
    ``T_cases_T_host[c]`` and any low-rank SVD factor pairs ``(U_c, V_c)``
    across conflict-free ``Distinct`` rounds using ``slots`` reusable
    ping-pong device buffers without uploading the full ``T_cases_T`` tensor
    to device VRAM.  On GPUs, dense cases whose per-case matrix fits within
    *gemm_threshold_bytes* (default 16 MiB, covering 3D ``q <= 14``) route to
    the zero-barrier register-tiled ``pde_stream_case_list1_tiled`` kernel;
    larger matrices (or ``force_gemm=True``) route to the 2D ``__local``
    K-tiled ``pde_stream_case_list1_gemm`` kernel, while low-rank cases run
    through ``pde_list1_svd_project`` / ``pde_list1_svd_reconstruct``.
    """
    if u_H_dev.size == 0:
        deps = collect_events(
            wait_for,
            src_l2_dev,
            box_disp_mass_dev,
            u_H_dev,
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not stream_plan.steps:
        return evt

    svd_ranks = svd_factors.ranks if svd_factors is not None else {}
    dense_steps = tuple(
        step for step in stream_plan.steps if step.case_id not in svd_ranks
    )
    svd_steps = tuple(
        step for step in stream_plan.steps if step.case_id in svd_ranks
    )

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val = int(src_l2_dev.shape[1])
    n_tgt_val = int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)
    use_pinned = bool(queue.device.type & cl.device_type.GPU)

    if dense_steps:
        assert T_cases_T_host is not None
        batches = [
            {"T_case": T_cases_T_host[step.case_id]} for step in dense_steps
        ]
        fixed_kw = {"src_l2": src_l2_dev, "u_H": u_H_dev}

        use_tiled_gpu = (
            kind == "gpu"
            and stream_plan.tile_b > 1
            and all(step.tiled_tbox_idx_dev is not None for step in dense_steps)
            and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
        )

        launched_tiled = False
        if use_tiled_gpu and _should_use_streamed_gemm(
            n_src_val,
            n_tgt_val,
            val_dt,
            force_gemm=force_gemm,
            gemm_threshold_bytes=gemm_threshold_bytes,
        ):
            gemm_params = _choose_gpu_gemm_list1_params(
                queue,
                n_src_val,
                n_tgt_val,
                val_dt,
                allow_small_gpu=bool(force_gemm),
            )
            if (
                gemm_params is not None
                and stream_plan.tile_b == gemm_params[0] * gemm_params[1]
            ):
                rm, wm, rn, wn, bk = gemm_params
                bn = rn * wn
                n_gh_val = n_tgt_val // bn
                n_gk_val = n_src_val // bk
                n_krem_val = n_src_val % bk
                sched_gemm = pde_stream_case_list1_gemm_schedule(
                    rm, wm, rn, wn, bk, val_dtype=val_dt
                )
                step_kw_gemm = []
                for step in dense_steps:
                    assert step.tiled_tbox_idx_dev is not None
                    assert step.tiled_sbox_idx_dev is not None
                    assert step.tiled_scale_dev is not None
                    n_g_s = int(step.tiled_tbox_idx_dev.shape[0])
                    step_kw_gemm.append(
                        {
                            "n_gh": n_gh_val,
                            "n_gk": n_gk_val,
                            "n_krem": n_krem_val,
                            "tbox_idx": step.tiled_tbox_idx_dev.reshape(n_g_s, rm, wm),
                            "sbox_idx": step.tiled_sbox_idx_dev.reshape(n_g_s, rm, wm),
                            "scale": step.tiled_scale_dev.reshape(n_g_s, rm, wm),
                        }
                    )
                try:
                    if n_gh_val > 0:
                        evt = stream_batches(
                            sched_gemm,
                            queue,
                            batches,
                            fixed_kwargs=fixed_kw,
                            step_kwargs=step_kw_gemm,
                            checking_once=("tbox_idx", "sbox_idx"),
                            wait_for=[evt],
                            slots=slots,
                            pinned=use_pinned,
                        )
                    h_main = n_gh_val * bn
                    n_hrem = n_tgt_val - h_main
                    if n_hrem > 0:
                        tail_tb = (
                            8 if stream_plan.tile_b % 8 == 0 else stream_plan.tile_b
                        )
                        tail_wg = _choose_gpu_tiled_list1_wg(queue, n_hrem)
                        sched_tail = pde_stream_case_list1_tiled_schedule(
                            tail_tb, tail_wg, val_dtype=val_dt
                        )
                        batches_tail = [
                            {
                                "T_case": np.ascontiguousarray(
                                    T_cases_T_host[step.case_id][:, h_main:]
                                )
                            }
                            for step in dense_steps
                        ]
                        step_kw_tail = []
                        for step in dense_steps:
                            assert step.tiled_tbox_idx_dev is not None
                            assert step.tiled_sbox_idx_dev is not None
                            assert step.tiled_scale_dev is not None
                            step_kw_tail.append(
                                {
                                    "n_h": n_hrem,
                                    "t_h_offset": 0,
                                    "u_h_offset": h_main,
                                    "tbox_idx": step.tiled_tbox_idx_dev.reshape(
                                        -1, tail_tb
                                    ),
                                    "sbox_idx": step.tiled_sbox_idx_dev.reshape(
                                        -1, tail_tb
                                    ),
                                    "scale": step.tiled_scale_dev.reshape(-1, tail_tb),
                                }
                            )
                        evt = stream_batches(
                            sched_tail,
                            queue,
                            batches_tail,
                            fixed_kwargs=fixed_kw,
                            step_kwargs=step_kw_tail,
                            checking_once=("tbox_idx", "sbox_idx"),
                            wait_for=[evt],
                            slots=slots,
                            pinned=use_pinned,
                        )
                    launched_tiled = True
                except cl.LogicError as exc:
                    if exc.code in (
                        cl.status_code.INVALID_WORK_GROUP_SIZE,
                        cl.status_code.INVALID_WORK_ITEM_SIZE,
                    ):
                        launched_tiled = False
                    else:
                        raise

        if use_tiled_gpu and not launched_tiled:
            outer_params = _choose_gpu_outer_product_params(
                queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="stream"
            )
            if outer_params is not None:
                op_tb, op_th, op_wg = outer_params
                op_bn = op_th * op_wg
                n_gh_op = n_tgt_val // op_bn
                h_main_op = n_gh_op * op_bn
                h_rem_op = n_tgt_val - h_main_op
                sched_outer = pde_stream_case_list1_outer_gpu_schedule(
                    op_tb, op_th, op_wg, val_dtype=val_dt
                )
                sched_outer_tail = (
                    pde_stream_case_list1_tiled_schedule(
                        op_tb,
                        _choose_gpu_tiled_list1_wg(queue, h_rem_op),
                        val_dtype=val_dt,
                    )
                    if h_rem_op > 0
                    else None
                )
                outer_runner = _StreamOuterRunner(
                    sched_outer, sched_outer_tail, n_gh_op, h_main_op, h_rem_op
                )
                step_kw_outer = [
                    {
                        "tbox_idx": step.tiled_tbox_idx_dev.reshape(-1, op_tb),
                        "sbox_idx": step.tiled_sbox_idx_dev.reshape(-1, op_tb),
                        "scale": step.tiled_scale_dev.reshape(-1, op_tb),
                    }
                    for step in dense_steps
                    if step.tiled_tbox_idx_dev is not None
                    and step.tiled_sbox_idx_dev is not None
                    and step.tiled_scale_dev is not None
                ]
                try:
                    evt = stream_batches(
                        outer_runner,
                        queue,
                        batches,
                        fixed_kwargs=fixed_kw,
                        step_kwargs=step_kw_outer,
                        checking_once=("tbox_idx", "sbox_idx"),
                        wait_for=[evt],
                        slots=slots,
                        pinned=use_pinned,
                    )
                    launched_tiled = True
                except cl.LogicError as exc:
                    if exc.code in (
                        cl.status_code.INVALID_WORK_GROUP_SIZE,
                        cl.status_code.INVALID_WORK_ITEM_SIZE,
                    ):
                        launched_tiled = False
                    else:
                        raise

        if use_tiled_gpu and not launched_tiled:
            tiled_tb = _choose_svd_tile_b(
                queue, "gpu", stream_plan.tile_b, val_dt, use_tiled=True
            )
            tiled_wg = _choose_gpu_tiled_list1_wg(queue, n_tgt_val)
            sched_tiled = pde_stream_case_list1_tiled_schedule(
                tiled_tb, tiled_wg, val_dtype=val_dt
            )
            step_kw_tiled = [
                {
                    "n_h": n_tgt_val,
                    "t_h_offset": 0,
                    "u_h_offset": 0,
                    "tbox_idx": step.tiled_tbox_idx_dev.reshape(-1, tiled_tb),
                    "sbox_idx": step.tiled_sbox_idx_dev.reshape(-1, tiled_tb),
                    "scale": step.tiled_scale_dev.reshape(-1, tiled_tb),
                }
                for step in dense_steps
                if step.tiled_tbox_idx_dev is not None
                and step.tiled_sbox_idx_dev is not None
                and step.tiled_scale_dev is not None
            ]
            try:
                evt = stream_batches(
                    sched_tiled,
                    queue,
                    batches,
                    fixed_kwargs=fixed_kw,
                    step_kwargs=step_kw_tiled,
                    checking_once=("tbox_idx", "sbox_idx"),
                    wait_for=[evt],
                    slots=slots,
                    pinned=use_pinned,
                )
                launched_tiled = True
            except cl.LogicError as exc:
                if exc.code in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    launched_tiled = False
                else:
                    raise

        if not launched_tiled:
            u_h_flat = u_H_dev[: stream_plan.n_tboxes]
            fixed_flat = {"src_l2": src_l2_dev, "u_H": u_h_flat}
            if kind == "cpu":
                sched_flat = specialize_schedule(
                    pde_stream_case_list1_schedule("cpu"), ("T_val", val_dt)
                )
            else:
                max_b = max(step.n_pairs for step in dense_steps)
                in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, max_b)
                sched_flat = specialize_schedule(
                    pde_stream_case_list1_schedule("gpu", in_wg, out_wg),
                    ("T_val", val_dt),
                )
            step_kw_flat = [
                {
                    "tbox_idx": step.tbox_idx_dev,
                    "sbox_idx": step.sbox_idx_dev,
                    "scale": step.scale_dev,
                }
                for step in dense_steps
            ]
            evt = stream_batches(
                sched_flat,
                queue,
                batches,
                fixed_kwargs=fixed_flat,
                step_kwargs=step_kw_flat,
                checking_once=("tbox_idx", "sbox_idx"),
                wait_for=[evt],
                slots=slots,
                pinned=use_pinned,
            )

    if svd_steps:
        assert svd_factors is not None
        evt = run_svd_list1_steps(
            queue,
            src_l2_dev,
            svd_factors,
            stream_plan,
            svd_steps,
            u_H_dev,
            transform=transform,
            slots=slots,
            allocator=allocator,
            wait_for=[evt],
        )

    u_H_dev.add_event(evt)

    if box_disp_mass_dev is not None and n_pairs > 0:
        assert csr_starts_dev is not None and pair_sbox_dev is not None
        pair_sbox = Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev)
        disp_sched = specialize_schedule(
            select_1d_schedule(
                pde_compressed_list1_add_disp_schedule, queue, transform
            ),
            ("T_val", val_dt),
        )
        evt = disp_sched.launch(
            queue,
            wait_for=[evt],
            checking_once=("pair_sbox",),
            auto_events=True,
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[: stream_plan.n_tboxes, 0],
        )
        u_H_dev.add_event(evt)

    return evt


def run_resident_case_list1_gpu(
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    T_cases_T_dev: cla.Array,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: cla.Array,
    *,
    box_disp_mass_dev: cla.Array | None = None,
    csr_starts_dev: cla.Array | None = None,
    pair_sbox_dev: cla.Array | None = None,
    n_pairs: int = 0,
    force_gemm: bool = False,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute resident device-table case-grouped List 1 via 2D ``__local`` GEMM.

    Passes zero-copy device slices ``T_cases_T_dev[step.case_id]`` directly into
    ``pde_stream_case_list1_gemm`` (with a zero-copy ``pde_stream_case_list1_tiled``
    epilogue if ``n_tgt % bn != 0``), requiring zero host-to-device traffic.
    """
    if u_H_dev.size == 0:
        deps = collect_events(
            wait_for,
            src_l2_dev,
            T_cases_T_dev,
            box_disp_mass_dev,
            u_H_dev,
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform="gpu")
    if not stream_plan.steps:
        return evt

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val = int(src_l2_dev.shape[1])
    n_tgt_val = int(u_H_dev.shape[1])
    gemm_params = _choose_gpu_gemm_list1_params(
        queue,
        n_src_val,
        n_tgt_val,
        val_dt,
        allow_small_gpu=bool(force_gemm),
    )
    if (
        gemm_params is None
        or stream_plan.tile_b != gemm_params[0] * gemm_params[1]
        or int(u_H_dev.shape[0]) < stream_plan.n_tboxes + stream_plan.pad_rows
    ):
        raise ValueError(
            "run_resident_case_list1_gpu requires a GEMM-compatible stream_plan "
            "and padded u_H_dev"
        )

    rm, wm, rn, wn, bk = gemm_params
    bn = rn * wn
    n_gh_val = n_tgt_val // bn
    n_gk_val = n_src_val // bk
    n_krem_val = n_src_val % bk
    sched_gemm = pde_stream_case_list1_gemm_schedule(
        rm, wm, rn, wn, bk, val_dtype=val_dt
    )
    h_main = n_gh_val * bn
    n_hrem = n_tgt_val - h_main
    sched_tail: Schedule | None = None
    tail_tb = 8 if stream_plan.tile_b % 8 == 0 else stream_plan.tile_b
    if n_hrem > 0:
        tail_wg = _choose_gpu_tiled_list1_wg(queue, n_hrem)
        sched_tail = pde_stream_case_list1_tiled_schedule(
            tail_tb, tail_wg, val_dtype=val_dt
        )

    cur_wait: Sequence[cl.Event] = [evt]
    for step in stream_plan.steps:
        assert step.tiled_tbox_idx_dev is not None
        assert step.tiled_sbox_idx_dev is not None
        assert step.tiled_scale_dev is not None
        t_case_dev = T_cases_T_dev[step.case_id]
        n_g_s = int(step.tiled_tbox_idx_dev.shape[0])
        if n_gh_val > 0:
            evt = sched_gemm.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("tbox_idx", "sbox_idx"),
                auto_events=True,
                n_gh=n_gh_val,
                n_gk=n_gk_val,
                n_krem=n_krem_val,
                src_l2=src_l2_dev,
                T_case=t_case_dev,
                tbox_idx=step.tiled_tbox_idx_dev.reshape(n_g_s, rm, wm),
                sbox_idx=step.tiled_sbox_idx_dev.reshape(n_g_s, rm, wm),
                scale=step.tiled_scale_dev.reshape(n_g_s, rm, wm),
                u_H=u_H_dev,
            )
            cur_wait = [evt]
        if sched_tail is not None:
            evt = sched_tail.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("tbox_idx", "sbox_idx"),
                auto_events=True,
                n_h=n_hrem,
                t_h_offset=h_main,
                u_h_offset=h_main,
                src_l2=src_l2_dev,
                T_case=t_case_dev,
                tbox_idx=step.tiled_tbox_idx_dev.reshape(-1, tail_tb),
                sbox_idx=step.tiled_sbox_idx_dev.reshape(-1, tail_tb),
                scale=step.tiled_scale_dev.reshape(-1, tail_tb),
                u_H=u_H_dev,
            )
            cur_wait = [evt]

    u_H_dev.add_event(evt)

    if box_disp_mass_dev is not None and n_pairs > 0:
        assert csr_starts_dev is not None and pair_sbox_dev is not None
        pair_sbox = Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev)
        disp_sched = specialize_schedule(
            select_1d_schedule(
                pde_compressed_list1_add_disp_schedule, queue, "gpu"
            ),
            ("T_val", val_dt),
        )
        evt = disp_sched.launch(
            queue,
            wait_for=[evt],
            checking_once=("pair_sbox",),
            auto_events=True,
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[: stream_plan.n_tboxes, 0],
        )
        u_H_dev.add_event(evt)

    return evt


def run_resident_hybrid_list1(
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    T_cases_T_dev: cla.Array | Mapping[int, cla.Array] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: cla.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: cla.Array | None = None,
    csr_starts_dev: cla.Array | None = None,
    pair_sbox_dev: cla.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute resident device-table hybrid (dense + low-rank SVD) List 1 on CPU or GPU.

    Zeroes ``u_H_dev`` once, runs dense steps directly on resident device
    ``T_cases_T_dev[case_id]`` (using 2D ``__local`` case-GEMM, register-tiled
    GPU, or CPU ``expand_reduction`` schedules with zero H2D transfers), then
    accumulates low-rank SVD steps via ``pde_list1_svd_project`` and
    ``pde_list1_svd_reconstruct`` on resident ``svd_factors.factors_dev``.
    """
    if u_H_dev.size == 0:
        deps = collect_events(
            wait_for,
            src_l2_dev,
            box_disp_mass_dev,
            u_H_dev,
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not stream_plan.steps:
        return evt

    svd_ranks = svd_factors.ranks if svd_factors is not None else {}
    dense_steps = tuple(
        step for step in stream_plan.steps if step.case_id not in svd_ranks
    )
    svd_steps = tuple(
        step for step in stream_plan.steps if step.case_id in svd_ranks
    )

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val = int(src_l2_dev.shape[1])
    n_tgt_val = int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

    if dense_steps:
        assert T_cases_T_dev is not None
        use_tiled_gpu = (
            kind == "gpu"
            and stream_plan.tile_b > 1
            and all(step.tiled_tbox_idx_dev is not None for step in dense_steps)
            and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
        )
        launched_dense = False
        if use_tiled_gpu and _should_use_streamed_gemm(
            n_src_val,
            n_tgt_val,
            val_dt,
            force_gemm=force_gemm,
            gemm_threshold_bytes=gemm_threshold_bytes,
        ):
            gemm_params = _choose_gpu_gemm_list1_params(
                queue,
                n_src_val,
                n_tgt_val,
                val_dt,
                allow_small_gpu=bool(force_gemm),
            )
            if (
                gemm_params is not None
                and stream_plan.tile_b == gemm_params[0] * gemm_params[1]
            ):
                rm, wm, rn, wn, bk = gemm_params
                bn = rn * wn
                n_gh_val = n_tgt_val // bn
                n_gk_val = n_src_val // bk
                n_krem_val = n_src_val % bk
                sched_gemm = pde_stream_case_list1_gemm_schedule(
                    rm, wm, rn, wn, bk, val_dtype=val_dt
                )
                h_main = n_gh_val * bn
                n_hrem = n_tgt_val - h_main
                sched_tail: Schedule | None = None
                tail_tb = 8 if stream_plan.tile_b % 8 == 0 else stream_plan.tile_b
                if n_hrem > 0:
                    tail_wg = _choose_gpu_tiled_list1_wg(queue, n_hrem)
                    sched_tail = pde_stream_case_list1_tiled_schedule(
                        tail_tb, tail_wg, val_dtype=val_dt
                    )
                cur_wait: Sequence[cl.Event] = [evt]
                try:
                    for step in dense_steps:
                        assert step.tiled_tbox_idx_dev is not None
                        assert step.tiled_sbox_idx_dev is not None
                        assert step.tiled_scale_dev is not None
                        t_case_dev = T_cases_T_dev[step.case_id]
                        n_g_s = int(step.tiled_tbox_idx_dev.shape[0])
                        if n_gh_val > 0:
                            evt = sched_gemm.launch(
                                queue,
                                wait_for=cur_wait,
                                checking_once=("tbox_idx", "sbox_idx"),
                                auto_events=True,
                                n_gh=n_gh_val,
                                n_gk=n_gk_val,
                                n_krem=n_krem_val,
                                src_l2=src_l2_dev,
                                T_case=t_case_dev,
                                tbox_idx=step.tiled_tbox_idx_dev.reshape(n_g_s, rm, wm),
                                sbox_idx=step.tiled_sbox_idx_dev.reshape(n_g_s, rm, wm),
                                scale=step.tiled_scale_dev.reshape(n_g_s, rm, wm),
                                u_H=u_H_dev,
                            )
                            cur_wait = [evt]
                        if sched_tail is not None:
                            evt = sched_tail.launch(
                                queue,
                                wait_for=cur_wait,
                                checking_once=("tbox_idx", "sbox_idx"),
                                auto_events=True,
                                n_h=n_hrem,
                                t_h_offset=h_main,
                                u_h_offset=h_main,
                                src_l2=src_l2_dev,
                                T_case=t_case_dev,
                                tbox_idx=step.tiled_tbox_idx_dev.reshape(-1, tail_tb),
                                sbox_idx=step.tiled_sbox_idx_dev.reshape(-1, tail_tb),
                                scale=step.tiled_scale_dev.reshape(-1, tail_tb),
                                u_H=u_H_dev,
                            )
                            cur_wait = [evt]
                    launched_dense = True
                except cl.LogicError as exc:
                    if exc.code in (
                        cl.status_code.INVALID_WORK_GROUP_SIZE,
                        cl.status_code.INVALID_WORK_ITEM_SIZE,
                    ):
                        launched_dense = False
                    else:
                        raise

        if use_tiled_gpu and not launched_dense:
            outer_params = _choose_gpu_outer_product_params(
                queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="stream"
            )
            if outer_params is not None:
                op_tb, op_th, op_wg = outer_params
                op_bn = op_th * op_wg
                n_gh_op = n_tgt_val // op_bn
                h_main_op = n_gh_op * op_bn
                h_rem_op = n_tgt_val - h_main_op
                sched_outer = pde_stream_case_list1_outer_gpu_schedule(
                    op_tb, op_th, op_wg, val_dtype=val_dt
                )
                sched_outer_tail = (
                    pde_stream_case_list1_tiled_schedule(
                        op_tb,
                        _choose_gpu_tiled_list1_wg(queue, h_rem_op),
                        val_dtype=val_dt,
                    )
                    if h_rem_op > 0
                    else None
                )
                cur_wait = [evt]
                try:
                    for step in dense_steps:
                        assert step.tiled_tbox_idx_dev is not None
                        assert step.tiled_sbox_idx_dev is not None
                        assert step.tiled_scale_dev is not None
                        t_case_dev = T_cases_T_dev[step.case_id]
                        tb_v = step.tiled_tbox_idx_dev.reshape(-1, op_tb)
                        sb_v = step.tiled_sbox_idx_dev.reshape(-1, op_tb)
                        sc_v = step.tiled_scale_dev.reshape(-1, op_tb)
                        evt = sched_outer.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "sbox_idx"),
                            auto_events=(sched_outer_tail is None),
                            n_gh=n_gh_op,
                            src_l2=src_l2_dev,
                            T_case=t_case_dev,
                            tbox_idx=tb_v,
                            sbox_idx=sb_v,
                            scale=sc_v,
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                        if sched_outer_tail is not None:
                            evt = sched_outer_tail.launch(
                                queue,
                                wait_for=cur_wait,
                                checking_once=("tbox_idx", "sbox_idx"),
                                auto_events=True,
                                n_h=h_rem_op,
                                t_h_offset=h_main_op,
                                u_h_offset=h_main_op,
                                src_l2=src_l2_dev,
                                T_case=t_case_dev,
                                tbox_idx=tb_v,
                                sbox_idx=sb_v,
                                scale=sc_v,
                                u_H=u_H_dev,
                            )
                            cur_wait = [evt]
                    launched_dense = True
                except cl.LogicError as exc:
                    if exc.code in (
                        cl.status_code.INVALID_WORK_GROUP_SIZE,
                        cl.status_code.INVALID_WORK_ITEM_SIZE,
                    ):
                        launched_dense = False
                    else:
                        raise

        if use_tiled_gpu and not launched_dense:
            tiled_tb = _choose_svd_tile_b(
                queue, "gpu", stream_plan.tile_b, val_dt, use_tiled=True
            )
            tiled_wg = _choose_gpu_tiled_list1_wg(queue, n_tgt_val)
            sched_tiled = pde_stream_case_list1_tiled_schedule(
                tiled_tb, tiled_wg, val_dtype=val_dt
            )
            cur_wait = [evt]
            try:
                for step in dense_steps:
                    assert step.tiled_tbox_idx_dev is not None
                    assert step.tiled_sbox_idx_dev is not None
                    assert step.tiled_scale_dev is not None
                    evt = sched_tiled.launch(
                        queue,
                        wait_for=cur_wait,
                        checking_once=("tbox_idx", "sbox_idx"),
                        auto_events=True,
                        n_h=n_tgt_val,
                        t_h_offset=0,
                        u_h_offset=0,
                        src_l2=src_l2_dev,
                        T_case=T_cases_T_dev[step.case_id],
                        tbox_idx=step.tiled_tbox_idx_dev.reshape(-1, tiled_tb),
                        sbox_idx=step.tiled_sbox_idx_dev.reshape(-1, tiled_tb),
                        scale=step.tiled_scale_dev.reshape(-1, tiled_tb),
                        u_H=u_H_dev,
                    )
                    cur_wait = [evt]
                launched_dense = True
            except cl.LogicError as exc:
                if exc.code in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    launched_dense = False
                else:
                    raise

        if not launched_dense:
            u_h_flat = u_H_dev[: stream_plan.n_tboxes]
            if kind == "cpu":
                sched_flat = specialize_schedule(
                    pde_stream_case_list1_schedule("cpu"), ("T_val", val_dt)
                )
            else:
                max_b = max(step.n_pairs for step in dense_steps)
                in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, max_b)
                sched_flat = specialize_schedule(
                    pde_stream_case_list1_schedule("gpu", in_wg, out_wg),
                    ("T_val", val_dt),
                )
            cur_wait = [evt]
            for step in dense_steps:
                evt = sched_flat.launch(
                    queue,
                    wait_for=cur_wait,
                    checking_once=("tbox_idx", "sbox_idx"),
                    auto_events=True,
                    src_l2=src_l2_dev,
                    T_case=T_cases_T_dev[step.case_id],
                    tbox_idx=step.tbox_idx_dev,
                    sbox_idx=step.sbox_idx_dev,
                    scale=step.scale_dev,
                    u_H=u_h_flat,
                )
                cur_wait = [evt]

    if svd_steps:
        assert svd_factors is not None
        evt = run_svd_list1_steps(
            queue,
            src_l2_dev,
            svd_factors,
            stream_plan,
            svd_steps,
            u_H_dev,
            transform=transform,
            allocator=allocator,
            wait_for=[evt],
        )

    u_H_dev.add_event(evt)

    if box_disp_mass_dev is not None and n_pairs > 0:
        assert csr_starts_dev is not None and pair_sbox_dev is not None
        pair_sbox = Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev)
        disp_sched = specialize_schedule(
            select_1d_schedule(
                pde_compressed_list1_add_disp_schedule, queue, transform
            ),
            ("T_val", val_dt),
        )
        evt = disp_sched.launch(
            queue,
            wait_for=[evt],
            checking_once=("pair_sbox",),
            auto_events=True,
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[: stream_plan.n_tboxes, 0],
        )
        u_H_dev.add_event(evt)

    return evt


def pad_2d_host_for_gemm(
    arr: np.ndarray, m_mult: int, n_mult: int, dtype: np.dtype[Any]
) -> np.ndarray:
    """Zero-pad a 2D host matrix to ``(ceil(M/m_mult)*m_mult, ceil(N/n_mult)*n_mult)``."""
    m, n = int(arr.shape[0]), int(arr.shape[1])
    mp = ((m + m_mult - 1) // m_mult) * m_mult
    np_ = ((n + n_mult - 1) // n_mult) * n_mult
    if mp == m and np_ == n and np.dtype(arr.dtype) == np.dtype(dtype):
        return np.ascontiguousarray(arr)
    out = np.zeros((mp, np_), dtype=dtype)
    out[:m, :n] = arr
    return out


def run_dense_gemm_gpu(
    queue: cl.CommandQueue,
    a_pad_dev: cla.Array,
    b_pad_dev: cla.Array,
    c_pad_dev: cla.Array,
    gemm_params: tuple[int, int, int, int, int],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_dense_gemm_gpu`` on padded device buffers ``c_pad = a_pad @ b_pad``."""
    rm, wm, rn, wn, bk = gemm_params
    bm = rm * wm
    bn = rn * wn
    m_pad, k_pad = int(a_pad_dev.shape[0]), int(a_pad_dev.shape[1])
    n_pad = int(b_pad_dev.shape[1])
    if (
        m_pad % bm != 0
        or k_pad % bk != 0
        or n_pad % bn != 0
        or int(b_pad_dev.shape[0]) != k_pad
        or c_pad_dev.shape != (m_pad, n_pad)
    ):
        raise ValueError(
            "run_dense_gemm_gpu requires dimensions aligned to (bm, bk, bn)"
        )
    sched = pde_dense_gemm_gpu_schedule(
        rm, wm, rn, wn, bk, val_dtype=np.dtype(c_pad_dev.dtype)
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        n_gm=m_pad // bm,
        n_gn=n_pad // bn,
        n_gk=k_pad // bk,
        a=a_pad_dev,
        b=b_pad_dev,
        c=c_pad_dev,
    )
    c_pad_dev.add_event(evt)
    return evt


def run_compressed_list1_csr(
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    T_cases_T_dev: cla.Array,
    csr_starts_dev: cla.Array,
    pair_sbox_dev: cla.Array,
    pair_case_idx_dev: cla.Array,
    pair_scale_dev: cla.Array,
    u_H_dev: cla.Array,
    *,
    n_pairs: int,
    box_disp_mass_dev: cla.Array | None = None,
    gpu_plan: PDEList1GPUPlan | None = None,
    cpu_plan: PDEList1CPUPlan | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch compressed List 1 (and optional displacement add) on *queue*.

    On CPU, uses the 4-box register-tiled ``pde_compressed_list1_cpu_tiled``
    schedule when *cpu_plan* is supplied (falling back to the unified
    ``expand_reduction`` CSR schedule otherwise).  On GPU, uses cooperative
    ``__local`` staging for compact stencils and flat CSR otherwise.
    """
    if u_H_dev.size == 0:
        deps = collect_events(
            wait_for,
            src_l2_dev,
            T_cases_T_dev,
            csr_starts_dev,
            pair_sbox_dev,
            pair_case_idx_dev,
            pair_scale_dev,
            box_disp_mass_dev,
            u_H_dev,
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    sbox_vals = pair_sbox_dev[:n_pairs]
    cid_vals = pair_case_idx_dev[:n_pairs]
    scale_vals = pair_scale_dev[:n_pairs]
    kind, wg = resolve_transform_kind(queue, transform)
    pair_sbox = Rows(sbox_vals, offsets=csr_starts_dev)

    if kind == "cpu":
        if cpu_plan is not None and cpu_plan.buckets and (
            not cpu_plan.has_empty_boxes or u_H_dev.flags.c_contiguous
        ):
            cur_wait: Sequence[cl.Event] | None = wait_for
            evt = None
            if cpu_plan.has_empty_boxes:
                evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                cur_wait = [evt]
            sched = pde_compressed_list1_cpu_tiled_schedule(cpu_plan.tile_b)
            for bucket in cpu_plan.buckets:
                evt = sched.launch(
                    queue,
                    wait_for=cur_wait,
                    checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                    auto_events=True,
                    src_l2=src_l2_dev,
                    T_cases_T=T_cases_T_dev,
                    tbox_idx=bucket.tbox_idx_dev,
                    pair_sbox=bucket.pair_sbox_dev,
                    pair_case_idx=bucket.pair_case_idx_dev,
                    pair_scale=bucket.pair_scale_dev,
                    u_H=u_H_dev,
                )
                cur_wait = [evt]
            if cpu_plan.rem_tbox_idx_dev is not None:
                assert cpu_plan.rem_csr_starts_dev is not None
                assert cpu_plan.rem_pair_sbox_dev is not None
                assert cpu_plan.rem_pair_case_idx_dev is not None
                assert cpu_plan.rem_pair_scale_dev is not None
                n_rem = int(cpu_plan.rem_tbox_idx_dev.size)
                u_rem = cla.empty(
                    queue, (n_rem, int(u_H_dev.shape[1])), dtype=u_H_dev.dtype
                )
                evt = pde_compressed_list1_csr_schedule("cpu").launch(
                    queue,
                    wait_for=cur_wait,
                    checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
                    auto_events=True,
                    src_l2=src_l2_dev,
                    T_cases_T=T_cases_T_dev,
                    pair_sbox=Rows(
                        cpu_plan.rem_pair_sbox_dev,
                        offsets=cpu_plan.rem_csr_starts_dev,
                    ),
                    pair_case_idx=Rows(
                        cpu_plan.rem_pair_case_idx_dev,
                        offsets=cpu_plan.rem_csr_starts_dev,
                    ),
                    pair_scale=Rows(
                        cpu_plan.rem_pair_scale_dev,
                        offsets=cpu_plan.rem_csr_starts_dev,
                    ),
                    u_H=u_rem,
                )
                _, evt = scatter_boxes(
                    queue,
                    u_rem,
                    cpu_plan.rem_tbox_idx_dev,
                    u_H_dev,
                    accumulate=False,
                    transform="cpu",
                    wait_for=[evt],
                )
            assert evt is not None
        else:
            evt = pde_compressed_list1_csr_schedule("cpu").launch(
                queue,
                wait_for=wait_for,
                checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
                auto_events=True,
                src_l2=src_l2_dev,
                T_cases_T=T_cases_T_dev,
                pair_sbox=pair_sbox,
                pair_case_idx=Rows(cid_vals, offsets=csr_starts_dev),
                pair_scale=Rows(scale_vals, offsets=csr_starts_dev),
                u_H=u_H_dev,
            )
    else:
        local_params = _choose_local_list1_params(
            queue,
            int(src_l2_dev.shape[1]),
            int(u_H_dev.shape[1]),
            int(u_H_dev.dtype.itemsize),
        )
        used_local = False
        evt = None
        if local_params is not None:
            src_cap, tgt_cap, local_wg = local_params
            plan = (
                gpu_plan
                if gpu_plan is not None
                else _build_gpu_plan_from_dev(
                    queue,
                    csr_starts_dev,
                    sbox_vals,
                    cid_vals,
                    scale_vals,
                    n_pairs,
                    wait_for=wait_for,
                )
            )
            needs_zero = plan.has_empty_boxes or not plan.buckets
            if not needs_zero or u_H_dev.flags.c_contiguous:
                try:
                    cur_wait = wait_for
                    if needs_zero:
                        evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                        cur_wait = [evt]
                    sched = specialize_schedule(
                        pde_compressed_list1_local_gpu_schedule(
                            src_cap, tgt_cap, local_wg
                        ),
                        ("T_val", np.dtype(u_H_dev.dtype)),
                    )
                    for bucket in plan.buckets:
                        evt = sched.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=True,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bucket.tbox_idx_dev,
                            pair_sbox=bucket.pair_sbox_dev,
                            pair_case_idx=bucket.pair_case_idx_dev,
                            pair_scale=bucket.pair_scale_dev,
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                    if evt is None:
                        deps = collect_events(cur_wait, u_H_dev)
                        evt = cl.enqueue_marker(queue, wait_for=deps or None)
                        u_H_dev.add_event(evt)
                    used_local = True
                except cl.LogicError as exc:
                    if exc.code in (
                        cl.status_code.INVALID_WORK_GROUP_SIZE,
                        cl.status_code.INVALID_WORK_ITEM_SIZE,
                    ):
                        used_local = False
                    else:
                        raise
        if (
            not used_local
            and cpu_plan is not None
            and cpu_plan.buckets
            and (not cpu_plan.has_empty_boxes or u_H_dev.flags.c_contiguous)
        ):
            n_tgt_res = int(u_H_dev.shape[1])
            val_dt_res = np.dtype(u_H_dev.dtype)
            tiled_wg = _choose_gpu_tiled_list1_wg(queue, n_tgt_res)
            outer_res_params = _choose_gpu_outer_product_params(
                queue, cpu_plan.tile_b, n_tgt_res, val_dt_res, mode="resident"
            )
            try:
                cur_wait = wait_for
                if cpu_plan.has_empty_boxes:
                    evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                    cur_wait = [evt]
                if outer_res_params is not None:
                    sub_b, op_th, op_wg = outer_res_params
                    n_sb_val = cpu_plan.tile_b // sub_b
                    op_bn = op_th * op_wg
                    n_gh_op = n_tgt_res // op_bn
                    h_main_op = n_gh_op * op_bn
                    h_rem_op = n_tgt_res - h_main_op
                    sched_outer = pde_compressed_list1_gpu_outer_schedule(
                        sub_b, op_th, op_wg, val_dtype=val_dt_res
                    )
                    sched_tail = (
                        pde_compressed_list1_gpu_tiled_tail_schedule(
                            cpu_plan.tile_b,
                            _choose_gpu_tiled_list1_wg(queue, h_rem_op),
                            val_dtype=val_dt_res,
                        )
                        if h_rem_op > 0
                        else None
                    )
                    for bucket in cpu_plan.buckets:
                        n_g_b = int(bucket.tbox_idx_dev.shape[0])
                        n_p_b = int(bucket.pair_sbox_dev.shape[1])
                        evt = sched_outer.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=(sched_tail is None),
                            n_gh=n_gh_op,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bucket.tbox_idx_dev.reshape(
                                n_g_b, n_sb_val, sub_b
                            ),
                            pair_sbox=bucket.pair_sbox_dev.reshape(
                                n_g_b, n_p_b, n_sb_val, sub_b
                            ),
                            pair_case_idx=bucket.pair_case_idx_dev,
                            pair_scale=bucket.pair_scale_dev.reshape(
                                n_g_b, n_p_b, n_sb_val, sub_b
                            ),
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                        if sched_tail is not None:
                            evt = sched_tail.launch(
                                queue,
                                wait_for=cur_wait,
                                checking_once=(
                                    "tbox_idx",
                                    "pair_sbox",
                                    "pair_case_idx",
                                ),
                                auto_events=True,
                                n_h=h_rem_op,
                                h_offset=h_main_op,
                                src_l2=src_l2_dev,
                                T_cases_T=T_cases_T_dev,
                                tbox_idx=bucket.tbox_idx_dev,
                                pair_sbox=bucket.pair_sbox_dev,
                                pair_case_idx=bucket.pair_case_idx_dev,
                                pair_scale=bucket.pair_scale_dev,
                                u_H=u_H_dev,
                            )
                            cur_wait = [evt]
                else:
                    sched = pde_compressed_list1_gpu_tiled_schedule(
                        cpu_plan.tile_b,
                        tiled_wg,
                        val_dtype=val_dt_res,
                    )
                    for bucket in cpu_plan.buckets:
                        evt = sched.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=True,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bucket.tbox_idx_dev,
                            pair_sbox=bucket.pair_sbox_dev,
                            pair_case_idx=bucket.pair_case_idx_dev,
                            pair_scale=bucket.pair_scale_dev,
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                if cpu_plan.rem_tbox_idx_dev is not None:
                    assert cpu_plan.rem_csr_starts_dev is not None
                    assert cpu_plan.rem_pair_sbox_dev is not None
                    assert cpu_plan.rem_pair_case_idx_dev is not None
                    assert cpu_plan.rem_pair_scale_dev is not None
                    n_rem = int(cpu_plan.rem_tbox_idx_dev.size)
                    u_rem = cla.empty(
                        queue, (n_rem, int(u_H_dev.shape[1])), dtype=u_H_dev.dtype
                    )
                    rem_in_wg, rem_out_wg = choose_gpu_2d_wg(
                        queue, wg, int(u_H_dev.shape[1]), n_rem
                    )
                    evt = pde_compressed_list1_csr_schedule(
                        "gpu", rem_in_wg, rem_out_wg
                    ).launch(
                        queue,
                        wait_for=cur_wait,
                        checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
                        auto_events=True,
                        src_l2=src_l2_dev,
                        T_cases_T=T_cases_T_dev,
                        pair_sbox=Rows(
                            cpu_plan.rem_pair_sbox_dev,
                            offsets=cpu_plan.rem_csr_starts_dev,
                        ),
                        pair_case_idx=Rows(
                            cpu_plan.rem_pair_case_idx_dev,
                            offsets=cpu_plan.rem_csr_starts_dev,
                        ),
                        pair_scale=Rows(
                            cpu_plan.rem_pair_scale_dev,
                            offsets=cpu_plan.rem_csr_starts_dev,
                        ),
                        u_H=u_rem,
                    )
                    _, evt = scatter_boxes(
                        queue,
                        u_rem,
                        cpu_plan.rem_tbox_idx_dev,
                        u_H_dev,
                        accumulate=False,
                        transform="gpu",
                        wait_for=[evt],
                    )
                assert evt is not None
                used_local = True
            except cl.LogicError as exc:
                if exc.code in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    used_local = False
                else:
                    raise
        if not used_local:
            in_wg, out_wg = choose_gpu_2d_wg(
                queue, wg, int(u_H_dev.shape[1]), int(u_H_dev.shape[0])
            )
            evt = pde_compressed_list1_csr_schedule("gpu", in_wg, out_wg).launch(
                queue,
                wait_for=wait_for,
                checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
                auto_events=True,
                src_l2=src_l2_dev,
                T_cases_T=T_cases_T_dev,
                pair_sbox=pair_sbox,
                pair_case_idx=Rows(cid_vals, offsets=csr_starts_dev),
                pair_scale=Rows(scale_vals, offsets=csr_starts_dev),
                u_H=u_H_dev,
            )

    if box_disp_mass_dev is not None and n_pairs > 0:
        disp_sched = specialize_schedule(
            select_1d_schedule(
                pde_compressed_list1_add_disp_schedule, queue, transform
            ),
            ("T_val", np.dtype(u_H_dev.dtype)),
        )
        evt = disp_sched.launch(
            queue,
            wait_for=[evt],
            checking_once=("pair_sbox",),
            auto_events=True,
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[:, 0],
        )
        u_H_dev.add_event(evt)

    return evt


@kernel
def pde_unpack_fp16_col_scaled(
    in_bits: Arr[Fin[n_src], Fin[n_tgt], np.uint16],
    col_scales: Arr[Fin[n_tgt], np.float32],
    out: Arr[Fin[n_src], Fin[n_tgt], np.float32],
):
    """Unpack per-column rescaled IEEE-754 binary16 matrix ``(n_src, n_tgt)``.

    Each harmonic column ``h`` carries its own ``float32`` scale so high-degree
    equilibrated harmonic columns (whose magnitudes can span ``10^8``) retain
    full binary16 relative accuracy without underflowing low-degree modes.
    """
    for m in out.dom:
        for h in out.dom[m]:
            s = col_scales[h]
            bits = in_bits[m, h]
            sign = rshift(bits, np.uint16(15))
            exp_u = let(bit_and(rshift(bits, np.uint16(10)), np.uint16(31)))
            mant_u = bit_and(bits, np.uint16(1023))
            mag = where(
                exp_u > np.uint16(0),
                (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
                * exp2(exp_u - np.float32(15.0)),
                mant_u * np.float32(1.0 / 16777216.0),
            )
            signed_s = where(sign != np.uint16(0), np.float32(0.0) - s, s)
            out[m, h] = mag * signed_s


@lru_cache(maxsize=32)
def pde_unpack_fp16_col_scaled_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_unpack_fp16_col_scaled``."""
    k = pde_unpack_fp16_col_scaled
    return parallel_2d(
        k, k.m, k.h, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


def run_fp16_case_list1(
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    fp16_bits_cases: Mapping[int, cla.Array | np.ndarray],
    fp16_scales_cases: Mapping[int, cla.Array | np.ndarray],
    stream_plan: PDEList1StreamPlan,
    u_H_dev: cla.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: cla.Array | None = None,
    csr_starts_dev: cla.Array | None = None,
    pair_sbox_dev: cla.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute List 1 from per-row rescaled IEEE-754 binary16 ``uint16`` case tables.

    Unpacks each active dense case matrix ``(n_src, n_tgt)`` from compact 2-byte
    ``uint16`` binary16 storage + per-row ``float32`` scales into a single
    reusable ``float32`` scratch matrix on device, then accumulates into
    ``u_H_dev`` via zero-barrier ``pde_stream_case_list1_tiled`` (GPU) or
    ``pde_stream_case_list1`` (CPU).
    """
    if u_H_dev.size == 0:
        deps = collect_events(wait_for, src_l2_dev, box_disp_mass_dev, u_H_dev)
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not stream_plan.steps:
        return evt

    svd_ranks = svd_factors.ranks if svd_factors is not None else {}
    dense_steps = tuple(
        step for step in stream_plan.steps if step.case_id not in svd_ranks
    )
    svd_steps = tuple(
        step for step in stream_plan.steps if step.case_id in svd_ranks
    )

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val = int(src_l2_dev.shape[1])
    n_tgt_val = int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

    if dense_steps:
        t_case_f32 = cla.empty(
            queue, (n_src_val, n_tgt_val), dtype=np.float32, allocator=allocator
        )
        use_tiled_gpu = (
            kind == "gpu"
            and stream_plan.tile_b > 1
            and all(step.tiled_tbox_idx_dev is not None for step in dense_steps)
            and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
        )
        tiled_tb = (
            _choose_svd_tile_b(
                queue, "gpu", stream_plan.tile_b, val_dt, use_tiled=True
            )
            if use_tiled_gpu
            else 1
        )
        tiled_wg = (
            _choose_gpu_tiled_list1_wg(queue, n_tgt_val) if use_tiled_gpu else 1
        )
        sched_tiled = (
            pde_stream_case_list1_tiled_schedule(
                tiled_tb, tiled_wg, val_dtype=val_dt
            )
            if use_tiled_gpu
            else None
        )
        sched_flat = (
            specialize_schedule(
                pde_stream_case_list1_schedule(
                    kind,
                    choose_gpu_2d_wg(queue, wg, n_tgt_val, 1)[0]
                    if kind == "gpu"
                    else 1,
                ),
                ("T_val", val_dt),
            )
            if not use_tiled_gpu
            else None
        )
        unpack_sched = select_2d_schedule(
            pde_unpack_fp16_col_scaled_schedule,
            queue,
            transform,
            n_tgt_val,
            n_src_val,
        )
        last_cid: int | None = None
        for step in dense_steps:
            cid = step.case_id
            if cid != last_cid:
                bits_src = fp16_bits_cases[cid]
                sc_src = fp16_scales_cases[cid]
                bits_dev = (
                    bits_src
                    if isinstance(bits_src, cla.Array)
                    else cla.to_device(queue, np.ascontiguousarray(bits_src))
                )
                sc_dev = (
                    sc_src
                    if isinstance(sc_src, cla.Array)
                    else cla.to_device(queue, np.ascontiguousarray(sc_src))
                )
                evt = unpack_sched.launch(
                    queue,
                    wait_for=[evt],
                    auto_events=True,
                    in_bits=bits_dev,
                    col_scales=sc_dev,
                    out=t_case_f32,
                )
                last_cid = cid
            if use_tiled_gpu and sched_tiled is not None:
                assert step.tiled_tbox_idx_dev is not None
                assert step.tiled_sbox_idx_dev is not None
                assert step.tiled_scale_dev is not None
                evt = sched_tiled.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("tbox_idx", "sbox_idx"),
                    auto_events=True,
                    n_h=n_tgt_val,
                    t_h_offset=0,
                    u_h_offset=0,
                    src_l2=src_l2_dev,
                    T_case=t_case_f32,
                    tbox_idx=step.tiled_tbox_idx_dev.reshape(-1, tiled_tb),
                    sbox_idx=step.tiled_sbox_idx_dev.reshape(-1, tiled_tb),
                    scale=step.tiled_scale_dev.reshape(-1, tiled_tb),
                    u_H=u_H_dev,
                )
            else:
                assert sched_flat is not None
                evt = sched_flat.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("tbox_idx", "sbox_idx"),
                    auto_events=True,
                    src_l2=src_l2_dev,
                    T_case=t_case_f32,
                    tbox_idx=step.tbox_idx_dev,
                    sbox_idx=step.sbox_idx_dev,
                    scale=step.scale_dev,
                    u_H=u_H_dev,
                )
        del t_case_f32

    if svd_steps:
        assert svd_factors is not None
        evt = run_svd_list1_steps(
            queue,
            src_l2_dev,
            svd_steps,
            svd_factors,
            u_H_dev,
            tile_b=stream_plan.tile_b,
            pad_rows=stream_plan.pad_rows,
            n_tboxes=stream_plan.n_tboxes,
            transform=transform,
            allocator=allocator,
            wait_for=[evt],
        )

    if box_disp_mass_dev is not None and n_pairs > 0:
        assert csr_starts_dev is not None
        assert pair_sbox_dev is not None
        pair_sbox = Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev)
        disp_sched = specialize_schedule(
            select_1d_schedule(
                pde_compressed_list1_add_disp_schedule, queue, transform
            ),
            ("T_val", val_dt),
        )
        evt = disp_sched.launch(
            queue,
            wait_for=[evt],
            checking_once=("pair_sbox",),
            auto_events=True,
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[: stream_plan.n_tboxes, 0],
        )
    u_H_dev.add_event(evt)
    return evt


def run_direct_add_l2p(
    queue: cl.CommandQueue,
    local_exps_dev: cla.Array,
    tgt_pos_dev: cla.Array,
    loc_idx_dev: cla.Array,
    h_scale_dev: cla.Array,
    u_H_dev: cla.Array,
    *,
    n_copy: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p`` on *queue* using zero-copy strided views."""
    sched = specialize_schedule(
        select_2d_schedule(
            pde_direct_add_l2p_schedule,
            queue,
            transform,
            int(n_copy),
            int(tgt_pos_dev.size),
        ),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(h_scale_dev.dtype)),
        ("T_out", np.dtype(u_H_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("tgt_pos", "loc_idx"),
        auto_events=True,
        local_exps=local_exps_dev[:, :n_copy],
        tgt_pos=tgt_pos_dev,
        loc_idx=loc_idx_dev,
        h_scale=h_scale_dev,
        u_H=u_H_dev[:, :n_copy],
    )
    u_H_dev.add_event(evt)
    return evt


def run_gather_scale_slice(
    queue: cl.CommandQueue,
    local_exps_dev: cla.Array,
    loc_idx_dev: cla.Array,
    slice_scale_dev: cla.Array,
    slice_out_dev: cla.Array,
    *,
    slice_offset: int,
    n_slice: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice`` on *queue* using a zero-copy strided view."""
    sched = specialize_schedule(
        select_2d_schedule(
            pde_gather_scale_slice_schedule,
            queue,
            transform,
            int(n_slice),
            int(loc_idx_dev.size),
        ),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(slice_scale_dev.dtype)),
        ("T_out", np.dtype(slice_out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("loc_idx",),
        auto_events=True,
        local_exps=local_exps_dev[:, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev,
        slice_scale=slice_scale_dev,
        slice_out=slice_out_dev,
    )


# }}}


__all__ = [
    "PDEList1CPUPlan",
    "PDEList1CPUTileBucket",
    "PDEList1GPUBucket",
    "PDEList1GPUPlan",
    "PDEList1SVDFactors",
    "PDEList1StreamPlan",
    "PDEList1StreamStep",
    "build_pde_list1_cpu_plan",
    "build_pde_list1_gpu_plan",
    "build_pde_list1_stream_plan",
    "pad_2d_host_for_gemm",
    "pde_box_disp_mass",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_cpu_tiled",
    "pde_compressed_list1_cpu_tiled_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_gpu_outer",
    "pde_compressed_list1_gpu_outer_schedule",
    "pde_compressed_list1_gpu_tiled",
    "pde_compressed_list1_gpu_tiled_schedule",
    "pde_compressed_list1_gpu_tiled_tail",
    "pde_compressed_list1_gpu_tiled_tail_schedule",
    "pde_compressed_list1_local_gpu",
    "pde_compressed_list1_local_gpu_schedule",
    "pde_dense_gemm_gpu",
    "pde_dense_gemm_gpu_schedule",
    "pde_direct_add_l2p",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_box_scale",
    "pde_extract_modes_box_scale_schedule",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_schedule",
    "pde_list1_svd_project",
    "pde_list1_svd_project_outer_gpu",
    "pde_list1_svd_project_outer_gpu_schedule",
    "pde_list1_svd_project_schedule",
    "pde_list1_svd_project_tail_gpu",
    "pde_list1_svd_project_tail_gpu_schedule",
    "pde_list1_svd_reconstruct",
    "pde_list1_svd_reconstruct_outer_gpu",
    "pde_list1_svd_reconstruct_outer_gpu_schedule",
    "pde_list1_svd_reconstruct_schedule",
    "pde_list1_svd_reconstruct_tail_gpu",
    "pde_list1_svd_reconstruct_tail_gpu_schedule",
    "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_schedule",
    "pde_parity_block_gemm_box_scale_gpu",
    "pde_parity_block_gemm_box_scale_gpu_schedule",
    "pde_parity_block_gemm_gpu",
    "pde_parity_block_gemm_gpu_schedule",
    "pde_parity_matvec",
    "pde_parity_matvec_box_scale",
    "pde_parity_matvec_box_scale_schedule",
    "pde_parity_matvec_out_scale",
    "pde_parity_matvec_out_scale_schedule",
    "pde_parity_matvec_schedule",
    "pde_stream_case_list1",
    "pde_stream_case_list1_gemm",
    "pde_stream_case_list1_gemm_schedule",
    "pde_stream_case_list1_outer_gpu",
    "pde_stream_case_list1_outer_gpu_schedule",
    "pde_stream_case_list1_schedule",
    "pde_stream_case_list1_tiled",
    "pde_stream_case_list1_tiled_schedule",
    "pde_unpack_fp16_col_scaled",
    "pde_unpack_fp16_col_scaled_schedule",
    "pde_verify_canonical_weights",
    "pde_verify_canonical_weights_schedule",
    "pde_zero_2d",
    "pde_zero_2d_schedule",
    "run_box_disp_mass",
    "run_compressed_list1_csr",
    "run_dense_gemm_gpu",
    "run_direct_add_l2p",
    "run_extract_modes",
    "run_fp16_case_list1",
    "run_gather_scale_slice",
    "run_octant_butterfly_scatter",
    "run_parity_matvec",
    "run_resident_case_list1_gpu",
    "run_resident_hybrid_list1",
    "run_streamed_list1",
    "run_svd_list1_steps",
    "run_verify_canonical_weights",
]
