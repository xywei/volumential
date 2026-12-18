# SPDX-License-Identifier: MIT
"""Polymorphic ``loopty 0.11`` kernels and portable OpenCL schedules for PDE-conforming FMM.

All leaf-stage operators are concise, top-level polymorphic ``@kernel`` definitions
with statically checked CPU and GPU OpenCL schedules:

- ``pde_extract_modes``: gather selected Chebyshev modes from ``q^d`` tensors.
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
- ``pde_compressed_list1_gpu_tiled``: register-tiled shared-stencil GPU List 1
  kernel for large 3D harmonic bases (unbounded ``n_src`` and ``n_tgt``) with
  unit-stride coalesced ``T_cases_T[case, m, h]`` loads and zero ``__local``
  or barrier overhead.
- ``pde_compressed_list1_gpu_gemm`` and ``pde_pad_src_modes``: 2D register +
  ``__local`` K-tiled GEMM GPU List 1 kernel for discrete GPUs with large 3D
  harmonic bases, delivering 32x--64x reuse of ``T_cases_T`` and 16x--32x reuse
  of ``src_l2`` with 100% coalesced global memory accesses and 2 barriers/tile.
- ``pde_compressed_list1_add_disp``: rank-1 2D Laplace displacement sum.
- ``pde_direct_add_l2p`` and ``pde_gather_scale_slice``: zero-copy strided
  local-expansion prefix accumulation and tail gathering.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    reduce_sum,
    scratch,
)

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
) = dims(
    "n_boxes n_q n_modes n_src n_x_boxes n_in n_out n_out_boxes "
    "n_par n_oct n_pts n_active_boxes n_cases n_tgt n_tboxes n_b "
    "max_pairs n_loc_boxes n_copy n_lev_boxes n_slice n_g n_p tile_b k_max "
    "n_h_tiles n_m_tiles reg_b wg_y reg_h wg_x tile_m n_src_pad n_tgt_pad"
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
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],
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
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],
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
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],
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
    out: Arr[Fin[n_out_boxes], Fin[n_par], Fin[n_oct], T_val],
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
    out: Arr[Fin[n_out_boxes], Fin[n_par], Fin[n_oct], T_val],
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
    pot: Arr[Fin[n_pts], T_val],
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
def pde_pad_src_modes(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    src_l2_pad: Arr[Fin[n_active_boxes], Fin[n_src_pad], T_val],
):
    """Zero-pad trailing source-mode columns when ``n_src`` is not a multiple of ``tile_m``."""
    for b in src_l2_pad.dom:
        for m in src_l2_pad.dom[b]:
            if m < n_src:
                src_l2_pad[b, m] = src_l2[b, m]
            else:
                src_l2_pad[b, m] = 0.0


@kernel
def pde_unpad_tgt_modes(
    u_H_pad: Arr[Fin[n_tboxes], Fin[n_tgt_pad], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Strip trailing padded target-mode columns when ``n_tgt`` is not a multiple of ``tile_h``."""
    for b in u_H.dom:
        for h in u_H.dom[b]:
            if h < n_tgt_pad:
                u_H[b, h] = u_H_pad[b, h]


@kernel
def pde_compressed_list1_gpu_gemm(
    n_h_tiles: Nat,
    n_m_tiles: Nat,
    src_l2_pad: Arr[Fin[n_active_boxes], Fin[n_m_tiles], Fin[tile_m], T_val],
    T_cases_T_pad: Arr[
        Fin[n_cases],
        Fin[n_m_tiles],
        Fin[tile_m],
        Fin[n_h_tiles],
        Fin[reg_h],
        Fin[wg_x],
        T_val,
    ],
    tbox_idx: Arr[Fin[n_g], Fin[reg_b], Fin[wg_y], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[reg_b], Fin[wg_y], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[reg_b], Fin[wg_y], T_val],
    a_loc: Scratch[
        Fin[n_g],
        Fin[n_h_tiles],
        Fin[n_p],
        Fin[n_m_tiles],
        Fin[reg_b],
        Fin[wg_y],
        Fin[tile_m],
        T_val,
    ],
    b_loc: Scratch[
        Fin[n_g],
        Fin[n_h_tiles],
        Fin[n_p],
        Fin[n_m_tiles],
        Fin[tile_m],
        Fin[reg_h],
        Fin[wg_x],
        T_val,
    ],
    u_H_pad: Arr[Fin[n_tboxes], Fin[n_h_tiles], Fin[reg_h], Fin[wg_x], T_val],
    *,
    reg_b: Const[int] = 4,
    wg_y: Const[int] = 16,
    reg_h: Const[int] = 2,
    wg_x: Const[int] = 16,
    tile_m: Const[int] = 16,
):
    """2D register-blocked + ``__local`` K-tiled GEMM GPU List 1 kernel."""
    for g in tbox_idx.dom:
        for ht in Fin[n_h_tiles]:
            y_loc = scratch((reg_b, wg_y, reg_h, wg_x), dtype=T_val)
            for ty0 in y_loc.dom[0]:
                for tx0 in y_loc.dom[0, 0, 0]:
                    for rb0 in y_loc.dom:
                        for rh0 in y_loc.dom[rb0, ty0]:
                            y_loc[rb0, ty0, rh0, tx0] = 0.0
            for p in pair_case_idx.dom:
                for mt in Fin[n_m_tiles]:
                    for ty_a in y_loc.dom[0]:
                        for tx_a in a_loc.dom[g, ht, p, mt, 0, 0]:
                            for rb_a in y_loc.dom:
                                a_loc[g, ht, p, mt, rb_a, ty_a, tx_a] = (
                                    pair_scale[g, p, rb_a, ty_a]
                                    * src_l2_pad[pair_sbox[g, p, rb_a, ty_a], mt, tx_a]
                                )
                    for ty_b in b_loc.dom[g, ht, p, mt]:
                        for tx_b in y_loc.dom[0, 0, 0]:
                            for rh_b in y_loc.dom[0, 0]:
                                b_loc[g, ht, p, mt, ty_b, rh_b, tx_b] = T_cases_T_pad[
                                    pair_case_idx[p], mt, ty_b, ht, rh_b, tx_b
                                ]
                    for ty_c in y_loc.dom[0]:
                        for tx_c in y_loc.dom[0, 0, 0]:
                            c_reg = scratch((reg_b, reg_h), dtype=T_val)
                            for rb1 in c_reg.dom:
                                for rh1 in c_reg.dom[rb1]:
                                    c_reg[rb1, rh1] = 0.0
                            for k in b_loc.dom[g, ht, p, mt]:
                                for rh in c_reg.dom[0]:
                                    b_val = b_loc[g, ht, p, mt, k, rh, tx_c]
                                    for rb in c_reg.dom:
                                        c_reg[rb, rh] += (
                                            a_loc[g, ht, p, mt, rb, ty_c, k] * b_val
                                        )
                            for rb2 in c_reg.dom:
                                for rh2 in c_reg.dom[rb2]:
                                    y_loc[rb2, ty_c, rh2, tx_c] += c_reg[rb2, rh2]
            for ty_o in y_loc.dom[0]:
                for tx_o in y_loc.dom[0, 0, 0]:
                    for rb_o in y_loc.dom:
                        for rh_o in y_loc.dom[rb_o, ty_o]:
                            u_H_pad[tbox_idx[g, rb_o, ty_o], ht, rh_o, tx_o] = y_loc[
                                rb_o, ty_o, rh_o, tx_o
                            ]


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
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_copy], T_val],
    tgt_pos: Arr[Fin[n_lev_boxes], Distinct[Fin[n_tboxes]]],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    h_scale: Arr[Fin[n_copy], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_copy], T_val],
):
    """Add ``rscale``-scaled local-expansion prefix directly into ``u_H``."""
    for b in tgt_pos.dom:
        for h in h_scale.dom:
            u_H[tgt_pos[b], h] += h_scale[h] * local_exps[loc_idx[b], h]


@kernel
def pde_gather_scale_slice(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_slice], T_val],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    slice_scale: Arr[Fin[n_slice], T_val],
    slice_out: Arr[Fin[n_lev_boxes], Fin[n_slice], T_val],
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


@lru_cache(maxsize=32)
def pde_compressed_list1_gpu_tiled_schedule(
    tile_b: int = 8, wg_size: int = 64
) -> Schedule:
    """Build a checked GPU register-tiled OpenCL schedule for ``pde_compressed_list1_gpu_tiled``."""
    tb = int(tile_b)
    wg = int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got {tile_b!r}, {wg_size!r}"
        )
    k = pde_compressed_list1_gpu_tiled.specialize(tile_b=tb)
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
def pde_pad_src_modes_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_pad_src_modes``."""
    return parallel_2d(
        pde_pad_src_modes,
        pde_pad_src_modes.b,
        pde_pad_src_modes.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_unpad_tgt_modes_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_unpad_tgt_modes``."""
    return parallel_2d(
        pde_unpad_tgt_modes,
        pde_unpad_tgt_modes.b,
        pde_unpad_tgt_modes.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_compressed_list1_gpu_gemm_schedule(
    reg_b_val: int = 4,
    wg_y_val: int = 16,
    reg_h_val: int = 2,
    wg_x_val: int = 16,
    tile_m_val: int = 16,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D ``__local`` K-tiled GEMM schedule for ``pde_compressed_list1_gpu_gemm``."""
    rb = int(reg_b_val)
    wy = int(wg_y_val)
    rh = int(reg_h_val)
    wx = int(wg_x_val)
    tm = int(tile_m_val)
    if min(rb, wy, rh, wx, tm) < 1:
        raise ValueError(
            "GEMM tile parameters must all be >= 1, got "
            f"({reg_b_val!r}, {wg_y_val!r}, {reg_h_val!r}, {wg_x_val!r}, {tile_m_val!r})"
        )
    if tm != wx or tm != wy:
        raise ValueError(
            f"tile_m must equal wg_x and wg_y for 1-to-1 cooperative loads, got "
            f"tile_m={tm}, wg_x={wx}, wg_y={wy}"
        )
    spec_kwargs: dict[str, Any] = {
        "reg_b": rb,
        "wg_y": wy,
        "reg_h": rh,
        "wg_x": wx,
        "tile_m": tm,
    }
    if val_dtype is not None:
        spec_kwargs["T_val"] = np.dtype(val_dtype)
    k = pde_compressed_list1_gpu_gemm.specialize(**spec_kwargs)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.y_loc, "local")
        .set_memory(k.c_reg, "private")
        .contract(k.a_loc, lambda g, ht, p, mt, r_b, ty, m: (r_b, ty, m), memory="local")
        .contract(k.b_loc, lambda g, ht, p, mt, m, r_h, tx: (m, r_h, tx), memory="local")
        .unroll(k.rb1)
        .unroll(k.rh1)
        .unroll(k.rh)
        .unroll(k.rb)
        .unroll(k.rb2)
        .unroll(k.rh2)
        .on_groups(k.g, axis=0)
        .on_groups(k.ht, axis=1)
        .on_items(k.tx0, k.tx_a, k.tx_b, k.tx_c, k.tx_o, axis=0)
        .on_items(k.ty0, k.ty_a, k.ty_b, k.ty_c, k.ty_o, axis=1)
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
class PDEList1GPUGEMMPlan:
    """Cached 2D ``__local`` K-tiled GEMM plan for ``pde_compressed_list1_gpu_gemm``."""

    reg_b: int
    wg_y: int
    reg_h: int
    wg_x: int
    tile_m: int
    n_h_tiles: int
    n_m_tiles: int
    T_cases_T_pad_dev: cla.Array
    tile_plan: PDEList1CPUPlan


def _choose_gpu_gemm_list1_params(
    queue: cl.CommandQueue,
    n_src: int,
    n_tgt: int,
    itemsize: int,
    *,
    force: bool = False,
) -> tuple[int, int, int, int, int] | None:
    """Choose portable ``(reg_b, wg_y, reg_h, wg_x, tile_m)`` for 2D GPU List 1 GEMM.

    Activates automatically on discrete/datacenter GPUs (``max_work_group_size >= 512``
    and ``local_mem_size >= 32768``) for large 3D harmonic bases (``n_tgt >= 128``
    and ``n_src >= 64``) where register-tiled ``tile_b=8`` becomes HBM-bandwidth
    bound on ``T_cases_T``. Small integrated GPUs (``max_wg <= 256``) continue to
    use zero-barrier ``pde_compressed_list1_gpu_tiled`` unless *force* is ``True``.
    """
    if not force and (int(n_tgt) < 128 or int(n_src) < 64):
        return None
    dev = queue.device
    max_wg = int(getattr(dev, "max_work_group_size", 0))
    local_mem = int(getattr(dev, "local_mem_size", 0))
    if not force and (max_wg < 512 or local_mem < 32768):
        return None
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    max_l0 = int(wi_sizes[0]) if wi_sizes and len(wi_sizes) >= 1 else max_wg
    max_l1 = int(wi_sizes[1]) if wi_sizes and len(wi_sizes) >= 2 else max_wg
    # Candidate configs ordered by highest T_cases_T reuse (tile_b = reg_b * wg_y)
    # while keeping per-WG __local memory within a portable fraction of local_mem.
    if int(itemsize) <= 8:
        candidates = (
            (4, 16, 2, 16, 16),  # tile_b=64, tile_h=32, wg=256, 28 KiB __local
            (2, 16, 2, 16, 16),  # tile_b=32, tile_h=32, wg=256, 16 KiB __local
            (4, 8, 2, 8, 8),     # tile_b=32, tile_h=16, wg=64,   7 KiB __local
        )
    else:
        candidates = (
            (2, 16, 2, 16, 16),  # tile_b=32, tile_h=32, wg=256, 32 KiB __local
            (4, 8, 2, 8, 8),     # tile_b=32, tile_h=16, wg=64,  14 KiB __local
        )
    for rb, wy, rh, wx, tm in candidates:
        if wy * wx > max_wg or wx > max_l0 or wy > max_l1:
            continue
        loc_elems = (rb * wy * tm) + (tm * rh * wx) + (rb * wy * rh * wx)
        # Keep static __local <= 75% of device local_mem_size (and <= 32 KiB)
        loc_bytes = loc_elems * int(itemsize)
        if loc_bytes <= min(32768, (3 * local_mem) // 4):
            return rb, wy, rh, wx, tm
    return None


def build_pde_list1_gpu_gemm_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    T_cases_T_host: np.ndarray,
    gemm_params: tuple[int, int, int, int, int],
) -> PDEList1GPUGEMMPlan | None:
    """Build a 2D ``__local`` K-tiled GEMM plan with pre-padded ``T_cases_T_pad``."""
    rb, wy, rh, wx, tm = (int(v) for v in gemm_params)
    tb = rb * wy
    tile_plan = build_pde_list1_cpu_plan(
        queue,
        csr_starts_host,
        pair_sbox_host,
        pair_case_idx_host,
        pair_scale_host,
        tile_b=tb,
    )
    if tile_plan is None and rb > 2:
        # Fall back to half tile_b (e.g. 64 -> 32) for smaller trees
        rb = rb // 2
        tb = rb * wy
        tile_plan = build_pde_list1_cpu_plan(
            queue,
            csr_starts_host,
            pair_sbox_host,
            pair_case_idx_host,
            pair_scale_host,
            tile_b=tb,
        )
    if tile_plan is None:
        return None
    n_cases_v, n_src_v, n_tgt_v = (int(s) for s in T_cases_T_host.shape)
    tile_h = rh * wx
    n_ht = (n_tgt_v + tile_h - 1) // tile_h
    n_mt = (n_src_v + tm - 1) // tm
    t_pad = np.zeros(
        (n_cases_v, n_mt * tm, n_ht * tile_h), dtype=T_cases_T_host.dtype
    )
    t_pad[:, :n_src_v, :n_tgt_v] = T_cases_T_host
    t_pad_dev = cla.to_device(
        queue,
        np.ascontiguousarray(t_pad.reshape(n_cases_v, n_mt, tm, n_ht, rh, wx)),
    )
    # Reshape bucket index/scale arrays zero-copy to (n_g, reg_b, wg_y) / (n_g, n_p, reg_b, wg_y)
    reshaped_buckets = tuple(
        PDEList1CPUTileBucket(
            tbox_idx_dev=b.tbox_idx_dev.reshape(int(b.tbox_idx_dev.shape[0]), rb, wy),
            pair_sbox_dev=b.pair_sbox_dev.reshape(
                int(b.pair_sbox_dev.shape[0]), int(b.pair_sbox_dev.shape[1]), rb, wy
            ),
            pair_case_idx_dev=b.pair_case_idx_dev,
            pair_scale_dev=b.pair_scale_dev.reshape(
                int(b.pair_scale_dev.shape[0]), int(b.pair_scale_dev.shape[1]), rb, wy
            ),
        )
        for b in tile_plan.buckets
    )
    reshaped_plan = PDEList1CPUPlan(
        tile_b=tb,
        buckets=reshaped_buckets,
        has_empty_boxes=tile_plan.has_empty_boxes,
        rem_tbox_idx_dev=tile_plan.rem_tbox_idx_dev,
        rem_csr_starts_dev=tile_plan.rem_csr_starts_dev,
        rem_pair_sbox_dev=tile_plan.rem_pair_sbox_dev,
        rem_pair_case_idx_dev=tile_plan.rem_pair_case_idx_dev,
        rem_pair_scale_dev=tile_plan.rem_pair_scale_dev,
    )
    return PDEList1GPUGEMMPlan(
        reg_b=rb,
        wg_y=wy,
        reg_h=rh,
        wg_x=wx,
        tile_m=tm,
        n_h_tiles=n_ht,
        n_m_tiles=n_mt,
        T_cases_T_pad_dev=t_pad_dev,
        tile_plan=reshaped_plan,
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
    target_wg = 64 if int(n_tgt) >= 64 else 32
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
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_extract_modes`` on *queue*."""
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
    val_dt = np.dtype(out_dev.dtype)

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
    sched = specialize_schedule(
        select_2d_schedule(
            pde_octant_butterfly_scatter_schedule,
            queue,
            transform,
            int(oct_meta.n_q),
            n_boxes_val,
        ),
        ("T_val", np.dtype(pot_dev.dtype)),
        ("accumulate", bool(accumulate)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("node_oct_idx", "tgt_gidx"),
        auto_events=True,
        y_oct=y_oct_dev.reshape(n_boxes_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=oct_meta.node_par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
    )


def _zero_device_buffer(
    queue: cl.CommandQueue,
    arr: cla.Array,
    wait_for: Sequence[cl.Event] | None,
) -> cl.Event:
    """Fill contiguous device buffer *arr* with zero bytes and attach its event."""
    evt = cl.enqueue_fill_buffer(
        queue,
        arr.base_data,
        np.uint8(0),
        int(getattr(arr, "offset", 0)),
        int(arr.nbytes),
        wait_for=collect_events(wait_for, arr) or None,
    )
    arr.add_event(evt)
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
    gpu_gemm_plan: PDEList1GPUGEMMPlan | None = None,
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
            and gpu_gemm_plan is not None
            and gpu_gemm_plan.tile_plan.buckets
            and (
                not gpu_gemm_plan.tile_plan.has_empty_boxes
                or u_H_dev.flags.c_contiguous
            )
            and src_l2_dev.flags.c_contiguous
        ):
            gp = gpu_gemm_plan
            tp = gp.tile_plan
            val_dt = np.dtype(u_H_dev.dtype)
            try:
                cur_wait = wait_for
                n_tboxes_v = int(u_H_dev.shape[0])
                n_tgt_v = int(u_H_dev.shape[1])
                n_tgt_pad_v = gp.n_h_tiles * gp.reg_h * gp.wg_x
                need_unpad = n_tgt_v != n_tgt_pad_v
                if need_unpad:
                    uh_pad_2d = cla.empty(
                        queue, (n_tboxes_v, n_tgt_pad_v), dtype=val_dt
                    )
                    if tp.has_empty_boxes:
                        evt = _zero_device_buffer(queue, uh_pad_2d, cur_wait)
                        cur_wait = [evt]
                    uh_pad_dev = uh_pad_2d.reshape(
                        n_tboxes_v, gp.n_h_tiles, gp.reg_h, gp.wg_x
                    )
                else:
                    uh_pad_2d = None
                    if tp.has_empty_boxes:
                        evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                        cur_wait = [evt]
                    uh_pad_dev = u_H_dev.reshape(
                        n_tboxes_v, gp.n_h_tiles, gp.reg_h, gp.wg_x
                    )
                n_act_v = int(src_l2_dev.shape[0])
                n_src_v = int(src_l2_dev.shape[1])
                n_src_pad_v = gp.n_m_tiles * gp.tile_m
                if n_src_v == n_src_pad_v:
                    src_pad_dev = src_l2_dev.reshape(n_act_v, gp.n_m_tiles, gp.tile_m)
                else:
                    src_pad_2d = cla.empty(
                        queue, (n_act_v, n_src_pad_v), dtype=val_dt
                    )
                    pad_sched = specialize_schedule(
                        select_2d_schedule(
                            pde_pad_src_modes_schedule,
                            queue,
                            "gpu",
                            n_src_pad_v,
                            n_act_v,
                        ),
                        ("T_val", val_dt),
                    )
                    evt = pad_sched.launch(
                        queue,
                        wait_for=cur_wait,
                        auto_events=True,
                        src_l2=src_l2_dev,
                        src_l2_pad=src_pad_2d,
                    )
                    cur_wait = [evt]
                    src_pad_dev = src_pad_2d.reshape(n_act_v, gp.n_m_tiles, gp.tile_m)
                sched = pde_compressed_list1_gpu_gemm_schedule(
                    gp.reg_b,
                    gp.wg_y,
                    gp.reg_h,
                    gp.wg_x,
                    gp.tile_m,
                    val_dtype=val_dt,
                )
                for bucket in tp.buckets:
                    evt = sched.launch(
                        queue,
                        wait_for=cur_wait,
                        checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                        auto_events=True,
                        n_h_tiles=gp.n_h_tiles,
                        n_m_tiles=gp.n_m_tiles,
                        src_l2_pad=src_pad_dev,
                        T_cases_T_pad=gp.T_cases_T_pad_dev,
                        tbox_idx=bucket.tbox_idx_dev,
                        pair_sbox=bucket.pair_sbox_dev,
                        pair_case_idx=bucket.pair_case_idx_dev,
                        pair_scale=bucket.pair_scale_dev,
                        u_H_pad=uh_pad_dev,
                    )
                    cur_wait = [evt]
                if need_unpad:
                    assert uh_pad_2d is not None
                    unpad_sched = specialize_schedule(
                        select_2d_schedule(
                            pde_unpad_tgt_modes_schedule,
                            queue,
                            "gpu",
                            n_tgt_v,
                            n_tboxes_v,
                        ),
                        ("T_val", val_dt),
                    )
                    evt = unpad_sched.launch(
                        queue,
                        wait_for=cur_wait,
                        auto_events=True,
                        u_H_pad=uh_pad_2d,
                        u_H=u_H_dev,
                    )
                    cur_wait = [evt]
                if tp.rem_tbox_idx_dev is not None:
                    assert tp.rem_csr_starts_dev is not None
                    assert tp.rem_pair_sbox_dev is not None
                    assert tp.rem_pair_case_idx_dev is not None
                    assert tp.rem_pair_scale_dev is not None
                    n_rem = int(tp.rem_tbox_idx_dev.size)
                    u_rem = cla.empty(
                        queue, (n_rem, int(u_H_dev.shape[1])), dtype=val_dt
                    )
                    rem_in_wg, rem_out_wg = choose_gpu_2d_wg(
                        queue, wg, int(u_H_dev.shape[1]), n_rem
                    )
                    rem_sched = specialize_schedule(
                        pde_compressed_list1_csr_schedule("gpu", rem_in_wg, rem_out_wg),
                        ("T_val", val_dt),
                    )
                    evt = rem_sched.launch(
                        queue,
                        wait_for=cur_wait,
                        checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
                        auto_events=True,
                        src_l2=src_l2_dev,
                        T_cases_T=T_cases_T_dev,
                        pair_sbox=Rows(
                            tp.rem_pair_sbox_dev,
                            offsets=tp.rem_csr_starts_dev,
                        ),
                        pair_case_idx=Rows(
                            tp.rem_pair_case_idx_dev,
                            offsets=tp.rem_csr_starts_dev,
                        ),
                        pair_scale=Rows(
                            tp.rem_pair_scale_dev,
                            offsets=tp.rem_csr_starts_dev,
                        ),
                        u_H=u_rem,
                    )
                    _, evt = scatter_boxes(
                        queue,
                        u_rem,
                        tp.rem_tbox_idx_dev,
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
        if (
            not used_local
            and cpu_plan is not None
            and cpu_plan.buckets
            and (not cpu_plan.has_empty_boxes or u_H_dev.flags.c_contiguous)
        ):
            tiled_wg = _choose_gpu_tiled_list1_wg(queue, int(u_H_dev.shape[1]))
            try:
                cur_wait = wait_for
                if cpu_plan.has_empty_boxes:
                    evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                    cur_wait = [evt]
                sched = specialize_schedule(
                    pde_compressed_list1_gpu_tiled_schedule(
                        cpu_plan.tile_b, tiled_wg
                    ),
                    ("T_val", np.dtype(u_H_dev.dtype)),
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
        ("T_val", np.dtype(u_H_dev.dtype)),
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
        ("T_val", np.dtype(slice_out_dev.dtype)),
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
    "PDEList1GPUGEMMPlan",
    "PDEList1GPUPlan",
    "build_pde_list1_cpu_plan",
    "build_pde_list1_gpu_gemm_plan",
    "build_pde_list1_gpu_plan",
    "pde_box_disp_mass",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_cpu_tiled",
    "pde_compressed_list1_cpu_tiled_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_gpu_gemm",
    "pde_compressed_list1_gpu_gemm_schedule",
    "pde_compressed_list1_gpu_tiled",
    "pde_compressed_list1_gpu_tiled_schedule",
    "pde_compressed_list1_local_gpu",
    "pde_compressed_list1_local_gpu_schedule",
    "pde_direct_add_l2p",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_schedule",
    "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_schedule",
    "pde_pad_src_modes",
    "pde_pad_src_modes_schedule",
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
    "pde_unpad_tgt_modes",
    "pde_unpad_tgt_modes_schedule",
    "run_box_disp_mass",
    "run_compressed_list1_csr",
    "run_direct_add_l2p",
    "run_extract_modes",
    "run_gather_scale_slice",
    "run_octant_butterfly_scatter",
    "run_parity_matvec",
]
