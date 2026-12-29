# SPDX-License-Identifier: MIT
"""Polymorphic ``loopty`` kernels and portable OpenCL schedules for PDE-conforming FMM.

All leaf-stage operators are top-level polymorphic ``@kernel`` definitions
with statically checked CPU and GPU OpenCL schedules and unified List-1
dispatch runners (resident CSR/tiled/outer/local, host-streamed, resident
hybrid, low-rank SVD, and binary16 unpacked paths).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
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
    dims,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
    stream_batches,
)
from loopty.backends.known_faults import FaultyCompilerError
from loopty.math import bit_and, bit_xor, exp2, imag, real, rshift, where

from volumential._runtime.device import (
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
)
from volumential._runtime.schedule import (
    iter_csr_degree_buckets,
    nat_size_handle,
    next_pow2_at_least,
    parallel_1d,
    parallel_2d,
    select_1d_schedule,
    select_2d_schedule,
    specialize_schedule,
)
from volumential._runtime.tensor_ops import scatter_boxes

if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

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

#: Private-memory accumulator budget (bytes/thread) for GPU register-tiled and
#: 2D outer-product List 1 kernels (<= 16 32-bit registers/thread for ``acc``
#: across all dtypes, preventing local-memory spills on ``fp64``/``complex128``).
_OUTER_ACC_BUDGET_BYTES: int = 64

#: Maximum signed 32-bit integer (threshold above which indices stay ``int64``).
_MAX_I32: int = (1 << 31) - 1


def _compact_index_array(arr: np.ndarray) -> np.ndarray:
    """Return contiguous ``int32`` when all entries fit in signed 32-bit, else ``int64``."""
    if isinstance(arr, np.ndarray) and arr.dtype == np.int32 and arr.flags.c_contiguous:
        return arr
    arr_i64 = np.asarray(arr, dtype=np.int64)
    if arr_i64.size == 0 or (
        int(arr_i64.max()) <= _MAX_I32 and int(arr_i64.min()) >= -(_MAX_I32 + 1)
    ):
        return np.ascontiguousarray(arr_i64, dtype=np.int32)
    return np.ascontiguousarray(arr_i64, dtype=np.int64)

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
    n_orbits,
    n_rhs,
    n_kg,
    tile_k,
) = dims(
    "n_boxes n_q n_modes n_src n_x_boxes n_in n_out n_out_boxes "
    "n_par n_oct n_pts n_active_boxes n_cases n_tgt n_tboxes n_b "
    "max_pairs n_loc_boxes n_copy n_lev_boxes n_slice n_g n_p tile_b k_max "
    "n_h_tiles n_m_tiles reg_b wg_y reg_h wg_x tile_m n_src_pad n_tgt_pad "
    "n_slots n_lanes reg_m wg_m n_m_pad n_k_pad n_n_pad n_t_tgt n_rank "
    "n_sb tile_h wg_h n_orbits n_rhs n_kg tile_k"
)


# {{{ Top-level loopty @kernel definitions


@kernel
def pde_extract_modes(
    n_q: Nat,
    n_modes: Nat,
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
    n_q: Nat,
    n_modes: Nat,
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
def pde_zero_2d(
    n_tgt: Nat,
    out: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Zero a 2D (possibly strided) device array."""
    for b in out.dom:
        for h in out.dom[b]:
            out[b, h] = 0.0


@kernel
def pde_verify_canonical_weights(
    n_q: Nat,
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
                            real(src_w[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]])
                            * (inv_box_vol[b_off + kb * n_slots + slot] * inv_w_unit[t_off + kt * n_lanes + lane])
                            - real(src_f[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]])
                        )
                        + abs(
                            imag(src_w[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]])
                            * (inv_box_vol[b_off + kb * n_slots + slot] * inv_w_unit[t_off + kt * n_lanes + lane])
                            - imag(src_f[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]])
                        )
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )
                    slot_ref[slot, lane] = reduce_max(
                        abs(real(src_f[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]]))
                        + abs(imag(src_f[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]]))
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )
                else:
                    slot_diff[slot, lane] = reduce_max(
                        abs(
                            src_w[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]]
                            * (inv_box_vol[b_off + kb * n_slots + slot] * inv_w_unit[t_off + kt * n_lanes + lane])
                            - src_f[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]]
                        )
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )
                    slot_ref[slot, lane] = reduce_max(
                        abs(src_f[box_gidx[b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane]])
                        for kb in Fin[n_b_iters]
                        for kt in Fin[n_t_iters]
                    )


@kernel
def pde_box_disp_mass(
    n_src: Nat,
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
    n_in: Nat,
    n_out: Nat,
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
    n_in: Nat,
    n_out: Nat,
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
    n_in: Nat,
    n_out: Nat,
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
    n_in: Nat,
    n_par: Nat,
    n_oct: Nat,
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
    n_in: Nat,
    n_par: Nat,
    n_oct: Nat,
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
    n_q: Nat,
    n_par: Nat,
    n_oct: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_b], Fin[max_pairs], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_b], Fin[max_pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_b], Fin[max_pairs], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``T_cases_T``."""
    x_loc = scratch((pair_sbox.dom, pair_sbox.dom[0], src_l2.dom[0]), dtype=T_val)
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
    n_src: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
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
                and n_gh * bn <= n_tgt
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
                                    * src_l2[sbox_idx[g, r_a, lm_a], gk * bk + ln_a]
                                )
                    for lm_b in b_loc.dom:
                        for ln_b in acc.dom[0]:
                            for c_b in acc.dom[0, ln_b, 0]:
                                b_loc[lm_b, c_b * wg_n + ln_b] = T_case[
                                    gk * bk + lm_b, gh * bn + c_b * wg_n + ln_b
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
    n_k_pad: Nat,
    n_n_pad: Nat,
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
                and n_gm * bm <= n_m_pad
                and n_gn * bn <= n_n_pad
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
                                    gm * bm + r_a * wg_m + lm_a, gk * bk + ln_a
                                ]
                    for lm_b in b_loc.dom:
                        for ln_b in acc.dom[0]:
                            for c_b in acc.dom[0, ln_b, 0]:
                                b_loc[lm_b, c_b * wg_n + ln_b] = b[
                                    gk * bk + lm_b, gn * bn + c_b * wg_n + ln_b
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
    n_src: Nat,
    n_rank: Nat,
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
    n_rank: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[n_sb], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[n_sb], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[n_sb], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product shared-stencil GPU List 1 kernel."""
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
                                    a_v = let(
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
    n_src: Nat,
    n_tgt: Nat,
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
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_t_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product single-case List 1 GPU kernel."""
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
                            a_v = let(src_l2[sbox_idx[g, bi], m])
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
    n_src: Nat,
    n_rank: Nat,
    n_gk: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_case: Arr[Fin[n_src], Fin[n_rank], T_val],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    *,
    tile_b: Const[int] = 4,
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
                            a_v = let(src_l2[sbox_idx[g, bi], m])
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
    n_src: Nat,
    n_rank: Nat,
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
    n_rank: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_case: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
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
                            a_v = let(tmp[g, bi, k])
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
    n_rank: Nat,
    n_tgt: Nat,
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
    n_copy: Nat,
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
    n_slice: Nat,
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_slice], T_in],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    slice_scale: Arr[Fin[n_slice], T_scale],
    slice_out: Arr[Fin[n_lev_boxes], Fin[n_slice], T_out],
):
    """Gather and scale a column slice of local-expansion coefficients on device."""
    for b in loc_idx.dom:
        for k in slice_scale.dom:
            slice_out[b, k] = slice_scale[k] * local_exps[loc_idx[b], k]


@kernel
def pde_unpack_fp16_col_scaled(
    in_bits: Arr[Fin[n_src], Fin[n_tgt], np.uint16],
    col_scales: Arr[Fin[n_tgt], np.float32],
    out: Arr[Fin[n_src], Fin[n_tgt], np.float32],
):
    """Unpack per-column rescaled IEEE-754 binary16 matrix ``(n_src, n_tgt)``."""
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


def _bd_parity_sign_expr(b_code: Any, par: Any) -> Any:
    """Compute reflection parity sign ``(-1)**popcount((b_code & 7) & par)``."""
    bits = bit_and(bit_and(b_code, np.uint8(7)), par)
    odd = bit_and(
        bit_xor(bit_xor(bits, rshift(bits, np.uint8(1))), rshift(bits, np.uint8(2))),
        np.uint8(1),
    )
    return where(odd == np.uint8(0), 1.0, -1.0)


@kernel
def pde_orbit_list1_csr(
    n_src: Nat,
    n_tgt: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orbits: Arr[Fin[n_orbits], Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_oid: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_orbits]],
    pair_bcode: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate orbit-resident List 1 CSR pairs for one target :math:`S_d` transform."""
    for ti in u_H.dom:
        for h in u_H.dom[ti]:
            u_H[ti, h] = reduce_sum(
                (
                    pair_scale[ti, p]
                    * _bd_parity_sign_expr(pair_bcode[ti, p], tgt_par[h])
                    * _bd_parity_sign_expr(pair_bcode[ti, p], src_par[m])
                    * src_l2[pair_sbox[ti, p], src_perm[m]]
                )
                * T_orbits[pair_oid[ti, p], m, h]
                for p in pair_sbox.dom[ti]
                for m in src_perm.dom
            )


@kernel
def pde_orbit_list1_flat(
    n_src: Nat,
    n_tgt: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate one canonical-orbit List 1 case step using 6-bit :math:`B_d` code."""
    for b in tbox_idx.dom:
        for h in u_H.dom[0]:
            u_H[tbox_idx[b], h] += reduce_sum(
                (
                    scale[b]
                    * _bd_parity_sign_expr(b_code, tgt_par[h])
                    * _bd_parity_sign_expr(b_code, src_par[m])
                    * src_l2[sbox_idx[b], src_perm[m]]
                )
                * T_orb[m, h]
                for m in src_perm.dom
            )


@kernel
def pde_orbit_list1_tiled(
    n_src: Nat,
    n_tgt: Nat,
    n_h: Nat,
    h_offset: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Register-tiled orbit-resident List 1 kernel with on-the-fly :math:`B_d` signs."""
    for g in tbox_idx.dom:
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < n_tgt:
                y = scratch(tbox_idx.dom[g], dtype=T_val)
                for bi0 in tbox_idx.dom[g]:
                    y[bi0] = 0.0
                for m in src_perm.dom:
                    t_val = _bd_parity_sign_expr(b_code, src_par[m]) * T_orb[m, h_offset + h]
                    m_src = src_perm[m]
                    for bi in tbox_idx.dom[g]:
                        y[bi] += src_l2[sbox_idx[g, bi], m_src] * t_val
                t_sgn = _bd_parity_sign_expr(b_code, tgt_par[h_offset + h])
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], h_offset + h] += (
                        scale[g, bi_out] * t_sgn
                    ) * y[bi_out]


@kernel
def pde_orbit_list1_outer_gpu(
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product GPU orbit-resident List 1 kernel."""
    bn = tile_h * wg_h
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * bn + bn <= n_tgt:
                acc = scratch((wg_h, tile_b, tile_h), dtype=T_val)
                for lh in acc.dom:
                    for bi0 in acc.dom[lh]:
                        for hi0 in acc.dom[lh, bi0]:
                            acc[lh, bi0, hi0] = 0.0
                    for m in src_perm.dom:
                        m_src = src_perm[m]
                        s_sgn = _bd_parity_sign_expr(b_code, src_par[m])
                        for bi in acc.dom[lh]:
                            a_v = let(s_sgn * src_l2[sbox_idx[g, bi], m_src])
                            for hi in acc.dom[lh, bi]:
                                acc[lh, bi, hi] += (
                                    a_v * T_orb[m, gh * bn + hi * wg_h + lh]
                                )
                    for bi_o in acc.dom[lh]:
                        sc = scale[g, bi_o]
                        for hi_o in acc.dom[lh, bi_o]:
                            h_idx = gh * bn + hi_o * wg_h + lh
                            u_H[tbox_idx[g, bi_o], h_idx] += (
                                sc * _bd_parity_sign_expr(b_code, tgt_par[h_idx])
                            ) * acc[lh, bi_o, hi_o]


@kernel
def pde_orbit_list1_svd_project(
    n_src: Nat,
    n_rank: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_orb: Arr[Fin[n_src], Fin[n_rank], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Orbit-resident SVD stage-1 projection applying :math:`B_d` source transform."""
    for g in sbox_idx.dom:
        for k in U_orb.dom[0]:
            y = scratch(sbox_idx.dom[g], dtype=T_val)
            for bi0 in sbox_idx.dom[g]:
                y[bi0] = 0.0
            for m in src_perm.dom:
                u_val = _bd_parity_sign_expr(b_code, src_par[m]) * U_orb[m, k]
                m_src = src_perm[m]
                for bi in sbox_idx.dom[g]:
                    y[bi] += src_l2[sbox_idx[g, bi], m_src] * u_val
            for bi_out in sbox_idx.dom[g]:
                tmp[g, bi_out, k] = scale[g, bi_out] * y[bi_out]


@kernel
def pde_orbit_list1_svd_reconstruct(
    n_rank: Nat,
    n_tgt: Nat,
    b_code: np.uint8,
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_orb: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *,
    tile_b: Const[int] = 8,
):
    """Orbit-resident SVD stage-2 reconstruction applying :math:`B_d` target sign."""
    for g in tbox_idx.dom:
        for h in u_H.dom[0]:
            y = scratch(tbox_idx.dom[g], dtype=T_val)
            for bi0 in tbox_idx.dom[g]:
                y[bi0] = 0.0
            for k in V_orb.dom:
                v_val = V_orb[k, h]
                for bi in tbox_idx.dom[g]:
                    y[bi] += tmp[g, bi, k] * v_val
            t_sgn = _bd_parity_sign_expr(b_code, tgt_par[h])
            for bi_out in tbox_idx.dom[g]:
                u_H[tbox_idx[g, bi_out], h] += t_sgn * y[bi_out]


# }}}


# {{{ Shared schedule builders & public checked CPU / GPU OpenCL schedules


def _build_parity_block_gemm_sched(kern: Any, tile_b: int, wg_size: int) -> Schedule:
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})")
    k = kern.specialize(tile_b=tb)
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


def _build_tiled_box_sched(
    kern: Any,
    col_attr: str,
    tile_b: int,
    wg_size: int,
    val_dtype: np.dtype[Any] | type | None,
    *,
    transform_kind: str = "gpu",
) -> Schedule:
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    spec: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    sched = Schedule(k, target="opencl").set_memory(k.y, "private")
    if transform_kind == "cpu":
        sched = sched.on_groups(k.g)
    else:
        wg = int(wg_size)
        if wg < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        col = getattr(k, col_attr)
        sched = (
            sched.split(col, wg)
            .on_groups(k.g, axis=0)
            .on_groups(col.outer, axis=1)
            .on_items(col.inner, axis=0)
        )
    return sched.unroll(k.bi0).unroll(k.bi).unroll(k.bi_out)


def _build_outer_gpu_sched(
    kern: Any,
    col_group_attr: str,
    tile_b: int,
    tile_h: int,
    wg_h: int,
    val_dtype: np.dtype[Any] | type | None,
    *,
    has_sb: bool = False,
) -> Schedule:
    tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
    if min(tb, th, wg) < 1:
        raise ValueError(
            f"tile_b, tile_h, and wg_h must be >= 1, got ({tile_b!r}, {tile_h!r}, {wg_h!r})"
        )
    spec: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    sched = Schedule(k, target="opencl").set_memory(k.acc, "private").on_groups(k.g, axis=0)
    if has_sb:
        sched = sched.on_groups(k.sb, axis=1).on_groups(getattr(k, col_group_attr), axis=2)
    else:
        sched = sched.on_groups(getattr(k, col_group_attr), axis=1)
    return (
        sched.on_items(k.lh, axis=0)
        .unroll(k.bi0)
        .unroll(k.hi0)
        .unroll(k.bi)
        .unroll(k.hi)
        .unroll(k.bi_o)
        .unroll(k.hi_o)
    )


def _build_2d_gemm_sched(
    kern: Any,
    reg_m: int,
    wg_m: int,
    reg_n: int,
    wg_n: int,
    bk: int,
    val_dtype: np.dtype[Any] | type | None,
    *,
    grp0: str,
    grp1: str,
    has_rem: bool,
) -> Schedule:
    rm, wm, rn, wn, bk_v = int(reg_m), int(wg_m), int(reg_n), int(wg_n), int(bk)
    if min(rm, wm, rn, wn, bk_v) < 1 or bk_v > min(wm, wn):
        raise ValueError(f"invalid GEMM tile params: {(rm, wm, rn, wn, bk_v)!r}")
    spec: dict[str, Any] = {"reg_m": rm, "wg_m": wm, "reg_n": rn, "wg_n": wn, "bk": bk_v}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    ln_loops = (k.ln0, k.ln_a, k.ln_b, k.ln_c, k.ln_r, k.ln_w) if has_rem else (k.ln0, k.ln_a, k.ln_b, k.ln_c, k.ln_w)
    lm_loops = (k.lm0, k.lm_a, k.lm_b, k.lm_c, k.lm_r, k.lm_w) if has_rem else (k.lm0, k.lm_a, k.lm_b, k.lm_c, k.lm_w)
    unrolls = (k.r0, k.c0, k.r_a, k.c_b, k.r_c, k.c_c, *( (k.r_r, k.c_r) if has_rem else () ), k.r_w, k.c_w)
    sched = (
        Schedule(k, target="opencl")
        .contract(k.a_loc, memory="local", pad=(0, 1))
        .contract(k.b_loc, memory="local", pad=(0, 1))
        .on_groups(getattr(k, grp0), axis=0)
        .on_groups(getattr(k, grp1), axis=1)
        .on_items(*ln_loops, axis=0)
        .on_items(*lm_loops, axis=1)
    )
    for u in unrolls:
        sched = sched.unroll(u)
    return sched


@lru_cache(maxsize=64)
def pde_extract_modes_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes``."""
    return parallel_2d(pde_extract_modes, pde_extract_modes.b, pde_extract_modes.m, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_extract_modes_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes_box_scale``."""
    return parallel_2d(pde_extract_modes_box_scale, pde_extract_modes_box_scale.b, pde_extract_modes_box_scale.m, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_zero_2d_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_zero_2d``."""
    return parallel_2d(pde_zero_2d, pde_zero_2d.b, pde_zero_2d.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=32)
def pde_verify_canonical_weights_schedule(
    transform_kind: str = "cpu",
    wg_size: int = 64,
    *,
    n_slots: int | None = None,
    is_complex: bool = False,
) -> Schedule:
    """Build a checked fixed-grid coalesced schedule for ``pde_verify_canonical_weights``."""
    slots = (64 if transform_kind == "cpu" else 256) if n_slots is None else int(n_slots)
    if slots < 1 or slots > 1024:
        raise ValueError(f"n_slots must be in [1, 1024], got {slots!r}")
    if transform_kind == "cpu":
        k = pde_verify_canonical_weights.specialize(n_slots=slots, n_lanes=1, is_complex=bool(is_complex))
        return Schedule(k, target="opencl").on_groups(k.slot)
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    k = pde_verify_canonical_weights.specialize(n_slots=slots, n_lanes=wg, is_complex=bool(is_complex))
    return (
        Schedule(k, target="opencl")
        .split(k.lane, wg)
        .on_groups(k.slot, axis=0)
        .on_groups(k.lane.outer, axis=1)
        .on_items(k.lane.inner, axis=0)
    )


@lru_cache(maxsize=32)
def pde_box_disp_mass_schedule(transform_kind: str = "auto", wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_box_disp_mass``."""
    return parallel_1d(pde_box_disp_mass, pde_box_disp_mass.b, transform_kind, wg_size)


@lru_cache(maxsize=64)
def pde_parity_matvec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec``."""
    return parallel_2d(pde_parity_matvec, pde_parity_matvec.b, pde_parity_matvec.r, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_parity_matvec_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_box_scale``."""
    return parallel_2d(pde_parity_matvec_box_scale, pde_parity_matvec_box_scale.b, pde_parity_matvec_box_scale.r, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_parity_matvec_out_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_out_scale``."""
    return parallel_2d(pde_parity_matvec_out_scale, pde_parity_matvec_out_scale.b, pde_parity_matvec_out_scale.r, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=32)
def pde_parity_block_gemm_gpu_schedule(tile_b: int = 8, wg_size: int = 64) -> Schedule:
    """Build a checked GPU register-tiled schedule for ``pde_parity_block_gemm_gpu``."""
    return _build_parity_block_gemm_sched(pde_parity_block_gemm_gpu, tile_b, wg_size)


@lru_cache(maxsize=32)
def pde_parity_block_gemm_box_scale_gpu_schedule(tile_b: int = 8, wg_size: int = 64) -> Schedule:
    """Build a checked GPU register-tiled schedule for ``pde_parity_block_gemm_box_scale_gpu``."""
    return _build_parity_block_gemm_sched(pde_parity_block_gemm_box_scale_gpu, tile_b, wg_size)


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter``."""
    return parallel_2d(pde_octant_butterfly_scatter, pde_octant_butterfly_scatter.b, pde_octant_butterfly_scatter.t, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_compressed_list1_csr_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_csr``."""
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
    n_src_cap: int, n_tgt_cap: int, wg_size: int = 64
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    src_cap, tgt_cap, wg = int(n_src_cap), int(n_tgt_cap), int(wg_size)
    if src_cap < 1 or tgt_cap < 1 or wg < 1:
        raise ValueError(f"n_src_cap, n_tgt_cap, and wg_size must be >= 1, got {(n_src_cap, n_tgt_cap, wg_size)!r}")
    if src_cap <= wg or tgt_cap <= wg:
        raise ValueError(f"n_src_cap and n_tgt_cap must exceed wg_size; got ({src_cap}, {tgt_cap}, wg={wg})")
    k = pde_compressed_list1_local_gpu
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.y_loc, over=k.h)
        .assume(nat_size_handle(k, "n_src") <= src_cap)
        .assume(nat_size_handle(k, "n_tgt") <= tgt_cap)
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
    tile_b: int = 8, wg_size: int = 64, *, val_dtype: np.dtype[Any] | type | None = None
) -> Schedule:
    """Build a checked GPU register-tiled OpenCL schedule for ``pde_compressed_list1_gpu_tiled``."""
    return _build_tiled_box_sched(pde_compressed_list1_gpu_tiled, "h", tile_b, wg_size, val_dtype)


@lru_cache(maxsize=64)
def pde_stream_case_list1_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_stream_case_list1``."""
    k = pde_stream_case_list1
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.b)
    return parallel_2d(k, k.b, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_stream_case_list1_tiled_schedule(
    tile_b: int = 8, wg_size: int = 64, *, val_dtype: np.dtype[Any] | type | None = None
) -> Schedule:
    """Build a checked zero-barrier GPU register-tiled schedule for ``pde_stream_case_list1_tiled``."""
    return _build_tiled_box_sched(pde_stream_case_list1_tiled, "h", tile_b, wg_size, val_dtype)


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
    return _build_2d_gemm_sched(pde_stream_case_list1_gemm, reg_m, wg_m, reg_n, wg_n, bk, val_dtype, grp0="gh", grp1="g", has_rem=True)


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
    return _build_2d_gemm_sched(pde_dense_gemm_gpu, reg_m, wg_m, reg_n, wg_n, bk, val_dtype, grp0="gn", grp1="gm", has_rem=False)


@lru_cache(maxsize=64)
def pde_list1_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-unrolled schedule for ``pde_list1_svd_project``."""
    return _build_tiled_box_sched(pde_list1_svd_project, "k", tile_b, wg_size, val_dtype, transform_kind=transform_kind)


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-unrolled schedule for ``pde_list1_svd_reconstruct``."""
    return _build_tiled_box_sched(pde_list1_svd_reconstruct, "h", tile_b, wg_size, val_dtype, transform_kind=transform_kind)


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_outer_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_compressed_list1_gpu_outer``."""
    return _build_outer_gpu_sched(pde_compressed_list1_gpu_outer, "gh", tile_b, tile_h, wg_h, val_dtype, has_sb=True)


@lru_cache(maxsize=64)
def pde_compressed_list1_gpu_tiled_tail_schedule(
    tile_b: int = 8, wg_size: int = 64, *, val_dtype: np.dtype[Any] | type | None = None
) -> Schedule:
    """Build a checked GPU tail schedule for ``pde_compressed_list1_gpu_tiled_tail``."""
    return _build_tiled_box_sched(pde_compressed_list1_gpu_tiled_tail, "h", tile_b, wg_size, val_dtype)


@lru_cache(maxsize=64)
def pde_stream_case_list1_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_stream_case_list1_outer_gpu``."""
    return _build_outer_gpu_sched(pde_stream_case_list1_outer_gpu, "gh", tile_b, tile_h, wg_h, val_dtype)


@lru_cache(maxsize=64)
def pde_list1_svd_project_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_list1_svd_project_outer_gpu``."""
    return _build_outer_gpu_sched(pde_list1_svd_project_outer_gpu, "gk", tile_b, tile_h, wg_h, val_dtype)


@lru_cache(maxsize=64)
def pde_list1_svd_project_tail_gpu_schedule(
    tile_b: int = 8, wg_size: int = 64, *, val_dtype: np.dtype[Any] | type | None = None
) -> Schedule:
    """Build a checked GPU tail schedule for ``pde_list1_svd_project_tail_gpu``."""
    return _build_tiled_box_sched(pde_list1_svd_project_tail_gpu, "k", tile_b, wg_size, val_dtype)


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_list1_svd_reconstruct_outer_gpu``."""
    return _build_outer_gpu_sched(pde_list1_svd_reconstruct_outer_gpu, "gh", tile_b, tile_h, wg_h, val_dtype)


@lru_cache(maxsize=64)
def pde_list1_svd_reconstruct_tail_gpu_schedule(
    tile_b: int = 8, wg_size: int = 64, *, val_dtype: np.dtype[Any] | type | None = None
) -> Schedule:
    """Build a checked GPU tail schedule for ``pde_list1_svd_reconstruct_tail_gpu``."""
    return _build_tiled_box_sched(pde_list1_svd_reconstruct_tail_gpu, "h", tile_b, wg_size, val_dtype)


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_schedule(transform_kind: str = "auto", wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_add_disp``."""
    return parallel_1d(pde_compressed_list1_add_disp, pde_compressed_list1_add_disp.ti, transform_kind, wg_size)


@lru_cache(maxsize=64)
def pde_direct_add_l2p_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_direct_add_l2p``."""
    return parallel_2d(pde_direct_add_l2p, pde_direct_add_l2p.b, pde_direct_add_l2p.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_gather_scale_slice_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_gather_scale_slice``."""
    return parallel_2d(pde_gather_scale_slice, pde_gather_scale_slice.b, pde_gather_scale_slice.k, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=32)
def pde_unpack_fp16_col_scaled_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_unpack_fp16_col_scaled``."""
    k = pde_unpack_fp16_col_scaled
    return parallel_2d(k, k.m, k.h, transform_kind, wg_size, outer_wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def pde_orbit_list1_csr_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_orbit_list1_csr``."""
    k = pde_orbit_list1_csr
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.ti)
    return parallel_2d(k, k.ti, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_orbit_list1_flat_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_orbit_list1_flat``."""
    k = pde_orbit_list1_flat
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.b)
    return parallel_2d(k, k.b, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_orbit_list1_tiled_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU register-tiled schedule for ``pde_orbit_list1_tiled``."""
    return _build_tiled_box_sched(
        pde_orbit_list1_tiled, "h", tile_b, wg_size, val_dtype, transform_kind=transform_kind
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_outer_gpu_schedule(
    tile_b: int = 8,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_orbit_list1_outer_gpu``."""
    return _build_outer_gpu_sched(
        pde_orbit_list1_outer_gpu, "gh", tile_b, tile_h, wg_h, val_dtype
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_svd_project``."""
    return _build_tiled_box_sched(
        pde_orbit_list1_svd_project, "k", tile_b, wg_size, val_dtype, transform_kind=transform_kind
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_b: int = 8,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_svd_reconstruct``."""
    return _build_tiled_box_sched(
        pde_orbit_list1_svd_reconstruct, "h", tile_b, wg_size, val_dtype, transform_kind=transform_kind
    )


# }}}


# {{{ Portable GPU/CPU packing, plans, and heuristic parameter selection


@dataclass(frozen=True)
class PDEList1GPUBucket:
    """One dense degree bucket of target boxes for cooperative ``__local`` GPU List 1."""

    tbox_idx_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_case_idx_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array


@dataclass(frozen=True)
class PDEList1GPUPlan:
    """Cached degree-bucketed GPU List 1 plan for ``pde_compressed_list1_local_gpu``."""

    buckets: tuple[PDEList1GPUBucket, ...]
    has_empty_boxes: bool


@dataclass(frozen=True)
class PDEList1CPUTileBucket:
    """One shared-stencil tile bucket for ``pde_compressed_list1_{cpu,gpu}_tiled``."""

    tbox_idx_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_case_idx_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array


@dataclass(frozen=True)
class PDEList1CPUPlan:
    """Cached shared-stencil box-tiled plan for ``pde_compressed_list1_{cpu,gpu}_tiled``."""

    tile_b: int
    buckets: tuple[PDEList1CPUTileBucket, ...]
    has_empty_boxes: bool
    rem_tbox_idx_dev: pyopencl.array.Array | None
    rem_csr_starts_dev: pyopencl.array.Array | None
    rem_pair_sbox_dev: pyopencl.array.Array | None
    rem_pair_case_idx_dev: pyopencl.array.Array | None
    rem_pair_scale_dev: pyopencl.array.Array | None


@dataclass(frozen=True)
class PDEList1StreamStep:
    """One conflict-free case round for double-buffered streamed List 1."""

    case_id: int
    n_pairs: int
    tbox_idx_dev: pyopencl.array.Array
    sbox_idx_dev: pyopencl.array.Array
    scale_dev: pyopencl.array.Array
    tiled_tbox_idx_dev: pyopencl.array.Array | None
    tiled_sbox_idx_dev: pyopencl.array.Array | None
    tiled_scale_dev: pyopencl.array.Array | None


@dataclass(frozen=True)
class PDEList1StreamPlan:
    """Case-grouped, conflict-free streaming List 1 plan for ``loopty.stream_batches``."""

    n_tboxes: int
    tile_b: int
    pad_rows: int
    steps: tuple[PDEList1StreamStep, ...]
    _tbox_buf: pyopencl.array.Array | None = None
    _sbox_buf: pyopencl.array.Array | None = None
    _scale_buf: pyopencl.array.Array | None = None


@dataclass(frozen=True)
class PDEList1SVDFactors:
    """Low-rank SVD factors ``T_case ≈ U_c @ V_c`` for compressed List 1 cases."""

    ranks: dict[int, int]
    factors_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    factors_dev: dict[int, tuple[pyopencl.array.Array, pyopencl.array.Array]] | None = None
    dense_case_ids: frozenset[int] = frozenset()
    n_src: int = 0
    n_tgt: int = 0
    total_dense_bytes: int = 0
    total_effective_bytes: int = 0


@dataclass(frozen=True)
class PDEList1OrbitCSRGroup:
    """One target-transform CSR group for low-launch ``pde_orbit_list1_csr``."""

    tgt_transform_id: int
    perm_idx: int
    n_pairs: int
    csr_starts_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_oid_dev: pyopencl.array.Array
    pair_bcode_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array
    pair_sbox_rows: Any
    pair_oid_rows: Any
    pair_bcode_rows: Any
    pair_scale_rows: Any


@dataclass(frozen=True)
class PDEList1OrbitStep:
    """One conflict-free case round bound to a canonical orbit and 6-bit :math:`B_d` code."""

    case_id: int
    orbit_id: int
    b_code: int
    perm_idx: int
    tgt_transform_id: int
    n_pairs: int
    tbox_idx_dev: pyopencl.array.Array
    sbox_idx_dev: pyopencl.array.Array
    scale_dev: pyopencl.array.Array
    tiled_tbox_idx_dev: pyopencl.array.Array | None
    tiled_sbox_idx_dev: pyopencl.array.Array | None
    tiled_scale_dev: pyopencl.array.Array | None


@dataclass(frozen=True)
class PDEList1OrbitPlan:
    """Orbit-grouped conflict-free List 1 execution plan ordered for L2 residency."""

    n_tboxes: int
    tile_b: int
    pad_rows: int
    steps_by_tgt_tf: tuple[tuple[int, tuple[PDEList1OrbitStep, ...]], ...]
    csr_groups: tuple[PDEList1OrbitCSRGroup, ...] = ()
    box_range_dev: pyopencl.array.Array | None = None
    _stream_plan: PDEList1StreamPlan | None = None
    _reshaped_cache: dict[
        tuple[int, int], tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array]
    ] = field(default_factory=dict, repr=False, compare=False)


def _dev_max_wg_l0(queue: cl.CommandQueue) -> int:
    dev = queue.device
    max_wg = int(getattr(dev, "max_work_group_size", 64))
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    return min(max_wg, int(wi_sizes[0])) if wi_sizes else max_wg


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL paths."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _is_wg_error(exc: cl.LogicError) -> bool:
    cl, _ = _require_pyopencl()
    return exc.code in (
        cl.status_code.INVALID_WORK_GROUP_SIZE,
        cl.status_code.INVALID_WORK_ITEM_SIZE,
    )


def _noop_marker(
    queue: cl.CommandQueue,
    target_dev: pyopencl.array.Array,
    wait_for: Sequence[cl.Event] | None,
    *arrays: Any,
) -> cl.Event:
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, *arrays, target_dev)
    evt = cl.enqueue_marker(queue, wait_for=deps or None)
    target_dev.add_event(evt)
    return evt


def _choose_svd_tile_b(
    queue: cl.CommandQueue,
    transform_kind: str,
    plan_tile_b: int,
    dtype: np.dtype[Any],
    *,
    use_tiled: bool,
) -> int:
    """Choose a zero-spill register tile width dividing *plan_tile_b* for SVD/tiled kernels.

    Enforces a ``<= 64 B`` per-thread private accumulator budget across all dtypes:
    ``float32`` stays at up to 16 (64 B), ``complex64`` / ``float64`` cap at 8 (64 B),
    and ``complex128`` caps at 4 (64 B).
    """
    tb_plan = int(plan_tile_b)
    if not use_tiled or tb_plan <= 1:
        return 1
    if transform_kind == "cpu":
        candidates: tuple[int, ...] = (4, 2, 1)
    else:
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        dt = np.dtype(dtype)
        if dt == np.dtype(np.float32):
            candidates = (16, 12, 8, 4, 2, 1)
        elif dt == np.dtype(np.complex64):
            candidates = (8, 4, 2, 1) if max_wg >= 512 else (4, 2, 1)
        elif dt == np.dtype(np.float64):
            candidates = (8, 4, 2, 1)
        else:
            # complex128 (16 B/elem): <= 4 elements = 64 B = 16 x 32-bit regs
            candidates = (4, 2, 1)
    return next((c for c in candidates if tb_plan % c == 0), 1)


def _choose_gpu_gemm_list1_params(
    queue: cl.CommandQueue,
    n_src: int,
    n_tgt: int,
    dtype: np.dtype[Any],
    *,
    allow_small_gpu: bool = False,
) -> tuple[int, int, int, int, int] | None:
    """Return ``(reg_m, wg_m, reg_n, wg_n, bk)`` for 2D ``__local`` case-GEMM, or ``None``."""
    cl, _ = _require_pyopencl()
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
    if not is_gpu:
        candidates = [(2, 8, 2, 8, 8)]
    elif dt.kind == "c":
        candidates = [(2, 16, 2, 16, 8)]
    elif max_wg >= 512:
        candidates = [(4, 16, 4, 16, 16), (2, 16, 2, 16, 16)]
    else:
        candidates = [(2, 16, 2, 16, 16)]
    for rm, wm, rn, wn, bk in candidates:
        if max_wg < wm * wn or max_l0 < wm or max_l1 < wn or int(n_tgt) < rn * wn:
            continue
        loc_bytes = (rm * wm * (bk + 1) + bk * (rn * wn + 1)) * itemsize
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
    """Return ``True`` when dense streamed/hybrid cases should use 2D ``__local`` GEMM."""
    if force_gemm:
        return True
    return int(n_src_val) * int(n_tgt_val) * int(np.dtype(dtype).itemsize) > int(
        gemm_threshold_bytes
    )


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
        n_src, n_tgt, dtype, force_gemm=force_gemm, gemm_threshold_bytes=gemm_threshold_bytes
    ):
        gemm_params = _choose_gpu_gemm_list1_params(
            queue, n_src, n_tgt, dtype, allow_small_gpu=bool(force_gemm)
        )
        if gemm_params is not None:
            return int(gemm_params[0] * gemm_params[1])
    dt = np.dtype(dtype)
    max_wg = int(getattr(queue.device, "max_work_group_size", 64))
    if dt == np.dtype(np.float32) and int(n_tgt) >= 128:
        return 16
    if max_wg >= 512 and int(n_tgt) >= 128:
        # Cap per-item private accumulators at <= 128 B on discrete GPUs so
        # 64-bit addressing stays well within the 128-reg/thread no-spill
        # budget (fp64: 16*8=128 B; c128: 8*16=128 B; c64: 12*8=96 B).
        if dt == np.dtype(np.complex128):
            return 8
        if dt == np.dtype(np.complex64):
            return 12
        return 16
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
    """Group List 1 CSR pairs by ``case_id`` into conflict-free ``Distinct`` rounds."""
    _, cla = _require_pyopencl()
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    n_tboxes_val = max(int(starts.size) - 1, 0)
    n_pairs_val = int(starts[-1]) if starts.size else 0
    if n_tboxes_val == 0 or n_pairs_val == 0:
        return PDEList1StreamPlan(n_tboxes=n_tboxes_val, tile_b=tb, pad_rows=0, steps=())

    pair_tbox = np.repeat(np.arange(n_tboxes_val, dtype=np.int32), np.diff(starts))
    sbox_h = np.asarray(pair_sbox_host[:n_pairs_val], dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host[:n_pairs_val], dtype=np.int32)
    scale_h = np.asarray(pair_scale_host[:n_pairs_val])

    order = np.argsort(cid_h, kind="stable")
    cids_s, tbox_s, sbox_s, scale_s = cid_h[order], pair_tbox[order], sbox_h[order], scale_h[order]
    bounds = np.concatenate(([0], np.flatnonzero(np.diff(cids_s)) + 1, [n_pairs_val]))

    raw_steps: list[tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    pad_rows = 0
    for i in range(bounds.size - 1):
        a, b = int(bounds[i]), int(bounds[i + 1])
        cid = int(cids_s[a])
        tb_c, sb_c, sc_c = tbox_s[a:b], sbox_s[a:b], scale_s[a:b]
        if tb_c.size <= 1 or bool(np.all(tb_c[1:] != tb_c[:-1])):
            rounds = [(tb_c, sb_c, sc_c)]
        else:
            run_starts = np.concatenate(([0], np.flatnonzero(tb_c[1:] != tb_c[:-1]) + 1))
            run_lens = np.diff(np.concatenate((run_starts, [tb_c.size])))
            occ = np.arange(tb_c.size, dtype=np.int64) - run_starts[np.repeat(np.arange(run_starts.size, dtype=np.int64), run_lens)]
            rounds = [(tb_c[occ == r], sb_c[occ == r], sc_c[occ == r]) for r in range(int(occ.max()) + 1)]

        for tb_r, sb_r, sc_r in rounds:
            n_r = int(tb_r.size)
            n_alloc = ((n_r + tb - 1) // tb) * tb if tb > 1 else n_r
            n_pad = n_alloc - n_r
            tb_use, sb_use, sc_use = tb_r, sb_r, sc_r
            if n_pad > 0:
                pad_rows = max(pad_rows, n_pad)
                tb_use = np.concatenate((tb_r, np.arange(n_tboxes_val, n_tboxes_val + n_pad, dtype=np.int32)))
                sb_use = np.concatenate((sb_r, np.zeros(n_pad, dtype=np.int32)))
                sc_use = np.concatenate((sc_r, np.zeros(n_pad, dtype=scale_h.dtype)))
            raw_steps.append((cid, n_r, n_alloc, tb_use, sb_use, sc_use))

    tbox_buf = cla.to_device(queue, np.ascontiguousarray(np.concatenate([s[3] for s in raw_steps]), dtype=np.int32))
    sbox_buf = cla.to_device(queue, np.ascontiguousarray(np.concatenate([s[4] for s in raw_steps]), dtype=np.int32))
    scale_buf = cla.to_device(queue, np.ascontiguousarray(np.concatenate([s[5] for s in raw_steps]), dtype=scale_h.dtype))

    steps: list[PDEList1StreamStep] = []
    off = 0
    for cid, n_r, n_alloc, _, _, _ in raw_steps:
        n_g_val = n_alloc // tb
        steps.append(
            PDEList1StreamStep(
                case_id=cid,
                n_pairs=n_r,
                tbox_idx_dev=tbox_buf[off : off + n_r],
                sbox_idx_dev=sbox_buf[off : off + n_r],
                scale_dev=scale_buf[off : off + n_r],
                tiled_tbox_idx_dev=tbox_buf[off : off + n_alloc].reshape(n_g_val, tb) if tb > 1 else None,
                tiled_sbox_idx_dev=sbox_buf[off : off + n_alloc].reshape(n_g_val, tb) if tb > 1 else None,
                tiled_scale_dev=scale_buf[off : off + n_alloc].reshape(n_g_val, tb) if tb > 1 else None,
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
    queue: cl.CommandQueue, n_src: int, n_tgt: int, itemsize: int
) -> tuple[int, int, int] | None:
    """Choose portable ``(n_src_cap, n_tgt_cap, wg_size)`` respecting device limits."""
    if int(n_src) > 144 or int(n_tgt) > 64:
        return None
    max_wg = _dev_max_wg_l0(queue)
    local_mem = int(queue.device.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None
    wg = max(min(32, 1 << (max_wg.bit_length() - 1)), 1)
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

    Enforces a dtype-aware ``<= 64 B`` private accumulator budget
    (``sub_b * tile_h * itemsize <= _OUTER_ACC_BUDGET_BYTES``) so ``float64``
    uses ``(4, 2)`` (8 doubles = 64 B) and ``complex128`` uses ``(2, 2)``
    (4 complex128s = 64 B), preventing local-memory register spills on GPUs
    while keeping ``float32`` / ``complex64`` on single-launch high-occupancy
    tiling. On discrete GPUs (``max_wg >= 512``), promotes ``wg_h`` to 64
    (2 warps/CTA) whenever ``n_col`` leaves ``<= 12.5%`` remainder tail.
    """
    tb_plan, nc = int(plan_tile_b), int(n_col)
    max_wg_l0 = _dev_max_wg_l0(queue)
    if tb_plan < 2 or nc < 64 or max_wg_l0 < 32:
        return None
    dt = np.dtype(dtype)
    if dt not in (np.dtype(np.float64), np.dtype(np.complex128)):
        return None

    is_c128 = dt == np.dtype(np.complex128)
    wg_h_val = (
        64
        if (max_wg_l0 >= 512 and nc >= 128 and (nc % 128) * 8 <= nc)
        else 32
    )
    if mode == "resident":
        if is_c128:
            if nc < 400:
                return None
            cands: tuple[tuple[int, int], ...] = ((2, 2),)
        elif nc >= 128:
            cands = ((4, 2),)
        else:
            return None
    elif mode == "stream":
        if nc < 256 and not (nc >= 128 and nc % 64 == 0):
            return None
        cands = ((2, 2),) if is_c128 else ((4, 2),)
    elif mode in ("svd_proj", "svd_recon"):
        bn_svd = 2 * wg_h_val
        rem_svd = nc % bn_svd
        if mode == "svd_proj":
            if nc < 2 * 64 or (rem_svd != 0 and rem_svd * 5 > nc):
                if wg_h_val == 64:
                    wg_h_val = 32
                    bn_svd = 64
                    rem_svd = nc % bn_svd
                if nc < 2 * bn_svd or (rem_svd != 0 and rem_svd * 5 > nc):
                    return None
        else:
            min_recon = 256 if is_c128 else 512
            if (nc < min_recon and not (nc >= 256 and rem_svd == 0)) or (
                rem_svd != 0 and rem_svd * 5 > nc
            ):
                if wg_h_val == 64:
                    wg_h_val = 32
                    bn_svd = 64
                    rem_svd = nc % bn_svd
                if (nc < min_recon and not (nc >= 256 and rem_svd == 0)) or (
                    rem_svd != 0 and rem_svd * 5 > nc
                ):
                    return None
        cands = ((2, 2),) if is_c128 else ((4, 2),)
    else:
        raise ValueError(f"unknown outer-product mode: {mode!r}")

    itemsize = int(dt.itemsize)
    for sub_b, th in cands:
        if (
            tb_plan % sub_b == 0
            and sub_b * th * itemsize <= _OUTER_ACC_BUDGET_BYTES
            and nc >= th * wg_h_val
        ):
            return (sub_b, th, wg_h_val)
    return None


def _choose_gpu_tiled_list1_wg(queue: cl.CommandQueue, n_tgt: int) -> int:
    """Choose portable 1D work-group size along ``h`` for tiled GPU List 1."""
    max_wg = _dev_max_wg_l0(queue)
    if max_wg < 1:
        return 1
    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    target_wg = 128 if (max_wg >= 512 and int(n_tgt) >= 128) else (64 if int(n_tgt) >= 64 else 32)
    return max(min(target_wg, max_wg_pow2), 1)


def build_pde_list1_gpu_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
) -> PDEList1GPUPlan:
    """Pack CSR List 1 pairs into vectorized degree buckets on *queue*."""
    _, cla = _require_pyopencl()
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    has_empty = bool(np.any(counts == 0))
    if not np.any(counts > 0):
        return PDEList1GPUPlan(buckets=(), has_empty_boxes=has_empty)
    buckets = [
        PDEList1GPUBucket(
            tbox_idx_dev=cla.to_device(queue, np.ascontiguousarray(rows, dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, sbox_2d),
            pair_case_idx_dev=cla.to_device(queue, cid_2d),
            pair_scale_dev=cla.to_device(queue, scale_2d),
        )
        for rows, (sbox_2d, cid_2d, scale_2d) in iter_csr_degree_buckets(
            starts,
            (
                np.asarray(pair_sbox_host, dtype=np.int32),
                np.asarray(pair_case_idx_host, dtype=np.int32),
                np.asarray(pair_scale_host),
            ),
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
    """Pack CSR List 1 pairs into shared-stencil ``tile_b``-box buckets."""
    _, cla = _require_pyopencl()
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

    for deg_i in map(int, np.unique(counts[counts > 0]).tolist()):
        rows = np.flatnonzero(counts == deg_i)
        if rows.size < tb:
            rem_rows_list.append(rows)
            continue
        gather = starts[rows][:, None] + np.arange(deg_i, dtype=np.int64)[None, :]
        cids_2d = cid_h[gather]
        if bool(np.all(cids_2d == cids_2d[0:1])):
            groups = [(rows, cids_2d[0])]
        else:
            uniq_cids, inv = np.unique(cids_2d, axis=0, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            inv_s, rows_s = inv[order], rows[order]
            grp_bounds = np.concatenate(([0], np.flatnonzero(np.diff(inv_s)) + 1, [rows_s.size]))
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
            buckets.append(
                PDEList1CPUTileBucket(
                    tbox_idx_dev=cla.to_device(queue, np.ascontiguousarray(used.reshape(n_g_val, tb), dtype=np.int32)),
                    pair_sbox_dev=cla.to_device(queue, np.ascontiguousarray(sbox_h[g_idx].reshape(n_g_val, tb, deg_i).transpose(0, 2, 1), dtype=np.int32)),
                    pair_case_idx_dev=cla.to_device(queue, np.ascontiguousarray(case_seq, dtype=np.int32)),
                    pair_scale_dev=cla.to_device(queue, np.ascontiguousarray(scale_h[g_idx].reshape(n_g_val, tb, deg_i).transpose(0, 2, 1))),
                )
            )
            tiled_pairs += n_g_val * tb * deg_i

    if not buckets or tiled_pairs * 2 < total_pairs:
        return None

    rem_tbox_dev = rem_starts_dev = rem_sbox_dev = rem_cid_dev = rem_scale_dev = None
    if rem_rows_list:
        rem_rows = np.concatenate(rem_rows_list)
        rem_starts_i64 = np.zeros(rem_rows.size + 1, dtype=np.int64)
        np.cumsum(counts[rem_rows].astype(np.int64, copy=False), out=rem_starts_i64[1:])
        rem_starts = _compact_index_array(rem_starts_i64)
        rem_flat = np.concatenate([np.arange(starts[r], starts[r + 1], dtype=np.int64) for r in rem_rows])
        rem_tbox_dev = cla.to_device(queue, np.ascontiguousarray(rem_rows, dtype=np.int32))
        rem_starts_dev = cla.to_device(queue, rem_starts)
        rem_sbox_dev = cla.to_device(queue, np.ascontiguousarray(sbox_h[rem_flat], dtype=np.int32))
        rem_cid_dev = cla.to_device(queue, np.ascontiguousarray(cid_h[rem_flat], dtype=np.int32))
        rem_scale_dev = cla.to_device(queue, np.ascontiguousarray(scale_h[rem_flat]))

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
    csr_starts_dev: pyopencl.array.Array,
    sbox_vals: pyopencl.array.Array,
    cid_vals: pyopencl.array.Array,
    scale_vals: pyopencl.array.Array,
    n_pairs: int,
    wait_for: Sequence[cl.Event] | None = None,
) -> PDEList1GPUPlan:
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, csr_starts_dev, sbox_vals, cid_vals, scale_vals)
    if deps:
        cl.wait_for_events(deps)
    starts_h = np.empty(0, dtype=np.int32) if int(csr_starts_dev.size) == 0 else csr_starts_dev.get(queue=queue)
    if int(n_pairs) == 0 or int(sbox_vals.size) == 0:
        sbox_h = cid_h = np.empty(0, dtype=np.int32)
        scale_h = np.empty(0, dtype=scale_vals.dtype)
    else:
        sbox_h, cid_h, scale_h = sbox_vals.get(queue=queue), cid_vals.get(queue=queue), scale_vals.get(queue=queue)
    return build_pde_list1_gpu_plan(queue, starts_h, sbox_h, cid_h, scale_h)


# }}}


# {{{ Runtime launch wrappers & unified List 1 dispatch engine


def run_extract_modes(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    mode_idx_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    box_scale_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_extract_modes`` (or ``pde_extract_modes_box_scale``) on *queue*."""
    sched_fn = pde_extract_modes_box_scale_schedule if box_scale_dev is not None else pde_extract_modes_schedule
    sched = specialize_schedule(
        select_2d_schedule(sched_fn, queue, transform, int(out_dev.shape[1]), int(out_dev.shape[0])),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    extra = {"box_scale": box_scale_dev} if box_scale_dev is not None else {}
    return sched.launch(
        queue, wait_for=wait_for, checking_once=("mode_idx",), auto_events=True,
        n_q=int(x_dev.shape[1]), n_modes=int(out_dev.shape[1]),
        x=x_dev, mode_idx=mode_idx_dev, out=out_dev, **extra,
    )


def run_verify_canonical_weights(
    queue: cl.CommandQueue,
    src_w_dev: pyopencl.array.Array,
    src_f_dev: pyopencl.array.Array,
    box_gidx_dev: pyopencl.array.Array,
    inv_w_unit_dev: pyopencl.array.Array,
    inv_box_vol_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[float, float]:
    """Return ``(diff_max, ref_max)`` verifying ``src_w == src_f * w`` with O(1) temp memory."""
    _, cla = _require_pyopencl()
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
            pde_verify_canonical_weights_schedule("cpu", n_slots=n_slots_val, is_complex=is_complex),
            ("T_val", val_dt),
        )
    else:
        max_wg_pow2 = 1 << (max(_dev_max_wg_l0(queue), 1).bit_length() - 1)
        lane_cap = min(max(wg, 32), max_wg_pow2, 64, n_q_val)
        n_slots_val = next(s for s in (256, 64, 16, 4, 1) if s <= n_act)
        n_lanes_val = next(ls for ls in (64, 32, 16, 4, 1) if ls <= lane_cap)
        sched = specialize_schedule(
            pde_verify_canonical_weights_schedule("gpu", n_lanes_val, n_slots=n_slots_val, is_complex=is_complex),
            ("T_val", val_dt),
        )

    b_windows = [(0, n_act // n_slots_val)] + ([(n_act - n_slots_val, 1)] if n_act % n_slots_val else [])
    t_windows = [(0, n_q_val // n_lanes_val)] + ([(n_q_val - n_lanes_val, 1)] if n_q_val % n_lanes_val else [])
    slot_diff = cla.empty(queue, (n_slots_val, n_lanes_val), dtype=np.float64, allocator=allocator)
    slot_ref = cla.empty(queue, (n_slots_val, n_lanes_val), dtype=np.float64, allocator=allocator)
    diff_max = ref_max = 0.0
    cur_wait = wait_for
    for b_off_val, n_b_it in b_windows:
        for t_off_val, n_t_it in t_windows:
            evt = sched.launch(
                queue, wait_for=cur_wait, checking_once=("box_gidx",), auto_events=True,
                n_q=n_q_val,
                n_b_iters=n_b_it, n_t_iters=n_t_it, b_off=b_off_val, t_off=t_off_val,
                src_w=src_w_dev, src_f=src_f_dev, box_gidx=box_gidx_dev,
                inv_w_unit=inv_w_unit_dev, inv_box_vol=inv_box_vol_dev,
                slot_diff=slot_diff, slot_ref=slot_ref,
            )
            evt.wait()
            diff_max = max(diff_max, float(np.max(slot_diff.get(queue=queue))))
            ref_max = max(ref_max, float(np.max(slot_ref.get(queue=queue))))
            cur_wait = None
    del slot_diff, slot_ref
    return diff_max, ref_max


def run_box_disp_mass(
    queue: cl.CommandQueue,
    src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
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
        queue, wait_for=wait_for, auto_events=True,
        n_src=int(src_act_dev.shape[1]),
        src_act=src_act_dev, disp_w_src=disp_w_src_dev, box_scale=box_scale_dev, out=out_dev,
    )


def run_parity_matvec(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    pmat: _ParitySparseMatrixDev,
    out_dev: pyopencl.array.Array,
    *,
    src_idx_dev: pyopencl.array.Array,
    dst_idx_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array | None = None,
    out_scale_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch the appropriate parity-blocked CSR matvec (or GPU block-GEMM) on *queue*."""
    if box_scale_dev is not None and out_scale_dev is not None:
        raise ValueError("box_scale_dev and out_scale_dev cannot both be set")
    if box_scale_dev is not None and accumulate:
        raise ValueError("box_scale_dev with accumulate=True is not supported")

    n_out_val = int(pmat.n_out)
    n_boxes_val = int(src_idx_dev.size)
    val_dt, out_dt = np.dtype(x_dev.dtype), np.dtype(out_dev.dtype)

    kind, _ = resolve_transform_kind(queue, transform)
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
        max_wg = int(getattr(queue.device, "max_work_group_size", 64))
        max_l0 = _dev_max_wg_l0(queue)
        if val_dt == np.dtype(np.float32) and max_wg >= 512:
            pref_tb = 16
        elif val_dt.itemsize <= 8:
            pref_tb = 8
        else:
            pref_tb = 4
        tb = (
            pref_tb
            if n_boxes_val >= pref_tb
            else (8 if (pref_tb >= 8 and n_boxes_val >= 8) else (4 if n_boxes_val >= 4 else 0))
        )
        wg_r = min(max_wg, max_l0, 64, max(16, next_pow2_at_least(int(pmat.n_block_rows))))
        if tb > 0 and wg_r >= 16 and (wg_r & (wg_r - 1)) == 0:
            n_g_val = n_boxes_val // tb
            n_full = n_g_val * tb
            out_3d = out_dev.reshape(int(out_dev.shape[0]), pmat.n_par_blocks, pmat.n_block_rows)
            src_g = (src_idx_dev if n_full == n_boxes_val else src_idx_dev[:n_full]).reshape(n_g_val, tb)
            dst_g = (dst_idx_dev if n_full == n_boxes_val else dst_idx_dev[:n_full]).reshape(n_g_val, tb)
            if box_scale_dev is not None:
                bs_g = (box_scale_dev if n_full == n_boxes_val else box_scale_dev[:n_full]).reshape(n_g_val, tb)
                sched = specialize_schedule(
                    pde_parity_block_gemm_box_scale_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt), ("T_out", out_dt),
                )
                extra_blk: dict[str, Any] = {"box_scale": bs_g}
            else:
                sched = specialize_schedule(
                    pde_parity_block_gemm_gpu_schedule(tb, wg_r),
                    ("T_val", val_dt), ("T_out", out_dt), ("accumulate", bool(accumulate)),
                )
                extra_blk = {}
            evt = sched.launch(
                queue, wait_for=wait_for, checking_once=("col_idx", "src_idx", "dst_idx"),
                auto_events=True,
                n_in=int(x_dev.shape[1]),
                n_par=int(pmat.n_par_blocks),
                n_oct=int(pmat.n_block_rows),
                x=x_dev, mat_T=pmat.block_mat_t_dev,
                col_idx=pmat.block_col_idx_dev, src_idx=src_g, dst_idx=dst_g, out=out_3d, **extra_blk,
            )
            if n_full == n_boxes_val:
                out_dev.add_event(evt)
                return evt
            wait_for = [evt]
            src_idx_dev, dst_idx_dev = src_idx_dev[n_full:], dst_idx_dev[n_full:]
            if box_scale_dev is not None:
                box_scale_dev = box_scale_dev[n_full:]
            n_boxes_val = int(src_idx_dev.size)

    rows_pair = getattr(pmat, "_cached_csr_rows", None)
    if rows_pair is None:
        rows_pair = (
            Rows(pmat.mat_vals_dev, offsets=pmat.row_starts_dev),
            Rows(pmat.col_idx_dev, offsets=pmat.row_starts_dev),
        )
        object.__setattr__(pmat, "_cached_csr_rows", rows_pair)
    mat_vals, col_idx = rows_pair
    spec_args: list[tuple[str, Any]] = [("T_val", val_dt), ("T_out", out_dt)]
    extra_kw: dict[str, Any] = {}
    if box_scale_dev is not None:
        sched_fn = pde_parity_matvec_box_scale_schedule
        extra_kw["box_scale"] = box_scale_dev
    elif out_scale_dev is not None:
        sched_fn = pde_parity_matvec_out_scale_schedule
        spec_args.append(("accumulate", bool(accumulate)))
        extra_kw["out_scale"] = out_scale_dev
    else:
        sched_fn = pde_parity_matvec_schedule
        spec_args.append(("accumulate", bool(accumulate)))

    sched = specialize_schedule(
        select_2d_schedule(sched_fn, queue, transform, n_out_val, n_boxes_val),
        *spec_args,
    )
    return sched.launch(
        queue, wait_for=wait_for, checking_once=("mat_vals", "col_idx", "src_idx", "dst_idx"),
        auto_events=True,
        n_in=int(x_dev.shape[1]), n_out=n_out_val,
        x=x_dev, mat_vals=mat_vals, col_idx=col_idx,
        src_idx=src_idx_dev, dst_idx=dst_idx_dev, out=out_dev, **extra_kw,
    )


def run_octant_butterfly_scatter(
    queue: cl.CommandQueue,
    y_oct_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta,
    tgt_gidx_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array,
    *,
    accumulate: bool,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter`` on *queue*."""
    n_boxes_val = int(y_oct_dev.shape[0])
    val_dt, out_dt = np.dtype(y_oct_dev.dtype), np.dtype(pot_dev.dtype)
    par_signs_dev = oct_meta.node_par_signs_dev
    if np.dtype(par_signs_dev.dtype) != val_dt:
        par_signs_dev = par_signs_dev.with_queue(queue).astype(val_dt, queue=queue)
    sched = specialize_schedule(
        select_2d_schedule(pde_octant_butterfly_scatter_schedule, queue, transform, int(oct_meta.n_q), n_boxes_val),
        ("T_val", val_dt), ("T_out", out_dt), ("accumulate", bool(accumulate)),
    )
    return sched.launch(
        queue, wait_for=wait_for, checking_once=("node_oct_idx", "tgt_gidx"), auto_events=True,
        n_q=int(oct_meta.n_q), n_par=int(oct_meta.n_par), n_oct=int(oct_meta.n_oct),
        y_oct=y_oct_dev.reshape(n_boxes_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev, node_par_signs=par_signs_dev,
        tgt_gidx=tgt_gidx_dev, pot=pot_dev,
    )


def _zero_device_buffer(
    queue: cl.CommandQueue,
    arr: pyopencl.array.Array,
    wait_for: Sequence[cl.Event] | None,
    *,
    transform: str = "auto",
) -> cl.Event:
    cl, _ = _require_pyopencl()
    deps = collect_events(wait_for, arr) or None
    if arr.flags.c_contiguous:
        evt = cl.enqueue_fill_buffer(
            queue, arr.base_data, np.uint8(0), int(getattr(arr, "offset", 0)), int(arr.nbytes), wait_for=deps
        )
        arr.add_event(evt)
        return evt
    sched = specialize_schedule(
        select_2d_schedule(pde_zero_2d_schedule, queue, transform, int(arr.shape[1]), int(arr.shape[0])),
        ("T_val", np.dtype(arr.dtype)),
    )
    return sched.launch(
        queue, wait_for=deps, auto_events=True, n_tgt=int(arr.shape[1]), out=arr
    )


def _maybe_add_disp_mass(
    queue: cl.CommandQueue,
    u_H_dev: pyopencl.array.Array,
    n_tboxes_val: int,
    box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None,
    n_pairs: int,
    transform: str,
    evt: cl.Event,
) -> cl.Event:
    u_H_dev.add_event(evt)
    if box_disp_mass_dev is None or n_pairs <= 0:
        return evt
    assert csr_starts_dev is not None and pair_sbox_dev is not None
    disp_sched = specialize_schedule(
        select_1d_schedule(pde_compressed_list1_add_disp_schedule, queue, transform),
        ("T_val", np.dtype(u_H_dev.dtype)),
    )
    evt = disp_sched.launch(
        queue, wait_for=[evt], checking_once=("pair_sbox",), auto_events=True,
        pair_sbox=Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev),
        box_disp_mass=box_disp_mass_dev,
        u_H_col0=u_H_dev[:n_tboxes_val, 0],
    )
    u_H_dev.add_event(evt)
    return evt


class _StreamOuterRunner:
    """2D outer-product + optional tail single-case launcher for ``stream_batches`` or resident loops."""

    def __init__(self, outer_sched: Schedule, tail_sched: Schedule | None, n_gh: int, h_main: int, h_rem: int) -> None:
        self.outer_sched = outer_sched
        self.tail_sched = tail_sched
        self.n_gh, self.h_main, self.h_rem = int(n_gh), int(h_main), int(h_rem)

    def launch(
        self,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        src_l2: pyopencl.array.Array,
        T_case: pyopencl.array.Array,
        tbox_idx: pyopencl.array.Array,
        sbox_idx: pyopencl.array.Array,
        scale: pyopencl.array.Array,
        u_H: pyopencl.array.Array,
    ) -> cl.Event:
        has_tail = self.tail_sched is not None and self.h_rem > 0
        n_src_v, n_tgt_v = int(src_l2.shape[1]), int(u_H.shape[1])
        evt = self.outer_sched.launch(
            queue, wait_for=wait_for, checking_once=checking_once,
            auto_events=(auto_events and not has_tail), n_src=n_src_v, n_tgt=n_tgt_v, n_gh=self.n_gh,
            src_l2=src_l2, T_case=T_case, tbox_idx=tbox_idx, sbox_idx=sbox_idx, scale=scale, u_H=u_H,
        )
        if has_tail:
            assert self.tail_sched is not None
            evt = self.tail_sched.launch(
                queue, wait_for=[evt], checking_once=checking_once, auto_events=auto_events,
                n_src=n_src_v, n_tgt=n_tgt_v,
                n_h=self.h_rem, t_h_offset=self.h_main, u_h_offset=self.h_main,
                src_l2=src_l2, T_case=T_case, tbox_idx=tbox_idx, sbox_idx=sbox_idx, scale=scale, u_H=u_H,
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
        self.proj_sched, self.recon_sched, self.tile_b = proj_sched, recon_sched, int(tile_b)
        self.proj_outer_sched, self.proj_tail_sched, self.proj_bn = proj_outer_sched, proj_tail_sched, int(proj_bn)
        self.recon_outer_sched, self.recon_tail_sched, self.recon_bn = recon_outer_sched, recon_tail_sched, int(recon_bn)

    def launch(
        self,
        queue: cl.CommandQueue,
        *,
        wait_for: Sequence[cl.Event] | None = None,
        checking_once: Sequence[str] = (),
        auto_events: bool = True,
        src_l2: pyopencl.array.Array,
        U_case: pyopencl.array.Array,
        V_case: pyopencl.array.Array,
        sbox_idx: pyopencl.array.Array,
        scale: pyopencl.array.Array,
        tbox_idx: pyopencl.array.Array,
        u_H: pyopencl.array.Array,
        tmp_buf: pyopencl.array.Array,
    ) -> cl.Event:
        n_g_step, rank_step, n_tgt_step = int(sbox_idx.shape[0]), int(U_case.shape[1]), int(u_H.shape[1])
        n_src_step = int(src_l2.shape[1])
        tmp_view = tmp_buf[: n_g_step * self.tile_b * rank_step].reshape(n_g_step, self.tile_b, rank_step)
        proj_check = tuple(a for a in checking_once if a == "sbox_idx")
        recon_check = tuple(a for a in checking_once if a == "tbox_idx")

        proj_base = {
            "n_src": n_src_step,
            "n_rank": rank_step,
            "src_l2": src_l2,
            "U_case": U_case,
            "sbox_idx": sbox_idx,
            "scale": scale,
            "tmp": tmp_view,
        }
        if (
            self.proj_outer_sched is not None
            and self.proj_bn > 0
            and rank_step >= 2 * self.proj_bn
            and (rank_step % self.proj_bn == 0 or (rank_step % self.proj_bn) * 5 <= rank_step)
        ):
            n_gk = rank_step // self.proj_bn
            k_main, k_rem = n_gk * self.proj_bn, rank_step - n_gk * self.proj_bn
            evt1 = self.proj_outer_sched.launch(
                queue, wait_for=wait_for, checking_once=proj_check, auto_events=False, n_gk=n_gk, **proj_base
            )
            if k_rem > 0:
                assert self.proj_tail_sched is not None
                evt1 = self.proj_tail_sched.launch(
                    queue, wait_for=[evt1], checking_once=proj_check, auto_events=False,
                    n_k=k_rem, k_offset=k_main, **proj_base,
                )
        else:
            evt1 = self.proj_sched.launch(
                queue, wait_for=wait_for, checking_once=proj_check, auto_events=False, **proj_base
            )

        recon_base = {
            "n_rank": rank_step,
            "n_tgt": n_tgt_step,
            "tmp": tmp_view,
            "V_case": V_case,
            "tbox_idx": tbox_idx,
            "u_H": u_H,
        }
        if self.recon_outer_sched is not None and self.recon_bn > 0 and n_tgt_step >= self.recon_bn:
            n_gh = n_tgt_step // self.recon_bn
            h_main, h_rem = n_gh * self.recon_bn, n_tgt_step - n_gh * self.recon_bn
            evt2 = self.recon_outer_sched.launch(
                queue, wait_for=[evt1], checking_once=recon_check,
                auto_events=(auto_events and h_rem == 0), n_gh=n_gh, **recon_base,
            )
            if h_rem > 0:
                assert self.recon_tail_sched is not None
                evt2 = self.recon_tail_sched.launch(
                    queue, wait_for=[evt2], checking_once=recon_check, auto_events=auto_events,
                    n_h=h_rem, h_offset=h_main, **recon_base,
                )
            return evt2

        return self.recon_sched.launch(
            queue, wait_for=[evt1], checking_once=recon_check, auto_events=auto_events, **recon_base
        )


def _tiled_step_kwargs(
    steps: Sequence[PDEList1StreamStep],
    shape: tuple[int, ...],
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for step in steps:
        assert step.tiled_tbox_idx_dev is not None
        assert step.tiled_sbox_idx_dev is not None
        assert step.tiled_scale_dev is not None
        kw: dict[str, Any] = {
            "tbox_idx": step.tiled_tbox_idx_dev.reshape(*shape),
            "sbox_idx": step.tiled_sbox_idx_dev.reshape(*shape),
            "scale": step.tiled_scale_dev.reshape(*shape),
        }
        if extra:
            kw.update(extra)
        out.append(kw)
    return out


def run_svd_list1_steps(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    svd_factors: PDEList1SVDFactors,
    stream_plan: PDEList1StreamPlan,
    steps: Sequence[PDEList1StreamStep],
    u_H_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    slots: int = 2,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Accumulate low-rank SVD List 1 *steps* into ``u_H_dev`` (resident or streamed)."""
    cl, cla = _require_pyopencl()
    active_steps = tuple(s for s in steps if int(svd_factors.ranks.get(s.case_id, 0)) > 0)
    if not active_steps or u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev)

    val_dt = np.dtype(u_H_dev.dtype)
    n_tgt_val = int(u_H_dev.shape[1])
    kind, _ = resolve_transform_kind(queue, transform)
    use_pinned = bool(queue.device.type & cl.device_type.GPU)
    use_tiled = (
        stream_plan.tile_b > 1
        and all(s.tiled_tbox_idx_dev is not None for s in active_steps)
        and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
    )
    svd_tb = _choose_svd_tile_b(queue, kind, stream_plan.tile_b, val_dt, use_tiled=use_tiled)
    max_rank = max(int(svd_factors.ranks[s.case_id]) for s in active_steps)

    proj_outer_params = recon_outer_params = None
    if kind == "gpu" and use_tiled:
        recon_outer_params = _choose_gpu_outer_product_params(queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="svd_recon")
        proj_outer_params = _choose_gpu_outer_product_params(queue, stream_plan.tile_b, max_rank, val_dt, mode="svd_proj")
        if recon_outer_params is not None:
            svd_tb = recon_outer_params[0]
        elif proj_outer_params is not None:
            svd_tb = proj_outer_params[0]

    u_h_use = u_H_dev if svd_tb > 1 else u_H_dev[: stream_plan.n_tboxes]
    max_rows = max(
        int(s.tiled_tbox_idx_dev.size) if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None) else int(s.n_pairs)
        for s in active_steps
    )
    tmp_buf = cla.empty(queue, (max_rows * max_rank,), dtype=val_dt, allocator=allocator)

    proj_outer_sched = proj_tail_sched = recon_outer_sched = recon_tail_sched = None
    proj_bn = recon_bn = 0
    if kind == "cpu":
        proj_sched = pde_list1_svd_project_schedule("cpu", svd_tb, val_dtype=val_dt)
        recon_sched = pde_list1_svd_reconstruct_schedule("cpu", svd_tb, val_dtype=val_dt)
    else:
        wg_proj = _choose_gpu_tiled_list1_wg(queue, max_rank)
        wg_recon = _choose_gpu_tiled_list1_wg(queue, n_tgt_val)
        proj_sched = pde_list1_svd_project_schedule("gpu", svd_tb, wg_proj, val_dtype=val_dt)
        recon_sched = pde_list1_svd_reconstruct_schedule("gpu", svd_tb, wg_recon, val_dtype=val_dt)
        if (
            svd_tb > 1
            and val_dt in (np.dtype(np.float64), np.dtype(np.complex128))
            and svd_tb * 2 * val_dt.itemsize <= _OUTER_ACC_BUDGET_BYTES
            and (proj_outer_params is not None or recon_outer_params is not None)
        ):
            if proj_outer_params is not None:
                _, op_th, op_wg = proj_outer_params
            else:
                op_th, op_wg = 2, 32
            if proj_outer_params is not None or any(
                (r := int(svd_factors.ranks[s.case_id])) >= 2 * op_th * op_wg
                and (r % (op_th * op_wg) == 0 or (r % (op_th * op_wg)) * 5 <= r)
                for s in active_steps
            ):
                proj_outer_sched = pde_list1_svd_project_outer_gpu_schedule(svd_tb, op_th, op_wg, val_dtype=val_dt)
                proj_tail_sched = pde_list1_svd_project_tail_gpu_schedule(svd_tb, wg_proj, val_dtype=val_dt)
                proj_bn = op_th * op_wg
            if recon_outer_params is not None:
                _, r_th, r_wg = recon_outer_params
                recon_outer_sched = pde_list1_svd_reconstruct_outer_gpu_schedule(svd_tb, r_th, r_wg, val_dtype=val_dt)
                recon_tail_sched = pde_list1_svd_reconstruct_tail_gpu_schedule(svd_tb, wg_recon, val_dtype=val_dt)
                recon_bn = r_th * r_wg

    runner = _SVDTwoStageRunner(
        proj_sched, recon_sched, svd_tb,
        proj_outer_sched=proj_outer_sched, proj_tail_sched=proj_tail_sched, proj_bn=proj_bn,
        recon_outer_sched=recon_outer_sched, recon_tail_sched=recon_tail_sched, recon_bn=recon_bn,
    )
    step_kw = (
        _tiled_step_kwargs(active_steps, (-1, svd_tb))
        if svd_tb > 1
        else [
            {
                "tbox_idx": s.tbox_idx_dev.reshape(s.n_pairs, 1),
                "sbox_idx": s.sbox_idx_dev.reshape(s.n_pairs, 1),
                "scale": s.scale_dev.reshape(s.n_pairs, 1),
            }
            for s in active_steps
        ]
    )

    if svd_factors.factors_dev is not None:
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt: cl.Event | None = None
        last_idx = len(active_steps) - 1
        for i, (step, skw) in enumerate(zip(active_steps, step_kw, strict=True)):
            u_dev, v_dev = svd_factors.factors_dev[step.case_id]
            evt = runner.launch(
                queue, wait_for=cur_wait, checking_once=("sbox_idx", "tbox_idx"),
                auto_events=(i == last_idx), src_l2=src_l2_dev, U_case=u_dev, V_case=v_dev,
                u_H=u_h_use, tmp_buf=tmp_buf, **skw,
            )
            cur_wait = [evt]
        assert evt is not None
    else:
        assert svd_factors.factors_host is not None
        batches = [
            {"U_case": svd_factors.factors_host[s.case_id][0], "V_case": svd_factors.factors_host[s.case_id][1]}
            for s in active_steps
        ]
        evt = stream_batches(
            runner, queue, batches,
            fixed_kwargs={"src_l2": src_l2_dev, "u_H": u_h_use, "tmp_buf": tmp_buf},
            step_kwargs=step_kw, checking_once=("sbox_idx", "tbox_idx"),
            wait_for=wait_for, slots=slots, pinned=use_pinned,
        )

    tmp_buf.add_event(evt)
    u_H_dev.add_event(evt)
    del tmp_buf
    return evt


def _run_case_grouped_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    dispatch_dense: Callable[[Any, Sequence[PDEList1StreamStep], list[dict[str, Any]], dict[str, Any], cl.Event, int | None], cl.Event],
    *,
    resident_tail_offset: bool,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    slots: int = 2,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allow_gemm: bool = True,
    allow_outer: bool = True,
    gemm_only: bool = False,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
    extra_noop_arrays: tuple[Any, ...] = (),
) -> cl.Event:
    """Shared parameterized case-grouped List 1 dispatch engine (streamed, resident, hybrid, fp16)."""
    cl, _ = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev, *extra_noop_arrays)

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not stream_plan.steps:
        return evt

    svd_ranks = svd_factors.ranks if svd_factors is not None else {}
    dense_steps = tuple(s for s in stream_plan.steps if s.case_id not in svd_ranks)
    svd_steps = tuple(s for s in stream_plan.steps if s.case_id in svd_ranks)

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val, n_tgt_val = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

    if dense_steps:
        fixed_kw = {"src_l2": src_l2_dev, "u_H": u_H_dev}
        fixed_kw_strided = {
            "n_src": n_src_val,
            "n_tgt": n_tgt_val,
            "src_l2": src_l2_dev,
            "u_H": u_H_dev,
        }
        use_tiled_gpu = (
            kind == "gpu"
            and stream_plan.tile_b > 1
            and all(s.tiled_tbox_idx_dev is not None for s in dense_steps)
            and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
        )
        launched = False

        # Tier 1: 2D __local K-tiled GEMM (+ optional tiled column tail)
        if gemm_only or (
            allow_gemm
            and use_tiled_gpu
            and _should_use_streamed_gemm(
                n_src_val, n_tgt_val, val_dt, force_gemm=force_gemm, gemm_threshold_bytes=gemm_threshold_bytes
            )
        ):
            gemm_params = _choose_gpu_gemm_list1_params(
                queue, n_src_val, n_tgt_val, val_dt, allow_small_gpu=bool(force_gemm)
            )
            compat = (
                gemm_params is not None
                and stream_plan.tile_b == gemm_params[0] * gemm_params[1]
                and int(u_H_dev.shape[0]) >= stream_plan.n_tboxes + stream_plan.pad_rows
            )
            if gemm_only and not compat:
                raise ValueError("run_resident_case_list1_gpu requires a GEMM-compatible stream_plan and padded u_H_dev")
            if compat:
                assert gemm_params is not None
                rm, wm, rn, wn, bk = gemm_params
                bn = rn * wn
                n_gh_val, n_gk_val, n_krem_val = n_tgt_val // bn, n_src_val // bk, n_src_val % bk
                sched_gemm = pde_stream_case_list1_gemm_schedule(rm, wm, rn, wn, bk, val_dtype=val_dt)
                step_kw_gemm = [
                    {
                        "n_gh": n_gh_val,
                        "n_gk": n_gk_val,
                        "n_krem": n_krem_val,
                        "tbox_idx": s.tiled_tbox_idx_dev.reshape(int(s.tiled_tbox_idx_dev.shape[0]), rm, wm),
                        "sbox_idx": s.tiled_sbox_idx_dev.reshape(int(s.tiled_tbox_idx_dev.shape[0]), rm, wm),
                        "scale": s.tiled_scale_dev.reshape(int(s.tiled_tbox_idx_dev.shape[0]), rm, wm),
                    }
                    for s in dense_steps
                    if s.tiled_tbox_idx_dev is not None and s.tiled_sbox_idx_dev is not None and s.tiled_scale_dev is not None
                ]
                try:
                    if n_gh_val > 0:
                        evt = dispatch_dense(sched_gemm, dense_steps, step_kw_gemm, fixed_kw_strided, evt, None)
                    h_main = n_gh_val * bn
                    n_hrem = n_tgt_val - h_main
                    if n_hrem > 0:
                        tail_tb = 8 if stream_plan.tile_b % 8 == 0 else stream_plan.tile_b
                        sched_tail = pde_stream_case_list1_tiled_schedule(
                            tail_tb, _choose_gpu_tiled_list1_wg(queue, n_hrem), val_dtype=val_dt
                        )
                        step_kw_tail = _tiled_step_kwargs(
                            dense_steps, (-1, tail_tb),
                            {"n_h": n_hrem, "t_h_offset": h_main if resident_tail_offset else 0, "u_h_offset": h_main},
                        )
                        evt = dispatch_dense(
                            sched_tail, dense_steps, step_kw_tail, fixed_kw_strided, evt,
                            None if resident_tail_offset else h_main,
                        )
                    launched = True
                except cl.LogicError as exc:
                    if gemm_only or not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    if gemm_only:
                        raise

        # Tier 2: 2D outer-product register-blocked GPU (+ optional zero-copy tail)
        if allow_outer and use_tiled_gpu and not launched:
            outer_params = _choose_gpu_outer_product_params(queue, stream_plan.tile_b, n_tgt_val, val_dt, mode="stream")
            if outer_params is not None:
                op_tb, op_th, op_wg = outer_params
                op_bn = op_th * op_wg
                n_gh_op = n_tgt_val // op_bn
                h_main_op, h_rem_op = n_gh_op * op_bn, n_tgt_val - n_gh_op * op_bn
                outer_runner = _StreamOuterRunner(
                    pde_stream_case_list1_outer_gpu_schedule(op_tb, op_th, op_wg, val_dtype=val_dt),
                    pde_stream_case_list1_tiled_schedule(op_tb, _choose_gpu_tiled_list1_wg(queue, h_rem_op), val_dtype=val_dt) if h_rem_op > 0 else None,
                    n_gh_op, h_main_op, h_rem_op,
                )
                try:
                    evt = dispatch_dense(outer_runner, dense_steps, _tiled_step_kwargs(dense_steps, (-1, op_tb)), fixed_kw, evt, None)
                    launched = True
                except cl.LogicError as exc:
                    if not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    pass

        # Tier 3: Zero-barrier register-tiled GPU
        if use_tiled_gpu and not launched:
            tiled_tb = _choose_svd_tile_b(queue, "gpu", stream_plan.tile_b, val_dt, use_tiled=True)
            sched_tiled = pde_stream_case_list1_tiled_schedule(
                tiled_tb, _choose_gpu_tiled_list1_wg(queue, n_tgt_val), val_dtype=val_dt
            )
            step_kw_tiled = _tiled_step_kwargs(
                dense_steps, (-1, tiled_tb), {"n_h": n_tgt_val, "t_h_offset": 0, "u_h_offset": 0}
            )
            try:
                evt = dispatch_dense(sched_tiled, dense_steps, step_kw_tiled, fixed_kw_strided, evt, None)
                launched = True
            except cl.LogicError as exc:
                if not _is_wg_error(exc):
                    raise

        # Tier 4: Flat per-case fallback (CPU SIMD expand_reduction or GPU 2D)
        if not launched:
            u_h_flat = u_H_dev[: stream_plan.n_tboxes]
            if kind == "cpu":
                sched_flat = specialize_schedule(pde_stream_case_list1_schedule("cpu"), ("T_val", val_dt))
            else:
                in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, max(s.n_pairs for s in dense_steps))
                sched_flat = specialize_schedule(pde_stream_case_list1_schedule("gpu", in_wg, out_wg), ("T_val", val_dt))
            step_kw_flat = [{"tbox_idx": s.tbox_idx_dev, "sbox_idx": s.sbox_idx_dev, "scale": s.scale_dev} for s in dense_steps]
            evt = dispatch_dense(
                sched_flat,
                dense_steps,
                step_kw_flat,
                {"n_src": n_src_val, "n_tgt": n_tgt_val, "src_l2": src_l2_dev, "u_H": u_h_flat},
                evt,
                None,
            )

    if svd_steps:
        assert svd_factors is not None
        evt = run_svd_list1_steps(
            queue, src_l2_dev, svd_factors, stream_plan, svd_steps, u_H_dev,
            transform=transform, slots=slots, allocator=allocator, wait_for=[evt],
        )

    return _maybe_add_disp_mass(
        queue, u_H_dev, stream_plan.n_tboxes, box_disp_mass_dev, csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt
    )


def run_streamed_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_host: np.ndarray | Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    slots: int = 2,
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute double-buffered host-streamed compressed List 1 via ``loopty.stream_batches``."""
    cl, _ = _require_pyopencl()
    use_pinned = bool(queue.device.type & cl.device_type.GPU)

    def _dispatch(sched: Any, steps: Sequence[PDEList1StreamStep], step_kw: list[dict[str, Any]], fixed_kw: dict[str, Any], evt: cl.Event, host_h_start: int | None) -> cl.Event:
        assert T_cases_T_host is not None
        batches = [
            {"T_case": T_cases_T_host[s.case_id] if host_h_start is None else np.ascontiguousarray(T_cases_T_host[s.case_id][:, host_h_start:])}
            for s in steps
        ]
        return stream_batches(
            sched, queue, batches, fixed_kwargs=fixed_kw, step_kwargs=step_kw,
            checking_once=("tbox_idx", "sbox_idx"), wait_for=[evt], slots=slots, pinned=use_pinned,
        )

    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev, _dispatch, resident_tail_offset=False,
        svd_factors=svd_factors, box_disp_mass_dev=box_disp_mass_dev, csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev, n_pairs=n_pairs, transform=transform, slots=slots,
        force_gemm=force_gemm, gemm_threshold_bytes=gemm_threshold_bytes, allocator=allocator, wait_for=wait_for,
    )


def _make_resident_dispatcher(queue: cl.CommandQueue, T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None):
    def _dispatch(sched: Any, steps: Sequence[PDEList1StreamStep], step_kw: list[dict[str, Any]], fixed_kw: dict[str, Any], evt: cl.Event, _h: int | None) -> cl.Event:
        assert T_cases_T_dev is not None
        cur_wait: Sequence[cl.Event] = [evt]
        for step, skw in zip(steps, step_kw, strict=True):
            evt = sched.launch(
                queue, wait_for=cur_wait, checking_once=("tbox_idx", "sbox_idx"), auto_events=True,
                T_case=T_cases_T_dev[step.case_id], **fixed_kw, **skw,
            )
            cur_wait = [evt]
        return evt
    return _dispatch


def run_resident_case_list1_gpu(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    force_gemm: bool = False,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute resident device-table case-grouped List 1 via 2D ``__local`` GEMM."""
    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev, _make_resident_dispatcher(queue, T_cases_T_dev),
        resident_tail_offset=True, box_disp_mass_dev=box_disp_mass_dev, csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev, n_pairs=n_pairs, transform="gpu", force_gemm=force_gemm,
        gemm_only=True, wait_for=wait_for, extra_noop_arrays=(T_cases_T_dev,),
    )


def run_resident_hybrid_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    force_gemm: bool = False,
    gemm_threshold_bytes: int = _STREAM_GEMM_L2_THRESHOLD_BYTES,
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute resident device-table hybrid (dense + low-rank SVD) List 1 on CPU or GPU."""
    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev, _make_resident_dispatcher(queue, T_cases_T_dev),
        resident_tail_offset=True, svd_factors=svd_factors, box_disp_mass_dev=box_disp_mass_dev,
        csr_starts_dev=csr_starts_dev, pair_sbox_dev=pair_sbox_dev, n_pairs=n_pairs,
        transform=transform, force_gemm=force_gemm, gemm_threshold_bytes=gemm_threshold_bytes,
        allocator=allocator, wait_for=wait_for,
    )


def run_fp16_case_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    fp16_bits_cases: Mapping[int, pyopencl.array.Array | np.ndarray],
    fp16_scales_cases: Mapping[int, pyopencl.array.Array | np.ndarray],
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    svd_factors: PDEList1SVDFactors | None = None,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute List 1 from per-column rescaled IEEE-754 binary16 ``uint16`` case tables."""
    _, cla = _require_pyopencl()
    n_src_val, n_tgt_val = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])

    def _dispatch(sched: Any, steps: Sequence[PDEList1StreamStep], step_kw: list[dict[str, Any]], fixed_kw: dict[str, Any], evt: cl.Event, _h: int | None) -> cl.Event:
        t_case_f32 = cla.empty(queue, (n_src_val, n_tgt_val), dtype=np.float32, allocator=allocator)
        unpack_sched = select_2d_schedule(pde_unpack_fp16_col_scaled_schedule, queue, transform, n_tgt_val, n_src_val)
        last_cid: int | None = None
        for step, skw in zip(steps, step_kw, strict=True):
            cid = step.case_id
            if cid != last_cid:
                b_src, s_src = fp16_bits_cases[cid], fp16_scales_cases[cid]
                b_dev = b_src if isinstance(b_src, cla.Array) else cla.to_device(queue, np.ascontiguousarray(b_src))
                s_dev = s_src if isinstance(s_src, cla.Array) else cla.to_device(queue, np.ascontiguousarray(s_src))
                evt = unpack_sched.launch(queue, wait_for=[evt], auto_events=True, in_bits=b_dev, col_scales=s_dev, out=t_case_f32)
                last_cid = cid
            evt = sched.launch(
                queue, wait_for=[evt], checking_once=("tbox_idx", "sbox_idx"), auto_events=True,
                T_case=t_case_f32, **fixed_kw, **skw,
            )
        del t_case_f32
        return evt

    return _run_case_grouped_list1(
        queue, src_l2_dev, stream_plan, u_H_dev, _dispatch, resident_tail_offset=True,
        svd_factors=svd_factors, box_disp_mass_dev=box_disp_mass_dev, csr_starts_dev=csr_starts_dev,
        pair_sbox_dev=pair_sbox_dev, n_pairs=n_pairs, transform=transform,
        allow_gemm=False, allow_outer=False, allocator=allocator, wait_for=wait_for,
    )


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
    a_pad_dev: pyopencl.array.Array,
    b_pad_dev: pyopencl.array.Array,
    c_pad_dev: pyopencl.array.Array,
    gemm_params: tuple[int, int, int, int, int],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_dense_gemm_gpu`` on padded device buffers ``c_pad = a_pad @ b_pad``."""
    rm, wm, rn, wn, bk = gemm_params
    bm, bn = rm * wm, rn * wn
    m_pad, k_pad, n_pad = int(a_pad_dev.shape[0]), int(a_pad_dev.shape[1]), int(b_pad_dev.shape[1])
    if m_pad % bm or k_pad % bk or n_pad % bn or int(b_pad_dev.shape[0]) != k_pad or c_pad_dev.shape != (m_pad, n_pad):
        raise ValueError("run_dense_gemm_gpu requires dimensions aligned to (bm, bk, bn)")
    sched = pde_dense_gemm_gpu_schedule(rm, wm, rn, wn, bk, val_dtype=np.dtype(c_pad_dev.dtype))
    evt = sched.launch(
        queue, wait_for=wait_for, auto_events=True,
        n_k_pad=k_pad, n_n_pad=n_pad,
        n_gm=m_pad // bm, n_gn=n_pad // bn, n_gk=k_pad // bk, a=a_pad_dev, b=b_pad_dev, c=c_pad_dev,
    )
    c_pad_dev.add_event(evt)
    return evt


def _run_cpu_plan_remainder(
    queue: cl.CommandQueue,
    cpu_plan: PDEList1CPUPlan,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    kind: str,
    wg: int,
    wait_for: Sequence[cl.Event] | None,
) -> cl.Event | None:
    if cpu_plan.rem_tbox_idx_dev is None:
        return None
    _, cla = _require_pyopencl()
    assert cpu_plan.rem_csr_starts_dev is not None and cpu_plan.rem_pair_sbox_dev is not None
    assert cpu_plan.rem_pair_case_idx_dev is not None and cpu_plan.rem_pair_scale_dev is not None
    n_rem = int(cpu_plan.rem_tbox_idx_dev.size)
    u_rem = cla.empty(queue, (n_rem, int(u_H_dev.shape[1])), dtype=u_H_dev.dtype)
    if kind == "cpu":
        rem_sched = pde_compressed_list1_csr_schedule("cpu")
    else:
        in_wg, out_wg = choose_gpu_2d_wg(queue, wg, int(u_H_dev.shape[1]), n_rem)
        rem_sched = pde_compressed_list1_csr_schedule("gpu", in_wg, out_wg)
    evt = rem_sched.launch(
        queue, wait_for=wait_for, checking_once=("pair_sbox", "pair_case_idx", "pair_scale"), auto_events=True,
        n_src=int(src_l2_dev.shape[1]), n_tgt=int(u_H_dev.shape[1]),
        src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
        pair_sbox=Rows(cpu_plan.rem_pair_sbox_dev, offsets=cpu_plan.rem_csr_starts_dev),
        pair_case_idx=Rows(cpu_plan.rem_pair_case_idx_dev, offsets=cpu_plan.rem_csr_starts_dev),
        pair_scale=Rows(cpu_plan.rem_pair_scale_dev, offsets=cpu_plan.rem_csr_starts_dev),
        u_H=u_rem,
    )
    _, evt = scatter_boxes(
        queue, u_rem, cpu_plan.rem_tbox_idx_dev, u_H_dev, accumulate=False, transform=kind, wait_for=[evt]
    )
    return evt


def run_compressed_list1_csr(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array,
    csr_starts_dev: pyopencl.array.Array,
    pair_sbox_dev: pyopencl.array.Array,
    pair_case_idx_dev: pyopencl.array.Array,
    pair_scale_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    n_pairs: int,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    gpu_plan: PDEList1GPUPlan | None = None,
    cpu_plan: PDEList1CPUPlan | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch compressed List 1 (and optional displacement add) on *queue*."""
    cl, _ = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(
            queue, u_H_dev, wait_for, src_l2_dev, T_cases_T_dev,
            csr_starts_dev, pair_sbox_dev, pair_case_idx_dev, pair_scale_dev, box_disp_mass_dev,
        )

    sbox_vals, cid_vals, scale_vals = pair_sbox_dev[:n_pairs], pair_case_idx_dev[:n_pairs], pair_scale_dev[:n_pairs]
    kind, wg = resolve_transform_kind(queue, transform)
    pair_sbox = Rows(sbox_vals, offsets=csr_starts_dev)
    n_src_v, n_tgt_v = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])

    def _launch_flat_csr() -> cl.Event:
        sched = (
            pde_compressed_list1_csr_schedule("cpu")
            if kind == "cpu"
            else pde_compressed_list1_csr_schedule("gpu", *choose_gpu_2d_wg(queue, wg, n_tgt_v, int(u_H_dev.shape[0])))
        )
        return sched.launch(
            queue, wait_for=wait_for, checking_once=("pair_sbox", "pair_case_idx", "pair_scale"), auto_events=True,
            n_src=n_src_v, n_tgt=n_tgt_v,
            src_l2=src_l2_dev, T_cases_T=T_cases_T_dev, pair_sbox=pair_sbox,
            pair_case_idx=Rows(cid_vals, offsets=csr_starts_dev),
            pair_scale=Rows(scale_vals, offsets=csr_starts_dev), u_H=u_H_dev,
        )

    evt: cl.Event | None = None
    can_use_cpu_plan = (
        cpu_plan is not None and bool(cpu_plan.buckets) and (not cpu_plan.has_empty_boxes or u_H_dev.flags.c_contiguous)
    )
    if kind == "cpu":
        if can_use_cpu_plan:
            assert cpu_plan is not None
            cur_wait = wait_for
            if cpu_plan.has_empty_boxes:
                evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                cur_wait = [evt]
            sched = pde_compressed_list1_cpu_tiled_schedule(cpu_plan.tile_b)
            for bkt in cpu_plan.buckets:
                evt = sched.launch(
                    queue, wait_for=cur_wait, checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"), auto_events=True,
                    n_src=n_src_v, n_tgt=n_tgt_v,
                    src_l2=src_l2_dev, T_cases_T=T_cases_T_dev, tbox_idx=bkt.tbox_idx_dev,
                    pair_sbox=bkt.pair_sbox_dev, pair_case_idx=bkt.pair_case_idx_dev, pair_scale=bkt.pair_scale_dev, u_H=u_H_dev,
                )
                cur_wait = [evt]
            rem_evt = _run_cpu_plan_remainder(queue, cpu_plan, src_l2_dev, T_cases_T_dev, u_H_dev, kind="cpu", wg=wg, wait_for=cur_wait)
            evt = rem_evt if rem_evt is not None else evt
            assert evt is not None
        else:
            evt = _launch_flat_csr()
    else:
        used_fast = False
        local_params = _choose_local_list1_params(queue, n_src_v, n_tgt_v, int(u_H_dev.dtype.itemsize))
        if local_params is not None:
            src_cap, tgt_cap, local_wg = local_params
            plan = gpu_plan if gpu_plan is not None else _build_gpu_plan_from_dev(
                queue, csr_starts_dev, sbox_vals, cid_vals, scale_vals, n_pairs, wait_for=wait_for
            )
            needs_zero = plan.has_empty_boxes or not plan.buckets
            if not needs_zero or u_H_dev.flags.c_contiguous:
                try:
                    cur_wait = wait_for
                    if needs_zero:
                        evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                        cur_wait = [evt]
                    sched = specialize_schedule(
                        pde_compressed_list1_local_gpu_schedule(src_cap, tgt_cap, local_wg),
                        ("T_val", np.dtype(u_H_dev.dtype)),
                    )
                    for bkt in plan.buckets:
                        evt = sched.launch(
                            queue, wait_for=cur_wait, checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"), auto_events=True,
                            n_src=n_src_v, n_tgt=n_tgt_v,
                            src_l2=src_l2_dev, T_cases_T=T_cases_T_dev, tbox_idx=bkt.tbox_idx_dev,
                            pair_sbox=bkt.pair_sbox_dev, pair_case_idx=bkt.pair_case_idx_dev, pair_scale=bkt.pair_scale_dev, u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                    if evt is None:
                        evt = _noop_marker(queue, u_H_dev, cur_wait)
                    used_fast = True
                except cl.LogicError as exc:
                    if not _is_wg_error(exc):
                        raise
                except FaultyCompilerError:
                    pass

        if not used_fast and can_use_cpu_plan:
            assert cpu_plan is not None
            n_tgt_res, val_dt_res = n_tgt_v, np.dtype(u_H_dev.dtype)
            outer_res = _choose_gpu_outer_product_params(queue, cpu_plan.tile_b, n_tgt_res, val_dt_res, mode="resident")
            try:
                cur_wait = wait_for
                if cpu_plan.has_empty_boxes:
                    evt = _zero_device_buffer(queue, u_H_dev, cur_wait)
                    cur_wait = [evt]
                if outer_res is not None:
                    sub_b, op_th, op_wg = outer_res
                    n_sb_val, op_bn = cpu_plan.tile_b // sub_b, op_th * op_wg
                    n_gh_op = n_tgt_res // op_bn
                    h_main_op, h_rem_op = n_gh_op * op_bn, n_tgt_res - n_gh_op * op_bn
                    sched_outer = pde_compressed_list1_gpu_outer_schedule(sub_b, op_th, op_wg, val_dtype=val_dt_res)
                    sched_tail = (
                        pde_compressed_list1_gpu_tiled_tail_schedule(cpu_plan.tile_b, _choose_gpu_tiled_list1_wg(queue, h_rem_op), val_dtype=val_dt_res)
                        if h_rem_op > 0 else None
                    )
                    for bkt in cpu_plan.buckets:
                        n_g_b, n_p_b = int(bkt.tbox_idx_dev.shape[0]), int(bkt.pair_sbox_dev.shape[1])
                        evt = sched_outer.launch(
                            queue, wait_for=cur_wait, checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=(sched_tail is None), n_src=n_src_v, n_tgt=n_tgt_v, n_gh=n_gh_op,
                            src_l2=src_l2_dev, T_cases_T=T_cases_T_dev,
                            tbox_idx=bkt.tbox_idx_dev.reshape(n_g_b, n_sb_val, sub_b),
                            pair_sbox=bkt.pair_sbox_dev.reshape(n_g_b, n_p_b, n_sb_val, sub_b),
                            pair_case_idx=bkt.pair_case_idx_dev,
                            pair_scale=bkt.pair_scale_dev.reshape(n_g_b, n_p_b, n_sb_val, sub_b),
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                        if sched_tail is not None:
                            evt = sched_tail.launch(
                                queue, wait_for=cur_wait, checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                                auto_events=True, n_src=n_src_v, n_tgt=n_tgt_v,
                                n_h=h_rem_op, h_offset=h_main_op, src_l2=src_l2_dev,
                                T_cases_T=T_cases_T_dev, tbox_idx=bkt.tbox_idx_dev, pair_sbox=bkt.pair_sbox_dev,
                                pair_case_idx=bkt.pair_case_idx_dev, pair_scale=bkt.pair_scale_dev, u_H=u_H_dev,
                            )
                            cur_wait = [evt]
                else:
                    sched = pde_compressed_list1_gpu_tiled_schedule(
                        cpu_plan.tile_b, _choose_gpu_tiled_list1_wg(queue, n_tgt_res), val_dtype=val_dt_res
                    )
                    for bkt in cpu_plan.buckets:
                        evt = sched.launch(
                            queue, wait_for=cur_wait, checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"), auto_events=True,
                            n_src=n_src_v, n_tgt=n_tgt_v,
                            src_l2=src_l2_dev, T_cases_T=T_cases_T_dev, tbox_idx=bkt.tbox_idx_dev,
                            pair_sbox=bkt.pair_sbox_dev, pair_case_idx=bkt.pair_case_idx_dev, pair_scale=bkt.pair_scale_dev, u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                rem_evt = _run_cpu_plan_remainder(queue, cpu_plan, src_l2_dev, T_cases_T_dev, u_H_dev, kind="gpu", wg=wg, wait_for=cur_wait)
                evt = rem_evt if rem_evt is not None else evt
                assert evt is not None
                used_fast = True
            except cl.LogicError as exc:
                if not _is_wg_error(exc):
                    raise

        if not used_fast:
            evt = _launch_flat_csr()

    assert evt is not None
    return _maybe_add_disp_mass(
        queue, u_H_dev, int(u_H_dev.shape[0]), box_disp_mass_dev, csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt
    )


def build_pde_list1_orbit_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
    orbit_tables: Any,
    *,
    tile_b: int = 8,
    prefer_csr: bool = True,
) -> PDEList1OrbitPlan:
    """Build an L2-cache-friendly conflict-free orbit-resident List 1 plan.

    When ``orbit_tables`` stores a contiguous packed orbit tensor
    ``T_orbits_packed_dev`` (dense orbit-resident mode), partitions pairs into
    one CSR group per target :math:`S_d` transform (at most 6 launches in 3D,
    2 in 2D, 1 in :math:`\\mathbb{Z}_2^d` mode) sorted by ``(tbox, oid, b_code)``
    for L2 residency. For SVD and FP16 modes (or when ``prefer_csr=False``),
    reuses :func:`build_pde_list1_stream_plan` ordered by
    ``(tgt_transform_id, orbit_id, case_id)``.
    """
    _, cla = _require_pyopencl()
    case_oid = orbit_tables.case_orbit_id
    case_bc = orbit_tables.case_b_code_u8
    case_tf = orbit_tables.case_tgt_transform_id

    use_csr = (
        bool(prefer_csr)
        and getattr(orbit_tables, "T_orbits_packed_dev", None) is not None
        and not orbit_tables.uses_svd
        and not orbit_tables.uses_fp16
    )
    if use_csr:
        starts_h = np.asarray(csr_starts_host, dtype=np.int64)
        n_tboxes = max(int(starts_h.size) - 1, 0)
        n_pairs_total = int(starts_h[-1]) if starts_h.size > 0 else 0
        csr_groups_list: list[PDEList1OrbitCSRGroup] = []
        if n_tboxes > 0 and n_pairs_total > 0:
            pair_tbox = np.repeat(
                np.arange(n_tboxes, dtype=np.int32), np.diff(starts_h)
            )
            cids = np.asarray(pair_case_idx_host[:n_pairs_total], dtype=np.int32)
            sbox_h = np.asarray(pair_sbox_host[:n_pairs_total], dtype=np.int32)
            scale_h = np.asarray(pair_scale_host[:n_pairs_total])
            oids_h = np.asarray(case_oid[cids], dtype=np.int32)
            bcodes_h = np.asarray(case_bc[cids], dtype=np.uint8)
            tfs_h = np.asarray(case_tf[cids], dtype=np.int32)
            perms_h = (bcodes_h >> 3).astype(np.int32)

            unique_keys = sorted(
                {
                    (int(tf_v), int(p_v))
                    for tf_v, p_v in zip(tfs_h.tolist(), perms_h.tolist(), strict=True)
                }
            )
            for tf_id, perm_idx in unique_keys:
                idx = np.flatnonzero((tfs_h == tf_id) & (perms_h == perm_idx))
                if idx.size == 0:
                    continue
                order = np.lexsort((bcodes_h[idx], oids_h[idx], pair_tbox[idx]))
                idx_s = idx[order]
                counts_g = np.bincount(pair_tbox[idx_s], minlength=n_tboxes).astype(
                    np.int64
                )
                starts_g_i64 = np.empty(n_tboxes + 1, dtype=np.int64)
                starts_g_i64[0] = 0
                np.cumsum(counts_g, out=starts_g_i64[1:])
                starts_g = _compact_index_array(starts_g_i64)
                starts_dev = cla.to_device(queue, starts_g)
                sbox_dev = cla.to_device(
                    queue, np.ascontiguousarray(sbox_h[idx_s], dtype=np.int32)
                )
                oid_dev = cla.to_device(
                    queue, np.ascontiguousarray(oids_h[idx_s], dtype=np.int32)
                )
                bcode_dev = cla.to_device(
                    queue, np.ascontiguousarray(bcodes_h[idx_s], dtype=np.uint8)
                )
                scale_dev = cla.to_device(queue, np.ascontiguousarray(scale_h[idx_s]))
                csr_groups_list.append(
                    PDEList1OrbitCSRGroup(
                        tgt_transform_id=tf_id,
                        perm_idx=perm_idx,
                        n_pairs=int(idx_s.size),
                        csr_starts_dev=starts_dev,
                        pair_sbox_dev=sbox_dev,
                        pair_oid_dev=oid_dev,
                        pair_bcode_dev=bcode_dev,
                        pair_scale_dev=scale_dev,
                        pair_sbox_rows=Rows(sbox_dev, offsets=starts_dev),
                        pair_oid_rows=Rows(oid_dev, offsets=starts_dev),
                        pair_bcode_rows=Rows(bcode_dev, offsets=starts_dev),
                        pair_scale_rows=Rows(scale_dev, offsets=starts_dev),
                    )
                )
        box_range_dev = (
            cla.to_device(queue, np.arange(n_tboxes, dtype=np.int32))
            if n_tboxes > 0 and any(g.tgt_transform_id != 0 for g in csr_groups_list)
            else None
        )
        return PDEList1OrbitPlan(
            n_tboxes=n_tboxes,
            tile_b=1,
            pad_rows=0,
            steps_by_tgt_tf=(),
            csr_groups=tuple(csr_groups_list),
            box_range_dev=box_range_dev,
            _stream_plan=None,
        )

    splan = build_pde_list1_stream_plan(
        queue,
        csr_starts_host,
        pair_sbox_host,
        pair_case_idx_host,
        pair_scale_host,
        tile_b=tile_b,
    )

    by_tf: dict[int, list[PDEList1OrbitStep]] = {}
    for st in splan.steps:
        cid = int(st.case_id)
        oid = int(case_oid[cid])
        bc = int(case_bc[cid])
        tf_id = int(case_tf[cid])
        by_tf.setdefault(tf_id, []).append(
            PDEList1OrbitStep(
                case_id=cid,
                orbit_id=oid,
                b_code=bc,
                perm_idx=bc >> 3,
                tgt_transform_id=tf_id,
                n_pairs=st.n_pairs,
                tbox_idx_dev=st.tbox_idx_dev,
                sbox_idx_dev=st.sbox_idx_dev,
                scale_dev=st.scale_dev,
                tiled_tbox_idx_dev=st.tiled_tbox_idx_dev,
                tiled_sbox_idx_dev=st.tiled_sbox_idx_dev,
                tiled_scale_dev=st.tiled_scale_dev,
            )
        )

    ordered: list[tuple[int, tuple[PDEList1OrbitStep, ...]]] = []
    for tf_id in sorted(by_tf):
        grp = sorted(by_tf[tf_id], key=lambda s: (s.orbit_id, s.case_id))
        ordered.append((tf_id, tuple(grp)))

    box_range_dev = (
        cla.to_device(queue, np.arange(splan.n_tboxes, dtype=np.int32))
        if splan.n_tboxes > 0 and any(tf_id != 0 for tf_id, _ in ordered)
        else None
    )
    return PDEList1OrbitPlan(
        n_tboxes=splan.n_tboxes,
        tile_b=splan.tile_b,
        pad_rows=splan.pad_rows,
        steps_by_tgt_tf=tuple(ordered),
        csr_groups=(),
        box_range_dev=box_range_dev,
        _stream_plan=splan,
    )


def run_orbit_resident_list1(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
    backend: str | None = None,
    use_native_c: bool = False,
    fold: bool = False,
) -> cl.Event:
    """Execute orbit-resident List 1 directly from compact canonical orbit tables.

    Supports FP64, FP32, complex128, complex64, FP16/mixed per-orbit unpacked
    storage, and orbit-level low-rank SVD compression. Accumulates identity
    target-permutation rounds directly into ``u_H_dev`` and reuses a single
    temporary buffer for non-identity :math:`S_d` post-transforms.
    When ``backend='loopty-c'`` (or ``use_native_c=True``), executes all orbit
    contractions via compiled Loopty Native-C AVX-512 kernels on host arrays.
    With ``fold=True`` mirrored neighbours share their products on either backend
    (:mod:`volumential.fmm.list1_fold`).
    """
    cl, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)

    if fold:
        from volumential._runtime.native_c_backend import normalize_cpu_backend
        from volumential.fmm.pde_conforming._orbit_fold import run_folded_orbit_list1

        evt_f = run_folded_orbit_list1(
            queue, src_l2_dev, orbit_tables, orbit_plan, u_H_dev,
            backend=normalize_cpu_backend(backend, use_native_c=use_native_c),
            transform=transform, allocator=allocator,
            wait_for=collect_events(wait_for, box_disp_mass_dev),
        )
        return _maybe_add_disp_mass(
            queue, u_H_dev, orbit_plan.n_tboxes, box_disp_mass_dev, csr_starts_dev,
            pair_sbox_dev, n_pairs, transform, evt_f,
        )

    if backend is not None or use_native_c:
        from volumential._runtime.native_c_backend import normalize_cpu_backend

        if normalize_cpu_backend(backend, use_native_c=use_native_c) == "loopty-c":
            from volumential.fmm.pde_conforming._native_c import (
                run_orbit_resident_list1_native_c,
            )

            evts = collect_events(wait_for, src_l2_dev, box_disp_mass_dev)
            if evts:
                cl.wait_for_events(evts)
            src_h = np.ascontiguousarray(src_l2_dev.get(queue=queue))
            u_h = np.empty(u_H_dev.shape, dtype=u_H_dev.dtype)
            disp_h = (
                None
                if box_disp_mass_dev is None
                else np.ascontiguousarray(box_disp_mass_dev.get(queue=queue))
            )
            starts_h = (
                None
                if csr_starts_dev is None
                else np.ascontiguousarray(csr_starts_dev.get(queue=queue), dtype=np.int32)
            )
            sbox_h = (
                None
                if pair_sbox_dev is None
                else np.ascontiguousarray(pair_sbox_dev.get(queue=queue), dtype=np.int32)
            )
            run_orbit_resident_list1_native_c(
                src_h,
                orbit_tables,
                orbit_plan,
                u_h,
                queue=queue,
                box_disp_mass=disp_h,
                csr_starts=starts_h,
                pair_sbox=sbox_h,
                n_pairs=n_pairs,
            )
            if not u_H_dev.flags.c_contiguous:
                raise ValueError("native-c orbit output must be C-contiguous")
            cp_evt = cl.enqueue_copy(
                queue, u_H_dev.base_data, u_h, dst_offset=int(u_H_dev.offset)
            )
            u_H_dev.add_event(cp_evt)
            return cp_evt

    val_dt = np.dtype(u_H_dev.dtype)
    n_src_val, n_tgt_val = int(src_l2_dev.shape[1]), int(u_H_dev.shape[1])
    kind, wg = resolve_transform_kind(queue, transform)

    src_par_dev = orbit_tables.src_mode_parity_dev
    tgt_par_dev = orbit_tables.tgt_mode_parity_dev
    src_gather_dev = orbit_tables.src_perm_gather_dev
    assert src_par_dev is not None and tgt_par_dev is not None and src_gather_dev is not None

    src_perm_rows = (
        orbit_tables.src_perm_rows_dev
        if getattr(orbit_tables, "src_perm_rows_dev", ())
        else tuple(src_gather_dev[p_i] for p_i in range(int(src_gather_dev.shape[0])))
    )

    t_orbs_packed = getattr(orbit_tables, "T_orbits_packed_dev", None)
    if (
        orbit_plan.csr_groups
        and t_orbs_packed is not None
        and not orbit_tables.uses_svd
        and not orbit_tables.uses_fp16
    ):
        n_tb = orbit_plan.n_tboxes
        u_out = u_H_dev[:n_tb]
        if kind == "cpu":
            csr_sched = specialize_schedule(
                pde_orbit_list1_csr_schedule("cpu"), ("T_val", val_dt)
            )
        else:
            in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, n_tb)
            csr_sched = specialize_schedule(
                pde_orbit_list1_csr_schedule("gpu", in_wg, out_wg), ("T_val", val_dt)
            )

        has_id_grp = any(g.tgt_transform_id == 0 for g in orbit_plan.csr_groups)
        has_non_id = any(g.tgt_transform_id != 0 for g in orbit_plan.csr_groups)
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt_c: cl.Event | None = None
        if not has_id_grp:
            evt_c = _zero_device_buffer(queue, u_out, cur_wait, transform=transform)
            cur_wait = [evt_c]

        u_pi_csr: pyopencl.array.Array | None = None
        box_range_csr: pyopencl.array.Array | None = orbit_plan.box_range_dev
        if has_non_id:
            u_pi_csr = cla.empty(queue, (n_tb, n_tgt_val), dtype=val_dt, allocator=allocator)
            if box_range_csr is None:
                box_range_csr = cla.to_device(queue, np.arange(n_tb, dtype=np.int32))

        for grp in orbit_plan.csr_groups:
            target_buf = u_out if grp.tgt_transform_id == 0 else u_pi_csr
            assert target_buf is not None
            evt_c = csr_sched.launch(
                queue,
                wait_for=cur_wait,
                checking_once=("src_perm", "pair_sbox", "pair_oid", "pair_bcode", "pair_scale"),
                auto_events=True,
                n_src=n_src_val,
                n_tgt=n_tgt_val,
                src_l2=src_l2_dev,
                T_orbits=t_orbs_packed,
                src_perm=src_perm_rows[grp.perm_idx],
                src_par=src_par_dev,
                tgt_par=tgt_par_dev,
                pair_sbox=grp.pair_sbox_rows,
                pair_oid=grp.pair_oid_rows,
                pair_bcode=grp.pair_bcode_rows,
                pair_scale=grp.pair_scale_rows,
                u_H=target_buf,
            )
            assert evt_c is not None
            if grp.tgt_transform_id != 0:
                assert box_range_csr is not None
                pmat = orbit_tables.tgt_perm_mats_dev[grp.tgt_transform_id]
                assert pmat is not None
                evt_c = run_parity_matvec(
                    queue,
                    target_buf,
                    pmat,
                    u_out,
                    src_idx_dev=box_range_csr,
                    dst_idx_dev=box_range_csr,
                    accumulate=True,
                    transform=transform,
                    wait_for=[evt_c],
                )
            cur_wait = [evt_c]

        assert evt_c is not None
        if u_pi_csr is not None:
            u_pi_csr.add_event(evt_c)
            del u_pi_csr
        return _maybe_add_disp_mass(
            queue, u_H_dev, n_tb, box_disp_mass_dev, csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt_c
        )

    evt = _zero_device_buffer(queue, u_H_dev, wait_for, transform=transform)
    if not orbit_plan.steps_by_tgt_tf:
        return evt

    use_tiled = (
        orbit_plan.tile_b > 1
        and int(u_H_dev.shape[0]) >= orbit_plan.n_tboxes + orbit_plan.pad_rows
    )
    dense_tb = _choose_svd_tile_b(queue, kind, orbit_plan.tile_b, val_dt, use_tiled=use_tiled)
    outer_params = (
        _choose_gpu_outer_product_params(queue, orbit_plan.tile_b, n_tgt_val, val_dt, mode="stream")
        if (kind == "gpu" and use_tiled)
        else None
    )

    outer_sched = tail_sched = tiled_sched = flat_sched = None
    op_tb = op_bn = n_gh_op = h_main_op = h_rem_op = 0
    if kind == "cpu":
        # Unit-stride SIMD over target harmonic index ``h`` via expand_reduction.
        flat_sched = specialize_schedule(
            pde_orbit_list1_flat_schedule("cpu"), ("T_val", val_dt)
        )
    elif outer_params is not None:
        op_tb, op_th, op_wg = outer_params
        op_bn = op_th * op_wg
        n_gh_op = n_tgt_val // op_bn
        h_main_op, h_rem_op = n_gh_op * op_bn, n_tgt_val - n_gh_op * op_bn
        outer_sched = pde_orbit_list1_outer_gpu_schedule(
            op_tb, op_th, op_wg, val_dtype=val_dt
        )
        if h_rem_op > 0:
            tail_sched = pde_orbit_list1_tiled_schedule(
                "gpu",
                op_tb,
                _choose_gpu_tiled_list1_wg(queue, h_rem_op),
                val_dtype=val_dt,
            )
    elif use_tiled and dense_tb > 1:
        tiled_sched = pde_orbit_list1_tiled_schedule(
            "gpu",
            dense_tb,
            _choose_gpu_tiled_list1_wg(queue, n_tgt_val),
            val_dtype=val_dt,
        )
    else:
        max_p = max(
            st.n_pairs for _, grp in orbit_plan.steps_by_tgt_tf for st in grp
        )
        in_wg, out_wg = choose_gpu_2d_wg(queue, wg, n_tgt_val, max_p)
        flat_sched = specialize_schedule(
            pde_orbit_list1_flat_schedule("gpu", in_wg, out_wg), ("T_val", val_dt)
        )

    svd_ranks = orbit_tables.svd_orbit_ranks
    svd_orbs_dev = orbit_tables.svd_orbits_dev
    t_orbs_dev = orbit_tables.T_orbits_dev
    fp16_bits_dev = orbit_tables.T_orbits_fp16_bits_dev
    fp16_scales_dev = orbit_tables.T_orbits_fp16_scales_dev

    # Optional temporary buffers allocated lazily once
    fp16_unpack_buf: pyopencl.array.Array | None = None
    fp16_unpack_sched: Any = None
    last_unpacked_oid: int | None = None

    svd_proj_sched = svd_recon_sched = None
    svd_tmp_buf: pyopencl.array.Array | None = None
    svd_tb = 1
    if svd_ranks and svd_orbs_dev:
        max_rank = max(svd_ranks.values())
        if max_rank > 0:
            svd_tb = _choose_svd_tile_b(queue, kind, orbit_plan.tile_b, val_dt, use_tiled=use_tiled)
            if kind == "cpu":
                svd_proj_sched = pde_orbit_list1_svd_project_schedule("cpu", svd_tb, val_dtype=val_dt)
                svd_recon_sched = pde_orbit_list1_svd_reconstruct_schedule("cpu", svd_tb, val_dtype=val_dt)
            else:
                svd_proj_sched = pde_orbit_list1_svd_project_schedule(
                    "gpu", svd_tb, _choose_gpu_tiled_list1_wg(queue, max_rank), val_dtype=val_dt
                )
                svd_recon_sched = pde_orbit_list1_svd_reconstruct_schedule(
                    "gpu", svd_tb, _choose_gpu_tiled_list1_wg(queue, n_tgt_val), val_dtype=val_dt
                )
            max_rows = max(
                int(s.tiled_tbox_idx_dev.size)
                if (svd_tb > 1 and s.tiled_tbox_idx_dev is not None)
                else int(s.n_pairs)
                for _, grp in orbit_plan.steps_by_tgt_tf
                for s in grp
                if s.orbit_id in svd_ranks
            )
            svd_tmp_buf = cla.empty(queue, (max_rows * max_rank,), dtype=val_dt, allocator=allocator)

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in orbit_plan.steps_by_tgt_tf)
    u_pi_dev: pyopencl.array.Array | None = None
    box_range_dev: pyopencl.array.Array | None = orbit_plan.box_range_dev
    if has_non_id_tf:
        u_pi_dev = cla.empty(queue, u_H_dev.shape, dtype=val_dt, allocator=allocator)
        if box_range_dev is None:
            box_range_dev = cla.to_device(
                queue, np.arange(orbit_plan.n_tboxes, dtype=np.int32)
            )

    reshaped_cache = orbit_plan._reshaped_cache

    def _get_tiled_step_views(
        step_idx: int, step: PDEList1OrbitStep, tb_val: int
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array]:
        key_v = (step_idx, tb_val)
        cached = reshaped_cache.get(key_v)
        if cached is not None:
            return cached
        if tb_val > 1 and step.tiled_tbox_idx_dev is not None:
            assert (
                step.tiled_sbox_idx_dev is not None
                and step.tiled_scale_dev is not None
            )
            views = (
                step.tiled_tbox_idx_dev.reshape(-1, tb_val),
                step.tiled_sbox_idx_dev.reshape(-1, tb_val),
                step.tiled_scale_dev.reshape(-1, tb_val),
            )
        else:
            views = (
                step.tbox_idx_dev.reshape(step.n_pairs, 1),
                step.sbox_idx_dev.reshape(step.n_pairs, 1),
                step.scale_dev.reshape(step.n_pairs, 1),
            )
        reshaped_cache[key_v] = views
        return views

    def _get_dense_orbit_dev(oid: int, cur_evt: cl.Event) -> tuple[pyopencl.array.Array, cl.Event]:
        nonlocal fp16_unpack_buf, fp16_unpack_sched, last_unpacked_oid
        if t_orbs_dev is not None and oid in t_orbs_dev:
            return t_orbs_dev[oid], cur_evt
        assert fp16_bits_dev is not None and fp16_scales_dev is not None
        if fp16_unpack_buf is None:
            fp16_unpack_buf = cla.empty(queue, (n_src_val, n_tgt_val), dtype=np.float32, allocator=allocator)
            fp16_unpack_sched = select_2d_schedule(
                pde_unpack_fp16_col_scaled_schedule, queue, transform, n_tgt_val, n_src_val
            )
        if last_unpacked_oid != oid:
            cur_evt = fp16_unpack_sched.launch(
                queue,
                wait_for=[cur_evt],
                auto_events=True,
                in_bits=fp16_bits_dev[oid],
                col_scales=fp16_scales_dev[oid],
                out=fp16_unpack_buf,
            )
            last_unpacked_oid = oid
        return fp16_unpack_buf, cur_evt

    global_step_idx = 0
    for tf_id, steps in orbit_plan.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_H_dev
        else:
            assert u_pi_dev is not None
            evt = _zero_device_buffer(queue, u_pi_dev, [evt], transform=transform)
            u_accum = u_pi_dev

        for step in steps:
            s_idx = global_step_idx
            global_step_idx += 1
            oid = step.orbit_id
            bc_u8 = np.uint8(step.b_code)
            src_perm_row = src_perm_rows[step.perm_idx]

            if oid in svd_ranks:
                rank_o = int(svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert svd_orbs_dev is not None and svd_tmp_buf is not None
                assert svd_proj_sched is not None and svd_recon_sched is not None
                u_orb_dev, v_orb_dev = svd_orbs_dev[oid]
                tbox_s, sbox_s, scale_s = _get_tiled_step_views(s_idx, step, svd_tb)
                u_use = (
                    u_accum
                    if (svd_tb > 1 and step.tiled_tbox_idx_dev is not None)
                    else u_accum[: orbit_plan.n_tboxes]
                )
                n_g_s = int(sbox_s.shape[0])
                tmp_view = svd_tmp_buf[: n_g_s * svd_tb * rank_o].reshape(n_g_s, svd_tb, rank_o)
                evt = svd_proj_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "sbox_idx"),
                    auto_events=False,
                    n_src=n_src_val,
                    n_rank=rank_o,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    U_orb=u_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    sbox_idx=sbox_s,
                    scale=scale_s,
                    tmp=tmp_view,
                )
                evt = svd_recon_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("tbox_idx",),
                    auto_events=True,
                    n_rank=rank_o,
                    n_tgt=n_tgt_val,
                    b_code=bc_u8,
                    tmp=tmp_view,
                    V_orb=v_orb_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=tbox_s,
                    u_H=u_use,
                )
                continue

            t_orb_dev, evt = _get_dense_orbit_dev(oid, evt)
            if outer_sched is not None and step.tiled_tbox_idx_dev is not None:
                tbox_o, sbox_o, scale_o = _get_tiled_step_views(s_idx, step, op_tb)
                evt = outer_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                    auto_events=(tail_sched is None),
                    n_src=n_src_val,
                    n_tgt=n_tgt_val,
                    n_gh=n_gh_op,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    T_orb=t_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=tbox_o,
                    sbox_idx=sbox_o,
                    scale=scale_o,
                    u_H=u_accum,
                )
                if tail_sched is not None and h_rem_op > 0:
                    evt = tail_sched.launch(
                        queue,
                        wait_for=[evt],
                        checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                        auto_events=True,
                        n_src=n_src_val,
                        n_tgt=n_tgt_val,
                        n_h=h_rem_op,
                        h_offset=h_main_op,
                        b_code=bc_u8,
                        src_l2=src_l2_dev,
                        T_orb=t_orb_dev,
                        src_perm=src_perm_row,
                        src_par=src_par_dev,
                        tgt_par=tgt_par_dev,
                        tbox_idx=tbox_o,
                        sbox_idx=sbox_o,
                        scale=scale_o,
                        u_H=u_accum,
                    )
            elif tiled_sched is not None and step.tiled_tbox_idx_dev is not None:
                tbox_t, sbox_t, scale_t = _get_tiled_step_views(
                    s_idx, step, dense_tb
                )
                evt = tiled_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                    auto_events=True,
                    n_src=n_src_val,
                    n_tgt=n_tgt_val,
                    n_h=n_tgt_val,
                    h_offset=0,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    T_orb=t_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=tbox_t,
                    sbox_idx=sbox_t,
                    scale=scale_t,
                    u_H=u_accum,
                )
            else:
                assert flat_sched is not None
                evt = flat_sched.launch(
                    queue,
                    wait_for=[evt],
                    checking_once=("src_perm", "tbox_idx", "sbox_idx"),
                    auto_events=True,
                    n_src=n_src_val,
                    n_tgt=n_tgt_val,
                    b_code=bc_u8,
                    src_l2=src_l2_dev,
                    T_orb=t_orb_dev,
                    src_perm=src_perm_row,
                    src_par=src_par_dev,
                    tgt_par=tgt_par_dev,
                    tbox_idx=step.tbox_idx_dev,
                    sbox_idx=step.sbox_idx_dev,
                    scale=step.scale_dev,
                    u_H=u_accum[: orbit_plan.n_tboxes],
                )

        if tf_id != 0:
            assert u_pi_dev is not None and box_range_dev is not None
            pmat = orbit_tables.tgt_perm_mats_dev[tf_id]
            assert pmat is not None
            evt = run_parity_matvec(
                queue,
                u_pi_dev[: orbit_plan.n_tboxes],
                pmat,
                u_H_dev[: orbit_plan.n_tboxes],
                src_idx_dev=box_range_dev,
                dst_idx_dev=box_range_dev,
                accumulate=True,
                transform=transform,
                wait_for=[evt],
            )

    if u_pi_dev is not None:
        u_pi_dev.add_event(evt)
        del u_pi_dev
    if svd_tmp_buf is not None:
        svd_tmp_buf.add_event(evt)
        del svd_tmp_buf
    if fp16_unpack_buf is not None:
        fp16_unpack_buf.add_event(evt)
        del fp16_unpack_buf

    return _maybe_add_disp_mass(
        queue, u_H_dev, orbit_plan.n_tboxes, box_disp_mass_dev, csr_starts_dev, pair_sbox_dev, n_pairs, transform, evt
    )


def run_direct_add_l2p(
    queue: cl.CommandQueue,
    local_exps_dev: pyopencl.array.Array,
    tgt_pos_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array,
    h_scale_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    n_copy: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p`` on *queue* using zero-copy strided views."""
    sched = specialize_schedule(
        select_2d_schedule(pde_direct_add_l2p_schedule, queue, transform, int(n_copy), int(tgt_pos_dev.size)),
        ("T_in", np.dtype(local_exps_dev.dtype)), ("T_scale", np.dtype(h_scale_dev.dtype)), ("T_out", np.dtype(u_H_dev.dtype)),
    )
    evt = sched.launch(
        queue, wait_for=wait_for, checking_once=("tgt_pos", "loc_idx"), auto_events=True,
        n_copy=int(n_copy),
        local_exps=local_exps_dev[:, :n_copy], tgt_pos=tgt_pos_dev, loc_idx=loc_idx_dev,
        h_scale=h_scale_dev, u_H=u_H_dev[:, :n_copy],
    )
    u_H_dev.add_event(evt)
    return evt


def run_gather_scale_slice(
    queue: cl.CommandQueue,
    local_exps_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array,
    slice_scale_dev: pyopencl.array.Array,
    slice_out_dev: pyopencl.array.Array,
    *,
    slice_offset: int,
    n_slice: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice`` on *queue* using a zero-copy strided view."""
    sched = specialize_schedule(
        select_2d_schedule(pde_gather_scale_slice_schedule, queue, transform, int(n_slice), int(loc_idx_dev.size)),
        ("T_in", np.dtype(local_exps_dev.dtype)), ("T_scale", np.dtype(slice_scale_dev.dtype)), ("T_out", np.dtype(slice_out_dev.dtype)),
    )
    return sched.launch(
        queue, wait_for=wait_for, checking_once=("loc_idx",), auto_events=True,
        n_slice=int(n_slice),
        local_exps=local_exps_dev[:, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev, slice_scale=slice_scale_dev, slice_out=slice_out_dev,
    )


# }}}


# {{{ Batched multi-RHS PDE-conforming Loopty GEMM kernels, schedules & runners


@kernel
def pde_extract_modes_batch_box_scale(
    n_rhs: Nat,
    n_q: Nat,
    n_modes: Nat,
    x: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_q], T_val],
    mode_idx: Arr[Fin[n_modes], Fin[n_q]],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_modes], T_val],
):
    """Gather selected Chebyshev modes across ``n_rhs`` RHSs with per-box scaling."""
    for b in out.dom:
        for k in out.dom[b]:
            sc = box_scale[b]
            for m in out.dom[b, k]:
                out[b, k, m] = sc * x[b, k, mode_idx[m]]


@kernel
def pde_octant_butterfly_scatter_batch(
    n_q: Nat,
    n_par: Nat,
    n_oct: Nat,
    n_pts: Nat,
    y_oct: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_par], Fin[n_oct], T_val],
    node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],
    node_par_signs: Arr[Fin[n_q], Fin[n_par], T_val],
    tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_rhs], Fin[n_pts], T_out],
    n_rhs: Nat,
    *,
    accumulate: Const[bool] = False,
):
    """Reconstruct ``q^d`` GL values from positive-octant sectors across ``n_rhs`` RHSs."""
    for b in tgt_gidx.dom:
        for k in y_oct.dom[b]:
            for t in tgt_gidx.dom[b]:
                val = reduce_sum(
                    node_par_signs[t, s] * y_oct[b, k, s, node_oct_idx[t]]
                    for s in y_oct.dom[0, 0]
                )
                if accumulate:
                    pot[k, tgt_gidx[b, t]] += val
                else:
                    pot[k, tgt_gidx[b, t]] = val


@kernel
def pde_box_disp_mass_batch(
    n_rhs: Nat,
    n_src: Nat,
    src_act: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_src], T_val],
    disp_w_src: Arr[Fin[n_src], T_val],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_boxes], Fin[n_rhs], T_val],
):
    """Compute per-box 2D Laplace rank-1 displacement masses for ``n_rhs`` RHSs."""
    for b in out.dom:
        sc = box_scale[b]
        for k in out.dom[b]:
            out[b, k] = sc * reduce_sum(
                disp_w_src[m] * src_act[b, k, m] for m in disp_w_src.dom
            )


@kernel
def pde_compressed_list1_add_disp_batch(
    n_rhs: Nat,
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_active_boxes], Fin[n_rhs], T_val],
    u_H_col0: Arr[Fin[n_tboxes], Fin[n_rhs], T_val],
):
    """Add per-pair 2D Laplace rank-1 displacement masses into ``u_H[:, :, 0]``."""
    for ti in u_H_col0.dom:
        for k in u_H_col0.dom[ti]:
            u_H_col0[ti, k] += reduce_sum(
                box_disp_mass[pair_sbox[ti, p], k] for p in pair_sbox.dom[ti]
            )


@kernel
def pde_direct_add_l2p_batch(
    n_rhs: Nat,
    n_loc_boxes: Nat,
    n_copy: Nat,
    local_exps: Arr[Fin[n_rhs], Fin[n_loc_boxes], Fin[n_copy], T_in],
    tgt_pos: Arr[Fin[n_lev_boxes], Distinct[Fin[n_tboxes]]],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    h_scale: Arr[Fin[n_copy], T_scale],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_copy], T_out],
):
    """Add ``rscale``-scaled local-expansion prefix into batched ``u_H``."""
    for b in tgt_pos.dom:
        for k in local_exps.dom:
            for h in h_scale.dom:
                u_H[tgt_pos[b], k, h] += h_scale[h] * local_exps[k, loc_idx[b], h]


@kernel
def pde_gather_scale_slice_batch(
    n_rhs: Nat,
    n_loc_boxes: Nat,
    n_slice: Nat,
    local_exps: Arr[Fin[n_rhs], Fin[n_loc_boxes], Fin[n_slice], T_in],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    slice_scale: Arr[Fin[n_slice], T_scale],
    slice_out: Arr[Fin[n_lev_boxes], Fin[n_rhs], Fin[n_slice], T_out],
):
    """Gather and scale a column slice of batched local expansions into ``(n_lev, K, n_slice)``."""
    for b in loc_idx.dom:
        for k in local_exps.dom:
            for j in slice_scale.dom:
                slice_out[b, k, j] = slice_scale[j] * local_exps[k, loc_idx[b], j]


@kernel
def pde_orbit_list1_batch_csr_cpu(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_kg: Nat,
    k_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_orbits: Arr[Fin[n_orbits], Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_oid: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_orbits]],
    pair_bcode: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """CPU AVX-512 unit-stride orbit-resident List 1 CSR GEMM over ``tile_k`` RHSs.

    Accumulates into pre-zeroed ``u_H``, loading each row slice of
    ``T_orbits[oid, m, h]`` once with unit stride over ``h`` and updating
    ``tile_k`` contiguous L1-resident right-hand sides.
    """
    for ti in pair_sbox.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for p in pair_sbox.dom[ti]:
                    sbox = pair_sbox[ti, p]
                    oid = pair_oid[ti, p]
                    bc = pair_bcode[ti, p]
                    sc = pair_scale[ti, p]
                    for m in src_perm.dom:
                        m_src = src_perm[m]
                        s_sgn = sc * _bd_parity_sign_expr(bc, src_par[m])
                        a = scratch((tile_k,), dtype=T_val)
                        for ka in a.dom:
                            a[ka] = s_sgn * src_l2[
                                sbox, k_offset + kg * tile_k + ka, m_src
                            ]
                        for h in u_H.dom[0, 0]:
                            t_v = (
                                _bd_parity_sign_expr(bc, tgt_par[h])
                                * T_orbits[oid, m, h]
                            )
                            for ki in a.dom:
                                u_H[ti, k_offset + kg * tile_k + ki, h] += a[ki] * t_v


@kernel
def pde_orbit_list1_batch_csr_gpu(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_kg: Nat,
    k_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_orbits: Arr[Fin[n_orbits], Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_oid: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_orbits]],
    pair_bcode: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """GPU register-tiled orbit-resident List 1 CSR GEMM over ``tile_k`` RHSs.

    Holds ``tile_k`` accumulators in private registers across all CSR neighbors
    and writes ``u_H`` once per target harmonic, reusing every coalesced
    ``T_orbits[oid, m, h]`` load ``tile_k`` times.
    """
    for ti in pair_sbox.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for h in u_H.dom[0, 0]:
                    acc = scratch((tile_k,), dtype=T_val)
                    for k0 in acc.dom:
                        acc[k0] = 0.0
                    for p in pair_sbox.dom[ti]:
                        sbox = pair_sbox[ti, p]
                        oid = pair_oid[ti, p]
                        bc = pair_bcode[ti, p]
                        t_sgn = pair_scale[ti, p] * _bd_parity_sign_expr(bc, tgt_par[h])
                        for m in src_perm.dom:
                            m_src = src_perm[m]
                            w_v = (
                                t_sgn * _bd_parity_sign_expr(bc, src_par[m])
                            ) * T_orbits[oid, m, h]
                            for ki in acc.dom:
                                acc[ki] += (
                                    src_l2[sbox, k_offset + kg * tile_k + ki, m_src]
                                    * w_v
                                )
                    for ko in acc.dom:
                        u_H[ti, k_offset + kg * tile_k + ko, h] = acc[ko]


@kernel
def pde_orbit_list1_batch_tiled(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_h: Nat,
    h_offset: Nat,
    n_kg: Nat,
    k_offset: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """Step-based orbit-resident batched GEMM kernel sharing ``T_orb`` across ``tile_k`` RHSs."""
    for b in tbox_idx.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for h in Fin[n_h]:
                    if h_offset >= 0 and h_offset + h < n_tgt:
                        acc = scratch((tile_k,), dtype=T_val)
                        for k0 in acc.dom:
                            acc[k0] = 0.0
                        sbox = sbox_idx[b]
                        for m in src_perm.dom:
                            m_src = src_perm[m]
                            t_v = (
                                _bd_parity_sign_expr(b_code, src_par[m])
                                * T_orb[m, h_offset + h]
                            )
                            for ki in acc.dom:
                                acc[ki] += (
                                    src_l2[sbox, k_offset + kg * tile_k + ki, m_src]
                                    * t_v
                                )
                        t_sgn = scale[b] * _bd_parity_sign_expr(
                            b_code, tgt_par[h_offset + h]
                        )
                        tbox = tbox_idx[b]
                        for ko in acc.dom:
                            u_H[tbox, k_offset + kg * tile_k + ko, h_offset + h] += (
                                t_sgn * acc[ko]
                            )


@kernel
def pde_orbit_list1_batch_outer_gpu(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_gh: Nat,
    n_kg: Nat,
    k_offset: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
    tile_h: Const[int] = 2,
    wg_h: Const[int] = 32,
):
    """2D register-blocked outer-product GPU orbit-resident GEMM over ``tile_k`` RHSs."""
    bn = tile_h * wg_h
    for b in tbox_idx.dom:
        for kg in Fin[n_kg]:
            for gh in Fin[n_gh]:
                if (
                    k_offset >= 0
                    and k_offset + kg * tile_k + tile_k <= n_rhs
                    and gh * bn + bn <= n_tgt
                ):
                    acc = scratch((wg_h, tile_k, tile_h), dtype=T_val)
                    sbox = sbox_idx[b]
                    tbox = tbox_idx[b]
                    sc = scale[b]
                    for lh in acc.dom:
                        for ki0 in acc.dom[lh]:
                            for hi0 in acc.dom[lh, ki0]:
                                acc[lh, ki0, hi0] = 0.0
                        for m in src_perm.dom:
                            m_src = src_perm[m]
                            s_sgn = _bd_parity_sign_expr(b_code, src_par[m])
                            for ki in acc.dom[lh]:
                                a_v = let(
                                    s_sgn
                                    * src_l2[
                                        sbox, k_offset + kg * tile_k + ki, m_src
                                    ]
                                )
                                for hi in acc.dom[lh, ki]:
                                    acc[lh, ki, hi] += (
                                        a_v * T_orb[m, gh * bn + hi * wg_h + lh]
                                    )
                        for ki_o in acc.dom[lh]:
                            for hi_o in acc.dom[lh, ki_o]:
                                h_idx = gh * bn + hi_o * wg_h + lh
                                u_H[
                                    tbox, k_offset + kg * tile_k + ki_o, h_idx
                                ] += (
                                    sc * _bd_parity_sign_expr(b_code, tgt_par[h_idx])
                                ) * acc[lh, ki_o, hi_o]


@kernel
def pde_orbit_list1_batch_svd_project(
    n_rhs: Nat,
    n_src: Nat,
    n_rank: Nat,
    n_kg: Nat,
    k_offset: Nat,
    b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    U_orb: Arr[Fin[n_src], Fin[n_rank], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]],
    src_par: Arr[Fin[n_src], np.uint8],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    tmp: Arr[Fin[n_b], Fin[n_rhs], Fin[n_rank], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """Batched orbit-resident SVD stage-1 projection sharing ``U_orb`` across ``tile_k`` RHSs."""
    for b in sbox_idx.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for r in U_orb.dom[0]:
                    acc = scratch((tile_k,), dtype=T_val)
                    for k0 in acc.dom:
                        acc[k0] = 0.0
                    sbox = sbox_idx[b]
                    for m in src_perm.dom:
                        u_v = _bd_parity_sign_expr(b_code, src_par[m]) * U_orb[m, r]
                        m_src = src_perm[m]
                        for ki in acc.dom:
                            acc[ki] += (
                                src_l2[sbox, k_offset + kg * tile_k + ki, m_src] * u_v
                            )
                    sc = scale[b]
                    for ko in acc.dom:
                        tmp[b, k_offset + kg * tile_k + ko, r] = sc * acc[ko]


@kernel
def pde_orbit_list1_batch_svd_reconstruct(
    n_rhs: Nat,
    n_rank: Nat,
    n_tgt: Nat,
    n_kg: Nat,
    k_offset: Nat,
    b_code: np.uint8,
    tmp: Arr[Fin[n_b], Fin[n_rhs], Fin[n_rank], T_val],
    V_orb: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """Batched orbit-resident SVD stage-2 reconstruction sharing ``V_orb`` across ``tile_k`` RHSs."""
    for b in tbox_idx.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for h in u_H.dom[0, 0]:
                    acc = scratch((tile_k,), dtype=T_val)
                    for k0 in acc.dom:
                        acc[k0] = 0.0
                    for r in V_orb.dom:
                        v_v = V_orb[r, h]
                        for ki in acc.dom:
                            acc[ki] += tmp[b, k_offset + kg * tile_k + ki, r] * v_v
                    t_sgn = _bd_parity_sign_expr(b_code, tgt_par[h])
                    tbox = tbox_idx[b]
                    for ko in acc.dom:
                        u_H[tbox, k_offset + kg * tile_k + ko, h] += t_sgn * acc[ko]


@kernel
def pde_stream_case_list1_batch_tiled(
    n_rhs: Nat,
    n_src: Nat,
    n_tgt: Nat,
    n_kg: Nat,
    k_offset: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_rhs], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_rhs], Fin[n_tgt], T_val],
    *,
    tile_k: Const[int] = 4,
):
    """Batched dense case-matrix List 1 GEMM sharing ``T_case`` across ``tile_k`` RHSs."""
    for b in tbox_idx.dom:
        for kg in Fin[n_kg]:
            if k_offset >= 0 and k_offset + kg * tile_k + tile_k <= n_rhs:
                for h in u_H.dom[0, 0]:
                    acc = scratch((tile_k,), dtype=T_val)
                    for k0 in acc.dom:
                        acc[k0] = 0.0
                    sbox = sbox_idx[b]
                    for m in src_l2.dom[0, 0]:
                        t_v = T_case[m, h]
                        for ki in acc.dom:
                            acc[ki] += (
                                src_l2[sbox, k_offset + kg * tile_k + ki, m] * t_v
                            )
                    sc = scale[b]
                    tbox = tbox_idx[b]
                    for ko in acc.dom:
                        u_H[tbox, k_offset + kg * tile_k + ko, h] += sc * acc[ko]


@lru_cache(maxsize=64)
def pde_extract_modes_batch_box_scale_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes_batch_box_scale``."""
    k = pde_extract_modes_batch_box_scale
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.m, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.m.outer, axis=2)
            .on_items(k.m.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter_batch``."""
    k = pde_octant_butterfly_scatter_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.t, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


@lru_cache(maxsize=32)
def pde_box_disp_mass_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_box_disp_mass_batch``."""
    k = pde_box_disp_mass_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.b, wg)
            .on_groups(k.b.outer, axis=0)
            .on_groups(k.k, axis=1)
            .on_items(k.b.inner, axis=0)
        )
    return sched.on_groups(k.b)


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_add_disp_batch``."""
    k = pde_compressed_list1_add_disp_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.ti, wg)
            .on_groups(k.ti.outer, axis=0)
            .on_groups(k.k, axis=1)
            .on_items(k.ti.inner, axis=0)
        )
    return sched.on_groups(k.ti)


@lru_cache(maxsize=64)
def pde_direct_add_l2p_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_direct_add_l2p_batch``."""
    k = pde_direct_add_l2p_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.h, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.h.outer, axis=2)
            .on_items(k.h.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


@lru_cache(maxsize=64)
def pde_gather_scale_slice_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_gather_scale_slice_batch``."""
    k = pde_gather_scale_slice_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.j, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.j.outer, axis=2)
            .on_items(k.j.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_csr_cpu_schedule(
    tile_k: int = 4,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU AVX-512 schedule for ``pde_orbit_list1_batch_csr_cpu``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_csr_cpu.specialize(**spec)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.a, "private")
        .on_groups(k.ti, axis=0)
        .on_groups(k.kg, axis=1)
        .unroll(k.ka)
        .unroll(k.ki)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_csr_gpu_schedule(
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU register-tiled schedule for ``pde_orbit_list1_batch_csr_gpu``."""
    tk, wg = int(tile_k), max(1, int(wg_size))
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_csr_gpu.specialize(**spec)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .split(k.h, wg)
        .on_groups(k.ti, axis=0)
        .on_groups(k.kg, axis=1)
        .on_groups(k.h.outer, axis=2)
        .on_items(k.h.inner, axis=0)
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_tiled_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_batch_tiled``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_tiled.specialize(**spec)
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.h, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.kg, axis=1)
            .on_groups(k.h.outer, axis=2)
            .on_items(k.h.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_outer_gpu_schedule(
    tile_k: int = 4,
    tile_h: int = 2,
    wg_h: int = 32,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product GPU schedule for ``pde_orbit_list1_batch_outer_gpu``."""
    tk, th, wg = int(tile_k), int(tile_h), int(wg_h)
    if min(tk, th, wg) < 1:
        raise ValueError(
            f"tile_k, tile_h, wg_h must be >= 1, got {(tile_k, tile_h, wg_h)!r}"
        )
    spec: dict[str, Any] = {"tile_k": tk, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_outer_gpu.specialize(**spec)
    return (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .on_groups(k.b, axis=0)
        .on_groups(k.kg, axis=1)
        .on_groups(k.gh, axis=2)
        .on_items(k.lh, axis=0)
        .unroll(k.ki0)
        .unroll(k.hi0)
        .unroll(k.ki)
        .unroll(k.hi)
        .unroll(k.ki_o)
        .unroll(k.hi_o)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_svd_project_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_batch_svd_project``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_svd_project.specialize(**spec)
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.r, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.kg, axis=1)
            .on_groups(k.r.outer, axis=2)
            .on_items(k.r.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_svd_reconstruct_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_orbit_list1_batch_svd_reconstruct``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_svd_reconstruct.specialize(**spec)
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.h, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.kg, axis=1)
            .on_groups(k.h.outer, axis=2)
            .on_items(k.h.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=64)
def pde_stream_case_list1_batch_tiled_schedule(
    transform_kind: str = "gpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for ``pde_stream_case_list1_batch_tiled``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_stream_case_list1_batch_tiled.specialize(**spec)
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.h, wg)
            .on_groups(k.b, axis=0)
            .on_groups(k.kg, axis=1)
            .on_groups(k.h.outer, axis=2)
            .on_items(k.h.inner, axis=0)
        )
    return sched.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)


def _choose_pde_batch_tile_k(n_rhs_val: int, kind: str, val_dt: np.dtype[Any]) -> int:
    """Select register-blocking ``tile_k`` for batched PDE-conforming GEMMs."""
    is_wide = val_dt.itemsize >= 16
    if kind == "cpu":
        if n_rhs_val >= 8 and not is_wide:
            return 8
        if n_rhs_val >= 4:
            return 4
        if n_rhs_val >= 2:
            return 2
        return 1
    if n_rhs_val >= 8 and not is_wide:
        return 8
    if n_rhs_val >= 4:
        return 4
    if n_rhs_val >= 2:
        return 2
    return 1


def run_extract_modes_batch(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array,
    mode_idx_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    box_scale_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Extract Chebyshev modes for ``(n_boxes, K, n_q)`` tensors on *queue*."""
    n_b_val, n_k_val, n_q_val = map(int, x_dev.shape)
    n_m_val = int(out_dev.shape[2])
    if box_scale_dev is None:
        return run_extract_modes(
            queue,
            x_dev.reshape(n_b_val * n_k_val, n_q_val),
            mode_idx_dev,
            out_dev.reshape(n_b_val * n_k_val, n_m_val),
            box_scale_dev=None,
            transform=transform,
            wait_for=wait_for,
        )
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_extract_modes_batch_box_scale_schedule(kind, wg_use),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("mode_idx",),
        auto_events=True,
        n_rhs=n_k_val,
        n_q=n_q_val,
        n_modes=n_m_val,
        x=x_dev,
        mode_idx=mode_idx_dev,
        box_scale=box_scale_dev,
        out=out_dev,
    )


def run_octant_butterfly_scatter_batch(
    queue: cl.CommandQueue,
    y_oct_dev: pyopencl.array.Array,
    oct_meta: _OctantButterflyMeta,
    tgt_gidx_dev: pyopencl.array.Array,
    pot_dev: pyopencl.array.Array,
    *,
    accumulate: bool,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter_batch`` for ``(n_boxes, K, n_par*n_oct)``."""
    n_b_val, n_k_val = int(y_oct_dev.shape[0]), int(y_oct_dev.shape[1])
    val_dt, out_dt = np.dtype(y_oct_dev.dtype), np.dtype(pot_dev.dtype)
    par_signs_dev = oct_meta.node_par_signs_dev
    if np.dtype(par_signs_dev.dtype) != val_dt:
        par_signs_dev = par_signs_dev.with_queue(queue).astype(val_dt, queue=queue)
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_octant_butterfly_scatter_batch_schedule(kind, wg_use),
        ("T_val", val_dt),
        ("T_out", out_dt),
        ("accumulate", bool(accumulate)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("node_oct_idx", "tgt_gidx"),
        auto_events=True,
        n_q=int(oct_meta.n_q),
        n_par=int(oct_meta.n_par),
        n_oct=int(oct_meta.n_oct),
        n_pts=int(pot_dev.shape[1]),
        y_oct=y_oct_dev.reshape(n_b_val, n_k_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
        n_rhs=n_k_val,
    )


def run_box_disp_mass_batch(
    queue: cl.CommandQueue,
    src_act_dev: pyopencl.array.Array,
    disp_w_src_dev: pyopencl.array.Array,
    box_scale_dev: pyopencl.array.Array,
    out_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass_batch`` on *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_box_disp_mass_batch_schedule(kind, wg_use),
        ("T_val", np.dtype(out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        n_rhs=int(src_act_dev.shape[1]),
        n_src=int(src_act_dev.shape[2]),
        src_act=src_act_dev,
        disp_w_src=disp_w_src_dev,
        box_scale=box_scale_dev,
        out=out_dev,
    )


def _maybe_add_disp_mass_batch(
    queue: cl.CommandQueue,
    u_H_dev: pyopencl.array.Array,
    n_tboxes_val: int,
    box_disp_mass_dev: pyopencl.array.Array | None,
    csr_starts_dev: pyopencl.array.Array | None,
    pair_sbox_dev: pyopencl.array.Array | None,
    n_pairs: int,
    transform: str,
    evt: cl.Event,
) -> cl.Event:
    if (
        box_disp_mass_dev is None
        or n_tboxes_val <= 0
        or n_pairs <= 0
        or csr_starts_dev is None
        or pair_sbox_dev is None
    ):
        return evt
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_compressed_list1_add_disp_batch_schedule(kind, wg_use),
        ("T_val", np.dtype(u_H_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=[evt],
        checking_once=("pair_sbox",),
        auto_events=True,
        n_rhs=int(u_H_dev.shape[1]),
        pair_sbox=Rows(pair_sbox_dev[:n_pairs], offsets=csr_starts_dev),
        box_disp_mass=box_disp_mass_dev,
        u_H_col0=u_H_dev[:n_tboxes_val, :, 0],
    )


def run_direct_add_l2p_batch(
    queue: cl.CommandQueue,
    local_exps_dev: pyopencl.array.Array,
    tgt_pos_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array,
    h_scale_dev: pyopencl.array.Array,
    u_H_dev: pyopencl.array.Array,
    *,
    n_copy: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p_batch`` on *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_direct_add_l2p_batch_schedule(kind, wg_use),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(h_scale_dev.dtype)),
        ("T_out", np.dtype(u_H_dev.dtype)),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("tgt_pos", "loc_idx"),
        auto_events=True,
        n_rhs=int(local_exps_dev.shape[0]),
        n_loc_boxes=int(local_exps_dev.shape[1]),
        n_copy=int(n_copy),
        local_exps=local_exps_dev[:, :, :n_copy],
        tgt_pos=tgt_pos_dev,
        loc_idx=loc_idx_dev,
        h_scale=h_scale_dev,
        u_H=u_H_dev[:, :, :n_copy],
    )
    u_H_dev.add_event(evt)
    return evt


def run_gather_scale_slice_batch(
    queue: cl.CommandQueue,
    local_exps_dev: pyopencl.array.Array,
    loc_idx_dev: pyopencl.array.Array,
    slice_scale_dev: pyopencl.array.Array,
    slice_out_dev: pyopencl.array.Array,
    *,
    slice_offset: int,
    n_slice: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice_batch`` on *queue*."""
    kind, wg = resolve_transform_kind(queue, transform)
    wg_use = min(64, max(1, int(wg))) if kind == "gpu" else 1
    sched = specialize_schedule(
        pde_gather_scale_slice_batch_schedule(kind, wg_use),
        ("T_in", np.dtype(local_exps_dev.dtype)),
        ("T_scale", np.dtype(slice_scale_dev.dtype)),
        ("T_out", np.dtype(slice_out_dev.dtype)),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("loc_idx",),
        auto_events=True,
        n_rhs=int(local_exps_dev.shape[0]),
        n_loc_boxes=int(local_exps_dev.shape[1]),
        n_slice=int(n_slice),
        local_exps=local_exps_dev[:, :, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev,
        slice_scale=slice_scale_dev,
        slice_out=slice_out_dev,
    )


def _launch_pde_tiled_k(
    queue: cl.CommandQueue,
    n_rhs_val: int,
    tile_k_main: int,
    sched_factory: Callable[[int], Schedule],
    wait_for: Sequence[cl.Event] | None,
    check_once: tuple[str, ...],
    kwargs: dict[str, Any],
) -> cl.Event:
    """Launch a ``tile_k``-blocked batched PDE-conforming kernel with exact tail."""
    n_main = n_rhs_val // tile_k_main
    rem = n_rhs_val - n_main * tile_k_main
    cur_wait = wait_for
    evt: cl.Event | None = None
    if n_main > 0:
        evt = sched_factory(tile_k_main).launch(
            queue,
            wait_for=cur_wait,
            checking_once=check_once,
            auto_events=(rem == 0),
            n_kg=n_main,
            k_offset=0,
            **kwargs,
        )
        cur_wait = [evt]
    if rem > 0:
        evt = sched_factory(1).launch(
            queue,
            wait_for=cur_wait,
            checking_once=check_once,
            auto_events=True,
            n_kg=rem,
            k_offset=n_main * tile_k_main,
            **kwargs,
        )
    assert evt is not None
    return evt


def run_orbit_resident_list1_batch(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    orbit_tables: Any,
    orbit_plan: PDEList1OrbitPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
    backend: str | None = None,
    fold: bool = False,
) -> cl.Event:
    """Execute batched multi-RHS orbit-resident List 1 via Loopty GEMM kernels.

    Operates on ``src_l2_dev (n_active_boxes, K, n_src)`` and writes
    ``u_H_dev (n_tboxes, K, n_tgt)``, sharing every canonical orbit table load,
    CSR metadata load, and target-$S_d$ post-transform across all ``K`` RHSs.
    With ``fold=True`` mirrored neighbours share their products
    (:mod:`volumential.fmm.list1_fold`), one right-hand side after the other, in
    compiled C if ``backend="loopty-c"`` and else on *queue*.
    """
    _, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)

    if fold:
        from volumential.fmm.pde_conforming._orbit_fold import run_folded_orbit_list1

        evt_f = run_folded_orbit_list1(
            queue, src_l2_dev, orbit_tables, orbit_plan, u_H_dev, backend=backend,
            transform=transform, allocator=allocator,
            wait_for=collect_events(wait_for, box_disp_mass_dev),
        )
        return _maybe_add_disp_mass_batch(
            queue, u_H_dev, orbit_plan.n_tboxes, box_disp_mass_dev, csr_starts_dev,
            pair_sbox_dev, n_pairs, transform, evt_f,
        )

    val_dt = np.dtype(u_H_dev.dtype)
    n_rhs_val = int(src_l2_dev.shape[1])
    n_src_val = int(src_l2_dev.shape[2])
    n_tgt_val = int(u_H_dev.shape[2])
    n_tb = orbit_plan.n_tboxes
    kind, wg = resolve_transform_kind(queue, transform)
    tile_k_main = _choose_pde_batch_tile_k(n_rhs_val, kind, val_dt)
    wg_h = min(64, max(1, int(wg))) if kind == "gpu" else 1

    src_par_dev = orbit_tables.src_mode_parity_dev
    tgt_par_dev = orbit_tables.tgt_mode_parity_dev
    src_gather_dev = orbit_tables.src_perm_gather_dev
    assert src_par_dev is not None and tgt_par_dev is not None and src_gather_dev is not None

    src_perm_rows = (
        orbit_tables.src_perm_rows_dev
        if getattr(orbit_tables, "src_perm_rows_dev", ())
        else tuple(src_gather_dev[p_i] for p_i in range(int(src_gather_dev.shape[0])))
    )

    # Fast path 1: Low-launch CSR orbit-resident batched GEMM (only <= 6 launches total!)
    t_orbs_packed = getattr(orbit_tables, "T_orbits_packed_dev", None)
    if (
        orbit_plan.csr_groups
        and t_orbs_packed is not None
        and not orbit_tables.uses_svd
        and not orbit_tables.uses_fp16
    ):
        u_out = u_H_dev[:n_tb]
        has_id_grp = any(g.tgt_transform_id == 0 for g in orbit_plan.csr_groups)
        has_non_id = any(g.tgt_transform_id != 0 for g in orbit_plan.csr_groups)
        cur_wait: Sequence[cl.Event] | None = wait_for
        evt_c: cl.Event | None = None
        if not has_id_grp or kind == "cpu":
            evt_c = _zero_device_buffer(queue, u_out, cur_wait, transform=transform)
            cur_wait = [evt_c]

        u_pi_csr: pyopencl.array.Array | None = None
        box_range_batch: pyopencl.array.Array | None = None
        if has_non_id:
            u_pi_csr = cla.empty(
                queue, (n_tb, n_rhs_val, n_tgt_val), dtype=val_dt, allocator=allocator
            )
            box_range_batch = cla.to_device(
                queue,
                np.arange(
                    n_tb * n_rhs_val,
                    dtype=np.int64 if n_tb * n_rhs_val > _MAX_I32 else np.int32,
                ),
            )

        def _csr_sched(tk: int) -> Schedule:
            if kind == "cpu":
                return pde_orbit_list1_batch_csr_cpu_schedule(tk, val_dtype=val_dt)
            return pde_orbit_list1_batch_csr_gpu_schedule(tk, wg_h, val_dtype=val_dt)

        for grp in orbit_plan.csr_groups:
            target_buf = u_out if grp.tgt_transform_id == 0 else u_pi_csr
            assert target_buf is not None
            if kind == "cpu" and grp.tgt_transform_id != 0:
                evt_c = _zero_device_buffer(
                    queue, target_buf, cur_wait, transform=transform
                )
                cur_wait = [evt_c]
            evt_c = _launch_pde_tiled_k(
                queue,
                n_rhs_val,
                tile_k_main,
                _csr_sched,
                cur_wait,
                ("src_perm", "pair_sbox", "pair_oid", "pair_bcode", "pair_scale"),
                {
                    "n_rhs": n_rhs_val,
                    "n_src": n_src_val,
                    "n_tgt": n_tgt_val,
                    "src_l2": src_l2_dev,
                    "T_orbits": t_orbs_packed,
                    "src_perm": src_perm_rows[grp.perm_idx],
                    "src_par": src_par_dev,
                    "tgt_par": tgt_par_dev,
                    "pair_sbox": grp.pair_sbox_rows,
                    "pair_oid": grp.pair_oid_rows,
                    "pair_bcode": grp.pair_bcode_rows,
                    "pair_scale": grp.pair_scale_rows,
                    "u_H": target_buf,
                },
            )
            if grp.tgt_transform_id != 0:
                assert box_range_batch is not None
                pmat = orbit_tables.tgt_perm_mats_dev[grp.tgt_transform_id]
                assert pmat is not None
                evt_c = run_parity_matvec(
                    queue,
                    target_buf.reshape(n_tb * n_rhs_val, n_tgt_val),
                    pmat,
                    u_out.reshape(n_tb * n_rhs_val, n_tgt_val),
                    src_idx_dev=box_range_batch,
                    dst_idx_dev=box_range_batch,
                    accumulate=True,
                    transform=transform,
                    wait_for=[evt_c],
                )
            cur_wait = [evt_c]

        assert evt_c is not None
        if u_pi_csr is not None:
            u_pi_csr.add_event(evt_c)
            del u_pi_csr
        return _maybe_add_disp_mass_batch(
            queue,
            u_H_dev,
            n_tb,
            box_disp_mass_dev,
            csr_starts_dev,
            pair_sbox_dev,
            n_pairs,
            transform,
            evt_c,
        )

    # Fast path 2: Step-based batched orbit GEMM (FP16 unpacked, SVD, or non-CSR plans)
    u_out = u_H_dev[:n_tb]
    evt = _zero_device_buffer(queue, u_out, wait_for, transform=transform)
    if not orbit_plan.steps_by_tgt_tf:
        return evt

    svd_ranks = orbit_tables.svd_orbit_ranks
    svd_orbs_dev = orbit_tables.svd_orbits_dev
    t_orbs_dev = orbit_tables.T_orbits_dev
    fp16_bits_dev = orbit_tables.T_orbits_fp16_bits_dev
    fp16_scales_dev = orbit_tables.T_orbits_fp16_scales_dev

    fp16_unpack_buf: pyopencl.array.Array | None = None
    fp16_unpack_sched: Any = None
    last_unpacked_oid: int | None = None

    svd_tmp_buf: pyopencl.array.Array | None = None
    if svd_ranks and svd_orbs_dev:
        max_rank = max(svd_ranks.values())
        if max_rank > 0:
            max_p = max(
                int(s.n_pairs)
                for _, grp in orbit_plan.steps_by_tgt_tf
                for s in grp
                if s.orbit_id in svd_ranks
            )
            svd_tmp_buf = cla.empty(
                queue, (max_p * n_rhs_val * max_rank,), dtype=val_dt, allocator=allocator
            )

    has_non_id_tf = any(tf_id != 0 for tf_id, _ in orbit_plan.steps_by_tgt_tf)
    u_pi_dev: pyopencl.array.Array | None = None
    box_range_batch_s: pyopencl.array.Array | None = None
    if has_non_id_tf:
        u_pi_dev = cla.empty(
            queue, (n_tb, n_rhs_val, n_tgt_val), dtype=val_dt, allocator=allocator
        )
        box_range_batch_s = cla.to_device(
            queue,
            np.arange(
                n_tb * n_rhs_val,
                dtype=np.int64 if n_tb * n_rhs_val > _MAX_I32 else np.int32,
            ),
        )

    use_outer_gpu = kind == "gpu" and n_tgt_val >= 64 and wg >= 32
    op_th = 2
    max_wg_l0 = _dev_max_wg_l0(queue)
    op_wg = (
        64
        if (
            max_wg_l0 >= 512
            and n_tgt_val >= 128
            and (n_tgt_val % 128) * 8 <= n_tgt_val
        )
        else 32
    )
    tile_k_outer = min(
        tile_k_main, max(1, _OUTER_ACC_BUDGET_BYTES // (op_th * int(val_dt.itemsize)))
    )
    op_bn = op_th * op_wg
    n_gh_op = n_tgt_val // op_bn if use_outer_gpu else 0
    h_main_op = n_gh_op * op_bn
    h_rem_op = n_tgt_val - h_main_op

    def _get_dense_orbit_dev(oid: int, cur_evt: cl.Event) -> tuple[pyopencl.array.Array, cl.Event]:
        nonlocal fp16_unpack_buf, fp16_unpack_sched, last_unpacked_oid
        if t_orbs_dev is not None and oid in t_orbs_dev:
            return t_orbs_dev[oid], cur_evt
        assert fp16_bits_dev is not None and fp16_scales_dev is not None
        if fp16_unpack_buf is None:
            fp16_unpack_buf = cla.empty(
                queue, (n_src_val, n_tgt_val), dtype=np.float32, allocator=allocator
            )
            fp16_unpack_sched = select_2d_schedule(
                pde_unpack_fp16_col_scaled_schedule,
                queue,
                transform,
                n_tgt_val,
                n_src_val,
            )
        if last_unpacked_oid != oid:
            cur_evt = fp16_unpack_sched.launch(
                queue,
                wait_for=[cur_evt],
                auto_events=True,
                in_bits=fp16_bits_dev[oid],
                col_scales=fp16_scales_dev[oid],
                out=fp16_unpack_buf,
            )
            last_unpacked_oid = oid
        return fp16_unpack_buf, cur_evt

    for tf_id, steps in orbit_plan.steps_by_tgt_tf:
        if tf_id == 0:
            u_accum = u_out
        else:
            assert u_pi_dev is not None
            evt = _zero_device_buffer(queue, u_pi_dev, [evt], transform=transform)
            u_accum = u_pi_dev

        for step in steps:
            oid = step.orbit_id
            bc_u8 = np.uint8(step.b_code)
            src_perm_row = src_perm_rows[step.perm_idx]

            if oid in svd_ranks:
                rank_o = int(svd_ranks[oid])
                if rank_o <= 0:
                    continue
                assert svd_orbs_dev is not None and svd_tmp_buf is not None
                u_orb_dev, v_orb_dev = svd_orbs_dev[oid]
                tmp_view = svd_tmp_buf[: step.n_pairs * n_rhs_val * rank_o].reshape(
                    step.n_pairs, n_rhs_val, rank_o
                )
                evt = _launch_pde_tiled_k(
                    queue,
                    n_rhs_val,
                    tile_k_main,
                    lambda tk: pde_orbit_list1_batch_svd_project_schedule(
                        kind, tk, wg_h, val_dtype=val_dt
                    ),
                    [evt],
                    ("src_perm", "sbox_idx"),
                    {
                        "n_rhs": n_rhs_val,
                        "n_src": n_src_val,
                        "n_rank": rank_o,
                        "b_code": bc_u8,
                        "src_l2": src_l2_dev,
                        "U_orb": u_orb_dev,
                        "src_perm": src_perm_row,
                        "src_par": src_par_dev,
                        "sbox_idx": step.sbox_idx_dev,
                        "scale": step.scale_dev,
                        "tmp": tmp_view,
                    },
                )
                evt = _launch_pde_tiled_k(
                    queue,
                    n_rhs_val,
                    tile_k_main,
                    lambda tk: pde_orbit_list1_batch_svd_reconstruct_schedule(
                        kind, tk, wg_h, val_dtype=val_dt
                    ),
                    [evt],
                    ("tbox_idx",),
                    {
                        "n_rhs": n_rhs_val,
                        "n_rank": rank_o,
                        "n_tgt": n_tgt_val,
                        "b_code": bc_u8,
                        "tmp": tmp_view,
                        "V_orb": v_orb_dev,
                        "tgt_par": tgt_par_dev,
                        "tbox_idx": step.tbox_idx_dev,
                        "u_H": u_accum,
                    },
                )
                continue

            t_orb_dev, evt = _get_dense_orbit_dev(oid, evt)
            if use_outer_gpu and n_gh_op > 0:
                evt = _launch_pde_tiled_k(
                    queue,
                    n_rhs_val,
                    tile_k_outer,
                    lambda tk: pde_orbit_list1_batch_outer_gpu_schedule(
                        tk, op_th, op_wg, val_dtype=val_dt
                    ),
                    [evt],
                    ("src_perm", "tbox_idx", "sbox_idx"),
                    {
                        "n_rhs": n_rhs_val,
                        "n_src": n_src_val,
                        "n_tgt": n_tgt_val,
                        "n_gh": n_gh_op,
                        "b_code": bc_u8,
                        "src_l2": src_l2_dev,
                        "T_orb": t_orb_dev,
                        "src_perm": src_perm_row,
                        "src_par": src_par_dev,
                        "tgt_par": tgt_par_dev,
                        "tbox_idx": step.tbox_idx_dev,
                        "sbox_idx": step.sbox_idx_dev,
                        "scale": step.scale_dev,
                        "u_H": u_accum,
                    },
                )
                if h_rem_op > 0:
                    evt = _launch_pde_tiled_k(
                        queue,
                        n_rhs_val,
                        tile_k_main,
                        lambda tk: pde_orbit_list1_batch_tiled_schedule(
                            "gpu", tk, wg_h, val_dtype=val_dt
                        ),
                        [evt],
                        ("src_perm", "tbox_idx", "sbox_idx"),
                        {
                            "n_rhs": n_rhs_val,
                            "n_src": n_src_val,
                            "n_tgt": n_tgt_val,
                            "n_h": h_rem_op,
                            "h_offset": h_main_op,
                            "b_code": bc_u8,
                            "src_l2": src_l2_dev,
                            "T_orb": t_orb_dev,
                            "src_perm": src_perm_row,
                            "src_par": src_par_dev,
                            "tgt_par": tgt_par_dev,
                            "tbox_idx": step.tbox_idx_dev,
                            "sbox_idx": step.sbox_idx_dev,
                            "scale": step.scale_dev,
                            "u_H": u_accum,
                        },
                    )
            else:
                evt = _launch_pde_tiled_k(
                    queue,
                    n_rhs_val,
                    tile_k_main,
                    lambda tk: pde_orbit_list1_batch_tiled_schedule(
                        kind, tk, wg_h, val_dtype=val_dt
                    ),
                    [evt],
                    ("src_perm", "tbox_idx", "sbox_idx"),
                    {
                        "n_rhs": n_rhs_val,
                        "n_src": n_src_val,
                        "n_tgt": n_tgt_val,
                        "n_h": n_tgt_val,
                        "h_offset": 0,
                        "b_code": bc_u8,
                        "src_l2": src_l2_dev,
                        "T_orb": t_orb_dev,
                        "src_perm": src_perm_row,
                        "src_par": src_par_dev,
                        "tgt_par": tgt_par_dev,
                        "tbox_idx": step.tbox_idx_dev,
                        "sbox_idx": step.sbox_idx_dev,
                        "scale": step.scale_dev,
                        "u_H": u_accum,
                    },
                )

        if tf_id != 0:
            assert u_pi_dev is not None and box_range_batch_s is not None
            pmat = orbit_tables.tgt_perm_mats_dev[tf_id]
            assert pmat is not None
            evt = run_parity_matvec(
                queue,
                u_pi_dev.reshape(n_tb * n_rhs_val, n_tgt_val),
                pmat,
                u_out.reshape(n_tb * n_rhs_val, n_tgt_val),
                src_idx_dev=box_range_batch_s,
                dst_idx_dev=box_range_batch_s,
                accumulate=True,
                transform=transform,
                wait_for=[evt],
            )

    if u_pi_dev is not None:
        u_pi_dev.add_event(evt)
        del u_pi_dev
    if svd_tmp_buf is not None:
        svd_tmp_buf.add_event(evt)
        del svd_tmp_buf
    if fp16_unpack_buf is not None:
        fp16_unpack_buf.add_event(evt)
        del fp16_unpack_buf

    return _maybe_add_disp_mass_batch(
        queue,
        u_H_dev,
        n_tb,
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )


def run_case_list1_batch(
    queue: cl.CommandQueue,
    src_l2_dev: pyopencl.array.Array,
    T_cases_T_dev: pyopencl.array.Array | Mapping[int, pyopencl.array.Array] | None,
    T_cases_T_host: Mapping[int, np.ndarray] | None,
    stream_plan: PDEList1StreamPlan,
    u_H_dev: pyopencl.array.Array,
    *,
    box_disp_mass_dev: pyopencl.array.Array | None = None,
    csr_starts_dev: pyopencl.array.Array | None = None,
    pair_sbox_dev: pyopencl.array.Array | None = None,
    n_pairs: int = 0,
    transform: str = "auto",
    allocator: Any = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Execute batched multi-RHS dense case-grouped List 1 sharing ``T_case`` across ``K`` RHSs."""
    _, cla = _require_pyopencl()
    if u_H_dev.size == 0:
        return _noop_marker(queue, u_H_dev, wait_for, src_l2_dev, box_disp_mass_dev)
    val_dt = np.dtype(u_H_dev.dtype)
    n_rhs_val = int(src_l2_dev.shape[1])
    n_tb = stream_plan.n_tboxes
    u_out = u_H_dev[:n_tb]
    evt = _zero_device_buffer(queue, u_out, wait_for, transform=transform)
    kind, wg = resolve_transform_kind(queue, transform)
    tile_k_main = _choose_pde_batch_tile_k(n_rhs_val, kind, val_dt)
    wg_h = min(64, max(1, int(wg))) if kind == "gpu" else 1

    for step in stream_plan.steps:
        cid = step.case_id
        t_case_dev: pyopencl.array.Array
        uploaded = False
        if isinstance(T_cases_T_dev, cla.Array) or (
            T_cases_T_dev is not None and cid in T_cases_T_dev
        ):
            t_case_dev = T_cases_T_dev[cid]
        else:
            assert T_cases_T_host is not None
            t_case_dev = cla.to_device(
                queue, np.ascontiguousarray(T_cases_T_host[cid], dtype=val_dt), allocator=allocator
            )
            uploaded = True
        evt = _launch_pde_tiled_k(
            queue,
            n_rhs_val,
            tile_k_main,
            lambda tk: pde_stream_case_list1_batch_tiled_schedule(
                kind, tk, wg_h, val_dtype=val_dt
            ),
            [evt],
            ("tbox_idx", "sbox_idx"),
            {
                "n_rhs": n_rhs_val,
                "n_src": int(src_l2_dev.shape[2]),
                "n_tgt": int(u_out.shape[2]),
                "src_l2": src_l2_dev,
                "T_case": t_case_dev,
                "tbox_idx": step.tbox_idx_dev,
                "sbox_idx": step.sbox_idx_dev,
                "scale": step.scale_dev,
                "u_H": u_out,
            },
        )
        if uploaded:
            t_case_dev.add_event(evt)
            del t_case_dev

    return _maybe_add_disp_mass_batch(
        queue,
        u_H_dev,
        n_tb,
        box_disp_mass_dev,
        csr_starts_dev,
        pair_sbox_dev,
        n_pairs,
        transform,
        evt,
    )


# }}}


__all__ = [
    "PDEList1CPUPlan",
    "PDEList1CPUTileBucket",
    "PDEList1GPUBucket",
    "PDEList1GPUPlan",
    "PDEList1OrbitCSRGroup",
    "PDEList1OrbitPlan",
    "PDEList1OrbitStep",
    "PDEList1SVDFactors",
    "PDEList1StreamPlan",
    "PDEList1StreamStep",
    "build_pde_list1_cpu_plan",
    "build_pde_list1_gpu_plan",
    "build_pde_list1_orbit_plan",
    "build_pde_list1_stream_plan",
    "pad_2d_host_for_gemm",
    "pde_box_disp_mass",
    "pde_box_disp_mass_batch",
    "pde_box_disp_mass_batch_schedule",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_batch",
    "pde_compressed_list1_add_disp_batch_schedule",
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
    "pde_direct_add_l2p_batch",
    "pde_direct_add_l2p_batch_schedule",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_batch_box_scale",
    "pde_extract_modes_batch_box_scale_schedule",
    "pde_extract_modes_box_scale",
    "pde_extract_modes_box_scale_schedule",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_batch",
    "pde_gather_scale_slice_batch_schedule",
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
    "pde_octant_butterfly_scatter_batch",
    "pde_octant_butterfly_scatter_batch_schedule",
    "pde_octant_butterfly_scatter_schedule",
    "pde_orbit_list1_batch_csr_cpu",
    "pde_orbit_list1_batch_csr_cpu_schedule",
    "pde_orbit_list1_batch_csr_gpu",
    "pde_orbit_list1_batch_csr_gpu_schedule",
    "pde_orbit_list1_batch_outer_gpu",
    "pde_orbit_list1_batch_outer_gpu_schedule",
    "pde_orbit_list1_batch_svd_project",
    "pde_orbit_list1_batch_svd_project_schedule",
    "pde_orbit_list1_batch_svd_reconstruct",
    "pde_orbit_list1_batch_svd_reconstruct_schedule",
    "pde_orbit_list1_batch_tiled",
    "pde_orbit_list1_batch_tiled_schedule",
    "pde_orbit_list1_csr",
    "pde_orbit_list1_csr_schedule",
    "pde_orbit_list1_flat",
    "pde_orbit_list1_flat_schedule",
    "pde_orbit_list1_outer_gpu",
    "pde_orbit_list1_outer_gpu_schedule",
    "pde_orbit_list1_svd_project",
    "pde_orbit_list1_svd_project_schedule",
    "pde_orbit_list1_svd_reconstruct",
    "pde_orbit_list1_svd_reconstruct_schedule",
    "pde_orbit_list1_tiled",
    "pde_orbit_list1_tiled_schedule",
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
    "pde_stream_case_list1_batch_tiled",
    "pde_stream_case_list1_batch_tiled_schedule",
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
    "run_box_disp_mass_batch",
    "run_case_list1_batch",
    "run_compressed_list1_csr",
    "run_dense_gemm_gpu",
    "run_direct_add_l2p",
    "run_direct_add_l2p_batch",
    "run_extract_modes",
    "run_extract_modes_batch",
    "run_fp16_case_list1",
    "run_gather_scale_slice",
    "run_gather_scale_slice_batch",
    "run_octant_butterfly_scatter",
    "run_octant_butterfly_scatter_batch",
    "run_orbit_resident_list1",
    "run_orbit_resident_list1_batch",
    "run_parity_matvec",
    "run_resident_case_list1_gpu",
    "run_resident_hybrid_list1",
    "run_streamed_list1",
    "run_svd_list1_steps",
    "run_verify_canonical_weights",
]
