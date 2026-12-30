# SPDX-License-Identifier: MIT
# ruff: noqa: N803
# pyright: reportInvalidTypeForm=false
"""Mathematically natural Loopty ``@kernel`` definitions for PDE-conforming FMM.

Replaces the 51 legacy cloned kernels (``_box_scale``, ``_out_scale``,
``_batch``, ``_tiled``, ``_outer_gpu``, ``_tail_gpu``, ``_cpu``/``_gpu``) with
25 natural mathematical ``@kernel`` operators parameterized by ``DType`` and
``Const[bool | int]``, plus schedule-derived compatibility views built via
:meth:`~loopty.Schedule.scale_output`, :meth:`~loopty.Schedule.batch`, and
:meth:`~loopty.Schedule.split` (``tail="peel"``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.math import bit_and, bit_xor, exp2, imag, real, rshift, where


T_val = DType("T_val", default=Real, kind="inexact")
T_in = DType("T_in", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")
T_scale = DType("T_scale", default=Real, kind="inexact")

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
    n_slots,
    n_lanes,
    reg_m,
    wg_m,
    n_m_pad,
    n_k_pad,
    n_n_pad,
    n_rank,
    n_orbits,
    n_rhs,
) = dims(
    "n_boxes n_q n_modes n_src n_x_boxes n_in n_out n_out_boxes "
    "n_par n_oct n_pts n_active_boxes n_cases n_tgt n_tboxes n_b "
    "max_pairs n_loc_boxes n_copy n_lev_boxes n_slice n_g n_p tile_b k_max "
    "n_slots n_lanes reg_m wg_m n_m_pad n_k_pad n_n_pad n_rank n_orbits n_rhs"
)


def _bd_parity_sign_expr(b_code: Any, par: Any) -> Any:
    """Compute reflection parity sign ``(-1)**popcount((b_code & 7) & par)``."""
    bits = bit_and(bit_and(b_code, np.uint8(7)), par)
    odd = bit_and(
        bit_xor(bit_xor(bits, rshift(bits, np.uint8(1))), rshift(bits, np.uint8(2))),
        np.uint8(1),
    )
    return where(odd == np.uint8(0), 1.0, -1.0)


class _DerivedKernel:
    """Schedule-derived kernel view exposing ``.term`` and ``.specialize(...)``.

    Avoids defining cloned ``@kernel`` bodies for epilogue-scaled, batched,
    outer-tiled, or tail-peeled variants while keeping full compatibility with
    callers that inspect ``.term`` or call ``.specialize(...)``.
    """

    def __init__(
        self,
        name: str,
        doc: str,
        builder: Callable[..., Any],
        *,
        default_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.__name__ = name
        self.__qualname__ = name
        self.__doc__ = doc
        self._builder = builder
        self._default_kwargs = dict(default_kwargs or {})
        self._cached_source: Any = None

    def _source(self) -> Any:
        if self._cached_source is None:
            self._cached_source = self._builder(**self._default_kwargs)
        return self._cached_source

    @property
    def term(self) -> Any:
        """Return the transformed Loopty IR ``Term`` for obligation checking."""
        return self._source().term

    def specialize(self, mapping: Any = None, /, **kwargs: Any) -> Any:
        """Return a specialized Loopty ``TermKernel`` or ``Kernel``."""
        merged = dict(self._default_kwargs)
        if mapping is not None:
            merged.update(mapping)
        merged.update(kwargs)
        return self._builder(**merged)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._source(), item)


# {{{ 1. Auxiliary, mode extraction, verification, and binary16 unpack (9 @kernels)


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
    """Reduce max mismatch between unweighted ``src_w`` and ``src_f`` on a fixed
    grid.
    """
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
            exp_u = bit_and(rshift(bits, np.uint16(10)), np.uint16(31))
            mant_u = bit_and(bits, np.uint16(1023))
            mag = where(
                exp_u > np.uint16(0),
                (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
                * exp2(exp_u - np.float32(15.0)),
                mant_u * np.float32(1.0 / 16777216.0),
            )
            signed_s = where(sign != np.uint16(0), np.float32(0.0) - s, s)
            out[m, h] = mag * signed_s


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
def pde_compressed_list1_add_disp(
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_active_boxes], T_val],
    u_H_col0: Arr[Fin[n_tboxes], T_val],
):
    """Add per-pair 2D Laplace rank-1 displacement masses into constant mode ``u_H[:,
    0]``.
    """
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
    """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter.
    """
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


# }}}


# {{{ 2. Parity-blocked CSR matvec & GPU parity-block GEMM (4 @kernels)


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


# }}}


# {{{ 3. Non-orbit List 1: CSR, local, tiled, streamed, GEMM, SVD (8 @kernels)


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
    """Accumulate compressed List 1 CSR pairs directly into ``u_H (n_tboxes,
    n_tgt)``.
    """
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
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``T_cases_T``.
    """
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
def _pde_compressed_list1_tiled_base(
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
    cpu_order: Const[bool] = False,
):
    """Unified shared-stencil box-tiled List 1 kernel (CPU & GPU schedules)."""
    for g in tbox_idx.dom:
        if cpu_order:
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
        else:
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
    """2D ``__local`` K-tiled register-blocked case-GEMM accumulating ``T_case`` into
    ``u_H``.
    """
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
                                    acc[lm_r, ln_r, r_r, c_r] += (
                                        a_r
                                        * T_case[
                                            n_gk * bk + kr,
                                            gh * bn + c_r * wg_n + ln_r,
                                        ]
                                    )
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
    """Register-tiled coalesced SVD stage-1 projection ``tmp = (scale * src_l2) @
    U_case``.
    """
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
    """Register-tiled coalesced SVD stage-2 accumulation ``u_H[tbox] += tmp @
    V_case``.
    """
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


# }}}


# {{{ 4. Orbit-resident B_d List 1: CSR, flat step, SVD (4 @kernels)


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
    """Accumulate orbit-resident List 1 CSR pairs for one target :math:`S_d`
    transform.
    """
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
    """Accumulate one canonical-orbit List 1 case step using 6-bit :math:`B_d` code.
    """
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
    """Orbit-resident SVD stage-1 projection applying :math:`B_d` source transform.
    """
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


# {{{ 5. Schedule-derived & Const-specialized compatibility kernel views (0 new
# @kernels)


def _filter_spec(kern: Any, kwargs: dict[str, Any]) -> Any:
    """Apply only the specialization keys recognized by *kern*."""
    allowed = {tp.name for tp in getattr(kern, "type_params", ())} | set(
        getattr(kern, "const_params", ())
    )
    spec = {k: v for k, v in kwargs.items() if k in allowed}
    return kern.specialize(**spec) if spec else kern


def _derived_batch_source(
    base_kern: Any,
    *,
    axis_name: str,
    axis: int,
    shared_arrays: tuple[str, ...],
    extra_transform: Callable[[Schedule], Schedule] | None = None,
    fixed_spec: dict[str, Any] | None = None,
) -> Callable[..., Any]:
    """Return a builder producing a ``Schedule.batch``-lifted ``TermKernel``."""

    def _build(**kwargs: Any) -> Any:
        merged = dict(fixed_spec or {})
        merged.update(kwargs)
        k = _filter_spec(base_kern, merged)
        sched = Schedule(k, target="opencl")
        if extra_transform is not None:
            sched = extra_transform(sched)
        return sched.batch(
            n_rhs, axis_name=axis_name, axis=axis, shared_arrays=shared_arrays
        ).source

    return _build


pde_extract_modes_box_scale = _DerivedKernel(
    "pde_extract_modes_box_scale",
    "Gather selected Chebyshev modes from ``q^d`` tensors with per-box scaling.",
    lambda **kw: (
        Schedule(_filter_spec(pde_extract_modes, kw), target="opencl")
        .scale_output("box_scale", axis=0)
        .source
    ),
)

pde_extract_modes_batch_box_scale = _DerivedKernel(
    "pde_extract_modes_batch_box_scale",
    "Gather selected Chebyshev modes across ``n_rhs`` RHSs with per-box scaling.",
    _derived_batch_source(
        pde_extract_modes,
        axis_name="k",
        axis=0,
        shared_arrays=("mode_idx", "box_scale"),
        extra_transform=lambda s: s.scale_output("box_scale", axis=0),
    ),
)

def _parity_matvec_out_scale_source(**kw: Any) -> Any:
    """Build specialized ``pde_parity_matvec`` with ``out_scale`` epilogue."""
    sched = Schedule(
        _filter_spec(pde_parity_matvec, {**kw, "accumulate": False}),
        target="opencl",
    )
    acc = bool(kw.get("accumulate", False))
    if "T_val" in kw:
        return sched.scale_output(
            ("out_scale", (1, np.dtype(kw["T_val"]))), accumulate=acc
        ).source
    return sched.scale_output("out_scale", axis=1, accumulate=acc).source


pde_parity_matvec_out_scale = _DerivedKernel(
    "pde_parity_matvec_out_scale",
    "Apply a parity-blocked CSR matrix with per-output-row scaling.",
    _parity_matvec_out_scale_source,
)

pde_box_disp_mass_batch = _DerivedKernel(
    "pde_box_disp_mass_batch",
    "Compute per-box 2D Laplace rank-1 displacement masses for ``n_rhs`` RHSs.",
    _derived_batch_source(
        pde_box_disp_mass,
        axis_name="k",
        axis=0,
        shared_arrays=("disp_w_src", "box_scale"),
    ),
)

pde_compressed_list1_add_disp_batch = _DerivedKernel(
    "pde_compressed_list1_add_disp_batch",
    "Add per-pair 2D Laplace rank-1 displacement masses into ``u_H[:, :, 0]``.",
    _derived_batch_source(
        pde_compressed_list1_add_disp,
        axis_name="k",
        axis=-1,
        shared_arrays=("pair_sbox",),
    ),
)

pde_direct_add_l2p_batch = _DerivedKernel(
    "pde_direct_add_l2p_batch",
    "Add ``rscale``-scaled local-expansion prefix into batched ``u_H``.",
    _derived_batch_source(
        pde_direct_add_l2p,
        axis_name="k",
        axis=0,
        shared_arrays=("tgt_pos", "loc_idx", "h_scale"),
    ),
)

pde_gather_scale_slice_batch = _DerivedKernel(
    "pde_gather_scale_slice_batch",
    "Gather and scale a column slice of batched local expansions.",
    _derived_batch_source(
        pde_gather_scale_slice,
        axis_name="rhs",
        axis=0,
        shared_arrays=("loc_idx", "slice_scale"),
    ),
)

pde_compressed_list1_cpu_tiled = _pde_compressed_list1_tiled_base.specialize(
    cpu_order=True
)
pde_compressed_list1_gpu_tiled = _pde_compressed_list1_tiled_base.specialize(
    cpu_order=False
)

pde_compressed_list1_gpu_tiled_tail = _DerivedKernel(
    "pde_compressed_list1_gpu_tiled_tail",
    "Offset-aware 1-harmonic tail view for shared-stencil GPU List 1.",
    lambda **kw: _filter_spec(pde_compressed_list1_gpu_tiled, kw),
    default_kwargs={"tile_b": 8},
)

pde_stream_case_list1_tiled = _DerivedKernel(
    "pde_stream_case_list1_tiled",
    "Register-tiled single-case List 1 view over ``pde_stream_case_list1``.",
    lambda **kw: _filter_spec(pde_stream_case_list1, kw),
)

pde_list1_svd_project_tail_gpu = _DerivedKernel(
    "pde_list1_svd_project_tail_gpu",
    "Offset-aware tail view for SVD stage-1 projection.",
    lambda **kw: _filter_spec(pde_list1_svd_project, kw),
    default_kwargs={"tile_b": 8},
)
pde_list1_svd_reconstruct_tail_gpu = _DerivedKernel(
    "pde_list1_svd_reconstruct_tail_gpu",
    "Offset-aware tail view for SVD stage-2 reconstruction.",
    lambda **kw: _filter_spec(pde_list1_svd_reconstruct, kw),
    default_kwargs={"tile_b": 8},
)

_ORBIT_CSR_SHARED = (
    "T_orbits",
    "src_perm",
    "src_par",
    "tgt_par",
    "pair_sbox",
    "pair_oid",
    "pair_bcode",
    "pair_scale",
)
_ORBIT_FLAT_SHARED = (
    "T_orb",
    "src_perm",
    "src_par",
    "tgt_par",
    "tbox_idx",
    "sbox_idx",
    "scale",
)

pde_orbit_list1_batch_csr_cpu = _DerivedKernel(
    "pde_orbit_list1_batch_csr_cpu",
    "CPU multi-RHS orbit-resident List 1 CSR view over ``pde_orbit_list1_csr``.",
    _derived_batch_source(
        pde_orbit_list1_csr, axis_name="k", axis=0, shared_arrays=_ORBIT_CSR_SHARED
    ),
)
pde_orbit_list1_batch_csr_gpu = _DerivedKernel(
    "pde_orbit_list1_batch_csr_gpu",
    "GPU multi-RHS orbit-resident List 1 CSR view over ``pde_orbit_list1_csr``.",
    _derived_batch_source(
        pde_orbit_list1_csr, axis_name="k", axis=0, shared_arrays=_ORBIT_CSR_SHARED
    ),
)

pde_orbit_list1_tiled = _DerivedKernel(
    "pde_orbit_list1_tiled",
    "Register-tiled orbit-resident List 1 view over ``pde_orbit_list1_flat``.",
    lambda **kw: _filter_spec(pde_orbit_list1_flat, kw),
)
pde_orbit_list1_batch_tiled = _DerivedKernel(
    "pde_orbit_list1_batch_tiled",
    "Step-based batched orbit-resident List 1 view over ``pde_orbit_list1_flat``.",
    _derived_batch_source(
        pde_orbit_list1_flat, axis_name="k", axis=0, shared_arrays=_ORBIT_FLAT_SHARED
    ),
)
pde_orbit_list1_batch_svd_project = _DerivedKernel(
    "pde_orbit_list1_batch_svd_project",
    "Batched orbit-resident SVD stage-1 projection view.",
    _derived_batch_source(
        pde_orbit_list1_svd_project,
        axis_name="rhs",
        axis=0,
        shared_arrays=("U_orb", "src_perm", "src_par", "sbox_idx", "scale"),
        fixed_spec={"tile_b": 1},
    ),
)
pde_orbit_list1_batch_svd_reconstruct = _DerivedKernel(
    "pde_orbit_list1_batch_svd_reconstruct",
    "Batched orbit-resident SVD stage-2 reconstruction view.",
    _derived_batch_source(
        pde_orbit_list1_svd_reconstruct,
        axis_name="rhs",
        axis=0,
        shared_arrays=("V_orb", "tgt_par", "tbox_idx"),
        fixed_spec={"tile_b": 1},
    ),
)

# }}}
