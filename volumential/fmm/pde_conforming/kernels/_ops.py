# SPDX-License-Identifier: MIT
# ruff: noqa: B023, N803
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Mathematically natural Loopty ``@kernel`` definitions for PDE-conforming FMM."""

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
    n_boxes, n_q, n_modes, n_src, n_x_boxes, n_in, n_out, n_out_boxes,
    n_par, n_oct, n_pts, n_active_boxes, n_cases, n_tgt, n_tboxes, n_b,
    max_pairs, n_loc_boxes, n_copy, n_lev_boxes, n_slice, n_g, n_p, tile_b,
    k_max, n_slots, n_lanes, reg_m, wg_m, n_m_pad, n_k_pad, n_n_pad,
    n_rank, n_orbits, n_rhs,
) = dims(
    "n_boxes n_q n_modes n_src n_x_boxes n_in n_out n_out_boxes "
    "n_par n_oct n_pts n_active_boxes n_cases n_tgt n_tboxes n_b "
    "max_pairs n_loc_boxes n_copy n_lev_boxes n_slice n_g n_p tile_b k_max "
    "n_slots n_lanes reg_m wg_m n_m_pad n_k_pad n_n_pad n_rank n_orbits n_rhs"
)


def _bd_parity_sign_expr(b_code: Any, par: Any) -> Any:
    bits = bit_and(bit_and(b_code, np.uint8(7)), par)
    odd = bit_and(
        bit_xor(bit_xor(bits, rshift(bits, np.uint8(1))), rshift(bits, np.uint8(2))),
        np.uint8(1),
    )
    return where(odd == np.uint8(0), 1.0, -1.0)


def _emit_2d_gemm_body(
    acc: Any, n_gk: Any, bm: Any, bn: Any, wg_m: Any, wg_n: Any, bk: Any,
    load_a: Callable[[Any, Any, Any, Any], Any],
    load_b: Callable[[Any, Any, Any, Any], Any],
    store_c: Callable[[Any, Any, Any, Any, Any], None],
    rem_fn: Callable[[Any, Any, Any, Any, Any], None] | None = None,
) -> None:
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
                    a_loc[r_a * wg_m + lm_a, ln_a] = load_a(gk, r_a, lm_a, ln_a)
        for lm_b in b_loc.dom:
            for ln_b in acc.dom[0]:
                for c_b in acc.dom[0, ln_b, 0]:
                    b_loc[lm_b, c_b * wg_n + ln_b] = load_b(gk, lm_b, c_b, ln_b)
        for lm_c in acc.dom:
            for ln_c in acc.dom[lm_c]:
                for kk in b_loc.dom:
                    for r_c in acc.dom[lm_c, ln_c]:
                        a_v = a_loc[r_c * wg_m + lm_c, kk]
                        for c_c in acc.dom[lm_c, ln_c, r_c]:
                            acc[lm_c, ln_c, r_c, c_c] += (
                                a_v * b_loc[kk, c_c * wg_n + ln_c]
                            )
    if rem_fn is not None:
        rem_fn(acc, n_gk, bk, wg_m, wg_n)
    for lm_w in acc.dom:
        for ln_w in acc.dom[lm_w]:
            for r_w in acc.dom[lm_w, ln_w]:
                for c_w in acc.dom[lm_w, ln_w, r_w]:
                    store_c(lm_w, ln_w, r_w, c_w, acc[lm_w, ln_w, r_w, c_w])


class _DerivedKernel:
    """Schedule-derived kernel view exposing ``.term`` and ``.specialize(...)``."""

    def __init__(
        self, name: str, doc: str, builder: Callable[..., Any], *,
        default_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.__name__ = self.__qualname__ = name
        self.__doc__, self._builder = doc, builder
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
        return self._builder(**{**self._default_kwargs, **(mapping or {}), **kwargs})

    def __getattr__(self, item: str) -> Any:
        return getattr(self._source(), item)


@kernel
def pde_extract_modes(
    n_q: Nat, n_modes: Nat, x: Arr[Fin[n_boxes], Fin[n_q], T_val],
    mode_idx: Arr[Fin[n_modes], Fin[n_q]],
    out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Gather selected Chebyshev modal indices from full ``q^d`` box tensors."""
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = x[b, mode_idx[m]]


@kernel
def pde_zero_2d(n_tgt: Nat, out: Arr[Fin[n_tboxes], Fin[n_tgt], T_val]):
    """Zero a 2D (possibly strided) device array."""
    for b in out.dom:
        for h in out.dom[b]:
            out[b, h] = 0.0


@kernel
def pde_verify_canonical_weights(
    n_q: Nat, n_b_iters: Nat, n_t_iters: Nat, b_off: Nat, t_off: Nat,
    src_w: Arr[Fin[n_pts], T_val], src_f: Arr[Fin[n_pts], T_val],
    box_gidx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    inv_w_unit: Arr[Fin[n_q], Real], inv_box_vol: Arr[Fin[n_active_boxes], Real],
    slot_diff: Arr[Fin[n_slots], Fin[n_lanes], Real],
    slot_ref: Arr[Fin[n_slots], Fin[n_lanes], Real],
    *, n_slots: Const[int] = 256, n_lanes: Const[int] = 64,
    is_complex: Const[bool] = False,
):
    """Reduce max mismatch between unweighted ``src_w`` and ``src_f``."""
    for slot in slot_diff.dom:
        for lane in slot_diff.dom[slot]:
            if (
                n_b_iters > 0 and n_t_iters > 0 and b_off >= 0 and t_off >= 0
                and b_off + n_b_iters * n_slots <= n_active_boxes
                and t_off + n_t_iters * n_lanes <= n_q
            ):
                def _d(kb: Any, kt: Any) -> Any:
                    bi, ti = b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane
                    gi, sc = box_gidx[bi, ti], inv_box_vol[bi] * inv_w_unit[ti]
                    w, f = src_w[gi], src_f[gi]
                    if is_complex:
                        return (
                            abs(real(w) * sc - real(f)) + abs(imag(w) * sc - imag(f))
                        )
                    return abs(w * sc - f)

                def _r(kb: Any, kt: Any) -> Any:
                    f = src_f[box_gidx[
                        b_off + kb * n_slots + slot, t_off + kt * n_lanes + lane
                    ]]
                    return abs(real(f)) + abs(imag(f)) if is_complex else abs(f)

                slot_diff[slot, lane] = reduce_max(
                    _d(kb, kt) for kb in Fin[n_b_iters] for kt in Fin[n_t_iters]
                )
                slot_ref[slot, lane] = reduce_max(
                    _r(kb, kt) for kb in Fin[n_b_iters] for kt in Fin[n_t_iters]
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
            s, bits = col_scales[h], in_bits[m, h]
            sign = rshift(bits, np.uint16(15))
            exp_u = bit_and(rshift(bits, np.uint16(10)), np.uint16(31))
            mant_u = bit_and(bits, np.uint16(1023))
            mag = where(
                exp_u > np.uint16(0),
                (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
                * exp2(exp_u - np.float32(15.0)),
                mant_u * np.float32(1.0 / 16777216.0),
            )
            out[m, h] = mag * where(sign != np.uint16(0), np.float32(0.0) - s, s)


@kernel
def pde_box_disp_mass(
    n_src: Nat, src_act: Arr[Fin[n_boxes], Fin[n_src], T_val],
    disp_w_src: Arr[Fin[n_src], T_val], box_scale: Arr[Fin[n_boxes], T_val],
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
    """Add per-pair 2D Laplace rank-1 displacement masses into ``u_H[:, 0]``."""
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
    n_slice: Nat, local_exps: Arr[Fin[n_loc_boxes], Fin[n_slice], T_in],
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
    n_q: Nat, n_par: Nat, n_oct: Nat,
    y_oct: Arr[Fin[n_boxes], Fin[n_par], Fin[n_oct], T_val],
    node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],
    node_par_signs: Arr[Fin[n_q], Fin[n_par], T_val],
    tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_out], *, accumulate: Const[bool] = False,
):
    """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors."""
    for b in y_oct.dom:
        for t in node_oct_idx.dom:
            val = reduce_sum(
                node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                for p in node_par_signs.dom[t]
            )
            if accumulate:
                pot[tgt_gidx[b, t]] += val
            else:
                pot[tgt_gidx[b, t]] = val


@kernel
def pde_parity_matvec(
    n_in: Nat, n_out: Nat, x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_out],
    *, accumulate: Const[bool] = False,
):
    """Apply a :math:`2^d`-way parity-blocked CSR matrix across indexed boxes."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            val = reduce_sum(
                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                for k in mat_vals.dom[r]
            )
            if accumulate:
                out[dst_idx[b], r] += val
            else:
                out[dst_idx[b], r] = val


@kernel
def pde_parity_matvec_box_scale(
    n_in: Nat, n_out: Nat, x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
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


def _emit_pblk_gemm(
    x: Any, mat_T: Any, col_idx: Any, src_idx: Any, dst_idx: Any, out: Any,
    box_scale: Any = None, accumulate: bool = False,
) -> None:
    for g in src_idx.dom:
        for s in mat_T.dom:
            for r in mat_T.dom[s, 0]:
                y = scratch(src_idx.dom[g], dtype=T_val)
                for bi0 in src_idx.dom[g]:
                    y[bi0] = 0.0
                for k in mat_T.dom[s]:
                    m_val, c_k = mat_T[s, k, r], col_idx[s, k]
                    for bi in src_idx.dom[g]:
                        y[bi] += x[src_idx[g, bi], c_k] * m_val
                for bi_o in src_idx.dom[g]:
                    if box_scale is not None:
                        out[dst_idx[g, bi_o], s, r] = box_scale[g, bi_o] * y[bi_o]
                    elif accumulate:
                        out[dst_idx[g, bi_o], s, r] += y[bi_o]
                    else:
                        out[dst_idx[g, bi_o], s, r] = y[bi_o]


@kernel
def pde_parity_block_gemm_gpu(
    n_in: Nat, n_par: Nat, n_oct: Nat, x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_T: Arr[Fin[n_par], Fin[k_max], Fin[n_oct], T_val],
    col_idx: Arr[Fin[n_par], Fin[k_max], Fin[n_in]],
    src_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_out_boxes]]],
    out: Arr[Fin[n_out_boxes], Fin[n_par], Fin[n_oct], T_out],
    *, tile_b: Const[int] = 8, accumulate: Const[bool] = False,
):
    """Coalesced register-tiled GPU parity-block GEMM for octant-folded ops."""
    _emit_pblk_gemm(x, mat_T, col_idx, src_idx, dst_idx, out, accumulate=accumulate)


@kernel
def pde_parity_block_gemm_box_scale_gpu(
    n_in: Nat, n_par: Nat, n_oct: Nat, x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_T: Arr[Fin[n_par], Fin[k_max], Fin[n_oct], T_val],
    col_idx: Arr[Fin[n_par], Fin[k_max], Fin[n_in]],
    src_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_out_boxes]]],
    box_scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    out: Arr[Fin[n_out_boxes], Fin[n_par], Fin[n_oct], T_out],
    *, tile_b: Const[int] = 8,
):
    """Coalesced register-tiled GPU parity-block GEMM with per-box scaling."""
    _emit_pblk_gemm(x, mat_T, col_idx, src_idx, dst_idx, out, box_scale=box_scale)


@kernel
def pde_compressed_list1_csr(
    n_src: Nat, n_tgt: Nat, src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate compressed List 1 CSR pairs directly into ``u_H``."""
    for ti in u_H.dom:
        for h in u_H.dom[ti]:
            u_H[ti, h] = reduce_sum(
                pair_scale[ti, p] * src_l2[pair_sbox[ti, p], m]
                * T_cases_T[pair_case_idx[ti, p], m, h]
                for p in pair_sbox.dom[ti] for m in src_l2.dom[0]
            )


@kernel
def pde_compressed_list1_local_gpu(
    n_src: Nat, n_tgt: Nat, src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_b], Fin[max_pairs], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_b], Fin[max_pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_b], Fin[max_pairs], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Cooperative ``__local``-staged GPU List 1 kernel."""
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
    n_src: Nat, n_tgt: Nat, src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_p], Fin[n_cases]],
    pair_scale: Arr[Fin[n_g], Fin[n_p], Fin[tile_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *, tile_b: Const[int] = 8, cpu_order: Const[bool] = False,
):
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
                                pair_scale[g, p, bi] * src_l2[pair_sbox[g, p, bi], m]
                                * T_cases_T[pair_case_idx[p], m, h]
                            )
        else:
            for h in u_H.dom[0]:
                y = scratch(tbox_idx.dom[g], dtype=T_val)
                for bi0 in tbox_idx.dom[g]:
                    y[bi0] = 0.0
                for p in pair_case_idx.dom:
                    for m in src_l2.dom[0]:
                        tv = T_cases_T[pair_case_idx[p], m, h]
                        for bi in tbox_idx.dom[g]:
                            y[bi] += (
                                pair_scale[g, p, bi] * src_l2[pair_sbox[g, p, bi], m]
                            ) * tv
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], h] = y[bi_out]


@kernel
def pde_stream_case_list1(
    n_src: Nat, n_tgt: Nat, src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]], scale: Arr[Fin[n_b], T_val],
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
    n_src: Nat, n_tgt: Nat, n_gh: Nat, n_gk: Nat, n_krem: Nat,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_case: Arr[Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[reg_m], Fin[wg_m], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_g], Fin[reg_m], Fin[wg_m], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[reg_m], Fin[wg_m], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
    *, reg_m: Const[int] = 4, wg_m: Const[int] = 16, reg_n: Const[int] = 4,
    wg_n: Const[int] = 16, bk: Const[int] = 16,
):
    """2D ``__local`` K-tiled register-blocked case-GEMM into ``u_H``."""
    bm, bn = reg_m * wg_m, reg_n * wg_n
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if (
                n_gk >= 0 and n_krem >= 0 and n_gh * bn <= n_tgt
                and n_gk * bk + n_krem <= n_src
            ):
                acc = scratch((wg_m, wg_n, reg_m, reg_n), dtype=T_val)

                def _rem(ac: Any, ngk: Any, bk_: Any, _wm: Any, wn: Any) -> None:
                    for lm_r in ac.dom:
                        for ln_r in ac.dom[lm_r]:
                            for kr in Fin[n_krem]:
                                for r_r in ac.dom[lm_r, ln_r]:
                                    ar = (
                                        scale[g, r_r, lm_r]
                                        * src_l2[
                                            sbox_idx[g, r_r, lm_r], ngk * bk_ + kr
                                        ]
                                    )
                                    for c_r in ac.dom[lm_r, ln_r, r_r]:
                                        ac[lm_r, ln_r, r_r, c_r] += ar * T_case[
                                            ngk * bk_ + kr, gh * bn + c_r * wn + ln_r
                                        ]

                def _st(lm: Any, ln: Any, r: Any, c: Any, v: Any) -> None:
                    u_H[tbox_idx[g, r, lm], gh * bn + c * wg_n + ln] += v

                _emit_2d_gemm_body(
                    acc, n_gk, bm, bn, wg_m, wg_n, bk,
                    lambda gk, ra, lma, lna: (
                        scale[g, ra, lma]
                        * src_l2[sbox_idx[g, ra, lma], gk * bk + lna]
                    ),
                    lambda gk, lmb, cb, lnb: T_case[
                        gk * bk + lmb, gh * bn + cb * wg_n + lnb
                    ],
                    _st, _rem,
                )


@kernel
def pde_dense_gemm_gpu(
    n_k_pad: Nat, n_n_pad: Nat, n_gm: Nat, n_gn: Nat, n_gk: Nat,
    a: Arr[Fin[n_m_pad], Fin[n_k_pad], T_val],
    b: Arr[Fin[n_k_pad], Fin[n_n_pad], T_val],
    c: Arr[Fin[n_m_pad], Fin[n_n_pad], T_val],
    *, reg_m: Const[int] = 4, wg_m: Const[int] = 16, reg_n: Const[int] = 4,
    wg_n: Const[int] = 16, bk: Const[int] = 16,
):
    """Padded 2D ``__local`` K-tiled register-blocked GPU GEMM ``c = a @ b``."""
    bm, bn = reg_m * wg_m, reg_n * wg_n
    for gm in Fin[n_gm]:
        for gn in Fin[n_gn]:
            if (
                n_gk >= 0 and n_gm * bm <= n_m_pad and n_gn * bn <= n_n_pad
                and n_gk * bk <= n_k_pad
            ):
                acc = scratch((wg_m, wg_n, reg_m, reg_n), dtype=T_val)

                def _la(gk: Any, ra: Any, lma: Any, lna: Any) -> Any:
                    return a[gm * bm + ra * wg_m + lma, gk * bk + lna]

                def _lb(gk: Any, lmb: Any, cb: Any, lnb: Any) -> Any:
                    return b[gk * bk + lmb, gn * bn + cb * wg_n + lnb]

                def _st(lm: Any, ln: Any, r: Any, cc: Any, v: Any) -> None:
                    c[gm * bm + r * wg_m + lm, gn * bn + cc * wg_n + ln] = v

                _emit_2d_gemm_body(acc, n_gk, bm, bn, wg_m, wg_n, bk, _la, _lb, _st)


def _emit_svd_proj(
    src_l2: Any, u_mat: Any, sbox_idx: Any, scale: Any, tmp: Any,
    *, src_perm: Any = None, src_par: Any = None, b_code: Any = None,
) -> None:
    m_dom = src_l2.dom[0] if src_perm is None else src_perm.dom
    for g in sbox_idx.dom:
        for k in u_mat.dom[0]:
            y = scratch(sbox_idx.dom[g], dtype=T_val)
            for bi0 in sbox_idx.dom[g]:
                y[bi0] = 0.0
            for m in m_dom:
                uv, ms = (
                    (u_mat[m, k], m) if src_perm is None else (
                        _bd_parity_sign_expr(b_code, src_par[m]) * u_mat[m, k],
                        src_perm[m],
                    )
                )
                for bi in sbox_idx.dom[g]:
                    y[bi] += src_l2[sbox_idx[g, bi], ms] * uv
            for bi_out in sbox_idx.dom[g]:
                tmp[g, bi_out, k] = scale[g, bi_out] * y[bi_out]


def _emit_svd_recon(
    tmp: Any, v_mat: Any, tbox_idx: Any, u_H: Any,
    *, tgt_par: Any = None, b_code: Any = None,
) -> None:
    for g in tbox_idx.dom:
        for h in u_H.dom[0]:
            y = scratch(tbox_idx.dom[g], dtype=T_val)
            for bi0 in tbox_idx.dom[g]:
                y[bi0] = 0.0
            for k in v_mat.dom:
                vv = v_mat[k, h]
                for bi in tbox_idx.dom[g]:
                    y[bi] += tmp[g, bi, k] * vv
            if tgt_par is not None:
                ts = _bd_parity_sign_expr(b_code, tgt_par[h])
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], h] += ts * y[bi_out]
            else:
                for bi_out in tbox_idx.dom[g]:
                    u_H[tbox_idx[g, bi_out], h] += y[bi_out]


@kernel
def pde_list1_svd_project(
    n_src: Nat, n_rank: Nat, src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_case: Arr[Fin[n_src], Fin[n_rank], T_val],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val], *, tile_b: Const[int] = 8,
):
    """Register-tiled coalesced SVD stage-1 projection."""
    _emit_svd_proj(src_l2, U_case, sbox_idx, scale, tmp)


@kernel
def pde_list1_svd_reconstruct(
    n_rank: Nat, n_tgt: Nat, tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_case: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val], *, tile_b: Const[int] = 8,
):
    """Register-tiled coalesced SVD stage-2 accumulation."""
    _emit_svd_recon(tmp, V_case, tbox_idx, u_H)


@kernel
def pde_orbit_list1_csr(
    n_src: Nat, n_tgt: Nat, src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orbits: Arr[Fin[n_orbits], Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]], src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_oid: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_orbits]],
    pair_bcode: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate orbit-resident List 1 CSR pairs for one target transform."""
    for ti in u_H.dom:
        for h in u_H.dom[ti]:
            u_H[ti, h] = reduce_sum(
                (
                    pair_scale[ti, p]
                    * _bd_parity_sign_expr(pair_bcode[ti, p], tgt_par[h])
                    * _bd_parity_sign_expr(pair_bcode[ti, p], src_par[m])
                    * src_l2[pair_sbox[ti, p], src_perm[m]]
                ) * T_orbits[pair_oid[ti, p], m, h]
                for p in pair_sbox.dom[ti] for m in src_perm.dom
            )


@kernel
def pde_orbit_list1_flat(
    n_src: Nat, n_tgt: Nat, b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_orb: Arr[Fin[n_src], Fin[n_tgt], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]], src_par: Arr[Fin[n_src], np.uint8],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    sbox_idx: Arr[Fin[n_b], Fin[n_active_boxes]], scale: Arr[Fin[n_b], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Accumulate one canonical-orbit List 1 case step using 6-bit ``B_d`` code."""
    for b in tbox_idx.dom:
        for h in u_H.dom[0]:
            u_H[tbox_idx[b], h] += reduce_sum(
                (
                    scale[b] * _bd_parity_sign_expr(b_code, tgt_par[h])
                    * _bd_parity_sign_expr(b_code, src_par[m])
                    * src_l2[sbox_idx[b], src_perm[m]]
                ) * T_orb[m, h]
                for m in src_perm.dom
            )


@kernel
def pde_orbit_list1_svd_project(
    n_src: Nat, n_rank: Nat, b_code: np.uint8,
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    U_orb: Arr[Fin[n_src], Fin[n_rank], T_val],
    src_perm: Arr[Fin[n_src], Fin[n_src]], src_par: Arr[Fin[n_src], np.uint8],
    sbox_idx: Arr[Fin[n_g], Fin[tile_b], Fin[n_active_boxes]],
    scale: Arr[Fin[n_g], Fin[tile_b], T_val],
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val], *, tile_b: Const[int] = 8,
):
    """Orbit-resident SVD stage-1 projection applying :math:`B_d` transform."""
    _emit_svd_proj(
        src_l2, U_orb, sbox_idx, scale, tmp,
        src_perm=src_perm, src_par=src_par, b_code=b_code,
    )


@kernel
def pde_orbit_list1_svd_reconstruct(
    n_rank: Nat, n_tgt: Nat, b_code: np.uint8,
    tmp: Arr[Fin[n_g], Fin[tile_b], Fin[n_rank], T_val],
    V_orb: Arr[Fin[n_rank], Fin[n_tgt], T_val],
    tgt_par: Arr[Fin[n_tgt], np.uint8],
    tbox_idx: Arr[Fin[n_g], Fin[tile_b], Distinct[Fin[n_tboxes]]],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val], *, tile_b: Const[int] = 8,
):
    """Orbit-resident SVD stage-2 reconstruction applying :math:`B_d` sign."""
    _emit_svd_recon(tmp, V_orb, tbox_idx, u_H, tgt_par=tgt_par, b_code=b_code)


def _filter_spec(kern: Any, kwargs: dict[str, Any]) -> Any:
    allowed = {tp.name for tp in getattr(kern, "type_params", ())} | set(
        getattr(kern, "const_params", ())
    )
    spec = {k: v for k, v in kwargs.items() if k in allowed}
    return kern.specialize(**spec) if spec else kern


def _parity_matvec_out_scale_source(**kw: Any) -> Any:
    s = Schedule(
        _filter_spec(pde_parity_matvec, {**kw, "accumulate": False}),
        target="opencl",
    )
    acc = bool(kw.get("accumulate", False))
    sc: Any = (
        ("out_scale", (1, np.dtype(kw["T_val"]))) if "T_val" in kw else "out_scale"
    )
    return (
        s.scale_output(sc, accumulate=acc) if "T_val" in kw
        else s.scale_output(sc, axis=1, accumulate=acc)
    ).source


def _mk_b(
    name: str, bk: Any, an: str, ax: int, sh: tuple[str, ...],
    ext: Callable[[Schedule], Schedule] | None = None,
    fx: dict[str, Any] | None = None,
) -> _DerivedKernel:
    def _build(**kw: Any) -> Any:
        s = Schedule(_filter_spec(bk, {**(fx or {}), **kw}), target="opencl")
        s = ext(s) if ext is not None else s
        return s.batch(n_rhs, axis_name=an, axis=ax, shared_arrays=sh).source

    return _DerivedKernel(name, f"Batched view of ``{bk.__name__}``.", _build)


def _mk_a(name: str, bk: Any, dkw: dict[str, Any] | None = None) -> _DerivedKernel:
    return _DerivedKernel(
        name, f"Compatibility view of ``{bk.__name__}``.",
        lambda **kw: _filter_spec(bk, kw), default_kwargs=dkw,
    )


_ORBIT_CSR_SHARED = (
    "T_orbits", "src_perm", "src_par", "tgt_par",
    "pair_sbox", "pair_oid", "pair_bcode", "pair_scale",
)
_ORBIT_FLAT_SHARED = (
    "T_orb", "src_perm", "src_par", "tgt_par", "tbox_idx", "sbox_idx", "scale",
)

pde_compressed_list1_cpu_tiled = _pde_compressed_list1_tiled_base.specialize(
    cpu_order=True
)
pde_compressed_list1_gpu_tiled = _pde_compressed_list1_tiled_base.specialize(
    cpu_order=False
)
pde_extract_modes_box_scale = _DerivedKernel(
    "pde_extract_modes_box_scale", "Gather modes with per-box scaling.",
    lambda **kw: Schedule(
        _filter_spec(pde_extract_modes, kw), target="opencl"
    ).scale_output("box_scale", axis=0).source,
)
pde_parity_matvec_out_scale = _DerivedKernel(
    "pde_parity_matvec_out_scale", "Apply CSR parity matrix with row scaling.",
    _parity_matvec_out_scale_source,
)
pde_extract_modes_batch_box_scale = _mk_b(
    "pde_extract_modes_batch_box_scale", pde_extract_modes, "k", 0,
    ("mode_idx", "box_scale"), lambda s: s.scale_output("box_scale", axis=0),
)
pde_box_disp_mass_batch = _mk_b(
    "pde_box_disp_mass_batch", pde_box_disp_mass, "k", 0,
    ("disp_w_src", "box_scale"),
)
pde_compressed_list1_add_disp_batch = _mk_b(
    "pde_compressed_list1_add_disp_batch", pde_compressed_list1_add_disp, "k", -1,
    ("pair_sbox",),
)
pde_direct_add_l2p_batch = _mk_b(
    "pde_direct_add_l2p_batch", pde_direct_add_l2p, "k", 0,
    ("tgt_pos", "loc_idx", "h_scale"),
)
pde_gather_scale_slice_batch = _mk_b(
    "pde_gather_scale_slice_batch", pde_gather_scale_slice, "rhs", 0,
    ("loc_idx", "slice_scale"),
)
pde_orbit_list1_batch_csr_cpu = _mk_b(
    "pde_orbit_list1_batch_csr_cpu", pde_orbit_list1_csr, "k", 0, _ORBIT_CSR_SHARED
)
pde_orbit_list1_batch_csr_gpu = _mk_b(
    "pde_orbit_list1_batch_csr_gpu", pde_orbit_list1_csr, "k", 0, _ORBIT_CSR_SHARED
)
pde_orbit_list1_batch_tiled = _mk_b(
    "pde_orbit_list1_batch_tiled", pde_orbit_list1_flat, "k", 0, _ORBIT_FLAT_SHARED
)
pde_orbit_list1_batch_svd_project = _mk_b(
    "pde_orbit_list1_batch_svd_project", pde_orbit_list1_svd_project, "rhs", 0,
    ("U_orb", "src_perm", "src_par", "sbox_idx", "scale"), fx={"tile_b": 1},
)
pde_orbit_list1_batch_svd_reconstruct = _mk_b(
    "pde_orbit_list1_batch_svd_reconstruct", pde_orbit_list1_svd_reconstruct,
    "rhs", 0, ("V_orb", "tgt_par", "tbox_idx"), fx={"tile_b": 1},
)
pde_compressed_list1_gpu_tiled_tail = _mk_a(
    "pde_compressed_list1_gpu_tiled_tail", pde_compressed_list1_gpu_tiled,
    {"tile_b": 8},
)
pde_stream_case_list1_tiled = _mk_a(
    "pde_stream_case_list1_tiled", pde_stream_case_list1
)
pde_list1_svd_project_tail_gpu = _mk_a(
    "pde_list1_svd_project_tail_gpu", pde_list1_svd_project, {"tile_b": 8}
)
pde_list1_svd_reconstruct_tail_gpu = _mk_a(
    "pde_list1_svd_reconstruct_tail_gpu", pde_list1_svd_reconstruct, {"tile_b": 8}
)
pde_orbit_list1_tiled = _mk_a("pde_orbit_list1_tiled", pde_orbit_list1_flat)
