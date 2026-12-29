# SPDX-License-Identifier: MIT
"""Loopty ``@kernel`` definitions for box/leaf marshalling, reductions, and FP16."""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Nat,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.math import (
    abs as l_abs,
    exp2,
    floor,
    imag,
    isfinite,
    log2,
    real,
    rint,
    where,
)

from volumential._runtime.tensor_ops._common import (
    T_any,
    T_int,
    T_out,
    T_w,
    T_x,
    _decode_fp16_bits,
    blk,
    entries,
    n,
    n_blocks,
    n_ch,
    n_dst,
    n_leaves,
    n_pts,
    n_q,
    n_rows,
    n_sel,
    n_src,
    n_values,
    nb,
    ncols,
    nrows,
    stride,
)


@kernel
def gather_boxes_kernel(
    stride: Nat,
    src: Arr[Fin[n_src], Fin[stride], T_any],
    indices: Arr[Fin[n_sel], Fin[n_src]],
    out: Arr[Fin[n_sel], Fin[stride], T_any],
):
    """Gather selected box slices ``out[i, s] = src[indices[i], s]``."""
    for i in out.dom:
        for s in out.dom[i]:
            out[i, s] = src[indices[i], s]


@kernel
def scatter_boxes_kernel(
    stride: Nat,
    src: Arr[Fin[n_sel], Fin[stride], T_any],
    indices: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
    out: Arr[Fin[n_dst], Fin[stride], T_any],
    *,
    accumulate: Const[bool] = True,
):
    """Scatter (or add) box slices ``out[indices[i], s] (+)= src[i, s]``."""
    for i in src.dom:
        for s in src.dom[i]:
            if accumulate:
                out[indices[i], s] += src[i, s]
            else:
                out[indices[i], s] = src[i, s]


@kernel
def gather_leaf_particles_kernel(
    n_ch: Nat,
    n_pts: Nat,
    n_q: Nat,
    values: Arr[Fin[n_ch], Fin[n_pts], T_x],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],
):
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf in out.dom:
        for c in out.dom[leaf]:
            for m in out.dom[leaf, c]:
                out[leaf, c, m] = values[c, gather_idx[leaf, m]]


@kernel
def gather_leaf_particles_weighted_kernel(
    n_ch: Nat,
    n_pts: Nat,
    n_q: Nat,
    values: Arr[Fin[n_ch], Fin[n_pts], T_x],
    weights: Arr[Fin[n_pts], T_w],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],
):
    """Gather weighted leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf in out.dom:
        for c in out.dom[leaf]:
            for m in out.dom[leaf, c]:
                out[leaf, c, m] = (
                    values[c, gather_idx[leaf, m]] * weights[gather_idx[leaf, m]]
                )


@kernel
def scatter_add_leaf_particles_kernel(
    n_ch: Nat,
    n_pts: Nat,
    n_q: Nat,
    box_values: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_x],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Distinct[Fin[n_pts]]],
    out: Arr[Fin[n_ch], Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = True,
):
    """Scatter/add leaf values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``."""
    for leaf in box_values.dom:
        for c in box_values.dom[leaf]:
            for m in box_values.dom[leaf, c]:
                if accumulate:
                    out[c, gather_idx[leaf, m]] += box_values[leaf, c, m]
                else:
                    out[c, gather_idx[leaf, m]] = box_values[leaf, c, m]


@kernel
def copy_2d_contiguous_kernel(
    ncols: Nat,
    src: Arr[Fin[nrows], Fin[ncols], T_any],
    out: Arr[Fin[nrows], Fin[ncols], T_any],
):
    """Copy a 2D (possibly Fortran-contiguous) array to C-contiguous storage."""
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[i, j]


@kernel
def invert_permutation_kernel(
    mapped_ids: Arr[Fin[n], Distinct[Fin[n]]],
    inv_ids: Arr[Fin[n], T_int],
):
    """Invert a permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    for i in mapped_ids.dom:
        inv_ids[mapped_ids[i]] = i


@kernel
def count_out_of_range_kernel(
    vals: Arr[Fin[n_blocks], blk, T_int],
    lo: np.int64,
    hi: np.int64,
    out: Arr[Fin[n_blocks], np.int64],
):
    """Count per-block integer entries outside ``[lo, hi)``."""
    for b in out.dom:
        out[b] = reduce_sum(
            where((vals[b, j] < lo) | (vals[b, j] >= hi), 1, 0) for j in vals.dom[b]
        )


@kernel
def count_indexed_mismatch_kernel(
    values: Arr[Fin[n_values], T_int],
    indices: Arr[Fin[n_blocks], blk, Fin[n_values]],
    expected: np.int64,
    out: Arr[Fin[n_blocks], np.int64],
):
    """Count per-block entries where ``values[indices[b, j]] != expected``."""
    for b in out.dom:
        out[b] = reduce_sum(
            where(values[indices[b, j]] != expected, 1, 0) for j in indices.dom[b]
        )


@kernel
def count_nonfinite_kernel(
    vals: Arr[Fin[n_blocks], blk, T_x],
    out: Arr[Fin[n_blocks], np.int64],
    *,
    is_complex: Const[bool] = False,
):
    """Count per-block non-finite floating or complex entries on device."""
    for b in out.dom:
        if is_complex:
            out[b] = reduce_sum(
                where(
                    isfinite(real(vals[b, j])) & isfinite(imag(vals[b, j])),
                    0,
                    1,
                )
                for j in vals.dom[b]
            )
        else:
            out[b] = reduce_sum(
                where(isfinite(vals[b, j]), 0, 1) for j in vals.dom[b]
            )


@kernel
def modulo_int_kernel(
    ids: Arr[Fin[n], T_int],
    divisor: T_int,
    out: Arr[Fin[n], T_int],
):
    """Compute elementwise remainder ``out[i] = ids[i] % divisor``."""
    for i in out.dom:
        out[i] = ids[i] % divisor


@kernel
def expand_csr_row_ids_kernel(
    row_ids: Arr[Fin[n_rows], T_int],
    out: Arr[Fin[n_rows], entries, T_int],
):
    """Expand CSR offsets into per-entry row indices ``out[r, j] = row_ids[r]``."""
    for r in out.dom:
        for j in out.dom[r]:
            out[r, j] = row_ids[r]


@kernel
def permute_leaf_local_kernel(
    n_q: Nat,
    src: Arr[Fin[n_leaves], Fin[n_q], T_any],
    local_perm: Arr[Fin[n_q], Fin[n_q]],
    out: Arr[Fin[n_leaves], Fin[n_q], T_any],
):
    """Apply an identical local permutation ``local_perm`` within every leaf box."""
    for leaf in out.dom:
        for q in out.dom[leaf]:
            out[leaf, q] = src[leaf, local_perm[q]]


@kernel
def permute_leaf_factored_kernel(
    n_q: Nat,
    src: Arr[Fin[n_leaves], Fin[n_q], T_any],
    leaf_map: Arr[Fin[n_leaves], Fin[n_leaves]],
    local_perm: Arr[Fin[n_q], Fin[n_q]],
    out: Arr[Fin[n_leaves], Fin[n_q], T_any],
):
    """Apply factored permutation ``src[leaf_map[leaf], local_perm[q]]``."""
    for leaf in out.dom:
        for q in out.dom[leaf]:
            out[leaf, q] = src[leaf_map[leaf], local_perm[q]]


@kernel
def per_box_absmax_tiled_kernel(
    x: Arr[Fin[nb], Fin[n_q], np.float32],
    scales: Arr[Fin[nb], np.float32],
    *,
    tile_w: Const[int] = 16,
    n_sub: Const[int] = 4,
):
    """Compute per-box ``float32`` absmax scales via a coalesced ``__local`` tile."""
    tile_b = tile_w * n_sub
    n_bt = (nb + tile_b - 1) // tile_b
    n_full = n_q // tile_w
    tile_max = scratch((n_bt, n_sub, tile_w, tile_w), np.float32)
    for bt in tile_max.dom:
        for sub in tile_max.dom[bt]:
            for bi in tile_max.dom[bt, sub]:
                for lane in tile_max.dom[bt, sub, bi]:
                    b_idx = bt * tile_b + sub * tile_w + bi
                    if b_idx < nb:
                        if n_full > 0:
                            full_m = reduce_max(
                                l_abs(x[b_idx, k * tile_w + lane])
                                for k in Fin[n_full]
                            )
                            if n_full * tile_w + lane < n_q:
                                tail_m = l_abs(x[b_idx, n_full * tile_w + lane])
                                tile_max[bt, sub, bi, lane] = where(
                                    tail_m > full_m, tail_m, full_m
                                )
                            else:
                                tile_max[bt, sub, bi, lane] = full_m
                        elif lane < n_q:
                            tile_max[bt, sub, bi, lane] = l_abs(x[b_idx, lane])
                        else:
                            tile_max[bt, sub, bi, lane] = np.float32(0.0)
        for sub_o in tile_max.dom[bt]:
            for bo in tile_max.dom[bt, sub_o]:
                b_out = bt * tile_b + sub_o * tile_w + bo
                if b_out < nb:
                    scales[b_out] = reduce_max(
                        tile_max[bt, sub_o, bo, t]
                        for t in tile_max.dom[bt, sub_o, bo]
                    )


@kernel
def per_box_quantize_fp16_kernel(
    n_q: Nat,
    x: Arr[Fin[nb], Fin[n_q], np.float32],
    scales: Arr[Fin[nb], np.float32],
    out_bits: Arr[Fin[nb], Fin[n_q], np.uint16],
):
    """Encode per-box rescaled ``float32`` values into binary16 ``uint16`` bits."""
    for b in out_bits.dom:
        s = scales[b]
        inv_s = let(where(s > np.float32(0.0), np.float32(1.0) / s, np.float32(0.0)))
        for j in out_bits.dom[b]:
            v = let(x[b, j] * inv_s)
            # Avoid nested let() chains below v: loopty<=0.14.1's _hoist_lets
            # caches AST keys by id(node) without pinning replaced candidates,
            # so freeing intermediate let candidates can alias e_f and m_f.
            av = l_abs(v)
            sign_f = where(v < np.float32(0.0), np.float32(32768.0), np.float32(0.0))
            is_norm = av >= np.float32(6.103515625e-5)
            av_safe = where(is_norm, av, np.float32(1.0))
            e_f = floor(log2(av_safe))
            e_c = where(
                e_f < np.float32(-14.0),
                np.float32(-14.0),
                where(e_f > np.float32(0.0), np.float32(0.0), e_f),
            )
            m_f = floor(
                (av_safe * exp2(np.float32(0.0) - e_c) - np.float32(1.0))
                * np.float32(1024.0)
                + np.float32(0.5)
            )
            norm_code = (e_c + np.float32(15.0)) * np.float32(1024.0) + m_f
            sub_code = floor(av * np.float32(16777216.0) + np.float32(0.5))
            code_f = where(is_norm, norm_code, sub_code)
            out_bits[b, j] = rint(sign_f + code_f)


@kernel
def per_box_unpack_fp16_kernel(
    n_q: Nat,
    in_bits: Arr[Fin[nb], Fin[n_q], np.uint16],
    scales: Arr[Fin[nb], np.float32],
    y: Arr[Fin[nb], Fin[n_q], np.float32],
    *,
    accumulate: Const[bool] = False,
):
    """Decode IEEE-754 binary16 ``uint16`` bits with per-box ``float32`` scales."""
    for b in y.dom:
        s = scales[b]
        for j in y.dom[b]:
            val = _decode_fp16_bits(in_bits[b, j], s)
            if accumulate:
                y[b, j] += val
            else:
                y[b, j] = val


@kernel
def gather_unpack_fp16_boxes_kernel(
    n_ch: Nat,
    n_q: Nat,
    in_bits: Arr[Fin[n_src], Fin[n_ch], Fin[n_q], np.uint16],
    scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    indices: Arr[Fin[n_sel], Fin[n_src]],
    y: Arr[Fin[n_sel], Fin[n_ch], Fin[n_q], np.float32],
    *,
    accumulate: Const[bool] = False,
):
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``."""
    for i in y.dom:
        src_b = indices[i]
        for c in y.dom[i]:
            s = scales[src_b, c]
            for j in y.dom[i, c]:
                val = _decode_fp16_bits(in_bits[src_b, c, j], s)
                if accumulate:
                    y[i, c, j] += val
                else:
                    y[i, c, j] = val
