# SPDX-License-Identifier: MIT
"""Loopty kernel definitions for DMK plane-wave translation and tree utilities."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Const, Fin, Nat, kernel, reduce_sum
from loopty.math import where

from volumential.dmk.ops._common import (
    T_idx,
    T_out,
    T_shift,
    T_src,
    T_sym,
    T_val,
    n_ax,
    n_boxes,
    n_ch,
    n_ch_outer,
    n_in,
    n_in_boxes,
    n_inner,
    n_m,
    n_out,
    n_out_boxes,
    n_outer,
    n_pts,
    n_q,
    n_rhs,
    n_sc0,
    n_sc1,
    n_sc2,
    n_src,
    n_tgt,
    nk0,
    nk1,
    nk2,
    pairs,
    q_ord,
)


@kernel
def split_optional_index_kernel(
    raw_idx: Arr[Fin[n_boxes], T_idx],
    safe_idx: Arr[Fin[n_boxes], np.int32],
    has_nbr: Arr[Fin[n_boxes], np.int32],
):
    """Split sentinel ``-1`` neighbor indices into clamped ``int32`` indices and a
    0/1 mask.
    """
    for b in raw_idx.dom:
        safe_idx[b] = where(raw_idx[b] >= 0, raw_idx[b], np.int32(0))
        has_nbr[b] = where(raw_idx[b] >= 0, np.int32(1), np.int32(0))


@kernel
def scale_sog_mats_kernel(
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    c_weights: Arr[Fin[n_m], T_val],
    out: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
):
    """Scale per-mode 1D SOG matrices ``out[m, i, j] = c_weights[m] * a0[m, i, j]``.
    """
    for m in out.dom:
        for i in out.dom[m]:
            for j in out.dom[m, i]:
                out[m, i, j] = c_weights[m] * a0[m, i, j]


@kernel
def pw_colleague_translate_2d_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """2D count-free CSR colleague plane-wave translation (scalar & matrix/dyadic).
    """
    for bt in out_pw.dom:
        for co in out_pw.dom[bt]:
            for k0 in out_pw.dom[bt, co]:
                for k1 in out_pw.dom[bt, co, k0]:
                    val = reduce_sum(
                        symbol[co, ci, k0, k1]
                        * reduce_sum(
                            shift0[pair_sid0[bt, p], k0]
                            * shift1[pair_sid1[bt, p], k1]
                            * src_pw[pair_sbox[bt, p], ci, k0, k1]
                            for p in pair_sbox.dom[bt]
                        )
                        for ci in symbol.dom[co]
                    )
                    if accumulate:
                        out_pw[bt, co, k0, k1] += val
                    else:
                        out_pw[bt, co, k0, k1] = val


@kernel
def pw_colleague_translate_3d_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    shift2: Arr[Fin[n_sc2], Fin[nk2], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    pair_sid2: Arr[Fin[n_tgt], pairs, Fin[n_sc2]],
    out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], Fin[nk2], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """3D count-free CSR colleague plane-wave translation (scalar & matrix/dyadic).
    """
    for bt in out_pw.dom:
        for co in out_pw.dom[bt]:
            for k0 in out_pw.dom[bt, co]:
                for k1 in out_pw.dom[bt, co, k0]:
                    for k2 in out_pw.dom[bt, co, k0, k1]:
                        val = reduce_sum(
                            symbol[co, ci, k0, k1, k2]
                            * reduce_sum(
                                shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * shift2[pair_sid2[bt, p], k2]
                                * src_pw[pair_sbox[bt, p], ci, k0, k1, k2]
                                for p in pair_sbox.dom[bt]
                            )
                            for ci in symbol.dom[co]
                        )
                        if accumulate:
                            out_pw[bt, co, k0, k1, k2] += val
                        else:
                            out_pw[bt, co, k0, k1, k2] = val


@kernel
def pw_axis_shift_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_src],
    pw_out: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
):
    """Apply 3-point directional plane-wave phase shift along axis ``n_ax``."""
    for b in pw_out.dom:
        for bo in pw_out.dom[b]:
            for k_ax in pw_out.dom[b, bo]:
                for r in pw_out.dom[b, bo, k_ax]:
                    pw_out[b, bo, k_ax, r] = (
                        pw_in[b, bo, k_ax, r]
                        + where(
                            has_minus[b] != 0,
                            shift_minus[k_ax] * pw_in[nbr_minus[b], bo, k_ax, r],
                            np.float32(0.0),
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r],
                            np.float32(0.0),
                        )
                    )


@kernel
def pw_axis_shift_slice_kernel(
    pw_in: Arr[Fin[n_in_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_src],
    pw_out: Arr[Fin[n_out_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_self: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],
    nbr_minus: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],
    has_minus: Arr[Fin[n_out_boxes], np.int32],
    nbr_plus: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],
    has_plus: Arr[Fin[n_out_boxes], np.int32],
):
    """Apply 3-point directional shift writing only interior slab boxes."""
    for b in pw_out.dom:
        for bo in pw_out.dom[b]:
            for k_ax in pw_out.dom[b, bo]:
                for r in pw_out.dom[b, bo, k_ax]:
                    pw_out[b, bo, k_ax, r] = (
                        pw_in[nbr_self[b], bo, k_ax, r]
                        + where(
                            has_minus[b] != 0,
                            shift_minus[k_ax] * pw_in[nbr_minus[b], bo, k_ax, r],
                            np.float32(0.0),
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r],
                            np.float32(0.0),
                        )
                    )


@kernel
def pw_axis_shift_symbol_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_in], Fin[n_outer], Fin[n_ax], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[n_outer], Fin[n_ax], T_sym],
    pw_out: Arr[Fin[n_boxes], Fin[n_out], Fin[n_outer], Fin[n_ax], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    *,
    accumulate: Const[bool] = False,
):
    """Fuse final-axis 3-point directional shift with scalar or matrix symbol."""
    for b in pw_out.dom:
        for co in pw_out.dom[b]:
            for o in pw_out.dom[b, co]:
                for k_ax in pw_out.dom[b, co, o]:
                    val = reduce_sum(
                        symbol[co, ci, o, k_ax]
                        * (
                            pw_in[b, ci, o, k_ax]
                            + where(
                                has_minus[b] != 0,
                                shift_minus[k_ax] * pw_in[nbr_minus[b], ci, o, k_ax],
                                np.float32(0.0),
                            )
                            + where(
                                has_plus[b] != 0,
                                shift_plus[k_ax] * pw_in[nbr_plus[b], ci, o, k_ax],
                                np.float32(0.0),
                            )
                        )
                        for ci in symbol.dom[co]
                    )
                    if accumulate:
                        pw_out[b, co, o, k_ax] += val
                    else:
                        pw_out[b, co, o, k_ax] = val


@kernel
def dmk_verify_uniform_leaf_axis_kernel(
    n_q: Nat,
    src_ax_2d: Arr[Fin[n_boxes], Fin[n_q], T_src],
    leaf_block: Arr[Fin[n_boxes], Fin[n_boxes]],
    perm0: Arr[Fin[n_q], Fin[n_q]],
    leaf_center_ax: Arr[Fin[n_boxes], np.float64],
    leaf_inv_half_ext: Arr[Fin[n_boxes], np.float64],
    ref_nodes_ax: Arr[Fin[n_q], np.float64],
    bad_counts: Arr[Fin[n_boxes], np.int32],
    tol2: np.float64,
):
    """Count per-leaf coordinate mismatches along one axis against *perm0*."""
    for b in bad_counts.dom:
        blk = leaf_block[b]
        c_ax = leaf_center_ax[b]
        inv_h = leaf_inv_half_ext[b]
        bad_counts[b] = reduce_sum(
            where(
                ((src_ax_2d[blk, perm0[k]] - c_ax) * inv_h - ref_nodes_ax[k])
                * ((src_ax_2d[blk, perm0[k]] - c_ax) * inv_h - ref_nodes_ax[k])
                > tol2,
                np.int32(1),
                np.int32(0),
            )
            for k in perm0.dom
        )


@kernel
def dmk_fill_uniform_leaf_gather_kernel(
    n_q: Nat,
    leaf_starts: Arr[Fin[n_boxes], T_idx],
    perm0: Arr[Fin[n_q], T_idx],
    gather_idx: Arr[Fin[n_boxes], Fin[n_q], T_idx],
):
    """Fill ``gather_idx[b, k] = leaf_starts[b] + perm0[k]`` directly on device."""
    for b in gather_idx.dom:
        beg = leaf_starts[b]
        for k in gather_idx.dom[b]:
            gather_idx[b, k] = beg + perm0[k]


@kernel
def dmk_fill_contiguous_leaf_weights_kernel(
    n_q: Nat,
    dfs_leaf_scales: Arr[Fin[n_boxes], T_val],
    w_raw_order: Arr[Fin[n_q], T_val],
    out_weights_2d: Arr[Fin[n_boxes], Fin[n_q], T_val],
):
    """Fill contiguous DFS-ordered tree quadrature weights on device."""
    for b in out_weights_2d.dom:
        sc = dfs_leaf_scales[b]
        for k in out_weights_2d.dom[b]:
            out_weights_2d[b, k] = sc * w_raw_order[k]


@kernel
def pw_colleague_translate_2d_batch_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_rhs], Fin[n_in], Fin[nk0], Fin[nk1], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    out_pw: Arr[Fin[n_tgt], Fin[n_rhs], Fin[n_out], Fin[nk0], Fin[nk1], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Batched multi-RHS 2D CSR colleague plane-wave translation sharing symbol and
    shifts.
    """
    for bt in out_pw.dom:
        for r in out_pw.dom[bt]:
            for co in out_pw.dom[bt, r]:
                for k0 in out_pw.dom[bt, r, co]:
                    for k1 in out_pw.dom[bt, r, co, k0]:
                        val = reduce_sum(
                            symbol[co, ci, k0, k1]
                            * reduce_sum(
                                shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * src_pw[pair_sbox[bt, p], r, ci, k0, k1]
                                for p in pair_sbox.dom[bt]
                            )
                            for ci in symbol.dom[co]
                        )
                        if accumulate:
                            out_pw[bt, r, co, k0, k1] += val
                        else:
                            out_pw[bt, r, co, k0, k1] = val


@kernel
def pw_colleague_translate_3d_batch_kernel(
    src_pw: Arr[
        Fin[n_src], Fin[n_rhs], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_src
    ],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    shift2: Arr[Fin[n_sc2], Fin[nk2], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    pair_sid2: Arr[Fin[n_tgt], pairs, Fin[n_sc2]],
    out_pw: Arr[
        Fin[n_tgt], Fin[n_rhs], Fin[n_out], Fin[nk0], Fin[nk1], Fin[nk2], T_out
    ],
    *,
    accumulate: Const[bool] = False,
):
    """Batched multi-RHS 3D CSR colleague plane-wave translation sharing symbol and
    shifts.
    """
    for bt in out_pw.dom:
        for r in out_pw.dom[bt]:
            for co in out_pw.dom[bt, r]:
                for k0 in out_pw.dom[bt, r, co]:
                    for k1 in out_pw.dom[bt, r, co, k0]:
                        for k2 in out_pw.dom[bt, r, co, k0, k1]:
                            val = reduce_sum(
                                symbol[co, ci, k0, k1, k2]
                                * reduce_sum(
                                    shift0[pair_sid0[bt, p], k0]
                                    * shift1[pair_sid1[bt, p], k1]
                                    * shift2[pair_sid2[bt, p], k2]
                                    * src_pw[pair_sbox[bt, p], r, ci, k0, k1, k2]
                                    for p in pair_sbox.dom[bt]
                                )
                                for ci in symbol.dom[co]
                            )
                            if accumulate:
                                out_pw[bt, r, co, k0, k1, k2] += val
                            else:
                                out_pw[bt, r, co, k0, k1, k2] = val


@kernel
def pw_axis_shift_symbol_batch_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_in], Fin[n_outer], Fin[n_ax], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[n_outer], Fin[n_ax], T_sym],
    pw_out: Arr[
        Fin[n_boxes], Fin[n_rhs], Fin[n_out], Fin[n_outer], Fin[n_ax], T_out
    ],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    *,
    accumulate: Const[bool] = False,
):
    """Batched multi-RHS final-axis directional shift with shared Fourier symbol."""
    for b in pw_out.dom:
        for r in pw_out.dom[b]:
            for co in pw_out.dom[b, r]:
                for o in pw_out.dom[b, r, co]:
                    for k_ax in pw_out.dom[b, r, co, o]:
                        val = reduce_sum(
                            symbol[co, ci, o, k_ax]
                            * (
                                pw_in[b, r, ci, o, k_ax]
                                + where(
                                    has_minus[b] != 0,
                                    shift_minus[k_ax]
                                    * pw_in[nbr_minus[b], r, ci, o, k_ax],
                                    np.float32(0.0),
                                )
                                + where(
                                    has_plus[b] != 0,
                                    shift_plus[k_ax]
                                    * pw_in[nbr_plus[b], r, ci, o, k_ax],
                                    np.float32(0.0),
                                )
                            )
                            for ci in symbol.dom[co]
                        )
                        if accumulate:
                            pw_out[b, r, co, o, k_ax] += val
                        else:
                            pw_out[b, r, co, o, k_ax] = val


@kernel
def dmk_permute_channels_kernel(
    src: Arr[Fin[n_ch], Fin[n_pts], T_val],
    perm: Arr[Fin[n_pts], Fin[n_pts]],
    out: Arr[Fin[n_ch], Fin[n_pts], T_val],
):
    """Permute ``(n_ch, n_pts)`` along axis 1: ``out[c, i] = src[c, perm[i]]``."""
    for c in out.dom:
        for i in out.dom[c]:
            out[c, i] = src[c, perm[i]]
