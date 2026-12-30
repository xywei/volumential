# SPDX-License-Identifier: MIT
"""FP16 pack/scatter, 3D transpose, real contractions, and octant I/O kernels."""

from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Nat,
    kernel,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.math import abs as l_abs, floor, log2, where

from volumential.dmk.fast_ops._common import (
    T_val,
    _decode_fp16_bits,
    _encode_fp16_bits_from_scratch,
    n_ch,
    n_dst,
    n_in,
    n_inner,
    n_m,
    n_out,
    n_outer,
    n_p,
    n_pts,
    n_q,
    n_sel,
    n_src,
    nb,
    q_ord,
)


@kernel
def scatter_pack_fp16_boxes_kernel(
    src: Arr[Fin[n_sel], Fin[n_ch], Fin[n_q], np.float32],
    indices: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
    out_bits: Arr[Fin[n_dst], Fin[n_ch], Fin[n_q], np.uint16],
    out_scales: Arr[Fin[n_dst], Fin[n_ch], np.float32],
    *,
    accumulate: Const[bool] = False,
):
    """Fused indexed box FP16 (optionally accumulating) rescale + scatter."""
    for i in src.dom:
        dst_b = indices[i]
        for c in src.dom[i]:
            if src.dom[i, c].size > 0:
                s_tmp = scratch((1,), np.float32)
                if accumulate:
                    s_tmp[0] = reduce_max(
                        l_abs(
                            src[i, c, j]
                            + _decode_fp16_bits(
                                out_bits[dst_b, c, j], out_scales[dst_b, c]
                            )
                        )
                        for j in src.dom[i, c]
                    )
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for j_q in src.dom[i, c]:
                        e_tmp = scratch((3,), np.float32)
                        e_tmp[0] = (
                            src[i, c, j_q]
                            + _decode_fp16_bits(
                                out_bits[dst_b, c, j_q], out_scales[dst_b, c]
                            )
                        ) * inv_s
                        e_tmp[1] = floor(
                            log2(
                                where(
                                    l_abs(e_tmp[0]) >= np.float32(6.103515625e-5),
                                    l_abs(e_tmp[0]),
                                    np.float32(1.0),
                                )
                            )
                        )
                        e_tmp[2] = where(
                            e_tmp[1] < np.float32(-14.0),
                            np.float32(-14.0),
                            where(
                                e_tmp[1] > np.float32(0.0),
                                np.float32(0.0),
                                e_tmp[1],
                            ),
                        )
                        out_bits[dst_b, c, j_q] = _encode_fp16_bits_from_scratch(
                            e_tmp
                        )
                    out_scales[dst_b, c] = s_tmp[0]
                else:
                    s_tmp[0] = reduce_max(l_abs(src[i, c, j]) for j in src.dom[i, c])
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for j_q in src.dom[i, c]:
                        e_tmp = scratch((3,), np.float32)
                        e_tmp[0] = src[i, c, j_q] * inv_s
                        e_tmp[1] = floor(
                            log2(
                                where(
                                    l_abs(e_tmp[0]) >= np.float32(6.103515625e-5),
                                    l_abs(e_tmp[0]),
                                    np.float32(1.0),
                                )
                            )
                        )
                        e_tmp[2] = where(
                            e_tmp[1] < np.float32(-14.0),
                            np.float32(-14.0),
                            where(
                                e_tmp[1] > np.float32(0.0),
                                np.float32(0.0),
                                e_tmp[1],
                            ),
                        )
                        out_bits[dst_b, c, j_q] = _encode_fp16_bits_from_scratch(
                            e_tmp
                        )
                    out_scales[dst_b, c] = s_tmp[0]


@kernel
def transpose_3d_batch_kernel(
    src: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    dst: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
):
    """Transpose a batch of 2D matrices ``dst[m, j, i] = src[m, i, j]`` on device."""
    for m in dst.dom:
        for j in dst.dom[m]:
            for i in dst.dom[m, j]:
                dst[m, j, i] = src[m, i, j]


@kernel
def dmk_real_contract_mid_cpu_kernel(
    x: Arr[Fin[nb], Fin[n_outer], Fin[n_in], Fin[n_inner], T_val],
    mat: Arr[Fin[n_out], Fin[n_in], T_val],
    out: Arr[Fin[nb], Fin[n_outer], Fin[n_out], Fin[n_inner], T_val],
):
    """Vectorized CPU real batched contraction ``(nb, o, n_in, r)``."""
    for b in out.dom:
        for o in out.dom[b]:
            for m in out.dom[b, o]:
                for r in out.dom[b, o, m]:
                    out[b, o, m, r] = reduce_sum(
                        mat[m, k] * x[b, o, k, r] for k in mat.dom[m]
                    )


@kernel
def dmk_real_contract_last_cpu_kernel(
    x: Arr[Fin[nb], Fin[n_outer], Fin[n_in], T_val],
    mat_t: Arr[Fin[n_in], Fin[n_out], T_val],
    out: Arr[Fin[nb], Fin[n_outer], Fin[n_out], T_val],
):
    """Vectorized CPU real last-axis contraction ``(nb, o, n_in)``."""
    for b in out.dom:
        for o in out.dom[b]:
            for m in out.dom[b, o]:
                out[b, o, m] = reduce_sum(
                    x[b, o, k] * mat_t[k, m] for k in mat_t.dom
                )


@kernel
def dmk_gather_octants_3d_kernel(
    src_proxy: Arr[Fin[n_src], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    oct_slots: Arr[Fin[nb], Fin[8], Fin[n_src]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        T_val,
    ],
):
    """Gather 8 octant children of *nb* parents into ``(nb, ch, 2,p,2,p,2,p)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                sb = oct_slots[b, slot]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        src_proxy[sb, c, i0, i1, i2]
                                    )


@kernel
def dmk_gather_octants_3d_fp16_kernel(
    src_bits: Arr[Fin[n_src], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], np.uint16],
    src_scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    oct_slots: Arr[Fin[nb], Fin[8], Fin[n_src]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        np.float32,
    ],
):
    """Gather and FP16-unpack 8 octant children into ``(nb, ch, 2,p,2,p,2,p)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                sb = oct_slots[b, slot]
                                sc = src_scales[sb, c]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        _decode_fp16_bits(
                                            src_bits[sb, c, i0, i1, i2], sc
                                        )
                                    )


@kernel
def dmk_scatter_octants_3d_kernel(
    in_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        T_val,
    ],
    oct_slots: Arr[Fin[8 * nb], Distinct[Fin[n_dst]]],
    out_proxy: Arr[Fin[n_dst], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], T_val],
    n_ch: Nat,
    n_p: Nat,
    *,
    accumulate: Const[bool] = True,
):
    """Scatter (or add) all 8 octant children from ``(nb, ch, 2, p, 2, p, 2, p)``."""
    for idx in oct_slots.dom:
        b = idx // 8
        s0 = idx % 2
        s1 = (idx // 2) % 2
        s2 = (idx // 4) % 2
        db = oct_slots[idx]
        for c in out_proxy.dom[db]:
            for i0 in out_proxy.dom[db, c]:
                for i1 in out_proxy.dom[db, c, i0]:
                    for i2 in out_proxy.dom[db, c, i0, i1]:
                        if accumulate:
                            out_proxy[db, c, i0, i1, i2] += in_oct[
                                b, c, s0, i0, s1, i1, s2, i2
                            ]
                        else:
                            out_proxy[db, c, i0, i1, i2] = in_oct[
                                b, c, s0, i0, s1, i1, s2, i2
                            ]


@kernel
def dmk_scatter_octants_3d_fp16_kernel(
    in_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        Fin[2],
        Fin[n_p],
        np.float32,
    ],
    oct_slots: Arr[Fin[8 * nb], Distinct[Fin[n_dst]]],
    out_bits: Arr[Fin[n_dst], Fin[n_ch], Fin[n_p], Fin[n_p], Fin[n_p], np.uint16],
    out_scales: Arr[Fin[n_dst], Fin[n_ch], np.float32],
    n_ch: Nat,
    n_p: Nat,
    *,
    accumulate: Const[bool] = True,
):
    """Fused 8-octant FP16 (optionally accumulating) rescale + scatter."""
    for idx in oct_slots.dom:
        b = idx // 8
        s0 = idx % 2
        s1 = (idx // 2) % 2
        s2 = (idx // 4) % 2
        db = oct_slots[idx]
        for c in out_bits.dom[db]:
            if n_p > 0:
                s_tmp = scratch((1,), np.float32)
                if accumulate:
                    s_tmp[0] = reduce_max(
                        l_abs(
                            in_oct[b, c, s0, i0, s1, i1, s2, i2]
                            + _decode_fp16_bits(
                                out_bits[db, c, i0, i1, i2], out_scales[db, c]
                            )
                        )
                        for i0 in out_bits.dom[db, c]
                        for i1 in out_bits.dom[db, c, i0]
                        for i2 in out_bits.dom[db, c, i0, i1]
                    )
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for i0_w in out_bits.dom[db, c]:
                        for i1_w in out_bits.dom[db, c, i0_w]:
                            for i2_w in out_bits.dom[db, c, i0_w, i1_w]:
                                e_tmp = scratch((3,), np.float32)
                                e_tmp[0] = (
                                    in_oct[b, c, s0, i0_w, s1, i1_w, s2, i2_w]
                                    + _decode_fp16_bits(
                                        out_bits[db, c, i0_w, i1_w, i2_w],
                                        out_scales[db, c],
                                    )
                                ) * inv_s
                                e_tmp[1] = floor(
                                    log2(
                                        where(
                                            l_abs(e_tmp[0])
                                            >= np.float32(6.103515625e-5),
                                            l_abs(e_tmp[0]),
                                            np.float32(1.0),
                                        )
                                    )
                                )
                                e_tmp[2] = where(
                                    e_tmp[1] < np.float32(-14.0),
                                    np.float32(-14.0),
                                    where(
                                        e_tmp[1] > np.float32(0.0),
                                        np.float32(0.0),
                                        e_tmp[1],
                                    ),
                                )
                                out_bits[db, c, i0_w, i1_w, i2_w] = (
                                    _encode_fp16_bits_from_scratch(e_tmp)
                                )
                    out_scales[db, c] = s_tmp[0]
                else:
                    s_tmp[0] = reduce_max(
                        l_abs(in_oct[b, c, s0, i0, s1, i1, s2, i2])
                        for i0 in out_bits.dom[db, c]
                        for i1 in out_bits.dom[db, c, i0]
                        for i2 in out_bits.dom[db, c, i0, i1]
                    )
                    inv_s = where(
                        s_tmp[0] > np.float32(0.0),
                        np.float32(1.0) / s_tmp[0],
                        np.float32(0.0),
                    )
                    for i0_w in out_bits.dom[db, c]:
                        for i1_w in out_bits.dom[db, c, i0_w]:
                            for i2_w in out_bits.dom[db, c, i0_w, i1_w]:
                                e_tmp = scratch((3,), np.float32)
                                e_tmp[0] = (
                                    in_oct[b, c, s0, i0_w, s1, i1_w, s2, i2_w]
                                    * inv_s
                                )
                                e_tmp[1] = floor(
                                    log2(
                                        where(
                                            l_abs(e_tmp[0])
                                            >= np.float32(6.103515625e-5),
                                            l_abs(e_tmp[0]),
                                            np.float32(1.0),
                                        )
                                    )
                                )
                                e_tmp[2] = where(
                                    e_tmp[1] < np.float32(-14.0),
                                    np.float32(-14.0),
                                    where(
                                        e_tmp[1] > np.float32(0.0),
                                        np.float32(0.0),
                                        e_tmp[1],
                                    ),
                                )
                                out_bits[db, c, i0_w, i1_w, i2_w] = (
                                    _encode_fp16_bits_from_scratch(e_tmp)
                                )
                    out_scales[db, c] = s_tmp[0]


@kernel
def dmk_gather_octant_leaves_3d_kernel(
    values: Arr[Fin[n_ch], Fin[n_pts], T_val],
    weights: Arr[Fin[n_pts], T_val],
    oct_gidx: Arr[Fin[nb], Fin[8], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        T_val,
    ],
):
    """Gather and weight 8 octant leaves into ``(nb, ch, 2,q,2,q,2,q)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    pid = oct_gidx[b, slot, i0, i1, i2]
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        values[c, pid] * weights[pid]
                                    )


@kernel
def dmk_gather_octant_leaves_3d_unweighted_kernel(
    values: Arr[Fin[n_ch], Fin[n_pts], T_val],
    oct_gidx: Arr[Fin[nb], Fin[8], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        T_val,
    ],
):
    """Gather 8 octant leaves into ``(nb, ch, 2,q,2,q,2,q)`` (unweighted)."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    pid = oct_gidx[b, slot, i0, i1, i2]
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = values[
                                        c, pid
                                    ]


@kernel
def dmk_gather_octant_leaves_3d_fp16_kernel(
    leaf_bits: Arr[
        Fin[n_src], Fin[n_ch], Fin[q_ord], Fin[q_ord], Fin[q_ord], np.uint16
    ],
    leaf_scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    oct_lpos: Arr[Fin[nb], Fin[8], Fin[n_src]],
    weights: Arr[Fin[n_pts], np.float32],
    oct_gidx: Arr[Fin[nb], Fin[8], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        np.float32,
    ],
):
    """Gather, FP16-unpack, and weight 8 octant leaves into ``(nb,ch,2,q,...)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                lpos = oct_lpos[b, slot]
                                sc = leaf_scales[lpos, c]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    val = _decode_fp16_bits(
                                        leaf_bits[lpos, c, i0, i1, i2], sc
                                    )
                                    pid = oct_gidx[b, slot, i0, i1, i2]
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        val * weights[pid]
                                    )


@kernel
def dmk_gather_octant_leaves_3d_fp16_unweighted_kernel(
    leaf_bits: Arr[
        Fin[n_src], Fin[n_ch], Fin[q_ord], Fin[q_ord], Fin[q_ord], np.uint16
    ],
    leaf_scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    oct_lpos: Arr[Fin[nb], Fin[8], Fin[n_src]],
    out_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        np.float32,
    ],
):
    """Gather and FP16-unpack 8 octant leaves into ``(nb, ch, 2,q,2,q,2,q)``."""
    for b in out_oct.dom:
        for c in out_oct.dom[b]:
            for s0 in out_oct.dom[b, c]:
                for i0 in out_oct.dom[b, c, s0]:
                    for s1 in out_oct.dom[b, c, s0, i0]:
                        for i1 in out_oct.dom[b, c, s0, i0, s1]:
                            for s2 in out_oct.dom[b, c, s0, i0, s1, i1]:
                                slot = s0 + 2 * s1 + 4 * s2
                                lpos = oct_lpos[b, slot]
                                sc = leaf_scales[lpos, c]
                                for i2 in out_oct.dom[b, c, s0, i0, s1, i1, s2]:
                                    out_oct[b, c, s0, i0, s1, i1, s2, i2] = (
                                        _decode_fp16_bits(
                                            leaf_bits[lpos, c, i0, i1, i2], sc
                                        )
                                    )


@kernel
def dmk_scatter_octant_leaves_3d_kernel(
    in_oct: Arr[
        Fin[nb],
        Fin[n_ch],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        Fin[2],
        Fin[q_ord],
        T_val,
    ],
    oct_gidx: Arr[
        Fin[8 * nb], Fin[q_ord], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]
    ],
    out_pts: Arr[Fin[n_ch], Fin[n_pts], T_val],
    n_ch: Nat,
):
    """Scatter 8 octant leaf potentials from ``(nb, ch, 2,q,2,q,2,q)`` to tree."""
    for idx in oct_gidx.dom:
        b = idx // 8
        s0 = idx % 2
        s1 = (idx // 2) % 2
        s2 = (idx // 4) % 2
        for c in out_pts.dom:
            for i0 in oct_gidx.dom[idx]:
                for i1 in oct_gidx.dom[idx, i0]:
                    for i2 in oct_gidx.dom[idx, i0, i1]:
                        out_pts[c, oct_gidx[idx, i0, i1, i2]] = in_oct[
                            b, c, s0, i0, s1, i1, s2, i2
                        ]
