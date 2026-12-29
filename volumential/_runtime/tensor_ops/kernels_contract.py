# SPDX-License-Identifier: MIT
"""Loopty ``@kernel`` definitions for tensor contractions, transposes, packing."""

from __future__ import annotations

from loopty import Arr, Const, Fin, Nat, kernel, reduce_sum, scratch

from volumential._runtime.tensor_ops._common import (
    T_int,
    T_mat,
    T_out,
    T_work,
    T_x,
    _maybe_real,
    boxes_per_wg,
    inner,
    m0,
    m1,
    m2,
    n,
    n0,
    n1,
    n2,
    n_in,
    n_out,
    nb,
    ncols,
    nrows,
    outer,
)


@kernel
def pack_int_to_inexact_kernel(
    src: Arr[Fin[n], T_int],
    out: Arr[Fin[n], T_out],
):
    """Pack and cast a strided 1D integer array to a contiguous inexact array."""
    for i in out.dom:
        out[i] = src[i]


@kernel
def contract_axis_kernel(
    n_in: Nat,
    n_out: Nat,
    inner: Nat,
    x: Arr[Fin[outer], Fin[n_in], Fin[inner], T_x],
    mat: Arr[Fin[n_out], Fin[n_in], T_mat],
    out: Arr[Fin[outer], Fin[n_out], Fin[inner], T_out],
    *,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Apply 1D contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    for b in out.dom:
        for o in out.dom[b]:
            for r in out.dom[b, o]:
                val = _maybe_real(
                    reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o]),
                    take_real,
                )
                if accumulate:
                    out[b, o, r] += val
                else:
                    out[b, o, r] = val


@kernel
def transpose_2d_kernel(
    src: Arr[Fin[nrows], Fin[ncols], T_mat],
    dst: Arr[Fin[ncols], Fin[nrows], T_mat],
):
    """Transpose a 2D factor matrix ``dst[j, i] = src[i, j]`` on device."""
    for j in dst.dom:
        for i in dst.dom[j]:
            dst[j, i] = src[i, j]


@kernel
def contract_last_axis_gpu_kernel(
    n_in: Nat,
    n_out: Nat,
    x: Arr[Fin[outer], Fin[n_in], T_x],
    mat_t: Arr[Fin[n_in], Fin[n_out], T_mat],
    out: Arr[Fin[outer], Fin[n_out], T_out],
    *,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Cooperative ``__local``-staged GPU contraction for ``inner_size == 1``."""
    x_loc = scratch((out.dom, mat_t.dom), dtype=T_x)
    for b in out.dom:
        for ps in x.dom[b]:
            x_loc[b, ps] = x[b, ps]
        for o in out.dom[b]:
            val = _maybe_real(
                reduce_sum(mat_t[p, o] * x_loc[b, p] for p in mat_t.dom),
                take_real,
            )
            if accumulate:
                out[b, o] += val
            else:
                out[b, o] = val


@kernel
def contract_2d_s0_fwd(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], T_x],
    a0: Arr[Fin[m0], Fin[n0], T_mat],
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], T_work],
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
):
    """Stage 0 of forward 2D fused contraction (contracts axis 0: ``n0 -> m0``)."""
    for b, i0, j1 in t0.dom:
        t0[b, i0, j1] = reduce_sum(x[b, j0, j1] * a0[i0, j0] for j0 in a0.dom[0])


@kernel
def contract_2d_s1_fwd(
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], T_work],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], T_out],
    *,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Stage 1 of forward 2D fused contraction (contracts axis 1: ``n1 -> m1``)."""
    for b, i0, i1 in out.dom:
        val = _maybe_real(
            reduce_sum(t0[b, i0, j1] * a1[i1, j1] for j1 in a1.dom[0]), take_real
        )
        if accumulate:
            out[b, i0, i1] += val
        else:
            out[b, i0, i1] = val


@kernel
def contract_2d_fwd_program(
    x,
    a0,
    a1,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Two-stage forward (axis ``0 -> 1``) 2D separable contraction program."""
    t0 = Arr.zeros((x.dom.size, m0, n1), dtype=T_work)
    contract_2d_s0_fwd(x, a0, t0, n0=n0, n1=n1, m0=m0)
    contract_2d_s1_fwd(
        t0, a1, out, n1=n1, m0=m0, m1=m1, take_real=take_real, accumulate=accumulate
    )


@kernel
def contract_2d_s0_rev(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], T_x],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    t0: Arr[Fin[nb], Fin[n0], Fin[m1], T_work],
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m1: Const[int] = 4,
):
    """Stage 0 of reverse 2D fused contraction (contracts axis 1: ``n1 -> m1``)."""
    for b, j0, i1 in t0.dom:
        t0[b, j0, i1] = reduce_sum(x[b, j0, j1] * a1[i1, j1] for j1 in a1.dom[0])


@kernel
def contract_2d_s1_rev(
    t0: Arr[Fin[nb], Fin[n0], Fin[m1], T_work],
    a0: Arr[Fin[m0], Fin[n0], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], T_out],
    *,
    n0: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Stage 1 of reverse 2D fused contraction (contracts axis 0: ``n0 -> m0``)."""
    for b, i0, i1 in out.dom:
        val = _maybe_real(
            reduce_sum(t0[b, j0, i1] * a0[i0, j0] for j0 in a0.dom[0]), take_real
        )
        if accumulate:
            out[b, i0, i1] += val
        else:
            out[b, i0, i1] = val


@kernel
def contract_2d_rev_program(
    x,
    a0,
    a1,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Two-stage reverse (axis ``1 -> 0``) 2D separable contraction program."""
    t0 = Arr.zeros((x.dom.size, n0, m1), dtype=T_work)
    contract_2d_s0_rev(x, a1, t0, n0=n0, n1=n1, m1=m1)
    contract_2d_s1_rev(
        t0, a0, out, n0=n0, m0=m0, m1=m1, take_real=take_real, accumulate=accumulate
    )


@kernel
def contract_3d_s0_fwd(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[n2], T_x],
    a0: Arr[Fin[m0], Fin[n0], T_mat],
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], Fin[n2], T_work],
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
):
    """Stage 0 of forward 3D fused contraction (contracts axis 0: ``n0 -> m0``)."""
    for b, i0, j1, j2 in t0.dom:
        t0[b, i0, j1, j2] = reduce_sum(
            x[b, j0, j1, j2] * a0[i0, j0] for j0 in a0.dom[0]
        )


@kernel
def contract_3d_s1_fwd(
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], Fin[n2], T_work],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], T_work],
    *,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
):
    """Stage 1 of forward 3D fused contraction (contracts axis 1: ``n1 -> m1``)."""
    for b, i0, i1, j2 in t1.dom:
        t1[b, i0, i1, j2] = reduce_sum(
            t0[b, i0, j1, j2] * a1[i1, j1] for j1 in a1.dom[0]
        )


@kernel
def contract_3d_s2_fwd(
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], T_work],
    a2: Arr[Fin[m2], Fin[n2], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], T_out],
    *,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Stage 2 of forward 3D fused contraction (contracts axis 2: ``n2 -> m2``)."""
    for b, i0, i1, i2 in out.dom:
        val = _maybe_real(
            reduce_sum(t1[b, i0, i1, j2] * a2[i2, j2] for j2 in a2.dom[0]),
            take_real,
        )
        if accumulate:
            out[b, i0, i1, i2] += val
        else:
            out[b, i0, i1, i2] = val


@kernel
def contract_3d_s2_fwd_t(
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], T_work],
    a2_t: Arr[Fin[n2], Fin[m2], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], T_out],
    *,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Stage 2 of slab-fused forward 3D contraction with transposed ``a2_t``."""
    for b, i0, i1, i2 in out.dom:
        val = _maybe_real(
            reduce_sum(t1[b, i0, i1, j2] * a2_t[j2, i2] for j2 in a2_t.dom),
            take_real,
        )
        if accumulate:
            out[b, i0, i1, i2] += val
        else:
            out[b, i0, i1, i2] = val


@kernel
def contract_3d_slab_fwd_program(
    x,
    a0,
    a1,
    a2_t,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Three-stage ``(b, i0)``-slab fused forward 3D contraction with ``a2_t``."""
    t0 = Arr.zeros((x.dom.size, m0, n1, n2), dtype=T_work)
    t1 = Arr.zeros((x.dom.size, m0, m1, n2), dtype=T_work)
    contract_3d_s0_fwd(x, a0, t0, n0=n0, n1=n1, n2=n2, m0=m0)
    contract_3d_s1_fwd(t0, a1, t1, n1=n1, n2=n2, m0=m0, m1=m1)
    contract_3d_s2_fwd_t(
        t1,
        a2_t,
        out,
        n2=n2,
        m0=m0,
        m1=m1,
        m2=m2,
        take_real=take_real,
        accumulate=accumulate,
    )


@kernel
def contract_3d_box_fused(
    x: Arr[Fin[nb], Fin[boxes_per_wg], Fin[n0], Fin[n1], Fin[n2], T_x],
    a0: Arr[Fin[m0], Fin[n0], T_mat],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    a2_t: Arr[Fin[n2], Fin[m2], T_mat],
    out: Arr[Fin[nb], Fin[boxes_per_wg], Fin[m0], Fin[m1], Fin[m2], T_out],
    *,
    boxes_per_wg: Const[int] = 1,
    n0: Const[int] = 9,
    n1: Const[int] = 9,
    n2: Const[int] = 9,
    m0: Const[int] = 13,
    m1: Const[int] = 13,
    m2: Const[int] = 7,
    tile_m0: Const[int] = 13,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Plane-streaming fused 3D GPU contraction with coalesced ``a2_t``.

    Supports optional multi-box packing. Streams input planes
    ``x[b, bi, j0, :, :]`` once per box into a bank-conflict-free
    ``(n1, m2 + 1)`` ``__local`` slab after contracting axis 2, contracts axis 1
    into a scalar register, and accumulates axis 0 into unrolled per-item
    registers (writing coalesced along ``i2``).  When ``boxes_per_wg > 1``, packs
    multiple boxes per work-group along ``l.2`` to eliminate warp-tail waste on
    small-WG 3D shapes.  When ``tile_m0 < m0``, chunks ``m0`` inside the same
    work-group to keep register footprint ``<= 128 B``.
    """
    if boxes_per_wg > 1:
        for b in x.dom:
            acc = scratch((boxes_per_wg, m1, m2, m0), dtype=T_out)
            for bi_z in acc.dom:
                for i1_z in acc.dom[bi_z]:
                    for i2_z in acc.dom[bi_z, i1_z]:
                        for i0_z in acc.dom[bi_z, i1_z, i2_z]:
                            acc[bi_z, i1_z, i2_z, i0_z] = 0.0
            for j0 in a0.dom[0]:
                t0 = scratch((boxes_per_wg, n1, m2 + 1), dtype=T_mat)
                v_buf = scratch((boxes_per_wg, m1, m2 + 1), dtype=T_mat)
                for bi_a in x.dom[b]:
                    for j1_a in a1.dom[0]:
                        for i2_a in a2_t.dom[0]:
                            t0[bi_a, j1_a, i2_a] = reduce_sum(
                                x[b, bi_a, j0, j1_a, j2] * a2_t[j2, i2_a]
                                for j2 in a2_t.dom
                            )
                for bi_v in x.dom[b]:
                    for i1_v in a1.dom:
                        for i2_v in a2_t.dom[0]:
                            v_buf[bi_v, i1_v, i2_v] = reduce_sum(
                                t0[bi_v, j1_b, i2_v] * a1[i1_v, j1_b]
                                for j1_b in a1.dom[i1_v]
                            )
                for bi_c in acc.dom:
                    for i1_c in acc.dom[bi_c]:
                        for i2_c in acc.dom[bi_c, i1_c]:
                            for i0_c in acc.dom[bi_c, i1_c, i2_c]:
                                acc[bi_c, i1_c, i2_c, i0_c] += _maybe_real(
                                    a0[i0_c, j0] * v_buf[bi_c, i1_c, i2_c],
                                    take_real,
                                )
            for bi_w in acc.dom:
                for i1_w in acc.dom[bi_w]:
                    for i2_w in acc.dom[bi_w, i1_w]:
                        for i0_w in acc.dom[bi_w, i1_w, i2_w]:
                            if accumulate:
                                out[b, bi_w, i0_w, i1_w, i2_w] += acc[
                                    bi_w, i1_w, i2_w, i0_w
                                ]
                            else:
                                out[b, bi_w, i0_w, i1_w, i2_w] = acc[
                                    bi_w, i1_w, i2_w, i0_w
                                ]
    else:
        for b in x.dom:
            if tile_m0 >= m0:
                acc = scratch((m1, m2, m0), dtype=T_out)
                for i1_z in acc.dom:
                    for i2_z in acc.dom[i1_z]:
                        for i0_z in acc.dom[i1_z, i2_z]:
                            acc[i1_z, i2_z, i0_z] = 0.0
                for j0 in a0.dom[0]:
                    t0 = scratch((n1, m2 + 1), dtype=T_mat)
                    v_buf = scratch((m1, m2 + 1), dtype=T_mat)
                    for j1_a in a1.dom[0]:
                        for i2_a in a2_t.dom[0]:
                            t0[j1_a, i2_a] = reduce_sum(
                                x[b, 0, j0, j1_a, j2] * a2_t[j2, i2_a]
                                for j2 in a2_t.dom
                            )
                    for i1_v in a1.dom:
                        for i2_v in a2_t.dom[0]:
                            v_buf[i1_v, i2_v] = reduce_sum(
                                t0[j1_b, i2_v] * a1[i1_v, j1_b]
                                for j1_b in a1.dom[i1_v]
                            )
                    for i1_c in acc.dom:
                        for i2_c in acc.dom[i1_c]:
                            for i0_c in acc.dom[i1_c, i2_c]:
                                acc[i1_c, i2_c, i0_c] += _maybe_real(
                                    a0[i0_c, j0] * v_buf[i1_c, i2_c], take_real
                                )
                for i1_w in acc.dom:
                    for i2_w in acc.dom[i1_w]:
                        for i0_w in acc.dom[i1_w, i2_w]:
                            if accumulate:
                                out[b, 0, i0_w, i1_w, i2_w] += acc[i1_w, i2_w, i0_w]
                            else:
                                out[b, 0, i0_w, i1_w, i2_w] = acc[i1_w, i2_w, i0_w]
            else:
                n_c0_c = (m0 + tile_m0 - 1) // tile_m0
                for c0 in a0.dom:
                    if c0 < n_c0_c:
                        acc = scratch((m1, m2, tile_m0), dtype=T_out)
                        for i1_z in acc.dom:
                            for i2_z in acc.dom[i1_z]:
                                for i0_z in acc.dom[i1_z, i2_z]:
                                    acc[i1_z, i2_z, i0_z] = 0.0
                        for j0 in a0.dom[0]:
                            t0 = scratch((n1, m2 + 1), dtype=T_mat)
                            v_buf = scratch((m1, m2 + 1), dtype=T_mat)
                            for j1_a in a1.dom[0]:
                                for i2_a in a2_t.dom[0]:
                                    t0[j1_a, i2_a] = reduce_sum(
                                        x[b, 0, j0, j1_a, j2] * a2_t[j2, i2_a]
                                        for j2 in a2_t.dom
                                    )
                            for i1_v in a1.dom:
                                for i2_v in a2_t.dom[0]:
                                    v_buf[i1_v, i2_v] = reduce_sum(
                                        t0[j1_b, i2_v] * a1[i1_v, j1_b]
                                        for j1_b in a1.dom[i1_v]
                                    )
                            for i1_c in acc.dom:
                                for i2_c in acc.dom[i1_c]:
                                    for i0_c in acc.dom[i1_c, i2_c]:
                                        i0_g = c0 * tile_m0 + i0_c
                                        if i0_g < m0:
                                            acc[i1_c, i2_c, i0_c] += _maybe_real(
                                                a0[i0_g, j0] * v_buf[i1_c, i2_c],
                                                take_real,
                                            )
                        for i1_w in acc.dom:
                            for i2_w in acc.dom[i1_w]:
                                for i0_w in acc.dom[i1_w, i2_w]:
                                    i0_gw = c0 * tile_m0 + i0_w
                                    if i0_gw < m0:
                                        if accumulate:
                                            out[b, 0, i0_gw, i1_w, i2_w] += acc[
                                                i1_w, i2_w, i0_w
                                            ]
                                        else:
                                            out[b, 0, i0_gw, i1_w, i2_w] = acc[
                                                i1_w, i2_w, i0_w
                                            ]


@kernel
def contract_3d_fwd_program(
    x,
    a0,
    a1,
    a2,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Three-stage forward (axis ``0 -> 1 -> 2``) 3D contraction program."""
    t0 = Arr.zeros((x.dom.size, m0, n1, n2), dtype=T_work)
    t1 = Arr.zeros((x.dom.size, m0, m1, n2), dtype=T_work)
    contract_3d_s0_fwd(x, a0, t0, n0=n0, n1=n1, n2=n2, m0=m0)
    contract_3d_s1_fwd(t0, a1, t1, n1=n1, n2=n2, m0=m0, m1=m1)
    contract_3d_s2_fwd(
        t1,
        a2,
        out,
        n2=n2,
        m0=m0,
        m1=m1,
        m2=m2,
        take_real=take_real,
        accumulate=accumulate,
    )


@kernel
def contract_3d_s0_rev(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[n2], T_x],
    a2: Arr[Fin[m2], Fin[n2], T_mat],
    t0: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[m2], T_work],
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m2: Const[int] = 4,
):
    """Stage 0 of reverse 3D fused contraction (contracts axis 2: ``n2 -> m2``)."""
    for b, j0, j1, i2 in t0.dom:
        t0[b, j0, j1, i2] = reduce_sum(
            x[b, j0, j1, j2] * a2[i2, j2] for j2 in a2.dom[0]
        )


@kernel
def contract_3d_s1_rev(
    t0: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[m2], T_work],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    t1: Arr[Fin[nb], Fin[n0], Fin[m1], Fin[m2], T_work],
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
):
    """Stage 1 of reverse 3D fused contraction (contracts axis 1: ``n1 -> m1``)."""
    for b, j0, i1, i2 in t1.dom:
        t1[b, j0, i1, i2] = reduce_sum(
            t0[b, j0, j1, i2] * a1[i1, j1] for j1 in a1.dom[0]
        )


@kernel
def contract_3d_s2_rev(
    t1: Arr[Fin[nb], Fin[n0], Fin[m1], Fin[m2], T_work],
    a0: Arr[Fin[m0], Fin[n0], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], T_out],
    *,
    n0: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Stage 2 of reverse 3D fused contraction (contracts axis 0: ``n0 -> m0``)."""
    for b, i0, i1, i2 in out.dom:
        val = _maybe_real(
            reduce_sum(t1[b, j0, i1, i2] * a0[i0, j0] for j0 in a0.dom[0]),
            take_real,
        )
        if accumulate:
            out[b, i0, i1, i2] += val
        else:
            out[b, i0, i1, i2] = val


@kernel
def contract_3d_rev_program(
    x,
    a0,
    a1,
    a2,
    out,
    *,
    n0: Const[int] = 4,
    n1: Const[int] = 4,
    n2: Const[int] = 4,
    m0: Const[int] = 4,
    m1: Const[int] = 4,
    m2: Const[int] = 4,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Three-stage reverse (axis ``2 -> 1 -> 0``) 3D contraction program."""
    t0 = Arr.zeros((x.dom.size, n0, n1, m2), dtype=T_work)
    t1 = Arr.zeros((x.dom.size, n0, m1, m2), dtype=T_work)
    contract_3d_s0_rev(x, a2, t0, n0=n0, n1=n1, n2=n2, m2=m2)
    contract_3d_s1_rev(t0, a1, t1, n0=n0, n1=n1, m1=m1, m2=m2)
    contract_3d_s2_rev(
        t1,
        a0,
        out,
        n0=n0,
        m0=m0,
        m1=m1,
        m2=m2,
        take_real=take_real,
        accumulate=accumulate,
    )
