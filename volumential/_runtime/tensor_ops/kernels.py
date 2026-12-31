# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty ``@kernel`` definitions for contractions, marshalling, and FP16."""

from __future__ import annotations

from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Dim,
    Distinct,
    DType,
    Fin,
    Int,
    Nat,
    Ragged,
    Real,
    dims,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
)
from loopty.math import (
    abs as l_abs,
    bit_and,
    exp2,
    floor,
    imag,
    isfinite,
    log2,
    real,
    rint,
    rshift,
    where,
)


_CI, _CB = Const[int], Const[bool]
T_any = DType("T_any", default=Real)
T_int = DType("T_int", default=Int, kind="integer")
T_x, T_mat = (DType(nm, default=Real, kind="inexact") for nm in ("T_x", "T_mat"))
T_work, T_out, T_w = (
    DType(nm, default=Real, kind="inexact") for nm in ("T_work", "T_out", "T_w")
)
n, nb, boxes_per_wg, outer, n_in, n_out, inner = dims(
    "n nb boxes_per_wg outer n_in n_out inner"
)
n0, n1, n2, m0, m1, m2 = dims("n0 n1 n2 m0 m1 m2")
n_src, n_dst, n_sel, stride = dims("n_src n_dst n_sel stride")
n_ch, n_pts, n_leaves, n_q = dims("n_ch n_pts n_leaves n_q")
nrows, ncols, n_blocks, n_values, n_rows = dims(
    "nrows ncols n_blocks n_values n_rows"
)
blk, entries = Ragged("blk"), Ragged("entries")
_DIM_EXPORTS: dict[str, Any] = {
    k: v for k, v in locals().items() if isinstance(v, (Dim, type(blk)))
}

def _maybe_real(val: Any, take_real: Any) -> Any:
    """Pure tracing helper returning ``real(val)`` when *take_real* is true."""
    return real(val) if take_real else val
def _store(arr: Any, idx: Any, val: Any, accumulate: Any, take_real: Any = False):
    """Pure tracing helper writing or accumulating *val* (optionally ``real``)."""
    v = _maybe_real(val, take_real)
    if accumulate:
        arr[idx] += v
    else:
        arr[idx] = v
def _decode_fp16_bits(bits: Any, scale: Any) -> Any:
    """Pure tracing helper decoding IEEE-754 binary16 ``uint16`` bits."""
    u0, u16, f32 = np.uint16(0), np.uint16, np.float32
    sign = rshift(bits, u16(15))
    exp_u = let(bit_and(rshift(bits, u16(10)), u16(31)))
    mant_u = bit_and(bits, u16(1023))
    mag = where(
        exp_u > u0,
        (f32(1.0) + mant_u * f32(1.0 / 1024.0)) * exp2(exp_u - f32(15.0)),
        mant_u * f32(1.0 / 16777216.0),
    )
    return mag * where(sign != u0, f32(0.0) - scale, scale)

@kernel
def pack_int_to_inexact_kernel(src: Arr[Fin[n], T_int], out: Arr[Fin[n], T_out]):
    """Pack and cast a strided 1D integer array to a contiguous inexact array."""
    for i in out.dom:
        out[i] = src[i]
@kernel
def contract_axis_kernel(
    n_in: Nat, n_out: Nat, inner: Nat,
    x: Arr[Fin[outer], Fin[n_in], Fin[inner], T_x],
    mat: Arr[Fin[n_out], Fin[n_in], T_mat],
    out: Arr[Fin[outer], Fin[n_out], Fin[inner], T_out],
    *, take_real: _CB = False, accumulate: _CB = False,
):
    """Apply 1D contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    for b, o, r in out.dom:
        val = reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
        _store(out, (b, o, r), val, accumulate, take_real)
@kernel
def transpose_2d_kernel(
    src: Arr[Fin[nrows], Fin[ncols], T_mat], dst: Arr[Fin[ncols], Fin[nrows], T_mat]
):
    """Transpose a 2D factor matrix ``dst[j, i] = src[i, j]`` on device."""
    for j, i in dst.dom:
        dst[j, i] = src[i, j]
@kernel
def contract_last_axis_gpu_kernel(
    n_in: Nat, n_out: Nat, x: Arr[Fin[outer], Fin[n_in], T_x],
    mat_t: Arr[Fin[n_in], Fin[n_out], T_mat],
    out: Arr[Fin[outer], Fin[n_out], T_out],
    *, take_real: _CB = False, accumulate: _CB = False,
):
    """Cooperative ``__local``-staged GPU contraction for ``inner_size == 1``."""
    x_loc = scratch((out.dom, mat_t.dom), dtype=T_x)
    for b in out.dom:
        for ps in x.dom[b]:
            x_loc[b, ps] = x[b, ps]
        for o in out.dom[b]:
            val = reduce_sum(mat_t[p, o] * x_loc[b, p] for p in mat_t.dom)
            _store(out, (b, o), val, accumulate, take_real)

@kernel
def contract_2d_s0_fwd(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], T_x], a0: Arr[Fin[m0], Fin[n0], T_mat],
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], T_work],
    *, n0: _CI = 4, n1: _CI = 4, m0: _CI = 4,
):
    """Stage 0 of forward 2D fused contraction (axis 0: ``n0 -> m0``)."""
    for b, i0, j1 in t0.dom:
        t0[b, i0, j1] = reduce_sum(x[b, j0, j1] * a0[i0, j0] for j0 in a0.dom[0])
@kernel
def contract_2d_s1_fwd(
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], T_work], a1: Arr[Fin[m1], Fin[n1], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], T_out],
    *, n1: _CI = 4, m0: _CI = 4, m1: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Stage 1 of forward 2D fused contraction (axis 1: ``n1 -> m1``)."""
    for b, i0, i1 in out.dom:
        val = reduce_sum(t0[b, i0, j1] * a1[i1, j1] for j1 in a1.dom[0])
        _store(out, (b, i0, i1), val, accumulate, take_real)
@kernel
def contract_2d_fwd_program(
    x, a0, a1, out, *, n0: _CI = 4, n1: _CI = 4, m0: _CI = 4, m1: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Two-stage forward (axis ``0 -> 1``) 2D separable contraction program."""
    t0 = Arr.zeros((x.dom.size, m0, n1), dtype=T_work)
    contract_2d_s0_fwd(x, a0, t0, n0=n0, n1=n1, m0=m0)
    contract_2d_s1_fwd(
        t0, a1, out, n1=n1, m0=m0, m1=m1, take_real=take_real, accumulate=accumulate
    )
@kernel
def contract_2d_s0_rev(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], T_x], a1: Arr[Fin[m1], Fin[n1], T_mat],
    t0: Arr[Fin[nb], Fin[n0], Fin[m1], T_work],
    *, n0: _CI = 4, n1: _CI = 4, m1: _CI = 4,
):
    """Stage 0 of reverse 2D fused contraction (axis 1: ``n1 -> m1``)."""
    for b, j0, i1 in t0.dom:
        t0[b, j0, i1] = reduce_sum(x[b, j0, j1] * a1[i1, j1] for j1 in a1.dom[0])
@kernel
def contract_2d_s1_rev(
    t0: Arr[Fin[nb], Fin[n0], Fin[m1], T_work], a0: Arr[Fin[m0], Fin[n0], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], T_out],
    *, n0: _CI = 4, m0: _CI = 4, m1: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Stage 1 of reverse 2D fused contraction (axis 0: ``n0 -> m0``)."""
    for b, i0, i1 in out.dom:
        val = reduce_sum(t0[b, j0, i1] * a0[i0, j0] for j0 in a0.dom[0])
        _store(out, (b, i0, i1), val, accumulate, take_real)
@kernel
def contract_2d_rev_program(
    x, a0, a1, out, *, n0: _CI = 4, n1: _CI = 4, m0: _CI = 4, m1: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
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
    *, n0: _CI = 4, n1: _CI = 4, n2: _CI = 4, m0: _CI = 4,
):
    """Stage 0 of forward 3D fused contraction (axis 0: ``n0 -> m0``)."""
    for b, i0, j1, j2 in t0.dom:
        t0[b, i0, j1, j2] = reduce_sum(
            x[b, j0, j1, j2] * a0[i0, j0] for j0 in a0.dom[0]
        )
@kernel
def contract_3d_s1_fwd(
    t0: Arr[Fin[nb], Fin[m0], Fin[n1], Fin[n2], T_work],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], T_work],
    *, n1: _CI = 4, n2: _CI = 4, m0: _CI = 4, m1: _CI = 4,
):
    """Stage 1 of forward 3D fused contraction (axis 1: ``n1 -> m1``)."""
    for b, i0, i1, j2 in t1.dom:
        t1[b, i0, i1, j2] = reduce_sum(
            t0[b, i0, j1, j2] * a1[i1, j1] for j1 in a1.dom[0]
        )
@kernel
def contract_3d_s2_fwd(
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], T_work],
    a2: Arr[Fin[m2], Fin[n2], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], T_out],
    *, n2: _CI = 4, m0: _CI = 4, m1: _CI = 4, m2: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Stage 2 of forward 3D fused contraction (axis 2: ``n2 -> m2``)."""
    for b, i0, i1, i2 in out.dom:
        val = reduce_sum(t1[b, i0, i1, j2] * a2[i2, j2] for j2 in a2.dom[0])
        _store(out, (b, i0, i1, i2), val, accumulate, take_real)
@kernel
def contract_3d_s2_fwd_t(
    t1: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[n2], T_work],
    a2_t: Arr[Fin[n2], Fin[m2], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], T_out],
    *, n2: _CI = 4, m0: _CI = 4, m1: _CI = 4, m2: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Stage 2 of slab-fused forward 3D contraction with transposed ``a2_t``."""
    for b, i0, i1, i2 in out.dom:
        val = reduce_sum(t1[b, i0, i1, j2] * a2_t[j2, i2] for j2 in a2_t.dom)
        _store(out, (b, i0, i1, i2), val, accumulate, take_real)
@kernel
def contract_3d_slab_fwd_program(
    x, a0, a1, a2_t, out, *, n0: _CI = 4, n1: _CI = 4, n2: _CI = 4,
    m0: _CI = 4, m1: _CI = 4, m2: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Three-stage ``(b, i0)``-slab fused forward 3D contraction with ``a2_t``."""
    t0 = Arr.zeros((x.dom.size, m0, n1, n2), dtype=T_work)
    t1 = Arr.zeros((x.dom.size, m0, m1, n2), dtype=T_work)
    contract_3d_s0_fwd(x, a0, t0, n0=n0, n1=n1, n2=n2, m0=m0)
    contract_3d_s1_fwd(t0, a1, t1, n1=n1, n2=n2, m0=m0, m1=m1)
    contract_3d_s2_fwd_t(
        t1, a2_t, out, n2=n2, m0=m0, m1=m1, m2=m2,
        take_real=take_real, accumulate=accumulate,
    )
@kernel
def contract_3d_fwd_program(
    x, a0, a1, a2, out, *, n0: _CI = 4, n1: _CI = 4, n2: _CI = 4,
    m0: _CI = 4, m1: _CI = 4, m2: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Three-stage forward (axis ``0 -> 1 -> 2``) 3D contraction program."""
    t0 = Arr.zeros((x.dom.size, m0, n1, n2), dtype=T_work)
    t1 = Arr.zeros((x.dom.size, m0, m1, n2), dtype=T_work)
    contract_3d_s0_fwd(x, a0, t0, n0=n0, n1=n1, n2=n2, m0=m0)
    contract_3d_s1_fwd(t0, a1, t1, n1=n1, n2=n2, m0=m0, m1=m1)
    contract_3d_s2_fwd(
        t1, a2, out, n2=n2, m0=m0, m1=m1, m2=m2,
        take_real=take_real, accumulate=accumulate,
    )
@kernel
def contract_3d_s0_rev(
    x: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[n2], T_x],
    a2: Arr[Fin[m2], Fin[n2], T_mat],
    t0: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[m2], T_work],
    *, n0: _CI = 4, n1: _CI = 4, n2: _CI = 4, m2: _CI = 4,
):
    """Stage 0 of reverse 3D fused contraction (axis 2: ``n2 -> m2``)."""
    for b, j0, j1, i2 in t0.dom:
        t0[b, j0, j1, i2] = reduce_sum(
            x[b, j0, j1, j2] * a2[i2, j2] for j2 in a2.dom[0]
        )
@kernel
def contract_3d_s1_rev(
    t0: Arr[Fin[nb], Fin[n0], Fin[n1], Fin[m2], T_work],
    a1: Arr[Fin[m1], Fin[n1], T_mat],
    t1: Arr[Fin[nb], Fin[n0], Fin[m1], Fin[m2], T_work],
    *, n0: _CI = 4, n1: _CI = 4, m1: _CI = 4, m2: _CI = 4,
):
    """Stage 1 of reverse 3D fused contraction (axis 1: ``n1 -> m1``)."""
    for b, j0, i1, i2 in t1.dom:
        t1[b, j0, i1, i2] = reduce_sum(
            t0[b, j0, j1, i2] * a1[i1, j1] for j1 in a1.dom[0]
        )
@kernel
def contract_3d_s2_rev(
    t1: Arr[Fin[nb], Fin[n0], Fin[m1], Fin[m2], T_work],
    a0: Arr[Fin[m0], Fin[n0], T_mat],
    out: Arr[Fin[nb], Fin[m0], Fin[m1], Fin[m2], T_out],
    *, n0: _CI = 4, m0: _CI = 4, m1: _CI = 4, m2: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Stage 2 of reverse 3D fused contraction (axis 0: ``n0 -> m0``)."""
    for b, i0, i1, i2 in out.dom:
        val = reduce_sum(t1[b, j0, i1, i2] * a0[i0, j0] for j0 in a0.dom[0])
        _store(out, (b, i0, i1, i2), val, accumulate, take_real)
@kernel
def contract_3d_rev_program(
    x, a0, a1, a2, out, *, n0: _CI = 4, n1: _CI = 4, n2: _CI = 4,
    m0: _CI = 4, m1: _CI = 4, m2: _CI = 4,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Three-stage reverse (axis ``2 -> 1 -> 0``) 3D contraction program."""
    t0 = Arr.zeros((x.dom.size, n0, n1, m2), dtype=T_work)
    t1 = Arr.zeros((x.dom.size, n0, m1, m2), dtype=T_work)
    contract_3d_s0_rev(x, a2, t0, n0=n0, n1=n1, n2=n2, m2=m2)
    contract_3d_s1_rev(t0, a1, t1, n0=n0, n1=n1, m1=m1, m2=m2)
    contract_3d_s2_rev(
        t1, a0, out, n0=n0, m0=m0, m1=m1, m2=m2,
        take_real=take_real, accumulate=accumulate,
    )

def _box_t0_plane(x, a1, a2_t, t0, b, j0, bi=None):
    """Pure tracing helper contracting axis 2 into ``t0`` for one plane."""
    for j1_a in a1.dom[0]:
        for i2_a in a2_t.dom[0]:
            t0[(j1_a, i2_a) if bi is None else (bi, j1_a, i2_a)] = reduce_sum(
                x[b, 0 if bi is None else bi, j0, j1_a, j2] * a2_t[j2, i2_a]
                for j2 in a2_t.dom
            )
def _box_v_plane(a1, a2_t, t0, v_buf, bi=None):
    """Pure tracing helper contracting axis 1 from ``t0`` into ``v_buf``."""
    for i1_v in a1.dom:
        for i2_v in a2_t.dom[0]:
            v_buf[(i1_v, i2_v) if bi is None else (bi, i1_v, i2_v)] = reduce_sum(
                t0[(j1_b, i2_v) if bi is None else (bi, j1_b, i2_v)] * a1[i1_v, j1_b]
                for j1_b in a1.dom[i1_v]
            )
def _box_1wg_slab(
    x, a0, a1, a2_t, out, b, n1, m0, m1, m2, tm0, take_r, accum, c0=None
):
    """Pure tracing helper for 1-WG-per-box plane streaming (tiled or untiled)."""
    acc = scratch((m1, m2, m0 if c0 is None else tm0), dtype=T_out)
    for i1_z, i2_z, i0_z in acc.dom:
        acc[i1_z, i2_z, i0_z] = 0.0
    for j0 in a0.dom[0]:
        t0 = scratch((n1, m2 + 1), dtype=T_mat)
        v_buf = scratch((m1, m2 + 1), dtype=T_mat)
        _box_t0_plane(x, a1, a2_t, t0, b, j0)
        _box_v_plane(a1, a2_t, t0, v_buf)
        for i1_c, i2_c, i0_c in acc.dom:
            if c0 is None:
                v = _maybe_real(a0[i0_c, j0] * v_buf[i1_c, i2_c], take_r)
                acc[i1_c, i2_c, i0_c] += v
            elif c0 * tm0 + i0_c < m0:
                v = _maybe_real(a0[c0 * tm0 + i0_c, j0] * v_buf[i1_c, i2_c], take_r)
                acc[i1_c, i2_c, i0_c] += v
    for i1_w, i2_w, i0_w in acc.dom:
        if c0 is None:
            _store(out, (b, 0, i0_w, i1_w, i2_w), acc[i1_w, i2_w, i0_w], accum)
        elif c0 * tm0 + i0_w < m0:
            _store(
                out, (b, 0, c0 * tm0 + i0_w, i1_w, i2_w),
                acc[i1_w, i2_w, i0_w], accum,
            )
@kernel
def contract_3d_box_fused(
    x: Arr[Fin[nb], Fin[boxes_per_wg], Fin[n0], Fin[n1], Fin[n2], T_x],
    a0: Arr[Fin[m0], Fin[n0], T_mat], a1: Arr[Fin[m1], Fin[n1], T_mat],
    a2_t: Arr[Fin[n2], Fin[m2], T_mat],
    out: Arr[Fin[nb], Fin[boxes_per_wg], Fin[m0], Fin[m1], Fin[m2], T_out],
    *, boxes_per_wg: _CI = 1, n0: _CI = 9, n1: _CI = 9, n2: _CI = 9,
    m0: _CI = 13, m1: _CI = 13, m2: _CI = 7, tile_m0: _CI = 13,
    take_real: _CB = False, accumulate: _CB = False,
):
    """Plane-streaming fused 3D GPU contraction with coalesced ``a2_t``."""
    if boxes_per_wg > 1:
        for b in x.dom:
            acc = scratch((boxes_per_wg, m1, m2, m0), dtype=T_out)
            for bi_z, i1_z, i2_z, i0_z in acc.dom:
                acc[bi_z, i1_z, i2_z, i0_z] = 0.0
            for j0 in a0.dom[0]:
                t0 = scratch((boxes_per_wg, n1, m2 + 1), T_mat)
                v_buf = scratch((boxes_per_wg, m1, m2 + 1), T_mat)
                for bi_a in x.dom[b]:
                    _box_t0_plane(x, a1, a2_t, t0, b, j0, bi=bi_a)
                for bi_v in x.dom[b]:
                    _box_v_plane(a1, a2_t, t0, v_buf, bi=bi_v)
                for bi_c, i1_c, i2_c, i0_c in acc.dom:
                    p = a0[i0_c, j0] * v_buf[bi_c, i1_c, i2_c]
                    acc[bi_c, i1_c, i2_c, i0_c] += _maybe_real(p, take_real)
            for bi_w, i1_w, i2_w, i0_w in acc.dom:
                val = acc[bi_w, i1_w, i2_w, i0_w]
                _store(out, (b, bi_w, i0_w, i1_w, i2_w), val, accumulate)
    else:
        for b in x.dom:
            args = (x, a0, a1, a2_t, out, b, n1, m0, m1, m2, tile_m0, take_real)
            if tile_m0 >= m0:
                _box_1wg_slab(*args, accumulate)
            else:
                n_c0_c = (m0 + tile_m0 - 1) // tile_m0
                for c0 in a0.dom:
                    if c0 < n_c0_c:
                        _box_1wg_slab(*args, accumulate, c0=c0)

@kernel
def gather_boxes_kernel(
    stride: Nat, src: Arr[Fin[n_src], Fin[stride], T_any],
    indices: Arr[Fin[n_sel], Fin[n_src]], out: Arr[Fin[n_sel], Fin[stride], T_any],
):
    """Gather selected box slices ``out[i, s] = src[indices[i], s]``."""
    for i, s in out.dom:
        out[i, s] = src[indices[i], s]
@kernel
def scatter_boxes_kernel(
    stride: Nat, src: Arr[Fin[n_sel], Fin[stride], T_any],
    indices: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
    out: Arr[Fin[n_dst], Fin[stride], T_any], *, accumulate: _CB = True,
):
    """Scatter (or add) box slices ``out[indices[i], s] (+)= src[i, s]``."""
    for i, s in src.dom:
        _store(out, (indices[i], s), src[i, s], accumulate)
@kernel
def gather_leaf_particles_kernel(
    n_ch: Nat, n_pts: Nat, n_q: Nat, values: Arr[Fin[n_ch], Fin[n_pts], T_x],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],
):
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf, c, m in out.dom:
        out[leaf, c, m] = values[c, gather_idx[leaf, m]]
@kernel
def gather_leaf_particles_weighted_kernel(
    n_ch: Nat, n_pts: Nat, n_q: Nat, values: Arr[Fin[n_ch], Fin[n_pts], T_x],
    weights: Arr[Fin[n_pts], T_w],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],
):
    """Gather weighted leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf, c, m in out.dom:
        idx = gather_idx[leaf, m]
        out[leaf, c, m] = values[c, idx] * weights[idx]
@kernel
def scatter_add_leaf_particles_kernel(
    n_ch: Nat, n_pts: Nat, n_q: Nat,
    box_values: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_x],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Distinct[Fin[n_pts]]],
    out: Arr[Fin[n_ch], Fin[n_pts], T_out], *, accumulate: _CB = True,
):
    """Scatter/add leaf values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``."""
    for leaf, c, m in box_values.dom:
        _store(out, (c, gather_idx[leaf, m]), box_values[leaf, c, m], accumulate)
@kernel
def copy_2d_contiguous_kernel(
    ncols: Nat, src: Arr[Fin[nrows], Fin[ncols], T_any],
    out: Arr[Fin[nrows], Fin[ncols], T_any],
):
    """Copy a 2D (possibly Fortran-contiguous) array to C-contiguous storage."""
    for i, j in out.dom:
        out[i, j] = src[i, j]
@kernel
def invert_permutation_kernel(
    mapped_ids: Arr[Fin[n], Distinct[Fin[n]]], inv_ids: Arr[Fin[n], T_int]
):
    """Invert a permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    for i in mapped_ids.dom:
        inv_ids[mapped_ids[i]] = i
@kernel
def modulo_int_kernel(
    ids: Arr[Fin[n], T_int], divisor: T_int, out: Arr[Fin[n], T_int]
):
    """Compute elementwise remainder ``out[i] = ids[i] % divisor``."""
    for i in out.dom:
        out[i] = ids[i] % divisor
@kernel
def expand_csr_row_ids_kernel(
    row_ids: Arr[Fin[n_rows], T_int], out: Arr[Fin[n_rows], entries, T_int]
):
    """Expand CSR offsets into per-entry row indices ``out[r, j] = row_ids[r]``."""
    for r in out.dom:
        for j in out.dom[r]:
            out[r, j] = row_ids[r]
@kernel
def permute_leaf_local_kernel(
    n_q: Nat, src: Arr[Fin[n_leaves], Fin[n_q], T_any],
    local_perm: Arr[Fin[n_q], Fin[n_q]], out: Arr[Fin[n_leaves], Fin[n_q], T_any],
):
    """Apply an identical local permutation ``local_perm`` within every leaf box."""
    for leaf, q in out.dom:
        out[leaf, q] = src[leaf, local_perm[q]]
@kernel
def permute_leaf_factored_kernel(
    n_q: Nat, src: Arr[Fin[n_leaves], Fin[n_q], T_any],
    leaf_map: Arr[Fin[n_leaves], Fin[n_leaves]],
    local_perm: Arr[Fin[n_q], Fin[n_q]], out: Arr[Fin[n_leaves], Fin[n_q], T_any],
):
    """Apply factored permutation ``src[leaf_map[leaf], local_perm[q]]``."""
    for leaf, q in out.dom:
        out[leaf, q] = src[leaf_map[leaf], local_perm[q]]
@kernel
def count_out_of_range_kernel(
    vals: Arr[Fin[n_blocks], blk, T_int], lo: np.int64, hi: np.int64,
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
    expected: np.int64, out: Arr[Fin[n_blocks], np.int64],
):
    """Count per-block entries where ``values[indices[b, j]] != expected``."""
    for b in out.dom:
        out[b] = reduce_sum(
            where(values[indices[b, j]] != expected, 1, 0) for j in indices.dom[b]
        )
@kernel
def count_nonfinite_kernel(
    vals: Arr[Fin[n_blocks], blk, T_x], out: Arr[Fin[n_blocks], np.int64],
    *, is_complex: _CB = False,
):
    """Count per-block non-finite floating or complex entries on device."""
    for b in out.dom:
        if is_complex:
            out[b] = reduce_sum(
                where(isfinite(real(vals[b, j])) & isfinite(imag(vals[b, j])), 0, 1)
                for j in vals.dom[b]
            )
        else:
            out[b] = reduce_sum(
                where(isfinite(vals[b, j]), 0, 1) for j in vals.dom[b]
            )

@kernel
def per_box_absmax_tiled_kernel(
    x: Arr[Fin[nb], Fin[n_q], np.float32], scales: Arr[Fin[nb], np.float32],
    *, tile_w: _CI = 16, n_sub: _CI = 4,
):
    """Compute per-box ``float32`` absmax scales via a coalesced ``__local`` tile."""
    tile_b = tile_w * n_sub
    n_bt, n_full = (nb + tile_b - 1) // tile_b, n_q // tile_w
    tile_max = scratch((n_bt, n_sub, tile_w, tile_w), np.float32)
    for bt in tile_max.dom:
        for sub, bi, lane in tile_max.dom[bt]:
            b_idx = bt * tile_b + sub * tile_w + bi
            if b_idx < nb:
                if n_full > 0:
                    fm = reduce_max(
                        l_abs(x[b_idx, k * tile_w + lane]) for k in Fin[n_full]
                    )
                    if n_full * tile_w + lane < n_q:
                        tm = l_abs(x[b_idx, n_full * tile_w + lane])
                        tile_max[bt, sub, bi, lane] = where(tm > fm, tm, fm)
                    else:
                        tile_max[bt, sub, bi, lane] = fm
                else:
                    tile_max[bt, sub, bi, lane] = (
                        l_abs(x[b_idx, lane]) if lane < n_q else np.float32(0.0)
                    )
        for sub_o, bo in tile_max.dom[bt]:
            b_out = bt * tile_b + sub_o * tile_w + bo
            if b_out < nb:
                scales[b_out] = reduce_max(
                    tile_max[bt, sub_o, bo, t] for t in tile_max.dom[bt, sub_o, bo]
                )
@kernel
def per_box_quantize_fp16_kernel(
    n_q: Nat, x: Arr[Fin[nb], Fin[n_q], np.float32],
    scales: Arr[Fin[nb], np.float32], out_bits: Arr[Fin[nb], Fin[n_q], np.uint16],
):
    """Encode per-box rescaled ``float32`` values into binary16 ``uint16`` bits."""
    f32, f0, f1 = np.float32, np.float32(0.0), np.float32(1.0)
    for b in out_bits.dom:
        s = scales[b]
        inv_s = let(where(s > f0, f1 / s, f0))
        for j in out_bits.dom[b]:
            v = let(x[b, j] * inv_s)
            av = l_abs(v)
            is_norm = av >= f32(6.103515625e-5)
            av_s = where(is_norm, av, f1)
            ef = floor(log2(av_s))
            ec = where(ef < f32(-14.0), f32(-14.0), where(ef > f0, f0, ef))
            mf = floor((av_s * exp2(f0 - ec) - f1) * f32(1024.0) + f32(0.5))
            norm = (ec + f32(15.0)) * f32(1024.0) + mf
            sub = floor(av * f32(16777216.0) + f32(0.5))
            out_bits[b, j] = rint(
                where(v < f0, f32(32768.0), f0) + where(is_norm, norm, sub)
            )
@kernel
def per_box_unpack_fp16_kernel(
    n_q: Nat, in_bits: Arr[Fin[nb], Fin[n_q], np.uint16],
    scales: Arr[Fin[nb], np.float32], y: Arr[Fin[nb], Fin[n_q], np.float32],
    *, accumulate: _CB = False,
):
    """Decode IEEE-754 binary16 ``uint16`` bits with per-box ``float32`` scales."""
    for b in y.dom:
        s = scales[b]
        for j in y.dom[b]:
            _store(y, (b, j), _decode_fp16_bits(in_bits[b, j], s), accumulate)
@kernel
def gather_unpack_fp16_boxes_kernel(
    n_ch: Nat, n_q: Nat, in_bits: Arr[Fin[n_src], Fin[n_ch], Fin[n_q], np.uint16],
    scales: Arr[Fin[n_src], Fin[n_ch], np.float32],
    indices: Arr[Fin[n_sel], Fin[n_src]],
    y: Arr[Fin[n_sel], Fin[n_ch], Fin[n_q], np.float32],
    *, accumulate: _CB = False,
):
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``."""
    for i in y.dom:
        src_b = indices[i]
        for c in y.dom[i]:
            s = scales[src_b, c]
            for j in y.dom[i, c]:
                val = _decode_fp16_bits(in_bits[src_b, c, j], s)
                _store(y, (i, c, j), val, accumulate)
