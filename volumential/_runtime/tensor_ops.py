# SPDX-License-Identifier: MIT
"""Generic device-resident tensor and particle primitives on ``loopty 0.11``.

Provides clean top-level polymorphic ``loopty.kernel`` and ``loopty.program``
definitions and device-resident OpenCL wrappers shared by wranglers and DMK:

- :func:`contract_axis` and fused ``__local``/private :func:`tensor_contract_nd`,
- :func:`gather_boxes` and :func:`scatter_boxes`,
- :func:`gather_leaf_particles` and :func:`scatter_add_leaf_particles`,
- :func:`copy_2d_contiguous`, :func:`invert_permutation`,
  :func:`count_out_of_range`, :func:`count_indexed_mismatch`,
  :func:`modulo_int`, :func:`expand_csr_row_ids`, and :func:`permute_leaf_dofs`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from loopty import (
    Arr,
    Const,
    Dim,
    Distinct,
    DType,
    Fin,
    Int,
    Ragged,
    Real,
    Rows,
    Schedule,
    Scratch,
    dims,
    kernel,
    let,
    program,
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

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.schedule import (
    next_pow2_at_least,
    parallel_1d,
    parallel_2d,
)


T_any = DType("T_any", default=Real)
T_int = DType("T_int", default=Int, kind="integer")
T_x = DType("T_x", default=Real, kind="inexact")
T_mat = DType("T_mat", default=Real, kind="inexact")
T_work = DType("T_work", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")
T_w = DType("T_w", default=Real, kind="inexact")

# Typed symbolic dimensions and ragged families (no lint suppressions needed).
n = Dim("n")
nb, boxes_per_wg, outer, n_in, n_out, inner = dims(
    "nb boxes_per_wg outer n_in n_out inner"
)
n0, n1, n2, m0, m1, m2 = dims("n0 n1 n2 m0 m1 m2")
n_src, n_dst, n_sel, stride = dims("n_src n_dst n_sel stride")
n_ch, n_pts, n_leaves, n_q = dims("n_ch n_pts n_leaves n_q")
nrows, ncols, n_blocks, n_values, n_rows = dims(
    "nrows ncols n_blocks n_values n_rows"
)
blk = Ragged("blk")
entries = Ragged("entries")

#: Portable cap (bytes) on fused ``__local`` / private scratchpads.
_DEFAULT_LOCAL_MEM_CAP = 32 * 1024

#: Portable cap on fused GPU work-group size for high occupancy across GPUs.
_DEFAULT_GPU_MAX_WG = 256

#: Portable cap on 1-WG-per-box fused 3D GPU work-group size (discrete GPUs).
_DEFAULT_3D_BOX_MAX_WG = 512

#: Portable cap (bytes) on per-thread private 1D staging buffer in fused 3D GPU kernels.
_DEFAULT_PRIVATE_SLICE_CAP = 512


def _is_complex_dtype(dtype: np.dtype) -> bool:
    """Return ``True`` if *dtype* is a complex floating-point dtype."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))


def _prev_pow2(val: int) -> int:
    """Return the largest power of two ``<= val`` (at least 1)."""
    if val <= 1:
        return 1
    return 1 << (val.bit_length() - 1)


def _device_wg_limits(cl_device: Any) -> tuple[int, int, int]:
    """Return portable ``(max_wg, max_l0, max_l1)`` clamped to *cl_device* limits."""
    if cl_device is None:
        return (_DEFAULT_GPU_MAX_WG, _DEFAULT_GPU_MAX_WG, _DEFAULT_GPU_MAX_WG)
    raw_wg = getattr(cl_device, "max_work_group_size", None)
    dev_max_wg = (
        int(raw_wg)
        if isinstance(raw_wg, int) and not isinstance(raw_wg, bool) and raw_wg >= 1
        else _DEFAULT_GPU_MAX_WG
    )
    max_wg = min(_DEFAULT_GPU_MAX_WG, dev_max_wg)
    max_l0 = max_wg
    max_l1 = max_wg
    raw_items = getattr(cl_device, "max_work_item_sizes", None)
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, str | bytes):
        if len(raw_items) >= 1 and isinstance(raw_items[0], int) and raw_items[0] >= 1:
            max_l0 = min(max_wg, int(raw_items[0]))
        if len(raw_items) >= 2 and isinstance(raw_items[1], int) and raw_items[1] >= 1:
            max_l1 = min(max_wg, int(raw_items[1]))
        elif len(raw_items) == 1:
            max_l1 = 1
    return (max_wg, max_l0, max_l1)


def _device_3d_box_wg_limits(cl_device: Any) -> tuple[int, int, int, int]:
    """Return ``(max_wg, max_l0, max_l1, max_l2)`` for 1-WG-per-box 3D GPU kernels."""
    if cl_device is None:
        return (
            _DEFAULT_3D_BOX_MAX_WG,
            _DEFAULT_3D_BOX_MAX_WG,
            _DEFAULT_3D_BOX_MAX_WG,
            64,
        )
    raw_wg = getattr(cl_device, "max_work_group_size", None)
    dev_max_wg = (
        int(raw_wg)
        if isinstance(raw_wg, int) and not isinstance(raw_wg, bool) and raw_wg >= 1
        else _DEFAULT_3D_BOX_MAX_WG
    )
    max_wg = min(_DEFAULT_3D_BOX_MAX_WG, dev_max_wg)
    max_l0 = max_wg
    max_l1 = max_wg
    max_l2 = min(max_wg, 64)
    raw_items = getattr(cl_device, "max_work_item_sizes", None)
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, str | bytes):
        if len(raw_items) >= 1 and isinstance(raw_items[0], int) and raw_items[0] >= 1:
            max_l0 = min(max_wg, int(raw_items[0]))
        if len(raw_items) >= 2 and isinstance(raw_items[1], int) and raw_items[1] >= 1:
            max_l1 = min(max_wg, int(raw_items[1]))
        elif len(raw_items) == 1:
            max_l1 = 1
        if len(raw_items) >= 3 and isinstance(raw_items[2], int) and raw_items[2] >= 1:
            max_l2 = min(max_wg, int(raw_items[2]))
        else:
            max_l2 = 1
    return (max_wg, max_l0, max_l1, max_l2)


def _local_mem_budget_bytes(
    cl_device: Any, explicit_budget: int | None = None
) -> int:
    """Return portable ``__local`` scratchpad byte cap ``<= min(32 KiB, local_mem_size // 2)``."""
    if explicit_budget is not None:
        return max(0, int(explicit_budget))
    if cl_device is not None:
        raw = getattr(cl_device, "local_mem_size", None)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return min(_DEFAULT_LOCAL_MEM_CAP, raw // 2)
    return _DEFAULT_LOCAL_MEM_CAP


def _choose_contract_order(
    in_axes: Sequence[int], out_axes: Sequence[int]
) -> str:
    """Choose ``'fwd'`` or ``'rev'`` contraction axis order minimizing FLOPs and scratchpad.

    For 2D ``(n0, n1) -> (m0, m1)``, compares forward ``0 -> 1`` against reverse
    ``1 -> 0``.  For 3D ``(n0, n1, n2) -> (m0, m1, m2)``, compares forward
    ``0 -> 1 -> 2`` against reverse ``2 -> 1 -> 0`` (contracting the Hermitian
    half-spectrum axis first in ``s4_p2pw`` reduces both FLOPs and ``__local``
    scratchpad footprint dramatically).
    """
    ndim = len(in_axes)
    if ndim == 2:
        i0, i1 = int(in_axes[0]), int(in_axes[1])
        o0, o1 = int(out_axes[0]), int(out_axes[1])
        fwd_cost = (o0 * i1, o0 * i0 * i1 + o0 * o1 * i1)
        rev_cost = (i0 * o1, i0 * i1 * o1 + o0 * i0 * o1)
        return "rev" if rev_cost < fwd_cost else "fwd"
    if ndim == 3:
        i0, i1, i2 = int(in_axes[0]), int(in_axes[1]), int(in_axes[2])
        o0, o1, o2 = int(out_axes[0]), int(out_axes[1]), int(out_axes[2])
        fwd_flops = o0 * i0 * i1 * i2 + o0 * o1 * i1 * i2 + o0 * o1 * o2 * i2
        rev_flops = i0 * i1 * o2 * i2 + i0 * o1 * o2 * i1 + o0 * o1 * o2 * i0
        if rev_flops < fwd_flops:
            return "rev"
        if fwd_flops < rev_flops:
            return "fwd"
        # Tie-break: reverse 2->1->0 uses only t0 in __local (t1 in private) with
        # 1 barrier and coalesced writes on axis 2 when t0_rev <= t0_fwd.
        return "rev" if (i0 * i1 * o2) <= (o0 * i1 * i2) else "fwd"
    return "fwd"


def _choose_multistage_contract_order(
    in_axes: Sequence[int], out_axes: Sequence[int]
) -> str:
    """Choose ``'fwd'`` or ``'rev'`` axis order for multi-stage :func:`contract_axis`.

    Minimizes total FLOPs first; on FLOP ties (e.g. isotropic 3D contractions
    such as DMK ``s6_eval`` ``(p, p, p) -> (q, q, q)``), schedules the last-axis
    (``inner_size == 1``) sweep on the smaller outer-slice count so shrinking
    contractions run ``0 -> 1 -> 2`` (``q^2`` last-axis rows instead of ``p^2``).
    """
    ndim = len(in_axes)
    if ndim == 2:
        i0, i1 = int(in_axes[0]), int(in_axes[1])
        o0, o1 = int(out_axes[0]), int(out_axes[1])
        fwd_flops = o0 * i0 * i1 + o0 * o1 * i1
        rev_flops = i0 * i1 * o1 + o0 * i0 * o1
        if rev_flops < fwd_flops:
            return "rev"
        if fwd_flops < rev_flops:
            return "fwd"
        return "fwd" if o0 <= i0 else "rev"
    if ndim == 3:
        i0, i1, i2 = int(in_axes[0]), int(in_axes[1]), int(in_axes[2])
        o0, o1, o2 = int(out_axes[0]), int(out_axes[1]), int(out_axes[2])
        fwd_flops = o0 * i0 * i1 * i2 + o0 * o1 * i1 * i2 + o0 * o1 * o2 * i2
        rev_flops = i0 * i1 * o2 * i2 + i0 * o1 * o2 * i1 + o0 * o1 * o2 * i0
        if rev_flops < fwd_flops:
            return "rev"
        if fwd_flops < rev_flops:
            return "fwd"
        return "fwd" if (o0 * o1) <= (i0 * i1) else "rev"
    return "fwd"


# {{{ Top-level loopty 0.9/0.10 @kernel and @program definitions


@kernel
def pack_int_to_inexact_kernel(
    src: Arr[Fin[n], T_int],
    out: Arr[Fin[n], T_out],
):
    """Pack and cast a possibly strided 1D integer array to a contiguous inexact array."""
    for i in out.dom:
        out[i] = src[i]


@kernel
def contract_axis_kernel(
    x: Arr[Fin[outer], Fin[n_in], Fin[inner], T_x],
    mat: Arr[Fin[n_out], Fin[n_in], T_mat],
    out: Arr[Fin[outer], Fin[n_out], Fin[inner], T_out],
    *,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Apply batched 1D tensor contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    for b in out.dom:
        for o in out.dom[b]:
            for r in out.dom[b, o]:
                if take_real:
                    if accumulate:
                        out[b, o, r] += real(
                            reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
                        )
                    else:
                        out[b, o, r] = real(
                            reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
                        )
                elif accumulate:
                    out[b, o, r] += reduce_sum(
                        mat[o, p] * x[b, p, r] for p in mat.dom[o]
                    )
                else:
                    out[b, o, r] = reduce_sum(
                        mat[o, p] * x[b, p, r] for p in mat.dom[o]
                    )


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
    x: Arr[Fin[outer], Fin[n_in], T_x],
    mat_t: Arr[Fin[n_in], Fin[n_out], T_mat],
    x_loc: Scratch[Fin[outer], Fin[n_in], T_x],
    out: Arr[Fin[outer], Fin[n_out], T_out],
    *,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Cooperative ``__local``-staged coalesced GPU contraction for ``inner_size == 1``."""
    for b in out.dom:
        for ps in x.dom[b]:
            x_loc[b, ps] = x[b, ps]
        for o in out.dom[b]:
            if take_real:
                if accumulate:
                    out[b, o] += real(
                        reduce_sum(mat_t[p, o] * x_loc[b, p] for p in mat_t.dom)
                    )
                else:
                    out[b, o] = real(
                        reduce_sum(mat_t[p, o] * x_loc[b, p] for p in mat_t.dom)
                    )
            elif accumulate:
                out[b, o] += reduce_sum(
                    mat_t[p, o] * x_loc[b, p] for p in mat_t.dom
                )
            else:
                out[b, o] = reduce_sum(
                    mat_t[p, o] * x_loc[b, p] for p in mat_t.dom
                )


# --- Fused 2D separable tensor contraction stages (forward 0->1 & reverse 1->0) ---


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
        val = reduce_sum(t0[b, i0, j1] * a1[i1, j1] for j1 in a1.dom[0])
        if take_real:
            if accumulate:
                out[b, i0, i1] += real(val)
            else:
                out[b, i0, i1] = real(val)
        elif accumulate:
            out[b, i0, i1] += val
        else:
            out[b, i0, i1] = val


@program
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
    """Two-stage forward (axis ``0 -> 1``) 2D separable tensor contraction program."""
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
        val = reduce_sum(t0[b, j0, i1] * a0[i0, j0] for j0 in a0.dom[0])
        if take_real:
            if accumulate:
                out[b, i0, i1] += real(val)
            else:
                out[b, i0, i1] = real(val)
        elif accumulate:
            out[b, i0, i1] += val
        else:
            out[b, i0, i1] = val


@program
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
    """Two-stage reverse (axis ``1 -> 0``) 2D separable tensor contraction program."""
    t0 = Arr.zeros((x.dom.size, n0, m1), dtype=T_work)
    contract_2d_s0_rev(x, a1, t0, n0=n0, n1=n1, m1=m1)
    contract_2d_s1_rev(
        t0, a0, out, n0=n0, m0=m0, m1=m1, take_real=take_real, accumulate=accumulate
    )


# --- Fused 3D separable tensor contraction stages (forward 0->1->2 & reverse 2->1->0) ---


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
        val = reduce_sum(t1[b, i0, i1, j2] * a2[i2, j2] for j2 in a2.dom[0])
        if take_real:
            if accumulate:
                out[b, i0, i1, i2] += real(val)
            else:
                out[b, i0, i1, i2] = real(val)
        elif accumulate:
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
    """Stage 2 of slab-fused forward 3D contraction using transposed ``a2_t (n2, m2)``."""
    for b, i0, i1, i2 in out.dom:
        val = reduce_sum(t1[b, i0, i1, j2] * a2_t[j2, i2] for j2 in a2_t.dom)
        if take_real:
            if accumulate:
                out[b, i0, i1, i2] += real(val)
            else:
                out[b, i0, i1, i2] = real(val)
        elif accumulate:
            out[b, i0, i1, i2] += val
        else:
            out[b, i0, i1, i2] = val


@program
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
    """Three-stage ``(b, i0)``-slab fused forward 3D contraction with coalesced ``a2_t``."""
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
    """Plane-streaming fused 3D GPU contraction with coalesced ``a2_t`` and optional multi-box packing.

    Streams input planes ``x[b, bi, j0, :, :]`` once per box into a bank-conflict-free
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
                                if take_real:
                                    acc[bi_c, i1_c, i2_c, i0_c] += real(
                                        a0[i0_c, j0] * v_buf[bi_c, i1_c, i2_c]
                                    )
                                else:
                                    acc[bi_c, i1_c, i2_c, i0_c] += (
                                        a0[i0_c, j0] * v_buf[bi_c, i1_c, i2_c]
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
                                if take_real:
                                    acc[i1_c, i2_c, i0_c] += real(
                                        a0[i0_c, j0] * v_buf[i1_c, i2_c]
                                    )
                                else:
                                    acc[i1_c, i2_c, i0_c] += (
                                        a0[i0_c, j0] * v_buf[i1_c, i2_c]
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
                                            if take_real:
                                                acc[i1_c, i2_c, i0_c] += real(
                                                    a0[i0_g, j0] * v_buf[i1_c, i2_c]
                                                )
                                            else:
                                                acc[i1_c, i2_c, i0_c] += (
                                                    a0[i0_g, j0] * v_buf[i1_c, i2_c]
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


@program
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
    """Three-stage forward (axis ``0 -> 1 -> 2``) 3D separable contraction program."""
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
        val = reduce_sum(t1[b, j0, i1, i2] * a0[i0, j0] for j0 in a0.dom[0])
        if take_real:
            if accumulate:
                out[b, i0, i1, i2] += real(val)
            else:
                out[b, i0, i1, i2] = real(val)
        elif accumulate:
            out[b, i0, i1, i2] += val
        else:
            out[b, i0, i1, i2] = val


@program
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
    """Three-stage reverse (axis ``2 -> 1 -> 0``) 3D separable contraction program."""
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


@kernel
def gather_boxes_kernel(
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
    values: Arr[Fin[n_ch], Fin[n_pts], T_x],
    weights: Arr[Fin[n_pts], T_w],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
    out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_out],
):
    """Gather quadrature-weighted leaf particle values into ``(n_leaves, n_ch, n_q)``."""
    for leaf in out.dom:
        for c in out.dom[leaf]:
            for m in out.dom[leaf, c]:
                out[leaf, c, m] = (
                    values[c, gather_idx[leaf, m]] * weights[gather_idx[leaf, m]]
                )


@kernel
def scatter_add_leaf_particles_kernel(
    box_values: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], T_x],
    gather_idx: Arr[Fin[n_leaves], Fin[n_q], Distinct[Fin[n_pts]]],
    out: Arr[Fin[n_ch], Fin[n_pts], T_out],
    *,
    accumulate: Const[bool] = True,
):
    """Scatter (or add) leaf box values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``."""
    for leaf in box_values.dom:
        for c in box_values.dom[leaf]:
            for m in box_values.dom[leaf, c]:
                if accumulate:
                    out[c, gather_idx[leaf, m]] += box_values[leaf, c, m]
                else:
                    out[c, gather_idx[leaf, m]] = box_values[leaf, c, m]


@kernel
def copy_2d_contiguous_kernel(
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
            where((vals[b, j] < lo) | (vals[b, j] >= hi), 1, 0)
            for j in vals.dom[b]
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
            where(values[indices[b, j]] != expected, 1, 0)
            for j in indices.dom[b]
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
    """Expand CSR row offsets into flat per-entry row indices ``out[r, j] = row_ids[r]``."""
    for r in out.dom:
        for j in out.dom[r]:
            out[r, j] = row_ids[r]


@kernel
def permute_leaf_local_kernel(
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
    src: Arr[Fin[n_leaves], Fin[n_q], T_any],
    leaf_map: Arr[Fin[n_leaves], Fin[n_leaves]],
    local_perm: Arr[Fin[n_q], Fin[n_q]],
    out: Arr[Fin[n_leaves], Fin[n_q], T_any],
):
    """Apply a factored leaf-and-local permutation ``src[leaf_map[leaf], local_perm[q]]``."""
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
    tile_max: Scratch[
        Fin[n_bt], Fin[n_sub], Fin[tile_w], Fin[tile_w], np.float32
    ] = scratch((n_bt, n_sub, tile_w, tile_w), np.float32)
    for bt in tile_max.dom:
        for sub in tile_max.dom[bt]:
            for bi in tile_max.dom[bt, sub]:
                for lane in tile_max.dom[bt, sub, bi]:
                    b_idx = bt * tile_b + sub * tile_w + bi
                    if b_idx < nb and lane < n_q:
                        n_k = (n_q - 1 - lane) // tile_w + 1
                        tile_max[bt, sub, bi, lane] = reduce_max(
                            l_abs(x[b_idx, k * tile_w + lane]) for k in Fin[n_k]
                        )
        for sub_o in tile_max.dom[bt]:
            for bo in tile_max.dom[bt, sub_o]:
                b_out = bt * tile_b + sub_o * tile_w + bo
                if b_out < nb:
                    if n_q >= tile_w:
                        scales[b_out] = reduce_max(
                            tile_max[bt, sub_o, bo, t]
                            for t in tile_max.dom[bt, sub_o, bo]
                        )
                    elif n_q > 0:
                        scales[b_out] = reduce_max(
                            tile_max[bt, sub_o, bo, t2] for t2 in Fin[n_q]
                        )
                    else:
                        scales[b_out] = np.float32(0.0)


@kernel
def per_box_quantize_fp16_kernel(
    x: Arr[Fin[nb], Fin[n_q], np.float32],
    scales: Arr[Fin[nb], np.float32],
    out_bits: Arr[Fin[nb], Fin[n_q], np.uint16],
):
    """Encode per-box rescaled ``float32`` values into IEEE-754 binary16 ``uint16`` bits."""
    for b in out_bits.dom:
        s = scales[b]
        inv_s = let(
            where(s > np.float32(0.0), np.float32(1.0) / s, np.float32(0.0))
        )
        for j in out_bits.dom[b]:
            v = let(x[b, j] * inv_s)
            av = let(l_abs(v))
            sign_f = where(
                v < np.float32(0.0), np.float32(32768.0), np.float32(0.0)
            )
            is_norm = av >= np.float32(6.103515625e-5)
            av_safe = where(is_norm, av, np.float32(1.0))
            e_f = let(floor(log2(av_safe)))
            e_c = let(
                where(
                    e_f < np.float32(-14.0),
                    np.float32(-14.0),
                    where(e_f > np.float32(0.0), np.float32(0.0), e_f),
                )
            )
            m_f = let(
                floor(
                    (av_safe * exp2(np.float32(0.0) - e_c) - np.float32(1.0))
                    * np.float32(1024.0)
                    + np.float32(0.5)
                )
            )
            norm_code = (e_c + np.float32(15.0)) * np.float32(1024.0) + m_f
            sub_code = floor(av * np.float32(16777216.0) + np.float32(0.5))
            code_f = where(is_norm, norm_code, sub_code)
            out_bits[b, j] = rint(sign_f + code_f)


@kernel
def per_box_unpack_fp16_kernel(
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
            sign = rshift(in_bits[b, j], np.uint16(15))
            exp_u = let(
                bit_and(rshift(in_bits[b, j], np.uint16(10)), np.uint16(31))
            )
            mant_u = bit_and(in_bits[b, j], np.uint16(1023))
            mag = where(
                exp_u > np.uint16(0),
                (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
                * exp2(exp_u - np.float32(15.0)),
                mant_u * np.float32(1.0 / 16777216.0),
            )
            signed_s = where(sign != np.uint16(0), np.float32(0.0) - s, s)
            if accumulate:
                y[b, j] += mag * signed_s
            else:
                y[b, j] = mag * signed_s


@kernel
def gather_unpack_fp16_boxes_kernel(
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
                bits = in_bits[src_b, c, j]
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
                if accumulate:
                    y[i, c, j] += mag * signed_s
                else:
                    y[i, c, j] = mag * signed_s


# }}}


# {{{ Checked OpenCL schedules (loopty 0.9 parallel_for + fuse_stages)


@lru_cache(maxsize=16)
def _pack_int_to_inexact_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``pack_int_to_inexact_kernel``."""
    return parallel_1d(
        pack_int_to_inexact_kernel,
        pack_int_to_inexact_kernel.i,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=64)
def contract_axis_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``contract_axis_kernel``."""
    k = contract_axis_kernel
    return parallel_2d(
        k,
        k.b,
        k.r,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.o,
        allow_auto=False,
    )


@lru_cache(maxsize=64)
def transpose_2d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``transpose_2d_kernel``."""
    k = transpose_2d_kernel
    return parallel_2d(
        k, k.j, k.i, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def contract_last_axis_gpu_schedule(
    n_in_cap: int, wg_col: int = 32, tile_b: int = 8
) -> Schedule:
    """Build a checked cooperative ``__local`` GPU schedule for ``inner_size == 1``."""
    cap = int(n_in_cap)
    wc = int(wg_col)
    tb = int(tile_b)
    if cap < 1 or wc < 1 or tb < 1:
        raise ValueError(
            f"n_in_cap, wg_col, and tile_b must be >= 1, got {n_in_cap!r}, {wg_col!r}, {tile_b!r}"
        )
    k = contract_last_axis_gpu_kernel
    return (
        Schedule(k, target="opencl")
        .assume(k.n_in <= cap)
        .split(k.b, tb)
        .contract(k.x_loc, lambda b, p: (b % tb, p), memory="local")
        .split(k.ps, wc)
        .split(k.o, wc)
        .on_groups(k.b.outer, axis=0)
        .on_items(k.ps.inner, k.o.inner, axis=0)
        .on_items(k.b.inner, axis=1)
    )


def _choose_last_axis_gpu_params(
    cl_device: Any,
    outer_size: int,
    n_in: int,
    n_out: int,
    x_itemsize: int,
) -> tuple[int, int, int] | None:
    """Choose ``(n_in_cap, wg_col, tile_b)`` for coalesced ``inner_size == 1`` GPU sweeps."""
    if outer_size < 64 or n_in < 2 or n_out < 2 or n_in > 128:
        return None
    max_wg, max_l0, max_l1 = _device_wg_limits(cl_device)
    budget = _local_mem_budget_bytes(cl_device)
    if max_wg < 8 or max_l0 < 8 or budget < 1:
        return None
    target_wc = 16 if max(n_in, n_out) <= 16 else 32
    wc = _prev_pow2(min(target_wc, max_wg, max_l0))
    if wc < 1:
        return None
    cap = next_pow2_at_least(n_in, wc)
    if cap > 128:
        return None
    target_tb = 16 if wc <= 16 else 8
    tb = _prev_pow2(min(target_tb, max_wg // wc, max_l1))
    if tb < 1:
        return None
    while tb > 1 and tb * cap * int(x_itemsize) > budget // 2:
        tb //= 2
    if tb * cap * int(x_itemsize) > budget:
        return None
    return cap, wc, tb


@lru_cache(maxsize=128)
def _fused_tensor_contract_schedule_cached(
    ndim: int,
    shape_in: tuple[int, ...],
    shape_out: tuple[int, ...],
    tx_name: str,
    tf_name: str,
    tw_name: str,
    tout_name: str,
    take_real: bool,
    accumulate: bool,
    transform_kind: str,
    order: str,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int],
) -> Schedule | None:
    """Build and cache a single-kernel fused ``__local``/private schedule if within budget.

    Returns ``None`` when intermediates exceed *local_mem_budget* so the caller
    falls back cleanly to multi-stage :func:`contract_axis` in optimal axis order.
    """
    tx_t = np.dtype(tx_name).type
    tf_t = np.dtype(tf_name).type
    tw_t = np.dtype(tw_name).type
    tout_t = np.dtype(tout_name).type
    work_itemsize = np.dtype(tw_name).itemsize
    max_wg, max_l0, max_l1 = wg_limits

    if ndim == 2:
        i0, i1 = shape_in
        o0, o1 = shape_out
        if order == "rev":
            t0_bytes = i0 * o1 * work_itemsize
            if t0_bytes > local_mem_budget:
                return None
            prog = contract_2d_rev_program.specialize(
                {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
                n0=i0,
                n1=i1,
                m0=o0,
                m1=o1,
                take_real=take_real,
                accumulate=accumulate,
            )
            s0, s1 = prog.contract_2d_s0_rev, prog.contract_2d_s1_rev
            if transform_kind == "cpu":
                return Schedule(prog, target="opencl").fuse_stages(
                    (s0.b, s1.b),
                    shared=(prog.t0,),
                    memory="private",
                    group_axis=0,
                )
            wg0 = o1
            wg1 = max(i0, o0)
            if wg0 <= min(max_wg, max_l0):
                sched = Schedule(prog, target="opencl").fuse_stages(
                    (s0.b, s1.b),
                    shared=(prog.t0,),
                    memory="local",
                    group_axis=0,
                    alias_shared=True,
                )
                if wg1 > 1 and wg0 * wg1 <= max_wg and wg1 <= max_l1:
                    sched = sched.on_items(s0.j0, s1.i0, axis=1)
                return sched
            ls = _prev_pow2(min(max_wg, max_l0, 64))
            return Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b),
                shared=(prog.t0,),
                memory="local",
                group_axis=0,
                local_size=ls,
                alias_shared=True,
            )

        t0_bytes = o0 * i1 * work_itemsize
        if t0_bytes > local_mem_budget:
            return None
        prog = contract_2d_fwd_program.specialize(
            {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
            n0=i0,
            n1=i1,
            m0=o0,
            m1=o1,
            take_real=take_real,
            accumulate=accumulate,
        )
        s0, s1 = prog.contract_2d_s0_fwd, prog.contract_2d_s1_fwd
        if transform_kind == "cpu":
            return Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b),
                shared=(prog.t0,),
                memory="private",
                group_axis=0,
            )
        wg0 = max(i1, o1)
        wg1 = o0
        if wg0 <= min(max_wg, max_l0):
            sched = Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b),
                shared=(prog.t0,),
                memory="local",
                group_axis=0,
                alias_shared=True,
            )
            if wg1 > 1 and wg0 * wg1 <= max_wg and wg1 <= max_l1:
                sched = sched.on_items(s0.i0, s1.i0, axis=1)
            return sched
        ls = _prev_pow2(min(max_wg, max_l0, 64))
        return Schedule(prog, target="opencl").fuse_stages(
            (s0.b, s1.b),
            shared=(prog.t0,),
            memory="local",
            group_axis=0,
            local_size=ls,
            alias_shared=True,
        )

    # ndim == 3
    i0, i1, i2 = shape_in
    o0, o1, o2 = shape_out
    if transform_kind == "gpu":
        # On 3D GPUs, fused __local contractions win 1.9x-2.75x when expanding
        # (s1_p2proxy) or halving complex spectrum (s4_p2pw) and on small
        # tensors (n_in < 512), whereas take_real=True (s4_pw2p) and large
        # shrinking/square contractions (n_in >= 512, n_in >= n_out, e.g.
        # s6_eval at p >= 9) run faster via 3 coalesced axis sweeps due to
        # lower register pressure.
        n_in_total = i0 * i1 * i2
        n_out_total = o0 * o1 * o2
        is_real_to_complex = (
            not _is_complex_dtype(tx_t) and _is_complex_dtype(tout_t)
        )
        if take_real or (
            not is_real_to_complex
            and n_in_total >= 512
            and n_in_total >= n_out_total
        ):
            return None
    if order == "rev":
        t0_bytes = i0 * i1 * o2 * work_itemsize
        t1_bytes = i0 * o1 * o2 * work_itemsize
        if transform_kind == "cpu":
            if t0_bytes + t1_bytes > local_mem_budget:
                return None
            prog = contract_3d_rev_program.specialize(
                {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
                n0=i0,
                n1=i1,
                n2=i2,
                m0=o0,
                m1=o1,
                m2=o2,
                take_real=take_real,
                accumulate=accumulate,
            )
            s0 = prog.contract_3d_s0_rev
            s1 = prog.contract_3d_s1_rev
            s2 = prog.contract_3d_s2_rev
            return Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b, s2.b),
                shared=(prog.t0, prog.t1),
                memory="private",
                group_axis=0,
            )

        # GPU reverse 2 -> 1 -> 0:
        # Fast path 1: __local t0 + __local t1 (ONLY 1 barrier — t1 is accessed
        # per work-item (i2, i1) so Loopty proves no second barrier is needed —
        # and ZERO __private register spill!).
        wg0 = o2
        wg1 = max(i1, o1)
        can_local_t0_t1 = (
            t0_bytes + t1_bytes <= local_mem_budget
            and wg0 <= min(max_wg, max_l0)
            and wg1 <= max_l1
            and wg0 * wg1 <= max_wg
        )
        if can_local_t0_t1:
            prog = contract_3d_rev_program.specialize(
                {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
                n0=i0,
                n1=i1,
                n2=i2,
                m0=o0,
                m1=o1,
                m2=o2,
                take_real=take_real,
                accumulate=accumulate,
            )
            s0 = prog.contract_3d_s0_rev
            s1 = prog.contract_3d_s1_rev
            s2 = prog.contract_3d_s2_rev
            return (
                Schedule(prog, target="opencl")
                .fuse(s0.b, s1.b, s2.b)
                .contract(prog.t0, memory="local")
                .contract(prog.t1, memory="local")
                .on_groups(s0.b, axis=0)
                .on_items(s0.i2, s1.i2, s2.i2, axis=0)
                .on_items(s0.j1, s1.i1, s2.i1, axis=1)
            )
        can_private_t1 = (
            t0_bytes <= local_mem_budget
            and wg0 <= min(max_wg, max_l0)
            and wg1 <= max_l1
            and wg0 * wg1 <= max_wg
            and i0 * work_itemsize <= _DEFAULT_PRIVATE_SLICE_CAP
        )
        if can_private_t1:
            prog = contract_3d_rev_program.specialize(
                {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
                n0=i0,
                n1=i1,
                n2=i2,
                m0=o0,
                m1=o1,
                m2=o2,
                take_real=take_real,
                accumulate=accumulate,
            )
            s0 = prog.contract_3d_s0_rev
            s1 = prog.contract_3d_s1_rev
            s2 = prog.contract_3d_s2_rev
            return (
                Schedule(prog, target="opencl")
                .fuse(s0.b, s1.b, s2.b)
                .contract(prog.t0, memory="local")
                .contract(prog.t1, memory="private")
                .on_groups(s0.b, axis=0)
                .on_items(s0.i2, s1.i2, s2.i2, axis=0)
                .on_items(s0.j1, s1.i1, s2.i1, axis=1)
            )
        if t0_bytes + t1_bytes > local_mem_budget:
            return None
        prog = contract_3d_rev_program.specialize(
            {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
            n0=i0,
            n1=i1,
            n2=i2,
            m0=o0,
            m1=o1,
            m2=o2,
            take_real=take_real,
            accumulate=accumulate,
        )
        s0 = prog.contract_3d_s0_rev
        s1 = prog.contract_3d_s1_rev
        s2 = prog.contract_3d_s2_rev
        if wg0 <= min(max_wg, max_l0):
            return Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b, s2.b),
                shared=(prog.t0, prog.t1),
                memory="local",
                group_axis=0,
                alias_shared=True,
            )
        ls = _prev_pow2(min(max_wg, max_l0, 64))
        return Schedule(prog, target="opencl").fuse_stages(
            (s0.b, s1.b, s2.b),
            shared=(prog.t0, prog.t1),
            memory="local",
            group_axis=0,
            local_size=ls,
            alias_shared=True,
        )

    # GPU/CPU forward 0 -> 1 -> 2 (optimal for s4_pw2p: (n_pw, n_pw, nh) -> (p, p, p))
    t0_bytes = o0 * i1 * i2 * work_itemsize
    t1_bytes = o0 * o1 * i2 * work_itemsize
    if transform_kind == "cpu":
        if t0_bytes + t1_bytes > local_mem_budget:
            return None
        prog = contract_3d_fwd_program.specialize(
            {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
            n0=i0,
            n1=i1,
            n2=i2,
            m0=o0,
            m1=o1,
            m2=o2,
            take_real=take_real,
            accumulate=accumulate,
        )
        s0 = prog.contract_3d_s0_fwd
        s1 = prog.contract_3d_s1_fwd
        s2 = prog.contract_3d_s2_fwd
        return Schedule(prog, target="opencl").fuse_stages(
            (s0.b, s1.b, s2.b),
            shared=(prog.t0, prog.t1),
            memory="private",
            group_axis=0,
        )

    # GPU forward 0 -> 1 -> 2:
    # Prefer fully coalesced (l.0 = j2/i2, l.1 = j1/i1) when t0+t1 fits in budget
    # (e.g. s4_pw2p p=9, n_pw=13, nh=7 -> 22.2 KiB <= 24 KiB <= 32 KiB).
    if t0_bytes + t1_bytes <= local_mem_budget:
        prog = contract_3d_fwd_program.specialize(
            {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
            n0=i0,
            n1=i1,
            n2=i2,
            m0=o0,
            m1=o1,
            m2=o2,
            take_real=take_real,
            accumulate=accumulate,
        )
        s0 = prog.contract_3d_s0_fwd
        s1 = prog.contract_3d_s1_fwd
        s2 = prog.contract_3d_s2_fwd
        wg0 = max(i2, o2)
        wg1 = max(i1, o1)
        if wg0 <= min(max_wg, max_l0):
            sched = Schedule(prog, target="opencl").fuse_stages(
                (s0.b, s1.b, s2.b),
                shared=(prog.t0, prog.t1),
                memory="local",
                group_axis=0,
                alias_shared=True,
            )
            if wg1 > 1 and wg0 * wg1 <= max_wg and wg1 <= max_l1:
                sched = sched.on_items(s0.j1, s1.i1, s2.i1, axis=1)
            return sched
        ls = _prev_pow2(min(max_wg, max_l0, 64))
        return Schedule(prog, target="opencl").fuse_stages(
            (s0.b, s1.b, s2.b),
            shared=(prog.t0, prog.t1),
            memory="local",
            group_axis=0,
            local_size=ls,
            alias_shared=True,
        )

    # Larger modes (e.g. eps=1e-9: 17x17x9 -> 12^3 where t0=29.4 KiB <= 32 KiB):
    # put t0 in __local and t1 in private (1 barrier, i0 on l.1, j2/i1 on l.0).
    wg0_p = max(i2, o1)
    wg1_p = o0
    if (
        t0_bytes <= local_mem_budget
        and wg0_p <= min(max_wg, max_l0)
        and wg1_p <= max_l1
        and wg0_p * wg1_p <= max_wg
        and i2 * work_itemsize <= _DEFAULT_PRIVATE_SLICE_CAP
    ):
        prog = contract_3d_fwd_program.specialize(
            {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
            n0=i0,
            n1=i1,
            n2=i2,
            m0=o0,
            m1=o1,
            m2=o2,
            take_real=take_real,
            accumulate=accumulate,
        )
        s0 = prog.contract_3d_s0_fwd
        s1 = prog.contract_3d_s1_fwd
        s2 = prog.contract_3d_s2_fwd
        return (
            Schedule(prog, target="opencl")
            .fuse(s0.b, s1.b, s2.b)
            .contract(prog.t0, memory="local")
            .contract(prog.t1, memory="private")
            .on_groups(s0.b, axis=0)
            .on_items(s0.j2, s1.i1, s2.i1, axis=0)
            .on_items(s0.i0, s1.i0, s2.i0, axis=1)
        )
    return None


@lru_cache(maxsize=128)
def _fused_3d_slab_contract_schedule_cached(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    x_dtype_name: str,
    mat_dtype_name: str,
    work_dtype_name: str,
    out_dtype_name: str,
    take_real: bool,
    accumulate: bool,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int],
) -> Schedule | None:
    """Cached ``(b, i0)``-slab fused GPU 3D schedule keeping ``t0, t1`` in ``__local``."""
    i0, i1, i2 = shape_in
    o0, o1, o2 = shape_out
    tx_t = np.dtype(x_dtype_name).type
    tf_t = np.dtype(mat_dtype_name).type
    tw_t = np.dtype(work_dtype_name).type
    tout_t = np.dtype(out_dtype_name).type
    work_itemsize = np.dtype(work_dtype_name).itemsize

    slab_budget = min(int(local_mem_budget), 24 * 1024)
    slab_local_bytes = (i1 * i2 + o1 * i2) * work_itemsize
    if slab_local_bytes > slab_budget:
        return None

    max_wg, max_l0, max_l1 = wg_limits
    wg0 = max(i2, o2)
    wg1 = max(i1, o1)
    if wg0 > min(max_wg, max_l0):
        return None

    prog = contract_3d_slab_fwd_program.specialize(
        {T_x: tx_t, T_mat: tf_t, T_work: tw_t, T_out: tout_t},
        n0=i0,
        n1=i1,
        n2=i2,
        m0=o0,
        m1=o1,
        m2=o2,
        take_real=take_real,
        accumulate=accumulate,
    )
    s0 = prog.contract_3d_s0_fwd
    s1 = prog.contract_3d_s1_fwd
    s2 = prog.contract_3d_s2_fwd_t
    if wg0 * wg1 <= max_wg and wg1 <= max_l1:
        return (
            Schedule(prog, target="opencl")
            .fuse(s0.b, s1.b, s2.b)
            .fuse(s0.i0, s1.i0, s2.i0)
            .contract(prog.t0, memory="local")
            .contract(prog.t1, memory="local")
            .on_groups(s0.b, axis=0)
            .on_groups(s0.i0, axis=1)
            .on_items(s0.j2, s1.j2, s2.i2, axis=0)
            .on_items(s0.j1, s1.i1, s2.i1, axis=1)
        )
    l1 = min(max_l1, max_wg // wg0)
    if l1 < 1:
        return None
    return (
        Schedule(prog, target="opencl")
        .fuse(s0.b, s1.b, s2.b)
        .fuse(s0.i0, s1.i0, s2.i0)
        .contract(prog.t0, memory="local")
        .contract(prog.t1, memory="local")
        .split(s0.j1, l1)
        .split(s1.i1, l1)
        .split(s2.i1, l1)
        .on_groups(s0.b, axis=0)
        .on_groups(s0.i0, axis=1)
        .on_items(s0.j2, s1.j2, s2.i2, axis=0)
        .on_items(s0.j1.inner, s1.i1.inner, s2.i1.inner, axis=1)
    )


def fused_3d_slab_contract_schedule(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
) -> Schedule | None:
    """Build a verified ``(b, i0)``-slab fused GPU 3D schedule with ``<= 24 KiB __local``.

    Eliminates intermediate HBM traffic for 3D DMK ``p2pw``, ``pw2p``, and
    high-order ``q >= 8`` tensor contractions while maintaining ``>= 50%``
    occupancy, 2 barriers total, and zero strided global accesses.
    """
    s_in = tuple(int(v) for v in shape_in)
    s_out = tuple(int(v) for v in shape_out)
    if len(s_in) != 3 or len(s_out) != 3:
        raise ValueError("shape_in and shape_out must have length 3")
    dx = np.dtype(x_dtype)
    df = np.dtype(mat_dtype)
    dw = np.result_type(dx, df)
    out_dt = np.dtype(out_dtype) if out_dtype is not None else dw
    take_real = _is_complex_dtype(dw) and not _is_complex_dtype(out_dt)
    budget = _local_mem_budget_bytes(cl_device, local_mem_budget)
    wg_limits = _device_wg_limits(cl_device)
    return _fused_3d_slab_contract_schedule_cached(
        s_in,
        s_out,
        dx.name,
        df.name,
        dw.name,
        out_dt.name,
        bool(take_real),
        bool(accumulate),
        budget,
        wg_limits,
    )


def _choose_3d_box_params(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    work_itemsize: int,
    out_itemsize: int,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    """Choose ``(wg0, l1, tile_m0, n_c0)`` for 1-WG-per-box 3D GPU contraction."""
    _i0, i1, _i2 = shape_in
    o0, o1, o2 = shape_out
    max_wg, max_l0, max_l1, max_l2 = wg_limits
    loc_budget = min(int(local_mem_budget), 24 * 1024)
    t0_bytes = i1 * (o2 + 1) * work_itemsize
    v_bytes = o1 * (o2 + 1) * work_itemsize
    if t0_bytes > loc_budget:
        return None
    if o2 > min(max_wg, max_l0) or o2 < 1 or o1 < 1 or o0 < 1:
        return None

    best: tuple[tuple[int, int, int, int, int], tuple[int, int, int, int]] | None = (
        None
    )
    for wg0 in (3, 2, 1):
        if wg0 > min(max_l2, o0, i1, o1):
            continue
        if wg0 > 1 and t0_bytes + v_bytes > loc_budget:
            continue
        if o2 * wg0 > max_wg:
            continue
        l1 = min(o1, max_l1, max_wg // (o2 * wg0))
        if l1 < 1:
            continue
        r1 = (o1 + l1 - 1) // l1
        if r1 > 2 or (r1 > 1 and wg0 > 1):
            continue
        wg_sz = o2 * l1 * wg0
        if wg_sz < 32:
            continue
        # Leave headroom for acc_j2 + acc_j1_b (and private v_buf when wg0 == 1)
        acc_budget = 96 if wg0 > 1 else 80
        if r1 * out_itemsize > acc_budget:
            continue
        max_r0 = max(1, acc_budget // (r1 * out_itemsize))
        max_tile_m0 = max_r0 * wg0
        if max_tile_m0 >= o0:
            n_c0 = 1
            tile_m0 = o0
        else:
            n_c0 = (o0 + max_tile_m0 - 1) // max_tile_m0
            tile_m0 = (o0 + n_c0 - 1) // n_c0
        if tile_m0 < wg0:
            continue
        r0 = (tile_m0 + wg0 - 1) // wg0
        acc_bytes = r1 * r0 * out_itemsize
        if acc_bytes > acc_budget:
            continue
        score = (r1, n_c0, wg0, acc_bytes, -wg_sz)
        if best is None or score < best[0]:
            best = (score, (wg0, l1, tile_m0, n_c0))
    return None if best is None else best[1]


def _warp_tail_waste(wg_size: int, warp_size: int = 32) -> float:
    """Return fractional idle SIMD lanes on a ``warp_size``-lane GPU warp."""
    padded = ((wg_size + warp_size - 1) // warp_size) * warp_size
    return 1.0 - (wg_size / padded)


def _choose_3d_box_bpw(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    work_itemsize: int,
    out_itemsize: int,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int, int],
    params: tuple[int, int, int, int],
    requested_bpw: int | str = "auto",
) -> int:
    """Choose multi-box-per-WG packing factor ``boxes_per_wg`` for ``contract_3d_box_fused``."""
    wg0, l1, _tile_m0, n_c0 = params
    _i0, i1, _i2 = shape_in
    _o0, o1, o2 = shape_out
    max_wg, _max_l0, _max_l1, max_l2 = wg_limits
    if wg0 != 1 or n_c0 != 1 or l1 != o1:
        return 1
    wg_single = o2 * o1
    t0_bytes = i1 * (o2 + 1) * work_itemsize
    loc_cap = min(12 * 1024, max(t0_bytes, int(local_mem_budget) // 2))

    if requested_bpw != "auto":
        bpw_req = int(requested_bpw)
        if bpw_req <= 1:
            return 1
        if (
            bpw_req <= max_l2
            and wg_single * bpw_req <= max_wg
            and bpw_req * t0_bytes <= loc_cap
        ):
            return bpw_req
        return 1

    if wg_single >= 160:
        return 1
    base_waste = _warp_tail_waste(wg_single)
    max_packed_wg = 384 if max_wg >= 512 else 192
    for bpw in (4, 2):
        wg_packed = wg_single * bpw
        if bpw > max_l2 or wg_packed > min(max_wg, max_packed_wg):
            continue
        if bpw * t0_bytes > loc_cap:
            continue
        # On narrow-WG integrated GPUs, avoid oversubscribing FP64 EU groups.
        if max_wg < 512 and out_itemsize >= 8 and wg_packed > 128:
            continue
        if _warp_tail_waste(wg_packed) <= base_waste - 0.03:
            return bpw
    return 1


@lru_cache(maxsize=128)
def _fused_3d_box_contract_plan_cached(
    shape_in: tuple[int, int, int],
    shape_out: tuple[int, int, int],
    x_dtype_name: str,
    mat_dtype_name: str,
    out_dtype_name: str,
    take_real: bool,
    accumulate: bool,
    local_mem_budget: int,
    wg_limits: tuple[int, int, int, int],
    requested_bpw: int | str = 1,
) -> tuple[Schedule, int, int] | None:
    """Cached fused GPU 3D schedule returning ``(schedule, n_c0, boxes_per_wg)``."""
    i0, i1, i2 = shape_in
    o0, o1, o2 = shape_out
    dx = np.dtype(x_dtype_name)
    df = np.dtype(mat_dtype_name)
    do = np.dtype(out_dtype_name)
    params = _choose_3d_box_params(
        shape_in,
        shape_out,
        df.itemsize,
        do.itemsize,
        local_mem_budget,
        wg_limits,
    )
    if params is None:
        return None
    wg0, l1, tile_m0, n_c0 = params
    bpw = _choose_3d_box_bpw(
        shape_in,
        shape_out,
        df.itemsize,
        do.itemsize,
        local_mem_budget,
        wg_limits,
        params,
        requested_bpw=requested_bpw,
    )

    k = contract_3d_box_fused.specialize(
        {T_x: dx.type, T_mat: df.type, T_out: do.type},
        boxes_per_wg=bpw,
        n0=i0,
        n1=i1,
        n2=i2,
        m0=o0,
        m1=o1,
        m2=o2,
        tile_m0=tile_m0,
        take_real=take_real,
        accumulate=accumulate,
    )
    t0_pad = (0, 0, 1) if bpw > 1 else (0, 1)
    sched = Schedule(k, target="opencl").contract(k.t0, memory="local", pad=t0_pad)
    if wg0 > 1 and bpw == 1:
        sched = sched.contract(k.v_buf, memory="local", pad=(0, 1))
    sched = sched.on_groups(k.b, axis=0).on_items(
        k.i2_z, k.i2_a, k.i2_v, k.i2_c, k.i2_w, axis=0
    )
    if bpw > 1:
        if i1 > o1:
            sched = sched.split(k.j1_a, o1)
            j1_a_1 = k.j1_a.inner
        else:
            j1_a_1 = k.j1_a
        sched = (
            sched.on_items(k.i1_z, j1_a_1, k.i1_v, k.i1_c, k.i1_w, axis=1)
            .on_items(k.bi_z, k.bi_a, k.bi_v, k.bi_c, k.bi_w, axis=2)
            .unroll(k.i0_z)
            .unroll(k.i0_c)
            .unroll(k.i0_w)
        )
        return (sched, n_c0, bpw)

    if l1 < o1:
        sched = (
            sched.split(k.i1_z, l1)
            .split(k.i1_v, l1)
            .split(k.i1_c, l1)
            .split(k.i1_w, l1)
        )
        i1_z_l, i1_v_l, i1_c_l, i1_w_l = (
            k.i1_z.inner,
            k.i1_v.inner,
            k.i1_c.inner,
            k.i1_w.inner,
        )
    else:
        i1_z_l, i1_v_l, i1_c_l, i1_w_l = k.i1_z, k.i1_v, k.i1_c, k.i1_w

    if wg0 > 1:
        if i1 <= l1 * wg0:
            sched = sched.split(k.j1_a, wg0)
            j1_a_1, j1_a_2 = k.j1_a.outer, k.j1_a.inner
        else:
            sched = sched.split(k.j1_a, l1 * wg0).split(k.j1_a.inner, wg0)
            j1_a_1, j1_a_2 = k.j1_a.inner.outer, k.j1_a.inner.inner
        sched = sched.split(k.i1_v, wg0)
        sched = (
            sched.on_items(i1_z_l, j1_a_1, k.i1_v.outer, i1_c_l, i1_w_l, axis=1)
            .split(k.i0_z, wg0)
            .split(k.i0_c, wg0)
            .split(k.i0_w, wg0)
            .on_items(
                k.i0_z.inner,
                j1_a_2,
                k.i1_v.inner,
                k.i0_c.inner,
                k.i0_w.inner,
                axis=2,
            )
            .unroll(k.i0_z.outer)
            .unroll(k.i0_c.outer)
            .unroll(k.i0_w.outer)
        )
    else:
        if i1 > l1:
            sched = sched.split(k.j1_a, l1)
            j1_a_1 = k.j1_a.inner
        else:
            j1_a_1 = k.j1_a
        sched = (
            sched.on_items(i1_z_l, j1_a_1, i1_v_l, i1_c_l, i1_w_l, axis=1)
            .unroll(k.i0_z)
            .unroll(k.i0_c)
            .unroll(k.i0_w)
        )
    if l1 < o1:
        sched = (
            sched.unroll(k.i1_z.outer)
            .unroll(k.i1_v.outer)
            .unroll(k.i1_c.outer)
            .unroll(k.i1_w.outer)
        )
    return (sched, n_c0, 1)


def fused_3d_box_contract_spec(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    boxes_per_wg: int | str = "auto",
) -> tuple[Schedule, int, int] | None:
    """Build a verified fused GPU 3D schedule returning ``(schedule, n_c0, boxes_per_wg)``.

    With ``boxes_per_wg="auto"``, packs 2 or 4 boxes per work-group on small-WG
    shapes to minimize GPU warp-tail waste while keeping ``__local <= 12 KiB``,
    ``__private <= 128 B``, and zero high-severity cost-model warnings.
    """
    s_in = tuple(int(v) for v in shape_in)
    s_out = tuple(int(v) for v in shape_out)
    if len(s_in) != 3 or len(s_out) != 3:
        raise ValueError("shape_in and shape_out must have length 3")
    dx = np.dtype(x_dtype)
    df = np.dtype(mat_dtype)
    dw = np.result_type(dx, df)
    if dw != df:
        return None
    out_dt = np.dtype(out_dtype) if out_dtype is not None else dw
    take_real = _is_complex_dtype(dw) and not _is_complex_dtype(out_dt)
    budget = _local_mem_budget_bytes(cl_device, local_mem_budget)
    wg_limits = _device_3d_box_wg_limits(cl_device)
    req_bpw: int | str = (
        "auto" if boxes_per_wg == "auto" else max(1, int(boxes_per_wg))
    )
    return _fused_3d_box_contract_plan_cached(
        s_in,
        s_out,
        dx.name,
        df.name,
        out_dt.name,
        bool(take_real),
        bool(accumulate),
        budget,
        wg_limits,
        req_bpw,
    )


def fused_3d_box_contract_plan(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    boxes_per_wg: int | str = 1,
) -> tuple[Schedule, int] | None:
    """Build a verified 1-WG-per-box (or packed) GPU 3D schedule returning ``(schedule, n_c0)``.

    Streams each input plane ``x[b, bi, j0, :, :]`` once per box through a padded
    ``(n1, m2 + 1)`` ``__local`` slab (``<= 12 KiB`` across ``q = 6..16``) and
    accumulates axis 0 in unrolled registers (``<= 128 B`` private memory,
    zero strided global accesses, and zero high-severity warnings), eliminating
    the ``m0``-fold HBM read amplification of slab-tiled work-groups.
    """
    spec = fused_3d_box_contract_spec(
        shape_in,
        shape_out,
        x_dtype=x_dtype,
        mat_dtype=mat_dtype,
        out_dtype=out_dtype,
        accumulate=accumulate,
        cl_device=cl_device,
        local_mem_budget=local_mem_budget,
        boxes_per_wg=boxes_per_wg,
    )
    return None if spec is None else (spec[0], spec[1])


def fused_3d_box_contract_schedule(
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    cl_device: Any = None,
    local_mem_budget: int | None = None,
) -> Schedule | None:
    """Build a verified 1-WG-per-box zero-amplification GPU 3D schedule."""
    plan = fused_3d_box_contract_plan(
        shape_in,
        shape_out,
        x_dtype=x_dtype,
        mat_dtype=mat_dtype,
        out_dtype=out_dtype,
        accumulate=accumulate,
        cl_device=cl_device,
        local_mem_budget=local_mem_budget,
    )
    return None if plan is None else plan[0]


def fused_tensor_contract_schedule(
    ndim: int,
    shape_in: Sequence[int],
    shape_out: Sequence[int],
    *,
    x_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform_kind: str = "gpu",
    cl_device: Any = None,
    local_mem_budget: int | None = None,
    order: str = "auto",
) -> Schedule | None:
    """Build a verified single-kernel fused ``__local``/private 2D or 3D schedule.

    Returns ``None`` if the intermediate scratchpads exceed the portable
    ``min(32 KiB, local_mem_size // 2)`` budget (or *local_mem_budget*).
    """
    if ndim not in (2, 3):
        raise ValueError(f"fused_tensor_contract_schedule supports ndim in (2, 3), got {ndim!r}")
    s_in = tuple(int(v) for v in shape_in)
    s_out = tuple(int(v) for v in shape_out)
    if len(s_in) != ndim or len(s_out) != ndim:
        raise ValueError("shape_in and shape_out must have length ndim")
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    dx = np.dtype(x_dtype)
    df = np.dtype(mat_dtype)
    dw = np.result_type(dx, df)
    out_dt = np.dtype(out_dtype) if out_dtype is not None else dw
    take_real = _is_complex_dtype(dw) and not _is_complex_dtype(out_dt)
    resolved_order = (
        _choose_contract_order(s_in, s_out) if order == "auto" else order
    )
    if resolved_order not in ("fwd", "rev"):
        raise ValueError(f"order must be 'auto', 'fwd', or 'rev', got {order!r}")
    budget = _local_mem_budget_bytes(cl_device, local_mem_budget)
    wg_limits = _device_wg_limits(cl_device)
    return _fused_tensor_contract_schedule_cached(
        ndim,
        s_in,
        s_out,
        dx.name,
        df.name,
        dw.name,
        out_dt.name,
        bool(take_real),
        bool(accumulate),
        transform_kind,
        resolved_order,
        budget,
        wg_limits,
    )


@lru_cache(maxsize=64)
def gather_boxes_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``gather_boxes_kernel``."""
    k = gather_boxes_kernel
    return parallel_2d(
        k, k.i, k.s, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def scatter_boxes_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``scatter_boxes_kernel``."""
    k = scatter_boxes_kernel
    return parallel_2d(
        k, k.i, k.s, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def gather_leaf_particles_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    weighted: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for leaf-particle gather kernels."""
    k = (
        gather_leaf_particles_weighted_kernel
        if weighted
        else gather_leaf_particles_kernel
    )
    return parallel_2d(
        k, k.leaf, k.m, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def scatter_add_leaf_particles_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``scatter_add_leaf_particles_kernel``."""
    k = scatter_add_leaf_particles_kernel
    return parallel_2d(
        k, k.leaf, k.m, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def copy_2d_contiguous_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``copy_2d_contiguous_kernel``."""
    k = copy_2d_contiguous_kernel
    return parallel_2d(
        k, k.i, k.j, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=16)
def invert_permutation_schedule(transform_kind: str = "cpu", wg_size: int = 64) -> Schedule:
    """Build a checked OpenCL schedule for ``invert_permutation_kernel``."""
    k = invert_permutation_kernel
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def count_out_of_range_schedule(transform_kind: str = "cpu", wg_size: int = 64) -> Schedule:
    """Build a checked OpenCL schedule for ``count_out_of_range_kernel``."""
    k = count_out_of_range_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def count_indexed_mismatch_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``count_indexed_mismatch_kernel``."""
    k = count_indexed_mismatch_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def count_nonfinite_schedule(transform_kind: str = "cpu", wg_size: int = 64) -> Schedule:
    """Build a checked OpenCL schedule for ``count_nonfinite_kernel``."""
    k = count_nonfinite_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def modulo_int_schedule(transform_kind: str = "cpu", wg_size: int = 64) -> Schedule:
    """Build a checked OpenCL schedule for ``modulo_int_kernel``."""
    k = modulo_int_kernel
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def expand_csr_row_ids_schedule(transform_kind: str = "cpu", wg_size: int = 64) -> Schedule:
    """Build a checked OpenCL schedule for ``expand_csr_row_ids_kernel``."""
    k = expand_csr_row_ids_kernel
    return parallel_1d(k, k.r, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def permute_leaf_local_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``permute_leaf_local_kernel``."""
    k = permute_leaf_local_kernel
    return parallel_2d(
        k, k.leaf, k.q, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=64)
def permute_leaf_factored_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``permute_leaf_factored_kernel``."""
    k = permute_leaf_factored_kernel
    return parallel_2d(
        k, k.leaf, k.q, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


# }}}


# {{{ Public OpenCL device wrappers


def _launch_with_wg_fallback(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_args: tuple[int, ...],
    cpu_args: tuple[int, ...],
    *,
    wait_for: Sequence[cl.Event] | None,
    checking_once: tuple[str, ...] = (),
    **kwargs: Any,
) -> cl.Event:
    """Launch *sched_fn* via ``Schedule.launch(..., auto_events=True)`` with WG fallback."""
    try:
        sched = sched_fn(transform_kind, *wg_args)
        return sched.launch(
            queue,
            wait_for=wait_for or None,
            checking_once=checking_once,
            auto_events=True,
            **kwargs,
        )
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            return sched_fn("cpu", *cpu_args).launch(
                queue,
                wait_for=wait_for or None,
                checking_once=checking_once,
                auto_events=True,
                **kwargs,
            )
        raise


def pack_int_to_inexact(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    dtype: np.dtype | type,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cla.Array:
    """Pack and promote a possibly strided 1D integer device array on device."""
    target_dtype = np.dtype(dtype)
    deps = collect_events(wait_for, src_dev)
    out = cla.empty(queue, (int(src_dev.size),), dtype=target_dtype)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        _pack_int_to_inexact_schedule,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=deps,
        src=src_dev,
        out=out,
    )
    attach_event(out, evt)
    return out


def contract_axis(
    queue: cl.CommandQueue,
    x_dev: cla.Array | np.ndarray,
    mat_dev: cla.Array | np.ndarray,
    outer_size: int,
    n_in: int,
    n_out: int,
    inner_size: int,
    *,
    out_dev: cla.Array | None = None,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Apply a 1D batched contraction ``(outer, n_in, inner) -> (outer, n_out, inner)``.

    :arg queue: OpenCL command queue.
    :arg x_dev: input array with ``outer_size * n_in * inner_size`` elements.
    :arg mat_dev: 2D contraction matrix of shape ``(n_out, n_in)``.
    :arg outer_size: batch size preceding the contracted axis.
    :arg n_in: input length along the contracted axis.
    :arg n_out: output length along the contracted axis.
    :arg inner_size: trailing stride after the contracted axis.
    :arg out_dev: optional preallocated output device array.
    :arg out_dtype: optional output dtype (defaults to promoted dtype of inputs,
        or ``out_dev.dtype`` when *out_dev* is supplied). Passing a real dtype
        for complex inputs extracts the real part directly inside the kernel.
    :arg accumulate: if True, add into *out_dev* instead of overwriting.
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg wait_for: optional OpenCL events to wait for.
    :returns: ``(out_dev, event)``.
    """
    outer_size = int(outer_size)
    n_in = int(n_in)
    n_out = int(n_out)
    inner_size = int(inner_size)
    if outer_size < 0 or n_in < 0 or n_out < 0 or inner_size < 0:
        raise ValueError(
            "contraction dimensions must be non-negative; got "
            f"outer_size={outer_size}, n_in={n_in}, n_out={n_out}, inner_size={inner_size}"
        )

    x_arr = ensure_contiguous_device(queue, x_dev)
    mat_arr = ensure_contiguous_device(queue, mat_dev)
    if mat_arr.shape != (n_out, n_in):
        raise ValueError(
            f"mat_dev shape {mat_arr.shape} does not match (n_out={n_out}, n_in={n_in})"
        )
    if x_arr.size != outer_size * n_in * inner_size:
        raise ValueError(
            f"x_dev size {x_arr.size} does not match "
            f"outer*n_in*inner = {outer_size}*{n_in}*{inner_size}"
        )

    x_dtype = np.dtype(x_arr.dtype)
    mat_dtype = np.dtype(mat_arr.dtype)
    if out_dev is not None:
        if not isinstance(out_dev, cla.Array):
            raise TypeError("out_dev must be a pyopencl.array.Array")
        if not out_dev.flags.c_contiguous:
            raise ValueError("out_dev must be C-contiguous")
        if out_dev.size != outer_size * n_out * inner_size:
            raise ValueError(
                f"out_dev size {out_dev.size} does not match "
                f"outer*n_out*inner = {outer_size}*{n_out}*{inner_size}"
            )
        resolved_out_dtype = np.dtype(out_dev.dtype)
        out_arr = out_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_dev to be provided")
        resolved_out_dtype = (
            np.dtype(out_dtype)
            if out_dtype is not None
            else np.result_type(x_dtype, mat_dtype)
        )
        out_arr = cla.empty(
            queue,
            (outer_size, n_out, inner_size),
            dtype=resolved_out_dtype,
            allocator=allocator,
        )

    events = collect_events(wait_for, x_arr, mat_arr, out_arr)
    if outer_size == 0 or n_out == 0 or inner_size == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    if n_in == 0:
        if not accumulate:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    work_dtype = np.result_type(x_dtype, mat_dtype)
    take_real = _is_complex_dtype(work_dtype) and not _is_complex_dtype(
        resolved_out_dtype
    )

    if transform_kind == "gpu" and inner_size == 1:
        last_params = _choose_last_axis_gpu_params(
            queue.device, outer_size, n_in, n_out, x_dtype.itemsize
        )
        if last_params is not None:
            cap, wc, tb = last_params
            mat_t_arr = cla.empty(
                queue, (n_in, n_out), dtype=mat_dtype, allocator=allocator
            )
            t_in_wg, t_out_wg = choose_gpu_2d_wg(queue, wg_size, n_out, n_in)
            t_evt = _launch_with_wg_fallback(
                transpose_2d_schedule,
                queue,
                "gpu",
                (t_in_wg, t_out_wg),
                (1, 1),
                wait_for=collect_events(wait_for, mat_arr),
                src=mat_arr,
                dst=mat_t_arr,
            )
            attach_event(mat_t_arr, t_evt)
            try:
                evt = contract_last_axis_gpu_schedule(cap, wc, tb).launch(
                    queue,
                    wait_for=collect_events(events, mat_t_arr) or None,
                    auto_events=True,
                    x=x_arr.reshape(outer_size, n_in),
                    mat_t=mat_t_arr,
                    out=out_arr.reshape(outer_size, n_out),
                    take_real=take_real,
                    accumulate=bool(accumulate),
                )
                attach_event(out_arr, evt)
                return out_arr, evt
            except cl.LogicError as exc:
                if exc.code not in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    raise

    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_size, outer_size)
        if transform_kind == "gpu"
        else (1, 1)
    )

    evt = _launch_with_wg_fallback(
        contract_axis_schedule,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        x=x_arr.reshape(outer_size, n_in, inner_size),
        mat=mat_arr,
        out=out_arr.reshape(outer_size, n_out, inner_size),
        take_real=take_real,
        accumulate=bool(accumulate),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def tensor_contract_nd(
    queue: cl.CommandQueue,
    x_dev: cla.Array | np.ndarray,
    mats_dev: Sequence[cla.Array | np.ndarray],
    *,
    out_dev: cla.Array | None = None,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Separable N-D tensor contraction along the trailing ``len(mats_dev)`` axes.

    Given ``x_dev`` of shape ``(*batch, n_in_0, ..., n_in_{d-1})`` and 1D
    factor matrices ``mats_dev[a]`` of shape ``(n_out_a, n_in_a)``:

    - For ``d in (2, 3)``, chooses the FLOP- and scratchpad-minimal contraction
      axis order (forward ``0 -> ... -> d-1`` or reverse ``d-1 -> ... -> 0``,
      contracting Hermitian half-spectrum axes first in DMK ``s4_p2pw``) and
      dispatches to a **single fused OpenCL kernel** with ``__local`` / private
      scratchpads whenever intermediates fit within
      ``min(32 KiB, local_mem_size // 2)`` — eliminating all global-memory
      intermediate traffic.
    - For ``d == 1``, ``d > 3``, or oversized modes exceeding the local-memory
      budget, executes sequential 1D sweeps via :func:`contract_axis` in the
      optimal axis order.
    """
    mats = [ensure_contiguous_device(queue, m) for m in mats_dev]
    dim = len(mats)
    if dim < 1:
        raise ValueError("mats_dev must contain at least one matrix")

    cur = ensure_contiguous_device(queue, x_dev)
    if cur.ndim < dim:
        raise ValueError(
            f"x_dev ndim={cur.ndim} is smaller than len(mats_dev)={dim}"
        )

    batch_shape = cur.shape[:-dim]
    in_axes = tuple(int(s) for s in cur.shape[-dim:])
    out_axes_list: list[int] = []
    for ax, mat in enumerate(mats):
        if mat.ndim != 2:
            raise ValueError(f"mats_dev[{ax}] must be 2D, got shape {mat.shape}")
        if mat.shape[1] != in_axes[ax]:
            raise ValueError(
                f"axis {ax} mismatch: x_dev has {in_axes[ax]}, "
                f"mats_dev[{ax}] has shape {mat.shape}"
            )
        out_axes_list.append(int(mat.shape[0]))
    out_axes = tuple(out_axes_list)

    final_shape = (*batch_shape, *out_axes)
    if out_dev is not None and out_dev.shape != final_shape:
        raise ValueError(
            f"out_dev shape {out_dev.shape} does not match expected {final_shape}"
        )

    batch_size = int(math.prod(batch_shape)) if batch_shape else 1
    order = _choose_contract_order(in_axes, out_axes) if dim in (2, 3) else "fwd"

    # Fused single-kernel fast path for 2D & 3D contractions within portable budget.
    if (
        dim in (2, 3)
        and batch_size > 0
        and all(v > 0 for v in in_axes)
        and all(v > 0 for v in out_axes)
    ):
        tf_dtype = np.result_type(*(np.dtype(m.dtype) for m in mats))
        x_dtype = np.dtype(cur.dtype)
        work_dtype = np.result_type(x_dtype, tf_dtype)
        if out_dev is not None:
            if not isinstance(out_dev, cla.Array):
                raise TypeError("out_dev must be a pyopencl.array.Array")
            if not out_dev.flags.c_contiguous:
                raise ValueError("out_dev must be C-contiguous")
            resolved_out_dtype = np.dtype(out_dev.dtype)
            out_arr = out_dev
        else:
            if accumulate:
                raise ValueError("accumulate=True requires out_dev to be provided")
            resolved_out_dtype = (
                np.dtype(out_dtype) if out_dtype is not None else work_dtype
            )
            out_arr = cla.empty(
                queue, final_shape, dtype=resolved_out_dtype, allocator=allocator
            )

        transform_kind, _ = resolve_transform_kind(queue, transform)
        is_real_to_complex = not _is_complex_dtype(x_dtype) and _is_complex_dtype(
            resolved_out_dtype
        )
        take_real = _is_complex_dtype(work_dtype) and not _is_complex_dtype(
            resolved_out_dtype
        )
        slab_grid_ok = batch_size * int(out_axes[0]) <= 33_554_432
        n_in_total = int(math.prod(in_axes))
        n_out_total = int(math.prod(out_axes))
        prefer_box_3d = (
            dim == 3
            and transform_kind == "gpu"
            and max(n_in_total, n_out_total) >= 216
        )
        box_spec: tuple[Schedule, int, int] | None = None
        if prefer_box_3d:
            box_spec = fused_3d_box_contract_spec(
                in_axes,
                out_axes,
                x_dtype=x_dtype,
                mat_dtype=tf_dtype,
                out_dtype=resolved_out_dtype,
                accumulate=bool(accumulate),
                cl_device=queue.device,
                boxes_per_wg="auto",
            )
        if box_spec is not None:
            box_sched, _n_c0_val, bpw_val = box_spec
            if any(np.dtype(m.dtype) != tf_dtype for m in mats):
                cast_deps = collect_events(wait_for, *mats)
                if cast_deps:
                    cl.enqueue_barrier(queue, wait_for=cast_deps)
            mats_cast = [
                m if np.dtype(m.dtype) == tf_dtype else m.astype(tf_dtype, queue=queue)
                for m in mats
            ]
            m2_arr = mats_cast[2]
            cached_t = getattr(m2_arr, "_vol_cached_t_dev", None)
            if (
                isinstance(cached_t, cla.Array)
                and cached_t.flags.c_contiguous
                and cached_t.shape == (m2_arr.shape[1], m2_arr.shape[0])
                and np.dtype(cached_t.dtype) == tf_dtype
                and cached_t.context == queue.context
            ):
                a2_t = cached_t
                t_evt = None
            else:
                a2_t, t_evt = copy_2d_contiguous(
                    queue,
                    m2_arr.T,
                    transform=transform_kind,
                    wait_for=collect_events(wait_for, m2_arr),
                    allocator=allocator,
                )
            events = collect_events(
                wait_for,
                [t_evt] if t_evt is not None else None,
                cur,
                out_arr,
                mats_cast[0],
                mats_cast[1],
                a2_t,
            )
            try:
                cur_4d = cur.reshape((batch_size, *in_axes))
                out_4d = out_arr.reshape((batch_size, *out_axes))
                if bpw_val > 1 and batch_size >= bpw_val:
                    nb_bulk = (batch_size // bpw_val) * bpw_val
                    nb_rem = batch_size - nb_bulk
                    evt = box_sched.launch(
                        queue,
                        wait_for=events or None,
                        auto_events=True,
                        x=cur_4d[:nb_bulk].reshape((nb_bulk // bpw_val, bpw_val, *in_axes)),
                        a0=mats_cast[0],
                        a1=mats_cast[1],
                        a2_t=a2_t,
                        out=out_4d[:nb_bulk].reshape(
                            (nb_bulk // bpw_val, bpw_val, *out_axes)
                        ),
                    )
                    if nb_rem > 0:
                        rem_spec = fused_3d_box_contract_spec(
                            in_axes,
                            out_axes,
                            x_dtype=x_dtype,
                            mat_dtype=tf_dtype,
                            out_dtype=resolved_out_dtype,
                            accumulate=bool(accumulate),
                            cl_device=queue.device,
                            boxes_per_wg=1,
                        )
                        assert rem_spec is not None
                        evt = rem_spec[0].launch(
                            queue,
                            wait_for=[evt],
                            auto_events=True,
                            x=cur_4d[nb_bulk:].reshape((nb_rem, 1, *in_axes)),
                            a0=mats_cast[0],
                            a1=mats_cast[1],
                            a2_t=a2_t,
                            out=out_4d[nb_bulk:].reshape((nb_rem, 1, *out_axes)),
                        )
                else:
                    launch_sched = box_sched
                    if bpw_val > 1:
                        one_spec = fused_3d_box_contract_spec(
                            in_axes,
                            out_axes,
                            x_dtype=x_dtype,
                            mat_dtype=tf_dtype,
                            out_dtype=resolved_out_dtype,
                            accumulate=bool(accumulate),
                            cl_device=queue.device,
                            boxes_per_wg=1,
                        )
                        assert one_spec is not None
                        launch_sched = one_spec[0]
                    evt = launch_sched.launch(
                        queue,
                        wait_for=events or None,
                        auto_events=True,
                        x=cur_4d.reshape((batch_size, 1, *in_axes)),
                        a0=mats_cast[0],
                        a1=mats_cast[1],
                        a2_t=a2_t,
                        out=out_4d.reshape((batch_size, 1, *out_axes)),
                    )
                attach_event(out_arr, evt)
                return out_arr, evt
            except cl.LogicError as exc:
                if exc.code not in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    raise

        prefer_slab_3d = (
            dim == 3
            and transform_kind == "gpu"
            and slab_grid_ok
            and (
                n_in_total >= 512
                or ((is_real_to_complex or take_real) and n_in_total >= 343)
            )
        )
        slab_sched: Schedule | None = None
        if prefer_slab_3d:
            slab_sched = fused_3d_slab_contract_schedule(
                in_axes,
                out_axes,
                x_dtype=x_dtype,
                mat_dtype=tf_dtype,
                out_dtype=resolved_out_dtype,
                accumulate=bool(accumulate),
                cl_device=queue.device,
            )
        sched: Schedule | None = None
        if slab_sched is None:
            sched = fused_tensor_contract_schedule(
                dim,
                in_axes,
                out_axes,
                x_dtype=x_dtype,
                mat_dtype=tf_dtype,
                out_dtype=resolved_out_dtype,
                accumulate=bool(accumulate),
                transform_kind=transform_kind,
                cl_device=queue.device,
                order=order,
            )
        if (
            slab_sched is None
            and sched is None
            and dim == 3
            and transform_kind == "gpu"
            and slab_grid_ok
            and n_in_total >= 343
        ):
            slab_sched = fused_3d_slab_contract_schedule(
                in_axes,
                out_axes,
                x_dtype=x_dtype,
                mat_dtype=tf_dtype,
                out_dtype=resolved_out_dtype,
                accumulate=bool(accumulate),
                cl_device=queue.device,
            )

        if slab_sched is not None:
            if any(np.dtype(m.dtype) != tf_dtype for m in mats):
                cast_deps = collect_events(wait_for, *mats)
                if cast_deps:
                    cl.enqueue_barrier(queue, wait_for=cast_deps)
            mats_cast = [
                m if np.dtype(m.dtype) == tf_dtype else m.astype(tf_dtype, queue=queue)
                for m in mats
            ]
            m2_arr = mats_cast[2]
            cached_t = getattr(m2_arr, "_vol_cached_t_dev", None)
            if (
                isinstance(cached_t, cla.Array)
                and cached_t.flags.c_contiguous
                and cached_t.shape == (m2_arr.shape[1], m2_arr.shape[0])
                and np.dtype(cached_t.dtype) == tf_dtype
                and cached_t.context == queue.context
            ):
                a2_t = cached_t
                t_evt = None
            else:
                a2_t, t_evt = copy_2d_contiguous(
                    queue,
                    m2_arr.T,
                    transform=transform_kind,
                    wait_for=collect_events(wait_for, m2_arr),
                    allocator=allocator,
                )
            events = collect_events(
                wait_for,
                [t_evt] if t_evt is not None else None,
                cur,
                out_arr,
                mats_cast[0],
                mats_cast[1],
                a2_t,
            )
            try:
                evt = slab_sched.launch(
                    queue,
                    wait_for=events or None,
                    auto_events=True,
                    x=cur.reshape((batch_size, *in_axes)),
                    a0=mats_cast[0],
                    a1=mats_cast[1],
                    a2_t=a2_t,
                    out=out_arr.reshape((batch_size, *out_axes)),
                )
                attach_event(out_arr, evt)
                return out_arr, evt
            except cl.LogicError as exc:
                if exc.code not in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    raise

        if sched is not None:
            if any(np.dtype(m.dtype) != tf_dtype for m in mats):
                cast_deps = collect_events(wait_for, *mats)
                if cast_deps:
                    cl.enqueue_barrier(queue, wait_for=cast_deps)
            mats_cast = [
                m if np.dtype(m.dtype) == tf_dtype else m.astype(tf_dtype, queue=queue)
                for m in mats
            ]
            call_kw: dict[str, Any] = {
                "x": cur.reshape((batch_size, *in_axes)),
                "out": out_arr.reshape((batch_size, *out_axes)),
            }
            for ax_i, m_arr in enumerate(mats_cast):
                call_kw[f"a{ax_i}"] = m_arr
            events = collect_events(wait_for, cur, out_arr, *mats_cast)
            try:
                evt = sched.launch(
                    queue, wait_for=events or None, auto_events=True, **call_kw
                )
            except cl.LogicError as exc:
                if (
                    transform_kind == "gpu"
                    and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
                ):
                    cpu_sched = fused_tensor_contract_schedule(
                        dim,
                        in_axes,
                        out_axes,
                        x_dtype=x_dtype,
                        mat_dtype=tf_dtype,
                        out_dtype=resolved_out_dtype,
                        accumulate=bool(accumulate),
                        transform_kind="cpu",
                        cl_device=queue.device,
                        order=order,
                    )
                    if cpu_sched is not None:
                        evt = cpu_sched.launch(
                            queue,
                            wait_for=events or None,
                            auto_events=True,
                            **call_kw,
                        )
                    else:
                        raise
                else:
                    raise
            attach_event(out_arr, evt)
            return out_arr, evt

    # Multi-stage fallback (1D, >3D, empty axes, or oversized modes) in optimal order.
    ms_order = (
        _choose_multistage_contract_order(in_axes, out_axes)
        if dim in (2, 3)
        else "fwd"
    )
    cur_axes = list(in_axes)
    cur_wait: Sequence[cl.Event] | None = wait_for
    last_evt: cl.Event | None = None
    ax_seq = list(reversed(range(dim))) if ms_order == "rev" else list(range(dim))

    for step_idx, ax in enumerate(ax_seq):
        is_last = step_idx == dim - 1
        outer_size = batch_size * int(math.prod(cur_axes[:ax]))
        ax_in = cur_axes[ax]
        ax_out = out_axes[ax]
        inner_size = int(math.prod(cur_axes[ax + 1 :]))
        next_axes = [*cur_axes[:ax], ax_out, *cur_axes[ax + 1 :]]
        next_shape = (*batch_shape, *next_axes)

        if is_last:
            target_out = out_dev
            target_dtype = out_dtype
            use_accum = accumulate
        else:
            target_out = None
            target_dtype = np.result_type(cur.dtype, mats[ax].dtype)
            use_accum = False

        res_flat, last_evt = contract_axis(
            queue,
            cur,
            mats[ax],
            outer_size,
            ax_in,
            ax_out,
            inner_size,
            out_dev=target_out,
            out_dtype=target_dtype,
            accumulate=use_accum,
            transform=transform,
            wait_for=cur_wait,
            allocator=allocator,
        )
        cur = (
            res_flat
            if is_last and target_out is not None
            else res_flat.reshape(next_shape)
        )
        if not (is_last and target_out is not None):
            attach_event(cur, last_evt)
        cur_axes = next_axes
        cur_wait = [last_evt]

    assert last_evt is not None
    return cur, last_evt


def gather_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    indices_dev: cla.Array | np.ndarray,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather selected box slices ``out[i, ...] = src[indices[i], ...]`` on device."""
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for)
    if idx_arr.ndim != 1:
        raise ValueError(f"indices_dev must be 1D, got shape {idx_arr.shape}")

    n_src_val = int(src_arr.shape[0])
    tail_shape = src_arr.shape[1:]
    stride_val = int(math.prod(tail_shape)) if tail_shape else 1
    n_sel_val = int(idx_arr.size)
    dtype = np.dtype(src_arr.dtype)

    if out_dev is None:
        out_arr = cla.empty(
            queue, (n_sel_val, *tail_shape), dtype=dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_sel_val, *tail_shape):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_sel_val, *tail_shape)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, src_arr, idx_arr, out_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, stride_val, n_sel_val)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        gather_boxes_schedule,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        checking_once=("indices",),
        src=src_arr.reshape(n_src_val, stride_val),
        indices=idx_arr,
        out=out_arr.reshape(n_sel_val, stride_val),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def scatter_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    indices_dev: cla.Array | np.ndarray,
    out_dev: cla.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Scatter (or add) box slices ``out[indices[i], ...] (+)= src[i, ...]`` on device.

    The destination indices in *indices_dev* must be pairwise distinct so no
    atomic operations are needed.
    """
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for)
    if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
        raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
    if idx_arr.ndim != 1 or int(idx_arr.size) != int(src_arr.shape[0]):
        raise ValueError("indices_dev length must match src_dev.shape[0]")
    if src_arr.shape[1:] != out_dev.shape[1:]:
        raise ValueError("src_dev and out_dev must share identical trailing shapes")

    n_dst_val = int(out_dev.shape[0])
    n_sel_val = int(idx_arr.size)
    stride_val = int(math.prod(src_arr.shape[1:])) if src_arr.ndim > 1 else 1
    dtype = np.dtype(out_dev.dtype)
    if np.dtype(src_arr.dtype) != dtype:
        raise ValueError("src_dev and out_dev must share identical dtype")

    events = collect_events(wait_for, src_arr, idx_arr, out_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, stride_val, n_sel_val)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        scatter_boxes_schedule,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        checking_once=("indices",),
        src=src_arr.reshape(n_sel_val, stride_val),
        indices=idx_arr,
        out=out_dev.reshape(n_dst_val, stride_val),
        accumulate=bool(accumulate),
    )
    attach_event(out_dev, evt)
    return out_dev, evt


def gather_leaf_particles(
    queue: cl.CommandQueue,
    values_dev: cla.Array | np.ndarray,
    gather_idx_dev: cla.Array | np.ndarray,
    *,
    weights_dev: cla.Array | np.ndarray | None = None,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)`` tensor layout.

    :arg values_dev: shape ``(n_ch, n_pts)`` particle values.
    :arg gather_idx_dev: shape ``(n_leaves, n_q)`` integer gather indices.
    :arg weights_dev: optional shape ``(n_pts,)`` quadrature weights multiplied
        in-kernel.
    """
    val_arr = ensure_contiguous_device(queue, values_dev)
    idx_arr = ensure_contiguous_device(queue, gather_idx_dev, wait_for=wait_for)
    w_arr = (
        ensure_contiguous_device(queue, weights_dev)
        if weights_dev is not None
        else None
    )

    if val_arr.ndim != 2:
        raise ValueError(
            f"values_dev must have shape (n_ch, n_pts), got {val_arr.shape}"
        )
    if idx_arr.ndim != 2:
        raise ValueError(
            f"gather_idx_dev must have shape (n_leaves, n_q), got {idx_arr.shape}"
        )

    n_ch_val = int(val_arr.shape[0])
    n_pts_val = int(val_arr.shape[1])
    n_leaves_val, n_q_val = int(idx_arr.shape[0]), int(idx_arr.shape[1])
    max_i32 = (1 << 31) - 1
    if n_ch_val * n_pts_val > max_i32 or n_leaves_val * n_ch_val * n_q_val > max_i32:
        raise OverflowError(
            f"gather_leaf_particles flat element count exceeds int32 OpenCL indexing "
            f"limit ({max_i32}): values={val_arr.shape}, out={(n_leaves_val, n_ch_val, n_q_val)}"
        )
    val_dtype = np.dtype(val_arr.dtype)
    w_dtype = np.dtype(w_arr.dtype) if w_arr is not None else None

    if out_dev is None:
        out_dtype = (
            np.result_type(val_dtype, w_dtype) if w_dtype is not None else val_dtype
        )
        out_arr = cla.empty(
            queue, (n_leaves_val, n_ch_val, n_q_val), dtype=out_dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_leaves_val, n_ch_val, n_q_val):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match "
                f"{(n_leaves_val, n_ch_val, n_q_val)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, val_arr, idx_arr, w_arr, out_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_q_val, n_leaves_val)
        if transform_kind == "gpu"
        else (1, 1)
    )
    weighted = w_arr is not None

    def _sched_fn(kind: str, in_wg: int, out_wg: int) -> Schedule:
        return gather_leaf_particles_schedule(
            kind, in_wg, weighted=weighted, outer_wg_size=out_wg
        )

    call_kw: dict[str, Any] = {
        "values": val_arr,
        "gather_idx": idx_arr,
        "out": out_arr,
    }
    if weighted:
        call_kw["weights"] = w_arr

    evt = _launch_with_wg_fallback(
        _sched_fn,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        checking_once=("gather_idx",),
        **call_kw,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def scatter_add_leaf_particles(
    queue: cl.CommandQueue,
    box_values_dev: cla.Array | np.ndarray,
    gather_idx_dev: cla.Array | np.ndarray,
    out_dev: cla.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Scatter (or add) leaf box values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``.

    Each leaf must own disjoint particle indices in *gather_idx_dev*.
    """
    box_arr = ensure_contiguous_device(queue, box_values_dev)
    idx_arr = ensure_contiguous_device(queue, gather_idx_dev, wait_for=wait_for)
    if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
        raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
    if box_arr.ndim != 3:
        raise ValueError(
            f"box_values_dev must have shape (n_leaves, n_ch, n_q), got {box_arr.shape}"
        )
    if idx_arr.ndim != 2 or idx_arr.shape != (box_arr.shape[0], box_arr.shape[2]):
        raise ValueError("gather_idx_dev shape must match (n_leaves, n_q)")
    if out_dev.ndim != 2 or out_dev.shape[0] != box_arr.shape[1]:
        raise ValueError("out_dev must have shape (n_ch, n_pts)")

    n_leaves_val, n_ch_val, n_q_val = (int(s) for s in box_arr.shape)
    max_i32 = (1 << 31) - 1
    if int(out_dev.size) > max_i32 or n_leaves_val * n_ch_val * n_q_val > max_i32:
        raise OverflowError(
            f"scatter_add_leaf_particles flat element count exceeds int32 OpenCL "
            f"indexing limit ({max_i32}): box_values={box_arr.shape}, out={out_dev.shape}"
        )
    events = collect_events(wait_for, box_arr, idx_arr, out_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_q_val, n_leaves_val)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        scatter_add_leaf_particles_schedule,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        checking_once=("gather_idx",),
        box_values=box_arr,
        gather_idx=idx_arr,
        out=out_dev,
        accumulate=bool(accumulate),
    )
    attach_event(out_dev, evt)
    return out_dev, evt


def _chunk_offsets(
    queue: cl.CommandQueue, n_elems: int, transform_kind: str
) -> tuple[int, cla.Array]:
    """Partition ``0..n_elems`` into balanced block offsets for parallel device reductions."""
    n_total = int(n_elems)
    if n_total > (1 << 31) - 1:
        raise OverflowError(
            f"device reduction size {n_total} exceeds int32 CSR offset limit ({(1 << 31) - 1})"
        )
    max_blocks = 256 if transform_kind == "gpu" else 64
    n_blks = max(1, min(n_total, max_blocks))
    offsets_h = np.linspace(0, n_total, n_blks + 1, dtype=np.int64).astype(np.int32)
    return n_blks, cla.to_device(queue, offsets_h)


def copy_2d_contiguous(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Copy a 2D (e.g. Fortran-contiguous) device array into C-contiguous storage."""
    if not isinstance(src_dev, cla.Array) or src_dev.ndim != 2:
        raise ValueError("copy_2d_contiguous requires a 2D pyopencl.array.Array")
    nr, nc = int(src_dev.shape[0]), int(src_dev.shape[1])
    if out_dev is None:
        out_arr = cla.empty(
            queue, (nr, nc), dtype=src_dev.dtype, allocator=allocator
        )
    else:
        if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
            raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
        if out_dev.shape != (nr, nc):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(nr, nc)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, src_dev, out_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, nc, nr)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        copy_2d_contiguous_schedule,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        src=src_dev,
        out=out_arr,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def invert_permutation(
    queue: cl.CommandQueue,
    mapped_ids_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Invert a 1D device permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    src_arr = ensure_contiguous_device(queue, mapped_ids_dev, wait_for=wait_for)
    if src_arr.ndim != 1:
        raise ValueError(
            f"mapped_ids_dev must be 1D, got shape {src_arr.shape}"
        )
    out_arr = cla.empty(
        queue, (int(src_arr.size),), dtype=np.dtype(src_arr.dtype), allocator=allocator
    )
    events = collect_events(wait_for, src_arr, out_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        invert_permutation_schedule,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        mapped_ids=src_arr,
        inv_ids=out_arr,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def _run_block_count(
    sched_fn: Any,
    queue: cl.CommandQueue,
    ragged_arg: str,
    flat: cla.Array,
    *,
    transform: str,
    wait_for: Sequence[cl.Event] | None,
    extra_arrays: tuple[cla.Array, ...] = (),
    **kwargs: Any,
) -> int:
    """Run a ragged per-block ``int64`` reduction kernel and sum block counts on host."""
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    n_blks, offsets_dev = _chunk_offsets(queue, int(flat.size), transform_kind)
    block_counts = cla.empty(queue, (n_blks,), dtype=np.int64)
    events = collect_events(wait_for, flat, offsets_dev, block_counts, *extra_arrays)
    evt = _launch_with_wg_fallback(
        sched_fn,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        out=block_counts,
        **{ragged_arg: Rows(flat, offsets=offsets_dev)},
        **kwargs,
    )
    attach_event(block_counts, evt)
    return int(np.sum(block_counts.get(queue)))


def count_out_of_range(
    queue: cl.CommandQueue,
    values_dev: cla.Array,
    lo: int,
    hi: int,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> int:
    """Count integer entries in *values_dev* outside ``[lo, hi)`` on device."""
    arr = ensure_contiguous_device(queue, values_dev, wait_for=wait_for)
    if int(arr.size) == 0:
        return 0
    return _run_block_count(
        count_out_of_range_schedule,
        queue,
        "vals",
        arr.ravel(),
        transform=transform,
        wait_for=wait_for,
        lo=np.int64(lo),
        hi=np.int64(hi),
    )


def count_indexed_mismatch(
    queue: cl.CommandQueue,
    values_dev: cla.Array,
    indices_dev: cla.Array | np.ndarray,
    expected: int,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> int:
    """Count entries where ``values_dev[indices_dev[i]] != expected`` on device."""
    vals = ensure_contiguous_device(queue, values_dev, wait_for=wait_for).ravel()
    idxs = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for).ravel()
    if int(idxs.size) == 0:
        return 0
    return _run_block_count(
        count_indexed_mismatch_schedule,
        queue,
        "indices",
        idxs,
        transform=transform,
        wait_for=wait_for,
        extra_arrays=(vals,),
        values=vals,
        expected=np.int64(expected),
    )


def contains_nonfinite(
    queue: cl.CommandQueue,
    values_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> bool:
    """Return ``True`` if floating or complex *values_dev* contains NaN or Inf."""
    if int(values_dev.size) == 0 or values_dev.dtype.kind not in "fc":
        return False
    arr = ensure_contiguous_device(queue, values_dev, wait_for=wait_for)
    return (
        _run_block_count(
            count_nonfinite_schedule,
            queue,
            "vals",
            arr.ravel(),
            transform=transform,
            wait_for=wait_for,
            is_complex=bool(arr.dtype.kind == "c"),
        )
        > 0
    )


def modulo_int(
    queue: cl.CommandQueue,
    ids_dev: cla.Array,
    divisor: int,
    *,
    out_dtype: np.dtype | type = np.int32,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Compute elementwise remainder ``ids_dev % divisor`` on device."""
    divisor_int = int(divisor)
    if divisor_int <= 0:
        raise ValueError(f"divisor must be positive, got {divisor!r}")
    src_arr = ensure_contiguous_device(queue, ids_dev, wait_for=wait_for).ravel()
    n_val = int(src_arr.size)
    target_dtype = np.dtype(out_dtype)
    events = collect_events(wait_for, src_arr)
    if n_val == 0:
        out_empty = cla.empty(queue, (0,), dtype=target_dtype, allocator=allocator)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_empty, evt)
        return out_empty, evt

    src_dtype = np.dtype(src_arr.dtype)
    if src_dtype.kind not in "iu":
        raise TypeError(f"ids_dev must have integer dtype, got {src_dtype}")
    if divisor_int > int(np.iinfo(src_dtype).max):
        if divisor_int > int(np.iinfo(np.int64).max):
            raise ValueError(
                f"divisor {divisor_int} exceeds maximum supported int64 range"
            )
        if events:
            cl.enqueue_barrier(queue, wait_for=events)
        src_arr = src_arr.with_queue(queue).astype(np.int64, queue=queue)
        src_dtype = np.dtype(np.int64)
        events = collect_events(events, src_arr)

    divisor_scalar = src_dtype.type(divisor_int)
    work_arr = cla.empty(queue, (n_val,), dtype=src_dtype, allocator=allocator)
    events = collect_events(events, work_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        modulo_int_schedule,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        ids=src_arr,
        divisor=divisor_scalar,
        out=work_arr,
    )
    attach_event(work_arr, evt)
    if np.dtype(work_arr.dtype) != target_dtype:
        out_arr = work_arr.astype(target_dtype, queue=queue)
        evt = cl.enqueue_marker(queue, wait_for=collect_events([evt], out_arr) or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    return work_arr, evt


def expand_csr_row_ids(
    queue: cl.CommandQueue,
    starts_dev: cla.Array | np.ndarray,
    n_entries: int,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Expand CSR *starts_dev* of length ``n_rows + 1`` into per-entry row IDs on device."""
    starts_arr = ensure_contiguous_device(queue, starts_dev, wait_for=wait_for).ravel()
    n_rows_val = max(0, int(starts_arr.size) - 1)
    n_entries = int(n_entries)
    out_arr = cla.empty(queue, (n_entries,), dtype=np.int32, allocator=allocator)
    events = collect_events(wait_for, starts_arr, out_arr)
    if n_rows_val == 0 or n_entries == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    row_ids_dev = cla.arange(queue, n_rows_val, dtype=np.int32)
    events = collect_events(events, row_ids_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        expand_csr_row_ids_schedule,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        row_ids=row_ids_dev,
        out=Rows(out_arr, offsets=starts_arr),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def permute_leaf_dofs(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    local_perm_dev: cla.Array | np.ndarray,
    *,
    leaf_map_dev: cla.Array | np.ndarray | None = None,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Permute ``(n_leaves, n_q)`` leaf DOFs using a compact ``local_perm`` (and optional ``leaf_map``)."""
    src_arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
    if src_arr.ndim != 2:
        raise ValueError(
            f"src_dev must have shape (n_leaves, n_q), got {src_arr.shape}"
        )
    n_leaves_val, n_q_val = int(src_arr.shape[0]), int(src_arr.shape[1])
    local_arr = ensure_contiguous_device(
        queue, local_perm_dev, wait_for=wait_for
    ).ravel()
    if int(local_arr.size) != n_q_val:
        raise ValueError(
            f"local_perm_dev size {local_arr.size} does not match n_q={n_q_val}"
        )
    leaf_arr: cla.Array | None = None
    if leaf_map_dev is not None:
        leaf_arr = ensure_contiguous_device(
            queue, leaf_map_dev, wait_for=wait_for
        ).ravel()
        if int(leaf_arr.size) != n_leaves_val:
            raise ValueError(
                f"leaf_map_dev size {leaf_arr.size} does not match n_leaves={n_leaves_val}"
            )

    if out_dev is None:
        out_arr = cla.empty(
            queue, (n_leaves_val, n_q_val), dtype=src_arr.dtype, allocator=allocator
        )
    else:
        if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
            raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
        if out_dev.shape != (n_leaves_val, n_q_val):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_leaves_val, n_q_val)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, src_arr, local_arr, leaf_arr, out_arr)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_q_val, n_leaves_val)
        if transform_kind == "gpu"
        else (1, 1)
    )
    if leaf_arr is None:
        evt = _launch_with_wg_fallback(
            permute_leaf_local_schedule,
            queue,
            transform_kind,
            (inner_wg, outer_wg),
            (1, 1),
            wait_for=events,
            checking_once=("local_perm",),
            src=src_arr,
            local_perm=local_arr,
            out=out_arr,
        )
    else:
        evt = _launch_with_wg_fallback(
            permute_leaf_factored_schedule,
            queue,
            transform_kind,
            (inner_wg, outer_wg),
            (1, 1),
            wait_for=events,
            checking_once=("leaf_map", "local_perm"),
            src=src_arr,
            leaf_map=leaf_arr,
            local_perm=local_arr,
            out=out_arr,
        )
    attach_event(out_arr, evt)
    return out_arr, evt


@lru_cache(maxsize=32)
def per_box_absmax_schedule(
    transform_kind: str, tile_w: int = 16, n_sub: int = 4
) -> Schedule:
    """Build a checked OpenCL schedule for ``per_box_absmax_tiled_kernel``."""
    k = per_box_absmax_tiled_kernel.specialize(tile_w=int(tile_w), n_sub=int(n_sub))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .contract(k.tile_max, memory="local", pad=(0, 0, 1))
            .on_groups(k.bt, axis=0)
            .on_items(k.lane, k.bo, axis=0)
            .on_items(k.sub, k.sub_o, axis=1)
        )
    return (
        Schedule(k, target="opencl")
        .contract(k.tile_max, memory="private")
        .on_groups(k.bt, axis=0)
    )


@lru_cache(maxsize=32)
def per_box_quantize_fp16_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``per_box_quantize_fp16_kernel``."""
    k = per_box_quantize_fp16_kernel
    return parallel_2d(
        k, k.b, k.j, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=32)
def per_box_unpack_fp16_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``per_box_unpack_fp16_kernel``."""
    k = per_box_unpack_fp16_kernel.specialize(accumulate=bool(accumulate))
    return parallel_2d(
        k, k.b, k.j, transform_kind, wg_size, outer_wg_size, allow_auto=False
    )


@lru_cache(maxsize=32)
def gather_unpack_fp16_boxes_schedule(
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``gather_unpack_fp16_boxes_kernel``."""
    k = gather_unpack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return parallel_2d(
        k,
        k.i,
        k.j,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=k.c,
        allow_auto=False,
    )


def attach_transposed_2d_cache(
    queue: cl.CommandQueue,
    mat_dev: cla.Array,
    *,
    host_mat: np.ndarray | None = None,
) -> cla.Array:
    """Attach a precomputed C-contiguous transpose onto an immutable 2D matrix.

    Allows :func:`tensor_contract_nd` to skip per-call ``copy_2d_contiguous``
    allocations and transpose kernel launches when reusing static 1D operators.
    Callers must only use this on read-only matrices that are never mutated in
    place after attachment.
    """
    if not isinstance(mat_dev, cla.Array) or mat_dev.ndim != 2:
        raise ValueError("attach_transposed_2d_cache requires a 2D pyopencl Array")
    if host_mat is not None:
        t_dev = cla.to_device(
            queue,
            np.ascontiguousarray(np.asarray(host_mat, dtype=mat_dev.dtype).T),
        )
    else:
        t_dev, ev = copy_2d_contiguous(queue, mat_dev.T, transform="auto")
        attach_event(t_dev, ev)
    mat_dev._vol_cached_t_dev = t_dev  # type: ignore[attr-defined]
    return mat_dev


def per_box_pack_fp16(
    queue: cl.CommandQueue,
    x_dev: cla.Array | np.ndarray,
    *,
    out_bits_dev: cla.Array | None = None,
    scales_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cla.Array, cl.Event]:
    """Pack a device ``(n_boxes, *box_shape)`` array into per-box rescaled IEEE-754 binary16.

    Each box ``b`` is rescaled by ``scales[b] = max_j |x[b, j]|`` into ``[-1, 1]``
    before encoding to 2-byte ``uint16`` IEEE-754 binary16 bit patterns (matching
    ``np.float16.view(np.uint16)`` bit-for-bit), eliminating FP16 overflow and
    underflow for arbitrary finite input magnitudes.
    """
    x_arr = ensure_contiguous_device(queue, x_dev, wait_for=wait_for)
    if x_arr.ndim < 2:
        raise ValueError(
            f"x_dev must have shape (n_boxes, *box_shape) with ndim >= 2, "
            f"got {x_arr.shape}"
        )
    if np.dtype(x_arr.dtype) != np.dtype(np.float32):
        x_arr = x_arr.with_queue(queue).astype(np.float32, queue=queue)
    n_boxes = int(x_arr.shape[0])
    box_shape = tuple(int(s) for s in x_arr.shape[1:])
    n_elem = int(math.prod(box_shape))

    if out_bits_dev is None:
        bits_arr = cla.empty(
            queue, (n_boxes, *box_shape), dtype=np.uint16, allocator=allocator
        )
    else:
        if (
            not isinstance(out_bits_dev, cla.Array)
            or not out_bits_dev.flags.c_contiguous
            or np.dtype(out_bits_dev.dtype) != np.dtype(np.uint16)
            or out_bits_dev.shape != (n_boxes, *box_shape)
        ):
            raise ValueError(
                "out_bits_dev must be a C-contiguous uint16 pyopencl.array.Array "
                f"of shape {(n_boxes, *box_shape)}"
            )
        bits_arr = out_bits_dev

    if scales_dev is None:
        sc_arr = cla.empty(
            queue, (n_boxes,), dtype=np.float32, allocator=allocator
        )
    else:
        if (
            not isinstance(scales_dev, cla.Array)
            or not scales_dev.flags.c_contiguous
            or np.dtype(scales_dev.dtype) != np.dtype(np.float32)
            or scales_dev.shape != (n_boxes,)
        ):
            raise ValueError(
                "scales_dev must be a C-contiguous float32 pyopencl.array.Array "
                f"of shape {(n_boxes,)}"
            )
        sc_arr = scales_dev

    events = collect_events(wait_for, x_arr, bits_arr, sc_arr)
    if n_boxes == 0 or n_elem == 0:
        if n_boxes > 0:
            sc_arr.fill(np.float32(0.0), queue=queue)
            events.extend(getattr(sc_arr, "events", ()))
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(bits_arr, evt)
        attach_event(sc_arr, evt)
        return bits_arr, sc_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    x_2d = x_arr.reshape(n_boxes, n_elem)
    bits_2d = bits_arr.reshape(n_boxes, n_elem)

    if transform_kind == "gpu":
        sched_max = per_box_absmax_schedule("gpu", tile_w=16, n_sub=4)
        try:
            evt_max = sched_max.launch(
                queue, x=x_2d, scales=sc_arr, wait_for=events or None
            )
        except cl.RuntimeError:
            sched_max = per_box_absmax_schedule("cpu", tile_w=16, n_sub=4)
            evt_max = sched_max.launch(
                queue, x=x_2d, scales=sc_arr, wait_for=events or None
            )
        inner_wg, outer_wg = choose_gpu_2d_wg(queue, wg_size, n_elem, n_boxes)
    else:
        sched_max = per_box_absmax_schedule("cpu", tile_w=16, n_sub=4)
        evt_max = sched_max.launch(
            queue, x=x_2d, scales=sc_arr, wait_for=events or None
        )
        inner_wg, outer_wg = (1, 1)

    evt = _launch_with_wg_fallback(
        per_box_quantize_fp16_schedule,
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=[evt_max],
        x=x_2d,
        scales=sc_arr,
        out_bits=bits_2d,
    )
    attach_event(bits_arr, evt)
    attach_event(sc_arr, evt)
    return bits_arr, sc_arr, evt


def per_box_unpack_fp16(
    queue: cl.CommandQueue,
    in_bits_dev: cla.Array | np.ndarray,
    scales_dev: cla.Array | np.ndarray,
    *,
    out_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Unpack per-box rescaled IEEE-754 binary16 ``uint16`` storage to ``float32``."""
    bits_arr = ensure_contiguous_device(queue, in_bits_dev, wait_for=wait_for)
    if bits_arr.ndim < 2 or np.dtype(bits_arr.dtype) != np.dtype(np.uint16):
        raise ValueError(
            "in_bits_dev must be a uint16 array with shape (n_boxes, *box_shape), "
            f"got dtype={bits_arr.dtype}, shape={bits_arr.shape}"
        )
    sc_arr = ensure_contiguous_device(queue, scales_dev, wait_for=wait_for).ravel()
    n_boxes = int(bits_arr.shape[0])
    box_shape = tuple(int(s) for s in bits_arr.shape[1:])
    n_elem = int(math.prod(box_shape))
    if int(sc_arr.size) != n_boxes:
        raise ValueError(
            f"scales_dev size {sc_arr.size} does not match n_boxes={n_boxes}"
        )
    if np.dtype(sc_arr.dtype) != np.dtype(np.float32):
        sc_arr = sc_arr.with_queue(queue).astype(np.float32, queue=queue)

    if out_dev is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out_dev")
        out_arr = cla.empty(
            queue, (n_boxes, *box_shape), dtype=np.float32, allocator=allocator
        )
    else:
        if (
            not isinstance(out_dev, cla.Array)
            or not out_dev.flags.c_contiguous
            or np.dtype(out_dev.dtype) != np.dtype(np.float32)
            or out_dev.shape != (n_boxes, *box_shape)
        ):
            raise ValueError(
                "out_dev must be a C-contiguous float32 pyopencl.array.Array "
                f"of shape {(n_boxes, *box_shape)}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, bits_arr, sc_arr, out_arr)
    if n_boxes == 0 or n_elem == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_elem, n_boxes)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        lambda tk, iwg, owg: per_box_unpack_fp16_schedule(
            tk, iwg, owg, accumulate=accumulate
        ),
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        in_bits=bits_arr.reshape(n_boxes, n_elem),
        scales=sc_arr,
        y=out_arr.reshape(n_boxes, n_elem),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def gather_unpack_fp16_boxes(
    queue: cl.CommandQueue,
    in_bits_dev: cla.Array,
    scales_dev: cla.Array,
    indices_dev: cla.Array | np.ndarray,
    *,
    out_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``.

    Gathers boxes selected by *indices_dev* directly from ``in_bits_dev`` of
    shape ``(n_src, n_ch, *box_shape)`` (``uint16``) and ``scales_dev`` of shape
    ``(n_src, n_ch)`` (``float32``), eliminating the intermediate gathered
    ``bits``/``scales`` allocations and two extra kernel launches per chunk.
    """
    if (
        not isinstance(in_bits_dev, cla.Array)
        or not in_bits_dev.flags.c_contiguous
        or np.dtype(in_bits_dev.dtype) != np.dtype(np.uint16)
        or in_bits_dev.ndim < 3
    ):
        raise ValueError(
            "in_bits_dev must be a C-contiguous uint16 pyopencl Array of shape "
            "(n_src, n_ch, *box_shape)"
        )
    if (
        not isinstance(scales_dev, cla.Array)
        or not scales_dev.flags.c_contiguous
        or np.dtype(scales_dev.dtype) != np.dtype(np.float32)
        or scales_dev.shape != in_bits_dev.shape[:2]
    ):
        raise ValueError(
            "scales_dev must be a C-contiguous float32 pyopencl Array of shape "
            f"{in_bits_dev.shape[:2]}"
        )
    idx_arr = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for).ravel()
    if idx_arr.dtype != np.int32:
        idx_arr = idx_arr.astype(np.int32, queue=queue)

    n_src_val = int(in_bits_dev.shape[0])
    n_ch_val = int(in_bits_dev.shape[1])
    box_shape = tuple(int(s) for s in in_bits_dev.shape[2:])
    n_elem = int(math.prod(box_shape))
    n_sel_val = int(idx_arr.size)
    out_shape = (n_sel_val, n_ch_val, *box_shape)

    if out_dev is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out_dev")
        out_arr = cla.empty(
            queue, out_shape, dtype=np.float32, allocator=allocator
        )
    else:
        if (
            not isinstance(out_dev, cla.Array)
            or not out_dev.flags.c_contiguous
            or np.dtype(out_dev.dtype) != np.dtype(np.float32)
            or out_dev.shape != out_shape
        ):
            raise ValueError(
                "out_dev must be a C-contiguous float32 pyopencl Array of shape "
                f"{out_shape}"
            )
        out_arr = out_dev

    events = collect_events(wait_for, in_bits_dev, scales_dev, idx_arr, out_arr)
    if n_sel_val == 0 or n_ch_val == 0 or n_elem == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    inner_wg, outer_wg = (
        choose_gpu_2d_wg(queue, wg_size, n_elem, n_sel_val)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        lambda tk, iwg, owg: gather_unpack_fp16_boxes_schedule(
            tk, iwg, owg, accumulate=accumulate
        ),
        queue,
        transform_kind,
        (inner_wg, outer_wg),
        (1, 1),
        wait_for=events,
        checking_once=("indices",),
        in_bits=in_bits_dev.reshape(n_src_val, n_ch_val, n_elem),
        scales=scales_dev,
        indices=idx_arr,
        y=out_arr.reshape(n_sel_val, n_ch_val, n_elem),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


# }}}
