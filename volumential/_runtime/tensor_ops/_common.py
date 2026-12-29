# SPDX-License-Identifier: MIT
"""Shared Loopty symbolic dimensions, device limits, and chunking helpers."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Dim, DType, Int, Ragged, Real, dims, let
from loopty.math import bit_and, exp2, real, rshift, where

from volumential._runtime.device import cl, cla


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _pkg_attr(name: str, default: Any) -> Any:
    """Resolve *name* on the parent ``tensor_ops`` package for monkeypatch parity."""
    pkg = sys.modules.get(__package__ or "")
    return getattr(pkg, name, default) if pkg is not None else default


T_any = DType("T_any", default=Real)


T_int = DType("T_int", default=Int, kind="integer")


T_x = DType("T_x", default=Real, kind="inexact")


T_mat = DType("T_mat", default=Real, kind="inexact")


T_work = DType("T_work", default=Real, kind="inexact")


T_out = DType("T_out", default=Real, kind="inexact")


T_w = DType("T_w", default=Real, kind="inexact")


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


#: Portable cap (bytes) on per-thread private 1D staging in fused 3D GPU kernels.
_DEFAULT_PRIVATE_SLICE_CAP = 512


#: Maximum signed 32-bit flat element count safe for ``Const[int]``-stride kernels
#: and Loopty's 32-bit ``*_offset`` parameter; larger batches are chunked with
#: zero-copy 64-bit OpenCL sub-buffers (or fall back to 64-bit ``contract_axis``).
_MAX_I32_ELEMS: int = (1 << 31) - 1


def _compute_aligned_chunk_boxes(
    batch_size: int,
    in_row_elems: int,
    out_row_elems: int,
    in_itemsize: int,
    out_itemsize: int,
    align_bytes: int,
    *,
    max_elems: int | None = None,
    min_multiple: int = 1,
) -> int | None:
    """Choose largest batch chunk size aligned for 64-bit OpenCL sub-buffers.

    Guarantees both ``chunk * in_row_elems <= max_elems`` and
    ``chunk * out_row_elems <= max_elems`` while keeping both byte offsets
    aligned to *align_bytes* (OpenCL ``CL_DEVICE_MEM_BASE_ADDR_ALIGN / 8``).
    Returns ``None`` if no aligned positive chunk fits within *max_elems*.
    """
    limit = (
        int(_pkg_attr("_MAX_I32_ELEMS", _MAX_I32_ELEMS))
        if max_elems is None
        else int(max_elems)
    )
    row_max = max(int(in_row_elems), int(out_row_elems), 1)
    max_boxes = limit // row_max
    if max_boxes < 1 or int(batch_size) < 1:
        return None
    align = max(1, int(align_bytes))
    in_row_bytes = max(1, int(in_row_elems) * int(in_itemsize))
    out_row_bytes = max(1, int(out_row_elems) * int(out_itemsize))
    step_in = align // math.gcd(align, in_row_bytes)
    step_out = align // math.gcd(align, out_row_bytes)
    step = math.lcm(step_in, step_out, max(1, int(min_multiple)))
    chunk = (max_boxes // step) * step
    if chunk < step:
        return None
    return min(chunk, int(batch_size))


def _sub_buffer_chunk_view(
    queue: cl.CommandQueue,
    arr: pyopencl.array.Array,
    box_start: int,
    box_count: int,
    row_shape: tuple[int, ...],
) -> pyopencl.array.Array | None:
    """Create a zero-copy ``offset == 0`` OpenCL sub-buffer view at 64-bit offset."""
    row_elems = int(math.prod(row_shape)) if row_shape else 1
    itemsize = int(arr.dtype.itemsize)
    base_offset = int(getattr(arr, "offset", 0))
    byte_offset = base_offset + int(box_start) * row_elems * itemsize
    byte_size = int(box_count) * row_elems * itemsize
    if byte_offset == 0 and byte_size == int(arr.nbytes) and base_offset == 0:
        return arr.reshape((int(box_count), *row_shape))
    get_sub = getattr(arr.base_data, "get_sub_region", None)
    if get_sub is None:
        return None
    try:
        sub_buf = get_sub(byte_offset, byte_size)
    except cl.Error:
        return None
    view = cla.Array(queue, (int(box_count), *row_shape), arr.dtype, data=sub_buf)
    for ev in getattr(arr, "events", ()):
        view.add_event(ev)
    return view


def _is_complex_dtype(dtype: np.dtype) -> bool:
    """Return ``True`` if *dtype* is a complex floating-point dtype."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))


def _prev_pow2(val: int) -> int:
    """Return the largest power of two ``<= val`` (at least 1)."""
    if val <= 1:
        return 1
    return 1 << (val.bit_length() - 1)


def _query_device_wg_limits(
    cl_device: Any, default_max_wg: int, n_axes: int
) -> tuple[int, ...]:
    """Return ``(max_wg, max_l0, ...)`` clamped to *cl_device* limits."""
    defaults = (default_max_wg, default_max_wg, default_max_wg, 64)[: n_axes + 1]
    if cl_device is None:
        return defaults
    raw_wg = getattr(cl_device, "max_work_group_size", None)
    dev_max_wg = (
        int(raw_wg)
        if isinstance(raw_wg, int) and not isinstance(raw_wg, bool) and raw_wg >= 1
        else default_max_wg
    )
    max_wg = min(default_max_wg, dev_max_wg)
    axis_caps = [min(max_wg, defaults[i + 1]) for i in range(n_axes)]
    raw_items = getattr(cl_device, "max_work_item_sizes", None)
    if isinstance(raw_items, Sequence) and not isinstance(raw_items, str | bytes):
        for ax in range(n_axes):
            if ax < len(raw_items):
                v = raw_items[ax]
                if isinstance(v, int) and v >= 1:
                    axis_caps[ax] = min(max_wg, int(v))
            elif ax > 0:
                axis_caps[ax] = 1
    return (max_wg, *axis_caps)


def _device_wg_limits(cl_device: Any) -> tuple[int, int, int]:
    """Return portable ``(max_wg, max_l0, max_l1)`` clamped to *cl_device* limits."""
    a, b, c = _query_device_wg_limits(cl_device, _DEFAULT_GPU_MAX_WG, 2)
    return (a, b, c)


def _device_3d_box_wg_limits(cl_device: Any) -> tuple[int, int, int, int]:
    """Return ``(max_wg, max_l0, max_l1, max_l2)`` for 1-WG-per-box 3D kernels."""
    a, b, c, d = _query_device_wg_limits(cl_device, _DEFAULT_3D_BOX_MAX_WG, 3)
    return (a, b, c, d)


def _local_mem_budget_bytes(
    cl_device: Any, explicit_budget: int | None = None
) -> int:
    """Return ``__local`` scratchpad byte cap ``<= min(32 KiB, local_mem // 2)``."""
    if explicit_budget is not None:
        return max(0, int(explicit_budget))
    if cl_device is not None:
        raw = getattr(cl_device, "local_mem_size", None)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return min(_DEFAULT_LOCAL_MEM_CAP, raw // 2)
    return _DEFAULT_LOCAL_MEM_CAP


def _contract_axis_flops(
    in_axes: Sequence[int], out_axes: Sequence[int]
) -> tuple[int, int]:
    """Return ``(fwd_flops, rev_flops)`` for 2D or 3D separable contractions."""
    if len(in_axes) == 2:
        i0, i1 = int(in_axes[0]), int(in_axes[1])
        o0, o1 = int(out_axes[0]), int(out_axes[1])
        return o0 * i0 * i1 + o0 * o1 * i1, i0 * i1 * o1 + o0 * i0 * o1
    i0, i1, i2 = int(in_axes[0]), int(in_axes[1]), int(in_axes[2])
    o0, o1, o2 = int(out_axes[0]), int(out_axes[1]), int(out_axes[2])
    return (
        o0 * i0 * i1 * i2 + o0 * o1 * i1 * i2 + o0 * o1 * o2 * i2,
        i0 * i1 * o2 * i2 + i0 * o1 * o2 * i1 + o0 * o1 * o2 * i0,
    )


def _choose_contract_order(in_axes: Sequence[int], out_axes: Sequence[int]) -> str:
    """Choose ``'fwd'`` or ``'rev'`` contraction order minimizing FLOPs/scratch."""
    ndim = len(in_axes)
    if ndim not in (2, 3):
        return "fwd"
    fwd_flops, rev_flops = _contract_axis_flops(in_axes, out_axes)
    if ndim == 2:
        fwd_cost = (int(out_axes[0]) * int(in_axes[1]), fwd_flops)
        rev_cost = (int(in_axes[0]) * int(out_axes[1]), rev_flops)
        return "rev" if rev_cost < fwd_cost else "fwd"
    if rev_flops != fwd_flops:
        return "rev" if rev_flops < fwd_flops else "fwd"
    i0, i1, i2 = int(in_axes[0]), int(in_axes[1]), int(in_axes[2])
    o0, o2 = int(out_axes[0]), int(out_axes[2])
    return "rev" if (i0 * i1 * o2) <= (o0 * i1 * i2) else "fwd"


def _choose_multistage_contract_order(
    in_axes: Sequence[int], out_axes: Sequence[int]
) -> str:
    """Choose ``'fwd'`` or ``'rev'`` order for multi-stage :func:`contract_axis`."""
    ndim = len(in_axes)
    if ndim not in (2, 3):
        return "fwd"
    fwd_flops, rev_flops = _contract_axis_flops(in_axes, out_axes)
    if rev_flops != fwd_flops:
        return "rev" if rev_flops < fwd_flops else "fwd"
    if ndim == 2:
        return "fwd" if int(out_axes[0]) <= int(in_axes[0]) else "rev"
    return (
        "fwd"
        if (int(out_axes[0]) * int(out_axes[1]))
        <= (int(in_axes[0]) * int(in_axes[1]))
        else "rev"
    )


def _maybe_real(val, take_real):
    """Pure tracing helper returning ``real(val)`` when *take_real* is true."""
    return real(val) if take_real else val


def _decode_fp16_bits(bits, scale):
    """Pure tracing helper decoding IEEE-754 binary16 ``uint16`` bits."""
    sign = rshift(bits, np.uint16(15))
    exp_u = let(bit_and(rshift(bits, np.uint16(10)), np.uint16(31)))
    mant_u = bit_and(bits, np.uint16(1023))
    mag = where(
        exp_u > np.uint16(0),
        (np.float32(1.0) + mant_u * np.float32(1.0 / 1024.0))
        * exp2(exp_u - np.float32(15.0)),
        mant_u * np.float32(1.0 / 16777216.0),
    )
    signed_s = where(sign != np.uint16(0), np.float32(0.0) - scale, scale)
    return mag * signed_s
