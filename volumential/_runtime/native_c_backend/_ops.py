# SPDX-License-Identifier: MIT
"""Layer-0 Native-C gather/scatter, FP16 rescale/unpack, copy, and zero ops."""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, dims, kernel

from volumential._runtime.native_c_backend._bound_calls import (
    DIRECT_CALLS,
    DirectCalls,
    _same_arguments,
    temporary_for,
)
from volumential._runtime.native_c_backend._compiler import (
    NativeCKernel,
    _cached_kernel,
    compile_native_c_kernel,
)
from volumential._runtime.native_c_backend._contraction import _prepare_out
from volumential._runtime.tensor_ops import (
    _is_complex_dtype,
    copy_2d_contiguous_kernel,
    gather_boxes_kernel,
    gather_leaf_particles_kernel,
    gather_leaf_particles_weighted_kernel,
    gather_unpack_fp16_boxes_kernel,
    per_box_quantize_fp16_kernel,
    per_box_unpack_fp16_kernel,
    scatter_add_leaf_particles_kernel,
    scatter_boxes_kernel,
    transpose_2d_kernel,
)


def _gather_boxes_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        dt = np.dtype(val_dt_str)
        k = gather_boxes_kernel.specialize(T_any=dt)
        use_simd = not _is_complex_dtype(dt)
        return compile_native_c_kernel(
            k,
            lambda s: (
                s.parallel(k.out.i).simd(k.out.s)
                if use_simd
                else s.parallel(k.out.i)
            ).with_host_isa(),
        )

    return _cached_kernel(("_gather_boxes", val_dt_str), _build)


def gather_boxes_native_c(
    src: np.ndarray, indices: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Gather indexed boxes ``out[i, ...] = src[indices[i], ...]`` in Native-C."""
    src_arr = np.ascontiguousarray(src)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    n_src, tail_shape = int(src_arr.shape[0]), src_arr.shape[1:]
    n_sel = int(idx_arr.shape[0])
    stride = int(np.prod(tail_shape)) if tail_shape else 1
    out_arr = _prepare_out(
        out, (n_sel, *tail_shape), src_arr.dtype, check_dtype=False
    )
    if n_sel > 0 and stride > 0:
        _gather_boxes_native_c_kernel(src_arr.dtype.str)(
            stride=stride,
            src=src_arr.reshape(n_src, stride),
            indices=idx_arr,
            out=out_arr.reshape(n_sel, stride),
        )
    return out_arr


def _scatter_boxes_native_c_kernel(
    val_dt_str: str, accumulate: bool
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        dt = np.dtype(val_dt_str)
        k = scatter_boxes_kernel.specialize(T_any=dt, accumulate=bool(accumulate))
        use_simd = not _is_complex_dtype(dt)
        return compile_native_c_kernel(
            k,
            lambda s: (
                s.parallel(k.i).simd(k.s) if use_simd else s.parallel(k.i)
            ).with_host_isa(),
        )

    return _cached_kernel(("_scatter_boxes", val_dt_str, bool(accumulate)), _build)


def scatter_boxes_native_c(
    src: np.ndarray,
    indices: np.ndarray,
    dst: np.ndarray,
    *,
    accumulate: bool = False,
) -> np.ndarray:
    """Scatter (or add) indexed boxes ``dst[indices[i], ...] (+)= src[i, ...]``."""
    src_arr = np.ascontiguousarray(src, dtype=dst.dtype)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    if not dst.flags.c_contiguous:
        raise ValueError("dst must be C-contiguous")
    n_sel, n_dst = int(idx_arr.shape[0]), int(dst.shape[0])
    stride = int(np.prod(dst.shape[1:])) if dst.ndim > 1 else 1
    if n_sel > 0 and stride > 0:
        _scatter_boxes_native_c_kernel(dst.dtype.str, bool(accumulate))(
            stride=stride,
            src=src_arr.reshape(n_sel, stride),
            indices=idx_arr,
            out=dst.reshape(n_dst, stride),
        )
    return dst


def _gather_leaf_particles_native_c_kernel(
    val_dt_str: str, weighted: bool, w_dt_str: str, out_dt_str: str
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = (
            gather_leaf_particles_weighted_kernel.specialize(
                T_x=np.dtype(val_dt_str),
                T_w=np.dtype(w_dt_str),
                T_out=np.dtype(out_dt_str),
            )
            if weighted
            else gather_leaf_particles_kernel.specialize(
                T_x=np.dtype(val_dt_str), T_out=np.dtype(out_dt_str)
            )
        )
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.leaf).with_host_isa()
        )

    return _cached_kernel(
        ("_gather_leaf_particles", val_dt_str, bool(weighted), w_dt_str, out_dt_str),
        _build,
    )


def gather_leaf_particles_native_c(
    src: np.ndarray,
    gather_idx: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Gather (and optionally weight) tree-ordered leaf particles."""
    src_arr = np.ascontiguousarray(src)
    gidx = np.ascontiguousarray(gather_idx)
    w_arr = np.ascontiguousarray(weights) if weights is not None else None
    n_ch, n_leaves, n_q = (
        int(src_arr.shape[0]),
        int(gidx.shape[0]),
        int(gidx.shape[1]),
    )
    default_dt = (
        np.result_type(src_arr.dtype, w_arr.dtype)
        if w_arr is not None
        else src_arr.dtype
    )
    out_arr = _prepare_out(out, (n_leaves, n_ch, n_q), default_dt, check_dtype=False)
    if out_arr.size == 0:
        return out_arr
    n_pts_val = int(src_arr.shape[1])
    if w_arr is not None:
        _gather_leaf_particles_native_c_kernel(
            src_arr.dtype.str, True, w_arr.dtype.str, out_arr.dtype.str
        )(
            n_ch=n_ch,
            n_pts=n_pts_val,
            n_q=n_q,
            values=src_arr,
            weights=w_arr,
            gather_idx=gidx,
            out=out_arr,
        )
    else:
        _gather_leaf_particles_native_c_kernel(
            src_arr.dtype.str, False, "", out_arr.dtype.str
        )(
            n_ch=n_ch,
            n_pts=n_pts_val,
            n_q=n_q,
            values=src_arr,
            gather_idx=gidx,
            out=out_arr,
        )
    return out_arr


def _scatter_add_leaf_particles_native_c_kernel(
    val_dt_str: str, accumulate: bool
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        dt = np.dtype(val_dt_str)
        k = scatter_add_leaf_particles_kernel.specialize(
            T_x=dt, T_out=dt, accumulate=bool(accumulate)
        )
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.leaf).with_host_isa()
        )

    return _cached_kernel(
        ("_scatter_add_leaf_particles", val_dt_str, bool(accumulate)), _build
    )


def scatter_add_leaf_particles_native_c(
    leaf_vals: np.ndarray,
    gather_idx: np.ndarray,
    out: np.ndarray,
    *,
    accumulate: bool = True,
) -> np.ndarray:
    """Scatter (or add) leaf values ``(n_leaves, n_ch, n_q)`` to tree-order *out*."""
    lv_arr = np.ascontiguousarray(leaf_vals, dtype=out.dtype)
    gidx = np.ascontiguousarray(gather_idx)
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if lv_arr.size > 0:
        _scatter_add_leaf_particles_native_c_kernel(out.dtype.str, bool(accumulate))(
            n_ch=int(lv_arr.shape[1]),
            n_pts=int(out.shape[1]),
            n_q=int(lv_arr.shape[2]),
            box_values=lv_arr,
            gather_idx=gidx,
            out=out,
        )
    return out


def _per_box_quantize_fp16_native_c_kernel() -> NativeCKernel:
    k = per_box_quantize_fp16_kernel
    return _cached_kernel(
        ("_per_box_quantize_fp16",),
        lambda: compile_native_c_kernel(
            k, lambda s: s.parallel(k.out_bits.b).with_host_isa()
        ),
    )


def _per_box_unpack_fp16_native_c_kernel(accumulate: bool) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = per_box_unpack_fp16_kernel.specialize(accumulate=bool(accumulate))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.y.b).with_host_isa()
        )

    return _cached_kernel(("_per_box_unpack_fp16", bool(accumulate)), _build)


def _gather_unpack_fp16_boxes_native_c_kernel(accumulate: bool) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = gather_unpack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.y.i).with_host_isa()
        )

    return _cached_kernel(("_gather_unpack_fp16_boxes", bool(accumulate)), _build)


def _row_max_abs(x: np.ndarray, out: np.ndarray) -> None:
    np.max(np.abs(x), axis=1, out=out)


def per_box_rescale_native_c(
    x: np.ndarray, *, temporary: bool = False, calls: DirectCalls = DIRECT_CALLS
) -> tuple[np.ndarray, np.ndarray]:
    """Encode 2D ``(nb, n_q)`` floats into per-box binary16 ``uint16`` + scales."""
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    if not _same_arguments(x, x_f32):
        calls.do_not_keep()
    if x_f32.ndim != 2:
        raise ValueError(f"x must be 2D (nb, n_q), got shape {x_f32.shape}")
    nb_val, nq_val = x_f32.shape
    if temporary:
        scales = temporary_for("scales", x_f32, (nb_val,), np.float32)
        bits = temporary_for("bits", x_f32, (nb_val, nq_val), np.uint16)
    else:
        scales = np.empty((nb_val,), dtype=np.float32)
        bits = np.empty((nb_val, nq_val), dtype=np.uint16)
    if nq_val > 0:
        calls.do(_row_max_abs, x_f32, scales)
    else:
        calls.zero(scales)
    if bits.size > 0:
        calls.on(_per_box_quantize_fp16_native_c_kernel())(
            n_q=nq_val, x=x_f32, scales=scales, out_bits=bits
        )
    return bits, scales


def per_box_unscale_native_c(
    bits: np.ndarray,
    scales: np.ndarray,
    *,
    out: np.ndarray | None = None,
    accumulate: bool = False,
) -> np.ndarray:
    """Decode per-box binary16 ``uint16`` bits + scales into ``float32``."""
    b_arr = np.ascontiguousarray(bits, dtype=np.uint16)
    s_arr = np.ascontiguousarray(scales, dtype=np.float32)
    out_arr = _prepare_out(out, b_arr.shape, np.float32, accumulate=accumulate)
    if out_arr.size > 0:
        _per_box_unpack_fp16_native_c_kernel(bool(accumulate))(
            n_q=int(b_arr.shape[1]), in_bits=b_arr, scales=s_arr, y=out_arr
        )
    return out_arr


def gather_unpack_fp16_boxes_native_c(
    in_bits: np.ndarray,
    scales: np.ndarray,
    indices: np.ndarray,
    *,
    out: np.ndarray | None = None,
    accumulate: bool = False,
) -> np.ndarray:
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``."""
    b_arr = np.ascontiguousarray(in_bits, dtype=np.uint16)
    s_arr = np.ascontiguousarray(scales, dtype=np.float32)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    n_sel, n_ch, n_q = (
        int(idx_arr.shape[0]),
        int(b_arr.shape[1]),
        int(b_arr.shape[2]),
    )
    out_arr = _prepare_out(
        out, (n_sel, n_ch, n_q), np.float32, accumulate=accumulate
    )
    if out_arr.size > 0:
        _gather_unpack_fp16_boxes_native_c_kernel(bool(accumulate))(
            n_ch=n_ch,
            n_q=n_q,
            in_bits=b_arr,
            scales=s_arr,
            indices=idx_arr,
            y=out_arr,
        )
    return out_arr


def _copy_2d_contiguous_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = copy_2d_contiguous_kernel.specialize(T_any=np.dtype(val_dt_str))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.i).with_host_isa()
        )

    return _cached_kernel(("_copy_2d_contiguous", val_dt_str), _build)


def copy_2d_contiguous_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Copy a 2D array into a C-contiguous output buffer using Native-C."""
    src_arr = np.ascontiguousarray(src)
    out_arr = _prepare_out(out, src_arr.shape, src_arr.dtype)
    if out_arr.size > 0:
        _copy_2d_contiguous_native_c_kernel(src_arr.dtype.str)(
            ncols=int(src_arr.shape[1]), src=src_arr, out=out_arr
        )
    return out_arr


def _transpose_2d_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = transpose_2d_kernel.specialize(T_mat=np.dtype(val_dt_str))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.dst.j).with_host_isa()
        )

    return _cached_kernel(("_transpose_2d", val_dt_str), _build)


def transpose_2d_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Transpose a 2D factor matrix ``dst[j, i] = src[i, j]`` using Native-C."""
    src_arr = np.ascontiguousarray(src)
    nrows_val, ncols_val = src_arr.shape
    out_arr = _prepare_out(out, (ncols_val, nrows_val), src_arr.dtype)
    if out_arr.size > 0:
        _transpose_2d_native_c_kernel(src_arr.dtype.str)(src=src_arr, dst=out_arr)
    return out_arr


_n_zero, _n_ch_g, _n_src_g, _n_out_g = dims("n_zero n_ch_g n_src_g n_out_g")
_T_gather = DType("T_gather")


@kernel
def zero_u64_kernel(
    out: Arr[Fin[_n_zero], np.uint64],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
):
    """Zero a 1D ``uint64`` buffer in parallel."""
    for i in out.dom:
        out[i] = 0


@kernel
def gather_channels_1d_kernel(
    src: Arr[Fin[_n_ch_g], Fin[_n_src_g], _T_gather],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
    indices: Arr[Fin[_n_out_g], Fin[_n_src_g]],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
    out: Arr[Fin[_n_ch_g], Fin[_n_out_g], _T_gather],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
):
    """Gather channel-major 1D entries ``out[c, i] = src[c, indices[i]]``."""
    for c in out.dom:
        for i in out.dom[c]:
            out[c, i] = src[c, indices[i]]


def _zero_u64_native_c_kernel() -> NativeCKernel:
    k = zero_u64_kernel
    return _cached_kernel(
        ("_zero_u64",),
        lambda: compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.i).with_host_isa()
        ),
    )


#: Arrays from this size on are cleared by all threads.
_PARALLEL_ZERO_BYTES: int = 65536


def _whole_u64(arr: np.ndarray) -> bool:
    """Whether *arr* is one block of 8-byte words."""
    return arr.flags.c_contiguous and arr.nbytes % 8 == 0


def zero_array_native_c(arr: np.ndarray) -> np.ndarray:
    """Zero any C-contiguous host ndarray in parallel using OpenMP + SIMD."""
    if arr.size == 0:
        return arr
    if arr.nbytes < _PARALLEL_ZERO_BYTES or not arr.flags.c_contiguous:
        arr.fill(0)
        return arr
    byte_view = arr.view(np.uint8).ravel()
    n_u64 = byte_view.size // 8
    if n_u64 > 0:
        _zero_u64_native_c_kernel()(out=byte_view[: n_u64 * 8].view(np.uint64))
    rem = byte_view.size - n_u64 * 8
    if rem > 0:
        byte_view[n_u64 * 8 :] = 0
    return arr


def _gather_channels_1d_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = gather_channels_1d_kernel.specialize(T_gather=np.dtype(val_dt_str))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.i).with_host_isa()
        )

    return _cached_kernel(("_gather_channels_1d", val_dt_str), _build)


def gather_channels_1d_native_c(
    src: np.ndarray, indices: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Parallel gather ``out[c, i] = src[c, indices[i]]`` on host arrays."""
    src_arr = np.ascontiguousarray(src)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    out_arr = _prepare_out(
        out, (int(src_arr.shape[0]), int(idx_arr.shape[0])), src_arr.dtype
    )
    if out_arr.size > 0:
        _gather_channels_1d_native_c_kernel(src_arr.dtype.str)(
            src=src_arr, indices=idx_arr, out=out_arr
        )
    return out_arr
