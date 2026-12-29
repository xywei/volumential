# SPDX-License-Identifier: MIT
"""Reusable device Blelloch exclusive scan and 8-bit radix sort."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential._runtime.device import (
    resolve_transform_kind,
    to_device,
    to_host,
)
from volumential._runtime.device_traversal._backend import (
    _RADIX_BINS,
    _RADIX_BITS,
    _RADIX_BLOCK_SIZE_CPU,
    _RADIX_BLOCK_SIZE_GPU,
    _SCAN_BLOCK_SIZE,
    DeviceBackend,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._schedules import (
    _launch_ocl_schedule,
    _radix_hist_c,
    _radix_hist_ocl,
    _radix_pos_c,
    _radix_pos_ocl,
    _radix_scatter_c,
    _radix_scatter_ocl,
    _scan_add_c,
    _scan_add_ocl,
    _scan_blocks_c,
    _scan_blocks_ocl,
)
from volumential._runtime.schedule import select_1d_schedule


def _device_exclusive_scan_ocl_buf(
    inp_dev: Any,
    queue: Any,
    *,
    transform: str = "auto",
) -> tuple[Any, int]:
    """Run hierarchical Blelloch exclusive scan on an OpenCL int32 device array."""
    import pyopencl.array as cla

    n = int(inp_dev.shape[0])
    if n == 0:
        return cla.empty(queue, (0,), dtype=np.int32), 0
    kind, wg = resolve_transform_kind(queue, transform)
    bs = _SCAN_BLOCK_SIZE
    n_blocks = (n + bs - 1) // bs
    out_dev = cla.empty(queue, (n,), dtype=np.int32)
    sums_dev = cla.empty(queue, (n_blocks,), dtype=np.int32)
    sched_blk = _scan_blocks_ocl(bs, kind, wg)
    sched_blk.launch(
        queue,
        inp=inp_dev,
        out=out_dev,
        block_sums=sums_dev,
        blk_len=bs,
    )
    if n_blocks == 1:
        total = int(to_host(queue, sums_dev)[0])
        return out_dev, total
    scanned_sums, total = _device_exclusive_scan_ocl_buf(
        sums_dev, queue, transform=transform
    )
    sched_add = _scan_add_ocl(bs, kind, wg)
    sched_add.launch(queue, data=out_dev, block_offsets=scanned_sums)
    return out_dev, total

def _device_exclusive_scan_c(inp: np.ndarray) -> tuple[np.ndarray, int]:
    """Run hierarchical Blelloch exclusive scan on host via Native-C OpenMP."""
    arr = np.ascontiguousarray(inp, dtype=np.int32)
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    bs = _SCAN_BLOCK_SIZE
    n_blocks = (n + bs - 1) // bs
    out = np.empty(n, dtype=np.int32)
    sums = np.empty(n_blocks, dtype=np.int32)
    _scan_blocks_c(bs)(inp=arr, out=out, block_sums=sums, blk_len=bs)
    if n_blocks == 1:
        return out, int(sums[0])
    scanned_sums, total = _device_exclusive_scan_c(sums)
    _scan_add_c(bs)(data=out, block_offsets=scanned_sums)
    return out, total

def device_exclusive_scan(
    values: np.ndarray,
    *,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, int]:
    """Compute exclusive prefix sum ``(offsets, total)`` on device (int32).

    Uses ``loopty.exclusive_scan`` if available upstream, otherwise executes
    our verified hierarchical Blelloch exclusive scan Loopty ``@kernel``s on
    Native-C OpenMP (``backend="loopty-c"``) or OpenCL (``backend="opencl"``).
    """
    arr = np.ascontiguousarray(values, dtype=np.int32)
    n = int(arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32), 0
    resolved = resolve_device_backend(backend, queue=queue)
    if resolved == "opencl":
        assert queue is not None
        out_dev, total = _device_exclusive_scan_ocl_buf(
            to_device(queue, arr), queue, transform=transform
        )
        return to_host(queue, out_dev).astype(np.int32, copy=False), total
    if resolved == "loopty-c":
        return _device_exclusive_scan_c(arr)
    out = np.empty(n, dtype=np.int32)
    out[0] = 0
    if n > 1:
        np.cumsum(arr[:-1], out=out[1:], dtype=np.int64)
    total = int(out[-1]) + int(arr[-1])
    return out, total

def _device_radix_sort_ocl_bufs(
    keys_dev: Any,
    vals_dev: Any,
    queue: Any,
    *,
    n_bits: int = 60,
    transform: str = "auto",
) -> tuple[Any, Any]:
    """Run multi-pass 8-bit LSD radix sort 100% on OpenCL device buffers."""
    import pyopencl.array as cla

    n = int(keys_dev.shape[0])
    if n <= 1:
        return keys_dev, vals_dev
    kind, wg = resolve_transform_kind(queue, transform)
    bs = _RADIX_BLOCK_SIZE_GPU if kind == "gpu" else _RADIX_BLOCK_SIZE_CPU
    n_blocks = (n + bs - 1) // bs
    n_passes = (int(n_bits) + _RADIX_BITS - 1) // _RADIX_BITS

    k_in, v_in = keys_dev, vals_dev
    k_out = cla.empty(queue, (n,), dtype=np.int64)
    v_out = cla.empty(queue, (n,), dtype=np.int32)
    hist_dev = cla.empty(queue, (_RADIX_BINS, n_blocks), dtype=np.int32)
    pos_dev = cla.empty(queue, (n,), dtype=np.int32)

    s_hist = _radix_hist_ocl(bs, kind, wg)
    s_pos = _radix_pos_ocl(bs, kind, wg)
    s_scat = select_1d_schedule(_radix_scatter_ocl, queue, transform)

    for p in range(n_passes):
        shift = p * _RADIX_BITS
        _launch_ocl_schedule(
            s_hist,
            queue,
            n_items=n_blocks,
            keys=k_in,
            hist=hist_dev,
            blk_len=bs,
            shift_bits=shift,
        )
        off_flat, _ = _device_exclusive_scan_ocl_buf(
            hist_dev.reshape(_RADIX_BINS * n_blocks),
            queue,
            transform=transform,
        )
        off_2d = off_flat.reshape((_RADIX_BINS, n_blocks))
        _launch_ocl_schedule(
            s_pos,
            queue,
            n_items=n_blocks,
            in_keys=k_in,
            offsets=off_2d,
            out_pos=pos_dev,
            blk_len=bs,
            shift_bits=shift,
        )
        _launch_ocl_schedule(
            s_scat,
            queue,
            n_items=n,
            force_direct=True,
            in_keys=k_in,
            in_vals=v_in,
            pos=pos_dev,
            out_keys=k_out,
            out_vals=v_out,
        )
        k_in, k_out = k_out, k_in
        v_in, v_out = v_out, v_in
    return k_in, v_in

def _device_radix_sort_c(
    keys: np.ndarray,
    vals: np.ndarray,
    *,
    n_bits: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Run multi-pass 8-bit LSD radix sort on host via Native-C OpenMP."""
    k_in = np.ascontiguousarray(keys, dtype=np.int64)
    v_in = np.ascontiguousarray(vals, dtype=np.int32)
    n = int(k_in.shape[0])
    if n <= 1:
        return k_in.copy(), v_in.copy()
    bs = _RADIX_BLOCK_SIZE_CPU
    n_blocks = (n + bs - 1) // bs
    n_passes = (int(n_bits) + _RADIX_BITS - 1) // _RADIX_BITS

    k_out = np.empty(n, dtype=np.int64)
    v_out = np.empty(n, dtype=np.int32)
    hist = np.empty((_RADIX_BINS, n_blocks), dtype=np.int32)
    pos = np.empty(n, dtype=np.int32)

    fn_hist = _radix_hist_c(bs)
    fn_pos = _radix_pos_c(bs)
    fn_scat = _radix_scatter_c()

    for p in range(n_passes):
        shift = p * _RADIX_BITS
        fn_hist(keys=k_in, hist=hist, blk_len=bs, shift_bits=shift)
        off_flat, _ = _device_exclusive_scan_c(hist.ravel())
        off_2d = off_flat.reshape((_RADIX_BINS, n_blocks))
        fn_pos(
            in_keys=k_in,
            offsets=off_2d,
            out_pos=pos,
            blk_len=bs,
            shift_bits=shift,
        )
        fn_scat(
            in_keys=k_in,
            in_vals=v_in,
            pos=pos,
            out_keys=k_out,
            out_vals=v_out,
        )
        k_in, k_out = k_out, k_in
        v_in, v_out = v_out, v_in
    return k_in, v_in

def device_radix_sort_pairs(
    keys: np.ndarray,
    values: np.ndarray,
    *,
    n_bits: int = 60,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Stable 8-bit parallel radix sort of non-negative ``(int64, int32)`` pairs.

    Keys must be non-negative ``int64`` integers (such as 64-bit Morton codes);
    negative keys raise ``ValueError`` so all backends share one exact order.
    """
    k = np.ascontiguousarray(keys, dtype=np.int64)
    v = np.ascontiguousarray(values, dtype=np.int32)
    if k.shape[0] != v.shape[0]:
        raise ValueError(
            f"keys and values length mismatch: {k.shape[0]} vs {v.shape[0]}"
        )
    if k.size > 0 and int(k.min()) < 0:
        raise ValueError(
            "device_radix_sort_pairs requires non-negative int64 keys"
        )
    if k.shape[0] <= 1:
        return k.copy(), v.copy()
    resolved = resolve_device_backend(backend, queue=queue)
    if resolved == "opencl":
        assert queue is not None
        ks_dev, vs_dev = _device_radix_sort_ocl_bufs(
            to_device(queue, k),
            to_device(queue, v),
            queue,
            n_bits=n_bits,
            transform=transform,
        )
        return (
            to_host(queue, ks_dev).astype(np.int64, copy=False),
            to_host(queue, vs_dev).astype(np.int32, copy=False),
        )
    if resolved == "loopty-c":
        return _device_radix_sort_c(k, v, n_bits=n_bits)
    order = np.argsort(k, kind="stable")
    return (
        np.ascontiguousarray(k[order], dtype=np.int64),
        np.ascontiguousarray(v[order], dtype=np.int32),
    )
