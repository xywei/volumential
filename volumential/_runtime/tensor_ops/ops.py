# SPDX-License-Identifier: MIT
"""OpenCL device wrappers for marshalling, reductions, permutations, and FP16."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    cl,
    cla,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops._common import (
    _MAX_I32_ELEMS,
    _compute_aligned_chunk_boxes,
    _pkg_attr,
    _sub_buffer_chunk_view,
)
from volumential._runtime.tensor_ops.schedules import (
    _pack_int_to_inexact_schedule,
    copy_2d_contiguous_schedule,
    count_indexed_mismatch_schedule,
    count_nonfinite_schedule,
    count_out_of_range_schedule,
    expand_csr_row_ids_schedule,
    gather_boxes_schedule,
    gather_leaf_particles_schedule,
    gather_unpack_fp16_boxes_schedule,
    invert_permutation_schedule,
    modulo_int_schedule,
    per_box_absmax_schedule,
    per_box_quantize_fp16_schedule,
    per_box_unpack_fp16_schedule,
    permute_leaf_factored_schedule,
    permute_leaf_local_schedule,
    scatter_add_leaf_particles_schedule,
    scatter_boxes_schedule,
)


if TYPE_CHECKING:
    import pyopencl.array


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
    """Launch *sched_fn* via ``Schedule.launch(..., auto_events=True)``."""
    launch_kw: dict[str, Any] = {
        "wait_for": wait_for or None,
        "checking_once": checking_once,
        "auto_events": True,
        **kwargs,
    }
    try:
        return sched_fn(transform_kind, *wg_args).launch(queue, **launch_kw)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            return sched_fn("cpu", *cpu_args).launch(queue, **launch_kw)
        raise


def _resolve_out_array(
    queue: cl.CommandQueue,
    out_dev: pyopencl.array.Array | None,
    shape: tuple[int, ...],
    dtype: np.dtype | type,
    *,
    allocator: Any | None = None,
    accumulate: bool = False,
    require_dtype: bool = False,
    require_contig: bool = True,
    name: str = "out_dev",
) -> pyopencl.array.Array:
    """Validate an existing C-contiguous device output array or allocate one."""
    expected_dt = np.dtype(dtype)
    if out_dev is None:
        if accumulate:
            raise ValueError(f"accumulate=True requires {name} to be provided")
        return cla.empty(queue, shape, dtype=expected_dt, allocator=allocator)
    if require_contig and (
        not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous
    ):
        raise ValueError(f"{name} must be a C-contiguous pyopencl.array.Array")
    if out_dev.shape != shape:
        raise ValueError(f"{name} shape {out_dev.shape} does not match {shape}")
    if require_dtype and np.dtype(out_dev.dtype) != expected_dt:
        raise ValueError(
            f"{name} dtype {out_dev.dtype} does not match {expected_dt}"
        )
    return out_dev


def _launch_1d(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform: str,
    wait_for: Sequence[cl.Event] | None,
    out_arr: pyopencl.array.Array,
    *,
    extra_arrays: Sequence[pyopencl.array.Array | None] = (),
    checking_once: tuple[str, ...] = (),
    **kwargs: Any,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Resolve 1D WG size, launch *sched_fn* with fallback, and attach event."""
    events = collect_events(wait_for, out_arr, *extra_arrays)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        sched_fn,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        checking_once=checking_once,
        **kwargs,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def _launch_2d(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform: str,
    inner_n: int,
    outer_n: int,
    wait_for: Sequence[cl.Event] | None,
    out_arr: pyopencl.array.Array,
    *,
    extra_arrays: Sequence[pyopencl.array.Array | None] = (),
    checking_once: tuple[str, ...] = (),
    **kwargs: Any,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Resolve 2D WG size, launch *sched_fn* with fallback, and attach event."""
    events = collect_events(wait_for, out_arr, *extra_arrays)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_n, outer_n)
        if transform_kind == "gpu"
        else (1, 1)
    )
    evt = _launch_with_wg_fallback(
        sched_fn,
        queue,
        transform_kind,
        wg,
        (1, 1),
        wait_for=events,
        checking_once=checking_once,
        **kwargs,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def _is_wg_logic_error(exc: cl.LogicError) -> bool:
    """Return ``True`` if *exc* is an OpenCL work-group/work-item size error."""
    return exc.code in (
        cl.status_code.INVALID_WORK_GROUP_SIZE,
        cl.status_code.INVALID_WORK_ITEM_SIZE,
    )


def pack_int_to_inexact(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array,
    dtype: np.dtype | type,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> pyopencl.array.Array:
    """Pack and promote a possibly strided 1D integer device array on device."""
    out = cla.empty(queue, (int(src_dev.size),), dtype=np.dtype(dtype))
    out, _ = _launch_1d(
        _pack_int_to_inexact_schedule,
        queue,
        transform,
        wait_for,
        out,
        extra_arrays=(src_dev,),
        src=src_dev,
        out=out,
    )
    return out


def gather_boxes(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array | np.ndarray,
    indices_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Gather selected box slices ``out[i, ...] = src[indices[i], ...]``."""
    src_arr = ensure_contiguous_device(queue, src_dev)
    idx_arr = ensure_contiguous_device(queue, indices_dev, wait_for=wait_for)
    if idx_arr.ndim != 1:
        raise ValueError(f"indices_dev must be 1D, got shape {idx_arr.shape}")
    n_src_val, tail_shape = int(src_arr.shape[0]), src_arr.shape[1:]
    stride_val = int(math.prod(tail_shape)) if tail_shape else 1
    n_sel_val = int(idx_arr.size)
    out_arr = _resolve_out_array(
        queue,
        out_dev,
        (n_sel_val, *tail_shape),
        src_arr.dtype,
        allocator=allocator,
        require_contig=False,
    )
    return _launch_2d(
        gather_boxes_schedule,
        queue,
        transform,
        stride_val,
        n_sel_val,
        wait_for,
        out_arr,
        extra_arrays=(src_arr, idx_arr),
        checking_once=("indices",),
        stride=stride_val,
        src=src_arr.reshape(n_src_val, stride_val),
        indices=idx_arr,
        out=out_arr.reshape(n_sel_val, stride_val),
    )


def scatter_boxes(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array | np.ndarray,
    indices_dev: pyopencl.array.Array | np.ndarray,
    out_dev: pyopencl.array.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Scatter (or add) box slices ``out[indices[i], ...] (+)= src[i, ...]``.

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
    if np.dtype(src_arr.dtype) != np.dtype(out_dev.dtype):
        raise ValueError("src_dev and out_dev must share identical dtype")
    n_dst_val, n_sel_val = int(out_dev.shape[0]), int(idx_arr.size)
    stride_val = int(math.prod(src_arr.shape[1:])) if src_arr.ndim > 1 else 1
    return _launch_2d(
        scatter_boxes_schedule,
        queue,
        transform,
        stride_val,
        n_sel_val,
        wait_for,
        out_dev,
        extra_arrays=(src_arr, idx_arr),
        checking_once=("indices",),
        stride=stride_val,
        src=src_arr.reshape(n_sel_val, stride_val),
        indices=idx_arr,
        out=out_dev.reshape(n_dst_val, stride_val),
        accumulate=bool(accumulate),
    )


def gather_leaf_particles(
    queue: cl.CommandQueue,
    values_dev: pyopencl.array.Array | np.ndarray,
    gather_idx_dev: pyopencl.array.Array | np.ndarray,
    *,
    weights_dev: pyopencl.array.Array | np.ndarray | None = None,
    out_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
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

    n_ch_val, n_pts_val = int(val_arr.shape[0]), int(val_arr.shape[1])
    n_leaves_val, n_q_val = int(idx_arr.shape[0]), int(idx_arr.shape[1])
    out_dt = (
        np.result_type(val_arr.dtype, w_arr.dtype)
        if w_arr is not None
        else val_arr.dtype
    )
    out_arr = _resolve_out_array(
        queue,
        out_dev,
        (n_leaves_val, n_ch_val, n_q_val),
        out_dt,
        allocator=allocator,
        require_contig=False,
    )
    weighted = w_arr is not None
    call_kw: dict[str, Any] = {
        "n_ch": n_ch_val,
        "n_pts": n_pts_val,
        "n_q": n_q_val,
        "values": val_arr,
        "gather_idx": idx_arr,
        "out": out_arr,
    }
    if weighted:
        call_kw["weights"] = w_arr
    return _launch_2d(
        lambda kind, iwg, owg: gather_leaf_particles_schedule(
            kind, iwg, weighted=weighted, outer_wg_size=owg
        ),
        queue,
        transform,
        n_q_val,
        n_leaves_val,
        wait_for,
        out_arr,
        extra_arrays=(val_arr, idx_arr, w_arr),
        checking_once=("gather_idx",),
        **call_kw,
    )


def scatter_add_leaf_particles(
    queue: cl.CommandQueue,
    box_values_dev: pyopencl.array.Array | np.ndarray,
    gather_idx_dev: pyopencl.array.Array | np.ndarray,
    out_dev: pyopencl.array.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Scatter (or add) leaf values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``.

    Each leaf must own disjoint particle indices in *gather_idx_dev*.
    """
    box_arr = ensure_contiguous_device(queue, box_values_dev)
    idx_arr = ensure_contiguous_device(queue, gather_idx_dev, wait_for=wait_for)
    if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
        raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
    if box_arr.ndim != 3:
        raise ValueError(
            f"box_values_dev must have shape (n_leaves, n_ch, n_q), "
            f"got {box_arr.shape}"
        )
    if idx_arr.ndim != 2 or idx_arr.shape != (box_arr.shape[0], box_arr.shape[2]):
        raise ValueError("gather_idx_dev shape must match (n_leaves, n_q)")
    if out_dev.ndim != 2 or out_dev.shape[0] != box_arr.shape[1]:
        raise ValueError("out_dev must have shape (n_ch, n_pts)")
    n_leaves_val, n_ch_val, n_q_val = (int(s) for s in box_arr.shape)
    n_pts_val = int(out_dev.shape[1])
    return _launch_2d(
        scatter_add_leaf_particles_schedule,
        queue,
        transform,
        n_q_val,
        n_leaves_val,
        wait_for,
        out_dev,
        extra_arrays=(box_arr, idx_arr),
        checking_once=("gather_idx",),
        n_ch=n_ch_val,
        n_pts=n_pts_val,
        n_q=n_q_val,
        box_values=box_arr,
        gather_idx=idx_arr,
        out=out_dev,
        accumulate=bool(accumulate),
    )


def _chunk_offsets(
    queue: cl.CommandQueue, n_elems: int, transform_kind: str
) -> tuple[int, pyopencl.array.Array]:
    """Partition ``0..n_elems`` into balanced block offsets for reductions."""
    n_total = int(n_elems)
    if n_total > (1 << 31) - 1:
        raise OverflowError(
            f"device reduction size {n_total} exceeds int32 CSR offset limit "
            f"({(1 << 31) - 1})"
        )
    n_blks = max(1, min(n_total, 256 if transform_kind == "gpu" else 64))
    offsets_h = np.linspace(0, n_total, n_blks + 1, dtype=np.int64).astype(np.int32)
    return n_blks, cla.to_device(queue, offsets_h)


def copy_2d_contiguous(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array,
    *,
    out_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Copy a 2D (e.g. Fortran-contiguous) device array into C-contiguous storage."""
    if not isinstance(src_dev, cla.Array) or src_dev.ndim != 2:
        raise ValueError("copy_2d_contiguous requires a 2D pyopencl.array.Array")
    nr, nc = int(src_dev.shape[0]), int(src_dev.shape[1])
    out_arr = _resolve_out_array(
        queue, out_dev, (nr, nc), src_dev.dtype, allocator=allocator
    )
    return _launch_2d(
        copy_2d_contiguous_schedule,
        queue,
        transform,
        nc,
        nr,
        wait_for,
        out_arr,
        extra_arrays=(src_dev,),
        ncols=nc,
        src=src_dev,
        out=out_arr,
    )


def invert_permutation(
    queue: cl.CommandQueue,
    mapped_ids_dev: pyopencl.array.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Invert a 1D device permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    src_arr = ensure_contiguous_device(queue, mapped_ids_dev, wait_for=wait_for)
    if src_arr.ndim != 1:
        raise ValueError(f"mapped_ids_dev must be 1D, got shape {src_arr.shape}")
    out_arr = cla.empty(
        queue,
        (int(src_arr.size),),
        dtype=np.dtype(src_arr.dtype),
        allocator=allocator,
    )
    return _launch_1d(
        invert_permutation_schedule,
        queue,
        transform,
        wait_for,
        out_arr,
        extra_arrays=(src_arr,),
        mapped_ids=src_arr,
        inv_ids=out_arr,
    )


def _run_block_count(
    sched_fn: Any,
    queue: cl.CommandQueue,
    ragged_arg: str,
    flat: pyopencl.array.Array,
    *,
    transform: str,
    wait_for: Sequence[cl.Event] | None,
    extra_arrays: tuple[pyopencl.array.Array, ...] = (),
    **kwargs: Any,
) -> int:
    """Run a ragged per-block ``int64`` reduction and sum block counts on host."""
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
    values_dev: pyopencl.array.Array,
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
    values_dev: pyopencl.array.Array,
    indices_dev: pyopencl.array.Array | np.ndarray,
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
    values_dev: pyopencl.array.Array,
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
    ids_dev: pyopencl.array.Array,
    divisor: int,
    *,
    out_dtype: np.dtype | type = np.int32,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Compute elementwise remainder ``ids_dev % divisor`` on device."""
    divisor_int = int(divisor)
    if divisor_int <= 0:
        raise ValueError(f"divisor must be positive, got {divisor!r}")
    src_arr = ensure_contiguous_device(queue, ids_dev, wait_for=wait_for).ravel()
    n_val, target_dtype = int(src_arr.size), np.dtype(out_dtype)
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

    work_arr = cla.empty(queue, (n_val,), dtype=src_dtype, allocator=allocator)
    work_arr, evt = _launch_1d(
        modulo_int_schedule,
        queue,
        transform,
        events,
        work_arr,
        extra_arrays=(src_arr,),
        ids=src_arr,
        divisor=src_dtype.type(divisor_int),
        out=work_arr,
    )
    if np.dtype(work_arr.dtype) != target_dtype:
        out_arr = work_arr.astype(target_dtype, queue=queue)
        evt = cl.enqueue_marker(
            queue, wait_for=collect_events([evt], out_arr) or None
        )
        attach_event(out_arr, evt)
        return out_arr, evt
    return work_arr, evt


def expand_csr_row_ids(
    queue: cl.CommandQueue,
    starts_dev: pyopencl.array.Array | np.ndarray,
    n_entries: int,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Expand CSR *starts_dev* of length ``n_rows + 1`` into per-entry row IDs."""
    starts_arr = ensure_contiguous_device(
        queue, starts_dev, wait_for=wait_for
    ).ravel()
    n_rows_val, n_entries = max(0, int(starts_arr.size) - 1), int(n_entries)
    out_arr = cla.empty(queue, (n_entries,), dtype=np.int32, allocator=allocator)
    if n_rows_val == 0 or n_entries == 0:
        evt = cl.enqueue_marker(
            queue, wait_for=collect_events(wait_for, starts_arr, out_arr) or None
        )
        attach_event(out_arr, evt)
        return out_arr, evt
    row_ids_dev = cla.arange(queue, n_rows_val, dtype=np.int32)
    return _launch_1d(
        expand_csr_row_ids_schedule,
        queue,
        transform,
        wait_for,
        out_arr,
        extra_arrays=(starts_arr, row_ids_dev),
        row_ids=row_ids_dev,
        out=Rows(out_arr, offsets=starts_arr),
    )


def permute_leaf_dofs(
    queue: cl.CommandQueue,
    src_dev: pyopencl.array.Array | np.ndarray,
    local_perm_dev: pyopencl.array.Array | np.ndarray,
    *,
    leaf_map_dev: pyopencl.array.Array | np.ndarray | None = None,
    out_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Permute ``(n_leaves, n_q)`` leaf DOFs via ``local_perm`` and ``leaf_map``."""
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
    leaf_arr = (
        ensure_contiguous_device(queue, leaf_map_dev, wait_for=wait_for).ravel()
        if leaf_map_dev is not None
        else None
    )
    if leaf_arr is not None and int(leaf_arr.size) != n_leaves_val:
        raise ValueError(
            f"leaf_map_dev size {leaf_arr.size} does not match "
            f"n_leaves={n_leaves_val}"
        )
    out_arr = _resolve_out_array(
        queue, out_dev, (n_leaves_val, n_q_val), src_arr.dtype, allocator=allocator
    )
    call_kw: dict[str, Any] = {
        "n_q": n_q_val,
        "src": src_arr,
        "local_perm": local_arr,
        "out": out_arr,
    }
    if leaf_arr is None:
        sched_fn, check_once = permute_leaf_local_schedule, ("local_perm",)
    else:
        sched_fn, check_once = (
            permute_leaf_factored_schedule,
            ("leaf_map", "local_perm"),
        )
        call_kw["leaf_map"] = leaf_arr
    return _launch_2d(
        sched_fn,
        queue,
        transform,
        n_q_val,
        n_leaves_val,
        wait_for,
        out_arr,
        extra_arrays=(src_arr, local_arr, leaf_arr),
        checking_once=check_once,
        **call_kw,
    )


def attach_transposed_2d_cache(
    queue: cl.CommandQueue,
    mat_dev: pyopencl.array.Array,
    *,
    host_mat: np.ndarray | None = None,
) -> pyopencl.array.Array:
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
            queue, np.ascontiguousarray(np.asarray(host_mat, dtype=mat_dev.dtype).T)
        )
    else:
        t_dev, ev = copy_2d_contiguous(queue, mat_dev.T, transform="auto")
        attach_event(t_dev, ev)
    mat_dev._vol_cached_t_dev = t_dev  # type: ignore[attr-defined]
    return mat_dev


def per_box_pack_fp16(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_bits_dev: pyopencl.array.Array | None = None,
    scales_dev: pyopencl.array.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]:
    """Pack a device ``(n_boxes, *box_shape)`` array into per-box IEEE-754 binary16.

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

    bits_arr = _resolve_out_array(
        queue,
        out_bits_dev,
        (n_boxes, *box_shape),
        np.uint16,
        allocator=allocator,
        require_dtype=True,
        name="out_bits_dev",
    )
    sc_arr = _resolve_out_array(
        queue,
        scales_dev,
        (n_boxes,),
        np.float32,
        allocator=allocator,
        require_dtype=True,
        name="scales_dev",
    )

    events = collect_events(wait_for, x_arr, bits_arr, sc_arr)
    if n_boxes == 0 or n_elem == 0:
        if n_boxes > 0:
            sc_arr.fill(np.float32(0.0), queue=queue)
            events.extend(getattr(sc_arr, "events", ()))
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(bits_arr, evt)
        attach_event(sc_arr, evt)
        return bits_arr, sc_arr, evt

    transform_kind, _ = resolve_transform_kind(queue, transform)
    x_2d, bits_2d = x_arr.reshape(n_boxes, n_elem), bits_arr.reshape(n_boxes, n_elem)

    def _launch_absmax(
        x_slice: pyopencl.array.Array,
        sc_slice: pyopencl.array.Array,
        wait_evts: list[cl.Event],
    ) -> cl.Event:
        try:
            return per_box_absmax_schedule(
                transform_kind, tile_w=16, n_sub=4
            ).launch(queue, x=x_slice, scales=sc_slice, wait_for=wait_evts or None)
        except cl.RuntimeError:
            if transform_kind != "gpu":
                raise
            return per_box_absmax_schedule("cpu", tile_w=16, n_sub=4).launch(
                queue, x=x_slice, scales=sc_slice, wait_for=wait_evts or None
            )

    max_i32_elems = int(_pkg_attr("_MAX_I32_ELEMS", _MAX_I32_ELEMS))
    if n_boxes * n_elem > max_i32_elems:
        align_bytes = max(int(queue.device.mem_base_addr_align) // 8, 1)
        max_chunk = _compute_aligned_chunk_boxes(
            n_boxes,
            n_elem,
            1,
            x_arr.dtype.itemsize,
            sc_arr.dtype.itemsize,
            align_bytes,
        )
        max_evts: list[cl.Event] = []
        used_sub = False
        if max_chunk is not None and max_chunk < n_boxes:
            sub_pairs: list[tuple[pyopencl.array.Array, pyopencl.array.Array]] = []
            for b0 in range(0, n_boxes, max_chunk):
                b1 = min(b0 + max_chunk, n_boxes)
                cb = b1 - b0
                x_sub = _pkg_attr("_sub_buffer_chunk_view", _sub_buffer_chunk_view)(
                    queue, x_arr, b0, cb, (n_elem,)
                )
                sc_sub = _pkg_attr("_sub_buffer_chunk_view", _sub_buffer_chunk_view)(
                    queue, sc_arr, b0, cb, ()
                )
                if x_sub is None or sc_sub is None:
                    sub_pairs.clear()
                    break
                sub_pairs.append((x_sub, sc_sub))
            if sub_pairs:
                used_sub = True
                for x_sub, sc_sub in sub_pairs:
                    max_evts.append(_launch_absmax(x_sub, sc_sub, events))
        if not used_sub:
            step = max(1, max_i32_elems // max(n_elem, 1))
            for b0 in range(0, n_boxes, step):
                b1 = min(b0 + step, n_boxes)
                cb = b1 - b0
                x_tmp = cla.empty(
                    queue, (cb, n_elem), dtype=np.float32, allocator=allocator
                )
                ev_cp = cl.enqueue_copy(
                    queue,
                    x_tmp.base_data,
                    x_arr.base_data,
                    src_offset=int(x_arr.offset) + b0 * n_elem * 4,
                    byte_count=cb * n_elem * 4,
                    wait_for=events or None,
                )
                sc_tmp = cla.empty(
                    queue, (cb,), dtype=np.float32, allocator=allocator
                )
                ev_m = _launch_absmax(x_tmp, sc_tmp, [ev_cp])
                ev_sc = cl.enqueue_copy(
                    queue,
                    sc_arr.base_data,
                    sc_tmp.base_data,
                    dst_offset=int(sc_arr.offset) + b0 * 4,
                    byte_count=cb * 4,
                    wait_for=[ev_m],
                )
                max_evts.append(ev_sc)
        evt_max = cl.enqueue_marker(queue, wait_for=max_evts)
    else:
        evt_max = _launch_absmax(x_2d, sc_arr, events)

    bits_arr, evt = _launch_2d(
        per_box_quantize_fp16_schedule,
        queue,
        transform_kind,
        n_elem,
        n_boxes,
        [evt_max],
        bits_arr,
        n_q=n_elem,
        x=x_2d,
        scales=sc_arr,
        out_bits=bits_2d,
    )
    attach_event(sc_arr, evt)
    return bits_arr, sc_arr, evt


def per_box_unpack_fp16(
    queue: cl.CommandQueue,
    in_bits_dev: pyopencl.array.Array | np.ndarray,
    scales_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Unpack per-box rescaled binary16 ``uint16`` storage to ``float32``."""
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

    out_arr = _resolve_out_array(
        queue,
        out_dev,
        (n_boxes, *box_shape),
        np.float32,
        allocator=allocator,
        accumulate=accumulate,
        require_dtype=True,
    )
    if n_boxes == 0 or n_elem == 0:
        evt = cl.enqueue_marker(
            queue,
            wait_for=collect_events(wait_for, bits_arr, sc_arr, out_arr) or None,
        )
        attach_event(out_arr, evt)
        return out_arr, evt

    return _launch_2d(
        lambda tk, iwg, owg: per_box_unpack_fp16_schedule(
            tk, iwg, owg, accumulate=accumulate
        ),
        queue,
        transform,
        n_elem,
        n_boxes,
        wait_for,
        out_arr,
        extra_arrays=(bits_arr, sc_arr),
        n_q=n_elem,
        in_bits=bits_arr.reshape(n_boxes, n_elem),
        scales=sc_arr,
        y=out_arr.reshape(n_boxes, n_elem),
    )


def gather_unpack_fp16_boxes(
    queue: cl.CommandQueue,
    in_bits_dev: pyopencl.array.Array,
    scales_dev: pyopencl.array.Array,
    indices_dev: pyopencl.array.Array | np.ndarray,
    *,
    out_dev: pyopencl.array.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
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

    n_src_val, n_ch_val = int(in_bits_dev.shape[0]), int(in_bits_dev.shape[1])
    box_shape = tuple(int(s) for s in in_bits_dev.shape[2:])
    n_elem, n_sel_val = int(math.prod(box_shape)), int(idx_arr.size)
    out_arr = _resolve_out_array(
        queue,
        out_dev,
        (n_sel_val, n_ch_val, *box_shape),
        np.float32,
        allocator=allocator,
        accumulate=accumulate,
        require_dtype=True,
    )
    if n_sel_val == 0 or n_ch_val == 0 or n_elem == 0:
        evt = cl.enqueue_marker(
            queue,
            wait_for=collect_events(
                wait_for, in_bits_dev, scales_dev, idx_arr, out_arr
            )
            or None,
        )
        attach_event(out_arr, evt)
        return out_arr, evt

    return _launch_2d(
        lambda tk, iwg, owg: gather_unpack_fp16_boxes_schedule(
            tk, iwg, owg, accumulate=accumulate
        ),
        queue,
        transform,
        n_elem,
        n_sel_val,
        wait_for,
        out_arr,
        extra_arrays=(in_bits_dev, scales_dev, idx_arr),
        checking_once=("indices",),
        n_ch=n_ch_val,
        n_q=n_elem,
        in_bits=in_bits_dev.reshape(n_src_val, n_ch_val, n_elem),
        scales=scales_dev,
        indices=idx_arr,
        y=out_arr.reshape(n_sel_val, n_ch_val, n_elem),
    )
