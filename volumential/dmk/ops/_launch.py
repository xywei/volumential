# SPDX-License-Identifier: MIT
"""Validation, buffer resolution, and launch helpers for DMK OpenCL ops."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Schedule

from volumential._runtime.device import (
    arrays_overlap,
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
)
from volumential._runtime.tensor_ops import _launch_with_wg_fallback
from volumential.dmk.ops._common import (
    _ops_attr,
    _require_pyopencl,
    split_neighbor_sentinels,
)
from volumential.dmk.ops.schedules import split_optional_index_schedule


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _validate_leaf_cube(
    f_arr: pyopencl.array.Array,
) -> tuple[int, int, tuple[int, ...], int, int, np.dtype]:
    """Validate ``(n_leaves, *q_shape)`` leaf tensor and return ``(dim, n_leaves,
    q_shape, q, n_q, dtype)``.
    """
    if f_arr.ndim not in (3, 4):
        raise ValueError(
            "f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got "
            f"{f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    return dim, n_leaves, q_shape, q, q**dim, np.dtype(f_arr.dtype)


def _validate_leaf_cube_batch(
    f_arr: pyopencl.array.Array,
) -> tuple[int, int, int, tuple[int, ...], int, int, np.dtype]:
    """Validate ``(n_leaves, n_rhs, *q_shape)`` leaf batch tensor."""
    if f_arr.ndim not in (4, 5):
        raise ValueError(
            "f_leaf_dev must have shape (n_leaves, n_rhs, *q_shape) in 2D or 3D, "
            f"got {f_arr.shape}"
        )
    dim = f_arr.ndim - 2
    n_leaves = int(f_arr.shape[0])
    n_rhs_val = int(f_arr.shape[1])
    q_shape = tuple(int(s) for s in f_arr.shape[2:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    return dim, n_leaves, n_rhs_val, q_shape, q, q**dim, np.dtype(f_arr.dtype)


def _validate_pw_src_sym_batch(
    queue: cl.CommandQueue,
    src_pw_dev: pyopencl.array.Array | np.ndarray,
    symbol_dev: pyopencl.array.Array | np.ndarray,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[
    pyopencl.array.Array,
    pyopencl.array.Array,
    int,
    int,
    int,
    int,
    tuple[int, ...],
    int,
]:
    """Validate and upload batched multi-RHS PW source and symbol arrays."""
    src_arr = ensure_contiguous_device(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = ensure_contiguous_device(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (5, 6):
        raise ValueError(
            "src_pw_dev must have shape (n_src, n_rhs, n_in, *pw_shape) in 2D or "
            f"3D, got {src_arr.shape}"
        )
    dim = src_arr.ndim - 3
    n_rhs_val = int(src_arr.shape[1])
    n_in_val = int(src_arr.shape[2])
    pw_shape = tuple(int(s) for s in src_arr.shape[3:])
    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in_val
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with (n_out, "
            f"n_in={n_in_val}, *pw_shape={pw_shape})"
        )
    return (
        src_arr,
        sym_arr,
        dim,
        n_rhs_val,
        n_in_val,
        int(sym_arr.shape[0]),
        pw_shape,
        int(math.prod(pw_shape)),
    )


def _validate_pw_src_sym(
    queue: cl.CommandQueue,
    src_pw_dev: pyopencl.array.Array | np.ndarray,
    symbol_dev: pyopencl.array.Array | np.ndarray,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[
    pyopencl.array.Array,
    pyopencl.array.Array,
    int,
    int,
    int,
    tuple[int, ...],
    int,
]:
    """Validate and upload PW source and symbol arrays."""
    src_arr = ensure_contiguous_device(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = ensure_contiguous_device(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (4, 5):
        raise ValueError(
            "src_pw_dev must have shape (n_src, n_in, *pw_shape) in 2D or 3D, got "
            f"{src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_in_val = int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in_val
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with (n_out, "
            f"n_in={n_in_val}, *pw_shape={pw_shape})"
        )
    return (
        src_arr,
        sym_arr,
        dim,
        n_in_val,
        int(sym_arr.shape[0]),
        pw_shape,
        int(math.prod(pw_shape)),
    )


def _resolve_out_buffer(
    queue: cl.CommandQueue,
    out_dev: pyopencl.array.Array | None,
    expected_shape: tuple[int, ...],
    out_dtype: np.dtype | None,
    *,
    accumulate: bool,
    allocator: Any | None,
    name: str,
    check_dtype: bool = False,
    alias_arrays: Sequence[Any] = (),
    allocate_now: bool = True,
) -> pyopencl.array.Array | None:
    """Validate a caller-supplied output buffer or allocate a fresh one."""
    _, cla = _require_pyopencl()
    if out_dev is not None:
        if not isinstance(out_dev, cla.Array):
            raise TypeError(f"{name} must be a pyopencl.array.Array")
        if not out_dev.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        if out_dev.shape != expected_shape or (
            check_dtype
            and out_dtype is not None
            and np.dtype(out_dev.dtype) != out_dtype
        ):
            raise ValueError(
                f"{name} shape/dtype ({out_dev.shape}, {out_dev.dtype}) does not "
                "match expected "
                f"({expected_shape}, {out_dtype})"
            )
        if any(
            isinstance(arr, cla.Array) and arrays_overlap(out_dev, arr)
            for arr in alias_arrays
        ):
            raise ValueError(f"{name} must not overlap input or auxiliary buffers")
        return out_dev
    if accumulate:
        raise ValueError(f"accumulate=True requires {name} to be provided")
    if not allocate_now:
        return None
    assert out_dtype is not None
    return cla.empty(queue, expected_shape, dtype=out_dtype, allocator=allocator)


def _finish_empty_out(
    queue: cl.CommandQueue,
    out_arr: pyopencl.array.Array,
    events: list[cl.Event],
    *,
    fill_zero: bool,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Finalize an empty/zero-work kernel launch with optional zero-fill."""
    cl, _ = _require_pyopencl()
    if fill_zero:
        out_arr.fill(0, queue=queue, wait_for=events or None)
        events = collect_events(None, out_arr)
    evt = cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(out_arr, evt)
    return out_arr, evt


def _launch_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_size: int,
    inner_n: int,
    outer_n: int,
    *,
    wait_for: Sequence[cl.Event] | None,
    **kwargs: Any,
) -> cl.Event:
    """Choose 2D GPU work-group dimensions and launch with automatic WG fallback."""
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_n, outer_n)
        if transform_kind == "gpu"
        else (1, 1)
    )
    return _launch_with_wg_fallback(
        sched_fn,
        queue,
        transform_kind,
        (in_wg, out_wg),
        (1, 1),
        wait_for=wait_for,
        **kwargs,
    )


def _prepare_directional_neighbors(
    queue: cl.CommandQueue,
    nbr_seq: Sequence[pyopencl.array.Array | np.ndarray],
    has_seq: Sequence[pyopencl.array.Array | np.ndarray] | None,
    *,
    dim: int,
    n_boxes_val: int,
    transform_kind: str,
    wg_size: int,
    wait_for: Sequence[cl.Event] | None,
    allocator: Any | None,
) -> tuple[list[pyopencl.array.Array], list[pyopencl.array.Array], list[cl.Event]]:
    """Return ``(safe_indices, has_masks, events)`` for directional neighbor passes.
    """
    cl, cla = _require_pyopencl()
    if len(nbr_seq) != dim:
        raise ValueError(f"expected {dim} neighbor arrays, got {len(nbr_seq)}")
    safe_list: list[pyopencl.array.Array] = []
    has_list: list[pyopencl.array.Array] = []
    if has_seq is not None:
        if len(has_seq) != dim:
            raise ValueError(
                f"expected {dim} neighbor mask arrays, got {len(has_seq)}"
            )
        for ax in range(dim):
            s_arr = ensure_contiguous_device(queue, nbr_seq[ax], wait_for=wait_for)
            h_arr = ensure_contiguous_device(queue, has_seq[ax], wait_for=wait_for)
            if np.dtype(h_arr.dtype) != np.int32:
                deps = collect_events(wait_for, h_arr)
                if deps:
                    cl.enqueue_barrier(queue, wait_for=deps)
                h_arr = h_arr.with_queue(queue).astype(np.int32, queue=queue)
            if s_arr.shape != (n_boxes_val,) or h_arr.shape != (n_boxes_val,):
                raise ValueError(
                    f"axis {ax} neighbor/mask arrays must have shape "
                    f"({n_boxes_val},)"
                )
            safe_list.append(s_arr)
            has_list.append(h_arr)
        return safe_list, has_list, collect_events(wait_for, *safe_list, *has_list)

    evts: list[cl.Event] = []
    for ax, raw in enumerate(nbr_seq):
        if not isinstance(raw, cla.Array):
            raw_np = np.asarray(raw)
            if raw_np.shape != (n_boxes_val,):
                raise ValueError(
                    f"axis {ax} neighbor array must have shape ({n_boxes_val},), "
                    f"got {raw_np.shape}"
                )
            safe_np, has_np = split_neighbor_sentinels(raw_np)
            safe_list.append(cla.to_device(queue, safe_np, allocator=allocator))
            has_list.append(cla.to_device(queue, has_np, allocator=allocator))
            continue

        raw_dev = ensure_contiguous_device(queue, raw, wait_for=wait_for)
        if raw_dev.shape != (n_boxes_val,):
            raise ValueError(
                f"axis {ax} neighbor array must have shape ({n_boxes_val},), got "
                f"{raw_dev.shape}"
            )
        safe_dev = cla.empty(
            queue, (n_boxes_val,), dtype=np.int32, allocator=allocator
        )
        has_dev = cla.empty(
            queue, (n_boxes_val,), dtype=np.int32, allocator=allocator
        )
        if n_boxes_val > 0:
            evt = _launch_with_wg_fallback(
                _ops_attr(
                    "split_optional_index_schedule", split_optional_index_schedule
                ),
                queue,
                transform_kind,
                (wg_size,),
                (1,),
                wait_for=collect_events(wait_for, raw_dev),
                raw_idx=raw_dev,
                safe_idx=safe_dev,
                has_nbr=has_dev,
            )
            attach_event(safe_dev, evt)
            attach_event(has_dev, evt)
            evts.append(evt)
        safe_list.append(safe_dev)
        has_list.append(has_dev)
    return safe_list, has_list, collect_events(evts, *safe_list, *has_list)


def _prepare_pair_shift_ids(
    queue: cl.CommandQueue,
    pair_shift_ids_dev: (
        pyopencl.array.Array
        | np.ndarray
        | Sequence[pyopencl.array.Array | np.ndarray]
    ),
    *,
    dim: int,
    n_pairs_val: int,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[list[pyopencl.array.Array], list[cl.Event]]:
    """Return ``dim`` contiguous 1D integer shift-ID arrays of length ``n_pairs``."""
    cl, cla = _require_pyopencl()
    if isinstance(pair_shift_ids_dev, (cla.Array, np.ndarray)):
        shape = pair_shift_ids_dev.shape
        if pair_shift_ids_dev.ndim != 2 or int(shape[1]) != dim:
            raise ValueError(
                f"pair_shift_ids_dev must have shape (n_pairs, {dim}), got {shape}"
            )
        if int(shape[0]) != n_pairs_val:
            raise ValueError(
                "pair_sbox_dev and pair_shift_ids_dev must have the same length"
            )
        if isinstance(pair_shift_ids_dev, cla.Array):
            if n_pairs_val == 0:
                return [
                    cla.empty(queue, (0,), dtype=np.int32) for _ in range(dim)
                ], collect_events(wait_for, pair_shift_ids_dev)
            deps = collect_events(wait_for, pair_shift_ids_dev)
            if deps:
                cl.wait_for_events(deps)
            sids_host = np.asarray(
                pair_shift_ids_dev.get(queue=queue), dtype=np.int32
            )
        else:
            sids_host = np.asarray(pair_shift_ids_dev, dtype=np.int32)
        sids_1d = [
            cla.to_device(
                queue, np.ascontiguousarray(sids_host[:, ax], dtype=np.int32)
            )
            for ax in range(dim)
        ]
        return sids_1d, collect_events(wait_for, *sids_1d)

    if len(pair_shift_ids_dev) != dim:
        raise ValueError(
            f"expected {dim} per-axis shift-ID arrays, got {len(pair_shift_ids_dev)}"
        )
    sids_1d = []
    for ax, arr in enumerate(pair_shift_ids_dev):
        a_dev = ensure_contiguous_device(queue, arr, wait_for=wait_for)
        if a_dev.ndim != 1 or int(a_dev.shape[0]) != n_pairs_val:
            raise ValueError(
                f"axis {ax} shift-ID array must have shape ({n_pairs_val},), got "
                f"{a_dev.shape}"
            )
        sids_1d.append(a_dev)
    return sids_1d, collect_events(wait_for, *sids_1d)
