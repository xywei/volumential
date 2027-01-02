# SPDX-License-Identifier: MIT
"""Generic device-resident tensor and particle primitives on ``loopty``."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    cl as cl,
    cla as cla,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops import kernels as _k, schedules as _s


if TYPE_CHECKING:
    import pyopencl as _cl
    import pyopencl.array as _cla
    _Q, _A, _Ev = _cl.CommandQueue, _cla.Array, _cl.Event
    _Arr = _cla.Array | np.ndarray
    _Wait = Sequence[_cl.Event] | None
    _DT = np.dtype | type

globals().update(_k._DIM_EXPORTS)
T_any, T_int, T_x, T_mat, T_work, T_out, T_w = (
    _k.T_any, _k.T_int, _k.T_x, _k.T_mat, _k.T_work, _k.T_out, _k.T_w,
)
_decode_fp16_bits, modulo_int_kernel = _k._decode_fp16_bits, _k.modulo_int_kernel
pack_int_to_inexact_kernel = _k.pack_int_to_inexact_kernel
contract_axis_kernel = _k.contract_axis_kernel
transpose_2d_kernel = _k.transpose_2d_kernel
contract_last_axis_gpu_kernel = _k.contract_last_axis_gpu_kernel
contract_2d_s0_fwd, contract_2d_s1_fwd = _k.contract_2d_s0_fwd, _k.contract_2d_s1_fwd
contract_2d_s0_rev, contract_2d_s1_rev = _k.contract_2d_s0_rev, _k.contract_2d_s1_rev
contract_2d_fwd_program = _k.contract_2d_fwd_program
contract_2d_rev_program = _k.contract_2d_rev_program
contract_3d_s0_fwd, contract_3d_s1_fwd = _k.contract_3d_s0_fwd, _k.contract_3d_s1_fwd
contract_3d_s2_fwd, contract_3d_s2_rev = _k.contract_3d_s2_fwd, _k.contract_3d_s2_rev
contract_3d_s0_rev, contract_3d_s1_rev = _k.contract_3d_s0_rev, _k.contract_3d_s1_rev
contract_3d_s2_fwd_t, contract_3d_box_fused = (
    _k.contract_3d_s2_fwd_t, _k.contract_3d_box_fused,
)
contract_3d_fwd_program = _k.contract_3d_fwd_program
contract_3d_rev_program = _k.contract_3d_rev_program
contract_3d_slab_fwd_program = _k.contract_3d_slab_fwd_program
gather_boxes_kernel, scatter_boxes_kernel = (
    _k.gather_boxes_kernel, _k.scatter_boxes_kernel,
)
gather_leaf_particles_kernel = _k.gather_leaf_particles_kernel
gather_leaf_particles_weighted_kernel = _k.gather_leaf_particles_weighted_kernel
scatter_add_leaf_particles_kernel = _k.scatter_add_leaf_particles_kernel
copy_2d_contiguous_kernel = _k.copy_2d_contiguous_kernel
invert_permutation_kernel = _k.invert_permutation_kernel
count_out_of_range_kernel = _k.count_out_of_range_kernel
count_indexed_mismatch_kernel = _k.count_indexed_mismatch_kernel
count_nonfinite_kernel = _k.count_nonfinite_kernel
expand_csr_row_ids_kernel = _k.expand_csr_row_ids_kernel
permute_leaf_local_kernel = _k.permute_leaf_local_kernel
permute_leaf_factored_kernel = _k.permute_leaf_factored_kernel
per_box_absmax_tiled_kernel = _k.per_box_absmax_tiled_kernel
per_box_quantize_fp16_kernel = _k.per_box_quantize_fp16_kernel
per_box_unpack_fp16_kernel = _k.per_box_unpack_fp16_kernel
gather_unpack_fp16_boxes_kernel = _k.gather_unpack_fp16_boxes_kernel
_is_complex_dtype, _warp_tail_waste = _s._is_complex_dtype, _s._warp_tail_waste
_local_mem_budget_bytes = _s._local_mem_budget_bytes
_device_3d_box_wg_limits = _s._device_3d_box_wg_limits
_choose_contract_order = _s._choose_contract_order
_choose_multistage_contract_order = _s._choose_multistage_contract_order
_make_1d_sched, _make_2d_sched = _s._make_1d_sched, _s._make_2d_sched
contract_axis_schedule = _s.contract_axis_schedule
contract_last_axis_gpu_schedule = _s.contract_last_axis_gpu_schedule
fused_tensor_contract_schedule = _s.fused_tensor_contract_schedule
fused_3d_slab_contract_schedule = _s.fused_3d_slab_contract_schedule
fused_3d_box_contract_spec = _s.fused_3d_box_contract_spec
fused_3d_box_contract_plan = _s.fused_3d_box_contract_plan
fused_3d_box_contract_schedule = _s.fused_3d_box_contract_schedule
gather_leaf_particles_schedule = _s.gather_leaf_particles_schedule
per_box_absmax_schedule = _s.per_box_absmax_schedule
_MAX_I32_ELEMS: int = (1 << 31) - 1

_pack_int_to_inexact_schedule = _make_1d_sched(pack_int_to_inexact_kernel, "i")
invert_permutation_schedule = _make_1d_sched(invert_permutation_kernel, "i")
count_out_of_range_schedule = _make_1d_sched(count_out_of_range_kernel, "b")
count_indexed_mismatch_schedule = _make_1d_sched(count_indexed_mismatch_kernel, "b")
count_nonfinite_schedule = _make_1d_sched(count_nonfinite_kernel, "b")
modulo_int_schedule = _make_1d_sched(modulo_int_kernel, "i")
expand_csr_row_ids_schedule = _make_1d_sched(expand_csr_row_ids_kernel, "r")
transpose_2d_schedule = _make_2d_sched(transpose_2d_kernel, "j", "i")
gather_boxes_schedule = _make_2d_sched(gather_boxes_kernel, "i", "s")
scatter_boxes_schedule = _make_2d_sched(scatter_boxes_kernel, "i", "s")
scatter_add_leaf_particles_schedule = _make_2d_sched(
    scatter_add_leaf_particles_kernel, "leaf", "m"
)
copy_2d_contiguous_schedule = _make_2d_sched(copy_2d_contiguous_kernel, "i", "j")
permute_leaf_local_schedule = _make_2d_sched(permute_leaf_local_kernel, "leaf", "q")
permute_leaf_factored_schedule = _make_2d_sched(
    permute_leaf_factored_kernel, "leaf", "q"
)
per_box_quantize_fp16_schedule = _make_2d_sched(
    per_box_quantize_fp16_kernel, "b", "j"
)
per_box_unpack_fp16_schedule = _make_2d_sched(
    per_box_unpack_fp16_kernel, "b", "j", with_accumulate=True
)
gather_unpack_fp16_boxes_schedule = _make_2d_sched(
    gather_unpack_fp16_boxes_kernel, "i", "j", extra_group="c", with_accumulate=True
)


def _compute_aligned_chunk_boxes(
    batch_size: int, in_row_elems: int, out_row_elems: int,
    in_itemsize: int, out_itemsize: int, align_bytes: int,
    *, max_elems: int | None = None, min_multiple: int = 1,
) -> int | None:
    """Choose largest batch chunk size aligned for 64-bit OpenCL sub-buffers."""
    limit = int(_MAX_I32_ELEMS if max_elems is None else max_elems)
    max_boxes = limit // max(int(in_row_elems), int(out_row_elems), 1)
    if max_boxes < 1 or int(batch_size) < 1:
        return None
    al = max(1, int(align_bytes))
    step = math.lcm(
        al // math.gcd(al, max(1, int(in_row_elems) * int(in_itemsize))),
        al // math.gcd(al, max(1, int(out_row_elems) * int(out_itemsize))),
        max(1, int(min_multiple)),
    )
    chunk = (max_boxes // step) * step
    return None if chunk < step else min(chunk, int(batch_size))


def _sub_buffer_chunk_view(
    queue: _Q, arr: _A, box_start: int, box_count: int, row_shape: tuple[int, ...]
) -> _A | None:
    """Create a zero-copy ``offset == 0`` OpenCL sub-buffer view at 64-bit offset."""
    row_elems = int(math.prod(row_shape)) if row_shape else 1
    isz, base_off = int(arr.dtype.itemsize), int(getattr(arr, "offset", 0))
    byte_off = base_off + int(box_start) * row_elems * isz
    byte_sz = int(box_count) * row_elems * isz
    if byte_off == 0 and byte_sz == int(arr.nbytes) and base_off == 0:
        return arr.reshape((int(box_count), *row_shape))
    get_sub = getattr(arr.base_data, "get_sub_region", None)
    try:
        sub_buf = None if get_sub is None else get_sub(byte_off, byte_sz)
    except cl.Error:
        sub_buf = None
    if sub_buf is None:
        return None
    view = cla.Array(queue, (int(box_count), *row_shape), arr.dtype, data=sub_buf)
    for ev in getattr(arr, "events", ()):
        view.add_event(ev)
    return view


def _build_sub_buffer_pairs(
    queue: _Q, a: _A, b: _A, n_boxes: int, a_row: tuple[int, ...],
    b_row: tuple[int, ...], *, strict_after_first: bool = False,
) -> list[tuple[_A, _A]] | None:
    """Partition ``(a, b)`` along axis 0 into aligned zero-copy sub-buffer views."""
    align = max(1, int(getattr(queue.device, "mem_base_addr_align", 4096)) // 8)
    if int(getattr(a, "offset", 0)) % align or int(getattr(b, "offset", 0)) % align:
        return None
    chunk = _compute_aligned_chunk_boxes(
        n_boxes, int(math.prod(a_row)) if a_row else 1,
        int(math.prod(b_row)) if b_row else 1,
        a.dtype.itemsize, b.dtype.itemsize, align,
    )
    if chunk is None or chunk >= n_boxes:
        return None
    pairs: list[tuple[_A, _A]] = []
    for b0 in range(0, n_boxes, chunk):
        cnt = min(chunk, n_boxes - b0)
        a_sub = _sub_buffer_chunk_view(queue, a, b0, cnt, a_row)
        b_sub = _sub_buffer_chunk_view(queue, b, b0, cnt, b_row)
        if a_sub is None or b_sub is None:
            if strict_after_first and b0 > 0:
                raise RuntimeError(f"sub-buffer view failed [{b0}:{b0 + cnt}]")
            return None
        pairs.append((a_sub, b_sub))
    return pairs


def _launch_with_wg_fallback(
    sched_fn: Any, queue: _Q, transform_kind: str, wg_args: tuple[int, ...],
    cpu_args: tuple[int, ...], *, wait_for: _Wait,
    checking_once: tuple[str, ...] = (), **kwargs: Any,
) -> _Ev:
    """Launch *sched_fn* via ``Schedule.launch(..., auto_events=True)``."""
    kw = {
        "wait_for": wait_for or None, "checking_once": checking_once,
        "auto_events": True, **kwargs,
    }
    try:
        return sched_fn(transform_kind, *wg_args).launch(queue, **kw)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            return sched_fn("cpu", *cpu_args).launch(queue, **kw)
        raise


def _require_c_cl(
    arr: Any, name: str, *, dtype: Any = None, ndim: int | None = None,
    min_ndim: int | None = None, shape: tuple[int, ...] | None = None,
    size: int | None = None, contig: bool = True,
) -> None:
    """Validate that *arr* is a (C-contiguous) ``pyopencl.array.Array``."""
    if not isinstance(arr, cla.Array):
        raise TypeError(f"{name} must be a pyopencl.array.Array")
    for bad, msg in (
        (contig and not arr.flags.c_contiguous, "must be C-contiguous"),
        (dtype is not None and np.dtype(arr.dtype) != np.dtype(dtype), "bad dtype"),
        (ndim is not None and arr.ndim != ndim, f"ndim {arr.ndim} != {ndim}"),
        (min_ndim is not None and arr.ndim < min_ndim, f"ndim < {min_ndim}"),
        (shape is not None and arr.shape != shape, f"shape {arr.shape} != {shape}"),
        (size is not None and int(arr.size) != size, f"size {arr.size} != {size}"),
    ):
        if bad:
            raise ValueError(f"{name} {msg}")


def _resolve_out_array(
    queue: _Q, out_dev: _A | None, shape: tuple[int, ...], dtype: _DT, *,
    allocator: Any | None = None, accumulate: bool = False,
    require_dtype: bool = False, require_contig: bool = True,
    match_size_only: bool = False, name: str = "out_dev",
) -> _A:
    """Validate an existing device output array or allocate one."""
    shp = tuple(int(s) for s in shape)
    if out_dev is None:
        if accumulate:
            raise ValueError(f"accumulate=True requires {name} to be provided")
        return cla.empty(queue, shp, dtype=np.dtype(dtype), allocator=allocator)
    _require_c_cl(
        out_dev, name, dtype=np.dtype(dtype) if require_dtype else None,
        shape=None if match_size_only else shp,
        size=int(math.prod(shp)) if match_size_only else None,
        contig=require_contig,
    )
    return out_dev


def _noop_marker(
    queue: _Q, out_arr: _A, wait_for: _Wait, *extra_arrays: _A | None
) -> tuple[_A, _Ev]:
    """Enqueue a dependency marker for empty-domain ops and attach to *out_arr*."""
    evt = cl.enqueue_marker(
        queue, wait_for=collect_events(wait_for, out_arr, *extra_arrays) or None
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def _launch_op(
    sched_fn: Any, queue: _Q, transform: str, wait_for: _Wait, out_arr: _A, *,
    dims_2d: tuple[int, int] | None = None, extra_arrays: Sequence[_A | None] = (),
    checking_once: tuple[str, ...] = (), **kwargs: Any,
) -> tuple[_A, _Ev]:
    """Resolve 1D/2D WG size, launch *sched_fn* with fallback, and attach event."""
    tk, wg_sz = resolve_transform_kind(queue, transform)
    wg, cpu_wg = (
        ((wg_sz,), (1,)) if dims_2d is None else (
            (choose_gpu_2d_wg(queue, wg_sz, *dims_2d) if tk == "gpu" else (1, 1)),
            (1, 1),
        )
    )
    evt = _launch_with_wg_fallback(
        sched_fn, queue, tk, wg, cpu_wg,
        wait_for=collect_events(wait_for, out_arr, *extra_arrays),
        checking_once=checking_once, **kwargs,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def _chunk_offsets(queue: _Q, n_elems: int, transform_kind: str) -> tuple[int, _A]:
    """Partition ``0..n_elems`` into balanced block offsets for reductions."""
    if (n_total := int(n_elems)) > _MAX_I32_ELEMS:
        raise OverflowError(f"reduction size {n_total} exceeds int32 CSR limit")
    n_blks = max(1, min(n_total, 256 if transform_kind == "gpu" else 64))
    offs = np.linspace(0, n_total, n_blks + 1, dtype=np.int64).astype(np.int32)
    return n_blks, cla.to_device(queue, offs)


def _run_block_count(
    sched_fn: Any, queue: _Q, ragged_arg: str, flat: _A, *, transform: str,
    wait_for: _Wait, extra_arrays: tuple[_A, ...] = (), **kwargs: Any,
) -> int:
    """Run a ragged per-block ``int64`` reduction and sum block counts on host."""
    tk, wg_sz = resolve_transform_kind(queue, transform)
    n_blks, offs = _chunk_offsets(queue, int(flat.size), tk)
    counts = cla.empty(queue, (n_blks,), dtype=np.int64)
    evt = _launch_with_wg_fallback(
        sched_fn, queue, tk, (wg_sz,), (1,),
        wait_for=collect_events(wait_for, flat, offs, counts, *extra_arrays),
        out=counts, **{ragged_arg: Rows(flat, offsets=offs)}, **kwargs,
    )
    attach_event(counts, evt)
    return int(np.sum(counts.get(queue)))


def _cast_mats_for_fused(
    queue: _Q, mats: Sequence[_A], tf_dt: np.dtype, wait_for: _Wait
) -> list[_A]:
    """Promote factor matrices to common *tf_dt* on *queue* when needed."""
    if any(np.dtype(m.dtype) != tf_dt for m in mats) and (
        deps := collect_events(wait_for, *mats)
    ):
        cl.enqueue_barrier(queue, wait_for=deps)
    return [
        m if np.dtype(m.dtype) == tf_dt else m.astype(tf_dt, queue=queue)
        for m in mats
    ]


def _dev(queue: _Q, arr: _Arr, wait_for: _Wait = None) -> _A:
    """Ensure *arr* is a C-contiguous device array on *queue*."""
    return ensure_contiguous_device(queue, arr, wait_for=wait_for)


def _prep_3d_a2_t(
    queue: _Q, cur: _A, mats: Sequence[_A], out_arr: _A, tf_dt: np.dtype,
    tk: str, wait_for: _Wait, allocator: Any | None,
) -> tuple[list[_A], _A, list[_Ev]]:
    """Cast 3D matrices, transpose ``mats[2]``, and collect input/output events."""
    mats_c = _cast_mats_for_fused(queue, mats, tf_dt, wait_for)
    m2, cached = mats_c[2], getattr(mats_c[2], "_vol_cached_t_dev", None)
    if (
        isinstance(cached, cla.Array) and cached.flags.c_contiguous
        and cached.shape == (m2.shape[1], m2.shape[0])
        and np.dtype(cached.dtype) == tf_dt and cached.context == queue.context
    ):
        a2_t, t_evt = cached, None
    else:
        a2_t, t_evt = copy_2d_contiguous(
            queue, m2.T, transform=tk,
            wait_for=collect_events(wait_for, m2), allocator=allocator,
        )
    evts = collect_events(
        wait_for, [t_evt] if t_evt else None, cur, out_arr, *mats_c[:2], a2_t
    )
    return mats_c, a2_t, evts


def _try_launch_fused(
    sched: Any, queue: _Q, events: _Wait, *, cpu_fallback: Any = None, **kwargs: Any
) -> _Ev | None:
    """Launch a fused schedule with optional CPU fallback or ``None`` on reject."""
    kw = {"wait_for": events or None, "auto_events": True, **kwargs}
    try:
        return sched.launch(queue, **kw)
    except cl.LogicError as exc:
        if cpu_fallback is not None:
            if exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE:
                fb = cpu_fallback()
                if fb is not None:
                    return fb.launch(queue, **kw)
            raise
        if exc.code in (
            cl.status_code.INVALID_WORK_GROUP_SIZE,
            cl.status_code.INVALID_WORK_ITEM_SIZE,
        ):
            return None
        raise
    except FaultyCompilerError:
        return None


def _as_f32(queue: _Q, arr: _A) -> _A:
    """Cast *arr* to ``float32`` on *queue* if not already ``float32``."""
    dt = np.dtype(np.float32)
    return arr if arr.dtype == dt else arr.with_queue(queue).astype(dt, queue=queue)


def contract_axis(
    queue: _Q, x_dev: _Arr, mat_dev: _Arr, outer_size: int, n_in: int, n_out: int,
    inner_size: int, *, out_dev: _A | None = None, out_dtype: _DT | None = None,
    accumulate: bool = False, transform: str = "auto", wait_for: _Wait = None,
    allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Apply a 1D contraction ``(outer, n_in, inner) -> (outer, n_out, inner)``."""
    dims = (int(outer_size), int(n_in), int(n_out), int(inner_size))
    outer_size, n_in, n_out, inner_size = dims
    if min(dims) < 0:
        raise ValueError(f"dims must be non-negative: {dims}")
    x_arr, mat_arr = _dev(queue, x_dev), _dev(queue, mat_dev)
    if (
        mat_arr.shape != (n_out, n_in)
        or x_arr.size != outer_size * n_in * inner_size
    ):
        raise ValueError(f"shape mismatch: x={x_arr.shape}, mat={mat_arr.shape}")
    x_dt, mat_dt = np.dtype(x_arr.dtype), np.dtype(mat_arr.dtype)
    work_dt = np.result_type(x_dt, mat_dt)
    out_arr = _resolve_out_array(
        queue, out_dev, (outer_size, n_out, inner_size),
        np.dtype(out_dtype) if out_dtype is not None else work_dt,
        allocator=allocator, accumulate=accumulate, match_size_only=True,
    )
    out_dt = np.dtype(out_arr.dtype)
    events = collect_events(wait_for, x_arr, mat_arr, out_arr)
    if min(dims) == 0:
        if n_in == 0 and not accumulate and outer_size * n_out * inner_size > 0:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        return _noop_marker(queue, out_arr, events)
    tk, _ = resolve_transform_kind(queue, transform)
    take_r = _is_complex_dtype(work_dt) and not _is_complex_dtype(out_dt)
    if tk == "gpu" and inner_size == 1:
        params = _s._choose_last_axis_gpu_params(
            queue.device, outer_size, n_in, n_out, x_dt.itemsize
        )
        if params is not None:
            mat_t = cla.empty(queue, (n_in, n_out), mat_dt, allocator=allocator)
            mat_t, _ = _launch_op(
                transpose_2d_schedule, queue, "gpu", wait_for, mat_t,
                dims_2d=(n_out, n_in), extra_arrays=(mat_arr,),
                src=mat_arr, dst=mat_t,
            )
            evt = _try_launch_fused(
                contract_last_axis_gpu_schedule(*params), queue,
                collect_events(events, mat_t), n_in=n_in, n_out=n_out,
                x=x_arr.reshape(outer_size, n_in), mat_t=mat_t,
                out=out_arr.reshape(outer_size, n_out),
                take_real=take_r, accumulate=bool(accumulate),
            )
            if evt is not None:
                attach_event(out_arr, evt)
                return out_arr, evt
    return _launch_op(
        contract_axis_schedule, queue, transform, wait_for, out_arr,
        dims_2d=(inner_size, outer_size), extra_arrays=(x_arr, mat_arr),
        n_in=n_in, n_out=n_out, inner=inner_size,
        x=x_arr.reshape(outer_size, n_in, inner_size), mat=mat_arr,
        out=out_arr.reshape(outer_size, n_out, inner_size),
        take_real=take_r, accumulate=bool(accumulate),
    )


def _try_launch_fused_3d_box(
    queue: _Q, cur: _A, mats: Sequence[_A], out_arr: _A, batch_size: int,
    in_axes: tuple[int, ...], out_axes: tuple[int, ...], skw: dict[str, Any],
    tf_dt: np.dtype, tk: str, wait_for: _Wait, allocator: Any | None,
) -> _Ev | None:
    """Attempt 1-WG-per-box (or multi-box packed) fused GPU 3D contraction."""
    spec = fused_3d_box_contract_spec(in_axes, out_axes, boxes_per_wg="auto", **skw)
    if spec is None:
        return None
    box_sched, _n_c0, bpw = spec
    mats_c, a2_t, deps = _prep_3d_a2_t(
        queue, cur, mats, out_arr, tf_dt, tk, wait_for, allocator
    )
    c4, o4 = cur.reshape((batch_size, *in_axes)), out_arr.reshape(
        (batch_size, *out_axes)
    )
    ckw: dict[str, Any] = {"a0": mats_c[0], "a1": mats_c[1], "a2_t": a2_t}
    nb_bulk = (batch_size // bpw) * bpw if bpw > 1 and batch_size >= bpw else 0
    evt: _Ev | None = None
    if nb_bulk > 0:
        evt = _try_launch_fused(
            box_sched, queue, deps,
            x=c4[:nb_bulk].reshape((nb_bulk // bpw, bpw, *in_axes)),
            out=o4[:nb_bulk].reshape((nb_bulk // bpw, bpw, *out_axes)), **ckw,
        )
        if evt is None:
            return None
        deps = [evt]
    if (rem := batch_size - nb_bulk) > 0:
        one = (
            fused_3d_box_contract_spec(in_axes, out_axes, boxes_per_wg=1, **skw)
            if bpw > 1 else spec
        )
        assert one is not None
        evt = _try_launch_fused(
            one[0], queue, deps, x=c4[nb_bulk:].reshape((rem, 1, *in_axes)),
            out=o4[nb_bulk:].reshape((rem, 1, *out_axes)), **ckw,
        )
    return evt


def _try_fused_nd(
    queue: _Q, cur: _A, mats: Sequence[_A], out_arr: _A, dim: int, batch_size: int,
    in_axes: tuple[int, ...], out_axes: tuple[int, ...], x_dt: np.dtype,
    tf_dt: np.dtype, out_dt: np.dtype, work_dt: np.dtype, accumulate: bool,
    tk: str, order: str, wait_for: _Wait, allocator: Any | None,
) -> _Ev | None:
    """Try fused 3D-box, 3D-slab, and 2D/3D local/private schedules in order."""
    skw: dict[str, Any] = {
        "x_dtype": x_dt, "mat_dtype": tf_dt, "out_dtype": out_dt,
        "accumulate": bool(accumulate), "cl_device": queue.device,
    }
    n_in_tot, n_out_tot = int(math.prod(in_axes)), int(math.prod(out_axes))
    if dim == 3 and tk == "gpu" and max(n_in_tot, n_out_tot) >= 216:
        evt = _try_launch_fused_3d_box(
            queue, cur, mats, out_arr, batch_size, in_axes, out_axes,
            skw, tf_dt, tk, wait_for, allocator,
        )
        if evt is not None:
            return evt
    slab_ok = dim == 3 and tk == "gpu" and batch_size * out_axes[0] <= 33_554_432
    r2c_or_real = (not _is_complex_dtype(x_dt) and _is_complex_dtype(out_dt)) or (
        _is_complex_dtype(work_dt) and not _is_complex_dtype(out_dt)
    )
    prefer_slab = slab_ok and (n_in_tot >= 512 or (r2c_or_real and n_in_tot >= 343))
    slab_s = (
        fused_3d_slab_contract_schedule(in_axes, out_axes, **skw)
        if prefer_slab else None
    )
    sched = None if slab_s else fused_tensor_contract_schedule(
        dim, in_axes, out_axes, transform_kind=tk, order=order, **skw
    )
    if slab_s is None and sched is None and slab_ok and n_in_tot >= 343:
        slab_s = fused_3d_slab_contract_schedule(in_axes, out_axes, **skw)
    x_b, out_b = (
        cur.reshape((batch_size, *in_axes)), out_arr.reshape((batch_size, *out_axes))
    )
    if slab_s is not None:
        mats_c, a2_t, events = _prep_3d_a2_t(
            queue, cur, mats, out_arr, tf_dt, tk, wait_for, allocator
        )
        return _try_launch_fused(
            slab_s, queue, events, x=x_b, a0=mats_c[0], a1=mats_c[1],
            a2_t=a2_t, out=out_b,
        )
    if sched is None:
        return None
    mats_c = _cast_mats_for_fused(queue, mats, tf_dt, wait_for)
    fb = partial(
        fused_tensor_contract_schedule, dim, in_axes, out_axes,
        transform_kind="cpu", order=order, **skw,
    ) if tk == "gpu" else None
    return _try_launch_fused(
        sched, queue, collect_events(wait_for, cur, out_arr, *mats_c),
        cpu_fallback=fb, x=x_b, out=out_b,
        **{f"a{i}": m for i, m in enumerate(mats_c)},
    )


def tensor_contract_nd(
    queue: _Q, x_dev: _Arr, mats_dev: Sequence[_Arr], *, out_dev: _A | None = None,
    out_dtype: _DT | None = None, accumulate: bool = False,
    transform: str = "auto", wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Separable N-D tensor contraction along the trailing ``len(mats_dev)`` axes."""
    mats, dim, cur = [_dev(queue, m) for m in mats_dev], len(mats_dev), _dev(
        queue, x_dev
    )
    if dim < 1 or cur.ndim < dim:
        raise ValueError(f"invalid dim={dim} for x_dev ndim={cur.ndim}")
    batch_shape, in_axes = cur.shape[:-dim], tuple(int(s) for s in cur.shape[-dim:])
    for ax, mat in enumerate(mats):
        if mat.ndim != 2 or mat.shape[1] != in_axes[ax]:
            raise ValueError(f"mats_dev[{ax}] {mat.shape} != (*, {in_axes[ax]})")
    out_axes = tuple(int(m.shape[0]) for m in mats)
    final_shape = (*batch_shape, *out_axes)
    if out_dev is not None and out_dev.shape != final_shape:
        raise ValueError(f"out_dev shape {out_dev.shape} != expected {final_shape}")
    batch_size = int(math.prod(batch_shape)) if batch_shape else 1
    order = _choose_contract_order(in_axes, out_axes) if dim in (2, 3) else "fwd"
    fallback_out: _A | None = out_dev
    if dim in (2, 3) and batch_size > 0 and all(in_axes) and all(out_axes):
        tf_dt = np.result_type(*(np.dtype(m.dtype) for m in mats))
        x_dt = np.dtype(cur.dtype)
        work_dt = np.result_type(x_dt, tf_dt)
        out_arr = _resolve_out_array(
            queue, out_dev, final_shape,
            np.dtype(out_dtype) if out_dtype is not None else work_dt,
            allocator=allocator, accumulate=accumulate,
        )
        out_dt, fallback_out = np.dtype(out_arr.dtype), out_arr
        tk, _ = resolve_transform_kind(queue, transform)
        c_end = int(getattr(cur, "offset", 0)) // x_dt.itemsize
        o_end = int(getattr(out_arr, "offset", 0)) // out_dt.itemsize
        exceeds_i32 = max(
            c_end + batch_size * int(math.prod(in_axes)),
            o_end + batch_size * int(math.prod(out_axes)),
        ) > _MAX_I32_ELEMS
        if exceeds_i32 and batch_size > 1:
            pairs = _build_sub_buffer_pairs(
                queue, cur, out_arr, batch_size, in_axes, out_axes,
                strict_after_first=True,
            )
            if pairs:
                c_wait, c_evt = wait_for, None
                for x_sub, out_sub in pairs:
                    _, c_evt = tensor_contract_nd(
                        queue, x_sub, mats, out_dev=out_sub, out_dtype=out_dt,
                        accumulate=accumulate, transform=transform,
                        wait_for=c_wait, allocator=allocator,
                    )
                    c_wait = [c_evt]
                assert c_evt is not None
                attach_event(out_arr, c_evt)
                return out_arr, c_evt
        if not exceeds_i32:
            evt = _try_fused_nd(
                queue, cur, mats, out_arr, dim, batch_size, in_axes, out_axes,
                x_dt, tf_dt, out_dt, work_dt, accumulate, tk, order, wait_for,
                allocator,
            )
            if evt is not None:
                attach_event(out_arr, evt)
                return out_arr, evt
    ms_order = (
        _choose_multistage_contract_order(in_axes, out_axes)
        if dim in (2, 3) else "fwd"
    )
    cur_axes, cur_wait, last_evt = list(in_axes), wait_for, None
    ax_seq = list(reversed(range(dim))) if ms_order == "rev" else list(range(dim))
    for step_idx, ax in enumerate(ax_seq):
        is_last = step_idx == dim - 1
        outer_sz = batch_size * int(math.prod(cur_axes[:ax]))
        inner_sz = int(math.prod(cur_axes[ax + 1 :]))
        next_axes = [*cur_axes[:ax], out_axes[ax], *cur_axes[ax + 1 :]]
        target_out = fallback_out if is_last else None
        step_dt = out_dtype if is_last else np.result_type(cur.dtype, mats[ax].dtype)
        res_flat, last_evt = contract_axis(
            queue, cur, mats[ax], outer_sz, cur_axes[ax], out_axes[ax], inner_sz,
            out_dev=target_out, out_dtype=step_dt,
            accumulate=accumulate if is_last else False,
            transform=transform, wait_for=cur_wait, allocator=allocator,
        )
        cur = res_flat if is_last and target_out is not None else res_flat.reshape(
            (*batch_shape, *next_axes)
        )
        if not (is_last and target_out is not None):
            attach_event(cur, last_evt)
        cur_axes, cur_wait = next_axes, [last_evt]
    assert last_evt is not None
    return cur, last_evt


def pack_int_to_inexact(
    queue: _Q, src_dev: _A, dtype: _DT, *,
    transform: str = "auto", wait_for: _Wait = None,
) -> _A:
    """Pack and promote a possibly strided 1D integer device array on device."""
    out = cla.empty(queue, (int(src_dev.size),), dtype=np.dtype(dtype))
    return _launch_op(
        _pack_int_to_inexact_schedule, queue, transform, wait_for, out,
        extra_arrays=(src_dev,), src=src_dev, out=out,
    )[0]


def gather_boxes(
    queue: _Q, src_dev: _Arr, indices_dev: _Arr, *, out_dev: _A | None = None,
    transform: str = "auto", wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Gather selected box slices ``out[i, ...] = src[indices[i], ...]``."""
    src_arr, idx_arr = _dev(queue, src_dev), _dev(queue, indices_dev, wait_for)
    if idx_arr.ndim != 1:
        raise ValueError(f"indices_dev must be 1D, got shape {idx_arr.shape}")
    n_src_v, tail = int(src_arr.shape[0]), tuple(int(s) for s in src_arr.shape[1:])
    stride_v, n_sel_v = int(math.prod(tail)) if tail else 1, int(idx_arr.size)
    out_arr = _resolve_out_array(
        queue, out_dev, (n_sel_v, *tail), src_arr.dtype,
        allocator=allocator, require_contig=False,
    )
    return _launch_op(
        gather_boxes_schedule, queue, transform, wait_for, out_arr,
        dims_2d=(stride_v, n_sel_v), extra_arrays=(src_arr, idx_arr),
        checking_once=("indices",), stride=stride_v, indices=idx_arr,
        src=src_arr.reshape(n_src_v, stride_v),
        out=out_arr.reshape(n_sel_v, stride_v),
    )


def scatter_boxes(
    queue: _Q, src_dev: _Arr, indices_dev: _Arr, out_dev: _A, *,
    accumulate: bool = True, transform: str = "auto", wait_for: _Wait = None,
) -> tuple[_A, _Ev]:
    """Scatter (or add) box slices ``out[indices[i], ...] (+)= src[i, ...]``."""
    src_arr, idx_arr = _dev(queue, src_dev), _dev(queue, indices_dev, wait_for)
    _require_c_cl(out_dev, "out_dev", dtype=src_arr.dtype)
    if idx_arr.ndim != 1 or int(idx_arr.size) != int(src_arr.shape[0]):
        raise ValueError("indices_dev length must match src_dev.shape[0]")
    if src_arr.shape[1:] != out_dev.shape[1:]:
        raise ValueError("src_dev and out_dev must share identical trailing shapes")
    n_dst_v, n_sel_v = int(out_dev.shape[0]), int(idx_arr.size)
    stride_v = int(math.prod(src_arr.shape[1:])) if src_arr.ndim > 1 else 1
    return _launch_op(
        scatter_boxes_schedule, queue, transform, wait_for, out_dev,
        dims_2d=(stride_v, n_sel_v), extra_arrays=(src_arr, idx_arr),
        checking_once=("indices",), stride=stride_v,
        src=src_arr.reshape(n_sel_v, stride_v), indices=idx_arr,
        out=out_dev.reshape(n_dst_v, stride_v), accumulate=bool(accumulate),
    )


def gather_leaf_particles(
    queue: _Q, values_dev: _Arr, gather_idx_dev: _Arr, *,
    weights_dev: _Arr | None = None, out_dev: _A | None = None,
    transform: str = "auto", wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)`` tensor layout."""
    val_arr, idx_arr = _dev(queue, values_dev), _dev(queue, gather_idx_dev, wait_for)
    w_arr = _dev(queue, weights_dev) if weights_dev is not None else None
    if val_arr.ndim != 2 or idx_arr.ndim != 2:
        raise ValueError(f"expected 2D inputs, got {val_arr.shape}, {idx_arr.shape}")
    n_ch_v, n_pts_v = val_arr.shape
    n_leaves_v, n_q_v = idx_arr.shape
    weighted = w_arr is not None
    out_dt = (
        np.result_type(val_arr.dtype, w_arr.dtype) if w_arr is not None
        else val_arr.dtype
    )
    out_arr = _resolve_out_array(
        queue, out_dev, (n_leaves_v, n_ch_v, n_q_v), out_dt,
        allocator=allocator, require_contig=False,
    )
    return _launch_op(
        lambda k, iwg, owg: gather_leaf_particles_schedule(
            k, iwg, weighted=weighted, outer_wg_size=owg
        ),
        queue, transform, wait_for, out_arr, dims_2d=(n_q_v, n_leaves_v),
        extra_arrays=(val_arr, idx_arr, w_arr), checking_once=("gather_idx",),
        n_ch=n_ch_v, n_pts=n_pts_v, n_q=n_q_v, values=val_arr, gather_idx=idx_arr,
        out=out_arr, **({"weights": w_arr} if weighted else {}),
    )


def scatter_add_leaf_particles(
    queue: _Q, box_values_dev: _Arr, gather_idx_dev: _Arr, out_dev: _A, *,
    accumulate: bool = True, transform: str = "auto", wait_for: _Wait = None,
) -> tuple[_A, _Ev]:
    """Scatter/add leaf values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``."""
    box_arr, idx_arr = _dev(queue, box_values_dev), _dev(
        queue, gather_idx_dev, wait_for
    )
    _require_c_cl(out_dev, "out_dev", ndim=2)
    if box_arr.ndim != 3 or idx_arr.shape != (box_arr.shape[0], box_arr.shape[2]):
        raise ValueError("box_values_dev (3D) and gather_idx_dev shape mismatch")
    if out_dev.shape[0] != box_arr.shape[1]:
        raise ValueError("out_dev must have shape (n_ch, n_pts)")
    n_leaves_v, n_ch_v, n_q_v = box_arr.shape
    return _launch_op(
        scatter_add_leaf_particles_schedule, queue, transform, wait_for, out_dev,
        dims_2d=(n_q_v, n_leaves_v), extra_arrays=(box_arr, idx_arr),
        checking_once=("gather_idx",), n_ch=n_ch_v, n_pts=out_dev.shape[1],
        n_q=n_q_v, box_values=box_arr, gather_idx=idx_arr, out=out_dev,
        accumulate=bool(accumulate),
    )


def copy_2d_contiguous(
    queue: _Q, src_dev: _A, *, out_dev: _A | None = None, transform: str = "auto",
    wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Copy a 2D (e.g. Fortran-contiguous) device array into C-contiguous storage."""
    if not isinstance(src_dev, cla.Array) or src_dev.ndim != 2:
        raise ValueError("copy_2d_contiguous requires a 2D pyopencl.array.Array")
    nr, nc = src_dev.shape
    out_arr = _resolve_out_array(
        queue, out_dev, (nr, nc), src_dev.dtype, allocator=allocator
    )
    return _launch_op(
        copy_2d_contiguous_schedule, queue, transform, wait_for, out_arr,
        dims_2d=(nc, nr), extra_arrays=(src_dev,), ncols=nc,
        src=src_dev, out=out_arr,
    )


def invert_permutation(
    queue: _Q, mapped_ids_dev: _A, *, transform: str = "auto",
    wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Invert a 1D device permutation ``inv_ids[mapped_ids[i]] = i`` on device."""
    src_arr = _dev(queue, mapped_ids_dev, wait_for)
    if src_arr.ndim != 1:
        raise ValueError(f"mapped_ids_dev must be 1D, got shape {src_arr.shape}")
    out_arr = cla.empty(queue, (src_arr.size,), src_arr.dtype, allocator=allocator)
    return _launch_op(
        invert_permutation_schedule, queue, transform, wait_for, out_arr,
        extra_arrays=(src_arr,), mapped_ids=src_arr, inv_ids=out_arr,
    )


def count_out_of_range(
    queue: _Q, values_dev: _A, lo: int, hi: int, *,
    transform: str = "auto", wait_for: _Wait = None,
) -> int:
    """Count integer entries in *values_dev* outside ``[lo, hi)`` on device."""
    arr = _dev(queue, values_dev, wait_for)
    return 0 if arr.size == 0 else _run_block_count(
        count_out_of_range_schedule, queue, "vals", arr.ravel(),
        transform=transform, wait_for=wait_for, lo=np.int64(lo), hi=np.int64(hi),
    )


def count_indexed_mismatch(
    queue: _Q, values_dev: _A, indices_dev: _Arr, expected: int, *,
    transform: str = "auto", wait_for: _Wait = None,
) -> int:
    """Count entries where ``values_dev[indices_dev[i]] != expected`` on device."""
    vals = _dev(queue, values_dev, wait_for).ravel()
    idxs = _dev(queue, indices_dev, wait_for).ravel()
    return 0 if idxs.size == 0 else _run_block_count(
        count_indexed_mismatch_schedule, queue, "indices", idxs,
        transform=transform, wait_for=wait_for, extra_arrays=(vals,),
        values=vals, expected=np.int64(expected),
    )


def contains_nonfinite(
    queue: _Q, values_dev: _A, *, transform: str = "auto", wait_for: _Wait = None
) -> bool:
    """Return ``True`` if floating or complex *values_dev* contains NaN or Inf."""
    if values_dev.size == 0 or values_dev.dtype.kind not in "fc":
        return False
    arr = _dev(queue, values_dev, wait_for)
    return _run_block_count(
        count_nonfinite_schedule, queue, "vals", arr.ravel(), transform=transform,
        wait_for=wait_for, is_complex=bool(arr.dtype.kind == "c"),
    ) > 0


def modulo_int(
    queue: _Q, ids_dev: _A, divisor: int, *, out_dtype: _DT = np.int32,
    transform: str = "auto", wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Compute elementwise remainder ``ids_dev % divisor`` on device."""
    if (div := int(divisor)) <= 0:
        raise ValueError(f"divisor must be positive, got {divisor!r}")
    src_arr = _dev(queue, ids_dev, wait_for).ravel()
    n_val, target_dt = int(src_arr.size), np.dtype(out_dtype)
    events = collect_events(wait_for, src_arr)
    if n_val == 0:
        return _noop_marker(
            queue, cla.empty(queue, (0,), target_dt, allocator=allocator), events
        )
    src_dt = np.dtype(src_arr.dtype)
    if src_dt.kind not in "iu":
        raise TypeError(f"ids_dev must have integer dtype, got {src_dt}")
    if div > int(np.iinfo(src_dt).max):
        if div > int(np.iinfo(np.int64).max):
            raise ValueError(f"divisor {div} exceeds int64 range")
        if events:
            cl.enqueue_barrier(queue, wait_for=events)
        src_arr = src_arr.with_queue(queue).astype(np.int64, queue=queue)
        src_dt, events = np.dtype(np.int64), collect_events(events, src_arr)
    work_arr = cla.empty(queue, (n_val,), src_dt, allocator=allocator)
    work_arr, evt = _launch_op(
        modulo_int_schedule, queue, transform, events, work_arr,
        extra_arrays=(src_arr,), ids=src_arr, divisor=src_dt.type(div), out=work_arr,
    )
    if np.dtype(work_arr.dtype) != target_dt:
        return _noop_marker(queue, work_arr.astype(target_dt, queue=queue), [evt])
    return work_arr, evt


def expand_csr_row_ids(
    queue: _Q, starts_dev: _Arr, n_entries: int, *, transform: str = "auto",
    wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Expand CSR *starts_dev* of length ``n_rows + 1`` into per-entry row IDs."""
    starts_arr = _dev(queue, starts_dev, wait_for).ravel()
    n_rows_v, n_entries = max(0, int(starts_arr.size) - 1), int(n_entries)
    out_arr = cla.empty(queue, (n_entries,), np.int32, allocator=allocator)
    if n_rows_v == 0 or n_entries == 0:
        return _noop_marker(queue, out_arr, wait_for, starts_arr)
    rids = cla.arange(queue, n_rows_v, dtype=np.int32)
    return _launch_op(
        expand_csr_row_ids_schedule, queue, transform, wait_for, out_arr,
        extra_arrays=(starts_arr, rids), row_ids=rids,
        out=Rows(out_arr, offsets=starts_arr),
    )


def permute_leaf_dofs(
    queue: _Q, src_dev: _Arr, local_perm_dev: _Arr, *,
    leaf_map_dev: _Arr | None = None, out_dev: _A | None = None,
    transform: str = "auto", wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Permute ``(n_leaves, n_q)`` leaf DOFs via ``local_perm`` and ``leaf_map``."""
    src_arr = _dev(queue, src_dev, wait_for)
    if src_arr.ndim != 2:
        raise ValueError(f"src_dev must be 2D, got {src_arr.shape}")
    n_leaves_v, n_q_v = src_arr.shape
    local_arr = _dev(queue, local_perm_dev, wait_for).ravel()
    if local_arr.size != n_q_v:
        raise ValueError(f"local_perm_dev size {local_arr.size} != n_q={n_q_v}")
    leaf_arr = (
        _dev(queue, leaf_map_dev, wait_for).ravel()
        if leaf_map_dev is not None else None
    )
    if leaf_arr is not None and leaf_arr.size != n_leaves_v:
        raise ValueError(f"leaf_map_dev size {leaf_arr.size} != {n_leaves_v}")
    out_arr = _resolve_out_array(
        queue, out_dev, (n_leaves_v, n_q_v), src_arr.dtype, allocator=allocator
    )
    sfn, co, ekw = (
        (permute_leaf_local_schedule, ("local_perm",), {}) if leaf_arr is None
        else (
            permute_leaf_factored_schedule, ("leaf_map", "local_perm"),
            {"leaf_map": leaf_arr},
        )
    )
    return _launch_op(
        sfn, queue, transform, wait_for, out_arr, dims_2d=(n_q_v, n_leaves_v),
        extra_arrays=(src_arr, local_arr, leaf_arr), checking_once=co,
        n_q=n_q_v, src=src_arr, local_perm=local_arr, out=out_arr, **ekw,
    )


def attach_transposed_2d_cache(
    queue: _Q, mat_dev: _A, *, host_mat: np.ndarray | None = None
) -> _A:
    """Attach a precomputed C-contiguous transpose onto an immutable 2D matrix."""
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
    queue: _Q, x_dev: _Arr, *, out_bits_dev: _A | None = None,
    scales_dev: _A | None = None, transform: str = "auto", wait_for: _Wait = None,
    allocator: Any | None = None,
) -> tuple[_A, _A, _Ev]:
    """Pack a device ``(n_boxes, *box_shape)`` array into per-box IEEE-754 fp16."""
    x_arr = _as_f32(queue, _dev(queue, x_dev, wait_for))
    if x_arr.ndim < 2:
        raise ValueError(f"x_dev must have ndim >= 2, got {x_arr.shape}")
    n_boxes = int(x_arr.shape[0])
    box_shape = tuple(int(s) for s in x_arr.shape[1:])
    n_elem = int(math.prod(box_shape))
    bits_arr = _resolve_out_array(
        queue, out_bits_dev, (n_boxes, *box_shape), np.uint16,
        allocator=allocator, require_dtype=True, name="out_bits_dev",
    )
    sc_arr = _resolve_out_array(
        queue, scales_dev, (n_boxes,), np.float32,
        allocator=allocator, require_dtype=True, name="scales_dev",
    )
    events = collect_events(wait_for, x_arr, bits_arr, sc_arr)
    if n_boxes == 0 or n_elem == 0:
        if n_boxes > 0:
            sc_arr.fill(np.float32(0.0), queue=queue)
            events.extend(getattr(sc_arr, "events", ()))
        _, evt = _noop_marker(queue, bits_arr, events)
        attach_event(sc_arr, evt)
        return bits_arr, sc_arr, evt
    tk, _ = resolve_transform_kind(queue, transform)
    x_2d, bits_2d = x_arr.reshape(n_boxes, n_elem), bits_arr.reshape(n_boxes, n_elem)

    def _absmax(x_s: _A, sc_s: _A, w: list[_Ev]) -> _Ev:
        try:
            return per_box_absmax_schedule(tk, 16, 4).launch(
                queue, x=x_s, scales=sc_s, wait_for=w or None
            )
        except cl.RuntimeError:
            if tk != "gpu":
                raise
            return per_box_absmax_schedule("cpu", 16, 4).launch(
                queue, x=x_s, scales=sc_s, wait_for=w or None
            )

    if n_boxes * n_elem > _MAX_I32_ELEMS:
        pairs = _build_sub_buffer_pairs(queue, x_arr, sc_arr, n_boxes, (n_elem,), ())
        if pairs:
            max_evts = [_absmax(xs, ss, events) for xs, ss in pairs]
        else:
            max_evts, step = [], max(1, _MAX_I32_ELEMS // max(n_elem, 1))
            for b0 in range(0, n_boxes, step):
                cb = min(step, n_boxes - b0)
                x_t = cla.empty(queue, (cb, n_elem), np.float32, allocator=allocator)
                sc_t = cla.empty(queue, (cb,), np.float32, allocator=allocator)
                ev_cp = cl.enqueue_copy(
                    queue, x_t.base_data, x_arr.base_data,
                    src_offset=int(x_arr.offset) + b0 * n_elem * 4,
                    byte_count=cb * n_elem * 4, wait_for=events or None,
                )
                ev_m = _absmax(x_t, sc_t, [ev_cp])
                max_evts.append(cl.enqueue_copy(
                    queue, sc_arr.base_data, sc_t.base_data, byte_count=cb * 4,
                    dst_offset=int(sc_arr.offset) + b0 * 4, wait_for=[ev_m],
                ))
        evt_max = cl.enqueue_marker(queue, wait_for=max_evts)
    else:
        evt_max = _absmax(x_2d, sc_arr, events)
    bits_arr, evt = _launch_op(
        per_box_quantize_fp16_schedule, queue, tk, [evt_max], bits_arr,
        dims_2d=(n_elem, n_boxes), n_q=n_elem,
        x=x_2d, scales=sc_arr, out_bits=bits_2d,
    )
    attach_event(sc_arr, evt)
    return bits_arr, sc_arr, evt


def per_box_unpack_fp16(
    queue: _Q, in_bits_dev: _Arr, scales_dev: _Arr, *, out_dev: _A | None = None,
    accumulate: bool = False, transform: str = "auto", wait_for: _Wait = None,
    allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Unpack per-box rescaled binary16 ``uint16`` storage to ``float32``."""
    bits_arr = _dev(queue, in_bits_dev, wait_for)
    if bits_arr.ndim < 2 or np.dtype(bits_arr.dtype) != np.dtype(np.uint16):
        raise ValueError(f"in_bits_dev must be uint16 ndim>=2, got {bits_arr.shape}")
    sc_arr = _as_f32(queue, _dev(queue, scales_dev, wait_for).ravel())
    n_boxes = int(bits_arr.shape[0])
    box_shape = tuple(int(s) for s in bits_arr.shape[1:])
    n_elem = int(math.prod(box_shape))
    if sc_arr.size != n_boxes:
        raise ValueError(f"scales_dev size {sc_arr.size} != n_boxes={n_boxes}")
    out_arr = _resolve_out_array(
        queue, out_dev, (n_boxes, *box_shape), np.float32,
        allocator=allocator, accumulate=accumulate, require_dtype=True,
    )
    if n_boxes == 0 or n_elem == 0:
        return _noop_marker(queue, out_arr, wait_for, bits_arr, sc_arr)
    return _launch_op(
        partial(per_box_unpack_fp16_schedule, accumulate=accumulate),
        queue, transform, wait_for, out_arr, dims_2d=(n_elem, n_boxes),
        extra_arrays=(bits_arr, sc_arr), n_q=n_elem, scales=sc_arr,
        in_bits=bits_arr.reshape(n_boxes, n_elem),
        y=out_arr.reshape(n_boxes, n_elem),
    )


def gather_unpack_fp16_boxes(
    queue: _Q, in_bits_dev: _A, scales_dev: _A, indices_dev: _Arr, *,
    out_dev: _A | None = None, accumulate: bool = False, transform: str = "auto",
    wait_for: _Wait = None, allocator: Any | None = None,
) -> tuple[_A, _Ev]:
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``."""
    _require_c_cl(in_bits_dev, "in_bits_dev", dtype=np.uint16, min_ndim=3)
    _require_c_cl(
        scales_dev, "scales_dev", dtype=np.float32, shape=in_bits_dev.shape[:2]
    )
    idx_arr = _dev(queue, indices_dev, wait_for).ravel()
    if idx_arr.dtype != np.int32:
        idx_arr = idx_arr.astype(np.int32, queue=queue)
    n_src_v, n_ch_v = int(in_bits_dev.shape[0]), int(in_bits_dev.shape[1])
    box_shape = tuple(int(s) for s in in_bits_dev.shape[2:])
    n_elem, n_sel_v = int(math.prod(box_shape)), int(idx_arr.size)
    out_arr = _resolve_out_array(
        queue, out_dev, (n_sel_v, n_ch_v, *box_shape), np.float32,
        allocator=allocator, accumulate=accumulate, require_dtype=True,
    )
    if n_sel_v == 0 or n_ch_v == 0 or n_elem == 0:
        return _noop_marker(
            queue, out_arr, wait_for, in_bits_dev, scales_dev, idx_arr
        )
    return _launch_op(
        partial(gather_unpack_fp16_boxes_schedule, accumulate=accumulate),
        queue, transform, wait_for, out_arr, dims_2d=(n_elem, n_sel_v),
        extra_arrays=(in_bits_dev, scales_dev, idx_arr), checking_once=("indices",),
        n_ch=n_ch_v, n_q=n_elem, scales=scales_dev, indices=idx_arr,
        in_bits=in_bits_dev.reshape(n_src_v, n_ch_v, n_elem),
        y=out_arr.reshape(n_sel_v, n_ch_v, n_elem),
    )


for _k_nm, _v_obj in list(globals().items()):
    if not _k_nm.startswith("_") and getattr(
        _v_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _v_obj.__module__ = __name__
del _k_nm, _v_obj
