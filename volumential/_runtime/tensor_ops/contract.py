# SPDX-License-Identifier: MIT
"""OpenCL device wrappers for 1D and fused multi-axis tensor contractions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty.backends.known_faults import FaultyCompilerError

from volumential._runtime.device import (
    attach_event,
    cl,
    cla,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops._common import (
    _MAX_I32_ELEMS,
    _choose_contract_order,
    _choose_multistage_contract_order,
    _compute_aligned_chunk_boxes,
    _is_complex_dtype,
    _pkg_attr,
    _sub_buffer_chunk_view,
)
from volumential._runtime.tensor_ops.ops import (
    _is_wg_logic_error,
    _launch_2d,
    _resolve_out_array,
    copy_2d_contiguous,
)
from volumential._runtime.tensor_ops.schedules import (
    _choose_last_axis_gpu_params,
    contract_axis_schedule,
    contract_last_axis_gpu_schedule,
    fused_3d_box_contract_spec,
    fused_3d_slab_contract_schedule,
    fused_tensor_contract_schedule,
    transpose_2d_schedule,
)


if TYPE_CHECKING:
    import pyopencl.array


def _cast_mats_for_fused(
    queue: cl.CommandQueue,
    mats: Sequence[pyopencl.array.Array],
    tf_dtype: np.dtype,
    wait_for: Sequence[cl.Event] | None,
) -> list[pyopencl.array.Array]:
    """Promote factor matrices to common *tf_dtype* on *queue* when needed."""
    if any(np.dtype(m.dtype) != tf_dtype for m in mats):
        cast_deps = collect_events(wait_for, *mats)
        if cast_deps:
            cl.enqueue_barrier(queue, wait_for=cast_deps)
    return [
        m if np.dtype(m.dtype) == tf_dtype else m.astype(tf_dtype, queue=queue)
        for m in mats
    ]


def _get_or_transpose_a2(
    queue: cl.CommandQueue,
    m2_arr: pyopencl.array.Array,
    tf_dtype: np.dtype,
    transform_kind: str,
    wait_for: Sequence[cl.Event] | None,
    allocator: Any | None,
) -> tuple[pyopencl.array.Array, cl.Event | None]:
    """Return cached C-contiguous transpose of *m2_arr* or compute it on device."""
    cached_t = getattr(m2_arr, "_vol_cached_t_dev", None)
    if (
        isinstance(cached_t, cla.Array)
        and cached_t.flags.c_contiguous
        and cached_t.shape == (m2_arr.shape[1], m2_arr.shape[0])
        and np.dtype(cached_t.dtype) == tf_dtype
        and cached_t.context == queue.context
    ):
        return cached_t, None
    return copy_2d_contiguous(
        queue,
        m2_arr.T,
        transform=transform_kind,
        wait_for=collect_events(wait_for, m2_arr),
        allocator=allocator,
    )


def contract_axis(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array | np.ndarray,
    mat_dev: pyopencl.array.Array | np.ndarray,
    outer_size: int,
    n_in: int,
    n_out: int,
    inner_size: int,
    *,
    out_dev: pyopencl.array.Array | None = None,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
    """Apply a 1D contraction ``(outer, n_in, inner) -> (outer, n_out, inner)``.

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
    outer_size, n_in, n_out, inner_size = (
        int(outer_size),
        int(n_in),
        int(n_out),
        int(inner_size),
    )
    if outer_size < 0 or n_in < 0 or n_out < 0 or inner_size < 0:
        raise ValueError(
            "contraction dimensions must be non-negative; got "
            f"outer_size={outer_size}, n_in={n_in}, "
            f"n_out={n_out}, inner_size={inner_size}"
        )

    x_arr = ensure_contiguous_device(queue, x_dev)
    mat_arr = ensure_contiguous_device(queue, mat_dev)
    if mat_arr.shape != (n_out, n_in):
        raise ValueError(
            f"mat_dev shape {mat_arr.shape} does not match "
            f"(n_out={n_out}, n_in={n_in})"
        )
    if x_arr.size != outer_size * n_in * inner_size:
        raise ValueError(
            f"x_dev size {x_arr.size} does not match "
            f"outer*n_in*inner = {outer_size}*{n_in}*{inner_size}"
        )

    x_dtype, mat_dtype = np.dtype(x_arr.dtype), np.dtype(mat_arr.dtype)
    work_dtype = np.result_type(x_dtype, mat_dtype)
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
        resolved_out_dtype, out_arr = np.dtype(out_dev.dtype), out_dev
    else:
        resolved_out_dtype = (
            np.dtype(out_dtype) if out_dtype is not None else work_dtype
        )
        out_arr = _resolve_out_array(
            queue,
            None,
            (outer_size, n_out, inner_size),
            resolved_out_dtype,
            allocator=allocator,
            accumulate=accumulate,
        )

    events = collect_events(wait_for, x_arr, mat_arr, out_arr)
    if outer_size == 0 or n_out == 0 or inner_size == 0 or n_in == 0:
        if (
            n_in == 0
            and not accumulate
            and outer_size > 0
            and n_out > 0
            and inner_size > 0
        ):
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, _wg_size = resolve_transform_kind(queue, transform)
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
            mat_t_arr, _ = _launch_2d(
                transpose_2d_schedule,
                queue,
                "gpu",
                n_out,
                n_in,
                wait_for,
                mat_t_arr,
                extra_arrays=(mat_arr,),
                src=mat_arr,
                dst=mat_t_arr,
            )
            try:
                evt = contract_last_axis_gpu_schedule(cap, wc, tb).launch(
                    queue,
                    wait_for=collect_events(events, mat_t_arr) or None,
                    auto_events=True,
                    n_in=n_in,
                    n_out=n_out,
                    x=x_arr.reshape(outer_size, n_in),
                    mat_t=mat_t_arr,
                    out=out_arr.reshape(outer_size, n_out),
                    take_real=take_real,
                    accumulate=bool(accumulate),
                )
                attach_event(out_arr, evt)
                return out_arr, evt
            except cl.LogicError as exc:
                if not _is_wg_logic_error(exc):
                    raise
            except FaultyCompilerError:
                pass

    return _launch_2d(
        contract_axis_schedule,
        queue,
        transform,
        inner_size,
        outer_size,
        wait_for,
        out_arr,
        extra_arrays=(x_arr, mat_arr),
        n_in=n_in,
        n_out=n_out,
        inner=inner_size,
        x=x_arr.reshape(outer_size, n_in, inner_size),
        mat=mat_arr,
        out=out_arr.reshape(outer_size, n_out, inner_size),
        take_real=take_real,
        accumulate=bool(accumulate),
    )


def _try_launch_fused_3d_box(
    queue: cl.CommandQueue,
    cur: pyopencl.array.Array,
    mats: Sequence[pyopencl.array.Array],
    out_arr: pyopencl.array.Array,
    batch_size: int,
    in_axes: tuple[int, ...],
    out_axes: tuple[int, ...],
    x_dtype: np.dtype,
    tf_dtype: np.dtype,
    resolved_out_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wait_for: Sequence[cl.Event] | None,
    allocator: Any | None,
) -> cl.Event | None:
    """Attempt 1-WG-per-box (or multi-box packed) fused GPU 3D contraction."""
    spec_kw: dict[str, Any] = {
        "x_dtype": x_dtype,
        "mat_dtype": tf_dtype,
        "out_dtype": resolved_out_dtype,
        "accumulate": bool(accumulate),
        "cl_device": queue.device,
    }
    box_spec = fused_3d_box_contract_spec(
        in_axes, out_axes, boxes_per_wg="auto", **spec_kw
    )
    if box_spec is None:
        return None
    box_sched, _n_c0, bpw = box_spec
    mats_cast = _cast_mats_for_fused(queue, mats, tf_dtype, wait_for)
    a2_t, t_evt = _get_or_transpose_a2(
        queue, mats_cast[2], tf_dtype, transform_kind, wait_for, allocator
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
        common: dict[str, Any] = {
            "a0": mats_cast[0],
            "a1": mats_cast[1],
            "a2_t": a2_t,
            "auto_events": True,
        }
        if bpw > 1 and batch_size >= bpw:
            nb_bulk = (batch_size // bpw) * bpw
            nb_rem = batch_size - nb_bulk
            evt = box_sched.launch(
                queue,
                wait_for=events or None,
                x=cur_4d[:nb_bulk].reshape((nb_bulk // bpw, bpw, *in_axes)),
                out=out_4d[:nb_bulk].reshape((nb_bulk // bpw, bpw, *out_axes)),
                **common,
            )
            if nb_rem > 0:
                rem_spec = fused_3d_box_contract_spec(
                    in_axes, out_axes, boxes_per_wg=1, **spec_kw
                )
                assert rem_spec is not None
                evt = rem_spec[0].launch(
                    queue,
                    wait_for=[evt],
                    x=cur_4d[nb_bulk:].reshape((nb_rem, 1, *in_axes)),
                    out=out_4d[nb_bulk:].reshape((nb_rem, 1, *out_axes)),
                    **common,
                )
            return evt
        launch_sched = box_sched
        if bpw > 1:
            one_spec = fused_3d_box_contract_spec(
                in_axes, out_axes, boxes_per_wg=1, **spec_kw
            )
            assert one_spec is not None
            launch_sched = one_spec[0]
        return launch_sched.launch(
            queue,
            wait_for=events or None,
            x=cur_4d.reshape((batch_size, 1, *in_axes)),
            out=out_4d.reshape((batch_size, 1, *out_axes)),
            **common,
        )
    except cl.LogicError as exc:
        if not _is_wg_logic_error(exc):
            raise
        return None
    except FaultyCompilerError:
        return None


def tensor_contract_nd(
    queue: cl.CommandQueue,
    x_dev: pyopencl.array.Array | np.ndarray,
    mats_dev: Sequence[pyopencl.array.Array | np.ndarray],
    *,
    out_dev: pyopencl.array.Array | None = None,
    out_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[pyopencl.array.Array, cl.Event]:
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
    fallback_out_dev: pyopencl.array.Array | None = out_dev
    if (
        dim in (2, 3)
        and batch_size > 0
        and all(v > 0 for v in (*in_axes, *out_axes))
    ):
        tf_dtype = np.result_type(*(np.dtype(m.dtype) for m in mats))
        x_dtype = np.dtype(cur.dtype)
        work_dtype = np.result_type(x_dtype, tf_dtype)
        if out_dev is not None and not isinstance(out_dev, cla.Array):
            raise TypeError("out_dev must be a pyopencl.array.Array")
        resolved_out_dtype = (
            np.dtype(out_dev.dtype)
            if out_dev is not None
            else (np.dtype(out_dtype) if out_dtype is not None else work_dtype)
        )
        out_arr = _resolve_out_array(
            queue,
            out_dev,
            final_shape,
            resolved_out_dtype,
            allocator=allocator,
            accumulate=accumulate,
        )
        fallback_out_dev = out_arr

        transform_kind, _ = resolve_transform_kind(queue, transform)
        is_r2c = not _is_complex_dtype(x_dtype) and _is_complex_dtype(
            resolved_out_dtype
        )
        take_real = _is_complex_dtype(work_dtype) and not _is_complex_dtype(
            resolved_out_dtype
        )
        n_in_total, n_out_total = int(math.prod(in_axes)), int(math.prod(out_axes))

        # Guard fused Const[int]-stride kernels (which use 32-bit element offsets
        # and 32-bit Loopty x_offset/out_offset) against >= 2^31 element overflow
        # by chunking along the batch axis with zero-copy 64-bit OpenCL sub-buffers.
        cur_end_elem = (
            int(getattr(cur, "offset", 0)) // x_dtype.itemsize
            + batch_size * n_in_total
        )
        out_end_elem = (
            int(getattr(out_arr, "offset", 0)) // resolved_out_dtype.itemsize
            + batch_size * n_out_total
        )
        exceeds_i32 = max(cur_end_elem, out_end_elem) > _pkg_attr(
            "_MAX_I32_ELEMS", _MAX_I32_ELEMS
        )
        if exceeds_i32 and batch_size > 1:
            align_bytes = max(
                1, int(getattr(queue.device, "mem_base_addr_align", 4096)) // 8
            )
            base_aligned = (
                int(getattr(cur, "offset", 0)) % align_bytes == 0
                and int(getattr(out_arr, "offset", 0)) % align_bytes == 0
            )
            chunk_boxes = (
                _compute_aligned_chunk_boxes(
                    batch_size,
                    n_in_total,
                    n_out_total,
                    x_dtype.itemsize,
                    resolved_out_dtype.itemsize,
                    align_bytes,
                )
                if base_aligned
                else None
            )
            if chunk_boxes is not None and chunk_boxes < batch_size:
                chunk_wait: Sequence[cl.Event] | None = wait_for
                chunk_evt: cl.Event | None = None
                sub_ok = True
                for b0 in range(0, batch_size, chunk_boxes):
                    b_cnt = min(chunk_boxes, batch_size - b0)
                    x_sub = _pkg_attr(
                        "_sub_buffer_chunk_view", _sub_buffer_chunk_view
                    )(queue, cur, b0, b_cnt, in_axes)
                    out_sub = _pkg_attr(
                        "_sub_buffer_chunk_view", _sub_buffer_chunk_view
                    )(queue, out_arr, b0, b_cnt, out_axes)
                    if x_sub is None or out_sub is None:
                        if b0 == 0:
                            sub_ok = False
                            break
                        raise RuntimeError(
                            "Failed to create aligned OpenCL sub-buffer view for "
                            f"tensor_contract_nd chunk [{b0}:{b0 + b_cnt}]"
                        )
                    _, chunk_evt = tensor_contract_nd(
                        queue,
                        x_sub,
                        mats,
                        out_dev=out_sub,
                        out_dtype=resolved_out_dtype,
                        accumulate=accumulate,
                        transform=transform,
                        wait_for=chunk_wait,
                        allocator=allocator,
                    )
                    chunk_wait = [chunk_evt]
                if sub_ok and chunk_evt is not None:
                    attach_event(out_arr, chunk_evt)
                    return out_arr, chunk_evt

        # Only enter fused 32-bit-indexed kernels when flat range fits in int32;
        # otherwise fall through to the native 64-bit Nat-strided contract_axis path.
        if not exceeds_i32:
            slab_grid_ok = batch_size * int(out_axes[0]) <= 33_554_432

            if (
                dim == 3
                and transform_kind == "gpu"
                and max(n_in_total, n_out_total) >= 216
            ):
                evt = _try_launch_fused_3d_box(
                    queue,
                    cur,
                    mats,
                    out_arr,
                    batch_size,
                    in_axes,
                    out_axes,
                    x_dtype,
                    tf_dtype,
                    resolved_out_dtype,
                    bool(accumulate),
                    transform_kind,
                    wait_for,
                    allocator,
                )
                if evt is not None:
                    attach_event(out_arr, evt)
                    return out_arr, evt

            sched_kw: dict[str, Any] = {
                "x_dtype": x_dtype,
                "mat_dtype": tf_dtype,
                "out_dtype": resolved_out_dtype,
                "accumulate": bool(accumulate),
                "cl_device": queue.device,
            }
            prefer_slab_3d = (
                dim == 3
                and transform_kind == "gpu"
                and slab_grid_ok
                and (
                    n_in_total >= 512
                    or ((is_r2c or take_real) and n_in_total >= 343)
                )
            )
            slab_sched = (
                fused_3d_slab_contract_schedule(in_axes, out_axes, **sched_kw)
                if prefer_slab_3d
                else None
            )
            sched = (
                fused_tensor_contract_schedule(
                    dim,
                    in_axes,
                    out_axes,
                    transform_kind=transform_kind,
                    order=order,
                    **sched_kw,
                )
                if slab_sched is None
                else None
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
                    in_axes, out_axes, **sched_kw
                )

            if slab_sched is not None:
                mats_cast = _cast_mats_for_fused(queue, mats, tf_dtype, wait_for)
                a2_t, t_evt = _get_or_transpose_a2(
                    queue,
                    mats_cast[2],
                    tf_dtype,
                    transform_kind,
                    wait_for,
                    allocator,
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
                    if not _is_wg_logic_error(exc):
                        raise
                except FaultyCompilerError:
                    pass

            if sched is not None:
                mats_cast = _cast_mats_for_fused(queue, mats, tf_dtype, wait_for)
                call_kw: dict[str, Any] = {
                    "x": cur.reshape((batch_size, *in_axes)),
                    "out": out_arr.reshape((batch_size, *out_axes)),
                    **{f"a{ax_i}": m_arr for ax_i, m_arr in enumerate(mats_cast)},
                }
                events = collect_events(wait_for, cur, out_arr, *mats_cast)
                launched_fused = False
                try:
                    evt = sched.launch(
                        queue, wait_for=events or None, auto_events=True, **call_kw
                    )
                    launched_fused = True
                except cl.LogicError as exc:
                    if (
                        transform_kind == "gpu"
                        and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
                    ):
                        cpu_sched = fused_tensor_contract_schedule(
                            dim,
                            in_axes,
                            out_axes,
                            transform_kind="cpu",
                            order=order,
                            **sched_kw,
                        )
                        if cpu_sched is None:
                            raise
                        evt = cpu_sched.launch(
                            queue,
                            wait_for=events or None,
                            auto_events=True,
                            **call_kw,
                        )
                        launched_fused = True
                    else:
                        raise
                except FaultyCompilerError:
                    pass
                if launched_fused:
                    attach_event(out_arr, evt)
                    return out_arr, evt

    # Multi-stage fallback (1D, >3D, empty axes, or oversized modes) in order.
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
        ax_in, ax_out = cur_axes[ax], out_axes[ax]
        inner_size = int(math.prod(cur_axes[ax + 1 :]))
        next_axes = [*cur_axes[:ax], ax_out, *cur_axes[ax + 1 :]]
        target_out = fallback_out_dev if is_last else None
        res_flat, last_evt = _pkg_attr("contract_axis", contract_axis)(
            queue,
            cur,
            mats[ax],
            outer_size,
            ax_in,
            ax_out,
            inner_size,
            out_dev=target_out,
            out_dtype=out_dtype
            if is_last
            else np.result_type(cur.dtype, mats[ax].dtype),
            accumulate=accumulate if is_last else False,
            transform=transform,
            wait_for=cur_wait,
            allocator=allocator,
        )
        if is_last and target_out is not None:
            cur = res_flat
        else:
            cur = res_flat.reshape((*batch_shape, *next_axes))
            attach_event(cur, last_evt)
        cur_axes, cur_wait = next_axes, [last_evt]

    assert last_evt is not None
    return cur, last_evt
