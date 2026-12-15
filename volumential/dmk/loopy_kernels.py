# SPDX-License-Identifier: MIT
"""Portable, shape-agnostic Loopty-backed OpenCL kernels for multilevel DMK.

This module implements the device-resident execution primitives for Dual-Space
Multilevel Kernel-Splitting (DMK) on OpenCL CPU and GPU devices using typed
:mod:`loopty` kernels and checked OpenCL schedules defined in
:mod:`volumential.dmk._dmk_loopty_kernels`:

1. :func:`contract_axis` and :func:`tensor_contract_nd`: shape-agnostic 1D
   batched tensor contractions chained across spatial axes (``O(n^4)`` in 3D,
   ``O(n^3)`` in 2D) covering ``P2Proxy``, ``Proxy2Parent``, ``Proxy2PW``,
   ``PW2Proxy``, ``Parent2Child``, and ``Proxy2P`` without per-order
   recompilation.
2. :func:`pw_colleague_translate` and
   :func:`pw_directional_colleague_translate`: diagonal CSR and factored 1D
   directional colleague plane-wave translation supporting both scalar
   (``n_in=1, n_out=1``) and matrix/dyadic (``n_in, n_out``, e.g. 2D/3D Stokes,
   3D Maxwell) Fourier symbols with 1D separable colleague shift tables.
3. :func:`gather_boxes`, :func:`scatter_boxes`, :func:`gather_leaf_particles`,
   and :func:`scatter_add_leaf_particles`: zero-host-copy tree hierarchy
   movement kernels.
4. :func:`box_dmk_directional_sog`, :func:`box_dmk_csr_sog`, and
   :func:`box_dmk_apply_laplacian_tail`: Box-DMK batched Sum-of-Gaussians
   sweeps and leaf Laplacian asymptotic tail evaluation.

All compiled Loopty callables are shared weakly per :class:`pyopencl.Context`
via :class:`weakref.WeakKeyDictionary` so OpenCL contexts are never leaked.
"""

from __future__ import annotations

import contextlib
import math
import weakref
from collections.abc import Sequence
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from loopty import Rows

from volumential.dmk._dmk_loopty_kernels import (
    contract_axis_schedule,
    csr_counts_from_starts_schedule,
    csr_sog_axis_schedule,
    csr_sog_reduce_schedule,
    fill_iota_i32_schedule,
    gather_boxes_schedule,
    gather_leaf_particles_schedule,
    leaf_laplacian_step_schedule,
    leaf_scaled_add_schedule,
    pw_axis_shift_schedule,
    pw_axis_shift_symbol_schedule,
    pw_colleague_translate_schedule,
    scatter_boxes_schedule,
    scatter_leaf_particles_schedule,
    sog_axis_reduce_schedule,
    sog_axis_sweep_schedule,
    split_optional_index_schedule,
    unpack_shift_ids_schedule,
)


# Process-wide weakref compiled-call cache keyed by cl.Context -> (key -> weakref(compiled))
# so live callers share compiled Loopty calls without retaining OpenCL contexts.
_DMK_EXECUTOR_CACHE: WeakKeyDictionary = WeakKeyDictionary()

_DEFAULT_GPU_WG_SIZE = 64


class DMKExecutorCache:
    """Owner object holding strong references to compiled DMK Loopty calls.

    Pass an instance as ``cache_owner`` (or let
    :class:`volumential.dmk.solver.DMKBoxTreeSolver` own
    its own cache) so compiled calls stay alive for the lifetime of the
    owner while remaining weakly shared across owners on the same OpenCL
    context.
    """

    def __init__(self) -> None:
        self._dmk_executors: dict[tuple[Any, ...], Any] = {}


def _get_cached_compiled(
    cache_owner: Any | None,
    queue: cl.CommandQueue,
    key: tuple[Any, ...],
    build_fn,
):
    """Return a compiled Loopty call shared weakly per OpenCL context."""
    ctx = queue.context
    local_cache: dict[tuple[Any, ...], Any] | None = None
    owner_key = (ctx, key)
    if cache_owner is not None:
        local_cache = getattr(cache_owner, "_dmk_executors", None)
        if local_cache is None:
            local_cache = {}
            cache_owner._dmk_executors = local_cache
        compiled = local_cache.get(owner_key)
        if compiled is not None:
            return compiled

    try:
        ctx_cache = _DMK_EXECUTOR_CACHE.get(ctx)
        if ctx_cache is None:
            ctx_cache = {}
            _DMK_EXECUTOR_CACHE[ctx] = ctx_cache
    except TypeError:
        ctx_cache = None

    if ctx_cache is not None:
        ref = ctx_cache.get(key)
        if ref is not None:
            shared = ref()
            if shared is not None and shared.queue == queue:
                if local_cache is not None:
                    local_cache[owner_key] = shared
                return shared

    compiled = build_fn()
    if ctx_cache is not None:
        with contextlib.suppress(TypeError):
            ctx_cache[key] = weakref.ref(compiled)
    if local_cache is not None:
        local_cache[owner_key] = compiled
    return compiled


def resolve_transform_kind(
    queue: cl.CommandQueue,
    requested: str = "auto",
    wg_size: int = _DEFAULT_GPU_WG_SIZE,
) -> tuple[str, int]:
    """Choose ``('cpu', 1)`` or ``('gpu', effective_wg_size)`` for *queue*.

    :arg requested: ``'auto'``, ``'cpu'``, or ``'gpu'``.
    :arg wg_size: desired 1D local work-group size for GPU transforms.
    :returns: ``(transform_kind, effective_wg_size)``.
    """
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown transform={requested!r}; expected 'auto', 'cpu', or 'gpu'"
        )
    if wg_size < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")

    device = getattr(queue, "device", None)
    max_wg = (
        int(getattr(device, "max_work_group_size", 256))
        if device is not None
        else 256
    )
    if device is not None:
        wi_sizes = getattr(device, "max_work_item_sizes", None)
        if wi_sizes:
            max_wg = min(max_wg, int(wi_sizes[0]))

    if requested == "cpu":
        return "cpu", 1

    eff_wg = min(int(wg_size), max_wg) if max_wg >= 1 else 0
    if requested == "gpu":
        if eff_wg < 1:
            return "cpu", 1
        return "gpu", eff_wg

    device_is_cpu = bool(device is not None and (device.type & cl.device_type.CPU))
    if device_is_cpu or eff_wg < 1:
        return "cpu", 1
    return "gpu", eff_wg


def _with_queue_if_detached(queue: cl.CommandQueue, arr: cla.Array) -> cla.Array:
    """Attach *queue* to a detached :class:`pyopencl.array.Array` without copying."""
    if arr.queue is None:
        return arr.with_queue(queue)
    return arr


def _as_contiguous_dev(
    queue: cl.CommandQueue,
    arr: cla.Array | np.ndarray,
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cla.Array:
    """Return *arr* as a C-contiguous device array, preserving offset views."""
    if isinstance(arr, cla.Array):
        if arr.flags.c_contiguous:
            return _with_queue_if_detached(queue, arr)
        if not arr.flags.forc:
            raise ValueError(
                "strided non-contiguous device arrays are not supported; "
                "pass a C- or Fortran-contiguous array"
            )
        if wait_for:
            cl.wait_for_events(list(wait_for))
        return cla.to_device(queue, np.ascontiguousarray(arr.get(queue=queue)))
    return cla.to_device(queue, np.ascontiguousarray(arr))


def _as_i32_dev(
    queue: cl.CommandQueue,
    arr: cla.Array | np.ndarray,
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cla.Array:
    """Return *arr* as a C-contiguous ``int32`` device array (zero-copy when already ``int32``)."""
    if isinstance(arr, cla.Array):
        dev = _as_contiguous_dev(queue, arr, wait_for=wait_for)
        if np.dtype(dev.dtype) == np.int32:
            return dev
        deps = _collect_events(wait_for, dev)
        if deps:
            cl.wait_for_events(deps)
        return dev.astype(np.int32, queue=queue)
    return cla.to_device(queue, np.ascontiguousarray(arr, dtype=np.int32))


def _arrays_overlap(a: cla.Array, b: cla.Array) -> bool:
    """Return True if two device arrays alias overlapping byte ranges."""
    if a.nbytes == 0 or b.nbytes == 0:
        return False
    if a.base_data != b.base_data:
        return False
    a_lo = int(a.offset)
    a_hi = a_lo + int(a.nbytes)
    b_lo = int(b.offset)
    b_hi = b_lo + int(b.nbytes)
    return a_lo < b_hi and b_lo < a_hi


def _collect_events(
    wait_for: Sequence[cl.Event] | None, *arrays: Any
) -> list[cl.Event]:
    """Collect OpenCL wait events from *wait_for* and input device arrays."""
    events: list[cl.Event] = []
    if wait_for:
        events.extend(wait_for)
    for arr in arrays:
        if isinstance(arr, cla.Array):
            events.extend(getattr(arr, "events", ()))
    return events


def _attach_event(arr: cla.Array, evt: cl.Event) -> None:
    """Attach *evt* to *arr* so downstream OpenCL operations synchronize."""
    if evt not in arr.events:
        arr.add_event(evt)


def _finish_event(
    queue: cl.CommandQueue, compiled: Any, fallback_wait: Sequence[cl.Event]
) -> cl.Event:
    """Return ``compiled.last_event`` or a synchronization marker if absent."""
    evt = compiled.last_event
    if evt is None:
        evt = cl.enqueue_marker(queue, wait_for=list(fallback_wait) or None)
    return evt


def _launch_with_cpu_fallback(
    transform_kind: str, wg_size: int, launch_fn
) -> cl.Event:
    """Invoke *launch_fn(kind, wg)*, falling back to CPU on invalid GPU work-group size."""
    try:
        return launch_fn(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            return launch_fn("cpu", 1)
        raise


# ---------------------------------------------------------------------------
# Internal device preprocessing helpers (zero host copy)
# ---------------------------------------------------------------------------


def _split_optional_neighbors_dev(
    queue: cl.CommandQueue,
    nbr_arr: cla.Array,
    *,
    transform_kind: str,
    wg_size: int,
    cache_owner: Any | None,
    wait_for: Sequence[cl.Event],
    allocator: Any | None,
) -> tuple[cla.Array, cla.Array, cl.Event]:
    """Split sentinel ``-1`` neighbor indices into ``(safe_idx, has_nbr, event)`` on device."""
    n = int(nbr_arr.size)
    safe_idx = cla.empty(queue, (n,), dtype=np.int32, allocator=allocator)
    has_nbr = cla.empty(queue, (n,), dtype=np.int32, allocator=allocator)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_split_optional_index", id(queue), kind, wg)
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: split_optional_index_schedule(kind, wg).compiled(queue),
        )
        compiled(
            wait_for=list(wait_for) or None,
            raw_idx=nbr_arr,
            safe_idx=safe_idx,
            has_nbr=has_nbr,
        )
        return _finish_event(queue, compiled, wait_for)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(safe_idx, evt)
    _attach_event(has_nbr, evt)
    return safe_idx, has_nbr, evt


def _csr_counts_from_starts_dev(
    queue: cl.CommandQueue,
    starts_arr: cla.Array,
    *,
    transform_kind: str,
    wg_size: int,
    cache_owner: Any | None,
    wait_for: Sequence[cl.Event],
    allocator: Any | None,
) -> tuple[cla.Array, cl.Event]:
    """Compute ``int64`` CSR row counts from ``int32`` CSR offsets on device."""
    n_rows = int(starts_arr.size) - 1
    counts = cla.empty(queue, (n_rows,), dtype=np.int64, allocator=allocator)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_csr_counts_from_starts", id(queue), kind, wg)
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: csr_counts_from_starts_schedule(kind, wg).compiled(queue),
        )
        compiled(
            wait_for=list(wait_for) or None,
            starts=starts_arr,
            counts=counts,
        )
        return _finish_event(queue, compiled, wait_for)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(counts, evt)
    return counts, evt


def _unpack_shift_ids_dev(
    queue: cl.CommandQueue,
    sid_arr: cla.Array,
    dim: int,
    *,
    transform_kind: str,
    wg_size: int,
    cache_owner: Any | None,
    wait_for: Sequence[cl.Event],
    allocator: Any | None,
) -> tuple[list[cla.Array], cl.Event]:
    """Unpack ``(n_pairs, dim)`` shift IDs into ``dim`` flat ``int32`` device arrays."""
    n_pairs = int(sid_arr.shape[0])
    sids = [
        cla.empty(queue, (n_pairs,), dtype=np.int32, allocator=allocator)
        for _ in range(dim)
    ]
    if n_pairs == 0:
        evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
        for arr in sids:
            _attach_event(arr, evt)
        return sids, evt

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_unpack_shift_ids", id(queue), dim, kind, wg)
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: unpack_shift_ids_schedule(dim, kind, wg).compiled(queue),
        )
        if dim == 2:
            compiled(
                wait_for=list(wait_for) or None,
                pair_shift_ids=sid_arr,
                sid0=sids[0],
                sid1=sids[1],
            )
        else:
            compiled(
                wait_for=list(wait_for) or None,
                pair_shift_ids=sid_arr,
                sid0=sids[0],
                sid1=sids[1],
                sid2=sids[2],
            )
        return _finish_event(queue, compiled, wait_for)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    for arr in sids:
        _attach_event(arr, evt)
    return sids, evt


def _fill_iota_i32_dev(
    queue: cl.CommandQueue,
    n_pairs: int,
    *,
    transform_kind: str,
    wg_size: int,
    cache_owner: Any | None,
    wait_for: Sequence[cl.Event],
    allocator: Any | None,
) -> tuple[cla.Array, cl.Event]:
    """Allocate and fill ``[0, 1, ..., n_pairs - 1]`` (``int32``) on device."""
    out = cla.empty(queue, (n_pairs,), dtype=np.int32, allocator=allocator)
    if n_pairs == 0:
        evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
        _attach_event(out, evt)
        return out, evt

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_fill_iota_i32", id(queue), kind, wg)
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: fill_iota_i32_schedule(kind, wg).compiled(queue),
        )
        compiled(wait_for=list(wait_for) or None, out=out)
        return _finish_event(queue, compiled, wait_for)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out, evt)
    return out, evt


# ---------------------------------------------------------------------------
# Kernel 1: Shape-agnostic 1D batched tensor contraction + N-D sweep wrapper
# ---------------------------------------------------------------------------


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
    cache_owner: Any | None = None,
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
    :arg cache_owner: optional compiled-call cache owner.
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

    x_arr = _as_contiguous_dev(queue, x_dev, wait_for=wait_for)
    mat_arr = _as_contiguous_dev(queue, mat_dev, wait_for=wait_for)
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

    if outer_size == 0 or n_out == 0 or inner_size == 0:
        evt = cl.enqueue_marker(
            queue, wait_for=_collect_events(wait_for, x_arr, mat_arr, out_arr)
        )
        _attach_event(out_arr, evt)
        return out_arr, evt
    if n_in == 0:
        deps = _collect_events(wait_for, x_arr, mat_arr, out_arr)
        if not accumulate:
            out_arr.fill(0, queue=queue, wait_for=deps)
            deps = _collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=deps)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    events = _collect_events(wait_for, x_arr, mat_arr, out_arr)
    x_3d = x_arr.reshape(outer_size, n_in, inner_size)
    out_3d = _with_queue_if_detached(queue, out_arr).reshape(
        outer_size, n_out, inner_size
    )

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_contract_axis",
            id(queue),
            x_dtype.str,
            mat_dtype.str,
            resolved_out_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: contract_axis_schedule(
                x_dtype,
                mat_dtype,
                resolved_out_dtype,
                accumulate=bool(accumulate),
                transform_kind=kind,
                wg_size=wg,
            ).compiled(queue),
        )
        compiled(wait_for=events or None, x=x_3d, mat=mat_arr, out=out_3d)
        return _finish_event(queue, compiled, events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out_arr, evt)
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
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Separable N-D tensor contraction along the trailing ``len(mats_dev)`` axes.

    Given ``x_dev`` of shape ``(*batch, n_in_0, ..., n_in_{d-1})`` and 1D
    factor matrices ``mats_dev[a]`` of shape ``(n_out_a, n_in_a)``, computes:

    .. math::

        \\text{out}[\\dots, i_0, \\dots, i_{d-1}]
        = \\sum_{p_0, \\dots, p_{d-1}}
          \\left(\\prod_{a=0}^{d-1} M_a[i_a, p_a]\\right)
          x[\\dots, p_0, \\dots, p_{d-1}]

    as ``d`` sequential 1D sweeps via :func:`contract_axis`.
    """
    mats = [_as_contiguous_dev(queue, m, wait_for=wait_for) for m in mats_dev]
    dim = len(mats)
    if dim < 1:
        raise ValueError("mats_dev must contain at least one matrix")

    cur = _as_contiguous_dev(queue, x_dev, wait_for=wait_for)
    if cur.ndim < dim:
        raise ValueError(
            f"x_dev ndim={cur.ndim} is smaller than len(mats_dev)={dim}"
        )

    batch_shape = cur.shape[:-dim]
    in_axes = list(cur.shape[-dim:])
    out_axes: list[int] = []
    for ax, mat in enumerate(mats):
        if mat.ndim != 2:
            raise ValueError(f"mats_dev[{ax}] must be 2D, got shape {mat.shape}")
        if mat.shape[1] != in_axes[ax]:
            raise ValueError(
                f"axis {ax} mismatch: x_dev has {in_axes[ax]}, "
                f"mats_dev[{ax}] has shape {mat.shape}"
            )
        out_axes.append(int(mat.shape[0]))

    final_shape = (*batch_shape, *out_axes)
    if out_dev is not None and out_dev.shape != final_shape:
        raise ValueError(
            f"out_dev shape {out_dev.shape} does not match expected {final_shape}"
        )

    batch_size = int(math.prod(batch_shape)) if batch_shape else 1
    cur_axes = list(in_axes)
    cur_wait: Sequence[cl.Event] | None = wait_for
    last_evt: cl.Event | None = None

    for ax in range(dim):
        is_last = ax == dim - 1
        outer_size = batch_size * int(math.prod(cur_axes[:ax]))
        n_in = cur_axes[ax]
        n_out = out_axes[ax]
        inner_size = int(math.prod(cur_axes[ax + 1 :]))
        next_axes = [*cur_axes[:ax], n_out, *cur_axes[ax + 1 :]]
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
            n_in,
            n_out,
            inner_size,
            out_dev=target_out,
            out_dtype=target_dtype,
            accumulate=use_accum,
            transform=transform,
            cache_owner=cache_owner,
            wait_for=cur_wait,
            allocator=allocator,
        )
        cur = (
            res_flat
            if is_last and target_out is not None
            else res_flat.reshape(next_shape)
        )
        if not (is_last and target_out is not None):
            _attach_event(cur, last_evt)
        cur_axes = next_axes
        cur_wait = [last_evt]

    assert last_evt is not None
    return cur, last_evt


# ---------------------------------------------------------------------------
# Kernel 2: Diagonal colleague plane-wave translation (scalar & matrix/dyadic)
# ---------------------------------------------------------------------------


def pw_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    shifts_1d_dev: cla.Array | Sequence[cla.Array | np.ndarray],
    csr_starts_dev: cla.Array | np.ndarray,
    pair_sbox_dev: cla.Array | np.ndarray,
    pair_shift_ids_dev: cla.Array | np.ndarray,
    out_pw_dev: cla.Array | None = None,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate diagonal colleague plane-wave translation on device."""
    src_arr = _as_contiguous_dev(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = _as_contiguous_dev(queue, symbol_dev, wait_for=wait_for)
    starts_arr = _as_i32_dev(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = _as_i32_dev(queue, pair_sbox_dev, wait_for=wait_for)
    sid_arr = _as_i32_dev(queue, pair_shift_ids_dev, wait_for=wait_for)

    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_src, n_in, *pw_shape) in 2D or 3D, got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_in = int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    n_k = int(math.prod(pw_shape))

    if (
        sym_arr.ndim != dim + 2
        or sym_arr.shape[1] != n_in
        or tuple(sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with "
            f"(n_out, n_in={n_in}, *pw_shape={pw_shape})"
        )
    n_out = int(sym_arr.shape[0])

    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(
            f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}"
        )
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = _as_contiguous_dev(queue, shifts_1d_dev, wait_for=wait_for)
        if shifts_stacked.ndim != 3 or shifts_stacked.shape[0] != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), "
                f"got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [
            _as_contiguous_dev(queue, s, wait_for=wait_for) for s in shifts_1d_dev
        ]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, expected (*, {pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    if sid_arr.ndim != 2 or int(sid_arr.shape[1]) != dim:
        raise ValueError(
            f"pair_shift_ids_dev must have shape (n_pairs_buf, {dim}), got {sid_arr.shape}"
        )
    n_pairs_buf = int(sbox_arr.size)
    if int(sid_arr.shape[0]) != n_pairs_buf:
        raise ValueError(
            "pair_sbox_dev and pair_shift_ids_dev must have the same length"
        )

    src_dtype = np.dtype(src_arr.dtype)
    sym_dtype = np.dtype(sym_arr.dtype)
    expected_out_shape = (n_tgt_boxes, n_out, *pw_shape)

    if out_pw_dev is not None:
        if not isinstance(out_pw_dev, cla.Array):
            raise TypeError("out_pw_dev must be a pyopencl.array.Array")
        if not out_pw_dev.flags.c_contiguous:
            raise ValueError("out_pw_dev must be C-contiguous")
        if out_pw_dev.shape != expected_out_shape:
            raise ValueError(
                f"out_pw_dev shape {out_pw_dev.shape} does not match expected {expected_out_shape}"
            )
        out_arr = out_pw_dev
        out_dtype = np.dtype(out_arr.dtype)
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_pw_dev to be provided")
        out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )

    events = _collect_events(
        wait_for,
        src_arr,
        sym_arr,
        starts_arr,
        sbox_arr,
        sid_arr,
        out_arr,
        *shift_list,
    )
    if n_tgt_boxes == 0 or n_k == 0 or n_out == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    counts_dev, evt_cnt = _csr_counts_from_starts_dev(
        queue,
        starts_arr,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=events,
        allocator=allocator,
    )
    sids_dev, evt_sid = _unpack_shift_ids_dev(
        queue,
        sid_arr,
        dim,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=events,
        allocator=allocator,
    )
    call_events = [*events, evt_cnt, evt_sid]
    out_q = _with_queue_if_detached(queue, out_arr)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_pw_translate",
            id(queue),
            dim,
            src_dtype.str,
            sym_dtype.str,
            shift_dtype.str,
            out_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: pw_colleague_translate_schedule(
                dim,
                src_dtype,
                sym_dtype,
                shift_dtype,
                out_dtype,
                accumulate=bool(accumulate),
                transform_kind=kind,
                wg_size=wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        kwargs: dict[str, Any] = {
            "src_pw": src_arr,
            "symbol": sym_arr,
            "shift0": shift_list[0],
            "shift1": shift_list[1],
            "pairs": counts_dev,
            "pair_sbox": Rows(sbox_arr, offsets=starts_arr),
            "pair_sid0": Rows(sids_dev[0], offsets=starts_arr),
            "pair_sid1": Rows(sids_dev[1], offsets=starts_arr),
            "out_pw": out_q,
        }
        if dim == 3:
            kwargs["shift2"] = shift_list[2]
            kwargs["pair_sid2"] = Rows(sids_dev[2], offsets=starts_arr)
        compiled(wait_for=call_events or None, **kwargs)
        return _finish_event(queue, compiled, call_events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out_arr, evt)
    return out_arr, evt


# ---------------------------------------------------------------------------
# Device-resident gather / scatter kernels for tree hierarchy movement
# ---------------------------------------------------------------------------


def gather_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    indices_dev: cla.Array | np.ndarray,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather selected box slices ``out[i, ...] = src[indices[i], ...]`` on device."""
    src_arr = _as_contiguous_dev(queue, src_dev, wait_for=wait_for)
    idx_arr = _as_i32_dev(queue, indices_dev, wait_for=wait_for)
    if idx_arr.ndim != 1:
        raise ValueError(f"indices_dev must be 1D, got shape {idx_arr.shape}")

    n_src = int(src_arr.shape[0])
    tail_shape = src_arr.shape[1:]
    stride = int(math.prod(tail_shape)) if tail_shape else 1
    n_sel = int(idx_arr.size)
    dtype = np.dtype(src_arr.dtype)

    if out_dev is None:
        out_arr = cla.empty(
            queue, (n_sel, *tail_shape), dtype=dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_sel, *tail_shape):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_sel, *tail_shape)}"
            )
        out_arr = out_dev

    events = _collect_events(wait_for, src_arr, idx_arr, out_arr)
    if n_sel == 0 or stride == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    src_2d = src_arr.reshape(n_src, stride)
    out_2d = _with_queue_if_detached(queue, out_arr).reshape(n_sel, stride)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_gather_boxes", id(queue), dtype.str, kind, wg)
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: gather_boxes_schedule(dtype, kind, wg)
            .compiled(queue)
            .checking_once(),
        )
        compiled(wait_for=events or None, src=src_2d, indices=idx_arr, out=out_2d)
        return _finish_event(queue, compiled, events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out_arr, evt)
    return out_arr, evt


def scatter_boxes(
    queue: cl.CommandQueue,
    src_dev: cla.Array | np.ndarray,
    indices_dev: cla.Array | np.ndarray,
    out_dev: cla.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Scatter (or add) box slices ``out[indices[i], ...] (+)= src[i, ...]`` on device.

    The destination indices in *indices_dev* must be pairwise distinct so no
    atomic operations are needed.
    """
    src_arr = _as_contiguous_dev(queue, src_dev, wait_for=wait_for)
    idx_arr = _as_i32_dev(queue, indices_dev, wait_for=wait_for)
    if not isinstance(out_dev, cla.Array) or not out_dev.flags.c_contiguous:
        raise ValueError("out_dev must be a C-contiguous pyopencl.array.Array")
    if idx_arr.ndim != 1 or int(idx_arr.size) != int(src_arr.shape[0]):
        raise ValueError("indices_dev length must match src_dev.shape[0]")
    if src_arr.shape[1:] != out_dev.shape[1:]:
        raise ValueError("src_dev and out_dev must share identical trailing shapes")

    n_dst = int(out_dev.shape[0])
    n_sel = int(idx_arr.size)
    stride = int(math.prod(src_arr.shape[1:])) if src_arr.ndim > 1 else 1
    dtype = np.dtype(out_dev.dtype)
    if np.dtype(src_arr.dtype) != dtype:
        raise ValueError("src_dev and out_dev must share identical dtype")

    events = _collect_events(wait_for, src_arr, idx_arr, out_dev)
    if n_sel == 0 or stride == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_dev, evt)
        return out_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    src_2d = src_arr.reshape(n_sel, stride)
    out_2d = _with_queue_if_detached(queue, out_dev).reshape(n_dst, stride)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = ("dmk_scatter_boxes", id(queue), dtype.str, bool(accumulate), kind, wg)
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: scatter_boxes_schedule(
                dtype,
                accumulate=bool(accumulate),
                transform_kind=kind,
                wg_size=wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(wait_for=events or None, src=src_2d, indices=idx_arr, out=out_2d)
        return _finish_event(queue, compiled, events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out_dev, evt)
    return out_dev, evt


def gather_leaf_particles(
    queue: cl.CommandQueue,
    values_dev: cla.Array | np.ndarray,
    gather_idx_dev: cla.Array | np.ndarray,
    *,
    weights_dev: cla.Array | np.ndarray | None = None,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Gather leaf particle values into ``(n_leaves, n_ch, n_q)`` tensor layout."""
    val_arr = _as_contiguous_dev(queue, values_dev, wait_for=wait_for)
    idx_arr = _as_i32_dev(queue, gather_idx_dev, wait_for=wait_for)
    w_arr = (
        _as_contiguous_dev(queue, weights_dev, wait_for=wait_for)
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

    n_ch = int(val_arr.shape[0])
    n_leaves, n_q = int(idx_arr.shape[0]), int(idx_arr.shape[1])
    val_dtype = np.dtype(val_arr.dtype)
    w_dtype = np.dtype(w_arr.dtype) if w_arr is not None else None

    if out_dev is None:
        out_dtype = (
            np.result_type(val_dtype, w_dtype) if w_dtype is not None else val_dtype
        )
        out_arr = cla.empty(
            queue, (n_leaves, n_ch, n_q), dtype=out_dtype, allocator=allocator
        )
    else:
        if out_dev.shape != (n_leaves, n_ch, n_q):
            raise ValueError(
                f"out_dev shape {out_dev.shape} does not match {(n_leaves, n_ch, n_q)}"
            )
        out_arr = out_dev
        out_dtype = np.dtype(out_arr.dtype)

    events = _collect_events(wait_for, val_arr, idx_arr, w_arr, out_arr)
    if n_leaves == 0 or n_ch == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    out_q = _with_queue_if_detached(queue, out_arr)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_gather_leaf_particles",
            id(queue),
            val_dtype.str,
            w_dtype.str if w_dtype is not None else None,
            out_dtype.str,
            kind,
            wg,
        )
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: gather_leaf_particles_schedule(
                val_dtype,
                w_dtype,
                out_dtype,
                transform_kind=kind,
                wg_size=wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        kw: dict[str, Any] = {}
        if w_arr is not None:
            kw["weights"] = w_arr
        compiled(
            wait_for=events or None,
            values=val_arr,
            gather_idx=idx_arr,
            out=out_q,
            **kw,
        )
        return _finish_event(queue, compiled, events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out_arr, evt)
    return out_arr, evt


def scatter_add_leaf_particles(
    queue: cl.CommandQueue,
    box_values_dev: cla.Array | np.ndarray,
    gather_idx_dev: cla.Array | np.ndarray,
    out_dev: cla.Array,
    *,
    accumulate: bool = True,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Scatter (or add) leaf box values ``(n_leaves, n_ch, n_q)`` into ``(n_ch, n_pts)``.

    Each leaf must own disjoint particle indices in *gather_idx_dev*.
    """
    box_arr = _as_contiguous_dev(queue, box_values_dev, wait_for=wait_for)
    idx_arr = _as_i32_dev(queue, gather_idx_dev, wait_for=wait_for)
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

    n_leaves, n_ch, n_q = (int(s) for s in box_arr.shape)
    val_dtype = np.dtype(box_arr.dtype)
    out_dtype = np.dtype(out_dev.dtype)

    events = _collect_events(wait_for, box_arr, idx_arr, out_dev)
    if n_leaves == 0 or n_ch == 0 or n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_dev, evt)
        return out_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    out_q = _with_queue_if_detached(queue, out_dev)

    def _launch(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_scatter_leaf_particles",
            id(queue),
            val_dtype.str,
            out_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: scatter_leaf_particles_schedule(
                val_dtype,
                out_dtype,
                accumulate=bool(accumulate),
                transform_kind=kind,
                wg_size=wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(
            wait_for=events or None,
            box_values=box_arr,
            gather_idx=idx_arr,
            out=out_q,
        )
        return _finish_event(queue, compiled, events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch)
    _attach_event(out_dev, evt)
    return out_dev, evt


# ---------------------------------------------------------------------------
# Kernel 5: 1D factored directional plane-wave colleague translation
# ---------------------------------------------------------------------------


def pw_directional_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    shifts_minus_dev: Sequence[cla.Array | np.ndarray],
    shifts_plus_dev: Sequence[cla.Array | np.ndarray],
    nbr_minus_dev: Sequence[cla.Array | np.ndarray],
    nbr_plus_dev: Sequence[cla.Array | np.ndarray],
    *,
    out_pw_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Factored 1D directional plane-wave colleague translation on a complete grid."""
    src_arr = _as_contiguous_dev(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = _as_contiguous_dev(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_boxes, n_in, *pw_shape) in 2D or 3D, "
            f"got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_boxes, n_in = int(src_arr.shape[0]), int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    n_k = int(math.prod(pw_shape))

    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with "
            f"(n_out, n_in={n_in}, *pw_shape={pw_shape})"
        )
    n_out = int(sym_arr.shape[0])
    if n_in < 1 or n_out < 1:
        raise ValueError(
            f"pw_directional_colleague_translate requires positive channel counts; "
            f"got n_in={n_in}, n_out={n_out}"
        )

    sh_m = [_as_contiguous_dev(queue, s, wait_for=wait_for) for s in shifts_minus_dev]
    sh_p = [_as_contiguous_dev(queue, s, wait_for=wait_for) for s in shifts_plus_dev]
    nb_m = [_as_i32_dev(queue, n, wait_for=wait_for) for n in nbr_minus_dev]
    nb_p = [_as_i32_dev(queue, n, wait_for=wait_for) for n in nbr_plus_dev]
    if not (len(sh_m) == len(sh_p) == len(nb_m) == len(nb_p) == dim):
        raise ValueError(f"expected {dim} shift and neighbor arrays")

    shift_dtype = np.dtype(sh_m[0].dtype)
    for ax in range(dim):
        if sh_m[ax].shape != (pw_shape[ax],) or sh_p[ax].shape != (pw_shape[ax],):
            raise ValueError(
                f"axis {ax} shift arrays must have shape ({pw_shape[ax]},)"
            )
        if nb_m[ax].shape != (n_boxes,) or nb_p[ax].shape != (n_boxes,):
            raise ValueError(
                f"axis {ax} neighbor arrays must have shape ({n_boxes},)"
            )
        if (
            np.dtype(sh_m[ax].dtype) != shift_dtype
            or np.dtype(sh_p[ax].dtype) != shift_dtype
        ):
            raise ValueError("all shift arrays must share the same dtype")

    src_dtype = np.dtype(src_arr.dtype)
    sym_dtype = np.dtype(sym_arr.dtype)
    expected_out_shape = (n_boxes, n_out, *pw_shape)

    if out_pw_dev is not None:
        if not isinstance(out_pw_dev, cla.Array):
            raise TypeError("out_pw_dev must be a pyopencl.array.Array")
        if not out_pw_dev.flags.c_contiguous:
            raise ValueError("out_pw_dev must be C-contiguous")
        if out_pw_dev.shape != expected_out_shape:
            raise ValueError(
                f"out_pw_dev shape {out_pw_dev.shape} != expected {expected_out_shape}"
            )
        if _arrays_overlap(out_pw_dev, sym_arr) or any(
            _arrays_overlap(out_pw_dev, arr) for arr in (*sh_m, *sh_p, *nb_m, *nb_p)
        ):
            raise ValueError(
                "out_pw_dev must not overlap symbol_dev, shift, or neighbor buffers"
            )
        out_arr = out_pw_dev
        out_dtype = np.dtype(out_arr.dtype)
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_pw_dev to be provided")
        out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )

    events = _collect_events(
        wait_for, src_arr, sym_arr, out_arr, *sh_m, *sh_p, *nb_m, *nb_p
    )
    if n_boxes == 0 or n_k == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    cur = src_arr
    mid_dtype = np.result_type(src_dtype, shift_dtype)

    # First dim - 1 axes: 1D 3-point shift passes
    for ax in range(dim - 1):
        n_outer = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax = pw_shape[ax]
        n_inner = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer = n_in * n_outer
        nxt = cla.empty(
            queue, (n_boxes, n_in, *pw_shape), dtype=mid_dtype, allocator=allocator
        )
        cur_dtype = np.dtype(cur.dtype)

        nm_safe, has_m, evt_m = _split_optional_neighbors_dev(
            queue,
            nb_m[ax],
            transform_kind=transform_kind,
            wg_size=wg_size,
            cache_owner=cache_owner,
            wait_for=events,
            allocator=allocator,
        )
        np_safe, has_p, evt_p = _split_optional_neighbors_dev(
            queue,
            nb_p[ax],
            transform_kind=transform_kind,
            wg_size=wg_size,
            cache_owner=cache_owner,
            wait_for=events,
            allocator=allocator,
        )
        pass_events = [*events, evt_m, evt_p]

        def _launch_shift(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _nxt=nxt,
            _cur_dtype=cur_dtype,
            _ax=ax,
            _n_ch_outer=n_ch_outer,
            _n_ax=n_ax,
            _n_inner=n_inner,
            _nm_safe=nm_safe,
            _has_m=has_m,
            _np_safe=np_safe,
            _has_p=has_p,
            _events=pass_events,
        ) -> cl.Event:
            key = (
                "dmk_pw_axis_shift",
                id(queue),
                _cur_dtype.str,
                shift_dtype.str,
                mid_dtype.str,
                kind,
                wg,
            )
            compiled = _get_cached_compiled(
                cache_owner,
                queue,
                key,
                lambda: pw_axis_shift_schedule(
                    _cur_dtype,
                    shift_dtype,
                    mid_dtype,
                    transform_kind=kind,
                    wg_size=wg,
                )
                .compiled(queue)
                .checking_once(),
            )
            compiled(
                wait_for=_events or None,
                pw_in=_cur.reshape(n_boxes, _n_ch_outer, _n_ax, _n_inner),
                pw_out=_nxt.reshape(n_boxes, _n_ch_outer, _n_ax, _n_inner),
                shift_minus=sh_m[_ax],
                shift_plus=sh_p[_ax],
                nbr_minus=_nm_safe,
                has_minus=_has_m,
                nbr_plus=_np_safe,
                has_plus=_has_p,
            )
            return _finish_event(queue, compiled, _events)

        evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_shift)
        cur = nxt
        events = [evt]

    # Final axis (ax == dim - 1): fused 3-point shift + Fourier symbol multiply
    last_ax = dim - 1
    n_outer_last = int(math.prod(pw_shape[:-1]))
    n_ax_last = pw_shape[last_ax]
    cur_dtype = np.dtype(cur.dtype)

    nm_safe_last, has_m_last, evt_ml = _split_optional_neighbors_dev(
        queue,
        nb_m[last_ax],
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=events,
        allocator=allocator,
    )
    np_safe_last, has_p_last, evt_pl = _split_optional_neighbors_dev(
        queue,
        nb_p[last_ax],
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=events,
        allocator=allocator,
    )
    final_events = [*events, evt_ml, evt_pl]
    out_q = _with_queue_if_detached(queue, out_arr)

    def _launch_final(kind: str, wg: int) -> cl.Event:
        key = (
            "dmk_pw_axis_shift_sym",
            id(queue),
            cur_dtype.str,
            sym_dtype.str,
            shift_dtype.str,
            out_dtype.str,
            bool(accumulate),
            kind,
            wg,
        )
        compiled = _get_cached_compiled(
            cache_owner,
            queue,
            key,
            lambda: pw_axis_shift_symbol_schedule(
                cur_dtype,
                sym_dtype,
                shift_dtype,
                out_dtype,
                accumulate=bool(accumulate),
                transform_kind=kind,
                wg_size=wg,
            )
            .compiled(queue)
            .checking_once(),
        )
        compiled(
            wait_for=final_events or None,
            pw_in=cur.reshape(n_boxes, n_in, n_outer_last, n_ax_last),
            symbol=sym_arr.reshape(n_out, n_in, n_outer_last, n_ax_last),
            pw_out=out_q.reshape(n_boxes, n_out, n_outer_last, n_ax_last),
            shift_minus=sh_m[last_ax],
            shift_plus=sh_p[last_ax],
            nbr_minus=nm_safe_last,
            has_minus=has_m_last,
            nbr_plus=np_safe_last,
            has_plus=has_p_last,
        )
        return _finish_event(queue, compiled, final_events)

    evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_final)
    _attach_event(out_arr, evt)
    return out_arr, evt


# ---------------------------------------------------------------------------
# Kernel 6: Box-DMK batched Sum-of-Gaussians (SOG) sweeps & Laplacian tail
# ---------------------------------------------------------------------------


def box_dmk_directional_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    a0_dev: cla.Array | np.ndarray,
    am_dev: cla.Array | np.ndarray,
    ap_dev: cla.Array | np.ndarray,
    c_weights_dev: cla.Array | np.ndarray,
    nbr_minus_dev: Sequence[cla.Array | np.ndarray],
    nbr_plus_dev: Sequence[cla.Array | np.ndarray],
    *,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate uniform-grid Box-DMK Sum-of-Gaussians via ``dim`` directional sweeps."""
    f_arr = _as_contiguous_dev(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = _as_contiguous_dev(queue, a0_dev, wait_for=wait_for)
    am_arr = _as_contiguous_dev(queue, am_dev, wait_for=wait_for)
    ap_arr = _as_contiguous_dev(queue, ap_dev, wait_for=wait_for)
    cw_arr = _as_contiguous_dev(queue, c_weights_dev, wait_for=wait_for)
    nb_m = [_as_i32_dev(queue, arr, wait_for=wait_for) for arr in nbr_minus_dev]
    nb_p = [_as_i32_dev(queue, arr, wait_for=wait_for) for arr in nbr_plus_dev]

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim

    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(
            f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}"
        )
    n_m = int(a0_arr.shape[0])
    if am_arr.shape != (n_m, q, q) or ap_arr.shape != (n_m, q, q):
        raise ValueError("a0_dev, am_dev, and ap_dev must share shape (M, q, q)")
    if cw_arr.shape != (n_m,):
        raise ValueError(
            f"c_weights_dev must have shape ({n_m},), got {cw_arr.shape}"
        )
    if len(nb_m) != dim or len(nb_p) != dim:
        raise ValueError(f"expected {dim} neighbor arrays for {dim}D directional SOG")
    for ax in range(dim):
        if nb_m[ax].shape != (n_leaves,) or nb_p[ax].shape != (n_leaves,):
            raise ValueError(
                f"axis {ax} neighbor arrays must have shape ({n_leaves},)"
            )

    val_dtype = np.dtype(f_arr.dtype)
    if (
        np.dtype(a0_arr.dtype) != val_dtype
        or np.dtype(am_arr.dtype) != val_dtype
        or np.dtype(ap_arr.dtype) != val_dtype
        or np.dtype(cw_arr.dtype) != val_dtype
    ):
        raise ValueError(
            "all floating-point inputs to box_dmk_directional_sog must share dtype"
        )

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if (
            out_leaf_dev.shape != f_arr.shape
            or np.dtype(out_leaf_dev.dtype) != val_dtype
        ):
            raise ValueError(
                f"out_leaf_dev shape/dtype ({out_leaf_dev.shape}, {out_leaf_dev.dtype}) "
                f"does not match ({f_arr.shape}, {val_dtype})"
            )
        if any(
            _arrays_overlap(out_leaf_dev, arr)
            for arr in (f_arr, a0_arr, am_arr, ap_arr, cw_arr, *nb_m, *nb_p)
        ):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, matrices, weights, or neighbor buffers"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = _collect_events(
        wait_for, f_arr, a0_arr, am_arr, ap_arr, cw_arr, out_arr, *nb_m, *nb_p
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events)
            events = _collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    # Pre-split sentinel neighbor arrays once for all Gaussian chunks.
    nm_safe_list: list[cla.Array] = []
    has_m_list: list[cla.Array] = []
    np_safe_list: list[cla.Array] = []
    has_p_list: list[cla.Array] = []
    prep_events = list(events)
    for ax in range(dim):
        nms, hm, em = _split_optional_neighbors_dev(
            queue,
            nb_m[ax],
            transform_kind=transform_kind,
            wg_size=wg_size,
            cache_owner=cache_owner,
            wait_for=events,
            allocator=allocator,
        )
        nps, hp, ep = _split_optional_neighbors_dev(
            queue,
            nb_p[ax],
            transform_kind=transform_kind,
            wg_size=wg_size,
            cache_owner=cache_owner,
            wait_for=events,
            allocator=allocator,
        )
        nm_safe_list.append(nms)
        has_m_list.append(hm)
        np_safe_list.append(nps)
        has_p_list.append(hp)
        prep_events.extend((em, ep))
    events = prep_events

    bytes_per_m = max(1, n_leaves * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = (
        cla.empty(
            queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
        )
        if dim > 2
        else None
    )
    out_q = _with_queue_if_detached(queue, out_arr)

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        a0_sub = a0_arr[m_start:m_end]
        am_sub = am_arr[m_start:m_end]
        ap_sub = ap_arr[m_start:m_end]
        cw_sub = cw_arr[m_start:m_end]
        cur: cla.Array = f_arr

        # Passes 0 .. dim - 2
        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            assert dst is not None

            def _launch_sweep(
                kind: str,
                wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _ax=ax,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _a0=a0_sub,
                _am=am_sub,
                _ap=ap_sub,
                _evts=events,
            ) -> cl.Event:
                key = (
                    "box_dmk_sog_sweep",
                    id(queue),
                    val_dtype.str,
                    bool(_is_first),
                    kind,
                    wg,
                )
                compiled = _get_cached_compiled(
                    cache_owner,
                    queue,
                    key,
                    lambda: sog_axis_sweep_schedule(
                        val_dtype,
                        is_first=bool(_is_first),
                        transform_kind=kind,
                        wg_size=wg,
                    )
                    .compiled(queue)
                    .checking_once(),
                )
                x_in_view = (
                    _cur.reshape(n_leaves, _n_outer, q, _n_inner)
                    if _is_first
                    else _cur.reshape(_mc, n_leaves, _n_outer, q, _n_inner)
                )
                compiled(
                    wait_for=_evts or None,
                    x_in=x_in_view,
                    a0=_a0,
                    am=_am,
                    ap=_ap,
                    nbr_minus=nm_safe_list[_ax],
                    has_minus=has_m_list[_ax],
                    nbr_plus=np_safe_list[_ax],
                    has_plus=has_p_list[_ax],
                    x_out=_dst.reshape(_mc, n_leaves, _n_outer, q, _n_inner),
                )
                return _finish_event(queue, compiled, _evts)

            last_evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_sweep)
            cur = dst
            events = [last_evt]

        # Final axis (ax == dim - 1) fused with weighted reduction over m
        last_ax = dim - 1
        n_outer_last = q ** (dim - 1)
        use_accum = bool(accumulate) or (m_start > 0)

        def _launch_reduce(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _use_accum=use_accum,
            _a0=a0_sub,
            _am=am_sub,
            _ap=ap_sub,
            _cw=cw_sub,
            _evts=events,
        ) -> cl.Event:
            key = (
                "box_dmk_sog_reduce",
                id(queue),
                val_dtype.str,
                bool(_use_accum),
                kind,
                wg,
            )
            compiled = _get_cached_compiled(
                cache_owner,
                queue,
                key,
                lambda: sog_axis_reduce_schedule(
                    val_dtype,
                    accumulate=bool(_use_accum),
                    transform_kind=kind,
                    wg_size=wg,
                )
                .compiled(queue)
                .checking_once(),
            )
            compiled(
                wait_for=_evts or None,
                x_in=_cur.reshape(_mc, n_leaves, n_outer_last, q),
                a0=_a0,
                am=_am,
                ap=_ap,
                c_weights=_cw,
                nbr_minus=nm_safe_list[last_ax],
                has_minus=has_m_list[last_ax],
                nbr_plus=np_safe_list[last_ax],
                has_plus=has_p_list[last_ax],
                x_out=out_q.reshape(n_leaves, n_outer_last, q),
            )
            return _finish_event(queue, compiled, _evts)

        last_evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_reduce)
        events = [last_evt]

    assert last_evt is not None
    _attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_csr_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    mats_1d_dev: cla.Array | np.ndarray,
    lev_weights_dev: cla.Array | np.ndarray,
    csr_starts_dev: cla.Array | np.ndarray,
    pair_sbox_dev: cla.Array | np.ndarray,
    pair_lev_dev: cla.Array | np.ndarray,
    pair_mat_ids_dev: cla.Array | np.ndarray,
    *,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians completely on device."""
    f_arr = _as_contiguous_dev(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = _as_contiguous_dev(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = _as_contiguous_dev(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = _as_i32_dev(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = _as_i32_dev(queue, pair_sbox_dev, wait_for=wait_for)
    plev_arr = _as_i32_dev(queue, pair_lev_dev, wait_for=wait_for)
    pmids_arr = _as_i32_dev(queue, pair_mat_ids_dev, wait_for=wait_for)

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim

    if mats_arr.ndim != 4 or mats_arr.shape[2:] != (q, q):
        raise ValueError(
            f"mats_1d_dev must have shape (M, n_cases, {q}, {q}), got {mats_arr.shape}"
        )
    n_m = int(mats_arr.shape[0])
    if lw_arr.ndim != 2 or int(lw_arr.shape[0]) != n_m:
        raise ValueError(
            f"lev_weights_dev must have shape ({n_m}, n_levs), got {lw_arr.shape}"
        )
    if starts_arr.shape != (n_leaves + 1,):
        raise ValueError(
            f"csr_starts_dev must have shape ({n_leaves + 1},), got {starts_arr.shape}"
        )
    n_pairs = int(sbox_arr.shape[0])
    if plev_arr.shape != (n_pairs,) or pmids_arr.shape != (dim, n_pairs):
        raise ValueError(
            f"pair_lev_dev ({plev_arr.shape}) or pair_mat_ids_dev ({pmids_arr.shape}) "
            f"incompatible with dim={dim}, n_pairs={n_pairs}"
        )

    val_dtype = np.dtype(f_arr.dtype)
    if np.dtype(mats_arr.dtype) != val_dtype or np.dtype(lw_arr.dtype) != val_dtype:
        raise ValueError("floating-point inputs to box_dmk_csr_sog must share dtype")

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if (
            out_leaf_dev.shape != f_arr.shape
            or np.dtype(out_leaf_dev.dtype) != val_dtype
        ):
            raise ValueError(
                f"out_leaf_dev shape/dtype ({out_leaf_dev.shape}, {out_leaf_dev.dtype}) "
                f"does not match ({f_arr.shape}, {val_dtype})"
            )
        if any(
            _arrays_overlap(out_leaf_dev, arr)
            for arr in (
                f_arr,
                mats_arr,
                lw_arr,
                starts_arr,
                sbox_arr,
                plev_arr,
                pmids_arr,
            )
        ):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, matrices, weights, or CSR buffers"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = _collect_events(
        wait_for,
        f_arr,
        mats_arr,
        lw_arr,
        starts_arr,
        sbox_arr,
        plev_arr,
        pmids_arr,
        out_arr,
    )
    if n_leaves == 0 or n_pairs == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events)
            events = _collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    counts_dev, evt_cnt = _csr_counts_from_starts_dev(
        queue,
        starts_arr,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=events,
        allocator=allocator,
    )
    iota_dev, evt_iota = _fill_iota_i32_dev(
        queue,
        n_pairs,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=events,
        allocator=allocator,
    )
    events = [*events, evt_cnt, evt_iota]

    bytes_per_m = max(1, n_pairs * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_pairs, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = cla.empty(
        queue, (m_chunk, n_pairs, *q_shape), dtype=val_dtype, allocator=allocator
    )
    out_q = _with_queue_if_detached(queue, out_arr)

    # Pre-split contiguous per-axis pair_mat_ids views
    pmids_ax = [pmids_arr[ax] for ax in range(dim)]

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub = mats_arr[m_start:m_end]
        lw_sub = lw_arr[m_start:m_end]

        cur: cla.Array = f_arr
        for ax in range(dim):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]

            def _launch_ax(
                kind: str,
                wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _ax=ax,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _mats=mats_sub,
                _evts=events,
            ) -> cl.Event:
                key = (
                    "box_dmk_csr_sog_axis",
                    id(queue),
                    val_dtype.str,
                    bool(_is_first),
                    kind,
                    wg,
                )
                compiled = _get_cached_compiled(
                    cache_owner,
                    queue,
                    key,
                    lambda: csr_sog_axis_schedule(
                        val_dtype,
                        is_first=bool(_is_first),
                        transform_kind=kind,
                        wg_size=wg,
                    )
                    .compiled(queue)
                    .checking_once(),
                )
                kwargs: dict[str, Any] = {
                    "mats_1d": _mats,
                    "pair_mat_id": pmids_ax[_ax],
                    "x_out": _dst.reshape(_mc, n_pairs, _n_outer, q, _n_inner),
                }
                if _is_first:
                    kwargs["x_in"] = _cur.reshape(n_leaves, _n_outer, q, _n_inner)
                    kwargs["pair_sbox"] = sbox_arr
                else:
                    kwargs["x_in"] = _cur.reshape(
                        _mc, n_pairs, _n_outer, q, _n_inner
                    )
                compiled(wait_for=_evts or None, **kwargs)
                return _finish_event(queue, compiled, _evts)

            last_evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_ax)
            cur = dst
            events = [last_evt]

        # CSR reduce over pairs & Gaussians into target leaves
        use_accum = bool(accumulate) or (m_start > 0)

        def _launch_red(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _lw=lw_sub,
            _use_accum=use_accum,
            _evts=events,
        ) -> cl.Event:
            key = (
                "box_dmk_csr_sog_reduce",
                id(queue),
                val_dtype.str,
                bool(_use_accum),
                kind,
                wg,
            )
            compiled = _get_cached_compiled(
                cache_owner,
                queue,
                key,
                lambda: csr_sog_reduce_schedule(
                    val_dtype,
                    accumulate=bool(_use_accum),
                    transform_kind=kind,
                    wg_size=wg,
                )
                .compiled(queue)
                .checking_once(),
            )
            compiled(
                wait_for=_evts or None,
                n_m=_mc,
                pair_vals=_cur.reshape(_mc, n_pairs, n_q),
                lev_weights=_lw,
                pairs=counts_dev,
                pair_ids=Rows(iota_dev, offsets=starts_arr),
                pair_lev=Rows(plev_arr, offsets=starts_arr),
                x_out=out_q.reshape(n_leaves, n_q),
            )
            return _finish_event(queue, compiled, _evts)

        last_evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_red)
        events = [last_evt]

    assert last_evt is not None
    _attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_apply_laplacian_tail(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    d2_dev: cla.Array | np.ndarray,
    inv_h2_dev: cla.Array | np.ndarray,
    tail_gammas_dev: Sequence[cla.Array | np.ndarray],
    u_leaf_dev: cla.Array,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Accumulate heat-semigroup tail ``sum_{n=0}^{N} gamma_n * (Delta^n f)`` on device."""
    f_arr = _as_contiguous_dev(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = _as_contiguous_dev(queue, d2_dev, wait_for=wait_for)
    ih2_arr = _as_contiguous_dev(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [_as_contiguous_dev(queue, g, wait_for=wait_for) for g in tail_gammas_dev]

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim
    val_dtype = np.dtype(f_arr.dtype)

    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = _collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves == 0 or len(gammas) == 0:
        evt = cl.enqueue_marker(queue, wait_for=events)
        _attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    u_q = _with_queue_if_detached(queue, u_leaf_dev)

    # When only gamma_0 is provided, avoid evaluating the Laplacian altogether
    # (prevents unnecessary overflow / 0 * inf -> NaN).
    if len(gammas) == 1:

        def _launch_scale(kind: str, wg: int) -> cl.Event:
            key = ("box_dmk_scaled_add", id(queue), val_dtype.str, kind, wg)
            compiled = _get_cached_compiled(
                cache_owner,
                queue,
                key,
                lambda: leaf_scaled_add_schedule(
                    val_dtype, transform_kind=kind, wg_size=wg
                ).compiled(queue),
            )
            compiled(
                wait_for=events or None,
                x_in=f_arr.reshape(n_leaves, n_q),
                gamma0=gammas[0],
                u_out=u_q.reshape(n_leaves, n_q),
            )
            return _finish_event(queue, compiled, events)

        evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_scale)
        _attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    buf_a = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
    buf_b = (
        cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
        if len(gammas) > 2
        else None
    )
    cur = f_arr
    last_evt: cl.Event | None = None

    for step in range(1, len(gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None

        def _launch_lap(
            kind: str,
            wg: int,
            *,
            _cur=cur,
            _dst=dst,
            _step=step,
            _add_self=add_self,
            _evts=events,
        ) -> cl.Event:
            key = (
                "box_dmk_laplacian",
                id(queue),
                dim,
                val_dtype.str,
                bool(_add_self),
                kind,
                wg,
            )
            compiled = _get_cached_compiled(
                cache_owner,
                queue,
                key,
                lambda: leaf_laplacian_step_schedule(
                    dim,
                    val_dtype,
                    add_self=bool(_add_self),
                    transform_kind=kind,
                    wg_size=wg,
                ).compiled(queue),
            )
            kwargs: dict[str, Any] = {
                "x_in": _cur,
                "d2": d2_arr,
                "inv_h2": ih2_arr,
                "gamma_lap": gammas[_step],
                "lap_out": _dst,
                "u_out": u_q,
            }
            if _add_self:
                kwargs["gamma_self"] = gammas[0]
            compiled(wait_for=_evts or None, **kwargs)
            return _finish_event(queue, compiled, _evts)

        last_evt = _launch_with_cpu_fallback(transform_kind, wg_size, _launch_lap)
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    _attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt
