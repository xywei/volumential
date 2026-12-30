# SPDX-License-Identifier: MIT
"""Layer-0 OpenCL device, array, event, context, and timing helpers.

This module contains zero FMM, DMK, or near-field table logic so that every
layer of :mod:`volumential` (wranglers, DMK, and examples) can share one
canonical set of OpenCL runtime utilities without circular imports.
"""

from __future__ import annotations

import math
import os
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime._weak_cache import (
    queue_identity_token,
    weak_object_token,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _MissingOptionalModule:
    """Lazy placeholder that raises an actionable ImportError when accessed."""

    def __init__(self, package: str, extra: str) -> None:
        self._package = package
        self._extra = extra

    def __getattr__(self, name: str) -> Any:
        raise ImportError(
            f"Optional dependency {self._package!r} is required for OpenCL/GPU "
            f"functionality (missing attribute {name!r}). "
            f"Install volumential[{self._extra}] (or volumential[inducer])."
        )


try:
    import pyopencl as _cl_mod
    import pyopencl.array as _cla_mod
except ImportError:
    _HAS_PYOPENCL = False
    cl: Any = _MissingOptionalModule("pyopencl", "gpu")
    cla: Any = _MissingOptionalModule("pyopencl", "gpu")
    _CL_ARRAY_TYPE: tuple[type, ...] | type = ()
else:
    _HAS_PYOPENCL = True
    cl = _cl_mod
    cla = _cla_mod
    _CL_ARRAY_TYPE = _cla_mod.Array


DEFAULT_GPU_WG_SIZE = 64


# {{{ Device / host array transfers and contiguity helpers


def to_host(queue: cl.CommandQueue | None, ary: Any) -> np.ndarray:
    """Return *ary* as a NumPy array on the host.

    If *ary* is a :class:`pyopencl.array.Array` (or array-like exposing
    ``.get``), copies it to host via *queue* (or the array's own queue when
    *queue* is ``None``). Otherwise returns ``np.asarray(ary)``.
    """
    if isinstance(ary, _CL_ARRAY_TYPE):
        return np.asarray(ary.get(queue=queue))
    if hasattr(ary, "with_queue") and queue is not None:
        return np.asarray(ary.with_queue(queue).get())
    if hasattr(ary, "get"):
        try:
            return np.asarray(ary.get(queue) if queue is not None else ary.get())
        except TypeError:
            return np.asarray(ary.get())
    return np.asarray(ary)


def to_device(
    queue: cl.CommandQueue,
    ary: Any,
    *,
    dtype: np.dtype | type | None = None,
    contiguous: bool = True,
) -> pyopencl.array.Array:
    """Ensure *ary* resides on *queue*'s OpenCL device.

    If *ary* is already a :class:`pyopencl.array.Array`, returns it without
    copying when *dtype* and contiguity already match.
    """
    if isinstance(ary, _CL_ARRAY_TYPE):
        if ary.context != queue.context:
            host = np.asarray(ary.get(queue=ary.queue), dtype=dtype)
            if contiguous:
                host = np.ascontiguousarray(host)
            return cla.to_device(queue, host)
        arr = ary
        if dtype is not None and np.dtype(arr.dtype) != np.dtype(dtype):
            arr = arr.astype(np.dtype(dtype), queue=queue)
        if contiguous and not arr.flags.c_contiguous:
            arr = ensure_contiguous_device(queue, arr)
        return arr
    host = np.asarray(ary, dtype=dtype)
    if contiguous:
        host = np.ascontiguousarray(host)
    return cla.to_device(queue, host)


def require_cl_array(
    ary: Any,
    name: str = "array",
    *,
    contiguous: bool = False,
) -> pyopencl.array.Array:
    """Validate that *ary* is a :class:`pyopencl.array.Array` (optionally C-contiguous)."""
    if not _HAS_PYOPENCL:
        raise ImportError(
            "Optional dependency 'pyopencl' is required for OpenCL/GPU arrays. "
            "Install volumential[gpu] (or volumential[inducer])."
        )
    if not isinstance(ary, _CL_ARRAY_TYPE):
        raise TypeError(
            f"{name} must be a pyopencl.array.Array, got {type(ary).__name__}"
        )
    if contiguous and not ary.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    return ary


def ensure_contiguous_device(
    queue: cl.CommandQueue,
    arr: pyopencl.array.Array | np.ndarray,
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> pyopencl.array.Array:
    """Return *arr* as a C-contiguous device array, preserving offset views."""
    if isinstance(arr, _CL_ARRAY_TYPE):
        if arr.flags.c_contiguous:
            return arr
        if not arr.flags.forc:
            raise ValueError(
                "strided non-contiguous device arrays are not supported; "
                "pass a C- or Fortran-contiguous array"
            )
        if arr.ndim == 2:
            from volumential._runtime.tensor_ops import copy_2d_contiguous

            out, _ = copy_2d_contiguous(queue, arr, wait_for=wait_for)
            return out
        if wait_for:
            cl.wait_for_events(list(wait_for))
        return cla.to_device(queue, np.ascontiguousarray(arr.get(queue=queue)))
    return cla.to_device(queue, np.ascontiguousarray(arr))


def arrays_overlap(a: pyopencl.array.Array, b: pyopencl.array.Array) -> bool:
    """Return ``True`` if two device arrays alias overlapping byte ranges."""
    if a.nbytes == 0 or b.nbytes == 0 or a.base_data != b.base_data:
        return False
    a_lo, b_lo = int(a.offset), int(b.offset)
    return a_lo < b_lo + int(b.nbytes) and b_lo < a_lo + int(a.nbytes)


def _array_layout_cache_token(
    ary: Any, queue: cl.CommandQueue | None = None
) -> tuple:
    """Cheap ABA-safe identity token for an array's memory layout.

    For a :class:`pyopencl.array.Array` the token names the buffer, offset,
    size and dtype, so it is stable across re-wrapping the same memory; when
    *queue* is given its collision-free token is part of the key as well. Any
    other weak-referenceable object is identified by a monotonic weak token
    that is never reused after GC.
    """
    if isinstance(ary, _CL_ARRAY_TYPE):
        base_data = getattr(ary, "base_data", None)
        int_ptr = getattr(base_data, "int_ptr", None)
        if int_ptr is not None:
            queue_token = () if queue is None else (queue_identity_token(queue),)
            return (
                "cl",
                *queue_token,
                int(int_ptr),
                int(getattr(ary, "offset", 0)),
                int(ary.size),
                ary.dtype.str,
            )
    return ("py", weak_object_token(ary))


class _WeakCacheDict(OrderedDict):
    """Weak-referenceable :class:`collections.OrderedDict` for ABA-safe caches."""


class _WeakCacheSet(set):
    """Weak-referenceable :class:`set` for ABA-safe validation caches."""


def _weak_cache_get(cache: OrderedDict[Any, Any], key: Any) -> tuple[bool, Any]:
    """Look up *key* in an ABA-safe weak-tracked *cache*.

    Returns ``(True, value)`` when all tracked arrays for *key* are still alive,
    otherwise evicts any stale entry and returns ``(False, None)``.
    """
    entry = cache.get(key)
    if entry is None:
        return False, None
    value, refs = entry
    if all(r() is not None for r in refs):
        cache.move_to_end(key)
        return True, value
    cache.pop(key, None)
    return False, None


def _weak_cache_put(
    cache: OrderedDict[Any, Any],
    key: Any,
    value: Any,
    arrays: Sequence[Any],
    *,
    maxsize: int | None = None,
) -> bool:
    """Store *value* under *key* and auto-evict when any array in *arrays* dies.

    Prevents ``cl_mem`` ``int_ptr`` / Python ``id`` ABA reuse collisions when
    transient device buffers (e.g. out-of-core chunk CSR arrays) are freed and
    their addresses are immediately recycled by the allocator. If any array in
    *arrays* is not weak-referenceable, skips caching and returns ``False``.
    """
    if isinstance(cache, _WeakCacheDict):
        cache_ref = weakref.ref(cache)

        def _evict(_dead: Any, _cref: Any = cache_ref, _k: Any = key) -> None:
            c = _cref()
            if c is not None:
                cur = c.get(_k)
                if cur is not None and _dead in cur[1]:
                    c.pop(_k, None)
    else:

        def _evict(_dead: Any, _c: Any = cache, _k: Any = key) -> None:
            cur = _c.get(_k)
            if cur is not None and _dead in cur[1]:
                _c.pop(_k, None)

    refs = []
    for ary in arrays:
        try:
            refs.append(weakref.ref(ary, _evict))
        except TypeError:
            return False
    cache[key] = (value, tuple(refs))
    cache.move_to_end(key)
    if maxsize is not None:
        while len(cache) > maxsize:
            cache.popitem(last=False)
    return True


def _discard_from_weak_set(cache_ref: Any, key: Any) -> None:
    """Discard *key* from a weak-referenced validation set if still alive."""
    c = cache_ref()
    if c is not None:
        c.discard(key)


def _weak_set_add(
    cache: set[Any] | None,
    key: Any,
    arrays: Sequence[Any],
) -> bool:
    """Add *key* to validation *cache* with automatic eviction on array GC."""
    if cache is None:
        return False
    if isinstance(cache, _WeakCacheSet):
        cache_ref = weakref.ref(cache)
        finalizers = []
        for ary in arrays:
            try:
                finalizers.append(
                    weakref.finalize(ary, _discard_from_weak_set, cache_ref, key)
                )
            except TypeError:
                for fin in finalizers:
                    fin.detach()
                return False
    else:
        finalizers = []
        for ary in arrays:
            try:
                finalizers.append(weakref.finalize(ary, cache.discard, key))
            except TypeError:
                for fin in finalizers:
                    fin.detach()
                return False
    cache.add(key)
    return True


# }}}


# {{{ Event synchronization and transform selection


def inner_opencl_context(ctx: Any) -> Any:
    """Return a distinct Python wrapper to the same C ``cl_context``.

    Loopty's ``Compiled`` object retains the context object passed to
    ``sched.compiled(...)``. Passing a distinct Python wrapper ensures
    entries stored in a ``WeakKeyDictionary[cl.Context, ...]`` (or paired
    with ``weakref.ref(ctx)``) never strongly retain their own weak key.
    """
    ptr = getattr(ctx, "int_ptr", None)
    from_ptr = getattr(type(ctx), "from_int_ptr", None)
    if ptr is not None and callable(from_ptr):
        return from_ptr(ptr, retain=True)
    return ctx


def upload_detached_cl_array(
    queue: cl.CommandQueue,
    arr: np.ndarray,
    *,
    read_only: bool = False,
) -> pyopencl.array.Array:
    """Upload *arr* to *queue*'s OpenCL context without pinning *queue* or its wrapper.

    The returned :class:`pyopencl.array.Array` is bound to a distinct
    :func:`inner_opencl_context` wrapper with ``queue=None`` so storing it in a
    ``WeakKeyDictionary[cl.Context, ...]`` never forms a reference cycle back to
    the weak key. Callers attach an active queue via ``.with_queue(queue)``.
    """
    c_arr = np.ascontiguousarray(arr)
    inner_ctx = inner_opencl_context(queue.context)
    if c_arr.nbytes == 0:
        return cla.Array(inner_ctx, c_arr.shape, c_arr.dtype, data=None)
    flags = (
        cl.mem_flags.READ_ONLY if read_only else cl.mem_flags.READ_WRITE
    ) | cl.mem_flags.COPY_HOST_PTR
    buf = cl.Buffer(inner_ctx, flags, hostbuf=c_arr)
    return cla.Array(inner_ctx, c_arr.shape, c_arr.dtype, data=buf)


def collect_events(
    wait_for: Sequence[cl.Event] | None, *arrays: Any
) -> list[cl.Event]:
    """Collect OpenCL wait events from *wait_for* and input device arrays."""
    events: list[cl.Event] = []
    if wait_for:
        events.extend(evt for evt in wait_for if evt is not None)
    for arr in arrays:
        if isinstance(arr, _CL_ARRAY_TYPE):
            events.extend(getattr(arr, "events", ()))
    return events


def attach_event(arr: pyopencl.array.Array, evt: cl.Event | None) -> None:
    """Attach *evt* to *arr* so downstream OpenCL operations synchronize."""
    if evt is not None and evt not in arr.events:
        arr.add_event(evt)


def resolve_transform_kind(
    queue: cl.CommandQueue,
    requested: str = "auto",
    wg_size: int = DEFAULT_GPU_WG_SIZE,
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


def choose_gpu_2d_wg(
    queue: cl.CommandQueue,
    wg_size: int,
    inner_extent: int,
    outer_extent: int,
) -> tuple[int, int]:
    """Choose a portable ``(inner_wg, outer_wg)`` GPU work-group tile shape.

    Buckets ``inner_wg`` to a power of two so the number of distinct compiled
    Loopty schedules stays bounded (at most ``O(log2(wg_size))``), while
    packing ``outer_wg`` lanes along the outer axis whenever ``inner_extent``
    is smaller than ``wg_size`` so GPU warps/wavefronts stay saturated.

    :arg queue: OpenCL command queue providing device work-item limits.
    :arg wg_size: resolved 1D work-group target size from
        :func:`resolve_transform_kind`.
    :arg inner_extent: runtime extent of the innermost mapped work-item axis.
    :arg outer_extent: runtime extent of the outer batch/box axis.
    :returns: ``(inner_wg, outer_wg)`` respecting device work-group limits.
    """
    wg = max(1, int(wg_size))
    inner = int(inner_extent)
    outer = int(outer_extent)
    if wg == 1 or inner <= 0 or outer <= 0:
        return 1, 1

    device = getattr(queue, "device", None)
    max_wi0 = wg
    max_wi1 = wg
    if device is not None:
        wi_sizes = getattr(device, "max_work_item_sizes", None)
        if wi_sizes and len(wi_sizes) >= 1:
            max_wi0 = min(wg, int(wi_sizes[0]))
        max_wi1 = min(wg, int(wi_sizes[1])) if wi_sizes and len(wi_sizes) >= 2 else 1

    if inner == 1:
        # Map the outer axis onto local axis 0 (1D work-group).
        return 1, max(1, min(wg, max_wi0))

    if inner < wg and outer > 1 and max_wi1 > 1:
        # Coarse 2D buckets (<= 8 -> 8, <= 16 -> 16) saturate GPU warps while
        # keeping the number of compiled OpenCL schedules tiny (<= 4 variants).
        bucket_in = 8 if inner <= 8 else (16 if inner <= 16 else wg)
        inner_wg = min(bucket_in, max_wi0)
        outer_wg = min(max(1, wg // inner_wg), max_wi1)
        if outer_wg > 1:
            return inner_wg, outer_wg

    return max(1, min(wg, max_wi0)), 1


# }}}


# {{{ FP64 OpenCL device and context selection


def device_supports_fp64(device: Any) -> bool:
    """Return ``True`` if OpenCL *device* supports IEEE-754 double precision."""
    has_khr_fp64 = "cl_khr_fp64" in getattr(device, "extensions", "").split()
    has_double_config = bool(getattr(device, "double_fp_config", 0))
    return has_khr_fp64 or has_double_config


def select_fp64_device(cl_module: Any = None) -> Any:
    """Select an fp64-capable OpenCL device, preferring native GPUs then CPUs."""
    if cl_module is None:
        cl_module = cl
    try:
        platforms = cl_module.get_platforms()
    except cl_module.LogicError as exc:
        raise RuntimeError(f"OpenCL platforms unavailable: {exc}") from exc

    native_platforms = [
        p for p in platforms if "portable computing language" not in p.name.lower()
    ]
    search_order = (
        (native_platforms, cl_module.device_type.GPU),
        (platforms, cl_module.device_type.GPU),
        (platforms, cl_module.device_type.CPU),
    )
    for plat_list, dev_type in search_order:
        for platform in plat_list:
            for dev in platform.get_devices():
                if dev.type & dev_type and device_supports_fp64(dev):
                    return dev

    raise RuntimeError("No OpenCL GPU/CPU device with fp64 support found")


def create_fp64_context(cl_module: Any = None) -> Any:
    """Create a single-device fp64 OpenCL context, honoring ``PYOPENCL_CTX``.

    When ``PYOPENCL_CTX`` is set, creates a context for exactly the one device
    it names and verifies double-precision support. Otherwise picks the first
    fp64-capable GPU (preferring native platforms over PoCL) and falls back to
    an fp64-capable CPU.
    """
    if cl_module is None:
        cl_module = cl
    if not os.environ.get("PYOPENCL_CTX"):
        return cl_module.Context([select_fp64_device(cl_module)])

    # Pass the selector as answers: with the environment alone,
    # create_some_context would prefer PYOPENCL_TEST when it is also set.
    context = cl_module.create_some_context(
        interactive=False, answers=os.environ["PYOPENCL_CTX"].split(":")
    )
    if len(context.devices) != 1:
        raise RuntimeError(
            f"PYOPENCL_CTX selects {len(context.devices)} devices: "
            + ", ".join(device.name for device in context.devices)
            + "; select exactly one"
        )
    lacking = [
        device.name for device in context.devices if not device_supports_fp64(device)
    ]
    if lacking:
        raise RuntimeError(
            "PYOPENCL_CTX selects a device without fp64 support: "
            + ", ".join(lacking)
        )
    return context


# }}}


# {{{ Queue discovery, tree/index maps, and stage timing


def level_to_rscale(tree: Any, level: int) -> float:
    """Expansion rescaling factor for boxes on *level*."""
    return tree.root_extent * (2**-level)


def inverse_id_map(
    queue: cl.CommandQueue, mapped_ids: np.ndarray | pyopencl.array.Array
) -> np.ndarray | pyopencl.array.Array:
    """Return the inverse permutation of *mapped_ids*, preserving host/device kind."""
    if isinstance(mapped_ids, _CL_ARRAY_TYPE):
        if mapped_ids.ndim == 1 and int(mapped_ids.size) < (1 << 31):
            from volumential._runtime.tensor_ops import invert_permutation

            inv_dev, evt = invert_permutation(queue, mapped_ids)
            if (
                queue.properties
                & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
            ):
                evt.wait()
            return inv_dev
        host_ids = mapped_ids.get(queue)
        inv_host = np.zeros_like(host_ids)
        inv_host[host_ids] = np.arange(len(host_ids))
        return cla.to_device(queue, inv_host)

    inv_ids = np.zeros_like(mapped_ids)
    inv_ids[mapped_ids] = np.arange(len(mapped_ids))
    return inv_ids


def tree_order_self_map(
    tree: Any, mapping: Any, queue: cl.CommandQueue
) -> pyopencl.array.Array:
    """Convert user target -> user source IDs to the tree ordering used by P2P.

    A device array already uses tree ordering. A value of ``-1`` includes every
    source for that target.
    """
    is_dev = isinstance(mapping, _CL_ARRAY_TYPE)
    arr = mapping if is_dev else np.asarray(mapping)
    if arr.shape != (tree.ntargets,) or arr.dtype.kind not in "iu":
        raise ValueError(
            "target_to_source must be an integer vector with one entry per target"
        )
    if is_dev:
        if int(arr.size) > 0:
            from volumential._runtime.tensor_ops import count_out_of_range

            lo = 0 if arr.dtype.kind == "u" else -1
            if count_out_of_range(queue, arr, lo, int(tree.nsources)) > 0:
                raise ValueError(
                    "target_to_source entries must be -1 or a valid source index"
                )
        return arr
    if np.any(arr < -1) or np.any(arr >= tree.nsources):
        raise ValueError(
            "target_to_source entries must be -1 or a valid source index"
        )
    user_to_tree_source = inverse_id_map(queue, tree.user_source_ids.get(queue))
    sorted_targets = tree.sorted_target_ids.get(queue)
    result = np.full(tree.ntargets, -1, dtype=tree.user_source_ids.dtype)
    matched = arr != -1
    result[sorted_targets[matched]] = user_to_tree_source[arr[matched]]
    return cla.to_device(queue, result)


def direct_self_map(
    tree: Any, self_kwargs: dict[str, Any], queue: cl.CommandQueue
) -> pyopencl.array.Array | None:
    """Return tree-order exclusions, or ``None`` when all sources contribute."""
    mapping = self_kwargs.get("target_to_source")
    if mapping is not None:
        return mapping
    if tree.sources_are_targets:
        return cla.arange(queue, tree.ntargets, dtype=tree.user_source_ids.dtype)

    # Separate populations have independent identities even if the same
    # coordinates appear in both. Only an explicit map identifies self pairs.
    return None


def _queue_from_array_like(ary: Any) -> cl.CommandQueue | None:
    """Command queue carried by *ary*, looking inside object arrays."""
    if isinstance(ary, _CL_ARRAY_TYPE):
        return ary.queue

    if isinstance(ary, np.ndarray) and ary.dtype == object:
        for entry in ary.flat:
            if isinstance(entry, _CL_ARRAY_TYPE):
                return entry.queue

    return None


def _resolve_queue(
    queue: cl.CommandQueue | None, traversal: Any, tree_indep: Any
) -> cl.CommandQueue:
    """Return *queue*, or recover one from the array context or the tree.

    :raises TypeError: when no queue can be found.
    """
    if queue is not None:
        return queue

    setup_actx = getattr(tree_indep, "_setup_actx", None)
    actx_queue = getattr(setup_actx, "queue", None)
    if actx_queue is not None:
        return actx_queue

    tree = getattr(traversal, "tree", None)
    if tree is not None:
        for ary_name in ("box_centers", "box_levels", "targets", "sources"):
            ary = getattr(tree, ary_name, None)
            ary_queue = _queue_from_array_like(ary)
            if ary_queue is not None:
                return ary_queue

    raise TypeError(
        "queue is required when it cannot be inferred from tree_indep/traversal"
    )


class SumpyTimingFuture:
    """The timing handle boxtree's FMM driver expects from a wrangler stage.

    Calling it waits for the stage's OpenCL commands and returns a duration in
    seconds, read from the OpenCL profiling counters of *queue*.

    - With *markers*, a ``(start, end)`` pair of :func:`pyopencl.enqueue_marker`
      events that the stage enqueued on *queue* before and after its work, it
      returns ``end.profile.end - start.profile.start``: the span on the device
      timeline from the start marker to the completion of the end marker.
    - Otherwise it returns the sum of the durations of *events*.

    A queue without
    :attr:`pyopencl.command_queue_properties.PROFILING_ENABLE`, a stage with
    neither events nor markers, or a device that does not report profiling
    information returns NaN (duration unavailable).
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        events: Sequence[cl.Event | None],
        *,
        markers: tuple[cl.Event, cl.Event] | None = None,
    ) -> None:
        """Initialize a timing future for *queue* from *events* or *markers*."""
        self.queue = queue
        self.events = [evt for evt in events if evt is not None]
        if markers is not None:
            start, end = markers
            markers = (start, end)
        self.markers = markers

    def _profiling_enabled(self) -> bool:
        """Return whether profiling is enabled on this future's queue."""
        return bool(
            self.queue.properties & cl.command_queue_properties.PROFILING_ENABLE
        )

    def __call__(self) -> float:
        """Wait for recorded OpenCL events and return elapsed seconds (or NaN)."""
        for evt in self.events:
            evt.wait()
        if self.markers is not None:
            for marker in self.markers:
                marker.wait()
        elif not self.events:
            return math.nan

        if not self._profiling_enabled():
            return math.nan

        try:
            if self.markers is not None:
                start, end = self.markers
                elapsed_ns = end.profile.end - start.profile.start
            else:
                elapsed_ns = sum(
                    evt.profile.end - evt.profile.start for evt in self.events
                )
        except cl.Error as exc:
            if exc.code != cl.status_code.PROFILING_INFO_NOT_AVAILABLE:
                raise
            return math.nan
        return elapsed_ns * 1.0e-9


def make_stage_timer(
    queue: cl.CommandQueue,
    events: Sequence[cl.Event | None] = (),
    *,
    markers: tuple[cl.Event, cl.Event] | None = None,
) -> SumpyTimingFuture:
    """Create a :class:`SumpyTimingFuture` for an FMM/DMK execution stage."""
    return SumpyTimingFuture(queue, events, markers=markers)


# }}}
