# SPDX-License-Identifier: MIT
"""Layer-0 OpenCL device, array, event, context, weak-cache, and timing helpers."""

from __future__ import annotations

import math
import os
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime._weak_cache import queue_identity_token, weak_object_token


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _MissingOptionalModule:
    """Lazy placeholder that raises an actionable ImportError when accessed."""

    def __init__(self, package: str, extra: str) -> None:
        self._package, self._extra = package, extra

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
    cl, cla, _CL_ARRAY_TYPE = _cl_mod, _cla_mod, _cla_mod.Array

DEFAULT_GPU_WG_SIZE = 64


def to_host(queue: cl.CommandQueue | None, ary: Any) -> np.ndarray:
    """Return *ary* as a host :class:`numpy.ndarray`."""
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
    queue: cl.CommandQueue, ary: Any, *,
    dtype: np.dtype | type | None = None, contiguous: bool = True,
) -> pyopencl.array.Array:
    """Ensure *ary* resides on *queue*'s OpenCL device."""
    if isinstance(ary, _CL_ARRAY_TYPE):
        if ary.context != queue.context:
            host = np.asarray(ary.get(queue=ary.queue), dtype=dtype)
            return cla.to_device(
                queue, np.ascontiguousarray(host) if contiguous else host
            )
        arr = (
            ary.astype(np.dtype(dtype), queue=queue)
            if dtype is not None and np.dtype(ary.dtype) != np.dtype(dtype)
            else ary
        )
        return (
            ensure_contiguous_device(queue, arr)
            if contiguous and not arr.flags.c_contiguous else arr
        )
    host = np.asarray(ary, dtype=dtype)
    return cla.to_device(queue, np.ascontiguousarray(host) if contiguous else host)


def is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a :class:`pyopencl.array.Array`."""
    return _HAS_PYOPENCL and isinstance(obj, _CL_ARRAY_TYPE)


def require_pyopencl() -> tuple[Any, Any]:
    """Return ``(pyopencl, pyopencl.array)`` or raise an actionable ImportError."""
    if not _HAS_PYOPENCL:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        )
    return cl, cla


def require_cl_array(
    ary: Any, name: str = "array", *, contiguous: bool = False
) -> pyopencl.array.Array:
    """Validate that *ary* is a :class:`pyopencl.array.Array`."""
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
    queue: cl.CommandQueue, arr: pyopencl.array.Array | np.ndarray, *,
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

            return copy_2d_contiguous(queue, arr, wait_for=wait_for)[0]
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
) -> tuple[Any, ...]:
    """Cheap ABA-safe identity token for an array's memory layout."""
    if isinstance(ary, _CL_ARRAY_TYPE):
        int_ptr = getattr(getattr(ary, "base_data", None), "int_ptr", None)
        if int_ptr is not None:
            qt = () if queue is None else (queue_identity_token(queue),)
            return (
                "cl", *qt, int(int_ptr), int(getattr(ary, "offset", 0)),
                int(ary.size), ary.dtype.str,
            )
    return ("py", weak_object_token(ary))


class _WeakCacheDict(OrderedDict):
    """Weak-referenceable :class:`collections.OrderedDict` for ABA-safe caches."""


class _WeakCacheSet(set):
    """Weak-referenceable :class:`set` for ABA-safe validation caches."""


def _weak_cache_get(cache: OrderedDict[Any, Any], key: Any) -> tuple[bool, Any]:
    if (entry := cache.get(key)) is None:
        return False, None
    value, refs = entry
    if all(r() is not None for r in refs):
        cache.move_to_end(key)
        return True, value
    cache.pop(key, None)
    return False, None


def _weak_cache_put(
    cache: OrderedDict[Any, Any], key: Any, value: Any, arrays: Sequence[Any],
    *, maxsize: int | None = None,
) -> bool:
    holder = weakref.ref(cache) if isinstance(cache, _WeakCacheDict) else None

    def _evict(_dead: Any, _h: Any = holder, _c: Any = cache, _k: Any = key) -> None:
        c = _h() if _h is not None else _c
        if c is not None and (cur := c.get(_k)) is not None and _dead in cur[1]:
            c.pop(_k, None)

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
    if (c := cache_ref()) is not None:
        c.discard(key)


def _weak_set_add(
    cache: set[Any] | None, key: Any, arrays: Sequence[Any]
) -> bool:
    if cache is None:
        return False
    is_weak = isinstance(cache, _WeakCacheSet)
    cb = _discard_from_weak_set if is_weak else cache.discard
    cb_args = (weakref.ref(cache), key) if is_weak else (key,)
    fins = []
    for ary in arrays:
        try:
            fins.append(weakref.finalize(ary, cb, *cb_args))
        except TypeError:
            for fin in fins:
                fin.detach()
            return False
    cache.add(key)
    return True


def inner_opencl_context(ctx: Any) -> Any:
    """Return a distinct Python wrapper to the same C ``cl_context``."""
    ptr, from_ptr = getattr(ctx, "int_ptr", None), getattr(
        type(ctx), "from_int_ptr", None
    )
    return from_ptr(ptr, retain=True) if ptr is not None and callable(from_ptr) else ctx


def upload_detached_cl_array(
    queue: cl.CommandQueue, arr: np.ndarray, *, read_only: bool = False
) -> pyopencl.array.Array:
    """Upload *arr* to *queue*'s context without pinning *queue* or its wrapper."""
    c_arr, ictx = np.ascontiguousarray(arr), inner_opencl_context(queue.context)
    if c_arr.nbytes == 0:
        return cla.Array(ictx, c_arr.shape, c_arr.dtype, data=None)
    flags = (
        (cl.mem_flags.READ_ONLY if read_only else cl.mem_flags.READ_WRITE)
        | cl.mem_flags.COPY_HOST_PTR
    )
    return cla.Array(
        ictx, c_arr.shape, c_arr.dtype, data=cl.Buffer(ictx, flags, hostbuf=c_arr)
    )


def collect_events(
    wait_for: Sequence[cl.Event] | None, *arrays: Any
) -> list[cl.Event]:
    """Collect OpenCL wait events from *wait_for* and input device arrays."""
    evts = [e for e in (wait_for or ()) if e is not None]
    for arr in arrays:
        if isinstance(arr, _CL_ARRAY_TYPE):
            evts.extend(getattr(arr, "events", ()))
    return evts


def attach_event(arr: pyopencl.array.Array, evt: cl.Event | None) -> None:
    """Attach *evt* to *arr* so downstream OpenCL operations synchronize."""
    if evt is not None and evt not in arr.events:
        arr.add_event(evt)


def resolve_transform_kind(
    queue: cl.CommandQueue, requested: str = "auto",
    wg_size: int = DEFAULT_GPU_WG_SIZE,
) -> tuple[str, int]:
    """Choose ``('cpu', 1)`` or ``('gpu', effective_wg_size)`` for *queue*."""
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown transform={requested!r}; expected 'auto', 'cpu', or 'gpu'"
        )
    if wg_size < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    if requested == "cpu":
        return "cpu", 1
    dev = getattr(queue, "device", None)
    max_wg = int(getattr(dev, "max_work_group_size", 256)) if dev is not None else 256
    if dev is not None and (wi := getattr(dev, "max_work_item_sizes", None)):
        max_wg = min(max_wg, int(wi[0]))
    eff_wg = min(int(wg_size), max_wg) if max_wg >= 1 else 0
    is_cpu = bool(dev is not None and (dev.type & cl.device_type.CPU))
    if eff_wg < 1 or (requested == "auto" and is_cpu):
        return "cpu", 1
    return "gpu", eff_wg


def choose_gpu_2d_wg(
    queue: cl.CommandQueue, wg_size: int, inner_extent: int, outer_extent: int
) -> tuple[int, int]:
    """Choose a portable ``(inner_wg, outer_wg)`` GPU work-group tile shape."""
    wg, inner, outer = max(1, int(wg_size)), int(inner_extent), int(outer_extent)
    if wg == 1 or inner <= 0 or outer <= 0:
        return 1, 1
    max_wi0 = max_wi1 = wg
    if (dev := getattr(queue, "device", None)) is not None:
        wi = getattr(dev, "max_work_item_sizes", None)
        if wi and len(wi) >= 1:
            max_wi0 = min(wg, int(wi[0]))
        max_wi1 = min(wg, int(wi[1])) if wi and len(wi) >= 2 else 1
    if inner == 1:
        return 1, max(1, min(wg, max_wi0))
    if inner < wg and outer > 1 and max_wi1 > 1:
        b_in = 8 if inner <= 8 else (16 if inner <= 16 else wg)
        in_wg = min(b_in, max_wi0)
        if (out_wg := min(max(1, wg // in_wg), max_wi1)) > 1:
            return in_wg, out_wg
    return max(1, min(wg, max_wi0)), 1


def device_supports_fp64(device: Any) -> bool:
    """Return ``True`` if OpenCL *device* supports IEEE-754 double precision."""
    return (
        "cl_khr_fp64" in getattr(device, "extensions", "").split()
        or bool(getattr(device, "double_fp_config", 0))
    )


def select_fp64_device(cl_module: Any = None) -> Any:
    """Select an fp64-capable OpenCL device, preferring native GPUs then CPUs."""
    cl_m = cl if cl_module is None else cl_module
    try:
        plats = cl_m.get_platforms()
    except cl_m.LogicError as exc:
        raise RuntimeError(f"OpenCL platforms unavailable: {exc}") from exc
    native = [p for p in plats if "portable computing language" not in p.name.lower()]
    for plist, dtype in (
        (native, cl_m.device_type.GPU),
        (plats, cl_m.device_type.GPU),
        (plats, cl_m.device_type.CPU),
    ):
        for p in plist:
            for d in p.get_devices():
                if (d.type & dtype) and device_supports_fp64(d):
                    return d
    raise RuntimeError("No OpenCL GPU/CPU device with fp64 support found")


def create_fp64_context(cl_module: Any = None) -> Any:
    """Create a single-device fp64 OpenCL context, honoring ``PYOPENCL_CTX``."""
    cl_m = cl if cl_module is None else cl_module
    if not (spec := os.environ.get("PYOPENCL_CTX")):
        return cl_m.Context([select_fp64_device(cl_m)])
    ctx = cl_m.create_some_context(interactive=False, answers=spec.split(":"))
    if len(ctx.devices) != 1:
        names = ", ".join(d.name for d in ctx.devices)
        raise RuntimeError(
            f"PYOPENCL_CTX selects {len(ctx.devices)} devices: {names}; select one"
        )
    if lacking := [d.name for d in ctx.devices if not device_supports_fp64(d)]:
        raise RuntimeError(
            f"PYOPENCL_CTX selects a device without fp64 support: {', '.join(lacking)}"
        )
    return ctx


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
            if queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
                evt.wait()
            return inv_dev
        h = mapped_ids.get(queue)
        inv = np.zeros_like(h)
        inv[h] = np.arange(len(h))
        return cla.to_device(queue, inv)
    inv = np.zeros_like(mapped_ids)
    inv[mapped_ids] = np.arange(len(mapped_ids))
    return inv


def tree_order_self_map(
    tree: Any, mapping: Any, queue: cl.CommandQueue
) -> pyopencl.array.Array:
    """Convert user target -> user source IDs to tree ordering used by P2P."""
    is_dev = isinstance(mapping, _CL_ARRAY_TYPE)
    arr = mapping if is_dev else np.asarray(mapping)
    if arr.shape != (tree.ntargets,) or arr.dtype.kind not in "iu":
        raise ValueError(
            "target_to_source must be an integer vector with one entry per target"
        )
    err = "target_to_source entries must be -1 or a valid source index"
    if is_dev:
        if int(arr.size) > 0:
            from volumential._runtime.tensor_ops import count_out_of_range

            lo = 0 if arr.dtype.kind == "u" else -1
            if count_out_of_range(queue, arr, lo, int(tree.nsources)) > 0:
                raise ValueError(err)
        return arr
    if np.any(arr < -1) or np.any(arr >= tree.nsources):
        raise ValueError(err)
    u2s = inverse_id_map(queue, tree.user_source_ids.get(queue))
    st = tree.sorted_target_ids.get(queue)
    res = np.full(tree.ntargets, -1, dtype=tree.user_source_ids.dtype)
    matched = arr != -1
    res[st[matched]] = u2s[arr[matched]]
    return cla.to_device(queue, res)


def direct_self_map(
    tree: Any, self_kwargs: dict[str, Any], queue: cl.CommandQueue
) -> pyopencl.array.Array | None:
    """Return tree-order exclusions, or ``None`` when all sources contribute."""
    if (mapping := self_kwargs.get("target_to_source")) is not None:
        return mapping
    if tree.sources_are_targets:
        return cla.arange(queue, tree.ntargets, dtype=tree.user_source_ids.dtype)
    return None


def _queue_from_array_like(ary: Any) -> cl.CommandQueue | None:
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
    if queue is not None:
        return queue
    if (aq := getattr(getattr(tree_indep, "_setup_actx", None), "queue", None)) is not None:
        return aq
    if (tree := getattr(traversal, "tree", None)) is not None:
        for name in ("box_centers", "box_levels", "targets", "sources"):
            if (aq := _queue_from_array_like(getattr(tree, name, None))) is not None:
                return aq
    raise TypeError(
        "queue is required when it cannot be inferred from tree_indep/traversal"
    )


class SumpyTimingFuture:
    """Boxtree-compatible timing handle reading OpenCL queue profiling counters."""

    def __init__(
        self, queue: cl.CommandQueue, events: Sequence[cl.Event | None], *,
        markers: tuple[cl.Event, cl.Event] | None = None,
    ) -> None:
        self.queue, self.events = queue, [e for e in events if e is not None]
        if markers is None:
            self.markers = None
        else:
            m_seq = tuple(markers)
            if len(m_seq) != 2:
                raise ValueError(
                    f"markers must be a (start, end) 2-tuple, got {len(m_seq)}"
                )
            self.markers = (m_seq[0], m_seq[1])

    def _profiling_enabled(self) -> bool:
        return bool(
            self.queue.properties & cl.command_queue_properties.PROFILING_ENABLE
        )

    def __call__(self) -> float:
        """Wait for recorded OpenCL events and return elapsed seconds (or NaN)."""
        for e in self.events:
            e.wait()
        if self.markers is not None:
            for m in self.markers:
                m.wait()
        elif not self.events:
            return math.nan
        if not self._profiling_enabled():
            return math.nan
        try:
            ns = (
                self.markers[1].profile.end - self.markers[0].profile.start
                if self.markers is not None
                else sum(e.profile.end - e.profile.start for e in self.events)
            )
        except cl.Error as exc:
            if exc.code != cl.status_code.PROFILING_INFO_NOT_AVAILABLE:
                raise
            return math.nan
        return ns * 1.0e-9


def make_stage_timer(
    queue: cl.CommandQueue, events: Sequence[cl.Event | None] = (), *,
    markers: tuple[cl.Event, cl.Event] | None = None,
) -> SumpyTimingFuture:
    """Create a :class:`SumpyTimingFuture` for an FMM/DMK execution stage."""
    return SumpyTimingFuture(queue, events, markers=markers)
