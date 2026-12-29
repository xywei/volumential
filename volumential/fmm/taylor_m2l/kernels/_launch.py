# SPDX-License-Identifier: MIT
"""Context-scoped compiled kernel cache and 1D/2D OpenCL launch helpers."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from loopty import Rows, Schedule

from volumential._runtime.device import collect_events, inner_opencl_context
from volumential._runtime.schedule import select_2d_schedule, specialize_schedule
from volumential.fmm.taylor_m2l.kernels._schedules import _clear_schedule_caches


if TYPE_CHECKING:
    import pyopencl as cl


_COMPILED_CACHE: weakref.WeakKeyDictionary[
    cl.Context, dict[tuple[Any, ...], Any]
] = weakref.WeakKeyDictionary()

# Integer/boolean parameter names that carry data flags rather than Fin indices
_NON_INDEX_INT_ARGS: frozenset[str] = frozenset(
    {
        "w_re_bits",
        "w_im_bits",
        "tgt_use_decay0",
        "ch_bits_lsb",
        "m_bits_lsb",
        "jm_is_odd",
        "cid_fx",
        "cid_fy",
    }
)


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL kernel launches."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def launch_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    inner_extent: int,
    outer_extent: int,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 2D Loopty kernel on
    *queue*."""
    cla = _require_pyopencl_array()
    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if isinstance(v, cla.Array):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in _NON_INDEX_INT_ARGS:
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if isinstance(v.values, cla.Array):
                dev_arrays.append(v.values)
            if isinstance(v.offsets, cla.Array):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_2d_schedule(
        sched_fn, queue, transform, int(inner_extent), int(outer_extent)
    )
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(inner_opencl_context(ctx))
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def launch_1d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    spec_items: Sequence[tuple[str, Any]],
    args: dict[str, Any],
    *,
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Select, specialize, cache-compile, and launch a 1D Loopty kernel on
    *queue*."""
    from volumential._runtime.schedule import select_1d_schedule

    cla = _require_pyopencl_array()
    dev_arrays: list[Any] = []
    static_idx_names: list[str] = []
    for k, v in args.items():
        if isinstance(v, cla.Array):
            dev_arrays.append(v)
            if v.dtype.kind in ("i", "u") and k not in _NON_INDEX_INT_ARGS:
                static_idx_names.append(k)
        elif isinstance(v, Rows):
            static_idx_names.append(k)
            if isinstance(v.values, cla.Array):
                dev_arrays.append(v.values)
            if isinstance(v.offsets, cla.Array):
                dev_arrays.append(v.offsets)

    once_key = tuple(static_idx_names)
    sched = select_1d_schedule(sched_fn, queue, transform)
    if spec_items:
        sched = specialize_schedule(sched, *spec_items)

    ctx = queue.context
    ctx_cache = _COMPILED_CACHE.get(ctx)
    if ctx_cache is None:
        ctx_cache = {}
        _COMPILED_CACHE[ctx] = ctx_cache
    comp_key = (sched, once_key)
    compiled = ctx_cache.get(comp_key)
    if compiled is None:
        base_comp = sched.compiled(inner_opencl_context(ctx))
        compiled = base_comp.checking_once(*once_key) if once_key else base_comp
        ctx_cache[comp_key] = compiled

    evts = collect_events(wait_for, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def clear_compiled_cache() -> None:
    """Release all context-scoped compiled Loopty kernels and schedule caches."""
    _COMPILED_CACHE.clear()
    _clear_schedule_caches()
