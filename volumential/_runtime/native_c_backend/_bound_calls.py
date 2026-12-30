# SPDX-License-Identifier: MIT
"""Persistent host-buffer pools and bound Native-C call recording."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows
from loopty.backends.native_c import HostScratchPool

from volumential._runtime.native_c_backend._compiler import (
    _KEEPING,
    NativeCKernel,
    _pkg,
)


if TYPE_CHECKING:
    from volumential._runtime.native_c_backend import SolverCalls


def _get_bind_fixed() -> Callable[
    [NativeCKernel, dict[str, Any]], Callable[[], None]
]:
    pkg = _pkg()
    return (
        getattr(pkg, "_bind_fixed", _bind_fixed) if pkg is not None else _bind_fixed
    )


class DirectCalls:
    """How a stage driver runs its work directly without keeping bound steps."""

    def on(self, kern: NativeCKernel) -> Callable[..., None]:
        """Return *kern* as the function that the driver calls."""
        return kern

    def zero(self, arr: np.ndarray) -> None:
        """Set *arr* to zero."""
        from volumential._runtime.native_c_backend._ops import zero_array_native_c

        zero_array_native_c(arr)

    def do(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Call *func*, which writes its result to one of its arguments."""
        func(*args, **kwargs)

    def do_not_keep(self) -> None:
        """Say that the driver does work that must not be left out."""


#: Default unrecorded stage-driver call dispatcher.
DIRECT_CALLS = DirectCalls()


class _Recording(DirectCalls):
    """Runs the work of a driver and keeps it as a list of bound steps."""

    def __init__(self) -> None:
        self.steps: list[Callable[[], Any]] = []
        self.complete = True
        self.in_step = False

    def on(self, kern: NativeCKernel) -> Callable[..., None]:
        def call(**kwargs: Any) -> None:
            if self.complete:
                self._step(_get_bind_fixed()(kern, kwargs))
            else:
                kern(**kwargs)

        return call

    def zero(self, arr: np.ndarray) -> None:
        from volumential._runtime.native_c_backend._ops import (
            _PARALLEL_ZERO_BYTES,
            _whole_u64,
            _zero_u64_native_c_kernel,
        )

        if arr.nbytes < _PARALLEL_ZERO_BYTES or not _whole_u64(arr):
            self._step(partial(arr.fill, 0))
        else:
            words = arr.reshape(-1).view(np.uint64)
            self._step(
                _get_bind_fixed()(_zero_u64_native_c_kernel(), {"out": words})
            )

    def do(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        self._step(partial(func, *args, **kwargs))

    def do_not_keep(self) -> None:
        self.complete = False

    def _step(self, step: Callable[[], Any]) -> None:
        self.in_step = True
        try:
            step()
        finally:
            self.in_step = False
        self.steps.append(step)


def _read_only(arr: np.ndarray) -> np.ndarray:
    """Mark *arr* and its owning base chain read-only; return a writable view."""
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iub":
        return arr
    view = arr[...]
    owner: Any = arr
    while isinstance(owner, np.ndarray):
        owner.setflags(write=False)
        owner = owner.base
    return view


def _view(arr: Any) -> Any:
    return arr[...] if isinstance(arr, np.ndarray) else arr


def _bind_fixed(kern: NativeCKernel, kwargs: dict[str, Any]) -> Callable[[], None]:
    """Bind *kern* via Loopty ``BoundNativeCKernel`` and freeze checked indices."""
    checked, written = kern.checked_inputs, kern.written
    fixed = dict(kwargs)
    for name, val in kwargs.items():
        if name in written:
            continue
        own = _read_only if name in checked else _view
        if isinstance(val, Rows):
            offsets = _read_only(val.offsets)
            if offsets.dtype != np.int64 or not offsets.flags.c_contiguous:
                offsets = _read_only(
                    np.ascontiguousarray(val.offsets, dtype=np.int64)
                )
            fixed[name] = Rows(own(val.values), offsets=offsets)
        else:
            fixed[name] = own(val)
    return kern.bind(**fixed)


_NUMBERS = (bool, int, float, complex, np.number, np.bool_)


def _layout(val: Any) -> Any:
    """Return layout fingerprint for an argument, or ``None`` if unsupported."""
    if isinstance(val, np.ndarray):
        addr = val.__array_interface__["data"][0]
        return (addr, val.shape, val.strides, val.dtype)
    if isinstance(val, Rows):
        return (_layout(val.values), _layout(val.offsets))
    return (type(val), val) if isinstance(val, _NUMBERS) else None


def _same_arguments(a: Any, b: Any) -> bool:
    """Return whether two arguments represent the same arrays or scalars."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return bool(_layout(a) == _layout(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same_arguments, a, b))
    plain = (bool, int, float, complex, str, np.generic, np.dtype, MethodType)
    return isinstance(a, plain) and bool(a == b)


def _root(arr: Any) -> Any:
    """Return the root owning ndarray of *arr*."""
    while isinstance(arr, np.ndarray) and isinstance(arr.base, np.ndarray):
        arr = arr.base
    return arr


def _snapshot(arg: Any) -> Any:
    """Snapshot list/tuple containers so later caller mutations do not alias."""
    return type(arg)(map(_snapshot, arg)) if isinstance(arg, (list, tuple)) else arg


class BoundCalls:
    """Cached sequence of ``BoundNativeCKernel`` steps for one stage driver."""

    def __init__(self) -> None:
        self._args: Any = None
        self._steps: list[Callable[[], Any]] = []

    def run(self, driver: Callable[..., None], *args: Any, **kwargs: Any) -> None:
        """Run *driver* on these arguments, replaying bound steps when unchanged."""
        given = [driver, *args, *kwargs.keys(), *kwargs.values()]
        steps, kept = self._steps, self._args
        self._steps, self._args = [], None
        if kept is not None and _same_arguments(given, kept):
            for step in steps:
                step()
            self._steps, self._args = steps, kept
            return
        record = _Recording()
        outer = getattr(_KEEPING, "record", None)
        try:
            _KEEPING.record = record
            driver(*args, calls=record, **kwargs)
        finally:
            _KEEPING.record = outer
        if record.complete:
            self._steps, self._args = record.steps, _snapshot(given)


def keep_pool(pool: HostScratchPool) -> HostScratchPool:
    """Register *pool* with the active :class:`SolverCalls` context if present."""
    calls: SolverCalls | None = getattr(_KEEPING, "calls", None)
    if calls is not None:
        calls._pools.add(pool)
    return pool


def temporary_for(
    name: str, source: np.ndarray, shape: Sequence[int], dtype: Any
) -> np.ndarray:
    """Return a persistent scratch array keyed to *source* inside a solve."""
    calls: SolverCalls | None = getattr(_KEEPING, "calls", None)
    if calls is None or not calls._owns(source):
        return np.empty(shape, dtype=dtype)
    address = source.__array_interface__["data"][0]
    return calls.empty(f"{name} from {address}", shape, dtype)


def packed(source: np.ndarray, dtype: Any = None) -> np.ndarray:
    """Return *source*, or a persistent contiguous copy of type *dtype*."""
    dt = source.dtype if dtype is None else np.dtype(dtype)
    if source.flags.c_contiguous and source.dtype == dt:
        return source
    out = temporary_for(f"{dt} copy", source, source.shape, dt)
    np.copyto(out, source, casting="same_kind")
    return out
