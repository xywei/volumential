# SPDX-License-Identifier: MIT
"""Loopty Native-C CPU execution backend (``backend="loopty-c"``)."""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from types import MethodType
from typing import Any, Literal
from weakref import WeakSet, ref

import numpy as np
from loopty import Rows, Schedule
from loopty.backends import disk_cache as _loopty_disk_cache, native_c as _loopty_nc
from loopty.backends.native_c import (
    CompilerCapabilities,
    HostScratchPool,
    NativeCUnavailableError,
)


VALID_CPU_BACKENDS: frozenset[str] = frozenset({"opencl", "loopty-c"})
CPUBackend = Literal["opencl", "loopty-c"]
NativeCBackendKind = Literal["loopy", "lir"]
_CC_ENV_VARS: tuple[str, ...] = ("VOLUMENTIAL_CC", "LOOPTY_CC", "CC")
_NO_CC_MSG = (
    "No working C99 compiler found for backend='loopty-c'; "
    "install gcc/clang or set VOLUMENTIAL_CC/CC, or fall back to backend='opencl'."
)
_CACHE_LOCK, _ENV_LOCK = threading.Lock(), threading.Lock()
_COMPILED_BY_KEY: dict[tuple[Any, ...], NativeCKernel] = {}
_SCHEDULE_KERNEL_CACHE: dict[tuple[Any, ...], NativeCKernel] = {}
_STAGE_SCRATCH_MAX_BYTES: int = 32 * 1024 * 1024
_STAGE_SCRATCH_TLS, _KEEPING = threading.local(), threading.local()
_STAGE_SCRATCH_POOLS: WeakSet[HostScratchPool] = WeakSet()
_EXTRA_CACHE_CLEARERS: list[Callable[[], None]] = []
_NUMBERS = (bool, int, float, complex, np.number, np.bool_)
_PLAIN = (bool, int, float, complex, str, np.generic, np.dtype, MethodType)


def _stage_scratch_pool() -> HostScratchPool:
    pool: HostScratchPool | None = getattr(_STAGE_SCRATCH_TLS, "pool", None)
    if pool is None:
        pool = HostScratchPool()
        _STAGE_SCRATCH_TLS.pool = pool
        with _CACHE_LOCK:
            _STAGE_SCRATCH_POOLS.add(pool)
    return pool


@contextlib.contextmanager
def _with_volumential_cache_dir() -> Iterator[None]:
    override = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR")
    if not override:
        yield
        return
    with _ENV_LOCK:
        prev = os.environ.get("LOOPTY_CACHE_DIR")
        os.environ["LOOPTY_CACHE_DIR"] = override
        try:
            yield
        finally:
            if prev is None:
                os.environ.pop("LOOPTY_CACHE_DIR", None)
            else:
                os.environ["LOOPTY_CACHE_DIR"] = prev


def normalize_cpu_backend(
    backend: str | None = None, *, use_native_c: bool = False
) -> CPUBackend:
    """Normalize *backend* and *use_native_c* to ``'opencl'`` or ``'loopty-c'``."""
    if backend is None:
        return "loopty-c" if use_native_c else "opencl"
    if not isinstance(backend, str):
        raise TypeError(
            f"backend must be a string or None, got {type(backend).__name__}"
        )
    norm = backend.strip().lower()
    if norm not in VALID_CPU_BACKENDS:
        raise ValueError(
            f"unknown backend={backend!r}; expected one of "
            f"{sorted(VALID_CPU_BACKENDS)}"
        )
    if use_native_c and norm != "loopty-c":
        raise ValueError(
            f"conflicting options: backend={backend!r} with use_native_c=True"
        )
    return "loopty-c" if norm == "loopty-c" else "opencl"


def find_c_compiler(explicit: str | None = None) -> str | None:
    """Locate a C99 compiler executable on the host, or return ``None``."""
    return _loopty_nc.find_c_compiler(explicit, env_vars=_CC_ENV_VARS)


def probe_c_compiler(explicit: str | None = None) -> CompilerCapabilities | None:
    """Probe and cache the active C99 compiler's OpenMP and ISA flags."""
    cc = find_c_compiler(explicit)
    return None if cc is None else _loopty_nc.probe_c_compiler(
        cc, env_vars=_CC_ENV_VARS
    )


def native_c_available(explicit_cc: str | None = None) -> bool:
    """Return ``True`` when a C99 compiler is found for ``backend='loopty-c'``."""
    return probe_c_compiler(explicit_cc) is not None


def native_c_cache_dir() -> Path:
    """Return the persistent Native-C disk cache root directory."""
    if override := os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR"):
        base = Path(override)
    else:
        root = _loopty_disk_cache.cache_root()
        uid = getattr(os, "getuid", lambda: 0)()
        base = (
            root if root is not None
            else Path(tempfile.gettempdir()) / f"volumential_native_c_{uid}"
        )
    base.mkdir(parents=True, exist_ok=True)
    return base


def clear_native_c_cache(*, remove_disk: bool = False) -> None:
    """Clear in-memory compiled Native-C caches (and optionally disk ``.so``)."""
    with _CACHE_LOCK:
        _COMPILED_BY_KEY.clear()
        _SCHEDULE_KERNEL_CACHE.clear()
        for pool in tuple(_STAGE_SCRATCH_POOLS):
            pool.clear()
    for clearer in _EXTRA_CACHE_CLEARERS:
        clearer()
    with _with_volumential_cache_dir():
        _loopty_nc.clear_native_c_cache(remove_disk=remove_disk)
    if remove_disk:
        for so_file in native_c_cache_dir().glob("*.so"):
            with contextlib.suppress(OSError):
                so_file.unlink()


class NativeCKernel:
    """Zero-copy compiled Loopty ``target='c'`` kernel delegating to Loopty."""

    __slots__ = ("_inner", "_int_narrow_checks")

    def __init__(self, inner: _loopty_nc.NativeCKernel) -> None:
        self._inner = inner
        self._int_narrow_checks = tuple(
            (kind, cname, src, dt, int(np.iinfo(dt).min), int(np.iinfo(dt).max))
            for kind, cname, dt, _c, src, _ax, _ct in inner._dispatch
            if kind in (0, 1) and dt.kind == "i"
        )

    def bind(self, *args: Any, **kwargs: Any) -> _loopty_nc.BoundNativeCKernel:
        """Bind fixed host arrays once and return a zero-overhead callable."""
        if self._int_narrow_checks:
            self._check_int_narrowing(args, kwargs)
        bound: _loopty_nc.BoundNativeCKernel | None = None
        try:
            bound = self._inner.bind(*args, **kwargs)
            return bound
        finally:
            owners: tuple[Any, ...] = (
                self._inner,
                getattr(bound, "_kernel", None) if bound is not None else None,
                *getattr(self._inner, "_variants", {}).values(),
            )
            for owner in owners:
                if owner is not None and getattr(owner, "_last_bind_meta", None):
                    owner._last_bind_meta = None

    def checking_once(self, *names: str) -> NativeCKernel:
        """Return a view checking *names* once per live buffer."""
        return NativeCKernel(self._inner.checking_once(*names))

    def auto_checking_once(self) -> NativeCKernel:
        """Return a view memoizing value checks for read-only checked inputs."""
        return NativeCKernel(self._inner.auto_checking_once())

    def _check_int_narrowing(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        kw = dict(kwargs) if args else kwargs
        for pname, val in zip(self._inner._term_param_names, args, strict=False):
            kw.setdefault(pname, val)
        for kind, cname, src_name, exp_dt, lo, hi in self._int_narrow_checks:
            val: Any = kw.get(src_name)
            if kind == 0:
                arr = val.values if isinstance(val, Rows) else val
                label = f"argument {src_name!r}"
            else:
                arr = (
                    kw[cname] if cname in kw
                    else (val.offsets if isinstance(val, Rows) else None)
                )
                label = f"ragged offsets {cname!r}"
            if arr is None or (isinstance(arr, np.ndarray) and arr.dtype == exp_dt):
                continue
            raw = arr if isinstance(arr, np.ndarray) else np.asarray(arr)
            if (
                raw.dtype.kind in ("i", "u")
                and raw.dtype.itemsize > exp_dt.itemsize
                and raw.size > 0
                and (int(raw.min()) < lo or int(raw.max()) > hi)
            ):
                raise OverflowError(
                    f"{label} of {self._inner.name} exceeds "
                    f"{exp_dt} range [{lo}, {hi}]"
                )

    @property
    def checked_inputs(self) -> frozenset[str]:
        """Names of the inputs whose values Loopty checks: the index arrays."""
        return frozenset(self._inner._checked_params) - self._inner._written_names

    @property
    def written(self) -> frozenset[str]:
        """Names of the arrays that the kernel writes."""
        return frozenset(self._inner._written_names)

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled native-C kernel in place on host NumPy buffers."""
        keeping: SolverCalls | None = getattr(_KEEPING, "calls", None)
        if keeping is None or args:
            self.call_once(*args, **kwargs)
        else:
            keeping._call(self, kwargs)

    def _invoke_once(self, *args: Any, **kwargs: Any) -> None:
        self._inner(*args, **kwargs)

    def call_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the kernel once via Loopty's ``CallPlan`` without keeping."""
        record: _Recording | None = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            record.do_not_keep()
        if self._int_narrow_checks:
            self._check_int_narrowing(args, kwargs)
        self._invoke_once(*args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)

    def __repr__(self) -> str:
        return repr(self._inner)


def _wrap_native_c_kernel(inner: _loopty_nc.NativeCKernel) -> NativeCKernel:
    key = (inner.so_path, inner.name, inner.compile_flags, inner._term_param_names)
    with _CACHE_LOCK:
        wrapped = _COMPILED_BY_KEY.get(key)
        if wrapped is None:
            wrapped = _COMPILED_BY_KEY[key] = NativeCKernel(inner)
        return wrapped


def compile_native_c_schedule(
    sched: Schedule, *, native: bool = True, openmp: bool = True,
    contract: bool | None = None, explicit_cc: str | None = None,
    backend: NativeCBackendKind = "loopy",
) -> NativeCKernel:
    """Compile a checked Loopty ``target='c'`` :class:`~loopty.Schedule`."""
    caps = probe_c_compiler(explicit_cc)
    if caps is None:
        raise NativeCUnavailableError(_NO_CC_MSG)
    with _with_volumential_cache_dir():
        inner = _loopty_nc.compile_native_c(
            sched, native=native, openmp=openmp, contract=contract,
            explicit_cc=caps.compiler, env_vars=_CC_ENV_VARS, backend=backend,
        )
    return _wrap_native_c_kernel(inner)


def compile_native_c_kernel(
    kern: Any, schedule: Callable[[Schedule], Schedule] | None = None, *,
    native: bool = True, openmp: bool = True, contract: bool | None = None,
    explicit_cc: str | None = None, kept_only: bool = False,
) -> NativeCKernel:
    """Compile a :class:`~loopty.Kernel` via Loopty's persistent ``compile_c``."""
    cc = find_c_compiler(explicit_cc)
    if cc is None:
        raise NativeCUnavailableError(_NO_CC_MSG)
    with _with_volumential_cache_dir():
        inner = kern.compile_c(
            schedule, kept_only=kept_only, native=native, openmp=openmp,
            contract=contract, explicit_cc=cc, env_vars=_CC_ENV_VARS,
        )
    return _wrap_native_c_kernel(inner)


def compile_native_c_stage(
    kern_or_sched: Any, schedule: Callable[[Schedule], Schedule] | None = None, *,
    native: bool = True, openmp: bool = True, contract: bool | None = None,
    explicit_cc: str | None = None, backend: NativeCBackendKind = "lir",
) -> NativeCKernel:
    """Compile a multi-stage ``@kernel`` / ``LIRKernelCall`` to one C99 entry."""
    base = (
        kern_or_sched if isinstance(kern_or_sched, Schedule)
        else Schedule(kern_or_sched, target="c")
    )
    return compile_native_c_schedule(
        base if schedule is None else schedule(base), native=native,
        openmp=openmp, contract=contract, explicit_cc=explicit_cc, backend=backend,
    )


def _cached_kernel(
    cache_key: tuple[Any, ...], factory: Callable[[], NativeCKernel]
) -> NativeCKernel:
    with _CACHE_LOCK:
        existing = _SCHEDULE_KERNEL_CACHE.get(cache_key)
    if existing is not None:
        return existing
    compiled = factory()
    with _CACHE_LOCK:
        _SCHEDULE_KERNEL_CACHE[cache_key] = compiled
    return compiled


def cached_native_c_kernel(
    cache_key: tuple[Any, ...], schedule_builder: Any, *, native: bool = True,
    openmp: bool = True, contract: bool | None = None,
    backend: NativeCBackendKind = "loopy",
) -> NativeCKernel:
    """Look up or compile a :class:`NativeCKernel` keyed by *cache_key*."""
    return _cached_kernel(
        cache_key,
        lambda: compile_native_c_schedule(
            schedule_builder(), native=native, openmp=openmp,
            contract=contract, backend=backend,
        ),
    )


def _read_only(arr: np.ndarray) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iub":
        return arr
    view, owner = arr[...], arr
    while isinstance(owner, np.ndarray):
        owner.setflags(write=False)
        owner = owner.base
    return view


def _bind_fixed(kern: NativeCKernel, kwargs: dict[str, Any]) -> Callable[[], None]:
    checked, written, fixed = kern.checked_inputs, kern.written, dict(kwargs)
    for name, val in kwargs.items():
        if name in written:
            continue
        own = _read_only if name in checked else (
            lambda a: a[...] if isinstance(a, np.ndarray) else a
        )
        if isinstance(val, Rows):
            offs = _read_only(val.offsets)
            if offs.dtype != np.int64 or not offs.flags.c_contiguous:
                offs = _read_only(np.ascontiguousarray(val.offsets, dtype=np.int64))
            fixed[name] = Rows(own(val.values), offsets=offs)
        else:
            fixed[name] = own(val)
    return kern.bind(**fixed)


def _layout(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return (
            val.__array_interface__["data"][0],
            val.shape, val.strides, val.dtype,
        )
    if isinstance(val, Rows):
        return (_layout(val.values), _layout(val.offsets))
    return (type(val), val) if isinstance(val, _NUMBERS) else None


def _same_arguments(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return bool(_layout(a) == _layout(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same_arguments, a, b))
    return isinstance(a, _PLAIN) and bool(a == b)


def _root(arr: Any) -> Any:
    while isinstance(arr, np.ndarray) and isinstance(arr.base, np.ndarray):
        arr = arr.base
    return arr


def _snapshot(arg: Any) -> Any:
    return type(arg)(map(_snapshot, arg)) if isinstance(arg, (list, tuple)) else arg


class DirectCalls:
    """How a stage driver runs its work directly without keeping bound steps."""

    def on(self, kern: NativeCKernel) -> Callable[..., None]:
        """Return *kern* as the function that the driver calls."""
        return kern

    def zero(self, arr: np.ndarray) -> None:
        """Set *arr* to zero."""
        zero_array_native_c(arr)

    def do(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Call *func*, which writes its result to one of its arguments."""
        func(*args, **kwargs)

    def do_not_keep(self) -> None:
        """Say that the driver does work that must not be left out."""


DIRECT_CALLS = DirectCalls()


class _Recording(DirectCalls):
    def __init__(self) -> None:
        self.steps: list[Callable[[], Any]] = []
        self.complete, self.in_step = True, False

    def on(self, kern: NativeCKernel) -> Callable[..., None]:
        def call(**kwargs: Any) -> None:
            if self.complete:
                self._step(_bind_fixed(kern, kwargs))
            else:
                kern(**kwargs)

        return call

    def zero(self, arr: np.ndarray) -> None:
        if arr.nbytes < _PARALLEL_ZERO_BYTES or not _whole_u64(arr):
            self._step(partial(arr.fill, 0))
        else:
            words = arr.reshape(-1).view(np.uint64)
            self._step(_bind_fixed(_zero_u64_native_c_kernel(), {"out": words}))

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
        record, outer = _Recording(), getattr(_KEEPING, "record", None)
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
    addr = source.__array_interface__["data"][0]
    return calls.empty(f"{name} from {addr}", shape, dtype)


def packed(source: np.ndarray, dtype: Any = None) -> np.ndarray:
    """Return *source*, or a persistent contiguous copy of type *dtype*."""
    dt = source.dtype if dtype is None else np.dtype(dtype)
    if source.flags.c_contiguous and source.dtype == dt:
        return source
    out = temporary_for(f"{dt} copy", source, source.shape, dt)
    np.copyto(out, source, casting="same_kind")
    return out


class SolverCalls:
    """Per-solver pool of persistent host buffers and bound Native-C calls."""

    KEEP_SOLVES = 4

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled, self._lock = enabled, threading.RLock()
        self._thread: int | None = None
        self._n_solve = 0
        self.scratch = HostScratchPool()
        self._pools: WeakSet[HostScratchPool] = WeakSet([self.scratch])
        self._adopted: list[ref[np.ndarray]] = []
        self._stages: dict[Any, BoundCalls] = {}
        self._calls: dict[Any, list[Any]] = {}

    def __reduce__(self) -> Any:
        return (partial(SolverCalls, enabled=self.enabled), ())

    def new_pool(self) -> HostScratchPool:
        """Return a scratch pool whose buffers stay bound across solves."""
        pool = HostScratchPool()
        self._pools.add(pool)
        return pool

    def adopt(self, arrays: Iterable[np.ndarray]) -> None:
        """Register externally owned persistent arrays with this solver."""
        self._adopted += [ref(_root(arr)) for arr in arrays]

    @property
    def active(self) -> bool:
        """Whether this thread is currently inside :meth:`solving`."""
        return self._thread == threading.get_ident()

    @contextlib.contextmanager
    def solving(self, keep: bool = True) -> Iterator[None]:
        """Keep persistent buffers and bound calls for the duration of a solve."""
        if not self.enabled:
            yield
            return
        with self._lock:
            if not keep:
                yield
                return
            outer = self._thread, getattr(_KEEPING, "calls", None)
            try:
                try:
                    self._thread = threading.get_ident()
                    _KEEPING.calls = self
                    self._n_solve += outer[0] is None
                    yield
                finally:
                    self._thread, _KEEPING.calls = outer
            finally:
                self._thread, _KEEPING.calls = outer
            if outer[0] is None:
                oldest = self._n_solve - self.KEEP_SOLVES
                for key in [k for k, c in self._calls.items() if c[2] < oldest]:
                    del self._calls[key]

    def clear(self) -> None:
        """Drop all cached arrays, stage recordings, and bound calls."""
        with self._lock:
            for pool in self._pools:
                pool.clear()
            self._stages.clear()
            self._calls.clear()

    def empty(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return persistent uninitialized workspace array *name*."""
        return (
            self.scratch.get(f"kept {name}", tuple(shape), dtype)
            if self.active else np.empty(shape, dtype=dtype)
        )

    def zeros(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return persistent zero-filled workspace array *name*."""
        return (
            zero_array_native_c(self.empty(name, shape, dtype))
            if self.active else np.zeros(shape, dtype=dtype)
        )

    def hold(self, name: str, arr: Any, dtype: Any = None) -> np.ndarray:
        """Return *arr* in a persistent C-contiguous array of type *dtype*."""
        dt = arr.dtype if dtype is None else np.dtype(dtype)
        if not self.active:
            return np.ascontiguousarray(arr, dtype=dt)
        if arr.dtype == dt and arr.flags.c_contiguous and self._owns(arr):
            return arr
        out = self.empty(name, arr.shape, dt)
        np.copyto(out, arr, casting="same_kind")
        return out

    def release(self, result: Any) -> Any:
        """Return *result*, copying if backed by solver-owned scratch memory."""
        if not isinstance(result, np.ndarray):
            return result
        if result.dtype != object:
            return result.copy() if self._owns(result) else result
        out = result.copy()
        for i in np.ndindex(out.shape):
            out[i] = self.release(out[i])
        return out

    def _owns(self, arr: Any) -> bool:
        root = _root(arr)
        return any(
            root is _root(b) for p in self._pools for b in p._bufs.values()
        ) or any(root is own() for own in self._adopted)

    def run(
        self, stage: Any, driver: Callable[..., None], *args: Any, **kwargs: Any
    ) -> None:
        """Run *driver* for *stage*, replaying recorded :class:`BoundCalls`."""
        if not self.active:
            driver(*args, **kwargs)
            return
        self._stages.setdefault(stage, BoundCalls()).run(driver, *args, **kwargs)

    def _call(self, kern: NativeCKernel, kwargs: dict[str, Any]) -> None:
        record: _Recording | None = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            record.do_not_keep()
        parts = [_layout(val) for val in kwargs.values()]
        key = None if any(p is None for p in parts) else (kern, *kwargs, *parts)
        if key is None:
            kern.call_once(**kwargs)
            return
        kept = self._calls.get(key)
        if kept is None:
            if not all(self._owns(kwargs[n]) for n in kern.written & kwargs.keys()):
                kern.call_once(**kwargs)
                return
            try:
                bound = _bind_fixed(kern, kwargs)
            except (TypeError, ValueError):
                kern.call_once(**kwargs)
                return
            kept = self._calls[key] = [bound, tuple(kwargs.values()), 0]
        kept[2] = self._n_solve
        kept[0]()


from volumential._runtime.native_c_backend._ops import (  # noqa: E402
    _PARALLEL_ZERO_BYTES,
    _contract_axis_native_c_kernel,
    _gather_leaf_particles_native_c_kernel,
    _tensor_contract_2d_stage_native_c_kernel,
    _tensor_contract_3d_stage_native_c_kernel,
    _transpose_2d_native_c_kernel,
    _whole_u64,
    _zero_u64_native_c_kernel,
    contract_axis_native_c,
    contract_axis_native_c_schedule,
    copy_2d_contiguous_native_c,
    gather_boxes_native_c,
    gather_channels_1d_kernel,
    gather_channels_1d_native_c,
    gather_leaf_particles_native_c,
    gather_unpack_fp16_boxes_native_c,
    per_box_rescale_native_c,
    per_box_unscale_native_c,
    scatter_add_leaf_particles_native_c,
    scatter_boxes_native_c,
    tensor_contract_2d_stage_kernel,
    tensor_contract_3d_stage_kernel,
    tensor_contract_nd_native_c,
    transpose_2d_native_c,
    zero_array_native_c,
    zero_u64_kernel,
)


__all__ = [
    "DIRECT_CALLS", "VALID_CPU_BACKENDS", "BoundCalls", "CPUBackend",
    "CompilerCapabilities", "DirectCalls", "HostScratchPool",
    "NativeCBackendKind", "NativeCKernel", "NativeCUnavailableError",
    "SolverCalls", "cached_native_c_kernel", "clear_native_c_cache",
    "compile_native_c_kernel", "compile_native_c_schedule",
    "compile_native_c_stage", "contract_axis_native_c",
    "contract_axis_native_c_schedule", "copy_2d_contiguous_native_c",
    "find_c_compiler", "gather_boxes_native_c", "gather_channels_1d_kernel",
    "gather_channels_1d_native_c", "gather_leaf_particles_native_c",
    "gather_unpack_fp16_boxes_native_c", "keep_pool", "native_c_available",
    "native_c_cache_dir", "normalize_cpu_backend", "packed",
    "per_box_rescale_native_c", "per_box_unscale_native_c", "probe_c_compiler",
    "scatter_add_leaf_particles_native_c", "scatter_boxes_native_c",
    "temporary_for", "tensor_contract_2d_stage_kernel",
    "tensor_contract_3d_stage_kernel", "tensor_contract_nd_native_c",
    "transpose_2d_native_c", "zero_array_native_c", "zero_u64_kernel",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
_PRIV = (
    _contract_axis_native_c_kernel,
    _tensor_contract_2d_stage_native_c_kernel,
    _tensor_contract_3d_stage_native_c_kernel,
    _gather_leaf_particles_native_c_kernel, _transpose_2d_native_c_kernel,
)
del _PRIV
