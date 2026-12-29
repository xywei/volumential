# SPDX-License-Identifier: MIT
"""Loopty Native-C CPU execution backend (``backend="loopty-c"``).

Thin Layer-0 adapter delegating compilation, persistent disk caching,
shared ``CallPlan`` validation, ``BoundNativeCKernel`` dispatch, and
whole-stage ``LIRTarget`` / multi-stage ``@kernel`` lowering directly to
:mod:`loopty` ``>= 0.19.0``.

This module sits strictly at Layer 0 (:mod:`volumential._runtime`) and
contains zero FMM, DMK, or near-field table logic.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import lru_cache, partial
from pathlib import Path
from types import MethodType
from typing import Any, Literal
from weakref import WeakSet, ref

import numpy as np
from loopty import Arr, DType, Fin, Rows, Schedule, dims, kernel, reduce_sum
from loopty.backends import (
    disk_cache as _loopty_disk_cache,
    native_c as _loopty_nc,
)
from loopty.backends.native_c import (
    CompilerCapabilities,
    HostScratchPool,
    NativeCUnavailableError,
)

from volumential._runtime.tensor_ops import (
    _choose_multistage_contract_order,
    _is_complex_dtype,
    contract_axis_kernel,
    copy_2d_contiguous_kernel,
    gather_boxes_kernel,
    gather_leaf_particles_kernel,
    gather_leaf_particles_weighted_kernel,
    gather_unpack_fp16_boxes_kernel,
    per_box_quantize_fp16_kernel,
    per_box_unpack_fp16_kernel,
    scatter_add_leaf_particles_kernel,
    scatter_boxes_kernel,
    transpose_2d_kernel,
)


#: Valid CPU execution backends supported by Volumential solvers.
VALID_CPU_BACKENDS: frozenset[str] = frozenset({"opencl", "loopty-c"})

CPUBackend = Literal["opencl", "loopty-c"]
NativeCBackendKind = Literal["loopy", "lir"]

_CC_ENV_VARS: tuple[str, ...] = ("VOLUMENTIAL_CC", "LOOPTY_CC", "CC")
_NO_CC_MSG = (
    "No working C99 compiler found for backend='loopty-c'; "
    "install gcc/clang or set VOLUMENTIAL_CC/CC, "
    "or fall back to backend='opencl'."
)

_CACHE_LOCK = threading.Lock()
_ENV_LOCK = threading.Lock()
_COMPILED_BY_KEY: dict[tuple[Any, ...], NativeCKernel] = {}
_SCHEDULE_KERNEL_CACHE: dict[tuple[Any, ...], NativeCKernel] = {}

#: Cap per-call heap scratch for whole-stage 2D/3D contractions before chunking
#: ``lead_size`` (bounds persistent per-thread scratch while keeping single-call
#: dispatch for typical box counts).
_STAGE_SCRATCH_MAX_BYTES: int = 32 * 1024 * 1024

_STAGE_SCRATCH_TLS = threading.local()
_STAGE_SCRATCH_POOLS: WeakSet[HostScratchPool] = WeakSet()


def _stage_scratch_pool() -> HostScratchPool:
    """Return the current thread's reusable aligned stage scratch pool."""
    pool: HostScratchPool | None = getattr(_STAGE_SCRATCH_TLS, "pool", None)
    if pool is None:
        pool = HostScratchPool()
        _STAGE_SCRATCH_TLS.pool = pool
        with _CACHE_LOCK:
            _STAGE_SCRATCH_POOLS.add(pool)
    return pool


@contextlib.contextmanager
def _with_volumential_cache_dir() -> Iterator[None]:
    """Honor ``VOLUMENTIAL_NATIVE_C_CACHE_DIR`` for Loopty's disk cache."""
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
    backend: str | None = None,
    *,
    use_native_c: bool = False,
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
            f"unknown backend={backend!r}; "
            f"expected one of {sorted(VALID_CPU_BACKENDS)}"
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
    if cc is None:
        return None
    return _loopty_nc.probe_c_compiler(cc, env_vars=_CC_ENV_VARS)


def native_c_available(explicit_cc: str | None = None) -> bool:
    """Return ``True`` when a C99 compiler is found for ``backend='loopty-c'``."""
    return probe_c_compiler(explicit_cc) is not None


def native_c_cache_dir() -> Path:
    """Return the persistent Native-C disk cache root directory."""
    override = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR")
    if override:
        base = Path(override)
    else:
        root = _loopty_disk_cache.cache_root()
        if root is not None:
            base = root
        else:
            uid = getattr(os, "getuid", lambda: 0)()
            base = Path(tempfile.gettempdir()) / f"volumential_native_c_{uid}"
    base.mkdir(parents=True, exist_ok=True)
    return base


def clear_native_c_cache(*, remove_disk: bool = False) -> None:
    """Clear in-memory compiled Native-C caches (and optionally disk ``.so``)."""
    with _CACHE_LOCK:
        _COMPILED_BY_KEY.clear()
        _SCHEDULE_KERNEL_CACHE.clear()
        for pool in tuple(_STAGE_SCRATCH_POOLS):
            pool.clear()
    _contract_axis_native_c_kernel.cache_clear()
    with _with_volumential_cache_dir():
        _loopty_nc.clear_native_c_cache(remove_disk=remove_disk)
    if remove_disk:
        for so_file in native_c_cache_dir().glob("*.so"):
            with contextlib.suppress(OSError):
                so_file.unlink()


class NativeCKernel:
    """Zero-copy compiled Loopty ``target='c'`` kernel delegating to Loopty.

    Wraps :class:`loopty.backends.native_c.NativeCKernel` (including its shared
    ``CallPlan`` LRU dispatch and ``BoundNativeCKernel`` fast binding) with an
    explicit :class:`OverflowError` guard against lossy integer-index narrowing
    and transparent :class:`SolverCalls` recording.
    """

    __slots__ = ("_inner", "_int_narrow_checks")

    def __init__(self, inner: _loopty_nc.NativeCKernel) -> None:
        self._inner = inner
        checks: list[tuple[int, str, str, np.dtype[Any], int, int]] = []
        for kind, cname, dt, _const, src_name, _ax, _ct in inner._dispatch:
            if kind in (0, 1) and dt.kind == "i":
                info = np.iinfo(dt)
                checks.append(
                    (kind, cname, src_name, dt, int(info.min), int(info.max))
                )
        self._int_narrow_checks = tuple(checks)

    def bind(self, *args: Any, **kwargs: Any) -> _loopty_nc.BoundNativeCKernel:
        """Bind fixed host arrays once and return a zero-overhead callable."""
        if self._int_narrow_checks:
            self._check_int_narrowing(args, kwargs)
        bound: _loopty_nc.BoundNativeCKernel | None = None
        try:
            bound = self._inner.bind(*args, **kwargs)
            return bound
        finally:
            # loopty 0.19.0 stashes temporary bind metadata on the compiled
            # kernel (or dtype-override variant) during _prepare_invocation
            # without clearing it, which would keep bound arrays alive after
            # the bound call and its solver are destroyed.
            owners: list[Any] = [self._inner]
            if bound is not None:
                owners.append(getattr(bound, "_kernel", None))
            for variant in getattr(self._inner, "_variants", {}).values():
                owners.append(variant)
            for owner in owners:
                if (
                    owner is not None
                    and getattr(owner, "_last_bind_meta", None) is not None
                ):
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
        """Raise :class:`OverflowError` on lossy integer-array narrowing."""
        if args:
            kw: dict[str, Any] = dict(kwargs)
            for pname, val in zip(self._inner._term_param_names, args, strict=False):
                kw.setdefault(pname, val)
        else:
            kw = kwargs
        for kind, cname, src_name, expected_dt, lo, hi in self._int_narrow_checks:
            if kind == 0:
                val = kw.get(src_name)
                if val is None:
                    continue
                arr = val.values if isinstance(val, Rows) else val
                label = f"argument {src_name!r}"
            else:
                if cname in kw:
                    arr = kw[cname]
                else:
                    val = kw.get(src_name)
                    arr = val.offsets if isinstance(val, Rows) else None
                if arr is None:
                    continue
                label = f"ragged offsets {cname!r}"
            if isinstance(arr, np.ndarray):
                if arr.dtype == expected_dt:
                    continue
                raw = arr
            else:
                raw = np.asarray(arr)
            if (
                raw.dtype.kind in ("i", "u")
                and raw.dtype.itemsize > expected_dt.itemsize
                and raw.size > 0
                and (int(raw.min()) < lo or int(raw.max()) > hi)
            ):
                raise OverflowError(
                    f"{label} of {self._inner.name} exceeds "
                    f"{expected_dt} range [{lo}, {hi}]"
                )

    @property
    def checked_inputs(self) -> frozenset[str]:
        """Names of the inputs whose values Loopty checks: the index arrays."""
        inner = self._inner
        return frozenset(inner._checked_params) - inner._written_names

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

    def call_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the kernel once via Loopty's ``CallPlan`` without keeping."""
        record: _Recording | None = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            record.do_not_keep()
        if self._int_narrow_checks:
            self._check_int_narrowing(args, kwargs)
        self._inner(*args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)

    def __repr__(self) -> str:
        return repr(self._inner)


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
_KEEPING = threading.local()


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


class SolverCalls:
    """Per-solver pool of persistent host buffers and bound Native-C calls."""

    #: Solves after which a call that was not used is dropped.
    KEEP_SOLVES = 4

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.RLock()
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
            # Nested try/finally guarantees state restoration even if an
            # interrupt lands directly on the inner finally line.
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
                self._drop_unused()

    def _drop_unused(self) -> None:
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
        if not self.active:
            return np.empty(shape, dtype=dtype)
        return self.scratch.get(f"kept {name}", tuple(shape), dtype)

    def zeros(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return persistent zero-filled workspace array *name*."""
        if not self.active:
            return np.zeros(shape, dtype=dtype)
        return zero_array_native_c(self.empty(name, shape, dtype))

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
            root is _root(buf)
            for pool in self._pools
            for buf in pool._bufs.values()
        ) or any(root is own() for own in self._adopted)

    def run(
        self, stage: Any, driver: Callable[..., None], *args: Any, **kwargs: Any
    ) -> None:
        """Run *driver* for *stage*, replaying recorded :class:`BoundCalls`."""
        if not self.active:
            driver(*args, **kwargs)
            return
        bound = self._stages.get(stage)
        if bound is None:
            bound = self._stages[stage] = BoundCalls()
        bound.run(driver, *args, **kwargs)

    def _call(self, kern: NativeCKernel, kwargs: dict[str, Any]) -> None:
        record: _Recording | None = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            record.do_not_keep()
        key = self._key(kern, kwargs)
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

    @staticmethod
    def _key(kern: NativeCKernel, kwargs: dict[str, Any]) -> Any:
        parts = [_layout(val) for val in kwargs.values()]
        return (
            None if any(part is None for part in parts) else (kern, *kwargs, *parts)
        )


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


def _wrap_native_c_kernel(inner: _loopty_nc.NativeCKernel) -> NativeCKernel:
    """Intern a :class:`NativeCKernel` wrapper keyed by library identity."""
    key = (
        inner.so_path,
        inner.name,
        inner.compile_flags,
        inner._term_param_names,
    )
    with _CACHE_LOCK:
        existing = _COMPILED_BY_KEY.get(key)
        if existing is not None:
            return existing
        wrapped = NativeCKernel(inner)
        _COMPILED_BY_KEY[key] = wrapped
        return wrapped


def compile_native_c_schedule(
    sched: Schedule,
    *,
    native: bool = True,
    openmp: bool = True,
    contract: bool | None = None,
    explicit_cc: str | None = None,
    backend: NativeCBackendKind = "loopy",
) -> NativeCKernel:
    """Compile a checked Loopty ``target='c'`` :class:`~loopty.Schedule`.

    Delegates compilation, ``CallPlan`` construction, compiler probing, and
    persistent disk caching directly to Loopty's ``compile_native_c``
    (supporting both ``backend='loopy'`` and ``backend='lir'`` lowering).
    """
    caps = probe_c_compiler(explicit_cc)
    if caps is None:
        raise NativeCUnavailableError(_NO_CC_MSG)
    with _with_volumential_cache_dir():
        inner = _loopty_nc.compile_native_c(
            sched,
            native=native,
            openmp=openmp,
            contract=contract,
            explicit_cc=caps.compiler,
            env_vars=_CC_ENV_VARS,
            backend=backend,
        )
    return _wrap_native_c_kernel(inner)


def compile_native_c_kernel(
    kern: Any,
    schedule: Callable[[Schedule], Schedule] | None = None,
    *,
    native: bool = True,
    openmp: bool = True,
    contract: bool | None = None,
    explicit_cc: str | None = None,
    kept_only: bool = False,
) -> NativeCKernel:
    """Compile a :class:`~loopty.Kernel` via Loopty's persistent ``compile_c``."""
    cc = find_c_compiler(explicit_cc)
    if cc is None:
        raise NativeCUnavailableError(_NO_CC_MSG)
    with _with_volumential_cache_dir():
        inner = kern.compile_c(
            schedule,
            kept_only=kept_only,
            native=native,
            openmp=openmp,
            contract=contract,
            explicit_cc=cc,
            env_vars=_CC_ENV_VARS,
        )
    return _wrap_native_c_kernel(inner)


def compile_native_c_stage(
    kern_or_sched: Any,
    schedule: Callable[[Schedule], Schedule] | None = None,
    *,
    native: bool = True,
    openmp: bool = True,
    contract: bool | None = None,
    explicit_cc: str | None = None,
    backend: NativeCBackendKind = "lir",
) -> NativeCKernel:
    """Compile a multi-stage ``@kernel`` / ``LIRKernelCall`` to one C99 entrypoint.

    Accepts a :class:`~loopty.Schedule` or a multi-stage :class:`~loopty.Kernel`
    (calling sub-``@kernel``s with body-local intermediates) and lowers the
    whole stage via Loopty ``0.19+`` ``LIRTarget`` (``backend='lir'``, default)
    or ``backend='loopy'`` with shared ``CallPlan`` dispatch.
    """
    if isinstance(kern_or_sched, Schedule):
        sched = kern_or_sched if schedule is None else schedule(kern_or_sched)
    else:
        base = Schedule(kern_or_sched, target="c")
        sched = base if schedule is None else schedule(base)
    return compile_native_c_schedule(
        sched,
        native=native,
        openmp=openmp,
        contract=contract,
        explicit_cc=explicit_cc,
        backend=backend,
    )


def _cached_kernel(
    cache_key: tuple[Any, ...], factory: Callable[[], NativeCKernel]
) -> NativeCKernel:
    """Thread-safe lookup/insert in ``_SCHEDULE_KERNEL_CACHE``."""
    with _CACHE_LOCK:
        existing = _SCHEDULE_KERNEL_CACHE.get(cache_key)
    if existing is not None:
        return existing
    compiled = factory()
    with _CACHE_LOCK:
        _SCHEDULE_KERNEL_CACHE[cache_key] = compiled
    return compiled


def cached_native_c_kernel(
    cache_key: tuple[Any, ...],
    schedule_builder: Any,
    *,
    native: bool = True,
    openmp: bool = True,
    contract: bool | None = None,
    backend: NativeCBackendKind = "loopy",
) -> NativeCKernel:
    """Look up or compile a :class:`NativeCKernel` keyed by *cache_key*."""
    return _cached_kernel(
        cache_key,
        lambda: compile_native_c_schedule(
            schedule_builder(),
            native=native,
            openmp=openmp,
            contract=contract,
            backend=backend,
        ),
    )


# {{{ Layer-0 checked Native-C schedules, multi-stage kernels & host primitives


def _prepare_out(
    out: np.ndarray | None,
    expected_shape: tuple[int, ...],
    dtype: Any,
    *,
    accumulate: bool = False,
    check_dtype: bool = True,
) -> np.ndarray:
    """Validate an explicit C-contiguous *out* buffer or allocate a new one."""
    dt = np.dtype(dtype)
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out array")
        return np.empty(expected_shape, dtype=dt)
    if out.shape != expected_shape:
        raise ValueError(f"out shape {out.shape} != expected {expected_shape}")
    if not out.flags.c_contiguous or (check_dtype and out.dtype != dt):
        msg = (
            f"out must be C-contiguous {dt}, got dtype={out.dtype}"
            if check_dtype
            else "out must be C-contiguous"
        )
        raise ValueError(msg)
    return out


# Whole-stage separable 2D & 3D tensor contraction multi-stage @kernels
_b_tc, _n0_tc, _n1_tc, _n2_tc, _m0_tc, _m1_tc, _m2_tc = dims(
    "b_tc n0_tc n1_tc n2_tc m0_tc m1_tc m2_tc"
)
_T_tc = DType("T_tc")


@kernel
def _tc2_ax0(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 0 of a 2D batched tensor."""
    for bi in out.dom:
        for o in out.dom[0]:
            for j in out.dom[0, 0]:
                out[bi, o, j] = reduce_sum(mat[o, p] * x[bi, p, j] for p in x.dom[0])


@kernel
def _tc2_ax1(
    x: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 1 of a 2D batched tensor."""
    for bi in out.dom:
        for i in out.dom[0]:
            for o in out.dom[0, 0]:
                out[bi, i, o] = reduce_sum(
                    mat[o, p] * x[bi, i, p] for p in x.dom[0, 0]
                )


@kernel
def tensor_contract_2d_stage_kernel(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat0: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat1: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Two-stage compiled 2D separable tensor contraction with arena buffer."""
    t1: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], _T_tc]  # pyright: ignore[reportInvalidTypeForm]
    _tc2_ax0(x, mat0, t1)  # noqa: F821  # pyright: ignore[reportUnboundVariable]
    _tc2_ax1(t1, mat1, out)  # noqa: F821  # pyright: ignore[reportUnboundVariable]


@kernel
def _tc3_ax0(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 0 of a 3D batched tensor."""
    for bi in out.dom:
        for o in out.dom[0]:
            for j in out.dom[0, 0]:
                for k in out.dom[0, 0, 0]:
                    out[bi, o, j, k] = reduce_sum(
                        mat[o, p] * x[bi, p, j, k] for p in x.dom[0]
                    )


@kernel
def _tc3_ax1(
    x: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 1 of a 3D batched tensor."""
    for bi in out.dom:
        for i in out.dom[0]:
            for o in out.dom[0, 0]:
                for k in out.dom[0, 0, 0]:
                    out[bi, i, o, k] = reduce_sum(
                        mat[o, p] * x[bi, i, p, k] for p in x.dom[0, 0]
                    )


@kernel
def _tc3_ax2(
    x: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_m2_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_m2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Contract axis 2 of a 3D batched tensor."""
    for bi in out.dom:
        for i in out.dom[0]:
            for j in out.dom[0, 0]:
                for o in out.dom[0, 0, 0]:
                    out[bi, i, j, o] = reduce_sum(
                        mat[o, p] * x[bi, i, j, p] for p in x.dom[0, 0, 0]
                    )


@kernel
def tensor_contract_3d_stage_kernel(
    x: Arr[Fin[_b_tc], Fin[_n0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat0: Arr[Fin[_m0_tc], Fin[_n0_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat1: Arr[Fin[_m1_tc], Fin[_n1_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    mat2: Arr[Fin[_m2_tc], Fin[_n2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_m2_tc], _T_tc],  # pyright: ignore[reportInvalidTypeForm]
):
    """Three-stage compiled 3D separable tensor contraction with arena buffers."""
    t1: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_n1_tc], Fin[_n2_tc], _T_tc]  # pyright: ignore[reportInvalidTypeForm]
    t2: Arr[Fin[_b_tc], Fin[_m0_tc], Fin[_m1_tc], Fin[_n2_tc], _T_tc]  # pyright: ignore[reportInvalidTypeForm]
    _tc3_ax0(x, mat0, t1)  # noqa: F821  # pyright: ignore[reportUnboundVariable]
    _tc3_ax1(t1, mat1, t2)  # noqa: F821  # pyright: ignore[reportUnboundVariable]
    _tc3_ax2(t2, mat2, out)  # noqa: F821  # pyright: ignore[reportUnboundVariable]


def _parallelize_batch_loops(sched: Schedule, names: tuple[str, ...]) -> Schedule:
    """Apply OpenMP parallelism to every stage outer loop matching *names*."""
    for lname in sched.loop_names():
        if lname in names or any(lname.startswith(f"{n}_") for n in names):
            sched = sched.parallel(sched.loop(lname))
    return sched.with_host_isa()


def _tensor_contract_2d_stage_schedule(
    kern: Any, backend: NativeCBackendKind
) -> Schedule:
    """Build a Native-C schedule for :func:`tensor_contract_2d_stage_kernel`."""
    sched = Schedule(kern, target="c")
    if backend == "loopy":
        sched = sched.expand_reduction(kern.t1)
        sched = sched.fuse(sched.loop("bi"), sched.loop("bi_0"))
        return (
            sched.parallel(sched.loop("bi")).simd(sched.loop("j")).with_host_isa()
        )
    return _parallelize_batch_loops(sched, ("bi",))


def _tensor_contract_3d_stage_schedule(
    kern: Any, backend: NativeCBackendKind
) -> Schedule:
    """Build a Native-C schedule for :func:`tensor_contract_3d_stage_kernel`."""
    sched = Schedule(kern, target="c")
    if backend == "loopy":
        sched = sched.expand_reduction(kern.t1).expand_reduction(kern.t2)
        sched = sched.fuse(sched.loop("bi"), sched.loop("bi_0"), sched.loop("bi_1"))
        return (
            sched.parallel(sched.loop("bi"))
            .simd(sched.loop("k"))
            .simd(sched.loop("k_0"))
            .with_host_isa()
        )
    return _parallelize_batch_loops(sched, ("bi",))


def _tensor_contract_2d_stage_native_c_kernel(
    dt_str: str, backend: NativeCBackendKind = "loopy"
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        kern = tensor_contract_2d_stage_kernel.specialize(T_tc=np.dtype(dt_str))
        return compile_native_c_stage(
            _tensor_contract_2d_stage_schedule(kern, backend),
            backend=backend,
        )

    return _cached_kernel(("_tc2_stage", dt_str, backend), _build)


def _tensor_contract_3d_stage_native_c_kernel(
    dt_str: str, backend: NativeCBackendKind = "loopy"
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        kern = tensor_contract_3d_stage_kernel.specialize(T_tc=np.dtype(dt_str))
        return compile_native_c_stage(
            _tensor_contract_3d_stage_schedule(kern, backend),
            backend=backend,
        )

    return _cached_kernel(("_tc3_stage", dt_str, backend), _build)


def contract_axis_native_c_schedule(
    x_dtype: np.dtype[Any],
    mat_dtype: np.dtype[Any],
    out_dtype: np.dtype[Any],
    *,
    take_real: bool = False,
    accumulate: bool = False,
    simd_inner: bool = True,
) -> Schedule:
    """Build a checked Native-C schedule for :func:`contract_axis_kernel`."""
    x_dt = np.dtype(x_dtype)
    mat_dt = np.dtype(mat_dtype)
    out_dt = np.dtype(out_dtype)
    k = contract_axis_kernel.specialize(
        T_x=x_dt,
        T_mat=mat_dt,
        T_out=out_dt,
        take_real=bool(take_real),
        accumulate=bool(accumulate),
    )
    use_simd = (
        bool(simd_inner)
        and not take_real
        and not _is_complex_dtype(x_dt)
        and not _is_complex_dtype(mat_dt)
        and not _is_complex_dtype(out_dt)
    )
    sched = Schedule(k, target="c")
    if not take_real:
        sched = sched.expand_reduction(k.out)
    sched = sched.parallel(k.out.b)
    if use_simd:
        sched = sched.simd(k.out.r)
    return sched.with_host_isa()


@lru_cache(maxsize=128)
def _contract_axis_native_c_kernel(
    x_dt_str: str,
    mat_dt_str: str,
    out_dt_str: str,
    take_real: bool,
    accumulate: bool,
    simd_inner: bool,
) -> NativeCKernel:
    x_dt, mat_dt, out_dt = (
        np.dtype(x_dt_str),
        np.dtype(mat_dt_str),
        np.dtype(out_dt_str),
    )
    k = contract_axis_kernel.specialize(
        T_x=x_dt,
        T_mat=mat_dt,
        T_out=out_dt,
        take_real=bool(take_real),
        accumulate=bool(accumulate),
    )
    use_simd = (
        bool(simd_inner)
        and not take_real
        and not _is_complex_dtype(x_dt)
        and not _is_complex_dtype(mat_dt)
        and not _is_complex_dtype(out_dt)
    )

    def _sched(s: Schedule) -> Schedule:
        if not take_real:
            s = s.expand_reduction(k.out)
        s = s.parallel(k.out.b)
        if use_simd:
            s = s.simd(k.out.r)
        return s.with_host_isa()

    return compile_native_c_kernel(k, _sched)


def contract_axis_native_c(
    x: np.ndarray,
    mat: np.ndarray,
    *,
    out: np.ndarray | None = None,
    out_dtype: np.dtype[Any] | type | None = None,
    take_real: bool = False,
    accumulate: bool = False,
) -> np.ndarray:
    """Run 1D contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    x_arr = np.ascontiguousarray(x)
    m_arr = np.ascontiguousarray(mat)
    if x_arr.ndim != 3:
        raise ValueError(
            f"x must be 3D (outer, n_in, inner), got shape {x_arr.shape}"
        )
    if m_arr.ndim != 2:
        raise ValueError(f"mat must be 2D (n_out, n_in), got shape {m_arr.shape}")
    outer_n, n_in_val, inner_n = x_arr.shape
    n_out_val, mat_in = m_arr.shape
    if mat_in != n_in_val:
        raise ValueError(
            f"contraction dimension mismatch: x has n_in={n_in_val}, "
            f"mat has {mat_in}"
        )
    if out is not None:
        eff_out_dt = np.dtype(out.dtype)
    elif out_dtype is not None:
        eff_out_dt = np.dtype(out_dtype)
    else:
        promoted = np.result_type(x_arr.dtype, m_arr.dtype)
        eff_out_dt = (
            np.real(np.empty(0, dtype=promoted)).dtype if take_real else promoted
        )
    out_arr = _prepare_out(
        out,
        (outer_n, n_out_val, inner_n),
        eff_out_dt,
        accumulate=accumulate,
        check_dtype=False,
    )
    if out_arr.size == 0:
        return out_arr
    eff_take_real = bool(
        take_real
        or (
            not _is_complex_dtype(eff_out_dt)
            and (_is_complex_dtype(x_arr.dtype) or _is_complex_dtype(m_arr.dtype))
        )
    )
    _contract_axis_native_c_kernel(
        x_arr.dtype.str,
        m_arr.dtype.str,
        eff_out_dt.str,
        eff_take_real,
        bool(accumulate),
        inner_n > 1,
    )(n_in=n_in_val, n_out=n_out_val, inner=inner_n, x=x_arr, mat=m_arr, out=out_arr)
    return out_arr


def tensor_contract_nd_native_c(
    x: np.ndarray,
    mats: Sequence[np.ndarray],
    *,
    out: np.ndarray | None = None,
    out_dtype: np.dtype[Any] | type | None = None,
    accumulate: bool = False,
    empty: Callable[[str, tuple[int, ...], Any], np.ndarray] | None = None,
) -> np.ndarray:
    """Apply separable nD tensor contraction along trailing axes in Native-C.

    For uniform real 2D/3D contractions without accumulation, dispatches the
    fused whole-stage :func:`tensor_contract_2d_stage_kernel` or
    :func:`tensor_contract_3d_stage_kernel` with heap-backed
    :class:`HostScratchPool` temporaries (avoiding C99 stack VLAs) and bounded
    batch chunking when intermediate scratch exceeds
    ``_STAGE_SCRATCH_MAX_BYTES``.
    """
    ndim = len(mats)
    if ndim < 1:
        raise ValueError("mats must contain at least one factor matrix")
    x_arr = np.ascontiguousarray(x)
    if x_arr.ndim < ndim:
        raise ValueError(f"x.ndim ({x_arr.ndim}) < len(mats) ({ndim})")
    lead_shape = x_arr.shape[:-ndim]
    in_axes = x_arr.shape[-ndim:]
    m_arrs = [np.ascontiguousarray(m) for m in mats]
    out_axes = tuple(int(m.shape[0]) for m in m_arrs)
    for ax, (m, ni) in enumerate(zip(m_arrs, in_axes, strict=True)):
        if m.ndim != 2 or int(m.shape[1]) != int(ni):
            raise ValueError(
                f"factor matrix {ax} shape {m.shape} "
                f"incompatible with input axis {ni}"
            )

    work_dt = np.result_type(x_arr.dtype, *(m.dtype for m in m_arrs))
    eff_out_dt = (
        np.dtype(out.dtype)
        if out is not None
        else (np.dtype(out_dtype) if out_dtype is not None else work_dt)
    )
    expected_shape = (*lead_shape, *out_axes)
    if out is not None:
        _prepare_out(out, expected_shape, eff_out_dt, check_dtype=False)

    lead_size = int(np.prod(lead_shape)) if lead_shape else 1
    if lead_size == 0 or any(o == 0 for o in out_axes):
        return out if out is not None else np.empty(expected_shape, dtype=eff_out_dt)

    order_str = _choose_multistage_contract_order(in_axes, out_axes)
    uniform_real = (
        not accumulate
        and ndim in (2, 3)
        and order_str == "fwd"
        and not _is_complex_dtype(eff_out_dt)
        and x_arr.dtype == eff_out_dt
        and all(m.dtype == eff_out_dt for m in m_arrs)
    )
    if uniform_real:
        out_arr = (
            out
            if out is not None
            else (
                np.empty(expected_shape, dtype=eff_out_dt)
                if empty is None
                else empty(f"axis {ndim - 1}", expected_shape, eff_out_dt)
            )
        )
        x_in = x_arr.reshape(lead_size, *in_axes)
        y_out = out_arr.reshape(lead_size, *out_axes)
        pool = _stage_scratch_pool()
        if ndim == 2:
            kern = _tensor_contract_2d_stage_native_c_kernel(eff_out_dt.str)
            box_elems = int(out_axes[0]) * int(in_axes[1])
            box_bytes = max(1, box_elems * eff_out_dt.itemsize)
            chunk_b = max(
                1, min(lead_size, _STAGE_SCRATCH_MAX_BYTES // box_bytes)
            )
            for start in range(0, lead_size, chunk_b):
                stop = min(lead_size, start + chunk_b)
                cb = stop - start
                t1 = pool.get(
                    "tc2_t1", (cb, out_axes[0], in_axes[1]), eff_out_dt
                )
                whole = start == 0 and stop == lead_size
                kern(
                    x=x_in if whole else x_in[start:stop],
                    mat0=m_arrs[0],
                    mat1=m_arrs[1],
                    out=y_out if whole else y_out[start:stop],
                    t1=t1,
                )
        else:
            kern = _tensor_contract_3d_stage_native_c_kernel(eff_out_dt.str)
            box_elems = (
                int(out_axes[0]) * int(in_axes[1]) * int(in_axes[2])
                + int(out_axes[0]) * int(out_axes[1]) * int(in_axes[2])
            )
            box_bytes = max(1, box_elems * eff_out_dt.itemsize)
            chunk_b = max(
                1, min(lead_size, _STAGE_SCRATCH_MAX_BYTES // box_bytes)
            )
            for start in range(0, lead_size, chunk_b):
                stop = min(lead_size, start + chunk_b)
                cb = stop - start
                t1 = pool.get(
                    "tc3_t1",
                    (cb, out_axes[0], in_axes[1], in_axes[2]),
                    eff_out_dt,
                )
                t2 = pool.get(
                    "tc3_t2",
                    (cb, out_axes[0], out_axes[1], in_axes[2]),
                    eff_out_dt,
                )
                whole = start == 0 and stop == lead_size
                kern(
                    x=x_in if whole else x_in[start:stop],
                    mat0=m_arrs[0],
                    mat1=m_arrs[1],
                    mat2=m_arrs[2],
                    out=y_out if whole else y_out[start:stop],
                    t1=t1,
                    t2=t2,
                )
        return out_arr

    axis_order = (
        tuple(reversed(range(ndim))) if order_str == "rev" else tuple(range(ndim))
    )
    cur = x_arr
    cur_axes = list(in_axes)
    for step_idx, ax in enumerate(axis_order):
        is_last = step_idx == ndim - 1
        outer_n = lead_size * int(np.prod(cur_axes[:ax])) if ax > 0 else lead_size
        inner_n = int(np.prod(cur_axes[ax + 1 :])) if ax + 1 < ndim else 1
        m_ax, n_in_ax, n_out_ax = m_arrs[ax], cur_axes[ax], out_axes[ax]
        cur_3d = cur.reshape(outer_n, n_in_ax, inner_n)
        if is_last and out is not None:
            contract_axis_native_c(
                cur_3d,
                m_ax,
                out=out.reshape(outer_n, n_out_ax, inner_n),
                take_real=(
                    not _is_complex_dtype(eff_out_dt)
                    and (
                        _is_complex_dtype(cur.dtype) or _is_complex_dtype(m_ax.dtype)
                    )
                ),
                accumulate=accumulate,
            )
            return out
        step_dt = eff_out_dt if is_last else np.result_type(cur.dtype, m_ax.dtype)
        nxt_3d = contract_axis_native_c(
            cur_3d,
            m_ax,
            out=(
                None
                if empty is None
                else empty(f"axis {ax}", (outer_n, n_out_ax, inner_n), step_dt)
            ),
            out_dtype=step_dt,
            take_real=(
                is_last
                and not _is_complex_dtype(step_dt)
                and (_is_complex_dtype(cur.dtype) or _is_complex_dtype(m_ax.dtype))
            ),
            accumulate=False,
        )
        cur_axes[ax] = n_out_ax
        cur = nxt_3d.reshape(*lead_shape, *cur_axes)
    return cur


def _gather_boxes_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        dt = np.dtype(val_dt_str)
        k = gather_boxes_kernel.specialize(T_any=dt)
        use_simd = not _is_complex_dtype(dt)
        return compile_native_c_kernel(
            k,
            lambda s: (
                s.parallel(k.out.i).simd(k.out.s)
                if use_simd
                else s.parallel(k.out.i)
            ).with_host_isa(),
        )

    return _cached_kernel(("_gather_boxes", val_dt_str), _build)


def gather_boxes_native_c(
    src: np.ndarray, indices: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Gather indexed boxes ``out[i, ...] = src[indices[i], ...]`` in Native-C."""
    src_arr = np.ascontiguousarray(src)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    n_src, tail_shape = int(src_arr.shape[0]), src_arr.shape[1:]
    n_sel = int(idx_arr.shape[0])
    stride = int(np.prod(tail_shape)) if tail_shape else 1
    out_arr = _prepare_out(
        out, (n_sel, *tail_shape), src_arr.dtype, check_dtype=False
    )
    if n_sel > 0 and stride > 0:
        _gather_boxes_native_c_kernel(src_arr.dtype.str)(
            stride=stride,
            src=src_arr.reshape(n_src, stride),
            indices=idx_arr,
            out=out_arr.reshape(n_sel, stride),
        )
    return out_arr


def _scatter_boxes_native_c_kernel(
    val_dt_str: str, accumulate: bool
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        dt = np.dtype(val_dt_str)
        k = scatter_boxes_kernel.specialize(T_any=dt, accumulate=bool(accumulate))
        use_simd = not _is_complex_dtype(dt)
        return compile_native_c_kernel(
            k,
            lambda s: (
                s.parallel(k.i).simd(k.s) if use_simd else s.parallel(k.i)
            ).with_host_isa(),
        )

    return _cached_kernel(("_scatter_boxes", val_dt_str, bool(accumulate)), _build)


def scatter_boxes_native_c(
    src: np.ndarray,
    indices: np.ndarray,
    dst: np.ndarray,
    *,
    accumulate: bool = False,
) -> np.ndarray:
    """Scatter (or add) indexed boxes ``dst[indices[i], ...] (+)= src[i, ...]``."""
    src_arr = np.ascontiguousarray(src, dtype=dst.dtype)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    if not dst.flags.c_contiguous:
        raise ValueError("dst must be C-contiguous")
    n_sel, n_dst = int(idx_arr.shape[0]), int(dst.shape[0])
    stride = int(np.prod(dst.shape[1:])) if dst.ndim > 1 else 1
    if n_sel > 0 and stride > 0:
        _scatter_boxes_native_c_kernel(dst.dtype.str, bool(accumulate))(
            stride=stride,
            src=src_arr.reshape(n_sel, stride),
            indices=idx_arr,
            out=dst.reshape(n_dst, stride),
        )
    return dst


def _gather_leaf_particles_native_c_kernel(
    val_dt_str: str, weighted: bool, w_dt_str: str, out_dt_str: str
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = (
            gather_leaf_particles_weighted_kernel.specialize(
                T_x=np.dtype(val_dt_str),
                T_w=np.dtype(w_dt_str),
                T_out=np.dtype(out_dt_str),
            )
            if weighted
            else gather_leaf_particles_kernel.specialize(
                T_x=np.dtype(val_dt_str), T_out=np.dtype(out_dt_str)
            )
        )
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.leaf).with_host_isa()
        )

    return _cached_kernel(
        ("_gather_leaf_particles", val_dt_str, bool(weighted), w_dt_str, out_dt_str),
        _build,
    )


def gather_leaf_particles_native_c(
    src: np.ndarray,
    gather_idx: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Gather (and optionally weight) tree-ordered leaf particles."""
    src_arr = np.ascontiguousarray(src)
    gidx = np.ascontiguousarray(gather_idx)
    w_arr = np.ascontiguousarray(weights) if weights is not None else None
    n_ch, n_leaves, n_q = (
        int(src_arr.shape[0]),
        int(gidx.shape[0]),
        int(gidx.shape[1]),
    )
    default_dt = (
        np.result_type(src_arr.dtype, w_arr.dtype)
        if w_arr is not None
        else src_arr.dtype
    )
    out_arr = _prepare_out(out, (n_leaves, n_ch, n_q), default_dt, check_dtype=False)
    if out_arr.size == 0:
        return out_arr
    n_pts_val = int(src_arr.shape[1])
    if w_arr is not None:
        _gather_leaf_particles_native_c_kernel(
            src_arr.dtype.str, True, w_arr.dtype.str, out_arr.dtype.str
        )(
            n_ch=n_ch,
            n_pts=n_pts_val,
            n_q=n_q,
            values=src_arr,
            weights=w_arr,
            gather_idx=gidx,
            out=out_arr,
        )
    else:
        _gather_leaf_particles_native_c_kernel(
            src_arr.dtype.str, False, "", out_arr.dtype.str
        )(
            n_ch=n_ch,
            n_pts=n_pts_val,
            n_q=n_q,
            values=src_arr,
            gather_idx=gidx,
            out=out_arr,
        )
    return out_arr


def _scatter_add_leaf_particles_native_c_kernel(
    val_dt_str: str, accumulate: bool
) -> NativeCKernel:
    def _build() -> NativeCKernel:
        dt = np.dtype(val_dt_str)
        k = scatter_add_leaf_particles_kernel.specialize(
            T_x=dt, T_out=dt, accumulate=bool(accumulate)
        )
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.leaf).with_host_isa()
        )

    return _cached_kernel(
        ("_scatter_add_leaf_particles", val_dt_str, bool(accumulate)), _build
    )


def scatter_add_leaf_particles_native_c(
    leaf_vals: np.ndarray,
    gather_idx: np.ndarray,
    out: np.ndarray,
    *,
    accumulate: bool = True,
) -> np.ndarray:
    """Scatter (or add) leaf values ``(n_leaves, n_ch, n_q)`` to tree-order *out*."""
    lv_arr = np.ascontiguousarray(leaf_vals, dtype=out.dtype)
    gidx = np.ascontiguousarray(gather_idx)
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if lv_arr.size > 0:
        _scatter_add_leaf_particles_native_c_kernel(out.dtype.str, bool(accumulate))(
            n_ch=int(lv_arr.shape[1]),
            n_pts=int(out.shape[1]),
            n_q=int(lv_arr.shape[2]),
            box_values=lv_arr,
            gather_idx=gidx,
            out=out,
        )
    return out


def _per_box_quantize_fp16_native_c_kernel() -> NativeCKernel:
    k = per_box_quantize_fp16_kernel
    return _cached_kernel(
        ("_per_box_quantize_fp16",),
        lambda: compile_native_c_kernel(
            k, lambda s: s.parallel(k.out_bits.b).with_host_isa()
        ),
    )


def _per_box_unpack_fp16_native_c_kernel(accumulate: bool) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = per_box_unpack_fp16_kernel.specialize(accumulate=bool(accumulate))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.y.b).with_host_isa()
        )

    return _cached_kernel(("_per_box_unpack_fp16", bool(accumulate)), _build)


def _gather_unpack_fp16_boxes_native_c_kernel(accumulate: bool) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = gather_unpack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.y.i).with_host_isa()
        )

    return _cached_kernel(("_gather_unpack_fp16_boxes", bool(accumulate)), _build)


def _row_max_abs(x: np.ndarray, out: np.ndarray) -> None:
    np.max(np.abs(x), axis=1, out=out)


def per_box_rescale_native_c(
    x: np.ndarray, *, temporary: bool = False, calls: DirectCalls = DIRECT_CALLS
) -> tuple[np.ndarray, np.ndarray]:
    """Encode 2D ``(nb, n_q)`` floats into per-box binary16 ``uint16`` + scales."""
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    if not _same_arguments(x, x_f32):
        calls.do_not_keep()
    if x_f32.ndim != 2:
        raise ValueError(f"x must be 2D (nb, n_q), got shape {x_f32.shape}")
    nb_val, nq_val = x_f32.shape
    if temporary:
        scales = temporary_for("scales", x_f32, (nb_val,), np.float32)
        bits = temporary_for("bits", x_f32, (nb_val, nq_val), np.uint16)
    else:
        scales = np.empty((nb_val,), dtype=np.float32)
        bits = np.empty((nb_val, nq_val), dtype=np.uint16)
    if nq_val > 0:
        calls.do(_row_max_abs, x_f32, scales)
    else:
        calls.zero(scales)
    if bits.size > 0:
        calls.on(_per_box_quantize_fp16_native_c_kernel())(
            n_q=nq_val, x=x_f32, scales=scales, out_bits=bits
        )
    return bits, scales


def per_box_unscale_native_c(
    bits: np.ndarray,
    scales: np.ndarray,
    *,
    out: np.ndarray | None = None,
    accumulate: bool = False,
) -> np.ndarray:
    """Decode per-box binary16 ``uint16`` bits + scales into ``float32``."""
    b_arr = np.ascontiguousarray(bits, dtype=np.uint16)
    s_arr = np.ascontiguousarray(scales, dtype=np.float32)
    out_arr = _prepare_out(out, b_arr.shape, np.float32, accumulate=accumulate)
    if out_arr.size > 0:
        _per_box_unpack_fp16_native_c_kernel(bool(accumulate))(
            n_q=int(b_arr.shape[1]), in_bits=b_arr, scales=s_arr, y=out_arr
        )
    return out_arr


def gather_unpack_fp16_boxes_native_c(
    in_bits: np.ndarray,
    scales: np.ndarray,
    indices: np.ndarray,
    *,
    out: np.ndarray | None = None,
    accumulate: bool = False,
) -> np.ndarray:
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``."""
    b_arr = np.ascontiguousarray(in_bits, dtype=np.uint16)
    s_arr = np.ascontiguousarray(scales, dtype=np.float32)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    n_sel, n_ch, n_q = (
        int(idx_arr.shape[0]),
        int(b_arr.shape[1]),
        int(b_arr.shape[2]),
    )
    out_arr = _prepare_out(
        out, (n_sel, n_ch, n_q), np.float32, accumulate=accumulate
    )
    if out_arr.size > 0:
        _gather_unpack_fp16_boxes_native_c_kernel(bool(accumulate))(
            n_ch=n_ch,
            n_q=n_q,
            in_bits=b_arr,
            scales=s_arr,
            indices=idx_arr,
            y=out_arr,
        )
    return out_arr


def _copy_2d_contiguous_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = copy_2d_contiguous_kernel.specialize(T_any=np.dtype(val_dt_str))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.i).with_host_isa()
        )

    return _cached_kernel(("_copy_2d_contiguous", val_dt_str), _build)


def copy_2d_contiguous_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Copy a 2D array into a C-contiguous output buffer using Native-C."""
    src_arr = np.ascontiguousarray(src)
    out_arr = _prepare_out(out, src_arr.shape, src_arr.dtype)
    if out_arr.size > 0:
        _copy_2d_contiguous_native_c_kernel(src_arr.dtype.str)(
            ncols=int(src_arr.shape[1]), src=src_arr, out=out_arr
        )
    return out_arr


def _transpose_2d_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = transpose_2d_kernel.specialize(T_mat=np.dtype(val_dt_str))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.dst.j).with_host_isa()
        )

    return _cached_kernel(("_transpose_2d", val_dt_str), _build)


def transpose_2d_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Transpose a 2D factor matrix ``dst[j, i] = src[i, j]`` using Native-C."""
    src_arr = np.ascontiguousarray(src)
    nrows_val, ncols_val = src_arr.shape
    out_arr = _prepare_out(out, (ncols_val, nrows_val), src_arr.dtype)
    if out_arr.size > 0:
        _transpose_2d_native_c_kernel(src_arr.dtype.str)(src=src_arr, dst=out_arr)
    return out_arr


_n_zero, _n_ch_g, _n_src_g, _n_out_g = dims("n_zero n_ch_g n_src_g n_out_g")
_T_gather = DType("T_gather")


@kernel
def zero_u64_kernel(
    out: Arr[Fin[_n_zero], np.uint64],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
):
    """Zero a 1D ``uint64`` buffer in parallel."""
    for i in out.dom:
        out[i] = 0


@kernel
def gather_channels_1d_kernel(
    src: Arr[Fin[_n_ch_g], Fin[_n_src_g], _T_gather],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
    indices: Arr[Fin[_n_out_g], Fin[_n_src_g]],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
    out: Arr[Fin[_n_ch_g], Fin[_n_out_g], _T_gather],  # pyright: ignore[reportInvalidTypeForm, reportInvalidTypeArguments]
):
    """Gather channel-major 1D entries ``out[c, i] = src[c, indices[i]]``."""
    for c in out.dom:
        for i in out.dom[c]:
            out[c, i] = src[c, indices[i]]


def _zero_u64_native_c_kernel() -> NativeCKernel:
    k = zero_u64_kernel
    return _cached_kernel(
        ("_zero_u64",),
        lambda: compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.i).with_host_isa()
        ),
    )


#: Arrays from this size on are cleared by all threads.
_PARALLEL_ZERO_BYTES: int = 65536


def _whole_u64(arr: np.ndarray) -> bool:
    """Whether *arr* is one block of 8-byte words."""
    return arr.flags.c_contiguous and arr.nbytes % 8 == 0


def zero_array_native_c(arr: np.ndarray) -> np.ndarray:
    """Zero any C-contiguous host ndarray in parallel using OpenMP + SIMD."""
    if arr.size == 0:
        return arr
    if arr.nbytes < _PARALLEL_ZERO_BYTES or not arr.flags.c_contiguous:
        arr.fill(0)
        return arr
    byte_view = arr.view(np.uint8).ravel()
    n_u64 = byte_view.size // 8
    if n_u64 > 0:
        _zero_u64_native_c_kernel()(out=byte_view[: n_u64 * 8].view(np.uint64))
    rem = byte_view.size - n_u64 * 8
    if rem > 0:
        byte_view[n_u64 * 8 :] = 0
    return arr


def _gather_channels_1d_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    def _build() -> NativeCKernel:
        k = gather_channels_1d_kernel.specialize(T_gather=np.dtype(val_dt_str))
        return compile_native_c_kernel(
            k, lambda s: s.parallel(k.out.i).with_host_isa()
        )

    return _cached_kernel(("_gather_channels_1d", val_dt_str), _build)


def gather_channels_1d_native_c(
    src: np.ndarray, indices: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Parallel gather ``out[c, i] = src[c, indices[i]]`` on host arrays."""
    src_arr = np.ascontiguousarray(src)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    out_arr = _prepare_out(
        out, (int(src_arr.shape[0]), int(idx_arr.shape[0])), src_arr.dtype
    )
    if out_arr.size > 0:
        _gather_channels_1d_native_c_kernel(src_arr.dtype.str)(
            src=src_arr, indices=idx_arr, out=out_arr
        )
    return out_arr


# }}}


__all__ = [
    "DIRECT_CALLS",
    "VALID_CPU_BACKENDS",
    "BoundCalls",
    "CPUBackend",
    "CompilerCapabilities",
    "DirectCalls",
    "HostScratchPool",
    "NativeCBackendKind",
    "NativeCKernel",
    "NativeCUnavailableError",
    "SolverCalls",
    "cached_native_c_kernel",
    "clear_native_c_cache",
    "compile_native_c_kernel",
    "compile_native_c_schedule",
    "compile_native_c_stage",
    "contract_axis_native_c",
    "contract_axis_native_c_schedule",
    "copy_2d_contiguous_native_c",
    "find_c_compiler",
    "gather_boxes_native_c",
    "gather_channels_1d_kernel",
    "gather_channels_1d_native_c",
    "gather_leaf_particles_native_c",
    "gather_unpack_fp16_boxes_native_c",
    "keep_pool",
    "native_c_available",
    "native_c_cache_dir",
    "normalize_cpu_backend",
    "packed",
    "per_box_rescale_native_c",
    "per_box_unscale_native_c",
    "probe_c_compiler",
    "scatter_add_leaf_particles_native_c",
    "scatter_boxes_native_c",
    "temporary_for",
    "tensor_contract_2d_stage_kernel",
    "tensor_contract_3d_stage_kernel",
    "tensor_contract_nd_native_c",
    "transpose_2d_native_c",
    "zero_array_native_c",
    "zero_u64_kernel",
]
