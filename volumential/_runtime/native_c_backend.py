# SPDX-License-Identifier: MIT
"""Loopty Native-C AVX-512 CPU execution backend (``backend="loopty-c"``).

Compiles verified, zero-refuted :mod:`loopty` ``Schedule(..., target="c")``
kernels directly into cached native shared libraries via ``cc -O3
-march=native -fopenmp`` and invokes them over host NumPy buffers with
zero-copy pointer passing (:mod:`ctypes`) — eliminating PyOpenCL / PoCL CPU
dispatch overhead, ``cl_mem`` copies, and work-group wrapper penalties.

This module sits strictly at Layer 0 (:mod:`volumential._runtime`) and
contains zero FMM, DMK, or near-field table logic. Higher layers
(:mod:`volumential.dmk`, :mod:`volumential.fmm.pde_conforming`) build checked
Loopty ``Schedule(..., target="c")`` objects over their own ``@kernel``
definitions and compile/execute them through :func:`compile_native_c_schedule`.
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
from weakref import WeakKeyDictionary, WeakSet, ref

import numpy as np
from loopty import Arr, DType, Fin, Rows, Schedule, dims, kernel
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

_CC_ENV_VARS: tuple[str, ...] = ("VOLUMENTIAL_CC", "LOOPTY_CC", "CC")

_CACHE_LOCK = threading.Lock()
_ENV_LOCK = threading.Lock()
_COMPILED_BY_KEY: dict[tuple[Any, ...], NativeCKernel] = {}
_SCHEDULE_OBJECT_CACHE: WeakKeyDictionary[
    Schedule, dict[tuple[Any, ...], NativeCKernel]
] = WeakKeyDictionary()
_SCHEDULE_KERNEL_CACHE: dict[tuple[Any, ...], NativeCKernel] = {}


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
    """Normalize ``backend`` and ``use_native_c`` to ``'opencl'`` or ``'loopty-c'``.

    Parameters
    ----------
    backend:
        Explicit backend name (``'opencl'``, ``'loopty-c'``, or ``None``).
    use_native_c:
        Convenience boolean selecting ``'loopty-c'`` when *backend* is ``None``.

    Returns
    -------
    CPUBackend
        Canonical backend selector (``'opencl'`` or ``'loopty-c'``).
    """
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
    """Return the persistent Native-C disk cache root directory.

    When ``VOLUMENTIAL_NATIVE_C_CACHE_DIR`` is set, returns that override
    root directly (matching ``LOOPTY_CACHE_DIR`` during delegated builds,
    under which Loopty stores compiled libraries in ``native_libs/`` and
    startup caches in ``checked_kernels/``). Otherwise returns Loopty's
    active disk-cache root (or a per-user temporary directory if Loopty's
    disk cache is disabled).
    """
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
        _SCHEDULE_OBJECT_CACHE.clear()
        _SCHEDULE_KERNEL_CACHE.clear()
    with _with_volumential_cache_dir():
        _loopty_nc.clear_native_c_cache(remove_disk=remove_disk)
    _contract_axis_native_c_kernel.cache_clear()
    _gather_boxes_native_c_kernel.cache_clear()
    _scatter_boxes_native_c_kernel.cache_clear()
    _gather_leaf_particles_native_c_kernel.cache_clear()
    _scatter_add_leaf_particles_native_c_kernel.cache_clear()
    _per_box_quantize_fp16_native_c_kernel.cache_clear()
    _per_box_unpack_fp16_native_c_kernel.cache_clear()
    _gather_unpack_fp16_boxes_native_c_kernel.cache_clear()
    _copy_2d_contiguous_native_c_kernel.cache_clear()
    _transpose_2d_native_c_kernel.cache_clear()
    _zero_u64_native_c_kernel.cache_clear()
    _gather_channels_1d_native_c_kernel.cache_clear()
    if remove_disk:
        cdir = native_c_cache_dir()
        for so_file in cdir.glob("*.so"):
            with contextlib.suppress(OSError):
                so_file.unlink()


class NativeCKernel:
    """Zero-copy compiled Loopty ``target='c'`` kernel delegating to Loopty.

    Wraps :class:`loopty.backends.native_c.NativeCKernel` with an explicit
    :class:`OverflowError` guard against lossy integer-index narrowing (e.g.,
    ``int64`` arrays with values ``>= 2**31`` passed to ``int32`` parameters).
    """

    __slots__ = ("_inner", "_int_narrow_checks")

    def __init__(self, inner: _loopty_nc.NativeCKernel) -> None:
        self._inner = inner
        checks: list[tuple[int, str, str, np.dtype[Any], int, int]] = []
        for (
            kind,
            cname,
            expected_dt,
            _is_const,
            src_name,
            _ax,
            _ct,
        ) in inner._dispatch:
            if kind in (0, 1) and expected_dt.kind == "i":
                info = np.iinfo(expected_dt)
                checks.append(
                    (
                        kind,
                        cname,
                        src_name,
                        expected_dt,
                        int(info.min),
                        int(info.max),
                    )
                )
        self._int_narrow_checks = tuple(checks)

    @property
    def name(self) -> str:
        """Exported C99 entrypoint function name."""
        return self._inner.name

    @property
    def c_source(self) -> str:
        """Emitted C99 source text."""
        return self._inner.c_source

    @property
    def so_path(self) -> Path:
        """Path to the compiled shared library on disk."""
        return self._inner.so_path

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """Effective C compiler flags used to compile the shared library."""
        return self._inner.compile_flags

    @property
    def c_params(self) -> tuple[Any, ...]:
        """Parsed C99 parameter specifications."""
        return self._inner.c_params

    @property
    def call_count(self) -> int:
        """Number of times this compiled kernel has been invoked."""
        return self._inner.call_count

    @property
    def startup(self) -> str:
        """Loopty startup-cache provenance message."""
        return self._inner.startup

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
            merged = dict(kwargs)
            for pname, val in zip(self._inner._term_param_names, args, strict=False):
                merged.setdefault(pname, val)
            kw: dict[str, Any] = merged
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
                    f"{label} of {self.name} exceeds "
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
        """Invoke the compiled native-C kernel in place on host NumPy buffers.

        In a solve that keeps its calls, the call is bound and kept, see
        :class:`SolverCalls`.
        """
        keeping: SolverCalls | None = getattr(_KEEPING, "calls", None)
        if keeping is None or args:
            self.call_once(*args, **kwargs)
        else:
            keeping._call(self, kwargs)

    def call_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the kernel and keep nothing, for arrays of the caller."""
        record: _Recording | None = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            # A driver called the kernel without its *calls*: this is no step.
            record.do_not_keep()
        if self._int_narrow_checks:
            self._check_int_narrowing(args, kwargs)
        self._inner(*args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)

    def __repr__(self) -> str:
        return repr(self._inner)


class DirectCalls:
    """How a stage driver runs its work: here at once, and nothing is kept.

    A driver takes an object of this class as *calls* and uses :meth:`on` for a
    compiled kernel, :meth:`zero` to clear an array and :meth:`do` for any other
    work. With a recording in its place, the same driver can be made again
    without entering it, see :class:`BoundCalls`.
    """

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


#: The stage drivers use this one unless they are told otherwise.
DIRECT_CALLS = DirectCalls()


class _Recording(DirectCalls):
    """Runs the work of a driver and keeps it as a list of steps."""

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
    """Make *arr* and the arrays it is a view of read-only; return a view.

    The view is for the bound call alone. It stays writable, since Loopty reads
    the address of a writable array faster.
    """
    if not isinstance(arr, np.ndarray) or arr.dtype.kind not in "iub":
        return arr
    view = arr[...]
    owner: Any = arr
    while isinstance(owner, np.ndarray):
        owner.setflags(write=False)
        owner = owner.base
    return view


def _bind_fixed(kern: NativeCKernel, kwargs: dict[str, Any]) -> Callable[[], None]:
    """Bind *kern* and make its index arrays read-only.

    These are the inputs whose values Loopty checks. It does so in this call, and
    not when the bound call is made. The bound call gets views of its inputs, so
    that it does not matter if a later call makes one of them read-only.
    """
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


def _view(arr: Any) -> Any:
    return arr[...] if isinstance(arr, np.ndarray) else arr


#: Scalar arguments by which a kept call can be found again.
_NUMBERS = (bool, int, float, complex, np.number, np.bool_)

_KEEPING = threading.local()


def _layout(val: Any) -> Any:
    """What two calls must have in common in an argument, or None if unknown."""
    if isinstance(val, np.ndarray):
        address = val.__array_interface__["data"][0]
        return (address, val.shape, val.strides, val.dtype)
    if isinstance(val, Rows):
        return (_layout(val.values), _layout(val.offsets))
    return (type(val), val) if isinstance(val, _NUMBERS) else None


def _same_arguments(a: Any, b: Any) -> bool:
    """Whether two arguments are the same arrays and objects, or equal numbers.

    Both arrays exist, so the same address is the same memory.
    """
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return bool(_layout(a) == _layout(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same_arguments, a, b))
    # Bound methods are equal if function and object are the same.
    plain = (bool, int, float, complex, str, np.generic, np.dtype, MethodType)
    return isinstance(a, plain) and bool(a == b)


def _root(arr: Any) -> Any:
    """Return the array that owns the memory of *arr*."""
    while isinstance(arr, np.ndarray) and isinstance(arr.base, np.ndarray):
        arr = arr.base
    return arr


def _snapshot(arg: Any) -> Any:
    """Copy lists, so that a list the caller changes later is not the kept one."""
    if isinstance(arg, (list, tuple)):
        return type(arg)(map(_snapshot, arg))
    return arg


class BoundCalls:
    """The work of one stage driver on fixed arrays, kept in the first run.

    The first :meth:`run` enters the driver with a recording as its keyword
    *calls*. Each kernel call is bound with :meth:`NativeCKernel.bind`, where
    Loopty checks all arguments. A later run with the same arguments makes the
    same steps again and does not enter the driver. Each bound call still
    compares the address and the layout of its arrays.

    Arrays are the same if they are the same memory with the same layout, plans
    and other objects if they are identical, numbers and strings if they are equal.
    Positional and keyword arguments count, and so does the driver, for a bound
    method with its object. Anything else is a new first run.

    Values may change between two runs, except in index arrays. Those are made
    read-only when a call is bound, with the arrays they are views of, so that
    NumPy refuses to change them. A plan must not get other arrays after the first
    run, and a writable view taken before it must not be used to change an index:
    neither is detected.

    A driver must do all its work through *calls*. If it calls a kernel in another
    way, or says :meth:`DirectCalls.do_not_keep`, nothing is kept and each run
    enters it.

    A first run that fails keeps nothing. If a step fails later, the steps are
    dropped and the next run is a first one.
    """

    def __init__(self) -> None:
        self._args: Any = None
        self._steps: list[Callable[[], Any]] = []

    def run(self, driver: Callable[..., None], *args: Any, **kwargs: Any) -> None:
        """Run *driver* on these arguments, from the kept steps if there are any."""
        given = [driver, *args, *kwargs.keys(), *kwargs.values()]
        steps, kept = self._steps, self._args
        # Set again at the end, so that a run that fails leaves nothing.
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
    """What a solver keeps from one solve to the next on the native C path.

    Loopty checks all arguments of a compiled kernel in each call, which for a
    small tree takes longer than the kernel. Between two solves of one solver only
    the values of the arrays change. So the checks are made once, when a call is
    bound, and the bound call is made again. This needs arrays that stay where
    they are. Inside ``with solver_calls.solving():``

    * :meth:`empty`, :meth:`zeros` and :meth:`hold` return named arrays that stay,
    * :meth:`run` makes a stage again from its kept steps (:class:`BoundCalls`),
    * any other call of a :class:`NativeCKernel` in this thread is kept as well if
      it writes only to named arrays or to pools of this object. It is found again by
      its kernel and by the address, the shape, the strides and the type of its
      arrays.

    Outside, all of them do the plain thing: new arrays and direct calls.

    The bound call holds its arrays, so an address that is found again is the same
    memory. Index arrays become read-only as described at :class:`BoundCalls`. Calls
    that the last solves did not use are dropped.

    A working array can grow in the first solve, which moves it. The calls on it are
    then bound again in the second solve, and the third one binds nothing.

    A result for the caller must pass :meth:`release`, which copies it if it is in
    a kept array. A second thread that enters :meth:`solving` of the same object
    waits for the first one, also if one of them keeps nothing. It does not wait if
    *enabled* is false. A copy of this object by :mod:`copy` or :mod:`pickle` starts
    empty. A shallow copy of a solver has the same object, and shares what it keeps.
    """

    #: Solves after which a call that was not used is dropped.
    KEEP_SOLVES = 4

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.RLock()
        self._thread: int | None = None
        self._n_solve = 0
        #: The memory of the named arrays, and pools for the stages.
        self.scratch = HostScratchPool()
        self._pools: WeakSet[HostScratchPool] = WeakSet([self.scratch])
        self._adopted: list[ref[np.ndarray]] = []
        self._stages: dict[Any, BoundCalls] = {}
        #: By kernel and layout: the bound call, its arguments, the last solve.
        self._calls: dict[Any, list[Any]] = {}

    def __reduce__(self) -> Any:
        return (partial(SolverCalls, enabled=self.enabled), ())

    def new_pool(self) -> HostScratchPool:
        """Return a pool for the working arrays of a part of the solver."""
        pool = HostScratchPool()
        self._pools.add(pool)
        return pool

    def adopt(self, arrays: Iterable[np.ndarray]) -> None:
        """Say that *arrays* of a part of the solver stay as well."""
        self._adopted += [ref(_root(arr)) for arr in arrays]

    @property
    def active(self) -> bool:
        """Whether this thread is inside :meth:`solving`."""
        return self._thread == threading.get_ident()

    @contextlib.contextmanager
    def solving(self, keep: bool = True) -> Iterator[None]:
        """Keep arrays and calls in this block, unless *keep* is false.

        Other threads wait at their block until this one ends, with either value
        of *keep*, since a solver has working arrays of its own as well. Blocks of a
        thread may be nested.
        """
        if not self.enabled:
            yield
            return
        with self._lock:
            if not keep:
                yield
                return
            outer = self._thread, getattr(_KEEPING, "calls", None)
            # An interrupt can come between any two lines, also in a finally block.
            # The outer block then does what the inner one left.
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
        """Drop the calls that the last solves did not use."""
        oldest = self._n_solve - self.KEEP_SOLVES
        for key in [k for k, c in self._calls.items() if c[2] < oldest]:
            del self._calls[key]

    def clear(self) -> None:
        """Drop all arrays and calls. The next solve is like the first one."""
        with self._lock:
            for pool in self._pools:
                pool.clear()
            self._stages.clear()
            self._calls.clear()

    def empty(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return the array *name*, with any values.

        The same name gives the same memory until a larger array is asked for
        under this name, so arrays that are used at one time need two names.
        """
        if not self.active:
            return np.empty(shape, dtype=dtype)
        return self.scratch.get(f"kept {name}", tuple(shape), dtype)

    def zeros(self, name: str, shape: Sequence[int], dtype: Any) -> np.ndarray:
        """Return the array *name*, set to zero."""
        if not self.active:
            return np.zeros(shape, dtype=dtype)
        return zero_array_native_c(self.empty(name, shape, dtype))

    def hold(self, name: str, arr: Any, dtype: Any = None) -> np.ndarray:
        """Return the values of *arr* in an array that stays, of type *dtype*."""
        dt = arr.dtype if dtype is None else np.dtype(dtype)
        if not self.active:
            return np.ascontiguousarray(arr, dtype=dt)
        if arr.dtype == dt and arr.flags.c_contiguous and self._owns(arr):
            return arr
        out = self.empty(name, arr.shape, dt)
        np.copyto(out, arr, casting="same_kind")
        return out

    def release(self, result: Any) -> Any:
        """Return *result*, or a copy of it if a later solve would change it."""
        if not isinstance(result, np.ndarray):
            return result
        if result.dtype != object:
            return result.copy() if self._owns(result) else result
        out = result.copy()
        for i in np.ndindex(out.shape):
            out[i] = self.release(out[i])
        return out

    def _owns(self, arr: Any) -> bool:
        """Whether *arr* is in the memory that stays."""
        root = _root(arr)
        return any(
            root is _root(buf) for pool in self._pools for buf in pool._bufs.values()
        ) or any(root is own() for own in self._adopted)

    def run(
        self, stage: Any, driver: Callable[..., None], *args: Any, **kwargs: Any
    ) -> None:
        """Run the *driver* of a stage, again from its kept steps if it can be.

        *stage* names the place in the solver, since a driver serves many.
        """
        if not self.active:
            driver(*args, **kwargs)
            return
        bound = self._stages.get(stage)
        if bound is None:
            bound = self._stages[stage] = BoundCalls()
        bound.run(driver, *args, **kwargs)

    def _call(self, kern: NativeCKernel, kwargs: dict[str, Any]) -> None:
        """Make a call of a kernel again, or bind it."""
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
                # An array of the caller, or a new one in each solve.
                kern.call_once(**kwargs)
                return
            try:
                bound = _bind_fixed(kern, kwargs)
            except (TypeError, ValueError):
                # An argument that is converted in each call cannot be bound. What
                # is wrong with the others, the plain call says.
                kern.call_once(**kwargs)
                return
            kept = self._calls[key] = [bound, tuple(kwargs.values()), 0]
        kept[2] = self._n_solve
        kept[0]()

    @staticmethod
    def _key(kern: NativeCKernel, kwargs: dict[str, Any]) -> Any:
        parts = [_layout(val) for val in kwargs.values()]
        if any(part is None for part in parts):
            return None
        return (kern, *kwargs, *parts)


def keep_pool(pool: HostScratchPool) -> HostScratchPool:
    """Return *pool*, whose arrays stay as long as those of the current solve."""
    calls: SolverCalls | None = getattr(_KEEPING, "calls", None)
    if calls is not None:
        calls._pools.add(pool)
    return pool


def temporary_for(
    name: str, source: np.ndarray, shape: Sequence[int], dtype: Any
) -> np.ndarray:
    """Return an array for what *name* computes from *source*.

    It must be used before *name* computes from *source* again. In a solve that
    keeps its calls it is an array that stays, if *source* is one.
    """
    calls: SolverCalls | None = getattr(_KEEPING, "calls", None)
    if calls is None or not calls._owns(source):
        return np.empty(shape, dtype=dtype)
    address = source.__array_interface__["data"][0]
    return calls.empty(f"{name} from {address}", shape, dtype)


def packed(source: np.ndarray, dtype: Any = None) -> np.ndarray:
    """Return *source*, or a contiguous copy of type *dtype* if it is not one.

    The copy is made as in :func:`temporary_for`.
    """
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
) -> NativeCKernel:
    """Compile a checked Loopty ``target='c'`` :class:`~loopty.Schedule` to ``.so``.

    Delegates compilation, compiler probing, C99 ABI binding, and persistent
    disk caching to :func:`loopty.backends.native_c.compile_native_c`.

    Parameters
    ----------
    sched:
        A buildable :class:`loopty.Schedule` with ``target='c'`` (or retargetable
        to ``'c'``). All Loopty/ISL invariants on *sched* are enforced before
        code emission.
    native:
        Pass ``-march=native`` when supported by the host C compiler (default
        ``True``) to emit AVX-512 / AVX2 / NEON instructions.
    openmp:
        Pass ``-fopenmp`` when the emitted C source contains OpenMP pragmas and
        the compiler supports OpenMP (default ``True``).
    contract:
        Control floating-point FMA contraction (``-ffp-contract=fast`` vs
        ``-ffp-contract=off``). ``None`` enables contraction unless *sched*
        requested ``-ffp-contract=off`` (e.g. ``exact`` outputs).
    explicit_cc:
        Optional explicit C compiler path overriding environment discovery.

    Returns
    -------
    NativeCKernel
        Zero-copy callable backed by the compiled native shared library.
    """
    caps = probe_c_compiler(explicit_cc)
    if caps is None:
        raise NativeCUnavailableError(
            "No working C99 compiler found for backend='loopty-c'; "
            "install gcc/clang "
            "or set VOLUMENTIAL_CC/CC, or fall back to backend='opencl'."
        )

    cache_tag = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR", "")
    opt_key = (
        bool(native),
        bool(openmp),
        contract,
        caps.compiler,
        cache_tag,
    )
    with _CACHE_LOCK:
        per_sched = _SCHEDULE_OBJECT_CACHE.get(sched)
        if per_sched is not None and opt_key in per_sched:
            return per_sched[opt_key]

    with _with_volumential_cache_dir():
        inner = _loopty_nc.compile_native_c(
            sched,
            native=native,
            openmp=openmp,
            contract=contract,
            explicit_cc=caps.compiler,
            env_vars=_CC_ENV_VARS,
        )
    wrapped = _wrap_native_c_kernel(inner)
    with _CACHE_LOCK:
        bucket = _SCHEDULE_OBJECT_CACHE.setdefault(sched, {})
        bucket[opt_key] = wrapped
    return wrapped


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
    """Compile a :class:`~loopty.Kernel` via Loopty's Tier-4 ``compile_c`` cache.

    On a warm startup cache hit, :meth:`loopty.Kernel.compile_c` loads the
    verified native shared library directly without re-tracing the kernel,
    re-checking ISL obligations, or re-invoking the C compiler.

    Parameters
    ----------
    kern:
        A :class:`loopty.Kernel` (optionally specialized) to compile.
    schedule:
        Optional callable mapping ``Schedule(kern, target='c')`` to the final
        schedule to compile.
    native:
        Pass ``-march=native`` when supported by the host C compiler.
    openmp:
        Pass ``-fopenmp`` / ``-fopenmp-simd`` when emitted C uses OpenMP.
    contract:
        Floating-point FMA contraction override (``True`` / ``False`` / ``None``).
    explicit_cc:
        Optional explicit C compiler path overriding environment discovery.
    kept_only:
        If ``True``, raise :class:`loopty.NotKept` unless a persistent cache
        entry already exists.

    Returns
    -------
    NativeCKernel
        Zero-copy callable backed by the compiled native shared library.
    """
    cc = find_c_compiler(explicit_cc)
    if cc is None:
        raise NativeCUnavailableError(
            "No working C99 compiler found for backend='loopty-c'; "
            "install gcc/clang "
            "or set VOLUMENTIAL_CC/CC, or fall back to backend='opencl'."
        )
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


def cached_native_c_kernel(
    cache_key: tuple[Any, ...],
    schedule_builder: Any,
    *,
    native: bool = True,
    openmp: bool = True,
    contract: bool | None = None,
) -> NativeCKernel:
    """Look up or compile a :class:`NativeCKernel` keyed by *cache_key*."""
    with _CACHE_LOCK:
        existing = _SCHEDULE_KERNEL_CACHE.get(cache_key)
    if existing is not None:
        return existing
    sched = schedule_builder()
    compiled = compile_native_c_schedule(
        sched, native=native, openmp=openmp, contract=contract
    )
    with _CACHE_LOCK:
        _SCHEDULE_KERNEL_CACHE[cache_key] = compiled
    return compiled


# {{{ Layer-0 checked Native-C schedules & host NumPy primitives


def contract_axis_native_c_schedule(
    x_dtype: np.dtype[Any],
    mat_dtype: np.dtype[Any],
    out_dtype: np.dtype[Any],
    *,
    take_real: bool = False,
    accumulate: bool = False,
    simd_inner: bool = True,
) -> Schedule:
    """Build a checked Native-C AVX-512 schedule for :func:`contract_axis_kernel`."""
    k = contract_axis_kernel.specialize(
        T_x=np.dtype(x_dtype),
        T_mat=np.dtype(mat_dtype),
        T_out=np.dtype(out_dtype),
        take_real=bool(take_real),
        accumulate=bool(accumulate),
    )
    sched = Schedule(k, target="c")
    if not take_real:
        sched = sched.expand_reduction(k.out)
    sched = sched.parallel(k.out.b)
    # Apply explicit ``#pragma omp simd`` on real inner loops (complex _Complex
    # loops are auto-vectorized cleanly by GCC/Clang under -O3 -march=native).
    if (
        simd_inner
        and not take_real
        and not _is_complex_dtype(x_dtype)
        and not _is_complex_dtype(mat_dtype)
        and not _is_complex_dtype(out_dtype)
    ):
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
    x_dt = np.dtype(x_dt_str)
    mat_dt = np.dtype(mat_dt_str)
    out_dt = np.dtype(out_dt_str)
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
            f"contraction dimension mismatch: "
            f"x has n_in={n_in_val}, mat has {mat_in}"
        )

    if out is not None:
        out_arr = out
        if not out_arr.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
        if out_arr.shape != (outer_n, n_out_val, inner_n):
            raise ValueError(
                f"out shape {out_arr.shape} != "
                f"expected {(outer_n, n_out_val, inner_n)}"
            )
        eff_out_dt = np.dtype(out_arr.dtype)
    else:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out array")
        if out_dtype is not None:
            eff_out_dt = np.dtype(out_dtype)
        else:
            promoted = np.result_type(x_arr.dtype, m_arr.dtype)
            eff_out_dt = (
                np.real(np.empty(0, dtype=promoted)).dtype if take_real else promoted
            )
        out_arr = np.empty((outer_n, n_out_val, inner_n), dtype=eff_out_dt)

    if out_arr.size == 0:
        return out_arr

    eff_take_real = bool(
        take_real
        or (
            not _is_complex_dtype(eff_out_dt)
            and (_is_complex_dtype(x_arr.dtype) or _is_complex_dtype(m_arr.dtype))
        )
    )
    knl = _contract_axis_native_c_kernel(
        x_arr.dtype.str,
        m_arr.dtype.str,
        eff_out_dt.str,
        eff_take_real,
        bool(accumulate),
        inner_n > 1,
    )
    knl(
        n_in=n_in_val,
        n_out=n_out_val,
        inner=inner_n,
        x=x_arr,
        mat=m_arr,
        out=out_arr,
    )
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
    """Apply separable nD tensor contraction along trailing axes in Native-C AVX-512.

    Contracts trailing ``len(mats)`` axes of *x* (arbitrary leading batch/channel
    axes) with factor matrices ``mats[a]`` of shape ``(m_a, n_a)``. *empty* makes
    the array for each axis from a name, a shape and a type, for example
    :meth:`SolverCalls.empty`; without *out*, the last one is the result.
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
    if out is not None:
        eff_out_dt = np.dtype(out.dtype)
        expected_shape = (*lead_shape, *out_axes)
        if out.shape != expected_shape:
            raise ValueError(f"out shape {out.shape} != expected {expected_shape}")
        if not out.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
    elif out_dtype is not None:
        eff_out_dt = np.dtype(out_dtype)
    else:
        eff_out_dt = work_dt

    lead_size = int(np.prod(lead_shape)) if lead_shape else 1
    if lead_size == 0 or any(o == 0 for o in out_axes):
        if out is not None:
            return out
        return np.empty((*lead_shape, *out_axes), dtype=eff_out_dt)

    order_str = _choose_multistage_contract_order(in_axes, out_axes)
    axis_order = (
        tuple(reversed(range(ndim))) if order_str == "rev" else tuple(range(ndim))
    )

    cur = x_arr
    cur_axes = list(in_axes)
    for step_idx, ax in enumerate(axis_order):
        is_last = step_idx == ndim - 1
        outer_n = lead_size * int(np.prod(cur_axes[:ax])) if ax > 0 else lead_size
        inner_n = int(np.prod(cur_axes[ax + 1 :])) if ax + 1 < ndim else 1
        m_ax = m_arrs[ax]
        n_in_ax = cur_axes[ax]
        n_out_ax = out_axes[ax]

        cur_3d = cur.reshape(outer_n, n_in_ax, inner_n)
        if is_last and out is not None:
            out_3d = out.reshape(outer_n, n_out_ax, inner_n)
            contract_axis_native_c(
                cur_3d,
                m_ax,
                out=out_3d,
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


@lru_cache(maxsize=32)
def _gather_boxes_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = gather_boxes_kernel.specialize(T_any=dt)
    use_simd = not _is_complex_dtype(dt)

    def _sched(s: Schedule) -> Schedule:
        s = s.parallel(k.out.i)
        if use_simd:
            s = s.simd(k.out.s)
        return s.with_host_isa()

    return compile_native_c_kernel(k, _sched)


def gather_boxes_native_c(
    src: np.ndarray,
    indices: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Gather indexed boxes ``out[i, ...] = src[indices[i], ...]`` in Native-C."""
    src_arr = np.ascontiguousarray(src)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    n_src = int(src_arr.shape[0])
    tail_shape = src_arr.shape[1:]
    stride = int(np.prod(tail_shape)) if tail_shape else 1
    n_sel = int(idx_arr.shape[0])

    if out is None:
        out_arr = np.empty((n_sel, *tail_shape), dtype=src_arr.dtype)
    else:
        out_arr = out
        if not out_arr.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
    if n_sel == 0 or stride == 0:
        return out_arr
    knl = _gather_boxes_native_c_kernel(src_arr.dtype.str)
    knl(
        stride=stride,
        src=src_arr.reshape(n_src, stride),
        indices=idx_arr,
        out=out_arr.reshape(n_sel, stride),
    )
    return out_arr


@lru_cache(maxsize=32)
def _scatter_boxes_native_c_kernel(
    val_dt_str: str, accumulate: bool
) -> NativeCKernel:
    dt = np.dtype(val_dt_str)
    k = scatter_boxes_kernel.specialize(T_any=dt, accumulate=bool(accumulate))
    use_simd = not _is_complex_dtype(dt)

    def _sched(s: Schedule) -> Schedule:
        s = s.parallel(k.i)
        if use_simd:
            s = s.simd(k.s)
        return s.with_host_isa()

    return compile_native_c_kernel(k, _sched)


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
    n_sel = int(idx_arr.shape[0])
    n_dst = int(dst.shape[0])
    tail_shape = dst.shape[1:]
    stride = int(np.prod(tail_shape)) if tail_shape else 1
    if n_sel == 0 or stride == 0:
        return dst
    knl = _scatter_boxes_native_c_kernel(dst.dtype.str, bool(accumulate))
    knl(
        stride=stride,
        src=src_arr.reshape(n_sel, stride),
        indices=idx_arr,
        out=dst.reshape(n_dst, stride),
    )
    return dst


@lru_cache(maxsize=32)
def _gather_leaf_particles_native_c_kernel(
    val_dt_str: str, weighted: bool, w_dt_str: str, out_dt_str: str
) -> NativeCKernel:
    if weighted:
        k = gather_leaf_particles_weighted_kernel.specialize(
            T_x=np.dtype(val_dt_str),
            T_w=np.dtype(w_dt_str),
            T_out=np.dtype(out_dt_str),
        )
    else:
        k = gather_leaf_particles_kernel.specialize(
            T_x=np.dtype(val_dt_str),
            T_out=np.dtype(out_dt_str),
        )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.out.leaf).with_host_isa()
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
    n_ch = int(src_arr.shape[0])
    n_leaves, n_q = int(gidx.shape[0]), int(gidx.shape[1])
    expected_shape = (n_leaves, n_ch, n_q)
    default_out_dt = (
        np.result_type(src_arr.dtype, w_arr.dtype)
        if w_arr is not None
        else src_arr.dtype
    )
    if out is None:
        out_arr = np.empty(expected_shape, dtype=default_out_dt)
    else:
        out_arr = out
        if out_arr.shape != expected_shape:
            raise ValueError(
                f"out shape {out_arr.shape} != expected {expected_shape}"
            )
        if not out_arr.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
    if out_arr.size == 0:
        return out_arr
    n_pts_val = int(src_arr.shape[1])
    if w_arr is not None:
        knl = _gather_leaf_particles_native_c_kernel(
            src_arr.dtype.str, True, w_arr.dtype.str, out_arr.dtype.str
        )
        knl(
            n_ch=n_ch,
            n_pts=n_pts_val,
            n_q=n_q,
            values=src_arr,
            weights=w_arr,
            gather_idx=gidx,
            out=out_arr,
        )
    else:
        knl = _gather_leaf_particles_native_c_kernel(
            src_arr.dtype.str, False, "", out_arr.dtype.str
        )
        knl(
            n_ch=n_ch,
            n_pts=n_pts_val,
            n_q=n_q,
            values=src_arr,
            gather_idx=gidx,
            out=out_arr,
        )
    return out_arr


@lru_cache(maxsize=32)
def _scatter_add_leaf_particles_native_c_kernel(
    val_dt_str: str, accumulate: bool
) -> NativeCKernel:
    k = scatter_add_leaf_particles_kernel.specialize(
        T_x=np.dtype(val_dt_str),
        T_out=np.dtype(val_dt_str),
        accumulate=bool(accumulate),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.leaf).with_host_isa())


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
    if lv_arr.size == 0:
        return out
    knl = _scatter_add_leaf_particles_native_c_kernel(
        out.dtype.str, bool(accumulate)
    )
    knl(
        n_ch=int(lv_arr.shape[1]),
        n_pts=int(out.shape[1]),
        n_q=int(lv_arr.shape[2]),
        box_values=lv_arr,
        gather_idx=gidx,
        out=out,
    )
    return out


@lru_cache(maxsize=8)
def _per_box_quantize_fp16_native_c_kernel() -> NativeCKernel:
    k = per_box_quantize_fp16_kernel
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.out_bits.b).with_host_isa()
    )


@lru_cache(maxsize=8)
def _per_box_unpack_fp16_native_c_kernel(accumulate: bool) -> NativeCKernel:
    k = per_box_unpack_fp16_kernel.specialize(accumulate=bool(accumulate))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.y.b).with_host_isa())


@lru_cache(maxsize=8)
def _gather_unpack_fp16_boxes_native_c_kernel(accumulate: bool) -> NativeCKernel:
    k = gather_unpack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.y.i).with_host_isa())


def _row_max_abs(x: np.ndarray, out: np.ndarray) -> None:
    np.max(np.abs(x), axis=1, out=out)


def per_box_rescale_native_c(
    x: np.ndarray, *, temporary: bool = False, calls: DirectCalls = DIRECT_CALLS
) -> tuple[np.ndarray, np.ndarray]:
    """Encode 2D ``(nb, n_q)`` floats into per-box binary16 ``uint16`` + scales.

    With *temporary* the caller uses the result before it encodes other values of
    *x*. In a solve that keeps its calls the result is then in arrays that stay,
    if *x* is one. *calls* is that of the stage driver that uses the result.
    """
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    if not _same_arguments(x, x_f32):
        # The conversion is not a step.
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
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out array")
        out_arr = np.empty(b_arr.shape, dtype=np.float32)
    else:
        out_arr = out
        if out_arr.shape != b_arr.shape:
            raise ValueError(f"out shape {out_arr.shape} != expected {b_arr.shape}")
        if not out_arr.flags.c_contiguous or out_arr.dtype != np.float32:
            raise ValueError("out must be a C-contiguous float32 ndarray")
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
    n_sel = int(idx_arr.shape[0])
    n_ch = int(b_arr.shape[1])
    n_q = int(b_arr.shape[2])
    expected_shape = (n_sel, n_ch, n_q)
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out array")
        out_arr = np.empty(expected_shape, dtype=np.float32)
    else:
        out_arr = out
        if out_arr.shape != expected_shape:
            raise ValueError(
                f"out shape {out_arr.shape} != expected {expected_shape}"
            )
        if not out_arr.flags.c_contiguous or out_arr.dtype != np.float32:
            raise ValueError("out must be a C-contiguous float32 ndarray")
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


@lru_cache(maxsize=16)
def _copy_2d_contiguous_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    k = copy_2d_contiguous_kernel.specialize(T_any=np.dtype(val_dt_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.out.i).with_host_isa())


def copy_2d_contiguous_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Copy a 2D array into a C-contiguous output buffer using Native-C."""
    src_arr = np.ascontiguousarray(src)
    if out is None:
        out_arr = np.empty_like(src_arr)
    else:
        out_arr = out
        if out_arr.shape != src_arr.shape:
            raise ValueError(
                f"out shape {out_arr.shape} != expected {src_arr.shape}"
            )
        if not out_arr.flags.c_contiguous or out_arr.dtype != src_arr.dtype:
            raise ValueError(
                f"out must be C-contiguous {src_arr.dtype}, "
                f"got dtype={out_arr.dtype}"
            )
    if out_arr.size > 0:
        _copy_2d_contiguous_native_c_kernel(src_arr.dtype.str)(
            ncols=int(src_arr.shape[1]), src=src_arr, out=out_arr
        )
    return out_arr


@lru_cache(maxsize=16)
def _transpose_2d_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    k = transpose_2d_kernel.specialize(T_mat=np.dtype(val_dt_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.dst.j).with_host_isa())


def transpose_2d_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Transpose a 2D factor matrix ``dst[j, i] = src[i, j]`` using Native-C."""
    src_arr = np.ascontiguousarray(src)
    nrows_val, ncols_val = src_arr.shape
    expected_shape = (ncols_val, nrows_val)
    if out is None:
        out_arr = np.empty(expected_shape, dtype=src_arr.dtype)
    else:
        out_arr = out
        if out_arr.shape != expected_shape:
            raise ValueError(
                f"out shape {out_arr.shape} != expected {expected_shape}"
            )
        if not out_arr.flags.c_contiguous or out_arr.dtype != src_arr.dtype:
            raise ValueError(
                f"out must be C-contiguous {src_arr.dtype}, "
                f"got dtype={out_arr.dtype}"
            )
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


@lru_cache(maxsize=1)
def _zero_u64_native_c_kernel() -> NativeCKernel:
    k = zero_u64_kernel
    return compile_native_c_kernel(k, lambda s: s.parallel(k.out.i).with_host_isa())


#: Arrays from this size on are cleared by all threads.
_PARALLEL_ZERO_BYTES: int = 65536


def _whole_u64(arr: np.ndarray) -> bool:
    """Whether *arr* is one block of 8 byte words."""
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


@lru_cache(maxsize=16)
def _gather_channels_1d_native_c_kernel(val_dt_str: str) -> NativeCKernel:
    k = gather_channels_1d_kernel.specialize(T_gather=np.dtype(val_dt_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.out.i).with_host_isa())


def gather_channels_1d_native_c(
    src: np.ndarray,
    indices: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Parallel gather ``out[c, i] = src[c, indices[i]]`` on host arrays."""
    src_arr = np.ascontiguousarray(src)
    idx_arr = np.ascontiguousarray(indices, dtype=np.int32)
    n_ch = int(src_arr.shape[0])
    n_out = int(idx_arr.shape[0])
    expected_shape = (n_ch, n_out)
    if out is None:
        out_arr = np.empty(expected_shape, dtype=src_arr.dtype)
    else:
        out_arr = out
        if out_arr.shape != expected_shape:
            raise ValueError(
                f"out shape {out_arr.shape} != expected {expected_shape}"
            )
        if not out_arr.flags.c_contiguous or out_arr.dtype != src_arr.dtype:
            raise ValueError(
                f"out must be C-contiguous {src_arr.dtype}, "
                f"got dtype={out_arr.dtype}"
            )
    if out_arr.size > 0:
        _gather_channels_1d_native_c_kernel(src_arr.dtype.str)(
            src=src_arr, indices=idx_arr, out=out_arr
        )
    return out_arr


# }}}


__all__ = [
    "VALID_CPU_BACKENDS",
    "CPUBackend",
    "CompilerCapabilities",
    "HostScratchPool",
    "NativeCKernel",
    "NativeCUnavailableError",
    "cached_native_c_kernel",
    "clear_native_c_cache",
    "compile_native_c_kernel",
    "compile_native_c_schedule",
    "contract_axis_native_c",
    "contract_axis_native_c_schedule",
    "copy_2d_contiguous_native_c",
    "find_c_compiler",
    "gather_boxes_native_c",
    "gather_channels_1d_native_c",
    "gather_leaf_particles_native_c",
    "gather_unpack_fp16_boxes_native_c",
    "native_c_available",
    "native_c_cache_dir",
    "normalize_cpu_backend",
    "per_box_rescale_native_c",
    "per_box_unscale_native_c",
    "probe_c_compiler",
    "scatter_add_leaf_particles_native_c",
    "scatter_boxes_native_c",
    "tensor_contract_nd_native_c",
    "transpose_2d_native_c",
    "zero_array_native_c",
]
