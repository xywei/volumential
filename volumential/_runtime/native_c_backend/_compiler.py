# SPDX-License-Identifier: MIT
"""Compiler probing, disk caching, and ``NativeCKernel`` wrapper for Native-C."""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakSet

import numpy as np
from loopty import Rows, Schedule
from loopty.backends import (
    disk_cache as _loopty_disk_cache,
    native_c as _loopty_nc,
)
from loopty.backends.native_c import (
    CompilerCapabilities,
    HostScratchPool,
    NativeCUnavailableError,
)


if TYPE_CHECKING:
    from volumential._runtime.native_c_backend import SolverCalls
    from volumential._runtime.native_c_backend._bound_calls import _Recording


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
_KEEPING = threading.local()
_EXTRA_CACHE_CLEARERS: list[Callable[[], None]] = []


def _pkg() -> Any:
    """Return the parent ``native_c_backend`` package module if loaded."""
    return sys.modules.get(__package__ or "volumential._runtime.native_c_backend")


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
    pkg = _pkg()
    finder = (
        getattr(pkg, "find_c_compiler", find_c_compiler)
        if pkg is not None
        else find_c_compiler
    )
    cc = finder(explicit)
    if cc is None:
        return None
    return _loopty_nc.probe_c_compiler(cc, env_vars=_CC_ENV_VARS)


def native_c_available(explicit_cc: str | None = None) -> bool:
    """Return ``True`` when a C99 compiler is found for ``backend='loopty-c'``."""
    pkg = _pkg()
    prober = (
        getattr(pkg, "probe_c_compiler", probe_c_compiler)
        if pkg is not None
        else probe_c_compiler
    )
    return prober(explicit_cc) is not None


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
    for clearer in _EXTRA_CACHE_CLEARERS:
        clearer()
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
                    arr = (
                        val.offsets
                        if val is not None and isinstance(val, Rows)
                        else None
                    )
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

    def _invoke_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled handle once after recording and range checks."""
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
    pkg = _pkg()
    prober = (
        getattr(pkg, "probe_c_compiler", probe_c_compiler)
        if pkg is not None
        else probe_c_compiler
    )
    caps = prober(explicit_cc)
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
    pkg = _pkg()
    finder = (
        getattr(pkg, "find_c_compiler", find_c_compiler)
        if pkg is not None
        else find_c_compiler
    )
    cc = finder(explicit_cc)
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
