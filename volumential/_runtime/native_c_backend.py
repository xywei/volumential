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
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Literal
from weakref import WeakKeyDictionary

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
        return self._inner.bind(*args, **kwargs)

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

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled native-C kernel in place on host NumPy buffers."""
        if self._int_narrow_checks:
            self._check_int_narrowing(args, kwargs)
        self._inner(*args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)

    def __repr__(self) -> str:
        return repr(self._inner)


class BoundCalls:
    """The compiled calls of one stage on fixed arrays, bound in the first run.

    A stage driver takes its kernels through :meth:`on`. The first :meth:`run`
    executes the driver, binds each call with :meth:`NativeCKernel.bind`, and
    keeps it. Loopty checks all arguments when a call is bound. A later run with
    the same arguments makes the same calls again and does not enter the driver.
    Each of them still compares the address and the layout of its arrays.

    The index arrays of the plan must not change after the first run.
    """

    def __init__(self) -> None:
        self._args: tuple[Any, ...] | None = None
        self._steps: list[Callable[[], Any]] = []
        self._can_bind = True

    def run(self, driver: Callable[..., None], *args: Any, **kwargs: Any) -> None:
        """Run *driver* on *args*, from the kept calls if there are any."""
        if (
            self._args is not None
            and len(args) == len(self._args)
            and all(a is b for a, b in zip(args, self._args, strict=True))
        ):
            for step in self._steps:
                step()
            return
        self._args = None
        self._steps = []
        self._can_bind = True
        driver(*args, calls=self, **kwargs)
        if self._can_bind:
            self._args = args
        else:
            self._steps = []

    def on(self, kern: NativeCKernel) -> Callable[..., None]:
        """Return *kern* as a function that binds, calls and keeps."""

        def call(**kwargs: Any) -> None:
            if not self._can_bind:
                kern(**kwargs)
                return
            step = kern.bind(**kwargs)
            step()
            self._steps.append(step)

        return call

    def zero(self, arr: np.ndarray) -> None:
        """Zero *arr* now and in each later run."""
        step = partial(zero_array_native_c, arr)
        step()
        self._steps.append(step)

    def do_not_keep(self) -> None:
        """Say that the driver does work which is not a call on fixed arrays."""
        self._can_bind = False


def call_directly(kern: NativeCKernel) -> Callable[..., None]:
    """Return *kern*: what a driver uses in place of :meth:`BoundCalls.on`."""
    return kern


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
) -> np.ndarray:
    """Apply separable nD tensor contraction along trailing axes in Native-C AVX-512.

    Contracts trailing ``len(mats)`` axes of *x* (arbitrary leading batch/channel
    axes) with factor matrices ``mats[a]`` of shape ``(m_a, n_a)``.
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


def per_box_rescale_native_c(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode 2D ``(nb, n_q)`` floats into per-box binary16 ``uint16`` + scales."""
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    if x_f32.ndim != 2:
        raise ValueError(f"x must be 2D (nb, n_q), got shape {x_f32.shape}")
    nb_val, nq_val = x_f32.shape
    scales = (
        np.max(np.abs(x_f32), axis=1).astype(np.float32, copy=False)
        if (nb_val > 0 and nq_val > 0)
        else np.zeros((nb_val,), dtype=np.float32)
    )
    scales = np.ascontiguousarray(scales, dtype=np.float32)
    bits = np.empty((nb_val, nq_val), dtype=np.uint16)
    if bits.size > 0:
        _per_box_quantize_fp16_native_c_kernel()(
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
    out: Arr[Fin[_n_zero], np.uint64],  # pyright: ignore[reportInvalidTypeForm]
):
    """Zero a 1D ``uint64`` buffer in parallel."""
    for i in out.dom:
        out[i] = 0


@kernel
def gather_channels_1d_kernel(
    src: Arr[Fin[_n_ch_g], Fin[_n_src_g], _T_gather],  # pyright: ignore[reportInvalidTypeForm]
    indices: Arr[Fin[_n_out_g], Fin[_n_src_g]],  # pyright: ignore[reportInvalidTypeForm]
    out: Arr[Fin[_n_ch_g], Fin[_n_out_g], _T_gather],  # pyright: ignore[reportInvalidTypeForm]
):
    """Gather channel-major 1D entries ``out[c, i] = src[c, indices[i]]``."""
    for c in out.dom:
        for i in out.dom[c]:
            out[c, i] = src[c, indices[i]]


@lru_cache(maxsize=1)
def _zero_u64_native_c_kernel() -> NativeCKernel:
    k = zero_u64_kernel
    return compile_native_c_kernel(k, lambda s: s.parallel(k.out.i).with_host_isa())


def zero_array_native_c(arr: np.ndarray) -> np.ndarray:
    """Zero any C-contiguous host ndarray in parallel using OpenMP + SIMD."""
    if arr.size == 0:
        return arr
    if arr.nbytes < 65536 or not arr.flags.c_contiguous:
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
