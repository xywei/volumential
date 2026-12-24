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
import ctypes
import hashlib
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from loopty import Arr, DType, Fin, Rows, Schedule, dims, emit_code, kernel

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

#: C scalar / pointer base types emitted by Loopty's C99 backend.
_C_TYPE_TO_NUMPY: dict[str, np.dtype[Any]] = {
    "double": np.dtype(np.float64),
    "float": np.dtype(np.float32),
    "double complex": np.dtype(np.complex128),
    "double _Complex": np.dtype(np.complex128),
    "float complex": np.dtype(np.complex64),
    "float _Complex": np.dtype(np.complex64),
    "int8_t": np.dtype(np.int8),
    "uint8_t": np.dtype(np.uint8),
    "int16_t": np.dtype(np.int16),
    "uint16_t": np.dtype(np.uint16),
    "int32_t": np.dtype(np.int32),
    "uint32_t": np.dtype(np.uint32),
    "int64_t": np.dtype(np.int64),
    "uint64_t": np.dtype(np.uint64),
    "int": np.dtype(np.int32),
    "long": np.dtype(np.int64),
    "bool": np.dtype(np.bool_),
    "_Bool": np.dtype(np.bool_),
}

_NUMPY_TO_CTYPES: dict[np.dtype[Any], Any] = {
    np.dtype(np.float64): ctypes.c_double,
    np.dtype(np.float32): ctypes.c_float,
    np.dtype(np.int8): ctypes.c_int8,
    np.dtype(np.uint8): ctypes.c_uint8,
    np.dtype(np.int16): ctypes.c_int16,
    np.dtype(np.uint16): ctypes.c_uint16,
    np.dtype(np.int32): ctypes.c_int32,
    np.dtype(np.uint32): ctypes.c_uint32,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.uint64): ctypes.c_uint64,
    np.dtype(np.bool_): ctypes.c_bool,
}

#: Regex matching a top-level non-static ``void func_name(params)`` C99 header.
_C_ENTRY_RE = re.compile(
    r"(?m)^void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*$",
)

#: Regex matching Loopty-emitted element stride parameters ``<arr>_stride<ax>``.
_STRIDE_PARAM_RE = re.compile(r"^(.+)_stride(\d+)$")

#: Safe 1-element dummy buffers passed for zero-length arrays (never dereferenced).
_DUMMY_BUF_LOCK = threading.Lock()
_DUMMY_BUFS: dict[np.dtype[Any], np.ndarray] = {}


class NativeCUnavailableError(RuntimeError):
    """Raised when the Native-C CPU backend cannot find a working C compiler."""


@dataclass(frozen=True)
class CompilerCapabilities:
    """Detected C99 compiler toolchain and host ISA capabilities."""

    compiler: str
    version_tag: str
    supports_openmp: bool
    supports_march_native: bool
    supports_fp_contract: bool
    machine: str
    supports_cx_limited_range: bool = False


@dataclass(frozen=True)
class _CParamSpec:
    """One parsed C99 parameter of a Loopty-emitted kernel entrypoint."""

    name: str
    dtype: np.dtype[Any]
    is_pointer: bool
    is_const: bool


@dataclass(frozen=True)
class _CompiledCacheKey:
    """Immutable cache key for a compiled native-C shared library."""

    source_hash: str
    compiler: str
    version_tag: str
    flags: tuple[str, ...]
    machine: str


_CACHE_LOCK = threading.Lock()
_COMPILED_BY_KEY: dict[_CompiledCacheKey, NativeCKernel] = {}
_SCHEDULE_KERNEL_CACHE: dict[tuple[Any, ...], NativeCKernel] = {}
_COMPILER_PROBE_CACHE: dict[str, CompilerCapabilities | None] = {}
_DUMMY_ZERO_I32 = np.zeros(1, dtype=np.int32)


def _dummy_ptr(dtype: np.dtype[Any]) -> int:
    """Return a valid non-null address of a 1-element zero array for *dtype*."""
    dt = np.dtype(dtype)
    buf = _DUMMY_BUFS.get(dt)
    if buf is None:
        with _DUMMY_BUF_LOCK:
            buf = _DUMMY_BUFS.get(dt)
            if buf is None:
                buf = np.zeros(1, dtype=dt)
                _DUMMY_BUFS[dt] = buf
    return int(buf.ctypes.data)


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
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    for env_key in ("VOLUMENTIAL_CC", "CC"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)
    candidates.extend(("gcc", "clang", "cc"))
    for cand in candidates:
        path = shutil.which(cand)
        if path is not None:
            return path
    return None


def _run_probe_compile(cc: str, code: str, extra_flags: Sequence[str]) -> bool:
    """Return ``True`` if *cc* builds *code* into a shared lib with *extra_flags*."""
    with tempfile.TemporaryDirectory(prefix="vol_nc_probe_") as tmpdir:
        c_path = Path(tmpdir) / "probe.c"
        so_path = Path(tmpdir) / "probe.so"
        c_path.write_text(code, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-shared",
            "-fPIC",
            *extra_flags,
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0 and so_path.exists()


def probe_c_compiler(explicit: str | None = None) -> CompilerCapabilities | None:
    """Probe and cache the active C99 compiler's OpenMP and ISA flags."""
    cc = find_c_compiler(explicit)
    if cc is None:
        return None
    with _CACHE_LOCK:
        if cc in _COMPILER_PROBE_CACHE:
            return _COMPILER_PROBE_CACHE[cc]

    try:
        ver_proc = subprocess.run(
            [cc, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        first_line = (
            ver_proc.stdout.splitlines()[0].strip()
            if ver_proc.stdout
            else Path(cc).name
        )
    except (OSError, subprocess.SubprocessError):
        first_line = Path(cc).name

    base_code = (
        "void _vol_probe(int n, double *x) { "
        "for (int i = 0; i < n; ++i) x[i] += 1.0; }\n"
    )
    if not _run_probe_compile(cc, base_code, ()):
        with _CACHE_LOCK:
            _COMPILER_PROBE_CACHE[cc] = None
        return None

    omp_code = (
        "void _vol_probe_omp(int n, double *x) {\n"
        "  #pragma omp parallel for\n"
        "  for (int i = 0; i < n; ++i) x[i] += 1.0;\n"
        "}\n"
    )
    supports_omp = _run_probe_compile(cc, omp_code, ("-fopenmp",))
    supports_native = _run_probe_compile(cc, base_code, ("-march=native",))
    supports_contract = _run_probe_compile(cc, base_code, ("-ffp-contract=fast",))
    supports_cx_limited = _run_probe_compile(
        cc, base_code, ("-fcx-limited-range",)
    )

    caps = CompilerCapabilities(
        compiler=cc,
        version_tag=first_line,
        supports_openmp=supports_omp,
        supports_march_native=supports_native,
        supports_fp_contract=supports_contract,
        machine=platform.machine() or "unknown",
        supports_cx_limited_range=supports_cx_limited,
    )
    with _CACHE_LOCK:
        _COMPILER_PROBE_CACHE[cc] = caps
    return caps


def native_c_available(explicit_cc: str | None = None) -> bool:
    """Return ``True`` when a C99 compiler is found for ``backend='loopty-c'``."""
    return probe_c_compiler(explicit_cc) is not None


@lru_cache(maxsize=1)
def _host_cpu_fingerprint() -> str:
    """Return a short hash of host CPU ISA features for native cache isolation."""
    parts: list[str] = [platform.machine() or "unknown"]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        with contextlib.suppress(OSError):
            raw = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            for line in raw.splitlines():
                lower = line.lower()
                if lower.startswith(("flags", "features")):
                    _, _, vals = line.partition(":")
                    parts.append(" ".join(sorted(vals.split())))
                    break
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def native_c_cache_dir() -> Path:
    """Return the persistent shared-library cache directory for C kernels."""
    override = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR")
    if override:
        base = Path(override)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        if xdg:
            base = Path(xdg) / "volumential" / "native_c"
        else:
            home = Path.home()
            if home.exists() and os.access(home, os.W_OK):
                base = home / ".cache" / "volumential" / "native_c"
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
        _COMPILER_PROBE_CACHE.clear()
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


def _parse_c_param(raw: str) -> _CParamSpec:
    """Parse one C99 function parameter emitted by ``loopty.emit_code``."""
    text = raw.strip()
    is_pointer = "*" in text
    if is_pointer:
        left, right = text.rsplit("*", 1)
        # Strip qualifiers such as ``__restrict__`` or ``restrict`` after ``*``.
        rhs_tokens = [
            tok
            for tok in right.replace("__restrict__", " ")
            .replace("restrict", " ")
            .split()
            if tok and tok != "const"
        ]
        if not rhs_tokens:
            raise ValueError(f"cannot parse C pointer parameter name from {raw!r}")
        name = rhs_tokens[-1]
        lhs_tokens = [tok for tok in left.split() if tok]
        is_const = "const" in lhs_tokens
        type_str = " ".join(tok for tok in lhs_tokens if tok != "const")
    else:
        tokens = [tok for tok in text.split() if tok]
        if len(tokens) < 2:
            raise ValueError(f"cannot parse C scalar parameter from {raw!r}")
        name = tokens[-1]
        type_tokens = tokens[:-1]
        is_const = "const" in type_tokens
        type_str = " ".join(tok for tok in type_tokens if tok != "const")
    dtype = _C_TYPE_TO_NUMPY.get(type_str)
    if dtype is None:
        raise ValueError(f"unsupported C parameter type {type_str!r} in {raw!r}")
    return _CParamSpec(
        name=name, dtype=dtype, is_pointer=is_pointer, is_const=is_const
    )


def _parse_c_entrypoint(c_source: str) -> tuple[str, tuple[_CParamSpec, ...]]:
    """Extract the exported C entrypoint name and parameter specifications."""
    matches = list(_C_ENTRY_RE.finditer(c_source))
    if not matches:
        raise ValueError(
            "could not locate C99 void entrypoint in Loopty emitted code"
        )
    # The kernel entrypoint is the last top-level non-static ``void`` function.
    match = matches[-1]
    func_name = match.group(1)
    param_blob = match.group(2).strip()
    if not param_blob or param_blob == "void":
        return func_name, ()
    params = tuple(_parse_c_param(part) for part in param_blob.split(","))
    return func_name, params


def _build_size_and_ragged_maps(
    sched: Schedule,
    c_params: Sequence[_CParamSpec],
) -> tuple[dict[str, tuple[str, int]], dict[str, str], tuple[str, ...]]:
    """Map symbolic dimensions and ragged offset names from *sched* metadata."""
    c_param_names = {p.name for p in c_params}
    term_param_names = tuple(name for name, _ in sched.term.params)
    ragged_map: dict[str, str] = dict(getattr(sched.lowering, "ragged", {}) or {})
    # Inverse: offset C arg name (e.g. 'off_pairs') -> ragged param supplying Rows
    offset_to_ragged_param: dict[str, str] = {}
    for arr_name, off_name in ragged_map.items():
        if off_name in c_param_names and off_name not in offset_to_ragged_param:
            offset_to_ragged_param[off_name] = arr_name

    # Map symbolic dimension names (e.g. 'outer', 'n_in') -> (param_name, axis_idx)
    # axis_idx == -1 means read len(offsets) - 1 from a ragged Rows argument.
    size_sources: dict[str, tuple[str, int]] = {}
    fallback_ragged_sources: dict[str, tuple[str, int]] = {}
    for pname, ptype in sched.term.params:
        axes = getattr(ptype, "axes", None)
        ragged_flags = getattr(ptype, "ragged", None)
        if axes is None:
            continue
        is_ragged_arr = bool(ragged_flags and any(ragged_flags))
        for ax_idx, ax in enumerate(axes):
            dim_name = getattr(ax, "name", None)
            if (
                not dim_name
                or dim_name not in c_param_names
                or dim_name in term_param_names
            ):
                continue
            if ragged_flags and ragged_flags[ax_idx]:
                continue
            if is_ragged_arr:
                if ax_idx == 0 and dim_name not in fallback_ragged_sources:
                    fallback_ragged_sources[dim_name] = (pname, -1)
            elif dim_name not in size_sources:
                size_sources[dim_name] = (pname, ax_idx)

    for dim_name, src in fallback_ragged_sources.items():
        size_sources.setdefault(dim_name, src)

    return size_sources, offset_to_ragged_param, term_param_names


class NativeCKernel:
    """Zero-copy compiled Loopty ``target='c'`` kernel bound via :mod:`ctypes`.

    Accepts host :class:`numpy.ndarray` objects, :class:`loopty.Rows` ragged CSR
    wrappers, and scalar values. C-contiguous inputs with matching dtype are
    passed by raw pointer with zero copies; output arrays are modified in place.
    """

    def __init__(
        self,
        *,
        name: str,
        c_source: str,
        so_path: Path,
        compile_flags: tuple[str, ...],
        c_params: tuple[_CParamSpec, ...],
        size_sources: Mapping[str, tuple[str, int]],
        offset_to_ragged_param: Mapping[str, str],
        term_param_names: tuple[str, ...],
        lib: ctypes.CDLL,
        c_fn: Any,
    ) -> None:
        self.name = name
        self.c_source = c_source
        self.so_path = so_path
        self.compile_flags = compile_flags
        self.c_params = c_params
        self._size_sources = dict(size_sources)
        self._offset_to_ragged = dict(offset_to_ragged_param)
        self._term_param_names = term_param_names
        # Keep the CDLL reference alive for the lifetime of this kernel.
        self._lib = lib
        self._c_fn = c_fn
        self.call_count: int = 0

        # Precompute per-C-arg dispatch descriptors for ultra-fast invocation.
        # Kind codes:
        #   0 = pointer array (possibly Rows.values)
        #   1 = ragged offsets pointer (off_*)
        #   2 = inferred size scalar from (param_name, axis_idx)
        #   3 = explicit scalar argument
        #   4 = element stride scalar (<arr>_stride<ax>)
        pointer_names = {p.name for p in c_params if p.is_pointer}
        dispatch: list[tuple[int, str, np.dtype[Any], bool, str, int, Any]] = []
        for spec in c_params:
            if spec.is_pointer:
                if spec.name in self._offset_to_ragged:
                    dispatch.append(
                        (
                            1,
                            spec.name,
                            spec.dtype,
                            spec.is_const,
                            self._offset_to_ragged[spec.name],
                            0,
                            ctypes.c_void_p,
                        )
                    )
                else:
                    dispatch.append(
                        (
                            0,
                            spec.name,
                            spec.dtype,
                            spec.is_const,
                            spec.name,
                            0,
                            ctypes.c_void_p,
                        )
                    )
            elif spec.name in self._size_sources:
                src_param, ax_idx = self._size_sources[spec.name]
                ctype = _NUMPY_TO_CTYPES[spec.dtype]
                dispatch.append(
                    (2, spec.name, spec.dtype, True, src_param, ax_idx, ctype)
                )
            else:
                sm = _STRIDE_PARAM_RE.match(spec.name)
                if sm is not None and sm.group(1) in pointer_names:
                    ctype = _NUMPY_TO_CTYPES[spec.dtype]
                    dispatch.append(
                        (
                            4,
                            spec.name,
                            spec.dtype,
                            True,
                            sm.group(1),
                            int(sm.group(2)),
                            ctype,
                        )
                    )
                else:
                    ctype = _NUMPY_TO_CTYPES[spec.dtype]
                    dispatch.append(
                        (3, spec.name, spec.dtype, True, spec.name, 0, ctype)
                    )
        self._dispatch = tuple(dispatch)

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled native-C kernel in place on host NumPy buffers."""
        if args:
            if len(args) > len(self._term_param_names):
                raise TypeError(
                    f"{self.name} accepts at most {len(self._term_param_names)} "
                    f"positional arguments, got {len(args)}"
                )
            for pname, val in zip(self._term_param_names, args, strict=False):
                if pname in kwargs:
                    raise TypeError(
                        f"{self.name} received duplicate argument {pname!r}"
                    )
                kwargs[pname] = val

        c_args: list[Any] = []
        # Pin any temporary coerced input arrays until the C call finishes.
        keepalive: list[np.ndarray] | None = None

        for (
            kind,
            cname,
            expected_dt,
            is_const,
            src_name,
            ax_idx,
            ctype,
        ) in self._dispatch:
            if kind == 0:
                val = kwargs[src_name]
                arr = val.values if isinstance(val, Rows) else val
                if not isinstance(arr, np.ndarray):
                    raw_arr = np.asarray(arr)
                    if (
                        expected_dt.kind == "i"
                        and raw_arr.dtype.kind in ("i", "u")
                        and raw_arr.dtype.itemsize > expected_dt.itemsize
                        and raw_arr.size > 0
                    ):
                        iinfo = np.iinfo(expected_dt)
                        if (
                            int(raw_arr.min()) < iinfo.min
                            or int(raw_arr.max()) > iinfo.max
                        ):
                            raise OverflowError(
                                f"argument {src_name!r} of {self.name} exceeds "
                                f"{expected_dt} range [{iinfo.min}, {iinfo.max}]"
                            )
                    arr = np.ascontiguousarray(raw_arr, dtype=expected_dt)
                    if keepalive is None:
                        keepalive = [arr]
                    else:
                        keepalive.append(arr)
                elif arr.dtype != expected_dt or not arr.flags.c_contiguous:
                    if not is_const:
                        raise ValueError(
                            f"output argument {src_name!r} of {self.name} must be a "
                            f"C-contiguous {expected_dt} ndarray, "
                            f"got dtype={arr.dtype} "
                            f"c_contiguous={arr.flags.c_contiguous}"
                        )
                    if (
                        expected_dt.kind == "i"
                        and arr.dtype.kind in ("i", "u")
                        and arr.dtype.itemsize > expected_dt.itemsize
                        and arr.size > 0
                    ):
                        iinfo = np.iinfo(expected_dt)
                        if int(arr.min()) < iinfo.min or int(arr.max()) > iinfo.max:
                            raise OverflowError(
                                f"argument {src_name!r} of {self.name} exceeds "
                                f"{expected_dt} range [{iinfo.min}, {iinfo.max}]"
                            )
                    arr = np.ascontiguousarray(arr, dtype=expected_dt)
                    if keepalive is None:
                        keepalive = [arr]
                    else:
                        keepalive.append(arr)
                ptr = (
                    _dummy_ptr(expected_dt)
                    if arr.size == 0
                    else int(arr.ctypes.data)
                )
                c_args.append(ptr)
            elif kind == 1:
                if cname in kwargs:
                    off_arr = kwargs[cname]
                else:
                    row_obj = kwargs[src_name]
                    if not isinstance(row_obj, Rows):
                        raise TypeError(
                            f"ragged parameter {src_name!r} of {self.name} expects "
                            f"loopty.Rows or explicit {cname!r}"
                        )
                    off_arr = row_obj.offsets
                if (
                    not isinstance(off_arr, np.ndarray)
                    or off_arr.dtype != expected_dt
                    or not off_arr.flags.c_contiguous
                ):
                    raw_off = (
                        off_arr
                        if isinstance(off_arr, np.ndarray)
                        else np.asarray(off_arr)
                    )
                    if (
                        expected_dt.kind == "i"
                        and raw_off.dtype.kind in ("i", "u")
                        and raw_off.dtype.itemsize > expected_dt.itemsize
                        and raw_off.size > 0
                    ):
                        iinfo = np.iinfo(expected_dt)
                        if (
                            int(raw_off.min()) < iinfo.min
                            or int(raw_off.max()) > iinfo.max
                        ):
                            raise OverflowError(
                                f"ragged offsets {cname!r} of {self.name} exceed "
                                f"{expected_dt} range [{iinfo.min}, {iinfo.max}]"
                            )
                    off_arr = np.ascontiguousarray(raw_off, dtype=expected_dt)
                    if keepalive is None:
                        keepalive = [off_arr]
                    else:
                        keepalive.append(off_arr)
                ptr = (
                    _dummy_ptr(expected_dt)
                    if off_arr.size == 0
                    else int(off_arr.ctypes.data)
                )
                c_args.append(ptr)
            elif kind == 2:
                if cname in kwargs:
                    sz = int(kwargs[cname])
                else:
                    src_val = kwargs[src_name]
                    if ax_idx < 0:
                        if isinstance(src_val, Rows):
                            sz = max(0, int(src_val.offsets.shape[0]) - 1)
                        else:
                            sz = int(src_val.shape[0])
                    else:
                        sz = int(src_val.shape[ax_idx])
                c_args.append(ctype(sz))
            elif kind == 4:
                if cname in kwargs:
                    st_val = int(kwargs[cname])
                else:
                    src_val = kwargs[src_name]
                    arr_s = src_val.values if isinstance(src_val, Rows) else src_val
                    # Contiguous element stride along axis ``ax_idx`` (coerced
                    # inputs are always C-contiguous when passed to C).
                    st_val = int(math.prod(arr_s.shape[ax_idx + 1 :]))
                c_args.append(ctype(st_val))
            else:
                scalar_val = kwargs[src_name]
                if expected_dt.kind in ("i", "u"):
                    c_args.append(ctype(int(scalar_val)))
                elif expected_dt.kind == "b":
                    c_args.append(ctype(bool(scalar_val)))
                else:
                    c_args.append(ctype(float(scalar_val)))

        self._c_fn(*c_args)
        self.call_count += 1


def compile_native_c_schedule(
    sched: Schedule,
    *,
    native: bool = True,
    openmp: bool = True,
    contract: bool | None = None,
    explicit_cc: str | None = None,
) -> NativeCKernel:
    """Compile a checked Loopty ``target='c'`` :class:`~loopty.Schedule` to ``.so``.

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
    if sched.target != "c":
        sched = sched.retarget("c")
    ok, reason = sched.buildable
    if not ok:
        raise RuntimeError(f"Loopty C schedule is not buildable: {reason}")

    caps = probe_c_compiler(explicit_cc)
    if caps is None:
        raise NativeCUnavailableError(
            "No working C99 compiler found for backend='loopty-c'; "
            "install gcc/clang "
            "or set VOLUMENTIAL_CC/CC, or fall back to backend='opencl'."
        )

    c_source = emit_code(sched)
    func_name, c_params = _parse_c_entrypoint(c_source)

    # Determine whether Loopty explicitly forbade FMA contraction (exact outputs).
    sched_opts = tuple(
        getattr(
            getattr(
                getattr(sched.kernel, "default_entrypoint", None), "options", None
            ),
            "build_options",
            (),
        )
        or ()
    )
    allow_contract = (
        ("-ffp-contract=off" not in sched_opts)
        if contract is None
        else bool(contract)
    )
    uses_omp = bool(openmp and caps.supports_openmp and "#pragma omp" in c_source)

    flags: list[str] = [
        "-std=c99",
        "-O3",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-shared",
        "-fPIC",
    ]
    if native and caps.supports_march_native:
        flags.append("-march=native")
    if uses_omp:
        flags.append("-fopenmp")
    if caps.supports_fp_contract:
        flags.append("-ffp-contract=fast" if allow_contract else "-ffp-contract=off")
    if caps.supports_cx_limited_range:
        flags.append("-fcx-limited-range")
    flags_tuple = tuple(flags)

    source_hash = hashlib.sha256(c_source.encode("utf-8")).hexdigest()[:24]
    cache_key = _CompiledCacheKey(
        source_hash=source_hash,
        compiler=caps.compiler,
        version_tag=caps.version_tag,
        flags=flags_tuple,
        machine=caps.machine,
    )
    with _CACHE_LOCK:
        cached = _COMPILED_BY_KEY.get(cache_key)
    if cached is not None:
        return cached

    cpu_tag = (
        _host_cpu_fingerprint()
        if (native and caps.supports_march_native)
        else "generic"
    )
    key_blob = (
        f"{source_hash}|{caps.compiler}|{caps.version_tag}|"
        f"{' '.join(flags_tuple)}|{caps.machine}|{cpu_tag}"
    )
    full_key_hash = hashlib.sha256(key_blob.encode()).hexdigest()[:24]
    safe_prefix = re.sub(r"[^A-Za-z0-9_]+", "_", func_name)[:48]
    cdir = native_c_cache_dir()
    so_path = cdir / f"{safe_prefix}_{full_key_hash}.so"

    if not so_path.exists():
        uniq = f"{os.getpid()}_{threading.get_ident()}"
        c_tmp = cdir / f"{safe_prefix}_{full_key_hash}.{uniq}.c"
        so_tmp = cdir / f"{safe_prefix}_{full_key_hash}.{uniq}.so"
        try:
            c_tmp.write_text(c_source, encoding="utf-8")
            cmd = [
                caps.compiler,
                *flags_tuple,
                str(c_tmp),
                "-o",
                str(so_tmp),
                "-lm",
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Native-C compilation failed for {func_name!r} "
                    f"with {' '.join(cmd)}:\n{proc.stderr}"
                )
            os.replace(so_tmp, so_path)
        finally:
            for p in (c_tmp, so_tmp):
                with contextlib.suppress(OSError):
                    if p.exists():
                        p.unlink()

    lib = ctypes.CDLL(str(so_path))
    c_fn = getattr(lib, func_name)
    c_fn.restype = None
    c_fn.argtypes = [
        ctypes.c_void_p if p.is_pointer else _NUMPY_TO_CTYPES[p.dtype]
        for p in c_params
    ]

    size_sources, offset_to_ragged, term_param_names = _build_size_and_ragged_maps(
        sched, c_params
    )
    kernel_obj = NativeCKernel(
        name=func_name,
        c_source=c_source,
        so_path=so_path,
        compile_flags=flags_tuple,
        c_params=c_params,
        size_sources=size_sources,
        offset_to_ragged_param=offset_to_ragged,
        term_param_names=term_param_names,
        lib=lib,
        c_fn=c_fn,
    )
    with _CACHE_LOCK:
        _COMPILED_BY_KEY[cache_key] = kernel_obj
    return kernel_obj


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
    sched = contract_axis_native_c_schedule(
        np.dtype(x_dt_str),
        np.dtype(mat_dt_str),
        np.dtype(out_dt_str),
        take_real=take_real,
        accumulate=accumulate,
        simd_inner=simd_inner,
    )
    return compile_native_c_schedule(sched)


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
    k = gather_boxes_kernel.specialize(T_any=np.dtype(val_dt_str))
    sched = Schedule(k, target="c").parallel(k.out.i)
    if not _is_complex_dtype(np.dtype(val_dt_str)):
        sched = sched.simd(k.out.s)
    return compile_native_c_schedule(sched.with_host_isa())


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
    k = scatter_boxes_kernel.specialize(
        T_any=np.dtype(val_dt_str), accumulate=bool(accumulate)
    )
    sched = Schedule(k, target="c").parallel(k.i)
    if not _is_complex_dtype(np.dtype(val_dt_str)):
        sched = sched.simd(k.s)
    return compile_native_c_schedule(sched.with_host_isa())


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
    sched = Schedule(k, target="c").parallel(k.out.leaf).with_host_isa()
    return compile_native_c_schedule(sched)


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
    sched = Schedule(k, target="c").parallel(k.leaf).with_host_isa()
    return compile_native_c_schedule(sched)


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
    sched = Schedule(k, target="c").parallel(k.out_bits.b).with_host_isa()
    return compile_native_c_schedule(sched)


@lru_cache(maxsize=8)
def _per_box_unpack_fp16_native_c_kernel(accumulate: bool) -> NativeCKernel:
    k = per_box_unpack_fp16_kernel.specialize(accumulate=bool(accumulate))
    sched = Schedule(k, target="c").parallel(k.y.b).with_host_isa()
    return compile_native_c_schedule(sched)


@lru_cache(maxsize=8)
def _gather_unpack_fp16_boxes_native_c_kernel(accumulate: bool) -> NativeCKernel:
    k = gather_unpack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    sched = Schedule(k, target="c").parallel(k.y.i).with_host_isa()
    return compile_native_c_schedule(sched)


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
            raise ValueError(
                f"out shape {out_arr.shape} != expected {b_arr.shape}"
            )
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
    sched = Schedule(k, target="c").parallel(k.out.i).with_host_isa()
    return compile_native_c_schedule(sched)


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
    sched = Schedule(k, target="c").parallel(k.dst.j).with_host_isa()
    return compile_native_c_schedule(sched)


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


class HostScratchPool:
    """Reusable host scratch buffer pool avoiding ``mmap`` / page-fault churn.

    Each named *slot* owns a 64-byte-aligned byte buffer that grows
    monotonically on demand and is re-viewed as any contiguous shape/dtype on
    subsequent calls, eliminating per-solve Linux ``mmap``/``munmap`` minor
    page faults across OpenMP worker threads.
    """

    def __init__(self) -> None:
        self._bufs: dict[str, np.ndarray] = {}

    def get(
        self,
        slot: str,
        shape: tuple[int, ...],
        dtype: Any,
    ) -> np.ndarray:
        """Return a C-contiguous view of *slot* with *shape* and *dtype*."""
        dt = np.dtype(dtype)
        n_elems = int(math.prod(shape))
        nbytes = n_elems * dt.itemsize
        if nbytes == 0:
            return np.empty(shape, dtype=dt)
        raw = self._bufs.get(slot)
        if raw is None or raw.nbytes < nbytes:
            # Allocate with 64-byte headroom so returned view is AVX-512 aligned.
            backing = np.empty(nbytes + 64, dtype=np.uint8)
            offset = (-int(backing.ctypes.data)) & 63
            raw = backing[offset : offset + nbytes]
            self._bufs[slot] = raw
        return raw[:nbytes].view(dt).reshape(shape)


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
    sched = Schedule(k, target="c").parallel(k.out.i).with_host_isa()
    return compile_native_c_schedule(sched)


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
    sched = Schedule(k, target="c").parallel(k.out.i).with_host_isa()
    return compile_native_c_schedule(sched)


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
