# SPDX-License-Identifier: MIT
"""Audited C99+OpenMP compiler cache and ``ctypes`` loader for Layer-0 runtime.

Consolidates shared compiler probing, neutral CPU ISA fingerprinting,
private ``0o700`` disk caching with symlink/ownership verification, atomic
temporary-file compilation, and ``ctypes`` pointer helpers into a single
Layer-0 module.

Contains zero FMM, DMK, tree, kernel, or near-field table logic.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import platform
import shutil
import stat
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


#: Default environment variables checked when locating a C99 compiler.
DEFAULT_CC_ENV_VARS: tuple[str, ...] = ("VOLUMENTIAL_CC", "CC")

#: Default fallback flag sets for ``-O3`` C99 + OpenMP + native ISA builds.
DEFAULT_OPENMP_FAST_FLAGS: tuple[tuple[str, ...], ...] = (
    (
        "-O3",
        "-std=c99",
        "-fPIC",
        "-march=native",
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fopenmp",
    ),
    (
        "-O3",
        "-std=c99",
        "-fPIC",
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fopenmp",
    ),
    (
        "-O3",
        "-std=c99",
        "-fPIC",
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-fno-trapping-math",
    ),
)

#: Flag sets matching ``-O3 -std=c99 -fopenmp -march=native -funroll-loops``.
DEFAULT_OPENMP_UNROLL_FLAGS: tuple[tuple[str, ...], ...] = (
    (
        "-O3",
        "-std=c99",
        "-fPIC",
        "-fopenmp",
        "-march=native",
        "-funroll-loops",
    ),
    ("-O3", "-std=c99", "-fPIC", "-fopenmp"),
    ("-O3", "-std=c99", "-fPIC"),
)

_CURATED_SIMD_FEATURES: frozenset[str] = frozenset(
    {
        "asimd",
        "avx",
        "avx2",
        "avx512dq",
        "avx512f",
        "avx512vl",
        "fma",
        "neon",
        "sse4_2",
    }
)

_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, ...], tuple[bool, str | None, bool, bool]] = {}


def as_f64_ptr(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_double)`` for *arr*, or ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def as_i32_ptr(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_int32)`` for *arr*, or ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def as_i64_ptr(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_int64)`` for *arr*, or ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def as_u8_ptr(arr: np.ndarray | None) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_uint8)`` for *arr*, or ``None``."""
    if arr is None:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


@lru_cache(maxsize=4)
def cpu_isa_fingerprint(*, include_all_flags: bool = False) -> str:
    """Return a neutral CPU ISA fingerprint for ``-march=native`` cache keys.

    Never reads hostnames, CPU model names, or user identifiers; captures only
    OS family, machine architecture, pointer width, and ISA feature tokens.
    """
    parts = [
        platform.system() or "unknown",
        platform.machine() or "unknown",
        f"ptr{ctypes.sizeof(ctypes.c_void_p)}",
    ]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        with contextlib.suppress(OSError):
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                lower = line.lower()
                if lower.startswith(("flags", "features")):
                    _, _, rhs = line.partition(":")
                    tokens = set(rhs.strip().split())
                    if include_all_flags:
                        kept = sorted(tokens)
                    else:
                        kept = sorted(tokens & _CURATED_SIMD_FEATURES)
                    parts.append(",".join(kept))
                    break
    return "|".join(parts)


def find_c99_compiler(
    env_vars: Sequence[str] = DEFAULT_CC_ENV_VARS,
) -> str | None:
    """Locate an available C99 compiler via environment overrides or ``PATH``."""
    for env_var in env_vars:
        val = os.environ.get(env_var)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for candidate in ("gcc", "clang", "cc"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


@lru_cache(maxsize=16)
def compiler_version_banner(cc_path: str) -> str:
    """Return the first line of ``cc --version`` (or executable basename)."""
    try:
        out = subprocess.check_output(
            [cc_path, "--version"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        lines = out.splitlines()
        return lines[0] if lines else Path(cc_path).name
    except (OSError, subprocess.SubprocessError):
        return Path(cc_path).name


def probe_c99_compiler(
    env_vars: Sequence[str] = DEFAULT_CC_ENV_VARS,
) -> tuple[bool, str | None, bool, bool]:
    """Probe and cache ``(available, cc_path, has_openmp, has_march_native)``."""
    key = tuple(env_vars)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get(key)
        if cached is not None:
            return cached
        cc_path = find_c99_compiler(key)
        if cc_path is None:
            result = (False, None, False, False)
            _PROBE_CACHE[key] = result
            return result

        shared_flag = (
            "-dynamiclib" if platform.system() == "Darwin" else "-shared"
        )
        has_omp = False
        has_native = False
        with tempfile.TemporaryDirectory() as tmp_dir:
            src_base = Path(tmp_dir) / "probe.c"
            out_so = Path(tmp_dir) / "probe.so"
            src_base.write_text("int f(void) { return 1; }\n", encoding="utf-8")
            proc_base = subprocess.run(
                [
                    cc_path,
                    "-O3",
                    "-std=c99",
                    "-fPIC",
                    shared_flag,
                    str(src_base),
                    "-o",
                    str(out_so),
                ],
                check=False,
                capture_output=True,
            )
            if proc_base.returncode != 0:
                result = (False, None, False, False)
                _PROBE_CACHE[key] = result
                return result

            proc_native = subprocess.run(
                [
                    cc_path,
                    "-O3",
                    "-std=c99",
                    "-fPIC",
                    shared_flag,
                    "-march=native",
                    str(src_base),
                    "-o",
                    str(out_so),
                ],
                check=False,
                capture_output=True,
            )
            has_native = proc_native.returncode == 0

            src_omp = Path(tmp_dir) / "probe_omp.c"
            src_omp.write_text(
                "#include <omp.h>\n"
                "int f(void) { return omp_get_max_threads(); }\n",
                encoding="utf-8",
            )
            proc_omp = subprocess.run(
                [
                    cc_path,
                    "-O3",
                    "-std=c99",
                    "-fPIC",
                    shared_flag,
                    "-fopenmp",
                    str(src_omp),
                    "-o",
                    str(out_so),
                ],
                check=False,
                capture_output=True,
            )
            has_omp = proc_omp.returncode == 0

        result = (True, cc_path, has_omp, has_native)
        _PROBE_CACHE[key] = result
        return result


def is_trusted_cache_dir(path: Path, uid: int | None = None) -> bool:
    """Return ``True`` iff *path* is a real user-owned ``0o700`` directory."""
    if uid is None:
        getuid_fn: Callable[[], int] | None = getattr(os, "getuid", None)
        uid = int(getuid_fn()) if getuid_fn is not None else None
    try:
        st_info = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st_info.st_mode) or stat.S_ISLNK(st_info.st_mode):
        return False
    if uid is not None and st_info.st_uid != uid:
        return False
    if (st_info.st_mode & 0o077) != 0:
        try:
            os.chmod(path, 0o700)
            st_info = os.lstat(path)
        except OSError:
            return False
        if (
            not stat.S_ISDIR(st_info.st_mode)
            or stat.S_ISLNK(st_info.st_mode)
            or (uid is not None and st_info.st_uid != uid)
            or (st_info.st_mode & 0o077) != 0
        ):
            return False
    return True


def is_trusted_shared_lib(path: Path, uid: int | None = None) -> bool:
    """Return ``True`` iff *path* is a regular user-owned non-writable library."""
    if uid is None:
        getuid_fn: Callable[[], int] | None = getattr(os, "getuid", None)
        uid = int(getuid_fn()) if getuid_fn is not None else None
    try:
        st_info = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st_info.st_mode) or stat.S_ISLNK(st_info.st_mode):
        return False
    if uid is not None and st_info.st_uid != uid:
        return False
    return (st_info.st_mode & 0o022) == 0


def private_native_cache_dir(
    namespace: str,
    *,
    cache_env_vars: Sequence[str] = ("VOLUMENTIAL_NATIVE_C_CACHE_DIR",),
    prefer_home_cache: bool = False,
) -> Path:
    """Return a validated user-private ``0o700`` cache directory for *namespace*.

    Refuses symlinked or foreign-owned directories and falls back to a fresh
    ``0o700`` temporary directory if the default path is unusable.
    """
    getuid_fn: Callable[[], int] | None = getattr(os, "getuid", None)
    uid: int | None = int(getuid_fn()) if getuid_fn is not None else None
    uid_tag = 0 if uid is None else uid

    for env_var in cache_env_vars:
        override = os.environ.get(env_var)
        if override:
            target = Path(override) / namespace
            if target.is_symlink():
                raise PermissionError(
                    f"Refusing to use symlinked cache directory: {target}"
                )
            target.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not is_trusted_cache_dir(target, uid):
                raise PermissionError(
                    f"Cache directory {target} failed ownership/mode check"
                )
            return target

    candidates: list[Path] = []
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        candidates.append(Path(xdg) / "volumential" / namespace)
    elif prefer_home_cache:
        candidates.append(Path.home() / ".cache" / "volumential" / namespace)
    candidates.append(
        Path(tempfile.gettempdir()) / f"volumential_{namespace}_{uid_tag}"
    )

    for cand in candidates:
        try:
            if cand.is_symlink():
                continue
            cand.mkdir(parents=True, exist_ok=True, mode=0o700)
            if is_trusted_cache_dir(cand, uid):
                return cand
        except OSError:
            continue

    fallback = Path(tempfile.mkdtemp(prefix=f"volumential_{namespace}_{uid_tag}_"))
    if not is_trusted_cache_dir(fallback, uid):
        raise PermissionError(
            f"Unable to create trusted cache directory for {namespace}"
        )
    return fallback


@dataclass(frozen=True)
class NativeLibraryInfo:
    """Metadata describing a compiled and loaded native C99 shared library."""

    so_path: Path
    compiler: str
    compiler_name: str
    flags: tuple[str, ...]
    has_openmp: bool
    has_march_native: bool


def compile_and_load_c99_library(
    source: str,
    *,
    lib_prefix: str,
    cache_namespace: str,
    bind_signatures: Callable[[ctypes.CDLL], Any] | None = None,
    post_load: Callable[[ctypes.CDLL], Any] | None = None,
    flag_candidates: Sequence[Sequence[str]] = DEFAULT_OPENMP_FAST_FLAGS,
    extra_link_flags: Sequence[str] = ("-lm",),
    cc_env_vars: Sequence[str] = DEFAULT_CC_ENV_VARS,
    cache_env_vars: Sequence[str] = ("VOLUMENTIAL_NATIVE_C_CACHE_DIR",),
    prefer_home_cache: bool = False,
    raise_on_error: bool = False,
    timeout_s: float = 120.0,
) -> tuple[ctypes.CDLL, NativeLibraryInfo] | None:
    """Compile (with SHA-256 ``0o700`` disk caching) and load a C99 shared library.

    Parameters
    ----------
    source:
        Complete C99 source text to compile into a shared library.
    lib_prefix:
        Filename prefix for the cached shared library (e.g. ``'libwideband_h2d'``).
    cache_namespace:
        Subdirectory namespace under the private native cache root.
    bind_signatures:
        Optional callback ``(lib) -> None`` attaching ``argtypes``/``restype``.
    post_load:
        Optional callback ``(lib) -> None`` invoked once after binding signatures
        (e.g., to initialize static lookup tables inside the shared library).
    flag_candidates:
        Ordered sequence of compiler flag tuples tried from fastest to safest.
    extra_link_flags:
        Link flags appended after the output path (default ``('-lm',)``).
    cc_env_vars:
        Environment variables checked before ``PATH`` when resolving the compiler.
    cache_env_vars:
        Environment variables overriding the private disk cache root.
    prefer_home_cache:
        When ``True``, prefer ``~/.cache/volumential/<namespace>`` over ``/tmp``.
    raise_on_error:
        When ``True``, raise :class:`RuntimeError` if compilation or loading fails;
        otherwise return ``None``.
    timeout_s:
        Subprocess compilation timeout in seconds.

    Returns
    -------
    tuple[ctypes.CDLL, NativeLibraryInfo] | None
        Loaded library handle and build metadata, or ``None`` when unavailable
        and ``raise_on_error`` is ``False``.
    """
    cc_path = find_c99_compiler(cc_env_vars)
    if cc_path is None:
        if raise_on_error:
            raise RuntimeError(
                f"No working C99 compiler found for {cache_namespace}"
            )
        return None

    try:
        cache_dir = private_native_cache_dir(
            cache_namespace,
            cache_env_vars=cache_env_vars,
            prefer_home_cache=prefer_home_cache,
        )
    except OSError as exc:
        if raise_on_error:
            raise RuntimeError(
                f"Failed to prepare native cache dir for {cache_namespace}: {exc}"
            ) from exc
        return None

    getuid_fn: Callable[[], int] | None = getattr(os, "getuid", None)
    uid: int | None = int(getuid_fn()) if getuid_fn is not None else None
    is_darwin = platform.system() == "Darwin"
    shared_flag = "-dynamiclib" if is_darwin else "-shared"
    ext = ".dylib" if is_darwin else ".so"
    ver_banner = compiler_version_banner(cc_path)
    isa_fp = cpu_isa_fingerprint()
    last_stderr = ""

    for raw_flags in flag_candidates:
        flags_list = list(raw_flags)
        if "-shared" not in flags_list and "-dynamiclib" not in flags_list:
            flags_list.append(shared_flag)
        flags_tuple = tuple(flags_list)
        has_omp = "-fopenmp" in flags_tuple
        has_native = "-march=native" in flags_tuple

        isa_key = isa_fp if has_native else "generic"
        key_text = f"{ver_banner}|{isa_key}|{' '.join(flags_tuple)}|{source}"
        digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()[:24]
        so_path = cache_dir / f"{lib_prefix}_{digest}{ext}"

        if not is_trusted_shared_lib(so_path, uid):
            if so_path.exists() or so_path.is_symlink():
                continue
            fd_c, tmp_c_str = tempfile.mkstemp(
                prefix=f"{lib_prefix}_", suffix=".c", dir=str(cache_dir)
            )
            fd_so, tmp_so_str = tempfile.mkstemp(
                prefix=f"{lib_prefix}_", suffix=ext, dir=str(cache_dir)
            )
            os.close(fd_so)
            tmp_c = Path(tmp_c_str)
            tmp_so = Path(tmp_so_str)
            try:
                with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                    fh.write(source)
                cmd = [
                    cc_path,
                    *flags_tuple,
                    str(tmp_c),
                    "-o",
                    str(tmp_so),
                    *extra_link_flags,
                ]
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                if proc.returncode != 0 or not tmp_so.is_file():
                    last_stderr = proc.stderr
                    continue
                os.chmod(tmp_so, 0o700)
                os.replace(tmp_so, so_path)
            except (OSError, subprocess.SubprocessError) as exc:
                last_stderr = str(exc)
                continue
            finally:
                for p_rem in (tmp_c, tmp_so):
                    if p_rem.exists():
                        with contextlib.suppress(OSError):
                            p_rem.unlink()

        if not is_trusted_shared_lib(so_path, uid):
            continue
        try:
            lib = ctypes.CDLL(str(so_path))
            if bind_signatures is not None:
                bind_signatures(lib)
            if post_load is not None:
                post_load(lib)
            info = NativeLibraryInfo(
                so_path=so_path,
                compiler=cc_path,
                compiler_name=Path(cc_path).name,
                flags=flags_tuple,
                has_openmp=has_omp,
                has_march_native=has_native,
            )
            return lib, info
        except OSError as exc:
            last_stderr = str(exc)
            continue

    if raise_on_error:
        raise RuntimeError(
            f"Failed to compile/load C99 library for {cache_namespace}:\n"
            f"{last_stderr}"
        )
    return None


class CachedNativeLibrary:
    """Thread-safe lazy singleton loader for a module's embedded C99 library.

    Replaces duplicated per-module ``_C_LIB_LOCK`` / ``_C_LIB_STATE`` /
    compiler-probing / ``0o700`` cache boilerplate across FMM and BIE modules.
    """

    def __init__(
        self,
        source: str | Callable[[], str],
        *,
        lib_prefix: str,
        cache_namespace: str,
        bind_signatures: Callable[[ctypes.CDLL], Any] | None = None,
        post_load: Callable[[ctypes.CDLL], Any] | None = None,
        flag_candidates: Sequence[Sequence[str]] = DEFAULT_OPENMP_FAST_FLAGS,
        extra_link_flags: Sequence[str] = ("-lm",),
        cc_env_vars: Sequence[str] = DEFAULT_CC_ENV_VARS,
        cache_env_vars: Sequence[str] = ("VOLUMENTIAL_NATIVE_C_CACHE_DIR",),
        prefer_home_cache: bool = False,
        raise_on_error: bool = False,
        timeout_s: float = 120.0,
    ) -> None:
        self._source = source
        self._lib_prefix = lib_prefix
        self._cache_namespace = cache_namespace
        self._bind_signatures = bind_signatures
        self._post_load = post_load
        self._flag_candidates = tuple(tuple(f) for f in flag_candidates)
        self._extra_link_flags = tuple(extra_link_flags)
        self._cc_env_vars = tuple(cc_env_vars)
        self._cache_env_vars = tuple(cache_env_vars)
        self._prefer_home_cache = bool(prefer_home_cache)
        self._raise_on_error = bool(raise_on_error)
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._initialized = False
        self._lib: ctypes.CDLL | None = None
        self._info: NativeLibraryInfo | None = None

    def load(self) -> ctypes.CDLL | None:
        """Compile (on first call) and return the cached :class:`ctypes.CDLL`."""
        if self._initialized:
            if self._lib is None and self._raise_on_error:
                raise RuntimeError(
                    f"C99 library for {self._cache_namespace} is unavailable"
                )
            return self._lib
        with self._lock:
            if self._initialized:
                if self._lib is None and self._raise_on_error:
                    raise RuntimeError(
                        f"C99 library for {self._cache_namespace} is unavailable"
                    )
                return self._lib
            src_text = (
                self._source() if callable(self._source) else self._source
            )
            try:
                res = compile_and_load_c99_library(
                    src_text,
                    lib_prefix=self._lib_prefix,
                    cache_namespace=self._cache_namespace,
                    bind_signatures=self._bind_signatures,
                    post_load=self._post_load,
                    flag_candidates=self._flag_candidates,
                    extra_link_flags=self._extra_link_flags,
                    cc_env_vars=self._cc_env_vars,
                    cache_env_vars=self._cache_env_vars,
                    prefer_home_cache=self._prefer_home_cache,
                    raise_on_error=self._raise_on_error,
                    timeout_s=self._timeout_s,
                )
            except Exception:
                self._initialized = True
                self._lib = None
                self._info = None
                raise
            self._initialized = True
            if res is not None:
                self._lib, self._info = res
            return self._lib

    def require(self) -> ctypes.CDLL:
        """Return the loaded library handle or raise :class:`RuntimeError`."""
        lib = self.load()
        if lib is None:
            raise RuntimeError(
                f"No working C99 compiler found for {self._cache_namespace}"
            )
        return lib

    def is_available(self) -> bool:
        """Return ``True`` when the compiled shared library loads cleanly."""
        try:
            return self.load() is not None
        except RuntimeError:
            return False

    @property
    def info(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary describing build capabilities."""
        if not self._initialized:
            with contextlib.suppress(RuntimeError):
                self.load()
        if self._info is None:
            return {"available": False, "openmp": False, "flags": []}
        return {
            "available": True,
            "compiler": self._info.compiler_name,
            "openmp": self._info.has_openmp,
            "flags": list(self._info.flags),
        }

    def reset(self) -> None:
        """Clear the in-memory handle so the next call re-probes and reloads."""
        with self._lock:
            self._initialized = False
            self._lib = None
            self._info = None


def compile_external_c_aot_library(
    name: str,
    c_source: str,
    functions: Sequence[Any],
    *,
    output_dir: str | Path | None = None,
    target: str = "native",
    includes: Sequence[str] = (),
    extra_cflags: Sequence[str] = (),
    link_libs: Sequence[str] = ("m",),
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    build_static: bool = False,
    description: str = "",
) -> Any:
    """Bridge pure algorithmic C99 helpers to :mod:`volumential._native`.

    Compiles *c_source* as a :class:`~loopty.backends.aot.AOTExternalCModule`
    with SHA-256 ``manifest.json`` verification and honest
    ``"external-c-unverified"`` provenance.
    """
    from volumential._native.builder import build_external_c_aot_library

    return build_external_c_aot_library(
        name,
        c_source,
        functions,
        output_dir=output_dir,
        target=target,  # type: ignore[arg-type]
        includes=includes,
        extra_cflags=extra_cflags,
        link_libs=link_libs,
        openmp=openmp,
        opt_level=opt_level,
        march_native=march_native,
        build_static=build_static,
        description=description,
    )


def load_verified_aot_library(
    so_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    verify_sha256: bool = True,
) -> Any:
    """Load a precompiled Loopty AOT shared library with SHA-256 verification."""
    from loopty.backends.aot import AOTLibrary

    from volumential._native.builder import verify_bundle_manifest

    lib_path = Path(so_path)
    m_path = (
        Path(manifest_path)
        if manifest_path is not None
        else lib_path.parent / "manifest.json"
    )
    if verify_sha256:
        verify_bundle_manifest(m_path)
    return AOTLibrary.load(
        lib_path, manifest_path=m_path, verify_sha256=verify_sha256
    )
