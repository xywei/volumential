# SPDX-License-Identifier: MIT
"""Layer-0 private ``0o700`` native cache, ISA fingerprint, and AOT bridge.

Provides shared helpers for Layer-0 and higher-layer Loopty AOT bundles:

- :func:`cpu_isa_fingerprint`: neutral CPU ISA feature token for
  ``-march=native`` AOT cache keys (zero hostnames or user identifiers),
- :func:`is_trusted_cache_dir` and :func:`private_native_cache_dir`: validated
  user-owned ``0o700`` disk caching with symlink and ownership checks,
- :func:`compile_external_c_aot_library` and :func:`load_verified_aot_library`:
  thin bridges to :mod:`volumential._native.builder` and
  :class:`loopty.backends.aot.AOTLibrary` with SHA-256 ``manifest.json``
  verification.

Contains zero FMM, DMK, tree, kernel, near-field table, compiler-subprocess,
or ad-hoc dynamic-loader logic.
"""

from __future__ import annotations

import contextlib
import os
import platform
import stat
import struct
import tempfile
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any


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


def _current_uid() -> int | None:
    """Return the current POSIX user id, or ``None`` on non-POSIX platforms."""
    getuid_fn: Callable[[], int] | None = getattr(os, "getuid", None)
    return int(getuid_fn()) if getuid_fn is not None else None


@lru_cache(maxsize=4)
def cpu_isa_fingerprint(*, include_all_flags: bool = False) -> str:
    """Return a neutral CPU ISA fingerprint for ``-march=native`` cache keys.

    Never reads hostnames, CPU model names, or user identifiers; captures only
    OS family, machine architecture, pointer width, and ISA feature tokens.
    """
    parts = [
        platform.system() or "unknown",
        platform.machine() or "unknown",
        f"ptr{struct.calcsize('P')}",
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
                    kept = (
                        sorted(tokens)
                        if include_all_flags
                        else sorted(tokens & _CURATED_SIMD_FEATURES)
                    )
                    parts.append(",".join(kept))
                    break
    return "|".join(parts)


def is_trusted_cache_dir(path: Path, uid: int | None = None) -> bool:
    """Return ``True`` iff *path* is a real user-owned ``0o700`` directory."""
    if uid is None:
        uid = _current_uid()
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
    uid = _current_uid()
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


__all__ = [
    "compile_external_c_aot_library",
    "cpu_isa_fingerprint",
    "is_trusted_cache_dir",
    "load_verified_aot_library",
    "private_native_cache_dir",
]
