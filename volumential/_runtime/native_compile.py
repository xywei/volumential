# SPDX-License-Identifier: MIT
"""Layer-0 private ``0o700`` native cache, ISA fingerprint, and AOT bridge."""

from __future__ import annotations

import os
import platform
import stat
import struct
import tempfile
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from volumential._runtime.host import _host_cpu_flags


_CURATED_SIMD_FEATURES: frozenset[str] = frozenset({
    "asimd", "avx", "avx2", "avx512dq", "avx512f",
    "avx512vl", "fma", "neon", "sse4_2",
})


def _current_uid() -> int | None:
    fn = getattr(os, "getuid", None)
    return int(fn()) if fn is not None else None


@lru_cache(maxsize=4)
def cpu_isa_fingerprint(*, include_all_flags: bool = False) -> str:
    """Return a neutral CPU ISA fingerprint for ``-march=native`` cache keys."""
    parts = [
        platform.system() or "unknown",
        platform.machine() or "unknown",
        f"ptr{struct.calcsize('P')}",
    ]
    if flags := _host_cpu_flags():
        kept = sorted(
            flags if include_all_flags else (flags & _CURATED_SIMD_FEATURES)
        )
        parts.append(",".join(kept))
    return "|".join(parts)


def is_trusted_cache_dir(path: Path, uid: int | None = None) -> bool:
    """Return ``True`` iff *path* is a real user-owned ``0o700`` directory."""
    uid = _current_uid() if uid is None else uid

    def _ok(st: os.stat_result) -> bool:
        return (
            stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode)
            and (uid is None or st.st_uid == uid)
        )

    try:
        st = os.lstat(path)
        if not _ok(st):
            return False
        if (st.st_mode & 0o077) != 0:
            os.chmod(path, 0o700)
            st = os.lstat(path)
            return _ok(st) and (st.st_mode & 0o077) == 0
    except OSError:
        return False
    return True


def private_native_cache_dir(
    namespace: str, *,
    cache_env_vars: Sequence[str] = ("VOLUMENTIAL_NATIVE_C_CACHE_DIR",),
    prefer_home_cache: bool = False,
) -> Path:
    """Return a validated user-private ``0o700`` cache directory for *namespace*."""
    uid = _current_uid()
    uid_tag = 0 if uid is None else uid
    for env_var in cache_env_vars:
        if override := os.environ.get(env_var):
            target = Path(override) / namespace
            if target.is_symlink():
                raise PermissionError(f"Refusing symlinked cache dir: {target}")
            target.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not is_trusted_cache_dir(target, uid):
                raise PermissionError(
                    f"Cache directory {target} failed ownership/mode check"
                )
            return target

    cands: list[Path] = []
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        cands.append(Path(xdg) / "volumential" / namespace)
    elif prefer_home_cache:
        cands.append(Path.home() / ".cache" / "volumential" / namespace)
    cands.append(Path(tempfile.gettempdir()) / f"volumential_{namespace}_{uid_tag}")
    for cand in cands:
        try:
            if not cand.is_symlink():
                cand.mkdir(parents=True, exist_ok=True, mode=0o700)
                if is_trusted_cache_dir(cand, uid):
                    return cand
        except OSError:
            continue

    fallback = Path(tempfile.mkdtemp(prefix=f"volumential_{namespace}_{uid_tag}_"))
    if not is_trusted_cache_dir(fallback, uid):
        raise PermissionError(f"Unable to create trusted cache dir for {namespace}")
    return fallback


def compile_external_c_aot_library(
    name: str, c_source: str, functions: Sequence[Any], *,
    output_dir: str | Path | None = None, target: str = "native",
    includes: Sequence[str] = (), extra_cflags: Sequence[str] = (),
    link_libs: Sequence[str] = ("m",), openmp: bool = True, opt_level: int = 3,
    march_native: bool = True, build_static: bool = False, description: str = "",
) -> Any:
    """Bridge pure algorithmic C99 helpers to :mod:`volumential._native`."""
    from volumential._native.builder import build_external_c_aot_library

    return build_external_c_aot_library(
        name, c_source, functions, output_dir=output_dir,
        target=target,  # type: ignore[arg-type]
        includes=includes, extra_cflags=extra_cflags, link_libs=link_libs,
        openmp=openmp, opt_level=opt_level, march_native=march_native,
        build_static=build_static, description=description,
    )


def load_verified_aot_library(
    so_path: str | Path, *, manifest_path: str | Path | None = None,
    verify_sha256: bool = True,
) -> Any:
    """Load a precompiled Loopty AOT shared library with SHA-256 verification."""
    from loopty.backends.aot import AOTLibrary

    from volumential._native.builder import verify_bundle_manifest

    lib_path = Path(so_path)
    m_path = (
        Path(manifest_path) if manifest_path else lib_path.parent / "manifest.json"
    )
    if verify_sha256:
        verify_bundle_manifest(m_path)
    return AOTLibrary.load(
        lib_path, manifest_path=m_path, verify_sha256=verify_sha256
    )


__all__ = [
    "compile_external_c_aot_library", "cpu_isa_fingerprint",
    "is_trusted_cache_dir", "load_verified_aot_library", "private_native_cache_dir",
]
