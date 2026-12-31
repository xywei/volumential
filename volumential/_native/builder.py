# SPDX-License-Identifier: MIT
"""Dual-mode precompiled and on-demand ``loopty.aot`` builder and loader."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal


try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    _fcntl = None  # type: ignore[assignment]

from volumential._native.registry import get_aot_kernel_group
from volumential._runtime.native_compile import private_native_cache_dir


AOTTarget = Literal["native", "c", "wasm"]
_SHARED_LIB_SUFFIX = (
    ".dylib" if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

def _normalize_target(target: str) -> Literal["c", "wasm"]:
    """Normalize user target aliases (``'native'`` -> ``'c'``)."""
    low = str(target).strip().lower()
    if low in ("native", "c", "wasm"):
        return "c" if low != "wasm" else "wasm"
    raise ValueError(f"Unsupported AOT target {target!r}")

def default_aot_output_dir(
    bundle: str = "core", *, target: AOTTarget = "native"
) -> Path:
    """Return the default trusted ``0o700`` output directory for an AOT bundle."""
    nt = _normalize_target(target)
    if ov := os.environ.get("VOLUMENTIAL_AOT_DIR"):
        base = Path(ov) / f"{bundle}_{nt}"
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        return base
    return private_native_cache_dir(f"aot_{bundle}_{nt}")

def _resolve_out(
    out_dir: str | Path | None, tag: str, target: AOTTarget
) -> tuple[Literal["c", "wasm"], Path, bool]:
    """Normalize *target* and resolve output directory."""
    nt = _normalize_target(target)
    out = Path(out_dir) if out_dir else default_aot_output_dir(tag, target=nt)
    return nt, out, nt == "c"

def verify_bundle_manifest(manifest_path: str | Path) -> dict[str, str]:
    """Verify SHA-256 digests of every artifact recorded in *manifest_path*."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"AOT manifest not found: {mp}")
    arts = json.loads(mp.read_text(encoding="utf-8")).get("artifacts")
    if not isinstance(arts, Mapping) or not arts:
        raise ValueError(f"AOT manifest {mp} contains no artifacts map")
    ver: dict[str, str] = {}
    for fname, exp in arts.items():
        fp = mp.parent / str(fname)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing artifact {fp} in {mp}")
        with fp.open("rb") as fh:
            act = hashlib.file_digest(fh, "sha256").hexdigest()
        if act != str(exp):
            raise ValueError(f"SHA-256 mismatch for {fname!r} in {mp}")
        ver[str(fname)] = act
    return ver

def build_native_bundle(
    bundle: str = "core", *, output_dir: str | Path | None = None,
    target: AOTTarget = "native", name: str | None = None, openmp: bool = True,
    opt_level: int = 3, march_native: bool = True,
    verify_readback: bool | Literal["strict"] = True, build_static: bool = False,
    external_modules: Sequence[Any] = (), extra_flags: Sequence[str] = (),
    require_wasm_binary: bool = False,
) -> Any:
    """Compile a registered Volumential AOT bundle via ``loopty.backends.aot``."""
    from loopty.backends.aot import build_library

    nt, out, is_c = _resolve_out(output_dir, bundle, target)
    spec = get_aot_kernel_group(bundle)
    exts = (tuple(spec.build_external_modules(nt))
            if spec.build_external_modules else ())
    return build_library(
        spec.build_kernels(nt), out,
        name=f"volumential_{spec.name}" if name is None else str(name),
        target=nt, openmp=openmp and is_c, opt_level=opt_level,
        march_native=march_native and is_c, verify_readback=verify_readback,
        build_shared=is_c, build_static=build_static,
        external_modules=(*exts, *external_modules),
        extra_flags=extra_flags, require_wasm_binary=require_wasm_binary,
    )

@contextlib.contextmanager
def _interprocess_aot_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive inter-process file lock for *lock_path*."""
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _fcntl is not None:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            yield
        finally:
            _fcntl.flock(fd, _fcntl.LOCK_UN)
            os.close(fd)
    else:
        try:
            from filelock import FileLock
        except ImportError:  # pragma: no cover
            yield
        else:
            with FileLock(str(lock_path)):
                yield

def atomic_build_and_load_aot_library(
    out_dir: str | Path, lib_name: str, build_into: Callable[[Path], Any],
    *, auto_build: bool = True, verify_sha256: bool = True,
) -> Any:
    """Atomically build (if missing/stale) and load an AOT shared library."""
    from loopty.backends.aot import AOTLibrary

    tdir = Path(out_dir)
    so_p, mp = tdir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}", tdir / "manifest.json"
    lkw = {"manifest_path": mp, "verify_sha256": verify_sha256}
    def _try_load() -> Any | None:
        if not (so_p.is_file() and mp.is_file()):
            return None
        try:
            if verify_sha256:
                verify_bundle_manifest(mp)
            return AOTLibrary.load(so_p, **lkw)
        except Exception:
            return None
    if (loaded := _try_load()) is not None:
        return loaded
    if not auto_build:
        if verify_sha256 and mp.is_file() and so_p.is_file():
            verify_bundle_manifest(mp)
        raise FileNotFoundError(f"Precompiled AOT {lib_name!r} not in {tdir}")
    with _interprocess_aot_lock(tdir.parent / f".{tdir.name}.aot.lock"):
        if (loaded := _try_load()) is not None:
            return loaded
        tdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        tag = f".{tdir.name}.stage.{os.getpid()}.{threading.get_ident()}"
        sdir = tdir.parent / tag
        shutil.rmtree(sdir, ignore_errors=True)
        sdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            art = build_into(sdir)
            sman = Path(art.manifest_path)
            if not art.shared_lib_path or not Path(art.shared_lib_path).is_file():
                raise RuntimeError(f"AOT build for {lib_name!r} produced no .so")
            verify_bundle_manifest(sman)
            for item in sorted(sdir.iterdir()):
                if item.name != "manifest.json" and item.is_file():
                    os.replace(item, tdir / item.name)
            os.replace(sman, mp)
        finally:
            shutil.rmtree(sdir, ignore_errors=True)
        return AOTLibrary.load(so_p, **lkw)

def load_native_bundle(
    bundle: str = "core", *, output_dir: str | Path | None = None,
    name: str | None = None, auto_build: bool = True, verify_sha256: bool = True,
    **build_kwargs: Any,
) -> Any:
    """Load a precompiled native AOT bundle, building on demand if missing."""
    _, out, _ = _resolve_out(output_dir, bundle, "native")
    ln = str(name or f"volumential_{get_aot_kernel_group(bundle).name}")
    return atomic_build_and_load_aot_library(
        out, ln,
        lambda sd: build_native_bundle(
            bundle, output_dir=sd, target="native", name=ln, **build_kwargs
        ),
        auto_build=auto_build, verify_sha256=verify_sha256,
    )

def build_external_c_aot_library(
    name: str, c_source: str, functions: Sequence[Any], *,
    output_dir: str | Path | None = None, target: AOTTarget = "native",
    includes: Sequence[str] = (), extra_cflags: Sequence[str] = (),
    link_libs: Sequence[str] = ("m",), openmp: bool = True, opt_level: int = 3,
    march_native: bool = True, build_static: bool = False, description: str = "",
) -> Any:
    """Compile a pure algorithmic C99 helper via ``AOTExternalCModule``."""
    from loopty.backends import aot

    nt, out, is_c = _resolve_out(output_dir, f"ext_{name}", target)
    ext = aot.AOTExternalCModule(
        name=name, c_source=c_source,
        functions=tuple(f if isinstance(f, aot.AOTExternalCFunc)
                        else aot.AOTExternalCFunc(**f) for f in functions),
        includes=tuple(includes), extra_cflags=tuple(extra_cflags),
        link_libs=tuple(link_libs), description=description,
    )
    return aot.build_library(
        (), out, name=name, target=nt, openmp=openmp and is_c, opt_level=opt_level,
        march_native=march_native and is_c, build_shared=is_c,
        build_static=build_static, external_modules=(ext,),
    )

__all__ = [
    "AOTTarget", "atomic_build_and_load_aot_library",
    "build_external_c_aot_library", "build_native_bundle",
    "default_aot_output_dir", "load_native_bundle", "verify_bundle_manifest",
]
