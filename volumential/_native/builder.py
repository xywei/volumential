# SPDX-License-Identifier: MIT
"""Dual-mode precompiled and on-demand ``loopty.aot`` builder and loader.

Imports :mod:`loopty.backends.aot` lazily so importing :mod:`volumential`
stays minimal and free of optional runtime dependencies.
"""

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

_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)


def _normalize_target(target: str) -> Literal["c", "wasm"]:
    """Normalize user target aliases (``'native'`` -> ``'c'``)."""
    low = str(target).strip().lower()
    if low in ("native", "c"):
        return "c"
    if low == "wasm":
        return "wasm"
    raise ValueError(
        f"Unsupported AOT target {target!r}; expected 'native', 'c', or 'wasm'"
    )


def _sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of *path*."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def default_aot_output_dir(
    bundle: str = "core",
    *,
    target: AOTTarget = "native",
) -> Path:
    """Return the default trusted ``0o700`` output directory for an AOT bundle."""
    norm_t = _normalize_target(target)
    override = os.environ.get("VOLUMENTIAL_AOT_DIR")
    if override:
        base = Path(override) / f"{bundle}_{norm_t}"
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        return base
    return private_native_cache_dir(f"aot_{bundle}_{norm_t}")


def verify_bundle_manifest(manifest_path: str | Path) -> dict[str, str]:
    """Verify SHA-256 digests of every artifact recorded in *manifest_path*.

    Parameters
    ----------
    manifest_path:
        Path to ``manifest.json`` produced by :func:`build_native_bundle` or
        :func:`loopty.backends.aot.build_library`.

    Returns
    -------
    dict[str, str]
        Mapping of verified artifact filenames to their SHA-256 hex digests.
    """
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"AOT manifest not found: {mpath}")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, Mapping) or not artifacts:
        raise ValueError(f"AOT manifest {mpath} contains no artifacts map")
    verified: dict[str, str] = {}
    for fname, expected in artifacts.items():
        fpath = mpath.parent / str(fname)
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Manifest {mpath} references missing artifact {fpath}"
            )
        actual = _sha256_file(fpath)
        if actual != str(expected):
            raise ValueError(
                f"SHA-256 mismatch for {fname!r} in {mpath}: "
                f"expected {expected}, got {actual}"
            )
        verified[str(fname)] = actual
    return verified


def build_native_bundle(
    bundle: str = "core",
    *,
    output_dir: str | Path | None = None,
    target: AOTTarget = "native",
    name: str | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    verify_readback: bool | Literal["strict"] = True,
    build_static: bool = False,
    external_modules: Sequence[Any] = (),
    extra_flags: Sequence[str] = (),
    require_wasm_binary: bool = False,
) -> Any:
    """Compile a registered Volumential AOT bundle via ``loopty.backends.aot``.

    Supports both ``target="native"`` (compiled shared library ``.so`` plus
    C99 header/source and SHA-256 ``manifest.json``) and ``target="wasm"``
    (freestanding ``.wasm.c`` / ``.wat`` / optional ``.wasm`` plus manifest).
    """
    from loopty.backends.aot import build_library

    norm_t = _normalize_target(target)
    spec = get_aot_kernel_group(bundle)
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else default_aot_output_dir(bundle, target=norm_t)
    )
    lib_name = f"volumential_{spec.name}" if name is None else str(name)
    kernels = spec.build_kernels(norm_t)
    spec_exts = (
        tuple(spec.build_external_modules(norm_t))
        if spec.build_external_modules is not None
        else ()
    )
    all_exts = (*spec_exts, *tuple(external_modules))

    return build_library(
        kernels,
        out_dir,
        name=lib_name,
        target=norm_t,
        openmp=openmp if norm_t == "c" else False,
        opt_level=opt_level,
        march_native=march_native if norm_t == "c" else False,
        verify_readback=verify_readback,
        build_shared=(norm_t == "c"),
        build_static=build_static,
        external_modules=all_exts,
        extra_flags=extra_flags,
        require_wasm_binary=require_wasm_binary,
    )


@contextlib.contextmanager
def _interprocess_aot_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive inter-process file lock for *lock_path*."""
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if _fcntl is not None:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)
        return
    try:
        from filelock import FileLock
    except ImportError:  # pragma: no cover - fallback without filelock
        yield
        return
    with FileLock(str(lock_path)):
        yield


def atomic_build_and_load_aot_library(
    out_dir: str | Path,
    lib_name: str,
    build_into: Callable[[Path], Any],
    *,
    auto_build: bool = True,
    verify_sha256: bool = True,
) -> Any:
    """Atomically build (if missing/stale) and load an AOT shared library.

    Serializes concurrent builders across processes (e.g. ``pytest-xdist``)
    via an exclusive file lock, stages compilation into a private sibling
    temporary directory, atomically replaces all non-manifest artifacts into
    *out_dir*, and publishes ``manifest.json`` last so readers never observe
    half-written shared libraries or mismatched manifests.
    """
    from loopty.backends.aot import AOTLibrary

    target_dir = Path(out_dir)
    so_path = target_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
    manifest_path = target_dir / "manifest.json"

    def _try_load_existing() -> Any | None:
        if not so_path.is_file() or not manifest_path.is_file():
            return None
        try:
            if verify_sha256:
                verify_bundle_manifest(manifest_path)
            return AOTLibrary.load(
                so_path,
                manifest_path=manifest_path,
                verify_sha256=verify_sha256,
            )
        except Exception:
            return None

    # Fast lock-free read path when already populated and verified.
    loaded = _try_load_existing()
    if loaded is not None:
        return loaded

    if not auto_build:
        if verify_sha256 and manifest_path.is_file() and so_path.is_file():
            verify_bundle_manifest(manifest_path)
        raise FileNotFoundError(
            f"Precompiled AOT bundle {lib_name!r} not found in {target_dir}"
        )

    lock_path = target_dir.parent / f".{target_dir.name}.aot.lock"
    with _interprocess_aot_lock(lock_path):
        loaded = _try_load_existing()
        if loaded is not None:
            return loaded

        target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        stage_dir = (
            target_dir.parent
            / f".{target_dir.name}.stage.{os.getpid()}.{threading.get_ident()}"
        )
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            art = build_into(stage_dir)
            stage_manifest = Path(art.manifest_path)
            if (
                art.shared_lib_path is None
                or not Path(art.shared_lib_path).is_file()
            ):
                raise RuntimeError(
                    f"AOT build for {lib_name!r} did not produce a shared library"
                )
            verify_bundle_manifest(stage_manifest)
            # Publish every artifact except manifest.json first, then replace
            # manifest.json last as the atomic commit marker.
            for item in sorted(stage_dir.iterdir()):
                if item.name == "manifest.json" or not item.is_file():
                    continue
                os.replace(item, target_dir / item.name)
            os.replace(stage_manifest, manifest_path)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

        if verify_sha256:
            verify_bundle_manifest(manifest_path)
        return AOTLibrary.load(
            so_path,
            manifest_path=manifest_path,
            verify_sha256=verify_sha256,
        )


def load_native_bundle(
    bundle: str = "core",
    *,
    output_dir: str | Path | None = None,
    name: str | None = None,
    auto_build: bool = True,
    verify_sha256: bool = True,
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    verify_readback: bool | Literal["strict"] = True,
) -> Any:
    """Load a precompiled native AOT bundle, building on demand if missing.

    Always verifies ``manifest.json`` SHA-256 digests when ``verify_sha256=True``
    before opening the shared library via :meth:`AOTLibrary.load`.
    """
    spec = get_aot_kernel_group(bundle)
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else default_aot_output_dir(bundle, target="native")
    )
    lib_name = f"volumential_{spec.name}" if name is None else str(name)
    return atomic_build_and_load_aot_library(
        out_dir,
        lib_name,
        lambda stage_dir: build_native_bundle(
            bundle,
            output_dir=stage_dir,
            target="native",
            name=lib_name,
            openmp=openmp,
            opt_level=opt_level,
            march_native=march_native,
            verify_readback=verify_readback,
        ),
        auto_build=auto_build,
        verify_sha256=verify_sha256,
    )


def build_external_c_aot_library(
    name: str,
    c_source: str,
    functions: Sequence[Any],
    *,
    output_dir: str | Path | None = None,
    target: AOTTarget = "native",
    includes: Sequence[str] = (),
    extra_cflags: Sequence[str] = (),
    link_libs: Sequence[str] = ("m",),
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    build_static: bool = False,
    description: str = "",
) -> Any:
    """Compile a pure algorithmic C99 helper via ``AOTExternalCModule``.

    Every exported helper is honestly recorded in ``manifest.json`` under
    ``evidence="external-c-unverified"`` alongside SHA-256 artifact hashes.
    """
    from loopty.backends.aot import (
        AOTExternalCFunc,
        AOTExternalCModule,
        build_library,
    )

    norm_t = _normalize_target(target)
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else default_aot_output_dir(f"ext_{name}", target=norm_t)
    )
    ext_funcs = tuple(
        fn if isinstance(fn, AOTExternalCFunc) else AOTExternalCFunc(**fn)
        for fn in functions
    )
    ext_mod = AOTExternalCModule(
        name=name,
        c_source=c_source,
        functions=ext_funcs,
        includes=tuple(includes),
        extra_cflags=tuple(extra_cflags),
        link_libs=tuple(link_libs),
        description=description,
    )
    return build_library(
        (),
        out_dir,
        name=name,
        target=norm_t,
        openmp=openmp if norm_t == "c" else False,
        opt_level=opt_level,
        march_native=march_native if norm_t == "c" else False,
        build_shared=(norm_t == "c"),
        build_static=build_static,
        external_modules=(ext_mod,),
    )


__all__ = [
    "AOTTarget",
    "atomic_build_and_load_aot_library",
    "build_external_c_aot_library",
    "build_native_bundle",
    "default_aot_output_dir",
    "load_native_bundle",
    "verify_bundle_manifest",
]
