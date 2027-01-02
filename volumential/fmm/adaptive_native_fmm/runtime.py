# SPDX-License-Identifier: MIT
"""Lazy Loopty AOT runtime loader and backend resolution."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from volumential._runtime.native_compile import (
    cpu_isa_fingerprint,
    private_native_cache_dir,
)
from volumential.tree.adaptive import AdaptiveBackendMode


_ADAPTIVE_AOT_CACHE: dict[str, Any] = {}


def _get_adaptive_kernels_mod() -> Any:
    """Lazily import :mod:`volumential.fmm._adaptive_fmm_kernels`."""
    from volumential.fmm import _adaptive_fmm_kernels as mod

    return mod


def _adaptive_aot_cache_key() -> str:
    """Compute a deterministic cache key for the adaptive AOT bundle."""
    import loopty

    mod = _get_adaptive_kernels_mod()
    mod_file = Path(mod.__file__)
    src_paths = (
        sorted(mod_file.parent.glob("*.py"))
        if mod_file.name == "__init__.py"
        else [mod_file]
    )
    h = hashlib.sha256()
    h.update(cpu_isa_fingerprint(include_all_flags=True).encode("utf-8") + b"\0")
    h.update(str(getattr(loopty, "__version__", "0")).encode("utf-8"))
    for p in src_paths:
        h.update(b"\0" + p.name.encode("utf-8") + b"\0" + p.read_bytes())
    return h.hexdigest()[:16]


def _get_adaptive_aot_lib() -> Any:
    """Load (or build on cache miss) the SHA-256 verified adaptive AOT library."""
    key = _adaptive_aot_cache_key()
    cached = _ADAPTIVE_AOT_CACHE.get(key)
    if cached is not None:
        return cached
    from loopty.backends.aot import build_library

    from volumential._native.builder import atomic_build_and_load_aot_library

    out_dir = (
        private_native_cache_dir("adaptive_native_fmm_aot", prefer_home_cache=True)
        / f"v1_{key}"
    )
    lib_name = "adaptive_native_fmm"

    def _build_into(stage_dir: Path) -> Any:
        mod = _get_adaptive_kernels_mod()
        return build_library(
            mod.build_adaptive_fmm_aot_kernels("c"), stage_dir, name=lib_name,
            target="c", openmp=True, opt_level=3, march_native=True,
            verify_readback=True, build_shared=True,
            external_modules=mod.build_adaptive_fmm_external_modules("c"),
        )

    lib = atomic_build_and_load_aot_library(
        out_dir, lib_name, _build_into, auto_build=True, verify_sha256=True
    )
    _ADAPTIVE_AOT_CACHE[key] = lib
    return lib


def adaptive_native_c_available() -> bool:
    """Return ``True`` when the Loopty AOT + Native-C adaptive engine works."""
    try:
        import loopty  # noqa: F401

        from volumential._runtime.native_c_backend import native_c_available

        if not native_c_available():
            return False
        _get_adaptive_aot_lib()
        return True
    except Exception:
        return False


def _resolve_backend(mode: AdaptiveBackendMode) -> Literal["c", "numpy"]:
    """Resolve backend mode ``'auto'`` / ``'c'`` / ``'numpy'``."""
    if mode == "numpy":
        return "numpy"
    if mode == "c":
        if not adaptive_native_c_available():
            raise RuntimeError(
                "backend='c' requested but no C99 compiler is available"
            )
        return "c"
    if mode == "auto":
        return "c" if adaptive_native_c_available() else "numpy"
    raise ValueError(f"unknown backend={mode!r}; expected 'auto', 'c', or 'numpy'")
