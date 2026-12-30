# SPDX-License-Identifier: MIT
"""Layer-0 multi-ISA wheel AOT builder, verifier, and ``DispatchBundle`` loader.

Provides lazy re-exports for:

- :mod:`volumential._runtime.aot.dispatch`: multi-ISA wheel compilation
  (:func:`~volumential._runtime.aot.dispatch.build_wheel_aot_artifacts`),
  fail-closed SHA-256 verification
  (:func:`~volumential._runtime.aot.dispatch.verify_wheel_manifest`),
  CPUID ISA selection
  (:func:`~volumential._runtime.aot.dispatch.select_runtime_isa`), and
  runtime loading with clean fallback
  (:func:`~volumential._runtime.aot.dispatch.load_dispatch_bundle`,
  :func:`~volumential._runtime.aot.dispatch.make_kernel_dispatch_bundle`,
  :func:`~volumential._runtime.aot.dispatch.core_kernel_dispatch_bundles`),
- :mod:`volumential._runtime.aot.wheel_hooks`: optional Hatchling and
  setuptools build hooks backed by :mod:`loopty.aot.wheel`,
- :mod:`volumential._runtime.aot.cli`: one-command CLI for building,
  verifying, and inspecting wheel AOT artifacts.

All exports are resolved lazily so importing this package never pulls in
``loopty``, ``numpy``, ``pyopencl``, ``hatchling``, or ``setuptools``.
"""

from __future__ import annotations

import importlib
from typing import Any


_DISPATCH_EXPORTS = (
    "DEFAULT_WHEEL_AOT_SUBPATH",
    "ISA_ALIAS_MAP",
    "FallbackDispatchBundle",
    "FallbackMode",
    "build_bundle_spec",
    "build_wheel_aot_artifacts",
    "core_kernel_dispatch_bundles",
    "load_dispatch_bundle",
    "make_kernel_dispatch_bundle",
    "normalize_isa_name",
    "normalize_isa_targets",
    "resolve_wheel_aot_dir",
    "select_runtime_isa",
    "verify_wheel_manifest",
)

_WHEEL_HOOK_EXPORTS = (
    "hatch_wheel_hook",
    "make_volumential_hatch_hook",
    "make_volumential_setuptools_build_ext",
    "run_setuptools_aot_build",
    "volumential_wheel_bundles",
)

_CLI_EXPORTS = ("main",)

_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(_DISPATCH_EXPORTS, "volumential._runtime.aot.dispatch"),
    **dict.fromkeys(_WHEEL_HOOK_EXPORTS, "volumential._runtime.aot.wheel_hooks"),
    **dict.fromkeys(_CLI_EXPORTS, "volumential._runtime.aot.cli"),
}

__all__ = sorted(_LAZY_ATTRS)  # noqa: PLE0605


def __getattr__(name: str) -> Any:
    """Lazily resolve ``volumential._runtime.aot`` public exports."""
    mod_name = _LAZY_ATTRS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy re-exports."""
    return sorted(set(globals()) | set(__all__))
