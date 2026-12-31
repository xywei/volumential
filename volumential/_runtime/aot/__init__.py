# SPDX-License-Identifier: MIT
"""Layer-0 multi-ISA wheel AOT builder, verifier, and ``DispatchBundle`` loader."""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_ATTRS: dict[str, str] = {
    **dict.fromkeys(
        (
            "DEFAULT_WHEEL_AOT_SUBPATH", "ISA_ALIAS_MAP",
            "FallbackDispatchBundle", "FallbackMode",
            "build_bundle_spec", "build_wheel_aot_artifacts",
            "core_kernel_dispatch_bundles", "hatch_wheel_hook",
            "load_dispatch_bundle", "make_kernel_dispatch_bundle",
            "make_volumential_hatch_hook",
            "make_volumential_setuptools_build_ext", "normalize_isa_name",
            "normalize_isa_targets", "resolve_wheel_aot_dir",
            "run_setuptools_aot_build", "select_runtime_isa",
            "verify_wheel_manifest", "volumential_wheel_bundles",
        ),
        "volumential._runtime.aot.dispatch",
    ),
    "main": "volumential._runtime.aot.cli",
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
