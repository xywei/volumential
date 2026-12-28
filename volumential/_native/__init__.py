# SPDX-License-Identifier: MIT
"""Unified Loopty AOT native and WebAssembly bundle builder for Volumential.

Provides dual-mode precompiled and on-demand ``.so`` / ``.wasm`` builds backed
by :mod:`loopty.backends.aot` with SHA-256 ``manifest.json`` verification and
honest provenance separation between verified Loopty ``@kernel`` modules and
external C99 helpers (:class:`~loopty.backends.aot.AOTExternalCModule`).
"""

from __future__ import annotations

from volumential._native.builder import (
    build_external_c_aot_library,
    build_native_bundle,
    default_aot_output_dir,
    load_native_bundle,
    verify_bundle_manifest,
)
from volumential._native.cli import main
from volumential._native.registry import (
    NativeBundleSpec,
    get_aot_kernel_group,
    list_aot_kernel_groups,
    register_aot_kernel_group,
)


__all__ = [
    "NativeBundleSpec",
    "build_external_c_aot_library",
    "build_native_bundle",
    "default_aot_output_dir",
    "get_aot_kernel_group",
    "list_aot_kernel_groups",
    "load_native_bundle",
    "main",
    "register_aot_kernel_group",
    "verify_bundle_manifest",
]
