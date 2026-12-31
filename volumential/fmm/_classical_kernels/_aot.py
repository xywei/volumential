# SPDX-License-Identifier: MIT
"""Pure Loopty AOT bundle assembly and cached loader (zero raw C99)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from volumential.fmm._classical_kernels._builders import (
    build_classical_aot_kernels,
    classical_schedule,
)


def build_classical_external_modules(target: str = "c") -> tuple[Any, ...]:
    """Return an empty tuple: all classical FMM kernels are pure verified Loopty."""
    del target
    return ()


def classical_aot_source_digest() -> str:
    """Return a deterministic SHA-256 tag for the classical AOT library cache."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(pkg_dir.glob("*.py")):
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def load_classical_aot_library(
    cache_dir: Path,
    *,
    auto_build: bool = True,
    verify_sha256: bool = True,
) -> Any:
    """Load (building on demand via ``loopty.aot``) the classical AOT ``.so``."""
    from loopty.backends.aot import build_library

    from volumential._native.builder import atomic_build_and_load_aot_library

    digest = classical_aot_source_digest()
    out_dir = Path(cache_dir) / f"aot_v3_{digest}"
    lib_name = "volumential_classical"

    def _build_into(stage_dir: Path) -> Any:
        f64_specs = build_classical_aot_kernels("c", dtypes=(("f64", "<f8"),))
        try:
            return build_library(
                f64_specs,
                stage_dir,
                name=lib_name,
                target="c",
                openmp=True,
                opt_level=3,
                march_native=True,
                verify_readback=True,
                build_shared=True,
                build_static=False,
                external_modules=(),
                extra_flags=("-ffast-math",),
            )
        finally:
            classical_schedule.cache_clear()

    return atomic_build_and_load_aot_library(
        out_dir,
        lib_name,
        _build_into,
        auto_build=auto_build,
        verify_sha256=verify_sha256,
    )
