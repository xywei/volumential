# SPDX-License-Identifier: MIT
"""Optional Hatchling and setuptools wheel hooks backed by ``loopty.aot.wheel``.

Pure-Python, sdist, and editable installs never require these hooks or any
precompiled binaries. Packagers building platform wheels may point Hatchling,
setuptools, or ``loopty aot-wheel-build`` at the factories in this module to
embed multi-ISA shared libraries and a SHA-256 ``manifest.json`` under
``volumential/_runtime/aot/_prebuilt``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from volumential._runtime.aot.dispatch import (
    DEFAULT_WHEEL_AOT_SUBPATH,
    build_bundle_spec,
    normalize_isa_targets,
)


def volumential_wheel_bundles(
    bundles: Sequence[str] = ("core",),
    *,
    openmp: bool = True,
    opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    extra_flags: Sequence[str] = (),
) -> dict[str, Any]:
    """Return ``{name: WheelAOTBundleSpec}`` for wheel AOT compilation.

    Directly usable as the spec target for ``loopty aot-wheel-build``::

        loopty aot-wheel-build \\
            volumential._runtime.aot.wheel_hooks:volumential_wheel_bundles \\
            --out-dir ./volumential/_runtime/aot/_prebuilt
    """
    return {
        bname: build_bundle_spec(
            bname,
            openmp=openmp,
            opt_level=opt_level,
            verify_readback=verify_readback,
            extra_flags=extra_flags,
        )
        for bname in bundles
    }


def hatch_wheel_hook(
    out_dir: str | Path,
    build_data: dict[str, Any] | None = None,
    *,
    bundles: Sequence[str] = ("core",),
    package_prefix: str = DEFAULT_WHEEL_AOT_SUBPATH,
    isa_targets: Sequence[str | Any] | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    skip_unsupported_isa: bool = True,
    extra_flags: Sequence[str] = (),
) -> Any:
    """Compile wheel AOT artifacts and register them in Hatchling ``build_data``."""
    from loopty.aot.wheel import hatch_hook

    specs = volumential_wheel_bundles(
        bundles,
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        extra_flags=extra_flags,
    )
    return hatch_hook(
        specs,
        out_dir,
        build_data,
        package_prefix=package_prefix,
        isa_targets=normalize_isa_targets(isa_targets),
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        skip_unsupported_isa=skip_unsupported_isa,
        extra_flags=extra_flags,
    )


def make_volumential_hatch_hook(
    *,
    bundles: Sequence[str] = ("core",),
    package_subpath: str = DEFAULT_WHEEL_AOT_SUBPATH,
    build_dir_name: str = ".volumential_wheel_aot",
    isa_targets: Sequence[str | Any] | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    skip_unsupported_isa: bool = True,
    extra_flags: Sequence[str] = (),
) -> type[Any]:
    """Return a ready-to-use Hatchling ``BuildHookInterface`` subclass."""
    from loopty.aot.wheel import make_hatch_build_hook

    return make_hatch_build_hook(
        lambda: volumential_wheel_bundles(
            bundles,
            openmp=openmp,
            opt_level=opt_level,
            verify_readback=verify_readback,
            extra_flags=extra_flags,
        ),
        package_subpath=package_subpath,
        build_dir_name=build_dir_name,
        isa_targets=normalize_isa_targets(isa_targets),
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        skip_unsupported_isa=skip_unsupported_isa,
        extra_flags=extra_flags,
    )


def run_setuptools_aot_build(
    build_lib: str | Path,
    *,
    bundles: Sequence[str] = ("core",),
    package_subpath: str = DEFAULT_WHEEL_AOT_SUBPATH,
    isa_targets: Sequence[str | Any] | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    skip_unsupported_isa: bool = True,
    extra_flags: Sequence[str] = (),
) -> Any:
    """Compile wheel AOT artifacts into a setuptools ``build_lib`` directory."""
    from loopty.aot.wheel import run_build_ext_aot

    specs = volumential_wheel_bundles(
        bundles,
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        extra_flags=extra_flags,
    )
    return run_build_ext_aot(
        specs,
        build_lib,
        package_subpath,
        isa_targets=normalize_isa_targets(isa_targets),
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        skip_unsupported_isa=skip_unsupported_isa,
        extra_flags=extra_flags,
    )


def make_volumential_setuptools_build_ext(
    *,
    bundles: Sequence[str] = ("core",),
    package_subpath: str = DEFAULT_WHEEL_AOT_SUBPATH,
    isa_targets: Sequence[str | Any] | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    verify_readback: bool | Literal["strict"] = True,
    skip_unsupported_isa: bool = True,
    extra_flags: Sequence[str] = (),
) -> type[Any]:
    """Return a setuptools ``build_ext`` command subclass for wheel AOT builds."""
    from loopty.aot.wheel import make_setuptools_build_ext

    return make_setuptools_build_ext(
        lambda: volumential_wheel_bundles(
            bundles,
            openmp=openmp,
            opt_level=opt_level,
            verify_readback=verify_readback,
            extra_flags=extra_flags,
        ),
        package_subpath=package_subpath,
        isa_targets=normalize_isa_targets(isa_targets),
        openmp=openmp,
        opt_level=opt_level,
        verify_readback=verify_readback,
        skip_unsupported_isa=skip_unsupported_isa,
        extra_flags=extra_flags,
    )


__all__ = [
    "hatch_wheel_hook",
    "make_volumential_hatch_hook",
    "make_volumential_setuptools_build_ext",
    "run_setuptools_aot_build",
    "volumential_wheel_bundles",
]
