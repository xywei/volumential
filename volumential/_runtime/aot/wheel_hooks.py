# SPDX-License-Identifier: MIT
"""Compatibility shim re-exporting wheel AOT build hooks from ``dispatch``."""

from __future__ import annotations

from volumential._runtime.aot.dispatch import (
    DEFAULT_WHEEL_AOT_SUBPATH,
    hatch_wheel_hook,
    make_volumential_hatch_hook,
    make_volumential_setuptools_build_ext,
    run_setuptools_aot_build,
    volumential_wheel_bundles,
)


__all__ = [
    "DEFAULT_WHEEL_AOT_SUBPATH",
    "hatch_wheel_hook",
    "make_volumential_hatch_hook",
    "make_volumential_setuptools_build_ext",
    "run_setuptools_aot_build",
    "volumential_wheel_bundles",
]
