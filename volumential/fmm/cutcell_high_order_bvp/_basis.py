# SPDX-License-Identifier: MIT
"""Compatibility facade delegating basis helpers to ``_cutcell_core.basis``."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import basis as _core


def __getattr__(name: str) -> Any:
    if hasattr(_core, name):
        return getattr(_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
