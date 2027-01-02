# SPDX-License-Identifier: MIT
"""Adaptive 2:1 balanced octree cut-cell extension facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import extension_adaptive as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
