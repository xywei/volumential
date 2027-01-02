# SPDX-License-Identifier: MIT
"""Uniform-grid local cut-cell extension facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import extension_grid as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
