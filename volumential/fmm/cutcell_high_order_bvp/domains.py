# SPDX-License-Identifier: MIT
"""Smooth 3D implicit domain facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import domains as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
