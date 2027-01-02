# SPDX-License-Identifier: MIT
"""Closest-point projection and validation facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import closest_point as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
