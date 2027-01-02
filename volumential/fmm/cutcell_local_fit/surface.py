# SPDX-License-Identifier: MIT
"""Parametric 3D surface and panel mesh facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import geometry as _impl
from volumential.fmm._cutcell_core.closest_point import position_rounding_slack  # noqa: F401


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
