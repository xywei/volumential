# SPDX-License-Identifier: MIT
"""Face jump index and panel refinement facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import geometry as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
