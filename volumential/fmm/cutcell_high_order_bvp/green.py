# SPDX-License-Identifier: MIT
"""Green-identity cut-cell potential facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import green_bvp as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
