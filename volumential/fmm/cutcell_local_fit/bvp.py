# SPDX-License-Identifier: MIT
"""Volume-potential and cut-cell BVP driver facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import volpot_bvp as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
