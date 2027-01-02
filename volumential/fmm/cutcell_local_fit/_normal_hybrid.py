# SPDX-License-Identifier: MIT
"""Normal-hybrid extension and geometry cache facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import normal_hybrid as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
