# SPDX-License-Identifier: MIT
"""Surface-panel BIE quadrature and solver facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import surface_bie as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
