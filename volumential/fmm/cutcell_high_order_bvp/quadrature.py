# SPDX-License-Identifier: MIT
"""3D cut-cell boundary quadrature facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import quadrature as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
