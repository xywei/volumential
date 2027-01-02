# SPDX-License-Identifier: MIT
"""Toroidal BIE symmetry block-diagonalization facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import intrinsic_bie as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
