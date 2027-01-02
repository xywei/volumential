# SPDX-License-Identifier: MIT
"""Compatibility facade for compiled cut-cell geometry/BIE Loopty kernels."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import geom_kernels as _gk


def __getattr__(name: str) -> Any:
    return getattr(_gk, name)
