# SPDX-License-Identifier: MIT
"""Agglomerated Legendre cell extension facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import agglomerated_ext as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
