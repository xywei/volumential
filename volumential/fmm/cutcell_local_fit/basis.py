# SPDX-License-Identifier: MIT
"""Compatibility facade delegating basis primitives to ``_cutcell_core.basis``."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import basis as _core
from volumential.fmm._cutcell_core.basis import (
    candidate_box_schedule,
    eval_legendre_product_basis,
    roberts_r3_sequence,
    select_order_adaptive_params,
)


__all__ = [
    "candidate_box_schedule",
    "eval_legendre_product_basis",
    "roberts_r3_sequence",
    "select_order_adaptive_params",
]


def __getattr__(name: str) -> Any:
    if hasattr(_core, name):
        return getattr(_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
