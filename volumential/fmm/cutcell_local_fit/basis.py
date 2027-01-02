# SPDX-License-Identifier: MIT
"""Cut-cell basis and schedule facade."""

from __future__ import annotations

from typing import Any

from volumential.fmm._cutcell_core import basis as _impl


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
