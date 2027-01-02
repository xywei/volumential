# SPDX-License-Identifier: MIT
"""Compatibility re-export of sinh and Duffy quadrature rules."""

from __future__ import annotations

from volumential.fmm._cutcell_core.quadrature import (  # noqa: F401
    _build_periodic_duffy_rule,
    _canonical_self_panel_duffy_rule,
    _duffy_4quad,
    _sinh_1d_split,
)
