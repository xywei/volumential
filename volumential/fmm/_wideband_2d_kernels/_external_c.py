# SPDX-License-Identifier: MIT
"""Retired external-C surface for 2D wideband Helmholtz FMM (0 raw C99).

All 2D wideband kernels — including the mixed-radix 2/3/4/5 Stockham FFT
(:mod:`volumential.fmm._wideband_core._fft`) — now run as checked Loopty
``@kernel``s compiled in a single :class:`~loopty.StageBundle`, while adaptive
quadtree and 4-list construction reuses
:func:`volumential.fmm.adaptive_native_fmm.direct.build_adaptive_tree`.
"""

from __future__ import annotations

from typing import Any


_WIDEBAND_2D_EXT_C_SOURCE: str = ""

#: Empty audit rationale map (zero ``"external-c-unverified"`` helpers remain).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}


def _wideband_2d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return empty external-C spec tuple (all 2D helpers migrated to Loopty)."""
    return ()
