# SPDX-License-Identifier: MIT
"""Retired external-C surface for 3D wideband Helmholtz FMM (0 raw C99).

All 3D wideband numerical kernels — including the mixed-radix 2/3/4/5 Stockham
azimuthal FFT (:mod:`volumential.fmm._wideband_core._fft`) — now run as checked
Loopty ``@kernel``s compiled in a single :class:`~loopty.StageBundle`, while
adaptive octree and 4-list construction reuses
:func:`volumential.fmm.adaptive_native_fmm.direct.build_adaptive_tree`.
"""

from __future__ import annotations

from typing import Any

from volumential.fmm._wideband_core import WIDEBAND_EXTRA_CFLAGS


_EXT_EXTRA_CFLAGS_3D: tuple[str, ...] = WIDEBAND_EXTRA_CFLAGS
_WIDEBAND_3D_EXT_C_SOURCE: str = ""

#: Empty audit rationale map (zero ``"external-c-unverified"`` helpers remain).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}


def _wideband_3d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return empty external-C spec tuple (all 3D helpers migrated to Loopty)."""
    return ()
