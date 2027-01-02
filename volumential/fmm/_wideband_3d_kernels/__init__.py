# SPDX-License-Identifier: MIT
"""100%-Loopty kernels and compiled StageBundle for 3D wideband Helmholtz FMM."""

from __future__ import annotations

from typing import Any

from ._bundle import (
    Wideband3DAOTHelpers,
    load_wideband_3d_aot_helpers,
    wideband_3d_aot_helpers_available,
)
from ._polyhedral import (
    _COMPLEX_3D_KINDS as _COMPLEX_3D_KINDS,
    _OUTER_LOOP_NAME_3D as _OUTER_LOOP_NAME_3D,
    _WIDEBAND_3D_KERNELS as _WIDEBAND_3D_KERNELS,
    ROKHLIN_TILE_WIDTH,
    _apply_wideband_3d_c_schedule as _apply_wideband_3d_c_schedule,
    _specialize_wideband_3d_kernel as _specialize_wideband_3d_kernel,
    direct_helmholtz_3d_kernel,
    direct_helmholtz_grad_3d_kernel,
    l2l_high_shift_mul_3d_kernel,
    l2p_high_3d_kernel,
    l2p_high_grad_3d_kernel,
    m2l_rokhlin_3d_kernel,
    m2m_high_shift_accum_3d_kernel,
    native_c_wideband_3d_kernel,
    p2m_high_3d_kernel,
    p2m_high_dip_3d_kernel,
    p2p_list1_helmholtz_3d_kernel,
    p2p_list1_helmholtz_grad_3d_kernel,
    wideband_3d_schedule,
)
from volumential.fmm._wideband_core import (
    WIDEBAND_EXTRA_CFLAGS as _EXT_EXTRA_CFLAGS_3D,  # noqa: F401
)


_WIDEBAND_3D_EXT_C_SOURCE: str = ""
#: Empty audit rationale map (zero ``"external-c-unverified"`` helpers remain).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}


def _wideband_3d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return empty external-C spec tuple (all 3D helpers migrated to Loopty)."""
    return ()


__all__ = [
    "EXTERNAL_C_HELPER_RATIONALE",
    "ROKHLIN_TILE_WIDTH",
    "Wideband3DAOTHelpers",
    "direct_helmholtz_3d_kernel",
    "direct_helmholtz_grad_3d_kernel",
    "l2l_high_shift_mul_3d_kernel",
    "l2p_high_3d_kernel",
    "l2p_high_grad_3d_kernel",
    "load_wideband_3d_aot_helpers",
    "m2l_rokhlin_3d_kernel",
    "m2m_high_shift_accum_3d_kernel",
    "native_c_wideband_3d_kernel",
    "p2m_high_3d_kernel",
    "p2m_high_dip_3d_kernel",
    "p2p_list1_helmholtz_3d_kernel",
    "p2p_list1_helmholtz_grad_3d_kernel",
    "wideband_3d_aot_helpers_available",
    "wideband_3d_schedule",
]
