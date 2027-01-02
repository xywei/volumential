# SPDX-License-Identifier: MIT
"""100%-Loopty kernels and compiled StageBundle for 2D wideband Helmholtz FMM."""

from __future__ import annotations

from typing import Any

from ._eval_kernels import (
    build_rokhlin_tables_7_hat_2d_kernel,
    eval_cyl_exp_to_tgt_2d_kernel,
    eval_cyl_src_to_exp_2d_kernel,
    eval_direct_2d_kernel,
    eval_p2p_list1_2d_kernel,
    p2p_pair_add_2d_sub,
)
from ._helpers import (
    _EXT_EXTRA_CFLAGS_2D as _EXT_EXTRA_CFLAGS_2D,
    Wideband2DAOTHelpers,
    load_wideband_2d_aot_helpers,
    wideband_2d_aot_helpers_available,
)
from ._polyhedral import (
    _OUTER_LOOP_NAME as _OUTER_LOOP_NAME,
    _WIDEBAND_2D_KERNELS as _WIDEBAND_2D_KERNELS,
    D4_QUADRANT_MAP,
    ROKHLIN_CHILD_SX,
    ROKHLIN_CHILD_SY,
    _apply_wideband_2d_c_schedule as _apply_wideband_2d_c_schedule,
    _specialize_wideband_2d_kernel as _specialize_wideband_2d_kernel,
    build_rokhlin_shifts_2d_kernel,
    l2l_low_2d_kernel,
    l2l_shift_mul_2d_kernel,
    m2l_high_2d_d4_kernel,
    m2l_low_2d_kernel,
    m2m_low_2d_kernel,
    m2m_shift_accum_2d_kernel,
    native_c_wideband_2d_kernel,
    pack_bessel_to_spec_2d_kernel,
    s_sig_add_indexed_2d_kernel,
    unpack_spec_add_bessel_2d_kernel,
    wideband_2d_schedule,
)
from ._special_math import (
    ROKHLIN_BASE_DX,
    ROKHLIN_BASE_DY,
    WATSON_U2,
    WATSON_WE,
    bessel_jn_scaled_complex_2d_sub,
    bessel_jn_scaled_real_2d_sub,
    csqrt_principal_2d_sub,
    hankel01_batch_2d_kernel,
    hankel01_complex_pt_2d_sub,
    hankel01_real_pt_2d_sub,
    hankel_hn_scaled_2d_sub,
    miller_start_order_2d_fn,
)


_WIDEBAND_2D_EXT_C_SOURCE: str = ""
#: Empty audit rationale map (zero ``"external-c-unverified"`` helpers remain).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {}


def _wideband_2d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return empty external-C spec tuple (all 2D helpers migrated to Loopty)."""
    return ()


__all__ = [
    "D4_QUADRANT_MAP",
    "EXTERNAL_C_HELPER_RATIONALE",
    "ROKHLIN_BASE_DX",
    "ROKHLIN_BASE_DY",
    "ROKHLIN_CHILD_SX",
    "ROKHLIN_CHILD_SY",
    "WATSON_U2",
    "WATSON_WE",
    "Wideband2DAOTHelpers",
    "bessel_jn_scaled_complex_2d_sub",
    "bessel_jn_scaled_real_2d_sub",
    "build_rokhlin_shifts_2d_kernel",
    "build_rokhlin_tables_7_hat_2d_kernel",
    "csqrt_principal_2d_sub",
    "eval_cyl_exp_to_tgt_2d_kernel",
    "eval_cyl_src_to_exp_2d_kernel",
    "eval_direct_2d_kernel",
    "eval_p2p_list1_2d_kernel",
    "hankel01_batch_2d_kernel",
    "hankel01_complex_pt_2d_sub",
    "hankel01_real_pt_2d_sub",
    "hankel_hn_scaled_2d_sub",
    "l2l_low_2d_kernel",
    "l2l_shift_mul_2d_kernel",
    "load_wideband_2d_aot_helpers",
    "m2l_high_2d_d4_kernel",
    "m2l_low_2d_kernel",
    "m2m_low_2d_kernel",
    "m2m_shift_accum_2d_kernel",
    "miller_start_order_2d_fn",
    "native_c_wideband_2d_kernel",
    "p2p_pair_add_2d_sub",
    "pack_bessel_to_spec_2d_kernel",
    "s_sig_add_indexed_2d_kernel",
    "unpack_spec_add_bessel_2d_kernel",
    "wideband_2d_aot_helpers_available",
    "wideband_2d_schedule",
]
