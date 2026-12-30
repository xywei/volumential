# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and verified AOT helpers for 2D wideband Helmholtz FMM.

Subpackage replacing the monolithic inline C99 kernels in
:mod:`volumential.fmm.wideband_helmholtz_2d` with:

1. Ten ISL-verified, precision-generic, multi-target (``c``/``opencl``/``wasm``)
   polyhedral Loopty ``@kernel``s in :mod:`._polyhedral`.
2. Eight checked ``@kernel(non_polyhedral=True)`` evaluation, special-function,
   and Rokhlin-table kernels compiled into a single disk-cached
   :class:`~loopty.StageBundle` in :mod:`._special_math`, :mod:`._eval_kernels`,
   and :mod:`._helpers` (reusing :func:`loopty.special.hankel_01` and
   :func:`loopty.runtime.set_num_threads`).
3. Nine genuinely irreducible algorithmic C99 helpers (adaptive quadtree/4-list
   builders and mixed-radix 2/3/4/5 Stockham FFT) in :mod:`._external_c`,
   bundled through :func:`volumential._native.build_external_c_aot_library`
   with SHA-256 ``manifest.json`` verification and honest
   ``"external-c-unverified"`` provenance.
"""

from __future__ import annotations

from ._eval_kernels import (
    build_rokhlin_tables_7_hat_2d_kernel,
    eval_direct_2d_kernel,
    eval_l2p_level_2d_kernel,
    eval_list3_m2p_grouped_2d_kernel,
    eval_list4_p2l_grouped_2d_kernel,
    eval_p2m_level_2d_kernel,
    eval_p2p_list1_2d_kernel,
    p2p_pair_add_2d_sub,
)
from ._external_c import (
    _WIDEBAND_2D_EXT_C_SOURCE as _WIDEBAND_2D_EXT_C_SOURCE,
    EXTERNAL_C_HELPER_RATIONALE,
    _wideband_2d_ext_func_specs as _wideband_2d_ext_func_specs,
)
from ._helpers import (
    _EXT_EXTRA_CFLAGS_2D as _EXT_EXTRA_CFLAGS_2D,
    _EXT_LIB_LOCK as _EXT_LIB_LOCK,
    _EXT_LIB_STATE as _EXT_LIB_STATE,
    _SHARED_LIB_SUFFIX as _SHARED_LIB_SUFFIX,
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
    "eval_direct_2d_kernel",
    "eval_l2p_level_2d_kernel",
    "eval_list3_m2p_grouped_2d_kernel",
    "eval_list4_p2l_grouped_2d_kernel",
    "eval_p2m_level_2d_kernel",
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
