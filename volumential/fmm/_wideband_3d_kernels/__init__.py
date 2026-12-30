# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and verified AOT helpers for 3D wideband Helmholtz FMM.

Subpackage exposing:

1. Eleven symbolic, precision-generic, multi-target (``c``/``opencl``/``wasm``)
   polyhedral Loopty ``@kernel`` definitions and checked :class:`~loopty.Schedule`
   builders (``_WIDEBAND_3D_KERNELS``).
2. Fifteen checked ``@kernel(non_polyhedral=True)`` Loopty LIR numerical stages
   (List-1 P2P, direct, low-frequency P2M/L2P/M2M/L2L/List-3/List-4/6-cone
   plane-wave M2L, high-frequency M2M/L2L/crossover bridges/List-3/List-4)
   compiled together in a single disk-cached :class:`~loopty.StageBundle`.
3. A minimal 9-function irreducible C99 :class:`~loopty.aot.AOTExternalCModule`
   retaining only the dynamic heap-allocated octree/4-list builders and
   mixed-radix 2/3/4/5 Stockham azimuthal FFT primitive.
"""

from __future__ import annotations

from ._bundle import (
    load_wideband_3d_aot_helpers,
    wideband_3d_aot_helpers_available,
)
from ._external_c import (
    _EXT_EXTRA_CFLAGS_3D as _EXT_EXTRA_CFLAGS_3D,
    _WIDEBAND_3D_EXT_C_SOURCE as _WIDEBAND_3D_EXT_C_SOURCE,
    EXTERNAL_C_HELPER_RATIONALE,
    _wideband_3d_ext_func_specs as _wideband_3d_ext_func_specs,
    get_fft_external_c_module as get_fft_external_c_module,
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


__all__ = [
    "EXTERNAL_C_HELPER_RATIONALE",
    "ROKHLIN_TILE_WIDTH",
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
