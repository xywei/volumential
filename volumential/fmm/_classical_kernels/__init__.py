# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and AOT bundle builders for ``classical_kernels_native``.

Provides 100% checked Loopty ``@kernel`` definitions (34 pure-polyhedral ISL
kernels + 9 LIR special-function/far-field kernels + 17 LIR sub-kernels),
multi-target :class:`~loopty.Schedule` / :class:`~loopty.LIRSchedule` builders,
and ``volumential._native`` Native-C & WebAssembly AOT bundle factories with
**zero** raw embedded C99 strings.
"""

from __future__ import annotations

from volumential.fmm._classical_kernels._aot import (
    build_classical_external_modules,
    classical_aot_source_digest,
    load_classical_aot_library,
)
from volumential.fmm._classical_kernels._builders import (
    _CLASSICAL_KERNELS,
    _PAR_LOOP_BY_KIND as _PAR_LOOP_BY_KIND,
    _apply_classical_assumptions as _apply_classical_assumptions,
    _specialize_classical_kernel as _specialize_classical_kernel,
    build_classical_aot_kernels,
    classical_lir_stage,
    classical_schedule,
    native_c_classical_kernel,
)
from volumential.fmm._classical_kernels._dims import (
    _W as _W,
    P2P_TILE_WIDTH,
)
from volumential.fmm._classical_kernels._far_2d import (
    fmm2d_bessel_m2l_ragged_kernel,
    fmm2d_bessel_matvec_kernel,
    fmm2d_cauchy_p2m_kernel,
    fmm2d_lap_l2l_kernel,
    fmm2d_lap_l2p_indexed_kernel,
    fmm2d_lap_m2l_ragged_kernel,
    fmm2d_lap_m2m_kernel,
    fmm2d_lap_p2m_kernel,
)
from volumential.fmm._classical_kernels._far_3d import (
    fmm3d_helm_e2e_kernel,
    fmm3d_helm_e2l_kernel,
    fmm3d_helm_l2l_octant_kernel,
    fmm3d_helm_m2e_kernel,
    fmm3d_helm_m2m_octant_kernel,
    fmm3d_lap_l2p_dot_kernel,
    fmm3d_real_e2e_nd_kernel,
    fmm3d_real_e2l_nd_kernel,
    fmm3d_real_m2e_nd_kernel,
    fmm3d_real_wrot_nd_kernel,
)
from volumential.fmm._classical_kernels._lir_special import (
    BESSEL_K_TABLE,
    HANKEL_S2_TABLE,
    HANKEL_WS_TABLE,
)
from volumential.fmm._classical_kernels._p2p_2d import (
    direct_2d_laplace_pg3_kernel,
    direct_bh2d_goursat_kernel,
    direct_bh2d_scalar_kernel,
    direct_stokes2d_kernel,
    list1_p2p_2d_laplace_kernel,
    list1_p2p_bh2d_goursat_kernel,
    list1_p2p_bh2d_scalar_kernel,
    list1_p2p_stokes2d_kernel,
)
from volumential.fmm._classical_kernels._p2p_3d import (
    direct_3d_helm_pg3_kernel,
    direct_3d_real_pg3_kernel,
    direct_maxwell3d_kernel,
    direct_stokes3d_kernel,
    list1_p2p_3d_helm_kernel,
    list1_p2p_3d_real_kernel,
    list1_p2p_maxwell3d_kernel,
    list1_p2p_stokes3d_kernel,
)


fmm2d_lap_m2l_kernel = fmm2d_lap_m2l_ragged_kernel
fmm2d_lap_l2p_kernel = fmm2d_lap_l2p_indexed_kernel

__all__ = [
    "BESSEL_K_TABLE",
    "HANKEL_S2_TABLE",
    "HANKEL_WS_TABLE",
    "P2P_TILE_WIDTH",
    "_CLASSICAL_KERNELS",
    "build_classical_aot_kernels",
    "build_classical_external_modules",
    "classical_aot_source_digest",
    "classical_lir_stage",
    "classical_schedule",
    "direct_2d_laplace_pg3_kernel",
    "direct_3d_helm_pg3_kernel",
    "direct_3d_real_pg3_kernel",
    "direct_bh2d_goursat_kernel",
    "direct_bh2d_scalar_kernel",
    "direct_maxwell3d_kernel",
    "direct_stokes2d_kernel",
    "direct_stokes3d_kernel",
    "fmm2d_bessel_m2l_ragged_kernel",
    "fmm2d_bessel_matvec_kernel",
    "fmm2d_cauchy_p2m_kernel",
    "fmm2d_lap_l2l_kernel",
    "fmm2d_lap_l2p_indexed_kernel",
    "fmm2d_lap_l2p_kernel",
    "fmm2d_lap_m2l_kernel",
    "fmm2d_lap_m2l_ragged_kernel",
    "fmm2d_lap_m2m_kernel",
    "fmm2d_lap_p2m_kernel",
    "fmm3d_helm_e2e_kernel",
    "fmm3d_helm_e2l_kernel",
    "fmm3d_helm_l2l_octant_kernel",
    "fmm3d_helm_m2e_kernel",
    "fmm3d_helm_m2m_octant_kernel",
    "fmm3d_lap_l2p_dot_kernel",
    "fmm3d_real_e2e_nd_kernel",
    "fmm3d_real_e2l_nd_kernel",
    "fmm3d_real_m2e_nd_kernel",
    "fmm3d_real_wrot_nd_kernel",
    "list1_p2p_2d_laplace_kernel",
    "list1_p2p_3d_helm_kernel",
    "list1_p2p_3d_real_kernel",
    "list1_p2p_bh2d_goursat_kernel",
    "list1_p2p_bh2d_scalar_kernel",
    "list1_p2p_maxwell3d_kernel",
    "list1_p2p_stokes2d_kernel",
    "list1_p2p_stokes3d_kernel",
    "load_classical_aot_library",
    "native_c_classical_kernel",
]
