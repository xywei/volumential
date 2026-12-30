# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and AOT bundle builders for ``classical_kernels_native``.

Provides precision-generic (``float32``/``float64``) and multi-target
(Native-C, OpenCL, WebAssembly) Loopty ``@kernel`` definitions, checked
:class:`~loopty.Schedule` builders, and ``volumential._native`` AOT bundle
factories replacing the legacy raw C99 shared-library harness in
:mod:`volumential.fmm.classical_kernels_native`.

Covers:

1. Direct and List-1 SIMD-tiled P2P with full Hessians (``pg = 1, 2, 3``) for
   2D/3D Laplace, Yukawa, and Helmholtz;
2. Direct and List-1 SIMD-tiled P2P for 3D Stokes, 3D Maxwell (physical
   ``(E, H)`` and ``emfmm3d`` ``(E, curl E, div E)``), 2D Stokes, and 2D
   Biharmonic (scalar ``r^2 log r`` and complex Goursat ``bhfmm2d``);
3. 3D Laplace/Yukawa/Helmholtz far-field stages (L2P, List-3 M2P, List-4 P2L,
   Walsh-Hadamard octant M2M/L2L, Wigner axis rotation, E2E/E2L); and
4. 2D Laplace, Cauchy, and Bessel far-field stages (P2M, M2M, M2L, L2L, L2P).

Special-function / complex-Miller-recurrence helpers (2D ``K0/K1``, complex
``H0/H1``, scaled 2D ``I/K/J/H``, and 3D complex spherical Bessel ``j/h`` +
9-CSR-diff evaluators) are bundled transparently via
:class:`~loopty.backends.aot.AOTExternalCModule` with honest
``"external-c-unverified"`` manifest provenance and SHA-256 verification.
"""

from __future__ import annotations

from volumential.fmm._classical_kernels._aot import (
    _CLASSICAL_EXT_C_BODY as _CLASSICAL_EXT_C_BODY,
    _CLASSICAL_EXT_C_HEADER as _CLASSICAL_EXT_C_HEADER,
    _CLASSICAL_EXT_FUNC_SPECS as _CLASSICAL_EXT_FUNC_SPECS,
    _load_classical_ext_c_source as _load_classical_ext_c_source,
    build_classical_external_modules,
    classical_aot_source_digest,
    load_classical_aot_library,
)
from volumential.fmm._classical_kernels._biharmonic_2d import (
    direct_bh2d_goursat_kernel,
    direct_bh2d_scalar_kernel,
    list1_p2p_bh2d_goursat_kernel,
    list1_p2p_bh2d_scalar_kernel,
)
from volumential.fmm._classical_kernels._builders import (
    _CLASSICAL_KERNELS,
    _PAR_LOOP_BY_KIND as _PAR_LOOP_BY_KIND,
    _apply_classical_assumptions as _apply_classical_assumptions,
    _specialize_classical_kernel as _specialize_classical_kernel,
    build_classical_aot_kernels,
    classical_schedule,
    native_c_classical_kernel,
)
from volumential.fmm._classical_kernels._dims import (
    _W as _W,
    P2P_TILE_WIDTH,
    _chunk_nbrs_cl as _chunk_nbrs_cl,
    _chunk_pts_cl as _chunk_pts_cl,
    _l1_nbr_cl as _l1_nbr_cl,
    _l2_nbr_cl as _l2_nbr_cl,
    _leaf_pts_cl as _leaf_pts_cl,
    _n_act_s_cl as _n_act_s_cl,
    _n_act_t_cl as _n_act_t_cl,
    _n_bn_cl as _n_bn_cl,
    _n_bt_cl as _n_bt_cl,
    _n_bw_cl as _n_bw_cl,
    _n_bx_cl as _n_bx_cl,
    _n_c_cl as _n_c_cl,
    _n_ch_cl as _n_ch_cl,
    _n_ch_im_cl as _n_ch_im_cl,
    _n_ch_re_cl as _n_ch_re_cl,
    _n_cneg_cl as _n_cneg_cl,
    _n_cpos_cl as _n_cpos_cl,
    _n_exp_cl as _n_exp_cl,
    _n_ke_cl as _n_ke_cl,
    _n_ko_cl as _n_ko_cl,
    _n_lam_cl as _n_lam_cl,
    _n_lv_cl as _n_lv_cl,
    _n_m_cl as _n_m_cl,
    _n_ord1_cl as _n_ord1_cl,
    _n_pr_cl as _n_pr_cl,
    _n_sh_cl as _n_sh_cl,
    _n_src_cl as _n_src_cl,
    _n_st_cl as _n_st_cl,
    _n_tgt_cl as _n_tgt_cl,
    _n_tt_cl as _n_tt_cl,
    _nd_cl as _nd_cl,
    _neg_nbr_cl as _neg_nbr_cl,
    _pos_nbr_cl as _pos_nbr_cl,
    _ring_m_cl as _ring_m_cl,
    _T_cl as _T_cl,
    _w_row_cl as _w_row_cl,
)
from volumential.fmm._classical_kernels._helmholtz_3d import (
    direct_3d_helm_pg3_kernel,
    fmm3d_helm_e2e_shift_kernel,
    fmm3d_helm_e2l_rad_kernel,
    fmm3d_helm_l2l_octant_kernel,
    fmm3d_helm_l2p_accum_kernel,
    fmm3d_helm_m2m_octant_kernel,
    fmm3d_helm_p2m_accum_kernel,
    fmm3d_helm_wigner_rot_kernel,
    list1_p2p_3d_helm_kernel,
)
from volumential.fmm._classical_kernels._laplace_bessel_2d import (
    direct_2d_laplace_pg3_kernel,
    fmm2d_bessel_matvec_kernel,
    fmm2d_cauchy_p2m_kernel,
    fmm2d_lap_l2l_kernel,
    fmm2d_lap_l2p_indexed_kernel,
    fmm2d_lap_l2p_kernel,
    fmm2d_lap_m2l_kernel,
    fmm2d_lap_m2l_ragged_kernel,
    fmm2d_lap_m2m_kernel,
    fmm2d_lap_p2m_kernel,
    list1_p2p_2d_laplace_kernel,
)
from volumential.fmm._classical_kernels._laplace_yukawa_3d import (
    direct_3d_real_pg3_kernel,
    fmm3d_lap_l2p_dot_kernel,
    fmm3d_real_e2e_nd_kernel,
    fmm3d_real_e2l_nd_kernel,
    fmm3d_real_m2e_nd_kernel,
    fmm3d_real_m2p_contract_kernel,
    fmm3d_real_p2l_accum_kernel,
    fmm3d_real_wrot_nd_kernel,
    list1_p2p_3d_real_kernel,
)
from volumential.fmm._classical_kernels._stokes_maxwell import (
    direct_maxwell3d_kernel,
    direct_stokes2d_kernel,
    direct_stokes3d_kernel,
    list1_p2p_maxwell3d_kernel,
    list1_p2p_stokes2d_kernel,
    list1_p2p_stokes3d_kernel,
)


__all__ = [
    "P2P_TILE_WIDTH",
    "_CLASSICAL_KERNELS",
    "build_classical_aot_kernels",
    "build_classical_external_modules",
    "classical_aot_source_digest",
    "classical_schedule",
    "direct_2d_laplace_pg3_kernel",
    "direct_3d_helm_pg3_kernel",
    "direct_3d_real_pg3_kernel",
    "direct_bh2d_goursat_kernel",
    "direct_bh2d_scalar_kernel",
    "direct_maxwell3d_kernel",
    "direct_stokes2d_kernel",
    "direct_stokes3d_kernel",
    "fmm2d_bessel_matvec_kernel",
    "fmm2d_cauchy_p2m_kernel",
    "fmm2d_lap_l2l_kernel",
    "fmm2d_lap_l2p_indexed_kernel",
    "fmm2d_lap_l2p_kernel",
    "fmm2d_lap_m2l_kernel",
    "fmm2d_lap_m2l_ragged_kernel",
    "fmm2d_lap_m2m_kernel",
    "fmm2d_lap_p2m_kernel",
    "fmm3d_helm_e2e_shift_kernel",
    "fmm3d_helm_e2l_rad_kernel",
    "fmm3d_helm_l2l_octant_kernel",
    "fmm3d_helm_l2p_accum_kernel",
    "fmm3d_helm_m2m_octant_kernel",
    "fmm3d_helm_p2m_accum_kernel",
    "fmm3d_helm_wigner_rot_kernel",
    "fmm3d_lap_l2p_dot_kernel",
    "fmm3d_real_e2e_nd_kernel",
    "fmm3d_real_e2l_nd_kernel",
    "fmm3d_real_m2e_nd_kernel",
    "fmm3d_real_m2p_contract_kernel",
    "fmm3d_real_p2l_accum_kernel",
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
