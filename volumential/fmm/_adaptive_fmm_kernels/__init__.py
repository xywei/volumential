# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels, AOT builders, and LIR StageBundle for adaptive FMM."""

from __future__ import annotations

from volumential.fmm._adaptive_fmm_kernels._builders import (
    _ADAPTIVE_FMM_KERNELS as _ADAPTIVE_FMM_KERNELS,
    _PAR_LOOP_BY_KIND as _PAR_LOOP_BY_KIND,
    _apply_adaptive_fmm_assumptions as _apply_adaptive_fmm_assumptions,
    _specialize_adaptive_fmm_kernel as _specialize_adaptive_fmm_kernel,
    adaptive_fmm_schedule,
    build_adaptive_fmm_aot_kernels,
    build_adaptive_fmm_external_modules,
    native_c_adaptive_fmm_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._common import (
    _EXP_HORNER_C10 as _EXP_HORNER_C10,
    P2P_TILE_WIDTH as P2P_TILE_WIDTH,
    _emit_reduced_bessel_i_3d_cf as _emit_reduced_bessel_i_3d_cf,
    _fast_inv_sqrt_expr as _fast_inv_sqrt_expr,
    _horner_exp10 as _horner_exp10,
)
from volumential.fmm._adaptive_fmm_kernels._fmm2d import (
    bessel2d_m2l_level_kernel,
    bessel2d_m2m_l2l_level_kernel,
    lap2d_l2p_kernel,
    lap2d_list3_m2p_kernel,
    lap2d_list4_p2l_kernel,
    lap2d_p2m_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._fmm3d_near_l2p import (
    fmm3d_diff_t_pack_kernel,
    fmm3d_l2p_laplace_pg1_kernel,
    fmm3d_l2p_laplace_pg2_kernel,
    fmm3d_l2p_yukawa_pg2_kernel,
    fmm3d_list3_m2p_kernel,
    fmm3d_list4_p2l_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._fmm3d_upward_m2l import (
    fmm3d_apply_diff_add_kernel,
    fmm3d_e2e_cone_kernel,
    fmm3d_e2l_az_kernel,
    fmm3d_e2l_rad_kernel,
    fmm3d_l2l_level_kernel,
    fmm3d_m2e_az_kernel,
    fmm3d_m2e_rad_kernel,
    fmm3d_m2m_level_kernel,
    fmm3d_p2m_chg_kernel,
    fmm3d_p2m_yukawa_full_kernel,
    fmm3d_wigner_rot_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._lir_tree import (
    H_QUAD_TABLE as H_QUAD_TABLE,
    K_CHEB_TABLE as K_CHEB_TABLE,
    POW2_TABLE as POW2_TABLE,
    get_adaptive_lir_bundle,
)
from volumential.fmm._adaptive_fmm_kernels._p2p_list1 import (
    direct_p2p_2d_laplace_kernel,
    direct_p2p_3d_kernel,
    list1_p2p_2d_laplace_chg_pg2_kernel,
    list1_p2p_2d_laplace_full_kernel,
    list1_p2p_3d_chg_kernel,
    list1_p2p_3d_full_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._tables import (
    alt_sign_table,
    compute_miller_start,
    miller_3d_cf_coefs,
    pascal_binom_table,
    schmidt_adaptive_tables,
    select_yukawa_squaring_steps,
    wh8_and_xor8_tables,
)


__all__ = [
    "H_QUAD_TABLE", "K_CHEB_TABLE", "P2P_TILE_WIDTH", "POW2_TABLE",
    "_ADAPTIVE_FMM_KERNELS", "adaptive_fmm_schedule", "alt_sign_table",
    "bessel2d_m2l_level_kernel", "bessel2d_m2m_l2l_level_kernel",
    "build_adaptive_fmm_aot_kernels", "build_adaptive_fmm_external_modules",
    "compute_miller_start", "direct_p2p_2d_laplace_kernel",
    "direct_p2p_3d_kernel", "fmm3d_apply_diff_add_kernel",
    "fmm3d_diff_t_pack_kernel", "fmm3d_e2e_cone_kernel",
    "fmm3d_e2l_az_kernel", "fmm3d_e2l_rad_kernel", "fmm3d_l2l_level_kernel",
    "fmm3d_l2p_laplace_pg1_kernel", "fmm3d_l2p_laplace_pg2_kernel",
    "fmm3d_l2p_yukawa_pg2_kernel", "fmm3d_list3_m2p_kernel",
    "fmm3d_list4_p2l_kernel", "fmm3d_m2e_az_kernel", "fmm3d_m2e_rad_kernel",
    "fmm3d_m2m_level_kernel", "fmm3d_p2m_chg_kernel",
    "fmm3d_p2m_yukawa_full_kernel", "fmm3d_wigner_rot_kernel",
    "get_adaptive_lir_bundle", "lap2d_l2p_kernel", "lap2d_list3_m2p_kernel",
    "lap2d_list4_p2l_kernel", "lap2d_p2m_kernel",
    "list1_p2p_2d_laplace_chg_pg2_kernel", "list1_p2p_2d_laplace_full_kernel",
    "list1_p2p_3d_chg_kernel", "list1_p2p_3d_full_kernel",
    "miller_3d_cf_coefs", "native_c_adaptive_fmm_kernel",
    "pascal_binom_table", "schmidt_adaptive_tables",
    "select_yukawa_squaring_steps", "wh8_and_xor8_tables",
]
