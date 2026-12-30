# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and AOT bundle builders for ``adaptive_native_fmm``.

Provides precision-generic (``DType``), multi-target (Native-C, OpenCL,
WebAssembly) Loopty ``@kernel`` definitions, checked :class:`~loopty.Schedule`
builders, dense AOT bundle builders for :mod:`volumential._native`, and
explicit :class:`~loopty.backends.aot.AOTExternalCModule` helpers for the
non-polyhedral dynamic-arena adaptive tree builder and 2D cylindrical
Bessel/Hankel special-function evaluators.

Kernel families
---------------
1. **Direct & List-1 P2P** (2D/3D Laplace and 3D Yukawa; charges, dipoles,
   ``pg in {1, 2}``),
2. **3D Far-Field** (Cartesian Schmidt solid-harmonic ``P2M``, Walsh--Hadamard
   8-child ``M2M``/``L2L``, 6-cone diagonal plane-wave ``M2L`` with Wigner
   axis rotations, exact List-3 ``M2P``, List-4 ``P2L``, and ``L2P``), and
3. **2D Far-Field** (scaled complex Cauchy ``P2M``/``M2M``/``M2L``/List-3/
   List-4/``L2L``/``L2P`` for Laplace, and batched Graf ``M2M``/``L2L``/``M2L``
   for 2D Yukawa & Helmholtz).
"""

from __future__ import annotations

import contextlib
import math as math
from functools import lru_cache as lru_cache
from typing import Any as Any

import numpy as np  # noqa: F401
from loopty import (
    Arr as Arr,
    Const as Const,
    Distinct as Distinct,
    DType as DType,
    Fin as Fin,
    Ragged as Ragged,
    Schedule as Schedule,
    dims as dims,
    kernel as kernel,
    let as let,
    reduce_sum as reduce_sum,
    scratch as scratch,
)
from loopty.math import (
    cast as cast,
    exp as exp,
    fmax as fmax,
    log as log,
    sinh as sinh,
    sqrt as sqrt,
    where as where,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel as NativeCKernel,
    compile_native_c_kernel as compile_native_c_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._builders import (
    _ADAPTIVE_FMM_KERNELS as _ADAPTIVE_FMM_KERNELS,
    _PAR_LOOP_BY_KIND as _PAR_LOOP_BY_KIND,
    _apply_adaptive_fmm_assumptions as _apply_adaptive_fmm_assumptions,
    _specialize_adaptive_fmm_kernel as _specialize_adaptive_fmm_kernel,
    adaptive_fmm_schedule,
    build_adaptive_fmm_aot_kernels,
    native_c_adaptive_fmm_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._common import (
    _EXP_HORNER_C10 as _EXP_HORNER_C10,
    P2P_TILE_WIDTH as _P2P_TILE_WIDTH,
    _cone_neg_af as _cone_neg_af,
    _cone_pos_af as _cone_pos_af,
    _emit_eval_sh_2d_to_flat as _emit_eval_sh_2d_to_flat,
    _emit_reduced_bessel_i_3d_cf as _emit_reduced_bessel_i_3d_cf,
    _emit_reduced_bessel_k_3d as _emit_reduced_bessel_k_3d,
    _fast_inv_sqrt_expr as _fast_inv_sqrt_expr,
    _horner_exp10 as _horner_exp10,
    _l2_nbrs_af as _l2_nbrs_af,
    _l3_boxes_af as _l3_boxes_af,
    _l4_tiles_af as _l4_tiles_af,
    _leaf_pts_af as _leaf_pts_af,
    _n_act_af as _n_act_af,
    _n_act_s_af as _n_act_s_af,
    _n_act_t_af as _n_act_t_af,
    _n_bn_af as _n_bn_af,
    _n_boxes_af as _n_boxes_af,
    _n_bw_af as _n_bw_af,
    _n_ch_af as _n_ch_af,
    _n_ch_im_af as _n_ch_im_af,
    _n_ch_re_af as _n_ch_re_af,
    _n_cneg_af as _n_cneg_af,
    _n_cpos_af as _n_cpos_af,
    _n_exp_af as _n_exp_af,
    _n_ke_af as _n_ke_af,
    _n_ko_af as _n_ko_af,
    _n_lam_af as _n_lam_af,
    _n_leaves_af as _n_leaves_af,
    _n_m2d_af as _n_m2d_af,
    _n_mil_af as _n_mil_af,
    _n_ord1_af as _n_ord1_af,
    _n_ord_af as _n_ord_af,
    _n_sh_af as _n_sh_af,
    _n_src_af as _n_src_af,
    _n_stiles_af as _n_stiles_af,
    _n_tgt_af as _n_tgt_af,
    _n_ttiles_af as _n_ttiles_af,
    _ring_modes_af as _ring_modes_af,
    _T_af as _T_af,
    _tile_nbrs_af as _tile_nbrs_af,
)
from volumential.fmm._adaptive_fmm_kernels._external_bessel2d_c import (
    _ADAPTIVE_BESSEL2D_SPECIAL_C_SOURCE as _ADAPTIVE_BESSEL2D_SPECIAL_C_SOURCE,
)
from volumential.fmm._adaptive_fmm_kernels._external_modules import (
    build_adaptive_fmm_external_modules,
)
from volumential.fmm._adaptive_fmm_kernels._external_tree_c import (
    _ADAPTIVE_TREE_C_SOURCE as _ADAPTIVE_TREE_C_SOURCE,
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
    fmm3d_p2m_laplace_chg_kernel,
    fmm3d_p2m_yukawa_chg_kernel,
    fmm3d_p2m_yukawa_full_kernel,
    fmm3d_wigner_rot_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._p2p_list1 import (
    direct_p2p_2d_laplace_kernel,
    direct_p2p_3d_kernel,
    list1_p2p_2d_laplace_chg_pg2_kernel,
    list1_p2p_2d_laplace_full_kernel,
    list1_p2p_3d_laplace_chg_pg2_kernel,
    list1_p2p_3d_laplace_full_kernel,
    list1_p2p_3d_yukawa_exact_full_kernel,
    list1_p2p_3d_yukawa_ss_chg_pg2_kernel,
    list1_p2p_3d_yukawa_ss_full_kernel,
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


#: Fixed SIMD tile width for adaptive List-1/3/4 tiled P2P kernels.
P2P_TILE_WIDTH: int = _P2P_TILE_WIDTH


__all__ = [
    "P2P_TILE_WIDTH",
    "_ADAPTIVE_FMM_KERNELS",
    "adaptive_fmm_schedule",
    "alt_sign_table",
    "bessel2d_m2l_level_kernel",
    "bessel2d_m2m_l2l_level_kernel",
    "build_adaptive_fmm_aot_kernels",
    "build_adaptive_fmm_external_modules",
    "compute_miller_start",
    "direct_p2p_2d_laplace_kernel",
    "direct_p2p_3d_kernel",
    "fmm3d_apply_diff_add_kernel",
    "fmm3d_diff_t_pack_kernel",
    "fmm3d_e2e_cone_kernel",
    "fmm3d_e2l_az_kernel",
    "fmm3d_e2l_rad_kernel",
    "fmm3d_l2l_level_kernel",
    "fmm3d_l2p_laplace_pg1_kernel",
    "fmm3d_l2p_laplace_pg2_kernel",
    "fmm3d_l2p_yukawa_pg2_kernel",
    "fmm3d_list3_m2p_kernel",
    "fmm3d_list4_p2l_kernel",
    "fmm3d_m2e_az_kernel",
    "fmm3d_m2e_rad_kernel",
    "fmm3d_m2m_level_kernel",
    "fmm3d_p2m_laplace_chg_kernel",
    "fmm3d_p2m_yukawa_chg_kernel",
    "fmm3d_p2m_yukawa_full_kernel",
    "fmm3d_wigner_rot_kernel",
    "lap2d_l2p_kernel",
    "lap2d_list3_m2p_kernel",
    "lap2d_list4_p2l_kernel",
    "lap2d_p2m_kernel",
    "list1_p2p_2d_laplace_chg_pg2_kernel",
    "list1_p2p_2d_laplace_full_kernel",
    "list1_p2p_3d_laplace_chg_pg2_kernel",
    "list1_p2p_3d_laplace_full_kernel",
    "list1_p2p_3d_yukawa_exact_full_kernel",
    "list1_p2p_3d_yukawa_ss_chg_pg2_kernel",
    "list1_p2p_3d_yukawa_ss_full_kernel",
    "miller_3d_cf_coefs",
    "native_c_adaptive_fmm_kernel",
    "pascal_binom_table",
    "schmidt_adaptive_tables",
    "select_yukawa_squaring_steps",
    "wh8_and_xor8_tables",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib, _P2P_TILE_WIDTH
