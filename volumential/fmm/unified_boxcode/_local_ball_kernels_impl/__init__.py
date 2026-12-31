# SPDX-License-Identifier: MIT
"""Internal subpackage implementing local-ball layer-potential Loopty kernels."""

from __future__ import annotations

from volumential.fmm.unified_boxcode._local_ball_kernels_impl._build_apply import (
    local_ball_apply_2d_c_kernel as local_ball_apply_2d_c_kernel,
    local_ball_apply_2d_mrhs_c_kernel as local_ball_apply_2d_mrhs_c_kernel,
    local_ball_apply_2d_stokeslet_c_kernel,  # noqa: F401
    local_ball_apply_2d_stokeslet_mrhs_c_kernel,  # noqa: F401
    local_ball_apply_3d_scalar_c_kernel as local_ball_apply_3d_scalar_c_kernel,
    local_ball_apply_3d_scalar_mrhs_c_kernel,  # noqa: F401
    local_ball_apply_3d_stokeslet_c_kernel,  # noqa: F401
    local_ball_apply_3d_stokeslet_mrhs_c_kernel,  # noqa: F401
    local_ball_build_3d_dl_c_kernel as local_ball_build_3d_dl_c_kernel,
    local_ball_build_3d_sl_c_kernel as local_ball_build_3d_sl_c_kernel,
    local_ball_build_3d_stokeslet_c_kernel,  # noqa: F401
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._cheb_qbx import (
    cheb_grad_interp_2d_c_kernel as cheb_grad_interp_2d_c_kernel,
    cheb_grad_interp_3d_c_kernel as cheb_grad_interp_3d_c_kernel,
    cheb_val_deriv_table_1d_c_kernel as cheb_val_deriv_table_1d_c_kernel,
    qbx_p2qbxl_2d_c_kernel as qbx_p2qbxl_2d_c_kernel,
    qbx_p2qbxl_2d_mrhs_c_kernel as qbx_p2qbxl_2d_mrhs_c_kernel,
    qbx_p2qbxl_3d_c_kernel as qbx_p2qbxl_3d_c_kernel,
    qbx_p2qbxl_3d_mrhs_c_kernel as qbx_p2qbxl_3d_mrhs_c_kernel,
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._common import (
    T_val as T_val,
    _horner_expr as _horner_expr,
    blk as blk,
    bpts as bpts,
    cnbr as cnbr,
    deg_p1 as deg_p1,
    n_b as n_b,
    n_boxes as n_boxes,
    n_chunks as n_chunks,
    n_fine as n_fine,
    n_modes as n_modes,
    n_panels as n_panels,
    n_pts as n_pts,
    n_qbx_m as n_qbx_m,
    n_quads as n_quads,
    n_rhs as n_rhs,
    n_t as n_t,
    q_ord as q_ord,
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._compile import (
    ALL_LOCAL_BALL_KERNELS as ALL_LOCAL_BALL_KERNELS,
    compile_cheb_grad_interp_c as compile_cheb_grad_interp_c,
    compile_cheb_val_deriv_table_c as compile_cheb_val_deriv_table_c,
    compile_direct_p2p_2d_laplace_mrhs_c as compile_direct_p2p_2d_laplace_mrhs_c,
    compile_direct_p2p_2d_stokeslet_c as compile_direct_p2p_2d_stokeslet_c,
    compile_direct_p2p_2d_stokeslet_mrhs_c,  # noqa: F401
    compile_direct_p2p_3d_stokeslet_c as compile_direct_p2p_3d_stokeslet_c,
    compile_direct_p2p_3d_stokeslet_mrhs_c,  # noqa: F401
    compile_direct_p2p_dl_3d_c as compile_direct_p2p_dl_3d_c,
    compile_local_ball_apply_2d_c as compile_local_ball_apply_2d_c,
    compile_local_ball_apply_2d_mrhs_c as compile_local_ball_apply_2d_mrhs_c,
    compile_local_ball_apply_2d_stokeslet_c,  # noqa: F401
    compile_local_ball_apply_2d_stokeslet_mrhs_c,  # noqa: F401
    compile_local_ball_apply_3d_scalar_c as compile_local_ball_apply_3d_scalar_c,
    compile_local_ball_apply_3d_scalar_mrhs_c,  # noqa: F401
    compile_local_ball_apply_3d_stokeslet_c,  # noqa: F401
    compile_local_ball_apply_3d_stokeslet_mrhs_c,  # noqa: F401
    compile_local_ball_build_3d_scalar_c as compile_local_ball_build_3d_scalar_c,
    compile_local_ball_build_3d_stokeslet_c,  # noqa: F401
    compile_microcore_short_2d_stokeslet_c,  # noqa: F401
    compile_microcore_short_2d_stokeslet_mrhs_c,  # noqa: F401
    compile_microcore_short_3d_stokeslet_c,  # noqa: F401
    compile_microcore_short_3d_stokeslet_mrhs_c,  # noqa: F401
    compile_qbx_p2qbxl_c as compile_qbx_p2qbxl_c,
    compile_qbx_p2qbxl_mrhs_c as compile_qbx_p2qbxl_mrhs_c,
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl._p2p import (
    direct_p2p_2d_laplace_mrhs_c_kernel as direct_p2p_2d_laplace_mrhs_c_kernel,
    direct_p2p_2d_stokeslet_c_kernel as direct_p2p_2d_stokeslet_c_kernel,
    direct_p2p_2d_stokeslet_mrhs_c_kernel,  # noqa: F401
    direct_p2p_3d_stokeslet_c_kernel as direct_p2p_3d_stokeslet_c_kernel,
    direct_p2p_3d_stokeslet_mrhs_c_kernel,  # noqa: F401
    direct_p2p_dl_3d_c_kernel as direct_p2p_dl_3d_c_kernel,
    microcore_short_2d_stokeslet_c_kernel,  # noqa: F401
    microcore_short_2d_stokeslet_mrhs_c_kernel,  # noqa: F401
    microcore_short_3d_stokeslet_c_kernel,  # noqa: F401
    microcore_short_3d_stokeslet_mrhs_c_kernel,  # noqa: F401
)
