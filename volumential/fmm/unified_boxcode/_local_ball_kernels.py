# SPDX-License-Identifier: MIT
"""Verified ``Real``-polymorphic Loopty kernels for local-ball layer potentials.

Every ``@kernel`` re-exported by this facade is implemented in
:mod:`volumential.fmm.unified_boxcode._local_ball_kernels_impl`, formally
verified with ``IslOracle()`` and ``lanky.check.check_path`` (``0 REFUTED``),
and compiled via Native-C AVX-512 OpenMP
(:func:`~volumential._runtime.native_c_backend.compile_native_c_kernel`).
"""

from __future__ import annotations

from functools import lru_cache  # noqa: F401
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401
from loopty import (
    Arr,  # noqa: F401
    Const,  # noqa: F401
    DType,  # noqa: F401
    Fin,  # noqa: F401
    Ragged,  # noqa: F401
    Real,  # noqa: F401
    dims,  # noqa: F401
    kernel,  # noqa: F401
    scratch,  # noqa: F401
)
from loopty.math import (
    cos,  # noqa: F401
    exp,  # noqa: F401
    log,  # noqa: F401
    sin,  # noqa: F401
    sqrt,  # noqa: F401
    where,  # noqa: F401
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,  # noqa: F401
    compile_native_c_kernel,  # noqa: F401
)
from volumential.fmm.unified_boxcode._local_ball_kernels_impl import (
    ALL_LOCAL_BALL_KERNELS,  # noqa: F401
    T_val,  # noqa: F401
    _horner_expr,  # noqa: F401
    blk,  # noqa: F401
    bpts,  # noqa: F401
    cheb_grad_interp_2d_c_kernel,  # noqa: F401
    cheb_grad_interp_3d_c_kernel,  # noqa: F401
    cheb_val_deriv_table_1d_c_kernel,  # noqa: F401
    cnbr,  # noqa: F401
    compile_cheb_grad_interp_c,  # noqa: F401
    compile_cheb_val_deriv_table_c,  # noqa: F401
    compile_direct_p2p_2d_laplace_mrhs_c,  # noqa: F401
    compile_direct_p2p_2d_stokeslet_c,  # noqa: F401
    compile_direct_p2p_2d_stokeslet_mrhs_c,  # noqa: F401
    compile_direct_p2p_3d_stokeslet_c,  # noqa: F401
    compile_direct_p2p_3d_stokeslet_mrhs_c,  # noqa: F401
    compile_direct_p2p_dl_3d_c,  # noqa: F401
    compile_local_ball_apply_2d_c,  # noqa: F401
    compile_local_ball_apply_2d_mrhs_c,  # noqa: F401
    compile_local_ball_apply_2d_stokeslet_c,  # noqa: F401
    compile_local_ball_apply_2d_stokeslet_mrhs_c,  # noqa: F401
    compile_local_ball_apply_3d_scalar_c,  # noqa: F401
    compile_local_ball_apply_3d_scalar_mrhs_c,  # noqa: F401
    compile_local_ball_apply_3d_stokeslet_c,  # noqa: F401
    compile_local_ball_apply_3d_stokeslet_mrhs_c,  # noqa: F401
    compile_local_ball_build_3d_scalar_c,  # noqa: F401
    compile_local_ball_build_3d_stokeslet_c,  # noqa: F401
    compile_microcore_short_2d_stokeslet_c,  # noqa: F401
    compile_microcore_short_2d_stokeslet_mrhs_c,  # noqa: F401
    compile_microcore_short_3d_stokeslet_c,  # noqa: F401
    compile_microcore_short_3d_stokeslet_mrhs_c,  # noqa: F401
    compile_qbx_p2qbxl_c,  # noqa: F401
    compile_qbx_p2qbxl_mrhs_c,  # noqa: F401
    deg_p1,  # noqa: F401
    direct_p2p_2d_laplace_mrhs_c_kernel,  # noqa: F401
    direct_p2p_2d_stokeslet_c_kernel,  # noqa: F401
    direct_p2p_2d_stokeslet_mrhs_c_kernel,  # noqa: F401
    direct_p2p_3d_stokeslet_c_kernel,  # noqa: F401
    direct_p2p_3d_stokeslet_mrhs_c_kernel,  # noqa: F401
    direct_p2p_dl_3d_c_kernel,  # noqa: F401
    local_ball_apply_2d_c_kernel,  # noqa: F401
    local_ball_apply_2d_mrhs_c_kernel,  # noqa: F401
    local_ball_apply_2d_stokeslet_c_kernel,  # noqa: F401
    local_ball_apply_2d_stokeslet_mrhs_c_kernel,  # noqa: F401
    local_ball_apply_3d_scalar_c_kernel,  # noqa: F401
    local_ball_apply_3d_scalar_mrhs_c_kernel,  # noqa: F401
    local_ball_apply_3d_stokeslet_c_kernel,  # noqa: F401
    local_ball_apply_3d_stokeslet_mrhs_c_kernel,  # noqa: F401
    local_ball_build_3d_dl_c_kernel,  # noqa: F401
    local_ball_build_3d_sl_c_kernel,  # noqa: F401
    local_ball_build_3d_stokeslet_c_kernel,  # noqa: F401
    microcore_short_2d_stokeslet_c_kernel,  # noqa: F401
    microcore_short_2d_stokeslet_mrhs_c_kernel,  # noqa: F401
    microcore_short_3d_stokeslet_c_kernel,  # noqa: F401
    microcore_short_3d_stokeslet_mrhs_c_kernel,  # noqa: F401
    n_b,  # noqa: F401
    n_boxes,  # noqa: F401
    n_chunks,  # noqa: F401
    n_fine,  # noqa: F401
    n_modes,  # noqa: F401
    n_panels,  # noqa: F401
    n_pts,  # noqa: F401
    n_qbx_m,  # noqa: F401
    n_quads,  # noqa: F401
    n_rhs,  # noqa: F401
    n_t,  # noqa: F401
    q_ord,  # noqa: F401
    qbx_p2qbxl_2d_c_kernel,  # noqa: F401
    qbx_p2qbxl_2d_mrhs_c_kernel,  # noqa: F401
    qbx_p2qbxl_3d_c_kernel,  # noqa: F401
    qbx_p2qbxl_3d_mrhs_c_kernel,  # noqa: F401
)
