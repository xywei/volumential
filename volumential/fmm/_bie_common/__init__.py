# SPDX-License-Identifier: MIT
"""Shared core primitives for surface BIE, OMG-BIE, BBQ, and UTS solvers."""

from __future__ import annotations

from volumential.fmm._bie_common.dispatch import (
    DEFAULT_EXTRA_CFLAGS,
    DUMMY_C128,
    DUMMY_F64,
    DUMMY_I32,
    DUMMY_I64,
    as_c128,
    as_f64,
    as_i32,
    as_i64,
    as_rc,
    compile_stage_bundle,
    make_cached_registry,
    make_rows,
    pack_csr,
    rc_pair,
    split_f64,
    thread_scope,
)
from volumential.fmm._bie_common.quadrature import (
    barycentric_weights_1d,
    build_polar_sinh_rule,
    cached_bary_data,
    cached_leggauss,
    eval_intrinsic_patch_chart,
    eval_intrinsic_patch_chart_batched,
    eval_patch_tensor_grid,
    gl_sphere_quadrature,
    lagrange_1d_val_deriv,
    lagrange_tables_padded,
    psi_rule,
    sinh_1d_rule,
    spectral_grid_transfer_1d,
)
from volumential.fmm._bie_common.solvers import (
    check_dl_constant_identity,
    precond_timings,
    run_pcg,
    run_right_precond_gmres,
    svd_truncate_matrix,
)
from volumential.fmm._bie_common.special_lir import (
    MAX_MODES,
    MAX_ORDER,
    MAX_ORDER_P2,
    build_sh_tables,
    spherical_ij_sub,
    spherical_in_sub,
    spherical_jn_sub,
    spherical_kn_sub,
    spherical_yn_sub,
)


__all__ = [
    "DEFAULT_EXTRA_CFLAGS", "DUMMY_C128", "DUMMY_F64", "DUMMY_I32", "DUMMY_I64",
    "MAX_MODES", "MAX_ORDER", "MAX_ORDER_P2", "as_c128", "as_f64", "as_i32",
    "as_i64", "as_rc", "barycentric_weights_1d", "build_polar_sinh_rule",
    "build_sh_tables", "cached_bary_data", "cached_leggauss",
    "check_dl_constant_identity", "compile_stage_bundle",
    "eval_intrinsic_patch_chart", "eval_intrinsic_patch_chart_batched",
    "eval_patch_tensor_grid", "gl_sphere_quadrature", "lagrange_1d_val_deriv",
    "lagrange_tables_padded", "make_cached_registry", "make_rows", "pack_csr",
    "precond_timings", "psi_rule", "rc_pair", "run_pcg",
    "run_right_precond_gmres", "sinh_1d_rule", "spectral_grid_transfer_1d",
    "spherical_ij_sub", "spherical_in_sub", "spherical_jn_sub",
    "spherical_kn_sub", "spherical_yn_sub", "split_f64", "svd_truncate_matrix",
    "thread_scope",
]
