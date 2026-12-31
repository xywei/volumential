# SPDX-License-Identifier: MIT
"""Symbolic plane-wave differential-operator lifting for ``TaylorM2L``."""

from __future__ import annotations

import contextlib

from volumential.fmm.taylor_m2l._lifting._engine import (
    MonomialLiftingDeviceOps,
    VectorLiftedTaylorM2LEngine,
    apply_cone_lifting_native_c,
    apply_cone_lifting_opencl,
    apply_cone_monopole_native_c,
    apply_cone_monopole_opencl,
    clear_lifting_compiled_cache,
    make_kelvin_vector_solver,
    make_laplace_gradient_solver,
    make_laplace_hessian_solver,
    make_stokeslet_vector_solver,
    upload_monomial_lifting_ops,
)
from volumential.fmm.taylor_m2l._lifting._kernels import (
    all_lifting_native_c_schedules,
    clear_lifting_native_c_cache,
    taylor_exp_lift_1ch_kernel,
    taylor_exp_lift_1ch_schedule,
    taylor_exp_lift_1ch_vec_kernel,
    taylor_exp_lift_1ch_vec_schedule,
    taylor_exp_lift_2ch_kernel,
    taylor_exp_lift_2ch_schedule,
    taylor_exp_lift_2ch_vec_kernel,
    taylor_exp_lift_2ch_vec_schedule,
)
from volumential.fmm.taylor_m2l._lifting._specs import (
    ConeLiftingSymbol,
    LiftedKernel,
    PlaneWaveLiftingSpec,
    SymbolicDiffOp,
    _extract_sumpy_axis_deriv_chain as _extract_sumpy_axis_deriv_chain,
    _global_to_local_perm as _global_to_local_perm,
    _local_deriv_2ch as _local_deriv_2ch,
    _mul_2ch as _mul_2ch,
    build_biharmonic_smooth_radial_nodes,
    diff_op_gradient,
    diff_op_hessian,
    diff_op_identity,
    diff_op_kelvin_biharmonic,
    diff_op_laplacian,
    diff_op_partial,
    diff_op_stokeslet_biharmonic,
    diff_op_stresslet_biharmonic,
    lifting_spec_from_diff_op,
    lifting_spec_kelvin_elasticity,
    lifting_spec_stokeslet,
    lifting_spec_stresslet,
    resolve_lifting_spec,
)


__all__ = [
    "ConeLiftingSymbol", "LiftedKernel", "MonomialLiftingDeviceOps",
    "PlaneWaveLiftingSpec", "SymbolicDiffOp", "VectorLiftedTaylorM2LEngine",
    "all_lifting_native_c_schedules", "apply_cone_lifting_native_c",
    "apply_cone_lifting_opencl", "apply_cone_monopole_native_c",
    "apply_cone_monopole_opencl", "build_biharmonic_smooth_radial_nodes",
    "clear_lifting_compiled_cache", "clear_lifting_native_c_cache",
    "diff_op_gradient", "diff_op_hessian", "diff_op_identity",
    "diff_op_kelvin_biharmonic", "diff_op_laplacian", "diff_op_partial",
    "diff_op_stokeslet_biharmonic", "diff_op_stresslet_biharmonic",
    "lifting_spec_from_diff_op", "lifting_spec_kelvin_elasticity",
    "lifting_spec_stokeslet", "lifting_spec_stresslet",
    "make_kelvin_vector_solver", "make_laplace_gradient_solver",
    "make_laplace_hessian_solver", "make_stokeslet_vector_solver",
    "resolve_lifting_spec", "taylor_exp_lift_1ch_kernel",
    "taylor_exp_lift_1ch_schedule", "taylor_exp_lift_1ch_vec_kernel",
    "taylor_exp_lift_1ch_vec_schedule", "taylor_exp_lift_2ch_kernel",
    "taylor_exp_lift_2ch_schedule", "taylor_exp_lift_2ch_vec_kernel",
    "taylor_exp_lift_2ch_vec_schedule", "upload_monomial_lifting_ops",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
