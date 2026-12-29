# SPDX-License-Identifier: MIT
"""Symbolic plane-wave differential-operator lifting for ``TaylorM2L``.

In the diagonal ``monomial_exp`` plane-wave basis, every constant-coefficient
differential operator :math:`D(\\nabla) = \\sum_{\\boldsymbol{\\alpha}}
c_{\\boldsymbol{\\alpha}} \\partial^{\\boldsymbol{\\alpha}}` acting on a
scalar Green's function (2D/3D Laplace, 2D/3D Yukawa, 3D Biharmonic, or the
2D 2-channel biharmonic Stokes/Kelvin/Stresslet representation) lifts to exact
pointwise multiplication in exponential space:

- **1-channel (2nd-order PDE)**:
  :math:`\\hat{V}_{\\mu} \\mapsto D_{\\text{cone}}(i\\mathbf{k}_{\\perp,\\mu},
  -s\\,s_{\\mu})\\, \\hat{V}_{\\mu}`.
- **2-channel (4th-order Biharmonic / Stokeslet / Kelvin / Stresslet)**:
  axial differentiation acts as the exact upper-triangular :math:`2\\times 2`
  Jordan block

  .. math::

      \\mathcal{D}_w = (-s\\lambda)
      \\begin{pmatrix} 1 & -1 \\\\ 0 & 1 \\end{pmatrix},

  yielding exact symbolic :math:`2\\times 2` upper-triangular channel lifting
  :math:`(V_0, V_1) \\mapsto (S_{00} V_0 + S_{01} V_1,\\; S_{11} V_1)` across
  all :math:`2d` cones while sharing a single scalar ``T2E``/``E2E`` basis and
  quadrature table across all vector/tensor components.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence as Sequence
from typing import TYPE_CHECKING, Any as Any

import numpy as np  # noqa: F401


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None

from volumential.fmm.taylor_m2l._lifting._diff_ops import (
    LiftedKernel,
    SymbolicDiffOp,
    _canonicalize_diff_terms as _canonicalize_diff_terms,
    diff_op_gradient,
    diff_op_hessian,
    diff_op_identity,
    diff_op_kelvin_biharmonic,
    diff_op_laplacian,
    diff_op_partial,
    diff_op_stokeslet_biharmonic,
    diff_op_stresslet_biharmonic,
)
from volumential.fmm.taylor_m2l._lifting._dispatch import (
    MonomialLiftingDeviceOps,
    _build_vector_lifting_tables as _build_vector_lifting_tables,
    _VectorConeLiftingTables as _VectorConeLiftingTables,
    apply_cone_lifting_native_c,
    apply_cone_lifting_opencl,
    apply_cone_monopole_native_c,
    apply_cone_monopole_opencl,
    upload_monomial_lifting_ops,
)
from volumential.fmm.taylor_m2l._lifting._engine import (
    VectorLiftedTaylorM2LEngine,
    clear_lifting_compiled_cache,
    make_kelvin_vector_solver,
    make_laplace_gradient_solver,
    make_laplace_hessian_solver,
    make_stokeslet_vector_solver,
)
from volumential.fmm.taylor_m2l._lifting._kernels import (
    T_mat as T_mat,
    T_out as T_out,
    T_val as T_val,
    _build_lift_1ch_c_sched as _build_lift_1ch_c_sched,
    _build_lift_1ch_vec_c_sched as _build_lift_1ch_vec_c_sched,
    _build_lift_2ch_c_sched as _build_lift_2ch_c_sched,
    _build_lift_2ch_vec_c_sched as _build_lift_2ch_vec_c_sched,
    _lift_1ch_acc_sched as _lift_1ch_acc_sched,
    _lift_1ch_c_knl as _lift_1ch_c_knl,
    _lift_1ch_vec_c_knl as _lift_1ch_vec_c_knl,
    _lift_2ch_acc_sched as _lift_2ch_acc_sched,
    _lift_2ch_c_knl as _lift_2ch_c_knl,
    _lift_2ch_vec_c_knl as _lift_2ch_vec_c_knl,
    all_lifting_native_c_schedules,
    clear_lifting_native_c_cache,
    n_boxes as n_boxes,
    n_exp as n_exp,
    n_out_comp as n_out_comp,
    n_src_comp as n_src_comp,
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
    PlaneWaveLiftingSpec,
    _eval_diff_op_1ch_cone as _eval_diff_op_1ch_cone,
    _eval_diff_op_2ch_cone as _eval_diff_op_2ch_cone,
    _extract_sumpy_axis_deriv_chain as _extract_sumpy_axis_deriv_chain,
    _global_to_local_perm as _global_to_local_perm,
    _local_deriv_1ch as _local_deriv_1ch,
    _local_deriv_2ch as _local_deriv_2ch,
    _mul_2ch as _mul_2ch,
    _pack_cone_sym_1ch as _pack_cone_sym_1ch,
    _pack_cone_sym_2ch as _pack_cone_sym_2ch,
    build_biharmonic_smooth_radial_nodes,
    lifting_spec_from_diff_op,
    lifting_spec_kelvin_elasticity,
    lifting_spec_stokeslet,
    lifting_spec_stresslet,
    resolve_lifting_spec,
)


__all__ = [
    "ConeLiftingSymbol",
    "LiftedKernel",
    "MonomialLiftingDeviceOps",
    "PlaneWaveLiftingSpec",
    "SymbolicDiffOp",
    "VectorLiftedTaylorM2LEngine",
    "all_lifting_native_c_schedules",
    "apply_cone_lifting_native_c",
    "apply_cone_lifting_opencl",
    "apply_cone_monopole_native_c",
    "apply_cone_monopole_opencl",
    "build_biharmonic_smooth_radial_nodes",
    "clear_lifting_compiled_cache",
    "clear_lifting_native_c_cache",
    "diff_op_gradient",
    "diff_op_hessian",
    "diff_op_identity",
    "diff_op_kelvin_biharmonic",
    "diff_op_laplacian",
    "diff_op_partial",
    "diff_op_stokeslet_biharmonic",
    "diff_op_stresslet_biharmonic",
    "lifting_spec_from_diff_op",
    "lifting_spec_kelvin_elasticity",
    "lifting_spec_stokeslet",
    "lifting_spec_stresslet",
    "make_kelvin_vector_solver",
    "make_laplace_gradient_solver",
    "make_laplace_hessian_solver",
    "make_stokeslet_vector_solver",
    "resolve_lifting_spec",
    "taylor_exp_lift_1ch_kernel",
    "taylor_exp_lift_1ch_schedule",
    "taylor_exp_lift_1ch_vec_kernel",
    "taylor_exp_lift_1ch_vec_schedule",
    "taylor_exp_lift_2ch_kernel",
    "taylor_exp_lift_2ch_schedule",
    "taylor_exp_lift_2ch_vec_kernel",
    "taylor_exp_lift_2ch_vec_schedule",
    "upload_monomial_lifting_ops",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
