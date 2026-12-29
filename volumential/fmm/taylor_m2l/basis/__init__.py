# SPDX-License-Identifier: MIT
"""Universal symbolic PDE-compressed Cartesian Taylor basis and tree operators.

Provides the dimension-generic (:math:`d \\in \\{1, 2, 3\\}`) mathematical core
of Wave-11:

- **Canonical PDE-Compressed Cartesian Taylor Basis** (:class:`TaylorBasisSpec`):
  Compresses :math:`d`-dimensional Cartesian Taylor expansions of order
  :math:`p` by eliminating derivatives along the last coordinate axis via the
  exact constant-coefficient PDE recurrence:

  - ``dim=1``: 2 modes for 2nd-order ODEs (1D Laplace, Yukawa, Helmholtz),
    4 modes for 4th-order ODEs (1D Biharmonic :math:`|x|^3`), and :math:`p + 1`
    modes for arbitrary smooth non-PDE kernels.
  - ``dim=2``: :math:`2p + 1` modes for 2nd-order PDEs (2D Laplace
    :math:`\\ln r`, 2D Yukawa :math:`K_0(\\kappa r)`, 2D Helmholtz
    :math:`H_0^{(1)}(kr)`), :math:`4p - 2` modes (exact :math:`\\binom{p+2}{2}
    - \\binom{p-2}{2}` for :math:`p \\ge 4`) for 4th-order PDEs (2D Biharmonic
    :math:`r^2 \\ln r`, 2D Stokeslet), and :math:`\\binom{p+2}{2}` modes for
    arbitrary symbolic kernels.
  - ``dim=3``: :math:`(p + 1)^2` modes for 2nd-order PDEs, :math:`(p + 1)^2 +
    (p - 1)^2` modes for 4th-order PDEs (:math:`p \\ge 4`), and
    :math:`\\binom{p + 3}{3}` modes for arbitrary symbolic :mod:`sumpy`
    kernels.

- **Equilibrated Exact Basis Scaling**: Normalizes each basis function by its
  :math:`L^2([-\\tfrac{1}{2}, \\tfrac{1}{2}]^d)` norm while preserving exact
  :math:`B_d` orthant parity :math:`\\{\\pm 1\\}^d`.
- **Exact :math:`O(N^d)` Multivariate Taylor Derivative Recurrence**
  (:func:`eval_kernel_taylor_derivatives`): Evaluates exact scaled derivatives
  :math:`D^{\\boldsymbol{\\alpha}} G_b(\\mathbf{d}) / \\boldsymbol{\\alpha}!`
  for 1D, 2D, and 3D Laplace, Yukawa, Helmholtz, Biharmonic, Stokeslet,
  Elasticity, and arbitrary symbolic kernels.
- **:math:`2^d`-Reduced Orthant Butterfly M2M/L2L**
  (:func:`build_taylor_octant_m2m`, :func:`walsh_hadamard`): Exact canonical
  ``(+, ..., +)`` child-to-parent shift matrix with zero matrix inversion.
- **Exact Degree-Block Cartesian Axis Swaps** (:func:`build_taylor_axis_swaps`):
  Maps the canonical primary-axis cone frame to transverse axis cones with zero
  Wigner :math:`d`-matrices or special functions.
"""


from __future__ import annotations

import contextlib
from typing import Any as Any, Literal as Literal

import numpy as np  # noqa: F401

from volumential.fmm.taylor_m2l.basis._kernel_parser import (
    DEFAULT_RHO as _DEFAULT_RHO,
    ParsedTaylorKernel,
    SymbolicKernel1D,
    _check_taylor_dim as _check_taylor_dim,
    _parse_1d_kernel as _parse_1d_kernel,
    parse_taylor_kernel,
)
from volumential.fmm.taylor_m2l.basis._polynomial import (
    TaylorBasisSpec,
    _build_full_binomial_shift_cached as _build_full_binomial_shift_cached,
    _build_taylor_axis_swaps_cached as _build_taylor_axis_swaps_cached,
    _build_taylor_basis_cached as _build_taylor_basis_cached,
    _build_taylor_octant_m2m_cached as _build_taylor_octant_m2m_cached,
    _canonical_full_multi_indices as _canonical_full_multi_indices,
    _quantize_sigma as _quantize_sigma,
    build_taylor_axis_swaps,
    build_taylor_basis,
    build_taylor_octant_m2m,
    eval_taylor_basis,
    walsh_hadamard,
    walsh_hadamard_8,
)
from volumential.fmm.taylor_m2l.basis._sparse_pack import (
    FallbackConditioningReport,
    _pack_sparse_verified_fallback as _pack_sparse_verified_fallback,
    audit_operator_conditioning,
    audit_sparse_pack,
    equilibrate_operator_pair_verified,
    pack_sparse_block_matrix,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.basis._taylor_jets import (
    _apply_sumpy_source_derivs as _apply_sumpy_source_derivs,
    _deriv_shift_taylor as _deriv_shift_taylor,
    _deriv_shift_taylor_2d as _deriv_shift_taylor_2d,
    _eval_kernel_taylor_derivatives_1d as _eval_kernel_taylor_derivatives_1d,
    _eval_kernel_taylor_derivatives_2d as _eval_kernel_taylor_derivatives_2d,
    _eval_sympy_taylor_jet_1d as _eval_sympy_taylor_jet_1d,
    _symbolic_kernel_callable as _symbolic_kernel_callable,
    _taylor_bessel_2d_batch as _taylor_bessel_2d_batch,
    _taylor_exp_over_r_batch as _taylor_exp_over_r_batch,
    _taylor_log_r_2d_batch as _taylor_log_r_2d_batch,
    _taylor_power_r_batch as _taylor_power_r_batch,
    _taylor_r2_log_r_2d_batch as _taylor_r2_log_r_2d_batch,
    _try_eval_deriv_chain_taylor as _try_eval_deriv_chain_taylor,
    build_taylor_m2l_matrices,
    eval_kernel_direct,
    eval_kernel_taylor_derivatives,
)


#: Default box half-extent scale (0.5).
DEFAULT_RHO: float = _DEFAULT_RHO


__all__ = [
    "DEFAULT_RHO",
    "FallbackConditioningReport",
    "ParsedTaylorKernel",
    "SymbolicKernel1D",
    "TaylorBasisSpec",
    "audit_operator_conditioning",
    "audit_sparse_pack",
    "build_taylor_axis_swaps",
    "build_taylor_basis",
    "build_taylor_m2l_matrices",
    "build_taylor_octant_m2m",
    "equilibrate_operator_pair_verified",
    "eval_kernel_direct",
    "eval_kernel_taylor_derivatives",
    "eval_taylor_basis",
    "pack_sparse_block_matrix",
    "pack_sparse_block_verified",
    "parse_taylor_kernel",
    "walsh_hadamard",
    "walsh_hadamard_8",
]


for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
