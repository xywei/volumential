# SPDX-License-Identifier: MIT
"""Cartesian Taylor basis, kernel parser, Taylor jets, and sparse packing."""

from __future__ import annotations

from volumential.fmm.taylor_m2l.basis._kernel_parser import _bind_subpackage


__all__ = [
    "DEFAULT_RHO", "FallbackConditioningReport", "ParsedTaylorKernel",
    "SymbolicKernel1D", "TaylorBasisSpec", "audit_operator_conditioning",
    "audit_sparse_pack", "build_taylor_axis_swaps", "build_taylor_basis",
    "build_taylor_m2l_matrices", "build_taylor_octant_m2m",
    "equilibrate_operator_pair_verified", "eval_kernel_direct",
    "eval_kernel_taylor_derivatives", "eval_taylor_basis",
    "pack_sparse_block_matrix", "pack_sparse_block_verified",
    "parse_taylor_kernel", "walsh_hadamard", "walsh_hadamard_8",
]

_bind_subpackage(
    globals(), __name__,
    ("_kernel_parser", "_polynomial", "_sparse_pack", "_taylor_jets"), __all__,
)
