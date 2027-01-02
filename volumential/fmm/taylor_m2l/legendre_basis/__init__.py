# SPDX-License-Identifier: MIT
"""Orthonormal PDE-conforming Legendre basis, M2M/L2L, and M2L operators."""

from __future__ import annotations

from volumential.fmm.taylor_m2l.basis._kernel_parser import _bind_subpackage


__all__ = [
    "AUTO_LEGENDRE_KB_THRESHOLD", "AUTO_LEGENDRE_ORDER_THRESHOLD",
    "LegendreBasisSpec", "LegendreBesselExpOperators", "LegendreLzDecoupling",
    "adjoint_pde_terms", "build_legendre_all_orthant_m2m",
    "build_legendre_axis_swaps", "build_legendre_basis",
    "build_legendre_bessel_exp_operators", "build_legendre_lz_decoupling",
    "build_legendre_m2l_matrices", "build_legendre_octant_m2m",
    "build_legendre_pde_basis", "build_legendre_svd_operators",
    "detect_pde_parity_axes", "eval_legendre_basis",
    "eval_legendre_m2p_kernel_mat", "eval_legendre_p2l_kernel_mat",
    "is_self_adjoint_pde", "legendre_coord_matrix_1d",
    "legendre_diff_matrix_1d", "legendre_diff_power_1d",
    "legendre_exp_moments_1d", "legendre_shift_matrix_1d",
    "normalize_pde_terms", "parse_symbolic_pde", "pde_order_from_terms",
    "resolve_basis_kind", "select_adaptive_orders_by_level",
]

_bind_subpackage(
    globals(), __name__,
    ("_ops_1d", "_pde_basis", "_transforms", "_collocation_svd", "_bessel_exp"),
    __all__,
)
