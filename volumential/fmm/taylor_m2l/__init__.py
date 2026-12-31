# SPDX-License-Identifier: MIT
"""Wave-11 Symbolic Cartesian Taylor 6-Cone Volume FMM Subpackage.

Combines universal symbolic PDE-compressed Cartesian Taylor expansions
(Laplace, Yukawa, Helmholtz, Biharmonic, Stokeslet, Elasticity, and arbitrary
:mod:`sumpy` kernels) with three structural speedups implemented in formally
verified ``Real``-polymorphic :mod:`loopty` kernels:

1. 8x-reduced :math:`B_3` Walsh--Hadamard octant butterfly ``M2M`` / ``L2L``.
2. Exact degree-block Cartesian axis swaps (:math:`\\pm z \\leftrightarrow \\pm y,
   \\pm x`).
3. Two pluggable :math:`O(p^2)` 6-cone M2L compressors sharing one Loopty
   runtime: flagship register-resident ``m2l_mode="monomial_exp"`` and
   universal ``m2l_mode="svd"``.
"""

from __future__ import annotations

import importlib
from typing import Any


_KERNEL_STEMS = (
    "biharmonic_monopole_csr", "dense_matvec", "dense_matvec_complex",
    "e2e_biharmonic_sep_csr", "e2e_merge", "e2e_sep_csr", "e2e_sep_fp16_csr",
    "e2e_split_y", "e2e_split_z", "e2t_azimuthal_rec", "e2t_bessel_radial",
    "e2t_biharmonic_radial_horner", "e2t_radial_horner", "gather_box_weights",
    "l2l_apply_wh", "l2p_volume", "list34_csr", "m2m_apply_wh",
    "octant_wh_backward", "octant_wh_forward", "p2m_volume", "scatter_box_pot",
    "sparse_apply", "svd_m2l_complex_csr", "svd_m2l_csr", "t2e_azimuthal_rec",
    "t2e_bessel_radial", "t2e_biharmonic_radial_horner", "t2e_radial_horner",
)

_LAZY_EXPORT_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "volumential.fmm.taylor_m2l._helmholtz_exp",
        (
            "HELMHOLTZ_MONOMIAL_EXP_MAX_KB", "HelmholtzPropQuadratureRule",
            "build_helmholtz_prop_quadrature", "helmholtz_supports_monomial_exp",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.basis",
        (
            "DEFAULT_RHO", "FallbackConditioningReport", "ParsedTaylorKernel",
            "SymbolicKernel1D", "TaylorBasisSpec", "audit_operator_conditioning",
            "audit_sparse_pack", "build_taylor_axis_swaps", "build_taylor_basis",
            "build_taylor_m2l_matrices", "build_taylor_octant_m2m",
            "equilibrate_operator_pair_verified", "eval_kernel_direct",
            "eval_kernel_taylor_derivatives", "eval_taylor_basis",
            "pack_sparse_block_matrix", "pack_sparse_block_verified",
            "parse_taylor_kernel", "walsh_hadamard", "walsh_hadamard_8",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.engine",
        (
            "TaylorM2LConfig", "TaylorM2LFarFieldEngine",
            "TaylorM2LPDEConformingEngine", "make_taylor_m2l_solver",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.kernels",
        (
            "clear_compiled_cache", "taylor_list34_csr_cpu_kernel",
            *(
                f"taylor_{s}_{k}"
                for s in _KERNEL_STEMS
                for k in ("kernel", "schedule")
            ),
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.legendre_basis",
        (
            "AUTO_LEGENDRE_KB_THRESHOLD", "AUTO_LEGENDRE_ORDER_THRESHOLD",
            "LegendreBasisSpec", "LegendreBesselExpOperators",
            "LegendreLzDecoupling", "adjoint_pde_terms",
            "build_legendre_all_orthant_m2m", "build_legendre_axis_swaps",
            "build_legendre_basis", "build_legendre_bessel_exp_operators",
            "build_legendre_lz_decoupling", "build_legendre_m2l_matrices",
            "build_legendre_octant_m2m", "build_legendre_pde_basis",
            "build_legendre_svd_operators", "detect_pde_parity_axes",
            "eval_legendre_basis", "eval_legendre_m2p_kernel_mat",
            "eval_legendre_p2l_kernel_mat", "is_self_adjoint_pde",
            "legendre_coord_matrix_1d", "legendre_diff_matrix_1d",
            "legendre_diff_power_1d", "legendre_exp_moments_1d",
            "legendre_shift_matrix_1d", "normalize_pde_terms",
            "parse_symbolic_pde", "pde_order_from_terms", "resolve_basis_kind",
            "select_adaptive_orders_by_level",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.operators",
        (
            "CONE_AXIS", "CONE_NAMES", "CONE_SIGN", "MonomialExpOperators",
            "SVDConePairOps", "SVDOperators", "TaylorQuadratureRule",
            "build_monomial_exp_operators", "build_svd_operators",
            "build_taylor_quadrature", "canonical_list2_cone_tables",
            "classify_list2_offset", "compute_m2l_memory_metrics",
            "cone_names_for_dim", "offset_to_local_frame",
            "select_taylor_m2l_order",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.plans",
        (
            "DyadicTraversalAdapter1D", "DyadicTraversalPlan1D", "DyadicTree1D",
            "DyadicTreeGeometry1D", "build_1d_dyadic_plan",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.recurrence_basis",
        (
            "RecurrenceBasisSpec", "build_recurrence_all_orthant_m2m",
            "build_recurrence_axis_swaps", "build_recurrence_basis",
            "build_recurrence_bessel_exp_operators", "build_recurrence_m2l_matrices",
            "build_recurrence_octant_m2m", "build_recurrence_svd_operators",
            "eval_recurrence_basis", "eval_recurrence_m2p_kernel_mat",
            "eval_recurrence_p2l_kernel_mat",
        ),
    ),
    (
        "volumential.fmm.taylor_m2l.rsr_m2m",
        (
            "AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD", "AUTO_RSR_ORDER_THRESHOLD",
            "BETA_BODY_DIAG", "R_CUBE_CIRCUM", "R_DIAG_SHIFT",
            "RSR_SUPPORTED_KINDS", "RSROperators", "SO3BasisSpec",
            "apply_rsr_l2l_numpy", "apply_rsr_m2m_numpy",
            "build_rsr_dense_octant_m2m", "build_rsr_m2m_operators",
            "build_so3_axis_swaps", "build_so3_basis",
            "build_so3_bessel_exp_operators", "build_so3_m2l_matrices",
            "build_so3_svd_operators", "build_wigner_dy_cos_sin",
            "eval_so3_basis", "eval_so3_m2p_kernel_mat",
            "eval_so3_p2l_kernel_mat", "resolve_m2m_mode",
        ),
    ),
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    name: (mod_name, name)
    for mod_name, names in _LAZY_EXPORT_GROUPS
    for name in names
}

__all__ = [
    "AUTO_LEGENDRE_KB_THRESHOLD", "AUTO_LEGENDRE_ORDER_THRESHOLD",
    "AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD", "AUTO_RSR_ORDER_THRESHOLD",
    "BETA_BODY_DIAG", "CONE_AXIS", "CONE_NAMES", "CONE_SIGN", "DEFAULT_RHO",
    "HELMHOLTZ_MONOMIAL_EXP_MAX_KB", "RSR_SUPPORTED_KINDS", "R_CUBE_CIRCUM",
    "R_DIAG_SHIFT", "DyadicTraversalAdapter1D", "DyadicTraversalPlan1D",
    "DyadicTree1D", "DyadicTreeGeometry1D", "FallbackConditioningReport",
    "HelmholtzPropQuadratureRule", "LegendreBasisSpec", "LegendreBesselExpOperators",
    "LegendreLzDecoupling", "MonomialExpOperators", "ParsedTaylorKernel",
    "RSROperators", "RecurrenceBasisSpec", "SO3BasisSpec", "SVDConePairOps",
    "SVDOperators", "SymbolicKernel1D", "TaylorBasisSpec", "TaylorM2LConfig",
    "TaylorM2LFarFieldEngine", "TaylorM2LPDEConformingEngine",
    "TaylorQuadratureRule", "adjoint_pde_terms", "apply_rsr_l2l_numpy",
    "apply_rsr_m2m_numpy", "audit_operator_conditioning", "audit_sparse_pack",
    "build_1d_dyadic_plan", "build_helmholtz_prop_quadrature",
    "build_legendre_all_orthant_m2m", "build_legendre_axis_swaps",
    "build_legendre_basis", "build_legendre_bessel_exp_operators",
    "build_legendre_lz_decoupling", "build_legendre_m2l_matrices",
    "build_legendre_octant_m2m", "build_legendre_pde_basis",
    "build_legendre_svd_operators", "build_monomial_exp_operators",
    "build_recurrence_all_orthant_m2m", "build_recurrence_axis_swaps",
    "build_recurrence_basis", "build_recurrence_bessel_exp_operators",
    "build_recurrence_m2l_matrices", "build_recurrence_octant_m2m",
    "build_recurrence_svd_operators", "build_rsr_dense_octant_m2m",
    "build_rsr_m2m_operators", "build_so3_axis_swaps", "build_so3_basis",
    "build_so3_bessel_exp_operators", "build_so3_m2l_matrices",
    "build_so3_svd_operators", "build_svd_operators", "build_taylor_axis_swaps",
    "build_taylor_basis", "build_taylor_m2l_matrices", "build_taylor_octant_m2m",
    "build_taylor_quadrature", "build_wigner_dy_cos_sin",
    "canonical_list2_cone_tables", "classify_list2_offset", "clear_compiled_cache",
    "compute_m2l_memory_metrics", "cone_names_for_dim", "detect_pde_parity_axes",
    "equilibrate_operator_pair_verified", "eval_kernel_direct",
    "eval_kernel_taylor_derivatives", "eval_legendre_basis",
    "eval_legendre_m2p_kernel_mat", "eval_legendre_p2l_kernel_mat",
    "eval_recurrence_basis", "eval_recurrence_m2p_kernel_mat",
    "eval_recurrence_p2l_kernel_mat", "eval_so3_basis", "eval_so3_m2p_kernel_mat",
    "eval_so3_p2l_kernel_mat", "eval_taylor_basis",
    "helmholtz_supports_monomial_exp", "is_self_adjoint_pde",
    "legendre_coord_matrix_1d", "legendre_diff_matrix_1d",
    "legendre_diff_power_1d", "legendre_exp_moments_1d", "legendre_shift_matrix_1d",
    "make_taylor_m2l_solver", "normalize_pde_terms", "offset_to_local_frame",
    "pack_sparse_block_matrix", "pack_sparse_block_verified", "parse_symbolic_pde",
    "parse_taylor_kernel", "pde_order_from_terms", "resolve_basis_kind",
    "resolve_m2m_mode", "select_adaptive_orders_by_level",
    "select_taylor_m2l_order", "taylor_biharmonic_monopole_csr_kernel",
    "taylor_biharmonic_monopole_csr_schedule", "taylor_dense_matvec_complex_kernel",
    "taylor_dense_matvec_complex_schedule", "taylor_dense_matvec_kernel",
    "taylor_dense_matvec_schedule", "taylor_e2e_biharmonic_sep_csr_kernel",
    "taylor_e2e_biharmonic_sep_csr_schedule", "taylor_e2e_merge_kernel",
    "taylor_e2e_merge_schedule", "taylor_e2e_sep_csr_kernel",
    "taylor_e2e_sep_csr_schedule", "taylor_e2e_sep_fp16_csr_kernel",
    "taylor_e2e_sep_fp16_csr_schedule", "taylor_e2e_split_y_kernel",
    "taylor_e2e_split_y_schedule", "taylor_e2e_split_z_kernel",
    "taylor_e2e_split_z_schedule", "taylor_e2t_azimuthal_rec_kernel",
    "taylor_e2t_azimuthal_rec_schedule", "taylor_e2t_bessel_radial_kernel",
    "taylor_e2t_bessel_radial_schedule",
    "taylor_e2t_biharmonic_radial_horner_kernel",
    "taylor_e2t_biharmonic_radial_horner_schedule",
    "taylor_e2t_radial_horner_kernel", "taylor_e2t_radial_horner_schedule",
    "taylor_gather_box_weights_kernel", "taylor_gather_box_weights_schedule",
    "taylor_l2l_apply_wh_kernel", "taylor_l2l_apply_wh_schedule",
    "taylor_l2p_volume_kernel", "taylor_l2p_volume_schedule",
    "taylor_list34_csr_cpu_kernel", "taylor_list34_csr_kernel",
    "taylor_list34_csr_schedule", "taylor_m2m_apply_wh_kernel",
    "taylor_m2m_apply_wh_schedule", "taylor_octant_wh_backward_kernel",
    "taylor_octant_wh_backward_schedule", "taylor_octant_wh_forward_kernel",
    "taylor_octant_wh_forward_schedule", "taylor_p2m_volume_kernel",
    "taylor_p2m_volume_schedule", "taylor_scatter_box_pot_kernel",
    "taylor_scatter_box_pot_schedule", "taylor_sparse_apply_kernel",
    "taylor_sparse_apply_schedule", "taylor_svd_m2l_complex_csr_kernel",
    "taylor_svd_m2l_complex_csr_schedule", "taylor_svd_m2l_csr_kernel",
    "taylor_svd_m2l_csr_schedule", "taylor_t2e_azimuthal_rec_kernel",
    "taylor_t2e_azimuthal_rec_schedule", "taylor_t2e_bessel_radial_kernel",
    "taylor_t2e_bessel_radial_schedule",
    "taylor_t2e_biharmonic_radial_horner_kernel",
    "taylor_t2e_biharmonic_radial_horner_schedule",
    "taylor_t2e_radial_horner_kernel", "taylor_t2e_radial_horner_schedule",
    "walsh_hadamard", "walsh_hadamard_8",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public ``volumential.fmm.taylor_m2l`` exports."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__})
