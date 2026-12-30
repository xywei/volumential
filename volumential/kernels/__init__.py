# SPDX-License-Identifier: MIT
"""Layer-1 free-space kernels, special functions, scaling policies, and fixtures.

Install tiers
-------------
- **Pure-PyPI CPU core** (always loaded eagerly):
  :mod:`~volumential.kernels.registry` (canonical kernel specifications,
  exact 1D/2D/3D reference Green's functions, and solver capability matrix),
  :mod:`~volumential.kernels.greens` (analytical 2D/3D scalar and vector
  Green's functions and addition theorems),
  :mod:`~volumential.kernels.special_functions` (Schmidt-normalized solid
  harmonics, reduced spherical Bessel/Hankel recurrences, Chebyshev and
  Legendre operators), and :mod:`~volumential.kernels.gaussian` (smooth
  Gaussian test densities and exact reference potentials).
- **Optional symbolic helpers** (loaded lazily; require ``volumential[bie]``
  / ``volumential[gpu]``): :mod:`~volumential.kernels.free_space` (``sumpy``
  free-space kernel adapters) and :mod:`~volumential.kernels.symmetry`
  (kernel scaling and case-encoding introspection).

Contains zero imports from :mod:`volumential.mesh`, :mod:`volumential.tables`,
:mod:`volumential.fmm`, :mod:`volumential.dmk`, or
:mod:`volumential.extensions`.
"""

from __future__ import annotations

import importlib
from typing import Any

from volumential.kernels.gaussian import (
    GaussianComponent,
    GaussianMixture,
    default_overlapping_gaussian_mixture,
    dmk_gaussian_split_sigma,
    evaluate_gaussian_laplacian_power,
    evaluate_gaussian_mixture,
    gaussian_filter_mixture,
    gaussian_mixture_tail_report,
    laplace3d_gaussian_potential,
)
from volumential.kernels.greens import (
    direct_scalar_eval_numpy,
    eval_addition_theorem_layer_3d,
    eval_scalar_dl_grad_y,
    eval_scalar_radial_derivatives,
    eval_scalar_sl_greens,
    eval_vector_dl_greens_3d,
    eval_vector_dl_tensor_3d,
    eval_vector_sl_greens_3d,
)
from volumential.kernels.registry import (
    CANONICAL_KERNEL_NAMES,
    CANONICAL_KERNELS,
    VALID_DIMS,
    VALID_OUTPUTS,
    VALID_PRECISIONS,
    VALID_TREES,
    KernelSpec,
    SolverCapability,
    UnsupportedCapabilityError,
    capability_matrix,
    get_solver_capability,
    list_kernels,
    register_solver_capability,
    resolve_kernel,
    validate_kernel_dim,
)
from volumential.kernels.special_functions import (
    build_legendre_child_to_parent_shifts,
    cheb_diff_matrix,
    cheb_nodes_and_transform,
    eval_cheb_vander,
    eval_orthonormal_legendre_basis,
    eval_reduced_bessel_h_3d,
    eval_reduced_bessel_i_3d,
    eval_reduced_bessel_j_3d,
    eval_reduced_bessel_k_3d,
    eval_scaled_sph_bessel_j_scalar,
    eval_schmidt_pnm,
    eval_schmidt_solid_harmonics,
    eval_sph_hankel1_scalar,
    legendre_child_to_parent_shift_1d,
    schmidt_diff_csr,
    schmidt_mode_parities,
    schmidt_recurrence_tables,
    total_degree_multi_indices,
)


_FREE_SPACE_EXPORTS = (
    "CahnHilliardKernel",
    "ConstantKernel",
    "FractionalLaplacianExterior",
    "FractionalLaplacianKernel",
    "RieszPotentialKernel",
    "_CahnHilliardLaplacianKernel",
    "_Component",
    "_FractionalOffDiagonalKernel",
    "biot_savart",
    "fractional_laplacian_constant",
    "kelvin_displacement",
    "kelvin_stress",
    "maxwell_curl",
    "maxwell_vector_potential",
    "radial_basis",
    "riesz_potential_constant",
    "stokes_pressure",
    "stokes_stress",
    "stokes_velocity",
    "sum_of_gaussians",
)

_SYMMETRY_EXPORTS = (
    "CASE_ENCODING_BIAS_DEFAULT",
    "KernelScalingPolicy",
    "check_single_table_source_levels",
    "get_kernel_scaling_policy",
    "inferred_scaling_spec",
    "scaling_power_and_log_flag",
    "warn_case_encoding_drift",
)

_LAZY_SUBMODULES: frozenset[str] = frozenset({"free_space", "symmetry"})

_LAZY_EXPORTS: dict[str, str] = {
    **dict.fromkeys(_FREE_SPACE_EXPORTS, "volumential.kernels.free_space"),
    **dict.fromkeys(_SYMMETRY_EXPORTS, "volumential.kernels.symmetry"),
}

__all__ = [
    "CANONICAL_KERNELS",
    "CANONICAL_KERNEL_NAMES",
    "CASE_ENCODING_BIAS_DEFAULT",
    "VALID_DIMS",
    "VALID_OUTPUTS",
    "VALID_PRECISIONS",
    "VALID_TREES",
    "CahnHilliardKernel",
    "ConstantKernel",
    "FractionalLaplacianExterior",
    "FractionalLaplacianKernel",
    "GaussianComponent",
    "GaussianMixture",
    "KernelScalingPolicy",
    "KernelSpec",
    "RieszPotentialKernel",
    "SolverCapability",
    "UnsupportedCapabilityError",
    "biot_savart",
    "build_legendre_child_to_parent_shifts",
    "capability_matrix",
    "cheb_diff_matrix",
    "cheb_nodes_and_transform",
    "check_single_table_source_levels",
    "default_overlapping_gaussian_mixture",
    "direct_scalar_eval_numpy",
    "dmk_gaussian_split_sigma",
    "eval_addition_theorem_layer_3d",
    "eval_cheb_vander",
    "eval_orthonormal_legendre_basis",
    "eval_reduced_bessel_h_3d",
    "eval_reduced_bessel_i_3d",
    "eval_reduced_bessel_j_3d",
    "eval_reduced_bessel_k_3d",
    "eval_scalar_dl_grad_y",
    "eval_scalar_radial_derivatives",
    "eval_scalar_sl_greens",
    "eval_scaled_sph_bessel_j_scalar",
    "eval_schmidt_pnm",
    "eval_schmidt_solid_harmonics",
    "eval_sph_hankel1_scalar",
    "eval_vector_dl_greens_3d",
    "eval_vector_dl_tensor_3d",
    "eval_vector_sl_greens_3d",
    "evaluate_gaussian_laplacian_power",
    "evaluate_gaussian_mixture",
    "fractional_laplacian_constant",
    "gaussian_filter_mixture",
    "gaussian_mixture_tail_report",
    "get_kernel_scaling_policy",
    "get_solver_capability",
    "inferred_scaling_spec",
    "kelvin_displacement",
    "kelvin_stress",
    "laplace3d_gaussian_potential",
    "legendre_child_to_parent_shift_1d",
    "list_kernels",
    "maxwell_curl",
    "maxwell_vector_potential",
    "radial_basis",
    "register_solver_capability",
    "resolve_kernel",
    "riesz_potential_constant",
    "scaling_power_and_log_flag",
    "schmidt_diff_csr",
    "schmidt_mode_parities",
    "schmidt_recurrence_tables",
    "stokes_pressure",
    "stokes_stress",
    "stokes_velocity",
    "sum_of_gaussians",
    "total_degree_multi_indices",
    "validate_kernel_dim",
    "warn_case_encoding_drift",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve optional symbolic/OpenCL kernel submodules and symbols."""
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"volumential.kernels.{name}")
        globals()[name] = mod
        return mod
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        val = getattr(importlib.import_module(mod_name), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy re-exports."""
    return sorted({*globals(), *__all__, *_LAZY_SUBMODULES})
