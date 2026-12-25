# SPDX-License-Identifier: MIT
"""Layer-1 free-space kernels, symmetry/scaling introspection, and Gaussian fixtures.

Contains zero imports from :mod:`volumential.mesh`, :mod:`volumential.tables`,
:mod:`volumential.fmm`, :mod:`volumential.dmk`, or
:mod:`volumential.extensions`.
"""

from volumential.kernels.free_space import (
    CahnHilliardKernel,
    ConstantKernel,
    FractionalLaplacianExterior,
    FractionalLaplacianKernel,
    RieszPotentialKernel,
    _CahnHilliardLaplacianKernel,
    _Component,
    _FractionalOffDiagonalKernel,
    biot_savart,
    fractional_laplacian_constant,
    kelvin_displacement,
    kelvin_stress,
    maxwell_curl,
    maxwell_vector_potential,
    radial_basis,
    riesz_potential_constant,
    stokes_pressure,
    stokes_stress,
    stokes_velocity,
    sum_of_gaussians,
)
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
from volumential.kernels.symmetry import (
    CASE_ENCODING_BIAS_DEFAULT,
    KernelScalingPolicy,
    check_single_table_source_levels,
    get_kernel_scaling_policy,
    inferred_scaling_spec,
    scaling_power_and_log_flag,
    warn_case_encoding_drift,
)


__all__ = [
    "CASE_ENCODING_BIAS_DEFAULT",
    "CahnHilliardKernel",
    "ConstantKernel",
    "FractionalLaplacianExterior",
    "FractionalLaplacianKernel",
    "GaussianComponent",
    "GaussianMixture",
    "KernelScalingPolicy",
    "RieszPotentialKernel",
    "biot_savart",
    "check_single_table_source_levels",
    "default_overlapping_gaussian_mixture",
    "dmk_gaussian_split_sigma",
    "evaluate_gaussian_laplacian_power",
    "evaluate_gaussian_mixture",
    "fractional_laplacian_constant",
    "gaussian_filter_mixture",
    "gaussian_mixture_tail_report",
    "get_kernel_scaling_policy",
    "inferred_scaling_spec",
    "kelvin_displacement",
    "kelvin_stress",
    "laplace3d_gaussian_potential",
    "maxwell_curl",
    "maxwell_vector_potential",
    "radial_basis",
    "riesz_potential_constant",
    "scaling_power_and_log_flag",
    "stokes_pressure",
    "stokes_stress",
    "stokes_velocity",
    "sum_of_gaussians",
    "warn_case_encoding_drift",
]
