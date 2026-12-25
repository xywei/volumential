# SPDX-License-Identifier: MIT
"""Layer-5B domain-extension operators and distributional mixed-derivative tables."""

from volumential.extensions.function_extension import (
    ComplexFractionalKernel,
    ComplexLinearKernel,
    ComplexLinearLogKernel,
    ComplexLogKernel,
    GoursatKernel,
    compute_biharmonic_extension,
    compute_constant_extension,
    compute_harmonic_extension,
    get_arclength_parametrization_derivative,
    get_extension_bie_symbolic_operator,
    get_normal_vectors,
    get_path_length,
    get_tangent_vectors,
    setup_array_context,
    setup_cl_ctx,
    setup_command_queue,
)
from volumential.extensions.mixed_laplace import (
    assemble_mixed_screened_tables_for_wrangler,
    build_mixed_screened_table,
    mixed_laplace_table,
    validate_screened_mixed_tables,
)
from volumential.extensions.source_extension_3d import (
    BoxFlag,
    CurvedBody,
    ExtendedSource,
    SourceExtension3D,
    SourceExtensionError,
    SourceExtensionWarning,
)


__all__ = [
    "BoxFlag",
    "ComplexFractionalKernel",
    "ComplexLinearKernel",
    "ComplexLinearLogKernel",
    "ComplexLogKernel",
    "CurvedBody",
    "ExtendedSource",
    "GoursatKernel",
    "SourceExtension3D",
    "SourceExtensionError",
    "SourceExtensionWarning",
    "assemble_mixed_screened_tables_for_wrangler",
    "build_mixed_screened_table",
    "compute_biharmonic_extension",
    "compute_constant_extension",
    "compute_harmonic_extension",
    "get_arclength_parametrization_derivative",
    "get_extension_bie_symbolic_operator",
    "get_normal_vectors",
    "get_path_length",
    "get_tangent_vectors",
    "mixed_laplace_table",
    "setup_array_context",
    "setup_cl_ctx",
    "setup_command_queue",
    "validate_screened_mixed_tables",
]
