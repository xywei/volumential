# SPDX-License-Identifier: MIT
"""Layer-5B domain-extension operators and distributional mixed-derivative tables."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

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


if TYPE_CHECKING:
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

_FUNCTION_EXTENSION_EXPORTS: frozenset[str] = frozenset(
    {
        "ComplexFractionalKernel",
        "ComplexLinearKernel",
        "ComplexLinearLogKernel",
        "ComplexLogKernel",
        "GoursatKernel",
        "compute_biharmonic_extension",
        "compute_constant_extension",
        "compute_harmonic_extension",
        "get_arclength_parametrization_derivative",
        "get_extension_bie_symbolic_operator",
        "get_normal_vectors",
        "get_path_length",
        "get_tangent_vectors",
        "setup_array_context",
        "setup_cl_ctx",
        "setup_command_queue",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve optional Inducer/OpenCL 2D function-extension exports."""
    if name in _FUNCTION_EXTENSION_EXPORTS:
        try:
            mod = importlib.import_module(
                "volumential.extensions.function_extension"
            )
        except ImportError as exc:
            raise ImportError(
                f"volumential.extensions.{name} requires optional GPU/BIE "
                "dependencies ('pyopencl', 'meshmode', 'pytential', 'sumpy'). "
                "Install volumential[inducer] (or volumential[gpu,bie])."
            ) from exc
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy function-extension exports in ``dir(volumential.extensions)``."""
    return sorted(set(globals()) | set(__all__))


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
