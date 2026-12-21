# SPDX-License-Identifier: MIT
"""Layer-3 near-field interaction tables, Duffy quadrature, identity-built
tables, orbits, caching, and List 1.

May import from ``volumential._runtime``, :mod:`volumential.kernels`, and
:mod:`volumential.mesh`; contains zero imports from
:mod:`volumential.fmm`, :mod:`volumential.dmk`, or
:mod:`volumential.extensions`.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS: dict[str, tuple[str, ...]] = {
    "cache": (
        "PAYLOAD_CHUNK_BYTES", "TABLE_CACHE_SCHEMA_VERSION", "KernelSpec",
        "NearFieldInteractionTableManager", "TableDiscretization",
        "TableKernelBundle", "TableRequest", "UnverifiedBuildRoutingError",
    ),
    "duffy": ("box_quad", "box_quad_duffy_radial", "box_quad_duffy_radial_nd"),
    "identity": (
        "IdentityBuildCertificate", "IdentityBuildConfig", "IdentityRouteError",
        "build_identity_table", "identity_cardinal_rows", "register_identity_table",
    ),
    "list1": (
        "FusedPointQuadList1Correction", "GroupedOrbitDeviceData",
        "GroupedOrbitMatrices", "List1CanonicalCSRPlan", "apply_list1_tables",
        "build_grouped_orbit_matrices", "build_list1_loopy_plan",
        "execute_list1_loopy", "list1_add_disp", "list1_add_disp_schedule",
        "list1_add_ext", "list1_add_ext_schedule", "list1_box_disp_mass",
        "list1_box_disp_mass_schedule", "list1_canon_csr_cpu_staged",
        "list1_canon_csr_cpu_staged_schedule", "list1_canon_csr_gpu",
        "list1_canon_csr_gpu_schedule", "list1_zero_targets",
        "list1_zero_targets_schedule", "upload_grouped_orbit_matrices",
    ),
    "mixed": (
        "assemble_mixed_screened_tables_for_wrangler", "build_mixed_screened_table",
        "mixed_laplace_table", "validate_screened_mixed_tables",
    ),
    "orbit_kernels": ("fold_on_queue", "unfold_on_queue"),
    "orbits": (
        "ORBIT_BLOCK_WINDOW_ENTRIES", "List1Gallery", "OrbitStructure",
        "ReducedEntryMap", "TreeBox", "build_arithmetic_case_metadata",
        "build_orbit_structure", "canonicalize_entries", "decode_mode_axes_all",
        "enumerate_orbit_representatives",
        "enumerate_scalar_arithmetic_representatives",
        "evaluate_case_compact_arithmetic_entries", "generate_list1_gallery",
        "orbit_compact_ranks", "reduced_entry_map", "unfold_reduced_entries",
    ),
    "table": (
        "DUFFY_BUILD_ROUTINGS", "EXTERNAL_TABLE_BUILD_METHOD", "DuffyBuildConfig",
        "NearFieldInteractionTable", "fractional_cell_constant_table",
        "normalize_near_field_tables", "sumpy_kernel_to_lambda",
        "validate_near_field_tables",
    ),
    "windowed_rke": (
        "WINDOW_COVERAGE_RELATIVE_TOLERANCE", "RKEAssemblyError",
        "RKEWindowConditioningError", "RKEWindowCoverageError",
        "assemble_windowed_damped_table", "assemble_windowed_parameterized_table",
        "damped_kernel_radial", "get_windowed_channel_table",
        "separable_windowed_channel_entries",
        "separable_windowed_channel_family_batch", "windowed_channel_profile",
        "windowed_remainder_profile",
    ),
}

_EXPORT_MAP: dict[str, str] = {
    name: mod for mod, names in _EXPORTS.items() for name in names
}

__all__ = [
    "DUFFY_BUILD_ROUTINGS",
    "EXTERNAL_TABLE_BUILD_METHOD",
    "ORBIT_BLOCK_WINDOW_ENTRIES",
    "PAYLOAD_CHUNK_BYTES",
    "TABLE_CACHE_SCHEMA_VERSION",
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE",
    "DuffyBuildConfig",
    "FusedPointQuadList1Correction",
    "GroupedOrbitDeviceData",
    "GroupedOrbitMatrices",
    "IdentityBuildCertificate",
    "IdentityBuildConfig",
    "IdentityRouteError",
    "KernelSpec",
    "List1CanonicalCSRPlan",
    "List1Gallery",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "OrbitStructure",
    "RKEAssemblyError",
    "RKEWindowConditioningError",
    "RKEWindowCoverageError",
    "ReducedEntryMap",
    "TableDiscretization",
    "TableKernelBundle",
    "TableRequest",
    "TreeBox",
    "UnverifiedBuildRoutingError",
    "apply_list1_tables",
    "assemble_mixed_screened_tables_for_wrangler",
    "assemble_windowed_damped_table",
    "assemble_windowed_parameterized_table",
    "box_quad",
    "box_quad_duffy_radial",
    "box_quad_duffy_radial_nd",
    "build_arithmetic_case_metadata",
    "build_grouped_orbit_matrices",
    "build_identity_table",
    "build_list1_loopy_plan",
    "build_mixed_screened_table",
    "build_orbit_structure",
    "canonicalize_entries",
    "damped_kernel_radial",
    "decode_mode_axes_all",
    "enumerate_orbit_representatives",
    "enumerate_scalar_arithmetic_representatives",
    "evaluate_case_compact_arithmetic_entries",
    "execute_list1_loopy",
    "fold_on_queue",
    "fractional_cell_constant_table",
    "generate_list1_gallery",
    "get_windowed_channel_table",
    "identity_cardinal_rows",
    "list1_add_disp",
    "list1_add_disp_schedule",
    "list1_add_ext",
    "list1_add_ext_schedule",
    "list1_box_disp_mass",
    "list1_box_disp_mass_schedule",
    "list1_canon_csr_cpu_staged",
    "list1_canon_csr_cpu_staged_schedule",
    "list1_canon_csr_gpu",
    "list1_canon_csr_gpu_schedule",
    "list1_zero_targets",
    "list1_zero_targets_schedule",
    "mixed_laplace_table",
    "normalize_near_field_tables",
    "orbit_compact_ranks",
    "reduced_entry_map",
    "register_identity_table",
    "separable_windowed_channel_entries",
    "separable_windowed_channel_family_batch",
    "sumpy_kernel_to_lambda",
    "unfold_on_queue",
    "unfold_reduced_entries",
    "upload_grouped_orbit_matrices",
    "validate_near_field_tables",
    "validate_screened_mixed_tables",
    "windowed_channel_profile",
    "windowed_remainder_profile",
]


def __getattr__(name: str) -> Any:
    mod = _EXPORT_MAP.get(name)
    if mod is not None:
        val = getattr(importlib.import_module(f"{__name__}.{mod}"), name)
        globals()[name] = val
        return val
    if name in _EXPORTS:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_EXPORTS))
