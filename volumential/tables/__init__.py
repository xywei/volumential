# SPDX-License-Identifier: MIT
"""Layer-3 near-field interaction tables, orbit symmetry, caching, and List 1.

Table construction routes
-------------------------
- :mod:`volumential.tables.identity` — fast CPU-only dimension-reducing
  Legendre identity builder for 2D/3D Laplace and Biharmonic (and target
  derivatives) without OpenCL.
- :mod:`volumential.tables.windowed_rke` — separable windowed reduced kernel
  expansion (RKE) assembly for parameterized Helmholtz, Yukawa, and damped
  kernels with unit-box caching.
- :mod:`volumential.tables.recipes` — linear-combination table assembly for
  source derivatives, Biot-Savart, Stokeslet, Kelvin displacement, stresses,
  and constant kernels.
- :mod:`volumential.tables.table` and :mod:`volumential.tables.duffy` —
  general target-grouped Duffy radial-desingularization quadrature and
  fractional-Laplacian cell-constant tables.

Symmetry, caching, and evaluation
---------------------------------
- :mod:`volumential.tables.orbits` and :mod:`volumential.tables.orbit_kernels`
  — hyperoctahedral :math:`B_d` orbit canonicalization and mode folding.
- :mod:`volumential.tables.cache` — content-addressed SQLite v5.0 cache
  (:class:`~volumential.tables.cache.NearFieldInteractionTableManager`).
- :mod:`volumential.tables.list1` — portable Loopty canonical-orbit List 1
  evaluation on CPU and GPU.

May import from ``volumential._runtime``, :mod:`volumential.kernels`, and
:mod:`volumential.mesh`; contains zero imports from :mod:`volumential.fmm`,
:mod:`volumential.dmk`, or :mod:`volumential.extensions`.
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
        "CovariantOrbitDeviceBundle", "FusedPointQuadList1Correction",
        "GroupedOrbitDeviceData", "GroupedOrbitMatrices",
        "ImplicitBdOrbitDeviceData", "List1CanonicalCSRPlan",
        "List1ImplicitBdCSRPlan", "apply_list1_tables", "apply_list1_tables_batch",
        "build_covariant_orbit_device_data", "build_grouped_orbit_matrices",
        "build_list1_implicit_bd_plan", "build_list1_loopy_plan",
        "execute_list1_implicit_bd", "execute_list1_implicit_bd_batch",
        "execute_list1_loopy", "execute_list1_loopy_batch", "list1_add_disp",
        "list1_add_disp_batch", "list1_add_disp_batch_schedule",
        "list1_add_disp_schedule", "list1_add_ext", "list1_add_ext_batch",
        "list1_add_ext_batch_schedule", "list1_add_ext_schedule",
        "list1_box_disp_mass", "list1_box_disp_mass_batch",
        "list1_box_disp_mass_batch_schedule", "list1_box_disp_mass_schedule",
        "list1_canon_csr_batch", "list1_canon_csr_batch_schedule",
        "list1_canon_csr_cpu_staged", "list1_canon_csr_cpu_staged_schedule",
        "list1_canon_csr_gpu", "list1_canon_csr_gpu_schedule",
        "list1_implicit_b2_csr", "list1_implicit_b2_csr_batch",
        "list1_implicit_b2_csr_batch_schedule", "list1_implicit_b2_csr_schedule",
        "list1_implicit_b3_csr", "list1_implicit_b3_csr_batch",
        "list1_implicit_b3_csr_batch_schedule", "list1_implicit_b3_csr_schedule",
        "list1_zero_targets", "list1_zero_targets_batch",
        "list1_zero_targets_batch_schedule", "list1_zero_targets_schedule",
        "upload_grouped_orbit_matrices", "upload_implicit_bd_orbit_matrices",
    ),
    "mixed": (
        "assemble_mixed_screened_tables_for_wrangler", "build_mixed_screened_table",
        "mixed_laplace_table", "validate_screened_mixed_tables",
    ),
    "orbit_kernels": (
        "apply_bd_box_modes_on_queue", "b2_transform_box_modes_kernel",
        "b2_transform_box_modes_schedule", "b3_transform_box_modes_kernel",
        "b3_transform_box_modes_schedule", "fold_on_queue", "unfold_on_queue",
    ),
    "orbits": (
        "B2_ORDER", "B3_ORDER", "BD_IDENTITY_CODE", "CANONICAL_ORBIT_VECS_2D",
        "CANONICAL_ORBIT_VECS_3D", "ORBIT_BLOCK_WINDOW_ENTRIES",
        "CovariantDerivativeOrbitSpec", "List1Gallery", "OrbitStructure",
        "ReducedEntryMap", "TreeBox", "all_b_codes", "b_code_apply_node_index",
        "b_code_apply_vector", "b_code_compose",
        "b_code_covariant_component_action", "b_code_invert",
        "b_code_node_permutation", "box_pair_to_canonical_orbit",
        "box_pairs_to_canonical_orbits_batch", "build_arithmetic_case_metadata",
        "build_orbit_structure", "canonical_orbit_index_from_vec",
        "canonicalize_entries", "decode_b_code", "decode_mode_axes_all",
        "encode_b_code", "enumerate_orbit_representatives",
        "enumerate_scalar_arithmetic_representatives",
        "evaluate_case_compact_arithmetic_entries", "generate_list1_gallery",
        "grid_coords_to_morton_code", "morton_box_pair_to_canonical_orbit",
        "morton_box_pairs_to_canonical_orbits_batch",
        "morton_code_to_grid_coords", "offset_vec_to_canonical_orbit",
        "orbit_compact_ranks", "reconstruct_derivative_case",
        "reduced_entry_map", "unfold_reduced_entries",
    ),
    "recipes": (
        "KernelRecipe", "RecipeTerm", "assemble_recipe_table",
        "build_recipe_table", "find_recipe",
    ),
    "table": (
        "DUFFY_BUILD_ROUTINGS", "EXTERNAL_TABLE_BUILD_METHOD",
        "CovariantDerivativeTableSet", "DuffyBuildConfig",
        "NearFieldInteractionTable", "build_covariant_derivative_table_set",
        "fractional_cell_constant_table", "normalize_near_field_tables",
        "sumpy_kernel_to_lambda", "validate_near_field_tables",
    ),
    "windowed_rke": (
        "WINDOW_COVERAGE_RELATIVE_TOLERANCE", "RKEAssemblyError",
        "RKEParameterRangeError", "RKEQuadratureError",
        "RKEWindowConditioningError", "RKEWindowCoverageError",
        "assemble_unwindowed_parameterized_table",
        "assemble_windowed_damped_table", "assemble_windowed_parameterized_table",
        "choose_unwindowed_parameters", "damped_kernel_radial",
        "get_power_term_table", "get_windowed_channel_table",
        "separable_windowed_channel_entries",
        "separable_windowed_channel_family_batch", "windowed_channel_profile",
        "windowed_remainder_profile",
    ),
}

_EXPORT_MAP: dict[str, str] = {
    name: mod for mod, names in _EXPORTS.items() for name in names
}

__all__ = [
    "B2_ORDER",
    "B3_ORDER",
    "BD_IDENTITY_CODE",
    "CANONICAL_ORBIT_VECS_2D",
    "CANONICAL_ORBIT_VECS_3D",
    "DUFFY_BUILD_ROUTINGS",
    "EXTERNAL_TABLE_BUILD_METHOD",
    "ORBIT_BLOCK_WINDOW_ENTRIES",
    "PAYLOAD_CHUNK_BYTES",
    "TABLE_CACHE_SCHEMA_VERSION",
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE",
    "CovariantDerivativeOrbitSpec",
    "CovariantDerivativeTableSet",
    "CovariantOrbitDeviceBundle",
    "DuffyBuildConfig",
    "FusedPointQuadList1Correction",
    "GroupedOrbitDeviceData",
    "GroupedOrbitMatrices",
    "IdentityBuildCertificate",
    "IdentityBuildConfig",
    "IdentityRouteError",
    "ImplicitBdOrbitDeviceData",
    "KernelRecipe",
    "KernelSpec",
    "List1CanonicalCSRPlan",
    "List1Gallery",
    "List1ImplicitBdCSRPlan",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "OrbitStructure",
    "RKEAssemblyError",
    "RKEParameterRangeError",
    "RKEQuadratureError",
    "RKEWindowConditioningError",
    "RKEWindowCoverageError",
    "RecipeTerm",
    "ReducedEntryMap",
    "TableDiscretization",
    "TableKernelBundle",
    "TableRequest",
    "TreeBox",
    "UnverifiedBuildRoutingError",
    "all_b_codes",
    "apply_bd_box_modes_on_queue",
    "apply_list1_tables",
    "apply_list1_tables_batch",
    "assemble_mixed_screened_tables_for_wrangler",
    "assemble_recipe_table",
    "assemble_unwindowed_parameterized_table",
    "assemble_windowed_damped_table",
    "assemble_windowed_parameterized_table",
    "b2_transform_box_modes_kernel",
    "b2_transform_box_modes_schedule",
    "b3_transform_box_modes_kernel",
    "b3_transform_box_modes_schedule",
    "b_code_apply_node_index",
    "b_code_apply_vector",
    "b_code_compose",
    "b_code_covariant_component_action",
    "b_code_invert",
    "b_code_node_permutation",
    "box_pair_to_canonical_orbit",
    "box_pairs_to_canonical_orbits_batch",
    "box_quad",
    "box_quad_duffy_radial",
    "box_quad_duffy_radial_nd",
    "build_arithmetic_case_metadata",
    "build_covariant_derivative_table_set",
    "build_covariant_orbit_device_data",
    "build_grouped_orbit_matrices",
    "build_identity_table",
    "build_list1_implicit_bd_plan",
    "build_list1_loopy_plan",
    "build_mixed_screened_table",
    "build_orbit_structure",
    "build_recipe_table",
    "canonical_orbit_index_from_vec",
    "canonicalize_entries",
    "choose_unwindowed_parameters",
    "damped_kernel_radial",
    "decode_b_code",
    "decode_mode_axes_all",
    "encode_b_code",
    "enumerate_orbit_representatives",
    "enumerate_scalar_arithmetic_representatives",
    "evaluate_case_compact_arithmetic_entries",
    "execute_list1_implicit_bd",
    "execute_list1_implicit_bd_batch",
    "execute_list1_loopy",
    "execute_list1_loopy_batch",
    "find_recipe",
    "fold_on_queue",
    "fractional_cell_constant_table",
    "generate_list1_gallery",
    "get_power_term_table",
    "get_windowed_channel_table",
    "grid_coords_to_morton_code",
    "identity_cardinal_rows",
    "list1_add_disp",
    "list1_add_disp_batch",
    "list1_add_disp_batch_schedule",
    "list1_add_disp_schedule",
    "list1_add_ext",
    "list1_add_ext_batch",
    "list1_add_ext_batch_schedule",
    "list1_add_ext_schedule",
    "list1_box_disp_mass",
    "list1_box_disp_mass_batch",
    "list1_box_disp_mass_batch_schedule",
    "list1_box_disp_mass_schedule",
    "list1_canon_csr_batch",
    "list1_canon_csr_batch_schedule",
    "list1_canon_csr_cpu_staged",
    "list1_canon_csr_cpu_staged_schedule",
    "list1_canon_csr_gpu",
    "list1_canon_csr_gpu_schedule",
    "list1_implicit_b2_csr",
    "list1_implicit_b2_csr_batch",
    "list1_implicit_b2_csr_batch_schedule",
    "list1_implicit_b2_csr_schedule",
    "list1_implicit_b3_csr",
    "list1_implicit_b3_csr_batch",
    "list1_implicit_b3_csr_batch_schedule",
    "list1_implicit_b3_csr_schedule",
    "list1_zero_targets",
    "list1_zero_targets_batch",
    "list1_zero_targets_batch_schedule",
    "list1_zero_targets_schedule",
    "mixed_laplace_table",
    "morton_box_pair_to_canonical_orbit",
    "morton_box_pairs_to_canonical_orbits_batch",
    "morton_code_to_grid_coords",
    "normalize_near_field_tables",
    "offset_vec_to_canonical_orbit",
    "orbit_compact_ranks",
    "reconstruct_derivative_case",
    "reduced_entry_map",
    "register_identity_table",
    "separable_windowed_channel_entries",
    "separable_windowed_channel_family_batch",
    "sumpy_kernel_to_lambda",
    "unfold_on_queue",
    "unfold_reduced_entries",
    "upload_grouped_orbit_matrices",
    "upload_implicit_bd_orbit_matrices",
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
