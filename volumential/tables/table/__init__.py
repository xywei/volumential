# SPDX-License-Identifier: MIT
"""Near-field interaction table construction and hyperoctahedral orbit symmetry."""

from __future__ import annotations

import contextlib

from volumential.tables.table._covariant import (
    CovariantDerivativeTableSet,
    _wrap_axis_derivative_kernel as _wrap_axis_derivative_kernel,
    build_covariant_derivative_table_set,
)
from volumential.tables.table._duffy_kernels import (
    _DUFFY_LOOPTY_KERNELS as _DUFFY_LOOPTY_KERNELS,
    _compile_duffy_quad_accum_native_c as _compile_duffy_quad_accum_native_c,
    _get_duffy_kernel_evaluator as _get_duffy_kernel_evaluator,
    _n_node_df as _n_node_df,
    _n_orth_df as _n_orth_df,
    _n_tgt_df as _n_tgt_df,
    _r_duffy_mode as _r_duffy_mode,
    _r_duffy_orth as _r_duffy_orth,
    _T_duffy_acc as _T_duffy_acc,
    _T_duffy_geom as _T_duffy_geom,
    duffy_quad_accum_1d_kernel,
    duffy_quad_accum_2d_kernel,
    duffy_quad_accum_3d_kernel,
    duffy_quad_accum_const_kernel,
    duffy_quad_accum_schedule,
)
from volumential.tables.table._helpers import (
    _ARITHMETIC_INVARIANT_CACHE as _ARITHMETIC_INVARIANT_CACHE,
    _DUFFY_CHUNK_MAX_EVALS as _DUFFY_CHUNK_MAX_EVALS,
    _DUFFY_KERNEL_LAMBDA_CACHE as _DUFFY_KERNEL_LAMBDA_CACHE,
    _DUFFY_NATIVE_C_CACHE as _DUFFY_NATIVE_C_CACHE,
    _DUFFY_PROGRESS_STAGES as _DUFFY_PROGRESS_STAGES,
    _FUSED_DUFFY_SCHEDULE_CACHE as _FUSED_DUFFY_SCHEDULE_CACHE,
    _KERNEL_REPR_CACHE as _KERNEL_REPR_CACHE,
    _ONLINE_SYMMETRY_MAPS_CACHE as _ONLINE_SYMMETRY_MAPS_CACHE,
    _ORBIT_CANONICAL_CACHE as _ORBIT_CANONICAL_CACHE,
    _ORBIT_RECONSTRUCTION_MAPS_CACHE as _ORBIT_RECONSTRUCTION_MAPS_CACHE,
    _ORBIT_STRUCTURE_CACHE as _ORBIT_STRUCTURE_CACHE,
    _TABLE_BUILD_METHOD as _TABLE_BUILD_METHOD,
    DUFFY_BUILD_ROUTINGS,
    DUFFY_BUILDER_REVISION,
    DUFFY_NO_FALLBACK_ENV_VAR,
    DUFFY_ROW_SUM_WARN_TOL,
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    SymmetryReductionDiagnostics,
    _BoundedCache as _BoundedCache,
    _duffy_fallback_is_disabled as _duffy_fallback_is_disabled,
    _is_auto_quad_order as _is_auto_quad_order,
    _is_sumpy_kernel_like as _is_sumpy_kernel_like,
    _kernel_repr_cached as _kernel_repr_cached,
    _kernel_requires_identity_online_symmetry_maps,  # noqa: F401
    _kernel_symmetry_meta as _kernel_symmetry_meta,
    _kernel_uses_target_minus_source_displacement,  # noqa: F401
    _orbit_cache_key_vecs as _orbit_cache_key_vecs,
    _real_points as _real_points,
    _require_integrable_duffy_kernel as _require_integrable_duffy_kernel,
    _sumpy_kernel_dim as _sumpy_kernel_dim,
    _sumpy_symbolic_to_pymbolic as _sumpy_symbolic_to_pymbolic,
    _symbolic_constant_as_number as _symbolic_constant_as_number,
    default_duffy_quad_orders,
    kernel_global_scaling_const_to_pymbolic,
    logger as logger,
    sumpy_kernel_to_lambda,
)
from volumential.tables.table._marshalling import (
    _extract_table_kernel_provenance as _extract_table_kernel_provenance,
    _has_entries as _has_entries,
    _normalize_table_list as _normalize_table_list,
    _pack_level_tables as _pack_level_tables,
    _prepare_from_entry_map as _prepare_from_entry_map,
    _prepare_table_data_and_entry_map as _prepare_table_data_and_entry_map,
    _require_canonical_entries_across_levels,  # noqa: F401
    _table_data_fingerprint as _table_data_fingerprint,
    _unpack_raw_orbit_matrices as _unpack_raw_orbit_matrices,
    fractional_cell_constant_table,
    normalize_near_field_tables,
    validate_near_field_tables,
)
from volumential.tables.table._nearfield_table import NearFieldInteractionTable


__all__ = [
    "DUFFY_BUILDER_REVISION",
    "DUFFY_BUILD_ROUTINGS",
    "DUFFY_NO_FALLBACK_ENV_VAR",
    "DUFFY_ROW_SUM_WARN_TOL",
    "EXTERNAL_TABLE_BUILD_METHOD",
    "CovariantDerivativeTableSet",
    "DuffyBuildConfig",
    "NearFieldInteractionTable",
    "SymmetryReductionDiagnostics",
    "build_covariant_derivative_table_set",
    "default_duffy_quad_orders",
    "duffy_quad_accum_1d_kernel",
    "duffy_quad_accum_2d_kernel",
    "duffy_quad_accum_3d_kernel",
    "duffy_quad_accum_const_kernel",
    "duffy_quad_accum_schedule",
    "fractional_cell_constant_table",
    "kernel_global_scaling_const_to_pymbolic",
    "normalize_near_field_tables",
    "sumpy_kernel_to_lambda",
    "validate_near_field_tables",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
