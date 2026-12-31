# SPDX-License-Identifier: MIT
"""Near-field interaction table construction and hyperoctahedral orbit symmetry."""

from __future__ import annotations

import contextlib

from volumential.tables.table._covariant import (
    CovariantDerivativeTableSet,
    build_covariant_derivative_table_set,
)
from volumential.tables.table._duffy_kernels import (
    _compile_duffy_quad_accum_native_c as _compile_duffy_quad_accum_native_c,
    duffy_quad_accum_1d_kernel,
    duffy_quad_accum_2d_kernel,
    duffy_quad_accum_3d_kernel,
    duffy_quad_accum_const_kernel,
    duffy_quad_accum_schedule,
)
from volumential.tables.table._helpers import (
    _ARITHMETIC_INVARIANT_CACHE as _ARITHMETIC_INVARIANT_CACHE,
    _DUFFY_NATIVE_C_CACHE as _DUFFY_NATIVE_C_CACHE,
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
    _duffy_fallback_is_disabled as _duffy_fallback_is_disabled,
    _is_auto_quad_order as _is_auto_quad_order,
    _kernel_symmetry_meta as _kernel_symmetry_meta,
    _require_integrable_duffy_kernel as _require_integrable_duffy_kernel,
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
    _prepare_table_data_and_entry_map as _prepare_table_data_and_entry_map,
    _table_data_fingerprint as _table_data_fingerprint,
    _unpack_raw_orbit_matrices as _unpack_raw_orbit_matrices,
    fractional_cell_constant_table,
    normalize_near_field_tables,
    validate_near_field_tables,
)
from volumential.tables.table._nearfield_table import NearFieldInteractionTable


__all__ = [
    "DUFFY_BUILDER_REVISION", "DUFFY_BUILD_ROUTINGS", "DUFFY_NO_FALLBACK_ENV_VAR",
    "DUFFY_ROW_SUM_WARN_TOL", "EXTERNAL_TABLE_BUILD_METHOD",
    "CovariantDerivativeTableSet", "DuffyBuildConfig", "NearFieldInteractionTable",
    "SymmetryReductionDiagnostics", "build_covariant_derivative_table_set",
    "default_duffy_quad_orders", "duffy_quad_accum_1d_kernel",
    "duffy_quad_accum_2d_kernel", "duffy_quad_accum_3d_kernel",
    "duffy_quad_accum_const_kernel", "duffy_quad_accum_schedule",
    "fractional_cell_constant_table", "kernel_global_scaling_const_to_pymbolic",
    "normalize_near_field_tables", "sumpy_kernel_to_lambda",
    "validate_near_field_tables",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
