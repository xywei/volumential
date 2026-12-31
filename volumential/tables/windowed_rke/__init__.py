# SPDX-License-Identifier: MIT
"""Certified windowed reduced kernel expansion (RKE) near-field table assembly.

Separates a parameterized screened kernel (Helmholtz, Yukawa, or complex-damped)
into a parameter-independent family of singular Gaussian-windowed channels
``psi_m(r)`` and a smooth bounded remainder ``R(r)``. Channel families are built
jointly in milliseconds via batched 1D separable quadrature
and cached on disk; new parameters require
only cheap smooth Gauss-Legendre integration of ``R(r)`` and linear
recombination.

:func:`assemble_unwindowed_parameterized_table` does the same without the window,
from identity tables of pure powers of ``r``, where ``|parameter|`` times the box
width is moderate.
"""

from __future__ import annotations

import contextlib

from volumential.tables.windowed_rke import _profiles as _profiles_mod
from volumential.tables.windowed_rke._assembly import (
    _assemble_windowed_unit as _assemble_windowed_unit,
    _build_or_load_channel_family as _build_or_load_channel_family,
    _build_radial_ppoly as _build_radial_ppoly,
    _channel_family_cache_path as _channel_family_cache_path,
    _finalize_assembled_table as _finalize_assembled_table,
    _reduced_entry_groups as _reduced_entry_groups,
    _resolve_smooth_quad_order as _resolve_smooth_quad_order,
    _smooth_remainder_entry_values as _smooth_remainder_entry_values,
    _windowed_channel_skeleton as _windowed_channel_skeleton,
    assemble_windowed_damped_table,
    assemble_windowed_parameterized_table,
    get_windowed_channel_table,
)
from volumential.tables.windowed_rke._catalog import (
    WindowedTable,
    assemble_windowed_table,
    build_windowed_table,
    find_windowed_table,
    kernel_parameter_name,
    scalar_kernel_parameter,
)
from volumential.tables.windowed_rke._profiles import (
    _CHANNEL_CACHE_FORMAT_VERSION as _CHANNEL_CACHE_FORMAT_VERSION,
    _EULER_GAMMA as _EULER_GAMMA,
    _EXPINT_CF_MAX_ITERATIONS as _EXPINT_CF_MAX_ITERATIONS,
    _REAL_TABLE_IMAG_REL_TOL as _REAL_TABLE_IMAG_REL_TOL,
    RKEAssemblyError,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    RKEWindowCoverageError,
    _AssemblyResult as _AssemblyResult,
    _basis_l1_norms as _basis_l1_norms,
    _basis_l1_norms_1d as _basis_l1_norms_1d,
    _box_extent as _box_extent,
    _generalized_exponential_integral_cf as _generalized_exponential_integral_cf,
    _normalized_windowed_deriv_profiles_all as _normalized_windowed_deriv_profiles_all,  # noqa: E501
    _normalized_windowed_profiles_all as _normalized_windowed_profiles_all,
    _parse_windowed_kernel_name as _parse_windowed_kernel_name,
    _RadialProfile as _RadialProfile,
    _real_parameter_unit_kernel as _real_parameter_unit_kernel,
    _real_parameter_unit_kernel_deriv as _real_parameter_unit_kernel_deriv,
    _require_deriv_spec as _require_deriv_spec,
    _require_dim_q_order as _require_dim_q_order,
    _require_dimension as _require_dimension,
    _require_finite_nonzero_zeta as _require_finite_nonzero_zeta,
    _require_finite_positive as _require_finite_positive,
    _require_integer as _require_integer,
    _selected_decay_root as _selected_decay_root,
    _windowed_coefficients as _windowed_coefficients,
    damped_kernel_deriv_radial,
    damped_kernel_radial,
    windowed_channel_profile,
    windowed_deriv_remainder_profile,
    windowed_remainder_profile,
)
from volumential.tables.windowed_rke._separable import (
    _gaussian_cardinals as _gaussian_cardinals,
    _gaussian_cardinals_deriv as _gaussian_cardinals_deriv,
    _gaussian_cardinals_quadrature as _gaussian_cardinals_quadrature,
    _gaussian_cardinals_recurrence as _gaussian_cardinals_recurrence,
    _gl_rule as _gl_rule,
    _heat_s_grid as _heat_s_grid,
    _unit_gauss_diff_matrix as _unit_gauss_diff_matrix,
    _unit_gauss_nodes_and_bary_weights as _unit_gauss_nodes_and_bary_weights,
    _validate_separable_args as _validate_separable_args,
    separable_windowed_channel_entries,
    separable_windowed_channel_family_batch,
)
from volumential.tables.windowed_rke._unwindowed import (
    UNWINDOWED_PROVENANCE_METHOD,
    assemble_unwindowed_parameterized_table,
    get_power_term_table,
    unwindowed_coefficients,
    unwindowed_remainder_profile,
    unwindowed_table_provenance,
)
from volumential.tables.windowed_rke._unwindowed_rule import (
    MAX_UNWINDOWED_TERMS,
    UNWINDOWED_RULE_MAX_THETA,
    UNWINDOWED_RULE_ORDERS,
    UNWINDOWED_SAFETY_FACTOR,
    UNWINDOWED_SMALLEST_TOLERANCE,
    UNWINDOWED_THETA_LIMITS,
    UnwindowedChoice,
    choose_unwindowed_parameters,
    unwindowed_a_priori_estimate,
    unwindowed_theta_limit,
)


#: Relative tolerance on the closed coverage disk ``|zeta| <= (Theta / b)^2``.
WINDOW_COVERAGE_RELATIVE_TOLERANCE = (
    _profiles_mod.WINDOW_COVERAGE_RELATIVE_TOLERANCE
)

#: Highest order the table manager's automatic builder assembles this way. It is
#: the highest one whose tables were measured against references.
MAX_AUTOMATIC_WINDOWED_ORDER = _profiles_mod.MAX_AUTOMATIC_WINDOWED_ORDER

#: Largest ``|parameter| * box_extent`` the automatic builder assembles, and
#: the ``window_theta`` it assembles with.
AUTOMATIC_WINDOW_THETA = _profiles_mod.AUTOMATIC_WINDOW_THETA

#: ``provenance_method`` of the tables :func:`build_windowed_table` makes.
WINDOWED_PROVENANCE_METHOD = _profiles_mod.WINDOWED_PROVENANCE_METHOD

__all__ = [
    "AUTOMATIC_WINDOW_THETA",
    "MAX_AUTOMATIC_WINDOWED_ORDER",
    "MAX_UNWINDOWED_TERMS",
    "UNWINDOWED_PROVENANCE_METHOD",
    "UNWINDOWED_RULE_MAX_THETA",
    "UNWINDOWED_RULE_ORDERS",
    "UNWINDOWED_SAFETY_FACTOR",
    "UNWINDOWED_SMALLEST_TOLERANCE",
    "UNWINDOWED_THETA_LIMITS",
    "WINDOWED_PROVENANCE_METHOD",
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE",
    "RKEAssemblyError",
    "RKEParameterRangeError",
    "RKEQuadratureError",
    "RKEWindowConditioningError",
    "RKEWindowCoverageError",
    "UnwindowedChoice",
    "WindowedTable",
    "assemble_unwindowed_parameterized_table",
    "assemble_windowed_damped_table",
    "assemble_windowed_parameterized_table",
    "assemble_windowed_table",
    "build_windowed_table",
    "choose_unwindowed_parameters",
    "damped_kernel_deriv_radial",
    "damped_kernel_radial",
    "find_windowed_table",
    "get_power_term_table",
    "get_windowed_channel_table",
    "kernel_parameter_name",
    "scalar_kernel_parameter",
    "separable_windowed_channel_entries",
    "separable_windowed_channel_family_batch",
    "unwindowed_a_priori_estimate",
    "unwindowed_coefficients",
    "unwindowed_remainder_profile",
    "unwindowed_table_provenance",
    "unwindowed_theta_limit",
    "windowed_channel_profile",
    "windowed_deriv_remainder_profile",
    "windowed_remainder_profile",
]

for _export_name, _export_obj in list(globals().items()):
    if _export_name.startswith("__"):
        continue
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib, _profiles_mod
