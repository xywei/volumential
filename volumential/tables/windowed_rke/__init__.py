# SPDX-License-Identifier: MIT
"""Certified windowed and unwindowed reduced kernel expansion (RKE) tables."""

from __future__ import annotations

import contextlib

from volumential.tables.windowed_rke import (
    _core as _c,
    _per_target as _per_target,
    _unwindowed as _unwindowed,
)
from volumential.tables.windowed_rke._core import (
    AUTOMATIC_WINDOW_THETA,
    MAX_AUTO_MATCHED_WINDOW_THETA,
    MAX_AUTO_MATCHED_WINDOW_THETA_3D,
    MAX_AUTOMATIC_WINDOWED_ORDER,
    WINDOW_COVERAGE_RELATIVE_TOLERANCE,
    WINDOWED_PROVENANCE_METHOD,
    RKEAssemblyError,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    RKEWindowCoverageError,
    WindowedTable,
    assemble_windowed_damped_table,
    assemble_windowed_parameterized_table,
    assemble_windowed_table,
    build_windowed_table,
    damped_kernel_deriv_radial,
    damped_kernel_radial,
    find_windowed_table,
    get_windowed_channel_table,
    kernel_parameter_name,
    resolve_window_theta,
    scalar_kernel_parameter,
    separable_windowed_channel_entries,
    separable_windowed_channel_family_batch,
    windowed_channel_profile,
    windowed_deriv_remainder_profile,
    windowed_remainder_profile,
)
from volumential.tables.windowed_rke._per_target import (
    UNWINDOWED_PER_TARGET_MAX_THETA,
    UNWINDOWED_PER_TARGET_ORDERS,
    UNWINDOWED_PER_TARGET_PROVENANCE_METHOD,
    UNWINDOWED_PER_TARGET_SAFETY_FACTOR,
    UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE,
    UnwindowedPerTargetChoice,
    assemble_unwindowed_per_target_table,
    build_unwindowed_per_target_terms,
    choose_unwindowed_per_target_parameters,
)
from volumential.tables.windowed_rke._unwindowed import (
    MAX_UNWINDOWED_TERMS,
    UNWINDOWED_PROVENANCE_METHOD,
    UNWINDOWED_RULE_MAX_THETA,
    UNWINDOWED_RULE_ORDERS,
    UNWINDOWED_SAFETY_FACTOR,
    UNWINDOWED_SMALLEST_TOLERANCE,
    UNWINDOWED_THETA_LIMITS,
    UnwindowedChoice,
    assemble_unwindowed_parameterized_table,
    choose_unwindowed_parameters,
    get_power_term_table,
    unwindowed_a_priori_estimate,
    unwindowed_coefficients,
    unwindowed_remainder_profile,
    unwindowed_table_provenance,
    unwindowed_theta_limit,
)


_unwindowed_rule = _unwindowed
_per_target_rule = _per_target
_reduced_powers = _per_target

__all__ = [
    "AUTOMATIC_WINDOW_THETA", "MAX_AUTOMATIC_WINDOWED_ORDER",
    "MAX_AUTO_MATCHED_WINDOW_THETA", "MAX_AUTO_MATCHED_WINDOW_THETA_3D",
    "MAX_UNWINDOWED_TERMS",
    "UNWINDOWED_PER_TARGET_MAX_THETA", "UNWINDOWED_PER_TARGET_ORDERS",
    "UNWINDOWED_PER_TARGET_PROVENANCE_METHOD", "UNWINDOWED_PER_TARGET_SAFETY_FACTOR",
    "UNWINDOWED_PER_TARGET_SMALLEST_TOLERANCE", "UNWINDOWED_PROVENANCE_METHOD",
    "UNWINDOWED_RULE_MAX_THETA", "UNWINDOWED_RULE_ORDERS",
    "UNWINDOWED_SAFETY_FACTOR", "UNWINDOWED_SMALLEST_TOLERANCE",
    "UNWINDOWED_THETA_LIMITS", "WINDOWED_PROVENANCE_METHOD",
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE", "RKEAssemblyError",
    "RKEParameterRangeError", "RKEQuadratureError", "RKEWindowConditioningError",
    "RKEWindowCoverageError", "UnwindowedChoice", "UnwindowedPerTargetChoice",
    "WindowedTable", "assemble_unwindowed_parameterized_table",
    "assemble_unwindowed_per_target_table", "assemble_windowed_damped_table",
    "assemble_windowed_parameterized_table", "assemble_windowed_table",
    "build_unwindowed_per_target_terms", "build_windowed_table",
    "choose_unwindowed_parameters", "choose_unwindowed_per_target_parameters",
    "damped_kernel_deriv_radial", "damped_kernel_radial", "find_windowed_table",
    "get_power_term_table", "get_windowed_channel_table", "kernel_parameter_name",
    "resolve_window_theta", "scalar_kernel_parameter",
    "separable_windowed_channel_entries", "separable_windowed_channel_family_batch",
    "unwindowed_a_priori_estimate", "unwindowed_coefficients",
    "unwindowed_remainder_profile", "unwindowed_table_provenance",
    "unwindowed_theta_limit", "windowed_channel_profile",
    "windowed_deriv_remainder_profile", "windowed_remainder_profile",
]

for _k, _v in vars(_c).items():
    if _k.startswith("_") and not _k.startswith("__"):
        globals().setdefault(_k, _v)
for _n in __all__:
    if (_o := globals().get(_n)) is not None and getattr(
        _o, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _k, _v, _n, _o, _c, contextlib
