# SPDX-License-Identifier: MIT
"""Certified windowed and unwindowed reduced kernel expansion (RKE) tables."""

from __future__ import annotations

import contextlib

from volumential.tables.windowed_rke import _core as _c
from volumential.tables.windowed_rke._core import (
    AUTOMATIC_WINDOW_THETA,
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
    scalar_kernel_parameter,
    separable_windowed_channel_entries,
    separable_windowed_channel_family_batch,
    windowed_channel_profile,
    windowed_deriv_remainder_profile,
    windowed_remainder_profile,
)
from volumential.tables.windowed_rke._unwindowed import (
    MAX_UNWINDOWED_TERMS,
    UNWINDOWED_PROVENANCE_METHOD,
    UNWINDOWED_THETA_LIMITS,
    assemble_unwindowed_parameterized_table,
    get_power_term_table,
    unwindowed_coefficients,
    unwindowed_remainder_profile,
    unwindowed_theta_limit,
)


__all__ = [
    "AUTOMATIC_WINDOW_THETA", "MAX_AUTOMATIC_WINDOWED_ORDER",
    "MAX_UNWINDOWED_TERMS", "UNWINDOWED_PROVENANCE_METHOD",
    "UNWINDOWED_THETA_LIMITS", "WINDOWED_PROVENANCE_METHOD",
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE", "RKEAssemblyError",
    "RKEParameterRangeError", "RKEQuadratureError", "RKEWindowConditioningError",
    "RKEWindowCoverageError", "WindowedTable",
    "assemble_unwindowed_parameterized_table", "assemble_windowed_damped_table",
    "assemble_windowed_parameterized_table", "assemble_windowed_table",
    "build_windowed_table", "damped_kernel_deriv_radial", "damped_kernel_radial",
    "find_windowed_table", "get_power_term_table", "get_windowed_channel_table",
    "kernel_parameter_name", "scalar_kernel_parameter",
    "separable_windowed_channel_entries",
    "separable_windowed_channel_family_batch", "unwindowed_coefficients",
    "unwindowed_remainder_profile", "unwindowed_theta_limit",
    "windowed_channel_profile", "windowed_deriv_remainder_profile",
    "windowed_remainder_profile",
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
