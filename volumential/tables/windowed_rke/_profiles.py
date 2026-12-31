# SPDX-License-Identifier: MIT
"""Compatibility facade for windowed RKE profile and validation helpers."""

from __future__ import annotations

from volumential.tables.windowed_rke._core import (
    _EULER_GAMMA,
    WINDOW_COVERAGE_RELATIVE_TOLERANCE,
    RKEAssemblyError,
    RKEParameterRangeError,
    RKEQuadratureError,
    RKEWindowConditioningError,
    RKEWindowCoverageError,
    _box_extent,
    _RadialProfile,
    _real_parameter_unit_kernel,
    _require_dim_q_order,
    _require_dimension,
    _require_finite_positive,
    _require_integer,
)


__all__ = [
    "WINDOW_COVERAGE_RELATIVE_TOLERANCE",
    "_EULER_GAMMA",
    "RKEAssemblyError",
    "RKEParameterRangeError",
    "RKEQuadratureError",
    "RKEWindowConditioningError",
    "RKEWindowCoverageError",
    "_RadialProfile",
    "_box_extent",
    "_real_parameter_unit_kernel",
    "_require_dim_q_order",
    "_require_dimension",
    "_require_finite_positive",
    "_require_integer",
]
