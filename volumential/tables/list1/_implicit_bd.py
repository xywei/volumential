# SPDX-License-Identifier: MIT
"""Compatibility facade re-exporting implicit-:math:`B_d` List 1 kernels, plans, and evaluators."""

from __future__ import annotations

from volumential.tables.list1._execute import (
    build_list1_implicit_bd_plan,
    execute_list1_implicit_bd,
)
from volumential.tables.list1._kernels import (
    list1_implicit_b2_csr,
    list1_implicit_b2_csr_schedule,
    list1_implicit_b3_csr,
    list1_implicit_b3_csr_schedule,
)
from volumential.tables.list1._orbits import (
    CovariantOrbitDeviceBundle,
    ImplicitBdOrbitDeviceData,
    List1ImplicitBdCSRPlan,
    _resolve_implicit_bd_mats_dev,
    build_covariant_orbit_device_data,
    upload_implicit_bd_orbit_matrices,
)


__all__ = [
    "CovariantOrbitDeviceBundle", "ImplicitBdOrbitDeviceData",
    "List1ImplicitBdCSRPlan", "_resolve_implicit_bd_mats_dev",
    "build_covariant_orbit_device_data", "build_list1_implicit_bd_plan",
    "execute_list1_implicit_bd", "list1_implicit_b2_csr",
    "list1_implicit_b2_csr_schedule", "list1_implicit_b3_csr",
    "list1_implicit_b3_csr_schedule", "upload_implicit_bd_orbit_matrices",
]
