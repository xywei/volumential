# SPDX-License-Identifier: MIT
"""Near-field tables built by a dimension-reducing identity.

Computes near-field table entries for homogeneous and logarithmic kernels in
2D and 3D using Legendre-basis Euler recurrences for near targets and slab or
tensor Gauss-Legendre quadrature for far targets.
"""

from __future__ import annotations

import importlib
from typing import Any


_EXPORTS: dict[str, tuple[str, ...]] = {
    "channels": ("HomogeneousChannel", "InverseDistanceChannel"),
    "layout": (
        "AUTOMATIC_IDENTITY_KERNELS", "IDENTITY_GENERATOR_REVISION",
        "IDENTITY_ORDER_LIMITS", "INTERNAL_IDENTITY_KERNELS",
        "POWER_IDENTITY_KERNELS", "SUPPORTED_IDENTITY_KERNELS",
        "IdentityBuildCertificate", "build_identity_table",
        "identity_cardinal_rows", "max_identity_order",
        "register_identity_table",
    ),
    "log_channel": ("LogDistanceChannel", "PlanarChannel"),
    "polyharmonic": (
        "HIGHEST_POWER", "DistancePowerChannel", "DistancePowerLogChannel",
        "EvenPowerChannel", "PowerSeriesAccuracyEstimate",
        "estimate_power_series_accuracy", "max_power_series_theta",
        "validate_power_series_accuracy",
    ),
    "region": ("AxisAlignedBox", "PlanarFace", "SourceRegion"),
    "routes": ("IdentityBuildConfig", "IdentityRouteError"),
}

_SUBMODULES = frozenset(
    (*_EXPORTS, "family", "family_compiled", "family_kernels", "family_planar",
     "family_spatial", "family_terms", "gradients", "legendre", "planar_routes",
     "second_derivatives", "third_derivatives")
)

_EXPORT_MAP: dict[str, str] = {
    name: mod for mod, names in _EXPORTS.items() for name in names
}

__all__ = [
    "AUTOMATIC_IDENTITY_KERNELS", "HIGHEST_POWER", "IDENTITY_GENERATOR_REVISION",
    "IDENTITY_ORDER_LIMITS", "INTERNAL_IDENTITY_KERNELS", "POWER_IDENTITY_KERNELS",
    "SUPPORTED_IDENTITY_KERNELS", "AxisAlignedBox", "DistancePowerChannel",
    "DistancePowerLogChannel", "EvenPowerChannel", "HomogeneousChannel",
    "IdentityBuildCertificate", "IdentityBuildConfig", "IdentityRouteError",
    "InverseDistanceChannel", "LogDistanceChannel", "PlanarChannel", "PlanarFace",
    "PowerSeriesAccuracyEstimate", "SourceRegion", "build_identity_table",
    "estimate_power_series_accuracy", "identity_cardinal_rows",
    "max_identity_order", "max_power_series_theta", "register_identity_table",
    "validate_power_series_accuracy",
]


def __getattr__(name: str) -> Any:
    mod = _EXPORT_MAP.get(name)
    if mod is not None:
        val = getattr(importlib.import_module(f"{__name__}.{mod}"), name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
