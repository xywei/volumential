# SPDX-License-Identifier: MIT
"""Volumential computes 2D and 3D volume potentials using the fast multipole
method and Dual-Space Multilevel Kernel-Splitting (DMK).

This module is the package entry point.  It owns

- the re-exported top-level names and subpackages listed in ``__all__``
  (:mod:`~volumential.kernels`, :mod:`~volumential.mesh`,
  :mod:`~volumential.tables`, :mod:`~volumential.fmm`,
  :mod:`~volumential.dmk`, :mod:`~volumential.source`,
  :mod:`~volumential.extensions`), and
- the package version metadata (``VERSION``, ``VERSION_TEXT``,
  ``volumential_version``).
"""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"dmk", "extensions", "fmm", "kernels", "mesh", "source", "tables"}
)

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "VERSION": ("volumential.version", "VERSION"),
    "VERSION_TEXT": ("volumential.version", "VERSION_TEXT"),
    "volumential_version": ("volumential.version", "VERSION_TEXT"),
    "create_fp64_context": ("volumential._runtime.device", "create_fp64_context"),
    "DynamicRangeCheck": ("volumential._runtime.precision", "DynamicRangeCheck"),
    "PrecisionPolicy": ("volumential._runtime.precision", "PrecisionPolicy"),
    "PrecisionReport": ("volumential._runtime.precision", "PrecisionReport"),
    "PrecisionTrace": ("volumential._runtime.precision", "PrecisionTrace"),
    "resolve_precision": ("volumential._runtime.precision", "resolve_precision"),
    "select_precision": ("volumential._runtime.precision", "select_precision"),
    "drive_volume_fmm": ("volumential.fmm.driver", "drive_volume_fmm"),
    "MeshGen1D": ("volumential.mesh.meshgen", "MeshGen1D"),
    "MeshGen2D": ("volumential.mesh.meshgen", "MeshGen2D"),
    "MeshGen3D": ("volumential.mesh.meshgen", "MeshGen3D"),
    "build_geometry_info": ("volumential.mesh.meshgen", "build_geometry_info"),
    "interpolate_volume_potential": (
        "volumential.mesh.interpolation",
        "interpolate_volume_potential",
    ),
    "V": ("volumential.source", "V"),
    "VolumePotentialSource": ("volumential.source", "VolumePotentialSource"),
    "create_array_context": ("volumential.source", "create_array_context"),
    "DuffyBuildConfig": ("volumential.tables.table", "DuffyBuildConfig"),
    "NearFieldInteractionTable": (
        "volumential.tables.table",
        "NearFieldInteractionTable",
    ),
    "NearFieldInteractionTableManager": (
        "volumential.tables.cache",
        "NearFieldInteractionTableManager",
    ),
}

__all__ = [
    "VERSION",
    "VERSION_TEXT",
    "DuffyBuildConfig",
    "DynamicRangeCheck",
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "PrecisionPolicy",
    "PrecisionReport",
    "PrecisionTrace",
    "V",
    "VolumePotentialSource",
    "build_geometry_info",
    "create_array_context",
    "create_fp64_context",
    "dmk",
    "drive_volume_fmm",
    "extensions",
    "fmm",
    "interpolate_volume_potential",
    "kernels",
    "mesh",
    "resolve_precision",
    "select_precision",
    "source",
    "tables",
    "volumential_version",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level subpackages and re-exported public symbols."""
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"volumential.{name}")
        globals()[name] = mod
        return mod
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        mod_name, attr_name = target
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy re-exports."""
    return sorted(set(globals()) | set(__all__))


# vim: filetype=pyopencl:fdm=marker
