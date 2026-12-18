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
  :data:`volumential_version`).
"""

from volumential import dmk, extensions, fmm, kernels, mesh, source, tables
from volumential._runtime.device import create_fp64_context
from volumential.fmm.driver import drive_volume_fmm
from volumential.mesh import (
    MeshGen1D,
    MeshGen2D,
    MeshGen3D,
    build_geometry_info,
    interpolate_volume_potential,
)
from volumential.source import V, VolumePotentialSource, create_array_context
from volumential.tables import (
    DuffyBuildConfig,
    NearFieldInteractionTable,
    NearFieldInteractionTableManager,
)
from volumential.version import VERSION, VERSION_TEXT


#: The package version as a string, i.e.
#: :data:`volumential.version.VERSION_TEXT`.
volumential_version = VERSION_TEXT

__all__ = [
    "VERSION",
    "VERSION_TEXT",
    "DuffyBuildConfig",
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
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
    "source",
    "tables",
    "volumential_version",
]

# vim: filetype=pyopencl:fdm=marker
