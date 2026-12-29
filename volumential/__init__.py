# SPDX-License-Identifier: MIT
"""Fast volume potentials, DMK, surface BIEs, cut-cell BVPs, and RCIP solvers.

This module is the lazy top-level entry point for ``volumential``.  Core
dependencies (``loopty``, ``modepy``, ``numpy``, ``scipy``) provide pure-CPU
execution via compiled Loopty-C across nearly all subpackages; optional extras
enable GPU/OpenCL (``volumential[gpu]``), symbolic :mod:`pytential` coupled
volume-boundary integral equations (``volumential[bie]`` or
``volumential[inducer]``), and external Fortran FMMLib
(``volumential[fmmlib]``).

Quick routing
-------------
- **Pick a volume-potential engine**: call
  :func:`~volumential.fmm.engine_selection.select_far_field_engine` or browse
  :mod:`volumential.fmm` (``ExpM2L``, ``TaylorM2L``, ``PDE-conforming``,
  ``UnifiedBoxCode``, wideband Helmholtz, Fast BBQ, universal target-specific
  :math:`O(p)`, octree BIE multigrid, curved cut-cells, and 2D/3D RCIP).
- **Table-free volume potentials & kernel splitting**: use
  :mod:`volumential.dmk` (:func:`~volumential.dmk.box_dmk.make_box_dmk_solver`
  for zero-table single-shot or high-order solves;
  :class:`~volumential.dmk.solver.DMKBoxTreeSolver` for general splittings).
- **Second-kind volume integral equations**: use :mod:`volumential.solvers`
  (:func:`~volumential.solvers.mixed_precision.solve_volume_ie_mixed_precision`,
  :func:`~volumential.solvers.mixed_precision.mixed_precision_fgmres`).
- **Coupled volume-boundary symbolic workflows**: use
  :mod:`volumential.source` (:class:`~volumential.source.VolumePotentialSource`,
  :func:`~volumential.source.V`; requires ``volumential[bie]``).
- **Precision & threading**: ``precision="auto"`` handles tolerance routing,
  automatic linear rescaling across ``1e-38..1e38``, ``fp64`` promotion at
  high 3D quadrature order (``q >= 14``), and CPU avoidance of emulated
  ``fp16``.  For clean OpenMP scaling on CPU, pair ``OMP_NUM_THREADS=N`` with
  ``OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1``.

Subpackage map
--------------
All subpackages and top-level symbols in ``__all__`` resolve lazily:

- :mod:`~volumential.tree` — 2D/3D Morton geometry, adaptive trees, and
  occupied box trees (CPU-ready).
- :mod:`~volumential.kernels` — free-space Green's functions, special
  functions, Gaussian fixtures, and lazy symbolic kernel helpers.
- :mod:`~volumential.mesh` — box-mesh generators, 2:1 adaptive
  :class:`~volumential.mesh.tree.BoxTree`, and Loopty interpolation.
- :mod:`~volumential.tables` — Duffy, identity, windowed RKE, and recipe
  near-field tables, hyperoctahedral orbits, SQLite cache, and List 1.
- :mod:`~volumential.fmm` — volume FMM, surface BIE, cut-cell, and RCIP
  engines.
- :mod:`~volumential.dmk` — Dual-Space Multilevel Kernel-Splitting and
  table-free Box-DMK.
- :mod:`~volumential.solvers` — mixed-precision FGMRES and iterative
  refinement.
- :mod:`~volumential.source` — :mod:`pytential` volume-potential interop
  (``volumential[bie]``).
- :mod:`~volumential.extensions` — 2D/3D curved-body source extension and
  mixed-derivative tables.
- Version metadata: ``VERSION``, ``VERSION_TEXT``, ``volumential_version``.
"""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "dmk",
        "extensions",
        "fmm",
        "kernels",
        "mesh",
        "solvers",
        "source",
        "tables",
        "tree",
    }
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
    "MixedPrecisionSolveResult": (
        "volumential.solvers.mixed_precision",
        "MixedPrecisionSolveResult",
    ),
    "fgmres": ("volumential.solvers.mixed_precision", "fgmres"),
    "mixed_precision_fgmres": (
        "volumential.solvers.mixed_precision",
        "mixed_precision_fgmres",
    ),
    "mixed_precision_iterative_refinement": (
        "volumential.solvers.mixed_precision",
        "mixed_precision_iterative_refinement",
    ),
    "solve_volume_ie_mixed_precision": (
        "volumential.solvers.mixed_precision",
        "solve_volume_ie_mixed_precision",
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
    "MixedPrecisionSolveResult",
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
    "fgmres",
    "fmm",
    "interpolate_volume_potential",
    "kernels",
    "mesh",
    "mixed_precision_fgmres",
    "mixed_precision_iterative_refinement",
    "resolve_precision",
    "select_precision",
    "solve_volume_ie_mixed_precision",
    "solvers",
    "source",
    "tables",
    "tree",
    "volumential_version",
]


_OPTIONAL_DEPENDENCY_EXTRAS: dict[str, str] = {
    "pyopencl": "gpu",
    "loopy": "gpu",
    "boxtree": "gpu",
    "meshmode": "bie",
    "arraycontext": "bie",
    "pytential": "bie",
    "sumpy": "bie",
    "pymbolic": "bie",
    "pytools": "bie",
    "gmsh_interop": "bie",
    "pyfmmlib": "fmmlib",
}


def _import_with_extra_hint(mod_name: str, symbol: str | None = None) -> Any:
    """Import *mod_name*, adding an install hint if an optional extra is absent."""
    try:
        return importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        root_pkg = (exc.name or "").split(".")[0]
        extra = _OPTIONAL_DEPENDENCY_EXTRAS.get(root_pkg)
        if extra is not None:
            target_label = f"{mod_name}.{symbol}" if symbol else mod_name
            bundle_hint = "" if extra == "fmmlib" else " (or volumential[inducer])"
            raise ImportError(
                f"{target_label!r} requires optional dependency {root_pkg!r}. "
                f"Install volumential[{extra}]{bundle_hint}."
            ) from exc
        raise


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level subpackages and re-exported public symbols."""
    if name in _LAZY_SUBMODULES:
        mod = _import_with_extra_hint(f"volumential.{name}")
        globals()[name] = mod
        return mod
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        mod_name, attr_name = target
        val = getattr(_import_with_extra_hint(mod_name, attr_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted module attributes including lazy re-exports."""
    return sorted(set(globals()) | set(__all__))


# vim: filetype=pyopencl:fdm=marker
