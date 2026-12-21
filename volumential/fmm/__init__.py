# SPDX-License-Identifier: MIT
"""Layer-4A volume FMM driver, expansion wranglers, and PDE-conforming acceleration.

Provides the unified two-pass volume FMM driver
(:func:`~volumential.fmm.driver.drive_volume_fmm`),
the wrangler protocol (:class:`~volumential.fmm.driver.WranglerProtocol` and
:class:`~volumential.fmm.driver.ExpansionWranglerInterface`), List 4 upsampling
and geometry groups (:mod:`volumential.fmm.list4`), and concrete FMM backends:

* :mod:`volumential.fmm.sumpy` — :mod:`sumpy`-based ``fpnd`` wrangler
  (:class:`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`, aliased as
  ``FPNDExpansionWrangler``).
* :mod:`volumential.fmm.fmmlib` — :mod:`pyfmmlib`-based ``fpnd`` wrangler
  (:class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`).
* :mod:`volumential.fmm.flatiron` — Flatiron ``fmm2dpy`` / ``fmm3dpy``
  volume-FMM bridge (:class:`~volumential.fmm.flatiron.FlatironFMMVolumeSolver`).
* :mod:`volumential.fmm.pde_conforming` — PDE-conforming and modal-compressed
  leaf-stage acceleration
  (:class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`,
  :class:`~volumential.fmm.pde_conforming.engine.PDEConformingBoxcodeEngine`,
  :class:`~volumential.fmm.pde_conforming.engine.FMMLibPDEConformingEngine`).
"""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # _runtime.device
    "SumpyTimingFuture": ("volumential._runtime.device", "SumpyTimingFuture"),
    "inverse_id_map": ("volumential._runtime.device", "inverse_id_map"),
    "level_to_rscale": ("volumential._runtime.device", "level_to_rscale"),
    # fmm._base
    "NearFieldPayloadCacheMixin": (
        "volumential.fmm._base",
        "NearFieldPayloadCacheMixin",
    ),
    # fmm.driver
    "BoxIndexArray": ("volumential.fmm.driver", "BoxIndexArray"),
    "ExpansionWranglerInterface": (
        "volumential.fmm.driver",
        "ExpansionWranglerInterface",
    ),
    "FMMArray": ("volumential.fmm.driver", "FMMArray"),
    "StageResult": ("volumential.fmm.driver", "StageResult"),
    "TreeIndependentDataForWranglerInterface": (
        "volumential.fmm.driver",
        "TreeIndependentDataForWranglerInterface",
    ),
    "WranglerProtocol": ("volumential.fmm.driver", "WranglerProtocol"),
    "drive_volume_fmm": ("volumential.fmm.driver", "drive_volume_fmm"),
    "make_volume_fmm_wrangler": (
        "volumential.fmm.driver",
        "make_volume_fmm_wrangler",
    ),
    # fmm.flatiron
    "FlatironFMMVolumeSolver": (
        "volumential.fmm.flatiron",
        "FlatironFMMVolumeSolver",
    ),
    "make_bhfmm2d_scalar_adapter": (
        "volumential.fmm.flatiron",
        "make_bhfmm2d_scalar_adapter",
    ),
    "make_finufft_smooth_backend": (
        "volumential.fmm.flatiron",
        "make_finufft_smooth_backend",
    ),
    "make_flatiron_fmm_solver": (
        "volumential.fmm.flatiron",
        "make_flatiron_fmm_solver",
    ),
    # fmm.fmmlib
    "FMMLibBatchedStagesMixin": (
        "volumential.fmm.fmmlib",
        "FMMLibBatchedStagesMixin",
    ),
    "FPNDFMMLibExpansionWrangler": (
        "volumential.fmm.fmmlib",
        "FPNDFMMLibExpansionWrangler",
    ),
    "FPNDFMMLibTreeIndependentDataForWrangler": (
        "volumential.fmm.fmmlib",
        "FPNDFMMLibTreeIndependentDataForWrangler",
    ),
    # fmm.list4
    "LIST4_UPSAMPLING": ("volumential.fmm.list4", "LIST4_UPSAMPLING"),
    "List4UpsampledSources": ("volumential.fmm.list4", "List4UpsampledSources"),
    "List4UpsamplingMixin": ("volumential.fmm.list4", "List4UpsamplingMixin"),
    "apply_geometry_groups": ("volumential.fmm.list4", "apply_geometry_groups"),
    "build_geometry_groups": ("volumential.fmm.list4", "build_geometry_groups"),
    "build_list4_upsampled_sources": (
        "volumential.fmm.list4",
        "build_list4_upsampled_sources",
    ),
    "default_list4_upsampling": (
        "volumential.fmm.list4",
        "default_list4_upsampling",
    ),
    "list4_geometry_apply": ("volumential.fmm.list4", "list4_geometry_apply"),
    "list4_geometry_schedule": (
        "volumential.fmm.list4",
        "list4_geometry_schedule",
    ),
    "list4_upsampled_q_order": (
        "volumential.fmm.list4",
        "list4_upsampled_q_order",
    ),
    "list4_upsampling_matrix": (
        "volumential.fmm.list4",
        "list4_upsampling_matrix",
    ),
    "normalize_list4_upsampling": (
        "volumential.fmm.list4",
        "normalize_list4_upsampling",
    ),
    # fmm.pde_conforming
    "BasePDEConformingEngine": (
        "volumential.fmm.pde_conforming.engine",
        "BasePDEConformingEngine",
    ),
    "FMMLibPDEConformingEngine": (
        "volumential.fmm.pde_conforming.engine",
        "FMMLibPDEConformingEngine",
    ),
    "PDEConformingBoxcodeEngine": (
        "volumential.fmm.pde_conforming.engine",
        "PDEConformingBoxcodeEngine",
    ),
    "PDEConformingConfig": (
        "volumential.fmm.pde_conforming.config",
        "PDEConformingConfig",
    ),
    "normalize_pde_conforming_config": (
        "volumential.fmm.pde_conforming.config",
        "normalize_pde_conforming_config",
    ),
    "select_chebyshev_mode_indices": (
        "volumential.fmm.pde_conforming.basis",
        "select_chebyshev_mode_indices",
    ),
    # fmm.sumpy
    "FPNDExpansionWrangler": ("volumential.fmm.sumpy", "FPNDExpansionWrangler"),
    "FPNDSumpyExpansionWrangler": (
        "volumential.fmm.sumpy",
        "FPNDSumpyExpansionWrangler",
    ),
    "FPNDSumpyTreeIndependentDataForWrangler": (
        "volumential.fmm.sumpy",
        "FPNDSumpyTreeIndependentDataForWrangler",
    ),
    "FPNDTreeIndependentDataForWrangler": (
        "volumential.fmm.sumpy",
        "FPNDTreeIndependentDataForWrangler",
    ),
    # tables.list1
    "FusedPointQuadList1Correction": (
        "volumential.tables.list1",
        "FusedPointQuadList1Correction",
    ),
}

__all__ = [
    "LIST4_UPSAMPLING",
    "BasePDEConformingEngine",
    "BoxIndexArray",
    "ExpansionWranglerInterface",
    "FMMArray",
    "FMMLibBatchedStagesMixin",
    "FMMLibPDEConformingEngine",
    "FPNDExpansionWrangler",
    "FPNDFMMLibExpansionWrangler",
    "FPNDFMMLibTreeIndependentDataForWrangler",
    "FPNDSumpyExpansionWrangler",
    "FPNDSumpyTreeIndependentDataForWrangler",
    "FPNDTreeIndependentDataForWrangler",
    "FlatironFMMVolumeSolver",
    "FusedPointQuadList1Correction",
    "List4UpsampledSources",
    "List4UpsamplingMixin",
    "NearFieldPayloadCacheMixin",
    "PDEConformingBoxcodeEngine",
    "PDEConformingConfig",
    "StageResult",
    "SumpyTimingFuture",
    "TreeIndependentDataForWranglerInterface",
    "WranglerProtocol",
    "apply_geometry_groups",
    "build_geometry_groups",
    "build_list4_upsampled_sources",
    "default_list4_upsampling",
    "drive_volume_fmm",
    "inverse_id_map",
    "level_to_rscale",
    "list4_geometry_apply",
    "list4_geometry_schedule",
    "list4_upsampled_q_order",
    "list4_upsampling_matrix",
    "make_bhfmm2d_scalar_adapter",
    "make_finufft_smooth_backend",
    "make_flatiron_fmm_solver",
    "make_volume_fmm_wrangler",
    "normalize_list4_upsampling",
    "normalize_pde_conforming_config",
    "select_chebyshev_mode_indices",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public :mod:`volumential.fmm` exports (PEP 562)."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__})
