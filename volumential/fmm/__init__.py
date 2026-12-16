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

from volumential._runtime.device import (
    SumpyTimingFuture,
    inverse_id_map,
    level_to_rscale,
)
from volumential.fmm.driver import (
    BoxIndexArray,
    ExpansionWranglerInterface,
    FMMArray,
    StageResult,
    TreeIndependentDataForWranglerInterface,
    WranglerProtocol,
    drive_volume_fmm,
    make_volume_fmm_wrangler,
)
from volumential.fmm.flatiron import (
    FlatironFMMVolumeSolver,
    make_bhfmm2d_scalar_adapter,
    make_finufft_smooth_backend,
    make_flatiron_fmm_solver,
)
from volumential.fmm.fmmlib import (
    FMMLibBatchedStagesMixin,
    FPNDFMMLibExpansionWrangler,
    FPNDFMMLibTreeIndependentDataForWrangler,
)
from volumential.fmm.list4 import (
    LIST4_UPSAMPLING,
    List4UpsampledSources,
    List4UpsamplingMixin,
    apply_geometry_groups,
    build_geometry_groups,
    build_list4_upsampled_sources,
    default_list4_upsampling,
    list4_geometry_apply,
    list4_geometry_schedule,
    list4_upsampled_q_order,
    list4_upsampling_matrix,
    normalize_list4_upsampling,
)
from volumential.fmm.pde_conforming import (
    BasePDEConformingEngine,
    FMMLibPDEConformingEngine,
    PDEConformingBoxcodeEngine,
    PDEConformingConfig,
    normalize_pde_conforming_config,
    select_chebyshev_mode_indices,
)
from volumential.fmm.sumpy import (
    FPNDExpansionWrangler,
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    FPNDTreeIndependentDataForWrangler,
)
from volumential.tables.list1 import FusedPointQuadList1Correction
from volumential.tables.table import NearFieldPayloadCacheMixin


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
