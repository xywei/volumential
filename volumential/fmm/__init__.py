# SPDX-License-Identifier: MIT
"""Layer-4A volume FMM driver, expansion wranglers, and PDE-conforming acceleration.

Provides the unified two-pass volume FMM driver
(:func:`~volumential.fmm.driver.drive_volume_fmm`), the zero-``boxtree.traversal``
native FMM driver (:mod:`volumential.fmm.native_driver`,
:func:`~volumential.fmm.native_driver.drive_native_fmm`,
:class:`~volumential.fmm.native_driver.NativeFMMPlan`, and
:class:`~volumential.fmm.native_driver.NativeTraversalAdapter`),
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
* :mod:`volumential.fmm.point_potential`: 3D Laplace volume potential at arbitrary
  points by direct sums
  (:func:`~volumential.fmm.point_potential.potential_at_points`).
"""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # _runtime.device
    "SumpyTimingFuture": ("volumential._runtime.device", "SumpyTimingFuture"),
    "inverse_id_map": ("volumential._runtime.device", "inverse_id_map"),
    "level_to_rscale": ("volumential._runtime.device", "level_to_rscale"),
    # _runtime.precision
    "DEFAULT_PRECISION_POLICY": (
        "volumential._runtime.precision",
        "DEFAULT_PRECISION_POLICY",
    ),
    "DynamicRangeCheck": ("volumential._runtime.precision", "DynamicRangeCheck"),
    "PrecisionPolicy": ("volumential._runtime.precision", "PrecisionPolicy"),
    "PrecisionReport": ("volumential._runtime.precision", "PrecisionReport"),
    "PrecisionTrace": ("volumential._runtime.precision", "PrecisionTrace"),
    "resolve_precision": ("volumential._runtime.precision", "resolve_precision"),
    "select_precision": ("volumential._runtime.precision", "select_precision"),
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
    # fmm.point_potential
    "potential_at_points": (
        "volumential.fmm.point_potential",
        "potential_at_points",
    ),
    # fmm.native_driver
    "FMMTraversalMode": ("volumential.fmm.native_driver", "FMMTraversalMode"),
    "NativeFMMMemoryReport": (
        "volumential.fmm.native_driver",
        "NativeFMMMemoryReport",
    ),
    "NativeFMMPlan": ("volumential.fmm.native_driver", "NativeFMMPlan"),
    "NativeSepSmallerLevelInfo": (
        "volumential.fmm.native_driver",
        "NativeSepSmallerLevelInfo",
    ),
    "NativeTranslationClassesInfo": (
        "volumential.fmm.native_driver",
        "NativeTranslationClassesInfo",
    ),
    "NativeTraversalAdapter": (
        "volumential.fmm.native_driver",
        "NativeTraversalAdapter",
    ),
    "NativeTraversalMode": (
        "volumential.fmm.native_driver",
        "NativeTraversalMode",
    ),
    "VALID_FMM_TRAVERSAL_MODES": (
        "volumential.fmm.native_driver",
        "VALID_FMM_TRAVERSAL_MODES",
    ),
    "VALID_NATIVE_TRAVERSAL_MODES": (
        "volumential.fmm.native_driver",
        "VALID_NATIVE_TRAVERSAL_MODES",
    ),
    "build_native_fmm_plan": (
        "volumential.fmm.native_driver",
        "build_native_fmm_plan",
    ),
    "build_native_traversal": (
        "volumential.fmm.native_driver",
        "build_native_traversal",
    ),
    "drive_native_fmm": ("volumential.fmm.native_driver", "drive_native_fmm"),
    "drive_native_fmm_batch": (
        "volumential.fmm.native_driver",
        "drive_native_fmm_batch",
    ),
    "validate_traversal_mode": (
        "volumential.fmm.native_driver",
        "validate_traversal_mode",
    ),
    # fmm.exp_m2l
    "CONE_NAMES": ("volumential.fmm.exp_m2l", "CONE_NAMES"),
    "ExpM2LConfig": ("volumential.fmm.exp_m2l", "ExpM2LConfig"),
    "ExpM2LFarFieldEngine": ("volumential.fmm.exp_m2l", "ExpM2LFarFieldEngine"),
    "ExpM2LPDEConformingEngine": (
        "volumential.fmm.exp_m2l",
        "ExpM2LPDEConformingEngine",
    ),
    "ExpM2LQuadratureRule": ("volumential.fmm.exp_m2l", "ExpM2LQuadratureRule"),
    "M2EE2LOperators": ("volumential.fmm.exp_m2l", "M2EE2LOperators"),
    "build_exp_m2l_quadrature": (
        "volumential.fmm.exp_m2l",
        "build_exp_m2l_quadrature",
    ),
    "classify_list2_offset": ("volumential.fmm.exp_m2l", "classify_list2_offset"),
    "make_exp_m2l_solver": ("volumential.fmm.exp_m2l", "make_exp_m2l_solver"),
    "select_exp_m2l_order": ("volumential.fmm.exp_m2l", "select_exp_m2l_order"),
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
    "stokes_near_field_tables": (
        "volumential.fmm.flatiron",
        "stokes_near_field_tables",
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
    "clear_list4_canonical_cache": (
        "volumential.fmm.list4",
        "clear_list4_canonical_cache",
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
    # fmm.taylor_m2l
    "TaylorM2LConfig": ("volumential.fmm.taylor_m2l", "TaylorM2LConfig"),
    "TaylorM2LFarFieldEngine": (
        "volumential.fmm.taylor_m2l",
        "TaylorM2LFarFieldEngine",
    ),
    "TaylorM2LPDEConformingEngine": (
        "volumential.fmm.taylor_m2l",
        "TaylorM2LPDEConformingEngine",
    ),
    "make_taylor_m2l_solver": (
        "volumential.fmm.taylor_m2l",
        "make_taylor_m2l_solver",
    ),
    # fmm.ooc_far_field
    "ArrayOutputSink": ("volumential.fmm.ooc_far_field", "ArrayOutputSink"),
    "ArraySourceProvider": ("volumential.fmm.ooc_far_field", "ArraySourceProvider"),
    "ChunkLocalCSR": ("volumential.fmm.ooc_far_field", "ChunkLocalCSR"),
    "HaloLRUCache": (
        "volumential.fmm.ooc_far_field",
        "HaloLRUCache",
    ),
    "HierarchicalOOCFMMEngine": (
        "volumential.fmm.ooc_far_field",
        "HierarchicalOOCFMMEngine",
    ),
    "HierarchicalOOCPlan": (
        "volumential.fmm.ooc_far_field",
        "HierarchicalOOCPlan",
    ),
    "HierarchicalOOCTelemetry": (
        "volumential.fmm.ooc_far_field",
        "HierarchicalOOCTelemetry",
    ),
    "MemmapOutputSink": ("volumential.fmm.ooc_far_field", "MemmapOutputSink"),
    "MemmapSourceProvider": (
        "volumential.fmm.ooc_far_field",
        "MemmapSourceProvider",
    ),
    "ProceduralSourceProvider": (
        "volumential.fmm.ooc_far_field",
        "ProceduralSourceProvider",
    ),
    "ReducingOutputSink": ("volumential.fmm.ooc_far_field", "ReducingOutputSink"),
    "StreamingOutputSink": (
        "volumential.fmm.ooc_far_field",
        "StreamingOutputSink",
    ),
    "StreamingSourceProvider": (
        "volumential.fmm.ooc_far_field",
        "StreamingSourceProvider",
    ),
    "decode_morton_level_i64": (
        "volumential.fmm.ooc_far_field",
        "decode_morton_level_i64",
    ),
    "encode_morton_level_i64": (
        "volumential.fmm.ooc_far_field",
        "encode_morton_level_i64",
    ),
    "measure_opencl_m2l_ring_overlap": (
        "volumential.fmm.ooc_far_field",
        "measure_opencl_m2l_ring_overlap",
    ),
    "normalize_csr_col_idx": (
        "volumential.fmm.ooc_far_field",
        "normalize_csr_col_idx",
    ),
    "normalize_csr_row_ptr_i64": (
        "volumential.fmm.ooc_far_field",
        "normalize_csr_row_ptr_i64",
    ),
    "plan_hierarchical_ooc_fmm": (
        "volumential.fmm.ooc_far_field",
        "plan_hierarchical_ooc_fmm",
    ),
    "remap_chunk_csr_to_local_i32": (
        "volumential.fmm.ooc_far_field",
        "remap_chunk_csr_to_local_i32",
    ),
    "resolve_vram_budget_bytes": (
        "volumential.fmm.ooc_far_field",
        "resolve_vram_budget_bytes",
    ),
    "select_col_idx_dtype": (
        "volumential.fmm.ooc_far_field",
        "select_col_idx_dtype",
    ),
    # tables.list1
    "FusedPointQuadList1Correction": (
        "volumential.tables.list1",
        "FusedPointQuadList1Correction",
    ),
}

__all__ = [
    "CONE_NAMES",
    "DEFAULT_PRECISION_POLICY",
    "LIST4_UPSAMPLING",
    "VALID_FMM_TRAVERSAL_MODES",
    "VALID_NATIVE_TRAVERSAL_MODES",
    "ArrayOutputSink",
    "ArraySourceProvider",
    "BasePDEConformingEngine",
    "BoxIndexArray",
    "ChunkLocalCSR",
    "DynamicRangeCheck",
    "ExpM2LConfig",
    "ExpM2LFarFieldEngine",
    "ExpM2LPDEConformingEngine",
    "ExpM2LQuadratureRule",
    "ExpansionWranglerInterface",
    "FMMArray",
    "FMMLibBatchedStagesMixin",
    "FMMLibPDEConformingEngine",
    "FMMTraversalMode",
    "FPNDExpansionWrangler",
    "FPNDFMMLibExpansionWrangler",
    "FPNDFMMLibTreeIndependentDataForWrangler",
    "FPNDSumpyExpansionWrangler",
    "FPNDSumpyTreeIndependentDataForWrangler",
    "FPNDTreeIndependentDataForWrangler",
    "FlatironFMMVolumeSolver",
    "FusedPointQuadList1Correction",
    "HaloLRUCache",
    "HierarchicalOOCFMMEngine",
    "HierarchicalOOCPlan",
    "HierarchicalOOCTelemetry",
    "List4UpsampledSources",
    "List4UpsamplingMixin",
    "M2EE2LOperators",
    "MemmapOutputSink",
    "MemmapSourceProvider",
    "NativeFMMMemoryReport",
    "NativeFMMPlan",
    "NativeSepSmallerLevelInfo",
    "NativeTranslationClassesInfo",
    "NativeTraversalAdapter",
    "NativeTraversalMode",
    "NearFieldPayloadCacheMixin",
    "PDEConformingBoxcodeEngine",
    "PDEConformingConfig",
    "PrecisionPolicy",
    "PrecisionReport",
    "PrecisionTrace",
    "ProceduralSourceProvider",
    "ReducingOutputSink",
    "StageResult",
    "StreamingOutputSink",
    "StreamingSourceProvider",
    "SumpyTimingFuture",
    "TaylorM2LConfig",
    "TaylorM2LFarFieldEngine",
    "TaylorM2LPDEConformingEngine",
    "TreeIndependentDataForWranglerInterface",
    "WranglerProtocol",
    "apply_geometry_groups",
    "build_exp_m2l_quadrature",
    "build_geometry_groups",
    "build_list4_upsampled_sources",
    "build_native_fmm_plan",
    "build_native_traversal",
    "classify_list2_offset",
    "decode_morton_level_i64",
    "default_list4_upsampling",
    "drive_native_fmm",
    "drive_native_fmm_batch",
    "drive_volume_fmm",
    "encode_morton_level_i64",
    "inverse_id_map",
    "level_to_rscale",
    "list4_geometry_apply",
    "list4_geometry_schedule",
    "list4_upsampled_q_order",
    "list4_upsampling_matrix",
    "make_bhfmm2d_scalar_adapter",
    "make_exp_m2l_solver",
    "make_finufft_smooth_backend",
    "make_flatiron_fmm_solver",
    "make_taylor_m2l_solver",
    "make_volume_fmm_wrangler",
    "measure_opencl_m2l_ring_overlap",
    "normalize_csr_col_idx",
    "normalize_csr_row_ptr_i64",
    "normalize_list4_upsampling",
    "normalize_pde_conforming_config",
    "plan_hierarchical_ooc_fmm",
    "potential_at_points",
    "remap_chunk_csr_to_local_i32",
    "resolve_precision",
    "resolve_vram_budget_bytes",
    "select_chebyshev_mode_indices",
    "select_col_idx_dtype",
    "select_exp_m2l_order",
    "select_precision",
    "stokes_near_field_tables",
    "validate_traversal_mode",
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


def __getattr__(name: str) -> Any:
    """Lazily resolve public :mod:`volumential.fmm` exports (PEP 562)."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        root_pkg = (exc.name or "").split(".")[0]
        extra = _OPTIONAL_DEPENDENCY_EXTRAS.get(root_pkg)
        if extra is not None:
            bundle_hint = "" if extra == "fmmlib" else " (or volumential[inducer])"
            raise ImportError(
                f"volumential.fmm.{name} requires optional dependency "
                f"{root_pkg!r}. Install volumential[{extra}]{bundle_hint}."
            ) from exc
        raise
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__})
