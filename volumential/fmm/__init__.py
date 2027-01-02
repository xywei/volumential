# SPDX-License-Identifier: MIT
"""Layer-4A volume FMM, surface BIE, cut-cell, and RCIP solver engines.

Start with :func:`~volumential.fmm.engine_selection.select_far_field_engine`
for deterministic far-field routing across :mod:`volumential.fmm.exp_m2l`,
:mod:`volumential.fmm.taylor_m2l`, :mod:`volumential.fmm.pde_conforming`,
:mod:`volumential.fmm.unified_boxcode`,
:mod:`volumential.fmm.wideband_helmholtz_2d`,
:mod:`volumential.fmm.wideband_helmholtz_3d`,
:mod:`volumential.fmm.native_driver`, :mod:`volumential.fmm.driver`,
:mod:`volumential.fmm.list4`, :mod:`volumential.fmm.ooc_far_field`,
:mod:`volumential.fmm.point_potential`, :mod:`volumential.fmm.bbq_fast_eval`,
:mod:`volumential.fmm.universal_target_specific`,
:mod:`volumential.fmm.octree_bie_multigrid`,
:mod:`volumential.fmm.cutcell_high_order_bvp`,
:mod:`volumential.fmm.cutcell_local_fit`,
:mod:`volumential.fmm.recursive_3d_rcip`,
:mod:`volumential.fmm.vertex_rcip_hardening`,
:mod:`volumential.fmm.corner_power_band`, :mod:`volumential.fmm.sumpy`,
:mod:`volumential.fmm.fmmlib`, and :mod:`volumential.fmm.flatiron`.
"""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("volumential._runtime.device", (
        "SumpyTimingFuture", "inverse_id_map", "level_to_rscale",
    )),
    ("volumential._runtime.precision", (
        "DEFAULT_PRECISION_POLICY", "DynamicRangeCheck", "PrecisionPolicy",
        "PrecisionReport", "PrecisionTrace", "resolve_precision", "select_precision",
    )),
    ("volumential.fmm._base", ("NearFieldPayloadCacheMixin",)),
    ("volumential.fmm.driver", (
        "BoxIndexArray", "ExpansionWranglerInterface", "FMMArray", "StageResult",
        "TreeIndependentDataForWranglerInterface", "WranglerProtocol",
        "drive_volume_fmm", "make_volume_fmm_wrangler",
    )),
    ("volumential.fmm.point_potential", ("potential_at_points",)),
    ("volumential.fmm.native_driver", (
        "FMMTraversalMode", "NativeFMMMemoryReport", "NativeFMMPlan",
        "NativeSepSmallerLevelInfo", "NativeTranslationClassesInfo",
        "NativeTraversalAdapter", "NativeTraversalMode", "VALID_FMM_TRAVERSAL_MODES",
        "VALID_NATIVE_TRAVERSAL_MODES", "build_native_fmm_plan",
        "build_native_traversal", "drive_native_fmm", "drive_native_fmm_batch",
        "validate_traversal_mode",
    )),
    ("volumential.fmm.exp_m2l", (
        "CONE_NAMES", "ExpM2LConfig", "ExpM2LFarFieldEngine",
        "ExpM2LPDEConformingEngine", "ExpM2LQuadratureRule", "M2EE2LOperators",
        "build_exp_m2l_quadrature", "classify_list2_offset",
        "make_exp_m2l_solver", "select_exp_m2l_order",
    )),
    ("volumential.fmm.flatiron", (
        "FlatironFMMVolumeSolver", "make_bhfmm2d_scalar_adapter",
        "make_finufft_smooth_backend", "make_flatiron_fmm_solver",
        "stokes_near_field_tables",
    )),
    ("volumential.fmm.fmmlib", (
        "FMMLibBatchedStagesMixin", "FPNDFMMLibExpansionWrangler",
        "FPNDFMMLibTreeIndependentDataForWrangler",
    )),
    ("volumential.fmm.list4", (
        "LIST4_UPSAMPLING", "List4UpsampledSources", "List4UpsamplingMixin",
        "apply_geometry_groups", "build_geometry_groups",
        "build_list4_upsampled_sources", "clear_list4_canonical_cache",
        "default_list4_upsampling", "list4_geometry_apply",
        "list4_geometry_schedule", "list4_upsampled_q_order",
        "list4_upsampling_matrix", "normalize_list4_upsampling",
    )),
    ("volumential.fmm.pde_conforming.engine", (
        "BasePDEConformingEngine", "FMMLibPDEConformingEngine",
        "PDEConformingBoxcodeEngine",
    )),
    ("volumential.fmm.pde_conforming.config", (
        "PDEConformingConfig", "normalize_pde_conforming_config",
    )),
    ("volumential.fmm.pde_conforming.basis", ("select_chebyshev_mode_indices",)),
    ("volumential.fmm.sumpy", (
        "FPNDExpansionWrangler", "FPNDSumpyExpansionWrangler",
        "FPNDSumpyTreeIndependentDataForWrangler",
        "FPNDTreeIndependentDataForWrangler",
    )),
    ("volumential.fmm.taylor_m2l", (
        "TaylorM2LConfig", "TaylorM2LFarFieldEngine",
        "TaylorM2LPDEConformingEngine", "make_taylor_m2l_solver",
    )),
    ("volumential.fmm.ooc_far_field", (
        "ArrayOutputSink", "ArraySourceProvider", "ChunkLocalCSR", "HaloLRUCache",
        "HierarchicalOOCFMMEngine", "HierarchicalOOCPlan",
        "HierarchicalOOCTelemetry", "MemmapOutputSink", "MemmapSourceProvider",
        "ProceduralSourceProvider", "ReducingOutputSink", "StreamingOutputSink",
        "StreamingSourceProvider", "decode_morton_level_i64",
        "encode_morton_level_i64", "measure_opencl_m2l_ring_overlap",
        "normalize_csr_col_idx", "normalize_csr_row_ptr_i64",
        "plan_hierarchical_ooc_fmm", "remap_chunk_csr_to_local_i32",
        "resolve_vram_budget_bytes", "select_col_idx_dtype",
    )),
    ("volumential.tables.list1", ("FusedPointQuadList1Correction",)),
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    name: (mod, name) for mod, names in _LAZY_GROUPS for name in names
}
__all__: list[str] = [
    k for k in sorted(_LAZY_EXPORTS) if k != "clear_list4_canonical_cache"
]

_OPTIONAL_DEPENDENCY_EXTRAS: dict[str, str] = {
    "pyopencl": "gpu", "loopy": "gpu", "boxtree": "gpu", "meshmode": "bie",
    "arraycontext": "bie", "pytential": "bie", "sumpy": "bie", "pymbolic": "bie",
    "pytools": "bie", "gmsh_interop": "bie", "pyfmmlib": "fmmlib",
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
            hint = "" if extra == "fmmlib" else " (or volumential[inducer])"
            raise ImportError(
                f"volumential.fmm.{name} requires optional dependency "
                f"{root_pkg!r}. Install volumential[{extra}]{hint}."
            ) from exc
        raise
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return module attributes including lazily exported symbols."""
    return sorted({*globals(), *__all__})
