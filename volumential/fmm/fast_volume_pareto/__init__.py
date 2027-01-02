# SPDX-License-Identifier: MIT
"""Pareto-optimal Loopty Native-C 2D/3D volume potential engines."""

from __future__ import annotations

import contextlib

import numpy as np  # noqa: F401 -- needed for rebound dataclass annotations

from volumential.fmm.fast_volume_pareto.box_dmk import (
    FastNativeBoxDMK,
    _build_dmk_1d_transfer_mats as _build_dmk_1d_transfer_mats,
    _build_dmk_sym_pw_mats as _build_dmk_sym_pw_mats,
    _eval_pareto_diff_fourier_3d as _eval_pareto_diff_fourier_3d,
    _eval_pareto_root_fourier_3d as _eval_pareto_root_fourier_3d,
    _pareto_select_dmk_plan as _pareto_select_dmk_plan,
    _ParetoDMKLevelSpec as _ParetoDMKLevelSpec,
    _ParetoDMKPlanSpec as _ParetoDMKPlanSpec,
    _select_dmk_proxy_order as _select_dmk_proxy_order,
)
from volumential.fmm.fast_volume_pareto.list1_engine import (
    FastSOGList1Engine,
    _build_1d_gauss_mats_fast as _build_1d_gauss_mats_fast,
    _build_cached_packed_sog_group as _build_cached_packed_sog_group,
    _build_cached_sog_expansion as _build_cached_sog_expansion,
    _build_dmk_local_sog_expansion as _build_dmk_local_sog_expansion,
)
from volumential.fmm.fast_volume_pareto.octree import (
    CrossLevelPairGroup,
    CSRPairGroup,
    VolumeOctree3D,
)
from volumential.fmm.fast_volume_pareto.sog_fmm import (
    FastSOGVolumeFMM,
    _build_sparse_hierarchy_plan_safe as _build_sparse_hierarchy_plan_safe,
    _build_sparse_level_m2l_plan_safe as _build_sparse_level_m2l_plan_safe,
    _cached_unit_laplace_p2m_l2p as _cached_unit_laplace_p2m_l2p,
)
from volumential.fmm.fast_volume_pareto.topology import (
    _SPLIT_TOPO_CACHE as _SPLIT_TOPO_CACHE,
    SparseSweepTopology,
    _get_split_topo as _get_split_topo,
    _split_nbr_table as _split_nbr_table,
    _SplitNbrAxis as _SplitNbrAxis,
    build_sparse_sweep_topology,
    build_uniform_sweep_topology,
)
from volumential.fmm.fast_volume_pareto.types import (
    _INV_4PI as _INV_4PI,
    _MAX_C_Q as _MAX_C_Q,
    _MAX_C_SH_P as _MAX_C_SH_P,
    _SHIFT_Q4_TO_IDX as _SHIFT_Q4_TO_IDX,
    CROSS_LEVEL_SHIFTS_ALL,
    CROSS_LEVEL_SHIFTS_POS,
    FastSOGList1Timing,
    ParetoBackend,
    ParetoKernelKind,
    ParetoSolverKind,
    ParetoVolumeConfig,
    ParetoVolumeTiming,
    _as_ro_f64 as _as_ro_f64,
    _as_ro_i32 as _as_ro_i32,
    _build_sh_2d_tables as _build_sh_2d_tables,
    _read_vmhwm_mb as _read_vmhwm_mb,
    eval_gaussian_laplace_potential_3d,
    pareto_native_c_available,
    select_pareto_volume_config,
)
from volumential.fmm.list1_sog_table import (
    SOGFlopReport as SOGFlopReport,
    SOGKernelExpansion as SOGKernelExpansion,
    SOGMemoryReport as SOGMemoryReport,
)


__all__ = [
    "CROSS_LEVEL_SHIFTS_ALL", "CROSS_LEVEL_SHIFTS_POS", "CSRPairGroup",
    "CrossLevelPairGroup", "FastNativeBoxDMK", "FastSOGList1Engine",
    "FastSOGList1Timing", "FastSOGVolumeFMM", "ParetoBackend",
    "ParetoKernelKind", "ParetoSolverKind", "ParetoVolumeConfig",
    "ParetoVolumeTiming", "SparseSweepTopology", "VolumeOctree3D",
    "build_sparse_sweep_topology", "build_uniform_sweep_topology",
    "eval_gaussian_laplace_potential_3d", "pareto_native_c_available",
    "select_pareto_volume_config",
]

for _nm in __all__:
    _o = globals().get(_nm)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _nm, _o
