# SPDX-License-Identifier: MIT
"""Pareto-optimal compiled C99+OpenMP+AVX2+FMA 3D volume potential engines.

Provides high-throughput, low-memory (``< 500 MB`` peak RSS even at
``tol = 1e-10`` on adaptive multi-scale octrees) 3D Laplace and Yukawa volume
potential evaluators across high polynomial orders ``q = 4..16``:

1. :class:`FastSOGList1Engine` — High-throughput batched C99 + OpenMP +
   AVX2/FMA separable Sum-of-Gaussians (SOG) List-1 engine built on
   :mod:`volumential.fmm.list1_sog_table`. Uses compiled C99 1D box-integral
   quadrature (``< 30 ms`` setup, KB storage), L1-blocked ``4x12`` register-
   blocked AVX2+FMA GEMM micro-kernels (with portable C99 and pure-NumPy
   fallbacks), even/odd parity folding, low-rank off-box SVD factors, dual
   mode-parallel / L2-tiled box-parallel 3-stage separable sweeps on both
   uniform grids and sparse adaptive octree levels, and zero-OOM 1D separable
   cross-level SOG evaluation for touching and leaf-to-leaf adaptive pairs.
2. :class:`VolumeOctree3D` — Lightweight pure-host uniform and 2:1-graded
   adaptive 3D octree with exact List-1 (same-level sparse 3-stage topology
   and cross-level ``Delta ell = +/-1``), List-2, and MAC-safe adaptive
   List-3/List-4 interaction builders.
3. :class:`FastSOGVolumeFMM` — Uniform and adaptive 3D Laplace/Yukawa box
   code pairing :class:`FastSOGList1Engine` (same-level and cross-level
   List-1) with zero-JIT compiled C99+OpenMP 6-cone exponential List-2 M2L
   and zero-storage adaptive List-3/List-4 (1D separable cross-level SOG +
   compiled C99+OpenMP MAC-safe M2P/P2L).
4. :class:`FastNativeBoxDMK` — Compiled C99 + OpenMP + AVX2/FMA 3D
   Dual-Space Multilevel Kernel-Splitting (Box-DMK) on uniform and 2:1-graded
   adaptive Gauss--Legendre trees with cached ``< 50 ms`` setup, streaming
   leaf-proxy memory management (zero leaf proxy array allocation), real
   even/odd parity-folded half-spectrum 3D plane-wave transforms, 3-stage
   separable colleague plane-wave shifts, and :class:`FastSOGList1Engine`
   local evaluation (zero List-3/List-4).
5. :func:`select_pareto_volume_config` — Automatic Pareto-frontier
   ``(solver, quad_order, max_leaf_level)`` selector for target accuracy
   tolerances ``tol = 1e-3..1e-10`` on smooth uniform and multi-scale
   adaptive 3D volume problems.
"""

from __future__ import annotations

import contextlib
from collections.abc import (
    Callable,  # noqa: F401 (get_type_hints on rebound exports)
)
from typing import Any, Literal  # noqa: F401 (get_type_hints on rebound exports)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)

from volumential.fmm.fast_volume_pareto._dmk_tables import (
    _DMK_CHEB_COS_MAT_T as _DMK_CHEB_COS_MAT_T,
    _DMK_CHEB_DEG as _DMK_CHEB_DEG,
    _DMK_CHEB_THETA as _DMK_CHEB_THETA,
    _DMK_CHEB_X as _DMK_CHEB_X,
    _DMK_GL32_W as _DMK_GL32_W,
    _DMK_GL32_X as _DMK_GL32_X,
    _INV_2PI_32 as _INV_2PI_32,
    _INV_8PI as _INV_8PI,
    _INV_PI as _INV_PI,
    _SQRT2 as _SQRT2,
    _build_dmk_1d_transfer_mats as _build_dmk_1d_transfer_mats,
    _build_dmk_sym_pw_mats as _build_dmk_sym_pw_mats,
    _cached_pareto_root_cheb_table as _cached_pareto_root_cheb_table,
    _cached_pareto_root_radial_direct as _cached_pareto_root_radial_direct,
    _cached_pareto_root_radial_quad as _cached_pareto_root_radial_quad,
    _cached_unit_laplace_p2m_l2p as _cached_unit_laplace_p2m_l2p,
    _eval_pareto_diff_fourier_3d as _eval_pareto_diff_fourier_3d,
    _eval_pareto_root_fourier_3d as _eval_pareto_root_fourier_3d,
    _pareto_chunked_sinc_transform as _pareto_chunked_sinc_transform,
    _pareto_composite_gl_nodes as _pareto_composite_gl_nodes,
    _pareto_eval_cheb_table as _pareto_eval_cheb_table,
    _pareto_laplace_diff_symbol as _pareto_laplace_diff_symbol,
    _pareto_laplace_smooth_radial_3d as _pareto_laplace_smooth_radial_3d,
    _pareto_make_trapezoidal_grid as _pareto_make_trapezoidal_grid,
    _pareto_root_k_bucket as _pareto_root_k_bucket,
    _pareto_root_window_params as _pareto_root_window_params,
    _pareto_select_dmk_plan as _pareto_select_dmk_plan,
    _pareto_smooth_even_window as _pareto_smooth_even_window,
    _pareto_yukawa_smooth_radial_3d as _pareto_yukawa_smooth_radial_3d,
    _ParetoDMKLevelSpec as _ParetoDMKLevelSpec,
    _ParetoDMKPlanSpec as _ParetoDMKPlanSpec,
    _select_dmk_proxy_order as _select_dmk_proxy_order,
)
from volumential.fmm.fast_volume_pareto._sog_fmm_stages import (
    _build_sparse_hierarchy_plan_safe as _build_sparse_hierarchy_plan_safe,
    _build_sparse_level_m2l_plan_safe as _build_sparse_level_m2l_plan_safe,
)
from volumential.fmm.fast_volume_pareto._sog_tables import (
    _build_1d_gauss_mats_fast as _build_1d_gauss_mats_fast,
    _build_cached_packed_sog_group as _build_cached_packed_sog_group,
    _build_cached_sog_expansion as _build_cached_sog_expansion,
    _build_dmk_local_sog_expansion as _build_dmk_local_sog_expansion,
)
from volumential.fmm.fast_volume_pareto.box_dmk import FastNativeBoxDMK
from volumential.fmm.fast_volume_pareto.config import (
    eval_gaussian_laplace_potential_3d,
    select_pareto_volume_config,
)
from volumential.fmm.fast_volume_pareto.list1_engine import FastSOGList1Engine
from volumential.fmm.fast_volume_pareto.octree import (
    CrossLevelPairGroup,
    CSRPairGroup,
    VolumeOctree3D,
)
from volumential.fmm.fast_volume_pareto.sog_fmm import FastSOGVolumeFMM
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
    pareto_native_c_available,
)
from volumential.fmm.list1_sog_table import (
    SOGFlopReport as SOGFlopReport,
    SOGKernelExpansion as SOGKernelExpansion,
    SOGMemoryReport as SOGMemoryReport,
)


__all__ = [
    "CROSS_LEVEL_SHIFTS_ALL",
    "CROSS_LEVEL_SHIFTS_POS",
    "CSRPairGroup",
    "CrossLevelPairGroup",
    "FastNativeBoxDMK",
    "FastSOGList1Engine",
    "FastSOGList1Timing",
    "FastSOGVolumeFMM",
    "ParetoBackend",
    "ParetoKernelKind",
    "ParetoSolverKind",
    "ParetoVolumeConfig",
    "ParetoVolumeTiming",
    "SparseSweepTopology",
    "VolumeOctree3D",
    "build_sparse_sweep_topology",
    "build_uniform_sweep_topology",
    "eval_gaussian_laplace_potential_3d",
    "pareto_native_c_available",
    "select_pareto_volume_config",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
