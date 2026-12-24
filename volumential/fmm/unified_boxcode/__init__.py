# SPDX-License-Identifier: MIT
"""Wave-13 Unified Box-Code Engine for Point, Layer, and Volume Potentials.

Unifies 1D, 2D, and 3D point clouds, boundary layer potentials, and volume
potentials on one Loopty engine supporting both ``backend="opencl"`` and
``backend="loopty-c"``:

- **Leaf-Scale Kernel Splitting** (:mod:`~volumential.fmm.unified_boxcode.windows`):
  compact-support radial mollifiers (``pswf0``, Kaiser--Bessel ``kb_i0`` /
  ``kb_smooth`` / ``kb_es``) and Gaussian windowed-RKE splits for Laplace,
  Yukawa, and Helmholtz.
- **Smooth Proxy-Volume List 1 & Micro-Core P2P**
  (:mod:`~volumential.fmm.unified_boxcode.proxy_list1`): :math:`B_d`-invariant
  Euclidean-ball Chebyshev modes, :math:`d+1` canonical :math:`B_d`
  parity-blocked / Orbit-SVD GEMMs, and branchless sub-bucketed
  :math:`r < r_{\\mathrm{cut}}` Horner short-range P2P (purely real even for
  Helmholtz), plus calibrated ``list1_mode="auto"`` crossover to direct
  :math:`3^d`-box P2P.
- **Far Field & Unified Driver**
  (:mod:`~volumential.fmm.unified_boxcode.solver`): couples directly to
  :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`.
"""

from __future__ import annotations

from volumential.fmm.unified_boxcode.kernels import (
    compile_anterpolate_c,
    compile_anterpolate_tab_c,
    compile_cheb_table_c,
    compile_dense_gemm_c,
    compile_direct_p2p_c,
    compile_direct_p2p_mrhs_c,
    compile_interpolate_c,
    compile_interpolate_tab_c,
    compile_microcore_short_c,
    compile_microcore_short_mrhs_c,
    compile_orbit_gather_c,
    compile_orbit_scatter_c,
    compile_tiled_gemm_c,
    unified_anterpolate_1d_kernel,
    unified_anterpolate_2d_kernel,
    unified_anterpolate_3d_kernel,
    unified_anterpolate_schedule,
    unified_cheb_table_1d_kernel,
    unified_dense_gemm_kernel,
    unified_dense_gemm_schedule,
    unified_direct_p2p_1d_kernel,
    unified_direct_p2p_2d_laplace_kernel,
    unified_direct_p2p_2d_poly_kernel,
    unified_direct_p2p_3d_kernel,
    unified_direct_p2p_schedule,
    unified_interpolate_1d_kernel,
    unified_interpolate_2d_kernel,
    unified_interpolate_3d_kernel,
    unified_interpolate_schedule,
    unified_microcore_short_1d_kernel,
    unified_microcore_short_2d_kernel,
    unified_microcore_short_3d_kernel,
    unified_microcore_short_schedule,
    unified_orbit_gather_kernel,
    unified_orbit_gather_schedule,
    unified_orbit_scatter_kernel,
    unified_orbit_scatter_schedule,
    unified_tiled_gemm_c_kernel,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    MAX_PROXY_NODAL_POINTS,
    VALID_LIST1_MODES,
    BoxPartition,
    ChunkedPointGrid,
    List1Mode,
    ProxyWindowedList1Plan,
    SubCellGrid,
    apply_direct_list1,
    apply_proxy_list1,
    build_ball_modes,
    build_box_partition,
    build_cheb_tables_c,
    build_proxy_list1_plan,
    canonical_bd_offset,
    select_list1_mode,
)
from volumential.fmm.unified_boxcode.solver import (
    BackendChoice,
    M2LModeChoice,
    UnifiedBoxCodeConfig,
    UnifiedBoxCodeResult,
    UnifiedBoxCodeSolver,
    make_unified_boxcode_solver,
)
from volumential.fmm.unified_boxcode.windows import (
    VALID_KERNEL_KINDS,
    VALID_WINDOW_KINDS,
    KernelKind,
    WindowKind,
    WindowParameterSelection,
    WindowSplitSpec,
    build_window_split,
    eval_free_space_kernel,
    select_window_parameters,
)


__all__ = [
    "MAX_PROXY_NODAL_POINTS",
    "VALID_KERNEL_KINDS",
    "VALID_LIST1_MODES",
    "VALID_WINDOW_KINDS",
    "BackendChoice",
    "BoxPartition",
    "ChunkedPointGrid",
    "KernelKind",
    "List1Mode",
    "M2LModeChoice",
    "ProxyWindowedList1Plan",
    "SubCellGrid",
    "UnifiedBoxCodeConfig",
    "UnifiedBoxCodeResult",
    "UnifiedBoxCodeSolver",
    "WindowKind",
    "WindowParameterSelection",
    "WindowSplitSpec",
    "apply_direct_list1",
    "apply_proxy_list1",
    "build_ball_modes",
    "build_box_partition",
    "build_cheb_tables_c",
    "build_proxy_list1_plan",
    "build_window_split",
    "canonical_bd_offset",
    "compile_anterpolate_c",
    "compile_anterpolate_tab_c",
    "compile_cheb_table_c",
    "compile_dense_gemm_c",
    "compile_direct_p2p_c",
    "compile_direct_p2p_mrhs_c",
    "compile_interpolate_c",
    "compile_interpolate_tab_c",
    "compile_microcore_short_c",
    "compile_microcore_short_mrhs_c",
    "compile_orbit_gather_c",
    "compile_orbit_scatter_c",
    "compile_tiled_gemm_c",
    "eval_free_space_kernel",
    "make_unified_boxcode_solver",
    "select_list1_mode",
    "select_window_parameters",
    "unified_anterpolate_1d_kernel",
    "unified_anterpolate_2d_kernel",
    "unified_anterpolate_3d_kernel",
    "unified_anterpolate_schedule",
    "unified_cheb_table_1d_kernel",
    "unified_dense_gemm_kernel",
    "unified_dense_gemm_schedule",
    "unified_direct_p2p_1d_kernel",
    "unified_direct_p2p_2d_laplace_kernel",
    "unified_direct_p2p_2d_poly_kernel",
    "unified_direct_p2p_3d_kernel",
    "unified_direct_p2p_schedule",
    "unified_interpolate_1d_kernel",
    "unified_interpolate_2d_kernel",
    "unified_interpolate_3d_kernel",
    "unified_interpolate_schedule",
    "unified_microcore_short_1d_kernel",
    "unified_microcore_short_2d_kernel",
    "unified_microcore_short_3d_kernel",
    "unified_microcore_short_schedule",
    "unified_orbit_gather_kernel",
    "unified_orbit_gather_schedule",
    "unified_orbit_scatter_kernel",
    "unified_orbit_scatter_schedule",
    "unified_tiled_gemm_c_kernel",
]
