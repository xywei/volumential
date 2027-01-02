# SPDX-License-Identifier: MIT
"""Wave-13 Unified Box-Code Engine for Point, Layer, and Volume Potentials."""

from __future__ import annotations

from volumential.fmm.unified_boxcode import (
    kernels as _kernels,
    local_ball_layer as _lbl,
    proxy_list1 as _pl1,
    solver as _sol,
    windows as _win,
)


_KERNEL_EXPORTS = (
    "compile_anterpolate_c", "compile_anterpolate_tab_c", "compile_cheb_table_c",
    "compile_dense_gemm_c", "compile_direct_p2p_3d_helmholtz_poly_c",
    "compile_direct_p2p_3d_helmholtz_poly_mrhs_c",
    "compile_direct_p2p_3d_yukawa_poly_c",
    "compile_direct_p2p_3d_yukawa_poly_mrhs_c",
    "compile_direct_p2p_c", "compile_direct_p2p_mrhs_c", "compile_interpolate_c",
    "compile_interpolate_tab_c", "compile_microcore_short_c",
    "compile_microcore_short_mrhs_c", "compile_orbit_gather_c",
    "compile_orbit_scatter_c", "compile_tiled_gemm_c",
    "unified_anterpolate_1d_kernel", "unified_anterpolate_2d_kernel",
    "unified_anterpolate_3d_kernel", "unified_anterpolate_schedule",
    "unified_cheb_table_1d_kernel", "unified_dense_gemm_kernel",
    "unified_dense_gemm_schedule", "unified_direct_p2p_1d_kernel",
    "unified_direct_p2p_2d_laplace_kernel", "unified_direct_p2p_2d_poly_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_kernel", "unified_direct_p2p_3d_kernel",
    "unified_direct_p2p_3d_yukawa_poly_kernel", "unified_direct_p2p_schedule",
    "unified_interpolate_1d_kernel", "unified_interpolate_2d_kernel",
    "unified_interpolate_3d_kernel", "unified_interpolate_schedule",
    "unified_microcore_short_1d_kernel", "unified_microcore_short_2d_kernel",
    "unified_microcore_short_3d_kernel", "unified_microcore_short_schedule",
    "unified_orbit_gather_kernel", "unified_orbit_gather_schedule",
    "unified_orbit_scatter_kernel", "unified_orbit_scatter_schedule",
    "unified_tiled_gemm_c_kernel",
)

__all__: list[str] = []
for _mod, _names in (
    (_kernels, _KERNEL_EXPORTS),
    (_lbl, _lbl.__all__),
    (_pl1, _pl1.__all__),
    (_sol, _sol.__all__),
    (_win, _win.__all__),
):
    for _n in _names:
        globals()[_n] = getattr(_mod, _n)
        __all__.append(_n)
__all__.sort()
del _mod, _names, _n, _KERNEL_EXPORTS
