# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-13."""

from __future__ import annotations

import contextlib

from volumential.fmm.unified_boxcode.kernels import (
    _compile_and_launch as _cl,
    _kernels as _k,
)
from volumential.fmm.unified_boxcode.kernels._compile_and_launch import (
    _OPENCL_COMPILED_CACHE as _OPENCL_COMPILED_CACHE,
    _OPENCL_COMPILED_CACHE_MAX as _OPENCL_COMPILED_CACHE_MAX,
    _launch_compiled_opencl as _launch_compiled_opencl,
    _pad3_stack as _pad3_stack,
)
from volumential.fmm.unified_boxcode.kernels._kernels import (
    _require_pyopencl as _require_pyopencl,
)


__all__ = [
    "compile_anterpolate_c", "compile_anterpolate_tab_c", "compile_cheb_table_c",
    "compile_dense_gemm_c", "compile_direct_p2p_3d_helmholtz_poly_c",
    "compile_direct_p2p_3d_helmholtz_poly_mrhs_c",
    "compile_direct_p2p_3d_yukawa_poly_c",
    "compile_direct_p2p_3d_yukawa_poly_mrhs_c", "compile_direct_p2p_c",
    "compile_direct_p2p_mrhs_c", "compile_interpolate_c",
    "compile_interpolate_tab_c", "compile_microcore_short_c",
    "compile_microcore_short_mrhs_c", "compile_orbit_gather_c",
    "compile_orbit_scatter_c", "compile_tiled_gemm_c", "launch_opencl_1d",
    "launch_opencl_2d", "to_cl", "unified_anterpolate_1d_kernel",
    "unified_anterpolate_1d_tab_c_kernel", "unified_anterpolate_2d_kernel",
    "unified_anterpolate_2d_tab_c_kernel", "unified_anterpolate_3d_kernel",
    "unified_anterpolate_3d_tab_c_kernel", "unified_anterpolate_schedule",
    "unified_cheb_table_1d_kernel", "unified_dense_gemm_kernel",
    "unified_dense_gemm_schedule", "unified_direct_p2p_1d_kernel",
    "unified_direct_p2p_1d_simd_c_kernel", "unified_direct_p2p_2d_laplace_kernel",
    "unified_direct_p2p_2d_laplace_simd_c_kernel",
    "unified_direct_p2p_2d_poly_kernel", "unified_direct_p2p_2d_poly_mrhs_c_kernel",
    "unified_direct_p2p_2d_poly_simd_c_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel",
    "unified_direct_p2p_3d_kernel", "unified_direct_p2p_3d_mrhs_c_kernel",
    "unified_direct_p2p_3d_simd_c_kernel",
    "unified_direct_p2p_3d_yukawa_poly_kernel",
    "unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel",
    "unified_direct_p2p_3d_yukawa_poly_simd_c_kernel", "unified_direct_p2p_schedule",
    "unified_interpolate_1d_kernel", "unified_interpolate_1d_tab_c_kernel",
    "unified_interpolate_2d_kernel", "unified_interpolate_2d_tab_c_kernel",
    "unified_interpolate_3d_kernel", "unified_interpolate_3d_tab_c_kernel",
    "unified_interpolate_schedule", "unified_microcore_short_1d_kernel",
    "unified_microcore_short_1d_simd_c_kernel", "unified_microcore_short_2d_kernel",
    "unified_microcore_short_2d_mrhs_c_kernel",
    "unified_microcore_short_2d_simd_c_kernel", "unified_microcore_short_3d_kernel",
    "unified_microcore_short_3d_mrhs_c_kernel",
    "unified_microcore_short_3d_simd_c_kernel", "unified_microcore_short_schedule",
    "unified_orbit_gather_kernel", "unified_orbit_gather_schedule",
    "unified_orbit_scatter_kernel", "unified_orbit_scatter_schedule",
    "unified_tiled_gemm_c_kernel",
]

for _n in __all__:
    _o = getattr(_k, _n) if hasattr(_k, _n) else getattr(_cl, _n)
    globals()[_n] = _o
    if getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
