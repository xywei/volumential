# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-13."""

from __future__ import annotations

import contextlib
from collections.abc import Callable  # noqa: F401
from typing import TYPE_CHECKING, Any  # noqa: F401

import numpy as np  # noqa: F401
from loopty import Schedule  # noqa: F401

from volumential._runtime.native_c_backend import NativeCKernel  # noqa: F401
from volumential.fmm.unified_boxcode.kernels._common import (
    _require_pyopencl as _require_pyopencl,
)
from volumential.fmm.unified_boxcode.kernels._compile_and_launch import (
    _OPENCL_COMPILED_CACHE as _OPENCL_COMPILED_CACHE,
    _OPENCL_COMPILED_CACHE_MAX as _OPENCL_COMPILED_CACHE_MAX,
    _launch_compiled_opencl as _launch_compiled_opencl,
    compile_anterpolate_c,
    compile_anterpolate_tab_c,
    compile_cheb_table_c,
    compile_dense_gemm_c,
    compile_direct_p2p_3d_helmholtz_poly_c,
    compile_direct_p2p_3d_helmholtz_poly_mrhs_c,
    compile_direct_p2p_3d_yukawa_poly_c,
    compile_direct_p2p_3d_yukawa_poly_mrhs_c,
    compile_direct_p2p_c,
    compile_direct_p2p_mrhs_c,
    compile_interpolate_c,
    compile_interpolate_tab_c,
    compile_microcore_short_c,
    compile_microcore_short_mrhs_c,
    compile_orbit_gather_c,
    compile_orbit_scatter_c,
    compile_tiled_gemm_c,
    launch_opencl_1d,
    launch_opencl_2d,
    to_cl,
    unified_anterpolate_schedule,
    unified_dense_gemm_schedule,
    unified_direct_p2p_schedule,
    unified_interpolate_schedule,
    unified_microcore_short_schedule,
    unified_orbit_gather_schedule,
    unified_orbit_scatter_schedule,
)
from volumential.fmm.unified_boxcode.kernels._p2p_kernels import (
    unified_direct_p2p_1d_kernel,
    unified_direct_p2p_1d_simd_c_kernel,
    unified_direct_p2p_2d_laplace_kernel,
    unified_direct_p2p_2d_laplace_simd_c_kernel,
    unified_direct_p2p_2d_poly_kernel,
    unified_direct_p2p_2d_poly_mrhs_c_kernel,
    unified_direct_p2p_2d_poly_simd_c_kernel,
    unified_direct_p2p_3d_helmholtz_poly_kernel,
    unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel,
    unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel,
    unified_direct_p2p_3d_kernel,
    unified_direct_p2p_3d_mrhs_c_kernel,
    unified_direct_p2p_3d_simd_c_kernel,
    unified_direct_p2p_3d_yukawa_poly_kernel,
    unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel,
    unified_direct_p2p_3d_yukawa_poly_simd_c_kernel,
    unified_microcore_short_1d_kernel,
    unified_microcore_short_1d_simd_c_kernel,
    unified_microcore_short_2d_kernel,
    unified_microcore_short_2d_mrhs_c_kernel,
    unified_microcore_short_2d_simd_c_kernel,
    unified_microcore_short_3d_kernel,
    unified_microcore_short_3d_mrhs_c_kernel,
    unified_microcore_short_3d_simd_c_kernel,
)
from volumential.fmm.unified_boxcode.kernels._proxy_kernels import (
    unified_anterpolate_1d_kernel,
    unified_anterpolate_1d_tab_c_kernel,
    unified_anterpolate_2d_kernel,
    unified_anterpolate_2d_tab_c_kernel,
    unified_anterpolate_3d_kernel,
    unified_anterpolate_3d_tab_c_kernel,
    unified_cheb_table_1d_kernel,
    unified_dense_gemm_kernel,
    unified_interpolate_1d_kernel,
    unified_interpolate_1d_tab_c_kernel,
    unified_interpolate_2d_kernel,
    unified_interpolate_2d_tab_c_kernel,
    unified_interpolate_3d_kernel,
    unified_interpolate_3d_tab_c_kernel,
    unified_orbit_gather_kernel,
    unified_orbit_scatter_kernel,
    unified_tiled_gemm_c_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl  # noqa: F401
    import pyopencl.array as cla  # noqa: F401


__all__ = [
    "compile_anterpolate_c",
    "compile_anterpolate_tab_c",
    "compile_cheb_table_c",
    "compile_dense_gemm_c",
    "compile_direct_p2p_3d_helmholtz_poly_c",
    "compile_direct_p2p_3d_helmholtz_poly_mrhs_c",
    "compile_direct_p2p_3d_yukawa_poly_c",
    "compile_direct_p2p_3d_yukawa_poly_mrhs_c",
    "compile_direct_p2p_c",
    "compile_direct_p2p_mrhs_c",
    "compile_interpolate_c",
    "compile_interpolate_tab_c",
    "compile_microcore_short_c",
    "compile_microcore_short_mrhs_c",
    "compile_orbit_gather_c",
    "compile_orbit_scatter_c",
    "compile_tiled_gemm_c",
    "launch_opencl_1d",
    "launch_opencl_2d",
    "to_cl",
    "unified_anterpolate_1d_kernel",
    "unified_anterpolate_1d_tab_c_kernel",
    "unified_anterpolate_2d_kernel",
    "unified_anterpolate_2d_tab_c_kernel",
    "unified_anterpolate_3d_kernel",
    "unified_anterpolate_3d_tab_c_kernel",
    "unified_anterpolate_schedule",
    "unified_cheb_table_1d_kernel",
    "unified_dense_gemm_kernel",
    "unified_dense_gemm_schedule",
    "unified_direct_p2p_1d_kernel",
    "unified_direct_p2p_1d_simd_c_kernel",
    "unified_direct_p2p_2d_laplace_kernel",
    "unified_direct_p2p_2d_laplace_simd_c_kernel",
    "unified_direct_p2p_2d_poly_kernel",
    "unified_direct_p2p_2d_poly_mrhs_c_kernel",
    "unified_direct_p2p_2d_poly_simd_c_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel",
    "unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel",
    "unified_direct_p2p_3d_kernel",
    "unified_direct_p2p_3d_mrhs_c_kernel",
    "unified_direct_p2p_3d_simd_c_kernel",
    "unified_direct_p2p_3d_yukawa_poly_kernel",
    "unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel",
    "unified_direct_p2p_3d_yukawa_poly_simd_c_kernel",
    "unified_direct_p2p_schedule",
    "unified_interpolate_1d_kernel",
    "unified_interpolate_1d_tab_c_kernel",
    "unified_interpolate_2d_kernel",
    "unified_interpolate_2d_tab_c_kernel",
    "unified_interpolate_3d_kernel",
    "unified_interpolate_3d_tab_c_kernel",
    "unified_interpolate_schedule",
    "unified_microcore_short_1d_kernel",
    "unified_microcore_short_1d_simd_c_kernel",
    "unified_microcore_short_2d_kernel",
    "unified_microcore_short_2d_mrhs_c_kernel",
    "unified_microcore_short_2d_simd_c_kernel",
    "unified_microcore_short_3d_kernel",
    "unified_microcore_short_3d_mrhs_c_kernel",
    "unified_microcore_short_3d_simd_c_kernel",
    "unified_microcore_short_schedule",
    "unified_orbit_gather_kernel",
    "unified_orbit_gather_schedule",
    "unified_orbit_scatter_kernel",
    "unified_orbit_scatter_schedule",
    "unified_tiled_gemm_c_kernel",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
