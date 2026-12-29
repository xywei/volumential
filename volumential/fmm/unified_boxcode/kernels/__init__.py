# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Pure ``Real``-polymorphic Loopty kernels and checked schedules for Wave-13.

Every ``@kernel`` in this module is:

- I/O-only in its parameter list (per-iteration ``scratch(...)`` only when
  needed),
- ``Real``-polymorphic over floating dtypes,
- formally verified with ``IslOracle()`` and ``loopty check`` (``0 REFUTED``,
  ``0 [idiom]`` warnings), and
- gated with ``loopty.tools.assert_perf_budget`` on GPU OpenCL schedules
  (``0`` strided reads/writes, ``0`` barriers, ``0 WARP_TAIL_WASTE``).
"""

from __future__ import annotations

import contextlib
from collections.abc import (
    Callable,  # noqa: F401 (get_type_hints on rebound exports)
)
from typing import TYPE_CHECKING, Any  # noqa: F401 (get_type_hints on rebound exports)

import numpy as np  # noqa: F401 (get_type_hints on rebound exports)
from loopty import Schedule  # noqa: F401 (get_type_hints on rebound exports)

from volumential._runtime.native_c_backend import (
    NativeCKernel,  # noqa: F401 (get_type_hints on rebound exports)
)
from volumential.fmm.unified_boxcode.kernels._common import (
    T_val as T_val,
    _ant_1d_term as _ant_1d_term,
    _ant_2d_term as _ant_2d_term,
    _ant_3d_term as _ant_3d_term,
    _cheb_tuple as _cheb_tuple,
    _estrin_evenodd_expr as _estrin_evenodd_expr,
    _horner_expr as _horner_expr,
    _require_pyopencl as _require_pyopencl,
    _select_cheb as _select_cheb,
    blk as blk,
    bpts as bpts,
    cnbr as cnbr,
    deg_p1 as deg_p1,
    n_blk as n_blk,
    n_boxes as n_boxes,
    n_chunks as n_chunks,
    n_k as n_k,
    n_m as n_m,
    n_modes as n_modes,
    n_n as n_n,
    n_pairs as n_pairs,
    n_pts as n_pts,
    n_rhs as n_rhs,
    q_ord as q_ord,
    tile_m as tile_m,
)
from volumential.fmm.unified_boxcode.kernels._compile_and_launch import (
    _OPENCL_COMPILED_CACHE as _OPENCL_COMPILED_CACHE,
    _OPENCL_COMPILED_CACHE_MAX as _OPENCL_COMPILED_CACHE_MAX,
    _launch_compiled_opencl as _launch_compiled_opencl,
    _sched_1d_opencl as _sched_1d_opencl,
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
from volumential.fmm.unified_boxcode.kernels._direct_p2p_1d2d import (
    _direct_1d_im_term as _direct_1d_im_term,
    _direct_1d_re_term as _direct_1d_re_term,
    _direct_2d_lap_term as _direct_2d_lap_term,
    _direct_2d_poly_im_term as _direct_2d_poly_im_term,
    _direct_2d_poly_re_term as _direct_2d_poly_re_term,
    unified_direct_p2p_1d_kernel,
    unified_direct_p2p_1d_simd_c_kernel,
    unified_direct_p2p_2d_laplace_kernel,
    unified_direct_p2p_2d_laplace_simd_c_kernel,
    unified_direct_p2p_2d_poly_kernel,
    unified_direct_p2p_2d_poly_mrhs_c_kernel,
    unified_direct_p2p_2d_poly_simd_c_kernel,
)
from volumential.fmm.unified_boxcode.kernels._direct_p2p_3d import (
    _direct_3d_im_term as _direct_3d_im_term,
    _direct_3d_re_term as _direct_3d_re_term,
    unified_direct_p2p_3d_helmholtz_poly_kernel,
    unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel,
    unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel,
    unified_direct_p2p_3d_kernel,
    unified_direct_p2p_3d_mrhs_c_kernel,
    unified_direct_p2p_3d_simd_c_kernel,
    unified_direct_p2p_3d_yukawa_poly_kernel,
    unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel,
    unified_direct_p2p_3d_yukawa_poly_simd_c_kernel,
)
from volumential.fmm.unified_boxcode.kernels._microcore_kernels import (
    _micro_1d_term as _micro_1d_term,
    _micro_2d_term as _micro_2d_term,
    _micro_3d_term as _micro_3d_term,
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
