# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Checked OpenCL schedules, cached Native-C compilers, and OpenCL launchers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any
from weakref import ref as weak_ref

import numpy as np
from loopty import Rows, Schedule

from volumential._runtime.device import collect_events, inner_opencl_context
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential._runtime.schedule import (
    parallel_1d,
    parallel_2d,
    select_2d_schedule,
    specialize_schedule,
)
from volumential.fmm.unified_boxcode.kernels._common import _require_pyopencl
from volumential.fmm.unified_boxcode.kernels._direct_p2p_1d2d import (
    unified_direct_p2p_1d_kernel,
    unified_direct_p2p_1d_simd_c_kernel,
    unified_direct_p2p_2d_laplace_kernel,
    unified_direct_p2p_2d_laplace_simd_c_kernel,
    unified_direct_p2p_2d_poly_kernel,
    unified_direct_p2p_2d_poly_mrhs_c_kernel,
    unified_direct_p2p_2d_poly_simd_c_kernel,
)
from volumential.fmm.unified_boxcode.kernels._direct_p2p_3d import (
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
    import pyopencl as cl
    import pyopencl.array


def _sched_1d_opencl(
    knl: Any,
    outer_loop_name: str,
    transform: str,
    wg_size: int = 32,
) -> Schedule:
    """Build a checked 1D OpenCL schedule for CPU or GPU."""
    return parallel_1d(knl, getattr(knl, outer_loop_name), transform, wg_size)


def unified_orbit_gather_schedule(
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_orbit_gather_kernel``."""
    k = unified_orbit_gather_kernel
    return parallel_2d(k, k.p, k.m, transform, wg_size, outer_wg)


def unified_orbit_scatter_schedule(
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_orbit_scatter_kernel``."""
    k = unified_orbit_scatter_kernel
    return parallel_2d(k, k.p, k.m, transform, wg_size, outer_wg)


def unified_dense_gemm_schedule(
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_dense_gemm_kernel``."""
    k = unified_dense_gemm_kernel
    return parallel_2d(k, k.m, k.n, transform, wg_size, outer_wg)


def unified_anterpolate_schedule(
    dim: int,
    q_ord: int,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked OpenCL schedule for 1D/2D/3D Chebyshev modal anterpolation."""
    base = {
        1: unified_anterpolate_1d_kernel,
        2: unified_anterpolate_2d_kernel,
        3: unified_anterpolate_3d_kernel,
    }[dim]
    knl = base.specialize(q_ord=int(q_ord))
    return parallel_2d(knl, knl.b, knl.m, transform, wg_size, outer_wg)


def unified_interpolate_schedule(
    dim: int,
    q_ord: int,
    transform: str = "cpu",
    wg_size: int = 32,
) -> Schedule:
    """Checked OpenCL schedule for 1D/2D/3D Chebyshev modal interpolation."""
    base = {
        1: unified_interpolate_1d_kernel,
        2: unified_interpolate_2d_kernel,
        3: unified_interpolate_3d_kernel,
    }[dim]
    knl = base.specialize(q_ord=int(q_ord))
    return _sched_1d_opencl(knl, "b", transform, wg_size=wg_size)


def unified_microcore_short_schedule(
    dim: int,
    deg_p1: int,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for chunked short-range micro-core P2P."""
    base = {
        1: unified_microcore_short_1d_kernel,
        2: unified_microcore_short_2d_kernel,
        3: unified_microcore_short_3d_kernel,
    }[dim]
    knl = base.specialize(deg_p1=int(deg_p1))
    return parallel_2d(knl, knl.tc, knl.lt, transform, wg_size, outer_wg)


def unified_direct_p2p_schedule(
    dim: int,
    kernel_id: int = 0,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
    *,
    deg_p1: int = 17,
    n_sq: int = 0,
    use_range_reduce: int = 0,
    use_poly: bool = False,
) -> Schedule:
    """Checked 2D OpenCL schedule for chunked direct 1D/2D/3D List-1 P2P."""
    if dim == 1:
        knl = unified_direct_p2p_1d_kernel.specialize(kernel_id=int(kernel_id))
    elif dim == 2:
        if kernel_id == 0:
            knl = unified_direct_p2p_2d_laplace_kernel
        else:
            knl = unified_direct_p2p_2d_poly_kernel.specialize(
                deg_p1=int(deg_p1), is_helmholtz=1 if kernel_id == 2 else 0
            )
    elif dim == 3:
        if use_poly and kernel_id == 1:
            knl = unified_direct_p2p_3d_yukawa_poly_kernel.specialize(
                deg_p1=int(deg_p1), n_sq=int(n_sq)
            )
        elif use_poly and kernel_id == 2:
            knl = unified_direct_p2p_3d_helmholtz_poly_kernel.specialize(
                deg_p1=int(deg_p1), use_range_reduce=int(use_range_reduce)
            )
        else:
            knl = unified_direct_p2p_3d_kernel.specialize(kernel_id=int(kernel_id))
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return parallel_2d(knl, knl.tc, knl.lt, transform, wg_size, outer_wg)


# ---------------------------------------------------------------------------
# 6. Cached Native-C AVX-512 OpenMP Schedules (backend="loopty-c")
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def compile_cheb_table_c(q_ord: int, dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C 1D Chebyshev basis table evaluator."""
    k = unified_cheb_table_1d_kernel.specialize(
        T_val=np.dtype(dtype_str), q_ord=int(q_ord)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.i).with_host_isa())


@lru_cache(maxsize=16)
def compile_anterpolate_tab_c(dim: int, dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached fast tabulated Native-C modal anterpolation kernel."""
    base = {
        1: unified_anterpolate_1d_tab_c_kernel,
        2: unified_anterpolate_2d_tab_c_kernel,
        3: unified_anterpolate_3d_tab_c_kernel,
    }[dim]
    k = base.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.b).with_host_isa())


@lru_cache(maxsize=16)
def compile_interpolate_tab_c(dim: int, dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached fast tabulated Native-C modal interpolation kernel."""
    base = {
        1: unified_interpolate_1d_tab_c_kernel,
        2: unified_interpolate_2d_tab_c_kernel,
        3: unified_interpolate_3d_tab_c_kernel,
    }[dim]
    k = base.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.b).with_host_isa())


@lru_cache(maxsize=64)
def compile_anterpolate_c(
    dim: int, q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C Chebyshev anterpolation kernel for *dim*, *q_ord*."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_anterpolate_1d_kernel,
        2: unified_anterpolate_2d_kernel,
        3: unified_anterpolate_3d_kernel,
    }[dim]
    k = base.specialize(T_val=dt, q_ord=int(q_ord))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.b).with_host_isa())


@lru_cache(maxsize=64)
def compile_interpolate_c(
    dim: int, q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C Chebyshev interpolation kernel for *dim*, *q_ord*."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_interpolate_1d_kernel,
        2: unified_interpolate_2d_kernel,
        3: unified_interpolate_3d_kernel,
    }[dim]
    k = base.specialize(T_val=dt, q_ord=int(q_ord))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.b).with_host_isa())


@lru_cache(maxsize=16)
def compile_orbit_gather_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C :math:`B_d` orbit gather kernel."""
    k = unified_orbit_gather_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=16)
def compile_orbit_scatter_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C :math:`B_d` orbit scatter kernel."""
    k = unified_orbit_scatter_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.p).with_host_isa())


@lru_cache(maxsize=16)
def compile_dense_gemm_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C fallback dense GEMM kernel."""
    k = unified_dense_gemm_kernel.specialize(T_val=np.dtype(dtype_str))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.m).with_host_isa())


@lru_cache(maxsize=16)
def compile_tiled_gemm_c(
    dtype_str: str = "float64", tile_m: int = 6, tile_n: int = 16
) -> NativeCKernel:
    """Compile cached Native-C register-tiled AVX-512 GEMM kernel."""
    k = unified_tiled_gemm_c_kernel.specialize(
        T_val=np.dtype(dtype_str), tile_m=int(tile_m), tile_n=int(tile_n)
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.g).unroll(k.mi).simd(k.ni).with_host_isa()
    )


@lru_cache(maxsize=64)
def compile_microcore_short_c(
    dim: int, deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 SIMD short-range Horner P2P kernel."""
    dt = np.dtype(dtype_str)
    base = {
        1: unified_microcore_short_1d_simd_c_kernel,
        2: unified_microcore_short_2d_simd_c_kernel,
        3: unified_microcore_short_3d_simd_c_kernel,
    }[dim]
    k = base.specialize(T_val=dt, blk=int(blk), deg_p1=int(deg_p1))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_microcore_short_mrhs_c(
    dim: int, deg_p1: int, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached multi-RHS zero-gather AVX-512 SIMD short-range P2P kernel."""
    dt = np.dtype(dtype_str)
    base = {
        2: unified_microcore_short_2d_mrhs_c_kernel,
        3: unified_microcore_short_3d_mrhs_c_kernel,
    }[dim]
    k = base.specialize(T_val=dt, blk=int(blk), deg_p1=int(deg_p1))
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_direct_p2p_c(
    dim: int,
    kernel_id: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
    deg_p1: int = 17,
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 SIMD direct List-1 P2P kernel."""
    dt = np.dtype(dtype_str)
    if dim == 1:
        k = unified_direct_p2p_1d_simd_c_kernel.specialize(
            T_val=dt, blk=int(blk), kernel_id=int(kernel_id)
        )
    elif dim == 2:
        if kernel_id == 0:
            k = unified_direct_p2p_2d_laplace_simd_c_kernel.specialize(
                T_val=dt, blk=int(blk)
            )
        else:
            k = unified_direct_p2p_2d_poly_simd_c_kernel.specialize(
                T_val=dt,
                blk=int(blk),
                deg_p1=int(deg_p1),
                is_helmholtz=1 if kernel_id == 2 else 0,
            )
    elif dim == 3:
        k = unified_direct_p2p_3d_simd_c_kernel.specialize(
            T_val=dt, blk=int(blk), kernel_id=int(kernel_id)
        )
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_direct_p2p_mrhs_c(
    dim: int,
    kernel_id: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
    deg_p1: int = 17,
) -> NativeCKernel:
    """Compile cached multi-RHS zero-gather AVX-512 SIMD direct List-1 P2P."""
    dt = np.dtype(dtype_str)
    if dim == 2:
        k = unified_direct_p2p_2d_poly_mrhs_c_kernel.specialize(
            T_val=dt,
            blk=int(blk),
            deg_p1=int(deg_p1),
            is_helmholtz=1 if kernel_id == 2 else 0,
        )
    elif dim == 3:
        k = unified_direct_p2p_3d_mrhs_c_kernel.specialize(
            T_val=dt, blk=int(blk), kernel_id=int(kernel_id)
        )
    else:
        raise ValueError(f"Unsupported dim={dim!r}")
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_yukawa_poly_c(
    deg_p1: int,
    n_sq: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 3D Yukawa Chebyshev/Estrin direct P2P."""
    k = unified_direct_p2p_3d_yukawa_poly_simd_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        n_sq=int(n_sq),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_yukawa_poly_mrhs_c(
    deg_p1: int,
    n_sq: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached multi-RHS AVX-512 3D Yukawa Chebyshev/Estrin direct P2P."""
    k = unified_direct_p2p_3d_yukawa_poly_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        n_sq=int(n_sq),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_helmholtz_poly_c(
    deg_p1: int,
    use_range_reduce: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached zero-gather AVX-512 3D Helmholtz Chebyshev direct P2P."""
    k = unified_direct_p2p_3d_helmholtz_poly_simd_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        use_range_reduce=int(use_range_reduce),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_helmholtz_poly_mrhs_c(
    deg_p1: int,
    use_range_reduce: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached multi-RHS AVX-512 3D Helmholtz Chebyshev/Estrin direct P2P."""
    k = unified_direct_p2p_3d_helmholtz_poly_mrhs_c_kernel.specialize(
        T_val=np.dtype(dtype_str),
        blk=int(blk),
        deg_p1=int(deg_p1),
        use_range_reduce=int(use_range_reduce),
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.tc).with_host_isa())


# ---------------------------------------------------------------------------
# 7. OpenCL Launch Helpers (backend="opencl")
# ---------------------------------------------------------------------------


_OPENCL_COMPILED_CACHE_MAX = 64
_OPENCL_COMPILED_CACHE: OrderedDict[tuple[int, str], tuple[Any, Any]] = OrderedDict()


def _launch_compiled_opencl(
    sched: Schedule,
    queue: cl.CommandQueue,
    args: dict[str, Any],
) -> cl.Event:
    """Compile (in a bounded LRU cache keyed by context + schedule) and launch."""
    _, cla = _require_pyopencl()
    dev_arrays: list[Any] = []
    for val in args.values():
        if isinstance(val, cla.Array):
            dev_arrays.append(val)
        elif isinstance(val, Rows):
            if isinstance(val.values, cla.Array):
                dev_arrays.append(val.values)
            if isinstance(val.offsets, cla.Array):
                dev_arrays.append(val.offsets)
    ctx = queue.context
    cache_key = (id(ctx), repr(sched))
    entry = _OPENCL_COMPILED_CACHE.get(cache_key)
    compiled = None
    if entry is not None:
        ctx_ref, cached_compiled = entry
        if ctx_ref() is ctx:
            _OPENCL_COMPILED_CACHE.move_to_end(cache_key)
            compiled = cached_compiled
        else:
            del _OPENCL_COMPILED_CACHE[cache_key]
    if compiled is None:
        compiled = sched.compiled(inner_opencl_context(ctx))
        _OPENCL_COMPILED_CACHE[cache_key] = (weak_ref(ctx), compiled)
        while len(_OPENCL_COMPILED_CACHE) > _OPENCL_COMPILED_CACHE_MAX:
            _OPENCL_COMPILED_CACHE.popitem(last=False)
    evts = collect_events(None, *dev_arrays)
    return compiled.launch(queue, wait_for=evts or None, auto_events=True, **args)


def launch_opencl_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform: str,
    inner_len: int,
    outer_len: int,
    dtype: np.dtype[Any],
    args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 2D OpenCL schedule from this module on *queue*."""
    _require_pyopencl()
    sched = select_2d_schedule(
        sched_fn, queue, transform, int(inner_len), int(outer_len)
    )
    sp = specialize_schedule(sched, ("T_val", np.dtype(dtype)))
    return _launch_compiled_opencl(sp, queue, args)


def launch_opencl_1d(
    sched: Schedule,
    queue: cl.CommandQueue,
    dtype: np.dtype[Any],
    args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 1D OpenCL schedule from this module on *queue*."""
    _require_pyopencl()
    sp = specialize_schedule(sched, ("T_val", np.dtype(dtype)))
    return _launch_compiled_opencl(sp, queue, args)


def to_cl(queue: cl.CommandQueue, ary: np.ndarray) -> pyopencl.array.Array:
    """Upload a contiguous NumPy array onto *queue*."""
    _, cla = _require_pyopencl()
    return cla.to_device(queue, np.ascontiguousarray(ary))
