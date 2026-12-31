# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Checked OpenCL schedules, cached Native-C compilers, and OpenCL launchers."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule

from volumential._runtime._weak_cache import WeakContextSubkeyLRUCache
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
from volumential.fmm.unified_boxcode.kernels._p2p_kernels import (
    unified_direct_p2p_c_kernel,
    unified_direct_p2p_kernel,
    unified_microcore_short_c_kernel,
    unified_microcore_short_kernel,
)
from volumential.fmm.unified_boxcode.kernels._proxy_kernels import (
    unified_anterpolate_kernel,
    unified_anterpolate_tab_c_kernel,
    unified_cheb_table_1d_kernel,
    unified_dense_gemm_kernel,
    unified_interpolate_kernel,
    unified_interpolate_tab_c_kernel,
    unified_orbit_gather_kernel,
    unified_orbit_scatter_kernel,
    unified_tiled_gemm_c_kernel,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _pad3_stack(
    arrays: tuple[np.ndarray, ...], dtype: Any | None = None
) -> np.ndarray:
    """Stack 1--3 arrays along axis 0, padding unused slots with slot 0."""
    padded = [arrays[i] if i < len(arrays) else arrays[0] for i in range(3)]
    out = np.stack(padded, axis=0)
    return (
        np.ascontiguousarray(out, dtype=dtype)
        if dtype is not None
        else np.ascontiguousarray(out)
    )


def _compile_c(knl: Any, axis: str, dtype_str: str, **spec: Any) -> NativeCKernel:
    """Specialize *knl* on *dtype_str*/*spec* and compile with OpenMP + host ISA."""
    k = knl.specialize(T_val=np.dtype(dtype_str), **spec)
    return compile_native_c_kernel(
        k, lambda s: s.parallel(getattr(k, axis)).with_host_isa()
    )


def unified_orbit_gather_schedule(
    transform: str = "cpu", wg_size: int = 32, outer_wg: int = 1
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_orbit_gather_kernel``."""
    k = unified_orbit_gather_kernel
    return parallel_2d(k, k.p, k.m, transform, wg_size, outer_wg)


def unified_orbit_scatter_schedule(
    transform: str = "cpu", wg_size: int = 32, outer_wg: int = 1
) -> Schedule:
    """Checked 2D OpenCL schedule for ``unified_orbit_scatter_kernel``."""
    k = unified_orbit_scatter_kernel
    return parallel_2d(k, k.p, k.m, transform, wg_size, outer_wg)


def unified_dense_gemm_schedule(
    transform: str = "cpu", wg_size: int = 32, outer_wg: int = 1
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
    knl = unified_anterpolate_kernel.specialize(dim=int(dim), q_ord=int(q_ord))
    return parallel_2d(knl, knl.b, knl.m, transform, wg_size, outer_wg)


def unified_interpolate_schedule(
    dim: int, q_ord: int, transform: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Checked OpenCL schedule for 1D/2D/3D Chebyshev modal interpolation."""
    knl = unified_interpolate_kernel.specialize(dim=int(dim), q_ord=int(q_ord))
    return parallel_1d(knl, knl.b, transform, wg_size)


def unified_microcore_short_schedule(
    dim: int,
    deg_p1: int,
    transform: str = "cpu",
    wg_size: int = 32,
    outer_wg: int = 1,
) -> Schedule:
    """Checked 2D OpenCL schedule for chunked short-range micro-core P2P."""
    knl = unified_microcore_short_kernel.specialize(dim=int(dim), deg_p1=int(deg_p1))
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
    if dim not in (1, 2, 3):
        raise ValueError(f"Unsupported dim={dim!r}")
    knl = unified_direct_p2p_kernel.specialize(
        dim=int(dim),
        kernel_id=int(kernel_id),
        deg_p1=int(deg_p1),
        n_sq=int(n_sq),
        use_range_reduce=int(use_range_reduce),
        use_poly=1 if use_poly else 0,
    )
    return parallel_2d(knl, knl.tc, knl.lt, transform, wg_size, outer_wg)


@lru_cache(maxsize=64)
def compile_cheb_table_c(q_ord: int, dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C 1D Chebyshev basis table evaluator."""
    return _compile_c(unified_cheb_table_1d_kernel, "i", dtype_str, q_ord=int(q_ord))


@lru_cache(maxsize=16)
def compile_anterpolate_tab_c(dim: int, dtype_str: str = "float64") -> Any:
    """Compile cached fast tabulated Native-C modal anterpolation kernel."""
    fn = _compile_c(unified_anterpolate_tab_c_kernel, "b", dtype_str, dim=int(dim))
    d = int(dim)

    def _adapter(*args: Any) -> Any:
        tabs = _pad3_stack(args[:d])
        weights, box_pids = args[d], args[d + 1]
        modes = _pad3_stack(args[d + 2 : 2 * d + 2], dtype=np.int32)
        return fn(tabs, weights, box_pids, modes, args[2 * d + 2], args[2 * d + 3])

    return _adapter


@lru_cache(maxsize=16)
def compile_interpolate_tab_c(dim: int, dtype_str: str = "float64") -> Any:
    """Compile cached fast tabulated Native-C modal interpolation kernel."""
    fn = _compile_c(unified_interpolate_tab_c_kernel, "b", dtype_str, dim=int(dim))
    d = int(dim)

    def _adapter(*args: Any) -> Any:
        tabs = _pad3_stack(args[:d])
        weights, box_pids = args[d], args[d + 1]
        modes = _pad3_stack(args[d + 2 : 2 * d + 2], dtype=np.int32)
        return fn(
            tabs,
            weights,
            box_pids,
            modes,
            args[2 * d + 2],
            args[2 * d + 3],
            args[2 * d + 4],
        )

    return _adapter


@lru_cache(maxsize=64)
def compile_anterpolate_c(
    dim: int, q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C Chebyshev anterpolation kernel for *dim*, *q_ord*."""
    return _compile_c(
        unified_anterpolate_kernel, "b", dtype_str, dim=int(dim), q_ord=int(q_ord)
    )


@lru_cache(maxsize=64)
def compile_interpolate_c(
    dim: int, q_ord: int, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached Native-C Chebyshev interpolation kernel for *dim*, *q_ord*."""
    return _compile_c(
        unified_interpolate_kernel, "b", dtype_str, dim=int(dim), q_ord=int(q_ord)
    )


@lru_cache(maxsize=16)
def compile_orbit_gather_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C :math:`B_d` orbit gather kernel."""
    return _compile_c(unified_orbit_gather_kernel, "p", dtype_str)


@lru_cache(maxsize=16)
def compile_orbit_scatter_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C :math:`B_d` orbit scatter kernel."""
    return _compile_c(unified_orbit_scatter_kernel, "p", dtype_str)


@lru_cache(maxsize=16)
def compile_dense_gemm_c(dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C fallback dense GEMM kernel."""
    return _compile_c(unified_dense_gemm_kernel, "m", dtype_str)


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
    """Compile cached unified single/multi-RHS AVX-512 short-range Horner P2P."""
    return _compile_c(
        unified_microcore_short_c_kernel,
        "tc",
        dtype_str,
        dim=int(dim),
        blk=int(blk),
        deg_p1=int(deg_p1),
    )


compile_microcore_short_mrhs_c = compile_microcore_short_c


@lru_cache(maxsize=64)
def compile_direct_p2p_c(
    dim: int,
    kernel_id: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
    deg_p1: int = 17,
    *,
    n_sq: int = 0,
    use_range_reduce: int = 0,
    use_poly: int = 0,
) -> NativeCKernel:
    """Compile cached unified single/multi-RHS AVX-512 direct List-1 P2P kernel."""
    if dim not in (1, 2, 3):
        raise ValueError(f"Unsupported dim={dim!r}")
    return _compile_c(
        unified_direct_p2p_c_kernel,
        "tc",
        dtype_str,
        dim=int(dim),
        blk=int(blk),
        kernel_id=int(kernel_id),
        deg_p1=int(deg_p1),
        n_sq=int(n_sq),
        use_range_reduce=int(use_range_reduce),
        use_poly=int(use_poly),
    )


compile_direct_p2p_mrhs_c = compile_direct_p2p_c


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_yukawa_poly_c(
    deg_p1: int, n_sq: int = 0, blk: int = 32, dtype_str: str = "float64"
) -> NativeCKernel:
    """Compile cached unified AVX-512 3D Yukawa Chebyshev/Estrin direct P2P."""
    return compile_direct_p2p_c(
        3, 1, blk, dtype_str, deg_p1=deg_p1, n_sq=n_sq, use_poly=1
    )


compile_direct_p2p_3d_yukawa_poly_mrhs_c = compile_direct_p2p_3d_yukawa_poly_c


@lru_cache(maxsize=64)
def compile_direct_p2p_3d_helmholtz_poly_c(
    deg_p1: int,
    use_range_reduce: int = 0,
    blk: int = 32,
    dtype_str: str = "float64",
) -> NativeCKernel:
    """Compile cached unified AVX-512 3D Helmholtz Chebyshev/Estrin direct P2P."""
    return compile_direct_p2p_c(
        3,
        2,
        blk,
        dtype_str,
        deg_p1=deg_p1,
        use_range_reduce=use_range_reduce,
        use_poly=1,
    )


compile_direct_p2p_3d_helmholtz_poly_mrhs_c = compile_direct_p2p_3d_helmholtz_poly_c

_OPENCL_COMPILED_CACHE_MAX = 64
_OPENCL_COMPILED_CACHE: WeakContextSubkeyLRUCache[Any, str, Any] = (
    WeakContextSubkeyLRUCache(maxsize=_OPENCL_COMPILED_CACHE_MAX)
)


def _launch_compiled_opencl(
    sched: Schedule, queue: cl.CommandQueue, args: dict[str, Any]
) -> cl.Event:
    """Compile (in a weak context-keyed bounded LRU cache) and launch."""
    _, cla = _require_pyopencl()
    dev_arrays: list[Any] = []
    for val in args.values():
        if isinstance(val, cla.Array):
            dev_arrays.append(val)
        elif isinstance(val, Rows):
            for sub in (val.values, val.offsets):
                if isinstance(sub, cla.Array):
                    dev_arrays.append(sub)
    ctx, sched_key = queue.context, repr(sched)
    compiled = _OPENCL_COMPILED_CACHE.get(ctx, sched_key)
    if compiled is None:
        compiled = sched.compiled(inner_opencl_context(ctx))
        _OPENCL_COMPILED_CACHE.put(ctx, sched_key, compiled)
    return compiled.launch(
        queue,
        wait_for=collect_events(None, *dev_arrays) or None,
        auto_events=True,
        **args,
    )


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
    return _launch_compiled_opencl(
        specialize_schedule(sched, ("T_val", np.dtype(dtype))), queue, args
    )


def launch_opencl_1d(
    sched: Schedule,
    queue: cl.CommandQueue,
    dtype: np.dtype[Any],
    args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 1D OpenCL schedule from this module on *queue*."""
    _require_pyopencl()
    return _launch_compiled_opencl(
        specialize_schedule(sched, ("T_val", np.dtype(dtype))), queue, args
    )


def to_cl(queue: cl.CommandQueue, ary: np.ndarray) -> pyopencl.array.Array:
    """Upload a contiguous NumPy array onto *queue*."""
    return _require_pyopencl()[1].to_device(queue, np.ascontiguousarray(ary))
