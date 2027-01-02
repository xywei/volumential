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
from volumential.fmm.unified_boxcode.kernels import _kernels as _k


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

def _pad3_stack(
    arrays: tuple[np.ndarray, ...], dtype: Any | None = None
) -> np.ndarray:
    out = np.stack([arrays[min(i, len(arrays) - 1)] for i in range(3)], 0)
    return (np.ascontiguousarray(out, dtype=dtype)
            if dtype is not None else np.ascontiguousarray(out))

@lru_cache(maxsize=256)
def _compile_c(knl: Any, axis: str, dt: str, **spec: Any) -> NativeCKernel:
    k = knl.specialize(T_val=np.dtype(dt), **spec)
    return compile_native_c_kernel(
        k, lambda s: s.parallel(getattr(k, axis)).with_host_isa()
    )

def _s2d(knl: Any, a0: str, a1: str) -> Callable[..., Schedule]:
    return lambda transform="cpu", wg_size=32, outer_wg=1: parallel_2d(
        knl, getattr(knl, a0), getattr(knl, a1), transform, wg_size, outer_wg
    )

def _mk_s2d(
    knl: Any, a0: str, a1: str, p2: str, **fix: Any
) -> Callable[..., Schedule]:
    def _fn(dim: int, val: int, transform: str = "cpu", wg_size: int = 32,
            outer_wg: int = 1) -> Schedule:
        k = knl.specialize(dim=int(dim), **{p2: int(val), **fix})
        return parallel_2d(
            k, getattr(k, a0), getattr(k, a1), transform, wg_size, outer_wg
        )
    return _fn

def _tab_c(knl: Any) -> Callable[[int, str], Any]:
    @lru_cache(maxsize=16)
    def _build(dim: int, dt: str = "float64") -> Any:
        d, fn = int(dim), _compile_c(knl, "b", dt, dim=int(dim))
        return lambda *a: fn(
            _pad3_stack(a[:d]), a[d], a[d + 1],
            _pad3_stack(a[d + 2 : 2 * d + 2], np.int32), *a[2 * d + 2 :],
        )
    return _build

def _mk_c(knl: Any, ax: str) -> Callable[..., NativeCKernel]:
    return lambda dt="float64": _compile_c(knl, ax, dt)

def _mk_dq(knl: Any) -> Callable[..., NativeCKernel]:
    return lambda d, q, dt="float64": _compile_c(knl, "b", dt, dim=int(d),
                                                 q_ord=int(q))

def _mk_p3(kid: int, flag: str) -> Callable[..., NativeCKernel]:
    return lambda deg, v=0, blk=32, dt="float64": compile_direct_p2p_c(
        3, kid, blk, dt, deg_p1=deg, **{flag: v, "use_poly": 1}
    )

unified_orbit_gather_schedule = _s2d(_k.unified_orbit_gather_kernel, "p", "m")
unified_orbit_scatter_schedule = _s2d(_k.unified_orbit_scatter_kernel, "p", "m")
unified_dense_gemm_schedule = _s2d(_k.unified_dense_gemm_kernel, "m", "n")
unified_anterpolate_schedule = _mk_s2d(
    _k.unified_anterpolate_kernel, "b", "m", "q_ord"
)
unified_microcore_short_schedule = _mk_s2d(
    _k.unified_p2p_ocl_kernel, "tc", "lt", "deg_p1", kernel_id=0, n_sq=0,
    use_range_reduce=0, use_poly=0, is_micro=True, n_out=1,
)

def unified_interpolate_schedule(
    dim: int, q_ord: int, transform: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Checked 1D OpenCL schedule for dim-generic interpolation."""
    k = _k.unified_interpolate_kernel.specialize(dim=int(dim), q_ord=int(q_ord))
    return parallel_1d(k, k.b, transform, wg_size)

def unified_direct_p2p_schedule(
    dim: int, kernel_id: int = 0, transform: str = "cpu", wg_size: int = 32,
    outer_wg: int = 1, *, deg_p1: int = 17, n_sq: int = 0,
    use_range_reduce: int = 0, use_poly: bool = False,
) -> Schedule:
    """Checked 2D OpenCL schedule for chunked direct 1D/2D/3D List-1 P2P."""
    if dim not in (1, 2, 3):
        raise ValueError(f"Unsupported dim={dim!r}")
    kid = int(kernel_id)
    k = _k.unified_p2p_ocl_kernel.specialize(
        dim=int(dim), kernel_id=kid, deg_p1=int(deg_p1), n_sq=int(n_sq),
        use_range_reduce=int(use_range_reduce), use_poly=1 if use_poly else 0,
        is_micro=False, n_out=2 if kid == 2 else 1,
    )
    return parallel_2d(k, k.tc, k.lt, transform, wg_size, outer_wg)

@lru_cache(maxsize=64)
def compile_cheb_table_c(q_ord: int, dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C 1D Chebyshev basis table evaluator."""
    k = _k.unified_cheb_table_1d_kernel.specialize(
        T_val=np.dtype(dtype_str), q_ord=int(q_ord)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.i).with_host_isa())

@lru_cache(maxsize=16)
def compile_tiled_gemm_c(
    dtype_str: str = "float64", tile_m: int = 6, tile_n: int = 16
) -> NativeCKernel:
    """Compile cached Native-C register-tiled AVX-512 GEMM kernel."""
    k = _k.unified_tiled_gemm_c_kernel.specialize(
        T_val=np.dtype(dtype_str), tile_m=int(tile_m), tile_n=int(tile_n)
    )
    return compile_native_c_kernel(
        k, lambda s: s.parallel(k.g).unroll(k.mi).simd(k.ni).with_host_isa()
    )

def compile_direct_p2p_c(
    dim: int, kernel_id: int = 0, blk: int = 32, dtype_str: str = "float64",
    deg_p1: int = 17, *, n_sq: int = 0, use_range_reduce: int = 0, use_poly: int = 0,
) -> NativeCKernel:
    """Compile cached unified single/multi-RHS AVX-512 direct List-1 P2P kernel."""
    if dim not in (1, 2, 3):
        raise ValueError(f"Unsupported dim={dim!r}")
    kid = int(kernel_id)
    return _compile_c(
        _k.unified_p2p_c_kernel, "tc", dtype_str, dim=int(dim), blk=int(blk),
        kernel_id=kid, deg_p1=int(deg_p1), n_sq=int(n_sq),
        use_range_reduce=int(use_range_reduce), use_poly=int(use_poly),
        is_micro=False, n_out=2 if kid == 2 else 1,
    )

compile_anterpolate_tab_c = _tab_c(_k.unified_anterpolate_tab_c_kernel)
compile_interpolate_tab_c = _tab_c(_k.unified_interpolate_tab_c_kernel)
compile_anterpolate_c = _mk_dq(_k.unified_anterpolate_kernel)
compile_interpolate_c = _mk_dq(_k.unified_interpolate_kernel)
compile_orbit_gather_c = _mk_c(_k.unified_orbit_gather_kernel, "p")
compile_orbit_scatter_c = _mk_c(_k.unified_orbit_scatter_kernel, "p")
compile_dense_gemm_c = _mk_c(_k.unified_dense_gemm_kernel, "m")
compile_direct_p2p_mrhs_c = compile_direct_p2p_c
compile_direct_p2p_3d_yukawa_poly_c = (
    compile_direct_p2p_3d_yukawa_poly_mrhs_c
) = _mk_p3(1, "n_sq")
compile_direct_p2p_3d_helmholtz_poly_c = (
    compile_direct_p2p_3d_helmholtz_poly_mrhs_c
) = _mk_p3(2, "use_range_reduce")
compile_microcore_short_c = compile_microcore_short_mrhs_c = (
    lambda d, deg, blk=32, dt="float64": _compile_c(
        _k.unified_p2p_c_kernel, "tc", dt, dim=int(d), blk=int(blk), kernel_id=0,
        deg_p1=int(deg), n_sq=0, use_range_reduce=0, use_poly=0, is_micro=True,
        n_out=1,
    )
)
_OPENCL_COMPILED_CACHE_MAX = 64
_OPENCL_COMPILED_CACHE: WeakContextSubkeyLRUCache[Any, str, Any] = (
    WeakContextSubkeyLRUCache(maxsize=_OPENCL_COMPILED_CACHE_MAX)
)

def _launch_compiled_opencl(
    sched: Schedule, queue: cl.CommandQueue, args: dict[str, Any]
) -> cl.Event:
    _, cla = _k._require_pyopencl()
    devs = [
        sub for val in args.values()
        for sub in ((val.values, val.offsets) if isinstance(val, Rows) else (val,))
        if isinstance(sub, cla.Array)
    ]
    ctx, key = queue.context, repr(sched)
    if (comp := _OPENCL_COMPILED_CACHE.get(ctx, key)) is None:
        comp = sched.compiled(inner_opencl_context(ctx))
        _OPENCL_COMPILED_CACHE.put(ctx, key, comp)
    return comp.launch(
        queue, wait_for=collect_events(None, *devs) or None,
        auto_events=True, **args,
    )

def launch_opencl_1d(
    sched: Schedule, queue: cl.CommandQueue, dtype: np.dtype[Any],
    args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 1D OpenCL schedule from this module on *queue*."""
    _k._require_pyopencl()
    return _launch_compiled_opencl(
        specialize_schedule(sched, ("T_val", np.dtype(dtype))), queue, args
    )

def launch_opencl_2d(
    sched_fn: Callable[..., Schedule], queue: cl.CommandQueue, transform: str,
    inner_len: int, outer_len: int, dtype: np.dtype[Any], args: dict[str, Any],
) -> cl.Event:
    """Launch a checked 2D OpenCL schedule from this module on *queue*."""
    _k._require_pyopencl()
    return launch_opencl_1d(
        select_2d_schedule(sched_fn, queue, transform, int(inner_len),
                           int(outer_len)), queue, dtype, args,
    )

def to_cl(queue: cl.CommandQueue, ary: np.ndarray) -> pyopencl.array.Array:
    """Upload a contiguous NumPy array onto *queue*."""
    return _k._require_pyopencl()[1].to_device(queue, np.ascontiguousarray(ary))
