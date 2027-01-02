# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Checked OpenCL schedules, cached Native-C compilers, and OpenCL launchers."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule, StageBundle, StageSpec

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

def _par_sched(axis: str, *, guided: bool = False) -> Callable[[Any, str], Schedule]:
    kw = {"schedule": "guided"} if guided else {}
    return lambda k, tgt: Schedule(k, target=tgt).parallel(
        getattr(k, axis), **kw
    ).with_host_isa()

_CORE_C_BUNDLE = StageBundle.from_specs(
    {
        "orbit_gather": StageSpec(
            _k.unified_orbit_gather_kernel, schedules={"c": _par_sched("p")}
        ),
        "orbit_scatter": StageSpec(
            _k.unified_orbit_scatter_kernel, schedules={"c": _par_sched("p")}
        ),
        "dense_gemm": StageSpec(
            _k.unified_dense_gemm_kernel, schedules={"c": _par_sched("m")}
        ),
    },
    name="unified_boxcode_core",
)
_TAB_C_BUNDLE = StageBundle.from_specs(
    {
        "anterp_tab": StageSpec(
            _k.unified_anterpolate_tab_c_kernel,
            schedules={"c": _par_sched("b", guided=True)},
        ),
        "interp_tab": StageSpec(
            _k.unified_interpolate_tab_c_kernel,
            schedules={"c": _par_sched("b", guided=True)},
        ),
    },
    name="unified_boxcode_tab",
)
_MODE_C_BUNDLE = StageBundle.from_specs(
    {
        "anterp": StageSpec(
            _k.unified_anterpolate_kernel,
            schedules={"c": _par_sched("b", guided=True)},
        ),
        "interp": StageSpec(
            _k.unified_interpolate_kernel,
            schedules={"c": _par_sched("b", guided=True)},
        ),
    },
    name="unified_boxcode_modes",
)
_TILED_GEMM_C_BUNDLE = StageBundle.from_specs(
    {
        "tiled_gemm": StageSpec(
            _k.unified_tiled_gemm_c_kernel,
            schedules={
                "c": lambda k, tgt: Schedule(k, target=tgt)
                .parallel(k.g)
                .unroll(k.mi)
                .simd(k.ni)
                .with_host_isa()
            },
        ),
    },
    name="unified_boxcode_tiled_gemm",
)
_P2P_C_BUNDLE = StageBundle.from_specs(
    {
        "p2p": StageSpec(
            _k.unified_p2p_c_kernel,
            schedules={"c": _par_sched("tc", guided=True)},
        ),
    },
    name="unified_boxcode_p2p",
)
_STAGE_BUNDLES = (
    _CORE_C_BUNDLE,
    _TAB_C_BUNDLE,
    _MODE_C_BUNDLE,
    _TILED_GEMM_C_BUNDLE,
    _P2P_C_BUNDLE,
)

def _clear_stage_bundle_caches() -> None:
    for b in _STAGE_BUNDLES:
        b.clear_cache()

_clear_stage_bundle_caches.cache_clear = _clear_stage_bundle_caches  # type: ignore[attr-defined]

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

def _tab_c(stage: str) -> Callable[[int, str], Any]:
    def _build(dim: int, dt: str = "float64") -> Any:
        d = int(dim)
        fn = _TAB_C_BUNDLE.for_params(T_val=np.dtype(dt), dim=d)[stage]
        return lambda *a: fn(
            _pad3_stack(a[:d]), a[d], a[d + 1],
            _pad3_stack(a[d + 2 : 2 * d + 2], np.int32), *a[2 * d + 2 :],
        )
    return _build

def _mk_c(stage: str) -> Callable[..., Any]:
    return lambda dt="float64": _CORE_C_BUNDLE.for_params(T_val=np.dtype(dt))[stage]

def _mk_dq(stage: str) -> Callable[..., Any]:
    return lambda d, q, dt="float64": _MODE_C_BUNDLE.for_params(
        T_val=np.dtype(dt), dim=int(d), q_ord=int(q)
    )[stage]

def _mk_p3(kid: int, flag: str) -> Callable[..., Any]:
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
    use_range_reduce=0, use_poly=0, is_micro=True, n_out=1, poly=True,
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
    kid, up = int(kernel_id), 1 if use_poly else 0
    k = _k.unified_p2p_ocl_kernel.specialize(
        dim=int(dim), kernel_id=kid, deg_p1=int(deg_p1), n_sq=int(n_sq),
        use_range_reduce=int(use_range_reduce), use_poly=up, is_micro=False,
        n_out=2 if kid == 2 else 1,
        poly=True if _k._needs_poly(int(dim), kid, up, False) else None,
    )
    return parallel_2d(k, k.tc, k.lt, transform, wg_size, outer_wg)

@lru_cache(maxsize=64)
def compile_cheb_table_c(q_ord: int, dtype_str: str = "float64") -> NativeCKernel:
    """Compile cached Native-C 1D Chebyshev basis table evaluator."""
    k = _k.unified_cheb_table_1d_kernel.specialize(
        T_val=np.dtype(dtype_str), q_ord=int(q_ord)
    )
    return compile_native_c_kernel(k, lambda s: s.parallel(k.i).with_host_isa())

def compile_tiled_gemm_c(
    dtype_str: str = "float64", tile_m: int = 6, tile_n: int = 16
) -> Any:
    """Compile cached Native-C register-tiled AVX-512 GEMM kernel."""
    return _TILED_GEMM_C_BUNDLE.for_params(
        T_val=np.dtype(dtype_str), tile_m=int(tile_m), tile_n=int(tile_n)
    )["tiled_gemm"]

def compile_direct_p2p_c(
    dim: int, kernel_id: int = 0, blk: int = 32, dtype_str: str = "float64",
    deg_p1: int = 17, *, n_sq: int = 0, use_range_reduce: int = 0, use_poly: int = 0,
) -> Any:
    """Compile cached unified single/multi-RHS AVX-512 direct List-1 P2P kernel."""
    if dim not in (1, 2, 3):
        raise ValueError(f"Unsupported dim={dim!r}")
    kid, up = int(kernel_id), int(use_poly)
    need_p = _k._needs_poly(int(dim), kid, up, False)
    return _P2P_C_BUNDLE.for_params(
        T_val=np.dtype(dtype_str), dim=int(dim), blk=int(blk), kernel_id=kid,
        deg_p1=int(deg_p1) if need_p else 1, n_sq=int(n_sq),
        use_range_reduce=int(use_range_reduce), use_poly=up, is_micro=False,
        n_out=2 if kid == 2 else 1, poly=True if need_p else None,
    )["p2p"]

compile_anterpolate_tab_c = _tab_c("anterp_tab")
compile_interpolate_tab_c = _tab_c("interp_tab")
compile_anterpolate_c = _mk_dq("anterp")
compile_interpolate_c = _mk_dq("interp")
compile_orbit_gather_c = _mk_c("orbit_gather")
compile_orbit_scatter_c = _mk_c("orbit_scatter")
compile_dense_gemm_c = _mk_c("dense_gemm")
compile_direct_p2p_mrhs_c = compile_direct_p2p_c
compile_direct_p2p_3d_yukawa_poly_c = (
    compile_direct_p2p_3d_yukawa_poly_mrhs_c
) = _mk_p3(1, "n_sq")
compile_direct_p2p_3d_helmholtz_poly_c = (
    compile_direct_p2p_3d_helmholtz_poly_mrhs_c
) = _mk_p3(2, "use_range_reduce")
compile_microcore_short_c = compile_microcore_short_mrhs_c = (
    lambda d, deg, blk=32, dt="float64": _P2P_C_BUNDLE.for_params(
        T_val=np.dtype(dt), dim=int(d), blk=int(blk), kernel_id=0,
        deg_p1=int(deg), n_sq=0, use_range_reduce=0, use_poly=0, is_micro=True,
        n_out=1, poly=True,
    )["p2p"]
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
