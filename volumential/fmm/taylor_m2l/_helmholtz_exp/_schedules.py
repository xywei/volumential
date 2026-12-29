# SPDX-License-Identifier: MIT
"""Checked OpenCL and Native-C schedules and caches for propagating Helmholtz M2L."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
)
from volumential._runtime.schedule import parallel_2d
from volumential.fmm.taylor_m2l._helmholtz_exp._kernels import (
    helmholtz_prop_e2e_sep_csr_cpu_kernel,
    helmholtz_prop_e2e_sep_csr_kernel,
    helmholtz_prop_e2t_azimuthal_cpu_kernel,
    helmholtz_prop_e2t_azimuthal_rec_kernel,
    helmholtz_prop_e2t_radial_kernel,
    helmholtz_prop_t2e_azimuthal_cpu_kernel,
    helmholtz_prop_t2e_azimuthal_rec_kernel,
    helmholtz_prop_t2e_radial_kernel,
)
from volumential.fmm.taylor_m2l._helmholtz_exp._quadrature import (
    _build_helmholtz_prop_quadrature_cached,
)
from volumential.fmm.taylor_m2l.kernels import (
    _parallel_2d_from_base,
    taylor_sparse_apply_schedule,
)


@lru_cache(maxsize=64)
def helmholtz_prop_t2e_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_t2e_radial_kernel``."""
    k = helmholtz_prop_t2e_radial_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.c, k.loops.j, k.loops.r)
        .contract(k.acc, lambda b, j, r, c, g: g, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.c, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``helmholtz_prop_t2e_azimuthal_rec_kernel``."""
    k = helmholtz_prop_t2e_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl")
        .contract(k.se, lambda b, mu, e, q: q, registers=False)
        .contract(k.so, lambda b, mu, o, q: q, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.mu, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2e_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_e2e_sep_csr_kernel``."""
    return parallel_2d(
        helmholtz_prop_e2e_sep_csr_kernel,
        helmholtz_prop_e2e_sep_csr_kernel.loops.t,
        helmholtz_prop_e2e_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2t_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``helmholtz_prop_e2t_azimuthal_rec_kernel``."""
    k = helmholtz_prop_e2t_azimuthal_rec_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_jm <= 1536)
            .contract(
                k.st,
                lambda b, r, k_idx, q: (q, k_idx),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.k, k.loops.r)
        .contract(k.st, lambda b, r, k_idx, q: q, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.k, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2t_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_e2t_radial_kernel``."""
    k = helmholtz_prop_e2t_radial_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_m <= 32)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.mi, k.loops.j, k.loops.r)
        .contract(k.lp, lambda b, j, r, mi: 0, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.mi, transform_kind, wg_size, outer_wg_size
    )


def _build_prop_t2e_radial_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_t2e_radial_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .assume(k.n_ch_p <= 64)
        .contract(
            k.acc,
            lambda b, j, r, c, g: (g, c),
            registers=False,
            memory="private",
        )
        .parallel(k.b)
        .with_host_isa()
    )


def _build_prop_t2e_azimuthal_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_t2e_azimuthal_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_prop_e2e_sep_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_e2e_sep_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_prop_e2t_azimuthal_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_e2t_azimuthal_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.m).with_host_isa()


def _build_prop_e2t_radial_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_e2t_radial_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .assume(k.n_m <= 32)
        .contract(
            k.lp,
            lambda b, j, r, mi: mi,
            registers=False,
            memory="private",
        )
        .parallel(k.b)
        .with_host_isa()
    )


@lru_cache(maxsize=8)
def _prop_t2e_radial_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_t2e_radial_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _prop_t2e_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_t2e_azimuthal_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _prop_e2e_sep_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_prop_e2e_sep_c_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _prop_e2t_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_e2t_azimuthal_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _prop_e2t_radial_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_e2t_radial_c_sched(np.dtype(dt_str))
    )


def all_helmholtz_prop_native_c_schedules(
    dtype: Any = np.float64,
) -> list[tuple[str, Schedule]]:
    """Return all Native-C propagating Helmholtz schedules for ISL verification."""
    dt = np.dtype(dtype)
    return [
        ("helmholtz_prop_t2e_radial", _build_prop_t2e_radial_c_sched(dt)),
        ("helmholtz_prop_t2e_azimuthal", _build_prop_t2e_azimuthal_c_sched(dt)),
        ("helmholtz_prop_e2e_sep_csr", _build_prop_e2e_sep_c_sched(dt)),
        ("helmholtz_prop_e2t_azimuthal", _build_prop_e2t_azimuthal_c_sched(dt)),
        ("helmholtz_prop_e2t_radial", _build_prop_e2t_radial_c_sched(dt)),
    ]


def clear_helmholtz_prop_caches() -> None:
    """Release cached propagating Helmholtz quadrature rules and C kernels."""
    for fn in (
        _build_helmholtz_prop_quadrature_cached,
        helmholtz_prop_t2e_radial_schedule,
        helmholtz_prop_t2e_azimuthal_rec_schedule,
        helmholtz_prop_e2e_sep_csr_schedule,
        helmholtz_prop_e2t_azimuthal_rec_schedule,
        helmholtz_prop_e2t_radial_schedule,
        _prop_t2e_radial_knl,
        _prop_t2e_azimuthal_knl,
        _prop_e2e_sep_knl,
        _prop_e2t_azimuthal_knl,
        _prop_e2t_radial_knl,
    ):
        fn.cache_clear()


# ---------------------------------------------------------------------------
# 5. OpenCL & Native-C Level Executors for Propagating Band
# ---------------------------------------------------------------------------


def _sparse_ow_sched(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    return taylor_sparse_apply_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=False
    )


def _sparse_acc_sched(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    return taylor_sparse_apply_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=True
    )
