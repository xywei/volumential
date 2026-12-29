# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false, reportGeneralTypeIssues=false
"""Formally verified real-polymorphic Loopty lifting kernels and schedules."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    kernel,
    scratch,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_schedule,
)
from volumential._runtime.schedule import parallel_2d


# Symbolic dimensions and polymorphic floating dtypes for lifting kernels
n_boxes, n_exp, n_src_comp, n_out_comp = dims(
    "n_boxes n_exp n_src_comp n_out_comp"
)
T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")



# ---------------------------------------------------------------------------
# 6. Formally Verified Real-Polymorphic Loopty Lifting Kernels & Schedules
# ---------------------------------------------------------------------------


@kernel
def taylor_exp_lift_1ch_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    sym_re: Arr[Fin[n_exp], T_mat],
    sym_im: Arr[Fin[n_exp], T_mat],
    out_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    out_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply 1-channel complex plane-wave lifting symbol per exponential mode."""
    for b in out_re.dom:
        for mu in out_re.dom[b]:
            vr = v_re[b, mu]
            vi = v_im[b, mu]
            sr = sym_re[mu]
            si = sym_im[mu]
            rr = sr * vr - si * vi
            ri = sr * vi + si * vr
            if accumulate:
                out_re[b, mu] += rr
                out_im[b, mu] += ri
            else:
                out_re[b, mu] = rr
                out_im[b, mu] = ri


@kernel
def taylor_exp_lift_2ch_kernel(
    v0_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v0_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v1_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v1_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    s00_re: Arr[Fin[n_exp], T_mat],
    s00_im: Arr[Fin[n_exp], T_mat],
    s01_re: Arr[Fin[n_exp], T_mat],
    s01_im: Arr[Fin[n_exp], T_mat],
    s11_re: Arr[Fin[n_exp], T_mat],
    s11_im: Arr[Fin[n_exp], T_mat],
    o0_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o0_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o1_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o1_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply 2-channel upper-triangular complex Biharmonic lifting symbol."""
    for b in o0_re.dom:
        for mu in o0_re.dom[b]:
            a0r = v0_re[b, mu]
            a0i = v0_im[b, mu]
            a1r = v1_re[b, mu]
            a1i = v1_im[b, mu]
            m00r = s00_re[mu]
            m00i = s00_im[mu]
            m01r = s01_re[mu]
            m01i = s01_im[mu]
            m11r = s11_re[mu]
            m11i = s11_im[mu]
            r0r = (m00r * a0r - m00i * a0i) + (m01r * a1r - m01i * a1i)
            r0i = (m00r * a0i + m00i * a0r) + (m01r * a1i + m01i * a1r)
            r1r = m11r * a1r - m11i * a1i
            r1i = m11r * a1i + m11i * a1r
            if accumulate:
                o0_re[b, mu] += r0r
                o0_im[b, mu] += r0i
                o1_re[b, mu] += r1r
                o1_im[b, mu] += r1i
            else:
                o0_re[b, mu] = r0r
                o0_im[b, mu] = r0i
                o1_re[b, mu] = r1r
                o1_im[b, mu] = r1i


@kernel
def taylor_exp_lift_1ch_vec_kernel(
    v_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    sym_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    sym_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    out_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    out_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
):
    """Contract multi-component 1-channel plane waves across shared E2E modes."""
    for i in out_re.dom:
        for b in out_re.dom[i]:
            for mu in out_re.dom[i, b]:
                acc = scratch(Fin[2], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                for j in v_re.dom:
                    vr = v_re[j, b, mu]
                    vi = v_im[j, b, mu]
                    sr = sym_re[i, j, mu]
                    si = sym_im[i, j, mu]
                    acc[0] += sr * vr - si * vi
                    acc[1] += sr * vi + si * vr
                out_re[i, b, mu] = acc[0]
                out_im[i, b, mu] = acc[1]


@kernel
def taylor_exp_lift_2ch_vec_kernel(
    v0_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v0_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v1_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v1_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    s00_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s00_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s01_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s01_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s11_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s11_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    o0_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o0_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o1_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o1_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
):
    """Contract multi-component 2-channel Biharmonic plane waves across shared
    E2E modes."""
    for i in o0_re.dom:
        for b in o0_re.dom[i]:
            for mu in o0_re.dom[i, b]:
                acc = scratch(Fin[4], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                acc[2] = 0.0
                acc[3] = 0.0
                for j in v0_re.dom:
                    a0r = v0_re[j, b, mu]
                    a0i = v0_im[j, b, mu]
                    a1r = v1_re[j, b, mu]
                    a1i = v1_im[j, b, mu]
                    m00r = s00_re[i, j, mu]
                    m00i = s00_im[i, j, mu]
                    m01r = s01_re[i, j, mu]
                    m01i = s01_im[i, j, mu]
                    m11r = s11_re[i, j, mu]
                    m11i = s11_im[i, j, mu]
                    acc[0] += (m00r * a0r - m00i * a0i) + (
                        m01r * a1r - m01i * a1i
                    )
                    acc[1] += (m00r * a0i + m00i * a0r) + (
                        m01r * a1i + m01i * a1r
                    )
                    acc[2] += m11r * a1r - m11i * a1i
                    acc[3] += m11r * a1i + m11i * a1r
                o0_re[i, b, mu] = acc[0]
                o0_im[i, b, mu] = acc[1]
                o1_re[i, b, mu] = acc[2]
                o1_im[i, b, mu] = acc[3]


@lru_cache(maxsize=64)
def taylor_exp_lift_1ch_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_1ch_kernel``."""
    sched = parallel_2d(
        taylor_exp_lift_1ch_kernel,
        taylor_exp_lift_1ch_kernel.loops.b,
        taylor_exp_lift_1ch_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_exp_lift_2ch_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_2ch_kernel``."""
    sched = parallel_2d(
        taylor_exp_lift_2ch_kernel,
        taylor_exp_lift_2ch_kernel.loops.b,
        taylor_exp_lift_2ch_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def _lift_1ch_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
    """Cached ``accumulate=True`` OpenCL schedule for 1-channel lifting."""
    return taylor_exp_lift_1ch_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _lift_2ch_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
    """Cached ``accumulate=True`` OpenCL schedule for 2-channel lifting."""
    return taylor_exp_lift_2ch_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def taylor_exp_lift_1ch_vec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_1ch_vec_kernel``."""
    return parallel_2d(
        taylor_exp_lift_1ch_vec_kernel,
        taylor_exp_lift_1ch_vec_kernel.loops.b,
        taylor_exp_lift_1ch_vec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_exp_lift_1ch_vec_kernel.loops.i
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_exp_lift_2ch_vec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_2ch_vec_kernel``."""
    return parallel_2d(
        taylor_exp_lift_2ch_vec_kernel,
        taylor_exp_lift_2ch_vec_kernel.loops.b,
        taylor_exp_lift_2ch_vec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_exp_lift_2ch_vec_kernel.loops.i
            if transform_kind == "gpu"
            else None
        ),
    )


def _build_lift_1ch_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for 1-channel lifting."""
    k = taylor_exp_lift_1ch_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=False
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.mu).with_host_isa()


def _build_lift_2ch_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for 2-channel lifting."""
    k = taylor_exp_lift_2ch_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=False
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.mu).with_host_isa()


def _build_lift_1ch_vec_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for vector 1-channel lifting."""
    k = taylor_exp_lift_1ch_vec_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .interchange(k.b, k.i)
        .parallel(k.b)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_lift_2ch_vec_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for vector 2-channel lifting."""
    k = taylor_exp_lift_2ch_vec_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .interchange(k.b, k.i)
        .parallel(k.b)
        .simd(k.mu)
        .with_host_isa()
    )


@lru_cache(maxsize=8)
def _lift_1ch_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C 1-channel lifting kernel."""
    return compile_native_c_schedule(_build_lift_1ch_c_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _lift_2ch_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C 2-channel lifting kernel."""
    return compile_native_c_schedule(_build_lift_2ch_c_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _lift_1ch_vec_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C vector 1-channel lifting kernel."""
    return compile_native_c_schedule(
        _build_lift_1ch_vec_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _lift_2ch_vec_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C vector 2-channel lifting kernel."""
    return compile_native_c_schedule(
        _build_lift_2ch_vec_c_sched(np.dtype(dt_str))
    )


def all_lifting_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return all checked Native-C lifting schedules for formal verification."""
    dt = np.dtype(dtype)
    return (
        _build_lift_1ch_c_sched(dt),
        _build_lift_2ch_c_sched(dt),
        _build_lift_1ch_vec_c_sched(dt),
        _build_lift_2ch_vec_c_sched(dt),
    )


def clear_lifting_native_c_cache() -> None:
    """Release cached compiled Native-C lifting kernels."""
    _lift_1ch_c_knl.cache_clear()
    _lift_2ch_c_knl.cache_clear()
    _lift_1ch_vec_c_knl.cache_clear()
    _lift_2ch_vec_c_knl.cache_clear()
