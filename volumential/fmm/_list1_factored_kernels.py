# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Multi-target Loopty GEMM and 3D separable contraction kernels for List 1."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import Arr, DType, Fin, Schedule, dims, kernel, let, reduce_sum, scratch

from volumential._runtime.host import (
    _host_cpu_flags,
    blas_is_single_threaded,
    single_thread_blas,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    cached_native_c_kernel,
)
from volumential.fmm._list1_sep3d_fast import (
    _as_c,
    _dispatch_sep3d,
    _require_real_dtype,
    fast_separable_3d,
)


GemmLayoutKind = Literal["nn", "nt"]
_m_l1, _k_l1, _n_l1 = dims("m_l1 k_l1 n_l1")
_nb_l1, _qin_l1, _qout_l1 = dims("nb_l1 qin_l1 qout_l1")
_T_l1 = DType("T_l1")

_BLIS_GEMM_MIN_OPS = _PARALLEL_GEMM_MIN_OPS = 2_000_000
_OPENBLAS_MT_MIN_OPS = 40_000
_PARALLEL_SEP3D_MIN_ELEMS = 8192
_OPENCL_MAX_SEP3D_Q = 24


@kernel
def list1_gemm_nn_kernel(
    a: Arr[Fin[_m_l1], Fin[_k_l1], _T_l1], b: Arr[Fin[_k_l1], Fin[_n_l1], _T_l1],
    c: Arr[Fin[_m_l1], Fin[_n_l1], _T_l1],
):
    """Compute row-major matrix product ``c[i, j] = sum_k a[i, k] * b[k, j]``."""
    for i in c.dom:
        for j in c.dom[0]:
            c[i, j] = reduce_sum(a[i, k] * b[k, j] for k in b.dom)


@kernel
def list1_gemm_nt_kernel(
    a: Arr[Fin[_m_l1], Fin[_k_l1], _T_l1], b: Arr[Fin[_n_l1], Fin[_k_l1], _T_l1],
    c: Arr[Fin[_m_l1], Fin[_n_l1], _T_l1],
):
    """Compute right-transposed product ``c[i, j] = sum_k a[i, k] * b[j, k]``."""
    for i in c.dom:
        for j in c.dom[0]:
            c[i, j] = reduce_sum(a[i, k] * b[j, k] for k in a.dom[0])


@kernel
def list1_separable_3d_kernel(
    x: Arr[Fin[_nb_l1], Fin[_qin_l1], Fin[_qin_l1], Fin[_qin_l1], _T_l1],
    mat: Arr[Fin[_qout_l1], Fin[_qin_l1], _T_l1],
    mat_t: Arr[Fin[_qin_l1], Fin[_qout_l1], _T_l1],
    y: Arr[Fin[_nb_l1], Fin[_qout_l1], Fin[_qout_l1], Fin[_qout_l1], _T_l1],
):
    """Apply identical 1D operator ``mat (q_out, q_in)`` along all 3 axes."""
    for b in x.dom:
        t1 = scratch((Fin[_qin_l1], Fin[_qout_l1]), dtype=_T_l1)
        t2 = scratch((Fin[_qin_l1], Fin[_qout_l1], Fin[_qout_l1]), dtype=_T_l1)
        for i in x.dom[0]:
            for j in x.dom[1]:
                for c0 in mat.dom:
                    t1[j, c0] = 0.0
                for k in mat.dom[0]:
                    xv = let(x[b, i, j, k])
                    for c in mat.dom:
                        t1[j, c] += xv * mat_t[k, c]
            for d in mat.dom:
                for c0 in mat.dom:
                    t2[i, d, c0] = 0.0
                for j in mat.dom[0]:
                    mv = let(mat[d, j])
                    for c in mat.dom:
                        t2[i, d, c] += mv * t1[j, c]
        for a in mat.dom:
            for d0 in mat.dom:
                for c0 in mat.dom:
                    y[b, a, d0, c0] = 0.0
            for i in mat.dom[0]:
                mv = let(mat[a, i])
                for d in mat.dom:
                    for c in mat.dom:
                        y[b, a, d, c] += mv * t2[i, d, c]


def _host_simd_bits() -> int:
    """Return host SIMD vector width in bits (512, 256, or 128)."""
    fl = _host_cpu_flags()
    return 512 if "avx512f" in fl else (256 if "avx2" in fl else 128)


@lru_cache(maxsize=64)
def list1_gemm_schedule(
    kind: GemmLayoutKind = "nn", dtype_str: str = "<f8", *,
    target: str = "c", parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for List-1 GEMM."""
    bases = {"nn": list1_gemm_nn_kernel, "nt": list1_gemm_nt_kernel}
    if kind not in bases:
        raise ValueError(f"Unsupported List-1 GEMM layout kind: {kind!r}")
    dt = _require_real_dtype(dtype_str, "List-1 GEMM")
    kern = bases[kind].specialize(T_l1=dt)
    sched = Schedule(kern, target=target)
    if target == "c":
        ta = tb = micro = None
        if _host_simd_bits() == 256:
            ta, tb, micro = (
                ((128, 256), (256, 2040), (4, 12)) if dt == np.dtype(np.float64)
                else ((128, 384), (384, 1032), (4, 24))
            )
        kw = {
            "micro_tile": micro,
            "k_unroll": 4,
            "prefetch": True,
            "parallel": bool(parallel),
        }
        return (
            sched.pack(kern.a, tile=ta, **kw)
            .pack(kern.b, tile=tb, **kw)
            .with_host_isa(contract=True)
        )
    return sched.on_groups(sched.loop("i"), axis=0) if target == "opencl" else sched


@lru_cache(maxsize=32)
def list1_separable_3d_schedule(
    dtype_str: str = "<f8", *, target: str = "c", parallel: bool = True
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 3D transforms."""
    dt = _require_real_dtype(dtype_str, "3D separable kernel")
    kern = list1_separable_3d_kernel.specialize(T_l1=dt)
    sched = Schedule(kern, target=target)
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop("b"))
        return sched.with_host_isa(contract=True)
    if target == "opencl":
        return sched.assume(
            (kern.qin_l1 <= _OPENCL_MAX_SEP3D_Q)
            & (kern.qout_l1 <= _OPENCL_MAX_SEP3D_Q)
        ).on_groups(sched.loop("b"), axis=0)
    return sched


def native_c_list1_gemm_kernel(
    kind: GemmLayoutKind = "nn", dtype_str: str = "<f8", *, parallel: bool = True
) -> NativeCKernel:
    """Compile and cache one Native-C BLIS-packed Loopty GEMM kernel."""
    ds, par = np.dtype(dtype_str).str, bool(parallel)
    return cached_native_c_kernel(
        ("list1_factored_gemm", kind, ds, par, _host_simd_bits()),
        lambda: list1_gemm_schedule(kind, ds, target="c", parallel=par),
        native=True, openmp=par, contract=True,
    )


def native_c_list1_separable_3d_kernel(
    dtype_str: str = "<f8", *, parallel: bool = True
) -> NativeCKernel:
    """Compile and cache one Native-C fused 3D separable Loopty kernel."""
    ds, par = np.dtype(dtype_str).str, bool(parallel)
    return cached_native_c_kernel(
        ("list1_factored_sep3d", ds, par),
        lambda: list1_separable_3d_schedule(ds, target="c", parallel=par),
        native=True, openmp=par, contract=True,
    )


def _run_real_gemm(
    a: np.ndarray, b: np.ndarray, out: np.ndarray, dt: np.dtype[Any]
) -> None:
    """Execute real ``float32``/``float64`` ``out = a @ b``."""
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    ops = m * k * n
    if ops < _BLIS_GEMM_MIN_OPS and (
        ops < _OPENBLAS_MT_MIN_OPS or blas_is_single_threaded()
    ):
        a_s = a if a.dtype == dt else a.astype(dt, copy=False)
        b_s = b if b.dtype == dt else b.astype(dt, copy=False)
        with single_thread_blas():
            if (
                out.dtype == dt
                and not np.shares_memory(out, a_s)
                and not np.shares_memory(out, b_s)
            ):
                np.matmul(a_s, b_s, out=out)
            else:
                out[...] = np.matmul(a_s, b_s)
        return
    a_c = _as_c(a, dt)
    if b.dtype == dt and b.flags.f_contiguous and not b.flags.c_contiguous:
        kind: GemmLayoutKind = "nt"
        b_c = b.T
    else:
        kind, b_c = "nn", _as_c(b, dt)
    cp = (
        out.dtype != dt or not out.flags.c_contiguous
        or np.shares_memory(out, a_c) or np.shares_memory(out, b_c)
    )
    out_c = np.empty((m, n), dtype=dt) if cp else out
    par = ops >= _PARALLEL_GEMM_MIN_OPS and (m >= 4 or n >= 12)
    native_c_list1_gemm_kernel(kind, dt.str, parallel=par)(a=a_c, b=b_c, c=out_c)
    if cp:
        out[...] = out_c


def loopty_matmul(
    mat_a: np.ndarray, mat_b: np.ndarray, out: np.ndarray | None = None
) -> np.ndarray:
    """Compute 2D ``out = mat_a @ mat_b`` via compiled BLIS-packed Loopty GEMM."""
    a, b = np.asarray(mat_a), np.asarray(mat_b)
    if a.ndim != 2 or b.ndim != 2:
        return np.matmul(a, b, out=out)
    m, k, (kb, n) = a.shape[0], a.shape[1], b.shape
    if k != kb:
        raise ValueError(f"matmul mismatch: {a.shape} vs {b.shape}")
    dt = np.result_type(a.dtype, b.dtype)
    res = np.empty((m, n), dtype=dt) if out is None else out
    if res.shape != (m, n):
        raise ValueError(f"out shape {res.shape} != expected {(m, n)}")
    if m == 0 or n == 0:
        return res
    if k == 0:
        res.fill(0)
        return res
    if dt in (np.dtype(np.float32), np.dtype(np.float64)):
        _run_real_gemm(a, b, res, dt)
        return res
    if dt in (np.dtype(np.complex64), np.dtype(np.complex128)):
        rdt = np.dtype(np.float32 if dt == np.dtype(np.complex64) else np.float64)
        ar, ai = np.ascontiguousarray(a.real, rdt), np.ascontiguousarray(a.imag, rdt)
        br, bi = np.ascontiguousarray(b.real, rdt), np.ascontiguousarray(b.imag, rdt)
        t1, t2 = np.empty((m, n), rdt), np.empty((m, n), rdt)
        _run_real_gemm(ar, br, t1, rdt)
        _run_real_gemm(ai, bi, t2, rdt)
        re = t1 - t2
        _run_real_gemm(ar, bi, t1, rdt)
        _run_real_gemm(ai, br, t2, rdt)
        res.real, res.imag = re, t1 + t2
        return res
    np.matmul(a, b, out=res)
    return res


def _run_real_separable_3d(
    x_4d: np.ndarray, mat_1d: np.ndarray, dt: np.dtype[Any]
) -> np.ndarray:
    """Execute real ``float32``/``float64`` 3D separable transform via Loopty."""
    nb, qi, qo = x_4d.shape[0], x_4d.shape[1], int(mat_1d.shape[0])
    xc, mc = _as_c(x_4d, dt), _as_c(mat_1d, dt)
    yc = np.empty((nb, qo, qo, qo), dtype=dt)
    par = nb >= 8 and nb * (qi**3) >= _PARALLEL_SEP3D_MIN_ELEMS
    native_c_list1_separable_3d_kernel(dt.str, parallel=par)(
        x=xc, mat=mc, mat_t=np.ascontiguousarray(mc.T, dt), y=yc
    )
    return yc


def loopty_separable_3d(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray:
    """Apply identical 1D operator ``mat_1d (q_out, q_in)`` along all 3 axes."""
    if (res := fast_separable_3d(arr, mat_1d)) is not None:
        return res
    if (res := _dispatch_sep3d(arr, mat_1d, _run_real_separable_3d)) is not None:
        return res
    a, m = np.asarray(arr), np.asarray(mat_1d)
    lead, qo, qi = a.shape[:-1], int(m.shape[0]), int(m.shape[1])
    mt = np.ascontiguousarray(m.T, np.result_type(a.dtype, m.dtype))
    y = a.reshape(int(math.prod(lead)) if lead else 1, qi, qi, qi)
    for _ in range(3):
        prod = np.ascontiguousarray(y).reshape(-1, qi) @ mt
        y = np.moveaxis(prod.reshape(*y.shape[:-1], qo), -1, 1)
    return np.ascontiguousarray(y).reshape(*lead, qo**3)


__all__ = [
    "GemmLayoutKind", "list1_gemm_nn_kernel", "list1_gemm_nt_kernel",
    "list1_gemm_schedule", "list1_separable_3d_kernel",
    "list1_separable_3d_schedule", "loopty_matmul", "loopty_separable_3d",
    "native_c_list1_gemm_kernel", "native_c_list1_separable_3d_kernel",
]
