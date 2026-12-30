# SPDX-License-Identifier: MIT
"""Idiomatic multi-target Loopty GEMM and 3D separable contraction kernels.

Provides precision-generic (``float32``/``float64``) and multi-target
(``c``/``opencl``/``wasm``) Loopty ``@kernel`` definitions and checked
:class:`~loopty.Schedule` builders powering
:mod:`volumential.fmm.list1_factored_table` and
:mod:`volumential.fmm.fast_native_fmm` without Python thread pools:

- :func:`list1_gemm_nn_kernel`: row-major ``C = A @ B`` lowered on CPU via
  ISL-verified BLIS 5-loop panel packing (:meth:`loopty.Schedule.pack`) with
  host SIMD FMA and 2D OpenMP parallelism.
- :func:`list1_gemm_nt_kernel`: zero-copy right-transposed ``C = A @ B.T``
  lowered through the same ISL-verified BLIS panel-packed microkernel.
- :func:`list1_separable_3d_kernel`: fused single-pass 3D separable tensor
  transform ``(..., q_in^3) -> (..., q_out^3)`` using L1/L2 per-box scratchpads
  and unit-stride inner loops.
"""

from __future__ import annotations

import math
import platform
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import (
    Arr,
    DType,
    Fin,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)

from volumential._runtime.host import (
    blas_is_single_threaded,
    single_thread_blas,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    cached_native_c_kernel,
)


GemmLayoutKind = Literal["nn", "nt"]

_m_l1, _k_l1, _n_l1 = dims("m_l1 k_l1 n_l1")
_nb_l1, _qin_l1, _qout_l1 = dims("nb_l1 qin_l1 qout_l1")
_T_l1 = DType("T_l1")

#: Minimum multiply-accumulate count to dispatch to BLIS-packed OpenMP GEMM
#: instead of direct single-threaded BLAS ``np.matmul`` (avoids per-call Python
#: dispatch and BLIS panel-packing overhead on tiny parity/muted blocks).
_BLIS_GEMM_MIN_OPS: int = 2_000_000

#: Maximum multiply-accumulate count allowed to use ``np.matmul`` when BLAS is
#: not confirmed single-threaded (stays below OpenBLAS's multithreading wakeup
#: threshold so worker threads never spin-wait against Loopty OpenMP threads).
_OPENBLAS_MT_MIN_OPS: int = 40_000

#: Minimum multiply-accumulate count to enable OpenMP threads in BLIS GEMM.
_PARALLEL_GEMM_MIN_OPS: int = 2_000_000

#: Minimum batched nodal work to enable OpenMP threads in 3D separable transform.
_PARALLEL_SEP3D_MIN_ELEMS: int = 8192

#: Conservative upper bound on 1D quadrature order for OpenCL private scratchpads.
_OPENCL_MAX_SEP3D_Q: int = 24


@kernel
def list1_gemm_nn_kernel(
    a: Arr[Fin[_m_l1], Fin[_k_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    b: Arr[Fin[_k_l1], Fin[_n_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    c: Arr[Fin[_m_l1], Fin[_n_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
):
    """Compute row-major matrix product ``c[i, j] = sum_k a[i, k] * b[k, j]``."""
    for i in c.dom:
        for j in c.dom[0]:
            c[i, j] = reduce_sum(a[i, k] * b[k, j] for k in b.dom)


@kernel
def list1_gemm_nt_kernel(
    a: Arr[Fin[_m_l1], Fin[_k_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    b: Arr[Fin[_n_l1], Fin[_k_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    c: Arr[Fin[_m_l1], Fin[_n_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
):
    """Compute right-transposed product ``c[i, j] = sum_k a[i, k] * b[j, k]``."""
    for i in c.dom:
        for j in c.dom[0]:
            c[i, j] = reduce_sum(a[i, k] * b[j, k] for k in a.dom[0])


@kernel
def list1_separable_3d_kernel(
    x: Arr[Fin[_nb_l1], Fin[_qin_l1], Fin[_qin_l1], Fin[_qin_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[_qout_l1], Fin[_qin_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    mat_t: Arr[Fin[_qin_l1], Fin[_qout_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
    y: Arr[Fin[_nb_l1], Fin[_qout_l1], Fin[_qout_l1], Fin[_qout_l1], _T_l1],  # pyright: ignore[reportInvalidTypeForm]
):
    """Apply identical 1D operator ``mat (q_out, q_in)`` along all 3 tensor axes."""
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


@lru_cache(maxsize=1)
def _host_simd_bits() -> int:
    """Return host SIMD vector width in bits (512, 256, or 128)."""
    mach = platform.machine().lower()
    if mach in ("x86_64", "amd64"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        flags = set(line.split())
                        if "avx512f" in flags:
                            return 512
                        if "avx2" in flags:
                            return 256
                        return 128
        except OSError:
            pass
        return 256
    return 128


def _blis_tile_params(
    dtype_str: str,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None, tuple[int, int] | None]:
    """Return host-tuned ``(tile_a, tile_b, micro_tile)`` for :meth:`Schedule.pack`.

    On 256-bit AVX2 hosts (16 YMM registers), ``4x12`` (FP64) and ``4x24`` (FP32)
    keep 12 vector accumulators with higher FMA-to-broadcast ratio and L2-resident
    A-panels. On AVX-512 and other ISAs, delegates to Loopty's built-in defaults.
    """
    if _host_simd_bits() != 256:
        return None, None, None
    dt = np.dtype(dtype_str)
    if dt == np.dtype(np.float64):
        return (128, 256), (256, 2040), (4, 12)
    if dt == np.dtype(np.float32):
        return (128, 384), (384, 1032), (4, 24)
    return None, None, None


@lru_cache(maxsize=64)
def list1_gemm_schedule(
    kind: GemmLayoutKind = "nn",
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for List-1 GEMM."""
    if kind == "nn":
        base = list1_gemm_nn_kernel
    elif kind == "nt":
        base = list1_gemm_nt_kernel
    else:
        raise ValueError(f"Unsupported List-1 GEMM layout kind: {kind!r}")

    dt = np.dtype(dtype_str)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"List-1 GEMM requires float32/float64, got {dt}")
    kern = base.specialize(T_l1=dt)
    sched = Schedule(kern, target=target)
    if target == "c":
        tile_a, tile_b, micro_tile = _blis_tile_params(dt.str)
        sched = (
            sched.pack(
                kern.a,
                tile=tile_a,
                micro_tile=micro_tile,
                k_unroll=4,
                prefetch=True,
                parallel=bool(parallel),
            )
            .pack(
                kern.b,
                tile=tile_b,
                micro_tile=micro_tile,
                k_unroll=4,
                prefetch=True,
                parallel=bool(parallel),
            )
            .with_host_isa(contract=True)
        )
        return sched
    if target == "opencl":
        return sched.on_groups(sched.loop("i"), axis=0)
    return sched


@lru_cache(maxsize=32)
def list1_separable_3d_schedule(
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for 3D transforms."""
    dt = np.dtype(dtype_str)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"3D separable kernel requires float32/float64, got {dt}")
    kern = list1_separable_3d_kernel.specialize(T_l1=dt)
    sched = Schedule(kern, target=target)
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop("b"))
        return sched.with_host_isa(contract=True)
    if target == "opencl":
        sched = sched.assume(
            (kern.qin_l1 <= _OPENCL_MAX_SEP3D_Q)
            & (kern.qout_l1 <= _OPENCL_MAX_SEP3D_Q)
        )
        return sched.on_groups(sched.loop("b"), axis=0)
    return sched


def native_c_list1_gemm_kernel(
    kind: GemmLayoutKind = "nn",
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C BLIS-packed Loopty GEMM kernel."""
    dt_str = np.dtype(dtype_str).str
    par = bool(parallel)
    return cached_native_c_kernel(
        ("list1_factored_gemm", kind, dt_str, par, _host_simd_bits()),
        lambda: list1_gemm_schedule(kind, dt_str, target="c", parallel=par),
        native=True,
        openmp=par,
        contract=True,
    )


def native_c_list1_separable_3d_kernel(
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C fused 3D separable Loopty kernel."""
    dt_str = np.dtype(dtype_str).str
    par = bool(parallel)
    return cached_native_c_kernel(
        ("list1_factored_sep3d", dt_str, par),
        lambda: list1_separable_3d_schedule(dt_str, target="c", parallel=par),
        native=True,
        openmp=par,
        contract=True,
    )


def _run_real_gemm(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    out: np.ndarray,
    dt: np.dtype[Any],
) -> None:
    """Execute real ``float32``/``float64`` ``out = mat_a @ mat_b`` via BLIS."""
    m_rows, k_cols = mat_a.shape
    _, n_cols = mat_b.shape
    n_ops = m_rows * k_cols * n_cols
    if n_ops < _BLIS_GEMM_MIN_OPS and (
        n_ops < _OPENBLAS_MT_MIN_OPS or blas_is_single_threaded()
    ):
        a_s = mat_a if mat_a.dtype == dt else mat_a.astype(dt, copy=False)
        b_s = mat_b if mat_b.dtype == dt else mat_b.astype(dt, copy=False)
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

    use_par = n_ops >= _PARALLEL_GEMM_MIN_OPS and (m_rows >= 4 or n_cols >= 12)

    a_c = (
        mat_a
        if (mat_a.dtype == dt and mat_a.flags.c_contiguous)
        else np.ascontiguousarray(mat_a, dtype=dt)
    )
    if mat_b.dtype == dt and mat_b.flags.c_contiguous:
        kind: GemmLayoutKind = "nn"
        b_c = mat_b
    elif mat_b.dtype == dt and mat_b.flags.f_contiguous:
        kind = "nt"
        b_c = mat_b.T
    else:
        kind = "nn"
        b_c = np.ascontiguousarray(mat_b, dtype=dt)

    need_out_copy = (
        out.dtype != dt
        or not out.flags.c_contiguous
        or np.shares_memory(out, a_c)
        or np.shares_memory(out, b_c)
    )
    out_c = np.empty((m_rows, n_cols), dtype=dt) if need_out_copy else out

    knl = native_c_list1_gemm_kernel(kind, dt.str, parallel=use_par)
    knl(a=a_c, b=b_c, c=out_c)
    if need_out_copy:
        out[...] = out_c


def loopty_matmul(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 2D ``out = mat_a @ mat_b`` via compiled BLIS-packed Loopty GEMM.

    Supports ``float32``, ``float64``, ``complex64``, and ``complex128`` with
    zero-copy right-transpose handling and OpenMP 2D panel parallelism without
    Python thread pools.
    """
    a_arr = np.asarray(mat_a)
    b_arr = np.asarray(mat_b)
    if a_arr.ndim != 2 or b_arr.ndim != 2:
        return np.matmul(a_arr, b_arr, out=out)
    m_rows, k_cols = a_arr.shape
    k_b, n_cols = b_arr.shape
    if k_cols != k_b:
        raise ValueError(
            f"matmul inner dimension mismatch: {a_arr.shape} vs {b_arr.shape}"
        )

    dt = np.result_type(a_arr.dtype, b_arr.dtype)
    out_arr = np.empty((m_rows, n_cols), dtype=dt) if out is None else out
    if out_arr.shape != (m_rows, n_cols):
        raise ValueError(
            f"out shape {out_arr.shape} != expected {(m_rows, n_cols)}"
        )
    if m_rows == 0 or n_cols == 0:
        return out_arr
    if k_cols == 0:
        out_arr.fill(0)
        return out_arr

    if dt in (np.dtype(np.float32), np.dtype(np.float64)):
        _run_real_gemm(a_arr, b_arr, out_arr, dt)
        return out_arr

    if dt in (np.dtype(np.complex64), np.dtype(np.complex128)):
        real_dt = np.dtype(
            np.float32 if dt == np.dtype(np.complex64) else np.float64
        )
        ar = np.ascontiguousarray(np.real(a_arr), dtype=real_dt)
        ai = np.ascontiguousarray(np.imag(a_arr), dtype=real_dt)
        br = np.ascontiguousarray(np.real(b_arr), dtype=real_dt)
        bi = np.ascontiguousarray(np.imag(b_arr), dtype=real_dt)
        t1 = np.empty((m_rows, n_cols), dtype=real_dt)
        t2 = np.empty((m_rows, n_cols), dtype=real_dt)
        _run_real_gemm(ar, br, t1, real_dt)
        _run_real_gemm(ai, bi, t2, real_dt)
        re = t1 - t2
        _run_real_gemm(ar, bi, t1, real_dt)
        _run_real_gemm(ai, br, t2, real_dt)
        im = t1 + t2
        out_arr.real = re
        out_arr.imag = im
        return out_arr

    np.matmul(a_arr, b_arr, out=out_arr)
    return out_arr


def _run_real_separable_3d(
    x_4d: np.ndarray,
    mat_1d: np.ndarray,
    dt: np.dtype[Any],
) -> np.ndarray:
    """Execute real ``float32``/``float64`` 3D separable transform via Loopty."""
    n_batch, q_in, _, _ = x_4d.shape
    q_out = int(mat_1d.shape[0])
    x_c = (
        x_4d
        if (x_4d.dtype == dt and x_4d.flags.c_contiguous)
        else np.ascontiguousarray(x_4d, dtype=dt)
    )
    m_c = (
        mat_1d
        if (mat_1d.dtype == dt and mat_1d.flags.c_contiguous)
        else np.ascontiguousarray(mat_1d, dtype=dt)
    )
    mt_c = np.ascontiguousarray(m_c.T, dtype=dt)
    y_c = np.empty((n_batch, q_out, q_out, q_out), dtype=dt)
    use_par = (
        n_batch >= 8
        and n_batch * (q_in**3) >= _PARALLEL_SEP3D_MIN_ELEMS
    )
    knl = native_c_list1_separable_3d_kernel(dt.str, parallel=use_par)
    knl(x=x_c, mat=m_c, mat_t=mt_c, y=y_c)
    return y_c


def loopty_separable_3d(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray:
    """Apply identical 1D operator ``mat_1d (q_out, q_in)`` along all 3 tensor axes.

    Input *arr* has shape ``(..., q_in**3)``; output has shape ``(..., q_out**3)``.
    Executes in a single OpenMP-parallel L1/L2-resident Loopty pass with zero
    whole-grid transpose allocations and zero Python thread pools.
    """
    from volumential.fmm._list1_sep3d_fast import fast_separable_3d

    fast_out = fast_separable_3d(arr, mat_1d)
    if fast_out is not None:
        return fast_out

    a_arr = np.asarray(arr)
    m_arr = np.asarray(mat_1d)
    lead = a_arr.shape[:-1]
    q_out, q_in = int(m_arr.shape[0]), int(m_arr.shape[1])
    dt = np.result_type(a_arr.dtype, m_arr.dtype)
    n_batch = int(math.prod(lead)) if lead else 1
    if n_batch == 0:
        return np.empty((*lead, q_out**3), dtype=dt)

    x_4d = a_arr.reshape(n_batch, q_in, q_in, q_in)
    if dt in (np.dtype(np.float32), np.dtype(np.float64)):
        y_4d = _run_real_separable_3d(x_4d, m_arr, dt)
        return y_4d.reshape(*lead, q_out**3)

    if (
        dt in (np.dtype(np.complex64), np.dtype(np.complex128))
        and not np.iscomplexobj(m_arr)
    ):
        real_dt = np.dtype(
            np.float32 if dt == np.dtype(np.complex64) else np.float64
        )
        xr = np.ascontiguousarray(np.real(x_4d), dtype=real_dt)
        xi = np.ascontiguousarray(np.imag(x_4d), dtype=real_dt)
        mr = np.ascontiguousarray(m_arr, dtype=real_dt)
        yr = _run_real_separable_3d(xr, mr, real_dt)
        yi = _run_real_separable_3d(xi, mr, real_dt)
        out = np.empty((n_batch, q_out, q_out, q_out), dtype=dt)
        out.real = yr
        out.imag = yi
        return out.reshape(*lead, q_out**3)

    mt = np.ascontiguousarray(m_arr.T, dtype=dt)
    y = (a_arr.reshape(n_batch * q_in * q_in, q_in) @ mt).reshape(
        n_batch, q_in, q_in, q_out
    )
    y = (
        np.ascontiguousarray(np.swapaxes(y, 2, 3)).reshape(
            n_batch * q_in * q_out, q_in
        )
        @ mt
    ).reshape(n_batch, q_in, q_out, q_out)
    y = (
        np.ascontiguousarray(np.moveaxis(y, 1, 3)).reshape(
            n_batch * q_out * q_out, q_in
        )
        @ mt
    ).reshape(n_batch, q_out, q_out, q_out)
    return np.ascontiguousarray(np.transpose(y, (0, 3, 2, 1))).reshape(
        *lead, q_out**3
    )


__all__ = [
    "GemmLayoutKind",
    "list1_gemm_nn_kernel",
    "list1_gemm_nt_kernel",
    "list1_gemm_schedule",
    "list1_separable_3d_kernel",
    "list1_separable_3d_schedule",
    "loopty_matmul",
    "loopty_separable_3d",
    "native_c_list1_gemm_kernel",
    "native_c_list1_separable_3d_kernel",
]
