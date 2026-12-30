# SPDX-License-Identifier: MIT
"""SIMD-across-boxes 3D separable tensor transform kernels for small orders.

Processes ``bw = 4`` boxes simultaneously along the innermost loop so every
quadrature order ``2 <= q <= 8`` (including non-power-of-two orders such as
``q = 3, 5, 6, 7``) achieves full SIMD utilization with L1-resident stack
scratchpads and zero dynamic vector-tail branches.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, Const, DType, Fin, Schedule, dims, kernel, let, scratch

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    cached_native_c_kernel,
    native_c_available,
)


_nbo_s = dims("nbo_s")[0]
_T_s = DType("T_s")

#: Largest square order ``q`` using the L1-resident SIMD-across-boxes kernel.
#: Orders ``q >= 8`` already fill multiple AVX2/AVX-512 lanes along ``c``.
MAX_SPECIALIZED_SEP3D_Q: int = 7

#: Minimum ``n_batch * q**4`` work to spawn OpenMP threads (avoids passive-wait
#: thread wakeup overhead dominating sub-millisecond transforms).
_PARALLEL_MIN_WORK: int = 1_200_000


def _strip_width_for_order(q_val: int) -> int:
    """Return L1-resident box strip width (8 for ``q <= 6``, 4 for ``q == 7``)."""
    return 8 if q_val <= 6 else 4


@kernel
def list1_separable_3d_strip_kernel(
    x: Arr[Fin[_nbo_s], Fin[bw], Fin[q], Fin[q], Fin[q], _T_s],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    mat: Arr[Fin[q], Fin[q], _T_s],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    y: Arr[Fin[_nbo_s], Fin[bw], Fin[q], Fin[q], Fin[q], _T_s],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    *,
    q: Const[int] = 6,  # pyright: ignore[reportInvalidTypeForm]
    bw: Const[int] = 4,  # pyright: ignore[reportInvalidTypeForm]
):
    """Apply ``(q, q)`` 1D operator along all 3 axes over strips of *bw* boxes."""
    for bo in x.dom:
        t1 = scratch((Fin[q], Fin[q], Fin[bw]), dtype=_T_s)
        t2 = scratch((Fin[q], Fin[q], Fin[q], Fin[bw]), dtype=_T_s)
        for i in Fin.loop(q):
            for j in Fin.loop(q):
                for c0 in Fin.loop(q):
                    for bi in Fin.loop(bw):
                        t1[j, c0, bi] = 0.0
                for k in Fin.loop(q):
                    for bi in Fin.loop(bw):
                        xv = let(x[bo, bi, i, j, k])
                        for c in Fin.loop(q):
                            t1[j, c, bi] += xv * mat[c, k]
            for d in Fin.loop(q):
                for c0 in Fin.loop(q):
                    for bi in Fin.loop(bw):
                        t2[i, d, c0, bi] = 0.0
                for j in Fin.loop(q):
                    mv = let(mat[d, j])
                    for c in Fin.loop(q):
                        for bi in Fin.loop(bw):
                            t2[i, d, c, bi] += mv * t1[j, c, bi]
        for a in Fin.loop(q):
            for d0 in Fin.loop(q):
                for c0 in Fin.loop(q):
                    for bi in Fin.loop(bw):
                        y[bo, bi, a, d0, c0] = 0.0
            for i in Fin.loop(q):
                mv = let(mat[a, i])
                for d in Fin.loop(q):
                    for c in Fin.loop(q):
                        for bi in Fin.loop(bw):
                            y[bo, bi, a, d, c] += mv * t2[i, d, c, bi]


@lru_cache(maxsize=64)
def list1_separable_3d_const_schedule(
    q_order: int,
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
    bw: int = 8,
) -> Schedule:
    """Build a checked Native-C schedule for strip-batched *q_order*."""
    dt = np.dtype(dtype_str)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"3D separable kernel requires float32/float64, got {dt}")
    kern = list1_separable_3d_strip_kernel.specialize(
        T_s=dt, q=int(q_order), bw=int(bw)
    )
    sched = Schedule(kern, target="c")
    if parallel:
        sched = sched.parallel(sched.loop("bo"))
    return sched.with_host_isa(contract=True)


def native_c_separable_3d_const_kernel(
    q_order: int,
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
    bw: int = 8,
) -> NativeCKernel:
    """Compile and cache one strip-batched Native-C 3D separable kernel."""
    q_i = int(q_order)
    dt_str = np.dtype(dtype_str).str
    par = bool(parallel)
    bw_i = int(bw)
    return cached_native_c_kernel(
        ("list1_factored_sep3d_strip", q_i, bw_i, dt_str, par),
        lambda: list1_separable_3d_const_schedule(
            q_i, dt_str, parallel=par, bw=bw_i
        ),
        native=True,
        openmp=par,
        contract=True,
    )


def _run_real_sep3d_strip(
    x_4d: np.ndarray,
    mat_1d: np.ndarray,
    dt: np.dtype[Any],
) -> np.ndarray:
    """Execute square ``(q, q)`` real 3D separable transform via strip-batched C."""
    n_batch, q_val, _, _ = x_4d.shape
    bw = _strip_width_for_order(q_val)
    n_full = (n_batch // bw) * bw
    m_c = (
        mat_1d
        if (mat_1d.dtype == dt and mat_1d.flags.c_contiguous)
        else np.ascontiguousarray(mat_1d, dtype=dt)
    )
    y_c = np.empty((n_batch, q_val, q_val, q_val), dtype=dt)
    if n_full > 0:
        x_head = (
            x_4d[:n_full]
            if (x_4d.dtype == dt and x_4d.flags.c_contiguous)
            else np.ascontiguousarray(x_4d[:n_full], dtype=dt)
        )
        n_strips = n_full // bw
        use_par = n_strips >= 8 and n_full * (q_val**4) >= _PARALLEL_MIN_WORK
        knl = native_c_separable_3d_const_kernel(
            q_val, dt.str, parallel=use_par, bw=bw
        )
        knl(
            x=x_head.reshape(n_strips, bw, q_val, q_val, q_val),
            mat=m_c,
            y=y_c[:n_full].reshape(n_strips, bw, q_val, q_val, q_val),
        )
    if n_full < n_batch:
        rem = n_batch - n_full
        x_pad = np.zeros((1, bw, q_val, q_val, q_val), dtype=dt)
        x_pad[0, :rem] = x_4d[n_full:]
        y_pad = np.empty((1, bw, q_val, q_val, q_val), dtype=dt)
        knl_t = native_c_separable_3d_const_kernel(
            q_val, dt.str, parallel=False, bw=bw
        )
        knl_t(x=x_pad, mat=m_c, y=y_pad)
        y_c[n_full:] = y_pad[0, :rem]
    return y_c


def fast_separable_3d(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray | None:
    """Run SIMD-across-boxes 3D separable transform if applicable.

    Returns ``None`` if *mat_1d* is non-square, ``q > MAX_SPECIALIZED_SEP3D_Q``,
    or no C compiler is available (caller falls back to the generic kernel).
    """
    m_arr = np.asarray(mat_1d)
    q_out, q_in = int(m_arr.shape[0]), int(m_arr.shape[1])
    if (
        q_in != q_out
        or q_in < 2
        or q_in > MAX_SPECIALIZED_SEP3D_Q
        or not native_c_available()
    ):
        return None
    a_arr = np.asarray(arr)
    lead = a_arr.shape[:-1]
    dt = np.result_type(a_arr.dtype, m_arr.dtype)
    n_batch = int(math.prod(lead)) if lead else 1
    if n_batch == 0:
        return np.empty((*lead, q_out**3), dtype=dt)
    x_4d = a_arr.reshape(n_batch, q_in, q_in, q_in)
    if dt in (np.dtype(np.float32), np.dtype(np.float64)):
        return _run_real_sep3d_strip(x_4d, m_arr, dt).reshape(*lead, q_out**3)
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
        yr = _run_real_sep3d_strip(xr, mr, real_dt)
        yi = _run_real_sep3d_strip(xi, mr, real_dt)
        out = np.empty((n_batch, q_out, q_out, q_out), dtype=dt)
        out.real = yr
        out.imag = yi
        return out.reshape(*lead, q_out**3)
    return None


__all__ = [
    "MAX_SPECIALIZED_SEP3D_Q",
    "fast_separable_3d",
    "list1_separable_3d_const_schedule",
    "list1_separable_3d_strip_kernel",
    "native_c_separable_3d_const_kernel",
]
