# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportUndefinedVariable=false
"""SIMD-across-boxes 3D separable tensor transform kernels for small orders."""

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


_nbo_s, _T_s = dims("nbo_s")[0], DType("T_s")
MAX_SPECIALIZED_SEP3D_Q, _PARALLEL_MIN_WORK = 7, 1_200_000


def _require_real_dtype(dtype_str: str, label: str) -> np.dtype[Any]:
    """Return ``float32``/``float64`` dtype or raise :class:`ValueError`."""
    dt = np.dtype(dtype_str)
    if dt not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"{label} requires float32/float64, got {dt}")
    return dt


def _as_c(arr: np.ndarray, dt: np.dtype[Any]) -> np.ndarray:
    """Return C-contiguous *arr* of dtype *dt*, avoiding copies when already so."""
    return (
        arr if (arr.dtype == dt and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=dt)
    )


@kernel
def list1_separable_3d_strip_kernel(
    x: Arr[Fin[_nbo_s], Fin[bw], Fin[q], Fin[q], Fin[q], _T_s],  # noqa: F821
    mat: Arr[Fin[q], Fin[q], _T_s],  # noqa: F821
    y: Arr[Fin[_nbo_s], Fin[bw], Fin[q], Fin[q], Fin[q], _T_s],  # noqa: F821
    *, q: Const[int] = 6, bw: Const[int] = 4,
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
    q_order: int, dtype_str: str = "<f8", *, parallel: bool = True, bw: int = 8
) -> Schedule:
    """Build a checked Native-C schedule for strip-batched *q_order*."""
    dt = _require_real_dtype(dtype_str, "3D separable kernel")
    kern = list1_separable_3d_strip_kernel.specialize(
        T_s=dt, q=int(q_order), bw=int(bw)
    )
    sched = Schedule(kern, target="c")
    if parallel:
        sched = sched.parallel(sched.loop("bo"))
    return sched.with_host_isa(contract=True)


def native_c_separable_3d_const_kernel(
    q_order: int, dtype_str: str = "<f8", *, parallel: bool = True, bw: int = 8
) -> NativeCKernel:
    """Compile and cache one strip-batched Native-C 3D separable kernel."""
    q_i, dt_s, par, bw_i = (
        int(q_order), np.dtype(dtype_str).str, bool(parallel), int(bw)
    )
    return cached_native_c_kernel(
        ("list1_factored_sep3d_strip", q_i, bw_i, dt_s, par),
        lambda: list1_separable_3d_const_schedule(q_i, dt_s, parallel=par, bw=bw_i),
        native=True, openmp=par, contract=True,
    )


def _run_real_sep3d_strip(
    x_4d: np.ndarray, mat_1d: np.ndarray, dt: np.dtype[Any]
) -> np.ndarray:
    """Execute square ``(q, q)`` real 3D separable transform via strip-batched C."""
    nb, q = x_4d.shape[0], x_4d.shape[1]
    bw = 8 if q <= 6 else 4
    nf, mc = (nb // bw) * bw, _as_c(mat_1d, dt)
    yc = np.empty((nb, q, q, q), dtype=dt)
    if nf > 0:
        ns = nf // bw
        par = ns >= 8 and nf * (q**4) >= _PARALLEL_MIN_WORK
        native_c_separable_3d_const_kernel(q, dt.str, parallel=par, bw=bw)(
            x=_as_c(x_4d[:nf], dt).reshape(ns, bw, q, q, q), mat=mc,
            y=yc[:nf].reshape(ns, bw, q, q, q),
        )
    if nf < nb:
        rem = nb - nf
        xp = np.zeros((1, bw, q, q, q), dtype=dt)
        yp = np.empty((1, bw, q, q, q), dtype=dt)
        xp[0, :rem] = x_4d[nf:]
        native_c_separable_3d_const_kernel(q, dt.str, parallel=False, bw=bw)(
            x=xp, mat=mc, y=yp
        )
        yc[nf:] = yp[0, :rem]
    return yc


def _dispatch_sep3d(
    arr: np.ndarray, mat_1d: np.ndarray, real_runner: Any
) -> np.ndarray | None:
    """Dispatch real or real-matrix complex 3D transforms to *real_runner*."""
    a_arr, m_arr = np.asarray(arr), np.asarray(mat_1d)
    lead, q_out, q_in = a_arr.shape[:-1], int(m_arr.shape[0]), int(m_arr.shape[1])
    dt = np.result_type(a_arr.dtype, m_arr.dtype)
    nb = int(math.prod(lead)) if lead else 1
    if nb == 0:
        return np.empty((*lead, q_out**3), dtype=dt)
    x4 = a_arr.reshape(nb, q_in, q_in, q_in)
    if dt in (np.dtype(np.float32), np.dtype(np.float64)):
        return real_runner(x4, m_arr, dt).reshape(*lead, q_out**3)
    if dt in (
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    ) and not np.iscomplexobj(m_arr):
        rdt = np.dtype(np.float32 if dt == np.dtype(np.complex64) else np.float64)
        mr = np.ascontiguousarray(m_arr, dtype=rdt)
        out = np.empty((nb, q_out, q_out, q_out), dtype=dt)
        out.real = real_runner(np.ascontiguousarray(x4.real, rdt), mr, rdt)
        out.imag = real_runner(np.ascontiguousarray(x4.imag, rdt), mr, rdt)
        return out.reshape(*lead, q_out**3)
    return None


def fast_separable_3d(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray | None:
    """Run SIMD-across-boxes 3D separable transform when applicable, else None."""
    m_arr = np.asarray(mat_1d)
    qo, qi = int(m_arr.shape[0]), int(m_arr.shape[1])
    if (
        qi != qo
        or not (2 <= qi <= MAX_SPECIALIZED_SEP3D_Q)
        or not native_c_available()
    ):
        return None
    return _dispatch_sep3d(arr, m_arr, _run_real_sep3d_strip)


__all__ = [
    "MAX_SPECIALIZED_SEP3D_Q", "fast_separable_3d",
    "list1_separable_3d_const_schedule", "list1_separable_3d_strip_kernel",
    "native_c_separable_3d_const_kernel",
]
