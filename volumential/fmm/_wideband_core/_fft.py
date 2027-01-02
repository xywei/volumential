# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Checked Loopty LIR mixed-radix 2/3/4/5 Stockham 1D FFT for 2D & 3D FMM."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel
from loopty.math import cos, sin


_TWO_PI: float = 6.283185307179586476925286766559005768
_S3_1: float = 0.866025403784438646763723170752936183
_C5_1: float = 0.309016994374947424102293417182819059
_C5_2: float = -0.809016994374947424102293417182819059
_S5_1: float = 0.951056516295153572116439333379382143
_S5_2: float = 0.587785252292473129168705954639072769

_n_batch_fft, _n_fft = dims("n_batch_fft n_fft")
_T_fft = DType("T_fft", default=Real, kind="floating")
_V1 = Arr[Fin[_n_fft], _T_fft]
_V2 = Arr[Fin[_n_batch_fft], Fin[_n_fft], _T_fft]


@kernel(non_polyhedral=True)
def _fft_235_stage_sub(
    r: np.int32, s: np.int32, q: np.int32, sgn: Real,
    src_r: _V1, src_i: _V1, dst_r: _V1, dst_i: _V1,
) -> None:
    """Execute one Stockham butterfly stage of radix ``r in {2, 3, 4, 5}``."""
    ang_base = sgn * _TWO_PI / float(r * s)
    if r == 2:
        for k in range(s):
            ang = ang_base * float(k)
            tw_r, tw_i = cos(ang), sin(ang)
            for j in range(q):
                i0, i1 = j * s + k, (j + q) * s + k
                ar, ai = float(src_r[i0]), float(src_i[i0])
                br, bi = float(src_r[i1]), float(src_i[i1])
                tbr, tbi = tw_r * br - tw_i * bi, tw_r * bi + tw_i * br
                o0, o1 = (2 * j) * s + k, (2 * j + 1) * s + k
                dst_r[o0] = ar + tbr
                dst_i[o0] = ai + tbi
                dst_r[o1] = ar - tbr
                dst_i[o1] = ai - tbi
    elif r == 4:
        for k in range(s):
            ang = ang_base * float(k)
            w1r, w1i = cos(ang), sin(ang)
            w2r, w2i = w1r * w1r - w1i * w1i, 2.0 * w1r * w1i
            w3r, w3i = w2r * w1r - w2i * w1i, w2r * w1i + w2i * w1r
            for j in range(q):
                i0, i1 = j * s + k, (j + q) * s + k
                i2, i3 = (j + 2 * q) * s + k, (j + 3 * q) * s + k
                x0r, x0i = float(src_r[i0]), float(src_i[i0])
                b1r, b1i = float(src_r[i1]), float(src_i[i1])
                b2r, b2i = float(src_r[i2]), float(src_i[i2])
                b3r, b3i = float(src_r[i3]), float(src_i[i3])
                x1r, x1i = w1r * b1r - w1i * b1i, w1r * b1i + w1i * b1r
                x2r, x2i = w2r * b2r - w2i * b2i, w2r * b2i + w2i * b2r
                x3r, x3i = w3r * b3r - w3i * b3i, w3r * b3i + w3i * b3r
                t0r, t0i, t1r, t1i = x0r + x2r, x0i + x2i, x0r - x2r, x0i - x2i
                t2r, t2i, t3r, t3i = x1r + x3r, x1i + x3i, x1r - x3r, x1i - x3i
                j3r, j3i = -sgn * t3i, sgn * t3r
                o0, o1 = (4 * j) * s + k, (4 * j + 1) * s + k
                o2, o3 = (4 * j + 2) * s + k, (4 * j + 3) * s + k
                dst_r[o0] = t0r + t2r
                dst_i[o0] = t0i + t2i
                dst_r[o1] = t1r + j3r
                dst_i[o1] = t1i + j3i
                dst_r[o2] = t0r - t2r
                dst_i[o2] = t0i - t2i
                dst_r[o3] = t1r - j3r
                dst_i[o3] = t1i - j3i
    elif r == 3:
        s3 = sgn * _S3_1
        for k in range(s):
            ang = ang_base * float(k)
            w1r, w1i = cos(ang), sin(ang)
            w2r, w2i = w1r * w1r - w1i * w1i, 2.0 * w1r * w1i
            for j in range(q):
                i0, i1, i2 = j * s + k, (j + q) * s + k, (j + 2 * q) * s + k
                x0r, x0i = float(src_r[i0]), float(src_i[i0])
                b1r, b1i = float(src_r[i1]), float(src_i[i1])
                b2r, b2i = float(src_r[i2]), float(src_i[i2])
                x1r, x1i = w1r * b1r - w1i * b1i, w1r * b1i + w1i * b1r
                x2r, x2i = w2r * b2r - w2i * b2i, w2r * b2i + w2i * b2r
                sr, si, dr, di = x1r + x2r, x1i + x2i, x1r - x2r, x1i - x2i
                m1r, m1i = x0r - 0.5 * sr, x0i - 0.5 * si
                m2r, m2i = -s3 * di, s3 * dr
                o0 = (3 * j) * s + k
                o1, o2 = o0 + s, o0 + 2 * s
                dst_r[o0] = x0r + sr
                dst_i[o0] = x0i + si
                dst_r[o1] = m1r + m2r
                dst_i[o1] = m1i + m2i
                dst_r[o2] = m1r - m2r
                dst_i[o2] = m1i - m2i
    else:
        s1, s2 = sgn * _S5_1, sgn * _S5_2
        for k in range(s):
            ang = ang_base * float(k)
            w1r, w1i = cos(ang), sin(ang)
            w2r, w2i = w1r * w1r - w1i * w1i, 2.0 * w1r * w1i
            w3r, w3i = w2r * w1r - w2i * w1i, w2r * w1i + w2i * w1r
            w4r, w4i = w2r * w2r - w2i * w2i, 2.0 * w2r * w2i
            for j in range(q):
                i0, i1, i2 = j * s + k, (j + q) * s + k, (j + 2 * q) * s + k
                i3, i4 = (j + 3 * q) * s + k, (j + 4 * q) * s + k
                x0r, x0i = float(src_r[i0]), float(src_i[i0])
                b1r, b1i = float(src_r[i1]), float(src_i[i1])
                b2r, b2i = float(src_r[i2]), float(src_i[i2])
                b3r, b3i = float(src_r[i3]), float(src_i[i3])
                b4r, b4i = float(src_r[i4]), float(src_i[i4])
                x1r, x1i = w1r * b1r - w1i * b1i, w1r * b1i + w1i * b1r
                x2r, x2i = w2r * b2r - w2i * b2i, w2r * b2i + w2i * b2r
                x3r, x3i = w3r * b3r - w3i * b3i, w3r * b3i + w3i * b3r
                x4r, x4i = w4r * b4r - w4i * b4i, w4r * b4i + w4i * b4r
                s14r, s14i, d14r, d14i = x1r + x4r, x1i + x4i, x1r - x4r, x1i - x4i
                s23r, s23i, d23r, d23i = x2r + x3r, x2i + x3i, x2r - x3r, x2i - x3i
                o0, o1 = (5 * j) * s + k, (5 * j + 1) * s + k
                o2, o3, o4 = (
                    (5 * j + 2) * s + k, (5 * j + 3) * s + k, (5 * j + 4) * s + k,
                )
                dst_r[o0] = x0r + s14r + s23r
                dst_i[o0] = x0i + s14i + s23i
                a1r = x0r + _C5_1 * s14r + _C5_2 * s23r
                a1i = x0i + _C5_1 * s14i + _C5_2 * s23i
                b1t_r, b1t_i = -(s1 * d14i + s2 * d23i), s1 * d14r + s2 * d23r
                dst_r[o1] = a1r + b1t_r
                dst_i[o1] = a1i + b1t_i
                dst_r[o4] = a1r - b1t_r
                dst_i[o4] = a1i - b1t_i
                a2r = x0r + _C5_2 * s14r + _C5_1 * s23r
                a2i = x0i + _C5_2 * s14i + _C5_1 * s23i
                b2t_r, b2t_i = -(s2 * d14i - s1 * d23i), s2 * d14r - s1 * d23r
                dst_r[o2] = a2r + b2t_r
                dst_i[o2] = a2i + b2t_i
                dst_r[o3] = a2r - b2t_r
                dst_i[o3] = a2i - b2t_i


@lru_cache(maxsize=4)
def get_fft_row_sub(real_dtype_str: str = "<f8") -> Any:
    """Return a dtype-specialized 1D Stockham 2/3/4/5 FFT sub-``@kernel``."""
    dt = np.dtype(real_dtype_str)
    stage_sub = _fft_235_stage_sub.specialize(T_fft=dt)

    @kernel(non_polyhedral=True)
    def fft_235_row_sub_dt(
        n: np.int32, in_r: _V1, in_i: _V1, out_r: _V1, out_i: _V1,
        tmp_r: _V1, tmp_i: _V1, sign: np.int32,
    ) -> None:
        """Zero-malloc thread-safe 1D mixed-radix 2/3/4/5 Stockham FFT."""
        if n <= 0:
            return
        if n == 1:
            out_r[0] = in_r[0]
            out_i[0] = in_i[0]
            return
        for i in range(n):
            out_r[i] = in_r[i]
            out_i[i] = in_i[i]
        sgn = -1.0 if sign < 0 else 1.0
        s, m, use_tmp = 1, n, 0
        while m > 1:
            if (m % 4) == 0:
                r = 4
            elif (m % 2) == 0:
                r = 2
            elif (m % 3) == 0:
                r = 3
            elif (m % 5) == 0:
                r = 5
            else:
                break
            q = m // r
            if use_tmp == 0:
                stage_sub(r, s, q, sgn, out_r, out_i, tmp_r, tmp_i)
                use_tmp = 1
            else:
                stage_sub(r, s, q, sgn, tmp_r, tmp_i, out_r, out_i)
                use_tmp = 0
            s, m = s * r, q
        if use_tmp == 1:
            for i in range(n):
                out_r[i] = tmp_r[i]
                out_i[i] = tmp_i[i]

    return fft_235_row_sub_dt.specialize(T_fft=dt)


fft_235_row_sub = get_fft_row_sub("<f8")


@lru_cache(maxsize=4)
def get_fft_batch_kernel(real_dtype_str: str = "<f8") -> Any:
    """Return a dtype-specialized batch Stockham 2/3/4/5 FFT ``@kernel``."""
    dt = np.dtype(real_dtype_str)
    row_sub = get_fft_row_sub(dt.str)

    @kernel(non_polyhedral=True)
    def fft_235_batch_dt(
        in_r: _V2, in_i: _V2, out_r: _V2, out_i: _V2,
        tmp_r: _V2, tmp_i: _V2, sign: np.int32,
    ) -> None:
        """Batch 1D mixed-radix 2/3/4/5 Stockham FFT across ``n_batch`` rows."""
        for b in Fin[_n_batch_fft]:
            if _n_fft > 0:
                out_r[b, 0] = 0.0
                out_i[b, 0] = 0.0
                tmp_r[b, 0] = 0.0
                tmp_i[b, 0] = 0.0
            row_sub(
                _n_fft, in_r[b, :], in_i[b, :], out_r[b, :], out_i[b, :],
                tmp_r[b, :], tmp_i[b, :], sign,
            )

    return fft_235_batch_dt.specialize(T_fft=dt)


fft_235_batch_kernel = get_fft_batch_kernel("<f8")


def build_fft_batch_schedule(
    real_dtype: np.dtype[Any], *, openmp: bool = True
) -> Schedule:
    """Build checked Loopty :class:`~loopty.Schedule` for batch Stockham FFT."""
    sched = Schedule(get_fft_batch_kernel(np.dtype(real_dtype).str))
    if openmp:
        sched = sched.parallelize_disjoint(
            "b", waive_reason="Batch rows write disjoint [b, :] slices"
        )
    return sched
