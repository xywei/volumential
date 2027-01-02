# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Checked Loopty LIR special-function kernels for 2D wideband Helmholtz FMM."""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch
from loopty.special import hankel_01


_TWO_OVER_PI: float = 0.636619772367581343075535053490057448
_INV_SQRT2: float = 0.707106781186547524400844362104849039
_EULER_GAMMA: float = 0.577215664901532860606512090082402431

# Watson trapezoidal rule (h = 0.22, N = 29 -> U = 6.16, exp(-U^2) = 3e-17)
WATSON_U2: np.ndarray = (0.22 * np.arange(29, dtype=np.float64)) ** 2
WATSON_WE: np.ndarray = 0.22 * np.exp(-WATSON_U2)
WATSON_WE[0] *= 0.5
WATSON_U2.setflags(write=False)
WATSON_WE.setflags(write=False)

ROKHLIN_BASE_DX: np.ndarray = np.array(
    [2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float64
)
ROKHLIN_BASE_DY: np.ndarray = np.array(
    [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64
)
ROKHLIN_BASE_DX.setflags(write=False)
ROKHLIN_BASE_DY.setflags(write=False)

_HANKEL01_BESSEL_PT = hankel_01(
    kind="bessel", parallel=False, name="wh2d_h01_bessel_pt"
)
_n_h, _n_j, _n_w = dims("n_h_2d n_j_2d n_w_2d")

_A, _F, _R = Arr, Fin, Real
_A29, _Ah = _A[_F[29], _R], _A[_F[_n_h], _R]
_Aj, _Aw = _A[_F[_n_j], _R], _A[_F[_n_w], _R]


@kernel(non_polyhedral=True)
def csqrt_principal_2d_sub(ar: _R, ai: _R, out2: _A[_F[2], _R]) -> None:
    """Compute principal complex square root with non-negative real part."""
    mag = math.hypot(ar, ai)
    if mag == 0.0:
        out2[0] = 0.0
        out2[1] = 0.0
    elif ar >= 0.0:
        u = math.sqrt(0.5 * (mag + ar))
        out2[0] = u
        out2[1] = (0.5 * ai / u) if u > 0.0 else 0.0
    else:
        v = math.sqrt(0.5 * (mag - ar))
        if ai < 0.0:
            v = -v
        out2[0] = (0.5 * ai / v) if v != 0.0 else 0.0
        out2[1] = v


@kernel(non_polyhedral=True)
def hankel01_real_pt_2d_sub(x: _R, out4: _A[_F[4], _R]) -> None:
    """Evaluate real ``H_0^(1)(x), H_1^(1)(x)`` via ``loopty.special.hankel_01``."""
    x1 = local_scratch((1,), _R, init=None)
    j0 = local_scratch((1,), _R, init=None)
    j1 = local_scratch((1,), _R, init=None)
    y0 = local_scratch((1,), _R, init=None)
    y1 = local_scratch((1,), _R, init=None)
    x1[0] = x
    _HANKEL01_BESSEL_PT(x1, j0, j1, y0, y1, 1)  # pyright: ignore[reportCallIssue]
    out4[0] = j0[0]
    out4[1] = y0[0]
    out4[2] = j1[0]
    out4[3] = y1[0]


@kernel(non_polyhedral=True)
def hankel01_complex_pt_2d_sub(
    zr: _R, zi: _R, watson_u2: _A29, watson_we: _A29, out4: _A[_F[4], _R]
) -> None:
    """Evaluate ``H_0^(1)(z), H_1^(1)(z)`` for real or upper-half-plane ``z``."""
    if zi == 0.0 and zr > 0.0:
        hankel01_real_pt_2d_sub(zr, out4)
    elif zi > 700.0:
        out4[0] = 0.0
        out4[1] = 0.0
        out4[2] = 0.0
        out4[3] = 0.0
    else:
        zabs = math.hypot(zr, zi)
        if zabs < 5.5:
            wr, wi = -0.25 * (zr * zr - zi * zi), -0.5 * (zr * zi)
            j0r, j0i, tr, ti, s0r, s0i = 1.0, 0.0, 1.0, 0.0, 0.0, 0.0
            j1_r, j1_i, t1r, t1i, s1r, s1i, hk = 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0
            for k in range(1, 27):
                fk = float(k)
                inv_k2, inv_kk1 = 1.0 / (fk * fk), 1.0 / (fk * (fk + 1.0))
                ntr = (tr * wr - ti * wi) * inv_k2
                ti = (tr * wi + ti * wr) * inv_k2
                tr = ntr
                hk = hk + 1.0 / fk
                j0r, j0i, s0r, s0i = j0r + tr, j0i + ti, s0r + hk * tr, s0i + hk * ti
                nt1r = (t1r * wr - t1i * wi) * inv_kk1
                t1i = (t1r * wi + t1i * wr) * inv_kk1
                t1r = nt1r
                j1_r, j1_i = j1_r + t1r, j1_i + t1i
                hk_pair = 2.0 * hk + 1.0 / (fk + 1.0)
                s1r, s1i = s1r + hk_pair * t1r, s1i + hk_pair * t1i
                if abs(tr) + abs(ti) < 1e-18 * (abs(j0r) + abs(j0i) + 1e-30):
                    break
            hz_r, hz_i = 0.5 * zr, 0.5 * zi
            j1r, j1i = hz_r * j1_r - hz_i * j1_i, hz_r * j1_i + hz_i * j1_r
            s1r_s, s1i_s = hz_r * s1r - hz_i * s1i, hz_r * s1i + hz_i * s1r
            lr, li = math.log(0.5 * zabs) + _EULER_GAMMA, math.atan2(zi, zr)
            y0r = _TWO_OVER_PI * ((lr * j0r - li * j0i) - s0r)
            y0i = _TWO_OVER_PI * ((lr * j0i + li * j0r) - s0i)
            inv_z2 = 1.0 / (zr * zr + zi * zi)
            izr, izi = zr * inv_z2, -zi * inv_z2
            y1r = _TWO_OVER_PI * ((lr * j1r - li * j1i) - izr - 0.5 * s1r_s)
            y1i = _TWO_OVER_PI * ((lr * j1i + li * j1r) - izi - 0.5 * s1i_s)
            out4[0] = j0r - y0i
            out4[1] = j0i + y0r
            out4[2] = j1r - y1i
            out4[3] = j1i + y1r
        else:
            inv_2z2 = 0.5 / (zr * zr + zi * zi)
            iz2_r, iz2_i = zi * inv_2z2, zr * inv_2z2
            i0r, i0i, i1r, i1i = 0.0, 0.0, 0.0, 0.0
            sq_buf = local_scratch((2,), _R, init=None)
            for j in range(29):
                u2, we = watson_u2[j], watson_we[j]
                csqrt_principal_2d_sub(1.0 + u2 * iz2_r, u2 * iz2_i, sq_buf)
                fr, fi = sq_buf[0], sq_buf[1]
                inv_f2, weu2 = 1.0 / (fr * fr + fi * fi), we * u2
                i0r, i0i = i0r + we * fr * inv_f2, i0i - we * fi * inv_f2
                i1r, i1i = i1r + weu2 * fr, i1i + weu2 * fi
            csqrt_principal_2d_sub(4.0 * zr * inv_2z2, -4.0 * zi * inv_2z2, sq_buf)
            sr, si = sq_buf[0], sq_buf[1]
            damp, cz, sz = math.exp(-zi) * _INV_SQRT2, math.cos(zr), math.sin(zr)
            er, ei = damp * (cz + sz), damp * (sz - cz)
            pr, pi_v = sr * er - si * ei, sr * ei + si * er
            out4[0] = _TWO_OVER_PI * (pr * i0r - pi_v * i0i)
            out4[1] = _TWO_OVER_PI * (pr * i0i + pi_v * i0r)
            p1r, p1i = 2.0 * _TWO_OVER_PI * pi_v, -2.0 * _TWO_OVER_PI * pr
            out4[2] = p1r * i1r - p1i * i1i
            out4[3] = p1r * i1i + p1i * i1r


@kernel(non_polyhedral=True)
def miller_start_order_2d_fn(p: Int, zabs: _R) -> Int:
    """Compute even Miller downward-recurrence start order ``M(p, |z|)``."""
    iz = int(math.ceil(zabs))  # noqa: RUF046
    n0 = p if p > iz else iz
    delta = max(
        int(math.ceil(12.5 * ((float(n0) + 1.0) ** (1.0 / 3.0)) + 26.0)),  # noqa: RUF046
        34,
    )
    m_ord = n0 + delta
    return m_ord + (m_ord % 2)


@kernel(non_polyhedral=True)
def bessel_jn_scaled_real_2d_sub(
    p: Int, x: _R, rscale: _R, jout: _Aj, work: _Aw
) -> None:
    """Compute ``jout[n] = J_n(x) / rscale^n`` for ``n = 0..p`` (real ``x >= 0``)."""
    if x == 0.0:
        jout[0] = 1.0
        for n in range(1, p + 1):
            jout[n] = 0.0
    elif x < 1e-300:
        r = x / (2.0 * rscale)
        jout[0] = 1.0
        for n in range(1, p + 1):
            jout[n] = jout[n - 1] * r / float(n)
    else:
        m_ord = miller_start_order_2d_fn(p, x)
        rs2, two_rs_inv_x = rscale * rscale, 2.0 * rscale / x
        work[m_ord + 1] = 0.0
        work[m_ord] = 1.0
        hi_nz = m_ord
        n = m_ord
        while n >= 1:
            v = (float(n) * two_rs_inv_x) * work[n] - rs2 * work[n + 1]
            work[n - 1] = v
            av = abs(v)
            if av > 1e100:
                sc = 1.0 / av
                for k in range(n - 1, hi_nz + 1):
                    work[k] = work[k] * sc
                while hi_nz > n and work[hi_nz] == 0.0:
                    hi_nz = hi_nz - 1
            n = n - 1
        if rscale == 1.0 and x >= 10.0:
            h4 = local_scratch((4,), _R, init=None)
            hankel01_real_pt_2d_sub(x, h4)
            w0, w1 = work[0], work[1]
            inv_norm = (h4[0] * w0 + h4[2] * w1) / (w0 * w0 + w1 * w1)
        else:
            norm, rs_pow, k = work[0], rs2, 2
            while k <= hi_nz:
                norm, rs_pow = norm + 2.0 * rs_pow * work[k], rs_pow * rs2
                if rs_pow < 1e-300:
                    break
                k = k + 2
            inv_norm = 1.0 / norm
        for n2 in range(p + 1):
            jout[n2] = work[n2] * inv_norm


@kernel(non_polyhedral=True)
def bessel_jn_scaled_complex_2d_sub(
    p: Int, zr: _R, zi: _R, rscale: _R, jr: _Aj, ji: _Aj, wr: _Aw, wi: _Aw
) -> None:
    """Compute ``J_n(z) / rscale^n`` for ``n = 0..p`` (complex ``Im(z) >= 0``)."""
    if zi == 0.0 and zr >= 0.0:
        bessel_jn_scaled_real_2d_sub(p, zr, rscale, jr, wr)
        for n in range(p + 1):
            ji[n] = 0.0
    else:
        zabs = math.hypot(zr, zi)
        if zabs == 0.0:
            jr[0] = 1.0
            ji[0] = 0.0
            for n in range(1, p + 1):
                jr[n] = 0.0
                ji[n] = 0.0
        elif zabs < 1e-300:
            rr = zr / (2.0 * rscale)
            ri = zi / (2.0 * rscale)
            jr[0] = 1.0
            ji[0] = 0.0
            for n in range(1, p + 1):
                inv_n, pr, pi_v = 1.0 / float(n), jr[n - 1], ji[n - 1]
                jr[n] = (pr * rr - pi_v * ri) * inv_n
                ji[n] = (pr * ri + pi_v * rr) * inv_n
        else:
            m_ord = miller_start_order_2d_fn(p, zabs)
            inv_z2 = 1.0 / (zr * zr + zi * zi)
            inv_zr, inv_zi = zr * inv_z2, -zi * inv_z2
            two_rs, rs2 = 2.0 * rscale, rscale * rscale
            wr[m_ord + 1] = 0.0
            wi[m_ord + 1] = 0.0
            wr[m_ord] = 1.0
            wi[m_ord] = 0.0
            hi_nz, n = m_ord, m_ord
            while n >= 1:
                c = float(n) * two_rs
                ar, ai = c * inv_zr, c * inv_zi
                vr = (ar * wr[n] - ai * wi[n]) - rs2 * wr[n + 1]
                vi = (ar * wi[n] + ai * wr[n]) - rs2 * wi[n + 1]
                wr[n - 1] = vr
                wi[n - 1] = vi
                av = abs(vr) + abs(vi)
                if av > 1e100:
                    sc = 1.0 / av
                    for k in range(n - 1, hi_nz + 1):
                        wr[k] = wr[k] * sc
                        wi[k] = wi[k] * sc
                    while hi_nz > n and wr[hi_nz] == 0.0 and wi[hi_nz] == 0.0:
                        hi_nz = hi_nz - 1
                n = n - 1
            nr, ni, pr, pi_v = wr[0], wi[0], 0.0, -rscale
            for k in range(1, hi_nz + 1):
                nr = nr + 2.0 * (pr * wr[k] - pi_v * wi[k])
                ni = ni + 2.0 * (pr * wi[k] + pi_v * wr[k])
                npr = pi_v * rscale
                pi_v = -pr * rscale
                pr = npr
                if abs(pr) + abs(pi_v) < 1e-300:
                    break
            eg = math.exp(zi)
            tr, ti = eg * math.cos(zr), -eg * math.sin(zr)
            inv_n2 = 1.0 / (nr * nr + ni * ni)
            sr, si = (tr * nr + ti * ni) * inv_n2, (ti * nr - tr * ni) * inv_n2
            for n2 in range(p + 1):
                jr[n2] = wr[n2] * sr - wi[n2] * si
                ji[n2] = wr[n2] * si + wi[n2] * sr


@kernel(non_polyhedral=True)
def hankel_hn_scaled_2d_sub(
    p: Int, zr: _R, zi: _R, rscale: _R, watson_u2: _A29, watson_we: _A29,
    hr: _Ah, hi: _Ah, work: _Aw,
) -> None:
    """Compute ``(hr[n], hi[n]) = rscale^n * H_n^(1)(z)`` for ``n = 0..p``."""
    h4 = local_scratch((4,), _R, init=None)
    hankel01_complex_pt_2d_sub(zr, zi, watson_u2, watson_we, h4)
    hr[0] = h4[0]
    hi[0] = h4[1]
    if p > 0:
        rs2 = rscale * rscale
        if zi == 0.0 and zr > 0.0:
            two_rs_inv_x = 2.0 * rscale / zr
            hi[1] = rscale * h4[3]
            for n in range(1, p):
                hi[n + 1] = (float(n) * two_rs_inv_x) * hi[n] - rs2 * hi[n - 1]
            bessel_jn_scaled_real_2d_sub(p, zr, 1.0, hr, work)
            rp = 1.0
            for n2 in range(p + 1):
                hr[n2] = hr[n2] * rp
                rp = rp * rscale
        else:
            hr[1] = rscale * h4[2]
            hi[1] = rscale * h4[3]
            inv_z2 = 1.0 / (zr * zr + zi * zi)
            two_rs_iz_r = 2.0 * rscale * zr * inv_z2
            two_rs_iz_i = -2.0 * rscale * zi * inv_z2
            for n in range(1, p):
                ar, ai = float(n) * two_rs_iz_r, float(n) * two_rs_iz_i
                hr[n + 1] = (ar * hr[n] - ai * hi[n]) - rs2 * hr[n - 1]
                hi[n + 1] = (ar * hi[n] + ai * hr[n]) - rs2 * hi[n - 1]


@kernel(non_polyhedral=True)
def hankel01_batch_2d_kernel(
    zr: _Ah, zi: _Ah, watson_u2: _A29, watson_we: _A29,
    h0r: _Ah, h0i: _Ah, h1r: _Ah, h1i: _Ah,
) -> None:
    """Batch-evaluate ``H_0^(1)(z), H_1^(1)(z)`` for real and complex ``z``."""
    for i in Fin[_n_h]:
        h4 = local_scratch((4,), _R, init=None)
        hankel01_complex_pt_2d_sub(zr[i], zi[i], watson_u2, watson_we, h4)
        h0r[i] = h4[0]
        h0i[i] = h4[1]
        h1r[i] = h4[2]
        h1i[i] = h4[3]
