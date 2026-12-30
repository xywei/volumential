# SPDX-License-Identifier: MIT
"""Checked Loopty LIR special-function kernels for 2D wideband Helmholtz FMM.

Replaces raw C99 Hankel/Bessel routines with ``verify_lir``-checked
``@kernel(non_polyhedral=True)`` sub-kernels and :func:`loopty.special.hankel_01`
for real positive arguments, complex upper half-plane Watson/power-series
:math:`H_0^{(1)}, H_1^{(1)}`, downward Miller :math:`J_n(z)/r_{\\mathrm{scale}}^n`,
and scaled :math:`r_{\\mathrm{scale}}^n H_n^{(1)}(z)`.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch
from loopty.special import hankel_01


_TWO_OVER_PI: float = 0.636619772367581343075535053490057448
_INV_SQRT2: float = 0.707106781186547524400844362104849039
_EULER_GAMMA: float = 0.577215664901532860606512090082402431

# Watson trapezoidal weights (h = 0.22, N = 29 -> U = 6.16, exp(-U^2) = 3e-17)
WATSON_U2: np.ndarray = np.array(
    [
        0.00000000000000000e00,
        4.83999999999999986e-02,
        1.93599999999999994e-01,
        4.35600000000000043e-01,
        7.74399999999999977e-01,
        1.21000000000000019e00,
        1.74240000000000017e00,
        2.37159999999999993e00,
        3.09759999999999991e00,
        3.92039999999999988e00,
        4.84000000000000075e00,
        5.85639999999999983e00,
        6.96960000000000068e00,
        8.17959999999999887e00,
        9.48639999999999972e00,
        1.08899999999999988e01,
        1.23903999999999996e01,
        1.39876000000000023e01,
        1.56815999999999995e01,
        1.74723999999999968e01,
        1.93600000000000030e01,
        2.13444000000000003e01,
        2.34255999999999993e01,
        2.56035999999999966e01,
        2.78784000000000027e01,
        3.02500000000000000e01,
        3.27183999999999955e01,
        3.52836000000000070e01,
        3.79455999999999989e01,
    ],
    dtype=np.float64,
)
WATSON_U2.setflags(write=False)

WATSON_WE: np.ndarray = np.array(
    [
        1.10000000000000001e-01,
        2.09605574156706415e-01,
        1.81277235332974712e-01,
        1.42312813447668551e-01,
        1.01415662966383394e-01,
        6.56034014745752181e-02,
        3.85219244850249359e-02,
        2.05328808756615640e-02,
        9.93463907146940016e-03,
        4.36329517658067077e-03,
        1.73955189135055564e-03,
        6.29535864801268326e-04,
        2.06806345279750969e-04,
        6.16690895312597747e-05,
        1.66928890830831077e-05,
        4.10162331293370698e-06,
        9.14829861542665546e-07,
        1.85218851005094693e-07,
        3.40400612928693727e-08,
        5.67878955958893393e-09,
        8.59966455538267007e-10,
        1.18213626683640307e-10,
        1.47507419512260377e-11,
        1.67078467826266039e-12,
        1.71785853321621344e-13,
        1.60329930108033236e-14,
        1.35832002751317254e-15,
        1.04459970568909666e-16,
        7.29219021026558863e-18,
    ],
    dtype=np.float64,
)
WATSON_WE.setflags(write=False)

ROKHLIN_BASE_DX: np.ndarray = np.array(
    [2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0], dtype=np.float64
)
ROKHLIN_BASE_DY: np.ndarray = np.array(
    [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64
)
ROKHLIN_BASE_DX.setflags(write=False)
ROKHLIN_BASE_DY.setflags(write=False)

# Checked loopty.special.hankel_01 sub-kernel for real positive arguments
_HANKEL01_BESSEL_PT = hankel_01(
    kind="bessel", parallel=False, name="wh2d_h01_bessel_pt"
)

_n_h, _n_j, _n_w = dims("n_h_2d n_j_2d n_w_2d")


@kernel(non_polyhedral=True)
def csqrt_principal_2d_sub(
    ar: Real,
    ai: Real,
    out2: Arr[Fin[2], Real],  # pyright: ignore
) -> None:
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
def hankel01_real_pt_2d_sub(
    x: Real,
    out4: Arr[Fin[4], Real],  # pyright: ignore
) -> None:
    """Evaluate real ``H_0^(1)(x), H_1^(1)(x)`` via ``loopty.special.hankel_01``."""
    x1 = local_scratch((1,), Real, init=None)
    j0 = local_scratch((1,), Real, init=None)
    j1 = local_scratch((1,), Real, init=None)
    y0 = local_scratch((1,), Real, init=None)
    y1 = local_scratch((1,), Real, init=None)
    x1[0] = x
    _HANKEL01_BESSEL_PT(x1, j0, j1, y0, y1, 1)  # pyright: ignore[reportCallIssue]
    out4[0] = j0[0]
    out4[1] = y0[0]
    out4[2] = j1[0]
    out4[3] = y1[0]


@kernel(non_polyhedral=True)
def hankel01_complex_pt_2d_sub(
    zr: Real,
    zi: Real,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    out4: Arr[Fin[4], Real],  # pyright: ignore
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
            # Exact complex power series for J_0, J_1, Y_0, Y_1
            wr = -0.25 * (zr * zr - zi * zi)
            wi = -0.5 * (zr * zi)
            j0r = 1.0
            j0i = 0.0
            tr = 1.0
            ti = 0.0
            s0r = 0.0
            s0i = 0.0
            j1_r = 1.0
            j1_i = 0.0
            t1r = 1.0
            t1i = 0.0
            s1r = 1.0
            s1i = 0.0
            hk = 0.0
            for k in range(1, 27):
                fk = float(k)
                inv_k2 = 1.0 / (fk * fk)
                ntr = (tr * wr - ti * wi) * inv_k2
                nti = (tr * wi + ti * wr) * inv_k2
                tr = ntr
                ti = nti
                hk = hk + 1.0 / fk
                j0r = j0r + tr
                j0i = j0i + ti
                s0r = s0r + hk * tr
                s0i = s0i + hk * ti

                inv_kk1 = 1.0 / (fk * (fk + 1.0))
                nt1r = (t1r * wr - t1i * wi) * inv_kk1
                nt1i = (t1r * wi + t1i * wr) * inv_kk1
                t1r = nt1r
                t1i = nt1i
                j1_r = j1_r + t1r
                j1_i = j1_i + t1i
                hk_pair = 2.0 * hk + 1.0 / (fk + 1.0)
                s1r = s1r + hk_pair * t1r
                s1i = s1i + hk_pair * t1i
                if abs(tr) + abs(ti) < 1e-18 * (abs(j0r) + abs(j0i) + 1e-30):
                    break

            hz_r = 0.5 * zr
            hz_i = 0.5 * zi
            j1r = hz_r * j1_r - hz_i * j1_i
            j1i = hz_r * j1_i + hz_i * j1_r
            s1r_s = hz_r * s1r - hz_i * s1i
            s1i_s = hz_r * s1i + hz_i * s1r

            lr = math.log(0.5 * zabs) + _EULER_GAMMA
            li = math.atan2(zi, zr)

            y0r = _TWO_OVER_PI * ((lr * j0r - li * j0i) - s0r)
            y0i = _TWO_OVER_PI * ((lr * j0i + li * j0r) - s0i)

            inv_z2 = 1.0 / (zr * zr + zi * zi)
            izr = zr * inv_z2
            izi = -zi * inv_z2
            y1r = _TWO_OVER_PI * ((lr * j1r - li * j1i) - izr - 0.5 * s1r_s)
            y1i = _TWO_OVER_PI * ((lr * j1i + li * j1r) - izi - 0.5 * s1i_s)

            out4[0] = j0r - y0i
            out4[1] = j0i + y0r
            out4[2] = j1r - y1i
            out4[3] = j1i + y1r
        else:
            # Watson's integral for |z| >= 5.5, Im(z) >= 0
            inv_2z2 = 0.5 / (zr * zr + zi * zi)
            iz2_r = zi * inv_2z2
            iz2_i = zr * inv_2z2

            i0r = 0.0
            i0i = 0.0
            i1r = 0.0
            i1i = 0.0
            sq_buf = local_scratch((2,), Real, init=None)
            for j in range(29):
                u2 = watson_u2[j]
                we = watson_we[j]
                csqrt_principal_2d_sub(1.0 + u2 * iz2_r, u2 * iz2_i, sq_buf)
                fr = sq_buf[0]
                fi = sq_buf[1]
                inv_f2 = 1.0 / (fr * fr + fi * fi)
                i0r = i0r + we * fr * inv_f2
                i0i = i0i - we * fi * inv_f2
                weu2 = we * u2
                i1r = i1r + weu2 * fr
                i1i = i1i + weu2 * fi

            two_over_z_r = 4.0 * zr * inv_2z2
            two_over_z_i = -4.0 * zi * inv_2z2
            csqrt_principal_2d_sub(two_over_z_r, two_over_z_i, sq_buf)
            sr = sq_buf[0]
            si = sq_buf[1]

            damp = math.exp(-zi) * _INV_SQRT2
            cz = math.cos(zr)
            sz = math.sin(zr)
            er = damp * (cz + sz)
            ei = damp * (sz - cz)

            pr = sr * er - si * ei
            pi_v = sr * ei + si * er

            out4[0] = _TWO_OVER_PI * (pr * i0r - pi_v * i0i)
            out4[1] = _TWO_OVER_PI * (pr * i0i + pi_v * i0r)
            p1r = 2.0 * _TWO_OVER_PI * pi_v
            p1i = -2.0 * _TWO_OVER_PI * pr
            out4[2] = p1r * i1r - p1i * i1i
            out4[3] = p1r * i1i + p1i * i1r


@kernel(non_polyhedral=True)
def miller_start_order_2d_fn(p: Int, zabs: Real) -> Int:
    """Compute even Miller downward-recurrence start order ``M(p, |z|)``."""
    iz = int(math.ceil(zabs))  # noqa: RUF046
    n0 = p if p > iz else iz
    delta = int(  # noqa: RUF046
        math.ceil(12.5 * ((float(n0) + 1.0) ** (1.0 / 3.0)) + 26.0)
    )
    delta = max(delta, 34)
    m_ord = n0 + delta
    if (m_ord % 2) != 0:
        m_ord = m_ord + 1
    return m_ord


@kernel(non_polyhedral=True)
def bessel_jn_scaled_real_2d_sub(
    p: Int,
    x: Real,
    rscale: Real,
    jout: Arr[Fin[_n_j], Real],  # pyright: ignore
    work: Arr[Fin[_n_w], Real],  # pyright: ignore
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
        inv_x = 1.0 / x
        rs2 = rscale * rscale
        two_rs_inv_x = 2.0 * rscale * inv_x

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

        inv_norm = 0.0
        if rscale == 1.0 and x >= 10.0:
            h4 = local_scratch((4,), Real, init=None)
            hankel01_real_pt_2d_sub(x, h4)
            w0 = work[0]
            w1 = work[1]
            inv_norm = (h4[0] * w0 + h4[2] * w1) / (w0 * w0 + w1 * w1)
        else:
            norm = work[0]
            rs_pow = rs2
            k = 2
            while k <= hi_nz:
                norm = norm + 2.0 * rs_pow * work[k]
                rs_pow = rs_pow * rs2
                if rs_pow < 1e-300:
                    break
                k = k + 2
            inv_norm = 1.0 / norm

        for n2 in range(p + 1):
            jout[n2] = work[n2] * inv_norm


@kernel(non_polyhedral=True)
def bessel_jn_scaled_complex_2d_sub(
    p: Int,
    zr: Real,
    zi: Real,
    rscale: Real,
    jr: Arr[Fin[_n_j], Real],  # pyright: ignore
    ji: Arr[Fin[_n_j], Real],  # pyright: ignore
    wr: Arr[Fin[_n_w], Real],  # pyright: ignore
    wi: Arr[Fin[_n_w], Real],  # pyright: ignore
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
                inv_n = 1.0 / float(n)
                pr = jr[n - 1]
                pi_v = ji[n - 1]
                jr[n] = (pr * rr - pi_v * ri) * inv_n
                ji[n] = (pr * ri + pi_v * rr) * inv_n
        else:
            m_ord = miller_start_order_2d_fn(p, zabs)
            inv_z2 = 1.0 / (zr * zr + zi * zi)
            inv_zr = zr * inv_z2
            inv_zi = -zi * inv_z2
            two_rs = 2.0 * rscale
            rs2 = rscale * rscale

            wr[m_ord + 1] = 0.0
            wi[m_ord + 1] = 0.0
            wr[m_ord] = 1.0
            wi[m_ord] = 0.0
            hi_nz = m_ord
            n = m_ord
            while n >= 1:
                c = float(n) * two_rs
                ar = c * inv_zr
                ai = c * inv_zi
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

            nr = wr[0]
            ni = wi[0]
            pr = 0.0
            pi_v = -rscale
            for k in range(1, hi_nz + 1):
                nr = nr + 2.0 * (pr * wr[k] - pi_v * wi[k])
                ni = ni + 2.0 * (pr * wi[k] + pi_v * wr[k])
                npr = pi_v * rscale
                npi = -pr * rscale
                pr = npr
                pi_v = npi
                if abs(pr) + abs(pi_v) < 1e-300:
                    break

            eg = math.exp(zi)
            tr = eg * math.cos(zr)
            ti = -eg * math.sin(zr)
            inv_n2 = 1.0 / (nr * nr + ni * ni)
            sr = (tr * nr + ti * ni) * inv_n2
            si = (ti * nr - tr * ni) * inv_n2
            for n2 in range(p + 1):
                jr[n2] = wr[n2] * sr - wi[n2] * si
                ji[n2] = wr[n2] * si + wi[n2] * sr


@kernel(non_polyhedral=True)
def hankel_hn_scaled_2d_sub(
    p: Int,
    zr: Real,
    zi: Real,
    rscale: Real,
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    hr: Arr[Fin[_n_h], Real],  # pyright: ignore
    hi: Arr[Fin[_n_h], Real],  # pyright: ignore
    work: Arr[Fin[_n_w], Real],  # pyright: ignore
) -> None:
    """Compute ``(hr[n], hi[n]) = rscale^n * H_n^(1)(z)`` for ``n = 0..p``."""
    h4 = local_scratch((4,), Real, init=None)
    hankel01_complex_pt_2d_sub(zr, zi, watson_u2, watson_we, h4)
    hr[0] = h4[0]
    hi[0] = h4[1]
    if p > 0:
        if zi == 0.0 and zr > 0.0:
            rs2 = rscale * rscale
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
            rs2 = rscale * rscale
            for n in range(1, p):
                ar = float(n) * two_rs_iz_r
                ai = float(n) * two_rs_iz_i
                hr[n + 1] = (ar * hr[n] - ai * hi[n]) - rs2 * hr[n - 1]
                hi[n + 1] = (ar * hi[n] + ai * hr[n]) - rs2 * hi[n - 1]


@kernel(non_polyhedral=True)
def hankel01_batch_2d_kernel(
    zr: Arr[Fin[_n_h], Real],  # pyright: ignore
    zi: Arr[Fin[_n_h], Real],  # pyright: ignore
    watson_u2: Arr[Fin[29], Real],  # pyright: ignore
    watson_we: Arr[Fin[29], Real],  # pyright: ignore
    h0r: Arr[Fin[_n_h], Real],  # pyright: ignore
    h0i: Arr[Fin[_n_h], Real],  # pyright: ignore
    h1r: Arr[Fin[_n_h], Real],  # pyright: ignore
    h1i: Arr[Fin[_n_h], Real],  # pyright: ignore
) -> None:
    """Batch-evaluate ``H_0^(1)(z), H_1^(1)(z)`` for real and complex ``z``."""
    for i in Fin[_n_h]:
        h4 = local_scratch((4,), Real, init=None)
        hankel01_complex_pt_2d_sub(zr[i], zi[i], watson_u2, watson_we, h4)
        h0r[i] = h4[0]
        h0i[i] = h4[1]
        h1r[i] = h4[2]
        h1i[i] = h4[3]
