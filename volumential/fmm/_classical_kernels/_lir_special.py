# SPDX-License-Identifier: MIT
# ruff: noqa: E501
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Idiomatic Loopty LIR special-function sub-kernels for 2D/3D classical FMM.

Replaces the legacy ``_ext_c_special_fn.py`` raw C99 string with checked
``@kernel(non_polyhedral=True)`` LIR sub-kernels (Bessel ``K0/K1``, Hankel
``H0^(1)/H1^(1)``, scaled 2D ``I/K/J/H``, reduced 3D spherical ``i/k/j/h``,
real Schmidt solid harmonics, and 2-nnz CSR differentiation).
"""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch


(
    _n_ws_cl, _n_sh1_cl, _n_nnz_cl, _n_nnzy_cl, _n_nnzz_cl, _n_ab_cl, _n_pm_cl,
) = dims("n_ws_cl n_sh1_cl n_nnz_cl n_nnzy_cl n_nnzz_cl n_ab_cl n_pm_cl")

BESSEL_K_TABLE: np.ndarray = np.array(
    [
        # [0..16] K0_LO (2 < x <= 8 Chebyshev Clenshaw)
        1.21178026048336029e+00, -2.23565260569979912e-02, 7.73418115469336242e-04,
        -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
        2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
        -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
        9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
        5.32253979452648559e-16, 6.77562581205058730e-16,
        # [17..33] K0_HI (x > 8 Chebyshev Clenshaw)
        1.24399065086846194e+00, -9.17485269102552917e-03, 1.44455093177430681e-04,
        -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
        4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
        -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
        3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
        9.11035952560054845e-16, 5.11029127511285249e-16,
        # [34..50] K1_LO (2 < x <= 8 Chebyshev Clenshaw)
        1.38721567034869420e+00, 7.57198995319939422e-02, -1.44105155647541506e-03,
        6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
        -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
        4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
        -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
        1.25063358362186741e-15, 3.86945377700238388e-16,
        # [51..67] K1_HI (x > 8 Chebyshev Clenshaw)
        1.28189654171869516e+00, 2.83288781304973890e-02, -2.47537067390524840e-04,
        5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
        -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
        2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
        -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
        8.78382334188726827e-16, 4.55517976280027422e-16,
    ],
    dtype=np.float64,
)
BESSEL_K_TABLE.setflags(write=False)

HANKEL_S2_TABLE: np.ndarray = np.array(
    [
        1.55033838013672105e-04, 4.28225240807438880e-03, 2.56296142551324553e-02,
        8.71928813879458836e-02, 2.20313989892874373e-01, 4.62747139562180332e-01,
        8.56294695852853116e-01, 1.44413377250267660e+00, 2.26797078663298368e+00,
        3.36517089381337575e+00, 4.76601159696936794e+00, 6.49120485602404163e+00,
        8.54981993335039903e+00, 1.09377205679742477e+01, 1.36366057722919241e+01,
        1.66137147578860578e+01, 1.98222246101477602e+01, 2.32023358853342216e+01,
        2.66830079166141658e+01, 3.01842739053916738e+01, 3.36200373804070551e+01,
        3.69012277185208220e+01, 3.99391743145039655e+01, 4.26490475960382298e+01,
        4.49532111746024228e+01, 4.67843343650731001e+01, 4.80881373555808409e+01,
        4.88258374149617822e+01,
    ],
    dtype=np.float64,
)
HANKEL_S2_TABLE.setflags(write=False)

HANKEL_WS_TABLE: np.ndarray = np.array(
    [
        3.19300384556674352e-02, 7.36463456171695396e-02, 1.12241119365467240e-01,
        1.42016553383304045e-01, 1.54737789106630108e-01, 1.43824403969025849e-01,
        1.10966469800132861e-01, 6.86372467999949165e-02, 3.28165996488834974e-02,
        1.17234127442774529e-02, 3.04296112993053623e-03, 5.62999331549861792e-04,
        7.36550764793106490e-05, 6.84627935632562241e-06, 4.60620926605125766e-07,
        2.31791582137979610e-08, 9.13943949046350366e-10, 2.99572883581621846e-11,
        8.75479752500078356e-13, 2.46715922743036143e-14, 7.29025077047311710e-16,
        2.46079965727367346e-17, 1.03142604929997742e-18, 5.79470735517306692e-20,
        4.64809289147657931e-21, 5.53483316995751383e-22, 9.65157659911883849e-23,
        1.99285182322151276e-23,
    ],
    dtype=np.float64,
)
HANKEL_WS_TABLE.setflags(write=False)


@kernel(non_polyhedral=True)
def _cl_bessel_k01_sub(x: Real, k_tbl: Arr[Fin[68], Real], out: Arr[Fin[2], Real]) -> None:
    """Evaluate modified Bessel ``(K0(x), K1(x))`` to ~1e-15 for ``x > 0``."""
    if x <= 2.0:
        lx = math.log(0.5 * x) + 0.57721566490153286061
        y = 0.25 * x * x
        term, i0, k0_s, i1, k1_s, hk = 1.0, 1.0, 0.0, 1.0, 1.0, 0.0
        for k in range(1, 15):
            inv_k = 1.0 / float(k)
            hk += inv_k
            term_i0 = term * y * inv_k * inv_k
            i0 += term_i0
            k0_s += term_i0 * hk
            inv_kp1 = 1.0 / float(k + 1)
            term_i1 = term_i0 * inv_kp1
            i1 += term_i1
            k1_s += term_i1 * (2.0 * hk + inv_kp1)
            term = term_i0
            if term_i0 < 1.0e-18:
                break
        out[0] = -lx * i0 + k0_s
        out[1] = 1.0 / x + (0.5 * x) * (lx * i1 - 0.5 * k1_s)
    elif x > 700.0:
        out[0] = 0.0
        out[1] = 0.0
    else:
        sc = math.exp(-x) / math.sqrt(x)
        inv_x2 = 2.0 / x
        is_lo = x <= 8.0
        u = (inv_x2 - 0.625) * (1.0 / 0.375) if is_lo else (inv_x2 - 0.125) * 8.0
        o0 = 0 if is_lo else 17
        o1 = 34 if is_lo else 51
        b1, b2, c1, c2 = 0.0, 0.0, 0.0, 0.0
        for k in range(16, 0, -1):
            b0 = 2.0 * u * b1 - b2 + k_tbl[o0 + k]
            b2, b1 = b1, b0
            c0 = 2.0 * u * c1 - c2 + k_tbl[o1 + k]
            c2, c1 = c1, c0
        out[0] = sc * (u * b1 - b2 + k_tbl[o0])
        out[1] = sc * (u * c1 - c2 + k_tbl[o1])


@kernel(non_polyhedral=True)
def _cl_csqrt_sub(xr: Real, xi: Real, out: Arr[Fin[2], Real]) -> None:
    """Principal complex square root ``sqrt(xr + i*xi)`` into ``out[0..1]``."""
    r = math.sqrt(xr * xr + xi * xi)
    if r == 0.0:
        out[0] = 0.0
        out[1] = 0.0
    elif xr >= 0.0:
        u = math.sqrt(0.5 * (r + xr))
        out[0] = u
        out[1] = (0.5 * xi / u) if u > 0.0 else 0.0
    else:
        v = math.sqrt(0.5 * (r - xr))
        if xi < 0.0:
            v = -v
        out[0] = (0.5 * xi / v) if v != 0.0 else 0.0
        out[1] = v


@kernel(non_polyhedral=True)
def _cl_hankel1_01_sub(
    zr: Real, zi: Real, h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real], out: Arr[Fin[4], Real],
) -> None:
    """Evaluate complex Hankel ``H0^(1)(z), H1^(1)(z)`` for ``Im(z) >= 0``."""
    zabs = math.sqrt(zr * zr + zi * zi)
    if zabs <= 6.0:
        two_over_pi = 0.63661977236758134308
        gamma = 0.57721566490153286061
        yr, yi = -0.25 * (zr * zr - zi * zi), -0.5 * zr * zi
        tr, ti = 1.0, 0.0
        j0r, j0i, s0r, s0i = 1.0, 0.0, 0.0, 0.0
        j1r, j1i, s1r, s1i = 1.0, 0.0, 1.0, 0.0
        hk = 0.0
        for k in range(1, 27):
            inv_k = 1.0 / float(k)
            hk += inv_k
            nr = (tr * yr - ti * yi) * (inv_k * inv_k)
            ni = (tr * yi + ti * yr) * (inv_k * inv_k)
            j0r += nr
            j0i += ni
            s0r += nr * hk
            s0i += ni * hk
            inv_kp1 = 1.0 / float(k + 1)
            n1r, n1i = nr * inv_kp1, ni * inv_kp1
            j1r += n1r
            j1i += n1i
            h_sum = 2.0 * hk + inv_kp1
            s1r += n1r * h_sum
            s1i += n1i * h_sum
            tr, ti = nr, ni
            if abs(tr) + abs(ti) < 1.0e-18:
                break
        j1fr, j1fi = 0.5 * (zr * j1r - zi * j1i), 0.5 * (zr * j1i + zi * j1r)
        lr = math.log(0.5 * zabs) + gamma
        li = math.atan2(zi, zr)
        y0r = two_over_pi * (lr * j0r - li * j0i - s0r)
        y0i = two_over_pi * (lr * j0i + li * j0r - s0i)
        inv_z2 = 1.0 / (zr * zr + zi * zi)
        izr, izi = zr * inv_z2, -zi * inv_z2
        q1r, q1i = 0.25 * (zr * s1r - zi * s1i), 0.25 * (zr * s1i + zi * s1r)
        y1r = two_over_pi * (-izr + lr * j1fr - li * j1fi - q1r)
        y1i = two_over_pi * (-izi + lr * j1fi + li * j1fr - q1i)
        out[0] = j0r - y0i
        out[1] = j0i + y0r
        out[2] = j1fr - y1i
        out[3] = j1fi + y1r
    elif zi > 700.0:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        out[3] = 0.0
    else:
        pi_4 = 0.78539816339744830962
        two_over_pi = 0.63661977236758134308
        c0 = 1.12837916709551257390
        c1 = 2.25675833419102514780
        inv_z2 = 1.0 / (zr * zr + zi * zi)
        iz2r, iz2i = 0.5 * zi * inv_z2, 0.5 * zr * inv_z2
        sum0r, sum0i, sum1r, sum1i = 0.0, 0.0, 0.0, 0.0
        sq = local_scratch((Fin[2],), dtype=Real)
        for q in range(28):
            s2, ws = h_s2[q], h_ws[q]
            _cl_csqrt_sub(1.0 + s2 * iz2r, s2 * iz2i, sq)
            inv_sm2 = 1.0 / (sq[0] * sq[0] + sq[1] * sq[1])
            sum0r += ws * (sq[0] * inv_sm2)
            sum0i += ws * (-sq[1] * inv_sm2)
            ws2 = ws * s2
            sum1r += ws2 * sq[0]
            sum1i += ws2 * sq[1]
        _cl_csqrt_sub(two_over_pi * zr * inv_z2, -two_over_pi * zi * inv_z2, sq)
        em = math.exp(-zi)
        e0r, e0i = em * math.cos(zr - pi_4), em * math.sin(zr - pi_4)
        p0r, p0i = sq[0] * e0r - sq[1] * e0i, sq[0] * e0i + sq[1] * e0r
        out[0] = c0 * (p0r * sum0r - p0i * sum0i)
        out[1] = c0 * (p0r * sum0i + p0i * sum0r)
        p1r, p1i = p0i, -p0r
        out[2] = c1 * (p1r * sum1r - p1i * sum1i)
        out[3] = c1 * (p1r * sum1i + p1i * sum1r)


@kernel(non_polyhedral=True)
def _cl_bessel_i_2d_sub(
    p: Int, x: Real, sb: Real, out: Arr[Fin[_n_ws_cl], Real], off: Int
) -> None:
    """Evaluate scaled ``I_n(x) / sb^n`` for ``n = 0..p`` via downward Miller."""
    if x == 0.0:
        out[off] = 1.0
        for n in range(1, p + 1):
            out[off + n] = 0.0
    else:
        inv_xos = sb / x
        s2 = sb * sb
        n_start = max(p + 32, int(x + 5.0 * math.sqrt(max(x, 1.0))) + 33)
        q_next, q_curr, sum_e = 0.0, 1.0, 0.0
        for n in range(n_start, 0, -1):
            if n <= p:
                out[off + n] = q_curr
            sum_e = sb * sum_e + 2.0 * q_curr
            q_prev = (2.0 * float(n) * inv_xos) * q_curr + s2 * q_next
            q_next, q_curr = q_curr, q_prev
            if (n % 16) == 0 and abs(q_curr) > 1.0e100:
                sc = 1.0 / abs(q_curr)
                q_curr, q_next, sum_e = q_curr * sc, q_next * sc, sum_e * sc
                for k in range(n, p + 1):
                    out[off + k] *= sc
        out[off] = q_curr
        sc = math.exp(x) / (sb * sum_e + q_curr)
        for n in range(p + 1):
            out[off + n] *= sc


@kernel(non_polyhedral=True)
def _cl_bessel_k_2d_sub(
    p: Int, x: Real, sb: Real, k_tbl: Arr[Fin[68], Real], out: Arr[Fin[_n_ws_cl], Real], off: Int
) -> None:
    """Evaluate scaled ``K_n(x) * sb^n`` for ``n = 0..p`` via upward recurrence."""
    k01 = local_scratch((Fin[2],), dtype=Real)
    _cl_bessel_k01_sub(x, k_tbl, k01)
    out[off] = k01[0]
    if p >= 1:
        out[off + 1] = k01[1] * sb
    c_x = 2.0 * sb / x
    sb2 = sb * sb
    for n in range(1, p):
        out[off + n + 1] = sb2 * out[off + n - 1] + float(n) * c_x * out[off + n]


@kernel(non_polyhedral=True)
def _cl_bessel_j_2d_sub(
    p: Int, zr: Real, zi: Real, sb: Real,
    out_r: Arr[Fin[_n_ws_cl], Real], out_i: Arr[Fin[_n_ws_cl], Real], off: Int,
) -> None:
    """Evaluate complex scaled ``J_n(z) / sb^n`` for ``n = 0..p`` via Miller."""
    zmag = math.sqrt(zr * zr + zi * zi)
    if zmag == 0.0:
        out_r[off] = 1.0
        out_i[off] = 0.0
        for n in range(1, p + 1):
            out_r[off + n] = 0.0
            out_i[off + n] = 0.0
    else:
        inv_z2 = 1.0 / (zr * zr + zi * zi)
        szr, szi = sb * zr * inv_z2, -sb * zi * inv_z2
        s2 = sb * sb
        n_start = max(p + 36, int(zmag + 5.0 * math.sqrt(max(zmag, 1.0))) + 37)
        if (n_start % 2) != 0:
            n_start += 1
        qnr, qni, qcr, qci, nr, ni = 0.0, 0.0, 1.0, 0.0, 0.0, 0.0
        for n in range(n_start, 0, -1):
            if n <= p:
                out_r[off + n] = qcr
                out_i[off + n] = qci
            if (n % 2) == 0:
                nr = s2 * nr + 2.0 * qcr
                ni = s2 * ni + 2.0 * qci
            fac = 2.0 * float(n)
            pr = fac * (szr * qcr - szi * qci) - s2 * qnr
            pi = fac * (szr * qci + szi * qcr) - s2 * qni
            qnr, qni, qcr, qci = qcr, qci, pr, pi
            if (n % 16) == 0 and (abs(qcr) + abs(qci)) > 1.0e100:
                sc = 1.0 / (abs(qcr) + abs(qci))
                qcr, qci, qnr, qni, nr, ni = qcr * sc, qci * sc, qnr * sc, qni * sc, nr * sc, ni * sc
                for k in range(n, p + 1):
                    out_r[off + k] *= sc
                    out_i[off + k] *= sc
        out_r[off] = qcr
        out_i[off] = qci
        nr, ni = s2 * nr + qcr, s2 * ni + qci
        inv_n2 = 1.0 / (nr * nr + ni * ni)
        scr, sci = nr * inv_n2, -ni * inv_n2
        for n in range(p + 1):
            vr, vi = out_r[off + n], out_i[off + n]
            out_r[off + n] = vr * scr - vi * sci
            out_i[off + n] = vr * sci + vi * scr


@kernel(non_polyhedral=True)
def _cl_bessel_h_2d_sub(
    p: Int, zr: Real, zi: Real, sb: Real,
    h_s2: Arr[Fin[28], Real], h_ws: Arr[Fin[28], Real],
    out_r: Arr[Fin[_n_ws_cl], Real], out_i: Arr[Fin[_n_ws_cl], Real], off: Int,
) -> None:
    """Evaluate complex scaled ``H_n^(1)(z) * sb^n`` for ``n = 0..p``."""
    h01 = local_scratch((Fin[4],), dtype=Real)
    _cl_hankel1_01_sub(zr, zi, h_s2, h_ws, h01)
    out_r[off] = h01[0]
    out_i[off] = h01[1]
    if p >= 1:
        out_r[off + 1] = h01[2] * sb
        out_i[off + 1] = h01[3] * sb
    inv_z2 = 1.0 / (zr * zr + zi * zi)
    tw_r, tw_i = 2.0 * sb * zr * inv_z2, -2.0 * sb * zi * inv_z2
    sb2 = sb * sb
    for n in range(1, p):
        fn = float(n)
        cr, ci = out_r[off + n], out_i[off + n]
        out_r[off + n + 1] = fn * (tw_r * cr - tw_i * ci) - sb2 * out_r[off + n - 1]
        out_i[off + n + 1] = fn * (tw_r * ci + tw_i * cr) - sb2 * out_i[off + n - 1]


@kernel(non_polyhedral=True)
def _cl_sph_i_3d_sub(pmax: Int, x: Real, out: Arr[Fin[48], Real]) -> None:
    """Evaluate reduced modified spherical Bessel ``(2n+1)!! i_n(x) / x^n``."""
    if x < 1.0e-12:
        x2 = x * x
        for n in range(pmax + 1):
            out[n] = 1.0 + x2 / float(2 * (2 * n + 3))
    else:
        n_start = max(pmax + 24, int(x + 4.0 * math.sqrt(max(x, 1.0))) + 24)
        inv_x = 1.0 / x
        i_next, i_curr = 0.0, 1.0
        for n in range(n_start, 0, -1):
            i_prev = float(2 * n + 1) * inv_x * i_curr + i_next
            i_next, i_curr = i_curr, i_prev
            if abs(i_curr) > 1.0e150:
                i_curr, i_next = i_curr * 1.0e-150, i_next * 1.0e-150
                for k in range(n, pmax + 1):
                    out[k] *= 1.0e-150
            if n <= pmax:
                out[n] = i_next
        out[0] = i_curr
        sc = (math.sinh(x) / x) / i_curr
        out[0] = math.sinh(x) / x
        fac = sc
        for n in range(1, pmax + 1):
            fac *= float(2 * n + 1) * inv_x
            out[n] *= fac


@kernel(non_polyhedral=True)
def _cl_sph_k_3d_sub(pmax: Int, x: Real, out: Arr[Fin[48], Real]) -> None:
    """Evaluate reduced modified spherical Bessel ``e^{-x} * P_n(x)``."""
    ex = math.exp(-x)
    out[0] = ex
    if pmax >= 1:
        out[1] = ex * (1.0 + x)
    x2 = x * x
    for n in range(1, pmax):
        out[n + 1] = out[n] + (x2 / float((2 * n - 1) * (2 * n + 1))) * out[n - 1]


@kernel(non_polyhedral=True)
def _cl_sph_j_3d_sub(
    pmax: Int, zr: Real, zi: Real, out_r: Arr[Fin[48], Real], out_i: Arr[Fin[48], Real]
) -> None:
    """Evaluate complex reduced spherical Bessel ``(2n+1)!! j_n(z) / z^n``."""
    zmag = math.sqrt(zr * zr + zi * zi)
    if zmag < 1.0e-12:
        z2r, z2i = zr * zr - zi * zi, 2.0 * zr * zi
        for n in range(pmax + 1):
            inv_d = -1.0 / float(2 * (2 * n + 3))
            out_r[n] = 1.0 + inv_d * z2r
            out_i[n] = inv_d * z2i
    else:
        n_start = max(pmax + 28, int(zmag + 4.5 * math.sqrt(max(zmag, 1.0))) + 28)
        inv_z2 = 1.0 / (zr * zr + zi * zi)
        iz_r, iz_i = zr * inv_z2, -zi * inv_z2
        qnr, qni, qcr, qci = 0.0, 0.0, 1.0, 0.0
        for n in range(n_start, 0, -1):
            f = float(2 * n + 1)
            qpr = f * (iz_r * qcr - iz_i * qci) - qnr
            qpi = f * (iz_r * qci + iz_i * qcr) - qni
            qnr, qni, qcr, qci = qcr, qci, qpr, qpi
            if abs(qcr) + abs(qci) > 1.0e150:
                qcr, qci = qcr * 1.0e-150, qci * 1.0e-150
                qnr, qni = qnr * 1.0e-150, qni * 1.0e-150
                for k in range(n, pmax + 1):
                    out_r[k] *= 1.0e-150
                    out_i[k] *= 1.0e-150
            if n <= pmax:
                out_r[n] = qnr
                out_i[n] = qni
        szr, szi = math.sin(zr) * math.cosh(zi), math.cos(zr) * math.sinh(zi)
        j0r, j0i = szr * iz_r - szi * iz_i, szr * iz_i + szi * iz_r
        d2 = 1.0 / (qcr * qcr + qci * qci)
        scr = (j0r * qcr + j0i * qci) * d2
        sci = (j0i * qcr - j0r * qci) * d2
        out_r[0] = j0r
        out_i[0] = j0i
        fr, fi = scr, sci
        for n in range(1, pmax + 1):
            f = float(2 * n + 1)
            nfr = f * (fr * iz_r - fi * iz_i)
            nfi = f * (fr * iz_i + fi * iz_r)
            fr, fi = nfr, nfi
            vr, vi = out_r[n], out_i[n]
            out_r[n] = vr * fr - vi * fi
            out_i[n] = vr * fi + vi * fr


@kernel(non_polyhedral=True)
def _cl_sph_h_3d_sub(
    pmax: Int, zr: Real, zi: Real, out_r: Arr[Fin[48], Real], out_i: Arr[Fin[48], Real]
) -> None:
    """Evaluate complex reduced spherical Hankel ``e^{iz} * Q_n(z)``."""
    em = math.exp(-zi)
    er, ei = em * math.cos(zr), em * math.sin(zr)
    out_r[0] = er
    out_i[0] = ei
    if pmax >= 1:
        out_r[1] = er * (1.0 + zi) + ei * zr
        out_i[1] = ei * (1.0 + zi) - er * zr
    mz2r, mz2i = -(zr * zr - zi * zi), -2.0 * zr * zi
    for n in range(1, pmax):
        c = 1.0 / float((2 * n - 1) * (2 * n + 1))
        pr, pi_v = out_r[n - 1], out_i[n - 1]
        out_r[n + 1] = out_r[n] + c * (mz2r * pr - mz2i * pi_v)
        out_i[n + 1] = out_i[n] + c * (mz2r * pi_v + mz2i * pr)


@kernel(non_polyhedral=True)
def _cl_laplace_sh_3d_sub(
    p: Int,
    x: Real,
    y: Real,
    z: Real,
    a_nm: Arr[Fin[_n_ab_cl], Real],
    b_nm: Arr[Fin[_n_ab_cl], Real],
    sec_c: Arr[Fin[_n_pm_cl], Real],
    sub_c: Arr[Fin[_n_pm_cl], Real],
    out: Arr[Fin[_n_ws_cl], Real],
    off: Int,
) -> None:
    """Real Schmidt solid harmonics ``R_n^m(x, y, z)`` into ``out[off..off+(p+1)^2]``."""
    sqrt2 = 1.41421356237309504880
    r2 = x * x + y * y + z * z
    cm, sm = 1.0, 0.0
    for m in range(p + 1):
        if m > 0:
            sc = sec_c[m]
            cm, sm = sc * (x * cm - y * sm), sc * (y * cm + x * sm)
        c2, s2 = cm, sm
        if m == 0:
            out[off] = c2
        else:
            b0 = off + m * m + 2 * m - 1
            out[b0] = sqrt2 * c2
            out[b0 + 1] = sqrt2 * s2
        if m + 1 <= p:
            sb = sub_c[m] * z
            c1, s1 = sb * c2, sb * s2
            n1 = m + 1
            if m == 0:
                out[off + n1 * n1] = c1
            else:
                b1 = off + n1 * n1 + 2 * m - 1
                out[b1] = sqrt2 * c1
                out[b1 + 1] = sqrt2 * s1
            for n in range(m + 2, p + 1):
                idx_p = n * (n + 1) + m
                an_z, bn_r2 = a_nm[idx_p] * z, b_nm[idx_p] * r2
                c0 = an_z * c1 - bn_r2 * c2
                if m == 0:
                    out[off + n * n] = c0
                else:
                    s0 = an_z * s1 - bn_r2 * s2
                    bn = off + n * n + 2 * m - 1
                    out[bn] = sqrt2 * c0
                    out[bn + 1] = sqrt2 * s0
                    s2, s1 = s1, s0
                c2, c1 = c1, c0


@kernel(non_polyhedral=True)
def _cl_apply_diff_csr_sub(
    n_sh: Int,
    offs: Arr[Fin[_n_sh1_cl], Int],
    cols: Arr[Fin[_n_nnz_cl], Int],
    vals: Arr[Fin[_n_nnz_cl], Real],
    ws: Arr[Fin[_n_ws_cl], Real],
    in_off: Int,
    out_off: Int,
) -> None:
    """Apply 2-nnz Schmidt differentiation CSR matrix ``ws[out_off:] = D @ ws[in_off:]``."""
    for r in range(n_sh):
        acc = 0.0
        for k in range(offs[r], offs[r + 1]):
            acc += vals[k] * ws[in_off + cols[k]]
        ws[out_off + r] = acc


@kernel(non_polyhedral=True)
def _cl_sh_derivs_3d_sub(
    n_sh: Int,
    pg: Int,
    dx_o: Arr[Fin[_n_sh1_cl], Int],
    dx_c: Arr[Fin[_n_nnz_cl], Int],
    dx_v: Arr[Fin[_n_nnz_cl], Real],
    dy_o: Arr[Fin[_n_sh1_cl], Int],
    dy_c: Arr[Fin[_n_nnzy_cl], Int],
    dy_v: Arr[Fin[_n_nnzy_cl], Real],
    dz_o: Arr[Fin[_n_sh1_cl], Int],
    dz_c: Arr[Fin[_n_nnzz_cl], Int],
    dz_v: Arr[Fin[_n_nnzz_cl], Real],
    ws: Arr[Fin[_n_ws_cl], Real],
    h_o: Int,
) -> None:
    """Compute 1st (``pg >= 2``) and 2nd (``pg == 3``) CSR derivatives of solid harmonics in ``ws``."""
    if pg >= 2:
        _cl_apply_diff_csr_sub(n_sh, dx_o, dx_c, dx_v, ws, h_o, h_o + n_sh)
        _cl_apply_diff_csr_sub(n_sh, dy_o, dy_c, dy_v, ws, h_o, h_o + 2 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h_o, h_o + 3 * n_sh)
    if pg == 3:
        _cl_apply_diff_csr_sub(n_sh, dx_o, dx_c, dx_v, ws, h_o + n_sh, h_o + 4 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dy_o, dy_c, dy_v, ws, h_o + n_sh, h_o + 5 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h_o + n_sh, h_o + 6 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dy_o, dy_c, dy_v, ws, h_o + 2 * n_sh, h_o + 7 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h_o + 2 * n_sh, h_o + 8 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h_o + 3 * n_sh, h_o + 9 * n_sh)


_SPECIAL_LIR_SUBKERNELS = (
    ("_cl_bessel_k01_sub", _cl_bessel_k01_sub),
    ("_cl_csqrt_sub", _cl_csqrt_sub),
    ("_cl_hankel1_01_sub", _cl_hankel1_01_sub),
    ("_cl_bessel_i_2d_sub", _cl_bessel_i_2d_sub),
    ("_cl_bessel_k_2d_sub", _cl_bessel_k_2d_sub),
    ("_cl_bessel_j_2d_sub", _cl_bessel_j_2d_sub),
    ("_cl_bessel_h_2d_sub", _cl_bessel_h_2d_sub),
    ("_cl_sph_i_3d_sub", _cl_sph_i_3d_sub),
    ("_cl_sph_k_3d_sub", _cl_sph_k_3d_sub),
    ("_cl_sph_j_3d_sub", _cl_sph_j_3d_sub),
    ("_cl_sph_h_3d_sub", _cl_sph_h_3d_sub),
    ("_cl_laplace_sh_3d_sub", _cl_laplace_sh_3d_sub),
    ("_cl_apply_diff_csr_sub", _cl_apply_diff_csr_sub),
    ("_cl_sh_derivs_3d_sub", _cl_sh_derivs_3d_sub),
)
