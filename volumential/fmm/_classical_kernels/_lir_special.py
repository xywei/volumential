# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Idiomatic Loopty LIR special-function sub-kernels for 2D/3D FMM."""

from __future__ import annotations

import base64
import math
import zlib

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch


_TWO_OVER_PI, _EULER_GAMMA = 2.0 / math.pi, 0.57721566490153286061
_C0_H, _C1_H, _QUARTER_PI = (
    2.0 / math.sqrt(math.pi), 4.0 / math.sqrt(math.pi), 0.25 * math.pi,
)
_B2_RAW = np.frombuffer(
    zlib.decompress(base64.b85decode(
        "c-qs*JH4qm`Lq3=BtgN2Pp0jUTGf5<S-7YD<x7h<-793<|M5e>v}ZR@+AUkU^jGS(iTfTse7I7i"
        "J=%_efkDBoUwvOY5NtpG)m9e>cuS7%1&T8`cuungs$aU)JY(-P5Gb>@l>>o${CnHM;F*ms7#z0A"
        "1cMVcN*W9HCO!Xb|0sa{k@Kmh{ad%VpOt>EWZ&K{e|PHD3;Te^7O``;g6zGpa=pVokom$J{@Z#3"
        "L3HfFy%j+4BdgUm3Iw!#_kR2U0wNH5<*x04*t6570t_}l?cWQv{{oagWK$E)#m{N<&EB+BRVFcM"
        "vwddal3>$0;rlCo>`J+qCuslZp`?RN$R&__n$-?Xw>xt9u>O@}iTi+ttvxYQ7vw$$k<-8Sg534{"
        "^GUG#yl2e<hYQ1k99y9J!-tt2_S%5J9wA$Zy^r=l!sVI`Fnobvx6R=hJ3cLK`eM%?oO#8LX|DaU"
        "qt9mlwlLTa48$$7O>fu%P1V12q#G0;7w5ckvEv7VR|d@cK=k_7BVc<^-|PUp!+UdpE!aLA$-Q9v"
        "55Kelhf~z7JrMgA+FZT_0=sO$@wW6lG&~O2D7G223k9jzTm9Re;L=rS&$>(5XPMnBd;W07bFM+#"
        "?42rhY_c~#V}Da;z3#HPckP*%_$nPqdu^Ysy`Nb}`n&zFpKABcsxUctb8g;#?=_c0XpCq?s(`S="
        "L(Yfk|Gr5&Ou0Sbf1{+L!`TXsmog7j9i~2zF#PDM?NDOKmnk#Xz=5~-k$>$aV~3EyTOMbO%^kvy"
        "M9jXq&dTAsrtD-LeLII$liHJF&pS9=U&@mgUF_s=l|}om*$-z29+%sHg@aukHugNa#8l<xAl~0D"
        "n4045;PH5;s0X))Lse%4*VarAhxO}j`6@*&u;1bNbZO14P4>6md}z43dyoC3b4o@tbr0G1bzfax"
        "bndYIkxyH?uVoyvmuc9S=aaF=UQWULmFc97_UAcTV#3ZYu(wWMbE%N2!(J&wJ+Sv}hJ760p4-QZ"
        "ob1naDNT9dCv5*tY{mzr?RV@h?~8KEcsb9GqgL0k;BkbVfI;2`rF4F~M)`gGvK0qx3sS$_op(0R"
        ")_2KXL#gA^w)X#1P7Au6vU&gc{IdUXH8!zH|EC;fGq#Zl;>?Pc`e^-P{~saa&s(j}A8rWz_M*i)"
        "=)|E--P*C%6-iSbP8PSY1^~Z0$te"
    )), "<f8",
).copy()
_B2_RAW.setflags(write=False)
BESSEL_K_TABLE: np.ndarray = _B2_RAW[:68]
K_CHEB_TABLE: np.ndarray = _B2_RAW[:68].reshape(4, 17)
H_QUAD_TABLE: np.ndarray = _B2_RAW[68:].reshape(2, 28)
HANKEL_S2_TABLE: np.ndarray = H_QUAD_TABLE[0]
HANKEL_WS_TABLE: np.ndarray = H_QUAD_TABLE[1]

(
    _n_ws_cl, _n_sh1_cl, _n_nnz_cl, _n_nnzy_cl, _n_nnzz_cl, _n_ab_cl, _n_pm_cl,
) = dims("n_ws_cl n_sh1_cl n_nnz_cl n_nnzy_cl n_nnzz_cl n_ab_cl n_pm_cl")

_A, _F = Arr, Fin
_R2, _R4, _R48 = _A[_F[2], Real], _A[_F[4], Real], _A[_F[48], Real]
_Rws, _K68, _H28 = _A[_F[_n_ws_cl], Real], _A[_F[68], Real], _A[_F[28], Real]
_Rab, _Rpm = _A[_F[_n_ab_cl], Real], _A[_F[_n_pm_cl], Real]
_Ish1 = _A[_F[_n_sh1_cl], Int]
_Inx, _Rnx = _A[_F[_n_nnz_cl], Int], _A[_F[_n_nnz_cl], Real]
_Iny, _Rny = _A[_F[_n_nnzy_cl], Int], _A[_F[_n_nnzy_cl], Real]
_Inz, _Rnz = _A[_F[_n_nnzz_cl], Int], _A[_F[_n_nnzz_cl], Real]


@kernel(non_polyhedral=True)
def _cl_bessel_k01_sub(x: Real, k_tbl: _K68, out: _R2) -> None:
    """Evaluate modified Bessel ``(K0(x), K1(x))`` to ~1e-15 for ``x > 0``."""
    if x <= 2.0:
        lx, y = math.log(0.5 * x) + _EULER_GAMMA, 0.25 * x * x
        term, i0, k0_s, i1, k1_s, hk = 1.0, 1.0, 0.0, 1.0, 1.0, 0.0
        for k in range(1, 15):
            ik, ik1 = 1.0 / float(k), 1.0 / float(k + 1)
            hk, term = hk + ik, term * y * ik * ik
            i0, k0_s, t1 = i0 + term, k0_s + term * hk, term * ik1
            i1, k1_s = i1 + t1, k1_s + t1 * (2.0 * hk + ik1)
            if term < 1.0e-18:
                break
        out[0] = -lx * i0 + k0_s
        out[1] = 1.0 / x + 0.5 * x * (lx * i1 - 0.5 * k1_s)
    elif x > 700.0:
        out[0] = 0.0
        out[1] = 0.0
    else:
        sc, ix2, is_lo = math.exp(-x) / math.sqrt(x), 2.0 / x, x <= 8.0
        u = (ix2 - 0.625) * (1.0 / 0.375) if is_lo else (ix2 - 0.125) * 8.0
        o0, o1 = (0 if is_lo else 17), (34 if is_lo else 51)
        b1, b2, c1, c2 = 0.0, 0.0, 0.0, 0.0
        for k in range(16, 0, -1):
            nb1 = 2.0 * u * b1 - b2 + k_tbl[o0 + k]
            b2, b1 = b1, nb1
            nc1 = 2.0 * u * c1 - c2 + k_tbl[o1 + k]
            c2, c1 = c1, nc1
        out[0] = sc * (u * b1 - b2 + k_tbl[o0])
        out[1] = sc * (u * c1 - c2 + k_tbl[o1])


@kernel(non_polyhedral=True)
def _cl_csqrt_sub(xr: Real, xi: Real, out: _R2) -> None:
    """Compute principal complex square root ``sqrt(xr + i*xi)``."""
    r = math.hypot(xr, xi)
    if r == 0.0:
        out[0] = 0.0
        out[1] = 0.0
    elif xr >= 0.0:
        u = math.sqrt(0.5 * (r + xr))
        out[0] = u
        out[1] = (0.5 * xi / u) if u > 0.0 else 0.0
    else:
        v = math.sqrt(0.5 * (r - xr)) * (-1.0 if xi < 0.0 else 1.0)
        out[0] = (0.5 * xi / v) if v != 0.0 else 0.0
        out[1] = v


@kernel(non_polyhedral=True)
def _cl_hankel1_01_sub(
    zr: Real, zi: Real, h_s2: _H28, h_ws: _H28, out: _R4
) -> None:
    """Evaluate complex Hankel ``H0^(1)(z), H1^(1)(z)`` for ``Im(z) >= 0``."""
    zabs = math.hypot(zr, zi)
    if zabs <= 6.0:
        yr, yi = -0.25 * (zr * zr - zi * zi), -0.5 * zr * zi
        tr, ti, j0r, j0i, s0r, s0i = 1.0, 0.0, 1.0, 0.0, 0.0, 0.0
        j1r, j1i, s1r, s1i, hk = 1.0, 0.0, 1.0, 0.0, 0.0
        for k in range(1, 27):
            ik, ik1 = 1.0 / float(k), 1.0 / float(k + 1)
            hk, ik2 = hk + ik, ik * ik
            nr, ni = (tr * yr - ti * yi) * ik2, (tr * yi + ti * yr) * ik2
            j0r, j0i, s0r, s0i = j0r + nr, j0i + ni, s0r + nr * hk, s0i + ni * hk
            n1r, n1i, hs = nr * ik1, ni * ik1, 2.0 * hk + ik1
            j1r, j1i, tr, ti = j1r + n1r, j1i + n1i, nr, ni
            s1r, s1i = s1r + n1r * hs, s1i + n1i * hs
            if abs(tr) + abs(ti) < 1.0e-18:
                break
        b1r, b1i = 0.5 * (zr * j1r - zi * j1i), 0.5 * (zr * j1i + zi * j1r)
        lr, li = math.log(0.5 * zabs) + _EULER_GAMMA, math.atan2(zi, zr)
        y0r = _TWO_OVER_PI * (lr * j0r - li * j0i - s0r)
        y0i = _TWO_OVER_PI * (lr * j0i + li * j0r - s0i)
        iz2 = 1.0 / (zr * zr + zi * zi)
        q1r, q1i = 0.25 * (zr * s1r - zi * s1i), 0.25 * (zr * s1i + zi * s1r)
        y1r = _TWO_OVER_PI * (-zr * iz2 + lr * b1r - li * b1i - q1r)
        y1i = _TWO_OVER_PI * (zi * iz2 + lr * b1i + li * b1r - q1i)
        out[0] = j0r - y0i
        out[1] = j0i + y0r
        out[2] = b1r - y1i
        out[3] = b1i + y1r
    elif zi > 700.0:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0
        out[3] = 0.0
    else:
        iz2 = 1.0 / (zr * zr + zi * zi)
        iz2r, iz2i = 0.5 * zi * iz2, 0.5 * zr * iz2
        s0r, s0i, s1r, s1i = 0.0, 0.0, 0.0, 0.0
        sq = local_scratch((Fin[2],), dtype=Real)
        for q in range(28):
            s2, ws = h_s2[q], h_ws[q]
            _cl_csqrt_sub(1.0 + s2 * iz2r, s2 * iz2i, sq)
            sr, si = sq[0], sq[1]
            ism2, ws2 = 1.0 / (sr * sr + si * si), ws * s2
            s0r, s0i = s0r + ws * sr * ism2, s0i - ws * si * ism2
            s1r, s1i = s1r + ws2 * sr, s1i + ws2 * si
        _cl_csqrt_sub(_TWO_OVER_PI * zr * iz2, -_TWO_OVER_PI * zi * iz2, sq)
        em, ph0 = math.exp(-zi), zr - _QUARTER_PI
        e0r, e0i = em * math.cos(ph0), em * math.sin(ph0)
        p0r, p0i = sq[0] * e0r - sq[1] * e0i, sq[0] * e0i + sq[1] * e0r
        out[0] = _C0_H * (p0r * s0r - p0i * s0i)
        out[1] = _C0_H * (p0r * s0i + p0i * s0r)
        out[2] = _C1_H * (p0i * s1r + p0r * s1i)
        out[3] = _C1_H * (p0i * s1i - p0r * s1r)


@kernel(non_polyhedral=True)
def _cl_bessel_i_2d_sub(p: Int, x: Real, sb: Real, out: _Rws, off: Int) -> None:
    """Evaluate scaled ``I_n(x) / sb^n`` for ``n = 0..p`` via downward Miller."""
    if x == 0.0:
        out[off] = 1.0
        for n in range(1, p + 1):
            out[off + n] = 0.0
    else:
        inv_xos, s2 = sb / x, sb * sb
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
    p: Int, x: Real, sb: Real, k_tbl: _K68, out: _Rws, off: Int
) -> None:
    """Evaluate scaled ``K_n(x) * sb^n`` for ``n = 0..p`` via upward recurrence."""
    k01 = local_scratch((Fin[2],), dtype=Real)
    _cl_bessel_k01_sub(x, k_tbl, k01)
    out[off] = k01[0]
    if p >= 1:
        out[off + 1] = k01[1] * sb
    c_x, sb2 = 2.0 * sb / x, sb * sb
    for n in range(1, p):
        out[off + n + 1] = sb2 * out[off + n - 1] + float(n) * c_x * out[off + n]


@kernel(non_polyhedral=True)
def _cl_bessel_j_2d_sub(
    p: Int, zr: Real, zi: Real, sb: Real, out_r: _Rws, out_i: _Rws, off: Int
) -> None:
    """Evaluate complex scaled ``J_n(z) / sb^n`` for ``n = 0..p`` via Miller."""
    zmag = math.hypot(zr, zi)
    if zmag == 0.0:
        out_r[off] = 1.0
        out_i[off] = 0.0
        for n in range(1, p + 1):
            out_r[off + n] = 0.0
            out_i[off + n] = 0.0
    else:
        iz2, s2 = 1.0 / (zr * zr + zi * zi), sb * sb
        szr, szi = sb * zr * iz2, -sb * zi * iz2
        n_start = max(p + 36, int(zmag + 5.0 * math.sqrt(max(zmag, 1.0))) + 37)
        if (n_start % 2) != 0:
            n_start += 1
        qnr, qni, qcr, qci, nr, ni = 0.0, 0.0, 1.0, 0.0, 0.0, 0.0
        for n in range(n_start, 0, -1):
            if n <= p:
                out_r[off + n] = qcr
                out_i[off + n] = qci
            if (n % 2) == 0:
                nr, ni = s2 * nr + 2.0 * qcr, s2 * ni + 2.0 * qci
            fac = 2.0 * float(n)
            pr = fac * (szr * qcr - szi * qci) - s2 * qnr
            pi = fac * (szr * qci + szi * qcr) - s2 * qni
            qnr, qni, qcr, qci = qcr, qci, pr, pi
            mq = abs(qcr) + abs(qci)
            if (n % 16) == 0 and mq > 1.0e100:
                sc = 1.0 / mq
                qcr, qci, qnr, qni = qcr * sc, qci * sc, qnr * sc, qni * sc
                nr, ni = nr * sc, ni * sc
                for k in range(n, p + 1):
                    out_r[off + k] *= sc
                    out_i[off + k] *= sc
        out_r[off] = qcr
        out_i[off] = qci
        nr, ni = s2 * nr + qcr, s2 * ni + qci
        in2 = 1.0 / (nr * nr + ni * ni)
        scr, sci = nr * in2, -ni * in2
        for n in range(p + 1):
            vr, vi = out_r[off + n], out_i[off + n]
            out_r[off + n] = vr * scr - vi * sci
            out_i[off + n] = vr * sci + vi * scr


@kernel(non_polyhedral=True)
def _cl_bessel_h_2d_sub(
    p: Int, zr: Real, zi: Real, sb: Real, h_s2: _H28, h_ws: _H28,
    out_r: _Rws, out_i: _Rws, off: Int,
) -> None:
    """Evaluate complex scaled ``H_n^(1)(z) * sb^n`` for ``n = 0..p``."""
    h01 = local_scratch((Fin[4],), dtype=Real)
    _cl_hankel1_01_sub(zr, zi, h_s2, h_ws, h01)
    out_r[off] = h01[0]
    out_i[off] = h01[1]
    if p >= 1:
        out_r[off + 1] = h01[2] * sb
        out_i[off + 1] = h01[3] * sb
    iz2, sb2 = 1.0 / (zr * zr + zi * zi), sb * sb
    tw_r, tw_i = 2.0 * sb * zr * iz2, -2.0 * sb * zi * iz2
    for n in range(1, p):
        fn, cr, ci = float(n), out_r[off + n], out_i[off + n]
        out_r[off + n + 1] = fn * (tw_r * cr - tw_i * ci) - sb2 * out_r[off + n - 1]
        out_i[off + n + 1] = fn * (tw_r * ci + tw_i * cr) - sb2 * out_i[off + n - 1]


@kernel(non_polyhedral=True)
def _cl_sph_i_3d_sub(pmax: Int, x: Real, out: _R48) -> None:
    """Evaluate reduced modified spherical Bessel ``(2n+1)!! i_n(x) / x^n``."""
    if x < 1.0e-12:
        x2 = x * x
        for n in range(pmax + 1):
            out[n] = 1.0 + x2 / float(2 * (2 * n + 3))
    else:
        n_start = max(pmax + 24, int(x + 4.0 * math.sqrt(max(x, 1.0))) + 24)
        inv_x, i_next, i_curr = 1.0 / x, 0.0, 1.0
        for n in range(n_start, 0, -1):
            ni = float(2 * n + 1) * inv_x * i_curr + i_next
            i_next, i_curr = i_curr, ni
            if abs(i_curr) > 1.0e150:
                i_curr, i_next = i_curr * 1.0e-150, i_next * 1.0e-150
                for k in range(n, pmax + 1):
                    out[k] *= 1.0e-150
            if n <= pmax:
                out[n] = i_next
        out[0] = math.sinh(x) / x
        fac = out[0] / i_curr
        for n in range(1, pmax + 1):
            fac *= float(2 * n + 1) * inv_x
            out[n] *= fac


@kernel(non_polyhedral=True)
def _cl_sph_k_3d_sub(pmax: Int, x: Real, out: _R48) -> None:
    """Evaluate reduced modified spherical Bessel ``e^{-x} * P_n(x)``."""
    ex, x2 = math.exp(-x), x * x
    out[0] = ex
    if pmax >= 1:
        out[1] = ex * (1.0 + x)
    for n in range(1, pmax):
        out[n + 1] = out[n] + (x2 / float((2 * n - 1) * (2 * n + 1))) * out[n - 1]


@kernel(non_polyhedral=True)
def _cl_sph_j_3d_sub(
    pmax: Int, zr: Real, zi: Real, out_r: _R48, out_i: _R48
) -> None:
    """Evaluate complex reduced spherical Bessel ``(2n+1)!! j_n(z) / z^n``."""
    zmag = math.hypot(zr, zi)
    if zmag < 1.0e-12:
        z2r, z2i = zr * zr - zi * zi, 2.0 * zr * zi
        for n in range(pmax + 1):
            inv_d = -1.0 / float(2 * (2 * n + 3))
            out_r[n] = 1.0 + inv_d * z2r
            out_i[n] = inv_d * z2i
    else:
        n_start = max(pmax + 28, int(zmag + 4.5 * math.sqrt(max(zmag, 1.0))) + 28)
        iz2 = 1.0 / (zr * zr + zi * zi)
        iz_r, iz_i, qnr, qni, qcr, qci = zr * iz2, -zi * iz2, 0.0, 0.0, 1.0, 0.0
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
        fr = (j0r * qcr + j0i * qci) * d2
        fi = (j0i * qcr - j0r * qci) * d2
        out_r[0] = j0r
        out_i[0] = j0i
        for n in range(1, pmax + 1):
            f = float(2 * n + 1)
            nfr = f * (fr * iz_r - fi * iz_i)
            fi = f * (fr * iz_i + fi * iz_r)
            fr = nfr
            vr, vi = out_r[n], out_i[n]
            out_r[n] = vr * fr - vi * fi
            out_i[n] = vr * fi + vi * fr


@kernel(non_polyhedral=True)
def _cl_sph_h_3d_sub(
    pmax: Int, zr: Real, zi: Real, out_r: _R48, out_i: _R48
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
    p: Int, x: Real, y: Real, z: Real, a_nm: _Rab, b_nm: _Rab,
    sec_c: _Rpm, sub_c: _Rpm, out: _Rws, off: Int,
) -> None:
    """Real Schmidt solid harmonics ``R_n^m(x, y, z)`` into ``out[off:]``."""
    sqrt2, r2, cm, sm = 1.41421356237309504880, x * x + y * y + z * z, 1.0, 0.0
    for m in range(p + 1):
        if m > 0:
            sc = sec_c[m]
            ncm = sc * (x * cm - y * sm)
            sm = sc * (y * cm + x * sm)
            cm = ncm
        c2, s2 = cm, sm
        if m == 0:
            out[off] = c2
        else:
            b0 = off + m * m + 2 * m - 1
            out[b0] = sqrt2 * c2
            out[b0 + 1] = sqrt2 * s2
        if m + 1 <= p:
            sb = sub_c[m] * z
            c1, s1, n1 = sb * c2, sb * s2, m + 1
            if m == 0:
                out[off + n1 * n1] = c1
            else:
                b1 = off + n1 * n1 + 2 * m - 1
                out[b1] = sqrt2 * c1
                out[b1 + 1] = sqrt2 * s1
            for n in range(m + 2, p + 1):
                ip = n * (n + 1) + m
                anz, br2 = a_nm[ip] * z, b_nm[ip] * r2
                c0 = anz * c1 - br2 * c2
                if m == 0:
                    out[off + n * n] = c0
                else:
                    s0 = anz * s1 - br2 * s2
                    bn = off + n * n + 2 * m - 1
                    out[bn] = sqrt2 * c0
                    out[bn + 1] = sqrt2 * s0
                    s2 = s1
                    s1 = s0
                c2, c1 = c1, c0


@kernel(non_polyhedral=True)
def _cl_apply_diff_csr_sub(
    n_sh: Int, offs: _Ish1, cols: _Inx, vals: _Rnx, ws: _Rws,
    in_off: Int, out_off: Int,
) -> None:
    """Apply 2-nnz Schmidt CSR differentiation matrix on ``ws``."""
    for r in range(n_sh):
        acc = 0.0
        for k in range(offs[r], offs[r + 1]):
            acc += vals[k] * ws[in_off + cols[k]]
        ws[out_off + r] = acc


@kernel(non_polyhedral=True)
def _cl_sh_derivs_3d_sub(
    n_sh: Int, pg: Int, dx_o: _Ish1, dx_c: _Inx, dx_v: _Rnx,
    dy_o: _Ish1, dy_c: _Iny, dy_v: _Rny, dz_o: _Ish1, dz_c: _Inz, dz_v: _Rnz,
    ws: _Rws, h_o: Int,
) -> None:
    """Compute 1st (``pg >= 2``) and 2nd (``pg == 3``) CSR SH derivatives."""
    if pg >= 2:
        _cl_apply_diff_csr_sub(n_sh, dx_o, dx_c, dx_v, ws, h_o, h_o + n_sh)
        _cl_apply_diff_csr_sub(n_sh, dy_o, dy_c, dy_v, ws, h_o, h_o + 2 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h_o, h_o + 3 * n_sh)
    if pg == 3:
        h1, h2, h3 = h_o + n_sh, h_o + 2 * n_sh, h_o + 3 * n_sh
        _cl_apply_diff_csr_sub(n_sh, dx_o, dx_c, dx_v, ws, h1, h_o + 4 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dy_o, dy_c, dy_v, ws, h1, h_o + 5 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h1, h_o + 6 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dy_o, dy_c, dy_v, ws, h2, h_o + 7 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h2, h_o + 8 * n_sh)
        _cl_apply_diff_csr_sub(n_sh, dz_o, dz_c, dz_v, ws, h3, h_o + 9 * n_sh)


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

__all__ = [
    "BESSEL_K_TABLE", "HANKEL_S2_TABLE", "HANKEL_WS_TABLE",
    "H_QUAD_TABLE", "K_CHEB_TABLE", "_SPECIAL_LIR_SUBKERNELS",
]
