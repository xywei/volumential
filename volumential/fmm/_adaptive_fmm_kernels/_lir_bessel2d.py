# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Verified Loopty LIR kernels for 2D cylindrical Bessel/Hankel FMM stages."""

from __future__ import annotations

import base64
import math
import zlib

import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch
from loopty.special import hankel_01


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
K_CHEB_TABLE: np.ndarray = _B2_RAW[:68].reshape(4, 17)
H_QUAD_TABLE: np.ndarray = _B2_RAW[68:].reshape(2, 28)

_AF_HANKEL01_PT = hankel_01(kind="bessel", parallel=False, name="af_h01_bessel_pt")
_ns, _nt, _nb, _nl, _nlv, _nm, _no, _nnz = dims(
    "ns_b2 nt_b2 nb_b2 nl_b2 nlv_b2 nm_b2 no_b2 nnz_b2"
)
_KCheb, _HQuad = Arr[Fin[4], Fin[17], Real], Arr[Fin[2], Fin[28], Real]
_R2, _R4, _R70, _R144 = (Arr[Fin[k], Real] for k in (2, 4, 70, 144))
_Rs, _Rt, _Rlv = (Arr[Fin[d], Real] for d in (_ns, _nt, _nlv))
_Rc, _Rm = Arr[Fin[_nb], Fin[2], Real], Arr[Fin[_nb], Fin[_nm], Real]
_Ib, _Il, _Io, _Inz = (Arr[Fin[d], np.int32] for d in (_nb, _nl, _no, _nnz))


@kernel(non_polyhedral=True)
def _eval_cheb16_sub(k_cheb: _KCheb, row: Int, u: Real) -> Real:
    """Evaluate 17-term Chebyshev expansion row of *k_cheb* at *u*."""
    b1, b2, k = 0.0, 0.0, 16
    while k >= 1:
        b2, b1, k = b1, 2.0 * u * b1 - b2 + k_cheb[row, k], k - 1
    return u * b1 - b2 + k_cheb[row, 0]


@kernel(non_polyhedral=True)
def _bessel_k01_sub(x: Real, k_cheb: _KCheb, out2: _R2) -> None:
    """Evaluate modified Bessel ``K_0(x), K_1(x)`` for real ``x > 0``."""
    v0, v1 = 0.0, 0.0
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
        v0, v1 = -lx * i0 + k0_s, 1.0 / x + 0.5 * x * (lx * i1 - 0.5 * k1_s)
    elif x <= 700.0:
        sc, ix2, r0 = math.exp(-x) / math.sqrt(x), 2.0 / x, 0 if x <= 8.0 else 1
        u = (ix2 - 0.625) * (1.0 / 0.375) if x <= 8.0 else (ix2 - 0.125) * 8.0
        v0 = sc * _eval_cheb16_sub(k_cheb, r0, u)
        v1 = sc * _eval_cheb16_sub(k_cheb, r0 + 2, u)
    out2[0] = v0
    out2[1] = v1


@kernel(non_polyhedral=True)
def _csqrt_sub(ar: Real, ai: Real, out2: _R2) -> None:
    """Compute principal complex square root with non-negative real part."""
    mag, sr, si = math.hypot(ar, ai), 0.0, 0.0
    if ar >= 0.0:
        u = math.sqrt(0.5 * (mag + ar))
        sr, si = u, (0.5 * ai / u) if u > 0.0 else 0.0
    else:
        v = math.sqrt(0.5 * (mag - ar)) * (-1.0 if ai < 0.0 else 1.0)
        sr, si = (0.5 * ai / v) if v != 0.0 else 0.0, v
    out2[0] = sr
    out2[1] = si


@kernel(non_polyhedral=True)
def _hankel1_01_sub(zr: Real, zi: Real, h_quad: _HQuad, out4: _R4) -> None:
    """Evaluate ``H_0^(1)(z), H_1^(1)(z)`` for real or upper-half-plane ``z``."""
    o0, o1, o2, o3 = 0.0, 0.0, 0.0, 0.0
    if zi == 0.0 and zr > 0.0:
        x1 = local_scratch((1,), Real, init=None)
        j0 = local_scratch((1,), Real, init=None)
        j1 = local_scratch((1,), Real, init=None)
        y0 = local_scratch((1,), Real, init=None)
        y1 = local_scratch((1,), Real, init=None)
        x1[0] = zr
        _AF_HANKEL01_PT(x1, j0, j1, y0, y1, 1)  # pyright: ignore[reportCallIssue]
        o0, o1, o2, o3 = j0[0], y0[0], j1[0], y1[0]
    elif zi <= 700.0:
        zmag, iz2 = math.hypot(zr, zi), 1.0 / (zr * zr + zi * zi)
        if zmag <= 6.0:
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
            lr, li = math.log(0.5 * zmag) + _EULER_GAMMA, math.atan2(zi, zr)
            y0r = _TWO_OVER_PI * (lr * j0r - li * j0i - s0r)
            y0i = _TWO_OVER_PI * (lr * j0i + li * j0r - s0i)
            q1r, q1i = 0.25 * (zr * s1r - zi * s1i), 0.25 * (zr * s1i + zi * s1r)
            y1r = _TWO_OVER_PI * (-zr * iz2 + lr * b1r - li * b1i - q1r)
            y1i = _TWO_OVER_PI * (zi * iz2 + lr * b1i + li * b1r - q1i)
            o0, o1, o2, o3 = j0r - y0i, j0i + y0r, b1r - y1i, b1i + y1r
        else:
            iz2r, iz2i = 0.5 * zi * iz2, 0.5 * zr * iz2
            s0r, s0i, s1r, s1i = 0.0, 0.0, 0.0, 0.0
            sq = local_scratch((2,), Real, init=None)
            for q in range(28):
                s2, ws = h_quad[0, q], h_quad[1, q]
                _csqrt_sub(1.0 + s2 * iz2r, s2 * iz2i, sq)
                sr, si = sq[0], sq[1]
                ism2, ws2 = 1.0 / (sr * sr + si * si), ws * s2
                s0r, s0i = s0r + ws * sr * ism2, s0i - ws * si * ism2
                s1r, s1i = s1r + ws2 * sr, s1i + ws2 * si
            _csqrt_sub(_TWO_OVER_PI * zr * iz2, -_TWO_OVER_PI * zi * iz2, sq)
            em, ph0 = math.exp(-zi), zr - _QUARTER_PI
            e0r, e0i = em * math.cos(ph0), em * math.sin(ph0)
            p0r, p0i = sq[0] * e0r - sq[1] * e0i, sq[0] * e0i + sq[1] * e0r
            o0, o1 = (
                _C0_H * (p0r * s0r - p0i * s0i), _C0_H * (p0r * s0i + p0i * s0r),
            )
            o2, o3 = (
                _C1_H * (p0i * s1r + p0r * s1i), _C1_H * (p0i * s1i - p0r * s1r),
            )
    out4[0] = o0
    out4[1] = o1
    out4[2] = o2
    out4[3] = o3


@kernel(non_polyhedral=True)
def _scaled_reg_2d_sub(
    is_helm: Int, p: Int, zr: Real, zi: Real, s: Real, rr: _R70, ri: _R70
) -> None:
    """Compute scaled ``I_n(x)/s^n`` or ``J_n(z)/s^n`` for ``n=0..p`` via Miller."""
    zm = math.hypot(zr, zi)
    if zm == 0.0:
        rr[0] = 1.0
        ri[0] = 0.0
        for n in range(1, p + 1):
            rr[n] = 0.0
            ri[n] = 0.0
    else:
        iz2, s2 = 1.0 / (zr * zr + zi * zi), s * s
        sgn, pad = (1.0 if is_helm == 0 else -1.0), (32 if is_helm == 0 else 36)
        szr, szi, zm1 = s * zr * iz2, -s * zi * iz2, (zm if zm > 1.0 else 1.0)
        nz = int(math.ceil(zm + 5.0 * math.sqrt(zm1) + float(pad)))  # noqa: RUF046
        n, qnr, qni, qcr, qci = nz if nz > p + pad else p + pad, 0.0, 0.0, 1.0, 0.0
        while n >= 1:
            if n <= p:
                rr[n] = qcr
                ri[n] = qci
            f = 2.0 * float(n)
            pr = f * (szr * qcr - szi * qci) + sgn * s2 * qnr
            pi_v = f * (szr * qci + szi * qcr) + sgn * s2 * qni
            qnr, qni, qcr, qci, n = qcr, qci, pr, pi_v, n - 1
            mq = abs(qcr) + abs(qci)
            if ((n + 1) % 16) == 0 and mq > 1.0e100:
                sc = 1.0 / mq
                qcr, qci, qnr, qni = qcr * sc, qci * sc, qnr * sc, qni * sc
                for k in range(n + 1, p + 1):
                    rr[k] = rr[k] * sc
                    ri[k] = ri[k] * sc
        rr[0] = qcr
        ri[0] = qci
        if is_helm == 0:
            se, sp = qcr, s
            for k in range(1, p + 1):
                se, sp = se + 2.0 * sp * rr[k], sp * s
            sn = math.exp(zr) / se
            for n2 in range(p + 1):
                rr[n2] = rr[n2] * sn
                ri[n2] = 0.0
        else:
            nr, ni, s2m, m = qcr, qci, s2, 2
            while m <= p:
                nr, ni = nr + 2.0 * s2m * rr[m], ni + 2.0 * s2m * ri[m]
                s2m, m = s2m * s2, m + 2
            in2 = 1.0 / (nr * nr + ni * ni)
            scr, sci = nr * in2, -ni * in2
            for n2 in range(p + 1):
                ar, ai = rr[n2], ri[n2]
                rr[n2] = ar * scr - ai * sci
                ri[n2] = ar * sci + ai * scr


@kernel(non_polyhedral=True)
def _p2p_2d_range_sub(
    is_helm: Int, has_chg: Int, has_dip: Int, pg: Int, kr_val: Real, ki_val: Real,
    sc_re: Real, sc_im: Real, t0: Int, t1: Int, s0: Int, s1: Int, k_cheb: _KCheb,
    h_quad: _HQuad, tx: _Rt, ty: _Rt, sx: _Rs, sy: _Rs, qr: _Rs, qi: _Rs,
    dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs, dyi_d: _Rs, pot_r: _Rt, pot_i: _Rt,
    gxr_o: _Rt, gxi_o: _Rt, gyr_o: _Rt, gyi_o: _Rt,
) -> None:
    """Evaluate 2D Yukawa or Helmholtz P2P on target/source ranges."""
    k01 = local_scratch((2,), Real, init=None)
    h4 = local_scratch((4,), Real, init=None)
    q2r, q2i = kr_val * kr_val - ki_val * ki_val, 2.0 * kr_val * ki_val
    for i in range(t0, t1):
        xi, yi, upr, upi, gxr, gxi, gyr, gyi = tx[i], ty[i], 0., 0., 0., 0., 0., 0.
        for j in range(s0, s1):
            dx, dy = xi - sx[j], yi - sy[j]
            r2 = dx * dx + dy * dy
            if r2 <= 0.0:
                continue
            r = math.sqrt(r2)
            ir, ir2 = 1.0 / r, 1.0 / r2
            h0r, h0i, k1r, k1i, w2r, w2i = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if is_helm == 0:
                kr = kr_val * r
                _bessel_k01_sub(kr, k_cheb, k01)
                h0r, h0i, k1r, k1i = k01[0], 0.0, kr_val * k01[1] * ir, 0.0
                w2r = kr_val * kr_val * (k01[0] + (2.0 / kr) * k01[1]) * ir2
            else:
                zr, zi = kr_val * r, ki_val * r
                _hankel1_01_sub(zr, zi, h_quad, h4)
                h0r, h0i, h1r, h1i = h4[0], h4[1], h4[2], h4[3]
                a1, b1, a2, b2 = kr_val * ir, ki_val * ir, q2r * ir2, q2i * ir2
                k1r, k1i = a1 * h1r - b1 * h1i, a1 * h1i + b1 * h1r
                iz2 = 1.0 / (zr * zr + zi * zi)
                tr, ti = 2.0 * zr * iz2, -2.0 * zi * iz2
                h2r, h2i = (tr * h1r - ti * h1i) - h0r, (tr * h1i + ti * h1r) - h0i
                w2r, w2i = a2 * h2r - b2 * h2i, a2 * h2i + b2 * h2r
            if has_chg != 0:
                qjr, qji = qr[j], (qi[j] if is_helm != 0 else 0.0)
                upr, upi = upr + qjr * h0r - qji * h0i, upi + qjr * h0i + qji * h0r
                if pg == 2:
                    fr, fi = -(qjr * k1r - qji * k1i), -(qjr * k1i + qji * k1r)
                    gxr, gxi = gxr + fr * dx, gxi + fi * dx
                    gyr, gyi = gyr + fr * dy, gyi + fi * dy
            if has_dip != 0:
                dxr, dyr = dxr_d[j], dyr_d[j]
                dxi = dxi_d[j] if is_helm != 0 else 0.0
                dyi = dyi_d[j] if is_helm != 0 else 0.0
                ddr, ddi = dxr * dx + dyr * dy, dxi * dx + dyi * dy
                upr, upi = upr + k1r * ddr - k1i * ddi, upi + k1r * ddi + k1i * ddr
                if pg == 2:
                    c2r, c2i = w2r * ddr - w2i * ddi, w2r * ddi + w2i * ddr
                    gxr = gxr + (k1r * dxr - k1i * dxi) - c2r * dx
                    gxi = gxi + (k1r * dxi + k1i * dxr) - c2i * dx
                    gyr = gyr + (k1r * dyr - k1i * dyi) - c2r * dy
                    gyi = gyi + (k1r * dyi + k1i * dyr) - c2i * dy
        im_s = sc_im if is_helm != 0 else 0.0
        pot_r[i] = pot_r[i] + sc_re * upr - im_s * upi
        if is_helm != 0:
            pot_i[i] = pot_i[i] + sc_re * upi + sc_im * upr
        if pg == 2:
            gxr_o[i] = gxr_o[i] + sc_re * gxr - im_s * gxi
            gyr_o[i] = gyr_o[i] + sc_re * gyr - im_s * gyi
            if is_helm != 0:
                gxi_o[i] = gxi_o[i] + sc_re * gxi + sc_im * gxr
                gyi_o[i] = gyi_o[i] + sc_re * gyi + sc_im * gyr


@kernel(non_polyhedral=True)
def _eval_ring_basis_sub(
    is_helm: Int, is_singular: Int, conj_angle: Int, p: Int, dx: Real, dy: Real,
    kr_val: Real, ki_val: Real, s: Real, k_cheb: _KCheb, h_quad: _HQuad,
    fr: _R144, fi: _R144,
) -> None:
    """Fill cylindrical basis ``fr[n + p + 1], fi[n + p + 1]`` for ``|n| <= p+1``."""
    br_a = local_scratch((70,), Real, init=None)
    bi_a = local_scratch((70,), Real, init=None)
    cr = local_scratch((70,), Real, init=None)
    sr = local_scratch((70,), Real, init=None)
    rho, p1 = math.hypot(dx, dy), p + 1
    c1, s1_a = (dx / rho) if rho > 0.0 else 1.0, (dy / rho) if rho > 0.0 else 0.0
    cr[0] = 1.0
    sr[0] = 0.0
    for n in range(1, p + 2):
        pc, ps = cr[n - 1], sr[n - 1]
        cr[n] = pc * c1 - ps * s1_a
        sr[n] = ps * c1 + pc * s1_a
    zr, zi, s2 = kr_val * rho, ki_val * rho, s * s
    if is_singular == 0:
        _scaled_reg_2d_sub(is_helm, p1, zr, zi, s, br_a, bi_a)
    else:
        b0r, b0i, b1r, b1i = 0.0, 0.0, 0.0, 0.0
        if is_helm == 0:
            k01 = local_scratch((2,), Real, init=None)
            _bessel_k01_sub(zr, k_cheb, k01)
            b0r, b0i, b1r, b1i = k01[0], 0.0, s * k01[1], 0.0
        else:
            h4 = local_scratch((4,), Real, init=None)
            _hankel1_01_sub(zr, zi, h_quad, h4)
            b0r, b0i, b1r, b1i = h4[0], h4[1], s * h4[2], s * h4[3]
        br_a[0] = b0r
        bi_a[0] = b0i
        br_a[1] = b1r
        bi_a[1] = b1i
        iz2, sgn = 1.0 / (zr * zr + zi * zi), (1.0 if is_helm == 0 else -1.0)
        szr, szi = s * zr * iz2, -s * zi * iz2
        for n in range(1, p1):
            f, ar, ai = 2.0 * float(n), br_a[n], bi_a[n]
            br_a[n + 1] = f * (szr * ar - szi * ai) + sgn * s2 * br_a[n - 1]
            bi_a[n + 1] = f * (szr * ai + szi * ar) + sgn * s2 * bi_a[n - 1]
    csgn = -1.0 if conj_angle != 0 else 1.0
    for n in range(-p1, p + 2):
        an = abs(n)
        sg = -1.0 if (is_helm != 0 and n < 0 and (an % 2) == 1) else 1.0
        er, ei = cr[an], ((-csgn) if n < 0 else csgn) * sr[an]
        br, bi = sg * br_a[an], sg * bi_a[an]
        fr[n + p1] = br * er - bi * ei
        fi[n + p1] = br * ei + bi * er


@kernel(non_polyhedral=True)
def _accum_ring_src_range_sub(
    is_helm: Int, is_p2l: Int, p: Int, has_chg: Int, has_dip: Int, b: Int, s0: Int,
    s1: Int, cx: Real, cy: Real, sb: Real, kr_val: Real, ki_val: Real,
    k_cheb: _KCheb, h_quad: _HQuad, sx: _Rs, sy: _Rs, qr: _Rs, qi: _Rs,
    dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs, dyi_d: _Rs, out_re: _Rm, out_im: _Rm,
) -> None:
    """Accumulate sources ``[s0, s1)`` into 2D Bessel multipole or local box *b*."""
    off, isb, sign_p = p + 1, 1.0 / sb, -1.0 if is_helm != 0 else 1.0
    kds_r, kds_i, kms_r, kms_i = kr_val * isb, ki_val * isb, kr_val * sb, ki_val * sb
    fr = local_scratch((144,), Real, init=None)
    fi = local_scratch((144,), Real, init=None)
    for idx in range(s0, s1):
        ds = -1.0 if is_p2l != 0 else 1.0
        _eval_ring_basis_sub(
            is_helm, is_p2l, 1 - is_p2l, p, ds * (sx[idx] - cx), ds * (sy[idx] - cy),
            kr_val, ki_val, sb, k_cheb, h_quad, fr, fi,
        )
        qjr = qr[idx] if has_chg != 0 else 0.0
        qji = qi[idx] if (has_chg * is_helm) != 0 else 0.0
        dxr = dxr_d[idx] if has_dip != 0 else 0.0
        dyr = dyr_d[idx] if has_dip != 0 else 0.0
        dxi = dxi_d[idx] if (has_dip * is_helm) != 0 else 0.0
        dyi = dyi_d[idx] if (has_dip * is_helm) != 0 else 0.0
        dpr_p, dpi_p = 0.5 * (dxr - dyi), 0.5 * (dxi + dyr)
        dpr_m, dpi_m = 0.5 * (dxr + dyi), 0.5 * (dxi - dyr)
        for n in range(-p, p + 1):
            an, ar, ai = abs(n), 0.0, 0.0
            ls = -1.0 if (is_p2l != 0 and is_helm == 0 and (an % 2) == 1) else 1.0
            if has_chg != 0:
                m0 = (-n if is_p2l != 0 else n) + off
                ar, ai = qjr * fr[m0] - qji * fi[m0], qjr * fi[m0] + qji * fr[m0]
            if has_dip != 0:
                m1 = (1 - n) if is_p2l != 0 else (n - 1)
                m2 = (-1 - n) if is_p2l != 0 else (n + 1)
                a1, a2 = abs(m1), abs(m2)
                u1 = (a1 > an) if is_p2l != 0 else (a1 < an)
                u2 = (a2 > an) if is_p2l != 0 else (a2 < an)
                f1r, f1i = (kds_r if u1 else kms_r), (kds_i if u1 else kms_i)
                f2r, f2i = (kds_r if u2 else kms_r), (kds_i if u2 else kms_i)
                k1, k2 = m1 + off, m2 + off
                r1, i1, r2, i2 = fr[k1], fi[k1], fr[k2], fi[k2]
                t1r, t1i = dpr_m * r1 - dpi_m * i1, dpr_m * i1 + dpi_m * r1
                t2r = sign_p * (dpr_p * r2 - dpi_p * i2)
                t2i = sign_p * (dpr_p * i2 + dpi_p * r2)
                ar = ar + (f1r * t1r - f1i * t1i) + (f2r * t2r - f2i * t2i)
                ai = ai + (f1r * t1i + f1i * t1r) + (f2r * t2i + f2i * t2r)
            out_re[b, n + p] = out_re[b, n + p] + ls * ar
            out_im[b, n + p] = out_im[b, n + p] + ls * ai


@kernel(non_polyhedral=True)
def _eval_ring_tgt_range_sub(
    is_helm: Int, is_singular: Int, p: Int, pg: Int, t0: Int, t1: Int, src_b: Int,
    cx: Real, cy: Real, sb: Real, kr_val: Real, ki_val: Real, sc_re: Real,
    sc_im: Real, k_cheb: _KCheb, h_quad: _HQuad, tx: _Rt, ty: _Rt, coef_re: _Rm,
    coef_im: _Rm, pot_r: _Rt, pot_i: _Rt, gxr_o: _Rt, gxi_o: _Rt, gyr_o: _Rt,
    gyi_o: _Rt,
) -> None:
    """Evaluate 2D Bessel multipole (M2P) or local (L2P) on ``[t0, t1)``."""
    off, isb, ys = p + 1, 1.0 / sb, -1.0 if is_singular != 0 else 1.0
    kdr, kdi, kmr, kmi = (
        0.5 * kr_val * isb, 0.5 * ki_val * isb, 0.5 * kr_val * sb, 0.5 * ki_val * sb,
    )
    fr = local_scratch((144,), Real, init=None)
    fi = local_scratch((144,), Real, init=None)
    for i in range(t0, t1):
        _eval_ring_basis_sub(
            is_helm, is_singular, 0, p, tx[i] - cx, ty[i] - cy,
            kr_val, ki_val, sb, k_cheb, h_quad, fr, fi,
        )
        upr, upi, gxr, gxi, gyr, gyi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for n in range(-p, p + 1):
            mr, mi, k0 = coef_re[src_b, n + p], coef_im[src_b, n + p], n + off
            r0, i0 = fr[k0], fi[k0]
            upr, upi = upr + mr * r0 - mi * i0, upi + mr * i0 + mi * r0
            if pg == 2:
                an, am1, ap1 = abs(n), abs(n - 1), abs(n + 1)
                um = (am1 > an) if is_singular != 0 else (am1 < an)
                up = (ap1 > an) if is_singular != 0 else (ap1 < an)
                fmr, fmi = (kdr if um else kmr), (kdi if um else kmi)
                fpr, fpi = (kdr if up else kmr), (kdi if up else kmi)
                km, kp = k0 - 1, k0 + 1
                tmr, tmi = fmr * fr[km] - fmi * fi[km], fmr * fi[km] + fmi * fr[km]
                tpr, tpi = fpr * fr[kp] - fpi * fi[kp], fpr * fi[kp] + fpi * fr[kp]
                dxr = (tmr - tpr) if is_helm != 0 else ys * (tmr + tpr)
                dxi = (tmi - tpi) if is_helm != 0 else ys * (tmi + tpi)
                dyr = -(tmi + tpi) if is_helm != 0 else ys * (tpi - tmi)
                dyi = (tmr + tpr) if is_helm != 0 else ys * (tmr - tpr)
                gxr, gxi = gxr + mr * dxr - mi * dxi, gxi + mr * dxi + mi * dxr
                gyr, gyi = gyr + mr * dyr - mi * dyi, gyi + mr * dyi + mi * dyr
        im_s = sc_im if is_helm != 0 else 0.0
        pot_r[i] = pot_r[i] + sc_re * upr - im_s * upi
        if is_helm != 0:
            pot_i[i] = pot_i[i] + sc_re * upi + sc_im * upr
        if pg == 2:
            gxr_o[i] = gxr_o[i] + sc_re * gxr - im_s * gxi
            gyr_o[i] = gyr_o[i] + sc_re * gyr - im_s * gyi
            if is_helm != 0:
                gxi_o[i] = gxi_o[i] + sc_re * gxi + sc_im * gxr
                gyi_o[i] = gyi_o[i] + sc_re * gyi + sc_im * gyr


@kernel(non_polyhedral=True)
def bessel2d_direct_p2p_knl(
    is_helm: Int, has_chg: Int, has_dip: Int, pg: Int, kr_val: Real, ki_val: Real,
    sc_re: Real, sc_im: Real, n_src: Int, k_cheb: _KCheb, h_quad: _HQuad, sx: _Rs,
    sy: _Rs, tx: _Rt, ty: _Rt, qr: _Rs, qi: _Rs, dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs,
    dyi_d: _Rs, pot_r: _Rt, pot_i: _Rt, gxr: _Rt, gxi: _Rt, gyr: _Rt, gyi: _Rt,
) -> None:
    """Direct 2D Yukawa/Helmholtz P2P over all targets."""
    for i in Fin[_nt]:
        _p2p_2d_range_sub(
            is_helm, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im, i, i + 1,
            0, n_src, k_cheb, h_quad, tx, ty, sx, sy, qr, qi, dxr_d, dxi_d, dyr_d,
            dyi_d, pot_r, pot_i, gxr, gxi, gyr, gyi,
        )


@kernel(non_polyhedral=True)
def bessel2d_list1_p2p_knl(
    is_helm: Int, has_chg: Int, has_dip: Int, pg: Int, kr_val: Real, ki_val: Real,
    sc_re: Real, sc_im: Real, k_cheb: _KCheb, h_quad: _HQuad, leaf_boxes: _Il,
    src_start: _Ib, src_end: _Ib, tgt_start: _Ib, tgt_end: _Ib, l1_offs: _Io,
    l1_boxes: _Inz, sx: _Rs, sy: _Rs, tx: _Rt, ty: _Rt, qr: _Rs, qi: _Rs,
    dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs, dyi_d: _Rs, pot_r: _Rt, pot_i: _Rt,
    gxr: _Rt, gxi: _Rt, gyr: _Rt, gyi: _Rt,
) -> None:
    """List-1 2D Yukawa/Helmholtz P2P over leaf boxes."""
    for li in Fin[_nl]:
        b = int(leaf_boxes[li])
        t0, t1 = int(tgt_start[b]), int(tgt_end[b])
        if t1 > t0:
            for k in range(int(l1_offs[b]), int(l1_offs[b + 1])):
                sb = int(l1_boxes[k])
                s0, s1 = int(src_start[sb]), int(src_end[sb])
                if s1 > s0:
                    _p2p_2d_range_sub(
                        is_helm, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                        t0, t1, s0, s1, k_cheb, h_quad, tx, ty, sx, sy, qr, qi,
                        dxr_d, dxi_d, dyr_d, dyi_d, pot_r, pot_i, gxr, gxi, gyr, gyi,
                    )


@kernel(non_polyhedral=True)
def bessel2d_p2m_knl(
    is_helm: Int, p: Int, has_chg: Int, has_dip: Int, kr_val: Real, ki_val: Real,
    k_cheb: _KCheb, h_quad: _HQuad, leaf_boxes: _Il, level: _Ib, centers: _Rc,
    s_lvl: _Rlv, src_start: _Ib, src_end: _Ib, sx: _Rs, sy: _Rs, qr: _Rs, qi: _Rs,
    dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs, dyi_d: _Rs, mp_re: _Rm, mp_im: _Rm,
) -> None:
    """2D Yukawa/Helmholtz P2M stage over leaf boxes."""
    for li in Fin[_nl]:
        b = int(leaf_boxes[li])
        s0, s1 = int(src_start[b]), int(src_end[b])
        if s1 > s0:
            _accum_ring_src_range_sub(
                is_helm, 0, p, has_chg, has_dip, b, s0, s1, centers[b, 0],
                centers[b, 1], s_lvl[int(level[b])], kr_val, ki_val, k_cheb, h_quad,
                sx, sy, qr, qi, dxr_d, dxi_d, dyr_d, dyi_d, mp_re, mp_im,
            )


@kernel(non_polyhedral=True)
def bessel2d_list3_m2p_knl(
    is_helm: Int, p: Int, has_chg: Int, has_dip: Int, pg: Int, kr_val: Real,
    ki_val: Real, sc_re: Real, sc_im: Real, l3_thresh: Int, k_cheb: _KCheb,
    h_quad: _HQuad, leaf_boxes: _Il, level: _Ib, centers: _Rc, s_lvl: _Rlv,
    src_start: _Ib, src_end: _Ib, tgt_start: _Ib, tgt_end: _Ib, l3_offs: _Io,
    l3_boxes: _Inz, sx: _Rs, sy: _Rs, tx: _Rt, ty: _Rt, qr: _Rs, qi: _Rs,
    dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs, dyi_d: _Rs, mp_re: _Rm, mp_im: _Rm,
    pot_r: _Rt, pot_i: _Rt, gxr_out: _Rt, gxi_out: _Rt, gyr_out: _Rt, gyi_out: _Rt,
) -> None:
    """List-3 M2P (or direct P2P below *l3_thresh*) for 2D Bessel kernels."""
    for li in Fin[_nl]:
        b = int(leaf_boxes[li])
        ls, le = int(l3_offs[b]), int(l3_offs[b + 1])
        t0, t1 = int(tgt_start[b]), int(tgt_end[b])
        if le <= ls or t1 <= t0:
            continue
        for ki in range(ls, le):
            s = int(l3_boxes[ki])
            s0, s1 = int(src_start[s]), int(src_end[s])
            if s1 - s0 <= l3_thresh:
                _p2p_2d_range_sub(
                    is_helm, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im, t0,
                    t1, s0, s1, k_cheb, h_quad, tx, ty, sx, sy, qr, qi, dxr_d, dxi_d,
                    dyr_d, dyi_d, pot_r, pot_i, gxr_out, gxi_out, gyr_out, gyi_out,
                )
            else:
                _eval_ring_tgt_range_sub(
                    is_helm, 1, p, pg, t0, t1, s, centers[s, 0], centers[s, 1],
                    s_lvl[int(level[s])], kr_val, ki_val, sc_re, sc_im, k_cheb,
                    h_quad, tx, ty, mp_re, mp_im, pot_r, pot_i, gxr_out, gxi_out,
                    gyr_out, gyi_out,
                )


@kernel(non_polyhedral=True)
def bessel2d_list4_p2l_knl(
    is_helm: Int, p: Int, has_chg: Int, has_dip: Int, pg: Int, kr_val: Real,
    ki_val: Real, sc_re: Real, sc_im: Real, l4_thresh: Int, k_cheb: _KCheb,
    h_quad: _HQuad, level: _Ib, is_leaf: _Ib, centers: _Rc, s_lvl: _Rlv,
    src_start: _Ib, src_end: _Ib, tgt_start: _Ib, tgt_end: _Ib, l4_offs: _Io,
    l4_boxes: _Inz, sx: _Rs, sy: _Rs, tx: _Rt, ty: _Rt, qr: _Rs, qi: _Rs,
    dxr_d: _Rs, dxi_d: _Rs, dyr_d: _Rs, dyi_d: _Rs, lc_re: _Rm, lc_im: _Rm,
    pot_r: _Rt, pot_i: _Rt, gxr_out: _Rt, gxi_out: _Rt, gyr_out: _Rt, gyi_out: _Rt,
) -> None:
    """List-4 P2L (or direct P2P on small leaves) for 2D Bessel kernels."""
    for b in Fin[_nb]:
        ls, le = int(l4_offs[b]), int(l4_offs[b + 1])
        if le <= ls:
            continue
        t0, t1 = int(tgt_start[b]), int(tgt_end[b])
        if int(is_leaf[b]) != 0 and (t1 - t0) <= l4_thresh:
            for ki in range(ls, le):
                s = int(l4_boxes[ki])
                _p2p_2d_range_sub(
                    is_helm, has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im, t0,
                    t1, int(src_start[s]), int(src_end[s]), k_cheb, h_quad, tx, ty,
                    sx, sy, qr, qi, dxr_d, dxi_d, dyr_d, dyi_d, pot_r, pot_i,
                    gxr_out, gxi_out, gyr_out, gyi_out,
                )
            continue
        bx, by, sb = centers[b, 0], centers[b, 1], s_lvl[int(level[b])]
        for ki in range(ls, le):
            s = int(l4_boxes[ki])
            _accum_ring_src_range_sub(
                is_helm, 1, p, has_chg, has_dip, b, int(src_start[s]),
                int(src_end[s]), bx, by, sb, kr_val, ki_val, k_cheb, h_quad,
                sx, sy, qr, qi, dxr_d, dxi_d, dyr_d, dyi_d, lc_re, lc_im,
            )


@kernel(non_polyhedral=True)
def bessel2d_l2p_knl(
    is_helm: Int, p: Int, pg: Int, kr_val: Real, ki_val: Real, sc_re: Real,
    sc_im: Real, k_cheb: _KCheb, h_quad: _HQuad, leaf_boxes: _Il, level: _Ib,
    centers: _Rc, s_lvl: _Rlv, tgt_start: _Ib, tgt_end: _Ib, tx: _Rt, ty: _Rt,
    lc_re: _Rm, lc_im: _Rm, pot_r: _Rt, pot_i: _Rt,
    gxr_out: _Rt, gxi_out: _Rt, gyr_out: _Rt, gyi_out: _Rt,
) -> None:
    """2D Yukawa/Helmholtz L2P stage over leaf boxes."""
    for li in Fin[_nl]:
        b = int(leaf_boxes[li])
        t0, t1 = int(tgt_start[b]), int(tgt_end[b])
        if t1 > t0:
            _eval_ring_tgt_range_sub(
                is_helm, 0, p, pg, t0, t1, b, centers[b, 0], centers[b, 1],
                s_lvl[int(level[b])], kr_val, ki_val, sc_re, sc_im, k_cheb, h_quad,
                tx, ty, lc_re, lc_im, pot_r, pot_i,
                gxr_out, gxi_out, gyr_out, gyi_out,
            )
