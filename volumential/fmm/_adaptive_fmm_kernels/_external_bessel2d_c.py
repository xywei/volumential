# SPDX-License-Identifier: MIT
"""Embedded C99 source for 2D cylindrical Bessel/Hankel special evaluators."""

from __future__ import annotations


_ADAPTIVE_BESSEL2D_SPECIAL_C_SOURCE: str = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double AF_K0_LO[17] = {
    1.21178026048336029e+00, -2.23565260569979912e-02, 7.73418115469336242e-04,
    -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
    2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
    -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
    9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
    5.32253979452648559e-16, 6.77562581205058730e-16
};
static const double AF_K0_HI[17] = {
    1.24399065086846194e+00, -9.17485269102552917e-03, 1.44455093177430681e-04,
    -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
    4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
    -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
    3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
    9.11035952560054845e-16, 5.11029127511285249e-16
};
static const double AF_K1_LO[17] = {
    1.38721567034869420e+00, 7.57198995319939422e-02, -1.44105155647541506e-03,
    6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
    -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
    4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
    -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
    1.25063358362186741e-15, 3.86945377700238388e-16
};
static const double AF_K1_HI[17] = {
    1.28189654171869516e+00, 2.83288781304973890e-02, -2.47537067390524840e-04,
    5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
    -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
    2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
    -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
    8.78382334188726827e-16, 4.55517976280027422e-16
};
static const double AF_H_S2[28] = {
    1.55033838013672105e-04, 4.28225240807438880e-03, 2.56296142551324553e-02,
    8.71928813879458836e-02, 2.20313989892874373e-01, 4.62747139562180332e-01,
    8.56294695852853116e-01, 1.44413377250267660e+00, 2.26797078663298368e+00,
    3.36517089381337575e+00, 4.76601159696936794e+00, 6.49120485602404163e+00,
    8.54981993335039903e+00, 1.09377205679742477e+01, 1.36366057722919241e+01,
    1.66137147578860578e+01, 1.98222246101477602e+01, 2.32023358853342216e+01,
    2.66830079166141658e+01, 3.01842739053916738e+01, 3.36200373804070551e+01,
    3.69012277185208220e+01, 3.99391743145039655e+01, 4.26490475960382298e+01,
    4.49532111746024228e+01, 4.67843343650731001e+01, 4.80881373555808409e+01,
    4.88258374149617822e+01
};
static const double AF_H_WS[28] = {
    3.19300384556674352e-02, 7.36463456171695396e-02, 1.12241119365467240e-01,
    1.42016553383304045e-01, 1.54737789106630108e-01, 1.43824403969025849e-01,
    1.10966469800132861e-01, 6.86372467999949165e-02, 3.28165996488834974e-02,
    1.17234127442774529e-02, 3.04296112993053623e-03, 5.62999331549861792e-04,
    7.36550764793106490e-05, 6.84627935632562241e-06, 4.60620926605125766e-07,
    2.31791582137979610e-08, 9.13943949046350366e-10, 2.99572883581621846e-11,
    8.75479752500078356e-13, 2.46715922743036143e-14, 7.29025077047311710e-16,
    2.46079965727367346e-17, 1.03142604929997742e-18, 5.79470735517306692e-20,
    4.64809289147657931e-21, 5.53483316995751383e-22, 9.65157659911883849e-23,
    1.99285182322151276e-23
};

static inline double af_eval_cheb16(const double *c, double u) {
    double b1 = 0.0, b2 = 0.0;
    for (int k = 16; k >= 1; --k) {
        double b0 = 2.0 * u * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return u * b1 - b2 + c[0];
}

static inline void af_bessel_k01(double x, double *k0_out, double *k1_out) {
    if (x <= 2.0) {
        const double euler = 0.57721566490153286061;
        double lx = log(0.5 * x) + euler;
        double y = 0.25 * x * x;
        double term = 1.0, i0 = 1.0, k0_s = 0.0, i1 = 1.0, k1_s = 1.0, hk = 0.0;
        for (int k = 1; k <= 14; ++k) {
            double inv_k = 1.0 / (double)k;
            hk += inv_k;
            double term_i0 = term * y * inv_k * inv_k;
            i0 += term_i0;
            k0_s += term_i0 * hk;
            double term_i1 = term_i0 / (double)(k + 1);
            i1 += term_i1;
            k1_s += term_i1 * (2.0 * hk + 1.0 / (double)(k + 1));
            term = term_i0;
            if (term_i0 < 1.0e-18) break;
        }
        *k0_out = -lx * i0 + k0_s;
        *k1_out = 1.0 / x + (0.5 * x) * (lx * i1 - 0.5 * k1_s);
        return;
    }
    if (x > 700.0) {
        *k0_out = 0.0;
        *k1_out = 0.0;
        return;
    }
    double sc = exp(-x) / sqrt(x);
    double inv_x2 = 2.0 / x;
    if (x <= 8.0) {
        double u = (inv_x2 - 0.625) * (1.0 / 0.375);
        *k0_out = sc * af_eval_cheb16(AF_K0_LO, u);
        *k1_out = sc * af_eval_cheb16(AF_K1_LO, u);
    } else {
        double u = (inv_x2 - 0.125) * 8.0;
        *k0_out = sc * af_eval_cheb16(AF_K0_HI, u);
        *k1_out = sc * af_eval_cheb16(AF_K1_HI, u);
    }
}

static inline void af_csqrt(double ar, double ai, double *rr, double *ri) {
    double mag = hypot(ar, ai);
    if (ar >= 0.0) {
        double u = sqrt(0.5 * (mag + ar));
        *rr = u;
        *ri = (u > 0.0) ? (0.5 * ai / u) : 0.0;
    } else {
        double v = sqrt(0.5 * (mag - ar));
        if (ai < 0.0) v = -v;
        *rr = (v != 0.0) ? (0.5 * ai / v) : 0.0;
        *ri = v;
    }
}

static inline void af_hankel1_01(
    double zr, double zi,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    double zmag = hypot(zr, zi);
    if (zmag <= 6.0) {
        const double euler = 0.57721566490153286061;
        const double two_over_pi = 2.0 / M_PI;
        double yr = -0.25 * (zr * zr - zi * zi);
        double yi = -0.5 * zr * zi;
        double tr = 1.0, ti = 0.0, j0r = 1.0, j0i = 0.0, s0r = 0.0, s0i = 0.0;
        double j1r = 1.0, j1i = 0.0, s1r = 1.0, s1i = 0.0, hk = 0.0;
        for (int k = 1; k <= 26; ++k) {
            double inv_k = 1.0 / (double)k;
            hk += inv_k;
            double nr = (tr * yr - ti * yi) * (inv_k * inv_k);
            double ni = (tr * yi + ti * yr) * (inv_k * inv_k);
            j0r += nr; j0i += ni;
            s0r += nr * hk; s0i += ni * hk;
            double inv_kp1 = 1.0 / (double)(k + 1);
            double n1r = nr * inv_kp1, n1i = ni * inv_kp1;
            j1r += n1r; j1i += n1i;
            double h_sum = 2.0 * hk + inv_kp1;
            s1r += n1r * h_sum; s1i += n1i * h_sum;
            tr = nr; ti = ni;
            if (fabs(tr) + fabs(ti) < 1.0e-18) break;
        }
        double J1r = 0.5 * (zr * j1r - zi * j1i);
        double J1i = 0.5 * (zr * j1i + zi * j1r);
        double lr = log(0.5 * zmag) + euler;
        double li = atan2(zi, zr);
        double y0r = two_over_pi * (lr * j0r - li * j0i - s0r);
        double y0i = two_over_pi * (lr * j0i + li * j0r - s0i);
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2, izi = -zi * inv_z2;
        double q1r = 0.25 * (zr * s1r - zi * s1i);
        double q1i = 0.25 * (zr * s1i + zi * s1r);
        double y1r = two_over_pi * (-izr + lr * J1r - li * J1i - q1r);
        double y1i = two_over_pi * (-izi + lr * J1i + li * J1r - q1i);
        *h0r = j0r - y0i; *h0i = j0i + y0r;
        *h1r = J1r - y1i; *h1i = J1i + y1r;
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double iz2r = 0.5 * zi * inv_z2, iz2i = 0.5 * zr * inv_z2;
    double sum0r = 0.0, sum0i = 0.0, sum1r = 0.0, sum1i = 0.0;
    for (int q = 0; q < 28; ++q) {
        double s2 = AF_H_S2[q], ws = AF_H_WS[q];
        double sr, si;
        af_csqrt(1.0 + s2 * iz2r, s2 * iz2i, &sr, &si);
        double inv_sm2 = 1.0 / (sr * sr + si * si);
        sum0r += ws * (sr * inv_sm2); sum0i += ws * (-si * inv_sm2);
        double ws2 = ws * s2;
        sum1r += ws2 * sr; sum1i += ws2 * si;
    }
    double sqr, sqi;
    af_csqrt((2.0 / M_PI) * zr * inv_z2, -(2.0 / M_PI) * zi * inv_z2, &sqr, &sqi);
    double em = exp(-zi);
    double ph0 = zr - 0.25 * M_PI;
    double e0r = em * cos(ph0), e0i = em * sin(ph0);
    double p0r = sqr * e0r - sqi * e0i, p0i = sqr * e0i + sqi * e0r;
    double c0 = 2.0 / sqrt(M_PI), c1 = 4.0 / sqrt(M_PI);
    *h0r = c0 * (p0r * sum0r - p0i * sum0i);
    *h0i = c0 * (p0r * sum0i + p0i * sum0r);
    *h1r = c1 * (p0i * sum1r + p0r * sum1i);
    *h1i = c1 * (p0i * sum1i - p0r * sum1r);
}

static inline void af_scaled_i_2d(int32_t p, double x, double s, double *rn) {
    if (x == 0.0) {
        rn[0] = 1.0;
        for (int32_t n = 1; n <= p; ++n) rn[n] = 0.0;
        return;
    }
    double x_over_s = x / s, s2 = s * s;
    int32_t n_start = p + 32;
    int32_t nx = (int32_t)ceil(x + 5.0 * sqrt(x > 1.0 ? x : 1.0) + 32.0);
    if (nx > n_start) n_start = nx;
    double q_next = 0.0, q_curr = 1.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) rn[n] = q_curr;
        double q_prev = (2.0 * (double)n / x_over_s) * q_curr + s2 * q_next;
        q_next = q_curr; q_curr = q_prev;
        if ((n & 15) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) rn[k] *= sc;
        }
    }
    rn[0] = q_curr;
    double sum_e = rn[0], sp = s;
    for (int32_t k = 1; k <= p; ++k) {
        sum_e += 2.0 * sp * rn[k];
        sp *= s;
    }
    double sc = exp(x) / sum_e;
    for (int32_t n = 0; n <= p; ++n) rn[n] *= sc;
}

static inline void af_scaled_k_2d(int32_t p, double x, double s, double *un) {
    double k0, k1;
    af_bessel_k01(x, &k0, &k1);
    un[0] = k0;
    if (p >= 1) un[1] = s * k1;
    double inv_xs = s / x, s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        un[n + 1] = s2 * un[n - 1] + (2.0 * (double)n * inv_xs) * un[n];
    }
}

static inline void af_scaled_j_2d_cplx(
    int32_t p, double zr, double zi, double s, double *rr, double *ri
) {
    double zmag = hypot(zr, zi);
    if (zmag == 0.0) {
        rr[0] = 1.0; ri[0] = 0.0;
        for (int32_t n = 1; n <= p; ++n) { rr[n] = 0.0; ri[n] = 0.0; }
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2, s2 = s * s;
    int32_t n_start = p + 36;
    int32_t nz = (int32_t)ceil(zmag + 5.0 * sqrt(zmag > 1.0 ? zmag : 1.0) + 36.0);
    if (nz > n_start) n_start = nz;
    double qnr = 0.0, qni = 0.0, qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { rr[n] = qcr; ri[n] = qci; }
        double fac = 2.0 * (double)n;
        double pr = fac * (szr * qcr - szi * qci) - s2 * qnr;
        double pi = fac * (szr * qci + szi * qcr) - s2 * qni;
        qnr = qcr; qni = qci; qcr = pr; qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { rr[k] *= sc; ri[k] *= sc; }
        }
    }
    rr[0] = qcr; ri[0] = qci;
    double nr = rr[0], ni = ri[0], s2m = s2;
    for (int32_t m = 2; m <= p; m += 2) {
        nr += 2.0 * s2m * rr[m];
        ni += 2.0 * s2m * ri[m];
        s2m *= s2;
    }
    double inv_n2 = 1.0 / (nr * nr + ni * ni);
    double scr = nr * inv_n2, sci = -ni * inv_n2;
    for (int32_t n = 0; n <= p; ++n) {
        double ar = rr[n], ai = ri[n];
        rr[n] = ar * scr - ai * sci;
        ri[n] = ar * sci + ai * scr;
    }
}

static inline void af_scaled_h1_2d_cplx(
    int32_t p, double zr, double zi, double s, double *ur, double *ui
) {
    double h0r, h0i, h1r, h1i;
    af_hankel1_01(zr, zi, &h0r, &h0i, &h1r, &h1i);
    ur[0] = h0r; ui[0] = h0i;
    if (p >= 1) { ur[1] = s * h1r; ui[1] = s * h1i; }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2, s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        double fac = 2.0 * (double)n;
        double ar = ur[n], ai = ui[n];
        ur[n + 1] = fac * (szr * ar - szi * ai) - s2 * ur[n - 1];
        ui[n + 1] = fac * (szr * ai + szi * ar) - s2 * ui[n - 1];
    }
}

static inline void af_p2p_2d_yuk_range(
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *q, const double *dx_d, const double *dy_d,
    double *pot, double *gx_out, double *gy_out
) {
    for (int32_t i = t0; i < t1; ++i) {
        double xi = tx[i], yi = ty[i];
        double up = 0.0, gx = 0.0, gy = 0.0;
        for (int32_t j = s0; j < s1; ++j) {
            double dx = xi - sx[j], dy = yi - sy[j];
            double r2 = dx * dx + dy * dy;
            if (r2 <= 0.0) continue;
            double r = sqrt(r2), inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
            double kr = kappa * r, k0, k1;
            af_bessel_k01(kr, &k0, &k1);
            double kk1_r = kappa * k1 * inv_r;
            double k2_fac = kappa * kappa * (k0 + (2.0 / kr) * k1) * inv_r2;
            if (has_chg) {
                double qj = q[j];
                up += qj * k0;
                if (pg == 2) { gx -= qj * kk1_r * dx; gy -= qj * kk1_r * dy; }
            }
            if (has_dip) {
                double dpx = dx_d[j], dpy = dy_d[j];
                double ddotr = dpx * dx + dpy * dy;
                up += kk1_r * ddotr;
                if (pg == 2) {
                    gx += kk1_r * dpx - k2_fac * ddotr * dx;
                    gy += kk1_r * dpy - k2_fac * ddotr * dy;
                }
            }
        }
        pot[i] += scale * up;
        if (pg == 2) { gx_out[i] += scale * gx; gy_out[i] += scale * gy; }
    }
}

static inline void af_p2p_2d_helm_range(
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    double k2r = kr_val * kr_val - ki_val * ki_val;
    double k2i = 2.0 * kr_val * ki_val;
    for (int32_t i = t0; i < t1; ++i) {
        double xi = tx[i], yi = ty[i];
        double upr = 0.0, upi = 0.0, gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
        for (int32_t j = s0; j < s1; ++j) {
            double dx = xi - sx[j], dy = yi - sy[j];
            double r2 = dx * dx + dy * dy;
            if (r2 <= 0.0) continue;
            double r = sqrt(r2), inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
            double zr = kr_val * r, zi = ki_val * r;
            double h0r, h0i, h1r, h1i;
            af_hankel1_01(zr, zi, &h0r, &h0i, &h1r, &h1i);
            double kh1r = (kr_val * h1r - ki_val * h1i) * inv_r;
            double kh1i = (kr_val * h1i + ki_val * h1r) * inv_r;
            double inv_z2 = 1.0 / (zr * zr + zi * zi);
            double t_r = 2.0 * zr * inv_z2, t_i = -2.0 * zi * inv_z2;
            double h2r = (t_r * h1r - t_i * h1i) - h0r;
            double h2i = (t_r * h1i + t_i * h1r) - h0i;
            double k2h2r = (k2r * h2r - k2i * h2i) * inv_r2;
            double k2h2i = (k2r * h2i + k2i * h2r) * inv_r2;
            if (has_chg) {
                double qjr = qr[j], qji = qi[j];
                upr += qjr * h0r - qji * h0i;
                upi += qjr * h0i + qji * h0r;
                if (pg == 2) {
                    double fr = -(qjr * kh1r - qji * kh1i);
                    double fi = -(qjr * kh1i + qji * kh1r);
                    gxr += fr * dx; gxi += fi * dx;
                    gyr += fr * dy; gyi += fi * dy;
                }
            }
            if (has_dip) {
                double dxr = dxr_d[j], dxi = dxi_d[j];
                double dyr = dyr_d[j], dyi = dyi_d[j];
                double ddr = dxr * dx + dyr * dy, ddi = dxi * dx + dyi * dy;
                upr += kh1r * ddr - kh1i * ddi;
                upi += kh1r * ddi + kh1i * ddr;
                if (pg == 2) {
                    double c2r = k2h2r * ddr - k2h2i * ddi;
                    double c2i = k2h2r * ddi + k2h2i * ddr;
                    gxr += (kh1r * dxr - kh1i * dxi) - c2r * dx;
                    gxi += (kh1r * dxi + kh1i * dxr) - c2i * dx;
                    gyr += (kh1r * dyr - kh1i * dyi) - c2r * dy;
                    gyi += (kh1r * dyi + kh1i * dyr) - c2i * dy;
                }
            }
        }
        pot_r[i] += sc_re * upr - sc_im * upi;
        pot_i[i] += sc_re * upi + sc_im * upr;
        if (pg == 2) {
            gxr_out[i] += sc_re * gxr - sc_im * gxi;
            gxi_out[i] += sc_re * gxi + sc_im * gxr;
            gyr_out[i] += sc_re * gyr - sc_im * gyi;
            gyi_out[i] += sc_re * gyi + sc_im * gyr;
        }
    }
}

void af_bessel2d_direct_p2p(
    int32_t is_helm, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *pot_r, double *pot_i,
    double *gxr, double *gxi, double *gyr, double *gyi
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_tgt; ++i) {
        if (!is_helm) {
            af_p2p_2d_yuk_range(
                has_chg, has_dip, pg, kr_val, sc_re, i, i + 1, 0, n_src,
                tx, ty, sx, sy, qr, dxr_d, dyr_d, pot_r, gxr, gyr
            );
        } else {
            af_p2p_2d_helm_range(
                has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                i, i + 1, 0, n_src, tx, ty, sx, sy,
                qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                pot_r, pot_i, gxr, gxi, gyr, gyi
            );
        }
    }
}

void af_bessel2d_list1_p2p(
    int32_t is_helm, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_leaves,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *pot_r, double *pot_i,
    double *gxr, double *gxi, double *gyr, double *gyi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t k = l1_offs[b]; k < l1_offs[b + 1]; ++k) {
            int32_t sb = l1_boxes[k];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            if (!is_helm) {
                af_p2p_2d_yuk_range(
                    has_chg, has_dip, pg, kr_val, sc_re, t0, t1, s0, s1,
                    tx, ty, sx, sy, qr, dxr_d, dyr_d, pot_r, gxr, gyr
                );
            } else {
                af_p2p_2d_helm_range(
                    has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                    t0, t1, s0, s1, tx, ty, sx, sy,
                    qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                    pot_r, pot_i, gxr, gxi, gyr, gyi
                );
            }
        }
    }
}

void af_bessel2d_p2m_stage(
    int32_t is_helm, int32_t p, int32_t has_chg, int32_t has_dip,
    double kr_val, double ki_val, int32_t n_leaves,
    const int32_t *leaf_boxes, const int32_t *level,
    const double *centers, const double *s_lvl,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *mp_re, double *mp_im
) {
    const int32_t n_m = 2 * p + 1;
    const double sign_p = is_helm ? -1.0 : 1.0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double rr[70], ri[70], cr[70], sr[70], fr[144], fi[144];
        double *mr = mp_re + (int64_t)b * n_m;
        double *mi = mp_im + (int64_t)b * n_m;
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy, rho = hypot(dx, dy);
            double c1 = (rho > 0.0) ? (dx / rho) : 1.0;
            double s1_a = (rho > 0.0) ? (dy / rho) : 0.0;
            cr[0] = 1.0; sr[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
            }
            if (!is_helm) {
                af_scaled_i_2d(p + 1, kr_val * rho, sb, rr);
                for (int32_t n = 0; n <= p + 1; ++n) ri[n] = 0.0;
            } else {
                af_scaled_j_2d_cplx(p + 1, kr_val * rho, ki_val * rho, sb, rr, ri);
            }
            int32_t off = p + 1;
            for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                int32_t an = n < 0 ? -n : n;
                double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                double er = cr[an], ei = (n >= 0) ? (-sr[an]) : sr[an];
                double br = sg * rr[an], bi = sg * ri[an];
                fr[n + off] = br * er - bi * ei;
                fi[n + off] = br * ei + bi * er;
            }
            if (has_chg) {
                double qjr = qr[i], qji = is_helm ? qi[i] : 0.0;
                for (int32_t n = -p; n <= p; ++n) {
                    mr[n + p] += qjr * fr[n + off] - qji * fi[n + off];
                    mi[n + p] += qjr * fi[n + off] + qji * fr[n + off];
                }
            }
            if (has_dip) {
                double dxr = dxr_d[i], dyr = dyr_d[i];
                double dxi = is_helm ? dxi_d[i] : 0.0;
                double dyi = is_helm ? dyi_d[i] : 0.0;
                double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                for (int32_t n = -p; n <= p; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                    int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                    double km_r = (am1 < an) ? kds_r : kms_r;
                    double km_i = (am1 < an) ? kds_i : kms_i;
                    double kp_r = (ap1 < an) ? kds_r : kms_r;
                    double kp_i = (ap1 < an) ? kds_i : kms_i;
                    double vmr = dpr_m * fr[n - 1 + off] - dpi_m * fi[n - 1 + off];
                    double vmi = dpr_m * fi[n - 1 + off] + dpi_m * fr[n - 1 + off];
                    double vpr = sign_p * (
                        dpr_p * fr[n + 1 + off] - dpi_p * fi[n + 1 + off]);
                    double vpi = sign_p * (
                        dpr_p * fi[n + 1 + off] + dpi_p * fr[n + 1 + off]);
                    mr[n + p] += (km_r * vmr - km_i * vmi)
                        + (kp_r * vpr - kp_i * vpi);
                    mi[n + p] += (km_r * vmi + km_i * vmr)
                        + (kp_r * vpi + kp_i * vpr);
                }
            }
        }
    }
}

void af_bessel2d_list3_m2p_stage(
    int32_t is_helm, int32_t p, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_leaves, int32_t l3_thresh,
    const int32_t *leaf_boxes, const int32_t *level,
    const double *centers, const double *s_lvl,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    const double *mp_re, const double *mp_im,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    const int32_t n_m = 2 * p + 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        double ur[70], ui[70], cr[70], sr[70], fr[144], fi[144];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= l3_thresh) {
                if (!is_helm) {
                    af_p2p_2d_yuk_range(
                        has_chg, has_dip, pg, kr_val, sc_re, t0, t1, s0, s1,
                        tx, ty, sx, sy, qr, dxr_d, dyr_d, pot_r, gxr_out, gyr_out
                    );
                } else {
                    af_p2p_2d_helm_range(
                        has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                        t0, t1, s0, s1, tx, ty, sx, sy,
                        qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                        pot_r, pot_i, gxr_out, gxi_out, gyr_out, gyi_out
                    );
                }
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double ss = s_lvl[level[s]], inv_ss = 1.0 / ss;
            double kds_r = 0.5 * kr_val * inv_ss, kds_i = 0.5 * ki_val * inv_ss;
            double kms_r = 0.5 * kr_val * ss, kms_i = 0.5 * ki_val * ss;
            const double *smr = mp_re + (int64_t)s * n_m;
            const double *smi = mp_im + (int64_t)s * n_m;
            for (int32_t i = t0; i < t1; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, r = hypot(dx, dy);
                double c1 = dx / r, s1_a = dy / r;
                cr[0] = 1.0; sr[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                    sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
                }
                if (!is_helm) {
                    af_scaled_k_2d(p + 1, kr_val * r, ss, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    af_scaled_h1_2d_cplx(p + 1, kr_val * r, ki_val * r, ss, ur, ui);
                }
                int32_t off = p + 1;
                for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                    double er = cr[an], ei = (n >= 0) ? sr[an] : -sr[an];
                    double br = sg * ur[an], bi = sg * ui[an];
                    fr[n + off] = br * er - bi * ei;
                    fi[n + off] = br * ei + bi * er;
                }
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                for (int32_t n = -p; n <= p; ++n) {
                    double mr = smr[n + p], mi = smi[n + p];
                    upr += mr * fr[n + off] - mi * fi[n + off];
                    upi += mr * fi[n + off] + mi * fr[n + off];
                    if (pg == 2) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                        int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                        double fm_r = (am1 > an) ? kds_r : kms_r;
                        double fm_i = (am1 > an) ? kds_i : kms_i;
                        double fp_r = (ap1 > an) ? kds_r : kms_r;
                        double fp_i = (ap1 > an) ? kds_i : kms_i;
                        double tmr = fm_r * fr[n - 1 + off] - fm_i * fi[n - 1 + off];
                        double tmi = fm_r * fi[n - 1 + off] + fm_i * fr[n - 1 + off];
                        double tpr = fp_r * fr[n + 1 + off] - fp_i * fi[n + 1 + off];
                        double tpi = fp_r * fi[n + 1 + off] + fp_i * fr[n + 1 + off];
                        double dxf_r = is_helm ? (tmr - tpr) : -(tmr + tpr);
                        double dxf_i = is_helm ? (tmi - tpi) : -(tmi + tpi);
                        double dyf_r = is_helm ? -(tmi + tpi) : -(tpi - tmi);
                        double dyf_i = is_helm ? (tmr + tpr) : (tpr - tmr);
                        gxr += mr * dxf_r - mi * dxf_i;
                        gxi += mr * dxf_i + mi * dxf_r;
                        gyr += mr * dyf_r - mi * dyf_i;
                        gyi += mr * dyf_i + mi * dyf_r;
                    }
                }
                pot_r[i] += sc_re * upr - sc_im * upi;
                if (is_helm) pot_i[i] += sc_re * upi + sc_im * upr;
                if (pg == 2) {
                    gxr_out[i] += sc_re * gxr - sc_im * gxi;
                    gyr_out[i] += sc_re * gyr - sc_im * gyi;
                    if (is_helm) {
                        gxi_out[i] += sc_re * gxi + sc_im * gxr;
                        gyi_out[i] += sc_re * gyi + sc_im * gyr;
                    }
                }
            }
        }
    }
}

void af_bessel2d_list4_p2l_stage(
    int32_t is_helm, int32_t p, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_boxes, int32_t l4_thresh,
    const int32_t *level, const int32_t *is_leaf,
    const double *centers, const double *s_lvl,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi,
    const double *dxr_d, const double *dxi_d,
    const double *dyr_d, const double *dyi_d,
    double *lc_re, double *lc_im,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    const int32_t n_m = 2 * p + 1;
    const double sign_p = is_helm ? -1.0 : 1.0;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (is_leaf[b] && (t1 - t0) <= l4_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                if (!is_helm) {
                    af_p2p_2d_yuk_range(
                        has_chg, has_dip, pg, kr_val, sc_re, t0, t1,
                        src_start[s], src_end[s], tx, ty, sx, sy,
                        qr, dxr_d, dyr_d, pot_r, gxr_out, gyr_out
                    );
                } else {
                    af_p2p_2d_helm_range(
                        has_chg, has_dip, pg, kr_val, ki_val, sc_re, sc_im,
                        t0, t1, src_start[s], src_end[s], tx, ty, sx, sy,
                        qr, qi, dxr_d, dxi_d, dyr_d, dyi_d,
                        pot_r, pot_i, gxr_out, gxi_out, gyr_out, gyi_out
                    );
                }
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double ur[70], ui[70], cr[70], sr[70], hr[144], hi[144];
        double *tlr = lc_re + (int64_t)b * n_m;
        double *tli = lc_im + (int64_t)b * n_m;
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = bx - sx[j], dy = by - sy[j], R = hypot(dx, dy);
                double c1 = dx / R, s1_a = dy / R;
                cr[0] = 1.0; sr[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                    sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
                }
                if (!is_helm) {
                    af_scaled_k_2d(p + 1, kr_val * R, sb, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    af_scaled_h1_2d_cplx(p + 1, kr_val * R, ki_val * R, sb, ur, ui);
                }
                int32_t off = p + 1;
                for (int32_t m = -(p + 1); m <= p + 1; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    double sg = (is_helm && m < 0 && (am & 1)) ? -1.0 : 1.0;
                    double er = cr[am], ei = (m >= 0) ? sr[am] : -sr[am];
                    double br = sg * ur[am], bi = sg * ui[am];
                    hr[m + off] = br * er - bi * ei;
                    hi[m + off] = br * ei + bi * er;
                }
                if (has_chg) {
                    double qjr = qr[j], qji = is_helm ? qi[j] : 0.0;
                    for (int32_t l = -p; l <= p; ++l) {
                        int32_t al = l < 0 ? -l : l;
                        double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                        double vr = lsgn * hr[-l + off], vi = lsgn * hi[-l + off];
                        tlr[l + p] += qjr * vr - qji * vi;
                        tli[l + p] += qjr * vi + qji * vr;
                    }
                }
                if (has_dip) {
                    double dxr = dxr_d[j], dyr = dyr_d[j];
                    double dxi = is_helm ? dxi_d[j] : 0.0;
                    double dyi = is_helm ? dyi_d[j] : 0.0;
                    double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                    double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                    for (int32_t l = -p; l <= p; ++l) {
                        int32_t al = l < 0 ? -l : l;
                        double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                        int32_t m1 = 1 - l, m2 = -1 - l;
                        int32_t a1 = m1 < 0 ? -m1 : m1;
                        int32_t a2 = m2 < 0 ? -m2 : m2;
                        double f1r = (a1 > al) ? kds_r : kms_r;
                        double f1i = (a1 > al) ? kds_i : kms_i;
                        double f2r = (a2 > al) ? kds_r : kms_r;
                        double f2i = (a2 > al) ? kds_i : kms_i;
                        double t1r = dpr_m * hr[m1 + off] - dpi_m * hi[m1 + off];
                        double t1i = dpr_m * hi[m1 + off] + dpi_m * hr[m1 + off];
                        double t2r = sign_p * (
                            dpr_p * hr[m2 + off] - dpi_p * hi[m2 + off]);
                        double t2i = sign_p * (
                            dpr_p * hi[m2 + off] + dpi_p * hr[m2 + off]);
                        tlr[l + p] += lsgn * (
                            (f1r * t1r - f1i * t1i) + (f2r * t2r - f2i * t2i));
                        tli[l + p] += lsgn * (
                            (f1r * t1i + f1i * t1r) + (f2r * t2i + f2i * t2r));
                    }
                }
            }
        }
    }
}

void af_bessel2d_l2p_stage(
    int32_t is_helm, int32_t p, int32_t pg,
    double kr_val, double ki_val, double sc_re, double sc_im,
    int32_t n_leaves,
    const int32_t *leaf_boxes, const int32_t *level,
    const double *centers, const double *s_lvl,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty,
    const double *lc_re, const double *lc_im,
    double *pot_r, double *pot_i,
    double *gxr_out, double *gxi_out, double *gyr_out, double *gyi_out
) {
    const int32_t n_m = 2 * p + 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = 0.5 * kr_val * inv_sb, kds_i = 0.5 * ki_val * inv_sb;
        double kms_r = 0.5 * kr_val * sb, kms_i = 0.5 * ki_val * sb;
        double rr[70], ri[70], cr[70], sr[70], fr[144], fi[144];
        const double *tlr = lc_re + (int64_t)b * n_m;
        const double *tli = lc_im + (int64_t)b * n_m;
        for (int32_t i = t0; i < t1; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, r = hypot(dx, dy);
            double c1 = (r > 0.0) ? (dx / r) : 1.0;
            double s1_a = (r > 0.0) ? (dy / r) : 0.0;
            cr[0] = 1.0; sr[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr[n] = cr[n - 1] * c1 - sr[n - 1] * s1_a;
                sr[n] = sr[n - 1] * c1 + cr[n - 1] * s1_a;
            }
            if (!is_helm) {
                af_scaled_i_2d(p + 1, kr_val * r, sb, rr);
                for (int32_t n = 0; n <= p + 1; ++n) ri[n] = 0.0;
            } else {
                af_scaled_j_2d_cplx(p + 1, kr_val * r, ki_val * r, sb, rr, ri);
            }
            int32_t off = p + 1;
            for (int32_t l = -(p + 1); l <= p + 1; ++l) {
                int32_t al = l < 0 ? -l : l;
                double sg = (is_helm && l < 0 && (al & 1)) ? -1.0 : 1.0;
                double er = cr[al], ei = (l >= 0) ? sr[al] : -sr[al];
                double br = sg * rr[al], bi = sg * ri[al];
                fr[l + off] = br * er - bi * ei;
                fi[l + off] = br * ei + bi * er;
            }
            double upr = 0.0, upi = 0.0, gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
            for (int32_t l = -p; l <= p; ++l) {
                double lr = tlr[l + p], li_v = tli[l + p];
                upr += lr * fr[l + off] - li_v * fi[l + off];
                upi += lr * fi[l + off] + li_v * fr[l + off];
                if (pg == 2) {
                    int32_t al = l < 0 ? -l : l;
                    int32_t am1 = (l - 1) < 0 ? -(l - 1) : (l - 1);
                    int32_t ap1 = (l + 1) < 0 ? -(l + 1) : (l + 1);
                    double fm_r = (am1 < al) ? kds_r : kms_r;
                    double fm_i = (am1 < al) ? kds_i : kms_i;
                    double fp_r = (ap1 < al) ? kds_r : kms_r;
                    double fp_i = (ap1 < al) ? kds_i : kms_i;
                    double tmr = fm_r * fr[l - 1 + off] - fm_i * fi[l - 1 + off];
                    double tmi = fm_r * fi[l - 1 + off] + fm_i * fr[l - 1 + off];
                    double tpr = fp_r * fr[l + 1 + off] - fp_i * fi[l + 1 + off];
                    double tpi = fp_r * fi[l + 1 + off] + fp_i * fr[l + 1 + off];
                    double dxf_r = is_helm ? (tmr - tpr) : (tmr + tpr);
                    double dxf_i = is_helm ? (tmi - tpi) : (tmi + tpi);
                    double dyf_r = is_helm ? -(tmi + tpi) : -(tmi - tpi);
                    double dyf_i = is_helm ? (tmr + tpr) : (tmr - tpr);
                    gxr += lr * dxf_r - li_v * dxf_i;
                    gxi += lr * dxf_i + li_v * dxf_r;
                    gyr += lr * dyf_r - li_v * dyf_i;
                    gyi += lr * dyf_i + li_v * dyf_r;
                }
            }
            pot_r[i] += sc_re * upr - sc_im * upi;
            if (is_helm) pot_i[i] += sc_re * upi + sc_im * upr;
            if (pg == 2) {
                gxr_out[i] += sc_re * gxr - sc_im * gxi;
                gyr_out[i] += sc_re * gyr - sc_im * gyi;
                if (is_helm) {
                    gxi_out[i] += sc_re * gxi + sc_im * gxr;
                    gyi_out[i] += sc_re * gyi + sc_im * gyr;
                }
            }
        }
    }
}
"""
