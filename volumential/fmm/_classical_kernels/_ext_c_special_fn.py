# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Freestanding C99 special-function helpers for classical AOT external module."""

from __future__ import annotations


_EXT_C_SPECIAL_FN: str = r"""
static inline double ext_now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return 0.0;
#endif
}


static inline double pow_int_pos(double base, int32_t e) {
    double r = 1.0;
    double b = base;
    int32_t k = e;
    while (k > 0) {
        if (k & 1) r *= b;
        b *= b;
        k >>= 1;
    }
    return r;
}

/* -------------------------------------------------------------------------
 * Special Functions (2D K0/K1, 2D H0/H1, 2D Scaled I/K/J/H,
 *                    3D Reduced i/k/j/h, 3D Schmidt Solid Harmonics + Diff)
 * ------------------------------------------------------------------------- */

static const double K0_LO[17] = {
    1.21178026048336029e+00, -2.23565260569979912e-02, 7.73418115469336242e-04,
    -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
    2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
    -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
    9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
    5.32253979452648559e-16, 6.77562581205058730e-16
};
static const double K0_HI[17] = {
    1.24399065086846194e+00, -9.17485269102552917e-03, 1.44455093177430681e-04,
    -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
    4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
    -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
    3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
    9.11035952560054845e-16, 5.11029127511285249e-16
};
static const double K1_LO[17] = {
    1.38721567034869420e+00, 7.57198995319939422e-02, -1.44105155647541506e-03,
    6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
    -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
    4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
    -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
    1.25063358362186741e-15, 3.86945377700238388e-16
};
static const double K1_HI[17] = {
    1.28189654171869516e+00, 2.83288781304973890e-02, -2.47537067390524840e-04,
    5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
    -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
    2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
    -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
    8.78382334188726827e-16, 4.55517976280027422e-16
};

static inline double eval_cheb16(const double *c, double u) {
    double b1 = 0.0, b2 = 0.0;
    for (int k = 16; k >= 1; --k) {
        double b0 = 2.0 * u * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return u * b1 - b2 + c[0];
}

static inline void bessel_k01_scalar(double x, double *k0_out, double *k1_out) {
    if (x <= 2.0) {
        const double euler = 0.57721566490153286061;
        double lx = log(0.5 * x) + euler;
        double y = 0.25 * x * x;
        double term = 1.0;
        double i0 = 1.0, k0_s = 0.0;
        double i1 = 1.0, k1_s = 1.0;
        double hk = 0.0;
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
        *k0_out = sc * eval_cheb16(K0_LO, u);
        *k1_out = sc * eval_cheb16(K1_LO, u);
    } else {
        double u = (inv_x2 - 0.125) * 8.0;
        *k0_out = sc * eval_cheb16(K0_HI, u);
        *k1_out = sc * eval_cheb16(K1_HI, u);
    }
}

static const double H_S2[28] = {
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
static const double H_WS[28] = {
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

static inline void csqrt_principal(double ar, double ai, double *rr, double *ri) {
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

static inline void hankel1_01_complex(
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
        double tr = 1.0, ti = 0.0;
        double j0r = 1.0, j0i = 0.0;
        double s0r = 0.0, s0i = 0.0;
        double j1r = 1.0, j1i = 0.0;
        double s1r = 1.0, s1i = 0.0;
        double hk = 0.0;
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
        double half_zr = 0.5 * zr, half_zi = 0.5 * zi;
        double J1r = half_zr * j1r - half_zi * j1i;
        double J1i = half_zr * j1i + half_zi * j1r;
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
        *h0r = j0r - y0i;
        *h0i = j0i + y0r;
        *h1r = J1r - y1i;
        *h1i = J1i + y1r;
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double iz2r = 0.5 * zi * inv_z2;
    double iz2i = 0.5 * zr * inv_z2;
    double sum0r = 0.0, sum0i = 0.0;
    double sum1r = 0.0, sum1i = 0.0;
    for (int q = 0; q < 28; ++q) {
        double s2 = H_S2[q];
        double ws = H_WS[q];
        double ar = 1.0 + s2 * iz2r;
        double ai = s2 * iz2i;
        double sr, si;
        csqrt_principal(ar, ai, &sr, &si);
        double inv_sm2 = 1.0 / (sr * sr + si * si);
        sum0r += ws * (sr * inv_sm2);
        sum0i += ws * (-si * inv_sm2);
        double ws2 = ws * s2;
        sum1r += ws2 * sr;
        sum1i += ws2 * si;
    }
    double fac_z_r = (2.0 / M_PI) * zr * inv_z2;
    double fac_z_i = -(2.0 / M_PI) * zi * inv_z2;
    double sqr, sqi;
    csqrt_principal(fac_z_r, fac_z_i, &sqr, &sqi);
    double em = exp(-zi);
    double ph0 = zr - 0.25 * M_PI;
    double e0r = em * cos(ph0), e0i = em * sin(ph0);
    double p0r = sqr * e0r - sqi * e0i;
    double p0i = sqr * e0i + sqi * e0r;
    double c0 = 2.0 / sqrt(M_PI);
    *h0r = c0 * (p0r * sum0r - p0i * sum0i);
    *h0i = c0 * (p0r * sum0i + p0i * sum0r);
    double p1r = p0i, p1i = -p0r;
    double c1 = 4.0 / sqrt(M_PI);
    *h1r = c1 * (p1r * sum1r - p1i * sum1i);
    *h1i = c1 * (p1r * sum1i + p1i * sum1r);
}

static inline void eval_scaled_bessel_i_2d(
    int32_t p, double x, double s, double *rn_out
) {
    if (x == 0.0) {
        rn_out[0] = 1.0;
        for (int32_t n = 1; n <= p; ++n) rn_out[n] = 0.0;
        return;
    }
    double x_over_s = x / s;
    double s2 = s * s;
    int32_t n_start = p + 32;
    int32_t nx = (int32_t)ceil(x + 5.0 * sqrt(x > 1.0 ? x : 1.0) + 32.0);
    if (nx > n_start) n_start = nx;
    double q_next = 0.0, q_curr = 1.0;
    double stack_buf[160];
    double *tmp = (p + 1 <= 160) ? stack_buf : (double *)malloc((size_t)(p + 1) * sizeof(double));
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) tmp[n] = q_curr;
        double q_prev = (2.0 * (double)n / x_over_s) * q_curr + s2 * q_next;
        q_next = q_curr;
        q_curr = q_prev;
        if ((n & 15) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) tmp[k] *= sc;
        }
    }
    tmp[0] = q_curr;
    double sum_e = tmp[0];
    double sp = s;
    for (int32_t k = 1; k <= p; ++k) {
        sum_e += 2.0 * sp * tmp[k];
        sp *= s;
    }
    double sc = exp(x) / sum_e;
    for (int32_t n = 0; n <= p; ++n) rn_out[n] = tmp[n] * sc;
    if (tmp != stack_buf) free(tmp);
}

static inline void eval_scaled_bessel_k_2d(
    int32_t p, double x, double s, double *un_out
) {
    double k0, k1;
    bessel_k01_scalar(x, &k0, &k1);
    un_out[0] = k0;
    if (p >= 1) un_out[1] = s * k1;
    double inv_xs = s / x;
    double s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        un_out[n + 1] = s2 * un_out[n - 1] + (2.0 * (double)n * inv_xs) * un_out[n];
    }
}

static inline void eval_scaled_bessel_j_2d_cplx(
    int32_t p, double zr, double zi, double s, double *rr_out, double *ri_out
) {
    double zmag = hypot(zr, zi);
    if (zmag == 0.0) {
        rr_out[0] = 1.0; ri_out[0] = 0.0;
        for (int32_t n = 1; n <= p; ++n) { rr_out[n] = 0.0; ri_out[n] = 0.0; }
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2;
    double szi = -s * zi * inv_z2;
    double s2 = s * s;
    int32_t n_start = p + 36;
    int32_t nz = (int32_t)ceil(zmag + 5.0 * sqrt(zmag > 1.0 ? zmag : 1.0) + 36.0);
    if (nz > n_start) n_start = nz;
    double qnr = 0.0, qni = 0.0;
    double qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { rr_out[n] = qcr; ri_out[n] = qci; }
        double fac = 2.0 * (double)n;
        double pr = fac * (szr * qcr - szi * qci) - s2 * qnr;
        double pi = fac * (szr * qci + szi * qcr) - s2 * qni;
        qnr = qcr; qni = qci;
        qcr = pr;  qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { rr_out[k] *= sc; ri_out[k] *= sc; }
        }
    }
    rr_out[0] = qcr; ri_out[0] = qci;
    double norm_r = rr_out[0], norm_i = ri_out[0];
    double s2m = s2;
    for (int32_t m = 2; m <= p; m += 2) {
        norm_r += 2.0 * s2m * rr_out[m];
        norm_i += 2.0 * s2m * ri_out[m];
        s2m *= s2;
    }
    double inv_n2 = 1.0 / (norm_r * norm_r + norm_i * norm_i);
    double scr = norm_r * inv_n2, sci = -norm_i * inv_n2;
    for (int32_t n = 0; n <= p; ++n) {
        double tr = rr_out[n], ti = ri_out[n];
        rr_out[n] = tr * scr - ti * sci;
        ri_out[n] = tr * sci + ti * scr;
    }
}

static inline void eval_scaled_hankel1_2d_cplx(
    int32_t p, double zr, double zi, double s, double *ur_out, double *ui_out
) {
    double h0r, h0i, h1r, h1i;
    hankel1_01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
    ur_out[0] = h0r; ui_out[0] = h0i;
    if (p >= 1) { ur_out[1] = s * h1r; ui_out[1] = s * h1i; }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2;
    double s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        double fac = 2.0 * (double)n;
        double ur = ur_out[n], ui = ui_out[n];
        ur_out[n + 1] = fac * (szr * ur - szi * ui) - s2 * ur_out[n - 1];
        ui_out[n + 1] = fac * (szr * ui + szi * ur) - s2 * ui_out[n - 1];
    }
}

static inline void eval_reduced_bessel_i_3d(int32_t p, double z, double *fn_out) {
    const double z2 = z * z;
    int32_t n_start = p + 28;
    if (z > 0.0) {
        int32_t nz = (int32_t)ceil(z + 4.5 * sqrt(z > 1.0 ? z : 1.0) + 28.0);
        if (nz > n_start) n_start = nz;
    }
    double q_next = 0.0, q_curr = 1.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) fn_out[n] = q_curr;
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double q_prev = q_curr + (coef * z2) * q_next;
        q_next = q_curr; q_curr = q_prev;
        if ((n & 31) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) fn_out[k] *= sc;
        }
    }
    fn_out[0] = q_curr;
    double f0 = (z < 1.0e-3)
        ? (1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)))
        : (sinh(z) / z);
    double sc = f0 / fn_out[0];
    for (int32_t n = 0; n <= p; ++n) fn_out[n] *= sc;
}

static inline void eval_reduced_bessel_k_3d(int32_t p, double z, double *gn_out) {
    double ez = exp(-z);
    gn_out[0] = ez;
    if (p >= 1) gn_out[1] = ez * (1.0 + z);
    double z2 = z * z;
    for (int32_t n = 1; n < p; ++n) {
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n - 1));
        gn_out[n + 1] = gn_out[n] + (coef * z2) * gn_out[n - 1];
    }
}

static inline void eval_reduced_bessel_j_3d_cplx(
    int32_t p, double zr, double zi, double *fr_out, double *fi_out
) {
    double az = hypot(zr, zi);
    if (az < 1.0e-14) {
        for (int32_t n = 0; n <= p; ++n) { fr_out[n] = 1.0; fi_out[n] = 0.0; }
        return;
    }
    double z2r = zr * zr - zi * zi;
    double z2i = 2.0 * zr * zi;
    int32_t n_start = p + 36 + (int32_t)ceil(2.0 * az);
    double qnr = 0.0, qni = 0.0;
    double qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { fr_out[n] = qcr; fi_out[n] = qci; }
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double czr = coef * z2r, czi = coef * z2i;
        double pr = qcr - (czr * qnr - czi * qni);
        double pi = qci - (czr * qni + czi * qnr);
        qnr = qcr; qni = qci;
        qcr = pr;  qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { fr_out[k] *= sc; fi_out[k] *= sc; }
        }
    }
    fr_out[0] = qcr; fi_out[0] = qci;

    double f0r, f0i, f1r, f1i;
    if (az < 0.05) {
        double z4r = z2r * z2r - z2i * z2i, z4i = 2.0 * z2r * z2i;
        double z6r = z4r * z2r - z4i * z2i, z6i = z4r * z2i + z4i * z2r;
        f0r = 1.0 - z2r / 6.0 + z4r / 120.0 - z6r / 5040.0;
        f0i =     - z2i / 6.0 + z4i / 120.0 - z6i / 5040.0;
        f1r = 1.0 - z2r / 10.0 + z4r / 280.0 - z6r / 15120.0;
        f1i =     - z2i / 10.0 + z4i / 280.0 - z6i / 15120.0;
    } else {
        /* sin(zr + i*zi) = sin(zr)*cosh(zi) + i*cos(zr)*sinh(zi) */
        double s_r = sin(zr), c_r = cos(zr);
        double sh_i = sinh(zi), ch_i = cosh(zi);
        double szr = s_r * ch_i, szi = c_r * sh_i;
        double czr = c_r * ch_i, czi = -s_r * sh_i;
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2, izi = -zi * inv_z2;
        f0r = szr * izr - szi * izi;
        f0i = szr * izi + szi * izr;
        /* f1 = 3*(sin(z)/z - cos(z)) / z^2 */
        double dr = f0r - czr, di = f0i - czi;
        double inv_z2_m2 = 1.0 / (z2r * z2r + z2i * z2i);
        double iz2r = z2r * inv_z2_m2, iz2i = -z2i * inv_z2_m2;
        f1r = 3.0 * (dr * iz2r - di * iz2i);
        f1i = 3.0 * (dr * iz2i + di * iz2r);
    }
    double n0 = f0r * f0r + f0i * f0i;
    double n1 = f1r * f1r + f1i * f1i;
    double scr, sci;
    if (n0 >= n1 || p < 1) {
        double d2 = fr_out[0] * fr_out[0] + fi_out[0] * fi_out[0];
        scr = (f0r * fr_out[0] + f0i * fi_out[0]) / d2;
        sci = (f0i * fr_out[0] - f0r * fi_out[0]) / d2;
    } else {
        double d2 = fr_out[1] * fr_out[1] + fi_out[1] * fi_out[1];
        scr = (f1r * fr_out[1] + f1i * fi_out[1]) / d2;
        sci = (f1i * fr_out[1] - f1r * fi_out[1]) / d2;
    }
    for (int32_t n = 0; n <= p; ++n) {
        double tr = fr_out[n], ti = fi_out[n];
        fr_out[n] = tr * scr - ti * sci;
        fi_out[n] = tr * sci + ti * scr;
    }
}

static inline void eval_reduced_bessel_h_3d_cplx(
    int32_t p, double zr, double zi, double *gr_out, double *gi_out
) {
    double em = exp(-zi);
    double ezr = em * cos(zr), ezi = em * sin(zr);
    gr_out[0] = ezr; gi_out[0] = ezi;
    if (p >= 1) {
        /* 1 - i*(zr + i*zi) = (1 + zi) - i*zr */
        double a = 1.0 + zi, b = -zr;
        gr_out[1] = ezr * a - ezi * b;
        gi_out[1] = ezr * b + ezi * a;
    }
    double z2r = zr * zr - zi * zi;
    double z2i = 2.0 * zr * zi;
    for (int32_t n = 1; n < p; ++n) {
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n - 1));
        double czr = coef * z2r, czi = coef * z2i;
        double pr = gr_out[n - 1], pi = gi_out[n - 1];
        gr_out[n + 1] = gr_out[n] - (czr * pr - czi * pi);
        gi_out[n + 1] = gi_out[n] - (czr * pi + czi * pr);
    }
}

static inline void eval_laplace_sh_3d(
    int32_t p, double x, double y, double z,
    const double *a_nm, const double *b_nm,
    const double *sec_c, const double *sub_c,
    double *out
) {
    const double sqrt2 = 1.41421356237309504880;
    const double r2 = x * x + y * y + z * z;
    double cm = 1.0, sm = 0.0;
    for (int32_t m = 0; m <= p; ++m) {
        if (m > 0) {
            double sc = sec_c[m];
            double nc = sc * (x * cm - y * sm);
            double ns = sc * (y * cm + x * sm);
            cm = nc; sm = ns;
        }
        double c2 = cm, s2 = sm;
        if (m == 0) {
            out[0] = c2;
        } else {
            int32_t base = m * m + 2 * m - 1;
            out[base] = sqrt2 * c2;
            out[base + 1] = sqrt2 * s2;
        }
        if (m + 1 <= p) {
            double sb = sub_c[m] * z;
            double c1 = sb * c2, s1 = sb * s2;
            int32_t n1 = m + 1;
            if (m == 0) {
                out[n1 * n1] = c1;
            } else {
                int32_t base = n1 * n1 + 2 * m - 1;
                out[base] = sqrt2 * c1;
                out[base + 1] = sqrt2 * s1;
            }
            for (int32_t n = m + 2; n <= p; ++n) {
                int32_t idx_p = n * (n + 1) + m;
                double an_z = a_nm[idx_p] * z;
                double bn_r2 = b_nm[idx_p] * r2;
                double c0 = an_z * c1 - bn_r2 * c2;
                if (m == 0) {
                    out[n * n] = c0;
                } else {
                    double s0 = an_z * s1 - bn_r2 * s2;
                    int32_t base = n * n + 2 * m - 1;
                    out[base] = sqrt2 * c0;
                    out[base + 1] = sqrt2 * s0;
                    s2 = s1; s1 = s0;
                }
                c2 = c1; c1 = c0;
            }
        }
    }
}

static inline void apply_diff_csr(
    int32_t n_sh, const int32_t *offs, const int32_t *cols, const double *vals,
    const double *in, double *out
) {
    for (int32_t r = 0; r < n_sh; ++r) {
        double acc = 0.0;
        for (int32_t k = offs[r]; k < offs[r + 1]; ++k) {
            acc += vals[k] * in[cols[k]];
        }
        out[r] = acc;
    }
}

static inline void apply_diff_csr_t(
    int32_t n_sh, const int32_t *offs, const int32_t *cols, const double *vals,
    const double *in, double *out
) {
    memset(out, 0, (size_t)n_sh * sizeof(double));
    for (int32_t r = 0; r < n_sh; ++r) {
        double v = in[r];
        if (v == 0.0) continue;
        for (int32_t k = offs[r]; k < offs[r + 1]; ++k) {
            out[cols[k]] += vals[k] * v;
        }
    }
}

"""
