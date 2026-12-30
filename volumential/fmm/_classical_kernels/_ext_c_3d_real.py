# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Freestanding C99 3D real P2P and spherical-harmonic far-field helpers."""

from __future__ import annotations


_EXT_C_3D_REAL: str = r"""/* -------------------------------------------------------------------------
 * 3D Scalar P2P & Direct Kernels (Laplace, Yukawa, Helmholtz; pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */


static inline void fast_sincos_vec(double x, double *s_out, double *c_out) {
    /* Cody-Waite range reduction to [-pi/4, pi/4] + degree-13/14 minimax
     * polynomials (accurate to < 3e-16 for |x| < 1e5, fully SIMD-vectorizable). */
    const double inv_pio2 = 0.636619772367581343075535053490057448;
    const double pio2_hi  = 1.57079632673412561417e+00;
    const double pio2_mid = 6.07710050650619224932e-11;
    const double pio2_lo  = 2.02226624879595063154e-21;
    double fn = rint(x * inv_pio2);
    int64_t q = (int64_t)fn;
    double r = ((x - fn * pio2_hi) - fn * pio2_mid) - fn * pio2_lo;
    double r2 = r * r;
    double sp = r * (1.0 + r2 * (-1.66666666666666324348e-01
                    + r2 * ( 8.33333333332248946124e-03
                    + r2 * (-1.98412698298579493134e-04
                    + r2 * ( 2.75573137070700676789e-06
                    + r2 * (-2.50507602534068634195e-08
                    + r2 *   1.58969099521155010221e-10))))));
    double cp = 1.0 + r2 * (-5.00000000000000000000e-01
                    + r2 * ( 4.16666666666666019037e-02
                    + r2 * (-1.38888888888741095749e-03
                    + r2 * ( 2.48015872894767294178e-05
                    + r2 * (-2.75573143513906633035e-07
                    + r2 * ( 2.08757232129817482790e-09
                    + r2 * (-1.13596475577881948265e-11)))))));
    int64_t q0 = q & 1;
    int64_t q1 = q & 2;
    double sv = q0 ? cp : sp;
    double cv = q0 ? -sp : cp;
    double sgn = q1 ? -1.0 : 1.0;
    *s_out = sgn * sv;
    *c_out = sgn * cv;
}

static inline void p2p_3d_real_range_pg3(
    int32_t is_yukawa, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    if (!is_yukawa && has_chg && !has_dip && pg == 3) {
        for (int32_t d = 0; d < nd; ++d) {
            const double *qd = q + (int64_t)d * ns_l;
            double *pd = pot + (int64_t)d * nt_l;
            double *gxd = grad + (int64_t)d * 3 * nt_l;
            double *gyd = gxd + nt_l;
            double *gzd = gxd + 2 * nt_l;
            double *hxxd = hess + (int64_t)d * 6 * nt_l;
            double *hxyd = hxxd + nt_l;
            double *hxzd = hxxd + 2 * nt_l;
            double *hyyd = hxxd + 3 * nt_l;
            double *hyzd = hxxd + 4 * nt_l;
            double *hzzd = hxxd + 5 * nt_l;
            for (int32_t i = t0; i < t1; ++i) {
                double txi = tx[i], tyi = ty[i], tzi = tz[i];
                double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    double mask = (r2 > 0.0) ? 1.0 : 0.0;
                    double safe_r2 = (r2 > 0.0) ? r2 : 1.0;
                    double inv_r = mask / sqrt(safe_r2);
                    double inv_r2 = inv_r * inv_r;
                    double qj = qd[j];
                    double qa0 = qj * inv_r;
                    double qa1 = -qa0 * inv_r2;
                    double qa2 = -3.0 * qa1 * inv_r2;
                    up += qa0;
                    gx += qa1 * dx;
                    gy += qa1 * dy;
                    gz += qa1 * dz;
                    hxx += qa1 + qa2 * dx * dx;
                    hxy += qa2 * dx * dy;
                    hxz += qa2 * dx * dz;
                    hyy += qa1 + qa2 * dy * dy;
                    hyz += qa2 * dy * dz;
                    hzz += qa1 + qa2 * dz * dz;
                }
                pd[i] += scale * up;
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
                gzd[i] += scale * gz;
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hxzd[i] += scale * hxz;
                hyyd[i] += scale * hyy;
                hyzd[i] += scale * hyz;
                hzzd[i] += scale * hzz;
            }
        }
        return;
    }

    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 3 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        const double *dpz = has_dip ? (dpx + 2 * ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 3 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *gzd = (pg >= 2) ? (gxd + 2 * nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hxzd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 3 * nt_l) : NULL;
        double *hyzd = (pg == 3) ? (hxxd + 4 * nt_l) : NULL;
        double *hzzd = (pg == 3) ? (hxxd + 5 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
            double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;

            #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                double mask = (r2 > 0.0) ? 1.0 : 0.0;
                double safe_r2 = (r2 > 0.0) ? r2 : 1.0;
                double r = sqrt(safe_r2);
                double inv_r = mask / r;
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;
                double inv_r7 = inv_r5 * inv_r2;
                double a0, a1, a2, a3;
                if (!is_yukawa) {
                    a0 = inv_r;
                    a1 = -inv_r3;
                    a2 = 3.0 * inv_r5;
                    a3 = -15.0 * inv_r7;
                } else {
                    double kr = kappa * r;
                    double em = exp(-kr);
                    double kr2 = kr * kr;
                    a0 = em * inv_r;
                    a1 = -(1.0 + kr) * em * inv_r3;
                    a2 = (3.0 + 3.0 * kr + kr2) * em * inv_r5;
                    a3 = -(15.0 + 15.0 * kr + 6.0 * kr2 + kr2 * kr) * em * inv_r7;
                }
                if (has_chg) {
                    double qj = qd[j];
                    up += qj * a0;
                    if (pg >= 2) {
                        gx += qj * a1 * dx;
                        gy += qj * a1 * dy;
                        gz += qj * a1 * dz;
                    }
                    if (pg == 3) {
                        double qa2 = qj * a2;
                        hxx += qj * a1 + qa2 * dx * dx;
                        hxy += qa2 * dx * dy;
                        hxz += qa2 * dx * dz;
                        hyy += qj * a1 + qa2 * dy * dy;
                        hyz += qa2 * dy * dz;
                        hzz += qj * a1 + qa2 * dz * dz;
                    }
                }
                if (has_dip) {
                    double px = dpx[j], py = dpy[j], pz = dpz[j];
                    double al = px * dx + py * dy + pz * dz;
                    up -= a1 * al;
                    if (pg >= 2) {
                        double a2al = a2 * al;
                        gx -= a1 * px + a2al * dx;
                        gy -= a1 * py + a2al * dy;
                        gz -= a1 * pz + a2al * dz;
                    }
                    if (pg == 3) {
                        double a3al = a3 * al;
                        hxx -= a2 * (al + 2.0 * px * dx) + a3al * dx * dx;
                        hxy -= a2 * (px * dy + py * dx) + a3al * dx * dy;
                        hxz -= a2 * (px * dz + pz * dx) + a3al * dx * dz;
                        hyy -= a2 * (al + 2.0 * py * dy) + a3al * dy * dy;
                        hyz -= a2 * (py * dz + pz * dy) + a3al * dy * dz;
                        hzz -= a2 * (al + 2.0 * pz * dz) + a3al * dz * dz;
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) {
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
                gzd[i] += scale * gz;
            }
            if (pg == 3) {
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hxzd[i] += scale * hxz;
                hyyd[i] += scale * hyy;
                hyzd[i] += scale * hyz;
                hzzd[i] += scale * hzz;
            }
        }
    }
}

static inline void p2p_3d_helm_range_pg3(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *qr, const double *qi,
    const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qrd = has_chg ? (qr + (int64_t)d * ns_l) : NULL;
        const double *qid = has_chg ? (qi + (int64_t)d * ns_l) : NULL;
        const double *dxrd = has_dip ? (dr + (int64_t)d * 3 * ns_l) : NULL;
        const double *dyrd = has_dip ? (dxrd + ns_l) : NULL;
        const double *dzrd = has_dip ? (dxrd + 2 * ns_l) : NULL;
        const double *dxid = has_dip ? (di + (int64_t)d * 3 * ns_l) : NULL;
        const double *dyid = has_dip ? (dxid + ns_l) : NULL;
        const double *dzid = has_dip ? (dxid + 2 * ns_l) : NULL;
        double *prd = pr + (int64_t)d * nt_l;
        double *pid = pi + (int64_t)d * nt_l;
        double *gxrd = (pg >= 2) ? (gr + (int64_t)d * 3 * nt_l) : NULL;
        double *gyrd = (pg >= 2) ? (gxrd + nt_l) : NULL;
        double *gzrd = (pg >= 2) ? (gxrd + 2 * nt_l) : NULL;
        double *gxid = (pg >= 2) ? (gi + (int64_t)d * 3 * nt_l) : NULL;
        double *gyid = (pg >= 2) ? (gxid + nt_l) : NULL;
        double *gzid = (pg >= 2) ? (gxid + 2 * nt_l) : NULL;
        double *hxxr = (pg == 3) ? (hr + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyr = (pg == 3) ? (hxxr + nt_l) : NULL;
        double *hxzr = (pg == 3) ? (hxxr + 2 * nt_l) : NULL;
        double *hyyr = (pg == 3) ? (hxxr + 3 * nt_l) : NULL;
        double *hyzr = (pg == 3) ? (hxxr + 4 * nt_l) : NULL;
        double *hzzr = (pg == 3) ? (hxxr + 5 * nt_l) : NULL;
        double *hxxi = (pg == 3) ? (hi + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyi = (pg == 3) ? (hxxi + nt_l) : NULL;
        double *hxzi = (pg == 3) ? (hxxi + 2 * nt_l) : NULL;
        double *hyyi = (pg == 3) ? (hxxi + 3 * nt_l) : NULL;
        double *hyzi = (pg == 3) ? (hxxi + 4 * nt_l) : NULL;
        double *hzzi = (pg == 3) ? (hxxi + 5 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double upr = 0.0, upi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
            double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
            double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;
                double inv_r7 = inv_r5 * inv_r2;
                /* w = -i*k*r = ki*r - i*(kr*r) */
                double wr = ki * r, wi = -kr * r;
                double em = exp(-wr);
                double ezr = em * cos(kr * r), ezi = em * sin(kr * r);
                double a0r = ezr * inv_r, a0i = ezi * inv_r;
                /* 1 + w */
                double p1r = 1.0 + wr, p1i = wi;
                double a1r = -(p1r * ezr - p1i * ezi) * inv_r3;
                double a1i = -(p1r * ezi + p1i * ezr) * inv_r3;
                double w2r = wr * wr - wi * wi, w2i = 2.0 * wr * wi;
                double p2r = 3.0 + 3.0 * wr + w2r, p2i = 3.0 * wi + w2i;
                double a2r = (p2r * ezr - p2i * ezi) * inv_r5;
                double a2i = (p2r * ezi + p2i * ezr) * inv_r5;
                double w3r = w2r * wr - w2i * wi, w3i = w2r * wi + w2i * wr;
                double p3r = 15.0 + 15.0 * wr + 6.0 * w2r + w3r;
                double p3i = 15.0 * wi + 6.0 * w2i + w3i;
                double a3r = -(p3r * ezr - p3i * ezi) * inv_r7;
                double a3i = -(p3r * ezi + p3i * ezr) * inv_r7;

                if (has_chg) {
                    double qjr = qrd[j], qji = qid[j];
                    upr += qjr * a0r - qji * a0i;
                    upi += qjr * a0i + qji * a0r;
                    if (pg >= 2) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        gxr += qa1r * dx; gxi += qa1i * dx;
                        gyr += qa1r * dy; gyi += qa1i * dy;
                        gzr += qa1r * dz; gzi += qa1i * dz;
                    }
                    if (pg == 3) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        double qa2r = qjr * a2r - qji * a2i;
                        double qa2i = qjr * a2i + qji * a2r;
                        xxr += qa1r + qa2r * dx * dx; xxi += qa1i + qa2i * dx * dx;
                        xyr += qa2r * dx * dy;        xyi += qa2i * dx * dy;
                        xzr += qa2r * dx * dz;        xzi += qa2i * dx * dz;
                        yyr += qa1r + qa2r * dy * dy; yyi += qa1i + qa2i * dy * dy;
                        yzr += qa2r * dy * dz;        yzi += qa2i * dy * dz;
                        zzr += qa1r + qa2r * dz * dz; zzi += qa1i + qa2i * dz * dz;
                    }
                }
                if (has_dip) {
                    double pxr = dxrd[j], pxi = dxid[j];
                    double pyr = dyrd[j], pyi = dyid[j];
                    double pzr = dzrd[j], pzi = dzid[j];
                    double alr = pxr * dx + pyr * dy + pzr * dz;
                    double ali = pxi * dx + pyi * dy + pzi * dz;
                    upr -= a1r * alr - a1i * ali;
                    upi -= a1r * ali + a1i * alr;
                    if (pg >= 2) {
                        double a2alr = a2r * alr - a2i * ali;
                        double a2ali = a2r * ali + a2i * alr;
                        gxr -= (a1r * pxr - a1i * pxi) + a2alr * dx;
                        gxi -= (a1r * pxi + a1i * pxr) + a2ali * dx;
                        gyr -= (a1r * pyr - a1i * pyi) + a2alr * dy;
                        gyi -= (a1r * pyi + a1i * pyr) + a2ali * dy;
                        gzr -= (a1r * pzr - a1i * pzi) + a2alr * dz;
                        gzi -= (a1r * pzi + a1i * pzr) + a2ali * dz;
                    }
                    if (pg == 3) {
                        double a3alr = a3r * alr - a3i * ali;
                        double a3ali = a3r * ali + a3i * alr;
                        double txxr = alr + 2.0 * pxr * dx, txxi = ali + 2.0 * pxi * dx;
                        double txyr = pxr * dy + pyr * dx,  txyi = pxi * dy + pyi * dx;
                        double txzr = pxr * dz + pzr * dx,  txzi = pxi * dz + pzi * dx;
                        double tyyr = alr + 2.0 * pyr * dy, tyyi = ali + 2.0 * pyi * dy;
                        double tyzr = pyr * dz + pzr * dy,  tyzi = pyi * dz + pzi * dy;
                        double tzzr = alr + 2.0 * pzr * dz, tzzi = ali + 2.0 * pzi * dz;
                        xxr -= (a2r * txxr - a2i * txxi) + a3alr * dx * dx;
                        xxi -= (a2r * txxi + a2i * txxr) + a3ali * dx * dx;
                        xyr -= (a2r * txyr - a2i * txyi) + a3alr * dx * dy;
                        xyi -= (a2r * txyi + a2i * txyr) + a3ali * dx * dy;
                        xzr -= (a2r * txzr - a2i * txzi) + a3alr * dx * dz;
                        xzi -= (a2r * txzi + a2i * txzr) + a3ali * dx * dz;
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3alr * dy * dy;
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ali * dy * dy;
                        yzr -= (a2r * tyzr - a2i * tyzi) + a3alr * dy * dz;
                        yzi -= (a2r * tyzi + a2i * tyzr) + a3ali * dy * dz;
                        zzr -= (a2r * tzzr - a2i * tzzi) + a3alr * dz * dz;
                        zzi -= (a2r * tzzi + a2i * tzzr) + a3ali * dz * dz;
                    }
                }
            }
            prd[i] += sc * upr; pid[i] += sc * upi;
            if (pg >= 2) {
                gxrd[i] += sc * gxr; gxid[i] += sc * gxi;
                gyrd[i] += sc * gyr; gyid[i] += sc * gyi;
                gzrd[i] += sc * gzr; gzid[i] += sc * gzi;
            }
            if (pg == 3) {
                hxxr[i] += sc * xxr; hxxi[i] += sc * xxi;
                hxyr[i] += sc * xyr; hxyi[i] += sc * xyi;
                hxzr[i] += sc * xzr; hxzi[i] += sc * xzi;
                hyyr[i] += sc * yyr; hyyi[i] += sc * yyi;
                hyzr[i] += sc * yzr; hyzi[i] += sc * yzi;
                hzzr[i] += sc * zzr; hzzi[i] += sc * zzi;
            }
        }
    }
}

void classical_ext_fmm3d_p2m_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip,
    double kappa, double root_extent,
    int32_t n_leaves, int32_t n_src,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy, const double *sz,
    const double *q, const double *dip,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *mp
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;
    const int32_t is_yuk = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel
    {
        double H[1600], dHx[1600], dHy[1600], dHz[1600], fn[48];
        double *dip_acc = NULL;
        if (!is_yuk && has_dip) {
            dip_acc = (double *)malloc((size_t)(3 * nd * n_sh) * sizeof(double));
        }
        #pragma omp for schedule(dynamic, 4)
        for (int32_t li = 0; li < n_leaves; ++li) {
            int32_t b = leaf_boxes[li];
            int32_t s0 = src_start[b], s1 = src_end[b];
            if (s1 <= s0) continue;
            double hb = root_extent / (double)(1LL << level[b]);
            double inv_h = 1.0 / hb;
            double kh2 = (kappa * hb) * (kappa * hb);
            double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];

            if (!is_yuk && has_dip && dip_acc) {
                memset(dip_acc, 0, (size_t)(3 * nd * n_sh) * sizeof(double));
                for (int32_t i = s0; i < s1; ++i) {
                    double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
                    double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
                    eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                    for (int32_t d = 0; d < nd; ++d) {
                        double *m_out = mp + (int64_t)b * box_stride + (int64_t)d * n_sh;
                        double *mx = dip_acc + (int64_t)(3 * d) * n_sh;
                        double *my = mx + n_sh;
                        double *mz = my + n_sh;
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        double dpx = dp[i] * inv_h;
                        double dpy = dp[ns_l + i] * inv_h;
                        double dpz = dp[2 * ns_l + i] * inv_h;
                        if (has_chg) {
                            double qj = q[(int64_t)d * ns_l + i];
                            #pragma omp simd
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                double hv = H[mu];
                                m_out[mu] += qj * hv;
                                mx[mu] += dpx * hv;
                                my[mu] += dpy * hv;
                                mz[mu] += dpz * hv;
                            }
                        } else {
                            #pragma omp simd
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                double hv = H[mu];
                                mx[mu] += dpx * hv;
                                my[mu] += dpy * hv;
                                mz[mu] += dpz * hv;
                            }
                        }
                    }
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *m_out = mp + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    const double *mx = dip_acc + (int64_t)(3 * d) * n_sh;
                    const double *my = mx + n_sh;
                    const double *mz = my + n_sh;
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, mx, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, my, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, mz, dHz);
                    #pragma omp simd
                    for (int32_t mu = 0; mu < n_sh; ++mu) {
                        m_out[mu] += dHx[mu] + dHy[mu] + dHz[mu];
                    }
                }
                continue;
            }

            for (int32_t i = s0; i < s1; ++i) {
                double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
                double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
                eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                if (is_yuk) {
                    double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                    eval_reduced_bessel_i_3d(p + (has_dip ? 1 : 0), kappa * r_phys, fn);
                }
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *m_out = mp + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qj = has_chg ? q[(int64_t)d * ns_l + i] : 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    if (has_dip) {
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        dpx = dp[i] * inv_h;
                        dpy = dp[ns_l + i] * inv_h;
                        dpz = dp[2 * ns_l + i] * inv_h;
                    }
                    if (!is_yuk) {
                        if (has_chg && has_dip) {
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                m_out[mu] += qj * H[mu] + dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu];
                            }
                        } else if (has_chg) {
                            #pragma omp simd
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                m_out[mu] += qj * H[mu];
                            }
                        } else if (has_dip) {
                            for (int32_t mu = 0; mu < n_sh; ++mu) {
                                m_out[mu] += dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu];
                            }
                        }
                    } else {
                        double ddot = dpx * xh + dpy * yh + dpz * zh;
                        for (int32_t n = 0; n <= p; ++n) {
                            double fn_n = fn[n];
                            double qf = qj * fn_n;
                            if (has_dip) {
                                qf += (kh2 * fn[n + 1] / (double)(2 * n + 3)) * ddot;
                            }
                            int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                            for (int32_t mu = s_i; mu < e_i; ++mu) {
                                double val = qf * H[mu];
                                if (has_dip) {
                                    val += fn_n * (dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu]);
                                }
                                m_out[mu] += val;
                            }
                        }
                    }
                }
            }
        }
        free(dip_acc);
    }
}

void classical_ext_fmm3d_list3_m2p_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt, int32_t list3_p2p_thresh,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip, const double *mp,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double gn[48];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_3d_real_range_pg3(
                    is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, q, dip, pot, grad, hess
                );
                continue;
            }
            double hs = root_extent / (double)(1LL << level[s]);
            double inv_hs = 1.0 / hs;
            double scx = centers[3 * s], scy = centers[3 * s + 1], scz = centers[3 * s + 2];
            double fac_pot = scale * inv_hs;
            double fac_grad = fac_pot * inv_hs;
            double fac_hess = fac_grad * inv_hs;

            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, dz = tz[i] - scz;
                double xh = dx * inv_hs, yh = dy * inv_hs, zh = dz * inv_hs;
                double r = sqrt(xh * xh + yh * yh + zh * zh);
                double inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
                if (is_yukawa) {
                    eval_reduced_bessel_k_3d(p + (pg - 1), kappa * sqrt(dx * dx + dy * dy + dz * dz), gn);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *sm = mp + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double g_n = is_yukawa ? gn[n] : 1.0;
                        double g_np1 = (pg >= 2) ? (is_yukawa ? gn[n + 1] : 1.0) : 0.0;
                        double g_np2 = (pg == 3) ? (is_yukawa ? gn[n + 2] : 1.0) : 0.0;
                        double rp_g = rp * inv_r;
                        double rp_h = rp_g * inv_r;
                        double c1 = -(double)(2 * n + 1) * g_np1;
                        double c2 = (double)((2 * n + 1) * (2 * n + 3)) * g_np2;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double sh = 0.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
                        double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double mv = sm[mu];
                            sh += mv * H[mu];
                            if (pg >= 2) {
                                sdx += mv * dHx[mu]; sdy += mv * dHy[mu]; sdz += mv * dHz[mu];
                            }
                            if (pg == 3) {
                                sxx += mv * dHxx[mu]; sxy += mv * dHxy[mu]; sxz += mv * dHxz[mu];
                                syy += mv * dHyy[mu]; syz += mv * dHyz[mu]; szz += mv * dHzz[mu];
                            }
                        }
                        up += (g_n * rp) * sh;
                        if (pg >= 2) {
                            gx += rp_g * (g_n * sdx + c1 * sh * ux);
                            gy += rp_g * (g_n * sdy + c1 * sh * uy);
                            gz += rp_g * (g_n * sdz + c1 * sh * uz);
                        }
                        if (pg == 3) {
                            hxx += rp_h * (g_n * sxx + c1 * (2.0 * ux * sdx + sh) + c2 * ux * ux * sh);
                            hxy += rp_h * (g_n * sxy + c1 * (ux * sdy + uy * sdx) + c2 * ux * uy * sh);
                            hxz += rp_h * (g_n * sxz + c1 * (ux * sdz + uz * sdx) + c2 * ux * uz * sh);
                            hyy += rp_h * (g_n * syy + c1 * (2.0 * uy * sdy + sh) + c2 * uy * uy * sh);
                            hyz += rp_h * (g_n * syz + c1 * (uy * sdz + uz * sdy) + c2 * uy * uz * sh);
                            hzz += rp_h * (g_n * szz + c1 * (2.0 * uz * sdz + sh) + c2 * uz * uz * sh);
                        }
                        rp = rp_g;
                    }
                    pot[(int64_t)d * nt_l + i] += fac_pot * up;
                    if (pg >= 2) {
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += fac_grad * gx;
                        gp[nt_l + i] += fac_grad * gy;
                        gp[2 * nt_l + i] += fac_grad * gz;
                    }
                    if (pg == 3) {
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += fac_hess * hxx;
                        hp[nt_l + i] += fac_hess * hxy;
                        hp[2 * nt_l + i] += fac_hess * hxz;
                        hp[3 * nt_l + i] += fac_hess * hyy;
                        hp[4 * nt_l + i] += fac_hess * hyz;
                        hp[5 * nt_l + i] += fac_hess * hzz;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_list4_p2l_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_boxes, int32_t n_src, int32_t n_tgt, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *is_leaf, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *loc, double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                p2p_3d_real_range_pg3(
                    is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                    t0_b, t1_b, src_start[s], src_end[s], n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, q, dip, pot, grad, hess
                );
            }
            continue;
        }
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_hb = 1.0 / hb;
        double bx = centers[3 * b], by = centers[3 * b + 1], bz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], gn[48];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = sx[j] - bx, dy = sy[j] - by, dz = sz[j] - bz;
                double xh = dx * inv_hb, yh = dy * inv_hb, zh = dz * inv_hb;
                double r = sqrt(xh * xh + yh * yh + zh * zh);
                double inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (is_yukawa) {
                    eval_reduced_bessel_k_3d(p + (has_dip ? 1 : 0), kappa * sqrt(dx * dx + dy * dy + dz * dz), gn);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qj = has_chg ? (q[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    if (has_dip) {
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        double ih2 = inv_hb * inv_hb;
                        dpx = dp[j] * ih2; dpy = dp[ns_l + j] * ih2; dpz = dp[2 * ns_l + j] * ih2;
                    }
                    double ddotu = dpx * ux + dpy * uy + dpz * uz;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double g_n = is_yukawa ? gn[n] : 1.0;
                        double w_q = qj * g_n * rp;
                        double rp_g = rp * inv_r;
                        double g_np1 = has_dip ? (is_yukawa ? gn[n + 1] : 1.0) : 0.0;
                        double w_dh = g_n * rp_g;
                        double w_dr = -(double)(2 * n + 1) * g_np1 * rp_g * ddotu;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double acc = 0.0;
                            if (has_chg) acc += w_q * H[mu];
                            if (has_dip) {
                                acc += w_dh * (dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu])
                                     + w_dr * H[mu];
                            }
                            tl[mu] += acc;
                        }
                        rp = rp_g;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_l2p_real(
    int32_t p, int32_t nd, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_leaves, int32_t n_tgt,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty, const double *tz,
    const double *loc,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double gamma = kappa * hb, gamma2 = gamma * gamma, gamma4 = gamma2 * gamma2;
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];
        double sc_g = scale * inv_h;
        double sc_h = sc_g * inv_h;

        double H[1600];
        if (!is_yukawa && pg >= 2) {
            /* Pre-differentiate loc ONCE per box -> O(n_sh) dot products per target! */
            int32_t n_deriv = (pg == 3) ? 9 : 3;
            double *ld = (double *)malloc((size_t)(n_deriv * nd * n_sh) * sizeof(double));
            for (int32_t d = 0; d < nd; ++d) {
                const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double *base = ld + (int64_t)(n_deriv * d) * n_sh;
                double *lx = base;
                double *ly = base + n_sh;
                double *lz = base + 2 * n_sh;
                apply_diff_csr_t(n_sh, dx_o, dx_c, dx_v, tl, lx);
                apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, tl, ly);
                apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, tl, lz);
                if (pg == 3) {
                    apply_diff_csr_t(n_sh, dx_o, dx_c, dx_v, lx, base + 3 * n_sh);
                    apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, lx, base + 4 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, lx, base + 5 * n_sh);
                    apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, ly, base + 6 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, ly, base + 7 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, lz, base + 8 * n_sh);
                }
            }
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double xh = (tx[i] - cx) * inv_h;
                double yh = (ty[i] - cy) * inv_h;
                double zh = (tz[i] - cz) * inv_h;
                eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                for (int32_t d = 0; d < nd; ++d) {
                    const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    const double *base = ld + (int64_t)(n_deriv * d) * n_sh;
                    const double *lx = base, *ly = base + n_sh, *lz = base + 2 * n_sh;
                    if (pg == 2) {
                        double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                        #pragma omp simd reduction(+:up,gx,gy,gz)
                        for (int32_t mu = 0; mu < n_sh; ++mu) {
                            double hv = H[mu];
                            up += tl[mu] * hv; gx += lx[mu] * hv;
                            gy += ly[mu] * hv; gz += lz[mu] * hv;
                        }
                        pot[(int64_t)d * nt_l + i] += scale * up;
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                    } else {
                        const double *lxx = base + 3 * n_sh, *lxy = base + 4 * n_sh;
                        const double *lxz = base + 5 * n_sh, *lyy = base + 6 * n_sh;
                        const double *lyz = base + 7 * n_sh, *lzz = base + 8 * n_sh;
                        double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                        double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                        #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
                        for (int32_t mu = 0; mu < n_sh; ++mu) {
                            double hv = H[mu];
                            up += tl[mu] * hv;
                            gx += lx[mu] * hv; gy += ly[mu] * hv; gz += lz[mu] * hv;
                            hxx += lxx[mu] * hv; hxy += lxy[mu] * hv; hxz += lxz[mu] * hv;
                            hyy += lyy[mu] * hv; hyz += lyz[mu] * hv; hzz += lzz[mu] * hv;
                        }
                        pot[(int64_t)d * nt_l + i] += scale * up;
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += sc_h * hxx; hp[nt_l + i] += sc_h * hxy;
                        hp[2 * nt_l + i] += sc_h * hxz; hp[3 * nt_l + i] += sc_h * hyy;
                        hp[4 * nt_l + i] += sc_h * hyz; hp[5 * nt_l + i] += sc_h * hzz;
                    }
                }
            }
            free(ld);
            continue;
        }

        double dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double fn[48];
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, dz = tz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            if (is_yukawa) {
                eval_reduced_bessel_i_3d(p + (pg - 1), kappa * sqrt(dx * dx + dy * dy + dz * dz), fn);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                if (!is_yukawa) {
                    double up = 0.0;
                    #pragma omp simd reduction(+:up)
                    for (int32_t mu = 0; mu < n_sh; ++mu) up += tl[mu] * H[mu];
                    pot[(int64_t)d * nt_l + i] += scale * up;
                } else {
                    double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                    for (int32_t n = 0; n <= p; ++n) {
                        double fn_n = fn[n];
                        double c1 = (pg >= 2) ? (gamma2 / (double)(2 * n + 3)) * fn[n + 1] : 0.0;
                        double c2 = (pg == 3) ? (gamma4 / (double)((2 * n + 3) * (2 * n + 5))) * fn[n + 2] : 0.0;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double sh = 0.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
                        double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double lv = tl[mu];
                            sh += lv * H[mu];
                            if (pg >= 2) {
                                sdx += lv * dHx[mu]; sdy += lv * dHy[mu]; sdz += lv * dHz[mu];
                            }
                            if (pg == 3) {
                                sxx += lv * dHxx[mu]; sxy += lv * dHxy[mu]; sxz += lv * dHxz[mu];
                                syy += lv * dHyy[mu]; syz += lv * dHyz[mu]; szz += lv * dHzz[mu];
                            }
                        }
                        up += fn_n * sh;
                        if (pg >= 2) {
                            gx += fn_n * sdx + c1 * sh * xh;
                            gy += fn_n * sdy + c1 * sh * yh;
                            gz += fn_n * sdz + c1 * sh * zh;
                        }
                        if (pg == 3) {
                            hxx += fn_n * sxx + c1 * (2.0 * xh * sdx + sh) + c2 * xh * xh * sh;
                            hxy += fn_n * sxy + c1 * (xh * sdy + yh * sdx) + c2 * xh * yh * sh;
                            hxz += fn_n * sxz + c1 * (xh * sdz + zh * sdx) + c2 * xh * zh * sh;
                            hyy += fn_n * syy + c1 * (2.0 * yh * sdy + sh) + c2 * yh * yh * sh;
                            hyz += fn_n * syz + c1 * (yh * sdz + zh * sdy) + c2 * yh * zh * sh;
                            hzz += fn_n * szz + c1 * (2.0 * zh * sdz + sh) + c2 * zh * zh * sh;
                        }
                    }
                    pot[(int64_t)d * nt_l + i] += scale * up;
                    if (pg >= 2) {
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                    }
                    if (pg == 3) {
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += sc_h * hxx; hp[nt_l + i] += sc_h * hxy;
                        hp[2 * nt_l + i] += sc_h * hxz; hp[3 * nt_l + i] += sc_h * hyy;
                        hp[4 * nt_l + i] += sc_h * hyz; hp[5 * nt_l + i] += sc_h * hzz;
                    }
                }
            }
        }
    }
}

"""
