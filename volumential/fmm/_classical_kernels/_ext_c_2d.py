# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Freestanding C99 2D scalar P2P and Bessel far-field helpers for classical AOT."""

from __future__ import annotations


_EXT_C_2D: str = r"""/* -------------------------------------------------------------------------
 * 2D Scalar P2P & Direct Kernels (Laplace, Yukawa, Helmholtz; pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */


static inline void p2p_2d_real_range_pg3(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double k2 = kappa * kappa;
    const double k3 = k2 * kappa;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 2 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 2 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double up = 0.0, gx = 0.0, gy = 0.0;
            double hxx = 0.0, hxy = 0.0, hyy = 0.0;

            if (kernel_id == 0) {
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j];
                    double r2 = dx * dx + dy * dy;
                    if (r2 == 0.0) continue;
                    double inv_r2 = 1.0 / r2;
                    double a0 = 0.5 * log(r2);
                    double a1 = inv_r2;
                    double a2 = -2.0 * inv_r2 * inv_r2;
                    double a3 = 8.0 * inv_r2 * inv_r2 * inv_r2;
                    if (has_chg) {
                        double qj = qd[j];
                        up += qj * a0;
                        if (pg >= 2) {
                            gx += qj * a1 * dx;
                            gy += qj * a1 * dy;
                        }
                        if (pg == 3) {
                            hxx += qj * (a1 + a2 * dx * dx);
                            hxy += qj * (a2 * dx * dy);
                            hyy += qj * (a1 + a2 * dy * dy);
                        }
                    }
                    if (has_dip) {
                        double px = dpx[j], py = dpy[j];
                        double alpha = px * dx + py * dy;
                        up -= a1 * alpha;
                        if (pg >= 2) {
                            gx -= a1 * px + a2 * alpha * dx;
                            gy -= a1 * py + a2 * alpha * dy;
                        }
                        if (pg == 3) {
                            hxx -= a2 * (alpha + 2.0 * px * dx) + a3 * alpha * dx * dx;
                            hxy -= a2 * (px * dy + py * dx) + a3 * alpha * dx * dy;
                            hyy -= a2 * (alpha + 2.0 * py * dy) + a3 * alpha * dy * dy;
                        }
                    }
                }
            } else {
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j];
                    double r2 = dx * dx + dy * dy;
                    if (r2 == 0.0) continue;
                    double r = sqrt(r2);
                    double inv_r = 1.0 / r;
                    double inv_r2 = inv_r * inv_r;
                    double kr = kappa * r;
                    double k0, k1;
                    bessel_k01_scalar(kr, &k0, &k1);
                    double a0 = k0;
                    double a1 = -kappa * k1 * inv_r;
                    double a2 = 0.0, a3 = 0.0;
                    if (pg >= 2 || has_dip) {
                        double kv2 = k0 + (2.0 / kr) * k1;
                        a2 = k2 * kv2 * inv_r2;
                        if (pg == 3 && has_dip) {
                            double kv3 = k1 + (4.0 / kr) * kv2;
                            a3 = -k3 * kv3 * inv_r2 * inv_r;
                        }
                    }
                    if (has_chg) {
                        double qj = qd[j];
                        up += qj * a0;
                        if (pg >= 2) {
                            gx += qj * a1 * dx;
                            gy += qj * a1 * dy;
                        }
                        if (pg == 3) {
                            hxx += qj * (a1 + a2 * dx * dx);
                            hxy += qj * (a2 * dx * dy);
                            hyy += qj * (a1 + a2 * dy * dy);
                        }
                    }
                    if (has_dip) {
                        double px = dpx[j], py = dpy[j];
                        double alpha = px * dx + py * dy;
                        up -= a1 * alpha;
                        if (pg >= 2) {
                            gx -= a1 * px + a2 * alpha * dx;
                            gy -= a1 * py + a2 * alpha * dy;
                        }
                        if (pg == 3) {
                            hxx -= a2 * (alpha + 2.0 * px * dx) + a3 * alpha * dx * dx;
                            hxy -= a2 * (px * dy + py * dx) + a3 * alpha * dx * dy;
                            hyy -= a2 * (alpha + 2.0 * py * dy) + a3 * alpha * dy * dy;
                        }
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) {
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
            }
            if (pg == 3) {
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hyyd[i] += scale * hyy;
            }
        }
    }
}

void classical_ext_list1_2d_yukawa(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_2d_real_range_pg3(
                kernel_id, nd, has_chg, has_dip, pg, kappa, scale,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy, q, dip,
                pot, grad, hess
            );
        }
    }
}

void classical_ext_direct_2d_yukawa(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_2d_real_range_pg3(
            kernel_id, nd, has_chg, has_dip, pg, kappa, scale,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy, q, dip,
            pot, grad, hess
        );
    }
}

static inline void p2p_2d_helm_range_pg3(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double k2r = kr * kr - ki * ki, k2i = 2.0 * kr * ki;
    const double k3r = k2r * kr - k2i * ki, k3i = k2r * ki + k2i * kr;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qrd = has_chg ? (qr + (int64_t)d * ns_l) : NULL;
        const double *qid = has_chg ? (qi + (int64_t)d * ns_l) : NULL;
        const double *dxrd = has_dip ? (dr + (int64_t)d * 2 * ns_l) : NULL;
        const double *dyrd = has_dip ? (dxrd + ns_l) : NULL;
        const double *dxid = has_dip ? (di + (int64_t)d * 2 * ns_l) : NULL;
        const double *dyid = has_dip ? (dxid + ns_l) : NULL;
        double *prd = pr + (int64_t)d * nt_l;
        double *pid = pi + (int64_t)d * nt_l;
        double *gxrd = (pg >= 2) ? (gr + (int64_t)d * 2 * nt_l) : NULL;
        double *gyrd = (pg >= 2) ? (gxrd + nt_l) : NULL;
        double *gxid = (pg >= 2) ? (gi + (int64_t)d * 2 * nt_l) : NULL;
        double *gyid = (pg >= 2) ? (gxid + nt_l) : NULL;
        double *hxxr = (pg == 3) ? (hr + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyr = (pg == 3) ? (hxxr + nt_l) : NULL;
        double *hyyr = (pg == 3) ? (hxxr + 2 * nt_l) : NULL;
        double *hxxi = (pg == 3) ? (hi + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyi = (pg == 3) ? (hxxi + nt_l) : NULL;
        double *hyyi = (pg == 3) ? (hxxi + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double upr = 0.0, upi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
            double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, yyr = 0.0, yyi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double zr = kr * r, zi = ki * r;
                double h0r, h0i, h1r, h1i;
                hankel1_01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
                /* A0 = H0, A1 = -(k/r)*H1 */
                double a0r = h0r, a0i = h0i;
                double a1r = -(kr * h1r - ki * h1i) * inv_r;
                double a1i = -(kr * h1i + ki * h1r) * inv_r;
                double a2r = 0.0, a2i = 0.0, a3r = 0.0, a3i = 0.0;
                if (pg >= 2 || has_dip) {
                    double inv_z2 = 1.0 / (zr * zr + zi * zi);
                    double izr = zr * inv_z2, izi = -zi * inv_z2;
                    /* H2 = (2/z)*H1 - H0 */
                    double h2r = 2.0 * (izr * h1r - izi * h1i) - h0r;
                    double h2i = 2.0 * (izr * h1i + izi * h1r) - h0i;
                    a2r = (k2r * h2r - k2i * h2i) * inv_r2;
                    a2i = (k2r * h2i + k2i * h2r) * inv_r2;
                    if (pg == 3 && has_dip) {
                        /* H3 = (4/z)*H2 - H1 */
                        double h3r = 4.0 * (izr * h2r - izi * h2i) - h1r;
                        double h3i = 4.0 * (izr * h2i + izi * h2r) - h1i;
                        double ir3 = inv_r2 * inv_r;
                        a3r = -(k3r * h3r - k3i * h3i) * ir3;
                        a3i = -(k3r * h3i + k3i * h3r) * ir3;
                    }
                }
                if (has_chg) {
                    double qjr = qrd[j], qji = qid[j];
                    upr += qjr * a0r - qji * a0i;
                    upi += qjr * a0i + qji * a0r;
                    if (pg >= 2) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        gxr += qa1r * dx; gxi += qa1i * dx;
                        gyr += qa1r * dy; gyi += qa1i * dy;
                    }
                    if (pg == 3) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        double qa2r = qjr * a2r - qji * a2i;
                        double qa2i = qjr * a2i + qji * a2r;
                        xxr += qa1r + qa2r * dx * dx;
                        xxi += qa1i + qa2i * dx * dx;
                        xyr += qa2r * dx * dy;
                        xyi += qa2i * dx * dy;
                        yyr += qa1r + qa2r * dy * dy;
                        yyi += qa1i + qa2i * dy * dy;
                    }
                }
                if (has_dip) {
                    double pxr = dxrd[j], pxi = dxid[j];
                    double pyr = dyrd[j], pyi = dyid[j];
                    double alr = pxr * dx + pyr * dy;
                    double ali = pxi * dx + pyi * dy;
                    upr -= a1r * alr - a1i * ali;
                    upi -= a1r * ali + a1i * alr;
                    if (pg >= 2) {
                        double a2alr = a2r * alr - a2i * ali;
                        double a2ali = a2r * ali + a2i * alr;
                        gxr -= (a1r * pxr - a1i * pxi) + a2alr * dx;
                        gxi -= (a1r * pxi + a1i * pxr) + a2ali * dx;
                        gyr -= (a1r * pyr - a1i * pyi) + a2alr * dy;
                        gyi -= (a1r * pyi + a1i * pyr) + a2ali * dy;
                    }
                    if (pg == 3) {
                        double a3alr = a3r * alr - a3i * ali;
                        double a3ali = a3r * ali + a3i * alr;
                        double txxr = alr + 2.0 * pxr * dx, txxi = ali + 2.0 * pxi * dx;
                        double txyr = pxr * dy + pyr * dx, txyi = pxi * dy + pyi * dx;
                        double tyyr = alr + 2.0 * pyr * dy, tyyi = ali + 2.0 * pyi * dy;
                        xxr -= (a2r * txxr - a2i * txxi) + a3alr * dx * dx;
                        xxi -= (a2r * txxi + a2i * txxr) + a3ali * dx * dx;
                        xyr -= (a2r * txyr - a2i * txyi) + a3alr * dx * dy;
                        xyi -= (a2r * txyi + a2i * txyr) + a3ali * dx * dy;
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3alr * dy * dy;
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ali * dy * dy;
                    }
                }
            }
            prd[i] += sc_r * upr - sc_i * upi;
            pid[i] += sc_r * upi + sc_i * upr;
            if (pg >= 2) {
                gxrd[i] += sc_r * gxr - sc_i * gxi;
                gxid[i] += sc_r * gxi + sc_i * gxr;
                gyrd[i] += sc_r * gyr - sc_i * gyi;
                gyid[i] += sc_r * gyi + sc_i * gyr;
            }
            if (pg == 3) {
                hxxr[i] += sc_r * xxr - sc_i * xxi;
                hxxi[i] += sc_r * xxi + sc_i * xxr;
                hxyr[i] += sc_r * xyr - sc_i * xyi;
                hxyi[i] += sc_r * xyi + sc_i * xyr;
                hyyr[i] += sc_r * yyr - sc_i * yyi;
                hyyi[i] += sc_r * yyi + sc_i * yyr;
            }
        }
    }
}

void classical_ext_list1_2d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki_i = l1_offs[b]; ki_i < l1_offs[b + 1]; ++ki_i) {
            int32_t sb = l1_boxes[ki_i];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_2d_helm_range_pg3(
                nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                qr, qi, dr, di, pr, pi, gr, gi, hr, hi
            );
        }
    }
}

void classical_ext_direct_2d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_2d_helm_range_pg3(
            nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy,
            qr, qi, dr, di, pr, pi, gr, gi, hr, hi
        );
    }
}

/* -------------------------------------------------------------------------
 * 2D Laplace Far-Field Engine (pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */

int32_t classical_ext_bessel2d_far_eval(
    int32_t is_helm, int32_t p, int32_t nd,
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double scale_re, double scale_im,
    double root_extent,
    int32_t n_boxes, int32_t n_leaves, int32_t max_depth,
    int32_t n_src, int32_t n_tgt,
    int32_t list3_p2p_thresh, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *children, const int32_t *is_leaf,
    const int32_t *coords_int, const double *centers,
    const int32_t *level_box_starts, const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l2_offs, const int32_t *l2_boxes,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dip_r, const double *dip_i,
    double *pot_r, double *pot_i, double *grad_r, double *grad_i,
    double *hess_r, double *hess_i, double *timings_out
) {
    const int32_t n_m = 2 * p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)n_m;
    const int64_t total_coeffs = (int64_t)n_boxes * box_stride;
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double kmag = hypot(kr_val, ki_val);
    /* k^2 / 4 and laplacian/2 = (-k^2/2 for helm, +kappa^2/2 for yukawa) */
    const double k2r = kr_val * kr_val - ki_val * ki_val;
    const double k2i = 2.0 * kr_val * ki_val;
    const double lap2_r = is_helm ? (-0.5 * k2r) : (0.5 * k2r);
    const double lap2_i = is_helm ? (-0.5 * k2i) : 0.0;

    double *mp_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *mp_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    if (!mp_re || !mp_im || !lc_re || !lc_im) {
        free(mp_re); free(mp_im); free(lc_re); free(lc_im);
        return -1;
    }

    double r_lvl[32], s_lvl[32];
    for (int32_t lv = 0; lv <= max_depth + 1; ++lv) {
        r_lvl[lv] = 0.5 * root_extent / (double)(1LL << lv);
        double ks = kmag * r_lvl[lv];
        if (ks < 1.0e-12) ks = 1.0e-12;
        s_lvl[lv] = (ks < 1.0) ? ks : 1.0;
    }

    /* 1. P2M */
    double t0 = ext_now_sec();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double rr_buf[76], ri_buf[76], cr_buf[76], sr_buf[76];
        double fr[160], fi[160];
        int32_t off = p + 1;
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy;
            double rho = hypot(dx, dy);
            double c1 = (rho > 0.0) ? (dx / rho) : 1.0;
            double s1_a = (rho > 0.0) ? (dy / rho) : 0.0;
            cr_buf[0] = 1.0; sr_buf[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr_buf[n] = cr_buf[n - 1] * c1 - sr_buf[n - 1] * s1_a;
                sr_buf[n] = sr_buf[n - 1] * c1 + cr_buf[n - 1] * s1_a;
            }
            if (!is_helm) {
                eval_scaled_bessel_i_2d(p + 1, kr_val * rho, sb, rr_buf);
                for (int32_t n = 0; n <= p + 1; ++n) ri_buf[n] = 0.0;
            } else {
                eval_scaled_bessel_j_2d_cplx(p + 1, kr_val * rho, ki_val * rho, sb, rr_buf, ri_buf);
            }
            for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                int32_t an = n < 0 ? -n : n;
                double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                double er = cr_buf[an], ei = (n >= 0) ? (-sr_buf[an]) : sr_buf[an];
                double br = sg * rr_buf[an], bi = sg * ri_buf[an];
                fr[n + off] = br * er - bi * ei;
                fi[n + off] = br * ei + bi * er;
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                if (has_chg) {
                    double qjr = qr[(int64_t)d * ns_l + i];
                    double qji = (is_helm && qi) ? qi[(int64_t)d * ns_l + i] : 0.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        double vr = fr[n + off], vi = fi[n + off];
                        mr[n + p] += qjr * vr - qji * vi;
                        mi[n + p] += qjr * vi + qji * vr;
                    }
                }
                if (has_dip) {
                    const double *dpr = dip_r + (int64_t)d * 2 * ns_l;
                    const double *dpi = (is_helm && dip_i) ? (dip_i + (int64_t)d * 2 * ns_l) : NULL;
                    double dxr = dpr[i], dyr = dpr[ns_l + i];
                    double dxi = dpi ? dpi[i] : 0.0, dyi = dpi ? dpi[ns_l + i] : 0.0;
                    double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                    double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                    double sign_p = is_helm ? -1.0 : 1.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                        int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                        double km_r = (am1 < an) ? kds_r : kms_r;
                        double km_i = (am1 < an) ? kds_i : kms_i;
                        double kp_r = (ap1 < an) ? kds_r : kms_r;
                        double kp_i = (ap1 < an) ? kds_i : kms_i;
                        double vm_r = dpr_m * fr[n - 1 + off] - dpi_m * fi[n - 1 + off];
                        double vm_i = dpr_m * fi[n - 1 + off] + dpi_m * fr[n - 1 + off];
                        double vp_r = sign_p * (dpr_p * fr[n + 1 + off] - dpi_p * fi[n + 1 + off]);
                        double vp_i = sign_p * (dpr_p * fi[n + 1 + off] + dpi_p * fr[n + 1 + off]);
                        mr[n + p] += (km_r * vm_r - km_i * vm_i) + (kp_r * vp_r - kp_i * vp_i);
                        mi[n + p] += (km_r * vm_i + km_i * vm_r) + (kp_r * vp_i + kp_i * vp_r);
                    }
                }
            }
        }
    }
    double t1 = ext_now_sec(); timings_out[0] = t1 - t0;

    /* 2. M2M */
    for (int32_t lv = max_depth - 1; lv >= 2; --lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double rp = r_lvl[lv], sp = s_lvl[lv], sc = s_lvl[lv + 1];
        double rho = 0.5 * sqrt(2.0) * rp;
        double rr_m[152], ri_m[152];
        if (!is_helm) {
            eval_scaled_bessel_i_2d(2 * p, kr_val * rho, sp, rr_m);
            for (int32_t k = 0; k <= 2 * p; ++k) ri_m[k] = 0.0;
        } else {
            eval_scaled_bessel_j_2d_cplx(2 * p, kr_val * rho, ki_val * rho, sp, rr_m, ri_m);
        }
        double *tr_m2m = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        double *ti_m2m = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        if (!tr_m2m || !ti_m2m) {
            free(tr_m2m); free(ti_m2m); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ratio = sc / sp;
        for (int32_t ch = 0; ch < 4; ++ch) {
            double dx = (ch & 1) ? 0.5 * rp : -0.5 * rp;
            double dy = (ch & 2) ? 0.5 * rp : -0.5 * rp;
            double phi = atan2(dy, dx);
            for (int32_t n = -p; n <= p; ++n) {
                int32_t an = n < 0 ? -n : n;
                for (int32_t m = -p; m <= p; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    int32_t dnm = n - m;
                    int32_t ad = dnm < 0 ? -dnm : dnm;
                    double sg = (is_helm && dnm < 0 && (ad & 1)) ? -1.0 : 1.0;
                    double sc_f = pow_int_pos(ratio, am) * pow_int_pos(sp, am + ad - an) * sg;
                    double ang = -(double)dnm * phi;
                    double ca = cos(ang), sa = sin(ang);
                    double br = sc_f * rr_m[ad], bi = sc_f * ri_m[ad];
                    int32_t idx = (ch * n_m + (n + p)) * n_m + (m + p);
                    tr_m2m[idx] = br * ca - bi * sa;
                    ti_m2m[idx] = br * sa + bi * ca;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || src_end[b] <= src_start[b]) continue;
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || src_end[c] <= src_start[c]) continue;
                const double *tr = tr_m2m + ch * n_m * n_m;
                const double *ti = ti_m2m + ch * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *cmr = mp_re + (int64_t)c * box_stride + (int64_t)d * n_m;
                    const double *cmi = mp_im + (int64_t)c * box_stride + (int64_t)d * n_m;
                    double *pmr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *pmi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    for (int32_t n = 0; n < n_m; ++n) {
                        const double *tr_r = tr + n * n_m, *ti_r = ti + n * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t m = 0; m < n_m; ++m) {
                            ar += tr_r[m] * cmr[m] - ti_r[m] * cmi[m];
                            ai += tr_r[m] * cmi[m] + ti_r[m] * cmr[m];
                        }
                        pmr[n] += ar; pmi[n] += ai;
                    }
                }
            }
        }
        free(tr_m2m); free(ti_m2m);
    }
    double t2 = ext_now_sec(); timings_out[1] = t2 - t1;

    /* 3. List-2 M2L */
    for (int32_t lv = 2; lv <= max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        if (b1 <= b0) continue;
        double h_lv = 2.0 * r_lvl[lv], sl = s_lvl[lv];
        double *m2l_r = (double *)calloc((size_t)(49 * n_m * n_m), sizeof(double));
        double *m2l_i = (double *)calloc((size_t)(49 * n_m * n_m), sizeof(double));
        if (!m2l_r || !m2l_i) {
            free(m2l_r); free(m2l_i); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ur[152], ui[152];
        for (int32_t dx_i = -3; dx_i <= 3; ++dx_i) {
            for (int32_t dy_i = -3; dy_i <= 3; ++dy_i) {
                if (dx_i >= -1 && dx_i <= 1 && dy_i >= -1 && dy_i <= 1) continue;
                int32_t slot = (dx_i + 3) * 7 + (dy_i + 3);
                double rx = (double)dx_i * h_lv, ry = (double)dy_i * h_lv;
                double R = hypot(rx, ry), alpha = atan2(ry, rx);
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(2 * p, kr_val * R, sl, ur);
                    for (int32_t k = 0; k <= 2 * p; ++k) ui[k] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(2 * p, kr_val * R, ki_val * R, sl, ur, ui);
                }
                double *tr = m2l_r + slot * n_m * n_m, *ti = m2l_i + slot * n_m * n_m;
                for (int32_t l = -p; l <= p; ++l) {
                    int32_t al = l < 0 ? -l : l;
                    double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t dnl = n - l, ad = dnl < 0 ? -dnl : dnl;
                        double sg = (is_helm && dnl < 0 && (ad & 1)) ? -1.0 : 1.0;
                        double cf = lsgn * sg * pow_int_pos(sl, al + an - ad);
                        double ang = (double)dnl * alpha;
                        double ca = cos(ang), sa = sin(ang);
                        double br = cf * ur[ad], bi = cf * ui[ad];
                        tr[(l + p) * n_m + (n + p)] = br * ca - bi * sa;
                        ti[(l + p) * n_m + (n + p)] = br * sa + bi * ca;
                    }
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t ls = l2_offs[b], le = l2_offs[b + 1];
            if (le <= ls) continue;
            int32_t bix = coords_int[2 * b], biy = coords_int[2 * b + 1];
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l2_boxes[ki_i];
                int32_t dx_i = bix - coords_int[2 * s], dy_i = biy - coords_int[2 * s + 1];
                int32_t slot = (dx_i + 3) * 7 + (dy_i + 3);
                const double *tr = m2l_r + slot * n_m * n_m, *ti = m2l_i + slot * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_m;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_m;
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    for (int32_t l = 0; l < n_m; ++l) {
                        const double *tr_r = tr + l * n_m, *ti_r = ti + l * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t n = 0; n < n_m; ++n) {
                            ar += tr_r[n] * smr[n] - ti_r[n] * smi[n];
                            ai += tr_r[n] * smi[n] + ti_r[n] * smr[n];
                        }
                        tlr[l] += ar; tli[l] += ai;
                    }
                }
            }
        }
        free(m2l_r); free(m2l_i);
    }
    double t3 = ext_now_sec(); timings_out[2] = t3 - t2;

    /* 4. List-3 M2P (pg = 1, 2, 3) */
    const int32_t pad = (pg == 3) ? 2 : 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l3_boxes[ki_i];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                if (!is_helm) {
                    p2p_2d_real_range_pg3(
                        1, nd, has_chg, has_dip, pg, kr_val, scale_re,
                        t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                        qr, dip_r, pot_r, grad_r, hess_r
                    );
                } else {
                    p2p_2d_helm_range_pg3(
                        nd, has_chg, has_dip, pg, kr_val, ki_val, scale_re, scale_im,
                        t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                        qr, qi, dip_r, dip_i, pot_r, pot_i, grad_r, grad_i, hess_r, hess_i
                    );
                }
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double ss = s_lvl[level[s]], inv_ss = 1.0 / ss;
            double ss2 = ss * ss, inv_ss2 = inv_ss * inv_ss;
            double kds_r = 0.5 * kr_val * inv_ss, kds_i = 0.5 * ki_val * inv_ss;
            double kms_r = 0.5 * kr_val * ss, kms_i = 0.5 * ki_val * ss;
            double qk2_r = 0.25 * k2r, qk2_i = 0.25 * k2i;
            double ur[78], ui[78], cr_b[78], sr_b[78];
            double fr[164], fi[164];
            int32_t off = p + pad;
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy;
                double r = hypot(dx, dy);
                double c1 = dx / r, s1_a = dy / r;
                cr_b[0] = 1.0; sr_b[0] = 0.0;
                for (int32_t n = 1; n <= p + pad; ++n) {
                    cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                    sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
                }
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(p + pad, kr_val * r, ss, ur);
                    for (int32_t n = 0; n <= p + pad; ++n) ui[n] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(p + pad, kr_val * r, ki_val * r, ss, ur, ui);
                }
                for (int32_t n = -(p + pad); n <= p + pad; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                    double er = cr_b[an], ei = (n >= 0) ? sr_b[an] : -sr_b[an];
                    double br = sg * ur[an], bi = sg * ui[an];
                    fr[n + off] = br * er - bi * ei;
                    fi[n + off] = br * ei + bi * er;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_m;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_m;
                    double upr = 0.0, upi = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                    double dz2r = 0.0, dz2i = 0.0, dzb2r = 0.0, dzb2i = 0.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        double mr = smr[n + p], mi = smi[n + p];
                        double vr = fr[n + off], vi = fi[n + off];
                        upr += mr * vr - mi * vi;
                        upi += mr * vi + mi * vr;
                        if (pg >= 2) {
                            int32_t an = n < 0 ? -n : n;
                            int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                            int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                            double fm_r = (am1 > an) ? kds_r : kms_r;
                            double fm_i = (am1 > an) ? kds_i : kms_i;
                            double fp_r = (ap1 > an) ? kds_r : kms_r;
                            double fp_i = (ap1 > an) ? kds_i : kms_i;
                            double tm_r = fm_r * fr[n - 1 + off] - fm_i * fi[n - 1 + off];
                            double tm_i = fm_r * fi[n - 1 + off] + fm_i * fr[n - 1 + off];
                            double tp_r = fp_r * fr[n + 1 + off] - fp_i * fi[n + 1 + off];
                            double tp_i = fp_r * fi[n + 1 + off] + fp_i * fr[n + 1 + off];
                            double dx_fr, dx_fi, dy_fr, dy_fi;
                            if (is_helm) {
                                dx_fr = tm_r - tp_r; dx_fi = tm_i - tp_i;
                                dy_fr = -(tm_i + tp_i); dy_fi = tm_r + tp_r;
                            } else {
                                dx_fr = -(tm_r + tp_r); dx_fi = -(tm_i + tp_i);
                                dy_fr = -(tp_i - tm_i); dy_fi = tp_r - tm_r;
                            }
                            gxr += mr * dx_fr - mi * dx_fi;
                            gxi += mr * dx_fi + mi * dx_fr;
                            gyr += mr * dy_fr - mi * dy_fi;
                            gyi += mr * dy_fi + mi * dy_fr;
                        }
                        if (pg == 3) {
                            int32_t an = n < 0 ? -n : n;
                            int32_t am2 = (n - 2) < 0 ? -(n - 2) : (n - 2);
                            int32_t ap2 = (n + 2) < 0 ? -(n + 2) : (n + 2);
                            double sm2 = (am2 == an) ? 1.0 : ((am2 > an) ? inv_ss2 : ss2);
                            double sp2 = (ap2 == an) ? 1.0 : ((ap2 > an) ? inv_ss2 : ss2);
                            double wm_r = sm2 * (qk2_r * fr[n - 2 + off] - qk2_i * fi[n - 2 + off]);
                            double wm_i = sm2 * (qk2_r * fi[n - 2 + off] + qk2_i * fr[n - 2 + off]);
                            double wp_r = sp2 * (qk2_r * fr[n + 2 + off] - qk2_i * fi[n + 2 + off]);
                            double wp_i = sp2 * (qk2_r * fi[n + 2 + off] + qk2_i * fr[n + 2 + off]);
                            dz2r += mr * wm_r - mi * wm_i;
                            dz2i += mr * wm_i + mi * wm_r;
                            dzb2r += mr * wp_r - mi * wp_i;
                            dzb2i += mr * wp_i + mi * wp_r;
                        }
                    }
                    pot_r[(int64_t)d * nt_l + i] += scale_re * upr - scale_im * upi;
                    if (is_helm && pot_i) pot_i[(int64_t)d * nt_l + i] += scale_re * upi + scale_im * upr;
                    if (pg >= 2) {
                        double *gpr = grad_r + (int64_t)d * 2 * nt_l;
                        gpr[i] += scale_re * gxr - scale_im * gxi;
                        gpr[nt_l + i] += scale_re * gyr - scale_im * gyi;
                        if (is_helm && grad_i) {
                            double *gpi = grad_i + (int64_t)d * 2 * nt_l;
                            gpi[i] += scale_re * gxi + scale_im * gxr;
                            gpi[nt_l + i] += scale_re * gyi + scale_im * gyr;
                        }
                    }
                    if (pg == 3) {
                        double l2u_r = lap2_r * upr - lap2_i * upi;
                        double l2u_i = lap2_r * upi + lap2_i * upr;
                        double s_r = dz2r + dzb2r, s_i = dz2i + dzb2i;
                        double d_r = dz2r - dzb2r, d_i = dz2i - dzb2i;
                        double hxx_r = s_r + l2u_r, hxx_i = s_i + l2u_i;
                        double hyy_r = -s_r + l2u_r, hyy_i = -s_i + l2u_i;
                        double hxy_r = -d_i, hxy_i = d_r;
                        double *hpr = hess_r + (int64_t)d * 3 * nt_l;
                        hpr[i] += scale_re * hxx_r - scale_im * hxx_i;
                        hpr[nt_l + i] += scale_re * hxy_r - scale_im * hxy_i;
                        hpr[2 * nt_l + i] += scale_re * hyy_r - scale_im * hyy_i;
                        if (is_helm && hess_i) {
                            double *hpi = hess_i + (int64_t)d * 3 * nt_l;
                            hpi[i] += scale_re * hxx_i + scale_im * hxx_r;
                            hpi[nt_l + i] += scale_re * hxy_i + scale_im * hxy_r;
                            hpi[2 * nt_l + i] += scale_re * hyy_i + scale_im * hyy_r;
                        }
                    }
                }
            }
        }
    }
    double t4 = ext_now_sec(); timings_out[3] = t4 - t3;

    /* 5. List-4 P2L */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l4_boxes[ki_i];
                if (!is_helm) {
                    p2p_2d_real_range_pg3(
                        1, nd, has_chg, has_dip, pg, kr_val, scale_re,
                        t0_b, t1_b, src_start[s], src_end[s],
                        n_src, n_tgt, tx, ty, sx, sy, qr, dip_r, pot_r, grad_r, hess_r
                    );
                } else {
                    p2p_2d_helm_range_pg3(
                        nd, has_chg, has_dip, pg, kr_val, ki_val, scale_re, scale_im,
                        t0_b, t1_b, src_start[s], src_end[s],
                        n_src, n_tgt, tx, ty, sx, sy,
                        qr, qi, dip_r, dip_i, pot_r, pot_i, grad_r, grad_i, hess_r, hess_i
                    );
                }
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double ur[76], ui[76], cr_b[76], sr_b[76];
        double hr[160], hi[160];
        int32_t off = p + 1;
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l4_boxes[ki_i];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = bx - sx[j], dy = by - sy[j];
                double R = hypot(dx, dy);
                double c1 = dx / R, s1_a = dy / R;
                cr_b[0] = 1.0; sr_b[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                    sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
                }
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(p + 1, kr_val * R, sb, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(p + 1, kr_val * R, ki_val * R, sb, ur, ui);
                }
                for (int32_t m = -(p + 1); m <= p + 1; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    double sg = (is_helm && m < 0 && (am & 1)) ? -1.0 : 1.0;
                    double er = cr_b[am], ei = (m >= 0) ? sr_b[am] : -sr_b[am];
                    double br = sg * ur[am], bi = sg * ui[am];
                    hr[m + off] = br * er - bi * ei;
                    hi[m + off] = br * ei + bi * er;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    if (has_chg) {
                        double qjr = qr[(int64_t)d * ns_l + j];
                        double qji = (is_helm && qi) ? qi[(int64_t)d * ns_l + j] : 0.0;
                        for (int32_t l = -p; l <= p; ++l) {
                            int32_t al = l < 0 ? -l : l;
                            double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                            double vr = lsgn * hr[-l + off], vi = lsgn * hi[-l + off];
                            tlr[l + p] += qjr * vr - qji * vi;
                            tli[l + p] += qjr * vi + qji * vr;
                        }
                    }
                    if (has_dip) {
                        const double *dpr = dip_r + (int64_t)d * 2 * ns_l;
                        const double *dpi = (is_helm && dip_i) ? (dip_i + (int64_t)d * 2 * ns_l) : NULL;
                        double dxr = dpr[j], dyr = dpr[ns_l + j];
                        double dxi = dpi ? dpi[j] : 0.0, dyi = dpi ? dpi[ns_l + j] : 0.0;
                        double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                        double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                        double sign_p = is_helm ? -1.0 : 1.0;
                        for (int32_t l = -p; l <= p; ++l) {
                            int32_t al = l < 0 ? -l : l;
                            double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                            int32_t m1 = 1 - l, m2 = -1 - l;
                            int32_t a1 = m1 < 0 ? -m1 : m1, a2 = m2 < 0 ? -m2 : m2;
                            double f1r = (a1 > al) ? kds_r : kms_r;
                            double f1i = (a1 > al) ? kds_i : kms_i;
                            double f2r = (a2 > al) ? kds_r : kms_r;
                            double f2i = (a2 > al) ? kds_i : kms_i;
                            double t1r = dpr_m * hr[m1 + off] - dpi_m * hi[m1 + off];
                            double t1i = dpr_m * hi[m1 + off] + dpi_m * hr[m1 + off];
                            double t2r = sign_p * (dpr_p * hr[m2 + off] - dpi_p * hi[m2 + off]);
                            double t2i = sign_p * (dpr_p * hi[m2 + off] + dpi_p * hr[m2 + off]);
                            tlr[l + p] += lsgn * ((f1r * t1r - f1i * t1i) + (f2r * t2r - f2i * t2i));
                            tli[l + p] += lsgn * ((f1r * t1i + f1i * t1r) + (f2r * t2i + f2i * t2r));
                        }
                    }
                }
            }
        }
    }
    double t5 = ext_now_sec(); timings_out[4] = t5 - t4;

    /* 6. L2L */
    for (int32_t lv = 2; lv < max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double rp = r_lvl[lv], sp = s_lvl[lv], sc = s_lvl[lv + 1];
        double rho = 0.5 * sqrt(2.0) * rp;
        double rr_l[152], ri_l[152];
        if (!is_helm) {
            eval_scaled_bessel_i_2d(2 * p, kr_val * rho, sp, rr_l);
            for (int32_t k = 0; k <= 2 * p; ++k) ri_l[k] = 0.0;
        } else {
            eval_scaled_bessel_j_2d_cplx(2 * p, kr_val * rho, ki_val * rho, sp, rr_l, ri_l);
        }
        double *tr_l2l = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        double *ti_l2l = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        if (!tr_l2l || !ti_l2l) {
            free(tr_l2l); free(ti_l2l); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ratio = sc / sp;
        for (int32_t ch = 0; ch < 4; ++ch) {
            double dx = (ch & 1) ? 0.5 * rp : -0.5 * rp;
            double dy = (ch & 2) ? 0.5 * rp : -0.5 * rp;
            double phi = atan2(dy, dx);
            for (int32_t l = -p; l <= p; ++l) {
                int32_t al = l < 0 ? -l : l;
                for (int32_t m = -p; m <= p; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    int32_t dml = m - l, ad = dml < 0 ? -dml : dml;
                    double sg = (is_helm && dml < 0 && (ad & 1)) ? -1.0 : 1.0;
                    double sc_f = pow_int_pos(ratio, al) * pow_int_pos(sp, al + ad - am) * sg;
                    double ang = (double)dml * phi;
                    double ca = cos(ang), sa = sin(ang);
                    double br = sc_f * rr_l[ad], bi = sc_f * ri_l[ad];
                    int32_t idx = (ch * n_m + (l + p)) * n_m + (m + p);
                    tr_l2l[idx] = br * ca - bi * sa;
                    ti_l2l[idx] = br * sa + bi * ca;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || tgt_end[b] <= tgt_start[b]) continue;
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || tgt_end[c] <= tgt_start[c]) continue;
                const double *tr = tr_l2l + ch * n_m * n_m, *ti = ti_l2l + ch * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *plr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    const double *pli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *clr = lc_re + (int64_t)c * box_stride + (int64_t)d * n_m;
                    double *cli = lc_im + (int64_t)c * box_stride + (int64_t)d * n_m;
                    for (int32_t l = 0; l < n_m; ++l) {
                        const double *tr_r = tr + l * n_m, *ti_r = ti + l * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t m = 0; m < n_m; ++m) {
                            ar += tr_r[m] * plr[m] - ti_r[m] * pli[m];
                            ai += tr_r[m] * pli[m] + ti_r[m] * plr[m];
                        }
                        clr[l] += ar; cli[l] += ai;
                    }
                }
            }
        }
        free(tr_l2l); free(ti_l2l);
    }
    double t6 = ext_now_sec(); timings_out[5] = t6 - t5;

    /* 7. L2P (pg = 1, 2, 3) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double sb2 = sb * sb, inv_sb2 = inv_sb * inv_sb;
        double kds_r = 0.5 * kr_val * inv_sb, kds_i = 0.5 * ki_val * inv_sb;
        double kms_r = 0.5 * kr_val * sb, kms_i = 0.5 * ki_val * sb;
        double qk2_r = 0.25 * k2r, qk2_i = 0.25 * k2i;
        double rr_b[78], ri_b[78], cr_b[78], sr_b[78];
        double fr[164], fi[164];
        int32_t off = p + pad;
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy;
            double r = hypot(dx, dy);
            double c1 = (r > 0.0) ? (dx / r) : 1.0;
            double s1_a = (r > 0.0) ? (dy / r) : 0.0;
            cr_b[0] = 1.0; sr_b[0] = 0.0;
            for (int32_t n = 1; n <= p + pad; ++n) {
                cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
            }
            if (!is_helm) {
                eval_scaled_bessel_i_2d(p + pad, kr_val * r, sb, rr_b);
                for (int32_t n = 0; n <= p + pad; ++n) ri_b[n] = 0.0;
            } else {
                eval_scaled_bessel_j_2d_cplx(p + pad, kr_val * r, ki_val * r, sb, rr_b, ri_b);
            }
            for (int32_t l = -(p + pad); l <= p + pad; ++l) {
                int32_t al = l < 0 ? -l : l;
                double sg = (is_helm && l < 0 && (al & 1)) ? -1.0 : 1.0;
                double er = cr_b[al], ei = (l >= 0) ? sr_b[al] : -sr_b[al];
                double br = sg * rr_b[al], bi = sg * ri_b[al];
                fr[l + off] = br * er - bi * ei;
                fi[l + off] = br * ei + bi * er;
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                const double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                double dz2r = 0.0, dz2i = 0.0, dzb2r = 0.0, dzb2i = 0.0;
                for (int32_t l = -p; l <= p; ++l) {
                    double lr = tlr[l + p], li_v = tli[l + p];
                    double vr = fr[l + off], vi = fi[l + off];
                    upr += lr * vr - li_v * vi;
                    upi += lr * vi + li_v * vr;
                    if (pg >= 2) {
                        int32_t al = l < 0 ? -l : l;
                        int32_t am1 = (l - 1) < 0 ? -(l - 1) : (l - 1);
                        int32_t ap1 = (l + 1) < 0 ? -(l + 1) : (l + 1);
                        double fm_r = (am1 < al) ? kds_r : kms_r;
                        double fm_i = (am1 < al) ? kds_i : kms_i;
                        double fp_r = (ap1 < al) ? kds_r : kms_r;
                        double fp_i = (ap1 < al) ? kds_i : kms_i;
                        double tm_r = fm_r * fr[l - 1 + off] - fm_i * fi[l - 1 + off];
                        double tm_i = fm_r * fi[l - 1 + off] + fm_i * fr[l - 1 + off];
                        double tp_r = fp_r * fr[l + 1 + off] - fp_i * fi[l + 1 + off];
                        double tp_i = fp_r * fi[l + 1 + off] + fp_i * fr[l + 1 + off];
                        double dx_fr, dx_fi, dy_fr, dy_fi;
                        if (is_helm) {
                            dx_fr = tm_r - tp_r; dx_fi = tm_i - tp_i;
                            dy_fr = -(tm_i + tp_i); dy_fi = tm_r + tp_r;
                        } else {
                            dx_fr = tm_r + tp_r; dx_fi = tm_i + tp_i;
                            dy_fr = -(tm_i - tp_i); dy_fi = tm_r - tp_r;
                        }
                        gxr += lr * dx_fr - li_v * dx_fi;
                        gxi += lr * dx_fi + li_v * dx_fr;
                        gyr += lr * dy_fr - li_v * dy_fi;
                        gyi += lr * dy_fi + li_v * dy_fr;
                    }
                    if (pg == 3) {
                        int32_t al = l < 0 ? -l : l;
                        int32_t am2 = (l - 2) < 0 ? -(l - 2) : (l - 2);
                        int32_t ap2 = (l + 2) < 0 ? -(l + 2) : (l + 2);
                        /* r_{|l|} = J/I / s^{|l|}; need s^{|m|-|l|} * r_{|m|} */
                        double sm2 = (am2 == al) ? 1.0 : ((am2 < al) ? inv_sb2 : sb2);
                        double sp2 = (ap2 == al) ? 1.0 : ((ap2 < al) ? inv_sb2 : sb2);
                        double wm_r = sm2 * (qk2_r * fr[l - 2 + off] - qk2_i * fi[l - 2 + off]);
                        double wm_i = sm2 * (qk2_r * fi[l - 2 + off] + qk2_i * fr[l - 2 + off]);
                        double wp_r = sp2 * (qk2_r * fr[l + 2 + off] - qk2_i * fi[l + 2 + off]);
                        double wp_i = sp2 * (qk2_r * fi[l + 2 + off] + qk2_i * fr[l + 2 + off]);
                        dz2r += lr * wm_r - li_v * wm_i;
                        dz2i += lr * wm_i + li_v * wm_r;
                        dzb2r += lr * wp_r - li_v * wp_i;
                        dzb2i += lr * wp_i + li_v * wp_r;
                    }
                }
                pot_r[(int64_t)d * nt_l + i] += scale_re * upr - scale_im * upi;
                if (is_helm && pot_i) pot_i[(int64_t)d * nt_l + i] += scale_re * upi + scale_im * upr;
                if (pg >= 2) {
                    double *gpr = grad_r + (int64_t)d * 2 * nt_l;
                    gpr[i] += scale_re * gxr - scale_im * gxi;
                    gpr[nt_l + i] += scale_re * gyr - scale_im * gyi;
                    if (is_helm && grad_i) {
                        double *gpi = grad_i + (int64_t)d * 2 * nt_l;
                        gpi[i] += scale_re * gxi + scale_im * gxr;
                        gpi[nt_l + i] += scale_re * gyi + scale_im * gyr;
                    }
                }
                if (pg == 3) {
                    double l2u_r = lap2_r * upr - lap2_i * upi;
                    double l2u_i = lap2_r * upi + lap2_i * upr;
                    double s_r = dz2r + dzb2r, s_i = dz2i + dzb2i;
                    double d_r = dz2r - dzb2r, d_i = dz2i - dzb2i;
                    double hxx_r = s_r + l2u_r, hxx_i = s_i + l2u_i;
                    double hyy_r = -s_r + l2u_r, hyy_i = -s_i + l2u_i;
                    double hxy_r = -d_i, hxy_i = d_r;
                    double *hpr = hess_r + (int64_t)d * 3 * nt_l;
                    hpr[i] += scale_re * hxx_r - scale_im * hxx_i;
                    hpr[nt_l + i] += scale_re * hxy_r - scale_im * hxy_i;
                    hpr[2 * nt_l + i] += scale_re * hyy_r - scale_im * hyy_i;
                    if (is_helm && hess_i) {
                        double *hpi = hess_i + (int64_t)d * 3 * nt_l;
                        hpi[i] += scale_re * hxx_i + scale_im * hxx_r;
                        hpi[nt_l + i] += scale_re * hxy_i + scale_im * hxy_r;
                        hpi[2 * nt_l + i] += scale_re * hyy_i + scale_im * hyy_r;
                    }
                }
            }
        }
    }
    double t7 = ext_now_sec(); timings_out[6] = t7 - t6;

    free(mp_re); free(mp_im); free(lc_re); free(lc_im);
    return 0;
}

"""
