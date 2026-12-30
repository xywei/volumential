# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Freestanding C99 3D complex Helmholtz far-field helpers for classical AOT."""

from __future__ import annotations


_EXT_C_3D_HELM: str = r"""/* -------------------------------------------------------------------------
 * 3D Complex Helmholtz Far-Field Engine (P2M, M2M, 6-Cone M2L, L3, L4, L2L, L2P)
 * Real & complex k (Im k >= 0), pg = 1, 2, 3, ZERO z-axis singularity!
 * ------------------------------------------------------------------------- */

void classical_ext_fmm3d_helm_p2m(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip,
    double kr, double ki, double root_extent,
    int32_t n_leaves, int32_t n_src,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy, const double *sz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *mp_re, double *mp_im
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double kh_r = kr * hb, kh_i = ki * hb;
        double neg_kh2_r = -(kh_r * kh_r - kh_i * kh_i);
        double neg_kh2_i = -(2.0 * kh_r * kh_i);
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], fnr[48], fni[48];
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            eval_reduced_bessel_j_3d_cplx(p + (has_dip ? 1 : 0), kr * r_phys, ki * r_phys, fnr, fni);
            if (has_dip) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double qjr = has_chg ? qr[(int64_t)d * ns_l + i] : 0.0;
                double qji = has_chg ? qi[(int64_t)d * ns_l + i] : 0.0;
                double dpxr = 0.0, dpxi = 0.0, dpyr = 0.0, dpyi = 0.0, dpzr = 0.0, dpzi = 0.0;
                if (has_dip) {
                    const double *dpr = dr + (int64_t)d * 3 * ns_l;
                    const double *dpi = di + (int64_t)d * 3 * ns_l;
                    dpxr = dpr[i] * inv_h; dpyr = dpr[ns_l + i] * inv_h; dpzr = dpr[2 * ns_l + i] * inv_h;
                    dpxi = dpi[i] * inv_h; dpyi = dpi[ns_l + i] * inv_h; dpzi = dpi[2 * ns_l + i] * inv_h;
                }
                double ddotr = dpxr * xh + dpyr * yh + dpzr * zh;
                double ddoti = dpxi * xh + dpyi * yh + dpzi * zh;
                for (int32_t n = 0; n <= p; ++n) {
                    double fr_n = fnr[n], fi_n = fni[n];
                    double rfr = 0.0, rfi = 0.0;
                    if (has_dip) {
                        double c = 1.0 / (double)(2 * n + 3);
                        double kfnr = c * (neg_kh2_r * fnr[n + 1] - neg_kh2_i * fni[n + 1]);
                        double kfni = c * (neg_kh2_r * fni[n + 1] + neg_kh2_i * fnr[n + 1]);
                        rfr = kfnr * ddotr - kfni * ddoti;
                        rfi = kfnr * ddoti + kfni * ddotr;
                    }
                    double qfr = qjr * fr_n - qji * fi_n + rfr;
                    double qfi = qjr * fi_n + qji * fr_n + rfi;
                    int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                    for (int32_t mu = s_i; mu < e_i; ++mu) {
                        double hv = H[mu];
                        double ar = qfr * hv, ai = qfi * hv;
                        if (has_dip) {
                            double gdr = dpxr * dHx[mu] + dpyr * dHy[mu] + dpzr * dHz[mu];
                            double gdi = dpxi * dHx[mu] + dpyi * dHy[mu] + dpzi * dHz[mu];
                            ar += fr_n * gdr - fi_n * gdi;
                            ai += fr_n * gdi + fi_n * gdr;
                        }
                        mr[mu] += ar;
                        mi[mu] += ai;
                    }
                }
            }
        }
    }
}

static inline void wigner_rotate_sh_cplx(
    int32_t n_sh, int32_t n_bw, const double *w_mat, const int32_t *deg_meta,
    const double *in_r, const double *in_i, double *out_r, double *out_i
) {
    for (int32_t r = 0; r < n_sh; ++r) {
        int32_t s0 = deg_meta[2 * r], w = deg_meta[2 * r + 1];
        const double *wr = w_mat + (int64_t)r * n_bw;
        const double *ir = in_r + s0, *ii = in_i + s0;
        double ar = 0.0, ai = 0.0;
        for (int32_t k = 0; k < w; ++k) {
            double wv = wr[k];
            ar += wv * ir[k];
            ai += wv * ii[k];
        }
        out_r[r] = ar;
        out_i[r] = ai;
    }
}

int32_t classical_ext_fmm3d_helm_m2l_axis_pair(
    int32_t ax, int32_t p, int32_t nd, double inv_h,
    int32_t n_ch, int32_t n_ch_even, int32_t n_ch_odd,
    int32_t n_lam, int32_t k_rad_even, int32_t k_rad_odd, int32_t n_exp,
    int32_t n_act_s, int32_t n_act_t,
    const int32_t *act_s, const int32_t *act_t,
    const int32_t *pos_starts, const int32_t *pos_src_idx, const int32_t *pos_cid,
    const int32_t *neg_starts, const int32_t *neg_src_idx, const int32_t *neg_cid,
    const double *w_fwd, const double *w_bwd, const int32_t *deg_meta,
    const double *rad_even_re, const double *rad_even_im, const int32_t *rad_even_col,
    const double *rad_odd_re, const double *rad_odd_im, const int32_t *rad_odd_col,
    const double *rad_e2l_re, const double *rad_e2l_im,
    const int32_t *sh_to_ch, const double *sh_z_par,
    const int32_t *ring_starts,
    const double *az_even, const double *az_odd,
    const double *az_w_re, const double *az_w_im,
    const double *sp_pos_re, const double *sp_pos_im,
    const double *sp_neg_re, const double *sp_neg_im,
    const double *sn_pos_re, const double *sn_pos_im,
    const double *sn_neg_re, const double *sn_neg_im,
    const double *mp_re, const double *mp_im,
    double *loc_re, double *loc_im
) {
    /* Each active source box has 2 cones (+z, -z), each with 2 half-circle
     * arrays (alpha and alpha+pi) of length n_exp -> stride = 2*n_exp per cone. */
    const int32_t n_sh = (p + 1) * (p + 1);
    const int32_t n_bw = 2 * p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t exp_stride = (int64_t)(2 * n_exp);

    /* Stream one density at a time to keep working set 7x smaller and L3-hot! */
    double *ep_re = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *ep_im = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *en_re = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *en_im = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    if (!ep_re || !ep_im || !en_re || !en_im) {
        free(ep_re); free(ep_im); free(en_re); free(en_im);
        return -1;
    }

    for (int32_t d = 0; d < nd; ++d) {
        /* Phase 1: M2E on active source boxes (per-thread scratch!) */
        #pragma omp parallel
        {
            double rot_r[1600], rot_i[1600];
            double *up_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *up_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *dn_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *dn_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            #pragma omp for schedule(dynamic, 4)
            for (int32_t si = 0; si < n_act_s; ++si) {
                int32_t sb = act_s[si];
                const double *src_r = mp_re + (int64_t)sb * box_stride + (int64_t)d * n_sh;
                const double *src_i = mp_im + (int64_t)sb * box_stride + (int64_t)d * n_sh;
                if (ax != 0) {
                    wigner_rotate_sh_cplx(n_sh, n_bw, w_fwd, deg_meta, src_r, src_i, rot_r, rot_i);
                    src_r = rot_r; src_i = rot_i;
                }
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    const int32_t *ce = rad_even_col + (int64_t)ch * k_rad_even;
                    const int32_t *co = rad_odd_col + (int64_t)ch * k_rad_odd;
                    for (int32_t j = 0; j < n_lam; ++j) {
                        const double *rer = rad_even_re + ((int64_t)ch * n_lam + j) * k_rad_even;
                        const double *rei = rad_even_im + ((int64_t)ch * n_lam + j) * k_rad_even;
                        const double *ror = rad_odd_re + ((int64_t)ch * n_lam + j) * k_rad_odd;
                        const double *roi = rad_odd_im + ((int64_t)ch * n_lam + j) * k_rad_odd;
                        double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                        for (int32_t k = 0; k < k_rad_even; ++k) {
                            int32_t col = ce[k];
                            ev_r += rer[k] * src_r[col] - rei[k] * src_i[col];
                            ev_i += rer[k] * src_i[col] + rei[k] * src_r[col];
                        }
                        for (int32_t k = 0; k < k_rad_odd; ++k) {
                            int32_t col = co[k];
                            od_r += ror[k] * src_r[col] - roi[k] * src_i[col];
                            od_i += ror[k] * src_i[col] + roi[k] * src_r[col];
                        }
                        int32_t idx = ch * n_lam + j;
                        up_r[idx] = ev_r + od_r; up_i[idx] = ev_i + od_i;
                        dn_r[idx] = ev_r - od_r; dn_i[idx] = ev_i - od_i;
                    }
                }
                double *opr = ep_re + (int64_t)si * exp_stride;
                double *opi = ep_im + (int64_t)si * exp_stride;
                double *onr = en_re + (int64_t)si * exp_stride;
                double *oni = en_im + (int64_t)si * exp_stride;
                for (int32_t j = 0; j < n_lam; ++j) {
                    int32_t p0 = ring_starts[j], p1 = ring_starts[j + 1];
                    for (int32_t m = p0; m < p1; ++m) {
                        const double *aev = az_even + (int64_t)m * n_ch_even;
                        const double *aod = az_odd + (int64_t)m * n_ch_odd;
                        double peu_r = 0.0, peu_i = 0.0, pou_r = 0.0, pou_i = 0.0;
                        double ped_r = 0.0, ped_i = 0.0, pod_r = 0.0, pod_i = 0.0;
                        for (int32_t c = 0; c < n_ch_even; ++c) {
                            double a = aev[c]; int32_t idx = c * n_lam + j;
                            peu_r += a * up_r[idx]; peu_i += a * up_i[idx];
                            ped_r += a * dn_r[idx]; ped_i += a * dn_i[idx];
                        }
                        for (int32_t c = 0; c < n_ch_odd; ++c) {
                            double a = aod[c]; int32_t idx = (n_ch_even + c) * n_lam + j;
                            pou_r += a * up_r[idx]; pou_i += a * up_i[idx];
                            pod_r += a * dn_r[idx]; pod_i += a * dn_i[idx];
                        }
                        opr[m] = peu_r + pou_r; opi[m] = peu_i + pou_i;
                        opr[n_exp + m] = peu_r - pou_r; opi[n_exp + m] = peu_i - pou_i;
                        onr[m] = ped_r + pod_r; oni[m] = ped_i + pod_i;
                        onr[n_exp + m] = ped_r - pod_r; oni[n_exp + m] = ped_i - pod_i;
                    }
                }
            }
            free(up_r); free(up_i); free(dn_r); free(dn_i);
        }

        /* Phase 2: E2E + E2L on active target boxes (per-thread scratch!) */
        #pragma omp parallel
        {
            double *ap_r = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *ap_i = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *an_r = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *an_i = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *cp_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cp_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cn_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cn_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double l_r[1600], l_i[1600], r_r[1600], r_i[1600];

            #pragma omp for schedule(dynamic, 4)
            for (int32_t ti = 0; ti < n_act_t; ++ti) {
                int32_t tb = act_t[ti];
                int32_t ps0 = pos_starts[ti], ps1 = pos_starts[ti + 1];
                int32_t ns0 = neg_starts[ti], ns1 = neg_starts[ti + 1];
                if (ps1 <= ps0 && ns1 <= ns0) continue;

                memset(ap_r, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(ap_i, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(an_r, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(an_i, 0, (size_t)(2 * n_exp) * sizeof(double));

                for (int32_t k = ps0; k < ps1; ++k) {
                    int32_t si = pos_src_idx[k], cid = pos_cid[k];
                    const double *sr = ep_re + (int64_t)si * exp_stride;
                    const double *si_p = ep_im + (int64_t)si * exp_stride;
                    const double *trp = sp_pos_re + (int64_t)cid * n_exp;
                    const double *tip = sp_pos_im + (int64_t)cid * n_exp;
                    const double *trn = sp_neg_re + (int64_t)cid * n_exp;
                    const double *tin = sp_neg_im + (int64_t)cid * n_exp;
                    #pragma omp simd
                    for (int32_t m = 0; m < n_exp; ++m) {
                        ap_r[m] += trp[m] * sr[m] - tip[m] * si_p[m];
                        ap_i[m] += trp[m] * si_p[m] + tip[m] * sr[m];
                        ap_r[n_exp + m] += trn[m] * sr[n_exp + m] - tin[m] * si_p[n_exp + m];
                        ap_i[n_exp + m] += trn[m] * si_p[n_exp + m] + tin[m] * sr[n_exp + m];
                    }
                }
                for (int32_t k = ns0; k < ns1; ++k) {
                    int32_t si = neg_src_idx[k], cid = neg_cid[k];
                    const double *sr = en_re + (int64_t)si * exp_stride;
                    const double *si_p = en_im + (int64_t)si * exp_stride;
                    const double *trp = sn_pos_re + (int64_t)cid * n_exp;
                    const double *tip = sn_pos_im + (int64_t)cid * n_exp;
                    const double *trn = sn_neg_re + (int64_t)cid * n_exp;
                    const double *tin = sn_neg_im + (int64_t)cid * n_exp;
                    #pragma omp simd
                    for (int32_t m = 0; m < n_exp; ++m) {
                        an_r[m] += trp[m] * sr[m] - tip[m] * si_p[m];
                        an_i[m] += trp[m] * si_p[m] + tip[m] * sr[m];
                        an_r[n_exp + m] += trn[m] * sr[n_exp + m] - tin[m] * si_p[n_exp + m];
                        an_i[n_exp + m] += trn[m] * si_p[n_exp + m] + tin[m] * sr[n_exp + m];
                    }
                }

                memset(cp_r, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cp_i, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cn_r, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cn_i, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                for (int32_t j = 0; j < n_lam; ++j) {
                    int32_t p0 = ring_starts[j], p1 = ring_starts[j + 1];
                    for (int32_t m = p0; m < p1; ++m) {
                        double wr = az_w_re[m], wi = az_w_im[m];
                        double pev_r = ap_r[m] + ap_r[n_exp + m], pev_i = ap_i[m] + ap_i[n_exp + m];
                        double pod_r = ap_r[m] - ap_r[n_exp + m], pod_i = ap_i[m] - ap_i[n_exp + m];
                        double nev_r = an_r[m] + an_r[n_exp + m], nev_i = an_i[m] + an_i[n_exp + m];
                        double nod_r = an_r[m] - an_r[n_exp + m], nod_i = an_i[m] - an_i[n_exp + m];
                        double wpev_r = wr * pev_r - wi * pev_i, wpev_i = wr * pev_i + wi * pev_r;
                        double wpod_r = wr * pod_r - wi * pod_i, wpod_i = wr * pod_i + wi * pod_r;
                        double wnev_r = wr * nev_r - wi * nev_i, wnev_i = wr * nev_i + wi * nev_r;
                        double wnod_r = wr * nod_r - wi * nod_i, wnod_i = wr * nod_i + wi * nod_r;
                        const double *aev = az_even + (int64_t)m * n_ch_even;
                        const double *aod = az_odd + (int64_t)m * n_ch_odd;
                        for (int32_t c = 0; c < n_ch_even; ++c) {
                            double a = aev[c]; int32_t idx = c * n_lam + j;
                            cp_r[idx] += a * wpev_r; cp_i[idx] += a * wpev_i;
                            cn_r[idx] += a * wnev_r; cn_i[idx] += a * wnev_i;
                        }
                        for (int32_t c = 0; c < n_ch_odd; ++c) {
                            double a = aod[c]; int32_t idx = (n_ch_even + c) * n_lam + j;
                            cp_r[idx] += a * wpod_r; cp_i[idx] += a * wpod_i;
                            cn_r[idx] += a * wnod_r; cn_i[idx] += a * wnod_i;
                        }
                    }
                }

                for (int32_t mu = 0; mu < n_sh; ++mu) {
                    int32_t ch = sh_to_ch[mu];
                    double zp = sh_z_par[mu];
                    const double *rr = rad_e2l_re + (int64_t)mu * n_lam;
                    const double *ri = rad_e2l_im + (int64_t)mu * n_lam;
                    const double *pr_c = cp_r + (int64_t)ch * n_lam;
                    const double *pi_c = cp_i + (int64_t)ch * n_lam;
                    const double *nr_c = cn_r + (int64_t)ch * n_lam;
                    const double *ni_c = cn_i + (int64_t)ch * n_lam;
                    double acc_r = 0.0, acc_i = 0.0;
                    for (int32_t j = 0; j < n_lam; ++j) {
                        double sr = pr_c[j] + zp * nr_c[j];
                        double si = pi_c[j] + zp * ni_c[j];
                        acc_r += rr[j] * sr - ri[j] * si;
                        acc_i += rr[j] * si + ri[j] * sr;
                    }
                    l_r[mu] = inv_h * acc_r;
                    l_i[mu] = inv_h * acc_i;
                }

                double *dst_r = loc_re + (int64_t)tb * box_stride + (int64_t)d * n_sh;
                double *dst_i = loc_im + (int64_t)tb * box_stride + (int64_t)d * n_sh;
                if (ax != 0) {
                    wigner_rotate_sh_cplx(n_sh, n_bw, w_bwd, deg_meta, l_r, l_i, r_r, r_i);
                    for (int32_t mu = 0; mu < n_sh; ++mu) { dst_r[mu] += r_r[mu]; dst_i[mu] += r_i[mu]; }
                } else {
                    for (int32_t mu = 0; mu < n_sh; ++mu) { dst_r[mu] += l_r[mu]; dst_i[mu] += l_i[mu]; }
                }
            }
            free(ap_r); free(ap_i); free(an_r); free(an_i);
            free(cp_r); free(cp_i); free(cn_r); free(cn_i);
        }
    }

    free(ep_re); free(ep_im); free(en_re); free(en_im);
    return 0;
}

void classical_ext_fmm3d_helm_list3_m2p(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt, int32_t list3_p2p_thresh,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *mp_re, const double *mp_im,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double gnr[48], gni[48];
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l3_boxes[ki_i];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_3d_helm_range_pg3(
                    nd, has_chg, has_dip, pg, kr, ki, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, qr, qi, dr, di, pr, pi, gr, gi, hr, hi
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
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                double xh = dx * inv_hs, yh = dy * inv_hs, zh = dz * inv_hs;
                double r = r_phys * inv_hs, inv_r = 1.0 / r;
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
                eval_reduced_bessel_h_3d_cplx(p + (pg - 1), kr * r_phys, ki * r_phys, gnr, gni);
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    double upr = 0.0, upi = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
                    double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
                    double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double gnr_n = gnr[n], gni_n = gni[n];
                        double c1r = (pg >= 2) ? (-(double)(2 * n + 1) * gnr[n + 1]) : 0.0;
                        double c1i = (pg >= 2) ? (-(double)(2 * n + 1) * gni[n + 1]) : 0.0;
                        double c2r = (pg == 3) ? ((double)((2 * n + 1) * (2 * n + 3)) * gnr[n + 2]) : 0.0;
                        double c2i = (pg == 3) ? ((double)((2 * n + 1) * (2 * n + 3)) * gni[n + 2]) : 0.0;
                        double rp_g = rp * inv_r, rp_h = rp_g * inv_r;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double shr = 0.0, shi = 0.0;
                        double sdxr = 0.0, sdxi = 0.0, sdyr = 0.0, sdyi = 0.0, sdzr = 0.0, sdzi = 0.0;
                        double sxxr = 0.0, sxxi = 0.0, sxyr = 0.0, sxyi = 0.0, sxzr = 0.0, sxzi = 0.0;
                        double syyr = 0.0, syyi = 0.0, syzr = 0.0, syzi = 0.0, szzr = 0.0, szzi = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double mr = smr[mu], mi = smi[mu], hv = H[mu];
                            shr += mr * hv; shi += mi * hv;
                            if (pg >= 2) {
                                sdxr += mr * dHx[mu]; sdxi += mi * dHx[mu];
                                sdyr += mr * dHy[mu]; sdyi += mi * dHy[mu];
                                sdzr += mr * dHz[mu]; sdzi += mi * dHz[mu];
                            }
                            if (pg == 3) {
                                sxxr += mr * dHxx[mu]; sxxi += mi * dHxx[mu];
                                sxyr += mr * dHxy[mu]; sxyi += mi * dHxy[mu];
                                sxzr += mr * dHxz[mu]; sxzi += mi * dHxz[mu];
                                syyr += mr * dHyy[mu]; syyi += mi * dHyy[mu];
                                syzr += mr * dHyz[mu]; syzi += mi * dHyz[mu];
                                szzr += mr * dHzz[mu]; szzi += mi * dHzz[mu];
                            }
                        }
                        upr += rp * (gnr_n * shr - gni_n * shi);
                        upi += rp * (gnr_n * shi + gni_n * shr);
                        if (pg >= 2) {
                            double c1shr = c1r * shr - c1i * shi, c1shi = c1r * shi + c1i * shr;
                            gxr += rp_g * (gnr_n * sdxr - gni_n * sdxi + c1shr * ux);
                            gxi += rp_g * (gnr_n * sdxi + gni_n * sdxr + c1shi * ux);
                            gyr += rp_g * (gnr_n * sdyr - gni_n * sdyi + c1shr * uy);
                            gyi += rp_g * (gnr_n * sdyi + gni_n * sdyr + c1shi * uy);
                            gzr += rp_g * (gnr_n * sdzr - gni_n * sdzi + c1shr * uz);
                            gzi += rp_g * (gnr_n * sdzi + gni_n * sdzr + c1shi * uz);
                        }
                        if (pg == 3) {
                            double c2shr = c2r * shr - c2i * shi, c2shi = c2r * shi + c2i * shr;
                            double axxr = 2.0 * ux * sdxr + shr, axxi = 2.0 * ux * sdxi + shi;
                            double axyr = ux * sdyr + uy * sdxr, axyi = ux * sdyi + uy * sdxi;
                            double axzr = ux * sdzr + uz * sdxr, axzi = ux * sdzi + uz * sdxi;
                            double ayyr = 2.0 * uy * sdyr + shr, ayyi = 2.0 * uy * sdyi + shi;
                            double ayzr = uy * sdzr + uz * sdyr, ayzi = uy * sdzi + uz * sdyi;
                            double azzr = 2.0 * uz * sdzr + shr, azzi = 2.0 * uz * sdzi + shi;
                            xxr += rp_h * ((gnr_n * sxxr - gni_n * sxxi) + (c1r * axxr - c1i * axxi) + c2shr * ux * ux);
                            xxi += rp_h * ((gnr_n * sxxi + gni_n * sxxr) + (c1r * axxi + c1i * axxr) + c2shi * ux * ux);
                            xyr += rp_h * ((gnr_n * sxyr - gni_n * sxyi) + (c1r * axyr - c1i * axyi) + c2shr * ux * uy);
                            xyi += rp_h * ((gnr_n * sxyi + gni_n * sxyr) + (c1r * axyi + c1i * axyr) + c2shi * ux * uy);
                            xzr += rp_h * ((gnr_n * sxzr - gni_n * sxzi) + (c1r * axzr - c1i * axzi) + c2shr * ux * uz);
                            xzi += rp_h * ((gnr_n * sxzi + gni_n * sxzr) + (c1r * axzi + c1i * axzr) + c2shi * ux * uz);
                            yyr += rp_h * ((gnr_n * syyr - gni_n * syyi) + (c1r * ayyr - c1i * ayyi) + c2shr * uy * uy);
                            yyi += rp_h * ((gnr_n * syyi + gni_n * syyr) + (c1r * ayyi + c1i * ayyr) + c2shi * uy * uy);
                            yzr += rp_h * ((gnr_n * syzr - gni_n * syzi) + (c1r * ayzr - c1i * ayzi) + c2shr * uy * uz);
                            yzi += rp_h * ((gnr_n * syzi + gni_n * syzr) + (c1r * ayzi + c1i * ayzr) + c2shi * uy * uz);
                            zzr += rp_h * ((gnr_n * szzr - gni_n * szzi) + (c1r * azzr - c1i * azzi) + c2shr * uz * uz);
                            zzi += rp_h * ((gnr_n * szzi + gni_n * szzr) + (c1r * azzi + c1i * azzr) + c2shi * uz * uz);
                        }
                        rp = rp_g;
                    }
                    pr[(int64_t)d * nt_l + i] += fac_pot * upr;
                    pi[(int64_t)d * nt_l + i] += fac_pot * upi;
                    if (pg >= 2) {
                        double *gpr = gr + (int64_t)d * 3 * nt_l, *gpi = gi + (int64_t)d * 3 * nt_l;
                        gpr[i] += fac_grad * gxr; gpr[nt_l + i] += fac_grad * gyr; gpr[2 * nt_l + i] += fac_grad * gzr;
                        gpi[i] += fac_grad * gxi; gpi[nt_l + i] += fac_grad * gyi; gpi[2 * nt_l + i] += fac_grad * gzi;
                    }
                    if (pg == 3) {
                        double *hpr = hr + (int64_t)d * 6 * nt_l, *hpi = hi + (int64_t)d * 6 * nt_l;
                        hpr[i] += fac_hess * xxr; hpr[nt_l + i] += fac_hess * xyr; hpr[2 * nt_l + i] += fac_hess * xzr;
                        hpr[3 * nt_l + i] += fac_hess * yyr; hpr[4 * nt_l + i] += fac_hess * yzr; hpr[5 * nt_l + i] += fac_hess * zzr;
                        hpi[i] += fac_hess * xxi; hpi[nt_l + i] += fac_hess * xyi; hpi[2 * nt_l + i] += fac_hess * xzi;
                        hpi[3 * nt_l + i] += fac_hess * yyi; hpi[4 * nt_l + i] += fac_hess * yzi; hpi[5 * nt_l + i] += fac_hess * zzi;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_helm_list4_p2l(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_boxes, int32_t n_src, int32_t n_tgt, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *is_leaf, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *loc_re, double *loc_im,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l4_boxes[ki_i];
                p2p_3d_helm_range_pg3(
                    nd, has_chg, has_dip, pg, kr, ki, scale,
                    t0_b, t1_b, src_start[s], src_end[s], n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, qr, qi, dr, di, pr, pi, gr, gi, hr, hi
                );
            }
            continue;
        }
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_hb = 1.0 / hb;
        double bx = centers[3 * b], by = centers[3 * b + 1], bz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], gnr[48], gni[48];
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l4_boxes[ki_i];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = sx[j] - bx, dy = sy[j] - by, dz = sz[j] - bz;
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                double xh = dx * inv_hb, yh = dy * inv_hb, zh = dz * inv_hb;
                double r = r_phys * inv_hb, inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                eval_reduced_bessel_h_3d_cplx(p + (has_dip ? 1 : 0), kr * r_phys, ki * r_phys, gnr, gni);
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double *tli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qjr = has_chg ? (qr[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double qji = has_chg ? (qi[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double dpxr = 0.0, dpxi = 0.0, dpyr = 0.0, dpyi = 0.0, dpzr = 0.0, dpzi = 0.0;
                    if (has_dip) {
                        const double *dpr = dr + (int64_t)d * 3 * ns_l;
                        const double *dpi = di + (int64_t)d * 3 * ns_l;
                        double ih2 = inv_hb * inv_hb;
                        dpxr = dpr[j] * ih2; dpyr = dpr[ns_l + j] * ih2; dpzr = dpr[2 * ns_l + j] * ih2;
                        dpxi = dpi[j] * ih2; dpyi = dpi[ns_l + j] * ih2; dpzi = dpi[2 * ns_l + j] * ih2;
                    }
                    double ddotr = dpxr * ux + dpyr * uy + dpzr * uz;
                    double ddoti = dpxi * ux + dpyi * uy + dpzi * uz;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double gnr_n = gnr[n], gni_n = gni[n];
                        double rp_g = rp * inv_r;
                        double wqr = rp * (qjr * gnr_n - qji * gni_n);
                        double wqi = rp * (qjr * gni_n + qji * gnr_n);
                        double wdhr = gnr_n * rp_g, wdhi = gni_n * rp_g;
                        double wdrr = 0.0, wdri = 0.0;
                        if (has_dip) {
                            double c = -(double)(2 * n + 1) * rp_g;
                            double cr = c * gnr[n + 1], ci = c * gni[n + 1];
                            wdrr = cr * ddotr - ci * ddoti;
                            wdri = cr * ddoti + ci * ddotr;
                        }
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double hv = H[mu];
                            double ar = (wqr + wdrr) * hv, ai = (wqi + wdri) * hv;
                            if (has_dip) {
                                double gdr = dpxr * dHx[mu] + dpyr * dHy[mu] + dpzr * dHz[mu];
                                double gdi = dpxi * dHx[mu] + dpyi * dHy[mu] + dpzi * dHz[mu];
                                ar += wdhr * gdr - wdhi * gdi;
                                ai += wdhr * gdi + wdhi * gdr;
                            }
                            tlr[mu] += ar; tli[mu] += ai;
                        }
                        rp = rp_g;
                    }
                }
            }
        }
    }
}

void classical_ext_fmm3d_helm_l2p(
    int32_t p, int32_t nd, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_leaves, int32_t n_tgt,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty, const double *tz,
    const double *loc_re, const double *loc_im,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double kh_r = kr * hb, kh_i = ki * hb;
        double g2r = -(kh_r * kh_r - kh_i * kh_i), g2i = -(2.0 * kh_r * kh_i);
        double g4r = g2r * g2r - g2i * g2i, g4i = 2.0 * g2r * g2i;
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];
        double sc_g = scale * inv_h, sc_h = sc_g * inv_h;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double fnr[48], fni[48];
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, dz = tz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            eval_reduced_bessel_j_3d_cplx(p + (pg - 1), kr * r_phys, ki * r_phys, fnr, fni);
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
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                const double *tli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
                double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
                double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;
                for (int32_t n = 0; n <= p; ++n) {
                    double fr_n = fnr[n], fi_n = fni[n];
                    double c1r = 0.0, c1i = 0.0, c2r = 0.0, c2i = 0.0;
                    if (pg >= 2) {
                        double c = 1.0 / (double)(2 * n + 3);
                        c1r = c * (g2r * fnr[n + 1] - g2i * fni[n + 1]);
                        c1i = c * (g2r * fni[n + 1] + g2i * fnr[n + 1]);
                    }
                    if (pg == 3) {
                        double c = 1.0 / (double)((2 * n + 3) * (2 * n + 5));
                        c2r = c * (g4r * fnr[n + 2] - g4i * fni[n + 2]);
                        c2i = c * (g4r * fni[n + 2] + g4i * fnr[n + 2]);
                    }
                    int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                    double shr = 0.0, shi = 0.0;
                    double sdxr = 0.0, sdxi = 0.0, sdyr = 0.0, sdyi = 0.0, sdzr = 0.0, sdzi = 0.0;
                    double sxxr = 0.0, sxxi = 0.0, sxyr = 0.0, sxyi = 0.0, sxzr = 0.0, sxzi = 0.0;
                    double syyr = 0.0, syyi = 0.0, syzr = 0.0, syzi = 0.0, szzr = 0.0, szzi = 0.0;
                    for (int32_t mu = s_i; mu < e_i; ++mu) {
                        double lr = tlr[mu], li_v = tli[mu], hv = H[mu];
                        shr += lr * hv; shi += li_v * hv;
                        if (pg >= 2) {
                            sdxr += lr * dHx[mu]; sdxi += li_v * dHx[mu];
                            sdyr += lr * dHy[mu]; sdyi += li_v * dHy[mu];
                            sdzr += lr * dHz[mu]; sdzi += li_v * dHz[mu];
                        }
                        if (pg == 3) {
                            sxxr += lr * dHxx[mu]; sxxi += li_v * dHxx[mu];
                            sxyr += lr * dHxy[mu]; sxyi += li_v * dHxy[mu];
                            sxzr += lr * dHxz[mu]; sxzi += li_v * dHxz[mu];
                            syyr += lr * dHyy[mu]; syyi += li_v * dHyy[mu];
                            syzr += lr * dHyz[mu]; syzi += li_v * dHyz[mu];
                            szzr += lr * dHzz[mu]; szzi += li_v * dHzz[mu];
                        }
                    }
                    upr += fr_n * shr - fi_n * shi;
                    upi += fr_n * shi + fi_n * shr;
                    if (pg >= 2) {
                        double c1shr = c1r * shr - c1i * shi, c1shi = c1r * shi + c1i * shr;
                        gxr += (fr_n * sdxr - fi_n * sdxi) + c1shr * xh;
                        gxi += (fr_n * sdxi + fi_n * sdxr) + c1shi * xh;
                        gyr += (fr_n * sdyr - fi_n * sdyi) + c1shr * yh;
                        gyi += (fr_n * sdyi + fi_n * sdyr) + c1shi * yh;
                        gzr += (fr_n * sdzr - fi_n * sdzi) + c1shr * zh;
                        gzi += (fr_n * sdzi + fi_n * sdzr) + c1shi * zh;
                    }
                    if (pg == 3) {
                        double c2shr = c2r * shr - c2i * shi, c2shi = c2r * shi + c2i * shr;
                        double axxr = 2.0 * xh * sdxr + shr, axxi = 2.0 * xh * sdxi + shi;
                        double axyr = xh * sdyr + yh * sdxr, axyi = xh * sdyi + yh * sdxi;
                        double axzr = xh * sdzr + zh * sdxr, axzi = xh * sdzi + zh * sdxi;
                        double ayyr = 2.0 * yh * sdyr + shr, ayyi = 2.0 * yh * sdyi + shi;
                        double ayzr = yh * sdzr + zh * sdyr, ayzi = yh * sdzi + zh * sdyi;
                        double azzr = 2.0 * zh * sdzr + shr, azzi = 2.0 * zh * sdzi + shi;
                        xxr += (fr_n * sxxr - fi_n * sxxi) + (c1r * axxr - c1i * axxi) + c2shr * xh * xh;
                        xxi += (fr_n * sxxi + fi_n * sxxr) + (c1r * axxi + c1i * axxr) + c2shi * xh * xh;
                        xyr += (fr_n * sxyr - fi_n * sxyi) + (c1r * axyr - c1i * axyi) + c2shr * xh * yh;
                        xyi += (fr_n * sxyi + fi_n * sxyr) + (c1r * axyi + c1i * axyr) + c2shi * xh * yh;
                        xzr += (fr_n * sxzr - fi_n * sxzi) + (c1r * axzr - c1i * axzi) + c2shr * xh * zh;
                        xzi += (fr_n * sxzi + fi_n * sxzr) + (c1r * axzi + c1i * axzr) + c2shi * xh * zh;
                        yyr += (fr_n * syyr - fi_n * syyi) + (c1r * ayyr - c1i * ayyi) + c2shr * yh * yh;
                        yyi += (fr_n * syyi + fi_n * syyr) + (c1r * ayyi + c1i * ayyr) + c2shi * yh * yh;
                        yzr += (fr_n * syzr - fi_n * syzi) + (c1r * ayzr - c1i * ayzi) + c2shr * yh * zh;
                        yzi += (fr_n * syzi + fi_n * syzr) + (c1r * ayzi + c1i * ayzr) + c2shi * yh * zh;
                        zzr += (fr_n * szzr - fi_n * szzi) + (c1r * azzr - c1i * azzi) + c2shr * zh * zh;
                        zzi += (fr_n * szzi + fi_n * szzr) + (c1r * azzi + c1i * azzr) + c2shi * zh * zh;
                    }
                }
                pr[(int64_t)d * nt_l + i] += scale * upr;
                pi[(int64_t)d * nt_l + i] += scale * upi;
                if (pg >= 2) {
                    double *gpr = gr + (int64_t)d * 3 * nt_l, *gpi = gi + (int64_t)d * 3 * nt_l;
                    gpr[i] += sc_g * gxr; gpr[nt_l + i] += sc_g * gyr; gpr[2 * nt_l + i] += sc_g * gzr;
                    gpi[i] += sc_g * gxi; gpi[nt_l + i] += sc_g * gyi; gpi[2 * nt_l + i] += sc_g * gzi;
                }
                if (pg == 3) {
                    double *hpr = hr + (int64_t)d * 6 * nt_l, *hpi = hi + (int64_t)d * 6 * nt_l;
                    hpr[i] += sc_h * xxr; hpr[nt_l + i] += sc_h * xyr; hpr[2 * nt_l + i] += sc_h * xzr;
                    hpr[3 * nt_l + i] += sc_h * yyr; hpr[4 * nt_l + i] += sc_h * yzr; hpr[5 * nt_l + i] += sc_h * zzr;
                    hpi[i] += sc_h * xxi; hpi[nt_l + i] += sc_h * xyi; hpi[2 * nt_l + i] += sc_h * xzi;
                    hpi[3 * nt_l + i] += sc_h * yyi; hpi[4 * nt_l + i] += sc_h * yzi; hpi[5 * nt_l + i] += sc_h * zzi;
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Fused Composite List-1 P2P & Direct Kernels (3D Stokes, 3D Maxwell,
 * 2D Stokes, 2D Scalar Biharmonic, 2D Goursat Biharmonic)
 * ------------------------------------------------------------------------- */"""
