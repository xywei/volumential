# SPDX-License-Identifier: MIT
"""Irreducible algorithmic C99 helpers for 2D wideband Helmholtz FMM.

Bundles ONLY the 9 genuinely non-polyhedral algorithmic C99 routines that fall
outside Loopty's array/loop IR:

1. Dynamic pointer-chasing adaptive quadtree and exact 4-list builders (7):
   ``build_quadtree_2d_c``, ``free_boxes_2d_c``, ``export_boxes_2d_c``,
   ``build_lists_2d_c``, ``get_list_counts_2d_c``, ``export_lists_2d_c``,
   ``free_lists_2d_c``.
2. Mixed-radix 2/3/4/5 Stockham 1D FFT with runtime factorization & plan cache (2):
   ``fft_235_batch_2d_c``, ``test_fft_235_c``.

Compiled exclusively via :func:`volumential._native.build_external_c_aot_library`
(:class:`~loopty.backends.aot.AOTExternalCModule`) with SHA-256 verification and
explicit ``"external-c-unverified"`` manifest provenance.
"""

from __future__ import annotations

from typing import Any


_WIDEBAND_2D_EXT_C_SOURCE: str = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

/* -------------------------------------------------------------------------
 * A. Stockham Mixed-Radix 2/3/4/5 Complex 1D FFT (Precomputed Twiddles)
 * ------------------------------------------------------------------------- */

typedef struct {
    int n;
    int n_stages;
    int rad[40];
    int m_stage[40];
    int q_stage[40];
    int tw_off[40];
    double *tw_r;
    double *tw_i;
} FFTPlan235;

static int fft_plan_init(FFTPlan235 *plan, int n, int num_threads) {
    memset(plan, 0, sizeof(FFTPlan235));
    plan->n = n;
    if (n <= 1) return 0;

    int m = 1;
    int rem = n;
    int ns = 0;
    size_t total_tw = 0;
    while (rem > 1 && ns < 40) {
        int r;
        if ((rem & 3) == 0) r = 4;
        else if ((rem & 1) == 0) r = 2;
        else if ((rem % 3) == 0) r = 3;
        else if ((rem % 5) == 0) r = 5;
        else r = rem;
        int q = rem / r;
        plan->rad[ns] = r;
        plan->m_stage[ns] = m;
        plan->q_stage[ns] = q;
        plan->tw_off[ns] = (int)total_tw;
        if (r == 2 || r == 3 || r == 4 || r == 5) {
            total_tw += (size_t)m;
        }
        m *= r;
        rem = q;
        ++ns;
    }
    plan->n_stages = ns;
    if (total_tw == 0) return 0;

    plan->tw_r = (double *)malloc(total_tw * sizeof(double));
    plan->tw_i = (double *)malloc(total_tw * sizeof(double));
    if (!plan->tw_r || !plan->tw_i) {
        free(plan->tw_r); free(plan->tw_i);
        plan->tw_r = NULL; plan->tw_i = NULL;
        return -1;
    }
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    for (int s = 0; s < ns; ++s) {
        int r = plan->rad[s];
        if (r != 2 && r != 3 && r != 4 && r != 5) continue;
        int ms = plan->m_stage[s];
        int off = plan->tw_off[s];
        double ang_base = (2.0 * M_PI) / (double)(r * ms);
        double *tr = plan->tw_r + off;
        double *ti = plan->tw_i + off;
        if (ms >= 2048) {
            #pragma omp parallel for schedule(static)
            for (int j = 0; j < ms; ++j) {
                double ang = ang_base * (double)j;
                tr[j] = cos(ang);
                ti[j] = sin(ang);
            }
        } else {
            for (int j = 0; j < ms; ++j) {
                double ang = ang_base * (double)j;
                tr[j] = cos(ang);
                ti[j] = sin(ang);
            }
        }
    }
    return 0;
}

static void fft_plan_free(FFTPlan235 *plan) {
    free(plan->tw_r);
    free(plan->tw_i);
    plan->tw_r = NULL;
    plan->tw_i = NULL;
}

static void fft_stockham_exec(
    const FFTPlan235 *plan,
    const double *restrict in_r, const double *restrict in_i,
    double *restrict out_r, double *restrict out_i,
    int sign,
    double *restrict buf_r, double *restrict buf_i
) {
    int n = plan->n;
    if (n <= 1) {
        if (n == 1) {
            out_r[0] = in_r[0];
            out_i[0] = in_i[0];
        }
        return;
    }
    double *ar = out_r, *ai = out_i;
    double *br = buf_r, *bi = buf_i;
    if (in_r != out_r) memcpy(ar, in_r, (size_t)n * sizeof(double));
    if (in_i != out_i) memcpy(ai, in_i, (size_t)n * sizeof(double));

    const double s_sgn = (sign > 0) ? 1.0 : -1.0;
    const double c3_1 = -0.5;
    const double s3_1 = s_sgn * 0.866025403784438646763723170752936183;
    const double c5_1 =  0.309016994374947424102293417182819059;
    const double s5_1 = s_sgn * 0.951056516295153572116439333379382143;
    const double c5_2 = -0.809016994374947424102293417182819059;
    const double s5_2 = s_sgn * 0.587785252292473129168705954639072769;

    for (int st = 0; st < plan->n_stages; ++st) {
        int r = plan->rad[st];
        int m = plan->m_stage[st];
        int q = plan->q_stage[st];
        const double *twr = plan->tw_r + plan->tw_off[st];
        const double *twi = plan->tw_i + plan->tw_off[st];

        if (r == 2) {
            if (m == 1) {
                for (int k = 0; k < q; ++k) {
                    double x0r = ar[k],     x0i = ai[k];
                    double x1r = ar[k + q], x1i = ai[k + q];
                    br[2 * k]     = x0r + x1r; bi[2 * k]     = x0i + x1i;
                    br[2 * k + 1] = x0r - x1r; bi[2 * k + 1] = x0i - x1i;
                }
            } else {
                for (int k = 0; k < q; ++k) {
                    const double *a0r = ar + k * m;
                    const double *a0i = ai + k * m;
                    const double *a1r = ar + (k + q) * m;
                    const double *a1i = ai + (k + q) * m;
                    double *b0r = br + (2 * k) * m;
                    double *b0i = bi + (2 * k) * m;
                    double *b1r = br + (2 * k + 1) * m;
                    double *b1i = bi + (2 * k + 1) * m;
                    for (int j = 0; j < m; ++j) {
                        double wr = twr[j], wi = s_sgn * twi[j];
                        double x0r = a0r[j], x0i = a0i[j];
                        double x1r = a1r[j], x1i = a1i[j];
                        double t1r = wr * x1r - wi * x1i;
                        double t1i = wr * x1i + wi * x1r;
                        b0r[j] = x0r + t1r; b0i[j] = x0i + t1i;
                        b1r[j] = x0r - t1r; b1i[j] = x0i - t1i;
                    }
                }
            }
        } else if (r == 4) {
            if (m == 1) {
                for (int k = 0; k < q; ++k) {
                    double x0r = ar[k],         x0i = ai[k];
                    double x1r = ar[k + q],     x1i = ai[k + q];
                    double x2r = ar[k + 2 * q], x2i = ai[k + 2 * q];
                    double x3r = ar[k + 3 * q], x3i = ai[k + 3 * q];
                    double s0r = x0r + x2r, s0i = x0i + x2i;
                    double s1r = x0r - x2r, s1i = x0i - x2i;
                    double s2r = x1r + x3r, s2i = x1i + x3i;
                    double s3r = x1r - x3r, s3i = x1i - x3i;
                    double j3r = -s_sgn * s3i;
                    double j3i =  s_sgn * s3r;
                    int o0 = 4 * k;
                    br[o0]     = s0r + s2r; bi[o0]     = s0i + s2i;
                    br[o0 + 1] = s1r + j3r; bi[o0 + 1] = s1i + j3i;
                    br[o0 + 2] = s0r - s2r; bi[o0 + 2] = s0i - s2i;
                    br[o0 + 3] = s1r - j3r; bi[o0 + 3] = s1i - j3i;
                }
            } else {
                for (int k = 0; k < q; ++k) {
                    const double *a0r = ar + k * m;
                    const double *a0i = ai + k * m;
                    const double *a1r = ar + (k + q) * m;
                    const double *a1i = ai + (k + q) * m;
                    const double *a2r = ar + (k + 2 * q) * m;
                    const double *a2i = ai + (k + 2 * q) * m;
                    const double *a3r = ar + (k + 3 * q) * m;
                    const double *a3i = ai + (k + 3 * q) * m;
                    double *b0r = br + (4 * k) * m,     *b0i = bi + (4 * k) * m;
                    double *b1r = b0r + m,              *b1i = b0i + m;
                    double *b2r = b0r + 2 * m,          *b2i = b0i + 2 * m;
                    double *b3r = b0r + 3 * m,          *b3i = b0i + 3 * m;
                    for (int j = 0; j < m; ++j) {
                        double w1r = twr[j], w1i = s_sgn * twi[j];
                        double w2r = w1r * w1r - w1i * w1i;
                        double w2i = 2.0 * w1r * w1i;
                        double w3r = w2r * w1r - w2i * w1i;
                        double w3i = w2r * w1i + w2i * w1r;

                        double x0r = a0r[j], x0i = a0i[j];
                        double x1r = w1r * a1r[j] - w1i * a1i[j];
                        double x1i = w1r * a1i[j] + w1i * a1r[j];
                        double x2r = w2r * a2r[j] - w2i * a2i[j];
                        double x2i = w2r * a2i[j] + w2i * a2r[j];
                        double x3r = w3r * a3r[j] - w3i * a3i[j];
                        double x3i = w3r * a3i[j] + w3i * a3r[j];

                        double s0r = x0r + x2r, s0i = x0i + x2i;
                        double s1r = x0r - x2r, s1i = x0i - x2i;
                        double s2r = x1r + x3r, s2i = x1i + x3i;
                        double s3r = x1r - x3r, s3i = x1i - x3i;
                        double j3r = -s_sgn * s3i;
                        double j3i =  s_sgn * s3r;

                        b0r[j] = s0r + s2r; b0i[j] = s0i + s2i;
                        b1r[j] = s1r + j3r; b1i[j] = s1i + j3i;
                        b2r[j] = s0r - s2r; b2i[j] = s0i - s2i;
                        b3r[j] = s1r - j3r; b3i[j] = s1i - j3i;
                    }
                }
            }
        } else if (r == 3) {
            for (int k = 0; k < q; ++k) {
                const double *a0r = ar + k * m,         *a0i = ai + k * m;
                const double *a1r = ar + (k + q) * m,   *a1i = ai + (k + q) * m;
                const double *a2r = ar + (k + 2*q) * m, *a2i = ai + (k + 2*q) * m;
                double *b0r = br + (3 * k) * m, *b0i = bi + (3 * k) * m;
                double *b1r = b0r + m,          *b1i = b0i + m;
                double *b2r = b0r + 2 * m,      *b2i = b0i + 2 * m;
                for (int j = 0; j < m; ++j) {
                    double w1r = twr[j], w1i = s_sgn * twi[j];
                    double w2r = w1r * w1r - w1i * w1i;
                    double w2i = 2.0 * w1r * w1i;
                    double x0r = a0r[j], x0i = a0i[j];
                    double x1r = w1r * a1r[j] - w1i * a1i[j];
                    double x1i = w1r * a1i[j] + w1i * a1r[j];
                    double x2r = w2r * a2r[j] - w2i * a2i[j];
                    double x2i = w2r * a2i[j] + w2i * a2r[j];

                    double s_r = x1r + x2r, s_i = x1i + x2i;
                    double d_r = x1r - x2r, d_i = x1i - x2i;
                    double m1r = x0r + c3_1 * s_r;
                    double m1i = x0i + c3_1 * s_i;
                    double m2r = -s3_1 * d_i;
                    double m2i =  s3_1 * d_r;

                    b0r[j] = x0r + s_r; b0i[j] = x0i + s_i;
                    b1r[j] = m1r + m2r; b1i[j] = m1i + m2i;
                    b2r[j] = m1r - m2r; b2i[j] = m1i - m2i;
                }
            }
        } else if (r == 5) {
            for (int k = 0; k < q; ++k) {
                const double *a0r = ar + k * m,         *a0i = ai + k * m;
                const double *a1r = ar + (k + q) * m,   *a1i = ai + (k + q) * m;
                const double *a2r = ar + (k + 2*q) * m, *a2i = ai + (k + 2*q) * m;
                const double *a3r = ar + (k + 3*q) * m, *a3i = ai + (k + 3*q) * m;
                const double *a4r = ar + (k + 4*q) * m, *a4i = ai + (k + 4*q) * m;
                double *b0r = br + (5 * k) * m, *b0i = bi + (5 * k) * m;
                double *b1r = b0r + m,          *b1i = b0i + m;
                double *b2r = b0r + 2 * m,      *b2i = b0i + 2 * m;
                double *b3r = b0r + 3 * m,      *b3i = b0i + 3 * m;
                double *b4r = b0r + 4 * m,      *b4i = b0i + 4 * m;
                for (int j = 0; j < m; ++j) {
                    double w1r = twr[j], w1i = s_sgn * twi[j];
                    double w2r = w1r * w1r - w1i * w1i;
                    double w2i = 2.0 * w1r * w1i;
                    double w3r = w2r * w1r - w2i * w1i;
                    double w3i = w2r * w1i + w2i * w1r;
                    double w4r = w2r * w2r - w2i * w2i;
                    double w4i = 2.0 * w2r * w2i;

                    double x0r = a0r[j], x0i = a0i[j];
                    double x1r = w1r * a1r[j] - w1i * a1i[j];
                    double x1i = w1r * a1i[j] + w1i * a1r[j];
                    double x2r = w2r * a2r[j] - w2i * a2i[j];
                    double x2i = w2r * a2i[j] + w2i * a2r[j];
                    double x3r = w3r * a3r[j] - w3i * a3i[j];
                    double x3i = w3r * a3i[j] + w3i * a3r[j];
                    double x4r = w4r * a4r[j] - w4i * a4i[j];
                    double x4i = w4r * a4i[j] + w4i * a4r[j];

                    double s1r = x1r + x4r, s1i = x1i + x4i;
                    double d1r = x1r - x4r, d1i = x1i - x4i;
                    double s2r = x2r + x3r, s2i = x2i + x3i;
                    double d2r = x2r - x3r, d2i = x2i - x3i;

                    double m1r = x0r + c5_1 * s1r + c5_2 * s2r;
                    double m1i = x0i + c5_1 * s1i + c5_2 * s2i;
                    double m2r = x0r + c5_2 * s1r + c5_1 * s2r;
                    double m2i = x0i + c5_2 * s1i + c5_1 * s2i;

                    double n1r = -(s5_1 * d1i + s5_2 * d2i);
                    double n1i =  (s5_1 * d1r + s5_2 * d2r);
                    double n2r = -(s5_2 * d1i - s5_1 * d2i);
                    double n2i =  (s5_2 * d1r - s5_1 * d2r);

                    b0r[j] = x0r + s1r + s2r; b0i[j] = x0i + s1i + s2i;
                    b1r[j] = m1r + n1r;       b1i[j] = m1i + n1i;
                    b2r[j] = m2r + n2r;       b2i[j] = m2i + n2i;
                    b3r[j] = m2r - n2r;       b3i[j] = m2i - n2i;
                    b4r[j] = m1r - n1r;       b4i[j] = m1i - n1i;
                }
            }
        } else {
            double ang_base = (s_sgn * 2.0 * M_PI) / (double)(r * m);
            for (int k = 0; k < q; ++k) {
                for (int p = 0; p < r; ++p) {
                    for (int j = 0; j < m; ++j) {
                        double sr = 0.0, si = 0.0;
                        for (int t = 0; t < r; ++t) {
                            int idx = (k + t * q) * m + j;
                            double ang = ang_base * (double)(t * (p * m + j));
                            double wr = cos(ang), wi = sin(ang);
                            sr += wr * ar[idx] - wi * ai[idx];
                            si += wr * ai[idx] + wi * ar[idx];
                        }
                        int o = (r * k + p) * m + j;
                        br[o] = sr; bi[o] = si;
                    }
                }
            }
        }
        double *tr = ar; ar = br; br = tr;
        double *ti = ai; ai = bi; bi = ti;
    }
    if (ar != out_r) {
        memcpy(out_r, ar, (size_t)n * sizeof(double));
        memcpy(out_i, ai, (size_t)n * sizeof(double));
    }
}

static int fft_stockham_235(
    int n,
    const double *restrict in_r, const double *restrict in_i,
    double *restrict out_r, double *restrict out_i,
    int sign,
    double *restrict buf_r, double *restrict buf_i
) {
    FFTPlan235 plan;
    if (fft_plan_init(&plan, n, 1) != 0) return -1;
    fft_stockham_exec(&plan, in_r, in_i, out_r, out_i, sign, buf_r, buf_i);
    fft_plan_free(&plan);
    return 0;
}

#define WH2D_FFT_CACHE_CAP 32
static FFTPlan235 g_fft_cache_plans[WH2D_FFT_CACHE_CAP];
static int32_t g_fft_cache_ns[WH2D_FFT_CACHE_CAP];
static int32_t g_fft_cache_len = 0;

static const FFTPlan235 *fft_plan_get_cached(int32_t n) {
    const FFTPlan235 *found = NULL;
#ifdef _OPENMP
    #pragma omp critical(wh2d_fft_plan_cache)
#endif
    {
        for (int32_t i = 0; i < g_fft_cache_len; ++i) {
            if (g_fft_cache_ns[i] == n) {
                found = &g_fft_cache_plans[i];
                break;
            }
        }
        if (!found && g_fft_cache_len < WH2D_FFT_CACHE_CAP) {
            FFTPlan235 tmp;
            if (fft_plan_init(&tmp, n, 1) == 0) {
                g_fft_cache_plans[g_fft_cache_len] = tmp;
                g_fft_cache_ns[g_fft_cache_len] = n;
                found = &g_fft_cache_plans[g_fft_cache_len];
                g_fft_cache_len += 1;
            }
        }
    }
    return found;
}

int32_t fft_235_batch_2d_c(
    int32_t n_batch, int32_t n,
    const double *in_r, const double *in_i,
    double *out_r, double *out_i,
    int32_t sign, int32_t num_threads
) {
    if (n_batch <= 0 || n <= 0) return 0;
    const FFTPlan235 *cached = fft_plan_get_cached(n);
    FFTPlan235 local_plan;
    const FFTPlan235 *plan_ptr = cached;
    if (!plan_ptr) {
        if (fft_plan_init(&local_plan, n, num_threads) != 0) return -1;
        plan_ptr = &local_plan;
    }
    int err_flag = 0;
    int use_omp = (
        num_threads != 1 && n_batch >= 4 && (int64_t)n_batch * (int64_t)n >= 16384
    );
    if (!use_omp) {
        double *buf_r = (double *)malloc((size_t)n * sizeof(double));
        double *buf_i = (double *)malloc((size_t)n * sizeof(double));
        if (!buf_r || !buf_i) {
            err_flag = 1;
        } else {
            for (int32_t b = 0; b < n_batch; ++b) {
                size_t off = (size_t)b * (size_t)n;
                fft_stockham_exec(
                    plan_ptr,
                    in_r + off, in_i + off,
                    out_r + off, out_i + off,
                    sign, buf_r, buf_i
                );
            }
        }
        free(buf_r);
        free(buf_i);
        if (!cached) fft_plan_free(&local_plan);
        return err_flag ? -1 : 0;
    }
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif
    #pragma omp parallel
    {
        double *buf_r = (double *)malloc((size_t)n * sizeof(double));
        double *buf_i = (double *)malloc((size_t)n * sizeof(double));
        if (!buf_r || !buf_i) {
            #pragma omp atomic write
            err_flag = 1;
        } else {
            #pragma omp for schedule(dynamic, 1)
            for (int32_t b = 0; b < n_batch; ++b) {
                size_t off = (size_t)b * (size_t)n;
                fft_stockham_exec(
                    plan_ptr,
                    in_r + off, in_i + off,
                    out_r + off, out_i + off,
                    sign, buf_r, buf_i
                );
            }
        }
        free(buf_r);
        free(buf_i);
    }
    if (!cached) fft_plan_free(&local_plan);
    return err_flag ? -1 : 0;
}

int32_t test_fft_235_c(
    int32_t n, const double *in_r, const double *in_i,
    double *out_r, double *out_i, int32_t sign
) {
    double *br = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double *bi = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!br || !bi) { free(br); free(bi); return -1; }
    int rc = fft_stockham_235(n, in_r, in_i, out_r, out_i, sign, br, bi);
    free(br); free(bi);
    return rc;
}

/* -------------------------------------------------------------------------
 * B. Compiled C99 Adaptive 2D Quadtree & Exact Four-List Construction
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t level;
    int32_t ix;
    int32_t iy;
    int32_t parent;
    int32_t child[4];
    int32_t src_start;
    int32_t src_end;
    int32_t tgt_start;
    int32_t tgt_end;
    int32_t is_leaf;
    int32_t n_colleagues;
    int32_t colleagues[9];
    double cx;
    double cy;
    double side;
} Box2D;

static int ensure_box_cap(Box2D **boxes, int32_t *cap, int32_t needed) {
    if (needed <= *cap) return 0;
    int32_t ncap = (*cap == 0) ? 256 : (*cap * 2);
    while (ncap < needed) ncap *= 2;
    Box2D *nb = (Box2D *)realloc(*boxes, (size_t)ncap * sizeof(Box2D));
    if (!nb) return -1;
    *boxes = nb;
    *cap = ncap;
    return 0;
}

static void partition_quad(
    const double *px, const double *py,
    int32_t *perm, int32_t *tmp_perm,
    int32_t start, int32_t end,
    double cx, double cy,
    int32_t q_start[4], int32_t q_end[4]
) {
    int32_t cnt[4] = {0, 0, 0, 0};
    for (int32_t i = start; i < end; ++i) {
        int32_t id = perm[i];
        int q = (px[id] >= cx ? 1 : 0) | (py[id] >= cy ? 2 : 0);
        cnt[q] += 1;
    }
    int32_t off[4];
    off[0] = start;
    off[1] = off[0] + cnt[0];
    off[2] = off[1] + cnt[1];
    off[3] = off[2] + cnt[2];
    for (int q = 0; q < 4; ++q) {
        q_start[q] = off[q];
        q_end[q] = off[q] + cnt[q];
    }
    int32_t cur[4] = {off[0], off[1], off[2], off[3]};
    for (int32_t i = start; i < end; ++i) {
        int32_t id = perm[i];
        int q = (px[id] >= cx ? 1 : 0) | (py[id] >= cy ? 2 : 0);
        tmp_perm[cur[q]++] = id;
    }
    memcpy(perm + start, tmp_perm + start, (size_t)(end - start) * sizeof(int32_t));
}

int32_t build_quadtree_2d_c(
    int32_t n_src, const double *sx, const double *sy,
    int32_t n_tgt, const double *tx, const double *ty,
    int32_t same_src_tgt,
    double root_cx, double root_cy, double root_side,
    int32_t ncrit, int32_t max_level,
    int32_t *src_perm, int32_t *tgt_perm,
    int32_t *out_n_boxes, int32_t *out_max_level,
    int32_t *out_lvl_start, int32_t *out_lvl_end,
    int64_t *out_boxes_handle
) {
    for (int32_t i = 0; i < n_src; ++i) src_perm[i] = i;
    if (!same_src_tgt) {
        for (int32_t i = 0; i < n_tgt; ++i) tgt_perm[i] = i;
    }
    size_t n_src_alloc = (size_t)(n_src > 0 ? n_src : 1);
    int32_t *tmp_src = (int32_t *)malloc(n_src_alloc * sizeof(int32_t));
    int32_t *tmp_tgt = same_src_tgt ? NULL :
        (int32_t *)malloc((size_t)(n_tgt > 0 ? n_tgt : 1) * sizeof(int32_t));
    if (!tmp_src || (!same_src_tgt && !tmp_tgt)) {
        free(tmp_src); free(tmp_tgt);
        return -1;
    }

    Box2D *boxes = NULL;
    int32_t cap = 0;
    if (ensure_box_cap(&boxes, &cap, 64) != 0) {
        free(tmp_src); free(tmp_tgt);
        return -1;
    }

    Box2D *root = &boxes[0];
    memset(root, 0, sizeof(Box2D));
    root->level = 0;
    root->ix = 0; root->iy = 0;
    root->parent = -1;
    for (int q = 0; q < 4; ++q) root->child[q] = -1;
    root->src_start = 0; root->src_end = n_src;
    root->tgt_start = 0; root->tgt_end = n_tgt;
    root->is_leaf = 1;
    root->cx = root_cx; root->cy = root_cy; root->side = root_side;

    int32_t n_boxes = 1;
    out_lvl_start[0] = 0;
    out_lvl_end[0] = 1;
    int32_t actual_max_level = 0;

    for (int32_t lvl = 0; lvl < max_level; ++lvl) {
        int32_t b_start = out_lvl_start[lvl];
        int32_t b_end = out_lvl_end[lvl];
        int32_t next_start = n_boxes;
        for (int32_t b = b_start; b < b_end; ++b) {
            int32_t ns = boxes[b].src_end - boxes[b].src_start;
            int32_t nt = boxes[b].tgt_end - boxes[b].tgt_start;
            if (ns <= ncrit && nt <= ncrit) {
                boxes[b].is_leaf = 1;
                continue;
            }
            boxes[b].is_leaf = 0;
            double cx = boxes[b].cx;
            double cy = boxes[b].cy;
            double h_child = 0.5 * boxes[b].side;
            int32_t b_ix = boxes[b].ix;
            int32_t b_iy = boxes[b].iy;
            int32_t s_start = boxes[b].src_start, s_end = boxes[b].src_end;
            int32_t t_start = boxes[b].tgt_start, t_end = boxes[b].tgt_end;

            int32_t sq_s[4], sq_e[4], tq_s[4], tq_e[4];
            partition_quad(
                sx, sy, src_perm, tmp_src, s_start, s_end, cx, cy, sq_s, sq_e
            );
            if (same_src_tgt) {
                for (int q = 0; q < 4; ++q) { tq_s[q] = sq_s[q]; tq_e[q] = sq_e[q]; }
            } else {
                partition_quad(
                    tx, ty, tgt_perm, tmp_tgt, t_start, t_end, cx, cy, tq_s, tq_e
                );
            }

            if (ensure_box_cap(&boxes, &cap, n_boxes + 4) != 0) {
                free(tmp_src); free(tmp_tgt); free(boxes);
                return -1;
            }
            for (int q = 0; q < 4; ++q) {
                if (sq_e[q] == sq_s[q] && tq_e[q] == tq_s[q]) continue;
                int32_t cid = n_boxes++;
                boxes[b].child[q] = cid;
                Box2D *cb = &boxes[cid];
                memset(cb, 0, sizeof(Box2D));
                cb->level = lvl + 1;
                cb->ix = 2 * b_ix + (q & 1);
                cb->iy = 2 * b_iy + ((q >> 1) & 1);
                cb->parent = b;
                for (int c = 0; c < 4; ++c) cb->child[c] = -1;
                cb->src_start = sq_s[q]; cb->src_end = sq_e[q];
                cb->tgt_start = tq_s[q]; cb->tgt_end = tq_e[q];
                cb->is_leaf = 1;
                cb->cx = cx + ((q & 1) ? 0.5 : -0.5) * h_child;
                cb->cy = cy + (((q >> 1) & 1) ? 0.5 : -0.5) * h_child;
                cb->side = h_child;
            }
        }
        if (n_boxes == next_start) {
            break;
        }
        actual_max_level = lvl + 1;
        out_lvl_start[lvl + 1] = next_start;
        out_lvl_end[lvl + 1] = n_boxes;
    }

    if (same_src_tgt) {
        memcpy(tgt_perm, src_perm, (size_t)n_src * sizeof(int32_t));
    }
    free(tmp_src);
    free(tmp_tgt);

    /* Build exact same-level colleagues in O(N_boxes) top-down */
    boxes[0].n_colleagues = 1;
    boxes[0].colleagues[0] = 0;
    for (int32_t lvl = 1; lvl <= actual_max_level; ++lvl) {
        for (int32_t b = out_lvl_start[lvl]; b < out_lvl_end[lvl]; ++b) {
            int32_t p = boxes[b].parent;
            int32_t b_ix = boxes[b].ix;
            int32_t b_iy = boxes[b].iy;
            int32_t nc = 0;
            int32_t p_nc = boxes[p].n_colleagues;
            for (int32_t ci = 0; ci < p_nc; ++ci) {
                int32_t pc = boxes[p].colleagues[ci];
                for (int q = 0; q < 4; ++q) {
                    int32_t cand = boxes[pc].child[q];
                    if (cand < 0) continue;
                    int32_t dx = boxes[cand].ix - b_ix;
                    int32_t dy = boxes[cand].iy - b_iy;
                    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) {
                        boxes[b].colleagues[nc++] = cand;
                    }
                }
            }
            boxes[b].n_colleagues = nc;
        }
    }

    *out_n_boxes = n_boxes;
    *out_max_level = actual_max_level;
    *out_boxes_handle = (int64_t)(uintptr_t)boxes;
    return 0;
}

void free_boxes_2d_c(int64_t boxes_handle) {
    free((void *)(uintptr_t)boxes_handle);
}

void export_boxes_2d_c(
    int64_t boxes_handle, int32_t n_boxes,
    int32_t *level, int32_t *ix, int32_t *iy, int32_t *parent,
    int32_t *children, int32_t *src_start, int32_t *src_end,
    int32_t *tgt_start, int32_t *tgt_end, int32_t *is_leaf,
    double *cx, double *cy, double *side
) {
    const Box2D *boxes = (const Box2D *)(uintptr_t)boxes_handle;
    for (int32_t b = 0; b < n_boxes; ++b) {
        level[b] = boxes[b].level;
        ix[b] = boxes[b].ix;
        iy[b] = boxes[b].iy;
        parent[b] = boxes[b].parent;
        for (int q = 0; q < 4; ++q) children[4 * b + q] = boxes[b].child[q];
        src_start[b] = boxes[b].src_start;
        src_end[b] = boxes[b].src_end;
        tgt_start[b] = boxes[b].tgt_start;
        tgt_end[b] = boxes[b].tgt_end;
        is_leaf[b] = boxes[b].is_leaf;
        cx[b] = boxes[b].cx;
        cy[b] = boxes[b].cy;
        side[b] = boxes[b].side;
    }
}

static inline int boxes_adjacent(const Box2D *a, const Box2D *b) {
    int32_t la = a->level, lb = b->level;
    int64_t ax0, ax1, ay0, ay1, bx0, bx1, by0, by1;
    if (la <= lb) {
        int32_t sh = lb - la;
        ax0 = ((int64_t)a->ix) << sh;
        ax1 = ((int64_t)(a->ix + 1)) << sh;
        ay0 = ((int64_t)a->iy) << sh;
        ay1 = ((int64_t)(a->iy + 1)) << sh;
        bx0 = (int64_t)b->ix;
        bx1 = (int64_t)(b->ix + 1);
        by0 = (int64_t)b->iy;
        by1 = (int64_t)(b->iy + 1);
    } else {
        int32_t sh = la - lb;
        ax0 = (int64_t)a->ix;
        ax1 = (int64_t)(a->ix + 1);
        ay0 = (int64_t)a->iy;
        ay1 = (int64_t)(a->iy + 1);
        bx0 = ((int64_t)b->ix) << sh;
        bx1 = ((int64_t)(b->ix + 1)) << sh;
        by0 = ((int64_t)b->iy) << sh;
        by1 = ((int64_t)(b->iy + 1)) << sh;
    }
    return (ax0 <= bx1 && bx0 <= ax1 && ay0 <= by1 && by0 <= ay1);
}

typedef struct {
    int32_t *a;
    int32_t *b;
    int32_t len;
    int32_t cap;
} PairVec;

static int pv_push(PairVec *v, int32_t a, int32_t b) {
    if (v->len >= v->cap) {
        int32_t ncap = (v->cap == 0) ? 256 : (v->cap * 2);
        int32_t *na = (int32_t *)realloc(v->a, (size_t)ncap * sizeof(int32_t));
        if (!na) return -1;
        v->a = na;
        int32_t *nb = (int32_t *)realloc(v->b, (size_t)ncap * sizeof(int32_t));
        if (!nb) return -1;
        v->b = nb;
        v->cap = ncap;
    }
    v->a[v->len] = a;
    v->b[v->len] = b;
    v->len += 1;
    return 0;
}

static void pv_free(PairVec *v) {
    free(v->a); free(v->b);
    v->a = NULL; v->b = NULL; v->len = 0; v->cap = 0;
}

typedef struct {
    PairVec list1;
    PairVec list2;
    PairVec list3;
    PairVec list4;
} Lists2D;

int32_t build_lists_2d_c(
    int64_t boxes_handle, int32_t n_boxes, int64_t *out_lists_handle
) {
    const Box2D *boxes = (const Box2D *)(uintptr_t)boxes_handle;
    *out_lists_handle = 0;
    Lists2D *L = (Lists2D *)calloc(1, sizeof(Lists2D));
    if (!L) return -1;

    int32_t stack_cap = 256;
    int32_t *stack = (int32_t *)malloc((size_t)stack_cap * sizeof(int32_t));
    if (!stack) { free(L); return -1; }

    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t b_has_tgt = (boxes[b].tgt_end > boxes[b].tgt_start);
        int32_t b_has_src = (boxes[b].src_end > boxes[b].src_start);

        if (b_has_tgt && boxes[b].level >= 2) {
            int32_t p = boxes[b].parent;
            int32_t p_nc = boxes[p].n_colleagues;
            int32_t b_ix = boxes[b].ix, b_iy = boxes[b].iy;
            for (int32_t ci = 0; ci < p_nc; ++ci) {
                int32_t pc = boxes[p].colleagues[ci];
                for (int q = 0; q < 4; ++q) {
                    int32_t cand = boxes[pc].child[q];
                    if (cand < 0) continue;
                    if (boxes[cand].src_end <= boxes[cand].src_start) continue;
                    int32_t dx = b_ix - boxes[cand].ix;
                    int32_t dy = b_iy - boxes[cand].iy;
                    if (abs(dx) > 1 || abs(dy) > 1) {
                        if (pv_push(&L->list2, b, cand) != 0) goto oom;
                    }
                }
            }
        }

        if (!boxes[b].is_leaf) continue;

        if (b_has_tgt && b_has_src) {
            if (pv_push(&L->list1, b, b) != 0) goto oom;
        }
        int32_t nc = boxes[b].n_colleagues;
        for (int32_t ci = 0; ci < nc; ++ci) {
            int32_t c = boxes[b].colleagues[ci];
            if (c == b) continue;
            if (boxes[c].is_leaf) {
                if (b_has_tgt && boxes[c].src_end > boxes[c].src_start) {
                    if (pv_push(&L->list1, b, c) != 0) goto oom;
                }
            } else {
                int32_t sp = 0;
                for (int q = 0; q < 4; ++q) {
                    int32_t ch = boxes[c].child[q];
                    if (ch >= 0) stack[sp++] = ch;
                }
                while (sp > 0) {
                    int32_t d = stack[--sp];
                    if (!boxes_adjacent(&boxes[b], &boxes[d])) {
                        if (b_has_tgt && boxes[d].src_end > boxes[d].src_start) {
                            if (pv_push(&L->list3, b, d) != 0) goto oom;
                        }
                        if (b_has_src && boxes[d].tgt_end > boxes[d].tgt_start) {
                            if (pv_push(&L->list4, d, b) != 0) goto oom;
                        }
                    } else if (boxes[d].is_leaf) {
                        if (b_has_tgt && boxes[d].src_end > boxes[d].src_start) {
                            if (pv_push(&L->list1, b, d) != 0) goto oom;
                        }
                        if (b_has_src && boxes[d].tgt_end > boxes[d].tgt_start) {
                            if (pv_push(&L->list1, d, b) != 0) goto oom;
                        }
                    } else {
                        if (sp + 4 > stack_cap) {
                            int32_t ncap = stack_cap * 2;
                            int32_t *ns = (int32_t *)realloc(
                                stack, (size_t)ncap * sizeof(int32_t)
                            );
                            if (!ns) goto oom;
                            stack = ns; stack_cap = ncap;
                        }
                        for (int q = 0; q < 4; ++q) {
                            int32_t ch = boxes[d].child[q];
                            if (ch >= 0) stack[sp++] = ch;
                        }
                    }
                }
            }
        }
    }
    free(stack);
    *out_lists_handle = (int64_t)(uintptr_t)L;
    return 0;

oom:
    free(stack);
    pv_free(&L->list1); pv_free(&L->list2);
    pv_free(&L->list3); pv_free(&L->list4);
    free(L);
    return -1;
}

void get_list_counts_2d_c(
    int64_t lists_handle,
    int32_t *n1, int32_t *n2, int32_t *n3, int32_t *n4
) {
    const Lists2D *L = (const Lists2D *)(uintptr_t)lists_handle;
    *n1 = L->list1.len;
    *n2 = L->list2.len;
    *n3 = L->list3.len;
    *n4 = L->list4.len;
}

void export_lists_2d_c(
    int64_t lists_handle,
    int32_t *l1_t, int32_t *l1_s,
    int32_t *l2_t, int32_t *l2_s,
    int32_t *l3_t, int32_t *l3_s,
    int32_t *l4_t, int32_t *l4_s
) {
    const Lists2D *L = (const Lists2D *)(uintptr_t)lists_handle;
    if (L->list1.len > 0) {
        memcpy(l1_t, L->list1.a, (size_t)L->list1.len * sizeof(int32_t));
        memcpy(l1_s, L->list1.b, (size_t)L->list1.len * sizeof(int32_t));
    }
    if (L->list2.len > 0) {
        memcpy(l2_t, L->list2.a, (size_t)L->list2.len * sizeof(int32_t));
        memcpy(l2_s, L->list2.b, (size_t)L->list2.len * sizeof(int32_t));
    }
    if (L->list3.len > 0) {
        memcpy(l3_t, L->list3.a, (size_t)L->list3.len * sizeof(int32_t));
        memcpy(l3_s, L->list3.b, (size_t)L->list3.len * sizeof(int32_t));
    }
    if (L->list4.len > 0) {
        memcpy(l4_t, L->list4.a, (size_t)L->list4.len * sizeof(int32_t));
        memcpy(l4_s, L->list4.b, (size_t)L->list4.len * sizeof(int32_t));
    }
}

void free_lists_2d_c(int64_t lists_handle) {
    if (!lists_handle) return;
    Lists2D *L = (Lists2D *)(uintptr_t)lists_handle;
    pv_free(&L->list1); pv_free(&L->list2);
    pv_free(&L->list3); pv_free(&L->list4);
    free(L);
}
"""


def _wideband_2d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return ``AOTExternalCFunc`` specs for the 9 irreducible C99 helpers."""
    return (
        {
            "name": "build_quadtree_2d_c",
            "arg_names": (
                "n_src",
                "sx",
                "sy",
                "n_tgt",
                "tx",
                "ty",
                "same_src_tgt",
                "root_cx",
                "root_cy",
                "root_side",
                "ncrit",
                "max_level",
                "src_perm",
                "tgt_perm",
                "out_n_boxes",
                "out_max_level",
                "out_lvl_start",
                "out_lvl_end",
                "out_boxes_handle",
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "int32",
                "double",
                "double",
                "double",
                "int32",
                "int32",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int64 *",
            ),
            "restype": "int32",
        },
        {
            "name": "free_boxes_2d_c",
            "arg_names": ("boxes_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "export_boxes_2d_c",
            "arg_names": (
                "boxes_handle",
                "n_boxes",
                "level",
                "ix",
                "iy",
                "parent",
                "children",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "is_leaf",
                "cx",
                "cy",
                "side",
            ),
            "arg_dtypes": (
                "int64",
                "int32",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "build_lists_2d_c",
            "arg_names": ("boxes_handle", "n_boxes", "out_lists_handle"),
            "arg_dtypes": ("int64", "int32", "int64 *"),
            "restype": "int32",
        },
        {
            "name": "get_list_counts_2d_c",
            "arg_names": ("lists_handle", "n1", "n2", "n3", "n4"),
            "arg_dtypes": ("int64", "int32 *", "int32 *", "int32 *", "int32 *"),
        },
        {
            "name": "export_lists_2d_c",
            "arg_names": (
                "lists_handle",
                "l1_t",
                "l1_s",
                "l2_t",
                "l2_s",
                "l3_t",
                "l3_s",
                "l4_t",
                "l4_s",
            ),
            "arg_dtypes": (
                "int64",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
            ),
        },
        {
            "name": "free_lists_2d_c",
            "arg_names": ("lists_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "fft_235_batch_2d_c",
            "arg_names": (
                "n_batch",
                "n",
                "in_r",
                "in_i",
                "out_r",
                "out_i",
                "sign",
                "num_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
                "int32",
            ),
            "restype": "int32",
        },
        {
            "name": "test_fft_235_c",
            "arg_names": ("n", "in_r", "in_i", "out_r", "out_i", "sign"),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "int32",
            ),
            "restype": "int32",
        },
    )


#: Explicit audit rationale for every external C99 symbol retained in
#: :class:`~loopty.backends.aot.AOTExternalCModule` (all translation, near-field,
#: P2M/L2P/List-3/List-4, Hankel, and Rokhlin-table stages run as checked Loopty
#: ``@kernel``s).
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {
    "build_quadtree_2d_c": (
        "Dynamic heap-allocated adaptive quadtree builder returning opaque C handle."
    ),
    "free_boxes_2d_c": "Frees opaque heap-allocated C quadtree box handle.",
    "export_boxes_2d_c": (
        "Exports dynamic C struct arrays from opaque quadtree handle."
    ),
    "build_lists_2d_c": (
        "Dynamic pointer-chasing 4-list builder returning opaque C handle."
    ),
    "get_list_counts_2d_c": "Reads dynamic 4-list counts from opaque C handle.",
    "export_lists_2d_c": "Exports dynamic 4-list CSR buffers from opaque C handle.",
    "free_lists_2d_c": "Frees opaque heap-allocated 4-list handle.",
    "fft_235_batch_2d_c": (
        "Mixed-radix 2/3/4/5 Stockham FFT with runtime factorization & plan cache."
    ),
    "test_fft_235_c": "Test entrypoint for mixed-radix 2/3/4/5 Stockham FFT.",
}
