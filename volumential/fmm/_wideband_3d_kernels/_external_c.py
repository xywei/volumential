# SPDX-License-Identifier: MIT
"""Minimal irreducible C99 helpers for 3D wideband Helmholtz FMM.

Retains ONLY the genuinely irreducible pointer-chasing / heap-allocated
algorithms that lie outside Loopty's array-kernel model:

1. Adaptive 3D octree and 64-bit open-addressing hash-table 4-list builders
   returning opaque C handles (7 functions).
2. Mixed-radix 2/3/4/5 Stockham 1D azimuthal FFT primitive and its test
   entrypoint (2 functions; invoked from checked high-frequency Loopty LIR
   kernels via ``@loopty.foreign``).

All 15 numerical evaluation, translation, and crossover kernels live as
checked Loopty ``@kernel(non_polyhedral=True)`` stages compiled in a single
:class:`~loopty.StageBundle`, and OpenMP thread control uses
:func:`loopty.runtime.set_num_threads`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from loopty.aot import AOTExternalCFunc, AOTExternalCModule


_EXT_EXTRA_CFLAGS_3D: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)

_C_HEADER_3D: str = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>


#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif
"""

_FFT_C_SOURCE_3D: str = r"""
static inline void _sincos_d(double x, double *s, double *c) {
    /* Branchless FP64 Cody-Waite + degree-13/14 minimax polynomial (error < 2e-16
     * for |x| <= 1e5). Auto-vectorizes cleanly with AVX2/AVX-512 FMA without scalar
     * libm calls. */
    if (fabs(x) > 1.0e5) {
        *s = sin(x);
        *c = cos(x);
        return;
    }
    const double inv_pio2 = 0.636619772367581343075535053490057448;
    const double pio2_hi = 1.57079632673412561417e+00;
    const double pio2_lo = 6.07710050650619224932e-11;
    const double kf = floor(x * inv_pio2 + 0.5);
    const double t = (x - kf * pio2_hi) - kf * pio2_lo;
    const double t2 = t * t;
    const double st =
        t *
        (1.0 + t2 * (-1.66666666666666657415e-01 +
                     t2 * (8.33333333333333321769e-03 +
                           t2 * (-1.98412698412698412525e-04 +
                                 t2 * (2.75573192239858925106e-06 +
                                       t2 * (-2.50521083854417202242e-08 +
                                             t2 * 1.60590438368216133409e-10))))));
    const double ct =
        1.0 +
        t2 * (-5.00000000000000000000e-01 +
              t2 * (4.16666666666666643537e-02 +
                    t2 * (-1.38888888888888894192e-03 +
                          t2 * (2.48015873015873015657e-05 +
                                t2 * (-2.75573192239858882740e-07 +
                                      t2 * (2.08767569878680999850e-09 -
                                            t2 * 1.14707455977297247139e-11))))));
    const int q = (int)((int64_t)kf) & 3;
    const double s0 = (q & 1) ? ct : st;
    const double c0 = (q & 1) ? st : ct;
    *s = (q & 2) ? -s0 : s0;
    *c = ((q + 1) & 2) ? -c0 : c0;
}

/* -------------------------------------------------------------------------
 * A. Mixed-Radix 2/3/4/5 Stockham 1D FFT (sign = -1 forward, +1 unnorm inv)
 * ------------------------------------------------------------------------- */

static int _is_5smooth_c(int n) {
    if (n <= 0)
        return 0;
    while ((n % 2) == 0)
        n /= 2;
    while ((n % 3) == 0)
        n /= 3;
    while ((n % 5) == 0)
        n /= 5;
    return n == 1;
}

static void _fft_235_stockham(int n, const double *in_r, const double *in_i,
                              double *out_r, double *out_i, double *tmp_r,
                              double *tmp_i, int sign) {
    if (n <= 1) {
        if (n == 1) {
            out_r[0] = in_r[0];
            out_i[0] = in_i[0];
        }
        return;
    }
    double *src_r = out_r;
    double *src_i = out_i;
    double *dst_r = tmp_r;
    double *dst_i = tmp_i;
    memcpy(src_r, in_r, (size_t)n * sizeof(double));
    memcpy(src_i, in_i, (size_t)n * sizeof(double));

    int s = 1;
    int m = n;
    const double sgn = (sign < 0) ? -1.0 : 1.0;

    while (m > 1) {
        int r = 0;
        if ((m % 4) == 0)
            r = 4;
        else if ((m % 2) == 0)
            r = 2;
        else if ((m % 3) == 0)
            r = 3;
        else if ((m % 5) == 0)
            r = 5;
        else
            break;

        int q = m / r;
        const double ang_base = sgn * 2.0 * M_PI / (double)(r * s);

        if (r == 2) {
            for (int k = 0; k < s; ++k) {
                double tw_i, tw_r;
                _sincos_d(ang_base * (double)k, &tw_i, &tw_r);
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    double a_r = src_r[i0], a_i = src_i[i0];
                    double b_r = src_r[i1], b_i = src_i[i1];
                    double tb_r = tw_r * b_r - tw_i * b_i;
                    double tb_i = tw_r * b_i + tw_i * b_r;
                    int o0 = (2 * j) * s + k;
                    int o1 = (2 * j + 1) * s + k;
                    dst_r[o0] = a_r + tb_r;
                    dst_i[o0] = a_i + tb_i;
                    dst_r[o1] = a_r - tb_r;
                    dst_i[o1] = a_i - tb_i;
                }
            }
        } else if (r == 4) {
            for (int k = 0; k < s; ++k) {
                double w1_i, w1_r, w2_i, w2_r, w3_i, w3_r;
                _sincos_d(ang_base * (double)k, &w1_i, &w1_r);
                w2_r = w1_r * w1_r - w1_i * w1_i;
                w2_i = 2.0 * w1_r * w1_i;
                w3_r = w2_r * w1_r - w2_i * w1_i;
                w3_i = w2_r * w1_i + w2_i * w1_r;
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    int i2 = (j + 2 * q) * s + k;
                    int i3 = (j + 3 * q) * s + k;
                    double x0r = src_r[i0], x0i = src_i[i0];
                    double b1r = src_r[i1], b1i = src_i[i1];
                    double b2r = src_r[i2], b2i = src_i[i2];
                    double b3r = src_r[i3], b3i = src_i[i3];
                    double x1r = w1_r * b1r - w1_i * b1i;
                    double x1i = w1_r * b1i + w1_i * b1r;
                    double x2r = w2_r * b2r - w2_i * b2i;
                    double x2i = w2_r * b2i + w2_i * b2r;
                    double x3r = w3_r * b3r - w3_i * b3i;
                    double x3i = w3_r * b3i + w3_i * b3r;

                    double t0r = x0r + x2r, t0i = x0i + x2i;
                    double t1r = x0r - x2r, t1i = x0i - x2i;
                    double t2r = x1r + x3r, t2i = x1i + x3i;
                    double t3r = x1r - x3r, t3i = x1i - x3i;
                    /* sgn * i * t3 = (-sgn * t3i, +sgn * t3r) */
                    double j3r = -sgn * t3i;
                    double j3i = sgn * t3r;

                    int o0 = (4 * j) * s + k;
                    int o1 = (4 * j + 1) * s + k;
                    int o2 = (4 * j + 2) * s + k;
                    int o3 = (4 * j + 3) * s + k;
                    dst_r[o0] = t0r + t2r;
                    dst_i[o0] = t0i + t2i;
                    dst_r[o1] = t1r + j3r;
                    dst_i[o1] = t1i + j3i;
                    dst_r[o2] = t0r - t2r;
                    dst_i[o2] = t0i - t2i;
                    dst_r[o3] = t1r - j3r;
                    dst_i[o3] = t1i - j3i;
                }
            }
        } else if (r == 3) {
            const double c1 = -0.5;
            const double s1 = sgn * 0.86602540378443864676372317075294;
            for (int k = 0; k < s; ++k) {
                double w1_i, w1_r, w2_i, w2_r;
                _sincos_d(ang_base * (double)k, &w1_i, &w1_r);
                w2_r = w1_r * w1_r - w1_i * w1_i;
                w2_i = 2.0 * w1_r * w1_i;
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    int i2 = (j + 2 * q) * s + k;
                    double x0r = src_r[i0], x0i = src_i[i0];
                    double b1r = src_r[i1], b1i = src_i[i1];
                    double b2r = src_r[i2], b2i = src_i[i2];
                    double x1r = w1_r * b1r - w1_i * b1i;
                    double x1i = w1_r * b1i + w1_i * b1r;
                    double x2r = w2_r * b2r - w2_i * b2i;
                    double x2i = w2_r * b2i + w2_i * b2r;
                    double sr = x1r + x2r, si = x1i + x2i;
                    double dr = x1r - x2r, di = x1i - x2i;
                    double m1r = x0r + c1 * sr, m1i = x0i + c1 * si;
                    double m2r = -s1 * di, m2i = s1 * dr;
                    int o0 = (3 * j) * s + k;
                    int o1 = (3 * j + 1) * s + k;
                    int o2 = (3 * j + 2) * s + k;
                    dst_r[o0] = x0r + sr;
                    dst_i[o0] = x0i + si;
                    dst_r[o1] = m1r + m2r;
                    dst_i[o1] = m1i + m2i;
                    dst_r[o2] = m1r - m2r;
                    dst_i[o2] = m1i - m2i;
                }
            }
        } else { /* r == 5 */
            const double c1 = 0.30901699437494742410229341718282;
            const double c2 = -0.80901699437494742410229341718282;
            const double s1 = sgn * 0.95105651629515357211643933337938;
            const double s2 = sgn * 0.58778525229247312916870595463907;
            for (int k = 0; k < s; ++k) {
                double w1_i, w1_r, w2_i, w2_r, w3_i, w3_r, w4_i, w4_r;
                _sincos_d(ang_base * (double)k, &w1_i, &w1_r);
                w2_r = w1_r * w1_r - w1_i * w1_i;
                w2_i = 2.0 * w1_r * w1_i;
                w3_r = w2_r * w1_r - w2_i * w1_i;
                w3_i = w2_r * w1_i + w2_i * w1_r;
                w4_r = w2_r * w2_r - w2_i * w2_i;
                w4_i = 2.0 * w2_r * w2_i;
                for (int j = 0; j < q; ++j) {
                    int i0 = j * s + k;
                    int i1 = (j + q) * s + k;
                    int i2 = (j + 2 * q) * s + k;
                    int i3 = (j + 3 * q) * s + k;
                    int i4 = (j + 4 * q) * s + k;
                    double x0r = src_r[i0], x0i = src_i[i0];
                    double x1r = w1_r * src_r[i1] - w1_i * src_i[i1];
                    double x1i = w1_r * src_i[i1] + w1_i * src_r[i1];
                    double x2r = w2_r * src_r[i2] - w2_i * src_i[i2];
                    double x2i = w2_r * src_i[i2] + w2_i * src_r[i2];
                    double x3r = w3_r * src_r[i3] - w3_i * src_i[i3];
                    double x3i = w3_r * src_i[i3] + w3_i * src_r[i3];
                    double x4r = w4_r * src_r[i4] - w4_i * src_i[i4];
                    double x4i = w4_r * src_i[i4] + w4_i * src_r[i4];

                    double s14r = x1r + x4r, s14i = x1i + x4i;
                    double d14r = x1r - x4r, d14i = x1i - x4i;
                    double s23r = x2r + x3r, s23i = x2i + x3i;
                    double d23r = x2r - x3r, d23i = x2i - x3i;

                    int o0 = (5 * j) * s + k;
                    int o1 = (5 * j + 1) * s + k;
                    int o2 = (5 * j + 2) * s + k;
                    int o3 = (5 * j + 3) * s + k;
                    int o4 = (5 * j + 4) * s + k;

                    dst_r[o0] = x0r + s14r + s23r;
                    dst_i[o0] = x0i + s14i + s23i;

                    double a1r = x0r + c1 * s14r + c2 * s23r;
                    double a1i = x0i + c1 * s14i + c2 * s23i;
                    double b1r = -(s1 * d14i + s2 * d23i);
                    double b1i = (s1 * d14r + s2 * d23r);
                    dst_r[o1] = a1r + b1r;
                    dst_i[o1] = a1i + b1i;
                    dst_r[o4] = a1r - b1r;
                    dst_i[o4] = a1i - b1i;

                    double a2r = x0r + c2 * s14r + c1 * s23r;
                    double a2i = x0i + c2 * s14i + c1 * s23i;
                    double b2r = -(s2 * d14i - s1 * d23i);
                    double b2i = (s2 * d14r - s1 * d23r);
                    dst_r[o2] = a2r + b2r;
                    dst_i[o2] = a2i + b2i;
                    dst_r[o3] = a2r - b2r;
                    dst_i[o3] = a2i - b2i;
                }
            }
        }
        double *tr = src_r;
        src_r = dst_r;
        dst_r = tr;
        double *ti = src_i;
        src_i = dst_i;
        dst_i = ti;
        s *= r;
        m = q;
    }

    if (src_r != out_r) {
        memcpy(out_r, src_r, (size_t)n * sizeof(double));
        memcpy(out_i, src_i, (size_t)n * sizeof(double));
    }
}

int32_t test_fft_235_3d_c(int32_t n, const double *in_r, const double *in_i,
                          double *out_r,
                      double *out_i, int32_t sign) {
    if (!_is_5smooth_c(n))
        return -1;
    double *tr = (double *)malloc((size_t)n * sizeof(double));
    double *ti = (double *)malloc((size_t)n * sizeof(double));
    if (!tr || !ti) {
        free(tr);
        free(ti);
        return -2;
    }
    _fft_235_stockham(n, in_r, in_i, out_r, out_i, tr, ti, sign);
    free(tr);
    free(ti);
    return 0;
}

void fft_235_row_3d_c(int32_t n, const double *in_r, const double *in_i,
                      double *out_r, double *out_i, double *tmp_r,
                      double *tmp_i, int32_t sign) {
    _fft_235_stockham(n, in_r, in_i, out_r, out_i, tmp_r, tmp_i, sign);
}

"""

_OCTREE_LISTS_C_SOURCE_3D: str = r"""
/* -------------------------------------------------------------------------
 * B. Adaptive 3D Octree Builder & Exact Carrier-Greengard-Rokhlin Lists 1-4
 * ------------------------------------------------------------------------- */

typedef struct {
    int32_t parent;
    int32_t level;
    int32_t ix, iy, iz;
    int32_t children[8];
    int32_t is_leaf;
    int32_t src_start, src_end;
    int32_t tgt_start, tgt_end;
    double cx, cy, cz, size;
} Box3D;

typedef struct {
    Box3D *boxes;
    int32_t n_boxes;
    int32_t max_level;
} Tree3D;

int32_t build_octree_3d_c(int32_t n_src, const double *sx, const double *sy,
                      const double *sz, int32_t n_tgt, const double *tx,
                      const double *ty, const double *tz, int32_t same_src_tgt,
                      double root_cx, double root_cy, double root_cz,
                      double root_size, int32_t ncrit, int32_t max_level,
                      int32_t *src_perm, int32_t *tgt_perm, int32_t *out_n_boxes,
                      int32_t *out_n_leaves, int32_t *out_max_level,
                      int64_t *out_tree_handle) {
    if (max_level < 0)
        max_level = 0;
    if (max_level > 20)
        max_level = 20;
    if (ncrit < 1)
        ncrit = 1;

    for (int32_t i = 0; i < n_src; ++i)
        src_perm[i] = i;
    if (!same_src_tgt) {
        for (int32_t i = 0; i < n_tgt; ++i)
            tgt_perm[i] = i;
    }

    int32_t cap = 1024;
    Box3D *boxes = (Box3D *)malloc((size_t)cap * sizeof(Box3D));
    int32_t *s_tmp =
        (int32_t *)malloc((size_t)(n_src > 0 ? n_src : 1) * sizeof(int32_t));
    int32_t *t_tmp =
        same_src_tgt
            ? NULL
            : (int32_t *)malloc((size_t)(n_tgt > 0 ? n_tgt : 1) * sizeof(int32_t));
    if (!boxes || !s_tmp || (!same_src_tgt && !t_tmp)) {
        free(boxes);
        free(s_tmp);
        free(t_tmp);
        return -1;
    }

    /* Root box 0 */
    boxes[0].parent = -1;
    boxes[0].level = 0;
    boxes[0].ix = 0;
    boxes[0].iy = 0;
    boxes[0].iz = 0;
    for (int c = 0; c < 8; ++c)
        boxes[0].children[c] = -1;
    boxes[0].is_leaf = 1;
    boxes[0].src_start = 0;
    boxes[0].src_end = n_src;
    boxes[0].tgt_start = 0;
    boxes[0].tgt_end = same_src_tgt ? n_src : n_tgt;
    boxes[0].cx = root_cx;
    boxes[0].cy = root_cy;
    boxes[0].cz = root_cz;
    boxes[0].size = root_size;

    int32_t n_boxes = 1;
    int32_t lvl_start = 0;
    int32_t lvl_end = 1;
    int32_t deepest = 0;

    for (int32_t lvl = 0; lvl < max_level && lvl_start < lvl_end; ++lvl) {
        int32_t next_start = n_boxes;
        for (int32_t b = lvl_start; b < lvl_end; ++b) {
            int32_t ns = boxes[b].src_end - boxes[b].src_start;
            int32_t nt = boxes[b].tgt_end - boxes[b].tgt_start;
            int32_t nmax = (ns > nt) ? ns : nt;
            if (nmax <= ncrit) {
                boxes[b].is_leaf = 1;
                continue;
            }
            boxes[b].is_leaf = 0;
            const double cx = boxes[b].cx;
            const double cy = boxes[b].cy;
            const double cz = boxes[b].cz;
            const double h_child = 0.5 * boxes[b].size;
            const double h_q = 0.25 * boxes[b].size;

            int32_t scnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t tcnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const int32_t ss = boxes[b].src_start;
            const int32_t se = boxes[b].src_end;
            for (int32_t i = ss; i < se; ++i) {
                int32_t p = src_perm[i];
                int oct = (sx[p] >= cx ? 1 : 0) | (sy[p] >= cy ? 2 : 0) |
                          (sz[p] >= cz ? 4 : 0);
                scnt[oct]++;
            }
            int32_t soff[8], sptr[8];
            soff[0] = ss;
            for (int c = 1; c < 8; ++c)
                soff[c] = soff[c - 1] + scnt[c - 1];
            for (int c = 0; c < 8; ++c)
                sptr[c] = soff[c];
            for (int32_t i = ss; i < se; ++i) {
                int32_t p = src_perm[i];
                int oct = (sx[p] >= cx ? 1 : 0) | (sy[p] >= cy ? 2 : 0) |
                          (sz[p] >= cz ? 4 : 0);
                s_tmp[sptr[oct]++ - ss] = p;
            }
            memcpy(src_perm + ss, s_tmp, (size_t)ns * sizeof(int32_t));

            int32_t toff[8], tptr[8];
            if (same_src_tgt) {
                for (int c = 0; c < 8; ++c) {
                    tcnt[c] = scnt[c];
                    toff[c] = soff[c];
                }
            } else {
                const int32_t ts = boxes[b].tgt_start;
                const int32_t te = boxes[b].tgt_end;
                for (int32_t i = ts; i < te; ++i) {
                    int32_t p = tgt_perm[i];
                    int oct = (tx[p] >= cx ? 1 : 0) | (ty[p] >= cy ? 2 : 0) |
                              (tz[p] >= cz ? 4 : 0);
                    tcnt[oct]++;
                }
                toff[0] = ts;
                for (int c = 1; c < 8; ++c)
                    toff[c] = toff[c - 1] + tcnt[c - 1];
                for (int c = 0; c < 8; ++c)
                    tptr[c] = toff[c];
                for (int32_t i = ts; i < te; ++i) {
                    int32_t p = tgt_perm[i];
                    int oct = (tx[p] >= cx ? 1 : 0) | (ty[p] >= cy ? 2 : 0) |
                              (tz[p] >= cz ? 4 : 0);
                    t_tmp[tptr[oct]++ - ts] = p;
                }
                memcpy(tgt_perm + ts, t_tmp, (size_t)nt * sizeof(int32_t));
            }

            if (n_boxes + 8 > cap) {
                int32_t new_cap = cap * 2;
                Box3D *nb =
                    (Box3D *)realloc(boxes, (size_t)new_cap * sizeof(Box3D));
                if (!nb) {
                    free(boxes);
                    free(s_tmp);
                    free(t_tmp);
                    return -1;
                }
                boxes = nb;
                cap = new_cap;
            }

            const int32_t pix = boxes[b].ix;
            const int32_t piy = boxes[b].iy;
            const int32_t piz = boxes[b].iz;
            for (int c = 0; c < 8; ++c) {
                if (scnt[c] == 0 && tcnt[c] == 0) {
                    boxes[b].children[c] = -1;
                    continue;
                }
                int32_t cid = n_boxes++;
                boxes[b].children[c] = cid;
                int ox = c & 1;
                int oy = (c >> 1) & 1;
                int oz = (c >> 2) & 1;
                boxes[cid].parent = b;
                boxes[cid].level = lvl + 1;
                boxes[cid].ix = (pix << 1) | ox;
                boxes[cid].iy = (piy << 1) | oy;
                boxes[cid].iz = (piz << 1) | oz;
                for (int k = 0; k < 8; ++k)
                    boxes[cid].children[k] = -1;
                boxes[cid].is_leaf = 1;
                boxes[cid].src_start = soff[c];
                boxes[cid].src_end = soff[c] + scnt[c];
                boxes[cid].tgt_start = toff[c];
                boxes[cid].tgt_end = toff[c] + tcnt[c];
                boxes[cid].cx = cx + (ox ? h_q : -h_q);
                boxes[cid].cy = cy + (oy ? h_q : -h_q);
                boxes[cid].cz = cz + (oz ? h_q : -h_q);
                boxes[cid].size = h_child;
            }
        }
        if (n_boxes > next_start)
            deepest = lvl + 1;
        lvl_start = next_start;
        lvl_end = n_boxes;
    }

    free(s_tmp);
    free(t_tmp);

    if (same_src_tgt) {
        memcpy(tgt_perm, src_perm, (size_t)n_src * sizeof(int32_t));
    }

    int32_t n_leaves = 0;
    for (int32_t b = 0; b < n_boxes; ++b) {
        if (boxes[b].is_leaf)
            n_leaves++;
    }

    Tree3D *tree = (Tree3D *)malloc(sizeof(Tree3D));
    if (!tree) {
        free(boxes);
        return -1;
    }
    tree->boxes = boxes;
    tree->n_boxes = n_boxes;
    tree->max_level = deepest;

    *out_n_boxes = n_boxes;
    *out_n_leaves = n_leaves;
    *out_max_level = deepest;
    *out_tree_handle = (int64_t)(uintptr_t)tree;
    return 0;
}

void export_octree_3d_c(int64_t tree_handle, int32_t *parent, int32_t *level,
                        int32_t *ix, int32_t *iy, int32_t *iz, int32_t *children,
                        int32_t *is_leaf, int32_t *src_start, int32_t *src_end,
                        int32_t *tgt_start, int32_t *tgt_end, double *cx,
                        double *cy, double *cz, double *size) {
    Tree3D *tree = (Tree3D *)(uintptr_t)tree_handle;
    const int32_t n = tree->n_boxes;
    for (int32_t b = 0; b < n; ++b) {
        const Box3D *bx = &tree->boxes[b];
        parent[b] = bx->parent;
        level[b] = bx->level;
        ix[b] = bx->ix;
        iy[b] = bx->iy;
        iz[b] = bx->iz;
        for (int c = 0; c < 8; ++c)
            children[b * 8 + c] = bx->children[c];
        is_leaf[b] = bx->is_leaf;
        src_start[b] = bx->src_start;
        src_end[b] = bx->src_end;
        tgt_start[b] = bx->tgt_start;
        tgt_end[b] = bx->tgt_end;
        cx[b] = bx->cx;
        cy[b] = bx->cy;
        cz[b] = bx->cz;
        size[b] = bx->size;
    }
}

void free_octree_3d_c(int64_t tree_handle) {
    if (!tree_handle)
        return;
    Tree3D *tree = (Tree3D *)(uintptr_t)tree_handle;
    free(tree->boxes);
    free(tree);
}

/* Open-addressing hash table for (level, ix, iy, iz) -> box_id */
typedef struct {
    uint64_t key;
    int32_t val;
} HashSlot3D;

static inline uint64_t _pack_key_3d(int32_t lvl, int32_t ix, int32_t iy,
                                    int32_t iz) {
    /* 5 bits level (0..20) + 19 bits each for ix, iy, iz (0..524287) = 62 bits */
    return (((uint64_t)(lvl & 31)) << 57) | (((uint64_t)(ix & 0x7FFFF)) << 38) |
           (((uint64_t)(iy & 0x7FFFF)) << 19) | ((uint64_t)(iz & 0x7FFFF));
}

static inline uint64_t _hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

typedef struct {
    int32_t *l1_tgt, *l1_src;
    int32_t n1, cap1;
    int32_t *l2_tgt, *l2_src;
    int32_t n2, cap2;
    int32_t *l3_tgt, *l3_src;
    int32_t n3, cap3;
    int32_t *l4_tgt, *l4_src;
    int32_t n4, cap4;
} Lists3D;

static int _push_pair(int32_t **ta, int32_t **sa, int32_t *n, int32_t *cap,
                      int32_t t, int32_t s) {
    if (*n >= *cap) {
        int32_t nc = (*cap > 0) ? (*cap * 2) : 1024;
        int32_t *nt = (int32_t *)realloc(*ta, (size_t)nc * sizeof(int32_t));
        int32_t *ns = (int32_t *)realloc(*sa, (size_t)nc * sizeof(int32_t));
        if (!nt || !ns) {
            if (nt)
                *ta = nt;
            if (ns)
                *sa = ns;
            return -1;
        }
        *ta = nt;
        *sa = ns;
        *cap = nc;
    }
    (*ta)[*n] = t;
    (*sa)[*n] = s;
    (*n)++;
    return 0;
}

static inline int _boxes_touch_3d(const Box3D *a, const Box3D *b) {
    const double tol = 0.5 * (a->size + b->size) + 1e-12 * (a->size + b->size);
    return (fabs(a->cx - b->cx) <= tol) && (fabs(a->cy - b->cy) <= tol) &&
           (fabs(a->cz - b->cz) <= tol);
}

static int _descend_l1_l3_3d(const Box3D *boxes, int32_t t_leaf, int32_t s_box,
                             Lists3D *L) {
    const Box3D *bt = &boxes[t_leaf];
    const Box3D *bs = &boxes[s_box];
    if (bs->src_end <= bs->src_start)
        return 0;
    if (!_boxes_touch_3d(bt, bs)) {
        return _push_pair(&L->l3_tgt, &L->l3_src, &L->n3, &L->cap3, t_leaf, s_box);
    }
    if (bs->is_leaf) {
        return _push_pair(&L->l1_tgt, &L->l1_src, &L->n1, &L->cap1, t_leaf, s_box);
    }
    for (int c = 0; c < 8; ++c) {
        int32_t ch = bs->children[c];
        if (ch >= 0) {
            if (_descend_l1_l3_3d(boxes, t_leaf, ch, L) != 0)
                return -1;
        }
    }
    return 0;
}

static int _descend_l4_3d(const Box3D *boxes, int32_t t_box, int32_t s_leaf,
                          Lists3D *L) {
    const Box3D *bt = &boxes[t_box];
    const Box3D *bs = &boxes[s_leaf];
    if (bt->tgt_end <= bt->tgt_start)
        return 0;
    if (!_boxes_touch_3d(bt, bs)) {
        return _push_pair(&L->l4_tgt, &L->l4_src, &L->n4, &L->cap4, t_box, s_leaf);
    }
    if (bt->is_leaf) {
        return _push_pair(&L->l1_tgt, &L->l1_src, &L->n1, &L->cap1, t_box, s_leaf);
    }
    for (int c = 0; c < 8; ++c) {
        int32_t ch = bt->children[c];
        if (ch >= 0) {
            if (_descend_l4_3d(boxes, ch, s_leaf, L) != 0)
                return -1;
        }
    }
    return 0;
}

int32_t build_lists_3d_c(int64_t tree_handle, int64_t *out_lists_handle) {
    Tree3D *tree = (Tree3D *)(uintptr_t)tree_handle;
    const Box3D *boxes = tree->boxes;
    const int32_t n = tree->n_boxes;

    /* Build hash map */
    size_t hcap = 16;
    while (hcap < (size_t)n * 3)
        hcap <<= 1;
    HashSlot3D *htab = (HashSlot3D *)malloc(hcap * sizeof(HashSlot3D));
    if (!htab)
        return -1;
    for (size_t i = 0; i < hcap; ++i)
        htab[i].val = -1;
    const size_t hmask = hcap - 1;
    for (int32_t b = 0; b < n; ++b) {
        uint64_t k =
            _pack_key_3d(boxes[b].level, boxes[b].ix, boxes[b].iy, boxes[b].iz);
        size_t slot = (size_t)_hash_u64(k) & hmask;
        while (htab[slot].val >= 0)
            slot = (slot + 1) & hmask;
        htab[slot].key = k;
        htab[slot].val = b;
    }

    Lists3D *L = (Lists3D *)calloc(1, sizeof(Lists3D));
    if (!L) {
        free(htab);
        return -1;
    }

/* Helper lambda-style lookup */
#define LOOKUP_BOX(lvl_, ix_, iy_, iz_, out_id_)                                   \
    do {                                                                           \
        int32_t _lim = (1 << (lvl_));                                              \
        if ((ix_) < 0 || (iy_) < 0 || (iz_) < 0 || (ix_) >= _lim ||                \
            (iy_) >= _lim || (iz_) >= _lim) {                                      \
            (out_id_) = -1;                                                        \
        } else {                                                                   \
            uint64_t _kk = _pack_key_3d((lvl_), (ix_), (iy_), (iz_));              \
            size_t _sl = (size_t)_hash_u64(_kk) & hmask;                           \
            int32_t _res = -1;                                                     \
            while (htab[_sl].val >= 0) {                                           \
                if (htab[_sl].key == _kk) {                                        \
                    _res = htab[_sl].val;                                          \
                    break;                                                         \
                }                                                                  \
                _sl = (_sl + 1) & hmask;                                           \
            }                                                                      \
            (out_id_) = _res;                                                      \
        }                                                                          \
    } while (0)

    for (int32_t b = 0; b < n; ++b) {
        const Box3D *bx = &boxes[b];
        const int32_t has_tgt = (bx->tgt_end > bx->tgt_start);
        const int32_t has_src = (bx->src_end > bx->src_start);
        const int32_t lvl = bx->level;

        /* List 2: non-colleague children of parent's colleagues */
        if (has_tgt && lvl >= 2) {
            const Box3D *par = &boxes[bx->parent];
            const int32_t plvl = par->level;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int32_t pcol = -1;
                        LOOKUP_BOX(plvl, par->ix + dx, par->iy + dy, par->iz + dz,
                                   pcol);
                        if (pcol < 0 || boxes[pcol].is_leaf)
                            continue;
                        for (int c = 0; c < 8; ++c) {
                            int32_t s = boxes[pcol].children[c];
                            if (s < 0 || boxes[s].src_end <= boxes[s].src_start)
                                continue;
                            int32_t ddx = abs(boxes[s].ix - bx->ix);
                            int32_t ddy = abs(boxes[s].iy - bx->iy);
                            int32_t ddz = abs(boxes[s].iz - bx->iz);
                            if (ddx > 1 || ddy > 1 || ddz > 1) {
                                if (_push_pair(&L->l2_tgt, &L->l2_src, &L->n2,
                                               &L->cap2, b, s) != 0)
                                    goto fail;
                            }
                        }
                    }
                }
            }
        }

        /* For target leaves: colleagues -> List 1 (if leaf) or descend for List 1 &
         * List 3 */
        if (bx->is_leaf && has_tgt) {
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int32_t col = -1;
                        LOOKUP_BOX(lvl, bx->ix + dx, bx->iy + dy, bx->iz + dz, col);
                        if (col < 0 || boxes[col].src_end <= boxes[col].src_start)
                            continue;
                        if (boxes[col].is_leaf) {
                            if (_push_pair(&L->l1_tgt, &L->l1_src, &L->n1, &L->cap1,
                                           b, col) != 0)
                                goto fail;
                        } else {
                            for (int c = 0; c < 8; ++c) {
                                int32_t ch = boxes[col].children[c];
                                if (ch >= 0) {
                                    if (_descend_l1_l3_3d(boxes, b, ch, L) != 0)
                                        goto fail;
                                }
                            }
                        }
                    }
                }
            }
        }

        /* For source leaves: non-leaf colleagues -> descend for List 4 (and List 1
         * for touching descendant leaves) */
        if (bx->is_leaf && has_src) {
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0)
                            continue;
                        int32_t col = -1;
                        LOOKUP_BOX(lvl, bx->ix + dx, bx->iy + dy, bx->iz + dz, col);
                        if (col < 0 || boxes[col].is_leaf ||
                            boxes[col].tgt_end <= boxes[col].tgt_start)
                            continue;
                        for (int c = 0; c < 8; ++c) {
                            int32_t ch = boxes[col].children[c];
                            if (ch >= 0) {
                                if (_descend_l4_3d(boxes, ch, b, L) != 0)
                                    goto fail;
                            }
                        }
                    }
                }
            }
        }
    }

#undef LOOKUP_BOX
    free(htab);
    *out_lists_handle = (int64_t)(uintptr_t)L;
    return 0;

fail:
    free(htab);
    free(L->l1_tgt);
    free(L->l1_src);
    free(L->l2_tgt);
    free(L->l2_src);
    free(L->l3_tgt);
    free(L->l3_src);
    free(L->l4_tgt);
    free(L->l4_src);
    free(L);
    return -1;
}

void get_list_counts_3d_c(int64_t lists_handle, int32_t *n1, int32_t *n2,
                          int32_t *n3,
                          int32_t *n4) {
    Lists3D *L = (Lists3D *)(uintptr_t)lists_handle;
    *n1 = L->n1;
    *n2 = L->n2;
    *n3 = L->n3;
    *n4 = L->n4;
}

void export_lists_3d_c(int64_t lists_handle, int32_t *l1_tgt, int32_t *l1_src,
                       int32_t *l2_tgt, int32_t *l2_src, int32_t *l3_tgt,
                       int32_t *l3_src, int32_t *l4_tgt, int32_t *l4_src) {
    Lists3D *L = (Lists3D *)(uintptr_t)lists_handle;
    if (L->n1 > 0) {
        memcpy(l1_tgt, L->l1_tgt, (size_t)L->n1 * sizeof(int32_t));
        memcpy(l1_src, L->l1_src, (size_t)L->n1 * sizeof(int32_t));
    }
    if (L->n2 > 0) {
        memcpy(l2_tgt, L->l2_tgt, (size_t)L->n2 * sizeof(int32_t));
        memcpy(l2_src, L->l2_src, (size_t)L->n2 * sizeof(int32_t));
    }
    if (L->n3 > 0) {
        memcpy(l3_tgt, L->l3_tgt, (size_t)L->n3 * sizeof(int32_t));
        memcpy(l3_src, L->l3_src, (size_t)L->n3 * sizeof(int32_t));
    }
    if (L->n4 > 0) {
        memcpy(l4_tgt, L->l4_tgt, (size_t)L->n4 * sizeof(int32_t));
        memcpy(l4_src, L->l4_src, (size_t)L->n4 * sizeof(int32_t));
    }
}

void free_lists_3d_c(int64_t lists_handle) {
    if (!lists_handle)
        return;
    Lists3D *L = (Lists3D *)(uintptr_t)lists_handle;
    free(L->l1_tgt);
    free(L->l1_src);
    free(L->l2_tgt);
    free(L->l2_src);
    free(L->l3_tgt);
    free(L->l3_src);
    free(L->l4_tgt);
    free(L->l4_src);
    free(L);
}
"""

_WIDEBAND_3D_EXT_C_SOURCE: str = (
    _C_HEADER_3D + _FFT_C_SOURCE_3D + _OCTREE_LISTS_C_SOURCE_3D
)


def _wideband_3d_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return exact AOT C ABI specifications for irreducible 3D C helpers."""
    return (
        {
            "name": "test_fft_235_3d_c",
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
        {
            "name": "fft_235_row_3d_c",
            "arg_names": (
                "n",
                "in_r",
                "in_i",
                "out_r",
                "out_i",
                "tmp_r",
                "tmp_i",
                "sign",
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "double *",
                "double *",
                "double *",
                "double *",
                "int32",
            ),
        },
        {
            "name": "build_octree_3d_c",
            "arg_names": (
                "n_src",
                "sx",
                "sy",
                "sz",
                "n_tgt",
                "tx",
                "ty",
                "tz",
                "same_src_tgt",
                "root_cx",
                "root_cy",
                "root_cz",
                "root_size",
                "ncrit",
                "max_level",
                "src_perm",
                "tgt_perm",
                "out_n_boxes",
                "out_n_leaves",
                "out_max_level",
                "out_tree_handle",
            ),
            "arg_dtypes": (
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "const double *",
                "const double *",
                "const double *",
                "int32",
                "double",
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
                "int64 *",
            ),
            "restype": "int32",
        },
        {
            "name": "export_octree_3d_c",
            "arg_names": (
                "tree_handle",
                "parent",
                "level",
                "ix",
                "iy",
                "iz",
                "children",
                "is_leaf",
                "src_start",
                "src_end",
                "tgt_start",
                "tgt_end",
                "cx",
                "cy",
                "cz",
                "size",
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
                "int32 *",
                "int32 *",
                "int32 *",
                "double *",
                "double *",
                "double *",
                "double *",
            ),
        },
        {
            "name": "free_octree_3d_c",
            "arg_names": ("tree_handle",),
            "arg_dtypes": ("int64",),
        },
        {
            "name": "build_lists_3d_c",
            "arg_names": ("tree_handle", "out_lists_handle"),
            "arg_dtypes": ("int64", "int64 *"),
            "restype": "int32",
        },
        {
            "name": "get_list_counts_3d_c",
            "arg_names": ("lists_handle", "n1", "n2", "n3", "n4"),
            "arg_dtypes": ("int64", "int32 *", "int32 *", "int32 *", "int32 *"),
        },
        {
            "name": "export_lists_3d_c",
            "arg_names": (
                "lists_handle",
                "l1_tgt",
                "l1_src",
                "l2_tgt",
                "l2_src",
                "l3_tgt",
                "l3_src",
                "l4_tgt",
                "l4_src",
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
            "name": "free_lists_3d_c",
            "arg_names": ("lists_handle",),
            "arg_dtypes": ("int64",),
        },
    )


#: Explicit audit rationale for every irreducible external C99 symbol retained in
#: :class:`~loopty.aot.AOTExternalCModule`.
EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {
    "test_fft_235_3d_c": (
        "Test entrypoint for mixed-radix 2/3/4/5 Stockham azimuthal FFT."
    ),
    "fft_235_row_3d_c": (
        "Zero-malloc thread-safe single-row Stockham mixed-radix 2/3/4/5 FFT "
        "invoked via @loopty.foreign from high-frequency M2M/L2L/bridge kernels."
    ),
    "build_octree_3d_c": (
        "Dynamic heap-allocated adaptive octree builder returning opaque C handle."
    ),
    "export_octree_3d_c": (
        "Exports dynamic C struct arrays from opaque octree handle."
    ),
    "free_octree_3d_c": "Frees opaque heap-allocated C octree handle.",
    "build_lists_3d_c": (
        "Dynamic 64-bit hash-table 4-list builder returning opaque C handle."
    ),
    "get_list_counts_3d_c": "Reads dynamic 4-list counts from opaque C handle.",
    "export_lists_3d_c": "Exports dynamic 4-list CSR buffers from opaque C handle.",
    "free_lists_3d_c": "Frees opaque heap-allocated 4-list handle.",
}


@lru_cache(maxsize=1)
def get_fft_external_c_module() -> AOTExternalCModule:
    """Return the minimal Stockham FFT :class:`~loopty.aot.AOTExternalCModule`."""
    return AOTExternalCModule(
        name="wh3d_fft_235",
        c_source=_C_HEADER_3D + _FFT_C_SOURCE_3D,
        functions=(
            AOTExternalCFunc(
                name="fft_235_row_3d_c",
                arg_names=(
                    "n",
                    "in_r",
                    "in_i",
                    "out_r",
                    "out_i",
                    "tmp_r",
                    "tmp_i",
                    "sign",
                ),
                arg_dtypes=(
                    "int32",
                    "const float64*",
                    "const float64*",
                    "float64*",
                    "float64*",
                    "float64*",
                    "float64*",
                    "int32",
                ),
            ),
        ),
        extra_cflags=_EXT_EXTRA_CFLAGS_3D,
        link_libs=("m",),
    )
