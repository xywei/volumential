# SPDX-License-Identifier: MIT
"""First-class compiled C99/OpenMP near-field + native-C far-field 3D FMM.

Provides two end-to-end pure-host (zero PyOpenCL, zero ``boxtree``) 3D FMM
modes for 3D Laplace (:math:`1/(4\\pi r)` or :math:`1/r`) and 3D Yukawa
(:math:`e^{-\\kappa r}/(4\\pi r)` or :math:`e^{-\\kappa r}/r`):

1. :class:`FastNativePointFMM` — Compiled C99 + OpenMP/SIMD List-1 P2P
   near-field (SoA memory layout, 2-phase parity-colored Newton's third-law
   colleague symmetry with zero atomics, AVX2/FMA reciprocal-square-root and
   vectorized exponential fast paths) directly paired with
   :mod:`volumential.fmm.exp_m2l`'s native-C 6-cone exponential
   far-field engine and compiled C99/OpenMP :math:`O(p^2)`
   scattered ``P2M``/``L2P`` kernels.
2. :class:`FastNativeVolumeFMM` — Smooth 3D volume potential FMM on uniform
   :math:`(2^L)^3` Gauss--Legendre box grids pairing
   :mod:`volumential.fmm.list1_factored_table`'s :math:`O(q^4)` factored
   List-1 tables (applied via L3-resident C99/OpenMP :math:`B_3`
   gather/scatter, fused octant butterfly decode, and BLAS DGEMM with zero
   Python per-box loops) directly with :mod:`volumential.fmm.exp_m2l`
   far-field M2M/M2L/L2L and batched BLAS DGEMM volume ``P2M``/``L2P``.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import math
import os
import platform
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    SolverCalls,
    native_c_cache_dir,
    probe_c_compiler,
)
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    resolve_precision,
)
from volumential.fmm._exp_m2l_native_c import (
    run_exp_l2l_native_c,
    run_exp_level_m2l_native_c,
    run_exp_m2m_native_c,
    run_exp_rsr_l2l_native_c,
    run_exp_rsr_m2m_native_c,
)
from volumential.fmm.exp_m2l import (
    ExpM2LQuadratureRule,
    _pack_wigner_block_diag,
    _sh_mode_parities,
    _walsh_hadamard_8,
    build_exp_m2l_quadrature,
    build_exp_rsr_m2m_operators,
    build_m2e_e2l_operators,
    build_octant_m2m_matrix,
    build_wigner_axis_rotations,
    canonical_list2_cone_tables,
    eval_regular_solid_harmonics,
    resolve_exp_m2m_mode,
    select_exp_m2l_order,
)
from volumential.fmm.list1_factored_table import FactoringMode, List1FactoredTable
from volumential.fmm.list1_fold import (
    List1Fold,
    folds_uniform_grid,
    validate_list1_fold,
)
from volumential.fmm.list1_sog_table import List1SOGTable
from volumential.fmm.near_field_manager import (
    NearFieldManager,
    NearFieldReport,
    clear_near_field_cache,
)
from volumential.fmm.near_field_selection import (
    NEAR_FIELD_REGISTRY,
    DensityKind,
    NearFieldChoice,
    NearFieldMethod,
    NearFieldOption,
    NearFieldUnsupportedError,
    select_near_field_method,
    validate_density_kind,
    validate_near_field,
)
from volumential.fmm.pde_recurrence.recurrences import laplace_3d_recurrence_tables


#: Supported 3D kernel families for fast native FMM.
FastKernelKind = Literal["laplace", "yukawa"]

#: Supported kernel normalizations (``1/(4*pi*r)`` or raw ``1/r``).
KernelNormalization = Literal["green", "raw"]

#: Explicit layout selector for 3D point coordinate arrays.
PointsLayout = Literal["auto", "3xN", "Nx3"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_FOUR_PI: float = 4.0 * math.pi


# ---------------------------------------------------------------------------
# 1. Compiled C99 + OpenMP / AVX2 Near-Field & Utility Kernels
# ---------------------------------------------------------------------------

_C_SOURCE: str = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

/* Full 53-bit IEEE-754 FP64 1/sqrt(r2) using rsqrtps + 3 FMA Newton steps.
 * Returns 0.0 when r2 <= 0.0; falls back cleanly to exact vsqrtpd/vdivpd
 * outside [1e-30, 1e+30] to prevent float32 subnormal/overflow artifacts. */
static inline __m256d fast_inv_sqrt_pd(__m256d r2) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d lo = _mm256_set1_pd(1.0e-30);
    const __m256d hi = _mm256_set1_pd(1.0e+30);
    const __m256d in_range = _mm256_and_pd(
        _mm256_cmp_pd(r2, lo, _CMP_GE_OQ),
        _mm256_cmp_pd(r2, hi, _CMP_LE_OQ)
    );
    if (_mm256_movemask_pd(in_range) == 0xF) {
        __m128 r2_f = _mm256_cvtpd_ps(r2);
        __m128 y_f = _mm_rsqrt_ps(r2_f);
        __m256d y = _mm256_cvtps_pd(y_f);
        const __m256d half = _mm256_set1_pd(0.5);
        const __m256d three_half = _mm256_set1_pd(1.5);
        __m256d h_r2 = _mm256_mul_pd(half, r2);
        __m256d t;
        t = _mm256_fnmadd_pd(h_r2, _mm256_mul_pd(y, y), three_half);
        y = _mm256_mul_pd(y, t);
        t = _mm256_fnmadd_pd(h_r2, _mm256_mul_pd(y, y), three_half);
        y = _mm256_mul_pd(y, t);
        t = _mm256_fnmadd_pd(h_r2, _mm256_mul_pd(y, y), three_half);
        y = _mm256_mul_pd(y, t);
        return y;
    }
    const __m256d mask_pos = _mm256_cmp_pd(r2, zero, _CMP_GT_OQ);
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d safe_r2 = _mm256_blendv_pd(one, r2, mask_pos);
    __m256d inv_r = _mm256_div_pd(one, _mm256_sqrt_pd(safe_r2));
    return _mm256_and_pd(inv_r, mask_pos);
}

/* Full 53-bit FP64 exp(x) for x <= 0 using Cody-Waite range reduction
 * and degree-13 Taylor polynomial on |f| <= ln(2)/2 (< 0.5 ULP).
 * Preserves IEEE-754 subnormal values for x < -708 via scalar exp() fallback,
 * and maps NaN lanes (e.g. inf * 0 when r^2 overflows) cleanly to 0.0. */
static inline __m256d fast_exp_nonpos_pd(__m256d x) {
    const __m256d min_x = _mm256_set1_pd(-708.0);
    const __m256d in_normal = _mm256_cmp_pd(x, min_x, _CMP_GE_OQ);
    if (_mm256_movemask_pd(in_normal) != 0xF) {
        double lanes[4];
        _mm256_storeu_pd(lanes, x);
        lanes[0] = (lanes[0] <= 0.0) ? exp(lanes[0]) : 0.0;
        lanes[1] = (lanes[1] <= 0.0) ? exp(lanes[1]) : 0.0;
        lanes[2] = (lanes[2] <= 0.0) ? exp(lanes[2]) : 0.0;
        lanes[3] = (lanes[3] <= 0.0) ? exp(lanes[3]) : 0.0;
        return _mm256_loadu_pd(lanes);
    }

    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(6.93147180369123816490e-01);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);

    __m256d kd = _mm256_round_pd(
        _mm256_mul_pd(x, inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC
    );
    __m256d f = _mm256_fnmadd_pd(kd, ln2_hi, x);
    f = _mm256_fnmadd_pd(kd, ln2_lo, f);

    /* Horner evaluation of degree-13 Taylor polynomial for exp(f) */
    __m256d p = _mm256_set1_pd(1.0 / 6227020800.0);
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 479001600.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 39916800.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, f, _mm256_set1_pd(1.0));

    /* Construct 2^k in FP64 */
    __m128i ki32 = _mm256_cvtpd_epi32(kd);
    __m256i ki64 = _mm256_cvtepi32_epi64(ki32);
    __m256i exp_bits = _mm256_slli_epi64(
        _mm256_add_epi64(ki64, _mm256_set1_epi64x(1023)),
        52
    );
    __m256d pow2k = _mm256_castsi256_pd(exp_bits);
    return _mm256_mul_pd(p, pow2k);
}

static inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}
#endif

/* O(N) uniform-grid counting sort into SoA box-ordered arrays.
 * Returns 0 on success, -1 on host memory allocation failure. */
int32_t fast_octree_bin_and_reorder(
    int64_t n,
    const double *restrict x_in,
    const double *restrict y_in,
    const double *restrict z_in,
    double ox,
    double oy,
    double oz,
    double inv_h,
    int32_t nb,
    int32_t *restrict cell_of_pt,
    int32_t *restrict cell_starts,
    int32_t *restrict perm,
    int32_t *restrict inv_perm,
    double *restrict x_soa,
    double *restrict y_soa,
    double *restrict z_soa
) {
    const int64_t n_cells = (int64_t)nb * (int64_t)nb * (int64_t)nb;
    const int32_t nb_m1 = nb - 1;

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        int32_t ix = (int32_t)floor((x_in[i] - ox) * inv_h);
        int32_t iy = (int32_t)floor((y_in[i] - oy) * inv_h);
        int32_t iz = (int32_t)floor((z_in[i] - oz) * inv_h);
        if (ix < 0) ix = 0; else if (ix > nb_m1) ix = nb_m1;
        if (iy < 0) iy = 0; else if (iy > nb_m1) iy = nb_m1;
        if (iz < 0) iz = 0; else if (iz > nb_m1) iz = nb_m1;
        cell_of_pt[i] = (ix * nb + iy) * nb + iz;
    }

    int32_t *counts = (int32_t *)calloc((size_t)n_cells, sizeof(int32_t));
    if (!counts) return -1;

    for (int64_t i = 0; i < n; ++i) {
        counts[cell_of_pt[i]]++;
    }

    int32_t acc = 0;
    cell_starts[0] = 0;
    for (int64_t c = 0; c < n_cells; ++c) {
        acc += counts[c];
        cell_starts[c + 1] = acc;
        counts[c] = cell_starts[c];
    }

    for (int64_t i = 0; i < n; ++i) {
        int32_t c = cell_of_pt[i];
        int32_t pos = counts[c]++;
        perm[pos] = (int32_t)i;
        inv_perm[i] = pos;
    }
    free(counts);

    #pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n; ++p) {
        int32_t src = perm[p];
        x_soa[p] = x_in[src];
        y_soa[p] = y_in[src];
        z_soa[p] = z_in[src];
    }
    return 0;
}

/* Pairwise interaction between two disjoint boxes A=[sa,ea) and B=[sb,eb)
 * using Newton's 3rd law (updates BOTH u[sa..ea) and u[sb..eb)). */
static inline void p2p_pair_laplace_newton(
    int32_t sa, int32_t ea,
    int32_t sb, int32_t eb,
    const double *restrict x,
    const double *restrict y,
    const double *restrict z,
    const double *restrict q,
    double *restrict u
) {
#if defined(__AVX2__) && defined(__FMA__)
    int32_t i = sa;
    for (; i + 3 < ea; i += 4) {
        const __m256d x0 = _mm256_set1_pd(x[i]),   y0 = _mm256_set1_pd(y[i]);
        const __m256d z0 = _mm256_set1_pd(z[i]),   q0 = _mm256_set1_pd(q[i]);
        const __m256d x1 = _mm256_set1_pd(x[i+1]), y1 = _mm256_set1_pd(y[i+1]);
        const __m256d z1 = _mm256_set1_pd(z[i+1]), q1 = _mm256_set1_pd(q[i+1]);
        const __m256d x2 = _mm256_set1_pd(x[i+2]), y2 = _mm256_set1_pd(y[i+2]);
        const __m256d z2 = _mm256_set1_pd(z[i+2]), q2 = _mm256_set1_pd(q[i+2]);
        const __m256d x3 = _mm256_set1_pd(x[i+3]), y3 = _mm256_set1_pd(y[i+3]);
        const __m256d z3 = _mm256_set1_pd(z[i+3]), q3 = _mm256_set1_pd(q[i+3]);
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd();
        __m256d a3 = _mm256_setzero_pd();
        int32_t j = sb;
        for (; j + 3 < eb; j += 4) {
            __m256d xj = _mm256_loadu_pd(x + j);
            __m256d yj = _mm256_loadu_pd(y + j);
            __m256d zj = _mm256_loadu_pd(z + j);
            __m256d qj = _mm256_loadu_pd(q + j);
            __m256d uj = _mm256_loadu_pd(u + j);

            __m256d dx = _mm256_sub_pd(x0, xj);
            __m256d dy = _mm256_sub_pd(y0, yj);
            __m256d dz = _mm256_sub_pd(z0, zj);
            __m256d r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d g0 = fast_inv_sqrt_pd(r2);
            a0 = _mm256_fmadd_pd(qj, g0, a0);
            uj = _mm256_fmadd_pd(q0, g0, uj);

            dx = _mm256_sub_pd(x1, xj);
            dy = _mm256_sub_pd(y1, yj);
            dz = _mm256_sub_pd(z1, zj);
            r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d g1 = fast_inv_sqrt_pd(r2);
            a1 = _mm256_fmadd_pd(qj, g1, a1);
            uj = _mm256_fmadd_pd(q1, g1, uj);

            dx = _mm256_sub_pd(x2, xj);
            dy = _mm256_sub_pd(y2, yj);
            dz = _mm256_sub_pd(z2, zj);
            r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d g2 = fast_inv_sqrt_pd(r2);
            a2 = _mm256_fmadd_pd(qj, g2, a2);
            uj = _mm256_fmadd_pd(q2, g2, uj);

            dx = _mm256_sub_pd(x3, xj);
            dy = _mm256_sub_pd(y3, yj);
            dz = _mm256_sub_pd(z3, zj);
            r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d g3 = fast_inv_sqrt_pd(r2);
            a3 = _mm256_fmadd_pd(qj, g3, a3);
            uj = _mm256_fmadd_pd(q3, g3, uj);

            _mm256_storeu_pd(u + j, uj);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        const double sx0 = x[i], sy0 = y[i], sz0 = z[i], sq0 = q[i];
        const double sx1 = x[i+1], sy1 = y[i+1], sz1 = z[i+1], sq1 = q[i+1];
        const double sx2 = x[i+2], sy2 = y[i+2], sz2 = z[i+2], sq2 = q[i+2];
        const double sx3 = x[i+3], sy3 = y[i+3], sz3 = z[i+3], sq3 = q[i+3];
        for (; j < eb; ++j) {
            double xj = x[j], yj = y[j], zj = z[j], qj = q[j];
            double dx, dy, dz, r2, g;
            dx = sx0 - xj; dy = sy0 - yj; dz = sz0 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
            s0 += qj * g; double uj = u[j] + sq0 * g;
            dx = sx1 - xj; dy = sy1 - yj; dz = sz1 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
            s1 += qj * g; uj += sq1 * g;
            dx = sx2 - xj; dy = sy2 - yj; dz = sz2 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
            s2 += qj * g; uj += sq2 * g;
            dx = sx3 - xj; dy = sy3 - yj; dz = sz3 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
            s3 += qj * g; uj += sq3 * g;
            u[j] = uj;
        }
        u[i]   += s0;
        u[i+1] += s1;
        u[i+2] += s2;
        u[i+3] += s3;
    }
    for (; i < ea; ++i) {
        const __m256d xi_v = _mm256_set1_pd(x[i]), yi_v = _mm256_set1_pd(y[i]);
        const __m256d zi_v = _mm256_set1_pd(z[i]), qi_v = _mm256_set1_pd(q[i]);
        __m256d acc_v = _mm256_setzero_pd();
        int32_t j = sb;
        for (; j + 3 < eb; j += 4) {
            __m256d dx = _mm256_sub_pd(xi_v, _mm256_loadu_pd(x + j));
            __m256d dy = _mm256_sub_pd(yi_v, _mm256_loadu_pd(y + j));
            __m256d dz = _mm256_sub_pd(zi_v, _mm256_loadu_pd(z + j));
            __m256d r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d g = fast_inv_sqrt_pd(r2);
            acc_v = _mm256_fmadd_pd(_mm256_loadu_pd(q + j), g, acc_v);
            __m256d uj_v = _mm256_fmadd_pd(qi_v, g, _mm256_loadu_pd(u + j));
            _mm256_storeu_pd(u + j, uj_v);
        }
        double acc = hsum256_pd(acc_v);
        const double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
        for (; j < eb; ++j) {
            double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
            double r2 = dx*dx + dy*dy + dz*dz;
            double g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
            acc += q[j] * g;
            u[j] += qi * g;
        }
        u[i] += acc;
    }
#else
    for (int32_t i = sa; i < ea; ++i) {
        const double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
        double acc = 0.0;
        #pragma omp simd reduction(+:acc)
        for (int32_t j = sb; j < eb; ++j) {
            double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
            double r2 = dx*dx + dy*dy + dz*dz;
            double g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
            acc += q[j] * g;
            u[j] += qi * g;
        }
        u[i] += acc;
    }
#endif
}

static inline void p2p_pair_yukawa_newton(
    int32_t sa, int32_t ea,
    int32_t sb, int32_t eb,
    const double *restrict x,
    const double *restrict y,
    const double *restrict z,
    const double *restrict q,
    double *restrict u,
    double neg_kappa
) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d nkap_v = _mm256_set1_pd(neg_kappa);
    int32_t i = sa;
    for (; i + 3 < ea; i += 4) {
        const __m256d x0 = _mm256_set1_pd(x[i]),   y0 = _mm256_set1_pd(y[i]);
        const __m256d z0 = _mm256_set1_pd(z[i]),   q0 = _mm256_set1_pd(q[i]);
        const __m256d x1 = _mm256_set1_pd(x[i+1]), y1 = _mm256_set1_pd(y[i+1]);
        const __m256d z1 = _mm256_set1_pd(z[i+1]), q1 = _mm256_set1_pd(q[i+1]);
        const __m256d x2 = _mm256_set1_pd(x[i+2]), y2 = _mm256_set1_pd(y[i+2]);
        const __m256d z2 = _mm256_set1_pd(z[i+2]), q2 = _mm256_set1_pd(q[i+2]);
        const __m256d x3 = _mm256_set1_pd(x[i+3]), y3 = _mm256_set1_pd(y[i+3]);
        const __m256d z3 = _mm256_set1_pd(z[i+3]), q3 = _mm256_set1_pd(q[i+3]);
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd();
        __m256d a3 = _mm256_setzero_pd();
        int32_t j = sb;
        for (; j + 3 < eb; j += 4) {
            __m256d xj = _mm256_loadu_pd(x + j);
            __m256d yj = _mm256_loadu_pd(y + j);
            __m256d zj = _mm256_loadu_pd(z + j);
            __m256d qj = _mm256_loadu_pd(q + j);
            __m256d uj = _mm256_loadu_pd(u + j);

            __m256d dx = _mm256_sub_pd(x0, xj);
            __m256d dy = _mm256_sub_pd(y0, yj);
            __m256d dz = _mm256_sub_pd(z0, zj);
            __m256d r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d inv_r = fast_inv_sqrt_pd(r2);
            __m256d kr = _mm256_mul_pd(nkap_v, _mm256_mul_pd(r2, inv_r));
            __m256d g0 = _mm256_mul_pd(inv_r, fast_exp_nonpos_pd(kr));
            a0 = _mm256_fmadd_pd(qj, g0, a0);
            uj = _mm256_fmadd_pd(q0, g0, uj);

            dx = _mm256_sub_pd(x1, xj);
            dy = _mm256_sub_pd(y1, yj);
            dz = _mm256_sub_pd(z1, zj);
            r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            inv_r = fast_inv_sqrt_pd(r2);
            kr = _mm256_mul_pd(nkap_v, _mm256_mul_pd(r2, inv_r));
            __m256d g1 = _mm256_mul_pd(inv_r, fast_exp_nonpos_pd(kr));
            a1 = _mm256_fmadd_pd(qj, g1, a1);
            uj = _mm256_fmadd_pd(q1, g1, uj);

            dx = _mm256_sub_pd(x2, xj);
            dy = _mm256_sub_pd(y2, yj);
            dz = _mm256_sub_pd(z2, zj);
            r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            inv_r = fast_inv_sqrt_pd(r2);
            kr = _mm256_mul_pd(nkap_v, _mm256_mul_pd(r2, inv_r));
            __m256d g2 = _mm256_mul_pd(inv_r, fast_exp_nonpos_pd(kr));
            a2 = _mm256_fmadd_pd(qj, g2, a2);
            uj = _mm256_fmadd_pd(q2, g2, uj);

            dx = _mm256_sub_pd(x3, xj);
            dy = _mm256_sub_pd(y3, yj);
            dz = _mm256_sub_pd(z3, zj);
            r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            inv_r = fast_inv_sqrt_pd(r2);
            kr = _mm256_mul_pd(nkap_v, _mm256_mul_pd(r2, inv_r));
            __m256d g3 = _mm256_mul_pd(inv_r, fast_exp_nonpos_pd(kr));
            a3 = _mm256_fmadd_pd(qj, g3, a3);
            uj = _mm256_fmadd_pd(q3, g3, uj);

            _mm256_storeu_pd(u + j, uj);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        const double sx0 = x[i], sy0 = y[i], sz0 = z[i], sq0 = q[i];
        const double sx1 = x[i+1], sy1 = y[i+1], sz1 = z[i+1], sq1 = q[i+1];
        const double sx2 = x[i+2], sy2 = y[i+2], sz2 = z[i+2], sq2 = q[i+2];
        const double sx3 = x[i+3], sy3 = y[i+3], sz3 = z[i+3], sq3 = q[i+3];
        for (; j < eb; ++j) {
            double xj = x[j], yj = y[j], zj = z[j], qj = q[j];
            double dx, dy, dz, r2, r, g;
            dx = sx0 - xj; dy = sy0 - yj; dz = sz0 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (r = sqrt(r2), exp(neg_kappa * r) / r) : 0.0;
            s0 += qj * g; double uj = u[j] + sq0 * g;
            dx = sx1 - xj; dy = sy1 - yj; dz = sz1 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (r = sqrt(r2), exp(neg_kappa * r) / r) : 0.0;
            s1 += qj * g; uj += sq1 * g;
            dx = sx2 - xj; dy = sy2 - yj; dz = sz2 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (r = sqrt(r2), exp(neg_kappa * r) / r) : 0.0;
            s2 += qj * g; uj += sq2 * g;
            dx = sx3 - xj; dy = sy3 - yj; dz = sz3 - zj; r2 = dx*dx + dy*dy + dz*dz;
            g = (r2 > 0.0) ? (r = sqrt(r2), exp(neg_kappa * r) / r) : 0.0;
            s3 += qj * g; uj += sq3 * g;
            u[j] = uj;
        }
        u[i]   += s0;
        u[i+1] += s1;
        u[i+2] += s2;
        u[i+3] += s3;
    }
    for (; i < ea; ++i) {
        const __m256d xi_v = _mm256_set1_pd(x[i]), yi_v = _mm256_set1_pd(y[i]);
        const __m256d zi_v = _mm256_set1_pd(z[i]), qi_v = _mm256_set1_pd(q[i]);
        __m256d acc_v = _mm256_setzero_pd();
        int32_t j = sb;
        for (; j + 3 < eb; j += 4) {
            __m256d dx = _mm256_sub_pd(xi_v, _mm256_loadu_pd(x + j));
            __m256d dy = _mm256_sub_pd(yi_v, _mm256_loadu_pd(y + j));
            __m256d dz = _mm256_sub_pd(zi_v, _mm256_loadu_pd(z + j));
            __m256d r2 = _mm256_fmadd_pd(
                dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
            );
            __m256d inv_r = fast_inv_sqrt_pd(r2);
            __m256d kr = _mm256_mul_pd(nkap_v, _mm256_mul_pd(r2, inv_r));
            __m256d g = _mm256_mul_pd(inv_r, fast_exp_nonpos_pd(kr));
            acc_v = _mm256_fmadd_pd(_mm256_loadu_pd(q + j), g, acc_v);
            __m256d uj_v = _mm256_fmadd_pd(qi_v, g, _mm256_loadu_pd(u + j));
            _mm256_storeu_pd(u + j, uj_v);
        }
        double acc = hsum256_pd(acc_v);
        const double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
        for (; j < eb; ++j) {
            double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
            double r2 = dx*dx + dy*dy + dz*dz;
            double g = (r2 > 0.0) ? (exp(neg_kappa * sqrt(r2)) / sqrt(r2)) : 0.0;
            acc += q[j] * g;
            u[j] += qi * g;
        }
        u[i] += acc;
    }
#else
    for (int32_t i = sa; i < ea; ++i) {
        const double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
        double acc = 0.0;
        #pragma omp simd reduction(+:acc)
        for (int32_t j = sb; j < eb; ++j) {
            double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
            double r2 = dx*dx + dy*dy + dz*dz;
            double r = sqrt(r2);
            double g = (r2 > 0.0) ? (exp(neg_kappa * r) / r) : 0.0;
            acc += q[j] * g;
            u[j] += qi * g;
        }
        u[i] += acc;
    }
#endif
}

/* Complete List-1 P2P (self + 26 colleagues) using 2-phase parity-colored
 * Newton's 3rd law across the 13 forward offsets (2x fewer pair ops, zero
 * atomics, zero extra buffer copies). */
void fast_p2p_list1_laplace(
    int64_t n,
    int32_t n_leaves,
    int32_t nb,
    const int32_t *restrict cell_to_leaf,
    const int32_t *restrict leaf_starts,
    const int32_t *restrict leaf_ix,
    const int32_t *restrict leaf_iy,
    const int32_t *restrict leaf_iz,
    const double *restrict x,
    const double *restrict y,
    const double *restrict z,
    const double *restrict q,
    double scale,
    double *restrict u
) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        u[i] = 0.0;
    }

    /* 1. Self-box upper-triangular interactions (thread-private u[s..e)) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_leaves; ++b) {
        const int32_t s = leaf_starts[b];
        const int32_t e = leaf_starts[b + 1];
        for (int32_t i = s; i < e; ++i) {
            const double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
            double acc = 0.0;
            int32_t j = i + 1;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d xi_v = _mm256_set1_pd(xi);
            const __m256d yi_v = _mm256_set1_pd(yi);
            const __m256d zi_v = _mm256_set1_pd(zi);
            const __m256d qi_v = _mm256_set1_pd(qi);
            __m256d acc_v = _mm256_setzero_pd();
            for (; j + 3 < e; j += 4) {
                __m256d dx = _mm256_sub_pd(xi_v, _mm256_loadu_pd(x + j));
                __m256d dy = _mm256_sub_pd(yi_v, _mm256_loadu_pd(y + j));
                __m256d dz = _mm256_sub_pd(zi_v, _mm256_loadu_pd(z + j));
                __m256d r2 = _mm256_fmadd_pd(
                    dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
                );
                __m256d g = fast_inv_sqrt_pd(r2);
                acc_v = _mm256_fmadd_pd(_mm256_loadu_pd(q + j), g, acc_v);
                __m256d uj_v = _mm256_fmadd_pd(qi_v, g, _mm256_loadu_pd(u + j));
                _mm256_storeu_pd(u + j, uj_v);
            }
            acc = hsum256_pd(acc_v);
#endif
            for (; j < e; ++j) {
                double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
                double r2 = dx*dx + dy*dy + dz*dz;
                double g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
                acc += q[j] * g;
                u[j] += qi * g;
            }
            u[i] += acc;
        }
    }

    /* 2. 13 forward colleague offsets with 2-phase parity coloring */
    static const int32_t FWD_DX[13] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0 };
    static const int32_t FWD_DY[13] = {-1,-1,-1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0 };
    static const int32_t FWD_DZ[13] = {-1, 0, 1,-1, 0, 1,-1, 0, 1,-1, 0, 1, 1 };
    static const int32_t SPLIT_AX[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2 };

    for (int32_t k = 0; k < 13; ++k) {
        const int32_t dx = FWD_DX[k], dy = FWD_DY[k], dz = FWD_DZ[k];
        const int32_t ax = SPLIT_AX[k];
        for (int32_t phase = 0; phase < 2; ++phase) {
            #pragma omp parallel for schedule(dynamic, 4)
            for (int32_t a = 0; a < n_leaves; ++a) {
                const int32_t ix = leaf_ix[a];
                const int32_t iy = leaf_iy[a];
                const int32_t iz = leaf_iz[a];
                const int32_t coord_ax = (ax == 0) ? ix : ((ax == 1) ? iy : iz);
                if ((coord_ax & 1) != phase) continue;
                const int32_t jx = ix + dx;
                const int32_t jy = iy + dy;
                const int32_t jz = iz + dz;
                if ((uint32_t)jx >= (uint32_t)nb ||
                    (uint32_t)jy >= (uint32_t)nb ||
                    (uint32_t)jz >= (uint32_t)nb) continue;
                const int32_t b = cell_to_leaf[(jx * nb + jy) * nb + jz];
                if (b < 0) continue;
                p2p_pair_laplace_newton(
                    leaf_starts[a], leaf_starts[a + 1],
                    leaf_starts[b], leaf_starts[b + 1],
                    x, y, z, q, u
                );
            }
        }
    }

    if (scale != 1.0) {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            u[i] *= scale;
        }
    }
}

void fast_p2p_list1_yukawa(
    int64_t n,
    int32_t n_leaves,
    int32_t nb,
    const int32_t *restrict cell_to_leaf,
    const int32_t *restrict leaf_starts,
    const int32_t *restrict leaf_ix,
    const int32_t *restrict leaf_iy,
    const int32_t *restrict leaf_iz,
    const double *restrict x,
    const double *restrict y,
    const double *restrict z,
    const double *restrict q,
    double kappa,
    double scale,
    double *restrict u
) {
    const double neg_kappa = -kappa;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        u[i] = 0.0;
    }

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_leaves; ++b) {
        const int32_t s = leaf_starts[b];
        const int32_t e = leaf_starts[b + 1];
        for (int32_t i = s; i < e; ++i) {
            const double xi = x[i], yi = y[i], zi = z[i], qi = q[i];
            double acc = 0.0;
            int32_t j = i + 1;
#if defined(__AVX2__) && defined(__FMA__)
            const __m256d xi_v = _mm256_set1_pd(xi);
            const __m256d yi_v = _mm256_set1_pd(yi);
            const __m256d zi_v = _mm256_set1_pd(zi);
            const __m256d qi_v = _mm256_set1_pd(qi);
            const __m256d nkap_v = _mm256_set1_pd(neg_kappa);
            __m256d acc_v = _mm256_setzero_pd();
            for (; j + 3 < e; j += 4) {
                __m256d dx = _mm256_sub_pd(xi_v, _mm256_loadu_pd(x + j));
                __m256d dy = _mm256_sub_pd(yi_v, _mm256_loadu_pd(y + j));
                __m256d dz = _mm256_sub_pd(zi_v, _mm256_loadu_pd(z + j));
                __m256d r2 = _mm256_fmadd_pd(
                    dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx))
                );
                __m256d inv_r = fast_inv_sqrt_pd(r2);
                __m256d kr = _mm256_mul_pd(nkap_v, _mm256_mul_pd(r2, inv_r));
                __m256d g = _mm256_mul_pd(inv_r, fast_exp_nonpos_pd(kr));
                acc_v = _mm256_fmadd_pd(_mm256_loadu_pd(q + j), g, acc_v);
                __m256d uj_v = _mm256_fmadd_pd(qi_v, g, _mm256_loadu_pd(u + j));
                _mm256_storeu_pd(u + j, uj_v);
            }
            acc = hsum256_pd(acc_v);
#endif
            for (; j < e; ++j) {
                double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
                double r2 = dx*dx + dy*dy + dz*dz;
                double g = (r2 > 0.0) ? (exp(neg_kappa * sqrt(r2)) / sqrt(r2)) : 0.0;
                acc += q[j] * g;
                u[j] += qi * g;
            }
            u[i] += acc;
        }
    }

    static const int32_t FWD_DX[13] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0 };
    static const int32_t FWD_DY[13] = {-1,-1,-1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0 };
    static const int32_t FWD_DZ[13] = {-1, 0, 1,-1, 0, 1,-1, 0, 1,-1, 0, 1, 1 };
    static const int32_t SPLIT_AX[13] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2 };

    for (int32_t k = 0; k < 13; ++k) {
        const int32_t dx = FWD_DX[k], dy = FWD_DY[k], dz = FWD_DZ[k];
        const int32_t ax = SPLIT_AX[k];
        for (int32_t phase = 0; phase < 2; ++phase) {
            #pragma omp parallel for schedule(dynamic, 4)
            for (int32_t a = 0; a < n_leaves; ++a) {
                const int32_t ix = leaf_ix[a];
                const int32_t iy = leaf_iy[a];
                const int32_t iz = leaf_iz[a];
                const int32_t coord_ax = (ax == 0) ? ix : ((ax == 1) ? iy : iz);
                if ((coord_ax & 1) != phase) continue;
                const int32_t jx = ix + dx;
                const int32_t jy = iy + dy;
                const int32_t jz = iz + dz;
                if ((uint32_t)jx >= (uint32_t)nb ||
                    (uint32_t)jy >= (uint32_t)nb ||
                    (uint32_t)jz >= (uint32_t)nb) continue;
                const int32_t b = cell_to_leaf[(jx * nb + jy) * nb + jz];
                if (b < 0) continue;
                p2p_pair_yukawa_newton(
                    leaf_starts[a], leaf_starts[a + 1],
                    leaf_starts[b], leaf_starts[b + 1],
                    x, y, z, q, u, neg_kappa
                );
            }
        }
    }

    if (scale != 1.0) {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            u[i] *= scale;
        }
    }
}

/* Exact IEEE libm OpenMP direct summation (ground truth & baseline). */
void fast_direct_eval_3d(
    int64_t n_src,
    int64_t n_tgt,
    const double *restrict sx,
    const double *restrict sy,
    const double *restrict sz,
    const double *restrict sq,
    const int64_t *restrict tgt_idx,
    int32_t is_yukawa,
    double kappa,
    double scale,
    double *restrict out
) {
    const double neg_kappa = -kappa;
    #pragma omp parallel for schedule(static)
    for (int64_t ti = 0; ti < n_tgt; ++ti) {
        const int64_t i = tgt_idx ? tgt_idx[ti] : ti;
        const double tx = sx[i], ty = sy[i], tz = sz[i];
        double acc = 0.0;
        if (!is_yukawa) {
            #pragma omp simd reduction(+:acc)
            for (int64_t j = 0; j < n_src; ++j) {
                double dx = tx - sx[j], dy = ty - sy[j], dz = tz - sz[j];
                double r2 = dx*dx + dy*dy + dz*dz;
                double g = (r2 > 0.0) ? (1.0 / sqrt(r2)) : 0.0;
                acc += sq[j] * g;
            }
        } else {
            #pragma omp simd reduction(+:acc)
            for (int64_t j = 0; j < n_src; ++j) {
                double dx = tx - sx[j], dy = ty - sy[j], dz = tz - sz[j];
                double r2 = dx*dx + dy*dy + dz*dz;
                double r = sqrt(r2);
                double g = (r2 > 0.0) ? (exp(neg_kappa * r) / r) : 0.0;
                acc += sq[j] * g;
            }
        }
        out[ti] = scale * acc;
    }
}

/* Gather + B_3 source-mode permute/sign for one List-1 offset (dx,dy,dz)
 * directly from (nb, nb, nb, m_src) into contiguous x_buf (n_pairs, m_src). */
void fast_list1_gather_b3_src(
    int32_t nb,
    int32_t m_src,
    int32_t sx0, int32_t sx1,
    int32_t sy0, int32_t sy1,
    int32_t sz0, int32_t sz1,
    const double *restrict src_act,
    const int32_t *restrict perm_gather,
    const double *restrict refl_signs,
    double *restrict x_buf
) {
    const int32_t nx = sx1 - sx0;
    const int32_t ny = sy1 - sy0;
    const int32_t nz = sz1 - sz0;
    const int64_t n_pairs = (int64_t)nx * (int64_t)ny * (int64_t)nz;
    const int64_t nb_l = (int64_t)nb;
    const int64_t m_l = (int64_t)m_src;

    #pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n_pairs; ++p) {
        int32_t iz_l = (int32_t)(p % nz);
        int64_t rem = p / nz;
        int32_t iy_l = (int32_t)(rem % ny);
        int32_t ix_l = (int32_t)(rem / ny);
        int64_t box_id = (
            ((int64_t)(sx0 + ix_l) * nb_l) + (int64_t)(sy0 + iy_l)
        ) * nb_l + (int64_t)(sz0 + iz_l);
        const double *restrict s_row = src_act + box_id * m_l;
        double *restrict d_row = x_buf + p * m_l;
        if (refl_signs) {
            #pragma omp simd
            for (int32_t m = 0; m < m_src; ++m) {
                d_row[m] = s_row[perm_gather[m]] * refl_signs[m];
            }
        } else {
            #pragma omp simd
            for (int32_t m = 0; m < m_src; ++m) {
                d_row[m] = s_row[perm_gather[m]];
            }
        }
    }
}

/* Scatter-add (with optional sign/perm) from contiguous y_buf (n_pairs, m_out)
 * directly into u_grid (nb, nb, nb, m_out) on target box slice. */
void fast_list1_scatter_add_grid(
    int32_t nb,
    int32_t m_out,
    int32_t tx0, int32_t tx1,
    int32_t ty0, int32_t ty1,
    int32_t tz0, int32_t tz1,
    const double *restrict y_buf,
    const int32_t *restrict col_perm,
    const double *restrict col_signs,
    double *restrict u_grid
) {
    const int32_t nx = tx1 - tx0;
    const int32_t ny = ty1 - ty0;
    const int32_t nz = tz1 - tz0;
    const int64_t n_pairs = (int64_t)nx * (int64_t)ny * (int64_t)nz;
    const int64_t nb_l = (int64_t)nb;
    const int64_t m_l = (int64_t)m_out;

    #pragma omp parallel for schedule(static)
    for (int64_t p = 0; p < n_pairs; ++p) {
        int32_t iz_l = (int32_t)(p % nz);
        int64_t rem = p / nz;
        int32_t iy_l = (int32_t)(rem % ny);
        int32_t ix_l = (int32_t)(rem / ny);
        int64_t box_id = (
            ((int64_t)(tx0 + ix_l) * nb_l) + (int64_t)(ty0 + iy_l)
        ) * nb_l + (int64_t)(tz0 + iz_l);
        const double *restrict s_row = y_buf + p * m_l;
        double *restrict d_row = u_grid + box_id * m_l;
        if (col_perm && col_signs) {
            #pragma omp simd
            for (int32_t m = 0; m < m_out; ++m) {
                d_row[m] += s_row[col_perm[m]] * col_signs[m];
            }
        } else if (col_perm) {
            #pragma omp simd
            for (int32_t m = 0; m < m_out; ++m) {
                d_row[m] += s_row[col_perm[m]];
            }
        } else if (col_signs) {
            #pragma omp simd
            for (int32_t m = 0; m < m_out; ++m) {
                d_row[m] += s_row[m] * col_signs[m];
            }
        } else {
            #pragma omp simd
            for (int32_t m = 0; m < m_out; ++m) {
                d_row[m] += s_row[m];
            }
        }
    }
}

/* Fused 8-parity octant butterfly decode: single write pass to out[n_boxes, n_q]. */
void fast_list1_octant_decode(
    int64_t n_boxes,
    int32_t n_oct,
    int32_t n_q,
    const double *restrict oct_all,
    const int32_t *restrict oct_node_idx,
    const double *restrict oct_par_signs,
    double *restrict out
) {
    const int64_t stride_p = n_boxes * (int64_t)n_oct;
    const int64_t n_oct_l = (int64_t)n_oct;
    const int64_t n_q_l = (int64_t)n_q;

    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_boxes; ++b) {
        const double *restrict p0 = oct_all + 0 * stride_p + b * n_oct_l;
        const double *restrict p1 = oct_all + 1 * stride_p + b * n_oct_l;
        const double *restrict p2 = oct_all + 2 * stride_p + b * n_oct_l;
        const double *restrict p3 = oct_all + 3 * stride_p + b * n_oct_l;
        const double *restrict p4 = oct_all + 4 * stride_p + b * n_oct_l;
        const double *restrict p5 = oct_all + 5 * stride_p + b * n_oct_l;
        const double *restrict p6 = oct_all + 6 * stride_p + b * n_oct_l;
        const double *restrict p7 = oct_all + 7 * stride_p + b * n_oct_l;
        double *restrict o_row = out + b * n_q_l;
        #pragma omp simd
        for (int32_t k = 0; k < n_q; ++k) {
            const int32_t oi = oct_node_idx[k];
            const double *restrict sg = oct_par_signs + (int64_t)k * 8;
            o_row[k] = p0[oi] * sg[0] + p1[oi] * sg[1]
                     + p2[oi] * sg[2] + p3[oi] * sg[3]
                     + p4[oi] * sg[4] + p5[oi] * sg[5]
                     + p6[oi] * sg[6] + p7[oi] * sg[7];
        }
    }
}

/* Reduced modified spherical Bessel f_n(z) = (2n+1)!! i_n(z) / z^n for n=0..p
 * via unconditionally stable Miller downward recurrence. */
static inline void eval_reduced_bessel_i_scalar(
    int32_t p,
    double z,
    double *restrict fn_out
) {
    const double z2 = z * z;
    int32_t n_start = p + 28;
    if (z > 0.0) {
        int32_t nz = (int32_t)ceil(z + 4.5 * sqrt(z > 1.0 ? z : 1.0) + 28.0);
        if (nz > n_start) n_start = nz;
    }
    double q_next = 0.0;
    double q_curr = 1.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) {
            fn_out[n] = q_curr;
        }
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double q_prev = q_curr + (coef * z2) * q_next;
        q_next = q_curr;
        q_curr = q_prev;
        if ((n & 31) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc;
            q_next *= sc;
            for (int32_t k = n; k <= p; ++k) {
                fn_out[k] *= sc;
            }
        }
    }
    fn_out[0] = q_curr;
    double f0;
    if (z < 1.0e-3) {
        f0 = 1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0));
    } else {
        f0 = sinh(z) / z;
    }
    double scale = f0 / fn_out[0];
    for (int32_t n = 0; n <= p; ++n) {
        fn_out[n] *= scale;
    }
}

/* Compiled C99 + OpenMP O(p^2) Schmidt solid-harmonic P2M directly on SoA arrays
 * (Laplace when kappa == 0.0, Yukawa when kappa > 0.0). Zero chunk packing!
 * Returns 0 on success, -1 on host memory allocation failure. */
int32_t fast_p2m_schmidt_3d(
    int32_t n_leaves,
    int32_t order,
    double inv_b,
    double kappa,
    const int32_t *restrict leaf_starts,
    const double *restrict cx,
    const double *restrict cy,
    const double *restrict cz,
    const double *restrict x,
    const double *restrict y,
    const double *restrict z,
    const double *restrict q,
    const double *restrict a_nm,
    const double *restrict b_nm,
    const double *restrict sec_c,
    const double *restrict sub_c,
    double *restrict mp_out
) {
    const int32_t p = order;
    const int32_t n_sh = (p + 1) * (p + 1);
    const double sqrt2 = 1.41421356237309504880;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;
    int32_t oom = 0;

    #pragma omp parallel for schedule(dynamic, 4) reduction(|:oom)
    for (int32_t b = 0; b < n_leaves; ++b) {
        double *restrict mp = mp_out + (int64_t)b * (int64_t)n_sh;
        for (int32_t mu = 0; mu < n_sh; ++mu) mp[mu] = 0.0;

        const int32_t s = leaf_starts[b];
        const int32_t e = leaf_starts[b + 1];
        const double cbx = cx[b], cby = cy[b], cbz = cz[b];
        double fn_buf[64];
        double *fn = (p + 1 <= 64)
            ? fn_buf
            : (double *)malloc((size_t)(p + 1) * sizeof(double));
        if (!fn) {
            oom = 1;
            continue;
        }

        for (int32_t i = s; i < e; ++i) {
            const double dx = x[i] - cbx;
            const double dy = y[i] - cby;
            const double dz = z[i] - cbz;
            const double xh = dx * inv_b;
            const double yh = dy * inv_b;
            const double zh = dz * inv_b;
            const double r2 = xh * xh + yh * yh + zh * zh;
            const double qi = q[i];

            if (is_yukawa) {
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                eval_reduced_bessel_i_scalar(p, kappa * r_phys, fn);
            }

            double cm = 1.0, sm = 0.0;
            for (int32_t m = 0; m <= p; ++m) {
                if (m > 0) {
                    double sc = sec_c[m];
                    double nc = sc * (xh * cm - yh * sm);
                    double ns = sc * (yh * cm + xh * sm);
                    cm = nc;
                    sm = ns;
                }
                double c2 = cm, s2 = sm;
                double w_m = (m == 0) ? qi : (qi * sqrt2);
                double wm_f = is_yukawa ? (w_m * fn[m]) : w_m;
                if (m == 0) {
                    mp[0] += wm_f * c2;
                } else {
                    int32_t base = m * m + 2 * m - 1;
                    mp[base]     += wm_f * c2;
                    mp[base + 1] += wm_f * s2;
                }

                if (m + 1 <= p) {
                    double sbz = sub_c[m] * zh;
                    double c1 = sbz * c2;
                    double s1 = sbz * s2;
                    double wm1 = is_yukawa ? (w_m * fn[m + 1]) : w_m;
                    int32_t n1 = m + 1;
                    if (m == 0) {
                        mp[n1 * n1] += wm1 * c1;
                    } else {
                        int32_t base = n1 * n1 + 2 * m - 1;
                        mp[base]     += wm1 * c1;
                        mp[base + 1] += wm1 * s1;
                    }

                    for (int32_t n = m + 2; n <= p; ++n) {
                        int32_t idx_p = n * (n + 1) + m;
                        double an_z = a_nm[idx_p] * zh;
                        double bn_r2 = b_nm[idx_p] * r2;
                        double c0 = an_z * c1 - bn_r2 * c2;
                        double wmn = is_yukawa ? (w_m * fn[n]) : w_m;
                        if (m == 0) {
                            mp[n * n] += wmn * c0;
                        } else {
                            double s0 = an_z * s1 - bn_r2 * s2;
                            int32_t base = n * n + 2 * m - 1;
                            mp[base]     += wmn * c0;
                            mp[base + 1] += wmn * s0;
                            s2 = s1;
                            s1 = s0;
                        }
                        c2 = c1;
                        c1 = c0;
                    }
                }
            }
        }
        if (fn != fn_buf) free(fn);
    }
    return oom ? -1 : 0;
}

/* Compiled C99 + OpenMP O(p^2) Schmidt solid-harmonic L2P directly on SoA arrays.
 * Returns 0 on success, -1 on host memory allocation failure. */
int32_t fast_l2p_schmidt_3d(
    int32_t n_leaves,
    int32_t order,
    double inv_b,
    double kappa,
    const int32_t *restrict leaf_starts,
    const double *restrict cx,
    const double *restrict cy,
    const double *restrict cz,
    const double *restrict x,
    const double *restrict y,
    const double *restrict z,
    const double *restrict loc_in,
    const double *restrict a_nm,
    const double *restrict b_nm,
    const double *restrict sec_c,
    const double *restrict sub_c,
    double *restrict u_out
) {
    const int32_t p = order;
    const int32_t n_sh = (p + 1) * (p + 1);
    const double sqrt2 = 1.41421356237309504880;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;
    int32_t oom = 0;

    #pragma omp parallel for schedule(dynamic, 4) reduction(|:oom)
    for (int32_t b = 0; b < n_leaves; ++b) {
        const double *restrict loc_raw = loc_in + (int64_t)b * (int64_t)n_sh;
        double loc_buf[1600];
        double *loc = (n_sh <= 1600)
            ? loc_buf
            : (double *)malloc((size_t)n_sh * sizeof(double));
        if (!loc) {
            oom = 1;
            continue;
        }
        /* Pre-fold Schmidt sqrt(2) weight once per box! */
        for (int32_t n = 0; n <= p; ++n) {
            int32_t base = n * n;
            loc[base] = loc_raw[base];
            for (int32_t k = 1; k <= 2 * n; ++k) {
                loc[base + k] = loc_raw[base + k] * sqrt2;
            }
        }

        const int32_t s = leaf_starts[b];
        const int32_t e = leaf_starts[b + 1];
        const double cbx = cx[b], cby = cy[b], cbz = cz[b];
        double fn_buf[64];
        double *fn = (p + 1 <= 64)
            ? fn_buf
            : (double *)malloc((size_t)(p + 1) * sizeof(double));
        if (!fn) {
            if (loc != loc_buf) free(loc);
            oom = 1;
            continue;
        }

        for (int32_t i = s; i < e; ++i) {
            const double dx = x[i] - cbx;
            const double dy = y[i] - cby;
            const double dz = z[i] - cbz;
            const double xh = dx * inv_b;
            const double yh = dy * inv_b;
            const double zh = dz * inv_b;
            const double r2 = xh * xh + yh * yh + zh * zh;

            if (is_yukawa) {
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                eval_reduced_bessel_i_scalar(p, kappa * r_phys, fn);
            }

            double acc = 0.0;
            double cm = 1.0, sm = 0.0;
            for (int32_t m = 0; m <= p; ++m) {
                if (m > 0) {
                    double sc = sec_c[m];
                    double nc = sc * (xh * cm - yh * sm);
                    double ns = sc * (yh * cm + xh * sm);
                    cm = nc;
                    sm = ns;
                }
                double c2 = cm, s2 = sm;
                double fm = is_yukawa ? fn[m] : 1.0;
                if (m == 0) {
                    acc += fm * loc[0] * c2;
                } else {
                    int32_t base = m * m + 2 * m - 1;
                    acc += fm * (loc[base] * c2 + loc[base + 1] * s2);
                }

                if (m + 1 <= p) {
                    double sbz = sub_c[m] * zh;
                    double c1 = sbz * c2;
                    double s1 = sbz * s2;
                    double fm1 = is_yukawa ? fn[m + 1] : 1.0;
                    int32_t n1 = m + 1;
                    if (m == 0) {
                        acc += fm1 * loc[n1 * n1] * c1;
                    } else {
                        int32_t base = n1 * n1 + 2 * m - 1;
                        acc += fm1 * (loc[base] * c1 + loc[base + 1] * s1);
                    }

                    for (int32_t n = m + 2; n <= p; ++n) {
                        int32_t idx_p = n * (n + 1) + m;
                        double an_z = a_nm[idx_p] * zh;
                        double bn_r2 = b_nm[idx_p] * r2;
                        double c0 = an_z * c1 - bn_r2 * c2;
                        double fmn = is_yukawa ? fn[n] : 1.0;
                        if (m == 0) {
                            acc += fmn * loc[n * n] * c0;
                        } else {
                            double s0 = an_z * s1 - bn_r2 * s2;
                            int32_t base = n * n + 2 * m - 1;
                            acc += fmn * (loc[base] * c0 + loc[base + 1] * s0);
                            s2 = s1;
                            s1 = s0;
                        }
                        c2 = c1;
                        c1 = c0;
                    }
                }
            }
            u_out[i] = acc;
        }
        if (fn != fn_buf) free(fn);
        if (loc != loc_buf) free(loc);
    }
    return oom ? -1 : 0;
}
"""

_LIB_LOCK = threading.Lock()
_COMPILED_LIB_HOLDER: list[ctypes.CDLL | None] = [None]


def _cpu_isa_cache_tag() -> str:
    """Return a neutral CPU ISA fingerprint for ``-march=native`` cache keys."""
    arch = platform.machine() or "unknown"
    isa_tokens: list[str] = []
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                lower = line.lower()
                if lower.startswith(("flags", "features")):
                    _, _, rhs = line.partition(":")
                    isa_tokens = sorted(set(rhs.strip().split()))
                    break
    except OSError:
        isa_tokens = []
    if not isa_tokens:
        proc = platform.processor().strip()
        if proc:
            isa_tokens = [proc]
    return f"{arch}:{' '.join(isa_tokens)}"


def _get_fast_native_clib() -> ctypes.CDLL:
    """Compile (or load cached) C99 + OpenMP/AVX2 shared library."""
    cached = _COMPILED_LIB_HOLDER[0]
    if cached is not None:
        return cached
    with _LIB_LOCK:
        cached = _COMPILED_LIB_HOLDER[0]
        if cached is not None:
            return cached
        caps = probe_c_compiler()
        if caps is None:
            raise NativeCUnavailableError(
                "No C99 compiler found for FastNativePointFMM / FastNativeVolumeFMM"
            )
        flags: list[str] = [
            "-O3",
            "-std=c99",
            "-fPIC",
            "-shared",
            "-fno-math-errno",
            "-fno-trapping-math",
        ]
        if caps.supports_march_native:
            flags.append("-march=native")
        if caps.supports_fp_contract:
            flags.append("-ffp-contract=fast")
        if caps.supports_openmp:
            flags.append("-fopenmp")

        arch_tag = _cpu_isa_cache_tag() if caps.supports_march_native else "generic"
        key_src = (
            f"{caps.compiler}|{caps.version_tag}|{arch_tag}|"
            f"{' '.join(flags)}|{_C_SOURCE}"
        )
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:20]
        cache_root = native_c_cache_dir() / "fast_native_fmm"
        cache_root.mkdir(parents=True, exist_ok=True)
        so_path = cache_root / f"libfast_native_fmm_{digest}.so"

        if not so_path.exists():
            fd, tmp_c = tempfile.mkstemp(
                prefix="fast_native_fmm_", suffix=".c", dir=str(cache_root)
            )
            tmp_so = f"{so_path}.{os.getpid()}.tmp.so"
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(_C_SOURCE)
                cmd = [caps.compiler, *flags, tmp_c, "-o", tmp_so, "-lm"]
                proc = subprocess.run(
                    cmd,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile fast_native_fmm C library "
                        f"({' '.join(cmd)}):\n{proc.stderr}"
                    )
                os.replace(tmp_so, so_path)
            finally:
                for p in (tmp_c, tmp_so):
                    if os.path.exists(p):
                        with contextlib.suppress(OSError):
                            os.unlink(p)

        lib = ctypes.CDLL(str(so_path))
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_i64p = ctypes.POINTER(ctypes.c_int64)

        lib.fast_octree_bin_and_reorder.argtypes = [
            ctypes.c_int64,
            c_dp,
            c_dp,
            c_dp,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            c_i32p,
            c_i32p,
            c_i32p,
            c_i32p,
            c_dp,
            c_dp,
            c_dp,
        ]
        lib.fast_octree_bin_and_reorder.restype = ctypes.c_int32

        lib.fast_p2p_list1_laplace.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            c_i32p,
            c_i32p,
            c_i32p,
            c_i32p,
            c_i32p,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            ctypes.c_double,
            c_dp,
        ]
        lib.fast_p2p_list1_laplace.restype = None

        lib.fast_p2p_list1_yukawa.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            c_i32p,
            c_i32p,
            c_i32p,
            c_i32p,
            c_i32p,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            ctypes.c_double,
            ctypes.c_double,
            c_dp,
        ]
        lib.fast_p2p_list1_yukawa.restype = None

        lib.fast_direct_eval_3d.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_i64p,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            c_dp,
        ]
        lib.fast_direct_eval_3d.restype = None

        lib.fast_list1_gather_b3_src.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            c_dp,
            c_i32p,
            c_dp,
            c_dp,
        ]
        lib.fast_list1_gather_b3_src.restype = None

        lib.fast_list1_scatter_add_grid.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            c_dp,
            c_i32p,
            c_dp,
            c_dp,
        ]
        lib.fast_list1_scatter_add_grid.restype = None

        lib.fast_list1_octant_decode.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            c_dp,
            c_i32p,
            c_dp,
            c_dp,
        ]
        lib.fast_list1_octant_decode.restype = None

        lib.fast_p2m_schmidt_3d.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            c_i32p,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
        ]
        lib.fast_p2m_schmidt_3d.restype = ctypes.c_int32

        lib.fast_l2p_schmidt_3d.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            c_i32p,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
        ]
        lib.fast_l2p_schmidt_3d.restype = ctypes.c_int32

        _COMPILED_LIB_HOLDER[0] = lib
        return lib


def _dp(arr: np.ndarray) -> Any:
    """Return ``ctypes.POINTER(ctypes.c_double)`` for contiguous float64 *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32p(arr: np.ndarray) -> Any:
    """Return ``ctypes.POINTER(ctypes.c_int32)`` for contiguous int32 *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _i64p(arr: np.ndarray) -> Any:
    """Return ``ctypes.POINTER(ctypes.c_int64)`` for contiguous int64 *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


# ---------------------------------------------------------------------------
# 2. Pure-Host Native-C ExpM2L Far-Field Engine Adapter (Zero PyOpenCL)
# ---------------------------------------------------------------------------


@dataclass
class _HostDirectCone:
    """Pure-host mirror container compatible with ``_mirror_exp_level_m2l_plan``."""

    starts_dev: np.ndarray
    sbox_dev: np.ndarray
    cid_dev: np.ndarray
    n_pairs: int


@dataclass
class _HostMergeShiftZ:
    """Pure-host CGR99 ``±z`` merge-and-shift plan container."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: np.ndarray
    src_valid_dev: np.ndarray
    merge_re_dev: np.ndarray
    merge_im_dev: np.ndarray
    slab_starts_dev: np.ndarray
    slab_sbox_dev: np.ndarray
    slab_cid_dev: np.ndarray
    slab_phi_re_dev: np.ndarray
    slab_phi_im_dev: np.ndarray
    tgt_slab0_dev: np.ndarray
    tgt_slab1_dev: np.ndarray
    tgt_has1_dev: np.ndarray
    tgt_use_decay0_dev: np.ndarray
    tgt_xy_id_dev: np.ndarray
    decay_one_dev: np.ndarray
    split_xy_re_dev: np.ndarray
    split_xy_im_dev: np.ndarray


@dataclass
class _HostMergeShiftY:
    """Pure-host CGR99 ``±y`` merge-and-shift plan container."""

    n_src_slabs: int
    n_tgt_slabs: int
    src_children_dev: np.ndarray
    src_valid_dev: np.ndarray
    merge_re_dev: np.ndarray
    merge_im_dev: np.ndarray
    slab_starts_dev: np.ndarray
    slab_sbox_dev: np.ndarray
    slab_cid_dev: np.ndarray
    slab_phi_re_dev: np.ndarray
    slab_phi_im_dev: np.ndarray
    tgt_slab_dev: np.ndarray
    tgt_x_id_dev: np.ndarray
    split_x_re_dev: np.ndarray
    split_x_im_dev: np.ndarray


@dataclass
class _HostLevelM2LOps:
    """Pure-host level M2E/E2E/E2L operators compatible with ``_mirror_exp_ops``."""

    order: int
    n_sh: int
    n_ch: int
    n_lam: int
    box_extent: float
    kappa_b: float
    rule: ExpM2LQuadratureRule
    w_z2y_dev: np.ndarray
    w_z2x_dev: np.ndarray
    w_y2z_dev: np.ndarray
    w_x2z_dev: np.ndarray
    w_col_dev: np.ndarray
    rad_even_val_dev: np.ndarray
    rad_even_col_dev: np.ndarray
    rad_odd_val_dev: np.ndarray
    rad_odd_col_dev: np.ndarray
    ch_re_idx_dev: np.ndarray
    ch_im_idx_dev: np.ndarray
    ch_is_imag_dev: np.ndarray
    rad_e2l_val_dev: np.ndarray
    sh_to_ch_dev: np.ndarray
    sh_z_par_dev: np.ndarray
    ring_of_mode_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_mode_idx_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_re_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_m2e_im_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_e2l_dev: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_re_dev: tuple[np.ndarray, ...]
    shift_im_dev: tuple[np.ndarray, ...]


@dataclass
class _HostLevelM2LPlan:
    """Pure-host level M2L plan compatible with ``run_exp_level_m2l_native_c``."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    ops: _HostLevelM2LOps
    direct_cones: tuple[_HostDirectCone, ...]
    merge_z_pos: _HostMergeShiftZ | None
    merge_z_neg: _HostMergeShiftZ | None
    merge_y_pos: _HostMergeShiftY | None
    merge_y_neg: _HostMergeShiftY | None
    n_total_pairs: int


@dataclass
class _HostHierarchyPlan:
    """Pure-host M2M/L2L plan compatible with ``run_exp_*_native_c``."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids_dev: np.ndarray
    child_valid_dev: np.ndarray
    parent_local_ids_dev: np.ndarray
    active_child_parent_dev: np.ndarray
    active_child_oct_dev: np.ndarray
    active_child_dst_dev: np.ndarray
    t_m2m_dev: np.ndarray
    t_l2l_val_dev: np.ndarray
    t_l2l_row_dev: np.ndarray
    use_rsr_m2m: bool
    rsr_ops: Any


@lru_cache(maxsize=64)
def _build_host_level_m2l_ops_cached(
    order: int,
    gamma_key: float,
    tol: float,
    work_dtype_str: str,
) -> _HostLevelM2LOps:
    """Build and cache pure-host M2E/E2E/E2L operators for ``(order, kb, tol)``."""
    dt = np.dtype(work_dtype_str)
    rule = build_exp_m2l_quadrature(float(tol), kappa_b=float(gamma_key))
    ops_h = build_m2e_e2l_operators(int(order), rule)
    w_z2y, w_z2x, w_y2z, w_x2z = build_wigner_axis_rotations(int(order))
    w_z2y_v, w_col_h = _pack_wigner_block_diag(int(order), w_z2y)
    w_z2x_v, _ = _pack_wigner_block_diag(int(order), w_z2x)
    w_y2z_v, _ = _pack_wigner_block_diag(int(order), w_y2z)
    w_x2z_v, _ = _pack_wigner_block_diag(int(order), w_x2z)

    def _c(a: np.ndarray, cast_dt: Any = dt) -> np.ndarray:
        return np.ascontiguousarray(a, dtype=cast_dt)

    return _HostLevelM2LOps(
        order=ops_h.order,
        n_sh=ops_h.n_sh,
        n_ch=ops_h.n_ch,
        n_lam=ops_h.n_lam,
        box_extent=1.0,
        kappa_b=float(gamma_key),
        rule=rule,
        w_z2y_dev=_c(w_z2y_v),
        w_z2x_dev=_c(w_z2x_v),
        w_y2z_dev=_c(w_y2z_v),
        w_x2z_dev=_c(w_x2z_v),
        w_col_dev=_c(w_col_h, np.int32),
        rad_even_val_dev=_c(np.transpose(ops_h.rad_even_val, (1, 2, 0))),
        rad_even_col_dev=_c(ops_h.rad_even_col.T, np.int32),
        rad_odd_val_dev=_c(np.transpose(ops_h.rad_odd_val, (1, 2, 0))),
        rad_odd_col_dev=_c(ops_h.rad_odd_col.T, np.int32),
        ch_re_idx_dev=_c(ops_h.ch_re_idx, np.int32),
        ch_im_idx_dev=_c(ops_h.ch_im_idx, np.int32),
        ch_is_imag_dev=_c(ops_h.ch_is_imag, np.int32),
        rad_e2l_val_dev=_c(ops_h.rad_e2l_val.T),
        sh_to_ch_dev=_c(ops_h.sh_to_ch, np.int32),
        sh_z_par_dev=_c(ops_h.sh_z_par),
        ring_of_mode_dev=(
            _c(rule.ring_of_mode_by_axis[0], np.int32),
            _c(rule.ring_of_mode_by_axis[1], np.int32),
            _c(rule.ring_of_mode_by_axis[2], np.int32),
        ),
        ring_starts_dev=(
            _c(rule.ring_starts_by_axis[0], np.int32),
            _c(rule.ring_starts_by_axis[1], np.int32),
            _c(rule.ring_starts_by_axis[2], np.int32),
        ),
        ring_mode_idx_dev=(
            _c(np.arange(rule.mode_counts_by_axis[0], dtype=np.int32), np.int32),
            _c(np.arange(rule.mode_counts_by_axis[1], dtype=np.int32), np.int32),
            _c(np.arange(rule.mode_counts_by_axis[2], dtype=np.int32), np.int32),
        ),
        az_m2e_re_dev=(
            _c(ops_h.az_m2e_re_by_axis[0].T),
            _c(ops_h.az_m2e_re_by_axis[1].T),
            _c(ops_h.az_m2e_re_by_axis[2].T),
        ),
        az_m2e_im_dev=(
            _c(ops_h.az_m2e_im_by_axis[0].T),
            _c(ops_h.az_m2e_im_by_axis[1].T),
            _c(ops_h.az_m2e_im_by_axis[2].T),
        ),
        az_e2l_dev=(
            _c(ops_h.az_e2l_by_axis[0]),
            _c(ops_h.az_e2l_by_axis[1]),
            _c(ops_h.az_e2l_by_axis[2]),
        ),
        shift_re_dev=tuple(_c(rule.shift_re_by_cone[c]) for c in range(6)),
        shift_im_dev=tuple(_c(rule.shift_im_by_cone[c]) for c in range(6)),
    )


def _get_host_level_m2l_ops(
    order: int,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
) -> _HostLevelM2LOps:
    """Return pure-host M2L operators instantiated for *box_extent*."""
    gamma = float(kappa) * float(box_extent)
    gamma_key = 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    base = _build_host_level_m2l_ops_cached(
        int(order), gamma_key, float(tol), np.dtype(work_dtype).str
    )
    return _HostLevelM2LOps(
        order=base.order,
        n_sh=base.n_sh,
        n_ch=base.n_ch,
        n_lam=base.n_lam,
        box_extent=float(box_extent),
        kappa_b=gamma,
        rule=base.rule,
        w_z2y_dev=base.w_z2y_dev,
        w_z2x_dev=base.w_z2x_dev,
        w_y2z_dev=base.w_y2z_dev,
        w_x2z_dev=base.w_x2z_dev,
        w_col_dev=base.w_col_dev,
        rad_even_val_dev=base.rad_even_val_dev,
        rad_even_col_dev=base.rad_even_col_dev,
        rad_odd_val_dev=base.rad_odd_val_dev,
        rad_odd_col_dev=base.rad_odd_col_dev,
        ch_re_idx_dev=base.ch_re_idx_dev,
        ch_im_idx_dev=base.ch_im_idx_dev,
        ch_is_imag_dev=base.ch_is_imag_dev,
        rad_e2l_val_dev=base.rad_e2l_val_dev,
        sh_to_ch_dev=base.sh_to_ch_dev,
        sh_z_par_dev=base.sh_z_par_dev,
        ring_of_mode_dev=base.ring_of_mode_dev,
        ring_starts_dev=base.ring_starts_dev,
        ring_mode_idx_dev=base.ring_mode_idx_dev,
        az_m2e_re_dev=base.az_m2e_re_dev,
        az_m2e_im_dev=base.az_m2e_im_dev,
        az_e2l_dev=base.az_e2l_dev,
        shift_re_dev=base.shift_re_dev,
        shift_im_dev=base.shift_im_dev,
    )


def _build_host_merge_shift_z(
    sign_z: int,
    coords: np.ndarray,
    nb: int,
    rule: ExpM2LQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _HostMergeShiftZ | None:
    """Build pure-host CGR99 ``±z`` merge-and-shift plan vectorized over *coords*."""
    n_b = int(coords.shape[0])
    if n_b == 0:
        return None
    dt = np.dtype(work_dtype)
    nb_p = nb >> 1
    if nb_p < 2:
        return None

    ku = rule.k_u_by_axis[0]
    kv = rule.k_v_by_axis[0]
    s_m = rule.s_mode_by_axis[0]

    px = coords[:, 0] >> 1
    py = coords[:, 1] >> 1
    pz = coords[:, 2] >> 1
    qx = coords[:, 0] & 1
    qy = coords[:, 1] & 1
    qz = coords[:, 2] & 1

    # Vectorized source-slab mapping keyed by ((px * nb_p + py) * nb_p + pz) * 2 + qz
    slab_keys = (((px * nb_p + py) * nb_p + pz) * 2 + qz).astype(np.int64)
    uniq_skeys, inv_s = np.unique(slab_keys, return_inverse=True)
    n_src_slabs = int(uniq_skeys.size)
    if n_src_slabs == 0:
        return None

    src_children = np.zeros((n_src_slabs, 4), dtype=np.int32)
    src_valid = np.zeros((n_src_slabs, 4), dtype=dt)
    xy_slot = ((qx << 1) | qy).astype(np.int64)
    src_children[inv_s, xy_slot] = np.arange(n_b, dtype=np.int32)
    src_valid[inv_s, xy_slot] = dt.type(1.0)

    # Dense lookup table for source slabs (size 2 * nb_p^3 <= 2 * 64^3 = 524k int32)
    n_parent_grid = nb_p * nb_p * nb_p
    skey_to_slab = np.full(2 * n_parent_grid, -1, dtype=np.int32)
    skey_to_slab[uniq_skeys] = np.arange(n_src_slabs, dtype=np.int32)

    # Unique target parents
    pkeys = ((px * nb_p + py) * nb_p + pz).astype(np.int64)
    uniq_pkeys, inv_p = np.unique(pkeys, return_inverse=True)
    n_tgt_parents = int(uniq_pkeys.size)
    n_tgt_slabs = 2 * n_tgt_parents

    tpz = uniq_pkeys % nb_p
    rem = uniq_pkeys // nb_p
    tpy = rem % nb_p
    tpx = rem // nb_p

    primary_qz = 0 if sign_z > 0 else 1
    secondary_qz = 1 - primary_qz
    dz_parent = -sign_z
    jz = tpz + dz_parent

    # Vectorized 9-neighbor parent lookup for both layers (0=primary, 1=secondary)
    tslab_ids_list: list[np.ndarray] = []
    sbox_ids_list: list[np.ndarray] = []
    cid_ids_list: list[np.ndarray] = []
    valid_z = (jz >= 0) & (jz < nb_p)
    pid_all = np.arange(n_tgt_parents, dtype=np.int32)
    for layer, req_qz in ((0, primary_qz), (1, secondary_qz)):
        tsl_base = 2 * pid_all + layer
        cid = 0
        for dx_p in (-1, 0, 1):
            jx = tpx + dx_p
            vx = valid_z & (jx >= 0) & (jx < nb_p)
            for dy_p in (-1, 0, 1):
                jy = tpy + dy_p
                vxy = vx & (jy >= 0) & (jy < nb_p)
                if np.any(vxy):
                    idx_v = np.flatnonzero(vxy)
                    skeys = (
                        (jx[idx_v] * nb_p + jy[idx_v]) * nb_p + jz[idx_v]
                    ) * 2 + req_qz
                    ssl = skey_to_slab[skeys]
                    hit = ssl >= 0
                    if np.any(hit):
                        tslab_ids_list.append(tsl_base[idx_v[hit]])
                        sbox_ids_list.append(ssl[hit])
                        cid_ids_list.append(
                            np.full(int(np.sum(hit)), cid, dtype=np.int32)
                        )
                cid += 1

    if not tslab_ids_list:
        return None

    tslab_cat = np.concatenate(tslab_ids_list)
    sbox_cat = np.concatenate(sbox_ids_list)
    cid_cat = np.concatenate(cid_ids_list)
    order_t = np.argsort(tslab_cat, kind="stable")
    tslab_s = tslab_cat[order_t]
    slab_sbox = np.ascontiguousarray(sbox_cat[order_t], dtype=np.int32)
    slab_cid = np.ascontiguousarray(cid_cat[order_t], dtype=np.int32)
    cnts = np.bincount(tslab_s, minlength=n_tgt_slabs)
    slab_starts = np.zeros(n_tgt_slabs + 1, dtype=np.int32)
    np.cumsum(cnts, out=slab_starts[1:])

    xy_q = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    ph_merge = -(xy_q[:, 0:1] * ku[None, :] + xy_q[:, 1:2] * kv[None, :])
    merge_re = np.ascontiguousarray(np.cos(ph_merge), dtype=dt)
    merge_im = np.ascontiguousarray(np.sin(ph_merge), dtype=dt)
    split_xy_re = merge_re.copy()
    split_xy_im = np.ascontiguousarray(-merge_im, dtype=dt)

    dp_arr = np.asarray(
        [(dx_p, dy_p) for dx_p in (-1, 0, 1) for dy_p in (-1, 0, 1)],
        dtype=np.float64,
    )
    decay2 = np.exp(-2.0 * s_m)[None, :]
    ph_p = -2.0 * (dp_arr[:, 0:1] * ku[None, :] + dp_arr[:, 1:2] * kv[None, :])
    slab_phi_re = np.ascontiguousarray(decay2 * np.cos(ph_p), dtype=dt)
    slab_phi_im = np.ascontiguousarray(decay2 * np.sin(ph_p), dtype=dt)
    decay_one = np.ascontiguousarray(np.exp(-s_m), dtype=dt)

    tgt_slab0 = np.ascontiguousarray(2 * inv_p, dtype=np.int32)
    tgt_slab1 = np.ascontiguousarray(2 * inv_p + 1, dtype=np.int32)
    is_far_side = (qz == 1) if sign_z > 0 else (qz == 0)
    tgt_use_decay0 = np.ascontiguousarray(is_far_side.astype(np.int32))
    tgt_has1 = np.ascontiguousarray(is_far_side.astype(dt))
    tgt_xy_id = np.ascontiguousarray(xy_slot, dtype=np.int32)

    return _HostMergeShiftZ(
        n_src_slabs=n_src_slabs,
        n_tgt_slabs=n_tgt_slabs,
        src_children_dev=src_children,
        src_valid_dev=src_valid,
        merge_re_dev=merge_re,
        merge_im_dev=merge_im,
        slab_starts_dev=slab_starts,
        slab_sbox_dev=slab_sbox,
        slab_cid_dev=slab_cid,
        slab_phi_re_dev=slab_phi_re,
        slab_phi_im_dev=slab_phi_im,
        tgt_slab0_dev=tgt_slab0,
        tgt_slab1_dev=tgt_slab1,
        tgt_has1_dev=tgt_has1,
        tgt_use_decay0_dev=tgt_use_decay0,
        tgt_xy_id_dev=tgt_xy_id,
        decay_one_dev=decay_one,
        split_xy_re_dev=split_xy_re,
        split_xy_im_dev=split_xy_im,
    )


def _build_host_merge_shift_y(
    sign_y: int,
    coords: np.ndarray,
    nb: int,
    rule: ExpM2LQuadratureRule,
    work_dtype: np.dtype[Any],
) -> _HostMergeShiftY | None:
    """Build pure-host CGR99 ``±y`` merge-and-shift plan vectorized over *coords*."""
    n_b = int(coords.shape[0])
    if n_b == 0:
        return None
    dt = np.dtype(work_dtype)
    nb_p = nb >> 1
    if nb_p < 2:
        return None

    ku = rule.k_u_by_axis[1]
    kv = rule.k_v_by_axis[1]
    s_m = rule.s_mode_by_axis[1]

    sx = coords[:, 0]
    sy = coords[:, 1]
    sz = coords[:, 2]
    px = sx >> 1
    qx = sx & 1

    # Slabs keyed by (px, y, z)
    slab_keys = ((px * nb + sy) * nb + sz).astype(np.int64)
    uniq_skeys, inv_s = np.unique(slab_keys, return_inverse=True)
    n_slabs = int(uniq_skeys.size)
    if n_slabs == 0:
        return None

    src_children = np.zeros((n_slabs, 2), dtype=np.int32)
    src_valid = np.zeros((n_slabs, 2), dtype=dt)
    src_children[inv_s, qx] = np.arange(n_b, dtype=np.int32)
    src_valid[inv_s, qx] = dt.type(1.0)

    skey_to_slab = np.full(nb_p * nb * nb, -1, dtype=np.int32)
    skey_to_slab[uniq_skeys] = np.arange(n_slabs, dtype=np.int32)

    tz = uniq_skeys % nb
    rem = uniq_skeys // nb
    ty = rem % nb
    tpx = rem // nb
    iy_p = ty >> 1
    iz_p = tz >> 1
    jy_p = iy_p - sign_y

    cid_table: dict[tuple[int, int, int], int] = {}
    phi_re_list: list[np.ndarray] = []
    phi_im_list: list[np.ndarray] = []
    for du in (-1, 0, 1):
        for dx_p in (-1, 0, 1):
            for dd in (2, 3):
                cid_table[(du, dx_p, dd)] = len(phi_re_list)
                dec = np.exp(-float(dd) * s_m)
                ph = float(du) * ku - float(2 * dx_p) * kv
                phi_re_list.append(dec * np.cos(ph))
                phi_im_list.append(dec * np.sin(ph))

    tsl_ids_list: list[np.ndarray] = []
    sbox_ids_list: list[np.ndarray] = []
    cid_ids_list: list[np.ndarray] = []
    tsl_all = np.arange(n_slabs, dtype=np.int32)

    for qy_src in (0, 1):
        sy_cand = 2 * jy_p + qy_src
        dd_arr = sign_y * (ty - sy_cand)
        vy = (sy_cand >= 0) & (sy_cand < nb) & ((dd_arr == 2) | (dd_arr == 3))
        if not np.any(vy):
            continue
        for du in (-1, 0, 1):
            sz_cand = tz - du
            vyz = (
                vy
                & (sz_cand >= 0)
                & (sz_cand < nb)
                & (np.abs((sz_cand >> 1) - iz_p) <= 1)
            )
            if not np.any(vyz):
                continue
            for dx_p in (-1, 0, 1):
                spx_cand = tpx + dx_p
                v = vyz & (spx_cand >= 0) & (spx_cand < nb_p)
                if not np.any(v):
                    continue
                idx_v = np.flatnonzero(v)
                skeys = (spx_cand[idx_v] * nb + sy_cand[idx_v]) * nb + sz_cand[idx_v]
                ssl = skey_to_slab[skeys]
                hit = ssl >= 0
                if not np.any(hit):
                    continue
                ih = idx_v[hit]
                dd_h = dd_arr[ih]
                c_dd2 = cid_table[(du, dx_p, 2)]
                c_dd3 = cid_table[(du, dx_p, 3)]
                cids = np.where(dd_h == 2, c_dd2, c_dd3).astype(np.int32)
                tsl_ids_list.append(tsl_all[ih])
                sbox_ids_list.append(ssl[hit])
                cid_ids_list.append(cids)

    if not tsl_ids_list:
        return None

    tsl_cat = np.concatenate(tsl_ids_list)
    sbox_cat = np.concatenate(sbox_ids_list)
    cid_cat = np.concatenate(cid_ids_list)
    order_t = np.argsort(tsl_cat, kind="stable")
    tsl_s = tsl_cat[order_t]
    slab_sbox = np.ascontiguousarray(sbox_cat[order_t], dtype=np.int32)
    slab_cid = np.ascontiguousarray(cid_cat[order_t], dtype=np.int32)
    cnts = np.bincount(tsl_s, minlength=n_slabs)
    slab_starts = np.zeros(n_slabs + 1, dtype=np.int32)
    np.cumsum(cnts, out=slab_starts[1:])

    merge_re = np.ascontiguousarray(
        np.vstack([np.ones_like(kv), np.cos(-kv)]), dtype=dt
    )
    merge_im = np.ascontiguousarray(
        np.vstack([np.zeros_like(kv), np.sin(-kv)]), dtype=dt
    )
    split_re = merge_re.copy()
    split_im = np.ascontiguousarray(-merge_im, dtype=dt)

    return _HostMergeShiftY(
        n_src_slabs=n_slabs,
        n_tgt_slabs=n_slabs,
        src_children_dev=src_children,
        src_valid_dev=src_valid,
        merge_re_dev=merge_re,
        merge_im_dev=merge_im,
        slab_starts_dev=slab_starts,
        slab_sbox_dev=slab_sbox,
        slab_cid_dev=slab_cid,
        slab_phi_re_dev=np.ascontiguousarray(phi_re_list, dtype=dt),
        slab_phi_im_dev=np.ascontiguousarray(phi_im_list, dtype=dt),
        tgt_slab_dev=np.ascontiguousarray(inv_s, dtype=np.int32),
        tgt_x_id_dev=np.ascontiguousarray(qx, dtype=np.int32),
        split_x_re_dev=split_re,
        split_x_im_dev=split_im,
    )


def _build_host_level_m2l_plan(
    level: int,
    coords: np.ndarray,
    nb: int,
    ops: _HostLevelM2LOps,
    work_dtype: np.dtype[Any],
    *,
    use_merge_shift: bool = True,
) -> _HostLevelM2LPlan:
    """Build pure-host 6-cone M2L plan directly from level integer *coords*."""
    n_lev = int(coords.shape[0])
    _, cone_lut, cid_lut = canonical_list2_cone_tables()

    # Dense grid lookup for this level (nb^3 <= 128^3)
    cell_keys = ((coords[:, 0] * nb + coords[:, 1]) * nb + coords[:, 2]).astype(
        np.int64
    )
    cell_to_box = np.full(nb * nb * nb, -1, dtype=np.int32)
    cell_to_box[cell_keys] = np.arange(n_lev, dtype=np.int32)

    merge_z_pos = merge_z_neg = None
    merge_y_pos = merge_y_neg = None
    if use_merge_shift and n_lev >= 16 and nb >= 4:
        merge_z_pos = _build_host_merge_shift_z(+1, coords, nb, ops.rule, work_dtype)
        merge_z_neg = _build_host_merge_shift_z(-1, coords, nb, ops.rule, work_dtype)
        merge_y_pos = _build_host_merge_shift_y(+1, coords, nb, ops.rule, work_dtype)
        merge_y_neg = _build_host_merge_shift_y(-1, coords, nb, ops.rule, work_dtype)

    # Which cones actually need direct CSR pairs?
    # Note: run_exp_level_m2l_native_c checks direct_cones[cone].n_pairs > 0 to
    # decide whether a cone is active, and uses merge_z / merge_y for cones 0..3
    # when present, and direct CSR ONLY for cones 4 & 5 (or when merge is None).
    t_par = coords >> 1
    direct_cones: list[_HostDirectCone] = []
    n_total_pairs = 0

    # Pre-group canonical List-2 offsets (target - source) by cone_id
    offsets_by_cone: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                cone_id = int(cone_lut[packed])
                cid = int(cid_lut[packed])
                offsets_by_cone[cone_id].append((dx, dy, dz, cid))

    merge_handles = (merge_z_pos, merge_z_neg, merge_y_pos, merge_y_neg, None, None)

    for cone_id in range(6):
        mh = merge_handles[cone_id]
        if mh is not None:
            # Cone handled by CGR99 merge-and-shift: only needs n_pairs > 0 sentinel
            n_est = int(mh.slab_sbox_dev.size)
            n_total_pairs += n_est
            direct_cones.append(
                _HostDirectCone(
                    starts_dev=np.zeros(n_lev + 1, dtype=np.int32),
                    sbox_dev=np.empty(0, dtype=np.int32),
                    cid_dev=np.empty(0, dtype=np.int32),
                    n_pairs=n_est,
                )
            )
            continue

        t_list: list[np.ndarray] = []
        s_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        t_all = np.arange(n_lev, dtype=np.int32)
        for dx, dy, dz, cid in offsets_by_cone[cone_id]:
            # target - source = (dx, dy, dz) => source = target - (dx, dy, dz)
            sx = coords[:, 0] - dx
            sy = coords[:, 1] - dy
            sz = coords[:, 2] - dz
            in_b = (
                (sx >= 0) & (sx < nb) & (sy >= 0) & (sy < nb) & (sz >= 0) & (sz < nb)
            )
            if not np.any(in_b):
                continue
            idx_b = np.flatnonzero(in_b)
            # Parent colleague condition: |t_par - s_par| <= 1 in all 3 axes
            spx = sx[idx_b] >> 1
            spy = sy[idx_b] >> 1
            spz = sz[idx_b] >> 1
            col = (
                (np.abs(t_par[idx_b, 0] - spx) <= 1)
                & (np.abs(t_par[idx_b, 1] - spy) <= 1)
                & (np.abs(t_par[idx_b, 2] - spz) <= 1)
            )
            if not np.any(col):
                continue
            idx_c = idx_b[col]
            skeys = (sx[idx_c] * nb + sy[idx_c]) * nb + sz[idx_c]
            sbox = cell_to_box[skeys]
            hit = sbox >= 0
            if not np.any(hit):
                continue
            t_list.append(t_all[idx_c[hit]])
            s_list.append(sbox[hit])
            c_list.append(np.full(int(np.sum(hit)), cid, dtype=np.int32))

        if not t_list:
            direct_cones.append(
                _HostDirectCone(
                    starts_dev=np.zeros(n_lev + 1, dtype=np.int32),
                    sbox_dev=np.empty(0, dtype=np.int32),
                    cid_dev=np.empty(0, dtype=np.int32),
                    n_pairs=0,
                )
            )
            continue

        ct = np.concatenate(t_list)
        cs = np.concatenate(s_list)
        cc = np.concatenate(c_list)
        order_t = np.argsort(ct, kind="stable")
        ct_s = ct[order_t]
        cs_s = np.ascontiguousarray(cs[order_t], dtype=np.int32)
        cc_s = np.ascontiguousarray(cc[order_t], dtype=np.int32)
        cnts = np.bincount(ct_s, minlength=n_lev)
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        np.cumsum(cnts, out=starts[1:])
        n_pairs_c = int(cs_s.size)
        n_total_pairs += n_pairs_c
        direct_cones.append(
            _HostDirectCone(
                starts_dev=starts,
                sbox_dev=cs_s,
                cid_dev=cc_s,
                n_pairs=n_pairs_c,
            )
        )

    return _HostLevelM2LPlan(
        level=int(level),
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        ops=ops,
        direct_cones=tuple(direct_cones),
        merge_z_pos=merge_z_pos,
        merge_z_neg=merge_z_neg,
        merge_y_pos=merge_y_pos,
        merge_y_neg=merge_y_neg,
        n_total_pairs=n_total_pairs,
    )


def _build_host_hierarchy_plan(
    parent_level: int,
    parent_coords: np.ndarray,
    child_coords: np.ndarray,
    *,
    order: int,
    root_extent: float,
    kappa: float,
    work_dtype: np.dtype[Any],
    use_rsr: bool,
) -> _HostHierarchyPlan | None:
    """Build pure-host M2M/L2L octant-butterfly or RSR hierarchy plan."""
    child_level = parent_level + 1
    n_ch = int(child_coords.shape[0])
    n_p_tot = int(parent_coords.shape[0])
    if n_ch == 0 or n_p_tot == 0:
        return None
    dt = np.dtype(work_dtype)
    nb_p = 1 << parent_level

    # Map parent coords to parent local indices
    p_keys = (
        (parent_coords[:, 0] * nb_p + parent_coords[:, 1]) * nb_p
        + parent_coords[:, 2]
    ).astype(np.int64)
    p_lookup = np.full(nb_p * nb_p * nb_p, -1, dtype=np.int32)
    p_lookup[p_keys] = np.arange(n_p_tot, dtype=np.int32)

    c_par_coords = child_coords >> 1
    c_par_keys = (
        (c_par_coords[:, 0] * nb_p + c_par_coords[:, 1]) * nb_p + c_par_coords[:, 2]
    ).astype(np.int64)
    child_parents = p_lookup[c_par_keys]

    # Exact octant flip convention matching ExpM2LFarFieldEngine._get_hierarchy_plan:
    # bit a = 0 means +0.25 (odd coord), bit a = 1 means -0.25 (even coord).
    child_octs = (
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(np.int32)

    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    if n_par == 0:
        return None

    c_local = np.arange(n_ch, dtype=np.int32)
    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = dt.type(1.0)
    p_local = np.ascontiguousarray(uniq_parents, dtype=np.int32)

    b_child = float(root_extent) * (0.5**child_level)
    n_sh = (int(order) + 1) ** 2
    if use_rsr:
        rsr_ops = build_exp_rsr_m2m_operators(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.zeros((1, 1), dtype=dt)
        t_l2l_val_h = np.zeros((1, 1, 1), dtype=dt)
        t_l2l_row_h = np.zeros((1, 1, 1), dtype=np.int32)
    else:
        rsr_ops = None
        t_m2m_raw = build_octant_m2m_matrix(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.ascontiguousarray(t_m2m_raw.T, dtype=dt)
        sh_pars = _sh_mode_parities(int(order))
        par_groups = [
            np.flatnonzero(sh_pars == kp).astype(np.int32) for kp in range(8)
        ]
        k_par_max = max(int(g.size) for g in par_groups)
        t_l2l_val_h = np.zeros((8, k_par_max, n_sh), dtype=dt)
        t_l2l_row_h = np.zeros((8, k_par_max, n_sh), dtype=np.int32)
        for mu in range(n_sh):
            p_mu = int(sh_pars[mu])
            for k in range(8):
                rows = par_groups[k ^ p_mu]
                nr = int(rows.size)
                if nr > 0:
                    t_l2l_val_h[k, :nr, mu] = t_m2m_raw[rows, mu].astype(
                        dt, copy=False
                    )
                    t_l2l_row_h[k, :nr, mu] = rows

    return _HostHierarchyPlan(
        parent_level=parent_level,
        child_level=child_level,
        n_parents=n_par,
        n_active_children=n_ch,
        child_ids_dev=c_ids,
        child_valid_dev=c_val,
        parent_local_ids_dev=p_local,
        active_child_parent_dev=np.ascontiguousarray(inv_p, dtype=np.int32),
        active_child_oct_dev=np.ascontiguousarray(child_octs, dtype=np.int32),
        active_child_dst_dev=c_local,
        t_m2m_dev=t_m2m_h,
        t_l2l_val_dev=np.ascontiguousarray(t_l2l_val_h),
        t_l2l_row_dev=np.ascontiguousarray(t_l2l_row_h),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_ops,
    )


class _PureHostExpM2LHierarchy:
    """Pure-host native-C 6-cone ExpM2L upward/M2L/downward executor.

    Drives :mod:`volumential.fmm._exp_m2l_native_c` directly on NumPy buffers
    with zero PyOpenCL context creation and zero ``boxtree`` overhead.
    """

    def __init__(
        self,
        leaf_coords: np.ndarray,
        *,
        level: int,
        root_extent: float,
        kernel: FastKernelKind,
        kappa: float,
        tol: float,
        order: int | None = None,
        precision: str = "auto",
        precision_policy: PrecisionPolicy | None = None,
        use_merge_shift: bool = True,
        m2m_mode: str = "auto",
        calls: SolverCalls | None = None,
    ) -> None:
        self.level = int(level)
        self.nlevels = self.level + 1
        self.root_extent = float(root_extent)
        self.kernel: FastKernelKind = kernel
        self.kappa = float(kappa)
        self.tol = float(tol)

        policy = (
            DEFAULT_PRECISION_POLICY
            if precision_policy is None
            else precision_policy
        )
        self.precision_report = resolve_precision(
            precision,
            eps=float(tol),
            has_fp16=True,
            dtype=np.dtype(np.float64),
            is_complex=False,
            policy=policy,
        )
        self.use_fp16_e2e = self.precision_report.resolved in (
            "fp16",
            "mixed",
        ) or precision in ("fp16_mixed", "fp16", "mixed")
        if self.precision_report.resolved == "fp64" and not self.use_fp16_e2e:
            self.work_dtype = np.dtype(np.float64)
        else:
            self.work_dtype = np.dtype(np.float32)

        max_kappa_b = (
            self.kappa * self.root_extent * (0.5 ** min(2, max(0, self.level)))
        )
        self.order = (
            select_exp_m2l_order(self.tol, kappa_b=max_kappa_b)
            if order is None
            else int(order)
        )
        self.n_sh = (self.order + 1) ** 2
        self.m2m_mode = resolve_exp_m2m_mode(
            m2m_mode,
            self.order,
            backend="loopty-c",
            device=None,
            dtype=self.work_dtype,
            kappa=self.kappa,
        )
        self.use_rsr = self.m2m_mode == "rotate_shift_rotate"
        self._wh_signs = np.ascontiguousarray(
            _walsh_hadamard_8(), dtype=self.work_dtype
        )
        if not self.use_rsr:
            sh_pars = _sh_mode_parities(self.order)
            self._par_xor = np.ascontiguousarray(
                np.bitwise_xor(sh_pars[:, None], sh_pars[None, :]), dtype=np.int32
            )
        else:
            self._par_xor = np.zeros((1, 1), dtype=np.int32)

        # Arrays and bound calls that stay from one solve to the next.
        self._solver_calls = SolverCalls() if calls is None else calls
        self._scratch = self._solver_calls.scratch

        # Build per-level active integer coordinates from leaves upward to level 2
        self.coords_by_level: dict[int, np.ndarray] = {}
        cur = np.ascontiguousarray(leaf_coords, dtype=np.int64)
        self.coords_by_level[self.level] = cur
        for lev in range(self.level - 1, 1, -1):
            nb_l = 1 << lev
            p_c = cur >> 1
            keys = ((p_c[:, 0] * nb_l + p_c[:, 1]) * nb_l + p_c[:, 2]).astype(
                np.int64
            )
            uniq = np.unique(keys)
            pz = uniq % nb_l
            rem = uniq // nb_l
            py = rem % nb_l
            px = rem // nb_l
            cur = np.ascontiguousarray(np.column_stack((px, py, pz)), dtype=np.int64)
            self.coords_by_level[lev] = cur

        # Prebuild per-level M2L plans and M2M/L2L hierarchy plans for levels >= 2
        self.m2l_plans: dict[int, _HostLevelM2LPlan] = {}
        self.hier_plans: dict[int, _HostHierarchyPlan] = {}
        for lev in range(2, self.nlevels):
            b_l = self.root_extent * (0.5**lev)
            ops = _get_host_level_m2l_ops(
                self.order, b_l, self.kappa, self.tol, self.work_dtype
            )
            self.m2l_plans[lev] = _build_host_level_m2l_plan(
                lev,
                self.coords_by_level[lev],
                1 << lev,
                ops,
                self.work_dtype,
                use_merge_shift=use_merge_shift,
            )
        for plev in range(2, self.level):
            hplan = _build_host_hierarchy_plan(
                plev,
                self.coords_by_level[plev],
                self.coords_by_level[plev + 1],
                order=self.order,
                root_extent=self.root_extent,
                kappa=self.kappa,
                work_dtype=self.work_dtype,
                use_rsr=self.use_rsr,
            )
            if hplan is not None:
                self.hier_plans[plev] = hplan

    def run_m2m_m2l_l2l(
        self,
        leaf_mpoles: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float]:
        """Run upward M2M, 6-cone M2L, and downward L2L, returning leaf locals.

        Returns
        -------
        tuple[np.ndarray, float, float, float]
            ``(leaf_locals, t_m2m_s, t_m2l_s, t_l2l_s)``. Inside a solve of the
            owner, the next call writes to the same ``leaf_locals`` again.
        """
        dt = self.work_dtype
        if self.level < 2:
            return np.zeros_like(leaf_mpoles, dtype=dt), 0.0, 0.0, 0.0
        calls = self._solver_calls
        if calls.enabled and not calls.active:
            with calls.solving():
                leaf_locals, *times = self.run_m2m_m2l_l2l(leaf_mpoles)
                return calls.release(leaf_locals), *times

        shapes = {
            lev: (int(self.coords_by_level[lev].shape[0]), self.n_sh)
            for lev in range(2, self.nlevels)
        }
        mpoles = {
            lev: calls.zeros(f"mpole {lev}", shape, dt)
            for lev, shape in shapes.items()
            if lev < self.level
        }
        mpoles[self.level] = calls.hold(f"mpole {self.level}", leaf_mpoles, dt)
        locals_by_lev = {
            lev: calls.zeros(f"local {lev}", shape, dt)
            for lev, shape in shapes.items()
        }

        # Upward pass: M2M
        t0 = time.perf_counter()
        for plev in range(self.level - 1, 1, -1):
            hplan = self.hier_plans.get(plev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                calls.run(
                    ("m2m", plev),
                    run_exp_rsr_m2m_native_c,
                    None,
                    hplan,
                    mpoles[plev + 1],
                    mpoles[plev],
                    self._scratch,
                )
            else:
                calls.run(
                    ("m2m", plev),
                    run_exp_m2m_native_c,
                    None,
                    hplan,
                    self._wh_signs,
                    self._par_xor,
                    mpoles[plev + 1],
                    mpoles[plev],
                    self._scratch,
                )
        t_m2m = time.perf_counter() - t0

        # Far-field: 6-cone merge-and-shift ExpM2L
        t0 = time.perf_counter()
        for lev in range(2, self.nlevels):
            calls.run(
                ("m2l", lev),
                run_exp_level_m2l_native_c,
                None,
                self.m2l_plans[lev],
                mpoles[lev],
                locals_by_lev[lev],
                use_fp16_e2e=self.use_fp16_e2e,
                scratch_pool=self._scratch,
            )
        t_m2l = time.perf_counter() - t0

        # Downward pass: L2L
        t0 = time.perf_counter()
        for plev in range(2, self.level):
            hplan = self.hier_plans.get(plev)
            if hplan is None:
                continue
            if hplan.use_rsr_m2m:
                calls.run(
                    ("l2l", plev),
                    run_exp_rsr_l2l_native_c,
                    None,
                    hplan,
                    locals_by_lev[plev],
                    locals_by_lev[plev + 1],
                    self._scratch,
                )
            else:
                calls.run(
                    ("l2l", plev),
                    run_exp_l2l_native_c,
                    None,
                    hplan,
                    self._wh_signs,
                    locals_by_lev[plev],
                    locals_by_lev[plev + 1],
                    self._scratch,
                )
        t_l2l = time.perf_counter() - t0

        return locals_by_lev[self.level], t_m2m, t_m2l, t_l2l


# ---------------------------------------------------------------------------
# 3. Validation, Helpers, & Exact Compiled C Direct Summation
# ---------------------------------------------------------------------------


def _validate_kernel_args(
    kernel: str,
    kappa: float,
    normalization: str = "green",
) -> tuple[FastKernelKind, float, KernelNormalization, float]:
    """Validate kernel, screening parameter, and normalization scale."""
    knl = str(kernel).lower().strip()
    if knl not in ("laplace", "yukawa"):
        raise ValueError(
            f"unsupported kernel={kernel!r}; expected 'laplace' or 'yukawa'"
        )
    kap = float(kappa)
    if not math.isfinite(kap) or kap < 0.0:
        raise ValueError(f"kappa must be finite and >= 0, got {kappa!r}")
    if knl == "laplace":
        if kap != 0.0:
            raise ValueError(f"laplace kernel requires kappa=0.0, got {kappa!r}")
    elif kap <= 0.0:
        raise ValueError(f"yukawa kernel requires kappa > 0, got {kappa!r}")

    norm = str(normalization).lower().strip()
    if norm == "green":
        scale = _INV_4PI
    elif norm == "raw":
        scale = 1.0
    else:
        raise ValueError(
            f"unsupported normalization={normalization!r}; expected 'green' or 'raw'"
        )
    return (
        "laplace" if knl == "laplace" else "yukawa",
        kap,
        "green" if norm == "green" else "raw",
        scale,
    )


def _normalize_points_3d(
    sources: np.ndarray,
    *,
    points_layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Accept ``(3, N)`` or ``(N, 3)`` points and return SoA ``(x, y, z, n)``.

    Parameters
    ----------
    sources:
        2D array of 3D point coordinates.
    points_layout:
        ``"auto"`` (default: treats ``(3, N)`` with ``N != 3`` as coordinate-first
        and ``(N, 3)`` including ``(3, 3)`` as point-first), ``"3xN"``
        (coordinate-first), or ``"Nx3"`` (point-first).
    """
    layout = str(points_layout)
    if layout not in ("auto", "3xN", "Nx3"):
        raise ValueError(
            f"unsupported points_layout={points_layout!r}; "
            "expected 'auto', '3xN', or 'Nx3'"
        )
    arr = np.asarray(sources, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"sources must have shape (3, N) or (N, 3), got {arr.shape!r}"
        )
    if layout == "3xN":
        if arr.shape[0] != 3:
            raise ValueError(
                f"points_layout='3xN' requires shape (3, N), got {arr.shape!r}"
            )
        use_3xn = True
    elif layout == "Nx3":
        if arr.shape[1] != 3:
            raise ValueError(
                f"points_layout='Nx3' requires shape (N, 3), got {arr.shape!r}"
            )
        use_3xn = False
    else:
        if arr.shape[0] != 3 and arr.shape[1] != 3:
            raise ValueError(
                f"sources must have shape (3, N) or (N, 3), got {arr.shape!r}"
            )
        use_3xn = arr.shape[0] == 3 and arr.shape[1] != 3

    if use_3xn:
        x = np.ascontiguousarray(arr[0], dtype=np.float64)
        y = np.ascontiguousarray(arr[1], dtype=np.float64)
        z = np.ascontiguousarray(arr[2], dtype=np.float64)
    else:
        x = np.ascontiguousarray(arr[:, 0], dtype=np.float64)
        y = np.ascontiguousarray(arr[:, 1], dtype=np.float64)
        z = np.ascontiguousarray(arr[:, 2], dtype=np.float64)
    return x, y, z, int(x.size)


def direct_sum_3d(
    sources: np.ndarray,
    charges: np.ndarray,
    *,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    normalization: KernelNormalization = "green",
    target_indices: np.ndarray | None = None,
    points_layout: PointsLayout = "auto",
) -> np.ndarray:
    """Evaluate exact :math:`O(N^2)` 3D Laplace or Yukawa point sums in C99/OpenMP.

    Parameters
    ----------
    sources:
        Point coordinates of shape ``(3, N)`` or ``(N, 3)``.
    charges:
        Scalar source strengths of shape ``(N,)``.
    kernel:
        ``"laplace"`` or ``"yukawa"``.
    kappa:
        Yukawa screening parameter (``0.0`` for Laplace, ``> 0`` for Yukawa).
    normalization:
        ``"green"`` for :math:`1/(4\\pi r)` / :math:`e^{-\\kappa r}/(4\\pi r)`,
        or ``"raw"`` for :math:`1/r` / :math:`e^{-\\kappa r}/r`.
    target_indices:
        Optional 1D integer index subset at which to evaluate the exact sum.
    points_layout:
        Explicit coordinate layout (``"auto"``, ``"3xN"``, or ``"Nx3"``). Use
        ``"3xN"`` or ``"Nx3"`` to disambiguate ``(3, 3)`` inputs.

    Returns
    -------
    numpy.ndarray
        Potentials of shape ``(N,)`` (or ``(len(target_indices),)``).
    """
    knl, kap, _, scale = _validate_kernel_args(kernel, kappa, normalization)
    sx, sy, sz, n = _normalize_points_3d(sources, points_layout=points_layout)
    sq = np.ascontiguousarray(charges, dtype=np.float64)
    if sq.ndim != 1 or sq.size != n:
        raise ValueError(f"charges must have shape ({n},), got {sq.shape!r}")
    if n == 0:
        return np.empty(0, dtype=np.float64)

    lib = _get_fast_native_clib()
    if target_indices is None:
        n_tgt = n
        idx_ptr: Any = None
    else:
        t_idx = np.ascontiguousarray(target_indices, dtype=np.int64)
        if t_idx.ndim != 1:
            raise ValueError(f"target_indices must be 1D, got shape {t_idx.shape!r}")
        if t_idx.size > 0 and (int(t_idx.min()) < 0 or int(t_idx.max()) >= n):
            raise IndexError("target_indices out of range [0, N)")
        n_tgt = int(t_idx.size)
        idx_ptr = _i64p(t_idx)

    out = np.empty(n_tgt, dtype=np.float64)
    lib.fast_direct_eval_3d(
        n,
        n_tgt,
        _dp(sx),
        _dp(sy),
        _dp(sz),
        _dp(sq),
        idx_ptr,
        1 if knl == "yukawa" else 0,
        kap,
        scale,
        _dp(out),
    )
    return out


# ---------------------------------------------------------------------------
# 4. Mode 1: FastNativePointFMM (Compiled C99/OpenMP P2P + Native-C ExpM2L)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastNativePointFMMConfig:
    """Configuration for :class:`FastNativePointFMM`."""

    kernel: FastKernelKind = "laplace"
    kappa: float = 0.0
    tol: float = 1.0e-9
    order: int | None = None
    normalization: KernelNormalization = "green"
    level: int | None = None
    max_leaf_size: int | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    use_merge_shift: bool = True
    m2m_mode: str = "auto"
    points_layout: PointsLayout = "auto"


@dataclass(frozen=True)
class FastNativePointFMMTiming:
    """End-to-end timing breakdown (seconds) for :class:`FastNativePointFMM`."""

    tree_setup_s: float
    near_field_s: float
    far_field_s: float
    p2m_s: float
    m2m_s: float
    m2l_s: float
    l2l_s: float
    l2p_s: float
    reorder_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        """Return timing breakdown as a plain ``dict[str, float]``."""
        return {
            "tree_setup_s": float(self.tree_setup_s),
            "near_field_s": float(self.near_field_s),
            "far_field_s": float(self.far_field_s),
            "p2m_s": float(self.p2m_s),
            "m2m_s": float(self.m2m_s),
            "m2l_s": float(self.m2l_s),
            "l2l_s": float(self.l2l_s),
            "l2p_s": float(self.l2p_s),
            "reorder_s": float(self.reorder_s),
            "total_s": float(self.total_s),
        }


def _select_point_fmm_order(tol: float, *, kappa_b: float = 0.0) -> int:
    """Select spherical-harmonic order *p* for scattered 3D point clouds.

    Scattered points can reach box corners ``(±0.5, ±0.5, ±0.5)`` (radius
    :math:`\\sqrt{3}/2`), requiring a slightly tighter convergence factor than
    interior Gauss--Legendre volume nodes so relative :math:`L^2` error stays
    below *tol* across ``1e-3 .. 1e-12``.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    base_p = math.ceil(math.log(1.3 * tol_f) / math.log(0.405))
    extra = math.ceil(0.35 * max(0.0, float(kappa_b)))
    return max(4, min(34, base_p + extra))


def _select_point_fmm_level(
    n_points: int,
    *,
    kernel: FastKernelKind,
    tol: float,
    order: int | None,
    max_leaf_size: int | None,
) -> int:
    """Select balanced uniform octree depth *L* minimizing near + far time."""
    if n_points <= 1024:
        return 0
    if max_leaf_size is not None:
        target_leaf = max(8, int(max_leaf_size))
    else:
        # Balance O(N * s) AVX2 Newton-3rd-law P2P vs O(N/s * p^3) ExpM2L.
        eff_p = _select_point_fmm_order(float(tol)) if order is None else int(order)
        if kernel == "yukawa":
            target_leaf = max(48, min(180, round(0.55 * eff_p * eff_p)))
        else:
            target_leaf = max(56, min(220, round(0.65 * eff_p * eff_p)))
    est_boxes = max(1.0, float(n_points) / float(target_leaf))
    lev = round(math.log2(est_boxes) / 3.0)
    return max(2, min(6, lev))


class FastNativePointFMM:
    """End-to-end compiled C99/OpenMP List-1 P2P + native-C ExpM2L 3D point FMM.

    Evaluates 3D Laplace or Yukawa point potentials

    .. math::

        u(\\mathbf{x}_i) = \\sum_{j \\ne i} G(\\mathbf{x}_i - \\mathbf{x}_j) q_j

    directly on host memory with zero PyOpenCL context creation, zero
    ``boxtree`` overhead, and zero external C glue.
    """

    def __init__(
        self,
        sources: np.ndarray,
        config: FastNativePointFMMConfig | None = None,
        *,
        kernel: FastKernelKind | None = None,
        kappa: float | None = None,
        tol: float | None = None,
        order: int | None = None,
        normalization: KernelNormalization | None = None,
        level: int | None = None,
        max_leaf_size: int | None = None,
        precision: str | None = None,
        use_merge_shift: bool | None = None,
        m2m_mode: str | None = None,
        points_layout: PointsLayout | None = None,
    ) -> None:
        """Build the SoA octree and pure-host native-C ExpM2L far-field plan."""
        base = FastNativePointFMMConfig() if config is None else config
        eff_kernel = base.kernel if kernel is None else kernel
        eff_kappa = base.kappa if kappa is None else kappa
        eff_tol = base.tol if tol is None else float(tol)
        eff_order = base.order if order is None else order
        eff_norm = base.normalization if normalization is None else normalization
        eff_level = base.level if level is None else level
        eff_mls = base.max_leaf_size if max_leaf_size is None else max_leaf_size
        eff_prec = base.precision if precision is None else precision
        eff_ms = base.use_merge_shift if use_merge_shift is None else use_merge_shift
        eff_m2m = base.m2m_mode if m2m_mode is None else m2m_mode
        eff_layout = base.points_layout if points_layout is None else points_layout

        knl, kap, norm, scale = _validate_kernel_args(
            eff_kernel, eff_kappa, eff_norm
        )
        self.config = FastNativePointFMMConfig(
            kernel=knl,
            kappa=kap,
            tol=float(eff_tol),
            order=eff_order,
            normalization=norm,
            level=eff_level,
            max_leaf_size=eff_mls,
            precision=eff_prec,
            precision_policy=base.precision_policy,
            use_merge_shift=bool(eff_ms),
            m2m_mode=eff_m2m,
            points_layout=eff_layout,
        )
        self.kernel: FastKernelKind = knl
        self.kappa: float = kap
        self.normalization: KernelNormalization = norm
        self._near_scale: float = scale
        self._far_scale: float = 1.0 if norm == "green" else _FOUR_PI
        self._eval_lock = threading.Lock()

        t0 = time.perf_counter()
        x_in, y_in, z_in, n = _normalize_points_3d(
            sources, points_layout=eff_layout
        )
        self.n_points: int = n
        self._lib = _get_fast_native_clib()
        self.last_timing: FastNativePointFMMTiming | None = None

        if n == 0:
            self.level = 0
            self.nb = 1
            self.n_leaves = 0
            self.root_origin = np.zeros(3, dtype=np.float64)
            self.root_extent = 1.0
            self.order = 0
            self._hierarchy: _PureHostExpM2LHierarchy | None = None
            self.setup_time_s = time.perf_counter() - t0
            return

        # Cubic bounding box with margin so all points lie strictly inside.
        xmin, xmax = float(x_in.min()), float(x_in.max())
        ymin, ymax = float(y_in.min()), float(y_in.max())
        zmin, zmax = float(z_in.min()), float(z_in.max())
        span = max(xmax - xmin, ymax - ymin, zmax - zmin)
        if span <= 0.0:
            span = 1.0
        pad = 1.0e-6 * span
        extent = span + 2.0 * pad
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        cz = 0.5 * (zmin + zmax)
        ox, oy, oz = cx - 0.5 * extent, cy - 0.5 * extent, cz - 0.5 * extent
        self.root_origin = np.array([ox, oy, oz], dtype=np.float64)
        self.root_extent = float(extent)

        lev = (
            _select_point_fmm_level(
                n,
                kernel=knl,
                tol=self.config.tol,
                order=eff_order,
                max_leaf_size=eff_mls,
            )
            if eff_level is None
            else int(eff_level)
        )
        if lev < 0 or lev > 7:
            raise ValueError(f"level must be in [0, 7], got {lev!r}")
        self.level: int = lev
        self.nb: int = 1 << lev
        nb = self.nb
        n_cells = nb * nb * nb

        # Compiled C99 O(N) counting sort into SoA box-ordered arrays
        cell_of_pt = np.empty(n, dtype=np.int32)
        cell_starts = np.empty(n_cells + 1, dtype=np.int32)
        self._perm = np.empty(n, dtype=np.int32)
        self._inv_perm = np.empty(n, dtype=np.int32)
        self._x_soa = np.empty(n, dtype=np.float64)
        self._y_soa = np.empty(n, dtype=np.float64)
        self._z_soa = np.empty(n, dtype=np.float64)

        rc_bin = int(
            self._lib.fast_octree_bin_and_reorder(
                n,
                _dp(x_in),
                _dp(y_in),
                _dp(z_in),
                ox,
                oy,
                oz,
                float(nb) / extent,
                nb,
                _i32p(cell_of_pt),
                _i32p(cell_starts),
                _i32p(self._perm),
                _i32p(self._inv_perm),
                _dp(self._x_soa),
                _dp(self._y_soa),
                _dp(self._z_soa),
            )
        )
        if rc_bin != 0:
            raise MemoryError(
                f"fast_octree_bin_and_reorder failed allocating {n_cells} counts"
            )

        # Compact non-empty leaf boxes
        cell_counts = np.diff(cell_starts)
        nonempty_cells = np.flatnonzero(cell_counts > 0).astype(np.int32)
        n_leaves = int(nonempty_cells.size)
        self.n_leaves: int = n_leaves

        self._cell_to_leaf = np.full(n_cells, -1, dtype=np.int32)
        self._cell_to_leaf[nonempty_cells] = np.arange(n_leaves, dtype=np.int32)

        self._leaf_starts = np.empty(n_leaves + 1, dtype=np.int32)
        self._leaf_starts[:n_leaves] = cell_starts[nonempty_cells]
        self._leaf_starts[n_leaves] = n
        self._leaf_starts_i64 = np.ascontiguousarray(
            self._leaf_starts[:-1], dtype=np.int64
        )
        self._leaf_ends_i64 = np.ascontiguousarray(
            self._leaf_starts[1:], dtype=np.int64
        )

        iz = nonempty_cells % nb
        rem = nonempty_cells // nb
        iy = rem % nb
        ix = rem // nb
        self._leaf_ix = np.ascontiguousarray(ix, dtype=np.int32)
        self._leaf_iy = np.ascontiguousarray(iy, dtype=np.int32)
        self._leaf_iz = np.ascontiguousarray(iz, dtype=np.int32)
        self._leaf_coords = np.ascontiguousarray(
            np.column_stack((ix, iy, iz)), dtype=np.int64
        )
        self._box_extent = extent / float(nb)
        self._leaf_cx = np.ascontiguousarray(
            ox + (ix.astype(np.float64) + 0.5) * self._box_extent, dtype=np.float64
        )
        self._leaf_cy = np.ascontiguousarray(
            oy + (iy.astype(np.float64) + 0.5) * self._box_extent, dtype=np.float64
        )
        self._leaf_cz = np.ascontiguousarray(
            oz + (iz.astype(np.float64) + 0.5) * self._box_extent, dtype=np.float64
        )

        if lev >= 2:
            max_kappa_b = kap * extent * (0.5 ** min(2, lev))
            resolved_order = (
                _select_point_fmm_order(self.config.tol, kappa_b=max_kappa_b)
                if eff_order is None
                else int(eff_order)
            )
            self._hierarchy = _PureHostExpM2LHierarchy(
                self._leaf_coords,
                level=lev,
                root_extent=extent,
                kernel=knl,
                kappa=kap,
                tol=self.config.tol,
                order=resolved_order,
                precision=self.config.precision,
                precision_policy=self.config.precision_policy,
                use_merge_shift=self.config.use_merge_shift,
                m2m_mode=self.config.m2m_mode,
            )
            self.order: int = self._hierarchy.order
            a_nm, b_nm, _, sec_c, sub_c = laplace_3d_recurrence_tables(self.order)
            self._a_nm = np.ascontiguousarray(a_nm, dtype=np.float64)
            self._b_nm = np.ascontiguousarray(b_nm, dtype=np.float64)
            self._sec_c = np.ascontiguousarray(sec_c, dtype=np.float64)
            self._sub_c = np.ascontiguousarray(sub_c, dtype=np.float64)
        else:
            self._hierarchy = None
            self.order = 0
            self._a_nm = np.empty(0, dtype=np.float64)
            self._b_nm = np.empty(0, dtype=np.float64)
            self._sec_c = np.empty(0, dtype=np.float64)
            self._sub_c = np.empty(0, dtype=np.float64)

        self.setup_time_s: float = time.perf_counter() - t0

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        include_near: bool = True,
        include_far: bool = True,
        timing_data: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Evaluate the 3D point potential for *charges* in input point order."""
        q_in = np.ascontiguousarray(charges, dtype=np.float64)
        if q_in.ndim != 1 or q_in.size != self.n_points:
            raise ValueError(
                f"charges must have shape ({self.n_points},), got {q_in.shape!r}"
            )
        if self.n_points == 0:
            return np.empty(0, dtype=np.float64)

        with self._eval_lock:
            t_total0 = time.perf_counter()
            t_reorder0 = time.perf_counter()
            q_soa = np.ascontiguousarray(q_in[self._perm], dtype=np.float64)
            t_reorder = time.perf_counter() - t_reorder0

            u_near = np.zeros(self.n_points, dtype=np.float64)
            t_near = 0.0
            if include_near:
                t0 = time.perf_counter()
                if self.kernel == "laplace":
                    self._lib.fast_p2p_list1_laplace(
                        self.n_points,
                        self.n_leaves,
                        self.nb,
                        _i32p(self._cell_to_leaf),
                        _i32p(self._leaf_starts),
                        _i32p(self._leaf_ix),
                        _i32p(self._leaf_iy),
                        _i32p(self._leaf_iz),
                        _dp(self._x_soa),
                        _dp(self._y_soa),
                        _dp(self._z_soa),
                        _dp(q_soa),
                        self._near_scale,
                        _dp(u_near),
                    )
                else:
                    self._lib.fast_p2p_list1_yukawa(
                        self.n_points,
                        self.n_leaves,
                        self.nb,
                        _i32p(self._cell_to_leaf),
                        _i32p(self._leaf_starts),
                        _i32p(self._leaf_ix),
                        _i32p(self._leaf_iy),
                        _i32p(self._leaf_iz),
                        _dp(self._x_soa),
                        _dp(self._y_soa),
                        _dp(self._z_soa),
                        _dp(q_soa),
                        self.kappa,
                        self._near_scale,
                        _dp(u_near),
                    )
                t_near = time.perf_counter() - t0

            t_p2m = t_m2m = t_m2l = t_l2l = t_l2p = 0.0
            u_far: np.ndarray | None = None
            if include_far and self._hierarchy is not None:
                n_sh = (self.order + 1) ** 2
                inv_b = 1.0 / self._box_extent
                w_dt = self._hierarchy.work_dtype

                # Scale-normalize charges when using narrowed-exponent far-field
                # (FP32/FP16) or extreme FP64 magnitudes to prevent overflow.
                q_max = float(np.max(np.abs(q_soa)))
                if not math.isfinite(q_max):
                    raise ValueError("charges contain non-finite values")
                if q_max == 0.0:
                    u_far = np.zeros(self.n_points, dtype=np.float64)
                else:
                    need_q_scale = (
                        w_dt != np.dtype(np.float64)
                        or q_max > 1.0e100
                        or q_max < 1.0e-100
                    )
                    q_scale = q_max if need_q_scale else 1.0
                    q_for_p2m = (
                        np.ascontiguousarray(q_soa / q_scale, dtype=np.float64)
                        if need_q_scale
                        else q_soa
                    )

                    t0 = time.perf_counter()
                    leaf_mpoles_f64 = np.empty(
                        (self.n_leaves, n_sh), dtype=np.float64
                    )
                    rc_p2m = int(
                        self._lib.fast_p2m_schmidt_3d(
                            self.n_leaves,
                            self.order,
                            inv_b,
                            self.kappa,
                            _i32p(self._leaf_starts),
                            _dp(self._leaf_cx),
                            _dp(self._leaf_cy),
                            _dp(self._leaf_cz),
                            _dp(self._x_soa),
                            _dp(self._y_soa),
                            _dp(self._z_soa),
                            _dp(q_for_p2m),
                            _dp(self._a_nm),
                            _dp(self._b_nm),
                            _dp(self._sec_c),
                            _dp(self._sub_c),
                            _dp(leaf_mpoles_f64),
                        )
                    )
                    if rc_p2m != 0:
                        raise MemoryError(
                            "fast_p2m_schmidt_3d failed to allocate scratch memory"
                        )
                    t_p2m = time.perf_counter() - t0

                    mp_scale = 1.0
                    if w_dt != np.dtype(np.float64):
                        mp_max = float(np.max(np.abs(leaf_mpoles_f64)))
                        if not math.isfinite(mp_max):
                            raise OverflowError(
                                "multipole coefficients overflowed FP64"
                            )
                        if mp_max > 0.0:
                            mp_scale = mp_max
                            leaf_mpoles_f64 /= mp_scale

                    leaf_locals, t_m2m, t_m2l, t_l2l = (
                        self._hierarchy.run_m2m_m2l_l2l(leaf_mpoles_f64)
                    )
                    leaf_locals_f64 = np.ascontiguousarray(
                        leaf_locals, dtype=np.float64
                    )

                    t0 = time.perf_counter()
                    u_far = np.empty(self.n_points, dtype=np.float64)
                    rc_l2p = int(
                        self._lib.fast_l2p_schmidt_3d(
                            self.n_leaves,
                            self.order,
                            inv_b,
                            self.kappa,
                            _i32p(self._leaf_starts),
                            _dp(self._leaf_cx),
                            _dp(self._leaf_cy),
                            _dp(self._leaf_cz),
                            _dp(self._x_soa),
                            _dp(self._y_soa),
                            _dp(self._z_soa),
                            _dp(leaf_locals_f64),
                            _dp(self._a_nm),
                            _dp(self._b_nm),
                            _dp(self._sec_c),
                            _dp(self._sub_c),
                            _dp(u_far),
                        )
                    )
                    if rc_l2p != 0:
                        raise MemoryError(
                            "fast_l2p_schmidt_3d failed to allocate scratch memory"
                        )
                    t_l2p = time.perf_counter() - t0
                    if mp_scale != 1.0:
                        u_far *= mp_scale
                    if q_scale != 1.0:
                        u_far *= q_scale
                    if self._far_scale != 1.0:
                        u_far *= self._far_scale

            t_reorder1 = time.perf_counter()
            u_soa = u_near + u_far if u_far is not None else u_near
            u_out = np.ascontiguousarray(u_soa[self._inv_perm], dtype=np.float64)
            t_reorder += time.perf_counter() - t_reorder1

            t_far = t_p2m + t_m2m + t_m2l + t_l2l + t_l2p
            t_total = time.perf_counter() - t_total0
            timing = FastNativePointFMMTiming(
                tree_setup_s=self.setup_time_s,
                near_field_s=t_near,
                far_field_s=t_far,
                p2m_s=t_p2m,
                m2m_s=t_m2m,
                m2l_s=t_m2l,
                l2l_s=t_l2l,
                l2p_s=t_l2p,
                reorder_s=t_reorder,
                total_s=t_total,
            )
            self.last_timing = timing
            if timing_data is not None:
                timing_data.update(timing.to_dict())
            return u_out

    def evaluate_direct(
        self,
        charges: np.ndarray,
        target_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate exact C99/OpenMP direct summation for verification."""
        q_in = np.ascontiguousarray(charges, dtype=np.float64)
        if q_in.ndim != 1 or q_in.size != self.n_points:
            raise ValueError(
                f"charges must have shape ({self.n_points},), got {q_in.shape!r}"
            )
        if self.n_points == 0:
            return np.empty(0, dtype=np.float64)
        q_soa = np.ascontiguousarray(q_in[self._perm], dtype=np.float64)
        if target_indices is None:
            out_soa = np.empty(self.n_points, dtype=np.float64)
            self._lib.fast_direct_eval_3d(
                self.n_points,
                self.n_points,
                _dp(self._x_soa),
                _dp(self._y_soa),
                _dp(self._z_soa),
                _dp(q_soa),
                None,
                1 if self.kernel == "yukawa" else 0,
                self.kappa,
                self._near_scale,
                _dp(out_soa),
            )
            return np.ascontiguousarray(out_soa[self._inv_perm], dtype=np.float64)

        t_in = np.ascontiguousarray(target_indices, dtype=np.int64)
        if t_in.size > 0 and (
            int(t_in.min()) < 0 or int(t_in.max()) >= self.n_points
        ):
            raise IndexError("target_indices out of range [0, N)")
        t_soa = np.ascontiguousarray(self._inv_perm[t_in], dtype=np.int64)
        out = np.empty(int(t_soa.size), dtype=np.float64)
        self._lib.fast_direct_eval_3d(
            self.n_points,
            int(t_soa.size),
            _dp(self._x_soa),
            _dp(self._y_soa),
            _dp(self._z_soa),
            _dp(q_soa),
            _i64p(t_soa),
            1 if self.kernel == "yukawa" else 0,
            self.kappa,
            self._near_scale,
            _dp(out),
        )
        return out


def make_fast_native_point_fmm(
    sources: np.ndarray,
    *,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    tol: float = 1.0e-9,
    order: int | None = None,
    normalization: KernelNormalization = "green",
    level: int | None = None,
    max_leaf_size: int | None = None,
    precision: str = "auto",
    use_merge_shift: bool = True,
    m2m_mode: str = "auto",
    points_layout: PointsLayout = "auto",
) -> FastNativePointFMM:
    """Factory creating a reusable :class:`FastNativePointFMM` instance."""
    return FastNativePointFMM(
        sources,
        kernel=kernel,
        kappa=kappa,
        tol=tol,
        order=order,
        normalization=normalization,
        level=level,
        max_leaf_size=max_leaf_size,
        precision=precision,
        use_merge_shift=use_merge_shift,
        m2m_mode=m2m_mode,
        points_layout=points_layout,
    )


def fast_native_point_fmm(
    sources: np.ndarray,
    charges: np.ndarray,
    *,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    tol: float = 1.0e-9,
    order: int | None = None,
    normalization: KernelNormalization = "green",
    level: int | None = None,
    max_leaf_size: int | None = None,
    precision: str = "auto",
    use_merge_shift: bool = True,
    m2m_mode: str = "auto",
    points_layout: PointsLayout = "auto",
    timing_data: dict[str, float] | None = None,
) -> np.ndarray:
    """One-shot 3D Laplace or Yukawa point sum via :class:`FastNativePointFMM`."""
    solver = FastNativePointFMM(
        sources,
        kernel=kernel,
        kappa=kappa,
        tol=tol,
        order=order,
        normalization=normalization,
        level=level,
        max_leaf_size=max_leaf_size,
        precision=precision,
        use_merge_shift=use_merge_shift,
        m2m_mode=m2m_mode,
        points_layout=points_layout,
    )
    return solver.evaluate(charges, timing_data=timing_data)


# ---------------------------------------------------------------------------
# 5. Mode 2: FastNativeVolumeFMM (Factored O(q^4) List-1 + Native-C ExpM2L)
# ---------------------------------------------------------------------------


def clear_fast_native_volume_table_cache() -> None:
    """Clear the in-memory cache of near-field tables of uniform grids."""
    clear_near_field_cache()


#: Near-field methods by ``(factoring_mode, folded)``.
_METHOD_OF_TABLE: dict[tuple[FactoringMode, bool], NearFieldMethod] = {
    ("pde_conforming", True): "folded_pde",
    ("pde_conforming", False): "pde",
    ("exact_orbit", True): "folded_svd",
    ("exact_orbit", False): "svd",
}


def _openmp_threads() -> int:
    """Return the number of threads that OpenMP will use, as far as is known."""
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        return int(first)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _resolve_uniform_near_field(
    *,
    near_field: NearFieldOption,
    factoring_mode: FactoringMode | None,
    list1_fold: List1Fold,
    density: DensityKind,
    quad_order: int,
    n_boxes: int,
    kernel: FastKernelKind,
    tol: float,
    max_memory_bytes: int | None,
) -> NearFieldChoice:
    """Combine the option ``near_field`` with the two older options.

    ``factoring_mode`` and ``list1_fold`` each fix one half of a table method.
    With ``near_field="auto"`` they are kept; with a named method they must agree.
    """
    requested = validate_near_field(near_field)
    if factoring_mode not in (None, "pde_conforming", "exact_orbit"):
        raise ValueError(
            "factoring_mode must be 'pde_conforming', 'exact_orbit' or None, "
            f"got {factoring_mode!r}"
        )

    def choose(method: NearFieldOption) -> NearFieldChoice:
        return select_near_field_method(
            kernel,
            quad_order=quad_order,
            tol=tol,
            density=density,
            n_boxes=n_boxes,
            n_threads=_openmp_threads(),
            max_memory_bytes=max_memory_bytes,
            solver="uniform",
            near_field=method,
        )

    if factoring_mode is None and list1_fold == "auto":
        return choose(requested)
    if requested == "auto":
        mode: FactoringMode = factoring_mode or (
            "pde_conforming" if density == "resolved" else "exact_orbit"
        )
        folded = folds_uniform_grid(
            list1_fold, quad_order=quad_order, n_boxes=n_boxes
        )
        try:
            choice = choose(_METHOD_OF_TABLE[mode, folded])
        except NearFieldUnsupportedError:
            if list1_fold != "auto" or not folded:
                raise
            # The fold was not asked for, and the memory limit rules it out.
            choice = choose(_METHOD_OF_TABLE[mode, False])
        asked = [
            f"{name}={value!r}"
            for name, value in (
                ("factoring_mode", factoring_mode),
                ("list1_fold", list1_fold),
            )
            if value not in (None, "auto")
        ]
        return replace(
            choice,
            requested="auto",
            rationale=f"{choice.method!r}: {' and '.join(asked)} was given.",
            alternatives=tuple(
                replace(alt, reason="the older options were given")
                if alt.supported
                else alt
                for alt in choice.alternatives
            ),
        )
    choice = choose(requested)
    agrees = {
        (mode, folded)
        for (mode, folded), method in _METHOD_OF_TABLE.items()
        if method == requested
        and factoring_mode in (None, mode)
        and (list1_fold == "auto" or list1_fold is folded)
    }
    if not agrees:
        raise ValueError(
            f"near_field={requested!r} contradicts factoring_mode="
            f"{factoring_mode!r} and list1_fold={list1_fold!r}; leave them out"
        )
    return choice


@dataclass(frozen=True)
class FastNativeVolumeFMMConfig:
    """Configuration for :class:`FastNativeVolumeFMM`.

    :arg near_field: Near-field method, one of
        :data:`~volumential.fmm.near_field_selection.NearFieldOption` except
        ``"plain"``. ``"auto"`` takes the fastest measured one that *density* and
        *near_field_max_bytes* allow. A named method is used or refused with an
        error.
    :arg density: ``"resolved"``, or ``"any"`` for densities that the boxes do not
        resolve. ``"any"`` rules the PDE-conforming tables out.
    :arg near_field_max_bytes: Limit for the memory of the near field, held
        against an estimate before anything is built.
    :arg factoring_mode: Older option that fixes the kind of table. ``None``
        leaves it to *near_field*. ``solver.config`` keeps what was given, and
        ``solver.factoring_mode`` is the mode in use.
    :arg list1_fold: Older option that fixes whether mirrored neighbours share
        products. ``"auto"`` leaves it to *near_field*.
    """

    level: int = 3
    quad_order: int = 4
    kernel: FastKernelKind = "laplace"
    kappa: float = 0.0
    tol: float = 1.0e-9
    order: int | None = None
    domain: tuple[float, float] = (-1.0, 1.0)
    factoring_mode: FactoringMode | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    use_merge_shift: bool = True
    m2m_mode: str = "auto"
    points_layout: PointsLayout = "auto"
    use_c_list1_driver: bool = True
    use_table_cache: bool = True
    list1_fold: List1Fold = "auto"
    near_field: NearFieldOption = "auto"
    density: DensityKind = "resolved"
    near_field_max_bytes: int | None = None


@dataclass(frozen=True)
class FastNativeVolumeFMMTiming:
    """End-to-end timing breakdown (seconds) for :class:`FastNativeVolumeFMM`."""

    setup_s: float
    near_field_s: float
    far_field_s: float
    p2m_s: float
    m2m_s: float
    m2l_s: float
    l2l_s: float
    l2p_s: float
    total_s: float

    def to_dict(self) -> dict[str, float]:
        """Return timing breakdown as a plain ``dict[str, float]``."""
        return {
            "setup_s": float(self.setup_s),
            "near_field_s": float(self.near_field_s),
            "far_field_s": float(self.far_field_s),
            "p2m_s": float(self.p2m_s),
            "m2m_s": float(self.m2m_s),
            "m2l_s": float(self.m2l_s),
            "l2l_s": float(self.l2l_s),
            "l2p_s": float(self.l2p_s),
            "total_s": float(self.total_s),
        }


class FastNativeVolumeFMM:
    """End-to-end 3D volume potential FMM pairing a List-1 near field of choice
    (:mod:`volumential.fmm.near_field_selection`) with native-C 6-cone ExpM2L
    far-field.

    Solves

    .. math::

        u(\\mathbf{x}) = \\int_{[a, b]^3} G(\\mathbf{x} - \\mathbf{y})
        f(\\mathbf{y})\\,d\\mathbf{y}

    on a uniform :math:`(2^L)^3` octree with order-:math:`q` tensor-product
    Gauss--Legendre nodes (:math:`N = 8^L q^3` unknowns), with zero PyOpenCL
    and zero ``boxtree`` dependencies.
    """

    def __init__(
        self,
        config: FastNativeVolumeFMMConfig | None = None,
        *,
        level: int | None = None,
        quad_order: int | None = None,
        kernel: FastKernelKind | None = None,
        kappa: float | None = None,
        tol: float | None = None,
        order: int | None = None,
        domain: tuple[float, float] | None = None,
        factoring_mode: FactoringMode | None = None,
        precision: str | None = None,
        use_merge_shift: bool | None = None,
        m2m_mode: str | None = None,
        use_c_list1_driver: bool | None = None,
        use_table_cache: bool | None = None,
        list1_fold: List1Fold | None = None,
        near_field: NearFieldOption | None = None,
        density: DensityKind | None = None,
        near_field_max_bytes: int | None = None,
    ) -> None:
        """Initialize the 3D GL grid, the near-field table, and ExpM2L plans."""
        base = FastNativeVolumeFMMConfig() if config is None else config
        eff_level = base.level if level is None else int(level)
        eff_q = base.quad_order if quad_order is None else int(quad_order)
        eff_kernel = base.kernel if kernel is None else kernel
        eff_kappa = base.kappa if kappa is None else kappa
        eff_tol = base.tol if tol is None else float(tol)
        eff_order = base.order if order is None else order
        eff_dom = base.domain if domain is None else domain
        eff_fmode = base.factoring_mode if factoring_mode is None else factoring_mode
        eff_prec = base.precision if precision is None else precision
        eff_ms = base.use_merge_shift if use_merge_shift is None else use_merge_shift
        eff_m2m = base.m2m_mode if m2m_mode is None else m2m_mode
        eff_c_l1 = (
            base.use_c_list1_driver
            if use_c_list1_driver is None
            else bool(use_c_list1_driver)
        )
        eff_tcache = (
            base.use_table_cache
            if use_table_cache is None
            else bool(use_table_cache)
        )
        eff_fold = validate_list1_fold(
            base.list1_fold if list1_fold is None else list1_fold
        )
        eff_near = base.near_field if near_field is None else near_field
        eff_density = validate_density_kind(
            base.density if density is None else density
        )
        eff_max_bytes = (
            base.near_field_max_bytes
            if near_field_max_bytes is None
            else near_field_max_bytes
        )

        if eff_level < 1 or eff_level > 6:
            raise ValueError(f"level must be in [1, 6], got {eff_level!r}")
        if eff_q < 2:
            raise ValueError(f"quad_order must be >= 2, got {eff_q!r}")
        a_dom, b_dom = float(eff_dom[0]), float(eff_dom[1])
        if not (math.isfinite(a_dom) and math.isfinite(b_dom) and b_dom > a_dom):
            raise ValueError(f"domain must satisfy a < b, got {eff_dom!r}")

        knl, kap, _, _ = _validate_kernel_args(eff_kernel, eff_kappa, "green")
        #: The near-field method in use and why.
        self.near_field_choice: NearFieldChoice = _resolve_uniform_near_field(
            near_field=eff_near,
            factoring_mode=eff_fmode,
            list1_fold=eff_fold,
            density=eff_density,
            quad_order=eff_q,
            n_boxes=8**eff_level,
            kernel=knl,
            tol=eff_tol,
            max_memory_bytes=eff_max_bytes,
        )
        #: Whether mirrored neighbours share products (:mod:`.list1_fold`).
        self.uses_folded_list1: bool = NEAR_FIELD_REGISTRY[
            self.near_field_choice.method
        ].folded
        #: The kind of table in use, ``None`` with the sum of Gaussians.
        self.factoring_mode: FactoringMode | None = next(
            (
                mode
                for (mode, _), method in _METHOD_OF_TABLE.items()
                if method == self.near_field_choice.method
            ),
            None,
        )
        # The options stay as they were given, so that a solver built from this
        # configuration with other options chooses anew.
        self.config = FastNativeVolumeFMMConfig(
            level=eff_level,
            quad_order=eff_q,
            kernel=knl,
            kappa=kap,
            tol=eff_tol,
            order=eff_order,
            domain=(a_dom, b_dom),
            factoring_mode=eff_fmode,
            precision=eff_prec,
            precision_policy=base.precision_policy,
            use_merge_shift=bool(eff_ms),
            m2m_mode=eff_m2m,
            use_c_list1_driver=eff_c_l1,
            use_table_cache=eff_tcache,
            list1_fold=eff_fold,
            near_field=eff_near,
            density=eff_density,
            near_field_max_bytes=eff_max_bytes,
        )

        t0 = time.perf_counter()
        self.level: int = eff_level
        self.nb: int = 1 << eff_level
        self.quad_order: int = eff_q
        self.n_q: int = eff_q**3
        self.n_boxes: int = self.nb**3
        self.n_dof: int = self.n_boxes * self.n_q
        self.kernel: FastKernelKind = knl
        self.kappa: float = kap
        self.domain: tuple[float, float] = (a_dom, b_dom)
        self.root_extent: float = b_dom - a_dom
        self.box_extent: float = self.root_extent / float(self.nb)
        self._box_vol: float = self.box_extent**3
        self._lib = _get_fast_native_clib()
        # Arrays and bound calls that stay from one solve to the next.
        self._solver_calls = SolverCalls()

        # Canonical 3D Gauss-Legendre nodes on [-0.5, 0.5]^3 and box weights
        xi_1d, w_1d = leggauss(eff_q)
        xi_u = 0.5 * xi_1d
        w_u = 0.5 * w_1d
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        self._unit_pts = np.ascontiguousarray(
            np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), dtype=np.float64
        )
        self._unit_weights = np.ascontiguousarray(
            np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel(),
            dtype=np.float64,
        )
        self._box_weights = np.ascontiguousarray(
            self._unit_weights * self._box_vol,
            dtype=np.float64,
        )

        # Uniform leaf box coordinates in lexicographic (ix, iy, iz) order
        ar = np.arange(self.nb, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        self._leaf_coords = np.ascontiguousarray(
            np.column_stack((bx.ravel(), by.ravel(), bz.ravel())), dtype=np.int64
        )

        # Only the table of the chosen method is built.
        self.near_field_manager = NearFieldManager(
            eff_q,
            kernel=knl,
            kappa=kap,
            box_extent=self.box_extent,
            tol=eff_tol,
            use_cache=eff_tcache,
        )
        near_table = self.near_field_manager.get(self.near_field_choice.method)
        self._list1_scale: float = near_table.scale
        #: The factored table, ``None`` with ``near_field="sog"``.
        self.list1_table: List1FactoredTable | None = None
        #: The sum-of-Gaussians table, ``None`` with every other method.
        self.sog_table: List1SOGTable | None = None
        if isinstance(near_table.table, List1SOGTable):
            self.sog_table = near_table.table
        else:
            self.list1_table = near_table.table
            self._pack_factored_list1(near_table.table)

        # Pure-host native-C ExpM2L far-field hierarchy
        if eff_level >= 2:
            self._hierarchy: _PureHostExpM2LHierarchy | None = (
                _PureHostExpM2LHierarchy(
                    self._leaf_coords,
                    level=eff_level,
                    root_extent=self.root_extent,
                    kernel=knl,
                    kappa=kap,
                    tol=eff_tol,
                    order=eff_order,
                    precision=eff_prec,
                    precision_policy=base.precision_policy,
                    use_merge_shift=bool(eff_ms),
                    m2m_mode=eff_m2m,
                    calls=self._solver_calls,
                )
            )
            self.order: int = self._hierarchy.order
            w_dt = self._hierarchy.work_dtype
            r_mat = eval_regular_solid_harmonics(
                self.order,
                self._unit_pts[:, 0],
                self._unit_pts[:, 1],
                self._unit_pts[:, 2],
                kappa_b=self.kappa * self.box_extent,
            )  # (n_q, n_sh)
            # Fold unit GL weights into P2M (box volume applied in FP64 after L2P
            # so narrowed-exponent FP32/FP16 far-field stays O(1)).
            self._p2m_w_mat = np.ascontiguousarray(
                self._unit_weights[:, None] * r_mat, dtype=w_dt
            )
            self._l2p_mat_t = np.ascontiguousarray(r_mat.T, dtype=w_dt)
        else:
            self._hierarchy = None
            self.order = 0
            self._p2m_w_mat = np.empty((0, 0), dtype=np.float64)
            self._l2p_mat_t = np.empty((0, 0), dtype=np.float64)

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: FastNativeVolumeFMMTiming | None = None

    def _pack_factored_list1(self, table: List1FactoredTable) -> None:
        """Prepare the index tables and buffers of the unfolded C driver."""
        self._src_perm_i32: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(p, dtype=np.int32) for p in table.src_perm_gather
        )
        self._src_refl_f64: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(s, dtype=np.float64) for s in table._src_refl_signs
        )
        self._tgt_refl_f64: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(s, dtype=np.float64) for s in table._tgt_refl_signs
        )
        self._node_perm_i32: dict[tuple[int, int, int], np.ndarray] = {
            d: np.ascontiguousarray(p, dtype=np.int32)
            for d, p in table._offset_node_perm.items()
        }
        self._oct_node_idx_i32 = np.ascontiguousarray(
            table._oct_node_idx, dtype=np.int32
        )
        self._oct_par_signs_f64 = np.ascontiguousarray(
            table._oct_par_signs, dtype=np.float64
        )
        # Reused per-offset L3-friendly scratch buffers
        n_rows = 0 if self.uses_folded_list1 else self.n_boxes
        self._l1_x_buf = np.empty((n_rows, table.n_src_active), dtype=np.float64)
        self._l1_y_tmp = np.empty((n_rows, table.n_tgt_modes), dtype=np.float64)

    def near_field_report(self) -> NearFieldReport:
        """Return the near-field method in use, why, its memory and build time.

        The folded copies are made in the first solve, so their memory shows
        after it. The work arrays of the sum of Gaussians live only during an
        apply; their size is included.
        """
        if self.sog_table is not None:
            return self.near_field_manager.report(
                self.near_field_choice, work_bytes=2 * self.n_dof * 8
            )
        return self.near_field_manager.report(
            self.near_field_choice,
            work_arrays=(
                self._src_perm_i32,
                self._src_refl_f64,
                self._tgt_refl_f64,
                self._node_perm_i32,
                self._oct_node_idx_i32,
                self._oct_par_signs_f64,
                self._l1_x_buf,
                self._l1_y_tmp,
            ),
        )

    def grid_points(self) -> np.ndarray:
        """Return volume quadrature coordinates of shape ``(nb, nb, nb, q^3, 3)``."""
        a_dom = self.domain[0]
        h = self.box_extent
        ctrs = a_dom + (self._leaf_coords.astype(np.float64) + 0.5) * h
        pts = ctrs[:, None, :] + h * self._unit_pts[None, :, :]
        return np.ascontiguousarray(
            pts.reshape(self.nb, self.nb, self.nb, self.n_q, 3), dtype=np.float64
        )

    def flat_points_and_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Return flat ``(pts_3xN, weights_N)`` in ``(nb, nb, nb, q^3)`` order."""
        pts_3 = np.ascontiguousarray(
            self.grid_points().reshape(self.n_dof, 3).T, dtype=np.float64
        )
        w = np.ascontiguousarray(
            np.tile(self._box_weights, self.n_boxes), dtype=np.float64
        )
        return pts_3, w

    def _apply_factored_list1_c(self, f_grid: np.ndarray) -> np.ndarray:
        """Apply ``self.list1_table`` with L3-resident C99/OpenMP + BLAS DGEMM."""
        fl1 = self.list1_table
        assert fl1 is not None
        nb = self.nb
        m_src = fl1.n_src_active
        m_tgt = fl1.n_tgt_modes

        # 1. O(q^4) separable Chebyshev encode + muted-mode stripping
        src_act, cheb_raw = fl1.encode_source_boxes(f_grid)
        src_act_c = np.ascontiguousarray(src_act, dtype=np.float64)
        u_fold = (
            fl1.apply_folded_grid_modes(src_act_c, cheb_raw)
            if self.uses_folded_list1
            else None
        )

        if fl1.config.factoring_mode == "pde_conforming":
            assert fl1._self_residual_core is not None
            assert fl1._u_oct_by_par is not None
            u_modes = np.ascontiguousarray(
                fl1._self_residual_core.apply(src_act_c)
                if u_fold is None
                else u_fold,
                dtype=np.float64,
            )

            # 2. Per-offset L3-resident C99 gather -> BLAS DGEMM -> C99 scatter-add
            for oid in range(3) if u_fold is None else ():
                orb = fl1.orbit_factors[oid]
                for delta in fl1._offsets_by_orbit[oid]:
                    dx, dy, dz = delta
                    _, _, _, perm_idx, refl_mask = fl1._offset_meta[delta]
                    tx0, tx1 = max(0, dx), nb + min(0, dx)
                    ty0, ty1 = max(0, dy), nb + min(0, dy)
                    tz0, tz1 = max(0, dz), nb + min(0, dz)
                    sx0, sx1 = max(0, -dx), nb + min(0, -dx)
                    sy0, sy1 = max(0, -dy), nb + min(0, -dy)
                    sz0, sz1 = max(0, -dz), nb + min(0, -dz)
                    n_pairs = (sx1 - sx0) * (sy1 - sy0) * (sz1 - sz0)
                    if n_pairs <= 0:
                        continue
                    x_view = self._l1_x_buf[:n_pairs]
                    refl_ptr = (
                        _dp(self._src_refl_f64[refl_mask])
                        if refl_mask != 0
                        else None
                    )
                    self._lib.fast_list1_gather_b3_src(
                        nb,
                        m_src,
                        sx0,
                        sx1,
                        sy0,
                        sy1,
                        sz0,
                        sz1,
                        _dp(src_act_c),
                        _i32p(self._src_perm_i32[perm_idx]),
                        refl_ptr,
                        _dp(x_view),
                    )
                    y_canon = np.ascontiguousarray(
                        orb.apply(x_view), dtype=np.float64
                    )
                    blocks_pi = fl1._a_perm_blocks[perm_idx]
                    if blocks_pi is None:
                        tgt_refl_ptr = (
                            _dp(self._tgt_refl_f64[refl_mask])
                            if refl_mask != 0
                            else None
                        )
                        self._lib.fast_list1_scatter_add_grid(
                            nb,
                            m_tgt,
                            tx0,
                            tx1,
                            ty0,
                            ty1,
                            tz0,
                            tz1,
                            _dp(y_canon),
                            None,
                            tgt_refl_ptr,
                            _dp(u_modes),
                        )
                    else:
                        if refl_mask != 0:
                            y_canon *= self._tgt_refl_f64[refl_mask][None, :]
                        y_perm = self._l1_y_tmp[:n_pairs]
                        for rows_out, cols_in, blk_t in blocks_pi:
                            y_perm[:, rows_out] = y_canon[:, cols_in] @ blk_t
                        self._lib.fast_list1_scatter_add_grid(
                            nb,
                            m_tgt,
                            tx0,
                            tx1,
                            ty0,
                            ty1,
                            tz0,
                            tz1,
                            _dp(y_perm),
                            None,
                            None,
                            _dp(u_modes),
                        )

            # 3. Fused 8-parity octant butterfly decode in a single C99/OpenMP pass
            n_oct = int(fl1._u_oct_by_par[0].shape[0])
            u_flat = u_modes.reshape(self.n_boxes, m_tgt)
            c_flat = cheb_raw.reshape(self.n_boxes, self.n_q)
            oct_all = np.zeros((8, self.n_boxes, n_oct), dtype=np.float64)
            for p in range(8):
                cols_p = fl1._tgt_par_indices[p]
                if cols_p.size:
                    oct_all[p] = u_flat[:, cols_p] @ fl1._u_oct_by_par[p].T
                if fl1._s_raw_oct_by_par is not None:
                    c_cols_p = fl1._cheb_par_indices[p]
                    if c_cols_p.size:
                        oct_all[p] += (
                            c_flat[:, c_cols_p] @ fl1._s_raw_oct_by_par[p].T
                        )
            out = np.empty((self.n_boxes, self.n_q), dtype=np.float64)
            self._lib.fast_list1_octant_decode(
                self.n_boxes,
                n_oct,
                self.n_q,
                _dp(oct_all),
                _i32p(self._oct_node_idx_i32),
                _dp(self._oct_par_signs_f64),
                _dp(out),
            )
            return out.reshape(nb, nb, nb, self.n_q)

        # exact_orbit mode
        if u_fold is not None:
            return np.ascontiguousarray(u_fold, dtype=np.float64)
        assert fl1._self_weyl is not None
        out = np.ascontiguousarray(
            fl1._self_weyl.apply(f_grid.reshape(self.n_boxes, self.n_q)).reshape(
                nb, nb, nb, self.n_q
            ),
            dtype=np.float64,
        )
        for oid in range(3):
            orb = fl1.orbit_factors[oid]
            for delta in fl1._offsets_by_orbit[oid]:
                dx, dy, dz = delta
                _, _, _, perm_idx, refl_mask = fl1._offset_meta[delta]
                tx0, tx1 = max(0, dx), nb + min(0, dx)
                ty0, ty1 = max(0, dy), nb + min(0, dy)
                tz0, tz1 = max(0, dz), nb + min(0, dz)
                sx0, sx1 = max(0, -dx), nb + min(0, -dx)
                sy0, sy1 = max(0, -dy), nb + min(0, -dy)
                sz0, sz1 = max(0, -dz), nb + min(0, -dz)
                n_pairs = (sx1 - sx0) * (sy1 - sy0) * (sz1 - sz0)
                if n_pairs <= 0:
                    continue
                x_view = self._l1_x_buf[:n_pairs]
                refl_ptr = (
                    _dp(self._src_refl_f64[refl_mask]) if refl_mask != 0 else None
                )
                self._lib.fast_list1_gather_b3_src(
                    nb,
                    m_src,
                    sx0,
                    sx1,
                    sy0,
                    sy1,
                    sz0,
                    sz1,
                    _dp(src_act_c),
                    _i32p(self._src_perm_i32[perm_idx]),
                    refl_ptr,
                    _dp(x_view),
                )
                y_canon = np.ascontiguousarray(orb.apply(x_view), dtype=np.float64)
                self._lib.fast_list1_scatter_add_grid(
                    nb,
                    self.n_q,
                    tx0,
                    tx1,
                    ty0,
                    ty1,
                    tz0,
                    tz1,
                    _dp(y_canon),
                    _i32p(self._node_perm_i32[delta]),
                    None,
                    _dp(out),
                )
        return out

    def solve(
        self,
        f_grid: np.ndarray,
        *,
        include_near: bool = True,
        include_far: bool = True,
        timing_data: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Evaluate the 3D volume potential on uniform grid density *f_grid*.

        Parameters
        ----------
        f_grid:
            Nodal density array of shape ``(nb, nb, nb, q^3)`` or flat ``(N,)``.
        include_near:
            Whether to include the near field (List 1).
        include_far:
            Whether to include the native-C ExpM2L far-field.
        timing_data:
            Optional mutable dictionary populated with stage timings in seconds.

        Returns
        -------
        numpy.ndarray
            Volume potential matching the shape of *f_grid*.
        """
        arr = np.asarray(f_grid, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_4d = np.ascontiguousarray(
                arr.reshape(self.nb, self.nb, self.nb, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.nb, self.nb, self.nb, self.n_q):
            f_4d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_grid shape {(self.nb, self.nb, self.nb, self.n_q)} "
                f"or ({self.n_dof},), got {arr.shape!r}"
            )

        with self._solver_calls.solving():
            t_total0 = time.perf_counter()
            t_near = 0.0
            u_near: np.ndarray | None = None
            if include_near:
                t0 = time.perf_counter()
                if self.sog_table is not None:
                    u_near = np.asarray(
                        self.sog_table.apply_grid(f_4d), dtype=np.float64
                    )
                elif self.config.use_c_list1_driver:
                    u_near = self._apply_factored_list1_c(f_4d)
                else:
                    assert self.list1_table is not None
                    u_near = np.asarray(
                        self.list1_table.apply_grid(
                            f_4d, list1_fold=self.uses_folded_list1
                        ),
                        dtype=np.float64,
                    )
                if self._list1_scale != 1.0:
                    u_near *= self._list1_scale
                t_near = time.perf_counter() - t0

            t_p2m = t_m2m = t_m2l = t_l2l = t_l2p = 0.0
            u_far: np.ndarray | None = None
            if include_far and self._hierarchy is not None:
                w_dt = self._hierarchy.work_dtype
                f_boxes = f_4d.reshape(self.n_boxes, self.n_q)
                f_max = float(np.max(np.abs(f_boxes)))
                if not math.isfinite(f_max):
                    raise ValueError("f_grid contains non-finite values")
                if f_max == 0.0:
                    u_far = np.zeros(
                        (self.nb, self.nb, self.nb, self.n_q), dtype=np.float64
                    )
                else:
                    need_f_scale = (
                        w_dt != np.dtype(np.float64)
                        or f_max > 1.0e100
                        or f_max < 1.0e-100
                    )
                    f_scale = f_max if need_f_scale else 1.0
                    if need_f_scale:
                        f_boxes_w = np.ascontiguousarray(
                            f_boxes / f_scale, dtype=w_dt
                        )
                    elif w_dt != np.dtype(np.float64):
                        f_boxes_w = np.ascontiguousarray(f_boxes, dtype=w_dt)
                    else:
                        f_boxes_w = f_boxes

                    # Single BLAS GEMM P2M (unit GL weights folded into _p2m_w_mat)
                    t0 = time.perf_counter()
                    leaf_mpoles = self._solver_calls.empty(
                        f"mpole {self.level}",
                        (self.n_boxes, self._p2m_w_mat.shape[1]),
                        w_dt,
                    )
                    np.matmul(f_boxes_w, self._p2m_w_mat, out=leaf_mpoles)
                    t_p2m = time.perf_counter() - t0

                    leaf_locals, t_m2m, t_m2l, t_l2l = (
                        self._hierarchy.run_m2m_m2l_l2l(leaf_mpoles)
                    )

                    # Single BLAS GEMM L2P + FP64 rescaling by f_scale * box_vol
                    t0 = time.perf_counter()
                    u_far_2d = leaf_locals @ self._l2p_mat_t
                    t_l2p = time.perf_counter() - t0
                    u_far_f64 = np.asarray(u_far_2d, dtype=np.float64)
                    if self._box_vol != 1.0:
                        u_far_f64 *= self._box_vol
                    if f_scale != 1.0:
                        u_far_f64 *= f_scale
                    u_far = u_far_f64.reshape(
                        self.nb, self.nb, self.nb, self.n_q
                    )

            if u_near is not None and u_far is not None:
                u_out = u_near + u_far
            elif u_near is not None:
                u_out = u_near
            elif u_far is not None:
                u_out = u_far
            else:
                u_out = np.zeros(
                    (self.nb, self.nb, self.nb, self.n_q), dtype=np.float64
                )

            t_far = t_p2m + t_m2m + t_m2l + t_l2l + t_l2p
            t_total = time.perf_counter() - t_total0
            timing = FastNativeVolumeFMMTiming(
                setup_s=self.setup_time_s,
                near_field_s=t_near,
                far_field_s=t_far,
                p2m_s=t_p2m,
                m2m_s=t_m2m,
                m2l_s=t_m2l,
                l2l_s=t_l2l,
                l2p_s=t_l2p,
                total_s=t_total,
            )
            self.last_timing = timing
            if timing_data is not None:
                timing_data.update(timing.to_dict())
            return self._solver_calls.release(u_out).reshape(orig_shape)


def make_fast_native_volume_fmm(
    *,
    level: int = 3,
    quad_order: int = 4,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    tol: float = 1.0e-9,
    order: int | None = None,
    domain: tuple[float, float] = (-1.0, 1.0),
    factoring_mode: FactoringMode | None = None,
    precision: str = "auto",
    use_merge_shift: bool = True,
    m2m_mode: str = "auto",
    use_c_list1_driver: bool = True,
    use_table_cache: bool = True,
    list1_fold: List1Fold = "auto",
    near_field: NearFieldOption = "auto",
    density: DensityKind = "resolved",
    near_field_max_bytes: int | None = None,
) -> FastNativeVolumeFMM:
    """Factory creating a reusable :class:`FastNativeVolumeFMM` solver.

    The arguments are those of :class:`FastNativeVolumeFMMConfig`.
    """
    return FastNativeVolumeFMM(
        level=level,
        quad_order=quad_order,
        kernel=kernel,
        kappa=kappa,
        tol=tol,
        order=order,
        domain=domain,
        factoring_mode=factoring_mode,
        precision=precision,
        use_merge_shift=use_merge_shift,
        m2m_mode=m2m_mode,
        use_c_list1_driver=use_c_list1_driver,
        use_table_cache=use_table_cache,
        list1_fold=list1_fold,
        near_field=near_field,
        density=density,
        near_field_max_bytes=near_field_max_bytes,
    )


__all__ = [
    "FastKernelKind",
    "FastNativePointFMM",
    "FastNativePointFMMConfig",
    "FastNativePointFMMTiming",
    "FastNativeVolumeFMM",
    "FastNativeVolumeFMMConfig",
    "FastNativeVolumeFMMTiming",
    "KernelNormalization",
    "PointsLayout",
    "clear_fast_native_volume_table_cache",
    "direct_sum_3d",
    "fast_native_point_fmm",
    "make_fast_native_point_fmm",
    "make_fast_native_volume_fmm",
]
