# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP near-field evaluators and two-level BIE preconditioner.

Accelerates smooth 3D surface boundary integral equations built on
:mod:`volumential.fmm.compressed_bbq` with two complementary components:

1. **Compiled C99 + OpenMP Batched Near-Field Evaluators**:
   Compiles a self-contained C99 + OpenMP shared library (via ``ctypes`` with
   automatic pure-NumPy fallback) providing apples-to-apples native CPU timing
   for both:

   - :class:`CompiledDenseNearField` — contiguous target-grouped CSR dense
     ``(n_b, n_b)`` near-field blocks (matching uncompressed Polar-Duffy near
     storage and work), and
   - :class:`CompiledHybridNearField` — fused target-grouped CSR direct
     :math:`G_{\\mathrm{full}}` hybrid blocks combining dense blocks (self
     patches and high-rank edge pairs above break-even) with low-rank Row-ID
     or :math:`U (V x)` blocks (vertex-sharing and near non-touching pairs)
     inside a single zero-contention OpenMP loop over target patches.

2. **Two-Level Spectral Coarse-Grid Surface BIE Preconditioner**:
   :class:`TwoLevelCoarseBIEPreconditioner` restricts fine patch densities
   (:math:`q = 10\\text{--}12`) to coarse Legendre modes
   (:math:`q_{\\mathrm{coarse}} = 4\\text{--}5`) via exact separable 1D
   :math:`L^2`-orthogonal spectral restriction, assembles the coarse BIE
   operator by exact Galerkin projection of the fine near-field blocks plus
   compiled coarse far-field evaluation, factors the small coarse matrix via
   dense LU, and applies right preconditioning with optional block-diagonal
   self-patch high-frequency smoothing.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy import linalg as sla
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    CompressedBlock,
    IntrinsicPatchSurface,
    KernelFamily,
    PolarDuffyQuadratureReference,
    eval_intrinsic_patch_chart_batched,
    eval_windowed_kernel,
    greens_boundary_data_3d,
    lagrange_1d_val_deriv,
    make_wavy_torus_patch_surface,
)


LowRankFormat = Literal["row_id", "uv"]
NearBackendMode = Literal["hybrid", "dense"]

_KERNEL_LAPLACE = 0
_KERNEL_YUKAWA = 1
_KERNEL_HELMHOLTZ = 2

_FAMILY_TO_CODE: dict[str, int] = {
    "laplace": _KERNEL_LAPLACE,
    "yukawa": _KERNEL_YUKAWA,
    "helmholtz": _KERNEL_HELMHOLTZ,
}

# ---------------------------------------------------------------------------
# 1. Self-Contained C99 + OpenMP Shared-Library Runtime
# ---------------------------------------------------------------------------

_C99_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define STACK_NB_CAP 512

static inline void dense_matvec_add_f64(
    int n_b,
    const double *restrict A,
    const double *restrict xj,
    double *restrict yi
) {
    int a = 0;
    for (; a + 3 < n_b; a += 4) {
        const double *restrict r0 = A + (size_t)(a + 0) * (size_t)n_b;
        const double *restrict r1 = A + (size_t)(a + 1) * (size_t)n_b;
        const double *restrict r2 = A + (size_t)(a + 2) * (size_t)n_b;
        const double *restrict r3 = A + (size_t)(a + 3) * (size_t)n_b;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int c = 0; c < n_b; ++c) {
            double xc = xj[c];
            s0 += r0[c] * xc;
            s1 += r1[c] * xc;
            s2 += r2[c] * xc;
            s3 += r3[c] * xc;
        }
        yi[a + 0] += s0;
        yi[a + 1] += s1;
        yi[a + 2] += s2;
        yi[a + 3] += s3;
    }
    for (; a < n_b; ++a) {
        const double *restrict r0 = A + (size_t)a * (size_t)n_b;
        double s0 = 0.0;
        for (int c = 0; c < n_b; ++c) {
            s0 += r0[c] * xj[c];
        }
        yi[a] += s0;
    }
}

static inline void rect_matvec_f64(
    int m,
    int n,
    const double *restrict A,
    const double *restrict x,
    double *restrict y
) {
    int a = 0;
    for (; a + 3 < m; a += 4) {
        const double *restrict r0 = A + (size_t)(a + 0) * (size_t)n;
        const double *restrict r1 = A + (size_t)(a + 1) * (size_t)n;
        const double *restrict r2 = A + (size_t)(a + 2) * (size_t)n;
        const double *restrict r3 = A + (size_t)(a + 3) * (size_t)n;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int c = 0; c < n; ++c) {
            double xc = x[c];
            s0 += r0[c] * xc;
            s1 += r1[c] * xc;
            s2 += r2[c] * xc;
            s3 += r3[c] * xc;
        }
        y[a + 0] = s0;
        y[a + 1] = s1;
        y[a + 2] = s2;
        y[a + 3] = s3;
    }
    for (; a < m; ++a) {
        const double *restrict r0 = A + (size_t)a * (size_t)n;
        double s0 = 0.0;
        for (int c = 0; c < n; ++c) {
            s0 += r0[c] * x[c];
        }
        y[a] = s0;
    }
}

static inline void rect_matvec_add_f64(
    int m,
    int n,
    const double *restrict A,
    const double *restrict x,
    double *restrict y
) {
    int a = 0;
    for (; a + 3 < m; a += 4) {
        const double *restrict r0 = A + (size_t)(a + 0) * (size_t)n;
        const double *restrict r1 = A + (size_t)(a + 1) * (size_t)n;
        const double *restrict r2 = A + (size_t)(a + 2) * (size_t)n;
        const double *restrict r3 = A + (size_t)(a + 3) * (size_t)n;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int c = 0; c < n; ++c) {
            double xc = x[c];
            s0 += r0[c] * xc;
            s1 += r1[c] * xc;
            s2 += r2[c] * xc;
            s3 += r3[c] * xc;
        }
        y[a + 0] += s0;
        y[a + 1] += s1;
        y[a + 2] += s2;
        y[a + 3] += s3;
    }
    for (; a < m; ++a) {
        const double *restrict r0 = A + (size_t)a * (size_t)n;
        double s0 = 0.0;
        for (int c = 0; c < n; ++c) {
            s0 += r0[c] * x[c];
        }
        y[a] += s0;
    }
}

static inline void rect_matvec_scatter_add_f64(
    int m,
    int n,
    const double *restrict A,
    const double *restrict x,
    const int32_t *restrict rows,
    double *restrict y
) {
    int a = 0;
    for (; a + 3 < m; a += 4) {
        const double *restrict r0 = A + (size_t)(a + 0) * (size_t)n;
        const double *restrict r1 = A + (size_t)(a + 1) * (size_t)n;
        const double *restrict r2 = A + (size_t)(a + 2) * (size_t)n;
        const double *restrict r3 = A + (size_t)(a + 3) * (size_t)n;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int c = 0; c < n; ++c) {
            double xc = x[c];
            s0 += r0[c] * xc;
            s1 += r1[c] * xc;
            s2 += r2[c] * xc;
            s3 += r3[c] * xc;
        }
        y[rows[a + 0]] += s0;
        y[rows[a + 1]] += s1;
        y[rows[a + 2]] += s2;
        y[rows[a + 3]] += s3;
    }
    for (; a < m; ++a) {
        const double *restrict r0 = A + (size_t)a * (size_t)n;
        double s0 = 0.0;
        for (int c = 0; c < n; ++c) {
            s0 += r0[c] * x[c];
        }
        y[rows[a]] += s0;
    }
}

static inline void rect_matvec_c128_split(
    int m,
    int n,
    const double *restrict Ar,
    const double *restrict Ai,
    const double *restrict xr,
    const double *restrict xi,
    double *restrict yr,
    double *restrict yi,
    int accumulate
) {
    int a = 0;
    for (; a + 1 < m; a += 2) {
        const double *restrict r0r = Ar + (size_t)(a + 0) * (size_t)n;
        const double *restrict r0i = Ai + (size_t)(a + 0) * (size_t)n;
        const double *restrict r1r = Ar + (size_t)(a + 1) * (size_t)n;
        const double *restrict r1i = Ai + (size_t)(a + 1) * (size_t)n;
        double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0;
        for (int c = 0; c < n; ++c) {
            double vx = xr[c], vy = xi[c];
            double a0r = r0r[c], a0i = r0i[c];
            double a1r = r1r[c], a1i = r1i[c];
            s0r += a0r * vx - a0i * vy;
            s0i += a0r * vy + a0i * vx;
            s1r += a1r * vx - a1i * vy;
            s1i += a1r * vy + a1i * vx;
        }
        if (accumulate) {
            yr[a + 0] += s0r;
            yi[a + 0] += s0i;
            yr[a + 1] += s1r;
            yi[a + 1] += s1i;
        } else {
            yr[a + 0] = s0r;
            yi[a + 0] = s0i;
            yr[a + 1] = s1r;
            yi[a + 1] = s1i;
        }
    }
    for (; a < m; ++a) {
        const double *restrict r0r = Ar + (size_t)a * (size_t)n;
        const double *restrict r0i = Ai + (size_t)a * (size_t)n;
        double s0r = 0.0, s0i = 0.0;
        for (int c = 0; c < n; ++c) {
            double vx = xr[c], vy = xi[c];
            s0r += r0r[c] * vx - r0i[c] * vy;
            s0i += r0r[c] * vy + r0i[c] * vx;
        }
        if (accumulate) {
            yr[a] += s0r;
            yi[a] += s0i;
        } else {
            yr[a] = s0r;
            yi[a] = s0i;
        }
    }
}

static inline void rect_matvec_scatter_c128_split(
    int m,
    int n,
    const double *restrict Ar,
    const double *restrict Ai,
    const double *restrict xr,
    const double *restrict xi,
    const int32_t *restrict rows,
    double *restrict yr,
    double *restrict yi
) {
    int a = 0;
    for (; a + 1 < m; a += 2) {
        const double *restrict r0r = Ar + (size_t)(a + 0) * (size_t)n;
        const double *restrict r0i = Ai + (size_t)(a + 0) * (size_t)n;
        const double *restrict r1r = Ar + (size_t)(a + 1) * (size_t)n;
        const double *restrict r1i = Ai + (size_t)(a + 1) * (size_t)n;
        double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0;
        for (int c = 0; c < n; ++c) {
            double vx = xr[c], vy = xi[c];
            double a0r = r0r[c], a0i = r0i[c];
            double a1r = r1r[c], a1i = r1i[c];
            s0r += a0r * vx - a0i * vy;
            s0i += a0r * vy + a0i * vx;
            s1r += a1r * vx - a1i * vy;
            s1i += a1r * vy + a1i * vx;
        }
        int32_t i0 = rows[a + 0];
        int32_t i1 = rows[a + 1];
        yr[i0] += s0r;
        yi[i0] += s0i;
        yr[i1] += s1r;
        yi[i1] += s1i;
    }
    for (; a < m; ++a) {
        const double *restrict r0r = Ar + (size_t)a * (size_t)n;
        const double *restrict r0i = Ai + (size_t)a * (size_t)n;
        double s0r = 0.0, s0i = 0.0;
        for (int c = 0; c < n; ++c) {
            double vx = xr[c], vy = xi[c];
            s0r += r0r[c] * vx - r0i[c] * vy;
            s0i += r0r[c] * vy + r0i[c] * vx;
        }
        int32_t i0 = rows[a];
        yr[i0] += s0r;
        yi[i0] += s0i;
    }
}

int apply_dense_csr_f64(
    int n_panels,
    int n_b,
    const int32_t *restrict row_ptr,
    const int32_t *restrict src_panel,
    const double *restrict blocks,
    const double *restrict x,
    double *restrict y,
    int n_threads
) {
    const size_t blk_stride = (size_t)n_b * (size_t)n_b;
    int oom = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:oom)
#endif
    for (int i = 0; i < n_panels; ++i) {
        double stack_yi[STACK_NB_CAP];
        double *yi = stack_yi;
        if (n_b > STACK_NB_CAP) {
            yi = (double *)malloc((size_t)n_b * sizeof(double));
        }
        if (!yi) {
            oom = 1;
            continue;
        }
        memset(yi, 0, (size_t)n_b * sizeof(double));
        int start = row_ptr[i];
        int stop = row_ptr[i + 1];
        for (int b = start; b < stop; ++b) {
            const double *xj = x + (size_t)src_panel[b] * (size_t)n_b;
            const double *Ab = blocks + (size_t)b * blk_stride;
            dense_matvec_add_f64(n_b, Ab, xj, yi);
        }
        memcpy(
            y + (size_t)i * (size_t)n_b, yi, (size_t)n_b * sizeof(double)
        );
        if (yi != stack_yi) free(yi);
    }
    return oom ? -1 : 0;
}

int apply_dense_csr_c128_split(
    int n_panels,
    int n_b,
    const int32_t *restrict row_ptr,
    const int32_t *restrict src_panel,
    const double *restrict blocks_re,
    const double *restrict blocks_im,
    const double *restrict x_re,
    const double *restrict x_im,
    double *restrict y_re,
    double *restrict y_im,
    int n_threads
) {
    const size_t blk_stride = (size_t)n_b * (size_t)n_b;
    int oom = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) reduction(|:oom)
#endif
    for (int i = 0; i < n_panels; ++i) {
        double sr_buf[STACK_NB_CAP], si_buf[STACK_NB_CAP];
        double *yr = sr_buf;
        double *yi = si_buf;
        if (n_b > STACK_NB_CAP) {
            yr = (double *)malloc((size_t)n_b * sizeof(double));
            yi = (double *)malloc((size_t)n_b * sizeof(double));
        }
        if (!yr || !yi) {
            if (yr && yr != sr_buf) free(yr);
            if (yi && yi != si_buf) free(yi);
            oom = 1;
            continue;
        }
        memset(yr, 0, (size_t)n_b * sizeof(double));
        memset(yi, 0, (size_t)n_b * sizeof(double));
        int start = row_ptr[i];
        int stop = row_ptr[i + 1];
        for (int b = start; b < stop; ++b) {
            size_t j_off = (size_t)src_panel[b] * (size_t)n_b;
            size_t b_off = (size_t)b * blk_stride;
            rect_matvec_c128_split(
                n_b, n_b,
                blocks_re + b_off, blocks_im + b_off,
                x_re + j_off, x_im + j_off,
                yr, yi, 1
            );
        }
        size_t i_off = (size_t)i * (size_t)n_b;
        memcpy(y_re + i_off, yr, (size_t)n_b * sizeof(double));
        memcpy(y_im + i_off, yi, (size_t)n_b * sizeof(double));
        if (yr != sr_buf) free(yr);
        if (yi != si_buf) free(yi);
    }
    return oom ? -1 : 0;
}

int apply_hybrid_csr_f64(
    int n_panels,
    int n_b,
    const int32_t *restrict d_row_ptr,
    const int32_t *restrict d_src,
    const double *restrict d_blocks,
    const int32_t *restrict uv_row_ptr,
    const int32_t *restrict uv_src,
    const int32_t *restrict uv_rank,
    const int64_t *restrict uv_v_off,
    const int64_t *restrict uv_u_off,
    const double *restrict uv_v_data,
    const double *restrict uv_u_data,
    const int32_t *restrict id_row_ptr,
    const int32_t *restrict id_src,
    const int32_t *restrict id_rank,
    const int64_t *restrict id_v_off,
    const int64_t *restrict id_t_off,
    const int64_t *restrict id_idx_off,
    const double *restrict id_v_data,
    const double *restrict id_t_data,
    const int32_t *restrict id_idx_data,
    const double *restrict x,
    double *restrict y,
    int n_threads
) {
    const size_t blk_stride = (size_t)n_b * (size_t)n_b;
    int oom = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(nt) reduction(|:oom)
#endif
    for (int i = 0; i < n_panels; ++i) {
        double stack_yi[STACK_NB_CAP];
        double stack_z[STACK_NB_CAP];
        double *yi = stack_yi;
        double *z = stack_z;
        if (n_b > STACK_NB_CAP) {
            yi = (double *)malloc((size_t)n_b * sizeof(double));
            z = (double *)malloc((size_t)n_b * sizeof(double));
        }
        if (!yi || !z) {
            if (yi && yi != stack_yi) free(yi);
            if (z && z != stack_z) free(z);
            oom = 1;
            continue;
        }
        memset(yi, 0, (size_t)n_b * sizeof(double));

        /* 1. Dense blocks (self + promoted high-rank pairs) */
        int ds = d_row_ptr[i], de = d_row_ptr[i + 1];
        for (int b = ds; b < de; ++b) {
            const double *xj = x + (size_t)d_src[b] * (size_t)n_b;
            const double *Ab = d_blocks + (size_t)b * blk_stride;
            dense_matvec_add_f64(n_b, Ab, xj, yi);
        }

        /* 2. Low-rank U @ (V @ x) blocks */
        int us = uv_row_ptr[i], ue = uv_row_ptr[i + 1];
        for (int k = us; k < ue; ++k) {
            int r = uv_rank[k];
            const double *xj = x + (size_t)uv_src[k] * (size_t)n_b;
            const double *Vk = uv_v_data + uv_v_off[k];
            const double *Uk = uv_u_data + uv_u_off[k];
            rect_matvec_f64(r, n_b, Vk, xj, z);
            rect_matvec_add_f64(n_b, r, Uk, z, yi);
        }

        /* 3. Low-rank Row-ID blocks: z = V @ x; y[skel] += z; y[rest] += T @ z */
        int is_ = id_row_ptr[i], ie = id_row_ptr[i + 1];
        for (int k = is_; k < ie; ++k) {
            int r = id_rank[k];
            int n_rest = n_b - r;
            const double *xj = x + (size_t)id_src[k] * (size_t)n_b;
            const double *Vk = id_v_data + id_v_off[k];
            const double *Tk = id_t_data + id_t_off[k];
            const int32_t *idx = id_idx_data + id_idx_off[k];
            const int32_t *skel = idx;
            const int32_t *rest = idx + r;
            rect_matvec_f64(r, n_b, Vk, xj, z);
            for (int m = 0; m < r; ++m) {
                yi[skel[m]] += z[m];
            }
            if (n_rest > 0) {
                rect_matvec_scatter_add_f64(n_rest, r, Tk, z, rest, yi);
            }
        }

        memcpy(
            y + (size_t)i * (size_t)n_b, yi, (size_t)n_b * sizeof(double)
        );
        if (yi != stack_yi) free(yi);
        if (z != stack_z) free(z);
    }
    return oom ? -1 : 0;
}

int apply_hybrid_csr_c128_split(
    int n_panels,
    int n_b,
    const int32_t *restrict d_row_ptr,
    const int32_t *restrict d_src,
    const double *restrict d_blocks_re,
    const double *restrict d_blocks_im,
    const int32_t *restrict uv_row_ptr,
    const int32_t *restrict uv_src,
    const int32_t *restrict uv_rank,
    const int64_t *restrict uv_v_off,
    const int64_t *restrict uv_u_off,
    const double *restrict uv_v_re,
    const double *restrict uv_v_im,
    const double *restrict uv_u_re,
    const double *restrict uv_u_im,
    const int32_t *restrict id_row_ptr,
    const int32_t *restrict id_src,
    const int32_t *restrict id_rank,
    const int64_t *restrict id_v_off,
    const int64_t *restrict id_t_off,
    const int64_t *restrict id_idx_off,
    const double *restrict id_v_re,
    const double *restrict id_v_im,
    const double *restrict id_t_re,
    const double *restrict id_t_im,
    const int32_t *restrict id_idx_data,
    const double *restrict x_re,
    const double *restrict x_im,
    double *restrict y_re,
    double *restrict y_im,
    int n_threads
) {
    const size_t blk_stride = (size_t)n_b * (size_t)n_b;
    int oom = 0;
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(nt) reduction(|:oom)
#endif
    for (int i = 0; i < n_panels; ++i) {
        double sr_buf[STACK_NB_CAP], si_buf[STACK_NB_CAP];
        double zr_buf[STACK_NB_CAP], zi_buf[STACK_NB_CAP];
        double *yr = sr_buf;
        double *yi = si_buf;
        double *zr = zr_buf;
        double *zi = zi_buf;
        if (n_b > STACK_NB_CAP) {
            yr = (double *)malloc((size_t)n_b * sizeof(double));
            yi = (double *)malloc((size_t)n_b * sizeof(double));
            zr = (double *)malloc((size_t)n_b * sizeof(double));
            zi = (double *)malloc((size_t)n_b * sizeof(double));
        }
        if (!yr || !yi || !zr || !zi) {
            if (yr && yr != sr_buf) free(yr);
            if (yi && yi != si_buf) free(yi);
            if (zr && zr != zr_buf) free(zr);
            if (zi && zi != zi_buf) free(zi);
            oom = 1;
            continue;
        }
        memset(yr, 0, (size_t)n_b * sizeof(double));
        memset(yi, 0, (size_t)n_b * sizeof(double));

        int ds = d_row_ptr[i], de = d_row_ptr[i + 1];
        for (int b = ds; b < de; ++b) {
            size_t j_off = (size_t)d_src[b] * (size_t)n_b;
            size_t b_off = (size_t)b * blk_stride;
            rect_matvec_c128_split(
                n_b, n_b,
                d_blocks_re + b_off, d_blocks_im + b_off,
                x_re + j_off, x_im + j_off,
                yr, yi, 1
            );
        }

        int us = uv_row_ptr[i], ue = uv_row_ptr[i + 1];
        for (int k = us; k < ue; ++k) {
            int r = uv_rank[k];
            size_t j_off = (size_t)uv_src[k] * (size_t)n_b;
            int64_t vo = uv_v_off[k], uo = uv_u_off[k];
            rect_matvec_c128_split(
                r, n_b,
                uv_v_re + vo, uv_v_im + vo,
                x_re + j_off, x_im + j_off,
                zr, zi, 0
            );
            rect_matvec_c128_split(
                n_b, r,
                uv_u_re + uo, uv_u_im + uo,
                zr, zi,
                yr, yi, 1
            );
        }

        int is_ = id_row_ptr[i], ie = id_row_ptr[i + 1];
        for (int k = is_; k < ie; ++k) {
            int r = id_rank[k];
            int n_rest = n_b - r;
            size_t j_off = (size_t)id_src[k] * (size_t)n_b;
            int64_t vo = id_v_off[k], to = id_t_off[k];
            const int32_t *idx = id_idx_data + id_idx_off[k];
            const int32_t *skel = idx;
            const int32_t *rest = idx + r;
            rect_matvec_c128_split(
                r, n_b,
                id_v_re + vo, id_v_im + vo,
                x_re + j_off, x_im + j_off,
                zr, zi, 0
            );
            for (int m = 0; m < r; ++m) {
                int32_t s_row = skel[m];
                yr[s_row] += zr[m];
                yi[s_row] += zi[m];
            }
            if (n_rest > 0) {
                rect_matvec_scatter_c128_split(
                    n_rest, r,
                    id_t_re + to, id_t_im + to,
                    zr, zi,
                    rest, yr, yi
                );
            }
        }

        size_t i_off = (size_t)i * (size_t)n_b;
        memcpy(y_re + i_off, yr, (size_t)n_b * sizeof(double));
        memcpy(y_im + i_off, yi, (size_t)n_b * sizeof(double));
        if (yr != sr_buf) free(yr);
        if (yi != si_buf) free(yi);
        if (zr != zr_buf) free(zr);
        if (zi != zi_buf) free(zi);
    }
    return oom ? -1 : 0;
}

void apply_far_direct_f64(
    int n_panels,
    int n_b,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const int32_t *restrict far_row_ptr,
    const int32_t *restrict far_src,
    const double *restrict x_coords,
    const double *restrict y_coords,
    const double *restrict z_coords,
    const double *restrict nx,
    const double *restrict ny,
    const double *restrict nz,
    const double *restrict sw,
    double *restrict out,
    int n_threads
) {
    const double inv_4pi = 1.0 / (4.0 * M_PI);
    const int n_total = n_panels * n_b;
    const int do_dl = (beta_dl != 0.0);
    const int do_sl = (gamma_sl != 0.0);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(nt)
#endif
    for (int t = 0; t < n_total; ++t) {
        int i = t / n_b;
        double tx = x_coords[t];
        double ty = y_coords[t];
        double tz = z_coords[t];
        double acc = 0.0;
        int fs = far_row_ptr[i];
        int fe = far_row_ptr[i + 1];
        for (int k = fs; k < fe; ++k) {
            int j_base = far_src[k] * n_b;
            for (int c = 0; c < n_b; ++c) {
                int s = j_base + c;
                double dx = tx - x_coords[s];
                double dy = ty - y_coords[s];
                double dz = tz - z_coords[s];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1e-28) continue;
                double inv_r = 1.0 / sqrt(r2);
                double inv_r2 = 1.0 / r2;
                double kval = 0.0;
                if (kernel_code == 0) {
                    if (do_sl) kval += gamma_sl * inv_4pi * inv_r;
                    if (do_dl) {
                        double ndot = dx * nx[s] + dy * ny[s] + dz * nz[s];
                        kval += beta_dl * inv_4pi * ndot * inv_r * inv_r2;
                    }
                } else {
                    double r = r2 * inv_r;
                    double kr = param * r;
                    double em = exp(-kr) * inv_4pi * inv_r;
                    if (do_sl) kval += gamma_sl * em;
                    if (do_dl) {
                        double ndot = dx * nx[s] + dy * ny[s] + dz * nz[s];
                        kval += beta_dl * em * (1.0 + kr) * ndot * inv_r2;
                    }
                }
                acc += kval * sw[s];
            }
        }
        out[t] = acc;
    }
}

void apply_far_direct_c128_split(
    int n_panels,
    int n_b,
    double param,
    double beta_re,
    double beta_im,
    double gamma_re,
    double gamma_im,
    const int32_t *restrict far_row_ptr,
    const int32_t *restrict far_src,
    const double *restrict x_coords,
    const double *restrict y_coords,
    const double *restrict z_coords,
    const double *restrict nx,
    const double *restrict ny,
    const double *restrict nz,
    const double *restrict sw_re,
    const double *restrict sw_im,
    double *restrict out_re,
    double *restrict out_im,
    int n_threads
) {
    const double inv_4pi = 1.0 / (4.0 * M_PI);
    const int n_total = n_panels * n_b;
    const int do_dl = (beta_re != 0.0 || beta_im != 0.0);
    const int do_sl = (gamma_re != 0.0 || gamma_im != 0.0);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(nt)
#endif
    for (int t = 0; t < n_total; ++t) {
        int i = t / n_b;
        double tx = x_coords[t];
        double ty = y_coords[t];
        double tz = z_coords[t];
        double acc_r = 0.0, acc_i = 0.0;
        int fs = far_row_ptr[i];
        int fe = far_row_ptr[i + 1];
        for (int k = fs; k < fe; ++k) {
            int j_base = far_src[k] * n_b;
            for (int c = 0; c < n_b; ++c) {
                int s = j_base + c;
                double dx = tx - x_coords[s];
                double dy = ty - y_coords[s];
                double dz = tz - z_coords[s];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1e-28) continue;
                double inv_r = 1.0 / sqrt(r2);
                double inv_r2 = 1.0 / r2;
                double r = r2 * inv_r;
                double kr = param * r;
                double cs = cos(kr);
                double sn = sin(kr);
                double scale = inv_4pi * inv_r;
                double kr_val = 0.0, ki_val = 0.0;
                if (do_sl) {
                    double sr = scale * cs;
                    double si = scale * sn;
                    kr_val += gamma_re * sr - gamma_im * si;
                    ki_val += gamma_re * si + gamma_im * sr;
                }
                if (do_dl) {
                    double ndot = dx * nx[s] + dy * ny[s] + dz * nz[s];
                    double dfac = scale * ndot * inv_r2;
                    /* (1 - i*kr)*(cos + i*sin) */
                    double dr = dfac * (cs + kr * sn);
                    double di = dfac * (sn - kr * cs);
                    kr_val += beta_re * dr - beta_im * di;
                    ki_val += beta_re * di + beta_im * dr;
                }
                double wr = sw_re[s], wi = sw_im[s];
                acc_r += kr_val * wr - ki_val * wi;
                acc_i += kr_val * wi + ki_val * wr;
            }
        }
        out_re[t] = acc_r;
        out_im[t] = acc_i;
    }
}

void build_coarse_far_matrix_f64(
    int n_panels,
    int n_c,
    int kernel_code,
    double param,
    double beta_dl,
    double gamma_sl,
    const int32_t *restrict far_row_ptr,
    const int32_t *restrict far_src,
    const double *restrict x_coords,
    const double *restrict y_coords,
    const double *restrict z_coords,
    const double *restrict nx,
    const double *restrict ny,
    const double *restrict nz,
    const double *restrict weights,
    double *restrict mat,
    int n_threads
) {
    const double inv_4pi = 1.0 / (4.0 * M_PI);
    const int n_total = n_panels * n_c;
    const int do_dl = (beta_dl != 0.0);
    const int do_sl = (gamma_sl != 0.0);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(nt)
#endif
    for (int t = 0; t < n_total; ++t) {
        int i = t / n_c;
        double tx = x_coords[t];
        double ty = y_coords[t];
        double tz = z_coords[t];
        double *row = mat + (size_t)t * (size_t)n_total;
        int fs = far_row_ptr[i];
        int fe = far_row_ptr[i + 1];
        for (int k = fs; k < fe; ++k) {
            int j_base = far_src[k] * n_c;
            for (int c = 0; c < n_c; ++c) {
                int s = j_base + c;
                double dx = tx - x_coords[s];
                double dy = ty - y_coords[s];
                double dz = tz - z_coords[s];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1e-28) continue;
                double inv_r = 1.0 / sqrt(r2);
                double inv_r2 = 1.0 / r2;
                double kval = 0.0;
                if (kernel_code == 0) {
                    if (do_sl) kval += gamma_sl * inv_4pi * inv_r;
                    if (do_dl) {
                        double ndot = dx * nx[s] + dy * ny[s] + dz * nz[s];
                        kval += beta_dl * inv_4pi * ndot * inv_r * inv_r2;
                    }
                } else {
                    double r = r2 * inv_r;
                    double kr = param * r;
                    double em = exp(-kr) * inv_4pi * inv_r;
                    if (do_sl) kval += gamma_sl * em;
                    if (do_dl) {
                        double ndot = dx * nx[s] + dy * ny[s] + dz * nz[s];
                        kval += beta_dl * em * (1.0 + kr) * ndot * inv_r2;
                    }
                }
                row[s] = kval * weights[s];
            }
        }
    }
}

void build_coarse_far_matrix_c128(
    int n_panels,
    int n_c,
    double param,
    double beta_re,
    double beta_im,
    double gamma_re,
    double gamma_im,
    const int32_t *restrict far_row_ptr,
    const int32_t *restrict far_src,
    const double *restrict x_coords,
    const double *restrict y_coords,
    const double *restrict z_coords,
    const double *restrict nx,
    const double *restrict ny,
    const double *restrict nz,
    const double *restrict weights,
    double *restrict mat_interleaved,
    int n_threads
) {
    const double inv_4pi = 1.0 / (4.0 * M_PI);
    const int n_total = n_panels * n_c;
    const int do_dl = (beta_re != 0.0 || beta_im != 0.0);
    const int do_sl = (gamma_re != 0.0 || gamma_im != 0.0);
#ifdef _OPENMP
    int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
    #pragma omp parallel for schedule(guided) num_threads(nt)
#endif
    for (int t = 0; t < n_total; ++t) {
        int i = t / n_c;
        double tx = x_coords[t];
        double ty = y_coords[t];
        double tz = z_coords[t];
        double *row = mat_interleaved + (size_t)t * (size_t)n_total * 2;
        int fs = far_row_ptr[i];
        int fe = far_row_ptr[i + 1];
        for (int k = fs; k < fe; ++k) {
            int j_base = far_src[k] * n_c;
            for (int c = 0; c < n_c; ++c) {
                int s = j_base + c;
                double dx = tx - x_coords[s];
                double dy = ty - y_coords[s];
                double dz = tz - z_coords[s];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 <= 1e-28) continue;
                double inv_r = 1.0 / sqrt(r2);
                double inv_r2 = 1.0 / r2;
                double r = r2 * inv_r;
                double kr = param * r;
                double cs = cos(kr);
                double sn = sin(kr);
                double scale = inv_4pi * inv_r;
                double kr_val = 0.0, ki_val = 0.0;
                if (do_sl) {
                    double sr = scale * cs;
                    double si = scale * sn;
                    kr_val += gamma_re * sr - gamma_im * si;
                    ki_val += gamma_re * si + gamma_im * sr;
                }
                if (do_dl) {
                    double ndot = dx * nx[s] + dy * ny[s] + dz * nz[s];
                    double dfac = scale * ndot * inv_r2;
                    double dr = dfac * (cs + kr * sn);
                    double di = dfac * (sn - kr * cs);
                    kr_val += beta_re * dr - beta_im * di;
                    ki_val += beta_re * di + beta_im * dr;
                }
                double w = weights[s];
                row[2 * s + 0] = kr_val * w;
                row[2 * s + 1] = ki_val * w;
            }
        }
    }
}
"""

_LIB_LOCK = threading.Lock()
_LIB_STATE: dict[str, Any] = {
    "initialized": False,
    "handle": None,
    "info": {
        "available": False,
        "compiler": None,
        "openmp": False,
        "flags": [],
    },
}


def _cpu_isa_fingerprint() -> str:
    """Return a short hash of host CPU ISA flags for ``-march=native`` keying."""
    bits = [platform.machine()]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        with contextlib.suppress(OSError):
            for line in cpuinfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("flags"):
                    bits.append(line.split(":", 1)[1].strip())
                    break
    return hashlib.sha256("|".join(bits).encode("utf-8")).hexdigest()[:12]


def _find_compiler() -> str | None:
    """Locate an available C99 compiler executable."""
    for env_key in ("VOLUMENTIAL_CC", "CC"):
        val = os.environ.get(env_key)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for cand in ("gcc", "cc", "clang"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _configure_c_signatures(lib: ctypes.CDLL) -> None:
    """Bind ctypes ``argtypes`` and ``restype`` for all compiled C99 kernels."""
    c_int = ctypes.c_int
    c_dbl = ctypes.c_double
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_i64 = ctypes.POINTER(ctypes.c_int64)
    p_f64 = ctypes.POINTER(ctypes.c_double)

    lib.apply_dense_csr_f64.argtypes = [
        c_int, c_int, p_i32, p_i32, p_f64, p_f64, p_f64, c_int,
    ]
    lib.apply_dense_csr_f64.restype = c_int

    lib.apply_dense_csr_c128_split.argtypes = [
        c_int, c_int, p_i32, p_i32, p_f64, p_f64, p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.apply_dense_csr_c128_split.restype = c_int

    lib.apply_hybrid_csr_f64.argtypes = [
        c_int, c_int,
        p_i32, p_i32, p_f64,
        p_i32, p_i32, p_i32, p_i64, p_i64, p_f64, p_f64,
        p_i32, p_i32, p_i32, p_i64, p_i64, p_i64, p_f64, p_f64, p_i32,
        p_f64, p_f64, c_int,
    ]
    lib.apply_hybrid_csr_f64.restype = c_int

    lib.apply_hybrid_csr_c128_split.argtypes = [
        c_int, c_int,
        p_i32, p_i32, p_f64, p_f64,
        p_i32, p_i32, p_i32, p_i64, p_i64, p_f64, p_f64, p_f64, p_f64,
        p_i32, p_i32, p_i32, p_i64, p_i64, p_i64,
        p_f64, p_f64, p_f64, p_f64, p_i32,
        p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.apply_hybrid_csr_c128_split.restype = c_int

    lib.apply_far_direct_f64.argtypes = [
        c_int, c_int, c_int, c_dbl, c_dbl, c_dbl,
        p_i32, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, c_int,
    ]
    lib.apply_far_direct_f64.restype = None

    lib.apply_far_direct_c128_split.argtypes = [
        c_int, c_int, c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        p_i32, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, p_f64, p_f64, c_int,
    ]
    lib.apply_far_direct_c128_split.restype = None

    lib.build_coarse_far_matrix_f64.argtypes = [
        c_int, c_int, c_int, c_dbl, c_dbl, c_dbl,
        p_i32, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, c_int,
    ]
    lib.build_coarse_far_matrix_f64.restype = None

    lib.build_coarse_far_matrix_c128.argtypes = [
        c_int, c_int, c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        p_i32, p_i32,
        p_f64, p_f64, p_f64, p_f64, p_f64, p_f64,
        p_f64, p_f64, c_int,
    ]
    lib.build_coarse_far_matrix_c128.restype = None


def _get_compiled_lib() -> ctypes.CDLL | None:
    """Compile (or load from disk cache) the C99 + OpenMP shared library."""
    if _LIB_STATE["initialized"]:
        return _LIB_STATE["handle"]
    with _LIB_LOCK:
        if _LIB_STATE["initialized"]:
            return _LIB_STATE["handle"]
        cc = _find_compiler()
        if cc is None:
            _LIB_STATE["initialized"] = True
            return None

        cc_name = Path(cc).name
        try:
            ver_out = subprocess.check_output(
                [cc, "--version"], stderr=subprocess.STDOUT, text=True, timeout=10
            ).splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            ver_out = cc_name

        uid = getattr(os, "getuid", lambda: 0)()
        cache_dir = (
            Path(tempfile.gettempdir()) / f"volumential_fast_surface_bie_{uid}"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        isa_fp = _cpu_isa_fingerprint()

        flag_candidates: list[tuple[list[str], bool]] = [
            (
                [
                    "-O3",
                    "-std=c99",
                    "-fopenmp",
                    "-march=native",
                    "-funroll-loops",
                    "-shared",
                    "-fPIC",
                ],
                True,
            ),
            (["-O3", "-std=c99", "-fopenmp", "-shared", "-fPIC"], True),
            (["-O3", "-std=c99", "-shared", "-fPIC"], False),
        ]

        for flags, has_omp in flag_candidates:
            key_str = f"{ver_out}|{isa_fp}|{' '.join(flags)}|{_C99_SOURCE}"
            digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
            so_path = cache_dir / f"libfast_surface_bie_{digest}.so"
            if not so_path.exists():
                tmp_c = cache_dir / f"src_{digest}_{os.getpid()}.c"
                tmp_so = cache_dir / f"tmp_{digest}_{os.getpid()}.so"
                try:
                    tmp_c.write_text(_C99_SOURCE, encoding="utf-8")
                    cmd = [cc, *flags, str(tmp_c), "-o", str(tmp_so), "-lm"]
                    res = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    if res.returncode != 0:
                        continue
                    os.replace(tmp_so, so_path)
                except (OSError, subprocess.SubprocessError):
                    continue
                finally:
                    for p in (tmp_c, tmp_so):
                        if p.exists():
                            with contextlib.suppress(OSError):
                                p.unlink()
            try:
                lib = ctypes.CDLL(str(so_path))
                _configure_c_signatures(lib)
                _LIB_STATE["handle"] = lib
                _LIB_STATE["info"] = {
                    "available": True,
                    "compiler": cc_name,
                    "openmp": has_omp,
                    "flags": list(flags),
                }
                break
            except OSError:
                continue

        _LIB_STATE["initialized"] = True
        return _LIB_STATE["handle"]


def compiled_backend_available() -> bool:
    """Return ``True`` when the C99 (+OpenMP) native backend is ready."""
    return _get_compiled_lib() is not None


def compiled_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active native C99 backend."""
    _get_compiled_lib()
    return dict(_LIB_STATE["info"])


def _as_i32_ptr(arr: np.ndarray) -> Any:
    """Return a ``ctypes`` ``int32*`` pointer to contiguous array *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _as_i64_ptr(arr: np.ndarray) -> Any:
    """Return a ``ctypes`` ``int64*`` pointer to contiguous array *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _as_f64_ptr(arr: np.ndarray) -> Any:
    """Return a ``ctypes`` ``double*`` pointer to contiguous array *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _expand_block_to_dense(
    blk: CompressedBlock, n_b: int, dt: np.dtype[Any]
) -> np.ndarray:
    """Expand a scalar ``CompressedBlock`` to a full ``(n_b, n_b)`` matrix."""
    mat = np.zeros((n_b, n_b), dtype=dt)
    if blk.rank == 0:
        return mat
    if blk.is_dense_active or blk.v_factor is None:
        mat[np.ix_(blk.row_idx, blk.col_idx)] = blk.u_factor.astype(dt, copy=False)
        return mat
    if blk.skel_rows is not None and blk.rest_rows is not None:
        v = blk.v_factor.astype(dt, copy=False)
        mat[np.ix_(blk.skel_rows, blk.col_idx)] = v
        if len(blk.rest_rows) > 0:
            u = blk.u_factor.astype(dt, copy=False)
            mat[np.ix_(blk.rest_rows, blk.col_idx)] = u @ v
        return mat
    u = blk.u_factor.astype(dt, copy=False)
    v = blk.v_factor.astype(dt, copy=False)
    mat[np.ix_(blk.row_idx, blk.col_idx)] = u @ v
    return mat


def _is_full_index(idx: np.ndarray, n_b: int) -> bool:
    """Return ``True`` when *idx* is identically ``0, 1, ..., n_b - 1``."""
    return len(idx) == n_b and bool(
        np.array_equal(idx, np.arange(n_b, dtype=idx.dtype))
    )


# ---------------------------------------------------------------------------
# 2. Compiled Dense & Hybrid Near-Field Evaluators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledNearFieldStats:
    """Storage, block-mix, and FLOP counts for a compiled near-field evaluator."""

    mode: str
    is_complex: bool
    n_panels: int
    n_b: int
    n_dense_blocks: int
    n_uv_blocks: int
    n_row_id_blocks: int
    storage_scalars: int
    storage_mb: float
    apply_flops: int
    mean_low_rank: float
    pack_ms: float


class CompiledDenseNearField:
    """Compiled C99 + OpenMP evaluator for target-grouped dense CSR blocks.

    Represents all ``n_panels`` self blocks and ``n_near_pairs`` touching/near
    blocks as contiguous ``(n_b, n_b)`` dense blocks grouped by target patch so
    an OpenMP parallel loop over target patches runs with zero write contention.
    """

    def __init__(
        self,
        n_panels: int,
        n_b: int,
        row_ptr: np.ndarray,
        src_panel: np.ndarray,
        blocks: np.ndarray,
        *,
        pack_ms: float = 0.0,
    ) -> None:
        self.n_panels = int(n_panels)
        self.n_b = int(n_b)
        self.row_ptr = np.ascontiguousarray(row_ptr, dtype=np.int32)
        self.src_panel = np.ascontiguousarray(src_panel, dtype=np.int32)
        self.is_complex = bool(np.iscomplexobj(blocks))
        self.blocks_re: np.ndarray
        self.blocks_im: np.ndarray
        self.blocks: np.ndarray | None
        if self.is_complex:
            self.blocks_re = np.ascontiguousarray(blocks.real, dtype=np.float64)
            self.blocks_im = np.ascontiguousarray(blocks.imag, dtype=np.float64)
            self.blocks = None
        else:
            blocks_f64 = np.ascontiguousarray(blocks, dtype=np.float64)
            self.blocks = blocks_f64
            self.blocks_re = blocks_f64
            self.blocks_im = np.empty(0, dtype=np.float64)

        n_blks = int(self.src_panel.size)
        c_stor = 2 if self.is_complex else 1
        c_flop = 4 if self.is_complex else 1
        stor_scalars = n_blks * c_stor * self.n_b * self.n_b
        apply_flops = n_blks * 2 * c_flop * self.n_b * self.n_b
        self.stats = CompiledNearFieldStats(
            mode="compiled_dense_csr",
            is_complex=self.is_complex,
            n_panels=self.n_panels,
            n_b=self.n_b,
            n_dense_blocks=n_blks,
            n_uv_blocks=0,
            n_row_id_blocks=0,
            storage_scalars=int(stor_scalars),
            storage_mb=float(stor_scalars * 8 / (1024.0 * 1024.0)),
            apply_flops=int(apply_flops),
            mean_low_rank=0.0,
            pack_ms=float(pack_ms),
        )

    @classmethod
    def from_operator(
        cls, op: CompressedBBQOperator
    ) -> CompiledDenseNearField:
        """Pack a scalar ``CompressedBBQOperator`` into dense CSR blocks.

        Expands every near block (self + touching/near) into an exact dense
        ``(n_b, n_b)`` block matching uncompressed Polar-Duffy near-field apply
        work and storage.
        """
        if op.spec.is_stokeslet:
            raise ValueError(
                "CompiledDenseNearField supports scalar kernels "
                "(laplace, yukawa, helmholtz) only"
            )
        t0 = time.perf_counter()
        n_p = op.surface.n_panels
        n_b = op.surface.n_b
        is_cplx = bool(
            np.iscomplexobj(op.self_blocks)
            or any(
                np.iscomplexobj(b.u_factor)
                or (b.v_factor is not None and np.iscomplexobj(b.v_factor))
                for b in op.near_blocks
            )
        )
        dt = np.dtype(np.complex128 if is_cplx else np.float64)

        # Accumulate per-(target, source) blocks cleanly (merges any split strips)
        per_target: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)}
            for i in range(n_p)
        ]
        for blk in op.near_blocks:
            if blk.rank == 0:
                continue
            mat = _expand_block_to_dense(blk, n_b, dt)
            i = int(blk.target_patch)
            j = int(blk.source_patch)
            if j in per_target[i]:
                per_target[i][j] += mat
            else:
                per_target[i][j] = mat

        n_blks = sum(len(d) for d in per_target)
        row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        src_panel = np.empty(n_blks, dtype=np.int32)
        blocks = np.empty((n_blks, n_b, n_b), dtype=dt)
        pos = 0
        for i in range(n_p):
            row_ptr[i] = pos
            for j in sorted(per_target[i].keys()):
                src_panel[pos] = j
                blocks[pos] = per_target[i][j]
                pos += 1
        row_ptr[n_p] = pos
        pack_ms = (time.perf_counter() - t0) * 1e3
        return cls(n_p, n_b, row_ptr, src_panel, blocks, pack_ms=pack_ms)

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> np.ndarray:
        """Apply the dense CSR near-field operator to ``density``."""
        n_p, n_b = self.n_panels, self.n_b
        n_tot = n_p * n_b
        vec = np.asarray(density).reshape(n_tot)
        vec_cplx = bool(np.iscomplexobj(vec))
        lib = _get_compiled_lib() if use_compiled else None

        if not self.is_complex and not vec_cplx:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            if lib is not None:
                y = np.empty(n_tot, dtype=np.float64)
                rc = lib.apply_dense_csr_f64(
                    n_p,
                    n_b,
                    _as_i32_ptr(self.row_ptr),
                    _as_i32_ptr(self.src_panel),
                    _as_f64_ptr(self.blocks_re),
                    _as_f64_ptr(x),
                    _as_f64_ptr(y),
                    int(n_threads),
                )
                if rc != 0:
                    raise MemoryError("Native dense CSR kernel failed to allocate")
                return y
            return self._apply_numpy_real(x)

        if not self.is_complex and vec_cplx:
            xr = np.ascontiguousarray(vec.real, dtype=np.float64)
            xi = np.ascontiguousarray(vec.imag, dtype=np.float64)
            return self.apply(xr, n_threads=n_threads, use_compiled=use_compiled) + (
                1j * self.apply(xi, n_threads=n_threads, use_compiled=use_compiled)
            )

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if lib is not None:
            yr = np.empty(n_tot, dtype=np.float64)
            yi = np.empty(n_tot, dtype=np.float64)
            rc = lib.apply_dense_csr_c128_split(
                n_p,
                n_b,
                _as_i32_ptr(self.row_ptr),
                _as_i32_ptr(self.src_panel),
                _as_f64_ptr(self.blocks_re),
                _as_f64_ptr(self.blocks_im),
                _as_f64_ptr(xr),
                _as_f64_ptr(xi),
                _as_f64_ptr(yr),
                _as_f64_ptr(yi),
                int(n_threads),
            )
            if rc != 0:
                raise MemoryError(
                    "Native complex dense CSR kernel failed to allocate"
                )
            return yr + 1j * yi
        return self._apply_numpy_complex(xc)

    def _apply_numpy_real(self, x: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for real dense CSR near-field apply."""
        n_p, n_b = self.n_panels, self.n_b
        xp = x.reshape(n_p, n_b)
        y = np.zeros((n_p, n_b), dtype=np.float64)
        for i in range(n_p):
            s, e = int(self.row_ptr[i]), int(self.row_ptr[i + 1])
            if e > s:
                y[i] = np.einsum(
                    "kab,kb->a",
                    self.blocks_re[s:e],
                    xp[self.src_panel[s:e]],
                )
        return y.reshape(n_p * n_b)

    def _apply_numpy_complex(self, x: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for complex dense CSR near-field apply."""
        n_p, n_b = self.n_panels, self.n_b
        xp = x.reshape(n_p, n_b)
        y = np.zeros((n_p, n_b), dtype=np.complex128)
        for i in range(n_p):
            s, e = int(self.row_ptr[i]), int(self.row_ptr[i + 1])
            if e > s:
                blks = self.blocks_re[s:e] + 1j * self.blocks_im[s:e]
                y[i] = np.einsum("kab,kb->a", blks, xp[self.src_panel[s:e]])
        return y.reshape(n_p * n_b)

    def benchmark_applies(
        self,
        density: np.ndarray,
        n_applies: int = 20,
        *,
        n_threads: int = 0,
        warmup: int = 2,
        use_compiled: bool = True,
    ) -> float:
        """Measure wall time in milliseconds for ``n_applies`` near applies."""
        for _ in range(max(0, int(warmup))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        t0 = time.perf_counter()
        for _ in range(max(1, int(n_applies))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        return (time.perf_counter() - t0) * 1e3


class CompiledHybridNearField:
    """Compiled C99 + OpenMP fused dense + low-rank hybrid near-field evaluator.

    Packs a direct-:math:`G_{\\mathrm{full}}`
    :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`
    into target-grouped CSR arrays combining:

    - Dense ``(n_b, n_b)`` blocks for self patches and high-rank edge-sharing
      pairs above ``dense_breakeven``, and
    - Low-rank blocks (either Row-ID ``skel/rest`` or contiguous ``U @ (V @ x)``)
      for vertex-sharing and near non-touching pairs below break-even.

    All three block classes targeting patch ``i`` execute inside a single fused
    OpenMP parallel loop over target patches with an L1-resident accumulator.
    """

    def __init__(
        self,
        *,
        n_panels: int,
        n_b: int,
        is_complex: bool,
        low_rank_format: LowRankFormat,
        dense_breakeven: float,
        d_row_ptr: np.ndarray,
        d_src: np.ndarray,
        d_blocks_re: np.ndarray,
        d_blocks_im: np.ndarray,
        uv_row_ptr: np.ndarray,
        uv_src: np.ndarray,
        uv_rank: np.ndarray,
        uv_v_off: np.ndarray,
        uv_u_off: np.ndarray,
        uv_v_re: np.ndarray,
        uv_v_im: np.ndarray,
        uv_u_re: np.ndarray,
        uv_u_im: np.ndarray,
        id_row_ptr: np.ndarray,
        id_src: np.ndarray,
        id_rank: np.ndarray,
        id_v_off: np.ndarray,
        id_t_off: np.ndarray,
        id_idx_off: np.ndarray,
        id_v_re: np.ndarray,
        id_v_im: np.ndarray,
        id_t_re: np.ndarray,
        id_t_im: np.ndarray,
        id_idx_data: np.ndarray,
        pack_ms: float = 0.0,
    ) -> None:
        self.n_panels = int(n_panels)
        self.n_b = int(n_b)
        self.is_complex = bool(is_complex)
        self.low_rank_format = low_rank_format
        self.dense_breakeven = float(dense_breakeven)

        self.d_row_ptr = np.ascontiguousarray(d_row_ptr, dtype=np.int32)
        self.d_src = np.ascontiguousarray(d_src, dtype=np.int32)
        self.d_blocks_re = np.ascontiguousarray(d_blocks_re, dtype=np.float64)
        self.d_blocks_im = np.ascontiguousarray(d_blocks_im, dtype=np.float64)

        self.uv_row_ptr = np.ascontiguousarray(uv_row_ptr, dtype=np.int32)
        self.uv_src = np.ascontiguousarray(uv_src, dtype=np.int32)
        self.uv_rank = np.ascontiguousarray(uv_rank, dtype=np.int32)
        self.uv_v_off = np.ascontiguousarray(uv_v_off, dtype=np.int64)
        self.uv_u_off = np.ascontiguousarray(uv_u_off, dtype=np.int64)
        self.uv_v_re = np.ascontiguousarray(uv_v_re, dtype=np.float64)
        self.uv_v_im = np.ascontiguousarray(uv_v_im, dtype=np.float64)
        self.uv_u_re = np.ascontiguousarray(uv_u_re, dtype=np.float64)
        self.uv_u_im = np.ascontiguousarray(uv_u_im, dtype=np.float64)

        self.id_row_ptr = np.ascontiguousarray(id_row_ptr, dtype=np.int32)
        self.id_src = np.ascontiguousarray(id_src, dtype=np.int32)
        self.id_rank = np.ascontiguousarray(id_rank, dtype=np.int32)
        self.id_v_off = np.ascontiguousarray(id_v_off, dtype=np.int64)
        self.id_t_off = np.ascontiguousarray(id_t_off, dtype=np.int64)
        self.id_idx_off = np.ascontiguousarray(id_idx_off, dtype=np.int64)
        self.id_v_re = np.ascontiguousarray(id_v_re, dtype=np.float64)
        self.id_v_im = np.ascontiguousarray(id_v_im, dtype=np.float64)
        self.id_t_re = np.ascontiguousarray(id_t_re, dtype=np.float64)
        self.id_t_im = np.ascontiguousarray(id_t_im, dtype=np.float64)
        self.id_idx_data = np.ascontiguousarray(id_idx_data, dtype=np.int32)

        c_stor = 2 if self.is_complex else 1
        c_flop = 4 if self.is_complex else 1
        n_d = int(self.d_src.size)
        n_uv = int(self.uv_src.size)
        n_id = int(self.id_src.size)
        real_entries = (
            int(self.d_blocks_re.size)
            + int(self.uv_v_re.size)
            + int(self.uv_u_re.size)
            + int(self.id_v_re.size)
            + int(self.id_t_re.size)
        )
        stor_scalars = c_stor * real_entries
        apply_flops = 2 * c_flop * real_entries
        all_lr_ranks = np.concatenate([self.uv_rank, self.id_rank])
        mean_lr = float(np.mean(all_lr_ranks)) if all_lr_ranks.size > 0 else 0.0
        self.stats = CompiledNearFieldStats(
            mode=f"compiled_hybrid_{low_rank_format}",
            is_complex=self.is_complex,
            n_panels=self.n_panels,
            n_b=self.n_b,
            n_dense_blocks=n_d,
            n_uv_blocks=n_uv,
            n_row_id_blocks=n_id,
            storage_scalars=int(stor_scalars),
            storage_mb=float(stor_scalars * 8 / (1024.0 * 1024.0)),
            apply_flops=int(apply_flops),
            mean_low_rank=mean_lr,
            pack_ms=float(pack_ms),
        )

    @classmethod
    def from_operator(
        cls,
        op: CompressedBBQOperator,
        *,
        low_rank_format: LowRankFormat = "row_id",
        dense_breakeven: float = 0.85,
    ) -> CompiledHybridNearField:
        """Pack a scalar ``CompressedBBQOperator`` into fused hybrid CSR.

        Parameters
        ----------
        op:
            Assembled scalar
            :class:`~volumential.fmm.compressed_bbq.CompressedBBQOperator`.
        low_rank_format:
            ``"row_id"`` preserves Row-ID ``(V, T, skel, rest)`` blocks with
            storage ``(2 * n_b - r) * r``; ``"uv"`` stores contiguous
            ``U @ (V @ x)`` blocks with storage ``2 * n_b * r``.
        dense_breakeven:
            Promote any low-rank block whose factor storage exceeds
            ``dense_breakeven * n_b ** 2`` into a single-pass dense block.
        """
        if op.spec.is_stokeslet:
            raise ValueError(
                "CompiledHybridNearField supports scalar kernels "
                "(laplace, yukawa, helmholtz) only"
            )
        if low_rank_format not in ("row_id", "uv"):
            raise ValueError(
                f"low_rank_format must be 'row_id' or 'uv', got {low_rank_format!r}"
            )
        t0 = time.perf_counter()
        n_p = op.surface.n_panels
        n_b = op.surface.n_b
        is_cplx = bool(
            np.iscomplexobj(op.self_blocks)
            or any(
                np.iscomplexobj(b.u_factor)
                or (b.v_factor is not None and np.iscomplexobj(b.v_factor))
                for b in op.near_blocks
            )
        )
        dt = np.dtype(np.complex128 if is_cplx else np.float64)
        dense_thresh = float(dense_breakeven) * float(n_b * n_b)

        dense_per_tgt: list[dict[int, np.ndarray]] = [
            {i: np.array(op.self_blocks[i], dtype=dt, copy=True)}
            for i in range(n_p)
        ]
        uv_per_tgt: list[list[tuple[int, np.ndarray, np.ndarray]]] = [
            [] for _ in range(n_p)
        ]
        id_per_tgt: list[
            list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = [[] for _ in range(n_p)]

        for blk in op.near_blocks:
            if blk.rank == 0:
                continue
            i = int(blk.target_patch)
            j = int(blk.source_patch)
            full_rows = _is_full_index(blk.row_idx, n_b)
            full_cols = _is_full_index(blk.col_idx, n_b)

            if (
                blk.is_dense_active
                or blk.v_factor is None
                or not (full_rows and full_cols)
            ):
                mat = _expand_block_to_dense(blk, n_b, dt)
                if j in dense_per_tgt[i]:
                    dense_per_tgt[i][j] += mat
                else:
                    dense_per_tgt[i][j] = mat
                continue

            r = int(blk.rank)
            has_id = blk.skel_rows is not None and blk.rest_rows is not None

            if low_rank_format == "row_id" and has_id:
                cost = (2 * n_b - r) * r
                if cost < dense_thresh:
                    assert blk.skel_rows is not None
                    assert blk.rest_rows is not None
                    v_arr = np.ascontiguousarray(blk.v_factor, dtype=dt)
                    t_arr = np.ascontiguousarray(blk.u_factor, dtype=dt)
                    sk = np.ascontiguousarray(blk.skel_rows, dtype=np.int32)
                    rs = np.ascontiguousarray(blk.rest_rows, dtype=np.int32)
                    id_per_tgt[i].append((j, v_arr, t_arr, sk, rs))
                    continue
            else:
                cost = 2 * n_b * r
                if cost < dense_thresh:
                    v_arr = np.ascontiguousarray(blk.v_factor, dtype=dt)
                    if has_id:
                        assert blk.skel_rows is not None
                        assert blk.rest_rows is not None
                        u_arr = np.zeros((n_b, r), dtype=dt)
                        u_arr[blk.skel_rows, np.arange(r)] = 1.0
                        if len(blk.rest_rows) > 0:
                            u_arr[blk.rest_rows, :] = blk.u_factor.astype(
                                dt, copy=False
                            )
                    else:
                        u_arr = np.ascontiguousarray(blk.u_factor, dtype=dt)
                    uv_per_tgt[i].append((j, v_arr, u_arr))
                    continue

            # Promote high-rank block to single-pass dense CSR
            mat = _expand_block_to_dense(blk, n_b, dt)
            if j in dense_per_tgt[i]:
                dense_per_tgt[i][j] += mat
            else:
                dense_per_tgt[i][j] = mat

        # Pack dense CSR
        n_d = sum(len(d) for d in dense_per_tgt)
        d_row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        d_src = np.empty(n_d, dtype=np.int32)
        d_blocks = np.empty((n_d, n_b, n_b), dtype=dt)
        pos = 0
        for i in range(n_p):
            d_row_ptr[i] = pos
            for j in sorted(dense_per_tgt[i].keys()):
                d_src[pos] = j
                d_blocks[pos] = dense_per_tgt[i][j]
                pos += 1
        d_row_ptr[n_p] = pos

        # Pack UV CSR
        n_uv = sum(len(lst) for lst in uv_per_tgt)
        uv_row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        uv_src = np.empty(n_uv, dtype=np.int32)
        uv_rank = np.empty(n_uv, dtype=np.int32)
        uv_v_off = np.empty(n_uv, dtype=np.int64)
        uv_u_off = np.empty(n_uv, dtype=np.int64)
        tot_uv_v = sum(v.size for lst in uv_per_tgt for _, v, _ in lst)
        tot_uv_u = sum(u.size for lst in uv_per_tgt for _, _, u in lst)
        uv_v_buf = np.empty(tot_uv_v, dtype=dt)
        uv_u_buf = np.empty(tot_uv_u, dtype=dt)
        pos = 0
        vo = 0
        uo = 0
        for i in range(n_p):
            uv_row_ptr[i] = pos
            for j, v_arr, u_arr in uv_per_tgt[i]:
                r = int(v_arr.shape[0])
                uv_src[pos] = j
                uv_rank[pos] = r
                uv_v_off[pos] = vo
                uv_u_off[pos] = uo
                nv = v_arr.size
                nu = u_arr.size
                uv_v_buf[vo : vo + nv] = v_arr.ravel()
                uv_u_buf[uo : uo + nu] = u_arr.ravel()
                vo += nv
                uo += nu
                pos += 1
        uv_row_ptr[n_p] = pos

        # Pack Row-ID CSR
        n_id = sum(len(lst) for lst in id_per_tgt)
        id_row_ptr = np.zeros(n_p + 1, dtype=np.int32)
        id_src = np.empty(n_id, dtype=np.int32)
        id_rank = np.empty(n_id, dtype=np.int32)
        id_v_off = np.empty(n_id, dtype=np.int64)
        id_t_off = np.empty(n_id, dtype=np.int64)
        id_idx_off = np.empty(n_id, dtype=np.int64)
        tot_id_v = sum(v.size for lst in id_per_tgt for _, v, _, _, _ in lst)
        tot_id_t = sum(t.size for lst in id_per_tgt for _, _, t, _, _ in lst)
        id_v_buf = np.empty(tot_id_v, dtype=dt)
        id_t_buf = np.empty(tot_id_t, dtype=dt)
        id_idx_buf = np.empty(n_id * n_b, dtype=np.int32)
        pos = 0
        vo = 0
        to = 0
        io = 0
        for i in range(n_p):
            id_row_ptr[i] = pos
            for j, v_arr, t_arr, sk, rs in id_per_tgt[i]:
                r = int(v_arr.shape[0])
                id_src[pos] = j
                id_rank[pos] = r
                id_v_off[pos] = vo
                id_t_off[pos] = to
                id_idx_off[pos] = io
                nv = v_arr.size
                nt = t_arr.size
                id_v_buf[vo : vo + nv] = v_arr.ravel()
                if nt > 0:
                    id_t_buf[to : to + nt] = t_arr.ravel()
                id_idx_buf[io : io + r] = sk
                if len(rs) > 0:
                    id_idx_buf[io + r : io + n_b] = rs
                vo += nv
                to += nt
                io += n_b
                pos += 1
        id_row_ptr[n_p] = pos

        def _split(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if is_cplx:
                return (
                    np.ascontiguousarray(arr.real, dtype=np.float64),
                    np.ascontiguousarray(arr.imag, dtype=np.float64),
                )
            return (
                np.ascontiguousarray(arr, dtype=np.float64),
                np.empty(0, dtype=np.float64),
            )

        d_re, d_im = _split(d_blocks)
        uv_vr, uv_vi = _split(uv_v_buf)
        uv_ur, uv_ui = _split(uv_u_buf)
        id_vr, id_vi = _split(id_v_buf)
        id_tr, id_ti = _split(id_t_buf)
        pack_ms = (time.perf_counter() - t0) * 1e3

        return cls(
            n_panels=n_p,
            n_b=n_b,
            is_complex=is_cplx,
            low_rank_format=low_rank_format,
            dense_breakeven=dense_breakeven,
            d_row_ptr=d_row_ptr,
            d_src=d_src,
            d_blocks_re=d_re,
            d_blocks_im=d_im,
            uv_row_ptr=uv_row_ptr,
            uv_src=uv_src,
            uv_rank=uv_rank,
            uv_v_off=uv_v_off,
            uv_u_off=uv_u_off,
            uv_v_re=uv_vr,
            uv_v_im=uv_vi,
            uv_u_re=uv_ur,
            uv_u_im=uv_ui,
            id_row_ptr=id_row_ptr,
            id_src=id_src,
            id_rank=id_rank,
            id_v_off=id_v_off,
            id_t_off=id_t_off,
            id_idx_off=id_idx_off,
            id_v_re=id_vr,
            id_v_im=id_vi,
            id_t_re=id_tr,
            id_t_im=id_ti,
            id_idx_data=id_idx_buf,
            pack_ms=pack_ms,
        )

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> np.ndarray:
        """Apply the fused hybrid dense + low-rank near-field operator."""
        n_p, n_b = self.n_panels, self.n_b
        n_tot = n_p * n_b
        vec = np.asarray(density).reshape(n_tot)
        vec_cplx = bool(np.iscomplexobj(vec))
        lib = _get_compiled_lib() if use_compiled else None

        if not self.is_complex and not vec_cplx:
            x = np.ascontiguousarray(vec, dtype=np.float64)
            if lib is not None:
                y = np.empty(n_tot, dtype=np.float64)
                rc = lib.apply_hybrid_csr_f64(
                    n_p,
                    n_b,
                    _as_i32_ptr(self.d_row_ptr),
                    _as_i32_ptr(self.d_src),
                    _as_f64_ptr(self.d_blocks_re),
                    _as_i32_ptr(self.uv_row_ptr),
                    _as_i32_ptr(self.uv_src),
                    _as_i32_ptr(self.uv_rank),
                    _as_i64_ptr(self.uv_v_off),
                    _as_i64_ptr(self.uv_u_off),
                    _as_f64_ptr(self.uv_v_re),
                    _as_f64_ptr(self.uv_u_re),
                    _as_i32_ptr(self.id_row_ptr),
                    _as_i32_ptr(self.id_src),
                    _as_i32_ptr(self.id_rank),
                    _as_i64_ptr(self.id_v_off),
                    _as_i64_ptr(self.id_t_off),
                    _as_i64_ptr(self.id_idx_off),
                    _as_f64_ptr(self.id_v_re),
                    _as_f64_ptr(self.id_t_re),
                    _as_i32_ptr(self.id_idx_data),
                    _as_f64_ptr(x),
                    _as_f64_ptr(y),
                    int(n_threads),
                )
                if rc != 0:
                    raise MemoryError("Native hybrid CSR kernel failed to allocate")
                return y
            return self._apply_numpy(x, complex_mode=False)

        if not self.is_complex and vec_cplx:
            xr = np.ascontiguousarray(vec.real, dtype=np.float64)
            xi = np.ascontiguousarray(vec.imag, dtype=np.float64)
            return self.apply(xr, n_threads=n_threads, use_compiled=use_compiled) + (
                1j * self.apply(xi, n_threads=n_threads, use_compiled=use_compiled)
            )

        xc = np.ascontiguousarray(vec, dtype=np.complex128)
        xr = np.ascontiguousarray(xc.real, dtype=np.float64)
        xi = np.ascontiguousarray(xc.imag, dtype=np.float64)
        if lib is not None:
            yr = np.empty(n_tot, dtype=np.float64)
            yi = np.empty(n_tot, dtype=np.float64)
            rc = lib.apply_hybrid_csr_c128_split(
                n_p,
                n_b,
                _as_i32_ptr(self.d_row_ptr),
                _as_i32_ptr(self.d_src),
                _as_f64_ptr(self.d_blocks_re),
                _as_f64_ptr(self.d_blocks_im),
                _as_i32_ptr(self.uv_row_ptr),
                _as_i32_ptr(self.uv_src),
                _as_i32_ptr(self.uv_rank),
                _as_i64_ptr(self.uv_v_off),
                _as_i64_ptr(self.uv_u_off),
                _as_f64_ptr(self.uv_v_re),
                _as_f64_ptr(self.uv_v_im),
                _as_f64_ptr(self.uv_u_re),
                _as_f64_ptr(self.uv_u_im),
                _as_i32_ptr(self.id_row_ptr),
                _as_i32_ptr(self.id_src),
                _as_i32_ptr(self.id_rank),
                _as_i64_ptr(self.id_v_off),
                _as_i64_ptr(self.id_t_off),
                _as_i64_ptr(self.id_idx_off),
                _as_f64_ptr(self.id_v_re),
                _as_f64_ptr(self.id_v_im),
                _as_f64_ptr(self.id_t_re),
                _as_f64_ptr(self.id_t_im),
                _as_i32_ptr(self.id_idx_data),
                _as_f64_ptr(xr),
                _as_f64_ptr(xi),
                _as_f64_ptr(yr),
                _as_f64_ptr(yi),
                int(n_threads),
            )
            if rc != 0:
                raise MemoryError(
                    "Native complex hybrid CSR kernel failed to allocate"
                )
            return yr + 1j * yi
        return self._apply_numpy(xc, complex_mode=True)

    def _apply_numpy(self, x: np.ndarray, *, complex_mode: bool) -> np.ndarray:
        """Pure-NumPy fallback matching the compiled hybrid CSR kernel."""
        n_p, n_b = self.n_panels, self.n_b
        dt = np.complex128 if complex_mode else np.float64
        xp = x.reshape(n_p, n_b).astype(dt, copy=False)
        y = np.zeros((n_p, n_b), dtype=dt)

        def _view(re: np.ndarray, im: np.ndarray, s: int, e: int) -> np.ndarray:
            return (re[s:e] + 1j * im[s:e]) if complex_mode else re[s:e]

        for i in range(n_p):
            ds, de = int(self.d_row_ptr[i]), int(self.d_row_ptr[i + 1])
            for b in range(ds, de):
                blk = (
                    self.d_blocks_re[b] + 1j * self.d_blocks_im[b]
                    if complex_mode
                    else self.d_blocks_re[b]
                )
                y[i] += blk @ xp[self.d_src[b]]

            us, ue = int(self.uv_row_ptr[i]), int(self.uv_row_ptr[i + 1])
            for k in range(us, ue):
                r = int(self.uv_rank[k])
                vo = int(self.uv_v_off[k])
                uo = int(self.uv_u_off[k])
                vk = _view(
                    self.uv_v_re, self.uv_v_im, vo, vo + r * n_b
                ).reshape(r, n_b)
                uk = _view(
                    self.uv_u_re, self.uv_u_im, uo, uo + n_b * r
                ).reshape(n_b, r)
                y[i] += uk @ (vk @ xp[self.uv_src[k]])

            is_, ie = int(self.id_row_ptr[i]), int(self.id_row_ptr[i + 1])
            for k in range(is_, ie):
                r = int(self.id_rank[k])
                n_rest = n_b - r
                vo = int(self.id_v_off[k])
                to = int(self.id_t_off[k])
                io = int(self.id_idx_off[k])
                vk = _view(
                    self.id_v_re, self.id_v_im, vo, vo + r * n_b
                ).reshape(r, n_b)
                z = vk @ xp[self.id_src[k]]
                skel = self.id_idx_data[io : io + r]
                y[i, skel] += z
                if n_rest > 0:
                    rest = self.id_idx_data[io + r : io + n_b]
                    tk = _view(
                        self.id_t_re, self.id_t_im, to, to + n_rest * r
                    ).reshape(n_rest, r)
                    y[i, rest] += tk @ z

        return y.reshape(n_p * n_b)

    def benchmark_applies(
        self,
        density: np.ndarray,
        n_applies: int = 20,
        *,
        n_threads: int = 0,
        warmup: int = 2,
        use_compiled: bool = True,
    ) -> float:
        """Measure wall time in milliseconds for ``n_applies`` hybrid applies."""
        for _ in range(max(0, int(warmup))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        t0 = time.perf_counter()
        for _ in range(max(1, int(n_applies))):
            _ = self.apply(density, n_threads=n_threads, use_compiled=use_compiled)
        return (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# 3. Compiled Panel-Excluding Far-Field Evaluator & Combined BIE Operator
# ---------------------------------------------------------------------------


def _pack_far_csr(
    far_neighbors: tuple[tuple[int, ...], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack per-panel far-neighbor lists into contiguous ``(row_ptr, src)``."""
    n_p = len(far_neighbors)
    n_tot = sum(len(nbrs) for nbrs in far_neighbors)
    row_ptr = np.zeros(n_p + 1, dtype=np.int32)
    src = np.empty(n_tot, dtype=np.int32)
    pos = 0
    for i, nbrs in enumerate(far_neighbors):
        row_ptr[i] = pos
        k = len(nbrs)
        if k > 0:
            src[pos : pos + k] = np.asarray(nbrs, dtype=np.int32)
            pos += k
    row_ptr[n_p] = pos
    return row_ptr, src


class CompiledFarFieldDirect:
    """Compiled C99 + OpenMP direct far-field evaluator excluding near panels.

    Evaluates :math:`\\beta D_{\\mathrm{far}} + \\gamma S_{\\mathrm{far}}`
    for scalar Laplace, Yukawa, and Helmholtz kernels on all non-near panel
    pairs in a single fused OpenMP loop with exact parity to
    :meth:`~volumential.fmm.compressed_bbq.CompressedBBQOperator.apply_far`
    in direct-:math:`G_{\\mathrm{full}}`
    mode.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        far_neighbors: tuple[tuple[int, ...], ...],
        *,
        kernel_family: KernelFamily,
        param: float = 0.0,
        beta_dl: complex | float = 1.0,
        gamma_sl: complex | float = 0.0,
    ) -> None:
        if kernel_family not in _FAMILY_TO_CODE:
            raise ValueError(
                f"CompiledFarFieldDirect supports laplace/yukawa/helmholtz, "
                f"got {kernel_family!r}"
            )
        self.surface = surface
        self.kernel_family: KernelFamily = kernel_family
        self.kernel_code = _FAMILY_TO_CODE[kernel_family]
        self.param = float(param)
        self.beta_dl = complex(beta_dl)
        self.gamma_sl = complex(gamma_sl)
        self.is_complex = bool(
            kernel_family == "helmholtz"
            or self.beta_dl.imag != 0.0
            or self.gamma_sl.imag != 0.0
        )
        self.far_neighbors = far_neighbors
        self.far_row_ptr, self.far_src = _pack_far_csr(far_neighbors)

        nodes = surface.nodes
        nrms = surface.normals
        self._x = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._y = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._z = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._nx = np.ascontiguousarray(nrms[:, 0], dtype=np.float64)
        self._ny = np.ascontiguousarray(nrms[:, 1], dtype=np.float64)
        self._nz = np.ascontiguousarray(nrms[:, 2], dtype=np.float64)
        self._weights = np.ascontiguousarray(surface.quad_weights, dtype=np.float64)

    @classmethod
    def from_operator(
        cls,
        op: CompressedBBQOperator,
        *,
        beta_dl: complex | float | None = None,
        gamma_sl: complex | float | None = None,
    ) -> CompiledFarFieldDirect:
        """Build a :class:`CompiledFarFieldDirect` matching ``op``."""
        if op.config.windowed_dmk:
            raise ValueError(
                "CompiledFarFieldDirect requires direct-G_full mode "
                "(windowed_dmk=False)"
            )
        if beta_dl is None and gamma_sl is None:
            beta_dl = 1.0 if op.spec.is_double else 0.0
            gamma_sl = 0.0 if op.spec.is_double else 1.0
        return cls(
            op.surface,
            op._far_neighbors,
            kernel_family=op.spec.family,
            param=op.spec.param,
            beta_dl=0.0 if beta_dl is None else beta_dl,
            gamma_sl=0.0 if gamma_sl is None else gamma_sl,
        )

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> np.ndarray:
        """Evaluate the panel-excluding far-field layer potential on ``density``."""
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        n_tot = n_p * n_b
        vec = np.asarray(density).reshape(n_tot)
        vec_cplx = bool(np.iscomplexobj(vec))
        lib = _get_compiled_lib() if use_compiled else None

        if not self.is_complex and not vec_cplx:
            sw = np.ascontiguousarray(
                vec.astype(np.float64, copy=False) * self._weights,
                dtype=np.float64,
            )
            if lib is not None:
                out = np.empty(n_tot, dtype=np.float64)
                lib.apply_far_direct_f64(
                    n_p,
                    n_b,
                    self.kernel_code,
                    self.param,
                    float(self.beta_dl.real),
                    float(self.gamma_sl.real),
                    _as_i32_ptr(self.far_row_ptr),
                    _as_i32_ptr(self.far_src),
                    _as_f64_ptr(self._x),
                    _as_f64_ptr(self._y),
                    _as_f64_ptr(self._z),
                    _as_f64_ptr(self._nx),
                    _as_f64_ptr(self._ny),
                    _as_f64_ptr(self._nz),
                    _as_f64_ptr(sw),
                    _as_f64_ptr(out),
                    int(n_threads),
                )
                return out
            return self._apply_numpy(vec)

        if not self.is_complex and vec_cplx:
            return self.apply(
                vec.real, n_threads=n_threads, use_compiled=use_compiled
            ) + 1j * self.apply(
                vec.imag, n_threads=n_threads, use_compiled=use_compiled
            )

        if self.kernel_family == "helmholtz" and lib is not None:
            swc = vec.astype(np.complex128, copy=False) * self._weights
            sw_re = np.ascontiguousarray(swc.real, dtype=np.float64)
            sw_im = np.ascontiguousarray(swc.imag, dtype=np.float64)
            out_re = np.empty(n_tot, dtype=np.float64)
            out_im = np.empty(n_tot, dtype=np.float64)
            lib.apply_far_direct_c128_split(
                n_p,
                n_b,
                self.param,
                float(self.beta_dl.real),
                float(self.beta_dl.imag),
                float(self.gamma_sl.real),
                float(self.gamma_sl.imag),
                _as_i32_ptr(self.far_row_ptr),
                _as_i32_ptr(self.far_src),
                _as_f64_ptr(self._x),
                _as_f64_ptr(self._y),
                _as_f64_ptr(self._z),
                _as_f64_ptr(self._nx),
                _as_f64_ptr(self._ny),
                _as_f64_ptr(self._nz),
                _as_f64_ptr(sw_re),
                _as_f64_ptr(sw_im),
                _as_f64_ptr(out_re),
                _as_f64_ptr(out_im),
                int(n_threads),
            )
            return out_re + 1j * out_im

        return self._apply_numpy(vec)

    def _apply_numpy(self, vec: np.ndarray) -> np.ndarray:
        """Pure-NumPy fallback for panel-excluding direct far-field apply."""
        n_p = self.surface.n_panels
        n_b = self.surface.n_b
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        sw = (vec.astype(dt, copy=False) * self._weights).reshape(n_p, n_b)
        out = np.zeros((n_p, n_b), dtype=dt)
        do_dl = abs(self.beta_dl) > 0.0
        do_sl = abs(self.gamma_sl) > 0.0
        spec_dl = BBQKernelSpec(self.kernel_family, "double", self.param)
        spec_sl = BBQKernelSpec(self.kernel_family, "single", self.param)
        for i in range(n_p):
            f_idx = self.far_neighbors[i]
            if not f_idx:
                continue
            f_arr = np.asarray(f_idx, dtype=np.int32)
            ti = self.surface.panel_nodes[i]
            s_pts = self.surface.panel_nodes[f_arr].reshape(-1, 3)
            s_w = sw[f_arr].reshape(-1)
            diff = ti[:, None, :] - s_pts[None, :, :]
            if do_dl:
                s_nrm = self.surface.panel_normals[f_arr].reshape(-1, 3)[None, :, :]
                k_dl = eval_windowed_kernel(diff, s_nrm, spec_dl, part="full")
                b_val = self.beta_dl if is_cplx else float(self.beta_dl.real)
                out[i] += b_val * (k_dl @ s_w)
            if do_sl:
                k_sl = eval_windowed_kernel(diff, None, spec_sl, part="full")
                g_val = self.gamma_sl if is_cplx else float(self.gamma_sl.real)
                out[i] += g_val * (k_sl @ s_w)
        return out.reshape(n_p * n_b)


class CompiledSurfaceBIEOperator:
    """Compiled second-kind surface BIE operator ``alpha*I + beta*D + gamma*S``.

    Combines compiled near-field evaluation (:class:`CompiledHybridNearField`
    or :class:`CompiledDenseNearField`) with :class:`CompiledFarFieldDirect`
    for fast GMRES solves with separate near/far wall-time telemetry.
    """

    def __init__(
        self,
        *,
        alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        near_mode: NearBackendMode = "hybrid",
        low_rank_format: LowRankFormat = "row_id",
        dense_breakeven: float = 0.85,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        ref_op = op_dl if op_dl is not None else op_sl
        if ref_op is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if op_dl is not None and op_sl is not None:
            if op_dl.surface.n_nodes != op_sl.surface.n_nodes:
                raise ValueError("op_dl and op_sl must share the same surface")
            if op_dl._far_neighbors != op_sl._far_neighbors:
                raise ValueError("op_dl and op_sl must share the same far lists")

        self.surface = ref_op.surface
        self.spec = ref_op.spec
        self.alpha = complex(alpha)
        self.beta = complex(beta) if op_dl is not None else 0.0j
        self.gamma = complex(gamma) if op_sl is not None else 0.0j
        self.n_threads = int(n_threads)
        self.use_compiled = bool(use_compiled)
        self.is_complex = bool(
            ref_op.spec.is_complex
            or self.alpha.imag != 0.0
            or self.beta.imag != 0.0
            or self.gamma.imag != 0.0
        )

        def _pack_near(
            op: CompressedBBQOperator | None,
        ) -> CompiledHybridNearField | CompiledDenseNearField | None:
            if op is None:
                return None
            if near_mode == "dense":
                return CompiledDenseNearField.from_operator(op)
            return CompiledHybridNearField.from_operator(
                op,
                low_rank_format=low_rank_format,
                dense_breakeven=dense_breakeven,
            )

        self.near_dl = _pack_near(op_dl) if abs(self.beta) > 0.0 else None
        self.near_sl = _pack_near(op_sl) if abs(self.gamma) > 0.0 else None
        self.far = CompiledFarFieldDirect(
            self.surface,
            ref_op._far_neighbors,
            kernel_family=ref_op.spec.family,
            param=ref_op.spec.param,
            beta_dl=self.beta,
            gamma_sl=self.gamma,
        )

        self.total_near_ms: float = 0.0
        self.total_far_ms: float = 0.0
        self.n_matvecs: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated near/far apply timers and matvec counter."""
        self.total_near_ms = 0.0
        self.total_far_ms = 0.0
        self.n_matvecs = 0

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """Apply ``alpha * x + beta * D[x] + gamma * S[x]``."""
        vec = np.asarray(x).reshape(self.surface.n_nodes)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        a_val: Any = self.alpha if is_cplx else float(self.alpha.real)
        b_val: Any = self.beta if is_cplx else float(self.beta.real)
        g_val: Any = self.gamma if is_cplx else float(self.gamma.real)
        out = a_val * vec

        t0 = time.perf_counter()
        if self.near_dl is not None:
            out = out + b_val * self.near_dl.apply(
                vec, n_threads=self.n_threads, use_compiled=self.use_compiled
            )
        if self.near_sl is not None:
            out = out + g_val * self.near_sl.apply(
                vec, n_threads=self.n_threads, use_compiled=self.use_compiled
            )
        self.total_near_ms += (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        out = out + self.far.apply(
            vec, n_threads=self.n_threads, use_compiled=self.use_compiled
        )
        self.total_far_ms += (time.perf_counter() - t1) * 1e3
        self.n_matvecs += 1
        return out


# ---------------------------------------------------------------------------
# 4. Two-Level Spectral Coarse-Grid Surface BIE Preconditioner
# ---------------------------------------------------------------------------


def build_spectral_grid_transfer_1d(
    q_fine: int, q_coarse: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 1D Gauss--Legendre restriction ``R_1d`` and prolongation ``P_1d``.

    - ``P_1d`` of shape ``(q_fine, q_coarse)`` performs exact Lagrange
      interpolation from the ``q_coarse`` coarse Gauss--Legendre nodes to the
      ``q_fine`` fine nodes.
    - ``R_1d`` of shape ``(q_coarse, q_fine)`` performs exact
      :math:`L^2([-1, 1])`-orthogonal spectral projection onto Legendre modes
      :math:`0, \\dots, q_{\\mathrm{coarse}} - 1` evaluated at the coarse nodes.

    Satisfies ``R_1d @ P_1d == I`` to machine precision and makes
    ``P_1d @ R_1d`` an exact :math:`L^2([-1, 1])`-orthogonal projector.
    """
    if q_coarse < 2:
        raise ValueError(f"q_coarse must be >= 2, got {q_coarse!r}")
    if q_fine <= q_coarse:
        raise ValueError(
            f"q_fine ({q_fine}) must be strictly greater than q_coarse ({q_coarse})"
        )
    x_f, w_f = leggauss(q_fine)
    x_c, _ = leggauss(q_coarse)
    norm_scale = np.sqrt(
        (2.0 * np.arange(q_coarse, dtype=np.float64) + 1.0) * 0.5
    )
    v_f = legvander(x_f, q_coarse - 1) * norm_scale[None, :]
    v_c = legvander(x_c, q_coarse - 1) * norm_scale[None, :]
    # Exact L2 projection onto degree-(q_coarse-1) Legendre basis at coarse nodes
    r_1d = np.ascontiguousarray(v_c @ (v_f.T * w_f[None, :]), dtype=np.float64)
    p_1d_raw, _ = lagrange_1d_val_deriv(x_c, x_f)
    p_1d = np.ascontiguousarray(p_1d_raw, dtype=np.float64)
    return r_1d, p_1d


def restrict_patch_field(field: np.ndarray, r_1d: np.ndarray) -> np.ndarray:
    """Separably restrict a nodal patch field from ``q_fine`` to ``q_coarse``."""
    q_c, q_f = r_1d.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_f * q_f)
    grid = arr.reshape(n_p, q_f, q_f)
    out = np.matmul(np.matmul(r_1d, grid), r_1d.T)
    return out.reshape(n_p * q_c * q_c)


def prolongate_patch_field(field: np.ndarray, p_1d: np.ndarray) -> np.ndarray:
    """Separably prolongate a nodal patch field from ``q_coarse`` to ``q_fine``."""
    q_f, q_c = p_1d.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_c * q_c)
    grid = arr.reshape(n_p, q_c, q_c)
    out = np.matmul(np.matmul(p_1d, grid), p_1d.T)
    return out.reshape(n_p * q_f * q_f)


def _sample_coarse_patch_geometry(
    surface: IntrinsicPatchSurface, q_coarse: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact intrinsic coarse patch ``(nodes, normals, weights)``."""
    x_c, w_c = leggauss(q_coarse)
    gu, gv = np.meshgrid(x_c, x_c, indexing="ij")
    u_c = gu.ravel()
    v_c = gv.ravel()
    w2d = (w_c[:, None] * w_c[None, :]).ravel()
    lu, du = lagrange_1d_val_deriv(surface.gl_x, u_c)
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, v_c)
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(p_grid, lu, du, lv, dv)
    weights = jac * w2d[None, :]
    return (
        np.ascontiguousarray(coords.reshape(-1, 3), dtype=np.float64),
        np.ascontiguousarray(nrms.reshape(-1, 3), dtype=np.float64),
        np.ascontiguousarray(weights.reshape(-1), dtype=np.float64),
    )


def _project_block_to_coarse(
    blk: CompressedBlock,
    r_2d: np.ndarray,
    p_2d: np.ndarray,
    dt: np.dtype[Any],
) -> np.ndarray:
    """Compute exact Galerkin coarse block ``R_2d @ B @ P_2d``."""
    n_c = r_2d.shape[0]
    if blk.rank == 0:
        return np.zeros((n_c, n_c), dtype=dt)
    p_col = p_2d[blk.col_idx, :]
    if blk.is_dense_active or blk.v_factor is None:
        r_row = r_2d[:, blk.row_idx]
        u = blk.u_factor.astype(dt, copy=False)
        return (r_row @ u) @ p_col
    v = blk.v_factor.astype(dt, copy=False)
    vp = v @ p_col
    if blk.skel_rows is not None and blk.rest_rows is not None:
        ru = r_2d[:, blk.skel_rows].astype(dt, copy=True)
        if len(blk.rest_rows) > 0:
            ru = ru + r_2d[:, blk.rest_rows] @ blk.u_factor.astype(dt, copy=False)
        return ru @ vp
    ru = r_2d[:, blk.row_idx] @ blk.u_factor.astype(dt, copy=False)
    return ru @ vp


@dataclass(frozen=True)
class TwoLevelPreconditionerStats:
    """Setup timing and compression stats for two-level coarse preconditioning."""

    q_fine: int
    q_coarse: int
    n_fine_dofs: int
    n_coarse_dofs: int
    dof_reduction_ratio: float
    coarse_far_eval_ms: float
    coarse_near_project_ms: float
    coarse_lu_ms: float
    self_inv_ms: float
    total_setup_ms: float
    coarse_matrix_mb: float
    use_self_smoother: bool


class TwoLevelCoarseBIEPreconditioner:
    """Two-level spectral coarse-grid right preconditioner for 3D surface BIEs.

    Restricts fine patch densities from ``q_fine`` to ``q_coarse`` Legendre
    modes via exact separable 1D :math:`L^2`-orthogonal restriction :math:`R`,
    solves the small Galerkin/Nystrom coarse BIE system :math:`A_c` via dense
    LU, and combines the prolongated coarse solve with a high-frequency
    complement smoother:

    .. math::

        M^{-1} r = P A_c^{-1} R r + S_{\\mathrm{hi}} (I - P R) r,

    where :math:`S_{\\mathrm{hi}} = D_{\\mathrm{self}}^{-1}` (exact per-patch
    self-block inverse) when ``use_self_smoother=True`` or
    :math:`\\alpha^{-1} I` (pure Nystrom two-grid) when ``False``.
    """

    def __init__(
        self,
        *,
        alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t_all0 = time.perf_counter()
        ref_op = op_dl if op_dl is not None else op_sl
        if ref_op is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if ref_op.config.windowed_dmk:
            raise ValueError(
                "TwoLevelCoarseBIEPreconditioner requires direct-G_full mode "
                "(windowed_dmk=False)"
            )
        if ref_op.spec.is_stokeslet:
            raise ValueError(
                "TwoLevelCoarseBIEPreconditioner supports scalar kernels "
                "(laplace, yukawa, helmholtz) only"
            )

        self.surface = ref_op.surface
        self.q_fine = self.surface.quad_order
        self.q_coarse = int(q_coarse)
        self.n_panels = self.surface.n_panels
        self.n_b = self.surface.n_b
        self.n_c = self.q_coarse * self.q_coarse
        self.n_fine_dofs = self.surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.alpha = complex(alpha)
        self.beta = complex(beta) if op_dl is not None else 0.0j
        self.gamma = complex(gamma) if op_sl is not None else 0.0j
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = bool(
            ref_op.spec.is_complex
            or self.alpha.imag != 0.0
            or self.beta.imag != 0.0
            or self.gamma.imag != 0.0
        )
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)

        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = np.ascontiguousarray(np.kron(self.r_1d, self.r_1d), dtype=np.float64)
        p_2d = np.ascontiguousarray(np.kron(self.p_1d, self.p_1d), dtype=np.float64)

        # 1. Assemble coarse far-field matrix on coarse intrinsic patch nodes
        t_far0 = time.perf_counter()
        c_nodes, c_nrms, c_weights = _sample_coarse_patch_geometry(
            self.surface, self.q_coarse
        )
        far_row_ptr, far_src = _pack_far_csr(ref_op._far_neighbors)
        a_coarse = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)

        lib = _get_compiled_lib() if use_compiled else None
        xc = np.ascontiguousarray(c_nodes[:, 0], dtype=np.float64)
        yc = np.ascontiguousarray(c_nodes[:, 1], dtype=np.float64)
        zc = np.ascontiguousarray(c_nodes[:, 2], dtype=np.float64)
        nxc = np.ascontiguousarray(c_nrms[:, 0], dtype=np.float64)
        nyc = np.ascontiguousarray(c_nrms[:, 1], dtype=np.float64)
        nzc = np.ascontiguousarray(c_nrms[:, 2], dtype=np.float64)

        if lib is not None and not self.is_complex:
            lib.build_coarse_far_matrix_f64(
                self.n_panels,
                self.n_c,
                _FAMILY_TO_CODE[ref_op.spec.family],
                float(ref_op.spec.param),
                float(self.beta.real),
                float(self.gamma.real),
                _as_i32_ptr(far_row_ptr),
                _as_i32_ptr(far_src),
                _as_f64_ptr(xc),
                _as_f64_ptr(yc),
                _as_f64_ptr(zc),
                _as_f64_ptr(nxc),
                _as_f64_ptr(nyc),
                _as_f64_ptr(nzc),
                _as_f64_ptr(c_weights),
                _as_f64_ptr(a_coarse),
                int(n_threads),
            )
        elif lib is not None and ref_op.spec.family == "helmholtz":
            mat_f64 = a_coarse.view(np.float64)
            lib.build_coarse_far_matrix_c128(
                self.n_panels,
                self.n_c,
                float(ref_op.spec.param),
                float(self.beta.real),
                float(self.beta.imag),
                float(self.gamma.real),
                float(self.gamma.imag),
                _as_i32_ptr(far_row_ptr),
                _as_i32_ptr(far_src),
                _as_f64_ptr(xc),
                _as_f64_ptr(yc),
                _as_f64_ptr(zc),
                _as_f64_ptr(nxc),
                _as_f64_ptr(nyc),
                _as_f64_ptr(nzc),
                _as_f64_ptr(c_weights),
                _as_f64_ptr(mat_f64),
                int(n_threads),
            )
        else:
            # Pure-NumPy fallback
            c_pnodes = c_nodes.reshape(self.n_panels, self.n_c, 3)
            c_pnrms = c_nrms.reshape(self.n_panels, self.n_c, 3)
            c_pw = c_weights.reshape(self.n_panels, self.n_c)
            spec_dl = BBQKernelSpec(ref_op.spec.family, "double", ref_op.spec.param)
            spec_sl = BBQKernelSpec(ref_op.spec.family, "single", ref_op.spec.param)
            b_val: Any = self.beta if self.is_complex else float(self.beta.real)
            g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
            for i in range(self.n_panels):
                f_idx = ref_op._far_neighbors[i]
                if not f_idx:
                    continue
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                ti = c_pnodes[i]
                f_arr = np.asarray(f_idx, dtype=np.int32)
                s_pts = c_pnodes[f_arr].reshape(-1, 3)
                s_w = c_pw[f_arr].reshape(-1)
                diff = ti[:, None, :] - s_pts[None, :, :]
                k_tot = np.zeros((self.n_c, len(s_pts)), dtype=dt)
                if abs(self.beta) > 0.0:
                    s_nrm = c_pnrms[f_arr].reshape(-1, 3)[None, :, :]
                    k_tot += b_val * eval_windowed_kernel(
                        diff, s_nrm, spec_dl, part="full"
                    )
                if abs(self.gamma) > 0.0:
                    k_tot += g_val * eval_windowed_kernel(
                        diff, None, spec_sl, part="full"
                    )
                k_tot *= s_w[None, :]
                for loc_k, j in enumerate(f_idx):
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] = k_tot[
                        :, loc_k * self.n_c : (loc_k + 1) * self.n_c
                    ]
        coarse_far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. Exact Galerkin projection of fine near-field blocks into A_coarse
        t_near0 = time.perf_counter()
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        b_val2: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val2: Any = self.gamma if self.is_complex else float(self.gamma.real)

        # Diagonal alpha * I_c
        diag_idx = np.arange(self.n_coarse_dofs)
        a_coarse[diag_idx, diag_idx] += a_val

        # Self blocks + near blocks for DL and SL
        ops_with_coeff: list[tuple[CompressedBBQOperator, Any]] = []
        if op_dl is not None and abs(self.beta) > 0.0:
            ops_with_coeff.append((op_dl, b_val2))
        if op_sl is not None and abs(self.gamma) > 0.0:
            ops_with_coeff.append((op_sl, g_val2))

        for op_cur, coeff in ops_with_coeff:
            # Batched self-block projection: (n_p, n_c, n_c) via BLAS matmul
            sb = op_cur.self_blocks.astype(dt, copy=False)
            sb_c = np.matmul(np.matmul(r_2d, sb), p_2d)
            for i in range(self.n_panels):
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                a_coarse[i0:i1, i0:i1] += coeff * sb_c[i]
            for blk in op_cur.near_blocks:
                if blk.rank == 0:
                    continue
                i0 = int(blk.target_patch) * self.n_c
                j0 = int(blk.source_patch) * self.n_c
                blk_c = _project_block_to_coarse(blk, r_2d, p_2d, dt)
                a_coarse[i0 : i0 + self.n_c, j0 : j0 + self.n_c] += coeff * blk_c
        coarse_near_ms = (time.perf_counter() - t_near0) * 1e3

        # 3. Dense LU factorization of small coarse matrix A_c
        coarse_mb = float(a_coarse.nbytes / (1024.0 * 1024.0))
        t_lu0 = time.perf_counter()
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        coarse_lu_ms = (time.perf_counter() - t_lu0) * 1e3

        # 4. Optional exact per-patch self-block high-frequency smoother
        t_si0 = time.perf_counter()
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            eye_b = np.eye(self.n_b, dtype=dt)[None, :, :]
            d_self = a_val * np.broadcast_to(
                eye_b, (self.n_panels, self.n_b, self.n_b)
            ).copy()
            for op_cur, coeff in ops_with_coeff:
                d_self += coeff * op_cur.self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self_inv_ms = (time.perf_counter() - t_si0) * 1e3

        total_setup_ms = (time.perf_counter() - t_all0) * 1e3
        self.stats = TwoLevelPreconditionerStats(
            q_fine=self.q_fine,
            q_coarse=self.q_coarse,
            n_fine_dofs=self.n_fine_dofs,
            n_coarse_dofs=self.n_coarse_dofs,
            dof_reduction_ratio=float(self.n_fine_dofs) / float(self.n_coarse_dofs),
            coarse_far_eval_ms=float(coarse_far_ms),
            coarse_near_project_ms=float(coarse_near_ms),
            coarse_lu_ms=float(coarse_lu_ms),
            self_inv_ms=float(self_inv_ms),
            total_setup_ms=float(total_setup_ms),
            coarse_matrix_mb=coarse_mb,
            use_self_smoother=self.use_self_smoother,
        )
        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the two-level preconditioner ``M^{-1} r``."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)

        r_c = restrict_patch_field(v_in, self.r_1d)
        if is_cplx and not self.is_complex:
            z_c = sla.lu_solve(
                self._lu_piv, r_c.real, check_finite=False
            ) + 1j * sla.lu_solve(self._lu_piv, r_c.imag, check_finite=False)
        else:
            z_c = sla.lu_solve(self._lu_piv, r_c, check_finite=False)

        z_coarse = prolongate_patch_field(z_c, self.p_1d)
        r_high = v_in - prolongate_patch_field(r_c, self.p_1d)

        if self._self_inv is not None:
            z_high = np.matmul(
                self._self_inv,
                r_high.reshape(self.n_panels, self.n_b, 1),
            ).reshape(self.n_fine_dofs)
        else:
            inv_alpha: Any = (
                (1.0 / self.alpha) if is_cplx else float(1.0 / self.alpha.real)
            )
            z_high = inv_alpha * r_high

        out = z_coarse + z_high
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out


# ---------------------------------------------------------------------------
# 5. GMRES Driver, Smooth Torus Helper & Honest Benchmark Harnesses
# ---------------------------------------------------------------------------


def make_smooth_torus_patch_surface(
    n_u: int = 20,
    n_v: int = 10,
    quad_order: int = 12,
    *,
    major_radius: float = 1.0,
    minor_radius: float = 0.5,
) -> IntrinsicPatchSurface:
    """Build a smooth circular-cross-section torus patch surface.

    Parameters
    ----------
    n_u:
        Number of patches around the toroidal direction.
    n_v:
        Number of patches around the poloidal direction.
    quad_order:
        Per-axis Gauss--Legendre quadrature order ``q`` per patch.
    major_radius:
        Major torus radius :math:`R`.
    minor_radius:
        Minor tube radius :math:`r < R`.
    """
    surf = make_wavy_torus_patch_surface(
        n_u=n_u,
        n_v=n_v,
        quad_order=quad_order,
        major_radius=major_radius,
        minor_radius=minor_radius,
        wave_amp=0.0,
        wave_m=1,
        wave_n=1,
    )
    return IntrinsicPatchSurface(
        name=(
            f"smooth_torus_R{major_radius:g}_r{minor_radius:g}"
            f"_{n_u}x{n_v}_q{quad_order}"
        ),
        n_panels=surf.n_panels,
        quad_order=surf.quad_order,
        gl_x=surf.gl_x,
        gl_w=surf.gl_w,
        panel_nodes=surf.panel_nodes,
        panel_normals=surf.panel_normals,
        panel_jacobians=surf.panel_jacobians,
        panel_weights=surf.panel_weights,
        panel_corners=surf.panel_corners,
        panel_centers=surf.panel_centers,
        panel_radii=surf.panel_radii,
        panel_widths=surf.panel_widths,
        touching_neighbors=surf.touching_neighbors,
        metric_anisotropy=surf.metric_anisotropy,
    )


@dataclass(frozen=True)
class SurfaceBIEGMRESResult:
    """Result and wall-time breakdown from :func:`solve_surface_bie_gmres`."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    near_apply_ms: float
    far_apply_ms: float
    precond_apply_ms: float
    n_matvecs: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


def solve_surface_bie_gmres(
    bie_op: CompiledSurfaceBIEOperator,
    rhs: np.ndarray,
    *,
    preconditioner: TwoLevelCoarseBIEPreconditioner | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> SurfaceBIEGMRESResult:
    """Solve a second-kind surface BIE via right-preconditioned GMRES.

    Monitors the true unpreconditioned relative residual
    :math:`\\|b - A x\\|_2 / \\|b\\|_2` identically for both unpreconditioned
    and right-preconditioned solves.
    """
    n = bie_op.surface.n_nodes
    is_cplx = bie_op.is_complex or bool(np.iscomplexobj(rhs))
    dt = np.dtype(np.complex128 if is_cplx else np.float64)
    b = np.ascontiguousarray(rhs, dtype=dt).reshape(n)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    bie_op.reset_timers()
    if preconditioner is not None:
        preconditioner.reset_timers()

    def _matvec(v: np.ndarray) -> np.ndarray:
        if preconditioner is not None:
            v_p = preconditioner.apply(v)
            return bie_op.matvec(v_p)
        return bie_op.matvec(v)

    linop = LinearOperator((n, n), matvec=_matvec, dtype=dt)
    history: list[float] = []

    def _cb(pr_norm: float) -> None:
        history.append(float(pr_norm))

    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop,
        b,
        rtol=float(tol),
        atol=0.0,
        restart=int(restart),
        maxiter=int(maxiter),
        callback=_cb,
        callback_type="pr_norm",
    )
    if preconditioner is not None:
        x_sol = preconditioner.apply(y_sol)
    else:
        x_sol = np.asarray(y_sol, dtype=dt)
    gmres_ms = (time.perf_counter() - t0) * 1e3

    # Verify true unpreconditioned residual without distorting solve timers
    near_ms = bie_op.total_near_ms
    far_ms = bie_op.total_far_ms
    n_mv = bie_op.n_matvecs
    precond_apply_ms = (
        preconditioner.total_apply_ms if preconditioner is not None else 0.0
    )
    precond_setup_ms = (
        preconditioner.stats.total_setup_ms if preconditioner is not None else 0.0
    )

    r_true = b - bie_op.matvec(x_sol)
    final_rel_res = float(np.linalg.norm(r_true) / b_norm)
    return SurfaceBIEGMRESResult(
        converged=(int(info) == 0 and final_rel_res <= max(10.0 * tol, 1e-13)),
        n_iterations=len(history),
        final_rel_residual=final_rel_res,
        precond_setup_ms=float(precond_setup_ms),
        gmres_solve_ms=float(gmres_ms),
        total_ms=float(precond_setup_ms + gmres_ms),
        near_apply_ms=float(near_ms),
        far_apply_ms=float(far_ms),
        precond_apply_ms=float(precond_apply_ms),
        n_matvecs=int(n_mv),
        residual_history=tuple(history),
        solution=x_sol,
    )


def _eval_direct_potential_at_targets(
    surface: IntrinsicPatchSurface,
    targets: np.ndarray,
    density: np.ndarray,
    *,
    kernel_family: KernelFamily,
    param: float,
    beta_dl: complex | float,
    gamma_sl: complex | float,
) -> np.ndarray:
    """Evaluate smooth off-surface layer potential at well-separated targets."""
    sw = density * surface.quad_weights
    diff = targets[:, None, :] - surface.nodes[None, :, :]
    is_cplx = (
        kernel_family == "helmholtz"
        or complex(beta_dl).imag != 0.0
        or complex(gamma_sl).imag != 0.0
        or bool(np.iscomplexobj(density))
    )
    dt = np.complex128 if is_cplx else np.float64
    out = np.zeros(len(targets), dtype=dt)
    if abs(beta_dl) > 0.0:
        spec_dl = BBQKernelSpec(kernel_family, "double", param)
        k_dl = eval_windowed_kernel(
            diff, surface.normals[None, :, :], spec_dl, part="full"
        )
        b_val: Any = complex(beta_dl) if is_cplx else float(complex(beta_dl).real)
        out = out + b_val * (k_dl @ sw)
    if abs(gamma_sl) > 0.0:
        spec_sl = BBQKernelSpec(kernel_family, "single", param)
        k_sl = eval_windowed_kernel(diff, None, spec_sl, part="full")
        g_val: Any = complex(gamma_sl) if is_cplx else float(complex(gamma_sl).real)
        out = out + g_val * (k_sl @ sw)
    return out


@dataclass(frozen=True)
class CompiledNearFieldBenchmark:
    """Honest compiled C99+OpenMP comparison of dense vs hybrid near-field apply."""

    geometry: str
    kernel_family: str
    layer_kind: str
    param: float
    quad_order: int
    n_panels: int
    n_nodes: int
    tol: float
    n_applies: int
    n_threads: int
    setup_ms: float
    dense_pack_ms: float
    hybrid_row_id_pack_ms: float
    hybrid_uv_pack_ms: float
    python_near_apply_ms_20: float
    compiled_dense_apply_ms_20: float
    compiled_hybrid_row_id_apply_ms_20: float
    compiled_hybrid_uv_apply_ms_20: float
    dense_storage_scalars: int
    hybrid_row_id_storage_scalars: int
    hybrid_uv_storage_scalars: int
    dense_apply_flops: int
    hybrid_row_id_apply_flops: int
    hybrid_uv_apply_flops: int
    hybrid_row_id_dense_blocks: int
    hybrid_row_id_lr_blocks: int
    hybrid_uv_dense_blocks: int
    hybrid_uv_lr_blocks: int
    parity_dense_vs_python: float
    parity_hybrid_row_id_vs_python: float
    parity_hybrid_uv_vs_python: float
    pde_accuracy_err: float
    polar_duffy_setup_flops: int
    compressed_setup_flops: int
    speedup_hybrid_row_id_vs_dense: float
    speedup_hybrid_uv_vs_dense: float
    speedup_hybrid_row_id_vs_python: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark record into a JSON-compatible dictionary."""
        return {
            "geometry": self.geometry,
            "kernel_family": self.kernel_family,
            "layer_kind": self.layer_kind,
            "param": self.param,
            "quad_order": self.quad_order,
            "n_panels": self.n_panels,
            "n_nodes": self.n_nodes,
            "tol": self.tol,
            "n_applies": self.n_applies,
            "n_threads": self.n_threads,
            "setup_ms": self.setup_ms,
            "dense_pack_ms": self.dense_pack_ms,
            "hybrid_row_id_pack_ms": self.hybrid_row_id_pack_ms,
            "hybrid_uv_pack_ms": self.hybrid_uv_pack_ms,
            "python_near_apply_ms_20": self.python_near_apply_ms_20,
            "compiled_dense_apply_ms_20": self.compiled_dense_apply_ms_20,
            "compiled_hybrid_row_id_apply_ms_20": (
                self.compiled_hybrid_row_id_apply_ms_20
            ),
            "compiled_hybrid_uv_apply_ms_20": self.compiled_hybrid_uv_apply_ms_20,
            "dense_storage_scalars": self.dense_storage_scalars,
            "hybrid_row_id_storage_scalars": self.hybrid_row_id_storage_scalars,
            "hybrid_uv_storage_scalars": self.hybrid_uv_storage_scalars,
            "dense_apply_flops": self.dense_apply_flops,
            "hybrid_row_id_apply_flops": self.hybrid_row_id_apply_flops,
            "hybrid_uv_apply_flops": self.hybrid_uv_apply_flops,
            "hybrid_row_id_dense_blocks": self.hybrid_row_id_dense_blocks,
            "hybrid_row_id_lr_blocks": self.hybrid_row_id_lr_blocks,
            "hybrid_uv_dense_blocks": self.hybrid_uv_dense_blocks,
            "hybrid_uv_lr_blocks": self.hybrid_uv_lr_blocks,
            "parity_dense_vs_python": self.parity_dense_vs_python,
            "parity_hybrid_row_id_vs_python": self.parity_hybrid_row_id_vs_python,
            "parity_hybrid_uv_vs_python": self.parity_hybrid_uv_vs_python,
            "pde_accuracy_err": self.pde_accuracy_err,
            "polar_duffy_setup_flops": self.polar_duffy_setup_flops,
            "compressed_setup_flops": self.compressed_setup_flops,
            "speedup_hybrid_row_id_vs_dense": self.speedup_hybrid_row_id_vs_dense,
            "speedup_hybrid_uv_vs_dense": self.speedup_hybrid_uv_vs_dense,
            "speedup_hybrid_row_id_vs_python": self.speedup_hybrid_row_id_vs_python,
        }


def benchmark_compiled_near_field(
    op: CompressedBBQOperator,
    *,
    op_sl_for_greens: CompressedBBQOperator | None = None,
    n_applies: int = 20,
    n_threads: int = 0,
    dense_breakeven: float = 0.85,
    reference_sample_panels: int = 8,
) -> CompiledNearFieldBenchmark:
    """Benchmark compiled dense CSR vs compiled hybrid near-field apply on ``op``."""
    surface = op.surface
    spec = op.spec
    max_rad = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
    x0 = np.array(
        [1.8 * max_rad, -1.3 * max_rad, 1.5 * max_rad], dtype=np.float64
    )
    u_bd, dudn_bd = greens_boundary_data_3d(
        surface.nodes, surface.normals, spec, x0
    )
    vec = u_bd

    dense_nf = CompiledDenseNearField.from_operator(op)
    hyb_id = CompiledHybridNearField.from_operator(
        op, low_rank_format="row_id", dense_breakeven=dense_breakeven
    )
    hyb_uv = CompiledHybridNearField.from_operator(
        op, low_rank_format="uv", dense_breakeven=dense_breakeven
    )

    # Exact parity checks against Python CompressedBBQOperator.apply_near
    y_py = op.apply_near(vec)
    y_den = dense_nf.apply(vec, n_threads=n_threads)
    y_id = hyb_id.apply(vec, n_threads=n_threads)
    y_uv = hyb_uv.apply(vec, n_threads=n_threads)
    ref_nrm = max(float(np.linalg.norm(y_py)), 1e-30)
    par_den = float(np.linalg.norm(y_den - y_py) / ref_nrm)
    par_id = float(np.linalg.norm(y_id - y_py) / ref_nrm)
    par_uv = float(np.linalg.norm(y_uv - y_py) / ref_nrm)

    # PDE / Green's accuracy check via compiled far-field
    far_dl = CompiledFarFieldDirect.from_operator(op)
    if spec.family == "laplace" and spec.is_double and op_sl_for_greens is None:
        ones = np.ones(surface.n_nodes, dtype=np.float64)
        d_ones = hyb_id.apply(ones, n_threads=n_threads) + far_dl.apply(
            ones, n_threads=n_threads
        )
        pde_err = float(
            np.linalg.norm(d_ones + 0.5) / math.sqrt(surface.n_nodes) / 0.5
        )
    elif op_sl_for_greens is not None and spec.is_double:
        sl_nf = CompiledHybridNearField.from_operator(
            op_sl_for_greens,
            low_rank_format="row_id",
            dense_breakeven=dense_breakeven,
        )
        sl_far = CompiledFarFieldDirect.from_operator(op_sl_for_greens)
        s_val = sl_nf.apply(dudn_bd, n_threads=n_threads) + sl_far.apply(
            dudn_bd, n_threads=n_threads
        )
        d_val = y_id + far_dl.apply(u_bd, n_threads=n_threads)
        pde_err = float(
            np.linalg.norm((s_val - d_val) - 0.5 * u_bd)
            / max(float(np.linalg.norm(0.5 * u_bd)), 1e-30)
        )
    else:
        pde_err = float(par_id)

    # Timed 20-apply runs (scale cleanly if n_applies != 20)
    scale_20 = 20.0 / float(max(1, n_applies))
    t_py0 = time.perf_counter()
    for _ in range(max(1, min(n_applies, 5))):
        _ = op.apply_near(vec)
    py_ms_20 = (
        (time.perf_counter() - t_py0)
        * 1e3
        * (20.0 / float(max(1, min(n_applies, 5))))
    )

    den_ms_20 = (
        dense_nf.benchmark_applies(vec, n_applies=n_applies, n_threads=n_threads)
        * scale_20
    )
    id_ms_20 = (
        hyb_id.benchmark_applies(vec, n_applies=n_applies, n_threads=n_threads)
        * scale_20
    )
    uv_ms_20 = (
        hyb_uv.benchmark_applies(vec, n_applies=n_applies, n_threads=n_threads)
        * scale_20
    )

    polar_ref = PolarDuffyQuadratureReference(
        surface, spec, op.config.tol, sample_panels=reference_sample_panels
    )
    return CompiledNearFieldBenchmark(
        geometry=surface.name,
        kernel_family=spec.family,
        layer_kind=spec.layer_kind,
        param=float(spec.param),
        quad_order=surface.quad_order,
        n_panels=surface.n_panels,
        n_nodes=surface.n_nodes,
        tol=float(op.config.tol),
        n_applies=int(n_applies),
        n_threads=int(n_threads),
        setup_ms=float(op.cost_metrics.setup_ms),
        dense_pack_ms=float(dense_nf.stats.pack_ms),
        hybrid_row_id_pack_ms=float(hyb_id.stats.pack_ms),
        hybrid_uv_pack_ms=float(hyb_uv.stats.pack_ms),
        python_near_apply_ms_20=float(py_ms_20),
        compiled_dense_apply_ms_20=float(den_ms_20),
        compiled_hybrid_row_id_apply_ms_20=float(id_ms_20),
        compiled_hybrid_uv_apply_ms_20=float(uv_ms_20),
        dense_storage_scalars=dense_nf.stats.storage_scalars,
        hybrid_row_id_storage_scalars=hyb_id.stats.storage_scalars,
        hybrid_uv_storage_scalars=hyb_uv.stats.storage_scalars,
        dense_apply_flops=dense_nf.stats.apply_flops,
        hybrid_row_id_apply_flops=hyb_id.stats.apply_flops,
        hybrid_uv_apply_flops=hyb_uv.stats.apply_flops,
        hybrid_row_id_dense_blocks=hyb_id.stats.n_dense_blocks,
        hybrid_row_id_lr_blocks=(
            hyb_id.stats.n_row_id_blocks + hyb_id.stats.n_uv_blocks
        ),
        hybrid_uv_dense_blocks=hyb_uv.stats.n_dense_blocks,
        hybrid_uv_lr_blocks=hyb_uv.stats.n_uv_blocks,
        parity_dense_vs_python=par_den,
        parity_hybrid_row_id_vs_python=par_id,
        parity_hybrid_uv_vs_python=par_uv,
        pde_accuracy_err=pde_err,
        polar_duffy_setup_flops=int(polar_ref.near_setup_flops),
        compressed_setup_flops=int(
            op.cost_metrics.self_setup_flops + op.cost_metrics.nbr_setup_flops
        ),
        speedup_hybrid_row_id_vs_dense=float(den_ms_20 / max(id_ms_20, 1e-9)),
        speedup_hybrid_uv_vs_dense=float(den_ms_20 / max(uv_ms_20, 1e-9)),
        speedup_hybrid_row_id_vs_python=float(py_ms_20 / max(id_ms_20, 1e-9)),
    )


@dataclass(frozen=True)
class PreconditionedGMRESBenchmark:
    """Head-to-head unpreconditioned vs two-level coarse-preconditioned GMRES."""

    geometry: str
    kernel_family: str
    bie_formulation: str
    param: float
    quad_order: int
    q_coarse: int
    n_panels: int
    n_fine_dofs: int
    n_coarse_dofs: int
    tol: float
    n_threads: int
    unprecond_iters: int
    unprecond_converged: bool
    unprecond_rel_residual: float
    unprecond_solve_ms: float
    unprecond_near_ms: float
    unprecond_far_ms: float
    unprecond_pde_err: float
    precond_iters: int
    precond_converged: bool
    precond_rel_residual: float
    precond_setup_ms: float
    precond_coarse_far_ms: float
    precond_coarse_near_ms: float
    precond_coarse_lu_ms: float
    precond_self_inv_ms: float
    precond_solve_ms: float
    precond_near_ms: float
    precond_far_ms: float
    precond_apply_ms: float
    precond_total_ms: float
    precond_pde_err: float
    iter_reduction_factor: float
    total_wall_speedup: float
    solve_only_speedup: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize GMRES comparison record to a JSON-compatible dictionary."""
        return {
            "geometry": self.geometry,
            "kernel_family": self.kernel_family,
            "bie_formulation": self.bie_formulation,
            "param": self.param,
            "quad_order": self.quad_order,
            "q_coarse": self.q_coarse,
            "n_panels": self.n_panels,
            "n_fine_dofs": self.n_fine_dofs,
            "n_coarse_dofs": self.n_coarse_dofs,
            "tol": self.tol,
            "n_threads": self.n_threads,
            "unprecond_iters": self.unprecond_iters,
            "unprecond_converged": self.unprecond_converged,
            "unprecond_rel_residual": self.unprecond_rel_residual,
            "unprecond_solve_ms": self.unprecond_solve_ms,
            "unprecond_near_ms": self.unprecond_near_ms,
            "unprecond_far_ms": self.unprecond_far_ms,
            "unprecond_pde_err": self.unprecond_pde_err,
            "precond_iters": self.precond_iters,
            "precond_converged": self.precond_converged,
            "precond_rel_residual": self.precond_rel_residual,
            "precond_setup_ms": self.precond_setup_ms,
            "precond_coarse_far_ms": self.precond_coarse_far_ms,
            "precond_coarse_near_ms": self.precond_coarse_near_ms,
            "precond_coarse_lu_ms": self.precond_coarse_lu_ms,
            "precond_self_inv_ms": self.precond_self_inv_ms,
            "precond_solve_ms": self.precond_solve_ms,
            "precond_near_ms": self.precond_near_ms,
            "precond_far_ms": self.precond_far_ms,
            "precond_apply_ms": self.precond_apply_ms,
            "precond_total_ms": self.precond_total_ms,
            "precond_pde_err": self.precond_pde_err,
            "iter_reduction_factor": self.iter_reduction_factor,
            "total_wall_speedup": self.total_wall_speedup,
            "solve_only_speedup": self.solve_only_speedup,
        }


def _default_source_and_test_points(
    surface: IntrinsicPatchSurface, *, exterior_bvp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Select well-separated source and verification points for ``surface``."""
    nodes = surface.nodes
    max_rad = float(np.max(np.linalg.norm(nodes, axis=-1)))
    if not exterior_bvp:
        # Interior Dirichlet BVP: exterior source, deep well-separated interior
        # verification points (so smooth direct evaluation is exact to ~tol)
        src = np.array(
            [2.1 * max_rad, -1.6 * max_rad, 1.9 * max_rad], dtype=np.float64
        )
        d_orig = float(np.min(np.linalg.norm(nodes, axis=-1)))
        if "torus" in surface.name:
            rho_mean = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))
            thetas = np.array([0.2, 1.8, 3.5, 5.1], dtype=np.float64)
            t_pts = np.stack(
                [
                    rho_mean * np.cos(thetas),
                    rho_mean * np.sin(thetas),
                    np.zeros_like(thetas),
                ],
                axis=-1,
            )
        elif d_orig > 0.25 * max_rad:
            s = 0.15 * d_orig
            t_pts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [s, -0.5 * s, 0.3 * s],
                    [-0.6 * s, 0.8 * s, -0.4 * s],
                    [0.3 * s, 0.4 * s, 0.9 * s],
                ],
                dtype=np.float64,
            )
        else:
            step = min(0.35 * surface.mean_panel_h, 0.12 * max_rad)
            idxs = np.linspace(0, surface.n_panels - 1, 4, dtype=int)
            mid = surface.n_b // 2
            t_pts = np.stack(
                [
                    surface.panel_nodes[p, mid]
                    - step * surface.panel_normals[p, mid]
                    for p in idxs
                ],
                axis=0,
            )
        return src, t_pts

    # Exterior Dirichlet BVP (CFIE): interior source, exterior test points
    d_orig = float(np.min(np.linalg.norm(nodes, axis=-1)))
    if "torus" in surface.name:
        p0 = surface.panel_nodes[0, surface.n_b // 2]
        n0 = surface.panel_normals[0, surface.n_b // 2]
        th0 = math.atan2(float(p0[1]), float(p0[0]))
        rho_mean = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))
        src = np.array(
            [rho_mean * math.cos(th0), rho_mean * math.sin(th0), 0.0],
            dtype=np.float64,
        )
        d_src = float(np.min(np.linalg.norm(nodes - src[None, :], axis=-1)))
        if d_src < 0.08 * max_rad:
            src = p0 - 0.15 * max_rad * n0
    elif d_orig > 0.25 * max_rad:
        src = np.array(
            [0.12 * d_orig, -0.09 * d_orig, 0.11 * d_orig], dtype=np.float64
        )
    else:
        src = surface.panel_nodes[0, surface.n_b // 2] - 0.1 * max_rad * (
            surface.panel_normals[0, surface.n_b // 2]
        )

    t_pts = np.array(
        [
            [2.2 * max_rad, 0.3 * max_rad, -0.4 * max_rad],
            [-1.9 * max_rad, 1.5 * max_rad, 0.6 * max_rad],
            [0.5 * max_rad, -2.1 * max_rad, 1.2 * max_rad],
            [-0.8 * max_rad, -0.9 * max_rad, -2.0 * max_rad],
        ],
        dtype=np.float64,
    )
    return src, t_pts


def benchmark_two_level_gmres(
    surface: IntrinsicPatchSurface,
    *,
    kernel_family: KernelFamily = "laplace",
    param: float = 0.0,
    tol: float = 1e-10,
    q_coarse: int = 4,
    use_self_smoother: bool = True,
    op_dl: CompressedBBQOperator | None = None,
    op_sl: CompressedBBQOperator | None = None,
    near_mode: NearBackendMode = "hybrid",
    n_threads: int = 0,
    maxiter: int = 100,
) -> PreconditionedGMRESBenchmark:
    """Benchmark unpreconditioned vs two-level coarse-preconditioned GMRES.

    Uses interior Dirichlet double-layer ``(-1/2 I + D) mu = g`` for Laplace
    and Yukawa, and resonance-free exterior Dirichlet CFIE
    ``(+1/2 I + D - i * k * S) mu = g`` for Helmholtz.
    """
    is_cfie = kernel_family == "helmholtz"
    if is_cfie:
        alpha: complex | float = 0.5
        beta: complex | float = 1.0
        eta = max(float(param), 1.0)
        gamma: complex | float = -1j * eta
        form_name = "exterior_dirichlet_cfie"
    else:
        alpha = -0.5
        beta = 1.0
        gamma = 0.0
        form_name = "interior_dirichlet_dl"

    if op_dl is None:
        op_dl = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=BBQKernelSpec(kernel_family, "double", param),
                tol=tol,
                windowed_dmk=False,
            ),
        )
    if is_cfie and op_sl is None:
        op_sl = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=BBQKernelSpec(kernel_family, "single", param),
                tol=tol,
                windowed_dmk=False,
            ),
        )

    src_pt, test_pts = _default_source_and_test_points(
        surface, exterior_bvp=is_cfie
    )
    spec_eval = BBQKernelSpec(kernel_family, "single", param)
    rhs_u, _ = greens_boundary_data_3d(
        surface.nodes, surface.normals, spec_eval, src_pt
    )
    u_exact, _ = greens_boundary_data_3d(
        test_pts, np.zeros_like(test_pts), spec_eval, src_pt
    )

    bie_op = CompiledSurfaceBIEOperator(
        alpha=alpha,
        op_dl=op_dl,
        beta=beta,
        op_sl=op_sl if is_cfie else None,
        gamma=gamma,
        near_mode=near_mode,
        n_threads=n_threads,
    )

    res_unp = solve_surface_bie_gmres(
        bie_op, rhs_u, preconditioner=None, tol=tol, maxiter=maxiter
    )
    u_unp = _eval_direct_potential_at_targets(
        surface,
        test_pts,
        res_unp.solution,
        kernel_family=kernel_family,
        param=param,
        beta_dl=beta,
        gamma_sl=gamma,
    )
    err_unp = float(
        np.linalg.norm(u_unp - u_exact)
        / max(float(np.linalg.norm(u_exact)), 1e-30)
    )

    precond = TwoLevelCoarseBIEPreconditioner(
        alpha=alpha,
        op_dl=op_dl,
        beta=beta,
        op_sl=op_sl if is_cfie else None,
        gamma=gamma,
        q_coarse=q_coarse,
        use_self_smoother=use_self_smoother,
        n_threads=n_threads,
    )
    res_pre = solve_surface_bie_gmres(
        bie_op, rhs_u, preconditioner=precond, tol=tol, maxiter=maxiter
    )
    u_pre = _eval_direct_potential_at_targets(
        surface,
        test_pts,
        res_pre.solution,
        kernel_family=kernel_family,
        param=param,
        beta_dl=beta,
        gamma_sl=gamma,
    )
    err_pre = float(
        np.linalg.norm(u_pre - u_exact)
        / max(float(np.linalg.norm(u_exact)), 1e-30)
    )

    return PreconditionedGMRESBenchmark(
        geometry=surface.name,
        kernel_family=kernel_family,
        bie_formulation=form_name,
        param=float(param),
        quad_order=surface.quad_order,
        q_coarse=int(q_coarse),
        n_panels=surface.n_panels,
        n_fine_dofs=surface.n_nodes,
        n_coarse_dofs=precond.n_coarse_dofs,
        tol=float(tol),
        n_threads=int(n_threads),
        unprecond_iters=res_unp.n_iterations,
        unprecond_converged=res_unp.converged,
        unprecond_rel_residual=res_unp.final_rel_residual,
        unprecond_solve_ms=res_unp.gmres_solve_ms,
        unprecond_near_ms=res_unp.near_apply_ms,
        unprecond_far_ms=res_unp.far_apply_ms,
        unprecond_pde_err=err_unp,
        precond_iters=res_pre.n_iterations,
        precond_converged=res_pre.converged,
        precond_rel_residual=res_pre.final_rel_residual,
        precond_setup_ms=precond.stats.total_setup_ms,
        precond_coarse_far_ms=precond.stats.coarse_far_eval_ms,
        precond_coarse_near_ms=precond.stats.coarse_near_project_ms,
        precond_coarse_lu_ms=precond.stats.coarse_lu_ms,
        precond_self_inv_ms=precond.stats.self_inv_ms,
        precond_solve_ms=res_pre.gmres_solve_ms,
        precond_near_ms=res_pre.near_apply_ms,
        precond_far_ms=res_pre.far_apply_ms,
        precond_apply_ms=res_pre.precond_apply_ms,
        precond_total_ms=res_pre.total_ms,
        precond_pde_err=err_pre,
        iter_reduction_factor=float(res_unp.n_iterations)
        / float(max(res_pre.n_iterations, 1)),
        total_wall_speedup=float(res_unp.gmres_solve_ms)
        / float(max(res_pre.total_ms, 1e-9)),
        solve_only_speedup=float(res_unp.gmres_solve_ms)
        / float(max(res_pre.gmres_solve_ms, 1e-9)),
    )


__all__ = [
    "CompiledDenseNearField",
    "CompiledFarFieldDirect",
    "CompiledHybridNearField",
    "CompiledNearFieldBenchmark",
    "CompiledNearFieldStats",
    "CompiledSurfaceBIEOperator",
    "LowRankFormat",
    "NearBackendMode",
    "PreconditionedGMRESBenchmark",
    "SurfaceBIEGMRESResult",
    "TwoLevelCoarseBIEPreconditioner",
    "TwoLevelPreconditionerStats",
    "benchmark_compiled_near_field",
    "benchmark_two_level_gmres",
    "build_spectral_grid_transfer_1d",
    "compiled_backend_available",
    "compiled_backend_info",
    "make_smooth_torus_patch_surface",
    "prolongate_patch_field",
    "restrict_patch_field",
    "solve_surface_bie_gmres",
]
