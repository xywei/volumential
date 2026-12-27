# SPDX-License-Identifier: MIT
"""Pareto-optimal compiled C99+OpenMP+AVX2+FMA 3D volume potential engines.

Provides high-throughput, low-memory (``< 500 MB`` peak RSS even at
``tol = 1e-10`` on adaptive multi-scale octrees) 3D Laplace and Yukawa volume
potential evaluators across high polynomial orders ``q = 4..16``:

1. :class:`FastSOGList1Engine` — High-throughput batched C99 + OpenMP +
   AVX2/FMA separable Sum-of-Gaussians (SOG) List-1 engine built on
   :mod:`volumential.fmm.list1_sog_table`. Uses compiled C99 1D box-integral
   quadrature (``< 30 ms`` setup, KB storage), L1-blocked ``4x12`` register-
   blocked AVX2+FMA GEMM micro-kernels (with portable C99 and pure-NumPy
   fallbacks), even/odd parity folding, low-rank off-box SVD factors, dual
   mode-parallel / L2-tiled box-parallel 3-stage separable sweeps on both
   uniform grids and sparse adaptive octree levels, and zero-OOM 1D separable
   cross-level SOG evaluation for touching and leaf-to-leaf adaptive pairs.
2. :class:`VolumeOctree3D` — Lightweight pure-host uniform and 2:1-graded
   adaptive 3D octree with exact List-1 (same-level sparse 3-stage topology
   and cross-level ``Delta ell = +/-1``), List-2, and MAC-safe adaptive
   List-3/List-4 interaction builders.
3. :class:`FastSOGVolumeFMM` — Uniform and adaptive 3D Laplace/Yukawa box
   code pairing :class:`FastSOGList1Engine` (same-level and cross-level
   List-1) with zero-JIT compiled C99+OpenMP 6-cone exponential List-2 M2L
   and zero-storage adaptive List-3/List-4 (1D separable cross-level SOG +
   compiled C99+OpenMP MAC-safe M2P/P2L).
4. :class:`FastNativeBoxDMK` — Compiled C99 + OpenMP + AVX2/FMA 3D
   Dual-Space Multilevel Kernel-Splitting (Box-DMK) on uniform and 2:1-graded
   adaptive Gauss--Legendre trees with cached ``< 50 ms`` setup, streaming
   leaf-proxy memory management (zero leaf proxy array allocation), real
   even/odd parity-folded half-spectrum 3D plane-wave transforms, 3-stage
   separable colleague plane-wave shifts, and :class:`FastSOGList1Engine`
   local evaluation (zero List-3/List-4).
5. :func:`select_pareto_volume_config` — Automatic Pareto-frontier
   ``(solver, quad_order, max_leaf_level)`` selector for target accuracy
   tolerances ``tol = 1e-3..1e-10`` on smooth uniform and multi-scale
   adaptive 3D volume problems.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, erfc, erfcinv, erfcx, gammainc

from volumential.fmm.list1_sog_table import (
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _centrosymmetric_parity_blocks,
    _gl_second_derivative_1d,
    _pack_term_group,
    _PackedTermGroup,
    build_sog_kernel_expansion,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


#: Supported constant-coefficient 3D elliptic PDE kernel families.
ParetoKernelKind = Literal["laplace", "yukawa"]

#: Execution backend selector (``"auto"`` uses compiled C99+OpenMP+AVX2).
ParetoBackend = Literal["auto", "c", "numpy"]

#: Solver family selector for Pareto-frontier volume evaluation.
ParetoSolverKind = Literal["sog_fmm", "native_dmk"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_MAX_C_Q: int = 64
_MAX_C_SH_P: int = 32
_CC_ENV_VARS: tuple[str, ...] = ("VOLUMENTIAL_CC", "LOOPTY_CC", "CC")
_C_LIB_LOCK = threading.Lock()
_C_LIB_STATE: dict[str, Any] = {"probed": False, "lib": None, "cc": None}

#: Canonical 1D cross-level positive center shifts (in coarser-box units).
CROSS_LEVEL_SHIFTS_POS: tuple[float, ...] = (0.25, 0.75, 1.25)

#: Full 1D cross-level center shifts ``(-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)``.
CROSS_LEVEL_SHIFTS_ALL: tuple[float, ...] = (-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)

#: Map from quarter-unit integer shift ``{-5,-3,-1,1,3,5}`` to shift table index.
_SHIFT_Q4_TO_IDX: dict[int, int] = {-5: 0, -3: 1, -1: 2, 1: 3, 3: 4, 5: 5}


# ---------------------------------------------------------------------------
# 1. Public Configuration, Timing, and Diagnostic Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastSOGList1Timing:
    """Wall-clock timing and throughput metrics for :class:`FastSOGList1Engine`."""

    setup_s: float
    apply_s: float
    total_flops: int
    attained_gflops: float
    backend_used: str


@dataclass(frozen=True)
class ParetoVolumeTiming:
    """Stage timings, memory, and throughput breakdown for Pareto volume solvers."""

    setup_s: float
    near_s: float
    far_s: float
    cross_level_s: float
    total_s: float
    counted_flops: int
    attained_gflops: float
    peak_rss_mb: float
    n_boxes: int
    n_leaves: int
    n_dof: int


@dataclass(frozen=True)
class ParetoVolumeConfig:
    """Pareto-optimal solver, order, and tree-depth configuration."""

    solver: ParetoSolverKind
    quad_order: int
    min_leaf_level: int
    max_leaf_level: int
    tol: float
    adaptive: bool
    kernel: ParetoKernelKind
    kappa: float
    domain: tuple[float, float]
    rationale: str


# ---------------------------------------------------------------------------
# 2. Compiled C99 + OpenMP + AVX2/FMA Engine Source & Secure Cache Loader
# ---------------------------------------------------------------------------

_C99_PARETO_SOURCE: str = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#define MAX_Q 64
#define MAX_SH_P 32

/* =========================================================================
 * 1. L1-blocked register-blocked AVX2+FMA GEMM micro-kernels
 *    Computes row-major C[M, N] = alpha * A[M, K] * B[K, N] + beta * C[M, N]
 *    with portable scalar C99 fallback when AVX2+FMA is unavailable.
 * ========================================================================= */

#if defined(__AVX2__) && defined(__FMA__)
static inline void gemm_micro_4x12(int K, double alpha, const double *restrict a0,
                                   const double *restrict a1,
                                   const double *restrict a2,
                                   const double *restrict a3,
                                   const double *restrict B, int ldb, double beta,
                                   double *restrict r0, double *restrict r1,
                                   double *restrict r2, double *restrict r3) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(),
            c02 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(),
            c12 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd(),
            c22 = _mm256_setzero_pd();
    __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd(),
            c32 = _mm256_setzero_pd();
    for (int k = 0; k < K; ++k) {
        const double *bk = B + (size_t)k * (size_t)ldb;
        __m256d b0 = _mm256_loadu_pd(bk);
        __m256d b1 = _mm256_loadu_pd(bk + 4);
        __m256d b2 = _mm256_loadu_pd(bk + 8);
        __m256d av;
        av = _mm256_set1_pd(a0[k]);
        c00 = _mm256_fmadd_pd(av, b0, c00);
        c01 = _mm256_fmadd_pd(av, b1, c01);
        c02 = _mm256_fmadd_pd(av, b2, c02);
        av = _mm256_set1_pd(a1[k]);
        c10 = _mm256_fmadd_pd(av, b0, c10);
        c11 = _mm256_fmadd_pd(av, b1, c11);
        c12 = _mm256_fmadd_pd(av, b2, c12);
        av = _mm256_set1_pd(a2[k]);
        c20 = _mm256_fmadd_pd(av, b0, c20);
        c21 = _mm256_fmadd_pd(av, b1, c21);
        c22 = _mm256_fmadd_pd(av, b2, c22);
        av = _mm256_set1_pd(a3[k]);
        c30 = _mm256_fmadd_pd(av, b0, c30);
        c31 = _mm256_fmadd_pd(av, b1, c31);
        c32 = _mm256_fmadd_pd(av, b2, c32);
    }
    if (alpha != 1.0) {
        __m256d va = _mm256_set1_pd(alpha);
        c00 = _mm256_mul_pd(c00, va);
        c01 = _mm256_mul_pd(c01, va);
        c02 = _mm256_mul_pd(c02, va);
        c10 = _mm256_mul_pd(c10, va);
        c11 = _mm256_mul_pd(c11, va);
        c12 = _mm256_mul_pd(c12, va);
        c20 = _mm256_mul_pd(c20, va);
        c21 = _mm256_mul_pd(c21, va);
        c22 = _mm256_mul_pd(c22, va);
        c30 = _mm256_mul_pd(c30, va);
        c31 = _mm256_mul_pd(c31, va);
        c32 = _mm256_mul_pd(c32, va);
    }
    if (beta == 0.0) {
        _mm256_storeu_pd(r0, c00);
        _mm256_storeu_pd(r0 + 4, c01);
        _mm256_storeu_pd(r0 + 8, c02);
        _mm256_storeu_pd(r1, c10);
        _mm256_storeu_pd(r1 + 4, c11);
        _mm256_storeu_pd(r1 + 8, c12);
        _mm256_storeu_pd(r2, c20);
        _mm256_storeu_pd(r2 + 4, c21);
        _mm256_storeu_pd(r2 + 8, c22);
        _mm256_storeu_pd(r3, c30);
        _mm256_storeu_pd(r3 + 4, c31);
        _mm256_storeu_pd(r3 + 8, c32);
    } else if (beta == 1.0) {
        _mm256_storeu_pd(r0, _mm256_add_pd(_mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4, _mm256_add_pd(_mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8, _mm256_add_pd(_mm256_loadu_pd(r0 + 8), c02));
        _mm256_storeu_pd(r1, _mm256_add_pd(_mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1 + 4, _mm256_add_pd(_mm256_loadu_pd(r1 + 4), c11));
        _mm256_storeu_pd(r1 + 8, _mm256_add_pd(_mm256_loadu_pd(r1 + 8), c12));
        _mm256_storeu_pd(r2, _mm256_add_pd(_mm256_loadu_pd(r2), c20));
        _mm256_storeu_pd(r2 + 4, _mm256_add_pd(_mm256_loadu_pd(r2 + 4), c21));
        _mm256_storeu_pd(r2 + 8, _mm256_add_pd(_mm256_loadu_pd(r2 + 8), c22));
        _mm256_storeu_pd(r3, _mm256_add_pd(_mm256_loadu_pd(r3), c30));
        _mm256_storeu_pd(r3 + 4, _mm256_add_pd(_mm256_loadu_pd(r3 + 4), c31));
        _mm256_storeu_pd(r3 + 8, _mm256_add_pd(_mm256_loadu_pd(r3 + 8), c32));
    } else {
        __m256d vb = _mm256_set1_pd(beta);
        _mm256_storeu_pd(r0, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 8), c02));
        _mm256_storeu_pd(r1, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1 + 4), c11));
        _mm256_storeu_pd(r1 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1 + 8), c12));
        _mm256_storeu_pd(r2, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r2), c20));
        _mm256_storeu_pd(r2 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r2 + 4), c21));
        _mm256_storeu_pd(r2 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r2 + 8), c22));
        _mm256_storeu_pd(r3, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r3), c30));
        _mm256_storeu_pd(r3 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r3 + 4), c31));
        _mm256_storeu_pd(r3 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r3 + 8), c32));
    }
}

static inline void gemm_micro_3x12(int K, double alpha, const double *restrict a0,
                                   const double *restrict a1,
                                   const double *restrict a2,
                                   const double *restrict B, int ldb, double beta,
                                   double *restrict r0, double *restrict r1,
                                   double *restrict r2) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(),
            c02 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(),
            c12 = _mm256_setzero_pd();
    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd(),
            c22 = _mm256_setzero_pd();
    for (int k = 0; k < K; ++k) {
        const double *bk = B + (size_t)k * (size_t)ldb;
        __m256d b0 = _mm256_loadu_pd(bk);
        __m256d b1 = _mm256_loadu_pd(bk + 4);
        __m256d b2 = _mm256_loadu_pd(bk + 8);
        __m256d av;
        av = _mm256_set1_pd(a0[k]);
        c00 = _mm256_fmadd_pd(av, b0, c00);
        c01 = _mm256_fmadd_pd(av, b1, c01);
        c02 = _mm256_fmadd_pd(av, b2, c02);
        av = _mm256_set1_pd(a1[k]);
        c10 = _mm256_fmadd_pd(av, b0, c10);
        c11 = _mm256_fmadd_pd(av, b1, c11);
        c12 = _mm256_fmadd_pd(av, b2, c12);
        av = _mm256_set1_pd(a2[k]);
        c20 = _mm256_fmadd_pd(av, b0, c20);
        c21 = _mm256_fmadd_pd(av, b1, c21);
        c22 = _mm256_fmadd_pd(av, b2, c22);
    }
    if (alpha != 1.0) {
        __m256d va = _mm256_set1_pd(alpha);
        c00 = _mm256_mul_pd(c00, va);
        c01 = _mm256_mul_pd(c01, va);
        c02 = _mm256_mul_pd(c02, va);
        c10 = _mm256_mul_pd(c10, va);
        c11 = _mm256_mul_pd(c11, va);
        c12 = _mm256_mul_pd(c12, va);
        c20 = _mm256_mul_pd(c20, va);
        c21 = _mm256_mul_pd(c21, va);
        c22 = _mm256_mul_pd(c22, va);
    }
    if (beta == 0.0) {
        _mm256_storeu_pd(r0, c00);
        _mm256_storeu_pd(r0 + 4, c01);
        _mm256_storeu_pd(r0 + 8, c02);
        _mm256_storeu_pd(r1, c10);
        _mm256_storeu_pd(r1 + 4, c11);
        _mm256_storeu_pd(r1 + 8, c12);
        _mm256_storeu_pd(r2, c20);
        _mm256_storeu_pd(r2 + 4, c21);
        _mm256_storeu_pd(r2 + 8, c22);
    } else if (beta == 1.0) {
        _mm256_storeu_pd(r0, _mm256_add_pd(_mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4, _mm256_add_pd(_mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8, _mm256_add_pd(_mm256_loadu_pd(r0 + 8), c02));
        _mm256_storeu_pd(r1, _mm256_add_pd(_mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1 + 4, _mm256_add_pd(_mm256_loadu_pd(r1 + 4), c11));
        _mm256_storeu_pd(r1 + 8, _mm256_add_pd(_mm256_loadu_pd(r1 + 8), c12));
        _mm256_storeu_pd(r2, _mm256_add_pd(_mm256_loadu_pd(r2), c20));
        _mm256_storeu_pd(r2 + 4, _mm256_add_pd(_mm256_loadu_pd(r2 + 4), c21));
        _mm256_storeu_pd(r2 + 8, _mm256_add_pd(_mm256_loadu_pd(r2 + 8), c22));
    } else {
        __m256d vb = _mm256_set1_pd(beta);
        _mm256_storeu_pd(r0, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 8), c02));
        _mm256_storeu_pd(r1, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1 + 4), c11));
        _mm256_storeu_pd(r1 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1 + 8), c12));
        _mm256_storeu_pd(r2, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r2), c20));
        _mm256_storeu_pd(r2 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r2 + 4), c21));
        _mm256_storeu_pd(r2 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r2 + 8), c22));
    }
}

static inline void gemm_micro_2x12(int K, double alpha, const double *restrict a0,
                                   const double *restrict a1,
                                   const double *restrict B, int ldb, double beta,
                                   double *restrict r0, double *restrict r1) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(),
            c02 = _mm256_setzero_pd();
    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd(),
            c12 = _mm256_setzero_pd();
    for (int k = 0; k < K; ++k) {
        const double *bk = B + (size_t)k * (size_t)ldb;
        __m256d b0 = _mm256_loadu_pd(bk);
        __m256d b1 = _mm256_loadu_pd(bk + 4);
        __m256d b2 = _mm256_loadu_pd(bk + 8);
        __m256d av = _mm256_set1_pd(a0[k]);
        c00 = _mm256_fmadd_pd(av, b0, c00);
        c01 = _mm256_fmadd_pd(av, b1, c01);
        c02 = _mm256_fmadd_pd(av, b2, c02);
        av = _mm256_set1_pd(a1[k]);
        c10 = _mm256_fmadd_pd(av, b0, c10);
        c11 = _mm256_fmadd_pd(av, b1, c11);
        c12 = _mm256_fmadd_pd(av, b2, c12);
    }
    if (alpha != 1.0) {
        __m256d va = _mm256_set1_pd(alpha);
        c00 = _mm256_mul_pd(c00, va);
        c01 = _mm256_mul_pd(c01, va);
        c02 = _mm256_mul_pd(c02, va);
        c10 = _mm256_mul_pd(c10, va);
        c11 = _mm256_mul_pd(c11, va);
        c12 = _mm256_mul_pd(c12, va);
    }
    if (beta == 0.0) {
        _mm256_storeu_pd(r0, c00);
        _mm256_storeu_pd(r0 + 4, c01);
        _mm256_storeu_pd(r0 + 8, c02);
        _mm256_storeu_pd(r1, c10);
        _mm256_storeu_pd(r1 + 4, c11);
        _mm256_storeu_pd(r1 + 8, c12);
    } else if (beta == 1.0) {
        _mm256_storeu_pd(r0, _mm256_add_pd(_mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4, _mm256_add_pd(_mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8, _mm256_add_pd(_mm256_loadu_pd(r0 + 8), c02));
        _mm256_storeu_pd(r1, _mm256_add_pd(_mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1 + 4, _mm256_add_pd(_mm256_loadu_pd(r1 + 4), c11));
        _mm256_storeu_pd(r1 + 8, _mm256_add_pd(_mm256_loadu_pd(r1 + 8), c12));
    } else {
        __m256d vb = _mm256_set1_pd(beta);
        _mm256_storeu_pd(r0, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 8), c02));
        _mm256_storeu_pd(r1, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1), c10));
        _mm256_storeu_pd(r1 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1 + 4), c11));
        _mm256_storeu_pd(r1 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r1 + 8), c12));
    }
}

static inline void gemm_micro_1x12(int K, double alpha, const double *restrict a0,
                                   const double *restrict B, int ldb, double beta,
                                   double *restrict r0) {
    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd(),
            c02 = _mm256_setzero_pd();
    for (int k = 0; k < K; ++k) {
        const double *bk = B + (size_t)k * (size_t)ldb;
        __m256d av = _mm256_set1_pd(a0[k]);
        c00 = _mm256_fmadd_pd(av, _mm256_loadu_pd(bk), c00);
        c01 = _mm256_fmadd_pd(av, _mm256_loadu_pd(bk + 4), c01);
        c02 = _mm256_fmadd_pd(av, _mm256_loadu_pd(bk + 8), c02);
    }
    if (alpha != 1.0) {
        __m256d va = _mm256_set1_pd(alpha);
        c00 = _mm256_mul_pd(c00, va);
        c01 = _mm256_mul_pd(c01, va);
        c02 = _mm256_mul_pd(c02, va);
    }
    if (beta == 0.0) {
        _mm256_storeu_pd(r0, c00);
        _mm256_storeu_pd(r0 + 4, c01);
        _mm256_storeu_pd(r0 + 8, c02);
    } else if (beta == 1.0) {
        _mm256_storeu_pd(r0, _mm256_add_pd(_mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4, _mm256_add_pd(_mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8, _mm256_add_pd(_mm256_loadu_pd(r0 + 8), c02));
    } else {
        __m256d vb = _mm256_set1_pd(beta);
        _mm256_storeu_pd(r0, _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0), c00));
        _mm256_storeu_pd(r0 + 4,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 4), c01));
        _mm256_storeu_pd(r0 + 8,
                         _mm256_fmadd_pd(vb, _mm256_loadu_pd(r0 + 8), c02));
    }
}
#endif

static void gemm_rm_f64(int M, int N, int K, double alpha,
                        const double *restrict A, int lda,
                        const double *restrict B, int ldb, double beta,
                        double *restrict C, int ldc) {
    if (M <= 0 || N <= 0)
        return;
    if (K <= 0) {
        if (beta == 0.0) {
            for (int i = 0; i < M; ++i) {
                memset(C + (size_t)i * (size_t)ldc, 0, (size_t)N * sizeof(double));
            }
        } else if (beta != 1.0) {
            for (int i = 0; i < M; ++i) {
                double *cr = C + (size_t)i * (size_t)ldc;
                for (int j = 0; j < N; ++j)
                    cr[j] *= beta;
            }
        }
        return;
    }

#if defined(__AVX2__) && defined(__FMA__)
    const int NC = (K <= 16) ? 192 : 96;
    for (int jc = 0; jc < N; jc += NC) {
        int nb = (jc + NC <= N) ? NC : (N - jc);
        int i = 0;
        for (; i + 4 <= M; i += 4) {
            const double *a0 = A + (size_t)(i + 0) * (size_t)lda;
            const double *a1 = A + (size_t)(i + 1) * (size_t)lda;
            const double *a2 = A + (size_t)(i + 2) * (size_t)lda;
            const double *a3 = A + (size_t)(i + 3) * (size_t)lda;
            double *c0 = C + (size_t)(i + 0) * (size_t)ldc + jc;
            double *c1 = C + (size_t)(i + 1) * (size_t)ldc + jc;
            double *c2 = C + (size_t)(i + 2) * (size_t)ldc + jc;
            double *c3 = C + (size_t)(i + 3) * (size_t)ldc + jc;
            int j = 0;
            for (; j + 12 <= nb; j += 12) {
                gemm_micro_4x12(K, alpha, a0, a1, a2, a3, B + jc + j, ldb, beta,
                                c0 + j, c1 + j, c2 + j, c3 + j);
            }
            for (; j + 4 <= nb; j += 4) {
                __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
                __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
                for (int k = 0; k < K; ++k) {
                    __m256d bv =
                        _mm256_loadu_pd(B + (size_t)k * (size_t)ldb + jc + j);
                    s0 = _mm256_fmadd_pd(_mm256_set1_pd(a0[k]), bv, s0);
                    s1 = _mm256_fmadd_pd(_mm256_set1_pd(a1[k]), bv, s1);
                    s2 = _mm256_fmadd_pd(_mm256_set1_pd(a2[k]), bv, s2);
                    s3 = _mm256_fmadd_pd(_mm256_set1_pd(a3[k]), bv, s3);
                }
                if (alpha != 1.0) {
                    __m256d va = _mm256_set1_pd(alpha);
                    s0 = _mm256_mul_pd(s0, va);
                    s1 = _mm256_mul_pd(s1, va);
                    s2 = _mm256_mul_pd(s2, va);
                    s3 = _mm256_mul_pd(s3, va);
                }
                if (beta == 0.0) {
                    _mm256_storeu_pd(c0 + j, s0);
                    _mm256_storeu_pd(c1 + j, s1);
                    _mm256_storeu_pd(c2 + j, s2);
                    _mm256_storeu_pd(c3 + j, s3);
                } else {
                    __m256d vb = _mm256_set1_pd(beta);
                    _mm256_storeu_pd(
                        c0 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c0 + j), s0));
                    _mm256_storeu_pd(
                        c1 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c1 + j), s1));
                    _mm256_storeu_pd(
                        c2 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c2 + j), s2));
                    _mm256_storeu_pd(
                        c3 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c3 + j), s3));
                }
            }
            for (; j < nb; ++j) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (int k = 0; k < K; ++k) {
                    double bv = B[(size_t)k * (size_t)ldb + jc + j];
                    s0 += a0[k] * bv;
                    s1 += a1[k] * bv;
                    s2 += a2[k] * bv;
                    s3 += a3[k] * bv;
                }
                c0[j] = (beta == 0.0) ? alpha * s0 : beta * c0[j] + alpha * s0;
                c1[j] = (beta == 0.0) ? alpha * s1 : beta * c1[j] + alpha * s1;
                c2[j] = (beta == 0.0) ? alpha * s2 : beta * c2[j] + alpha * s2;
                c3[j] = (beta == 0.0) ? alpha * s3 : beta * c3[j] + alpha * s3;
            }
        }
        int rem = M - i;
        if (rem == 3) {
            const double *a0 = A + (size_t)(i + 0) * (size_t)lda;
            const double *a1 = A + (size_t)(i + 1) * (size_t)lda;
            const double *a2 = A + (size_t)(i + 2) * (size_t)lda;
            double *c0 = C + (size_t)(i + 0) * (size_t)ldc + jc;
            double *c1 = C + (size_t)(i + 1) * (size_t)ldc + jc;
            double *c2 = C + (size_t)(i + 2) * (size_t)ldc + jc;
            int j = 0;
            for (; j + 12 <= nb; j += 12) {
                gemm_micro_3x12(K, alpha, a0, a1, a2, B + jc + j, ldb, beta,
                                c0 + j, c1 + j, c2 + j);
            }
            for (; j + 4 <= nb; j += 4) {
                __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(),
                        s2 = _mm256_setzero_pd();
                for (int k = 0; k < K; ++k) {
                    __m256d bv =
                        _mm256_loadu_pd(B + (size_t)k * (size_t)ldb + jc + j);
                    s0 = _mm256_fmadd_pd(_mm256_set1_pd(a0[k]), bv, s0);
                    s1 = _mm256_fmadd_pd(_mm256_set1_pd(a1[k]), bv, s1);
                    s2 = _mm256_fmadd_pd(_mm256_set1_pd(a2[k]), bv, s2);
                }
                if (alpha != 1.0) {
                    __m256d va = _mm256_set1_pd(alpha);
                    s0 = _mm256_mul_pd(s0, va);
                    s1 = _mm256_mul_pd(s1, va);
                    s2 = _mm256_mul_pd(s2, va);
                }
                if (beta == 0.0) {
                    _mm256_storeu_pd(c0 + j, s0);
                    _mm256_storeu_pd(c1 + j, s1);
                    _mm256_storeu_pd(c2 + j, s2);
                } else {
                    __m256d vb = _mm256_set1_pd(beta);
                    _mm256_storeu_pd(
                        c0 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c0 + j), s0));
                    _mm256_storeu_pd(
                        c1 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c1 + j), s1));
                    _mm256_storeu_pd(
                        c2 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c2 + j), s2));
                }
            }
            for (; j < nb; ++j) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                for (int k = 0; k < K; ++k) {
                    double bv = B[(size_t)k * (size_t)ldb + jc + j];
                    s0 += a0[k] * bv;
                    s1 += a1[k] * bv;
                    s2 += a2[k] * bv;
                }
                c0[j] = (beta == 0.0) ? alpha * s0 : beta * c0[j] + alpha * s0;
                c1[j] = (beta == 0.0) ? alpha * s1 : beta * c1[j] + alpha * s1;
                c2[j] = (beta == 0.0) ? alpha * s2 : beta * c2[j] + alpha * s2;
            }
        } else if (rem == 2) {
            const double *a0 = A + (size_t)(i + 0) * (size_t)lda;
            const double *a1 = A + (size_t)(i + 1) * (size_t)lda;
            double *c0 = C + (size_t)(i + 0) * (size_t)ldc + jc;
            double *c1 = C + (size_t)(i + 1) * (size_t)ldc + jc;
            int j = 0;
            for (; j + 12 <= nb; j += 12) {
                gemm_micro_2x12(K, alpha, a0, a1, B + jc + j, ldb, beta, c0 + j,
                                c1 + j);
            }
            for (; j + 4 <= nb; j += 4) {
                __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
                for (int k = 0; k < K; ++k) {
                    __m256d bv =
                        _mm256_loadu_pd(B + (size_t)k * (size_t)ldb + jc + j);
                    s0 = _mm256_fmadd_pd(_mm256_set1_pd(a0[k]), bv, s0);
                    s1 = _mm256_fmadd_pd(_mm256_set1_pd(a1[k]), bv, s1);
                }
                if (alpha != 1.0) {
                    __m256d va = _mm256_set1_pd(alpha);
                    s0 = _mm256_mul_pd(s0, va);
                    s1 = _mm256_mul_pd(s1, va);
                }
                if (beta == 0.0) {
                    _mm256_storeu_pd(c0 + j, s0);
                    _mm256_storeu_pd(c1 + j, s1);
                } else {
                    __m256d vb = _mm256_set1_pd(beta);
                    _mm256_storeu_pd(
                        c0 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c0 + j), s0));
                    _mm256_storeu_pd(
                        c1 + j, _mm256_fmadd_pd(vb, _mm256_loadu_pd(c1 + j), s1));
                }
            }
            for (; j < nb; ++j) {
                double s0 = 0.0, s1 = 0.0;
                for (int k = 0; k < K; ++k) {
                    double bv = B[(size_t)k * (size_t)ldb + jc + j];
                    s0 += a0[k] * bv;
                    s1 += a1[k] * bv;
                }
                c0[j] = (beta == 0.0) ? alpha * s0 : beta * c0[j] + alpha * s0;
                c1[j] = (beta == 0.0) ? alpha * s1 : beta * c1[j] + alpha * s1;
            }
        } else if (rem == 1) {
            const double *a0 = A + (size_t)i * (size_t)lda;
            double *c0 = C + (size_t)i * (size_t)ldc + jc;
            int j = 0;
            for (; j + 12 <= nb; j += 12) {
                gemm_micro_1x12(K, alpha, a0, B + jc + j, ldb, beta, c0 + j);
            }
            for (; j + 4 <= nb; j += 4) {
                __m256d s0 = _mm256_setzero_pd();
                for (int k = 0; k < K; ++k) {
                    s0 = _mm256_fmadd_pd(
                        _mm256_set1_pd(a0[k]),
                        _mm256_loadu_pd(B + (size_t)k * (size_t)ldb + jc + j), s0);
                }
                if (alpha != 1.0)
                    s0 = _mm256_mul_pd(s0, _mm256_set1_pd(alpha));
                if (beta == 0.0) {
                    _mm256_storeu_pd(c0 + j, s0);
                } else {
                    _mm256_storeu_pd(c0 + j,
                                     _mm256_fmadd_pd(_mm256_set1_pd(beta),
                                                     _mm256_loadu_pd(c0 + j), s0));
                }
            }
            for (; j < nb; ++j) {
                double s0 = 0.0;
                for (int k = 0; k < K; ++k)
                    s0 += a0[k] * B[(size_t)k * (size_t)ldb + jc + j];
                c0[j] = (beta == 0.0) ? alpha * s0 : beta * c0[j] + alpha * s0;
            }
        }
    }
#else
    const int NC = 128;
    for (int jc = 0; jc < N; jc += NC) {
        int nb = (jc + NC <= N) ? NC : (N - jc);
        for (int i = 0; i < M; ++i) {
            const double *ar = A + (size_t)i * (size_t)lda;
            double *cr = C + (size_t)i * (size_t)ldc + jc;
            if (beta == 0.0) {
                for (int j = 0; j < nb; ++j)
                    cr[j] = 0.0;
            } else if (beta != 1.0) {
                for (int j = 0; j < nb; ++j)
                    cr[j] *= beta;
            }
            for (int k = 0; k < K; ++k) {
                double aik = alpha * ar[k];
                const double *bk = B + (size_t)k * (size_t)ldb + jc;
                for (int j = 0; j < nb; ++j)
                    cr[j] += aik * bk[j];
            }
        }
    }
#endif
}

/* OpenMP row-tiled wrapper around AVX2+FMA gemm_rm_f64 for P2M and L2P */
void pareto_batched_matmul_f64(int M, int N, int K, const double *restrict A,
                               const double *restrict B, int accumulate,
                               double *restrict C) {
    if (M <= 0 || N <= 0 || K <= 0)
        return;
    const double beta = accumulate ? 1.0 : 0.0;
    const int MB = 16;
#pragma omp parallel for schedule(static) if (M >= 8)
    for (int i0 = 0; i0 < M; i0 += MB) {
        int mb = (i0 + MB <= M) ? MB : (M - i0);
        gemm_rm_f64(mb, N, K, 1.0, A + (size_t)i0 * (size_t)K, K, B, N, beta,
                    C + (size_t)i0 * (size_t)N, N);
    }
}

/* =========================================================================
 * 2. Fast C99+OpenMP 1D localized Gaussian box-integral quadrature
 *    Computes int_{-0.5}^{0.5} exp(-alpha * (shift + scale_t*xi[i] - scale_s*y)^2)
 *             * L_j(y) * scale_s dy
 * ========================================================================= */

static inline void eval_lagrange_1d_pt(int q, const double *restrict xi,
                                       const double *restrict bw, double x,
                                       double *restrict l_out) {
    double sum_w = 0.0;
    for (int j = 0; j < q; ++j) {
        double d = x - xi[j];
        if (fabs(d) < 1.0e-14) {
            for (int k = 0; k < q; ++k)
                l_out[k] = 0.0;
            l_out[j] = 1.0;
            return;
        }
        double t = bw[j] / d;
        l_out[j] = t;
        sum_w += t;
    }
    double inv_s = 1.0 / sum_w;
    for (int j = 0; j < q; ++j)
        l_out[j] *= inv_s;
}

void pareto_build_1d_gauss_mats(int q, int n_alphas, const double *restrict alphas,
                                int n_shifts, const double *restrict shifts,
                                double scale_t, double scale_s,
                                const double *restrict xi,
                                const double *restrict bw, int n_gl,
                                const double *restrict gx,
                                const double *restrict gw,
                                double *restrict out_mats) {
    /* out_mats has shape (n_shifts, n_alphas, q, q) */
    const size_t q2 = (size_t)q * (size_t)q;
    const int total = n_shifts * n_alphas;
#pragma omp parallel for schedule(dynamic, 2) if (total >= 16)
    for (int idx = 0; idx < total; ++idx) {
        const int is = idx / n_alphas;
        const int m = idx % n_alphas;
        const double alpha = alphas[m];
        const double sh = shifts[is];
        double *mat = out_mats + ((size_t)is * (size_t)n_alphas + (size_t)m) * q2;
        memset(mat, 0, q2 * sizeof(double));
        const double eff_alpha = alpha * scale_s * scale_s;
        const double sigma =
            (eff_alpha > 1.0e-12) ? (1.0 / sqrt(eff_alpha)) : 1.0e6;
        const double r_cut = 6.5 * sigma;
        double lvals[MAX_Q];
        double cuts[8];
        for (int i = 0; i < q; ++i) {
            const double c_y = (sh + scale_t * xi[i]) / scale_s;
            const double lo = (c_y - r_cut > -0.5) ? (c_y - r_cut) : -0.5;
            const double hi = (c_y + r_cut < 0.5) ? (c_y + r_cut) : 0.5;
            if (hi <= lo)
                continue;
            int n_cuts = 0;
            cuts[n_cuts++] = lo;
            if (eff_alpha > 1.5) {
                double p0 = c_y - 2.0 * sigma;
                double p1 = c_y;
                double p2 = c_y + 2.0 * sigma;
                if (p0 > lo && p0 < hi)
                    cuts[n_cuts++] = p0;
                if (p1 > lo && p1 < hi)
                    cuts[n_cuts++] = p1;
                if (p2 > lo && p2 < hi)
                    cuts[n_cuts++] = p2;
            }
            cuts[n_cuts++] = hi;
            double *row = mat + (size_t)i * (size_t)q;
            for (int ip = 0; ip < n_cuts - 1; ++ip) {
                const double a = cuts[ip];
                const double b = cuts[ip + 1];
                const double mid = 0.5 * (a + b);
                const double half = 0.5 * (b - a);
                for (int ig = 0; ig < n_gl; ++ig) {
                    const double y = mid + half * gx[ig];
                    const double diff = (sh + scale_t * xi[i]) - scale_s * y;
                    const double arg = alpha * diff * diff;
                    if (arg > 680.0)
                        continue;
                    const double w = half * gw[ig] * scale_s * exp(-arg);
                    if (fabs(w) < 1.0e-300)
                        continue;
                    eval_lagrange_1d_pt(q, xi, bw, y, lvals);
                    for (int j = 0; j < q; ++j) {
                        row[j] += w * lvals[j];
                    }
                }
            }
            for (int j = 0; j < q; ++j) {
                if (fabs(row[j]) < 1.0e-300)
                    row[j] = 0.0;
            }
        }
    }
}

/* =========================================================================
 * 3. Batched Parity-Folded + Low-Rank/Dense 1D Separable SOG Sweep Engine
 *    Works on BOTH uniform 3D grids and sparse adaptive octree levels!
 * ========================================================================= */

static inline void fold_parity_batch_f64(int q, int q_ev, int q_od, int N,
                                         const double *restrict X,
                                         double *restrict Ve,
                                         double *restrict Vo) {
    const int q_half = q >> 1;
    for (int j = 0; j < q_half; ++j) {
        const double *xa = X + (size_t)j * (size_t)N;
        const double *xb = X + (size_t)(q - 1 - j) * (size_t)N;
        double *ve = Ve + (size_t)j * (size_t)N;
        double *vo = Vo + (size_t)j * (size_t)N;
        int p = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= N; p += 4) {
            __m256d va = _mm256_loadu_pd(xa + p);
            __m256d vb = _mm256_loadu_pd(xb + p);
            _mm256_storeu_pd(ve + p, _mm256_add_pd(va, vb));
            _mm256_storeu_pd(vo + p, _mm256_sub_pd(va, vb));
        }
#endif
        for (; p < N; ++p) {
            ve[p] = xa[p] + xb[p];
            vo[p] = xa[p] - xb[p];
        }
    }
    if (q & 1) {
        memcpy(Ve + (size_t)q_half * (size_t)N, X + (size_t)q_half * (size_t)N,
               (size_t)N * sizeof(double));
    }
    (void)q_ev;
    (void)q_od;
}

static inline void unfold_parity_batch_f64(int q, int q_ev, int q_od, int N,
                                           const double *restrict Ye,
                                           const double *restrict Yo,
                                           double *restrict Y) {
    const int q_half = q >> 1;
    for (int i = 0; i < q_half; ++i) {
        const double *ye = Ye + (size_t)i * (size_t)N;
        const double *yo = Yo + (size_t)i * (size_t)N;
        double *ya = Y + (size_t)i * (size_t)N;
        double *yb = Y + (size_t)(q - 1 - i) * (size_t)N;
        int p = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= N; p += 4) {
            __m256d ve = _mm256_loadu_pd(ye + p);
            __m256d vo = _mm256_loadu_pd(yo + p);
            _mm256_storeu_pd(ya + p, _mm256_add_pd(ve, vo));
            _mm256_storeu_pd(yb + p, _mm256_sub_pd(ve, vo));
        }
#endif
        for (; p < N; ++p) {
            ya[p] = ye[p] + yo[p];
            yb[p] = ye[p] - yo[p];
        }
    }
    if (q & 1) {
        memcpy(Y + (size_t)q_half * (size_t)N, Ye + (size_t)q_half * (size_t)N,
               (size_t)N * sizeof(double));
    }
    (void)q_ev;
    (void)q_od;
}

static inline void apply_parity_batch_f64(int q, int q_ev, int q_od, int N,
                                          const double *restrict E,
                                          const double *restrict O,
                                          const double *restrict X,
                                          double *restrict Y, double *restrict Ve,
                                          double *restrict Vo, double *restrict Ye,
                                          double *restrict Yo) {
    fold_parity_batch_f64(q, q_ev, q_od, N, X, Ve, Vo);
    gemm_rm_f64(q_ev, N, q_ev, 1.0, E, q_ev, Ve, N, 0.0, Ye, N);
    if (q_od > 0) {
        gemm_rm_f64(q_od, N, q_od, 1.0, O, q_od, Vo, N, 0.0, Yo, N);
    }
    unfold_parity_batch_f64(q, q_ev, q_od, N, Ye, Yo, Y);
}

/* Single-box cyclic transpose: src[q, q^2] -> dst[q^2, q] with 4x4 AVX2 blocking
 */
static inline void cyclic_transpose_box_f64(int q, const double *restrict src,
                                            double *restrict dst) {
    const int q2 = q * q;
    int a = 0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; a + 4 <= q; a += 4) {
        const double *r0 = src + (size_t)(a + 0) * (size_t)q2;
        const double *r1 = src + (size_t)(a + 1) * (size_t)q2;
        const double *r2 = src + (size_t)(a + 2) * (size_t)q2;
        const double *r3 = src + (size_t)(a + 3) * (size_t)q2;
        int p = 0;
        for (; p + 4 <= q2; p += 4) {
            __m256d v0 = _mm256_loadu_pd(r0 + p);
            __m256d v1 = _mm256_loadu_pd(r1 + p);
            __m256d v2 = _mm256_loadu_pd(r2 + p);
            __m256d v3 = _mm256_loadu_pd(r3 + p);
            __m256d t0 = _mm256_unpacklo_pd(v0, v1);
            __m256d t1 = _mm256_unpackhi_pd(v0, v1);
            __m256d t2 = _mm256_unpacklo_pd(v2, v3);
            __m256d t3 = _mm256_unpackhi_pd(v2, v3);
            _mm256_storeu_pd(dst + (size_t)(p + 0) * (size_t)q + a,
                             _mm256_permute2f128_pd(t0, t2, 0x20));
            _mm256_storeu_pd(dst + (size_t)(p + 1) * (size_t)q + a,
                             _mm256_permute2f128_pd(t1, t3, 0x20));
            _mm256_storeu_pd(dst + (size_t)(p + 2) * (size_t)q + a,
                             _mm256_permute2f128_pd(t0, t2, 0x31));
            _mm256_storeu_pd(dst + (size_t)(p + 3) * (size_t)q + a,
                             _mm256_permute2f128_pd(t1, t3, 0x31));
        }
        for (; p < q2; ++p) {
            double *dp = dst + (size_t)p * (size_t)q + a;
            dp[0] = r0[p];
            dp[1] = r1[p];
            dp[2] = r2[p];
            dp[3] = r3[p];
        }
    }
#endif
    for (; a < q; ++a) {
        const double *sa = src + (size_t)a * (size_t)q2;
        for (int p = 0; p < q2; ++p)
            dst[(size_t)p * (size_t)q + (size_t)a] = sa[p];
    }
}

/* Single-box cyclic accumulate: dst[q^2, q] += w * transpose(src[q, q^2]) */
static inline void cyclic_accum_box_f64(int q, double w,
                                        const double *restrict src,
                                        double *restrict dst) {
    const int q2 = q * q;
    int a = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256d vw = _mm256_set1_pd(w);
    for (; a + 4 <= q; a += 4) {
        const double *r0 = src + (size_t)(a + 0) * (size_t)q2;
        const double *r1 = src + (size_t)(a + 1) * (size_t)q2;
        const double *r2 = src + (size_t)(a + 2) * (size_t)q2;
        const double *r3 = src + (size_t)(a + 3) * (size_t)q2;
        int p = 0;
        for (; p + 4 <= q2; p += 4) {
            __m256d v0 = _mm256_loadu_pd(r0 + p);
            __m256d v1 = _mm256_loadu_pd(r1 + p);
            __m256d v2 = _mm256_loadu_pd(r2 + p);
            __m256d v3 = _mm256_loadu_pd(r3 + p);
            __m256d t0 = _mm256_unpacklo_pd(v0, v1);
            __m256d t1 = _mm256_unpackhi_pd(v0, v1);
            __m256d t2 = _mm256_unpacklo_pd(v2, v3);
            __m256d t3 = _mm256_unpackhi_pd(v2, v3);
            double *d0 = dst + (size_t)(p + 0) * (size_t)q + a;
            double *d1 = dst + (size_t)(p + 1) * (size_t)q + a;
            double *d2 = dst + (size_t)(p + 2) * (size_t)q + a;
            double *d3 = dst + (size_t)(p + 3) * (size_t)q + a;
            _mm256_storeu_pd(
                d0, _mm256_fmadd_pd(vw, _mm256_permute2f128_pd(t0, t2, 0x20),
                                    _mm256_loadu_pd(d0)));
            _mm256_storeu_pd(
                d1, _mm256_fmadd_pd(vw, _mm256_permute2f128_pd(t1, t3, 0x20),
                                    _mm256_loadu_pd(d1)));
            _mm256_storeu_pd(
                d2, _mm256_fmadd_pd(vw, _mm256_permute2f128_pd(t0, t2, 0x31),
                                    _mm256_loadu_pd(d2)));
            _mm256_storeu_pd(
                d3, _mm256_fmadd_pd(vw, _mm256_permute2f128_pd(t1, t3, 0x31),
                                    _mm256_loadu_pd(d3)));
        }
        for (; p < q2; ++p) {
            double *dp = dst + (size_t)p * (size_t)q + a;
            dp[0] += w * r0[p];
            dp[1] += w * r1[p];
            dp[2] += w * r2[p];
            dp[3] += w * r3[p];
        }
    }
#endif
    for (; a < q; ++a) {
        const double *sa = src + (size_t)a * (size_t)q2;
        for (int p = 0; p < q2; ++p)
            dst[(size_t)p * (size_t)q + (size_t)a] += w * sa[p];
    }
}

/* Single-box 3D Laplacian directly on contiguous box X[q, q^2] -> dst[q, q^2] */
static void apply_laplacian_box_f64(int q, int q_ev, int q_od,
                                    const double *restrict d2_e,
                                    const double *restrict d2_o,
                                    const double *restrict X, double *restrict dst,
                                    double *restrict rot1, double *restrict rot2,
                                    double *restrict Ve, double *restrict Vo,
                                    double *restrict Ye, double *restrict Yo) {
    const int q2 = q * q;
    /* X-axis: dst = D2_x X */
    apply_parity_batch_f64(q, q_ev, q_od, q2, d2_e, d2_o, X, dst, Ve, Vo, Ye, Yo);
    /* Y-axis: rot1[iy, iz, ix] = trans(X), rot2 = D2_y rot1, accum into dst */
    cyclic_transpose_box_f64(q, X, rot1);
    apply_parity_batch_f64(q, q_ev, q_od, q2, d2_e, d2_o, rot1, rot2, Ve, Vo, Ye,
                           Yo);
    for (int iy = 0; iy < q; ++iy) {
        const double *ry = rot2 + (size_t)iy * (size_t)q2;
        for (int iz = 0; iz < q; ++iz) {
            const double *ryz = ry + (size_t)iz * (size_t)q;
            for (int ix = 0; ix < q; ++ix) {
                dst[(size_t)ix * (size_t)q2 + (size_t)(iy * q + iz)] += ryz[ix];
            }
        }
    }
    /* Z-axis: rot2[iz, ix, iy] = trans(rot1), rot1 = D2_z rot2, accum into dst */
    cyclic_transpose_box_f64(q, rot1, rot2);
    apply_parity_batch_f64(q, q_ev, q_od, q2, d2_e, d2_o, rot2, rot1, Ve, Vo, Ye,
                           Yo);
    cyclic_accum_box_f64(q, 1.0, rot1, dst);
}

/* Zero-copy L1-resident single-box 1D sweep stage with 3 neighbor pointers [prev,
 * self, next] */
static inline void sweep_stage_one_box_f64(
    int q, int q_ev, int q_od, int32_t ip, int32_t is, int32_t in_,
    const double *restrict src_all, int mode, int r, const double *restrict Em,
    const double *restrict Om, const double *restrict Um,
    const double *restrict Vm, const double *restrict u_rev,
    const double *restrict v_rev, const double *restrict Gp,
    const double *restrict gm_buf, double *restrict Ybuf, double *restrict Ve,
    double *restrict Vo, double *restrict Ye, double *restrict Yo,
    double *restrict lr_tmp) {
    const int q2 = q * q;
    const size_t n_q = (size_t)q * (size_t)q2;
    int has_y = 0;

    if (is >= 0) {
        apply_parity_batch_f64(q, q_ev, q_od, q2, Em, Om,
                               src_all + (size_t)is * n_q, Ybuf, Ve, Vo, Ye, Yo);
        has_y = 1;
    }
    if (ip >= 0) {
        const double beta_y = has_y ? 1.0 : 0.0;
        const double *sp = src_all + (size_t)ip * n_q;
        if (mode == 1) {
            gemm_rm_f64(r, q2, q, 1.0, Vm, q, sp, q2, 0.0, lr_tmp, q2);
            gemm_rm_f64(q, q2, r, 1.0, Um, r, lr_tmp, q2, beta_y, Ybuf, q2);
        } else {
            gemm_rm_f64(q, q2, q, 1.0, Gp, q, sp, q2, beta_y, Ybuf, q2);
        }
        has_y = 1;
    }
    if (in_ >= 0) {
        const double beta_y = has_y ? 1.0 : 0.0;
        const double *sn = src_all + (size_t)in_ * n_q;
        if (mode == 1) {
            gemm_rm_f64(r, q2, q, 1.0, v_rev, q, sn, q2, 0.0, lr_tmp, q2);
            gemm_rm_f64(q, q2, r, 1.0, u_rev, r, lr_tmp, q2, beta_y, Ybuf, q2);
        } else {
            gemm_rm_f64(q, q2, q, 1.0, gm_buf, q, sn, q2, beta_y, Ybuf, q2);
        }
        has_y = 1;
    }
    if (!has_y) {
        memset(Ybuf, 0, n_q * sizeof(double));
    }
}

/* Main zero-copy L1-resident SOG List-1 kernel supporting uniform & sparse
 * adaptive topologies */
int pareto_sog_list1_apply_f64(
    int n_s0, int n_s1, int n_s2, int q,
    const int32_t *restrict x_nbr, /* (n_s1, 3) indices into S0 */
    const int32_t *restrict y_nbr, /* (n_s2, 3) indices into S1 */
    const int32_t *restrict z_nbr, /* (n_s0, 3) indices into S2 */
    int n_terms, const double *restrict weights, const double *restrict e_blocks,
    const double *restrict o_blocks, const int32_t *restrict off_mode,
    const int32_t *restrict off_rank, const int32_t *restrict off_u_pos,
    const int32_t *restrict off_v_pos, const int32_t *restrict off_d_pos,
    const double *restrict u_flat, const double *restrict v_flat,
    const double *restrict d_flat, double c0, double c1, double c2,
    const double *restrict d2_e, const double *restrict d2_o, double out_scale,
    const double *restrict f_s0, double *restrict out_s0) {
    if (q <= 0 || q > MAX_Q)
        return -1;
    if (n_s0 <= 0)
        return 0;
    const int q2 = q * q;
    const size_t n_q = (size_t)q2 * (size_t)q;
    const int q_ev = (q + 1) >> 1;
    const int q_od = q >> 1;
    const size_t e_stride = (size_t)q_ev * (size_t)q_ev;
    const size_t o_stride = (size_t)q_od * (size_t)q_od;

    int n_coupled = 0;
    for (int m = 0; m < n_terms; ++m) {
        if (off_mode[m] > 0)
            ++n_coupled;
    }

    /* Mode-parallel eliminates all OpenMP barriers for L=1, L=2, and adaptive
     * levels */
    const size_t grid_bytes = (size_t)(n_s0 + n_s1 + n_s2) * n_q * sizeof(double);
    int use_mode_parallel =
        (n_coupled >= 4 && grid_bytes <= (size_t)(16 * 1024 * 1024) &&
         n_s0 <= 512);

    /* 1. Fused L1-resident zero-copy box-local pass: tail moments + all self-only
     * terms */
    int alloc_err = 0;
#pragma omp parallel if (n_s0 >= 4)
    {
        double *ws = (double *)malloc(9 * n_q * sizeof(double));
        if (!ws) {
#pragma omp atomic write
            alloc_err = 1;
        }
        double *acc_b = ws;
        double *r1_b = ws ? ws + 1 * n_q : NULL;
        double *r2_b = ws ? ws + 2 * n_q : NULL;
        double *r3_b = ws ? ws + 3 * n_q : NULL;
        double *r4_b = ws ? ws + 4 * n_q : NULL;
        double *ve_b = ws ? ws + 5 * n_q : NULL;
        double *vo_b = ws ? ws + 6 * n_q : NULL;
        double *ye_b = ws ? ws + 7 * n_q : NULL;
        double *yo_b = ws ? ws + 8 * n_q : NULL;

#pragma omp for schedule(static)
        for (int b = 0; b < n_s0; ++b) {
            if (!ws)
                continue;
            const double *fb = f_s0 + (size_t)b * n_q;
            memset(acc_b, 0, n_q * sizeof(double));

            if (c0 != 0.0) {
                for (size_t p = 0; p < n_q; ++p)
                    acc_b[p] += c0 * fb[p];
            }
            if (c1 != 0.0 || c2 != 0.0) {
                apply_laplacian_box_f64(q, q_ev, q_od, d2_e, d2_o, fb, r1_b, r2_b,
                                        r3_b, ve_b, vo_b, ye_b, yo_b);
                if (c1 != 0.0) {
                    for (size_t p = 0; p < n_q; ++p)
                        acc_b[p] += c1 * r1_b[p];
                }
                if (c2 != 0.0) {
                    apply_laplacian_box_f64(q, q_ev, q_od, d2_e, d2_o, r1_b, r2_b,
                                            r3_b, r4_b, ve_b, vo_b, ye_b, yo_b);
                    for (size_t p = 0; p < n_q; ++p)
                        acc_b[p] += c2 * r2_b[p];
                }
            }

            for (int m = 0; m < n_terms; ++m) {
                if (off_mode[m] != 0)
                    continue;
                const double wm = weights[m];
                const double *Em = e_blocks + (size_t)m * e_stride;
                const double *Om = o_blocks + (size_t)m * o_stride;
                apply_parity_batch_f64(q, q_ev, q_od, q2, Em, Om, fb, r1_b, ve_b,
                                       vo_b, ye_b, yo_b);
                cyclic_transpose_box_f64(q, r1_b, r2_b);
                apply_parity_batch_f64(q, q_ev, q_od, q2, Em, Om, r2_b, r1_b, ve_b,
                                       vo_b, ye_b, yo_b);
                cyclic_transpose_box_f64(q, r1_b, r2_b);
                apply_parity_batch_f64(q, q_ev, q_od, q2, Em, Om, r2_b, r1_b, ve_b,
                                       vo_b, ye_b, yo_b);
                cyclic_accum_box_f64(q, wm, r1_b, acc_b);
            }

            double *ob = out_s0 + (size_t)b * n_q;
            for (size_t p = 0; p < n_q; ++p)
                ob[p] += out_scale * acc_b[p];
        }
        free(ws);
    }
    if (alloc_err)
        return -2;

    if (n_coupled == 0)
        return 0;

    /* 2. Coupled 3-stage separable sweep */
    if (use_mode_parallel) {
        int n_threads = 1;
#ifdef _OPENMP
        n_threads = omp_get_max_threads();
        if (n_threads > n_coupled)
            n_threads = n_coupled;
#endif
        const size_t s0_tot = (size_t)n_s0 * n_q;
        double *out_priv_all =
            (double *)calloc((size_t)n_threads * s0_tot, sizeof(double));
        if (!out_priv_all)
            return -2;

#pragma omp parallel num_threads(n_threads)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            double *out_p = out_priv_all + (size_t)tid * s0_tot;
            double *t1 = (double *)malloc((size_t)n_s1 * n_q * sizeof(double));
            double *t2 = (double *)malloc((size_t)n_s2 * n_q * sizeof(double));
            double *ws = (double *)malloc(6 * n_q * sizeof(double));
            if (!t1 || !t2 || !ws) {
#pragma omp atomic write
                alloc_err = 1;
            }
            double *Ybuf = ws;
            double *Ve = ws ? ws + 1 * n_q : NULL;
            double *Vo = ws ? ws + 2 * n_q : NULL;
            double *Ye = ws ? ws + 3 * n_q : NULL;
            double *Yo = ws ? ws + 4 * n_q : NULL;
            double *lrt = ws ? ws + 5 * n_q : NULL;
            double u_rev[MAX_Q * MAX_Q], v_rev[MAX_Q * MAX_Q],
                gm_buf[MAX_Q * MAX_Q];

#pragma omp for schedule(dynamic, 1)
            for (int m = 0; m < n_terms; ++m) {
                const int mode = off_mode[m];
                if (mode == 0 || !t1 || !t2 || !ws)
                    continue;
                const double wm = weights[m] * out_scale;
                const double *Em = e_blocks + (size_t)m * e_stride;
                const double *Om = o_blocks + (size_t)m * o_stride;
                const int r = off_rank[m];
                const double *Um = NULL, *Vm = NULL, *Gp = NULL;
                if (mode == 1) {
                    Um = u_flat + off_u_pos[m];
                    Vm = v_flat + off_v_pos[m];
                    for (int i = 0; i < q; ++i)
                        for (int k = 0; k < r; ++k)
                            u_rev[i * r + k] = Um[(q - 1 - i) * r + k];
                    for (int k = 0; k < r; ++k)
                        for (int j = 0; j < q; ++j)
                            v_rev[k * q + j] = Vm[k * q + (q - 1 - j)];
                } else {
                    Gp = d_flat + off_d_pos[m];
                    for (int i = 0; i < q; ++i)
                        for (int j = 0; j < q; ++j)
                            gm_buf[i * q + j] = Gp[(q - 1 - i) * q + (q - 1 - j)];
                }

                for (int b = 0; b < n_s1; ++b) {
                    sweep_stage_one_box_f64(
                        q, q_ev, q_od, x_nbr[3 * b + 0], x_nbr[3 * b + 1],
                        x_nbr[3 * b + 2], f_s0, mode, r, Em, Om, Um, Vm, u_rev,
                        v_rev, Gp, gm_buf, Ybuf, Ve, Vo, Ye, Yo, lrt);
                    cyclic_transpose_box_f64(q, Ybuf, t1 + (size_t)b * n_q);
                }
                for (int b = 0; b < n_s2; ++b) {
                    sweep_stage_one_box_f64(q, q_ev, q_od, y_nbr[3 * b + 0],
                                            y_nbr[3 * b + 1], y_nbr[3 * b + 2], t1,
                                            mode, r, Em, Om, Um, Vm, u_rev, v_rev,
                                            Gp, gm_buf, Ybuf, Ve, Vo, Ye, Yo, lrt);
                    cyclic_transpose_box_f64(q, Ybuf, t2 + (size_t)b * n_q);
                }
                for (int b = 0; b < n_s0; ++b) {
                    sweep_stage_one_box_f64(q, q_ev, q_od, z_nbr[3 * b + 0],
                                            z_nbr[3 * b + 1], z_nbr[3 * b + 2], t2,
                                            mode, r, Em, Om, Um, Vm, u_rev, v_rev,
                                            Gp, gm_buf, Ybuf, Ve, Vo, Ye, Yo, lrt);
                    cyclic_accum_box_f64(q, wm, Ybuf, out_p + (size_t)b * n_q);
                }
            }
            free(t1);
            free(t2);
            free(ws);
        }

        if (!alloc_err) {
#pragma omp parallel for schedule(static) if (s0_tot >= 4096)
            for (size_t i = 0; i < s0_tot; ++i) {
                double s = 0.0;
                for (int t = 0; t < n_threads; ++t)
                    s += out_priv_all[(size_t)t * s0_tot + i];
                out_s0[i] += s;
            }
        }
        free(out_priv_all);
        return alloc_err ? -2 : 0;
    }

    /* Box-parallel path for large box counts (> 512 boxes or > 16 MB) */
    double *t1 = (double *)malloc((size_t)n_s1 * n_q * sizeof(double));
    double *t2 = (double *)malloc((size_t)n_s2 * n_q * sizeof(double));
    if (!t1 || !t2) {
        free(t1);
        free(t2);
        return -2;
    }

#pragma omp parallel
    {
        double *ws = (double *)malloc(6 * n_q * sizeof(double));
        if (!ws) {
#pragma omp atomic write
            alloc_err = 1;
        }
        double *Ybuf = ws;
        double *Ve = ws ? ws + 1 * n_q : NULL;
        double *Vo = ws ? ws + 2 * n_q : NULL;
        double *Ye = ws ? ws + 3 * n_q : NULL;
        double *Yo = ws ? ws + 4 * n_q : NULL;
        double *lrt = ws ? ws + 5 * n_q : NULL;
        double u_rev[MAX_Q * MAX_Q], v_rev[MAX_Q * MAX_Q], gm_buf[MAX_Q * MAX_Q];

        for (int m = 0; m < n_terms; ++m) {
            const int mode = off_mode[m];
            if (mode == 0)
                continue;
            const double wm = weights[m] * out_scale;
            const double *Em = e_blocks + (size_t)m * e_stride;
            const double *Om = o_blocks + (size_t)m * o_stride;
            const int r = off_rank[m];
            const double *Um = NULL, *Vm = NULL, *Gp = NULL;
            if (mode == 1) {
                Um = u_flat + off_u_pos[m];
                Vm = v_flat + off_v_pos[m];
                for (int i = 0; i < q; ++i)
                    for (int k = 0; k < r; ++k)
                        u_rev[i * r + k] = Um[(q - 1 - i) * r + k];
                for (int k = 0; k < r; ++k)
                    for (int j = 0; j < q; ++j)
                        v_rev[k * q + j] = Vm[k * q + (q - 1 - j)];
            } else {
                Gp = d_flat + off_d_pos[m];
                for (int i = 0; i < q; ++i)
                    for (int j = 0; j < q; ++j)
                        gm_buf[i * q + j] = Gp[(q - 1 - i) * q + (q - 1 - j)];
            }

#pragma omp for schedule(static)
            for (int b = 0; b < n_s1; ++b) {
                if (!ws)
                    continue;
                sweep_stage_one_box_f64(q, q_ev, q_od, x_nbr[3 * b + 0],
                                        x_nbr[3 * b + 1], x_nbr[3 * b + 2], f_s0,
                                        mode, r, Em, Om, Um, Vm, u_rev, v_rev, Gp,
                                        gm_buf, Ybuf, Ve, Vo, Ye, Yo, lrt);
                cyclic_transpose_box_f64(q, Ybuf, t1 + (size_t)b * n_q);
            }

#pragma omp for schedule(static)
            for (int b = 0; b < n_s2; ++b) {
                if (!ws)
                    continue;
                sweep_stage_one_box_f64(q, q_ev, q_od, y_nbr[3 * b + 0],
                                        y_nbr[3 * b + 1], y_nbr[3 * b + 2], t1,
                                        mode, r, Em, Om, Um, Vm, u_rev, v_rev, Gp,
                                        gm_buf, Ybuf, Ve, Vo, Ye, Yo, lrt);
                cyclic_transpose_box_f64(q, Ybuf, t2 + (size_t)b * n_q);
            }

#pragma omp for schedule(static)
            for (int b = 0; b < n_s0; ++b) {
                if (!ws)
                    continue;
                sweep_stage_one_box_f64(q, q_ev, q_od, z_nbr[3 * b + 0],
                                        z_nbr[3 * b + 1], z_nbr[3 * b + 2], t2,
                                        mode, r, Em, Om, Um, Vm, u_rev, v_rev, Gp,
                                        gm_buf, Ybuf, Ve, Vo, Ye, Yo, lrt);
                cyclic_accum_box_f64(q, wm, Ybuf, out_s0 + (size_t)b * n_q);
            }
        }
        free(ws);
    }

    free(t1);
    free(t2);
    return alloc_err ? -2 : 0;
}

/* =========================================================================
 * 4. Zero-OOM 1D Separable Cross-Level SOG Pair Evaluator
 *    Targets grouped by target box (zero races, zero atomics).
 * ========================================================================= */

static inline void
contract_3d_box_f64(int q, const double *restrict Tx, const double *restrict Ty,
                    const double *restrict Tz, const double *restrict f_box,
                    double w, double *restrict out_box, double *restrict tmp1,
                    double *restrict tmp2) {
    const int q2 = q * q;
    /* X-axis: f_box[sx, sy*q+sz] -> tmp1[tx, sy*q+sz] */
    gemm_rm_f64(q, q2, q, 1.0, Tx, q, f_box, q2, 0.0, tmp1, q2);
    /* Transpose tmp1[tx, sy, sz] -> tmp2[sy, sz, tx] */
    for (int tx = 0; tx < q; ++tx) {
        const double *s = tmp1 + (size_t)tx * (size_t)q2;
        for (int p = 0; p < q2; ++p)
            tmp2[(size_t)p * (size_t)q + (size_t)tx] = s[p];
    }
    /* Y-axis: tmp2[sy, sz*q+tx] -> tmp1[ty, sz*q+tx] */
    gemm_rm_f64(q, q2, q, 1.0, Ty, q, tmp2, q2, 0.0, tmp1, q2);
    /* Transpose tmp1[ty, sz, tx] -> tmp2[sz, tx, ty] */
    for (int ty = 0; ty < q; ++ty) {
        const double *s = tmp1 + (size_t)ty * (size_t)q2;
        for (int p = 0; p < q2; ++p)
            tmp2[(size_t)p * (size_t)q + (size_t)ty] = s[p];
    }
    /* Z-axis: tmp2[sz, tx*q+ty] -> tmp1[tz, tx*q+ty] */
    gemm_rm_f64(q, q2, q, 1.0, Tz, q, tmp2, q2, 0.0, tmp1, q2);
    /* Cyclic accum tmp1[tz, tx, ty] -> out_box[tx, ty, tz] += w * tmp1 */
    for (int tz = 0; tz < q; ++tz) {
        const double *s = tmp1 + (size_t)tz * (size_t)q2;
        for (int p = 0; p < q2; ++p) {
            out_box[(size_t)p * (size_t)q + (size_t)tz] += w * s[p];
        }
    }
}

int pareto_sog_cross_level_apply_f64(
    int n_tgt_groups, const int32_t *restrict tgt_leaf_ids,
    const int32_t *restrict group_starts, const int32_t *restrict pair_src_leaf,
    const int32_t *restrict pair_sx, const int32_t *restrict pair_sy,
    const int32_t *restrict pair_sz, const double *restrict pair_scale, int q,
    int n_terms, const double *restrict weights,
    const double *restrict mats_1d,    /* (6, n_terms, q, q) */
    const uint8_t *restrict active_1d, /* (6, n_terms) */
    const double *restrict f_leaves, double *restrict out_leaves) {
    if (q <= 0 || q > MAX_Q)
        return -1;
    if (n_tgt_groups <= 0 || n_terms <= 0)
        return 0;
    const size_t q2 = (size_t)q * (size_t)q;
    const size_t n_q = q2 * (size_t)q;

#pragma omp parallel for schedule(dynamic, 2) if (n_tgt_groups >= 8)
    for (int g = 0; g < n_tgt_groups; ++g) {
        double tmp1[MAX_Q * MAX_Q * MAX_Q];
        double tmp2[MAX_Q * MAX_Q * MAX_Q];
        const int32_t t_leaf = tgt_leaf_ids[g];
        double *ob = out_leaves + (size_t)t_leaf * n_q;
        const int32_t p0 = group_starts[g];
        const int32_t p1 = group_starts[g + 1];
        for (int32_t ip = p0; ip < p1; ++ip) {
            const int32_t s_leaf = pair_src_leaf[ip];
            const int sx = pair_sx[ip];
            const int sy = pair_sy[ip];
            const int sz = pair_sz[ip];
            const double sc = pair_scale[ip];
            const double *fb = f_leaves + (size_t)s_leaf * n_q;
            const uint8_t *ax = active_1d + (size_t)sx * (size_t)n_terms;
            const uint8_t *ay = active_1d + (size_t)sy * (size_t)n_terms;
            const uint8_t *az = active_1d + (size_t)sz * (size_t)n_terms;
            const double *mx_base = mats_1d + (size_t)sx * (size_t)n_terms * q2;
            const double *my_base = mats_1d + (size_t)sy * (size_t)n_terms * q2;
            const double *mz_base = mats_1d + (size_t)sz * (size_t)n_terms * q2;
            for (int m = 0; m < n_terms; ++m) {
                if (!(ax[m] && ay[m] && az[m]))
                    continue;
                contract_3d_box_f64(
                    q, mx_base + (size_t)m * q2, my_base + (size_t)m * q2,
                    mz_base + (size_t)m * q2, fb, sc * weights[m], ob, tmp1, tmp2);
            }
        }
    }
    return 0;
}

/* =========================================================================
 * 5. Compiled C99+OpenMP Adaptive List-3 M2P, List-4 P2L, & Smooth GL P2P
 *    Matches volumential.fmm.exp_m2l Schmidt solid-harmonic basis exactly.
 * ========================================================================= */

static inline void eval_irregular_sh_point_f64(int p, double dx, double dy,
                                               double dz, double kappa_b,
                                               const double *restrict a_nm,
                                               const double *restrict b_nm,
                                               const double *restrict sec_c,
                                               const double *restrict sub_c,
                                               double *restrict out) {
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 <= 0.0) {
        const int n_sh = (p + 1) * (p + 1);
        memset(out, 0, (size_t)n_sh * sizeof(double));
        return;
    }
    const double inv_r = 1.0 / sqrt(r2);
    const double r = 1.0 / inv_r;
    const double ux = dx * inv_r;
    const double uy = dy * inv_r;
    const double uz = dz * inv_r;

    /* Evaluate Schmidt real spherical harmonics S_n^m on the unit sphere */
    double cm = 1.0, sm = 0.0;
    const double sqrt2 = 1.414213562373095048801688724209698079;
    for (int m = 0; m <= p; ++m) {
        if (m > 0) {
            double sc = sec_c[m];
            double nc = sc * (ux * cm - uy * sm);
            double ns = sc * (uy * cm + ux * sm);
            cm = nc;
            sm = ns;
        }
        double c2 = cm, s2 = sm;
        if (m == 0) {
            out[0] = c2;
        } else {
            out[m * m + 2 * m - 1] = sqrt2 * c2;
            out[m * m + 2 * m] = sqrt2 * s2;
        }
        if (m + 1 <= p) {
            double sb = sub_c[m] * uz;
            double c1 = sb * c2, s1 = sb * s2;
            int n1 = m + 1;
            if (m == 0) {
                out[n1 * n1] = c1;
            } else {
                out[n1 * n1 + 2 * m - 1] = sqrt2 * c1;
                out[n1 * n1 + 2 * m] = sqrt2 * s1;
            }
            for (int n = m + 2; n <= p; ++n) {
                int idx_ab = n * (n + 1) + m;
                double an_z = a_nm[idx_ab] * uz;
                double bn = b_nm[idx_ab];
                double c0 = an_z * c1 - bn * c2;
                double s0 = an_z * s1 - bn * s2;
                if (m == 0) {
                    out[n * n] = c0;
                } else {
                    out[n * n + 2 * m - 1] = sqrt2 * c0;
                    out[n * n + 2 * m] = sqrt2 * s0;
                }
                c2 = c1;
                c1 = c0;
                s2 = s1;
                s1 = s0;
            }
        }
    }

    /* Multiply degree n by inv_r^(n+1) (and scaled spherical k_n for Yukawa) */
    const double gr = kappa_b * r;
    const double exp_ngr = (kappa_b > 0.0) ? exp(-gr) : 1.0;
    double rn1 = inv_r;
    for (int n = 0; n <= p; ++n) {
        double rad = rn1;
        if (kappa_b > 0.0) {
            double poly = 1.0, term = 1.0;
            for (int k = 1; k <= n; ++k) {
                term *= gr * (2.0 * (double)(n - k + 1)) /
                        ((double)k * (double)(2 * n - k + 1));
                poly += term;
            }
            rad *= exp_ngr * poly;
        }
        int base = n * n;
        int cnt = 2 * n + 1;
        for (int j = 0; j < cnt; ++j)
            out[base + j] *= rad;
        rn1 *= inv_r;
    }
}

void pareto_sh_m2p_f64(int n_tgt_groups, const int32_t *restrict tgt_leaf_ids,
                       const int32_t *restrict group_starts,
                       const int32_t *restrict pair_src_box, int n_q,
                       const double *restrict unit_pts, /* (n_q, 3) */
                       const double *restrict leaf_ctr, /* (n_leaves, 3) */
                       const double *restrict leaf_h,   /* (n_leaves,) */
                       const double *restrict box_ctr,  /* (n_boxes, 3) */
                       const double *restrict box_h,    /* (n_boxes,) */
                       int p, double kappa, const double *restrict a_nm,
                       const double *restrict b_nm, const double *restrict sec_c,
                       const double *restrict sub_c,
                       const double *restrict mpoles, /* (n_boxes, n_sh) */
                       double *restrict out_leaves    /* (n_leaves, n_q) */
) {
    const int n_sh = (p + 1) * (p + 1);
    const double inv_4pi = 0.079577471545947667884441881686257181;
#pragma omp parallel for schedule(dynamic, 2) if (n_tgt_groups >= 8)
    for (int g = 0; g < n_tgt_groups; ++g) {
        double o_sh[(MAX_SH_P + 1) * (MAX_SH_P + 1)];
        const int32_t tl = tgt_leaf_ids[g];
        const double tcx = leaf_ctr[3 * tl + 0];
        const double tcy = leaf_ctr[3 * tl + 1];
        const double tcz = leaf_ctr[3 * tl + 2];
        const double th = leaf_h[tl];
        double *ob = out_leaves + (size_t)tl * (size_t)n_q;
        const int32_t p0 = group_starts[g];
        const int32_t p1 = group_starts[g + 1];
        for (int32_t ip = p0; ip < p1; ++ip) {
            const int32_t sb = pair_src_box[ip];
            const double scx = box_ctr[3 * sb + 0];
            const double scy = box_ctr[3 * sb + 1];
            const double scz = box_ctr[3 * sb + 2];
            const double sh = box_h[sb];
            const double inv_sh = 1.0 / sh;
            const double sc = inv_4pi * inv_sh;
            const double kb = kappa * sh;
            const double *mp = mpoles + (size_t)sb * (size_t)n_sh;
            for (int iq = 0; iq < n_q; ++iq) {
                const double dx = (tcx + th * unit_pts[3 * iq + 0] - scx) * inv_sh;
                const double dy = (tcy + th * unit_pts[3 * iq + 1] - scy) * inv_sh;
                const double dz = (tcz + th * unit_pts[3 * iq + 2] - scz) * inv_sh;
                eval_irregular_sh_point_f64(p, dx, dy, dz, kb, a_nm, b_nm, sec_c,
                                            sub_c, o_sh);
                double acc = 0.0;
                for (int mu = 0; mu < n_sh; ++mu)
                    acc += mp[mu] * o_sh[mu];
                ob[iq] += sc * acc;
            }
        }
    }
}

void pareto_sh_p2l_f64(int n_tgt_groups, const int32_t *restrict tgt_box_ids,
                       const int32_t *restrict group_starts,
                       const int32_t *restrict pair_src_leaf, int n_q,
                       const double *restrict unit_pts, /* (n_q, 3) */
                       const double *restrict unit_w,   /* (n_q,) */
                       const double *restrict leaf_ctr, /* (n_leaves, 3) */
                       const double *restrict leaf_h,   /* (n_leaves,) */
                       const double *restrict box_ctr,  /* (n_boxes, 3) */
                       const double *restrict box_h,    /* (n_boxes,) */
                       int p, double kappa, const double *restrict a_nm,
                       const double *restrict b_nm, const double *restrict sec_c,
                       const double *restrict sub_c,
                       const double *restrict f_leaves, /* (n_leaves, n_q) */
                       double *restrict locals          /* (n_boxes, n_sh) */
) {
    const int n_sh = (p + 1) * (p + 1);
    const double inv_4pi = 0.079577471545947667884441881686257181;
#pragma omp parallel for schedule(dynamic, 2) if (n_tgt_groups >= 8)
    for (int g = 0; g < n_tgt_groups; ++g) {
        double o_sh[(MAX_SH_P + 1) * (MAX_SH_P + 1)];
        const int32_t tb = tgt_box_ids[g];
        const double tcx = box_ctr[3 * tb + 0];
        const double tcy = box_ctr[3 * tb + 1];
        const double tcz = box_ctr[3 * tb + 2];
        const double th = box_h[tb];
        const double inv_th = 1.0 / th;
        const double kb = kappa * th;
        double *loc = locals + (size_t)tb * (size_t)n_sh;
        const int32_t p0 = group_starts[g];
        const int32_t p1 = group_starts[g + 1];
        for (int32_t ip = p0; ip < p1; ++ip) {
            const int32_t sl = pair_src_leaf[ip];
            const double scx = leaf_ctr[3 * sl + 0];
            const double scy = leaf_ctr[3 * sl + 1];
            const double scz = leaf_ctr[3 * sl + 2];
            const double sh = leaf_h[sl];
            const double vol_sc = sh * sh * sh * inv_4pi * inv_th;
            const double *fb = f_leaves + (size_t)sl * (size_t)n_q;
            for (int iq = 0; iq < n_q; ++iq) {
                const double qj = vol_sc * unit_w[iq] * fb[iq];
                const double dx = (scx + sh * unit_pts[3 * iq + 0] - tcx) * inv_th;
                const double dy = (scy + sh * unit_pts[3 * iq + 1] - tcy) * inv_th;
                const double dz = (scz + sh * unit_pts[3 * iq + 2] - tcz) * inv_th;
                eval_irregular_sh_point_f64(p, dx, dy, dz, kb, a_nm, b_nm, sec_c,
                                            sub_c, o_sh);
                for (int mu = 0; mu < n_sh; ++mu)
                    loc[mu] += qj * o_sh[mu];
            }
        }
    }
}

void pareto_smooth_p2p_f64(
    int n_tgt_groups, const int32_t *restrict tgt_leaf_ids,
    const int32_t *restrict group_starts, const int32_t *restrict pair_src_leaf,
    int n_q, const double *restrict unit_pts, const double *restrict unit_w,
    const double *restrict leaf_ctr, const double *restrict leaf_h, double kappa,
    const double *restrict f_leaves, double *restrict out_leaves) {
    const double inv_4pi = 0.079577471545947667884441881686257181;
#pragma omp parallel for schedule(dynamic, 2) if (n_tgt_groups >= 8)
    for (int g = 0; g < n_tgt_groups; ++g) {
        const int32_t tl = tgt_leaf_ids[g];
        const double tcx = leaf_ctr[3 * tl + 0];
        const double tcy = leaf_ctr[3 * tl + 1];
        const double tcz = leaf_ctr[3 * tl + 2];
        const double th = leaf_h[tl];
        double *ob = out_leaves + (size_t)tl * (size_t)n_q;
        const int32_t p0 = group_starts[g];
        const int32_t p1 = group_starts[g + 1];
        for (int32_t ip = p0; ip < p1; ++ip) {
            const int32_t sl = pair_src_leaf[ip];
            const double scx = leaf_ctr[3 * sl + 0];
            const double scy = leaf_ctr[3 * sl + 1];
            const double scz = leaf_ctr[3 * sl + 2];
            const double sh = leaf_h[sl];
            const double vol_sc = sh * sh * sh * inv_4pi;
            const double *fb = f_leaves + (size_t)sl * (size_t)n_q;
            for (int it = 0; it < n_q; ++it) {
                const double tx = tcx + th * unit_pts[3 * it + 0];
                const double ty = tcy + th * unit_pts[3 * it + 1];
                const double tz = tcz + th * unit_pts[3 * it + 2];
                double acc = 0.0;
                if (kappa == 0.0) {
                    for (int is = 0; is < n_q; ++is) {
                        const double dx = tx - (scx + sh * unit_pts[3 * is + 0]);
                        const double dy = ty - (scy + sh * unit_pts[3 * is + 1]);
                        const double dz = tz - (scz + sh * unit_pts[3 * is + 2]);
                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                        acc += (unit_w[is] * fb[is]) / r;
                    }
                } else {
                    for (int is = 0; is < n_q; ++is) {
                        const double dx = tx - (scx + sh * unit_pts[3 * is + 0]);
                        const double dy = ty - (scy + sh * unit_pts[3 * is + 1]);
                        const double dz = tz - (scz + sh * unit_pts[3 * is + 2]);
                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                        acc += (unit_w[is] * fb[is]) * exp(-kappa * r) / r;
                    }
                }
                ob[it] += vol_sc * acc;
            }
        }
    }
}

/* =========================================================================
 * 6. Compiled C99+OpenMP+AVX2+FMA 3D Box-DMK Kernels
 *    - Batched separable tensor3d contractions (den2pc, c2p, p2c, pc2pot)
 *    - Real parity-folded half-spectrum 3D proxy<->PW transforms (8x fewer FLOPs!)
 *    - 3-stage separable 1D colleague PW shift + diagonal kernel FT multiply
 * ========================================================================= */

/* Contract single 3D tensor A[nx, ny, nz] -> B[mx, my, mz] via (Mx, My, Mz):
 * B = (Mx x My x Mz) A, with optional add (if_add) and scalar scale. */
static void tensor3d_one_f64(int n_in, int n_out, const double *restrict Mx,
                             const double *restrict My, const double *restrict Mz,
                             double scale, int if_add, const double *restrict fin,
                             double *restrict fout, double *restrict tmp1,
                             double *restrict tmp2) {
    const int n_in_sq = n_in * n_in;
    const int n_out_in = n_out * n_in;
    const int n_out_sq = n_out * n_out;
    /* Axis X: fin[sx, sy*n_in+sz] -> tmp1[tx, sy*n_in+sz] (n_out, n_in^2) */
    gemm_rm_f64(n_out, n_in_sq, n_in, 1.0, Mx, n_in, fin, n_in_sq, 0.0, tmp1,
                n_in_sq);
    /* Transpose tmp1[tx, sy, sz] -> tmp2[sy, sz, tx] (n_in, n_in*n_out) */
    for (int tx = 0; tx < n_out; ++tx) {
        const double *s = tmp1 + (size_t)tx * (size_t)n_in_sq;
        for (int p = 0; p < n_in_sq; ++p) {
            tmp2[(size_t)p * (size_t)n_out + (size_t)tx] = s[p];
        }
    }
    /* Axis Y: tmp2[sy, sz*n_out+tx] -> tmp1[ty, sz*n_out+tx] (n_out, n_in*n_out) */
    gemm_rm_f64(n_out, n_out_in, n_in, 1.0, My, n_in, tmp2, n_out_in, 0.0, tmp1,
                n_out_in);
    /* Transpose tmp1[ty, sz, tx] -> tmp2[sz, tx, ty] (n_in, n_out^2) */
    for (int ty = 0; ty < n_out; ++ty) {
        const double *s = tmp1 + (size_t)ty * (size_t)n_out_in;
        for (int sz = 0; sz < n_in; ++sz) {
            const double *ss = s + (size_t)sz * (size_t)n_out;
            double *d = tmp2 + (size_t)sz * (size_t)n_out_sq + (size_t)ty;
            for (int tx = 0; tx < n_out; ++tx) {
                d[(size_t)tx * (size_t)n_out] = ss[tx];
            }
        }
    }
    /* Axis Z: tmp2[sz, tx*n_out+ty] -> tmp1[tz, tx*n_out+ty] (n_out, n_out^2) */
    gemm_rm_f64(n_out, n_out_sq, n_in, scale, Mz, n_in, tmp2, n_out_sq, 0.0, tmp1,
                n_out_sq);
    /* Transpose tmp1[tz, tx, ty] -> fout[tx, ty, tz] */
    if (if_add) {
        for (int tz = 0; tz < n_out; ++tz) {
            const double *s = tmp1 + (size_t)tz * (size_t)n_out_sq;
            for (int p = 0; p < n_out_sq; ++p) {
                fout[(size_t)p * (size_t)n_out + (size_t)tz] += s[p];
            }
        }
    } else {
        for (int tz = 0; tz < n_out; ++tz) {
            const double *s = tmp1 + (size_t)tz * (size_t)n_out_sq;
            for (int p = 0; p < n_out_sq; ++p) {
                fout[(size_t)p * (size_t)n_out + (size_t)tz] = s[p];
            }
        }
    }
}

/* Streaming upward pass for one parent level:
 * Each parent receives fused leaf2p from leaf children (5x fewer FLOPs!) or c2p
 * from internal children. */
int pareto_dmk_upward_level_f64(
    int n_parents,
    const int32_t *restrict parent_int_id, /* internal slot of parent */
    const int32_t *restrict child_is_leaf, /* (n_parents, 8): 1=leaf, 0=internal,
                                              -1=absent */
    const int32_t
        *restrict child_slot, /* (n_parents, 8): leaf_id or internal_id */
    int q, int P, double leaf_vol,
    const double *restrict leaf2p_0, /* (P, q) = c2p_0 @ den2pc */
    const double *restrict leaf2p_1, /* (P, q) = c2p_1 @ den2pc */
    const double *restrict c2p_0,    /* (P, P) left child */
    const double *restrict c2p_1,    /* (P, P) right child */
    const double *restrict f_leaves, /* (n_leaves, q^3) */
    double *restrict int_pc          /* (n_internal, P^3) */
) {
    const size_t n_q = (size_t)q * (size_t)q * (size_t)q;
    const size_t n_p = (size_t)P * (size_t)P * (size_t)P;
    const size_t scratch_n = (n_p > n_q) ? n_p : n_q;
    int alloc_err = 0;

#pragma omp parallel if (n_parents >= 2)
    {
        double *t1 = (double *)malloc(scratch_n * sizeof(double));
        double *t2 = (double *)malloc(scratch_n * sizeof(double));
        if (!t1 || !t2) {
#pragma omp atomic write
            alloc_err = 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (int ip = 0; ip < n_parents; ++ip) {
            if (!t1 || !t2)
                continue;
            double *p_out = int_pc + (size_t)parent_int_id[ip] * n_p;
            for (int oct = 0; oct < 8; ++oct) {
                const int32_t kind = child_is_leaf[8 * ip + oct];
                if (kind < 0)
                    continue;
                const int32_t slot = child_slot[8 * ip + oct];
                if (kind == 1) {
                    const double *mx = (oct & 4) ? leaf2p_1 : leaf2p_0;
                    const double *my = (oct & 2) ? leaf2p_1 : leaf2p_0;
                    const double *mz = (oct & 1) ? leaf2p_1 : leaf2p_0;
                    tensor3d_one_f64(q, P, mx, my, mz, leaf_vol, 1,
                                     f_leaves + (size_t)slot * n_q, p_out, t1, t2);
                } else {
                    const double *mx = (oct & 4) ? c2p_1 : c2p_0;
                    const double *my = (oct & 2) ? c2p_1 : c2p_0;
                    const double *mz = (oct & 1) ? c2p_1 : c2p_0;
                    tensor3d_one_f64(P, P, mx, my, mz, 1.0, 1,
                                     int_pc + (size_t)slot * n_p, p_out, t1, t2);
                }
            }
        }
        free(t1);
        free(t2);
    }
    return alloc_err ? -2 : 0;
}

/* Streaming downward pass for one parent level:
 * Each parent propagates fused p2leaf directly to leaf children (5x fewer FLOPs!)
 * or p2c to internal children. */
int pareto_dmk_downward_level_f64(
    int n_parents, const int32_t *restrict parent_int_id,
    const int32_t *restrict child_is_leaf, const int32_t *restrict child_slot,
    int q, int P, const double *restrict p2leaf_0, /* (q, P) = pc2pot @ p2c_0 */
    const double *restrict p2leaf_1,               /* (q, P) = pc2pot @ p2c_1 */
    const double *restrict p2c_0,                  /* (P, P) left child */
    const double *restrict p2c_1,                  /* (P, P) right child */
    double *restrict int_pp,                       /* (n_internal, P^3) */
    double *restrict out_leaves                    /* (n_leaves, q^3) */
) {
    const size_t n_q = (size_t)q * (size_t)q * (size_t)q;
    const size_t n_p = (size_t)P * (size_t)P * (size_t)P;
    const size_t scratch_n = (n_p > n_q) ? n_p : n_q;
    int alloc_err = 0;

#pragma omp parallel if (n_parents >= 2)
    {
        double *t1 = (double *)malloc(scratch_n * sizeof(double));
        double *t2 = (double *)malloc(scratch_n * sizeof(double));
        if (!t1 || !t2) {
#pragma omp atomic write
            alloc_err = 1;
        }
#pragma omp for schedule(dynamic, 1)
        for (int ip = 0; ip < n_parents; ++ip) {
            if (!t1 || !t2)
                continue;
            const double *p_in = int_pp + (size_t)parent_int_id[ip] * n_p;
            for (int oct = 0; oct < 8; ++oct) {
                const int32_t kind = child_is_leaf[8 * ip + oct];
                if (kind < 0)
                    continue;
                const int32_t slot = child_slot[8 * ip + oct];
                if (kind == 1) {
                    const double *mx = (oct & 4) ? p2leaf_1 : p2leaf_0;
                    const double *my = (oct & 2) ? p2leaf_1 : p2leaf_0;
                    const double *mz = (oct & 1) ? p2leaf_1 : p2leaf_0;
                    tensor3d_one_f64(P, q, mx, my, mz, 1.0, 1, p_in,
                                     out_leaves + (size_t)slot * n_q, t1, t2);
                } else {
                    const double *mx = (oct & 4) ? p2c_1 : p2c_0;
                    const double *my = (oct & 2) ? p2c_1 : p2c_0;
                    const double *mz = (oct & 1) ? p2c_1 : p2c_0;
                    tensor3d_one_f64(P, P, mx, my, mz, 1.0, 1, p_in,
                                     int_pp + (size_t)slot * n_p, t1, t2);
                }
            }
        }
        free(t1);
        free(t2);
    }
    return alloc_err ? -2 : 0;
}

/* Real parity-folded half-spectrum 3D proxy -> PW transform for one box
 * over a kz slab [kz0, kz0 + nh_z) of the full nh = (npw + 1) / 2 spectrum.
 * Works identically for BOTH internal boxes (N_in = P) and fused leaf boxes
 * (N_in = q, using pre-composed C_leaf_fwd = C_fwd @ den2pc_ev, etc.!). */
static void proxy2pw_sym_slab_f64(
    int P, int npw, int nh_full, int kz0, int nh_z,
    const double *restrict C_fwd, /* (nh_full, P/2) */
    const double *restrict S_fwd, /* (nh_full, P/2) */
    double val_scale, const double *restrict pc,
    double *restrict pw_re, /* (npw, npw, nh_z) */
    double *restrict pw_im, /* (npw, npw, nh_z) */
    double *restrict bufA,  /* >= P*P*nh_z */
    double *restrict bufB,  /* >= P*P*nh_z */
    double *restrict bufC,  /* >= P*npw*nh_z */
    double *restrict bufD,  /* >= P*npw*nh_z */
    double *restrict w_e,   /* >= (P/2) * max(P*P, P*nh_z, npw*nh_z) */
    double *restrict w_o,
    double *restrict g_c, /* >= nh_full * max(P*P, P*nh_z, npw*nh_z) */
    double *restrict g_s) {
    const int Ph = P >> 1;
    const int M = nh_full - 1;
    const int P2 = P * P;
    const int Pnh = P * nh_z;
    const int Nnh = npw * nh_z;
    const double *C_z = C_fwd + (size_t)kz0 * (size_t)Ph;
    const double *S_z = S_fwd + (size_t)kz0 * (size_t)Ph;

    /* 1. Axis Z: pc[x, y, z] -> Z1_re, Z1_im of shape (P, P, nh_z) */
    for (int xy = 0; xy < P2; ++xy) {
        const double *row = pc + (size_t)xy * (size_t)P;
        for (int j = 0; j < Ph; ++j) {
            double a = row[j], b = row[P - 1 - j];
            w_e[(size_t)j * (size_t)P2 + (size_t)xy] = a + b;
            w_o[(size_t)j * (size_t)P2 + (size_t)xy] = a - b;
        }
    }
    gemm_rm_f64(nh_z, P2, Ph, val_scale, C_z, Ph, w_e, P2, 0.0, g_c, P2);
    gemm_rm_f64(nh_z, P2, Ph, -val_scale, S_z, Ph, w_o, P2, 0.0, g_s, P2);
    /* Transpose g_c[kz, x*P+y] -> bufA[y, x*nh_z + kz] */
    for (int kz = 0; kz < nh_z; ++kz) {
        const double *rc = g_c + (size_t)kz * (size_t)P2;
        const double *rs = g_s + (size_t)kz * (size_t)P2;
        for (int x = 0; x < P; ++x) {
            for (int y = 0; y < P; ++y) {
                size_t dst = (size_t)y * (size_t)Pnh + (size_t)x * (size_t)nh_z +
                             (size_t)kz;
                size_t src = (size_t)x * (size_t)P + (size_t)y;
                bufA[dst] = rc[src];
                bufB[dst] = rs[src];
            }
        }
    }

    /* 2. Axis Y: bufA/bufB[y, x*nh_z+kz] -> bufC/bufD[x, ky*nh_z+kz] */
    fold_parity_batch_f64(P, Ph, Ph, Pnh, bufA, w_e, w_o);
    gemm_rm_f64(nh_full, Pnh, Ph, 1.0, C_fwd, Ph, w_e, Pnh, 0.0, g_c, Pnh);
    gemm_rm_f64(nh_full, Pnh, Ph, 1.0, S_fwd, Ph, w_o, Pnh, 0.0, g_s, Pnh);
    for (int x = 0; x < P; ++x) {
        double *cx = bufC + (size_t)x * (size_t)Nnh;
        double *dx = bufD + (size_t)x * (size_t)Nnh;
        const double *cr0 = g_c + (size_t)x * (size_t)nh_z;
        const double *sr0 = g_s + (size_t)x * (size_t)nh_z;
        double *c_m = cx + (size_t)M * (size_t)nh_z;
        double *d_m = dx + (size_t)M * (size_t)nh_z;
        for (int kz = 0; kz < nh_z; ++kz) {
            c_m[kz] = cr0[kz];
            d_m[kz] = -sr0[kz];
        }
        for (int r = 1; r <= M; ++r) {
            const double *crr =
                g_c + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            const double *srr =
                g_s + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            double *cp = cx + (size_t)(M + r) * (size_t)nh_z;
            double *cm = cx + (size_t)(M - r) * (size_t)nh_z;
            double *dp = dx + (size_t)(M + r) * (size_t)nh_z;
            double *dm = dx + (size_t)(M - r) * (size_t)nh_z;
            for (int kz = 0; kz < nh_z; ++kz) {
                cp[kz] = crr[kz];
                cm[kz] = crr[kz];
                dp[kz] = -srr[kz];
                dm[kz] = srr[kz];
            }
        }
    }
    fold_parity_batch_f64(P, Ph, Ph, Pnh, bufB, w_e, w_o);
    gemm_rm_f64(nh_full, Pnh, Ph, 1.0, C_fwd, Ph, w_e, Pnh, 0.0, g_c, Pnh);
    gemm_rm_f64(nh_full, Pnh, Ph, 1.0, S_fwd, Ph, w_o, Pnh, 0.0, g_s, Pnh);
    for (int x = 0; x < P; ++x) {
        double *cx = bufC + (size_t)x * (size_t)Nnh;
        double *dx = bufD + (size_t)x * (size_t)Nnh;
        const double *ci0 = g_c + (size_t)x * (size_t)nh_z;
        const double *si0 = g_s + (size_t)x * (size_t)nh_z;
        double *c_m = cx + (size_t)M * (size_t)nh_z;
        double *d_m = dx + (size_t)M * (size_t)nh_z;
        for (int kz = 0; kz < nh_z; ++kz) {
            c_m[kz] += si0[kz];
            d_m[kz] += ci0[kz];
        }
        for (int r = 1; r <= M; ++r) {
            const double *cir =
                g_c + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            const double *sir =
                g_s + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            double *cp = cx + (size_t)(M + r) * (size_t)nh_z;
            double *cm = cx + (size_t)(M - r) * (size_t)nh_z;
            double *dp = dx + (size_t)(M + r) * (size_t)nh_z;
            double *dm = dx + (size_t)(M - r) * (size_t)nh_z;
            for (int kz = 0; kz < nh_z; ++kz) {
                cp[kz] += sir[kz];
                cm[kz] -= sir[kz];
                dp[kz] += cir[kz];
                dm[kz] += cir[kz];
            }
        }
    }

    /* 3. Axis X: bufC/bufD[x, ky*nh_z+kz] -> pw_re/pw_im[kx, ky*nh_z+kz] */
    fold_parity_batch_f64(P, Ph, Ph, Nnh, bufC, w_e, w_o);
    gemm_rm_f64(nh_full, Nnh, Ph, 1.0, C_fwd, Ph, w_e, Nnh, 0.0, g_c, Nnh);
    gemm_rm_f64(nh_full, Nnh, Ph, 1.0, S_fwd, Ph, w_o, Nnh, 0.0, g_s, Nnh);
    {
        double *pr0 = pw_re + (size_t)M * (size_t)Nnh;
        double *pi0 = pw_im + (size_t)M * (size_t)Nnh;
        for (int p = 0; p < Nnh; ++p) {
            pr0[p] = g_c[p];
            pi0[p] = -g_s[p];
        }
        for (int r = 1; r <= M; ++r) {
            const double *crr = g_c + (size_t)r * (size_t)Nnh;
            const double *srr = g_s + (size_t)r * (size_t)Nnh;
            double *prp = pw_re + (size_t)(M + r) * (size_t)Nnh;
            double *prm = pw_re + (size_t)(M - r) * (size_t)Nnh;
            double *pip = pw_im + (size_t)(M + r) * (size_t)Nnh;
            double *pim = pw_im + (size_t)(M - r) * (size_t)Nnh;
            for (int p = 0; p < Nnh; ++p) {
                prp[p] = crr[p];
                prm[p] = crr[p];
                pip[p] = -srr[p];
                pim[p] = srr[p];
            }
        }
    }
    fold_parity_batch_f64(P, Ph, Ph, Nnh, bufD, w_e, w_o);
    gemm_rm_f64(nh_full, Nnh, Ph, 1.0, C_fwd, Ph, w_e, Nnh, 0.0, g_c, Nnh);
    gemm_rm_f64(nh_full, Nnh, Ph, 1.0, S_fwd, Ph, w_o, Nnh, 0.0, g_s, Nnh);
    {
        double *pr0 = pw_re + (size_t)M * (size_t)Nnh;
        double *pi0 = pw_im + (size_t)M * (size_t)Nnh;
        for (int p = 0; p < Nnh; ++p) {
            pr0[p] += g_s[p];
            pi0[p] += g_c[p];
        }
        for (int r = 1; r <= M; ++r) {
            const double *cir = g_c + (size_t)r * (size_t)Nnh;
            const double *sir = g_s + (size_t)r * (size_t)Nnh;
            double *prp = pw_re + (size_t)(M + r) * (size_t)Nnh;
            double *prm = pw_re + (size_t)(M - r) * (size_t)Nnh;
            double *pip = pw_im + (size_t)(M + r) * (size_t)Nnh;
            double *pim = pw_im + (size_t)(M - r) * (size_t)Nnh;
            for (int p = 0; p < Nnh; ++p) {
                prp[p] += sir[p];
                prm[p] -= sir[p];
                pip[p] += cir[p];
                pim[p] += cir[p];
            }
        }
    }
}

/* Real parity-folded half-spectrum 3D PW -> proxy inverse transform for one box
 * over a kz slab [kz0, kz0 + nh_z). Accumulates into pp when if_add != 0. */
static void pw2proxy_sym_slab_f64(
    int P, int npw, int nh_full, int kz0, int nh_z,
    const double *restrict C_inv,                           /* (P/2, nh_full) */
    const double *restrict S_inv,                           /* (P/2, nh_full) */
    const double *restrict pw_re,                           /* (npw, npw, nh_z) */
    const double *restrict pw_im,                           /* (npw, npw, nh_z) */
    int if_add, double *restrict pp, double *restrict bufA, /* >= P*P*nh_z */
    double *restrict bufB,                                  /* >= P*P*nh_z */
    double *restrict bufC,                                  /* >= P*npw*nh_z */
    double *restrict bufD,                                  /* >= P*npw*nh_z */
    double *restrict f_e, /* >= nh_full * max(Nnh, Pnh, P2) */
    double *restrict f_o, double *restrict y_e, /* >= Ph * max(Nnh, Pnh, P2) */
    double *restrict y_o) {
    const int Ph = P >> 1;
    const int M = nh_full - 1;
    const int P2 = P * P;
    const int Pnh = P * nh_z;
    const int Nnh = npw * nh_z;

    /* 1. Axis X inverse: pw_re/im[kx, ky*nh_z+kz] -> bufC/bufD[x, ky*nh_z+kz] */
    memcpy(f_e, pw_re + (size_t)M * (size_t)Nnh, (size_t)Nnh * sizeof(double));
    memset(f_o, 0, (size_t)Nnh * sizeof(double));
    for (int r = 1; r <= M; ++r) {
        const double *rp = pw_re + (size_t)(M + r) * (size_t)Nnh;
        const double *rm = pw_re + (size_t)(M - r) * (size_t)Nnh;
        double *er = f_e + (size_t)r * (size_t)Nnh;
        double *or_ = f_o + (size_t)r * (size_t)Nnh;
        for (int p = 0; p < Nnh; ++p) {
            er[p] = rp[p] + rm[p];
            or_[p] = rp[p] - rm[p];
        }
    }
    gemm_rm_f64(Ph, Nnh, nh_full, 1.0, C_inv, nh_full, f_e, Nnh, 0.0, y_e, Nnh);
    gemm_rm_f64(Ph, Nnh, nh_full, 1.0, S_inv, nh_full, f_o, Nnh, 0.0, y_o, Nnh);
    for (int j = 0; j < Ph; ++j) {
        memcpy(bufC + (size_t)j * (size_t)Nnh, y_e + (size_t)j * (size_t)Nnh,
               (size_t)Nnh * sizeof(double));
        memcpy(bufD + (size_t)j * (size_t)Nnh, y_o + (size_t)j * (size_t)Nnh,
               (size_t)Nnh * sizeof(double));
    }
    memcpy(f_e, pw_im + (size_t)M * (size_t)Nnh, (size_t)Nnh * sizeof(double));
    memset(f_o, 0, (size_t)Nnh * sizeof(double));
    for (int r = 1; r <= M; ++r) {
        const double *ip = pw_im + (size_t)(M + r) * (size_t)Nnh;
        const double *im = pw_im + (size_t)(M - r) * (size_t)Nnh;
        double *ei = f_e + (size_t)r * (size_t)Nnh;
        double *oi = f_o + (size_t)r * (size_t)Nnh;
        for (int p = 0; p < Nnh; ++p) {
            ei[p] = ip[p] + im[p];
            oi[p] = ip[p] - im[p];
        }
    }
    gemm_rm_f64(Ph, Nnh, nh_full, 1.0, C_inv, nh_full, f_e, Nnh, 0.0, y_e, Nnh);
    gemm_rm_f64(Ph, Nnh, nh_full, -1.0, S_inv, nh_full, f_o, Nnh, 0.0, y_o, Nnh);
    for (int j = 0; j < Ph; ++j) {
        double *ra = bufC + (size_t)j * (size_t)Nnh;
        double *rb = bufC + (size_t)(P - 1 - j) * (size_t)Nnh;
        double *ia = bufD + (size_t)j * (size_t)Nnh;
        double *ib = bufD + (size_t)(P - 1 - j) * (size_t)Nnh;
        const double *re_o = y_o + (size_t)j * (size_t)Nnh;
        const double *im_e = y_e + (size_t)j * (size_t)Nnh;
        for (int p = 0; p < Nnh; ++p) {
            double re_e = ra[p], ro = re_o[p], ie = im_e[p], io = ia[p];
            ra[p] = re_e + ro;
            rb[p] = re_e - ro;
            ia[p] = ie + io;
            ib[p] = ie - io;
        }
    }

    /* 2. Axis Y inverse: bufC/bufD[x, ky, kz] -> bufA/bufB[y, x, kz] */
    for (int x = 0; x < P; ++x) {
        const double *rx = bufC + (size_t)x * (size_t)Nnh;
        memcpy(f_e + (size_t)x * (size_t)nh_z, rx + (size_t)M * (size_t)nh_z,
               (size_t)nh_z * sizeof(double));
        memset(f_o + (size_t)x * (size_t)nh_z, 0, (size_t)nh_z * sizeof(double));
        for (int r = 1; r <= M; ++r) {
            const double *rp = rx + (size_t)(M + r) * (size_t)nh_z;
            const double *rm = rx + (size_t)(M - r) * (size_t)nh_z;
            double *er = f_e + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            double *or_ = f_o + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            for (int kz = 0; kz < nh_z; ++kz) {
                er[kz] = rp[kz] + rm[kz];
                or_[kz] = rp[kz] - rm[kz];
            }
        }
    }
    gemm_rm_f64(Ph, Pnh, nh_full, 1.0, C_inv, nh_full, f_e, Pnh, 0.0, y_e, Pnh);
    gemm_rm_f64(Ph, Pnh, nh_full, 1.0, S_inv, nh_full, f_o, Pnh, 0.0, y_o, Pnh);
    for (int j = 0; j < Ph; ++j) {
        memcpy(bufA + (size_t)j * (size_t)Pnh, y_e + (size_t)j * (size_t)Pnh,
               (size_t)Pnh * sizeof(double));
        memcpy(bufB + (size_t)j * (size_t)Pnh, y_o + (size_t)j * (size_t)Pnh,
               (size_t)Pnh * sizeof(double));
    }
    for (int x = 0; x < P; ++x) {
        const double *ix = bufD + (size_t)x * (size_t)Nnh;
        memcpy(f_e + (size_t)x * (size_t)nh_z, ix + (size_t)M * (size_t)nh_z,
               (size_t)nh_z * sizeof(double));
        memset(f_o + (size_t)x * (size_t)nh_z, 0, (size_t)nh_z * sizeof(double));
        for (int r = 1; r <= M; ++r) {
            const double *ip = ix + (size_t)(M + r) * (size_t)nh_z;
            const double *im = ix + (size_t)(M - r) * (size_t)nh_z;
            double *ei = f_e + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            double *oi = f_o + (size_t)r * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            for (int kz = 0; kz < nh_z; ++kz) {
                ei[kz] = ip[kz] + im[kz];
                oi[kz] = ip[kz] - im[kz];
            }
        }
    }
    gemm_rm_f64(Ph, Pnh, nh_full, 1.0, C_inv, nh_full, f_e, Pnh, 0.0, y_e, Pnh);
    gemm_rm_f64(Ph, Pnh, nh_full, -1.0, S_inv, nh_full, f_o, Pnh, 0.0, y_o, Pnh);
    for (int j = 0; j < Ph; ++j) {
        double *ra = bufA + (size_t)j * (size_t)Pnh;
        double *rb = bufA + (size_t)(P - 1 - j) * (size_t)Pnh;
        double *ia = bufB + (size_t)j * (size_t)Pnh;
        double *ib = bufB + (size_t)(P - 1 - j) * (size_t)Pnh;
        const double *re_o = y_o + (size_t)j * (size_t)Pnh;
        const double *im_e = y_e + (size_t)j * (size_t)Pnh;
        for (int p = 0; p < Pnh; ++p) {
            double re_e = ra[p], ro = re_o[p], ie = im_e[p], io = ia[p];
            ra[p] = re_e + ro;
            rb[p] = re_e - ro;
            ia[p] = ie + io;
            ib[p] = ie - io;
        }
    }

    /* 3. Axis Z inverse (real part only) over slab [kz0, kz0 + nh_z) */
    for (int y = 0; y < P; ++y) {
        for (int x = 0; x < P; ++x) {
            const double *ra =
                bufA + (size_t)y * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            const double *ia =
                bufB + (size_t)y * (size_t)Pnh + (size_t)x * (size_t)nh_z;
            const int xy = x * P + y;
            for (int kz = 0; kz < nh_z; ++kz) {
                f_e[(size_t)kz * (size_t)P2 + (size_t)xy] = ra[kz];
                f_o[(size_t)kz * (size_t)P2 + (size_t)xy] = ia[kz];
            }
        }
    }
    gemm_rm_f64(Ph, P2, nh_z, 1.0, C_inv + kz0, nh_full, f_e, P2, 0.0, y_e, P2);
    gemm_rm_f64(Ph, P2, nh_z, -1.0, S_inv + kz0, nh_full, f_o, P2, 0.0, y_o, P2);
    if (if_add) {
        for (int xy = 0; xy < P2; ++xy) {
            double *row = pp + (size_t)xy * (size_t)P;
            for (int j = 0; j < Ph; ++j) {
                double ve = y_e[(size_t)j * (size_t)P2 + (size_t)xy];
                double vo = y_o[(size_t)j * (size_t)P2 + (size_t)xy];
                row[j] += ve + vo;
                row[P - 1 - j] += ve - vo;
            }
        }
    } else {
        for (int xy = 0; xy < P2; ++xy) {
            double *row = pp + (size_t)xy * (size_t)P;
            for (int j = 0; j < Ph; ++j) {
                double ve = y_e[(size_t)j * (size_t)P2 + (size_t)xy];
                double vo = y_o[(size_t)j * (size_t)P2 + (size_t)xy];
                row[j] = ve + vo;
                row[P - 1 - j] = ve - vo;
            }
        }
    }
}

/* Complete level-ell DMK PW pass with:
 * 1. Fused leaf<->PW direct q-point parity transforms (15x faster for leaves!)
 * 2. Automatic kz-slabbing bounding PW working memory to <= 48 MiB with 0% FLOP
 * overhead!
 * 3. In-place internal slot offset support (halves internal proxy memory!). */
int pareto_dmk_pw_level_pass_f64(
    int n_s0, int n_s1, int n_s2,
    const int32_t *restrict box_is_leaf, /* (n_s0,) */
    const int32_t *restrict box_slot,    /* (n_s0,) leaf_id or internal_id */
    int int_slot_offset, const int32_t *restrict x_nbr, /* (n_s1, 3) into S0 */
    const int32_t *restrict y_nbr,                      /* (n_s2, 3) into S1 */
    const int32_t *restrict z_nbr,                      /* (n_s0, 3) into S2 */
    int q, int P, int npw, double leaf_vol,
    const double *restrict den2pc,     /* (P, q) */
    const double *restrict pc2pot,     /* (q, P) */
    const double *restrict C_fwd,      /* (nh, P/2) */
    const double *restrict S_fwd,      /* (nh, P/2) */
    const double *restrict C_inv,      /* (P/2, nh) */
    const double *restrict S_inv,      /* (P/2, nh) */
    const double *restrict C_lfwd,     /* (nh, q/2) when q even, else NULL */
    const double *restrict S_lfwd,     /* (nh, q/2) when q even, else NULL */
    const double *restrict C_linv,     /* (q/2, nh) when q even, else NULL */
    const double *restrict S_linv,     /* (q/2, nh) when q even, else NULL */
    const double *restrict sh_full_re, /* (npw,) cos(k * b) */
    const double *restrict sh_full_im, /* (npw,) sin(k * b) */
    const double *restrict sh_half_re, /* (nh,)  cos(k * b) */
    const double *restrict sh_half_im, /* (nh,)  sin(k * b) */
    const double
        *restrict kernel_ft, /* (npw * npw * nh,) real, half-spec weights folded */
    const double *restrict f_leaves,
    const double *restrict int_pc_lev, /* internal proxy charges for this level */
    double *restrict int_pp,           /* global internal proxy potentials */
    double *restrict out_leaves) {
    if (n_s0 <= 0)
        return 0;
    const int nh = (npw + 1) >> 1;
    const size_t n_q = (size_t)q * (size_t)q * (size_t)q;
    const size_t n_p = (size_t)P * (size_t)P * (size_t)P;
    const int use_fused_leaf = ((q & 1) == 0 && C_lfwd != NULL && S_lfwd != NULL &&
                                C_linv != NULL && S_linv != NULL);
    const int is_single_root =
        (n_s0 == 1 && n_s1 == 1 && n_s2 == 1 && x_nbr[0] < 0 && x_nbr[2] < 0 &&
         y_nbr[0] < 0 && y_nbr[2] < 0 && z_nbr[0] < 0 && z_nbr[2] < 0);

    /* Fast path for single root box (level -1 / level 0) */
    if (is_single_root) {
        const size_t n_pw3 = (size_t)npw * (size_t)npw * (size_t)nh;
        const size_t Nnh = (size_t)npw * (size_t)nh;
        const size_t max_rows =
            ((size_t)nh > (size_t)(P >> 1)) ? (size_t)nh : (size_t)(P >> 1);
        const size_t max_mn =
            ((size_t)P * (size_t)P > Nnh) ? ((size_t)P * (size_t)P) : Nnh;
        const size_t max_mn2 =
            (max_mn > (size_t)P * (size_t)nh) ? max_mn : ((size_t)P * (size_t)nh);
        double *pw_re = (double *)malloc(n_pw3 * sizeof(double));
        double *pw_im = (double *)malloc(n_pw3 * sizeof(double));
        double *bufA =
            (double *)malloc((size_t)P * (size_t)P * (size_t)nh * sizeof(double));
        double *bufB =
            (double *)malloc((size_t)P * (size_t)P * (size_t)nh * sizeof(double));
        double *bufC = (double *)malloc((size_t)P * Nnh * sizeof(double));
        double *bufD = (double *)malloc((size_t)P * Nnh * sizeof(double));
        double *w1 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *w2 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *g1 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *g2 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *t1 = (double *)malloc(((n_p > n_q) ? n_p : n_q) * sizeof(double));
        double *t2 = (double *)malloc(((n_p > n_q) ? n_p : n_q) * sizeof(double));
        double *lbuf = (double *)malloc(n_p * sizeof(double));
        if (!pw_re || !pw_im || !bufA || !bufB || !bufC || !bufD || !w1 || !w2 ||
            !g1 || !g2 || !t1 || !t2 || !lbuf) {
            free(pw_re);
            free(pw_im);
            free(bufA);
            free(bufB);
            free(bufC);
            free(bufD);
            free(w1);
            free(w2);
            free(g1);
            free(g2);
            free(t1);
            free(t2);
            free(lbuf);
            return -2;
        }
        const int is_leaf = box_is_leaf[0];
        const int slot = box_slot[0];
        if (is_leaf && use_fused_leaf) {
            proxy2pw_sym_slab_f64(q, npw, nh, 0, nh, C_lfwd, S_lfwd, leaf_vol,
                                  f_leaves + (size_t)slot * n_q, pw_re, pw_im,
                                  bufA, bufB, bufC, bufD, w1, w2, g1, g2);
        } else if (is_leaf) {
            tensor3d_one_f64(q, P, den2pc, den2pc, den2pc, leaf_vol, 0,
                             f_leaves + (size_t)slot * n_q, lbuf, t1, t2);
            proxy2pw_sym_slab_f64(P, npw, nh, 0, nh, C_fwd, S_fwd, 1.0, lbuf,
                                  pw_re, pw_im, bufA, bufB, bufC, bufD, w1, w2, g1,
                                  g2);
        } else {
            proxy2pw_sym_slab_f64(
                P, npw, nh, 0, nh, C_fwd, S_fwd, 1.0,
                int_pc_lev + (size_t)(slot - int_slot_offset) * n_p, pw_re, pw_im,
                bufA, bufB, bufC, bufD, w1, w2, g1, g2);
        }
#pragma omp parallel for schedule(static) if (n_pw3 >= 4096)
        for (size_t k = 0; k < n_pw3; ++k) {
            double fk = kernel_ft[k];
            pw_re[k] *= fk;
            pw_im[k] *= fk;
        }
        if (is_leaf && use_fused_leaf) {
            pw2proxy_sym_slab_f64(q, npw, nh, 0, nh, C_linv, S_linv, pw_re, pw_im,
                                  1, out_leaves + (size_t)slot * n_q, bufA, bufB,
                                  bufC, bufD, w1, w2, g1, g2);
        } else if (is_leaf) {
            pw2proxy_sym_slab_f64(P, npw, nh, 0, nh, C_inv, S_inv, pw_re, pw_im, 0,
                                  lbuf, bufA, bufB, bufC, bufD, w1, w2, g1, g2);
            tensor3d_one_f64(P, q, pc2pot, pc2pot, pc2pot, 1.0, 1, lbuf,
                             out_leaves + (size_t)slot * n_q, t1, t2);
        } else {
            pw2proxy_sym_slab_f64(P, npw, nh, 0, nh, C_inv, S_inv, pw_re, pw_im, 1,
                                  int_pp + (size_t)slot * n_p, bufA, bufB, bufC,
                                  bufD, w1, w2, g1, g2);
        }
        free(pw_re);
        free(pw_im);
        free(bufA);
        free(bufB);
        free(bufC);
        free(bufD);
        free(w1);
        free(w2);
        free(g1);
        free(g2);
        free(t1);
        free(t2);
        free(lbuf);
        return 0;
    }

    /* Multi-box level: choose kz-slab width nh_slab so 4 ping-pong buffers stay <=
     * 48 MiB */
    size_t max_b = (size_t)n_s0;
    if ((size_t)n_s1 > max_b)
        max_b = (size_t)n_s1;
    if ((size_t)n_s2 > max_b)
        max_b = (size_t)n_s2;
    const size_t bytes_per_kz = 32 * max_b * (size_t)npw * (size_t)npw;
    int nh_slab =
        (bytes_per_kz > 0) ? (int)((size_t)(48 * 1024 * 1024) / bytes_per_kz) : nh;
    if (nh_slab < 1)
        nh_slab = 1;
    if (nh_slab > nh)
        nh_slab = nh;
    const size_t n_pw3_max = (size_t)npw * (size_t)npw * (size_t)nh_slab;

    double *pwA_re = (double *)malloc(max_b * n_pw3_max * sizeof(double));
    double *pwA_im = (double *)malloc(max_b * n_pw3_max * sizeof(double));
    double *pwB_re = (double *)malloc(max_b * n_pw3_max * sizeof(double));
    double *pwB_im = (double *)malloc(max_b * n_pw3_max * sizeof(double));
    if (!pwA_re || !pwA_im || !pwB_re || !pwB_im) {
        free(pwA_re);
        free(pwA_im);
        free(pwB_re);
        free(pwB_im);
        return -2;
    }

    int alloc_err = 0;
    const size_t max_rows =
        ((size_t)nh > (size_t)(P >> 1)) ? (size_t)nh : (size_t)(P >> 1);
    const size_t Nnh_max = (size_t)npw * (size_t)nh_slab;
    const size_t max_mn =
        ((size_t)P * (size_t)P > Nnh_max) ? ((size_t)P * (size_t)P) : Nnh_max;
    const size_t max_mn2 = (max_mn > (size_t)P * (size_t)nh_slab)
                               ? max_mn
                               : ((size_t)P * (size_t)nh_slab);
    const int nxy = npw * npw;

#pragma omp parallel
    {
        double *bufA = (double *)malloc((size_t)P * (size_t)P * (size_t)nh_slab *
                                        sizeof(double));
        double *bufB = (double *)malloc((size_t)P * (size_t)P * (size_t)nh_slab *
                                        sizeof(double));
        double *bufC = (double *)malloc((size_t)P * Nnh_max * sizeof(double));
        double *bufD = (double *)malloc((size_t)P * Nnh_max * sizeof(double));
        double *w1 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *w2 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *g1 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *g2 = (double *)malloc(max_rows * max_mn2 * sizeof(double));
        double *t1 = (double *)malloc(((n_p > n_q) ? n_p : n_q) * sizeof(double));
        double *t2 = (double *)malloc(((n_p > n_q) ? n_p : n_q) * sizeof(double));
        double *lbuf = (double *)malloc(n_p * sizeof(double));
        if (!bufA || !bufB || !bufC || !bufD || !w1 || !w2 || !g1 || !g2 || !t1 ||
            !t2 || !lbuf) {
#pragma omp atomic write
            alloc_err = 1;
        }

        for (int kz0 = 0; kz0 < nh; kz0 += nh_slab) {
            const int nh_z = (kz0 + nh_slab <= nh) ? nh_slab : (nh - kz0);
            const size_t Nnh = (size_t)npw * (size_t)nh_z;
            const size_t n_pw3 = (size_t)nxy * (size_t)nh_z;
            const double *sh_zr = sh_half_re + kz0;
            const double *sh_zi = sh_half_im + kz0;

/* Stage 1: proxy/leaf -> PW slab into pwA */
#pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < n_s0; ++b) {
                if (!bufA || !lbuf)
                    continue;
                const int is_leaf = box_is_leaf[b];
                const int slot = box_slot[b];
                double *pr = pwA_re + (size_t)b * n_pw3;
                double *pi = pwA_im + (size_t)b * n_pw3;
                if (is_leaf && use_fused_leaf) {
                    proxy2pw_sym_slab_f64(q, npw, nh, kz0, nh_z, C_lfwd, S_lfwd,
                                          leaf_vol, f_leaves + (size_t)slot * n_q,
                                          pr, pi, bufA, bufB, bufC, bufD, w1, w2,
                                          g1, g2);
                } else if (is_leaf) {
                    tensor3d_one_f64(q, P, den2pc, den2pc, den2pc, leaf_vol, 0,
                                     f_leaves + (size_t)slot * n_q, lbuf, t1, t2);
                    proxy2pw_sym_slab_f64(P, npw, nh, kz0, nh_z, C_fwd, S_fwd, 1.0,
                                          lbuf, pr, pi, bufA, bufB, bufC, bufD, w1,
                                          w2, g1, g2);
                } else {
                    proxy2pw_sym_slab_f64(
                        P, npw, nh, kz0, nh_z, C_fwd, S_fwd, 1.0,
                        int_pc_lev + (size_t)(slot - int_slot_offset) * n_p, pr,
                        pi, bufA, bufB, bufC, bufD, w1, w2, g1, g2);
                }
            }

/* Stage 2a: X-shift pwA (S0) -> pwB (S1) */
#pragma omp for schedule(static)
            for (int b = 0; b < n_s1; ++b) {
                const int32_t ip = x_nbr[3 * b + 0];
                const int32_t is = x_nbr[3 * b + 1];
                const int32_t in = x_nbr[3 * b + 2];
                double *dr = pwB_re + (size_t)b * n_pw3;
                double *di = pwB_im + (size_t)b * n_pw3;
                if (is >= 0) {
                    memcpy(dr, pwA_re + (size_t)is * n_pw3,
                           n_pw3 * sizeof(double));
                    memcpy(di, pwA_im + (size_t)is * n_pw3,
                           n_pw3 * sizeof(double));
                } else {
                    memset(dr, 0, n_pw3 * sizeof(double));
                    memset(di, 0, n_pw3 * sizeof(double));
                }
                if (ip >= 0) {
                    const double *sr = pwA_re + (size_t)ip * n_pw3;
                    const double *si = pwA_im + (size_t)ip * n_pw3;
                    for (int kx = 0; kx < npw; ++kx) {
                        const double cr = sh_full_re[kx], ci = sh_full_im[kx];
                        const size_t off = (size_t)kx * Nnh;
                        for (size_t p = 0; p < Nnh; ++p) {
                            double a = sr[off + p], bb = si[off + p];
                            dr[off + p] += cr * a - ci * bb;
                            di[off + p] += cr * bb + ci * a;
                        }
                    }
                }
                if (in >= 0) {
                    const double *sr = pwA_re + (size_t)in * n_pw3;
                    const double *si = pwA_im + (size_t)in * n_pw3;
                    for (int kx = 0; kx < npw; ++kx) {
                        const double cr = sh_full_re[kx], ci = -sh_full_im[kx];
                        const size_t off = (size_t)kx * Nnh;
                        for (size_t p = 0; p < Nnh; ++p) {
                            double a = sr[off + p], bb = si[off + p];
                            dr[off + p] += cr * a - ci * bb;
                            di[off + p] += cr * bb + ci * a;
                        }
                    }
                }
            }

/* Stage 2b: Y-shift pwB (S1) -> pwA (S2) */
#pragma omp for schedule(static)
            for (int b = 0; b < n_s2; ++b) {
                const int32_t ip = y_nbr[3 * b + 0];
                const int32_t is = y_nbr[3 * b + 1];
                const int32_t in = y_nbr[3 * b + 2];
                double *dr = pwA_re + (size_t)b * n_pw3;
                double *di = pwA_im + (size_t)b * n_pw3;
                if (is >= 0) {
                    memcpy(dr, pwB_re + (size_t)is * n_pw3,
                           n_pw3 * sizeof(double));
                    memcpy(di, pwB_im + (size_t)is * n_pw3,
                           n_pw3 * sizeof(double));
                } else {
                    memset(dr, 0, n_pw3 * sizeof(double));
                    memset(di, 0, n_pw3 * sizeof(double));
                }
                if (ip >= 0) {
                    const double *sr = pwB_re + (size_t)ip * n_pw3;
                    const double *si = pwB_im + (size_t)ip * n_pw3;
                    for (int kx = 0; kx < npw; ++kx) {
                        const size_t ox = (size_t)kx * Nnh;
                        for (int ky = 0; ky < npw; ++ky) {
                            const double cr = sh_full_re[ky], ci = sh_full_im[ky];
                            const size_t off = ox + (size_t)ky * (size_t)nh_z;
                            for (int kz = 0; kz < nh_z; ++kz) {
                                double a = sr[off + kz], bb = si[off + kz];
                                dr[off + kz] += cr * a - ci * bb;
                                di[off + kz] += cr * bb + ci * a;
                            }
                        }
                    }
                }
                if (in >= 0) {
                    const double *sr = pwB_re + (size_t)in * n_pw3;
                    const double *si = pwB_im + (size_t)in * n_pw3;
                    for (int kx = 0; kx < npw; ++kx) {
                        const size_t ox = (size_t)kx * Nnh;
                        for (int ky = 0; ky < npw; ++ky) {
                            const double cr = sh_full_re[ky], ci = -sh_full_im[ky];
                            const size_t off = ox + (size_t)ky * (size_t)nh_z;
                            for (int kz = 0; kz < nh_z; ++kz) {
                                double a = sr[off + kz], bb = si[off + kz];
                                dr[off + kz] += cr * a - ci * bb;
                                di[off + kz] += cr * bb + ci * a;
                            }
                        }
                    }
                }
            }

/* Stage 2c + Stage 3 fused: Z-shift -> * kernel_ft -> inverse PW slab */
#pragma omp for schedule(dynamic, 1)
            for (int b = 0; b < n_s0; ++b) {
                if (!bufA || !lbuf)
                    continue;
                const int32_t ip = z_nbr[3 * b + 0];
                const int32_t is = z_nbr[3 * b + 1];
                const int32_t in = z_nbr[3 * b + 2];
                double *dr = pwB_re + (size_t)b * n_pw3;
                double *di = pwB_im + (size_t)b * n_pw3;
                if (is >= 0) {
                    memcpy(dr, pwA_re + (size_t)is * n_pw3,
                           n_pw3 * sizeof(double));
                    memcpy(di, pwA_im + (size_t)is * n_pw3,
                           n_pw3 * sizeof(double));
                } else {
                    memset(dr, 0, n_pw3 * sizeof(double));
                    memset(di, 0, n_pw3 * sizeof(double));
                }
                if (ip >= 0) {
                    const double *sr = pwA_re + (size_t)ip * n_pw3;
                    const double *si = pwA_im + (size_t)ip * n_pw3;
                    for (int xy = 0; xy < nxy; ++xy) {
                        const size_t off = (size_t)xy * (size_t)nh_z;
                        for (int kz = 0; kz < nh_z; ++kz) {
                            const double cr = sh_zr[kz], ci = sh_zi[kz];
                            double a = sr[off + kz], bb = si[off + kz];
                            dr[off + kz] += cr * a - ci * bb;
                            di[off + kz] += cr * bb + ci * a;
                        }
                    }
                }
                if (in >= 0) {
                    const double *sr = pwA_re + (size_t)in * n_pw3;
                    const double *si = pwA_im + (size_t)in * n_pw3;
                    for (int xy = 0; xy < nxy; ++xy) {
                        const size_t off = (size_t)xy * (size_t)nh_z;
                        for (int kz = 0; kz < nh_z; ++kz) {
                            const double cr = sh_zr[kz], ci = -sh_zi[kz];
                            double a = sr[off + kz], bb = si[off + kz];
                            dr[off + kz] += cr * a - ci * bb;
                            di[off + kz] += cr * bb + ci * a;
                        }
                    }
                }
                /* Multiply by real kernel_ft[:, :, kz0:kz0+nh_z] */
                for (int xy = 0; xy < nxy; ++xy) {
                    const size_t off_s = (size_t)xy * (size_t)nh_z;
                    const double *kf =
                        kernel_ft + (size_t)xy * (size_t)nh + (size_t)kz0;
                    for (int kz = 0; kz < nh_z; ++kz) {
                        double fk = kf[kz];
                        dr[off_s + kz] *= fk;
                        di[off_s + kz] *= fk;
                    }
                }
                /* Inverse PW slab -> proxy / leaf (always accumulates across
                 * slabs!) */
                const int is_leaf = box_is_leaf[b];
                const int slot = box_slot[b];
                if (is_leaf && use_fused_leaf) {
                    pw2proxy_sym_slab_f64(q, npw, nh, kz0, nh_z, C_linv, S_linv,
                                          dr, di, 1,
                                          out_leaves + (size_t)slot * n_q, bufA,
                                          bufB, bufC, bufD, w1, w2, g1, g2);
                } else if (is_leaf) {
                    pw2proxy_sym_slab_f64(P, npw, nh, kz0, nh_z, C_inv, S_inv, dr,
                                          di, 0, lbuf, bufA, bufB, bufC, bufD, w1,
                                          w2, g1, g2);
                    tensor3d_one_f64(P, q, pc2pot, pc2pot, pc2pot, 1.0, 1, lbuf,
                                     out_leaves + (size_t)slot * n_q, t1, t2);
                } else {
                    pw2proxy_sym_slab_f64(P, npw, nh, kz0, nh_z, C_inv, S_inv, dr,
                                          di, 1, int_pp + (size_t)slot * n_p, bufA,
                                          bufB, bufC, bufD, w1, w2, g1, g2);
                }
            }
        }

        free(bufA);
        free(bufB);
        free(bufC);
        free(bufD);
        free(w1);
        free(w2);
        free(g1);
        free(g2);
        free(t1);
        free(t2);
        free(lbuf);
    }

    free(pwA_re);
    free(pwA_im);
    free(pwB_re);
    free(pwB_im);
    return alloc_err ? -2 : 0;
}

/* =========================================================================
 * 7. Zero-JIT Compiled C99+OpenMP+AVX2 6-Cone Exponential M2L & Cyclic RSR
 *    Eliminates per-process Loopty JIT latency while matching exp_m2l.py
 *    operators identically across Laplace and Yukawa.
 * ========================================================================= */

void pareto_exp_wigner_rot_f64(int n_b, int n_sh, int n_ch,
                               const double *restrict inp,
                               const double *restrict w_val,
                               const int32_t *restrict w_col, int accumulate,
                               double *restrict out) {
#pragma omp parallel for schedule(static) if (n_b >= 4)
    for (int b = 0; b < n_b; ++b) {
        const double *ib = inp + (size_t)b * (size_t)n_sh;
        double *ob = out + (size_t)b * (size_t)n_sh;
        if (!accumulate)
            memset(ob, 0, (size_t)n_sh * sizeof(double));
        for (int k = 0; k < n_ch; ++k) {
            const double *wv = w_val + (size_t)k * (size_t)n_sh;
            const int32_t *wc = w_col + (size_t)k * (size_t)n_sh;
            for (int r = 0; r < n_sh; ++r) {
                ob[r] += wv[r] * ib[wc[r]];
            }
        }
    }
}

void pareto_exp_m2e_rad_f64(
    int n_b, int n_sh, int n_lam, int n_ch, int k_ev, int k_od,
    const double *restrict mpole,
    const double *restrict rad_ev_val,  /* (n_lam, k_ev, n_ch) */
    const int32_t *restrict rad_ev_col, /* (k_ev, n_ch) */
    const double *restrict rad_od_val,  /* (n_lam, k_od, n_ch) */
    const int32_t *restrict rad_od_col, /* (k_od, n_ch) */
    double *restrict c_pos,             /* (n_b, n_lam, n_ch) */
    double *restrict c_neg              /* (n_b, n_lam, n_ch) */
) {
    const size_t stride_b = (size_t)n_lam * (size_t)n_ch;
#pragma omp parallel if (n_b >= 4)
    {
        double *ev_mp =
            (double *)malloc((size_t)k_ev * (size_t)n_ch * sizeof(double));
        double *od_mp = (double *)malloc((size_t)(k_od > 0 ? k_od : 1) *
                                         (size_t)n_ch * sizeof(double));
        double *ev_r = (double *)malloc((size_t)n_ch * sizeof(double));
        double *od_r = (double *)malloc((size_t)n_ch * sizeof(double));
#pragma omp for schedule(static)
        for (int b = 0; b < n_b; ++b) {
            if (!ev_mp || !od_mp || !ev_r || !od_r)
                continue;
            const double *mp = mpole + (size_t)b * (size_t)n_sh;
            for (int rc = 0; rc < k_ev * n_ch; ++rc)
                ev_mp[rc] = mp[rad_ev_col[rc]];
            for (int rc = 0; rc < k_od * n_ch; ++rc)
                od_mp[rc] = mp[rad_od_col[rc]];
            double *cp_b = c_pos + (size_t)b * stride_b;
            double *cn_b = c_neg + (size_t)b * stride_b;
            for (int j = 0; j < n_lam; ++j) {
                memset(ev_r, 0, (size_t)n_ch * sizeof(double));
                memset(od_r, 0, (size_t)n_ch * sizeof(double));
                const double *rev_j =
                    rad_ev_val + (size_t)j * (size_t)k_ev * (size_t)n_ch;
                for (int r = 0; r < k_ev; ++r) {
                    const double *rv = rev_j + (size_t)r * (size_t)n_ch;
                    const double *mv = ev_mp + (size_t)r * (size_t)n_ch;
                    for (int c = 0; c < n_ch; ++c)
                        ev_r[c] += rv[c] * mv[c];
                }
                const double *rod_j =
                    rad_od_val + (size_t)j * (size_t)k_od * (size_t)n_ch;
                for (int r = 0; r < k_od; ++r) {
                    const double *rv = rod_j + (size_t)r * (size_t)n_ch;
                    const double *mv = od_mp + (size_t)r * (size_t)n_ch;
                    for (int c = 0; c < n_ch; ++c)
                        od_r[c] += rv[c] * mv[c];
                }
                double *cp = cp_b + (size_t)j * (size_t)n_ch;
                double *cn = cn_b + (size_t)j * (size_t)n_ch;
                for (int c = 0; c < n_ch; ++c) {
                    cp[c] = ev_r[c] + od_r[c];
                    cn[c] = ev_r[c] - od_r[c];
                }
            }
        }
        free(ev_mp);
        free(od_mp);
        free(ev_r);
        free(od_r);
    }
}

void pareto_exp_m2e_az_f64(int n_b, int n_lam, int n_ch, int n_exp, int n_ch_re,
                           int n_ch_im,
                           const double *restrict c_ring, /* (n_b, n_lam, n_ch) */
                           const int32_t *restrict ring_starts, /* (n_lam + 1,) */
                           const int32_t *restrict ch_re_idx,   /* (n_ch_re,) */
                           const int32_t *restrict ch_im_idx,   /* (n_ch_im,) */
                           const double *restrict az_re, /* (n_ch_re, n_exp) */
                           const double *restrict az_im, /* (n_ch_im, n_exp) */
                           double *restrict w_re,        /* (n_b, n_exp) */
                           double *restrict w_im         /* (n_b, n_exp) */
) {
    const size_t stride_b = (size_t)n_lam * (size_t)n_ch;
#pragma omp parallel for schedule(static) if (n_b >= 4)
    for (int b = 0; b < n_b; ++b) {
        const double *cb = c_ring + (size_t)b * stride_b;
        double *wr = w_re + (size_t)b * (size_t)n_exp;
        double *wi = w_im + (size_t)b * (size_t)n_exp;
        memset(wr, 0, (size_t)n_exp * sizeof(double));
        memset(wi, 0, (size_t)n_exp * sizeof(double));
        for (int j = 0; j < n_lam; ++j) {
            const int m0 = ring_starts[j];
            const int m1 = ring_starts[j + 1];
            const double *cj = cb + (size_t)j * (size_t)n_ch;
            for (int e = 0; e < n_ch_re; ++e) {
                const double cv = cj[ch_re_idx[e]];
                const double *ar = az_re + (size_t)e * (size_t)n_exp;
                for (int mu = m0; mu < m1; ++mu)
                    wr[mu] += cv * ar[mu];
            }
            for (int o = 0; o < n_ch_im; ++o) {
                const double cv = cj[ch_im_idx[o]];
                const double *ai = az_im + (size_t)o * (size_t)n_exp;
                for (int mu = m0; mu < m1; ++mu)
                    wi[mu] += cv * ai[mu];
            }
        }
    }
}

void pareto_exp_e2e_csr_f64(
    int n_tgt, int n_exp, const double *restrict w_re, const double *restrict w_im,
    const double *restrict phi_re, const double *restrict phi_im,
    const int32_t *restrict starts, const int32_t *restrict sbox,
    const int32_t *restrict cid, double *restrict v_re, double *restrict v_im) {
#pragma omp parallel for schedule(dynamic, 1) if (n_tgt >= 4)
    for (int t = 0; t < n_tgt; ++t) {
        double *vr = v_re + (size_t)t * (size_t)n_exp;
        double *vi = v_im + (size_t)t * (size_t)n_exp;
        memset(vr, 0, (size_t)n_exp * sizeof(double));
        memset(vi, 0, (size_t)n_exp * sizeof(double));
        const int32_t j0 = starts[t];
        const int32_t j1 = starts[t + 1];
        for (int32_t j = j0; j < j1; ++j) {
            const double *wr = w_re + (size_t)sbox[j] * (size_t)n_exp;
            const double *wi = w_im + (size_t)sbox[j] * (size_t)n_exp;
            const double *pr = phi_re + (size_t)cid[j] * (size_t)n_exp;
            const double *pi = phi_im + (size_t)cid[j] * (size_t)n_exp;
            for (int mu = 0; mu < n_exp; ++mu) {
                const double a = wr[mu], b = wi[mu], cr = pr[mu], ci = pi[mu];
                vr[mu] += cr * a - ci * b;
                vi[mu] += cr * b + ci * a;
            }
        }
    }
}

void pareto_exp_e2e_merge_f64(
    int n_slabs, int n_merge_k, int n_exp, const double *restrict w_re,
    const double *restrict w_im, const int32_t *restrict slab_children,
    const double *restrict slab_valid, const double *restrict sh_re,
    const double *restrict sh_im, double *restrict u_re, double *restrict u_im) {
#pragma omp parallel for schedule(static) if (n_slabs >= 4)
    for (int sl = 0; sl < n_slabs; ++sl) {
        double *ur = u_re + (size_t)sl * (size_t)n_exp;
        double *ui = u_im + (size_t)sl * (size_t)n_exp;
        memset(ur, 0, (size_t)n_exp * sizeof(double));
        memset(ui, 0, (size_t)n_exp * sizeof(double));
        for (int c = 0; c < n_merge_k; ++c) {
            const double val =
                slab_valid[(size_t)sl * (size_t)n_merge_k + (size_t)c];
            if (val == 0.0)
                continue;
            const int32_t sc =
                slab_children[(size_t)sl * (size_t)n_merge_k + (size_t)c];
            const double *wr = w_re + (size_t)sc * (size_t)n_exp;
            const double *wi = w_im + (size_t)sc * (size_t)n_exp;
            const double *pr = sh_re + (size_t)c * (size_t)n_exp;
            const double *pi = sh_im + (size_t)c * (size_t)n_exp;
            for (int mu = 0; mu < n_exp; ++mu) {
                const double a = val * wr[mu], b = val * wi[mu];
                const double cr = pr[mu], ci = pi[mu];
                ur[mu] += cr * a - ci * b;
                ui[mu] += cr * b + ci * a;
            }
        }
    }
}

void pareto_exp_e2e_split_z_f64(
    int n_tgt, int n_exp, const double *restrict q_re, const double *restrict q_im,
    const int32_t *restrict tgt_slab0, const int32_t *restrict tgt_slab1,
    const double *restrict tgt_has1, const int32_t *restrict tgt_use_decay0,
    const int32_t *restrict tgt_xy_id, const double *restrict decay_one,
    const double *restrict xy_re, const double *restrict xy_im,
    double *restrict v_re, double *restrict v_im) {
#pragma omp parallel for schedule(static) if (n_tgt >= 4)
    for (int t = 0; t < n_tgt; ++t) {
        const double *q0r = q_re + (size_t)tgt_slab0[t] * (size_t)n_exp;
        const double *q0i = q_im + (size_t)tgt_slab0[t] * (size_t)n_exp;
        const double *q1r = q_re + (size_t)tgt_slab1[t] * (size_t)n_exp;
        const double *q1i = q_im + (size_t)tgt_slab1[t] * (size_t)n_exp;
        const double h1 = tgt_has1[t];
        const int use_d0 = tgt_use_decay0[t];
        const int xy = tgt_xy_id[t];
        const double *pr = xy_re + (size_t)xy * (size_t)n_exp;
        const double *pi = xy_im + (size_t)xy * (size_t)n_exp;
        double *vr = v_re + (size_t)t * (size_t)n_exp;
        double *vi = v_im + (size_t)t * (size_t)n_exp;
        if (use_d0) {
            for (int mu = 0; mu < n_exp; ++mu) {
                const double d0 = decay_one[mu];
                const double ar = d0 * q0r[mu] + h1 * q1r[mu];
                const double ai = d0 * q0i[mu] + h1 * q1i[mu];
                vr[mu] = pr[mu] * ar - pi[mu] * ai;
                vi[mu] = pr[mu] * ai + pi[mu] * ar;
            }
        } else {
            for (int mu = 0; mu < n_exp; ++mu) {
                const double ar = q0r[mu] + h1 * q1r[mu];
                const double ai = q0i[mu] + h1 * q1i[mu];
                vr[mu] = pr[mu] * ar - pi[mu] * ai;
                vi[mu] = pr[mu] * ai + pi[mu] * ar;
            }
        }
    }
}

void pareto_exp_e2e_split_y_f64(int n_tgt, int n_exp, const double *restrict q_re,
                                const double *restrict q_im,
                                const int32_t *restrict tgt_slab,
                                const int32_t *restrict tgt_x_id,
                                const double *restrict x_re,
                                const double *restrict x_im, double *restrict v_re,
                                double *restrict v_im) {
#pragma omp parallel for schedule(static) if (n_tgt >= 4)
    for (int t = 0; t < n_tgt; ++t) {
        const double *qr = q_re + (size_t)tgt_slab[t] * (size_t)n_exp;
        const double *qi = q_im + (size_t)tgt_slab[t] * (size_t)n_exp;
        const int xi = tgt_x_id[t];
        const double *pr = x_re + (size_t)xi * (size_t)n_exp;
        const double *pi = x_im + (size_t)xi * (size_t)n_exp;
        double *vr = v_re + (size_t)t * (size_t)n_exp;
        double *vi = v_im + (size_t)t * (size_t)n_exp;
        for (int mu = 0; mu < n_exp; ++mu) {
            const double ar = qr[mu], ai = qi[mu];
            vr[mu] = pr[mu] * ar - pi[mu] * ai;
            vi[mu] = pr[mu] * ai + pi[mu] * ar;
        }
    }
}

void pareto_exp_e2l_az_f64(int n_b, int n_lam, int n_ch, int n_exp,
                           const double *restrict v_re,
                           const double *restrict v_im,
                           const int32_t *restrict ring_starts,
                           const double *restrict az_e2l, /* (n_exp, n_ch) */
                           const int32_t *restrict ch_is_imag,
                           double *restrict d_ring /* (n_b, n_lam, n_ch) */
) {
    const size_t stride_b = (size_t)n_lam * (size_t)n_ch;
#pragma omp parallel if (n_b >= 4)
    {
        double *dr_re = (double *)malloc((size_t)n_ch * sizeof(double));
        double *dr_im = (double *)malloc((size_t)n_ch * sizeof(double));
#pragma omp for schedule(static)
        for (int b = 0; b < n_b; ++b) {
            if (!dr_re || !dr_im)
                continue;
            const double *vr = v_re + (size_t)b * (size_t)n_exp;
            const double *vi = v_im + (size_t)b * (size_t)n_exp;
            double *db = d_ring + (size_t)b * stride_b;
            for (int j = 0; j < n_lam; ++j) {
                const int m0 = ring_starts[j];
                const int m1 = ring_starts[j + 1];
                memset(dr_re, 0, (size_t)n_ch * sizeof(double));
                memset(dr_im, 0, (size_t)n_ch * sizeof(double));
                for (int mu = m0; mu < m1; ++mu) {
                    const double vrm = vr[mu], vim = vi[mu];
                    const double *arow = az_e2l + (size_t)mu * (size_t)n_ch;
                    for (int c = 0; c < n_ch; ++c) {
                        dr_re[c] += vrm * arow[c];
                        dr_im[c] += vim * arow[c];
                    }
                }
                double *dj = db + (size_t)j * (size_t)n_ch;
                for (int c = 0; c < n_ch; ++c) {
                    dj[c] = ch_is_imag[c] ? dr_im[c] : dr_re[c];
                }
            }
        }
        free(dr_re);
        free(dr_im);
    }
}

void pareto_exp_e2l_rad_f64(int n_b, int n_lam, int n_ch, int n_sh,
                            const double *restrict d_pos,
                            const double *restrict d_neg,
                            const double *restrict rad_adj, /* (n_lam, n_sh) */
                            const int32_t *restrict sh_to_ch,
                            const double *restrict sh_z_par, double inv_box_ext,
                            int accumulate,
                            double *restrict loc_out /* (n_b, n_sh) */
) {
    const size_t stride_b = (size_t)n_lam * (size_t)n_ch;
#pragma omp parallel if (n_b >= 4)
    {
        double *acc = (double *)malloc((size_t)n_sh * sizeof(double));
#pragma omp for schedule(static)
        for (int b = 0; b < n_b; ++b) {
            if (!acc)
                continue;
            memset(acc, 0, (size_t)n_sh * sizeof(double));
            const double *dp_b = d_pos + (size_t)b * stride_b;
            const double *dn_b = d_neg + (size_t)b * stride_b;
            for (int j = 0; j < n_lam; ++j) {
                const double *dp = dp_b + (size_t)j * (size_t)n_ch;
                const double *dn = dn_b + (size_t)j * (size_t)n_ch;
                const double *rj = rad_adj + (size_t)j * (size_t)n_sh;
                for (int sh = 0; sh < n_sh; ++sh) {
                    const int c = sh_to_ch[sh];
                    acc[sh] += rj[sh] * (dp[c] + sh_z_par[sh] * dn[c]);
                }
            }
            double *ob = loc_out + (size_t)b * (size_t)n_sh;
            if (accumulate) {
                for (int sh = 0; sh < n_sh; ++sh)
                    ob[sh] += inv_box_ext * acc[sh];
            } else {
                for (int sh = 0; sh < n_sh; ++sh)
                    ob[sh] = inv_box_ext * acc[sh];
            }
        }
        free(acc);
    }
}

/* Fused per-parent cyclic 8 -> 4 -> 2 -> 1 RSR M2M (3D Laplace, O(p^3)) */
static inline void rsr_cyclic_collapse_one_f64(
    int n_sh, const double *restrict v_pos, const double *restrict v_neg,
    const double *restrict sz_sign, const int32_t *restrict sz_par,
    const int32_t *restrict tz_offs, const int32_t *restrict tz_cols,
    const double *restrict tz_vals, const int32_t *restrict c_offs,
    const int32_t *restrict c_cols, const double *restrict c_vals,
    double *restrict w_ev, double *restrict w_od, double *restrict tmp,
    double *restrict out) {
    for (int mu = 0; mu < n_sh; ++mu) {
        double ns = v_neg[mu] * sz_sign[mu];
        w_ev[mu] = v_pos[mu] + ns;
        w_od[mu] = v_pos[mu] - ns;
    }
    for (int r = 0; r < n_sh; ++r) {
        const double *src = (sz_par[r] == 0) ? w_ev : w_od;
        double acc = 0.0;
        for (int j = tz_offs[r]; j < tz_offs[r + 1]; ++j)
            acc += tz_vals[j] * src[tz_cols[j]];
        tmp[r] = acc;
    }
    for (int r = 0; r < n_sh; ++r) {
        double acc = 0.0;
        for (int j = c_offs[r]; j < c_offs[r + 1]; ++j)
            acc += c_vals[j] * tmp[c_cols[j]];
        out[r] = acc;
    }
}

void pareto_exp_rsr_cyclic_m2m_f64(
    int n_par, int n_sh, const double *restrict mp_child,
    const int32_t *restrict child_ids, const double *restrict child_valid,
    const int32_t *restrict dst_parent, const double *restrict sz_sign,
    const int32_t *restrict sz_par, const double *restrict half_pow,
    const int32_t *restrict tz_offs, const int32_t *restrict tz_cols,
    const double *restrict tz_vals, const int32_t *restrict c_offs,
    const int32_t *restrict c_cols, const double *restrict c_vals,
    double *restrict mp_parent) {
#pragma omp parallel if (n_par >= 4)
    {
        double *ws = (double *)malloc((size_t)(12 * n_sh) * sizeof(double));
        double *buf4 = ws;
        double *buf2 = ws ? ws + 4 * n_sh : NULL;
        double *vp = ws ? ws + 6 * n_sh : NULL;
        double *vn = ws ? ws + 7 * n_sh : NULL;
        double *w_ev = ws ? ws + 8 * n_sh : NULL;
        double *w_od = ws ? ws + 9 * n_sh : NULL;
        double *tmp = ws ? ws + 10 * n_sh : NULL;
        double *res = ws ? ws + 11 * n_sh : NULL;
#pragma omp for schedule(static)
        for (int p = 0; p < n_par; ++p) {
            if (!ws)
                continue;
            for (int s = 0; s < 4; ++s) {
                const int32_t cp = child_ids[8 * p + s];
                const int32_t cn = child_ids[8 * p + s + 4];
                const double fp = child_valid[8 * p + s];
                const double fn = child_valid[8 * p + s + 4];
                const double *mp_p = mp_child + (size_t)cp * (size_t)n_sh;
                const double *mp_n = mp_child + (size_t)cn * (size_t)n_sh;
                for (int mu = 0; mu < n_sh; ++mu) {
                    vp[mu] = fp * half_pow[mu] * mp_p[mu];
                    vn[mu] = fn * half_pow[mu] * mp_n[mu];
                }
                rsr_cyclic_collapse_one_f64(n_sh, vp, vn, sz_sign, sz_par, tz_offs,
                                            tz_cols, tz_vals, c_offs, c_cols,
                                            c_vals, w_ev, w_od, tmp,
                                            buf4 + (size_t)s * (size_t)n_sh);
            }
            for (int s = 0; s < 2; ++s) {
                rsr_cyclic_collapse_one_f64(
                    n_sh, buf4 + (size_t)s * (size_t)n_sh,
                    buf4 + (size_t)(s + 2) * (size_t)n_sh, sz_sign, sz_par,
                    tz_offs, tz_cols, tz_vals, c_offs, c_cols, c_vals, w_ev, w_od,
                    tmp, buf2 + (size_t)s * (size_t)n_sh);
            }
            rsr_cyclic_collapse_one_f64(n_sh, buf2, buf2 + n_sh, sz_sign, sz_par,
                                        tz_offs, tz_cols, tz_vals, c_offs, c_cols,
                                        c_vals, w_ev, w_od, tmp, res);
            double *dp = mp_parent + (size_t)dst_parent[p] * (size_t)n_sh;
            for (int mu = 0; mu < n_sh; ++mu)
                dp[mu] += res[mu];
        }
        free(ws);
    }
}

/* Fused per-parent cyclic 1 -> 2 -> 4 -> 8 RSR L2L (3D Laplace, O(p^3)) */
static inline void rsr_cyclic_expand_one_f64(
    int n_sh, const double *restrict u, const double *restrict sz_sign,
    const int32_t *restrict ct_offs, const int32_t *restrict ct_cols,
    const double *restrict ct_vals, const int32_t *restrict ev_offs,
    const int32_t *restrict ev_cols, const double *restrict ev_vals,
    const int32_t *restrict od_offs, const int32_t *restrict od_cols,
    const double *restrict od_vals, double *restrict tmp, double *restrict out_p,
    double *restrict out_n) {
    for (int r = 0; r < n_sh; ++r) {
        double acc = 0.0;
        for (int j = ct_offs[r]; j < ct_offs[r + 1]; ++j)
            acc += ct_vals[j] * u[ct_cols[j]];
        tmp[r] = acc;
    }
    for (int r = 0; r < n_sh; ++r) {
        double qe = 0.0, qo = 0.0;
        for (int j = ev_offs[r]; j < ev_offs[r + 1]; ++j)
            qe += ev_vals[j] * tmp[ev_cols[j]];
        for (int j = od_offs[r]; j < od_offs[r + 1]; ++j)
            qo += od_vals[j] * tmp[od_cols[j]];
        out_p[r] = qe + qo;
        out_n[r] = (qe - qo) * sz_sign[r];
    }
}

void pareto_exp_rsr_cyclic_l2l_f64(
    int n_par, int n_sh, const double *restrict loc_parent,
    const int32_t *restrict src_parent, const int32_t *restrict child_ids,
    const double *restrict child_valid, const double *restrict sz_sign,
    const double *restrict half_pow, const int32_t *restrict ct_offs,
    const int32_t *restrict ct_cols, const double *restrict ct_vals,
    const int32_t *restrict ev_offs, const int32_t *restrict ev_cols,
    const double *restrict ev_vals, const int32_t *restrict od_offs,
    const int32_t *restrict od_cols, const double *restrict od_vals,
    double *restrict loc_child) {
#pragma omp parallel if (n_par >= 4)
    {
        double *ws = (double *)malloc((size_t)(15 * n_sh) * sizeof(double));
        double *b2 = ws;
        double *b4 = ws ? ws + 2 * n_sh : NULL;
        double *b8 = ws ? ws + 6 * n_sh : NULL;
        double *tmp = ws ? ws + 14 * n_sh : NULL;
#pragma omp for schedule(static)
        for (int p = 0; p < n_par; ++p) {
            if (!ws)
                continue;
            const double *lp = loc_parent + (size_t)src_parent[p] * (size_t)n_sh;
            rsr_cyclic_expand_one_f64(n_sh, lp, sz_sign, ct_offs, ct_cols, ct_vals,
                                      ev_offs, ev_cols, ev_vals, od_offs, od_cols,
                                      od_vals, tmp, b2, b2 + n_sh);
            rsr_cyclic_expand_one_f64(n_sh, b2, sz_sign, ct_offs, ct_cols, ct_vals,
                                      ev_offs, ev_cols, ev_vals, od_offs, od_cols,
                                      od_vals, tmp, b4 + 0 * n_sh, b4 + 2 * n_sh);
            rsr_cyclic_expand_one_f64(n_sh, b2 + n_sh, sz_sign, ct_offs, ct_cols,
                                      ct_vals, ev_offs, ev_cols, ev_vals, od_offs,
                                      od_cols, od_vals, tmp, b4 + 1 * n_sh,
                                      b4 + 3 * n_sh);
            for (int s = 0; s < 4; ++s) {
                rsr_cyclic_expand_one_f64(
                    n_sh, b4 + (size_t)s * (size_t)n_sh, sz_sign, ct_offs, ct_cols,
                    ct_vals, ev_offs, ev_cols, ev_vals, od_offs, od_cols, od_vals,
                    tmp, b8 + (size_t)s * (size_t)n_sh,
                    b8 + (size_t)(s + 4) * (size_t)n_sh);
            }
            for (int oc = 0; oc < 8; ++oc) {
                if (child_valid[8 * p + oc] == 0.0)
                    continue;
                double *lc =
                    loc_child + (size_t)child_ids[8 * p + oc] * (size_t)n_sh;
                const double *src = b8 + (size_t)oc * (size_t)n_sh;
                for (int mu = 0; mu < n_sh; ++mu)
                    lc[mu] += half_pow[mu] * src[mu];
            }
        }
        free(ws);
    }
}
"""


def _resolve_c_compiler() -> str | None:
    """Locate a working C99 compiler via environment overrides or ``PATH``."""
    for env_var in _CC_ENV_VARS:
        cand = os.environ.get(env_var)
        if cand:
            found = shutil.which(cand)
            if found:
                return found
    for name in ("gcc", "clang", "cc"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _private_cache_dir() -> Path:
    """Return a private ``0o700`` cache directory for compiled C99 artifacts."""
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = Path(
        os.environ.get("VOLUMENTIAL_CACHE_DIR")
        or os.environ.get("XDG_CACHE_HOME")
        or tempfile.gettempdir()
    )
    root = base / f"volumential_pareto_c_{uid}"
    if root.exists():
        if root.is_symlink():
            raise RuntimeError(f"Refusing to use symlinked cache directory: {root}")
        st = root.stat()
        if hasattr(os, "getuid") and st.st_uid != uid:
            raise RuntimeError(
                f"Cache directory {root} is not owned by current user"
            )
    else:
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    return root


def _bind_pareto_clib(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Attach exact ctypes signatures to the compiled Pareto C99 library."""
    p_f64 = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    c_i = ctypes.c_int
    c_d = ctypes.c_double

    lib.pareto_build_1d_gauss_mats.argtypes = [
        c_i,
        c_i,
        p_f64,
        c_i,
        p_f64,
        c_d,
        c_d,
        p_f64,
        p_f64,
        c_i,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_build_1d_gauss_mats.restype = None

    lib.pareto_sog_list1_apply_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
        p_f64,
        c_d,
        c_d,
        c_d,
        p_f64,
        p_f64,
        c_d,
        p_f64,
        p_f64,
    ]
    lib.pareto_sog_list1_apply_f64.restype = c_i

    lib.pareto_sog_cross_level_apply_f64.argtypes = [
        c_i,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_f64,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_u8,
        p_f64,
        p_f64,
    ]
    lib.pareto_sog_cross_level_apply_f64.restype = c_i

    lib.pareto_sh_m2p_f64.argtypes = [
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        c_i,
        c_d,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_sh_m2p_f64.restype = None

    lib.pareto_sh_p2l_f64.argtypes = [
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        c_i,
        c_d,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_sh_p2l_f64.restype = None

    lib.pareto_smooth_p2p_f64.argtypes = [
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        c_d,
        p_f64,
        p_f64,
    ]
    lib.pareto_smooth_p2p_f64.restype = None

    lib.pareto_dmk_upward_level_f64.argtypes = [
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        c_i,
        c_d,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_dmk_upward_level_f64.restype = c_i

    lib.pareto_dmk_downward_level_f64.argtypes = [
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_dmk_downward_level_f64.restype = c_i

    lib.pareto_dmk_pw_level_pass_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        p_i32,
        p_i32,
        c_i,
        p_i32,
        p_i32,
        p_i32,
        c_i,
        c_i,
        c_i,
        c_d,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_dmk_pw_level_pass_f64.restype = c_i

    lib.pareto_batched_matmul_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        p_f64,
        p_f64,
        c_i,
        p_f64,
    ]
    lib.pareto_batched_matmul_f64.restype = None

    lib.pareto_exp_wigner_rot_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_i32,
        c_i,
        p_f64,
    ]
    lib.pareto_exp_wigner_rot_f64.restype = None

    lib.pareto_exp_m2e_rad_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_i32,
        p_f64,
        p_i32,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_m2e_rad_f64.restype = None

    lib.pareto_exp_m2e_az_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        c_i,
        p_f64,
        p_i32,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_m2e_az_f64.restype = None

    lib.pareto_exp_e2e_csr_f64.argtypes = [
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_i32,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_e2e_csr_f64.restype = None

    lib.pareto_exp_e2e_merge_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_i32,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_e2e_merge_f64.restype = None

    lib.pareto_exp_e2e_split_z_f64.argtypes = [
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_e2e_split_z_f64.restype = None

    lib.pareto_exp_e2e_split_y_f64.argtypes = [
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_e2e_split_y_f64.restype = None

    lib.pareto_exp_e2l_az_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_i32,
        p_f64,
        p_i32,
        p_f64,
    ]
    lib.pareto_exp_e2l_az_f64.restype = None

    lib.pareto_exp_e2l_rad_f64.argtypes = [
        c_i,
        c_i,
        c_i,
        c_i,
        p_f64,
        p_f64,
        p_f64,
        p_i32,
        p_f64,
        c_d,
        c_i,
        p_f64,
    ]
    lib.pareto_exp_e2l_rad_f64.restype = None

    lib.pareto_exp_rsr_cyclic_m2m_f64.argtypes = [
        c_i,
        c_i,
        p_f64,
        p_i32,
        p_f64,
        p_i32,
        p_f64,
        p_i32,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_rsr_cyclic_m2m_f64.restype = None

    lib.pareto_exp_rsr_cyclic_l2l_f64.argtypes = [
        c_i,
        c_i,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_i32,
        p_i32,
        p_f64,
        p_f64,
    ]
    lib.pareto_exp_rsr_cyclic_l2l_f64.restype = None

    return lib


def _get_pareto_clib() -> ctypes.CDLL | None:
    """Compile (on first use) and return the cached C99+OpenMP+AVX2 library."""
    if _C_LIB_STATE["probed"]:
        return _C_LIB_STATE["lib"]
    with _C_LIB_LOCK:
        if _C_LIB_STATE["probed"]:
            return _C_LIB_STATE["lib"]
        cc = _resolve_c_compiler()
        if cc is None:
            _C_LIB_STATE["probed"] = True
            return None
        try:
            cache_dir = _private_cache_dir()
            sig = hashlib.sha256(
                (_C99_PARETO_SOURCE + "|" + cc).encode("utf-8")
            ).hexdigest()[:20]
            so_path = cache_dir / f"libpareto_vol_{sig}.so"
            if not so_path.exists():
                tmp_c = cache_dir / f"pareto_vol_{sig}_{os.getpid()}.c"
                tmp_so = cache_dir / f"libpareto_vol_{sig}_{os.getpid()}.so"
                tmp_c.write_text(_C99_PARETO_SOURCE, encoding="utf-8")
                try:
                    base_cmd = [
                        cc,
                        "-O3",
                        "-std=c99",
                        "-fopenmp",
                        "-march=native",
                        "-ffp-contract=fast",
                        "-shared",
                        "-fPIC",
                        str(tmp_c),
                        "-o",
                        str(tmp_so),
                        "-lm",
                    ]
                    res = subprocess.run(
                        base_cmd, capture_output=True, text=True, check=False
                    )
                    if res.returncode != 0:
                        # Fallback without -fopenmp / -march=native
                        alt_cmd = [
                            cc,
                            "-O3",
                            "-std=c99",
                            "-shared",
                            "-fPIC",
                            str(tmp_c),
                            "-o",
                            str(tmp_so),
                            "-lm",
                        ]
                        subprocess.run(
                            alt_cmd, capture_output=True, text=True, check=True
                        )
                    os.chmod(tmp_so, 0o700)
                    os.replace(tmp_so, so_path)
                finally:
                    tmp_c.unlink(missing_ok=True)
                    tmp_so.unlink(missing_ok=True)
            lib = _bind_pareto_clib(ctypes.CDLL(str(so_path)))
            _C_LIB_STATE["lib"] = lib
            _C_LIB_STATE["cc"] = cc
        except Exception:
            _C_LIB_STATE["lib"] = None
        _C_LIB_STATE["probed"] = True
        return _C_LIB_STATE["lib"]


def pareto_native_c_available() -> bool:
    """Return ``True`` if the compiled C99+OpenMP+AVX2 backend is available."""
    return _get_pareto_clib() is not None


def _dp(arr: np.ndarray) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_double)`` for a contiguous f64 array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32p(arr: np.ndarray) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_int32)`` for a contiguous int32 array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _u8p(arr: np.ndarray) -> Any:
    """Return a ``ctypes.POINTER(ctypes.c_uint8)`` for a contiguous uint8 array."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _read_vmhwm_mb() -> float:
    """Read Linux process peak resident set size (``VmHWM``) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# 3. Sparse 3-Stage Separable Topology Builder (Uniform & Adaptive)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseSweepTopology:
    """Exact 3-stage separable ``X -> Y -> Z`` topology for a level's boxes.

    For any set of active boxes :math:`S_0` at a given tree level, constructs
    minimal intermediate box sets :math:`S_1, S_2` and neighbor index tables
    ``x_nbr (|S1|, 3)``, ``y_nbr (|S2|, 3)``, ``z_nbr (|S0|, 3)`` so a 3-stage
    separable sweep produces the exact same result as summing over all
    colleague pairs :math:`(t, s) \\in S_0 \\times S_0` with
    :math:`\\|t - s\\|_\\infty \\le 1` — with zero missed diagonal pairs and
    zero dense grid allocation.
    """

    n_s0: int
    n_s1: int
    n_s2: int
    x_nbr: np.ndarray  # (n_s1, 3) int32
    y_nbr: np.ndarray  # (n_s2, 3) int32
    z_nbr: np.ndarray  # (n_s0, 3) int32


def build_uniform_sweep_topology(
    nx: int, ny: int, nz: int, *, periodic: bool = False
) -> SparseSweepTopology:
    """Build the 3-stage separable topology for a uniform ``(nx, ny, nz)`` grid."""
    n_b = nx * ny * nz
    ar_x = np.arange(nx, dtype=np.int32)
    ar_y = np.arange(ny, dtype=np.int32)
    ar_z = np.arange(nz, dtype=np.int32)
    bx, by, bz = np.meshgrid(ar_x, ar_y, ar_z, indexing="ij")
    bx_f = bx.ravel()
    by_f = by.ravel()
    bz_f = bz.ravel()
    nyz = ny * nz
    self_id = np.arange(n_b, dtype=np.int32)

    def _axis_nbr(coord: np.ndarray, dim_n: int, stride: int) -> np.ndarray:
        out = np.empty((n_b, 3), dtype=np.int32)
        prev_c = coord - 1
        next_c = coord + 1
        if periodic:
            prev_c = np.where(prev_c < 0, dim_n - 1, prev_c)
            next_c = np.where(next_c >= dim_n, 0, next_c)
            out[:, 0] = self_id + (prev_c - coord) * stride
            out[:, 1] = self_id
            out[:, 2] = self_id + (next_c - coord) * stride
        else:
            out[:, 0] = np.where(prev_c >= 0, self_id - stride, -1)
            out[:, 1] = self_id
            out[:, 2] = np.where(next_c < dim_n, self_id + stride, -1)
        return np.ascontiguousarray(out, dtype=np.int32)

    return SparseSweepTopology(
        n_s0=n_b,
        n_s1=n_b,
        n_s2=n_b,
        x_nbr=_axis_nbr(bx_f, nx, nyz),
        y_nbr=_axis_nbr(by_f, ny, nz),
        z_nbr=_axis_nbr(bz_f, nz, 1),
    )


def build_sparse_sweep_topology(coords: np.ndarray) -> SparseSweepTopology:
    """Build exact 3-stage separable topology for arbitrary integer box *coords*.

    :arg coords: Integer array of shape ``(n_boxes, 3)`` with distinct
        ``(ix, iy, iz)`` box coordinates at a single octree level.
    :returns: :class:`SparseSweepTopology` with exact colleague path coverage.
    """
    pts = np.ascontiguousarray(coords, dtype=np.int64)
    n0 = int(pts.shape[0])
    if n0 == 0:
        empty = np.zeros((0, 3), dtype=np.int32)
        return SparseSweepTopology(0, 0, 0, empty, empty, empty)

    s0_map: dict[tuple[int, int, int], int] = {
        (int(pts[i, 0]), int(pts[i, 1]), int(pts[i, 2])): i for i in range(n0)
    }

    # S2: all (tx, ty, tz + dz) needed by Z-sweep into S0
    s2_map: dict[tuple[int, int, int], int] = {}
    s2_coords: list[tuple[int, int, int]] = []
    # Also track which (tx, ty, sz) actually receive nonzero input from S1:
    # A point (px, py, pz) in S2 is active iff there exists s in S0 with
    # |s_x - px| <= 1, |s_y - py| <= 1, s_z == pz.
    s1_map: dict[tuple[int, int, int], int] = {}
    s1_coords: list[tuple[int, int, int]] = []

    z_nbr = np.full((n0, 3), -1, dtype=np.int32)
    for ti in range(n0):
        tx, ty, tz = int(pts[ti, 0]), int(pts[ti, 1]), int(pts[ti, 2])
        for slot_z, dz in enumerate((-1, 0, 1)):
            sz = tz + dz
            # Check if any source exists at (tx + dx, ty + dy, sz)
            has_src_for_p2 = False
            for dy in (-1, 0, 1):
                sy = ty + dy
                for dx in (-1, 0, 1):
                    if (tx + dx, sy, sz) in s0_map:
                        has_src_for_p2 = True
                        break
                if has_src_for_p2:
                    break
            if not has_src_for_p2:
                continue
            key2 = (tx, ty, sz)
            id2 = s2_map.get(key2)
            if id2 is None:
                id2 = len(s2_coords)
                s2_map[key2] = id2
                s2_coords.append(key2)
            z_nbr[ti, slot_z] = id2

    n2 = len(s2_coords)
    y_nbr = np.full((n2, 3), -1, dtype=np.int32)
    for i2, (px, py, pz) in enumerate(s2_coords):
        for slot_y, dy in enumerate((-1, 0, 1)):
            sy = py + dy
            has_src_for_p1 = False
            for dx in (-1, 0, 1):
                if (px + dx, sy, pz) in s0_map:
                    has_src_for_p1 = True
                    break
            if not has_src_for_p1:
                continue
            key1 = (px, sy, pz)
            id1 = s1_map.get(key1)
            if id1 is None:
                id1 = len(s1_coords)
                s1_map[key1] = id1
                s1_coords.append(key1)
            y_nbr[i2, slot_y] = id1

    n1 = len(s1_coords)
    x_nbr = np.full((n1, 3), -1, dtype=np.int32)
    for i1, (px, py, pz) in enumerate(s1_coords):
        for slot_x, dx in enumerate((-1, 0, 1)):
            sid = s0_map.get((px + dx, py, pz))
            if sid is not None:
                x_nbr[i1, slot_x] = sid

    return SparseSweepTopology(
        n_s0=n0,
        n_s1=n1,
        n_s2=n2,
        x_nbr=np.ascontiguousarray(x_nbr, dtype=np.int32),
        y_nbr=np.ascontiguousarray(y_nbr, dtype=np.int32),
        z_nbr=np.ascontiguousarray(z_nbr, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# 4. Fast Cached 1D Gaussian Matrix Builder & FastSOGList1Engine
# ---------------------------------------------------------------------------


def _build_1d_gauss_mats_fast(
    q: int,
    alphas: np.ndarray,
    shifts: tuple[float, ...],
    scale_t: float,
    scale_s: float,
    *,
    use_c: bool = True,
) -> np.ndarray:
    """Build 1D Gaussian box-integral matrices ``(n_shifts, n_alphas, q, q)``."""
    al_arr = np.ascontiguousarray(alphas, dtype=np.float64)
    sh_arr = np.ascontiguousarray(shifts, dtype=np.float64)
    n_s = int(sh_arr.size)
    n_a = int(al_arr.size)
    out = np.zeros((n_s, n_a, q, q), dtype=np.float64)
    if n_s == 0 or n_a == 0:
        return out

    xi_raw, _ = leggauss(q)
    xi = np.ascontiguousarray(0.5 * xi_raw, dtype=np.float64)
    bw = np.ascontiguousarray(barycentric_lagrange_weights(xi), dtype=np.float64)
    n_gl = max(24, 2 * q + 10)
    gx, gw = leggauss(n_gl)
    gx_c = np.ascontiguousarray(gx, dtype=np.float64)
    gw_c = np.ascontiguousarray(gw, dtype=np.float64)

    clib = _get_pareto_clib() if use_c and q <= _MAX_C_Q else None
    if clib is not None:
        clib.pareto_build_1d_gauss_mats(
            q,
            n_a,
            _dp(al_arr),
            n_s,
            _dp(sh_arr),
            float(scale_t),
            float(scale_s),
            _dp(xi),
            _dp(bw),
            n_gl,
            _dp(gx_c),
            _dp(gw_c),
            _dp(out),
        )
        return out

    # Pure-NumPy fallback
    for is_idx, sh in enumerate(shifts):
        for m in range(n_a):
            alpha = float(al_arr[m])
            eff_a = alpha * scale_s * scale_s
            sigma = (1.0 / math.sqrt(eff_a)) if eff_a > 1.0e-12 else 1.0e6
            r_cut = 6.5 * sigma
            for i in range(q):
                c_y = (sh + scale_t * float(xi[i])) / scale_s
                lo = max(-0.5, c_y - r_cut)
                hi = min(0.5, c_y + r_cut)
                if hi <= lo:
                    continue
                cuts = [lo]
                if eff_a > 1.5:
                    for p_cut in (c_y - 2.0 * sigma, c_y, c_y + 2.0 * sigma):
                        if lo < p_cut < hi:
                            cuts.append(p_cut)
                cuts.append(hi)
                a_arr = np.asarray(cuts[:-1], dtype=np.float64)
                b_arr = np.asarray(cuts[1:], dtype=np.float64)
                mid = 0.5 * (a_arr + b_arr)[:, None]
                half = 0.5 * (b_arr - a_arr)[:, None]
                y_q = (mid + half * gx_c[None, :]).ravel()
                w_q = (half * gw_c[None, :]).ravel() * scale_s
                diff = (sh + scale_t * float(xi[i])) - scale_s * y_q
                g_val = np.exp(-alpha * (diff * diff))
                l_vals = evaluate_lagrange_basis_1d_all(xi, y_q, weights=bw)
                out[is_idx, m, i, :] = l_vals @ (g_val * w_q)
    return out


@lru_cache(maxsize=64)
def _build_cached_sog_expansion(
    kernel: ParetoKernelKind,
    param_q: float,
    quad_order: int,
    tol: float,
    cross_level_margin: bool,
) -> SOGKernelExpansion:
    """Cached SOG kernel expansion on unit box ``h = 1.0``.

    When *cross_level_margin* is ``True``, extends ``t_max`` by ``2x`` so the
    large-:math:`\\alpha` tail also vanishes before the nearest face of a
    half-width fine box touching a unit coarse box.
    """
    exp = build_sog_kernel_expansion(
        kernel, param_q, quad_order, box_extent=1.0, tol=tol
    )
    if not cross_level_margin:
        return exp
    # Extend upper k_max by ceil(log(2) / h_s) for half-size fine boxes
    h_s = exp.h_s
    extra_k = math.ceil(math.log(2.0) / h_s)
    k_cur = round(math.log(exp.t_max) / h_s)
    ks_ext = np.arange(k_cur + 1, k_cur + extra_k + 1, dtype=np.float64)
    t_ext = np.exp(ks_ext * h_s)
    a_ext = t_ext * t_ext
    if kernel == "laplace":
        w_ext = (h_s * t_ext) / (2.0 * math.pi**1.5)
        s_next = (k_cur + extra_k + 1) * h_s
        c0 = 0.5 * h_s * math.exp(-2.0 * s_next) / (1.0 - math.exp(-2.0 * h_s))
        c1 = 0.125 * h_s * math.exp(-4.0 * s_next) / (1.0 - math.exp(-4.0 * h_s))
        c2 = (
            (1.0 / 64.0)
            * h_s
            * math.exp(-6.0 * s_next)
            / (1.0 - math.exp(-6.0 * h_s))
        )
    else:
        w_ext = (
            (h_s * t_ext)
            * np.exp(-0.25 * (param_q * param_q) / a_ext)
            / (2.0 * math.pi**1.5)
        )
        k_hi = np.arange(
            k_cur + extra_k + 1, k_cur + extra_k + 221, dtype=np.float64
        )
        t_hi = np.exp(k_hi * h_s)
        a_hi = t_hi * t_hi
        w_hi = (
            (h_s * t_hi)
            * np.exp(-0.25 * (param_q * param_q) / a_hi)
            / (2.0 * math.pi**1.5)
        )
        m_base = w_hi * (math.pi / a_hi) ** 1.5
        c0 = float(np.sum(m_base))
        c1 = float(np.sum(m_base / (4.0 * a_hi)))
        c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(
            np.concatenate([exp.real_weights, w_ext]), dtype=np.float64
        ),
        real_alphas=np.ascontiguousarray(
            np.concatenate([exp.real_alphas, a_ext]), dtype=np.float64
        ),
        complex_weights=exp.complex_weights,
        complex_alphas=exp.complex_alphas,
        tail_moments=(c0, c1, c2),
        h_s=h_s,
        t_max=math.exp((k_cur + extra_k) * h_s),
    )


def _build_dmk_local_sog_expansion(
    quad_order: int,
    sigma_over_b: float,
    kappa_b: float,
    tol: float,
    *,
    cross_level_margin: bool = False,
) -> SOGKernelExpansion:
    """Build compact SOG expansion for DMK local residual :math:`G_{\\mathrm{loc}}`.

    Discretizes :math:`G_{\\mathrm{loc}}(r; \\sigma) = \\int_0^{\\sigma^2/2}
    (4\\pi t)^{-3/2} e^{-r^2/(4t) - \\kappa^2 t} dt` on a unit box ``b = 1``
    using log-scale Gauss--Legendre quadrature over :math:`[t_{\\min}, \\sigma^2/2]`
    plus exact analytic heat-semigroup tail moments ``(c0, c1, c2)`` over
    :math:`(0, t_{\\min}]`.
    """
    q = int(quad_order)
    xi_raw, _ = leggauss(q)
    d_bdy = 0.5 * (1.0 - float(xi_raw[-1]))
    if cross_level_margin:
        d_bdy *= 0.5
    x_cut = math.sqrt(math.log(25.0 / tol))
    t_max_inv = max(1.6 * x_cut / d_bdy, 50.0 * q)
    t_min = 0.25 / (t_max_inv * t_max_inv)
    t_max = 0.5 * sigma_over_b * sigma_over_b
    if kappa_b > 0.0:
        t_max = min(t_max, math.log(100.0 / tol) / (kappa_b * kappa_b))
    t_min = min(t_min, t_max)

    # Exact heat-semigroup tail moments on (0, t_min]
    if kappa_b == 0.0:
        c0 = t_min
        c1 = 0.5 * t_min * t_min
        c2 = (t_min**3) / 6.0
    else:
        lam2 = kappa_b * kappa_b
        z = lam2 * t_min
        if z >= 1.0e-3:
            c0 = float(gammainc(1, z)) / lam2
            c1 = float(gammainc(2, z)) / (lam2 * lam2)
            c2 = float(gammainc(3, z)) / (lam2 * lam2 * lam2)
        else:
            ux, uw = leggauss(24)
            u = 0.5 * (ux + 1.0)
            w = 0.5 * uw
            dec = np.exp(-z * u)
            c0 = t_min * float(np.sum(w * dec))
            c1 = (t_min**2) * float(np.sum(w * u * dec))
            c2 = 0.5 * (t_min**3) * float(np.sum(w * (u * u) * dec))

    if t_max <= t_min * (1.0 + 1.0e-12):
        return SOGKernelExpansion(
            real_weights=np.zeros(0, dtype=np.float64),
            real_alphas=np.zeros(0, dtype=np.float64),
            complex_weights=np.zeros(0, dtype=np.complex128),
            complex_alphas=np.zeros(0, dtype=np.complex128),
            tail_moments=(c0, c1, c2),
            h_s=0.0,
            t_max=1.0 / math.sqrt(max(4.0 * t_min, 1.0e-300)),
        )

    s_min = math.log(t_min)
    s_max = math.log(t_max)
    pref = (4.0 * math.pi) ** (-1.5)
    r_test = np.concatenate([[0.0], np.geomspace(1.0e-4, 2.5, 140)])
    r_vol_w = 4.0 * math.pi * (r_test * r_test)

    def _rule(m_c: int) -> tuple[np.ndarray, np.ndarray]:
        sx, sw = leggauss(m_c)
        s = 0.5 * (s_max - s_min) * sx + 0.5 * (s_max + s_min)
        t = np.exp(s)
        alphas = 0.25 / t
        weights = pref * (0.5 * (s_max - s_min) * sw) * (t ** (-0.5))
        if kappa_b > 0.0:
            weights = weights * np.exp(-(kappa_b * kappa_b) * t)
        return alphas, weights

    a_ref, w_ref = _rule(112)
    val_ref = w_ref @ np.exp(-np.outer(a_ref, r_test * r_test))
    vn = max(float(np.trapezoid(val_ref * r_vol_w, r_test)), 1.0e-300)

    chosen_a, chosen_w = a_ref, w_ref
    for m_c in range(8, 81, 2):
        ac, wc = _rule(m_c)
        val_c = wc @ np.exp(-np.outer(ac, r_test * r_test))
        diff = np.abs(val_c - val_ref)
        err = max(
            float(np.trapezoid(diff * r_vol_w, r_test)) / vn,
            float(np.max(diff * r_vol_w * r_test)) / vn,
        )
        if err <= 0.05 * tol:
            chosen_a, chosen_w = ac, wc
            break

    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(chosen_w, dtype=np.float64),
        real_alphas=np.ascontiguousarray(chosen_a, dtype=np.float64),
        complex_weights=np.zeros(0, dtype=np.complex128),
        complex_alphas=np.zeros(0, dtype=np.complex128),
        tail_moments=(c0, c1, c2),
        h_s=(s_max - s_min) / max(int(chosen_a.size), 1),
        t_max=1.0 / math.sqrt(max(4.0 * t_min, 1.0e-300)),
    )


@lru_cache(maxsize=64)
def _build_cached_packed_sog_group(
    kernel: ParetoKernelKind,
    param_unit: float,
    quad_order: int,
    tol: float,
    compress_offbox_svd: bool,
    cross_level_margin: bool,
) -> tuple[SOGKernelExpansion, _PackedTermGroup, np.ndarray, np.ndarray]:
    """Cached unit-box SOG expansion, packed 1D factors, and parity ``D2``."""
    unit_exp = _build_cached_sog_expansion(
        kernel, param_unit, quad_order, tol, cross_level_margin
    )
    mats_same = _build_1d_gauss_mats_fast(
        quad_order, unit_exp.real_alphas, (0.0, 1.0), 1.0, 1.0
    )
    grp = _pack_term_group(
        quad_order,
        unit_exp.real_weights,
        mats_same[0],
        mats_same[1],
        svd_tol=0.001 * tol,
        compress_offbox_svd=compress_offbox_svd,
    )
    d2 = _gl_second_derivative_1d(quad_order)
    d2_e, d2_o = _centrosymmetric_parity_blocks(d2)
    return unit_exp, grp, d2_e, d2_o


class FastSOGList1Engine:
    """High-throughput batched C99+OpenMP+AVX2+FMA separable SOG List-1 engine.

    Supports arbitrary high Gauss--Legendre orders ``q = 4, 6, 8, 10, 12, 16``
    (any ``q >= 2``) for 3D Laplace and Yukawa kernels with ``< 30 ms`` setup
    and KB-scale 1D factor storage, operating on both uniform 3D box grids and
    sparse adaptive octree levels as well as cross-level ``Delta ell = +/-1``
    adaptive pairs.
    """

    def __init__(
        self,
        quad_order: int,
        *,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        box_extent: float = 1.0,
        tol: float = 1.0e-10,
        compress_offbox_svd: bool = True,
        cross_level: bool = False,
        custom_expansion: SOGKernelExpansion | None = None,
    ) -> None:
        t0 = time.perf_counter()
        q = int(quad_order)
        if isinstance(quad_order, bool) or q < 2:
            raise ValueError(
                f"quad_order must be an integer >= 2, got {quad_order!r}"
            )
        kind = str(kernel).lower().strip()
        if kind not in ("laplace", "yukawa"):
            raise ValueError(
                f"FastSOGList1Engine supports 'laplace' or 'yukawa', got {kernel!r}"
            )
        kap = float(kappa)
        if kind == "laplace" and kap != 0.0:
            raise ValueError(f"laplace kernel requires kappa=0.0, got {kappa!r}")
        if kind == "yukawa" and (not math.isfinite(kap) or kap <= 0.0):
            raise ValueError(f"yukawa kernel requires kappa > 0, got {kappa!r}")
        h = float(box_extent)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"box_extent must be positive, got {box_extent!r}")
        tol_f = float(tol)
        if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {tol!r}")

        self.quad_order: int = q
        self.n_q: int = q**3
        self.kernel: ParetoKernelKind = "laplace" if kind == "laplace" else "yukawa"
        self.kappa: float = kap
        self.box_extent: float = h
        self.tol: float = tol_f
        self.compress_offbox_svd: bool = bool(compress_offbox_svd)

        if custom_expansion is not None:
            unit_exp = custom_expansion
            mats_same = _build_1d_gauss_mats_fast(
                q, unit_exp.real_alphas, (0.0, 1.0), 1.0, 1.0
            )
            unit_grp = _pack_term_group(
                q,
                unit_exp.real_weights,
                mats_same[0],
                mats_same[1],
                svd_tol=0.001 * tol_f,
                compress_offbox_svd=self.compress_offbox_svd,
            )
            d2 = _gl_second_derivative_1d(q)
            self._d2_e, self._d2_o = _centrosymmetric_parity_blocks(d2)
        else:
            param_unit = round(kap * h, 12) if self.kernel == "yukawa" else 0.0
            unit_exp, unit_grp, self._d2_e, self._d2_o = (
                _build_cached_packed_sog_group(
                    self.kernel,
                    param_unit,
                    q,
                    tol_f,
                    self.compress_offbox_svd,
                    bool(cross_level),
                )
            )
        self.unit_expansion: SOGKernelExpansion = unit_exp
        h2 = h * h
        self.expansion: SOGKernelExpansion = SOGKernelExpansion(
            real_weights=np.ascontiguousarray(
                h2 * unit_exp.real_weights, dtype=np.float64
            ),
            real_alphas=unit_exp.real_alphas,
            complex_weights=unit_exp.complex_weights,
            complex_alphas=unit_exp.complex_alphas,
            tail_moments=(
                h2 * unit_exp.tail_moments[0],
                h2 * unit_exp.tail_moments[1],
                h2 * unit_exp.tail_moments[2],
            ),
            h_s=unit_exp.h_s,
            t_max=unit_exp.t_max,
        )
        self._group: _PackedTermGroup = (
            unit_grp
            if h2 == 1.0
            else _PackedTermGroup(
                is_complex=unit_grp.is_complex,
                q=unit_grp.q,
                q_ev=unit_grp.q_ev,
                q_od=unit_grp.q_od,
                n_terms=unit_grp.n_terms,
                weights=np.ascontiguousarray(
                    h2 * unit_grp.weights, dtype=np.float64
                ),
                e_blocks=unit_grp.e_blocks,
                o_blocks=unit_grp.o_blocks,
                off_mode=unit_grp.off_mode,
                off_rank=unit_grp.off_rank,
                off_u_pos=unit_grp.off_u_pos,
                off_v_pos=unit_grp.off_v_pos,
                off_d_pos=unit_grp.off_d_pos,
                u_flat=unit_grp.u_flat,
                v_flat=unit_grp.v_flat,
                d_flat=unit_grp.d_flat,
            )
        )

        # Optional cross-level 1D tables (c2f and f2c) built lazily or upfront
        self._cross_c2f_mats: np.ndarray | None = None
        self._cross_c2f_act: np.ndarray | None = None
        self._cross_f2c_mats: np.ndarray | None = None
        self._cross_f2c_act: np.ndarray | None = None
        if cross_level:
            self._ensure_cross_level_tables()

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: FastSOGList1Timing | None = None

    def _ensure_cross_level_tables(self) -> None:
        """Build 1D cross-level Gaussian tables ``(6, M, q, q)`` for c2f and f2c."""
        if self._cross_c2f_mats is not None:
            return
        q = self.quad_order
        alphas = self.unit_expansion.real_alphas
        n_m = int(alphas.size)
        # Positive shifts (+0.25, +0.75, +1.25); negative shifts by exact reversal!
        c2f_pos = _build_1d_gauss_mats_fast(
            q, alphas, CROSS_LEVEL_SHIFTS_POS, 0.5, 1.0
        )  # (3, M, q, q)
        f2c_pos = _build_1d_gauss_mats_fast(
            q, alphas, CROSS_LEVEL_SHIFTS_POS, 1.0, 0.5
        )  # (3, M, q, q)

        def _mirror_6(pos_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            full = np.empty((6, n_m, q, q), dtype=np.float64)
            # Indices: 0:-1.25, 1:-0.75, 2:-0.25, 3:+0.25, 4:+0.75, 5:+1.25
            full[3] = pos_mats[0]
            full[4] = pos_mats[1]
            full[5] = pos_mats[2]
            full[2] = pos_mats[0, :, ::-1, ::-1]
            full[1] = pos_mats[1, :, ::-1, ::-1]
            full[0] = pos_mats[2, :, ::-1, ::-1]
            max_abs = np.max(np.abs(full), axis=(2, 3))  # (6, M)
            ref_m = np.maximum(np.max(max_abs, axis=0), 1.0e-30)
            act = (max_abs > (1.0e-3 * self.tol) * ref_m[None, :]).astype(np.uint8)
            return np.ascontiguousarray(full), np.ascontiguousarray(act)

        self._cross_c2f_mats, self._cross_c2f_act = _mirror_6(c2f_pos)
        self._cross_f2c_mats, self._cross_f2c_act = _mirror_6(f2c_pos)

    @property
    def n_terms(self) -> int:
        """Total number of real Gaussian terms in this engine."""
        return self._group.n_terms

    def memory_report(self) -> SOGMemoryReport:
        """Return exact storage metrics for this SOG engine vs dense tables."""
        dense_one = self.n_q * self.n_q * 8
        tail_bytes = int(self._d2_e.nbytes + self._d2_o.nbytes) + 24
        alpha_bytes = int(self.expansion.real_alphas.nbytes)
        cross_bytes = 0
        if self._cross_c2f_mats is not None and self._cross_f2c_mats is not None:
            cross_bytes = int(
                self._cross_c2f_mats.nbytes + self._cross_f2c_mats.nbytes
            )
        total_bytes = self._group.nbytes + alpha_bytes + tail_bytes + cross_bytes
        return SOGMemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_terms=self.n_terms,
            n_real_terms=self.n_terms,
            n_complex_terms=0,
            n_coupled_terms=self._group.n_coupled,
            n_self_only_terms=self._group.n_self_only,
            sog_real_scalars=total_bytes // 8,
            sog_storage_scalars=total_bytes // 8,
            sog_total_bytes=total_bytes,
            dense_26_neighbors_bytes=26 * dense_one,
            dense_all_27_bytes=27 * dense_one,
            total_compression_ratio=(27 * dense_one) / max(total_bytes, 1),
        )

    def flop_report(self) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for 3-stage separable apply."""
        q = self.quad_order
        q2 = q * q
        q3 = q2 * q
        q_ev = (q + 1) // 2
        q_od = q // 2
        parity_fma = q_ev * q_ev + q_od * q_od
        parity_add = 4 * q_od
        acc = 0
        grp = self._group
        for m in range(grp.n_terms):
            axis_fma = q2 * parity_fma
            mode = int(grp.off_mode[m])
            if mode == 1:
                r = int(grp.off_rank[m])
                axis_fma += 2 * q2 * (2 * r * q)
            elif mode == 2:
                axis_fma += 2 * q2 * q2
            acc += (3 * axis_fma + q3) * 2 + (3 * q2 * parity_add)

        c0, c1, c2 = self.expansion.tail_moments
        tail_fma = 0
        tail_add = 0
        if c0 != 0.0:
            tail_fma += q3
        if c1 != 0.0 or c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        if c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        tail_flops = 2 * tail_fma + tail_add
        total_flops = acc + tail_flops
        dense_27 = 27 * q3 * q3 * 2
        return SOGFlopReport(
            quad_order=q,
            n_terms=self.n_terms,
            n_coupled_terms=grp.n_coupled,
            n_self_only_terms=grp.n_self_only,
            real_flops_per_box=acc,
            tail_flops_per_box=tail_flops,
            total_flops_per_box=total_flops,
            dense_27_flops_per_box=dense_27,
            flops_speedup_vs_dense=dense_27 / max(total_flops, 1),
        )

    def _apply_1d_axis_last_numpy(
        self, m: int, delta_axis: int, arr: np.ndarray
    ) -> np.ndarray | None:
        """Apply mode *m* along the last axis in pure NumPy."""
        grp = self._group
        q = self.quad_order
        if delta_axis == 0:
            q_half = q // 2
            e_blk = grp.e_blocks[m]
            o_blk = grp.o_blocks[m]
            out = np.empty_like(arr)
            lo = arr[..., :q_half]
            hi = arr[..., q - 1 : q - 1 - q_half : -1]
            ve_head = lo + hi
            vo = lo - hi
            ve = (
                np.concatenate([ve_head, arr[..., q_half : q_half + 1]], axis=-1)
                if (q & 1)
                else ve_head
            )
            ye = ve @ e_blk.T
            yo = vo @ o_blk.T
            out[..., :q_half] = ye[..., :q_half] + yo
            out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
            if q & 1:
                out[..., q_half] = ye[..., q_half]
            return out

        mode = int(grp.off_mode[m])
        if mode == 0:
            return None
        if mode == 1:
            r = int(grp.off_rank[m])
            u_pos = int(grp.off_u_pos[m])
            v_pos = int(grp.off_v_pos[m])
            u_m = grp.u_flat[u_pos : u_pos + q * r].reshape(q, r)
            v_m = grp.v_flat[v_pos : v_pos + r * q].reshape(r, q)
            if delta_axis > 0:
                return (arr @ v_m.T) @ u_m.T
            return (arr[..., ::-1] @ v_m.T) @ u_m[::-1, :].T

        d_pos = int(grp.off_d_pos[m])
        gp = grp.d_flat[d_pos : d_pos + q * q].reshape(q, q)
        if delta_axis > 0:
            return arr @ gp.T
        return arr @ gp[::-1, ::-1].T

    def _apply_laplacian_numpy(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply exact 3D box Laplacian via parity-folded ``D2`` in NumPy."""
        q = self.quad_order
        q_half = q // 2

        def _d2_last(a: np.ndarray) -> np.ndarray:
            out = np.empty_like(a)
            lo = a[..., :q_half]
            hi = a[..., q - 1 : q - 1 - q_half : -1]
            ve_h = lo + hi
            vo = lo - hi
            ve = (
                np.concatenate([ve_h, a[..., q_half : q_half + 1]], axis=-1)
                if (q & 1)
                else ve_h
            )
            ye = ve @ self._d2_e.T
            yo = vo @ self._d2_o.T
            out[..., :q_half] = ye[..., :q_half] + yo
            out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
            if q & 1:
                out[..., q_half] = ye[..., q_half]
            return out

        f3 = f_boxes.reshape(-1, q, q, q)
        lz = _d2_last(f3)
        ly = np.swapaxes(_d2_last(np.swapaxes(f3, -2, -1)), -2, -1)
        lx = np.swapaxes(_d2_last(np.swapaxes(f3, -3, -1)), -3, -1)
        return (lx + ly + lz).reshape(f_boxes.shape)

    def _apply_sparse_numpy(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        out_s0: np.ndarray,
        *,
        out_scale: float = 1.0,
    ) -> None:
        """Pure-NumPy exact reference for sparse 3-stage separable SOG sweep."""
        q = self.quad_order
        n0, n1, n2 = topology.n_s0, topology.n_s1, topology.n_s2
        if n0 == 0:
            return
        f4 = f_s0.reshape(n0, q, q, q)
        acc = np.zeros((n0, q, q, q), dtype=np.float64)

        c0, c1, c2 = self.expansion.tail_moments
        if c0 != 0.0:
            acc += c0 * f4
        if c1 != 0.0 or c2 != 0.0:
            lap1 = self._apply_laplacian_numpy(f_s0).reshape(n0, q, q, q)
            if c1 != 0.0:
                acc += c1 * lap1
            if c2 != 0.0:
                acc += c2 * self._apply_laplacian_numpy(
                    lap1.reshape(n0, self.n_q)
                ).reshape(n0, q, q, q)

        grp = self._group
        for m in range(grp.n_terms):
            wm = float(grp.weights[m])
            if int(grp.off_mode[m]) == 0:
                t1 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(f4, (0, 2, 3, 1))
                )
                assert t1 is not None
                t2 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(t1, (0, 2, 3, 1))
                )
                assert t2 is not None
                t3 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(t2, (0, 2, 3, 1))
                )
                assert t3 is not None
                acc += wm * t3
                continue

            # Coupled 3-stage sweep
            def _stage(
                nbr: np.ndarray,
                n_dst: int,
                src: np.ndarray,
                term_idx: int,
            ) -> np.ndarray:
                # src has shape (n_src, q, q, q) with sweep axis at axis 1
                src_last = np.transpose(src, (0, 2, 3, 1))
                y_out = np.zeros((n_dst, q, q, q), dtype=np.float64)
                for col, d_ax in ((1, 0), (0, +1), (2, -1)):
                    mask = nbr[:, col] >= 0
                    if not np.any(mask):
                        continue
                    sub = self._apply_1d_axis_last_numpy(
                        term_idx, d_ax, src_last[nbr[mask, col]]
                    )
                    if sub is not None:
                        y_out[mask] += sub
                return y_out

            t1 = _stage(topology.x_nbr, n1, f4, m)
            t2 = _stage(topology.y_nbr, n2, t1, m)
            t3 = _stage(topology.z_nbr, n0, t2, m)
            acc += wm * t3

        out_s0 += out_scale * acc.reshape(n0, self.n_q)

    def apply_sparse_level(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        *,
        out_s0: np.ndarray | None = None,
        out_scale: float = 1.0,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply List-1 SOG operator on an arbitrary sparse same-level box set.

        :arg topology: Precomputed :class:`SparseSweepTopology` for the level.
        :arg f_s0: Source nodal densities of shape ``(n_s0, q^3)``.
        :arg out_s0: Optional output buffer ``(n_s0, q^3)`` accumulated in-place.
        :arg out_scale: Multiplicative scale factor applied to the result (e.g.
            ``(h_level / box_extent)**2`` for Laplace level reuse).
        :arg backend: ``"auto"``, ``"c"``, or ``"numpy"``.
        :returns: Target potentials of shape ``(n_s0, q^3)``.
        """
        f_c = np.ascontiguousarray(f_s0, dtype=np.float64)
        if f_c.shape != (topology.n_s0, self.n_q):
            raise ValueError(
                f"Expected f_s0 shape {(topology.n_s0, self.n_q)}, got {f_c.shape}"
            )
        if out_s0 is None:
            out_arr = np.zeros((topology.n_s0, self.n_q), dtype=np.float64)
        else:
            out_arr = out_s0
            if out_arr.shape != (topology.n_s0, self.n_q):
                raise ValueError(
                    f"Expected out_s0 shape {(topology.n_s0, self.n_q)}, "
                    f"got {out_arr.shape}"
                )
        if topology.n_s0 == 0:
            return out_arr

        clib = (
            _get_pareto_clib()
            if backend in ("auto", "c") and self.quad_order <= _MAX_C_Q
            else None
        )
        if backend == "c" and clib is None:
            raise RuntimeError(
                "Compiled C99 Pareto backend requested but unavailable"
            )

        t0 = time.perf_counter()
        if clib is not None:
            grp = self._group
            c0, c1, c2 = self.expansion.tail_moments
            u_buf = grp.u_flat if grp.u_flat.size else np.zeros(1, dtype=np.float64)
            v_buf = grp.v_flat if grp.v_flat.size else np.zeros(1, dtype=np.float64)
            d_buf = grp.d_flat if grp.d_flat.size else np.zeros(1, dtype=np.float64)
            rc = int(
                clib.pareto_sog_list1_apply_f64(
                    topology.n_s0,
                    topology.n_s1,
                    topology.n_s2,
                    self.quad_order,
                    _i32p(topology.x_nbr),
                    _i32p(topology.y_nbr),
                    _i32p(topology.z_nbr),
                    grp.n_terms,
                    _dp(grp.weights),
                    _dp(grp.e_blocks),
                    _dp(grp.o_blocks),
                    _i32p(grp.off_mode),
                    _i32p(grp.off_rank),
                    _i32p(grp.off_u_pos),
                    _i32p(grp.off_v_pos),
                    _i32p(grp.off_d_pos),
                    _dp(u_buf),
                    _dp(v_buf),
                    _dp(d_buf),
                    float(c0),
                    float(c1),
                    float(c2),
                    _dp(self._d2_e),
                    _dp(self._d2_o),
                    float(out_scale),
                    _dp(f_c),
                    _dp(out_arr),
                )
            )
            if rc != 0:
                raise RuntimeError(f"pareto_sog_list1_apply_f64 failed with rc={rc}")
            used = "c"
        else:
            self._apply_sparse_numpy(topology, f_c, out_arr, out_scale=out_scale)
            used = "numpy"
        dt = time.perf_counter() - t0
        flops = self.flop_report().total_flops_per_box * topology.n_s0
        self.last_timing = FastSOGList1Timing(
            setup_s=self.setup_time_s,
            apply_s=dt,
            total_flops=flops,
            attained_gflops=(flops / max(dt, 1.0e-12)) * 1.0e-9,
            backend_used=used,
        )
        return out_arr

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply the 27-box List-1 operator on a uniform ``(nx, ny, nz, q^3)`` grid.

        :arg f_grid: Nodal densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap boundary boxes periodically.
        :arg backend: ``"auto"``, ``"c"``, or ``"numpy"``.
        :returns: Target potentials of shape ``(nx, ny, nz, q^3)``.
        """
        arr = np.ascontiguousarray(f_grid, dtype=np.float64)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        nx, ny, nz, _ = arr.shape
        topo = build_uniform_sweep_topology(nx, ny, nz, periodic=periodic)
        out = self.apply_sparse_level(
            topo, arr.reshape(nx * ny * nz, self.n_q), backend=backend
        )
        return out.reshape(nx, ny, nz, self.n_q)

    def apply_cross_level(
        self,
        direction: Literal["c2f", "f2c"],
        tgt_leaf_ids: np.ndarray,
        group_starts: np.ndarray,
        pair_src_leaf: np.ndarray,
        pair_sx: np.ndarray,
        pair_sy: np.ndarray,
        pair_sz: np.ndarray,
        pair_scale: np.ndarray,
        f_leaves: np.ndarray,
        out_leaves: np.ndarray,
        *,
        backend: ParetoBackend = "auto",
    ) -> None:
        """Accumulate cross-level ``Delta ell = +/-1`` 1D separable SOG interactions.

        Uses zero stored 3D matrices — only the six ``q x q`` 1D shift tables
        for shifts ``(-1.25, -0.75, -0.25, +0.25, +0.75, +1.25)`` in coarser-box
        units.
        """
        n_grp = int(tgt_leaf_ids.size)
        if n_grp == 0 or self.n_terms == 0:
            return
        self._ensure_cross_level_tables()
        mats = self._cross_c2f_mats if direction == "c2f" else self._cross_f2c_mats
        act = self._cross_c2f_act if direction == "c2f" else self._cross_f2c_act
        assert mats is not None and act is not None

        clib = (
            _get_pareto_clib()
            if backend in ("auto", "c") and self.quad_order <= _MAX_C_Q
            else None
        )
        if clib is not None:
            rc = int(
                clib.pareto_sog_cross_level_apply_f64(
                    n_grp,
                    _i32p(tgt_leaf_ids),
                    _i32p(group_starts),
                    _i32p(pair_src_leaf),
                    _i32p(pair_sx),
                    _i32p(pair_sy),
                    _i32p(pair_sz),
                    _dp(pair_scale),
                    self.quad_order,
                    self.n_terms,
                    _dp(self.unit_expansion.real_weights),
                    _dp(mats),
                    _u8p(act),
                    _dp(f_leaves),
                    _dp(out_leaves),
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"pareto_sog_cross_level_apply_f64 failed: rc={rc}"
                )
            return

        # Pure-NumPy fallback
        q = self.quad_order
        w_unit = self.unit_expansion.real_weights
        for g in range(n_grp):
            tl = int(tgt_leaf_ids[g])
            ob = out_leaves[tl].reshape(q, q, q)
            for ip in range(int(group_starts[g]), int(group_starts[g + 1])):
                sl = int(pair_src_leaf[ip])
                sx, sy, sz = int(pair_sx[ip]), int(pair_sy[ip]), int(pair_sz[ip])
                sc = float(pair_scale[ip])
                fb = f_leaves[sl].reshape(q, q, q)
                for m in range(self.n_terms):
                    if not (act[sx, m] and act[sy, m] and act[sz, m]):
                        continue
                    t1 = np.einsum("ij,jkl->ikl", mats[sx, m], fb)
                    t2 = np.einsum("ij,kjl->kil", mats[sy, m], t1)
                    t3 = np.einsum("ij,klj->kli", mats[sz, m], t2)
                    ob += (sc * float(w_unit[m])) * t3


# ---------------------------------------------------------------------------
# 5. Pure-Host Uniform & 2:1-Graded Adaptive 3D Octree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossLevelPairGroup:
    """CSR-grouped cross-level ``Delta ell = +/-1`` leaf-pair list."""

    tgt_leaf_ids: np.ndarray  # (n_groups,) int32
    group_starts: np.ndarray  # (n_groups + 1,) int32
    pair_src_leaf: np.ndarray  # (n_pairs,) int32
    pair_sx: np.ndarray  # (n_pairs,) int32 shift index in 0..5
    pair_sy: np.ndarray  # (n_pairs,) int32
    pair_sz: np.ndarray  # (n_pairs,) int32
    pair_coarse_level: np.ndarray  # (n_pairs,) int32 (level of coarser box)

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.pair_src_leaf.size)


@dataclass(frozen=True)
class CSRPairGroup:
    """CSR-grouped generic target-to-source interaction list."""

    tgt_ids: np.ndarray  # (n_groups,) int32
    group_starts: np.ndarray  # (n_groups + 1,) int32
    src_ids: np.ndarray  # (n_pairs,) int32

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.src_ids.size)


class VolumeOctree3D:
    """Lightweight pure-host uniform and 2:1-graded adaptive 3D octree.

    Stores level-sorted boxes ``0 .. n_boxes - 1`` on a cubic domain
    ``[a, b]^3``, enforces exact 2:1 level balance across touching leaves,
    and constructs all interaction lists needed by :class:`FastSOGVolumeFMM`
    and :class:`FastNativeBoxDMK`.
    """

    def __init__(
        self,
        *,
        domain: tuple[float, float],
        box_level: np.ndarray,
        box_coords: np.ndarray,
        box_parent: np.ndarray,
        box_children: np.ndarray,
        box_is_leaf: np.ndarray,
    ) -> None:
        a_dom, b_dom = float(domain[0]), float(domain[1])
        self.domain: tuple[float, float] = (a_dom, b_dom)
        self.root_origin: np.ndarray = np.array(
            [a_dom, a_dom, a_dom], dtype=np.float64
        )
        self.root_extent: float = b_dom - a_dom

        self.box_level: np.ndarray = np.ascontiguousarray(box_level, dtype=np.int32)
        self.box_coords: np.ndarray = np.ascontiguousarray(
            box_coords, dtype=np.int64
        )
        self.box_parent: np.ndarray = np.ascontiguousarray(
            box_parent, dtype=np.int32
        )
        self.box_children: np.ndarray = np.ascontiguousarray(
            box_children, dtype=np.int32
        )
        self.box_is_leaf: np.ndarray = np.ascontiguousarray(
            box_is_leaf, dtype=np.int32
        )

        self.n_boxes: int = int(self.box_level.size)
        self.max_level: int = int(np.max(self.box_level)) if self.n_boxes > 0 else 0
        self.n_levels: int = self.max_level + 1

        # Level ranges (boxes are sorted by level)
        counts = np.bincount(self.box_level, minlength=self.n_levels)
        starts = np.zeros(self.n_levels + 1, dtype=np.int32)
        np.cumsum(counts, out=starts[1:])
        self.level_starts: np.ndarray = starts

        self.box_h: np.ndarray = np.ascontiguousarray(
            self.root_extent * (0.5 ** self.box_level.astype(np.float64)),
            dtype=np.float64,
        )
        self.box_centers: np.ndarray = np.ascontiguousarray(
            self.root_origin[None, :]
            + (self.box_coords.astype(np.float64) + 0.5) * self.box_h[:, None],
            dtype=np.float64,
        )

        self.leaf_box_ids: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.box_is_leaf == 1), dtype=np.int32
        )
        self.internal_box_ids: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.box_is_leaf == 0), dtype=np.int32
        )
        self.n_leaves: int = int(self.leaf_box_ids.size)
        self.n_internal: int = int(self.internal_box_ids.size)
        self.min_leaf_level: int = (
            int(np.min(self.box_level[self.leaf_box_ids]))
            if self.n_leaves > 0
            else 0
        )
        self.is_uniform: bool = (
            self.n_leaves > 0
            and self.min_leaf_level == self.max_level
            and self.n_leaves == (1 << self.max_level) ** 3
        )

        self.box_to_leaf: np.ndarray = np.full(self.n_boxes, -1, dtype=np.int32)
        self.box_to_leaf[self.leaf_box_ids] = np.arange(
            self.n_leaves, dtype=np.int32
        )
        self.box_to_internal: np.ndarray = np.full(self.n_boxes, -1, dtype=np.int32)
        self.box_to_internal[self.internal_box_ids] = np.arange(
            self.n_internal, dtype=np.int32
        )

        self.leaf_levels: np.ndarray = np.ascontiguousarray(
            self.box_level[self.leaf_box_ids], dtype=np.int32
        )
        self.leaf_coords: np.ndarray = np.ascontiguousarray(
            self.box_coords[self.leaf_box_ids], dtype=np.int64
        )
        self.leaf_centers: np.ndarray = np.ascontiguousarray(
            self.box_centers[self.leaf_box_ids], dtype=np.float64
        )
        self.leaf_h: np.ndarray = np.ascontiguousarray(
            self.box_h[self.leaf_box_ids], dtype=np.float64
        )

        # Lookup table per level: (ix, iy, iz) -> box_id
        self._level_lookup: list[dict[tuple[int, int, int], int]] = []
        for lev in range(self.n_levels):
            b0, b1 = int(self.level_starts[lev]), int(self.level_starts[lev + 1])
            lut: dict[tuple[int, int, int], int] = {}
            for bid in range(b0, b1):
                lut[
                    (
                        int(self.box_coords[bid, 0]),
                        int(self.box_coords[bid, 1]),
                        int(self.box_coords[bid, 2]),
                    )
                ] = bid
            self._level_lookup.append(lut)

        # Cached interaction structures (built lazily on first access)
        self._same_level_leaf_topos: (
            dict[int, tuple[np.ndarray, SparseSweepTopology]] | None
        ) = None
        self._all_box_level_topos: dict[int, SparseSweepTopology] | None = None
        self._cross_list1_c2f: CrossLevelPairGroup | None = None
        self._cross_list1_f2c: CrossLevelPairGroup | None = None
        self._cross_list34_c2f: CrossLevelPairGroup | None = None
        self._cross_list34_f2c: CrossLevelPairGroup | None = None
        self._list3_m2p: CSRPairGroup | None = None
        self._list4_p2l: CSRPairGroup | None = None
        self._list34_p2p: CSRPairGroup | None = None

    @classmethod
    def from_leaves(
        cls,
        leaf_levels: np.ndarray,
        leaf_coords: np.ndarray,
        *,
        domain: tuple[float, float] = (-1.0, 1.0),
        enforce_2to1: bool = True,
    ) -> VolumeOctree3D:
        """Construct a level-sorted :class:`VolumeOctree3D` from leaf specs.

        :arg leaf_levels: 1D integer array of leaf levels.
        :arg leaf_coords: 2D integer array ``(n_leaves, 3)`` of leaf integer
            coordinates ``(ix, iy, iz)`` at each leaf's level.
        :arg domain: Cubic domain bounds ``(a, b)``.
        :arg enforce_2to1: If ``True``, subdivide any coarse leaf violating
            2:1 level balance across touching faces, edges, or vertices.
        :returns: Complete level-sorted :class:`VolumeOctree3D`.
        """
        lv_arr = np.asarray(leaf_levels, dtype=np.int32)
        co_arr = np.asarray(leaf_coords, dtype=np.int64)
        leaf_set: set[tuple[int, int, int, int]] = {
            (int(lv_arr[i]), int(co_arr[i, 0]), int(co_arr[i, 1]), int(co_arr[i, 2]))
            for i in range(int(lv_arr.size))
        }

        if enforce_2to1:
            # Bottom-up 2:1 balance: if a leaf exists at level L, every
            # colleague of its parent (at level L-1) must exist (not be
            # covered by an ancestor leaf at level <= L-2).
            max_l = max(k[0] for k in leaf_set)
            # Track by level
            by_lev: dict[int, set[tuple[int, int, int]]] = {
                lv: set() for lv in range(max_l + 1)
            }
            for lv, ix, iy, iz in leaf_set:
                by_lev[lv].add((ix, iy, iz))

            # Collect all active boxes (leaves + ancestors) top-down / bottom-up
            changed = True
            while changed:
                changed = False
                for lv in range(max_l, 1, -1):
                    # Active boxes at lv include leaves at lv and parents of lv+1.
                    # For every leaf at lv, its parent has colleagues at lv-1.
                    # No ancestor at <= lv-2 of any colleague may be a leaf.
                    to_split: list[tuple[int, int, int, int]] = []
                    # Check all boxes at level lv (leaves at lv)
                    for ix, iy, iz in list(by_lev[lv]):
                        px, py, pz = ix >> 1, iy >> 1, iz >> 1
                        nb_p = 1 << (lv - 1)
                        for dx in (-1, 0, 1):
                            nx = px + dx
                            if nx < 0 or nx >= nb_p:
                                continue
                            for dy in (-1, 0, 1):
                                ny = py + dy
                                if ny < 0 or ny >= nb_p:
                                    continue
                                for dz in (-1, 0, 1):
                                    nz = pz + dz
                                    if nz < 0 or nz >= nb_p:
                                        continue
                                    # Check whether an ancestor <= lv-2 is a leaf
                                    ax, ay, az = nx >> 1, ny >> 1, nz >> 1
                                    for a_lv in range(lv - 2, -1, -1):
                                        if (ax, ay, az) in by_lev[a_lv]:
                                            to_split.append((a_lv, ax, ay, az))
                                            break
                                        ax >>= 1
                                        ay >>= 1
                                        az >>= 1
                    if to_split:
                        changed = True
                        for a_lv, ax, ay, az in set(to_split):
                            if (ax, ay, az) in by_lev[a_lv]:
                                by_lev[a_lv].remove((ax, ay, az))
                                for ox in (0, 1):
                                    for oy in (0, 1):
                                        for oz in (0, 1):
                                            by_lev[a_lv + 1].add(
                                                (
                                                    2 * ax + ox,
                                                    2 * ay + oy,
                                                    2 * az + oz,
                                                )
                                            )
            leaf_set = {
                (lv, ix, iy, iz) for lv, s in by_lev.items() for (ix, iy, iz) in s
            }

        # Build complete set of internal ancestors up to root (0, 0, 0, 0)
        max_l = max(k[0] for k in leaf_set)
        all_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(max_l + 1)
        ]
        leaf_only_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(max_l + 1)
        ]
        for lv, ix, iy, iz in leaf_set:
            leaf_only_by_lev[lv].add((ix, iy, iz))
            all_by_lev[lv].add((ix, iy, iz))
            cx, cy, cz = ix, iy, iz
            for ancestor_lv in range(lv - 1, -1, -1):
                cx >>= 1
                cy >>= 1
                cz >>= 1
                all_by_lev[ancestor_lv].add((cx, cy, cz))

        # Sort each level lexicographically for deterministic ordering
        levels_list: list[int] = []
        coords_list: list[tuple[int, int, int]] = []
        is_leaf_list: list[int] = []
        key_to_id: dict[tuple[int, int, int, int], int] = {}
        for lv in range(max_l + 1):
            for c in sorted(all_by_lev[lv]):
                bid = len(levels_list)
                key_to_id[(lv, c[0], c[1], c[2])] = bid
                levels_list.append(lv)
                coords_list.append(c)
                is_leaf_list.append(1 if c in leaf_only_by_lev[lv] else 0)

        n_boxes = len(levels_list)
        box_parent = np.full(n_boxes, -1, dtype=np.int32)
        box_children = np.full((n_boxes, 8), -1, dtype=np.int32)
        for bid in range(1, n_boxes):
            lv = levels_list[bid]
            ix, iy, iz = coords_list[bid]
            pid = key_to_id[(lv - 1, ix >> 1, iy >> 1, iz >> 1)]
            box_parent[bid] = pid
            oct_idx = ((ix & 1) << 2) | ((iy & 1) << 1) | (iz & 1)
            box_children[pid, oct_idx] = bid

        return cls(
            domain=domain,
            box_level=np.asarray(levels_list, dtype=np.int32),
            box_coords=np.asarray(coords_list, dtype=np.int64),
            box_parent=box_parent,
            box_children=box_children,
            box_is_leaf=np.asarray(is_leaf_list, dtype=np.int32),
        )

    @classmethod
    def uniform(
        cls, level: int, *, domain: tuple[float, float] = (-1.0, 1.0)
    ) -> VolumeOctree3D:
        """Build an exact uniform ``(2^level)^3`` octree."""
        lv = int(level)
        if lv < 0 or lv > 8:
            raise ValueError(f"Uniform level must be in [0, 8], got {level!r}")
        nb = 1 << lv
        ar = np.arange(nb, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        coords = np.column_stack((bx.ravel(), by.ravel(), bz.ravel()))
        levels = np.full(coords.shape[0], lv, dtype=np.int32)
        return cls.from_leaves(levels, coords, domain=domain, enforce_2to1=False)

    @classmethod
    def adaptive_from_function(
        cls,
        func: Callable[[np.ndarray], np.ndarray],
        quad_order: int,
        tol: float,
        *,
        domain: tuple[float, float] = (-1.0, 1.0),
        min_level: int = 1,
        max_level: int = 7,
        max_leaves: int = 8192,
    ) -> VolumeOctree3D:
        """Build a 2:1-balanced adaptive octree resolving *func* to *tol*.

        Evaluates *func* on each candidate leaf box's ``q^3`` Gauss--Legendre
        nodes, projects onto 1D Legendre polynomial modes along all 3 axes, and
        subdivides any box whose tail-mode polynomial error (weighted by the
        3D Laplace volume potential scaling ``h^2``) exceeds ``0.25 * tol``
        relative to the global source scale.
        """
        q = int(quad_order)
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        # Orthonormal 1D Legendre transform on [-1, 1]:
        # V_leg[k, j] = sqrt((2k + 1) / 2) * P_k(xi_j) * w_j
        v_leg = np.zeros((q, q), dtype=np.float64)
        p_prev = np.ones(q, dtype=np.float64)
        v_leg[0] = math.sqrt(0.5) * p_prev * w_raw
        if q > 1:
            p_curr = xi_raw.copy()
            v_leg[1] = math.sqrt(1.5) * p_curr * w_raw
            for k in range(2, q):
                p_next = ((2 * k - 1) * xi_raw * p_curr - (k - 1) * p_prev) / float(
                    k
                )
                v_leg[k] = math.sqrt(k + 0.5) * p_next * w_raw
                p_prev, p_curr = p_curr, p_next

        # Also check on 2x-finer child midpoints / high-order Legendre tail
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        unit_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))  # (q^3, 3)

        a_dom, b_dom = float(domain[0]), float(domain[1])
        root_ext = b_dom - a_dom
        nb0 = 1 << int(min_level)
        ar = np.arange(nb0, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        active: list[tuple[int, int, int, int]] = [
            (int(min_level), int(x), int(y), int(z))
            for x, y, z in zip(bx.ravel(), by.ravel(), bz.ravel(), strict=True)
        ]

        # Estimate global potential scale from initial grid and refine iteratively
        global_scale = 0.0
        tail_mask = np.zeros((q, q, q), dtype=bool)
        for ix in range(q):
            for iy in range(q):
                for iz in range(q):
                    if max(ix, iy, iz) == q - 1:
                        tail_mask[ix, iy, iz] = True

        # Check interpolation error at 8 sub-box centers as an extra safeguard
        sub_offsets = np.array(
            [
                (sx, sy, sz)
                for sx in (-0.25, 0.25)
                for sy in (-0.25, 0.25)
                for sz in (-0.25, 0.25)
            ],
            dtype=np.float64,
        )
        bw = barycentric_lagrange_weights(xi_u)
        interp_sub = evaluate_lagrange_basis_1d_all(
            xi_u, np.array([-0.25, 0.25], dtype=np.float64), weights=bw
        ).T  # (2, q)

        for _pass in range(int(max_level) - int(min_level) + 1):
            if not active:
                break
            n_act = len(active)
            lvs = np.array([a[0] for a in active], dtype=np.int32)
            cs = np.array([(a[1], a[2], a[3]) for a in active], dtype=np.int64)
            hs = root_ext * (0.5 ** lvs.astype(np.float64))
            ctrs = a_dom + (cs.astype(np.float64) + 0.5) * hs[:, None]
            pts = (
                ctrs[:, None, :] + hs[:, None, None] * unit_pts[None, :, :]
            ).reshape(-1, 3)
            f_vals = np.asarray(func(pts.T), dtype=np.float64).reshape(
                n_act, q, q, q
            )

            # Evaluate true values at 8 sub-box centers vs polynomial interpolant
            pts_sub = (
                ctrs[:, None, :] + hs[:, None, None] * sub_offsets[None, :, :]
            ).reshape(-1, 3)
            f_sub_true = np.asarray(func(pts_sub.T), dtype=np.float64).reshape(
                n_act, 2, 2, 2
            )
            f_sub_interp = np.einsum(
                "ai,bj,ck,nijk->nabc", interp_sub, interp_sub, interp_sub, f_vals
            )
            sub_err = np.max(np.abs(f_sub_true - f_sub_interp), axis=(1, 2, 3))

            # Top-degree Legendre tail norm (scaled by 1/sqrt(8) on [-1, 1]^3)
            c1 = np.einsum("ai,nijk->najk", v_leg, f_vals)
            c2 = np.einsum("bj,najk->nabk", v_leg, c1)
            coeffs = np.einsum("ck,nabk->nabc", v_leg, c2)
            tail_norm = np.sqrt(
                np.sum(coeffs[:, tail_mask] ** 2, axis=1)
            ) / math.sqrt(8.0)
            # Physical 3D Laplace potential scale ~ max_b (0.19 h_b^2 ||f_b||)
            box_max = np.max(np.abs(f_vals), axis=(1, 2, 3))
            pot_scale = float(np.max(0.2 * (hs * hs) * box_max))
            global_scale = max(global_scale, pot_scale, 1.0e-30)

            err_est = 0.2 * (hs * hs) * np.maximum(tail_norm, sub_err)
            thresh_scale = 0.15 if float(tol) >= 5.0e-4 else 1.0
            thresh = thresh_scale * float(tol) * global_scale

            next_active: list[tuple[int, int, int, int]] = []
            split_any = False
            for idx, item in enumerate(active):
                lv, ix, iy, iz = item
                if (
                    lv < int(max_level)
                    and err_est[idx] > thresh
                    and (len(next_active) + (n_act - idx) + 7) <= int(max_leaves)
                ):
                    split_any = True
                    for ox in (0, 1):
                        for oy in (0, 1):
                            for oz in (0, 1):
                                next_active.append(
                                    (lv + 1, 2 * ix + ox, 2 * iy + oy, 2 * iz + oz)
                                )
                else:
                    next_active.append(item)
            active = next_active
            if not split_any:
                break

        lvs_out = np.array([a[0] for a in active], dtype=np.int32)
        cs_out = np.array([(a[1], a[2], a[3]) for a in active], dtype=np.int64)
        return cls.from_leaves(lvs_out, cs_out, domain=domain, enforce_2to1=True)

    def leaf_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return leaf GL coordinates ``(3, N)`` and quadrature weights ``(N,)``."""
        q = int(quad_order)
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        w_u = 0.5 * w_raw
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        unit_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        unit_w = np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel()
        pts = (
            self.leaf_centers[:, None, :]
            + self.leaf_h[:, None, None] * unit_pts[None, :, :]
        )
        w = (self.leaf_h**3)[:, None] * unit_w[None, :]
        return (
            np.ascontiguousarray(pts.reshape(-1, 3).T, dtype=np.float64),
            np.ascontiguousarray(w.ravel(), dtype=np.float64),
        )

    def same_level_leaf_topologies(
        self,
    ) -> dict[int, tuple[np.ndarray, SparseSweepTopology]]:
        """Return ``{level: (leaf_ids, SparseSweepTopology)}`` per leaf level."""
        if self._same_level_leaf_topos is not None:
            return self._same_level_leaf_topos
        result: dict[int, tuple[np.ndarray, SparseSweepTopology]] = {}
        for lev in range(self.n_levels):
            mask = self.leaf_levels == lev
            if not np.any(mask):
                continue
            lids = np.ascontiguousarray(np.flatnonzero(mask), dtype=np.int32)
            nb = 1 << lev
            if lids.size == nb * nb * nb:
                topo = build_uniform_sweep_topology(nb, nb, nb, periodic=False)
            else:
                topo = build_sparse_sweep_topology(self.leaf_coords[lids])
            result[lev] = (lids, topo)
        self._same_level_leaf_topos = result
        return result

    def all_box_level_topologies(self) -> dict[int, SparseSweepTopology]:
        """Return ``{level: SparseSweepTopology}`` over ALL boxes at each level."""
        if self._all_box_level_topos is not None:
            return self._all_box_level_topos
        result: dict[int, SparseSweepTopology] = {}
        for lev in range(self.n_levels):
            b0, b1 = int(self.level_starts[lev]), int(self.level_starts[lev + 1])
            n_b = b1 - b0
            if n_b == 0:
                continue
            nb = 1 << lev
            if n_b == nb * nb * nb:
                result[lev] = build_uniform_sweep_topology(
                    nb, nb, nb, periodic=False
                )
            else:
                result[lev] = build_sparse_sweep_topology(self.box_coords[b0:b1])
        self._all_box_level_topos = result
        return result

    def _build_adaptive_lists(self, mac_rho: float = 0.36) -> None:
        """Build exact cross-level List-1 and MAC-safe adaptive List-3/List-4."""
        if self._cross_list1_c2f is not None:
            return

        c2f_l1: list[tuple[int, int, int, int, int, int]] = []
        f2c_l1: list[tuple[int, int, int, int, int, int]] = []
        c2f_l34: list[tuple[int, int, int, int, int, int]] = []
        f2c_l34: list[tuple[int, int, int, int, int, int]] = []
        m2p_pairs: list[tuple[int, int]] = []  # (tgt_leaf, src_box)
        p2l_pairs: list[tuple[int, int]] = []  # (tgt_box, src_leaf)
        p2p_pairs: list[tuple[int, int]] = []  # (tgt_leaf, src_leaf)

        def _min_dist_box_to_pt(
            b_ctr: np.ndarray, b_h: float, pt: np.ndarray
        ) -> float:
            half = 0.5 * b_h
            dx = max(0.0, abs(float(pt[0] - b_ctr[0])) - half)
            dy = max(0.0, abs(float(pt[1] - b_ctr[1])) - half)
            dz = max(0.0, abs(float(pt[2] - b_ctr[2])) - half)
            return math.sqrt(dx * dx + dy * dy + dz * dz)

        def _descend_list3(tgt_leaf: int, tgt_box: int, src_box: int) -> None:
            """Assign non-touching finer *src_box* -> coarse *tgt_leaf*."""
            r_s = 0.5 * math.sqrt(3.0) * float(self.box_h[src_box])
            d_min = _min_dist_box_to_pt(
                self.box_centers[tgt_box],
                float(self.box_h[tgt_box]),
                self.box_centers[src_box],
            )
            if d_min > 0.0 and (r_s / d_min) <= mac_rho:
                m2p_pairs.append((tgt_leaf, src_box))
                return
            if self.box_is_leaf[src_box] == 1:
                src_leaf = int(self.box_to_leaf[src_box])
                if int(self.box_level[src_box]) == int(self.box_level[tgt_box]) + 1:
                    h_c = float(self.box_h[tgt_box])
                    q4 = np.round(
                        4.0
                        * (self.box_centers[tgt_box] - self.box_centers[src_box])
                        / h_c
                    ).astype(int)
                    f2c_l34.append(
                        (
                            tgt_leaf,
                            src_leaf,
                            _SHIFT_Q4_TO_IDX[int(q4[0])],
                            _SHIFT_Q4_TO_IDX[int(q4[1])],
                            _SHIFT_Q4_TO_IDX[int(q4[2])],
                            int(self.box_level[tgt_box]),
                        )
                    )
                else:
                    p2p_pairs.append((tgt_leaf, src_leaf))
                return
            for ch in self.box_children[src_box]:
                if ch >= 0:
                    _descend_list3(tgt_leaf, tgt_box, int(ch))

        def _descend_list4(src_leaf: int, src_box: int, tgt_box: int) -> None:
            """Assign coarse *src_leaf* -> non-touching finer *tgt_box*."""
            r_t = 0.5 * math.sqrt(3.0) * float(self.box_h[tgt_box])
            d_min = _min_dist_box_to_pt(
                self.box_centers[src_box],
                float(self.box_h[src_box]),
                self.box_centers[tgt_box],
            )
            if d_min > 0.0 and (r_t / d_min) <= mac_rho:
                p2l_pairs.append((tgt_box, src_leaf))
                return
            if self.box_is_leaf[tgt_box] == 1:
                tgt_leaf = int(self.box_to_leaf[tgt_box])
                if int(self.box_level[tgt_box]) == int(self.box_level[src_box]) + 1:
                    h_c = float(self.box_h[src_box])
                    q4 = np.round(
                        4.0
                        * (self.box_centers[tgt_box] - self.box_centers[src_box])
                        / h_c
                    ).astype(int)
                    c2f_l34.append(
                        (
                            tgt_leaf,
                            src_leaf,
                            _SHIFT_Q4_TO_IDX[int(q4[0])],
                            _SHIFT_Q4_TO_IDX[int(q4[1])],
                            _SHIFT_Q4_TO_IDX[int(q4[2])],
                            int(self.box_level[src_box]),
                        )
                    )
                else:
                    p2p_pairs.append((tgt_leaf, src_leaf))
                return
            for ch in self.box_children[tgt_box]:
                if ch >= 0:
                    _descend_list4(src_leaf, src_box, int(ch))

        if not self.is_uniform:
            for c_leaf in range(self.n_leaves):
                c_box = int(self.leaf_box_ids[c_leaf])
                c_lev = int(self.box_level[c_box])
                if c_lev >= self.max_level:
                    continue
                cx, cy, cz = (
                    int(self.box_coords[c_box, 0]),
                    int(self.box_coords[c_box, 1]),
                    int(self.box_coords[c_box, 2]),
                )
                lut = self._level_lookup[c_lev]
                h_c = float(self.box_h[c_box])
                # Visit all 26 same-level colleagues of coarse leaf c_box
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            col_box = lut.get((cx + dx, cy + dy, cz + dz))
                            if col_box is None or self.box_is_leaf[col_box] == 1:
                                continue
                            # col_box is subdivided -> inspect children at c_lev + 1
                            for ch in self.box_children[col_box]:
                                if ch < 0:
                                    continue
                                ch_i = int(ch)
                                # Shift = (ctr_ch - ctr_c) / h_c
                                # in {-1.25, -0.75, -0.25, 0.25, 0.75, 1.25}
                                q4_c2f = np.round(
                                    4.0
                                    * (
                                        self.box_centers[ch_i]
                                        - self.box_centers[c_box]
                                    )
                                    / h_c
                                ).astype(int)
                                max_q4 = int(np.max(np.abs(q4_c2f)))
                                if max_q4 <= 3:
                                    # Touching cross-level List-1 pair
                                    # (2:1 balance guarantees ch_i is a leaf)
                                    ch_leaf = int(self.box_to_leaf[ch_i])
                                    if ch_leaf < 0:
                                        raise RuntimeError(
                                            "2:1 balance violated: touching "
                                            "child is not a leaf"
                                        )
                                    c2f_l1.append(
                                        (
                                            ch_leaf,
                                            c_leaf,
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                    f2c_l1.append(
                                        (
                                            c_leaf,
                                            ch_leaf,
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                elif self.box_is_leaf[ch_i] == 1:
                                    # Non-touching leaf child -> List-3 / List-4
                                    ch_leaf = int(self.box_to_leaf[ch_i])
                                    c2f_l34.append(
                                        (
                                            ch_leaf,
                                            c_leaf,
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                    f2c_l34.append(
                                        (
                                            c_leaf,
                                            ch_leaf,
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                else:
                                    _descend_list3(c_leaf, c_box, ch_i)
                                    _descend_list4(c_leaf, c_box, ch_i)

        def _pack_cross(
            rows: list[tuple[int, int, int, int, int, int]],
        ) -> CrossLevelPairGroup:
            if not rows:
                z = np.zeros(0, dtype=np.int32)
                return CrossLevelPairGroup(
                    z, np.zeros(1, dtype=np.int32), z, z, z, z, z
                )
            rows.sort(key=lambda r: r[0])
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs: list[int] = []
            sxs: list[int] = []
            sys_: list[int] = []
            szs: list[int] = []
            clevs: list[int] = []
            prev_t = -1
            for t, s, sx, sy, sz, cl in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
                sxs.append(sx)
                sys_.append(sy)
                szs.append(sz)
                clevs.append(cl)
            starts.append(len(srcs))
            return CrossLevelPairGroup(
                tgt_leaf_ids=np.ascontiguousarray(tgts, dtype=np.int32),
                group_starts=np.ascontiguousarray(starts, dtype=np.int32),
                pair_src_leaf=np.ascontiguousarray(srcs, dtype=np.int32),
                pair_sx=np.ascontiguousarray(sxs, dtype=np.int32),
                pair_sy=np.ascontiguousarray(sys_, dtype=np.int32),
                pair_sz=np.ascontiguousarray(szs, dtype=np.int32),
                pair_coarse_level=np.ascontiguousarray(clevs, dtype=np.int32),
            )

        def _pack_csr(rows: list[tuple[int, int]]) -> CSRPairGroup:
            if not rows:
                z = np.zeros(0, dtype=np.int32)
                return CSRPairGroup(z, np.zeros(1, dtype=np.int32), z)
            rows.sort(key=lambda r: r[0])
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs: list[int] = []
            prev_t = -1
            for t, s in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
            starts.append(len(srcs))
            return CSRPairGroup(
                tgt_ids=np.ascontiguousarray(tgts, dtype=np.int32),
                group_starts=np.ascontiguousarray(starts, dtype=np.int32),
                src_ids=np.ascontiguousarray(srcs, dtype=np.int32),
            )

        self._cross_list1_c2f = _pack_cross(c2f_l1)
        self._cross_list1_f2c = _pack_cross(f2c_l1)
        self._cross_list34_c2f = _pack_cross(c2f_l34)
        self._cross_list34_f2c = _pack_cross(f2c_l34)
        self._list3_m2p = _pack_csr(m2p_pairs)
        self._list4_p2l = _pack_csr(p2l_pairs)
        self._list34_p2p = _pack_csr(p2p_pairs)

    @property
    def cross_list1_c2f(self) -> CrossLevelPairGroup:
        """Touching coarse-to-fine List-1 pairs."""
        self._build_adaptive_lists()
        assert self._cross_list1_c2f is not None
        return self._cross_list1_c2f

    @property
    def cross_list1_f2c(self) -> CrossLevelPairGroup:
        """Touching fine-to-coarse List-1 pairs."""
        self._build_adaptive_lists()
        assert self._cross_list1_f2c is not None
        return self._cross_list1_f2c

    @property
    def cross_list34_c2f(self) -> CrossLevelPairGroup:
        """Leaf-to-leaf List-4 coarse-to-fine pairs (1D separable SOG)."""
        self._build_adaptive_lists()
        assert self._cross_list34_c2f is not None
        return self._cross_list34_c2f

    @property
    def cross_list34_f2c(self) -> CrossLevelPairGroup:
        """Leaf-to-leaf List-3 fine-to-coarse pairs (1D separable SOG)."""
        self._build_adaptive_lists()
        assert self._cross_list34_f2c is not None
        return self._cross_list34_f2c

    @property
    def list3_m2p(self) -> CSRPairGroup:
        """MAC-safe non-leaf List-3 M2P pairs."""
        self._build_adaptive_lists()
        assert self._list3_m2p is not None
        return self._list3_m2p

    @property
    def list4_p2l(self) -> CSRPairGroup:
        """MAC-safe non-leaf List-4 P2L pairs."""
        self._build_adaptive_lists()
        assert self._list4_p2l is not None
        return self._list4_p2l

    @property
    def list34_p2p(self) -> CSRPairGroup:
        """Smooth GL P2P fallback pairs (if any) for deep non-touching leaves."""
        self._build_adaptive_lists()
        assert self._list34_p2p is not None
        return self._list34_p2p


# ---------------------------------------------------------------------------
# 6. FastSOGVolumeFMM (Uniform & Adaptive Box Code with Zero-OOM List-3/4)
# ---------------------------------------------------------------------------


def _build_sparse_level_m2l_plan_safe(
    level: int,
    coords: np.ndarray,
    ops: Any,
    work_dtype: np.dtype[Any],
    *,
    use_merge_shift: bool = True,
) -> Any:
    """Build host 6-cone M2L plan supporting both shallow and deep adaptive levels.

    Delegates to ``volumential.fmm.fast_native_fmm._build_host_level_m2l_plan``
    for ``level <= 7`` and uses a sparse dictionary lookup for deeper levels.
    """
    from volumential.fmm.exp_m2l import canonical_list2_cone_tables
    from volumential.fmm.fast_native_fmm import (
        _build_host_level_m2l_plan,
        _HostDirectCone,
        _HostLevelM2LPlan,
    )

    nb = 1 << level
    if level <= 7:
        return _build_host_level_m2l_plan(
            level, coords, nb, ops, work_dtype, use_merge_shift=use_merge_shift
        )

    # Zero-OOM dictionary lookup for deep adaptive levels (level >= 8)
    n_lev = int(coords.shape[0])
    _, cone_lut, cid_lut = canonical_list2_cone_tables()
    lut: dict[tuple[int, int, int], int] = {
        (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2])): i
        for i in range(n_lev)
    }
    offsets_by_cone: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                offsets_by_cone[int(cone_lut[packed])].append(
                    (dx, dy, dz, int(cid_lut[packed]))
                )

    direct_cones: list[_HostDirectCone] = []
    n_total_pairs = 0
    for cone_id in range(6):
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        sboxes: list[int] = []
        cids: list[int] = []
        for ti in range(n_lev):
            tx, ty, tz = int(coords[ti, 0]), int(coords[ti, 1]), int(coords[ti, 2])
            tpx, tpy, tpz = tx >> 1, ty >> 1, tz >> 1
            for dx, dy, dz, cid in offsets_by_cone[cone_id]:
                sx, sy, sz = tx - dx, ty - dy, tz - dz
                if (
                    abs((sx >> 1) - tpx) <= 1
                    and abs((sy >> 1) - tpy) <= 1
                    and abs((sz >> 1) - tpz) <= 1
                ):
                    sid = lut.get((sx, sy, sz))
                    if sid is not None:
                        sboxes.append(sid)
                        cids.append(cid)
            starts[ti + 1] = len(sboxes)
        n_p = len(sboxes)
        n_total_pairs += n_p
        direct_cones.append(
            _HostDirectCone(
                starts_dev=starts,
                sbox_dev=np.ascontiguousarray(sboxes, dtype=np.int32),
                cid_dev=np.ascontiguousarray(cids, dtype=np.int32),
                n_pairs=n_p,
            )
        )

    return _HostLevelM2LPlan(
        level=level,
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        ops=ops,
        direct_cones=tuple(direct_cones),
        merge_z_pos=None,
        merge_z_neg=None,
        merge_y_pos=None,
        merge_y_neg=None,
        n_total_pairs=n_total_pairs,
    )


def _build_sparse_hierarchy_plan_safe(
    parent_level: int,
    parent_coords: np.ndarray,
    child_coords: np.ndarray,
    *,
    order: int,
    root_extent: float,
    kappa: float,
    work_dtype: np.dtype[Any],
    use_rsr: bool,
) -> Any:
    """Build pure-host M2M/L2L plan without dense ``nb_p^3`` tables past level 7."""
    from volumential.fmm.exp_m2l import (
        _sh_mode_parities,
        build_exp_rsr_m2m_operators,
        build_octant_m2m_matrix,
    )
    from volumential.fmm.fast_native_fmm import (
        _build_host_hierarchy_plan,
        _HostHierarchyPlan,
    )

    if parent_level <= 7:
        return _build_host_hierarchy_plan(
            parent_level,
            parent_coords,
            child_coords,
            order=order,
            root_extent=root_extent,
            kappa=kappa,
            work_dtype=work_dtype,
            use_rsr=use_rsr,
        )

    n_ch = int(child_coords.shape[0])
    n_p_tot = int(parent_coords.shape[0])
    if n_ch == 0 or n_p_tot == 0:
        return None
    dt = np.dtype(work_dtype)
    p_lut: dict[tuple[int, int, int], int] = {
        (
            int(parent_coords[i, 0]),
            int(parent_coords[i, 1]),
            int(parent_coords[i, 2]),
        ): i
        for i in range(n_p_tot)
    }
    child_parents = np.array(
        [
            p_lut[
                (
                    int(child_coords[i, 0]) >> 1,
                    int(child_coords[i, 1]) >> 1,
                    int(child_coords[i, 2]) >> 1,
                )
            ]
            for i in range(n_ch)
        ],
        dtype=np.int32,
    )
    child_octs = (
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(np.int32)
    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    c_local = np.arange(n_ch, dtype=np.int32)
    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = dt.type(1.0)
    b_child = float(root_extent) * (0.5 ** (parent_level + 1))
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
        child_level=parent_level + 1,
        n_parents=n_par,
        n_active_children=n_ch,
        child_ids_dev=c_ids,
        child_valid_dev=c_val,
        parent_local_ids_dev=np.ascontiguousarray(uniq_parents, dtype=np.int32),
        active_child_parent_dev=np.ascontiguousarray(inv_p, dtype=np.int32),
        active_child_oct_dev=np.ascontiguousarray(child_octs, dtype=np.int32),
        active_child_dst_dev=c_local,
        t_m2m_dev=t_m2m_h,
        t_l2l_val_dev=np.ascontiguousarray(t_l2l_val_h),
        t_l2l_row_dev=np.ascontiguousarray(t_l2l_row_h),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_ops,
    )


class FastSOGVolumeFMM:
    """Pareto-optimal uniform & adaptive 3D volume box code (Laplace & Yukawa).

    Combines:

    - **Near-field same-level List-1**: :class:`FastSOGList1Engine` (compiled
      C99 + OpenMP + AVX2/FMA 3-stage separable parity-folded SOG sweeps).
    - **Cross-level touching List-1 & leaf-to-leaf List-3/List-4**: zero-OOM
      1D separable SOG cross-level tables (KB storage, zero dense 3D matrices).
    - **Far-field List-2**: zero-JIT compiled C99+OpenMP 6-cone exponential
      M2L and :math:`O(p^3)` cyclic RSR M2M/L2L (reusing operator builders
      from :mod:`volumential.fmm.exp_m2l` and
      :mod:`volumential.fmm.fast_native_fmm`).
    - **Non-leaf adaptive List-3/List-4**: zero-storage compiled C99+OpenMP
      MAC-safe M2P/P2L and smooth Gauss--Legendre P2P.
    """

    def __init__(
        self,
        tree: VolumeOctree3D,
        *,
        quad_order: int,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        tol: float = 1.0e-9,
        order: int | None = None,
        use_merge_shift: bool = True,
        backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree: VolumeOctree3D = tree
        self.quad_order: int = int(quad_order)
        self.n_q: int = self.quad_order**3
        self.kernel: ParetoKernelKind = kernel
        self.kappa: float = float(kappa)
        self.tol: float = float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves: int = tree.n_leaves
        self.n_dof: int = self.n_leaves * self.n_q

        # Unit Gauss-Legendre nodes and weights on [-0.5, 0.5]^3
        xi_raw, w_raw = leggauss(self.quad_order)
        xi_u = 0.5 * xi_raw
        w_u = 0.5 * w_raw
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        self._unit_pts = np.ascontiguousarray(
            np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), dtype=np.float64
        )
        self._unit_w = np.ascontiguousarray(
            np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel(), dtype=np.float64
        )

        # 1. Build FastSOGList1Engine(s)
        need_cross = not tree.is_uniform
        self._sog_by_level: dict[int, FastSOGList1Engine] = {}
        self._same_topos = tree.same_level_leaf_topologies()
        if self.kernel == "laplace":
            # Scale-invariant: ONE unit-box SOG engine serves ALL levels!
            self._unit_sog = FastSOGList1Engine(
                self.quad_order,
                kernel="laplace",
                kappa=0.0,
                box_extent=1.0,
                tol=self.tol,
                cross_level=need_cross,
            )
            for lev in self._same_topos:
                self._sog_by_level[lev] = self._unit_sog
        else:
            self._unit_sog = None
            active_levels = set(self._same_topos.keys())
            if need_cross:
                for grp in (
                    tree.cross_list1_c2f,
                    tree.cross_list1_f2c,
                    tree.cross_list34_c2f,
                    tree.cross_list34_f2c,
                ):
                    if grp.n_pairs > 0:
                        active_levels.update(
                            int(x) for x in np.unique(grp.pair_coarse_level)
                        )
            for lev in sorted(active_levels):
                h_l = tree.root_extent * (0.5**lev)
                self._sog_by_level[lev] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_l,
                    tol=self.tol,
                    cross_level=need_cross,
                )

        # 2. Far-field ExpM2L hierarchy (only needed if tree.max_level >= 2)
        self._has_far: bool = tree.max_level >= 2
        self.order: int = 0
        self.n_sh: int = 0
        self._m2l_plans: dict[int, Any] = {}
        self._hier_plans: dict[int, Any] = {}
        self._p2m_mats: dict[int, np.ndarray] = {}
        self._l2p_mats_t: dict[int, np.ndarray] = {}
        self._scratch: Any = None
        self._wh_signs: np.ndarray = np.empty(0, dtype=np.float64)
        self._par_xor: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._a_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self._b_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self._sec_c: np.ndarray = np.empty(0, dtype=np.float64)
        self._sub_c: np.ndarray = np.empty(0, dtype=np.float64)

        if self._has_far:
            from volumential.fmm.exp_m2l import (
                eval_regular_solid_harmonics,
                select_exp_m2l_order,
            )
            from volumential.fmm.fast_native_fmm import _get_host_level_m2l_ops
            from volumential.fmm.pde_recurrence.recurrences import (
                laplace_3d_recurrence_tables,
            )

            max_kb = self.kappa * tree.root_extent * (0.5 ** min(2, tree.max_level))
            order_tol = (
                (0.01 * self.tol) if self.tol <= 1.0e-9 else (0.05 * self.tol)
            )
            base_p = select_exp_m2l_order(order_tol, kappa_b=max_kb)
            if self.tol <= 2.0e-9:
                base_p = max(base_p, 25)
            if self.tol <= 2.0e-10:
                base_p = max(base_p, 27)
            if not tree.is_uniform:
                # Ensure MAC rho <= 0.36 converges below tol for List-3/4 M2P/P2L
                mac_p = math.ceil(math.log(0.1 * self.tol) / math.log(0.36))
                base_p = max(base_p, min(mac_p, _MAX_C_SH_P))
            self.order = int(base_p if order is None else order)
            self.n_sh = (self.order + 1) ** 2
            work_dt = np.dtype(np.float64)
            m2l_tol = max(1.0e-13, 0.25 * self.tol)

            # Build per-level ExpM2L & O(p^3) RSR plans for levels 2..max_level
            for lev in range(2, tree.n_levels):
                b0 = int(tree.level_starts[lev])
                b1 = int(tree.level_starts[lev + 1])
                if b1 <= b0:
                    continue
                b_l = tree.root_extent * (0.5**lev)
                ops = _get_host_level_m2l_ops(
                    self.order, b_l, self.kappa, m2l_tol, work_dt
                )
                self._m2l_plans[lev] = _build_sparse_level_m2l_plan_safe(
                    lev,
                    tree.box_coords[b0:b1],
                    ops,
                    work_dt,
                    use_merge_shift=use_merge_shift,
                )

            for plev in range(2, tree.max_level):
                pb0 = int(tree.level_starts[plev])
                pb1 = int(tree.level_starts[plev + 1])
                cb0 = int(tree.level_starts[plev + 1])
                cb1 = int(tree.level_starts[plev + 2])
                if pb1 > pb0 and cb1 > cb0:
                    hp = _build_sparse_hierarchy_plan_safe(
                        plev,
                        tree.box_coords[pb0:pb1],
                        tree.box_coords[cb0:cb1],
                        order=self.order,
                        root_extent=tree.root_extent,
                        kappa=self.kappa,
                        work_dtype=work_dt,
                        use_rsr=True,
                    )
                    if hp is not None:
                        self._hier_plans[plev] = hp

            # P2M & L2P matrices (one shared unit matrix for Laplace!)
            if self.kernel == "laplace":
                p2m_u, l2p_u = _cached_unit_laplace_p2m_l2p(
                    self.order, self.quad_order
                )
                for lev in self._same_topos:
                    self._p2m_mats[lev] = p2m_u
                    self._l2p_mats_t[lev] = l2p_u
            else:
                for lev in self._same_topos:
                    h_l = tree.root_extent * (0.5**lev)
                    r_mat = eval_regular_solid_harmonics(
                        self.order,
                        self._unit_pts[:, 0],
                        self._unit_pts[:, 1],
                        self._unit_pts[:, 2],
                        kappa_b=self.kappa * h_l,
                    )
                    self._p2m_mats[lev] = np.ascontiguousarray(
                        ((h_l**3) * self._unit_w)[:, None] * r_mat,
                        dtype=np.float64,
                    )
                    self._l2p_mats_t[lev] = np.ascontiguousarray(
                        r_mat.T, dtype=np.float64
                    )

            if not tree.is_uniform:
                a_nm, b_nm, _, sec_c, sub_c = laplace_3d_recurrence_tables(
                    self.order
                )
                self._a_nm = np.ascontiguousarray(a_nm, dtype=np.float64)
                self._b_nm = np.ascontiguousarray(b_nm, dtype=np.float64)
                self._sec_c = np.ascontiguousarray(sec_c, dtype=np.float64)
                self._sub_c = np.ascontiguousarray(sub_c, dtype=np.float64)

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _apply_cross_group(
        self,
        direction: Literal["c2f", "f2c"],
        grp: CrossLevelPairGroup,
        f_leaves: np.ndarray,
        out_leaves: np.ndarray,
    ) -> int:
        """Apply a cross-level pair group via 1D separable SOG, returning FLOPs."""
        if grp.n_pairs == 0:
            return 0
        if self.kernel == "laplace":
            assert self._unit_sog is not None
            h_coarse = self.tree.root_extent * (
                0.5 ** grp.pair_coarse_level.astype(np.float64)
            )
            scales = np.ascontiguousarray(h_coarse * h_coarse, dtype=np.float64)
            self._unit_sog.apply_cross_level(
                direction,
                grp.tgt_leaf_ids,
                grp.group_starts,
                grp.pair_src_leaf,
                grp.pair_sx,
                grp.pair_sy,
                grp.pair_sz,
                scales,
                f_leaves,
                out_leaves,
                backend=self.backend,
            )
            return (
                grp.n_pairs
                * 6
                * (self.quad_order**4)
                * max(1, self._unit_sog.n_terms // 2)
            )

        # Yukawa: dispatch per distinct coarse level
        flops = 0
        for c_lev in np.unique(grp.pair_coarse_level):
            cl = int(c_lev)
            eng = self._sog_by_level[cl]
            h_c = self.tree.root_extent * (0.5**cl)
            # Filter pairs belonging to this coarse level
            rows: list[tuple[int, int, int, int, int]] = []
            for g in range(int(grp.tgt_leaf_ids.size)):
                tl = int(grp.tgt_leaf_ids[g])
                for ip in range(
                    int(grp.group_starts[g]), int(grp.group_starts[g + 1])
                ):
                    if int(grp.pair_coarse_level[ip]) == cl:
                        rows.append(
                            (
                                tl,
                                int(grp.pair_src_leaf[ip]),
                                int(grp.pair_sx[ip]),
                                int(grp.pair_sy[ip]),
                                int(grp.pair_sz[ip]),
                            )
                        )
            if not rows:
                continue
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs, sxs, sys_, szs = [], [], [], []
            prev_t = -1
            for t, s, sx, sy, sz in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
                sxs.append(sx)
                sys_.append(sy)
                szs.append(sz)
            starts.append(len(srcs))
            scales = np.full(len(srcs), h_c * h_c, dtype=np.float64)
            eng.apply_cross_level(
                direction,
                np.ascontiguousarray(tgts, dtype=np.int32),
                np.ascontiguousarray(starts, dtype=np.int32),
                np.ascontiguousarray(srcs, dtype=np.int32),
                np.ascontiguousarray(sxs, dtype=np.int32),
                np.ascontiguousarray(sys_, dtype=np.int32),
                np.ascontiguousarray(szs, dtype=np.int32),
                scales,
                f_leaves,
                out_leaves,
                backend=self.backend,
            )
            flops += len(srcs) * 6 * (self.quad_order**4) * max(1, eng.n_terms // 2)
        return flops

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*.

        :arg f_leaves: Nodal source values of shape ``(n_leaves, q^3)`` or
            flat ``(n_dof,)``.
        :returns: Volume potential matching the shape of *f_leaves*.
        """
        arr = np.asarray(f_leaves, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_2d = np.ascontiguousarray(
                arr.reshape(self.n_leaves, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.n_leaves, self.n_q):
            f_2d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_leaves shape {(self.n_leaves, self.n_q)} or "
                f"({self.n_dof},), got {arr.shape}"
            )

        t_tot0 = time.perf_counter()
        out = np.zeros((self.n_leaves, self.n_q), dtype=np.float64)
        counted_flops = 0

        # 1. Near-field same-level List-1 via FastSOGList1Engine
        t0 = time.perf_counter()
        for lev, (lids, topo) in self._same_topos.items():
            eng = self._sog_by_level[lev]
            h_l = self.tree.root_extent * (0.5**lev)
            out_scale = (h_l * h_l) if self.kernel == "laplace" else 1.0
            if lids.size == self.n_leaves:
                eng.apply_sparse_level(
                    topo, f_2d, out_s0=out, out_scale=out_scale, backend=self.backend
                )
            else:
                f_sub = np.ascontiguousarray(f_2d[lids], dtype=np.float64)
                u_sub = eng.apply_sparse_level(
                    topo, f_sub, out_scale=out_scale, backend=self.backend
                )
                out[lids] += u_sub
            counted_flops += eng.flop_report().total_flops_per_box * int(lids.size)
        t_near = time.perf_counter() - t0

        # 2. Cross-level List-1 & leaf-to-leaf List-3/List-4 (1D separable SOG)
        t0 = time.perf_counter()
        if not self.tree.is_uniform:
            counted_flops += self._apply_cross_group(
                "c2f", self.tree.cross_list1_c2f, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "f2c", self.tree.cross_list1_f2c, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "c2f", self.tree.cross_list34_c2f, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "f2c", self.tree.cross_list34_f2c, f_2d, out
            )
            if self.tree.list34_p2p.n_pairs > 0:
                clib = _get_pareto_clib()
                p2p = self.tree.list34_p2p
                if clib is not None and self.backend in ("auto", "c"):
                    clib.pareto_smooth_p2p_f64(
                        int(p2p.tgt_ids.size),
                        _i32p(p2p.tgt_ids),
                        _i32p(p2p.group_starts),
                        _i32p(p2p.src_ids),
                        self.n_q,
                        _dp(self._unit_pts),
                        _dp(self._unit_w),
                        _dp(self.tree.leaf_centers),
                        _dp(self.tree.leaf_h),
                        self.kappa,
                        _dp(f_2d),
                        _dp(out),
                    )
                else:
                    for g in range(int(p2p.tgt_ids.size)):
                        tl = int(p2p.tgt_ids[g])
                        t_pts = (
                            self.tree.leaf_centers[tl][None, :]
                            + self.tree.leaf_h[tl] * self._unit_pts
                        )
                        for ip in range(
                            int(p2p.group_starts[g]), int(p2p.group_starts[g + 1])
                        ):
                            sl = int(p2p.src_ids[ip])
                            s_pts = (
                                self.tree.leaf_centers[sl][None, :]
                                + self.tree.leaf_h[sl] * self._unit_pts
                            )
                            diff = t_pts[:, None, :] - s_pts[None, :, :]
                            r = np.sqrt(np.sum(diff * diff, axis=2))
                            g_k = (
                                (_INV_4PI / r)
                                if self.kappa == 0.0
                                else (_INV_4PI * np.exp(-self.kappa * r) / r)
                            )
                            w_s = (
                                (self.tree.leaf_h[sl] ** 3) * self._unit_w * f_2d[sl]
                            )
                            out[tl] += g_k @ w_s
                counted_flops += p2p.n_pairs * self.n_q * self.n_q * 12
        t_cross = time.perf_counter() - t0

        # 3. Far-field List-2 (+ non-leaf List-3 M2P & List-4 P2L)
        t0 = time.perf_counter()
        if self._has_far:
            clib = _get_pareto_clib() if self.backend in ("auto", "c") else None
            if self.backend == "c" and clib is None:
                raise RuntimeError(
                    "Compiled C99 Pareto backend requested but unavailable"
                )

            mpoles_all = np.zeros((self.tree.n_boxes, self.n_sh), dtype=np.float64)
            locals_all = np.zeros((self.tree.n_boxes, self.n_sh), dtype=np.float64)

            # 3a. P2M at every leaf level >= 2
            for lev, (lids, _) in self._same_topos.items():
                if lev < 2:
                    continue
                b_ids = self.tree.leaf_box_ids[lids]
                p2m_m = self._p2m_mats[lev]
                vol_scale = (
                    (self.tree.root_extent * (0.5**lev)) ** 3
                    if self.kernel == "laplace"
                    else 1.0
                )
                f_src = (
                    f_2d
                    if lids.size == self.n_leaves
                    else np.ascontiguousarray(f_2d[lids])
                )
                if clib is not None:
                    mp_sub = np.empty((int(lids.size), self.n_sh), dtype=np.float64)
                    clib.pareto_batched_matmul_f64(
                        int(lids.size),
                        self.n_sh,
                        self.n_q,
                        _dp(f_src),
                        _dp(p2m_m),
                        0,
                        _dp(mp_sub),
                    )
                    if vol_scale != 1.0:
                        mp_sub *= vol_scale
                    mpoles_all[b_ids] = mp_sub
                else:
                    mpoles_all[b_ids] = (f_src @ p2m_m) * vol_scale
                counted_flops += 2 * int(lids.size) * self.n_q * self.n_sh

            # 3b. Upward O(p^3) RSR M2M from max_level - 1 down to 2
            for plev in range(self.tree.max_level - 1, 1, -1):
                hp = self._hier_plans.get(plev)
                if hp is None:
                    continue
                pb0, pb1 = (
                    int(self.tree.level_starts[plev]),
                    int(self.tree.level_starts[plev + 1]),
                )
                cb0, cb1 = (
                    int(self.tree.level_starts[plev + 1]),
                    int(self.tree.level_starts[plev + 2]),
                )
                mp_p = np.ascontiguousarray(mpoles_all[pb0:pb1])
                mp_c = np.ascontiguousarray(mpoles_all[cb0:cb1])
                self._run_rsr_m2m(hp, mp_c, mp_p, clib)
                mpoles_all[pb0:pb1] = mp_p

            # 3c. List-2 zero-JIT 6-cone ExpM2L at levels 2..max_level
            for lev, plan in self._m2l_plans.items():
                b0, b1 = (
                    int(self.tree.level_starts[lev]),
                    int(self.tree.level_starts[lev + 1]),
                )
                mp_l = np.ascontiguousarray(mpoles_all[b0:b1])
                loc_l = np.zeros((b1 - b0, self.n_sh), dtype=np.float64)
                self._run_level_m2l(plan, mp_l, loc_l, clib)
                locals_all[b0:b1] += loc_l
                counted_flops += int(plan.n_total_pairs) * self.n_sh * 8

            # 3d. Non-leaf adaptive List-3 M2P & List-4 P2L (zero stored matrices!)
            if not self.tree.is_uniform:
                l3 = self.tree.list3_m2p
                if l3.n_pairs > 0:
                    if clib is not None:
                        clib.pareto_sh_m2p_f64(
                            int(l3.tgt_ids.size),
                            _i32p(l3.tgt_ids),
                            _i32p(l3.group_starts),
                            _i32p(l3.src_ids),
                            self.n_q,
                            _dp(self._unit_pts),
                            _dp(self.tree.leaf_centers),
                            _dp(self.tree.leaf_h),
                            _dp(self.tree.box_centers),
                            _dp(self.tree.box_h),
                            self.order,
                            self.kappa,
                            _dp(self._a_nm),
                            _dp(self._b_nm),
                            _dp(self._sec_c),
                            _dp(self._sub_c),
                            _dp(mpoles_all),
                            _dp(out),
                        )
                    else:
                        self._eval_m2p_numpy(l3, mpoles_all, out)
                    counted_flops += l3.n_pairs * self.n_q * self.n_sh * 4

                l4 = self.tree.list4_p2l
                if l4.n_pairs > 0:
                    if clib is not None:
                        clib.pareto_sh_p2l_f64(
                            int(l4.tgt_ids.size),
                            _i32p(l4.tgt_ids),
                            _i32p(l4.group_starts),
                            _i32p(l4.src_ids),
                            self.n_q,
                            _dp(self._unit_pts),
                            _dp(self._unit_w),
                            _dp(self.tree.leaf_centers),
                            _dp(self.tree.leaf_h),
                            _dp(self.tree.box_centers),
                            _dp(self.tree.box_h),
                            self.order,
                            self.kappa,
                            _dp(self._a_nm),
                            _dp(self._b_nm),
                            _dp(self._sec_c),
                            _dp(self._sub_c),
                            _dp(f_2d),
                            _dp(locals_all),
                        )
                    else:
                        self._eval_p2l_numpy(l4, f_2d, locals_all)
                    counted_flops += l4.n_pairs * self.n_q * self.n_sh * 4

            # 3e. Downward O(p^3) RSR L2L from 2 to max_level - 1
            for plev in range(2, self.tree.max_level):
                hp = self._hier_plans.get(plev)
                if hp is None:
                    continue
                pb0, pb1 = (
                    int(self.tree.level_starts[plev]),
                    int(self.tree.level_starts[plev + 1]),
                )
                cb0, cb1 = (
                    int(self.tree.level_starts[plev + 1]),
                    int(self.tree.level_starts[plev + 2]),
                )
                loc_p = np.ascontiguousarray(locals_all[pb0:pb1])
                loc_c = np.ascontiguousarray(locals_all[cb0:cb1])
                self._run_rsr_l2l(hp, loc_p, loc_c, clib)
                locals_all[cb0:cb1] = loc_c

            # 3f. L2P at every leaf level >= 2
            for lev, (lids, _) in self._same_topos.items():
                if lev < 2:
                    continue
                b_ids = self.tree.leaf_box_ids[lids]
                l2p_t = self._l2p_mats_t[lev]
                loc_sub = np.ascontiguousarray(locals_all[b_ids])
                if clib is not None and lids.size == self.n_leaves:
                    clib.pareto_batched_matmul_f64(
                        int(lids.size),
                        self.n_q,
                        self.n_sh,
                        _dp(loc_sub),
                        _dp(l2p_t),
                        1,
                        _dp(out),
                    )
                elif clib is not None:
                    u_sub = np.empty((int(lids.size), self.n_q), dtype=np.float64)
                    clib.pareto_batched_matmul_f64(
                        int(lids.size),
                        self.n_q,
                        self.n_sh,
                        _dp(loc_sub),
                        _dp(l2p_t),
                        0,
                        _dp(u_sub),
                    )
                    out[lids] += u_sub
                elif lids.size == self.n_leaves:
                    out += loc_sub @ l2p_t
                else:
                    out[lids] += loc_sub @ l2p_t
                counted_flops += 2 * int(lids.size) * self.n_q * self.n_sh
        t_far = time.perf_counter() - t0

        t_tot = time.perf_counter() - t_tot0
        self.last_timing = ParetoVolumeTiming(
            setup_s=self.setup_time_s,
            near_s=t_near,
            far_s=t_far,
            cross_level_s=t_cross,
            total_s=t_tot,
            counted_flops=counted_flops,
            attained_gflops=(counted_flops / max(t_tot, 1.0e-12)) * 1.0e-9,
            peak_rss_mb=_read_vmhwm_mb(),
            n_boxes=self.tree.n_boxes,
            n_leaves=self.n_leaves,
            n_dof=self.n_dof,
        )
        return out.reshape(orig_shape)

    def _run_rsr_m2m(
        self, hp: Any, mp_c: np.ndarray, mp_p: np.ndarray, clib: Any
    ) -> None:
        """Execute zero-JIT O(p^3) RSR M2M via compiled C99 or NumPy fallback."""
        if hp.n_parents == 0:
            return
        rsr = hp.rsr_ops
        if clib is not None and rsr.is_cyclic:
            clib.pareto_exp_rsr_cyclic_m2m_f64(
                int(hp.n_parents),
                int(rsr.n_sh),
                _dp(mp_c),
                _i32p(hp.child_ids_dev),
                _dp(hp.child_valid_dev),
                _i32p(hp.parent_local_ids_dev),
                _dp(np.ascontiguousarray(rsr.sz_sign, dtype=np.float64)),
                _i32p(np.ascontiguousarray(rsr.sz_par, dtype=np.int32)),
                _dp(np.ascontiguousarray(rsr.half_pow, dtype=np.float64)),
                _i32p(np.ascontiguousarray(rsr.tz_offs, dtype=np.int32)),
                _i32p(np.ascontiguousarray(rsr.tz_cols, dtype=np.int32)),
                _dp(np.ascontiguousarray(rsr.tz_vals, dtype=np.float64)),
                _i32p(np.ascontiguousarray(rsr.c_offs, dtype=np.int32)),
                _i32p(np.ascontiguousarray(rsr.c_cols, dtype=np.int32)),
                _dp(np.ascontiguousarray(rsr.c_vals, dtype=np.float64)),
                _dp(mp_p),
            )
            return
        from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

        apply_exp_rsr_m2m_numpy(
            rsr,
            mp_c,
            hp.child_ids_dev,
            hp.child_valid_dev,
            hp.parent_local_ids_dev,
            mp_p,
        )

    def _run_rsr_l2l(
        self, hp: Any, loc_p: np.ndarray, loc_c: np.ndarray, clib: Any
    ) -> None:
        """Execute zero-JIT O(p^3) RSR L2L via compiled C99 or NumPy fallback."""
        if hp.n_parents == 0 or hp.n_active_children == 0:
            return
        rsr = hp.rsr_ops
        if clib is not None and rsr.is_cyclic:
            clib.pareto_exp_rsr_cyclic_l2l_f64(
                int(hp.n_parents),
                int(rsr.n_sh),
                _dp(loc_p),
                _i32p(hp.parent_local_ids_dev),
                _i32p(hp.child_ids_dev),
                _dp(hp.child_valid_dev),
                _dp(np.ascontiguousarray(rsr.sz_sign, dtype=np.float64)),
                _dp(np.ascontiguousarray(rsr.half_pow, dtype=np.float64)),
                _i32p(np.ascontiguousarray(rsr.ct_offs, dtype=np.int32)),
                _i32p(np.ascontiguousarray(rsr.ct_cols, dtype=np.int32)),
                _dp(np.ascontiguousarray(rsr.ct_vals, dtype=np.float64)),
                _i32p(np.ascontiguousarray(rsr.tz_l2l_ev_offs, dtype=np.int32)),
                _i32p(np.ascontiguousarray(rsr.tz_l2l_ev_cols, dtype=np.int32)),
                _dp(np.ascontiguousarray(rsr.tz_l2l_ev_vals, dtype=np.float64)),
                _i32p(np.ascontiguousarray(rsr.tz_l2l_od_offs, dtype=np.int32)),
                _i32p(np.ascontiguousarray(rsr.tz_l2l_od_cols, dtype=np.int32)),
                _dp(np.ascontiguousarray(rsr.tz_l2l_od_vals, dtype=np.float64)),
                _dp(loc_c),
            )
            return
        from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

        apply_exp_rsr_l2l_numpy(
            rsr,
            loc_p,
            hp.parent_local_ids_dev,
            hp.active_child_parent_dev,
            hp.active_child_oct_dev,
            hp.active_child_dst_dev,
            loc_c,
        )

    def _run_level_m2l(
        self, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, clib: Any
    ) -> None:
        """Execute zero-JIT 6-cone ExpM2L via compiled C99+OpenMP or NumPy."""
        if plan.n_total_pairs == 0 or mp_lev.shape[0] == 0:
            return
        ops = plan.ops
        n_b = int(mp_lev.shape[0])
        n_sh = int(ops.n_sh)
        n_ch = int(ops.n_ch)
        n_lam = int(ops.n_lam)
        inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))

        if clib is None:
            self._run_level_m2l_numpy(plan, mp_lev, loc_lev)
            return

        k_ev = int(ops.rad_even_col_dev.shape[0])
        k_od = int(ops.rad_odd_col_dev.shape[0])
        n_ch_re = int(ops.ch_re_idx_dev.size)
        n_ch_im = int(ops.ch_im_idx_dev.size)
        rot_tmp = np.empty((n_b, n_sh), dtype=np.float64)
        loc_rot = np.empty((n_b, n_sh), dtype=np.float64)
        c_pos = np.empty((n_b, n_lam, n_ch), dtype=np.float64)
        c_neg = np.empty((n_b, n_lam, n_ch), dtype=np.float64)
        d_pos = np.empty((n_b, n_lam, n_ch), dtype=np.float64)
        d_neg = np.empty((n_b, n_lam, n_ch), dtype=np.float64)

        for ax in range(3):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            if ax == 0:
                mp_frame = mp_lev
            else:
                w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
                clib.pareto_exp_wigner_rot_f64(
                    n_b,
                    n_sh,
                    n_ch,
                    _dp(mp_lev),
                    _dp(w_fwd),
                    _i32p(ops.w_col_dev),
                    0,
                    _dp(rot_tmp),
                )
                mp_frame = rot_tmp

            clib.pareto_exp_m2e_rad_f64(
                n_b,
                n_sh,
                n_lam,
                n_ch,
                k_ev,
                k_od,
                _dp(mp_frame),
                _dp(ops.rad_even_val_dev),
                _i32p(ops.rad_even_col_dev),
                _dp(ops.rad_odd_val_dev),
                _i32p(ops.rad_odd_col_dev),
                _dp(c_pos),
                _dp(c_neg),
            )

            n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
            w_re = np.empty((n_b, n_exp_ax), dtype=np.float64)
            w_im = np.empty((n_b, n_exp_ax), dtype=np.float64)
            v_re = np.empty((n_b, n_exp_ax), dtype=np.float64)
            v_im = np.empty((n_b, n_exp_ax), dtype=np.float64)

            for cone_id, c_buf, d_buf, is_act in (
                (cone_pos, c_pos, d_pos, has_pos),
                (cone_neg, c_neg, d_neg, has_neg),
            ):
                if not is_act:
                    d_buf.fill(0.0)
                    continue
                clib.pareto_exp_m2e_az_f64(
                    n_b,
                    n_lam,
                    n_ch,
                    n_exp_ax,
                    n_ch_re,
                    n_ch_im,
                    _dp(c_buf),
                    _i32p(ops.ring_starts_dev[ax]),
                    _i32p(ops.ch_re_idx_dev),
                    _i32p(ops.ch_im_idx_dev),
                    _dp(ops.az_m2e_re_dev[ax]),
                    _dp(ops.az_m2e_im_dev[ax]),
                    _dp(w_re),
                    _dp(w_im),
                )
                ms_z = (
                    plan.merge_z_pos
                    if cone_id == 0
                    else (plan.merge_z_neg if cone_id == 1 else None)
                )
                ms_y = (
                    plan.merge_y_pos
                    if cone_id == 2
                    else (plan.merge_y_neg if cone_id == 3 else None)
                )
                if ms_z is not None:
                    u_re = np.empty((ms_z.n_src_slabs, n_exp_ax), dtype=np.float64)
                    u_im = np.empty((ms_z.n_src_slabs, n_exp_ax), dtype=np.float64)
                    q_re = np.empty((ms_z.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    q_im = np.empty((ms_z.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    clib.pareto_exp_e2e_merge_f64(
                        ms_z.n_src_slabs,
                        4,
                        n_exp_ax,
                        _dp(w_re),
                        _dp(w_im),
                        _i32p(ms_z.src_children_dev),
                        _dp(ms_z.src_valid_dev),
                        _dp(ms_z.merge_re_dev),
                        _dp(ms_z.merge_im_dev),
                        _dp(u_re),
                        _dp(u_im),
                    )
                    clib.pareto_exp_e2e_csr_f64(
                        ms_z.n_tgt_slabs,
                        n_exp_ax,
                        _dp(u_re),
                        _dp(u_im),
                        _dp(ms_z.slab_phi_re_dev),
                        _dp(ms_z.slab_phi_im_dev),
                        _i32p(ms_z.slab_starts_dev),
                        _i32p(ms_z.slab_sbox_dev),
                        _i32p(ms_z.slab_cid_dev),
                        _dp(q_re),
                        _dp(q_im),
                    )
                    clib.pareto_exp_e2e_split_z_f64(
                        n_b,
                        n_exp_ax,
                        _dp(q_re),
                        _dp(q_im),
                        _i32p(ms_z.tgt_slab0_dev),
                        _i32p(ms_z.tgt_slab1_dev),
                        _dp(ms_z.tgt_has1_dev),
                        _i32p(ms_z.tgt_use_decay0_dev),
                        _i32p(ms_z.tgt_xy_id_dev),
                        _dp(ms_z.decay_one_dev),
                        _dp(ms_z.split_xy_re_dev),
                        _dp(ms_z.split_xy_im_dev),
                        _dp(v_re),
                        _dp(v_im),
                    )
                elif ms_y is not None:
                    u_re = np.empty((ms_y.n_src_slabs, n_exp_ax), dtype=np.float64)
                    u_im = np.empty((ms_y.n_src_slabs, n_exp_ax), dtype=np.float64)
                    q_re = np.empty((ms_y.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    q_im = np.empty((ms_y.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    clib.pareto_exp_e2e_merge_f64(
                        ms_y.n_src_slabs,
                        2,
                        n_exp_ax,
                        _dp(w_re),
                        _dp(w_im),
                        _i32p(ms_y.src_children_dev),
                        _dp(ms_y.src_valid_dev),
                        _dp(ms_y.merge_re_dev),
                        _dp(ms_y.merge_im_dev),
                        _dp(u_re),
                        _dp(u_im),
                    )
                    clib.pareto_exp_e2e_csr_f64(
                        ms_y.n_tgt_slabs,
                        n_exp_ax,
                        _dp(u_re),
                        _dp(u_im),
                        _dp(ms_y.slab_phi_re_dev),
                        _dp(ms_y.slab_phi_im_dev),
                        _i32p(ms_y.slab_starts_dev),
                        _i32p(ms_y.slab_sbox_dev),
                        _i32p(ms_y.slab_cid_dev),
                        _dp(q_re),
                        _dp(q_im),
                    )
                    clib.pareto_exp_e2e_split_y_f64(
                        n_b,
                        n_exp_ax,
                        _dp(q_re),
                        _dp(q_im),
                        _i32p(ms_y.tgt_slab_dev),
                        _i32p(ms_y.tgt_x_id_dev),
                        _dp(ms_y.split_x_re_dev),
                        _dp(ms_y.split_x_im_dev),
                        _dp(v_re),
                        _dp(v_im),
                    )
                else:
                    csr_c = plan.direct_cones[cone_id]
                    clib.pareto_exp_e2e_csr_f64(
                        n_b,
                        n_exp_ax,
                        _dp(w_re),
                        _dp(w_im),
                        _dp(ops.shift_re_dev[cone_id]),
                        _dp(ops.shift_im_dev[cone_id]),
                        _i32p(csr_c.starts_dev),
                        _i32p(csr_c.sbox_dev),
                        _i32p(csr_c.cid_dev),
                        _dp(v_re),
                        _dp(v_im),
                    )
                clib.pareto_exp_e2l_az_f64(
                    n_b,
                    n_lam,
                    n_ch,
                    n_exp_ax,
                    _dp(v_re),
                    _dp(v_im),
                    _i32p(ops.ring_starts_dev[ax]),
                    _dp(ops.az_e2l_dev[ax]),
                    _i32p(ops.ch_is_imag_dev),
                    _dp(d_buf),
                )

            if ax == 0:
                clib.pareto_exp_e2l_rad_f64(
                    n_b,
                    n_lam,
                    n_ch,
                    n_sh,
                    _dp(d_pos),
                    _dp(d_neg),
                    _dp(ops.rad_e2l_val_dev),
                    _i32p(ops.sh_to_ch_dev),
                    _dp(ops.sh_z_par_dev),
                    inv_b,
                    1,
                    _dp(loc_lev),
                )
            else:
                clib.pareto_exp_e2l_rad_f64(
                    n_b,
                    n_lam,
                    n_ch,
                    n_sh,
                    _dp(d_pos),
                    _dp(d_neg),
                    _dp(ops.rad_e2l_val_dev),
                    _i32p(ops.sh_to_ch_dev),
                    _dp(ops.sh_z_par_dev),
                    inv_b,
                    0,
                    _dp(loc_rot),
                )
                w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
                clib.pareto_exp_wigner_rot_f64(
                    n_b,
                    n_sh,
                    n_ch,
                    _dp(loc_rot),
                    _dp(w_inv),
                    _i32p(ops.w_col_dev),
                    1,
                    _dp(loc_lev),
                )

    def _run_level_m2l_numpy(
        self, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for 6-cone ExpM2L (zero external JIT)."""
        ops = plan.ops
        n_b = int(mp_lev.shape[0])
        n_lam = int(ops.n_lam)
        n_ch = int(ops.n_ch)
        inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))
        for ax in range(3):
            cone_pos, cone_neg = 2 * ax, 2 * ax + 1
            has_pos = plan.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue
            if ax == 0:
                mp_f = mp_lev
            else:
                w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
                mp_f = np.sum(w_fwd[None, :, :] * mp_lev[:, ops.w_col_dev], axis=1)
            ev_s = np.einsum(
                "jrc,brc->bjc", ops.rad_even_val_dev, mp_f[:, ops.rad_even_col_dev]
            )
            od_s = np.einsum(
                "jrc,brc->bjc", ops.rad_odd_val_dev, mp_f[:, ops.rad_odd_col_dev]
            )
            c_pos = ev_s + od_s
            c_neg = ev_s - od_s
            d_pos = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
            d_neg = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
            n_exp = int(ops.rule.mode_counts_by_axis[ax])
            rs = ops.ring_starts_dev[ax]
            for cone_id, c_buf, d_buf, is_act in (
                (cone_pos, c_pos, d_pos, has_pos),
                (cone_neg, c_neg, d_neg, has_neg),
            ):
                if not is_act:
                    continue
                w_re = np.zeros((n_b, n_exp), dtype=np.float64)
                w_im = np.zeros((n_b, n_exp), dtype=np.float64)
                for j in range(n_lam):
                    m0, m1 = int(rs[j]), int(rs[j + 1])
                    w_re[:, m0:m1] = (
                        c_buf[:, j, ops.ch_re_idx_dev]
                        @ ops.az_m2e_re_dev[ax][:, m0:m1]
                    )
                    w_im[:, m0:m1] = (
                        c_buf[:, j, ops.ch_im_idx_dev]
                        @ ops.az_m2e_im_dev[ax][:, m0:m1]
                    )
                w_c = w_re + 1j * w_im
                csr_c = plan.direct_cones[cone_id]
                phi_c = ops.shift_re_dev[cone_id] + 1j * ops.shift_im_dev[cone_id]
                v_c = np.zeros((n_b, n_exp), dtype=np.complex128)
                for t in range(n_b):
                    j0, j1 = int(csr_c.starts_dev[t]), int(csr_c.starts_dev[t + 1])
                    if j1 > j0:
                        v_c[t] = np.sum(
                            w_c[csr_c.sbox_dev[j0:j1]] * phi_c[csr_c.cid_dev[j0:j1]],
                            axis=0,
                        )
                v_re, v_im = v_c.real, v_c.imag
                im_mask = ops.ch_is_imag_dev != 0
                for j in range(n_lam):
                    m0, m1 = int(rs[j]), int(rs[j + 1])
                    az_j = ops.az_e2l_dev[ax][m0:m1]
                    dr_r = v_re[:, m0:m1] @ az_j
                    dr_i = v_im[:, m0:m1] @ az_j
                    d_buf[:, j, :] = np.where(im_mask[None, :], dr_i, dr_r)
            comb = d_pos[:, :, ops.sh_to_ch_dev] + (
                ops.sh_z_par_dev[None, None, :] * d_neg[:, :, ops.sh_to_ch_dev]
            )
            loc_ax = inv_b * np.einsum("js,bjs->bs", ops.rad_e2l_val_dev, comb)
            if ax == 0:
                loc_lev += loc_ax
            else:
                w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
                loc_lev += np.sum(
                    w_inv[None, :, :] * loc_ax[:, ops.w_col_dev], axis=1
                )

    def _eval_irregular_sh_numpy(
        self, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, kappa_b: float
    ) -> np.ndarray:
        """Pure-NumPy irregular Schmidt solid harmonics matching C99 kernel."""
        from volumential.fmm.exp_m2l import (
            _scaled_spherical_kn_ratio,
            eval_real_spherical_harmonics,
        )

        s_mat, r = eval_real_spherical_harmonics(self.order, dx, dy, dz)
        inv_r = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
        out = s_mat.copy()
        rn1 = inv_r.copy()
        for n in range(self.order + 1):
            rad = (
                rn1 * _scaled_spherical_kn_ratio(n, kappa_b * r)
                if kappa_b > 0.0
                else rn1
            )
            out[..., n * n : (n + 1) ** 2] *= rad[..., None]
            rn1 = rn1 * inv_r
        return out

    def _eval_m2p_numpy(
        self, l3: CSRPairGroup, mpoles_all: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for adaptive List-3 M2P."""
        for g in range(int(l3.tgt_ids.size)):
            tl = int(l3.tgt_ids[g])
            t_pts = (
                self.tree.leaf_centers[tl][None, :]
                + self.tree.leaf_h[tl] * self._unit_pts
            )
            for ip in range(int(l3.group_starts[g]), int(l3.group_starts[g + 1])):
                sb = int(l3.src_ids[ip])
                sh = float(self.tree.box_h[sb])
                d = (t_pts - self.tree.box_centers[sb][None, :]) / sh
                o_sh = self._eval_irregular_sh_numpy(
                    d[:, 0], d[:, 1], d[:, 2], self.kappa * sh
                )
                out[tl] += (_INV_4PI / sh) * (o_sh @ mpoles_all[sb])

    def _eval_p2l_numpy(
        self, l4: CSRPairGroup, f_2d: np.ndarray, locals_all: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for adaptive List-4 P2L."""
        for g in range(int(l4.tgt_ids.size)):
            tb = int(l4.tgt_ids[g])
            th = float(self.tree.box_h[tb])
            for ip in range(int(l4.group_starts[g]), int(l4.group_starts[g + 1])):
                sl = int(l4.src_ids[ip])
                sh = float(self.tree.leaf_h[sl])
                s_pts = self.tree.leaf_centers[sl][None, :] + sh * self._unit_pts
                d = (s_pts - self.tree.box_centers[tb][None, :]) / th
                o_sh = self._eval_irregular_sh_numpy(
                    d[:, 0], d[:, 1], d[:, 2], self.kappa * th
                )
                qj = ((sh**3) * _INV_4PI / th) * self._unit_w * f_2d[sl]
                locals_all[tb] += qj @ o_sh


# ---------------------------------------------------------------------------
# 7. FastNativeBoxDMK (Compiled C99+OpenMP+AVX2+FMA 3D Box-DMK, Zero List-3/4)
# ---------------------------------------------------------------------------

_SQRT2: float = math.sqrt(2.0)
_INV_PI: float = 1.0 / math.pi
_INV_8PI: float = 1.0 / (8.0 * math.pi)
_INV_2PI_32: float = 1.0 / ((2.0 * math.pi) ** 1.5)
_DMK_GL32_X, _DMK_GL32_W = leggauss(32)
_DMK_CHEB_DEG: int = 24
_DMK_CHEB_THETA = (2.0 * np.arange(_DMK_CHEB_DEG, dtype=np.float64) + 1.0) * (
    math.pi / (2.0 * _DMK_CHEB_DEG)
)
_DMK_CHEB_X = np.cos(_DMK_CHEB_THETA)
_DMK_CHEB_COS_MAT_T = np.ascontiguousarray(
    np.cos(
        np.arange(_DMK_CHEB_DEG, dtype=np.float64)[:, None]
        * _DMK_CHEB_THETA[None, :]
    ).T
)


@dataclass(frozen=True)
class _ParetoDMKLevelSpec:
    """Fourier plane-wave and Gaussian-scale specification for one 3D DMK level."""

    level: int
    box_extent: float
    sigma_fine: float
    sigma_coarse: float
    n_pw: int
    k_max: float
    h_pw: float
    k_1d: np.ndarray
    w_1d: np.ndarray


@dataclass(frozen=True)
class _ParetoDMKPlanSpec:
    """Complete multilevel 3D DMK kernel-splitting plan across tree levels."""

    dim: int
    root_extent: float
    nlevels: int
    eps: float
    sigma_leaf: float
    sigma_root: float
    root_level: _ParetoDMKLevelSpec
    diff_levels: tuple[_ParetoDMKLevelSpec, ...]


def _pareto_root_window_params(
    sigma_root: float, r_trunc: float
) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth 3D root taper."""
    beta_est = r_trunc / (math.sqrt(3.0) * sigma_root)
    beta_win = min(max(beta_est + 0.5, 6.0), 9.0)
    s_win = sigma_root
    r_mid = r_trunc + beta_win * s_win
    r_support = r_mid + beta_win * s_win
    return r_mid, s_win, r_support


def _pareto_smooth_even_window(
    r: np.ndarray, r_mid: float, s_win: float
) -> np.ndarray:
    """Evaluate the cancellation-free even ``erfc`` taper window."""
    inv = 1.0 / (_SQRT2 * s_win)
    return 0.5 * (erfc((r - r_mid) * inv) - erfc((r + r_mid) * inv))


def _pareto_make_trapezoidal_grid(
    h_pw: float, k_target: float
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Construct a symmetric odd-length 1D trapezoidal Fourier grid."""
    m = max(1, math.ceil(k_target / h_pw))
    n_pw = 2 * m + 1
    k_1d = np.arange(-m, m + 1, dtype=np.float64) * h_pw
    w_1d = np.full(n_pw, h_pw, dtype=np.float64)
    k_max = float(m * h_pw)
    return n_pw, k_max, k_1d, w_1d


def _pareto_select_dmk_plan(
    root_extent: float, nlevels: int, eps: float
) -> _ParetoDMKPlanSpec:
    """Select 3D scalar DMK splitting scales and Fourier plane-wave grids."""
    root_ext = float(root_extent)
    if not math.isfinite(root_ext) or root_ext <= 0.0:
        raise ValueError(
            f"root_extent must be finite and positive, got {root_extent!r}"
        )
    eps_val = float(eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"eps must satisfy 0 < eps < 1, got {eps!r}")

    beta_x = _SQRT2 * float(erfcinv(0.2 * eps_val))
    beta_k = max(beta_x, 2.0)
    for _ in range(6):
        arg = (2.0 / (3.0 * beta_k * beta_k)) / (0.1 * eps_val)
        beta_k = math.sqrt(2.0 * math.log(max(arg, math.e)))

    sigma_root = root_ext / beta_x
    sigma_leaf = sigma_root / (2**nlevels)

    r_trunc = math.sqrt(3.0) * root_ext
    _, _, r_supp = _pareto_root_window_params(sigma_root, r_trunc)
    h_root = (2.0 * math.pi) / (root_ext + r_supp)
    n_pw_r, k_max_r, k_1d_r, w_1d_r = _pareto_make_trapezoidal_grid(
        h_root, beta_k / sigma_root
    )
    root_level = _ParetoDMKLevelSpec(
        level=-1,
        box_extent=root_ext,
        sigma_fine=sigma_root,
        sigma_coarse=math.inf,
        n_pw=n_pw_r,
        k_max=k_max_r,
        h_pw=h_root,
        k_1d=k_1d_r,
        w_1d=w_1d_r,
    )

    diff_list: list[_ParetoDMKLevelSpec] = []
    for lev in range(nlevels):
        b_lev = root_ext * (0.5**lev)
        sigma_coarse = sigma_root * (0.5**lev)
        sigma_fine = 0.5 * sigma_coarse
        h_pw = (2.0 * math.pi) / (3.0 * b_lev)
        n_pw, k_max, k_1d, w_1d = _pareto_make_trapezoidal_grid(
            h_pw, beta_k / sigma_fine
        )
        diff_list.append(
            _ParetoDMKLevelSpec(
                level=lev,
                box_extent=b_lev,
                sigma_fine=sigma_fine,
                sigma_coarse=sigma_coarse,
                n_pw=n_pw,
                k_max=k_max,
                h_pw=h_pw,
                k_1d=k_1d,
                w_1d=w_1d,
            )
        )

    return _ParetoDMKPlanSpec(
        dim=3,
        root_extent=root_ext,
        nlevels=nlevels,
        eps=eps_val,
        sigma_leaf=sigma_leaf,
        sigma_root=sigma_root,
        root_level=root_level,
        diff_levels=tuple(diff_list),
    )


def _pareto_laplace_diff_symbol(
    k2: np.ndarray, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate ``(exp(-sf^2 k^2 / 2) - exp(-sc^2 k^2 / 2)) / k^2`` stably."""
    ds2 = 0.5 * (sigma_coarse * sigma_coarse - sigma_fine * sigma_fine)
    u = ds2 * k2
    small = u < 1e-5
    u_safe = np.where(small, 1.0, u)
    ratio = np.where(
        small,
        1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)),
        -np.expm1(-u) / u_safe,
    )
    return ds2 * np.exp(-0.5 * sigma_fine * sigma_fine * k2) * ratio


def _pareto_laplace_smooth_radial_3d(r: np.ndarray, sigma: float) -> np.ndarray:
    """Evaluate 3D smooth Laplace kernel ``W_sigma(r)`` stably down to ``r = 0``."""
    xi = r / (_SQRT2 * sigma)
    small = xi < 1e-4
    r_safe = np.where(small, 1.0, r)
    xi2 = xi * xi
    return np.where(
        small,
        (_INV_2PI_32 / sigma) * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)),
        erf(xi) * (_INV_4PI / r_safe),
    )


def _pareto_yukawa_smooth_radial_3d(
    lam: float, r: np.ndarray, sigma: float
) -> np.ndarray:
    """Evaluate 3D smooth Yukawa kernel ``W_sigma(r)`` stably down to ``r = 0``."""
    x = r / (_SQRT2 * sigma)
    c = lam * sigma / _SQRT2
    small = x < 1e-2
    ec2 = math.exp(-c * c)
    two_inv_sqrt_pi = 2.0 / math.sqrt(math.pi)
    fp0 = ec2 * (two_inv_sqrt_pi - 2.0 * c * float(erfcx(c)))
    f3 = 4.0 * c * c * fp0 - 2.0 * two_inv_sqrt_pi * ec2
    f5 = 4.0 * c * c * f3 + 12.0 * two_inv_sqrt_pi * ec2
    x2 = x * x
    w_small = (_INV_4PI / (_SQRT2 * sigma)) * (
        fp0 + x2 * (f3 / 6.0 + x2 * (f5 / 120.0))
    )
    r_safe = np.where(small, 1.0, r)
    x_safe = np.where(small, 1.0, x)
    gauss_fac = np.exp(-(x_safe * x_safe + c * c))
    v_minus = c - x_safe
    pos = v_minus >= 0.0
    t_minus = np.where(
        pos,
        gauss_fac * erfcx(np.where(pos, v_minus, 0.0)),
        np.exp(-lam * r_safe) * erfc(np.where(pos, 0.0, v_minus)),
    )
    t_plus = gauss_fac * erfcx(c + x_safe)
    return np.where(small, w_small, (_INV_8PI / r_safe) * (t_minus - t_plus))


def _pareto_composite_gl_nodes(
    breakpoints: list[float], k_max: float, sigma_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite 32-point Gauss--Legendre radial quadrature nodes/weights."""
    pts_sorted = sorted(set(breakpoints))
    all_r: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    for a, b in itertools.pairwise(pts_sorted):
        length = b - a
        if length <= 0.0:
            continue
        n_osc = max(1, math.ceil(length * max(k_max, 1.0) / 20.0))
        n_scl = max(1, math.ceil(length / max(6.0 * sigma_scale, 1e-12)))
        n_sub = max(n_osc, min(n_scl, 64))
        edges = np.linspace(a, b, n_sub + 1)
        left, right = edges[:-1, None], edges[1:, None]
        mid = 0.5 * (right + left)
        half = 0.5 * (right - left)
        all_r.append((half * _DMK_GL32_X[None, :] + mid).ravel())
        all_w.append((half * _DMK_GL32_W[None, :]).ravel())
    return np.concatenate(all_r), np.concatenate(all_w)


def _pareto_chunked_sinc_transform(
    k_arr: np.ndarray, r_nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Evaluate 3D isotropic radial FT ``sinc(k * r / pi) @ weights`` in chunks."""
    out = np.empty(k_arr.size, dtype=weights.dtype)
    for start in range(0, k_arr.size, 1024):
        kc = k_arr[start : start + 1024, None] * r_nodes[None, :]
        out[start : start + 1024] = np.sinc(kc * _INV_PI) @ weights
    return out


def _pareto_eval_cheb_table(
    k_flat: np.ndarray, k_hi: float, edges: np.ndarray, coeffs: np.ndarray
) -> np.ndarray:
    """Evaluate a piecewise degree-24 Chebyshev table on ``k_flat`` via Clenshaw."""
    n_panels = coeffs.shape[0]
    dk = k_hi / n_panels
    p_idx = np.clip((k_flat / dk).astype(np.int64), 0, n_panels - 1)
    u = 2.0 * (k_flat - edges[p_idx]) / dk - 1.0
    two_u = 2.0 * u
    b1 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    b2 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    for idx in range(_DMK_CHEB_DEG - 1, 0, -1):
        b0 = coeffs[p_idx, idx] + two_u * b1 - b2
        b2 = b1
        b1 = b0
    return coeffs[p_idx, 0] + u * b1 - b2


def _pareto_root_k_bucket(k_hi: float, r_supp: float) -> tuple[int, float]:
    """Return quantized panel count and upper bound ``k_hi_cap`` for caching."""
    n_min = max(1, math.ceil(max(k_hi, 0.0) * r_supp / 6.0))
    if n_min <= 16:
        n_panels = 1 << (n_min - 1).bit_length()
    else:
        step = 1 << max(2, (n_min - 1).bit_length() - 2)
        n_panels = ((n_min + step - 1) // step) * step
    return n_panels, (6.0 * n_panels) / r_supp


@lru_cache(maxsize=128)
def _cached_pareto_root_radial_quad(
    kernel: ParetoKernelKind, kappa: float, sig: float, rt: float, n_panels: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build and cache 3D radial nodes and weighted integrand for the root kernel."""
    r_mid, s_win, r_supp = _pareto_root_window_params(sig, rt)
    k_hi_cap = (6.0 * n_panels) / r_supp
    breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
    r_nodes, w_nodes = _pareto_composite_gl_nodes(breaks, k_hi_cap, sig)
    eta = _pareto_smooth_even_window(r_nodes, r_mid, s_win)
    if kernel == "laplace":
        vals = _pareto_laplace_smooth_radial_3d(r_nodes, sig) * eta
    else:
        vals = _pareto_yukawa_smooth_radial_3d(kappa, r_nodes, sig) * eta
    weighted = (4.0 * math.pi) * w_nodes * (r_nodes * r_nodes) * vals
    return k_hi_cap, r_nodes, weighted


@lru_cache(maxsize=128)
def _cached_pareto_root_cheb_table(
    kernel: ParetoKernelKind, kappa: float, sig: float, rt: float, n_panels: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build and cache piecewise-Chebyshev 3D radial FT table for the root kernel."""
    k_hi_cap, r_nodes, weighted = _cached_pareto_root_radial_quad(
        kernel, kappa, sig, rt, n_panels
    )
    edges = np.linspace(0.0, k_hi_cap, n_panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    k_nodes = 0.5 * (b - a) * _DMK_CHEB_X[None, :] + 0.5 * (b + a)
    f_flat = _pareto_chunked_sinc_transform(k_nodes.ravel(), r_nodes, weighted)
    f_vals = f_flat.reshape(n_panels, _DMK_CHEB_DEG)
    coeffs = (2.0 / _DMK_CHEB_DEG) * (f_vals @ _DMK_CHEB_COS_MAT_T)
    coeffs[:, 0] *= 0.5
    return k_hi_cap, edges, coeffs


@lru_cache(maxsize=256)
def _cached_pareto_root_radial_direct(
    kernel: ParetoKernelKind,
    kappa: float,
    sig: float,
    rt: float,
    n_panels: int,
    u_k_bytes: bytes,
) -> np.ndarray:
    """Directly evaluate and cache 3D radial root FT on unique ``|k|`` nodes."""
    _, r_nodes, weighted = _cached_pareto_root_radial_quad(
        kernel, kappa, sig, rt, n_panels
    )
    u_k = np.frombuffer(u_k_bytes, dtype=np.float64)
    return _pareto_chunked_sinc_transform(u_k, r_nodes, weighted)


def _eval_pareto_root_fourier_3d(
    kernel: ParetoKernelKind,
    kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_root: float,
    r_trunc: float,
) -> np.ndarray:
    """Evaluate smoothly truncated 3D Laplace/Yukawa root Fourier symbol."""
    kx, ky, kz = k_grid
    kmag = np.sqrt(kx * kx + ky * ky + kz * kz)
    k_flat = kmag.ravel()
    if k_flat.size == 0:
        return np.empty(kmag.shape, dtype=np.float64)
    u_k, inv = np.unique(k_flat, return_inverse=True)
    _, _, r_supp = _pareto_root_window_params(sigma_root, r_trunc)
    n_panels, _ = _pareto_root_k_bucket(float(u_k[-1]), r_supp)
    if u_k.size <= min(384, n_panels * _DMK_CHEB_DEG):
        vals = _cached_pareto_root_radial_direct(
            kernel,
            kappa,
            sigma_root,
            r_trunc,
            n_panels,
            np.ascontiguousarray(u_k, dtype=np.float64).tobytes(),
        )
        return vals[inv].reshape(kmag.shape)
    k_hi_cap, edges, coeffs = _cached_pareto_root_cheb_table(
        kernel, kappa, sigma_root, r_trunc, n_panels
    )
    return _pareto_eval_cheb_table(u_k, k_hi_cap, edges, coeffs)[inv].reshape(
        kmag.shape
    )


def _eval_pareto_diff_fourier_3d(
    kernel: ParetoKernelKind,
    kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_fine: float,
    sigma_coarse: float,
) -> np.ndarray:
    """Evaluate 3D Laplace/Yukawa DMK difference Fourier symbol."""
    kx, ky, kz = k_grid
    k2 = kx * kx + ky * ky + kz * kz
    if kernel == "yukawa":
        k2 = k2 + kappa * kappa
    return _pareto_laplace_diff_symbol(k2, sigma_fine, sigma_coarse)


@lru_cache(maxsize=64)
def _cached_unit_laplace_p2m_l2p(
    order: int, quad_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cached unit-cube Laplace ``(p2m_u, l2p_u)`` matrices for ``(order, q)``."""
    from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

    xi_raw, w_raw = leggauss(int(quad_order))
    xi_u = 0.5 * xi_raw
    w_u = 0.5 * w_raw
    gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    uw = np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel()
    r_mat = eval_regular_solid_harmonics(
        int(order), pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
    )
    return (
        np.ascontiguousarray(uw[:, None] * r_mat, dtype=np.float64),
        np.ascontiguousarray(r_mat.T, dtype=np.float64),
    )


@lru_cache(maxsize=64)
def _select_dmk_proxy_order(
    k_max_times_b: float, sigma_fine_over_b: float, tol: float
) -> int:
    """Select smallest even GL proxy order ``P`` for kernel-weighted plane waves.

    Weights the Gauss--Legendre interpolation error of ``e^{i k x}`` on
    ``[-b/2, b/2]`` by the Gaussian Fourier damping ``exp(-0.5 * (sigma_f * k)^2)``
    of the DMK difference kernel, matching optimal prolate/Chebyshev proxy orders
    (``P = 14, 24, 34, 44, 50`` for ``tol = 1e-3..1e-10``).
    """
    kb_max = float(k_max_times_b)
    sf_b = float(sigma_fine_over_b)
    u_test = np.linspace(-1.0, 1.0, 65)
    kbs = np.linspace(0.0, kb_max, 25)[1:]
    damp = np.exp(-0.5 * (sf_b * kbs) ** 2)
    target = 0.3 * float(tol)
    for p_even in range(8, 74, 2):
        xi, _ = leggauss(p_even)
        bw = barycentric_lagrange_weights(xi)
        l_mat = evaluate_lagrange_basis_1d_all(xi, u_test, weights=bw).T
        worst = 0.0
        for kb, d_fac in zip(kbs, damp, strict=True):
            om = 0.5 * float(kb)
            ec = float(np.max(np.abs(l_mat @ np.cos(om * xi) - np.cos(om * u_test))))
            es = float(np.max(np.abs(l_mat @ np.sin(om * xi) - np.sin(om * u_test))))
            worst = max(worst, float(d_fac) * max(ec, es))
            if worst > target:
                break
        if worst <= target:
            return p_even
    return 72


@lru_cache(maxsize=64)
def _build_dmk_1d_transfer_mats(
    q: int, p_proxy: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached 1D GL proxy transfer matrices ``(den2pc, pc2pot, c2p0..p2c1)``.

    Uses exact dual-space quadrature adjoints so ``den2pc = pc2pot.T * diag(w_q)``
    and ``c2p = p2c.T``, preserving exact integral moments of every plane wave
    to degree ``P - 1``.
    """
    xi_q, _ = leggauss(q)
    xq = 0.5 * xi_q
    bw_q = barycentric_lagrange_weights(xq)
    xi_p, w_p = leggauss(p_proxy)
    xp = 0.5 * xi_p
    wp = 0.5 * w_p
    bw_p = barycentric_lagrange_weights(xp)

    # pc2pot: interpolate from proxy nodes xp to leaf GL nodes xq -> shape (q, P)
    pc2pot = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, xq, weights=bw_p).T, dtype=np.float64
    )
    # den2pc: exact polynomial interpolation q -> P weighted by GL weights wp.
    # Integrates f(y) * exp(-i k y) to < tol even for coarse leaves at high k*b.
    q2p = evaluate_lagrange_basis_1d_all(xq, xp, weights=bw_q).T  # (P, q)
    den2pc = np.ascontiguousarray(wp[:, None] * q2p, dtype=np.float64)

    # p2c_0: parent [-0.5, 0.5] -> left child [-0.5, 0.0] (nodes 0.5*xp - 0.25)
    p2c_0 = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, 0.5 * xp - 0.25, weights=bw_p).T,
        dtype=np.float64,
    )
    # p2c_1: parent [-0.5, 0.5] -> right child [0.0, 0.5] (nodes 0.5*xp + 0.25)
    p2c_1 = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, 0.5 * xp + 0.25, weights=bw_p).T,
        dtype=np.float64,
    )
    c2p_0 = np.ascontiguousarray(p2c_0.T, dtype=np.float64)
    c2p_1 = np.ascontiguousarray(p2c_1.T, dtype=np.float64)
    return den2pc, pc2pot, c2p_0, c2p_1, p2c_0, p2c_1


@lru_cache(maxsize=64)
def _build_dmk_sym_pw_mats(
    p_proxy: int, n_pw: int, h_pw_times_b: float
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Cached real parity-folded PW transforms and 1D colleague shift tables."""
    xi_p, _ = leggauss(p_proxy)
    xp_half = 0.5 * xi_p[: p_proxy // 2]  # (P/2,)
    m_half = n_pw // 2
    nh = m_half + 1
    k_half_b = np.arange(nh, dtype=np.float64) * float(h_pw_times_b)  # (nh,)
    k_full_b = np.arange(-m_half, m_half + 1, dtype=np.float64) * float(h_pw_times_b)

    ang = k_half_b[:, None] * xp_half[None, :]  # (nh, P/2)
    c_fwd = np.ascontiguousarray(np.cos(ang), dtype=np.float64)
    s_fwd = np.ascontiguousarray(np.sin(ang), dtype=np.float64)
    c_inv = np.ascontiguousarray(c_fwd.T, dtype=np.float64)
    s_inv = np.ascontiguousarray(s_fwd.T, dtype=np.float64)

    sh_full_re = np.ascontiguousarray(np.cos(k_full_b), dtype=np.float64)
    sh_full_im = np.ascontiguousarray(np.sin(k_full_b), dtype=np.float64)
    sh_half_re = np.ascontiguousarray(np.cos(k_half_b), dtype=np.float64)
    sh_half_im = np.ascontiguousarray(np.sin(k_half_b), dtype=np.float64)
    return (
        c_fwd,
        s_fwd,
        c_inv,
        s_inv,
        sh_full_re,
        sh_full_im,
        sh_half_re,
        sh_half_im,
    )


class FastNativeBoxDMK:
    """Compiled C99+OpenMP+AVX2+FMA 3D Box-DMK with cached ``< 50 ms`` setup.

    Implements true Dual-Space Multilevel Kernel-Splitting (DMK) on uniform
    and 2:1-graded adaptive 3D Gauss--Legendre octrees (``q = 4..16``, Laplace
    and Yukawa) with:

    - Zero List-3 and zero List-4 interactions (exact telescoping across all
      adaptive leaf levels).
    - Streaming leaf-proxy memory management (only internal boxes allocate
      ``P^3`` proxy arrays, keeping peak RSS well below ``500 MB`` even at
      ``tol = 1e-10``).
    - Real even/odd parity-folded half-spectrum 3D plane-wave transforms
      (``8x`` fewer FLOPs than naive complex 3D DFTs).
    - 3-stage separable 1D colleague plane-wave shifts.
    - :class:`FastSOGList1Engine` for all same-level and touching cross-level
      local residual Gaussians.
    """

    def __init__(
        self,
        tree: VolumeOctree3D,
        *,
        quad_order: int,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        tol: float = 1.0e-9,
        backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree: VolumeOctree3D = tree
        self.quad_order: int = int(quad_order)
        self.n_q: int = self.quad_order**3
        self.kernel: ParetoKernelKind = kernel
        self.kappa: float = float(kappa)
        self.tol: float = float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves: int = tree.n_leaves
        self.n_dof: int = self.n_leaves * self.n_q

        # Build DMK multilevel splitting schedule
        # Difference levels run 0 .. tree.max_level - 1 (n_diff = tree.max_level).
        # _pareto_select_dmk_plan applies a ~10x conservative safety margin;
        # calibrating eps_split = min(0.05, 10.0 * tol) keeps >= 5x margin
        # while trimming proxy_order and n_pw to the true Pareto frontier.
        if self.kernel == "yukawa" and (
            not math.isfinite(self.kappa) or self.kappa <= 0.0
        ):
            raise ValueError(
                f"Yukawa kernel requires finite kappa > 0, got {kappa!r}"
            )
        n_diff = max(0, tree.max_level)
        eps_split = min(0.05, 10.0 * self.tol)
        self.plan: _ParetoDMKPlanSpec = _pareto_select_dmk_plan(
            tree.root_extent, n_diff, eps=eps_split
        )

        # Select minimal even kernel-weighted proxy order P (14..50 for 1e-3..1e-10)
        p_root = _select_dmk_proxy_order(
            self.plan.root_level.k_max * self.plan.root_level.box_extent,
            self.plan.root_level.sigma_fine / self.plan.root_level.box_extent,
            self.tol,
        )
        if self.plan.diff_levels:
            d0 = self.plan.diff_levels[0]
            p_diff = _select_dmk_proxy_order(
                d0.k_max * d0.box_extent,
                d0.sigma_fine / d0.box_extent,
                self.tol,
            )
            self.proxy_order: int = max(p_root, p_diff)
        else:
            self.proxy_order = p_root
        self.n_p: int = self.proxy_order**3

        # Cached 1D proxy transfer matrices (shared across all levels!)
        (
            self._den2pc,
            self._pc2pot,
            self._c2p_0,
            self._c2p_1,
            self._p2c_0,
            self._p2c_1,
        ) = _build_dmk_1d_transfer_mats(self.quad_order, self.proxy_order)
        # Fused leaf<->parent 1D operators (5x faster upward/downward leaf passes!)
        self._leaf2p_0 = np.ascontiguousarray(
            self._c2p_0 @ self._den2pc, dtype=np.float64
        )
        self._leaf2p_1 = np.ascontiguousarray(
            self._c2p_1 @ self._den2pc, dtype=np.float64
        )
        self._p2leaf_0 = np.ascontiguousarray(
            self._pc2pot @ self._p2c_0, dtype=np.float64
        )
        self._p2leaf_1 = np.ascontiguousarray(
            self._pc2pot @ self._p2c_1, dtype=np.float64
        )

        def _make_fused_leaf_pw(
            pw_mats: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
            if (self.quad_order & 1) != 0:
                return None
            c_f, s_f, c_i, s_i = pw_mats[0], pw_mats[1], pw_mats[2], pw_mats[3]
            ph = self.proxy_order // 2
            qh = self.quad_order // 2
            d_ev = self._den2pc[:ph, :qh] + self._den2pc[ph:, :qh][::-1, :]
            d_od = self._den2pc[:ph, :qh] - self._den2pc[ph:, :qh][::-1, :]
            m_ev = self._pc2pot[:qh, :ph] + self._pc2pot[:qh, ph:][:, ::-1]
            m_od = self._pc2pot[:qh, :ph] - self._pc2pot[:qh, ph:][:, ::-1]
            return (
                np.ascontiguousarray(c_f @ d_ev, dtype=np.float64),
                np.ascontiguousarray(s_f @ d_od, dtype=np.float64),
                np.ascontiguousarray(m_ev @ c_i, dtype=np.float64),
                np.ascontiguousarray(m_od @ s_i, dtype=np.float64),
            )

        # Cached PW transforms and real half-spectrum kernel FT tables
        self._root_pw_mats = _build_dmk_sym_pw_mats(
            self.proxy_order,
            self.plan.root_level.n_pw,
            self.plan.root_level.h_pw * self.plan.root_level.box_extent,
        )
        self._root_leaf_pw = _make_fused_leaf_pw(self._root_pw_mats)
        self._root_kft = self._build_half_kft(
            self.plan.root_level.k_1d,
            self.plan.root_level.h_pw,
            is_root=True,
            sigma_fine=self.plan.root_level.sigma_fine,
            sigma_coarse=math.inf,
        )

        self._diff_pw_mats: list[Any] = []
        self._diff_leaf_pw: list[Any] = []
        self._diff_kft: list[np.ndarray] = []
        for dspec in self.plan.diff_levels:
            pm = _build_dmk_sym_pw_mats(
                self.proxy_order,
                dspec.n_pw,
                dspec.h_pw * dspec.box_extent,
            )
            self._diff_pw_mats.append(pm)
            self._diff_leaf_pw.append(_make_fused_leaf_pw(pm))
            self._diff_kft.append(
                self._build_half_kft(
                    dspec.k_1d,
                    dspec.h_pw,
                    is_root=False,
                    sigma_fine=dspec.sigma_fine,
                    sigma_coarse=dspec.sigma_coarse,
                )
            )

        # Prebuild level metadata for streaming upward/downward and PW passes
        self._level_box_is_leaf: list[np.ndarray] = []
        self._level_box_slot: list[np.ndarray] = []
        self._level_int_ranges: list[tuple[int, int]] = []
        self._parent_level_meta: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for lev in range(tree.n_levels):
            b0, b1 = int(tree.level_starts[lev]), int(tree.level_starts[lev + 1])
            isl = np.ascontiguousarray(tree.box_is_leaf[b0:b1], dtype=np.int32)
            slot = np.where(
                isl == 1,
                tree.box_to_leaf[b0:b1],
                tree.box_to_internal[b0:b1],
            ).astype(np.int32)
            self._level_box_is_leaf.append(isl)
            self._level_box_slot.append(np.ascontiguousarray(slot, dtype=np.int32))
            int_mask = isl == 0
            if np.any(int_mask):
                i_ids = tree.box_to_internal[b0:b1][int_mask]
                self._level_int_ranges.append((int(i_ids[0]), int(i_ids[-1]) + 1))
            else:
                self._level_int_ranges.append((0, 0))

            if lev < tree.max_level:
                # Internal boxes at this level
                int_mask = isl == 0
                if np.any(int_mask):
                    p_boxes = np.arange(b0, b1, dtype=np.int32)[int_mask]
                    p_int_ids = np.ascontiguousarray(
                        tree.box_to_internal[p_boxes], dtype=np.int32
                    )
                    n_p_lev = int(p_boxes.size)
                    ch_isl = np.full((n_p_lev, 8), -1, dtype=np.int32)
                    ch_slot = np.full((n_p_lev, 8), -1, dtype=np.int32)
                    for ip, pb in enumerate(p_boxes):
                        for oct_i in range(8):
                            cb = int(tree.box_children[pb, oct_i])
                            if cb >= 0:
                                if tree.box_is_leaf[cb] == 1:
                                    ch_isl[ip, oct_i] = 1
                                    ch_slot[ip, oct_i] = int(tree.box_to_leaf[cb])
                                else:
                                    ch_isl[ip, oct_i] = 0
                                    ch_slot[ip, oct_i] = int(
                                        tree.box_to_internal[cb]
                                    )
                    self._parent_level_meta[lev] = (p_int_ids, ch_isl, ch_slot)

        self._all_topos = tree.all_box_level_topologies()
        self._same_topos = tree.same_level_leaf_topologies()

        # Build local SOG engines for exact telescoping residual G_loc(sigma_loc):
        # - For leaves at level ell == max_level: residual sigma = sigma_{max_level}
        #   => sigma / b_ell = sigma_root / root_extent = 1 / beta_x.
        # - For leaves at level ell < max_level: they participated in diff level ell,
        #   so their residual sigma = sigma_{ell+1} = 0.5 * (b_ell / beta_x)!
        # - For cross-level touching pair (coarse ell, fine ell+1): both participated
        #   up to diff level ell, so residual sigma = 0.5 * (b_ell / beta_x)!
        self._sigma_ratio_finest: float = self.plan.sigma_root / tree.root_extent
        self._local_sog_finest: dict[int, FastSOGList1Engine] = {}
        self._local_sog_coarse: dict[int, FastSOGList1Engine] = {}
        need_cross = not tree.is_uniform

        if self.kernel == "laplace":
            exp_fin = _build_dmk_local_sog_expansion(
                self.quad_order, self._sigma_ratio_finest, 0.0, self.tol
            )
            self._unit_local_finest = FastSOGList1Engine(
                self.quad_order,
                kernel="laplace",
                kappa=0.0,
                box_extent=1.0,
                tol=self.tol,
                cross_level=False,
                custom_expansion=exp_fin,
            )
            self._local_sog_finest[tree.max_level] = self._unit_local_finest

            if need_cross:
                exp_crs = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    0.5 * self._sigma_ratio_finest,
                    0.0,
                    self.tol,
                    cross_level_margin=True,
                )
                self._unit_local_coarse: FastSOGList1Engine | None = (
                    FastSOGList1Engine(
                        self.quad_order,
                        kernel="laplace",
                        kappa=0.0,
                        box_extent=1.0,
                        tol=self.tol,
                        cross_level=True,
                        custom_expansion=exp_crs,
                    )
                )
                for lev in self._same_topos:
                    if lev < tree.max_level:
                        self._local_sog_coarse[lev] = self._unit_local_coarse
            else:
                self._unit_local_coarse = None
        else:
            self._unit_local_finest = None
            self._unit_local_coarse = None
            # Finest leaf level
            if tree.max_level in self._same_topos:
                h_max = tree.root_extent * (0.5**tree.max_level)
                exp_fin = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    self._sigma_ratio_finest,
                    self.kappa * h_max,
                    self.tol,
                )
                self._local_sog_finest[tree.max_level] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_max,
                    tol=self.tol,
                    cross_level=False,
                    custom_expansion=exp_fin,
                )
            # Coarser leaf levels and cross-level coarse levels
            coarse_levels = {lev for lev in self._same_topos if lev < tree.max_level}
            if need_cross:
                for grp in (tree.cross_list1_c2f, tree.cross_list1_f2c):
                    if grp.n_pairs > 0:
                        coarse_levels.update(
                            int(x) for x in np.unique(grp.pair_coarse_level)
                        )
            for lev in sorted(coarse_levels):
                h_l = tree.root_extent * (0.5**lev)
                exp_crs = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    0.5 * self._sigma_ratio_finest,
                    self.kappa * h_l,
                    self.tol,
                    cross_level_margin=True,
                )
                self._local_sog_coarse[lev] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_l,
                    tol=self.tol,
                    cross_level=True,
                    custom_expansion=exp_crs,
                )

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _build_half_kft(
        self,
        k_1d: np.ndarray,
        h_pw: float,
        *,
        is_root: bool,
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Build real half-spectrum ``(npw, npw, nh)`` kernel FT table."""
        n_pw = int(k_1d.size)
        m_half = n_pw // 2
        k_half = k_1d[m_half:]  # k_z >= 0, length nh
        kx, ky, kz = np.meshgrid(k_1d, k_1d, k_half, indexing="ij")
        if is_root:
            r_trunc = math.sqrt(3.0) * self.tree.root_extent
            hat = np.asarray(
                _eval_pareto_root_fourier_3d(
                    self.kernel, self.kappa, (kx, ky, kz), sigma_fine, r_trunc
                ),
                dtype=np.float64,
            )
        else:
            hat = np.asarray(
                _eval_pareto_diff_fourier_3d(
                    self.kernel, self.kappa, (kx, ky, kz), sigma_fine, sigma_coarse
                ),
                dtype=np.float64,
            )
        # Fold (h_pw / (2*pi))^3 weight and half-spectrum factor (1 at kz=0, 2 else)
        q_scale = (float(h_pw) / (2.0 * math.pi)) ** 3
        kft = hat * q_scale
        kft[:, :, 1:] *= 2.0
        return np.ascontiguousarray(kft, dtype=np.float64)

    def _run_pw_level_numpy(
        self,
        lev: int,
        topo: SparseSweepTopology,
        pw_mats: tuple[np.ndarray, ...],
        kft: np.ndarray,
        f_2d: np.ndarray,
        int_pc: np.ndarray,
        int_pp: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Pure-NumPy exact reference for one DMK plane-wave level."""
        _, _, _, _, sh_fr, sh_fi, sh_hr, sh_hi = pw_mats
        n_pw = int(sh_fr.size)
        nh = int(sh_hr.size)
        p_ord = self.proxy_order
        m_half = n_pw // 2
        # Build full complex 1D transform matrices (n_pw, P) and (nh, P)
        xi_p, _ = leggauss(p_ord)
        xp = 0.5 * xi_p
        # Reconstruct k*b from atan2 of shift? Use exact k_1d * b_lev!
        if lev == -1:
            k_1d_b = self.plan.root_level.k_1d * self.plan.root_level.box_extent
            b_lev = self.tree.root_extent
            isl = self._level_box_is_leaf[0]
            slot = self._level_box_slot[0]
        else:
            k_1d_b = (
                self.plan.diff_levels[lev].k_1d
                * self.plan.diff_levels[lev].box_extent
            )
            b_lev = self.tree.root_extent * (0.5**lev)
            isl = self._level_box_is_leaf[lev]
            slot = self._level_box_slot[lev]
        k_half_b = k_1d_b[m_half:]
        e_full = np.exp(-1j * np.outer(k_1d_b, xp))  # (npw, P)
        e_half = np.exp(-1j * np.outer(k_half_b, xp))  # (nh, P)
        e_full_inv = np.conj(e_full.T)  # (P, npw)
        e_half_inv = np.conj(e_half.T)  # (P, nh)

        sh_f = sh_fr + 1j * sh_fi
        sh_h = sh_hr + 1j * sh_hi

        n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
        pw0 = np.empty((n0, n_pw, n_pw, nh), dtype=np.complex128)
        for b in range(n0):
            if isl[b] == 1:
                fb = f_2d[int(slot[b])].reshape(
                    self.quad_order, self.quad_order, self.quad_order
                )
                pc = (b_lev**3) * np.einsum(
                    "ai,bj,ck,ijk->abc", self._den2pc, self._den2pc, self._den2pc, fb
                )
            else:
                pc = int_pc[int(slot[b])].reshape(p_ord, p_ord, p_ord)
            t1 = np.einsum("ai,ijk->ajk", e_full, pc)
            t2 = np.einsum("bj,ajk->abk", e_full, t1)
            pw0[b] = np.einsum("ck,abk->abc", e_half, t2)

        # 3-stage colleague shift
        pw1 = np.zeros((n1, n_pw, n_pw, nh), dtype=np.complex128)
        for b in range(n1):
            ip, is_, in_ = (
                int(topo.x_nbr[b, 0]),
                int(topo.x_nbr[b, 1]),
                int(topo.x_nbr[b, 2]),
            )
            if is_ >= 0:
                pw1[b] += pw0[is_]
            if ip >= 0:
                pw1[b] += sh_f[:, None, None] * pw0[ip]
            if in_ >= 0:
                pw1[b] += np.conj(sh_f)[:, None, None] * pw0[in_]

        pw2 = np.zeros((n2, n_pw, n_pw, nh), dtype=np.complex128)
        for b in range(n2):
            ip, is_, in_ = (
                int(topo.y_nbr[b, 0]),
                int(topo.y_nbr[b, 1]),
                int(topo.y_nbr[b, 2]),
            )
            if is_ >= 0:
                pw2[b] += pw1[is_]
            if ip >= 0:
                pw2[b] += sh_f[None, :, None] * pw1[ip]
            if in_ >= 0:
                pw2[b] += np.conj(sh_f)[None, :, None] * pw1[in_]

        for b in range(n0):
            ip, is_, in_ = (
                int(topo.z_nbr[b, 0]),
                int(topo.z_nbr[b, 1]),
                int(topo.z_nbr[b, 2]),
            )
            loc = np.zeros((n_pw, n_pw, nh), dtype=np.complex128)
            if is_ >= 0:
                loc += pw2[is_]
            if ip >= 0:
                loc += sh_h[None, None, :] * pw2[ip]
            if in_ >= 0:
                loc += np.conj(sh_h)[None, None, :] * pw2[in_]
            loc *= kft
            t1 = np.einsum("ia,abc->ibc", e_full_inv, loc)
            t2 = np.einsum("jb,ibc->ijc", e_full_inv, t1)
            pp = np.real(np.einsum("kc,ijc->ijk", e_half_inv, t2))
            if isl[b] == 1:
                u_l = np.einsum(
                    "ai,bj,ck,ijk->abc", self._pc2pot, self._pc2pot, self._pc2pot, pp
                )
                out[int(slot[b])] += u_l.ravel()
            else:
                int_pp[int(slot[b])] += pp.ravel()

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*.

        :arg f_leaves: Nodal source values of shape ``(n_leaves, q^3)`` or
            flat ``(n_dof,)``.
        :returns: Volume potential matching the shape of *f_leaves*.
        """
        arr = np.asarray(f_leaves, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_2d = np.ascontiguousarray(
                arr.reshape(self.n_leaves, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.n_leaves, self.n_q):
            f_2d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_leaves shape {(self.n_leaves, self.n_q)} or "
                f"({self.n_dof},), got {arr.shape}"
            )

        t_tot0 = time.perf_counter()
        out = np.zeros((self.n_leaves, self.n_q), dtype=np.float64)
        clib = _get_pareto_clib() if self.backend in ("auto", "c") else None
        if self.backend == "c" and clib is None:
            raise RuntimeError(
                "Compiled C99 Pareto backend requested but unavailable"
            )

        counted_flops = 0
        p_ord = self.proxy_order
        q = self.quad_order

        # 1. Far-field DMK: upward c2p -> root & diff PW passes -> downward p2c
        # Uses ONE shared internal proxy buffer (halving internal memory!)
        t_far0 = time.perf_counter()
        n_int = self.tree.n_internal
        int_buf = np.zeros((max(n_int, 1), self.n_p), dtype=np.float64)

        # 1a. Upward pass (streaming leaf den2pc + c2p into internal boxes)
        for plev in range(self.tree.max_level - 1, -1, -1):
            meta = self._parent_level_meta.get(plev)
            if meta is None:
                continue
            p_int_ids, ch_isl, ch_slot = meta
            leaf_vol = (self.tree.root_extent * (0.5 ** (plev + 1))) ** 3
            if clib is not None:
                rc = int(
                    clib.pareto_dmk_upward_level_f64(
                        int(p_int_ids.size),
                        _i32p(p_int_ids),
                        _i32p(ch_isl),
                        _i32p(ch_slot),
                        q,
                        p_ord,
                        leaf_vol,
                        _dp(self._leaf2p_0),
                        _dp(self._leaf2p_1),
                        _dp(self._c2p_0),
                        _dp(self._c2p_1),
                        _dp(f_2d),
                        _dp(int_buf),
                    )
                )
                if rc != 0:
                    raise RuntimeError(
                        f"pareto_dmk_upward_level_f64 failed: rc={rc}"
                    )
            else:
                for ip in range(int(p_int_ids.size)):
                    p_out = int_buf[int(p_int_ids[ip])].reshape(p_ord, p_ord, p_ord)
                    for oct_i in range(8):
                        kind = int(ch_isl[ip, oct_i])
                        if kind < 0:
                            continue
                        slot = int(ch_slot[ip, oct_i])
                        if kind == 1:
                            fb = f_2d[slot].reshape(q, q, q)
                            src_pc = leaf_vol * np.einsum(
                                "ai,bj,ck,ijk->abc",
                                self._den2pc,
                                self._den2pc,
                                self._den2pc,
                                fb,
                            )
                        else:
                            src_pc = int_buf[slot].reshape(p_ord, p_ord, p_ord)
                        mx = self._c2p_1 if (oct_i & 4) else self._c2p_0
                        my = self._c2p_1 if (oct_i & 2) else self._c2p_0
                        mz = self._c2p_1 if (oct_i & 1) else self._c2p_0
                        p_out += np.einsum("ai,bj,ck,ijk->abc", mx, my, mz, src_pc)
            n_ch_leaf = int(np.sum(ch_isl == 1))
            n_ch_int = int(np.sum(ch_isl == 0))
            counted_flops += (
                n_ch_leaf * 2 * (q**2 * p_ord * q + q * p_ord**2 * q + p_ord**3 * q)
            )
            counted_flops += n_ch_int * 6 * (p_ord**4)

        null_dp = ctypes.POINTER(ctypes.c_double)()

        # 1b. Root-level PW pass (G_root(sigma_root) on root box 0)
        root_topo = self._all_topos[0]
        i0_0, i1_0 = self._level_int_ranges[0]
        pc_lev0 = (
            np.ascontiguousarray(int_buf[i0_0:i1_0].copy())
            if i1_0 > i0_0
            else np.zeros((1, self.n_p), dtype=np.float64)
        )
        if i1_0 > i0_0:
            int_buf[i0_0:i1_0] = 0.0
        if clib is not None:
            c_f, s_f, c_i, s_i, sfr, sfi, shr, shi = self._root_pw_mats
            lf = self._root_leaf_pw
            rc = int(
                clib.pareto_dmk_pw_level_pass_f64(
                    root_topo.n_s0,
                    root_topo.n_s1,
                    root_topo.n_s2,
                    _i32p(self._level_box_is_leaf[0]),
                    _i32p(self._level_box_slot[0]),
                    i0_0,
                    _i32p(root_topo.x_nbr),
                    _i32p(root_topo.y_nbr),
                    _i32p(root_topo.z_nbr),
                    q,
                    p_ord,
                    self.plan.root_level.n_pw,
                    self.tree.root_extent**3,
                    _dp(self._den2pc),
                    _dp(self._pc2pot),
                    _dp(c_f),
                    _dp(s_f),
                    _dp(c_i),
                    _dp(s_i),
                    _dp(lf[0]) if lf is not None else null_dp,
                    _dp(lf[1]) if lf is not None else null_dp,
                    _dp(lf[2]) if lf is not None else null_dp,
                    _dp(lf[3]) if lf is not None else null_dp,
                    _dp(sfr),
                    _dp(sfi),
                    _dp(shr),
                    _dp(shi),
                    _dp(self._root_kft),
                    _dp(f_2d),
                    _dp(pc_lev0),
                    _dp(int_buf),
                    _dp(out),
                )
            )
            if rc != 0:
                raise RuntimeError(
                    f"pareto_dmk_pw_level_pass_f64 (root) failed: rc={rc}"
                )
        else:
            self._run_pw_level_numpy(
                -1,
                root_topo,
                self._root_pw_mats,
                self._root_kft,
                f_2d,
                pc_lev0,
                int_buf,
                out,
            )
        npw_r = self.plan.root_level.n_pw
        counted_flops += 2 * (
            p_ord**3 * npw_r + p_ord**2 * npw_r**2 + p_ord * npw_r**3
        )

        # 1c. Difference-level PW passes (levels 0 .. max_level - 1)
        for lev, dspec in enumerate(self.plan.diff_levels):
            topo = self._all_topos[lev]
            leaf_vol = (self.tree.root_extent * (0.5**lev)) ** 3
            i0_l, i1_l = self._level_int_ranges[lev]
            if lev == 0:
                pc_lev = pc_lev0
            else:
                pc_lev = (
                    np.ascontiguousarray(int_buf[i0_l:i1_l].copy())
                    if i1_l > i0_l
                    else np.zeros((1, self.n_p), dtype=np.float64)
                )
                if i1_l > i0_l:
                    int_buf[i0_l:i1_l] = 0.0
            if clib is not None:
                c_f, s_f, c_i, s_i, sfr, sfi, shr, shi = self._diff_pw_mats[lev]
                lf = self._diff_leaf_pw[lev]
                rc = int(
                    clib.pareto_dmk_pw_level_pass_f64(
                        topo.n_s0,
                        topo.n_s1,
                        topo.n_s2,
                        _i32p(self._level_box_is_leaf[lev]),
                        _i32p(self._level_box_slot[lev]),
                        i0_l,
                        _i32p(topo.x_nbr),
                        _i32p(topo.y_nbr),
                        _i32p(topo.z_nbr),
                        q,
                        p_ord,
                        dspec.n_pw,
                        leaf_vol,
                        _dp(self._den2pc),
                        _dp(self._pc2pot),
                        _dp(c_f),
                        _dp(s_f),
                        _dp(c_i),
                        _dp(s_i),
                        _dp(lf[0]) if lf is not None else null_dp,
                        _dp(lf[1]) if lf is not None else null_dp,
                        _dp(lf[2]) if lf is not None else null_dp,
                        _dp(lf[3]) if lf is not None else null_dp,
                        _dp(sfr),
                        _dp(sfi),
                        _dp(shr),
                        _dp(shi),
                        _dp(self._diff_kft[lev]),
                        _dp(f_2d),
                        _dp(pc_lev),
                        _dp(int_buf),
                        _dp(out),
                    )
                )
                if rc != 0:
                    raise RuntimeError(
                        f"pareto_dmk_pw_level_pass_f64 (lev {lev}) failed: rc={rc}"
                    )
            else:
                # Reconstruct full-index view for NumPy reference
                pc_full = np.zeros_like(int_buf)
                if i1_l > i0_l:
                    pc_full[i0_l:i1_l] = pc_lev
                self._run_pw_level_numpy(
                    lev,
                    topo,
                    self._diff_pw_mats[lev],
                    self._diff_kft[lev],
                    f_2d,
                    pc_full,
                    int_buf,
                    out,
                )
            npw_d = dspec.n_pw
            n_l_lev = int(np.sum(self._level_box_is_leaf[lev] == 1))
            n_i_lev = topo.n_s0 - n_l_lev
            counted_flops += (
                n_i_lev
                * 2
                * (p_ord**3 * npw_d + p_ord**2 * npw_d**2 + p_ord * npw_d**3)
            )
            counted_flops += (
                n_l_lev * 2 * (q**3 * npw_d + q**2 * npw_d**2 + q * npw_d**3)
            )
            counted_flops += topo.n_s0 * 18 * (npw_d * npw_d * ((npw_d + 1) // 2))

        # 1d. Downward pass (p2c + streaming leaf pc2pot)
        for plev in range(self.tree.max_level):
            meta = self._parent_level_meta.get(plev)
            if meta is None:
                continue
            p_int_ids, ch_isl, ch_slot = meta
            if clib is not None:
                rc = int(
                    clib.pareto_dmk_downward_level_f64(
                        int(p_int_ids.size),
                        _i32p(p_int_ids),
                        _i32p(ch_isl),
                        _i32p(ch_slot),
                        q,
                        p_ord,
                        _dp(self._p2leaf_0),
                        _dp(self._p2leaf_1),
                        _dp(self._p2c_0),
                        _dp(self._p2c_1),
                        _dp(int_buf),
                        _dp(out),
                    )
                )
                if rc != 0:
                    raise RuntimeError(
                        f"pareto_dmk_downward_level_f64 failed: rc={rc}"
                    )
            else:
                for ip in range(int(p_int_ids.size)):
                    p_in = int_buf[int(p_int_ids[ip])].reshape(p_ord, p_ord, p_ord)
                    for oct_i in range(8):
                        kind = int(ch_isl[ip, oct_i])
                        if kind < 0:
                            continue
                        slot = int(ch_slot[ip, oct_i])
                        mx = self._p2c_1 if (oct_i & 4) else self._p2c_0
                        my = self._p2c_1 if (oct_i & 2) else self._p2c_0
                        mz = self._p2c_1 if (oct_i & 1) else self._p2c_0
                        ch_pp = np.einsum("ai,bj,ck,ijk->abc", mx, my, mz, p_in)
                        if kind == 1:
                            u_l = np.einsum(
                                "ai,bj,ck,ijk->abc",
                                self._pc2pot,
                                self._pc2pot,
                                self._pc2pot,
                                ch_pp,
                            )
                            out[slot] += u_l.ravel()
                        else:
                            int_buf[slot] += ch_pp.ravel()
            n_ch_leaf = int(np.sum(ch_isl == 1))
            n_ch_int = int(np.sum(ch_isl == 0))
            counted_flops += (
                n_ch_leaf
                * 2
                * (p_ord**2 * q * p_ord + p_ord * q**2 * p_ord + q**3 * p_ord)
            )
            counted_flops += n_ch_int * 6 * (p_ord**4)
        t_far = time.perf_counter() - t_far0

        # 2. Local List-1 residual (same-level via FastSOGList1Engine)
        t_near0 = time.perf_counter()
        for lev, (lids, topo) in self._same_topos.items():
            eng = (
                self._local_sog_finest[lev]
                if lev == self.tree.max_level
                else self._local_sog_coarse[lev]
            )
            h_l = self.tree.root_extent * (0.5**lev)
            out_scale = (h_l * h_l) if self.kernel == "laplace" else 1.0
            if lids.size == self.n_leaves:
                eng.apply_sparse_level(
                    topo, f_2d, out_s0=out, out_scale=out_scale, backend=self.backend
                )
            else:
                f_sub = np.ascontiguousarray(f_2d[lids], dtype=np.float64)
                u_sub = eng.apply_sparse_level(
                    topo, f_sub, out_scale=out_scale, backend=self.backend
                )
                out[lids] += u_sub
            counted_flops += eng.flop_report().total_flops_per_box * int(lids.size)
        t_near = time.perf_counter() - t_near0

        # 3. Touching cross-level List-1 residual (ZERO List-3, ZERO List-4!)
        t_cross0 = time.perf_counter()
        if not self.tree.is_uniform:
            cross_groups: tuple[
                tuple[Literal["c2f", "f2c"], CrossLevelPairGroup], ...
            ] = (
                ("c2f", self.tree.cross_list1_c2f),
                ("f2c", self.tree.cross_list1_f2c),
            )
            for direction, grp in cross_groups:
                if grp.n_pairs == 0:
                    continue
                if self.kernel == "laplace":
                    assert self._unit_local_coarse is not None
                    h_c = self.tree.root_extent * (
                        0.5 ** grp.pair_coarse_level.astype(np.float64)
                    )
                    scales = np.ascontiguousarray(h_c * h_c, dtype=np.float64)
                    self._unit_local_coarse.apply_cross_level(
                        direction,
                        grp.tgt_leaf_ids,
                        grp.group_starts,
                        grp.pair_src_leaf,
                        grp.pair_sx,
                        grp.pair_sy,
                        grp.pair_sz,
                        scales,
                        f_2d,
                        out,
                        backend=self.backend,
                    )
                    counted_flops += (
                        grp.n_pairs
                        * 6
                        * (q**4)
                        * max(1, self._unit_local_coarse.n_terms // 2)
                    )
                else:
                    for c_lev in np.unique(grp.pair_coarse_level):
                        cl = int(c_lev)
                        eng = self._local_sog_coarse[cl]
                        h_c = self.tree.root_extent * (0.5**cl)
                        rows: list[tuple[int, int, int, int, int]] = []
                        for g in range(int(grp.tgt_leaf_ids.size)):
                            tl = int(grp.tgt_leaf_ids[g])
                            for ip in range(
                                int(grp.group_starts[g]),
                                int(grp.group_starts[g + 1]),
                            ):
                                if int(grp.pair_coarse_level[ip]) == cl:
                                    rows.append(
                                        (
                                            tl,
                                            int(grp.pair_src_leaf[ip]),
                                            int(grp.pair_sx[ip]),
                                            int(grp.pair_sy[ip]),
                                            int(grp.pair_sz[ip]),
                                        )
                                    )
                        if not rows:
                            continue
                        tgts: list[int] = []
                        starts: list[int] = [0]
                        srcs, sxs, sys_, szs = [], [], [], []
                        prev_t = -1
                        for t, s, sx, sy, sz in rows:
                            if t != prev_t:
                                if prev_t >= 0:
                                    starts.append(len(srcs))
                                tgts.append(t)
                                prev_t = t
                            srcs.append(s)
                            sxs.append(sx)
                            sys_.append(sy)
                            szs.append(sz)
                        starts.append(len(srcs))
                        scales = np.full(len(srcs), h_c * h_c, dtype=np.float64)
                        eng.apply_cross_level(
                            direction,
                            np.ascontiguousarray(tgts, dtype=np.int32),
                            np.ascontiguousarray(starts, dtype=np.int32),
                            np.ascontiguousarray(srcs, dtype=np.int32),
                            np.ascontiguousarray(sxs, dtype=np.int32),
                            np.ascontiguousarray(sys_, dtype=np.int32),
                            np.ascontiguousarray(szs, dtype=np.int32),
                            scales,
                            f_2d,
                            out,
                            backend=self.backend,
                        )
                        counted_flops += (
                            len(srcs) * 6 * (q**4) * max(1, eng.n_terms // 2)
                        )
        t_cross = time.perf_counter() - t_cross0

        t_tot = time.perf_counter() - t_tot0
        self.last_timing = ParetoVolumeTiming(
            setup_s=self.setup_time_s,
            near_s=t_near,
            far_s=t_far,
            cross_level_s=t_cross,
            total_s=t_tot,
            counted_flops=counted_flops,
            attained_gflops=(counted_flops / max(t_tot, 1.0e-12)) * 1.0e-9,
            peak_rss_mb=_read_vmhwm_mb(),
            n_boxes=self.tree.n_boxes,
            n_leaves=self.n_leaves,
            n_dof=self.n_dof,
        )
        return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 8. Exact Analytical Gaussian Volume Potentials & Pareto Config Selector
# ---------------------------------------------------------------------------


def eval_gaussian_laplace_potential_3d(
    pts_3xn: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact 3D free-space Laplace ``(f, u)`` for a sum of Gaussians.

    For each component :math:`f_k(x) = w_k e^{-\\alpha_k |x - c_k|^2}`, the
    exact free-space volume potential :math:`u_k(x) = \\int_{\\mathbb{R}^3}
    f_k(y) / (4\\pi |x - y|) \\, dy` is

    .. math::

        u_k(x) = w_k \\frac{\\sqrt{\\pi}}{4 \\alpha_k^{3/2}}
                 \\frac{\\operatorname{erf}(\\sqrt{\\alpha_k}\\, r_k)}{r_k},
        \\qquad u_k(c_k) = \\frac{w_k}{2 \\alpha_k},

    computed stably near :math:`r_k = 0` via the exact Taylor series.

    :arg pts_3xn: Evaluation coordinates of shape ``(3, N)``.
    :arg centers: Gaussian centers of shape ``(K, 3)``.
    :arg alphas: Positive Gaussian exponents of shape ``(K,)``.
    :arg weights: Optional component amplitudes of shape ``(K,)`` (default 1).
    :returns: ``(f, u)`` arrays of shape ``(N,)``.
    """
    pts = np.asarray(pts_3xn, dtype=np.float64)
    ctrs = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    als = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    ws = (
        np.ones(als.size, dtype=np.float64)
        if weights is None
        else np.atleast_1d(np.asarray(weights, dtype=np.float64))
    )
    n_pts = int(pts.shape[1])
    f_tot = np.zeros(n_pts, dtype=np.float64)
    u_tot = np.zeros(n_pts, dtype=np.float64)
    sqrt_pi = math.sqrt(math.pi)

    for k in range(int(als.size)):
        a = float(als[k])
        w = float(ws[k])
        c = ctrs[k]
        dx = pts[0] - c[0]
        dy = pts[1] - c[1]
        dz = pts[2] - c[2]
        r2 = dx * dx + dy * dy + dz * dz
        f_tot += w * np.exp(-a * r2)

        r = np.sqrt(r2)
        sr = math.sqrt(a) * r
        small = sr < 1.0e-4
        val = np.empty(n_pts, dtype=np.float64)
        if np.any(small):
            sr2 = sr[small] ** 2
            # erf(x)/x = (2/sqrt(pi)) * (1 - x^2/3 + x^4/10 - x^6/42)
            val[small] = (w / (2.0 * a)) * (
                1.0 - sr2 / 3.0 + (sr2 * sr2) / 10.0 - (sr2 * sr2 * sr2) / 42.0
            )
        large = ~small
        if np.any(large):
            val[large] = (
                w * (sqrt_pi / (4.0 * (a**1.5))) * (erf(sr[large]) / r[large])
            )
        u_tot += val

    return f_tot, u_tot


def select_pareto_volume_config(
    tol: float,
    *,
    adaptive: bool = False,
    kernel: ParetoKernelKind = "laplace",
    kappa: float = 0.0,
    domain: tuple[float, float] = (-1.0, 1.0),
    solver: ParetoSolverKind | None = None,
) -> ParetoVolumeConfig:
    """Select Pareto-optimal ``(solver, quad_order, tree_levels)`` for *tol*.

    Favors high-order big-box discretizations (``q = 8..16``) to minimize
    total box count and maximize BLAS-3 / AVX2+FMA arithmetic throughput on
    both smooth uniform and multi-scale adaptive 3D volume problems.

    :arg tol: Target relative max-norm error in ``(0, 1)``.
    :arg adaptive: ``False`` for smooth uniform problems, ``True`` for
        localized multi-scale problems requiring adaptive refinement.
    :arg kernel: ``"laplace"`` or ``"yukawa"``.
    :arg kappa: Screening parameter (``0.0`` for Laplace, ``> 0`` for Yukawa).
    :arg domain: Cubic domain bounds ``(a, b)``.
    :arg solver: Optional explicit solver override (``"sog_fmm"`` or
        ``"native_dmk"``). Defaults to ``"sog_fmm"``, which avoids large
        ``P^3`` proxy grids at high accuracy.
    :returns: :class:`ParetoVolumeConfig` recommendation.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    chosen_solver: ParetoSolverKind = "sog_fmm" if solver is None else solver

    if not adaptive:
        # Smooth uniform Pareto frontier: high-order big boxes (L=1 or L=2)
        if tol_f >= 5.0e-4:
            q, min_l, max_l = 8, 2, 2
            note = "L=2 (64 boxes) q=8 minimizes DOFs and List-1 FLOPs at 1e-3"
        elif tol_f >= 5.0e-6:
            q, min_l, max_l = 10, 2, 2
            note = "L=2 (64 boxes) q=10 hits 1e-5 with L3-resident SOG sweeps"
        elif tol_f >= 5.0e-8:
            q, min_l, max_l = 12, 2, 2
            note = "L=2 (64 boxes) q=12 achieves 1e-7 with minimal far-field work"
        elif tol_f >= 5.0e-10:
            q, min_l, max_l = 14, 2, 2
            note = "L=2 (64 boxes) q=14 achieves 1e-9 on high-throughput AVX2 sweeps"
        else:
            q, min_l, max_l = 16, 2, 2
            note = "L=2 (64 boxes) q=16 achieves <=1e-10 with compact 262k DOFs"
    elif tol_f >= 5.0e-4:
        q, min_l, max_l = 6, 1, 5
        note = "Adaptive q=6 (L=1..5) resolves sharp spikes cheaply at 1e-3"
    elif tol_f >= 5.0e-6:
        q, min_l, max_l = 8, 1, 6
        note = "Adaptive q=8 (L=1..6) balances local SOG and tree depth at 1e-5"
    elif tol_f >= 5.0e-8:
        q, min_l, max_l = 10, 1, 6
        note = "Adaptive q=10 (L=1..6) cuts box count sharply at 1e-7"
    elif tol_f >= 5.0e-10:
        q, min_l, max_l = 12, 1, 6
        note = "Adaptive q=12 (L=1..6) reaches 1e-9 with <300 MB RSS"
    else:
        q, min_l, max_l = 12, 1, 7
        note = "Adaptive q=12 (L=1..7) reaches <=1e-10 with zero-OOM SOG List-3/4"

    return ParetoVolumeConfig(
        solver=chosen_solver,
        quad_order=q,
        min_leaf_level=min_l,
        max_leaf_level=max_l,
        tol=tol_f,
        adaptive=bool(adaptive),
        kernel=kernel,
        kappa=float(kappa),
        domain=(float(domain[0]), float(domain[1])),
        rationale=note,
    )


__all__ = [
    "CROSS_LEVEL_SHIFTS_ALL",
    "CROSS_LEVEL_SHIFTS_POS",
    "CSRPairGroup",
    "CrossLevelPairGroup",
    "FastNativeBoxDMK",
    "FastSOGList1Engine",
    "FastSOGList1Timing",
    "FastSOGVolumeFMM",
    "ParetoBackend",
    "ParetoKernelKind",
    "ParetoSolverKind",
    "ParetoVolumeConfig",
    "ParetoVolumeTiming",
    "SparseSweepTopology",
    "VolumeOctree3D",
    "build_sparse_sweep_topology",
    "build_uniform_sweep_topology",
    "eval_gaussian_laplace_potential_3d",
    "pareto_native_c_available",
    "select_pareto_volume_config",
]
