# SPDX-License-Identifier: MIT
"""Wave-14d Benchmark: Apples-to-Apples 32-Thread AVX-512 C vs C Comparisons.

Measures strictly apples-to-apples compiled 32-thread AVX-512 C (``-O3
-march=native -ffp-contract=fast -fopenmp``) scattered-point ``P2M`` & ``L2P``
wall time and throughput (``N = 262,144`` points across ``4,096`` boxes,
``64`` pts/box, SIMD over ``8`` FP64 points, zero Python temporary
allocations) across ``p = 8, 12, 16, 20, 24, 32`` for:

1. **Taylor Monomials (32T AVX-512 C)**:
   - Full 3D monomial basis (:math:`(p+1)(p+2)(p+3)/6` terms, :math:`O(Np^3)`),
   - Harmonic-compressed Taylor basis (:math:`(p+1)^2` terms,
     :math:`O(Np^3 + N_{\\text{box}} p^5)` via 32T BLAS GEMM),
   - Plus conditioning (:math:`\\kappa_2`) and harmonic approximation accuracy.
2. **Orthonormal :math:`L^2([-1,1]^3)` Legendre Nullspace (32T AVX-512 C +
   32T BLAS)**:
   - Fused 32T AVX-512 C 1D 3-term Legendre recurrence + per-box SIMD
     reduction into ``box_full`` (zero Python temporaries) + 32T BLAS GEMM
     with ``Q`` (and exact adjoint for ``L2P``), isolating the pure
     algorithmic :math:`O(Np^2)` vs :math:`O(Np^3 + N_{\\text{box}} p^5)` gap.
3. **Spherical Harmonics Directly (32T AVX-512 C)**:
   - (3a) Classic spherical-coordinate ``(r, theta, phi)`` Schmidt spherical
     harmonics in 32T AVX-512 C (``sqrt``, ``atan2``, ``cos/sin`` angle-addition
     recurrence + :math:`P_n^m` 3-term recurrence),
   - (3b) Trig-free Cartesian Schmidt spherical harmonics
     (``normalization="schmidt"``, ``ExpM2L``'s exact basis) via Loopty 32T
     AVX-512 C,
   - (3c) Optional compiled Fortran ``pyfmmlib`` ``l3dformmp`` /
     ``l3dtaeval_vec`` when installed.
4. **Wave-14d Generalized Spherical Harmonics Recurrence (Loopty 32T AVX-512 C)**:
   - 3D Laplace (``orthonormal_ball`` value, value+grad, dipole; ``schmidt``),
   - 3D Helmholtz (``k = 2.5``), 3D Yukawa (``kappa = 2.5``),
   - 3D Anisotropic convection--diffusion, 3D Stokes Lamb.
5. **Setup time, basis table memory, ``exp_m2l`` ``lpmv`` comparison, and
   conditioning/accuracy audit** across ``p = 4 .. 36``.

All C baselines are verified to ``< 1e-12`` relative error against exact
Python references before timing. Saves privacy-clean JSON results (no
hostnames, usernames, or private paths) to
``benchmarks/results/wave14d_pde_recurrence_bench.json``.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential._runtime.native_c_backend import probe_c_compiler
from volumential.fmm.exp_m2l import eval_regular_solid_harmonics
from volumential.fmm.pde_recurrence import (
    detect_pde_symmetry,
    eval_laplace_3d,
    l2p_anisotropic_3d,
    l2p_helmholtz_3d,
    l2p_laplace_3d,
    l2p_laplace_grad_3d,
    l2p_stokes_3d,
    l2p_yukawa_3d,
    laplace_3d_recurrence_tables,
    measure_basis_conditioning,
    p2m_anisotropic_3d,
    p2m_helmholtz_3d,
    p2m_laplace_3d,
    p2m_laplace_dipole_3d,
    p2m_stokes_3d,
    p2m_yukawa_3d,
    pack_csr_box_chunks,
    stokes_3d_mode_slices,
)
from volumential.fmm.pde_recurrence.compiled_kernels import _tables_3d_2d


#: Private per-process build directory handles kept alive until interpreter exit.
_TEMP_BUILD_DIRS: list[tempfile.TemporaryDirectory[str]] = []


# ---------------------------------------------------------------------------
# Compiled 32-Thread AVX-512 C Baselines (Identical Compiler Flags as Loopty)
# ---------------------------------------------------------------------------

_C_BASELINES_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

#define VEC_W 8
#define MAX_P 64

/* -----------------------------------------------------------------------
 * 1. Taylor Monomials 3D: Fused OpenMP + AVX-512 SIMD over 8 points
 *    Multi-index order: a=0..p, b=0..p-a, g=0..p-a-b
 * ----------------------------------------------------------------------- */

void c_taylor_p2m_3d(
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict q,
    double *restrict mp_full,
    int n_boxes,
    int n_ch,
    int p,
    int n_full
) {
    #pragma omp parallel for schedule(static)
    for (int box = 0; box < n_boxes; ++box) {
        double *mp_b = mp_full + (size_t)box * (size_t)n_full;
        memset(mp_b, 0, (size_t)n_full * sizeof(double));
        const size_t base_box = (size_t)box * (size_t)n_ch * VEC_W;

        double tx[MAX_P + 1][VEC_W];
        double ty[MAX_P + 1][VEC_W];
        double tz[MAX_P + 1][VEC_W];

        for (int ch = 0; ch < n_ch; ++ch) {
            const size_t off = base_box + (size_t)ch * VEC_W;
            const double *restrict xv = px + off;
            const double *restrict yv = py + off;
            const double *restrict zv = pz + off;
            const double *restrict qv = q + off;

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                tx[0][v] = 1.0;
                ty[0][v] = 1.0;
                tz[0][v] = 1.0;
            }
            for (int k = 1; k <= p; ++k) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    tx[k][v] = tx[k - 1][v] * xv[v];
                    ty[k][v] = ty[k - 1][v] * yv[v];
                    tz[k][v] = tz[k - 1][v] * zv[v];
                }
            }

            int idx = 0;
            for (int a = 0; a <= p; ++a) {
                for (int b_i = 0; b_i <= p - a; ++b_i) {
                    double ab[VEC_W];
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        ab[v] = qv[v] * tx[a][v] * ty[b_i][v];
                    }
                    const int gmax = p - a - b_i;
                    for (int g = 0; g <= gmax; ++g) {
                        double s = 0.0;
                        #pragma omp simd reduction(+:s)
                        for (int v = 0; v < VEC_W; ++v) {
                            s += ab[v] * tz[g][v];
                        }
                        mp_b[idx++] += s;
                    }
                }
            }
        }
    }
}

void c_taylor_l2p_3d(
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict loc_full,
    double *restrict pot_out,
    int n_boxes,
    int n_ch,
    int p,
    int n_full
) {
    #pragma omp parallel for schedule(static)
    for (int box = 0; box < n_boxes; ++box) {
        const double *loc_b = loc_full + (size_t)box * (size_t)n_full;
        const size_t base_box = (size_t)box * (size_t)n_ch * VEC_W;

        double tx[MAX_P + 1][VEC_W];
        double ty[MAX_P + 1][VEC_W];
        double tz[MAX_P + 1][VEC_W];

        for (int ch = 0; ch < n_ch; ++ch) {
            const size_t off = base_box + (size_t)ch * VEC_W;
            const double *restrict xv = px + off;
            const double *restrict yv = py + off;
            const double *restrict zv = pz + off;
            double *restrict pv = pot_out + off;

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                tx[0][v] = 1.0;
                ty[0][v] = 1.0;
                tz[0][v] = 1.0;
            }
            for (int k = 1; k <= p; ++k) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    tx[k][v] = tx[k - 1][v] * xv[v];
                    ty[k][v] = ty[k - 1][v] * yv[v];
                    tz[k][v] = tz[k - 1][v] * zv[v];
                }
            }

            double pot[VEC_W];
            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                pot[v] = 0.0;
            }

            int idx = 0;
            for (int a = 0; a <= p; ++a) {
                for (int b_i = 0; b_i <= p - a; ++b_i) {
                    double zsum[VEC_W];
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        zsum[v] = 0.0;
                    }
                    const int gmax = p - a - b_i;
                    for (int g = 0; g <= gmax; ++g) {
                        const double c_val = loc_b[idx++];
                        #pragma omp simd
                        for (int v = 0; v < VEC_W; ++v) {
                            zsum[v] += c_val * tz[g][v];
                        }
                    }
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        pot[v] += (tx[a][v] * ty[b_i][v]) * zsum[v];
                    }
                }
            }

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                pv[v] = pot[v];
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * 2. Orthonormal L2([-1,1]^3) Legendre 3D: Fused 1D 3-term recurrence
 *    + per-box SIMD reduction into box_full (prior to BLAS GEMM with Q)
 * ----------------------------------------------------------------------- */

void c_legendre_p2m_3d(
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict q,
    const double *restrict leg_a,
    const double *restrict leg_b,
    double *restrict mp_full,
    int n_boxes,
    int n_ch,
    int p,
    int n_full
) {
    const double s3 = 1.732050807568877293527446341505872367;
    #pragma omp parallel for schedule(static)
    for (int box = 0; box < n_boxes; ++box) {
        double *mp_b = mp_full + (size_t)box * (size_t)n_full;
        memset(mp_b, 0, (size_t)n_full * sizeof(double));
        const size_t base_box = (size_t)box * (size_t)n_ch * VEC_W;

        double lx[MAX_P + 1][VEC_W];
        double ly[MAX_P + 1][VEC_W];
        double lz[MAX_P + 1][VEC_W];

        for (int ch = 0; ch < n_ch; ++ch) {
            const size_t off = base_box + (size_t)ch * VEC_W;
            const double *restrict xv = px + off;
            const double *restrict yv = py + off;
            const double *restrict zv = pz + off;
            const double *restrict qv = q + off;

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                lx[0][v] = 1.0;
                ly[0][v] = 1.0;
                lz[0][v] = 1.0;
            }
            if (p >= 1) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    lx[1][v] = s3 * xv[v];
                    ly[1][v] = s3 * yv[v];
                    lz[1][v] = s3 * zv[v];
                }
            }
            for (int k = 2; k <= p; ++k) {
                const double ak = leg_a[k];
                const double bk = leg_b[k];
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    lx[k][v] = ak * xv[v] * lx[k - 1][v] - bk * lx[k - 2][v];
                    ly[k][v] = ak * yv[v] * ly[k - 1][v] - bk * ly[k - 2][v];
                    lz[k][v] = ak * zv[v] * lz[k - 1][v] - bk * lz[k - 2][v];
                }
            }

            int idx = 0;
            for (int a = 0; a <= p; ++a) {
                for (int b_i = 0; b_i <= p - a; ++b_i) {
                    double ab[VEC_W];
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        ab[v] = qv[v] * lx[a][v] * ly[b_i][v];
                    }
                    const int gmax = p - a - b_i;
                    for (int g = 0; g <= gmax; ++g) {
                        double s = 0.0;
                        #pragma omp simd reduction(+:s)
                        for (int v = 0; v < VEC_W; ++v) {
                            s += ab[v] * lz[g][v];
                        }
                        mp_b[idx++] += s;
                    }
                }
            }
        }
    }
}

void c_legendre_l2p_3d(
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict leg_a,
    const double *restrict leg_b,
    const double *restrict loc_full,
    double *restrict pot_out,
    int n_boxes,
    int n_ch,
    int p,
    int n_full
) {
    const double s3 = 1.732050807568877293527446341505872367;
    #pragma omp parallel for schedule(static)
    for (int box = 0; box < n_boxes; ++box) {
        const double *loc_b = loc_full + (size_t)box * (size_t)n_full;
        const size_t base_box = (size_t)box * (size_t)n_ch * VEC_W;

        double lx[MAX_P + 1][VEC_W];
        double ly[MAX_P + 1][VEC_W];
        double lz[MAX_P + 1][VEC_W];

        for (int ch = 0; ch < n_ch; ++ch) {
            const size_t off = base_box + (size_t)ch * VEC_W;
            const double *restrict xv = px + off;
            const double *restrict yv = py + off;
            const double *restrict zv = pz + off;
            double *restrict pv = pot_out + off;

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                lx[0][v] = 1.0;
                ly[0][v] = 1.0;
                lz[0][v] = 1.0;
            }
            if (p >= 1) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    lx[1][v] = s3 * xv[v];
                    ly[1][v] = s3 * yv[v];
                    lz[1][v] = s3 * zv[v];
                }
            }
            for (int k = 2; k <= p; ++k) {
                const double ak = leg_a[k];
                const double bk = leg_b[k];
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    lx[k][v] = ak * xv[v] * lx[k - 1][v] - bk * lx[k - 2][v];
                    ly[k][v] = ak * yv[v] * ly[k - 1][v] - bk * ly[k - 2][v];
                    lz[k][v] = ak * zv[v] * lz[k - 1][v] - bk * lz[k - 2][v];
                }
            }

            double pot[VEC_W];
            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                pot[v] = 0.0;
            }

            int idx = 0;
            for (int a = 0; a <= p; ++a) {
                for (int b_i = 0; b_i <= p - a; ++b_i) {
                    double zsum[VEC_W];
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        zsum[v] = 0.0;
                    }
                    const int gmax = p - a - b_i;
                    for (int g = 0; g <= gmax; ++g) {
                        const double c_val = loc_b[idx++];
                        #pragma omp simd
                        for (int v = 0; v < VEC_W; ++v) {
                            zsum[v] += c_val * lz[g][v];
                        }
                    }
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        pot[v] += (lx[a][v] * ly[b_i][v]) * zsum[v];
                    }
                }
            }

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                pv[v] = pot[v];
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * 3. Classic Spherical-Coordinate (r, theta, phi) Schmidt Solid Harmonics
 *    Textbook / FMM3D style: sqrt, atan2, cos/sin angle-addition + P_n^m
 *    3-term recurrence, matching exp_m2l mode ordering & normalization.
 * ----------------------------------------------------------------------- */

void c_sphcoord_schmidt_p2m_3d(
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict q,
    const double *restrict a_tab,
    const double *restrict b_tab,
    const double *restrict sec_c,
    const double *restrict sub_c,
    double *restrict mp_out,
    int n_boxes,
    int n_ch,
    int p
) {
    const int p1 = p + 1;
    const int n_modes = p1 * p1;
    const double sqrt2 = 1.414213562373095048801688724209698079;

    #pragma omp parallel for schedule(static)
    for (int box = 0; box < n_boxes; ++box) {
        double *mp_b = mp_out + (size_t)box * (size_t)n_modes;
        memset(mp_b, 0, (size_t)n_modes * sizeof(double));
        const size_t base_box = (size_t)box * (size_t)n_ch * VEC_W;

        double rpow[MAX_P + 1][VEC_W];
        double cosm[MAX_P + 1][VEC_W];
        double sinm[MAX_P + 1][VEC_W];

        for (int ch = 0; ch < n_ch; ++ch) {
            const size_t off = base_box + (size_t)ch * VEC_W;
            const double *restrict xv = px + off;
            const double *restrict yv = py + off;
            const double *restrict zv = pz + off;
            const double *restrict qv = q + off;

            double r[VEC_W], cos_t[VEC_W], sin_t[VEC_W];
            double cphi[VEC_W], sphi[VEC_W];
            for (int v = 0; v < VEC_W; ++v) {
                const double x = xv[v], y = yv[v], z = zv[v];
                const double rho2 = x * x + y * y;
                const double rv = sqrt(rho2 + z * z);
                const double rhov = sqrt(rho2);
                r[v] = rv;
                if (rv > 0.0) {
                    cos_t[v] = z / rv;
                    sin_t[v] = rhov / rv;
                } else {
                    cos_t[v] = 1.0;
                    sin_t[v] = 0.0;
                }
                const double phi = atan2(y, x);
                cphi[v] = cos(phi);
                sphi[v] = sin(phi);
                rpow[0][v] = 1.0;
                cosm[0][v] = 1.0;
                sinm[0][v] = 0.0;
            }
            for (int n = 1; n <= p; ++n) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    rpow[n][v] = rpow[n - 1][v] * r[v];
                }
            }
            if (p >= 1) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    cosm[1][v] = sqrt2 * cphi[v];
                    sinm[1][v] = sqrt2 * sphi[v];
                }
                for (int m = 2; m <= p; ++m) {
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        cosm[m][v] = (
                            cphi[v] * cosm[m - 1][v]
                            - sphi[v] * sinm[m - 1][v]
                        );
                        sinm[m][v] = (
                            sphi[v] * cosm[m - 1][v]
                            + cphi[v] * sinm[m - 1][v]
                        );
                    }
                }
            }

            /* m = 0 zonal column */
            double p0[VEC_W], p1v[VEC_W], pmm[VEC_W];
            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                p0[v] = 1.0;
                pmm[v] = 1.0;
            }
            {
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int v = 0; v < VEC_W; ++v) {
                    s += qv[v];
                }
                mp_b[0] += s;
            }
            if (p >= 1) {
                double s = 0.0;
                #pragma omp simd reduction(+:s)
                for (int v = 0; v < VEC_W; ++v) {
                    p1v[v] = cos_t[v];
                    s += qv[v] * rpow[1][v] * p1v[v];
                }
                mp_b[1] += s;
                for (int n = 2; n <= p; ++n) {
                    const double an = a_tab[n];
                    const double bn = b_tab[n];
                    double sn = 0.0;
                    #pragma omp simd reduction(+:sn)
                    for (int v = 0; v < VEC_W; ++v) {
                        const double pn = an * cos_t[v] * p1v[v] - bn * p0[v];
                        p0[v] = p1v[v];
                        p1v[v] = pn;
                        sn += qv[v] * rpow[n][v] * pn;
                    }
                    mp_b[n * n] += sn;
                }
            }

            /* m = 1..p sectoral + tesseral columns */
            for (int m = 1; m <= p; ++m) {
                const double sc = sec_c[m];
                const double sub = sub_c[m];
                const int row_off = m * p1;
                double sc_acc = 0.0, ss_acc = 0.0;
                #pragma omp simd reduction(+:sc_acc, ss_acc)
                for (int v = 0; v < VEC_W; ++v) {
                    pmm[v] = sc * sin_t[v] * pmm[v];
                    p0[v] = pmm[v];
                    const double w = qv[v] * rpow[m][v] * pmm[v];
                    sc_acc += w * cosm[m][v];
                    ss_acc += w * sinm[m][v];
                }
                mp_b[m * m + 2 * m - 1] += sc_acc;
                mp_b[m * m + 2 * m] += ss_acc;

                if (m + 1 <= p) {
                    double c1 = 0.0, s1 = 0.0;
                    #pragma omp simd reduction(+:c1, s1)
                    for (int v = 0; v < VEC_W; ++v) {
                        p1v[v] = sub * cos_t[v] * p0[v];
                        const double w = qv[v] * rpow[m + 1][v] * p1v[v];
                        c1 += w * cosm[m][v];
                        s1 += w * sinm[m][v];
                    }
                    const int base1 = (m + 1) * (m + 1) + 2 * m - 1;
                    mp_b[base1] += c1;
                    mp_b[base1 + 1] += s1;

                    for (int n = m + 2; n <= p; ++n) {
                        const double an = a_tab[row_off + n];
                        const double bn = b_tab[row_off + n];
                        double cn = 0.0, sn = 0.0;
                        #pragma omp simd reduction(+:cn, sn)
                        for (int v = 0; v < VEC_W; ++v) {
                            const double pn = (
                                an * cos_t[v] * p1v[v] - bn * p0[v]
                            );
                            p0[v] = p1v[v];
                            p1v[v] = pn;
                            const double w = qv[v] * rpow[n][v] * pn;
                            cn += w * cosm[m][v];
                            sn += w * sinm[m][v];
                        }
                        const int basen = n * n + 2 * m - 1;
                        mp_b[basen] += cn;
                        mp_b[basen + 1] += sn;
                    }
                }
            }
        }
    }
}

void c_sphcoord_schmidt_l2p_3d(
    const double *restrict px,
    const double *restrict py,
    const double *restrict pz,
    const double *restrict a_tab,
    const double *restrict b_tab,
    const double *restrict sec_c,
    const double *restrict sub_c,
    const double *restrict loc_in,
    double *restrict pot_out,
    int n_boxes,
    int n_ch,
    int p
) {
    const int p1 = p + 1;
    const int n_modes = p1 * p1;
    const double sqrt2 = 1.414213562373095048801688724209698079;

    #pragma omp parallel for schedule(static)
    for (int box = 0; box < n_boxes; ++box) {
        const double *loc_b = loc_in + (size_t)box * (size_t)n_modes;
        const size_t base_box = (size_t)box * (size_t)n_ch * VEC_W;

        double rpow[MAX_P + 1][VEC_W];
        double cosm[MAX_P + 1][VEC_W];
        double sinm[MAX_P + 1][VEC_W];

        for (int ch = 0; ch < n_ch; ++ch) {
            const size_t off = base_box + (size_t)ch * VEC_W;
            const double *restrict xv = px + off;
            const double *restrict yv = py + off;
            const double *restrict zv = pz + off;
            double *restrict pv = pot_out + off;

            double r[VEC_W], cos_t[VEC_W], sin_t[VEC_W];
            double cphi[VEC_W], sphi[VEC_W];
            for (int v = 0; v < VEC_W; ++v) {
                const double x = xv[v], y = yv[v], z = zv[v];
                const double rho2 = x * x + y * y;
                const double rv = sqrt(rho2 + z * z);
                const double rhov = sqrt(rho2);
                r[v] = rv;
                if (rv > 0.0) {
                    cos_t[v] = z / rv;
                    sin_t[v] = rhov / rv;
                } else {
                    cos_t[v] = 1.0;
                    sin_t[v] = 0.0;
                }
                const double phi = atan2(y, x);
                cphi[v] = cos(phi);
                sphi[v] = sin(phi);
                rpow[0][v] = 1.0;
                cosm[0][v] = 1.0;
                sinm[0][v] = 0.0;
            }
            for (int n = 1; n <= p; ++n) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    rpow[n][v] = rpow[n - 1][v] * r[v];
                }
            }
            if (p >= 1) {
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    cosm[1][v] = sqrt2 * cphi[v];
                    sinm[1][v] = sqrt2 * sphi[v];
                }
                for (int m = 2; m <= p; ++m) {
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        cosm[m][v] = (
                            cphi[v] * cosm[m - 1][v]
                            - sphi[v] * sinm[m - 1][v]
                        );
                        sinm[m][v] = (
                            sphi[v] * cosm[m - 1][v]
                            + cphi[v] * sinm[m - 1][v]
                        );
                    }
                }
            }

            double pot[VEC_W], p0[VEC_W], p1v[VEC_W], pmm[VEC_W];
            const double c00 = loc_b[0];
            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                pot[v] = c00;
                p0[v] = 1.0;
                pmm[v] = 1.0;
            }
            if (p >= 1) {
                const double c10 = loc_b[1];
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    p1v[v] = cos_t[v];
                    pot[v] += c10 * rpow[1][v] * p1v[v];
                }
                for (int n = 2; n <= p; ++n) {
                    const double an = a_tab[n];
                    const double bn = b_tab[n];
                    const double cn0 = loc_b[n * n];
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        const double pn = an * cos_t[v] * p1v[v] - bn * p0[v];
                        p0[v] = p1v[v];
                        p1v[v] = pn;
                        pot[v] += cn0 * rpow[n][v] * pn;
                    }
                }
            }

            for (int m = 1; m <= p; ++m) {
                const double sc = sec_c[m];
                const double sub = sub_c[m];
                const int row_off = m * p1;
                const double lmc = loc_b[m * m + 2 * m - 1];
                const double lms = loc_b[m * m + 2 * m];
                #pragma omp simd
                for (int v = 0; v < VEC_W; ++v) {
                    pmm[v] = sc * sin_t[v] * pmm[v];
                    p0[v] = pmm[v];
                    pot[v] += rpow[m][v] * pmm[v] * (
                        lmc * cosm[m][v] + lms * sinm[m][v]
                    );
                }

                if (m + 1 <= p) {
                    const int base1 = (m + 1) * (m + 1) + 2 * m - 1;
                    const double l1c = loc_b[base1];
                    const double l1s = loc_b[base1 + 1];
                    #pragma omp simd
                    for (int v = 0; v < VEC_W; ++v) {
                        p1v[v] = sub * cos_t[v] * p0[v];
                        pot[v] += rpow[m + 1][v] * p1v[v] * (
                            l1c * cosm[m][v] + l1s * sinm[m][v]
                        );
                    }

                    for (int n = m + 2; n <= p; ++n) {
                        const double an = a_tab[row_off + n];
                        const double bn = b_tab[row_off + n];
                        const int basen = n * n + 2 * m - 1;
                        const double lnc = loc_b[basen];
                        const double lns = loc_b[basen + 1];
                        #pragma omp simd
                        for (int v = 0; v < VEC_W; ++v) {
                            const double pn = (
                                an * cos_t[v] * p1v[v] - bn * p0[v]
                            );
                            p0[v] = p1v[v];
                            p1v[v] = pn;
                            pot[v] += rpow[n][v] * pn * (
                                lnc * cosm[m][v] + lns * sinm[m][v]
                            );
                        }
                    }
                }
            }

            #pragma omp simd
            for (int v = 0; v < VEC_W; ++v) {
                pv[v] = pot[v];
            }
        }
    }
}
"""


def _compile_c_baselines() -> ctypes.CDLL:
    """Compile the 32T AVX-512 C baseline library into a private temp dir."""
    caps = probe_c_compiler()
    if caps is None:
        raise RuntimeError("No C99 compiler available for C vs C benchmark.")
    src_hash = hashlib.sha256(
        f"{caps.compiler}|{caps.version_tag}|{_C_BASELINES_SOURCE}".encode()
    ).hexdigest()[:16]
    tmp_dir = tempfile.TemporaryDirectory(prefix="volumential_wave14d_c_bench_")
    _TEMP_BUILD_DIRS.append(tmp_dir)
    atexit.register(tmp_dir.cleanup)
    cache_dir = Path(tmp_dir.name)
    so_path = cache_dir / f"c_baselines_{src_hash}.so"
    c_path = cache_dir / f"c_baselines_{src_hash}.c"
    c_path.write_text(_C_BASELINES_SOURCE, encoding="utf-8")
    cmd = [caps.compiler, "-std=c99", "-O3", "-shared", "-fPIC"]
    if caps.supports_march_native:
        cmd.append("-march=native")
    if caps.supports_fp_contract:
        cmd.append("-ffp-contract=fast")
    if caps.supports_openmp:
        cmd.append("-fopenmp")
    cmd.extend([str(c_path), "-o", str(so_path), "-lm"])
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))

    c_dp = ctypes.POINTER(ctypes.c_double)
    c_i = ctypes.c_int
    lib.c_taylor_p2m_3d.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
        c_i,
    ]
    lib.c_taylor_l2p_3d.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
        c_i,
    ]
    lib.c_legendre_p2m_3d.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
        c_i,
    ]
    lib.c_legendre_l2p_3d.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
        c_i,
    ]
    lib.c_sphcoord_schmidt_p2m_3d.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
    ]
    lib.c_sphcoord_schmidt_l2p_3d.argtypes = [
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_dp,
        c_i,
        c_i,
        c_i,
    ]
    return lib


def _dp(arr: np.ndarray) -> Any:
    """Return ``ctypes.POINTER(ctypes.c_double)`` for contiguous float64 *arr*."""
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _legendre_recurrence_1d_tables(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D orthonormal Legendre recurrence tables ``(leg_a, leg_b)``."""
    p = int(order)
    leg_a = np.zeros(p + 1, dtype=np.float64)
    leg_b = np.zeros(p + 1, dtype=np.float64)
    for k in range(2, p + 1):
        leg_a[k] = math.sqrt((2.0 * k + 1.0) * (2.0 * k - 1.0)) / float(k)
        leg_b[k] = (
            (float(k - 1) / float(k))
            * math.sqrt((2.0 * k + 1.0) / (2.0 * k - 3.0))
        )
    return leg_a, leg_b


def _sphcoord_schmidt_tables(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Schmidt Associated Legendre 3-term recurrence tables."""
    p = int(order)
    p1 = p + 1
    a_tab = np.zeros((p1, p1), dtype=np.float64)
    b_tab = np.zeros((p1, p1), dtype=np.float64)
    sec_c = np.zeros(p1, dtype=np.float64)
    sub_c = np.zeros(p1, dtype=np.float64)
    for m in range(p1):
        if m >= 1:
            sec_c[m] = math.sqrt((2.0 * m - 1.0) / (2.0 * m))
        sub_c[m] = math.sqrt(2.0 * m + 1.0)
        for n in range(m + 2, p1):
            denom = math.sqrt(float(n * n - m * m))
            a_tab[m, n] = float(2 * n - 1) / denom
            b_tab[m, n] = math.sqrt(float((n - 1) * (n - 1) - m * m)) / denom
    return (
        np.ascontiguousarray(a_tab),
        np.ascontiguousarray(b_tab),
        np.ascontiguousarray(sec_c),
        np.ascontiguousarray(sub_c),
    )


# ---------------------------------------------------------------------------
# Parity-Blocked Harmonic Nullspace Builders (Legendre & Taylor Monomials)
# ---------------------------------------------------------------------------


def _legendre_diff2_1d(order: int) -> np.ndarray:
    """Exact 1D second-derivative matrix on orthonormal Legendre polynomials."""
    p = int(order)
    d1 = np.zeros((p + 1, p + 1), dtype=np.float64)
    for n in range(1, p + 1):
        sn = math.sqrt(2.0 * n + 1.0)
        for k in range(n - 1, -1, -2):
            d1[k, n] = 2.0 * sn * math.sqrt(2.0 * k + 1.0)
    return d1 @ d1


def _build_harmonic_nullspace_3d(
    order: int, d2_1d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D parity-blocked harmonic nullspace ``Q (N_full, (p+1)^2)``."""
    p = int(order)
    ids_list = [
        (a, b, g)
        for a in range(p + 1)
        for b in range(p + 1 - a)
        for g in range(p + 1 - a - b)
    ]
    ids = np.asarray(ids_list, dtype=np.int32)
    n_full = int(ids.shape[0])
    n_modes = (p + 1) * (p + 1)

    parities = ((ids[:, 0] & 1) << 2) | ((ids[:, 1] & 1) << 1) | (ids[:, 2] & 1)
    degs = ids[:, 0] + ids[:, 1] + ids[:, 2]

    q_cols: list[np.ndarray] = []
    for par in range(8):
        col_mask = np.flatnonzero(parities == par)
        row_mask = np.flatnonzero((parities == par) & (degs <= p - 2))
        nb = int(col_mask.size)
        mr = int(row_mask.size)
        if nb == 0:
            continue
        if mr == 0:
            blk = np.zeros((n_full, nb), dtype=np.float64)
            blk[col_mask, np.arange(nb)] = 1.0
            q_cols.append(blk)
            continue
        c_ids = ids[col_mask]
        r_ids = ids[row_mask]
        c_map = {
            (int(c_ids[j, 0]), int(c_ids[j, 1]), int(c_ids[j, 2])): j
            for j in range(nb)
        }
        l_blk = np.zeros((mr, nb), dtype=np.float64)
        for i in range(mr):
            a, b, g = int(r_ids[i, 0]), int(r_ids[i, 1]), int(r_ids[i, 2])
            for a2 in range(a + 2, p - b - g + 1, 2):
                val = d2_1d[a, a2]
                if val != 0.0:
                    l_blk[i, c_map[(a2, b, g)]] += val
            for b2 in range(b + 2, p - a - g + 1, 2):
                val = d2_1d[b, b2]
                if val != 0.0:
                    l_blk[i, c_map[(a, b2, g)]] += val
            for g2 in range(g + 2, p - a - b + 1, 2):
                val = d2_1d[g, g2]
                if val != 0.0:
                    l_blk[i, c_map[(a, b, g2)]] += val
        q_full, _ = np.linalg.qr(l_blk.T, mode="complete")
        nf = nb - mr
        blk = np.zeros((n_full, nf), dtype=np.float64)
        blk[col_mask, :] = q_full[:, mr:]
        q_cols.append(blk)

    q_mat = np.ascontiguousarray(np.concatenate(q_cols, axis=1), dtype=np.float64)
    assert q_mat.shape == (n_full, n_modes)
    return q_mat, ids


def build_legendre_laplace_3d_nullspace(
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D parity-blocked orthonormal Legendre Laplace nullspace basis."""
    return _build_harmonic_nullspace_3d(order, _legendre_diff2_1d(order))


def build_taylor_laplace_3d_nullspace(
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D parity-blocked monomial Taylor Laplace nullspace basis."""
    p = int(order)
    d2_mon = np.zeros((p + 1, p + 1), dtype=np.float64)
    for k in range(2, p + 1):
        d2_mon[k - 2, k] = float(k * (k - 1))
    return _build_harmonic_nullspace_3d(p, d2_mon)


# ---------------------------------------------------------------------------
# Parity Verification for All Compiled C Baselines (< 1e-12)
# ---------------------------------------------------------------------------


def _verify_c_baselines(lib: ctypes.CDLL, order: int = 8) -> dict[str, float]:
    """Verify every C baseline matches its exact Python reference (< 1e-12)."""
    rng = np.random.default_rng(777)
    n_boxes = 4
    pts_per_box = 16
    n_ch = pts_per_box // 8
    n_pts = n_boxes * pts_per_box
    p = int(order)
    n_full = (p + 1) * (p + 2) * (p + 3) // 6
    n_modes = (p + 1) * (p + 1)

    pts_unit = rng.uniform(-1.0, 1.0, size=(n_boxes, n_ch, 8, 3))
    ux = np.ascontiguousarray(pts_unit[:, :, :, 0])
    uy = np.ascontiguousarray(pts_unit[:, :, :, 1])
    uz = np.ascontiguousarray(pts_unit[:, :, :, 2])
    q_arr = np.ascontiguousarray(rng.standard_normal((n_boxes, n_ch, 8)))
    loc_full = np.ascontiguousarray(rng.standard_normal((n_boxes, n_full)))
    loc_modes = np.ascontiguousarray(rng.standard_normal((n_boxes, n_modes)))

    pts_flat = pts_unit.reshape(n_pts, 3)
    q_flat = q_arr.reshape(n_pts)

    # 1. Taylor C vs Python Vandermonde
    q_tay, ids = build_taylor_laplace_3d_nullspace(p)
    del q_tay
    mp_tay_c = np.empty((n_boxes, n_full), dtype=np.float64)
    lib.c_taylor_p2m_3d(
        _dp(ux),
        _dp(uy),
        _dp(uz),
        _dp(q_arr),
        _dp(mp_tay_c),
        n_boxes,
        n_ch,
        p,
        n_full,
    )
    pot_tay_c = np.empty((n_boxes, n_ch, 8), dtype=np.float64)
    lib.c_taylor_l2p_3d(
        _dp(ux),
        _dp(uy),
        _dp(uz),
        _dp(loc_full),
        _dp(pot_tay_c),
        n_boxes,
        n_ch,
        p,
        n_full,
    )
    vx = np.vander(pts_flat[:, 0], N=p + 1, increasing=True)
    vy = np.vander(pts_flat[:, 1], N=p + 1, increasing=True)
    vz = np.vander(pts_flat[:, 2], N=p + 1, increasing=True)
    v_tay = vx[:, ids[:, 0]] * vy[:, ids[:, 1]] * vz[:, ids[:, 2]]
    mp_tay_ref = (
        (v_tay * q_flat[:, None]).reshape(n_boxes, pts_per_box, n_full).sum(axis=1)
    )
    pot_tay_ref = np.einsum(
        "bpk,bk->bp", v_tay.reshape(n_boxes, pts_per_box, n_full), loc_full
    ).ravel()
    err_tay_p2m = float(
        np.linalg.norm(mp_tay_c - mp_tay_ref) / np.linalg.norm(mp_tay_ref)
    )
    err_tay_l2p = float(
        np.linalg.norm(pot_tay_c.ravel() - pot_tay_ref)
        / np.linalg.norm(pot_tay_ref)
    )

    # 2. Legendre C + BLAS Q vs Python legvander + Q
    q_leg, _ = build_legendre_laplace_3d_nullspace(p)
    leg_a, leg_b = _legendre_recurrence_1d_tables(p)
    mp_leg_full = np.empty((n_boxes, n_full), dtype=np.float64)
    lib.c_legendre_p2m_3d(
        _dp(ux),
        _dp(uy),
        _dp(uz),
        _dp(q_arr),
        _dp(leg_a),
        _dp(leg_b),
        _dp(mp_leg_full),
        n_boxes,
        n_ch,
        p,
        n_full,
    )
    mp_leg_c = mp_leg_full @ q_leg
    loc_leg_full = np.ascontiguousarray(loc_modes @ q_leg.T)
    pot_leg_c = np.empty((n_boxes, n_ch, 8), dtype=np.float64)
    lib.c_legendre_l2p_3d(
        _dp(ux),
        _dp(uy),
        _dp(uz),
        _dp(leg_a),
        _dp(leg_b),
        _dp(loc_leg_full),
        _dp(pot_leg_c),
        n_boxes,
        n_ch,
        p,
        n_full,
    )
    sn = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    lx = legvander(pts_flat[:, 0], p) * sn[None, :]
    ly = legvander(pts_flat[:, 1], p) * sn[None, :]
    lz = legvander(pts_flat[:, 2], p) * sn[None, :]
    v_leg = lx[:, ids[:, 0]] * ly[:, ids[:, 1]] * lz[:, ids[:, 2]]
    mp_leg_ref = (
        (v_leg * q_flat[:, None]).reshape(n_boxes, pts_per_box, n_full).sum(axis=1)
    ) @ q_leg
    pot_leg_ref = np.einsum(
        "bpk,bk->bp",
        v_leg.reshape(n_boxes, pts_per_box, n_full),
        loc_modes @ q_leg.T,
    ).ravel()
    err_leg_p2m = float(
        np.linalg.norm(mp_leg_c - mp_leg_ref) / np.linalg.norm(mp_leg_ref)
    )
    err_leg_l2p = float(
        np.linalg.norm(pot_leg_c.ravel() - pot_leg_ref)
        / np.linalg.norm(pot_leg_ref)
    )

    # 3. Spherical-coordinate Schmidt C vs Loopty Cartesian Schmidt C
    pts_ball = pts_unit / math.sqrt(3.0)
    bx = np.ascontiguousarray(pts_ball[:, :, :, 0])
    by = np.ascontiguousarray(pts_ball[:, :, :, 1])
    bz = np.ascontiguousarray(pts_ball[:, :, :, 2])
    a_t, b_t, sc_t, sub_t = _sphcoord_schmidt_tables(p)
    mp_sph_c = np.empty((n_boxes, n_modes), dtype=np.float64)
    lib.c_sphcoord_schmidt_p2m_3d(
        _dp(bx),
        _dp(by),
        _dp(bz),
        _dp(q_arr),
        _dp(a_t),
        _dp(b_t),
        _dp(sc_t),
        _dp(sub_t),
        _dp(mp_sph_c),
        n_boxes,
        n_ch,
        p,
    )
    pot_sph_c = np.empty((n_boxes, n_ch, 8), dtype=np.float64)
    lib.c_sphcoord_schmidt_l2p_3d(
        _dp(bx),
        _dp(by),
        _dp(bz),
        _dp(a_t),
        _dp(b_t),
        _dp(sc_t),
        _dp(sub_t),
        _dp(loc_modes),
        _dp(pot_sph_c),
        n_boxes,
        n_ch,
        p,
    )
    b_starts = np.arange(0, n_pts, pts_per_box, dtype=np.int64)
    b_ends = b_starts + pts_per_box
    ctrs = np.zeros((n_boxes, 3), dtype=np.float64)
    rads = np.ones(n_boxes, dtype=np.float64)
    pts_ball_flat = pts_ball.reshape(n_pts, 3)
    mp_cart_ref = p2m_laplace_3d(
        b_starts,
        b_ends,
        ctrs,
        rads,
        pts_ball_flat,
        q_flat,
        p,
        normalization="schmidt",
        backend="loopty-c",
    )
    pot_cart_ref = l2p_laplace_3d(
        b_starts,
        b_ends,
        ctrs,
        rads,
        pts_ball_flat,
        loc_modes,
        p,
        normalization="schmidt",
        backend="loopty-c",
    )
    err_sph_p2m = float(
        np.linalg.norm(mp_sph_c - mp_cart_ref) / np.linalg.norm(mp_cart_ref)
    )
    err_sph_l2p = float(
        np.linalg.norm(pot_sph_c.ravel() - pot_cart_ref)
        / np.linalg.norm(pot_cart_ref)
    )

    errs = {
        "taylor_p2m_rel_err": err_tay_p2m,
        "taylor_l2p_rel_err": err_tay_l2p,
        "legendre_p2m_rel_err": err_leg_p2m,
        "legendre_l2p_rel_err": err_leg_l2p,
        "sphcoord_schmidt_p2m_rel_err": err_sph_p2m,
        "sphcoord_schmidt_l2p_rel_err": err_sph_l2p,
    }
    for name, val in errs.items():
        if not math.isfinite(val) or val >= 1e-12:
            raise AssertionError(
                f"C baseline parity check failed for {name}: {val:.3e} >= 1e-12"
            )
    return errs


# ---------------------------------------------------------------------------
# Accuracy & Conditioning Audit: Taylor vs Legendre vs L2(B^3) Recurrence
# ---------------------------------------------------------------------------


def _audit_taylor_legendre_recurrence_accuracy(
    orders: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Measure exact L2([-1,1]^3) conditioning and List-2 fit accuracy."""
    rng = np.random.default_rng(20261202)
    # 16x16x16 = 4096 Gauss-Legendre collocation points on [-1, 1]^3
    q1d = 16
    x1, w1 = leggauss(q1d)
    w1 = w1 / 2.0
    gx, gy, gz = np.meshgrid(x1, x1, x1, indexing="ij")
    gw = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
    sqw = np.sqrt(gw)
    qpts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Evaluation test set inside [-1, 1]^3 + exact List-2 harmonic potential
    tpts = rng.uniform(-1.0, 1.0, size=(2048, 3))
    src_pt = np.array([2.2, 1.3, -1.7], dtype=np.float64)
    u_quad = 1.0 / np.linalg.norm(qpts - src_pt[None, :], axis=1)
    u_test = 1.0 / np.linalg.norm(tpts - src_pt[None, :], axis=1)
    u_test_inf = float(np.max(np.abs(u_test)))

    def _svd_conds(mat: np.ndarray) -> tuple[float, float]:
        s_raw = np.linalg.svd(mat, compute_uv=False)
        c_raw = (
            float(s_raw[0] / s_raw[-1]) if s_raw[-1] > 0.0 else float("inf")
        )
        norms = np.linalg.norm(mat, axis=0)
        norms = np.where(norms > 0.0, norms, 1.0)
        s_eq = np.linalg.svd(mat / norms[None, :], compute_uv=False)
        c_eq = float(s_eq[0] / s_eq[-1]) if s_eq[-1] > 0.0 else float("inf")
        return c_raw, c_eq

    def _fit_err(v_q: np.ndarray, v_t: np.ndarray) -> float:
        a_w = v_q * sqw[:, None]
        col_n = np.linalg.norm(a_w, axis=0)
        col_n = np.where(col_n > 0.0, col_n, 1.0)
        coef, *_ = np.linalg.lstsq(
            a_w / col_n[None, :], u_quad * sqw, rcond=None
        )
        pred = (v_t / col_n[None, :]) @ coef
        return float(np.max(np.abs(pred - u_test)) / u_test_inf)

    rows: list[dict[str, Any]] = []
    for p in orders:
        q_leg, ids = build_legendre_laplace_3d_nullspace(p)
        q_tay, _ = build_taylor_laplace_3d_nullspace(p)
        ia, ib, ig = ids[:, 0], ids[:, 1], ids[:, 2]

        # Exact 1D change-of-basis M[j, k] = <L_j, u^k> on [-1, 1]
        xq, wq = leggauss(p + 1)
        wq = wq / 2.0
        sn = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        leg_1d = legvander(xq, p) * sn[None, :]
        mon_1d = np.vander(xq, N=p + 1, increasing=True)
        m1d = (leg_1d * wq[:, None]).T @ mon_1d  # (p+1, p+1), exact

        # Exact 3D L2([-1,1]^3) coefficient matrix for Taylor monomials
        c_tay_full = (
            m1d[ia[:, None], ia[None, :]]
            * m1d[ib[:, None], ib[None, :]]
            * m1d[ig[:, None], ig[None, :]]
        )
        c_tay_harm = c_tay_full @ q_tay

        # Exact conditioning: full Taylor (p <= 20), harmonic Taylor, Legendre,
        # and Wave-14d L2(B^3) recurrence
        tay_full_raw: float | None
        tay_full_eq: float | None
        if p <= 20:
            tay_full_raw, tay_full_eq = _svd_conds(c_tay_full)
        else:
            tay_full_raw = None
            tay_full_eq = None
        tay_harm_raw, tay_harm_eq = _svd_conds(c_tay_harm)
        leg_raw, leg_eq = _svd_conds(q_leg)
        rec_rep = measure_basis_conditioning("laplace", p, dim=3)

        # Collocation evaluations for apples-to-apples List-2 fit accuracy
        vx_q = np.vander(qpts[:, 0], N=p + 1, increasing=True)
        vy_q = np.vander(qpts[:, 1], N=p + 1, increasing=True)
        vz_q = np.vander(qpts[:, 2], N=p + 1, increasing=True)
        vtay_q = vx_q[:, ia] * vy_q[:, ib] * vz_q[:, ig]

        vx_t = np.vander(tpts[:, 0], N=p + 1, increasing=True)
        vy_t = np.vander(tpts[:, 1], N=p + 1, increasing=True)
        vz_t = np.vander(tpts[:, 2], N=p + 1, increasing=True)
        vtay_t = vx_t[:, ia] * vy_t[:, ib] * vz_t[:, ig]

        vtay_h_q = vtay_q @ q_tay
        vtay_h_t = vtay_t @ q_tay

        lx_q = legvander(qpts[:, 0], p) * sn[None, :]
        ly_q = legvander(qpts[:, 1], p) * sn[None, :]
        lz_q = legvander(qpts[:, 2], p) * sn[None, :]
        vleg_q = (lx_q[:, ia] * ly_q[:, ib] * lz_q[:, ig]) @ q_leg

        lx_t = legvander(tpts[:, 0], p) * sn[None, :]
        ly_t = legvander(tpts[:, 1], p) * sn[None, :]
        lz_t = legvander(tpts[:, 2], p) * sn[None, :]
        vleg_t = (lx_t[:, ia] * ly_t[:, ib] * lz_t[:, ig]) @ q_leg

        r_cube = math.sqrt(3.0)
        vrec_q = eval_laplace_3d(
            qpts, p, radius=r_cube, normalization="orthonormal_ball"
        )
        vrec_t = eval_laplace_3d(
            tpts, p, radius=r_cube, normalization="orthonormal_ball"
        )

        tay_full_err: float | None = (
            _fit_err(vtay_q, vtay_t) if p <= 20 else None
        )
        rows.append(
            {
                "order": p,
                "n_full": int(ids.shape[0]),
                "n_modes": (p + 1) * (p + 1),
                "taylor_full_cond_raw": tay_full_raw,
                "taylor_full_cond_eq": tay_full_eq,
                "taylor_full_rel_err": tay_full_err,
                "taylor_harm_cond_raw": tay_harm_raw,
                "taylor_harm_cond_eq": tay_harm_eq,
                "taylor_harm_rel_err": _fit_err(vtay_h_q, vtay_h_t),
                "legendre_cube_cond_raw": leg_raw,
                "legendre_cube_cond_eq": leg_eq,
                "legendre_cube_rel_err": _fit_err(vleg_q, vleg_t),
                "recurrence_ball_cond": rec_rep.cond_ball,
                "recurrence_cube_cond_raw": rec_rep.cond_cube,
                "recurrence_cube_cond_eq": rec_rep.cond_cube_equilibrated,
                "recurrence_cube_rel_err": _fit_err(vrec_q, vrec_t),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Optional pyfmmlib Fortran Benchmark (l3dformmp / l3dtaeval_vec)
# ---------------------------------------------------------------------------

_PYFMMLIB_SUBPROC_CODE = r"""
import json, math, sys, time
import numpy as np
import pyfmmlib

cfg = json.loads(sys.argv[1])
n_boxes = int(cfg["n_boxes"])
pts_per_box = int(cfg["pts_per_box"])
orders = [int(p) for p in cfg["orders"]]
n_pts = n_boxes * pts_per_box

rng = np.random.default_rng(202612)
centers = rng.uniform(-10.0, 10.0, size=(n_boxes, 3))
half_h = 0.25
rscale = math.sqrt(3.0) * half_h
pts_rel = rng.uniform(-half_h, half_h, size=(n_boxes, pts_per_box, 3))
pts = centers[:, None, :] + pts_rel
charges = rng.standard_normal((n_boxes, pts_per_box)).astype(np.complex128)

# Pre-transpose to Fortran-contiguous (3, pts_per_box) per box
src_f = [np.asfortranarray(pts[b].T) for b in range(n_boxes)]
chg_f = [np.asfortranarray(charges[b]) for b in range(n_boxes)]
ctr_f = [np.asfortranarray(centers[b]) for b in range(n_boxes)]

out = []
for p in orders:
    expns = [
        np.asfortranarray(
            rng.standard_normal((p + 1, 2 * p + 1))
            + 1j * rng.standard_normal((p + 1, 2 * p + 1))
        )
        for _ in range(n_boxes)
    ]
    # Warm up on 8 boxes
    for b in range(min(8, n_boxes)):
        pyfmmlib.l3dformmp(rscale, src_f[b], chg_f[b], ctr_f[b], p)
        pyfmmlib.l3dtaeval_vec(rscale, ctr_f[b], expns[b], src_f[b], 0)

    # Time single-thread per-box Fortran calls (scale cleanly from subset if huge)
    nb_run = min(n_boxes, 1024 if p <= 20 else 512)
    scale = float(n_boxes) / float(nb_run)

    t0 = time.perf_counter()
    for b in range(nb_run):
        pyfmmlib.l3dformmp(rscale, src_f[b], chg_f[b], ctr_f[b], p)
    t_p2m = (time.perf_counter() - t0) * scale

    t0 = time.perf_counter()
    for b in range(nb_run):
        pyfmmlib.l3dtaeval_vec(rscale, ctr_f[b], expns[b], src_f[b], 0)
    t_l2p = (time.perf_counter() - t0) * scale

    out.append({
        "order": p,
        "n_pts": n_pts,
        "n_boxes": n_boxes,
        "threads": 1,
        "pyfmmlib_l3dformmp_ms": t_p2m * 1e3,
        "pyfmmlib_l3dtaeval_ms": t_l2p * 1e3,
    })

print(json.dumps(out))
"""


def _maybe_run_pyfmmlib(
    py_exe: str | None,
    n_boxes: int,
    pts_per_box: int,
    orders: tuple[int, ...],
) -> list[dict[str, Any]] | None:
    """Run optional ``pyfmmlib`` Fortran timing if available."""
    exe = py_exe or sys.executable
    probe = subprocess.run(
        [exe, "-c", "import pyfmmlib"],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        return None
    cfg = json.dumps(
        {
            "n_boxes": n_boxes,
            "pts_per_box": pts_per_box,
            "orders": list(orders),
        }
    )
    res = subprocess.run(
        [exe, "-c", _PYFMMLIB_SUBPROC_CODE, cfg],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)


def _time_min_median(fn: Any, repeats: int = 7) -> tuple[float, float]:
    """Warm up twice, then run *repeats* times and return ``(min_s, median_s)``."""
    fn()
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return float(times[0]), float(times[len(times) // 2])


def run_benchmark(
    *,
    n_boxes: int = 4096,
    pts_per_box: int = 64,
    orders: tuple[int, ...] = (8, 12, 16, 20, 24, 32),
    repeats: int = 7,
    hardware_label: str = "64-core AVX-512 CPU (32 threads)",
    pyfmmlib_python: str | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the full Wave-14d apples-to-apples 32T AVX-512 C vs C suite."""
    if pts_per_box % 8 != 0:
        raise ValueError("pts_per_box must be a multiple of 8 for AVX-512 parity.")
    n_pts = n_boxes * pts_per_box
    n_ch = pts_per_box // 8
    rng = np.random.default_rng(202612)

    lib = _compile_c_baselines()
    parity_errors = _verify_c_baselines(lib, order=8)
    print(f"C baseline parity verified (< 1e-12): {parity_errors}", flush=True)

    box_starts = np.arange(0, n_pts, pts_per_box, dtype=np.int64)
    box_ends = box_starts + pts_per_box
    centers = rng.uniform(-10.0, 10.0, size=(n_boxes, 3))
    half_h = 0.25
    radii = np.full(n_boxes, math.sqrt(3.0) * half_h, dtype=np.float64)
    pts_rel = rng.uniform(-half_h, half_h, size=(n_pts, 3))
    pts = np.repeat(centers, pts_per_box, axis=0) + pts_rel

    # Identical (n_boxes, n_ch, 8) SoA chunk layouts for all C baselines
    pts_unit_soa = (pts_rel / half_h).reshape(n_boxes, n_ch, 8, 3)
    ux = np.ascontiguousarray(pts_unit_soa[:, :, :, 0], dtype=np.float64)
    uy = np.ascontiguousarray(pts_unit_soa[:, :, :, 1], dtype=np.float64)
    uz = np.ascontiguousarray(pts_unit_soa[:, :, :, 2], dtype=np.float64)

    pts_ball_soa = (pts_rel / (math.sqrt(3.0) * half_h)).reshape(
        n_boxes, n_ch, 8, 3
    )
    bx = np.ascontiguousarray(pts_ball_soa[:, :, :, 0], dtype=np.float64)
    by = np.ascontiguousarray(pts_ball_soa[:, :, :, 1], dtype=np.float64)
    bz = np.ascontiguousarray(pts_ball_soa[:, :, :, 2], dtype=np.float64)

    charges = rng.standard_normal(n_pts)
    q_soa = np.ascontiguousarray(
        charges.reshape(n_boxes, n_ch, 8), dtype=np.float64
    )
    dipoles = rng.standard_normal((n_pts, 3))
    chunks = pack_csr_box_chunks(
        box_starts, box_ends, centers, radii, pts, vec_w=8, dtype=np.float64
    )

    a_aniso = np.array([[2.0, 0.35, -0.2], [0.35, 1.5, 0.25], [-0.2, 0.25, 1.8]])
    sym_cd = detect_pde_symmetry(
        "convection_diffusion",
        dim=3,
        drift=[0.8, -0.5, 0.4],
        anisotropy=a_aniso,
    )

    pot_buf = np.empty((n_boxes, n_ch, 8), dtype=np.float64)

    scattered_results: list[dict[str, Any]] = []
    for p in orders:
        n_modes = (p + 1) * (p + 1)
        n_full = (p + 1) * (p + 2) * (p + 3) // 6
        loc = np.ascontiguousarray(
            rng.standard_normal((n_boxes, n_modes)), dtype=np.float64
        )
        loc_full_in = np.ascontiguousarray(
            rng.standard_normal((n_boxes, n_full)), dtype=np.float64
        )
        mp_full_buf = np.empty((n_boxes, n_full), dtype=np.float64)
        loc_full_buf = np.empty((n_boxes, n_full), dtype=np.float64)
        mp_modes_buf = np.empty((n_boxes, n_modes), dtype=np.float64)

        q_leg, _ = build_legendre_laplace_3d_nullspace(p)
        q_leg_t = np.ascontiguousarray(q_leg.T)
        q_tay, _ = build_taylor_laplace_3d_nullspace(p)
        q_tay_t = np.ascontiguousarray(q_tay.T)
        leg_a, leg_b = _legendre_recurrence_1d_tables(p)
        sph_a, sph_b, sph_sc, sph_sub = _sphcoord_schmidt_tables(p)

        # ---- (1) Taylor Monomials (32T AVX-512 C + optional 32T BLAS Q) ----
        t_tay_full_p2m, _ = _time_min_median(
            lambda p=p, n_full=n_full, out=mp_full_buf: lib.c_taylor_p2m_3d(
                _dp(ux),
                _dp(uy),
                _dp(uz),
                _dp(q_soa),
                _dp(out),
                n_boxes,
                n_ch,
                p,
                n_full,
            ),
            repeats=repeats,
        )
        t_tay_full_l2p, _ = _time_min_median(
            lambda p=p, n_full=n_full, loc_full_in=loc_full_in: (
                lib.c_taylor_l2p_3d(
                    _dp(ux),
                    _dp(uy),
                    _dp(uz),
                    _dp(loc_full_in),
                    _dp(pot_buf),
                    n_boxes,
                    n_ch,
                    p,
                    n_full,
                )
            ),
            repeats=repeats,
        )
        t_tay_gemm_p2m, _ = _time_min_median(
            lambda a=mp_full_buf, b=q_tay, out=mp_modes_buf: np.matmul(
                a, b, out=out
            ),
            repeats=repeats,
        )
        t_tay_gemm_l2p, _ = _time_min_median(
            lambda a=loc, b=q_tay_t, out=loc_full_buf: np.matmul(a, b, out=out),
            repeats=repeats,
        )
        t_tay_harm_p2m = t_tay_full_p2m + t_tay_gemm_p2m
        t_tay_harm_l2p = t_tay_full_l2p + t_tay_gemm_l2p

        # ---- (2) Orthonormal L2(cube) Legendre (32T AVX-512 C + 32T BLAS) ----
        t_leg_kern_p2m, _ = _time_min_median(
            lambda p=p, n_full=n_full, la=leg_a, lb=leg_b, out=mp_full_buf: (
                lib.c_legendre_p2m_3d(
                    _dp(ux),
                    _dp(uy),
                    _dp(uz),
                    _dp(q_soa),
                    _dp(la),
                    _dp(lb),
                    _dp(out),
                    n_boxes,
                    n_ch,
                    p,
                    n_full,
                )
            ),
            repeats=repeats,
        )
        t_leg_gemm_p2m, _ = _time_min_median(
            lambda a=mp_full_buf, b=q_leg, out=mp_modes_buf: np.matmul(
                a, b, out=out
            ),
            repeats=repeats,
        )
        t_leg_c_p2m = t_leg_kern_p2m + t_leg_gemm_p2m

        t_leg_gemm_l2p, _ = _time_min_median(
            lambda a=loc, b=q_leg_t, out=loc_full_buf: np.matmul(a, b, out=out),
            repeats=repeats,
        )
        t_leg_kern_l2p, _ = _time_min_median(
            lambda p=p, n_full=n_full, la=leg_a, lb=leg_b, inp=loc_full_buf: (
                lib.c_legendre_l2p_3d(
                    _dp(ux),
                    _dp(uy),
                    _dp(uz),
                    _dp(la),
                    _dp(lb),
                    _dp(inp),
                    _dp(pot_buf),
                    n_boxes,
                    n_ch,
                    p,
                    n_full,
                )
            ),
            repeats=repeats,
        )
        t_leg_c_l2p = t_leg_gemm_l2p + t_leg_kern_l2p

        # ---- (3a) Classic Spherical-Coord (r, theta, phi) Schmidt (32T C) ----
        t_sph_p2m, _ = _time_min_median(
            lambda p=p, a=sph_a, b=sph_b, sc=sph_sc, sb=sph_sub, out=mp_modes_buf: (
                lib.c_sphcoord_schmidt_p2m_3d(
                    _dp(bx),
                    _dp(by),
                    _dp(bz),
                    _dp(q_soa),
                    _dp(a),
                    _dp(b),
                    _dp(sc),
                    _dp(sb),
                    _dp(out),
                    n_boxes,
                    n_ch,
                    p,
                )
            ),
            repeats=repeats,
        )
        t_sph_l2p, _ = _time_min_median(
            lambda p=p, a=sph_a, b=sph_b, sc=sph_sc, sb=sph_sub, loc=loc: (
                lib.c_sphcoord_schmidt_l2p_3d(
                    _dp(bx),
                    _dp(by),
                    _dp(bz),
                    _dp(a),
                    _dp(b),
                    _dp(sc),
                    _dp(sb),
                    _dp(loc),
                    _dp(pot_buf),
                    n_boxes,
                    n_ch,
                    p,
                )
            ),
            repeats=repeats,
        )

        # ---- (3b) Trig-Free Cartesian Schmidt (ExpM2L basis, Loopty 32T C) ---
        t_sch_p2m, _ = _time_min_median(
            lambda p=p: p2m_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                normalization="schmidt",
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_sch_l2p, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                normalization="schmidt",
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        # ---- (4) Wave-14d Generalized Recurrence (Loopty 32T AVX-512 C) ------
        t_p2m, _ = _time_min_median(
            lambda p=p: p2m_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                normalization="orthonormal_ball",
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_laplace_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                normalization="orthonormal_ball",
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_g, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_laplace_grad_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_p2m_d, _ = _time_min_median(
            lambda p=p: p2m_laplace_dipole_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                dipoles,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_p2m_h, _ = _time_min_median(
            lambda p=p: p2m_helmholtz_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_h, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_helmholtz_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_p2m_y, _ = _time_min_median(
            lambda p=p: p2m_yukawa_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_y, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_yukawa_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                2.5,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_p2m_cd, _ = _time_min_median(
            lambda p=p: p2m_anisotropic_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                charges,
                p,
                sym_cd,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_cd, _ = _time_min_median(
            lambda p=p, loc=loc: l2p_anisotropic_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc,
                p,
                sym_cd,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        n_st = sum(stokes_3d_mode_slices(p))
        loc_st = rng.standard_normal((n_boxes, n_st))
        t_p2m_st, _ = _time_min_median(
            lambda p=p: p2m_stokes_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                dipoles,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )
        t_l2p_st, _ = _time_min_median(
            lambda p=p, loc_st=loc_st: l2p_stokes_3d(
                box_starts,
                box_ends,
                centers,
                radii,
                pts,
                loc_st,
                p,
                backend="loopty-c",
                chunks=chunks,
            ),
            repeats=repeats,
        )

        entry: dict[str, Any] = {
            "order": p,
            "n_modes": n_modes,
            "n_full": n_full,
            "n_pts": n_pts,
            "n_boxes": n_boxes,
            # (1) Taylor C
            "taylor_full_c_p2m_ms": t_tay_full_p2m * 1e3,
            "taylor_full_c_l2p_ms": t_tay_full_l2p * 1e3,
            "taylor_harm_c_p2m_ms": t_tay_harm_p2m * 1e3,
            "taylor_harm_c_l2p_ms": t_tay_harm_l2p * 1e3,
            # (2) Legendre C + BLAS
            "legendre_c_p2m_ms": t_leg_c_p2m * 1e3,
            "legendre_c_p2m_kern_ms": t_leg_kern_p2m * 1e3,
            "legendre_c_p2m_gemm_ms": t_leg_gemm_p2m * 1e3,
            "legendre_c_l2p_ms": t_leg_c_l2p * 1e3,
            "legendre_c_l2p_kern_ms": t_leg_kern_l2p * 1e3,
            "legendre_c_l2p_gemm_ms": t_leg_gemm_l2p * 1e3,
            # (3a) Spherical-coord Schmidt C
            "sphcoord_schmidt_c_p2m_ms": t_sph_p2m * 1e3,
            "sphcoord_schmidt_c_l2p_ms": t_sph_l2p * 1e3,
            # (3b) Trig-free Cartesian Schmidt (ExpM2L) Loopty C
            "cartesian_schmidt_c_p2m_ms": t_sch_p2m * 1e3,
            "cartesian_schmidt_c_l2p_ms": t_sch_l2p * 1e3,
            # (4) Wave-14d Generalized Spherical Harmonics Recurrence
            "laplace_p2m_ms": t_p2m * 1e3,
            "laplace_l2p_ms": t_l2p * 1e3,
            "laplace_p2m_mpts_s": (n_pts / t_p2m) * 1e-6,
            "laplace_l2p_mpts_s": (n_pts / t_l2p) * 1e-6,
            "laplace_grad_l2p_ms": t_l2p_g * 1e3,
            "laplace_dipole_p2m_ms": t_p2m_d * 1e3,
            "helmholtz_p2m_ms": t_p2m_h * 1e3,
            "helmholtz_l2p_ms": t_l2p_h * 1e3,
            "yukawa_p2m_ms": t_p2m_y * 1e3,
            "yukawa_l2p_ms": t_l2p_y * 1e3,
            "aniso_cd_p2m_ms": t_p2m_cd * 1e3,
            "aniso_cd_l2p_ms": t_l2p_cd * 1e3,
            "stokes_p2m_ms": t_p2m_st * 1e3,
            "stokes_l2p_ms": t_l2p_st * 1e3,
            # Apples-to-apples C vs C speedups
            "speedup_p2m_vs_taylor_full_c": t_tay_full_p2m / t_p2m,
            "speedup_l2p_vs_taylor_full_c": t_tay_full_l2p / t_l2p,
            "speedup_p2m_vs_taylor_harm_c": t_tay_harm_p2m / t_p2m,
            "speedup_l2p_vs_taylor_harm_c": t_tay_harm_l2p / t_l2p,
            "speedup_p2m_vs_legendre_c": t_leg_c_p2m / t_p2m,
            "speedup_l2p_vs_legendre_c": t_leg_c_l2p / t_l2p,
            "speedup_schmidt_p2m_vs_sphcoord_c": t_sph_p2m / t_sch_p2m,
            "speedup_schmidt_l2p_vs_sphcoord_c": t_sph_l2p / t_sch_l2p,
        }
        scattered_results.append(entry)
        print(
            f"p={p:2d} | CartLap {t_p2m * 1e3:5.2f}/{t_l2p * 1e3:5.2f}ms "
            f"| CartSch {t_sch_p2m * 1e3:5.2f}/{t_sch_l2p * 1e3:5.2f}ms "
            f"| SphCoord {t_sph_p2m * 1e3:5.2f}/{t_sph_l2p * 1e3:5.2f}ms "
            f"| TayC {t_tay_full_p2m * 1e3:5.2f}/{t_tay_full_l2p * 1e3:5.2f}ms "
            f"| LegC {t_leg_c_p2m * 1e3:5.2f}/{t_leg_c_l2p * 1e3:5.2f}ms "
            f"({t_leg_c_p2m / t_p2m:4.1f}x/{t_leg_c_l2p / t_l2p:4.1f}x)",
            flush=True,
        )

    # Optional pyfmmlib Fortran comparison
    pyfmmlib_results = _maybe_run_pyfmmlib(
        pyfmmlib_python, n_boxes, pts_per_box, orders
    )

    # Setup time & table memory: recurrence vs Legendre nullspace QR for p = 8..24
    setup_results: list[dict[str, Any]] = []
    for p in (8, 12, 16, 20, 24):
        laplace_3d_recurrence_tables.cache_clear()
        _tables_3d_2d.cache_clear()
        t0 = time.perf_counter()
        tabs = _tables_3d_2d(p)
        t_rec_setup = time.perf_counter() - t0
        rec_bytes = sum(int(arr.nbytes) for arr in tabs)

        t0 = time.perf_counter()
        q_leg, ids_leg = build_legendre_laplace_3d_nullspace(p)
        t_leg_setup = time.perf_counter() - t0
        leg_bytes = int(q_leg.nbytes + ids_leg.nbytes)

        setup_results.append(
            {
                "order": p,
                "n_modes": (p + 1) * (p + 1),
                "n_full_legendre": int(q_leg.shape[0]),
                "recurrence_setup_ms": t_rec_setup * 1e3,
                "legendre_setup_ms": t_leg_setup * 1e3,
                "setup_speedup": t_leg_setup / max(t_rec_setup, 1e-9),
                "recurrence_table_kb": rec_bytes / 1024.0,
                "legendre_basis_kb": leg_bytes / 1024.0,
                "memory_reduction": leg_bytes / max(rec_bytes, 1),
            }
        )

    # Direct like-for-like comparison vs exp_m2l.eval_regular_solid_harmonics:
    # (a) full (4096, (p+1)^2) basis table evaluation vs NumPy Cartesian rec
    # (b) full (4096,) L2P potential contraction vs compiled Schmidt L2P
    eval_pts_n = 4096
    eval_pts = rng.uniform(-0.8, 0.8, size=(eval_pts_n, 3))
    ex, ey, ez = eval_pts[:, 0], eval_pts[:, 1], eval_pts[:, 2]
    eval_n_boxes = eval_pts_n // 64
    eval_starts = np.arange(0, eval_pts_n, 64, dtype=np.int64)
    eval_ends = eval_starts + 64
    eval_ctrs = np.zeros((eval_n_boxes, 3), dtype=np.float64)
    eval_rads = np.ones(eval_n_boxes, dtype=np.float64)
    eval_chunks = pack_csr_box_chunks(
        eval_starts, eval_ends, eval_ctrs, eval_rads, eval_pts, vec_w=8
    )
    exp_m2l_compare: list[dict[str, Any]] = []
    for p in orders:
        t_exp, _ = _time_min_median(
            lambda p=p: eval_regular_solid_harmonics(p, ex, ey, ez),
            repeats=3,
        )
        t_py_rec, _ = _time_min_median(
            lambda p=p: eval_laplace_3d(eval_pts, p, normalization="schmidt"),
            repeats=3,
        )
        loc_ev = rng.standard_normal((eval_n_boxes, (p + 1) * (p + 1)))
        t_exp_l2p, _ = _time_min_median(
            lambda p=p, loc_ev=loc_ev: np.einsum(
                "bpk,bk->bp",
                eval_regular_solid_harmonics(p, ex, ey, ez).reshape(
                    eval_n_boxes, 64, -1
                ),
                loc_ev,
            ).ravel(),
            repeats=3,
        )
        t_c_l2p, _ = _time_min_median(
            lambda p=p, loc_ev=loc_ev: l2p_laplace_3d(
                eval_starts,
                eval_ends,
                eval_ctrs,
                eval_rads,
                eval_pts,
                loc_ev,
                p,
                normalization="schmidt",
                backend="loopty-c",
                chunks=eval_chunks,
            ),
            repeats=repeats,
        )
        exp_m2l_compare.append(
            {
                "order": p,
                "n_pts": eval_pts_n,
                "n_modes": (p + 1) * (p + 1),
                "exp_m2l_lpmv_ms": t_exp * 1e3,
                "cartesian_recurrence_numpy_ms": t_py_rec * 1e3,
                "exp_m2l_l2p_ms": t_exp_l2p * 1e3,
                "compiled_schmidt_l2p_ms": t_c_l2p * 1e3,
                "speedup_numpy_vs_exp_m2l": t_exp / t_py_rec,
                "speedup_compiled_l2p_vs_exp_m2l_l2p": t_exp_l2p / t_c_l2p,
            }
        )

    # Conditioning & accuracy audit: Taylor vs Legendre vs Recurrence
    basis_accuracy = _audit_taylor_legendre_recurrence_accuracy(orders)

    # Conditioning audit across p = 4 .. 36 (ball & cube)
    cond_results: list[dict[str, Any]] = []
    for p in (4, 8, 12, 16, 20, 24, 28, 32, 36):
        rep = measure_basis_conditioning("laplace", p, dim=3)
        cond_results.append(
            {
                "order": p,
                "n_modes": rep.n_modes,
                "cond_ball": rep.cond_ball,
                "cond_ball_equilibrated": rep.cond_ball_equilibrated,
                "cond_cube": rep.cond_cube,
                "cond_cube_equilibrated": rep.cond_cube_equilibrated,
            }
        )

    payload: dict[str, Any] = {
        "benchmark": "wave14d_pde_recurrence_c_vs_c",
        "hardware_label": hardware_label,
        "omp_num_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
        "n_pts": n_pts,
        "n_boxes": n_boxes,
        "pts_per_box": pts_per_box,
        "c_baseline_parity_errors": parity_errors,
        "scattered_p2m_l2p_c_vs_c": scattered_results,
        "pyfmmlib_fortran": pyfmmlib_results,
        "basis_accuracy_and_conditioning": basis_accuracy,
        "setup_and_memory": setup_results,
        "solid_harmonic_eval_vs_exp_m2l": exp_m2l_compare,
        "conditioning_laplace_3d": cond_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
    return payload


def main() -> None:
    """CLI entrypoint for the Wave-14d C vs C benchmark script."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Wave-14d apples-to-apples 32T AVX-512 C vs C benchmark."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/wave14d_pde_recurrence_bench.json"),
    )
    parser.add_argument(
        "--hardware-label",
        type=str,
        default="64-core AVX-512 CPU (32 threads)",
    )
    parser.add_argument("--n-boxes", type=int, default=4096)
    parser.add_argument("--pts-per-box", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--pyfmmlib-python", type=str, default=None)
    args = parser.parse_args()
    run_benchmark(
        n_boxes=args.n_boxes,
        pts_per_box=args.pts_per_box,
        repeats=args.repeats,
        hardware_label=args.hardware_label,
        pyfmmlib_python=args.pyfmmlib_python,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
