# SPDX-License-Identifier: MIT
"""Universal / Automatic Target-Specific O(p) Local Expansion Layer for 3D PDEs.

Provides a unified, compiled C99+OpenMP (with pure-NumPy fallback)
target-specific :math:`O(p)` local expansion layer across Volumential's
entire 3D orthonormal-sphere PDE family, together with an automatic
formula-free 1D meridian zonal extractor (:class:`AutomaticZonalExtractor`),
exact apples-to-apples compiled :math:`O(p^2)` orthonormal sphere local
expansion baselines, an explicit complexity regime selector
(:func:`select_local_expansion_strategy`), and an honest non-reducible
anisotropic control case (:func:`eval_nonreducible_cubic_kernel`).

For any :math:`O(3)`-invariant scalar kernel
:math:`G(\\|\\mathbf{u} - \\mathbf{v}\\|)` (or any PDE reducible to one by an
exact affine whitening map or exponential gauge transform), the spherical
harmonic addition theorem yields the exact algebraic identity

.. math::

    \\sum_{\\ell=0}^{p} g_{\\ell}(r, R)
    \\left[
        \\frac{4\\pi}{2\\ell + 1}
        \\sum_{m=-\\ell}^{\\ell} Y_{\\ell m}(\\hat{\\mathbf{u}})
        \\, Y_{\\ell m}(\\hat{\\mathbf{v}})
    \\right]
    \\equiv
    \\sum_{\\ell=0}^{p} g_{\\ell}(r, R)\\, P_{\\ell}(\\hat{\\mathbf{u}} \\cdot
    \\hat{\\mathbf{v}}),

collapsing the :math:`O(p^2)` local expansion to :math:`O(p)` per
source--target pair with zero extra approximation error.

Supported PDE families
----------------------
1. **3D Laplace** (:math:`\\Delta u = 0`): pole-free scaled Legendre
   :math:`S_\\ell = (r/R)^\\ell P_\\ell(t)`.
2. **3D Yukawa** (:math:`(-\\Delta + \\kappa^2) u = 0`): unconditionally
   stable continued-fraction spherical Bessel ratio
   :math:`(2\\ell+1) i_\\ell(\\kappa r) \\tilde{k}_\\ell(\\kappa R) P_\\ell(t)`.
3. **3D Helmholtz** (:math:`(\\Delta + k^2) u = 0`): Miller-downward
   :math:`j_\\ell` and upward :math:`y_\\ell` giving full-FP64
   :math:`(2\\ell+1) j_\\ell(k r) h_\\ell^{(1)}(k R) P_\\ell(t)`.
4. **3D Biharmonic** (:math:`\\Delta^2 u = 0`): exact 2-mode Almansi/Legendre
   recurrence.
5. **3D Modified Biharmonic / Brinkman**
   (:math:`\\Delta(\\Delta - \\kappa^2) u = 0`): exact Laplace minus Yukawa.
6. **Rotated 3D Anisotropic Diffusion**
   (:math:`-\\nabla \\cdot (A \\nabla u) = 0`): exact whitening
   :math:`\\tilde{\\mathbf{x}} = A^{-1/2} \\mathbf{x}` to :math:`O(p)` Laplace.
7. **3D Advection--Diffusion**
   (:math:`-\\Delta u + 2\\mathbf{b} \\cdot \\nabla u = 0`): exact gauge
   factor :math:`e^{\\mathbf{b} \\cdot (\\mathbf{x} - \\mathbf{y})}` to
   :math:`O(p)` Yukawa with :math:`\\kappa = \\|\\mathbf{b}\\|`.
8. **3D Stokes (Stokeslet) & 3D Navier Linear Elasticity (Kelvinlet)**:
   exact symmetric, divergence-free/Navier-nullspace :math:`3 \\times 3`
   zonal tensor recurrence from :math:`S_\\ell, D_\\ell, E_\\ell` using 4
   scalar accumulators.
9. **Black-Box Radial Kernels**:
   **Fractional Laplacian** (:math:`G_s(r) = c_s r^{2s - 3}`, exact
   :math:`O(p)` Gegenbauer recurrence :math:`C_\\ell^{(3/2-s)}(t)`) and
   **Windowed RKE / DMK Smooth Kernel**
   (:math:`\\operatorname{erf}(r/\\sigma)/(4\\pi r)`,
   extracted formula-free via :class:`AutomaticZonalExtractor` with zero
   runtime quadrature).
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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy import special


try:
    from volumential.fmm.nonclassical_pde_fmm import (
        DEFAULT_ADVECTION_DRIFT,
        DEFAULT_ANISOTROPIC_EIGENVALUES,
        DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
        DEFAULT_NAVIER_MU,
        DEFAULT_NAVIER_NU,
        _default_rotation_3d,
    )
except ImportError:
    DEFAULT_ANISOTROPIC_EIGENVALUES: tuple[float, float, float] = (1.0, 4.0, 9.0)
    DEFAULT_ADVECTION_DRIFT: tuple[float, float, float] = (1.2, -0.8, 1.5)
    DEFAULT_MODIFIED_BIHARMONIC_KAPPA: float = 2.0
    DEFAULT_NAVIER_MU: float = 1.0
    DEFAULT_NAVIER_NU: float = 0.3

    def _default_rotation_3d() -> np.ndarray:
        """Return a deterministic non-axis-aligned proper rotation in SO(3)."""
        a, b, c = 0.7, 0.6, 0.5
        ca, sa = math.cos(a), math.sin(a)
        cb, sb = math.cos(b), math.sin(b)
        cc, sc = math.cos(c), math.sin(c)
        rz = np.array(
            [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        ry = np.array(
            [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64
        )
        rx = np.array(
            [[1.0, 0.0, 0.0], [0.0, cc, -sc], [0.0, sc, cc]], dtype=np.float64
        )
        return np.ascontiguousarray(rz @ ry @ rx, dtype=np.float64)


#: Supported 3D PDE family identifiers.
UniversalPDEKind = Literal[
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
    "stokes",
    "navier_elasticity",
    "fractional_laplacian",
    "windowed_rke_erf",
]

#: Continuous symmetry class determining whether 1D zonal collapse applies.
PDESymmetryKind = Literal[
    "isotropic",
    "affine_isotropic",
    "gauge_isotropic",
    "non_reducible",
]

#: Selected local-expansion execution strategy.
LocalExpansionStrategy = Literal["target_specific", "shared_ball"]

#: Ordered tuple of all supported PDE kernels in this module.
ALL_UNIVERSAL_PDE_KINDS: tuple[UniversalPDEKind, ...] = (
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
    "stokes",
    "navier_elasticity",
    "fractional_laplacian",
    "windowed_rke_erf",
)

#: Default screening parameter for 3D Yukawa.
DEFAULT_YUKAWA_KAPPA: float = 2.0

#: Default wavenumber for 3D Helmholtz.
DEFAULT_HELMHOLTZ_WAVENUMBER: float = 2.5

#: Default fractional order :math:`s \\in (0, 3/2)` for 3D fractional Laplacian.
DEFAULT_FRACTIONAL_S: float = 0.5

#: Default Gaussian smoothing length :math:`\\sigma` for the windowed RKE kernel.
DEFAULT_WINDOWED_RKE_SIGMA: float = 0.55

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Compiled C99 + OpenMP Kernel Source
# ---------------------------------------------------------------------------

_C_SOURCE: str = r"""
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

#define INV_4PI 0.0795774715459476678844418816862571810
#define INV_8PI 0.0397887357729738339422209408431285905
#define MAX_P_STACK 64

/* =========================================================================
 * Helper: Unconditionally stable Yukawa target ratios r_l(z) = i_l/i_{l-1}
 * and scaled i0_bar(z) = exp(-z) * i_0(z).
 * ========================================================================= */
static void yukawa_target_ratios(
    double z, int p, double *r_rat, double *i0_bar_out
) {
    if (z <= 1e-14) {
        *i0_bar_out = 1.0;
        for (int l = 0; l <= p; ++l) {
            r_rat[l] = 0.0;
        }
        return;
    }
    if (z < 1e-4) {
        double z2 = z * z;
        *i0_bar_out = exp(-z) * (1.0 + z2 * (1.0 / 6.0 + z2 / 120.0));
    } else {
        *i0_bar_out = (-expm1(-2.0 * z)) / (2.0 * z);
    }
    int l_start = p + 36;
    int z_pad = (int)(1.5 * z) + 36;
    if (z_pad > l_start) l_start = z_pad;
    double r_next = 0.0;
    r_rat[0] = 0.0;
    for (int l = l_start; l >= 1; --l) {
        double rl = z / ((double)(2 * l + 1) + z * r_next);
        if (l <= p) {
            r_rat[l] = rl;
        }
        r_next = rl;
    }
}

/* =========================================================================
 * Helper: Full-FP64 spherical Bessel j_l(z) via downward Miller recurrence.
 * ========================================================================= */
static void spherical_jn_all(double z, int p, double *jl) {
    if (z <= 1e-14) {
        jl[0] = 1.0;
        for (int l = 1; l <= p; ++l) jl[l] = 0.0;
        return;
    }
    if (z < 1e-5) {
        double z2 = z * z;
        double term = 1.0;
        for (int l = 0; l <= p; ++l) {
            if (l > 0) term *= z / (double)(2 * l + 1);
            double c1 = 2.0 * (double)(2 * l + 3);
            double c2 = c1 * 4.0 * (double)(2 * l + 5);
            jl[l] = term * (1.0 - z2 / c1 + (z2 * z2) / c2);
        }
        return;
    }
    int l_start = p + 32;
    int z_pad = (int)(1.4 * z) + 32;
    if (z_pad > l_start) l_start = z_pad;

    double f_next = 0.0;
    double f_curr = 1e-30;
    double inv_z = 1.0 / z;
    double f0 = 0.0, f1 = 0.0;

    for (int l = l_start; l >= 1; --l) {
        if (l <= p) jl[l] = f_curr;
        if (l == 1) f1 = f_curr;
        double f_prev = (double)(2 * l + 1) * inv_z * f_curr - f_next;
        if (fabs(f_prev) > 1e100) {
            double sc = 1e-100;
            f_prev *= sc;
            f_curr *= sc;
            f1 *= sc;
            for (int k = l; k <= p; ++k) jl[k] *= sc;
        }
        f_next = f_curr;
        f_curr = f_prev;
    }
    f0 = f_curr;
    jl[0] = f0;

    double s = sin(z), c = cos(z);
    double j0 = s * inv_z;
    double j1 = (s * inv_z - c) * inv_z;
    double scale = (fabs(f0) >= fabs(f1)) ? (j0 / f0) : (j1 / f1);
    for (int l = 0; l <= p; ++l) {
        jl[l] *= scale;
    }
}

/* =========================================================================
 * Helper: Full-FP64 spherical Neumann y_l(z) via stable upward recurrence.
 * ========================================================================= */
static void spherical_yn_all(double z, int p, double *yl) {
    double inv_z = 1.0 / z;
    double s = sin(z), c = cos(z);
    yl[0] = -c * inv_z;
    if (p == 0) return;
    yl[1] = (-c * inv_z - s) * inv_z;
    for (int l = 1; l < p; ++l) {
        yl[l + 1] = (double)(2 * l + 1) * inv_z * yl[l] - yl[l - 1];
    }
}

/* =========================================================================
 * Helper: Real Schmidt semi-normalized solid harmonics Phi_{l,m}(x, y, z)
 * for 0 <= l <= p, packed at index l*l + (l + m), and optional Cartesian
 * gradient grad_Phi via exact index-shift identities.
 * ========================================================================= */
static void eval_solid_harmonics(
    double x, double y, double z, int p,
    double *ar_buf, double *ai_buf,
    double *phi, double *gx, double *gy, double *gz
) {
    int stride = p + 1;
    double r2 = x * x + y * y + z * z;
    ar_buf[0] = 1.0;
    ai_buf[0] = 0.0;

    for (int m = 1; m <= p; ++m) {
        double c = sqrt((double)(2 * m - 1) / (double)(2 * m));
        double pr = ar_buf[(m - 1) * stride + (m - 1)];
        double pi = ai_buf[(m - 1) * stride + (m - 1)];
        ar_buf[m * stride + m] = c * (x * pr - y * pi);
        ai_buf[m * stride + m] = c * (x * pi + y * pr);
    }
    for (int m = 0; m < p; ++m) {
        double c = sqrt((double)(2 * m + 1));
        ar_buf[(m + 1) * stride + m] = c * z * ar_buf[m * stride + m];
        ai_buf[(m + 1) * stride + m] = c * z * ai_buf[m * stride + m];
    }
    for (int m = 0; m < p - 1; ++m) {
        for (int l = m + 2; l <= p; ++l) {
            double c1 = (double)(2 * l - 1);
            double c2 = sqrt((double)((l - 1) * (l - 1) - m * m));
            double inv_d = 1.0 / sqrt((double)(l * l - m * m));
            int i0 = l * stride + m;
            int i1 = (l - 1) * stride + m;
            int i2 = (l - 2) * stride + m;
            ar_buf[i0] = (c1 * z * ar_buf[i1] - c2 * r2 * ar_buf[i2]) * inv_d;
            ai_buf[i0] = (c1 * z * ai_buf[i1] - c2 * r2 * ai_buf[i2]) * inv_d;
        }
    }

    const double sq2 = 1.4142135623730950488;
    for (int l = 0; l <= p; ++l) {
        int base = l * l + l;
        phi[base] = ar_buf[l * stride];
        for (int m = 1; m <= l; ++m) {
            phi[base + m] = sq2 * ar_buf[l * stride + m];
            phi[base - m] = sq2 * ai_buf[l * stride + m];
        }
    }

    if (gx == NULL) return;

    for (int l = 0; l <= p; ++l) {
        int base = l * l + l;
        for (int m = 0; m <= l; ++m) {
            double azr = 0.0, azi = 0.0;
            if (l - 1 >= m) {
                double cz = sqrt((double)(l * l - m * m));
                azr = cz * ar_buf[(l - 1) * stride + m];
                azi = cz * ai_buf[(l - 1) * stride + m];
            }
            double apr = 0.0, api = 0.0;
            if (l - m >= 2) {
                double cp = -sqrt((double)((l - m) * (l - m - 1)));
                apr = cp * ar_buf[(l - 1) * stride + (m + 1)];
                api = cp * ai_buf[(l - 1) * stride + (m + 1)];
            }
            double amr = 0.0, ami = 0.0;
            if (m == 0) {
                if (l >= 2) {
                    double cm = -sqrt((double)(l * (l - 1)));
                    amr = cm * ar_buf[(l - 1) * stride + 1];
                    ami = -cm * ai_buf[(l - 1) * stride + 1];
                }
            } else {
                double cm = sqrt((double)((l + m) * (l + m - 1)));
                amr = cm * ar_buf[(l - 1) * stride + (m - 1)];
                ami = cm * ai_buf[(l - 1) * stride + (m - 1)];
            }
            double axr = 0.5 * (apr + amr);
            double axi = 0.5 * (api + ami);
            /* ay = -0.5i * (ap - am) */
            double ayr = 0.5 * (api - ami);
            double ayi = -0.5 * (apr - amr);

            if (m == 0) {
                gx[base] = axr;
                gy[base] = ayr;
                gz[base] = azr;
            } else {
                gx[base + m] = sq2 * axr;
                gy[base + m] = sq2 * ayr;
                gz[base + m] = sq2 * azr;
                gx[base - m] = sq2 * axi;
                gy[base - m] = sq2 * ayi;
                gz[base - m] = sq2 * azi;
            }
        }
    }
}

/* Helper to read A_{l,m} for signed m in [-l, l] */
static inline void get_A_signed(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l < 0 || m > l || m < -l) {
        *re = 0.0;
        *im = 0.0;
        return;
    }
    if (m >= 0) {
        *re = ar[l * stride + m];
        *im = ai[l * stride + m];
    } else {
        int am = -m;
        double sgn = (am & 1) ? -1.0 : 1.0;
        *re = sgn * ar[l * stride + am];
        *im = -sgn * ai[l * stride + am];
    }
}

static inline void get_dz_A(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l - 1 < abs(m)) { *re = 0.0; *im = 0.0; return; }
    double c = sqrt((double)(l * l - m * m));
    double rr, ii;
    get_A_signed(ar, ai, stride, l - 1, m, &rr, &ii);
    *re = c * rr;
    *im = c * ii;
}

static inline void get_dp_A(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l - 1 < abs(m + 1)) { *re = 0.0; *im = 0.0; return; }
    double c = -sqrt((double)((l - m) * (l - m - 1)));
    double rr, ii;
    get_A_signed(ar, ai, stride, l - 1, m + 1, &rr, &ii);
    *re = c * rr;
    *im = c * ii;
}

static inline void get_dm_A(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l - 1 < abs(m - 1)) { *re = 0.0; *im = 0.0; return; }
    double c = sqrt((double)((l + m) * (l + m - 1)));
    double rr, ii;
    get_A_signed(ar, ai, stride, l - 1, m - 1, &rr, &ii);
    *re = c * rr;
    *im = c * ii;
}

static void eval_solid_harmonics_hess(
    double x, double y, double z, int p,
    double *ar_buf, double *ai_buf,
    double *phi, double *gx, double *gy, double *gz,
    double *hxx, double *hxy, double *hxz,
    double *hyy, double *hyz, double *hzz
) {
    eval_solid_harmonics(x, y, z, p, ar_buf, ai_buf, phi, gx, gy, gz);
    int stride = p + 1;
    const double sq2 = 1.4142135623730950488;

    for (int l = 0; l <= p; ++l) {
        int base = l * l + l;
        for (int m = 0; m <= l; ++m) {
            double azzr = 0.0, azzi = 0.0;
            double apzr = 0.0, apzi = 0.0;
            double amzr = 0.0, amzi = 0.0;
            if (l - 1 >= m) {
                double cz = sqrt((double)(l * l - m * m));
                double r0, i0;
                get_dz_A(ar_buf, ai_buf, stride, l - 1, m, &r0, &i0);
                azzr = cz * r0; azzi = cz * i0;
                get_dp_A(ar_buf, ai_buf, stride, l - 1, m, &r0, &i0);
                apzr = cz * r0; apzi = cz * i0;
                get_dm_A(ar_buf, ai_buf, stride, l - 1, m, &r0, &i0);
                amzr = cz * r0; amzi = cz * i0;
            }
            double axzr = 0.5 * (apzr + amzr);
            double axzi = 0.5 * (apzi + amzi);
            double ayzr = 0.5 * (apzi - amzi);
            double ayzi = -0.5 * (apzr - amzr);

            double appr = 0.0, appi = 0.0;
            if (l - m >= 2) {
                double cp = -sqrt((double)((l - m) * (l - m - 1)));
                double r0, i0;
                get_dp_A(ar_buf, ai_buf, stride, l - 1, m + 1, &r0, &i0);
                appr = cp * r0; appi = cp * i0;
            }
            double ammr = 0.0, ammi = 0.0;
            double apmr = 0.0, apmi = 0.0;
            if (l + m >= 2) {
                double cm = sqrt((double)((l + m) * (l + m - 1)));
                double r0, i0;
                get_dm_A(ar_buf, ai_buf, stride, l - 1, m - 1, &r0, &i0);
                ammr = cm * r0; ammi = cm * i0;
                get_dp_A(ar_buf, ai_buf, stride, l - 1, m - 1, &r0, &i0);
                apmr = cm * r0; apmi = cm * i0;
            }
            double axxr = 0.25 * (appr + 2.0 * apmr + ammr);
            double axxi = 0.25 * (appi + 2.0 * apmi + ammi);
            double ayyr = -0.25 * (appr - 2.0 * apmr + ammr);
            double ayyi = -0.25 * (appi - 2.0 * apmi + ammi);
            /* axy = -0.25i * (app - amm) */
            double axyr = 0.25 * (appi - ammi);
            double axyi = -0.25 * (appr - ammr);

            if (m == 0) {
                hxx[base] = axxr; hxy[base] = axyr; hxz[base] = axzr;
                hyy[base] = ayyr; hyz[base] = ayzr; hzz[base] = azzr;
            } else {
                hxx[base + m] = sq2 * axxr;
                hxy[base + m] = sq2 * axyr;
                hxz[base + m] = sq2 * axzr;
                hyy[base + m] = sq2 * ayyr;
                hyz[base + m] = sq2 * ayzr;
                hzz[base + m] = sq2 * azzr;
                hxx[base - m] = sq2 * axxi;
                hxy[base - m] = sq2 * axyi;
                hxz[base - m] = sq2 * axzi;
                hyy[base - m] = sq2 * ayyi;
                hyz[base - m] = sq2 * ayzi;
                hzz[base - m] = sq2 * azzi;
            }
        }
    }
}

/* =========================================================================
 * 1. Target-Specific O(p): Laplace & Anisotropic Diffusion
 *    aniso_mat != NULL applies whitening u' = M*u, v' = M*v, n' = M*n
 * ========================================================================= */
void ts_laplace_3d(
    int n_balls, int order,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const double *aniso_mat, double prefactor,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int use_aniso = (aniso_mat != NULL);
    double m00 = 1.0, m01 = 0.0, m02 = 0.0;
    double m10 = 0.0, m11 = 1.0, m12 = 0.0;
    double m20 = 0.0, m21 = 0.0, m22 = 1.0;
    if (use_aniso) {
        m00 = aniso_mat[0]; m01 = aniso_mat[1]; m02 = aniso_mat[2];
        m10 = aniso_mat[3]; m11 = aniso_mat[4]; m12 = aniso_mat[5];
        m20 = aniso_mat[6]; m21 = aniso_mat[7]; m22 = aniso_mat[8];
    }

    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        for (int it = t0; it < t1; ++it) {
            double ux0 = targets[3 * it + 0] - cx;
            double uy0 = targets[3 * it + 1] - cy;
            double uz0 = targets[3 * it + 2] - cz;
            double ux = use_aniso ? (m00 * ux0 + m01 * uy0 + m02 * uz0) : ux0;
            double uy = use_aniso ? (m10 * ux0 + m11 * uy0 + m12 * uz0) : uy0;
            double uz = use_aniso ? (m20 * ux0 + m21 * uy0 + m22 * uz0) : uz0;
            double r2 = ux * ux + uy * uy + uz * uz;
            double acc = 0.0;

            for (int j = s0; j < s1; ++j) {
                double vx0 = sources[3 * j + 0] - cx;
                double vy0 = sources[3 * j + 1] - cy;
                double vz0 = sources[3 * j + 2] - cz;
                double vx = use_aniso ? (m00 * vx0 + m01 * vy0 + m02 * vz0) : vx0;
                double vy = use_aniso ? (m10 * vx0 + m11 * vy0 + m12 * vz0) : vy0;
                double vz = use_aniso ? (m20 * vx0 + m21 * vy0 + m22 * vz0) : vz0;

                double R2 = vx * vx + vy * vy + vz * vz;
                double invR2 = 1.0 / R2;
                double invR = sqrt(invR2);
                double alpha = (ux * vx + uy * vy + uz * vz) * invR2;
                double rho2 = r2 * invR2;

                double sm2 = 1.0;
                double sm1 = alpha;
                double sum_s = (order >= 1) ? (1.0 + alpha) : 1.0;

                if (!has_dip) {
                    for (int l = 2; l <= order; ++l) {
                        double sl = ((double)(2 * l - 1) * alpha * sm1
                                   - (double)(l - 1) * rho2 * sm2) / (double)l;
                        sum_s += sl;
                        sm2 = sm1;
                        sm1 = sl;
                    }
                    acc += charges[j] * invR * sum_s;
                } else {
                    double dm1 = 1.0;
                    double sum_du = (order >= 1) ? 1.0 : 0.0;
                    double sum_dv = 1.0; /* l=0 has D_1 = 1 */
                    if (order >= 1) {
                        double d2 = alpha * 1.0 + 2.0 * alpha;
                        sum_dv += d2;
                        dm1 = d2; /* D_2 */
                    }
                    for (int l = 2; l <= order; ++l) {
                        double sl = ((double)(2 * l - 1) * alpha * sm1
                                   - (double)(l - 1) * rho2 * sm2) / (double)l;
                        sum_s += sl;
                        /* dm1 is currently D_l */
                        sum_du += dm1;
                        double d_next = alpha * dm1 + (double)(l + 1) * sl;
                        sum_dv += d_next;
                        dm1 = d_next;
                        sm2 = sm1;
                        sm1 = sl;
                    }
                    double nx0 = normals[3 * j + 0];
                    double ny0 = normals[3 * j + 1];
                    double nz0 = normals[3 * j + 2];
                    double nx = use_aniso
                        ? (m00 * nx0 + m01 * ny0 + m02 * nz0) : nx0;
                    double ny = use_aniso
                        ? (m10 * nx0 + m11 * ny0 + m12 * nz0) : ny0;
                    double nz = use_aniso
                        ? (m20 * nx0 + m21 * ny0 + m22 * nz0) : nz0;
                    double nu = nx * ux + ny * uy + nz * uz;
                    double nv = nx * vx + ny * vy + nz * vz;
                    double mono = (charges != NULL)
                        ? (charges[j] * invR * sum_s) : 0.0;
                    double dip = dipoles[j] * (invR * invR2)
                        * (sum_du * nu - sum_dv * nv);
                    acc += mono + dip;
                }
            }
            out[it] = prefactor * acc;
        }
    }
}

/* =========================================================================
 * 2. Target-Specific O(p): Yukawa & Advection-Diffusion
 *    drift != NULL applies gauge exp(b . (u - v)) with kappa = ||b||.
 * ========================================================================= */
void ts_yukawa_3d(
    int n_balls, int order, double kappa,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const double *drift,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int has_drift = (drift != NULL);
    double bx = has_drift ? drift[0] : 0.0;
    double by = has_drift ? drift[1] : 0.0;
    double bz = has_drift ? drift[2] : 0.0;

    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double r_rat[MAX_P_STACK + 4];
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            double z = kappa * r;
            double i0_bar = 1.0;
            yukawa_target_ratios(z, order, r_rat, &i0_bar);

            double gauge_u = has_drift ? exp(bx * ux + by * uy + bz * uz) : 1.0;
            double acc = 0.0;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double inv_R = 1.0 / R;
                double vhx = vx * inv_R, vhy = vy * inv_R, vhz = vz * inv_R;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;
                double Z = kappa * R;
                double inv_Z = 1.0 / Z;

                double gauge_v = has_drift
                    ? exp(-(bx * vx + by * vy + bz * vz)) : 1.0;
                double w_l = i0_bar * inv_Z * exp(-kappa * (R - r));
                double q_curr = 1.0 + inv_Z; /* q_1 */

                double p_m2 = 1.0;
                double p_m1 = t;
                double pp_m1 = 0.0;

                double sum_m = w_l; /* l = 0: (2*0+1) * w_0 * P_0 */
                double sum_d = 0.0;
                double nv = 0.0, nu_perp = 0.0, bn = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nv = nx * vhx + ny * vhy + nz * vhz;
                    double nu = nx * uhx + ny * uhy + nz * uhz;
                    nu_perp = (nu - t * nv) * inv_R;
                    bn = has_drift ? (bx * nx + by * ny + bz * nz) : 0.0;
                    sum_d = w_l * (-kappa * q_curr) * nv; /* l = 0 */
                }

                for (int l = 1; l <= order; ++l) {
                    double pl = (l == 1) ? t : (((double)(2 * l - 1) * t * p_m1
                                - (double)(l - 1) * p_m2) / (double)l);
                    w_l *= r_rat[l] * q_curr;
                    double q_next = (double)(2 * l + 1) * inv_Z + 1.0 / q_curr;
                    double term = (double)(2 * l + 1) * w_l;
                    sum_m += term * pl;

                    if (has_dip) {
                        double ppl = (l == 1) ? 1.0 : (t * pp_m1 + (double)l * p_m1);
                        double rad = ((double)l * inv_R - kappa * q_next) * nv;
                        sum_d += term * (rad * pl + nu_perp * ppl);
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                    q_curr = q_next;
                }
                double mono = (charges != NULL) ? (charges[j] * sum_m) : 0.0;
                double dip = 0.0;
                if (has_dip) {
                    dip = dipoles[j] * (sum_d - bn * sum_m);
                }
                acc += gauge_v * (mono + dip);
            }
            out[it] = (kappa * INV_4PI) * gauge_u * acc;
        }
    }
}

/* =========================================================================
 * 3. Target-Specific O(p): 3D Helmholtz (complex)
 * ========================================================================= */
void ts_helmholtz_3d(
    int n_balls, int order, double wavenumber,
    const double *centers,
    const double *sources, const double *charges_re, const double *charges_im,
    const double *normals, const double *dipoles_re, const double *dipoles_im,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out_re, double *out_im
) {
    int has_dip = (normals != NULL && dipoles_re != NULL);
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double jl_r[MAX_P_STACK + 4];
        double jl_R[MAX_P_STACK + 4];
        double yl_R[MAX_P_STACK + 4];

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            spherical_jn_all(wavenumber * r, order, jl_r);

            double acc_re = 0.0, acc_im = 0.0;
            int p_src = has_dip ? (order + 1) : order;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double inv_R = 1.0 / R;
                double vhx = vx * inv_R, vhy = vy * inv_R, vhz = vz * inv_R;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;

                double Z = wavenumber * R;
                spherical_jn_all(Z, p_src, jl_R);
                spherical_yn_all(Z, p_src, yl_R);

                double p_m2 = 1.0, p_m1 = t, pp_m1 = 0.0;
                double sm_re = jl_r[0] * jl_R[0];
                double sm_im = jl_r[0] * yl_R[0];
                double sd_re = 0.0, sd_im = 0.0;
                double nv = 0.0, nu_perp = 0.0;

                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nv = nx * vhx + ny * vhy + nz * vhz;
                    double nu = nx * uhx + ny * uhy + nz * uhz;
                    nu_perp = (nu - t * nv) * inv_R;
                    sd_re = jl_r[0] * (-wavenumber * jl_R[1]) * nv;
                    sd_im = jl_r[0] * (-wavenumber * yl_R[1]) * nv;
                }

                for (int l = 1; l <= order; ++l) {
                    double pl = (l == 1) ? t : (((double)(2 * l - 1) * t * p_m1
                                - (double)(l - 1) * p_m2) / (double)l);
                    double fac = (double)(2 * l + 1) * jl_r[l];
                    sm_re += fac * jl_R[l] * pl;
                    sm_im += fac * yl_R[l] * pl;
                    if (has_dip) {
                        double ppl = (l == 1) ? 1.0 : (t * pp_m1 + (double)l * p_m1);
                        double dhr = ((double)l * inv_R) * jl_R[l]
                            - wavenumber * jl_R[l + 1];
                        double dhi = ((double)l * inv_R) * yl_R[l]
                            - wavenumber * yl_R[l + 1];
                        sd_re += fac * (dhr * nv * pl + jl_R[l] * nu_perp * ppl);
                        sd_im += fac * (dhi * nv * pl + yl_R[l] * nu_perp * ppl);
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                }
                /* Multiply sum by (i * k / 4pi) => (-k/4pi * im, +k/4pi * re) */
                if (charges_re != NULL) {
                    double qr = charges_re[j];
                    double qi = (charges_im != NULL) ? charges_im[j] : 0.0;
                    acc_re += qr * (-sm_im) - qi * sm_re;
                    acc_im += qr * sm_re + qi * (-sm_im);
                }
                if (has_dip) {
                    double dr = dipoles_re[j];
                    double di = (dipoles_im != NULL) ? dipoles_im[j] : 0.0;
                    acc_re += dr * (-sd_im) - di * sd_re;
                    acc_im += dr * sd_re + di * (-sd_im);
                }
            }
            double pref = wavenumber * INV_4PI;
            out_re[it] = pref * acc_re;
            out_im[it] = pref * acc_im;
        }
    }
}

/* =========================================================================
 * 4. Target-Specific O(p): 3D Biharmonic (G = -r / (8 pi))
 * ========================================================================= */
void ts_biharmonic_3d(
    int n_balls, int order,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            double acc = 0.0;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R2 = vx * vx + vy * vy + vz * vz;
                double invR2 = 1.0 / R2;
                double R = sqrt(R2);
                double invR = 1.0 / R;
                double alpha = (ux * vx + uy * vy + uz * vz) * invR2;
                double rho2 = r2 * invR2;

                double sm2 = 1.0;
                double sm1 = alpha;
                /* l = 0: (rho2/3 - 1/(-1)) * 1 = rho2/3 + 1 */
                double sum_m = rho2 / 3.0 + 1.0;
                double sum_du = 0.0;
                /* l = 0 dipole v-term: rho2/3 - 1 */
                double sum_dv = rho2 / 3.0 - 1.0;

                double d_curr = 1.0; /* D_1 */
                if (order >= 1) {
                    double w1 = rho2 / 5.0 - 1.0;
                    sum_m += w1 * alpha;
                    if (has_dip) {
                        double d_next = alpha * d_curr + 2.0 * alpha; /* D_2 */
                        sum_du += w1 * d_curr;
                        sum_dv += (rho2 / 5.0) * d_next - (d_next - 2.0 * alpha);
                        d_curr = d_next;
                    }
                }
                for (int l = 2; l <= order; ++l) {
                    double sl = ((double)(2 * l - 1) * alpha * sm1
                               - (double)(l - 1) * rho2 * sm2) / (double)l;
                    double c_hi = rho2 / (double)(2 * l + 3);
                    double c_lo = 1.0 / (double)(2 * l - 1);
                    sum_m += (c_hi - c_lo) * sl;
                    if (has_dip) {
                        double d_next = alpha * d_curr + (double)(l + 1) * sl;
                        sum_du += (c_hi - c_lo) * d_curr;
                        sum_dv += c_hi * d_next - c_lo * (d_next - 2.0 * sl);
                        d_curr = d_next;
                    }
                    sm2 = sm1;
                    sm1 = sl;
                }
                double mono = (charges != NULL) ? (charges[j] * R * sum_m) : 0.0;
                double dip = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    double nu = nx * ux + ny * uy + nz * uz;
                    double nv = nx * vx + ny * vy + nz * vz;
                    dip = dipoles[j] * invR * (sum_du * nu - sum_dv * nv);
                }
                acc += mono + dip;
            }
            out[it] = -INV_8PI * acc;
        }
    }
}

/* =========================================================================
 * 5. Target-Specific O(p): 3D Modified Biharmonic (Laplace - Yukawa) / k^2
 * ========================================================================= */
void ts_modified_biharmonic_3d(
    int n_balls, int order, double kappa,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    double inv_k2 = 1.0 / (kappa * kappa);
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double r_rat[MAX_P_STACK + 4];
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            double r = sqrt(r2);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            double i0_bar = 1.0;
            yukawa_target_ratios(kappa * r, order, r_rat, &i0_bar);

            double acc = 0.0;
            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R2 = vx * vx + vy * vy + vz * vz;
                double invR2 = 1.0 / R2;
                double R = sqrt(R2);
                double invR = 1.0 / R;
                double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;
                double alpha = (ux * vx + uy * vy + uz * vz) * invR2;
                double rho2 = r2 * invR2;

                double Z = kappa * R;
                double inv_Z = 1.0 / Z;
                double w_l = i0_bar * inv_Z * exp(-kappa * (R - r));
                double q_curr = 1.0 + inv_Z;

                /* Laplace part */
                double sm2 = 1.0, sm1 = alpha;
                double lap_m = (order >= 1) ? (1.0 + alpha) : 1.0;
                double d_curr = 1.0;
                double lap_du = (order >= 1) ? 1.0 : 0.0;
                double lap_dv = 1.0;
                if (has_dip && order >= 1) {
                    double d2 = 3.0 * alpha;
                    lap_dv += d2;
                    d_curr = d2;
                }

                /* Yukawa part */
                double p_m2 = 1.0, p_m1 = t, pp_m1 = 0.0;
                double yuk_m = w_l;
                double yuk_d = 0.0;
                double nv_hat = 0.0, nu_perp = 0.0;
                double nu = 0.0, nv = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nu = nx * ux + ny * uy + nz * uz;
                    nv = nx * vx + ny * vy + nz * vz;
                    nv_hat = nv * invR;
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv_hat) * invR;
                    yuk_d = w_l * (-kappa * q_curr) * nv_hat;
                }

                for (int l = 1; l <= order; ++l) {
                    double pl = (l == 1) ? t : (((double)(2 * l - 1) * t * p_m1
                                - (double)(l - 1) * p_m2) / (double)l);
                    w_l *= r_rat[l] * q_curr;
                    double q_next = (double)(2 * l + 1) * inv_Z + 1.0 / q_curr;
                    double term = (double)(2 * l + 1) * w_l;
                    yuk_m += term * pl;

                    if (l >= 2) {
                        double sl = ((double)(2 * l - 1) * alpha * sm1
                                   - (double)(l - 1) * rho2 * sm2) / (double)l;
                        lap_m += sl;
                        if (has_dip) {
                            lap_du += d_curr;
                            double d_next = alpha * d_curr + (double)(l + 1) * sl;
                            lap_dv += d_next;
                            d_curr = d_next;
                        }
                        sm2 = sm1;
                        sm1 = sl;
                    }
                    if (has_dip) {
                        double ppl = (l == 1) ? 1.0 : (t * pp_m1 + (double)l * p_m1);
                        double rad = ((double)l * invR - kappa * q_next) * nv_hat;
                        yuk_d += term * (rad * pl + nu_perp * ppl);
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                    q_curr = q_next;
                }

                double mono = (charges != NULL)
                    ? (charges[j] * (invR * lap_m - kappa * yuk_m))
                    : 0.0;
                double dip = 0.0;
                if (has_dip) {
                    double lap_dip = (invR * invR2) * (lap_du * nu - lap_dv * nv);
                    dip = dipoles[j] * (lap_dip - kappa * yuk_d);
                }
                acc += mono + dip;
            }
            out[it] = (INV_4PI * inv_k2) * acc;
        }
    }
}

/* =========================================================================
 * 6. Target-Specific O(p): 3D Stokeslet & 3D Navier Kelvinlet (3x3)
 *    Exact symmetric 4-scalar-accumulator recurrence (S_l, D_l, E_l).
 * ========================================================================= */
void ts_elasticity_3d(
    int n_balls, int order, double c1, double c2,
    const double *centers,
    const double *sources, const double *forces,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    double c12 = c1 + c2;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            double ox = 0.0, oy = 0.0, oz = 0.0;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double fx = forces[3 * j + 0];
                double fy = forces[3 * j + 1];
                double fz = forces[3 * j + 2];

                double R2 = vx * vx + vy * vy + vz * vz;
                double invR2 = 1.0 / R2;
                double invR = sqrt(invR2);
                double invR3 = invR * invR2;
                double alpha = (ux * vx + uy * vy + uz * vz) * invR2;
                double rho2 = r2 * invR2;

                /* l = 0: S_0 = 1, D_0 = 0, E_0 = 0 */
                double a_I = c12 - (2.0 / 3.0) * c2;
                double a_vv = 0.0;
                double a_uv = 0.0;
                double a_uu = 0.0;

                double s_m2 = 1.0; /* S_0 */
                double s_m1 = alpha; /* S_1 */
                double d_m1 = 0.0; /* D_0 */
                double d_cur = 1.0; /* D_1 */
                double e_m2 = 0.0; /* E_0 */
                double e_m1 = 0.0; /* E_1 */

                if (order >= 1) {
                    /* l = 1: S_1=alpha, D_1=1, D_0=0, E_1=0 */
                    double coef = c2 / 5.0;
                    a_I += c12 * alpha - coef * (2.0 * alpha);
                    a_uv -= coef * 2.0;
                }

                for (int l = 2; l <= order + 2; ++l) {
                    double s_cur = ((double)(2 * l - 1) * alpha * s_m1
                                  - (double)(l - 1) * rho2 * s_m2) / (double)l;
                    double d_next = alpha * d_cur + (double)l * s_m1; /* D_l */
                    double e_cur = alpha * e_m1 + (double)(l + 1) * d_cur; /* E_l */
                    /* d_cur=D_{l-1}, d_next=D_l; e_m1=E_{l-1}, e_m2=E_{l-2} */

                    if (l <= order) {
                        double c_hi = c2 / (double)(2 * l + 3);
                        a_I += c12 * s_cur - c_hi * (2.0 * s_cur - rho2 * d_cur);
                        a_vv -= c_hi * (rho2 * e_cur);
                        a_uv -= c_hi * (2.0 * d_next - rho2 * e_m1);
                        a_uu -= c_hi * (rho2 * e_m2 - 4.0 * d_cur);
                    }
                    /* Harmonic H(S_l) term active for all l in [2, order + 2] */
                    double c_lo = c2 / (double)(2 * l - 1);
                    a_I -= c_lo * d_cur;
                    a_vv += c_lo * e_cur;
                    a_uv -= c_lo * e_m1;
                    a_uu += c_lo * e_m2;

                    s_m2 = s_m1;
                    s_m1 = s_cur;
                    d_m1 = d_cur;
                    d_cur = d_next;
                    e_m2 = e_m1;
                    e_m1 = e_cur;
                }
                (void)d_m1;

                a_I *= invR;
                a_vv *= invR3;
                a_uv *= invR3;
                a_uu *= invR3;

                double uf = ux * fx + uy * fy + uz * fz;
                double vf = vx * fx + vy * fy + vz * fz;
                double cu = a_uu * uf + a_uv * vf;
                double cv = a_uv * uf + a_vv * vf;
                ox += a_I * fx + cu * ux + cv * vx;
                oy += a_I * fy + cu * uy + cv * vy;
                oz += a_I * fz + cu * uz + cv * vz;
            }
            out[3 * it + 0] = ox;
            out[3 * it + 1] = oy;
            out[3 * it + 2] = oz;
        }
    }
}

/* =========================================================================
 * 7. Target-Specific O(p): Fractional Laplacian via Gegenbauer C_l^(lambda)
 * ========================================================================= */
void ts_fractional_laplacian_3d(
    int n_balls, int order, double lam, double c_s,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    double two_lam = 2.0 * lam;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            double acc = 0.0;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R2 = vx * vx + vy * vy + vz * vz;
                double invR2 = 1.0 / R2;
                double r_pow = pow(R2, -lam);
                double alpha = (ux * vx + uy * vy + uz * vz) * invR2;
                double rho2 = r2 * invR2;

                double sm2 = 1.0;
                double sm1 = two_lam * alpha;
                double sum_s = (order >= 1) ? (1.0 + sm1) : 1.0;

                if (!has_dip) {
                    for (int l = 2; l <= order; ++l) {
                        double sl = (
                            2.0 * ((double)l + lam - 1.0) * alpha * sm1
                            - ((double)l + two_lam - 2.0) * rho2 * sm2
                        ) / (double)l;
                        sum_s += sl;
                        sm2 = sm1;
                        sm1 = sl;
                    }
                    acc += charges[j] * r_pow * sum_s;
                } else {
                    double d_cur = two_lam; /* D_1 = 2*lam */
                    double sum_du = (order >= 1) ? d_cur : 0.0;
                    double sum_dv = d_cur; /* l=0 uses D_1 */
                    if (order >= 1) {
                        double d2 = alpha * d_cur + (1.0 + two_lam) * sm1;
                        sum_dv += d2;
                        d_cur = d2; /* D_2 */
                    }
                    for (int l = 2; l <= order; ++l) {
                        double sl = (
                            2.0 * ((double)l + lam - 1.0) * alpha * sm1
                            - ((double)l + two_lam - 2.0) * rho2 * sm2
                        ) / (double)l;
                        sum_s += sl;
                        sum_du += d_cur;
                        double d_next = alpha * d_cur + ((double)l + two_lam) * sl;
                        sum_dv += d_next;
                        d_cur = d_next;
                        sm2 = sm1;
                        sm1 = sl;
                    }
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    double nu = nx * ux + ny * uy + nz * uz;
                    double nv = nx * vx + ny * vy + nz * vz;
                    double mono = (charges != NULL)
                        ? (charges[j] * r_pow * sum_s) : 0.0;
                    double dip = dipoles[j] * (r_pow * invR2)
                        * (sum_du * nu - sum_dv * nv);
                    acc += mono + dip;
                }
            }
            out[it] = c_s * acc;
        }
    }
}

/* =========================================================================
 * 8. Target-Specific O(p): Automatic Formula-Free Piecewise-Chebyshev Table
 *    (Scalar monopole + optional normal dipole, ZERO quadrature at runtime!)
 * ========================================================================= */
void ts_auto_zonal_scalar_3d(
    int n_balls, int order, int n_panels, int n_r, int n_R, double r_max,
    const double *panel_edges,
    const double *coeffs, const double *dcoeffs_dR,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL && dcoeffs_dR != NULL);
    int n_l = order + 1;
    int stride_l = n_r * n_R;
    int stride_k = n_l * stride_l;
    int a_stride_k = n_l * n_R;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double *A_tab = (double *)malloc(
            (size_t)(n_panels * a_stride_k) * sizeof(double)
        );
        double *dA_tab = has_dip
            ? (double *)malloc((size_t)(n_panels * a_stride_k) * sizeof(double))
            : NULL;
        double *Tr = (double *)malloc((size_t)n_r * sizeof(double));
        double *TR = (double *)malloc((size_t)n_R * sizeof(double));

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;

            /* Evaluate Chebyshev basis T_a(2*r/r_max - 1) ONCE for this target */
            double xr = (2.0 * r / r_max) - 1.0;
            Tr[0] = 1.0;
            if (n_r > 1) Tr[1] = xr;
            for (int a = 2; a < n_r; ++a) {
                Tr[a] = 2.0 * xr * Tr[a - 1] - Tr[a - 2];
            }

            /* Contract C[k, l, a, b] along a -> A_tab[k, l, b] ONCE per target */
            for (int k = 0; k < n_panels; ++k) {
                for (int l = 0; l < n_l; ++l) {
                    const double *c_ptr = coeffs + k * stride_k + l * stride_l;
                    double *a_ptr = A_tab + k * a_stride_k + l * n_R;
                    for (int bb = 0; bb < n_R; ++bb) {
                        double s = 0.0;
                        for (int a = 0; a < n_r; ++a) {
                            s += c_ptr[a * n_R + bb] * Tr[a];
                        }
                        a_ptr[bb] = s;
                    }
                    if (has_dip) {
                        const double *dc_ptr = (
                            dcoeffs_dR + k * stride_k + l * stride_l
                        );
                        double *da_ptr = dA_tab + k * a_stride_k + l * n_R;
                        for (int bb = 0; bb < n_R; ++bb) {
                            double s = 0.0;
                            for (int a = 0; a < n_r; ++a) {
                                s += dc_ptr[a * n_R + bb] * Tr[a];
                            }
                            da_ptr[bb] = s;
                        }
                    }
                }
            }

            double acc = 0.0;
            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double invR = 1.0 / R;
                double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;

                /* Locate panel via binary search */
                int lo = 0, hi = n_panels - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (R > panel_edges[2 * mid + 1]) lo = mid + 1;
                    else hi = mid;
                }
                double Ra = panel_edges[2 * lo + 0];
                double Rb = panel_edges[2 * lo + 1];
                double xR = (2.0 * R - (Ra + Rb)) / (Rb - Ra);
                TR[0] = 1.0;
                if (n_R > 1) TR[1] = xR;
                for (int bb = 2; bb < n_R; ++bb) {
                    TR[bb] = 2.0 * xR * TR[bb - 1] - TR[bb - 2];
                }

                const double *a_panel = A_tab + lo * a_stride_k;
                const double *da_panel = has_dip ? (dA_tab + lo * a_stride_k) : NULL;

                double p_m2 = 1.0, p_m1 = t, pp_m1 = 0.0;
                double sum_m = 0.0, sum_d = 0.0;
                double nv = 0.0, nu_perp = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nv = nx * vhx + ny * vhy + nz * vhz;
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * invR;
                }

                for (int l = 0; l < n_l; ++l) {
                    double pl;
                    if (l == 0) pl = 1.0;
                    else if (l == 1) pl = t;
                    else {
                        pl = ((double)(2 * l - 1) * t * p_m1
                            - (double)(l - 1) * p_m2) / (double)l;
                    }
                    const double *a_row = a_panel + l * n_R;
                    double gl = 0.0;
                    for (int bb = 0; bb < n_R; ++bb) gl += a_row[bb] * TR[bb];
                    sum_m += gl * pl;

                    if (has_dip) {
                        double ppl;
                        if (l == 0) ppl = 0.0;
                        else if (l == 1) ppl = 1.0;
                        else ppl = t * pp_m1 + (double)l * p_m1;
                        const double *da_row = da_panel + l * n_R;
                        double dgl = 0.0;
                        for (int bb = 0; bb < n_R; ++bb) dgl += da_row[bb] * TR[bb];
                        sum_d += dgl * nv * pl + gl * nu_perp * ppl;
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                }
                double mono = (charges != NULL) ? (charges[j] * sum_m) : 0.0;
                double dip = has_dip ? (dipoles[j] * sum_d) : 0.0;
                acc += mono + dip;
            }
            out[it] = acc;
        }
        free(A_tab);
        free(dA_tab);
        free(Tr);
        free(TR);
    }
}

/* =========================================================================
 * 9. Target-Specific O(p): Automatic Formula-Free 3x3 Vector 5-Invariant
 * ========================================================================= */
void ts_auto_zonal_vector_3d(
    int n_balls, int order, int n_panels, int n_r, int n_R, double r_max,
    const double *panel_edges,
    const double *coeffs, /* shape (5, K, p+1, n_r, n_R) */
    const double *centers,
    const double *sources, const double *forces,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int n_l = order + 1;
    int stride_l = n_r * n_R;
    int stride_k = n_l * stride_l;
    int stride_inv = n_panels * stride_k;
    int a_stride_k = n_l * n_R;
    int a_stride_inv = n_panels * a_stride_k;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double *A_tab = (double *)malloc(
            (size_t)(5 * a_stride_inv) * sizeof(double)
        );
        double *Tr = (double *)malloc((size_t)n_r * sizeof(double));
        double *TR = (double *)malloc((size_t)n_R * sizeof(double));

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;

            double xr = (2.0 * r / r_max) - 1.0;
            Tr[0] = 1.0;
            if (n_r > 1) Tr[1] = xr;
            for (int a = 2; a < n_r; ++a) Tr[a] = 2.0 * xr * Tr[a - 1] - Tr[a - 2];

            for (int inv = 0; inv < 5; ++inv) {
                for (int k = 0; k < n_panels; ++k) {
                    for (int l = 0; l < n_l; ++l) {
                        const double *c_ptr = (
                            coeffs + inv * stride_inv + k * stride_k
                            + l * stride_l
                        );
                        double *a_ptr = (
                            A_tab + inv * a_stride_inv + k * a_stride_k
                            + l * n_R
                        );
                        for (int bb = 0; bb < n_R; ++bb) {
                            double s = 0.0;
                            for (int a = 0; a < n_r; ++a) {
                                s += c_ptr[a * n_R + bb] * Tr[a];
                            }
                            a_ptr[bb] = s;
                        }
                    }
                }
            }

            double ox = 0.0, oy = 0.0, oz = 0.0;
            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double fx = forces[3 * j + 0];
                double fy = forces[3 * j + 1];
                double fz = forces[3 * j + 2];
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double invR = 1.0 / R;
                double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;

                int lo = 0, hi = n_panels - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (R > panel_edges[2 * mid + 1]) lo = mid + 1;
                    else hi = mid;
                }
                double Ra = panel_edges[2 * lo + 0];
                double Rb = panel_edges[2 * lo + 1];
                double xR = (2.0 * R - (Ra + Rb)) / (Rb - Ra);
                TR[0] = 1.0;
                if (n_R > 1) TR[1] = xR;
                for (int bb = 2; bb < n_R; ++bb) {
                    TR[bb] = 2.0 * xR * TR[bb - 1] - TR[bb - 2];
                }

                double p_m2 = 1.0, p_m1 = t;
                double al[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                for (int l = 0; l < n_l; ++l) {
                    double pl;
                    if (l == 0) pl = 1.0;
                    else if (l == 1) pl = t;
                    else {
                        pl = (
                            (double)(2 * l - 1) * t * p_m1
                            - (double)(l - 1) * p_m2
                        ) / (double)l;
                    }
                    for (int inv = 0; inv < 5; ++inv) {
                        const double *row = (
                            A_tab + inv * a_stride_inv
                            + lo * a_stride_k + l * n_R
                        );
                        double gl = 0.0;
                        for (int bb = 0; bb < n_R; ++bb) gl += row[bb] * TR[bb];
                        al[inv] += gl * pl;
                    }
                    if (l >= 2) { p_m2 = p_m1; p_m1 = pl; }
                }
                double uf = uhx * fx + uhy * fy + uhz * fz;
                double vf = vhx * fx + vhy * fy + vhz * fz;
                /* K = a0 I + a1 u u^T + a2 v v^T + a3 u v^T + a4 v u^T */
                double cu = al[1] * uf + al[3] * vf;
                double cv = al[4] * uf + al[2] * vf;
                ox += al[0] * fx + cu * uhx + cv * vhx;
                oy += al[0] * fy + cu * uhy + cv * vhy;
                oz += al[0] * fz + cu * uhz + cv * vhz;
            }
            out[3 * it + 0] = ox;
            out[3 * it + 1] = oy;
            out[3 * it + 2] = oz;
        }
        free(A_tab);
        free(Tr);
        free(TR);
    }
}

/* =========================================================================
 * SHARED-BALL O(p^2) ORTHONORMAL SPHERE LOCAL EXPANSION BASELINES
 * ========================================================================= */

/* 1. Shared-Ball O(p^2): Laplace & Anisotropic Diffusion */
void sb_laplace_3d(
    int n_balls, int order,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const double *aniso_mat, double prefactor,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int use_aniso = (aniso_mat != NULL);
    double m00 = 1.0, m01 = 0.0, m02 = 0.0;
    double m10 = 0.0, m11 = 1.0, m12 = 0.0;
    double m20 = 0.0, m21 = 0.0, m22 = 1.0;
    if (use_aniso) {
        m00 = aniso_mat[0]; m01 = aniso_mat[1]; m02 = aniso_mat[2];
        m10 = aniso_mat[3]; m11 = aniso_mat[4]; m12 = aniso_mat[5];
        m20 = aniso_mat[6]; m21 = aniso_mat[7]; m22 = aniso_mat[8];
    }
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double *L = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        /* P2L: O(N_s * p^2) */
        for (int j = s0; j < s1; ++j) {
            double vx0 = sources[3 * j + 0] - cx;
            double vy0 = sources[3 * j + 1] - cy;
            double vz0 = sources[3 * j + 2] - cz;
            double vx = use_aniso ? (m00 * vx0 + m01 * vy0 + m02 * vz0) : vx0;
            double vy = use_aniso ? (m10 * vx0 + m11 * vy0 + m12 * vz0) : vy0;
            double vz = use_aniso ? (m20 * vx0 + m21 * vy0 + m22 * vz0) : vz0;
            double R2 = vx * vx + vy * vy + vz * vz;
            double invR2 = 1.0 / R2;
            double invR = sqrt(invR2);
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;

            /* Evaluate unit-sphere harmonics Phi(v_hat) to stay O(1) */
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                double nx0 = normals[3 * j + 0];
                double ny0 = normals[3 * j + 1];
                double nz0 = normals[3 * j + 2];
                nx = use_aniso ? (m00 * nx0 + m01 * ny0 + m02 * nz0) : nx0;
                ny = use_aniso ? (m10 * nx0 + m11 * ny0 + m12 * nz0) : ny0;
                nz = use_aniso ? (m20 * nx0 + m21 * ny0 + m22 * nz0) : nz0;
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }
            /* R^{-l-1} * Phi(v_hat) = R^{-(2l+1)} * Phi(v) */
            double invR_lp1 = invR;
            for (int l = 0; l <= order; ++l) {
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                double invR_lp2 = invR_lp1 * invR;
                for (int idx = i0; idx < i1; ++idx) {
                    double contrib = qj * invR_lp1 * phi[idx];
                    if (has_dip) {
                        /* grad_v(R^{-(2l+1)} Phi(v)) */
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        double d_val = invR_lp2 * (
                            n_grad - (double)(2 * l + 1) * nv_hat * phi[idx]
                        );
                        contrib += dj * d_val;
                    }
                    L[idx] += contrib;
                }
                invR_lp1 = invR_lp2;
            }
        }

        /* L2P: O(M * p^2) */
        for (int it = t0; it < t1; ++it) {
            double ux0 = targets[3 * it + 0] - cx;
            double uy0 = targets[3 * it + 1] - cy;
            double uz0 = targets[3 * it + 2] - cz;
            double ux = use_aniso ? (m00 * ux0 + m01 * uy0 + m02 * uz0) : ux0;
            double uy = use_aniso ? (m10 * ux0 + m11 * uy0 + m12 * uz0) : uy0;
            double uz = use_aniso ? (m20 * ux0 + m21 * uy0 + m22 * uz0) : uz0;
            eval_solid_harmonics(ux, uy, uz, order, ar, ai, phi, NULL, NULL, NULL);
            double acc = 0.0;
            for (int idx = 0; idx < n_modes; ++idx) {
                acc += phi[idx] * L[idx];
            }
            out[it] = prefactor * acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 2. Shared-Ball O(p^2): Yukawa & Advection-Diffusion */
void sb_yukawa_3d(
    int n_balls, int order, double kappa,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const double *drift,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int has_drift = (drift != NULL);
    double bx = has_drift ? drift[0] : 0.0;
    double by = has_drift ? drift[1] : 0.0;
    double bz = has_drift ? drift[2] : 0.0;
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* Choose ball scaling radius r_ref from max target radius */
        double r_ref = 0.0;
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            if (r > r_ref) r_ref = r;
        }
        if (r_ref < 1e-6) r_ref = 0.25;

        double r_rat_ref[MAX_P_STACK + 4];
        double i0_bar_ref = 1.0;
        yukawa_target_ratios(kappa * r_ref, order, r_rat_ref, &i0_bar_ref);

        double *L = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        /* P2L: L[l,m] accumulates (2l+1) * (i_l(k r_ref) * k_l(k R)) * Phi(v_hat) */
        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double gauge_v = has_drift ? exp(-(bx * vx + by * vy + bz * vz)) : 1.0;
            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0, bn = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
                bn = has_drift ? (bx * nx + by * ny + bz * nz) : 0.0;
            }

            double Z = kappa * R;
            double inv_Z = 1.0 / Z;
            double w_l = i0_bar_ref * inv_Z * exp(-kappa * (R - r_ref));
            double q_curr = 1.0 + inv_Z;

            for (int l = 0; l <= order; ++l) {
                if (l > 0) {
                    w_l *= r_rat_ref[l] * q_curr;
                    q_curr = (double)(2 * l + 1) * inv_Z + 1.0 / q_curr;
                }
                double c_l = (double)(2 * l + 1) * w_l * gauge_v;
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int idx = i0; idx < i1; ++idx) {
                    double contrib = qj * c_l * phi[idx];
                    if (has_dip) {
                        /* grad_v(k_l(kR) Phi(v_hat)) */
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        double d_val = c_l * (
                            (-kappa * q_curr * nv_hat - bn) * phi[idx]
                            + invR * n_grad
                        );
                        contrib += dj * d_val;
                    }
                    L[idx] += contrib;
                }
            }
        }

        /* L2P: O(M * p^2) */
        double r_rat_u[MAX_P_STACK + 4];
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            double gauge_u = has_drift ? exp(bx * ux + by * uy + bz * uz) : 1.0;

            double i0_bar_u = 1.0;
            yukawa_target_ratios(kappa * r, order, r_rat_u, &i0_bar_u);
            if (r > 1e-15) {
                eval_solid_harmonics(
                    uhx, uhy, uhz, order, ar, ai, phi, NULL, NULL, NULL
                );
            } else {
                phi[0] = 1.0;
                for (int idx = 1; idx < n_modes; ++idx) phi[idx] = 0.0;
            }

            /* Ratio i_l(k r) / i_l(k r_ref) */
            double sc = (i0_bar_u / i0_bar_ref) * exp(kappa * (r - r_ref));
            double acc = sc * phi[0] * L[0];
            for (int l = 1; l <= order; ++l) {
                sc *= (r_rat_ref[l] > 0.0) ? (r_rat_u[l] / r_rat_ref[l]) : 0.0;
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                double s_l = 0.0;
                for (int idx = i0; idx < i1; ++idx) s_l += phi[idx] * L[idx];
                acc += sc * s_l;
            }
            out[it] = (kappa * INV_4PI) * gauge_u * acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 3. Shared-Ball O(p^2): 3D Helmholtz (complex) */
void sb_helmholtz_3d(
    int n_balls, int order, double wavenumber,
    const double *centers,
    const double *sources, const double *charges_re, const double *charges_im,
    const double *normals, const double *dipoles_re, const double *dipoles_im,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out_re, double *out_im
) {
    int has_dip = (normals != NULL && dipoles_re != NULL);
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double r_ref = 0.0;
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            if (r > r_ref) r_ref = r;
        }
        if (r_ref < 1e-6) r_ref = 0.25;

        double scale_l[MAX_P_STACK + 4];
        scale_l[0] = 1.0;
        double kr_ref = wavenumber * r_ref;
        for (int l = 1; l <= order; ++l) {
            scale_l[l] = scale_l[l - 1] * kr_ref / (double)(2 * l + 1);
        }

        double *L_re = (double *)calloc((size_t)n_modes, sizeof(double));
        double *L_im = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        double jl_R[MAX_P_STACK + 4], yl_R[MAX_P_STACK + 4];
        int p_src = has_dip ? (order + 1) : order;

        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double Z = wavenumber * R;
            spherical_jn_all(Z, p_src, jl_R);
            spherical_yn_all(Z, p_src, yl_R);

            double qr = (charges_re != NULL) ? charges_re[j] : 0.0;
            double qi = (charges_im != NULL) ? charges_im[j] : 0.0;
            double dr = has_dip ? dipoles_re[j] : 0.0;
            double di = (has_dip && dipoles_im != NULL) ? dipoles_im[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            for (int l = 0; l <= order; ++l) {
                double fac = (double)(2 * l + 1) * scale_l[l];
                double hr = fac * jl_R[l];
                double hi = fac * yl_R[l];
                double dhr = has_dip ? (-wavenumber * fac * jl_R[l + 1]) : 0.0;
                double dhi = has_dip ? (-wavenumber * fac * yl_R[l + 1]) : 0.0;
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int idx = i0; idx < i1; ++idx) {
                    double vr = hr * phi[idx];
                    double vi = hi * phi[idx];
                    double cr = qr * vr - qi * vi;
                    double ci = qr * vi + qi * vr;
                    if (has_dip) {
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        double dvr = dhr * nv_hat * phi[idx] + hr * invR * n_grad;
                        double dvi = dhi * nv_hat * phi[idx] + hi * invR * n_grad;
                        cr += dr * dvr - di * dvi;
                        ci += dr * dvi + di * dvr;
                    }
                    L_re[idx] += cr;
                    L_im[idx] += ci;
                }
            }
        }

        double jl_r[MAX_P_STACK + 4];
        double pref = wavenumber * INV_4PI;
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            spherical_jn_all(wavenumber * r, order, jl_r);
            if (r > 1e-15) {
                eval_solid_harmonics(
                    uhx, uhy, uhz, order, ar, ai, phi, NULL, NULL, NULL
                );
            } else {
                phi[0] = 1.0;
                for (int idx = 1; idx < n_modes; ++idx) phi[idx] = 0.0;
            }
            double sm_re = 0.0, sm_im = 0.0;
            for (int l = 0; l <= order; ++l) {
                double sc = jl_r[l] / scale_l[l];
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                double lr = 0.0, li = 0.0;
                for (int idx = i0; idx < i1; ++idx) {
                    lr += phi[idx] * L_re[idx];
                    li += phi[idx] * L_im[idx];
                }
                sm_re += sc * lr;
                sm_im += sc * li;
            }
            /* Multiply by i * k / 4pi */
            out_re[it] = pref * (-sm_im);
            out_im[it] = pref * sm_re;
        }

        free(L_re); free(L_im); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 4. Shared-Ball O(p^2): 3D Biharmonic (2-mode Almansi expansion) */
void sb_biharmonic_3d(
    int n_balls, int order,
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* L1: coeff of r^2 Phi_{lm}(u) (factor R^{-(2l+1)}/(2l+3))
           L2: coeff of Phi_{lm}(u)     (factor -R^{-(2l-1)}/(2l-1)) */
        double *L1 = (double *)calloc((size_t)n_modes, sizeof(double));
        double *L2 = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            double invR_lp1 = invR;
            double invR_lm1 = R;
            for (int l = 0; l <= order; ++l) {
                double c_hi = 1.0 / (double)(2 * l + 3);
                double c_lo = -1.0 / (double)(2 * l - 1);
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int idx = i0; idx < i1; ++idx) {
                    double p_val = phi[idx];
                    double v1 = qj * invR_lp1 * p_val;
                    double v2 = qj * invR_lm1 * p_val;
                    if (has_dip) {
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        v1 += dj * (invR_lp1 * invR) * (
                            n_grad - (double)(2 * l + 1) * nv_hat * p_val
                        );
                        v2 += dj * (invR_lm1 * invR) * (
                            n_grad - (double)(2 * l - 1) * nv_hat * p_val
                        );
                    }
                    L1[idx] += c_hi * v1;
                    L2[idx] += c_lo * v2;
                }
                invR_lm1 *= invR;
                invR_lp1 *= invR;
            }
        }

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            eval_solid_harmonics(ux, uy, uz, order, ar, ai, phi, NULL, NULL, NULL);
            double s1_acc = 0.0, s2_acc = 0.0;
            for (int idx = 0; idx < n_modes; ++idx) {
                s1_acc += phi[idx] * L1[idx];
                s2_acc += phi[idx] * L2[idx];
            }
            out[it] = -INV_8PI * (r2 * s1_acc + s2_acc);
        }

        free(L1); free(L2); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 5. Shared-Ball O(p^2): 3D Stokeslet & 3D Navier Kelvinlet (3x3)
 *    Exact P2L + L2P matching ts_elasticity_3d to machine precision! */
void sb_elasticity_3d(
    int n_balls, int order, double c1, double c2,
    const double *centers,
    const double *sources, const double *forces,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int p2 = order + 2;
    int n_modes_p = (order + 1) * (order + 1);
    int n_modes_p2 = (p2 + 1) * (p2 + 1);
    int stride = p2 + 1;
    double c12 = c1 + c2;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* MA[3 * idx + comp] for l <= p, MB[3 * idx + comp] for 2 <= l <= p+2 */
        double *MA = (double *)calloc((size_t)(3 * n_modes_p), sizeof(double));
        double *MA_sc = (double *)calloc((size_t)(3 * n_modes_p), sizeof(double));
        double *MB_sc = (double *)calloc((size_t)(3 * n_modes_p2), sizeof(double));

        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *gx = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *gy = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *gz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hxx = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hxy = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hxz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hyy = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hyz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hzz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));

        /* P2L: O(N_s * p^2) */
        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double fx = forces[3 * j + 0];
            double fy = forces[3 * j + 1];
            double fz = forces[3 * j + 2];
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            eval_solid_harmonics(
                vx * invR, vy * invR, vz * invR, p2,
                ar, ai, phi, NULL, NULL, NULL
            );

            double invR_lp1 = invR;
            double invR_lm1 = R;
            for (int l = 0; l <= p2; ++l) {
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                if (l <= order) {
                    double w_sc = invR_lp1 / (double)(2 * l + 3);
                    for (int idx = i0; idx < i1; ++idx) {
                        double pval = phi[idx];
                        double a = invR_lp1 * pval;
                        double asc = w_sc * pval;
                        MA[3 * idx + 0] += a * fx;
                        MA[3 * idx + 1] += a * fy;
                        MA[3 * idx + 2] += a * fz;
                        MA_sc[3 * idx + 0] += asc * fx;
                        MA_sc[3 * idx + 1] += asc * fy;
                        MA_sc[3 * idx + 2] += asc * fz;
                    }
                }
                if (l >= 2) {
                    double w_b = invR_lm1 / (double)(2 * l - 1);
                    for (int idx = i0; idx < i1; ++idx) {
                        double bval = w_b * phi[idx];
                        MB_sc[3 * idx + 0] += bval * fx;
                        MB_sc[3 * idx + 1] += bval * fy;
                        MB_sc[3 * idx + 2] += bval * fz;
                    }
                }
                invR_lm1 *= invR;
                invR_lp1 *= invR;
            }
        }

        /* L2P: O(M * p^2) */
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;

            eval_solid_harmonics_hess(
                ux, uy, uz, p2, ar, ai, phi, gx, gy, gz,
                hxx, hxy, hxz, hyy, hyz, hzz
            );

            double Fx = 0.0, Fy = 0.0, Fz = 0.0;
            double psi[3] = {0.0, 0.0, 0.0};
            double gpsi[3][3] = {{0.0}};
            double h_r2_sum[3] = {0.0, 0.0, 0.0};
            double h_chi_sum[3] = {0.0, 0.0, 0.0};

            for (int idx = 0; idx < n_modes_p; ++idx) {
                double pval = phi[idx];
                Fx += pval * MA[3 * idx + 0];
                Fy += pval * MA[3 * idx + 1];
                Fz += pval * MA[3 * idx + 2];

                double m0 = MA_sc[3 * idx + 0];
                double m1 = MA_sc[3 * idx + 1];
                double m2 = MA_sc[3 * idx + 2];
                psi[0] += pval * m0;
                psi[1] += pval * m1;
                psi[2] += pval * m2;

                double g0 = gx[idx], g1 = gy[idx], g2 = gz[idx];
                gpsi[0][0] += g0 * m0; gpsi[0][1] += g1 * m0; gpsi[0][2] += g2 * m0;
                gpsi[1][0] += g0 * m1; gpsi[1][1] += g1 * m1; gpsi[1][2] += g2 * m1;
                gpsi[2][0] += g0 * m2; gpsi[2][1] += g1 * m2; gpsi[2][2] += g2 * m2;

                h_r2_sum[0] += hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2;
                h_r2_sum[1] += hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2;
                h_r2_sum[2] += hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2;
            }
            for (int idx = 4; idx < n_modes_p2; ++idx) {
                double m0 = MB_sc[3 * idx + 0];
                double m1 = MB_sc[3 * idx + 1];
                double m2 = MB_sc[3 * idx + 2];
                h_chi_sum[0] += hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2;
                h_chi_sum[1] += hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2;
                h_chi_sum[2] += hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2;
            }

            /* Combine harmonic and biharmonic Hessian contributions */
            double div_psi = gpsi[0][0] + gpsi[1][1] + gpsi[2][2];
            double u_dot_ga0 = ux * gpsi[0][0] + uy * gpsi[1][0] + uz * gpsi[2][0];
            double u_dot_ga1 = ux * gpsi[0][1] + uy * gpsi[1][1] + uz * gpsi[2][1];
            double u_dot_ga2 = ux * gpsi[0][2] + uy * gpsi[1][2] + uz * gpsi[2][2];

            out[3 * it + 0] = c12 * Fx - c2 * (
                2.0 * psi[0] + 2.0 * ux * div_psi + 2.0 * u_dot_ga0
                + r2 * h_r2_sum[0] - h_chi_sum[0]
            );
            out[3 * it + 1] = c12 * Fy - c2 * (
                2.0 * psi[1] + 2.0 * uy * div_psi + 2.0 * u_dot_ga1
                + r2 * h_r2_sum[1] - h_chi_sum[1]
            );
            out[3 * it + 2] = c12 * Fz - c2 * (
                2.0 * psi[2] + 2.0 * uz * div_psi + 2.0 * u_dot_ga2
                + r2 * h_r2_sum[2] - h_chi_sum[2]
            );
        }

        free(MA); free(MA_sc); free(MB_sc);
        free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
        free(hxx); free(hxy); free(hxz); free(hyy); free(hyz); free(hzz);
    }
}

/* 6. Shared-Ball O(p^3) / Ball-Harmonic: Fractional Laplacian
 *    Exact Gegenbauer-to-Legendre expansion matching ts_fractional_laplacian_3d! */
void sb_fractional_laplacian_3d(
    int n_balls, int order, double lam, double c_s,
    const double *gamma_mat, /* (p+1)x(p+1) connection matrix Gamma_{l,k} */
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL);
    int n_l = order + 1;
    int n_modes = n_l * n_l;
    int n_jmax = order / 2 + 1;
    int stride = n_l;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* L[j * n_modes + idx] for 2*j + k <= order */
        double *L = (double *)calloc((size_t)(n_jmax * n_modes), sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        for (int s = s0; s < s1; ++s) {
            double vx = sources[3 * s + 0] - cx;
            double vy = sources[3 * s + 1] - cy;
            double vz = sources[3 * s + 2] - cz;
            double R2 = vx * vx + vy * vy + vz * vz;
            double R = sqrt(R2);
            double invR = 1.0 / R;
            double invR2 = invR * invR;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double qj = (charges != NULL) ? charges[s] : 0.0;
            double dj = has_dip ? dipoles[s] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * s + 0];
                ny = normals[3 * s + 1];
                nz = normals[3 * s + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            double r_base = pow(R2, -lam); /* R^{-2 lam} */
            double invR_k = 1.0;
            for (int k = 0; k <= order; ++k) {
                int i0 = k * k;
                int i1 = (k + 1) * (k + 1);
                double invR_2j = 1.0;
                for (int j = 0; k + 2 * j <= order; ++j) {
                    int l = k + 2 * j;
                    double gam = gamma_mat[l * n_l + k];
                    double r_fac = gam * r_base * invR_k * invR_2j;
                    double exp_pow = 2.0 * lam + (double)(2 * k + 2 * j);
                    double *Lj = L + j * n_modes;
                    for (int idx = i0; idx < i1; ++idx) {
                        double pval = phi[idx];
                        double contrib = qj * r_fac * pval;
                        if (has_dip) {
                            double n_grad = (
                                nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                            );
                            contrib += dj * (r_fac * invR) * (
                                n_grad - exp_pow * nv_hat * pval
                            );
                        }
                        Lj[idx] += contrib;
                    }
                    invR_2j *= invR2;
                }
                invR_k *= invR;
            }
        }

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            eval_solid_harmonics(ux, uy, uz, order, ar, ai, phi, NULL, NULL, NULL);

            double acc = 0.0;
            double r2_pow = 1.0;
            for (int j = 0; j < n_jmax; ++j) {
                int k_max = order - 2 * j;
                int n_m = (k_max + 1) * (k_max + 1);
                const double *Lj = L + j * n_modes;
                double sj = 0.0;
                for (int idx = 0; idx < n_m; ++idx) {
                    sj += phi[idx] * Lj[idx];
                }
                acc += r2_pow * sj;
                r2_pow *= r2;
            }
            out[it] = c_s * acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 7. Shared-Ball O(p^2 * rank): Separable SVD Orthonormal Sphere Expansion
 *    for arbitrary smooth radial kernels (e.g. windowed RKE erf(r/sigma)/r). */
void sb_auto_zonal_scalar_3d(
    int n_balls, int order, int n_panels, int n_r, int n_R, int max_rank,
    double r_max,
    const double *panel_edges,
    const int32_t *svd_ranks, /* (p+1,) */
    const double *svd_u,      /* (p+1, max_rank, n_r) Cheb coeffs in r */
    const double *svd_v,      /* (p+1, max_rank, n_panels, n_R) Cheb coeffs in R */
    const double *svd_dv,     /* optional d/dR of svd_v */
    const double *centers,
    const double *sources, const double *charges,
    const double *normals, const double *dipoles,
    const int32_t *src_offsets, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    int has_dip = (normals != NULL && dipoles != NULL && svd_dv != NULL);
    int n_l = order + 1;
    int n_modes = n_l * n_l;
    int stride = n_l;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* L[alpha * n_modes + idx] */
        double *L = (double *)calloc((size_t)(max_rank * n_modes), sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *Tr = (double *)malloc((size_t)n_r * sizeof(double));
        double *TR = (double *)malloc((size_t)n_R * sizeof(double));

        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            int lo = 0, hi = n_panels - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (R > panel_edges[2 * mid + 1]) lo = mid + 1;
                else hi = mid;
            }
            double Ra = panel_edges[2 * lo + 0];
            double Rb = panel_edges[2 * lo + 1];
            double xR = (2.0 * R - (Ra + Rb)) / (Rb - Ra);
            TR[0] = 1.0;
            if (n_R > 1) TR[1] = xR;
            for (int bb = 2; bb < n_R; ++bb) {
                TR[bb] = 2.0 * xR * TR[bb - 1] - TR[bb - 2];
            }

            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            for (int l = 0; l <= order; ++l) {
                int rk = svd_ranks[l];
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int al = 0; al < rk; ++al) {
                    const double *v_ptr = (
                        svd_v + ((l * max_rank + al) * n_panels + lo) * n_R
                    );
                    double v_val = 0.0;
                    for (int bb = 0; bb < n_R; ++bb) v_val += v_ptr[bb] * TR[bb];
                    double dv_val = 0.0;
                    if (has_dip) {
                        const double *dv_ptr = (
                            svd_dv + ((l * max_rank + al) * n_panels + lo) * n_R
                        );
                        for (int bb = 0; bb < n_R; ++bb) {
                            dv_val += dv_ptr[bb] * TR[bb];
                        }
                    }
                    double *La = L + al * n_modes;
                    for (int idx = i0; idx < i1; ++idx) {
                        double pval = phi[idx];
                        double contrib = qj * v_val * pval;
                        if (has_dip) {
                            /* grad_v(v(R) Phi(v_hat)) */
                            double n_grad = (
                                nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                            );
                            double rad_d = (
                                (dv_val - (double)l * v_val * invR) * nv_hat * pval
                            );
                            contrib += dj * (rad_d + (v_val * invR) * n_grad);
                        }
                        La[idx] += contrib;
                    }
                }
            }
        }

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            if (r > 1e-15) {
                eval_solid_harmonics(
                    ux * inv_r, uy * inv_r, uz * inv_r, order,
                    ar, ai, phi, NULL, NULL, NULL
                );
            } else {
                phi[0] = 1.0;
                for (int idx = 1; idx < n_modes; ++idx) phi[idx] = 0.0;
            }
            double xr = (2.0 * r / r_max) - 1.0;
            Tr[0] = 1.0;
            if (n_r > 1) Tr[1] = xr;
            for (int a = 2; a < n_r; ++a) Tr[a] = 2.0 * xr * Tr[a - 1] - Tr[a - 2];

            double acc = 0.0;
            for (int l = 0; l <= order; ++l) {
                int rk = svd_ranks[l];
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int al = 0; al < rk; ++al) {
                    const double *u_ptr = svd_u + (l * max_rank + al) * n_r;
                    double u_val = 0.0;
                    for (int a = 0; a < n_r; ++a) u_val += u_ptr[a] * Tr[a];
                    const double *La = L + al * n_modes;
                    double s_lm = 0.0;
                    for (int idx = i0; idx < i1; ++idx) s_lm += phi[idx] * La[idx];
                    acc += u_val * s_lm;
                }
            }
            out[it] = acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
        free(Tr); free(TR);
    }
}
"""


# ---------------------------------------------------------------------------
# 2. Private 0o700 C99+OpenMP Compilation & Loader
# ---------------------------------------------------------------------------

_LIB_LOCK = threading.Lock()
_LIB_STATE: dict[str, Any] = {"tried": False, "lib": None}


def _neutral_isa_fingerprint() -> str:
    """Return a neutral CPU ISA fingerprint without host-identifying strings."""
    parts = [platform.system(), platform.machine()]
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        with contextlib.suppress(OSError):
            for line in cpuinfo.read_text(
                encoding="utf-8", errors="ignore"
            ).splitlines():
                if line.lower().startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    feats = sorted(
                        f
                        for f in ("avx", "avx2", "fma", "avx512f", "neon")
                        if f in flags
                    )
                    parts.append(",".join(feats))
                    break
    return "|".join(parts)


def _find_compiler() -> str | None:
    """Locate an available C99 compiler executable."""
    for env_var in ("VOLUMENTIAL_CC", "CC"):
        val = os.environ.get(env_var)
        if val and shutil.which(val):
            return val
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _get_cache_dir() -> Path:
    """Return a private per-user ``0o700`` cache directory for compiled libraries."""
    override = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR")
    if override:
        base = Path(override) / "universal_target_specific"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = Path(xdg) if xdg else Path(tempfile.gettempdir())
        uid = getattr(os, "getuid", lambda: 0)()
        base = root / f"volumential_universal_ts_{uid}"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    with contextlib.suppress(OSError):
        os.chmod(base, 0o700)
    if base.is_symlink():
        raise PermissionError(f"Refusing to use symlinked cache directory: {base}")
    if hasattr(os, "getuid"):
        st = base.lstat()
        if st.st_uid != os.getuid():
            raise PermissionError(
                f"Cache directory {base} is not owned by current user"
            )
    return base


def _bind_c_prototypes(lib: ctypes.CDLL) -> None:
    """Attach exact ``ctypes`` signatures to all compiled C99 entry points."""
    c_int = ctypes.c_int
    c_dbl = ctypes.c_double
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_dbl = ctypes.POINTER(c_dbl)

    lib.ts_laplace_3d.argtypes = [
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        p_dbl,
        c_dbl,
        c_int,
        p_dbl,
    ]
    lib.ts_laplace_3d.restype = None

    lib.ts_yukawa_3d.argtypes = [
        c_int,
        c_int,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        p_dbl,
        c_int,
        p_dbl,
    ]
    lib.ts_yukawa_3d.restype = None

    lib.ts_helmholtz_3d.argtypes = [
        c_int,
        c_int,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_dbl,
    ]
    lib.ts_helmholtz_3d.restype = None

    lib.ts_biharmonic_3d.argtypes = [
        c_int,
        c_int,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.ts_biharmonic_3d.restype = None

    lib.ts_modified_biharmonic_3d.argtypes = [
        c_int,
        c_int,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.ts_modified_biharmonic_3d.restype = None

    lib.ts_elasticity_3d.argtypes = [
        c_int,
        c_int,
        c_dbl,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.ts_elasticity_3d.restype = None

    lib.ts_fractional_laplacian_3d.argtypes = [
        c_int,
        c_int,
        c_dbl,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.ts_fractional_laplacian_3d.restype = None

    lib.ts_auto_zonal_scalar_3d.argtypes = [
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.ts_auto_zonal_scalar_3d.restype = None

    lib.ts_auto_zonal_vector_3d.argtypes = [
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.ts_auto_zonal_vector_3d.restype = None

    lib.sb_laplace_3d.argtypes = lib.ts_laplace_3d.argtypes
    lib.sb_laplace_3d.restype = None

    lib.sb_yukawa_3d.argtypes = lib.ts_yukawa_3d.argtypes
    lib.sb_yukawa_3d.restype = None

    lib.sb_helmholtz_3d.argtypes = lib.ts_helmholtz_3d.argtypes
    lib.sb_helmholtz_3d.restype = None

    lib.sb_biharmonic_3d.argtypes = lib.ts_biharmonic_3d.argtypes
    lib.sb_biharmonic_3d.restype = None

    lib.sb_elasticity_3d.argtypes = lib.ts_elasticity_3d.argtypes
    lib.sb_elasticity_3d.restype = None

    lib.sb_fractional_laplacian_3d.argtypes = [
        c_int,
        c_int,
        c_dbl,
        c_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.sb_fractional_laplacian_3d.restype = None

    lib.sb_auto_zonal_scalar_3d.argtypes = [
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_dbl,
        p_dbl,
        p_i32,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
        p_i32,
        c_int,
        p_dbl,
    ]
    lib.sb_auto_zonal_scalar_3d.restype = None


def _load_c_lib() -> ctypes.CDLL | None:
    """Compile (once, cached in private ``0o700`` dir) and load C99+OpenMP lib."""
    with _LIB_LOCK:
        cached = _LIB_STATE["lib"]
        if cached is not None:
            return cached
        if _LIB_STATE["tried"]:
            return None
        _LIB_STATE["tried"] = True

        cc = _find_compiler()
        if cc is None:
            return None

        key_src = f"{_C_SOURCE}|{_neutral_isa_fingerprint()}|{Path(cc).name}"
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:20]
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        cache_dir = _get_cache_dir()
        so_path = cache_dir / f"libuniversal_ts_{digest}{ext}"

        if not so_path.is_file():
            tmp_c = cache_dir / f"universal_ts_{digest}_{os.getpid()}.c"
            tmp_so = cache_dir / f"libuniversal_ts_{digest}_{os.getpid()}{ext}"
            try:
                tmp_c.write_text(_C_SOURCE, encoding="utf-8")
                shared_flag = (
                    "-dynamiclib" if platform.system() == "Darwin" else "-shared"
                )
                flag_sets = [
                    [
                        cc,
                        "-O3",
                        "-std=c99",
                        "-fPIC",
                        "-march=native",
                        "-fopenmp",
                        shared_flag,
                        str(tmp_c),
                        "-o",
                        str(tmp_so),
                        "-lm",
                    ],
                    [
                        cc,
                        "-O3",
                        "-std=c99",
                        "-fPIC",
                        "-fopenmp",
                        shared_flag,
                        str(tmp_c),
                        "-o",
                        str(tmp_so),
                        "-lm",
                    ],
                    [
                        cc,
                        "-O3",
                        "-std=c99",
                        "-fPIC",
                        shared_flag,
                        str(tmp_c),
                        "-o",
                        str(tmp_so),
                        "-lm",
                    ],
                ]
                built = False
                for cmd in flag_sets:
                    proc = subprocess.run(
                        cmd, capture_output=True, text=True, check=False
                    )
                    if proc.returncode == 0 and tmp_so.is_file():
                        built = True
                        break
                if not built:
                    return None
                os.replace(tmp_so, so_path)
            except OSError:
                return None
            finally:
                with contextlib.suppress(OSError):
                    tmp_c.unlink()
                with contextlib.suppress(OSError):
                    tmp_so.unlink()

        try:
            lib = ctypes.CDLL(str(so_path))
            _bind_c_prototypes(lib)
            _LIB_STATE["lib"] = lib
            return lib
        except OSError:
            return None


def universal_ts_c_available() -> bool:
    """Return ``True`` when the compiled C99+OpenMP kernel library is available."""
    return _load_c_lib() is not None


# ---------------------------------------------------------------------------
# 3. Unified PDE Specifications Across All 9 Families
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UniversalPDESpec:
    """Specification for any of the 3D PDE families supported by the universal layer.

    Encapsulates physical parameters, symmetry class, exact free-space
    Green's function (monopole and normal dipole), whitening map for rotated
    anisotropic diffusion, gauge drift for advection--diffusion, and Lamé
    constants for Stokes / Navier linear elasticity.
    """

    kind: UniversalPDEKind
    kappa: float = DEFAULT_YUKAWA_KAPPA
    wavenumber: float = DEFAULT_HELMHOLTZ_WAVENUMBER
    aniso_eigenvalues: tuple[float, float, float] = DEFAULT_ANISOTROPIC_EIGENVALUES
    aniso_rotation: np.ndarray | None = None
    drift: tuple[float, float, float] = DEFAULT_ADVECTION_DRIFT
    mu: float = DEFAULT_NAVIER_MU
    nu: float = DEFAULT_NAVIER_NU
    fractional_s: float = DEFAULT_FRACTIONAL_S
    sigma: float = DEFAULT_WINDOWED_RKE_SIGMA

    def __post_init__(self) -> None:
        if self.kind not in ALL_UNIVERSAL_PDE_KINDS:
            raise ValueError(f"Unsupported PDE kind: {self.kind!r}")
        if self.kind in ("yukawa", "modified_biharmonic") and self.kappa <= 0.0:
            raise ValueError(f"{self.kind} requires kappa > 0, got {self.kappa}")
        if self.kind == "helmholtz" and self.wavenumber <= 0.0:
            raise ValueError(
                f"helmholtz requires wavenumber > 0, got {self.wavenumber}"
            )
        if self.kind == "anisotropic_diffusion" and (
            len(self.aniso_eigenvalues) != 3
            or any(v <= 0.0 for v in self.aniso_eigenvalues)
        ):
            raise ValueError(
                "aniso_eigenvalues must be 3 positive numbers, "
                f"got {self.aniso_eigenvalues!r}"
            )
        if self.kind in ("stokes", "navier_elasticity") and self.mu <= 0.0:
            raise ValueError(f"{self.kind} requires mu > 0, got {self.mu}")
        if self.kind == "navier_elasticity" and not (-1.0 < self.nu < 0.5):
            raise ValueError(
                f"navier_elasticity requires nu in (-1, 0.5), got {self.nu}"
            )
        if self.kind == "fractional_laplacian" and not (
            0.0 < self.fractional_s < 1.5
        ):
            raise ValueError(
                "fractional_laplacian requires s in (0, 1.5), "
                f"got {self.fractional_s}"
            )
        if self.kind == "windowed_rke_erf" and self.sigma <= 0.0:
            raise ValueError(
                f"windowed_rke_erf requires sigma > 0, got {self.sigma}"
            )

    @property
    def is_complex(self) -> bool:
        """Whether potentials are complex-valued (``True`` for 3D Helmholtz)."""
        return self.kind == "helmholtz"

    @property
    def is_vector(self) -> bool:
        """Whether the PDE is a coupled 3-component vector system."""
        return self.kind in ("stokes", "navier_elasticity")

    @property
    def n_components(self) -> int:
        """Number of vector components (``3`` for Stokes/Navier, else ``1``)."""
        return 3 if self.is_vector else 1

    @property
    def symmetry(self) -> PDESymmetryKind:
        """Continuous symmetry classification driving zonal reduction."""
        if self.kind == "anisotropic_diffusion":
            return "affine_isotropic"
        if self.kind == "advection_diffusion":
            return "gauge_isotropic"
        return "isotropic"

    @property
    def whitening_matrix(self) -> np.ndarray:
        """Symmetric :math:`A^{-1/2}` whitening matrix for anisotropic diffusion."""
        eigs = np.asarray(self.aniso_eigenvalues, dtype=np.float64)
        q_rot = (
            _default_rotation_3d()
            if self.aniso_rotation is None
            else np.ascontiguousarray(self.aniso_rotation, dtype=np.float64)
        )
        return np.ascontiguousarray(
            q_rot @ np.diag(1.0 / np.sqrt(eigs)) @ q_rot.T, dtype=np.float64
        )

    @property
    def det_a_sqrt(self) -> float:
        """Return :math:`\\sqrt{\\det A}` for anisotropic diffusion."""
        eigs = self.aniso_eigenvalues
        return math.sqrt(float(eigs[0] * eigs[1] * eigs[2]))

    @property
    def c1_c2(self) -> tuple[float, float]:
        """Return ``(c1, c2)`` isotropic tensor weights for Stokes/Kelvinlet."""
        if self.kind == "stokes":
            c = 1.0 / (8.0 * math.pi * self.mu)
            return c, c
        c2 = 1.0 / (16.0 * math.pi * self.mu * (1.0 - self.nu))
        c1 = (3.0 - 4.0 * self.nu) * c2
        return c1, c2

    @property
    def fractional_lambda(self) -> float:
        """Gegenbauer parameter :math:`\\lambda = 3/2 - s`."""
        return 1.5 - float(self.fractional_s)

    @property
    def fractional_prefactor(self) -> float:
        """Normalization :math:`c_s = \\Gamma(3/2-s)/(4^s \\pi^{3/2} \\Gamma(s))`."""
        s = float(self.fractional_s)
        lam = 1.5 - s
        return float(math.gamma(lam) / ((4.0**s) * (math.pi**1.5) * math.gamma(s)))

    def radial_kernel_scalar(self, r: np.ndarray) -> np.ndarray:
        """Evaluate the underlying 1D radial scalar kernel :math:`G(r)`."""
        dist = np.asarray(r, dtype=np.float64)
        if self.kind == "laplace":
            return _INV_4PI / dist
        if self.kind == "yukawa":
            return _INV_4PI * np.exp(-self.kappa * dist) / dist
        if self.kind == "helmholtz":
            return _INV_4PI * np.exp(1j * self.wavenumber * dist) / dist
        if self.kind == "biharmonic":
            return -_INV_8PI * dist
        if self.kind == "modified_biharmonic":
            kap = self.kappa
            return (-_INV_4PI / (kap * kap)) * np.expm1(-kap * dist) / dist
        if self.kind == "anisotropic_diffusion":
            return (_INV_4PI / self.det_a_sqrt) / dist
        if self.kind == "advection_diffusion":
            kap = float(np.linalg.norm(self.drift))
            return _INV_4PI * np.exp(-kap * dist) / dist
        if self.kind == "fractional_laplacian":
            return self.fractional_prefactor * np.power(
                dist, -2.0 * self.fractional_lambda
            )
        if self.kind == "windowed_rke_erf":
            sig = self.sigma
            u = dist / sig
            small = dist < 1e-4 * sig
            d_safe = np.where(small, 1.0, dist)
            u2 = np.where(small, u * u, 0.0)
            lim = (1.0 / (2.0 * (math.pi**1.5) * sig)) * (
                1.0 - u2 / 3.0 + 0.1 * u2 * u2 - (u2**3) / 42.0
            )
            return np.where(small, lim, _INV_4PI * special.erf(u) / d_safe)
        raise ValueError(
            f"PDE {self.kind!r} is a 3x3 vector kernel; use tensor_kernel_eval"
        )

    def tensor_kernel_eval(self, disp: np.ndarray) -> np.ndarray:
        """Evaluate the :math:`3 \\times 3` Green's tensor for Stokes/Kelvinlet."""
        if not self.is_vector:
            raise ValueError(f"PDE {self.kind!r} is scalar, not a 3x3 tensor")
        d = np.asarray(disp, dtype=np.float64)
        c1, c2 = self.c1_c2
        r2 = np.sum(d * d, axis=-1)
        r = np.sqrt(r2)
        inv_r = 1.0 / r
        inv_r3 = inv_r / r2
        eye3 = np.eye(3, dtype=np.float64)
        eye_b = eye3[(None,) * (d.ndim - 1) + (slice(None), slice(None))]
        outer = d[..., :, None] * d[..., None, :]
        return (
            c1 * eye_b * inv_r[..., None, None]
            + c2 * outer * inv_r3[..., None, None]
        )


def make_universal_pde_spec(
    kind: UniversalPDEKind, **kwargs: Any
) -> UniversalPDESpec:
    """Construct a :class:`UniversalPDESpec` with canonical defaults."""
    return UniversalPDESpec(kind=kind, **kwargs)


def make_all_default_pde_specs() -> dict[UniversalPDEKind, UniversalPDESpec]:
    """Return a dictionary of default specifications for all supported PDEs."""
    return {kind: UniversalPDESpec(kind=kind) for kind in ALL_UNIVERSAL_PDE_KINDS}


# ---------------------------------------------------------------------------
# 4. Automatic Formula-Free Zonal Extractor (Scalar & 3x3 Isotropic Vector)
# ---------------------------------------------------------------------------


def _cheb_nodes_and_transform(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return first-kind Chebyshev nodes on ``[-1, 1]`` and transform matrix."""
    k = np.arange(n, dtype=np.float64)
    theta = (2.0 * k + 1.0) * (math.pi / (2.0 * n))
    x = np.cos(theta)
    m = np.arange(n, dtype=np.float64)[:, None]
    w_mat = (2.0 / n) * np.cos(m * theta[None, :])
    w_mat[0, :] *= 0.5
    return x, w_mat


def _cheb_diff_matrix(n: int) -> np.ndarray:
    """Return spectral differentiation matrix in Chebyshev coefficient space.

    Maps Chebyshev coefficients ``c[0..n-1]`` of :math:`f(x)` on ``[-1, 1]``
    to Chebyshev coefficients ``d[0..n-1]`` of :math:`f'(x)`.
    """
    d_mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n - 1, 0, -1):
        # c'_m recurrence: c'_{k-1} = c'_{k+1} + 2*k*c_k (with c'_0 halved)
        for m in range(k - 1, -1, -2):
            d_mat[m, k] = 2.0 * k
    d_mat[0, :] *= 0.5
    return d_mat


def _eval_cheb_vander(x: np.ndarray, n: int) -> np.ndarray:
    """Evaluate Chebyshev polynomials :math:`T_0(x), \\dots, T_{n-1}(x)`."""
    xv = np.asarray(x, dtype=np.float64)
    t_mat = np.empty((xv.shape[0], n), dtype=np.float64)
    t_mat[:, 0] = 1.0
    if n > 1:
        t_mat[:, 1] = xv
    for k in range(2, n):
        t_mat[:, k] = 2.0 * xv * t_mat[:, k - 1] - t_mat[:, k - 2]
    return t_mat


def _choose_meridian_quadrature(order: int, r_max: float, r_min_src: float) -> int:
    """Select Gauss--Legendre meridian quadrature order for machine precision."""
    ratio = r_min_src / max(r_max, 1e-12)
    if ratio > 1.05:
        n_q = max(
            2 * order + 32,
            min(256, math.ceil(26.0 / math.log(ratio)) + 16),
        )
    else:
        n_q = max(2 * order + 48, 128)
    return int(n_q)


@dataclass(frozen=True)
class ScalarZonalTable:
    """Compressed piecewise-Chebyshev zonal table for a scalar radial kernel.

    Stores formula-free extracted Legendre coefficients :math:`g_\\ell(r, R)`
    and their spectral radial derivatives :math:`\\partial_R g_\\ell(r, R)` on
    ``[0, r_max] x [R_min, R_max]`` so runtime evaluation performs zero
    quadrature and runs in pure :math:`O(p)` per source--target pair.  Also
    carries separable SVD factors for exact :math:`O(p^2)` shared-ball
    orthonormal-sphere evaluation.
    """

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray  # (K, 2)
    coeffs: np.ndarray  # (K, p+1, n_r, n_src)
    dcoeffs_dr: np.ndarray  # (K, p+1, n_r, n_src)
    svd_ranks: np.ndarray  # (p+1,) int32
    svd_u: np.ndarray  # (p+1, max_rank, n_r)
    svd_v: np.ndarray  # (p+1, max_rank, K, n_R)
    svd_dv: np.ndarray  # (p+1, max_rank, K, n_R)
    meridian_quad_order: int

    @property
    def n_panels(self) -> int:
        """Number of radial panels covering ``[R_min, R_max]``."""
        return int(self.panel_edges.shape[0])

    @property
    def max_svd_rank(self) -> int:
        """Maximum separable radial SVD rank across all modes :math:`\\ell`."""
        return int(self.svd_u.shape[1])


@dataclass(frozen=True)
class VectorZonalTable:
    """Compressed 5-invariant Chebyshev zonal table for a 3x3 isotropic kernel.

    Stores the extracted Legendre coefficients of the five :math:`O(3)`-equivariant
    tensor invariants multiplying
    :math:`(I, \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{u}},
    \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{v}},
    \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{v}},
    \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{u}})`.
    """

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray  # (K, 2)
    coeffs: np.ndarray  # (5, K, p+1, n_r, n_R)
    meridian_quad_order: int


class AutomaticZonalExtractor:
    """Formula-free 1D meridian zonal extractor and radial Chebyshev compressor.

    Given any :math:`O(3)`-invariant scalar kernel :math:`G(r)` or any
    :math:`O(3)`-equivariant :math:`3 \\times 3` vector kernel
    :math:`K(\\mathbf{r})`, pins the target on the north pole
    :math:`(0, 0, r)` and samples the source along the meridian
    :math:`(R\\sin\\theta_j, 0, R\\cos\\theta_j)` on Gauss--Legendre nodes
    :math:`t_j = \\cos\\theta_j` to extract exact Legendre zonal coefficients
    without hand-derived addition theorems.
    """

    @staticmethod
    def extract_scalar_zonal_coeffs(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float | np.ndarray,
        r_src: float | np.ndarray,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract Legendre zonal coefficients :math:`g_\\ell(r, R)` on a meridian.

        Parameters
        ----------
        kernel_fn:
            Callable mapping scalar distance array ``d`` to kernel values ``G(d)``.
        r:
            Target radius or 1D array of target radii.
        r_src:
            Source radius or 1D array of source radii (broadcastable with ``r``).
        order:
            Maximum Legendre degree :math:`p`.
        n_quad:
            Optional Gauss--Legendre meridian quadrature order.

        Returns
        -------
        np.ndarray
            Extracted zonal coefficients of shape ``(*bcast_shape, p + 1)``.
        """
        r_arr, r_src_arr = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64),
            np.asarray(r_src, dtype=np.float64),
        )
        r_max_v = float(np.max(r_arr)) if r_arr.size else 0.0
        r_min_v = float(np.min(r_src_arr)) if r_src_arr.size else 1.0
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, r_max_v, r_min_v)
        )
        t_gl, w_gl = leggauss(nq)
        v_leg = legvander(t_gl, order)  # (nq, p+1)
        scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
        m_leg = (w_gl[:, None] * v_leg) * scales[None, :]  # (nq, p+1)

        d2 = np.maximum(
            r_arr[..., None] ** 2
            + r_src_arr[..., None] ** 2
            - 2.0 * r_arr[..., None] * r_src_arr[..., None] * t_gl,
            0.0,
        )
        g_vals = kernel_fn(np.sqrt(d2))
        return np.asarray(g_vals @ m_leg)

    @staticmethod
    def extract_vector_zonal_coeffs(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float,
        r_src: float,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract 5-invariant Legendre zonal coefficients for a 3x3 kernel.

        Returns an array of shape ``(5, order + 1)`` corresponding to the five
        :math:`O(3)`-equivariant tensor invariants
        :math:`(I, \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{u}},
        \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{v}},
        \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{v}},
        \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{u}})`.
        """
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, float(r), float(r_src))
        )
        t_gl, w_gl = leggauss(nq)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        v_leg = legvander(t_gl, order)
        scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
        m_leg = (w_gl[:, None] * v_leg) * scales[None, :]  # (nq, p+1)

        # Target at north pole (0, 0, r), source on meridian (R sin, 0, R cos)
        disp = np.empty((nq, 3), dtype=np.float64)
        disp[:, 0] = -float(r_src) * s_gl
        disp[:, 1] = 0.0
        disp[:, 2] = float(r) - float(r_src) * t_gl

        k_mat = np.asarray(tensor_kernel_fn(disp), dtype=np.float64)  # (nq, 3, 3)
        a0 = k_mat[:, 1, 1]
        a2 = (k_mat[:, 0, 0] - a0) / (s_gl * s_gl)
        a4 = k_mat[:, 0, 2] / s_gl - t_gl * a2
        a3 = k_mat[:, 2, 0] / s_gl - t_gl * a2
        a1 = k_mat[:, 2, 2] - a0 - (t_gl * t_gl) * a2 - t_gl * (a3 + a4)
        invs = np.stack([a0, a1, a2, a3, a4], axis=0)  # (5, nq)
        return np.ascontiguousarray(invs @ m_leg, dtype=np.float64)

    @staticmethod
    def build_scalar_table(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        order: int,
        r_max: float,
        r_min_src: float,
        r_max_src: float,
        *,
        n_r: int | None = None,
        d_r_src: int = 11,
        max_panels: int = 32,
        tol: float = 1e-13,
        svd_tol: float = 1e-14,
    ) -> ScalarZonalTable:
        """Build a zero-runtime-quadrature piecewise-Chebyshev scalar zonal table.

        Adaptively splits ``[r_min_src, r_max_src]`` into Chebyshev panels of
        degree ``d_r_src`` until the trailing Chebyshev coefficients drop below
        ``tol``, also precomputing spectral :math:`\\partial_R` derivative
        tables for automatic normal-dipole evaluation and separable radial SVD
        factors for exact :math:`O(p^2)` shared-ball evaluation.
        """
        p = int(order)
        if p < 0 or p > 60:
            raise ValueError(f"order must lie in [0, 60], got {p}")
        rm = float(r_max)
        ra0 = float(r_min_src)
        rb0 = float(r_max_src)
        if rm <= 0.0 or ra0 <= 0.0 or rb0 <= ra0:
            raise ValueError(
                f"Invalid radial domain: r_max={rm}, "
                f"r_min_src={ra0}, r_max_src={rb0}"
            )
        nr = int(n_r) if n_r is not None else max(p + 12, 24)
        n_src_nodes = int(d_r_src) + 1
        nq = _choose_meridian_quadrature(p, rm, ra0)

        t_gl, w_gl = leggauss(nq)
        v_leg = legvander(t_gl, p)
        scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        m_leg = (scales[:, None] * v_leg.T) * w_gl[None, :]  # (p+1, nq)

        xr_ref, w_r = _cheb_nodes_and_transform(nr)
        r_nodes = 0.5 * rm * (xr_ref + 1.0)
        x_src_ref, w_src = _cheb_nodes_and_transform(n_src_nodes)
        d_cheb = _cheb_diff_matrix(n_src_nodes)

        def _eval_panel(ra: float, rb: float) -> tuple[np.ndarray, np.ndarray]:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            rr = r_nodes[:, None, None]
            rr_s = src_nodes[None, :, None]
            tt = t_gl[None, None, :]
            d2 = np.maximum(rr * rr + rr_s * rr_s - 2.0 * rr * rr_s * tt, 0.0)
            vals = np.asarray(kernel_fn(np.sqrt(d2)), dtype=np.float64)
            g = np.einsum("lq,abq->lab", m_leg, vals)  # (p+1, nr, n_src_nodes)
            c_mat = np.einsum("ia,lab,jb->lij", w_r, g, w_src)
            scale_d = 2.0 / (rb - ra)
            dc_mat = scale_d * np.einsum("ij,laj->lai", d_cheb, c_mat)
            return c_mat, dc_mat

        queue: list[tuple[float, float]] = [(ra0, rb0)]
        edges_list: list[tuple[float, float]] = []
        coeffs_list: list[np.ndarray] = []
        dcoeffs_list: list[np.ndarray] = []

        while queue:
            ra, rb = queue.pop(0)
            c_mat, dc_mat = _eval_panel(ra, rb)
            norm_all = float(np.max(np.abs(c_mat))) + 1e-300
            tail = float(np.max(np.abs(c_mat[:, :, -2:]))) / norm_all
            if tail > tol and len(edges_list) + len(queue) + 2 <= max_panels:
                rmid = 0.5 * (ra + rb)
                queue.insert(0, (rmid, rb))
                queue.insert(0, (ra, rmid))
            else:
                edges_list.append((ra, rb))
                coeffs_list.append(c_mat)
                dcoeffs_list.append(dc_mat)

        panel_edges = np.ascontiguousarray(edges_list, dtype=np.float64)
        coeffs = np.ascontiguousarray(
            np.stack(coeffs_list, axis=0), dtype=np.float64
        )
        dcoeffs = np.ascontiguousarray(
            np.stack(dcoeffs_list, axis=0), dtype=np.float64
        )
        k_cnt = panel_edges.shape[0]

        # Build separable SVD factors for each mode l across r and R nodes
        # in Chebyshev coefficient space: M_l has shape (nr, K * n_src_nodes).
        u_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        dv_list: list[np.ndarray] = []
        ranks = np.empty(p + 1, dtype=np.int32)
        for ell in range(p + 1):
            # Transpose (K, nr, n_src) -> (nr, K * n_src)
            mat_l = np.transpose(coeffs[:, ell, :, :], (1, 0, 2)).reshape(
                nr, k_cnt * n_src_nodes
            )
            u_svd, s_svd, vt_svd = np.linalg.svd(mat_l, full_matrices=False)
            if s_svd[0] == 0.0:
                rk = 1
            else:
                rk = int(np.sum(s_svd > svd_tol * s_svd[0]))
                rk = max(1, rk)
            ranks[ell] = rk
            u_fac = u_svd[:, :rk].T  # (rk, nr)
            v_fac = (s_svd[:rk, None] * vt_svd[:rk, :]).reshape(
                rk, k_cnt, n_src_nodes
            )
            # Spectral R-derivative of each panel of v_fac
            dv_fac = np.empty_like(v_fac)
            for kp in range(k_cnt):
                scale_d = 2.0 / (panel_edges[kp, 1] - panel_edges[kp, 0])
                dv_fac[:, kp, :] = scale_d * (v_fac[:, kp, :] @ d_cheb.T)
            u_list.append(u_fac)
            v_list.append(v_fac)
            dv_list.append(dv_fac)

        max_rk = int(np.max(ranks))
        svd_u = np.zeros((p + 1, max_rk, nr), dtype=np.float64)
        svd_v = np.zeros((p + 1, max_rk, k_cnt, n_src_nodes), dtype=np.float64)
        svd_dv = np.zeros((p + 1, max_rk, k_cnt, n_src_nodes), dtype=np.float64)
        for ell in range(p + 1):
            rk = int(ranks[ell])
            svd_u[ell, :rk, :] = u_list[ell]
            svd_v[ell, :rk, :, :] = v_list[ell]
            svd_dv[ell, :rk, :, :] = dv_list[ell]

        return ScalarZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            dcoeffs_dr=dcoeffs,
            svd_ranks=ranks,
            svd_u=np.ascontiguousarray(svd_u, dtype=np.float64),
            svd_v=np.ascontiguousarray(svd_v, dtype=np.float64),
            svd_dv=np.ascontiguousarray(svd_dv, dtype=np.float64),
            meridian_quad_order=nq,
        )

    @staticmethod
    def build_vector_table(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        order: int,
        r_max: float,
        r_min_src: float,
        r_max_src: float,
        *,
        n_r: int | None = None,
        d_r_src: int = 11,
        max_panels: int = 32,
        tol: float = 1e-13,
    ) -> VectorZonalTable:
        """Build a zero-quadrature 5-invariant table for a 3x3 isotropic kernel."""
        p = int(order)
        rm = float(r_max)
        ra0 = float(r_min_src)
        rb0 = float(r_max_src)
        nr = int(n_r) if n_r is not None else max(p + 12, 24)
        n_src_nodes = int(d_r_src) + 1
        nq = _choose_meridian_quadrature(p, rm, ra0)

        t_gl, w_gl = leggauss(nq)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        v_leg = legvander(t_gl, p)
        scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        m_leg = (scales[:, None] * v_leg.T) * w_gl[None, :]

        xr_ref, w_r = _cheb_nodes_and_transform(nr)
        r_nodes = 0.5 * rm * (xr_ref + 1.0)
        x_src_ref, w_src = _cheb_nodes_and_transform(n_src_nodes)

        def _eval_panel(ra: float, rb: float) -> np.ndarray:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            # disp shape (nr, n_src_nodes, nq, 3)
            rr = r_nodes[:, None, None]
            rr_s = src_nodes[None, :, None]
            disp = np.empty((nr, n_src_nodes, nq, 3), dtype=np.float64)
            disp[..., 0] = -rr_s * s_gl[None, None, :]
            disp[..., 1] = 0.0
            disp[..., 2] = rr - rr_s * t_gl[None, None, :]
            k_mat = np.asarray(tensor_kernel_fn(disp), dtype=np.float64)
            a0 = k_mat[..., 1, 1]
            a2 = (k_mat[..., 0, 0] - a0) / (s_gl[None, None, :] ** 2)
            a4 = k_mat[..., 0, 2] / s_gl[None, None, :] - t_gl[None, None, :] * a2
            a3 = k_mat[..., 2, 0] / s_gl[None, None, :] - t_gl[None, None, :] * a2
            a1 = (
                k_mat[..., 2, 2]
                - a0
                - (t_gl[None, None, :] ** 2) * a2
                - t_gl[None, None, :] * (a3 + a4)
            )
            invs = np.stack([a0, a1, a2, a3, a4], axis=0)  # (5, nr, n_src, nq)
            g = np.einsum("lq,vabq->vlab", m_leg, invs)
            return np.einsum("ia,vlab,jb->vlij", w_r, g, w_src)

        queue: list[tuple[float, float]] = [(ra0, rb0)]
        edges_list: list[tuple[float, float]] = []
        coeffs_list: list[np.ndarray] = []

        while queue:
            ra, rb = queue.pop(0)
            c_mat = _eval_panel(ra, rb)
            norm_all = float(np.max(np.abs(c_mat))) + 1e-300
            tail = float(np.max(np.abs(c_mat[:, :, :, -2:]))) / norm_all
            if tail > tol and len(edges_list) + len(queue) + 2 <= max_panels:
                rmid = 0.5 * (ra + rb)
                queue.insert(0, (rmid, rb))
                queue.insert(0, (ra, rmid))
            else:
                edges_list.append((ra, rb))
                coeffs_list.append(c_mat)

        panel_edges = np.ascontiguousarray(edges_list, dtype=np.float64)
        # Stack to (K, 5, p+1, nr, n_src) then transpose to (5, K, p+1, nr, n_src)
        coeffs = np.ascontiguousarray(
            np.transpose(np.stack(coeffs_list, axis=0), (1, 0, 2, 3, 4)),
            dtype=np.float64,
        )
        return VectorZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            meridian_quad_order=nq,
        )

    @staticmethod
    def evaluate_scalar(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`ScalarZonalTable` in pure :math:`O(p)`."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        q_arr = (
            None
            if charges is None
            else np.ascontiguousarray(charges, dtype=np.float64).ravel()
        )
        n_arr = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_arr = (
            None
            if dipoles is None
            else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
        )
        out = np.zeros(t_arr.shape[0], dtype=np.float64)
        lib = _load_c_lib() if use_c else None
        if lib is not None:
            p_dbl = ctypes.POINTER(ctypes.c_double)
            p_i32 = ctypes.POINTER(ctypes.c_int32)
            lib.ts_auto_zonal_scalar_3d(
                n_balls,
                table.order,
                table.n_panels,
                int(table.coeffs.shape[2]),
                int(table.coeffs.shape[3]),
                float(table.r_max),
                table.panel_edges.ctypes.data_as(p_dbl),
                table.coeffs.ctypes.data_as(p_dbl),
                table.dcoeffs_dr.ctypes.data_as(p_dbl),
                c_arr.ctypes.data_as(p_dbl),
                s_arr.ctypes.data_as(p_dbl),
                None if q_arr is None else q_arr.ctypes.data_as(p_dbl),
                None if n_arr is None else n_arr.ctypes.data_as(p_dbl),
                None if d_arr is None else d_arr.ctypes.data_as(p_dbl),
                None if s_off is None else s_off.ctypes.data_as(p_i32),
                n_src_shared,
                t_arr.ctypes.data_as(p_dbl),
                t_off.ctypes.data_as(p_i32),
                max(1, int(n_threads)),
                out.ctypes.data_as(p_dbl),
            )
            return out

        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    @staticmethod
    def evaluate_scalar_shared_ball(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate :class:`ScalarZonalTable` via :math:`O(p^2)` sphere expansion."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        q_arr = (
            None
            if charges is None
            else np.ascontiguousarray(charges, dtype=np.float64).ravel()
        )
        n_arr = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_arr = (
            None
            if dipoles is None
            else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
        )
        out = np.zeros(t_arr.shape[0], dtype=np.float64)
        lib = _load_c_lib() if use_c else None
        if lib is not None:
            p_dbl = ctypes.POINTER(ctypes.c_double)
            p_i32 = ctypes.POINTER(ctypes.c_int32)
            lib.sb_auto_zonal_scalar_3d(
                n_balls,
                table.order,
                table.n_panels,
                int(table.coeffs.shape[2]),
                int(table.coeffs.shape[3]),
                table.max_svd_rank,
                float(table.r_max),
                table.panel_edges.ctypes.data_as(p_dbl),
                table.svd_ranks.ctypes.data_as(p_i32),
                table.svd_u.ctypes.data_as(p_dbl),
                table.svd_v.ctypes.data_as(p_dbl),
                table.svd_dv.ctypes.data_as(p_dbl),
                c_arr.ctypes.data_as(p_dbl),
                s_arr.ctypes.data_as(p_dbl),
                None if q_arr is None else q_arr.ctypes.data_as(p_dbl),
                None if n_arr is None else n_arr.ctypes.data_as(p_dbl),
                None if d_arr is None else d_arr.ctypes.data_as(p_dbl),
                None if s_off is None else s_off.ctypes.data_as(p_i32),
                n_src_shared,
                t_arr.ctypes.data_as(p_dbl),
                t_off.ctypes.data_as(p_i32),
                max(1, int(n_threads)),
                out.ctypes.data_as(p_dbl),
            )
            return out

        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    @staticmethod
    def evaluate_vector(
        table: VectorZonalTable,
        sources: np.ndarray,
        forces: np.ndarray,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`VectorZonalTable` in pure :math:`O(p)`."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        f_arr = np.ascontiguousarray(forces, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
        lib = _load_c_lib() if use_c else None
        if lib is not None:
            p_dbl = ctypes.POINTER(ctypes.c_double)
            p_i32 = ctypes.POINTER(ctypes.c_int32)
            lib.ts_auto_zonal_vector_3d(
                n_balls,
                table.order,
                int(table.panel_edges.shape[0]),
                int(table.coeffs.shape[3]),
                int(table.coeffs.shape[4]),
                float(table.r_max),
                table.panel_edges.ctypes.data_as(p_dbl),
                table.coeffs.ctypes.data_as(p_dbl),
                c_arr.ctypes.data_as(p_dbl),
                s_arr.ctypes.data_as(p_dbl),
                f_arr.ctypes.data_as(p_dbl),
                None if s_off is None else s_off.ctypes.data_as(p_i32),
                n_src_shared,
                t_arr.ctypes.data_as(p_dbl),
                t_off.ctypes.data_as(p_i32),
                max(1, int(n_threads)),
                out.ctypes.data_as(p_dbl),
            )
            return out

        return _numpy_auto_zonal_vector(
            table, c_arr, s_arr, f_arr, s_off, t_arr, t_off
        )


# ---------------------------------------------------------------------------
# 5. Internal Input Normalization, Gegenbauer Matrix & Pure-NumPy Fallback
# ---------------------------------------------------------------------------


def _normalize_batched_inputs(
    sources: np.ndarray,
    targets: np.ndarray,
    centers: np.ndarray,
    src_offsets: np.ndarray | None,
    tgt_offsets: np.ndarray | None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int, int
]:
    """Normalize single-ball or multi-ball inputs into CSR C-contiguous arrays."""
    s_arr = np.ascontiguousarray(sources, dtype=np.float64).reshape(-1, 3)
    c_raw = np.asarray(centers, dtype=np.float64)
    if c_raw.ndim == 1:
        c_arr = np.ascontiguousarray(c_raw.reshape(1, 3), dtype=np.float64)
    else:
        c_arr = np.ascontiguousarray(c_raw, dtype=np.float64).reshape(-1, 3)
    n_balls = int(c_arr.shape[0])

    t_raw = np.asarray(targets, dtype=np.float64)
    if t_raw.ndim == 1:
        t_arr = np.ascontiguousarray(t_raw.reshape(1, 3), dtype=np.float64)
    elif t_raw.ndim == 3:
        # (n_balls, M, 3)
        if t_raw.shape[0] != n_balls:
            raise ValueError(
                f"targets leading dim {t_raw.shape[0]} != n_balls {n_balls}"
            )
        m_per = int(t_raw.shape[1])
        t_arr = np.ascontiguousarray(t_raw.reshape(-1, 3), dtype=np.float64)
        if tgt_offsets is None:
            tgt_offsets = np.arange(0, (n_balls + 1) * m_per, m_per, dtype=np.int32)
    else:
        t_arr = np.ascontiguousarray(t_raw, dtype=np.float64).reshape(-1, 3)

    if tgt_offsets is None:
        if n_balls == 1:
            t_off = np.array([0, t_arr.shape[0]], dtype=np.int32)
        elif t_arr.shape[0] % n_balls == 0:
            step = t_arr.shape[0] // n_balls
            t_off = np.arange(0, t_arr.shape[0] + 1, step, dtype=np.int32)
        else:
            raise ValueError(
                "tgt_offsets is required when targets.shape[0] "
                "is not divisible by n_balls"
            )
    else:
        t_off = np.ascontiguousarray(tgt_offsets, dtype=np.int32).ravel()

    s_off = (
        None
        if src_offsets is None
        else np.ascontiguousarray(src_offsets, dtype=np.int32).ravel()
    )
    return c_arr, s_arr, t_arr, s_off, t_off, n_balls, int(s_arr.shape[0])


def _gegenbauer_to_legendre_matrix(order: int, lam: float) -> np.ndarray:
    """Compute exact connection matrix ``Gamma[l, k]`` for Gegenbauer to Legendre."""
    p = int(order)
    t_gl, w_gl = leggauss(p + 2)
    v_leg = legvander(t_gl, p)
    c_mat = np.zeros((p + 2, p + 1), dtype=np.float64)
    c_mat[:, 0] = 1.0
    if p >= 1:
        c_mat[:, 1] = 2.0 * lam * t_gl
    for ell in range(2, p + 1):
        c_mat[:, ell] = (
            2.0 * (ell + lam - 1.0) * t_gl * c_mat[:, ell - 1]
            - (ell + 2.0 * lam - 2.0) * c_mat[:, ell - 2]
        ) / float(ell)
    scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    gam = ((w_gl[:, None] * c_mat).T @ v_leg) * scales[None, :]
    gam[np.abs(gam) < 1e-14 * (float(np.max(np.abs(gam))) + 1.0)] = 0.0
    return np.ascontiguousarray(gam, dtype=np.float64)


def _auto_build_table_for_data(
    spec: UniversalPDESpec,
    order: int,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    t_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
) -> ScalarZonalTable:
    """Build a :class:`ScalarZonalTable` enclosing the given ball geometry."""
    r_max = 0.0
    r_min_src = float("inf")
    r_max_src = 0.0
    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 > t0:
            rm = float(np.max(np.linalg.norm(t_arr[t0:t1] - c, axis=1)))
            r_max = max(r_max, rm)
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        if s1 > s0:
            rs = np.linalg.norm(s_arr[s0:s1] - c, axis=1)
            r_min_src = min(r_min_src, float(np.min(rs)))
            r_max_src = max(r_max_src, float(np.max(rs)))
    r_max = max(r_max * 1.01, 1e-3)
    r_min_src = max(r_min_src * 0.99, 1e-6)
    r_max_src = max(r_max_src * 1.01, r_min_src + 1e-3)
    return AutomaticZonalExtractor.build_scalar_table(
        spec.radial_kernel_scalar, order, r_max, r_min_src, r_max_src
    )


def _numpy_auto_zonal_scalar(
    table: ScalarZonalTable,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    q_arr: np.ndarray | None,
    n_arr: np.ndarray | None,
    d_arr: np.ndarray | None,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_scalar`."""
    has_dip = n_arr is not None and d_arr is not None
    p = table.order
    out = np.zeros(t_arr.shape[0], dtype=np.float64)
    n_r = int(table.coeffs.shape[2])
    n_src_cheb = int(table.coeffs.shape[3])

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        rs_src = np.linalg.norm(vs, axis=1)
        v_hat = vs / rs_src[:, None]
        k_idx = np.clip(
            np.searchsorted(table.panel_edges[:, 1], rs_src, side="right"),
            0,
            table.n_panels - 1,
        )
        ra = table.panel_edges[k_idx, 0]
        rb = table.panel_edges[k_idx, 1]
        x_src = (2.0 * rs_src - (ra + rb)) / (rb - ra)
        tr_src = _eval_cheb_vander(x_src, n_src_cheb)

        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            xr = np.array([2.0 * r / table.r_max - 1.0])
            tr_t = _eval_cheb_vander(xr, n_r)[0]
            a_tab = np.einsum("klab,a->klb", table.coeffs, tr_t)
            da_tab = (
                np.einsum("klab,a->klb", table.dcoeffs_dr, tr_t) if has_dip else None
            )

            t_cos = v_hat @ u_hat
            p_mat = legvander(t_cos, p)
            gl = np.einsum("jlb,jb->jl", a_tab[k_idx], tr_src)
            val = np.zeros(rs_src.shape[0], dtype=np.float64)
            if q_arr is not None:
                val += q_arr[s0:s1] * np.sum(gl * p_mat, axis=1)
            if has_dip:
                assert n_arr is not None and d_arr is not None and da_tab is not None
                ns = n_arr[s0:s1]
                nv = np.sum(ns * v_hat, axis=1)
                nu_perp = (ns @ u_hat - t_cos * nv) / rs_src
                pp = np.zeros_like(p_mat)
                if p >= 1:
                    pp[:, 1] = 1.0
                for ell in range(2, p + 1):
                    pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                dgl = np.einsum("jlb,jb->jl", da_tab[k_idx], tr_src)
                dip_k = np.sum(
                    dgl * nv[:, None] * p_mat + gl * nu_perp[:, None] * pp, axis=1
                )
                val += d_arr[s0:s1] * dip_k
            out[it] = float(np.sum(val))
    return out


def _numpy_auto_zonal_vector(
    table: VectorZonalTable,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    f_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_vector`."""
    p = table.order
    out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
    n_r = int(table.coeffs.shape[3])
    n_src_cheb = int(table.coeffs.shape[4])
    n_panels = int(table.panel_edges.shape[0])

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        fs = f_arr[s0:s1]
        rs_src = np.linalg.norm(vs, axis=1)
        v_hat = vs / rs_src[:, None]
        k_idx = np.clip(
            np.searchsorted(table.panel_edges[:, 1], rs_src, side="right"),
            0,
            n_panels - 1,
        )
        ra = table.panel_edges[k_idx, 0]
        rb = table.panel_edges[k_idx, 1]
        tr_src = _eval_cheb_vander(
            (2.0 * rs_src - (ra + rb)) / (rb - ra), n_src_cheb
        )

        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            tr_t = _eval_cheb_vander(np.array([2.0 * r / table.r_max - 1.0]), n_r)[0]
            a_tab = np.einsum("vklab,a->vklb", table.coeffs, tr_t)
            t_cos = v_hat @ u_hat
            p_mat = legvander(t_cos, p)
            al = np.einsum(
                "vjlb,jb,jl->vj", a_tab[:, k_idx], tr_src, p_mat
            )  # (5, Ns)
            uf = fs @ u_hat
            vf = np.sum(fs * v_hat, axis=1)
            cu = al[1] * uf + al[3] * vf
            cv = al[4] * uf + al[2] * vf
            vec = (
                al[0][:, None] * fs
                + cu[:, None] * u_hat[None, :]
                + cv[:, None] * v_hat
            )
            out[it] = np.sum(vec, axis=0)
    return out


def _numpy_ts_fallback(
    spec: UniversalPDESpec,
    order: int,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    q_arr: np.ndarray | None,
    n_arr: np.ndarray | None,
    d_arr: np.ndarray | None,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
    zonal_table: ScalarZonalTable | None,
) -> np.ndarray:
    """Pure-NumPy fallback implementing all 9 PDE O(p) target-specific evaluators."""
    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, order, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return _numpy_auto_zonal_scalar(
            tbl, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    has_dip = n_arr is not None and d_arr is not None
    out_dtype = np.complex128 if spec.is_complex else np.float64
    out_shape = (t_arr.shape[0], 3) if spec.is_vector else (t_arr.shape[0],)
    out = np.zeros(out_shape, dtype=out_dtype)

    use_aniso = spec.kind == "anisotropic_diffusion"
    m_mat = spec.whitening_matrix if use_aniso else None
    drift_vec = (
        np.asarray(spec.drift, dtype=np.float64)
        if spec.kind == "advection_diffusion"
        else None
    )

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        ns = n_arr[s0:s1] if n_arr is not None else None
        if use_aniso and m_mat is not None:
            vs = vs @ m_mat.T
            if ns is not None:
                ns = ns @ m_mat.T

        r2_src = np.sum(vs * vs, axis=1)
        r_src = np.sqrt(r2_src)
        inv_r_src = 1.0 / r_src
        inv_r2_src = 1.0 / r2_src
        v_hat = vs * inv_r_src[:, None]

        for it in range(t0, t1):
            u = t_arr[it] - c
            if use_aniso and m_mat is not None:
                u = m_mat @ u
            r2 = float(u @ u)
            r = math.sqrt(r2)
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            t_cos = v_hat @ u_hat
            alpha = (vs @ u) * inv_r2_src
            rho2 = r2 * inv_r2_src

            if spec.kind in ("laplace", "anisotropic_diffusion"):
                pref = _INV_4PI / (spec.det_a_sqrt if use_aniso else 1.0)
                s_arr_l = np.zeros((order + 1, r_src.shape[0]))
                s_arr_l[0] = 1.0
                if order >= 1:
                    s_arr_l[1] = alpha
                for ell in range(2, order + 1):
                    s_arr_l[ell] = (
                        (2 * ell - 1) * alpha * s_arr_l[ell - 1]
                        - (ell - 1) * rho2 * s_arr_l[ell - 2]
                    ) / ell
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * inv_r_src * np.sum(s_arr_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_arr_l = np.zeros((order + 2, r_src.shape[0]))
                    d_arr_l[1] = 1.0
                    for ell in range(2, order + 2):
                        d_arr_l[ell] = (
                            alpha * d_arr_l[ell - 1] + ell * s_arr_l[ell - 1]
                        )
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    val += (
                        d_arr[s0:s1]
                        * (inv_r_src * inv_r2_src)
                        * (
                            np.sum(d_arr_l[: order + 1], axis=0) * nu
                            - np.sum(d_arr_l[1 : order + 2], axis=0) * nv
                        )
                    )
                out[it] = pref * float(np.sum(val))

            elif spec.kind in ("yukawa", "advection_diffusion"):
                kap = (
                    float(np.linalg.norm(drift_vec))
                    if drift_vec is not None
                    else float(spec.kappa)
                )
                p_mat = legvander(t_cos, order)
                il_r = np.array(
                    [
                        float(special.spherical_in(ell, kap * r))
                        for ell in range(order + 1)
                    ]
                )
                kl_src = np.stack(
                    [
                        (2.0 / math.pi) * special.spherical_kn(ell, kap * r_src)
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                w_l = (
                    (2.0 * np.arange(order + 1) + 1.0)[None, :]
                    * il_r[None, :]
                    * kl_src[:, : order + 1]
                )
                sum_m = np.sum(w_l * p_mat, axis=1)
                g_u = (
                    math.exp(float(drift_vec @ u)) if drift_vec is not None else 1.0
                )
                g_v = (
                    np.exp(-(vs @ drift_vec))
                    if drift_vec is not None
                    else np.ones_like(r_src)
                )
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * sum_m
                if has_dip and ns is not None and d_arr is not None:
                    pp = np.zeros_like(p_mat)
                    if order >= 1:
                        pp[:, 1] = 1.0
                    for ell in range(2, order + 1):
                        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_perp = (ns @ u_hat - t_cos * nv) * inv_r_src
                    ls = np.arange(order + 1, dtype=np.float64)[None, :]
                    dkl = (ls * inv_r_src[:, None]) * kl_src[
                        :, : order + 1
                    ] - kap * kl_src[:, 1 : order + 2]
                    sum_d = np.sum(
                        (2.0 * ls + 1.0)
                        * il_r[None, :]
                        * (
                            dkl * nv[:, None] * p_mat
                            + kl_src[:, : order + 1] * nu_perp[:, None] * pp
                        ),
                        axis=1,
                    )
                    bn = ns @ drift_vec if drift_vec is not None else 0.0
                    val += d_arr[s0:s1] * (sum_d - bn * sum_m)
                out[it] = (kap * _INV_4PI) * g_u * float(np.sum(g_v * val))

            elif spec.kind == "helmholtz":
                k_w = float(spec.wavenumber)
                p_mat = legvander(t_cos, order)
                jl_r = np.array(
                    [
                        float(special.spherical_jn(ell, k_w * r))
                        for ell in range(order + 1)
                    ]
                )
                hl_src = np.stack(
                    [
                        special.spherical_jn(ell, k_w * r_src)
                        + 1j * special.spherical_yn(ell, k_w * r_src)
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                ls = np.arange(order + 1, dtype=np.float64)[None, :]
                sum_m = np.sum(
                    (2.0 * ls + 1.0)
                    * jl_r[None, :]
                    * hl_src[:, : order + 1]
                    * p_mat,
                    axis=1,
                )
                val_c = np.zeros(r_src.shape[0], dtype=np.complex128)
                if q_arr is not None:
                    val_c += q_arr[s0:s1] * sum_m
                if has_dip and ns is not None and d_arr is not None:
                    pp = np.zeros_like(p_mat)
                    if order >= 1:
                        pp[:, 1] = 1.0
                    for ell in range(2, order + 1):
                        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_perp = (ns @ u_hat - t_cos * nv) * inv_r_src
                    dhl = (ls * inv_r_src[:, None]) * hl_src[
                        :, : order + 1
                    ] - k_w * hl_src[:, 1 : order + 2]
                    sum_d = np.sum(
                        (2.0 * ls + 1.0)
                        * jl_r[None, :]
                        * (
                            dhl * nv[:, None] * p_mat
                            + hl_src[:, : order + 1] * nu_perp[:, None] * pp
                        ),
                        axis=1,
                    )
                    val_c += d_arr[s0:s1] * sum_d
                out[it] = (1j * k_w * _INV_4PI) * complex(np.sum(val_c))

            elif spec.kind == "biharmonic":
                s_l = np.zeros((order + 1, r_src.shape[0]))
                s_l[0] = 1.0
                if order >= 1:
                    s_l[1] = alpha
                for ell in range(2, order + 1):
                    s_l[ell] = (
                        (2 * ell - 1) * alpha * s_l[ell - 1]
                        - (ell - 1) * rho2 * s_l[ell - 2]
                    ) / ell
                ls = np.arange(order + 1, dtype=np.float64)[:, None]
                c_hi = rho2[None, :] / (2.0 * ls + 3.0)
                c_lo = 1.0 / (2.0 * ls - 1.0)
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * r_src * np.sum((c_hi - c_lo) * s_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_l = np.zeros((order + 2, r_src.shape[0]))
                    d_l[1] = 1.0
                    for ell in range(2, order + 2):
                        d_l[ell] = alpha * d_l[ell - 1] + ell * s_l[ell - 1]
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    s_du = np.sum((c_hi - c_lo) * d_l[: order + 1], axis=0)
                    s_dv = np.sum(
                        c_hi * d_l[1 : order + 2]
                        - c_lo * (d_l[1 : order + 2] - 2.0 * s_l),
                        axis=0,
                    )
                    val += d_arr[s0:s1] * inv_r_src * (s_du * nu - s_dv * nv)
                out[it] = -_INV_8PI * float(np.sum(val))

            elif spec.kind == "modified_biharmonic":
                lap_spec = UniversalPDESpec(kind="laplace")
                yuk_spec = UniversalPDESpec(kind="yukawa", kappa=spec.kappa)
                v_lap = _numpy_ts_fallback(
                    lap_spec,
                    order,
                    c_arr[b : b + 1],
                    s_arr[s0:s1],
                    None if q_arr is None else q_arr[s0:s1],
                    None if n_arr is None else n_arr[s0:s1],
                    None if d_arr is None else d_arr[s0:s1],
                    None,
                    t_arr[it : it + 1],
                    np.array([0, 1], dtype=np.int32),
                    None,
                )[0]
                v_yuk = _numpy_ts_fallback(
                    yuk_spec,
                    order,
                    c_arr[b : b + 1],
                    s_arr[s0:s1],
                    None if q_arr is None else q_arr[s0:s1],
                    None if n_arr is None else n_arr[s0:s1],
                    None if d_arr is None else d_arr[s0:s1],
                    None,
                    t_arr[it : it + 1],
                    np.array([0, 1], dtype=np.int32),
                    None,
                )[0]
                out[it] = (v_lap - v_yuk) / (spec.kappa * spec.kappa)

            elif spec.kind in ("stokes", "navier_elasticity"):
                assert q_arr is not None
                fs = q_arr.reshape(-1, 3)[s0:s1]
                c1, c2 = spec.c1_c2
                s_l = np.zeros((order + 3, r_src.shape[0]))
                d_l = np.zeros((order + 3, r_src.shape[0]))
                e_l = np.zeros((order + 3, r_src.shape[0]))
                s_l[0] = 1.0
                s_l[1] = alpha
                for ell in range(2, order + 3):
                    s_l[ell] = (
                        (2 * ell - 1) * alpha * s_l[ell - 1]
                        - (ell - 1) * rho2 * s_l[ell - 2]
                    ) / ell
                d_l[1] = 1.0
                for ell in range(2, order + 3):
                    d_l[ell] = alpha * d_l[ell - 1] + ell * s_l[ell - 1]
                for ell in range(2, order + 3):
                    e_l[ell] = alpha * e_l[ell - 1] + (ell + 1) * d_l[ell - 1]

                a_i = np.zeros(r_src.shape[0])
                a_vv = np.zeros(r_src.shape[0])
                a_uv = np.zeros(r_src.shape[0])
                a_uu = np.zeros(r_src.shape[0])
                for ell in range(order + 1):
                    dm1 = d_l[ell - 1] if ell >= 1 else 0.0
                    em1 = e_l[ell - 1] if ell >= 1 else 0.0
                    em2 = e_l[ell - 2] if ell >= 2 else 0.0
                    coef = c2 / (2 * ell + 3)
                    a_i += (c1 + c2) * s_l[ell] - coef * (
                        2.0 * s_l[ell] - rho2 * dm1
                    )
                    a_vv -= coef * (rho2 * e_l[ell])
                    a_uv -= coef * (2.0 * d_l[ell] - rho2 * em1)
                    a_uu -= coef * (rho2 * em2 - 4.0 * dm1)
                for ell in range(2, order + 3):
                    coef = c2 / (2 * ell - 1)
                    a_i -= coef * d_l[ell - 1]
                    a_vv += coef * e_l[ell]
                    a_uv -= coef * e_l[ell - 1]
                    a_uu += coef * e_l[ell - 2]
                a_i *= inv_r_src
                inv_r3_src = inv_r_src * inv_r2_src
                a_vv *= inv_r3_src
                a_uv *= inv_r3_src
                a_uu *= inv_r3_src
                uf = fs @ u
                vf = np.sum(fs * vs, axis=1)
                cu = a_uu * uf + a_uv * vf
                cv = a_uv * uf + a_vv * vf
                out[it] = np.sum(
                    a_i[:, None] * fs + cu[:, None] * u[None, :] + cv[:, None] * vs,
                    axis=0,
                )

            elif spec.kind == "fractional_laplacian":
                lam = spec.fractional_lambda
                c_s = spec.fractional_prefactor
                s_l = np.zeros((order + 1, r_src.shape[0]))
                s_l[0] = 1.0
                if order >= 1:
                    s_l[1] = 2.0 * lam * alpha
                for ell in range(2, order + 1):
                    s_l[ell] = (
                        2.0 * (ell + lam - 1.0) * alpha * s_l[ell - 1]
                        - (ell + 2.0 * lam - 2.0) * rho2 * s_l[ell - 2]
                    ) / ell
                r_pow = np.power(r2_src, -lam)
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * r_pow * np.sum(s_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_l = np.zeros((order + 2, r_src.shape[0]))
                    d_l[1] = 2.0 * lam
                    for ell in range(2, order + 2):
                        d_l[ell] = (
                            alpha * d_l[ell - 1]
                            + (ell - 1 + 2.0 * lam) * s_l[ell - 1]
                        )
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    val += (
                        d_arr[s0:s1]
                        * (r_pow * inv_r2_src)
                        * (
                            np.sum(d_l[: order + 1], axis=0) * nu
                            - np.sum(d_l[1 : order + 2], axis=0) * nv
                        )
                    )
                out[it] = c_s * float(np.sum(val))

    return out


# ---------------------------------------------------------------------------
# 6. Public Evaluators: O(p) Target-Specific, O(p^2) Shared-Ball, and Direct
# ---------------------------------------------------------------------------


def evaluate_target_specific(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1,
    use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
) -> np.ndarray:
    """Evaluate the universal :math:`O(p)` target-specific local expansion.

    Parameters
    ----------
    spec:
        :class:`UniversalPDESpec` selecting one of the 9 PDE families.
    sources:
        Source coordinates of shape ``(N_s, 3)``.
    strengths:
        Monopole source charges of shape ``(N_s,)`` (complex allowed for
        Helmholtz) or force vectors ``(N_s, 3)`` for Stokes / Navier elasticity.
        May be ``None`` for pure double-layer scalar evaluation.
    targets:
        Target coordinates of shape ``(M, 3)``, ``(B, M, 3)``, or CSR flat
        ``(N_t, 3)`` paired with ``tgt_offsets``.
    centers:
        Ball center ``(3,)`` or centers ``(B, 3)``.
    order:
        Expansion order :math:`p \\ge 0`.
    normals:
        Optional source unit normals ``(N_s, 3)`` for normal-dipole evaluation.
    dipoles:
        Optional scalar dipole densities ``(N_s,)``.
    src_offsets:
        Optional CSR source offsets ``(B + 1,)`` (``None`` shares all sources).
    tgt_offsets:
        Optional CSR target offsets ``(B + 1,)``.
    n_threads:
        OpenMP thread count (default ``1``).
    use_c:
        Use compiled C99+OpenMP backend when available (default ``True``).
    zonal_table:
        Optional precomputed :class:`ScalarZonalTable` for ``windowed_rke_erf``.

    Returns
    -------
    np.ndarray
        Evaluated potential of shape ``(N_t,)`` (scalar) or ``(N_t, 3)`` (vector).
    """
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    nt = int(t_arr.shape[0])
    nt_threads = max(1, int(n_threads))

    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, p, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return AutomaticZonalExtractor.evaluate_scalar(
            tbl,
            s_arr,
            strengths,
            t_arr,
            c_arr,
            normals=normals,
            dipoles=dipoles,
            src_offsets=s_off,
            tgt_offsets=t_off,
            n_threads=nt_threads,
            use_c=use_c,
        )

    lib = _load_c_lib() if use_c else None
    if lib is None:
        q_fb = (
            None
            if strengths is None
            else np.asarray(
                strengths, dtype=np.complex128 if spec.is_complex else np.float64
            )
        )
        n_fb = (
            None
            if normals is None
            else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_fb = (
            None
            if dipoles is None
            else np.asarray(
                dipoles, dtype=np.complex128 if spec.is_complex else np.float64
            ).ravel()
        )
        return _numpy_ts_fallback(
            spec, p, c_arr, s_arr, q_fb, n_fb, d_fb, s_off, t_arr, t_off, zonal_table
        )

    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    n_arr = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    )
    ptr_c = c_arr.ctypes.data_as(p_dbl)
    ptr_s = s_arr.ctypes.data_as(p_dbl)
    ptr_t = t_arr.ctypes.data_as(p_dbl)
    ptr_so = None if s_off is None else s_off.ctypes.data_as(p_i32)
    ptr_to = t_off.ctypes.data_as(p_i32)
    ptr_n = None if n_arr is None else n_arr.ctypes.data_as(p_dbl)

    if spec.is_vector:
        if strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        f_arr = np.ascontiguousarray(strengths, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        lib.ts_elasticity_3d(
            n_balls,
            p,
            float(c1),
            float(c2),
            ptr_c,
            ptr_s,
            f_arr.ctypes.data_as(p_dbl),
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            out.ctypes.data_as(p_dbl),
        )
        return out

    if spec.is_complex:
        qr = (
            None
            if strengths is None
            else np.ascontiguousarray(np.real(strengths), dtype=np.float64).ravel()
        )
        qi = (
            None
            if strengths is None
            else np.ascontiguousarray(np.imag(strengths), dtype=np.float64).ravel()
        )
        dr = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.real(dipoles), dtype=np.float64).ravel()
        )
        di = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.imag(dipoles), dtype=np.float64).ravel()
        )
        out_re = np.zeros(nt, dtype=np.float64)
        out_im = np.zeros(nt, dtype=np.float64)
        lib.ts_helmholtz_3d(
            n_balls,
            p,
            float(spec.wavenumber),
            ptr_c,
            ptr_s,
            None if qr is None else qr.ctypes.data_as(p_dbl),
            None if qi is None else qi.ctypes.data_as(p_dbl),
            ptr_n,
            None if dr is None else dr.ctypes.data_as(p_dbl),
            None if di is None else di.ctypes.data_as(p_dbl),
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            out_re.ctypes.data_as(p_dbl),
            out_im.ctypes.data_as(p_dbl),
        )
        return out_re + 1j * out_im

    q_arr = (
        None
        if strengths is None
        else np.ascontiguousarray(strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if dipoles is None
        else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
    )
    ptr_q = None if q_arr is None else q_arr.ctypes.data_as(p_dbl)
    ptr_d = None if d_arr is None else d_arr.ctypes.data_as(p_dbl)
    out = np.zeros(nt, dtype=np.float64)
    ptr_out = out.ctypes.data_as(p_dbl)

    if spec.kind == "laplace":
        lib.ts_laplace_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            None,
            _INV_4PI,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "anisotropic_diffusion":
        m_mat = spec.whitening_matrix
        lib.ts_laplace_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            m_mat.ctypes.data_as(p_dbl),
            _INV_4PI / spec.det_a_sqrt,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "yukawa":
        lib.ts_yukawa_3d(
            n_balls,
            p,
            float(spec.kappa),
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            None,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "advection_diffusion":
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        if b_norm <= 1e-15:
            lib.ts_laplace_3d(
                n_balls,
                p,
                ptr_c,
                ptr_s,
                ptr_q,
                ptr_n,
                ptr_d,
                ptr_so,
                n_src_shared,
                ptr_t,
                ptr_to,
                None,
                _INV_4PI,
                nt_threads,
                ptr_out,
            )
        else:
            lib.ts_yukawa_3d(
                n_balls,
                p,
                b_norm,
                ptr_c,
                ptr_s,
                ptr_q,
                ptr_n,
                ptr_d,
                ptr_so,
                n_src_shared,
                ptr_t,
                ptr_to,
                b_vec.ctypes.data_as(p_dbl),
                nt_threads,
                ptr_out,
            )
    elif spec.kind == "biharmonic":
        lib.ts_biharmonic_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "modified_biharmonic":
        lib.ts_modified_biharmonic_3d(
            n_balls,
            p,
            float(spec.kappa),
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "fractional_laplacian":
        lib.ts_fractional_laplacian_3d(
            n_balls,
            p,
            spec.fractional_lambda,
            spec.fractional_prefactor,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            ptr_out,
        )
    return out


def evaluate_shared_ball(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1,
    use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
) -> np.ndarray:
    """Evaluate the full :math:`O(p^2)` orthonormal sphere local expansion baseline.

    Algebraically identical (to floating-point roundoff, :math:`\\le 10^{-12}`)
    to :func:`evaluate_target_specific` across all 9 PDE families while forming
    explicit :math:`O((p+1)^2)` ball-centered spherical-harmonic local moments
    (P2L in :math:`O(N_s p^2)` followed by L2P in :math:`O(M p^2)`).
    """
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    nt = int(t_arr.shape[0])
    nt_threads = max(1, int(n_threads))

    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, p, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return AutomaticZonalExtractor.evaluate_scalar_shared_ball(
            tbl,
            s_arr,
            strengths,
            t_arr,
            c_arr,
            normals=normals,
            dipoles=dipoles,
            src_offsets=s_off,
            tgt_offsets=t_off,
            n_threads=nt_threads,
            use_c=use_c,
        )

    lib = _load_c_lib() if use_c else None
    if lib is None:
        return evaluate_target_specific(
            spec,
            sources,
            strengths,
            targets,
            centers,
            p,
            normals=normals,
            dipoles=dipoles,
            src_offsets=src_offsets,
            tgt_offsets=tgt_offsets,
            n_threads=nt_threads,
            use_c=False,
            zonal_table=zonal_table,
        )

    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    n_arr = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    )
    ptr_c = c_arr.ctypes.data_as(p_dbl)
    ptr_s = s_arr.ctypes.data_as(p_dbl)
    ptr_t = t_arr.ctypes.data_as(p_dbl)
    ptr_so = None if s_off is None else s_off.ctypes.data_as(p_i32)
    ptr_to = t_off.ctypes.data_as(p_i32)
    ptr_n = None if n_arr is None else n_arr.ctypes.data_as(p_dbl)

    if spec.is_vector:
        if strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        f_arr = np.ascontiguousarray(strengths, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        lib.sb_elasticity_3d(
            n_balls,
            p,
            float(c1),
            float(c2),
            ptr_c,
            ptr_s,
            f_arr.ctypes.data_as(p_dbl),
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            out.ctypes.data_as(p_dbl),
        )
        return out

    if spec.is_complex:
        qr = (
            None
            if strengths is None
            else np.ascontiguousarray(np.real(strengths), dtype=np.float64).ravel()
        )
        qi = (
            None
            if strengths is None
            else np.ascontiguousarray(np.imag(strengths), dtype=np.float64).ravel()
        )
        dr = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.real(dipoles), dtype=np.float64).ravel()
        )
        di = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.imag(dipoles), dtype=np.float64).ravel()
        )
        out_re = np.zeros(nt, dtype=np.float64)
        out_im = np.zeros(nt, dtype=np.float64)
        lib.sb_helmholtz_3d(
            n_balls,
            p,
            float(spec.wavenumber),
            ptr_c,
            ptr_s,
            None if qr is None else qr.ctypes.data_as(p_dbl),
            None if qi is None else qi.ctypes.data_as(p_dbl),
            ptr_n,
            None if dr is None else dr.ctypes.data_as(p_dbl),
            None if di is None else di.ctypes.data_as(p_dbl),
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            out_re.ctypes.data_as(p_dbl),
            out_im.ctypes.data_as(p_dbl),
        )
        return out_re + 1j * out_im

    q_arr = (
        None
        if strengths is None
        else np.ascontiguousarray(strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if dipoles is None
        else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
    )
    ptr_q = None if q_arr is None else q_arr.ctypes.data_as(p_dbl)
    ptr_d = None if d_arr is None else d_arr.ctypes.data_as(p_dbl)
    out = np.zeros(nt, dtype=np.float64)
    ptr_out = out.ctypes.data_as(p_dbl)

    if spec.kind == "laplace":
        lib.sb_laplace_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            None,
            _INV_4PI,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "anisotropic_diffusion":
        m_mat = spec.whitening_matrix
        lib.sb_laplace_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            m_mat.ctypes.data_as(p_dbl),
            _INV_4PI / spec.det_a_sqrt,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "yukawa":
        lib.sb_yukawa_3d(
            n_balls,
            p,
            float(spec.kappa),
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            None,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "advection_diffusion":
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        if b_norm <= 1e-15:
            lib.sb_laplace_3d(
                n_balls,
                p,
                ptr_c,
                ptr_s,
                ptr_q,
                ptr_n,
                ptr_d,
                ptr_so,
                n_src_shared,
                ptr_t,
                ptr_to,
                None,
                _INV_4PI,
                nt_threads,
                ptr_out,
            )
        else:
            lib.sb_yukawa_3d(
                n_balls,
                p,
                b_norm,
                ptr_c,
                ptr_s,
                ptr_q,
                ptr_n,
                ptr_d,
                ptr_so,
                n_src_shared,
                ptr_t,
                ptr_to,
                b_vec.ctypes.data_as(p_dbl),
                nt_threads,
                ptr_out,
            )
    elif spec.kind == "biharmonic":
        lib.sb_biharmonic_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            ptr_out,
        )
    elif spec.kind == "modified_biharmonic":
        out_lap = np.zeros(nt, dtype=np.float64)
        out_yuk = np.zeros(nt, dtype=np.float64)
        lib.sb_laplace_3d(
            n_balls,
            p,
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            None,
            _INV_4PI,
            nt_threads,
            out_lap.ctypes.data_as(p_dbl),
        )
        lib.sb_yukawa_3d(
            n_balls,
            p,
            float(spec.kappa),
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            None,
            nt_threads,
            out_yuk.ctypes.data_as(p_dbl),
        )
        out[:] = (out_lap - out_yuk) / (spec.kappa * spec.kappa)
    elif spec.kind == "fractional_laplacian":
        gam = _gegenbauer_to_legendre_matrix(p, spec.fractional_lambda)
        lib.sb_fractional_laplacian_3d(
            n_balls,
            p,
            spec.fractional_lambda,
            spec.fractional_prefactor,
            gam.ctypes.data_as(p_dbl),
            ptr_c,
            ptr_s,
            ptr_q,
            ptr_n,
            ptr_d,
            ptr_so,
            n_src_shared,
            ptr_t,
            ptr_to,
            nt_threads,
            ptr_out,
        )
    return out


def evaluate_direct(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate exact direct :math:`O(N_s N_t)` Green's function reference."""
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    nt = t_arr.shape[0]
    n_balls = 1 if tgt_offsets is None else (len(tgt_offsets) - 1)
    t_off = (
        np.array([0, nt], dtype=np.int32)
        if tgt_offsets is None
        else np.asarray(tgt_offsets, dtype=np.int32)
    )
    s_off = None if src_offsets is None else np.asarray(src_offsets, dtype=np.int32)
    has_dip = normals is not None and dipoles is not None
    n_arr = (
        None
        if normals is None
        else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    )

    out_dtype = np.complex128 if spec.is_complex else np.float64
    out_shape = (nt, 3) if spec.is_vector else (nt,)
    out = np.zeros(out_shape, dtype=out_dtype)

    for b in range(n_balls):
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 <= t0 or s1 <= s0:
            continue
        disp = t_arr[t0:t1, None, :] - s_arr[None, s0:s1, :]  # (Mt, Ns, 3)
        if spec.is_vector:
            assert strengths is not None
            fs = np.asarray(strengths, dtype=np.float64).reshape(-1, 3)[s0:s1]
            k_mat = spec.tensor_kernel_eval(disp)  # (Mt, Ns, 3, 3)
            out[t0:t1] = np.einsum("ijab,jb->ia", k_mat, fs)
            continue

        q_b = (
            None
            if strengths is None
            else np.asarray(strengths, dtype=out_dtype).ravel()[s0:s1]
        )
        d_b = (
            None
            if dipoles is None
            else np.asarray(dipoles, dtype=out_dtype).ravel()[s0:s1]
        )
        n_b = None if n_arr is None else n_arr[s0:s1]

        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            disp_w = np.einsum("ab,ijb->ija", m_mat, disp)
            r = np.linalg.norm(disp_w, axis=-1)
            pref = _INV_4PI / spec.det_a_sqrt
            res = np.zeros(t1 - t0, dtype=np.float64)
            if q_b is not None:
                res += (pref / r) @ q_b
            if has_dip and n_b is not None and d_b is not None:
                nw = n_b @ m_mat.T
                nd = np.einsum("jb,ijb->ij", nw, disp_w)
                res += (pref * nd / (r**3)) @ d_b
            out[t0:t1] = res
            continue

        r = np.linalg.norm(disp, axis=-1)
        nd = (
            np.einsum("jb,ijb->ij", n_b, disp)
            if (has_dip and n_b is not None)
            else None
        )
        res = np.zeros(t1 - t0, dtype=out_dtype)

        if spec.kind == "laplace":
            if q_b is not None:
                res += (_INV_4PI / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * nd / (r**3)) @ d_b
        elif spec.kind == "yukawa":
            kap = float(spec.kappa)
            ek = np.exp(-kap * r)
            if q_b is not None:
                res += (_INV_4PI * ek / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * ek * (1.0 + kap * r) * nd / (r**3)) @ d_b
        elif spec.kind == "helmholtz":
            kw = float(spec.wavenumber)
            ek = np.exp(1j * kw * r)
            if q_b is not None:
                res += (_INV_4PI * ek / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * ek * (1.0 - 1j * kw * r) * nd / (r**3)) @ d_b
        elif spec.kind == "biharmonic":
            if q_b is not None:
                res += (-_INV_8PI * r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_8PI * nd / r) @ d_b
        elif spec.kind == "modified_biharmonic":
            kap = float(spec.kappa)
            inv_k2 = 1.0 / (kap * kap)
            if q_b is not None:
                res += (-_INV_4PI * inv_k2 * np.expm1(-kap * r) / r) @ q_b
            if nd is not None and d_b is not None:
                ek = np.exp(-kap * r)
                k_dip = (
                    _INV_4PI * inv_k2 * (1.0 - ek * (1.0 + kap * r)) * nd / (r**3)
                )
                res += k_dip @ d_b
        elif spec.kind == "advection_diffusion":
            b_vec = np.asarray(spec.drift, dtype=np.float64)
            bnorm = float(np.linalg.norm(b_vec))
            bdotd = np.einsum("a,ija->ij", b_vec, disp)
            g_val = _INV_4PI * np.exp(bdotd - bnorm * r) / r
            if q_b is not None:
                res += g_val @ q_b
            if nd is not None and n_b is not None and d_b is not None:
                bn = n_b @ b_vec
                # n_y . grad_y (exp(b.(x-y) - |b|r)/(4pi r))
                k_dip = g_val * ((1.0 + bnorm * r) * nd / (r * r) - bn[None, :])
                res += k_dip @ d_b
        elif spec.kind == "fractional_laplacian":
            lam = spec.fractional_lambda
            c_s = spec.fractional_prefactor
            if q_b is not None:
                res += (c_s * np.power(r, -2.0 * lam)) @ q_b
            if nd is not None and d_b is not None:
                res += (2.0 * lam * c_s * np.power(r, -2.0 * lam - 2.0) * nd) @ d_b
        elif spec.kind == "windowed_rke_erf":
            sig = float(spec.sigma)
            if q_b is not None:
                res += spec.radial_kernel_scalar(r) @ q_b
            if nd is not None and d_b is not None:
                # d/dy_a (erf(r/sig)/(4pi r)) = -(x_a - y_a)/r * dG/dr
                u = r / sig
                gauss = (2.0 / (math.sqrt(math.pi) * sig)) * np.exp(-(u * u))
                dg_dr = _INV_4PI * (gauss * r - special.erf(u)) / (r * r)
                res += (-dg_dr * nd / r) @ d_b
        out[t0:t1] = res

    return out


# ---------------------------------------------------------------------------
# 7. Explicit Regime Selector & Non-Reducible Control Case
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategyRecommendation:
    """Detailed complexity and regime recommendation for local expansion dispatch."""

    strategy: LocalExpansionStrategy
    crossover_targets: float
    est_ts_work: float
    est_sb_work: float
    pde_symmetry: PDESymmetryKind
    reason: str


def select_local_expansion_strategy(
    n_sources: int,
    n_targets_per_ball: int,
    order: int,
    pde_symmetry: PDESymmetryKind = "isotropic",
    *,
    mode_cost_ratio: float = 1.25,
) -> LocalExpansionStrategy:
    """Select between ``"target_specific"`` and ``"shared_ball"`` local strategies.

    Compares :math:`O(N_s M p)` target-specific work against
    :math:`O((N_s + M) p^2)` shared-ball work and continuous symmetry class.

    Parameters
    ----------
    n_sources:
        Number of near sources :math:`N_s` contributing to the local ball.
    n_targets_per_ball:
        Number of targets :math:`M` sharing the same local ball center.
    order:
        Expansion order :math:`p \\ge 0`.
    pde_symmetry:
        Symmetry class: ``"isotropic"``, ``"affine_isotropic"``,
        ``"gauge_isotropic"``, or ``"non_reducible"``.
    mode_cost_ratio:
        Ratio :math:`\\gamma = c_{\\text{SB}} / c_{\\text{TS}}` of per-mode
        shared-ball work to per-mode target-specific work (default ``1.25``).

    Returns
    -------
    str
        ``"target_specific"`` when 1D zonal collapse is valid and cheaper than
        shared-ball P2L+L2P, or ``"shared_ball"`` otherwise.
    """
    return analyze_local_expansion_strategy(
        n_sources,
        n_targets_per_ball,
        order,
        pde_symmetry,
        mode_cost_ratio=mode_cost_ratio,
    ).strategy


def analyze_local_expansion_strategy(
    n_sources: int,
    n_targets_per_ball: int,
    order: int,
    pde_symmetry: PDESymmetryKind = "isotropic",
    *,
    mode_cost_ratio: float = 1.25,
) -> StrategyRecommendation:
    """Return a full :class:`StrategyRecommendation` with crossover analysis."""
    ns = int(n_sources)
    mt = int(n_targets_per_ball)
    p = int(order)
    gamma = float(mode_cost_ratio)
    if ns < 0 or mt < 0 or p < 0:
        raise ValueError(
            "n_sources, n_targets_per_ball, and order must be >= 0, "
            f"got {(ns, mt, p)}"
        )
    if pde_symmetry not in (
        "isotropic",
        "affine_isotropic",
        "gauge_isotropic",
        "non_reducible",
    ):
        raise ValueError(f"Unknown pde_symmetry: {pde_symmetry!r}")

    p1 = float(p + 1)
    w_ts = float(ns * mt) * p1
    w_sb = gamma * float(ns + mt) * (p1 * p1)

    if pde_symmetry == "non_reducible":
        return StrategyRecommendation(
            strategy="shared_ball",
            crossover_targets=0.0,
            est_ts_work=float("inf"),
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason=(
                "PDE lacks continuous SO(3) symmetry (even after affine/gauge "
                "reduction); 1D zonal collapse fails, routing to shared_ball."
            ),
        )

    if ns == 0 or mt == 0:
        return StrategyRecommendation(
            strategy="target_specific",
            crossover_targets=gamma * p1,
            est_ts_work=0.0,
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason="Degenerate empty source or target set.",
        )

    # Exact crossover M* where N_s * M * (p+1) = gamma * (N_s + M) * (p+1)^2
    denom = float(ns) - gamma * p1
    m_star = float("inf") if denom <= 0.0 else (gamma * p1 * float(ns) / denom)
    if w_ts <= w_sb:
        return StrategyRecommendation(
            strategy="target_specific",
            crossover_targets=m_star,
            est_ts_work=w_ts,
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason=(
                f"Target-specific O(N_s*M*p) work ({w_ts:.3e}) <= shared-ball "
                f"O((N_s+M)*p^2) work ({w_sb:.3e}); M={mt} <= M*={m_star:.2f}."
            ),
        )
    return StrategyRecommendation(
        strategy="shared_ball",
        crossover_targets=m_star,
        est_ts_work=w_ts,
        est_sb_work=w_sb,
        pde_symmetry=pde_symmetry,
        reason=(
            f"Shared-ball O((N_s+M)*p^2) work ({w_sb:.3e}) < target-specific "
            f"O(N_s*M*p) work ({w_ts:.3e}); M={mt} > M*={m_star:.2f}."
        ),
    )


def eval_nonreducible_cubic_kernel(
    disp: np.ndarray, *, beta: float = 0.5
) -> np.ndarray:
    """Evaluate the honest non-reducible cubic/orthotropic control kernel.

    .. math::

        G_{\\mathrm{cubic}}(\\mathbf{r}) =
        \\frac{1}{4\\pi \\sqrt{r^2 + \\beta \\frac{r_x^4 + r_y^4 + r_z^4}{r^2}}}.

    Because the quartic invariant :math:`r_x^4 + r_y^4 + r_z^4` has only
    discrete octahedral symmetry :math:`O_h` and cannot be whitened into an
    :math:`SO(3)`-invariant quadratic norm by any linear map
    :math:`M \\in GL(3)`, this kernel has **no** 1D zonal collapse and serves
    as a rigorous negative control proving that non-reducible kernels route
    automatically to ``"shared_ball"``.
    """
    d = np.asarray(disp, dtype=np.float64)
    dx = d[..., 0]
    dy = d[..., 1]
    dz = d[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    q4 = dx**4 + dy**4 + dz**4
    eff = np.sqrt(r2 + float(beta) * q4 / r2)
    return _INV_4PI / eff


def check_zonal_reducibility(
    kernel_3d_fn: Callable[[np.ndarray], np.ndarray],
    *,
    r_test: float = 0.35,
    r_src_test: float = 1.2,
    n_rotations: int = 8,
    tol: float = 1e-10,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe whether an arbitrary 3D kernel is :math:`SO(3)`-invariant.

    Tests :math:`G(Q\\mathbf{u} - Q\\mathbf{v}) = G(\\mathbf{u} - \\mathbf{v})`
    across deterministic random rotations :math:`Q \\in SO(3)` and returns a
    dictionary with keys ``is_zonal_reducible``, ``max_rotational_rel_err``,
    and ``recommended_symmetry``.
    """
    rng = np.random.default_rng(int(seed))
    t_gl, _ = leggauss(16)
    s_gl = np.sqrt(1.0 - t_gl * t_gl)
    u0 = np.array([0.0, 0.0, float(r_test)], dtype=np.float64)
    v0 = np.stack(
        [float(r_src_test) * s_gl, np.zeros_like(t_gl), float(r_src_test) * t_gl],
        axis=1,
    )
    ref = np.asarray(kernel_3d_fn(u0[None, :] - v0))
    ref_norm = float(np.max(np.abs(ref))) + 1e-300

    max_rel = 0.0
    for _ in range(int(n_rotations)):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0.0:
            q_mat[:, 0] *= -1.0
        u_rot = u0 @ q_mat.T
        v_rot = v0 @ q_mat.T
        val = np.asarray(kernel_3d_fn(u_rot[None, :] - v_rot))
        rel = float(np.max(np.abs(val - ref))) / ref_norm
        max_rel = max(max_rel, rel)

    reducible = max_rel <= float(tol)
    sym: PDESymmetryKind = "isotropic" if reducible else "non_reducible"
    return {
        "is_zonal_reducible": reducible,
        "max_rotational_rel_err": max_rel,
        "recommended_symmetry": sym,
    }


def evaluate_nonreducible_cubic_shared_ball(
    sources: np.ndarray,
    charges: np.ndarray,
    targets: np.ndarray,
    center: np.ndarray,
    radius: float,
    order: int,
    *,
    beta: float = 0.5,
) -> np.ndarray:
    """Evaluate the cubic kernel via 3D tensor-Legendre shared-ball projection.

    Demonstrates that while 1D zonal collapse fails with :math:`O(1)` error on
    :func:`eval_nonreducible_cubic_kernel`, a full 3D orthonormal Cartesian
    Legendre ball expansion converges exponentially in ``order``.
    """
    p = int(order)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    q_arr = np.asarray(charges, dtype=np.float64).ravel()
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    rad = float(radius)

    # 3D Gauss-Legendre tensor grid on [-rad, rad]^3 for exact orthonormal projection
    n1d = p + 1
    xi, wi = leggauss(n1d)
    v1d = legvander(xi, p)  # (n1d, n1d)
    scales = np.sqrt(0.5 * (2.0 * np.arange(n1d, dtype=np.float64) + 1.0))
    q_mat = v1d * scales[None, :]  # (n1d, n1d), Q^T diag(w) Q = I
    proj_1d = q_mat.T * wi[None, :]  # (n1d, n1d)

    gx, gy, gz = np.meshgrid(rad * xi, rad * xi, rad * xi, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) + c[None, :]

    # Evaluate exact field on the 3D tensor grid (P2L)
    disp = grid_pts[:, None, :] - s_arr[None, :, :]
    vals_grid = (eval_nonreducible_cubic_kernel(disp, beta=beta) @ q_arr).reshape(
        n1d, n1d, n1d
    )
    # Project onto 3D orthonormal Legendre tensor coefficients
    coeffs = np.einsum("ai,bj,ck,ijk->abc", proj_1d, proj_1d, proj_1d, vals_grid)

    # Evaluate at arbitrary targets inside [-rad, rad]^3 (L2P)
    u = (t_arr - c[None, :]) / rad
    px = legvander(u[:, 0], p) * scales[None, :]
    py = legvander(u[:, 1], p) * scales[None, :]
    pz = legvander(u[:, 2], p) * scales[None, :]
    return np.einsum("ma,mb,mc,abc->m", px, py, pz, coeffs)


# ---------------------------------------------------------------------------
# 8. Off-Grid Curved Triaxial Ellipsoid Surface Helper
# ---------------------------------------------------------------------------


def sample_triaxial_ellipsoid_surface(
    n_theta: int = 32,
    n_phi: int = 64,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a smooth closed 3D triaxial ellipsoid with spectral quadrature weights.

    Returns ``(points, weights, normals)`` of shapes ``(N, 3)``, ``(N,)``, and
    ``(N, 3)`` using Gauss--Legendre quadrature in :math:`\\cos\\theta` and
    periodic trapezoidal quadrature in :math:`\\phi`.
    """
    a, b, c = float(axes[0]), float(axes[1]), float(axes[2])
    mu_gl, w_mu = leggauss(int(n_theta))
    sin_th = np.sqrt(np.maximum(1.0 - mu_gl * mu_gl, 0.0))
    phi = np.linspace(0.0, 2.0 * math.pi, int(n_phi), endpoint=False)
    dphi = 2.0 * math.pi / float(n_phi)

    s_g, p_g = np.meshgrid(sin_th, phi, indexing="ij")
    c_g, _ = np.meshgrid(mu_gl, phi, indexing="ij")
    w_g, _ = np.meshgrid(w_mu, np.full_like(phi, dphi), indexing="ij")

    cos_p = np.cos(p_g)
    sin_p = np.sin(p_g)
    x = a * s_g * cos_p
    y = b * s_g * sin_p
    z = c * c_g

    # Surface area element dS = |r_theta x r_phi| dtheta dphi
    # With mu = cos(theta), dtheta = dmu / sin(theta), so |r_th x r_ph| / sin(theta)
    # is strictly smooth and pole-free:
    nx_raw = (b * c) * s_g * cos_p
    ny_raw = (a * c) * s_g * sin_p
    nz_raw = (a * b) * c_g
    jac = np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)

    pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    wts = (jac * w_g).ravel()
    nrm = np.stack(
        [(nx_raw / jac).ravel(), (ny_raw / jac).ravel(), (nz_raw / jac).ravel()],
        axis=1,
    )
    return (
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
        np.ascontiguousarray(nrm, dtype=np.float64),
    )


def evaluate_ellipsoid_offgrid_close(
    spec: UniversalPDESpec,
    order: int = 16,
    *,
    n_targets: int = 64,
    offset_dist: float = 0.02,
    center_shift: float = 0.08,
    well_sep_ratio: float = 4.2,
    n_theta: int = 28,
    n_phi: int = 56,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
    n_threads: int = 1,
    seed: int = 123,
) -> dict[str, Any]:
    """Benchmark close off-surface local-ball evaluation near a curved 3D ellipsoid.

    Places ``n_targets`` arbitrary off-grid exterior query targets at distance
    ``offset_dist`` from a curved triaxial ellipsoid surface.  For each target
    ``x_i``, places a local expansion ball center ``c_i`` shifted outward by
    ``center_shift`` along the surface normal and splits the curved surface
    quadrature nodes in the PDE's natural metric into:

    - a small local near cap (``||y - c_i||_M < well_sep_ratio * ||x_i - c_i||_M``)
      evaluated directly, and
    - the remaining well-separated curved surface (the vast majority of nodes,
      strictly satisfying ``r / R <= 1 / well_sep_ratio``) evaluated via:

      1. Compiled :math:`O(p)` universal target-specific local expansion,
      2. Compiled :math:`O(p^2)` full orthonormal sphere local expansion, and
      3. Exact direct summation.
    """
    import time

    pts, wts, nrms = sample_triaxial_ellipsoid_surface(n_theta, n_phi, axes=axes)
    sigma_scalar = (
        1.0
        + 0.4 * np.cos(2.0 * pts[:, 0] - 0.5 * pts[:, 1])
        + 0.3 * np.sin(1.7 * pts[:, 2] + 0.6 * pts[:, 0])
    )
    if spec.is_vector:
        strengths = np.stack(
            [
                wts * sigma_scalar,
                wts * (0.6 * np.sin(1.5 * pts[:, 1]) - 0.2 * pts[:, 2]),
                wts * (0.5 * np.cos(1.3 * pts[:, 0] + pts[:, 2])),
            ],
            axis=1,
        )
    elif spec.is_complex:
        strengths = wts * (sigma_scalar + 0.3j * np.sin(1.4 * pts[:, 0] - pts[:, 2]))
    else:
        strengths = wts * sigma_scalar

    rng = np.random.default_rng(int(seed))
    idx = rng.choice(pts.shape[0], size=int(n_targets), replace=False)
    x_surf = pts[idx]
    n_surf = nrms[idx]
    targets = x_surf + float(offset_dist) * n_surf
    centers = targets + float(center_shift) * n_surf

    # Build per-target CSR lists for well-separated curved-surface sources and
    # the local near cap (metric-aware for rotated anisotropic diffusion).
    use_aniso = spec.kind == "anisotropic_diffusion"
    m_mat = spec.whitening_matrix if use_aniso else None
    far_src_list: list[np.ndarray] = []
    far_str_list: list[np.ndarray] = []
    far_offsets = [0]

    out_dtype = np.complex128 if spec.is_complex else np.float64
    near_shape = (int(n_targets), 3) if spec.is_vector else (int(n_targets),)
    val_near = np.zeros(near_shape, dtype=out_dtype)
    n_near_counts: list[int] = []
    n_far_counts: list[int] = []

    for i in range(int(n_targets)):
        u_i = targets[i] - centers[i]
        vs_i = pts - centers[i][None, :]
        if use_aniso and m_mat is not None:
            r_i = float(np.linalg.norm(m_mat @ u_i))
            r_src_i = np.linalg.norm(vs_i @ m_mat.T, axis=1)
        else:
            r_i = float(np.linalg.norm(u_i))
            r_src_i = np.linalg.norm(vs_i, axis=1)
        far_mask = r_src_i >= float(well_sep_ratio) * r_i
        near_mask = ~far_mask
        n_far = int(np.sum(far_mask))
        n_near = int(np.sum(near_mask))
        n_far_counts.append(n_far)
        n_near_counts.append(n_near)
        far_src_list.append(pts[far_mask])
        far_str_list.append(strengths[far_mask])
        far_offsets.append(far_offsets[-1] + n_far)
        if n_near > 0:
            val_near[i] = evaluate_direct(
                spec, pts[near_mask], strengths[near_mask], targets[i : i + 1]
            )[0]

    far_sources = np.ascontiguousarray(np.vstack(far_src_list), dtype=np.float64)
    far_strengths = np.ascontiguousarray(
        np.vstack(far_str_list) if spec.is_vector else np.concatenate(far_str_list)
    )
    s_off = np.asarray(far_offsets, dtype=np.int32)
    t_off = np.arange(0, int(n_targets) + 1, dtype=np.int32)

    # Warm-up & timed local-expansion runs (pure local stage)
    val_far_ts = evaluate_target_specific(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t0 = time.perf_counter()
    val_far_ts = evaluate_target_specific(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t_ts_ms = (time.perf_counter() - t0) * 1e3

    val_far_sb = evaluate_shared_ball(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t0 = time.perf_counter()
    val_far_sb = evaluate_shared_ball(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t_sb_ms = (time.perf_counter() - t0) * 1e3

    val_total_ts = val_near + val_far_ts
    val_total_sb = val_near + val_far_sb
    val_ex = evaluate_direct(spec, pts, strengths, targets)

    ref_norm = float(np.linalg.norm(val_ex)) + 1e-300
    err_ts_vs_sb = float(np.linalg.norm(val_far_ts - val_far_sb)) / (
        float(np.linalg.norm(val_far_sb)) + 1e-300
    )
    err_ts_vs_ex = float(np.linalg.norm(val_total_ts - val_ex)) / ref_norm
    max_rel_ts_vs_ex = float(np.max(np.abs(val_total_ts - val_ex))) / (
        float(np.max(np.abs(val_ex))) + 1e-300
    )
    max_rel_sb_vs_ex = float(np.max(np.abs(val_total_sb - val_ex))) / (
        float(np.max(np.abs(val_ex))) + 1e-300
    )

    return {
        "pde": spec.kind,
        "order": int(order),
        "n_surface_sources": int(pts.shape[0]),
        "avg_n_far_local": float(np.mean(n_far_counts)),
        "avg_n_near_direct": float(np.mean(n_near_counts)),
        "far_fraction": float(np.mean(n_far_counts) / pts.shape[0]),
        "n_targets": int(n_targets),
        "offset_dist": float(offset_dist),
        "center_shift": float(center_shift),
        "well_sep_ratio": float(well_sep_ratio),
        "ts_time_ms": float(t_ts_ms),
        "sb_time_ms": float(t_sb_ms),
        "speedup_ts_vs_sb": float(t_sb_ms / max(t_ts_ms, 1e-12)),
        "rel_err_ts_vs_sb": float(err_ts_vs_sb),
        "rel_l2_err_ts_vs_exact": float(err_ts_vs_ex),
        "max_rel_err_ts_vs_exact": float(max_rel_ts_vs_ex),
        "max_rel_err_sb_vs_exact": float(max_rel_sb_vs_ex),
    }


__all__ = [
    "ALL_UNIVERSAL_PDE_KINDS",
    "DEFAULT_FRACTIONAL_S",
    "DEFAULT_HELMHOLTZ_WAVENUMBER",
    "DEFAULT_WINDOWED_RKE_SIGMA",
    "DEFAULT_YUKAWA_KAPPA",
    "AutomaticZonalExtractor",
    "LocalExpansionStrategy",
    "PDESymmetryKind",
    "ScalarZonalTable",
    "StrategyRecommendation",
    "UniversalPDEKind",
    "UniversalPDESpec",
    "VectorZonalTable",
    "analyze_local_expansion_strategy",
    "check_zonal_reducibility",
    "eval_nonreducible_cubic_kernel",
    "evaluate_direct",
    "evaluate_ellipsoid_offgrid_close",
    "evaluate_nonreducible_cubic_shared_ball",
    "evaluate_shared_ball",
    "evaluate_target_specific",
    "make_all_default_pde_specs",
    "make_universal_pde_spec",
    "sample_triaxial_ellipsoid_surface",
    "select_local_expansion_strategy",
    "universal_ts_c_available",
]
